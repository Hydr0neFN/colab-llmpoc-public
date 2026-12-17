"""K13 (P4): Unsloth GGUF LoRA training on a Colab VM. unsloth/Qwen4-35B-A3B UD-Q4_K_XL (packed GGUF, offload auto),
attention + GDN + shared-expert LoRA r16 (same module set as omp-v3; routed experts, engram, vision frozen), SFT on the
P3 records (bed/p3_export.py: {job, run, out_tokens, steps, messages}), 1 epoch (or --max-steps).

Data   : /content/poc/sft.jsonl (uploaded by run_colab). Only train jobs T*/E* are accepted. Rendered with the model's own chat
         template (tool calls included, `reasoning` -> `reasoning_content`, tool-call arguments as dicts). Loss only on assistant
         turns; user/tool/system turns are masked. The <think> block of an assistant turn stays in the context but is masked
         (omp-v3 recipe: teacher <think> zero-masked, +8 pts); --train-think trains on it.
Init   : omp-v3 PEFT adapter (HF wolfiesch/Qwen4-35B-A3B-omp-v3-lora) copied into the new LoRA when every tensor name and shape
         matches; a mismatch stops the run before training (--no-init = from scratch). lora_alpha 32 = omp-v3 scale.
Probe  : --probe N records are held out of training; their loss is measured before and after (probe_before / probe_after).
Ckpt   : every --save-min minutes (on a step boundary) the HF checkpoint dir is tarred to /content/out/ckpt/ck-<step>.tgz;
         run_colab pulls them every 2 min. --resume-ckpt <tgz> (run_colab: --resume-session S) resumes the trainer state.
Out    : /content/out: train_log.jsonl (loss per step), summary.json, p4-lora-q8_0.gguf, p4_adapter.tgz (PEFT adapter),
         tensor_check.json (names vs the omp-v3 LoRA GGUF), stages.jsonl (time + free RAM), k13_error.txt on failure, k13_train.DONE (always).
"""

import argparse
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

POC = Path(__file__).resolve().parent
OUT, WORK = Path('/content/out'), Path('/content/work')
MODEL_REPO, QUANT = 'unsloth/Qwen4-35B-A3B-GGUF', 'UD-Q4_K_XL'
LORA_REPO, LORA_REF = 'wolfiesch/Qwen4-35B-A3B-omp-v3-lora', 'Qwen4-35B-A3B-omp-v3-lora-f16.gguf'
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj']
TRAIN_JOB = re.compile(r'[TE]\d+')
ASSISTANT = re.compile(r'<\|im_start\|>assistant\n(.*?<\|im_end\|>)', re.S)   # ChatML: loss on the body incl. <|im_end|>
THINK = re.compile(r'\s*<think>.*?</think>\s*', re.S)


def load_records(path):
    recs = [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
    bad = [str(r.get('job')) for r in recs if not TRAIN_JOB.fullmatch(str(r.get('job')))]
    if bad:
        raise ValueError('not a train job (X-set never trains): ' + ','.join(bad))
    return recs


def chat_messages(msgs):
    """p3_export messages -> what the Qwen chat template reads: reasoning_content, tool-call arguments as dicts."""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get('reasoning') is not None:
            m['reasoning_content'] = m.pop('reasoning')
        if m.get('tool_calls'):
            calls = []
            for c in m['tool_calls']:
                f = dict(c['function'])
                if isinstance(f.get('arguments'), str):
                    try:
                        f['arguments'] = json.loads(f['arguments'])
                    except ValueError:
                        pass
                calls.append({**c, 'function': f})
            m['tool_calls'] = calls
        out.append(m)
    return out


def segments(text, train_think=False):
    """[(text, train?)] covering the whole rendered text: only assistant bodies train; their <think> block only with train_think."""
    segs, pos = [], 0
    for m in ASSISTANT.finditer(text):
        s, e = m.span(1)
        segs.append((text[pos:s], False))
        body = text[s:e]
        t = THINK.match(body)
        if t and not train_think:
            segs.append((body[:t.end()], False))
            body = body[t.end():]
        segs.append((body, True))
        pos = e
    segs.append((text[pos:], False))
    return [x for x in segs if x[0]]


def encode(tok, segs):
    """Tokenize each segment alone (every cut sits next to a special token, so no merge crosses it) -> (input_ids, labels)."""
    ids, labels = [], []
    for text, train in segs:
        t = tok(text, add_special_tokens=False)['input_ids']
        ids += t
        labels += t if train else [-100] * len(t)
    return ids, labels


def build_examples(records, tokenizer, max_len, train_think=False, tools=None):
    """-> (examples [{input_ids, labels}], stats). Records longer than max_len are dropped whole (no truncation of a trajectory)."""
    tok = getattr(tokenizer, 'tokenizer', tokenizer)
    kw = {'tools': tools} if tools else {}
    ex, st = [], {'records': len(records), 'dropped_long': 0, 'joint_mismatch': 0, 'think_blocks': 0, 'trained_tokens': 0, 'tokens': 0}
    for r in records:
        text = tokenizer.apply_chat_template(chat_messages(r['messages']), tokenize=False, add_generation_prompt=False, **kw)
        segs = segments(text, train_think)
        if not any(t for _, t in segs):
            raise ValueError(f"job {r.get('job')}: no assistant span found in the rendered text (chat template is not ChatML?)")
        ids, labels = encode(tok, segs)
        if len(ids) > max_len:
            st['dropped_long'] += 1
            continue
        if tok(text, add_special_tokens=False)['input_ids'] != ids:
            st['joint_mismatch'] += 1
        st['think_blocks'] += text.count('<think>')
        st['tokens'] += len(ids)
        st['trained_tokens'] += sum(1 for x in labels if x != -100)
        ex.append({'input_ids': ids, 'labels': labels})
    return ex, st


def pad_batch(batch, pad_id=0):
    n = max(len(b['input_ids']) for b in batch)
    return {'input_ids': [b['input_ids'] + [pad_id] * (n - len(b['input_ids'])) for b in batch],
            'labels': [b['labels'] + [-100] * (n - len(b['labels'])) for b in batch],
            'attention_mask': [[1] * len(b['input_ids']) + [0] * (n - len(b['input_ids'])) for b in batch]}


def collate(batch, pad_id=0):
    import torch
    return {k: torch.tensor(v) for k, v in pad_batch(batch, pad_id).items()}


def _canon(name):
    return re.sub(r'^base_model\.model\.', '', re.sub(r'\.default(?=\.)', '', name)).replace('language_model.', '')


def plan_init(adapter_shapes, model_shapes):
    """{adapter tensor: model param} when the omp-v3 adapter covers exactly the model's LoRA params (name + shape), else (None, why)."""
    mine = {_canon(k): (k, tuple(v)) for k, v in model_shapes.items() if 'lora_' in k}
    theirs = {_canon(k): (k, tuple(v)) for k, v in adapter_shapes.items()}
    if set(mine) != set(theirs):
        a, b = sorted(set(theirs) - set(mine)), sorted(set(mine) - set(theirs))
        return None, f'names differ: {len(a)} only in adapter {a[:2]}, {len(b)} only in model {b[:2]}, {len(set(mine) & set(theirs))} shared'
    wrong = [k for k in mine if mine[k][1] != theirs[k][1]]
    if wrong:
        return None, f'{len(wrong)} shape mismatches, e.g. {wrong[0]} {mine[wrong[0]][1]} vs {theirs[wrong[0]][1]}'
    return {theirs[k][0]: mine[k][0] for k in mine}, 'ok'


def pack_ckpt(trainer_out, ck_dir):
    """Tar the newest HF checkpoint-<step> dir not shipped yet into ck_dir/ck-<step>.tgz (tmp + rename). Returns the name or None."""
    ck_dir = Path(ck_dir)
    ck_dir.mkdir(parents=True, exist_ok=True)
    dirs = sorted((d for d in Path(trainer_out).glob('checkpoint-*') if d.is_dir()), key=lambda d: int(d.name.split('-')[1]))
    if not dirs:
        return None
    d = dirs[-1]
    name = f"ck-{int(d.name.split('-')[1]):05d}.tgz"
    if (ck_dir / name).exists():
        return None
    with tarfile.open(ck_dir / (name + '.tmp'), 'w:gz', compresslevel=1) as tf:   # level 9 took ~40 min on a 5.7 GB checkpoint
        tf.add(d, arcname=d.name)
    os.replace(ck_dir / (name + '.tmp'), ck_dir / name)
    return name


def split_probe(examples, n):
    """-> (train, probe): n held-out examples spread over the shorter half (cheap to evaluate); none when the set is too small."""
    if n <= 0 or len(examples) < 4 * n:
        return examples, []
    order = sorted(range(len(examples)), key=lambda i: (len(examples[i]['input_ids']), i))[:len(examples) // 2]
    pick = {order[(2 * k + 1) * len(order) // (2 * n)] for k in range(n)}
    return [e for i, e in enumerate(examples) if i not in pick], [examples[i] for i in sorted(pick)]


def mem_gb():
    """(available host RAM, RSS of this process) in GB; (None, None) where /proc does not exist."""
    try:
        avail = re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text()).group(1)
        rss = re.search(r'VmRSS:\s+(\d+)', Path('/proc/self/status').read_text()).group(1)
        return round(int(avail) / 2**20, 1), round(int(rss) / 2**20, 1)
    except (OSError, AttributeError):
        return None, None


def unpack_ckpt(tgz, dest):
    """Extract a shipped ck-*.tgz; returns the checkpoint-<step> dir inside."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as tf:
        tf.extractall(dest, members=[m for m in tf.getmembers() if not os.path.isabs(m.name) and '..' not in Path(m.name).parts])
    found = sorted(dest.glob('checkpoint-*'))
    if not found:
        raise ValueError(f'no checkpoint-* dir in {tgz}')
    return found[-1]


def sh(cmd, log):
    with open(log, 'a', encoding='utf-8') as f:
        f.write(f'$ {cmd}\n')
        f.flush()
        rc = subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
    if rc:
        raise RuntimeError(f'{cmd[:80]} -> rc {rc} (see {log})')


def tensor_check(new, ref):
    import gguf
    a, b = ({t.name: list(t.shape) for t in gguf.GGUFReader(str(p)).tensors} for p in (new, ref))
    cls = lambda ns: sorted({re.sub(r'\.\d+\.', '.N.', n) for n in ns})   # noqa: E731
    return {'new_tensors': len(a), 'ref_tensors': len(b), 'names_equal': set(a) == set(b),
            'only_new': sorted(set(a) - set(b))[:10], 'only_ref': sorted(set(b) - set(a))[:10],
            'shape_mismatch': [k for k in a if k in b and a[k] != b[k]][:10], 'new_classes': cls(a), 'ref_classes': cls(b)}


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=str(POC / 'sft.jsonl'))
    ap.add_argument('--max-steps', type=int, default=0, help='0 = 1 epoch')
    ap.add_argument('--max-len', type=int, default=16384, help='tokens; longer records are dropped')
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--save-min', type=float, default=10, help='checkpoint interval, minutes')
    ap.add_argument('--max-minutes', type=float, default=0, help='CU guard: stop (and export) after N min of training; 0 = none')
    ap.add_argument('--train-think', action='store_true', help='train on <think> too (default: masked, omp-v3 recipe)')
    ap.add_argument('--no-init', action='store_true', help='skip the omp-v3 init (from scratch)')
    ap.add_argument('--attn', choices=['auto', 'sdpa'], default='auto', help='auto = what Unsloth picks (flex_attention here)')
    ap.add_argument('--probe', type=int, default=4, help='held-out records for the before/after loss; 0 = none')
    ap.add_argument('--tools', default=None, help='JSON file: tool schemas passed to the chat template')
    ap.add_argument('--resume-ckpt', default=None, help='ck-*.tgz of an earlier session (run_colab: --resume-session)')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'ckpt').mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    summary, rc = {'args': vars(args)}, 1

    def stage(name):   # a SIGKILL leaves no traceback: the last row tells where it died and how much RAM was free
        avail, rss = mem_gb()
        row = {'stage': name, 'elapsed_s': round(time.time() - t0), 'ram_avail_gb': avail, 'rss_gb': rss}
        with open(OUT / 'stages.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')
        (OUT / 'summary.json').write_text(json.dumps({**summary, 'stage': name}, indent=1, default=str), encoding='utf-8')
        print('[k13] stage', row, flush=True)

    try:
        recs = load_records(args.data)
        print(f'[k13] {len(recs)} records', flush=True)
        log = OUT / 'k13_pip.log'
        sh('pip install -q -U unsloth unsloth_zoo "transformers>=5.18" "gguf>=0.17.0" tiktoken huggingface_hub', log)
        stage('pip')
        if args.attn == 'sdpa':
            os.environ['UNSLOTH_ENABLE_FLEX_ATTENTION'] = '0'   # read by unsloth: set it before the import
        import torch
        from unsloth import FastLanguageModel, is_bfloat16_supported
        from huggingface_hub import hf_hub_download
        from transformers import TrainerCallback
        from trl import SFTConfig, SFTTrainer
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=MODEL_REPO, gguf_file=f'{QUANT}/Qwen4-35B-A3B-{QUANT}-00001-of-00002.gguf', gguf_packed=True,
            offload_layers='auto', max_seq_length=args.max_len)
        cfg = getattr(model.config, 'text_config', None) or model.config
        summary['attn_impl'] = getattr(cfg, '_attn_implementation', None)
        stage('model')
        tools = json.loads(Path(args.tools).read_text(encoding='utf-8')) if args.tools else None
        examples, st = build_examples(recs, tokenizer, args.max_len, args.train_think, tools)
        summary['data'] = st
        print('[k13] data', st, flush=True)
        if not examples:
            raise ValueError('no record fits --max-len')
        from datasets import Dataset
        examples, probe = split_probe(examples, args.probe)
        summary['probe_tokens'] = [len(e['input_ids']) for e in probe]
        ds = Dataset.from_list(examples)
        model = FastLanguageModel.get_peft_model(
            model, r=16, target_modules=TARGETS, lora_alpha=32, lora_dropout=0, bias='none',
            target_parameters=[],   # [] (not None): no automatic LoRA on the routed experts
            use_gradient_checkpointing='unsloth', random_state=3407)
        model.print_trainable_parameters()
        summary['trainable'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        summary['init_mode'] = 'resume' if args.resume_ckpt else 'scratch'
        if not args.resume_ckpt and not args.no_init:
            from safetensors import safe_open
            path = hf_hub_download(LORA_REPO, 'adapter_model.safetensors', local_dir=str(WORK / 'omp-v3'))
            with safe_open(path, 'pt') as f:
                shapes = {k: f.get_slice(k).get_shape() for k in f.keys()}
                pairs, why = plan_init(shapes, {n: p.shape for n, p in model.named_parameters()})
                summary['init_why'] = why
                if pairs:
                    params = dict(model.named_parameters())
                    with torch.no_grad():
                        for a, m in pairs.items():
                            params[m].copy_(f.get_tensor(a).to(params[m].dtype))
                    summary['init_mode'] = 'omp-v3'
        print(f"[k13] init {summary['init_mode']}: {summary.get('init_why', '')}", flush=True)
        experts = [n for n, p in model.named_parameters() if p.requires_grad and '.experts.' in n]
        if experts:
            raise RuntimeError(f'{len(experts)} trainable routed-expert tensors, e.g. {experts[0]}')
        if summary['init_mode'] == 'scratch' and not args.no_init:
            raise RuntimeError(f"omp-v3 init does not match: {summary['init_why']}")
        stage('lora')
        t_train, state = time.time(), {'last_save': time.time(), 'peak': 0.0}
        torch.cuda.reset_peak_memory_stats()

        class Ship(TrainerCallback):
            def on_step_end(self, a, s, control, **kw):
                if time.time() - state['last_save'] >= 60 * args.save_min:
                    control.should_save = True
                if args.max_minutes and time.time() - t_train >= 60 * args.max_minutes:
                    control.should_save = control.should_training_stop = True
                    summary['stopped_by'] = 'max-minutes'
                return control

            def on_save(self, a, s, control, **kw):
                t = time.time()
                name = pack_ckpt(a.output_dir, OUT / 'ckpt')
                print(f'[k13] ckpt {name} step {s.global_step} packed in {time.time() - t:.0f}s', flush=True)
                state['last_save'] = time.time()

            def on_log(self, a, s, control, logs=None, **kw):
                state['peak'] = max(state['peak'], torch.cuda.max_memory_allocated() / 2**30)
                row = {'step': s.global_step, **(logs or {}), 'elapsed_s': round(time.time() - t_train), 'peak_gb': round(state['peak'], 2)}
                with open(OUT / 'train_log.jsonl', 'a', encoding='utf-8') as f:
                    f.write(json.dumps(row) + '\n')
                print('[k13]', row, flush=True)

        bf16 = is_bfloat16_supported()
        trainer = SFTTrainer(
            model=model, processing_class=tokenizer, train_dataset=ds,
            eval_dataset=Dataset.from_list(probe) if probe else None, data_collator=lambda b: collate(b, tokenizer.pad_token_id or 0),
            callbacks=[Ship()],
            args=SFTConfig(
                max_length=args.max_len, packing=False, per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
                per_device_eval_batch_size=1, prediction_loss_only=True,
                warmup_steps=3, max_steps=args.max_steps or -1, num_train_epochs=1, learning_rate=args.lr, optim='adamw_8bit',
                weight_decay=0.001, logging_steps=1, seed=3407, output_dir=str(WORK / 'trainer'), report_to='none',
                save_strategy='no', remove_unused_columns=False, bf16=bf16, fp16=not bf16))
        b = next(iter(trainer.get_train_dataloader()))   # the masks must survive the trainer's own collator path
        n_lab = int((b['labels'] != -100).sum())
        print(f"[k13] first batch: {b['input_ids'].shape[1]} tokens, {n_lab} trained", flush=True)
        if n_lab == 0 or n_lab == b['input_ids'].shape[1]:
            raise RuntimeError('loss mask lost in the trainer (all or nothing trained)')

        def probe_loss(key):
            if probe:
                try:
                    summary[key] = trainer.evaluate().get('eval_loss')
                except Exception as e:   # a measurement only: never lose a paid run for it
                    summary[key] = f'failed: {e!r}'[:300]
                print(f'[k13] {key} {summary[key]}', flush=True)
            stage(key)

        if not args.resume_ckpt:
            probe_loss('probe_before')
        resume = str(unpack_ckpt(args.resume_ckpt, WORK / 'resume')) if args.resume_ckpt else None
        t_train = state['last_save'] = time.time()
        trainer.train(resume_from_checkpoint=resume)
        summary['train_s'], summary['steps'] = round(time.time() - t_train), trainer.state.global_step
        stage('trained')
        summary['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        adapter = WORK / 'p4_adapter'
        model.save_pretrained(str(adapter))
        with tarfile.open(OUT / 'p4_adapter.tmp', 'w:gz', compresslevel=1) as tf:
            tf.add(adapter, arcname='p4_adapter')
        os.replace(OUT / 'p4_adapter.tmp', OUT / 'p4_adapter.tgz')
        stage('adapter')
        probe_loss('probe_after')
        trainer.optimizer = trainer.lr_scheduler = None   # free host RAM for the export
        gc.collect()
        torch.cuda.empty_cache()
        stage('export')
        model.save_pretrained_gguf(str(WORK / 'lora_gguf'), tokenizer, save_method='lora', quantization_method='q8_0')
        gg = sorted((WORK / 'lora_gguf').rglob('*.gguf'), key=lambda p: p.stat().st_mtime)
        if not gg:
            raise RuntimeError('save_pretrained_gguf wrote no .gguf')
        shutil.copy(gg[-1], OUT / 'p4-lora-q8_0.gguf')
        summary['gguf'], summary['gguf_bytes'] = gg[-1].name, gg[-1].stat().st_size
        ref = hf_hub_download(LORA_REPO, LORA_REF, local_dir=str(WORK / 'omp-v3'))
        summary['tensor_check'] = chk = tensor_check(OUT / 'p4-lora-q8_0.gguf', ref)
        (OUT / 'tensor_check.json').write_text(json.dumps(chk, indent=1), encoding='utf-8')
        print('[k13] tensor check names_equal', chk['names_equal'], chk['only_new'][:3], chk['only_ref'][:3], flush=True)
        rc = 0
    except Exception as e:   # the run is over; the shipped checkpoints stay on the PC
        print('[k13] ERROR', repr(e)[:400], flush=True)
        (OUT / 'k13_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        summary['error'] = repr(e)[:400]
    finally:
        summary['elapsed_s'] = round(time.time() - t0)
        (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=str), encoding='utf-8')
        (OUT / 'k13_train.DONE').write_text(f'{rc}\n', encoding='utf-8')
        print(f'[k13] DONE rc={rc} elapsed {(time.time() - t0) / 3600:.2f} h', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
