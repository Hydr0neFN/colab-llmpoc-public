"""PC unit check for P4 (no GPU, no Unsloth, no Colab): python bed/test_p4.py -> prints OK (or: pytest bed/test_p4.py).
Fake ChatML tokenizer + a 2-record fixture drive k13_train rendering/masking; a fake colab CLI drives the ckpt pull/resume args."""

import json
import os
from pathlib import Path
import re
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import k13_train as K   # noqa: E402
import run_colab as R   # noqa: E402

SPECIAL = re.compile(r'(<\|im_start\|>|<\|im_end\|>|<think>|</think>|<tool_call>|</tool_call>)')
SPECIAL_ID = {s: 1000 + i for i, s in enumerate(['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>'])}


class FakeTok:
    """ChatML renderer + char tokenizer (specials are single ids). Asserts it gets what the Qwen template needs."""
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for part in SPECIAL.split(text):
            ids += [SPECIAL_ID[part]] if part in SPECIAL_ID else [ord(c) for c in part]
        return {'input_ids': ids}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, tools=None):
        assert tokenize is False and not add_generation_prompt
        out = ''
        for m in msgs:
            if m['role'] == 'assistant':
                body = f"<think>\n{m['reasoning_content']}\n</think>\n\n" if m.get('reasoning_content') else ''
                body += m['content']
                for c in m.get('tool_calls', []):
                    assert isinstance(c['function']['arguments'], dict), 'arguments must be a dict for the template'
                    body += '<tool_call>\n' + json.dumps({'name': c['function']['name'], 'arguments': c['function']['arguments']}) + '\n</tool_call>'
                out += f'<|im_start|>assistant\n{body}<|im_end|>\n'
            elif m['role'] == 'tool':   # Qwen renders tool results as a user turn
                out += f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n"
            else:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        return out


def _rec(job):
    return {'job': job, 'run': 'O/r1', 'out_tokens': 10, 'steps': 2, 'messages': [
        {'role': 'user', 'content': f'fix {job}'},
        {'role': 'assistant', 'content': '', 'reasoning': f'think {job}', 'tool_calls': [
            {'id': 'c1', 'type': 'function', 'function': {'name': 'shell', 'arguments': '{"command": "ls"}'}}]},
        {'role': 'tool', 'tool_call_id': 'c1', 'name': 'shell', 'content': 'a.py'},
        {'role': 'assistant', 'content': f'done {job}'}]}


def _text(ids, labels, trained):
    inv = {v: k for k, v in SPECIAL_ID.items()}
    return ''.join(inv.get(i, chr(i)) for i, lab in zip(ids, labels) if (lab != -100) == trained)


def test_render_masks_user_tool_and_think():
    ex, st = K.build_examples([_rec('T001'), _rec('E002')], FakeTok(), 10_000)
    assert len(ex) == 2 and st['dropped_long'] == 0 and st['joint_mismatch'] == 0 and st['think_blocks'] == 2
    for e, job in zip(ex, ('T001', 'E002')):
        assert len(e['input_ids']) == len(e['labels'])
        trained, masked = _text(e['input_ids'], e['labels'], True), _text(e['input_ids'], e['labels'], False)
        assert f'done {job}<|im_end|>' in trained and '<tool_call>' in trained and '"command": "ls"' in trained
        assert '<|im_end|>' in trained                                 # the turn end is learned
        assert f'fix {job}' in masked and 'a.py' in masked and '<tool_response>' in masked   # user + tool turns masked
        assert f'think {job}' in masked and f'think {job}' not in trained and '<think>' in masked   # reasoning stays as context
        assert '<|im_start|>assistant' not in trained                  # role header is not trained
    assert st['trained_tokens'] < st['tokens']
    ex2, _ = K.build_examples([_rec('T001')], FakeTok(), 10_000, train_think=True)
    assert 'think T001' in _text(ex2[0]['input_ids'], ex2[0]['labels'], True)


def test_long_dropped_and_non_chatml_refused():
    ex, st = K.build_examples([_rec('T001'), _rec('T002')], FakeTok(), 50)
    assert ex == [] and st['dropped_long'] == 2

    class Bad(FakeTok):
        def apply_chat_template(self, *a, **k):
            return 'no chatml here'
    try:
        K.build_examples([_rec('T001')], Bad(), 1000)
        raise AssertionError('should refuse')
    except ValueError as e:
        assert 'no assistant span' in str(e)


def test_load_records_refuses_xset_jobs():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / 'd.jsonl'
        p.write_text(json.dumps(_rec('T001')) + '\n' + json.dumps(_rec('X2')) + '\n', encoding='utf-8')
        try:
            K.load_records(p)
            raise AssertionError('should refuse')
        except ValueError as e:
            assert 'X2' in str(e)
        p.write_text(json.dumps(_rec('T001')) + '\n', encoding='utf-8')
        assert len(K.load_records(p)) == 1


def test_collate_pads_labels_with_ignore():
    b = K.pad_batch([{'input_ids': [1, 2, 3], 'labels': [-100, 2, 3]}, {'input_ids': [4], 'labels': [4]}], pad_id=9)
    assert b['input_ids'] == [[1, 2, 3], [4, 9, 9]] and b['labels'] == [[-100, 2, 3], [4, -100, -100]]
    assert b['attention_mask'] == [[1, 1, 1], [1, 0, 0]]


def test_plan_init_needs_exact_names_and_shapes():
    ad = {'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight': (16, 2048),
          'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight': (4096, 16)}
    mod = {'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight': (16, 2048),
           'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.default.weight': (4096, 16),
           'base_model.model.model.language_model.layers.0.self_attn.q_proj.base_layer.weight': (4096, 2048)}
    pairs, why = K.plan_init(ad, mod)
    assert why == 'ok' and pairs == dict(zip(ad, [k for k in mod if 'lora_' in k]))
    pairs2, _ = K.plan_init(ad, {k.replace('language_model.', ''): v for k, v in mod.items()})   # text-only model: same tensors
    assert pairs2 and len(pairs2) == 2
    extra = {**mod, 'base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.default.weight': (16, 4096)}
    pairs3, why3 = K.plan_init(ad, extra)
    assert pairs3 is None and 'names differ' in why3
    bad = dict(mod)
    bad['base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight'] = (8, 2048)
    assert K.plan_init(ad, bad)[0] is None


def test_probe_split_holds_out_short_records():
    ex = [{'input_ids': [0] * n} for n in range(1, 41)]
    train, probe = K.split_probe(ex, 4)
    assert len(probe) == 4 and len(train) == 36 and not any(p in train for p in probe)
    assert max(len(p['input_ids']) for p in probe) <= 20
    assert K.split_probe(ex, 0) == (ex, []) and K.split_probe(ex[:10], 4) == (ex[:10], [])


def test_k13_problems_judges_local_files():
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)
        assert len(R._k13_problems(out)) == 3
        (out / 'k13_train.DONE').write_text('0\n', encoding='utf-8')
        (out / 'p4-lora-q8_0.gguf').write_bytes(b'GGUF' + b'0' * 8)
        (out / 'big').write_bytes(os.urandom(200_000))
        with tarfile.open(out / 'p4_adapter.tgz', 'w:gz') as tf:
            tf.add(out / 'big', arcname='p4_adapter/big')
        assert R._k13_problems(out) == []
        data = (out / 'p4_adapter.tgz').read_bytes()
        (out / 'p4_adapter.tgz').write_bytes(data[:len(data) // 2])     # the truncated pull of 12-16
        assert len(R._k13_problems(out)) == 1
        (out / 'k13_train.DONE').write_text('1\n', encoding='utf-8')
        assert R._k13_problems(out)[0] == 'k13_train.DONE: 1'


FAKE_CLI = """
import os, shutil, sys
from pathlib import Path
a = sys.argv[1:]
remote = Path(os.environ['FAKE_REMOTE'])
if a[0] == 'ls':
    d = remote / a[-1].replace('/content/out', '').strip('/')
    if not d.is_dir():
        sys.exit(1)
    print('\\n'.join(sorted(x.name for x in d.iterdir())))
elif a[0] == 'download':
    src = remote / a[-2].replace('/content/out/', '')
    if not src.is_file():
        sys.exit(1)
    shutil.copy(src, a[-1])
"""


def _checkpoint(root, step):
    d = root / f'checkpoint-{step}'
    d.mkdir(parents=True)
    (d / 'adapter_model.safetensors').write_bytes(b'w' * step)
    (d / 'trainer_state.json').write_text(json.dumps({'global_step': step}), encoding='utf-8')


def test_ckpt_ship_pull_resume_args():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        trainer_out, remote, runs = t / 'trainer', t / 'remote', t / 'runs'
        (remote / 'ckpt').mkdir(parents=True)
        (t / 'fake_cli.py').write_text(FAKE_CLI, encoding='utf-8')
        cli = [sys.executable, str(t / 'fake_cli.py')]
        os.environ['FAKE_REMOTE'] = str(remote)
        _checkpoint(trainer_out, 4)
        assert K.pack_ckpt(trainer_out, remote / 'ckpt') == 'ck-00004.tgz'
        assert K.pack_ckpt(trainer_out, remote / 'ckpt') is None          # shipped once
        _checkpoint(trainer_out, 12)
        assert K.pack_ckpt(trainer_out, remote / 'ckpt') == 'ck-00012.tgz'  # numeric order, not text order
        out = runs / 'k13-a' / 'out'
        assert R._pull_ckpt13(cli, 'k13-a', out) == 2 and R._pull_ckpt13(cli, 'k13-a', out) == 0
        # the session dies: a corrupt ck on the VM never replaces or adds a local file
        (remote / 'ckpt' / 'ck-00020.tgz').write_bytes(b'not a tar')
        assert R._pull_ckpt13(cli, 'k13-a', out) == 0 and sorted(p.name for p in (out / 'ckpt').iterdir()) == ['ck-00004.tgz', 'ck-00012.tgz']
        # --resume-session: newest local ck is uploaded, args rewritten for the VM
        data = t / 'd.jsonl'
        data.write_text(json.dumps(_rec('T001')) + '\n', encoding='utf-8')
        args, ups = R._k13_inputs(['--data', str(data), '--max-steps', '30', '--resume-session', 'k13-a'], runs)
        assert args == ['--data', '/content/poc/sft.jsonl', '--max-steps', '30', '--resume-ckpt', '/content/poc/resume_ckpt.tgz']
        assert [(p.name, n) for p, n in ups] == [('d.jsonl', 'sft.jsonl'), ('ck-00012.tgz', 'resume_ckpt.tgz')]
        ck = K.unpack_ckpt(ups[1][0], t / 'vm2')
        assert ck.name == 'checkpoint-12' and json.loads((ck / 'trainer_state.json').read_text())['global_step'] == 12
        # no local checkpoint: error, never a silent restart from scratch; X-set job data refused
        try:
            R._k13_inputs(['--resume-session', 'nope'], runs)
            raise AssertionError('should refuse')
        except FileNotFoundError:
            pass
        data.write_text(json.dumps(_rec('X2')) + '\n', encoding='utf-8')
        try:
            R._k13_inputs(['--data', str(data)], runs)
            raise AssertionError('should refuse')
        except ValueError:
            pass
        assert R._k13_inputs(['--max-steps', '5'], runs) == (['--max-steps', '5'], [])


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
    print('OK')
