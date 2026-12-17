"""K14 (d38): side-checker eval on a Colab VM. One llama-server (base model + omp-v3 LoRA, per-request scale), then
judge.py over the uploaded rows (judge_in.tgz: patches + specs, no ref/hidden). Setup code is k12_bed / k1_llama / bed.
Unknown args go to judge.py (--max-rows, --cap, --workers, --variants). Uploaded flat into /content/poc by run_colab.py.
Out: /content/out/judge_rows.jsonl, lora_probe.json, server.log, k14_judge.DONE (always written).
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

POC = Path(__file__).resolve().parent
sys.path.insert(0, str(POC))

from k12_bed import QUANT, download_lora, sh, step   # noqa: E402
import bed as B   # noqa: E402

PORT, NP = 18299, 3   # -c 98304 / 3 = 32768 per slot: 24k prompt + 6k reasoning/answer


def main():
    ap = argparse.ArgumentParser()
    _, judge_args = ap.parse_known_args()
    judge_args = [a for a in judge_args if a != '--']
    out, work = Path('/content/out'), Path('/content/work')
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    rc, server = 1, None
    try:
        log = out / 'k14_setup.log'
        step('pip deps')
        sh('pip install -q huggingface_hub requests', log)
        step('llama.cpp CUDA build (k1)')
        import k1_llama as K
        binary = K._build_llama(work, out, K.DEFAULT_REF, 'cuda')
        step('download model + draft + lora')
        model = K._download_quant(work, QUANT)
        draft = K._download_draft(work)
        lora = download_lora(work)
        step('extract judge inputs (VM disk only)')
        inp = Path('/content/judge_in')
        inp.mkdir(exist_ok=True)
        with tarfile.open(POC / 'judge_in.tgz') as tf:
            tf.extractall(inp, filter='data')
        step('llama-server')
        help_text = (lambda r: (r.stdout or '') + (r.stderr or ''))(subprocess.run([str(binary), '--help'], capture_output=True, text=True))
        args, dropped = B.server_args(help_text, model, draft, PORT)
        args[args.index('-np') + 1] = str(NP)
        server = B.Server(binary, args + ['--lora', str(lora)], out / 'server.log', PORT)
        print(f'[k14] server up in {server.start()}s, dropped flags {dropped}', flush=True)
        probe = B.lora_probe(server)
        (out / 'lora_probe.json').write_text(json.dumps(probe), encoding='utf-8')
        print('[k14] lora probe', json.dumps(probe)[:400], flush=True)
        if not probe['differs']:
            raise RuntimeError('per-request lora scale does not change the output; base/omp variants would be identical')
        for attempt in range(3):   # judge.py resumes; a dead server is restarted between attempts
            if not server.alive():
                server.start()
            step(f'judge.py attempt {attempt + 1}')
            rc = subprocess.run([sys.executable, '-u', str(POC / 'judge.py'), '--inputs', str(inp), '--out', str(out),
                                 '--url', server.url, '--workers', str(NP), *judge_args], cwd=POC).returncode
            if rc == 0:
                break
    except Exception:
        traceback.print_exc()
        (out / 'k14_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        rc = 1
    finally:
        if server:
            server.stop()
        (out / 'k14_judge.DONE').write_text(f'{rc}\n', encoding='utf-8')
        print(f'[k14] DONE rc={rc}', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
