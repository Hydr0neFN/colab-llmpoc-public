"""K12: X-set test bed on a Colab VM (Linux, CUDA llama.cpp). Runs bed/bed.py after the setup steps.

Steps (each prints '[k12] step ...'): opencode install, OpenCode permission preflight, llama.cpp CUDA build (k1 code),
model/draft/LoRA download, jobs.tgz extract (VM disk only), bed.py, res.tgz. k12_bed.DONE is always written.
Unknown args go to bed.py (--variants, --jobs, --rounds, --timeout, ...). Uploaded flat into /content/poc by run_colab.py.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

POC = Path(__file__).resolve().parent
sys.path.insert(0, str(POC))

OPENCODE_VERSION = '2.2.5'   # same as the PC harness runs
LORA_REPO, LORA_FILE = 'wolfiesch/Qwen4-35B-A3B-omp-v3-lora', 'Qwen4-35B-A3B-omp-v3-lora-f16.gguf'
LORA_SHA256 = 'be8617a284b66a6ffbc9ddb370505af55902d5b25a7fd860abfdbda21024de16'   # == the PC's omp-v3-f16.gguf
QUANT = 'IQ2_XXS'


def step(msg):
    print(f'[k12] {time.strftime("%H:%M:%S")} step {msg}', flush=True)


def sh(cmd, log=None, check=True, **kw):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)
    if log:
        with open(log, 'a', encoding='utf-8') as f:
            f.write(f'+ {cmd}\n{r.stdout}{r.stderr}\n')
    if check and r.returncode:
        raise RuntimeError(f'{cmd} -> {r.returncode}: {(r.stdout + r.stderr)[-400:]}')
    return r


def install_opencode(log):
    if shutil.which('opencode') and OPENCODE_VERSION in sh('opencode --version', log, check=False).stdout:
        return
    if not shutil.which('npm'):
        sh('apt-get update -qq && apt-get install -y -qq nodejs npm', log)
    sh(f'npm install -g @opencode/cli@{OPENCODE_VERSION}', log)
    ver = sh('opencode --version', log).stdout.strip()
    if OPENCODE_VERSION not in ver:
        raise RuntimeError(f'opencode version {ver!r}, want {OPENCODE_VERSION}')


def ensure_python_tools(log):
    if not shutil.which('python'):   # harness allowlist and job checks call `python`
        sh(f'ln -sf {sys.executable} /usr/local/bin/python', log)
    sh('python -m pytest --version || pip install -q pytest', log)
    sh('git --version', log)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def download_lora(work):
    from huggingface_hub import hf_hub_download
    p = Path(hf_hub_download(repo_id=LORA_REPO, filename=LORA_FILE, local_dir=str(work / 'models')))
    got = sha256(p)
    if got != LORA_SHA256:
        raise RuntimeError(f'LoRA sha256 {got} != {LORA_SHA256}')
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-preflight', action='store_true')
    args, bed_args = ap.parse_known_args()
    bed_args = [a for a in bed_args if a != '--']
    out, work = Path('/content/out'), Path('/content/work')
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('POC_OUT', str(out))
    os.environ.setdefault('POC_WORK', str(work))
    os.environ['BED_SCRATCH'] = '/content/scratch'
    rc = 1
    try:
        log = out / 'k12_setup.log'
        step('pip deps')
        sh('pip install -q huggingface_hub requests pytest', log)
        step(f'opencode {OPENCODE_VERSION}')
        install_opencode(log)
        ensure_python_tools(log)
        if not args.skip_preflight:
            step('preflight (stub permissions)')
            r = sh([sys.executable, str(POC / 'preflight.py'), '/content/preflight'], log, check=False)
            (out / 'preflight.txt').write_text(r.stdout + r.stderr, encoding='utf-8')
            print('[k12] ' + (r.stdout.strip().splitlines() or ['PREFLIGHT no output'])[-1][:600], flush=True)
        step('llama.cpp CUDA build (k1)')
        import k1_llama as K
        binary = K._build_llama(work, out, K.DEFAULT_REF, 'cuda')
        step('download model + draft + lora')
        model = K._download_quant(work, QUANT)
        draft = K._download_draft(work)
        lora = download_lora(work)
        step('extract jobs (VM disk only)')
        jobs_dir = Path('/content/jobs')
        jobs_dir.mkdir(exist_ok=True)
        with tarfile.open(POC / 'jobs.tgz') as tf:
            tf.extractall(jobs_dir, filter='data')
        step('bed.py')
        cmd = [sys.executable, '-u', str(POC / 'bed.py'), '--llama-server', str(binary), '--model', str(model),
               '--draft', str(draft), '--lora', str(lora), '--jobs-dir', str(jobs_dir), '--out', str(out), *bed_args]
        rc = subprocess.run(cmd, cwd=POC).returncode
        step('tar results')
        res = out / 'res'
        if res.is_dir():
            sh(f'tar czf {out}/res.tgz -C {out} res --exclude=node_modules --exclude=.git', log, check=False)
    except Exception:
        traceback.print_exc()
        (out / 'k12_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        if not (out / 'DONE').exists():   # bed.py writes its own; make sure the marker exists when setup failed
            (out / 'DONE').write_text('setup-failed\n', encoding='utf-8')
        rc = 1
    finally:
        (out / 'k12_bed.DONE').write_text(f'{rc}\n', encoding='utf-8')
        print(f'[k12] DONE rc={rc}', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
