"""Strata benchmark harness for Qwen4-35B-A3B on CUDA (q4_lite)."""

import argparse
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parent
NAME = 'k2_strata'
STRATA_REPO = 'https://github.com/Niko1221/Strata'
MODEL_REPO = 'unsloth/Qwen4-35B-A3B-GGUF'
DFLASH2_REPO = 'RadixArk/Qwen4-35B-A3B-Dflash2'
MTP_GGUF_FILE = 'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'  # strata-ref/docs/QWEN4_35B.md:82,181
PORT = 18301
CELLS = tuple(
    f'{quant}.{variant}.s{slots}'
    for quant in ('IQ2_XXS', 'IQ3_XXS', 'Q4_K_XL')
    for slots in (4, 8, 1)
    for variant in ('none', 'mtp4', 'df6', 'df8')
)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-min', type=float, default=150)
    parser.add_argument('--vram-gib', type=float, default=15.0)
    parser.add_argument('--only', metavar='CELL,...')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args(argv)
    if not math.isfinite(args.budget_min) or args.budget_min < 0:
        parser.error('--budget-min must be finite and nonnegative')
    if not math.isfinite(args.vram_gib) or args.vram_gib <= 0:
        parser.error('--vram-gib must be finite and positive')
    selected = set(CELLS) if args.only is None else set(args.only.split(','))
    unknown = selected.difference(CELLS)
    if unknown:
        parser.error('unknown cells: ' + ', '.join(sorted(unknown)))
    args.cells = [cell for cell in CELLS if cell in selected]
    return args


def read_results(path):
    rows = {}
    if path.exists():
        with path.open(encoding='utf-8', errors='replace') as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or row.get('cell') not in CELLS:
                    continue
                cell = row['cell']
                if rows.get(cell, {}).get('ok') is not True:
                    rows[cell] = row
    return rows


def append_result(path, row):
    line = json.dumps(row)
    with path.open('a+b') as f:
        if f.tell():
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b'\n':
                f.write(b'\n')
        f.write((line + '\n').encode('utf-8'))
    print('RESULT ' + line, flush=True)


def write_summary(out, cells, rows):
    lines = ['cell\tstatus\tcode tok/s\tprose tok/s\tmix tok/s\tVRAM MiB\terror']
    for cell in cells:
        row = rows.get(cell, {})
        status = 'ok' if row.get('ok') is True else 'failed' if row else 'not run'
        rates = [str(row.get('sets', {}).get(name, {}).get('agg_tps', '-'))
                 for name in ('code', 'prose', 'mix')]
        detail = ' '.join(str(row.get('err', '')).split())
        lines.append('\t'.join([cell, status, *rates,
                                str(row.get('vram_peak_mib', '-')), detail]))
    summary = '\n'.join(lines) + '\n'
    (out / f'{NAME}.summary.txt').write_text(summary, encoding='utf-8')
    print(summary, end='', flush=True)
    (out / f'{NAME}.DONE').write_text('', encoding='utf-8')


def log_tail(path):
    try:
        with path.open('rb') as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - 1600))
            return f.read().decode('utf-8', errors='replace')[-400:]
    except OSError:
        return ''


def run_cells(out, cells, deadline, measure):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{NAME}.jsonl'
    rows = {}
    failed = False
    try:
        rows = read_results(path)
        for cell in cells:
            if time.monotonic() >= deadline:
                break
            if rows.get(cell, {}).get('ok') is True:
                continue
            log = out / f'{cell}.log'
            try:
                log.write_text('', encoding='utf-8')
                row = {**measure(cell, log), 'cell': cell, 'ok': True}
            except Exception as exc:
                row = {'cell': cell, 'ok': False, 'err': log_tail(log) or str(exc)[-400:]}
                failed = True
            append_result(path, row)
            rows[cell] = row
    finally:
        write_summary(out, cells, rows)
    return not failed


def wait_health(http, url, timeout=900, proc=None):
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f'server exited with code {proc.returncode}')
        try:
            with http.open(url, timeout=min(2, remaining)) as response:
                if response.status == 200:
                    return
        except (URLError, OSError):
            pass
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    raise TimeoutError(f'health check timed out: {url}')


def measure_http(run, base, health_path, model, prompts, slots, extra, proc=None):
    http = build_opener(ProxyHandler({}))
    wait_health(http, base + health_path, proc=proc)
    body = {
        'model': model, 'messages': [{'role': 'user', 'content': 'Say hello.'}],
        'max_tokens': 48, 'temperature': 0, 'stream': False, **extra,
    }
    request = Request(base + '/v1/chat/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
    with http.open(request, timeout=120) as response:
        if not json.load(response).get('choices'):
            raise RuntimeError('warm-up returned no choices')
    result = run(base, model, prompts, slots, max_tokens=512, reps=1, extra=extra)
    for name in ('code', 'prose', 'mix'):
        errors = result['sets'][name]['errors']
        if errors:
            raise RuntimeError(f'loadgen {name}: {errors}')
    return result


def nvidia_smi_query(field):
    res = subprocess.run(
        ['nvidia-smi', f'--query-gpu={field}', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip().splitlines()[0].strip()


def get_vram_used_mib():
    try:
        return float(nvidia_smi_query('memory.used'))
    except Exception:
        return 0.0


def start_blocker(vram_gib):
    code = (
        'import time, torch\n'
        'torch.cuda.init()\n'
        '_ = torch.empty(1, dtype=torch.uint8, device="cuda")\n'
        'free_b, _ = torch.cuda.mem_get_info(0)\n'
        f'keep_b = int({vram_gib} * (1024 ** 3))\n'
        'alloc_b = max(0, free_b - keep_b)\n'
        'buf = torch.empty(alloc_b, dtype=torch.uint8, device="cuda") if alloc_b > 0 else None\n'
        'print(f"READY {alloc_b / (1024 * 1024):.2f}", flush=True)\n'
        'try:\n'
        '    while True:\n'
        '        time.sleep(1.0)\n'
        'except KeyboardInterrupt:\n'
        '    pass\n'
    )
    popen_kw = {'stdout': subprocess.PIPE, 'stderr': subprocess.PIPE, 'text': True}
    if os.name != 'nt':
        popen_kw['start_new_session'] = True
    proc = subprocess.Popen([sys.executable, '-c', code], **popen_kw)
    line = proc.stdout.readline().strip() if proc.stdout else ''
    if not line.startswith('READY '):
        err = proc.stderr.read() if proc.stderr else ''
        proc.kill()
        raise RuntimeError(f'VRAM blocker failed: {line} {err}')
    return proc, float(line.split()[1])


def _safe_killpg_target(pid, getpgid=None):
    if getpgid is None:
        if os.name == 'nt':
            return None
        getpgid = os.getpgid
    pgid = getpgid(pid)
    return pgid if pgid != getpgid(0) else None


def stop_proc_tree(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        pgid = _safe_killpg_target(proc.pid)
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            pgid = _safe_killpg_target(proc.pid)
            if pgid is not None:
                os.killpg(pgid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


def wait_vram_free(baseline_mib, timeout_s=30.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if get_vram_used_mib() <= baseline_mib + 128.0:
            return
        time.sleep(0.5)


def run_logged(cmd, logf, cwd=None):
    logf.write(f"+ {' '.join(map(str, cmd))}\n")
    logf.flush()
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None, stdout=logf, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'command failed ({res.returncode}): {" ".join(map(str, cmd))}')


def patch_iq_kernels_text(text):
    """Fallback for PR 7896 conflict: add X(16) X(17) X(22) to both branches of STRATA_D_FMTS."""
    lines = text.splitlines(keepends=True)
    out = []
    in_macro = False
    changed = 0
    for line in lines:
        if 'STRATA_D_FMTS' in line and '#define' in line:
            in_macro = True
        if in_macro:
            if 'X(' in line and 'X(16)' not in line:
                if line.rstrip().endswith('\\'):
                    pos = line.rfind('\\')
                    line = line[:pos].rstrip() + ' X(16) X(17) X(22) ' + line[pos:]
                else:
                    nl = '\n' if line.endswith('\n') else ''
                    line = line.rstrip('\r\n') + ' X(16) X(17) X(22)' + nl
                changed += 1
            if not line.rstrip().endswith('\\'):
                in_macro = False
        out.append(line)
    if changed == 0:
        raise RuntimeError('could not locate STRATA_D_FMTS branches to patch PR 7896')
    return ''.join(out)


def find_strata_binary(repo):
    for rel in ('build-q4lite/strata', 'build-q4lite/bin/strata'):
        p = repo / rel
        if p.is_file():
            return p
    return None


def ensure_strata_built(work, out):
    repo = work / 'Strata'
    marker = repo / '.k2_prepared.json'
    build_log = out / 'k2_build.log'
    with build_log.open('a', encoding='utf-8') as logf:
        if not repo.exists():
            run_logged(['git', 'clone', STRATA_REPO, str(repo)], logf)
        if not marker.exists():
            run_logged(['git', '-C', str(repo), 'config', 'user.name', 'strata-bench'], logf)
            run_logged(['git', '-C', str(repo), 'config', 'user.email', 'strata-bench@local'], logf)
            run_logged(['git', '-C', str(repo), 'fetch', 'origin', 'pull/7927/head'], logf)
            m7927 = subprocess.run(
                ['git', '-C', str(repo), 'merge', '--no-edit', 'FETCH_HEAD'],
                stdout=logf, stderr=subprocess.STDOUT, text=True,
            )
            if m7927.returncode == 0:
                method = 'merge_7927'
            else:
                run_logged(['git', '-C', str(repo), 'merge', '--abort'], logf)
                run_logged(['git', '-C', str(repo), 'checkout', '-B', 'pr7927', 'FETCH_HEAD'], logf)
                method = 'checkout_7927'

            run_logged(['git', '-C', str(repo), 'fetch', 'origin', 'pull/7896/head'], logf)
            m7896 = subprocess.run(
                ['git', '-C', str(repo), 'merge', '--no-edit', 'FETCH_HEAD'],
                stdout=logf, stderr=subprocess.STDOUT, text=True,
            )
            if m7896.returncode == 0:
                method += '+merge_7896'
            else:
                run_logged(['git', '-C', str(repo), 'merge', '--abort'], logf)
                iq_cu = repo / 'engine' / 'src' / 'kernels' / 'cuda' / 'iq_kernels.cu'
                iq_cu.write_text(patch_iq_kernels_text(iq_cu.read_text(encoding='utf-8')), encoding='utf-8')
                run_logged(['git', '-C', str(repo), 'add', str(iq_cu)], logf)
                run_logged(['git', '-C', str(repo), 'commit', '--no-edit', '-m', 'Apply PR 7896 IQ2 formats'], logf)
                method += '+patch_7896'

            commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
            marker.write_text(json.dumps({'commit': commit, 'method': method}), encoding='utf-8')
        else:
            meta = json.loads(marker.read_text(encoding='utf-8'))
            commit, method = meta['commit'], meta['method']

        binary = find_strata_binary(repo)
        if binary is None:
            arch = nvidia_smi_query('compute_cap').replace('.', '')
            nproc = str(os.cpu_count() or 4)
            if shutil.which('ninja') is None:  # Colab image has no Ninja (12-07 run: CMake could not find it)
                run_logged([sys.executable, '-m', 'pip', 'install', '-q', 'ninja'], logf, cwd=repo)
            # strata-ref/docs/QWEN4_35B.md:10-14, strata-ref/engine/CMakeLists.txt:14,95,166,182
            run_logged([
                'cmake', '-S', 'engine', '-B', 'build-q4lite', '-G', 'Ninja',
                '-DCMAKE_BUILD_TYPE=Release',
                '-DSTRATA_ENABLE_CUDA=ON',
                '-DSTRATA_NATIVE_EXPERTS=ON',
                '-DSTRATA_BUILD_TESTS=OFF',
                f'-DCMAKE_CUDA_ARCHITECTURES={arch}',
                '-DSTRATA_GEOMETRY=q4_lite',
            ], logf, cwd=repo)
            run_logged([
                'cmake', '--build', 'build-q4lite', '--target', 'strata', '-j', nproc,
            ], logf, cwd=repo)
            binary = find_strata_binary(repo)
            if binary is None:
                raise FileNotFoundError('strata binary not found after build')
    return repo, binary, {'commit': commit, 'git_method': method}


def prepare_quant(work, repo, quant, log):
    from huggingface_hub import hf_hub_download

    models_dir = work / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    f1 = f'UD-{quant}/Qwen4-35B-A3B-UD-{quant}-00001-of-00002.gguf'
    f2 = f'UD-{quant}/Qwen4-35B-A3B-UD-{quant}-00002-of-00002.gguf'
    shard1 = Path(hf_hub_download(repo_id=MODEL_REPO, filename=f1, local_dir=str(models_dir)))
    shard2 = Path(hf_hub_download(repo_id=MODEL_REPO, filename=f2, local_dir=str(models_dir)))

    prep_dir = work / 'prep' / quant
    prep_dir.mkdir(parents=True, exist_ok=True)
    trunk = prep_dir / 'trunk40.gguf'
    pack_dir = prep_dir / 'pack'
    profile = prep_dir / 'expert-profile.bin'

    with log.open('a', encoding='utf-8') as logf:
        if not trunk.is_file():
            # strata-ref/terminal/tools/qwen4_split_gguf.py:80-81, strata-ref/docs/QWEN4_35B.md:23-25
            run_logged([
                sys.executable, str(repo / 'terminal' / 'tools' / 'qwen4_split_gguf.py'),
                '--gguf', str(shard1), '--out', str(trunk),
            ], logf, cwd=repo)
        if not (pack_dir / 'native_experts.txt').is_file():
            # strata-ref/terminal/tools/iq_pack.py:652-656, strata-ref/docs/QWEN4_35B.md:27-28
            run_logged([
                sys.executable, str(repo / 'terminal' / 'tools' / 'iq_pack.py'),
                '--gguf', str(trunk), '--out', str(pack_dir), '--compat-bf16',
            ], logf, cwd=repo)
        if not profile.is_file():
            # strata-ref/terminal/tools/make_profile.py:105-111, strata-ref/docs/QWEN4_35B.md:59
            run_logged([
                sys.executable, str(repo / 'terminal' / 'tools' / 'make_profile.py'),
                '--no-base', '--n-layer', '40', '--n-expert', '256', '--out', str(profile),
            ], logf, cwd=repo)
    return {'shard1': shard1, 'shard2': shard2, 'trunk': trunk, 'pack': pack_dir, 'profile': profile}


def prepare_mtp(work, repo, log):
    from huggingface_hub import hf_hub_download

    models_dir = work / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    mtp_gguf = Path(hf_hub_download(repo_id=MODEL_REPO, filename=MTP_GGUF_FILE, local_dir=str(models_dir)))
    mtp_dir = work / 'prep' / 'mtp_rt'
    if not mtp_dir.is_dir() or not any(mtp_dir.iterdir()):
        mtp_dir.mkdir(parents=True, exist_ok=True)
        with log.open('a', encoding='utf-8') as logf:
            # strata-ref/docs/QWEN4_35B.md:181
            run_logged([
                sys.executable, str(repo / 'terminal' / 'tools' / 'mtp_qwen4_rt.py'),
                '--gguf', str(mtp_gguf), '--out', str(mtp_dir),
            ], logf, cwd=repo)
    return mtp_dir


def prepare_dflash2(work, repo, log):
    from huggingface_hub import hf_hub_download

    df_dir = work / 'models' / 'RadixArk_Qwen4-35B-A3B-Dflash2'
    df_dir.mkdir(parents=True, exist_ok=True)
    st = Path(hf_hub_download(repo_id=DFLASH2_REPO, filename='model.safetensors', local_dir=str(df_dir)))
    cfg = Path(hf_hub_download(repo_id=DFLASH2_REPO, filename='config.json', local_dir=str(df_dir)))
    out_pack = work / 'prep' / 'dflash2_q8_0.pack'
    out_pack.parent.mkdir(parents=True, exist_ok=True)
    if not out_pack.is_file():
        with log.open('a', encoding='utf-8') as logf:
            # strata-ref/terminal/tools/dflash2_pack.py:4,126-127,275 (Q8_0 is default)
            run_logged([
                sys.executable, str(repo / 'terminal' / 'tools' / 'dflash2_pack.py'),
                str(st), str(cfg), str(out_pack),
            ], logf, cwd=repo)
    return out_pack


def build_server_config(binary, prep, quant, variant, slots, engine_log, draft_path=None):
    args = [
        '--pack', str(prep['pack']),                    # strata-ref/docs/QWEN4_35B.md:42, server.py:893
        '--native', str(prep['trunk']),                 # strata-ref/docs/QWEN4_35B.md:43, server.py:893
        '--native-dense-gguf', str(prep['trunk']),      # strata-ref/docs/QWEN4_35B.md:44,55
        '--ple-gguf', str(prep['shard2']),              # strata-ref/docs/QWEN4_35B.md:45,56
        '--expert-profile', str(prep['profile']),       # strata-ref/docs/QWEN4_35B.md:46
        '--expert-cache', 'auto',                       # strata-ref/docs/QWEN4_35B.md:47,124
        '--prefill', '4096',                            # strata-ref/docs/QWEN4_35B.md:47
        '--max-context', str(12288 * slots),            # strata-ref/docs/QWEN4_35B.md:48,108-112, server.py:898
        '--kv', 'int8',                                 # strata-ref/docs/QWEN4_35B.md:73,85,93, qwen4_kind.py:375
        '--vram-reserve-mib', '512',                    # strata-ref/docs/QWEN4_35B.md:49, server.py:4102
    ]
    env = {
        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',              # strata-ref/docs/QWEN4_35B.md:51, server.py:4416
        'STRATA_NO_ARENA_THP': '1',                     # strata-ref/docs/QWEN4_35B.md:51
    }
    if variant == 'none':
        drafting, mtp = 'off', False                    # strata-ref/terminal/serve/server.py:4043,4090
    elif variant == 'mtp4':
        drafting, mtp = 'mtp', True                     # strata-ref/terminal/serve/server.py:4043
        args += [
            '--mtp', str(draft_path),                   # strata-ref/docs/QWEN4_35B.md:182, qwen4_kind.py:345
            '--spec', '4',                              # strata-ref/docs/QWEN4_35B.md:182, qwen4_kind.py:234
            '--spec-min-p', '0.5',                      # strata-ref/terminal/serve/qwen4_kind.py:234
        ]
        if slots > 1:
            args.append('--batch-mtp')                  # strata-ref/terminal/serve/qwen4_kind.py:207, server.py:1904
    elif variant in ('df6', 'df8'):
        drafting, mtp = 'dflash2', False                # strata-ref/test_drafting_q4_lite.py:13-14, server.py:4043
        env['STRATA_DF2_HEAD'] = 'native'               # strata-ref/test_drafting_q4_lite.py:14
        env['STRATA_DRAFT_LOG'] = '1'                   # DFlash2 per-request draft log (brief; generate.cpp:23976)
        args += [
            '--draft', 'dflash2',                       # strata-ref/test_drafting_q4_lite.py:15, server.py:3989
            '--draft-model', str(draft_path),           # strata-ref/test_drafting_q4_lite.py:15
            '--draft-tap', 'block-input',               # strata-ref/docs/QWEN4_35B.md:305,311
            '--spec', variant[2:],                      # strata-ref/test_drafting_q4_lite.py:15, server.py:4035
            '--draft-conf', '0.35',                     # strata-ref/terminal/serve/server.py:4035,4068
        ]
        # Omit --batch-mtp for df6/df8: qwen4_kind.py:205-208 strips --batch-mtp and clobbers --spec when mtp=False.
    else:
        raise ValueError(f'unknown variant: {variant}')

    return {
        'exe': str(binary),
        'arch': 'qwen4exp',                             # strata-ref/test_drafting_q4_lite.py:13
        'model_name': f'Qwen4-35B-A3B-{quant}',         # strata-ref/test_drafting_q4_lite.py:13
        'backend': 'cuda',                              # strata-ref/test_drafting_q4_lite.py:13
        'gpu': [0],                                     # strata-ref/terminal/serve/server.py:4415
        'cwd': str(binary.parent.parent),
        'log': str(engine_log),                         # strata-ref/terminal/serve/server.py:923
        'tokenizer': str(prep['pack'] / 'tokenizer'),   # strata-ref/terminal/serve/server.py:10061
        'reasoning_effort': 'none',                     # strata-ref/terminal/serve/server.py:10308, qwen4_kind.py:520
        'drafting': drafting,
        'mtp': mtp,
        'args': args,
        'env': env,
    }


def fetch_json(http, url):
    try:
        with http.open(url, timeout=5) as resp:
            if resp.status == 200:
                return json.load(resp)
    except Exception:
        pass
    return None


def parse_engine_log(text, metrics=None):
    extra = {}
    eng = (metrics or {}).get('engine') or {}
    totals = (metrics or {}).get('totals') or {}

    if isinstance(eng.get('expert_slots'), int):
        extra['experts_resident'] = eng['expert_slots']
    m = re.search(r'expert cache\s+(\d+)\s*(?:/|of)\s*(\d+)\s*slots', text, re.I)
    if m:
        extra['experts_resident'] = int(m.group(1))
        extra['experts_total'] = int(m.group(2))
    else:
        m = re.search(r'INFO\s+.*?expert_slots=(\d+)', text)
        if m:
            extra.setdefault('experts_resident', int(m.group(1)))
        m2 = re.search(r'expert cache\s+(\d+)\s+slots', text, re.I)
        if m2:
            extra.setdefault('experts_resident', int(m2.group(1)))
    if 'experts_resident' in extra and 'experts_total' not in extra:
        extra['experts_total'] = 40 * 256  # strata-ref/docs/QWEN4_35B.md:124

    if isinstance(totals.get('drafts_offered'), int):
        extra['drafts_offered'] = totals['drafts_offered']
    if isinstance(totals.get('drafts_accepted'), int):
        extra['drafts_accepted'] = totals['drafts_accepted']

    matches = re.findall(
        r'strata draft: request \d+ drafter=(\w+) window<=\d+ tokens=(\d+) rounds=(\d+) decode_ms=([\d.]+) keep_ms=([\d.]+)',
        text,
    )
    if matches:
        total_tokens = sum(int(m[1]) for m in matches)
        total_rounds = sum(int(m[2]) for m in matches)
        total_keep_ms = sum(float(m[4]) for m in matches)
        if total_rounds > 0:
            extra['tokens_per_round'] = total_tokens / total_rounds
            extra['keep_ms_per_round'] = total_keep_ms / total_rounds
            extra['draft_rounds'] = total_rounds
            extra['draft_requests'] = len(matches)
    return extra


def draft_turned_off_reason(variant, log_text, metrics, loadgen_res):
    if variant == 'none':
        return None
    totals = (metrics or {}).get('totals') or {}
    offered = int(totals.get('drafts_offered') or 0)
    draft_block = (loadgen_res or {}).get('draft') or {}
    timings_draft = sum(int((v or {}).get('draft_n') or 0) for v in draft_block.values())
    if offered > 0 or timings_draft > 0:
        return None
    for line in reversed(log_text.splitlines()):
        low = line.lower()
        if any(tok in low for tok in ('draft', 'dflash', 'mtp', 'batch-mtp', 'slot drafts', 'refused')):
            return line.strip()
    return 'engine produced 0 draft tokens for ' + variant


def maybe_clean_quant(work, prev_quant):
    if not prev_quant:
        return
    if shutil.disk_usage(work).free >= 60 * 1024 ** 3:
        return
    shutil.rmtree(work / 'prep' / prev_quant, ignore_errors=True)
    shutil.rmtree(work / 'models' / f'UD-{prev_quant}', ignore_errors=True)


def init_live_context(work, out, vram_gib):
    prompts = json.loads((ROOT / 'prompts.json').read_text(encoding='utf-8'))
    repo, binary, git_meta = ensure_strata_built(work, out)
    idle_mib = get_vram_used_mib()
    blocker_proc, blocker_mib = start_blocker(vram_gib)
    baseline_mib = get_vram_used_mib()
    return {
        'work': work,
        'out': out,
        'repo': repo,
        'binary': binary,
        'git_meta': git_meta,
        'prompts': prompts,
        'idle_mib': idle_mib,
        'blocker_proc': blocker_proc,
        'blocker_mib': blocker_mib,
        'baseline_mib': baseline_mib,
        'active_quant': None,
        'preps': {},
        'mtp_dir': None,
        'df2_pack': None,
    }


def live_cell(cell, log, ctx):
    from loadgen import run as loadgen_run

    quant, variant, slots_s = cell.split('.')
    slots = int(slots_s[1:])
    work, out, repo, binary = ctx['work'], ctx['out'], ctx['repo'], ctx['binary']
    if ctx['active_quant'] and ctx['active_quant'] != quant:
        maybe_clean_quant(work, ctx['active_quant'])
    ctx['active_quant'] = quant

    if quant not in ctx['preps']:
        ctx['preps'][quant] = prepare_quant(work, repo, quant, log)
    prep = ctx['preps'][quant]

    draft_path = None
    if variant == 'mtp4':
        if ctx['mtp_dir'] is None:
            ctx['mtp_dir'] = prepare_mtp(work, repo, log)
        draft_path = ctx['mtp_dir']
    elif variant in ('df6', 'df8'):
        if ctx['df2_pack'] is None:
            ctx['df2_pack'] = prepare_dflash2(work, repo, log)
        draft_path = ctx['df2_pack']

    engine_log = out / f'{cell}.engine.log'
    engine_log.write_text('', encoding='utf-8')
    cfg = build_server_config(binary, prep, quant, variant, slots, engine_log, draft_path)
    cfg_path = out / f'{cell}.cfg.json'
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')

    # strata-ref/terminal/serve/server.py:9868-9889
    cmd = [
        sys.executable, '-m', 'serve.server',
        '--engine', 'strata',
        '--config', str(cfg_path),
        '--host', '127.0.0.1',
        '--port', str(PORT),
    ]
    if slots > 1:
        cmd += ['--parallel', str(slots)]

    # strata-ref/terminal/serve/qwen4_dialect.py:41,62,72 (thinking off)
    extra_req = {'chat_template_kwargs': {'enable_thinking': False}}
    base = f'http://127.0.0.1:{PORT}'
    peak_mib = [0.0]
    stop_sample = threading.Event()

    def sampler():
        while not stop_sample.is_set():
            used = get_vram_used_mib()
            eng_mib = max(0.0, used - ctx['blocker_mib'] - ctx['idle_mib'])
            if eng_mib > peak_mib[0]:
                peak_mib[0] = eng_mib
            stop_sample.wait(0.5)

    sampler_t = threading.Thread(target=sampler, daemon=True)
    sampler_t.start()
    proc = None
    try:
        with log.open('a', encoding='utf-8') as logf:
            popen_kw = {'cwd': str(repo / 'terminal'), 'stdout': logf, 'stderr': subprocess.STDOUT}
            if os.name != 'nt':
                popen_kw['start_new_session'] = True
            proc = subprocess.Popen(cmd, **popen_kw)

            res = measure_http(
                loadgen_run, base, '/health', f'Qwen4-35B-A3B-{quant}',
                ctx['prompts'], slots, extra_req, proc=proc,
            )
            http = build_opener(ProxyHandler({}))
            status_json = fetch_json(http, base + '/v1/status')
            metrics_json = fetch_json(http, base + '/metrics')
    except Exception:
        eng_tail = log_tail(engine_log)
        if eng_tail:
            with log.open('a', encoding='utf-8') as logf:
                logf.write('\n[engine_log]\n' + eng_tail + '\n')
        raise
    finally:
        stop_sample.set()
        sampler_t.join(timeout=2)
        stop_proc_tree(proc)
        wait_vram_free(ctx['baseline_mib'])

    eng_text = engine_log.read_text(encoding='utf-8', errors='replace') if engine_log.is_file() else ''
    srv_text = log.read_text(encoding='utf-8', errors='replace') if log.is_file() else ''
    combined_log = srv_text + '\n' + eng_text

    if slots > 1 and status_json:
        serving = int((status_json.get('concurrency') or {}).get('serving') or 1)
        if serving < slots:
            msg = next((ln.strip() for ln in reversed(combined_log.splitlines())
                        if any(k in ln.lower() for k in ('parallel', 'batch', 'slot', 'refused'))),
                       f'requested {slots} slots, engine serving {serving}')
            with log.open('a', encoding='utf-8') as logf:
                logf.write('\n' + msg + '\n')
            raise RuntimeError(msg)

    draft_err = draft_turned_off_reason(variant, combined_log, metrics_json, res)
    if draft_err:
        with log.open('a', encoding='utf-8') as logf:
            logf.write('\n' + draft_err + '\n')
        raise RuntimeError(draft_err)

    extra_fields = parse_engine_log(combined_log, metrics_json)
    return {
        **res,
        **extra_fields,
        **ctx['git_meta'],
        'vram_peak_mib': round(peak_mib[0], 1),
    }


def selftest():
    failed, passed, pending = CELLS[0], CELLS[1], CELLS[2]
    args = parse_args(['--only', f'{passed},{failed}'])
    assert len(CELLS) == 36 and args.cells == [failed, passed]
    assert CELLS[4].endswith('.s8') and CELLS[8].endswith('.s1')

    # Verify helper parsing, patch fallback, and config construction without GPU or network.
    patched = patch_iq_kernels_text('#define STRATA_D_FMTS \\\n  X(1) \\\n  X(2)\n')
    assert patched.count('X(16) X(17) X(22)') == 2
    parsed = parse_engine_log(
        'INFO expert_slots=8192\n'
        'strata draft: request 1 drafter=dflash2 window<=8 tokens=100 rounds=40 decode_ms=2500.0 keep_ms=80.0 (2.000 per round)\n'
        'strata draft: request 2 drafter=dflash2 window<=8 tokens=60 rounds=20 decode_ms=1200.0 keep_ms=40.0 (3.000 per round)\n',
        {'engine': {'expert_slots': 8192}, 'totals': {'drafts_offered': 100, 'drafts_accepted': 60}},
    )
    assert parsed['experts_resident'] == 8192 and parsed['experts_total'] == 10240
    assert abs(parsed['tokens_per_round'] - 160 / 60) < 1e-9
    assert abs(parsed['keep_ms_per_round'] - 120 / 60) < 1e-9
    assert parsed['draft_rounds'] == 60 and parsed['draft_requests'] == 2
    empty_parsed = parse_engine_log('INFO expert_slots=8192\n')
    assert not any(k in empty_parsed for k in ('tokens_per_round', 'keep_ms_per_round', 'draft_rounds', 'draft_requests'))
    assert draft_turned_off_reason('df6', 'engine: draft disabled for batch', {'totals': {'drafts_offered': 0}}, {})
    assert draft_turned_off_reason('df6', '', {'totals': {'drafts_offered': 10}}, {}) is None
    cfg_df = build_server_config(
        Path('/tmp/strata'),
        {'pack': Path('/tmp/p'), 'trunk': Path('/tmp/t.gguf'), 'shard2': Path('/tmp/s2.gguf'), 'profile': Path('/tmp/e.bin')},
        'IQ2_XXS', 'df6', 4, Path('/tmp/e.log'), Path('/tmp/df2.pack'),
    )
    assert '--max-context' in cfg_df['args'] and '49152' in cfg_df['args']
    assert '--draft-tap' in cfg_df['args'] and 'block-input' in cfg_df['args']
    assert '--batch-mtp' not in cfg_df['args']
    assert cfg_df['env']['STRATA_DF2_HEAD'] == 'native' and cfg_df['env']['STRATA_DRAFT_LOG'] == '1'
    cfg_mtp4 = build_server_config(
        Path('/tmp/strata'),
        {'pack': Path('/tmp/p'), 'trunk': Path('/tmp/t.gguf'), 'shard2': Path('/tmp/s2.gguf'), 'profile': Path('/tmp/e.bin')},
        'IQ2_XXS', 'mtp4', 4, Path('/tmp/e.log'), Path('/tmp/mtp'),
    )
    assert '--batch-mtp' in cfg_mtp4['args'] and 'STRATA_DRAFT_LOG' not in cfg_mtp4['env']
    cfg_mtp1 = build_server_config(
        Path('/tmp/strata'),
        {'pack': Path('/tmp/p'), 'trunk': Path('/tmp/t.gguf'), 'shard2': Path('/tmp/s2.gguf'), 'profile': Path('/tmp/e.bin')},
        'IQ2_XXS', 'mtp4', 1, Path('/tmp/e.log'), Path('/tmp/mtp'),
    )
    assert '--batch-mtp' not in cfg_mtp1['args']

    assert _safe_killpg_target(42, getpgid=lambda pid: 100) is None
    assert _safe_killpg_target(42, getpgid=lambda pid: 100 if pid == 0 else 200) == 200
    if os.name != 'nt':
        assert _safe_killpg_target(os.getpid()) is None
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        try:
            stop_proc_tree(child)
            assert child.poll() is not None
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    state = {'health': 0, 'warmups': 0, 'streams': 0}
    diagnostic = 'x' * 420 + '\nengine refused draft\n'

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, data, content_type='application/json'):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != '/health':
                self.reply(404, b'{}')
                return
            state['health'] += 1
            self.reply(503 if state['health'] == 1 else 200, b'{}')

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.reply(404, b'{}')
                return
            body = json.load(io.BytesIO(self.rfile.read(int(self.headers['Content-Length']))))
            if body['stream']:
                state['streams'] += 1
                chunks = [
                    {'choices': [{'delta': {'content': 'hello'}}]},
                    {'choices': [{'delta': {'content': ' world'}, 'finish_reason': 'stop'}]},
                    {'choices': [], 'usage': {'completion_tokens': 2}},
                ]
                data = ''.join('data: ' + json.dumps(chunk) + '\n\n' for chunk in chunks)
                self.reply(200, (data + 'data: [DONE]\n\n').encode(), 'text/event-stream')
            else:
                state['warmups'] += 1
                if state['warmups'] == 1:
                    self.reply(500, b'{"error":"engine refused draft"}')
                else:
                    self.reply(200, b'{"choices":[{"message":{"content":"hello"}}]}')

    try:
        from loadgen import run
    except ImportError:
        def run(base, model, prompts, conc, max_tokens=512, reps=1, extra=None):
            body = {'model': model, 'messages': [{'role': 'user', 'content': prompts['code'][0]['text']}],
                    'stream': True, 'max_tokens': max_tokens, **(extra or {})}
            request = Request(base + '/v1/chat/completions', data=json.dumps(body).encode(),
                              headers={'Content-Type': 'application/json'})
            with build_opener(ProxyHandler({})).open(request, timeout=2) as response:
                assert b'data: [DONE]' in response.read()
            stats = {'agg_tps': 2, 'per_req_tps': 1, 'ttft_s': 0.1,
                     'tokens': 2, 'wall_s': 1, 'errors': 0}
            return {'conc': conc, 'reps': reps, 'sets': dict.fromkeys(('code', 'prose', 'mix'), stats),
                    'draft': None, 'samples': ['hello world']}

    prompts = json.loads((ROOT / 'prompts.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory(dir=ROOT) as directory, ThreadingHTTPServer(('127.0.0.1', 0), Stub) as server:
        out = Path(directory)
        base = f'http://127.0.0.1:{server.server_port}'
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        attempts = []

        def measure(cell, log):
            attempts.append(cell)
            if len(attempts) == 1:
                log.write_bytes(diagnostic.encode('utf-8'))
            return measure_http(run, base, '/health', 'stub', prompts, int(cell.rsplit('.s', 1)[1]), {})

        try:
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                ok = run_cells(out, args.cells, time.monotonic() + 50, measure)
                assert not ok
                path = out / f'{NAME}.jsonl'
                rows = read_results(path)
                assert rows[failed]['ok'] is False and rows[failed]['err'] == diagnostic[-400:]
                assert rows[passed]['ok'] is True
                with path.open('a', encoding='utf-8') as f:
                    f.write('{invalid')
                ok = run_cells(out, args.cells, time.monotonic() + 50, measure)
                assert ok
                run_cells(out, [*args.cells, pending], time.monotonic(), measure)
            assert attempts == [failed, passed, failed]
            rows = read_results(path)
            assert all(rows[cell]['ok'] is True for cell in args.cells)
            results = [line[7:] for line in stdout.getvalue().splitlines() if line.startswith('RESULT ')]
            assert len(results) == 3 and results == [line for line in path.read_text().splitlines()
                                                    if line != '{invalid']
            assert state['health'] == 4 and state['warmups'] == 3 and state['streams'] >= 2
            summary = (out / f'{NAME}.summary.txt').read_text(encoding='utf-8')
            assert len(summary.splitlines()) == 4 and f'{pending}\tnot run\t' in summary
            assert (out / f'{NAME}.DONE').is_file()
        finally:
            server.shutdown()
            thread.join()
    print('k2_strata selftest OK')


def main(argv=None):
    started = time.monotonic()
    args = parse_args(argv)
    if args.list:
        print('\n'.join(args.cells))
        return 0
    if args.selftest:
        selftest()
        return 0

    out = Path(os.environ.get('POC_OUT', '/content/out'))
    work = Path(os.environ.get('POC_WORK', '/content/work'))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    deadline = started + 60 * args.budget_min
    rows = read_results(out / f'{NAME}.jsonl')
    if all(rows.get(c, {}).get('ok') is True for c in args.cells) or time.monotonic() >= deadline:
        write_summary(out, args.cells, rows)
        return 0

    blocker = None
    try:
        ctx = init_live_context(work, out, args.vram_gib)
        blocker = ctx['blocker_proc']
        ok = run_cells(out, args.cells, deadline, lambda cell, log: live_cell(cell, log, ctx))
        return 0 if ok else 1
    except Exception as exc:
        print(f'setup failed: {exc}', file=sys.stderr, flush=True)
        write_summary(out, args.cells, read_results(out / f'{NAME}.jsonl'))
        return 1
    finally:
        stop_proc_tree(blocker)


if __name__ == '__main__':
    raise SystemExit(main())
