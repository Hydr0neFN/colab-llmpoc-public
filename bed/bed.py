"""X-set test bed driver (runs on the Colab VM; grade() also runs on the PC for the unit checks).

Input : a variants file, a job list and rounds. One llama-server is started per distinct server-arg set
        (variants that differ only in LoRA scale / harness env share it; the scale goes per request as
        "lora":[{"id":0,"scale":S}] inside LOCAL_AGENT_OPTS).
Output: <out>/rows.jsonl (one row per job x variant x round), summary.json, DONE (also when a step fails).
        Resume: cells that already have a row are skipped (infra/config rows are retried).
Grading: port of xgrade.py (tier) + rescore.py (regrade by fresh-src + patch, partial pass counts) with the
        same rules: tier = pass / near / fail, usable = pass + near.

variants.json:
  {"env": {...harness env defaults...}, "opts": {...LOCAL_AGENT_OPTS defaults...},
   "variants": [{"name": "B", "server": ["--lora", "{lora}"], "lora_scale": 0.0, "env": {...}, "opts": {...}}, ...]}
  "server" = extra llama-server args ({lora} / {model} / {draft} are substituted); "lora_scale" null = no lora field.
"""

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import harness_linux as H

NEAR_HID = 0.9
RETRY_CAUSES = ('infra', 'config')
DEFAULT_ENV = {   # d34/d35 XG0 cell; LOCAL_AGENT_MAX_STEPS = XSTEPS
    'LOCAL_AGENT_CTX': '65536', 'LOCAL_AGENT_OUT': '16384', 'LOCAL_AGENT_OC_FIX': '1',
    'LOCAL_AGENT_THINK_BUDGET': '8192', 'LOCAL_AGENT_SELFCHECK_TURNS': '0', 'LOCAL_AGENT_MAX_STEPS': '150'}
DEFAULT_OPTS = {'reasoningEffort': 'low', 'chat_template_kwargs': {'enable_thinking': True}}   # = d35 OPTS_LOW
# live lq server args (d15lib.server_argv + d8 DB2) minus the Vulkan/lanespec-only flags (--device, --lazy-mode, --load-mode)
SERVER_BASE = ('-ngl 99 -np 4 -c 98304 -fa on -ctk q5_0 -ctv q5_0 --jinja --no-webui -a lq --reasoning auto '
               '-ot per_layer_token_embd=CPU -kvu --ctx-checkpoints 4 --cache-ram 2048 '
               '--spec-type draft-dflash2 --spec-draft-n-max 3 --spec-busy-max 2')
OPTIONAL = {'--no-webui': 0, '--reasoning': 1, '-kvu': 0, '--ctx-checkpoints': 1, '--cache-ram': 1, '--spec-busy-max': 1}


# ---------------------------------------------------------------- grading (xgrade + rescore port)
def cause_of(d, run):
    st = d.get('status')
    if st == 'fail':
        return 'wrong'
    if st == 'timeout':
        return 'timeout'
    if 'Compaction summary reached the output token limit' in run:
        return 'compact-crash'
    if 'still truncated after two output token limit' in run:
        return 'cap'
    if 'ECONNREFUSED' in run or 'ECONNRESET' in run:
        return 'infra'
    if 'setup failed' in run:
        return 'setup'
    m = re.search(r'OpenCode failed \(exit \d+\): ([^\n]{0,120})', run)
    return 'agent-error: ' + m.group(1) if m else 'error-other'


def _counts(tail):
    def g(k):
        return sum(int(x) for x in re.findall(r'(\d+) ' + k, tail))
    return [g('passed'), g('passed') + g('failed') + g('errors?')]


def partial(spec, jd, work, env):
    """pytest pass counts of the visible check and of the hidden check (hidden overlaid on a copy)."""
    out = {}
    if spec.get('check') and 'pytest' in spec['check']:
        out['vis'] = _counts(H.run_check(H.bash_command(spec['check']), work, env)[1])
    hid = jd / 'hidden'
    if spec.get('hidden_check') and hid.is_dir():
        tmpd = work.parent / 'hid'
        shutil.copytree(work, tmpd, ignore=lambda _, n: [x for x in n if x == '.git'])
        shutil.copytree(hid, tmpd, dirs_exist_ok=True)
        out['hid'] = _counts(H.run_check(H.bash_command(spec['hidden_check']), tmpd, env)[1])
        shutil.rmtree(tmpd, ignore_errors=True)
    return out


def regrade(d, job, rdir, jobs_dir):
    """Apply the saved patch onto a fresh copy of the job src, run verify; returns (result, tail, partial)."""
    jd = Path(jobs_dir) / job
    try:
        spec = json.loads((jd / 'job.json').read_text(encoding='utf-8'))
    except Exception as e:
        return 'no-job', str(e)[:120], {}
    patch = Path(rdir) / (job + '.patch')
    if not patch.exists():
        return 'no-patch', '', {}
    if patch.stat().st_size == 0:
        return 'empty-patch', '', {}
    tmp = Path(tempfile.mkdtemp(prefix='rs-'))
    try:
        work, temp = tmp / 'work', tmp / 'tmp'
        temp.mkdir()
        shutil.copytree(jd / 'src', work, ignore=lambda _, n: [x for x in n if x.lower() in H.COPY_IGNORE])
        env = H.child_env(temp, work)
        if spec.get('setup'):
            rc, tail = H.run_check(H.bash_command(spec['setup']), work, env)
            if rc:
                return 'setup-fail', tail[-200:], {}
        if not (work / '.git').exists():
            H.git(work, env, 'init', '-q', '-b', 'main', '--template=')
        H.git(work, env, 'config', '--local', 'user.email', 'rs')
        H.git(work, env, 'config', '--local', 'user.name', 'rs')
        H.git(work, env, 'add', '-A')
        H.git(work, env, 'commit', '-qm', 'baseline', '--allow-empty')
        p = subprocess.run(['git', 'apply', '--binary', '--whitespace=nowarn', str(patch.resolve())],
                           cwd=work, capture_output=True, text=True)
        if p.returncode:
            return 'apply-fail', (p.stderr or '')[-200:], {}
        for rel in spec.get('protect') or []:
            src, dst = jd / 'src' / rel, work / rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
        part = partial(spec, jd, work, env)
        ver = jd / spec['verify'] if spec.get('verify') else None
        cmd = ([sys.executable, '-I', str(ver), str(work)] if ver else
               H.bash_command(spec['check']) if spec.get('check') else None)
        if not cmd:
            return 'no-check', '', part
        rc, tail = H.run_check(cmd, work, env)
        return ('pass' if rc == 0 else 'fail'), tail[-300:], part
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def read_session(db):
    """(type, parsed data) rows of the OpenCode session DB (copied first: WAL files)."""
    tmp = Path(tempfile.mkdtemp(prefix='xg-'))
    try:
        for suf in ('', '-wal', '-shm'):
            s = Path(str(db) + suf)
            if s.exists():
                shutil.copy2(s, tmp / ('opencode.db' + suf))
        c = sqlite3.connect(str(tmp / 'opencode.db'))
        msgs = [(typ, json.loads(data)) for typ, data in c.execute('select type, data from session_message order by seq')]
        c.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return msgs


def process(db, protect, check):
    """From the OpenCode session DB kept under <scratch>/tmp: turns, output tokens, how the run ended."""
    msgs = read_session(db)
    m = dict(turns=0, out_tok=0, end='clean', capped=0, tests=0, protect_writes=0)
    for typ, d in msgs:
        if typ == 'compaction' and d.get('status') == 'failed':
            m['end'] = 'compact-crash'
        if typ == 'idle' and d.get('outcome') == 'failed' and m['end'] == 'clean':
            m['end'] = 'agent-error: ' + str((d.get('error') or {}).get('type'))[:40]
        if typ != 'assistant':
            continue
        m['turns'] += 1
        m['out_tok'] += (d.get('tokens') or {}).get('output') or 0
        parts = d.get('content') or []
        if d.get('finish') == 'length' and not any(p.get('type') == 'tool' for p in parts):
            m['capped'] += 1
        for p in parts:
            if p.get('type') != 'tool':
                continue
            inp = (p.get('state') or {}).get('input') or {}
            path = str(inp.get('path') or inp.get('filePath') or '').replace('\\', '/')
            if p.get('name') in ('write', 'edit') and any(path.endswith(x) for x in protect):
                m['protect_writes'] += 1
            cmd = str(inp.get('command') or '')
            if p.get('name') == 'shell' and ('pytest' in cmd or (check and check.split()[0] in cmd and 'test' in cmd)):
                m['tests'] += 1
    return m


def tier(row):
    """pass / near / fail (xgrade.tier). near = clean end, all visible tests pass, >= NEAR_HID of the hidden tests pass."""
    if row['result'] == 'pass':
        return 'pass'
    p = row.get('partial') or {}
    v, h = p.get('vis'), p.get('hid')
    if row['end'] == 'clean' and v and v[1] and v[0] == v[1] and h and h[1] and h[0] / h[1] >= NEAR_HID:
        return 'near'
    return 'fail'


def grade(result_json, jobs_dir):
    """xgrade.grade for one harness result json (next to its .patch and _run.txt)."""
    f = Path(result_json)
    d = json.loads(f.read_text(encoding='utf-8'))
    job, rd = d['job'], f.parent
    run = (rd / '_run.txt').read_text(encoding='utf-8', errors='replace') if (rd / '_run.txt').exists() else ''
    try:
        spec = json.loads((Path(jobs_dir) / job / 'job.json').read_text(encoding='utf-8'))
    except Exception:
        spec = {}
    row = dict(job=job, status=d['status'], wall_s=d.get('wall_s'))
    if d['status'] == 'pass':
        row['result'] = 'pass'
    else:
        try:
            row['result'], _, row['partial'] = regrade(d, job, rd, jobs_dir)
        except Exception as e:
            row['result'], row['partial'] = 'regrade-error ' + repr(e)[:80], {}
    cause = cause_of(d, run)
    row['end'] = 'clean' if d['status'] in ('pass', 'fail') else ('clean' if cause == 'wrong' else cause)
    db = Path(d['work_dir']).parent / 'tmp/home/.local/share/opencode/opencode.db' if d.get('work_dir') else None
    row.update(steps=d.get('steps'), out_tokens=(d.get('tokens') or {}).get('output'), tools=d.get('tool_counts'))
    if db and db.exists():
        p = process(db, spec.get('protect') or [], spec.get('check'))
        if p['end'] != 'clean' and row['end'] in ('clean', 'error-other'):
            row['end'] = p['end']
        row.update(steps=p['turns'], out_tokens=p['out_tok'], capped=p['capped'], tests=p['tests'],
                   protect_writes=p['protect_writes'])
    row['cause'] = 'pass' if d['status'] == 'pass' else cause
    row['tier'] = tier(row)
    return row


# ---------------------------------------------------------------- llama-server
def server_args(help_text, model, draft, port):
    """Live lq args; flags the pinned llama.cpp build does not know are dropped (and returned for the log)."""
    toks, out, dropped, i = SERVER_BASE.split(), [], [], 0
    while i < len(toks):
        n = OPTIONAL.get(toks[i])
        if n is not None and toks[i] not in help_text:
            dropped.append(toks[i])
            i += 1 + n
            continue
        out.append(toks[i])
        i += 1
    if '--spec-type' in out and not draft:
        i = out.index('--spec-type')
        del out[i:i + 2]
    elif draft:
        out += ['-md', str(draft)]
    return ['-m', str(model)] + out + ['--host', '127.0.0.1', '--port', str(port)], dropped


def http(url, body=None, timeout=60):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b'null')


class Server:
    def __init__(self, binary, args, log, port):
        self.binary, self.args, self.log, self.port, self.proc = binary, args, Path(log), port, None
        self.url = f'http://127.0.0.1:{port}'

    def start(self, timeout=900):
        self.stop()
        with self.log.open('w') as lf:
            self.proc = subprocess.Popen([str(self.binary), *self.args], stdout=lf, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError('server exited %s: %s' % (self.proc.returncode, self.tail()))
            try:
                if urllib.request.urlopen(self.url + '/health', timeout=2).status == 200:
                    return round(time.time() - t0, 1)
            except Exception:
                time.sleep(1)
        raise RuntimeError('server start timeout: ' + self.tail())

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def tail(self):
        return ' | '.join(self.log.read_text(errors='replace').splitlines()[-8:])[-600:]

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.proc.pid, sig)
                    self.proc.wait(timeout=20)
                    break
                except Exception:
                    pass
        self.proc = None


def lora_probe(server):
    """The per-request lora field must change the output (greedy, 48 tokens) and /lora-adapters must list the adapter."""
    out = {'adapters': http(server.url + '/lora-adapters')}
    texts = {}
    for scale in (0.0, 1.0):
        r = http(server.url + '/completion', {'prompt': 'def fibonacci(n):', 'n_predict': 48, 'temperature': 0,
                                              'lora': [{'id': 0, 'scale': scale}]}, timeout=300)
        texts[scale] = r.get('content', '')
    out['differs'] = texts[0.0] != texts[1.0]
    return out


# ---------------------------------------------------------------- runner
def variant_opts(defaults, v):
    opts = json.loads(json.dumps({**DEFAULT_OPTS, **(defaults or {}), **(v.get('opts') or {})}))
    if v.get('lora_scale') is not None:
        opts['lora'] = [{'id': 0, 'scale': float(v['lora_scale'])}]
    return json.dumps(opts)


def dump_session(rd, job):
    """P3: raw session rows next to events.jsonl (second source for the SFT export); never fails the cell."""
    try:
        work = json.loads((rd / f'{job}.json').read_text(encoding='utf-8')).get('work_dir')
        db = Path(work).parent / 'tmp/home/.local/share/opencode/opencode.db'
        if work and db.exists():
            with (rd / 'session.jsonl').open('w', encoding='utf-8') as f:
                for typ, data in read_session(db):
                    f.write(json.dumps({'type': typ, 'data': data}) + '\n')
    except Exception as e:
        print('[bed] session dump failed', job, repr(e)[:200], flush=True)


def run_cell(args, server, v, defaults, job, rnd, res_root):
    rd = res_root / v['name'] / f'r{rnd}' / job
    if rd.exists():
        rd.rename(rd.with_name(f'{job}.old{int(time.time())}'))
    rd.mkdir(parents=True)
    env = {**os.environ, **DEFAULT_ENV, **(defaults.get('env') or {}), **(v.get('env') or {}),
           'LOCAL_AGENT_OPTS': variant_opts(defaults.get('opts'), v), 'PYTHONDONTWRITEBYTECODE': '1',
           # own scratch tree + event file per cell: concurrent cells (--lanes) never share a dir
           'BED_SCRATCH': str(Path(os.environ.get('BED_SCRATCH') or H.SCRATCH_ROOT) / f"{v['name']}-r{rnd}"),
           'LOCAL_AGENT_EVENTS': str(rd / 'events.jsonl')}
    cmd = [sys.executable, str(Path(H.__file__).resolve()), 'bakeoff', '--jobs', args.jobs_dir, '--results-dir', str(rd),
           '--only', job, '--endpoint', server.url + '/v1', '--timeout', str(args.timeout)]
    t0 = time.time()
    with (rd / '_run.txt').open('w', encoding='utf-8') as fo:
        p = subprocess.Popen(cmd, env=env, stdout=fo, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=args.timeout + 300)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = 124
    dump_session(rd, job)
    row = grade(rd / f'{job}.json', args.jobs_dir) if (rd / f'{job}.json').exists() else dict(
        job=job, status='no-result', result='no-result', end='error-other', cause='no-result', tier='fail',
        steps=None, out_tokens=None, wall_s=None)
    if row['cause'] in ('error-other', 'no-result') and rc != 0:
        out = (rd / '_run.txt').read_text(encoding='utf-8', errors='replace')
        if 'not supported by the chat template' in out or 'invalid_request_error' in out:
            row['cause'] = 'config'
        elif not server.alive():
            row['cause'] = 'infra'
    row.update(variant=v['name'], round=rnd, rc=rc, cell_wall_s=round(time.time() - t0, 1))
    return row


def load_rows(path):
    rows = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(r['job'], r['variant'], r['round'])] = r   # later rows (retries) win
    return rows


def summarize(rows, extra):
    by = collections.defaultdict(list)
    for r in rows.values():
        by[r['variant']].append(r)
    variants = {}
    for name, rs in sorted(by.items()):
        n = len(rs)
        tiers = collections.Counter(r['tier'] for r in rs)
        wall = sum(r.get('wall_s') or 0 for r in rs)
        usable = tiers['pass'] + tiers['near']
        variants[name] = dict(n=n, pass_=tiers['pass'], near=tiers['near'], fail=tiers['fail'], usable=usable,
                              out_tokens=sum(r.get('out_tokens') or 0 for r in rs), steps=sum(r.get('steps') or 0 for r in rs),
                              wall_s=round(wall, 1), usable_per_h=round(usable / (wall / 3600), 2) if wall else None)
    return dict(variants=variants, **extra)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variants', required=True)
    ap.add_argument('--jobs', required=True, help='comma list, e.g. X2,X4')
    ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--jobs-dir', default='/content/jobs')
    ap.add_argument('--out', default='/content/out')
    ap.add_argument('--llama-server', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--draft', default='')
    ap.add_argument('--lora', default='')
    ap.add_argument('--port', type=int, default=18299)
    ap.add_argument('--timeout', type=int, default=3600)
    ap.add_argument('--lanes', type=int, default=1, help='cells run concurrently against the one server (-np = lanes when > 1)')
    ap.add_argument('--stop-after-full', type=int, default=0, help='per job+variant: draw no more rounds once this many cells passed')
    ap.add_argument('--deadline-ts', type=float, default=0, help='start no new cell after this unix time (in-flight cells finish)')
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / 'rows.jsonl'
    cfg = json.loads(Path(args.variants).read_text(encoding='utf-8'))
    subst = {'{lora}': args.lora, '{model}': args.model, '{draft}': args.draft}
    variants = []
    for v in cfg['variants']:
        srv = [subst.get(a, a) for a in v.get('server') or []]
        variants.append({**v, 'server': srv})
    jobs = args.jobs.split(',')
    rows = load_rows(rows_path)
    extra = dict(jobs=jobs, rounds=args.rounds, errors=[], servers=[], lora_probe=None)
    binary = Path(args.llama_server)
    help_text = (lambda r: (r.stdout or '') + (r.stderr or ''))(
        subprocess.run([str(binary), '--help'], capture_output=True, text=True))
    base, dropped = server_args(help_text, args.model, args.draft, args.port)
    if args.lanes > 1:
        base[base.index('-np') + 1] = str(args.lanes)
    status = 'ok'
    server = None
    lock = threading.Lock()
    try:
        groups = collections.OrderedDict()
        for v in variants:
            groups.setdefault(tuple(v['server']), []).append(v)
        for srv_args, vs in groups.items():
            pending = [(r, j, v) for r in range(1, args.rounds + 1) for j in jobs for v in vs
                       if (j, v['name'], r) not in rows or rows[(j, v['name'], r)]['cause'] in RETRY_CAUSES]
            if not pending:
                continue
            argv_srv = base + list(srv_args)
            server = Server(binary, argv_srv, out / f'server_{len(extra["servers"])}.log', args.port)
            try:
                start_s = server.start()
                info = dict(argv=argv_srv, dropped=dropped, start_s=start_s, variants=[v['name'] for v in vs])
                extra['servers'].append(info)
                print('[bed] server up', json.dumps(info), flush=True)
                if '--lora' in srv_args and any(v.get('lora_scale') is not None for v in vs):
                    extra['lora_probe'] = lora_probe(server)
                    print('[bed] lora probe', json.dumps(extra['lora_probe'])[:400], flush=True)
                restarts = [0]

                def do_cell(rnd, job, v):
                    with lock:   # stop rules and server restart are decided one cell at a time
                        name = v['name']
                        if args.stop_after_full and sum(
                                r['tier'] == 'pass' for k, r in rows.items() if k[0] == job and k[1] == name
                        ) >= args.stop_after_full:
                            return
                        if args.deadline_ts and time.time() > args.deadline_ts:
                            extra['stopped'] = 'deadline'
                            return
                        if not server.alive():
                            restarts[0] += 1
                            if restarts[0] > 3:
                                raise RuntimeError('server died 4 times: ' + server.tail())
                            server.start()
                    row = run_cell(args, server, v, cfg, job, rnd, out / 'res')
                    with lock:
                        rows[(job, v['name'], rnd)] = row
                        with rows_path.open('a', encoding='utf-8') as f:
                            f.write(json.dumps(row) + '\n')
                        print('RESULT ' + json.dumps(row), flush=True)
                        print('[bed] %s %s r%s tier=%s status=%s steps=%s out_tokens=%s wall_s=%s cause=%s' % (
                            job, v['name'], rnd, row['tier'], row['status'], row['steps'], row['out_tokens'],
                            row.get('wall_s'), row['cause']), flush=True)
                        (out / 'summary.json').write_text(json.dumps(summarize(rows, extra), indent=1), encoding='utf-8')

                with ThreadPoolExecutor(max_workers=max(1, args.lanes)) as ex:
                    futs = [ex.submit(do_cell, *c) for c in pending]
                    try:
                        for f in futs:
                            f.result()
                    except BaseException:
                        for f in futs:
                            f.cancel()
                        raise
            except Exception as e:
                status = 'failed'
                extra['errors'].append(repr(e)[:400])
                print('[bed] ERROR', repr(e)[:400], flush=True)
            finally:
                server.stop()
    except Exception as e:
        status = 'failed'
        extra['errors'].append(repr(e)[:400])
    finally:
        if server:
            server.stop()
        summary = summarize(rows, extra)
        summary['status'] = status
        (out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
        (out / 'DONE').write_text(status + '\n', encoding='utf-8')
        print('[bed] DONE', status, json.dumps(summary['variants']), flush=True)
    return 0 if status == 'ok' else 1


if __name__ == '__main__':
    sys.exit(main())
