"""PC unit check (no GPU, no llama-server, no OpenCode): python bed/test_p3.py -> prints OK (or: pytest bed/test_p3.py).
Fake harness script + fake Server drive bed.main(); the pre-change bed.py (git HEAD) is the lanes=1 reference."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bed as B   # noqa: E402
import p3_export   # noqa: E402

# job names: Jp* pass, Jf* fail. out_tokens = 1000 - 100 * round (later rounds are shorter), steps = 10 + round.
FAKE_HARNESS = textwrap.dedent('''
    import json, os, sys, time
    from datetime import datetime
    from pathlib import Path
    a = sys.argv
    rd, job = Path(a[a.index('--results-dir') + 1]), a[a.index('--only') + 1]
    rnd = int(rd.parent.name[1:])
    scratch = Path(os.environ['BED_SCRATCH']) / f'{job}-{datetime.now():%Y%m%d-%H%M%S}'
    (scratch / 'work').mkdir(parents=True)   # raises if two cells ever share a scratch dir
    t0 = time.time()
    time.sleep(0.5)
    (Path(os.environ['FAKE_LOG']) / f'{job}-{rnd}.json').write_text(   # one file per cell: no shared append
        json.dumps([job, rnd, t0, time.time(), os.environ.get('LOCAL_AGENT_EVENTS'), str(scratch)]))
    ev = [{'type': 'prompt', 'prompt': 'do ' + job}, {'type': 'step_start', 'part': {}},
          {'type': 'reasoning', 'part': {'text': 'think ' + job}},
          {'type': 'tool_use', 'part': {'tool': 'shell', 'callID': 'c1', 'state': {'status': 'completed', 'input': {'command': 'ls'}, 'output': 'a.py'}}},
          {'type': 'step_finish', 'part': {'reason': 'tool-calls'}},
          {'type': 'step_start', 'part': {}}, {'type': 'text', 'part': {'text': 'done ' + job}}, {'type': 'step_finish', 'part': {'reason': 'stop'}}]
    if os.environ.get('LOCAL_AGENT_EVENTS'):   # the pre-change bed does not set it
        Path(os.environ['LOCAL_AGENT_EVENTS']).write_text('\\n'.join(json.dumps(e) for e in ev) + '\\n')
    (rd / (job + '.json')).write_text(json.dumps(dict(
        job=job, status='pass' if job.startswith('Jp') else 'fail', wall_s=1.0, work_dir=str(scratch / 'work'),
        steps=10 + rnd, tokens={'output': 1000 - 100 * rnd}, tool_counts={'shell': 1})))
''')


class FakeServer:
    argv = None

    def __init__(self, binary, args, log, port):
        FakeServer.argv = args
        self.url = f'http://127.0.0.1:{port}'

    def start(self, timeout=900):
        return 0.0

    def alive(self):
        return True

    def tail(self):
        return ''

    def stop(self):
        pass


def setup(tmp):
    tmp = Path(tmp)
    (tmp / 'h.py').write_text(FAKE_HARNESS, encoding='utf-8')
    (tmp / 'v.json').write_text(json.dumps({'variants': [{'name': 'O', 'server': [], 'lora_scale': None}]}), encoding='utf-8')
    (tmp / 'jobs').mkdir()
    return tmp


def run_bed(mod, tmp, jobs, extra=(), seed_rows=None):
    out = tmp / 'out'
    out.mkdir(exist_ok=True)
    if seed_rows:
        (out / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in seed_rows), encoding='utf-8')
    fake_log = tmp / 'fake'
    fake_log.mkdir(exist_ok=True)
    for f in fake_log.iterdir():
        f.unlink()
    mod.H.__file__ = str(tmp / 'h.py')
    mod.Server = FakeServer
    os.environ.update(FAKE_LOG=str(fake_log), BED_SCRATCH=str(tmp / 'scratch'))
    rc = mod.main(['--variants', str(tmp / 'v.json'), '--jobs', jobs, '--jobs-dir', str(tmp / 'jobs'), '--out', str(out),
                   '--llama-server', sys.executable, '--model', 'm.gguf', *extra])
    rows = [json.loads(x) for x in (out / 'rows.jsonl').read_text(encoding='utf-8').splitlines()] if (out / 'rows.jsonl').exists() else []
    cells = sorted((json.loads(f.read_text()) for f in fake_log.iterdir()), key=lambda c: c[2])
    return rc, rows, cells, out


def old_bed():
    src = subprocess.run(['git', 'show', 'HEAD:bed/bed.py'], cwd=HERE, capture_output=True, text=True, check=True).stdout
    p = Path(tempfile.mkdtemp()) / 'bed_old.py'
    p.write_text(src, encoding='utf-8')
    spec = importlib.util.spec_from_file_location('bed_old', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def strip(rows):
    return [{k: v for k, v in r.items() if k not in ('wall_s', 'cell_wall_s')} for r in rows]


def test_lanes1_same_rows_as_before():
    with tempfile.TemporaryDirectory() as t:
        tmp = setup(t)
        rc, new, cells, out = run_bed(B, tmp, 'Jp1,Jf1,Jp2', ['--rounds', '2'])
        tmp2 = setup(tempfile.mkdtemp())
        rc2, old, _, _ = run_bed(old_bed(), tmp2, 'Jp1,Jf1,Jp2', ['--rounds', '2'])
        assert rc == rc2 == 0
        assert len(new) == 6 and strip(new) == strip(old), (new, old)
        assert '-np' in FakeServer.argv and FakeServer.argv[FakeServer.argv.index('-np') + 1] == '4'
        assert [c[0] for c in cells] == ['Jp1', 'Jf1', 'Jp2'] * 2   # one at a time, round-major
        assert all(a[3] <= b[2] + 0.05 for a, b in zip(cells, cells[1:]))   # sequential


def test_lanes3_concurrent_no_collision():
    with tempfile.TemporaryDirectory() as t:
        tmp = setup(t)
        # Jp1 r1 + Jp2 r1 + Jp1 r2 start together: the same job twice in one second must not share scratch, events or result dir
        rc, rows, cells, out = run_bed(B, tmp, 'Jp1,Jp2', ['--rounds', '3', '--lanes', '3'])
        assert rc == 0 and len(rows) == 6 and len(cells) == 6
        assert max(sum(1 for d in cells if d[2] <= c[2] < d[3]) for c in cells) == 3   # three cells overlap, never more
        assert len({c[5] for c in cells}) == 6 and len({c[4] for c in cells}) == 6
        assert FakeServer.argv[FakeServer.argv.index('-np') + 1] == '3'
        for r in rows:
            ev = out / 'res' / 'O' / f"r{r['round']}" / r['job'] / 'events.jsonl'
            assert json.loads(ev.read_text().splitlines()[0])['prompt'] == 'do ' + r['job']
        assert (out / 'DONE').read_text().strip() == 'ok'
        same = [json.loads(x) for x in (out / 'rows.jsonl').read_text().splitlines()]
        assert len(same) == 6   # every line parsed: no torn writes


def test_resume_skips_done_cells():
    with tempfile.TemporaryDirectory() as t:
        tmp = setup(t)
        done = dict(job='Jp1', variant='O', round=1, status='pass', result='pass', tier='pass', cause='pass', end='clean',
                    steps=1, out_tokens=1, wall_s=1)
        infra = dict(done, job='Jp2', cause='infra', tier='fail')
        rc, rows, cells, out = run_bed(B, tmp, 'Jp1,Jp2', ['--lanes', '2'], seed_rows=[done, infra])
        assert [c[0] for c in cells] == ['Jp2']   # Jp1 r1 skipped, the infra row is retried
        assert sum(r['job'] == 'Jp1' for r in rows) == 1


def test_stop_after_full():
    with tempfile.TemporaryDirectory() as t:
        tmp = setup(t)
        rc, rows, cells, out = run_bed(B, tmp, 'Jp1,Jf1', ['--rounds', '4', '--stop-after-full', '2'])
        n = lambda j: sum(r['job'] == j for r in rows)   # noqa: E731
        assert (n('Jp1'), n('Jf1')) == (2, 4), rows
        # resume: nothing new for Jp1, Jf1 already has its 4 rounds
        rc, rows2, cells2, _ = run_bed(B, tmp, 'Jp1,Jf1', ['--rounds', '4', '--stop-after-full', '2'])
        assert cells2 == []


def test_deadline_stops_new_cells():
    with tempfile.TemporaryDirectory() as t:
        tmp = setup(t)
        rc, rows, cells, out = run_bed(B, tmp, 'Jp1', ['--deadline-ts', '1'])
        assert rc == 0 and cells == [] and json.loads((out / 'summary.json').read_text())['stopped'] == 'deadline'


def test_run_agent_keeps_raw_stream():
    import io
    import harness_linux as H
    lines = [json.dumps({'type': 'step_start', 'part': {}}), 'stray line', json.dumps({'type': 'step_finish', 'part': {'tokens': {'output': 5}}})]

    class P:   # stands in for the opencode process
        stdout, stderr, pid = io.StringIO('\n'.join(lines) + '\n'), io.StringIO(''), 1

        def __init__(self, *a, **k):
            pass

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        old = H.subprocess.Popen
        H.subprocess.Popen = P
        os.environ['LOCAL_AGENT_EVENTS'] = str(t / 'events.jsonl')
        try:
            ev = H.Events()
            H.run_agent('opencode', 'my prompt', t, {}, 30, 'J', t / 'agent.jsonl', ev)
        finally:
            H.subprocess.Popen = old
            del os.environ['LOCAL_AGENT_EVENTS']
        got = (t / 'events.jsonl').read_text(encoding='utf-8').splitlines()
        assert json.loads(got[0]) == {'type': 'prompt', 'prompt': 'my prompt'} and got[1:] == lines and ev.steps == 1


def test_shard_and_train_jobs_guard():
    sys.path.insert(0, str(HERE.parent))
    import k15_p3
    jobs = [f'T{i:03d}' for i in range(1, 8)] + ['E001', 'E002']
    parts = [k15_p3.shard(jobs, f'{i}/3') for i in (1, 2, 3)]
    assert sorted(sum(parts, [])) == sorted(jobs) and sum(len(p) for p in parts) == len(jobs)   # disjoint and complete
    assert k15_p3.shard(jobs, None) == jobs
    import tarfile
    with tempfile.TemporaryDirectory() as t:
        tgz = Path(t) / 'j.tgz'
        (Path(t) / 'a').write_text('x')
        with tarfile.open(tgz, 'w:gz') as tf:
            tf.add(Path(t) / 'a', arcname='X1/job.json')
        try:
            k15_p3.train_jobs(tgz)
            raise AssertionError('X-set job accepted')
        except ValueError:
            pass


def _cell(out, job, rnd, status='pass', tok=100, variant='O'):
    d = out / 'res' / variant / f'r{rnd}' / job
    d.mkdir(parents=True)
    (d / 'events.jsonl').write_text(json.dumps({'type': 'prompt', 'prompt': 'p ' + job}) + '\n', encoding='utf-8')
    return json.dumps(dict(job=job, variant=variant, round=rnd, status=status, tier='pass' if status == 'pass' else 'fail',
                           result=status, cause=status, end='clean', steps=3, out_tokens=tok))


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
    if os.environ.get('FAKE_EMPTY') == src.name:   # a lost session: the download yields an empty file
        Path(a[-1]).write_text('')
    else:
        shutil.copy(src, a[-1])
"""


def test_ckpt_loop_ships_each_finished_cell_once():
    import tarfile
    import threading
    sys.path.insert(0, str(HERE.parent))
    import k15_p3
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)
        seeded = _cell(out, 'Jp0', 1)   # resumed row: already on the PC, never shipped again
        (out / 'rows.jsonl').write_text(seeded + '\n', encoding='utf-8')
        stop = threading.Event()
        th = threading.Thread(target=k15_p3.ckpt_loop, args=(out, stop, 0.05))
        th.start()
        import time
        for job in ('Jp1', 'Jp2'):
            line = _cell(out, job, 1)
            with (out / 'rows.jsonl').open('a', encoding='utf-8') as f:
                f.write(line + '\n')
            time.sleep(0.4)
        (out / 'rows.jsonl').open('a', encoding='utf-8').write('{"job": "half')   # torn line is ignored
        stop.set()
        th.join(10)
        tars = sorted((out / 'ckpt').glob('ck-*.tgz'))
        assert [x.name for x in tars] == ['ck-0001.tgz', 'ck-0002.tgz'], tars
        with tarfile.open(tars[0]) as tf:
            names = tf.getnames()
            assert 'res/O/r1/Jp1/events.jsonl' in names and 'rows.part.jsonl' in names and not any('Jp0' in n for n in names)
            assert json.loads(tf.extractfile('rows.part.jsonl').read().decode())['job'] == 'Jp1'


def test_pull_ckpt_resume_from_local_and_never_clobber():
    import os
    import tarfile
    import threading
    sys.path.insert(0, str(HERE.parent))
    import k15_p3
    import run_colab as R
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        remote = t / 'remote'
        (remote / 'ckpt').mkdir(parents=True)
        (t / 'fake_cli.py').write_text(FAKE_CLI, encoding='utf-8')
        cli = [sys.executable, str(t / 'fake_cli.py')]
        os.environ['FAKE_REMOTE'] = str(remote)
        # VM side makes two checkpoints of three cells; the session then dies (the third cell never got shipped)
        (remote / 'rows.jsonl').write_text('', encoding='utf-8')
        stop = threading.Event()
        th = threading.Thread(target=k15_p3.ckpt_loop, args=(remote, stop, 0.05))
        th.start()
        import time
        lines = []
        for job in ('Jp1', 'Jp2'):
            lines.append(_cell(remote, job, 1))
            (remote / 'rows.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            time.sleep(0.4)
        stop.set()
        th.join(10)
        runs = t / 'runs'
        out = runs / 'sess-a' / 'out'
        assert R._pull_ckpt(cli, 'sess-a', out) == 2 and R._pull_ckpt(cli, 'sess-a', out) == 0   # second pull: nothing new
        assert (out / 'res/O/r1/Jp2/events.jsonl').is_file()
        assert [json.loads(x)['job'] for x in (out / 'rows.jsonl').read_text().splitlines()] == ['Jp1', 'Jp2']
        # corrupt ckpt on the VM: skipped, local intact
        (remote / 'ckpt' / 'ck-0003.tgz').write_bytes(b'not a tar')
        assert R._pull_ckpt(cli, 'sess-a', out) == 0 and not (out / 'ckpt' / 'ck-0003.tgz').exists()
        # streamed results.jsonl knows a third cell whose dir never reached the PC: it must run again
        third = _cell(t / 'elsewhere', 'Jp3', 1)
        (runs / 'sess-a' / 'results.jsonl').write_text('\n'.join(lines + [third]) + '\n', encoding='utf-8')
        dest = t / 'resume_rows.jsonl'
        assert R._resume_rows(runs, 'sess-a', dest) == 2
        assert sorted(json.loads(x)['job'] for x in dest.read_text().splitlines()) == ['Jp1', 'Jp2']
        # a lost session: the final rows.jsonl download is empty -> local copy stays
        local_rows = (out / 'rows.jsonl').read_text()
        os.environ['FAKE_EMPTY'] = 'rows.jsonl'
        try:
            R._download_out_files(cli, 'sess-a', 'k15_p3', out)
        finally:
            del os.environ['FAKE_EMPTY']
        assert (out / 'rows.jsonl').read_text() == local_rows and not list(out.glob('*.dl'))
        # resumed session B: export over both dirs counts every cell once and finds events in A's dir
        outb = runs / 'sess-b' / 'out'
        outb.mkdir(parents=True)
        (outb / 'rows.jsonl').write_text(dest.read_text() + _cell(outb, 'Jp4', 1) + '\n', encoding='utf-8')
        n, jobs = p3_export.export([outb, out], t / 'exp')
        assert (n, jobs) == (3, 3)


def test_export_picks_shortest_full():
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)

        def row(job, rnd, status, tok, steps, ev=True):
            r = dict(job=job, variant='O', round=rnd, status=status, tier='pass' if status == 'pass' else 'fail',
                     result=status, cause=status, end='clean', steps=steps, out_tokens=tok)
            if ev:
                d = out / 'res' / 'O' / f'r{rnd}' / job
                d.mkdir(parents=True)
                (d / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in [
                    {'type': 'prompt', 'prompt': f'task {job}'}, {'type': 'step_start', 'part': {}},
                    {'type': 'reasoning', 'part': {'text': f'why {rnd}'}},
                    {'type': 'tool_use', 'part': {'tool': 'shell', 'callID': 'k1', 'state': {
                        'status': 'completed', 'input': {'command': 'pytest'}, 'output': 'ok'}}},
                    {'type': 'step_finish', 'part': {}}, {'type': 'text', 'part': {'text': f'fin {rnd}'}},
                    {'type': 'step_finish', 'part': {}}]) + '\nnot json\n')
            return r
        rows = [row('A', 1, 'fail', 10, 3), row('A', 2, 'pass', 500, 9), row('A', 3, 'pass', 300, 12), row('A', 4, 'pass', 300, 8),
                row('B', 1, 'fail', 10, 3), row('C', 1, 'pass', 5, 2, ev=False)]   # C is FULL but has no events: not exportable
        (out / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        n, jobs = p3_export.export([out], out)
        assert (n, jobs) == (1, 3)
        recs = [json.loads(x) for x in (out / 'p3_sft.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(recs) == 1 and recs[0]['job'] == 'A' and recs[0]['run'] == 'O/r4'   # 300 tokens, fewer steps wins the tie
        m = recs[0]['messages']
        assert [x['role'] for x in m] == ['user', 'assistant', 'tool', 'assistant']
        assert m[0]['content'] == 'task A' and m[1]['reasoning'] == 'why 4' and 'reasoning' not in m[3]
        assert m[1]['tool_calls'][0]['function'] == {'name': 'shell', 'arguments': '{"command": "pytest"}'}
        assert m[2] == {'role': 'tool', 'tool_call_id': 'k1', 'name': 'shell', 'content': 'ok'} and m[3]['content'] == 'fin 4'
        lines = (out / 'p3_pick.csv').read_text(encoding='utf-8').splitlines()
        assert lines == ['job,runs,full,picked_run,out_tokens', 'A,4,3,O/r4,300', 'B,1,0,,', 'C,1,1,,'], lines


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
    print('OK')
