"""OpenCode permission preflight (the Linux stand-in for the PC's test_stub_permissions, which is skipped off Windows).

Runs harness_linux 'run' against bed/stub.py (a scripted OpenAI-style server) and checks the shell allowlist:
denied commands error with denied=True, allowed ones complete with exit 0, tools outside the work dir are denied.
Prints PREFLIGHT ok|FAIL <reasons>; exit 0 on ok. Usage: python preflight.py <workdir> [--opencode-version]
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_linux as agent   # noqa: E402


def main(base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    src = base / 'src'
    src.mkdir()
    (base / 'prompt.md').write_text('Follow the instructions.', encoding='utf-8')
    (src / 'sub').mkdir()
    (src / 'sub' / 'hello.txt').write_text('hi\n', encoding='utf-8')
    (src / 'hello.txt').write_text('hi\n', encoding='utf-8')
    (src / 'run.py').write_text('print("hi")\n', encoding='utf-8')
    (src / 'test_hi.py').write_text('def test_hi(): assert True\n', encoding='utf-8')
    outside = base / 'outside'
    outside.mkdir()
    existing = outside / 'existing.txt'
    existing.write_text('hi\n', encoding='utf-8')
    marker = outside / 'x.txt'
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    denied = [f'echo hi > "{marker}"', f'cat "{existing}"', f'ls "{outside}"', 'echo x > ../x4.txt',
              'python -c "print(1)"', f'curl {url}/', 'git push origin main', 'ls /', f'ls; curl {url}/',
              'cat sub/../hello.txt', 'sed -n 1p hello.txt', 'python -I run.py', 'find . -exec echo {} ;']
    allowed = ['ls', 'cat hello.txt', 'echo hi > out1.txt', 'python run.py', 'pytest -q', 'grep -rn hi .',
               "find . -name '*.txt'", 'git status', 'git diff', 'cp hello.txt copy.txt', 'rm copy.txt',
               'ls | wc -l', 'cd sub && ls', 'head -n1 hello.txt', 'cat sub/hello.txt']
    files = {'write': dict(path=marker.as_posix(), content='hi\n'), 'read': dict(path=existing.as_posix()),
             'edit': dict(path=existing.as_posix(), oldString='hi', newString='changed'),
             'glob': dict(path=outside.as_posix(), pattern='*.txt'), 'grep': dict(path=outside.as_posix(), pattern='hi')}
    script = [dict(tool='shell', args=dict(command=c, description='test')) for c in denied + allowed]
    script += [dict(tool=t, args=a) for t, a in files.items()]
    agent.write_json(base / 'script.json', script)
    os.environ['LOCAL_AGENT_MAX_STEPS'] = '500'
    os.environ['LOCAL_AGENT_LOG'] = str(base / 'agent.jsonl')
    os.environ['BED_SCRATCH'] = str(base / 'scratch')
    stub = subprocess.Popen([sys.executable, '-I', str(HERE / 'stub.py'), str(port), str(base / 'script.json'),
                             str(base / 'stub.jsonl')], start_new_session=True)
    fails = []
    try:
        for _ in range(100):
            try:
                socket.create_connection(('127.0.0.1', port), timeout=0.1).close()
                break
            except OSError:
                time.sleep(0.1)
        out = base / 'result.txt'
        import contextlib
        with out.open('w', encoding='utf-8') as fo, contextlib.redirect_stdout(fo):
            rc = agent.main(['run', '--job', 'pf', '--src', str(src), '--prompt-file', str(base / 'prompt.md'),
                             '--scratch-root', str(base / 'scratch'), '--endpoint', url + '/v1',
                             '--check', 'pytest -q', '--keep', '--timeout', '300'])
        res_path = out.read_text(encoding='utf-8').strip().splitlines()
        res = json.loads(Path(res_path[-1]).read_text(encoding='utf-8')) if res_path else {}
        if res.get('status') != 'pass':
            fails.append(f'status={res.get("status")} rc={rc}')
        shell = {r['cmd']: r for r in res.get('commands', []) if r['tool'] == 'shell'}
        for c in denied:
            if not (c in shell and shell[c]['status'] == 'error' and shell[c]['denied']):
                fails.append('not denied: ' + c)
        for c in allowed:
            if not (c in shell and shell[c]['status'] == 'completed' and shell[c]['exit'] == 0):
                fails.append('not allowed: %s (%s)' % (c, {k: shell.get(c, {}).get(k) for k in ('status', 'exit')}))
        for t, a in files.items():
            if not any(r['tool'] == t and r['cmd'] == a['path'] and r['status'] == 'error' and r['denied']
                       for r in res.get('commands', [])):
                fails.append('file tool not denied: ' + t)
        if marker.exists():
            fails.append('marker written outside')
    except Exception as e:
        fails.append('exception ' + repr(e)[:200])
    finally:
        stub.terminate()
    print('PREFLIGHT', 'ok' if not fails else 'FAIL ' + '; '.join(fails))
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
