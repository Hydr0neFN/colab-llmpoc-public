"""PC unit check (no GPU): python bed/test_judge.py -> prints OK. Stub llama-server for judge.py, synthetic rows for judge_score.py."""

import http.server
import json
from pathlib import Path
import sys
import tempfile
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge   # noqa: E402
import judge_score as S   # noqa: E402

SEEN = []


class Stub(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/tokenize':
            out = {'tokens': [0] * (len(body['content']) // 4)}
        else:
            scale = body['lora'][0]['scale']
            SEEN.append((scale, body['max_tokens'], len(body['messages'][0]['content'])))
            txt = ('R1: a\nR1 STATUS: implemented ok\nR2: b\nR2 STATUS: missing no code\n\nVERDICT: BAD\nCONFIDENCE: 77' if scale == 0
                   else 'R1 STATUS: implemented\nVERDICT: GOOD\nCONFIDENCE: 60')
            out = {'choices': [{'message': {'content': txt}, 'finish_reason': 'stop'}], 'usage': {'completion_tokens': 42}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def mk_xset(root):
    jd = root / 'xset' / 'X1'
    (jd / 'src' / 'tests').mkdir(parents=True)
    (jd / 'hidden').mkdir()
    (jd / 'ref').mkdir()
    (jd / 'prompt.md').write_text('Fix it.', encoding='utf-8')
    (jd / 'src' / 'SPEC.md').write_text('Rule one.', encoding='utf-8')
    (jd / 'src' / 'tests' / 'test_a.py').write_text('def test_a(): pass\n', encoding='utf-8')
    (jd / 'hidden' / 'h.py').write_text('HIDDEN_SECRET_TEST', encoding='utf-8')
    (jd / 'ref' / 'r.py').write_text('REFERENCE_SOLUTION', encoding='utf-8')
    return root / 'xset'


def mk_grades(root):
    g = root / 'xgrade'
    g.mkdir()
    texts = {'a': 'diff --git a/x.py b/x.py\n+x = 1\n', 'b': 'diff --git a/y.py b/y.py\n+y = 2\n' + 'diff --git a/__pycache__/y.pyc b/__pycache__/y.pyc\nGIT binary patch\nliteral 9\nzz\n',
             'c': 'diff --git a/z.py b/z.py\n' + '+z = 3\n' * 3000}
    lines = {'d34_xgrade.jsonl': [], 'd35_held.jsonl': [], 'd35_tune.jsonl': [], 'd37_pass1.jsonl': []}
    for (name, tier, f) in (('a', 'pass', 'd34_xgrade.jsonl'), ('b', 'fail', 'd34_xgrade.jsonl'), ('c', 'near', 'd35_held.jsonl')):
        d = root / 'res' / name
        d.mkdir(parents=True)
        (d / 'X1.patch').write_text(texts[name], encoding='utf-8')
        lines[f].append(json.dumps({'file': (d / 'X1.json').as_posix(), 'cell': name.upper(), 'job': 'X1', 'tier': tier}))
    for f, ls in lines.items():
        (g / f).write_text(''.join(l + '\n' for l in ls), encoding='utf-8')
    return g


def check_judge(tmp):
    xset, grades = mk_xset(tmp), mk_grades(tmp)
    inp = tmp / 'in'
    files = judge.pack_inputs(grades, xset, inp)
    blob = ''.join(f.read_text(encoding='utf-8') for f in files)
    assert 'HIDDEN_SECRET_TEST' not in blob and 'REFERENCE_SOLUTION' not in blob
    assert 'GIT binary patch' not in blob and 'x = 1' in blob and 'Rule one.' in blob and 'def test_a' in blob
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = tmp / 'out'
    argv = ['--inputs', str(inp), '--out', str(out), '--url', f'http://127.0.0.1:{srv.server_port}', '--prompt-tokens', '1500',
            '--cap', '1234']
    assert judge.main(argv) == 0
    rows = [json.loads(l) for l in (out / 'judge_rows.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 6, len(rows)   # 3 rows x 2 variants
    assert {r['variant'] for r in rows} == {'base', 'omp'} and all(r['cap'] == 1234 and r['error'] is None for r in rows)
    b = next(r for r in rows if r['variant'] == 'base')
    o = next(r for r in rows if r['variant'] == 'omp')
    assert (b['verdict'], b['confidence'], b['rules_total'], b['missing_rules'], b['judge_tokens']) == ('BAD', 77, 2, 1, 42), b
    assert (o['verdict'], o['confidence'], o['missing_rules']) == ('GOOD', 60, 0), o
    assert sorted(s for s, _, _ in SEEN) == [0.0] * 3 + [1.0] * 3 and all(m == 1234 for _, m, _ in SEEN)
    big = [r for r in rows if r['tier'] == 'near']
    assert all(r['truncated'] and r['trunc_chars'] > 0 and r['prompt_tokens'] <= 1500 for r in big), big
    assert not any(r['truncated'] for r in rows if r['tier'] != 'near')
    n = len(SEEN)
    assert judge.main(argv) == 0 and len(SEEN) == n   # resume: nothing re-asked
    srv.shutdown()
    S.main([str(out / 'judge_rows.jsonl')])
    assert (out / 'judge_summary.json').exists()


def check_score(tmp):
    def row(v, job, tier, verdict, conf, miss=0):
        return {'id': f'{job}{tier}{len(rows)}', 'variant': v, 'job': job, 'tier': tier, 'verdict': verdict, 'confidence': conf,
                'missing_rules': miss, 'judge_tokens': 10, 'seconds': 1.0}
    rows = []
    for spec in (('A', 'pass', 'GOOD', 80, 0),) * 3 + (('B', 'pass', 'GOOD', 80, 0), ('B', 'pass', 'BAD', 90, 1),
                 ('A', 'fail', 'BAD', 90, 2), ('A', 'fail', 'BAD', 90, 2), ('A', 'fail', 'GOOD', 80, 2),
                 ('B', 'fail', 'BAD', 90, 2), ('B', 'fail', 'GOOD', 80, 2)):
        rows.append(row('x', *spec))
    for spec in (('A', 'pass', 'GOOD', 90), ('A', 'pass', 'GOOD', 60), ('A', 'near', 'BAD', 70), ('A', 'fail', 'BAD', 80)):
        rows.append(row('y', *spec))
    p = tmp / 'syn.jsonl'
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    S.main([str(p)])
    s = json.loads((tmp / 'judge_summary.json').read_text())['variants']
    x, y = s['x'], s['y']
    assert x['n'] == 10 and x['confusion_verdict_by_tier']['fail'] == {'BAD': 3, 'GOOD': 2}, x
    assert x['auc_conf_fail'] == 0.7 and x['auc_conf_notpass'] == 0.7, x
    assert x['auc_within_job_conf_fail'] == round(9.5 / 13, 3), x
    assert x['auc_missing_fail'] == 1.0 and x['auc_within_job_missing_fail'] == 1.0, x
    assert x['op_conf'] == {'threshold': 90.0, 'pass_flagged': 0.2, 'fail_caught': 0.6, 'near_caught': None, 'notpass_caught': 0.6}, x['op_conf']
    assert x['op_missing']['fail_caught'] == 1.0 and x['op_missing']['pass_flagged'] == 0.2, x['op_missing']
    assert y['auc_conf_notpass'] == 1.0 and y['op_conf']['near_caught'] == 1.0 and y['op_conf']['fail_caught'] == 1.0, y


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        check_score(Path(d))
    with tempfile.TemporaryDirectory() as d:
        check_judge(Path(d))
    print('OK')
