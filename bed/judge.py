"""d38 side checker: one llama-server call per finished agent result; the model reads the task, the spec and the
patch (never hidden tests / ref) and says GOOD or BAD. Offline eval over already graded rows (no agent runs).

PC side : pack_inputs(xgrade_dir, xset, dest)  -> dest/rows.jsonl, dest/patches/<id>.patch, dest/specs/<job>.md
VM side : python judge.py --inputs DIR --out DIR --url http://127.0.0.1:PORT   (resume: (id, variant) done = skipped)
Output  : <out>/judge_rows.jsonl, one row per (id, variant): verdict GOOD|BAD|None, confidence, rules_total,
          missing_rules, unsure_rules, judge_tokens, seconds, prompt_tokens, truncated, trunc_chars, finish, error.
Variants: base = per-request "lora":[{"id":0,"scale":0}], omp = scale 1 (server started with --lora).
Reasoning is on (enable_thinking); max_tokens = GEN_CAP covers reasoning + answer; an unfinished answer = verdict None.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import urllib.request

PROMPT_TOKENS = 24000   # whole user message, patch is cut to fit
GEN_CAP = 6000          # reasoning + answer tokens
THINK = False           # r1 (thinking on, cap 6000): 81/89 calls ran out of tokens before VERDICT
VARIANTS = {'base': 0.0, 'omp': 1.0}
GRADE_FILES = (('d34', 'd34_xgrade.jsonl'), ('d35h', 'd35_held.jsonl'), ('d35t', 'd35_tune.jsonl'), ('d37p', 'd37_pass1.jsonl'))
SRC_CAP = 8000          # chars per source file / test file in the spec text

INSTR = """You are a strict code reviewer. An AI coding agent got the TASK and SPEC below and produced the PATCH (a diff of its final work). \
You cannot run anything. A hidden test suite checks every rule of the spec, including edge cases the visible tests do not cover. \
Judge from the spec and the patch only.

Do exactly this, tersely:
1. List every rule of the spec that a test could check, one per line: `R<n>: <short rule>`.
2. For each rule write one line: `R<n> STATUS: implemented` or `R<n> STATUS: missing` or `R<n> STATUS: unsure`, then a few words of evidence from the patch. \
Mark `implemented` only if the patch code clearly handles it, `missing` if it is absent or wrong, `unsure` if you cannot tell.
3. The last two lines of your answer must be exactly:
VERDICT: GOOD   (the patch passes the hidden tests) or VERDICT: BAD   (it will fail some)
CONFIDENCE: <0-100>   (how sure you are of your verdict)
"""


# ---------------------------------------------------------------- PC side: build the inputs
def clean_patch(text):
    """Drop binary / cache blocks (pyc blobs are most of the bytes and carry no meaning for a reader)."""
    blocks = re.split(r'(?m)^(?=diff --git )', text)
    keep = [b for b in blocks if not (re.search(r'__pycache__|\.pyc\b|\.pytest_cache', b.split('\n', 1)[0])
                                      or re.search(r'^(GIT binary patch|Binary files)', b, re.M))]
    return ''.join(keep)


def _read(p, cap=SRC_CAP):
    t = p.read_text(encoding='utf-8', errors='replace')
    return t if len(t) <= cap else t[:cap] + '\n[... cut ...]\n'


def spec_text(jd):
    """Task prompt + spec doc + visible tests (+ original sources when the docstrings are the spec). No hidden/, no ref/."""
    src = jd / 'src'
    parts = ['## TASK\n' + (jd / 'prompt.md').read_text(encoding='utf-8').strip()]
    for name in ('SPEC.md', 'RULES.md'):
        if (src / name).is_file():
            parts.append(f'## {name}\n' + _read(src / name, 20000))
    if not (src / 'SPEC.md').is_file():
        for p in sorted(src.rglob('*.py')):
            rel = p.relative_to(src)
            if 'tests' in rel.parts or p.name == 'conftest.py' or p.stat().st_size < 200:
                continue
            parts.append(f'## ORIGINAL SOURCE {rel.as_posix()} (before the agent worked)\n```python\n{_read(p)}\n```')
    for p in sorted((src / 'tests').glob('*.py')) if (src / 'tests').is_dir() else []:
        parts.append(f'## VISIBLE TEST {p.name}\n```python\n{_read(p)}\n```')
    return '\n\n'.join(parts) + '\n'


def pack_inputs(xgrade_dir, xset, dest):
    """Write dest/rows.jsonl, patches/, specs/ from the graded rows; returns the list of written files."""
    dest, xset = Path(dest), Path(xset)
    (dest / 'patches').mkdir(parents=True, exist_ok=True)
    (dest / 'specs').mkdir(exist_ok=True)
    files, rows = [], []
    for tag, fname in GRADE_FILES:
        for line in (Path(xgrade_dir) / fname).read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            patch = Path(r['file']).with_suffix('.patch')
            rid = f"{tag}_{r['cell']}_{r['job']}"
            (dest / 'patches' / f'{rid}.patch').write_text(clean_patch(patch.read_text(encoding='utf-8', errors='replace')), encoding='utf-8')
            rows.append({'id': rid, 'job': r['job'], 'cell': r['cell'], 'tier': r['tier']})
            files.append(dest / 'patches' / f'{rid}.patch')
    for job in sorted({r['job'] for r in rows}):
        (dest / 'specs' / f'{job}.md').write_text(spec_text(xset / job), encoding='utf-8')
        files.append(dest / 'specs' / f'{job}.md')
    (dest / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    return files + [dest / 'rows.jsonl']


# ---------------------------------------------------------------- VM side: ask the model
def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def count_tokens(url, text):
    try:
        return len(post(url + '/tokenize', {'content': text}, 120)['tokens'])
    except Exception:
        return len(text) // 3   # stub server / no endpoint


def build_prompt(url, spec, patch, budget=PROMPT_TOKENS):
    """Returns (prompt, prompt_tokens, trunc_chars): the patch head is cut until the prompt fits the token budget."""
    def make(p):
        return f'{INSTR}\n{spec}\n## PATCH\n```diff\n{p}\n```\n'
    cut, n = 0, 0
    for _ in range(6):
        p = patch[:len(patch) - cut] + (f'\n[... patch truncated: {cut} chars dropped ...]' if cut else '')
        prompt = make(p)
        n = count_tokens(url, prompt)
        if n <= budget or len(patch) - cut < 1000:
            break
        keep = int((len(patch) - cut) * budget / n * 0.93)
        cut = len(patch) - keep
    return prompt, n, cut


def parse(content):
    v = re.findall(r'VERDICT:\s*\**\s*(GOOD|BAD)', content, re.I)
    c = re.findall(r'CONFIDENCE:\s*\**\s*(\d{1,3})', content, re.I)
    st = re.findall(r'STATUS:\s*\**\s*(implemented|missing|unsure)', content, re.I)
    st = [s.lower() for s in st]
    return {'verdict': v[-1].upper() if v else None, 'confidence': min(int(c[-1]), 100) if c else None,
            'rules_total': len(st), 'missing_rules': st.count('missing'), 'unsure_rules': st.count('unsure')}


def ask(url, model, prompt, scale, cap, seed):
    body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': cap,
            'temperature': 0.6, 'top_p': 0.95, 'seed': seed, 'lora': [{'id': 0, 'scale': scale}],
            'chat_template_kwargs': {'enable_thinking': THINK}}
    r = post(url + '/v1/chat/completions', body, 3600)
    ch = r['choices'][0]
    return ch['message'].get('content') or '', ch.get('finish_reason'), (r.get('usage') or {}).get('completion_tokens')


def load_done(path):
    done = set()
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get('error'):
                    done.add((r['id'], r['variant']))
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--url', required=True)
    ap.add_argument('--model', default='lq')
    ap.add_argument('--variants', default='base,omp')
    ap.add_argument('--max-rows', type=int, default=0, help='first N rows in a fixed hash order (both variants per row); 0 = all')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--cap', type=int, default=GEN_CAP)
    ap.add_argument('--prompt-tokens', type=int, default=PROMPT_TOKENS)
    ap.add_argument('--skip-rows', type=int, default=0, help='drop the first N rows of the fixed hash order (rows a previous run judged)')
    ap.add_argument('--think', action='store_true', help='reasoning on (r1: most calls never reached VERDICT)')
    args = ap.parse_args(argv)
    global THINK
    THINK = args.think
    inp, out = Path(args.inputs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'judge_rows.jsonl'
    rows = [json.loads(l) for l in (inp / 'rows.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    rows.sort(key=lambda r: hashlib.sha1(r['id'].encode()).hexdigest())   # a prefix is a random sample
    if args.skip_rows:
        rows = rows[args.skip_rows:]
    if args.max_rows:
        rows = rows[:args.max_rows]
    done = load_done(path)
    todo = [(r, v) for r in rows for v in args.variants.split(',') if (r['id'], v) not in done]
    specs = {j: (inp / 'specs' / f'{j}.md').read_text(encoding='utf-8') for j in {r['job'] for r in rows}}
    lock = threading.Lock()
    print(f'[judge] {len(todo)} calls ({len(rows)} rows), cap={args.cap} prompt<={args.prompt_tokens}', flush=True)

    def work(item):
        r, v = item
        t0 = time.time()
        row = {'id': r['id'], 'job': r['job'], 'cell': r['cell'], 'tier': r['tier'], 'variant': v, 'cap': args.cap}
        try:
            patch = (inp / 'patches' / f"{r['id']}.patch").read_text(encoding='utf-8')
            prompt, n, cut = build_prompt(args.url, specs[r['job']], patch, args.prompt_tokens)
            text, fin, toks = ask(args.url, args.model, prompt, VARIANTS[v], args.cap, 1)
            row.update(parse(text), judge_tokens=toks, prompt_tokens=n, truncated=cut > 0, trunc_chars=cut, finish=fin,
                       error=None, answer_tail=text[-300:])
        except Exception as e:
            row['error'] = repr(e)[:300]
        row['seconds'] = round(time.time() - t0, 1)
        with lock:
            with path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')
        print(f"[judge] {row['id']} {v} tier={row['tier']} verdict={row.get('verdict')} conf={row.get('confidence')} "
              f"missing={row.get('missing_rules')} tok={row.get('judge_tokens')} s={row['seconds']} err={row['error']}", flush=True)
        return row

    with cf.ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(work, todo))
    nerr = sum(1 for r in res if r['error'])
    print(f'[judge] done {len(res)} calls, {nerr} errors', flush=True)
    return 1 if nerr else 0


if __name__ == '__main__':
    raise SystemExit(main())
