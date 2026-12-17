"""P3 export: per job keep the shortest FULL run of a bed output dir and write it as an SFT record.

Input : one or more <out> dirs (several when a run was resumed in a new session), each with
        <out>/rows.jsonl and <out>/res/<variant>/r<round>/<job>/events.jsonl (res.tgz extracted next to rows.jsonl).
Output: <dest>/p3_sft.jsonl (one record per job with a FULL run) and <dest>/p3_pick.csv (job, runs, full, picked_run, out_tokens).
FULL   = tier 'pass' (harness status pass: the job's verify/check exited 0). Shortest = fewest out_tokens, tie: fewer steps.
Record : {job, run, out_tokens, steps, messages: [...]}. messages follow the OpenCode event stream:
         user (the prompt), then per step an assistant turn {content, reasoning, tool_calls} and one tool turn per call.
         `reasoning` is a separate field so the trainer can mask it. No system turn unless --system FILE is given
         (the stream does not carry OpenCode's own system prompt).
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import bed as B


def messages(events_path, system=None):
    """OpenCode `run --format json` lines -> chat messages. The first line is {type: prompt} written by the harness."""
    msgs = [{'role': 'system', 'content': system}] if system else []
    turn = None

    def flush():
        nonlocal turn
        if turn is None:
            return
        calls, tools = turn.pop('calls'), turn.pop('tools')
        if turn['reasoning'] is None:
            del turn['reasoning']
        if calls:
            turn['tool_calls'] = calls
        msgs.append(turn)
        msgs.extend(tools)
        turn = None

    for line in Path(events_path).read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind, part = ev.get('type'), ev.get('part') or {}
        if kind == 'prompt':
            msgs.append({'role': 'user', 'content': ev.get('prompt') or ''})
            continue
        if kind not in ('step_start', 'text', 'reasoning', 'tool_use', 'step_finish'):
            continue
        if turn is None:
            turn = {'role': 'assistant', 'content': '', 'reasoning': None, 'calls': [], 'tools': []}
        if kind == 'text':
            turn['content'] += part.get('text') or ''
        elif kind == 'reasoning':
            turn['reasoning'] = (turn['reasoning'] or '') + (part.get('text') or '')
        elif kind == 'tool_use':
            state = part.get('state') or {}
            if state.get('status') not in ('completed', 'error'):
                continue
            cid = part.get('callID') or part.get('id') or f'call_{len(turn["calls"])}'
            name = part.get('tool', '')
            out = state.get('output') if state.get('status') == 'completed' else state.get('error')
            turn['calls'].append({'id': cid, 'type': 'function', 'function': {
                'name': name, 'arguments': json.dumps(state.get('input') or {}, ensure_ascii=False)}})
            turn['tools'].append({'role': 'tool', 'tool_call_id': cid, 'name': name,
                                  'content': out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)})
        elif kind == 'step_finish':
            flush()
    flush()
    return msgs


def session_messages(session_path, system=None):
    """OpenCode DB rows (session.jsonl: {type: user|assistant, data}) -> chat messages. Unlike the `run --format json`
    stream, the DB rows keep the reasoning parts (smoke 12-16: the stream had 0 reasoning events). None when no
    assistant row exists."""
    msgs = [{'role': 'system', 'content': system}] if system else []
    seen = False
    for line in Path(session_path).read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or not isinstance(row.get('data'), dict):
            continue
        data = row['data']
        if row.get('type') == 'user':
            text = data.get('text') or ''
            if isinstance(text, str) and len(text) >= 2 and text[0] == text[-1] == '"':
                try:
                    text = json.loads(text)
                except ValueError:
                    text = text[1:-1]   # the harness passes the prompt quoted; the DB keeps raw newlines
            msgs.append({'role': 'user', 'content': text})
            continue
        if row.get('type') != 'assistant':
            continue
        seen = True
        turn = {'role': 'assistant', 'content': '', 'reasoning': None}
        calls, tools = [], []
        for p in data.get('content') or []:
            kind = p.get('type')
            if kind == 'text':
                turn['content'] += p.get('text') or ''
            elif kind == 'reasoning':
                turn['reasoning'] = (turn['reasoning'] or '') + (p.get('text') or '')
            elif kind == 'tool':
                state = p.get('state') or {}
                if state.get('status') not in ('completed', 'error'):
                    continue
                cid = p.get('id') or f'call_{len(calls)}'
                name = p.get('name', '')
                if state.get('status') == 'completed':
                    out = ''.join(x.get('text') or '' for x in state.get('content') or [] if x.get('type') == 'text')
                else:
                    out = state.get('error')
                    out = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                calls.append({'id': cid, 'type': 'function', 'function': {
                    'name': name, 'arguments': json.dumps(state.get('input') or {}, ensure_ascii=False)}})
                tools.append({'role': 'tool', 'tool_call_id': cid, 'name': name, 'content': out})
        if not turn['content'] and turn['reasoning'] is None and not calls:
            continue
        if turn['reasoning'] is None:
            del turn['reasoning']
        if calls:
            turn['tool_calls'] = calls
        msgs.append(turn)
        msgs.extend(tools)
    return msgs if seen else None


def events_file(r):
    return r['_out'] / 'res' / r['variant'] / f"r{r['round']}" / r['job'] / 'events.jsonl'


def pick(outs):
    """{job: (runs, full, best row or None)}; best = shortest FULL row that has an events file. A cell present in several
    dirs (resumed rows are copied into the next session) counts once, preferring the copy that has its events file."""
    cells = {}
    for out in outs:
        for k, r in B.load_rows(out / 'rows.jsonl').items():
            r['_out'] = out
            if k not in cells or (events_file(r).is_file() and not events_file(cells[k]).is_file()):
                cells[k] = r
    by = {}
    for r in cells.values():
        by.setdefault(r['job'], []).append(r)
    res = {}
    for job, rs in sorted(by.items()):
        full = [r for r in rs if r['tier'] == 'pass' and r['status'] == 'pass']
        ok = [r for r in full if events_file(r).is_file()]
        best = min(ok, key=lambda r: (r.get('out_tokens') or 0, r.get('steps') or 0), default=None)
        res[job] = (len(rs), len(full), best)
    return res


def export(outs, dest, system=None):
    outs, dest = [Path(o) for o in outs], Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    picks = pick(outs)
    n = 0
    with (dest / 'p3_sft.jsonl').open('w', encoding='utf-8') as sft, \
            (dest / 'p3_pick.csv').open('w', encoding='utf-8', newline='') as cf:
        w = csv.writer(cf)
        w.writerow(['job', 'runs', 'full', 'picked_run', 'out_tokens'])
        for job, (runs, full, r) in picks.items():
            if r is None:
                w.writerow([job, runs, full, '', ''])
                continue
            run = f"{r['variant']}/r{r['round']}"
            sess = events_file(r).with_name('session.jsonl')
            msgs = session_messages(sess, system) if sess.is_file() else None
            if msgs is None:
                msgs = messages(events_file(r), system)
            sft.write(json.dumps({'job': job, 'run': run, 'out_tokens': r.get('out_tokens'), 'steps': r.get('steps'),
                                  'messages': msgs}, ensure_ascii=False) + '\n')
            w.writerow([job, runs, full, run, r.get('out_tokens')])
            n += 1
    return n, len(picks)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, nargs='+', help='bed output dir(s) (rows.jsonl + res/)')
    ap.add_argument('--dest', default=None, help='default: the first --out')
    ap.add_argument('--system', default=None, help='file with the system prompt to prepend to every record')
    a = ap.parse_args(argv)
    system = Path(a.system).read_text(encoding='utf-8') if a.system else None
    n, jobs = export(a.out, a.dest or a.out[0], system)
    print(f'[p3_export] {n} records from {jobs} jobs')
    return 0


if __name__ == '__main__':
    sys.exit(main())
