"""Score the d38 side checker: judge_rows.jsonl -> judge_summary.json + a short table (stdlib only, runs on the PC).

Per judge variant: verdict x tier confusion (BAD should catch fail and near, GOOD should keep pass); AUC of the
'badness' score (confidence signed by verdict: BAD c -> c, GOOD c -> 100-c, no verdict -> 50) and of the missing-rule
count, for not-pass (near+fail) vs pass and for fail vs pass; within-job AUC (pairs inside the same job only);
operating point: share of fail / near rows caught when at most 20 % of the pass rows are flagged.
"""

import argparse
import collections
import json
from pathlib import Path

PASS_FLAG_MAX = 0.20


def bad_score(r):
    c = r.get('confidence')
    if r.get('verdict') not in ('GOOD', 'BAD') or c is None:
        return 50.0
    return float(c) if r['verdict'] == 'BAD' else 100.0 - c


def _pair_wins(pos, neg):
    """(wins, pairs): P(score of pos > score of neg), ties count half."""
    w = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return w, len(pos) * len(neg)


def auc(pos, neg):
    w, n = _pair_wins(pos, neg)
    return round(w / n, 3) if n else None


def within_job_auc(rows, key, positive):
    """Pooled over jobs: only pairs (positive row, pass row) of the same job."""
    w = n = 0
    for job in {r['job'] for r in rows}:
        jr = [r for r in rows if r['job'] == job]
        a, b = _pair_wins([key(r) for r in jr if positive(r)], [key(r) for r in jr if r['tier'] == 'pass'])
        w, n = w + a, n + b
    return round(w / n, 3) if n else None


def operating_point(rows, key):
    """Flag rows with score >= t; the lowest t that flags <= 20 % of the pass rows (max coverage)."""
    pas = [key(r) for r in rows if r['tier'] == 'pass']
    if not pas:
        return None
    best = None
    for t in sorted({key(r) for r in rows}, reverse=True):
        if sum(s >= t for s in pas) / len(pas) > PASS_FLAG_MAX:
            break
        best = t
    if best is None:
        return {'threshold': None, 'pass_flagged': 0.0, 'fail_caught': 0.0, 'near_caught': 0.0, 'notpass_caught': 0.0}
    out = {'threshold': best, 'pass_flagged': round(sum(s >= best for s in pas) / len(pas), 3)}
    for name, sel in (('fail', lambda r: r['tier'] == 'fail'), ('near', lambda r: r['tier'] == 'near'),
                      ('notpass', lambda r: r['tier'] != 'pass')):
        ks = [key(r) for r in rows if sel(r)]
        out[name + '_caught'] = round(sum(s >= best for s in ks) / len(ks), 3) if ks else None
    return out


def score_variant(rows):
    conf = {t: collections.Counter(str(r.get('verdict')) for r in rows if r['tier'] == t) for t in ('pass', 'near', 'fail')}
    miss = lambda r: r.get('missing_rules') or 0   # noqa: E731
    s = {'n': len(rows), 'tiers': dict(collections.Counter(r['tier'] for r in rows)),
         'no_verdict': sum(r.get('verdict') not in ('GOOD', 'BAD') for r in rows),
         'truncated': sum(bool(r.get('truncated')) for r in rows),
         'confusion_verdict_by_tier': {t: dict(c) for t, c in conf.items()},
         'judge_tokens_mean': round(sum(r.get('judge_tokens') or 0 for r in rows) / max(len(rows), 1)),
         'seconds_mean': round(sum(r.get('seconds') or 0 for r in rows) / max(len(rows), 1), 1)}
    for tag, pos in (('notpass', lambda r: r['tier'] != 'pass'), ('fail', lambda r: r['tier'] == 'fail')):
        pas = [r for r in rows if r['tier'] == 'pass']
        pr = [r for r in rows if pos(r)]
        for kname, key in (('conf', bad_score), ('missing', miss)):
            s[f'auc_{kname}_{tag}'] = auc([key(r) for r in pr], [key(r) for r in pas])
            s[f'auc_within_job_{kname}_{tag}'] = within_job_auc(rows, key, pos)
    s['op_conf'] = operating_point(rows, bad_score)
    s['op_missing'] = operating_point(rows, miss)
    return s


def table(summary):
    L = ['variant n  noV | BAD-share fail/near/pass | AUC conf np/f  jobAUC np/f | AUC miss np/f jobAUC np/f | @<=20%pass flagged: fail near (conf)']
    for v, s in summary['variants'].items():
        c = s['confusion_verdict_by_tier']
        sh = lambda t: round(c[t].get('BAD', 0) / max(sum(c[t].values()), 1), 2)   # noqa: E731
        op = s['op_conf'] or {}
        L.append(f"{v:7} {s['n']:<3} {s['no_verdict']:<3} | {sh('fail'):.2f}/{sh('near'):.2f}/{sh('pass'):.2f}"
                 f" | {s['auc_conf_notpass']}/{s['auc_conf_fail']} {s['auc_within_job_conf_notpass']}/{s['auc_within_job_conf_fail']}"
                 f" | {s['auc_missing_notpass']}/{s['auc_missing_fail']} {s['auc_within_job_missing_notpass']}/{s['auc_within_job_missing_fail']}"
                 f" | {op.get('fail_caught')} {op.get('near_caught')} (pass flagged {op.get('pass_flagged')})")
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('rows', help='judge_rows.jsonl')
    ap.add_argument('--out', default=None, help='judge_summary.json path (default: next to the rows)')
    args = ap.parse_args(argv)
    rows = [json.loads(l) for l in Path(args.rows).read_text(encoding='utf-8').splitlines() if l.strip()]
    rows = [r for r in rows if not r.get('error')]
    latest = {}   # a retried (id, variant) keeps its last good row
    for r in rows:
        latest[(r['id'], r['variant'])] = r
    by_v = collections.defaultdict(list)
    for r in latest.values():
        by_v[r['variant']].append(r)
    summary = {'variants': {v: score_variant(rs) for v, rs in sorted(by_v.items())}}
    out = Path(args.out) if args.out else Path(args.rows).with_name('judge_summary.json')
    out.write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(table(summary))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
