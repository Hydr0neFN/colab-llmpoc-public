"""K15 (P3): omp-v3 sample generation on a Colab VM. Reuses k12_bed.main for the setup and the bed run (variant O only,
jobs = the uploaded train jobs T*/E*, never X-set), with --lanes concurrent cells and --stop-after-full.

--max-hours (optional, default no cap) is the CU guard: counted from this script's start; no cell starts later than
(cap - cell timeout), so the last in-flight cell ends inside the cap. --shard I/N (1-based) runs every N-th job of the
sorted list, so N sessions started with I=1..N run disjoint job sets. Resume: /content/poc/resume_rows.jsonl (uploaded by run_colab --resume-rows)
seeds rows.jsonl, so done (job, round) cells are skipped. Out: /content/out (rows.jsonl, res.tgz, summary.json, DONE,
k12_bed.DONE) + k15_p3.DONE (always written).
Checkpoints: every finished cell (its res/<variant>/r<N>/<job> dir + its rows line) is tarred into /content/out/ckpt/ck-NNNN.tgz
within 30 s; run_colab pulls these every 2 min into runs/<session>/out, so a killed session loses only the cells in flight. Uploaded flat into /content/poc by run_colab.py.
"""

import argparse
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import threading
import time

POC = Path(__file__).resolve().parent
sys.path.insert(0, str(POC))

import k12_bed as K12   # noqa: E402

TRAIN_JOB = re.compile(r'[TE]\d+')


def train_jobs(tgz, wanted=None):
    """Job ids of the uploaded tar (or the wanted ones); anything but T*/E* is refused (X-set never goes into P3)."""
    with tarfile.open(tgz) as tf:
        jobs = sorted({n.split('/')[0] for n in tf.getnames()})
    jobs = wanted.split(',') if wanted else jobs
    bad = [j for j in jobs if not TRAIN_JOB.fullmatch(j)]
    if bad:
        raise ValueError('not a train job: ' + ','.join(bad))
    return jobs


def shard(jobs, spec):
    """spec 'I/N' (1 <= I <= N): jobs[I-1::N] of the sorted list; None = all."""
    if not spec:
        return jobs
    i, n = (int(x) for x in spec.split('/'))
    if not 1 <= i <= n:
        raise ValueError('--shard I/N needs 1 <= I <= N, got ' + spec)
    return sorted(jobs)[i - 1::n]


def ckpt_loop(out, stop, every=30):
    """Ship each finished cell once (rows line + cell dir) as out/ckpt/ck-NNNN.tgz; rows present at start were resumed, not shipped."""
    ck = out / 'ckpt'
    ck.mkdir(exist_ok=True)

    def lines():
        p = out / 'rows.jsonl'
        return [x for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []

    shipped = set(lines())
    while True:
        last = stop.wait(every)
        try:
            new = []
            for line in lines():
                if line in shipped:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:   # half-written line: next round
                    continue
                d = out / 'res' / r['variant'] / f"r{r['round']}" / r['job']
                if d.is_dir():
                    new.append((line, d))
            if new:
                name = f"ck-{len(list(ck.glob('ck-*.tgz'))) + 1:04d}"
                data = ''.join(line + '\n' for line, _ in new).encode('utf-8')
                with tarfile.open(ck / (name + '.tmp'), 'w:gz') as tf:
                    for _, d in new:
                        tf.add(d, arcname=d.relative_to(out).as_posix())
                    info = tarfile.TarInfo('rows.part.jsonl')
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                os.replace(ck / (name + '.tmp'), ck / (name + '.tgz'))
                shipped.update(line for line, _ in new)
        except Exception as e:   # checkpointing must never kill the run
            print('[k15] ckpt error', repr(e)[:200], flush=True)
        if last:
            return


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--k', type=int, default=4, help='rounds per job')
    ap.add_argument('--stop-after-full', type=int, default=2)
    ap.add_argument('--lanes', type=int, default=4)
    ap.add_argument('--max-hours', type=float, default=0, help='0 = no cap')
    ap.add_argument('--shard', default=None, help='I/N: run the I-th of N disjoint job slices')
    ap.add_argument('--timeout', type=int, default=1800, help='per cell, seconds')
    ap.add_argument('--jobs', default=None, help='comma list; default all jobs of jobs.tgz')
    ap.add_argument('--variant', default='O')
    args, rest = ap.parse_known_args()
    out = Path('/content/out')
    out.mkdir(parents=True, exist_ok=True)
    rc = 1
    try:
        jobs = shard(train_jobs(POC / 'jobs.tgz', args.jobs), args.shard)
        cfg = json.loads((POC / 'variants_smoke.json').read_text(encoding='utf-8'))
        cfg['variants'] = [v for v in cfg['variants'] if v['name'] == args.variant]
        if not cfg['variants']:
            raise ValueError('no variant ' + args.variant)
        (POC / 'variants_p3.json').write_text(json.dumps(cfg), encoding='utf-8')
        if (POC / 'resume_rows.jsonl').exists() and not (out / 'rows.jsonl').exists():
            shutil.copy(POC / 'resume_rows.jsonl', out / 'rows.jsonl')
        deadline = t0 + args.max_hours * 3600 - args.timeout - 120 if args.max_hours else 0
        sys.argv = ['k12_bed.py', '--variants', str(POC / 'variants_p3.json'), '--jobs', ','.join(jobs),
                    '--rounds', str(args.k), '--lanes', str(args.lanes), '--stop-after-full', str(args.stop_after_full),
                    '--deadline-ts', str(deadline), '--timeout', str(args.timeout), *[a for a in rest if a != '--']]
        print(f'[k15] {len(jobs)} jobs, k={args.k}, lanes={args.lanes}, deadline in {(deadline - t0) / 3600 if deadline else 0:.2f} h (0 = none)', flush=True)
        stop = threading.Event()
        ck = threading.Thread(target=ckpt_loop, args=(out, stop), daemon=True)
        ck.start()
        try:
            rc = K12.main()
        finally:
            stop.set()
            ck.join(timeout=120)   # final pass ships the last cells
    except Exception as e:
        print('[k15] ERROR', repr(e)[:400], flush=True)
        (out / 'k15_error.txt').write_text(repr(e), encoding='utf-8')
        rc = 1
    finally:
        (out / 'k15_p3.DONE').write_text(f'{rc}\n', encoding='utf-8')
        print(f'[k15] DONE rc={rc} elapsed {(time.time() - t0) / 3600:.2f} h', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
