"""PC-only unit check: bed.grade() must give the same tier (and partial counts) as xgrade on stored result dirs.
Usage: python check_grade.py <xgrade.jsonl> <xres-root> <jobs-dir> CELL/JOB [CELL/JOB ...]
On Windows `bash` resolves to WSL, so the original Git-bash bash_command of the PC harness is patched in (set $PC_HARNESS to that private harness file; it is not in this repo)."""
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_linux as H   # noqa: E402
import bed                  # noqa: E402

if sys.platform == 'win32':
    import importlib.util
    spec = importlib.util.spec_from_file_location('pc', os.environ['PC_HARNESS'])   # path of the private Windows harness (not in this repo)
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    H.bash_command = pc.bash_command
    H.kill_tree = pc.kill_tree


def main(jsonl, xres, jobs, cells):
    ref = {(r['cell'], r['job']): r for r in map(json.loads, Path(jsonl).read_text(encoding='utf-8').splitlines())}
    bad = 0
    for cj in cells:
        cell, job = cj.split('/')
        got = bed.grade(Path(xres) / cell / job / f'{job}.json', jobs)
        want = ref[(cell, job)]
        ok = (got['tier'] == want['tier'] and got.get('partial') == want.get('partial')
              and got['end'] == want['end'] and got['steps'] == want['turns'] and got['out_tokens'] == want['out_tok'])
        bad += not ok
        print('OK  ' if ok else 'DIFF', cj, 'bed:', got['tier'], got.get('partial'), got['end'], got['steps'], got['out_tokens'],
              '| xgrade:', want['tier'], want.get('partial'), want['end'], want['turns'], want['out_tok'])
    return bad


if __name__ == '__main__':
    sys.exit(1 if main(*sys.argv[1:4], sys.argv[4:]) else 0)
