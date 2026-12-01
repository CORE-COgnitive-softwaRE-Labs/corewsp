"""Score (and optionally time) the locked network of bundle runs on their TabArena test rows (no LLM).

    python experiments/score_locked.py --task credit-g [--split 1] [--bundle dist/corewsp-paper-v1] [--retime]

Downloads the split's test rows from OpenML once (corewsp.tabarena.export, cached in --data-dir), recomputes the
test AUC from rounds/round_RR/network.npz of the locked round and compares it with final.json: status match,
near-tie or roundoff (explained floating-point differences, see `corewsp reproduce`) or differ. Without --split all
four paper splits (0, 1, 3, 4) are scored. Prints one JSON line per task split; exits 1 only if one differs, as
`corewsp reproduce`.
"""
import argparse
import json
import sys
from pathlib import Path

from corewsp.reproduce import (
    SPLITS,
    default_data_dir,
    rescore_unit,
    run_key,
    test_rows,
    time_unit,
)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--task', required=True)
    ap.add_argument('--split', type=int, choices=SPLITS)
    ap.add_argument('--bundle', default='dist/corewsp-paper-v1')
    ap.add_argument('--data-dir')
    ap.add_argument('--retime', action='store_true', help='also time 5 warm end-to-end passes on this machine')
    a = ap.parse_args()
    data_dir = Path(a.data_dir) if a.data_dir else default_data_dir()
    bad = 0
    for s in ([a.split] if a.split is not None else SPLITS):
        run_dir = Path(a.bundle) / 'runs' / run_key(a.task, s)
        X, y = test_rows(a.task, s, data_dir)
        r = rescore_unit(run_dir, X, y)
        if a.retime:
            seconds, diff = time_unit(run_dir, X)
            r['ms_per_1k_this_machine'] = seconds * 1e6 / len(X)
            r['max_abs_logit_diff_fast_vs_reference'] = diff
        bad += r['status'] == 'differ'
        print(json.dumps(r))
    sys.exit(1 if bad else 0)
