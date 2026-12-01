"""Table 1 of the paper from the bundle (no LLM): results/table1.{md,csv} and results/check.md.

    python experiments/reproduce_table1.py [--bundle dist/corewsp-paper-v1] [--out results] [--rescore] [--jobs N]

Same as `corewsp reproduce table1`. --rescore downloads the TabArena test rows from OpenML (extra `tabarena`) and
recomputes every CoreWSP test AUC from the locked network.npz (must match final.json within 1e-9).
"""
import argparse
import sys

from corewsp.reproduce import reproduce

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--bundle', default='dist/corewsp-paper-v1')
    ap.add_argument('--out', default='results')
    ap.add_argument('--rescore', action='store_true')
    ap.add_argument('--data-dir')
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    sys.exit(reproduce('table1', a.bundle, out=a.out, rescore=a.rescore, data_dir=a.data_dir, jobs=a.jobs))
