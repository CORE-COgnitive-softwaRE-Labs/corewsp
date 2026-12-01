"""Figure 1 of the paper from the bundle (no LLM): median test AUC vs median ms per 1,000 rows, Pareto front.

    python experiments/reproduce_figure1.py [--bundle dist/corewsp-paper-v1] [--out results]

Writes figure1.{png,pdf,svg} (light) and figure1_dark.{png,pdf,svg}, figure1_points.csv and the Figure 1 section of
check.md. Needs matplotlib (extra `paper`). Same as `corewsp reproduce figure1`.
"""
import argparse
import sys

from corewsp.reproduce import reproduce

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--bundle', default='dist/corewsp-paper-v1')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    sys.exit(reproduce('figure1', a.bundle, out=a.out))
