"""Re-run the agent on one paper task split with the paper's configuration (this one DOES call the LLM agent).

    python experiments/rerun_paper.py --task credit-g --split 1 [--runs-dir runs] [--yes]

Equivalent to `corewsp rerun`: exports the TabArena split from OpenML (development rows -> task directory, test rows
kept apart), then `corewsp run` on the task directory with configs/paper.yaml's setup (claude-opus-5-5, effort
xhigh, 20 rounds, read from the file; lock rule delta 0.001). Writes a new run directory `<runs-dir>/<task_key>-rerun-<time>`; the bundle
runs are never touched. The locked network is scored once on the test rows after the lock.
"""
import argparse
import sys
from pathlib import Path

from corewsp.reproduce import SPLITS, rerun

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--task', required=True)
    ap.add_argument('--split', required=True, type=int, choices=SPLITS)
    ap.add_argument('--runs-dir', default='runs')
    ap.add_argument('--data-dir')
    ap.add_argument('--name')
    ap.add_argument('--config', help='paper config (default: configs/paper.yaml)')
    ap.add_argument('--yes', action='store_true')
    a = ap.parse_args()
    run_dir = rerun(a.task, a.split, runs_dir=a.runs_dir, data_dir=a.data_dir, name=a.name, config=a.config, yes=a.yes)
    sys.exit(0 if (Path(run_dir) / 'result.json').is_file() else 1)
