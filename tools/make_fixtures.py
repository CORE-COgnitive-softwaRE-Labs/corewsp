"""Regenerate the git-ignored fixture data (X.parquet, y.npy, folds.npy, meta.json) from OpenML.

    pip install -e ".[tabarena]"
    python tools/make_fixtures.py

Downloads the three TabArena tasks behind tests/fixtures (split 4 of churn, credit-g and
blood-transfusion-service-center) and writes the development rows next to the committed programs. The split's test
rows are exported to a temporary directory and discarded.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from corewsp import tabarena

FIXTURES = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures'
SPLIT = 4
TASKS = {                      # dataset -> directory that holds <dataset>_split4/
    'churn': FIXTURES,
    'credit-g': FIXTURES / 'paper_programs',
    'blood-transfusion-service-center': FIXTURES / 'paper_programs',
}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for name, parent in TASKS.items():
            tabarena.export(name, SPLIT, parent, Path(tmp) / 'test')


if __name__ == '__main__':
    main()
