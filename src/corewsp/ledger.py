"""Round ledger and selection lock (port of the paper's harness/ledger.py). Used by the harness, never by agents.

A run directory holds `arm.json` (task, arm, budget, agent, task_dir), one `round_RR/` per submitted round
(program.py, summary.json, oof.npy, network.npz), `rounds.jsonl`, and, once locked, `selection.json`.
A failed round (static check, exception, invalid network) is recorded with ok=false and its error; it still uses
the budget. Selection: among valid rounds, the smallest network (nonzero weights) whose cv_auc (mean fold AUC) is
within DELTA of the best; ties go to the lowest round.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from corewsp import network
from corewsp.rounds import evaluate

DELTA = 0.001

_SHORT = ('round', 'ok', 'error', 'cv_auc', 'pooled_auc', 'fold_auc', 'network', 'flags', 'build_seconds')
_JSONL = ('round', 'cv_auc', 'pooled_auc', 'network', 'ok', 'hypothesis')


class LedgerError(ValueError):
    """A submission or lock the ledger refuses (wrong round number, exhausted budget, locked, ...)."""


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / 'arm.json').exists():
            raise LedgerError(f'no ledger at {self.path} (missing arm.json)')
        self.arm = json.loads((self.path / 'arm.json').read_text())

    @classmethod
    def create(cls, path, task_dir, max_rounds=20, agent='', arm='corewsp', task_dir_ref=None):
        """`task_dir_ref`: what arm.json stores as `task_dir` instead of the absolute path (relative values are
        resolved against the ledger directory, so a run directory can be moved and does not name host paths)."""
        path, task_dir = Path(path), Path(task_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        arm_json = {'task': task_dir.name, 'arm': arm, 'max_rounds': max_rounds, 'agent': agent,
                    'task_dir': task_dir_ref if task_dir_ref is not None else str(task_dir)}
        (path / 'arm.json').write_text(json.dumps(arm_json, indent=1))
        return cls(path)

    @property
    def task_dir(self):
        """The task directory scored against; a relative `task_dir` in arm.json is relative to the ledger dir."""
        return (self.path / self.arm['task_dir']).resolve()

    @property
    def locked(self):
        return (self.path / 'selection.json').exists()

    def rounds(self):
        return [json.loads((r / 'summary.json').read_text()) for r in sorted(self.path.glob('round_*'))
                if (r / 'summary.json').exists()]

    def submit(self, round, program, hypothesis):
        if self.locked:
            raise LedgerError('selection locked; no further rounds')
        done = [r['round'] for r in self.rounds()]
        nxt = (max(done) + 1) if done else 1
        if round != nxt:
            raise LedgerError(f'next round must be {nxt}')
        if round > self.arm['max_rounds']:
            raise LedgerError(f"budget of {self.arm['max_rounds']} rounds exhausted")
        if not hypothesis.strip():
            raise LedgerError('request needs a "hypothesis"')
        rd = self.path / f'round_{round:02d}'
        rd.mkdir()
        try:
            return self._run_round(round, program, hypothesis, rd)
        except BaseException:   # interrupted before summary.json: drop the incomplete round dir, never wedge
            if not (rd / 'summary.json').exists():
                shutil.rmtree(rd, ignore_errors=True)
            raise

    def _run_round(self, round, program, hypothesis, rd):
        t0 = time.perf_counter()
        try:
            shutil.copy(program, rd / 'program.py')
            out, oof, net = evaluate(rd / 'program.py', self.task_dir)
            np.save(rd / 'oof.npy', oof)
            network.to_npz(net, rd / 'network.npz')
        except Exception as e:  # noqa: BLE001  a failed round (incl. missing program) still uses the budget
            out = {'ok': False, 'error': f'{type(e).__name__}: {e}'[-3000:], 'cv_auc': None, 'pooled_auc': None,
                   'fold_auc': None, 'network': None, 'flags': []}
        summary = {'round': round, 'task': self.arm['task'], 'arm': self.arm['arm'], **out,
                   'hypothesis': hypothesis, 'wall_seconds': time.perf_counter() - t0}
        (rd / 'summary.json').write_text(json.dumps(summary, indent=1))
        with open(self.path / 'rounds.jsonl', 'a') as fh:
            fh.write(json.dumps({k: summary.get(k) for k in _JSONL}) + '\n')
        return {k: summary.get(k) for k in _SHORT}

    def lock(self, reason):
        if self.locked:
            raise LedgerError('already locked')
        all_rounds = self.rounds()
        rs = [r for r in all_rounds if r['ok']]
        if not rs:
            raise LedgerError('no valid rounds')
        best = max(r['cv_auc'] for r in rs)
        pick = min((r for r in rs if r['cv_auc'] >= best - DELTA),
                   key=lambda r: (r['network']['nonzero'], r['round']))
        sel = {'task': self.arm['task'], 'arm': self.arm['arm'], 'selected_round': pick['round'],
               'cv_auc': pick['cv_auc'], 'best_cv_auc': best, 'nonzero': pick['network']['nonzero'],
               'rounds_used': len(all_rounds), 'reason': reason}
        (self.path / 'selection.json').write_text(json.dumps(sel, indent=1))
        return sel

    def selected_network(self):
        if not self.locked:
            raise LedgerError('not locked; no selected network')
        sel = json.loads((self.path / 'selection.json').read_text())
        return network.from_npz(self.path / f"round_{sel['selected_round']:02d}" / 'network.npz')
