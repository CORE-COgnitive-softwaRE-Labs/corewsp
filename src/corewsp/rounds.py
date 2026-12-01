"""Frozen round evaluator (port of the paper's harness/program.py, second half). Never run by agents.

The harness calls `build` once per development fold (on the other four folds) and scores the held-out fold with
`corewsp.network.forward`; then once on all development rows for size and timing.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from corewsp import network as mlp
from corewsp.contract import MAX_BUILD_SECONDS, ProgramError, load_program


def load_task(task_dir):
    d = Path(task_dir)
    meta = json.loads((d / 'meta.json').read_text())
    y = np.load(d / 'y.npy')
    # soft labels (teacher-label variants, 2026-11-25): y in [0, 1] is a teacher's probability; otherwise 0 / 1
    y = y.astype(np.float64) if meta.get('soft_labels') else y.astype(np.int64)
    return pd.read_parquet(d / 'X.parquet'), y, np.load(d / 'folds.npy'), meta


def soft_auc(p, s):
    """AUC against soft labels: every row counts as a positive with weight p and as a negative with weight 1 - p;
    pairs (i, j), i != j, score 1 if s_i > s_j and 1/2 if tied. Equals the usual AUC for 0 / 1 labels."""
    p, s = np.asarray(p, float), np.asarray(s, float)
    o = np.argsort(s, kind='stable')
    p, s = p[o], s[o]
    q = 1 - p
    _, start, cnt = np.unique(s, return_index=True, return_counts=True)
    num, below = 0.0, 0.0                      # below: negative weight of strictly smaller scores
    for a, c in zip(start, cnt):
        pg, qg = p[a:a + c], q[a:a + c]
        num += pg.sum() * below + 0.5 * (pg.sum() * qg.sum() - float(pg @ qg))   # ties within the group, no self-pairs
        below += qg.sum()
    den = p.sum() * q.sum() - float(p @ q)
    return float(num / den)


def auc(y, s):
    y = np.asarray(y)
    if y.dtype.kind == 'f' and not np.isin(y, (0.0, 1.0)).all():
        return soft_auc(y, s)
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run_build(build, X, y):
    t0 = time.perf_counter()
    net = build(X.copy(), y.copy())
    secs = time.perf_counter() - t0
    if secs > MAX_BUILD_SECONDS:
        raise ProgramError(f'build took {secs:.0f} s (limit {MAX_BUILD_SECONDS:.0f})')
    size = mlp.check(net, set(X.columns))
    return net, size, secs


def evaluate(program_path, task_dir, full=True):
    """Mean fold AUC over the development folds (selection metric), pooled out-of-fold AUC, network size."""
    build = load_program(program_path)
    x, y, folds, _meta = load_task(task_dir)
    oof = np.zeros(len(y))
    t0 = time.perf_counter()
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        net, _, _ = run_build(build, x[tr].reset_index(drop=True), y[tr])
        s = mlp.forward(net, x[te].reset_index(drop=True))
        if not np.all(np.isfinite(s)):
            raise ProgramError(f'non-finite logits on fold {k}')
        oof[te] = s
    fa = [auc(y[folds == k], oof[folds == k]) for k in np.unique(folds)]
    out = {'cv_auc': float(np.mean(fa)), 'pooled_auc': auc(y, oof), 'fold_auc': fa,
           'cv_seconds': time.perf_counter() - t0}
    net = None
    if full:
        net, size, secs = run_build(build, x, y)
        out['network'] = size
        out['build_seconds'] = secs
        # memorisation flag (reviewed by the orchestrator): a hidden layer as wide as a large share of the rows
        out['flags'] = [f'hidden layer of width {w} vs {len(y)} rows' for w in size['hidden_widths'] if w > len(y) / 4]
        out['ok'] = True
    return out, oof, net
