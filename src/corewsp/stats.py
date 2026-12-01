"""The paper's task-level statistics.

The four splits (0, 1, 3, 4) of a TabArena task share most of their rows, so no statistic is taken over the 120
task-splits. Per task the median over its splits, then the median over the tasks; paired differences and time
ratios are formed per task-split first and aggregated the same way; wins / ties / losses count tasks, from the
per-task medians (tie: |median difference| <= 1e-6). The 95% interval of a median difference is a bootstrap over
tasks (10,000 resamples, numpy ``default_rng(0)``). These are the definitions of the paper's analysis code
(``paper_tables.task_stats``, ``paper_tasklevel.tmed``); the inputs are pandas Series indexed by (task, split).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIE = 1e-6     # the paper: |difference| <= 1e-6 is a tie


def per_task(s: pd.Series) -> pd.Series:
    """Per task (index level 0) the median over its splits; tasks in sorted order."""
    return s.groupby(level=0).median()


def tmed(s: pd.Series) -> float:
    """Median over tasks of the per-task median over splits."""
    return float(per_task(s).median())


def task_level(df: pd.DataFrame) -> pd.DataFrame:
    """Rows (task, split, method, test_auc, ms_per_1k) -> per (method, task) the median over splits."""
    return df.groupby(['method', 'task'])[['test_auc', 'ms_per_1k']].median()


def wtl(a: pd.Series, b: pd.Series, tie: float = TIE) -> tuple[int, int, int]:
    """Wins / ties / losses of `a` against `b` over tasks, from the per-task medians of the paired split
    differences a - b (units present in both)."""
    per = per_task((a - b).dropna())
    w, l_ = int((per > tie).sum()), int((per < -tie).sum())
    return w, len(per) - w - l_, l_


def median_diff_ci(d: pd.Series, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Median over tasks of the per-task median difference, with a 95% bootstrap interval over tasks (the paper:
    `n_boot` resamples of the tasks with replacement, numpy default_rng(seed), 2.5% / 97.5% quantiles).
    `d` holds per-split differences indexed by (task, split), or one value per task (a flat index)."""
    per = per_task(d.dropna()) if isinstance(d.index, pd.MultiIndex) else d.dropna().sort_index()
    v = per.to_numpy(float)
    rng = np.random.default_rng(seed)
    bm = [np.median(rng.choice(v, len(v))) for _ in range(n_boot)]
    return float(per.median()), float(np.quantile(bm, .025)), float(np.quantile(bm, .975))


def speedup(t_method: pd.Series, t_ours: pd.Series) -> float:
    """Paired speed-up: per task-split time(method) / time(ours), per task the median, then over tasks."""
    return tmed((t_method / t_ours).dropna())


def pareto_front(auc: pd.Series, ms: pd.Series) -> list:
    """Methods on the (lower time, higher AUC) front, fastest first; tie-aware as the paper: sorted by time (then
    AUC, descending), a method joins only if its AUC is strictly above every faster (or equally fast) one's."""
    p = pd.DataFrame({'auc': auc, 'ms': ms})
    order = p.sort_values(['ms', 'auc'], ascending=[True, False], kind='stable').index
    front, best = [], -np.inf
    for m in order:
        if p.loc[m, 'auc'] > best:
            front.append(m)
            best = p.loc[m, 'auc']
    return front
