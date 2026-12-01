"""Task-level statistics of the paper (per task the median over its splits, then over tasks)."""
import numpy as np
import pandas as pd
import pytest

from corewsp import stats


def units(values):
    """{task: [v_split0, v_split1, v_split3, v_split4]} -> Series indexed by (task, split)."""
    idx, vals = [], []
    for t, vs in values.items():
        for s, v in zip((0, 1, 3, 4), vs):
            idx.append((t, s))
            vals.append(v)
    return pd.Series(vals, index=pd.MultiIndex.from_tuples(idx, names=['task', 'split']), dtype=float)


def test_task_level_median_of_split_medians():
    df = pd.DataFrame({'task': ['A'] * 4 + ['B'] * 4, 'split': [0, 1, 3, 4] * 2, 'method': 'm',
                       'test_auc': [0.80, 0.82, 0.81, 0.83, 0.70, 0.70, 0.70, 0.72],
                       'ms_per_1k': [1, 2, 3, 4, 10, 10, 10, 10]})
    tl = stats.task_level(df)
    assert tl.loc[('m', 'A'), 'test_auc'] == pytest.approx(0.815)
    assert tl.loc[('m', 'B'), 'test_auc'] == pytest.approx(0.70)
    assert tl.loc[('m', 'A'), 'ms_per_1k'] == pytest.approx(2.5)
    assert stats.tmed(units({'A': [0.80, 0.82, 0.81, 0.83], 'B': [0.7] * 4, 'C': [0.9] * 4})) == pytest.approx(0.815)


def test_wtl_simple():
    a = units({'A': [0.80, 0.82, 0.81, 0.83], 'B': [0.70] * 4, 'C': [0.90] * 4, 'D': [0.6, 0.6, 0.6, 0.6]})
    b = units({'A': [0.80] * 4, 'B': [0.72] * 4, 'C': [0.90] * 4, 'D': [0.7, 0.5, 0.5, 0.7]})
    # per-task medians of the paired split differences: A +0.015, B -0.02, C 0, D 0 (median of -0.1, .1, .1, -.1)
    assert stats.wtl(a, b) == (1, 2, 1)
    # a difference below the paper's tie tolerance (1e-6) is a tie
    assert stats.wtl(a + 1e-7, a) == (0, 4, 0)


def test_ci_seeded_deterministic():
    d = units({t: [v, v + 0.01, v - 0.01, v] for t, v in zip('ABCDEFGH', (0.01, -0.02, 0.0, 0.03, 0.005, -0.004,
                                                                          0.02, 0.011))})
    m1 = stats.median_diff_ci(d)
    assert m1 == stats.median_diff_ci(d, n_boot=10_000, seed=0)
    per = d.groupby(level=0).median()
    rng = np.random.default_rng(0)
    bm = [np.median(rng.choice(per.values, len(per))) for _ in range(10_000)]
    assert m1 == (float(per.median()), float(np.quantile(bm, .025)), float(np.quantile(bm, .975)))
    assert m1[1] <= m1[0] <= m1[2]
    assert stats.median_diff_ci(d, n_boot=20, seed=1) != stats.median_diff_ci(d, n_boot=20, seed=0)


def test_speedup_paired_per_split_then_tasks():
    t_ours = units({'A': [1, 1, 2, 2], 'B': [1] * 4, 'C': [2] * 4})
    t_m = units({'A': [4, 2, 2, 8], 'B': [10] * 4, 'C': [2] * 4})
    # ratios A: 4, 2, 1, 4 -> 3; B: 10; C: 1 -> median 3 (not the ratio of median times)
    assert stats.speedup(t_m, t_ours) == pytest.approx(3.0)


def test_pareto_tie_aware():
    pts = pd.DataFrame({'auc': [0.85, 0.84, 0.83, 0.83, 0.80], 'ms': [100, 3, 0.7, 0.7, 0.5]},
                       index=['pfn', 'cat', 'wsp', 'twin', 'fast'])
    # of two points at the same time and AUC only the first (in index order) is on the front
    assert stats.pareto_front(pts.auc, pts.ms) == ['fast', 'wsp', 'cat', 'pfn']
