"""Aggregation and selection helpers of tools/export_paper_results.py on toy data."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    'export_paper_results', Path(__file__).resolve().parents[1] / 'tools' / 'export_paper_results.py')
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)


def test_key():
    assert E.key('churn', 0) == 'churn'
    assert E.key('churn', 3) == 'churn_split3'


def test_task_median_is_median_of_per_task_medians():
    # task a: splits 0.1, 0.2, 0.9 -> 0.2; task b: 0.5, 0.7 -> 0.6; task c: 0.3 -> 0.3; median(0.2, 0.6, 0.3) = 0.3
    tasks = pd.Series(['a', 'a', 'a', 'b', 'b', 'c'])
    vals = pd.Series([0.1, 0.2, 0.9, 0.5, 0.7, 0.3])
    assert E.task_median(vals, tasks) == pytest.approx(0.3)
    assert np.median(vals) != pytest.approx(0.3)          # not the median over units


def test_task_level_per_method():
    df = pd.DataFrame({'task': ['a', 'a', 'b', 'b'] * 2, 'split': [0, 1] * 4,
                       'method': ['x'] * 4 + ['y'] * 4,
                       'test_auc': [0.6, 0.8, 0.9, 0.9, 0.5, 0.5, 0.7, 0.9],
                       'ms_per_1k': [1, 3, 5, 5, 2, 2, 2, 2.0]})
    tl = E.task_level(df)
    assert tl.loc['x', 'median_auc'] == pytest.approx(0.8)      # median(0.7, 0.9)
    assert tl.loc['x', 'median_ms'] == pytest.approx(3.5)       # median(2, 5)
    assert tl.loc['y', 'median_auc'] == pytest.approx(0.65)     # median(0.5, 0.8)
    assert tl.loc['y', 'n_tasks'] == 2 and tl.loc['y', 'n_units'] == 4


def test_complete_drops_partial_methods():
    d = pd.DataFrame({'method': ['a'] * 4 + ['b'] * 3 + ['c'] * 5})
    assert set(E.complete(d, 4).method) == {'a'}


def test_latest_release_supersedes():
    d = pd.DataFrame({'dataset': ['t'] * 3, 'fold': [0] * 3, 'method': ['LR (default)'] * 3,
                      'metric_error': [0.3, 0.1, 0.2],
                      'release': ['tabarena-2025-10-20', 'tabarena-2026-09-24', 'tabarena-2025-06-12']})
    out = E.latest_release(d)
    assert len(out) == 1 and out.metric_error.iloc[0] == 0.1


def test_compare_tolerances():
    assert E.compare(0.8, 0.8 + 5e-10, False, E.AUC_TOL)[1]
    assert not E.compare(0.8, 0.8 + 5e-9, False, E.AUC_TOL)[1]
    assert E.compare(100.0, 100.00005, True, E.MS_RTOL)[1]
    assert not E.compare(100.0, 100.001, True, E.MS_RTOL)[1]


def _parquet(root, release, method_dir, rows):
    p = root / release / 'methods' / method_dir / 'results'
    p.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(p / 'hpo_results.parquet')


def test_load_bagged_selection(tmp_path):
    pytest.importorskip('pyarrow')
    tasks = ['t1', 't2']
    units = [(t, s) for t in tasks for s in E.SPLITS]

    def rows(method, err, imputed=False, extra=()):
        return {'dataset': [t for t, _ in units] + [u[0] for u in extra],
                'fold': [s for _, s in units] + [u[1] for u in extra],
                'method': [method] * (len(units) + len(extra)), 'metric_error': [err] * (len(units) + len(extra)),
                'imputed': [imputed] * (len(units) + len(extra))}

    # unknown dataset / split 2 rows are ignored; the later release wins; an excluded re-release is skipped
    _parquet(tmp_path, 'tabarena-2025-06-12', 'CatBoost', rows('CAT (default)', 0.3, extra=[('zz', 0), ('t1', 2)]))
    _parquet(tmp_path, 'tabarena-2026-07-13', 'CatBoost', rows('CAT (default)', 0.2))
    _parquet(tmp_path, 'tabarena-2025-10-20', 'LinearModel', rows('LR (default)', 0.25))
    _parquet(tmp_path, 'tabarena-2026-09-24', 'LinearModel', rows('LR (default)', 0.15))
    _parquet(tmp_path, 'tabarena-2025-06-12', 'ExplainableBM', rows('EBM (default)', 0.2, imputed=True))
    _parquet(tmp_path, 'beyondarena-2026-09-24', 'RandomForest', rows('RF (default)', 0.2))   # not a tabarena-* suite
    singles = pd.DataFrame([{'method': m, 'dataset': t, 'fold': s, 'time_infer_s': 0.5, 'device': 'cpu'}
                            for m in ('CAT (default, single)', 'LR (default, single)') for t, s in units])
    d = E.load_bagged(tmp_path, tasks, singles, exclude={('tabarena-2026-09-24', 'LinearModel')})
    assert set(d.method) == {'CAT (default)', 'LR (default)'}             # EBM imputed, RF not tabarena-*
    assert len(d) == 2 * len(units)
    assert np.allclose(d[d.method == 'CAT (default)'].metric_error, 0.2)
    assert np.allclose(d[d.method == 'LR (default)'].metric_error, 0.25)
    assert (d.time_infer_s == 0.5).all() and (d.device == 'cpu').all()
    d2 = E.load_bagged(tmp_path, tasks, singles, exclude=set())
    assert np.allclose(d2[d2.method == 'LR (default)'].metric_error, 0.15)
