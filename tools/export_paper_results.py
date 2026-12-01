"""Maintainer tool: export the paper's per-task-split results of every method to ``paper_results.csv``.

    python tools/export_paper_results.py --fork F --out dist/paper-results [--tabarena-cache DIR]

``F`` is the read-only analysis checkout the paper was produced from; nothing is written there. The paper's
main view is "one predictor per method" (every method fit once on all development rows); all of its inputs live
in ``F/analysis``. The appendix view uses TabArena's 8-fold bagged results for the baselines; those come from
TabArena's public artifacts (``hpo_results.parquet`` of the ``tabarena-*`` releases), cached under
``--tabarena-cache`` (default ``$TABARENA_CACHE/artifacts``; download them with the ``tabarena`` package,
``MethodMetadata.method_downloader().download_results()``). Without that cache the bagged rows are skipped.

Units: 30 binary TabArena-v0.1 tasks x splits 0, 1, 3, 4. Statistics are task-level: per task the median over its
splits, then the median over tasks. The tool recomputes every method's task-level median AUC and median ms per
1,000 test rows from the exported CSV and compares them with the paper's own analysis outputs; it exits non-zero
on a mismatch (|dAUC| > 1e-9 or relative d(ms) > 1e-6).

Outputs in --out: paper_results.csv (task, split, method, test_auc, ms_per_1k, device, source),
expected_numbers.json (the paper's numbers, copied from the analysis outputs, plus the method legend) and
verification.json (the comparison).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = (0, 1, 3, 4)
COLUMNS = ['task', 'split', 'method', 'test_auc', 'ms_per_1k', 'device', 'source']
AUC_TOL, MS_RTOL = 1e-9, 1e-6

# analysis/single_models.py name -> TabArena method name (as in the paper's analysis)
SINGLE = {'CatBoost': 'CAT', 'LightGBM': 'GBM', 'EBM': 'EBM', 'RandomForest': 'RF', 'Linear': 'LR',
          'RealMLP': 'REALMLP_GPU', 'TabPFN-3.5': 'TA-TABPFN-3.5', 'TabPFN-3.5-Fast': 'TA-TABPFN-3.5-FAST'}

# key -> (analysis method name, display name, view). 'single': one predictor per method (Table 1, Figure 1);
# 'bagged': TabArena's cached 8-fold bagged result (appendix view), timed by the same-config single fit.
METHODS = {
    'wsp': ('WSP agent MLP', 'CoreWSP', 'single'),
    'zs': ('WSP agent MLP, zero-shot (round 1)', 'CoreWSP (zero-shot, round 1)', 'single'),
    'dt': ('DT (tuned, ours)', 'Decision tree, tuned', 'single'),
    'cat': ('CAT (default, single)', 'CatBoost', 'single'),
    'cat_t': ('CAT (tuned, single)', 'CatBoost, tuned', 'single'),
    'ebm': ('EBM (default, single)', 'EBM', 'single'),
    'ebm_t': ('EBM (tuned, single)', 'EBM, tuned', 'single'),
    'rf': ('RF (default, single)', 'Random forest', 'single'),
    'rf_t': ('RF (tuned, single)', 'Random forest, tuned', 'single'),
    'lr': ('LR (default, single)', 'Linear model', 'single'),
    'lr_t': ('LR (tuned, single)', 'Linear model, tuned', 'single'),
    'realmlp': ('REALMLP_GPU (default, single)', 'RealMLP', 'single'),
    'realmlp_t': ('REALMLP_GPU (tuned, single)', 'RealMLP, tuned', 'single'),
    'pfn': ('TA-TABPFN-3.5 (default, single)', 'TabPFN-3.5, no cache', 'single'),
    'pfn_kv': ('TA-TABPFN-3.5-KV (default, single)', 'TabPFN-3.5, KV cache', 'single'),
    'pfnf': ('TA-TABPFN-3.5-FAST (default, single)', 'TabPFN-3.5-Fast, no cache', 'single'),
    'pfnf_kv': ('TA-TABPFN-3.5-FAST-KV (default, single)', 'TabPFN-3.5-Fast, KV cache', 'single'),
    'arch_dist': ('Agent architecture, distilled from TabPFN (our implementation)',
                  'CoreWSP architecture, distilled from TabPFN-3.5 (not in the paper)', 'single'),
    'arch_grad': ('Agent architecture, gradient-trained', 'CoreWSP architecture, gradient-trained', 'single'),
    'mlp_dist': ('TabPFN→MLP (distilled, our implementation)', 'TabPFN-3.5 -> MLP, distilled', 'single'),
    'hf_generated': ('HyperFast (generated, no fine-tuning; GPU)', 'HyperFast, generated', 'single'),
    'hf_finetuned': ('HyperFast (fine-tuned; GPU)', 'HyperFast, fine-tuned', 'single'),
    'cat_bag': ('CAT (default)', 'CatBoost (TabArena, 8-fold bagged)', 'bagged'),
    'cat_t_bag': ('CAT (tuned)', 'CatBoost, tuned (TabArena, 8-fold bagged)', 'bagged'),
    'ebm_bag': ('EBM (default)', 'EBM (TabArena, 8-fold bagged)', 'bagged'),
    'ebm_t_bag': ('EBM (tuned)', 'EBM, tuned (TabArena, 8-fold bagged)', 'bagged'),
    'rf_bag': ('RF (default)', 'Random forest (TabArena, 8-fold bagged)', 'bagged'),
    'rf_t_bag': ('RF (tuned)', 'Random forest, tuned (TabArena, 8-fold bagged)', 'bagged'),
    'lr_bag': ('LR (default)', 'Linear model (TabArena, 8-fold bagged)', 'bagged'),
    'lr_t_bag': ('LR (tuned)', 'Linear model, tuned (TabArena, 8-fold bagged)', 'bagged'),
    'realmlp_bag': ('REALMLP_GPU (default)', 'RealMLP (TabArena, 8-fold bagged)', 'bagged'),
    'realmlp_t_bag': ('REALMLP_GPU (tuned)', 'RealMLP, tuned (TabArena, 8-fold bagged)', 'bagged'),
    'pfn_bag': ('TA-TABPFN-3.5 (default)', 'TabPFN-3.5 (TabArena, 8-fold bagged)', 'bagged'),
    'pfnf_bag': ('TA-TABPFN-3.5-FAST (default)', 'TabPFN-3.5-Fast (TabArena, 8-fold bagged)', 'bagged'),
}
# TabArena re-releases absent from the cache the paper's analysis read (its bagged LR rows are those of
# tabarena-2025-10-20; the later re-release tabarena-2026-09-24/LinearModel moves the tuned LR median by +0.010).
PAPER_EXCLUDED_RELEASES = {('tabarena-2026-09-24', 'LinearModel')}
NAME_TO_KEY = {v[0]: k for k, v in METHODS.items() if v[2] == 'single'}
BAG_TO_KEY = {v[0]: k for k, v in METHODS.items() if v[2] == 'bagged'}


# ---------------------------------------------------------------- helpers (unit-tested)

def key(task: str, split: int) -> str:
    """Run key of a task-split in the analysis files: split 0 has no suffix."""
    return task if split == 0 else f'{task}_split{split}'


def complete(d: pd.DataFrame, n_units: int) -> pd.DataFrame:
    """Keep the methods with exactly ``n_units`` rows (as the paper: a method enters only if complete)."""
    n = d.groupby('method').size()
    return d[d.method.isin(n[n == n_units].index)]


def latest_release(d: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, fold, method) the row of the latest release (a later release supersedes earlier rows)."""
    return d.sort_values('release').groupby(['dataset', 'fold', 'method'], as_index=False).last()


def task_median(values: pd.Series, tasks: pd.Series) -> float:
    """Median over tasks of the per-task median over splits."""
    return float(values.groupby(tasks.values).median().median())


def task_level(df: pd.DataFrame) -> pd.DataFrame:
    """Per method: task-level median test AUC and median ms per 1,000 rows, and the number of tasks."""
    rows = {}
    for m, g in df.groupby('method', sort=False):
        rows[m] = {'median_auc': task_median(g.test_auc, g.task), 'median_ms': task_median(g.ms_per_1k, g.task),
                   'n_tasks': int(g.task.nunique()), 'n_units': len(g)}
    return pd.DataFrame(rows).T


def compare(got: float, want: float, rel: bool, tol: float) -> tuple[float, bool]:
    if rel:
        err = abs(got - want) / abs(want) if want else abs(got - want)
    else:
        err = abs(got - want)
    return err, bool(err <= tol)


# ---------------------------------------------------------------- loaders (mirror the paper's analysis)

def _j(p: Path) -> dict:
    return json.loads(p.read_text())


def load_ours(A: Path, tasks: list[str]) -> pd.DataFrame:
    """CoreWSP (locked network) and the tuned decision tree; CoreWSP timed by the vectorised CPU implementation
    (analysis/inference_time_fast), the tree by analysis/inference_time_c205. Also returns n_test per unit."""
    res = {0: pd.read_csv(A / 'split0x_results.csv')}
    for s in (1, 3, 4):
        res[s] = pd.read_csv(A / f'split{s}_results.csv')
    rows = []
    for s in SPLITS:
        r = res[s].set_index('task')
        for t in tasks:
            k = key(t, s)
            tim = _j(A / 'inference_time_c205' / f'{k}.json')
            fast = _j(A / 'inference_time_fast' / f'{k}.json')
            dt = tim['models'].get('DT_tuned')
            rows.append({'dataset': t, 'fold': s, 'method': METHODS['wsp'][0], 'metric_error': 1 - r.agent_test[t],
                             'time_infer_s': fast['models'].get('locked', {}).get('fast_s', np.nan), 'n_test': tim['n_test'],
                             'device': 'cpu', 'source': 'analysis/split*_results.csv; analysis/inference_time_fast'})
            rows.append({'dataset': t, 'fold': s, 'method': METHODS['dt'][0], 'metric_error': 1 - r.dt_test[t],
                             'time_infer_s': dt['seconds_median'] if dt else np.nan, 'n_test': tim['n_test'],
                             'device': 'cpu', 'source': 'analysis/split*_results.csv; analysis/inference_time_c205'})
    return pd.DataFrame(rows)


def load_singles(A: Path, tasks: list[str]) -> pd.DataFrame:
    """analysis/single_models: TabArena's default / tuned configurations, one predictor each."""
    rows = []
    for s in SPLITS:
        for t in tasks:
            for variant in ('default', 'tuned'):
                for dev in ('cpu', 'cuda'):
                    f = A / 'single_models' / f'{key(t, s)}.{variant}.{dev}.json'
                    if not f.exists():
                        continue
                    for name, r in _j(f)['methods'].items():
                        base, _, mode = name.partition('@')
                        if 'test_auc' in r and base in SINGLE:
                            m = SINGLE[base] + ('-KV' if mode == 'kv' else '')
                            rows.append({'dataset': t, 'fold': s, 'method': f'{m} ({variant}, single)',
                                             'metric_error': 1 - r['test_auc'], 'time_infer_s': r['e2e_s'],
                                             'device': 'gpu' if dev == 'cuda' else 'cpu',
                                             'source': f'analysis/single_models/*.{variant}.{dev}.json'})
    return complete(pd.DataFrame(rows), len(tasks) * len(SPLITS))


def load_extras(A: Path, tasks: list[str]) -> pd.DataFrame:
    """Zero-shot network, distilled MLP student, the agent's architecture gradient-trained / distilled."""
    wrap = all((A / 'distill_wrap' / key(t, s) / 'result.json').exists()
               and (A / 'inference_time_distill_fast' / f'{key(t, s)}.distill_wrap.json').exists()
               for s in SPLITS for t in tasks)
    ddir, dsuf = ('distill_wrap', 'distill_wrap') if wrap else ('distill', 'distill')
    rows = []
    for s in SPLITS:
        for t in tasks:
            k = key(t, s)
            arm = 'mlp_xhigh' if s == 0 else 'mlp'
            fast = _j(A / 'inference_time_fast' / f'{k}.json')['models']
            locked_s = fast.get('locked', {}).get('fast_s', np.nan)
            f, g = A / ddir / k / 'result.json', A / 'inference_time_distill_fast' / f'{k}.{dsuf}.json'
            if f.exists() and g.exists():
                r, tm = _j(f), _j(g)['models']
                if 'distill_mlp' in tm:
                    rows.append({'dataset': t, 'fold': s, 'method': METHODS['mlp_dist'][0],
                                     'metric_error': 1 - r['mlp']['test_auc'],
                                     'time_infer_s': tm['distill_mlp']['seconds_median'], 'device': 'cpu',
                                     'source': f'analysis/{ddir}; analysis/inference_time_distill_fast'})
            gt = A / 'grad_train' / (f'{k}.json' if arm == 'mlp' else f'{k}__{arm}.json')
            if gt.exists():
                runs = [q['test_auc'] for q in _j(gt)['runs'] if q['variant'] == 'scratch']
                if len(runs) == 3 and all(v is not None for v in runs):
                    rows.append({'dataset': t, 'fold': s, 'method': METHODS['arch_grad'][0],
                                     'metric_error': 1 - float(np.mean(runs)), 'time_infer_s': locked_s, 'device': 'cpu',
                                     'source': 'analysis/grad_train (mean of 3 seeds); analysis/inference_time_fast'})
            if f.exists():
                r = _j(f)
                if f'arch_{arm}' in r:
                    rows.append({'dataset': t, 'fold': s, 'method': METHODS['arch_dist'][0],
                                     'metric_error': 1 - r[f'arch_{arm}']['test_auc_mean'], 'time_infer_s': locked_s,
                                     'device': 'cpu', 'source': f'analysis/{ddir} (mean of 3 seeds); analysis/inference_time_fast'})
            zs = A / 'zero_shot' / f'{k}.json'
            if zs.exists():
                rows.append({'dataset': t, 'fold': s, 'method': METHODS['zs'][0], 'metric_error': 1 - _j(zs)['test_auc'],
                                 'time_infer_s': fast.get('zero_shot', {}).get('fast_s', np.nan), 'device': 'cpu',
                                 'source': 'analysis/zero_shot; analysis/inference_time_fast'})
    return complete(pd.DataFrame(rows), len(tasks) * len(SPLITS))


def load_hyperfast(A: Path, tasks: list[str]) -> pd.DataFrame:
    """HyperFast generated / fine-tuned (GPU); fails on some task-splits, so it is not completeness-filtered."""
    rows = []
    for s in SPLITS:
        for t in tasks:
            f = A / 'hyperfast' / f'{key(t, s)}.json'
            if f.exists():
                cf = _j(f)['configs']
                for k, c in (('hf_generated', 'generated'), ('hf_finetuned', 'finetuned')):
                    r = cf.get(c, {})
                    if 'test_auc' in r and 'gpu_predict_s' in r:
                        rows.append({'dataset': t, 'fold': s, 'method': METHODS[k][0], 'metric_error': 1 - r['test_auc'],
                                         'time_infer_s': r['gpu_predict_s'], 'device': 'gpu', 'source': 'analysis/hyperfast'})
    return pd.DataFrame(rows)


def load_bagged(cache: Path, tasks: list[str], singles: pd.DataFrame,
                exclude: set = PAPER_EXCLUDED_RELEASES) -> pd.DataFrame:
    """TabArena's public 8-fold bagged results: every tabarena-* release's hpo_results, the latest release per
    (dataset, fold, method), methods complete on all units without imputation. Inference time = the same
    configuration's single fit (as the paper: TabArena's own times cover 8 models on its hardware)."""
    frames = []
    for f in sorted(glob.glob(f'{cache}/tabarena-*/methods/*/results/hpo_results.parquet')):
        if (Path(f).parts[-5], Path(f).parts[-3]) in exclude:
            continue
        try:
            d = pd.read_parquet(f, columns=['dataset', 'fold', 'method', 'metric_error', 'imputed'])
        except (KeyError, ValueError, OSError):   # older releases have no 'imputed' column
            d = pd.read_parquet(f, columns=['dataset', 'fold', 'method', 'metric_error'])
            d['imputed'] = False
        d = d[d.dataset.isin(tasks) & d.fold.isin(SPLITS) & d.method.isin(BAG_TO_KEY)]
        if len(d):
            frames.append(d.assign(release=Path(f).parts[-5]))
    if not frames:
        return pd.DataFrame()
    d = latest_release(pd.concat(frames))
    imp = d.assign(imputed=d.imputed.astype('boolean').fillna(False)).groupby('method').imputed.sum()
    n = d.groupby('method').size()
    d = d[d.method.isin(n[(n == len(tasks) * len(SPLITS)) & (imp == 0)].index)].copy()
    st = singles.set_index(['method', 'dataset', 'fold'])
    sm = d.method.str.replace(')', ', single)', regex=False)
    d['time_infer_s'] = [st.time_infer_s.get((m, t, s), np.nan) for m, t, s in zip(sm, d.dataset, d.fold)]
    d['device'] = [st.device.get((m, t, s), '') for m, t, s in zip(sm, d.dataset, d.fold)]
    d['source'] = 'TabArena public artifacts ' + d.release + '/hpo_results.parquet; time: single fit'
    return d.drop(columns=['imputed', 'release'])


# ---------------------------------------------------------------- main

def build(A: Path, cache: Path | None) -> pd.DataFrame:
    tasks = pd.read_csv(A / 'split1_results.csv').task.tolist()
    me = load_ours(A, tasks)
    n_test = me.groupby('dataset').n_test.mean()      # mean test size over the four splits, per task
    sg = load_singles(A, tasks)
    parts = [me.drop(columns='n_test'), sg, load_extras(A, tasks), load_hyperfast(A, tasks)]
    if cache is not None and Path(cache).is_dir():
        parts.append(load_bagged(Path(cache), tasks, sg))
    d = pd.concat(parts, ignore_index=True)
    d['key'] = d.method.map(lambda m: NAME_TO_KEY.get(m, BAG_TO_KEY.get(m)))
    d = d[d.key.notna()]
    out = pd.DataFrame({'task': d.dataset, 'split': d.fold.astype(int), 'method': d.key,
                        'test_auc': 1 - d.metric_error,
                        # ms per 1,000 rows of the task's mean test size, as the paper (s per 1K, then x 1000)
                        'ms_per_1k': d.time_infer_s * 1000 / d.dataset.map(n_test) * 1000,
                        'device': d.device, 'source': d.source})
    order = {k: i for i, k in enumerate(METHODS)}
    return out.sort_values(['method', 'task', 'split'], key=lambda c: c.map(order) if c.name == 'method' else c,
                           ignore_index=True)[COLUMNS]


def expected(A: Path) -> dict:
    tl = _j(A / 'paper_tasklevel.json')
    exp = {'single': {}, 'bagged': {}}
    for k in tl['median_auc']:
        exp['single'][k] = {'median_auc': tl['median_auc'][k], 'median_ms': tl['median_ms'][k],
                            'from': 'analysis/paper_tasklevel.json'}
    for k in ('hf_generated', 'hf_finetuned'):
        h = tl['hyperfast'][k]
        exp['single'][k] = {'median_auc': h['median_auc'], 'median_ms': h['median_ms'],
                            'from': 'analysis/paper_tasklevel.json (hyperfast)'}
    for view in ('single', 'bagged'):
        fr = pd.read_csv(A / f'paper_frontier_auc_{view}_s.csv', index_col=0)
        names = NAME_TO_KEY if view == 'single' else {**NAME_TO_KEY, **BAG_TO_KEY}
        for m, r in fr.iterrows():
            k = names.get(m)
            if k is None or k in exp[view] or (view == 'bagged' and k in exp['single']):
                continue
            exp[view][k] = {'median_auc': float(r.auc_median), 'median_ms': float(r.median_time_infer_s_per_1K) * 1000,
                            'from': f'analysis/paper_frontier_auc_{view}_s.csv'}
        for m, r in fr.iterrows():      # the paper's tie-aware Pareto flag of each method in its figure
            k = names.get(m)
            if k is not None and k in exp[view]:
                exp[view][k]['pareto'] = bool(r.pareto)
    return exp


def verify(df: pd.DataFrame, exp: dict) -> list[dict]:
    tl = task_level(df)
    rows = []
    for view in ('single', 'bagged'):
        for k, e in exp[view].items():
            r = {'method': k, 'view': view, 'expected_auc': e['median_auc'], 'expected_ms': e['median_ms'],
                 'from': e['from']}
            if k in tl.index:
                r['got_auc'], r['got_ms'] = float(tl.loc[k, 'median_auc']), float(tl.loc[k, 'median_ms'])
                r['n_tasks'], r['n_units'] = int(tl.loc[k, 'n_tasks']), int(tl.loc[k, 'n_units'])
                r['auc_err'], ok1 = compare(r['got_auc'], e['median_auc'], False, AUC_TOL)
                r['ms_rel_err'], ok2 = compare(r['got_ms'], e['median_ms'], True, MS_RTOL)
                r['ok'] = ok1 and ok2
            else:
                r['ok'] = False
            rows.append(r)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--fork', required=True, type=Path, help='read-only analysis checkout (contains analysis/)')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--tabarena-cache', type=Path,
                    default=Path(os.environ['TABARENA_CACHE']) / 'artifacts' if os.environ.get('TABARENA_CACHE') else None,
                    help="TabArena artifacts dir (contains tabarena-*/methods/*/results/hpo_results.parquet)")
    a = ap.parse_args(argv)
    A = a.fork / 'analysis'
    df = build(A, a.tabarena_cache)
    exp = expected(A)
    rows = verify(df, exp)
    bad = [r for r in rows if not r['ok']]
    reported = {}
    for r in bad:          # methods the export cannot reproduce: reported values only
        reported[r['method']] = {'view': r['view'], 'median_auc': r['expected_auc'], 'median_ms': r['expected_ms'],
                                 'from': r['from'], 'reason': 'not reproduced from the exported per-split rows'}
    df = df[~df.method.isin(reported)]
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / 'paper_results.csv', index=False, float_format='%.17g')
    doc = {'rule': 'per task the median over its splits (0, 1, 3, 4), then the median over the 30 tasks',
           'ms_per_1k': 'inference seconds of the task-split x 10^6 / mean test rows of the task over its 4 splits',
           'methods': {k: {'name': v[1], 'analysis_name': v[0], 'view': v[2]} for k, v in METHODS.items()},
           'expected': exp, 'as_reported': reported}
    for name in ('paper_tasklevel.json', 'paper_tests.json', 'paper_numbers.json'):
        doc[name.removesuffix('.json')] = _j(A / name)
    (a.out / 'expected_numbers.json').write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n')
    (a.out / 'verification.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(f'{"method":14s} {"view":7s} {"n":>3s} {"AUC got":>10s} {"AUC paper":>10s} {"|dAUC|":>8s} '
          f'{"ms got":>10s} {"ms paper":>10s} {"rel d":>8s} ok')
    for r in rows:
        if 'got_auc' in r:
            print(f'{r["method"]:14s} {r["view"]:7s} {r["n_tasks"]:3d} {r["got_auc"]:10.6f} {r["expected_auc"]:10.6f} '
                  f'{r["auc_err"]:8.1e} {r["got_ms"]:10.4f} {r["expected_ms"]:10.4f} {r["ms_rel_err"]:8.1e} {r["ok"]}')
        else:
            print(f'{r["method"]:14s} {r["view"]:7s} missing')
    print(f'{len(df)} rows, {df.method.nunique()} methods -> {a.out}; {len(rows) - len(bad)} exact, '
          f'{len(bad)} as_reported')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
