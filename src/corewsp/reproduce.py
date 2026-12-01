"""`corewsp reproduce`: the paper's Table 1 and Figure 1 from the bundle, without any LLM call.

    corewsp reproduce all --bundle dist/corewsp-paper-v1 [--rescore] [--retime] [--out results]

Inputs: the bundle's `paper_results.csv` (one row per task, split and method: test AUC and inference ms per 1,000
test rows), its `expected_numbers.json` (the paper's own numbers, from its analysis code) and its `runs/`.

  table1   results/table1.{md,csv}: per method the median test AUC, CoreWSP's wins / ties / losses against it, the
           median paired AUC difference (CoreWSP - method) with its 95% bootstrap interval, the median ms per 1,000
           rows and the paired speed-up; task-level statistics (corewsp.stats). Also checks that every CoreWSP test
           AUC in the runs' final.json equals the one in paper_results.csv.
  figure1  results/figure1.{png,pdf,svg} (+ figure1_dark.*): median test AUC vs median ms per 1,000 rows (log x),
           the tie-aware Pareto front, colours by model family.
  --rescore  downloads each task's TabArena test rows from OpenML (corewsp.tabarena.export, extra `tabarena`) and
           recomputes every CoreWSP test AUC from the locked round's network.npz; must match final.json within 1e-9.
  --retime   times each locked network end to end on this machine (raw table -> probabilities, float64, median of
           5 warm passes per 1,000 test rows) -> results/retime.csv; reported as "your machine", never merged into
           the paper's time columns.

`results/check.md` (and `check.json`) compares every number of ONE invocation with the paper's: ✓ match, ≈ near-tie /
≈ roundoff (rescore only, explained floating-point differences), ✗ differs or missing, "as reported" (a paper value
the bundle cannot re-derive). `reproduce` exits non-zero on any ✗.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from corewsp import stats

SPLITS = (0, 1, 3, 4)
AUC_TOL = 1e-9          # absolute, for AUCs, differences and interval ends
REL_TOL = 1e-9          # relative, for times and speed-ups
RESCORE_TOL = 1e-9

# Table 1 of the paper, in its order (analysis/paper_tables.py ROWS), then HyperFast over the tasks it completes,
# then the CoreWSP architecture distilled from TabPFN-3.5 (computed by the paper's analysis, not shown in the paper).
ROWS = [('pfn', 'TabPFN-3.5, no cache'), ('pfn_kv', 'TabPFN-3.5, KV cache'), ('cat_t', 'CatBoost, tuned'),
        ('realmlp_t', 'RealMLP, tuned'), ('cat', 'CatBoost'), ('mlp_dist', 'TabPFN-3.5 → MLP, distilled'),
        ('wsp', 'CoreWSP'), ('ebm', 'EBM'), ('zs', 'CoreWSP (zero-shot)'), ('rf', 'Random forest'),
        ('arch_grad', 'CoreWSP architecture, gradient-trained'), ('dt', 'Decision tree, tuned'),
        ('lr', 'Linear model')]
HF_ROWS = [('hf_generated', 'HyperFast, generated †'), ('hf_finetuned', 'HyperFast, fine-tuned †')]
EXTRA_ROWS = [('arch_dist', 'CoreWSP architecture, distilled from TabPFN-3.5 ‡')]
SECTION = {'wsp': 'main', **{k: 'main' for k, _ in ROWS}, **{k: 'hyperfast' for k, _ in HF_ROWS},
           **{k: 'extra' for k, _ in EXTRA_ROWS}}

# Figure 1: the methods of the paper's figure (one predictor per method; analysis/paper_frontier_auc_single_s.csv)
FIG = {'pfn': ('TabPFN-3.5 (no cache)', 'Foundation Model'), 'pfn_kv': ('TabPFN-3.5 (KV cache)', 'Foundation Model'),
       'pfnf': ('TabPFN-3.5-Fast (no cache)', 'Foundation Model'),
       'pfnf_kv': ('TabPFN-3.5-Fast (KV cache)', 'Foundation Model'),
       'hf_generated': ('HyperFast (generated)', 'Foundation Model'),
       'hf_finetuned': ('HyperFast (fine-tuned)', 'Foundation Model'),
       'realmlp': ('RealMLP', 'Neural Network'), 'realmlp_t': ('RealMLP, tuned', 'Neural Network'),
       'mlp_dist': ('TabPFN→MLP (distilled)', 'Neural Network'),
       'arch_grad': ('CoreWSP arch., gradient-trained', 'Neural Network'),
       'cat': ('CatBoost', 'Tree-based'), 'cat_t': ('CatBoost, tuned', 'Tree-based'),
       'ebm': ('EBM', 'Tree-based'), 'ebm_t': ('EBM, tuned', 'Tree-based'),
       'rf': ('Random forest', 'Tree-based'), 'rf_t': ('Random forest, tuned', 'Tree-based'),
       'dt': ('Decision tree, tuned', 'Tree-based'),
       'lr': ('Linear model', 'Baseline'), 'lr_t': ('Linear model, tuned', 'Baseline'),
       'wsp': ('CoreWSP', 'System'), 'zs': ('CoreWSP (zero-shot)', 'System'),
       'arch_dist': ('CoreWSP arch., distilled ‡', 'System')}
FIG_NOT_IN_PAPER = {'arch_dist'}      # drawn hollow, not part of the front
# The paper's front (analysis/paper_frontier_auc_single_s.csv, column `pareto`), fastest first.
# (the paper's Pareto front is read from expected_numbers.json: `expected.single.<key>.pareto`)
FAMILY_COLORS = {'Foundation Model': '#5aa9e6', 'Neural Network': '#b07cf0', 'Tree-based': '#5cb85c',
                 'System': '#eb6834', 'Baseline': '#9e9e9e'}      # the paper's colours
FAMILY_MARKERS = {'Foundation Model': 'o', 'Neural Network': 's', 'Tree-based': '^', 'System': 'D',
                  'Baseline': 'v'}
# check.md statuses: mark and the summary word
STATUS = {'match': '✓', 'near-tie': '≈ near-tie', 'roundoff': '≈ roundoff', 'differ': '✗',
          'as-reported': 'as reported'}
ROUNDOFF_TOL = 1e-6     # rescore: a non-tie difference up to this size, with its diagnosis, is "≈ roundoff"


# ------------------------------------------------------------------------------------------------------- inputs

def load(bundle):
    """(paper_results DataFrame, expected_numbers dict) of a bundle directory."""
    b = Path(bundle)
    for f in ('paper_results.csv', 'expected_numbers.json'):
        if not (b / f).is_file():
            raise SystemExit(f'{b / f} missing: is {b} the paper bundle? (corewsp fetch)')
    return pd.read_csv(b / 'paper_results.csv'), json.loads((b / 'expected_numbers.json').read_text())


def pivots(df):
    auc = df.pivot_table(index=['task', 'split'], columns='method', values='test_auc', aggfunc='first')
    ms = df.pivot_table(index=['task', 'split'], columns='method', values='ms_per_1k', aggfunc='first')
    return auc, ms


def _label(key, exp):
    return dict(ROWS + HF_ROWS + EXTRA_ROWS).get(key) or exp.get('methods', {}).get(key, {}).get('name', key)


# ------------------------------------------------------------------------------------------------------ table 1

def compute_table(df, exp=None):
    """Table 1 rows (methods absent from `df` are skipped)."""
    exp = exp or {}
    auc, ms = pivots(df)
    w, tw = auc['wsp'], ms['wsp']
    rows = []
    for key, _ in ROWS + HF_ROWS + EXTRA_ROWS:
        if key not in auc:
            continue
        a = auc[key].dropna()                       # HyperFast: only the task-splits it completes
        r = {'key': key, 'method': _label(key, exp), 'section': SECTION[key],
             'n_tasks': int(a.index.get_level_values(0).nunique()), 'n_units': len(a),
             'median_auc': stats.tmed(a), 'median_ms': stats.tmed(ms[key].loc[a.index])}
        if key != 'wsp':
            d = w.loc[a.index] - a
            r['wins'], r['ties'], r['losses'] = stats.wtl(w.loc[a.index], a)
            r['median_diff'], r['ci_lo'], r['ci_hi'] = stats.median_diff_ci(d)
            r['speedup'] = stats.speedup(ms[key].loc[a.index], tw.loc[a.index])
        rows.append(r)
    cols = ['key', 'method', 'section', 'n_tasks', 'n_units', 'median_auc', 'wins', 'ties', 'losses', 'median_diff',
            'ci_lo', 'ci_hi', 'median_ms', 'speedup']
    return pd.DataFrame(rows).reindex(columns=cols)


def _f3(v):
    return '0.000' if abs(v) < 5e-4 else f'{v:+.3f}'


def _fms(v):
    return f'{v:.1f}' if v < 100 else f'{v:.0f}'


def _fsp(v):
    return f'{v:.0f}' if v >= 10 else f'{v:.1f}'


def table_markdown(tab):
    head = ('| Method | AUC | W / T / L | ΔAUC [95% CI] | ms | speed-up |\n'
            '|---|--:|--:|--:|--:|--:|')
    lines, prev = [head], None
    for _, r in tab.iterrows():
        sec = 'wsp' if r.key == 'wsp' else r.section
        if prev is not None and sec != prev:
            lines.append('| | | | | | |')
        prev = sec
        if r.key == 'wsp':
            lines.append(f'| **{r.method}** | **{r.median_auc:.3f}** | – | – | {_fms(r.median_ms)} | – |')
            continue
        lines.append(f'| {r.method} | {r.median_auc:.3f} | {int(r.wins)} / {int(r.ties)} / {int(r.losses)} | '
                     f'{_f3(r.median_diff)} [{_f3(r.ci_lo)}, {_f3(r.ci_hi)}] | {_fms(r.median_ms)} | '
                     f'{_fsp(r.speedup)} |')
    n = tab.set_index('key').n_tasks
    notes = [
        '',
        (f'Task-level statistics over the {int(n.get("wsp", 30))} binary TabArena tasks (splits 0, 1, 3, 4): per task '
         'the median over its splits, then the median over tasks. W / T / L: tasks where CoreWSP\'s median paired '
        'AUC difference is above / within / below ±1e-6. ΔAUC: median over tasks of CoreWSP − method, 95% '
        'bootstrap interval over tasks (10,000 resamples, seed 0). ms: median inference ms per 1,000 test rows '
        '(CPU methods on one 8-thread CPU node, GPU methods on one RTX PRO 6000). speed-up: median of the paired '
        'ratio time(method) / time(CoreWSP).')]
    if 'hf_generated' in n or 'hf_finetuned' in n:
        notes.append(f'† HyperFast: paired over the {int(n.get("hf_generated", n.get("hf_finetuned")))} tasks it '
                     'completes (it fails on every split of kddcup09_appetency).')
    if 'arch_dist' in n:
        notes.append('‡ Not in the paper: the CoreWSP architecture distilled from TabPFN-3.5 (computed by the '
                     'paper\'s analysis; reported for completeness).')
    return '\n'.join(lines + notes) + '\n'


def _paper_values(key, exp):
    """{quantity: expected value} of a Table 1 row, from the paper's task-level analysis outputs."""
    tl, tests = exp.get('paper_tasklevel', {}), exp.get('paper_tests', {})
    out = {}
    hf = tl.get('hyperfast', {}).get(key)
    if hf:
        out['median AUC'], out['median ms'], out['speed-up'] = hf['median_auc'], hf['median_ms'], hf['speedup']
    else:
        if key in tl.get('median_auc', {}):
            out['median AUC'] = tl['median_auc'][key]
        if key in tl.get('median_ms', {}):
            out['median ms'] = tl['median_ms'][key]
        if key in tl.get('speedup', {}):
            out['speed-up'] = tl['speedup'][key]['median']
    t = tests.get(key)
    if t:
        out['W / T / L'] = (t['wins_tasks'], t['ties_tasks'], t['losses_tasks'])
        out['median ΔAUC'] = t['median_task_diff']
        if t.get('ci95'):
            out['ΔAUC CI low'], out['ΔAUC CI high'] = t['ci95']
    return out


def _ok(q, got, want):
    if q == 'W / T / L':
        return tuple(int(x) for x in got) == tuple(want), '='
    if q in ('median ms', 'speed-up'):
        err = abs(got - want) / abs(want) if want else abs(got - want)
        return err <= REL_TOL, f'rel {err:.1e}'
    err = abs(got - want)
    return err <= AUC_TOL, f'{err:.1e}'


def _fmt(v):
    if isinstance(v, tuple):
        return ' / '.join(str(int(x)) for x in v)
    return f'{v:.10g}'


def check_table(tab, exp):
    """Check lines of Table 1 against the paper; returns (lines, counts). Every Table 1 row (ROWS, HF_ROWS) must be
    reproduced and have its paper values: a row missing from paper_results.csv, or a reproduced quantity without a
    paper value, is ✗ (a method listed in `as_reported` is shown "as reported"). Rows not in the paper (EXTRA_ROWS)
    are compared where the paper's analysis has a value."""
    lines = ['| method | quantity | reproduced | paper | difference | |', '|---|---|--:|--:|--:|:-:|']
    counts = dict.fromkeys(STATUS, 0)
    as_rep = exp.get('as_reported', {}) or {}
    have = set(tab.key)
    for key, lab in ROWS + HF_ROWS:
        if key in have:
            continue
        if key in as_rep:
            counts['as-reported'] += 1
            e = as_rep[key]
            lines.append(f'| {lab} (`{key}`) | median AUC, median ms | – | {e.get("median_auc")}, {e.get("median_ms")} | '
                         f'not reproducible from paper_results.csv | as reported |')
        else:
            counts['differ'] += 1
            lines.append(f'| {lab} (`{key}`) | all | missing from paper_results.csv | | | ✗ |')
    for _, r in tab.iterrows():
        want = _paper_values(r.key, exp)
        got = {'median AUC': r.median_auc, 'median ms': r.median_ms}
        if r.key != 'wsp':
            got |= {'W / T / L': (r.wins, r.ties, r.losses), 'median ΔAUC': r.median_diff,
                    'ΔAUC CI low': r.ci_lo, 'ΔAUC CI high': r.ci_hi, 'speed-up': r.speedup}
        for q, g in got.items():
            if q not in want:
                if r.section == 'extra':
                    lines.append(f'| {r.method} (`{r.key}`) | {q} | {_fmt(g)} | (not in the paper) | | – |')
                else:
                    counts['differ'] += 1
                    lines.append(f'| {r.method} (`{r.key}`) | {q} | {_fmt(g)} | missing from expected_numbers.json '
                                 '| | ✗ |')
                continue
            ok, diff = _ok(q, g, want[q])
            counts['match' if ok else 'differ'] += 1
            lines.append(f'| {r.method} (`{r.key}`) | {q} | {_fmt(g)} | {_fmt(want[q])} | {diff} | '
                         f'{"✓" if ok else "✗"} |')
    return lines, counts


def final_auc(run_dir):
    """CoreWSP's test AUC recorded in a run's final.json (`test_auc`, or `test_score` for the split-0 runs)."""
    f = json.loads((Path(run_dir) / 'final.json').read_text())
    return f['test_auc'] if 'test_auc' in f else f['test_score']


def run_key(task, split):
    return task if int(split) == 0 else f'{task}_split{int(split)}'


def check_bundle_runs(bundle, df):
    """CoreWSP's per-task-split test AUC: final.json of every bundle run vs paper_results.csv -> (lines, counts)."""
    runs = Path(bundle) / 'runs'
    w = df[df.method == 'wsp']
    bad, n = [], 0
    for t, s, v in zip(w.task, w.split, w.test_auc):
        k = run_key(t, s)
        if not (runs / k / 'final.json').is_file():
            bad.append(f'| `{k}` | final.json missing | | ✗ |')
            continue
        got = final_auc(runs / k)
        n += 1
        if abs(got - v) > AUC_TOL:
            bad.append(f'| `{k}` | {got:.12g} | {v:.12g} | ✗ |')
    lines = [(f'CoreWSP test AUC in `runs/<task_key>/final.json` vs `paper_results.csv`, {len(w)} task-splits '
              f'(|difference| <= {AUC_TOL:g}):'), '']
    if not len(w):
        bad.append('| (no CoreWSP rows in paper_results.csv) | | | ✗ |')
    if bad:
        lines += ['| run | final.json | paper_results.csv | |', '|---|--:|--:|:-:|'] + bad
    else:
        lines.append(f'✓ all {n} agree')
    return lines, {'match': 0 if bad else 1, 'differ': len(bad)}


def table1(bundle, rescore=False, out='results', data_dir=None, jobs=1, tasks=None, check=None):
    """Table 1 -> out/table1.{md,csv} and the table / bundle (and, with `rescore`, rescore) sections of
    out/check.md (written by this call unless a `Check` of a larger invocation is passed). Returns the table."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    own = check is None
    check = check or Check(bundle, f'table1{" --rescore" if rescore else ""}')
    df, exp = load(bundle)
    tab = compute_table(df, exp)
    tab.to_csv(out / 'table1.csv', index=False, float_format='%.17g')
    (out / 'table1.md').write_text('# Table 1 (reproduced)\n\n' + table_markdown(tab))
    lines, counts = check_table(tab, exp)
    check.add('Table 1 vs the paper',
              [(f'Tolerances: AUCs, ΔAUC and interval ends {AUC_TOL:g} absolute; ms and speed-ups {REL_TOL:g} '
                'relative; W / T / L exact. Paper values: `expected_numbers.json` (`paper_tasklevel`, `paper_tests`).'),
               ''] + lines, counts)
    blines, bcounts = check_bundle_runs(bundle, df)
    check.add('Bundle runs vs paper_results.csv', blines, bcounts)
    if rescore:
        rescore_all(bundle, out, data_dir=data_dir, jobs=jobs, tasks=tasks, check=check)
    if own:
        check.write(out)
    return tab


# ------------------------------------------------------------------------------------------------------- check.md

def _private_free(text):
    """`text` with the working directory as '.' and the home directory as '~' (check.md is meant to be shared)."""
    return text.replace(str(Path.cwd()), '.').replace(str(Path.home()), '~')


class Check:
    """The check sections of ONE reproduce invocation; `write` replaces out/check.md and out/check.json."""

    def __init__(self, bundle, command=''):
        import os
        import platform
        import sys
        self.sections = []
        self.counts = dict.fromkeys(STATUS, 0)
        threads = {v: os.environ[v] for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
                   if v in os.environ}
        self.meta = {'bundle': _private_free(str(bundle)), 'command': f'corewsp reproduce {command}'.strip(),
                     'argv': _private_free(' '.join(sys.argv[1:])) if sys.argv and 'pytest' not in sys.argv[0] else '',
                     'started': time.strftime('%Y-%m-%d %H:%M:%S'),
                     'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                     'pinned': bool(os.environ.get('COREWSP_PINNED')), 'blas_threads': threads or 'default',
                     'machine': platform.machine()}

    def add(self, title, lines, counts):
        self.sections.append((title, lines))
        for k, v in counts.items():
            self.counts[k] += int(v)

    def summary(self):
        c = self.counts
        return (f'{c["match"]} ✓ match, {c["near-tie"]} ≈ near-tie, {c["roundoff"]} ≈ roundoff, '
                f'{c["differ"]} ✗ differ' + (f', {c["as-reported"]} as reported' if c['as-reported'] else ''))

    def write(self, out):
        import shutil
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(out / '.check', ignore_errors=True)        # sections of older versions
        m = self.meta
        head = ['# Reproduction check', '',
                ('Every reproduced number against the paper\'s (`corewsp reproduce`; no LLM calls). All sections '
                 'below come from this one invocation.'), '',
                f'- command: `{m["command"]}`' + (f' (argv: `{m["argv"]}`)' if m['argv'] else ''),
                f'- bundle: `{m["bundle"]}`',
                (f'- environment: Python {m["python"]}, numpy {m["numpy"]}, pandas {m["pandas"]}, '
                 f'COREWSP_PINNED {"set" if m["pinned"] else "unset"}, BLAS threads: {m["blas_threads"]}, '
                 f'{m["machine"]}'),
                f'- started: {m["started"]}', '',
                f'**Summary: {self.summary()}.**', '',
                ('Marks: ✓ match; ≈ near-tie and ≈ roundoff (rescore only: a floating-point difference explained in '
                 'the rescore section); ✗ differs or missing; "as reported" a paper value that cannot be '
                 're-derived from the bundle.'), '']
        body = []
        for title, lines in self.sections:
            body += [f'## {title}', ''] + list(lines) + ['']
        (out / 'check.md').write_text('\n'.join(head + body))
        (out / 'check.json').write_text(json.dumps({'meta': m, 'counts': self.counts}, indent=1) + '\n')
        return out / 'check.md'


def read_check(out):
    """{'meta': ..., 'counts': ...} of the last invocation that wrote `out` (None if there is none)."""
    f = Path(out) / 'check.json'
    return json.loads(f.read_text()) if f.is_file() else None


def main_check_failed(out) -> bool:
    """True if the last invocation's check.md has a ✗ (or there is no check)."""
    c = read_check(out)
    return c is None or c['counts']['differ'] > 0


def check_counts(out):
    """(✓ match, ≈ near-tie, ≈ roundoff, ✗ differ) of the last invocation that wrote `out`."""
    c = read_check(out)['counts']
    return c['match'], c['near-tie'], c['roundoff'], c['differ']


# ------------------------------------------------------------------------------------------------------ rescoring

def selected_network(run_dir):
    """(round, network dict) of the locked round of a bundle run."""
    from corewsp import network
    run_dir = Path(run_dir)
    sel = json.loads((run_dir / 'selection.json').read_text())['selected_round']
    return int(sel), network.from_npz(run_dir / 'rounds' / f'round_{int(sel):02d}' / 'network.npz')


def near_tie_range(y, s, rel=1e-12):
    """(lowest, highest) AUC over all orderings of logits that differ by at most `rel` (relative; absolute below 1):
    the spread a floating-point summation order can cause through near-tied logits."""
    o = np.argsort(s, kind='stable')
    s, y = np.asarray(s, float)[o], np.asarray(y)[o].astype(np.int64)
    tol = rel * np.maximum(1.0, np.abs(s))
    grp = np.concatenate([[0], np.cumsum(np.diff(s) > np.maximum(tol[1:], tol[:-1]))])
    pos = np.bincount(grp, weights=y)
    neg = np.bincount(grp, weights=1 - y)
    below = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
    strict, amb = float(pos @ below), float(pos @ neg)
    n = pos.sum() * neg.sum()
    return strict / n, (strict + amb) / n


def _preactivations(net, X):
    """Largest |pre-activation| of every layer (input of each ReLU, and the logit) on the rows X."""
    from corewsp import network
    h, out = network.preprocess(net, X), []
    Ls = network.layers(net)
    for i, (W, b) in enumerate(Ls):
        h = h @ W.T + b
        out.append(float(np.abs(h).max()) if h.size else 0.0)
        if i < len(Ls) - 1:
            h = np.maximum(h, 0.0)
    return out


def rescore_unit(run_dir, X, y):
    """Recompute CoreWSP's test AUC of one bundle run from its locked network.npz on test rows (X, y).

    `status`:
      'match'     |difference| <= 1e-9;
      'near-tie'  larger, but final.json's AUC lies within the range of AUCs over the orderings of rows whose logits
                  differ by <= 1e-12 (relative): a different summation order can reorder those rows;
      'roundoff'  not explained by near ties, |difference| <= 1e-6, and the diagnosis (largest |pre-activation| per
                  layer) is recorded: roundoff of large pre-activations reaches the logits themselves;
      'differ'    anything else.
    """
    from corewsp import network
    from corewsp.rounds import auc
    rnd, net = selected_network(run_dir)
    y = np.asarray(y)
    s = network.forward(net, X)
    got = auc(y, s)
    want = final_auc(run_dir)
    d = abs(got - want)
    r = {'key': Path(run_dir).name, 'round': rnd, 'n_test': len(y), 'rescored_auc': got, 'final_auc': want,
         'abs_diff': d, 'ok': bool(d <= RESCORE_TOL), 'status': 'match', 'note': ''}
    if r['ok']:
        return r
    lo, hi = near_tie_range(y, s)
    pre = _preactivations(net, X)
    r.update(near_tie_lo=lo, near_tie_hi=hi, max_preact_per_layer=json.dumps([float(f'{v:.3e}') for v in pre]))
    diag = 'largest |pre-activation| per layer: [' + ', '.join(f'{v:.1e}' for v in pre) + ']'
    if lo - RESCORE_TOL <= want <= hi + RESCORE_TOL and hi > lo:
        r['status'] = 'near-tie'
        r['note'] = (f'any AUC in [{lo:.9f}, {hi:.9f}] results from orderings of logits within 1e-12 (relative); '
                     f'final.json lies inside; {diag}')
    elif d <= ROUNDOFF_TOL:
        r['status'] = 'roundoff'
        r['note'] = (f'outside the near-tie range [{lo:.9f}, {hi:.9f}]; |difference| <= {ROUNDOFF_TOL:g}; {diag}'
                     + ('; pre-activations above 1e12 make summation-order roundoff reach the logits'
                        if max(pre) > 1e12 else ''))
    else:
        r['status'] = 'differ'
        r['note'] = f'not explained by floating-point roundoff; near-tie range [{lo:.9f}, {hi:.9f}]; {diag}'
    return r


def test_rows(name, split, data_dir):
    """TabArena test rows of a task split (X DataFrame, y int8), exported from OpenML once into data_dir."""
    from corewsp.tabarena import export, task_key
    data_dir = Path(data_dir)
    k = task_key(name, split)
    t = data_dir / 'test' / k
    if not ((t / 'X.parquet').is_file() and (t / 'y.npy').is_file()):
        export(name, split, data_dir / 'dev', data_dir / 'test')
    return pd.read_parquet(t / 'X.parquet'), np.load(t / 'y.npy')


def _rescore_task(args):
    bundle, name, splits, data_dir = args
    out = []
    for s in splits:
        k = run_key(name, s)
        try:
            X, y = test_rows(name, s, data_dir)
            out.append({'task': name, 'split': s, **rescore_unit(Path(bundle) / 'runs' / k, X, y)})
        except Exception as e:   # noqa: BLE001 -- reported per unit (OpenML downloads can fail)
            msg = f'{type(e).__name__}: {e}'
            if 'ARFF' in msg:   # OpenML's split endpoint answered with an error page, which openml cached
                msg += (' (OpenML split file unreadable: remove the task from the OpenML cache and retry, or point '
                        'COREWSP_OPENML_CACHE at an OpenML cache that already holds the split files)')
            out.append({'task': name, 'split': s, 'key': k, 'ok': False, 'status': 'differ', 'error': msg})
        print(f'rescore {k}: ' + out[-1].get('error', out[-1]['status']), flush=True)
    return out


def default_data_dir():
    import os
    return Path(os.environ.get('COREWSP_DATA') or Path.home() / '.cache' / 'corewsp' / 'tabarena')


def _units(bundle, tasks=None):
    """{dataset: [splits]} of the bundle runs (optionally only `tasks`: dataset names or task keys)."""
    from corewsp.tabarena import BINARY_TASKS
    names = [n for n, _, _ in BINARY_TASKS]
    have = {p.name for p in (Path(bundle) / 'runs').iterdir() if p.is_dir()}
    sel = set(tasks or [])
    units = {}
    for n in names:
        for s in SPLITS:
            k = run_key(n, s)
            if k in have and (not sel or n in sel or k in sel):
                units.setdefault(n, []).append(s)
    return units


def rescore_all(bundle, out='results', data_dir=None, jobs=1, tasks=None, check=None):
    """Rescore every (selected) bundle run -> out/rescore.csv and the rescore section of check.md."""
    own = check is None
    check = check or Check(bundle, '--rescore')
    Path(out).mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    units = _units(bundle, tasks)
    work = [(str(bundle), n, ss, str(data_dir)) for n, ss in units.items()]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            res = [r for part in ex.map(_rescore_task, work) for r in part]
    else:
        res = [r for w in work for r in _rescore_task(w)]
    r = pd.DataFrame(res)
    r.to_csv(Path(out) / 'rescore.csv', index=False, float_format='%.17g')
    st = r.status.value_counts().to_dict() if len(r) else {}
    n_err = int(r['error'].notna().sum()) if 'error' in r else 0
    counts = {k: int(st.get(k, 0)) for k in ('match', 'near-tie', 'roundoff', 'differ')}
    lines = [(f'CoreWSP test AUC recomputed from `rounds/round_RR/network.npz` (the locked round) on the TabArena test '
              f'rows (downloaded from OpenML) vs `final.json`, tolerance {RESCORE_TOL:g}.'), '',
             (f'Coverage: {len(r)} of 120 task-splits attempted: {counts["match"]} match, {counts["near-tie"]} '
              f'near-tie, {counts["roundoff"]} roundoff, {counts["differ"] - n_err} differ, {n_err} could not be '
              'scored.'), '',
             ('Tiers: match = |difference| <= 1e-9. Near-tie = larger, but final.json\'s AUC lies within the range of '
              'AUCs over the orderings of test rows whose logits differ by at most 1e-12 (relative): a different '
              'floating-point summation order (BLAS kernel, thread count) can produce it. Roundoff = outside that '
              f'range, |difference| <= {ROUNDOFF_TOL:g}, with the largest |pre-activation| per layer recorded below '
              '(large pre-activations let summation-order roundoff reach the logits). Anything else differs.'), '']
    if 'abs_diff' in r and r.abs_diff.notna().any():
        lines.append(f'Largest |difference| among scored runs: {r.abs_diff.max():.2e}')
    lines += ['', '| run | round | n test | rescored | final.json | difference | | diagnosis |',
              '|---|--:|--:|--:|--:|--:|:-:|---|']
    for _, u in r.iterrows():
        if isinstance(u.get('error'), str):
            lines.append(f'| `{u.key}` | | | | | | ✗ | {u.error[:160]} |')
        else:
            note = u.get('note') if isinstance(u.get('note'), str) else ''
            lines.append(f'| `{u.key}` | {u["round"]} | {u.n_test} | {u.rescored_auc:.12f} | {u.final_auc:.12f} | '
                         f'{u.abs_diff:.1e} | {STATUS[u.status]} | {note} |')
    check.add('Rescored CoreWSP test AUCs', lines, counts)
    if own:
        check.write(out)
    return r


# ------------------------------------------------------------------------------------------------------- retiming

def time_unit(run_dir, X, kinds=None, passes=5):
    """Median seconds of `passes` warm end-to-end passes (raw table -> P(positive), float64) with corewsp.predict
    (the vectorised corewsp.fast implementation), and the largest |logit difference| to the reference interpreter
    corewsp.network.forward on the same rows."""
    from corewsp import network
    from corewsp.predict import CoreWSPNetwork, coerce
    _, net = selected_network(run_dir)
    model = CoreWSPNetwork(net, {'columns': kinds} if kinds else None)
    model.predict_proba(X)                                       # warm-up
    ts = []
    for _ in range(passes):
        t0 = time.perf_counter()
        p = model.predict_proba(X)
        ts.append(time.perf_counter() - t0)
    assert p.dtype == np.float64
    Xc = coerce(X, kinds) if kinds else X.reset_index(drop=True)
    diff = float(np.abs(model.decision_function(X) - network.forward(net, Xc)).max())
    return float(np.median(ts)), diff


FAST_TOL = 1e-12


def retime_all(bundle, out='results', data_dir=None, tasks=None, check=None):
    """Time every (selected) bundle network on this machine -> out/retime.csv and the retime section of check.md."""
    own = check is None
    check = check or Check(bundle, '--retime')
    Path(out).mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    rows, errors = [], []
    for n, ss in _units(bundle, tasks).items():
        for s in ss:
            k = run_key(n, s)
            try:
                X, _ = test_rows(n, s, data_dir)
                # the exported test rows already carry the training column types, so no CSV coercion is timed (as
                # in the paper: raw DataFrame -> probabilities)
                sec, diff = time_unit(Path(bundle) / 'runs' / k, X)
            except Exception as e:   # noqa: BLE001 -- reported per unit, like the rescore
                errors.append((k, f'{type(e).__name__}: {e}'))
                print(f'retime {k}: {errors[-1][1]}', flush=True)
                continue
            rows.append({'task': n, 'split': s, 'key': k, 'n_test': len(X), 'seconds': sec,
                         'ms_per_1k': sec * 1e6 / len(X), 'max_abs_logit_diff_vs_reference': diff})
            print(f'retime {k}: {rows[-1]["ms_per_1k"]:.3f} ms per 1,000 rows, fast vs reference {diff:.1e}',
                  flush=True)
    r = pd.DataFrame(rows, columns=['task', 'split', 'key', 'n_test', 'seconds', 'ms_per_1k',
                                    'max_abs_logit_diff_vs_reference'])
    r.to_csv(Path(out) / 'retime.csv', index=False, float_format='%.17g')
    # ms per 1,000 rows of the task's mean test size, as the paper's time column
    nt = r.groupby('task').n_test.transform('mean')
    r['ms_task_rows'] = r.seconds * 1e6 / nt
    med = stats.tmed(r.set_index(['task', 'split']).ms_task_rows) if len(r) else float('nan')
    try:
        paper_ms = load(bundle)[1]['paper_tasklevel']['median_ms']['wsp']
    except (KeyError, SystemExit):
        paper_ms = float('nan')
    worst = float(r['max_abs_logit_diff_vs_reference'].max()) if len(r) else float('nan')
    fast_ok = bool(len(r)) and worst <= FAST_TOL
    lines = [('Measured on **your machine** with `corewsp.predict` (the vectorised `corewsp.fast` implementation the '
              'paper timed: raw table -> probabilities, float64, median of 5 warm passes, on the exported test rows, '
              'which already carry the training column types, so CSV type coercion is not timed); informational only, '
              'never merged into the paper\'s time columns (the paper timed CoreWSP on one 8-thread CPU node).'), '',
             f'- task-splits timed: {len(r)}' + (f'; {len(errors)} failed' if errors else ''),
             (f'- CoreWSP, median ms per 1,000 test rows (task level): {med:.3f} on your machine; the paper: '
              f'{paper_ms:.3f}'), '',
             (f'Fast implementation vs the reference interpreter `corewsp.network.forward`, largest |logit '
              f'difference| over the {len(r)} networks on their test rows: {worst:.1e} (tolerance {FAST_TOL:g}) '
              + ('✓' if fast_ok else '✗')), '']
    lines += [f'- `{k}`: could not be timed: {msg[:160]} ✗' for k, msg in errors]
    lines += ['', 'Per task-split values: `retime.csv`.']
    check.add('Inference time on your machine', lines, {'match': int(fast_ok), 'differ': int(not fast_ok) + len(errors)})
    if own:
        check.write(out)
    return r


# ------------------------------------------------------------------------------------------------------- figure 1

def figure_points(df):
    """Per Figure 1 method present in `df`: median AUC and median ms (task level), family, label, Pareto flag."""
    auc, ms = pivots(df)
    pts = {}
    for k, (lab, fam) in FIG.items():
        if k in auc:
            a = auc[k].dropna()
            pts[k] = {'label': lab, 'family': fam, 'auc': stats.tmed(a), 'ms': stats.tmed(ms[k].loc[a.index]),
                      'n_tasks': int(a.index.get_level_values(0).nunique())}
    p = pd.DataFrame(pts, index=['label', 'family', 'auc', 'ms', 'n_tasks']).T
    p[['auc', 'ms']] = p[['auc', 'ms']].astype(float)
    pool = p.drop(index=[k for k in FIG_NOT_IN_PAPER if k in p.index])
    front = stats.pareto_front(pool.auc, pool.ms)
    p['pareto'] = p.index.isin(front)
    return p, front


def paper_front(exp):
    """The paper's tie-aware Pareto front (expected.single.<key>.pareto), fastest first; None if not recorded."""
    single = exp.get('expected', {}).get('single', {})
    if not any('pareto' in e for e in single.values()):
        return None
    return sorted((k for k, e in single.items() if e.get('pareto')), key=lambda k: single[k]['median_ms'])


THEMES = {'light': {'bg': '#ffffff', 'ink': '#1f2328', 'ink2': '#59636e', 'grid': '#e6e8eb', 'front': '#1f2328'},
          'dark': {'bg': '#0d1117', 'ink': '#e6edf3', 'ink2': '#9198a1', 'grid': '#262c36', 'front': '#e6edf3'}}

# label placement (offset points; ha) for a readable figure; anything not listed goes right of its point
OFFSETS = {'pfn': (0, 11, 'center'), 'pfn_kv': (4, -11, 'left'), 'pfnf': (-6, 11, 'right'),
           'pfnf_kv': (-8, -3, 'right'), 'hf_generated': (-8, 0, 'right'), 'hf_finetuned': (-8, 0, 'right'),
           'cat_t': (0, 10, 'center'), 'cat': (-8, 3, 'right'), 'realmlp_t': (8, 0, 'left'),
           'realmlp': (8, 0, 'left'), 'mlp_dist': (8, 2, 'left'), 'ebm': (8, -6, 'left'), 'ebm_t': (8, 5, 'left'),
           'rf': (8, 0, 'left'), 'rf_t': (8, -2, 'left'), 'lr': (8, 0, 'left'), 'lr_t': (8, 0, 'left'),
           'dt': (8, 0, 'left'), 'wsp': (-9, -1, 'right'), 'zs': (-9, -3, 'right'),
           'arch_grad': (8, 0, 'left'), 'arch_dist': (-9, 9, 'right')}


def plot_figure1(p, out_base, theme='light'):
    """Median test AUC vs median ms per 1,000 rows (log x), Pareto front, family colours -> out_base.{png,pdf,svg}."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    th = THEMES[theme]
    with plt.rc_context({'font.size': 8, 'axes.edgecolor': th['ink2'], 'axes.labelcolor': th['ink'],
                         'xtick.color': th['ink2'], 'ytick.color': th['ink2'], 'text.color': th['ink'],
                         'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'figure.facecolor': th['bg'], 'axes.facecolor': th['bg'], 'savefig.facecolor': th['bg']}):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        fr = p[p.pareto].sort_values('ms')
        xs, ys = [], []
        for x, y in zip(fr.ms, fr.auc):          # staircase: a method dominates everything slower and less accurate
            if xs:
                xs.append(x)
                ys.append(ys[-1])
            xs.append(x)
            ys.append(y)
        ax.plot(xs, ys, color=th['front'], lw=1.0, ls='--', alpha=0.55, zorder=1)
        for k, r in p.iterrows():
            c, mk = FAMILY_COLORS[r.family], FAMILY_MARKERS[r.family]
            hollow = k in FIG_NOT_IN_PAPER
            ax.scatter(r.ms, r.auc, s=58 if r.family == 'System' else 34, marker=mk,
                       facecolors='none' if hollow else c, edgecolors=c if hollow else th['bg'],
                       linewidths=1.2 if hollow else 0.8, zorder=3)
            dx, dy, ha = OFFSETS.get(k, (8, 0, 'left'))
            ax.annotate(r.label, (r.ms, r.auc), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                        fontsize=8.5 if k in ('wsp', 'zs') else 7.5,
                        fontweight='bold' if k in ('wsp', 'zs') else 'normal', color=th['ink'], zorder=4)
        ax.set_xscale('log')
        ax.set_xlabel('Inference time, ms per 1,000 test rows (median over tasks, log scale)')
        ax.set_ylabel('Test AUC (median over tasks)')
        ax.grid(color=th['grid'], lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlim(p.ms.min() / 8, p.ms.max() * 2.5)
        ax.set_ylim(p.auc.min() - 0.004, p.auc.max() + 0.004)
        handles = [Line2D([], [], ls='', marker=FAMILY_MARKERS[f], color=FAMILY_COLORS[f], ms=6, label=f)
                   for f in FAMILY_COLORS if f in set(p.family)]
        handles.append(Line2D([], [], color=th['front'], ls='--', lw=1.0, alpha=0.55, label='Pareto front'))
        if set(p.index) & FIG_NOT_IN_PAPER:
            handles.append(Line2D([], [], ls='', marker='D', mfc='none', mec=FAMILY_COLORS['System'], ms=6,
                                  label='‡ not in the paper'))
        leg = ax.legend(handles=handles, loc='lower left', frameon=False, fontsize=7.5)
        for t in leg.get_texts():
            t.set_color(th['ink'])
        out_base = Path(out_base)
        out_base.parent.mkdir(parents=True, exist_ok=True)
        paths = []
        for ext in ('png', 'pdf', 'svg'):
            f = out_base.with_suffix('.' + ext)
            fig.savefig(f, dpi=200, bbox_inches='tight', metadata={'Date': None} if ext == 'svg' else None)
            paths.append(f)
        plt.close(fig)
    return paths


def draw_figures(p, out, themes=('light', 'dark')):
    paths = []
    for th in themes:
        paths += plot_figure1(p, Path(out) / ('figure1' if th == 'light' else f'figure1_{th}'), th)
    return paths


def figure1(bundle, out='results', themes=('light', 'dark'), check=None, draw=True):
    """Figure 1 -> out/figure1.{png,pdf,svg} (light) and out/figure1_dark.*, out/figure1_points.csv and the Figure 1
    section of check.md. Every method of the figure and of `expected.single` must be on both sides (else ✗; a method
    in `as_reported` is shown "as reported"); the front is compared with the paper's (`pareto` flags)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    own = check is None
    check = check or Check(bundle, 'figure1')
    df, exp = load(bundle)
    p, front = figure_points(df)
    p.to_csv(out / 'figure1_points.csv', float_format='%.17g')
    paths, drawn = [], 'not drawn (draw=False)'
    if draw:
        try:
            import matplotlib  # noqa: F401
            paths = draw_figures(p, out, themes)
            drawn = ', '.join(f'`{f.name}`' for f in paths)
        except ImportError:
            drawn = ('not drawn in this invocation: matplotlib is not installed (extra `paper`); draw them with '
                     '`corewsp reproduce figure1 --draw-only` in an environment that has it')
    single = exp.get('expected', {}).get('single', {})
    as_rep = exp.get('as_reported', {}) or {}
    counts = dict.fromkeys(STATUS, 0)
    lines = [('Each point (median test AUC, median ms per 1,000 rows) vs the paper\'s analysis outputs '
              '(`expected_numbers.json` → `expected.single`).'), '',
             '| method | AUC | paper | ms | paper | |', '|---|--:|--:|--:|--:|:-:|']
    for k in list(FIG) + [k for k in single if k not in FIG]:
        lab = FIG.get(k, (k, ''))[0]
        e = single.get(k)
        if k not in p.index:
            if k in as_rep:
                counts['as-reported'] += 1
                lines.append(f'| {lab} | – | {as_rep[k].get("median_auc")} | – | {as_rep[k].get("median_ms")} | '
                             'as reported |')
            else:
                counts['differ'] += 1
                lines.append(f'| {lab} | missing from paper_results.csv | {e["median_auc"] if e else "–"} | | | ✗ |')
            continue
        r = p.loc[k]
        if not e:
            counts['differ'] += 1
            lines.append(f'| {lab} | {r.auc:.6f} | missing from expected_numbers.json | {r.ms:.4f} | | ✗ |')
            continue
        ok = abs(r.auc - e['median_auc']) <= AUC_TOL and abs(r.ms - e['median_ms']) <= REL_TOL * abs(e['median_ms'])
        counts['match' if ok else 'differ'] += 1
        lines.append(f'| {lab} | {r.auc:.6f} | {e["median_auc"]:.6f} | {r.ms:.4f} | {e["median_ms"]:.4f} | '
                     f'{"✓" if ok else "✗"} |')
    pf = paper_front(exp)
    excl = ', '.join(sorted(FIG_NOT_IN_PAPER))
    if pf is None:
        counts['differ'] += 1
        lines += ['', 'Pareto front: the paper\'s front is not recorded in expected_numbers.json (`pareto`) ✗']
    else:
        ok = front == pf
        counts['match' if ok else 'differ'] += 1
        lines += ['', f'Pareto front (tie-aware, fastest first, {excl} excluded): '
                  + ', '.join(f'`{k}`' for k in front) + ' — paper: ' + ', '.join(f'`{k}`' for k in pf)
                  + (' ✓' if ok else ' ✗')]
    lines += ['', f'Figure files: {drawn}']
    check.add('Figure 1 vs the paper', lines, counts)
    if own:
        check.write(out)
    return paths


def draw_only(bundle, out='results'):
    """Draw the figure files only (an environment with matplotlib); check.md is not rewritten, but a note on this
    separate invocation is appended to it."""
    import os
    import platform
    df, _ = load(bundle)
    p, _ = figure_points(df)
    paths = draw_figures(p, out)
    f = Path(out) / 'check.md'
    if f.is_file():
        f.write_text(f.read_text().rstrip('\n') + '\n\n## Figure files (separate invocation)\n\n'
                     f'Drawn by `corewsp reproduce figure1 --draw-only` at {time.strftime("%Y-%m-%d %H:%M:%S")} '
                     f'(Python {platform.python_version()}, numpy {np.__version__}, COREWSP_PINNED '
                     f'{"set" if os.environ.get("COREWSP_PINNED") else "unset"}) from the same bundle '
                     f'`{_private_free(str(bundle))}`: ' + ', '.join(f'`{q.name}`' for q in paths) + '. The points and every check '
                     'above come from the invocation in the header.\n')
    return paths


# --------------------------------------------------------------------------------------------------- orchestration

def reproduce(what, bundle, out='results', rescore=False, retime=False, data_dir=None, jobs=1, tasks=None,
              draw_only_figures=False):
    """One invocation: the requested parts, then out/check.md and out/check.json from exactly these parts.
    Returns the exit status: 1 if any ✗, else 0 (≈ and "as reported" do not fail)."""
    out = Path(out)
    if draw_only_figures:
        for f in draw_only(bundle, out):
            print('wrote', f)
        return 0
    flags = ' '.join(f for f, on in (('--rescore', rescore), ('--retime', retime)) if on)
    check = Check(bundle, f'{what} {flags}'.strip() + (f' --tasks {",".join(tasks)}' if tasks else ''))
    if what in ('table1', 'all'):
        table1(bundle, rescore=rescore, out=out, data_dir=data_dir, jobs=jobs, tasks=tasks, check=check)
        print((out / 'table1.md').read_text())
    elif rescore:
        rescore_all(bundle, out, data_dir=data_dir, jobs=jobs, tasks=tasks, check=check)
    if what in ('figure1', 'all'):
        for f in figure1(bundle, out, check=check):
            print('wrote', f)
    if retime:
        retime_all(bundle, out, data_dir=data_dir, tasks=tasks, check=check)
    check.write(out)
    print(f'{out / "check.md"}: {check.summary()}')
    return 1 if check.counts['differ'] else 0


def paper_config(path=None):
    """model / effort / max_rounds of configs/paper.yaml (top-level scalars of the YAML subset it uses)."""
    cands = [Path(path)] if path else [Path.cwd() / 'configs' / 'paper.yaml',
                                       Path(__file__).resolve().parents[2] / 'configs' / 'paper.yaml']
    f = next((c for c in cands if c.is_file()), None)
    if f is None:
        raise SystemExit('configs/paper.yaml not found: run from a CoreWSP repository checkout or pass --config')
    cfg = {}
    for line in f.read_text().splitlines():
        if line and not line[0].isspace() and not line.startswith('#') and ':' in line:
            k, _, v = line.partition(':')
            v = v.split(' #')[0].strip().strip('\'"')
            if v:
                cfg[k.strip()] = v
    missing = [k for k in ('model', 'effort', 'max_rounds') if k not in cfg]
    if missing:
        raise SystemExit(f'{f}: missing {missing}')
    return {'model': cfg['model'], 'effort': cfg['effort'], 'budget': int(cfg['max_rounds'])}


def rerun(task, split, runs_dir='runs', data_dir=None, name=None, config=None, **run_kw):
    """Re-run the agent on one paper task split with the paper's configuration (configs/paper.yaml: model, effort,
    max_rounds). Writes a new run directory; bundle runs are never touched. The test rows are exported separately and
    scored once after the lock. Returns the run directory."""
    from corewsp.run import run
    from corewsp.tabarena import export, task_key
    kw = paper_config(config) | run_kw
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    key = task_key(task, int(split))
    dev = data_dir / 'dev' / key
    if not (dev / 'meta.json').is_file():
        export(task, int(split), data_dir / 'dev', data_dir / 'test')
    meta = json.loads((dev / 'meta.json').read_text())
    tdir = data_dir / 'test' / key
    test_csv = tdir / 'test.csv'
    if not test_csv.is_file():
        X = pd.read_parquet(tdir / 'X.parquet')
        y = np.load(tdir / 'y.npy')
        X[meta['target']] = np.where(y == 1, meta['positive_class'], meta['negative_class'])
        X.to_csv(test_csv, index=False)
    runs_dir = Path(runs_dir)
    if name is None:
        name = f'{key}-rerun-{time.strftime("%Y%m%d-%H%M%S")}'
    return run(dev, name=name, runs_dir=runs_dir, test=test_csv, **kw)
