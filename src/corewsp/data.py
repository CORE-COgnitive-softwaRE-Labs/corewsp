"""Task data: turn a CSV (or any frame) into the task directory the harness reads.

Layout of a task directory: `X.parquet` (features, categoricals as plain strings or None, numerics as float),
`y.npy` (int8, 1 = positive class), `folds.npy` (5 stratified development folds), `meta.json`.
Port of the paper's `harness/export_data.py`, same conversions and the same fold seed rule.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_FOLDS = 5
MIN_PER_CLASS = N_FOLDS


def dev_folds(y, key):
    """Stratified development folds, seeded by sha256(key): the paper's fold assignment."""
    y = np.asarray(y)
    for c in (0, 1):
        if int((y == c).sum()) < MIN_PER_CLASS:
            raise ValueError(f'need ≥{MIN_PER_CLASS} rows of each class for {N_FOLDS} folds '
                             f'(found {int((y == 0).sum())} negatives and {int((y == 1).sum())} positives)')
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), np.int8)
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % N_FOLDS
    return folds


def prepare_frame(df):
    """Categoricals (category, object, bool, strings, anything non-numeric) become plain strings or missing (None/NaN), so no pandas
    category metadata leaks to agents; numerics become float (unparseable values NaN). Returns (X, kinds)."""
    dup = sorted({c for c in df.columns[df.columns.duplicated()]}, key=str)
    if dup:
        raise ValueError(f'duplicate column names {dup}: rename them so every column is unique')
    kinds = {}
    Xa = df.reset_index(drop=True).copy()
    for c in Xa.columns:
        dt = Xa[c].dtype
        if pd.api.types.is_numeric_dtype(dt) and not pd.api.types.is_bool_dtype(dt):
            Xa[c] = pd.to_numeric(Xa[c], errors='coerce').astype(float)
            kinds[c] = 'numeric'
        else:
            Xa[c] = Xa[c].astype(object).where(Xa[c].notna(), None).map(lambda v: None if v is None else str(v))
            kinds[c] = 'categorical'
    return Xa, kinds


def binarize(y, positive=None):
    """-> (y01 int8, labels, positive). Labels are the two distinct values as strings in sorted order; the positive
    class is the second one (AutoGluon's convention, which the paper's AUC uses) unless `positive` is given."""
    y = pd.Series(y)
    if y.isna().any():
        raise ValueError('target has missing values: drop those rows first')
    if y.dtype.kind == 'f' and np.all(y.to_numpy() == np.round(y.to_numpy())):
        y = y.astype(np.int64)          # 0.0 / 1.0 read from a CSV with gaps is the labels 0 / 1
    s = y.astype(str)
    labels = sorted(s.unique().tolist())
    if len(labels) != 2:
        shown = labels if len(labels) <= 10 else labels[:10] + ['...']
        raise ValueError(f'target needs exactly 2 distinct non-null values, found {len(labels)}: {shown}')
    if positive is None:
        positive = labels[1]
    else:
        positive = str(positive)
        if positive not in labels:
            raise ValueError(f'positive class {positive!r} is not one of the target labels {labels}')
    return (s == positive).to_numpy(np.int8), labels, positive


def make_meta(name, target, labels, positive, X, y01, kinds, **head):
    """meta.json content as in the paper export; `head` keys (e.g. openml_task_id) go right after `name`."""
    neg = labels[0] if positive == labels[1] else labels[1]
    return {'name': name, **head, 'target': target, 'positive_class': positive, 'negative_class': neg,
            'n_rows': len(y01), 'positive_rate': float(np.mean(y01)), 'n_folds': N_FOLDS, 'columns': kinds,
            'missing_share': {c: float(X[c].isna().mean()) for c in X.columns if X[c].isna().any()}}


def write_task(task_dir, X, y01, key, meta):
    """Write X.parquet, y.npy, folds.npy (seeded by `key`) and meta.json. Nothing is written if the folds fail."""
    y01 = np.asarray(y01, np.int8)
    folds = dev_folds(y01, key)
    d = Path(task_dir)
    d.mkdir(parents=True, exist_ok=True)
    X.to_parquet(d / 'X.parquet', index=False)
    np.save(d / 'y.npy', y01)
    np.save(d / 'folds.npy', folds)
    (d / 'meta.json').write_text(json.dumps(meta, indent=1))


def from_csv(csv_path, target, positive, out_dir, name, categorical=None):
    """CSV -> task directory `out_dir/name` (fold key `corewsp:<name>`). Rows with a missing target are dropped and
    counted; refuses a target without exactly two labels and fewer than 5 rows of either class. `categorical`: columns
    read as text whatever they look like (a CSV carries no types, so coded categories such as 0/1 or 408/415 would
    otherwise become numeric)."""
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError(f'task name {name!r} must be a plain directory name')
    with open(csv_path, newline='', encoding='utf-8-sig') as f:     # pandas would silently rename duplicates to x.1
        header = next(csv.reader(f), [])
    seen, dup = set(), []
    for c in header:
        if c in seen and c not in dup:
            dup.append(c)
        seen.add(c)
    if dup:
        raise ValueError(f'duplicate column names {dup} in the CSV header: rename them so every column is unique')
    categorical = list(categorical or [])
    unknown = [c for c in categorical if c not in header]
    if unknown:
        raise ValueError(f'categorical columns {unknown} not in the CSV columns {header}')
    df = pd.read_csv(csv_path, dtype={c: str for c in categorical} or None)
    if target not in df.columns:
        raise ValueError(f'target column {target!r} not in the CSV columns {list(df.columns)}')
    keep = df[target].notna().to_numpy()
    print(f'dropped {int((~keep).sum())} rows with a missing target ({int(keep.sum())} kept)', flush=True)
    df = df[keep].reset_index(drop=True)
    y01, labels, pos = binarize(df[target], positive)
    if df.shape[1] < 2:
        raise ValueError('the CSV has no feature columns besides the target')
    X, kinds = prepare_frame(df.drop(columns=[target]))
    meta = make_meta(name, target, labels, pos, X, y01, kinds)
    out = Path(out_dir) / name
    write_task(out, X, y01, f'corewsp:{name}', meta)
    print(f'{name}: {len(y01)} rows, {len(kinds)} columns '
          f'({sum(v == "categorical" for v in kinds.values())} categorical), positive {pos!r} '
          f'rate {y01.mean():.3f}', flush=True)
    return out
