"""Inference with a locked network (numpy and pandas only).

    from corewsp.predict import load
    model = load('runs/<name>/locked')
    model.predict_proba(X)      # (n, 2): P(negative class), P(positive class)
    model.predict(X)            # class labels

`locked/` holds `network.npz` (the network, `corewsp.network.to_npz`) and `network.json` (the same network in
readable form plus the task's target, class labels and column kinds). Columns are brought to the kinds the network
was built on (categoricals as strings, numerics as floats), so a CSV can be passed through `read_csv`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from corewsp import network
from corewsp.fast import compile_net


def sigmoid(z):
    """1 / (1 + exp(-z)) without overflow for large |z|."""
    z = np.asarray(z, float)
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def coerce(df, kinds):
    """Columns of `df` named in `kinds` converted as the training rows were: categoricals to plain strings or None,
    numerics to float (unparseable values NaN). Other columns are left as they are."""
    out = df.reset_index(drop=True).copy()
    for c, kind in kinds.items():
        if c not in out.columns:
            continue
        if kind == 'numeric':
            out[c] = pd.to_numeric(out[c], errors='coerce').astype(float)
        else:
            out[c] = out[c].astype(object).where(out[c].notna(), None).map(lambda v: None if v is None else str(v))
    return out


def csv_header(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return next(csv.reader(f), [])


def read_csv(path, kinds):
    """A CSV read with the training column kinds (categorical columns read as text, so '1' stays '1')."""
    cats = {c: str for c, k in kinds.items() if k != 'numeric'}
    header = csv_header(path)
    df = pd.read_csv(path, dtype={c: t for c, t in cats.items() if c in header} or None)
    return coerce(df, kinds)


class CoreWSPNetwork:
    """A locked CoreWSP network with an sklearn-style interface."""

    def __init__(self, net, info=None):
        self.net = net
        self.fast = compile_net(net)          # vectorised; same logits as the reference corewsp.network.forward
        self.info = info or {}
        self.columns = self.info.get('columns') or {}
        neg, pos = self.info.get('negative_class', 0), self.info.get('positive_class', 1)
        self.classes_ = np.array([neg, pos], dtype=object)

    def decision_function(self, X):
        """The network's logits."""
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise ValueError(f'columns missing from the input: {missing}')
        return self.fast.forward(coerce(X, self.columns) if self.columns else X.reset_index(drop=True))

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X, threshold=0.5):
        return self.classes_[(self.predict_proba(X)[:, 1] >= threshold).astype(int)]


def load(locked_dir):
    d = Path(locked_dir)
    info = json.loads((d / 'network.json').read_text()) if (d / 'network.json').exists() else {}
    info = {k: v for k, v in info.items() if k not in ('pre', 'layers')}
    return CoreWSPNetwork(network.from_npz(d / 'network.npz'), info)
