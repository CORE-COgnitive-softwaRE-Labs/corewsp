"""Frozen network format of CoreWSP (paper version): preprocessing, forward pass and checks. Agents may import this module (read-only).

A program's `build(X, y)` returns a plain dict
    {"pre": [step, ...], "layers": [{"W": array (out, in), "b": array (out,)}, ...]}
`pre` maps the raw table to the network input, column block by column block, in order:
    {"kind": "num", "col": c, "fill": v, "clip": [lo, hi] (opt), "log1p": bool (opt), "shift": s (opt), "scale": a (opt)}
        -> 1 column: x (NaN -> fill), clipped, then sign(x)*log1p(|x|) if log1p, then (x - shift) * scale
    {"kind": "missing", "col": c}                      -> 1 column: 1.0 where the value is missing, else 0.0
    {"kind": "quantile", "col": c, "knots": [k0 <= k1 <= ...], "fill": v}
        -> 1 column: piecewise-linear map of x onto [0, 1] through the knots (np.interp); NaN -> fill
    {"kind": "bins", "col": c, "edges": [e0 < e1 < ...], "nan_bin": bool (opt)}
        -> len(edges)+1 (+1 with nan_bin) one-hot columns; bin i holds e_{i-1} <= x < e_i; NaN -> the nan bin or zeros
    {"kind": "cat", "col": c, "table": {level: [v1..vd]}, "default": [v1..vd], "missing": [v1..vd] (opt)}
        -> d columns: the level's vector; unseen levels -> default; missing -> missing (or default)
       (categorical columns only; values are strings)
Every hidden layer is h = relu(h @ W.T + b); the last layer has one output, the logit (no activation).
P(positive) = sigmoid(logit). Nothing else is computed at inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KINDS = ('num', 'missing', 'quantile', 'bins', 'cat')
MAX_PARAMS = 100_000_000      # technical limit (memory), not a size cap


class NetError(ValueError):
    pass


def _numeric(X, c):
    if c not in X.columns:
        raise NetError(f'unknown column {c!r}')
    v = X[c]
    if not (pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v)):
        raise NetError(f'column {c!r} is categorical; use "cat"')
    return v.to_numpy(float)


def _missing(X, c):
    if c not in X.columns:
        raise NetError(f'unknown column {c!r}')
    return X[c].isna().to_numpy()


def _vec(v, d=None):
    a = np.asarray(v, float).reshape(-1)
    if d is not None and len(a) != d:
        raise NetError(f'vector of length {len(a)} where {d} expected')
    if not np.all(np.isfinite(a)):
        raise NetError('non-finite value in a preprocessing vector')
    return a


def step_width(s):
    k = s.get('kind')
    if k in ('num', 'missing', 'quantile'):
        return 1
    if k == 'bins':
        return len(s['edges']) + 1 + int(bool(s.get('nan_bin', False)))
    if k == 'cat':
        return len(_vec(s['default']))
    raise NetError(f'unknown pre kind {k!r} (allowed: {KINDS})')


def apply_step(s, X):
    k, c = s.get('kind'), s.get('col')
    n = len(X)
    if k == 'num':
        x = _numeric(X, c)
        x = np.where(np.isnan(x), float(s['fill']), x)
        if s.get('clip') is not None:
            lo, hi = s['clip']
            x = np.clip(x, -np.inf if lo is None else lo, np.inf if hi is None else hi)
        if s.get('log1p'):
            x = np.sign(x) * np.log1p(np.abs(x))
        x = (x - float(s.get('shift', 0.0))) * float(s.get('scale', 1.0))
        return x[:, None]
    if k == 'missing':
        return _missing(X, c).astype(float)[:, None]
    if k == 'quantile':
        knots = _vec(s['knots'])
        if len(knots) < 2 or np.any(np.diff(knots) < 0):
            raise NetError('quantile knots must be >= 2 non-decreasing values')
        x = _numeric(X, c)
        q = np.interp(np.nan_to_num(x, nan=0.0), knots, np.linspace(0, 1, len(knots)))
        return np.where(np.isnan(x), float(s['fill']), q)[:, None]
    if k == 'bins':
        e = _vec(s['edges'])
        if np.any(np.diff(e) <= 0):
            raise NetError('bin edges must be strictly increasing')
        x = _numeric(X, c)
        nb = len(e) + 1
        out = np.zeros((n, nb + int(bool(s.get('nan_bin', False)))))
        ok = ~np.isnan(x)
        idx = np.searchsorted(e, x[ok], side='right')
        out[np.flatnonzero(ok), idx] = 1.0
        if s.get('nan_bin'):
            out[~ok, nb] = 1.0
        return out
    if k == 'cat':
        if c not in X.columns:
            raise NetError(f'unknown column {c!r}')
        default = _vec(s['default'])
        d = len(default)
        miss = _vec(s['missing'], d) if s.get('missing') is not None else default
        keys = [str(key) for key in s['table']]
        mat = np.stack([_vec(v, d) for v in s['table'].values()] + [default, miss]) if keys else np.stack([default, miss])
        ser = X[c]
        isna = ser.isna().to_numpy()
        idx = ser.astype(object).map(lambda v: str(v)).map({k: i for i, k in enumerate(keys)})
        idx = np.array(idx.fillna(len(keys)).to_numpy(), dtype=np.int64)  # a writable copy (pandas copy-on-write)
        idx[isna] = len(keys) + 1
        return mat[idx]
    raise NetError(f'unknown pre kind {k!r} (allowed: {KINDS})')


def preprocess(net, X):
    blocks = [apply_step(s, X) for s in net['pre']]
    return np.concatenate(blocks, 1) if blocks else np.zeros((len(X), 0))


def layers(net):
    out = []
    for L in net['layers']:
        W = np.asarray(L['W'], float)
        b = np.asarray(L['b'], float).reshape(-1)
        out.append((W, b))
    return out


def forward(net, X, return_hidden=False):
    """Logits for the rows of DataFrame X (and optionally every hidden activation)."""
    h = preprocess(net, X)
    hidden = []
    Ls = layers(net)
    for i, (W, b) in enumerate(Ls):
        h = h @ W.T + b
        if i < len(Ls) - 1:
            h = np.maximum(h, 0.0)
            hidden.append(h)
    logit = h[:, 0]
    return (logit, hidden) if return_hidden else logit


def check(net, columns):
    """Validate structure; returns size information. Raises NetError."""
    if not isinstance(net, dict) or set(net) - {'pre', 'layers'} or 'layers' not in net or 'pre' not in net:
        raise NetError('build must return {"pre": [...], "layers": [...]} and nothing else')
    width = 0
    pre_values = 0
    for s in net['pre']:
        if not isinstance(s, dict) or s.get('kind') not in KINDS:
            raise NetError(f'bad pre step {str(s)[:200]}')
        if s.get('col') not in columns:
            raise NetError(f'unknown column {s.get("col")!r}')
        w = step_width(s)
        width += w
        if s['kind'] == 'cat':
            pre_values += w * (len(s['table']) + 1 + (s.get('missing') is not None))
        elif s['kind'] in ('quantile', 'bins'):
            pre_values += len(s.get('knots', s.get('edges', [])))
        else:
            pre_values += 4
    Ls = layers(net)
    if not Ls:
        raise NetError('at least one layer (the output layer) is required')
    params = nonzero = 0
    widths = []
    for i, (W, b) in enumerate(Ls):
        if W.ndim != 2 or W.shape[1] != width or b.shape != (W.shape[0],):
            raise NetError(f'layer {i}: W {W.shape} / b {b.shape} do not fit input width {width}')
        if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
            raise NetError(f'layer {i}: non-finite weights')
        params += W.size + b.size
        nonzero += int(np.count_nonzero(W) + np.count_nonzero(b))
        width = W.shape[0]
        widths.append(width)
    if width != 1:
        raise NetError('the last layer must have exactly one output (the logit)')
    if params > MAX_PARAMS:
        raise NetError(f'{params} parameters exceed the technical limit {MAX_PARAMS}')
    return {'input_width': sum(step_width(s) for s in net['pre']), 'hidden_widths': widths[:-1],
            'depth': len(Ls), 'params': int(params), 'nonzero': nonzero, 'pre_values': int(pre_values)}


def to_npz(net, path):
    import json
    arrays = {}
    for i, (W, b) in enumerate(layers(net)):
        arrays[f'W{i}'], arrays[f'b{i}'] = W, b
    arrays['pre_json'] = np.array(json.dumps(net['pre'], default=float))
    np.savez_compressed(path, **arrays)


def from_npz(path):
    import json
    z = np.load(path)
    n = sum(1 for k in z.files if k.startswith('W'))
    return {'pre': json.loads(str(z['pre_json'])), 'layers': [{'W': z[f'W{i}'], 'b': z[f'b{i}']} for i in range(n)]}
