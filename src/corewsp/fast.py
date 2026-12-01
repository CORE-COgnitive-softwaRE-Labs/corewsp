"""Fast, vectorised evaluation of a CoreWSP network: the implementation the paper's inference times were measured with.

    from corewsp.fast import compile_net
    f = compile_net(net)            # once, like loading a model
    logits = f.forward(X)           # raw DataFrame -> logits, the values of corewsp.network.forward(net, X)

Ported from the paper's analysis code (`analysis/wsp_fast.py`). Semantics are those of the frozen reference
interpreter `corewsp.network` (same operations in the same floating-point order per element); only the execution
differs:
  - step parameters (knots, edges, category matrices, fills) are converted and validated once, at compile time;
  - all numeric columns are read in one call, and all 'num' steps run as a few element-wise operations on one block;
  - categorical steps factorise the column once and map its distinct values, instead of a Python call per row;
  - the input matrix is preallocated and filled block by block.
`corewsp.network.forward` stays the reference; tests check that both give the same logits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from corewsp.network import KINDS, NetError, _vec


class CompiledNet:
    def __init__(self, net):
        self.width, self.plan = 0, []
        num = {'col': [], 'j': [], 'fill': [], 'lo': [], 'hi': [], 'log': [], 'shift': [], 'scale': []}
        self.num_cols, self.miss_cols, self.cat_cols = [], set(), set()
        for s in net['pre']:
            k, c = s.get('kind'), s.get('col')
            j = self.width
            if k == 'num':
                lo, hi = (s['clip'] if s.get('clip') is not None else (None, None))
                for key, v in (('col', c), ('j', j), ('fill', float(s['fill'])),
                               ('lo', -np.inf if lo is None else lo), ('hi', np.inf if hi is None else hi),
                               ('log', bool(s.get('log1p'))), ('shift', float(s.get('shift', 0.0))),
                               ('scale', float(s.get('scale', 1.0)))):
                    num[key].append(v)
                w = 1
            elif k == 'missing':
                self.plan.append(('missing', c, j))
                self.miss_cols.add(c)
                w = 1
            elif k == 'quantile':
                knots = _vec(s['knots'])
                if len(knots) < 2 or np.any(np.diff(knots) < 0):
                    raise NetError('quantile knots must be >= 2 non-decreasing values')
                self.plan.append(('quantile', c, j, knots, np.linspace(0, 1, len(knots)), float(s['fill'])))
                w = 1
            elif k == 'bins':
                e = _vec(s['edges'])
                if np.any(np.diff(e) <= 0):
                    raise NetError('bin edges must be strictly increasing')
                nb, nan_bin = len(e) + 1, bool(s.get('nan_bin', False))
                self.plan.append(('bins', c, j, e, nb, nan_bin))
                w = nb + int(nan_bin)
            elif k == 'cat':
                default = _vec(s['default'])
                d = len(default)
                miss = _vec(s['missing'], d) if s.get('missing') is not None else default
                keys = [str(key) for key in s['table']]
                mat = (np.stack([_vec(v, d) for v in s['table'].values()] + [default, miss])
                       if keys else np.stack([default, miss]))
                self.plan.append(('cat', c, j, pd.Index(keys), mat, len(keys)))
                self.cat_cols.add(c)
                w = d
            else:
                raise NetError(f'unknown pre kind {k!r} (allowed: {KINDS})')
            if k in ('num', 'quantile', 'bins') and c not in self.num_cols:
                self.num_cols.append(c)
            self.width += w
        pos = {c: i for i, c in enumerate(self.num_cols)}
        # all 'num' steps at once: the same element-wise operations as corewsp.network, on a (rows x steps) block
        self.num = None
        if num['col']:
            self.num = {'idx': np.array([pos[c] for c in num['col']]), 'j': np.array(num['j']),
                        'fill': np.array(num['fill']), 'lo': np.array(num['lo'], float),
                        'hi': np.array(num['hi'], float), 'log': np.array(num['log']),
                        'shift': np.array(num['shift']), 'scale': np.array(num['scale'])}
            self.num['any_log'] = bool(self.num['log'].any())
        self.pos = pos
        self.layers = [(np.asarray(L['W'], float), np.asarray(L['b'], float).reshape(-1)) for L in net['layers']]

    def _columns(self, X):
        missing = [c for c in self.num_cols + sorted(self.miss_cols | self.cat_cols) if c not in X.columns]
        if missing:
            raise NetError(f'unknown column {missing[0]!r}')
        for c in self.num_cols:
            v = X[c]
            if not (pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v)):
                raise NetError(f'column {c!r} is categorical; use "cat"')

    def preprocess(self, X):
        self._columns(X)
        n = len(X)
        H = np.empty((n, self.width))
        if not self.num_cols:
            M = None
        elif len(self.num_cols) <= 64:              # few columns: per-column reads avoid a DataFrame subset copy
            M = np.column_stack([X[c].to_numpy(float) for c in self.num_cols])
        else:                                       # many columns: one block read
            M = X[self.num_cols].to_numpy(float)
        if self.num is not None:
            p = self.num
            x = M[:, p['idx']]
            x = np.where(np.isnan(x), p['fill'], x)
            x = np.clip(x, p['lo'], p['hi'])
            if p['any_log']:
                lg = p['log']
                x[:, lg] = np.sign(x[:, lg]) * np.log1p(np.abs(x[:, lg]))
            H[:, p['j']] = (x - p['shift']) * p['scale']
        isna = {c: X[c].isna().to_numpy() for c in self.miss_cols}
        fac = {}
        for c in self.cat_cols:
            codes, uniques = pd.factorize(X[c].astype(object), use_na_sentinel=True)
            fac[c] = (codes, pd.Index(np.asarray(uniques, dtype=object).astype(str)))
        for p in self.plan:
            k, c, j = p[0], p[1], p[2]
            if k == 'missing':
                H[:, j] = isna[c]
            elif k == 'quantile':
                _, _, _, knots, grid, fill = p
                x = M[:, self.pos[c]]
                q = np.interp(np.nan_to_num(x, nan=0.0), knots, grid)
                H[:, j] = np.where(np.isnan(x), fill, q)
            elif k == 'bins':
                _, _, _, e, nb, nan_bin = p
                x = M[:, self.pos[c]]
                block = np.zeros((n, nb + int(nan_bin)))
                ok = ~np.isnan(x)
                block[np.flatnonzero(ok), np.searchsorted(e, x[ok], side='right')] = 1.0
                if nan_bin:
                    block[~ok, nb] = 1.0
                H[:, j:j + block.shape[1]] = block
            else:
                _, _, _, keys, mat, nk = p
                codes, uniques = fac[c]
                u = keys.get_indexer(uniques)                  # distinct value -> table row (-1: unseen)
                u = np.where(u < 0, nk, u)
                idx = np.where(codes < 0, nk + 1, u[np.maximum(codes, 0)])    # missing -> the missing row
                H[:, j:j + mat.shape[1]] = mat[idx]
        return H

    def layers_forward(self, h):
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h[:, 0]

    def forward(self, X):
        return self.layers_forward(self.preprocess(X))


def compile_net(net):
    return CompiledNet(net)
