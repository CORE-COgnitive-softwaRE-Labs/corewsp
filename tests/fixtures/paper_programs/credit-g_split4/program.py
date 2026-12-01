"""Round 01 (zero-shot): smoothed weight-of-evidence (naive-Bayes) evidence accumulator.

Every column becomes one evidence value: the smoothed log-odds deviation (WoE) of its level (categorical columns,
small-integer columns) or of its quantile bin (continuous columns). One hidden ReLU unit adds all evidence values
plus a large offset C (so it never clips); the output subtracts C and adds the base log-odds.
"""
import numpy as np
import pandas as pd

M = 10.0          # pseudo-rows pulling each level's rate toward the global rate
C = 50.0          # offset keeping the accumulator unit in its linear range

CONT_BINS = {'duration_months': 5, 'credit_amount': 6, 'age_years': 5}


def woe(mask_counts_pos, mask_counts, p):
    """Smoothed WoE of a group with n rows and k positives, relative to the global rate p."""
    k, n = mask_counts_pos, mask_counts
    a = k + M * p
    b = (n - k) + M * (1 - p)
    return float(np.log(a / b) - np.log(p / (1 - p)))


def build(X, y):
    y = np.asarray(y, float)
    p = y.mean()
    pre, w_in = [], []
    for c in X.columns:
        v = X[c]
        if not pd.api.types.is_numeric_dtype(v):
            s = v.astype(object).map(str)
            table = {}
            for lev in sorted(s.unique()):
                m = (s == lev).to_numpy()
                table[lev] = [woe(y[m].sum(), m.sum(), p)]
            pre.append({'kind': 'cat', 'col': c, 'table': table, 'default': [0.0]})
            w_in.append([1.0])
        else:
            x = v.to_numpy(float)
            if c in CONT_BINS:
                qs = np.quantile(x, np.linspace(0, 1, CONT_BINS[c] + 1)[1:-1])
                edges = sorted(set(float(q) + 0.5 for q in qs))   # values are integers: cut between them
            else:
                lv = np.unique(x)
                edges = [float(a + b) / 2 for a, b in zip(lv[:-1], lv[1:])]
            e = np.array(edges)
            idx = np.searchsorted(e, x, side='right')
            ws = []
            for i in range(len(e) + 1):
                m = idx == i
                ws.append(woe(y[m].sum(), m.sum(), p))
            pre.append({'kind': 'bins', 'col': c, 'edges': edges})
            w_in.append(ws)
    W1 = np.concatenate([np.asarray(w, float) for w in w_in])[None, :]
    b1 = np.array([C])
    W2 = np.array([[1.0]])
    b2 = np.array([np.log(p / (1 - p)) - C])
    return {'pre': pre, 'layers': [{'W': W1, 'b': b1}, {'W': W2, 'b': b2}]}
