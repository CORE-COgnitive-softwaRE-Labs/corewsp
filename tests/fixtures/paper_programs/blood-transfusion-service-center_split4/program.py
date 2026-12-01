"""Round 03: donor type split. Established donors (F >= 3) get a curve on the raw rate log(F/T); occasional / new
donors (F <= 2) get one level; both per recency half (R < 9 recent, R >= 9 lapsed).

logit = logit(recency-group rate) + delta_{half, type}
  type F <= 2: delta = constant (standardised log-odds of the cell)
  type F >= 3: delta = piecewise-linear curve of z = log F - log T through equal-count bins
               (6 bins recent, 4 bins lapsed), values standardised against the recency-group rates.
Reasoning (round 02 evidence): a donor with >= 3 donations has >= 2 inter-donation intervals, so F/T is a
meaningful habit rate and the recent ones show a sharp step around one donation per 6 months; donors with 1-2
donations return at ~0.2 regardless of the (unreliable) rate.

Network: pre = R one-hot by [4, 9, 14, 18] | F one-hot by [3] | log F via quantile map | log T via quantile map.
Hidden: 5 recency pass-throughs; 4 conjunction units (half AND type) carrying the cell constants / the curves'
left values; gated hinges relu(z - c + 10 * ([half] + [F >= 3]) - 20) for the two curves.
"""
import math
import numpy as np

R_EDGES = [4.0, 9.0, 14.0, 18.0]
N_RECENT_GROUPS = 2
F_EDGE = 3.0
M_GROUP = 4.0
K_BIN = 6.0
M_GATE = 10.0
N_BINS = (6, 4)          # recent, lapsed curves for F >= 3


def logit(p):
    return math.log(p / (1.0 - p))


def std_value(y, expected):
    n, o, r = len(y), y.sum(), expected.mean()
    p_s = (o + K_BIN * r) / (n + K_BIN)
    return logit(p_s) - logit(r)


def curve(z, y, expected, n_bins):
    qs = np.quantile(z, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(qs[1:-1], z, side='right'), 0, n_bins - 1)
    centers, vals = [], []
    for k in range(n_bins):
        m = b == k
        vals.append(std_value(y[m], expected[m]))
        centers.append(float(np.median(z[m])))
    return np.array(centers), np.array(vals)


def log_knots(lo, hi, J):
    return [math.exp(math.log(lo) + j * (math.log(hi) - math.log(lo)) / J) for j in range(J + 1)]


def build(X, y):
    y = np.asarray(y, float)
    Rv = X['MonthsSinceLastDonation'].to_numpy(float)
    F = X['NumberOfDonations'].to_numpy(float)
    T = X['MonthsSinceFirstDonation'].to_numpy(float)
    p_all = y.mean()

    g = np.searchsorted(np.array(R_EDGES), Rv, side='right')
    G = len(R_EDGES) + 1
    p_g = np.array([(y[g == k].sum() + M_GROUP * p_all) / ((g == k).sum() + M_GROUP) for k in range(G)])
    c_g = np.array([logit(p) for p in p_g])
    expected = p_g[g]

    F_LO, F_HI, T_LO, T_HI, J = 1.0, 100.0, 1.0, 200.0, 24
    z = np.log(np.clip(F, F_LO, F_HI)) - np.log(np.clip(T, T_LO, T_HI))
    rec = g < N_RECENT_GROUPS
    multi = F >= F_EDGE

    # ---- network ----
    pre = [
        {'kind': 'bins', 'col': 'MonthsSinceLastDonation', 'edges': R_EDGES},
        {'kind': 'bins', 'col': 'NumberOfDonations', 'edges': [F_EDGE]},
        {'kind': 'quantile', 'col': 'NumberOfDonations', 'knots': log_knots(F_LO, F_HI, J), 'fill': 0.0},
        {'kind': 'quantile', 'col': 'MonthsSinceFirstDonation', 'knots': log_knots(T_LO, T_HI, J), 'fill': 0.0},
    ]
    iLow, iMulti, iF, iT = G, G + 1, G + 2, G + 3
    n_in = G + 4
    sF, sT = math.log(F_HI / F_LO), math.log(T_HI / T_LO)     # log F = sF * qF, log T = sT * qT

    halves = [list(range(N_RECENT_GROUPS)), list(range(N_RECENT_GROUPS, G))]
    curves = [curve(z[rec & multi], y[rec & multi], expected[rec & multi], N_BINS[0]),
              curve(z[~rec & multi], y[~rec & multi], expected[~rec & multi], N_BINS[1])]
    low_vals = [std_value(y[rec & ~multi], expected[rec & ~multi]),
                std_value(y[~rec & ~multi], expected[~rec & ~multi])]

    H = G + 4 + sum(len(c[0]) for c in curves)
    W1 = np.zeros((H, n_in))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    for k in range(G):
        W1[k, k] = 1.0
        W2[0, k] = c_g[k]
    u = G
    for h in range(2):
        for t_idx, t_col in enumerate([iLow, iMulti]):          # conjunction: half AND type
            W1[u, halves[h]] = 1.0
            W1[u, t_col] = 1.0
            b1[u] = -1.0
            W2[0, u] = low_vals[h] if t_idx == 0 else curves[h][1][0]
            u += 1
    for h in range(2):
        centers, vals = curves[h]
        slopes = np.diff(vals) / np.diff(centers)
        s_ext = np.concatenate([[0.0], slopes, [0.0]])
        for j in range(len(centers)):
            W1[u, iF] = sF
            W1[u, iT] = -sT
            W1[u, halves[h]] = M_GATE
            W1[u, iMulti] = M_GATE
            b1[u] = -centers[j] - 2 * M_GATE
            W2[0, u] = s_ext[j + 1] - s_ext[j]
            u += 1
    return {'pre': pre, 'layers': [{'W': W1, 'b': b1}, {'W': W2, 'b': np.array([0.0])}]}
