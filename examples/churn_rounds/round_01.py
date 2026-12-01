"""Round 01 (zero-shot): four churn rules as a 2-hidden-layer ReLU network.

Rules (found by tabulating class-conditional distributions of the development rows):
  R1  international plan  AND  intl minutes above t1   (~13.05)
  R2  international plan  AND  intl calls below t2     (~2.5)
  R3  no voice-mail plan  AND  total charge above t3   (~74.04; total = day+eve+night+intl charge)
  R4  >= 4 service calls  AND  total charge below t4   (~56.7)
Every rule is 100 % churn on the development rows; outside the rules churn is ~2.4 % and looks like noise.

Each threshold is placed in the gap between the extreme non-churner and the nearest churner beyond it (the edges
of the class-conditional distributions inside the rule's population), and the step is a linear ramp across that
gap, so rows that fall inside the gap get an intermediate score.
Layer 1: ramps (pairs of ReLUs) and pass-throughs of the two plan flags.
Layer 2: conjunctions relu(a + b - 1).
Output : logit = logit(rest rate) + sum_r w_r * R_r, w_r = logit(smoothed rule precision) - logit(rest rate).
"""
import numpy as np


def _logit(p):
    return float(np.log(p / (1.0 - p)))


def _gap_above(x_neg, x_pos, default_width):
    """Edges of the gap above the negatives: a = max negative, b = smallest positive above a."""
    a = float(np.max(x_neg))
    above = x_pos[x_pos > a]
    b = float(np.min(above)) if len(above) else a + default_width
    return a, b


def _gap_below(x_neg, x_pos, default_width):
    """Edges of the gap below the negatives: a = min negative, b = largest positive below a."""
    a = float(np.min(x_neg))
    below = x_pos[x_pos < a]
    b = float(np.max(below)) if len(below) else a - default_width
    return a, b


def build(X, y):
    y = np.asarray(y).astype(int)
    ip = (X['international_plan'].astype(str) == '1').to_numpy()
    vp = (X['voice_mail_plan'].astype(str) == '1').to_numpy()
    cs = X['number_customer_service_calls'].to_numpy(float)
    imin = X['total_intl_minutes'].to_numpy(float)
    icall = X['total_intl_calls'].to_numpy(float)
    chg = ['total_day_charge', 'total_eve_charge', 'total_night_charge', 'total_intl_charge']
    tc = X[chg].to_numpy(float).sum(1)

    # thresholds from the edges of the class-conditional distributions
    s = ip
    a1, b1 = _gap_above(imin[s & (y == 0)], imin[s & (y == 1)], 0.1)     # intl minutes high
    a2, b2 = _gap_below(icall[s & (y == 0)], icall[s & (y == 1)], 1.0)   # intl calls low
    s = ~vp
    a3, b3 = _gap_above(tc[s & (y == 0)], tc[s & (y == 1)], 0.05)        # total charge high
    s = cs >= 4
    a4, b4 = _gap_below(tc[s & (y == 0)], tc[s & (y == 1)], 0.1)         # total charge low
    cs_lo, cs_hi = 3.0, 4.0                                               # integer step: >= 4 calls

    # rule membership on the training rows (hard version) for the output weights
    r1 = ip & (imin > (a1 + b1) / 2)
    r2 = ip & (icall < (a2 + b2) / 2)
    r3 = ~vp & (tc > (a3 + b3) / 2)
    r4 = (cs >= 4) & (tc < (a4 + b4) / 2)
    anyr = r1 | r2 | r3 | r4
    rest_rate = (y[~anyr].sum() + 0.5) / ((~anyr).sum() + 1.0)
    c0 = _logit(rest_rate)
    w = [_logit((y[r].sum() + 0.5) / (r.sum() + 1.0)) - c0 for r in (r1, r2, r3, r4)]

    pre = [{'kind': 'num', 'col': c, 'fill': 0.0} for c in chg]                          # 0-3
    pre += [{'kind': 'num', 'col': 'total_intl_minutes', 'fill': 0.0},                    # 4
            {'kind': 'num', 'col': 'total_intl_calls', 'fill': 0.0},                      # 5
            {'kind': 'num', 'col': 'number_customer_service_calls', 'fill': 0.0},         # 6
            {'kind': 'cat', 'col': 'international_plan', 'table': {'1': [1.0], '0': [0.0]}, 'default': [0.0]},  # 7
            {'kind': 'cat', 'col': 'voice_mail_plan', 'table': {'1': [1.0], '0': [0.0]}, 'default': [0.0]}]     # 8
    n_in = 9

    # layer 1: ramp pairs.  ramp(x; a -> b) = relu((x-a)/(b-a)) - relu((x-b)/(b-a)) rises 0 -> 1 from a to b
    W1, b1v = [], []

    def unit(wvec, bias):
        W1.append(wvec)
        b1v.append(bias)

    def ramp(coef, a, b):
        """coef: input weights of the scalar x; returns nothing, appends 2 units (rise from a to b)."""
        a = a + 1e-6 * (b - a)               # keep float rounding at the edge row at exactly 0
        k = 1.0 / (b - a)                    # b - a may be negative (falling ramp): k flips sign
        unit(coef * k, -a * k)
        unit(coef * k, -b * k)

    e = np.eye(n_in)
    tc_coef = e[0] + e[1] + e[2] + e[3]
    ramp(e[4], a1, b1)        # units 0,1  : intl minutes high
    ramp(e[5], a2, b2)        # units 2,3  : intl calls low (a2 > b2: falling in x)
    ramp(tc_coef, a3, b3)     # units 4,5  : total charge high
    ramp(tc_coef, a4, b4)     # units 6,7  : total charge low
    ramp(e[6], cs_lo, cs_hi)  # units 8,9  : >= 4 service calls
    unit(e[7], 0.0)           # unit 10    : international plan
    unit(e[8], 0.0)           # unit 11    : voice-mail plan
    W1 = np.array(W1)
    b1v = np.array(b1v)

    # layer 2: conjunctions
    W2 = np.zeros((4, W1.shape[0]))
    b2v = np.zeros(4)
    W2[0, [0, 1, 10]] = [1, -1, 1]; b2v[0] = -1          # R1 = relu(intl-min-high + ip - 1)
    W2[1, [2, 3, 10]] = [1, -1, 1]; b2v[1] = -1          # R2 = relu(intl-calls-low + ip - 1)
    W2[2, [4, 5, 11]] = [1, -1, -1]; b2v[2] = 0          # R3 = relu(charge-high - vp)
    W2[3, [6, 7, 8, 9]] = [1, -1, 1, -1]; b2v[3] = -1    # R4 = relu(charge-low + cs>=4 - 1)

    W3 = np.array([w])
    b3v = np.array([c0])
    return {'pre': pre, 'layers': [{'W': W1, 'b': b1v}, {'W': W2, 'b': b2v}, {'W': W3, 'b': b3v}]}
