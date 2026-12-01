"""Round 02: the same four churn rules as round 01, in one hidden layer of 3 units.

Rules (round 01; each 100 % churn on the development rows, rest ~2.4 % noise):
  R1  international plan  AND  intl minutes above t1
  R2  international plan  AND  intl calls  below t2
  R3  no voice-mail plan  AND  total charge above t3   (total = day+eve+night+intl charge)
  R4  >= 4 service calls  AND  total charge below t4
Thresholds: gap between the extreme non-churner and the nearest churner beyond it (as in round 01).

Changes against round 01 (same decision function, fewer weights):
  * the single-column steps live in preprocessing (num: clip to the gap, shift, scale):
      s1 = ramp of intl minutes across [a1, b1]           (0 below, 1 above)
      s2 = step of intl calls across [b2, a2] = [2, 3]    (1 for <= 2 calls, 0 for >= 3)
      sc = step of service calls across [3, 4]           (1 for >= 4 calls)
    charges are clipped to [0, training max] so the total is bounded.
  * R1 OR R2 is one unit:  relu(2*ip + s1 + s2 - 2)  (0 without the plan, s1 + s2 with it).
  * R3 = relu(k3*(total - a3) - M3*vp): 0 below a3, 1 at b3, grows above; M3 exceeds k3*(max total - a3), so a
    voice-mail plan always switches it off.
  * R4 = relu(k4*(a4*sc - total)): with sc = 0 it is relu(-k4*total) = 0 (charges >= 0); with sc = 1 it is the
    ramp k4*(a4 - total): 0 at a4, 1 at b4, grows below.
  The rule units are unbounded beyond the gap, which only reorders rows that are churners on every training fold.
Output: logit = logit(rest rate) + sum_r w_r * R_r, w_r = logit(smoothed rule precision) - logit(rest rate).
"""
import numpy as np


def _logit(p):
    return float(np.log(p / (1.0 - p)))


def _gap_above(x_neg, x_pos, default_width):
    a = float(np.max(x_neg))
    above = x_pos[x_pos > a]
    b = float(np.min(above)) if len(above) else a + default_width
    return a, b


def _gap_below(x_neg, x_pos, default_width):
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
    C = X[chg].to_numpy(float)
    tc = C.sum(1)

    s = ip
    a1, b1 = _gap_above(imin[s & (y == 0)], imin[s & (y == 1)], 0.1)
    a2, b2 = _gap_below(icall[s & (y == 0)], icall[s & (y == 1)], 1.0)
    s = ~vp
    a3, b3 = _gap_above(tc[s & (y == 0)], tc[s & (y == 1)], 0.05)
    s = cs >= 4
    a4, b4 = _gap_below(tc[s & (y == 0)], tc[s & (y == 1)], 0.1)
    # keep float rounding at the edge row itself at exactly 0
    a1 += 1e-6 * (b1 - a1); a3 += 1e-6 * (b3 - a3); a4 += 1e-6 * (b4 - a4)

    r1 = ip & (imin > (a1 + b1) / 2)
    r2 = ip & (icall < (a2 + b2) / 2)
    r3 = ~vp & (tc > (a3 + b3) / 2)
    r4 = (cs >= 4) & (tc < (a4 + b4) / 2)
    anyr = r1 | r2 | r3 | r4
    c0 = _logit((y[~anyr].sum() + 0.5) / ((~anyr).sum() + 1.0))
    w12 = _logit((y[r1 | r2].sum() + 0.5) / ((r1 | r2).sum() + 1.0)) - c0
    w3 = _logit((y[r3].sum() + 0.5) / (r3.sum() + 1.0)) - c0
    w4 = _logit((y[r4].sum() + 0.5) / (r4.sum() + 1.0)) - c0

    cmax = C.max(0)
    pre = [{'kind': 'num', 'col': c, 'fill': 0.0, 'clip': [0.0, float(m)]} for c, m in zip(chg, cmax)]   # 0-3
    pre += [
        {'kind': 'num', 'col': 'total_intl_minutes', 'fill': 0.0, 'clip': [a1, b1], 'shift': a1,
         'scale': 1.0 / (b1 - a1)},                                                                   # 4: s1
        {'kind': 'num', 'col': 'total_intl_calls', 'fill': 0.0, 'clip': [b2, a2], 'shift': a2,
         'scale': -1.0 / (a2 - b2)},                                                                  # 5: s2
        {'kind': 'num', 'col': 'number_customer_service_calls', 'fill': 0.0, 'clip': [3.0, 4.0],
         'shift': 3.0, 'scale': 1.0},                                                                 # 6: sc
        {'kind': 'cat', 'col': 'international_plan', 'table': {'1': [1.0], '0': [0.0]}, 'default': [0.0]},  # 7
        {'kind': 'cat', 'col': 'voice_mail_plan', 'table': {'1': [1.0], '0': [0.0]}, 'default': [0.0]},     # 8
    ]

    k3 = 1.0 / (b3 - a3)
    k4 = 1.0 / (a4 - b4)
    M3 = k3 * (float(cmax.sum()) - a3) + 1.0
    W1 = np.zeros((3, 9))
    b1v = np.zeros(3)
    W1[0, [4, 5, 7]] = [1.0, 1.0, 2.0]; b1v[0] = -2.0          # R1 or R2
    W1[1, 0:4] = k3; W1[1, 8] = -M3; b1v[1] = -k3 * a3         # R3
    W1[2, 0:4] = -k4; W1[2, 6] = k4 * a4; b1v[2] = 0.0         # R4
    W2 = np.array([[w12, w3, w4]])
    b2v = np.array([c0])
    return {'pre': pre, 'layers': [{'W': W1, 'b': b1v}, {'W': W2, 'b': b2v}]}
