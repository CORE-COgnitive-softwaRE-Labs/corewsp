"""Draw the paper's churn split-4 network (Figure 3) as a theme-aware SVG circuit.

    python experiments/draw_circuit.py [--run dist/corewsp-paper-v1/runs/churn_split4] [--out docs/assets]

Reads the run's `selection.json` (locked round), `rounds/round_RR/network.npz` (the network built on all development
rows) and `final.json` (size, test AUC), and writes

    churn-circuit.svg         follows the viewer's colour scheme (prefers-color-scheme)
    churn-circuit-light.svg   fixed light palette
    churn-circuit-dark.svg    fixed dark palette

Every weight, bias and threshold in the drawing is read from network.npz; the plain-word rules follow the run's
NOTES.md ("Final network"). The layout (input order, rule texts) is specific to this network.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np

from corewsp import network

ROOT = Path(__file__).resolve().parents[1]

LIGHT = {'text': '#1f2328', 'muted': '#59636e', 'node': '#ffffff', 'stroke': '#8c959f', 'pos': '#d9582b',
         'neg': '#2f7fc1', 'card': '#f6f8fa', 'cardline': '#d1d9e0', 'halo': '#ffffff', 'accent': '#d9582b'}
DARK = {'text': '#e6edf3', 'muted': '#9198a1', 'node': '#161b22', 'stroke': '#6e7681', 'pos': '#f0884f',
        'neg': '#5fa8ec', 'card': '#161b22', 'cardline': '#3d444d', 'halo': '#0d1117', 'accent': '#f0884f'}

# input index -> (label, preprocessing in words); order of drawing (top to bottom)
ORDER = [7, 4, 5, 8, 0, 1, 2, 3, 6]


def _input_labels(pre):
    """Plain-word labels for the 9 preprocessing steps of this network (thresholds read from the steps)."""
    lab = {}
    names = {'total_day_charge': 'day charge', 'total_eve_charge': 'evening charge',
             'total_night_charge': 'night charge', 'total_intl_charge': 'international charge'}
    for i, s in enumerate(pre):
        c = s['col']
        if c in names:
            lab[i] = (names[c], f"clipped to [0, {s['clip'][1]:g}]")
        elif c == 'total_intl_minutes':
            lab[i] = ('intl minutes > 13.0', f"ramp {s['clip'][0]:.1f} → {s['clip'][1]:.1f}")
        elif c == 'total_intl_calls':
            lab[i] = ('intl calls ≤ 2', 'step, 1 at ≤ 2 calls')
        elif c == 'number_customer_service_calls':
            lab[i] = ('service calls ≥ 4', 'step, 1 at ≥ 4 calls')
        elif c == 'international_plan':
            lab[i] = ('international plan', 'yes = 1')
        elif c == 'voice_mail_plan':
            lab[i] = ('voice-mail plan', 'yes = 1')
        else:
            lab[i] = (c, s['kind'])
    return lab


def _fmt(w):
    a = abs(w)
    s = f'{a:.0f}' if a >= 100 else f'{a:.3g}'
    return ('+' if w >= 0 else '−') + s


def _wlabel(x, y, txt, cls):
    """A weight label: a halo copy underneath (background colour), then the coloured text."""
    t = html.escape(txt)
    return (f'<text class="wl halo" x="{x:.1f}" y="{y:.1f}" text-anchor="middle">{t}</text>'
            f'<text class="wl {cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="middle">{t}</text>')


def _width(w):
    return 1.2 + 1.1 * np.log10(1 + abs(w))


def render(net, final, palette_css):
    pre, (L1, L2) = net['pre'], net['layers']
    W1, b1 = np.asarray(L1['W']), np.asarray(L1['b'])
    W2, b2 = np.asarray(L2['W']).ravel(), float(np.asarray(L2['b']).ravel()[0])
    labels = _input_labels(pre)
    e = html.escape

    Wd, H = 1000, 640
    xi, xh, xo = 300, 590, 820
    ys = {i: 58 + k * 44 for k, i in enumerate(ORDER)}
    yh = [ys[7] + 20, 0.5 * (ys[8] + ys[3]) - 10, ys[6] - 34]
    yo = 0.5 * (yh[0] + yh[2])
    rh, ro = 30, 34

    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {Wd} {H}" width="{Wd}" height="{H}" '
           'font-family="-apple-system,BlinkMacSystemFont,\'Segoe UI\',Helvetica,Arial,sans-serif" '
           'role="img" aria-labelledby="t d">'),
           '<title id="t">The churn network written by the agent</title>',
           ('<desc id="d">Nine preprocessed inputs feed three ReLU units, one per churn rule, which feed the output '
           'logit; 19 nonzero weights in total.</desc>'),
           f'<style>{palette_css}</style>']
    edges, elabels = [], []
    charges = [0, 1, 2, 3]
    for j in range(3):
        for i in range(W1.shape[1]):
            w = W1[j, i]
            if w == 0:
                continue
            cls = 'pos' if w > 0 else 'neg'
            x1, y1, x2, y2 = xi + 12, ys[i], xh - rh, yh[j]
            mx = (x1 + x2) / 2
            edges.append(f'<path class="e {cls}" stroke-width="{_width(w):.2f}" '
                         f'd="M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}"/>')
            if i in charges and i != 1:
                continue
            t = 0.42 if i not in charges else 0.62
            # point on the cubic at parameter t
            px = (1 - t) ** 3 * x1 + 3 * (1 - t) ** 2 * t * mx + 3 * (1 - t) * t ** 2 * mx + t ** 3 * x2
            py = (1 - t) ** 3 * y1 + 3 * (1 - t) ** 2 * t * y1 + 3 * (1 - t) * t ** 2 * y2 + t ** 3 * y2
            txt = _fmt(w) + (' each' if i in charges else '')
            elabels.append(_wlabel(px, py + 4, txt, cls))
    for j in range(3):
        w = W2[j]
        cls = 'pos' if w > 0 else 'neg'
        x1, y1, x2, y2 = xh + rh, yh[j], xo - ro, yo
        mx = (x1 + x2) / 2
        edges.append(f'<path class="e {cls}" stroke-width="{_width(w):.2f}" '
                     f'd="M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}"/>')
        elabels.append(_wlabel(mx, (y1 + y2) / 2 + 4 + (8 if j == 1 else 0), _fmt(w), cls))
    out += ['<g fill="none">'] + edges + ['</g>'] + elabels

    # column headers
    for x, t in ((xi, 'inputs (preprocessed)'), (xh, '3 ReLU units'), (xo, 'output')):
        out.append(f'<text class="hd" x="{x}" y="26" text-anchor="middle">{t}</text>')
    # charge bracket: the four charges are summed by both tc units
    yt, yb = ys[0] - 10, ys[3] + 10
    xb = xi - 165
    out.append(f'<path class="br" fill="none" d="M{xb + 6},{yt} h-6 V{yb} h6"/>')
    out.append(f'<text class="sm" x="{xb - 8}" y="{(yt + yb) / 2 - 2}" text-anchor="end">summed by</text>')
    out.append(f'<text class="sm" x="{xb - 8}" y="{(yt + yb) / 2 + 11}" text-anchor="end">h\u2082 and h\u2083:</text>')
    out.append(f'<text class="sm" x="{xb - 8}" y="{(yt + yb) / 2 + 24}" text-anchor="end">total charge</text>')
    for i, y in ys.items():
        name, how = labels[i]
        out.append(f'<circle class="in" cx="{xi}" cy="{y}" r="9"/>')
        out.append(f'<text class="lb" x="{xi - 18}" y="{y - 1}" text-anchor="end">{e(name)}</text>')
        out.append(f'<text class="sm" x="{xi - 18}" y="{y + 13}" text-anchor="end">{e(how)}</text>')
    names = ['h₁', 'h₂', 'h₃']
    for j in range(3):
        out.append(f'<circle class="hid" cx="{xh}" cy="{yh[j]}" r="{rh}"/>')
        out.append(f'<text class="nd" x="{xh}" y="{yh[j] + 5}" text-anchor="middle">{names[j]}</text>')
        bias = 'bias 0' if b1[j] == 0 else f'bias {_fmt(b1[j])}'
        out.append(f'<text class="sm" x="{xh}" y="{yh[j] + rh + 15}" text-anchor="middle">{e(bias)}</text>')
    out.append(f'<circle class="outn" cx="{xo}" cy="{yo}" r="{ro}"/>')
    out.append(f'<text class="nd" x="{xo}" y="{yo + 5}" text-anchor="middle">logit</text>')
    out.append(f'<text class="sm" x="{xo}" y="{yo + ro + 15}" text-anchor="middle">bias {e(_fmt(b2))}</text>')
    out.append(f'<text class="sm" x="{xo + ro + 10}" y="{yo - 4}">P(churn) =</text>')
    out.append(f'<text class="sm" x="{xo + ro + 10}" y="{yo + 10}">σ(logit)</text>')

    # rules in plain words, thresholds read from the network
    t3 = -b1[1] / W1[1, 0]
    t4 = W1[2, 6] / -W1[2, 0]
    base = 1 / (1 + np.exp(-b2))
    rules = [
        ('h₁ · international plan',
         ['Has the international plan and', 'more than 13.0 international', 'minutes, or 2 or fewer', 'international calls.']),
        ('h₂ · high total charge',
         [f'Total charge above {t3:.2f}', 'and no voice-mail plan', '(the plan switches the', 'unit off).']),
        ('h₃ · service calls, low charge',
         ['4 or more customer-service', 'calls and total charge', f'below {t4:.2f}.', '']),
    ]
    cy, cw, chh, gap = 486, 296, 112, 26
    x0 = (Wd - 3 * cw - 2 * gap) / 2
    out.append(f'<text class="hd" x="{Wd / 2}" y="{cy - 14}" text-anchor="middle">'
               'the three rules, in words (one fully active rule alone means churn probability &gt; 99%)</text>')
    for k, (title, lines) in enumerate(rules):
        x = x0 + k * (cw + gap)
        out.append(f'<rect class="card" x="{x}" y="{cy}" width="{cw}" height="{chh}" rx="10"/>')
        out.append(f'<text class="ct" x="{x + 16}" y="{cy + 26}">{e(title)}</text>')
        for m, line in enumerate(lines):
            out.append(f'<text class="lb" x="{x + 16}" y="{cy + 50 + m * 17}">{e(line)}</text>')
    size = final['network']
    widths = '\u2013'.join(str(w) for w in [size['input_width'], *size['hidden_widths'], 1])
    out.append(f'<text class="sm" x="{Wd / 2}" y="{H - 10}" text-anchor="middle">'
               f'Otherwise the churn probability is the base rate {100 * base:.1f}%. '
               f'TabArena churn, split 4 · locked round {final["selection"]["selected_round"]} · '
               f'{widths} ReLU network \u00b7 '
               f'{size["nonzero"]} nonzero weights · test AUC {final["test_auc"]:.3f}</text>')
    out.append('</svg>')
    return '\n'.join(out) + '\n'


def _css(p):
    return (f'.e{{fill:none;stroke-linecap:round;opacity:.85}}path.pos{{stroke:{p["pos"]}}}path.neg{{stroke:{p["neg"]}}}'
            f'text.pos{{fill:{p["pos"]}}}text.neg{{fill:{p["neg"]}}}'
            f'.wl{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;font-weight:600}}'
            f'text.halo{{fill:{p["halo"]};stroke:{p["halo"]};stroke-width:5px;stroke-linejoin:round}}'
            f'.in{{fill:{p["node"]};stroke:{p["stroke"]};stroke-width:1.5}}'
            f'.hid{{fill:{p["node"]};stroke:{p["accent"]};stroke-width:2}}'
            f'.outn{{fill:{p["node"]};stroke:{p["text"]};stroke-width:2}}'
            f'.br{{stroke:{p["muted"]};stroke-width:1.2}}'
            f'.lb{{font-size:13px;fill:{p["text"]}}}.sm{{font-size:11px;fill:{p["muted"]}}}'
            f'.nd{{font-size:15px;font-weight:600;fill:{p["text"]}}}'
            f'.hd{{font-size:12px;letter-spacing:.06em;text-transform:uppercase;fill:{p["muted"]}}}'
            f'.card{{fill:{p["card"]};stroke:{p["cardline"]}}}.ct{{font-size:14px;font-weight:600;fill:{p["accent"]}}}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--run', default=str(ROOT / 'dist' / 'corewsp-paper-v1' / 'runs' / 'churn_split4'))
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'assets'))
    a = ap.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    sel = json.loads((run / 'selection.json').read_text())
    final = json.loads((run / 'final.json').read_text())
    net = network.from_npz(run / 'rounds' / f'round_{sel["selected_round"]:02d}' / 'network.npz')
    nz = sum(int(np.count_nonzero(L['W']) + np.count_nonzero(L['b'])) for L in net['layers'])
    assert nz == sel['nonzero'] == final['network']['nonzero'], (nz, sel['nonzero'])
    out.mkdir(parents=True, exist_ok=True)
    auto = _css(LIGHT) + '@media (prefers-color-scheme: dark){' + _css(DARK) + '}'
    for name, css in (('churn-circuit.svg', auto), ('churn-circuit-light.svg', _css(LIGHT)),
                      ('churn-circuit-dark.svg', _css(DARK))):
        (out / name).write_text(render(net, final, css))
        print(out / name)


if __name__ == '__main__':
    main()
