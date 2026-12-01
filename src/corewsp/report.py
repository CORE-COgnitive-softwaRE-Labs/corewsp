"""`report.md` of a run: rounds, selection, the locked network unit by unit, test score and agent cost."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

MAX_UNITS = 40     # hidden units listed per layer
MAX_TERMS = 12     # inputs listed per unit


def _load(p):
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(v, nd=4):
    return '' if v is None else f'{v:.{nd}f}'


def _one_line(text, n=160):
    text = ' '.join(str(text or '').split()).replace('|', '/')
    return text if len(text) <= n else text[:n - 1] + '…'


def input_names(pre):
    """One name per network input column, from the preprocessing steps."""
    names = []
    for s in pre:
        k, c = s.get('kind'), s.get('col')
        if k == 'num':
            names.append(str(c))
        elif k == 'missing':
            names.append(f'missing({c})')
        elif k == 'quantile':
            names.append(f'quantile({c})')
        elif k == 'bins':
            e = list(s['edges'])
            names += [f'{c}<{e[0]:g}'] + [f'{c}∈[{a:g},{b:g})' for a, b in itertools.pairwise(e)] + [f'{c}≥{e[-1]:g}']
            if s.get('nan_bin'):
                names.append(f'missing({c})')
        elif k == 'cat':
            d = len(s['default'])
            names += [str(c)] if d == 1 else [f'{c}[{i}]' for i in range(d)]
    return names


def describe_network(net_json):
    """Markdown lines: preprocessing summary and every unit as relu(sum of its nonzero inputs + bias)."""
    pre, layers = net_json['pre'], net_json['layers']
    names = input_names(pre)
    lines = [f"Inputs ({len(names)} columns from {len(pre)} preprocessing steps): "
             + ', '.join(f"`{s['kind']}` {s['col']}" for s in pre[:30]) + (' …' if len(pre) > 30 else ''), '']
    for li, L in enumerate(layers):
        W, b = np.asarray(L['W'], float), np.asarray(L['b'], float)
        last = li == len(layers) - 1
        title = 'Output (logit)' if last else f'Hidden layer {li + 1}'
        lines.append(f'{title}: {W.shape[0]} unit(s), {L["nonzero"]} nonzero weights')
        for u in range(min(W.shape[0], MAX_UNITS)):
            idx = np.flatnonzero(W[u])
            terms = [f'{W[u, j]:+.4g}·{names[j] if j < len(names) else j}' for j in idx[:MAX_TERMS]]
            if len(idx) > MAX_TERMS:
                terms.append(f'… ({len(idx) - MAX_TERMS} more)')
            expr = ' '.join(terms + ([f'{b[u]:+.4g}'] if b[u] else [])) or '0'
            name = 'logit' if last else f'h{li + 1}.{u + 1}'
            lines.append(f'- `{name} = {expr if last else f"relu({expr})"}`')
        if W.shape[0] > MAX_UNITS:
            lines.append(f'- … {W.shape[0] - MAX_UNITS} more units')
        lines.append('')
        names = [f'h{li + 1}.{u + 1}' for u in range(W.shape[0])]
    return lines


def agent_usage(transcript):
    """Cost, duration and turns from a Claude Code stream-json transcript (its final `result` event), if present."""
    if not transcript.exists():
        return None
    usage = None
    for line in transcript.read_text(errors='replace').splitlines():
        if '"type":"result"' not in line.replace(' ', ''):
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get('type') == 'result':
            usage = {k: e.get(k) for k in ('total_cost_usd', 'duration_ms', 'num_turns', 'is_error', 'subtype')}
    return usage


def write_report(run_dir):
    run_dir = Path(run_dir)
    run = _load(run_dir / 'run.json') or {}
    ledger = run_dir / 'ledger'
    rounds = [json.loads((r / 'summary.json').read_text()) for r in sorted(ledger.glob('round_*'))
              if (r / 'summary.json').exists()]
    sel = _load(ledger / 'selection.json')
    net = _load(run_dir / 'locked' / 'network.json')
    result = _load(run_dir / 'result.json')
    usage = agent_usage(run_dir / 'transcript.jsonl')

    L = [f"# CoreWSP run `{run_dir.name}`", '',
         (f"Task `{run.get('task')}`, positive class `{run.get('positive_label')}`, agent `{run.get('agent')}`, "
         f"budget {run.get('max_rounds')} rounds, corewsp {run.get('corewsp_version')}."), '']
    if usage:
        cost = usage.get('total_cost_usd')
        mins = (usage.get('duration_ms') or 0) / 60000
        L += [(f"Agent session: {'' if cost is None else f'${cost:.2f}, '}{mins:.0f} min, "
              f"{usage.get('num_turns')} turns ({usage.get('subtype')})."), '']
    L += [f'## Rounds ({len(rounds)})', '',
          '| round | ok | cv_auc | pooled_auc | nonzero | hypothesis / error |', '|---|---|---|---|---|---|']
    for r in rounds:
        nz = (r.get('network') or {}).get('nonzero', '')
        text = r.get('hypothesis') if r.get('ok') else f"ERROR: {r.get('error')}"
        L.append(f"| {r['round']} | {'yes' if r.get('ok') else 'no'} | {_fmt(r.get('cv_auc'))} | "
                 f"{_fmt(r.get('pooled_auc'))} | {nz} | {_one_line(text)} |")
    L.append('')
    if sel:
        L += ['## Selection', '',
              (f"Selected: round {sel['selected_round']}, cv_auc {sel['cv_auc']:.4f} (best {sel['best_cv_auc']:.4f}), "
              f"nonzero {sel['nonzero']}, {sel['rounds_used']} rounds used."), '',
              f"Reason: {_one_line(sel.get('reason'), 2000)}", '']
    else:
        L += ['## Selection', '', 'Not locked: no valid round.', '']
    if result:
        L += ['## Test rows (scored once, after the lock)', '',
              (f"test_auc {result['test_auc']:.4f} on {result['n_rows']} rows "
              f"(positive rate {result['positive_rate']:.3f})."), '']
    if net:
        size = net.get('size', {})
        L += ['## Locked network', '',
              (f"Input width {size.get('input_width')}, hidden widths {size.get('hidden_widths')}, "
              f"{size.get('params')} parameters, nonzero {net['nonzero']}. Files: `locked/network.npz`, "
              "`locked/network.json`; predict with `corewsp predict locked/ new.csv`."), '']
        L += describe_network(net)
    out = run_dir / 'report.md'
    out.write_text('\n'.join(L).rstrip() + '\n')
    return out
