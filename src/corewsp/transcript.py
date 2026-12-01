"""Render a Claude Code stream-json transcript (one JSON object per line) as one self-contained static HTML page.

    python -m corewsp.transcript IN.jsonl OUT.html --title "churn_split4"

The page has inline CSS only (no scripts, no external resources) and follows `prefers-color-scheme`. Everything that
comes from the transcript is HTML-escaped. User/assistant turns are shown in order; every tool call is a collapsible
block with its result nested inside; thinking blocks are collapsed; round submissions (`queue/rNN.request.json` or
`corewsp round`) and their results (cv_auc, nonzero weights) and the final lock are highlighted as cards. A header shows
task, split, rounds, locked cv_auc, test AUC and nonzero weights, taken from the run directory next to the transcript
(`final.json`, `rounds.jsonl`, `arm.json`) when present.
"""
import argparse
import html
import json
import re
import shlex
from pathlib import Path

MAX_RESULT_CHARS = 30000     # a single tool result is cut here in the page; the full text stays in transcript.jsonl
MAX_INPUT_CHARS = 30000

_esc = html.escape


def escape(s):
    """HTML-escape `s` (text and attribute values)."""
    return html.escape(str(s))


# ---------------------------------------------------------------------------------------------------------- run data

def split_of(task_key):
    """Split index from a task key: `churn_split4` -> 4, `APSFailure` -> 0."""
    m = re.search(r'_split(\d+)$', task_key or '')
    return int(m.group(1)) if m else 0


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _read_rounds(path):
    rows = []
    try:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return rows


def load_run_meta(run_dir):
    """Summary of one run directory of the bundle (`final.json`, `rounds.jsonl`, `arm.json`, `selection.json`).

    Missing files give missing (None) fields; this never raises on an incomplete directory."""
    run_dir = Path(run_dir)
    final = _read_json(run_dir / 'final.json') or {}
    sel = _read_json(run_dir / 'selection.json') or final.get('selection') or {}
    arm = _read_json(run_dir / 'arm.json') or {}
    rounds = _read_rounds(run_dir / 'rounds.jsonl')
    task = final.get('task') or sel.get('task') or arm.get('task') or run_dir.name
    task = str(task)
    test = final.get('test_auc')
    if test is None:
        test = final.get('test_score')
    network = final.get('network') or {}
    return {
        'task': task,
        'dataset': re.sub(r'_split\d+$', '', task),
        'split': split_of(task),
        'arm': arm.get('arm') or sel.get('arm') or final.get('name'),
        'agent': arm.get('agent'),
        'max_rounds': arm.get('max_rounds'),
        'rounds': rounds,
        'rounds_used': sel.get('rounds_used') if sel.get('rounds_used') is not None else (len(rounds) or None),
        'selected_round': sel.get('selected_round'),
        'cv_auc': sel.get('cv_auc'),
        'best_cv_auc': sel.get('best_cv_auc'),
        'nonzero': sel.get('nonzero') if sel.get('nonzero') is not None else network.get('nonzero'),
        'test_auc': test,
        'reason': sel.get('reason'),
        'network': network,
    }


# ------------------------------------------------------------------------------------------------------ tiny markdown

_FENCE = re.compile(r'^```')


def _inline(s):
    """Inline markdown on text that is ALREADY escaped: `code`, **bold**, *italic*, [text](http...)."""
    parts = re.split(r'(`[^`]+`)', s)
    out = []
    for p in parts:
        if len(p) > 1 and p[0] == '`' and p[-1] == '`':
            out.append(f'<code>{p[1:-1]}</code>')
            continue
        p = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', p)
        p = re.sub(r'(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?![*\w])', r'<em>\1</em>', p)
        p = re.sub(r'\[([^\]]+)\]\((https?://[^\s)]+)\)', r'<a href="\2" rel="noopener noreferrer">\1</a>', p)
        out.append(p)
    return ''.join(out)


def _table_cells(line):
    return [c.strip() for c in line.strip().strip('|').split('|')]


def markdown(text):
    """Small, dependency-free markdown to HTML (headings, paragraphs, lists, fenced code, tables, inline). The input is
    escaped first, so nothing in `text` can become markup other than the tags produced here."""
    lines = text.replace('\r\n', '\n').split('\n')
    out, i, n = [], 0, len(lines)
    while i < n:
        line = lines[i]
        if _FENCE.match(line.strip()):
            i += 1
            buf = []
            while i < n and not _FENCE.match(lines[i].strip()):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append(f'<pre class="code">{_esc(chr(10).join(buf))}</pre>')
            continue
        if not line.strip():
            i += 1
            continue
        m = re.match(r'^(#{1,6})\s+(.*)$', line)
        if m:
            lvl = len(m.group(1))
            out.append(f'<h{lvl}>{_inline(_esc(m.group(2)))}</h{lvl}>')
            i += 1
            continue
        if '|' in line and i + 1 < n and re.match(r'^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$', lines[i + 1]):
            head = _table_cells(line)
            i += 2
            rows = []
            while i < n and '|' in lines[i] and lines[i].strip():
                rows.append(_table_cells(lines[i]))
                i += 1
            t = ['<div class="tablewrap"><table><thead><tr>']
            t += [f'<th>{_inline(_esc(c))}</th>' for c in head]
            t.append('</tr></thead><tbody>')
            for r in rows:
                t.append('<tr>' + ''.join(f'<td>{_inline(_esc(c))}</td>' for c in r) + '</tr>')
            t.append('</tbody></table></div>')
            out.append(''.join(t))
            continue
        m = re.match(r'^(\s*)([-*+]|\d+[.)])\s+(.*)$', line)
        if m:
            ordered = m.group(2)[0].isdigit()
            tag = 'ol' if ordered else 'ul'
            items = []
            while i < n:
                m = re.match(r'^(\s*)([-*+]|\d+[.)])\s+(.*)$', lines[i])
                if m:
                    items.append([m.group(3)])
                    i += 1
                elif lines[i].startswith((' ', '\t')) and lines[i].strip() and items:
                    items[-1].append(lines[i].strip())
                    i += 1
                else:
                    break
            lis = ''.join(f'<li>{_inline(_esc(" ".join(it)))}</li>' for it in items)
            out.append(f'<{tag}>{lis}</{tag}>')
            continue
        buf = []
        while i < n and lines[i].strip() and not _FENCE.match(lines[i].strip()) \
                and not re.match(r'^(#{1,6})\s+', lines[i]) and not re.match(r'^\s*([-*+]|\d+[.)])\s+', lines[i]):
            buf.append(lines[i].strip())
            i += 1
        if not buf:      # line the block rules above did not consume: take it as a paragraph
            buf, i = [line.strip()], i + 1
        out.append(f'<p>{_inline(_esc(" ".join(buf)))}</p>')
    return '\n'.join(out)


# ----------------------------------------------------------------------------------------------------------- helpers

def _fmt(v, nd=5):
    if v is None:
        return '-'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def _clip(s, limit):
    if len(s) <= limit:
        return s, 0
    return s[:limit], len(s) - limit


def _pre(s, limit=MAX_RESULT_CHARS, cls=''):
    s, cut = _clip(s, limit)
    note = f'\n[... {cut} more characters not shown here; see transcript.jsonl in the bundle]' if cut else ''
    return f'<pre class="{cls}">{_esc(s + note)}</pre>'


def _result_text(content):
    """Text of a tool_result content (a string, or a list of text blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get('type') == 'text':
                parts.append(str(b.get('text', '')))
            else:
                parts.append(json.dumps(b, ensure_ascii=False))
        return '\n'.join(parts)
    return json.dumps(content, ensure_ascii=False)


_REQ = re.compile(r'\{\s*"request"')


def find_queue_result(text):
    """First JSON object in `text` that is a done record of a round or lock request ({"request": {...}, "result": ...})."""
    dec = json.JSONDecoder()
    for m in _REQ.finditer(text):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except ValueError:
            continue
        req = obj.get('request') if isinstance(obj, dict) else None
        if isinstance(req, dict) and req.get('action') in ('round', 'lock'):
            return obj
    return None


def parse_submission(name, inp):
    """If this tool call submits a round (queue request file or `corewsp round`), return {'round', 'hypothesis'};
    return {'lock': True, 'reason': ...} for a lock request, else None."""
    if name != 'Bash' or not isinstance(inp, dict):
        return None
    cmd = str(inp.get('command', ''))
    if '.request.json' in cmd:
        dec = json.JSONDecoder()
        for m in re.finditer(r'\{\s*"action"', cmd):
            try:
                obj, _ = dec.raw_decode(cmd, m.start())
            except ValueError:
                continue
            if obj.get('action') == 'round':
                return {'round': obj.get('round'), 'hypothesis': obj.get('hypothesis', '')}
            if obj.get('action') == 'lock':
                return {'lock': True, 'reason': obj.get('reason', '')}
    m = re.search(r'\bcorewsp\s+round\s+(\d+)', cmd)
    if m:
        hyp = ''
        try:
            toks = shlex.split(cmd)
            if '--hypothesis' in toks:
                hyp = toks[toks.index('--hypothesis') + 1]
        except (ValueError, IndexError):
            pass
        return {'round': int(m.group(1)), 'hypothesis': hyp}
    if re.search(r'\bcorewsp\s+lock\b', cmd):
        return {'lock': True, 'reason': ''}
    return None


# ------------------------------------------------------------------------------------------------------ block render

def _tool_input_html(name, inp):
    if not isinstance(inp, dict):
        return _pre(json.dumps(inp, ensure_ascii=False, indent=1), MAX_INPUT_CHARS, 'in')
    if name == 'Bash' and 'command' in inp:
        return _pre(str(inp['command']), MAX_INPUT_CHARS, 'in')
    if name == 'Write' and 'content' in inp:
        return (f'<div class="path">{_esc(str(inp.get("file_path", "")))}</div>'
                + _pre(str(inp['content']), MAX_INPUT_CHARS, 'in'))
    if name == 'Edit' and 'old_string' in inp:
        return (f'<div class="path">{_esc(str(inp.get("file_path", "")))}</div>'
                + _pre(str(inp['old_string']), MAX_INPUT_CHARS, 'in del')
                + _pre(str(inp.get('new_string', '')), MAX_INPUT_CHARS, 'in add'))
    return _pre(json.dumps(inp, ensure_ascii=False, indent=1), MAX_INPUT_CHARS, 'in')


def _tool_summary(name, inp):
    if isinstance(inp, dict):
        for k in ('description', 'file_path', 'path', 'pattern', 'command'):
            if inp.get(k):
                s = str(inp[k]).replace('\n', ' ')
                return s[:110] + ('...' if len(s) > 110 else '')
    return ''


def _metric_chips(r, nd=5):
    chips = []
    if r.get('cv_auc') is not None:
        chips.append(('cv_auc', _fmt(r['cv_auc'], nd)))
    if r.get('pooled_auc') is not None:
        chips.append(('pooled', _fmt(r['pooled_auc'], nd)))
    net = r.get('network') or {}
    if net.get('nonzero') is not None:
        chips.append(('nonzero', str(net['nonzero'])))
    elif r.get('nonzero') is not None:
        chips.append(('nonzero', str(r['nonzero'])))
    if net.get('hidden_widths') is not None:
        chips.append(('hidden', 'x'.join(str(w) for w in net['hidden_widths'])))
    if r.get('seconds') is not None:
        chips.append(('queue seconds', str(r['seconds'])))
    return ''.join(f'<span class="chip"><span class="k">{_esc(k)}</span> <b>{_esc(v)}</b></span>' for k, v in chips)


def _round_result_card(obj):
    req, res = obj['request'], obj.get('result') or {}
    if req.get('action') == 'lock':
        return (
            '<div class="card lock"><div class="cardhead">Lock</div>'
            f'<div class="chips"><span class="chip"><span class="k">selected round</span> '
            f'<b>{_esc(str(res.get("selected_round", "-")))}</b></span>'
            f'<span class="chip"><span class="k">cv_auc</span> <b>{_esc(_fmt(res.get("cv_auc")))}</b></span>'
            f'<span class="chip"><span class="k">best cv_auc</span> <b>{_esc(_fmt(res.get("best_cv_auc")))}</b></span>'
            f'<span class="chip"><span class="k">nonzero</span> <b>{_esc(str(res.get("nonzero", "-")))}</b></span>'
            f'<span class="chip"><span class="k">rounds used</span> <b>{_esc(str(res.get("rounds_used", "-")))}</b></span>'
            '</div>'
            f'<p class="reason">{_esc(str(res.get("reason") or req.get("reason") or ""))}</p>'
            '</div>')
    ok = res.get('ok')
    status = 'ok' if ok else 'rejected'
    err = f'<p class="err">{_esc(str(res.get("error")))}</p>' if res.get('error') else ''
    flags = res.get('flags')
    fl = f'<p class="muted">flags: {_esc(json.dumps(flags))}</p>' if flags else ''
    r = dict(res)
    r['seconds'] = obj.get('seconds')
    return (f'<div class="card result {"good" if ok else "bad"}"><div class="cardhead">Round '
            f'{_esc(str(res.get("round", req.get("round", "?"))))} result <span class="status">{status}</span></div>'
            f'<div class="chips">{_metric_chips(r)}</div>{err}{fl}</div>')


def _submission_card(sub, rounds_by_no):
    if sub.get('lock'):
        reason = f'<p class="reason">{_esc(sub.get("reason", ""))}</p>' if sub.get('reason') else ''
        return f'<div class="card submit lock"><div class="cardhead">Lock requested</div>{reason}</div>'
    no = sub.get('round')
    anchor = f' id="round-{int(no)}"' if isinstance(no, int) else ''
    led = rounds_by_no.get(no) if isinstance(no, int) else None
    chips = _metric_chips(led) if led else ''
    ledger = f'<div class="chips"><span class="muted">ledger:</span> {chips}</div>' if chips else ''
    hyp = sub.get('hypothesis') or (led or {}).get('hypothesis') or ''
    hyp_html = f'<p class="hyp">{_esc(hyp)}</p>' if hyp else ''
    return (f'<div class="card submit"{anchor}><div class="cardhead">Round {_esc(str(no))} submitted</div>'
            f'{hyp_html}{ledger}</div>')


def _tool_block(name, inp, result, rounds_by_no):
    """One tool call with its result nested; submissions and queue results get highlight cards."""
    sub = parse_submission(name, inp)
    cards = []
    if sub:
        cards.append(_submission_card(sub, rounds_by_no))
    body = _tool_input_html(name, inp)
    summary = _tool_summary(name, inp)
    res_html = ''
    if result is not None:
        text = _result_text(result.get('content'))
        err = ' error' if result.get('is_error') else ''
        label = 'error output' if result.get('is_error') else 'result'
        res_html = (f'<details class="res{err}"><summary>{label} <span class="muted">({len(text)} chars)</span>'
                    f'</summary>{_pre(text)}</details>')
        done = find_queue_result(text)
        if done:
            cards.append(_round_result_card(done))
    return ''.join(cards) + (
        f'<details class="tool"><summary><span class="tname">{_esc(name)}</span> '
        f'<span class="tsum">{_esc(summary)}</span></summary>{body}{res_html}</details>')


def _blocks(content):
    """Blocks of a message; a plain string is one text block."""
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    return [b for b in (content or []) if isinstance(b, dict)]


def _render_events(events, rounds_by_no):
    results = {}
    for ev in events:
        if ev.get('type') == 'user':
            for b in _blocks((ev.get('message') or {}).get('content')):
                if b.get('type') == 'tool_result' and b.get('tool_use_id'):
                    results[b['tool_use_id']] = b
    used = set()
    out, role = [], None

    def turn(r):
        nonlocal role
        if role != r:
            if role:
                out.append('</section>')
            out.append(f'<section class="turn {r}"><div class="role">{"Assistant" if r == "assistant" else "User"}</div>')
            role = r

    for ev in events:
        t = ev.get('type')
        if t == 'system':
            if ev.get('subtype') == 'init':
                model = _esc(str(ev.get('model', '?')))
                version = _esc(str(ev.get('claude_code_version', '?')))
                tools = _esc(', '.join(str(x) for x in (ev.get('tools') or [])))
                out.append(f'<div class="sysnote">session start: model <b>{model}</b>, Claude Code {version}, '
                           f'tools {tools}</div>')
            continue
        if t == 'result':
            continue
        if t not in ('user', 'assistant'):
            continue
        blocks = _blocks((ev.get('message') or {}).get('content'))
        for b in blocks:
            bt = b.get('type')
            if bt == 'text':
                turn(t)
                out.append(f'<div class="text md">{markdown(str(b.get("text", "")))}</div>')
            elif bt == 'thinking':
                turn('assistant')
                txt = str(b.get('thinking', '')).strip()
                if txt:
                    out.append(f'<details class="think"><summary>thinking</summary>{_pre(txt, MAX_INPUT_CHARS)}</details>')
                else:
                    out.append('<details class="think"><summary>thinking <span class="muted">(content not '
                               'recorded)</span></summary></details>')
            elif bt == 'tool_use':
                turn('assistant')
                res = results.get(b.get('id'))
                if res is not None:
                    used.add(b.get('id'))
                out.append(_tool_block(str(b.get('name', 'tool')), b.get('input'), res, rounds_by_no))
        # tool results that no call in the transcript matches are shown where they occur
        if t == 'user':
            for b in blocks:
                if b.get('type') == 'tool_result' and b.get('tool_use_id') not in used and not _has_call(events, b):
                    turn('user')
                    text = _result_text(b.get('content'))
                    out.append(f'<details class="res"><summary>tool result (no matching call) '
                               f'<span class="muted">({len(text)} chars)</span></summary>{_pre(text)}</details>')
    if role:
        out.append('</section>')
    return '\n'.join(out)


def _has_call(events, result_block):
    tid = result_block.get('tool_use_id')
    for ev in events:
        if ev.get('type') == 'assistant':
            for b in _blocks((ev.get('message') or {}).get('content')):
                if b.get('type') == 'tool_use' and b.get('id') == tid:
                    return True
    return False


# -------------------------------------------------------------------------------------------------------- page assembly

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1f23;--muted:#6a6f78;--line:#dcdcd6;--panel:#f1f1ec;--user:#e8eefc;--userline:#8aa4e8;
--asst:#ffffff;--code:#f4f4ef;--accent:#2f5fd0;--good:#e4f4e6;--goodline:#3f9b4f;--bad:#fbe7e4;--badline:#c4473a;
--lock:#fff3d6;--lockline:#c9921a}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#15171a;--fg:#e4e5e8;--muted:#9a9fa8;
--line:#33363c;--panel:#1d2025;--user:#1c2538;--userline:#4565b4;--asst:#1a1c20;--code:#101215;--accent:#8aa8f5;
--good:#17301c;--goodline:#4db15f;--bad:#3a1c19;--badline:#e0685b;--lock:#3a2f12;--lockline:#e0a82e}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,
"Helvetica Neue",Arial,sans-serif}
main{max-width:56rem;margin:0 auto;padding:1.25rem 1rem 4rem}
a{color:var(--accent)}
header.run h1{font-size:1.5rem;margin:.2rem 0 .4rem}
header.run .nav{font-size:.9rem;margin-bottom:.6rem}
.chips{display:flex;flex-wrap:wrap;gap:.4rem;margin:.4rem 0}
.chip{background:var(--panel);border:1px solid var(--line);border-radius:.4rem;padding:.1rem .5rem;font-size:.9rem;
white-space:nowrap}
.chip .k{color:var(--muted)}
.rounds{display:flex;flex-wrap:wrap;gap:.3rem;margin:.6rem 0 1.2rem;font-size:.85rem}
.rounds a{border:1px solid var(--line);border-radius:.3rem;padding:0 .4rem;text-decoration:none;background:var(--panel)}
.rounds a.sel{border-color:var(--lockline);background:var(--lock)}
.turn{margin:1rem 0;padding:.6rem .9rem;border:1px solid var(--line);border-radius:.6rem;background:var(--asst)}
.turn.user{background:var(--user);border-color:var(--userline)}
.role{font-size:.75rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-bottom:.2rem}
.text p{margin:.4rem 0}.text h1,.text h2,.text h3,.text h4{margin:.8rem 0 .3rem;line-height:1.25}
.text h1{font-size:1.3rem}.text h2{font-size:1.15rem}.text h3,.text h4{font-size:1.02rem}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.85rem}
code{background:var(--code);padding:.05rem .25rem;border-radius:.25rem}
pre{background:var(--code);border:1px solid var(--line);border-radius:.4rem;padding:.5rem .7rem;margin:.4rem 0;
overflow-x:auto;white-space:pre-wrap;word-break:break-word;max-height:32rem;overflow-y:auto}
pre.del{border-left:3px solid var(--badline)}pre.add{border-left:3px solid var(--goodline)}
details{margin:.4rem 0}
details>summary{cursor:pointer;color:var(--muted);font-size:.9rem}
details.tool{border:1px solid var(--line);border-radius:.4rem;padding:.25rem .6rem;background:var(--panel)}
details.tool>summary{color:var(--fg)}
.tname{font-weight:600;color:var(--accent)}.tsum{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.8rem}
details.think>summary{font-style:italic}
details.res.error>summary{color:var(--badline)}
.path{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.8rem;color:var(--muted)}
.muted{color:var(--muted)}
.sysnote{font-size:.8rem;color:var(--muted);margin:.5rem 0}
.card{border:1px solid var(--line);border-left:5px solid var(--accent);border-radius:.5rem;padding:.4rem .8rem;
margin:.6rem 0;background:var(--panel)}
.card .cardhead{font-weight:600}
.card.good{background:var(--good);border-left-color:var(--goodline)}
.card.bad{background:var(--bad);border-left-color:var(--badline)}
.card.lock{background:var(--lock);border-left-color:var(--lockline)}
.card .status{font-weight:400;font-size:.8rem;color:var(--muted);margin-left:.4rem}
.card .hyp,.card .reason{margin:.3rem 0;font-size:.92rem}
.card .err{color:var(--badline);margin:.3rem 0}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;font-size:.9rem}
th,td{border:1px solid var(--line);padding:.2rem .5rem;text-align:left}
footer{margin-top:2rem;font-size:.8rem;color:var(--muted)}
@media (max-width:600px){main{padding:.8rem .6rem 3rem}.turn{padding:.5rem .6rem}}
"""


def page(title, body, extra_head=''):
    """A complete standalone HTML document around `body` (already-built HTML)."""
    return ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{_esc(title)}</title>{extra_head}<style>{CSS}</style></head>'
            f'<body><main>{body}</main></body></html>\n')


def _collect_rounds(events):
    """Round results found in the transcript's queue done records: {round: result dict}."""
    found = {}
    for ev in events:
        if ev.get('type') != 'user':
            continue
        for b in _blocks((ev.get('message') or {}).get('content')):
            if b.get('type') == 'tool_result':
                obj = find_queue_result(_result_text(b.get('content')))
                if obj and obj['request'].get('action') == 'round' and isinstance(obj.get('result'), dict):
                    r = obj['result']
                    if isinstance(r.get('round'), int):
                        found[r['round']] = r
    return found


def _header(title, meta, events, rounds_by_no, transcript_rounds, nav_html=None):
    chips = []

    def chip(k, v):
        chips.append(f'<span class="chip"><span class="k">{_esc(k)}</span> <b>{_esc(str(v))}</b></span>')

    task = (meta or {}).get('task') or title
    chip('task', (meta or {}).get('dataset') or task)
    chip('split', (meta or {}).get('split', split_of(task)))
    if meta and meta.get('agent'):
        chip('agent', meta['agent'])
    used = (meta or {}).get('rounds_used')
    if used is None:
        used = len(transcript_rounds) or None
    mx = (meta or {}).get('max_rounds')
    chip('rounds', f'{used if used is not None else "-"}' + (f' of {mx}' if mx else ''))
    lock = next((ev for ev in reversed(events) if ev.get('type') == 'user'
                 and any(b.get('type') == 'tool_result' and (o := find_queue_result(_result_text(b.get('content'))))
                         and o['request'].get('action') == 'lock' for b in _blocks((ev.get('message') or {}).get(
                             'content')))), None)
    lock_res = None
    if lock:
        for b in _blocks((lock.get('message') or {}).get('content')):
            o = find_queue_result(_result_text(b.get('content'))) if b.get('type') == 'tool_result' else None
            if o and o['request'].get('action') == 'lock':
                lock_res = o.get('result') or {}
    sel = (meta or {}).get('selected_round')
    if sel is None and lock_res:
        sel = lock_res.get('selected_round')
    cv = (meta or {}).get('cv_auc')
    if cv is None and lock_res:
        cv = lock_res.get('cv_auc')
    nz = (meta or {}).get('nonzero')
    if nz is None and lock_res:
        nz = lock_res.get('nonzero')
    if sel is not None:
        chip('locked round', sel)
    chip('locked cv_auc', _fmt(cv))
    chip('test AUC', _fmt((meta or {}).get('test_auc')))
    chip('nonzero weights', nz if nz is not None else '-')
    res = next((ev for ev in events if ev.get('type') == 'result'), None)
    if res and isinstance(res.get('total_cost_usd'), (int, float)):
        chip('agent cost', f'${res["total_cost_usd"]:.2f}')
    nav = ''
    all_rounds = sorted(set(rounds_by_no) | set(transcript_rounds))
    if all_rounds:
        links = []
        for no in all_rounds:
            r = transcript_rounds.get(no) or rounds_by_no.get(no) or {}
            cls = ' class="sel"' if no == sel else ''
            tip = f'cv_auc {_fmt(r.get("cv_auc"))}' if r.get('cv_auc') is not None else ''
            links.append(f'<a href="#round-{no}"{cls} title="{_esc(tip)}">R{no}</a>')
        nav = '<div class="rounds">' + ''.join(links) + '</div>'
    reason = (meta or {}).get('reason') or (lock_res or {}).get('reason')
    rsn = f'<p class="muted">Lock reason: {_esc(str(reason))}</p>' if reason else ''
    top = nav_html if nav_html is not None else '<div class="nav">CoreWSP paper run transcript</div>'
    return (f'<header class="run">{top}<h1>{_esc(title)}</h1>'
            f'<div class="chips">{"".join(chips)}</div>{rsn}{nav}</header>')


def load_events(jsonl):
    """Parsed lines of a stream-json transcript; blank and unparsable lines are skipped."""
    events = []
    for line in Path(jsonl).read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events


def render_html(events, title, meta=None, nav=None):
    """The complete HTML page for parsed transcript events (see `render`). `nav` is trusted, already-built HTML
    that replaces the line above the title (the site puts its links there); it is never derived from transcript data."""
    rounds_by_no = {r['round']: r for r in (meta or {}).get('rounds', []) if isinstance(r.get('round'), int)}
    transcript_rounds = _collect_rounds(events)
    for no, r in transcript_rounds.items():      # the ledger wins where both exist; fill gaps from the transcript
        rounds_by_no.setdefault(no, r)
    header = _header(title, meta, events, rounds_by_no, transcript_rounds, nav)
    body = header + _render_events(events, rounds_by_no)
    body += ('<footer>Static rendering of the recorded Claude Code stream-json transcript. Tool output longer than '
             f'{MAX_RESULT_CHARS} characters is cut in this page only; the bundle keeps the full transcript.</footer>')
    return page(title, body)


def render(jsonl, out_html, title=None, meta=None):
    """Render the transcript `jsonl` to the standalone page `out_html` and return its path.

    `meta` is a `load_run_meta` dict; when omitted it is read from the run directory that holds the transcript
    (a missing `final.json`/`rounds.jsonl` simply leaves those header fields empty)."""
    jsonl, out_html = Path(jsonl), Path(out_html)
    if meta is None:
        meta = load_run_meta(jsonl.parent)
    if title is None:
        title = meta.get('task') or jsonl.parent.name
    events = load_events(jsonl)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_html(events, title, meta), encoding='utf-8')
    return out_html


def main(argv=None):
    ap = argparse.ArgumentParser(prog='corewsp transcript',
                                 description='Render a Claude Code stream-json transcript as one static HTML page.')
    ap.add_argument('jsonl', help='transcript.jsonl')
    ap.add_argument('out', help='output .html')
    ap.add_argument('--title', help='page title (default: the task key)')
    ap.add_argument('--run-dir', help='run directory with final.json/rounds.jsonl/arm.json for the header '
                                      '(default: the directory of the transcript)')
    a = ap.parse_args(argv)
    meta = load_run_meta(a.run_dir) if a.run_dir else None
    out = render(a.jsonl, a.out, a.title, meta)
    print(f'wrote {out} ({Path(out).stat().st_size} bytes)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
