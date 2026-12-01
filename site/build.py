"""Build the static run index site from a release bundle.

    python site/build.py [BUNDLE_DIR] [-o site/_build]

BUNDLE_DIR (default dist/corewsp-paper-v1) holds `runs/<task_key>/{transcript.jsonl, NOTES.md, final.json, ...}`.
Output: `index.html` (sortable table of all runs) and, per run, `runs/<key>/index.html` (the transcript page) and
`runs/<key>/notes.html` (NOTES.md rendered). Every page is self-contained; only the index carries a small inline script
(column sorting and a filter box). Nothing is fetched from the network.
"""
import argparse
import math
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
try:
    from corewsp import transcript as T
except ImportError:                  # run straight from a checkout without `pip install -e .`
    sys.path.insert(0, str(ROOT / 'src'))
    from corewsp import transcript as T

esc = T.escape
DASH = '\u2013'

INDEX_CSS = """
.lead{color:var(--muted);max-width:44rem}
.controls{margin:.8rem 0}
input[type=search]{font:inherit;padding:.3rem .6rem;border:1px solid var(--line);border-radius:.4rem;
background:var(--panel);color:var(--fg);width:min(20rem,100%)}
table.runs{width:100%}
table.runs th{cursor:pointer;user-select:none;background:var(--panel);position:sticky;top:0;white-space:nowrap}
table.runs th[aria-sort=ascending]::after{content:" \\25B2"}
table.runs th[aria-sort=descending]::after{content:" \\25BC"}
table.runs td.num{text-align:right;font-variant-numeric:tabular-nums}
table.runs tr:hover td{background:var(--panel)}
.small{font-size:.85rem}
"""

INDEX_JS = """
(function(){
var t=document.getElementById('runs');var body=t.tBodies[0];var ths=t.tHead.rows[0].cells;
function key(td,num){var v=td.getAttribute('data-sort');if(v===null)v=td.textContent;if(num){v=parseFloat(v);return isNaN(v)?null:v;}return v.toLowerCase();}
function sortBy(i){var num=ths[i].hasAttribute('data-num');var dir=ths[i].getAttribute('aria-sort')==='ascending'?'descending':'ascending';
for(var j=0;j<ths.length;j++)ths[j].removeAttribute('aria-sort');ths[i].setAttribute('aria-sort',dir);
var rows=Array.prototype.slice.call(body.rows);var m=dir==='ascending'?1:-1;
rows.sort(function(a,b){var x=key(a.cells[i],num),y=key(b.cells[i],num);
if(x===null&&y===null)return 0;if(x===null)return 1;if(y===null)return -1;return x<y?-m:x>y?m:0;});
rows.forEach(function(r){body.appendChild(r);});}
for(var i=0;i<ths.length;i++){if(ths[i].hasAttribute('data-nosort'))continue;(function(i){ths[i].addEventListener('click',function(){sortBy(i);});})(i);}
var q=document.getElementById('q');var cnt=document.getElementById('count');
q.addEventListener('input',function(){var s=q.value.toLowerCase();var n=0;
Array.prototype.forEach.call(body.rows,function(r){var ok=r.textContent.toLowerCase().indexOf(s)>=0;r.style.display=ok?'':'none';if(ok)n++;});
cnt.textContent=n+' of '+body.rows.length+' runs';});
})();
"""


def _int(v):
    """v as an int, or None for anything that is not a plain number (bool, text, NaN, ...)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return int(v) if float(v).is_integer() else None


def _float(v):
    """v as a finite float, or None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return float(v)


def _row(key, meta, has_notes):
    """One table row. Numeric cells are coerced to numbers (DASH when not a number) and every text is escaped, so
    whatever a run's JSON files contain cannot become markup."""
    href = quote(key, safe='')
    cells = []

    def td(text, sort=None, num=False):
        s = '' if sort is None else f' data-sort="{esc(sort)}"'
        cells.append(f'<td{s}{" class=num" if num else ""}>{text}</td>')

    def number(v, cast, fmt):
        n = cast(v)
        td(DASH if n is None else fmt(n), n, True)

    td(f'<a href="runs/{href}/">{esc(meta["dataset"])}</a>', str(meta['dataset']))
    number(meta['split'], _int, str)
    number(meta['rounds_used'], _int, str)
    number(meta['selected_round'], _int, str)
    number(meta['cv_auc'], _float, lambda x: f'{x:.5f}')
    number(meta['test_auc'], _float, lambda x: f'{x:.5f}')
    number(meta['nonzero'], _int, str)
    links = f'<a href="runs/{href}/">transcript</a>'
    if has_notes:
        links += f' &middot; <a href="runs/{href}/notes.html">NOTES</a>'
    td(links)
    return '<tr>' + ''.join(cells) + '</tr>'


def build(bundle, out):
    bundle, out = Path(bundle), Path(out)
    runs_dir = bundle / 'runs'
    keys = sorted(p.name for p in runs_dir.iterdir() if (p / 'transcript.jsonl').is_file())
    if not keys:
        raise SystemExit(f'no runs with transcript.jsonl under {runs_dir}')
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows, missing = [], []
    for key in keys:
        rd = runs_dir / key
        meta = T.load_run_meta(rd)
        if _float(meta['test_auc']) is None or _float(meta['cv_auc']) is None:
            missing.append(key)
        notes = rd / 'NOTES.md'
        has_notes = notes.is_file()
        dst = out / 'runs' / key
        dst.mkdir(parents=True)
        events = T.load_events(rd / 'transcript.jsonl')
        nav = ('<div class="nav small"><a href="../../">all runs</a>'
               + (' &middot; <a href="notes.html">NOTES.md</a>' if has_notes else '') + '</div>')
        html = T.render_html(events, key, meta, nav=nav)
        (dst / 'index.html').write_text(html, encoding='utf-8')
        if has_notes:
            body = (f'<header class="run"><div class="nav small"><a href="../../">all runs</a> &middot; '
                    f'<a href="./">transcript</a></div><h1>{esc(key)}: NOTES.md</h1></header>'
                    f'<div class="text md">{T.markdown(notes.read_text(encoding="utf-8", errors="replace"))}</div>')
            (dst / 'notes.html').write_text(T.page(f'{key} NOTES', body), encoding='utf-8')
        rows.append(_row(key, meta, has_notes))
    heads = [('Dataset', False), ('Split', True), ('Rounds', True), ('Locked round', True), ('cv_auc', True),
             ('Test AUC', True), ('Nonzero weights', True), ('Pages', None)]
    th = ''.join(f'<th{" data-num" if n else ""}{" data-nosort" if n is None else ""}>{esc(h)}</th>'
                 for h, n in heads)
    body = (
        '<header class="run"><h1>CoreWSP: agent transcripts of the paper runs</h1></header>'
        '<p class="lead">An LLM agent (Claude Code) wrote every weight of a sparse ReLU network per tabular task. '
        f'These are the {len(keys)} paper runs with the full agent transcripts, notes and locked results. '
        'cv_auc is the 5-fold development AUC of the locked round; test AUC is the held-out score, computed once '
        'after the lock. Click a column header to sort.</p>'
        '<div class="controls"><input type="search" id="q" placeholder="filter runs" aria-label="filter runs"> '
        f'<span class="muted small" id="count">{len(keys)} of {len(keys)} runs</span></div>'
        f'<div class="tablewrap"><table class="runs" id="runs"><thead><tr>{th}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
        f'<script>{INDEX_JS}</script>')
    (out / 'index.html').write_text(T.page('CoreWSP runs', body).replace('</style>', INDEX_CSS + '</style>', 1),
                                    encoding='utf-8')
    (out / '.nojekyll').write_text('')
    return keys, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bundle', nargs='?', default=str(ROOT / 'dist' / 'corewsp-paper-v1'))
    ap.add_argument('-o', '--out', default=str(Path(__file__).resolve().parent / '_build'))
    a = ap.parse_args(argv)
    keys, missing = build(a.bundle, a.out)
    size = sum(f.stat().st_size for f in Path(a.out).rglob('*') if f.is_file())
    print(f'built {len(keys)} runs into {a.out} ({size / 1e6:.1f} MB)')
    if missing:
        print('runs without cv_auc/test AUC:', ', '.join(missing))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
