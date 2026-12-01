import importlib.util
import json
import re
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('site_build', Path(__file__).parents[1] / 'site' / 'build.py')
site_build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(site_build)

EVIL = '<b>x</b><img src=x onerror=alert(1)><script>alert(2)</script>'


def _transcript(path):
    lines = [
        {'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': f'hello {EVIL}'}]}},
        {'type': 'user', 'message': {'content': [{'type': 'text', 'text': EVIL}]}},
    ]
    path.write_text('\n'.join(json.dumps(x) for x in lines) + '\n')


def _bundle(tmp_path):
    runs = tmp_path / 'bundle' / 'runs'
    # run 1: hostile strings where numbers belong; run 2: a key needing URL quoting, hostile notes and reason
    specs = {
        'evil_run': {'task': 'evil_run', 'test_auc': EVIL, 'network': {'nonzero': EVIL},
                     'selection': {'task': 'evil_run', 'selected_round': EVIL, 'cv_auc': EVIL, 'nonzero': EVIL,
                                   'rounds_used': EVIL, 'reason': EVIL}},
        'odd key&x_split2': {'task': 'odd key&x_split2', 'test_auc': 0.9, 'network': {'nonzero': 7},
                             'selection': {'selected_round': 3, 'cv_auc': 0.91, 'nonzero': 7, 'rounds_used': 4,
                                           'reason': EVIL}},
    }
    for key, final in specs.items():
        d = runs / key
        d.mkdir(parents=True)
        _transcript(d / 'transcript.jsonl')
        (d / 'final.json').write_text(json.dumps(final))
        (d / 'arm.json').write_text(json.dumps({'arm': EVIL, 'agent': EVIL, 'max_rounds': 20}))
        (d / 'NOTES.md').write_text(f'# {EVIL}\n\n- {EVIL}\n\n| {EVIL} |\n|---|\n| {EVIL} |\n\n[x](javascript:alert(3))\n')
    return tmp_path / 'bundle'


def test_hostile_bundle_is_escaped_everywhere(tmp_path):
    out = tmp_path / 'out'
    keys, _ = site_build.build(_bundle(tmp_path), out)
    assert sorted(keys) == ['evil_run', 'odd key&x_split2']
    pages = list(out.rglob('*.html'))
    assert len(pages) == 1 + 2 + 2          # index, 2 transcripts, 2 notes
    for p in pages:
        html = p.read_text()
        assert '<b>x' not in html and '<img' not in html and 'onerror=alert(1)>' not in html.replace(
            'onerror=alert(1)&gt;', ''), p
        assert 'href="javascript' not in html, p
        # the only script anywhere is the index's own inline one
        assert html.count('<script') == (1 if p.name == 'index.html' and p.parent == out else 0), p
    index = (out / 'index.html').read_text()
    assert '&lt;b&gt;x' in (out / 'runs' / 'evil_run' / 'index.html').read_text()
    # non-numeric values show as dashes; real numbers still render
    assert '–' in index and '0.91000' in index and '0.90000' in index
    # keys are percent-encoded in links and the page for such a key exists
    assert 'runs/odd%20key%26x_split2/' in index and (out / 'runs' / 'odd key&x_split2' / 'index.html').exists()
    assert not re.search(r'<td[^>]*>[^<]*<b>', index)


def test_runs_without_numeric_scores_are_reported(tmp_path):
    _, missing = site_build.build(_bundle(tmp_path), tmp_path / 'o2')
    assert set(missing) == {'evil_run'}         # non-numeric cv_auc / test AUC are reported, not rendered
