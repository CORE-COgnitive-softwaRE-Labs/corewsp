import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from corewsp import transcript

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import scrub

FIX = Path(__file__).parent / 'fixtures' / 'transcript'


def _rounds():
    return [json.loads(line) for line in (FIX / 'rounds.jsonl').read_text().splitlines()]


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / 'churn_split4'
    d.mkdir()
    shutil.copy(FIX / 'churn_split4.jsonl', d / 'transcript.jsonl')
    shutil.copy(FIX / 'rounds.jsonl', d / 'rounds.jsonl')
    (d / 'final.json').write_text(json.dumps({
        'task': 'churn_split4', 'test_auc': 0.9406365111513816, 'network': {'nonzero': 19},
        'selection': {'task': 'churn_split4', 'selected_round': 2, 'cv_auc': 0.9267693756411562,
                      'nonzero': 19, 'rounds_used': 2, 'reason': 'two rounds'}}))
    (d / 'arm.json').write_text(json.dumps({'task': 'churn_split4', 'arm': 'mlp', 'max_rounds': 20,
                                            'agent': 'claude-opus-5-5:xhigh'}))
    return d


def test_fixture_is_short_and_clean():
    text = (FIX / 'churn_split4.jsonl').read_text()
    assert len(text.splitlines()) == 20
    assert '/home/' not in text and '/tmp/claude-' not in text
    # generic scan (paths, e-mail, keys, usage events) plus the maintainer's private patterns when present
    private = scrub.load_private() if scrub.DEFAULT_PRIVATE.exists() else ()
    assert scrub.scan(FIX / 'churn_split4.jsonl', private) == []


def test_render_contains_each_round_cv_auc_and_header(run_dir, tmp_path):
    out = tmp_path / 'o.html'
    transcript.render(run_dir / 'transcript.jsonl', out, 'churn_split4')
    html = out.read_text()
    for r in _rounds():
        assert f'{r["cv_auc"]:.5f}' in html
    assert 'Round 2 submitted' in html and 'id="round-2"' in html   # fixture has the request of round 2 ...
    assert 'Round 1 result' in html and 'Lock' in html           # queue done records become cards
    assert '0.94064' in html                                       # test AUC in the header
    assert 'locked cv_auc' in html and 'nonzero weights' in html
    assert '2 of 20' in html
    assert '<details class="tool">' in html and '<details class="think">' in html
    assert 'prefers-color-scheme:dark' in html
    assert '<script' not in html and 'http://' not in html.replace('http://www.w3.org', '')
    assert '/home/' not in html


def test_content_is_escaped(tmp_path):
    evil = '<script>alert(1)</script>'
    lines = [
        {'type': 'user', 'message': {'role': 'user', 'content': [{'type': 'text', 'text': evil}]}},
        {'type': 'assistant', 'message': {'role': 'assistant', 'content': [
            {'type': 'text', 'text': f'**x** `{evil}` [l](javascript:alert(1)) <img src=x onerror=alert(2)>'},
            {'type': 'thinking', 'thinking': evil},
            {'type': 'tool_use', 'id': 't1', 'name': 'Bash', 'input': {'command': f'echo {evil}'}},
            {'type': 'tool_use', 'id': 't2', 'name': evil, 'input': {'x': evil}}]}},
        {'type': 'user', 'message': {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 't1', 'content': evil},
            {'type': 'tool_result', 'tool_use_id': 'orphan', 'content': [{'type': 'text', 'text': evil}]}]}},
    ]
    src = tmp_path / 't.jsonl'
    src.write_text('\n'.join(json.dumps(x) for x in lines) + '\nnot json\n')
    out = tmp_path / 'o.html'
    transcript.render(src, out, f'title {evil}')
    html = out.read_text()
    assert '<script' not in html and '<img' not in html
    assert 'onerror=alert(2)' in html and '&lt;script&gt;' in html
    assert 'href="javascript' not in html


def test_truncates_huge_result(tmp_path):
    src = tmp_path / 't.jsonl'
    big = 'a' * (transcript.MAX_RESULT_CHARS + 500)
    src.write_text(json.dumps({'type': 'assistant', 'message': {'content': [
        {'type': 'tool_use', 'id': 'a', 'name': 'Bash', 'input': {'command': 'x'}}]}}) + '\n'
        + json.dumps({'type': 'user', 'message': {'content': [
            {'type': 'tool_result', 'tool_use_id': 'a', 'content': big}]}}) + '\n')
    transcript.render(src, tmp_path / 'o.html', 't')
    html = (tmp_path / 'o.html').read_text()
    assert '500 more characters' in html and len(re.findall('a{100}', html)) < len(big)


def test_cli_main_and_run_meta(run_dir, tmp_path, capsys):
    out = tmp_path / 'cli.html'
    assert transcript.main([str(run_dir / 'transcript.jsonl'), str(out), '--title', 'T']) == 0
    assert out.exists() and '<title>T</title>' in out.read_text()
    meta = transcript.load_run_meta(run_dir)
    assert meta['split'] == 4 and meta['dataset'] == 'churn' and meta['nonzero'] == 19
    assert transcript.load_run_meta(tmp_path / 'nothing')['test_auc'] is None   # incomplete dir: no crash


def test_markdown_escapes_and_renders():
    h = transcript.markdown('# T <b>\n\n- a **b**\n- `c<d>`\n\n| x | y |\n|---|---|\n| 1 | <i> |\n\n```\n<script>\n```')
    assert '<h1>T &lt;b&gt;</h1>' in h and '<strong>b</strong>' in h and '<code>c&lt;d&gt;</code>' in h
    assert '<table>' in h and '&lt;i&gt;' in h and '<script' not in h
