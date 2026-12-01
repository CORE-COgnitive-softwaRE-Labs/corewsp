"""Bundle builder: manifest checksums, run discovery, scrubbing and the scan gate (synthetic source trees)."""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import build_bundle as bb
import scrub

REPO = Path(__file__).resolve().parents[1]
PRIV = scrub.load_private(REPO / 'tools' / 'scrub_private.example.txt')
CFG = {'name': 'corewsp-paper-v1', 'model': 'claude-opus-5-5', 'effort': 'xhigh', 'max_rounds': 20, 'delta': 0.001,
       'splits': [0, 1], 'arm_per_split': {0: 'mlp_xhigh', 1: 'mlp'}, 'tasks': ['alpha', 'beta']}


def test_manifest_checksums(tmp_path):
    (tmp_path / 'runs' / 'a').mkdir(parents=True)
    (tmp_path / 'runs' / 'a' / 'x.json').write_text('{"k": 1}')
    (tmp_path / 'README.md').write_text('hello')
    m = bb.write_manifest(tmp_path)
    assert m == {'README.md': hashlib.sha256(b'hello').hexdigest(),
                 'runs/a/x.json': hashlib.sha256(b'{"k": 1}').hexdigest()}
    assert json.loads((tmp_path / 'MANIFEST.json').read_text()) == m
    assert bb.verify_manifest(tmp_path) == []
    # round trip is stable (MANIFEST.json does not list itself) and detects tampering, deletion and additions
    assert bb.write_manifest(tmp_path) == m
    (tmp_path / 'README.md').write_text('HELLO')
    (tmp_path / 'runs' / 'a' / 'x.json').unlink()
    (tmp_path / 'extra.txt').write_text('?')
    problems = '\n'.join(bb.verify_manifest(tmp_path))
    assert 'README.md' in problems and 'runs/a/x.json' in problems and 'extra.txt' in problems


def test_config_is_the_paper_setup():
    cfg = bb.load_config(REPO / 'configs' / 'paper.yaml')
    from corewsp.tabarena import BINARY_TASKS
    assert cfg['tasks'] == [t[0] for t in BINARY_TASKS] and len(cfg['tasks']) == 30
    assert cfg['splits'] == [0, 1, 3, 4]
    assert cfg['arm_per_split'] == {0: 'mlp_xhigh', 1: 'mlp', 3: 'mlp', 4: 'mlp'}
    assert (cfg['model'], cfg['effort'], cfg['max_rounds'], cfg['delta']) == ('claude-opus-5-5', 'xhigh', 20, 0.001)
    specs = bb.expected_runs(cfg)
    assert len(specs) == 120
    assert (specs[0].key, specs[0].arm) == ('Amazon_employee_access', 'mlp_xhigh')
    assert any(s.key == 'jm1_split4' and s.arm == 'mlp' for s in specs)


def _fork(root, specs, extra_transcript=None):
    """A tiny fork checkout (paper layout) with private strings sprinkled in."""
    for s in specs:
        led = root / 'ledger' / s.key / s.arm
        for r in (1, 2):
            rd = led / f'round_{r:02d}'
            rd.mkdir(parents=True)
            (rd / 'program.py').write_text(f'# /home/ab12/Code/wsp-dt-hypothesis/x\nR = {r}\n')
            (rd / 'summary.json').write_text(json.dumps({'ok': True, 'cv_auc': 0.8}))
            np.save(rd / 'oof.npy', np.zeros(4))
            np.savez(rd / 'network.npz', w=np.ones(3))
        (led / 'rounds.jsonl').write_text('{"round": 1}\n{"round": 2}\n')
        (led / 'arm.json').write_text(json.dumps({'task': s.key, 'arm': s.arm, 'agent': 'claude-opus-5-5:xhigh'}))
        (led / 'selection.json').write_text(json.dumps({'selected_round': 2, 'reason': 'by ab12'}))
        (led / 'round_01' / '__pycache__').mkdir()
        (led / 'round_01' / '__pycache__' / 'program.cpython-313.pyc').write_bytes(b'junk')
        (root / 'programs' / s.key / s.arm).mkdir(parents=True)
        (root / 'programs' / s.key / s.arm / 'NOTES.md').write_text('notes on node-7\n')
        (root / 'results' / 'final').mkdir(parents=True, exist_ok=True)
        (root / 'results' / 'final' / f'{s.key}__{s.arm}.json').write_text('{"test_auc": 0.9}')
        (root / 'docs' / 'instructions').mkdir(parents=True, exist_ok=True)
        (root / 'docs' / 'instructions' / f'{s.key}__{s.arm}.md').write_text('Work in /home/cd34/proj\n')
        (root / 'logs' / 'sessions').mkdir(parents=True, exist_ok=True)
        (root / 'logs' / 'sessions' / f'{s.key}__{s.arm}.jsonl').write_text(
            json.dumps({'type': 'system', 'cwd': '/home/ef56/tabular/wsp-dt-hypothesis/programs/x'}) + '\n')


@pytest.fixture
def fork(tmp_path):
    root = tmp_path / 'fork'
    _fork(root, bb.expected_runs(CFG))
    return root


def test_build_scrubs_and_scans_clean(tmp_path, fork):
    out = tmp_path / 'dist'
    info = bb.build(fork, None, out, CFG, PRIV, expect_runs=4)
    b = out / 'corewsp-paper-v1'
    assert info['runs'] == 4 and info['scan_findings'] == 0
    r = b / 'runs' / 'alpha_split1'
    assert sorted(p.name for p in r.iterdir()) == ['NOTES.md', 'arm.json', 'final.json', 'instructions.md', 'rounds',
                                                    'rounds.jsonl', 'selection.json', 'transcript.jsonl']
    assert sorted(p.name for p in (r / 'rounds' / 'round_01').iterdir()) == ['network.npz', 'oof.npy', 'program.py', 'summary.json']
    assert '<repo>/x' in (r / 'rounds' / 'round_01' / 'program.py').read_text()
    assert 'ab12' not in (r / 'selection.json').read_text()
    assert 'node-7' not in (r / 'NOTES.md').read_text()
    assert '<home>/proj' in (r / 'instructions.md').read_text()
    assert json.loads((r / 'transcript.jsonl').read_text())['cwd'] == '<repo>/programs/x'
    assert (b / 'runs' / 'alpha' / 'arm.json').exists()                 # split 0 is the bare task key
    assert bb.verify_manifest(b) == []
    assert set(json.loads((b / 'MANIFEST.json').read_text())) >= {'runs/alpha/transcript.jsonl'}


def test_build_fails_on_scan_finding(tmp_path, fork):
    np.save(fork / 'ledger' / 'beta' / 'mlp_xhigh' / 'round_01' / 'oof.npy', np.array([b'/home/zz/private']))
    with pytest.raises(bb.BundleError, match='scan'):
        bb.build(fork, None, tmp_path / 'dist', CFG, PRIV, expect_runs=4)


def test_build_requires_every_run_artifact(tmp_path, fork):
    (fork / 'logs' / 'sessions' / 'beta_split1__mlp.jsonl').unlink()
    with pytest.raises(bb.BundleError, match='transcript'):
        bb.build(fork, None, tmp_path / 'dist', CFG, PRIV, expect_runs=4)
    (fork / 'logs' / 'sessions' / 'beta_split1__mlp.jsonl').write_text('{}\n')
    (fork / 'ledger' / 'alpha' / 'mlp_xhigh' / 'selection.json').unlink()
    with pytest.raises(bb.BundleError, match='selection'):
        bb.build(fork, None, tmp_path / 'dist2', CFG, PRIV, expect_runs=4)


def test_build_refuses_without_private_rules(tmp_path, fork, capsys):
    with pytest.raises(bb.BundleError, match='private'):
        bb.build(fork, None, tmp_path / 'dist', CFG, [], expect_runs=4)
    rc = bb.main(['--fork', str(fork), '--out', str(tmp_path / 'd2'), '--private', str(tmp_path / 'nope.txt'), '--no-archive'])
    assert rc == 1 and 'not found' in capsys.readouterr().err and not (tmp_path / 'd2').exists()


def test_transcripts_drop_rate_limit_events(tmp_path, fork):
    keep = json.dumps({'type': 'assistant', 'note': 'rate_limit_event is only a word here'})
    usage = json.dumps({'type': 'rate_limit_event', 'rate_limit_info': {'unifiedWindows': {'seven_day': {'utilization': 0.5}}}})
    (fork / 'logs' / 'sessions' / 'alpha__mlp_xhigh.jsonl').write_text(f'{keep}\n{usage}\nnot json rate_limit_event\n{usage}\n')
    bb.build(fork, None, tmp_path / 'dist', CFG, PRIV, expect_runs=4)
    t = (tmp_path / 'dist' / 'corewsp-paper-v1' / 'runs' / 'alpha' / 'transcript.jsonl').read_text()
    assert t == f'{keep}\nnot json rate_limit_event\n'
    assert bb.drop_rate_limit_events('') == ''


def test_build_requires_expected_count(tmp_path, fork):
    with pytest.raises(bb.BundleError, match='expected 120'):
        bb.build(fork, None, tmp_path / 'dist', CFG, PRIV)       # default is the paper's 120 runs


def test_transcript_prefers_the_longer_copy(tmp_path, fork):
    other = tmp_path / 'markus'
    (other / 'logs' / 'sessions').mkdir(parents=True)
    long = json.dumps({'type': 'system', 'cwd': '/home/cd34/a'}) + '\n' + json.dumps({'type': 'result', 'pad': 'x' * 200}) + '\n'
    (other / 'logs' / 'sessions' / 'alpha__mlp_xhigh.jsonl').write_text(long)
    info = bb.build(fork, other, tmp_path / 'dist', CFG, PRIV, expect_runs=4)
    t = (tmp_path / 'dist' / 'corewsp-paper-v1' / 'runs' / 'alpha' / 'transcript.jsonl').read_text()
    assert t.count('\n') == 2 and '<home>/a' in t
    (d,) = info['transcript_differences']
    assert (d['key'], d['arm'], d['chosen']) == ('alpha', 'mlp_xhigh', 'markus') and set(d['sizes']) == {'fork', 'markus'}


def test_results_dir_and_archive(tmp_path, fork):
    pytest.importorskip('zstandard')
    res = tmp_path / 'res'
    res.mkdir()
    (res / 'paper_results.csv').write_text('task,split,method,test_auc,ms_per_1k,device,source\n')
    (res / 'expected_numbers.json').write_text('{}')
    info = bb.build(fork, None, tmp_path / 'dist', CFG, PRIV, expect_runs=4, results=res, archive=True)
    b = tmp_path / 'dist' / 'corewsp-paper-v1'
    assert (b / 'paper_results.csv').exists() and (b / 'expected_numbers.json').exists()
    assert Path(info['archive']).name == 'corewsp-paper-v1.tar.zst'
    import io

    import zstandard
    with open(info['archive'], 'rb') as f:
        raw = zstandard.ZstdDecompressor().stream_reader(f).read()
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        names = tar.getnames()
    assert 'corewsp-paper-v1/MANIFEST.json' in names and 'corewsp-paper-v1/paper_results.csv' in names
