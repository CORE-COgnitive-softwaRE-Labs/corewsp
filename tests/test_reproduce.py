"""LLM-free reproduction: Table 1 and its check on a 3-task mini bundle, rescoring a locked network, and `fetch`
(checksums, untrusted archives)."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corewsp import bundle as bd
from corewsp import network, reproduce
from corewsp.rounds import auc

SPLITS = (0, 1, 3, 4)
WSP = {'A': [0.80, 0.82, 0.81, 0.83], 'B': [0.70] * 4, 'C': [0.90] * 4}
CAT = {'A': [0.80] * 4, 'B': [0.72] * 4, 'C': [0.90] * 4}
CAT_MS = {'A': 2.0, 'B': 4.0, 'C': 10.0}
HF = {'A': [0.75] * 4, 'B': [0.65] * 4}          # HyperFast fails on task C
HF_MS = {'A': 100.0, 'B': 200.0}


def _key(t, s):
    return t if s == 0 else f'{t}_split{s}'


def _toy_expected():
    """The paper-side numbers of the toy, worked out by hand."""
    return {
        'paper_tasklevel': {
            'median_auc': {'wsp': 0.815, 'cat': 0.80},
            'median_ms': {'wsp': 1.0, 'cat': 4.0},
            'speedup': {'cat': {'median': 4.0}},
            'hyperfast': {'hf_generated': {'median_auc': 0.70, 'median_ms': 150.0, 'speedup': 150.0, 'n_tasks': 2}},
        },
        'paper_tests': {
            # per-task diffs A +0.015, B -0.02, C 0 -> 1 / 1 / 1, median 0
            'cat': {'wins_tasks': 1, 'ties_tasks': 1, 'losses_tasks': 1, 'median_task_diff': 0.0, 'ci95': None},
            # A +0.065, B +0.05 -> 2 / 0 / 0, median 0.0575
            'hf_generated': {'wins_tasks': 2, 'ties_tasks': 0, 'losses_tasks': 0, 'median_task_diff': 0.0575,
                             'ci95': None},
        },
        'methods': {'wsp': {'name': 'CoreWSP'}, 'cat': {'name': 'CatBoost'}, 'hf_generated': {'name': 'HyperFast'}},
        'expected': {'single': {}, 'bagged': {}},
    }


def make_mini_bundle(root):
    rows = []
    for t in 'ABC':
        for i, s in enumerate(SPLITS):
            rows.append((t, s, 'wsp', WSP[t][i], 1.0))
            rows.append((t, s, 'cat', CAT[t][i], CAT_MS[t]))
            if t in HF:
                rows.append((t, s, 'hf_generated', HF[t][i], HF_MS[t]))
    df = pd.DataFrame(rows, columns=['task', 'split', 'method', 'test_auc', 'ms_per_1k'])
    df['device'], df['source'] = 'cpu', 'toy'
    root.mkdir(parents=True, exist_ok=True)
    df.to_csv(root / 'paper_results.csv', index=False, float_format='%.17g')
    exp = _toy_expected()
    # the CIs are whatever the paper's bootstrap gives on these per-task differences
    for k, per in (('cat', [0.015, -0.02, 0.0]), ('hf_generated', [0.065, 0.05])):
        rng = np.random.default_rng(0)
        bm = [np.median(rng.choice(np.array(per), len(per))) for _ in range(10_000)]
        exp['paper_tests'][k]['ci95'] = [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))]
    (root / 'expected_numbers.json').write_text(json.dumps(exp))
    for t in 'ABC':
        for i, s in enumerate(SPLITS):
            d = root / 'runs' / _key(t, s)
            d.mkdir(parents=True)
            fld = 'test_score' if s == 0 else 'test_auc'
            (d / 'final.json').write_text(json.dumps({'task': t, fld: WSP[t][i]}))
            (d / 'selection.json').write_text(json.dumps({'selected_round': 1}))
    return root


def test_table1_minibundle(tmp_path):
    b = make_mini_bundle(tmp_path / 'b')
    out = tmp_path / 'results'
    tab = reproduce.table1(b, rescore=False, out=out).set_index('key')
    assert list(tab.index) == ['cat', 'wsp', 'hf_generated']          # paper order; methods absent are skipped
    assert tab.loc['wsp', 'median_auc'] == pytest.approx(0.815)
    assert tab.loc['cat', 'median_auc'] == pytest.approx(0.80)
    assert (tab.loc['cat', 'wins'], tab.loc['cat', 'ties'], tab.loc['cat', 'losses']) == (1, 1, 1)
    assert tab.loc['cat', 'median_diff'] == pytest.approx(0.0, abs=1e-12)
    assert tab.loc['cat', 'median_ms'] == pytest.approx(4.0)
    assert tab.loc['cat', 'speedup'] == pytest.approx(4.0)
    assert tab.loc['hf_generated', 'n_tasks'] == 2
    assert (tab.loc['hf_generated', 'wins'], tab.loc['hf_generated', 'losses']) == (2, 0)
    assert tab.loc['hf_generated', 'median_diff'] == pytest.approx(0.0575)
    assert tab.loc['hf_generated', 'speedup'] == pytest.approx(150.0)
    for f in ('table1.md', 'table1.csv', 'check.md'):
        assert (out / f).is_file()
    md = (out / 'table1.md').read_text()
    assert 'CatBoost' in md and '1 / 1 / 1' in md and '0.815' in md
    check = (out / 'check.md').read_text()
    ok, near, roundoff, bad = reproduce.check_counts(out)
    # every number of the three toy methods matches; the 12 Table 1 rows absent from the toy are each one ✗
    missing = [ln for ln in check.splitlines() if 'missing from paper_results.csv' in ln]
    assert ok >= 15 and near == roundoff == 0 and bad == len(missing) == 12
    assert all('✗' in ln for ln in missing) and '`pfn`' in '\n'.join(missing)
    assert f'{ok} ✓ match, 0 ≈ near-tie, 0 ≈ roundoff, 12 ✗ differ' in check
    assert 'final.json' in check and '✓ all 12 agree' in check
    assert f'bundle: `{b}`' in check and 'COREWSP_PINNED' in check and 'numpy' in check


def test_check_flags_mismatch(tmp_path):
    b = make_mini_bundle(tmp_path / 'b')
    exp = json.loads((b / 'expected_numbers.json').read_text())
    exp['paper_tasklevel']['median_auc']['cat'] = 0.801
    exp['paper_tests']['cat']['wins_tasks'] = 2
    (b / 'expected_numbers.json').write_text(json.dumps(exp))
    out = tmp_path / 'results'
    reproduce.table1(b, rescore=False, out=out)
    check = (out / 'check.md').read_text()
    bad = [ln for ln in check.splitlines() if '✗' in ln and ln.startswith('|') and 'missing' not in ln]
    assert reproduce.check_counts(out)[3] == 2 + 12
    assert len(bad) == 2 and all('cat' in ln or 'CatBoost' in ln for ln in bad)
    assert reproduce.main_check_failed(out)
    # a CoreWSP AUC in a run's final.json that disagrees with paper_results.csv is flagged too
    f = b / 'runs' / 'B_split3' / 'final.json'
    f.write_text(json.dumps({'task': 'B', 'test_auc': 0.7001}))
    reproduce.table1(b, rescore=False, out=out)
    assert any('B_split3' in ln and '✗' in ln for ln in (out / 'check.md').read_text().splitlines())


def _toy_net():
    return {'pre': [{'kind': 'num', 'col': 'x', 'fill': 0.0}],
            'layers': [{'W': np.array([[1.0], [-1.0]]), 'b': np.array([0.0, 0.5])},
                       {'W': np.array([[2.0, -1.0]]), 'b': np.array([0.1])}]}


def test_rescore_unit_matches_final(tmp_path):
    rng = np.random.default_rng(3)
    X = pd.DataFrame({'x': rng.normal(size=200)})
    y = (X.x + rng.normal(size=200) > 0).astype(np.int8).to_numpy()
    d = tmp_path / 'runs' / 'T_split1'
    (d / 'rounds' / 'round_02').mkdir(parents=True)
    net = _toy_net()
    network.to_npz(net, d / 'rounds' / 'round_02' / 'network.npz')
    (d / 'selection.json').write_text(json.dumps({'selected_round': 2}))
    want = auc(y, network.forward(net, X))
    (d / 'final.json').write_text(json.dumps({'test_auc': want}))
    r = reproduce.rescore_unit(d, X, y)
    assert r['ok'] and r['abs_diff'] <= 1e-9 and r['round'] == 2
    (d / 'final.json').write_text(json.dumps({'test_auc': want + 1e-7}))
    r = reproduce.rescore_unit(d, X, y)                   # no near ties among these logits, but tiny: roundoff
    assert not r['ok'] and r['status'] == 'roundoff' and 'per layer' in r['note']
    assert len(json.loads(r['max_preact_per_layer'])) == 2
    (d / 'final.json').write_text(json.dumps({'test_auc': want + 1e-5}))
    assert reproduce.rescore_unit(d, X, y)['status'] == 'differ'


def test_rescore_near_tie_status(tmp_path):
    # identical inputs -> exactly tied logits; final.json records one tie-breaking order, the rescore another
    X = pd.DataFrame({'x': [0.0, 0.0, 1.0, -1.0]})
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    d = tmp_path / 'runs' / 'T'
    (d / 'rounds' / 'round_01').mkdir(parents=True)
    network.to_npz(_toy_net(), d / 'rounds' / 'round_01' / 'network.npz')
    (d / 'selection.json').write_text(json.dumps({'selected_round': 1}))
    (d / 'final.json').write_text(json.dumps({'test_auc': 1.0}))          # the tied pair ordered correctly
    r = reproduce.rescore_unit(d, X, y)
    assert r['rescored_auc'] == 0.875 and not r['ok'] and r['status'] == 'near-tie'
    (d / 'final.json').write_text(json.dumps({'test_auc': 0.5}))          # outside every tie ordering
    assert reproduce.rescore_unit(d, X, y)['status'] == 'differ'


# ------------------------------------------------------------------------------------------------- fetch

def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _tarball(path, files, manifest=None, extra=()):
    """A .tar.zst holding corewsp-paper-v1/{files} and MANIFEST.json (default: the true checksums); a plain .tar
    when zstandard is not installed (fetch accepts both)."""
    manifest = {k: _sha(v) for k, v in files.items()} if manifest is None else manifest
    files = dict(files, **{'MANIFEST.json': json.dumps(manifest).encode()})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.PAX_FORMAT) as tar:
        for rel, data in files.items():
            ti = tarfile.TarInfo(f'corewsp-paper-v1/{rel}')
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
        for ti, data in extra:
            tar.addfile(ti, io.BytesIO(data) if data is not None else None)
    try:
        import zstandard
        path.write_bytes(zstandard.ZstdCompressor().compress(buf.getvalue()))
    except ImportError:
        path.write_bytes(buf.getvalue())
    return path


FILES = {'README.md': b'bundle', 'runs/A/final.json': b'{"test_auc": 0.8}'}


def test_fetch_from_local_tarball(tmp_path):
    tb = _tarball(tmp_path / 'b.tar.zst', FILES)
    out = bd.fetch(tmp_path / 'dist', src=tb, sha256=_sha(tb.read_bytes()))
    assert out == tmp_path / 'dist' / 'corewsp-paper-v1'
    assert (out / 'runs' / 'A' / 'final.json').read_bytes() == FILES['runs/A/final.json']
    assert bd.fetch(tmp_path / 'dist', src=tb) == out          # already there and verified: nothing to do


def test_fetch_refuses_checksum_mismatch(tmp_path):
    tb = _tarball(tmp_path / 'b.tar.zst', FILES, manifest={'README.md': _sha(b'other'),
                                                           'runs/A/final.json': _sha(FILES['runs/A/final.json'])})
    with pytest.raises(bd.BundleError, match='README.md'):
        bd.fetch(tmp_path / 'dist', src=tb)
    assert not (tmp_path / 'dist' / 'corewsp-paper-v1').exists()
    good = _tarball(tmp_path / 'g.tar.zst', FILES)
    with pytest.raises(bd.BundleError, match='sha256'):
        bd.fetch(tmp_path / 'dist2', src=good, sha256='0' * 64)


def test_fetch_refuses_traversal_member(tmp_path):
    evil = tarfile.TarInfo('corewsp-paper-v1/../../evil.txt')
    evil.size = 4
    tb = _tarball(tmp_path / 'b.tar.zst', FILES, extra=[(evil, b'evil')])
    with pytest.raises(bd.BundleError):
        bd.fetch(tmp_path / 'dist', src=tb)
    assert not (tmp_path / 'evil.txt').exists() and not (tmp_path.parent / 'evil.txt').exists()
    link = tarfile.TarInfo('corewsp-paper-v1/runs/link')
    link.type, link.linkname = tarfile.SYMTYPE, '/etc/passwd'
    tb = _tarball(tmp_path / 'c.tar.zst', FILES, extra=[(link, None)])
    with pytest.raises(bd.BundleError):
        bd.fetch(tmp_path / 'dist3', src=tb)


def test_fetch_without_tarfile_data_filter(tmp_path, monkeypatch):
    """Python 3.11.0-3.11.3 have no tarfile 'data' filter: fetch extracts regular files and directories by hand."""
    monkeypatch.delattr(tarfile, 'data_filter', raising=False)
    calls = []
    monkeypatch.setattr(tarfile.TarFile, 'extractall', lambda *a, **k: calls.append(k))
    tb = _tarball(tmp_path / 'b.tar.zst', FILES)
    out = bd.fetch(tmp_path / 'dist', src=tb)
    assert not calls                                            # never the unfiltered extractall
    assert (out / 'runs' / 'A' / 'final.json').read_bytes() == FILES['runs/A/final.json']
    evil = tarfile.TarInfo('corewsp-paper-v1/../../evil.txt')
    evil.size = 4
    with pytest.raises(bd.BundleError):
        bd.fetch(tmp_path / 'd2', src=_tarball(tmp_path / 'c.tar.zst', FILES, extra=[(evil, b'evil')]))
    assert not (tmp_path / 'evil.txt').exists() and not (tmp_path.parent / 'evil.txt').exists()
    for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.FIFOTYPE):
        ti = tarfile.TarInfo('corewsp-paper-v1/runs/x')
        ti.type, ti.linkname = kind, '/etc/passwd'
        with pytest.raises(bd.BundleError, match='link or special'):
            bd.fetch(tmp_path / f'd{kind!r}', src=_tarball(tmp_path / 'e.tar.zst', FILES, extra=[(ti, None)]))
        # the manual extraction refuses them even when handed a member list that skipped _check_members
        dst = tmp_path / 'raw'
        dst.mkdir(exist_ok=True)
        with pytest.raises(bd.BundleError, match='link or special'):
            bd._extract(None, [ti], dst)
    assert not list((tmp_path / 'raw').iterdir())


def test_release_sha256_is_pinned():
    assert bd.RELEASE_SHA256 and len(bd.RELEASE_SHA256) == 64 and int(bd.RELEASE_SHA256, 16) >= 0


def test_fetch_refuses_manifest_path_with_dotdot(tmp_path):
    m = {k: _sha(v) for k, v in FILES.items()} | {'../outside.txt': _sha(b'x')}
    tb = _tarball(tmp_path / 'b.tar.zst', FILES, manifest=m)
    with pytest.raises(bd.BundleError, match=r'\.\.'):
        bd.fetch(tmp_path / 'dist', src=tb)
    m = {k: _sha(v) for k, v in FILES.items()} | {'/etc/passwd': _sha(b'x')}
    tb = _tarball(tmp_path / 'c.tar.zst', FILES, manifest=m)
    with pytest.raises(bd.BundleError):
        bd.fetch(tmp_path / 'dist2', src=tb)


def test_near_tie_range_brackets_tie_orderings():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.5, 0.5 + 1e-14, 0.9, 0.1])
    lo, hi = reproduce.near_tie_range(y, s)
    # pairs: (0.5 vs 0.5+1e-14) ambiguous; 0.9 beats both negatives, 0.5 beats 0.1
    assert (lo, hi) == (0.75, 1.0)
    assert auc(y, s) == 0.75 and lo <= auc(y, s[::-1][::-1]) <= hi


def test_fetch_error_names_an_extra_with_zstandard():
    import re
    import tomllib
    root = Path(__file__).resolve().parents[1]
    extras = tomllib.loads((root / 'pyproject.toml').read_text())['project']['optional-dependencies']
    named = re.findall(r'corewsp\[(\w+)\]', (root / 'src' / 'corewsp' / 'bundle.py').read_text())
    assert named and all(any(d.startswith('zstandard') for d in extras[x]) for x in named)


def test_as_reported_rows_are_not_failures(tmp_path):
    b = make_mini_bundle(tmp_path / 'b')
    exp = json.loads((b / 'expected_numbers.json').read_text())
    exp['as_reported'] = {'pfn': {'view': 'single', 'median_auc': 0.85, 'median_ms': 292.0}}
    (b / 'expected_numbers.json').write_text(json.dumps(exp))
    out = tmp_path / 'r'
    reproduce.table1(b, out=out)
    check = (out / 'check.md').read_text()
    assert any('`pfn`' in ln and ln.rstrip().endswith('as reported |') for ln in check.splitlines())
    assert reproduce.check_counts(out)[3] == 11 and '1 as reported' in check


def test_check_md_is_one_invocation(tmp_path):
    b = make_mini_bundle(tmp_path / 'b')
    out = tmp_path / 'r'
    assert reproduce.reproduce('table1', b, out=out) == 1          # the 12 missing toy rows
    (out / '.check').mkdir()
    (out / '.check' / 'rescore.md').write_text('## stale section of an old version ✗')
    reproduce.reproduce('figure1', b, out=out)
    check = (out / 'check.md').read_text()
    assert '## Figure 1' in check and '## Table 1' not in check and 'stale' not in check
    assert not (out / '.check').exists()
    assert '- command: `corewsp reproduce figure1`' in check
    meta = reproduce.read_check(out)['meta']
    assert meta['bundle'] == str(b) and 'numpy' in meta and 'pinned' in meta


def test_figure_check_flags_missing_points_and_reads_the_front(tmp_path):
    b = make_mini_bundle(tmp_path / 'b')
    exp = json.loads((b / 'expected_numbers.json').read_text())
    exp['expected'] = {'single': {'wsp': {'median_auc': 0.815, 'median_ms': 1.0, 'pareto': True},
                                  'cat': {'median_auc': 0.80, 'median_ms': 4.0, 'pareto': False},
                                  'hf_generated': {'median_auc': 0.70, 'median_ms': 150.0, 'pareto': False},
                                  'rf': {'median_auc': 0.82, 'median_ms': 14.5, 'pareto': False}},
                       'bagged': {}}
    (b / 'expected_numbers.json').write_text(json.dumps(exp))
    out = tmp_path / 'r'
    reproduce.figure1(b, out=out, draw=False)
    lines = (out / 'check.md').read_text().splitlines()
    row = {ln.split('|')[1].strip(): ln for ln in lines if ln.startswith('| ')}
    assert row['CoreWSP'].rstrip().endswith('✓ |') and row['CatBoost'].rstrip().endswith('✓ |')
    assert 'missing from paper_results.csv' in row['Random forest'] and '✗' in row['Random forest']
    assert '✗' in row['RealMLP']                                   # in the figure, absent from the toy results
    assert any(ln.startswith('Pareto front') and ln.endswith('✓') for ln in lines)
    for e in exp['expected']['single'].values():
        e.pop('pareto')
    (b / 'expected_numbers.json').write_text(json.dumps(exp))
    reproduce.figure1(b, out=out, draw=False)
    assert any('front is not recorded' in ln and '✗' in ln for ln in (out / 'check.md').read_text().splitlines())


def _scoring_bundle(tmp_path, final_delta=0.0, tied=False):
    """bundle/runs/credit-g_split1 with the toy network, and its test rows in a data dir (no OpenML)."""
    rng = np.random.default_rng(5)
    X = pd.DataFrame({'x': [0.0, 0.0, 1.0, -1.0] if tied else rng.normal(size=300)})
    y = (np.array([1, 0, 1, 0]) if tied else (X.x + rng.normal(size=300) > 0)).astype(np.int8)
    y = np.asarray(y)
    run = tmp_path / 'bundle' / 'runs' / 'credit-g_split1'
    (run / 'rounds' / 'round_01').mkdir(parents=True)
    network.to_npz(_toy_net(), run / 'rounds' / 'round_01' / 'network.npz')
    (run / 'selection.json').write_text(json.dumps({'selected_round': 1}))
    want = 1.0 if tied else auc(y, network.forward(_toy_net(), X)) + final_delta
    (run / 'final.json').write_text(json.dumps({'test_auc': want}))
    t = tmp_path / 'data' / 'test' / 'credit-g_split1'
    t.mkdir(parents=True)
    X.to_parquet(t / 'X.parquet')
    np.save(t / 'y.npy', y)
    return tmp_path / 'bundle', tmp_path / 'data'


@pytest.mark.parametrize('case,code', [('match', 0), ('near-tie', 0), ('differ', 1)])
def test_score_locked_script_retime(tmp_path, case, code):
    import subprocess
    import sys
    b, data = _scoring_bundle(tmp_path, final_delta=0.01 if case == 'differ' else 0.0, tied=case == 'near-tie')
    script = Path(__file__).resolve().parents[1] / 'experiments' / 'score_locked.py'
    p = subprocess.run([sys.executable, str(script), '--task', 'credit-g', '--split', '1', '--bundle', str(b),
                        '--data-dir', str(data), '--retime'], capture_output=True, text=True, check=False)
    assert p.returncode == code, p.stderr
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r['status'] == case and r['ms_per_1k_this_machine'] > 0
    assert r['max_abs_logit_diff_fast_vs_reference'] <= 1e-12


def test_retime_reports_unit_errors(tmp_path):
    b, data = _scoring_bundle(tmp_path)
    (b / 'runs' / 'credit-g_split3').mkdir()          # no network, no test rows: an error for this unit only
    (b / 'runs' / 'credit-g_split3' / 'selection.json').write_text(json.dumps({'selected_round': 1}))
    t = data / 'test' / 'credit-g_split3'
    t.mkdir(parents=True)
    pd.DataFrame({'x': [0.0]}).to_parquet(t / 'X.parquet')
    np.save(t / 'y.npy', np.array([1], dtype=np.int8))
    out = tmp_path / 'r'
    r = reproduce.retime_all(b, out=out, data_dir=data, tasks=['credit-g'])
    assert list(r.key) == ['credit-g_split1']
    check = (out / 'check.md').read_text()
    assert 'credit-g_split3' in check and 'could not be timed' in check and reproduce.check_counts(out)[3] == 1


def test_fetch_size_cap_and_release_sha(tmp_path, monkeypatch):
    tb = _tarball(tmp_path / 'b.tar.zst', FILES)
    monkeypatch.setattr(bd, 'MAX_EXTRACT_BYTES', 10)
    with pytest.raises(bd.BundleError, match='more than'):
        bd.fetch(tmp_path / 'dist', src=tb)
    monkeypatch.setattr(bd, 'MAX_EXTRACT_BYTES', 2 << 30)
    # the pinned release checksum applies to downloads of the default URL
    monkeypatch.setattr(bd, 'RELEASE_SHA256', '0' * 64)
    monkeypatch.setattr(bd, 'download', lambda url, dst: dst.write_bytes(tb.read_bytes()) and dst)
    with pytest.raises(bd.BundleError, match='sha256'):
        bd.fetch(tmp_path / 'dist2')
    monkeypatch.setattr(bd, 'RELEASE_SHA256', _sha(tb.read_bytes()))
    assert (bd.fetch(tmp_path / 'dist3') / 'README.md').read_bytes() == b'bundle'


def test_rerun_reads_the_paper_config(tmp_path):
    cfg = reproduce.paper_config()
    assert cfg == {'model': 'claude-opus-5-5', 'effort': 'xhigh', 'budget': 20}
    f = tmp_path / 'p.yaml'
    f.write_text('model: m-1  # note\neffort: high\nmax_rounds: 7\ntasks:\n  - a\n')
    assert reproduce.paper_config(f) == {'model': 'm-1', 'effort': 'high', 'budget': 7}
    f.write_text('model: m-1\n')
    with pytest.raises(SystemExit, match='missing'):
        reproduce.paper_config(f)


def test_check_metadata_has_no_home_paths(tmp_path, monkeypatch):
    (tmp_path / 'home').mkdir()
    (tmp_path / 'repo').mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path / 'home'))
    monkeypatch.chdir(tmp_path / 'repo')
    text = f'--data-dir {tmp_path}/home/data --out {tmp_path}/repo/r'
    assert reproduce._private_free(text) == '--data-dir ~/data --out ./r'
