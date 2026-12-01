"""Build the paper bundle `dist/corewsp-paper-v1/` (+ `.tar.zst`) from the original experiment checkout. Maintainer tool.

    python tools/build_bundle.py --fork /path/to/wsp-dt-hypothesis [--markus /path/to/second/checkout]
                                 [--results DIR] [--out dist] [--config configs/paper.yaml] [--private tools/scrub_private.txt]

Reads the 120 paper runs (30 TabArena binary tasks x splits 0, 1, 3, 4, see configs/paper.yaml) read-only from the
`--fork` checkout, scrubs every text file (tools/scrub.py: home paths, user names, cluster hosts, e-mail addresses,
keys; plus the maintainer's git-ignored private patterns, `--private`, required, format in
tools/scrub_private.example.txt), drops the `rate_limit_event` lines (account usage data) from the transcripts, copies the binary round artifacts unchanged, writes `MANIFEST.json` ({relative path: sha256}) and refuses to
finish when `scrub.scan` still finds anything. `--results DIR` adds `paper_results.csv` and `expected_numbers.json`
(from tools/export_paper_results.py) at the bundle top level. `--markus` is a second checkout whose split-0
transcripts are compared with the fork's; the longer copy wins and differences are reported.

Layout per run, `runs/<task_key>/`: arm.json, instructions.md (the paper text as rendered), rounds/round_RR/{program.py,
summary.json, oof.npy, network.npz}, rounds.jsonl, selection.json, final.json, NOTES.md, transcript.jsonl.
The archive needs the `zstandard` package (extra `maintainer`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrub

REPO = Path(__file__).resolve().parents[1]
EXPECTED_RUNS = 120
ROUND_FILES = ('program.py', 'summary.json', 'oof.npy', 'network.npz')
RESULTS_FILES = ('paper_results.csv', 'expected_numbers.json')


class BundleError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------- config

def _scalar(v):
    v = v.strip()
    if v.startswith('[') and v.endswith(']'):
        return [_scalar(x) for x in v[1:-1].split(',') if x.strip()]
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    return v.strip('\'"')


def load_config(path):
    """Parse configs/paper.yaml (a small YAML subset: scalars, inline lists, one-level maps, `- item` lists)."""
    cfg, key = {}, None
    for raw in Path(path).read_text().splitlines():
        line = raw.split(' #')[0].rstrip() if not raw.lstrip().startswith('#') else ''
        if not line.strip():
            continue
        if not line.startswith(' '):
            key, _, val = line.partition(':')
            if val.strip():
                cfg[key] = _scalar(val)
            else:
                cfg[key] = None
            continue
        body = line.strip()
        if body.startswith('- '):
            if cfg[key] is None:
                cfg[key] = []
            cfg[key].append(_scalar(body[2:]))
        else:
            k, _, v = body.partition(':')
            if cfg[key] is None:
                cfg[key] = {}
            cfg[key][_scalar(k)] = _scalar(v)
    return cfg


def expected_runs(cfg):
    """One spec per (task, split): `key` (task key), `arm`, `task`, `split`."""
    out = []
    for task in cfg['tasks']:
        for split in cfg['splits']:
            key = task if split == 0 else f'{task}_split{split}'
            out.append(SimpleNamespace(task=task, split=split, key=key, arm=cfg['arm_per_split'][split]))
    return out


# --------------------------------------------------------------------------------------------------- manifest

def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _files(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob('*') if p.is_file() and p.name != 'MANIFEST.json')


def write_manifest(bundle):
    """Write `MANIFEST.json` ({path: sha256}, every file but the manifest itself) and return the mapping."""
    bundle = Path(bundle)
    m = {rel: _sha256(bundle / rel) for rel in _files(bundle)}
    (bundle / 'MANIFEST.json').write_text(json.dumps(m, indent=1, sort_keys=True) + '\n')
    return m


def verify_manifest(bundle):
    """Problems found when re-checking `bundle` against its MANIFEST.json (empty list: all checksums match)."""
    bundle = Path(bundle)
    m = json.loads((bundle / 'MANIFEST.json').read_text())
    problems = []
    for rel, sha in m.items():
        p = bundle / rel
        if not p.is_file():
            problems.append(f'missing: {rel}')
        elif _sha256(p) != sha:
            problems.append(f'checksum mismatch: {rel}')
    problems += [f'not in manifest: {rel}' for rel in _files(bundle) if rel not in m]
    return problems


# ------------------------------------------------------------------------------------------------- collecting

def drop_rate_limit_events(text):
    """Transcript text without its `rate_limit_event` lines (account usage data); other lines are kept verbatim."""
    keep = []
    for line in text.splitlines(keepends=True):
        if '"rate_limit_event"' in line:
            try:
                if json.loads(line).get('type') == 'rate_limit_event':
                    continue
            except ValueError:
                pass
        keep.append(line)
    return ''.join(keep)


def _copy_text(src, dst, private, transcript=False):
    text = Path(src).read_text(encoding='utf-8')
    if transcript:
        text = drop_rate_limit_events(text)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(scrub.scrub_text(text, private), encoding='utf-8')


def _pick_transcript(spec, fork, other):
    """(path, difference-or-None): the fork's transcript, or the other checkout's if that one is longer."""
    name = f'{spec.key}__{spec.arm}.jsonl'
    cands = {'fork': Path(fork) / 'logs' / 'sessions' / name}
    if other is not None:
        cands['markus'] = Path(other) / 'logs' / 'sessions' / name
    cands = {k: p for k, p in cands.items() if p.is_file()}
    if not cands:
        raise BundleError(f'{spec.key}/{spec.arm}: no transcript (logs/sessions/{name})')
    sizes = {k: p.stat().st_size for k, p in cands.items()}
    chosen = max(sizes, key=lambda k: (sizes[k], k == 'fork'))
    diff = None
    if len(cands) == 2 and (sizes['fork'] != sizes['markus'] or _sha256(cands['fork']) != _sha256(cands['markus'])):
        diff = {'key': spec.key, 'arm': spec.arm, 'sizes': sizes, 'chosen': chosen}
    return cands[chosen], diff


def _collect_run(spec, fork, other, dst, private):
    fork = Path(fork)
    led = fork / 'ledger' / spec.key / spec.arm
    who = f'{spec.key}/{spec.arm}'
    need = {'arm.json': led / 'arm.json', 'rounds.jsonl': led / 'rounds.jsonl', 'selection': led / 'selection.json',
            'final': fork / 'results' / 'final' / f'{spec.key}__{spec.arm}.json',
            'instructions': fork / 'docs' / 'instructions' / f'{spec.key}__{spec.arm}.md',
            'NOTES.md': fork / 'programs' / spec.key / spec.arm / 'NOTES.md'}
    for what, p in need.items():
        if not p.is_file():
            raise BundleError(f'{who}: missing {what} ({p})')
    rounds = sorted(d for d in led.iterdir() if d.is_dir() and d.name.startswith('round_'))
    if not rounds:
        raise BundleError(f'{who}: no rounds under {led}')
    transcript, diff = _pick_transcript(spec, fork, other)
    dst.mkdir(parents=True)
    _copy_text(need['arm.json'], dst / 'arm.json', private)
    _copy_text(need['rounds.jsonl'], dst / 'rounds.jsonl', private)
    _copy_text(need['selection'], dst / 'selection.json', private)
    _copy_text(need['final'], dst / 'final.json', private)
    _copy_text(need['instructions'], dst / 'instructions.md', private)
    _copy_text(need['NOTES.md'], dst / 'NOTES.md', private)
    _copy_text(transcript, dst / 'transcript.jsonl', private, transcript=True)
    for rd in rounds:
        if not (rd / 'program.py').is_file():
            raise BundleError(f'{who}: {rd.name} has no program.py')
        for name in ROUND_FILES:
            src = rd / name
            if not src.is_file():
                continue
            if name.endswith(('.py', '.json')):
                _copy_text(src, dst / 'rounds' / rd.name / name, private)
            else:
                (dst / 'rounds' / rd.name).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst / 'rounds' / rd.name / name)
    return diff


_README = """# CoreWSP paper bundle (v1)

The 120 runs behind the paper: 30 TabArena-v0.1 binary tasks x splits 0, 1, 3, 4. An LLM agent ({model}, effort
{effort}) wrote every weight of a sparse ReLU network per task, with at most {max_rounds} rounds scored by 5-fold CV on
the development rows only; the lock rule picks the smallest network within {delta} AUC of the best round.

    runs/<task_key>/   arm.json, instructions.md, rounds/round_RR/{{program.py, summary.json, oof.npy, network.npz}},
                       rounds.jsonl, selection.json, final.json, NOTES.md, transcript.jsonl
    MANIFEST.json      {{path: sha256}} of every file
    LICENSE-DATA       CC-BY-4.0 (bundle and transcripts)

Task key: `<dataset>` for split 0 (arm `mlp_xhigh`), `<dataset>_split<N>` for splits 1, 3, 4 (arm `mlp`).
Transcripts are Claude Code stream-json sessions (`rate_limit_event` account-usage lines removed); home paths, user names, cluster host names and temp directories
were replaced by `<repo>`, `<home>`, `<user>`, `<node>`, `<tmp>`. No test rows are included.
"""


def build(fork, other, out, cfg, private, expect_runs=EXPECTED_RUNS, results=None, archive=False):
    """Build `<out>/<cfg name>/`; returns a dict of statistics. Raises BundleError on any missing artifact or scan hit.

    `private`: the rules from `scrub.load_private` (the maintainer's private patterns; required).
    """
    if not private:
        raise BundleError('no private scrub rules given (tools/scrub_private.txt)')
    specs = expected_runs(cfg)
    if len(specs) != expect_runs:
        raise BundleError(f'config lists {len(specs)} runs, expected {expect_runs}')
    out = Path(out)
    bundle = out / cfg['name']
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    diffs = [d for s in specs if (d := _collect_run(s, fork, other, bundle / 'runs' / s.key, private)) is not None]
    (bundle / 'README.md').write_text(_README.format(**{k: cfg[k] for k in ('model', 'effort', 'max_rounds', 'delta')}))
    shutil.copyfile(REPO / 'LICENSE-DATA', bundle / 'LICENSE-DATA')
    if results is not None:
        for name in RESULTS_FILES:
            if not (Path(results) / name).is_file():
                raise BundleError(f'--results {results}: missing {name}')
            _copy_text(Path(results) / name, bundle / name, private)
    findings = scrub.scan(bundle, private)
    if findings:
        raise BundleError(f'scan: {len(findings)} findings after scrubbing, first:\n  ' + '\n  '.join(findings[:20]))
    manifest = write_manifest(bundle)
    info = {'bundle': str(bundle), 'runs': len(specs), 'files': len(manifest), 'scan_findings': 0,
            'bytes': sum((bundle / r).stat().st_size for r in manifest), 'transcript_differences': diffs}
    if archive:
        info['archive'] = str(make_archive(bundle))
    return info


def make_archive(bundle):
    """`<bundle>.tar.zst` next to the bundle directory (deterministic: sorted, zero mtime/owner)."""
    import zstandard
    bundle = Path(bundle)
    dst = bundle.with_name(bundle.name + '.tar.zst')

    def norm(ti):
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ''
        ti.mtime = 0
        ti.mode = 0o755 if ti.isdir() else 0o644
        return ti

    with (open(dst, 'wb') as f, zstandard.ZstdCompressor(level=19, threads=-1).stream_writer(f) as z,
          tarfile.open(fileobj=z, mode='w|', format=tarfile.PAX_FORMAT) as tar):
        tar.add(bundle, arcname=bundle.name, recursive=False, filter=norm)
        for rel in sorted(_files(bundle) + ['MANIFEST.json']):
            tar.add(bundle / rel, arcname=f'{bundle.name}/{rel}', recursive=False, filter=norm)
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--fork', required=True, help='original experiment checkout (read-only)')
    ap.add_argument('--markus', help='second checkout; its split-0 transcripts are compared with the fork\'s')
    ap.add_argument('--results', help='dir with paper_results.csv and expected_numbers.json (tools/export_paper_results.py)')
    ap.add_argument('--out', default=str(REPO / 'dist'))
    ap.add_argument('--config', default=str(REPO / 'configs' / 'paper.yaml'))
    ap.add_argument('--private', default=str(scrub.DEFAULT_PRIVATE),
                    help='maintainer-private scrub rules (git-ignored; format: tools/scrub_private.example.txt)')
    ap.add_argument('--no-archive', action='store_true')
    a = ap.parse_args(argv)
    try:
        private = scrub.load_private(a.private)
        info = build(a.fork, a.markus, a.out, load_config(a.config), private, results=a.results, archive=not a.no_archive)
    except (BundleError, scrub.PrivateRulesError) as e:
        print(f'build failed: {e}', file=sys.stderr)
        return 1
    print(json.dumps(info, indent=1))
    print(f"{info['runs']} runs, {info['files']} files, {info['bytes'] / 1e6:.1f} MB, scan: {info['scan_findings']} findings")
    return 0


if __name__ == '__main__':
    sys.exit(main())
