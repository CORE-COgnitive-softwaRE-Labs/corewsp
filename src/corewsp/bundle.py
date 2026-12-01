"""`corewsp fetch`: download (or take a local copy of) the paper bundle, extract it safely and verify every file.

    corewsp fetch                                   # the v1.0.0 release asset -> dist/corewsp-paper-v1/
    corewsp fetch --from corewsp-paper-v1.tar.zst   # a local tarball
    corewsp fetch --sha256 <hex>                    # also check the archive's own checksum

Integrity: every file is checked against the bundle's own MANIFEST.json. Authenticity: only the archive's sha256
(`--sha256`, or `RELEASE_SHA256` once pinned at release for the default URL) ties the archive to the release.
The archive and its MANIFEST.json are untrusted: members that are absolute, contain `..`, or are links or devices
are refused (an explicit check, plus tarfile's 'data' filter where Python has it, else a manual extraction of
regular files and directories only); manifest paths are held to the same rule; archives
that decompress to more than 2 GiB are refused. The bundle
is extracted into a temporary directory next to the destination, every file is checked against MANIFEST.json
({relative path: sha256}, every file but the manifest itself, nothing extra) and only then moved into place.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

NAME = 'corewsp-paper-v1'
DEFAULT_URL = ('https://github.com/CORE-COgnitive-softwaRE-Labs/corewsp/releases/download/v1.0.0/'
               f'{NAME}.tar.zst')


# sha256 of the release asset at DEFAULT_URL, published in the release notes and pinned here at release time;
# when set, a download from DEFAULT_URL must match it (authenticity). MANIFEST.json only checks integrity.
RELEASE_SHA256: str | None = "c88f7d470a47888b3d4f318b7a09fdca36116efccf12e814ddac956fdadb9d67"
# 2 GiB: refuse archives that decompress to more (the v1 bundle: 353 MB archive, about 0.69 GB extracted)
MAX_EXTRACT_BYTES = 2 << 30


class BundleError(RuntimeError):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _safe_rel(rel: str, what: str) -> PurePosixPath:
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or '\\' in rel or any(part in ('..', '') for part in rel.split('/')) \
            or (p.parts and ':' in p.parts[0]):
        raise BundleError(f'unsafe {what} path {rel!r} (absolute or containing ..)')
    return p


def _decompressed(src: Path, tmp: Path) -> Path:
    """The plain tar of a .tar.zst (or the file itself when it is not zstd-compressed)."""
    with open(src, 'rb') as f:
        magic = f.read(4)
    if magic != b'\x28\xb5\x2f\xfd':
        return src
    out = tmp / 'bundle.tar'
    try:
        from compression import zstd  # Python 3.14+

        def reader(fi):
            return zstd.ZstdFile(fi, 'rb')
    except ImportError:
        try:
            import zstandard
        except ImportError as e:
            raise BundleError('the bundle is zstd-compressed: pip install "corewsp[paper]" (zstandard)') from e

        def reader(fi):
            return zstandard.ZstdDecompressor().stream_reader(fi)
    total = 0
    with open(src, 'rb') as fi, reader(fi) as zi, open(out, 'wb') as fo:
        while chunk := zi.read(1 << 20):
            total += len(chunk)
            if total > MAX_EXTRACT_BYTES:
                raise BundleError(f'archive decompresses to more than {MAX_EXTRACT_BYTES} bytes; refused')
            fo.write(chunk)
    return out


def _check_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = tar.getmembers()
    if sum(m.size for m in members) > MAX_EXTRACT_BYTES:
        raise BundleError(f'archive members total more than {MAX_EXTRACT_BYTES} bytes; refused')
    for m in members:
        _safe_rel(m.name.rstrip('/'), 'archive member')
        if not (m.isfile() or m.isdir()):
            raise BundleError(f'archive member {m.name!r} is a link or special file; refused')
        if PurePosixPath(m.name).parts[0] != NAME:
            raise BundleError(f'archive member {m.name!r} is outside {NAME}/')
    return members


def _extract(tar: tarfile.TarFile, members: list[tarfile.TarInfo], out: Path) -> None:
    """Extract members already validated by `_check_members` (regular files and directories under NAME/ only).
    Uses tarfile's 'data' filter where it exists (Python >= 3.11.4); older interpreters get a manual extraction that
    writes only directories and regular-file contents (no links, devices, owners or permission bits)."""
    if hasattr(tarfile, 'data_filter'):
        try:
            tar.extractall(out, members=members, filter='data')
        except tarfile.FilterError as e:
            raise BundleError(f'unsafe archive member refused: {e}') from e
        return
    root = out.resolve()
    for m in members:
        if not (m.isfile() or m.isdir()):       # _check_members already refuses these; never extract them
            raise BundleError(f'archive member {m.name!r} is a link or special file; refused')
        p = (out / _safe_rel(m.name.rstrip('/'), 'archive member')).resolve()
        if root not in p.parents:
            raise BundleError(f'archive member {m.name!r} escapes the destination; refused')
        if m.isdir():
            p.mkdir(parents=True, exist_ok=True)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        src = tar.extractfile(m)
        with src, open(p, 'xb') as f:
            shutil.copyfileobj(src, f, 1 << 20)


def verify(bundle) -> list[str]:
    """Problems of `bundle` against its MANIFEST.json (empty: every checksum matches, nothing missing or extra)."""
    bundle = Path(bundle)
    mf = bundle / 'MANIFEST.json'
    if not mf.is_file():
        return ['MANIFEST.json missing']
    try:
        m = json.loads(mf.read_text())
    except ValueError as e:
        return [f'MANIFEST.json unreadable: {e}']
    if not isinstance(m, dict):
        return ['MANIFEST.json is not a {path: sha256} map']
    problems = []
    for rel, sha in m.items():
        try:
            _safe_rel(rel, 'manifest')
        except BundleError as e:
            problems.append(str(e))
            continue
        p = bundle / rel
        if p.is_symlink() or not p.is_file():
            problems.append(f'missing: {rel}')
        elif sha256_file(p) != sha:
            problems.append(f'checksum mismatch: {rel}')
    have = {p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file() or p.is_symlink()}
    have.discard('MANIFEST.json')
    problems += [f'not in manifest: {rel}' for rel in sorted(have - set(m))]
    return problems


def download(url: str, dst: Path) -> Path:
    print(f'downloading {url}', flush=True)
    tmp = dst.with_name(dst.name + '.part')
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, 'wb') as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise BundleError(f'download of {url} failed: {e}. If the repository is private, download the release '
                          'asset with `gh release download v1.0.0 -R CORE-COgnitive-softwaRE-Labs/corewsp` and pass '
                          '--from <tarball>') from e
    tmp.replace(dst)
    return dst


def fetch(dest='dist', url: str | None = DEFAULT_URL, src=None, sha256: str | None = None) -> Path:
    """Place the verified bundle at `dest/corewsp-paper-v1` and return that path. `src`: a local tarball instead of
    downloading `url`; `sha256`: the archive's expected checksum. An existing bundle that verifies is kept."""
    dest = Path(dest)
    target = dest / NAME
    if target.exists():
        problems = verify(target)
        if not problems:
            print(f'{target}: already present, all checksums match')
            return target
        raise BundleError(f'{target} exists but does not verify ({len(problems)} problems, first: {problems[0]}); '
                          'move it away and fetch again')
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fetch-', dir=dest) as tmp:
        tmp = Path(tmp)
        archive = Path(src) if src else download(url, tmp / f'{NAME}.tar.zst')
        if not archive.is_file():
            raise BundleError(f'{archive}: no such file')
        if not sha256 and not src and url == DEFAULT_URL and RELEASE_SHA256:
            sha256 = RELEASE_SHA256
        if sha256:
            got = sha256_file(archive)
            if got != sha256.lower():
                raise BundleError(f'archive sha256 {got} != expected {sha256}; refused')
        tar_path = _decompressed(archive, tmp)
        out = tmp / 'x'
        out.mkdir()
        try:
            with tarfile.open(tar_path, 'r:') as tar:
                members = _check_members(tar)
                _extract(tar, members, out)
        except tarfile.TarError as e:
            raise BundleError(f'{archive}: not a readable tar archive ({e})') from e
        problems = verify(out / NAME)
        if problems:
            raise BundleError(f'bundle does not verify against MANIFEST.json ({len(problems)} problems): '
                              + '; '.join(problems[:10]))
        (out / NAME).rename(target)
    n = len(json.loads((target / 'MANIFEST.json').read_text()))
    print(f'{target}: {n} files, all checksums match')
    return target
