"""Scrubbing and scanning of the paper bundle (maintainer tool).

The paper runs were produced on several accounts of one cluster; the transcripts, notes and rendered instructions
contain home paths, user names, cluster host names and temp directories. `scrub_text` rewrites them to neutral
placeholders; `scan` reports every private-looking string that is left, and the bundle build fails on any hit.

Generic rules (in this file):
    <repo>/...      any /home/<user>/.../wsp-dt-hypothesis
    <home>/...      any other /home/<user>/...
    <tmp>/...       /tmp/claude-<uid>/..., /tmp/cc-socks-<uid>/...
    <email>         e-mail addresses
    <redacted-key>  API-key-looking strings (sk-ant-..., sk-..., ghp_..., gho_...)
Private rules (the maintainer's git-ignored `tools/scrub_private.txt`, format in `scrub_private.example.txt`):
    the actual account names, cluster host names, directory group, ... -> `<user>`, `<node>`, `<group>`, ...
    The build refuses to run without that file, and `scan` also flags every private pattern.

Path rules also match the JSON-escaped spelling `\\/home\\/...`; substitutions never touch quotes or backslashes, so
a scrubbed JSON line stays valid JSON. Personal names of the authors are intentionally kept.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

DEFAULT_PRIVATE = Path(__file__).resolve().parent / 'scrub_private.txt'
SEPARATOR = ' ==> '
_SEP = r'(?:\\?/)'                       # a path separator, plain or JSON-escaped
_ESC = r'(?<=\\[ntr])'                   # right after a JSON escape sequence (\n, \t, \r): a word boundary in the decoded text
_TLDS = r'(?:com|de|edu|org|net|io|ai|eu|uk|gov|info|ac\.[a-z]{2})'
_EMAIL = rf'(?:(?<![A-Za-z0-9._%+-])(?<!\\)|{_ESC})[A-Za-z0-9][A-Za-z0-9._%+-]*@(?:[A-Za-z0-9-]+\.)+{_TLDS}(?![A-Za-z0-9])'
_KEY = r'(?:sk-ant-[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,})'
# command output is often glued to a path (`3.98/home/...`), so a home path needs no boundary before it
_HOME = rf'{_SEP}home{_SEP}[\w.-]+'
_TMP = rf'{_SEP}tmp{_SEP}(?:claude|cc-socks)-\d+'

# (pattern, replacement), applied in order; the private rules follow
_RULES = [
    (re.compile(_KEY), '<redacted-key>'),
    (re.compile(rf'{_HOME}(?:{_SEP}[\w.-]+)*?{_SEP}wsp-dt-hypothesis(?![\w-])'), '<repo>'),
    (re.compile(_HOME), '<home>'),
    (re.compile(_TMP), '<tmp>'),
    (re.compile(r'(?<![\w])(claude|cc-socks)-\d{6,}'), r'\1-<uid>'),
    (re.compile(_EMAIL), '<email>'),
]

# what `scan` flags: (kind, pattern); applied to the finished bundle
_SCAN = [
    ('api-key', re.compile(r'sk-ant-|' + _KEY)),
    ('email', re.compile(_EMAIL)),
    ('home-path', re.compile(rf'{_SEP}home{_SEP}')),
    ('tmp-path', re.compile(rf'{_SEP}tmp{_SEP}claude-\d+|(?<![\w])(?:claude|cc-socks)-\d{{6,}}')),
    ('usage-data', re.compile(r'"type"\s*:\s*"rate_limit_event"')),
]
_EXCERPT = 60


class PrivateRulesError(RuntimeError):
    """The maintainer's private rule file is missing, empty or malformed."""


def load_private(path=None):
    """Parse the private rule file: one `regex ==> replacement` per line, `#` comments, blank lines ignored.

    Returns a list of (compiled regex, replacement). Raises PrivateRulesError when the file is missing, has no rule,
    or a line is malformed: the bundle must never be built without the maintainer's private patterns.
    """
    path = Path(path) if path is not None else DEFAULT_PRIVATE
    if not path.is_file():
        raise PrivateRulesError(f'private scrub rules not found: {path} (copy tools/scrub_private.example.txt and '
                                'fill in the real account names, hosts and groups)')
    rules = []
    for n, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if SEPARATOR not in line:
            raise PrivateRulesError(f'{path}:{n}: expected `regex{SEPARATOR}replacement`')
        regex, rep = line.rsplit(SEPARATOR, 1)
        try:
            rules.append((re.compile(regex.strip()), rep.strip()))
        except re.error as e:
            raise PrivateRulesError(f'{path}:{n}: bad regex: {e}') from e
    if not rules:
        raise PrivateRulesError(f'{path}: no rules')
    return rules


def scrub_text(s: str, private=()) -> str:
    """Generic rules, then the `private` rules (from `load_private`)."""
    for pat, rep in [*_RULES, *private]:
        s = pat.sub(rep, s)
    return s


def _excerpt(kind, text):
    text = text.replace('\n', ' ')
    if kind == 'api-key':
        return text[:8] + '...'            # never echo a (possible) key in full
    return text[:_EXCERPT]


def scan_text(s: str, private=()):
    """Every private-looking hit in `s` as `(kind, line_number, excerpt)`; every private pattern counts as a hit."""
    hits = []
    for kind, pat in [*_SCAN, *(('private', p) for p, _ in private)]:
        for m in pat.finditer(s):
            hits.append((kind, s.count('\n', 0, m.start()) + 1, _excerpt(kind, m.group(0))))
    return sorted(hits, key=lambda h: (h[1], h[0]))


def scan(path, private=()) -> list[str]:
    """Scan a file or a directory tree (every file, binaries included). Returns `relpath:line: kind: excerpt` strings."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file())
    out = []
    for f in files:
        rel = f.name if path.is_file() else f.relative_to(path).as_posix()
        text = f.read_bytes().decode('utf-8', errors='surrogateescape')
        out += [f'{rel}:{ln}: {kind}: {ex}' for kind, ln, ex in scan_text(text, private)]
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Scan files or directories for private strings.')
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--private', help=f'private rule file (default {DEFAULT_PRIVATE.name} next to this script)')
    a = ap.parse_args(argv)
    try:
        private = load_private(a.private)
    except PrivateRulesError as e:
        print(f'scan: {e}', file=sys.stderr)
        return 2
    hits = [h for p in a.paths for h in scan(p, private)]
    print('\n'.join(hits) if hits else 'scan: 0 findings')
    return 1 if hits else 0


if __name__ == '__main__':
    sys.exit(main())
