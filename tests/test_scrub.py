"""Scrubbing of the paper bundle: private paths, user names, hosts, e-mail addresses and keys.

The committed tests use synthetic identifiers (user ab12, host node-7, group staff-grp) with the rules from
tools/scrub_private.example.txt; the maintainer's real patterns live in the git-ignored tools/scrub_private.txt.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import scrub

PRIV = scrub.load_private(TOOLS / 'scrub_private.example.txt')


def s(text):
    return scrub.scrub_text(text, PRIV)


def test_scrub_paths():
    assert s('/home/ab12/Code/wsp-dt-hypothesis/programs/x') == '<repo>/programs/x'
    assert s('cd /home/cd34/proj/wsp-dt-hypothesis/ledger') == 'cd <repo>/ledger'
    assert s('/home/ef56/a/b/wsp-dt-hypothesis/logs') == '<repo>/logs'
    assert s('/home/ef56/workspace/projects/other/x.py') == '<home>/workspace/projects/other/x.py'
    assert s('/home/zz9/.claude/projects/p') == '<home>/.claude/projects/p'
    assert s('/home/ab12/miniforge3/envs/e/lib/python3.13/pickle.py') == '<home>/miniforge3/envs/e/lib/python3.13/pickle.py'
    assert s('/tmp/claude-1234567890/-home-x/scratch/a.py') == '<tmp>/-home-x/scratch/a.py'
    assert s('socket /tmp/cc-socks-1234567891/4168507.sock') == 'socket <tmp>/4168507.sock'
    assert s('ran on node-7 and node-12') == 'ran on <node> and <node>'
    assert s('ssh head02') == 'ssh <node>'
    assert s('/home/ab12/.claude/projects/-home-ab12-Code-wsp-dt-hypothesis') == '<home>/.claude/projects/-home-<user>-Code-wsp-dt-hypothesis'


def test_generic_rules_need_no_private_file():
    assert scrub.scrub_text('/home/q1/x /tmp/claude-1/b a@example.de ab12') == '<home>/x <tmp>/b <email> ab12'


def test_scrub_usernames_emails_keys():
    assert s('drwxr-xr-x 2 cd34 staff-grp 2 Nov') == 'drwxr-xr-x 2 <user> <group> 2 Nov'
    assert s('run_by ab12, cd34 and ef56.') == 'run_by <user>, <user> and <user>.'
    assert s('mail someone@example.de now') == 'mail <email> now'
    assert s('key sk-ant-api03-abcdefghijklmnop_QRS-1234') == 'key <redacted-key>'
    assert s('t=sk-' + 'a' * 30) == 't=<redacted-key>'
    assert s('ghp_' + 'A1' * 18 + ' gho_' + 'b2' * 18) == '<redacted-key> <redacted-key>'


def test_scrub_leaves_ordinary_text_alone():
    ok = ('sk-oriented gpu3 login node n0 x@W1.T h@self.weights a_ab1 cloud computing node-x\n'
          'Markus Herre, Janis Zenkner, Mihail Birsan; ReLU network; /data/dev/X.parquet; /work/check.py')
    assert s(ok) == ok
    assert scrub.scan_text(ok, PRIV) == []


def test_scrub_json_escaped_and_json_stays_valid():
    line = json.dumps({'cwd': '/home/ab12/Code/wsp-dt-hypothesis/programs/churn/mlp',
                       'cmd': 'cat /home/cd34/x\n/tmp/claude-123456/y', 'who': 'ab12'})
    assert json.loads(s(line)) == {'cwd': '<repo>/programs/churn/mlp', 'cmd': 'cat <home>/x\n<tmp>/y', 'who': '<user>'}
    esc = r'{"p": "\/home\/ab12\/Code\/wsp-dt-hypothesis\/ledger", "q": "\/home\/cd34\/z", "t": "\/tmp\/claude-99999\/a"}'
    assert json.loads(s(esc)) == {'p': '<repo>/ledger', 'q': '<home>/z', 't': '<tmp>/a'}
    assert scrub.scan_text(esc, PRIV) != []


def test_scrub_after_json_newline_escape():
    line = json.dumps({'t': 'a\nsomeone@example.de\ncd34 here\n\thead02\n/home/ab12/x'})
    out = s(line)
    assert json.loads(out) == {'t': 'a\n<email>\n<user> here\n\t<node>\n<home>/x'}
    assert scrub.scan_text(out, PRIV) == []


def test_scrub_path_glued_to_output():
    assert s('2918  0.584  3.98/home/ab12/Code/wsp-dt-hypothesis/programs/x/work/a.py:12') == \
        '2918  0.584  3.98<repo>/programs/x/work/a.py:12'


def test_scrub_idempotent():
    t = '/home/ab12/Code/wsp-dt-hypothesis/a cd34 node-9 /tmp/claude-1/b a@b.de'
    once = s(t)
    assert s(once) == once


def test_scan_flags(tmp_path):
    (tmp_path / 'clean.txt').write_text('nothing private, <repo>/x, <home>/y, <node>\n')
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'bad.jsonl').write_text(
        '{"a": "sk-ant-api03-zzzzzzzzzzzzzzzz"}\n'
        '{"b": "someone@example.de"}\n'
        '{"c": "/home/someone/x"}\n'
        '{"d": "node-7 head02 ab12 staff-grp /tmp/claude-1234567890/a"}\n'
        '{"type":"rate_limit_event","rate_limit_info":{}}\n')
    (tmp_path / 'blob.npy').write_bytes(b'\x93NUMPY\x00/home/zz/secret\x00')
    hits = scrub.scan(tmp_path, PRIV)
    joined = '\n'.join(hits)
    assert not any('clean.txt' in h for h in hits)
    for needle in ('sk-ant-', '@example.de', '/home/', 'node-7', 'head02', 'ab12', 'staff-grp', '/tmp/claude-',
                   'rate_limit_event'):
        assert needle in joined, needle
    assert any('sub/bad.jsonl:3' in h for h in hits)          # path:line, location of every hit
    assert any('blob.npy' in h for h in hits)                  # binary files are scanned too
    assert not any('sk-ant-api03-zzzz' in h for h in hits)      # a key is never echoed in full
    assert scrub.scan(tmp_path / 'clean.txt', PRIV) == []       # a single file works too


def test_scrub_then_scan_is_clean():
    dirty = ('{"cwd":"/home/cd34/proj/wsp-dt-hypothesis/programs/a","u":"ab12","h":"node-5",'
             '"k":"sk-ant-api03-abcdefghijklmnopqrstu","m":"x@uni-foo.de","t":"/tmp/claude-1234567891/z"}')
    assert scrub.scan_text(s(dirty), PRIV) == []


def test_private_file_format(tmp_path):
    f = tmp_path / 'p.txt'
    f.write_text('# comment\n\nzz\\d+ ==> <zed>\n')
    ((pat, rep),) = scrub.load_private(f)
    assert pat.pattern == 'zz\\d+' and rep == '<zed>'
    assert scrub.scrub_text('a zz12 b', [(pat, rep)]) == 'a <zed> b'
    for bad in ('no separator here\n', '(unclosed ==> x\n', '# only comments\n'):
        f.write_text(bad)
        with pytest.raises(scrub.PrivateRulesError):
            scrub.load_private(f)
    with pytest.raises(scrub.PrivateRulesError, match='not found'):
        scrub.load_private(tmp_path / 'missing.txt')


def test_scrub_cli_refuses_without_private_file(tmp_path, capsys):
    assert scrub.main([str(tmp_path), '--private', str(tmp_path / 'missing.txt')]) == 2
    assert 'not found' in capsys.readouterr().err


def _tracked_files(root):
    """Files git tracks (or would track); a plain directory walk outside a git checkout."""
    try:
        out = subprocess.run(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=root,
                             capture_output=True, check=True).stdout.decode()
        return sorted({root / r for r in out.split('\0') if r})
    except (OSError, subprocess.CalledProcessError):
        return sorted(p for p in root.rglob('*')
                      if not p.relative_to(root).as_posix().startswith(('.git/', '.venv', 'dist/', 'runs/', '.superpowers/')))


def test_no_private_identifiers_in_tracked_sources():
    """Nothing tracked in the repo may name a real account; the patterns live in the private file."""
    private = TOOLS / 'scrub_private.txt'
    if not private.is_file():
        pytest.skip('no tools/scrub_private.txt (maintainer file)')
    rules = scrub.load_private(private)
    root = TOOLS.parent
    bad = []
    for p in _tracked_files(root):
        rel = p.relative_to(root).as_posix()
        if (not p.is_file() or '/.venv' in rel or '__pycache__' in rel or '.pytest_cache' in rel
                or '.ruff_cache' in rel or rel == 'tools/scrub_private.txt'):
            continue
        text = p.read_bytes().decode('utf-8', errors='ignore')
        bad += [f'{rel}: {m.group(0)}' for pat, _ in rules for m in pat.finditer(text)]
    assert not bad, bad[:10]
