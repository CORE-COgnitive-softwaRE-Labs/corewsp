"""Claude Code adapter (headless `claude -p`), port of the paper launcher's `session_settings` / `claude_cmd`.

Every shell command of the agent runs in Claude Code's sandbox (bubblewrap on Linux, Seatbelt on macOS): writes only
inside the workspace, no network, no escape hatch. Reads are allowed inside the run directory and denied for the
run's `heldout/` and the `--test` CSV; no user settings, memory or MCP servers are loaded.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL = 'claude-opus-5-5'   # the paper's model and effort (each run's arm.json)
DEFAULT_EFFORT = 'xhigh'
# environment passed to the agent: a minimal base plus the user's own Claude Code / API configuration (by name only)
_ENV_KEEP = ('HOME', 'USER', 'LOGNAME', 'TMPDIR', 'SSL_CERT_FILE', 'SSL_CERT_DIR', 'NODE_EXTRA_CA_CERTS',
             'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY', 'http_proxy', 'https_proxy', 'no_proxy')
_ENV_PREFIXES = ('ANTHROPIC_', 'CLAUDE_')
NOTE = (' Environment: your shell commands run in a sandbox that can write only inside your root and has no network. '
        '`corewsp round` and `corewsp lock` wait for their result; run them with a Bash timeout of 600000 ms, and if '
        'one stops waiting before the result is there, run the same command again to keep waiting.')


def _abs(p):
    """Claude Code permission rules write an absolute path as `//abs/path`."""
    return '/' + str(Path(p).resolve())


def claude_settings(run_dir, deny_read, sandbox=True):
    """Session settings: sandboxed Bash allowed, reads allowed in the run directory, `deny_read` paths read-denied
    (a directory is denied with everything below it). Names no path outside the run except the `deny_read` ones.
    `sandbox=False` (`corewsp run --unsandboxed`) turns Claude Code's sandbox off: Bash is then unconfined."""
    rules = []
    for p in deny_read:
        p = Path(p)
        is_dir = p.is_dir() or (not p.exists() and not p.suffix)
        rules.append(f'Read({_abs(p)}/**)' if is_dir else f'Read({_abs(p)})')
    return {
        'autoMemoryEnabled': False,
        # no escape hatch, so a blanket Bash allow is safe and avoids approval stalls in headless mode
        'sandbox': ({'enabled': True, 'autoAllowBashIfSandboxed': True, 'allowUnsandboxedCommands': False} if sandbox
                    else {'enabled': False}),
        'permissions': {'allow': ['Bash', f'Read({_abs(run_dir)}/**)'],
                        'deny': ['WebFetch', 'WebSearch'] + rules},
    }


class ClaudeCode:
    name = 'claude'
    default_model = DEFAULT_MODEL
    default_effort = DEFAULT_EFFORT
    note = NOTE
    unsandboxed = False   # set by `corewsp run --unsandboxed`

    def available(self):
        exe = shutil.which('claude')
        if not exe:
            return False, 'Claude Code CLI `claude` not found on PATH (https://docs.claude.com/en/docs/claude-code)'
        return True, exe

    def sandbox(self):
        if sys.platform.startswith('linux'):
            if not shutil.which('bwrap'):
                return False, 'Claude Code needs bubblewrap (`bwrap`) on Linux for its sandbox; it is not installed'
            return True, 'bubblewrap'
        if sys.platform == 'darwin':
            return True, 'Seatbelt'
        return False, f'Claude Code has no sandbox on {sys.platform}'

    def command(self, prompt, settings, model, effort):
        return ['claude', '-p', prompt, '--model', model or DEFAULT_MODEL, '--effort', effort or DEFAULT_EFFORT,
                '--setting-sources', 'local', '--settings', str(settings), '--strict-mcp-config',
                '--tools', 'Bash,Read,Edit,Write', '--permission-mode', 'acceptEdits',
                '--output-format', 'stream-json', '--verbose']

    def env(self):
        env = {k: v for k, v in os.environ.items() if k in _ENV_KEEP or k.startswith(_ENV_PREFIXES)}
        # `corewsp` and `python` resolve to this installation first
        env['PATH'] = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get('PATH', '')])
        env.update(LANG='C.UTF-8', TERM='dumb', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2')
        return env

    def start(self, workspace, prompt, transcript, deny_read, model, effort):
        workspace = Path(workspace).absolute()   # the agent's cwd; every path it is given must be absolute
        run_dir = workspace.parent
        settings = run_dir / 'agent-settings.json'
        settings.write_text(json.dumps(claude_settings(run_dir, deny_read, sandbox=not self.unsandboxed), indent=1))
        with open(transcript, 'w') as out, open(run_dir / 'agent.err', 'w') as err:
            return subprocess.Popen(self.command(prompt, settings, model, effort), cwd=workspace, stdout=out,
                                    stderr=err, stdin=subprocess.DEVNULL, env=self.env(), start_new_session=True)
