"""Codex CLI adapter (`codex exec`), as in the paper's launcher. The model must be named with `--model`.

Codex's `workspace-write` sandbox confines writes to the workspace and has no network, but it cannot deny reads:
`corewsp run` refuses a `--test` CSV with Codex unless `--allow-test-exposure` is given.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from corewsp.agents.claude_code import _ENV_KEEP

DEFAULT_EFFORT = 'xhigh'


class Codex:
    name = 'codex'
    default_model = None
    default_effort = DEFAULT_EFFORT
    note = (' Environment: your shell commands run in a sandbox that can write only inside your root and has no '
            'network. `corewsp round` and `corewsp lock` wait for their result; if one stops waiting before the '
            'result is there, run the same command again to keep waiting.')
    enforces_read_deny = False
    requires_model = True

    def available(self):
        exe = shutil.which('codex')
        return (True, exe) if exe else (False, 'Codex CLI `codex` not found on PATH')

    def sandbox(self):
        if sys.platform.startswith('linux') or sys.platform == 'darwin':
            return True, 'codex workspace-write'
        return False, f'Codex has no sandbox on {sys.platform}'

    def command(self, prompt, workspace, model, effort):
        if not model:
            raise SystemExit('--model is required with --agent codex (no default model is assumed)')
        return ['codex', 'exec', '-m', model, '-c', f'model_reasoning_effort={effort or DEFAULT_EFFORT}',
                '-c', 'approval_policy=never', '--sandbox', 'workspace-write', '-C', str(workspace),
                '--skip-git-repo-check', '--json', prompt]

    def start(self, workspace, prompt, transcript, deny_read, model, effort):
        workspace = Path(workspace).absolute()   # the agent's cwd; every path it is given must be absolute
        cmd = self.command(prompt, workspace, model, effort)
        with open(transcript, 'w') as out, open(workspace.parent / 'agent.err', 'w') as err:
            return subprocess.Popen(cmd, cwd=workspace, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    env=self.env(), start_new_session=True)

    def env(self):
        """A minimal base plus the user's Codex / OpenAI configuration (by name only; no Anthropic variables)."""
        env = {k: v for k, v in os.environ.items() if k in _ENV_KEEP or k.startswith(('OPENAI_', 'CODEX_'))}
        env['PATH'] = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get('PATH', '')])
        env.update(LANG='C.UTF-8', TERM='dumb', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2')
        return env
