"""Agent adapters: how `corewsp run` starts a coding agent in a run's workspace.

Every adapter offers
    available() -> (ok, message)        is the agent's CLI installed / the script present
    sandbox()   -> (ok, message)        can the agent's shell be confined on this machine
    start(workspace, prompt, transcript, deny_read, model, effort) -> subprocess.Popen
The agent runs with the workspace as its working directory and submits rounds with `corewsp round` / `corewsp lock`,
which talk to the harness only through files in `workspace/queue/`. `deny_read` lists paths (the run's `heldout/`,
a `--test` CSV) the agent must not read; an adapter enforces it where its sandbox can.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class Agent(Protocol):
    name: str
    default_model: str | None
    default_effort: str | None

    def available(self) -> tuple[bool, str]: ...

    def sandbox(self) -> tuple[bool, str]: ...

    def start(self, workspace: Path, prompt: str, transcript: Path, deny_read: list[Path], model: str | None,
              effort: str | None): ...


def get_agent(name):
    """'claude' (Claude Code), 'codex' (Codex CLI) or 'fake:<dir>' (replays a scripted run, no LLM)."""
    if name == 'claude':
        from corewsp.agents.claude_code import ClaudeCode
        return ClaudeCode()
    if name == 'codex':
        from corewsp.agents.codex import Codex
        return Codex()
    if name.startswith('fake:'):
        from corewsp.agents.fake import FakeAgent
        return FakeAgent(name[len('fake:'):])
    raise ValueError(f'unknown agent {name!r} (use claude, codex or fake:<dir>)')
