import json
import sys
from pathlib import Path

import pytest

from corewsp.agents import get_agent
from corewsp.agents.claude_code import ClaudeCode, claude_settings
from corewsp.agents.codex import Codex
from corewsp.agents.fake import FakeAgent

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "churn_rounds"


def test_get_agent_names(tmp_path):
    assert isinstance(get_agent("claude"), ClaudeCode)
    assert isinstance(get_agent("codex"), Codex)
    fake = get_agent(f"fake:{EXAMPLE}")
    assert isinstance(fake, FakeAgent) and fake.available()[0]
    assert not get_agent(f"fake:{tmp_path}").available()[0]      # no script.json
    with pytest.raises(ValueError, match="unknown agent"):
        get_agent("gpt")


def test_example_script_is_complete():
    script = json.loads((EXAMPLE / "script.json").read_text())
    assert [r["program"] for r in script["rounds"]] == ["round_01.py", "round_02.py"]
    assert all(r["hypothesis"].strip() for r in script["rounds"]) and script["lock"].strip()
    for r in script["rounds"]:
        assert (EXAMPLE / r["program"]).is_file()
    fixture = ROOT / "tests" / "fixtures" / "churn_split4" / "program.py"
    assert (EXAMPLE / "round_02.py").read_bytes() == fixture.read_bytes()


def _paths_in(obj):
    """Every absolute path named in a settings structure (Claude Code writes them as `//abs/path`)."""
    out = []
    for rule in json.dumps(obj).split('"'):
        if "(" in rule and rule.endswith(")"):
            arg = rule[rule.index("(") + 1:-1]
            if arg.startswith("//"):
                out.append(arg[1:].removesuffix("/**"))
            elif arg.startswith("/"):
                out.append(arg.removesuffix("/**"))
    return out


def test_claude_settings_deny_heldout(tmp_path):
    run = tmp_path / "runs" / "demo"
    (run / "workspace").mkdir(parents=True)
    test_csv = tmp_path / "elsewhere" / "test.csv"
    s = claude_settings(run, [run / "heldout", test_csv])
    assert s["sandbox"] == {"enabled": True, "autoAllowBashIfSandboxed": True, "allowUnsandboxedCommands": False}
    run_abs = run.resolve()
    assert s["permissions"]["allow"] == ["Bash", f"Read(/{run_abs}/**)"]
    deny = s["permissions"]["deny"]
    assert deny[:2] == ["WebFetch", "WebSearch"]
    assert f"Read(/{run_abs}/heldout/**)" in deny
    assert f"Read(/{test_csv.resolve()})" in deny
    # no absolute path outside the run directory except the test CSV
    for p in _paths_in(s):
        assert Path(p) == test_csv.resolve() or Path(p).is_relative_to(run_abs), p
    assert s["autoMemoryEnabled"] is False


def test_claude_command_and_defaults(tmp_path):
    agent = ClaudeCode()
    ws = tmp_path / "run" / "workspace"
    cmd = agent.command("do it", tmp_path / "run" / "agent-settings.json", None, None)
    assert cmd == ["claude", "-p", "do it", "--model", "claude-opus-5-5", "--effort", "xhigh", "--setting-sources",
                   "local", "--settings", str(tmp_path / "run" / "agent-settings.json"), "--strict-mcp-config",
                   "--tools", "Bash,Read,Edit,Write", "--permission-mode", "acceptEdits", "--output-format",
                   "stream-json", "--verbose"]
    cmd = agent.command("p", ws, "claude-sonnet-5-5", "high")
    assert cmd[cmd.index("--model") + 1] == "claude-sonnet-5-5" and cmd[cmd.index("--effort") + 1] == "high"


def test_claude_env_keeps_login_and_key_names_only(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("SOME_SECRET_TOKEN", "x")
    env = ClaudeCode().env()
    assert env["ANTHROPIC_API_KEY"] == "sk-test"          # the user's own key is passed through, never printed
    assert "SOME_SECRET_TOKEN" not in env
    assert env["PATH"].split(":")[0] == str(Path(sys.executable).parent)   # `corewsp` / `python` of this install
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"


def test_claude_sandbox_check(monkeypatch):
    import shutil
    real = shutil.which
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda n, *a, **k: None if n == "bwrap" else real(n, *a, **k))
    ok, msg = ClaudeCode().sandbox()
    assert not ok and "bwrap" in msg
    monkeypatch.setattr(sys, "platform", "win32")
    assert not ClaudeCode().sandbox()[0]


def test_codex_command_requires_model(tmp_path):
    agent = Codex()
    with pytest.raises(SystemExit, match="--model"):
        agent.command("p", tmp_path, None, None)
    cmd = agent.command("p", tmp_path, "gpt-x", None)
    assert cmd[:8] == ["codex", "exec", "-m", "gpt-x", "-c", "model_reasoning_effort=xhigh", "-c",
                       "approval_policy=never"]
    assert cmd[8:10] == ["--sandbox", "workspace-write"] and cmd[-1] == "p"
    assert agent.command("p", tmp_path, "gpt-x", "high")[5] == "model_reasoning_effort=high"


def test_claude_start_with_relative_run_dir(tmp_path, monkeypatch):
    """The agent runs in the workspace: the settings path it is given must not be relative to the caller's cwd."""
    import subprocess

    ws = Path("runs") / "demo" / "workspace"
    monkeypatch.chdir(tmp_path)
    (tmp_path / ws).mkdir(parents=True)
    seen = {}

    def fake_popen(cmd, cwd, **kw):
        seen["cmd"], seen["cwd"] = cmd, cwd
        return "proc"

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert ClaudeCode().start(ws, "p", ws.parent / "t.jsonl", [ws.parent / "heldout"], None, None) == "proc"
    settings = Path(seen["cmd"][seen["cmd"].index("--settings") + 1])
    assert settings.is_absolute() and settings.exists() and Path(seen["cwd"]).is_absolute()
    assert (Path(seen["cwd"]) / ".." / "agent-settings.json").resolve() == settings.resolve()
