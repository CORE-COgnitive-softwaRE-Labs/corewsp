import json
import os
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corewsp import network
from corewsp.agents.claude_code import ClaudeCode
from corewsp.agents.fake import FakeAgent
from corewsp.cli import main
from corewsp.ledger import Ledger
from corewsp.predict import load
from corewsp.queue import QueueServer, client_round, recover_claims
from corewsp.rounds import auc
from corewsp.run import run, write_locked

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "churn_split4"
EXAMPLE = ROOT / "examples" / "churn_rounds"

GOOD = '''
def build(X, y):
    return {"pre": [{"kind": "num", "col": "x", "fill": 0.0}], "layers": [{"W": [[1.0]], "b": [0.0]}]}
'''
BAD = '''
def build(X, y):
    raise RuntimeError("this round fails")
'''


def _require_data():
    if not (FIX / "X.parquet").exists():
        pytest.skip("fixture data missing: run tools/make_fixtures.py")


def _churn_csv(tmp_path):
    X = pd.read_parquet(FIX / "X.parquet")
    y = np.load(FIX / "y.npy")
    df = X.copy()
    df["class"] = np.where(y == 1, "Yes", "No")
    p = tmp_path / "churn.csv"
    df.to_csv(p, index=False)
    meta = json.loads((FIX / "meta.json").read_text())
    return p, [c for c, k in meta["columns"].items() if k == "categorical"]


def _toy_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.where(x + 0.5 * rng.normal(size=n) > 0, "pos", "neg")
    return pd.DataFrame({"x": x, "c": rng.choice(["a", "b"], size=n), "label": y})


def _toy_csv(tmp_path, name="toy.csv", seed=0):
    p = tmp_path / name
    _toy_frame(seed=seed).to_csv(p, index=False)
    return p


def _script(tmp_path, programs, lock=None):
    d = tmp_path / "script"
    d.mkdir()
    rounds = []
    for i, code in enumerate(programs, 1):
        (d / f"p{i}.py").write_text(code)
        rounds.append({"program": f"p{i}.py", "hypothesis": f"hypothesis {i}"})
    (d / "script.json").write_text(json.dumps({"rounds": rounds, "lock": lock}))
    return d


def test_run_with_fake_agent(tmp_path):
    _require_data()
    csv, cats = _churn_csv(tmp_path)
    run_dir = run(csv, target="class", runs_dir=tmp_path / "runs", agent=f"fake:{EXAMPLE}", yes=True,
                  categorical=cats, poll=0.05)
    assert run_dir == tmp_path / "runs" / "churn"
    assert json.loads((run_dir / "ledger" / "arm.json").read_text())["task"] == "churn"
    assert json.loads((run_dir / "ledger" / "round_01" / "summary.json").read_text())["task"] == "churn"
    sel = json.loads((run_dir / "ledger" / "selection.json").read_text())
    assert sel["selected_round"] == 2 and sel["nonzero"] == 19 and sel["reason"].startswith("Rounds 01 and 02")
    got, want = network.from_npz(run_dir / "locked" / "network.npz"), network.from_npz(FIX / "network.npz")
    assert got["pre"] == want["pre"]
    for a, b in zip(got["layers"], want["layers"]):
        np.testing.assert_allclose(a["W"], b["W"], rtol=1e-9)
        np.testing.assert_allclose(a["b"], b["b"], rtol=1e-9)
    info = json.loads((run_dir / "locked" / "network.json").read_text())
    assert info["nonzero"] == 19 and info["positive_class"] == "Yes" and len(info["layers"]) == 2
    assert info["layers"][1]["W"] == np.asarray(want["layers"][1]["W"]).tolist()
    report = (run_dir / "report.md").read_text()
    assert "| 1 |" in report and "| 2 |" in report and "| 3 |" not in report
    assert "nonzero 19" in report
    lines = [json.loads(x) for x in (run_dir / "transcript.jsonl").read_text().splitlines()]
    assert [e["type"] for e in lines] == ["round", "round", "lock"]


def test_run_scores_test_once_after_lock(tmp_path, monkeypatch):
    csv = _toy_csv(tmp_path)
    test = _toy_csv(tmp_path, "test.csv", seed=1)
    seen = {}
    start = FakeAgent.start

    def spy(self, workspace, *a, **k):
        run_dir = Path(workspace).parent
        seen["heldout"] = sorted(os.listdir(run_dir / "heldout"))
        seen["copies"] = [p for p in run_dir.rglob("*") if p.name == "test.csv"]
        return start(self, workspace, *a, **k)

    monkeypatch.setattr(FakeAgent, "start", spy)
    d = _script(tmp_path, [GOOD], lock="one round is enough")
    run_dir = run(csv, target="label", runs_dir=tmp_path / "runs", agent=f"fake:{d}", yes=True, test=test, poll=0.05)
    assert seen == {"heldout": [], "copies": []}             # the test rows are not in the run while the agent works
    res = json.loads((run_dir / "result.json").read_text())
    df = pd.read_csv(test)
    assert res["test_auc"] == pytest.approx(auc((df["label"] == "pos").to_numpy(int), df["x"].to_numpy()))
    assert res["n_rows"] == 200 and res["positive_class"] == "pos" and res["selected_round"] == 1
    assert (run_dir / "heldout" / "test.csv").read_bytes() == test.read_bytes()
    assert "test_auc" in (run_dir / "report.md").read_text()


def test_test_csv_with_other_columns_refused_before_agent(tmp_path):
    csv = _toy_csv(tmp_path)
    test = tmp_path / "test.csv"
    _toy_frame().rename(columns={"c": "z"}).to_csv(test, index=False)
    with pytest.raises(SystemExit, match="columns"):
        run(csv, target="label", runs_dir=tmp_path / "runs", agent=f"fake:{EXAMPLE}", yes=True, test=test)
    assert not (tmp_path / "runs" / "toy").exists()


def test_auto_lock_on_exit(tmp_path):
    csv = _toy_csv(tmp_path)
    d = _script(tmp_path, [BAD, GOOD])                        # the agent stops without locking
    run_dir = run(csv, target="label", runs_dir=tmp_path / "runs", agent=f"fake:{d}", yes=True, poll=0.05)
    sel = json.loads((run_dir / "ledger" / "selection.json").read_text())
    assert sel["reason"] == "auto-lock: agent exited without lock"
    assert sel["selected_round"] == 2 and sel["rounds_used"] == 2
    assert (run_dir / "locked" / "network.npz").exists() and (run_dir / "report.md").exists()


def test_no_valid_round_fails(tmp_path):
    csv = _toy_csv(tmp_path)
    d = _script(tmp_path, [BAD])
    with pytest.raises(SystemExit) as e:
        run(csv, target="label", runs_dir=tmp_path / "runs", agent=f"fake:{d}", yes=True, poll=0.05)
    assert e.value.code not in (0, None) and "no valid round" in str(e.value.code)
    run_dir = tmp_path / "runs" / "toy"
    assert (run_dir / "ledger" / "round_01" / "summary.json").exists()   # the run dir is kept
    assert not (run_dir / "ledger" / "selection.json").exists() and not (run_dir / "locked").exists()
    assert "this round fails" in (run_dir / "report.md").read_text()


def test_sandbox_required(tmp_path, monkeypatch, capsys):
    real = shutil.which
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda n, *a, **k: None if n == "bwrap" else real(n, *a, **k))
    d = _script(tmp_path, [GOOD], lock="ok")
    fake = FakeAgent(d)
    monkeypatch.setattr(ClaudeCode, "available", lambda self: (True, "stub"))
    monkeypatch.setattr(ClaudeCode, "start", lambda self, *a, **k: fake.start(*a, **k))
    csv = _toy_csv(tmp_path)
    with pytest.raises(SystemExit, match="--unsandboxed"):
        run(csv, target="label", runs_dir=tmp_path / "runs", agent="claude", yes=True, poll=0.05)
    assert not (tmp_path / "runs").exists()                   # refused before anything is written
    run_dir = run(csv, target="label", runs_dir=tmp_path / "runs", agent="claude", yes=True, unsandboxed=True,
                  poll=0.05)
    assert "WARNING" in capsys.readouterr().err
    assert (run_dir / "locked" / "network.npz").exists()


def test_confirmation_declined_removes_run(tmp_path):
    csv = _toy_csv(tmp_path)
    with pytest.raises(SystemExit):
        run(csv, target="label", runs_dir=tmp_path / "runs", agent=f"fake:{EXAMPLE}", ask=lambda prompt: "n")
    assert not (tmp_path / "runs" / "toy").exists()


def test_existing_run_name_gets_suffix(tmp_path):
    csv = _toy_csv(tmp_path)
    d = _script(tmp_path, [GOOD], lock="ok")
    a = run(csv, target="label", runs_dir=tmp_path / "runs", agent=f"fake:{d}", yes=True, poll=0.05)
    b = run(csv, target="label", runs_dir=tmp_path / "runs", agent=f"fake:{d}", yes=True, poll=0.05)
    assert (a.name, b.name) == ("toy", "toy-2")
    with pytest.raises(SystemExit, match="exists"):
        run(csv, target="label", name="toy", runs_dir=tmp_path / "runs", agent=f"fake:{d}", yes=True)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def test_predict_roundtrip(tmp_path):
    _require_data()
    net = network.from_npz(FIX / "network.npz")
    meta = json.loads((FIX / "meta.json").read_text())
    locked = write_locked(tmp_path / "locked", net, meta, {"selected_round": 2, "cv_auc": 0.9})
    X = pd.read_parquet(FIX / "X.parquet")
    m = load(locked)
    p = m.predict_proba(X)
    assert p.shape == (len(X), 2)
    np.testing.assert_allclose(p[:, 1], _sigmoid(network.forward(net, X)), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert set(m.predict(X)) <= {"Yes", "No"} and list(m.classes_) == ["No", "Yes"]
    # the CLI reads a CSV with the training column kinds (coded categoricals stay strings)
    csv = tmp_path / "new.csv"
    X.head(50).to_csv(csv, index=False)
    out = tmp_path / "pred.csv"
    assert main(["predict", str(locked), str(csv), "--out", str(out)]) == 0
    pred = pd.read_csv(out)
    np.testing.assert_allclose(pred["p_Yes"], p[:50, 1], rtol=1e-12)


def _serve(ws, ledger):
    srv = QueueServer(ws, ledger)
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            srv.poll_once()
            stop.wait(0.02)

    t = threading.Thread(target=loop)
    t.start()
    return stop, t


def _toy_workspace(tmp_path):
    from corewsp.data import from_csv
    from corewsp.workspace import create_workspace
    task = from_csv(_toy_csv(tmp_path), "label", None, tmp_path / "tasks", "toy")
    return create_workspace(tmp_path / "run", task, "toy", "pos", 3, "test")


def test_cli_round_and_lock_use_cwd_queue(tmp_path, monkeypatch, capsys):
    ws = _toy_workspace(tmp_path)
    (ws / "rounds" / "round_01.py").write_text(GOOD)
    stop, t = _serve(ws, Ledger(ws.parent / "ledger"))
    monkeypatch.chdir(ws)
    capsys.readouterr()
    try:
        assert main(["round", "1", "rounds/round_01.py", "--hypothesis", "x predicts", "--poll", "0.02"]) == 0
        assert json.loads(capsys.readouterr().out)["result"]["ok"]
        assert main(["round", "2", "rounds/nope.py", "--hypothesis", "h", "--poll", "0.02"]) == 1
        assert "error" in json.loads(capsys.readouterr().out)
        assert main(["lock", "--reason", "done", "--poll", "0.02"]) == 0
        assert json.loads(capsys.readouterr().out)["result"]["selected_round"] == 1
    finally:
        stop.set()
        t.join()


def test_cli_round_rerun_keeps_waiting(tmp_path, monkeypatch, capsys):
    ws = _toy_workspace(tmp_path)
    (ws / "rounds" / "round_01.py").write_text(GOOD)
    monkeypatch.chdir(ws)
    capsys.readouterr()
    # no server yet: the command gives up waiting (as when the agent's shell times out) and says how to continue
    assert main(["round", "1", "rounds/round_01.py", "--hypothesis", "h", "--timeout", "0.1", "--poll", "0.02"]) == 3
    assert "same command" in capsys.readouterr().err
    stop, t = _serve(ws, Ledger(ws.parent / "ledger"))
    try:   # the re-run waits for the pending request instead of refusing it
        assert main(["round", "1", "rounds/round_01.py", "--hypothesis", "h", "--poll", "0.02"]) == 0
        first = json.loads(capsys.readouterr().out)
        assert first["result"]["ok"]
        # and a re-run after a successful result returns that result instead of a "next round must be 2" error
        assert main(["round", "1", "rounds/round_01.py", "--hypothesis", "h", "--poll", "0.02"]) == 0
        assert json.loads(capsys.readouterr().out) == first
    finally:
        stop.set()
        t.join()
    assert len(Ledger(ws.parent / "ledger").rounds()) == 1


def test_client_round_resume_refuses_different_pending(tmp_path):
    q = tmp_path / "queue"
    q.mkdir()
    with pytest.raises(TimeoutError):
        client_round(q, 1, "rounds/a.py", "h", timeout=0.1, poll=0.02)
    with pytest.raises(RuntimeError, match="already pending"):
        client_round(q, 1, "rounds/b.py", "h", timeout=0.1, poll=0.02, resume=True)


def test_recover_claims(tmp_path):
    q = tmp_path / "queue"
    q.mkdir()
    (q / "r01.claimed.json").write_text('{"action": "lock", "reason": "x"}')
    (q / "r02.claimed.json").write_text("{}")
    (q / "r02.request.json").write_text("{}")                 # a newer request with the same name wins
    os.symlink(tmp_path / "elsewhere", q / "r03.claimed.json")
    assert recover_claims(q) == ["r01"]
    assert (q / "r01.request.json").exists() and not (q / "r01.claimed.json").exists()
    assert not (q / "r02.claimed.json").exists() and not os.path.lexists(q / "r03.claimed.json")


def _stub_claude(monkeypatch, script_dir):
    fake = FakeAgent(script_dir)
    monkeypatch.setattr(ClaudeCode, "available", lambda self: (True, "stub"))
    monkeypatch.setattr(ClaudeCode, "start", lambda self, *a, **k: fake.start(*a, **k))


def test_test_csv_refused_when_agent_could_read_it(tmp_path, monkeypatch, capsys):
    from corewsp.agents.codex import Codex
    csv, test = _toy_csv(tmp_path), _toy_csv(tmp_path, "test.csv", seed=1)
    d = _script(tmp_path, [GOOD], lock="ok")
    runs = tmp_path / "runs"
    monkeypatch.setattr(Codex, "available", lambda self: (True, "stub"))
    with pytest.raises(SystemExit, match="--allow-test-exposure"):      # codex cannot deny reads
        run(csv, target="label", runs_dir=runs, agent="codex", model="m", yes=True, test=test)
    _stub_claude(monkeypatch, d)
    with pytest.raises(SystemExit, match="--allow-test-exposure"):      # no sandbox: Bash can read the file
        run(csv, target="label", runs_dir=runs, agent="claude", yes=True, unsandboxed=True, test=test)
    assert not runs.exists()
    run_dir = run(csv, target="label", runs_dir=runs, agent="claude", yes=True, unsandboxed=True, test=test,
                  allow_test_exposure=True, poll=0.05)
    assert "--allow-test-exposure" in capsys.readouterr().err
    assert (run_dir / "result.json").exists()


def test_codex_without_model_refused_before_run_dir(tmp_path, monkeypatch):
    from corewsp.agents.codex import Codex
    monkeypatch.setattr(Codex, "available", lambda self: (True, "stub"))
    with pytest.raises(SystemExit, match="--model"):
        run(_toy_csv(tmp_path), target="label", runs_dir=tmp_path / "runs", agent="codex", yes=True)
    assert not (tmp_path / "runs").exists()


def test_interrupt_keeps_run_unlocked_and_test_unscored(tmp_path, monkeypatch):
    import corewsp.run as run_mod
    csv, test = _toy_csv(tmp_path), _toy_csv(tmp_path, "test.csv", seed=1)
    d = _script(tmp_path, [GOOD])

    def interrupted(proc, server, log, poll):
        while not (Path(server.workspace).parent / "ledger" / "round_01" / "summary.json").exists():
            server.poll_once()
        raise KeyboardInterrupt

    monkeypatch.setattr(run_mod, "_serve", interrupted)
    with pytest.raises(SystemExit) as e:
        run(csv, target="label", runs_dir=tmp_path / "runs", agent=f"fake:{d}", yes=True, test=test, poll=0.05)
    assert e.value.code == 130
    run_dir = tmp_path / "runs" / "toy"
    assert not (run_dir / "ledger" / "selection.json").exists() and not (run_dir / "locked").exists()
    assert not (run_dir / "result.json").exists() and not any((run_dir / "heldout").iterdir())
    assert json.loads((run_dir / "run.json").read_text())["interrupted"] is True
    assert (run_dir / "report.md").exists()


def test_cli_round_rerun_after_edit_is_not_matched_to_old_result(tmp_path, monkeypatch, capsys):
    ws = _toy_workspace(tmp_path)
    (ws / "rounds" / "round_01.py").write_text(GOOD)
    stop, t = _serve(ws, Ledger(ws.parent / "ledger"))
    monkeypatch.chdir(ws)
    capsys.readouterr()
    try:
        assert main(["round", "1", "rounds/round_01.py", "--hypothesis", "h", "--poll", "0.02"]) == 0
        capsys.readouterr()
        (ws / "rounds" / "round_01.py").write_text(GOOD + "\n# edited\n")
        # an edited program is a new request: the ledger answers (round 1 exists), no stale success is returned
        assert main(["round", "1", "rounds/round_01.py", "--hypothesis", "h", "--poll", "0.02"]) == 1
        assert "next round must be 2" in json.loads(capsys.readouterr().out)["error"]
    finally:
        stop.set()
        t.join()
