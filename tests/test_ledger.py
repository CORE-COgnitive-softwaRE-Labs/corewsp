import json
from pathlib import Path

import numpy as np
import pytest

from corewsp import network
from corewsp.ledger import DELTA, Ledger, LedgerError

FIXTURES = Path(__file__).parent / "fixtures"
FIX = FIXTURES / "churn_split4"


def _require_data():
    if not (FIX / "X.parquet").exists():
        pytest.skip("fixture data missing: run tools/make_fixtures.py")


def _fake_round(led, r, cv, nz, ok=True):
    """Write a synthetic summary.json straight into a round dir (no evaluation)."""
    rd = led.path / f"round_{r:02d}"
    rd.mkdir()
    s = {"round": r, "ok": ok, "cv_auc": cv, "network": {"nonzero": nz} if ok else None, "hypothesis": "h"}
    (rd / "summary.json").write_text(json.dumps(s))


def _new(tmp_path, max_rounds=20, task_dir=None):
    return Ledger.create(tmp_path / "run", task_dir or tmp_path / "task", max_rounds=max_rounds, agent="test")


def test_delta_constant():
    assert DELTA == 0.001


def test_create_writes_arm_json(tmp_path):
    led = _new(tmp_path, max_rounds=7)
    arm = json.loads((led.path / "arm.json").read_text())
    assert arm == {"task": "task", "arm": "corewsp", "max_rounds": 7, "agent": "test",
                   "task_dir": str((tmp_path / "task").resolve())}
    assert Ledger(led.path).rounds() == [] and not led.locked


def test_lock_picks_smallest_within_delta(tmp_path):
    led = _new(tmp_path)
    _fake_round(led, 1, 0.900, 50)
    _fake_round(led, 2, 0.8995, 10)
    _fake_round(led, 3, 0.890, 5)
    sel = led.lock("done")
    assert sel["selected_round"] == 2
    assert sel["cv_auc"] == 0.8995 and sel["best_cv_auc"] == 0.900
    assert sel["nonzero"] == 10 and sel["rounds_used"] == 3 and sel["reason"] == "done"
    assert led.locked
    assert json.loads((led.path / "selection.json").read_text()) == sel


def test_lock_tie_breaks_on_round(tmp_path):
    led = _new(tmp_path)
    _fake_round(led, 1, 0.90, 10)
    _fake_round(led, 2, 0.90, 10)
    assert led.lock("x")["selected_round"] == 1


def test_failed_round_uses_budget(tmp_path):
    _require_data()
    led = _new(tmp_path, task_dir=FIX)
    bad = tmp_path / "bad.py"
    bad.write_text("def build(X, y):\n    raise RuntimeError('boom')\n")
    res = led.submit(1, bad, "try it")
    assert res["ok"] is False and "RuntimeError: boom" in res["error"] and res["cv_auc"] is None
    rs = led.rounds()
    assert [r["round"] for r in rs] == [1] and rs[0]["ok"] is False
    assert rs[0]["fold_auc"] is None and rs[0]["flags"] == [] and "wall_seconds" in rs[0]
    with pytest.raises(LedgerError, match="next round must be 2"):
        led.submit(1, bad, "again")
    assert led.submit(2, bad, "again")["round"] == 2
    lines = (led.path / "rounds.jsonl").read_text().splitlines()
    assert [json.loads(x)["round"] for x in lines] == [1, 2]
    assert set(json.loads(lines[0])) == {"round", "cv_auc", "pooled_auc", "network", "ok", "hypothesis"}


def test_budget_exhausted(tmp_path):
    _require_data()
    led = _new(tmp_path, max_rounds=1, task_dir=FIX)
    bad = tmp_path / "bad.py"
    bad.write_text("def build(X, y):\n    raise RuntimeError('boom')\n")
    led.submit(1, bad, "h")
    with pytest.raises(LedgerError, match="budget of 1 rounds exhausted"):
        led.submit(2, bad, "h")


def test_empty_hypothesis_rejected(tmp_path):
    led = _new(tmp_path)
    with pytest.raises(LedgerError, match='request needs a "hypothesis"'):
        led.submit(1, tmp_path / "p.py", "   ")
    assert not (led.path / "round_01").exists()


def test_no_rounds_after_lock(tmp_path):
    led = _new(tmp_path)
    _fake_round(led, 1, 0.9, 10)
    led.lock("x")
    with pytest.raises(LedgerError, match="selection locked; no further rounds"):
        led.submit(2, tmp_path / "p.py", "h")
    with pytest.raises(LedgerError, match="already locked"):
        led.lock("again")


def test_lock_without_valid_rounds_raises(tmp_path):
    led = _new(tmp_path)
    with pytest.raises(LedgerError, match="no valid rounds"):
        led.lock("x")
    _fake_round(led, 1, None, None, ok=False)
    with pytest.raises(LedgerError, match="no valid rounds"):
        led.lock("x")
    assert not led.locked


def test_ledger_error_is_value_error():
    assert issubclass(LedgerError, ValueError)


def test_selected_network_requires_lock(tmp_path):
    led = _new(tmp_path)
    with pytest.raises(LedgerError):
        led.selected_network()


def test_churn_fixture_round_records(tmp_path):
    _require_data()
    summary = json.loads((FIX / "summary.json").read_text())
    led = _new(tmp_path, task_dir=FIX)
    res = led.submit(1, FIX / "program.py", "fixture hypothesis")
    assert set(res) == {"round", "ok", "error", "cv_auc", "pooled_auc", "fold_auc", "network", "flags",
                        "build_seconds"}
    assert res["ok"] is True and res["round"] == 1
    assert abs(res["cv_auc"] - summary["cv_auc"]) <= 1e-9
    assert res["network"] == summary["network"]
    rd = led.path / "round_01"
    for name in ("program.py", "summary.json", "oof.npy", "network.npz"):
        assert (rd / name).exists()
    stored = json.loads((rd / "summary.json").read_text())
    assert stored["task"] == "churn_split4" and stored["arm"] == "corewsp"
    assert stored["hypothesis"] == "fixture hypothesis" and stored["wall_seconds"] > 0
    assert len(np.load(rd / "oof.npy")) == len(np.load(FIX / "y.npy"))
    sel = led.lock("test")
    assert sel["selected_round"] == 1 and sel["task"] == "churn_split4" and sel["arm"] == "corewsp"
    net = led.selected_network()
    ref = network.from_npz(FIX / "network.npz")
    assert len(net["layers"]) == len(ref["layers"])
    for a, b in zip(net["layers"], ref["layers"]):
        np.testing.assert_allclose(a["W"], b["W"], rtol=1e-9)


def _fake_evaluate(program_path, task_dir, full=True):
    net = {"pre": [{"kind": "num", "col": "a", "fill": 0.0}],
           "layers": [{"W": np.array([[1.0]]), "b": np.array([0.0])}]}
    out = {"cv_auc": 0.9, "pooled_auc": 0.9, "fold_auc": [0.9], "cv_seconds": 0.0,
           "network": {"nonzero": 2}, "build_seconds": 0.0, "flags": [], "ok": True}
    return out, np.zeros(3), net


def test_missing_program_is_recorded_failure_and_does_not_wedge(tmp_path, monkeypatch):
    monkeypatch.setattr("corewsp.ledger.evaluate", _fake_evaluate)
    led = _new(tmp_path)
    res = led.submit(1, tmp_path / "nope.py", "h")
    assert res["ok"] is False and "FileNotFoundError" in res["error"]
    assert [r["round"] for r in led.rounds()] == [1]
    good = tmp_path / "good.py"
    good.write_text("def build(X, y):\n    pass\n")
    res2 = led.submit(2, good, "h2")
    assert res2["ok"] is True and res2["round"] == 2


def test_interrupted_round_leaves_no_dir_and_ledger_still_usable(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise KeyboardInterrupt

    led = _new(tmp_path)
    good = tmp_path / "good.py"
    good.write_text("def build(X, y):\n    pass\n")
    monkeypatch.setattr("corewsp.ledger.evaluate", boom)
    with pytest.raises(KeyboardInterrupt):
        led.submit(1, good, "h")
    assert not (led.path / "round_01").exists()
    assert not (led.path / "rounds.jsonl").exists()
    monkeypatch.setattr("corewsp.ledger.evaluate", _fake_evaluate)
    assert led.submit(1, good, "h")["ok"] is True


def test_relative_and_absolute_task_dir_in_arm_json(tmp_path):
    (tmp_path / "task").mkdir()
    led = Ledger.create(tmp_path / "run" / "ledger", tmp_path / "task", task_dir_ref="../../task")
    assert led.arm["task_dir"] == "../../task" and led.task_dir == (tmp_path / "task").resolve()
    old = Ledger.create(tmp_path / "old", tmp_path / "task")                  # absolute, as before
    assert old.task_dir == (tmp_path / "task").resolve()
