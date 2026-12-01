import json
import threading
from pathlib import Path

import pytest

from corewsp.ledger import Ledger, LedgerError
from corewsp.queue import QueueServer, client_lock, client_round
from corewsp.workspace import create_workspace

FIXTURES = Path(__file__).parent / "fixtures"
FIX = FIXTURES / "churn_split4"


def _require_data():
    if not (FIX / "X.parquet").exists():
        pytest.skip("fixture data missing: run tools/make_fixtures.py")


class StubLedger:
    """Records calls; a round with an even number is refused like a ledger would."""

    def __init__(self):
        self.calls = []
        self.locked = False

    def submit(self, round, program, hypothesis):
        self.calls.append(("round", round, Path(program), hypothesis))
        if round % 2 == 0:
            raise LedgerError("next round must be odd")
        return {"round": round, "ok": True, "cv_auc": 0.5}

    def lock(self, reason):
        self.calls.append(("lock", reason))
        return {"selected_round": 1, "reason": reason}


def _ws(tmp_path):
    ws = tmp_path / "workspace"
    for d in ("rounds", "queue"):
        (ws / d).mkdir(parents=True)
    return ws


def _req(ws, name, obj):
    (ws / "queue" / f"{name}.request.json").write_text(json.dumps(obj))


def _done(ws, name):
    return json.loads((ws / "queue" / f"{name}.done.json").read_text())


def test_queue_round_then_lock(tmp_path):
    _require_data()
    ws = create_workspace(tmp_path / "run", FIX, "churn_split4", "Yes", 20, "test")
    (ws / "rounds" / "round_01.py").write_text((FIX / "program.py").read_text())
    srv = QueueServer(ws, Ledger(ws.parent / "ledger"))
    _req(ws, "r01", {"action": "round", "round": 1, "program": "rounds/round_01.py", "hypothesis": "zero-shot"})
    done = srv.poll_once()
    assert len(done) == 1
    d = _done(ws, "r01")
    assert d["request"]["round"] == 1 and "error" not in d and d["seconds"] >= 0
    assert d["result"]["ok"] and 0.5 < d["result"]["cv_auc"] <= 1
    assert done[0] == d
    assert (ws.parent / "ledger" / "round_01" / "summary.json").exists()
    assert not list((ws / "queue").glob("*.claimed.json")) and not list((ws / "queue").glob("*.request.json"))
    _req(ws, "lock", {"action": "lock", "reason": "done"})
    srv.poll_once()
    d = _done(ws, "lock")
    assert d["result"]["selected_round"] == 1 and d["result"]["reason"] == "done"
    assert (ws.parent / "ledger" / "selection.json").exists()
    # nothing pending: no work
    assert srv.poll_once() == []


@pytest.mark.parametrize("program", ["../x.py", "rounds/../x.py", "/etc/passwd", "rounds", "rounds/missing.py",
                                     "x.py", "queue/../../x.py"])
def test_queue_rejects_outside_program(tmp_path, program):
    ws = _ws(tmp_path)
    (tmp_path / "x.py").write_text("")
    (ws / "x.py").write_text("")
    led = StubLedger()
    _req(ws, "r01", {"action": "round", "round": 1, "program": program, "hypothesis": "h"})
    QueueServer(ws, led).poll_once()
    d = _done(ws, "r01")
    assert "error" in d and "result" not in d and d["request"]["program"] == program
    assert led.calls == []


def test_queue_rejects_symlink_out_of_rounds(tmp_path):
    ws = _ws(tmp_path)
    (tmp_path / "evil.py").write_text("")
    (ws / "rounds" / "round_01.py").symlink_to(tmp_path / "evil.py")
    led = StubLedger()
    _req(ws, "r01", {"action": "round", "round": 1, "program": "rounds/round_01.py", "hypothesis": "h"})
    QueueServer(ws, led).poll_once()
    assert "error" in _done(ws, "r01") and led.calls == []


def test_queue_rejects_real_ledger_round(tmp_path):
    ws = create_workspace(tmp_path / "run", _task(tmp_path), "toytask", "Yes", 20, "t")
    _req(ws, "r01", {"action": "round", "round": 1, "program": "../x.py", "hypothesis": "h"})
    QueueServer(ws, Ledger(ws.parent / "ledger")).poll_once()
    assert "error" in _done(ws, "r01")
    assert Ledger(ws.parent / "ledger").rounds() == []


def _task(tmp_path):
    from test_workspace import _task_dir
    return _task_dir(tmp_path)


@pytest.mark.parametrize("req", [{"action": "nope"}, {"round": 1}, {"action": "round", "round": "x",
                                  "program": "rounds/a.py", "hypothesis": "h"}, [1, 2], "str"])
def test_queue_invalid_requests(tmp_path, req):
    ws = _ws(tmp_path)
    (ws / "rounds" / "a.py").write_text("")
    led = StubLedger()
    _req(ws, "r01", req)
    QueueServer(ws, led).poll_once()
    assert "error" in _done(ws, "r01") and led.calls == []


def test_queue_unreadable_request(tmp_path):
    ws = _ws(tmp_path)
    (ws / "queue" / "r01.request.json").write_text("{not json")
    QueueServer(ws, StubLedger()).poll_once()
    assert "unreadable request" in _done(ws, "r01")["error"]
    assert not list((ws / "queue").glob("*.claimed.json"))


def test_queue_ledger_error_is_reported(tmp_path):
    ws = _ws(tmp_path)
    (ws / "rounds" / "round_02.py").write_text("")
    _req(ws, "r02", {"action": "round", "round": 2, "program": "rounds/round_02.py", "hypothesis": "h"})
    QueueServer(ws, StubLedger()).poll_once()
    assert _done(ws, "r02")["error"] == "next round must be odd"


def test_queue_processes_in_name_order_and_truncates_text(tmp_path):
    ws = _ws(tmp_path)
    for n in (3, 1, 5):
        (ws / "rounds" / f"round_{n:02d}.py").write_text("")
        _req(ws, f"r{n:02d}", {"action": "round", "round": n, "program": f"rounds/round_{n:02d}.py",
                               "hypothesis": "h" * 3000})
    _req(ws, "lock", {"action": "lock", "reason": "r" * 3000})
    led = StubLedger()
    done = QueueServer(ws, led).poll_once()
    assert [c[0] for c in led.calls] == ["lock", "round", "round", "round"]   # 'lock' sorts before 'r..'
    assert [c[1] for c in led.calls[1:]] == [1, 3, 5]
    assert len(led.calls[1][3]) == 2000 and len(led.calls[0][1]) == 2000
    assert len(done) == 4


def test_client_roundtrip_and_stale_done(tmp_path):
    ws = _ws(tmp_path)
    (ws / "rounds" / "round_01.py").write_text("")
    q = ws / "queue"
    srv = QueueServer(ws, StubLedger())
    stop = threading.Event()

    def serve():
        while not stop.is_set():
            srv.poll_once()
            stop.wait(0.02)

    t = threading.Thread(target=serve)
    t.start()
    try:
        bad = client_round(q, 1, "../x.py", "h", timeout=10, poll=0.02)
        assert "error" in bad                      # rejected; the done file stays until the same round is requested again
        assert (q / "r01.done.json").exists()
        ok = client_round(q, 1, "rounds/round_01.py", "h", timeout=10, poll=0.02)
        assert ok["result"]["ok"] and ok["request"]["program"] == "rounds/round_01.py"
        lk = client_lock(q, "done", timeout=10, poll=0.02)
        assert lk["result"]["reason"] == "done"
    finally:
        stop.set()
        t.join()
    assert not list(q.glob("*.tmp")) and not list(q.glob("*.request.json"))


def test_client_times_out_and_refuses_pending(tmp_path):
    q = _ws(tmp_path) / "queue"
    with pytest.raises(TimeoutError):
        client_round(q, 1, "rounds/round_01.py", "h", timeout=0.2, poll=0.05)
    assert json.loads((q / "r01.request.json").read_text())["hypothesis"] == "h"
    with pytest.raises(RuntimeError, match="already pending"):
        client_round(q, 1, "rounds/round_01.py", "h", timeout=0.2, poll=0.05)
    with pytest.raises(TimeoutError):
        client_lock(q, "x", timeout=0.2, poll=0.05)


# --- the queue directory is agent-controlled: the server never follows links or crashes on odd entries ---

def test_symlinked_request_is_not_read_or_echoed(tmp_path):
    ws = _ws(tmp_path)
    secret = tmp_path / "heldout.json"
    secret.write_text(json.dumps({"action": "lock", "reason": "TOPSECRET"}))
    (ws / "queue" / "r01.request.json").symlink_to(secret)
    led = StubLedger()
    done = QueueServer(ws, led).poll_once()
    assert led.calls == [] and "error" in _done(ws, "r01") and "request" not in done[0]
    assert "TOPSECRET" not in (ws / "queue" / "r01.done.json").read_text()
    assert secret.exists() and not list((ws / "queue").glob("*.claimed.json"))


def test_directory_and_fifo_requests_do_not_crash_server(tmp_path):
    import os
    ws = _ws(tmp_path)
    (ws / "queue" / "r01.request.json").mkdir()
    (ws / "queue" / "r01.request.json" / "x").write_text("1")
    os.mkfifo(ws / "queue" / "r02.request.json")
    (ws / "queue" / "r03.claimed.json").mkdir()          # planted claim target
    (ws / "queue" / "r03.claimed.json" / "x").write_text("1")
    _req(ws, "r03", {"action": "lock", "reason": "x"})
    (ws / "queue" / "r04.done.json").mkdir()             # planted result path
    (ws / "queue" / "r04.done.json" / "x").write_text("1")
    _req(ws, "r04", {"action": "lock", "reason": "x"})
    led = StubLedger()
    done = QueueServer(ws, led).poll_once()
    assert len(done) == 4
    for n in ("r01", "r02", "r03"):
        assert "error" in _done(ws, n)
    assert _done(ws, "r04")["result"]["reason"] == "x" and led.calls == [("lock", "x")]
    assert not list((ws / "queue").glob("*.request.json")) and not list((ws / "queue").glob("*.claimed.json"))


def test_planted_temp_symlink_is_not_written_through(tmp_path, monkeypatch):
    from corewsp import queue as q
    ws = _ws(tmp_path)
    victim = tmp_path / "arm.json"
    victim.write_text("ORIGINAL")
    tokens = iter(["aaaa", "bbbb", "cccc"])
    monkeypatch.setattr(q.secrets, "token_hex", lambda n: next(tokens))
    (ws / "queue" / ".r01.done.json.aaaa.tmp").symlink_to(victim)   # the first name the server would try
    _req(ws, "r01", {"action": "lock", "reason": "x"})
    QueueServer(ws, StubLedger()).poll_once()
    assert victim.read_text() == "ORIGINAL"
    assert _done(ws, "r01")["result"]["reason"] == "x"
    assert not (ws / "queue" / ".r01.done.json.bbbb.tmp").exists()


def test_program_is_copied_privately_and_links_are_refused(tmp_path):
    ws = _ws(tmp_path)
    (ws / "rounds" / "round_01.py").write_text("print('hi')")
    seen = {}

    class Spy(StubLedger):
        def submit(self, round, program, hypothesis):
            seen["path"], seen["text"] = Path(program), Path(program).read_text()
            return super().submit(round, program, hypothesis)

    _req(ws, "r01", {"action": "round", "round": 1, "program": "rounds/round_01.py", "hypothesis": "h"})
    QueueServer(ws, Spy()).poll_once()
    assert seen["text"] == "print('hi')" and ws.resolve() not in seen["path"].resolve().parents
    assert not seen["path"].exists()                       # the private copy is cleaned up

    # a link as a component or as the file itself is refused, wherever it points
    other = tmp_path / "other"
    other.mkdir()
    (other / "p.py").write_text("x")
    (ws / "rounds" / "linkdir").symlink_to(other, target_is_directory=True)
    (ws / "rounds" / "inner.py").symlink_to(other / "p.py")
    (ws / "rounds" / "sub").mkdir()
    (ws / "rounds" / "sub" / "ok.py").write_text("y")
    led = StubLedger()
    for i, prog in enumerate(["rounds/linkdir/p.py", "rounds/inner.py"], start=3):
        _req(ws, f"r{i:02d}", {"action": "round", "round": i, "program": prog, "hypothesis": "h"})
    _req(ws, "r05", {"action": "round", "round": 5, "program": "rounds/sub/./ok.py", "hypothesis": "h"})
    QueueServer(ws, led).poll_once()
    assert "error" in _done(ws, "r03") and "error" in _done(ws, "r04") and "result" in _done(ws, "r05")
    assert [c[1] for c in led.calls] == [5]


def test_rounds_dir_replaced_by_symlink_is_refused(tmp_path):
    ws = _ws(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "p.py").write_text("x")
    (ws / "rounds").rmdir()
    (ws / "rounds").symlink_to(other, target_is_directory=True)
    _req(ws, "r01", {"action": "round", "round": 1, "program": "rounds/p.py", "hypothesis": "h"})
    led = StubLedger()
    QueueServer(ws, led).poll_once()
    assert "error" in _done(ws, "r01") and led.calls == []


# --- fix round 2: the server outlives any request ---

def test_deeply_nested_json_request_does_not_crash_server(tmp_path):
    ws = _ws(tmp_path)
    (ws / "queue" / "r01.request.json").write_text("[" * 100000 + "]" * 100000)
    _req(ws, "r02", {"action": "lock", "reason": "x"})
    led = StubLedger()
    done = QueueServer(ws, led).poll_once()
    assert len(done) == 2 and "error" in _done(ws, "r01") and _done(ws, "r02")["result"]["reason"] == "x"
    assert not list((ws / "queue").glob("*.claimed.json")) and not list((ws / "queue").glob("*.request.json"))


def test_unserialisable_result_still_gets_an_answer(tmp_path):
    ws = _ws(tmp_path)

    class Odd(StubLedger):
        def lock(self, reason):
            return {"bad": object()}                 # json.dumps raises TypeError

    _req(ws, "lock", {"action": "lock", "reason": "x"})
    QueueServer(ws, Odd()).poll_once()
    assert "not serialisable" in _done(ws, "lock")["error"]


def test_done_path_replanted_during_retry_does_not_crash(tmp_path, monkeypatch):
    from corewsp import queue as q
    ws = _ws(tmp_path)
    (ws / "queue" / "r01.done.json").mkdir()
    (ws / "queue" / "r01.done.json" / "x").write_text("1")
    _req(ws, "r01", {"action": "lock", "reason": "x"})
    _req(ws, "r02", {"action": "lock", "reason": "y"})
    real = q._remove

    def replanting(dirfd, name):                 # the agent re-creates the directory right after every cleanup
        real(dirfd, name)
        if name == "r01.done.json":
            (ws / "queue" / name).mkdir(exist_ok=True)
    monkeypatch.setattr(q, "_remove", replanting)
    led = StubLedger()
    done = QueueServer(ws, led).poll_once()      # must not raise
    assert len(done) == 2 and done[1]["result"]["reason"] == "y"
    assert _done(ws, "r02")["result"]["reason"] == "y"
    assert not list((ws / "queue").glob("*.claimed.json")) and not list((ws / "queue").glob("*.request.json"))
    assert QueueServer(ws, led).poll_once() == []   # nothing is retried forever


def test_all_writes_failing_still_does_not_raise(tmp_path, monkeypatch):
    from corewsp import queue as q
    ws = _ws(tmp_path)
    _req(ws, "r01", {"action": "lock", "reason": "x"})

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(q, "_atomic_write", boom)
    assert len(QueueServer(ws, StubLedger()).poll_once()) == 1
    assert not list((ws / "queue").glob("*.claimed.json")) and not list((ws / "queue").glob("*.request.json"))


def test_queue_replaced_by_symlink_is_not_served(tmp_path):
    ws = _ws(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "r01.request.json").write_text(json.dumps({"action": "lock", "reason": "x"}))
    (ws / "queue").rmdir()
    (ws / "queue").symlink_to(other, target_is_directory=True)
    led = StubLedger()
    out = QueueServer(ws, led).poll_once()       # must not raise
    assert len(out) == 1 and "error" in out[0] and "request" not in out[0]
    assert led.calls == []
    assert sorted(p.name for p in other.iterdir()) == ["r01.request.json"]   # nothing read, claimed or written
