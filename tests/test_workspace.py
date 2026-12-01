import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import corewsp
from corewsp import workspace
from corewsp.workspace import create_workspace, render_instructions

FIXTURES = Path(__file__).parent / "fixtures"
PAPER_CONTRACT = FIXTURES / "paper" / "CONTRACT.md"
PLACEHOLDERS = ("{TASK}", "{NROWS}", "{NCOLS}", "{POS}", "{ROUNDS}", "{ARM}")


def _task_dir(tmp_path, n=40):
    d = tmp_path / "toytask"
    d.mkdir()
    X = pd.DataFrame({"a": np.arange(n, dtype=float), "b": ["u", "v"] * (n // 2)})
    X.to_parquet(d / "X.parquet")
    np.save(d / "y.npy", (np.arange(n) % 2).astype(np.int64))
    np.save(d / "folds.npy", np.arange(n) % 5)
    meta = {"name": "toytask", "positive_class": "Yes", "n_rows": n, "columns": {"a": "numeric", "b": "categorical"}}
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "scratch.txt").write_text("not part of the task layout")
    return d


def test_workspace_has_no_heldout(tmp_path):
    task = _task_dir(tmp_path)
    ws = create_workspace(tmp_path / "runs" / "r1", task, "toytask", "Yes", 20, "claude")
    run = ws.parent
    assert ws == run / "workspace"
    assert (run / "heldout").is_dir() and not any((run / "heldout").iterdir())
    files = sorted(p.relative_to(ws).as_posix() for p in ws.rglob("*") if p.is_file())
    assert files == ["CONTRACT.md", "INSTRUCTIONS.md", "NOTES.md", "data/X.parquet", "data/folds.npy",
                     "data/meta.json", "data/y.npy"]
    for sub in ("rounds", "work", "queue"):
        assert (ws / sub).is_dir()
    # the workspace holds exactly the development rows and nothing from the sibling directories
    assert len(pd.read_parquet(ws / "data" / "X.parquet")) == 40
    assert not any("heldout" in p.parts or "ledger" in p.parts for p in ws.rglob("*"))
    assert (run / "ledger" / "arm.json").exists()


def test_run_json(tmp_path):
    task = _task_dir(tmp_path)
    ws = create_workspace(tmp_path / "r", task, "toytask", "Yes", 7, "some-agent")
    rj = json.loads((ws.parent / "run.json").read_text())
    assert {k: rj[k] for k in ("task", "positive_label", "max_rounds", "agent", "corewsp_version")} == {
        "task": "toytask", "positive_label": "Yes", "max_rounds": 7, "agent": "some-agent",
        "corewsp_version": corewsp.__version__}
    assert rj["created"]
    arm = json.loads((ws.parent / "ledger" / "arm.json").read_text())
    assert arm["max_rounds"] == 7 and arm["agent"] == "some-agent" and arm["task"] == "toytask"


def test_create_workspace_refuses_existing(tmp_path):
    task = _task_dir(tmp_path)
    create_workspace(tmp_path / "r", task, "toytask", "Yes", 20, "a")
    with pytest.raises(FileExistsError):
        create_workspace(tmp_path / "r", task, "toytask", "Yes", 20, "a")


def test_instructions_render(tmp_path):
    text = render_instructions("toytask", 40, 2, "Yes", 20)
    assert not any(p in text for p in PLACEHOLDERS)
    assert "at most 20 rounds" in text and "corewsp round" in text and "corewsp lock" in text
    assert "toytask" in text and "(40 development rows, 2 columns)" in text and "(1 = 'Yes')" in text
    task = _task_dir(tmp_path)
    ws = create_workspace(tmp_path / "r", task, "toytask", "Yes", 20, "a")
    assert (ws / "INSTRUCTIONS.md").read_text() == text


def test_instructions_have_no_private_paths():
    text = render_instructions("t", 1, 1, "p", 1)
    for bad in ("/home", "login", "harness/", "docs/CONTRACT", "data/dev"):
        assert bad not in text


def test_contract_verbatim(tmp_path):
    packaged = Path(workspace.__file__).parent / "docs" / "CONTRACT.md"
    assert packaged.read_bytes() == PAPER_CONTRACT.read_bytes()
    task = _task_dir(tmp_path)
    ws = create_workspace(tmp_path / "r", task, "toytask", "Yes", 20, "a")
    assert (ws / "CONTRACT.md").read_bytes() == PAPER_CONTRACT.read_bytes()


def test_contract_changes_diff_matches_template():
    doc = (Path(workspace.__file__).parents[2] / "docs" / "contract-changes.md")
    if not doc.exists():
        pytest.skip("not running from a source checkout")
    lines = doc.read_text().split("```diff\n")[1].split("\n```")[0].splitlines()
    template = workspace.TEMPLATE_PATH.read_text().splitlines()
    added = [ln[1:] for ln in lines if ln.startswith("+") and not ln.startswith("+++")]
    assert added and all(ln in template for ln in added)
    assert lines[0] == "--- paper/PROGRAMMER.template.md" and lines[1] == "+++ src/corewsp/templates/INSTRUCTIONS.md"


def test_arm_json_names_no_host_path(tmp_path):
    from corewsp.ledger import Ledger
    task = _task_dir(tmp_path)
    ws = create_workspace(tmp_path / "r", task, "toytask", "Yes", 20, "a")
    arm = json.loads((ws.parent / "ledger" / "arm.json").read_text())
    assert arm["task_dir"] == "../task" and str(tmp_path) not in json.dumps(arm)
    assert sorted(p.name for p in (ws.parent / "task").iterdir()) == ["X.parquet", "folds.npy", "meta.json", "y.npy"]
    assert Ledger(ws.parent / "ledger").task_dir == (ws.parent / "task").resolve()
    moved = tmp_path / "moved"
    ws.parent.rename(moved)                         # a run directory can be moved
    assert Ledger(moved / "ledger").task_dir == (moved / "task").resolve()
