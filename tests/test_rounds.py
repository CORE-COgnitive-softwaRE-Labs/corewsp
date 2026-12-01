import json
import os
from pathlib import Path

import numpy as np
import pytest

from corewsp import network
from corewsp.contract import ProgramError
from corewsp.rounds import auc, evaluate, load_task, run_build, soft_auc

FIXTURES = Path(__file__).parent / "fixtures"
DIRS = sorted(
    [FIXTURES / "churn_split4", *sorted(p.parent for p in (FIXTURES / "paper_programs").glob("*/program.py"))]
)
PINNED = bool(os.environ.get("COREWSP_PINNED"))


def _require_data(d):
    if not (d / "X.parquet").exists():
        pytest.skip("fixture data missing: run tools/make_fixtures.py")


def test_auc_matches_rank_formula():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y, 1)  # rounding creates ties
    pos, neg = s[y == 1], s[y == 0]
    diff = pos[:, None] - neg[None, :]
    expected = ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg))
    assert abs(auc(y, s) - expected) < 1e-12


def test_soft_auc_equals_auc_on_hard_labels():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = np.round(rng.normal(size=400) + y, 1)
    assert abs(soft_auc(y.astype(float), s) - auc(y, s)) < 1e-12
    assert abs(auc(y.astype(float), s) - auc(y, s)) < 1e-12


def test_run_build_checks_network_and_times():
    import pandas as pd

    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    y = np.array([0, 1, 0, 1])
    net = {"pre": [{"kind": "num", "col": "a", "fill": 0.0}], "layers": [
        {"W": np.array([[1.0]]), "b": np.array([0.0])}]}
    got, size, secs = run_build(lambda X, y: net, X, y)
    assert got is net and size["input_width"] == 1 and secs >= 0
    with pytest.raises(network.NetError):
        run_build(lambda X, y: {"pre": [], "layers": []}, X, y)


def test_load_task_reads_directory():
    _require_data(DIRS[0])
    X, y, folds, meta = load_task(DIRS[0])
    assert len(X) == len(y) == len(folds) == meta["n_rows"]
    assert y.dtype == np.int64


def test_evaluate_rejects_nonfinite_logits(tmp_path):
    _require_data(DIRS[0])
    prog = tmp_path / "p.py"
    prog.write_text(
        "import numpy as np\n"
        "def build(X, y):\n"
        "    return {'pre': [{'kind': 'num', 'col': 'account_length', 'fill': 0.0}],"
        " 'layers': [{'W': np.array([[1e308]]), 'b': np.array([0.0])}]}\n"
    )
    with pytest.raises(ProgramError, match="non-finite"):
        evaluate(prog, DIRS[0])


@pytest.mark.parametrize("d", DIRS, ids=lambda d: d.name)
def test_paper_programs_reexecute(d):
    _require_data(d)
    summary = json.loads((d / "summary.json").read_text())
    out, oof, net = evaluate(d / "program.py", d, full=True)
    assert out["ok"] is True
    assert len(oof) == len(load_task(d)[1])
    stored = network.from_npz(d / "network.npz")
    if PINNED:
        assert net["pre"] == stored["pre"]
        assert out["cv_auc"] == summary["cv_auc"]
        assert out["fold_auc"] == summary["fold_auc"]
        assert out["network"] == summary["network"]
        assert out["flags"] == summary["flags"]
    else:
        assert abs(out["cv_auc"] - summary["cv_auc"]) <= 1e-9
        assert out["network"] == summary["network"]
    assert len(net["layers"]) == len(stored["layers"])
    for a, b in zip(net["layers"], stored["layers"]):
        if PINNED:
            assert np.array_equal(a["W"], b["W"]) and np.array_equal(a["b"], b["b"])
        else:
            np.testing.assert_allclose(a["W"], b["W"], rtol=1e-9)
            np.testing.assert_allclose(a["b"], b["b"], rtol=1e-9)
