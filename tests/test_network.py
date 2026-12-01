import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corewsp import network
from corewsp.network import NetError, check, forward, from_npz, to_npz

FIX = Path(__file__).parent / "fixtures" / "churn_split4"


def _require_data():
    if not (FIX / "X.parquet").exists():
        pytest.skip("fixture data missing: run tools/make_fixtures.py")


def test_from_npz_roundtrip(tmp_path):
    net = from_npz(FIX / "network.npz")
    to_npz(net, tmp_path / "again.npz")
    again = from_npz(tmp_path / "again.npz")
    assert again["pre"] == net["pre"]
    assert len(again["layers"]) == len(net["layers"])
    for a, b in zip(net["layers"], again["layers"]):
        np.testing.assert_array_equal(a["W"], b["W"])
        np.testing.assert_array_equal(a["b"], b["b"])


def test_churn_forward_matches_summary_network():
    _require_data()
    X = pd.read_parquet(FIX / "X.parquet")
    net = from_npz(FIX / "network.npz")
    summary = json.loads((FIX / "summary.json").read_text())
    info = check(net, set(X.columns))
    assert info == summary["network"]
    assert info["nonzero"] == 19
    assert info["hidden_widths"] == [3]
    logit = forward(net, X)
    assert logit.shape == (len(X),)
    assert np.all(np.isfinite(logit))


def test_harness_alias():
    import harness.mlp as m

    assert m.forward is network.forward
    for name in ("KINDS", "MAX_PARAMS", "NetError", "preprocess", "check", "to_npz", "from_npz"):
        assert getattr(m, name) is getattr(network, name)
    # private helpers that paper programs may use
    for name in ("_numeric", "_missing", "_vec"):
        assert getattr(m, name) is getattr(network, name)


def test_check_rejects_unknown_column():
    net = {
        "pre": [{"kind": "num", "col": "nope", "fill": 0.0}],
        "layers": [{"W": np.ones((1, 1)), "b": np.zeros(1)}],
    }
    with pytest.raises(NetError):
        check(net, {"a", "b"})
