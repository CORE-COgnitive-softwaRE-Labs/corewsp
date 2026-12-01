from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corewsp import network
from corewsp.data import binarize, dev_folds, from_csv, prepare_frame, write_task
from corewsp.rounds import load_task
from corewsp.tabarena import BINARY_TASKS

FIXTURES = Path(__file__).parent / "fixtures"


def _require_data(d):
    if not (d / "X.parquet").exists():
        pytest.skip("fixture data missing: run tools/make_fixtures.py")


def test_dev_folds_match_paper():
    d = FIXTURES / "churn_split4"
    _require_data(d)
    y = np.load(d / "y.npy")
    folds = dev_folds(y, "wsp-dt:churn_split4")
    assert folds.dtype == np.int8
    assert np.array_equal(folds, np.load(d / "folds.npy"))


def test_binarize_sorted_second_label():
    y = pd.Series(["no", "yes", "yes", "no", "no"])
    y01, labels, positive = binarize(y)
    assert labels == ["no", "yes"] and positive == "yes"
    assert y01.tolist() == [0, 1, 1, 0, 0] and y01.dtype == np.int8
    y01, labels, positive = binarize(y, positive="no")
    assert labels == ["no", "yes"] and positive == "no"
    assert y01.tolist() == [1, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="maybe"):
        binarize(y, positive="maybe")


def test_binarize_errors(tmp_path, capsys):
    with pytest.raises(ValueError, match=r"2 distinct.*'a'.*'b'.*'c'"):
        binarize(pd.Series(["a", "b", "c", "a"]))
    with pytest.raises(ValueError, match="found 1"):
        binarize(pd.Series(["a", "a"]))
    # missing target values: dropped by from_csv and counted
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({"x": rng.normal(size=n), "t": ["p", "q"] * (n // 2)})
    df.loc[[0, 1, 2], "t"] = None
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    out = from_csv(csv, "t", None, tmp_path / "out", "demo")
    assert "dropped 3 rows" in capsys.readouterr().out
    X, y, folds, meta = load_task(out)
    assert len(X) == len(y) == len(folds) == n - 3 and meta["n_rows"] == n - 3
    # a third label hidden among the rows names all three labels
    df.loc[3, "t"] = "r"
    df.to_csv(csv, index=False)
    with pytest.raises(ValueError, match=r"'p'.*'q'.*'r'"):
        from_csv(csv, "t", None, tmp_path / "out2", "demo")
    assert not (tmp_path / "out2").exists()


def test_too_few_per_class(tmp_path):
    y = np.array([1] * 4 + [0] * 50)
    with pytest.raises(ValueError, match="need ≥5 rows of each class for 5 folds"):
        dev_folds(y, "corewsp:tiny")
    df = pd.DataFrame({"x": np.arange(54.0), "t": ["pos"] * 4 + ["neg"] * 50})
    csv = tmp_path / "t.csv"
    df.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="need ≥5 rows of each class for 5 folds"):
        from_csv(csv, "t", "pos", tmp_path / "out", "tiny")
    assert not (tmp_path / "out").exists()


def test_prepare_frame_types():
    df = pd.DataFrame(
        {
            "b": [True, False, True, False],
            "o": ["a", None, "b", "a"],
            "mixed": [1, "x", None, 2.5],
            "allnan": [np.nan] * 4,
            "n": [1.0, np.nan, 3.0, 4.0],
            "i": [1, 2, 3, 4],
            "cat": pd.Categorical(["u", "v", None, "u"]),
        }
    )
    X, kinds = prepare_frame(df)
    assert kinds == {
        "b": "categorical", "o": "categorical", "mixed": "categorical", "allnan": "numeric",
        "n": "numeric", "i": "numeric", "cat": "categorical",
    }
    assert X["b"].tolist() == ["True", "False", "True", "False"]
    assert X["mixed"].fillna("<NA>").tolist() == ["1", "x", "<NA>", "2.5"]
    assert X["cat"].fillna("<NA>").tolist() == ["u", "v", "<NA>", "u"]
    assert X["o"].fillna("<NA>").tolist() == ["a", "<NA>", "b", "a"]
    assert X["o"].isna().tolist() == [False, True, False, False]
    for c in ("allnan", "n", "i"):
        assert X[c].dtype == np.float64
    assert X["allnan"].isna().all()
    # a trivial network over the numeric columns passes the frozen checker and runs
    num = [c for c, k in kinds.items() if k == "numeric"]
    net = {
        "pre": [{"kind": "num", "col": c, "fill": 0.0} for c in num],
        "layers": [{"W": np.ones((1, len(num))), "b": np.zeros(1)}],
    }
    network.check(net, set(X.columns))
    assert np.all(np.isfinite(network.forward(net, X)))
    # categorical columns work through "cat" steps too
    net["pre"].append({"kind": "cat", "col": "mixed", "table": {"1": [1.0]}, "default": [0.0]})
    net["layers"][0]["W"] = np.ones((1, len(num) + 1))
    network.check(net, set(X.columns))
    assert np.all(np.isfinite(network.forward(net, X)))


def test_prepare_frame_duplicate_columns():
    df = pd.DataFrame([[1, 2, 3]], columns=["a", "b", "a"])
    with pytest.raises(ValueError, match=r"duplicate column names.*'a'"):
        prepare_frame(df)


def test_from_csv_duplicate_header_and_awkward_columns(tmp_path):
    rng = np.random.default_rng(1)
    n = 40
    rows = ["x,y,x,flag,empty,mix,target"]
    for i in range(n):
        rows.append(f"{i},{rng.normal():.3f},{i * 2},{'true' if i % 3 else 'false'},,{i if i % 2 else 'q'},{i % 2}")
    csv = tmp_path / "dup.csv"
    csv.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match=r"duplicate column names.*'x'"):
        from_csv(csv, "target", None, tmp_path / "o", "dup")
    # without the duplicate: typed as in the paper export, all-NaN column stays numeric, network.check works
    rows[0] = "x,y,x2,flag,empty,mix,target"
    csv.write_text("\n".join(rows) + "\n")
    out = from_csv(csv, "target", None, tmp_path / "o", "awk")
    X, _y, _folds, meta = load_task(out)
    assert meta["columns"] == {
        "x": "numeric", "y": "numeric", "x2": "numeric", "flag": "categorical", "empty": "numeric",
        "mix": "categorical",
    }
    assert X["empty"].isna().all()
    assert meta["missing_share"] == {"empty": 1.0}
    num = [c for c, k in meta["columns"].items() if k == "numeric"]
    net = {
        "pre": [{"kind": "num", "col": c, "fill": 0.0} for c in num],
        "layers": [{"W": np.zeros((1, len(num))), "b": np.zeros(1)}],
    }
    network.check(net, set(X.columns))


def test_from_csv_layout_and_meta(tmp_path):
    rng = np.random.default_rng(2)
    n = 100
    df = pd.DataFrame({"a": rng.normal(size=n), "c": rng.choice(["u", "v", None], n), "t": rng.choice(["no", "yes"], n)})
    csv = tmp_path / "in.csv"
    df.to_csv(csv, index=False)
    out = from_csv(csv, "t", None, tmp_path / "tasks", "mine")
    assert out == tmp_path / "tasks" / "mine"
    assert sorted(p.name for p in out.iterdir()) == ["X.parquet", "folds.npy", "meta.json", "y.npy"]
    X, y, folds, meta = load_task(out)
    assert list(X.columns) == ["a", "c"]
    assert meta["name"] == "mine" and meta["target"] == "t"
    assert meta["positive_class"] == "yes" and meta["negative_class"] == "no"
    assert meta["n_folds"] == 5 and meta["n_rows"] == n
    assert "openml_task_id" not in meta and "split" not in meta
    assert np.array_equal(folds, dev_folds(y, "corewsp:mine"))
    assert set(np.unique(folds)) == {0, 1, 2, 3, 4}
    with pytest.raises(ValueError, match="target"):
        from_csv(csv, "missing_col", None, tmp_path / "tasks", "other")


def test_write_task_roundtrip(tmp_path):
    X = pd.DataFrame({"a": np.arange(30.0)})
    y = np.array([0, 1] * 15, np.int8)
    write_task(tmp_path / "t", X, y, "k", {"name": "t"})
    X2, y2, folds, meta = load_task(tmp_path / "t")
    pd.testing.assert_frame_equal(X2, X)
    assert np.array_equal(y2, y) and np.array_equal(folds, dev_folds(y, "k")) and meta == {"name": "t"}


def test_tabarena_table():
    assert len(BINARY_TASKS) == 30
    assert len({r[0] for r in BINARY_TASKS}) == 30
    assert len({r[1] for r in BINARY_TASKS}) == 30
    names = {n: (tid, tgt) for n, tid, tgt in BINARY_TASKS}
    assert names["churn"] == (363623, "CustomerChurned")
    assert names["credit-g"][0] == 363626
    assert all(isinstance(tid, int) and tgt for _, tid, tgt in BINARY_TASKS)


def test_tabarena_export_rejects_unknown_task(tmp_path):
    from corewsp import tabarena

    with pytest.raises(ValueError, match="not-a-task"):
        tabarena.export("not-a-task", 0, tmp_path / "d", tmp_path / "t")


def test_from_csv_categorical_columns(tmp_path):
    n = 40
    df = pd.DataFrame({"plan": [0, 1] * (n // 2), "code": [408, 415, 510, 408] * (n // 4),
                       "x": np.arange(n, dtype=float), "t": ["a", "b"] * (n // 2)})
    csv = tmp_path / "c.csv"
    df.to_csv(csv, index=False)
    plain = from_csv(csv, "t", None, tmp_path / "o", "plain")
    X, _, _, meta = load_task(plain)
    assert meta["columns"]["plan"] == "numeric" and X["plan"].iloc[1] == 1.0    # a CSV carries no types
    cat = from_csv(csv, "t", None, tmp_path / "o", "cat", categorical=["plan", "code"])
    X, _, _, meta = load_task(cat)
    assert meta["columns"] == {"plan": "categorical", "code": "categorical", "x": "numeric"}
    assert X["plan"].iloc[1] == "1" and X["code"].iloc[1] == "415"
    with pytest.raises(ValueError, match="categorical columns \\['nope'\\]"):
        from_csv(csv, "t", None, tmp_path / "o", "bad", categorical=["nope"])
    assert not (tmp_path / "o" / "bad").exists()
