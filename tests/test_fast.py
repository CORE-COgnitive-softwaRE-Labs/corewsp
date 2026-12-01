"""The vectorised implementation (corewsp.fast) gives the reference interpreter's logits (corewsp.network)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corewsp import network
from corewsp.fast import CompiledNet, compile_net
from corewsp.predict import CoreWSPNetwork

FIX = Path(__file__).parent / 'fixtures'
TOL = 1e-12


def _table(n=500, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n) * 100
    a[rng.random(n) < 0.1] = np.nan
    b = rng.integers(0, 5, n).astype(float)
    c = rng.choice(['x', 'y', 'z', 'w'], n).astype(object)
    c[rng.random(n) < 0.1] = None
    return pd.DataFrame({'a': a, 'b': b, 'c': c, 'flag': rng.random(n) < 0.5})


def _net():
    rng = np.random.default_rng(1)
    pre = [{'kind': 'num', 'col': 'a', 'fill': 0.5, 'clip': [-50, None], 'log1p': True, 'shift': 1.0, 'scale': 0.3},
           {'kind': 'num', 'col': 'b', 'fill': 0.0},
           {'kind': 'num', 'col': 'flag', 'fill': 0.0, 'scale': 2.0},
           {'kind': 'missing', 'col': 'a'},
           {'kind': 'missing', 'col': 'c'},
           {'kind': 'quantile', 'col': 'a', 'knots': [-100, -10, 0, 10, 100], 'fill': 0.5},
           {'kind': 'bins', 'col': 'b', 'edges': [1, 2.5, 4]},
           {'kind': 'bins', 'col': 'a', 'edges': [-1, 0, 1], 'nan_bin': True},
           {'kind': 'cat', 'col': 'c', 'table': {'x': [1, 0], 'y': [0, 1]}, 'default': [0.5, 0.5],
            'missing': [-1, -1]},
           {'kind': 'cat', 'col': 'c', 'table': {'z': [3.0]}, 'default': [0.0]}]
    width = sum(network.step_width(s) for s in pre)
    return {'pre': pre, 'layers': [{'W': rng.normal(size=(7, width)), 'b': rng.normal(size=7)},
                                   {'W': rng.normal(size=(1, 7)), 'b': rng.normal(size=1)}]}


def test_fast_equals_reference_every_step_kind():
    net, X = _net(), _table()
    ref = network.forward(net, X)
    fast = compile_net(net).forward(X)
    assert np.abs(fast - ref).max() <= TOL
    assert np.array_equal(compile_net(net).preprocess(X), network.preprocess(net, X))


def test_fast_rejects_what_the_reference_rejects():
    net = _net()
    with pytest.raises(network.NetError):
        compile_net(net).forward(_table().drop(columns=['b']))
    bad = dict(net, pre=[{'kind': 'num', 'col': 'c', 'fill': 0.0}])
    with pytest.raises(network.NetError):
        compile_net(bad).forward(_table())
    with pytest.raises(network.NetError):
        compile_net(dict(net, pre=[{'kind': 'bins', 'col': 'a', 'edges': [1, 1]}]))


def test_predict_uses_fast_with_reference_values():
    net, X = _net(), _table()
    m = CoreWSPNetwork(net)
    assert isinstance(m.fast, CompiledNet)
    assert np.abs(m.decision_function(X) - network.forward(net, X)).max() <= TOL


@pytest.mark.parametrize('d', sorted(p.parent for p in FIX.rglob('network.npz')), ids=lambda p: p.name)
def test_fast_equals_reference_on_fixture_networks(d):
    if not (d / 'X.parquet').is_file():
        pytest.skip('fixture data missing: run tools/make_fixtures.py')
    net, X = network.from_npz(d / 'network.npz'), pd.read_parquet(d / 'X.parquet')
    assert np.abs(compile_net(net).forward(X) - network.forward(net, X)).max() <= TOL
