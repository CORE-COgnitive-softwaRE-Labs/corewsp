import importlib
import sys
from pathlib import Path

import pytest

from corewsp import contract
from corewsp.contract import ProgramError, install_blocker, load_program, static_check

FIXTURES = Path(__file__).parent / "fixtures"
PROGRAMS = sorted(
    [FIXTURES / "churn_split4" / "program.py", *sorted((FIXTURES / "paper_programs").glob("*/program.py"))]
)

BUILD = "\ndef build(X, y):\n    return {}\n"


@pytest.mark.parametrize(
    "src",
    [
        "import sklearn\n" + BUILD,
        "from numpy.linalg import solve\n" + BUILD,
        "def build(X, y):\n    while True:\n        pass\n",
        "import numpy as np\ndef build(X, y):\n    return np.linalg.lstsq(X, y)\n",
        "def build(X, y):\n    open('x')\n",
        "import numpy as np\ndef build(X, y):\n    return getattr(np, 'x')\n",
        "import numpy as np\n",
        "def build(:\n",
    ],
    ids=["sklearn", "from-linalg", "while", "lstsq", "open", "getattr", "no-build", "syntax"],
)
def test_static_check_rejects(src):
    assert len(static_check(src)) >= 1


def test_static_check_accepts_paper_programs():
    assert len(PROGRAMS) >= 3
    for p in PROGRAMS:
        assert static_check(p.read_text()) == [], p


def test_static_check_accepts_both_network_module_names():
    for mod in ("harness.mlp", "corewsp.network"):
        assert static_check(f"import {mod}\n" + BUILD) == []
        assert static_check(f"from {mod} import forward\n" + BUILD) == []


def test_constants_verbatim():
    assert contract.MAX_BUILD_SECONDS == 600.0
    assert "sklearn" in contract.BLOCKED and "tabpfn" in contract.BLOCKED
    assert "harness.mlp" in contract.ALLOWED_IMPORTS
    assert "linalg" in contract.FORBIDDEN_NAMES


def test_blocker():
    install_blocker()
    install_blocker()  # idempotent
    assert sum(isinstance(f, type(sys.meta_path[0])) for f in sys.meta_path) == 1
    with pytest.raises(ImportError, match="not allowed") as e:
        importlib.import_module("sklearn")
    assert "CoreWSP contract: importing sklearn is not allowed" in str(e.value)


def test_load_program_rejects_and_names_module(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import sklearn\n" + BUILD)
    with pytest.raises(ProgramError, match="static check failed"):
        load_program(bad)
    ok = tmp_path / "ok.py"
    ok.write_text(BUILD)
    build = load_program(ok)
    assert build.__module__.startswith("corewsp_program_")
