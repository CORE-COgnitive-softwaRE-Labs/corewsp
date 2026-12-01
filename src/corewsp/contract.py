"""Static contract checks for agent-written programs (port of the paper's harness/program.py, first half).

A program is one self-contained Python file defining `build(X: pandas.DataFrame, y: numpy.ndarray) -> dict`
(the network format is in `corewsp.network`). `static_check` rejects forbidden imports, names and constructs;
`load_program` runs the check, installs the import blocker and returns the `build` function.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.abc
import importlib.util
import sys
from pathlib import Path

# 'corewsp.network' is accepted next to the paper's 'harness.mlp' (instructions v1.1 name the new module).
ALLOWED_IMPORTS = {'numpy', 'pandas', 'math', 'collections', 'itertools', 'functools', 'json', 'scipy.special',
                   'harness.mlp', 'corewsp.network', '__future__', 'dataclasses', 'typing'}
FORBIDDEN_NAMES = {'linalg', 'lstsq', 'solve', 'inv', 'pinv', 'optimize', 'minimize', 'polyfit', 'polynomial',
                   'curve_fit', 'open', 'exec', 'eval', 'compile', '__import__', 'importlib', 'globals', 'locals',
                   'getattr', 'setattr', 'vars', 'os', 'sys', 'subprocess', 'pathlib', 'Path', 'load', 'loadtxt',
                   'read_parquet', 'read_csv', 'fromfile', 'memmap', 'random', 'default_rng', 'grad', 'backward'}
BLOCKED = {'sklearn', 'torch', 'jax', 'tabpfn', 'tabicl', 'catboost', 'lightgbm', 'xgboost', 'autogluon',
           'tabarena', 'openml', 'transformers', 'huggingface_hub', 'statsmodels', 'interpret'}
MAX_BUILD_SECONDS = 600.0


class ProgramError(ValueError):
    pass


class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise ImportError(f'CoreWSP contract: importing {fullname} is not allowed')


def install_blocker():
    if not any(isinstance(f, _Blocker) for f in sys.meta_path):
        sys.meta_path.insert(0, _Blocker())


def static_check(src):
    """Reject forbidden imports, names and constructs. Returns a list of problems (empty = accepted)."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f'syntax error: {e}']
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name not in ALLOWED_IMPORTS:
                    bad.append(f'line {node.lineno}: import {al.name} (allowed: {sorted(ALLOWED_IMPORTS)})')
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            if mod not in ALLOWED_IMPORTS:
                bad.append(f'line {node.lineno}: from {mod} import ... (allowed: {sorted(ALLOWED_IMPORTS)})')
            for al in node.names:
                if al.name in FORBIDDEN_NAMES:
                    bad.append(f'line {node.lineno}: name {al.name}')
        elif isinstance(node, ast.While):
            bad.append(f'line {node.lineno}: while loops are not allowed')
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            bad.append(f'line {node.lineno}: attribute .{node.attr}')
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            bad.append(f'line {node.lineno}: name {node.id}')
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build']
    if not fns:
        bad.append('no top-level function build(X, y)')
    return bad


def load_program(path):
    src = Path(path).read_text()
    bad = static_check(src)
    if bad:
        raise ProgramError('static check failed:\n' + '\n'.join(bad[:30]))
    install_blocker()
    digest = hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(f'corewsp_program_{digest}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build
