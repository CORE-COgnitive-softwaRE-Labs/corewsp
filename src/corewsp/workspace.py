"""Agent workspace and run directory.

A run lives in `runs/<name>/`:

    workspace/   the agent's working directory: INSTRUCTIONS.md, CONTRACT.md, data/ (development rows only),
                 rounds/ (programs), work/ (scratch), queue/ (requests and results), NOTES.md
    task/        the ledger's private copy of the development rows (the ledger scores against it)
    ledger/      the round ledger (`corewsp.ledger.Ledger`); readable by the agent, written by the harness only
    heldout/     reserved for rows the agent must never see; kept outside `workspace/`, never read by the agent
    run.json     task, positive label, budget, agent, creation time, corewsp version
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import corewsp
from corewsp.ledger import Ledger

_HERE = Path(__file__).parent
CONTRACT_PATH = _HERE / 'docs' / 'CONTRACT.md'
TEMPLATE_PATH = _HERE / 'templates' / 'INSTRUCTIONS.md'
TASK_FILES = ('X.parquet', 'y.npy', 'folds.npy', 'meta.json')


def render_instructions(task, n_rows, n_cols, positive, max_rounds):
    """The agent instructions (v1.1 of the paper's PROGRAMMER template) with its placeholders filled in."""
    text = TEMPLATE_PATH.read_text()
    for key, value in (('{TASK}', task), ('{NROWS}', n_rows), ('{NCOLS}', n_cols), ('{POS}', positive),
                       ('{ROUNDS}', max_rounds)):
        text = text.replace(key, str(value))
    return text


def create_workspace(run_dir, task_dir, task_name, positive_label, max_rounds, agent):
    """Create `run_dir` (workspace/, ledger/, heldout/, run.json) for one agent on one task; return `workspace/`.

    Only the four task files are copied into `workspace/data/`. The ledger scores against a second, private copy in
    `run_dir/task/` (arm.json stores the relative path `../task`), so the agent cannot influence scoring by editing
    its copy and arm.json names no host path.
    """
    run_dir, task_dir = Path(run_dir), Path(task_dir)
    ws = run_dir / 'workspace'
    if ws.exists():
        raise FileExistsError(f'{ws} already exists')
    meta = json.loads((task_dir / 'meta.json').read_text())
    (ws / 'data').mkdir(parents=True)
    (run_dir / 'task').mkdir()
    for name in TASK_FILES:
        shutil.copy(task_dir / name, ws / 'data' / name)
        shutil.copy(task_dir / name, run_dir / 'task' / name)
    for sub in ('rounds', 'work', 'queue'):
        (ws / sub).mkdir()
    shutil.copy(CONTRACT_PATH, ws / 'CONTRACT.md')
    (ws / 'INSTRUCTIONS.md').write_text(
        render_instructions(task_name, meta['n_rows'], len(meta['columns']), positive_label, max_rounds))
    (ws / 'NOTES.md').write_text('')
    (run_dir / 'heldout').mkdir(exist_ok=True)
    Ledger.create(run_dir / 'ledger', task_dir, max_rounds=max_rounds, agent=agent, task_dir_ref='../task')
    (run_dir / 'run.json').write_text(json.dumps({
        'task': task_name, 'positive_label': positive_label, 'max_rounds': max_rounds, 'agent': agent,
        'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'corewsp_version': corewsp.__version__}, indent=1))
    return ws
