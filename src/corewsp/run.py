"""`corewsp run`: one agent engineers a network for one table.

    prepare the task (CSV -> runs/<name>/task_src/<name>/, or an existing task directory) -> workspace -> cost estimate and
    confirmation -> start the agent -> serve its queue every `poll` s until it exits -> lock (auto-lock if the agent
    did not) -> locked/network.npz + network.json -> score a --test CSV once into result.json -> report.md

A `--test` CSV is never inside the run while the agent works: it is copied to `heldout/` only after the agent has
exited and the selection is locked, then scored once. With no valid round the run exits non-zero and keeps its
directory.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from corewsp import network
from corewsp.agents import get_agent
from corewsp.data import from_csv
from corewsp.ledger import Ledger, LedgerError
from corewsp.predict import coerce, csv_header, read_csv
from corewsp.queue import QueueServer, recover_claims
from corewsp.report import write_report
from corewsp.rounds import auc
from corewsp.workspace import create_workspace

ESTIMATE = 'paper median: $11 and 40 min per run with Claude Opus 5.5 xhigh; you pay with your own key'
AUTO_LOCK = 'auto-lock: agent exited without lock'
PROMPT = ('Read INSTRUCTIONS.md in full and follow it exactly; it is your whole task (task {task}). Work autonomously '
          'until you have locked your selection and finished NOTES.md in your root, then reply with a short summary.')


def _warn(msg):
    print(f'WARNING: {msg}', file=sys.stderr, flush=True)


def _stop(proc, grace=10):
    """Terminate the agent and everything it started (its own process group)."""
    if proc.poll() is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            proc.send_signal(sig)
        try:
            proc.wait(grace)
            return
        except subprocess.TimeoutExpired:
            continue


def _run_name(source, name, runs_dir):
    if name:
        if Path(name).name != name or name in ('.', '..'):
            raise SystemExit(f'--name {name!r} must be a plain directory name')
        if (runs_dir / name).exists():
            raise SystemExit(f'{runs_dir / name} exists; choose another --name')
        return name
    base = re.sub(r'[^A-Za-z0-9_.-]+', '_', source.stem if source.is_file() else source.name).strip('._') or 'run'
    cand, i = base, 1
    while (runs_dir / cand).exists():
        i += 1
        cand = f'{base}-{i}'
    return cand


def _check_test_header(test, train_columns):
    if not test.is_file():
        raise SystemExit(f'--test {test} is not a file')
    cols = csv_header(test)
    if set(cols) != set(train_columns) or len(cols) != len(train_columns):
        missing = [c for c in train_columns if c not in cols]
        extra = [c for c in cols if c not in train_columns]
        raise SystemExit(f'--test {test.name}: columns differ from the training columns '
                         f'(missing {missing}, extra {extra})')


def write_locked(locked_dir, net, meta, selection):
    """locked/network.npz (`network.to_npz`) and locked/network.json (readable: task, labels, column kinds,
    selection, size, preprocessing steps and every layer's W / b as nested lists)."""
    d = Path(locked_dir)
    d.mkdir(parents=True, exist_ok=True)
    network.to_npz(net, d / 'network.npz')
    size = network.check(net, set(meta['columns']))
    layers = []
    for W, b in network.layers(net):
        layers.append({'shape': list(W.shape), 'nonzero': int(np.count_nonzero(W) + np.count_nonzero(b)),
                       'W': W.tolist(), 'b': b.tolist()})
    info = {'task': meta.get('name'), 'target': meta.get('target'), 'positive_class': meta.get('positive_class'),
            'negative_class': meta.get('negative_class'), 'columns': meta['columns'],
            **{k: selection.get(k) for k in ('selected_round', 'cv_auc', 'best_cv_auc', 'reason')},
            'size': size, 'nonzero': size['nonzero'], 'pre': net['pre'], 'layers': layers}
    (d / 'network.json').write_text(json.dumps(info, indent=1, default=float))
    return d


def score_test(run_dir, test, meta, net, selection):
    """Copy the test CSV to heldout/ and score the locked network on it once -> result.json."""
    run_dir = Path(run_dir)
    out = run_dir / 'result.json'
    if out.exists():
        raise SystemExit(f'{out} exists: the test rows are scored only once')
    dst = run_dir / 'heldout' / 'test.csv'
    shutil.copy(test, dst)
    target, pos, neg = meta['target'], meta['positive_class'], meta['negative_class']
    df = read_csv(dst, meta['columns'])
    keep = df[target].notna().to_numpy()
    df = df[keep].reset_index(drop=True)
    y = df[target]
    if y.dtype.kind == 'f' and np.all(y.to_numpy() == np.round(y.to_numpy())):
        y = y.astype(np.int64)
    s = y.astype(str)
    unknown = sorted(set(s) - {pos, neg})
    if unknown:
        raise SystemExit(f'test target has labels {unknown} that are not the training labels {[neg, pos]}')
    y01 = (s == pos).to_numpy(np.int8)
    if y01.min() == y01.max():
        raise SystemExit('test rows hold only one class; the AUC is undefined')
    X = coerce(df.drop(columns=[target]), meta['columns'])[list(meta['columns'])]
    logits = network.forward(net, X)
    res = {'test_file': Path(test).name, 'n_rows': len(y01), 'dropped_missing_target': int((~keep).sum()),
           'positive_class': pos, 'positive_rate': float(y01.mean()), 'test_auc': auc(y01, logits),
           **{k: selection.get(k) for k in ('selected_round', 'cv_auc', 'nonzero')}}
    out.write_text(json.dumps(res, indent=1))
    return res


def _serve(proc, server, log, poll):
    """Serve the queue until the agent exits, then once more (a lock written just before exiting still counts)."""
    with open(log, 'a') as fh:
        def once():
            for rec in server.poll_once():
                fh.write(json.dumps(rec) + '\n')
                fh.flush()
                res, req = rec.get('result'), rec.get('request') or {}
                if res and req.get('action') == 'round':
                    nz = (res.get('network') or {}).get('nonzero')
                    print(f"round {res.get('round')}: " + (f"cv_auc {res['cv_auc']:.4f}, nonzero {nz}" if res.get('ok')
                                                           else f"failed: {str(res.get('error'))[:200]}"), flush=True)
                elif res and req.get('action') == 'lock':
                    print(f"locked: round {res['selected_round']} (nonzero {res['nonzero']})", flush=True)
                elif 'error' in rec:
                    print(f"request refused: {str(rec['error'])[:200]}", flush=True)
        while proc.poll() is None:
            once()
            time.sleep(poll)
        once()


def run(source, target=None, positive=None, name=None, runs_dir='runs', agent='claude', model=None, effort=None,
        budget=20, test=None, categorical=None, yes=False, unsandboxed=False, allow_test_exposure=False, poll=1.0,
        ask=input):
    """Run one agent on a CSV (with `target`) or an existing task directory; return the run directory."""
    try:
        ag = get_agent(agent)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    ok, msg = ag.available()
    if not ok:
        raise SystemExit(f'agent {agent}: {msg}')
    if getattr(ag, 'requires_model', False) and not model:
        raise SystemExit(f'--model is required with --agent {ag.name} (no default model is assumed)')
    ok, msg = ag.sandbox()
    if not ok and not unsandboxed:
        raise SystemExit(f'{msg}. Install it, or pass --unsandboxed to run the agent without a sandbox (its shell can '
                         'then read and write everything your user can, including test data).')
    if unsandboxed:
        _warn('--unsandboxed: the agent runs without a sandbox; it can read and write everything your user can.')
        ag.unsandboxed = True
    if budget < 1:
        raise SystemExit('--budget must be at least 1 round')
    source, runs_dir = Path(source).absolute(), Path(runs_dir).absolute()
    test = Path(test).absolute() if test else None
    is_task = source.is_dir() and (source / 'meta.json').exists()
    if is_task:
        meta = json.loads((source / 'meta.json').read_text())
        train_columns = list(meta['columns']) + [meta['target']]
    elif source.is_file():
        if not target:
            raise SystemExit('--target is required for a CSV')
        train_columns = csv_header(source)
    else:
        raise SystemExit(f'{source} is neither a CSV file nor a task directory (with meta.json)')
    if test:
        _check_test_header(test, train_columns)
        exposed = ('--unsandboxed' if unsandboxed else
                   None if getattr(ag, 'enforces_read_deny', True) else f'--agent {ag.name} (cannot deny reads)')
        if exposed and not allow_test_exposure:
            raise SystemExit(f'--test with {exposed}: the agent could read the test rows. Score them in a separate '
                             'step after the run, or pass --allow-test-exposure to accept that they are readable.')
        if exposed:
            _warn(f'--allow-test-exposure: the agent can read the --test file {test}; its score is not a clean '
                  'held-out estimate.')

    name = _run_name(source, name, runs_dir)
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    try:
        if is_task:
            task_dir = source
        else:
            # task_src/<name>/: the ledger names the task after its directory
            task_dir = from_csv(source, target, positive, run_dir / 'task_src', name, categorical=categorical)
        meta = json.loads((Path(task_dir) / 'meta.json').read_text())
        model, effort = model or ag.default_model, effort or ag.default_effort
        label = f'fake:{ag.dir.name}' if ag.name == 'fake' else f'{model}:{effort}'
        ws = create_workspace(run_dir, task_dir, name, meta['positive_class'], budget, label)
    except (ValueError, OSError) as e:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise SystemExit(f'cannot prepare the task: {e}') from None

    print(f'run directory: {run_dir}', flush=True)
    print(f'agent {ag.name} ({label}), budget {budget} rounds; ' +
          ('scripted agent, no cost' if ag.name == 'fake' else ESTIMATE), flush=True)
    if not yes:
        try:
            answer = ask('Start the agent? [y/N] ')
        except EOFError:
            answer = ''
        if answer.strip().lower() not in ('y', 'yes'):
            shutil.rmtree(run_dir, ignore_errors=True)
            raise SystemExit('not started')

    info = json.loads((run_dir / 'run.json').read_text())
    info.update(model=model, effort=effort, unsandboxed=bool(unsandboxed), test=bool(test),
                started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    (run_dir / 'run.json').write_text(json.dumps(info, indent=1))
    ledger = Ledger(run_dir / 'ledger')
    deny = [run_dir / 'heldout'] + ([test] if test else [])
    recover_claims(ws / 'queue')
    proc = ag.start(ws, PROMPT.format(task=name) + ag.note, run_dir / 'transcript.jsonl', deny, model, effort)
    interrupted = False
    try:
        _serve(proc, QueueServer(ws, ledger), run_dir / 'queue.log', poll)
    except KeyboardInterrupt:
        interrupted = True
        print('interrupted: stopping the agent', file=sys.stderr, flush=True)
    finally:
        _stop(proc)
    info.update(finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'), agent_exit_code=proc.returncode,
                interrupted=interrupted)
    (run_dir / 'run.json').write_text(json.dumps(info, indent=1))
    if interrupted:   # no auto-lock and no test scoring: the one-shot test score is not spent on an aborted run
        write_report(run_dir)
        print(f'run interrupted: not locked, test rows not scored; run directory kept: {run_dir}', file=sys.stderr,
              flush=True)
        raise SystemExit(130)

    if not ledger.locked:
        try:
            sel = ledger.lock(AUTO_LOCK)
            print(f"{AUTO_LOCK}: round {sel['selected_round']} (nonzero {sel['nonzero']})", flush=True)
        except LedgerError as e:
            write_report(run_dir)
            raise SystemExit(f'no valid round, nothing to lock ({e}); run directory kept: {run_dir}') from None
    selection = json.loads((ledger.path / 'selection.json').read_text())
    net = ledger.selected_network()
    write_locked(run_dir / 'locked', net, meta, selection)
    if test:
        res = score_test(run_dir, test, meta, net, selection)
        print(f"test_auc {res['test_auc']:.4f} on {res['n_rows']} rows", flush=True)
    print(f'report: {write_report(run_dir)}', flush=True)
    return run_dir

