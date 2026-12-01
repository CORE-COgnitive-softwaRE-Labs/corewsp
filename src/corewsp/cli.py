"""`corewsp` command line: run, round, lock, predict, fetch, reproduce, rerun."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WAIT = 540   # `corewsp round` / `lock` stop waiting before an agent shell's 10-minute limit; re-running keeps waiting


def _cmd_run(a):
    from corewsp.run import run
    cats = [c for c in (a.categorical or '').split(',') if c]
    run(a.source, target=a.target, positive=a.positive, name=a.name, runs_dir=a.runs_dir, agent=a.agent,
        model=a.model, effort=a.effort, budget=a.budget, test=a.test, categorical=cats, yes=a.yes,
        unsandboxed=a.unsandboxed, allow_test_exposure=a.allow_test_exposure)
    return 0


def _answer(rec):
    print(json.dumps(rec, indent=1))
    return 0 if 'result' in rec else 1


def _wait(call):
    try:
        return _answer(call())
    except TimeoutError:
        print('no result yet; the request is still queued or running: run the same command again to keep waiting',
              file=sys.stderr)
        return 3
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 2


def _cmd_round(a):
    from corewsp.queue import client_round
    return _wait(lambda: client_round(Path('queue'), a.round, a.program, a.hypothesis, timeout=a.timeout,
                                      poll=a.poll, resume=True))


def _cmd_lock(a):
    from corewsp.queue import client_lock
    return _wait(lambda: client_lock(Path('queue'), a.reason, timeout=a.timeout, poll=a.poll, resume=True))


def _cmd_predict(a):
    from corewsp.predict import load, read_csv
    model = load(a.locked)
    X = read_csv(a.csv, model.columns)
    p = model.predict_proba(X)[:, 1]
    out = X[[]].copy()
    out[f'p_{model.classes_[1]}'] = p
    out['prediction'] = model.predict(X)
    if a.out:
        out.to_csv(a.out, index=False)
    else:
        try:
            out.to_csv(sys.stdout, index=False)
        except BrokenPipeError:   # e.g. piped into `head`
            sys.stderr.close()
    return 0


def _cmd_fetch(a):
    from corewsp.bundle import BundleError, fetch
    try:
        fetch(a.dest, url=a.url, src=a.src, sha256=a.sha256)
    except BundleError as e:
        print(f'fetch refused: {e}', file=sys.stderr)
        return 2
    return 0


def _cmd_reproduce(a):
    from corewsp.reproduce import reproduce
    tasks = [t for t in (a.tasks or '').split(',') if t]
    if a.draw_only and a.what != 'figure1':
        print('--draw-only goes with `reproduce figure1`', file=sys.stderr)
        return 2
    return reproduce(a.what, a.bundle, out=a.out, rescore=a.rescore, retime=a.retime, data_dir=a.data_dir,
                     jobs=a.jobs, tasks=tasks or None, draw_only_figures=a.draw_only)


def _cmd_rerun(a):
    from corewsp.reproduce import rerun
    kw = {k: v for k, v in (('agent', a.agent), ('yes', a.yes), ('unsandboxed', a.unsandboxed)) if v}
    run_dir = rerun(a.task, a.split, runs_dir=a.runs_dir, data_dir=a.data_dir, name=a.name, config=a.config, **kw)
    # run() raises SystemExit (non-zero) when nothing could be locked; a run whose test rows were not scored failed too
    return 0 if (Path(run_dir) / 'result.json').is_file() else 1


def parser():
    p = argparse.ArgumentParser(prog='corewsp', description='CoreWSP: an LLM agent writes a ReLU network for a table.')
    sub = p.add_subparsers(dest='cmd', required=True)

    r = sub.add_parser('run', help='let an agent engineer a network for a CSV (or a task directory)')
    r.add_argument('source', help='CSV file (all rows are development rows) or task directory')
    r.add_argument('--target', help='target column of the CSV (binary)')
    r.add_argument('--positive', help='positive class label (default: the second label in sorted order)')
    r.add_argument('--categorical', help='comma-separated columns to read as categories (e.g. coded 0/1 columns)')
    r.add_argument('--name', help='run name (default: the CSV name); the run goes to <runs-dir>/<name>')
    r.add_argument('--runs-dir', default='runs')
    r.add_argument('--agent', default='claude', help='claude (default), codex, or fake:<dir> (scripted, no LLM)')
    r.add_argument('--model', help='agent model (claude default: claude-opus-5-5; required for codex)')
    r.add_argument('--effort', help='reasoning effort (default xhigh)')
    r.add_argument('--budget', type=int, default=20, help='maximum number of rounds (paper: 20)')
    r.add_argument('--test', help='test CSV, read-denied to the agent and scored once after the lock (refused when '
                   'the agent could read it: --unsandboxed or --agent codex, unless --allow-test-exposure)')
    r.add_argument('--yes', action='store_true', help='start without asking')
    r.add_argument('--unsandboxed', action='store_true',
                   help='allow running the agent without a sandbox when none is available (not recommended)')
    r.add_argument('--allow-test-exposure', action='store_true',
                   help='accept a --test file the agent could read (with --unsandboxed or --agent codex)')
    r.set_defaults(func=_cmd_run)

    q = sub.add_parser('round', help='(agent) submit a round from the workspace and wait for its result')
    q.add_argument('round', type=int)
    q.add_argument('program', help='program path relative to the workspace, e.g. rounds/round_01.py')
    q.add_argument('--hypothesis', required=True)
    q.add_argument('--timeout', type=float, default=WAIT)
    q.add_argument('--poll', type=float, default=1.0)
    q.set_defaults(func=_cmd_round)

    k = sub.add_parser('lock', help='(agent) lock the selection and wait for the result')
    k.add_argument('--reason', required=True)
    k.add_argument('--timeout', type=float, default=WAIT)
    k.add_argument('--poll', type=float, default=1.0)
    k.set_defaults(func=_cmd_lock)

    d = sub.add_parser('predict', help='predict with a locked network')
    d.add_argument('locked', help='runs/<name>/locked')
    d.add_argument('csv')
    d.add_argument('--out', help='output CSV (default: stdout)')
    d.set_defaults(func=_cmd_predict)

    f = sub.add_parser('fetch', help='download and verify the paper bundle (120 runs)')
    f.add_argument('--dest', default='dist', help='directory for corewsp-paper-v1/ (default: dist)')
    f.add_argument('--url', default=None, help='bundle URL (default: the v1.0.0 release asset)')
    f.add_argument('--from', dest='src', help='a local corewsp-paper-v1.tar.zst instead of downloading')
    f.add_argument('--sha256', help="the archive's expected sha256 (checked before extraction)")
    f.set_defaults(func=_cmd_fetch)

    e = sub.add_parser('reproduce', help="reproduce the paper's Table 1 / Figure 1 from the bundle (no LLM)")
    e.add_argument('what', choices=['table1', 'figure1', 'all'])
    e.add_argument('--bundle', default='dist/corewsp-paper-v1')
    e.add_argument('--out', default='results')
    e.add_argument('--rescore', action='store_true',
                   help='recompute every CoreWSP test AUC from network.npz on the TabArena test rows (OpenML)')
    e.add_argument('--retime', action='store_true', help='time each locked network on this machine')
    e.add_argument('--data-dir', help='TabArena export cache (default: $COREWSP_DATA or ~/.cache/corewsp/tabarena)')
    e.add_argument('--jobs', type=int, default=1, help='parallel tasks for --rescore')
    e.add_argument('--tasks', help='comma-separated datasets or task keys (default: all 120 task-splits)')
    e.add_argument('--draw-only', action='store_true',
                   help='figure1: only draw the figure files (check.md is kept; a note is appended)')
    e.set_defaults(func=_cmd_reproduce)

    u = sub.add_parser('rerun', help='re-run the agent on one paper task split (paper config; new run dir)')
    u.add_argument('--task', required=True, help='TabArena dataset name, e.g. credit-g')
    u.add_argument('--split', required=True, type=int, choices=[0, 1, 3, 4])
    u.add_argument('--runs-dir', default='runs')
    u.add_argument('--data-dir')
    u.add_argument('--name')
    u.add_argument('--config', help='paper config (default: configs/paper.yaml of the checkout)')
    u.add_argument('--agent', help='claude (default) or fake:<dir>')
    u.add_argument('--yes', action='store_true')
    u.add_argument('--unsandboxed', action='store_true')
    u.set_defaults(func=_cmd_rerun)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    return a.func(a)


if __name__ == '__main__':
    sys.exit(main())
