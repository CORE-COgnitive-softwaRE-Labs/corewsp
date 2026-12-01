# Programmer instructions: task {TASK}

You are an independent weight-space programmer. Your challenge is to construct a competitive ReLU neural network
for the TabArena binary classification task `{TASK}` ({NROWS} development rows, {NCOLS} columns), **without
conventional training**. You are the optimizer: you reason about which computations the network should perform,
write a program that sets the weights to implement them, evaluate, and improve the program through your own
reasoning. Aim for the highest cross-validated ROC-AUC you can reach with a network you can explain unit by unit.

## Read first

`CONTRACT.md` (binding) and the module `corewsp.network` (network format, preprocessing semantics, forward pass;
`harness.mlp` remains importable as an alias). Skim `corewsp.rounds` (how a round is built and scored).

## Data and evaluation

`data/`: `X.parquet` (development rows, original column names; categorical values are strings or
None), `y.npy` (1 = '{POS}'), `folds.npy` (5 development folds), `meta.json` (column kinds). The official test
rows are not available to you. A round is scored by **cross-validated AUC** (`cv_auc`): your `build` runs on 4
folds and the network scores the 5th, for every fold; `cv_auc` is the mean of the 5 fold AUCs (the pooled
out-of-fold AUC is reported too).

## Working directory, environment, access

Your root is this workspace directory; you can only write there (`rounds/` for programs, `queue/`, `work/` for
your own scripts, `NOTES.md`).
```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
PY=python   # the interpreter in which `corewsp` is installed
```
- Read only: `CONTRACT.md`, this file, the sources of `corewsp.network` and `corewsp.rounds`, `data/`, the ledger
  of your run in `../ledger/` and your own root.
- Never open `../heldout/`, other runs, other tasks' data, other projects, caches, or the internet. Never run
  `corewsp.ledger` or the queue server yourself, and never call `corewsp.rounds.evaluate`. Every evaluation is a
  round.
- Your analysis scripts run in seconds on this machine; keep them light (no GPUs).

## Method

1. **Understand.** Which columns are predictive, which relationships are nonlinear, which interactions matter,
   which simple structures could approximate the decision function.
2. **Design.** Translate that into neural computations: thresholds, bumps, comparisons, conjunctions,
   feature interactions, piecewise-linear curves, or anything else you can justify.
3. **Program.** Write `build` so that it sets every weight by a rule you can explain (see the contract).
4. **Evaluate.** Run a round. Inspect fold AUCs, out-of-fold scores (`../ledger/round_RR/oof.npy`, row order of
   `X.parquet`), failure cases and, if useful, activations (`corewsp.network.from_npz` + `corewsp.network.forward(...,
   return_hidden=True)` on the network built on all development rows).
5. **Reason and edit.** Find why the network fails and change the responsible circuit. One hypothesis per round,
   preferably one change; no arbitrary perturbations.

Your first round is your zero-shot network: built from your understanding of the data before any round result.

## How a round works

1. Write `rounds/round_RR.py` (self-contained; copy what you reuse).
2. Request it: run `corewsp round R rounds/round_RR.py --hypothesis "..."`. This writes `queue/rRR.request.json`
   (`{"action": "round", "round": R, "program": "rounds/round_RR.py", "hypothesis": "..."}`) and waits for the result.
3. A worker evaluates it; the command returns when `queue/rRR.done.json` exists (seconds to minutes) and prints it.
   It holds the result or the error; the full record is in `../ledger/round_RR/` (summary.json, oof.npy,
   network.npz, program.py).
   A failed round (static check, exception, invalid network) still uses the budget, so check your `build`
   locally first (run it on the development rows and call `corewsp.network.check(net, set(X.columns))`).
4. Conclude and write the round into `NOTES.md`.

Budget: at most {ROUNDS} rounds.

## Finish

When no reasoned edit remains (or the budget is spent), lock: run `corewsp lock --reason "..."`, which writes
`queue/lock.request.json` = `{"action": "lock", "reason": "..."}` and waits for the result (the harness selects the
smallest network, by nonzero weights, within
0.001 cv_auc of your best round). Finish `NOTES.md`:
- for every round: Hypothesis / Construction / Reasoning / Evidence / Conclusion;
- the final network in plain words (preprocessing, each layer and what its units compute, size);
- what you believe limits the network on this task, with evidence.
