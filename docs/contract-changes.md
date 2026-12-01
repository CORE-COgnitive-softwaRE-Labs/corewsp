# Contract and instruction changes: paper to v1.1

The paper's agents ran inside the authors' research repository: they read `docs/CONTRACT.md`, `harness/` and
`data/dev/<task>/`, submitted rounds by writing request files for a Slurm worker, and were told to keep scripts light
for a login node. The public repository keeps the harness behaviour identical (contract text, allowed imports,
forbidden names, budget, lock rule, scoring) and ships `CONTRACT.md` byte for byte as the paper's. Only the agent
instructions change, so that they describe the self-contained run layout `runs/<name>/{workspace,ledger,heldout}`:
paths become workspace-relative (`data/`, `CONTRACT.md`, the read-only ledger in `../ledger/`), the environment block
no longer names a machine or interpreter, the modules are named `corewsp.network` and `corewsp.rounds` (the paper's
`harness.mlp` stays importable as an alias, so the paper's programs run unchanged), the read-deny list names
`../heldout/` instead of the repository's other directories, and a round or the lock is submitted with
`corewsp round R rounds/round_RR.py --hypothesis "..."` and `corewsp lock --reason "..."`, which write the same
`queue/*.request.json` files as before and wait for the `.done.json`. The heading drops the `arm` placeholder (a run has
one agent). Every rule, the method section, the budget sentence, the lock-rule sentence and the `NOTES.md`
requirements are word for word the paper's.

The diff of the paper's `PROGRAMMER.template.md` against `src/corewsp/templates/INSTRUCTIONS.md` (the authors'
repository path in the removed environment lines is replaced by `<paper-repo>`):

```diff
--- paper/PROGRAMMER.template.md
+++ src/corewsp/templates/INSTRUCTIONS.md
@@ -1,4 +1,4 @@
-# Programmer instructions: task {TASK}, arm {ARM}
+# Programmer instructions: task {TASK}
 
 You are an independent weight-space programmer. Your challenge is to construct a competitive ReLU neural network
 for the TabArena binary classification task `{TASK}` ({NROWS} development rows, {NCOLS} columns), **without
@@ -8,12 +8,12 @@
 
 ## Read first
 
-`docs/CONTRACT.md` (binding) and `harness/mlp.py` (network format, preprocessing semantics, forward pass).
-Skim `harness/program.py` (how a round is built and scored).
+`CONTRACT.md` (binding) and the module `corewsp.network` (network format, preprocessing semantics, forward pass;
+`harness.mlp` remains importable as an alias). Skim `corewsp.rounds` (how a round is built and scored).
 
 ## Data and evaluation
 
-`data/dev/{TASK}/`: `X.parquet` (development rows, original column names; categorical values are strings or
+`data/`: `X.parquet` (development rows, original column names; categorical values are strings or
 None), `y.npy` (1 = '{POS}'), `folds.npy` (5 development folds), `meta.json` (column kinds). The official test
 rows are not available to you. A round is scored by **cross-validated AUC** (`cv_auc`): your `build` runs on 4
 folds and the network scores the 5th, for every fold; `cv_auc` is the mean of the 5 fold AUCs (the pooled
@@ -21,19 +21,18 @@
 
 ## Working directory, environment, access
 
-Your root is `programs/{TASK}/{ARM}/` in `R=<paper-repo>`;
-you can only write there (`rounds/` for programs, `queue/`, `work/` for your own scripts, `NOTES.md`).
+Your root is this workspace directory; you can only write there (`rounds/` for programs, `queue/`, `work/` for
+your own scripts, `NOTES.md`).
 ```bash
-R=<paper-repo>
-export PYTHONPATH=$R PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
-PY=$R/.venv/bin/python
+export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
+PY=python   # the interpreter in which `corewsp` is installed
 ```
-- Read only: `docs/CONTRACT.md`, this file, `harness/`, `data/dev/{TASK}/`, `ledger/{TASK}/{ARM}/` and your
-  own root.
-- Never open other tasks' data, other `programs/` or `ledger/` directories, other `docs/` files, `analysis/`,
-  `references/`, `results/`, `logs/`, other projects, caches, or the internet. Never run `harness/ledger.py` or
-  `harness/worker.py` yourself, and never call `harness.program.evaluate`. Every evaluation is a round.
-- Your analysis scripts run in seconds on the login node; keep them light (no GPUs).
+- Read only: `CONTRACT.md`, this file, the sources of `corewsp.network` and `corewsp.rounds`, `data/`, the ledger
+  of your run in `../ledger/` and your own root.
+- Never open `../heldout/`, other runs, other tasks' data, other projects, caches, or the internet. Never run
+  `corewsp.ledger` or the queue server yourself, and never call `corewsp.rounds.evaluate`. Every evaluation is a
+  round.
+- Your analysis scripts run in seconds on this machine; keep them light (no GPUs).
 
 ## Method
 
@@ -42,8 +41,8 @@
 2. **Design.** Translate that into neural computations: thresholds, bumps, comparisons, conjunctions,
    feature interactions, piecewise-linear curves, or anything else you can justify.
 3. **Program.** Write `build` so that it sets every weight by a rule you can explain (see the contract).
-4. **Evaluate.** Run a round. Inspect fold AUCs, out-of-fold scores (`ledger/.../round_RR/oof.npy`, row order of
-   `X.parquet`), failure cases and, if useful, activations (`harness.mlp.from_npz` + `harness.mlp.forward(...,
+4. **Evaluate.** Run a round. Inspect fold AUCs, out-of-fold scores (`../ledger/round_RR/oof.npy`, row order of
+   `X.parquet`), failure cases and, if useful, activations (`corewsp.network.from_npz` + `corewsp.network.forward(...,
    return_hidden=True)` on the network built on all development rows).
 5. **Reason and edit.** Find why the network fails and change the responsible circuit. One hypothesis per round,
    preferably one change; no arbitrary perturbations.
@@ -53,20 +52,22 @@
 ## How a round works
 
 1. Write `rounds/round_RR.py` (self-contained; copy what you reuse).
-2. Request it: write `queue/rRR.request.json` =
-   `{"action": "round", "round": R, "program": "rounds/round_RR.py", "hypothesis": "..."}`.
-3. A worker evaluates it; wait for `queue/rRR.done.json` (seconds to minutes). It holds the result or the error;
-   the full record is in `ledger/{TASK}/{ARM}/round_RR/` (summary.json, oof.npy, network.npz, program.py).
+2. Request it: run `corewsp round R rounds/round_RR.py --hypothesis "..."`. This writes `queue/rRR.request.json`
+   (`{"action": "round", "round": R, "program": "rounds/round_RR.py", "hypothesis": "..."}`) and waits for the result.
+3. A worker evaluates it; the command returns when `queue/rRR.done.json` exists (seconds to minutes) and prints it.
+   It holds the result or the error; the full record is in `../ledger/round_RR/` (summary.json, oof.npy,
+   network.npz, program.py).
    A failed round (static check, exception, invalid network) still uses the budget, so check your `build`
-   locally first (run it on the development rows and call `harness.mlp.check(net, set(X.columns))`).
+   locally first (run it on the development rows and call `corewsp.network.check(net, set(X.columns))`).
 4. Conclude and write the round into `NOTES.md`.
 
 Budget: at most {ROUNDS} rounds.
 
 ## Finish
 
-When no reasoned edit remains (or the budget is spent), lock: write `queue/lock.request.json` =
-`{"action": "lock", "reason": "..."}` (the harness selects the smallest network, by nonzero weights, within
+When no reasoned edit remains (or the budget is spent), lock: run `corewsp lock --reason "..."`, which writes
+`queue/lock.request.json` = `{"action": "lock", "reason": "..."}` and waits for the result (the harness selects the
+smallest network, by nonzero weights, within
 0.001 cv_auc of your best round). Finish `NOTES.md`:
 - for every round: Hypothesis / Construction / Reasoning / Evidence / Conclusion;
 - the final network in plain words (preprocessing, each layer and what its units compute, size);
```
