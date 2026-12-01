---
name: corewsp
description: Use CoreWSP to let an LLM agent write a small ReLU network for a tabular binary-classification CSV (no training), to predict with a locked network, or to reproduce the CoreWSP paper's results (Table 1, Figure 1, transcripts) without LLM calls. Use when the user asks to build/engineer a network or model for a CSV with CoreWSP or weight-space programming, to run `corewsp`, or to reproduce or rerun the paper.
---

# CoreWSP

CoreWSP's CLI is `corewsp` (install from the repository root: `pip install -e .`; extras `[paper]` for the bundle
and figures, `[tabarena]` for OpenML data). Details: `README.md`, `docs/contract.md`, `docs/reproducibility.md`.

## Build a network for a CSV

1. **Confirm the task with the user before anything runs.**
   - The target column, and that it has exactly 2 distinct values. Look at the CSV header and the target's values.
   - The positive class (`--positive`). Without it, CoreWSP uses the second label in sorted order; say which that
     is.
   - Columns that are codes rather than quantities (e.g. 0/1 flags, area codes): pass them as `--categorical a,b`.
   - A held-out test CSV, if they have one (`--test`). Never put test rows into the training CSV.
2. **Confirm the cost.** Each run calls an LLM agent on the user's own account. Paper setting (Claude Opus 5.5,
   effort `xhigh`, up to 20 rounds): a median of about $11 and 40 minutes per run. A cheap trial is
   `--model claude-sonnet-5-5 --effort high --budget 3`. Get an explicit yes before starting a real agent.
3. **Check prerequisites:** `claude` (Claude Code, logged in) on PATH, or `codex` with `--agent codex --model <m>`;
   on Linux `bwrap` for the sandbox. Do not pass `--unsandboxed` or `--allow-test-exposure` unless the user asks for
   it after you explain that the agent could then read test data.
4. **Run** (it blocks until the agent locks; tell the user it may take a while):
   ```bash
   corewsp run data.csv --target <col> --positive <label> [--categorical a,b] [--test test.csv] --yes
   ```
   Pass `--yes` only after the user agreed to the cost. Progress lines show each round's `cv_auc` and nonzero weights.
5. **Show the result:** read `runs/<name>/report.md` and present the rounds table, the selected round and the locked
   network unit by unit; if `--test` was given, the test AUC from `runs/<name>/result.json`. The agent's reasoning is
   in `runs/<name>/workspace/NOTES.md`.
6. **Predict** on new rows: `corewsp predict runs/<name>/locked new.csv --out predictions.csv`.

To try the pipeline without cost, use the scripted agent: `--agent fake:examples/churn_rounds` (replays the paper's
two churn rounds; it only makes sense on the churn data).

## Reproduce the paper (no LLM calls)

```bash
pip install -e ".[paper]"
corewsp fetch                 # bundle of the 120 paper runs -> dist/corewsp-paper-v1/ (353 MB, sha256-checked)
corewsp reproduce all         # results/table1.md, results/figure1*.png, results/check.md
```

Report `results/check.md` (every number vs the paper, ✓ / ✗) and `results/table1.md`. Optional:
`--rescore` (re-scores each locked network on the OpenML test rows; needs `[tabarena]` and network access),
`--retime` (times the networks on this machine, reported separately from the paper's timings).
Until the v1.0.0 release is published, `corewsp fetch` cannot download the bundle: ask the user for a local copy
of the archive and run `corewsp fetch --from <archive>`.

Transcripts: `python site/build.py dist/corewsp-paper-v1 -o site/_build`, then open `site/_build/index.html`.

## Rerun a paper run

`corewsp rerun --task <dataset> --split {0,1,3,4}` re-runs the agent with the paper's setup on TabArena data from
OpenML. It costs the same as a real run (confirm first) and gives a new sample, not the paper's run.

## Rules

- Never copy test rows into a run's workspace or the training CSV, and never edit a run's ledger.
- Do not change the contract, network format or lock rule (see `AGENTS.md`).
- Quote result numbers only from `report.md`, `result.json`, `results/` or the bundle; do not invent them.
