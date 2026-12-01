# The contract

Every agent, in the paper and in `corewsp run`, works under the same binding contract. Its exact text is
[`src/corewsp/docs/CONTRACT.md`](../src/corewsp/docs/CONTRACT.md), byte for byte the paper's; it is copied into each
run's workspace as `CONTRACT.md`. The agent's task description is
[`src/corewsp/templates/INSTRUCTIONS.md`](../src/corewsp/templates/INSTRUCTIONS.md) (contract v1.1: the paper's text
with only paths and the submit mechanism changed; the diff is in [contract-changes.md](contract-changes.md)).

This page summarises both. If anything here differs from those two files, the files win.

## The program

One self-contained file `rounds/round_RR.py` with

```python
def build(X: pandas.DataFrame, y: numpy.ndarray) -> dict:   # y: 1 = positive class, 0 = negative
    return {"pre": [...], "layers": [...]}                    # see network-format.md
```

The harness calls `build` once per development fold (on the other four folds) and scores the held-out fold, then
once more on all development rows. `build` must be deterministic and use only the rows it receives.

## Allowed

- Reading the development rows and labels; descriptive statistics of any kind (rates, counts, means, quantiles,
  correlations, class-conditional distributions, residuals of earlier rounds).
- Deterministic arithmetic that turns statistics chosen by reasoning into weights: a log-odds ratio as an output
  weight, a threshold as a bias, a conjunction as a unit with bias −(k − 1).
- In programs: `numpy`, `pandas`, `math`, `collections`, `itertools`, `functools`, `json`, `scipy.special` and the
  network module. Analysis scripts in `work/` may also use `scipy.stats`.

## Forbidden

- Gradient descent, backpropagation, autograd or any iterative fitting (Newton steps, IRLS, EM, boosting loops,
  coordinate descent, perceptron updates).
- Closed-form model fitting: least squares, matrix inversion or solving, `numpy.linalg`, `scipy.linalg`,
  `scipy.optimize`, `polyfit`.
- Automated search that tries configurations, thresholds or values and keeps the best by a score, on any rows.
- Fitted estimators or pretrained models (sklearn, torch, xgboost, lightgbm, catboost, tabpfn, …).
- Memorising rows: weights or `cat` tables that copy individual training rows; distances or similarities between
  rows (nearest neighbours, prototypes, kernels).
- Scoring a program on held-out rows outside a round.

## Enforcement

- **Static checks** ([`corewsp.contract`](../src/corewsp/contract.py)) reject, before a round runs, imports outside
  the allowed list, forbidden names (`linalg`, `solve`, `inv`, `optimize`, `polyfit`, file access, `getattr`,
  randomness, `grad`, `backward`, …) and `while` loops. An import blocker refuses sklearn, torch, catboost, tabpfn and
  similar packages at run time. A rejected round still uses the budget.
- **Limits:** `build` may take at most 600 s per call; 5 development folds; at most 20 rounds in the paper
  (`--budget`).
- **Sandbox:** the agent's shell runs in Claude Code's sandbox (bubblewrap on Linux, Seatbelt on macOS) or Codex's
  `workspace-write` sandbox: writes only inside the workspace, no network. Test rows are never in the workspace;
  a `--test` CSV is copied into the run only after the agent has exited and the selection is locked, then scored
  once.
- **Review:** in the paper, the orchestrator read every selected program.

## Rounds and the lock rule

A round is submitted with `corewsp round R rounds/round_RR.py --hypothesis "..."`; it returns the 5 fold AUCs,
`cv_auc` (their mean), the pooled out-of-fold AUC and the network size, and records the program, `summary.json`,
`oof.npy` and `network.npz` in the run's ledger. The agent ends with `corewsp lock --reason "..."`.

**Lock rule** ([`corewsp.ledger`](../src/corewsp/ledger.py), `DELTA = 0.001`): among the valid rounds with
`cv_auc ≥ best cv_auc − 0.001`, select the one with the fewest nonzero weights; ties go to the lowest round. If the
agent exits without locking, `corewsp run` locks the valid rounds with the same rule (reason
`auto-lock: agent exited without lock`).

## NOTES.md

The agent documents every round (Hypothesis / Construction / Reasoning / Evidence / Conclusion), the final network
in plain words, and what limits it. The paper bundle ships all 120 `NOTES.md` files.
