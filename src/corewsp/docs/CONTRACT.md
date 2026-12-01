# Programmer contract (binding)

You are the optimizer. A program computes the weights of a plain ReLU network from a task's training rows, by
rules you reasoned out. Nothing is trained.

## Program

One self-contained file `rounds/round_RR.py` defining

```python
def build(X: pandas.DataFrame, y: numpy.ndarray) -> dict:   # y: 1 = positive class, 0 = negative
    ...
    return {"pre": [...], "layers": [{"W": W1, "b": b1}, ..., {"W": W_out, "b": b_out}]}
```

The harness calls `build` once per development fold (on the other four folds), scores the held-out fold, and once
more on all development rows. `build` must be deterministic and use only the rows it receives.

## Network (`harness/mlp.py`, frozen)

- `pre`: per-column preprocessing steps, concatenated in order: `num` (fill, clip, signed log1p, shift, scale),
  `missing` (indicator), `quantile` (piecewise-linear map through knots onto [0, 1]), `bins` (one-hot by edges,
  optional NaN bin), `cat` (categorical level → vector, with default and missing vectors). Exact semantics are in
  the docstring of `harness/mlp.py`. The values in a step (knots, edges, fill values, `cat` vectors) may come
  from statistics of the rows `build` received, including label statistics (for example a level's positive
  rate).
- `layers`: hidden layers `h = relu(W h + b)`, then one linear output unit, the logit. Any depth, any width; the
  size is recorded. P(positive) = sigmoid(logit).
- The harness, not your code, runs `pre` and the forward pass.

## Allowed

- Reading the development rows and labels; descriptive statistics of any kind (rates, counts, means, quantiles,
  correlations, class-conditional distributions, residuals of your own rounds).
- Deterministic arithmetic that turns statistics you chose by reasoning into weights (for example a log-odds
  ratio as an output weight, a threshold as a bias, a conjunction as a unit with bias −(k − 1)).
- `numpy`, `pandas`, `math`, `collections`, `itertools`, `functools`, `json`, `scipy.special`, `harness.mlp` in
  programs. Analysis scripts in `work/` may also use `scipy.stats`.

## Forbidden

- Gradient descent, backpropagation, autograd, or any iterative fitting (Newton steps, IRLS, EM, boosting loops,
  coordinate descent, perceptron updates).
- Closed-form fitting of a model: least squares, matrix inversion or solving, `numpy.linalg`, `scipy.linalg`,
  `scipy.optimize`, `polyfit`.
- Any automated search that tries configurations, thresholds or parameter values and keeps the best by a score,
  in a program or in an analysis script, on any rows.
- Fitted estimators or pretrained models of any kind: sklearn, torch, xgboost, lightgbm, catboost, tabpfn and
  similar. They are also absent from the environment.
- Memorising rows: weights or `cat` tables that copy individual training rows, distances or similarity between
  rows (nearest neighbours, prototypes, kernels).
- Scoring a program on held-out rows outside a round. You may run your `build` locally to check that it
  returns a valid network (`harness.mlp.check`) and to inspect activations, but every AUC of a program comes from
  a round.

Static checks reject forbidden imports and names (`while` loops, `linalg`, `solve`, `inv`, `optimize`, file
access, `getattr`, randomness) before a round runs. A rejected round still uses the budget. The orchestrator
reads every selected program.
