# Network format

A CoreWSP network is a plain Python dict that an agent's `build(X, y)` returns. The format is frozen: it is the
paper's `harness/mlp.py`, ported unchanged as [`corewsp.network`](../src/corewsp/network.py) (the paper's module
name `harness.mlp` stays importable as an alias, so the paper's programs run as written).

```python
{"pre":    [step, ...],                          # raw table -> network input, column block by column block
 "layers": [{"W": W1, "b": b1}, ..., {"W": W_out, "b": b_out}]}   # W: (out, in), b: (out,)
```

## Preprocessing steps (`pre`)

The steps are applied in order; their output columns are concatenated into the network input.

| kind | fields | output columns | computes |
|---|---|--:|---|
| `num` | `col`, `fill`, optional `clip: [lo, hi]`, `log1p`, `shift`, `scale` | 1 | NaN → `fill`, clip, then `sign(x)·log1p(\|x\|)` if `log1p`, then `(x − shift) · scale` |
| `missing` | `col` | 1 | 1.0 where the value is missing, else 0.0 |
| `quantile` | `col`, `knots: [k0 ≤ k1 ≤ …]`, `fill` | 1 | piecewise-linear map of x onto [0, 1] through the knots (`np.interp`); NaN → `fill` |
| `bins` | `col`, `edges: [e0 < e1 < …]`, optional `nan_bin` | len(edges) + 1 (+1) | one-hot; bin i holds e<sub>i−1</sub> ≤ x < e<sub>i</sub>; NaN → the NaN bin or all zeros |
| `cat` | `col`, `table: {level: [v1..vd]}`, `default`, optional `missing` | d | the level's vector; unseen levels → `default`; missing → `missing` (or `default`) |

`num`, `missing`, `quantile` and `bins` need a numeric column; `cat` needs a categorical one (values are compared as
strings).

## Layers

Every hidden layer computes `h = relu(h @ W.T + b)`. The last layer has exactly one output, the logit, with no
activation, and `P(positive) = sigmoid(logit)`. Nothing else is computed at inference. Depth and width are free (a
technical limit of 10<sup>8</sup> parameters guards memory).

`corewsp.network.check(net, columns)` validates a network and returns its size: `input_width`, `hidden_widths`,
`depth`, `params`, `nonzero` (nonzero entries of all `W` and `b`; the lock rule's size measure) and `pre_values`.

## Files

| file | contents |
|---|---|
| `network.npz` | `W0, b0, W1, b1, …` as float64 arrays and `pre_json` (the `pre` list as JSON); written by `corewsp.network.to_npz`, read by `from_npz` |
| `locked/network.json` | written by `corewsp run`: the same network in readable form (every `W` and `b` as nested lists), plus task, target, class labels, column kinds, selected round, `cv_auc` and size |

## Using a locked network

```bash
corewsp predict runs/<name>/locked new_rows.csv --out predictions.csv   # columns p_<positive>, prediction
```

```python
from corewsp.predict import load
model = load("runs/<name>/locked")
model.predict_proba(X)   # (n, 2): P(negative), P(positive)
model.predict(X)         # class labels, threshold 0.5
```

Only NumPy and pandas are needed. Columns are coerced to the kinds the network was built on (categoricals as
strings, numerics as floats), so a CSV read with `corewsp.predict.read_csv` works directly.

## Example

The churn network in the README (paper run `churn_split4`, round 2) has 9 `pre` steps (four clipped charge columns,
three `num` steps that turn thresholds into 0–1 ramps or steps, two `cat` flags), one hidden layer of 3 units and
19 nonzero weights. `corewsp run` prints such a network unit by unit in `report.md`, for example

```
h1.2 = relu(+25·total_day_charge +25·total_eve_charge +25·total_night_charge +25·total_intl_charge -974.5·voice_mail_plan -1851)
logit = +8.938·h1.1 +9.784·h1.2 +9.041·h1.3 -3.718
```
