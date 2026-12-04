<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/corewsp-logo-dark.png">
  <img alt="CoreWSP: a small sparse ReLU network drawn inside an avocado, with the pit as the output node" src="docs/assets/corewsp-logo-light.png" width="420">
</picture>

<a href="https://www.core-network.ai/tuc"><img alt="CORE Lab avocado" src="docs/assets/core-lab-avocado.png" height="28" align="absmiddle"></a>&nbsp; <a href="https://www.core-network.ai/tuc"><b>CORE Lab, TU Clausthal</b></a>

# CoreWSP

**An LLM agent writes every weight of a small ReLU network for your table.<br>No training, no LLM at inference.**

[![Paper](https://img.shields.io/badge/arXiv-2612.01168-b31b1b.svg)](https://arxiv.org/abs/2612.01168)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)
[![Python ≥ 3.11](https://img.shields.io/badge/python-%E2%89%A5%203.11-3776ab.svg)](pyproject.toml)
<!-- static badge while the repository is private; switch to the live workflow badge once it is public -->
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-555.svg)](.github/workflows/ci.yml)

Code, agent transcripts and results for<br>
*Neural Engineering with Weight-Space Programming: Efficient Tabular Predictors Built by LLMs*<br>
Janis Zenkner\*, Christian Bartelt\*, Markus Herre\*, Mihail Birsan · CORE Lab, TU Clausthal · 2026<br>
<sub>\* equal contribution</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figure1-dark.png">
  <img alt="Median test AUC against median inference time per 1,000 rows on 30 binary TabArena tasks. CoreWSP sits on the Pareto front at 0.76 ms and AUC 0.831, next to CatBoost and below TabPFN-3.5, which is several hundred times slower." src="docs/assets/figure1-light.png" width="820">
</picture>

<sub>Median test AUC vs. median inference time per 1,000 rows over 30 binary TabArena-v0.1 tasks (4 splits each); dashed: Pareto front.</sub>

</div>

**Weight-space programming** replaces training by engineering. An agent (Claude Code or Codex) studies the
development rows, finds the structure in them, and writes a Python program whose `build(X, y)` sets every weight of a
plain ReLU network by a rule it can explain: thresholds become biases, conjunctions become units, log-odds become
output weights. Gradient descent, solvers, search loops and fitted models are forbidden; forbidden imports and
names are rejected statically, and every run is audited. The result is a small `network.npz` that runs in plain NumPy: a median of 0.76 ms per 1,000 rows on the paper's 30 tasks.

## What a written network looks like

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/churn-circuit-dark.svg">
  <img alt="The churn network: nine preprocessed inputs, three ReLU units, one logit; 19 nonzero weights." src="docs/assets/churn-circuit-light.svg" width="820">
</picture>

The agent's network for TabArena `churn` (split 4), drawn from the locked `network.npz`: 9 inputs → 3 ReLU units →
1 logit, **19 nonzero weights**, test AUC 0.941. Each unit is one rule the agent found in the data:

1. **International-plan holders** with more than 13.0 international minutes or at most 2 international calls.
2. **Total charge above 74.02** without a voice-mail plan.
3. **4 or more customer-service calls** with total charge below 56.77.

Outside these rules the agent found no signal (it tested every column) and treats the remaining 2.4% churn as label
noise. Its full reasoning is in the run's `NOTES.md` and transcript ([how to browse them](docs/transcripts.md)).

## Quickstart

> [!IMPORTANT]
> **`corewsp run` spends money on your own API key.** In the paper (Claude Opus 5.5, effort `xhigh`, up to 20 rounds)
> a run cost a median of about **$11 and 40 minutes**. It prints the estimate and asks before starting. For a cheap
> first try use `--model claude-sonnet-5-5 --effort high --budget 3`: on churn split 4 that took 3 rounds, $0.49 and
> 3 minutes (cv AUC 0.886, test AUC 0.910). Reproducing the paper's numbers needs no LLM at all.

**1 · Use it on your data** (needs [Claude Code](https://docs.anthropic.com/en/docs/claude-code) logged in, and
`bwrap` on Linux for the agent's sandbox)

```bash
git clone https://github.com/CORE-COgnitive-softwaRE-Labs/corewsp && cd corewsp && pip install -e .
corewsp run my_table.csv --target churned --positive Yes        # optional: --test holdout.csv, --agent codex --model ...
corewsp predict runs/my_table/locked new_rows.csv > predictions.csv
```

**2 · Reproduce Table 1 and Figure 1** (no LLM; downloads the 353 MB bundle of all 120 runs)

```bash
pip install -e ".[paper,tabarena]"
corewsp fetch                         # dist/corewsp-paper-v1/, sha256-checked
corewsp reproduce all                 # results/table1.md, results/figure1*.png, results/check.md (✓ / ✗ per number)
corewsp reproduce all --rescore       # optional: re-score every locked network on the OpenML test rows
```

Until the v1.0.0 release is published, `corewsp fetch` cannot download the bundle; use
`corewsp fetch --from corewsp-paper-v1.tar.zst` with a local copy of the archive. Current status: Table 1: all
numbers match;
rescore: 115/120 CoreWSP test AUCs match within 1e-9; 4 are floating-point near-ties (≤3e-5) and 1 is summation-order roundoff (8.8e-8); 0 differ (results/check.md: 243 ✓ / 4 ≈ near-tie / 1 ≈ roundoff / 0 ✗).

**3 · Rerun one paper run** (the paper's agent setup; same cost note as above)

```bash
pip install -e ".[tabarena]"
corewsp rerun --task churn --split 4  # TabArena data from OpenML, test rows scored once after the lock
```

Outside a source checkout, `corewsp rerun` needs `--config configs/paper.yaml` (the file from this repository).

<p align="center"><img alt="Terminal session: corewsp run with a scripted agent that replays the paper's two churn rounds, then corewsp predict." src="docs/assets/demo.svg" width="760"></p>

<sub>Real output: the scripted fake agent `fake:examples/churn_rounds` replays the paper's churn run (split 4, two rounds; no LLM, no cost) on `churn.csv`, the development rows of TabArena churn split 4. Get them with `pip install -e ".[tabarena]"` and `python tools/make_fixtures.py` (writes `tests/fixtures/churn_split4/`; turn `X.parquet` + `y.npy` into a CSV with a `churned` column). CI runs this path when OpenML is reachable.</sub>

## Results

Task-level medians over 30 binary TabArena-v0.1 tasks (splits 0, 1, 3, 4; per task the median over splits, then
the median over tasks). W / T / L: tasks where CoreWSP's median paired test-AUC difference to the method is above / within / below ±1e-6.
Speed-up: median paired ratio of inference time, method / CoreWSP.

| Method | Test AUC | ms / 1K rows | CoreWSP faster by | CoreWSP W / T / L |
|---|--:|--:|--:|:-:|
| TabPFN-3.5 (no cache) | 0.854 | 292 | 583× | 3 / 0 / 27 |
| TabPFN-3.5 (KV cache) | 0.854 | 207 | 238× | 3 / 0 / 27 |
| CatBoost, tuned | 0.845 | 3.0 | 4.5× | 10 / 0 / 20 |
| RealMLP, tuned | 0.842 | 15.6 | 17× | 16 / 0 / 14 |
| CatBoost | 0.840 | 2.5 | 3.3× | 10 / 0 / 20 |
| **CoreWSP** | **0.831** | **0.76** | – | – |
| EBM | 0.829 | 3.0 | 4.2× | 18 / 0 / 12 |
| CoreWSP, zero-shot (round 1 only) | 0.825 | 0.73 | 0.9× (slightly slower) | 24 / 1 / 5 |
| Random forest | 0.823 | 14.5 | 19× | 24 / 0 / 6 |
| Decision tree, tuned | 0.797 | 1.1 | 1.9× | 29 / 0 / 1 |
| Linear model | 0.791 | 6.1 | 7.2× | 24 / 0 / 6 |

The locked networks have a median of 237.5 nonzero weights (about 5.8 KB). The full table, with paired ΔAUC and
95% bootstrap intervals, HyperFast and the ablations, is what `corewsp reproduce table1` writes; timing hardware and
protocol are in [docs/reproducibility.md](docs/reproducibility.md).

## How it works

**The contract** ([full text](docs/contract.md), frozen since the paper):

- A program is one file with `build(X, y) -> {"pre": [...], "layers": [...]}`; the harness, not the agent, runs it.
- `pre` is a fixed set of per-column steps (`num`, `missing`, `quantile`, `bins`, `cat`); `layers` are ReLU layers
  and one linear logit ([network format](docs/network-format.md)).
- Weights may come from any descriptive statistic of the rows `build` receives, including label statistics.
- Forbidden: gradient descent or any iterative fitting, closed-form solvers, automated search over values, fitted or
  pretrained models, memorised rows. Static checks reject the imports and names before a round runs.
- Only development rows enter the agent's sandboxed workspace; test rows never do.
- Every score the agent sees comes from a round.

**The round loop.** The agent writes `rounds/round_RR.py` and submits it with `corewsp round`. The harness builds the
network on 4 development folds and scores the 5th, for all 5 folds (`cv_auc`), records everything in a ledger, and
returns the result. The agent analyses the failures, writes one hypothesis per round into `NOTES.md`, and stops when
no reasoned edit remains or after 20 rounds.

**The lock rule.** Among the valid rounds with `cv_auc ≥ best − 0.001`, the harness locks the one with the fewest
nonzero weights (ties: the earliest round). The locked network is scored once on the test rows.

## Transcripts

All 120 paper runs ship with their programs, round records, `NOTES.md` and the agent's full Claude Code transcript
(scrubbed of local paths), in the release bundle `corewsp-paper-v1` (CC BY 4.0). See
[docs/transcripts.md](docs/transcripts.md) to render them as browsable HTML pages.

## Not in this release

Follow-up work, not ported to this repository:

- secondary studies: teacher/student, anonymised columns, 500-row subsampling, gradient controls, fine-tuning
  fragility;
- the timing harness (the bundle ships the paper's timing measurements; `corewsp reproduce --retime` times the
  locked networks on your machine);
- re-running the baselines (their test AUCs and times ship in the bundle's `paper_results.csv`).

## Repository layout

| Path | Contents |
|---|---|
| `src/corewsp/` | the package: network format, round harness, ledger and lock rule, agent adapters, CLI, reproduction |
| `src/corewsp/docs/CONTRACT.md`, `src/corewsp/templates/` | the contract and agent instructions given to every agent |
| `configs/paper.yaml` | the paper's 30 tasks, splits, model, effort, budget and lock threshold |
| `examples/churn_rounds/` | scripted agent: the paper's two churn rounds, used by the demo and CI |
| `experiments/` | figure scripts (e.g. `draw_circuit.py`) |
| `site/` | static transcript viewer (`site/build.py`) |
| `tools/` | maintainer tools: bundle build, scrubbing, test fixtures |
| `tests/` | pytest suite (no LLM calls) |
| `docs/` | [contract](docs/contract.md), [network format](docs/network-format.md), [transcripts](docs/transcripts.md), [reproducibility](docs/reproducibility.md), [contract changes since the paper](docs/contract-changes.md) |

Coding agents working on this repository: see [AGENTS.md](AGENTS.md). The `corewsp` skill
(`.claude/skills/corewsp/`, `.agents/skills/corewsp/`) lets Claude Code or Codex run CoreWSP for you.

## Citation

```bibtex
@article{zenkner2026corewsp,
  title   = {Neural Engineering with Weight-Space Programming: Efficient Tabular Predictors Built by {LLMs}},
  author  = {Zenkner, Janis and Bartelt, Christian and Herre, Markus and Birsan, Mihail},
  journal = {arXiv preprint arXiv:2612.01168},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.01168}
}
```

\* Janis Zenkner, Christian Bartelt and Markus Herre contributed equally. See also [CITATION.cff](CITATION.cff).

## License

Code: [MIT](LICENSE). Release bundle (networks, round records, transcripts, result tables): [CC BY 4.0](LICENSE-DATA).
TabArena data is not redistributed; it is downloaded from [OpenML](https://www.openml.org/) under its own terms.

## Contact

<a href="https://www.core-network.ai/tuc"><img alt="CORE Lab avocado" src="docs/assets/core-lab-avocado.png" height="48" align="left"></a>

**[CORE Lab, TU Clausthal](https://www.core-network.ai/tuc)**<br>
Questions and bug reports: please open a GitHub issue.
<br clear="left">
