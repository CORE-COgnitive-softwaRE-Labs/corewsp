# Reproducibility and release checklist

The CORE checklist, filled in for CoreWSP v1.0.0 and the paper bundle `corewsp-paper-v1`.

- [ ] **Link paper and exact release or commit.** (pending: tag, release and asset are created at release)
  Paper: *Neural Engineering with Weight-Space Programming: Efficient Tabular Predictors Built by LLMs* (Zenkner,
  Bartelt, Herre, Birsan; CORE Lab, TU Clausthal; 2026), arXiv link: TODO (not yet posted). Code: this repository,
  package `corewsp` 1.0.0, tag `v1.0.0`. Results: release asset `corewsp-paper-v1.tar.zst` (353 MB) of release
  `v1.0.0`. `corewsp fetch` checks **integrity** against the bundle's own `MANIFEST.json` (the sha256 of every
  file; nothing missing or extra). **Authenticity** comes only from the archive's sha256: pass `--sha256 <hex>`
  (published in the release notes). At release time the same value is pinned as `RELEASE_SHA256` in
  `src/corewsp/bundle.py` and is then checked for downloads from the default URL. Unsafe archive members (absolute
  paths, `..`, links, devices) and archives that decompress to more than 2 GiB are refused.

- [x] **Document data source, version, licenses and access.**
  TabArena-v0.1, its 30 binary classification tasks, downloaded from OpenML by task id (the ids and target columns
  are frozen in [`src/corewsp/tabarena.py`](../src/corewsp/tabarena.py) and listed in
  [`configs/paper.yaml`](../configs/paper.yaml); e.g. `churn` = OpenML task 363623). Install with
  `pip install -e ".[tabarena]"`. The data is used under the OpenML/dataset terms and is **not redistributed**:
  neither this repository nor the bundle contains test rows. The bundle (networks, round records, notes,
  transcripts, result tables) is CC BY 4.0 ([LICENSE-DATA](../LICENSE-DATA)); the code is MIT ([LICENSE](../LICENSE)).

- [x] **Record preprocessing, splits, metrics, seeds and hyperparameters.**
  - Splits: TabArena outer splits 0, 1, 3 and 4 (split = 3 · repeat + fold; each repeat is a 3-fold outer
    cross-validation). The split's training rows are the agent's development rows; its test rows are scored once
    after the lock. 30 tasks × 4 splits = 120 runs.
  - Development folds: 5 stratified folds, seeded by `int(sha256("wsp-dt:<task_key>").hexdigest()[:8], 16)` with
    task key `<dataset>` for split 0 and `<dataset>_split<N>` otherwise ([`corewsp.data`](../src/corewsp/data.py)).
  - Positive class: the second of the two labels in sorted string order (AutoGluon's convention, used by the
    paper's AUC). `corewsp run` takes `--positive` explicitly and otherwise prints the default it uses.
  - Column types: as in the paper's export (categorical vs numeric, all-NaN numeric columns kept); no other
    preprocessing. Each network's own preprocessing is part of the network.
  - Agent: Claude Code with `claude-opus-5-5`, effort `xhigh` (from each run's `arm.json`); at most 20 rounds;
    `build` limit 600 s; instructions = contract v1.1 ([docs/contract.md](contract.md)).
  - Metric: ROC AUC. Round score `cv_auc` = mean of the 5 fold AUCs. Lock rule: smallest number of nonzero weights
    among valid rounds with `cv_auc ≥ best − 0.001` (`DELTA = 0.001`), ties to the lowest round.
  - Table 1 statistics: per task the median over its 4 splits, then the median over the 30 tasks; W / T / L on the
    per-task median paired difference (tie: within ±1e-6); 95% bootstrap intervals over tasks (10,000 resamples,
    seed 0) ([`corewsp.stats`](../src/corewsp/stats.py)).
  - All of this is recorded in [`configs/paper.yaml`](../configs/paper.yaml) and in each run's `arm.json`.

- [x] **Record dependency versions and hardware.**
  - Pinned reproduction environment ([`requirements-lock.txt`](../requirements-lock.txt), the `pinned` CI job):
    Python 3.13.12, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, pyarrow 26.0.1. In it, the paper's programs re-execute
    to their stored networks bit for bit. Elsewhere the tests use a tolerance (weights `rtol = 1e-9`, AUC
    `|ΔAUC| ≤ 1e-6`). Loose requirements are in `pyproject.toml` (Python ≥ 3.11).
  - Paper timings (the "ms / 1K rows" column): CPU methods, including CoreWSP, on one node with an AMD EPYC 9555
    limited to 8 threads; GPU methods (for example TabPFN-3.5, RealMLP and HyperFast) on one NVIDIA RTX
    PRO 6000. Time = inference seconds
    of a task split × 10<sup>6</sup> / mean test rows of the task over its 4 splits. The bundle ships these
    measurements; `corewsp reproduce` re-derives the table from them and never mixes in local timings
    (`--retime` reports your machine separately).
  - Agents: no special hardware; the harness scores rounds on the CPU.

- [x] **Provide commands for main results and expected outputs.**

  | command | needs | expected output |
  |---|---|---|
  | `corewsp fetch` | network, 353 MB | `dist/corewsp-paper-v1/` with 120 runs; every file checked against `MANIFEST.json` (integrity; `--sha256` for authenticity). Works once the v1.0.0 release is published; until then `corewsp fetch --from corewsp-paper-v1.tar.zst` |
  | `corewsp reproduce table1` | bundle | `results/table1.{md,csv}`; CoreWSP median test AUC 0.831, 0.76 ms / 1K rows; every number ✓ in `results/check.md` |
  | `corewsp reproduce figure1` | bundle, `[paper]` extra | `results/figure1.{png,pdf,svg}` and `figure1_dark.*` |
  | `corewsp reproduce all --rescore` | bundle, `[tabarena]` extra, OpenML | additionally recomputes every CoreWSP test AUC from `network.npz` on the OpenML test rows and compares with `final.json` (tolerance 1e-9), per task split in `results/check.md`. In the pinned environment with one BLAS thread, rescore: 115/120 CoreWSP test AUCs match within 1e-9; 4 are floating-point near-ties (≤3e-5) and 1 is summation-order roundoff (8.8e-8); 0 differ (results/check.md: 243 ✓ / 4 ≈ near-tie / 1 ≈ roundoff / 0 ✗). See the limitations below. |
  | `corewsp reproduce all --retime` | bundle | `results/retime.csv`: locked networks timed on your machine with the vectorised implementation the paper timed (`corewsp.fast`, also used by `corewsp predict`), checked against the reference interpreter (max \|Δlogit\| over the 120 networks: 0). One BLAS thread on a cluster CPU node: median 1.018 ms per 1,000 rows (1.000 to 1.018 over three runs) (paper: 0.761, 8 threads). |
  | `corewsp rerun --task churn --split 4` | Claude Code, API key, OpenML | a new run directory under `runs/` with the paper's agent setup; a new agent run is a new sample, not a copy of the paper's run. Outside a source checkout (no `configs/paper.yaml` in the working directory or next to the package), pass `--config configs/paper.yaml` from the repository |
  | `pytest` | — | the test suite, no LLM calls; tests that need OpenML fixture data skip until `python tools/make_fixtures.py` has run |

  `results/check.md` (and `check.json`) holds the checks of exactly one `corewsp reproduce` invocation. Its header
  records the command, the bundle path, the Python / numpy / pandas versions, whether `COREWSP_PINNED` is set, and
  the BLAS thread settings. Statuses:
  - ✓ match;
  - ≈ near-tie and ≈ roundoff, for the rescore only (below);
  - ✗ differs, or is missing on either side: a Table 1 or Figure 1 method absent from `paper_results.csv`, or a
    reproduced number without a paper value in `expected_numbers.json`;
  - "as reported": a paper value listed in `as_reported` that cannot be re-derived from the bundle.

  `corewsp reproduce` exits non-zero only on ✗. The figure files need matplotlib, which the pinned environment does
  not have. There, draw them with `corewsp reproduce figure1 --draw-only` from another environment. That step
  appends a note on the separate invocation to `check.md`.

- [x] **Verify on a clean environment and document limitations.**
  CI (`.github/workflows/ci.yml`) installs from scratch on Python 3.11 and 3.13 and in the pinned environment, and
  runs `ruff` and `pytest` (no LLM calls, no secrets). These fast jobs have no OpenML data, so tests that need
  fixture data skip there. A separate `fixtures` job (loose and pinned) downloads the fixture data with
  `tools/make_fixtures.py` (cached, up to 3 attempts) and runs the full suite, including the scripted agent and the
  re-execution of paper programs; it is allowed to fail when OpenML is unreachable. Limitations:
  - The baselines (CatBoost, TabPFN-3.5, RealMLP, EBM, HyperFast, distilled students, …) are not re-run; their
    test AUCs and times ship in the bundle's `paper_results.csv` (TabArena leaderboard or the authors' recorded
    runs).
  - Secondary studies of the paper (teacher/student, anonymised columns, subsampling, gradient controls,
    fine-tuning fragility, the timing harness) are not ported.
  - `--rescore` and `rerun` depend on OpenML being reachable and serving TabArena-v0.1 unchanged. On 2026-12-01
    OpenML's split endpoint (`api_splits`) answered with an error page, which `openml` caches as an unreadable ARFF;
    the rescore then needs `COREWSP_OPENML_CACHE` pointing at an OpenML cache that already holds the split files.
  - Rescored CoreWSP test AUCs cannot all be bit-exact. Table 1 reproduces exactly (every number ✓). The rescore
    recomputes each AUC from `network.npz` (bit-identical to rebuilding the locked program) on the same test rows
    the paper used. In the pinned environment with one BLAS thread (one invocation of
    `reproduce all --rescore --retime`): rescore: 115/120 CoreWSP test AUCs match within 1e-9; 4 are floating-point near-ties (≤3e-5) and 1 is summation-order roundoff (8.8e-8); 0 differ (results/check.md: 243 ✓ / 4 ≈ near-tie / 1 ≈ roundoff / 0 ✗).
    The 5 non-exact AUCs differ because the logits' last digits depend on the floating-point summation order (BLAS kernel and
    thread count; the paper scored on another machine). For heloc, jm1, credit_card_clients_default_split3 and
    customer_satisfaction_in_airline_split4, the logits differ from the paper's by at most 1e-13. Near-tied test rows
    then swap order, and the rank-based AUC moves by up to 2.8e-5 (heloc). `final.json`'s AUC lies within the
    range of AUCs over the orderings of rows whose logits differ by at most 1e-12 (relative). Tiers in `check.md`:
    - **≈ near-tie:** final.json's AUC lies inside that range.
    - **≈ roundoff:** not a near tie, the AUC differs by at most 1e-6, and the diagnosis is recorded. The diagnosis
      is the largest |pre-activation| of every layer, shown per task split.
    - **✗:** anything larger or undiagnosed.

    APSFailure's network has first-layer pre-activations up to 2e15 (large constants written by the agent), so
    rounding reaches the logits themselves (relative 5e-6). Its AUC differs by 8.8e-8, outside the near-tie range,
    so it is marked ≈ roundoff. With 8 BLAS threads, two more task splits differ in the same way.
  - New agent runs are not deterministic: an LLM agent can find a different network on the same data. Cost and time
    depend on the model and provider (paper median about $11 and 40 minutes per run).
  - Binary classification only; the contract and lock rule are not defined for multiclass or regression.
  - The sandbox relies on Claude Code (bubblewrap on Linux, Seatbelt on macOS) or Codex; `--unsandboxed` removes
    the guarantee that the agent cannot read test data.

- [ ] **Confirm authors, citation metadata, rights and release approval.**
  Authors and title as above; [CITATION.cff](../CITATION.cff) has the arXiv identifier as TODO. Licenses: MIT
  (code), CC BY 4.0 (bundle). Release approval: **pending co-author confirmation.** The repository stays private
  until the authors decide otherwise.

- [x] **Check for secrets, personal data and restricted artifacts.**
  Transcripts were scanned for API keys and e-mail addresses (none found) and scrubbed
  ([`tools/scrub.py`](../tools/scrub.py)): home paths, user names, cluster host names and temp directories are
  replaced by placeholders, account-usage events are removed. The repository contains no test rows, no
  credentials and no absolute home paths. Transcripts include excerpts of public TabArena development rows printed
  by the agents.
