# Agent instructions

This repository is part of CORE Labs, TU Clausthal. Prioritize scientific correctness, reproducibility, and minimal, reviewable changes over cosmetic standardization.

## Before editing

- Read the README, existing project instructions, dependency files, experiment configurations, and relevant tests. Inspect the working tree and preserve unrelated local changes.
- Follow project-specific conventions and use the existing environment manager. The Python src layout in the CORE template is a default for new projects, not a requirement for existing projects.
- For initialization, onboarding, or migration to CORE, follow [the onboarding workflow](docs/onboarding.md). Do not apply a repository-wide refactor as part of an unrelated task.

## Repository classification

- Use the [canonical CORE topic taxonomy](https://github.com/CORE-COgnitive-softwaRE-Labs/.github/blob/main/REPOSITORY-TOPICS.md) on creation, onboarding, transfer or a change in research scope. Research repositories must have at least one applicable research-area topic; all tabular projects, including tabular foundation models, use the single canonical research-area topic `tabular-learning`.
- GitHub topics are repository metadata, not inherited template files. Add missing topics only with authorization and verify remotely. Preserve relevant existing topics. If metadata write access is unavailable, report the missing topics and command for a maintainer. Do not confuse topics with teams or grant access as part of classification.

## Development

- Implement the requested change with the smallest coherent diff; keep public APIs, dataset formats, and experiment behavior stable unless a change is intentional and documented.
- Prefer readable, modular code and versioned configurations. Keep reusable implementation separate from experiment entry points where appropriate.
- Use the existing test/lint commands. In an unchanged Python template: `python -m pip install -e ".[dev]"`, `ruff check .`, `pytest`. Do not replace the project's dependency manager or loosen tests merely to make CI pass.
- Add focused regression tests for changed behavior. Run small local smoke tests before proposing costly GPU or HPC jobs. Do not submit large jobs or launch external services without authorization.

## Research integrity

- Preserve dataset versions, preprocessing, split definitions, random seeds, metrics, and evaluation protocols. Fit preprocessing and tune on authorized training/validation data only; never use held-out test labels for model selection.
- Document intentional changes to experimental protocols and distinguish smoke tests, exploratory results, and final reported results.
- Record commands, configuration, commit, environment, hardware, seeds, and data provenance for experiments. Never fabricate results, citations, benchmark numbers, or successful test runs.
- Do not delete or overwrite historical experiment outputs to make new results look better. Do not commit raw restricted data, secrets, or large checkpoints; document how authorized users obtain them.

## Git and publication

- Use a focused branch and PR for substantial changes; do not force-push, rewrite history, remove others' work, or change visibility, ownership, permissions, or licensing without explicit authorization.
- Preserve actual authorship and citation metadata. Do not infer license rights or public-release approval.
- Before a release, review [the reproducibility checklist](docs/reproducibility.md) and [license guidance](LICENSE-REVIEW.md) if present, or equivalent project documents.

## CoreWSP project rules

These rules come on top of the CORE rules above; where they are stricter, they win.

- **The contract and the network format are frozen.** `src/corewsp/docs/CONTRACT.md` is the paper's text byte for
  byte, and `corewsp.network` (alias `harness.mlp`) is the paper's network format. Do not change their rules,
  semantics or the allowed imports, forbidden names and blocked packages in `corewsp.contract`; a network written
  with this package must mean what it meant in the paper. Instruction changes since the paper are only paths and
  the submit mechanism, documented in `docs/contract-changes.md`.
- **Never change paper constants:** `MAX_BUILD_SECONDS = 600`, `N_FOLDS = 5`, budget 20 rounds, lock rule
  `DELTA = 0.001` (fewest nonzero weights, ties to the lowest round), positive class = second label in sorted
  order, fold seed `int(sha256("wsp-dt:<task_key>".encode()).hexdigest()[:8], 16)`, model `claude-opus-5-5` / effort `xhigh` in
  `configs/paper.yaml`.
- **Never place test rows in an agent's workspace.** In `run` and `rerun`, test data enters the run directory only
  after the agent has exited and the selection is locked, and is scored once. Do not commit TabArena rows: fixture
  data (`tests/fixtures/**/{X.parquet,y.npy,folds.npy,meta.json}`) is git-ignored and regenerated with
  `python tools/make_fixtures.py`.
- **Numbers come from the bundle.** Results in the README and docs are taken from
  `expected_numbers.json` (`paper_tasklevel`, `paper_tests`) or produced by `corewsp reproduce`; never take numbers
  from memory or from an older paper draft.
- **No private material:** no absolute home paths, user names, cluster host names or e-mail addresses in the
  repository or the bundle. The project name is CoreWSP.
- **CI and tests make no LLM calls** and need no secrets. Agent behaviour is tested with the scripted agent
  (`--agent fake:<dir>`, e.g. `examples/churn_rounds`). Running a real agent costs money; ask before doing it.
- **Tests:** `python -m pip install -e ".[dev]"`, then `ruff check .` and `pytest`. Tests that need OpenML fixture
  data skip until `python tools/make_fixtures.py` has run (needs the `tabarena` extra). Exact bit-for-bit
  re-execution is asserted only in the pinned environment (`requirements-lock.txt`, Python 3.13.12).
- Using CoreWSP for a user (build a network for a CSV, reproduce the paper): follow the `corewsp` skill in
  `.claude/skills/corewsp/` (same text in `.agents/skills/corewsp/`).

## Completion

Report what changed, commands/checks actually run and their outcomes, and remaining limitations or decisions. Update documentation when behavior or reproduction steps change. Do not claim validation that was not performed.
