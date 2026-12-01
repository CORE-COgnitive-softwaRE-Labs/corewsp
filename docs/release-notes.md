# CoreWSP v1.0.0 (paper release)

Code and runs behind the CoreWSP paper: LLM agents write every weight of a small sparse ReLU network for a tabular
binary classification task, scored by 5-fold CV on the development rows only.

## What is in the release

- **Code** (this repository at tag `v1.0.0`): the `corewsp` package and CLI (`run`, `round`, `lock`, `predict`,
  `fetch`, `reproduce`, `rerun`), the agent contract and network format, the scripted agent used in tests and CI, the
  static transcript site builder and the maintainer tools.
- **Paper bundle** (release asset `corewsp-paper-v1.tar.zst`): the 120 runs of the paper (30 TabArena-v0.1 binary
  tasks x splits 0, 1, 3, 4), each with its instructions, every round's program, summary, out-of-fold predictions
  and network, the ledger, the lock selection, the final test score, the agent's notes and the scrubbed agent
  transcript; plus `paper_results.csv` (baseline test AUCs and times), `expected_numbers.json` (the paper's numbers
  that `corewsp reproduce` checks against), `MANIFEST.json` and `LICENSE-DATA`. No test rows are included;
  TabArena data is downloaded from OpenML.
- **`MANIFEST.json`** (release asset): `{path: sha256}` of every file in the bundle.

| asset | size | sha256 |
|---|---|---|
| `corewsp-paper-v1.tar.zst` | 353 MB (353,270,127 bytes); about 0.69 GB extracted | `c88f7d470a47888b3d4f318b7a09fdca36116efccf12e814ddac956fdadb9d67` |

## Fetch and verify

```bash
pip install -e ".[paper]"            # zstandard for the .tar.zst
corewsp fetch                        # downloads the asset, checks the pinned sha256, verifies every file
```

`corewsp fetch` checks the archive against the sha256 above (pinned as `RELEASE_SHA256` in
`src/corewsp/bundle.py`) and every extracted file against `MANIFEST.json`. While the repository is private, the
download needs authentication:

```bash
gh release download v1.0.0 -R CORE-COgnitive-softwaRE-Labs/corewsp -p corewsp-paper-v1.tar.zst
sha256sum corewsp-paper-v1.tar.zst   # must print the sha256 above
corewsp fetch --from corewsp-paper-v1.tar.zst --sha256 c88f7d470a47888b3d4f318b7a09fdca36116efccf12e814ddac956fdadb9d67
```

## Reproduction status

`corewsp reproduce table1`: every Table 1 number matches. `corewsp reproduce all --rescore` in the pinned environment
(`requirements-lock.txt`, Python 3.13.12, one BLAS thread):
rescore: 115/120 CoreWSP test AUCs match within 1e-9; 4 are floating-point near-ties (≤3e-5) and 1 is summation-order roundoff (8.8e-8); 0 differ (results/check.md: 243 ✓ / 4 ≈ near-tie / 1 ≈ roundoff / 0 ✗).
See `docs/reproducibility.md` for the tiers, the timing reproduction and what is not re-run.

## Licenses

- Code: MIT (`LICENSE`).
- Paper bundle, including the agent transcripts: CC-BY-4.0 (`LICENSE-DATA`).

## GitHub Pages

The transcript site (`.github/workflows/pages.yml`) deploys only once the repository is public; while it is
private the workflow refuses, because a Pages site is public even for a private repository. To publish it, make the
repository public deliberately, enable Pages with the **GitHub Actions** source (Settings → Pages), then re-run the
workflow.

## Known limitations

- `--rescore`, `rerun` and `tools/make_fixtures.py` need OpenML. Its split endpoint is sometimes unavailable and
  answers with an error page that `openml` caches as an unreadable file. Point `COREWSP_OPENML_CACHE` at an OpenML
  cache that already holds the split files, or retry later. The CI `fixtures` job is allowed to fail for this reason.
- Rescored test AUCs are not all bit-exact (floating-point summation order); see the reproduction status above.
- Baselines are not re-run; their numbers ship in `paper_results.csv`.
- New agent runs are new samples: an LLM agent can find a different network on the same data, and runs cost money.
- Binary classification only.
