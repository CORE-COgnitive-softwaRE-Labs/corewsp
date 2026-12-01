# Experiments

Entry points for reproducing the paper. All but `rerun_paper.py` run without any LLM call.

| script | what | inputs | outputs | resources |
|---|---|---|---|---|
| `reproduce_table1.py` | Table 1 (`corewsp reproduce table1`) | bundle (`corewsp fetch`) | `results/table1.{md,csv}`, `results/check.md` | seconds, CPU |
| `reproduce_figure1.py` | Figure 1 (`corewsp reproduce figure1`) | bundle | `results/figure1{,_dark}.{png,pdf,svg}` | seconds, CPU, matplotlib |
| `score_locked.py` | rescore (and `--retime`) the locked networks of one task | bundle, OpenML | stdout (JSON lines) | about a minute, CPU, network |
| `rerun_paper.py` | a new agent run on one paper task split (`corewsp rerun`) | OpenML, agent CLI | `runs/<task_key>-rerun-<time>/` | ~40 min, LLM agent |

Everything at once, including the rescore of all 120 task-splits against the TabArena test rows (downloaded from
OpenML, extra `tabarena`; a few minutes on 8 CPU cores once the data is downloaded):

    corewsp fetch
    corewsp reproduce all --rescore --jobs 8
    # optional: --retime (timings on this machine, reported separately as "your machine")

`results/check.md` marks every reproduced number ✓ / ✗ against the paper's own numbers (`expected_numbers.json` in
the bundle); `corewsp reproduce` exits non-zero on any ✗.

Rescoring compares each recomputed CoreWSP test AUC with `final.json` at 1e-9. The AUC is rank-based, so logits
that differ by a few ulps (a different BLAS kernel or thread count changes the summation order) can reorder
near-tied test rows. In the pinned environment with one BLAS thread (`OPENBLAS_NUM_THREADS=1`), 115 of 120 match;
`check.md` marks a difference ≈ near-tie when `final.json`'s AUC lies within the range of AUCs over the orderings
of rows whose logits differ by at most 1e-12 (relative) (4 task splits), ≈ roundoff when it is not a near tie but
differs by at most 1e-6 with a recorded diagnosis (APSFailure, 8.8e-8: first-layer pre-activations of up to 2e15 let
rounding reach the logits), and ✗ otherwise (none). See `docs/reproducibility.md`.
