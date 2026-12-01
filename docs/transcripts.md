# Agent transcripts

Every one of the paper's 120 runs ships with the agent's complete session: what it read, the analysis scripts it
wrote and their output, every round it submitted and the result, and its final `NOTES.md`.

## Get them

The transcripts are part of the release bundle `corewsp-paper-v1` (release asset `corewsp-paper-v1.tar.zst`,
353 MB, licensed [CC BY 4.0](../LICENSE-DATA)):

```bash
pip install -e ".[paper]"
corewsp fetch                                    # -> dist/corewsp-paper-v1/ (sha256-checked)
corewsp fetch --from corewsp-paper-v1.tar.zst    # or from a local copy of the archive
```

Per run, `dist/corewsp-paper-v1/runs/<task_key>/` holds

| file | contents |
|---|---|
| `transcript.jsonl` | the Claude Code session (stream-json, one event per line) |
| `NOTES.md` | the agent's notes: understanding, every round, the final network in words, its limits |
| `instructions.md` | the exact instructions the agent received |
| `rounds/round_RR/` | `program.py`, `summary.json`, `oof.npy` (out-of-fold scores), `network.npz` |
| `rounds.jsonl`, `selection.json`, `final.json` | round results, the lock, and the test score of the locked network |
| `arm.json` | task, arm, budget and agent (`claude-opus-5-5:xhigh`) |

Task key: `<dataset>` for split 0, `<dataset>_split<N>` for splits 1, 3 and 4.

## Browse them

Render one transcript as a self-contained HTML page (no scripts, follows your light/dark setting):

```bash
python -m corewsp.transcript dist/corewsp-paper-v1/runs/churn_split4/transcript.jsonl churn_split4.html --title churn_split4
```

Or build the whole site: an index of all 120 runs (sortable, filterable) with a transcript page and a rendered
`NOTES.md` per run:

```bash
python site/build.py dist/corewsp-paper-v1 -o site/_build    # then open site/_build/index.html
```

Round submissions and their results (cv_auc, nonzero weights) and the final lock are highlighted; tool calls and
thinking blocks are collapsible. Once the repository is public, the same site is published with GitHub Pages
(workflow `.github/workflows/pages.yml`, which refuses to run while the repository is private).

## What was changed

Transcripts are shown as recorded, with two edits for privacy: local home paths, user names, cluster host names and
temp directories are replaced by `<repo>`, `<home>`, `<user>`, `<node>` and `<tmp>`, and Claude Code's
`rate_limit_event` account-usage lines are removed. No test rows are in the bundle. The transcripts do contain
excerpts of development rows that the agents printed while analysing them; these are rows of the public TabArena
datasets on OpenML.

A transcript of a new `corewsp run` is written to `runs/<name>/transcript.jsonl` and renders the same way.
