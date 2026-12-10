# Orchestration data (shared, lightweight)

Plain JSON files that agents write and the three Morphy dashboard cards read (`tools/dashboards/render_cards.mjs`). No server, no database. The card generator scans **every git worktree** of this repo (`git worktree list`), so a worker's file shows up as soon as it's in its worktree; the cards mark data from a worker branch as **unreviewed** until it's merged into `main`.

| File | Writer | When | Shown on |
|---|---|---|---|
| `orchestration/agents.json` | orchestrator | when agents/tasks change | Mission Control |
| `orchestration/status/<track>.json` (`colab`, `kaggle`) | that worker, in its own branch | start/end of every task, on block | Mission Control |
| `results/telemetry/<track>.json` | that worker | only during real GPU work (Colab) / after each fetched run (Kaggle) | Compute Monitor |
| `results/<track>/experiments/EXP-*/…` | that worker | per experiment (`benchmarks/METHODOLOGY.md`) | Research Dashboard |
| `results/**/summary.json` | `benchmarks/run_llama_bench.py` | per bench run | Research Dashboard |
| `handoff/ROADMAP.md` (tables) | orchestrator | task board changes | Mission Control |

All timestamps are ISO-8601 UTC (`date -u +%FT%TZ`). Never invent a value; use `null` for unknown.

## `orchestration/status/<track>.json`
```json
{"agent":"Colab Worker","track":"colab","task":"COL-01b","state":"working|blocked|review|idle",
 "summary":"one line: what is happening now","blockers":["…"],"next":"next proposed step",
 "last_commit":"<sha>","updated":"2026-12-10T19:30:00Z"}
```

## `results/telemetry/<track>.json`
Schema in `handoff/DASHBOARDS.md` (Card 2). Add `"mode":"live"` (Colab, written from a cell while the session is active) or `"mode":"last-run"` (Kaggle, from a fetched run). Staleness: Colab live > 10 min → STALE; Kaggle always shows the age of the last run.

## States the cards show
- **LIVE**: fresh data from an active session.
- **STALE**: the file exists but is older than its limit.
- **NO DATA**: the source file doesn't exist yet.
- **DISCONNECTED**: the file says `"connected": false`, or the agent's chat is closed.
- **UNREVIEWED**: the data comes from a worker branch that isn't merged into `main` yet.
