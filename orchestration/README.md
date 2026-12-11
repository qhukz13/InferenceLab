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

## Adding a research track later (desktop/Pascal, another cloud GPU, training, fine-tuning, an extra inference worker)
Nothing is pre-created: an inactive placeholder agent would still count toward Freemium's 3-agents-at-once limit, and a placeholder frame would clutter the canvas.
1. **Data:** add an entry to `orchestration/platforms.json` (`id`, `label`, `accent`, `gpu`, `ram_gib`, `runtime`, `quota`, `profile`). Remove `"future": true` from the desktop entry when it becomes active. Add `profiles/<id>.json` from `tools/hw_probe.py`.
2. **Board:** add a milestone + tasks to `handoff/ROADMAP.md` (task prefix, e.g. `DESK-`, `TRN-`, `FT-`) and a brief `handoff/<TRACK>_WORKER.md`.
3. **Worker:** `git worktree add …/InferenceLab.worktrees/<id> -b morphy/<id>-worker main`, copy the worktree permission file, then `morph-ctl new-chat --folder InferenceLab --canvas "InferenceLab/Inference Lab.canvas/Inference Lab.canvas" --provider … --cwd <worktree> --title "<Name> Worker" --tags inferencelab,<id>`, and add it to `orchestration/agents.json`. With 3 agents already working, park or close one first.
4. **Results:** the worker writes `orchestration/status/<id>.json`, `results/telemetry/<id>.json` and `results/<id>/experiments/EXP-*`. The cards pick up any platform in `platforms.json`. Training/fine-tuning tracks need their own record fields (loss, eval) before the Research card shows them; add them to `benchmarks/METHODOLOGY.md` first.
5. **Canvas:** add a fourth track frame to the right of the Kaggle frame (same size, chat left + generated note right), give it a new accent from the frame palette, and add `["<id>", "<Label> Track.md"]` to the note list at the end of `render_cards.mjs`.
