# Dashboard specification (3 native Morphy HTML cards)

Built by the orchestrator in ORC-03. Freemium allows exactly 3 HTML cards.

## Data path (from https://www.appmorphy.com/docs/build-cards; verify in the installed version)
Cards are sandboxed: **a card can't read repo files, run shell commands or reach the GPUs.** Use only supported mechanisms:
1. The repo holds plain JSON written by workers and the orchestrator (sources below). These are the source of truth.
2. Each card gets a **refresh script** registered in `~/.config/Morphy/.morph/card-generators.json` (Node, ≤2 min, env `MORPHY_CARD_DATA`). The script reads the repo JSON files and writes a compact view into the card's data. The card's ⟳ button (or `morph.refresh`) runs it.
3. The card reads its data with `postMessage` `morph.data.get`. Also include a `morphy-facts` JSON block so the orchestrator can read headline numbers.

**No invented or interpolated values.** Every value shows its source file and timestamp. Anything older than its staleness limit is shown as **STALE**, a missing source as **NO DATA**, and a platform without a live session as **DISCONNECTED**. Cloud GPUs are never polled from the card, and there's no keep-alive.

## Card 1: Mission Control
Sources: `handoff/ROADMAP.md` (task table), `orchestration/agents.json` (new, small: per agent name, provider, Morphy chat id, branch, current task id, `updated`), bridge `status --json` output saved by the refresh script.

Shows: agents (name, provider, state from the bridge: running/asleep/waiting/closed), assigned task per agent, milestones with status and progress (DONE / total tasks), blockers (BLOCKED rows + reason), REVIEW queue, latest updates (last 5 commits on `main` + workers' last result line).

## Card 2: Compute Monitor
Sources: `results/telemetry/colab.json`, `results/telemetry/kaggle.json`. Workers write these **only while they're doing real work**: `nvidia-smi` snapshot + `free` + experiment id + session start. Schema:
```json
{"platform":"kaggle-dual-t4","updated":"ISO-8601","connected":true,"session_started":"ISO-8601",
 "gpus":[{"index":0,"name":"Tesla T4","mem_used_mib":0,"mem_total_mib":15360,"util_pct":0,"temp_c":0}],
 "ram":{"used_gib":0,"total_gib":31},"active_experiment":"EXP-K0001","quota_remaining_h":null,
 "source":"nvidia-smi via run kernel | colab-mcp cell"}
```
Kaggle batch runs can't report live, so their telemetry is the last run's monitor summary (`results/kaggle/run/<ts>/bench/*.json`, `manifest.json`) plus `kaggle kernels status`. Label it "last run", not "live". Remaining quota: show `null` / "unknown" unless the user reads it from Kaggle settings. Staleness: Colab 10 min; Kaggle shows the age of the last run.

## Card 3: Research Dashboard
Sources: `results/*/experiments/EXP-*/metadata.json` + `benchmark.json` + `quality.json` (format in `benchmarks/METHODOLOGY.md` → "Experiment record"), plus the `summary.json` files of the bench runner.

Shows a table per hardware profile: model, backend + revision, quant, config, pp t/s ± sd, tg t/s ± sd, TTFT, peak VRAM per GPU, peak RAM, quality (PPL / task score). Baseline vs best config, with the delta and whether it's significant. Experiment history with verdict (ACCEPTED / REJECTED + one-line reason). Never put rows from different hardware profiles into the same comparison.
