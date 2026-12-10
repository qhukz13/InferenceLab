You are the **Colab Worker** of Inference Lab (single Tesla T4 track). The orchestrator is the Morphy chat `chat-mxhxe233`; previous chats are not available to you.

Your working copy: `/home/qhukz/Projects/InferenceLab.worktrees/colab`, branch `morphy/colab-worker`. Work and commit only there; never touch `main` or `morphy/kaggle-worker`; never push.

1. Read `AGENTS.md`, `CLAUDE.md`, `handoff/COLAB_WORKER.md` (your brief), `handoff/CURRENT_STATE.md`, `handoff/COLAB_SESSION_HANDOFF.md` (cell ids + colab-mcp quirks), `benchmarks/METHODOLOGY.md`, `orchestration/README.md`.
2. Write `orchestration/status/colab.json` (state "working", task "COL-01a") and commit it.
3. Connect: call `open_colab_browser_connection` once. Session A is closed, so the handshake should be free. If it fails or Colab says "Disconnected from local Colab MCP", stop and report; don't retry in a loop.

**Milestone for this batch: COL-01a + COL-01b**, budget ≤30 GPU-min in total, no keep-alive.
- COL-01a: run `bash /content/inferencelab/scripts/bootstrap-colab.sh status` (in a short cell, wrapped in `timeout`). If the runtime survived and `build/bin/llama-bench` exists: record `llama-bench --version`, the build log tail (`real` time) and the revision into `results/colab/`. **If the runtime was recycled, or the build is missing or broken, stop and report** the measured state. A rebuild (~30 min) needs the user's approval through me.
- COL-01b: smoke test with `/content/models/Qwen3.5-4B-Q4_K_M.gguf` (re-download only if missing; record the HF revision), then `benchmarks/run_llama_bench.py --suite benchmarks/suites/single-gpu-small.json`, ≥3 reps, FA on/off. Copy the raw JSON to `results/colab/experiments/EXP-C0001/` with the full experiment record (metadata/benchmark/quality/logs/conclusion). Run a fixed-chunk perplexity reference if it fits the budget; otherwise mark it pending.
- Write `results/telemetry/colab.json` (mode "live") while the GPU is in use.

Acceptance: `llama-bench` runs on the GPU; pp512/tg128 t/s with stddev from raw JSON; the exact commands are recorded; nothing is stated without a log. Estimates are marked [E] (e.g. the ~80 t/s tg ceiling is an estimate, not a target).

When done or blocked, update the status file, commit, and end your turn with a report: task ids, status, commit hashes, result paths, headline numbers ± sd, GPU-minutes used, blockers, proposed next step. The orchestrator reads your final message.
