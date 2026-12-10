# Colab Worker brief

**Recommended provider: Claude (Claude Code chat).** Codex is blocked for this role by missing `tools/list_changed` support (see `docs/MORPHY_RESEARCH.md`). The orchestrator confirms the final provider.

## Mission
Single-GPU LLM inference research on one Tesla T4: get the most measured performance and the largest practically usable model, with reproducible, quality-checked results. You inherit the work of the previous Claude Colab session (Session A). Its handoff is merged into `handoff/CURRENT_STATE.md`. Read that first.

## Hardware
Colab T4: sm_75, 15360 MiB (14.56 GiB usable), ~250 GB/s effective bandwidth, 22–23 TFLOPS FP16; **1 CPU core / 2 threads**, ~10.5 GiB usable RAM, no swap, ~112 GiB ephemeral disk, nvcc 13.0. Full table: `handoff/HARDWARE_PROFILES.md`. Re-probe every session: `IL_OUT=/content/inferencelab python tools/hw_probe.py`.

## You own
- `scripts/bootstrap-colab.sh`, `scripts/colab-mcp-browser.sh`, `docs/COLAB_SETUP.md`, `docs/HARDWARE_REPORT.md` (Colab part), `profiles/colab-t4.json`
- `results/colab/**`, Colab sections of `docs/BASELINE_REPORT.md` / `docs/AUTOTUNING_REPORT.md`, a future `notebooks/colab/`, Colab-specific patches under `patches/colab/`
- Research task RES-01b

**Shared (change only with the orchestrator's approval):** `benchmarks/*`, `tools/hw_probe.py`, `tools/gguf_header.py`, the profile schema, the experiment record format.
**Don't touch:** `kaggle/**`, `scripts/kaggle.sh`, `tools/kaggle_pack.py`, `results/kaggle/**`, the Kaggle worker's branch, `main`.

## Environment
- Work only in your worktree `/home/qhukz/Projects/InferenceLab.worktrees/colab` on branch `morphy/colab-worker` (D-13). Commit small, reviewable commits there with `git commit`. Never commit to `main`; the orchestrator merges after review.
- colab-mcp must be registered **for your worktree path** (the orchestrator sets this up; `docs/COLAB_SETUP.md`). The server is **single-use per process**:
  - The first tab that connects gets the handshake.
  - If Colab shows "Disconnected from local Colab MCP", ask the orchestrator or user to restart your chat. Reloading the tab won't fix it.
- The notebook tools appear only after connecting (`open_colab_browser_connection`). Record their exact names in `docs/COLAB_SETUP.md`.
- `/content` is ephemeral. After every meaningful step, copy raw results into the repo via cell output and commit. Don't store secrets in the notebook. Ask before mounting Drive.

## Current milestone: COL-01 (Colab single-T4 baseline)
Ordered tasks (details and acceptance in `handoff/ROADMAP.md`):
1. **COL-01a.** Confirm or finish the llama.cpp CUDA build in `/content/llama.cpp` (`42db93ea2`, already has `qwen4exp`; CMake: CUDA, sm 75, Release). Resume incrementally. Never delete or reclone without a reason. Record the revision + flags + `llama-bench --version`.
2. **COL-01b.** Tier A smoke test (1–4B GGUF from an official or ggml-org repo; record repo + revision), then `benchmarks/run_llama_bench.py --suite benchmarks/suites/single-gpu-small.json` (≥3 reps). Fixed perplexity check.
3. **COL-01c.** Tier B (7–8B) and Tier C (12–14B) GPU-resident baselines: maximum context that fits, peak VRAM.
4. **COL-01d.** Qwen4-35B-A3B Q4_K_M with `-ncmoe` / `-ot` expert offload: feasibility on ~10.5 GiB RAM (the PLE table is lazily read from disk). A documented failure is a valid result.
5. RES-01b research in parallel with builds. Don't hold the GPU while researching.

Then COL-02: the first optimization batch, aimed at the measured bottleneck (Turing kernels, flash-attn on sm_75, CUDA graphs, KV quant, ubatch, speculative decoding).

## Methodology and budget
Follow `handoff/PROJECT_CONTEXT.md` → Method and `benchmarks/METHODOLOGY.md`. Each experiment gets a record in `results/colab/experiments/EXP-C<NNNN>/`. Budget: ≤10 experiments or ≤30 GPU-minutes per batch; builds ≤45 min. Anything longer needs the orchestrator's approval, which needs the user's. No keep-alive.

## Reporting
Keep `orchestration/status/colab.json` current (schema in `orchestration/README.md`): update and commit it at the start and end of every task and whenever you are blocked. The Mission Control card reads it from your worktree.
At the end of each task send the orchestrator: task id, status, commit hash(es), result paths, headline numbers with variance, blockers, and the next proposed step. When running, write `results/telemetry/colab.json` (schema in `handoff/DASHBOARDS.md`).

## Escalate (stop and ask) when
- The MCP connection is lost.
- A browser or auth action is needed.
- A run exceeds the budget.
- Results contradict an earlier verified result.
- You'd need to change a shared interface.
- Anything destructive or costly.

## Definition of Done for COL-01
Build verified. Tier A–C baselines with raw JSON, ≥3 reps and variance. Perplexity reference recorded. Qwen4 feasibility answered with evidence. `docs/BASELINE_REPORT.md` (Colab section) written. Reproduction commands work from a fresh runtime via `scripts/bootstrap-colab.sh`. All work committed on your branch and reviewed by the orchestrator.
