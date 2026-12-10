# Decisions log

Format: ID · date · decision · why · status. Add new entries at the bottom; don't rewrite old ones. Mark them superseded instead.

| ID | Date | Decision | Why | Status |
|---|---|---|---|---|
| D-01 | 2026-12-10 | InferenceLab is its own git repo, branch `main` | the parent `~/Projects` is an unrelated, commit-less repo; MCP local scope is keyed by repo path | active |
| D-02 | 2026-12-10 | colab-mcp pinned to `b9ab389`, local scope, with the `$BROWSER` hook `scripts/colab-mcp-browser.sh` + `COLAB_NOTEBOOK_URL` | the default handshake opens a scratch notebook that consumes the single-use MCP handshake ("Disconnected from local Colab MCP" incident) | active |
| D-03 | 2026-12-10 | **llama.cpp is the baseline backend** on both T4 platforms | sm_75 CUDA support, all split modes (`none/layer/row/tensor`), MoE expert placement flags, upstream `qwen4exp` support | active. Other engines are researched against it |
| D-04 | 2026-12-10 | Primary MoE model: **Qwen4-35B-A3B Q4_K_M (ggml-org GGUF @ a13293c9)** | the user's target name verified on HF; official GGUF; ~19.4 GiB GPU-resident [E] fits on 2×T4 | active, pending EXP-K0001 |
| D-05 | 2026-12-10 | Multi-GPU baseline = `-sm layer`; compare `row`, `tensor`, and 1 GPU + `-ncmoe`; study communication before writing custom multi-GPU code | the user's instruction; layer split sends one hidden state per token across PCIe | active |
| D-06 | 2026-12-10 | Kaggle runs are batch kernels via the official CLI: a build kernel (binaries as output) plus a run kernel attaching it via `kernel_sources`; models go to scratch disk, never `/kaggle/working` | avoids recompiling (est. 30–45 min) every run; `/kaggle/working` is capped at 20 GB and saved with the version; no interactive/persistent sessions | active |
| D-07 | 2026-12-10 | One shared methodology (`benchmarks/METHODOLOGY.md`) and runner (`benchmarks/run_llama_bench.py`) for all platforms; hardware-specific results stay separate | comparability; single-GPU results don't predict dual-GPU results | active |
| D-08 | 2026-12-10 | No major restructuring while Session A is active. Platform code stays where it is (`kaggle/`, `scripts/bootstrap-colab.sh`); extract shared code only when two real implementations need it | avoid conflicts and premature abstraction | active |
| D-09 | 2026-12-10 | `handoff/CURRENT_STATE.md` becomes the single source of project state. `docs/PROJECT_STATE.md` stays Session A's live log until its handoff, then the orchestrator merges it and replaces it with a pointer | avoid two diverging state files without disturbing the active session | active |
| D-10 | 2026-12-10 | Orchestration uses Morphy native features plus the documented bridge (`morph-ctl.mjs`) plus markdown/JSON files in this repo. **No custom orchestration framework** | the user's instruction; the bridge covers spawn/send/results/status | active |
| D-11 | 2026-12-10 | Stay on Morphy **Freemium**: 3 agents (orchestrator + 2 workers), 1 linked folder, 3 dashboard cards | $0 budget; the plan fits Freemium exactly | active |
| D-12 | 2026-12-10 | Recommended providers: Colab Worker = **Claude** (not Codex), Kaggle Worker = **Codex or Antigravity** (orchestrator to verify) | Codex lacks working `tools/list_changed` support for colab-mcp (#23441); Antigravity has no MCP and can't ask for permission | **proposed**; the orchestrator verifies and finalizes |
