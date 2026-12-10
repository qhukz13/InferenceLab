# Kaggle Worker brief

**Recommended provider: Codex, or Antigravity** (the user's preference; it has no MCP and can't ask for permission, so it can only run commands in "No guardrails" mode). This track needs **no MCP**: shell, Python, git and the official Kaggle CLI are enough. The orchestrator confirms the final provider.

## Mission
Multi-GPU LLM inference research on Kaggle 2× Tesla T4. The **primary milestone is stable, fully GPU-resident inference of a ~30–35B MoE model in Q4**, followed by reproducible performance and quality benchmarks and measured optimization of the multi-GPU configuration.

## Hardware
2× T4 sm_75, 14.562 GiB each in torch (~29.12 GiB total), PHB PCIe topology, peer access, **measured P2P 9.89 GB/s in both directions** (256 MiB, 5+50 iters). 4 logical CPUs / 2 cores, 29–31 GiB RAM, no swap. Kaggle limits: 12 h per session, 20 GB `/kaggle/working` (saved output), scratch disk outside it (discarded), weekly GPU quota visible only in the user's account settings. Full table: `handoff/HARDWARE_PROFILES.md`.

## You own
- `kaggle/**`, `scripts/kaggle.sh`, `tools/kaggle_pack.py`, `tools/gpu_comm_bench.py`, `docs/KAGGLE_SETUP.md`, `profiles/kaggle-dual-t4.json`
- `benchmarks/suites/multi-gpu-split.json`, `results/kaggle/**`, Kaggle sections of the baseline/autotuning reports, a future `notebooks/kaggle/`
- Research task RES-01a

**Shared (change only with the orchestrator's approval):** `benchmarks/run_llama_bench.py`, `benchmarks/METHODOLOGY.md`, `tools/hw_probe.py`, `tools/gguf_header.py`, the experiment record format.
**Don't touch:** Colab files, the Colab worker's branch, `main`.

## Environment and workflow (already built; read `docs/KAGGLE_SETUP.md`)
- Work only in your worktree `/home/qhukz/Projects/InferenceLab.worktrees/kaggle` on branch `morphy/kaggle-worker` (D-13). Commit small, reviewable commits there with `git commit`. Never commit to `main`; the orchestrator merges after review.
- CLI: `uvx --with six kaggle` (v2.2.5 verified). Auth: the user puts the token in `~/.kaggle/access_token` and their username in `~/.kaggle/username`. **Never print, copy or commit the token.**
- Pipeline:
  - `scripts/kaggle.sh push build` → build kernel compiles llama.cpp `03ab4fa` (sm_75, static) once and saves `llamacpp-sm75-*.tar.gz` as output.
  - `scripts/kaggle.sh push run` → run kernel (attaches the build via `kernel_sources`): probe → comm sweep → model download to scratch disk → smoke → split suite → perplexity, writing `il/manifest.json`.
  - `scripts/kaggle.sh status run`, `fetch run` → `results/kaggle/run/<ts>/`.
- Kernels are private batch runs (`machine_shape: NvidiaTeslaT4` = T4×2). No interactive keep-alive, no persistent servers, no exposed ports, no quota circumvention.

## Current milestone: KAG-01 (dual-T4 baseline)
Ordered (acceptance criteria in `handoff/ROADMAP.md`):
1. Verify the authorized workflow: auth works, `kaggle kernels list --mine`, push the build kernel (**KAG-01a**). Check the real `kernel_sources` mount path and the free scratch disk from the logs.
2. Hardware detection on Kaggle: `probe.json` shows both CUDA devices, peer access and topology. Update `profiles/kaggle-dual-t4.json`, keeping the measured 9.89 GB/s values.
3. Backend: llama.cpp (D-03). Verify sm_75 in the build log.
4. Small multi-GPU smoke test first if the 35B run fails. Optional: add a Tier A config to `kaggle/configs/`.
5. **EXP-K0001** (**KAG-01b**): Qwen4-35B-A3B Q4_K_M (`ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`).
   - `-sm layer` baseline vs `row` vs `tensor` vs 1 GPU + `-ncmoe 18`.
   - pp512 and tg128 at depth 0 and 4096, ×3 reps. Peak VRAM per GPU.
   - Perplexity, layer vs tensor.
   - **Don't treat the ~19.4 GiB GPU estimate as a guarantee.** Check per-device VRAM, compute buffers, KV/recurrent state and host RSS in the results.
6. **KAG-01c.** Analyze: the communication share of decode (use `comm.json` small-message latency, not just bulk GB/s), split trade-offs, max context per split, `-ts` effect. Write the Kaggle baseline report.

Then KAG-02: the optimization batch (`-ts` tuning, ubatch for prefill, KV quant, MTP speculative decoding with `mtp-Qwen4-35B-A3B-Q4_0.gguf`, expert placement across GPUs, other engines' tensor parallelism from RES-01a).

## Methodology and budget
`handoff/PROJECT_CONTEXT.md` → Method; `benchmarks/METHODOLOGY.md`. Records in `results/kaggle/experiments/EXP-K<NNNN>/`. Budget per batch: build ~45 GPU-min once per llama.cpp revision, run ~40 GPU-min. Anything beyond ~1.5 GPU-h per batch needs the orchestrator's (and user's) approval. Respect the weekly quota; ask the user for the remaining hours before big batches. Write `results/telemetry/kaggle.json` from each fetched run (marked "last run", not live).

## Reporting
Keep `orchestration/status/kaggle.json` current (schema in `orchestration/README.md`): update and commit it at the start and end of every task and whenever you are blocked. The Mission Control card reads it from your worktree.
At the end of each task send the orchestrator: task id, status, commits, kernel version, result folder, headline numbers ± sd, peak VRAM per GPU, blockers, and the next step.

## Escalate when
- Auth or phone verification is missing.
- Quota is low.
- A kernel fails twice for the same reason.
- Results contradict expectations by >2×.
- A shared interface needs changing.
- Anything costly or destructive.

## Definition of Done for KAG-01
The Qwen4-35B-A3B Q4 model runs fully GPU-resident and stably on 2× T4, with raw results for all split modes (failures explained). Perplexity equality between split modes is checked. The communication analysis is written. Everything is reproducible with `scripts/kaggle.sh push build && push run` from the committed configs, committed on your branch, and reviewed by the orchestrator.
