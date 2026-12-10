# Project state

_Last updated: 2026-12-10. Two Claude sessions work in this repo: a Colab session (drives the T4 notebook via MCP) and a Kaggle/planning session. Re-read this file and `git log` before editing it._

## Hardware targets
| Profile | Role | Status |
|---|---|---|
| `colab-t4` | single-GPU optimization; finish the initial baseline first | MCP connected; hardware probe done (`docs/HARDWARE_REPORT.md`) |
| `kaggle-dual-t4` | **primary for 30–35B MoE**, multi-GPU | CLI pipeline ready, blocked on API token |
| `desktop-pascal` | low-VRAM CPU/GPU hybrid | later (needs CUDA ≤ 12.x: CUDA 13 dropped sm_61) |

## Done
- Colab MCP registered (local scope, pinned `b9ab389`) with a `$BROWSER` hook that opens the T4 notebook directly (`docs/COLAB_SETUP.md`). The server is single-use per process.
- Colab hardware probe: `results/hw/probe-2026-12-10.json`, `docs/HARDWARE_REPORT.md`, `profiles/colab-t4.json`. Key numbers: 243 GB/s D2D, 22.3 TFLOPS FP16 GEMM, 12.3 GB/s H2D pinned, 1 physical CPU core, ~10.5 GiB usable RAM.
- Kaggle profile `profiles/kaggle-dual-t4.json`, including user-measured P2P 9.89 GB/s in both directions (256 MiB, PHB topology).
- **Primary model verified: Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, GGUF arch `qwen4exp`, supported in llama.cpp `03ab4fa` 2026-12-10). Q4_K_M = 30.6 GiB, but 11.2 GiB of that is the PLE/token-embedding tables. llama.cpp keeps those CPU-side with lazy reads, so **~19.4 GiB is GPU-resident**, about 9.7 GiB per T4. This is an estimate (`docs/MODEL_SELECTION.md`).
- Shared methodology and harness: `benchmarks/METHODOLOGY.md`, `benchmarks/run_llama_bench.py` (tested with a fake binary), suites `multi-gpu-split` (layer / row / tensor / 1 GPU + CPU-MoE) and `single-gpu-small`.
- Tools: `tools/hw_probe.py` (Colab + Kaggle, multi-GPU, P2P, topology), `tools/gpu_comm_bench.py` (4 KiB–256 MiB, P2P vs host-staged), `tools/gguf_header.py` (remote GGUF tensor budget, no download).
- Kaggle pipeline: `tools/kaggle_pack.py`, `kaggle/{build,run}_main.py`, `scripts/kaggle.sh`, `docs/KAGGLE_SETUP.md`.

## Blocked on user
- **Kaggle**: API token at `~/.kaggle/access_token` (chmod 600) + username in `~/.kaggle/username`; account must be phone-verified (needed for GPU + internet).

## Roadmap
### Colab (single T4): finish the initial baseline
1. ~~Resume the build~~ **In progress (2026-12-10 ~18:45 UTC).** `/content/llama.cpp` at `42db93ea2` (2026-12-10) **has `src/models/qwen4exp.cpp`**, so no pull is needed. CMake config is CUDA / sm75 / Release. An earlier full-target build had been **suspended (state `T`) in a tmux shell** for ~20 min with no progress; it was killed and restarted via `bootstrap-colab.sh` (bench/cli/server/perplexity/gguf-split targets only, log `/content/inferencelab/build.log`). `fattn.cu` and `gated-delta-net-mma.cu` took ~1–2 min each once the build was actually running; they only looked slow because the old build was suspended. Check with `!bash /content/inferencelab/scripts/bootstrap-colab.sh status`.
   - Tier A model already on the runtime: `/content/models/Qwen3.5-4B-Q4_K_M.gguf` (ggml-org, 3 032 091 584 B, size verified vs HF). Same hybrid gated-delta-net family as Qwen4, so it exercises those kernels.
   - If the runtime was recycled, `/content` is gone: re-run the probe-free path, i.e. write `scripts/bootstrap-colab.sh` into a cell, run it, and re-download.
2. Tier A smoke + `single-gpu-small` suite (`benchmarks/run_llama_bench.py`) → `docs/BASELINE_REPORT.md`.
3. Later: Qwen4 Q4_K_M with `-ncmoe ~15`. Feasibility is limited by ~10.5 GiB of host RAM and 1 CPU core.

### Kaggle (2×T4): primary MoE milestone
1. `scripts/kaggle.sh push build` → `push run` = **EXP-K0001**: probe, comm sweep, Qwen4 Q4_K_M fully GPU-resident, `-sm layer` (baseline) vs `row` vs `tensor` vs 1 GPU + CPU-MoE, pp512 / tg128 at depth 0 and 4096, ×3 reps, perplexity layer vs tensor. Budget ≈ 1.5 GPU-hours.
2. Analyze communication overhead. With layer split, decode crosses PCIe once per token (~8–32 KiB), so latency, not the 9.89 GB/s bandwidth, is what matters (`comm.json` small-size rows).
3. Autotune round 1: `-ts` ratio (output head on the last GPU), `-ub/-b` for prefill, KV quant, ctx 8K/32K, MTP speculative decoding (`mtp-Qwen4-35B-A3B-Q4_0.gguf`).
4. Quality suite (`tests/`): deterministic exact-answer + code tasks, holdout split.

### Research (local, no GPU)
- ik_llama.cpp, ExLlamaV3, KTransformers, the Basalt build of Qwen4 (`jesdga/Qwen4-35B-A3B-Basalt`): sm_75 + multi-GPU compatibility → `docs/RESEARCH_REPORT.md`, `docs/COMPATIBILITY_MATRIX.md`.

## Open questions
- Kaggle quotas, disk size and the `kernel_sources` mount path (the first run's probe answers the disk question).
- Does `-sm tensor` support `qwen4exp`'s hybrid layers? EXP-K0001 will show.

Handoff written: `handoff/COLAB_SESSION_HANDOFF.md` @ 9ec9207
