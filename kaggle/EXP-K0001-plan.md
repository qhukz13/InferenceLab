# EXP-K0001 GPU plan (KAG-01b), for approval

Status: **approved by the user 2026-12-10** (one GPU run; ceiling ~105 GPU-min, `max_run_min` 100), gated on the build v2 verification below. All times are estimates **[E]** until the run's logs exist.

**Change after approval (within the approved ceiling):** the bench runs with `--abba 2` (forward, then reversed config order), as `benchmarks/METHODOLOGY.md` ("Run order and power caps", merged from `main` after EXP-C0001) requires for A-vs-B comparisons on 70 W T4s. This raises the expected cost from ~35 to ~50 GPU-min [E]. The hard ceiling is unchanged, and 15 min of the budget are reserved for perplexity.

## What runs
One GPU kernel: `scripts/kaggle.sh push run` → `qhukz13/inferencelab-run`, private, `machine_shape: NvidiaTeslaT4` (2× T4), internet on. It attaches the CPU-built `qhukz13/inferencelab-llamacpp-build` output via `kernel_sources` (llama.cpp `42db93ea2`, sm_75; build cost 0 GPU-min).

Config: `kaggle/configs/run-qwen4-35b-a3b-q4km.json`. Model: `ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9`, Q4_K_M, 3 files, 30.63 GiB (exact byte sizes pinned). Suite: `benchmarks/suites/multi-gpu-split.json` (layer, row, tensor, 1 GPU + `-ncmoe 18`; pp512 and tg128 at depth 0 and 4096; `-r 3` per round, 2 ABBA rounds; `-fa 1`). Every config also gets `<name>.gpu.csv` (SM clock, power, throttle reasons).

## Stages, caps and estimates
Every subprocess runs in its own process group with a timeout. On timeout the whole tree is killed, so no orphaned `llama-bench` keeps holding the GPUs. Each timeout is also capped by what remains of `max_run_min = 100` (counted from script start). A stage that would start with less than 2 min left is skipped.

| # | Stage | Cap | Expected [E] | On failure |
|---|---|---|---|---|
| 0 | Kaggle session start, unpack embedded tools | Kaggle | 1–3 min | — |
| 1 | `probe` (`hw_probe.py`: both GPUs, topology, driver) | 300 s | < 1 min | recorded, continue |
| 2 | `comm_bench` (P2P / host-staged sweep 4 KiB–256 MiB) | 300 s | 1–3 min | recorded, continue |
| 3 | `llama_binaries`: find the tarball under `/kaggle/input/**`, check build rev = `42db93ea2`, `ldd` (no "not found"), `llama-bench --version` | 300 + 60 + 120 s | < 1 min | **abort the run** (no download, no GPU stages). Total cost ≈ 3–5 GPU-min |
| 4 | `download_model`: ≥ 33 GiB free outside `/kaggle/working`, 30.6 GiB `snapshot_download`, byte-size check | 1800 s | 3–12 min | **abort** the model stages |
| 5 | `smoke`: `llama-completion -sm layer -fa on`, 17×23 → "391" | 900 s | 1–3 min | recorded, continue |
| 6 | `bench`: 4 configs × 2 ABBA rounds | 900 s per config run; stage cap = min(4800 s, budget left − 900 s reserved for perplexity) | 25–40 min | a per-config OOM/timeout is recorded, and the next config runs |
| 7 | `perplexity`: wikitext-2 (`ggml-org/ci` @ `927b3642`), `-c 512`, 32 chunks, `-sm layer` and `-sm tensor` | 1200 s per mode | 3–8 min | per-mode failure recorded |
| 8 | `metadata.json` + `manifest.json` written to `/kaggle/working/il/` | — | seconds | — |

- **Expected total: ~50 GPU-min [E]** (range 35–75).
- **Hard ceiling: ~105 GPU-min** = 100-min budget + ~3 min startup + ~2 min output save [E].
- Failure modes that are likely and still produce data:
  - `-sm row` may OOM (the 3D expert tensors aren't row-split).
  - `-sm tensor` is marked EXPERIMENTAL upstream and may not support the hybrid gated-delta-net layers.
  - Both are recorded as failed configs, never dropped.

## Not covered by the caps
- The perplexity dataset download (4.7 MB) runs in-process with huggingface_hub's own network timeouts.
- Kaggle's 12 h session limit is the outer backstop.

## Before pushing
1. User approval for ≤ 105 GPU-min worst case (~35 expected), and the remaining weekly GPU quota (visible only in the user's Kaggle settings).
2. Build verified: `results/kaggle/build/<ts>/build-info.json` shows rev `42db93ea2`, `cuda_elf_archs: ["sm_75"]`, an NCCL library, and `ldd` with only `libcuda.so.1` unresolved (the driver lib is mounted only on GPU machines).
3. A lower cap is one edit (`max_run_min`). At 60 the plan still covers the expected case, but perplexity is the first stage cut if the bench runs slow.

## After the run (0 GPU-min)
`scripts/kaggle.sh fetch run` → `results/kaggle/run/<UTC ts>Z/`. Then:
- Copy `metadata.json`, bench `summary.json` + per-config JSON (`benchmark.json`), perplexity (`quality.json`), and the stderr tails (`logs.txt`) into `results/kaggle/experiments/EXP-K0001/`. Write `conclusion.md`.
- Write `results/telemetry/kaggle.json` (`mode: last-run`).
- Update `profiles/kaggle-dual-t4.json` from `probe.json` and `comm.json`.
