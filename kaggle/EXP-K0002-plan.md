# EXP-K0002 (KAG-02a) plan: why is `-sm layer` bimodal?

Status: **approved by the orchestrator 2026-12-11** (one run kernel, `max_run_min` ≤ 30). Times marked **[E]** are estimates until the run's logs exist.

## Hypothesis (from EXP-K0001 data and the llama.cpp `42db93ea2` source)
The slow state is a **page-cache effect, not a split-mode effect**:
- `llama-bench` draws synthetic tokens with `std::rand()` and never calls `srand` (`tools/llama-bench/llama-bench.cpp:2152-2190`). So every process sees the **same token stream**.
- The PLE table `per_layer_token_embd` is 10.73 GiB (160 M rows × 72 B, IQ4_NL). It sits in file 2 of 3 at offset 302 031 424 (`results/kaggle/prep/ple-location-2026-12-11.log`).
  - It is marked `TENSOR_READ_LAZY` (`src/models/qwen4exp.cpp:219`). Lazy mode `auto` applies to tensors over 4 GiB (`src/llama-model-loader.cpp:1192`).
  - The range is mapped with `POSIX_MADV_RANDOM`, so there is no readahead (`src/llama-mmap.cpp:746`).
  - Each token gathers 16 rows (16 hashed 3-gram heads), and so touches 16 random pages.
- A process whose token rows aren't in the page cache pays ~16 random 4 KiB disk reads per token. EXP-K0001's slow layer round cost an extra 7–8 ms per token in both prefill and decode, consistent with ~0.5 ms per read [E].
  - In EXP-K0001, layer happened to be the first process after the download.
  - The layer perplexity run was the first to see wikitext tokens.
  - Tensor was never first, which is why it looked stable.
- The container has a 30 GiB cgroup limit (`probe.json`) and the model is 30.6 GiB, so loading the GPU weights (~19.5 GiB through the page cache) can push PLE pages out.

## Predictions, and what would refute them
| # | prediction | refuted if |
|---|---|---|
| P1 | `tensor_cold` (PLE evicted) is as slow as `layer_cold` | `tensor_cold` is fast while `layer_cold` is slow: then the cause is split-mode specific |
| P2 | the warm processes (`*_warm_*`) are fast for both modes, ±5 % across the 3 layer processes | a warm process with few major faults is still slow |
| P3 | `layer_cold_nolazy` (`-lm none -lzm off`: PLE read into RAM at load) is fast after a longer load | it is slow despite having no PLE page faults |
| P4 | `-t 4` vs `-t 2` changes warm throughput by < 5 % | ABBA difference beyond 2× sd |
| P5 | `ppl_tensor_cold` s/pass ≫ `ppl_tensor_warm` (EXP-K0001: layer-first 12.59 vs 3.14 s/pass) | equal s/pass |

Each step's evidence:
- PLE-range and per-file page-cache residency before and after (`mincore`);
- the process tree's rusage (major faults, block reads, CPU time);
- the runner's per-process `.gpu.csv` (SM clock, power, throttle reasons);
- a 1 s `/proc` sampler over the whole stage (`diag/host.csv`: page cache, dirty/writeback, `pgmajfault`, CPU iowait/steal, blocked processes, disk reads).

Evicting uses `posix_fadvise(DONTNEED)` on our own model files only (after `fsync`). There is no global `drop_caches` on a shared host.

## What runs
One GPU kernel, pushed with `scripts/kaggle.sh push run kaggle/configs/run-exp-k0002-layer-diag.json`. It uses the same slug and the same attached CPU-built `42db93ea2` sm_75 build as EXP-K0001. The model is the same pinned revision (`a13293c9`) with byte sizes checked. There is no smoke test and no depth-4096 test: both were already established by EXP-K0001.

## Stages, caps and estimates
Every subprocess runs in its own process group with a timeout (the tree is killed on timeout). Every timeout is also capped by what is left of `max_run_min = 27`, counted from script start. A diag step starts only if its `min_left_s` (180–360 s) is still left, so the low-priority steps at the end are dropped first.

| # | stage | cap | expected [E] | on failure |
|---|---|---|---|---|
| 0 | Kaggle start, unpack | Kaggle | 1–3 min | — |
| 1 | `probe` | 300 s | 0.5 min | recorded |
| 2 | `comm_bench`: `nvidia-smi topo -m/-p2p r/-p2p w`, then the fixed `gpu_comm_bench` (P2P flag, 4 KiB–256 MiB both directions, host-staged) | 3×60 + 300 s | 1–2 min | recorded |
| 3 | `llama_binaries`: rev `42db93ea2`, `ldd`, `--version` | 480 s | 0.3 min | **abort** before the download |
| 4 | `download_model` (30.6 GiB, size check) | 900 s | 2.5–5 min (EXP-K0001: 151 s) | **abort** the model stages |
| 5 | `diag`, 19 steps in this order: | | ≈ 11 min | per step: recorded, next step runs |
| | evict → `tensor_cold`, `tensor_warm` (+ NCCL INFO log) | 420 / 240 s | 2 min | |
| | evict → `layer_cold`, `layer_warm_a`, `layer_warm_b` | 420 / 240 / 240 s | 2.5 min | |
| | evict → `layer_cold_nolazy` (`-lm none -lzm off`) | 480 s | 2 min | |
| | threads ABBA: tensor t2, t4, t4, t2; layer t4, t4, t2 | 240 s each | 2.5 min | |
| | evict → `ppl_tensor_cold` (8 chunks, `-lv 4` loader log), `ppl_tensor_warm` | 420 / 240 s | 2 min | |
| 6 | `metadata.json`, `manifest.json` | — | s | — |

- **Expected: ~19 GPU-min [E]** (script ~16 min plus start/save).
- **Hard ceiling: ~30 GPU-min** (27 min budget plus ~3 min start/save) [E].
- Kaggle's 12 h session limit is the outer backstop.

## After the run (0 GPU-min)
1. `scripts/kaggle.sh fetch run`, then check `kernels status` shows COMPLETE.
2. Record EXP-K0002 (baseline_ref EXP-K0001): per-step table (t/s, majflt, PLE residency, busy SM MHz), conclusion with each prediction confirmed or refuted, and `results/telemetry/kaggle.json` (last-run).
3. Update the profile P2P note from `comm.json` and the topo output.
4. Strip any URLs or account data from committed logs.
