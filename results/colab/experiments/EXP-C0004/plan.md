# EXP-C0004 (PLAN, not run): Qwen4-35B-A3B Q4_K_M on one Colab T4 with expert offload (COL-01d)

_Status: desk study, 2026-12-11. No GPU was used: the Colab GPU quota is exhausted. Every number here is an **estimate [E]** unless it cites a measured file. The arithmetic is in `estimate.py` → `estimate.json`, which lists its inputs and labels its assumptions._

## Question
Can Qwen4-35B-A3B Q4_K_M (`ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, 3 split files, 32.90 GB = 30.63 GiB) run on one Colab T4 (14543 MiB free VRAM, 10.64 GiB MemAvailable, **no swap**, 1 CPU core / 2 threads)? It would need routed experts split between GPU and CPU, no swap thrash and no OOM, and usable speed.

## Desk answer [E]: feasible, inside a narrow window
- **Split:** `-ncmoe 19` (the routed experts of layers 0–18 on the CPU, layers 19–39 on the GPU), `--repack 0`/`-nr`, mmap (default load mode), `-c` ≤ 32768, FA on.
- **VRAM [E]:** 13.1–13.9 GiB of the 14.2 GiB free at 32k context: 2582 MiB dense weights + 21 × 432 MiB experts + 783 MiB KV/indexer/recurrent + 0.7–1.5 GiB compute.
- **Host [E]:** 8.0 GiB of CPU-side experts plus 1.1–2.1 GiB other, i.e. a 9.1–10.1 GiB working set against 10.64 GiB available. Headroom is 0.5–1.5 GiB.
- **Speed [E]:** decode 15–24 t/s; pp512 140–280 t/s.

| ctx | `-ncmoe` lower bound (VRAM, 1 GiB fit margin) | `-ncmoe` upper bound (host headroom ≥ 0.5 GiB) | window |
|---|---|---|---|
| 8192 | 17 (opt.) / 19 (pess.) | 21 (opt.) / 19 (pess.) | 17–21 / exactly 19 |
| 32768 | 19 / 20 | 21 / 19 | 19–21 / **empty** with margin; 19 works if the margin drops to 0.5 GiB |

"opt." and "pess." are the two ends of the assumption ranges in `estimate.py` (compute buffers 0.7–1.5 GiB, process anon RSS 1.0–1.5 GiB, touched embedding pages 0.1–0.6 GiB). **The run must measure those three numbers first;** they decide whether the 32k window exists.

## Why these settings (source-checked at llama.cpp `42db93ea2`, the build we use)
1. **`-ncmoe N`** keeps the experts of the *first* N layers on the CPU. It adds `blk.<i>.ffn_(up|down|gate|gate_up)_(ch|)exps` overrides to the CPU buffer type (`common/arg.cpp:2754`, regex `LLM_FFN_EXPS_REGEX`, `common/common.h:1301`).
2. **Repack must be off.** A CPU override goes through `select_weight_buft` over the CPU extra buffer types (`src/llama-model-loader.cpp:1393-1397`). On this Xeon (AVX2/AVX-512, no VNNI; `results/hw/probe-2026-12-10.json`) Q4_K expert tensors qualify for `q4_K_8x8` repacking (`ggml/src/ggml-cpu/repack.cpp`, Q4_K branch: `ggml_cpu_has_avx2()` and `ne[1] % 8 == 0`). CPU_REPACK buffers are allocated memory, and their type has `is_host = nullptr`. That has two consequences:
   - (a) The experts become ~8 GiB of **anonymous, non-reclaimable RSS** instead of page cache. That is close to the OOM line with no swap.
   - (b) The scheduler's op-offload copies a CPU weight to the GPU for big batches only when `ggml_backend_buffer_is_host(src->buffer)` (`ggml/src/ggml-backend.cpp:1434`; the CUDA threshold is `GGML_OP_OFFLOAD_MIN_BATCH`, default 32, `ggml-cuda.cu:199-200`). With repack, **prefill of 19 expert layers would run on 1 CPU core** [E: ~50–100 t/s]. The MoE cache also skips non-host experts (`src/llama-moe-cache.cpp:1071`).

   With `--repack 0` the experts stay mmap'd (CPU_Mapped, host). They are then reclaimable page cache, prefill is offloaded to the GPU, and the MoE cache can serve them.
3. **The PLE table (10.73 GiB) and `token_embd` (0.50 GiB) cost almost no RAM.** `per_layer_token_embd` is created with `TENSOR_READ_LAZY` (`src/models/qwen4exp.cpp:219`). The default lazy mode `auto` reads rows on demand for marked tensors larger than 4 GiB, which requires mmap (`include/llama.h:220-224`). Each token touches 16 rows. This is why the 30.6 GiB file is plausible on a 12.7 GiB VM at all.
4. **`-fit` already does this split automatically.** It fills layers back to front and overflows the MoE tensors of the earliest layers to the CPU (`common/fit.cpp:575-625, 717-735`). It aborts if the user also passes overrides (`common/fit.cpp:571-573`), it doesn't account for host RAM, and with `-c` unset it would shrink the context first (as for EXP-C0003). So always pass `-c` explicitly. Fit maximises GPU use, which also minimises host use, so its choice should fall inside the window.
5. **`--moe-cache-mib`** (marked [EXPERIMENTAL] in `include/llama.h:409-410`; `src/llama-moe-cache.{h,cpp}`) keeps recently and frequently used experts of host-resident layers in a GPU cache (LRU per frequency class). Misses are uploaded, or computed on the CPU (`--moe-cache-cpu-share`). With the default `-lm auto` it pins up to RAM/2 − 4 GiB of mmap'd experts (≈2.3 GiB here, `llama-moe-cache.cpp:833`). Pinned memory is locked and cannot be reclaimed, so it **shrinks the host headroom**. When unpinned experts don't fit in the page cache it switches to O_DIRECT reads. It is an alternative to a static `-ncmoe`, e.g. `-cmoe` plus a ~9 GiB cache holding ~53 % of all 10240 experts. Its hit rate is unknown; it is not in llama-bench, so test it with llama-cli or llama-perplexity.

## Memory model [E] (`estimate.json`)
| item | size | where | basis |
|---|---|---|---|
| routed experts | 432 MiB/layer (1.69 MiB/expert, 256 experts, 8 active) | GPU for layers N..39, CPU (mmap) for 0..N-1 | header: 16.875 GiB / 40 |
| dense weights (attention + linear-attn 1.47, norms/HC 0.34, shared experts 0.13, routers 0.08, output head 0.51 GiB) | 2582 MiB | GPU | header |
| token_embd 0.50 + PLE 10.73 GiB | ~0.1–0.6 GiB touched | CPU, mmap / lazy | header + source (3) |
| KV f16: 10 full-attention layers × 2 KV heads × 256 × K,V | 20 KiB/token | GPU | header kv |
| QSA indexer keys (4 heads × 128, pooled by 4) | ≤ 2.5 KiB/token (upper bound) | GPU | header kv; exact layout not checked |
| recurrent state: 30 GDN layers, f32 | ≈ 63 MiB/sequence | GPU | generic SSM formula; exact qwen4exp layout not checked |
| compute buffers incl. one offloaded expert layer for prefill | 0.7–1.5 GiB | GPU | assumption, to measure |

## Speed model [E]
- **Decode:** every token reads all 2.52 GiB of dense weights plus 8/256 of each expert layer. GPU at the measured power-capped 139–148 GB/s effective (EXP-C0002). CPU experts: 19 × 13.5 MiB = 256 MiB per token on 1 core at 8–15 GB/s (assumption). Plus 0.2–0.6 ms GPU↔CPU sync per CPU layer. Total ≈ **15–24 t/s**. Even with every expert on the GPU, the dense read alone would cap decode at ≈30 t/s.
- **Prefill (op-offload, pageable uploads at 3–6 GB/s):** each 512-token ubatch uploads 19 × 432 MiB = 8.0 GiB. That gives ≈ **140–280 t/s** pp512. `-ub 2048` amortises the upload over 4× the tokens, but costs VRAM (compute buffer) and therefore a higher `-ncmoe`.
- **Failure mode:** if the host working set exceeds MemAvailable, mmap'd expert pages are evicted and re-read from the overlay disk. Each token needs ~256 MiB of expert pages, so decode would fall below ~1 t/s [E]. That shows up as major page faults, not as an OOM kill, as long as the experts are mmap'd and not repacked.

## Run plan (for when quota returns; ≤10 experiments, ≤30 GPU-min of attached GPU runtime)
Prerequisites:
- (a) A llama.cpp `42db93ea2` build on the runtime. A fresh runtime needs an ~84 min rebuild (`results/colab/col01a-build-verify-*.txt`), which needs user approval and is not part of these 30 min.
- (b) Download the 3 splits from the pinned revision: ~5–6 min at the 87–108 MB/s seen in COL-01c [E]. Check each sha256 against the HF etag:
  - `00001` → `3541f3a4…`
  - `00002` → `5adee87d…`
  - `00003` → `70d8ede7…`
- (c) Before any load, start a sampler with nvidia-smi (0.5 s) plus `/proc/meminfo` (MemAvailable, Cached, Mlocked) and `/proc/<pid>/status` (RssAnon, RssFile) and `/proc/vmstat` pgmajfault. Fix from EXP-C0003: start it as a plain backgrounded command and kill its own pid.

| # | step | command core (all `-m …-00001-of-00003.gguf -ngl 99 -fa on`) | measures | GPU-min [E] |
|---|---|---|---|---|
| 1 | fit probe | `llama-cli -c 32768 --repack 0 -fit on -st -n 16 -p "Say hi." -v --log-file` | chosen overflow layers, projected vs actual VRAM, compute-buffer size, RSS split, MemAvailable | 3 |
| 2 | manual split, pivot | `llama-bench --repack 0 -ncmoe 19 -p 512 -n 128 -r 3` | pp512, tg128, peak VRAM / RSS / faults | 3 |
| 3 | one more layer on the GPU | same, `-ncmoe 17` (or the lowest that the step-1 numbers allow) | VRAM limit, tg gain per GPU layer | 3 |
| 4 | one more layer on the CPU | same, `-ncmoe 21` | host limit, page faults | 3 |
| 5 | repack effect | `-ncmoe 19 --repack 1` | prefill without offload, anon RSS | 3 |
| 6 | bigger ubatch | `-ncmoe 19/20 -ub 2048 -p 2048` | prefill with amortised uploads, compute buffer | 3 |
| 7 | MoE cache | `llama-cli -cmoe --repack 0 --moe-cache-mib <step-1 free − margin>` with a fixed 256-token generation | tg vs static split, pinned MiB, hit rate if logged | 4 |
| 8 | quality + smoke | `llama-perplexity -c 512 --chunks 32` at the chosen split, plus the deterministic smoke prompt | PPL reference (Kaggle EXP-K0001 has the same settings) | 4 |

Total ≈ 26 GPU-min plus the download. If step 1 shows the host working set above MemAvailable − 0.5 GiB at 32k, rerun steps 2–4 at `-c 8192`. If step 2 shows sustained major faults, stop: that is the documented-failure outcome. No A-vs-B claim is made here without ABBA. Steps 2–6 are a feasibility sweep, so it reports single runs with clocks, marked as such.

## Acceptance (from ROADMAP COL-01d)
"No swap/OOM thrash; honest result." Pass: one split loads at ctx ≥ 8192, completes tg128 with < ~1 major fault per token in steady state, and keeps MemAvailable ≥ 0.5 GiB throughout. Otherwise the documented failure, with the measured limits, is the result.

## Open points
- Exact indexer-cache and recurrent-state layouts for qwen4exp (`src/models/qwen4exp.cpp`, 1643 lines) were not traced. They are < 1 GiB at 32k either way.
- `llama-fit-params` (`tools/fit-params`) would print the fit plan without a full load. It is now in `scripts/bootstrap-colab.sh` TARGETS for the next build.
- The CPU Q4_K throughput on this 1-core Skylake-class Xeon is the largest decode uncertainty (factor ~2).
