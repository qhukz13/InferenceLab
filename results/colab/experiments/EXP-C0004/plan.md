# EXP-C0004 (PLAN, not run): Qwen4-35B-A3B Q4_K_M on one Colab T4 with expert offload (COL-01d)

- **Status:** desk study, v2 (2026-12-11). No GPU was used; the Colab GPU quota is exhausted.
- **Estimates:** every number is an **estimate [E]** unless it cites a measured file. The arithmetic is in `estimate.py` → `estimate.json`, which lists its inputs and labels its assumptions.
- **What v2 adds:** a calibration against the Kaggle **EXP-K0001** "1 GPU + `-ncmoe 18`" row (§ "What EXP-K0001 changes"). v1's numbers are kept in git history (`a5bd608`).

## Question
- **Model:** Qwen4-35B-A3B Q4_K_M, `ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`. Three split files, 32.90 GB = 30.63 GiB.
- **Target:** one Colab T4 with 14543 MiB free VRAM, 10.64 GiB MemAvailable, **no swap**, and 1 CPU core / 2 threads.
- **Conditions:** routed experts split between GPU and CPU, no swap thrash, no OOM, and usable speed.

## Desk answer v2 [E]: feasible; the window is wider than in v1
- **Split:**
  - `-ncmoe 18–19`: the routed experts of the first 18–19 layers on the CPU, the rest on the GPU.
  - `-c` ≤ 32768, FA on.
  - Repack is an open choice; step 2 vs step 3 of the run plan decides it:
    - **on** (the default, as in K0001): the experts become anonymous memory, and running out of RAM is a hard OOM kill;
    - **off** (`--repack 0`): the experts stay as reclaimable page cache, and running out of RAM shows up as page faults and a slowdown.
- **VRAM [E]:**
  - At 32k with `-ncmoe 19`: 12.5–13.0 GiB of the 14.2 GiB free.
  - At 32k with `-ncmoe 18`: 12.9–13.5 GiB.
  - K0001's measured peak of 12 959 MiB, at `-ncmoe 18` and ≤ 4.6k context, sets the scale.
- **Host [E]:**
  - At `-ncmoe 19`: a 9.1–10.1 GiB working set against 10.64 GiB available.
  - At `-ncmoe 18`: 8.7–9.7 GiB.
- **Speed [E]:**
  - Decode is 14–22 t/s at `-ncmoe 19` and 14–23 t/s at 18, against K0001's **measured 23.49 ± 0.38 t/s** with 2 cores.
  - pp512 is 150–240 t/s with repack on and 140–280 t/s with repack off, against K0001's **measured 313.5 ± 7.0 t/s**.

| ctx | `-ncmoe` lower bound (VRAM, 1 GiB fit margin) | `-ncmoe` upper bound (host headroom ≥ 0.5 GiB) | window v2 | v1 window |
|---|---|---|---|---|
| 8192 | 17 (opt.) / 18 (pess.) | 21 (opt.) / 19 (pess.) | 17–21 / 18–19 | 17–21 / 19 |
| 32768 | 18 / 19 | 21 / 19 | 18–21 / **19** | 19–21 / empty |

- **What "opt." and "pess." mean:** the two ends of the ranges in `estimate.py`.
  - Compute buffers are now **340–904 MiB**, calibrated from K0001 plus a 32k allowance. v1 assumed 700–1500 MiB.
  - Process anon RSS besides experts is 1.0–1.5 GiB.
  - Touched embedding pages are 0.1–0.6 GiB.
- **The host bound is now the binding one.** The run measures it first.

## What EXP-K0001 changes (external evidence, `results/kaggle/experiments/EXP-K0001/`)

**The K0001 row.**
- **Config:** 1 GPU + `-ncmoe 18`, `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -d 0,4096 -r 3 -sm none -mg 0 -ncmoe 18`, ABBA × 2.
- **Model and build:** the same model file and the same llama.cpp `42db93ea2`.
- **Results:**
  - tg128 **23.49 ± 0.38**, pp512 **313.5 ± 7.0**, tg128 @ d4096 23.08 ± 0.23, pp512 @ d4096 325.0 ± 2.6 t/s;
  - nvidia-smi peak **12 959 MiB** on GPU0, with an idle baseline of 0;
  - VmRSS peak **12 554 / 13 063 MiB**;
  - mean GPU utilisation 50 %.
- **Raw JSON** (`il/bench/round1/single_gpu_cpu_moe.json`): `n_threads` 2, `repack` true, `n_ubatch` 512, `n_batch` 2048.

| | Kaggle K0001 | Colab | Consequence for EXP-C0004 |
|---|---|---|---|
| CPU model | "Intel Xeon @ 2.00 GHz", AVX-512 F/BW/VL (`il/probe.json`) | the same string and ISA (`results/hw/probe-2026-12-10.json`) | same core type |
| Cores / threads | **2 / 4** | **1 / 2** | half the CPU expert throughput at the default thread count |
| 1-thread memcpy bandwidth | 10.44 GB/s | 10.61 GB/s | the cores are comparable; the gap is the number of cores |
| llama-bench default `n_threads` | 2 | **1** (`EXP-C0002/bench/round1/fa_on.json`) | add a `-t 2` (hyper-threading) step |
| CPU kernels | binary built AVX2-only (`GGML_NATIVE=OFF`; `system_info` "AVX2 = 1", no AVX-512) | own build `GGML_NATIVE=ON` (AVX-512), or the Kaggle tarball if `prebuilt-binaries.md` (b) is chosen | with the Kaggle tarball the CPU code is identical to K0001; with the own build it is a small extra difference [E] |
| MemAvailable | 30.2 GiB, no swap | **10.64 GiB**, no swap | see "RSS" below |
| Page cache vs model | 30 GiB of cache vs a 30.6 GiB model: most of it stays cached | 10.6 GiB: it cannot | every new process re-reads ~20 GiB from disk [E], and that load time is GPU-attached time; evicted expert pages cost major faults with repack off |
| GPU | T4, 70 W cap, median busy SM 1545–1567 MHz | T4, 70 W cap | VRAM figures carry over directly |

**1. VRAM (carries over directly).**
- The weights on the GPU at `-ncmoe 18` are 12 086 MiB (dense 2582 + 22 × 432), and the cache at 4.6k context is 164 MiB [E].
- The measured 12 959 MiB, minus 105–369 MiB of CUDA context, leaves **340–604 MiB for compute buffers at `-ub 512`**.
- v1 assumed 700–1500 MiB. v1 would have predicted 12 950–13 750 MiB plus context, so its pessimistic end is ruled out at `-ub 512`.
- v2 uses 340–904 MiB, which adds up to 300 MiB of growth at 32k [E]. That moves the VRAM lower bound down by about one layer and opens the 32k window at `-ncmoe 19`.

**2. RSS: the 12.8 GiB does not carry over as a requirement.**
- K0001's figure is VmRSS (`run_llama_bench.py:47-50`), which counts anonymous memory plus every mmap'd file page the process still maps.
- With 30 GiB free, nothing was evicted. The GPU-resident configs even show 20.3 GiB of RSS, although almost all of their weights are on the GPU.
- With repack on, at least **7.6 GiB** of the 12.8 GiB is anonymous memory: the 18 × 432 MiB repacked experts (source-derived). The other ≤ 5.2 GiB is other anon plus file pages, and file pages are reclaimable.
- So on Colab the binding numbers are the non-reclaimable anon plus the hot file set:
  - **repack on, `-ncmoe 18`:** anon 8.6–9.1 GiB [E], which leaves 1.5–2.0 GiB of the 10.64 GiB for page cache;
  - **repack on, `-ncmoe 19`:** anon 9.0–9.5 GiB, leaving 1.1–1.6 GiB;
  - **repack off:** anon is only 1.0–1.5 GiB, but the 7.6–8.0 GiB of experts have to stay in the page cache to avoid re-reads.
- The run therefore records RssAnon / RssFile / MemAvailable / pgmajfault, not VmRSS alone.
- **Proposal to the orchestrator (shared file):** let `run_llama_bench.py` also sample RssAnon and RssFile, so that Kaggle and Colab RSS can be compared.

**3. Decode: K0001 is the ceiling for Colab.**
- Back-out from K0001:
  - 1/23.49 t/s = 42.6 ms per token;
  - minus the GPU part (2879 MiB per token at 139–148 GB/s, 20.4–21.7 ms);
  - minus sync (18 × 0.2–0.6 ms);
  - leaves **10.1–18.6 ms** for 243 MiB of CPU experts per token.
- That is 13.7–25.4 GB/s on 2 threads, or **6.9–12.7 GB/s per thread**, assuming linear scaling, which is conservative for 1 thread. v1 assumed 8–15 GB/s.
- With 1 thread, Colab gets **14–22 t/s at `-ncmoe 19`**. It cannot beat K0001's 23.5 t/s at a similar split unless hyper-threading or AVX-512 add CPU throughput [E].

**4. Prefill with repack on is much better than v1 assumed.**
- v1 said that without op-offload, prefill of the CPU layers would run on one core at about 50–100 t/s [E].
- K0001, also without offload (the repack buffer is not a host buffer), measured **313.5 t/s on 2 threads**.
- Back-out: (1.63 s per ubatch − 0.4–0.8 s of GPU) × 2 threads / 18 layers = 0.093–0.137 s per layer per thread.
- Colab with 1 thread and 19 layers: **150–240 t/s [E]**. That overlaps the repack-off estimate of 140–280 t/s, where op-offload uploads 8 GiB of pageable data per ubatch.
- So prefill does not decide the repack question. **The memory behaviour does:** hard OOM with repack on versus a graceful slowdown with repack off.

**5. One core.**
- The same core runs the CUDA backend thread (kernel launches, copies, scheduler) and the CPU expert math.
- llama-bench's default `-t 1` leaves the hyper-threaded sibling idle. `-t 2` may add 0–20 % or may cause contention [E]. This gets its own step.

## Why these settings (source-checked at llama.cpp `42db93ea2`, the build we use)

1. **`-ncmoe N` keeps the experts of the *first* N layers on the CPU.** It adds `blk.<i>.ffn_(up|down|gate|gate_up)_(ch|)exps` overrides to the CPU buffer type (`common/arg.cpp:2754`, regex `LLM_FFN_EXPS_REGEX`, `common/common.h:1301`).

2. **Repack is a trade-off, not a must-off** (revised in v2).
   - A CPU override goes through `select_weight_buft` over the CPU extra buffer types (`src/llama-model-loader.cpp:1393-1397`).
   - On this Xeon, Q4_K experts qualify for `q4_K_8x8` repacking (`ggml/src/ggml-cpu/repack.cpp`, Q4_K branch: `ggml_cpu_has_avx2()` and `ne[1] % 8 == 0`).
   - CPU_REPACK buffers are allocated memory, and their type has `is_host = nullptr`. That has three consequences:
     - (a) The experts become ~7.6–8 GiB of **anonymous, non-reclaimable memory**. With no swap, overshooting means an OOM kill.
     - (b) There is no op-offload for big batches, because it needs `ggml_backend_buffer_is_host(src->buffer)` (`ggml/src/ggml-backend.cpp:1434`; the threshold is `GGML_OP_OFFLOAD_MIN_BATCH`, default 32, `ggml-cuda.cu:199-200`). Prefill of those layers therefore runs on the CPU. **K0001 shows this is fine** (point 4 above).
     - (c) The MoE cache skips non-host experts (`src/llama-moe-cache.cpp:1071`).
   - With `--repack 0` the experts stay mmap'd (CPU_Mapped, host). They are then reclaimable page cache, prefill is offloaded, and the MoE cache can serve them.

3. **The PLE table (10.73 GiB) and `token_embd` (0.50 GiB) cost almost no RAM.**
   - `per_layer_token_embd` is created with `TENSOR_READ_LAZY` (`src/models/qwen4exp.cpp:219`).
   - The default lazy mode `auto` reads rows on demand for marked tensors larger than 4 GiB, which requires mmap (`include/llama.h:220-224`).
   - Each token touches 16 rows.
   - K0001 is consistent with this: a 30.6 GiB model ran with a peak VmRSS of 12.8 GiB at `-ncmoe 18`.

4. **`-fit` already does this split automatically.**
   - It fills layers back to front and overflows the MoE tensors of the earliest layers to the CPU (`common/fit.cpp:575-625, 717-735`).
   - It aborts if the user also passes overrides (`common/fit.cpp:571-573`).
   - It doesn't account for host RAM.
   - With `-c` unset it would shrink the context first, as for EXP-C0003, so always pass `-c` explicitly.

5. **`--moe-cache-mib`** (marked [EXPERIMENTAL]: `include/llama.h:409-410`, `src/llama-moe-cache.{h,cpp}`).
   - It keeps hot experts of host-resident layers in a GPU cache. It needs `--repack 0` (point 2c).
   - With `-lm auto` it pins up to RAM/2 − 4 GiB, about 2.3 GiB here (`llama-moe-cache.cpp:833`). That **shrinks the host headroom**.
   - It is an alternative to a static `-ncmoe`. It is not in llama-bench.

## Memory model [E] (`estimate.json`)

| Item | Size | Where | Basis |
|---|---|---|---|
| Routed experts | 432 MiB/layer (1.69 MiB/expert, 256 experts, 8 active) | GPU for layers N..39; CPU for 0..N−1 (mmap, or anon if repacked) | header: 16.875 GiB / 40 |
| Dense weights (attention + linear-attn 1.47, norms/HC 0.34, shared experts 0.13, routers 0.08, output head 0.51 GiB) | 2582 MiB | GPU | header |
| token_embd 0.50 + PLE 10.73 GiB | ~0.1–0.6 GiB touched | CPU, mmap / lazy | header + source (3) |
| KV f16: 10 full-attention layers × 2 KV heads × 256 × K,V | 20 KiB/token | GPU | header kv |
| QSA indexer keys | ≤ 2.5 KiB/token (upper bound) | GPU | header kv; exact layout not checked |
| Recurrent state: 30 GDN layers, f32 | ≈ 63 MiB/sequence | GPU | generic SSM formula |
| Compute buffers at `-ub 512` | **340–604 MiB at ≤ 4.6k ctx**; 340–904 MiB allowed at 32k | GPU | **K0001 calibration**, plus a 300 MiB growth assumption |

## Speed model [E]

**Decode.**
- The GPU reads 2.52 GiB of dense weights plus 8/256 of each GPU expert layer at 139–148 GB/s (EXP-C0002).
- The CPU reads 19 × 13.5 MiB = 256 MiB per token at **6.9–12.7 GB/s per thread** (K0001 back-out), with `-t 1`.
- Sync costs 0.2–0.6 ms per CPU layer.
- Total: **14–22 t/s at `-ncmoe 19`**.

**Prefill.**
- Repack on: the CPU layers are computed on the CPU at 0.093–0.137 s per layer-thread per ubatch (K0001), plus 0.4–0.8 s of GPU. That gives **150–240 t/s**.
- Repack off: 8.0 GiB of pageable uploads per ubatch at 3–6 GB/s, plus GPU time. That gives **140–280 t/s**.

**Failure modes.**
- **Repack on:** if anon exceeds MemAvailable, the process is OOM-killed, at load or later.
- **Repack off:** expert pages are evicted and re-read from the overlay disk. Each token needs ~256 MiB of them, so decode would drop below ~1 t/s [E], visible as major faults.

## Run plan v2 (for when quota returns; ≤10 experiments, ≤30 GPU-min of attached GPU runtime)

**Prerequisites:**
- (a) A llama.cpp `42db93ea2` binary on the runtime: a rebuild (~84 min, needs approval) or a prebuilt one (`results/colab/plans/prebuilt-binaries.md`). Neither counts towards these 30 min.
- (b) Download the 3 splits from the pinned revision: ~5–6 min at 87–108 MB/s (COL-01c) [E]. Check the sha256 of each:
  - `00001` → `3541f3a4…`
  - `00002` → `5adee87d…`
  - `00003` → `70d8ede7…`
- (c) Before any load, start a sampler: nvidia-smi every 0.5 s, `/proc/meminfo` (MemAvailable, Cached, Mlocked), `/proc/<pid>/status` (**RssAnon, RssFile**), and `/proc/vmstat` pgmajfault. Start it as a plain background command and kill its own pid (the EXP-C0003 fix).

**Common args:** `-m …-00001-of-00003.gguf -ngl 99 -fa 1`.

| # | Step | Command core | Measures | GPU-min [E] |
|---|---|---|---|---|
| 1 | Fit probe | `llama-cli -c 32768 --repack 0 -fit on -st -n 16 -p "Say hi." -v --log-file` | chosen overflow layers, projected vs actual VRAM, compute buffer at 32k, load time from disk, RssAnon/RssFile | 3 |
| 2 | **K0001-identical** | `llama-bench -p 512 -n 128 -d 0,4096 -r 3 -ncmoe 18` (repack on, default `-t 1`) | **direct Colab vs Kaggle comparison** on the same command; anon with repack; MemAvailable minimum | 5 |
| 3 | Repack off | step 2 with `--repack 0`, `-d 0` | prefill offload vs CPU; page faults; RssFile | 2 |
| 4 | Hyper-threading | winner of steps 2–3 with `-t 2`, `-d 0` | does the sibling thread help or hurt | 2 |
| 5 | One more GPU layer | best so far with `-ncmoe 17` (or the lowest step 1 allows), `-d 0` | VRAM limit; tg gain per GPU layer | 2 |
| 6 | Bigger ubatch | best split, `-ub 2048 -p 2048 -n 0` | prefill with amortised uploads; compute-buffer growth | 3 |
| 7 | MoE cache | `llama-cli -cmoe --repack 0 --moe-cache-mib <step-1 free − margin>`, fixed 256-token generation | tg vs the static split; pinned MiB | 4 |
| 8 | Quality + smoke + 32k load | `llama-perplexity -c 512 --chunks 32` at the chosen split; deterministic smoke; `llama-cli -c 32768` load + 16 tokens | PPL against K0001 (6.0929 layer / 6.0822 tensor, same settings); 32k fit confirmation | 5 |

**Budget and decision rules.**
- Total ≈ 26 GPU-min plus the download.
- **Expected result of step 2 [E]:**
  - tg128 14–23 t/s (K0001: 23.49 ± 0.38);
  - pp512 150–250 t/s (K0001: 313.5 ± 7.0);
  - nvidia-smi peak within ~0.3 GiB of K0001's 12 959 MiB;
  - RssAnon 8.6–9.1 GiB;
  - VmRSS below K0001's 12.8 GiB if Colab evicts file pages.
- If step 2 shows MemAvailable < 0.5 GiB, or is OOM-killed, repack on is out for Colab: continue with `--repack 0` from step 3.
- If step 3 shows sustained major faults, lower the CPU share (step 5) or stop. That is the documented-failure outcome.
- Steps 2–6 are a feasibility sweep: single runs (each `-r 3`) with clocks, marked as such, and no A-vs-B claim without ABBA. Step 2 vs K0001 is a cross-platform comparison, not an A/B on the same machine.

## Acceptance (from ROADMAP COL-01d)
"No swap/OOM thrash; honest result." The experiment passes if one split meets all of these:
- it loads at ctx ≥ 8192;
- it completes tg128 with < ~1 major fault per token in steady state;
- it keeps MemAvailable ≥ 0.5 GiB throughout.

Otherwise the result is the documented failure, with the measured limits.

## Open points
- The exact indexer-cache and recurrent-state layouts for qwen4exp were not traced. They are < 1 GiB at 32k either way.
- `llama-fit-params` would print the fit plan without a full load. It is in the TARGETS of `scripts/bootstrap-colab.sh` and in the Kaggle tarball.
- **The largest decode uncertainty is now how CPU throughput scales from 2 threads to 1**, a factor of ≤ 2. The calibration assumes linear scaling (conservative). K0001 does not record RssAnon/RssFile, so the RSS split above is source-derived.
- The 0.4–0.8 s GPU time per ubatch is still an assumption. K0001's fast layer-split round (0.59 s) sits inside it, but that config is bimodal.
