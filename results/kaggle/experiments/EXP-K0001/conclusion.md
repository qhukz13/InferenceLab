# EXP-K0001: Qwen4-35B-A3B Q4_K_M on Kaggle 2× T4, split-mode baseline

**Verdict: INCONCLUSIVE** (pending orchestrator review).
- **Established:**
  - The model runs fully GPU-resident on 2× T4.
  - The smoke test passes.
  - Perplexity is equal for layer and tensor split.
  - The tensor-split and 1 GPU + `-ncmoe 18` numbers are stable across ABBA rounds.
- **Not established:**
  - The `-sm layer` throughput. Its two ABBA rounds differ by up to 7×, and the cause is unknown.
  - `-sm row`, which can't run at this llama.cpp revision.

Run: kernel `inferencelab-run` v1, 2026-12-11 14:42:06–14:54:42Z (script 12.6 min, kernel log span 12.7 min). llama.cpp `42db93ea2` (CPU-built, sm_75, NCCL 2.28.3). Model `ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9`, 3 files, 30.64 GiB (byte sizes checked). Raw files: `results/kaggle/run/20261211-145800Z/il/`.

## Results (`benchmark.json`; t/s, mean of 2 ABBA rounds ± max(within-run sd, between-run sd), per-round means in brackets)
| config | pp512 | tg128 | pp512 @ d4096 | tg128 @ d4096 | peak VRAM GPU0 / GPU1 | median busy SM MHz, round 1 / round 2 |
|---|---|---|---|---|---|---|
| `-sm layer` | 493 ± 525 [122.0, 864.3] | 42.3 ± 10.2 [35.1, 49.6] | 471 ± 495 [120.6, 820.8] | 41.8 ± 9.5 [35.1, 48.5] | 10 629 / 10 589 MiB | 1335, 1537 / 1477, 1470 |
| `-sm tensor` | **1253 ± 41** [1282.5, 1224.2] | **51.7 ± 1.0** [52.4, 51.0] | **1121 ± 68** [1143.1, 1098.4] | **49.3 ± 1.1** [50.1, 48.5] | 11 233 / 11 233 MiB | 1395, 1320 / 1275, 1290 |
| 1 GPU + `-ncmoe 18` | 313.5 ± 7.0 [318.5, 308.6] | 23.5 ± 0.4 [23.8, 23.2] | 325.0 ± 2.5 [325.6, 324.4] | 23.1 ± 0.2 [23.0, 23.1] | 12 959 / 105 MiB | 1545 / 1567 (GPU0) |
| `-sm row` | failed (exit 1 at model load, both rounds) | | | | — | — |

`-r 3` per round, `-fa 1`, `-ngl 99`, n_batch 2048, n_ubatch 512, f16 KV, n_threads 2. VRAM is the nvidia-smi peak (the idle baseline was 0 MiB). The peak llama-bench RSS is 20.3 GiB for layer and tensor (mmapped CPU-side PLE + token_embd), and 12.8 GiB for `-ncmoe 18`. Throttle reason during busy samples was mostly `0x4` (SW power cap, 70 W) for every config.

**Quality** (`quality.json`): wikitext-2 test, `-c 512`, 32 chunks:
- **PPL layer 6.0929 ± 0.1747, tensor 6.0822 ± 0.1739.** The difference (0.011) is far below either stderr, so the split modes are equal in quality.
- The smoke test passed (17×23 → "391", `-sm layer`).

## Findings
1. **Fit (hypothesis confirmed).**
   - Layer split uses ~10.4 GiB per GPU and tensor split 11.0 GiB per GPU. That leaves ≥ 3.6 GiB headroom per GPU against the 14 911 MiB that llama.cpp sees.
   - The earlier ~19.4 GiB GPU-side estimate (`docs/MODEL_SELECTION.md`) matches: about 20.7–21.9 GiB total, including compute buffers and the KV cache at depth 4096.
   - One T4 with the first 18 layers' experts on the CPU also fits (12.7 GiB).
2. **Tensor split is the fastest and most stable mode measured.**
   - Its between-round spread is ≤ 4.7 %.
   - No "NCCL not compiled in" or "NCCL init failed" warning appeared. ggml logs only the fallback, so NCCL AllReduce was used (inferred from `ggml-cuda.cu` at this revision).
   - Its busy SM clocks ran 6–14 % lower than layer's round 2, because of the power cap. Per METHODOLOGY a clock difference above 5 % confounds the comparison, but here it works against tensor.
3. **Layer split throughput is bimodal; cause unknown.**
   - Round 1 (the first bench process, ~1.5 min after the 30 GiB download finished) was uniformly slow: all 3 reps at pp512 116–124 t/s and tg128 33–36 t/s.
   - Round 2 (the last process) gave pp512 864 and tg128 49.6.
   - The layer perplexity run after the bench was also slow: 12.59 s per 2048-token pass vs 3.14 s for tensor. So the slow state isn't explained by a cold page cache alone.
   - By the methodology's 2× rule, the layer aggregate is not distinguishable from tensor in decode (51.7 vs 42.3 ± 10.2). In prefill, tensor beats even layer's fast round by 45 %.
   - Untested hypotheses:
     - page cache / writeback state of the lazily read 10.7 GiB PLE table;
     - CPU thread placement (n_threads 2 on 2 cores / 4 threads);
     - pipeline scheduling in layer mode.
4. **`-sm row` is unsupported in this build, not OOM.**
   - `llama-model.cpp:1443` throws "device CUDA0 does not support split buffers": the CUDA backend at `42db93ea2` no longer exports `ggml_backend_split_buffer_type`.
   - llama-bench still accepts `-sm row`. It fails within 1.1 s at model load.
5. **P2P was not available in this session.**
   - torch reported `can_device_access_peer` 0→1 and 1→0 as False, although the user's 2026-12-10 session measured 9.89 GB/s P2P. Same PHB topology and driver 580.178.04.
   - Inter-GPU traffic in this run was therefore host-staged (pinned H2D 12.25 / D2H 13.1 GB/s on GPU0).
   - `gpu_comm_bench` crashed on a tool bug (synchronize on the pinned host tensor's device), so there is no small-message latency data. The bug is fixed in `tools/gpu_comm_bench.py` but not re-run.
6. **Single GPU + `-ncmoe 18`** gives 23.5 t/s decode and 314 t/s prefill. That's 45 % of tensor split's decode, with one GPU idle. This is the reference for the Colab single-T4 offload plan.

## Side effects / caveats
- Every stage ran sequentially in one session, and the bench order was ABBA (round 1: layer, row, tensor, cpu_moe; round 2 reversed). Layer ran first in round 1 and last in round 2, so its order effect can't be separated from the "first process after download" effect with this data.
- Decode was measured at batch 1 with synthetic tokens (llama-bench). TTFT and server latency were not measured.

## Next (proposed, needs approval)
- **KAG-02a.** Reproduce the layer anomaly cheaply: 3 separate layer processes with `vmstat`/`iostat` sampling, `lazy_mode` on and off, and n_threads 2 vs 4, plus the fixed comm bench. Bounded, about 15 GPU-min [E].
- Then the KAG-02 optimization batch, based on tensor split.
