# KAG-02 plan (draft, 2026-12-11): optimization batch on 2× T4, tensor split

_Status: plan only, nothing here has run. It needs the orchestrator's review and the user's approval of the GPU budget. "[E]" marks an estimate. Times are based on EXP-K0001 process durations (warm tensor process with 4 tests: 33.5 s; download: 151 s)._

## Basis
- **Baseline (D-19):** `-sm tensor`, `-fa 1`, `-ngl 99`, f16 KV, `-ub 512 -b 2048`, `-t 2`.
  - pp512 **1253 ± 41**, tg128 **51.7 ± 1.0** t/s (EXP-K0001).
  - Peak VRAM 11 233 MiB per GPU, so ≥ 3.6 GiB per GPU is free at depth 4096.
- **No P2P in that session:** tensor-split AllReduce (NCCL) was host-staged.
- **Decode under the 70 W cap:** throttle reason `0x4` was set for every config. Speedups must save GPU cycles per token, not add bandwidth (same finding as COL-02).
- **KV is small on this hybrid model** (GGUF header, `results/kaggle/prep/qwen4-hparams-2026-12-11.log`):
  - only 10 of 40 layers are full attention (`full_attention_interval` 4);
  - 2 KV heads × 256 dims;
  - so KV ≈ 20 KiB/token in f16 [E], ≈ 0.6 GiB at 32 k context [E].
  - KV quantization is therefore mostly about very long context (the model's `context_length` is 1 048 576), not about speed at short depth.
- **MTP heads ship as separate files** in the pinned repo (`results/kaggle/prep/hf-tree-qwen4-35b-a3b-2026-12-11.log`) (`ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9`):
  - `mtp-Qwen4-35B-A3B-Q8_0.gguf` (2 006 806 176 B);
  - `…-Q4_0.gguf` (1 087 188 640 B);
  - `…-BF16.gguf`.
  - llama.cpp `42db93ea2` has the qwen4exp MTP graph (`src/models/qwen4exp.cpp:323-340`) and `--spec-type draft-mtp` with `-md` (common/arg.cpp).
  - A draft pinned to one device with `-devd` drops the inherited `-sm tensor` (`common/speculative.cpp:3204-3210`).
  - `llama-bench` has no speculative mode, so MTP is measured through `llama-server` `/completion` timings (`predicted_per_second`, `draft_n`, `draft_n_accepted`).
- **`-ts` is honoured in tensor mode:** split boundaries follow the `-ts` proportions (`src/llama-model.cpp:1082-1101`).
- **Depends on EXP-K0002 (KAG-02a, running now):**
  - Every KAG-02 session starts with an untimed warm-up process, so no measured config is "first after download".
  - If EXP-K0002 confirms the lazy-PLE cold-cache explanation, and `-lm none -lzm off` costs nothing warm, all KAG-02 configs use it, and E8 below shrinks to a check.
  - If EXP-K0002 shows a thread effect, `-t` is fixed accordingly.

## Method (all experiments)
- Tensor split, the model above, FA on, `-ngl 99`.
- Steps run through the `kaggle/run_main.py` diag stage (one process per step, per-step env, rusage, `/proc` sampler, SM-clock CSV).
- A-vs-B comparisons run ABBA order (A B B A) with `-r 3`.
- Accept a gain only if it is beyond 2× sd, not clock-confounded (busy SM clock within 5 %, per METHODOLOGY / D-16), and PPL is within stderr where quality can move.
- Each experiment gets its own `EXP-K00NN` record with baseline_ref EXP-K0001 (or EXP-K0002 if it changes the baseline settings).

## Two GPU batches, each ≤ 30 GPU-min (CLAUDE.md batch rule)
Fixed overhead per Kaggle session ≈ 6 min [E]: start 2, probe 0.5, binaries 0.3, download 2.5, save 0.5, warm-up 0.5. The comm bench is not repeated.

### KAG-02b: llama-bench knobs (one run kernel, `max_run_min` 27) ≈ 24 GPU-min [E]
| # | exp | hypothesis | A vs B (ABBA) | tests | metric, acceptance | min [E] |
|---|---|---|---|---|---|---|
| E1 | EXP-K0003 ubatch | `-ub 2048` raises long-prompt prefill: 256 experts / 8 active means ~16 tokens per expert per 512-token ubatch, so the MoE GEMMs are small. Larger ubatches also mean fewer host-staged AllReduce rounds per token. | `-ub 512` vs `1024` vs `2048`, `-b 2048` | pp2048 at d0 and d8192 | pp t/s Δ > 2× sd; peak VRAM delta | 5 |
| E2 | EXP-K0004 KV q8_0 | q8_0 KV costs < 2× sd in speed at depth, and PPL stays within stderr. KV VRAM per token halves. | `-ctk/-ctv f16` vs `q8_0` | pp512 + tg64 at d16384, `-r 2`; PPL `-c 512 --chunks 32` with q8_0 | t/s Δ; VRAM Δ (→ KiB/token); PPL vs 6.0822 ± 0.1739 | 8.5 |
| E3 | EXP-K0005 `-ts` | the default even split is already balanced (VRAM was symmetric), so a skew is ≤ noise | `-ts 1,1` vs `0.45,0.55` vs `0.55,0.45` | pp512, tg128 at d0 | t/s Δ beyond 2× sd; VRAM per GPU | 2 |
| E4 | EXP-K0006 CUDA graphs | graphs cut per-token launch cost, which matters more at capped clocks | default vs `GGML_CUDA_DISABLE_GRAPHS=1` (per-step env, no shared-runner change) | tg128, pp512 at d0 | tg Δ and t/s per GHz | 1.5 |
| E5 | EXP-K0007 depth sweep | tensor-split decode drops < 15 % from d0 to d32768: only 10 attention layers, compressed QSA | f16, one config, 2 processes | pp512, tg128 at d0 / d8192 / d32768, `-r 2` | t/s vs depth with between-process spread | 5 (cut first if short on time) |

### KAG-02c: llama-server, speculative decoding (one run kernel, `max_run_min` 27) ≈ 22 GPU-min [E]
This needs a small server driver, `kaggle/server_bench.py` (to write, 0 GPU-min). It:
- starts `llama-server` on localhost;
- waits for `/health`;
- sends 3 fixed prompts with `/completion` (`temperature 0`, `n_predict 256`, `cache_prompt false`);
- records the `timings` block and the generated text;
- stops the server.

The process-group kill and the budget work like the other stages. MTP head download: Q8_0, 1.87 GiB, ~10 s.

| # | exp | hypothesis | A vs B (ABBA) | metric, acceptance | min [E] |
|---|---|---|---|---|---|
| E6 | EXP-K0008 MTP Q8_0 | the MTP head turns spare GPU time into decode speed: ≥ 1.3× generation t/s at acceptance ≥ 0.6, identical greedy text | server baseline vs `-md mtp-…-Q8_0.gguf --spec-type draft-mtp` (draft inherits tensor split) | `predicted_per_second`, `draft_n_accepted / draft_n`, text identity, TTFT (`prompt_ms`) | 6 |
| E7 | EXP-K0009 MTP placement and draft length | pinning the draft to GPU0 (`-devd CUDA0`, no AllReduce for the draft) beats the tensor-split draft; best `--spec-draft-n-max` in {1, 2, 3} | best E6 variant vs `-devd CUDA0`; then n-max 1/2/3 on the winner | as E6 | 7 |
| E8 | EXP-K0010 production settings | `-lm none -lzm off` (if EXP-K0002 confirms it) removes the cold-start penalty without warm cost; record load time, RSS, and the first-request TTFT after load | default vs `-lm none -lzm off`, each cold (page cache evicted) then warm | first-request TTFT, steady t/s, load s, peak RSS | 3 |

**Total: KAG-02b ≈ 24 + KAG-02c ≈ 22 ≈ 46 GPU-min [E].** Two separate approvals. Each kernel's hard ceiling is ≈ 30 GPU-min (27-min budget plus start/save). Steps drop from the end of the list when the budget runs short.

## Deferred
- **`-sm layer` tuning:** depends on EXP-K0002. If layer is fast when warm, a layer vs tensor prefill/decode ABBA at equal settings (+ `-ts`) is one more experiment.
- **`-sm row`:** unsupported at `42db93ea2`.
- **Q2_K** (25.9 GiB) or **IQ quants:** only to free VRAM for context; no speed reason yet.
- **Q8_0:** doesn't fit the GPUs (45.6 GiB).
- **MoE CPU offload on Kaggle** (`-ncmoe`): EXP-K0001 already showed one GPU at 23.5 t/s; that path is the Colab track.
- **ik_llama.cpp / ExLlamaV3:** separate builds and batches.

## Exit
After each batch:
- commit every record;
- report only gains beyond 2× sd, not clock-confounded, with PPL within noise;
- propose the next step.

A result that contradicts EXP-K0001 stops the batch and is reported (escalation rule).
