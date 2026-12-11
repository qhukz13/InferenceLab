# KAG-02 plan (draft, revised 2026-12-11 after EXP-K0002): optimization batch on 2× T4, tensor split

_Status: plan only, nothing here has run. It needs the orchestrator's review and the user's approval of the GPU budget. "[E]" marks an estimate. Times come from EXP-K0001/K0002 process durations._

## What EXP-K0002 changed (vs the first draft, `e6882b2`)
1. **Every llama process uses `-lm none -lzm off`.**
   - With the default lazy PLE, throughput depends on the session's page-cache history (EXP-K0002): ~125–180 t/s prefill and 36–41 t/s decode whenever the PLE rows have to come from disk.
   - `-lm none -lzm off` was I/O-free. The cost is ~110 s per process load (33 GB read) and 12.2 GiB RSS.
   - So configs are **packed into as few processes as possible.**
     - llama-bench runs its comma lists in the given order, without deduplicating them, and keeps the loaded model while only context parameters change (`tools/llama-bench/llama-bench.cpp:2336`).
     - So `-ub 512,2048,2048,512` is an ABBA inside one process, with one load.
     - Model parameters (`-ts`) and env vars (NCCL, CUDA graphs) still need one process each.
2. **I/O validity gate.**
   - Every step keeps the EXP-K0002 host sampler. A test whose window shows more than 100 disk reads/s is marked invalid, not reported.
   - `kaggle/make_diag_record.py` already computes `test_io` per test.
3. **`-t 2` is fixed.** 4 threads made no difference (±2 %, EXP-K0002).
4. **New E4: NCCL P2P.** In EXP-K0002, P2P was available (9.89 GB/s), but NCCL used `SHM/direct` for the tensor-split AllReduce.
5. **KV size is measured, ≈ 15 KiB/token in f16** (loader log). KV quantization only matters for contexts far beyond ~100 k tokens, so E2 is reduced to a quality check plus a VRAM number.
6. **MTP on vs off needs separate server processes.** Per-request `speculative.*` fields are compiled out at `42db93ea2` (`tools/server/server-schema.cpp:201-230`, `#if 0`). Every ABBA leg is therefore a server start (~2 min load).
7. **Dropped from the draft:**
   - E5 depth sweep and three-way `-ts`: too many reloads under rule 1.
   - E8 "production settings": answered by EXP-K0002.

## Basis
- **Baseline (D-19):** `-sm tensor -fa 1 -ngl 99`, f16 KV, `-ub 512 -b 2048 -t 2`.
  - I/O-free numbers: pp512 1253 ± 41 / tg128 51.7 ± 1.0 (EXP-K0001); 1193–1196 / 50.3 (EXP-K0002 steps 12–13).
  - VRAM 11.2 GiB per GPU, so ≥ 3.6 GiB per GPU is free.
- **Decode is power-capped** (70 W, throttle `0x4`) and only ~1.5 % ahead of layer split. Prefill is where tensor split wins (+38–41 %).
- **P2P is per session:** off in EXP-K0001, on in EXP-K0002. The comm bench stays in every session (~10 s).
- **MTP heads ship as separate files** (`results/kaggle/prep/hf-tree-qwen4-35b-a3b-2026-12-11.log`): `mtp-Qwen4-35B-A3B-Q8_0.gguf` (2 006 806 176 B), `Q4_0`, `BF16`.
  - `42db93ea2` has the qwen4exp MTP graph (`src/models/qwen4exp.cpp:323-340`), `--spec-type draft-mtp` and `-md`.
  - `-devd` pins the draft to one device without the tensor wrapper (`common/speculative.cpp:3204-3210`).
  - `llama-bench` has no speculative mode, so MTP is measured with `llama-server` `/completion` timings: `predicted_per_second`, `draft_n`, `draft_n_accepted`.

## Method
- Run through the `kaggle/run_main.py` diag stage: ordered steps, per-step env, rusage, host sampler, SM-clock CSV, I/O gate.
- **ABBA:** inside a process via repeated list values; across processes as A B B A where env or model parameters differ.
- Accept a gain only if:
  - it is beyond 2× sd;
  - it is not clock-confounded (busy SM clock within 5 %, D-16);
  - it passed the I/O gate;
  - PPL is within stderr where quality can move.
- Each experiment gets its own `EXP-K00NN` record, baseline_ref EXP-K0001.
- Session overhead ≈ 6 min [E]: start 2, probe + comm 0.5, binaries 0.2, download 2.6 (151–156 s measured), save 0.5.

### KAG-02b: llama-bench knobs (one run kernel, `max_run_min` 27) ≈ 28 GPU-min [E]
| # | exp | hypothesis | design | metric, acceptance | min [E] |
|---|---|---|---|---|---|
| E1 | EXP-K0003 ubatch | `-ub 2048` raises long-prompt prefill: 256 experts, 8 active, so ~16 tokens per expert per 512-token ubatch makes small MoE GEMMs | **1 process:** `-ub 512,2048,2048,512 -b 2048 -p 2048 -n 0 -d 0,8192 -r 3` | pp2048 Δ > 2× sd; compute-buffer VRAM Δ | 2 load + 4 = 6 |
| E2 | EXP-K0004 KV q8_0 | q8_0 halves KV with PPL within stderr; speed Δ at d8192 within 2× sd | **2 processes:** (a) `-ctk f16 -ctv f16`, (b) `-ctk q8_0 -ctv q8_0`, pp512 + tg128 at d8192, `-r 3`. Mixed K/V types are avoided because FA only has matched pairs. Then `llama-perplexity -c 512 --chunks 32` with q8_0 | PPL vs 6.0822 ± 0.1739 (EXP-K0001 tensor); VRAM Δ; speed is A-B only, so indicative | 2×(2+1) + 2.5 = 8.5 |
| E3 | EXP-K0005 NCCL P2P (new) | forcing P2P for the AllReduce (`NCCL_P2P_LEVEL=SYS`) speeds up prefill when the session has P2P. Decode is latency-bound and host-staged ≤ 256 KiB was as fast, so expect ≤ noise there | **4 processes, A B B A:** default vs env `NCCL_P2P_LEVEL=SYS` (+ `NCCL_DEBUG=INFO` file log to prove the transport). Skipped if torch shows no peer access | pp512, tg128 at d0; transport line in the NCCL log | 4×2.5 = 10 |
| E4 | EXP-K0006 CUDA graphs | graphs cut per-token launch cost, which matters more at capped clocks | **1 process** `GGML_CUDA_DISABLE_GRAPHS=1`, compared with E3's two default processes (A … B … A) | tg128 Δ and t/s per GHz | 2.5 |

E3 and E4 share the default processes: the order is A, B(P2P), B(P2P), A, C(graphs off). Total ≈ 6 + 6 + 8.5 + 10 + 2.5 = **33 [E] → over budget.** E4 is the last step and is dropped first by `min_left_s`. The expected executed set is E1–E3 (≈ 30 GPU-min, hard ceiling ≈ 30).

**As approved and pushed (config `kaggle/configs/run-kag02b.json`, `max_run_min` 27).** All steps are `-sm tensor -ngl 99 -fa 1 -lm none -lzm off -t 2`, one process each:
1. `gate_f16` (`-ctk f16 -ctv f16 -p 512 -n 128 -d 0,8192 -r 3`) is the first measured step and the I/O gate. The run computes disk reads/s per llama-bench test window from `diag/host.csv`; a window runs from the test's `test_time` to the next test's. Every tg window must be ≤ 100 reads/s, or every later step is skipped. pp windows are recorded but not gated, because with `-lm none` the first test of a process starts ~1 s before the load's last sequential reads (EXP-K0002 step 9). This step also serves as E2's f16 process and as E3/E4's first default process (d0 tests).
2. `p2p_b1`, 3. `p2p_b2`: `NCCL_P2P_LEVEL=SYS`, skipped if torch shows no peer access.
4. `default_a2`.
5. `ubatch` (E1).
6. `kv_q8` (E2 B).
7. `ppl_q8` (32 chunks).
8. `graphs_off` (E4).

Re-estimate: depth-8192 state is cached across reps and tests (`llama-bench.cpp:2434-2462`), so a process costs ≈ 110 s load + its tests. That gives ≈ 4 min before the diag steps + ≈ 19 min of steps ≈ **23 GPU-min [E]**, so E4 probably fits.

**Run 1 (2026-12-11, ≤ 6.5 GPU-min) became EXP-K0003: the gate failed by its rule, so steps 2–8 were skipped.**
- The failing window was the last test of the process (tg128@d8192). Its end estimate ran ~2 s past llama-bench's exit and caught 2239 reads/s after decoding had ended.
- Inside the timed reps there were 0–3 reads/s.
- The gate now uses inner windows: host intervals inside `[test_time + 1 s, test_time + sum(samples)]`, at least 3 per tg test.
- If a re-run is approved, the IDs shift: E1 ubatch → EXP-K0004, E2 KV q8_0 → EXP-K0005, E3 P2P → EXP-K0006, E4 graphs → EXP-K0007.

**Run 2 (approved 2026-12-11, `max_run_min` 23 so that 6.5 + run 2 stays ≤ 30 GPU-min; results count only with ABBA, per D-16).**
- **Order:** A1 `a1_f16` (gate) → P1 `p1_p2p` → K1 `k1_q8` → K2 `k2_q8` → P2 `p2_p2p` → A2 `a2_f16` → `ppl_q8` → `ubatch`.
  - This nests two ABBAs: E2 (A1 K1 K2 A2) and E3 (A1 P1 P2 A2). Both are symmetric around the middle.
  - E1 (ubatch) is ABBA inside its own process.
- **E4 (graphs off) is dropped.** An ABBA would need two more processes (≈ 290 s), which don't fit.
- **Budget [E]:** measured ≈ 194 s before the steps (EXP-K0003); a `-lm none` process takes 145–165 s.
  - Without peer access the P steps are skipped and everything else fits (≈ 1220 s of 1380 s).
  - With peer access, `min_left_s` skips `ubatch` (the last step). PPL comes before ubatch so that E2 is complete.
  - The `min_left_s` values form a chain: a step only starts if the rest of its ABBA block can still finish.

**Run 2 result (2026-12-11, script 21.5 min, ≤ 21.7 GPU-min; KAG-02b total ≤ 28.2 GPU-min).**
- The gate passed. Peer access was True, so all six ABBA processes and the PPL ran. `ubatch` was skipped with 90 s left, as predicted for a session with P2P.
- **EXP-K0005 (KV q8_0):** no significant speed change (raw −2.1 to −2.6 %, which tracks the clock drift; ≤ 0.5 % per GHz). PPL 6.0960 vs 6.0822 (+0.23 %, paired CI includes 0). −52 MiB VRAM per GPU at 8.7 k context.
- **EXP-K0006 (P2P):** NCCL used P2P with `NCCL_P2P_LEVEL=SYS`, but pp512 moved −0.62 % and tg128 +0.72 %, not significant.
- The ABBA processes' busy clocks spread 7.4–7.7 % (> 5 %): the clock fell from 1410 to ~1310 MHz over 16 min.
- E1 ubatch (EXP-K0004) is still not run. E4 graphs off (EXP-K0007) is dropped. Both IDs stay reserved.

### KAG-02c: llama-server + MTP (one run kernel, `max_run_min` 27) ≈ 26 GPU-min [E]
Needs `kaggle/server_bench.py` (to write, 0 GPU-min). It:
- starts `llama-server` (`-lm none -lzm off -sm tensor`);
- waits for `/health`;
- sends 3 fixed prompts to `/completion` (`temperature 0`, `n_predict 256`, `cache_prompt false`) and records the `timings` and the text;
- stops the server.

Process-group kill and budget work as in the other stages. MTP head download: Q8_0, 1.87 GiB, ~10 s.

| # | exp | hypothesis | design | metric, acceptance | min [E] |
|---|---|---|---|---|---|
| E5 | EXP-K0007 MTP Q8_0 | the MTP head turns spare GPU time into decode speed: ≥ 1.3× generation t/s at acceptance ≥ 0.6, identical greedy text | **4 server starts, A B B A:** baseline vs `-md mtp-…-Q8_0.gguf --spec-type draft-mtp` (draft inherits tensor split) | `predicted_per_second`, `draft_n_accepted / draft_n`, text identity, TTFT (`prompt_ms`) | 4×3 = 12 |
| E6 | EXP-K0008 MTP draft on GPU0 | pinning the draft (`-devd CUDA0`, no AllReduce for the draft) beats the tensor-split draft | **2 server starts:** B' vs B (B from E5) | as E5 | 2×3 = 6 |
| E7 | EXP-K0009 draft length | `--spec-draft-n-max` 2 or 3 beats 1 | **2 server starts** on the E5/E6 winner (n-max 1 vs 3) | as E5 | 2×3 = 6 (dropped first) |

Total ≈ 6 + 12 + 6 + 6 = **30 [E]**, so E7 is likely cut.

**Grand total ≈ 56–63 GPU-min [E]** in two separately approved kernels, each with a hard ceiling of ≈ 30 GPU-min. This is ~10–17 GPU-min more than the first draft (46), because every process pays the ~2 min I/O-free load.

## Deferred
- **`-ts` skew:** VRAM is symmetric under tensor split, so the expected gain is ≤ noise, and each value costs a 2-min reload.
- **Depth sweep to 32 k:** about 5 min of fills per process.
- **Cheaper loads:** `-lm dio` (direct I/O, keeps GPU weights out of the page cache) with lazy PLE might give fast warm processes without the 33 GB read. It needs its own I/O-gated check; not tested.
- **`-sm row`:** unsupported at `42db93ea2`.
- **Q2_K / IQ quants:** only to free memory; no speed reason yet.
- **Q8_0:** 45.6 GiB, doesn't fit.
- **`-ncmoe` offload:** Colab track.
- **ik_llama.cpp / ExLlamaV3:** separate builds.

## Exit
After each batch:
- commit every record;
- report only gains that pass the 2× sd, clock, I/O and PPL gates;
- propose the next step.

A result that contradicts EXP-K0001/K0002 stops the batch and is reported (escalation rule).
