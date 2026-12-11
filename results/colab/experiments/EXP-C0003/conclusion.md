# EXP-C0003: Tier C, Qwen3-14B Q4_K_M on one Colab T4

**Verdict: ACCEPTED as the Colab Tier C baseline record (proposed, pending orchestrator review).** The 14B runs fully on the GPU. Its native 40960-token context does **not** fit: the hard limit is 38912 tokens with FA on and KV f16, and `-fit`'s default 1 GiB margin gives 33024. Flash attention: FA on is faster for prefill at both depths (+6.9 % at d0, +44.6 % at d4096), beyond 2× sd and with matched clocks. **Decode is INCONCLUSIVE:** in both decode tests FA on ran at 5.5–8.6 % lower SM clocks, which under D-16 makes the comparison clock-confounded.

All numbers come from the raw files in this folder. Derived numbers come from `analysis.py` → `analysis.json`. [E] marks an estimate.

## Setup
llama.cpp `42db93ea2` (build 13178, CUDA sm75), `-ngl 99`, n_batch 2048 / n_ubatch 512, KV f16, 1 thread. Model `ggml-org/Qwen3-14B-GGUF` @ `af3732ec4e23a1dfff21a0479cd3545ace763e38`, file `Qwen3-14B-Q4_K_M.gguf`, sha256 `5ff1fe7a07aebc8d090682d01b17cf268a1b4680c6477050ce75a600aecb9efb` (= HF LFS etag), plain Q4_K_M without imatrix. Dense architecture: 40 blocks, all full attention, 8 KV heads × 128 → KV f16 = 160 KiB/token. Suite `single-gpu-small` (`-r 3`) via `run_llama_bench.py --abba 2`: round 1 fa_on → fa_off, round 2 fa_off → fa_on. Each config was clock-logged. Commands are in `metadata.json`; the driver is `results/colab/col01c/run_exp.sh`. `baseline_ref` EXP-C0001 is the same platform, build and harness, but a different model, so it is not an equal-workload comparison.

## Results (t/s; aggregate = mean of the 2 rounds ± max(within-run sd, between-run sd), `bench/summary.json`)
| test | fa_on | spread | fa_off | spread | Δ on/off | beyond 2× sd | median busy SM MHz on / off | verdict |
|---|---|---|---|---|---|---|---|---|
| pp512 | **624.95 ± 5.11** | 1.2 % | 584.73 ± 2.47 | 0.6 % | **+6.9 %** | **yes** | 1088 / 1088 (0.0 %) | **FA faster** |
| tg128 | 14.32 ± 0.56 | 4.5 % | 14.75 ± 0.62 | 0.3 % | −2.9 % | no | 480 / 525 (**−8.6 %**) | INCONCLUSIVE, clock-confounded |
| pp512@d4096 | **495.88 ± 1.76** | 0.2 % | 342.88 ± 1.15 | 0.5 % | **+44.6 %** | **yes** | 1043 / 1009 (+3.3 %) | **FA faster** |
| tg128@d4096 | 14.66 ± 0.34 | 3.3 % | 13.42 ± 0.21 | 1.0 % | +9.2 % | yes | 518 / 548 (**−5.5 %**) | INCONCLUSIVE, clock-confounded and <10 % decode rule |

Per round (llama-bench mean ± within-run sd, @ median busy SM MHz of that test's window):

| test | fa_on r1 | fa_on r2 | fa_off r1 | fa_off r2 |
|---|---|---|---|---|
| pp512 | 621.34 ± 2.55 @1080 | 628.56 ± 1.98 @1095 | 586.48 ± 2.47 @1095 | 582.98 ± 1.52 @1080 |
| tg128 | 14.00 ± 0.56 @465 | 14.65 ± 0.51 @495 | 14.78 ± 0.62 @525 | 14.73 ± 0.51 @525 |
| pp512@d4096 | 496.34 ± 1.76 @1035 | 495.42 ± 1.65 @1050 | 342.07 ± 0.67 @998 | 343.70 ± 0.89 @1020 |
| tg128@d4096 | 14.90 ± 0.34 @525 | 14.42 ± 0.24 @510 | 13.35 ± 0.21 @540 | 13.49 ± 0.19 @555 |

How the clocks are reported: per-test windows are cut at llama-bench `test_time`, keeping util > 50 % samples (`analysis.json` → `clock_windows`). The runner's whole-config `monitor.median_sm_mhz_busy` is fa_on 525 / 510 and fa_off 555 / 555 MHz (r1 / r2). That −7 % gap comes from the decode windows only; the prefill windows agree within 0–3.3 %.

- **Peak VRAM** (nvidia-smi, bench including d4096 KV): fa_on **9621 MiB**, fa_off 9889 MiB, i.e. +9354 / +9622 MiB over 267 MiB idle. Peak host RSS 8911 MiB (includes mmapped model pages). Status `ok` for all 4 config runs.
- **Perplexity** (wikitext-2 test, c=512, 32 chunks, FA on): **7.7121 ± 0.25001**. The loader warns that token 128247 `</s>` is "control-looking" and overrides its type (a GGUF metadata quirk; the smoke output is clean).
- **Smoke:** correct answer ("Paris … Seine River"), exit 0.
- **Power cap:** 508 of 518 busy samples carry `0x4` (SW power cap); the other 10 are `0x0`. Window median power is 65.6–67.2 W. Max temperature 81 °C.

## Max context and memory
| probe | ctx | result | KV / compute (MiB) | free after load | evidence |
|---|---|---|---|---|---|
| `-c 40960 -fit off` (native) | 40960 | **OOM**: KV buffer of 6400 MiB, cudaMalloc failed, rc 1 | — | — | `ctx-native.excerpt.txt` |
| `-fit on` (default 1024 MiB margin) | 33024 (fit-reduced) | fits, rc 0, 16-token generation 16.1 t/s | 5160 / 174 | 1025 MiB | `ctx-fit.excerpt.txt` |
| `-c 38912 -fit off` | 38912 | fits, rc 0, generation 16.6 t/s; nvidia-smi peak 14813 MiB | 6080 / 180 | **99 MiB** | `ctx-c38912.excerpt.txt`, `gpu_ctx_bracket.excerpt.csv` |
| `-c 39936 -fit off` | 39936 | **fails**: KV 6240 MiB allocated, then a 181 MiB compute buffer OOM, rc 1 | — | — | `ctx-c39936.excerpt.txt` |

**Max context (FA on, KV f16): hard limit in [38912, 39935] tokens; 38912 is the largest tested value that loads. The safe value is 33024, which leaves the 1 GiB margin.** At 38912 only 99 MiB stay free, so any other CUDA allocation (a second process, a larger ubatch) would fail. These are allocation results: no long prompt was processed. KV q8_0 (8.5 bits per value) would cut KV to ≈85 KiB/token, so 40960 tokens ≈ 3400 MiB plus the 8161 MiB model should fit the native context with margin [E, untested].

## Findings
1. **FA is a clear prefill win on a dense model.** pp512@d4096 is +44.6 % (496 vs 343 t/s, within-round sd ≤1.76) and pp512 d0 is +6.9 %, both with prefill clocks matched within 3.3 %. This is the largest FA effect so far on Colab (4B +20.4 %, 9B +14.0 % at d4096), as expected when every block is full attention.
2. **The FA decode comparison is clock-confounded.** At the same ~67 W, FA on decoded at lower SM clocks than FA off in both rounds: tg128 465 / 495 vs 525 / 525 MHz; tg128@d4096 525 / 510 vs 540 / 555 MHz. Temperatures were similar (74–81 vs 74–80 °C). Clock-normalized (derived, approximate; `analysis.json` → `clock_normalized`), FA on does +6.2 % more tokens per GHz at d0 and +15.5 % at d4096. Raw t/s ends at −2.9 % / +9.2 % because FA's clock is lower. Hypothesis, not a claim: under the 70 W cap FA's decode kernels draw more power per clock, so the cap returns part of their gain. Under D-16 both decode verdicts stay INCONCLUSIVE.
3. **Between-run spread is small for this model (≤4.5 %), and clock-normalized it is ≤1.8 %.** The 14B's longer test windows average out more of the clock drift than the 9B's (8.9–9.0 % tg128 spread).
4. **Bandwidth context [E].** tg128 × model_size (9.00 GB) ≈ 129 GB/s (fa_on) and 133 GB/s (fa_off): about 40–41 % of the 320 GB/s spec [E] at about 0.5 GHz decode clocks. Below the 4B and 9B (≈145 GB/s), consistent with lower decode clocks (465–555 vs 525–600 MHz).
5. **Cross-model context (not an equal-workload comparison):** tg128 d0 is ~14.3–14.8 t/s for the 14B, against ~25–26 for the 9B and 47.9 for the 4B. Interactive use of the 14B on one T4 is about 15 t/s at short context.

## Side effects and caveats
- n = 2 rounds per config.
- Stray sampler: the bracket cell's `kill $SMI` hit a subshell, so its memory/util nvidia-smi sampler ran until its own 200 s timeout (~21:42:20Z). It added no GPU load and started after all bench measurements; only its first 20 rows (the bracket window) are committed. Details are in `logs.txt`.
- The full ctx-probe logs (70–891 KB) and `gpu_all.csv` were not committed; their runtime md5s are in `logs.txt`, the excerpts are committed.
- The hardware probe was not re-run (same VM and boot).
- GPU time: 21:31:46–21:38:22Z plus the bracket 21:39:00–21:39:09Z = **6.75 min**.

## Proposed next step
Treat 33024 as the practical context on a T4 for this model (or 38912 with no headroom). FA on stays the default (prefill win; decode unresolved). Decode FA needs a clock-controlled comparison, or acceptance of clock-normalized t/s as a metric (an orchestrator decision; shared methodology). COL-02 could test KV q8_0 to reach the native 40960 context, and its effect on PPL.
