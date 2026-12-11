# EXP-K0005 (KAG-02b E2): q8_0 KV cache on 2× T4, `-sm tensor`

**Verdict: ACCEPTED, with a clock caveat** (pending orchestrator review). q8_0 KV gives:
- no significant speed change: raw −2.1 to −2.6 %, all within 2 sd;
- no significant perplexity change: +0.23 %, paired 95 % CI includes 0;
- only ~52 MiB less peak VRAM per GPU at depth 8192.

The ABBA processes' busy clocks spread 7.7 % (> 5 %). The raw −2 % follows that drift; per GHz the differences are ≤ 0.5 %.

- Raw data: `results/kaggle/run/20261211-223037Z/` (KAG-02b run 2; steps `a1_f16`, `k1_q8`, `k2_q8`, `a2_f16`, `ppl_q8`).
- Record files:
  - `benchmark.json` (per test: t/s, samples, outer and inner I/O);
  - `analysis.json` (D-16 ABBA, per-GHz view, paired PPL; made by `kaggle/analyze_kag02b.py`);
  - `quality.json`, `logs.txt`, `metadata.json`.
- GPU time for run 2 (shared with EXP-K0006): script 21.5 min (22:08:34Z → 22:30:03Z). Push at 22:08:46Z, COMPLETE polled at 22:30:30Z: **≤ 21.7 GPU-min**. KAG-02b total with run 1: **≤ 28.2 GPU-min**.

## Design
- **One process per step,** all with `-sm tensor -ngl 99 -fa 1 -lm none -lzm off -t 2 -p 512 -n 128 -d 0,8192 -r 3` and NCCL_DEBUG to a file. The PLE table is in RAM.
- **Order A1 K1 K2 A2,** with the EXP-K0006 P2P processes nested as A1 P1 K1 K2 P2 A2. A = `-ctk f16 -ctv f16`, B = `-ctk q8_0 -ctv q8_0`.
- **I/O gate on A1** (inner windows): passed. tg128 0 reads/s, tg128@d8192 1 read/s. All 16 inner windows of the four processes were 0–1 reads/s (`analysis.json` `processes.*.tests[*].inner_reads_per_s`).
- **PPL:** `llama-perplexity -c 512 --chunks 32 -ngl 99 -fa on -sm tensor -ctk q8_0 -ctv q8_0 -lm none -lzm off -t 2`, wikitext-2 (ggml-org/ci @ 927b3642).
  - Reference: EXP-K0001 tensor f16, 6.0822 ± 0.17388. Same binary, model, dataset, `-c 512` and 32 chunks.
  - Cross-session f16 PPL is reproducible: EXP-K0002's 8-chunk tensor PPL (7.1645, cold and warm) equals EXP-K0001's running value at chunk 8 (`[8]7.1645`).

## Results (t/s; arm mean of two processes; sd = max(within, between), D-16)
| test | A f16 (A1, A2) | B q8_0 (K1, K2) | Δ | 2 sd | per GHz Δ [E] |
|---|---|---|---|---|---|
| pp512 | 1330.00 (1368.98, 1291.03) | 1300.74 (1312.78, 1288.70) | −29.26 (−2.20 %) | 110.22 | +0.41 % (2 sd 2.1 %) |
| tg128 | 52.66 (53.69, 51.62) | 51.56 (51.89, 51.23) | −1.10 (−2.09 %) | 2.92 | +0.52 % (2 sd 4.6 %) |
| pp512@d8192 | 1151.39 (1184.77, 1118.02) | 1124.00 (1134.67, 1113.33) | −27.39 (−2.38 %) | 150.88 | +0.22 % |
| tg128@d8192 | 49.83 (50.80, 48.85) | 48.53 (48.83, 48.23) | −1.30 (−2.61 %) | 2.76 | −0.05 % |

- **None is significant.** In every test the order is A1 > K1 > A2 ≳ K2, which follows the clock. K2 is 0.2–1.3 % below A2, at a 0.3 % lower clock.
- **Median busy SM clock** (mean of the two GPUs): A1 1410, K1 1342.5, K2 1308.8, A2 1312.5 MHz. The spread is 7.7 %, over the 5 % plan limit (`analysis.json` `E2_kv_q8.clock`). The clock fell steadily over the run (P1 1380, P2 1342.5), with power-cap throttling (0x4) while busy.
- **Per-GHz view** (each process's t/s divided by its mean busy clock, same ABBA test): every difference is ≤ 0.5 %. This is supplementary [E]; it assumes throughput scales linearly with SM clock.
- **pp512@d8192 rep pattern:** in every process the third rep is 10–11 % faster than the first two, e.g. A1 1146 / 1137 / 1272 and K1 1102 / 1086 / 1216. EXP-K0003 showed it too. It is the same in both arms, so it doesn't bias Δ, but it dominates the within-run sd (60–75 t/s). The cause is not identified.
- **Peak VRAM per GPU:** f16 11 273 MiB, q8_0 11 221 MiB, so **−52 MiB** at n_ctx ≈ 8.7 k. This model's KV is small (≈ 15 KiB/token f16 [E], EXP-K0002). The saving matters only at long contexts: ≈ 1.9 GiB f16 vs ≈ 1.0 GiB q8_0 at 128 k tokens [E, not measured].

## Perplexity (wikitext-2, `-c 512`, 32 chunks)
| KV | PPL | source |
|---|---|---|
| f16 | 6.0822 ± 0.17388 | EXP-K0001 `ppl-tensor.log` |
| q8_0 | **6.0960 ± 0.17464** | this run, `diag/07_ppl_q8.log` (2.76 s per pass) |

- **Ratio** q8_0 / f16 = 1.00227 (+0.23 %).
- **Paired per chunk:** each chunk's mean NLL is recovered from the running PPL as k·ln P_k − (k−1)·ln P_(k−1). Mean ΔNLL is +0.00227 ± 0.00291 (se, n = 32), 95 % CI [−0.0034, +0.0080]. The largest single-chunk |ΔNLL| is 0.034.
- So the q8_0 change is **within noise.** It is far below the PPL stderr (0.17) and the paired CI includes 0.

## Caveats
- **The 7.7 % clock spread breaks the plan's 5 % rule.** ABBA cancels linear drift, but this drift wasn't linear: A1 was clearly the highest. The per-GHz view supports "no speed effect", but it is a model, not a measurement.
- **The f16 PPL reference comes from another session.** Same binary and model, and cross-session f16 PPL has reproduced exactly, but no f16 PPL ran in this session.
- **Single session,** 2 processes per arm, 3 reps each.

## What this means
- **q8_0 KV is safe** for quality and speed on this model with `-sm tensor`.
- **It's only worth using for long contexts,** because the KV is small here. At 8 k it saves 52 MiB per GPU.
- **Defaults:** keep f16 as the default; use q8_0 for contexts above ~64 k [E] where VRAM gets tight.
