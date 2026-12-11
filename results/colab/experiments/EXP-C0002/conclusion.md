# EXP-C0002: Tier B, Qwen3.5-9B Q4_K_M on one Colab T4

**Verdict: ACCEPTED as the Colab Tier B baseline record (proposed, pending orchestrator review).** The 9B runs fully on the GPU and allocates its full native context of 262144 tokens. Flash attention: FA on is faster only for prefill at depth 4096 (+14.0 %, beyond 2× sd, clocks within 3.3 %). At depth 0 and for decode, FA on and off show **no difference** under the D-16 rules.

All numbers come from the raw files in this folder. Derived numbers come from `analysis.py` → `analysis.json`. [E] marks an estimate. **Model note:** the file is from `lmstudio-community`, not an official repo. `ggml-org/Qwen3.5-9B-GGUF` and `Qwen/Qwen3.5-9B-GGUF` don't exist publicly (HTTP 401 on 2026-12-10). It is a plain Q4_K_M with no imatrix, like the ggml-org 4B in EXP-C0001 (`metadata.json` → `model.substitution`).

## Setup
llama.cpp `42db93ea2` (build 13178, CUDA sm75), `-ngl 99`, n_batch 2048 / n_ubatch 512, KV f16, 1 thread. Model `lmstudio-community/Qwen3.5-9B-GGUF` @ `1379f25c6b505a3fc737bd7818cb09389cf807c1`, file `Qwen3.5-9B-Q4_K_M.gguf`, sha256 `cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13` (= HF LFS etag). Suite `single-gpu-small` (`-r 3`) via `run_llama_bench.py --abba 2`: round 1 fa_on → fa_off, round 2 fa_off → fa_on. Each config was clock-logged (`bench/round*/<cfg>.gpu.csv`). Exact commands are in `metadata.json`; the driver script is `results/colab/col01c/run_exp.sh`. `baseline_ref` EXP-C0001 is the same platform, build and harness, but a different model, so it is not an equal-workload comparison.

## Results (t/s; aggregate = mean of the 2 rounds ± max(within-run sd, between-run sd), `bench/summary.json`)
| test | fa_on | spread | fa_off | spread | Δ on/off | beyond 2× sd | median busy SM MHz on / off | verdict |
|---|---|---|---|---|---|---|---|---|
| pp512 | 977.04 ± 29.27 | 4.2 % | 938.82 ± 30.07 | 4.5 % | +4.1 % | no | 1080 / 1046 (+3.2 %) | no difference |
| tg128 | 26.30 ± 1.65 | 8.9 % | 25.20 ± 1.61 | 9.0 % | +4.4 % | no | 570 / 555 (+2.7 %) | no difference (also <10 % decode rule) |
| pp512@d4096 | **919.31 ± 5.16** | 0.8 % | 806.58 ± 5.65 | 1.0 % | **+14.0 %** | **yes** | 1058 / 1024 (+3.3 %) | **FA faster**, not clock-confounded |
| tg128@d4096 | 24.70 ± 0.60 | 2.5 % | 24.42 ± 0.97 | 5.6 % | +1.1 % | no | 548 / 555 (−1.4 %) | no difference |

Per round (llama-bench mean ± within-run sd, @ median busy SM MHz of that test's window):

| test | fa_on r1 | fa_on r2 | fa_off r1 | fa_off r2 |
|---|---|---|---|---|
| pp512 | 997.73 ± 3.34 @1110 | 956.34 ± 5.27 @1050 | 917.56 ± 3.68 @1012 | 960.08 ± 2.00 @1080 |
| tg128 | 27.46 ± 0.67 @600 | 25.13 ± 0.08 @540 | 24.07 ± 0.44 @525 | 26.34 ± 0.36 @585 |
| pp512@d4096 | 922.96 ± 1.95 @1065 | 915.66 ± 3.75 @1050 | 802.58 ± 1.81 @1020 | 810.57 ± 3.57 @1028 |
| tg128@d4096 | 24.39 ± 0.60 @540 | 25.00 ± 0.05 @555 | 25.11 ± 0.39 @570 | 23.74 ± 0.19 @540 |

How the clocks are reported: "median busy SM MHz" is the median of util > 50 % samples inside each test's window, with windows cut at llama-bench `test_time` (`analysis.json` → `clock_windows`). The runner's own `monitor.median_sm_mhz_busy` mixes prefill and decode samples of all four tests: fa_on 585 / 555 MHz, fa_off 570 / 570 MHz (r1 / r2). The pp512 d0 windows hold only 2–4 samples each, so their clock is rough.

- **Peak VRAM** (nvidia-smi, bench including d4096 KV): fa_on **5925 MiB**, fa_off 6019 MiB, i.e. +5658 / +5752 MiB over 267 MiB idle. Peak host RSS 5732 MiB (includes mmapped model pages). Status `ok` for all 4 config runs.
- **Perplexity** (wikitext-2 test, c=512, 32 chunks, FA on): **6.8622 ± 0.18987**. FA off was not re-run, because EXP-C0001 showed FA does not change PPL.
- **Smoke:** correct answer ("Paris … River Seine"), exit 0.
- **Power cap:** 289 of 292 busy samples carry clock-event reason `0x4` (SW power cap); the other 3 are `0x0`. Median power in every test window is 65–67.4 W, against the 70 W cap. Max temperature 81 °C. Decode runs at a median of 525–600 MHz, prefill at about 1010–1110 MHz.

## Max context and memory
| probe | ctx | result | KV / RS / compute (MiB) | free after load | evidence |
|---|---|---|---|---|---|
| `-fit on` (default 1024 MiB margin) | 262144 (native) | fits, "no changes needed" | 8192 / 50.25 / 360 | 1107 MiB | `ctx-fit.excerpt.txt` |
| `-c 262144 -fit off` | 262144 | fits, rc 0, 16-token generation 25.7 t/s | 8192 / 50.25 / 360 | 1107 MiB | `ctx-native.excerpt.txt` |

**Max context: the full native 262144 tokens fit with FA on and KV f16.** The device breakdown is self 13412 MiB = 4810 model + 8242 context + 360 compute. The nvidia-smi peak during the probes was 13805 MiB (`gpu_all.ctx-window.csv`). KV costs 32 KiB per token: only 8 of the 32 blocks are full attention (4 KV heads × 256); the gated-delta-net blocks keep a fixed 50 MiB recurrent state. This is an allocation result. No long prompt was processed, so prefill and decode speed at 256k depth remain unmeasured.

## Findings
1. **FA helps prefill at depth (+14 %), and nothing else is measurable.** At depth 4096 FA on was faster in both rounds (922.96 / 915.66 vs 802.58 / 810.57), with clocks within 3.3 %. Everything else is within 2× the aggregate sd. The gain is smaller than the 4B's (+20.4 % in EXP-C0001) and the 14B's (+44.6 %, EXP-C0003). That fits a hybrid model where only one block in four does attention.
2. **Run order still moves decode by about 9 %; ABBA cancels it.** tg128 d0 between-run spread is 8.9 % (fa_on) and 9.0 % (fa_off). In each round the config that ran second was hotter and slower: r1 fa_off at 79–81 °C ran at 525 MHz, r2 fa_on at 77–78 °C at 540 MHz. The 2-round means differ by only 4.4 %, which is within the 2× rule.
3. **Clock explains the between-run spread** (derived, approximate; `analysis.json` → `clock_normalized`). Divide each round's t/s by its window's median SM clock, and the between-run spread falls from 8.9–9.0 % to 1.7–1.8 % for tg128. Across all 8 config/test pairs here it is ≤1.9 %. Decode t/s is nearly proportional to SM clock at these capped clocks (e.g. fa_on tg128: 27.46 @600 MHz vs 25.13 @540 MHz, a ratio of 0.915 for a clock ratio of 0.90). This supports EXP-C0001 finding 4: at the 70 W cap, decode is clock-bound rather than DRAM-bound.
4. **Bandwidth context [E].** tg128 × model_size (5.62 GB) ≈ 148 GB/s (fa_on) and 142 GB/s (fa_off), assuming every weight byte is read once per token. That is about 45 % of the T4's 320 GB/s spec [E, spec sheet], at decode clocks of about 0.55 GHz.
5. **Cross-model context (not an equal-workload comparison).** tg128 d0 aggregate: 9B ≈ 25–26 t/s here; 4B 47.9 t/s ABBA mean in EXP-C0001. Both are ≈145 GB/s effective by the [E] formula, so decode scales with file size as expected.

## Side effects and caveats
- n = 2 rounds per config. The aggregate sd is the between-round sd for most tests, which is honest but coarse.
- The pp512 d0 clock windows are short (2–4 busy samples).
- The full ctx-probe logs (256–257 KB each) and `gpu_all.csv` were not committed; their runtime md5s are in `logs.txt`, the excerpts are committed.
- The hardware probe was not re-run: same VM and boot as `results/hw/probe-2026-12-10.json`.
- GPU time: 21:27:43–21:31:46Z = **4.05 min**.

## Proposed next step
FA on stays the default for this model. The context limit is not the bottleneck for the 9B on a T4 (full native context fits). Next would be COL-02: measure pp/tg at depth 16k–64k (long-context cost on the hybrid architecture) and KV q8_0 vs f16. Methodology suggestion for the orchestrator (shared file): report clock-normalized t/s per GHz next to raw t/s, because it removes most of the Colab run-to-run noise.
