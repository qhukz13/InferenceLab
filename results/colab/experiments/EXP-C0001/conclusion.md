# EXP-C0001: Tier A baseline, Qwen3.5-4B Q4_K_M on one Colab T4

**Review (orchestrator chat-mxhxe233, 2026-12-10): ACCEPTED as the Colab Tier A baseline record. The FA-at-depth-0 sub-verdict stays as the worker wrote it.**

**Verdict: INCONCLUSIVE for FA on vs off at depth 0, because the sign flips with run order. FA on is faster at depth 4096 in both orders, with no change in perplexity. The baseline numbers are valid measurements, but they depend on the GPU's power-cap and thermal state. Proposed as the Colab Tier A baseline, pending orchestrator review.**

All numbers come from the raw files in this folder. Derived numbers come from `analysis.py` → `analysis.json`. [E] marks an estimate.

## Setup
llama.cpp `42db93ea2` (build 13178, CUDA sm75, Release, FA on, CUDA graphs on), `-ngl 99`, n_batch 2048 / n_ubatch 512, KV f16, 1 thread. Model `ggml-org/Qwen3.5-4B-GGUF` @ `8d43d974e`, sha256 `217002fa…`. Suite `single-gpu-small` with `-r 3`. Run 1 used the suite order (fa_on → fa_off). Run 2 reversed it (fa_off → fa_on) and also logged nvidia-smi clocks every 0.5 s.

## Results (t/s, mean ± within-run sd over 3 reps)
| test | fa_on run 1 | fa_off run 1 | fa_off run 2 | fa_on run 2 | ABBA mean on / off | Δ (ABBA) |
|---|---|---|---|---|---|---|
| pp512 | 1717.17 ± 4.62 | 1609.42 ± 5.36 | 1634.47 ± 4.71 | 1588.01 ± 6.15 | 1652.59 / 1621.94 | +1.9 % |
| tg128 | 52.69 ± 0.85 | 46.74 ± 1.02 | 48.65 ± 1.06 | 43.08 ± 0.33 | 47.88 / 47.70 | +0.4 % |
| pp512@d4096 | 1579.68 ± 16.76 | 1275.15 ± 9.52 | 1284.96 ± 3.58 | 1502.41 ± 8.39 | 1541.05 / 1280.05 | +20.4 % |
| tg128@d4096 | 48.79 ± 0.77 | 41.26 ± 0.46 | 42.23 ± 0.52 | 44.88 ± 0.61 | 46.84 / 41.75 | +12.2 % |

Sources: `bench/*.json` (run 1) and `bench_rev/*/*.json` (run 2).
- Peak VRAM (nvidia-smi, includes d4096 KV): fa_on 3979 MiB, fa_off 4077 MiB, which is +3712 / +3810 MiB over 267 MiB idle. Peak host RSS 3257 MiB (includes mmapped model pages). Status `ok` for all 4 config runs.
- Perplexity (wikitext-2 test, c=512, 32 chunks): **8.2554 ± 0.2412 (FA on)** and 8.2593 ± 0.2413 (FA off). They are the same within noise, so FA costs no quality.
- Smoke test: correct answer ("Paris … Seine"), `llama-cli` exit 0.

## Findings
1. **Run order dominates at depth 0.** In both runs, whichever config ran second was slower. tg128 fa_on was 52.69 t/s in run 1 and 43.08 t/s in run 2: a 20 % spread between runs, against a within-run sd of ≤2 %. So llama-bench's sd understates the real uncertainty here, and the methodology's "2× the larger sd" rule gives false positives. At d0 the FA delta has opposite signs in the two orders. The ABBA means differ by +1.9 % (pp) and +0.4 % (tg), which is within the run-to-run spread. **INCONCLUSIVE.**
2. **FA helps at depth 4096.** FA on was faster in both orders: pp +23.9 % (run 1) and +16.9 % (run 2, where FA ran second, i.e. disadvantaged); tg +18.3 % and +6.3 %. During the run-2 tg@d4096 windows the clocks were comparable (median SM 645 vs 630 MHz). The effect is robust in direction; its size is uncertain (+6 to +18 % tg).
3. **The T4 runs at its 70 W power cap.** 124 of 126 busy samples show clock-event reason `0x4` (SW power cap). No thermal-slowdown bits were seen. The maximum temperature was 82 °C. During decode, SM clocks fall to a median of 585–705 MHz, against a 1590 MHz idle boost. During prefill they reach about 1000–1065 MHz (`gpu_clocks_part2.csv`, windows in `analysis.json`). The hotter the die, the lower the clock under the same cap: fa_off tg128 d0 ran at 75–77 °C / 705 MHz, fa_on tg128 d0 at 81–82 °C / 585 MHz.
4. **Decode tracks the SM clock.** In run 2, tg128 at d0 was 48.65 t/s at 705 MHz and 43.08 t/s at 585 MHz: a t/s ratio of 0.885 for a clock ratio of 0.83. Hypothesis (one pair of points, and the configs differ): at these capped clocks, decode isn't purely DRAM-bound. To test in COL-02.
5. **Bandwidth context [E].** 52.69 t/s × 3.02 GB (llama-bench model_size) ≈ 159 GB/s, if every weight byte is read once per token. The worst run (43.08 t/s) gives ≈ 130 GB/s. The ~80 t/s ceiling from Session A is an estimate ([E]) that was not reached: measured tg128 was 54–66 % of it.

## Side effects and caveats
- The clock CSV covers run 2 and the perplexity runs only; run 1 has only the runner's peak power/temperature (`monitor`).
- The GPU was already warm when run 1 started: 68 °C right after the smoke test.
- n=2 runs per config is enough to show the order effect, but too few to give a between-run sd.
- The hardware probe was not re-run: same VM and boot as `results/hw/probe-2026-12-10.json`.

## Proposed next step (COL-02 methodology, needs orchestrator OK because `benchmarks/*` is shared)
Log clocks, power and temperature next to every bench run. Use interleaved ABBA ordering with ≥2 runs per config, or a fixed warm-soak to steady state before measuring. Report between-run spread in addition to llama-bench sd. Check whether `nvidia-smi -pl` / `-lgc` are allowed on Colab (probably not). Until then, treat Colab differences below ~10 % on tg at d0 as noise.
