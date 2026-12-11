# COL-02 batch plan (draft, 2026-12-11): first optimization batch on one Colab T4

_Status: plan only. The Colab GPU quota is exhausted; nothing here has run. Ready for when the quota resets and the orchestrator/user approve. "[E]" marks an estimate._

## What the measurements say (basis for choosing the experiments)
- **Decode is clock-bound under the 70 W cap.** Decode runs at 465–705 MHz median SM clock with reason `0x4` (SW power cap) set in ≥98 % of busy samples (EXP-C0001..C0003). t/s per GHz is constant to within ≤1.9 % between runs (EXP-C0002/C0003 `analysis.json` → `clock_normalized`). So decode speedups must come from **doing fewer GPU-cycles per token**, not from more bandwidth.
- **FA is a clear prefill win at depth** (+14 % on the 9B, +44.6 % on the 14B at d4096). Long-context prefill is where kernel choices matter.
- **Context is the 14B's limit:** native 40960 OOMs; 38912 is the hard limit with KV f16 (EXP-C0003). The 9B fits 262144.
- **Noise:** use `--abba 2` with clock logging, and report clock-normalized t/s as a secondary column (EXP-C0002 finding 3; adopting it in METHODOLOGY is the orchestrator's call).

## Prerequisites and cost (needs a decision before any GPU time)
1. **Build.** A fresh runtime has no llama.cpp. A rebuild costs ~84 min of attached runtime (`results/colab/col01a-build-verify-2026-12-10T2059Z.txt`, `real 83m35s`) **before** any experiment. Options, for the orchestrator/user:
   - (a) Accept the rebuild once per session and run COL-01d and COL-02 in the same session to share it. That is ≈ 84 + 32 + 26 ≈ 142 min attached [E].
   - (b) Use prebuilt sm_75 binaries from a CPU build elsewhere (e.g. the Kaggle CPU build of `42db93ea2`, KAG-01a). Open issues: the CUDA runtime/cuBLAS version must match or be shipped with the binaries (Colab has CUDA 13.0); the tarball has to reach Colab without a secret in the notebook (a public artifact or a manual upload); and publishing anything is the user's decision. This is not quota circumvention: it removes waste and uses no extra GPU.

   `llama-fit-params` is now in `scripts/bootstrap-colab.sh` TARGETS.
2. **Models (re-download, pinned):**
   - `lmstudio-community/Qwen3.5-9B-GGUF` @ `1379f25c…`, sha256 `cd76ec20…`: ~52 s.
   - `ggml-org/Qwen3-14B-GGUF` @ `af3732ec…`, sha256 `5ff1fe7a…`: ~103 s.
   - New for E6: `ggml-org/Qwen3.5-0.8B-GGUF` @ `1c0b5292de5ccd62235595d1557c0d70d46c3d9d`, file `Qwen3.5-0.8B-Q8_0.gguf`; record its sha256 at download.

   Tokenizer match with the 9B was checked from the GGUF headers: `gpt2` / pre `qwen35`, 248320 tokens, EOS 248046 for both.
3. **Order:** close COL-01 first (EXP-C0004, Qwen4 offload feasibility, its own ≤30 min plan), then COL-02, if a session allows both. Otherwise COL-02 alone fits one session after the build.

## Experiments (≤10; ≈26 min attached GPU time excluding build) [E per row from COL-01c durations]
All experiments:
- use the 9B (`EXP-C0002` model) unless noted, FA on, `-ngl 99`;
- run `run_llama_bench.py --abba 2` with the suites in `col02-suites/`;
- log per-config clocks;
- report median busy SM MHz per test window and t/s per GHz;
- record each result as an `EXP-C00NN` with full records, baseline_ref EXP-C0002 (or C0003 for the 14B).

| # | exp | hypothesis | A vs B | suite / command | metric, acceptance | min |
|---|---|---|---|---|---|---|
| E1 | KV q8_0, 9B | q8_0 halves KV with no measurable speed or PPL cost on the hybrid 9B (only 8 attention layers) | `-ctk/-ctv f16` vs `q8_0` | `col02-suites/kv-type-9b.json` (d4096, d16384) + PPL c512×32 with q8_0 | Δ within 2× sd = "no cost"; PPL within ±stderr of 6.8622 | 5 |
| E2 | KV q8_0, 14B | q8_0 lets the native 40960 context fit (KV ≈85 KiB/token → ~3.4 GiB [E]) | f16 vs q8_0 | `col02-suites/kv-type-14b.json` + `llama-cli -c 40960 -fit off -ctk q8_0 -ctv q8_0` probe + PPL | probe rc 0 with free VRAM logged; PPL within ±stderr of 7.7121 | 5 |
| E3 | depth sweep, 9B | prefill/decode cost to d32768 on the hybrid arch is mild (only 1/4 attention layers) | single config, 2 runs | `col02-suites/depth-sweep-9b.json` (d0, 8192, 32768) | t/s vs depth curve with between-run spread | 5 |
| E4 | ubatch for prefill | `-ub 2048` raises pp2048 on Turing (fewer kernel launches, bigger GEMMs) at a VRAM cost | `-ub 512` vs `2048` | `col02-suites/ubatch-9b.json` (pp2048 at d0, d8192) | Δ beyond 2× sd; peak VRAM delta | 3 |
| E5 | CUDA graphs | graphs cut per-token launch overhead, which matters more at capped clocks | default vs `GGML_CUDA_DISABLE_GRAPHS=1` | **needs** a per-config `env` in `run_llama_bench.py` (shared; orchestrator change, ~3 lines), else a manual ABBA wrapper | tg128 Δ and t/s per GHz | 3 |
| E6 | speculative decoding | a 0.8B draft converts spare compute into decode speed when decode is clock-bound | 9B alone vs 9B + `-md Qwen3.5-0.8B-Q8_0.gguf` | `llama-cli -st -rea off --temp 0 -n 256` over 3 fixed prompts, ABBA ×2; acceptance from `-v` log | generation t/s (llama-cli timing line), acceptance rate; identical greedy output expected | 5 |
| E7 | power/clock policy (read-only) | the 70 W cap is enforced, not a default we can change | — | `nvidia-smi -q -d POWER,CLOCK,PERFORMANCE` (no set commands) | recorded limits | 0.2 |

Total ≈ 26 min plus ≈ 3 min of downloads.

**Deferred** (needs more than this batch or a separate approval):
- MMQ vs cuBLAS prefill: compile-time flags, so a rebuild.
- `--moe-cache-mib` and Qwen4 offload: EXP-C0004.
- **ExLlamaV3 Qwen4-35B-A3B at 2.17–2.65 bpw, fully on one T4** [E]: a separate COL-03 feasibility batch. It needs a PyTorch extension JIT build plus a ~30 GiB download; see `docs/COMPATIBILITY_MATRIX.md`.
- ik_llama.cpp A/B: a second ~1.5 h build.

## Exit
After the batch:
- commit every record;
- report the accepted gains (only those beyond 2× sd, not clock-confounded per D-16, with PPL within noise);
- propose COL-03.

A result that contradicts EXP-C0002/C0003 stops the batch, and is reported (escalation rule).
