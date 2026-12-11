# Inference Lab

Hardware-specific LLM inference research: measuring how much speed and usable model capacity we can get out of small, free or old GPUs. The work isn't about installing an engine. Every number comes from a raw log in this repo, and quality is checked before any speedup is accepted.

| Platform | Hardware | Goal | Status |
|---|---|---|---|
| Google Colab | 1× Tesla T4 (sm_75, 15 GB), 1 CPU core, ~10.5 GiB RAM | the fastest single-GPU setup and the largest practical model | baseline measured; GPU quota currently exhausted. Prebuilt T4 binaries are [published](https://github.com/qhukz13/InferenceLab/releases/tag/llamacpp-42db93ea2-sm75-cu130-r1) (not yet verified on Colab); the 35B-A3B single-T4 offload plan is ready |
| Kaggle | 2× Tesla T4, PCIe (no NVLink) | **Qwen4-35B-A3B (MoE) in Q4, fully GPU-resident**, then multi-GPU tuning | **milestone met**: Qwen4-35B-A3B Q4 fully on 2× T4 (EXP-K0001) |
| Home desktop | Xeon E5-2670, 32 GB RAM, GTX 1050 Ti 4 GB (sm_61) | low-VRAM CPU/GPU hybrid MoE inference | later |

Baseline backend: [llama.cpp](https://github.com/ggml-org/llama.cpp) at `42db93ea2` (CUDA, sm_75) on both T4 platforms. Other engines are evaluated against it.

## Measured so far
All numbers are llama.cpp `42db93ea2`, `-ngl 99`, flash attention on, measured with llama-bench (pp512 = prefill, tg128 = decode, t/s). ± is the larger of within-run and between-run sd over 2 alternating (ABBA) rounds of 3 reps, except where noted. Results from different platforms are never compared with each other.

**Kaggle 2× T4: Qwen4-35B-A3B Q4_K_M (30.6 GiB MoE) fully GPU-resident** ([EXP-K0001](results/kaggle/experiments/EXP-K0001/conclusion.md))

| Split mode | pp512 | tg128 | tg128 @ 4096 ctx | Peak VRAM per GPU | Perplexity |
|---|---|---|---|---|---|
| `-sm tensor` | **1253 ± 41** | **51.7 ± 1.0** | 49.3 ± 1.1 | 11.0 GiB | 6.082 |
| `-sm layer` | 493 ± 525 | 42.3 ± 10.2 | 41.8 ± 9.5 | 10.4 GiB | 6.093 |
| 1 GPU + `-ncmoe 18` (experts of 18 layers on CPU) | 314 ± 7 | 23.5 ± 0.4 | 23.1 ± 0.2 | 12.7 GiB (GPU0) | — |
| `-sm row` | fails at model load (split buffers unsupported at this revision) | | | | |

Tensor split is the fastest stable mode, with no quality loss (perplexity equal within stderr). Layer split was bimodal between rounds (pp512 122 vs 864 t/s). [EXP-K0002](results/kaggle/experiments/EXP-K0002/conclusion.md) traced this to disk: the model's 10.7 GiB per-layer embedding table is read from disk on demand, and under Kaggle's 30 GiB container memory limit its pages get evicted, so a run can become disk-bound (~2,000 random reads/s) in **either** split mode. Loading the table into RAM with `-lm none -lzm off` removed the disk reads (912 t/s prefill / 49.6 t/s decode on one cold layer-split process; with tensor split, decode also read almost nothing from disk in [EXP-K0003](results/kaggle/experiments/EXP-K0003/conclusion.md), a one-process run whose clocks differ from EXP-K0002, so its speeds aren't compared). Without disk reads, tensor split leads layer by 38–41 % in prefill and ~1.5 % in decode (adjacent runs, not ABBA-paired), so tensor stays the baseline. EXP-K0001's layer round 1 and its perplexity timings were disk-bound and are not representative; its tensor numbers stand. P2P access was unavailable in EXP-K0001 and EXP-K0003 but available in EXP-K0002 (9.89 GB/s), so it varies between Kaggle sessions.

**Kaggle 2× T4, first optimization batch (KAG-02b, 28.2 GPU-min): no gains, both changes rejected**

| Change vs tensor-split f16 baseline | Decode Δ | Prefill Δ | Quality | Verdict |
|---|---|---|---|---|
| KV cache q8_0 ([EXP-K0005](results/kaggle/experiments/EXP-K0005/conclusion.md)) | −2.1 % (n.s.) | −2.2 % (n.s.) | perplexity 6.0960 vs 6.0822, per-chunk 95 % CI includes 0 | keep f16; q8_0 only worth it for long contexts (−52 MiB/GPU at 8.7k) |
| Force NCCL P2P ([EXP-K0006](results/kaggle/experiments/EXP-K0006/conclusion.md)) | +0.7 % (n.s.) | −0.6 % (n.s.) | n/a | keep NCCL defaults |

ABBA-ordered within one session; n.s. = within 2× the larger sd. Caveat: the GPU clock drifted 7.4–7.7 % across the processes (power cap), which is above the 5 % comparability rule; normalising by clock [E] shrinks the differences further. The ubatch test didn't fit in the budget and is still open.

**Colab 1× T4: dense and hybrid models fully on one GPU** ([EXP-C0001](results/colab/experiments/EXP-C0001/conclusion.md), [EXP-C0002](results/colab/experiments/EXP-C0002/conclusion.md), [EXP-C0003](results/colab/experiments/EXP-C0003/conclusion.md))

| Model (Q4_K_M) | Size | pp512 | tg128 | Max context on 15 GB | Perplexity* |
|---|---|---|---|---|---|
| Qwen3.5-4B | 2.82 GiB | 1717 ± 5 † | 52.7 ± 0.9 † | — | 8.255 |
| Qwen3.5-9B ‡ | 5.24 GiB | 977 ± 29 | 26.3 ± 1.7 | full native 262144 | 6.862 |
| Qwen3-14B | 8.38 GiB | 625 ± 5 | 14.3 ± 0.6 | 38912 (native 40960 doesn't fit) | 7.712 |

\* wikitext-2, 512 ctx, 32 chunks; only comparable within a model family. † single-order run (before the ABBA rule); the reversed run moved decode by up to 20 %. ‡ from `lmstudio-community` (no official GGUF published).

Findings so far: the T4 runs at its 70 W power cap, and clocks drop to ~525–705 MHz during decode, so run order and temperature move results noticeably. That's why every A-vs-B comparison now uses ABBA order with clock logging ([methodology](benchmarks/METHODOLOGY.md)). Flash attention clearly speeds up prefill at 4096 context (+14 to +45 %); its decode effect is within noise or clock-confounded.

## Method
Research → hypothesis → smallest change → correctness test → benchmark (≥3 reps, variance, ABBA order) → quality check (fixed perplexity chunks) → keep or revert. Failed experiments are kept. A difference counts only if it is larger than twice the larger of the within-run and between-run sd. Each experiment has a folder `results/<platform>/experiments/EXP-*/` holding metadata, raw benchmark JSON, quality, logs and a conclusion.

## Layout
```
benchmarks/     shared llama-bench runner (run_llama_bench.py), suites, METHODOLOGY.md
tools/          hw_probe.py, gguf_header.py (memory budgets), gpu_comm_bench.py, kaggle_pack.py, dashboards/
scripts/        bootstrap-colab.sh, colab-mcp-browser.sh, kaggle.sh
kaggle/         Kaggle batch kernels (build once, run many) and their configs
profiles/       measured hardware profiles (colab-t4, kaggle-dual-t4)
results/        raw logs and experiment records, per platform
docs/           setup guides (Colab, Kaggle), hardware report, model selection
handoff/        project state, roadmap/task board, decisions, worker briefs
orchestration/  agent roster and status/telemetry files read by the dashboards
```

## Reproduce
- **Colab:** follow [docs/COLAB_SETUP.md](docs/COLAB_SETUP.md). Run `bash scripts/bootstrap-colab.sh` in the runtime (it builds llama.cpp for sm_75, ~84 min; a [prebuilt sm_75 tarball](https://github.com/qhukz13/InferenceLab/releases/tag/llamacpp-42db93ea2-sm75-cu130-r1) is available but not yet verified on Colab), then `python benchmarks/run_llama_bench.py --bin /content/llama.cpp/build/bin --model <gguf> --suite benchmarks/suites/single-gpu-small.json --out <dir> --abba 2`.
- **Kaggle:** follow [docs/KAGGLE_SETUP.md](docs/KAGGLE_SETUP.md). Run `scripts/kaggle.sh push build`, then `push run`, then `fetch run`. For Qwen4-35B-A3B add `-lm none -lzm off` (see EXP-K0002) (needs the official Kaggle CLI and your own token).

## How the work is organised
Three AI agents work together in [Morphy](https://www.appmorphy.com): an orchestrator plus one worker per platform. Each worker has its own git worktree and branch (`morphy/colab-worker`, `morphy/kaggle-worker`). The orchestrator reviews results against the methodology and merges into `main` only what is tested and reviewed. The task board is [handoff/ROADMAP.md](handoff/ROADMAP.md) and the decisions are in [handoff/DECISIONS.md](handoff/DECISIONS.md).

Constraints: $0 budget, free-tier GPUs only, bounded experiment batches, no keep-alive or quota workarounds. No model weights or secrets are committed.
