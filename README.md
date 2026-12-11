# Inference Lab

Hardware-specific LLM inference research: measuring how much speed and usable model capacity we can get out of small, free or old GPUs. The work isn't about installing an engine. Every number comes from a raw log in this repo, and quality is checked before any speedup is accepted.

| Platform | Hardware | Goal | Status |
|---|---|---|---|
| Google Colab | 1× Tesla T4 (sm_75, 15 GB), 1 CPU core, ~10.5 GiB RAM | the fastest single-GPU setup and the largest practical model | baseline measured; GPU quota currently exhausted |
| Kaggle | 2× Tesla T4, PCIe (no NVLink) | **Qwen4-35B-A3B (MoE) in Q4, fully GPU-resident**, then multi-GPU tuning | first GPU run approved |
| Home desktop | Xeon E5-2670, 32 GB RAM, GTX 1050 Ti 4 GB (sm_61) | low-VRAM CPU/GPU hybrid MoE inference | later |

Baseline backend: [llama.cpp](https://github.com/ggml-org/llama.cpp) at `42db93ea2` (CUDA, sm_75) on both T4 platforms. Other engines are evaluated against it.

## Measured so far
**EXP-C0001: Colab T4, Qwen3.5-4B Q4_K_M, all layers on GPU** ([record](results/colab/experiments/EXP-C0001/conclusion.md))

| Test | Flash attention on | Flash attention off |
|---|---|---|
| pp512 (t/s) | 1717 ± 5 | 1609 ± 5 |
| tg128 (t/s) | 52.7 ± 0.9 | 46.7 ± 1.0 |
| pp512 @ 4096 ctx | 1580 ± 17 | 1275 ± 10 |
| tg128 @ 4096 ctx | 48.8 ± 0.8 | 41.3 ± 0.5 |
| Perplexity (wikitext-2, 512 ctx, 32 chunks) | 8.255 | 8.259 |

These numbers come from one run (FA on, then FA off), with ± = llama-bench's within-run sd over 3 reps. The reversed-order run changed some numbers by up to 20%, so the bare ± understates the uncertainty.

The T4 runs at its 70 W power cap, and run order alone moved decode speed by up to 20 %. So flash attention's gain at short context is **inconclusive**, while at 4096 context it is clearly faster, with no change in quality. From this, all A-vs-B comparisons now run in alternating (ABBA) order with clock logging ([methodology](benchmarks/METHODOLOGY.md)).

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
- **Colab:** follow [docs/COLAB_SETUP.md](docs/COLAB_SETUP.md). Run `bash scripts/bootstrap-colab.sh` in the runtime (it builds llama.cpp for sm_75), then `python benchmarks/run_llama_bench.py --bin /content/llama.cpp/build/bin --model <gguf> --suite benchmarks/suites/single-gpu-small.json --out <dir> --abba 2`.
- **Kaggle:** follow [docs/KAGGLE_SETUP.md](docs/KAGGLE_SETUP.md). Run `scripts/kaggle.sh push build`, then `push run`, then `fetch run` (needs the official Kaggle CLI and your own token).

## How the work is organised
Three AI agents work together in [Morphy](https://www.appmorphy.com): an orchestrator plus one worker per platform. Each worker has its own git worktree and branch (`morphy/colab-worker`, `morphy/kaggle-worker`). The orchestrator reviews results against the methodology and merges into `main` only what is tested and reviewed. The task board is [handoff/ROADMAP.md](handoff/ROADMAP.md) and the decisions are in [handoff/DECISIONS.md](handoff/DECISIONS.md).

Constraints: $0 budget, free-tier GPUs only, bounded experiment batches, no keep-alive or quota workarounds. No model weights or secrets are committed.
