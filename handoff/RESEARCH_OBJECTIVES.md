# Research objectives

The phases from the original brief, condensed. These are priorities and methodology, not an obligation to implement every technique.

## Questions per platform
### Colab, 1× T4
- Fastest correct single-GPU configuration for Tier A–C models (1–4B, 7–8B, 12–14B), fully GPU-resident.
- Largest practically usable model on one T4 (not just the largest that loads): context, speed and quality.
- Can Qwen4-35B-A3B run with expert offload (`-ncmoe`, `-ot`) inside ~10.5 GiB host RAM and 1 CPU core? At what speed?
- Turing specifics: tensor-core FP16/INT8 paths, quantized mat-vec kernels, dequant overhead, flash-attention on sm_75, CUDA graphs, kernel launch overhead (profile before patching).

### Kaggle, 2× T4
- Stable fully GPU-resident Qwen4-35B-A3B Q4 inference (milestone KAG-01).
- Split strategies: `layer` (baseline) vs `row` vs `tensor`: decode/prefill speed, VRAM per GPU, perplexity equality.
- Communication: small-message P2P latency vs the 9.89 GB/s bulk bandwidth; per-token cross-GPU traffic for each split mode; is decode compute-bound or communication-bound?
- Memory distribution: `-ts` ratios (the output head sits on the last GPU), KV/state placement, compute buffers; maximum context.
- MoE: expert activation statistics (coding / reasoning / agent / general prompts plus a holdout); whether expert placement across GPUs beats plain layer split.
- Maximum practical capacity: bigger quants (UD-Q4_K_XL), other 30–35B MoEs, speculative decoding with the MTP head.

### Desktop (later)
- CPU/GPU hybrid with 4 GB VRAM: hot-expert placement, CPU quantized mat-vec on an older Xeon (verify ISA: E5-2670 v1 has no AVX2), RAM bandwidth, NUMA (dual socket?). Targets: 10 t/s desirable, 15 ambitious, 20+ experimental. Re-evaluate after profiling.
- Classify every T4 win as: hardware-independent / Turing-specific / transferable to Pascal / not transferable.

## Technique catalogue (pick by measured bottleneck)
Autotuning (threads, batch/ubatch, offload, `-ts`, KV quant, mmap/mlock, flash-attn, CUDA graphs, prompt cache) → expert profiling and placement (static hot experts, dynamic cache, eviction) → hybrid execution (overlap, pinned memory, prefetch, double buffering) → quantization (imatrix, mixed/per-expert precision; always with a quality evaluation) → speculative decoding (MTP / DFlash draft heads), KV optimization, custom kernels last.

## Quality evaluation (shared, `tests/`, not built yet)
Fixed perplexity chunks (wikitext-2, `-c 512`, same chunks every time), deterministic exact-answer tasks, executable code tests, long-context retrieval, a tool-call check where supported, and a **separate holdout set**. No paid LLM judge.

## Deliverables over the project
Research report + compatibility matrix + existing-solutions catalogue; baseline report; autotuning report + profiles/presets; experiment log (`results/experiments/EXP-*/{metadata,benchmark,quality}.json, logs.txt, conclusion.md`); session-recovery doc; final report (verified vs external vs estimated, clearly separated); a minimal toolkit CLI once there are results.

## Success criteria
- **T4 (Colab):** reproducible inference, a verified baseline, at least one meaningful measured optimization or capacity gain, stable generation without quality loss, T4 bottlenecks identified.
- **Kaggle:** KAG-01 milestone + a split-strategy comparison + communication analysis + measured optimization.
- **Desktop:** stable ~30–35B MoE without swapping, measurably better than CPU-only and than the best standard config.
- A well-documented negative result is acceptable. Invented numbers never are.
