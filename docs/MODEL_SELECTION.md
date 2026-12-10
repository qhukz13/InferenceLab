# Model selection

_2026-12-10. Sizes are measured from GGUF headers (`tools/gguf_header.py`, raw: `results/models/`). Memory budgets are **estimates** until a run confirms them._

## Primary MoE target: Qwen4-35B-A3B (name verified)

- Official: `Qwen/Qwen4-35B-A3B` (Apache-2.0, released ~2026-12-03). GGUF arch `qwen4exp`, supported upstream in llama.cpp (`src/models/qwen4exp.cpp`, checked at `03ab4fa`, 2026-12-10).
- 40 layers, hidden 2048; 256 routed experts, 8 active + 1 shared expert (FFN 512); hybrid attention: 30 linear-attention (Gated-DeltaNet-style SSM) layers + 10 full-attention layers (every 4th; GQA 16 q / 2 kv heads, head_dim 256, sparse indexer top-k 2048, compressed by 4); 4-way hyper-connections; multimodal (mmproj separate); MTP head available as a separate GGUF (speculative decoding candidate).
- **Per-layer n-gram embedding (PLE)**: 16 hashed 3-gram heads × ~10M rows, dim 128 → `per_layer_token_embd` with 160M rows.

### Q4_K_M (ggml-org/Qwen4-35B-A3B-GGUF @ a13293c9) tensor breakdown

| Role | GiB |
|---|---|
| Routed experts (`ffn_*_exps`, 40 × 432 MiB) | 16.88 |
| PLE table `per_layer_token_embd` (IQ4_NL) | 10.73 |
| Token embedding | 0.50 |
| Output head | 0.50 |
| Attention / linear-attn / SSM | 1.47 |
| Other per-layer (norms, hyper-connection) | 0.34 |
| Shared experts + routers | 0.20 |
| **Total file** | **30.63** |

The file is larger than the 29.1 GiB of combined Kaggle VRAM, but **it doesn't all have to be on the GPUs**. In llama.cpp the PLE table is an `LLM_TENSOR_LAYER_INPUT` tensor, so it uses the CPU buffer type. It is also created with `TENSOR_READ_LAZY` ("keep PLE / engrams embd tensors on disk, read them on demand"), and each token reads only 16 rows from it. The same applies to `token_embd`.

### Memory budget estimates

| | Kaggle 2×T4 (`-sm layer`) | Colab 1×T4 |
|---|---|---|
| GPU-resident weights | ~19.4 GiB → ~9.7 GiB/GPU (+0.5 output head on last) | ~2.5 GiB non-expert + ~10.5 GiB experts (~25/40 layers) |
| CPU-side weights | PLE 10.7 (lazy/mmap) + token_embd 0.5 | PLE (lazy) + ~6.3 GiB experts of ~15 layers (`-ncmoe 15`) |
| KV cache (f16, 10 full-attn layers × 2 kv heads × 256) | ~20 KiB/token → 32K ctx ≈ 0.64 GiB total | same |
| Recurrent state (30 layers) | ~60 MiB/sequence | same |
| Compute buffers + CUDA ctx | ~1–1.5 GiB/GPU (to measure) | ~1–1.5 GiB |
| **Verdict** | **Fully GPU-resident compute fits with ~3 GiB/GPU headroom** | Tight: needs expert offload, ~12 GiB host RAM is the constraint |

Other quants for later (unsloth, sizes from listing): UD-IQ4_XS 29.8, UD-Q4_K_XL 33.7, UD-Q3_K_XL 28.8 GiB total; the PLE share is roughly constant (~10.7), so subtract ~11.2 GiB for the GPU-side estimate. Q8_0 (45.6 GiB) is out of reach on both platforms.

Also noted for research: `jesdga/Qwen4-35B-A3B-Basalt` (Basalt-format build of the same model), `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (alternative quantization), MTP and DFlash draft heads.

## Tiers (to finalize after the first runs)

| Tier | Purpose | Candidate |
|---|---|---|
| A (1–4B) | backend validation, Colab smoke | TBD — small Qwen GGUF from ggml-org |
| B (7–8B) | practical GPU-resident | TBD |
| C (12–14B) | max single-T4 resident | TBD |
| D (30–35B MoE) | Kaggle primary, Colab hybrid | **Qwen4-35B-A3B Q4_K_M** |
