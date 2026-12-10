# Hardware profiles

Machine-readable profiles live in `profiles/*.json`. Hardware can change between cloud sessions, so run `tools/hw_probe.py` at the start of every session.

## Colab: 1× Tesla T4 (`profiles/colab-t4.json`)
| | Value | Source |
|---|---|---|
| GPU | Tesla T4, Turing sm_75, 40 SMs, 70 W | probe (verified) |
| VRAM | 15360 MiB (nvidia-smi), 14.56 GiB usable in torch | probe |
| Driver / CUDA | 580.82.07 / driver API 13.0; **nvcc 13.0 (V13.0.88) present** at `/usr/local/cuda/bin` | probe |
| torch | 2.14.1+cu130 | probe |
| CPU | Xeon @ 2.0 GHz, **1 core / 2 threads**, AVX2 + AVX-512F/BW/VL, no VNNI/AMX | probe |
| RAM | 12.67 GiB, ~10.6 GiB available, no swap | probe |
| Disk | ~112 GiB free, ephemeral | probe |
| Measured | D2D 243 GB/s · FP16 GEMV 259 GB/s effective · FP16 GEMM 22.3 TFLOPS (user cell: 23.40) · H2D/D2H pinned 12.3/13.1 GB/s · CPU memcpy 10.6 GB/s | `results/hw/probe-2026-12-10.json`, `docs/HARDWARE_REPORT.md` |

Implications: decode is memory-bound, so plan with ~250 GB/s. CPU offload is very expensive (one core, ~10 GB/s). Host RAM (~10.5 GiB) is the tightest limit for loading. No native BF16; use FP16/INT8 paths.

## Kaggle: 2× Tesla T4 (`profiles/kaggle-dual-t4.json`)
| | Value | Source |
|---|---|---|
| GPU | 2× Tesla T4 sm_75, 70 W each | user-measured |
| VRAM | 15360 MiB each (nvidia-smi); 14.562 GiB each in torch, ~29.12 GiB total | user-measured |
| Interconnect | PHB (PCIe host bridge, no NVLink); peer access 0→1 True | user-measured |
| **P2P bandwidth** | **GPU0→GPU1 9.89 GB/s, GPU1→GPU0 9.89 GB/s** (256 MiB, 5 warmup + 50 iters, async torch copy, sync before/after) | user-measured. Small-message latency not measured yet (`tools/gpu_comm_bench.py`) |
| Driver / CUDA / torch | 580.178.04 / 13.0 / 2.11.0+cu130 | user |
| CPU | Xeon @ 2.0 GHz, 4 logical / 2 cores, AVX2 + AVX-512 | user |
| RAM | 31 GiB (Kaggle docs: 29–30 GB for GPU machines), no swap | user + docs |
| Limits (kaggle.com/docs/notebooks, verified 2026-12-10) | 12 h per session; **20 GB** auto-saved `/kaggle/working`; separate scratch disk outside it, discarded after the session; interactive sessions end after 20 min idle; **weekly GPU quota is not on the page** (shown in account settings) | docs |

The 8 TB overlay reported by `df` is **not** personal persistent storage. Only `/kaggle/working` (≤20 GB) survives, as notebook output.

## Desktop: future (`profiles/desktop-pascal.json` not created yet)
Xeon E5-2670 (exact generation and ISA to verify: Sandy Bridge-EP has AVX but **no AVX2/FMA**), 32 GB RAM, GTX 1050 Ti 4 GB Pascal sm_61, no tensor cores. **CUDA 13 dropped Pascal**, so builds need CUDA ≤ 12.x. OS, storage and driver are to be determined. Don't start desktop-specific work until there are cloud results.

## Primary MoE model: Qwen4-35B-A3B (details: `docs/MODEL_SELECTION.md`)
- `Qwen/Qwen4-35B-A3B`, Apache-2.0. GGUF arch `qwen4exp`. 40 layers: 30 linear-attention (SSM) and 10 full-attention. 256 experts, 8 active + 1 shared. Hyper-connections. Per-layer hashed n-gram embeddings (PLE).
- Q4_K_M (`ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9b6e0…`) = **30.63 GiB**, of which the PLE table is 10.73 GiB and token_embd 0.5 GiB. llama.cpp keeps both CPU-side (input layer, `TENSOR_READ_LAZY`), so the GPU-resident part is **~19.4 GiB (estimate)**: ~9.7 GiB per Kaggle T4. KV cache is small (~20 KiB/token, only 10 attention layers).
- Kaggle: expected to fit fully GPU-resident. Colab: needs `-ncmoe ~15` expert offload, and host RAM is tight. **Both are estimates until EXP-K0001 and the Colab runs measure them.**
