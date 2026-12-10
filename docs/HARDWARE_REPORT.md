# Hardware report: Colab Tesla T4

Source: `results/hw/probe-2026-12-10.json` (`tools/hw_probe.py`, run 2026-12-10 18:37 UTC on a fresh Colab T4 runtime). Machine-readable summary: `profiles/colab-t4.json`.

## GPU

| Item | Value |
|---|---|
| GPU | Tesla T4, sm_75, 40 SMs, 70 W power limit |
| VRAM | 15 360 MiB (14.56 GiB usable by torch), 267 MiB used at idle |
| Driver / CUDA | 580.82.07 / toolkit 13.0 (V13.0.88), torch 2.14.1+cu130 |
| PCIe | gen3 x16 (max) |

Measured (bounded microbenchmarks, single run each):

| Benchmark | Result | vs. spec |
|---|---|---|
| D2D copy (512 MiB, read+write) | 243 GB/s | 76 % of 320 GB/s |
| FP16 GEMV 8192×8192 (decode-like) | 259 GB/s effective | 81 % |
| FP16 GEMM 4096³ | 22.3 TFLOPS | 34 % of 65 TFLOPS (T4 is power/clock-limited; a separate earlier notebook cell measured 23.4) |
| H2D / D2H pinned | 12.3 / 13.1 GB/s | ~PCIe 3 x16 practical |
| H2D / D2H pageable | 6.7 / 4.1 GB/s | |

Notes:
- `torch.cuda.is_bf16_supported()` returns True, but Turing has **no native BF16** tensor cores; use FP16 / INT8 paths.
- Decode is memory-bound: plan with **~250 GB/s** effective bandwidth.

## CPU / RAM / disk

| Item | Value |
|---|---|
| CPU | Intel Xeon @ 2.00 GHz, **1 core / 2 threads**, L3 38.5 MiB |
| ISA | AVX2, FMA, F16C, AVX-512 F/BW/VL; no VNNI, no AVX512-BF16, no AMX |
| RAM | 12.67 GiB total, ~10.6 GiB available at idle, **no swap**, no cgroup limit |
| CPU memcpy | 10.6 GB/s (numpy, 1 thread, read+write) |
| Disk | 112 GiB free on `/` (overlay) |
| Toolchain | gcc 13.3, cmake 3.31, Python 3.13.18, Triton 3.8.0, no ccache |

## Implications

- **CPU offload is expensive.** One physical core and ~10 GB/s memory bandwidth (25× less than the GPU) mean any weights left on the CPU dominate decode time. Prefer quants that fit entirely in VRAM.
- **PCIe streaming of weights** (~12 GB/s pinned) is likewise ~20× slower than VRAM reads.
- **RAM is the tightest limit for loading**: no swap, ~10.5 GiB usable. Load GGUFs via mmap (default); a model larger than RAM can still go fully to VRAM.
- **Builds are slow**: 2 vCPUs, no ccache. The llama.cpp CUDA build compiles the flash-attention and gated-delta-net kernels for tens of minutes each.

## Decode ceilings (estimates, not measured)

`tg ≤ effective_BW / bytes_read_per_token`, with BW = 250 GB/s:

| Model | Weights | Ceiling |
|---|---|---|
| Qwen3.5-4B Q4_K_M | 2.82 GiB | ≈ 80 t/s |
| Qwen3.5-35B-A3B UD-IQ3_XXS (~3B active) | 12.18 GiB file, ~1.3 GB read/token (estimate) | ≈ 150–190 t/s; real MoE kernels will be far below this |
