"""EXP-C0004 desk estimate (no GPU run): Qwen4-35B-A3B Q4_K_M on one Colab T4 with routed experts split GPU/CPU.
Run from the repo root: python3 results/colab/experiments/EXP-C0004/estimate.py > results/colab/experiments/EXP-C0004/estimate.json

Every output is an ESTIMATE [E]. Measured inputs are cited; assumptions are labelled ASSUMPTION and given as ranges.
n_gpu = number of layers whose routed experts stay on the GPU; the rest are the first (40 - n_gpu) layers, i.e. -ncmoe (40 - n_gpu)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MiB, GiB = 2**20, 2**30
hdr = json.loads((ROOT / "results/models/qwen4-35b-a3b-Q4_K_M-ggml-org.json").read_text())  # tools/gguf_header.py output
role, kv = hdr["by_role_GiB"], hdr["kv"]
n_layer = kv["qwen4exp.block_count"]
n_exp, n_used = kv["qwen4exp.expert_count"], kv["qwen4exp.expert_used_count"]
n_attn = sum(1 for r in kv["qwen4exp.attention.recurrent_layers"] if not r)  # full-attention layers
n_rec = n_layer - n_attn

exp_layer = role["routed_experts"] * GiB / n_layer                      # bytes of routed experts per layer
dense_gpu = (role["attention/linear_attn"] + role["other_per_layer"] + role["shared_expert"] + role["router"]
             + role["output_head"]) * GiB                                # non-expert weights placed on the GPU
cpu_mapped = role["token_embd"] * GiB                                    # token_embd 0.50 + PLE 10.73 GiB: CPU, mmap/lazy

# KV per token: K and V of the full-attention layers, f16 (+ QSA pooled indexer keys, upper bound: indexer heads x key / pool)
kv_tok = n_attn * 2 * kv["qwen4exp.attention.head_count_kv"] * kv["qwen4exp.attention.key_length"] * 2
idx_tok = n_attn * kv["qwen4exp.attention.indexer.head_count"] * kv["qwen4exp.attention.indexer.key_length"] * 2 / 4
# recurrent state per sequence, f32: conv (d_conv-1) x (d_inner + 2 n_group d_state) + state d_state x d_inner (generic SSM formula)
d_in, d_st, d_cv, n_g = kv["qwen4exp.ssm.inner_size"], kv["qwen4exp.ssm.state_size"], kv["qwen4exp.ssm.conv_kernel"], kv["qwen4exp.ssm.group_count"]
rs = n_rec * 4 * ((d_cv - 1) * (d_in + 2 * n_g * d_st) + d_st * d_in)

# measured inputs
GPU_FREE = 14543 * MiB     # free device memory before load, EXP-C0002/ctx-fit.excerpt.txt (llama.cpp fit log)
FIT_MARGIN = 1024 * MiB    # -fit default margin (EXP-C0002/EXP-C0003 fit logs)
MEM_AVAIL = 11158980 * 1024  # MemAvailable of a fresh T4 runtime, results/hw/probe-2026-12-10.json (SwapTotal 0)
GPU_BW = (139e9, 148e9)    # effective decode GB/s, EXP-C0002 analysis.json decode_bandwidth_estimate_E (power-capped T4)
# assumptions
COMPUTE = (700 * MiB, 1500 * MiB)   # ASSUMPTION: CUDA compute buffers incl. one offloaded expert layer copy for prefill
HOST_ANON = (1.0 * GiB, 1.5 * GiB)  # ASSUMPTION: process anon RSS (CUDA runtime, host compute buffers, llama-* process)
HOST_TOUCHED = (0.1 * GiB, 0.6 * GiB)  # ASSUMPTION: page cache of token_embd/PLE rows touched in a session
CPU_Q4K_BW = (8e9, 15e9)            # ASSUMPTION: 1-core (2 HT) AVX-512 Q4_K mat-vec throughput, bytes of weights/s
SYNC_PER_CPU_LAYER = (0.2e-3, 0.6e-3)  # ASSUMPTION: GPU<->CPU activation copies + sched split per CPU layer per token
H2D_PAGEABLE = (3e9, 6e9)           # ASSUMPTION: pageable host->device upload, PCIe gen3 x16 (pinned would be ~11-12 GB/s)
GPU_PP_UBATCH = (0.4, 0.8)          # ASSUMPTION: GPU compute seconds per 512-token ubatch for the whole model

out = {"inputs": {"exp_layer_MiB": round(exp_layer / MiB, 1), "expert_MiB": round(exp_layer / n_exp / MiB, 3),
                  "dense_gpu_MiB": round(dense_gpu / MiB), "cpu_mapped_GiB": role["token_embd"],
                  "kv_KiB_per_token": kv_tok / 1024, "indexer_KiB_per_token_upper": idx_tok / 1024, "rs_MiB": round(rs / MiB, 1),
                  "gpu_free_MiB": GPU_FREE // MiB, "mem_available_GiB": round(MEM_AVAIL / GiB, 2)},
       "by_ctx": {}}
for ctx in (8192, 32768):
    cache = ctx * (kv_tok + idx_tok) + rs
    rows = []
    for n_gpu in range(14, 27):
        n_cpu = n_layer - n_gpu
        vram = [dense_gpu + n_gpu * exp_layer + cache + c for c in COMPUTE]
        host = [n_cpu * exp_layer + a + t for a, t in zip(HOST_ANON, HOST_TOUCHED)]
        gpu_bytes = dense_gpu + n_gpu * exp_layer * n_used / n_exp
        cpu_bytes = n_cpu * exp_layer * n_used / n_exp
        t_tok = [gpu_bytes / GPU_BW[i] + cpu_bytes / CPU_Q4K_BW[i] + n_cpu * SYNC_PER_CPU_LAYER[1 - i] for i in (1, 0)]
        t_ub = [n_cpu * exp_layer / H2D_PAGEABLE[i] + GPU_PP_UBATCH[1 - i] for i in (1, 0)]
        rows.append({"ncmoe": n_cpu, "n_gpu_exp_layers": n_gpu,
                     "vram_MiB": [round(v / MiB) for v in vram],
                     "vram_ok_with_1GiB_margin": [v <= GPU_FREE - FIT_MARGIN for v in vram],
                     "vram_ok_no_margin": [v <= GPU_FREE for v in vram],
                     "cpu_experts_GiB": round(n_cpu * exp_layer / GiB, 2),
                     "host_working_set_GiB": [round(h / GiB, 2) for h in host],
                     "host_headroom_GiB": [round((MEM_AVAIL - h) / GiB, 2) for h in host],
                     "tg_tps_E": [round(1 / t, 1) for t in t_tok],
                     "pp512_tps_E_offload_pageable": [round(512 / t) for t in t_ub]})
    out["by_ctx"][ctx] = {"cache_MiB": round(cache / MiB), "rows": rows}
print(json.dumps(out, indent=1))
