"""EXP-C0004 desk estimate (no GPU run): Qwen4-35B-A3B Q4_K_M on one Colab T4 with routed experts split GPU/CPU.
Run from the repo root: python3 results/colab/experiments/EXP-C0004/estimate.py > results/colab/experiments/EXP-C0004/estimate.json

Every output is an ESTIMATE [E]. Measured inputs are cited; assumptions are labelled ASSUMPTION and given as ranges.
n_gpu = number of layers whose routed experts stay on the GPU; the rest are the first (40 - n_gpu) layers, i.e. -ncmoe (40 - n_gpu).

v2 (2026-12-11): compute buffers and CPU expert throughput are calibrated against the Kaggle EXP-K0001
"1 GPU + -ncmoe 18" row (same model file, same llama.cpp revision, same "Xeon @ 2.00 GHz" CPU model, but 2 cores,
n_threads 2, repack on, 31 GiB RAM). Repack-on prefill is added; v1 assumed it would be far slower than K0001 shows."""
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


def cache_bytes(ctx):
    return ctx * (kv_tok + idx_tok) + rs


def per_token_bytes(n_cpu):
    n_gpu = n_layer - n_cpu
    return dense_gpu + n_gpu * exp_layer * n_used / n_exp, n_cpu * exp_layer * n_used / n_exp  # (GPU, CPU) bytes read


# measured inputs (Colab)
GPU_FREE = 14543 * MiB     # free device memory before load, EXP-C0002/ctx-fit.excerpt.txt (llama.cpp fit log)
FIT_MARGIN = 1024 * MiB    # -fit default margin (EXP-C0002/EXP-C0003 fit logs)
MEM_AVAIL = 11158980 * 1024  # MemAvailable of a fresh T4 runtime, results/hw/probe-2026-12-10.json (SwapTotal 0)
GPU_BW = (139e9, 148e9)    # effective decode GB/s, EXP-C0002 analysis.json decode_bandwidth_estimate_E (power-capped T4)
COLAB_THREADS = 1          # llama-bench default n_threads on Colab (= physical cores), EXP-C0002 bench/round1/fa_on.json

# measured inputs (Kaggle EXP-K0001, external evidence; results/kaggle/experiments/EXP-K0001/benchmark.json)
K = json.loads((ROOT / "results/kaggle/experiments/EXP-K0001/benchmark.json").read_text())
ksum = {r["test"]: r for r in K["summary"] if r["config"] == "single_gpu_cpu_moe"}
kcfg = K["configs"]["single_gpu_cpu_moe"]
K_TG, K_PP = ksum["tg128"]["tps"], ksum["pp512"]["tps"]
K_VRAM = max(r["peak_gpu_mem_mib"]["0"] for r in kcfg) * MiB   # nvidia-smi peak on GPU0, idle baseline 0, includes the CUDA context
K_RSS = max(r["peak_rss_mib"] for r in kcfg) * MiB             # VmRSS peak = anon + file-backed mapped pages (run_llama_bench.py:47-50)
K_NCMOE, K_THREADS = 18, 2   # cmd "-ncmoe 18"; raw json n_threads 2, repack true, n_ubatch 512 (il/bench/round1/single_gpu_cpu_moe.json)
K_CTX = 512 + 4096           # largest llama-bench context in the run (pp512 @ d4096)
CTX_OVERHEAD = (105 * MiB, 369 * MiB)  # 105: bare CUDA context the same process held on idle GPU1 (K0001);
                                       # 369: 14912 - 14543 MiB already in use when llama.cpp measured free memory on Colab

# assumptions
HOST_ANON = (1.0 * GiB, 1.5 * GiB)  # ASSUMPTION: process anon RSS besides repacked experts (CUDA runtime, host buffers, binary)
HOST_TOUCHED = (0.1 * GiB, 0.6 * GiB)  # ASSUMPTION: page cache of token_embd/PLE rows touched in a session
SYNC_PER_CPU_LAYER = (0.2e-3, 0.6e-3)  # ASSUMPTION: GPU<->CPU activation copies + sched split per CPU layer per token
H2D_PAGEABLE = (3e9, 6e9)           # ASSUMPTION: pageable host->device upload, PCIe gen3 x16 (pinned would be ~11-12 GB/s)
GPU_PP_UBATCH = (0.4, 0.8)          # ASSUMPTION: GPU compute seconds per 512-token ubatch for the whole model
                                    # (K0001 -sm layer round 2: 864 t/s on 2 GPUs in sequence = 0.59 s; that config is bimodal)
COMPUTE_32K_GROWTH = (0, 300 * MiB)  # ASSUMPTION: extra compute buffer at 32k vs 4.6k context (FA: mask and per-ubatch tensors)
THREAD_SCALING = "linear"            # ASSUMPTION: the 2 K0001 threads each delivered half the measured CPU rate (conservative for 1 thread)

# --- calibration 1: compute buffers from the K0001 VRAM peak
k_weights = dense_gpu + (n_layer - K_NCMOE) * exp_layer
k_compute = [K_VRAM - o - k_weights - cache_bytes(K_CTX) for o in CTX_OVERHEAD[::-1]]   # (low, high)
COMPUTE = (k_compute[0], k_compute[1] + COMPUTE_32K_GROWTH[1])
v1_compute = (700 * MiB, 1500 * MiB)
v1_pred = [k_weights + cache_bytes(K_CTX) + c for c in v1_compute]

# --- calibration 2: CPU expert throughput per thread from the K0001 decode rate
kg, kc = per_token_bytes(K_NCMOE)
t_tok_k = 1 / K_TG
t_cpu_k = (t_tok_k - kg / GPU_BW[0] - K_NCMOE * SYNC_PER_CPU_LAYER[1], t_tok_k - kg / GPU_BW[1] - K_NCMOE * SYNC_PER_CPU_LAYER[0])
CPU_RATE_1T = (kc / t_cpu_k[1] / K_THREADS, kc / t_cpu_k[0] / K_THREADS)   # bytes of Q4_K expert weights per second per thread

# --- calibration 3: repack-on prefill (CPU layers computed on the CPU, no op offload) from the K0001 pp512
t_ub_k = 512 / K_PP
cpu_layer_thread_s = ((t_ub_k - GPU_PP_UBATCH[1]) * K_THREADS / K_NCMOE, (t_ub_k - GPU_PP_UBATCH[0]) * K_THREADS / K_NCMOE)

out = {"version": 2,
       "inputs": {"exp_layer_MiB": round(exp_layer / MiB, 1), "expert_MiB": round(exp_layer / n_exp / MiB, 3),
                  "dense_gpu_MiB": round(dense_gpu / MiB), "cpu_mapped_GiB": role["token_embd"],
                  "kv_KiB_per_token": kv_tok / 1024, "indexer_KiB_per_token_upper": idx_tok / 1024, "rs_MiB": round(rs / MiB, 1),
                  "gpu_free_MiB": GPU_FREE // MiB, "mem_available_GiB": round(MEM_AVAIL / GiB, 2), "colab_threads": COLAB_THREADS},
       "k0001_calibration": {
           "measured": {"tg128_tps": K_TG, "pp512_tps": K_PP, "peak_vram_MiB": K_VRAM / MiB, "peak_rss_MiB": K_RSS / MiB,
                        "ncmoe": K_NCMOE, "n_threads": K_THREADS, "repack": True, "ctx_max": K_CTX},
           "weights_on_gpu_MiB": round(k_weights / MiB), "cache_MiB_at_ctx_max": round(cache_bytes(K_CTX) / MiB),
           "implied_compute_MiB": [round(c / MiB) for c in k_compute],
           "v1_vram_prediction_MiB_excl_context": [round(v / MiB) for v in v1_pred],
           "compute_range_used_MiB": [round(c / MiB) for c in COMPUTE],
           "cpu_bytes_per_token_MiB": round(kc / MiB, 1), "gpu_bytes_per_token_MiB": round(kg / MiB),
           "implied_cpu_ms_per_token": [round(t * 1e3, 1) for t in t_cpu_k],
           "cpu_rate_per_thread_GBps": [round(r / 1e9, 1) for r in CPU_RATE_1T], "thread_scaling": THREAD_SCALING,
           "repack_on_cpu_s_per_layer_per_thread_ub512": [round(s, 3) for s in cpu_layer_thread_s],
           "rss_anon_lower_bound_MiB_repacked_experts": round(K_NCMOE * exp_layer / MiB),
           "rss_rest_upper_bound_MiB": round((K_RSS - K_NCMOE * exp_layer) / MiB)},
       "by_ctx": {}}

for ctx in (8192, 32768):
    cache = cache_bytes(ctx)
    rows = []
    for n_gpu in range(14, 27):
        n_cpu = n_layer - n_gpu
        vram = [dense_gpu + n_gpu * exp_layer + cache + c for c in COMPUTE]
        host = [n_cpu * exp_layer + a + t for a, t in zip(HOST_ANON, HOST_TOUCHED)]
        gpu_bytes, cpu_bytes = per_token_bytes(n_cpu)
        # (optimistic, pessimistic): fast GPU, fast CPU, small sync / slow GPU, slow CPU, big sync
        t_tok = [gpu_bytes / GPU_BW[i] + cpu_bytes / (CPU_RATE_1T[i] * COLAB_THREADS) + n_cpu * SYNC_PER_CPU_LAYER[1 - i] for i in (1, 0)]
        t_ub_off = [n_cpu * exp_layer / H2D_PAGEABLE[i] + GPU_PP_UBATCH[1 - i] for i in (1, 0)]
        t_ub_on = [n_cpu * cpu_layer_thread_s[1 - i] / COLAB_THREADS + GPU_PP_UBATCH[1 - i] for i in (1, 0)]
        rows.append({"ncmoe": n_cpu, "n_gpu_exp_layers": n_gpu,
                     "vram_MiB": [round(v / MiB) for v in vram],
                     "vram_ok_with_1GiB_margin": [v <= GPU_FREE - FIT_MARGIN for v in vram],
                     "vram_ok_no_margin": [v <= GPU_FREE for v in vram],
                     "cpu_experts_GiB": round(n_cpu * exp_layer / GiB, 2),
                     "host_working_set_GiB": [round(h / GiB, 2) for h in host],
                     "host_headroom_GiB": [round((MEM_AVAIL - h) / GiB, 2) for h in host],
                     "anon_GiB_repack_on": [round((n_cpu * exp_layer + a) / GiB, 2) for a in HOST_ANON],
                     "anon_GiB_repack_off": [round(a / GiB, 2) for a in HOST_ANON],
                     "tg_tps_E": [round(1 / t, 1) for t in t_tok],
                     "pp512_tps_E_repack_off_offload": [round(512 / t) for t in t_ub_off],
                     "pp512_tps_E_repack_on_cpu": [round(512 / t) for t in t_ub_on]})
    out["by_ctx"][ctx] = {"cache_MiB": round(cache / MiB), "rows": rows}
print(json.dumps(out, indent=1))
