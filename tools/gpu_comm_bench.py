"""Inter-GPU communication benchmark (bounded, ~30 s on 2x T4).

Measures, for each ordered GPU pair, peer copy time over a size sweep
(4 KiB .. 256 MiB) with and without peer access, plus host-staged copies.
Small sizes matter for layer split (one hidden state per token per boundary);
large sizes matter for row/tensor split during prefill.

Usage: python tools/gpu_comm_bench.py [--out results.json]
"""
import argparse
import json
import time

import torch

SIZES = [4 << 10, 32 << 10, 256 << 10, 2 << 20, 16 << 20, 64 << 20, 256 << 20]


def sync(*tensors):
    # only CUDA devices: one side of a host-staged copy is a pinned CPU tensor
    # (synchronize(cpu) raised "Expected a cuda device" in EXP-K0001)
    for d in {t.device for t in tensors if t.is_cuda}:
        torch.cuda.synchronize(d)


def time_copy(dst, src, iters):
    for _ in range(5):
        dst.copy_(src, non_blocking=True)
    sync(src, dst)
    t = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src, non_blocking=True)
    sync(src, dst)
    return (time.perf_counter() - t) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    n = torch.cuda.device_count()
    res = {"device_count": n, "torch": torch.__version__,
           "devices": [torch.cuda.get_device_name(i) for i in range(n)],
           "peer_access": {}, "pairs": []}
    if n < 2:
        print("need >= 2 GPUs"); res["error"] = "single GPU"
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            res["peer_access"][f"{i}->{j}"] = torch.cuda.can_device_access_peer(i, j)
            rows = []
            for sz in SIZES:
                src = torch.empty(sz, dtype=torch.uint8, device=f"cuda:{i}")
                dst = torch.empty(sz, dtype=torch.uint8, device=f"cuda:{j}")
                iters = 200 if sz <= (2 << 20) else 30
                t_p2p = time_copy(dst, src, iters)
                # host-staged: GPU i -> pinned host -> GPU j
                h = torch.empty(sz, dtype=torch.uint8, pin_memory=True)
                t_d2h = time_copy(h, src, iters)
                t_h2d = time_copy(dst, h, iters)
                # "p2p" = direct device-to-device copy; without peer access the driver stages it through the host
                rows.append({"bytes": sz, "p2p_us": round(t_p2p * 1e6, 1),
                             "p2p_GBps": round(sz / t_p2p / 1e9, 2),
                             "host_staged_us": round((t_d2h + t_h2d) * 1e6, 1),
                             "host_staged_GBps": round(sz / (t_d2h + t_h2d) / 1e9, 2)})
                del src, dst, h
            res["pairs"].append({"src": i, "dst": j, "rows": rows})
            torch.cuda.empty_cache()
    # kernel-launch / sync floor for comparison
    x = torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(1000):
        x.add_(1)
    torch.cuda.synchronize()
    res["launch_floor_us"] = round((time.perf_counter() - t) / 1000 * 1e6, 2)
    txt = json.dumps(res, indent=2)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
