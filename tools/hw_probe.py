"""Runtime probe (Colab / Kaggle / desktop): environment, hardware and llama.cpp build state.

Run on the target machine: `python tools/hw_probe.py`.
Writes JSON to $IL_OUT/probe.json (default /content/inferencelab, or /kaggle/working/il on Kaggle).
Bounded: no benchmark here takes more than a few seconds.
"""
import json
import os
import platform
import shutil
import socket
import subprocess
import time
from pathlib import Path

ON_KAGGLE = Path("/kaggle").exists()
OUT = Path(os.environ.get("IL_OUT", "/kaggle/working/il" if ON_KAGGLE else "/content/inferencelab"))
LLAMA = Path(os.environ.get("IL_LLAMA", "/kaggle/tmp/llama.cpp" if ON_KAGGLE else "/content/llama.cpp"))


def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def cpu_info():
    flags = set()
    model = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name") and not model:
            model = line.split(":", 1)[1].strip()
        if line.startswith("flags") and not flags:
            flags = set(line.split(":", 1)[1].split())
    wanted = ["sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl",
              "avx512_vnni", "avx512_bf16", "avx_vnni", "amx_tile"]
    return {
        "model": model,
        "logical_cpus": os.cpu_count(),
        "isa": {f: f in flags for f in wanted},
        "lscpu": sh("lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA|L1d|L2|L3|MHz'"),
    }


def mem_info():
    m = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "HugePages_Total"):
            m[k] = v.strip()
    m["cgroup_limit"] = sh("cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes")
    return m


def cpu_membw():
    """Rough single-process memory copy bandwidth with numpy (bounded ~2 s)."""
    try:
        import numpy as np
        a = np.ones(256 * 1024 * 1024 // 8)  # 256 MiB
        b = np.empty_like(a)
        np.copyto(b, a)
        t = time.perf_counter(); n = 0
        while time.perf_counter() - t < 1.5:
            np.copyto(b, a); n += 1
        dt = time.perf_counter() - t
        return {"copy_GBps": round(2 * a.nbytes * n / dt / 1e9, 2), "note": "read+write bytes, numpy copyto, 1 thread"}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def gpu_info():
    g = {"nvidia_smi": sh("nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version,power.limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.max,pcie.link.width.max --format=csv")}
    try:
        import torch
        g["torch"] = torch.__version__
        g["torch_cuda"] = torch.version.cuda
        g["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            g.update(name=p.name, cc=f"{p.major}.{p.minor}", vram_bytes=p.total_memory,
                     sm_count=p.multi_processor_count, bf16_supported=torch.cuda.is_bf16_supported())
            n = torch.cuda.device_count()
            g["device_count"] = n
            g["devices"] = [{"name": torch.cuda.get_device_properties(i).name,
                             "vram_bytes": torch.cuda.get_device_properties(i).total_memory} for i in range(n)]
            g["peer_access"] = {f"{i}->{j}": torch.cuda.can_device_access_peer(i, j)
                                for i in range(n) for j in range(n) if i != j}
            g["topology"] = sh("nvidia-smi topo -m")
            g["bench"] = gpu_bench(torch)
    except Exception as e:  # noqa: BLE001
        g["torch_error"] = str(e)
    return g


def gpu_bench(torch):
    """Bounded GPU microbenchmarks: D2D bandwidth, H2D/D2H (pinned + pageable), FP16 GEMM."""
    res = {}
    dev = torch.device("cuda")
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731

    def timed(fn, iters):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s, e = ev(), ev()
        s.record()
        for _ in range(iters):
            fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / 1e3 / iters

    n = 512 * 1024 * 1024  # 512 MiB
    a = torch.empty(n, dtype=torch.uint8, device=dev); b = torch.empty_like(a)
    t = timed(lambda: b.copy_(a), 20)
    res["d2d_GBps"] = round(2 * n / t / 1e9, 1)  # read + write
    for pinned in (True, False):
        h = torch.empty(n // 2, dtype=torch.uint8, pin_memory=pinned)
        d = torch.empty(n // 2, dtype=torch.uint8, device=dev)
        tag = "pinned" if pinned else "pageable"
        res[f"h2d_{tag}_GBps"] = round(n / 2 / timed(lambda: d.copy_(h, non_blocking=pinned), 10) / 1e9, 2)
        res[f"d2h_{tag}_GBps"] = round(n / 2 / timed(lambda: h.copy_(d, non_blocking=pinned), 10) / 1e9, 2)
        del h, d
    del a, b
    for m in (4096,):
        x = torch.randn(m, m, device=dev, dtype=torch.float16); y = torch.randn_like(x)
        t = timed(lambda: x @ y, 50)
        res[f"fp16_gemm_{m}_TFLOPS"] = round(2 * m**3 / t / 1e12, 2)
    # GEMV (decode-like, memory bound): 8192x8192 fp16 weight * vector
    w = torch.randn(8192, 8192, device=dev, dtype=torch.float16); v = torch.randn(8192, 1, device=dev, dtype=torch.float16)
    t = timed(lambda: w @ v, 100)
    res["fp16_gemv_8192_effective_GBps"] = round(w.numel() * 2 / t / 1e9, 1)
    torch.cuda.empty_cache()
    return res


def toolchain():
    return {k: sh(v) for k, v in {
        "nvcc": "command -v nvcc && nvcc --version | tail -2 || ls -d /usr/local/cuda*",
        "cmake": "cmake --version | head -1",
        "gcc": "gcc --version | head -1",
        "python": "python3 --version",
        "triton": "python3 -c 'import triton;print(triton.__version__)'",
        "disk": "df -h / /content /kaggle/working /kaggle/tmp /tmp 2>/dev/null",
        "ccache": "command -v ccache || echo none",
    }.items()}


def llama_state():
    if not LLAMA.exists():
        return {"exists": False}
    b = LLAMA / "build"
    cache = b / "CMakeCache.txt"
    cfg = {}
    if cache.exists():
        for line in cache.read_text(errors="ignore").splitlines():
            for key in ("GGML_CUDA:", "CMAKE_CUDA_ARCHITECTURES:", "CMAKE_BUILD_TYPE:", "CMAKE_CUDA_COMPILER:", "GGML_NATIVE:", "CMAKE_CUDA_COMPILER_VERSION"):
                if line.startswith(key):
                    cfg[key.rstrip(":")] = line.split("=", 1)[-1]
    bins = sorted(p.name for p in (b / "bin").glob("*")) if (b / "bin").exists() else []
    return {
        "exists": True,
        "rev": sh(f"git -C {LLAMA} log -1 --format='%h %cd %s' --date=short"),
        "dirty": sh(f"git -C {LLAMA} status --short | head -5"),
        "cmake_cache": cfg,
        "object_files": sh(f"find {b} -name '*.o' | wc -l") if b.exists() else "0",
        "bin": bins,
        "build_size": sh(f"du -sh {b} 2>/dev/null | cut -f1"),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
        "platform": "kaggle" if ON_KAGGLE else ("colab" if any(k.startswith("COLAB_") for k in os.environ) else "other"),
        "nvidia_smi_present": shutil.which("nvidia-smi") is not None,
        "kernel": platform.release(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cpu": cpu_info(),
        "mem": mem_info(),
        "cpu_membw": cpu_membw(),
        "gpu": gpu_info(),
        "toolchain": toolchain(),
        "llama_cpp": llama_state(),
        "models_cache": sh("du -sh ~/.cache/huggingface 2>/dev/null; ls /kaggle/input 2>/dev/null | head"),
    }
    (OUT / "probe.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
