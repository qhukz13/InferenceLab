# InferenceLab Kaggle CPU-only toolchain probe (KAG-01a c). Runs with enable_gpu=false, so it
# uses no GPU quota. Question: can the CPU kernel image build llama.cpp for CUDA sm_75?
# Checks nvcc / CUDA headers+libs / libcuda stub / NCCL, compiles+links a tiny sm_75 program
# (no GPU needed), and runs a llama.cpp cmake *configure* (no build) at the pinned rev.
# Never prints env values except a whitelist (Kaggle injects secret tokens as env vars).
# CONFIG is injected by tools/kaggle_pack.py.
import json
import os
import subprocess
import time
from pathlib import Path

W = Path("/kaggle/working")
W.mkdir(parents=True, exist_ok=True)
REV = CONFIG["llama_rev"]  # noqa: F821
R = {"kind": "kaggle-cpu-toolchain-probe", "llama_rev": REV,
     "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}}
FIND = "find / -xdev \\( -path /proc -o -path /sys -o -path /kaggle/input \\) -prune -o"


def sh(cmd, timeout=300):
    t = time.time()
    try:
        p = subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout)
        r = {"rc": p.returncode, "out": (p.stdout + p.stderr)[-6000:]}
    except subprocess.TimeoutExpired:
        r = {"rc": None, "out": "timeout"}
    r["s"] = round(time.time() - t, 1)
    print(f"$ {cmd}\n{r['out']}\n[rc={r['rc']} {r['s']}s]\n", flush=True)
    return r


def save():
    (W / "probe-cpu.json").write_text(json.dumps(R, indent=2))


CHECKS = {
    "os": "head -4 /etc/os-release; uname -r",
    "cpu": "nproc; lscpu | grep -E '^(Model name|CPU\\(s\\)|Thread)'; "
           "grep -o -w -E 'avx2|fma|f16c|avx512f' /proc/cpuinfo | sort | uniq -c",
    "mem": "free -g",
    "disk": "df -h / /tmp /kaggle/working /kaggle/tmp 2>&1",
    "nvidia_smi": "nvidia-smi -L 2>&1 | head -3",
    "cuda_dirs": "command -v nvcc; ls -ld /usr/local/cuda* /usr/lib/cuda /usr/local/nvidia 2>&1",
    "nvcc_version": "nvcc --version 2>&1 || /usr/local/cuda/bin/nvcc --version 2>&1",
    "nvcc_find": f"{FIND} -type f -name nvcc -print 2>/dev/null | head",
    "headers": f"{FIND} -type f \\( -name cuda_runtime.h -o -name cublas_v2.h -o -name nccl.h \\) -print 2>/dev/null | head -20",
    "libs": f"{FIND} \\( -name 'libcudart.so*' -o -name 'libcublas.so*' -o -name 'libcublasLt.so*' -o -name 'libcuda.so*' "
            f"-o -name 'libnccl.so*' -o -name 'libcudart_static.a' -o -name 'libcublas_static.a' \\) -print 2>/dev/null | head -40",
    "pip_cuda": "pip list 2>/dev/null | grep -i -E 'nvidia|torch|cuda|nccl'",
    "torch": "python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())' 2>&1 | tail -1",
    "toolchain": "gcc --version | head -1; g++ --version | head -1; cmake --version | head -1; git --version; "
                 "ninja --version 2>&1; ccache --version 2>&1 | head -1",
    "apt_nvidia_repo": "grep -rh -i -E 'nvidia|cuda' /etc/apt/sources.list /etc/apt/sources.list.d 2>&1 | head",
    "apt_cuda_pkgs": "apt-cache policy cuda-nvcc-13-0 cuda-toolkit-13-0 cuda-nvcc-12-8 libnccl-dev 2>&1 | head -40",
    "pip_index_nvcc": "timeout 60 pip index versions nvidia-cuda-nvcc 2>&1 | head -2; "
                      "timeout 60 pip index versions nvidia-cuda-nvcc-cu12 2>&1 | head -2",
}
for name, cmd in CHECKS.items():
    R["checks"][name] = sh(cmd)
    save()

ENV_VALUES = ["PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "CUDA_HOME", "CUDA_PATH", "CUDA_VERSION",
              "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "NCCL_ROOT", "KAGGLE_KERNEL_RUN_TYPE",
              "KAGGLE_DOCKER_IMAGE", "GIT_COMMIT", "BUILD_DATE"]
R["env"] = {k: os.environ.get(k) for k in ENV_VALUES}
R["env_names"] = sorted(os.environ)  # names only, never values
save()

# sm_75 compile + link test (no GPU needed). Links cudart, cublas and the libcuda stub like ggml-cuda does.
nvcc = next((p for p in ("nvcc", "/usr/local/cuda/bin/nvcc") if sh(f"command -v {p}")["rc"] == 0), None)
if nvcc:
    Path("/tmp/il_t.cu").write_text(
        "#include <cstdio>\n#include <cuda.h>\n#include <cublas_v2.h>\n"
        "__global__ void k(float *x) { x[threadIdx.x] *= 2.f; }\n"
        "int main() { cublasHandle_t h; int n = 0; cuInit(0); cuDeviceGetCount(&n);\n"
        "  printf(\"cublasCreate=%d devices=%d\\n\", (int) cublasCreate(&h), n); k<<<1, 32>>>(nullptr); return 0; }\n")
    R["sm75_compile"] = sh(f"{nvcc} -arch=sm_75 -o /tmp/il_t /tmp/il_t.cu -lcublas "
                           f"-L/usr/local/cuda/lib64/stubs -lcuda 2>&1 && cuobjdump --list-elf /tmp/il_t && ldd /tmp/il_t")
else:
    R["sm75_compile"] = {"rc": None, "out": "skipped: no nvcc"}
save()

# llama.cpp cmake configure only (no compile): does CMake find the CUDA toolkit, cuda_driver and NCCL here?
T = Path("/tmp/il/llama.cpp")
T.mkdir(parents=True, exist_ok=True)
R["llama_fetch"] = sh(f"cd {T} && git init -q && git remote add origin https://github.com/ggml-org/llama.cpp "
                      f"&& git fetch -q --depth 1 origin {REV} && git checkout -q FETCH_HEAD && git log -1 --format='%H %cI %s'")
flags = ["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
         "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF"]
if R["llama_fetch"]["rc"] == 0:
    log = W / "cmake-configure-cpu.log"
    cfg = sh(f"cd {T} && PATH=/usr/local/cuda/bin:$PATH cmake -B build {' '.join(flags)} > {log} 2>&1", timeout=600)
    full = log.read_text(errors="replace") if log.exists() else ""
    R["llama_configure"] = {"rc": cfg["rc"], "s": cfg["s"], "flags": flags,
                            "key_lines": [l for l in full.splitlines()
                                          if any(s in l for s in ("CUDA", "NCCL", "nvcc", "Error", "error", "Warning"))][-40:]}
    R["llama_cmake_cache"] = sh(f"grep -E '^(CMAKE_CUDA_COMPILER|CUDAToolkit_|CUDA_cuda_driver_LIBRARY|NCCL_)' {T}/build/CMakeCache.txt")
R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print(json.dumps({k: (v.get("rc") if isinstance(v, dict) else v) for k, v in R.items() if k not in ("checks", "env_names")}, indent=2))
