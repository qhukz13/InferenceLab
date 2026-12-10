# InferenceLab Kaggle build kernel: compile llama.cpp (CUDA sm_75) once at a pinned
# revision and save the binaries as this notebook's output, for attachment to run kernels
# via kernel_sources. CONFIG is injected by tools/kaggle_pack.py.
import json
import os
import subprocess
import time
from pathlib import Path

REV = CONFIG["llama_rev"]  # noqa: F821
W = Path("/kaggle/working")
T = Path("/tmp/il/llama.cpp")
os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]


def sh(cmd):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


t0 = time.time()
T.mkdir(parents=True, exist_ok=True)
sh(f"cd {T} && git init -q && (git remote add origin https://github.com/ggml-org/llama.cpp || true) "
   f"&& git fetch -q --depth 1 origin {REV} && git checkout -q FETCH_HEAD")
nvcc = subprocess.run("nvcc --version | tail -2", shell=True, capture_output=True, text=True).stdout.strip()
flags = ["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release",
         "-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON",
         "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF"]
sh(f"cd {T} && cmake -B build {' '.join(flags)} > {W}/cmake-configure.log 2>&1")
targets = "llama-bench llama-completion llama-cli llama-perplexity llama-server llama-gguf-split llama-fit-params"
t1 = time.time()
sh(f"cd {T} && cmake --build build -j{os.cpu_count()} --target {targets} > {W}/build.log 2>&1")
info = {"rev": REV, "nvcc": nvcc, "cmake_flags": flags, "targets": targets.split(),
        "build_s": round(time.time() - t1, 1), "total_s": round(time.time() - t0, 1), "cpus": os.cpu_count()}
(T / "build" / "build-info.json").write_text(json.dumps(info, indent=2))
sh(f"cd {T}/build && tar -czf {W}/llamacpp-sm75-{REV[:10]}.tar.gz bin build-info.json")
(W / "build-info.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
