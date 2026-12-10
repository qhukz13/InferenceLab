# InferenceLab Kaggle build kernel: compile llama.cpp (CUDA sm_75) once at a pinned
# revision and save the binaries as this notebook's output, for attachment to run kernels
# via kernel_sources. CONFIG is injected by tools/kaggle_pack.py.
#
# Works on both Kaggle images:
# - GPU image (gcr.io/kaggle-gpu-images/python): CUDA 13.0.3 toolkit + NCCL are preinstalled.
# - CPU image (gcr.io/kaggle-images/python, no GPU quota): has no CUDA toolkit (verified:
#   results/kaggle/probe-cpu/), so CONFIG["cuda_apt"] installs the GPU image's exact package
#   versions from NVIDIA's apt repo. The binaries then link the same libcudart/libcublas/
#   libnccl SONAMEs and versions that the GPU image provides at run time.
import glob
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

REV = CONFIG["llama_rev"]  # noqa: F821
APT = CONFIG.get("cuda_apt")  # noqa: F821
W = Path("/kaggle/working")
T = Path("/tmp/il/llama.cpp")
os.environ["PATH"] = "/usr/local/cuda/bin:/usr/local/cuda-13.0/bin:" + os.environ["PATH"]


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check)


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


t0 = time.time()
info = {"rev": REV, "image": os.environ.get("KAGGLE_DOCKER_IMAGE"), "cpus": os.cpu_count(),
        "cpu_model": out("lscpu | sed -n 's/^Model name: *//p'"), "gpus": out("nvidia-smi -L 2>/dev/null")}
if shutil.which("nvcc"):
    info["toolkit_source"] = "image"
elif APT:
    # NVIDIA's official repo, same keyring step as the GPU image's CUDA base layers
    info["toolkit_source"] = "apt: " + " ".join(APT["packages"])
    deb = APT["keyring"].rsplit("/", 1)[1]
    sh(f"cd /tmp && curl -fsSLO {APT['keyring']} && dpkg -i {deb} > {W}/apt.log 2>&1")
    sh(f"apt-get update >> {W}/apt.log 2>&1")
    sh(f"apt-get install -y --no-install-recommends {' '.join(APT['packages'])} >> {W}/apt.log 2>&1")
    t_apt = time.time()
    info["apt_s"] = round(t_apt - t0, 1)
else:
    raise SystemExit("no nvcc in this image and no cuda_apt config: run on the GPU image or set cuda_apt")
cuda_root = next(p for p in ("/usr/local/cuda", "/usr/local/cuda-13.0") if os.path.exists(f"{p}/bin/nvcc"))
info["cuda_root"] = cuda_root
info["nvcc"] = out(f"{cuda_root}/bin/nvcc --version | tail -2")
info["cuda_pkgs"] = out("dpkg-query -W -f='${Package}=${Version}\\n' 2>/dev/null | grep -E '^(cuda-(nvcc|cudart|cccl|driver-dev|crt)|libcublas|libnccl|libnvvm)' | sort").splitlines()

sh(f"mkdir -p {T} && cd {T} && git init -q && (git remote add origin https://github.com/ggml-org/llama.cpp || true) "
   f"&& git fetch -q --depth 1 origin {REV} && git checkout -q FETCH_HEAD")
flags = ["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CUDA_COMPILER={cuda_root}/bin/nvcc", f"-DCUDAToolkit_ROOT={cuda_root}",
         "-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON",
         "-DGGML_CUDA_NCCL=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF"]
sh(f"cd {T} && cmake -B build {' '.join(flags)} > {W}/cmake-configure.log 2>&1")
cache = (T / "build" / "CMakeCache.txt").read_text()
nccl = [l.split("=", 1)[1] for l in cache.splitlines() if l.startswith("NCCL_LIBRARY:")]
info["nccl_library"] = nccl[0] if nccl and "NOTFOUND" not in nccl[0] else None  # None => internal AllReduce fallback
targets = "llama-bench llama-completion llama-cli llama-perplexity llama-server llama-gguf-split llama-fit-params"
t1 = time.time()
sh(f"cd {T} && cmake --build build -j{os.cpu_count()} --target {targets} > {W}/build.log 2>&1")
bench = T / "build" / "bin" / "llama-bench"
info.update({"cmake_flags": flags, "targets": targets.split(),
             "build_s": round(time.time() - t1, 1), "total_s": round(time.time() - t0, 1),
             # on the CPU image libcuda.so.1 is "not found" (driver lib, mounted only on GPU machines)
             "ldd_llama_bench": out(f"ldd {bench}").splitlines(),
             "cuda_elf_archs": sorted(set(out(f"{cuda_root}/bin/cuobjdump --list-elf {bench} | grep -o 'sm_[0-9]*'").split())),
             "binaries": {Path(p).name: os.path.getsize(p) for p in sorted(glob.glob(f"{T}/build/bin/llama-*"))}})
(T / "build" / "build-info.json").write_text(json.dumps(info, indent=2))
sh(f"cd {T}/build && tar -czf {W}/llamacpp-sm75-{REV[:10]}.tar.gz bin build-info.json")
(W / "build-info.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
