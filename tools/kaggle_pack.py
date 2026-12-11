"""Pack an InferenceLab Kaggle kernel into a pushable folder.

Kaggle script kernels are a single file, so the tools the run needs are embedded
(base64) and unpacked on the Kaggle machine. Output: build/kaggle/<kernel>/{main.py,kernel-metadata.json}

Usage: python tools/kaggle_pack.py {build|run} --user KAGGLE_USERNAME [--config kaggle/configs/X.json]
"""
import argparse
import base64
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMBED = ["tools/hw_probe.py", "tools/gpu_comm_bench.py", "benchmarks/run_llama_bench.py",
         "benchmarks/suites/multi-gpu-split.json", "benchmarks/suites/single-gpu-small.json"]
KERNELS = {
    "build": {"slug": "inferencelab-llamacpp-build", "main": "kaggle/build_main.py", "embed": False,
              "config": "kaggle/configs/build.json", "gpu": True},
    "run": {"slug": "inferencelab-run", "main": "kaggle/run_main.py", "embed": True,
            "config": "kaggle/configs/run-qwen4-35b-a3b-q4km.json", "gpu": True},
    # CPU-only (no GPU quota): toolchain probe for building sm_75 without a GPU
    "probe-cpu": {"slug": "inferencelab-cpu-toolchain-probe", "main": "kaggle/probe_cpu_main.py", "embed": False,
                  "config": "kaggle/configs/build.json", "gpu": False},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel", choices=KERNELS)
    ap.add_argument("--user", required=True)
    ap.add_argument("--config")
    a = ap.parse_args()
    k = KERNELS[a.kernel]
    cfg = json.loads((ROOT / (a.config or k["config"])).read_text())
    # a config may override the kernel's default accelerator (the build kernel can run CPU-only)
    gpu = {"gpu": True, "cpu": False}[cfg.get("accelerator", "gpu" if k["gpu"] else "cpu")] if a.kernel == "build" else k["gpu"]
    out = ROOT / "build" / "kaggle" / a.kernel
    out.mkdir(parents=True, exist_ok=True)
    git = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    rev = git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    # repr, not json.dumps: JSON null/true/false are not Python literals
    head = f"CONFIG = {cfg!r}\nGIT_REV = {rev!r}\n"
    if k["embed"]:
        files = {f: base64.b64encode((ROOT / f).read_bytes()).decode() for f in EMBED}
        head += f"FILES = {json.dumps(files)}\n"
    (out / "main.py").write_text(head + (ROOT / k["main"]).read_text())
    meta = {
        "id": f"{a.user}/{k['slug']}",
        "title": k["slug"],
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true" if gpu else "false",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4" if gpu else "",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [f"{a.user}/{KERNELS['build']['slug']}"] if a.kernel == "run" else [],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(out)


if __name__ == "__main__":
    main()
