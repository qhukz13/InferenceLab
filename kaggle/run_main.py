# InferenceLab Kaggle runner (packed by tools/kaggle_pack.py; CONFIG and FILES are injected above).
# Stages are bounded; every stage records its status so a partial run still yields results.
import base64
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path("/kaggle/working/il")
SRC = Path("/tmp/il/src")
W.mkdir(parents=True, exist_ok=True)
SRC.mkdir(parents=True, exist_ok=True)
for rel, b64 in FILES.items():  # noqa: F821  (injected)
    p = SRC / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(base64.b64decode(b64))
MANIFEST = {"config": CONFIG, "stages": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # noqa: F821


def save():
    (W / "manifest.json").write_text(json.dumps(MANIFEST, indent=2))


def sh(cmd, log=None, timeout=None, env=None):
    print(f"$ {cmd}", flush=True)
    with open(log, "a") if log else open(os.devnull, "w") as lf:
        p = subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout, env=env)
        out = p.stdout + p.stderr
        if log:
            lf.write(f"$ {cmd}\n{out}\n")
    print(out[-3000:], flush=True)
    return p.returncode, out


def stage(name):
    def deco(fn):
        def run(*a, **k):
            t = time.time()
            print(f"\n######## {name}", flush=True)
            try:
                r = fn(*a, **k)
                MANIFEST["stages"][name] = {"status": "ok", "s": round(time.time() - t, 1), "result": r}
                return r
            except Exception as e:  # noqa: BLE001
                MANIFEST["stages"][name] = {"status": f"error: {e}", "s": round(time.time() - t, 1)}
                print(f"!! {name} failed: {e}", flush=True)
                return None
            finally:
                save()
        return run
    return deco


@stage("probe")
def probe():
    sh(f"IL_OUT={W} python {SRC}/tools/hw_probe.py > /dev/null", log=W / "probe.log")
    return json.loads((W / "probe.json").read_text())["gpu"].get("devices")


@stage("comm_bench")
def comm():
    sh(f"python {SRC}/tools/gpu_comm_bench.py --out {W}/comm.json", log=W / "comm.log", timeout=300)
    return json.loads((W / "comm.json").read_text()).get("peer_access")


@stage("llama_binaries")
def binaries():
    tars = sorted(glob.glob("/kaggle/input/**/llamacpp-sm75-*.tar.gz", recursive=True))
    dst = Path("/tmp/il/llama")
    if not tars:
        raise RuntimeError("no prebuilt llama.cpp found in /kaggle/input; push the build kernel first and attach it")
    dst.mkdir(parents=True, exist_ok=True)
    sh(f"tar -xzf {tars[-1]} -C {dst}")
    info = json.loads(next(dst.rglob("build-info.json")).read_text())
    rc, out = sh(f"{dst}/bin/llama-bench --version || true")
    return {"tarball": tars[-1], "build_info": info, "version": out.strip()[-300:]}


def pick_disk(need_gib):
    best = None
    for d in ("/kaggle/tmp", "/tmp", "/root"):
        if os.path.isdir(d):
            free = shutil.disk_usage(d).free / 2**30
            if free >= need_gib and (best is None or free > best[1]):
                best = (d, free)
    if not best:
        raise RuntimeError(f"no disk with {need_gib} GiB free outside /kaggle/working: "
                           + str({d: round(shutil.disk_usage(d).free / 2**30, 1) for d in ('/tmp', '/kaggle/working') if os.path.isdir(d)}))
    return best


@stage("download_model")
def download():
    m = CONFIG["model"]  # noqa: F821
    d, free = pick_disk(m["need_gib"])
    local = Path(d) / "il-models" / m["repo"].replace("/", "__")
    from huggingface_hub import HfApi, snapshot_download
    rev = HfApi().model_info(m["repo"], revision=m.get("revision")).sha
    t = time.time()
    snapshot_download(m["repo"], revision=rev, allow_patterns=m["allow_patterns"], local_dir=str(local))
    files = sorted(str(p) for p in local.rglob("*.gguf"))
    size = sum(os.path.getsize(f) for f in files)
    dt = time.time() - t
    first = [f for f in files if "00001-of" in f or "-of-" not in f][0]
    return {"repo": m["repo"], "revision": rev, "path": first, "files": files, "GiB": round(size / 2**30, 2),
            "download_s": round(dt, 1), "MBps": round(size / dt / 1e6, 1), "disk": d, "disk_free_before_gib": round(free, 1)}


@stage("smoke")
def smoke(binp, model):
    prompt = "Question: What is 17 * 23? Answer with just the number.\nAnswer:"
    base = f"{binp}/llama-completion -m {model} -ngl 99 -sm layer -fa on -n 48 --temp 0 --seed 42 -no-cnv -p '{prompt}'"
    rc, out = sh(base + " 2>&1", log=W / "smoke.log", timeout=900)
    return {"rc": rc, "contains_391": "391" in out, "tail": out[-1500:]}


@stage("bench")
def bench(binp, model):
    sh(f"python {SRC}/benchmarks/run_llama_bench.py --bin {binp} --model {model} "
       f"--suite {SRC}/benchmarks/suites/{CONFIG['suite']}.json --out {W}/bench", log=W / "bench.log", timeout=CONFIG["bench_timeout_s"])  # noqa: F821
    return json.loads((W / "bench" / "summary.json").read_text())


@stage("perplexity")
def perplexity(binp, model):
    from huggingface_hub import hf_hub_download
    z = hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset", local_dir="/tmp/il/data")
    sh(f"cd /tmp/il/data && unzip -o -q {z}")
    txt = next(Path("/tmp/il/data").rglob("wiki.test.raw"))
    res = {}
    for sm in CONFIG["ppl_split_modes"]:  # noqa: F821
        rc, out = sh(f"{binp}/llama-perplexity -m {model} -f {txt} -c 512 --chunks {CONFIG['ppl_chunks']} "  # noqa: F821
                     f"-ngl 99 -fa on -sm {sm} 2>&1", log=W / f"ppl-{sm}.log", timeout=1200)
        final = [l for l in out.splitlines() if "Final estimate" in l]
        res[sm] = {"rc": rc, "final": final[-1] if final else None}
    return res


probe()
comm()
b = binaries()
m = download() if b else None
if b and m:
    binp = "/tmp/il/llama/bin"
    smoke(binp, m["path"])
    bench(binp, m["path"])
    perplexity(binp, m["path"])
MANIFEST["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
save()
print(json.dumps({k: v["status"] for k, v in MANIFEST["stages"].items()}, indent=2))
