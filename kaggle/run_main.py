# InferenceLab Kaggle runner (packed by tools/kaggle_pack.py; CONFIG and FILES are injected above).
# Stages are bounded; every stage records its status so a partial run still yields results.
import base64
import glob
import json
import os
import shlex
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
T0 = time.time()
MANIFEST = {"config": CONFIG, "git_rev": globals().get("GIT_REV"), "stages": {},  # noqa: F821
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def save():
    (W / "manifest.json").write_text(json.dumps(MANIFEST, indent=2))


def budget(cap_s, reserve_s=0):
    """Timeout for the next command: capped by what is left of max_run_min (bounds GPU-quota use),
    minus reserve_s kept for later stages (the bench leaves time for perplexity)."""
    left = CONFIG.get("max_run_min", 10**6) * 60 - (time.time() - T0) - reserve_s  # noqa: F821
    if left < 120:
        raise RuntimeError("max_run_min budget exhausted; stage skipped")
    return int(min(cap_s, left))


def sh(cmd, log=None, timeout=None, env=None):
    # own process group, so a timeout kills the whole tree (e.g. llama-bench under the runner), freeing the GPUs
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=env, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        out, _ = p.communicate()
        if log:
            with open(log, "a") as lf:
                lf.write(f"$ {cmd}\n{out}\n[killed after {timeout}s timeout]\n")
        raise
    if log:
        with open(log, "a") as lf:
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
    sh(f"IL_OUT={W} python {SRC}/tools/hw_probe.py > /dev/null", log=W / "probe.log", timeout=budget(300))
    return json.loads((W / "probe.json").read_text())["gpu"].get("devices")


@stage("comm_bench")
def comm():
    sh(f"python {SRC}/tools/gpu_comm_bench.py --out {W}/comm.json", log=W / "comm.log", timeout=budget(300))
    return json.loads((W / "comm.json").read_text()).get("peer_access")


@stage("llama_binaries")
def binaries():
    # Fail fast (before the ~30 GiB download) if the attached build is the wrong rev or can't load here.
    tars = sorted(glob.glob("/kaggle/input/**/llamacpp-sm75-*.tar.gz", recursive=True))
    dst = Path("/tmp/il/llama")
    if not tars:
        raise RuntimeError("no prebuilt llama.cpp found in /kaggle/input; push the build kernel first and attach it")
    dst.mkdir(parents=True, exist_ok=True)
    sh(f"tar -xzf {tars[-1]} -C {dst}", timeout=budget(300))
    info = json.loads(next(dst.rglob("build-info.json")).read_text())
    want = CONFIG.get("llama_rev")  # noqa: F821
    if want and info.get("rev") != want:
        raise RuntimeError(f"attached build is rev {info.get('rev')}, config wants {want}")
    _, ldd = sh(f"ldd {dst}/bin/llama-bench", timeout=budget(60))
    missing = [l.strip() for l in ldd.splitlines() if "not found" in l]
    if missing:
        raise RuntimeError(f"llama-bench has unresolved libraries on this image: {missing}")
    rc, out = sh(f"{dst}/bin/llama-bench --version 2>&1", timeout=budget(120))
    if rc != 0:
        raise RuntimeError(f"llama-bench --version failed (rc {rc})")
    return {"tarball": tars[-1], "mount_dir": str(Path(tars[-1]).parent), "build_info": info,
            "ldd": ldd.strip().splitlines(), "version": out.strip()[-600:]}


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
    rev = m["revision"]  # pinned full commit sha
    t = time.time()
    # subprocess + timeout: a stalled transfer must not run past the GPU-time budget
    code = (f"from huggingface_hub import snapshot_download; snapshot_download({m['repo']!r}, revision={rev!r}, "
            f"allow_patterns={m['allow_patterns']!r}, local_dir={str(local)!r})")
    rc, out = sh(f"{sys.executable} -c {shlex.quote(code)}", log=W / "download.log",
                 timeout=budget(CONFIG["download_timeout_s"]))  # noqa: F821
    if rc != 0:
        raise RuntimeError(f"snapshot_download failed (rc {rc}): {out[-800:]}")
    files = sorted(str(p) for p in local.rglob("*.gguf"))
    size = sum(os.path.getsize(f) for f in files)
    dt = time.time() - t
    expect = m.get("expect_bytes", {})
    bad = {Path(f).name: os.path.getsize(f) for f in files if Path(f).name in expect and os.path.getsize(f) != expect[Path(f).name]}
    if bad or (expect and len(files) != len(expect)):
        raise RuntimeError(f"model files differ from config expect_bytes: got {[Path(f).name for f in files]}, size mismatches {bad}")
    first = [f for f in files if "00001-of" in f or "-of-" not in f][0]
    return {"repo": m["repo"], "revision": rev, "path": first, "files": files, "GiB": round(size / 2**30, 2),
            "download_s": round(dt, 1), "MBps": round(size / dt / 1e6, 1), "disk": d, "disk_free_before_gib": round(free, 1)}


EXP_CMDS = []  # experiment commands for metadata.json (METHODOLOGY "Experiment record")


@stage("smoke")
def smoke(binp, model):
    prompt = "Question: What is 17 * 23? Answer with just the number.\nAnswer:"
    base = f"{binp}/llama-completion -m {model} -ngl 99 -sm layer -fa on -n 48 --temp 0 --seed 42 -no-cnv -p '{prompt}'"
    EXP_CMDS.append(base)
    rc, out = sh(base + " 2>&1", log=W / "smoke.log", timeout=budget(900))
    return {"rc": rc, "contains_391": "391" in out, "tail": out[-1500:]}


@stage("bench")
def bench(binp, model):
    suite = json.loads((SRC / "benchmarks" / "suites" / f"{CONFIG['suite']}.json").read_text())  # noqa: F821
    EXP_CMDS.extend(" ".join([f"{binp}/llama-bench", "-m", model, "-o", "json", *suite.get("common", []), *c["args"]])
                    for c in suite["configs"])
    # --abba: forward/reversed config order rounds (METHODOLOGY "Run order and power caps", 70 W T4)
    runner = (f"python {SRC}/benchmarks/run_llama_bench.py --bin {binp} --model {model} "
              f"--suite {SRC}/benchmarks/suites/{CONFIG['suite']}.json --out {W}/bench "  # noqa: F821
              f"--timeout {CONFIG['bench_config_timeout_s']} --abba {CONFIG.get('bench_abba', 1)}")  # noqa: F821
    EXP_CMDS.append(runner)
    sh(runner, log=W / "bench.log",
       timeout=budget(CONFIG["bench_timeout_s"], reserve_s=CONFIG.get("ppl_reserve_s", 0)))  # noqa: F821
    return json.loads((W / "bench" / "summary.json").read_text())


@stage("perplexity")
def perplexity(binp, model):
    from huggingface_hub import hf_hub_download
    ds = CONFIG["ppl_dataset"]  # noqa: F821
    z = hf_hub_download(ds["repo"], ds["file"], repo_type="dataset", revision=ds["revision"], local_dir="/tmp/il/data")
    sh(f"cd /tmp/il/data && unzip -o -q {z}", timeout=budget(120))
    txt = next(Path("/tmp/il/data").rglob("wiki.test.raw"))
    res = {}
    for sm in CONFIG["ppl_split_modes"]:  # noqa: F821
        cmd = f"{binp}/llama-perplexity -m {model} -f {txt} -c 512 --chunks {CONFIG['ppl_chunks']} -ngl 99 -fa on -sm {sm}"  # noqa: F821
        EXP_CMDS.append(cmd)
        try:  # one split mode failing (timeout/OOM) must not drop the others
            rc, out = sh(cmd + " 2>&1", log=W / f"ppl-{sm}.log", timeout=budget(1200))
        except (subprocess.TimeoutExpired, RuntimeError) as e:
            res[sm] = {"rc": None, "final": None, "status": f"timeout/budget: {e}"}
            continue
        final = [l for l in out.splitlines() if "Final estimate" in l]
        res[sm] = {"rc": rc, "final": final[-1] if final else None}
    return res


def write_metadata(b, m):
    # Shared experiment record (benchmarks/METHODOLOGY.md); copied to results/kaggle/experiments/<id>/ after fetch.
    bi, mo = (b or {}).get("build_info", {}), CONFIG["model"]  # noqa: F821
    files = (m or {}).get("files") or []
    meta = {"id": CONFIG["id"], "platform_profile": CONFIG["platform_profile"], "hypothesis": CONFIG["hypothesis"],  # noqa: F821
            "date": MANIFEST["started"], "git_rev": globals().get("GIT_REV"),
            "backend": {"name": "llama.cpp", "rev": bi.get("rev"), "build_flags": bi.get("cmake_flags"),
                        "nvcc": bi.get("nvcc"), "nccl_library": bi.get("nccl_library")},
            "model": {"repo": mo["repo"], "revision": (m or {}).get("revision") or mo["revision"],
                      "file": Path(files[0]).name if files else None, "quant": mo["quant"]},
            "commands": EXP_CMDS, "context": CONFIG["context"], "sampling": CONFIG["sampling"],  # noqa: F821
            "reps": CONFIG["reps"], "baseline_ref": CONFIG["baseline_ref"], "changed": CONFIG["changed"]}  # noqa: F821
    (W / "metadata.json").write_text(json.dumps(meta, indent=2))


probe()
comm()
b = binaries()
m = download() if b else None
if b and m:
    binp = "/tmp/il/llama/bin"
    smoke(binp, m["path"])
    bench(binp, m["path"])
    perplexity(binp, m["path"])
try:
    write_metadata(b, m)
except Exception as e:  # noqa: BLE001  (never lose the final manifest over the record file)
    MANIFEST["metadata_error"] = str(e)
MANIFEST["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print(json.dumps({k: v["status"] for k, v in MANIFEST["stages"].items()}, indent=2))
