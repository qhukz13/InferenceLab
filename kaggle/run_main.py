# InferenceLab Kaggle runner (packed by tools/kaggle_pack.py; CONFIG and FILES are injected above).
# Stages are bounded; every stage records its status so a partial run still yields results.
import base64
import csv
import ctypes
import datetime
import glob
import json
import os
import re
import resource
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

W = Path(os.environ.get("IL_W", "/kaggle/working/il"))  # override only for local harness tests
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


def left_s():
    return CONFIG.get("max_run_min", 10**6) * 60 - (time.time() - T0)  # noqa: F821


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def budget(cap_s, reserve_s=0):
    """Timeout for the next command: capped by what is left of max_run_min (bounds GPU-quota use),
    minus reserve_s kept for later stages (the bench leaves time for perplexity)."""
    left = left_s() - reserve_s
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
    # the driver's own P2P view (EXP-K0001: torch saw no peer access although the 2026-12-10 session had it)
    for c in ("nvidia-smi topo -m", "nvidia-smi topo -p2p r", "nvidia-smi topo -p2p w"):
        try:
            sh(c, log=W / "comm.log", timeout=budget(60))
        except Exception as e:  # noqa: BLE001
            print(f"!! {c}: {e}", flush=True)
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


def ppl_text():
    hits = list(Path("/tmp/il/data").rglob("wiki.test.raw")) if Path("/tmp/il/data").is_dir() else []
    if hits:
        return hits[0]
    from huggingface_hub import hf_hub_download
    ds = CONFIG["ppl_dataset"]  # noqa: F821
    z = hf_hub_download(ds["repo"], ds["file"], repo_type="dataset", revision=ds["revision"], local_dir="/tmp/il/data")
    sh(f"cd /tmp/il/data && unzip -o -q {z}", timeout=budget(120))
    return next(Path("/tmp/il/data").rglob("wiki.test.raw"))


@stage("perplexity")
def perplexity(binp, model):
    txt = ppl_text()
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


# ---------- page-cache diagnostics (EXP-K0002: config "steps") ----------
# Each step is one separate llama process. Between steps the model files can be evicted from the
# page cache (posix_fadvise DONTNEED on our own files only; no global drop_caches on shared hosts).
# Evidence per step: PLE-range and per-file page-cache residency (mincore) before/after, the
# process tree's rusage (major faults, block reads, CPU time), and a 1 s /proc sampler (host.csv).
_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
PAGE = os.sysconf("SC_PAGE_SIZE")


def resident(path, off=0, length=None):
    """(resident pages, pages) of the page cache for bytes [off, off + length) of a file (mincore)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        length = size - off if length is None else min(length, size - off)
        start = off // PAGE * PAGE
        ln = off + length - start
        if ln <= 0:
            return 0, 0
        addr = _libc.mmap(None, ln, 1, 1, fd, start)  # PROT_READ, MAP_SHARED
        if addr is None or addr == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap failed")
        try:
            n = (ln + PAGE - 1) // PAGE
            vec = (ctypes.c_ubyte * n)()
            if _libc.mincore(addr, ln, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            return n - bytes(vec).count(0), n
        finally:
            _libc.munmap(addr, ln)
    finally:
        os.close(fd)


MEMINFO_KEYS = ("MemFree", "MemAvailable", "Cached", "Dirty", "Writeback", "Active(file)", "Inactive(file)")


def meminfo():
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in MEMINFO_KEYS:
            out[k] = int(v.split()[0]) // 1024  # MiB
    cg = Path("/sys/fs/cgroup/memory.current")
    if cg.exists():
        out["cgroup_current"] = int(cg.read_text()) // 2**20
    return out


def cache_state(files):
    st = {"t": utc(), "files_resident_gib": {}, "ple_resident_pct": None, "meminfo_mib": meminfo()}
    for f in files:
        r, _ = resident(f)
        st["files_resident_gib"][Path(f).name] = round(r * PAGE / 2**30, 2)
    ple = CONFIG.get("ple")  # noqa: F821  (location from the GGUF header, results/kaggle/prep/ple-location-*.log)
    f = next((x for x in files if ple and Path(x).name == ple["file"]), None)
    if f:
        r, n = resident(f, ple["offset"], ple["bytes"])
        st["ple_resident_pct"] = round(100 * r / n, 2) if n else None
    return st


def evict(files):
    os.sync()
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        try:
            os.fsync(fd)  # dirty pages can't be dropped
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def rusage_children():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)  # all waited-for descendants (runner -> llama-bench)
    return {"majflt": r.ru_majflt, "minflt": r.ru_minflt, "inblock": r.ru_inblock,
            "utime_s": r.ru_utime, "stime_s": r.ru_stime, "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw}


def delta(a, b):
    return {k: round(b[k] - a[k], 2) for k in a}


class HostSampler(threading.Thread):
    """1 s samples of /proc counters for the whole diag stage; deltas are computed offline."""
    COLS = ["t", "step", "mem_free_mib", "cached_mib", "dirty_mib", "writeback_mib", "active_file_mib",
            "inactive_file_mib", "cgroup_current_mib", "pgmajfault", "pgpgin_kib", "cpu_user", "cpu_system",
            "cpu_idle", "cpu_iowait", "cpu_steal", "procs_running", "procs_blocked", "disk_reads", "disk_read_sectors"]
    DISK = re.compile(r"^(sd[a-z]+|vd[a-z]+|xvd[a-z]+|nvme\d+n\d+)$")

    def __init__(self, path, period=1.0):
        super().__init__(daemon=True)
        self.path, self.period, self.stop, self.step = path, period, threading.Event(), "-"

    def sample(self):
        mi = meminfo()
        vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
        st = {}
        for line in Path("/proc/stat").read_text().splitlines():
            f = line.split()
            if f[0] in ("cpu", "procs_running", "procs_blocked"):
                st[f[0]] = f[1:]
        cpu = [int(x) for x in st["cpu"]]
        reads = sectors = 0
        for line in Path("/proc/diskstats").read_text().splitlines():
            f = line.split()
            if len(f) > 5 and self.DISK.match(f[2]):
                reads += int(f[3]); sectors += int(f[5])
        return [round(time.time(), 2), self.step, mi.get("MemFree"), mi.get("Cached"), mi.get("Dirty"),
                mi.get("Writeback"), mi.get("Active(file)"), mi.get("Inactive(file)"), mi.get("cgroup_current"),
                vm.get("pgmajfault"), vm.get("pgpgin"), cpu[0] + cpu[1], cpu[2], cpu[3], cpu[4],
                cpu[7] if len(cpu) > 7 else "", st["procs_running"][0], st["procs_blocked"][0], reads, sectors]

    def run(self):
        with open(self.path, "w") as fh:
            fh.write(",".join(self.COLS) + "\n")
            while not self.stop.is_set():
                try:
                    fh.write(",".join(str(x) for x in self.sample()) + "\n"); fh.flush()
                except Exception as e:  # noqa: BLE001
                    fh.write(f"# sample error: {e}\n")
                self.stop.wait(self.period)


def diag_bench(binp, model, st, out, suite_path):
    env = dict(os.environ, **st.get("env", {}))
    EXP_CMDS.append(" ".join([f"{binp}/llama-bench", "-m", model, "-o", "json", *CONFIG["diag_common"], *st["args"]])  # noqa: F821
                    + "".join(f"  [env {k}={v}]" for k, v in st.get("env", {}).items()))
    runner = (f"python {SRC}/benchmarks/run_llama_bench.py --bin {binp} --model {model} --suite {suite_path} "
              f"--out {out} --only {st['name']} --timeout {st['timeout_s']}")
    rc, _ = sh(runner, log=out.parent / "runner.log", timeout=budget(st["timeout_s"] + 60), env=env)
    rec = json.loads((out / f"{st['name']}.json").read_text())
    mon = rec["monitor"]
    return {"runner_rc": rc, "bench_status": rec["status"], "process_wall_s": rec["wall_s"],
            "results": json.loads((out / "summary.json").read_text()),
            "monitor": {k: mon.get(k) for k in ("peak_gpu_mem_mib", "peak_rss_mib", "median_sm_mhz_busy",
                                                 "throttle_reasons_busy", "mean_util_pct", "max_temp_c")}}


def test_io(bench_json, host_csv):
    """Disk reads/s (host sampler) inside each llama-bench test window, in run order. A window runs from the
    test's test_time (stamped after context creation, before warmup) to the next test's test_time, so the
    warmup and any depth fill are inside it; the last test ends at test_time + sum(samples) * (n+1)/n + 1 s.
    With -lm none the first test of a process (pp) can still show the load's last sequential reads
    (EXP-K0002 step 9: test_time came ~1.3 s before they ended); later tests (tg) start well after the load."""
    lines = [l for l in open(host_csv) if not l.startswith("#")]
    host = [r for r in csv.DictReader(lines) if r.get("disk_read_sectors") not in (None, "")]
    t = [float(r["t"]) for r in host]
    ts = lambda b: datetime.datetime.fromisoformat(b["test_time"].replace("Z", "+00:00")).timestamp()
    tests = sorted(json.loads(Path(bench_json).read_text()).get("llama_bench") or [], key=ts)
    out = []
    for j, b in enumerate(tests):
        t0 = ts(b)
        n = len(b["samples_ns"]) or 1
        t1 = ts(tests[j + 1]) if j + 1 < len(tests) else t0 + sum(b["samples_ns"]) / 1e9 * (n + 1) / n + 1
        kind = (f"pp{b['n_prompt']}" if b.get("n_gen", 0) == 0 else f"tg{b['n_gen']}") + (f"@d{b['n_depth']}" if b.get("n_depth") else "")
        row = {"test": kind, "n_ubatch": b.get("n_ubatch"), "type_k": b.get("type_k"), "type_v": b.get("type_v"),
               "t0": round(t0, 1), "t1": round(t1, 1)}
        idx = [k for k, x in enumerate(t) if t0 <= x <= t1]
        if len(idx) >= 2:
            a_, z_ = host[idx[0]], host[idx[-1]]
            dt = t[idx[-1]] - t[idx[0]]
            row.update(window_s=round(dt, 1),
                       disk_reads_per_s=round((int(z_["disk_reads"]) - int(a_["disk_reads"])) / dt),
                       disk_read_MBps=round((int(z_["disk_read_sectors"]) - int(a_["disk_read_sectors"])) * 512 / dt / 1e6, 1))
        # inner window (used by the gate): host intervals (t[k-1], t[k]] inside [t0 + 1, t0 + sum(samples)], i.e.
        # surely inside the timed reps. KAG-02b run 1 (EXP-K0003): the outer window of a process's last test ran
        # ~2 s past llama-bench's exit and caught 2239 reads/s after decoding had ended.
        lo, hi = t0 + 1, t0 + sum(b["samples_ns"]) / 1e9
        ks = [k for k in range(1, len(t)) if t[k - 1] >= lo and t[k] <= hi]
        if ks:
            dt = sum(t[k] - t[k - 1] for k in ks)
            row["inner"] = {"intervals": len(ks), "disk_reads_per_s": round(sum(
                int(host[k]["disk_reads"]) - int(host[k - 1]["disk_reads"]) for k in ks) / dt)}
        out.append(row)
    return out


def diag_ppl(binp, model, st, log):
    cmd = (f"{binp}/llama-perplexity -m {model} -f {ppl_text()} -c 512 --chunks {st['chunks']} -ngl 99 -fa on "
           f"-sm {st['sm']} {' '.join(st.get('args', []))}").strip()
    EXP_CMDS.append(cmd)
    rc, out = sh(cmd + " 2>&1", log=log, timeout=budget(st["timeout_s"]))
    spp = re.findall(r"([0-9.]+) seconds per pass", out)
    fin = re.findall(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", out)
    return {"rc": rc, "seconds_per_pass": float(spp[-1]) if spp else None,
            "ppl": float(fin[-1][0]) if fin else None, "ppl_stderr": float(fin[-1][1]) if fin else None}


@stage("diag")
def diag(binp, m):
    files, model = m["files"], m["path"]
    d = W / "diag"
    d.mkdir(parents=True, exist_ok=True)
    benches = [s for s in CONFIG["steps"] if s["op"] == "bench"]  # noqa: F821
    suite_path = d / "suite.json"
    suite_path.write_text(json.dumps({"common": CONFIG["diag_common"],  # noqa: F821
                                      "configs": [{"name": s["name"], "args": s["args"]} for s in benches]}, indent=2))
    steps = MANIFEST["diag_steps"] = [{"i": 0, "name": "post_download", "op": "state", "state": cache_state(files)}]
    sampler = HostSampler(d / "host.csv")
    sampler.start()
    stop = None  # set when a gated step fails: every later step is skipped
    try:
        for i, st in enumerate(CONFIG["steps"], 1):  # noqa: F821
            rec = {"i": i, "name": st["name"], "op": st["op"], "t_start": utc()}
            steps.append(rec)
            left = left_s()
            if stop:
                rec["status"] = f"skipped: {stop}"
                save()
                continue
            if left < st.get("min_left_s", 150):
                rec["status"] = f"skipped: {int(left)} s left of max_run_min"
                save()
                continue
            if st.get("require_peer_access"):
                pa = (json.loads((W / "comm.json").read_text()).get("peer_access") if (W / "comm.json").exists() else None) or {}
                if not pa or not all(pa.values()):
                    rec["status"] = f"skipped: no P2P peer access this session ({pa})"
                    save()
                    continue
            sampler.step = st["name"]
            print(f"\n######## diag {i:02d} {st['name']} ({int(left)} s left)", flush=True)
            t, ru0 = time.time(), rusage_children()
            try:
                rec["before"] = cache_state(files)
                if st["op"] == "evict":
                    evict(files)
                elif st["op"] == "bench":
                    rec.update(diag_bench(binp, model, st, d / f"{i:02d}_{st['name']}", suite_path))
                elif st["op"] == "ppl":
                    rec.update(diag_ppl(binp, model, st, d / f"{i:02d}_{st['name']}.log"))
                else:
                    raise ValueError(f"unknown op {st['op']}")
                rec["status"] = "ok"
            except Exception as e:  # noqa: BLE001  (one failed step must not drop the rest)
                rec["status"] = f"error: {e}"
            if st["op"] == "bench":
                try:
                    rec["test_io"] = test_io(d / f"{i:02d}_{st['name']}" / f"{st['name']}.json", d / "host.csv")
                except Exception as e:  # noqa: BLE001
                    rec["test_io_error"] = str(e)
            gate = st.get("gate_io")  # {"tests": ["tg"], "max_reads_per_s": 100}
            if gate:
                checked = [v for v in rec.get("test_io") or [] if any(v["test"].startswith(p) for p in gate["tests"])]
                passed = rec["status"] == "ok" and bool(checked) and all(  # >= 3 s of samples inside each timed tg
                    v.get("inner", {}).get("intervals", 0) >= 3 and v["inner"]["disk_reads_per_s"] <= gate["max_reads_per_s"]
                    for v in checked)
                rec["gate"] = {"rule": gate, "checked": checked, "passed": passed}
                if not passed:
                    stop = f"I/O gate failed at step {i} {st['name']}"
                print(f"## gate {st['name']}: {'PASSED' if passed else 'FAILED'} {checked}", flush=True)
            rec["after"] = cache_state(files)
            rec["wall_s"], rec["rusage"] = round(time.time() - t, 1), delta(ru0, rusage_children())
            rec["t_end"] = utc()
            sampler.step = "-"
            save()
    finally:
        sampler.stop.set()
        sampler.join()
        (d / "steps.json").write_text(json.dumps(steps, indent=2))
    return [{"name": s["name"], "status": s.get("status")} for s in steps[1:]]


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
    if CONFIG.get("steps"):  # noqa: F821  (diagnostic run: ordered single-process steps, EXP-K0002)
        diag(binp, m)
    else:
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
