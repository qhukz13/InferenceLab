"""Build the shared experiment record from a fetched Kaggle *diag* run (config "steps", e.g. EXP-K0002).

Usage: python kaggle/make_diag_record.py results/kaggle/run/<ts>Z --exp results/kaggle/experiments/EXP-K0002
         [--telemetry results/telemetry/kaggle.json]

Writes metadata.json, benchmark.json (one row per step, in run order), quality.json, logs.txt and
the last-run telemetry. conclusion.md is written by hand. Every value comes from the fetched files.
"""
import argparse
import csv
import datetime
import json
import re
from pathlib import Path


def load(p):
    return json.loads(Path(p).read_text())


def tail(p, n=40):
    p = Path(p)
    return "\n".join(p.read_text(errors="replace").splitlines()[-n:]) if p.exists() else f"(missing: {p.name})"


def io_windows(bench_json, host):
    """Disk/fault rates from the 1 s host sampler during each llama-bench test (warmup + reps).
    llama-bench stamps test_time before its warmup run, so the window is test_time + (n+1)/n x sum(samples) + 1 s."""
    if not host:
        return {}
    t = [float(r["t"]) for r in host]
    out = {}
    for b in bench_json:
        t0 = datetime.datetime.fromisoformat(b["test_time"].replace("Z", "+00:00")).timestamp()
        n = len(b["samples_ns"]) or 1
        t1 = t0 + sum(b["samples_ns"]) / 1e9 * (n + 1) / n + 1
        idx = [k for k, x in enumerate(t) if t0 <= x <= t1]
        if len(idx) < 2:
            continue
        a, z = host[idx[0]], host[idx[-1]]
        dt = t[idx[-1]] - t[idx[0]]
        d = lambda k: int(z[k]) - int(a[k])  # noqa: E731
        kind = (f"pp{b['n_prompt']}" if b.get("n_gen", 0) == 0 else f"tg{b['n_gen']}") + (f"@d{b['n_depth']}" if b.get("n_depth") else "")
        out[kind] = {"window_s": round(dt, 1), "disk_reads_per_s": round(d("disk_reads") / dt),
                     "disk_read_MBps": round(d("disk_read_sectors") * 512 / dt / 1e6, 1),
                     "pgmajfault_per_s": round(d("pgmajfault") / dt),
                     "iowait_pct": round(100 * d("cpu_iowait") / max(1, sum(d(k) for k in ("cpu_user", "cpu_system", "cpu_idle", "cpu_iowait"))), 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--telemetry", default="results/telemetry/kaggle.json")
    a = ap.parse_args()
    root = next(Path(a.run).rglob("manifest.json")).parent
    man = load(root / "manifest.json")
    cfg, st = man["config"], man["stages"]
    exp = Path(a.exp)
    exp.mkdir(parents=True, exist_ok=True)
    rel = lambda p: str(Path(p).resolve().relative_to(Path.cwd().resolve()))  # noqa: E731
    d = root / "diag"
    steps = load(d / "steps.json") if (d / "steps.json").exists() else man.get("diag_steps", [])

    meta = load(root / "metadata.json") if (root / "metadata.json").exists() else {"id": cfg["id"]}
    b = (st.get("llama_binaries") or {}).get("result") or {}
    dl = (st.get("download_model") or {}).get("result") or {}
    meta["runtime"] = {
        "kernel": "inferencelab-run (Kaggle batch, NvidiaTeslaT4 = 2x T4), diag mode",
        "started": man.get("started"), "finished": man.get("finished"),
        "stage_status": {k: v["status"] for k, v in st.items()}, "stage_s": {k: v.get("s") for k, v in st.items()},
        "build_tarball_mount_dir": b.get("mount_dir"), "llama_bench_version": (b.get("version") or "")[-300:],
        "download": {k: dl.get(k) for k in ("GiB", "download_s", "MBps", "disk", "disk_free_before_gib")},
        "raw": rel(root)}
    (exp / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    args = {s["name"]: s for s in cfg["steps"]}
    host = list(csv.DictReader(l for l in open(d / "host.csv") if not l.startswith("#"))) if (d / "host.csv").exists() else []
    rows = []
    for s in steps:
        r = {"i": s["i"], "name": s["name"], "op": s["op"], "status": s.get("status"),
             "t_start": s.get("t_start"), "wall_s": s.get("wall_s")}
        c = args.get(s["name"], {})
        if c.get("args") or c.get("sm"):
            r["args"] = " ".join(c.get("args", [])) if s["op"] == "bench" else f"-sm {c['sm']} {' '.join(c.get('args', []))}".strip()
        for k in ("before", "after", "state"):
            if s.get(k):
                r[f"ple_resident_pct_{k}"] = s[k].get("ple_resident_pct")
                r[f"files_resident_gib_{k}"] = s[k].get("files_resident_gib")
                r[f"meminfo_mib_{k}"] = s[k].get("meminfo_mib")
        if s.get("rusage"):
            r["rusage"] = s["rusage"]
        if s["op"] == "bench":
            for t in s.get("results", []):
                if "tps" in t:
                    r[t["test"]] = {"tps": t["tps"], "sd": t["stddev"], "ms_per_token": round(1000 / t["tps"], 2)}
            bj = d / f"{s['i']:02d}_{s['name']}" / f"{s['name']}.json"
            if bj.exists():
                r["test_io"] = io_windows(load(bj).get("llama_bench") or [], host)
            r["bench_status"], r["process_wall_s"] = s.get("bench_status"), s.get("process_wall_s")
            r["monitor"] = s.get("monitor")
            r["raw"] = rel(d / f"{s['i']:02d}_{s['name']}")
        if s["op"] == "ppl":
            r.update({k: s.get(k) for k in ("rc", "seconds_per_pass", "ppl", "ppl_stderr")})
            r["raw"] = rel(d / f"{s['i']:02d}_{s['name']}.log")
        rows.append(r)
    (exp / "benchmark.json").write_text(json.dumps({
        "design": "one llama process per step in the listed order; 'evict' = fsync + posix_fadvise(DONTNEED) on the 3 model "
                  "files; residency = mincore over the PLE tensor range / whole files; rusage = the step's waited-for "
                  "process tree (major faults, block-input ops, CPU s); tps ± sd = llama-bench avg_ts ± stddev_ts over -r reps",
        "common_args": " ".join(cfg["diag_common"]), "ple": cfg.get("ple"), "steps": rows,
        "host_sampler": rel(d / "host.csv") if (d / "host.csv").exists() else None, "raw": rel(d)}, indent=2) + "\n")

    ppl = {r["name"]: {k: r.get(k) for k in ("args", "seconds_per_pass", "ppl", "ppl_stderr", "rc", "status", "raw",
                                             "ple_resident_pct_before")} for r in rows if r["op"] == "ppl"}
    ds = cfg["ppl_dataset"]
    first = next((v for v in ppl.values() if v.get("ppl")), {})
    (exp / "quality.json").write_text(json.dumps({
        "perplexity": {"dataset": f"wikitext-2-raw-v1 wiki.test.raw ({ds['repo']} @ {ds['revision'][:9]} {ds['file']})",
                       "ctx": 512, "chunks": next((c.get("chunks") for c in cfg["steps"] if c["op"] == "ppl"), None),
                       "value": first.get("ppl"), "stderr": first.get("ppl_stderr"), "config": first.get("args"),
                       "log": first.get("raw"), "by_step": ppl,
                       "note": "8 chunks (EXP-K0001 used 32): a timing probe of cold vs warm page cache, not a quality baseline"},
        "tasks": None, "holdout": None}, indent=2) + "\n")

    parts = ["# stage status", json.dumps({k: v["status"] for k, v in st.items()}, indent=1),
             "\n# diag step status", "\n".join(f"{r['i']:02d} {r['name']}: {r['status']}" for r in rows[1:])]
    for r in rows:
        if r["op"] == "bench" and r.get("bench_status") != "ok":
            parts += [f"\n# {r['name']}: {r.get('status')} / {r.get('bench_status')} (stderr tail)",
                      tail(d / f"{r['i']:02d}_{r['name']}" / f"{r['name']}.stderr.log", 40)]
    for r in rows:
        if r["op"] == "ppl":
            log = d / f"{r['i']:02d}_{r['name']}.log"
            txt = log.read_text(errors="replace") if log.exists() else ""
            keep = [l for l in txt.splitlines() if re.search(r"lazy|load_mode|buffer size|seconds per pass|Final estimate|"
                                                             r"graph splits|system_info|warn|error", l, re.I)]
            parts += [f"\n# {log.name} (loader/timing lines)", "\n".join(keep[:60])]
    nccl = sorted(d.glob("nccl.*.log"))
    for f in nccl:
        keep = [l for l in f.read_text(errors="replace").splitlines() if re.search(r"via|Channel 00|NCCL version|P2P|SHM|comm ", l)]
        parts += [f"\n# {f.name} (transport lines)", "\n".join(keep[:30])]
    (exp / "logs.txt").write_text("\n".join(parts) + "\n")

    probe = load(root / "probe.json") if (root / "probe.json").exists() else {}
    devs = (probe.get("gpu") or {}).get("devices") or []
    smi = [l.split(",") for l in str((probe.get("gpu") or {}).get("nvidia_smi") or "").splitlines()[1:] if "," in l]
    for i, row in enumerate(smi):
        if i < len(devs):
            devs[i]["total_mib"] = int(re.sub(r"[^0-9]", "", row[2]) or 0) or None
    peak, util, rss, temp = {}, {}, 0, {}
    for f in sorted(d.glob("*/*.json")):  # per-step runner records carry the temperature peaks
        if f.name not in ("summary.json", "suite.json"):
            for g, v in ((load(f).get("monitor") or {}).get("max_temp_c") or {}).items():
                temp[str(g)] = max(temp.get(str(g), 0), v)
    for r in rows:
        mon = r.get("monitor") or {}
        for g, v in (mon.get("peak_gpu_mem_mib") or {}).items():
            peak[str(g)] = max(peak.get(str(g), 0), v)
        for g, v in (mon.get("mean_util_pct") or {}).items():
            util[str(g)] = max(util.get(str(g), 0), v)
        rss = max(rss, mon.get("peak_rss_mib") or 0)
    gpus = [{"index": i, "name": (devs[i].get("name") if i < len(devs) else "Tesla T4"), "mem_used_mib": peak.get(str(i)),
             "mem_total_mib": (devs[i].get("total_mib") if i < len(devs) else 15360), "util_pct": util.get(str(i)),
             "temp_c": temp.get(str(i))} for i in range(max(len(devs), len(peak), 2))]
    Path(a.telemetry).write_text(json.dumps({
        "platform": "kaggle-dual-t4", "mode": "last-run", "updated": man.get("finished"), "session_started": man.get("started"),
        "gpus": gpus, "ram": {"used_gib": round(rss / 1024, 2) if rss else None, "total_gib": 31,
                              "note": "used = peak llama-bench RSS over the run"},
        "active_experiment": None, "last_experiment": meta.get("id"), "quota_remaining_h": None,
        "source": f"last run: {rel(root)} (diag step monitor peaks: mem = peak per GPU, util = max of per-step means, temp = max)"},
        indent=1) + "\n")
    print(json.dumps({"exp": str(exp), "stages": meta["runtime"]["stage_status"],
                      "steps": {r["name"]: r["status"] for r in rows[1:]}}, indent=1))


if __name__ == "__main__":
    main()
