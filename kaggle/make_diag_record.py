"""Build the shared experiment record from a fetched Kaggle *diag* run (config "steps", e.g. EXP-K0002).

Usage: python kaggle/make_diag_record.py results/kaggle/run/<ts>Z --exp results/kaggle/experiments/EXP-K0002
         [--telemetry results/telemetry/kaggle.json | --telemetry ""]
         [--id EXP-K0003 --steps gate_f16,ubatch --hypothesis "..." --changed "..." --ppl-note "..."]

One run can feed several records (KAG-02b): --steps keeps only the named steps (plus post_download), --id
and --hypothesis/--changed override the run-level metadata, --telemetry "" skips the telemetry file.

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
    """Disk/fault rates from the 1 s host sampler during each llama-bench test, in run order (same windows as
    run_main.test_io): from the test's test_time (stamped after context creation, before warmup) to the next
    test's test_time, so warmup and depth fill are inside; the last test ends at test_time + (n+1)/n x sum(samples)
    + 1 s. With -lm none the first test of a process can include the load's last sequential reads (EXP-K0002)."""
    ts = lambda b: datetime.datetime.fromisoformat(b["test_time"].replace("Z", "+00:00")).timestamp()  # noqa: E731
    tests = sorted(bench_json, key=ts)
    t = [float(r["t"]) for r in host]
    out = []
    for j, b in enumerate(tests):
        t0 = ts(b)
        n = len(b["samples_ns"]) or 1
        t1 = ts(tests[j + 1]) if j + 1 < len(tests) else t0 + sum(b["samples_ns"]) / 1e9 * (n + 1) / n + 1
        kind = (f"pp{b['n_prompt']}" if b.get("n_gen", 0) == 0 else f"tg{b['n_gen']}") + (f"@d{b['n_depth']}" if b.get("n_depth") else "")
        row = {"test": kind, "n_ubatch": b.get("n_ubatch"), "n_batch": b.get("n_batch"), "type_k": b.get("type_k"),
               "type_v": b.get("type_v"), "tps": round(b["avg_ts"], 2), "sd": round(b["stddev_ts"], 2),
               "ms_per_token": round(1000 / b["avg_ts"], 2), "samples_ts": [round(x, 2) for x in b.get("samples_ts", [])],
               "test_time": b["test_time"]}
        idx = [k for k, x in enumerate(t) if t0 <= x <= t1]
        if len(idx) >= 2:
            a, z = host[idx[0]], host[idx[-1]]
            dt = t[idx[-1]] - t[idx[0]]
            d = lambda k: int(z[k]) - int(a[k])  # noqa: E731
            row["io"] = {"window_s": round(dt, 1), "disk_reads_per_s": round(d("disk_reads") / dt),
                         "disk_read_MBps": round(d("disk_read_sectors") * 512 / dt / 1e6, 1),
                         "pgmajfault_per_s": round(d("pgmajfault") / dt),
                         "iowait_pct": round(100 * d("cpu_iowait") / max(1, sum(d(k) for k in ("cpu_user", "cpu_system", "cpu_idle", "cpu_iowait"))), 1)}
        # inner window: host intervals (t[k-1], t[k]] that lie inside [t0 + 1, t0 + sum(samples)], i.e. surely
        # inside the timed reps (test_time is truncated to whole seconds; the reps take at least sum(samples))
        lo, hi = t0 + 1, t0 + sum(b["samples_ns"]) / 1e9
        ks = [k for k in range(1, len(t)) if t[k - 1] >= lo and t[k] <= hi]
        if ks:
            dt = sum(t[k] - t[k - 1] for k in ks)
            rd = sum(int(host[k]["disk_reads"]) - int(host[k - 1]["disk_reads"]) for k in ks)
            row["io_inner"] = {"window": [round(lo, 1), round(hi, 1)], "intervals": len(ks),
                               "disk_reads_per_s": round(rd / dt), "max_1s_reads": max(int(host[k]["disk_reads"]) - int(host[k - 1]["disk_reads"]) for k in ks)}
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--telemetry", default="results/telemetry/kaggle.json")
    ap.add_argument("--id")
    ap.add_argument("--steps", help="comma list of step names to keep (default: all)")
    ap.add_argument("--hypothesis")
    ap.add_argument("--changed")
    ap.add_argument("--ppl-note", default="8 chunks (EXP-K0001 used 32): a timing probe of cold vs warm page cache, not a quality baseline")
    a = ap.parse_args()
    root = next(Path(a.run).rglob("manifest.json")).parent
    man = load(root / "manifest.json")
    cfg, st = man["config"], man["stages"]
    exp = Path(a.exp)
    exp.mkdir(parents=True, exist_ok=True)
    rel = lambda p: str(Path(p).resolve().relative_to(Path.cwd().resolve()))  # noqa: E731
    d = root / "diag"
    steps = load(d / "steps.json") if (d / "steps.json").exists() else man.get("diag_steps", [])
    all_steps = steps
    gates = [{"step": x["name"], **x["gate"]} for x in steps if x.get("gate")]
    if a.steps:
        keep = set(a.steps.split(","))
        steps = [x for x in steps if x["i"] == 0 or x["name"] in keep]

    meta = load(root / "metadata.json") if (root / "metadata.json").exists() else {"id": cfg["id"]}
    if a.id:
        meta["run_id"], meta["id"] = meta.get("id"), a.id
    for k in ("hypothesis", "changed"):
        if getattr(a, k):
            meta[k] = getattr(a, k)
    # diag mode appends one command per executed (not skipped) bench/ppl step, in step order
    ran = [x["name"] for x in all_steps if x["op"] in ("bench", "ppl") and not str(x.get("status", "")).startswith("skipped")]
    cmds = dict(zip(ran, meta.get("commands", []))) if len(ran) == len(meta.get("commands", [])) else None
    if a.steps and cmds:
        meta["commands"] = [cmds[x["name"]] for x in steps[1:] if x["name"] in cmds]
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
        if c.get("env"):
            r["env"] = c["env"]
        if s.get("gate"):
            r["gate"] = s["gate"]
        if s["op"] == "bench":
            bj = d / f"{s['i']:02d}_{s['name']}" / f"{s['name']}.json"
            if bj.exists():
                r["tests"] = io_windows(load(bj).get("llama_bench") or [], host)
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
        "common_args": " ".join(cfg["diag_common"]), "ple": cfg.get("ple"), "io_gates": gates or None, "steps": rows,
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
                       "note": a.ppl_note},
        "tasks": None, "holdout": None}, indent=2) + "\n")

    parts = ["# stage status", json.dumps({k: v["status"] for k, v in st.items()}, indent=1),
             "\n# diag step status", "\n".join(f"{r['i']:02d} {r['name']}: {r['status']}" for r in rows[1:])]
    for r in rows:
        if r["op"] == "bench" and r.get("bench_status") != "ok" and not str(r.get("status")).startswith("skipped"):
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

    if not a.telemetry:
        print(json.dumps({"exp": str(exp), "steps": {r["name"]: r["status"] for r in rows[1:]}}, indent=1))
        return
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
