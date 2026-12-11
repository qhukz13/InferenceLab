"""Build the shared experiment record (benchmarks/METHODOLOGY.md) from a fetched Kaggle run.

Usage: python kaggle/make_record.py results/kaggle/run/<ts>Z [--exp results/kaggle/experiments/EXP-K0001]
         [--telemetry results/telemetry/kaggle.json]

Writes metadata.json, benchmark.json, quality.json and logs.txt (conclusion.md is written by hand).
Every value comes from the fetched files; nothing is estimated here. Failed configs are kept.
"""
import argparse
import json
import re
from pathlib import Path

PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")


def load(p):
    return json.loads(Path(p).read_text())


def tail(p, n=40):
    p = Path(p)
    return "\n".join(p.read_text(errors="replace").splitlines()[-n:]) if p.exists() else f"(missing: {p.name})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--exp", default="results/kaggle/experiments/EXP-K0001")
    ap.add_argument("--telemetry", default="results/telemetry/kaggle.json")
    ap.add_argument("--git-rev", help="override git_rev (e.g. after a history rewrite) and keep the packed value as git_rev_packed")
    ap.add_argument("--git-rev-note", default="")
    a = ap.parse_args()
    run = Path(a.run)
    root = next(run.rglob("manifest.json")).parent  # il/ inside the fetched folder
    man = load(root / "manifest.json")
    for k in ("started", "finished"):  # older kernels wrote "+0000" instead of "Z"
        if isinstance(man.get(k), str) and man[k].endswith("+0000"):
            man[k] = man[k][:-5] + "Z"
    st = man["stages"]
    exp = Path(a.exp)
    exp.mkdir(parents=True, exist_ok=True)
    rel = lambda p: str(Path(p).relative_to(Path.cwd())) if Path(p).is_absolute() else str(p)  # noqa: E731

    # metadata.json: the kernel's own record + run facts
    meta = load(root / "metadata.json") if (root / "metadata.json").exists() else {"id": man["config"]["id"]}
    b = (st.get("llama_binaries") or {}).get("result") or {}
    d = (st.get("download_model") or {}).get("result") or {}
    if a.git_rev:
        meta["git_rev_packed"], meta["git_rev"] = meta.get("git_rev"), a.git_rev
        meta["git_rev_note"] = a.git_rev_note
    meta["runtime"] = {
        "kernel": "inferencelab-run v1 (Kaggle batch, NvidiaTeslaT4 = 2x T4)",
        "started": man.get("started"), "finished": man.get("finished"),
        "stage_status": {k: v["status"] for k, v in st.items()}, "stage_s": {k: v.get("s") for k, v in st.items()},
        "build_tarball_mount_dir": b.get("mount_dir"), "llama_bench_version": (b.get("version") or "")[-300:],
        "download": {k: d.get(k) for k in ("GiB", "download_s", "MBps", "disk", "disk_free_before_gib")},
        "raw": rel(root),
    }
    (exp / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # benchmark.json: aggregate (ABBA) summary + per-config, per-round monitor data
    bench = root / "bench"
    configs = {}
    for f in sorted(bench.glob("round*/*.json")):
        if f.name == "summary.json":
            continue
        r = load(f)
        m = r.get("monitor", {})
        configs.setdefault(r["name"], []).append({
            "round": f.parent.name, "status": r["status"], "wall_s": r["wall_s"],
            "peak_gpu_mem_mib": m.get("peak_gpu_mem_mib"), "peak_gpu_mem_delta_mib": m.get("peak_gpu_mem_delta_mib"),
            "peak_rss_mib": m.get("peak_rss_mib"), "median_sm_mhz_busy": m.get("median_sm_mhz_busy"),
            "min_sm_mhz_busy": m.get("min_sm_mhz_busy"), "throttle_reasons_busy": m.get("throttle_reasons_busy"),
            "max_power_w": m.get("max_power_w"), "max_temp_c": m.get("max_temp_c"), "mean_util_pct": m.get("mean_util_pct"),
            "cmd": " ".join(r["cmd"]), "raw": rel(f)})
    summary = load(bench / "summary.json") if (bench / "summary.json").exists() else None
    (exp / "benchmark.json").write_text(json.dumps({
        "suite": man["config"]["suite"], "abba_rounds": man["config"].get("bench_abba", 1),
        "stddev_rule": "summary stddev = max(within-run sd, between-run sd) (METHODOLOGY 'Run order and power caps')",
        "summary": summary, "configs": configs, "raw": rel(bench)}, indent=2) + "\n")

    # quality.json: perplexity per split mode + smoke
    ppl = {}
    for mode in man["config"]["ppl_split_modes"]:
        log = root / f"ppl-{mode}.log"
        hit = PPL_RE.findall(log.read_text(errors="replace")) if log.exists() else []
        res = ((st.get("perplexity") or {}).get("result") or {}).get(mode, {})
        ppl[mode] = {"value": float(hit[-1][0]) if hit else None, "stderr": float(hit[-1][1]) if hit else None,
                     "rc": res.get("rc"), "status": res.get("status", "ok" if hit else "no final estimate"),
                     "config": f"-ngl 99 -fa on -sm {mode}", "log": rel(log)}
    ds = man["config"]["ppl_dataset"]
    sm = (st.get("smoke") or {}).get("result") or {}
    first = ppl.get("layer", {})
    quality = {
        "perplexity": {"dataset": f"wikitext-2-raw-v1 wiki.test.raw ({ds['repo']} @ {ds['revision'][:9]} {ds['file']})",
                       "ctx": 512, "chunks": man["config"]["ppl_chunks"],
                       "value": first.get("value"), "stderr": first.get("stderr"), "config": first.get("config"),
                       "log": first.get("log"), "by_split_mode": ppl},
        "tasks": {"suite": "smoke: 17*23 with llama-completion -sm layer, temp 0, seed 42 (expects '391')",
                  "passed": int(bool(sm.get("contains_391"))), "total": 1, "rc": sm.get("rc"), "log": rel(root / "smoke.log")},
        "holdout": None}
    (exp / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")

    # logs.txt: stage statuses, smoke, failed-config stderr tails, perplexity tails
    parts = ["# stage status", json.dumps({k: v["status"] for k, v in st.items()}, indent=1),
             "\n# smoke.log (tail)", tail(root / "smoke.log", 30)]
    for name, rounds in configs.items():
        for r in rounds:
            if r["status"] != "ok":
                parts += [f"\n# {name} {r['round']}: {r['status']} (stderr tail)",
                          tail(bench / r["round"] / f"{name}.stderr.log", 40)]
    for mode in ppl:
        parts += [f"\n# ppl-{mode}.log (tail)", tail(root / f"ppl-{mode}.log", 12)]
    (exp / "logs.txt").write_text("\n".join(parts) + "\n")

    # telemetry (Compute Monitor card): last run, not live
    probe = load(root / "probe.json") if (root / "probe.json").exists() else {}
    devs = (probe.get("gpu") or {}).get("devices") or []
    smi = [l.split(",") for l in str((probe.get("gpu") or {}).get("nvidia_smi") or "").splitlines()[1:] if "," in l]
    for i, row in enumerate(smi):  # nvidia-smi CSV: name, compute_cap, memory.total [MiB], ...
        if i < len(devs):
            devs[i]["total_mib"] = int(re.sub(r"[^0-9]", "", row[2]) or 0) or None
    peak, temp, util = {}, {}, {}
    for rounds in configs.values():
        for r in rounds:
            for g, v in (r["peak_gpu_mem_mib"] or {}).items():
                peak[str(g)] = max(peak.get(str(g), 0), v)
            for g, v in (r["max_temp_c"] or {}).items():
                temp[str(g)] = max(temp.get(str(g), 0), v)
            for g, v in (r["mean_util_pct"] or {}).items():
                util[str(g)] = max(util.get(str(g), 0), v)
    gpus = [{"index": i, "name": (devs[i].get("name") if i < len(devs) else "Tesla T4"),
             "mem_used_mib": peak.get(str(i)), "mem_total_mib": (devs[i].get("total_mib") if i < len(devs) else 15360),
             "util_pct": util.get(str(i)), "temp_c": temp.get(str(i))} for i in range(max(len(devs), len(peak), 2))]
    Path(a.telemetry).parent.mkdir(parents=True, exist_ok=True)
    Path(a.telemetry).write_text(json.dumps({
        "platform": "kaggle-dual-t4", "mode": "last-run", "updated": man.get("finished"),
        "session_started": man.get("started"), "gpus": gpus,
        "ram": {"used_gib": round(max((r["peak_rss_mib"] or 0) for rs in configs.values() for r in rs) / 1024, 2) if configs else None,
                "total_gib": 31, "note": "used = peak llama-bench RSS over the run"},
        "active_experiment": None, "last_experiment": meta.get("id"), "quota_remaining_h": None,
        "source": f"last run: {rel(root)} (bench monitor peaks: mem = peak per GPU, util = max of per-config means, temp = max)"},
        indent=1) + "\n")
    print(json.dumps({"exp": str(exp), "stages": meta["runtime"]["stage_status"], "ppl": {k: v["value"] for k, v in ppl.items()}}, indent=1))


if __name__ == "__main__":
    main()
