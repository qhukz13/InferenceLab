"""ABBA comparisons for a fetched KAG-02b run (D-16): E2 KV q8_0 (A1 K1 K2 A2), E3 NCCL P2P (A1 P1 P2 A2),
E1 ubatch (in-process 512,2048,2048,512) and the q8_0 perplexity, paired per chunk against EXP-K0001 tensor f16.

Usage: python kaggle/analyze_kag02b.py results/kaggle/run/<ts>Z [--out DIR]   (writes DIR/kag02b-analysis.json)

Per test and arm: mean of the per-process (or per-position) llama-bench means; sd = max(within-run sd, between-run sd)
of the two arms (D-16); significant when |delta| > 2 x sd. Inner-window disk reads/s and the median busy SM clock are
reported per process, and a comparison is flagged invalid when any inner tg/pp window has > 100 reads/s or the busy
clocks of the processes differ by more than 5 %.
"""
import argparse
import json
import math
import re
import statistics as stx
from pathlib import Path

K0001_PPL_LOG = "results/kaggle/run/20261211-145800Z/il/ppl-tensor.log"


def kind(b):
    return (f"pp{b['n_prompt']}" if b.get("n_gen", 0) == 0 else f"tg{b['n_gen']}") + (f"@d{b['n_depth']}" if b.get("n_depth") else "")


def proc(d, rec):
    """Per-process view: tests in run order with tps/sd/inner reads, plus clocks and VRAM."""
    j = d / f"{rec['i']:02d}_{rec['name']}" / f"{rec['name']}.json"
    bench = json.loads(j.read_text()).get("llama_bench") or [] if j.exists() else []
    io = rec.get("test_io") or []
    tests = []
    for k, b in enumerate(sorted(bench, key=lambda x: x["test_time"])):
        inner = (io[k].get("inner") if k < len(io) and io[k]["test"] == kind(b) else None) or {}
        tests.append({"test": kind(b), "n_ubatch": b.get("n_ubatch"), "type_k": b.get("type_k"),
                      "tps": b["avg_ts"], "sd": b["stddev_ts"], "inner_reads_per_s": inner.get("disk_reads_per_s"),
                      "inner_intervals": inner.get("intervals")})
    mon = rec.get("monitor") or {}
    clk = mon.get("median_sm_mhz_busy") or {}
    return {"name": rec["name"], "status": rec.get("status"), "tests": tests,
            "median_sm_mhz_busy": clk, "clock_mean_mhz": round(stx.mean(clk.values()), 1) if clk else None,
            "peak_gpu_mem_mib": mon.get("peak_gpu_mem_mib"), "peak_rss_mib": mon.get("peak_rss_mib")}


def arm(runs):
    """runs: list of (tps, sd). Returns mean, within, between, sd (D-16)."""
    means = [r[0] for r in runs]
    within = max(r[1] for r in runs)
    between = stx.stdev(means) if len(means) > 1 else 0.0
    return {"runs": [round(x, 2) for x in means], "mean": round(stx.mean(means), 2), "within_sd": round(within, 2),
            "between_sd": round(between, 2), "sd": round(max(within, between), 2)}


def compare(a_runs, b_runs):
    a, b = arm(a_runs), arm(b_runs)
    sd = max(a["sd"], b["sd"])
    delta = b["mean"] - a["mean"]
    return {"A": a, "B": b, "delta": round(delta, 2), "delta_pct": round(100 * delta / a["mean"], 2),
            "two_sd": round(2 * sd, 2), "significant": abs(delta) > 2 * sd}


def io_ok(*procs, limit=100):
    bad = [(p["name"], t["test"], t["inner_reads_per_s"]) for p in procs for t in p["tests"]
           if t["inner_reads_per_s"] is not None and t["inner_reads_per_s"] > limit]
    return {"ok": not bad, "over_limit": bad}


def clocks_ok(*procs):
    c = [p["clock_mean_mhz"] for p in procs if p["clock_mean_mhz"]]
    if len(c) < 2:
        return {"ok": None, "clocks": c}
    spread = 100 * (max(c) - min(c)) / min(c)
    return {"ok": spread <= 5, "spread_pct": round(spread, 1), "clocks": c}


def process_abba(name, A, B):
    """A = [A1, A2], B = [B1, B2] process views; compare every test the two arms share."""
    if not all(p and p["status"] == "ok" for p in A + B):
        return {"status": "incomplete", "processes": [p["name"] if p else None for p in A + B]}
    out = {"status": "ok", "order": [A[0]["name"], B[0]["name"], B[1]["name"], A[1]["name"]], "tests": {}}
    for t in [t["test"] for t in A[0]["tests"]]:
        get = lambda p: next(((x["tps"], x["sd"]) for x in p["tests"] if x["test"] == t), None)  # noqa: E731
        ra, rb = [get(p) for p in A], [get(p) for p in B]
        if None not in ra + rb:
            out["tests"][t] = compare(ra, rb)
    out["io"] = io_ok(*A, *B)
    out["clock"] = clocks_ok(*A, *B)
    # supplementary [E]: t/s per GHz of the process's mean busy SM clock (both GPUs), same ABBA test on scaled values
    if all(p["clock_mean_mhz"] for p in A + B):
        out["per_ghz"] = {}
        for t in out["tests"]:
            get = lambda p: next(((x["tps"] / p["clock_mean_mhz"] * 1000, x["sd"] / p["clock_mean_mhz"] * 1000)  # noqa: E731
                                  for x in p["tests"] if x["test"] == t))
            out["per_ghz"][t] = compare([get(p) for p in A], [get(p) for p in B])
    out["vram_peak_mib"] = {p["name"]: p["peak_gpu_mem_mib"] for p in A + B}
    return out


def ubatch_abba(p):
    if not p or p["status"] != "ok":
        return {"status": "missing or failed"}
    out = {"status": "ok", "process": p["name"], "tests": {}}
    for depth in sorted({t["test"] for t in p["tests"]}):
        seq = [t for t in p["tests"] if t["test"] == depth]
        if [t["n_ubatch"] for t in seq] != [512, 2048, 2048, 512]:
            out["tests"][depth] = {"error": f"unexpected order {[t['n_ubatch'] for t in seq]}"}
            continue
        out["tests"][depth] = compare([(seq[0]["tps"], seq[0]["sd"]), (seq[3]["tps"], seq[3]["sd"])],
                                      [(seq[1]["tps"], seq[1]["sd"]), (seq[2]["tps"], seq[2]["sd"])])
    out["io"] = io_ok(p)
    out["clock"] = {"median_sm_mhz_busy": p["median_sm_mhz_busy"]}
    out["vram_peak_mib"] = p["peak_gpu_mem_mib"]
    return out


def running_ppl(text):
    out = []  # keep only the consecutive [1], [2], ... running estimates
    for k, v in re.findall(r"\[(\d+)\]([0-9.]+)", text):
        if int(k) == len(out) + 1:
            out.append(float(v))
    return out


def ppl_paired(q8_log, f16_log):
    q, f = running_ppl(q8_log.read_text(errors="replace")), running_ppl(Path(f16_log).read_text(errors="replace"))
    n = min(len(q), len(f))
    if n < 2:
        return {"status": f"not enough chunks (q8 {len(q)}, f16 {len(f)})"}
    # cumulative mean NLL after k chunks = ln PPL_k, so chunk k's mean NLL = k ln P_k - (k-1) ln P_(k-1)
    per = lambda p: [(k + 1) * math.log(p[k]) - k * math.log(p[k - 1]) if k else math.log(p[0]) for k in range(n)]  # noqa: E731
    d = [a - b for a, b in zip(per(q), per(f))]
    m, se = stx.mean(d), stx.stdev(d) / math.sqrt(n)
    fin = re.findall(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", q8_log.read_text(errors="replace"))
    return {"status": "ok", "chunks": n, "q8_final": [float(x) for x in fin[-1]] if fin else None,
            "f16_ref": "EXP-K0001 tensor f16 6.0822 +/- 0.17388 (" + str(f16_log) + ")",
            "ppl_ratio_q8_over_f16": round(q[n - 1] / f[n - 1], 5),
            "mean_chunk_dnll": round(m, 5), "se_chunk_dnll": round(se, 5),
            "dnll_95ci": [round(m - 1.96 * se, 5), round(m + 1.96 * se, 5)],
            "max_abs_chunk_dnll": round(max(abs(x) for x in d), 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = next(Path(a.run).rglob("manifest.json")).parent
    d = root / "diag"
    steps = {r["name"]: r for r in json.loads((d / "steps.json").read_text())[1:]}
    P = {n: proc(d, r) if r.get("status") == "ok" and r["op"] == "bench" else None for n, r in steps.items()}
    res = {"run": str(root), "step_status": {n: r.get("status") for n, r in steps.items()},
           "gate": steps.get("a1_f16", {}).get("gate"),
           "processes": {n: p for n, p in P.items() if p},
           "E2_kv_q8": process_abba("E2", [P.get("a1_f16"), P.get("a2_f16")], [P.get("k1_q8"), P.get("k2_q8")]),
           "E3_p2p": process_abba("E3", [P.get("a1_f16"), P.get("a2_f16")], [P.get("p1_p2p"), P.get("p2_p2p")]),
           "E1_ubatch": ubatch_abba(P.get("ubatch"))}
    ppl = steps.get("ppl_q8")
    log = d / f"{ppl['i']:02d}_ppl_q8.log" if ppl else None
    res["E2_ppl_q8"] = ppl_paired(log, K0001_PPL_LOG) if log and log.exists() else {"status": (ppl or {}).get("status")}
    if ppl:
        res["E2_ppl_q8"].update({k: ppl.get(k) for k in ("seconds_per_pass", "ppl", "ppl_stderr", "rc")})
    out = Path(a.out or root)
    out.mkdir(parents=True, exist_ok=True)
    (out / "kag02b-analysis.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("step_status",)}, indent=1))
    for k in ("E2_kv_q8", "E3_p2p", "E1_ubatch"):
        r = res[k]
        print(k, r.get("status"), r.get("io", {}).get("ok"), r.get("clock"))
        for t, c in list((r.get("tests") or {}).items()) + [(f"{t} /GHz", c) for t, c in (r.get("per_ghz") or {}).items()]:
            if "A" in c:
                print(f"  {t:>14}: A {c['A']['mean']:8.2f} (sd {c['A']['sd']:.2f})  B {c['B']['mean']:8.2f} (sd {c['B']['sd']:.2f})"
                      f"  delta {c['delta']:+8.2f} ({c['delta_pct']:+.2f} %)  2sd {c['two_sd']:.2f}  sig {c['significant']}")
    print("E2_ppl_q8", json.dumps(res["E2_ppl_q8"]))


if __name__ == "__main__":
    main()
