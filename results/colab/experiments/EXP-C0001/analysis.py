"""Derived numbers for EXP-C0001 conclusion.md (run from the repo root: python3 results/colab/experiments/EXP-C0001/analysis.py).
Inputs are the raw files in this folder only. Clock windows are approximate (from llama-bench test_time stamps and the
memory/utilisation signature in gpu_clocks_part2.csv); they cover run 2 (bench_rev) only, the CSV was not recorded for run 1."""
import json, statistics
from pathlib import Path

D = Path(__file__).parent
def load(p):
    r = json.loads((D / p).read_text())
    out = {}
    for b in r["llama_bench"]:
        k = (f"pp{b['n_prompt']}" if b["n_gen"] == 0 else f"tg{b['n_gen']}") + (f"@d{b['n_depth']}" if b["n_depth"] else "")
        out[k] = (b["avg_ts"], b["stddev_ts"], b["samples_ts"])
    return out, r["monitor"]

runs = {"run1_on_first": {"fa_on": load("bench/fa_on.json"), "fa_off": load("bench/fa_off.json")},
        "run2_off_first": {"fa_on": load("bench_rev/fa_on/fa_on.json"), "fa_off": load("bench_rev/fa_off/fa_off.json")}}
tests = ["pp512", "tg128", "pp512@d4096", "tg128@d4096"]
res = {"per_run": {}, "abba": {}}
for rn, cfgs in runs.items():
    res["per_run"][rn] = {}
    for t in tests:
        on, off = cfgs["fa_on"][0][t], cfgs["fa_off"][0][t]
        d = on[0] - off[0]; sig = abs(d) > 2 * max(on[1], off[1])
        res["per_run"][rn][t] = {"fa_on": round(on[0], 2), "fa_on_sd": round(on[1], 2), "fa_off": round(off[0], 2), "fa_off_sd": round(off[1], 2),
                                 "delta_pct": round(100 * d / off[0], 1), "beyond_2sd": sig}
for t in tests:
    on = [runs[r]["fa_on"][0][t][0] for r in runs]; off = [runs[r]["fa_off"][0][t][0] for r in runs]
    res["abba"][t] = {"fa_on_mean": round(statistics.mean(on), 2), "fa_on_range": [round(min(on), 2), round(max(on), 2)],
                      "fa_off_mean": round(statistics.mean(off), 2), "fa_off_range": [round(min(off), 2), round(max(off), 2)],
                      "delta_pct": round(100 * (statistics.mean(on) - statistics.mean(off)) / statistics.mean(off), 1),
                      "between_run_spread_pct_fa_on": round(100 * (max(on) - min(on)) / statistics.mean(on), 1),
                      "between_run_spread_pct_fa_off": round(100 * (max(off) - min(off)) / statistics.mean(off), 1)}

rows = []
for line in (D / "gpu_clocks_part2.csv").read_text().splitlines()[1:]:
    f = [x.strip() for x in line.split(",")]
    rows.append({"t": f[0].split()[1], "sm": int(f[1].split()[0]), "w": float(f[3].split()[0]), "temp": int(f[4]),
                 "util": int(f[5].split()[0]), "reason": f[7]})
WIN = {"run2 fa_off tg128 d0": ("21:04:21.0", "21:04:28.9"), "run2 fa_off tg128@d4096": ("21:04:33.6", "21:04:42.4"),
       "run2 fa_on tg128 d0": ("21:04:46.0", "21:04:54.8"), "run2 fa_on tg128@d4096": ("21:04:59.5", "21:05:07.7")}
res["clock_windows"] = {}
for k, (a, b) in WIN.items():
    w = [r for r in rows if a <= r["t"] <= b]
    res["clock_windows"][k] = {"samples": len(w), "sm_mhz_median": statistics.median(r["sm"] for r in w),
                               "sm_mhz_range": [min(r["sm"] for r in w), max(r["sm"] for r in w)],
                               "power_w_median": statistics.median(r["w"] for r in w), "temp_c_range": [min(r["temp"] for r in w), max(r["temp"] for r in w)],
                               "reasons": sorted({r["reason"] for r in w})}
busy = [r for r in rows if r["util"] >= 90]
res["busy_samples"] = {"n": len(busy), "with_sw_power_cap_0x4": sum(r["reason"].endswith("4") for r in busy),
                       "reasons_seen_all": sorted({r["reason"] for r in rows}), "sm_mhz_idle_max": max(r["sm"] for r in rows),
                       "temp_c_max": max(r["temp"] for r in rows), "power_w_max_sample": max(r["w"] for r in rows)}
print(json.dumps(res, indent=1))
