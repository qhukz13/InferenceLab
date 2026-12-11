"""Derived numbers for this experiment's conclusion.md (COL-01c; identical copy in EXP-C0002 and EXP-C0003).
Run from anywhere: python3 results/colab/experiments/EXP-C000N/analysis.py > .../analysis.json
Inputs are the raw runner files in bench/ only (round<k>/<cfg>.json and <cfg>.gpu.csv, bench/summary.json).

Per-test clock windows: llama-bench stamps each test with test_time (UTC, 1 s resolution, set before its warmup).
Test i of a config covers [test_time_i, test_time_{i+1}); the last test runs until the end of that config's gpu.csv.
Only busy samples count (util > 50 %, the runner's definition). Boundary samples of the next/previous test can leak in
(1 s stamp resolution vs 0.5 s sampling), so the per-test medians are approximate; the runner's own
monitor.median_sm_mhz_busy mixes prefill (~1 GHz) and decode (~0.55 GHz) samples of all four tests."""
import json, statistics
from datetime import datetime, timezone
from pathlib import Path

D = Path(__file__).parent
TESTS = ["pp512", "tg128", "pp512@d4096", "tg128@d4096"]
CFGS = ["fa_on", "fa_off"]


def key(b):
    return (f"pp{b['n_prompt']}" if b["n_gen"] == 0 else f"tg{b['n_gen']}") + (f"@d{b['n_depth']}" if b["n_depth"] else "")


def epoch(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def rows(p):
    out = []
    for line in p.read_text().splitlines()[1:]:
        t, g, mem, pw, util, temp, sm, thr = line.split(",")
        out.append({"t": float(t), "mem": float(mem), "w": float(pw), "util": float(util), "temp": float(temp),
                    "sm": None if sm == "None" else float(sm), "thr": thr})
    return out


rounds = sorted(p.name for p in (D / "bench").glob("round*"))
res = {"model_size_bytes": None, "per_round": {}, "clock_windows": {}, "abba": {}, "power": {}}
for rn in rounds:
    res["per_round"][rn] = {}
    for c in CFGS:
        j = json.loads((D / "bench" / rn / f"{c}.json").read_text())
        res["model_size_bytes"] = j["llama_bench"][0]["model_size"]
        csv = rows(D / "bench" / rn / f"{c}.gpu.csv")
        stamps = [(key(b), epoch(b["test_time"])) for b in j["llama_bench"]]
        res["per_round"][rn][c] = {key(b): {"tps": round(b["avg_ts"], 2), "sd": round(b["stddev_ts"], 2), "test_time": b["test_time"]}
                                   for b in j["llama_bench"]}
        res["per_round"][rn][c]["_runner_monitor"] = {k: j["monitor"][k] for k in ("median_sm_mhz_busy", "min_sm_mhz_busy",
                                                                                     "throttle_reasons_busy", "peak_gpu_mem_mib",
                                                                                     "peak_gpu_mem_delta_mib", "max_power_w", "max_temp_c")}
        for i, (k, t0) in enumerate(stamps):
            t1 = stamps[i + 1][1] if i + 1 < len(stamps) else csv[-1]["t"] + 1
            w = [r for r in csv if t0 <= r["t"] < t1 and r["util"] > 50 and r["sm"] is not None]
            res["clock_windows"].setdefault(c, {}).setdefault(k, {})[rn] = {
                "busy_samples": len(w),
                "sm_mhz_median": statistics.median(r["sm"] for r in w) if w else None,
                "power_w_median": round(statistics.median(r["w"] for r in w), 2) if w else None,
                "temp_c_range": [min(r["temp"] for r in w), max(r["temp"] for r in w)] if w else None,
                "sw_power_cap_0x4": sum(r["thr"].endswith("4") for r in w)}
        busy = [r for r in csv if r["util"] > 50]
        res["power"].setdefault(c, {})[rn] = {"busy": len(busy), "with_0x4": sum(r["thr"].endswith("4") for r in busy),
                                             "other_reasons": sorted({r["thr"] for r in busy} - {"0x0000000000000004"})}

agg = {(s["config"], s["test"]): s for s in json.loads((D / "bench" / "summary.json").read_text())}
for t in TESTS:
    on, off = agg[("fa_on", t)], agg[("fa_off", t)]
    clk = {c: statistics.mean(res["clock_windows"][c][t][rn]["sm_mhz_median"] for rn in rounds) for c in CFGS}
    clk_diff = 100 * (clk["fa_on"] - clk["fa_off"]) / clk["fa_off"]
    d = on["tps"] - off["tps"]
    res["abba"][t] = {"fa_on": [on["tps"], on["stddev"], on["spread_pct"]], "fa_off": [off["tps"], off["stddev"], off["spread_pct"]],
                      "_fields": "[mean of rounds, stddev = max(within, between), between-run spread %]",
                      "delta_pct": round(100 * d / off["tps"], 1), "beyond_2x_larger_sd": abs(d) > 2 * max(on["stddev"], off["stddev"]),
                      "sm_mhz_median_mean_of_rounds": {c: round(clk[c], 1) for c in CFGS},
                      "sm_clock_diff_pct": round(clk_diff, 1), "clock_confounded_gt5pct": abs(clk_diff) > 5,
                      "decode_below_10pct_noise_rule": t.startswith("tg") and abs(100 * d / off["tps"]) < 10}

res["clock_normalized"] = {"_note": "derived, approximate: per-round t/s divided by that test window's median busy SM clock "
                                    "(t/s per GHz); tests whether between-run spread and FA deltas are explained by clock"}
for t in TESTS:
    per = {c: [round(1000 * res["per_round"][rn][c][t]["tps"] / res["clock_windows"][c][t][rn]["sm_mhz_median"], 2) for rn in rounds]
           for c in CFGS}
    res["clock_normalized"][t] = {**per, "fa_on_over_fa_off_pct": round(100 * (statistics.mean(per["fa_on"]) / statistics.mean(per["fa_off"]) - 1), 1),
                                  "spread_pct": {c: round(100 * (max(v) - min(v)) / statistics.mean(v), 1) for c, v in per.items()}}

ms = res["model_size_bytes"]
res["decode_bandwidth_estimate_E"] = {
    "_note": "[E] t/s x llama-bench model_size, assuming every weight byte is read once per token (ignores KV/recurrent state reads)",
    **{f"{c} {t}": round(agg[(c, t)]["tps"] * ms / 1e9, 1) for c in CFGS for t in ("tg128", "tg128@d4096")}}
print(json.dumps(res, indent=1))
