"""Shared llama-bench runner for all hardware profiles.

Runs each config of a suite as a separate llama-bench process (so one OOM does
not kill the batch), samples GPU memory/power and host RSS while it runs, and
writes one machine-readable record per config.

Usage:
  python benchmarks/run_llama_bench.py --bin DIR --model PATH --suite SUITE.json --out DIR [--only NAME,...] [--abba N]

--abba N runs the suite N times, alternating forward/reversed config order (ABBA), each
round in OUT/round<k>/, and writes an aggregate OUT/summary.json with the between-run
spread. Needed on power-capped GPUs (T4, 70 W) where run order shifts results (EXP-C0001).
Every config also gets <name>.gpu.csv (0.5 s nvidia-smi samples incl. SM clock and
throttle reasons).

Suite format (see benchmarks/suites/*.json):
  {"common": ["-r", "3", "-fa", "1"], "configs": [{"name": "layer", "args": ["-sm", "layer"]}, ...]}
"""
import argparse
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path


def gpu_sample():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,power.draw,utilization.gpu,temperature.gpu,"
                              "clocks.sm,clocks_throttle_reasons.active", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        rows = []
        num = lambda x: float(x) if x not in ("[N/A]", "", "N/A") else None  # noqa: E731
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            i, mem, pw, util, temp = f[:5]
            sm, thr = (f[5], f[6]) if len(f) >= 7 else ("", "")
            rows.append({"gpu": int(i), "mem_mib": float(mem), "power_w": num(pw), "util": float(util),
                         "temp_c": float(temp), "sm_mhz": num(sm), "throttle": thr or None})
        return rows
    except Exception:  # noqa: BLE001
        return []


def rss_mib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except Exception:  # noqa: BLE001
        return 0
    return 0


class Monitor(threading.Thread):
    def __init__(self, pid, period=0.5):
        super().__init__(daemon=True)
        self.pid, self.period, self.stop = pid, period, threading.Event()
        self.peak_gpu_mib, self.peak_rss_mib, self.max_power_w, self.max_temp_c = {}, 0.0, {}, {}
        self.util = {}
        self.samples = []  # (t, row) for the per-config CSV and clock stats

    def run(self):
        while not self.stop.is_set():
            now = round(time.time(), 2)
            for r in gpu_sample():
                self.samples.append((now, r))
                g = r["gpu"]
                self.peak_gpu_mib[g] = max(self.peak_gpu_mib.get(g, 0), r["mem_mib"])
                if r["power_w"] is not None:
                    self.max_power_w[g] = max(self.max_power_w.get(g, 0), r["power_w"])
                self.max_temp_c[g] = max(self.max_temp_c.get(g, 0), r["temp_c"])
                self.util.setdefault(g, []).append(r["util"])
            self.peak_rss_mib = max(self.peak_rss_mib, rss_mib(self.pid))
            self.stop.wait(self.period)

    def summary(self, baseline):
        return {
            "peak_gpu_mem_mib": self.peak_gpu_mib,
            "peak_gpu_mem_delta_mib": {g: v - baseline.get(g, 0) for g, v in self.peak_gpu_mib.items()},
            "peak_rss_mib": round(self.peak_rss_mib, 1),
            "max_power_w": self.max_power_w,
            "max_temp_c": self.max_temp_c,
            "mean_util_pct": {g: round(sum(v) / len(v), 1) for g, v in self.util.items() if v},
            **self.clock_stats(),
        }

    def clock_stats(self):
        """SM clock and throttle reasons while the GPU was busy (util > 50 %)."""
        by = {}
        for _, r in self.samples:
            if r["util"] > 50:
                by.setdefault(r["gpu"], []).append(r)
        sm = {g: [r["sm_mhz"] for r in v if r["sm_mhz"]] for g, v in by.items()}
        thr = {}
        for g, v in by.items():
            c = {}
            for r in v:
                if r["throttle"]:
                    c[r["throttle"]] = c.get(r["throttle"], 0) + 1
            thr[g] = c
        return {"busy_samples": {g: len(v) for g, v in by.items()},
                "median_sm_mhz_busy": {g: statistics.median(v) for g, v in sm.items() if v},
                "min_sm_mhz_busy": {g: min(v) for g, v in sm.items() if v},
                "throttle_reasons_busy": thr}

    def write_csv(self, path):
        lines = ["t,gpu,mem_mib,power_w,util_pct,temp_c,sm_mhz,throttle"]
        lines += [f"{t},{r['gpu']},{r['mem_mib']},{r['power_w']},{r['util']},{r['temp_c']},{r['sm_mhz']},{r['throttle']}"
                  for t, r in self.samples]
        Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--abba", type=int, default=1, help="rounds, alternating config order (default 1 = plain run)")
    a = ap.parse_args()
    suite = json.loads(Path(a.suite).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    configs = [c for c in suite["configs"] if not only or c["name"] in only]
    if a.abba <= 1:
        run_round(a, suite, configs, out)
        return
    rounds = []
    for k in range(a.abba):
        order = configs if k % 2 == 0 else configs[::-1]
        print(f"\n##### round {k + 1}/{a.abba}: {[c['name'] for c in order]}", flush=True)
        rounds.append(run_round(a, suite, order, out / f"round{k + 1}"))
    agg = []
    for cfg in configs:
        tests = []
        for rnd in rounds:
            for row in rnd:
                if row["config"] == cfg["name"] and "tps" in row and row["test"] not in tests:
                    tests.append(row["test"])
        for t in tests:
            runs = [row for rnd in rounds for row in rnd if row["config"] == cfg["name"] and row.get("test") == t and "tps" in row]
            means = [row["tps"] for row in runs]
            within = max(row["stddev"] for row in runs)
            between = statistics.stdev(means) if len(means) > 1 else 0.0
            m = statistics.mean(means)
            agg.append({"config": cfg["name"], "test": t, "tps": round(m, 2),
                        "stddev": round(max(within, between), 2),  # conservative: the larger of the two
                        "within_run_sd_max": round(within, 2), "between_run_sd": round(between, 2),
                        "spread_pct": round(100 * (max(means) - min(means)) / m, 1) if m else None,
                        "runs": [round(x, 2) for x in means], "n_runs": len(means)})
        if not tests:
            agg.append({"config": cfg["name"], "test": "-", "status": "no successful round"})
    (out / "summary.json").write_text(json.dumps(agg, indent=2))
    print("\n##### aggregate (tps = mean of rounds; stddev = max(within, between))", flush=True)
    for r in agg:
        if "tps" in r:
            print(f"  {r['config']:>12} {r['test']:>14}: {r['tps']:8.2f} ± {r['stddev']:.2f}  spread {r['spread_pct']} %  runs {r['runs']}", flush=True)


def run_round(a, suite, configs, out):
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for cfg in configs:
        cmd = [str(Path(a.bin) / "llama-bench"), "-m", a.model, "-o", "json", *suite.get("common", []), *cfg["args"]]
        print(f"\n=== {cfg['name']}: {' '.join(cmd)}", flush=True)
        base = {r["gpu"]: r["mem_mib"] for r in gpu_sample()}
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        mon = Monitor(p.pid); mon.start()
        try:
            stdout, stderr = p.communicate(timeout=a.timeout)
            status = "ok" if p.returncode == 0 else f"exit {p.returncode}"
        except subprocess.TimeoutExpired:
            p.kill(); stdout, stderr = p.communicate(); status = "timeout"
        mon.stop.set(); mon.join()
        wall = round(time.time() - t0, 1)
        if status != "ok" and ("out of memory" in stderr.lower() or "failed to allocate" in stderr.lower()):
            status = "oom"
        try:
            bench = json.loads(stdout) if status == "ok" else []
        except json.JSONDecodeError:
            bench, status = [], "bad-json"
        rec = {"name": cfg["name"], "cmd": cmd, "status": status, "wall_s": wall,
               "monitor": mon.summary(base), "llama_bench": bench,
               "env": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}}
        (out / f"{cfg['name']}.json").write_text(json.dumps(rec, indent=2))
        (out / f"{cfg['name']}.stderr.log").write_text(stderr[-200_000:])
        mon.write_csv(out / f"{cfg['name']}.gpu.csv")
        for b in bench:
            kind = f"pp{b['n_prompt']}" if b.get("n_gen", 0) == 0 else f"tg{b['n_gen']}"
            if b.get("n_depth"):
                kind += f"@d{b['n_depth']}"
            row = {"config": cfg["name"], "test": kind, "tps": round(b["avg_ts"], 2), "stddev": round(b["stddev_ts"], 2)}
            summary.append(row)
            print(f"  {kind:>14}: {row['tps']:8.2f} ± {row['stddev']:.2f} t/s", flush=True)
        if not bench:
            summary.append({"config": cfg["name"], "test": "-", "status": status})
            print(f"  {status}; tail:\n{stderr[-1500:]}", flush=True)
        print(f"  peak GPU MiB {mon.peak_gpu_mib}  peak RSS {mon.peak_rss_mib:.0f} MiB  wall {wall}s", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
