"""Shared llama-bench runner for all hardware profiles.

Runs each config of a suite as a separate llama-bench process (so one OOM does
not kill the batch), samples GPU memory/power and host RSS while it runs, and
writes one machine-readable record per config.

Usage:
  python benchmarks/run_llama_bench.py --bin DIR --model PATH --suite SUITE.json --out DIR [--only NAME,...]

Suite format (see benchmarks/suites/*.json):
  {"common": ["-r", "3", "-fa", "1"], "configs": [{"name": "layer", "args": ["-sm", "layer"]}, ...]}
"""
import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path


def gpu_sample():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,power.draw,utilization.gpu,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        rows = []
        for line in out.strip().splitlines():
            i, mem, pw, util, temp = [x.strip() for x in line.split(",")]
            rows.append({"gpu": int(i), "mem_mib": float(mem), "power_w": float(pw) if pw not in ("[N/A]", "") else None,
                         "util": float(util), "temp_c": float(temp)})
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

    def run(self):
        while not self.stop.is_set():
            for r in gpu_sample():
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
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    suite = json.loads(Path(a.suite).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    summary = []
    for cfg in suite["configs"]:
        if only and cfg["name"] not in only:
            continue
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


if __name__ == "__main__":
    main()
