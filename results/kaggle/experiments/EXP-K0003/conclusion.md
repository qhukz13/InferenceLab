# EXP-K0003 (KAG-02b run 1): I/O gate for `-sm tensor -lm none -lzm off`

**Verdict: GATE FAILED by its pre-registered rule, so the batch stopped as instructed. The re-analysis shows the failure is a measurement artifact: decoding was I/O-free.** (pending orchestrator review)

- Only step 1 ran. Steps 2–8 (P2P ×3, ubatch, KV q8_0, PPL q8_0, graphs off) were skipped. E1–E4 have no data.
- GPU time: the script ran 5.9 min (21:49:41Z → 21:55:37Z, `manifest.json`). The kernel went from push at 21:49:52Z to COMPLETE (polled at 21:56:19Z) in **≤ 6.5 GPU-min**.
- Raw data: `results/kaggle/run/20261211-215626Z/`. Record: `metadata.json`, `benchmark.json` (`steps[1].tests[*].io`, `io_inner`, `io_gates`), `logs.txt`.

## Design
- **The single process:** `llama-bench -sm tensor -ngl 99 -fa 1 -lm none -lzm off -t 2 -ctk f16 -ctv f16 -p 512 -n 128 -d 0,8192 -r 3`, with NCCL_DEBUG to a file.
  - It ran right after the model download, with 0 % of the PLE table in the page cache (`steps.json` before-state).
- **Gate rule:**
  - Every tg test window must be ≤ 100 disk reads/s (`/proc/diskstats`, 1 s host sampler, `diag/host.csv`). Otherwise all later steps are skipped.
  - A window ran from the test's `test_time` to the next test's `test_time`. For the process's last test it ended at `test_time + sum(samples) × (n+1)/n + 1 s`.
  - pp windows were recorded but not gated.

## Results (t/s, mean ± sd over 3 reps)
| test | t/s | samples | outer-window reads/s (gate) | inner-window reads/s (6 × 1 s) |
|---|---|---|---|---|
| pp512 | 1393.86 ± 4.59 | 1389.2, 1394.0, 1398.4 | 635 (load tail, 31.7 MB/s), not gated | – (timed part 1.1 s) |
| tg128 | 53.37 ± 0.37 | 52.97, 53.68, 53.47 | 5 | 3 (max 11 in one second) |
| pp512@d8192 | 1194.97 ± 73.06 | 1155.3, 1150.3, 1279.3 | 2, not gated | – |
| tg128@d8192 | 50.81 ± 0.24 | 50.55, 50.86, 51.03 | **208 → gate failed** | **0** (max 0) |

- **Monitor:**
  - median busy SM clock 1365 MHz (GPU0) / 1417.5 MHz (GPU1);
  - power-cap throttle (0x4) in 40 of 42 busy samples per GPU;
  - peak VRAM 11 273 MiB per GPU;
  - peak RSS 13 002 MiB (the PLE table is in anonymous RAM);
  - max 67 / 66 °C.
- **Load:** 31.9 GB read in 132 s at a flat ~252 MB/s (21:52:55Z → 21:55:08Z; `rusage` inblock = 33.05 GB). After the process, 65.6 % of the PLE range was in the page cache, left over from the sequential load.
- **This session's P2P:** torch peer access False in both directions, `nvidia-smi topo -p2p r/w` = NS, and NCCL used `SHM/direct/direct` on every channel (`diag/nccl.301.log`). The E3 steps would have been skipped by `require_peer_access` anyway. In EXP-K0002, 40 min earlier on the same machine shape, peer access was True.

## Why the gate failed (`diag/host.csv`, per-second)
- **Decoding ends at ~21:55:33Z.** User CPU drops 104 → 51 → 10 in the samples at 21:55:34–35Z.
- **llama-bench exits at 21:55:34–35Z.** cgroup memory.current falls 29.1 → 28.1 → 17.2 GiB as the 12 GiB of anonymous memory is freed. Process wall time is 160.9 s from 21:52:54Z.
- **The reads come after that.** The 1 s interval ending at 21:55:36.1Z has 2239 reads/s, 64 MB/s and 1399 major faults. That one interval is all of the 208 reads/s in the tg128@d8192 window (t0 21:55:25Z → t1 21:55:36.1Z).
  - Every second inside the test had 0 reads.
  - The counters are system-wide, so I could not identify which process did these reads.
- **Why the window was too long.** The end estimate for a process's last test overshot the real test end by ~2 s:
  - the `(n+1)/n` factor assumes a full-length warmup, but the tg warmup is 1 token;
  - `test_time` is truncated to whole seconds;
  - plus the +1 s margin.
  - Tests that are followed by another test end at the next `test_time` and are not affected.
- **Inner window.** These are host intervals that lie inside `[test_time + 1 s, test_time + sum(samples)]`, which is surely inside the timed reps. tg128 shows 3 reads/s and tg128@d8192 shows 0. Replaying the fixed gate (below) on this run's data gives PASS.

## Findings
1. **Decoding with `-sm tensor -lm none -lzm off` is I/O-free** at d0 and d8192 (inner windows 0–3 reads/s), one process.
   - This is the tensor half of the EXP-K0002 caveat ("shown on ONE cold layer process").
   - It is evidence from a post-hoc window, not from the pre-registered gate. Whether that counts is the orchestrator's call.
2. **pp512 at d0 overlaps the end of the load.** Its window caught the load's last sequential reads (21:55:06–07Z: 167 → 32 MB/s), as EXP-K0002 step 9 predicted.
   - Its 3 reps are tight (sd 0.3 %), and the warmup absorbed the overlap.
   - It is not gated by design.
3. **Observation only, not a claim:** these numbers are above EXP-K0002's I/O-free tensor runs.
   - EXP-K0002: 1193–1196 / 50.2–50.3 t/s at 1275–1290 MHz. Here: 1393.9 / 53.4 t/s.
   - The busy clock differs by more than 5 % (D-16), and this is a different session with no ABBA.
   - Per GHz [E]: pp is ~+7.5 % (1002 vs 932 t/s/GHz) and tg is ~−2 % (38.4 vs 39.2). So the tg difference is the clock; the pp difference is unexplained. It might be `-lm none` (weights and PLE not mmapped), but that would need an ABBA of `-lm none` against mmap in one session.
4. **pp512@d8192 is noisy:** rep 3 is 1279 vs 1150–1155, with no I/O in the window. The cause is unknown. A depth-8192 prefill comparison needs more reps or ABBA.

## Fix (committed, not run)
- **Gate:** `kaggle/run_main.py` `test_io` now also records an **inner** window per test. The gate requires ≥ 3 inner 1 s intervals per tg test and ≤ 100 reads/s on them.
  - The outer windows stay in the record as information.
- **Tests:**
  - the stub harness passes when I/O-free and fails when reads are injected;
  - replaying it on this run's `host.csv` gives PASS.
- **Record builder:** `kaggle/make_diag_record.py` writes `io_inner` per test.

## Next (needs orchestrator approval)
- Re-run KAG-02b unchanged except for the gate fix: same config, `max_run_min` 27, ≈ 23 GPU-min [E].
- P2P B steps run only if the session has peer access. This one did not.
- Experiment IDs shift because K0003 went to this gate run: ubatch → K0004, KV q8_0 → K0005, P2P → K0006, graphs → K0007.
