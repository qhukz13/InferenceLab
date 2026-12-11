# EXP-K0006 (KAG-02b E3): NCCL P2P vs SHM for `-sm tensor` on 2× T4

**Verdict: REJECTED, no measurable gain** (pending orchestrator review).
- `NCCL_P2P_LEVEL=SYS` did switch the tensor-split AllReduce from SHM to P2P in a session with peer access.
- pp512 moved −0.62 % and tg128 +0.72 %, both well inside 2 sd. The prediction of a prefill speed-up > 2 sd is refuted.
- Clock caveat: the busy clocks of the ABBA processes spread 7.4 % (> 5 %). Per GHz the differences are −0.64 % and +0.70 %, also inside 2 sd.

- Raw data: `results/kaggle/run/20261211-223037Z/` (KAG-02b run 2; steps `a1_f16`, `p1_p2p`, `p2_p2p`, `a2_f16`).
- Record files: `benchmark.json`, `analysis.json` (D-16 ABBA, per-GHz view; made by `kaggle/analyze_kag02b.py`), `logs.txt` (NCCL transport lines), `metadata.json`.
- GPU time is shared with EXP-K0005: run 2 used ≤ 21.7 GPU-min.

## Design
- **One process per step,** all with `-sm tensor -ngl 99 -fa 1 -lm none -lzm off -t 2` and NCCL_DEBUG=INFO to `diag/nccl.<pid>.log`.
  - A = default environment. A1 and A2 are the f16 processes shared with EXP-K0005; their d0 tests come first in the process.
  - B = `NCCL_P2P_LEVEL=SYS`, pp512/tg128 at d0, `-r 3`.
- **Order A1 P1 (K1 K2) P2 A2.** A and P are each symmetric around the middle.
- **Peer access this session:** torch `peer_access` True both ways, `nvidia-smi topo -p2p r/w` OK, PHB topology, 9.89 GB/s P2P vs 6.38 GB/s host-staged at 256 MiB (`comm.json`).
  - The B steps were set to skip without peer access. That would have happened in run 1 (EXP-K0003), where the session had none.
- **Transport check (NCCL logs).** PIDs are in step order: 387 = A1, 985 = P1, 1507 = K1, 2115 = K2, 2723 = P2, 3245 = A2.
  - P1 and P2 log `NCCL_P2P_LEVEL set by environment to SYS` and `via P2P/direct pointer` on every channel.
  - All the other processes use `via SHM/direct/direct`.
- **I/O:** every inner tg window was 0 reads/s. The A1 gate passed.

## Results (t/s; arm mean of two processes; sd = max(within, between), D-16)
| test | A default/SHM (A1, A2) | B P2P (P1, P2) | Δ | 2 sd | per GHz Δ [E] (2 sd) |
|---|---|---|---|---|---|
| pp512 | 1330.00 (1368.98, 1291.03) | 1321.78 (1342.09, 1301.48) | −8.22 (−0.62 %) | 110.22 | −0.64 % (2.1 %) |
| tg128 | 52.66 (53.69, 51.62) | 53.04 (53.46, 52.63) | +0.38 (+0.72 %) | 2.92 | +0.70 % (4.6 %) |

- **Median busy SM clock** (mean of the two GPUs): A1 1410, P1 1380, P2 1342.5, A2 1312.5 MHz. Spread 7.4 %. Process means track the clock (A1 > P1 > P2 > A2 for pp512).
- **Peak VRAM:** P processes 11 175 MiB per GPU vs A 11 273 MiB. That's because P ran only d0 tests (smaller context), not because of P2P.

## Why no gain (interpretation, not measured here)
- **Decode** sends small messages: EXP-K0002's comm bench showed host-staged copies ≤ 256 KiB are as fast as P2P, and a single-token AllReduce is latency-bound.
- **pp512** sends larger AllReduces, but they are a small share of prefill time on T4s at the 70 W cap. An AllReduce profile (nsys, or NCCL timing) would show their share. It wasn't run.

## Caveats
- **The 7.4 % clock spread breaks the plan's 5 % rule.** The per-GHz view is supplementary and assumes linear clock scaling.
- **One session, d0 only,** 2 processes per arm.
- **P2P availability changes per session** (True, False, True over three sessions this evening). Any P2P-dependent setting would be unreliable on Kaggle anyway.

## What this means
Keep the NCCL defaults. P2P is not worth a config flag on Kaggle 2× T4 for `-sm tensor`.
