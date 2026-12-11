# EXP-K0002 (KAG-02a): why `-sm layer` looked bimodal in EXP-K0001

**Verdict: ACCEPTED (mechanism), with two of five predictions refuted** (pending orchestrator review).
- **The slow state is disk-bound reading of the lazily mapped PLE table, and it is not a split-mode effect.** Every slow test ran while the disk served ~2 000–2 200 random reads/s (prefill) or ~520–730/s (decode, = 16 per token), at 42–50 % iowait. Every fast test had 0–56 reads/s; `layer_cold_nolazy` and `tensor_t2_a` are the two exceptions noted below.
- Tensor split was hit as often as layer split.
- **What was wrong in my prediction:** "the rows were cached before the process started" does not make a process fast.
  - The container's 30 GiB memory limit includes the page cache.
  - Each model load streams ~20 GiB of GPU-side weights through that cache, and can push the PLE rows out again before the timed run starts.
- `-lm none -lzm off` (PLE read into RAM at load) removes the effect.

Run: kernel `inferencelab-run` v2. Pushed 2026-12-11T21:08:08Z; script 21:08:14–21:25:46Z; kernel log span 0–1059 s, so **≈ 17.7 GPU-min**. Status COMPLETE (checked 21:27:42Z). llama.cpp `42db93ea2` (the CPU-built sm_75 tarball from KAG-01a), model `ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9` Q4_K_M, 30.64 GiB, byte sizes checked, downloaded at 211 MB/s. Raw files: `results/kaggle/run/20261211-212745Z/il/`. Record: `benchmark.json` (one row per step, with `test_io` = host-sampler rates inside each llama-bench test window), `quality.json`, `logs.txt`, `metadata.json`.

## Design
- 19 steps, run as one llama process each, in a fixed order: `-p 512 -n 128 -r 3 -fa 1 -ngl 99`, depth 0.
- "evict" = `fsync` + `posix_fadvise(DONTNEED)` on the 3 model files only.
- Evidence recorded per step:
  - page-cache residency of the PLE range and of each file (`mincore`), before and after;
  - rusage of the process tree;
  - the runner's GPU CSV (SM clock, power, throttle);
  - a 1 s `/proc` sampler (`diag/host.csv`).
- PLE location: `results/kaggle/prep/ple-location-2026-12-11.log`. It is 10.73 GiB in file 2, and llama.cpp logs `lazy read enabled` (`diag/18_ppl_tensor_cold.log`).

## Results (t/s, llama-bench mean ± sd over 3 reps; I/O = disk reads/s during the test window)
| # | step | PLE cached before | pp512 | tg128 | I/O pp / tg | major faults | GB read by process | load+run s | state |
|---|---|---|---|---|---|---|---|---|---|
| 2 | tensor_cold | 0 % | 137.0 ± 1.3 | 40.17 ± 0.06 | 2195 / 733 | 12 066 | 21.7 | 111.5 | **slow** |
| 3 | tensor_warm | 1.4 % | 124.6 ± 1.5 | 38.72 ± 0.43 | 2117 / 665 | 16 606 | 18.6 | 58.9 | **slow** |
| 5 | layer_cold | 0 % | 833.4 ± 8.8 | 49.56 ± 0.09 | 28 / 48 | 121 | 21.6 | 71.2 | fast |
| 6 | layer_warm_a | 1.4 % | 127.9 ± 0.2 | 36.41 ± 0.68 | 2068 / 686 | 8 266 | 18.0 | 71.5 | **slow** |
| 7 | layer_warm_b | 1.4 % | 778.4 ± 30.8 | 49.49 ± 0.25 | 56 / 38 | 2 860 | 4.8 | 35.7 | fast |
| 9 | layer_cold_nolazy (`-lm none -lzm off`) | 0 % | 911.8 ± 3.7 | 49.61 ± 0.09 | 317* / 1 | 162 | 32.9 | 109.4 | fast |
| 10 | tensor_t2_a | 26 %† | 1031.6 ± 2.7 | 50.18 ± 0.22 | 152 / 1 | 7 482 | 20.9 | 55.2 | fast‡ |
| 11 | tensor_t4_a | 1.4 % | 180.0 ± 5.7 | 41.17 ± 0.24 | 1963 / 517 | 13 646 | 15.1 | 68.2 | **slow** |
| 12 | tensor_t4_b | 1.4 % | 1195.7 ± 5.3 | 50.26 ± 0.51 | 0 / 3 | 325 | 0.2 | 19.8 | fast |
| 13 | tensor_t2_b | 1.4 % | 1193.2 ± 3.6 | 50.31 ± 0.58 | 0 / 0 | 16 | 0.0 | 18.7 | fast |
| 14 | layer_t4_a | 1.4 % | 865.6 ± 2.8 | 49.55 ± 0.11 | 34 / 5 | 8 | 0.0 | 17.5 | fast |
| 15 | layer_t4_b | 1.4 % | 847.1 ± 1.2 | 49.49 ± 0.21 | 0 / 2 | 0 | 0.0 | 17.4 | fast |
| 16 | layer_t2_c | 1.4 % | 860.5 ± 8.0 | 49.60 ± 0.02 | 0 / 1 | 3 | 0.0 | 17.5 | fast |

Notes on the table:
- \* The prefill window overlaps the end of the 109 s load. Decode had 1 read/s.
- † Left over from the `-lm none` step, which read the whole file through the cache.
- ‡ Prefill −14 % against steps 12/13 (see "Unexplained").
- "PLE cached 1.4 %" is exactly the set of rows llama-bench's fixed token stream touches. `std::rand()` is never seeded, so the stream is identical in every process.
- Busy SM clocks are in `benchmark.json` (`monitor`). All tests hit the 70 W cap.

Perplexity, wikitext-2 `-c 512 --chunks 8`, `-sm tensor` (`quality.json`):
- cold: **11.33 s/pass**;
- "warm": **12.04 s/pass**;
- both are I/O-bound, ~2 000–2 500 reads/s during passes in `diag/host.csv`;
- PPL 7.1645 ± 0.4195, identical in both runs. 8 chunks is a timing probe, not a quality figure; EXP-K0001 used 32 chunks.

## Predictions
| # | prediction | result |
|---|---|---|
| P1 | tensor is as slow as layer when PLE is evicted | **partly.** `tensor_cold` was slow (137 / 40.2). But `layer_cold`, also evicted, was fast, so the state at process start doesn't decide it (see "Unexplained") |
| P2 | warm processes are fast in both modes | **refuted.** `tensor_warm`, `layer_warm_a` and `tensor_t4_a` were slow with the rows cached beforehand. Their loads re-read 15–19 GB and the timed tests then read PLE rows from disk |
| P3 | a cold start with `-lm none -lzm off` is fast | **confirmed:** 911.8 ± 3.7 / 49.61 ± 0.09, 1 read/s during decode. Cost: a 109 s load (32.9 GB read) and 12.2 GiB RSS (PLE in anonymous RAM) |
| P4 | `-t 4` vs `-t 2` changes warm throughput by < 5 % | **confirmed.** Only the steps without disk reads are compared: tensor t4 1195.7 / 50.26 vs t2 1193.2 / 50.31 (+0.2 % / −0.1 %); layer t4 865.6, 847.1 / 49.55, 49.49 vs t2 860.5 / 49.60. Both are within ±2 % and within 2× sd for decode. Not a strict ABBA: the I/O-bound processes had to be excluded |
| P5 | a cold perplexity run is much slower than a warm one | **refuted.** Both runs were I/O-bound (11.33 vs 12.04 s/pass) |

## Findings
1. **Mechanism (direct evidence).**
   - The PLE table `per_layer_token_embd` is 10 986 MiB, lazily mmapped with `MADV_RANDOM`. Each token gathers 16 rows on 16 random 4 KiB pages.
   - When those pages aren't cached, the disk's random-read rate becomes the throughput:
     - prefill: ~2 100 reads/s ÷ 16 ≈ 130 tokens/s, against 124–180 t/s measured;
     - decode: ~16 extra reads per token, i.e. +4–8 ms/token (36–41 t/s instead of ~50).
   - The disk delivers ~252 MB/s sequentially (a flat ceiling during every load) and ~2 000–2 600 random reads/s.
2. **Both split modes are affected.** Tensor was slow in 3 of 6 llama-bench processes (and in both perplexity runs), layer in 1 of 7. EXP-K0001's layer round 1 (122 / 35.1) and its layer perplexity (12.59 s/pass) were this state.
   - EXP-K0001's tensor numbers came from processes that found their rows cached. Its tensor perplexity (3.14 s/pass) ran right after the layer perplexity had cached the same wikitext rows.
3. **Why "warm" didn't help (memory pressure).**
   - The cgroup limit is 30 GiB (`probe.json`), and `memory.current` sat at 28–30 GiB during every load (`host.csv`).
   - The model is 30.6 GiB. Its GPU-side part (~20 GiB) is read through the page cache on every load. Non-model page cache took 17 GiB after the download, falling to 9 GiB by the end.
   - So a load can evict the previous process's PLE rows and even its own early weight pages: "warm" loads re-read 15–19 GB.
   - From step 12 on, the non-model cache had shrunk enough for the whole working set (~20.1 GiB) to stay cached. Loads then read 0–0.2 GB, and every test was fast.
   - Whether a given process is slow therefore depends on the cache history of the session, not on its own settings.
4. **Fix: `-lm none -lzm off`.** The PLE goes into anonymous RAM, so throughput no longer depends on the cache. The price is ~110 s per load (the whole 33 GB file is read) and 12.2 GiB RSS, which fits under 30 GiB.
   - This matters most for serving real text: new n-grams hash to new rows, so default lazy mode on Kaggle keeps hitting the disk. Both perplexity runs here were I/O-bound.
5. **Layer vs tensor without I/O** (same session, adjacent steps 12–16; not ABBA-paired; GPU0 busy clock in layer mode 915–1222 MHz vs ~1280 in tensor, so this is indicative):
   - prefill: tensor 1193–1196 vs layer 847–866 (**+38–41 %**);
   - decode: 50.3 vs 49.5–49.6 (**+1.5 %**).
   - D-19 (tensor baseline) stands on prefill; decode is nearly equal.
   - EXP-K0001's tensor numbers (1253 ± 41 / 51.7 ± 1.0) are within 2× sd of this session's I/O-free tensor runs.
6. **P2P and comm** (`comm.json`, `comm.log`):
   - This session had P2P: torch peer access True both ways; `nvidia-smi topo -p2p r/w` OK; PHB; driver 580.178.04, the same as EXP-K0001, which had no P2P. Availability is per session.
   - P2P 9.89 GB/s at 256 MiB (host-staged 6.36).
   - Small messages: P2P 15.4 µs at 4 KiB vs host-staged 12.0 µs. P2P only wins from ~2 MiB up.
   - NCCL 2.28.3 still used `SHM/direct` for the tensor-split AllReduce (`isAllDirectP2p 0`, `diag/nccl.588.log`).
7. **KV size** (loader log): two KV buffers, 20 + 10 MiB, for 4 × 512 tokens, so **≈ 15 KiB/token** in f16 for this hybrid model.

## Unexplained / caveats
- **`layer_cold`:** PLE was 0 % cached at its start, yet its tests ran with no disk reads, so the rows were cached by the time its timed run started. The before/after snapshots can't show when they were read. The steps don't resolve this; it doesn't change finding 1.
- **`tensor_t2_a`:** prefill was 14 % below steps 12/13 at equal clocks with little I/O (152 reads/s). Decode was normal. It ran right after the `-lm none` step had filled the cache with the whole file; reclaim activity is possible but not shown.
- **Host disk stats:** these sum only `sd*/vd*/nvme*` whole disks, and their ~252 MB/s load ceiling accounts for less than the per-process `ru_inblock` totals. The absolute load-phase volumes come from rusage; the test-window rates come from `host.csv`.
- **Methodology** (for the orchestrator): for this model on Kaggle, a llama.cpp number is only valid if its test window shows no disk reads, or if it runs with `-lm none -lzm off`.
