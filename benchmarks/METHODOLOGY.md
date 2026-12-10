# Benchmark methodology (shared by all hardware profiles)

Same harness, same suites, same metrics on Colab T4, Kaggle 2x T4 and the desktop. Only the hardware profile and the suite selection change.

## Harness
- `tools/hw_probe.py` - environment + hardware snapshot, run at the start of every session (hardware can differ between sessions).
- `tools/gpu_comm_bench.py` - inter-GPU copy latency/bandwidth sweep, 4 KiB-256 MiB, P2P vs host-staged (multi-GPU only).
- `benchmarks/run_llama_bench.py` - runs each suite config as its own `llama-bench` process, samples `nvidia-smi` (mem, power, temp, util) and host RSS every 0.5 s, writes one JSON per config plus `summary.json`.
- `tools/gguf_header.py` - tensor-size breakdown from GGUF headers (HTTP range reads; no download) for memory planning.

## Metrics
| Metric | Source |
|---|---|
| Prefill t/s (`pp512`) | llama-bench |
| Decode t/s (`tg128`) | llama-bench |
| Decode at depth (`tg128@d4096`) and prefill at depth | llama-bench `-d` |
| Peak VRAM per GPU, delta over idle | nvidia-smi sampling |
| Peak host RSS | /proc/PID/status sampling |
| Max power / temp, mean GPU util | nvidia-smi sampling |
| Wall time incl. model load | runner |
| TTFT, end-to-end latency | llama-server/completion timings (later suite) |
| Quality | `llama-perplexity` on fixed wikitext-2 chunks + deterministic prompt set (`tests/`) |

## Rules
- `-r 3` minimum; report mean ± stddev as given by llama-bench. A difference smaller than 2x the larger stddev is "no difference".
- **Run order and power caps (added 2026-12-10 after EXP-C0001).** On a 70 W-capped T4, whichever config runs second ran up to 20 % slower in decode at depth 0, while the within-run sd was ≤2 %. llama-bench's sd therefore understates the real uncertainty. Rules for any A-vs-B comparison:
  - Run with `--abba 2` or more (forward then reversed config order). The aggregate `summary.json` reports `stddev = max(within-run sd, between-run sd)`, `spread_pct` and the per-run means; use that `stddev` for the 2× rule.
  - Every config now has `<name>.gpu.csv` (0.5 s samples: SM clock, power, temperature, throttle reasons) and `monitor.median_sm_mhz_busy` / `throttle_reasons_busy`. Report the median busy SM clock next to every t/s number. When the clocks of A and B differ by more than 5 %, say so; the comparison is then confounded.
  - Until a platform has a measured between-run spread, treat decode differences below ~10 % on Colab T4 as noise.
- Every number in a report links to the raw JSON under `results/`.
- Same model file (repo + revision + quant) and same llama.cpp revision when comparing configs. Different quants / models are never compared as equal workloads.
- Cold vs warm: llama-bench warms up by default; model-load time is reported separately as wall time.
- Single-user latency is the priority (`-b`/`-ub` defaults, batch 1 decode). Throughput (batched) is a separate suite.
- Failed configs (OOM, timeout, bad output) are recorded with status, never silently dropped.
- A split mode or optimization is accepted only if perplexity on the fixed chunks matches the reference config within noise.

## Platform notes
- Kaggle: models go to local disk outside `/kaggle/working` (outputs there are saved with the notebook version). Results go to `/kaggle/working/il/` and are fetched with `kaggle kernels output`.
- Colab: results in `/content/inferencelab/`, copied back via MCP cell output.
- Desktop: CUDA <= 12.x for Pascal sm_61 (CUDA 13 dropped Pascal).

## Experiment record (shared by all platforms)
One folder per experiment: `results/<platform>/experiments/EXP-<C|K|D><NNNN>/` (C = Colab, K = Kaggle, D = desktop).
- `metadata.json`:

  ```
  {id, platform_profile, hypothesis, date, git_rev, backend: {name, rev, build_flags},
   model: {repo, revision, file, quant}, commands: [...], context, sampling, reps,
   baseline_ref, changed: "config|code: …"}
  ```

- `benchmark.json`: the runner output (`run_llama_bench.py` per-config JSON + `summary.json`), with variance.
- `quality.json`:

  ```
  {perplexity: {dataset, ctx, chunks, value}, tasks: {suite, passed, total}, holdout: {...}}
  ```

- `logs.txt`: stderr tails and smoke-test output.
- `conclusion.md`: observed gain or regression, side effects, verdict (ACCEPTED / REJECTED / INCONCLUSIVE) and why.

Failed experiments keep their folder. The orchestrator reviews significant claims before they are marked ACCEPTED.
