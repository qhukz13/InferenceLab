# Roadmap and task board

Status values: READY · IN_PROGRESS · BLOCKED · REVIEW · ACCEPTED · REJECTED · DONE. The orchestrator owns this file. Workers report status changes to the orchestrator; they don't edit this board.
Branch names follow Morphy's "own copy" convention `morphy/<chat name>` (verify the exact name after creating each copy).

## Milestones
| ID | Milestone | Owner | Status |
|---|---|---|---|
| M0 | Morphy migration: orchestrator up, Session A handoff merged, workers active | Orchestrator | IN_PROGRESS (orchestrator + both workers live; done when both confirm their environment with evidence) |
| COL-01 | Colab single-T4 baseline: build done, Tier A smoke, `single-gpu-small` suite, `docs/BASELINE_REPORT.md` (Colab) | Colab Worker (inherits from Session A) | IN_PROGRESS (Colab Worker `chat-mxi0t272`) |
| KAG-01 | Dual-T4 baseline: Qwen4-35B-A3B Q4 fully GPU-resident, layer vs row vs tensor, comm analysis | Kaggle Worker | DONE (EXP-K0001: Qwen4-35B-A3B Q4 fully GPU-resident on 2× T4; tensor split 51.7 t/s) |
| RES-01 | Research report + compatibility matrix (T4 and Pascal columns) | split by track; orchestrator merges | READY |
| COL-02 / KAG-02 | First bounded optimization batch on each platform (≤10 experiments / ≤30 GPU-min) | workers | after 01 |
| DESK-00 | Desktop discovery | later | not started |

## Tasks
| Task | Worker | Objective | Depends on | Deliverables | Acceptance | Compute budget | Status |
|---|---|---|---|---|---|---|---|
| ORC-01 | Orchestrator | Verify Morphy providers, bridge, worktrees, MCP in worktrees; finalize D-12 | — | `docs/MORPHY_RESEARCH.md` updated with installed-version facts | every capability marked verified / unsupported | none | DONE (2026-12-10, D-15) |
| ORC-02 | Orchestrator | Merge Session A's handoff into `handoff/CURRENT_STATE.md` | Session A handoff | updated state, Colab runtime facts | no [?] left that Session A could answer | none | DONE (2026-12-10) |
| ORC-03 | Orchestrator | Build the 3 dashboard cards (`handoff/DASHBOARDS.md`) | ORC-01 | cards + telemetry JSON + refresh scripts | no invented values; stale data marked | none | DONE (mission-control UX 2026-12-11) |
| COL-01a | Colab | Finish the llama.cpp CUDA build at `/content/llama.cpp` (or confirm finished) | Session A handoff | build log, `llama-bench --version` | binaries run on GPU | ≤45 min build | DONE (build 42db93ea2 verified, real 83m35s; results/colab/col01a-build-verify-*.txt) |
| COL-01b | Colab | Tier A smoke test + `single-gpu-small` suite (≥3 reps) | COL-01a | `results/colab/baseline/…` raw JSON, BASELINE_REPORT section | correct output; variance reported | ≤20 GPU-min | ACCEPTED (EXP-C0001: FA d0 INCONCLUSIVE, FA d4096 faster; PPL 8.2554; merge pending) |
| COL-01c | Colab | Tier B (7–8B) and Tier C (12–14B) GPU-resident baselines | COL-01b | same | same | ≤30 GPU-min | ACCEPTED (EXP-C0002 9B, EXP-C0003 14B) |
| COL-01e | Colab | Prebuilt sm_75 binaries instead of an 84-min rebuild per runtime | COL-01a | `results/colab/plans/prebuilt-binaries.md` | equivalence re-run of EXP-C0001 4B within noise | ~5 GPU-min check | ASSET PUBLISHED (prerelease llamacpp-42db93ea2-sm75-cu130-r1, sha256 762b2a69…, user-approved 2026-12-11); ~5 GPU-min equivalence check pending Colab quota |
| COL-01d | Colab | Qwen4-35B-A3B with `-ncmoe`: memory feasibility on 12 GiB RAM | COL-01b | feasibility note + numbers or a documented failure | no swap/OOM thrash; honest result | ≤30 GPU-min | BLOCKED (Colab GPU quota; EXP-C0004 plan v2 calibrated on K0001, merged) |
| KAG-01a | Kaggle | Auth + `scripts/kaggle.sh push build`; verify the `kernel_sources` mount path and disk | user token | build output tarball, build log | tarball contains `llama-bench`, sm_75 | ~45 GPU-min | DONE (CPU-only build, 0 GPU-min) |
| KAG-01b | Kaggle | Run EXP-K0001 (`kaggle/configs/run-qwen4-35b-a3b-q4km.json`): probe, comm sweep, smoke, split suite, perplexity | KAG-01a | `results/kaggle/run/<ts>/` | all stages ok or failures explained; peak VRAM/GPU recorded | ~40 GPU-min | ACCEPTED (EXP-K0001, 12.7 GPU-min) |
| KAG-01c | Kaggle | Analyze: split trade-offs, comm overhead, max context; write the Kaggle baseline report | KAG-01b | `docs/BASELINE_REPORT.md` (Kaggle) | orchestrator review of claims | none | DONE (EXP-K0001 conclusion + EXP-K0002 diagnosis) |
| KAG-02a | Kaggle | Diagnose layer-split bimodality, re-measure P2P | KAG-01b | EXP-K0002 | mechanism with evidence | ≤30 GPU-min | ACCEPTED (EXP-K0002, 17.7 GPU-min: disk-bound PLE reads, fix `-lm none -lzm off`) |
| KAG-02b | Kaggle | llama-bench knobs on tensor split (ubatch, NCCL P2P, graphs) per `kaggle/KAG-02-plan.md` | KAG-02a | EXP-K0003.. | ABBA, I/O gate | ≤30 GPU-min | DONE (28.2 GPU-min: EXP-K0003 gate artifact; EXP-K0005 KV q8_0 and EXP-K0006 NCCL P2P both neutral → rejected; EXP-K0004 ubatch not run, EXP-K0007 graphs dropped) |
| KAG-02c | Kaggle | llama-server + MTP | KAG-02b | plan | | ~26 GPU-min [E] | PLANNED (awaits user check-in) |
| RES-01a | Kaggle | Multi-GPU-capable engines on sm_75 (vLLM/SGLang TP, ExLlamaV3 multi-GPU, TensorRT-LLM) | — | section in `docs/COMPATIBILITY_MATRIX.md` | source-checked, not README-only | none | READY |
| RES-01b | Colab | Single-GPU/Turing engines and kernels (ik_llama.cpp, ExLlamaV2/V3, MLC, Basalt + Qwen4-Basalt, llama-modchip) | — | same | same | none | REVIEW (docs/COMPATIBILITY_MATRIX.md Colab section) |
| RES-01c | Orchestrator (later: desktop) | Hybrid/offload engines (KTransformers, PowerInfer, Fiddler, moe-hot-layers) with Pascal compatibility | — | same | same | none | READY (low priority) |
