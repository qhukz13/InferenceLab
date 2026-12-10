# Project state

_Last updated: 2026-12-10_

## Done
- Local env inspected (see `docs/COLAB_SETUP.md`).
- `colab` MCP server registered (local scope, pinned `b9ab389`), healthy.
- Own git repo for InferenceLab (branch `main`).
- `scripts/colab_probe.py`: env + hardware + bounded GPU microbench + llama.cpp build-state probe → `/content/inferencelab/probe.json`.
- `scripts/bootstrap-colab.sh`: non-destructive resume of the `/content/llama.cpp` CUDA sm75 build (only bench/cli/server targets, background, log in `/content/inferencelab/build.log`; `status` arg to check).

## Blocked on user
- Start a NEW Claude Code session in `~/Projects/InferenceLab` (old server pid 16233 is spent after the scratch tab took the handshake). The `$BROWSER` hook now opens the T4 notebook directly; see `docs/COLAB_SETUP.md`.

## Next (in order)
1. Call `open_colab_browser_connection`; record advertised tool names in COLAB_SETUP.md.
2. Write both scripts into `/content/inferencelab/scripts/` via cells; run probe; save output to `results/hw/probe-<date>.json`; write `docs/HARDWARE_REPORT.md` + `profiles/colab-t4.json`.
3. Run bootstrap (resume build). While it compiles (~expect tens of minutes on 2 vCPU), do research locally (Phase 2) and pick the Tier A model.
4. Smoke test + `llama-bench` baseline on a 1–4B GGUF (pp512/tg128, 3 reps), then 7–8B.
5. Verify the actual name/specs of the "Qwen 35B-A3B" MoE target before any large download.

## Open questions
- Does the token fragment work on an existing notebook URL (vs the scratch `empty.ipynb`)?
- Is CUDA toolkit / nvcc present in this Colab image, and which version?
