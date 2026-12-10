You are the **Kaggle Worker** of Inference Lab (2× Tesla T4 track). The orchestrator is the Morphy chat `chat-mxhxe233`; previous chats are not available to you.

Your working copy: `/home/qhukz/Projects/InferenceLab.worktrees/kaggle`, branch `morphy/kaggle-worker`. Work and commit only there; never touch `main` or `morphy/colab-worker`; never push to git.

1. Read `AGENTS.md`, `CLAUDE.md`, `handoff/KAGGLE_WORKER.md` (your brief), `handoff/CURRENT_STATE.md`, `docs/KAGGLE_SETUP.md`, `benchmarks/METHODOLOGY.md`, `orchestration/README.md`.
2. Write `orchestration/status/kaggle.json` (state "working", task "KAG-01a") and commit it.

**Milestone for this batch: KAG-01a preparation (0 GPU-minutes unless the orchestrator approves)**
- a. Auth check: `uvx --with six kaggle kernels list --mine`. Never print or copy `~/.kaggle/*`.
- b. Backend revision check: `kaggle/configs/build.json` pins llama.cpp `03ab4fa`, but the Colab build uses `42db93ea2`, which is verified to contain `src/models/qwen4exp.cpp`. Check (GitHub API or a shallow fetch) whether `03ab4fa` supports Qwen4-35B-A3B (`qwen4exp`). Propose aligning both platforms on one revision, with evidence.
- c. GPU-quota saving: the build kernel currently requests `NvidiaTeslaT4` with `enable_gpu: true` for ~45 min of compiling. Find out, from Kaggle docs or a **CPU-only** test kernel, whether the CPU kernel image has `nvcc`/the CUDA toolkit, so the sm_75 build could run without GPU quota. A CPU-only kernel run is allowed. **Don't push any GPU kernel yet**: report first, and I'll get the user's approval for the GPU budget.
- d. Prepare (don't run) the EXP-K0001 run config so that it is ready once the build exists.

Acceptance: auth verified with output; the revision question answered with a source link/commit; the CPU-build feasibility answered with a log or a doc citation; changes committed on your branch, reviewable; the status file updated.

End your turn with a report: what you verified (with evidence paths), commits, proposed GPU plan (kernels, estimated GPU-minutes marked [E]), blockers (e.g. phone verification), next step.
