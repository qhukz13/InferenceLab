# Handoff request for the active Colab session (Session A)

The user sends the text below to the running Colab Claude session once it reaches a stable point. It doesn't need to finish the research. It only needs to preserve its work.

---

**Please prepare a handoff. Inference Lab is moving to a Morphy-based team: a new orchestrator plus a new Colab worker will continue your work.** Don't start new long experiments. Finish or safely pause what's running, then:

1. **Commit everything to `main`** in `/home/qhukz/Projects/InferenceLab`. New worktrees start from the last commit, so uncommitted work is lost to them. Don't commit weights, build artifacts or secrets. Don't push.
2. Write **`handoff/COLAB_SESSION_HANDOFF.md`** with:
   - **Completed work**, and the commit hashes for it. Current branch and HEAD; `git status` must be clean.
   - **Colab MCP:** the exact tool names advertised after connecting (also fill in the verification checklist in `docs/COLAB_SETUP.md`), what worked, and any quirks such as long-running cells or output size.
   - **Runtime state at handoff:** runtime still alive?
     - What's in `/content`: `/content/llama.cpp` revision, build status, `ls build/bin`, `/content/inferencelab/build.log` tail, build time.
     - Models in `/content/models` with repo, revision and size.
     - pip packages you installed.
   - **Notebook state:** notebook name, which cells matter, anything a new connection must re-run first.
   - **Dependency versions:** nvcc, cmake, gcc, torch, llama.cpp revision and CMake flags.
   - **Experiments and benchmarks:** each with command, raw output path in the repo (copy raw JSON/logs into `results/colab/…` and commit them), reps, and variance. List failed experiments too.
   - **Known issues and limitations**, e.g. the suspended tmux build, slow `fattn.cu` / `gated-delta-net-mma.cu`, RAM limits.
   - **Exact reproduction commands** from a fresh runtime.
   - **Recommended next tasks**, in order, plus the next experiment you'd run.
   - Anything in `handoff/CURRENT_STATE.md` marked **[?]** that you can answer.
3. Update `docs/PROJECT_STATE.md` with a final line "Handoff written: `handoff/COLAB_SESSION_HANDOFF.md` @ <commit>".
4. Reply with the commit hash and a 5-line summary. Then stay idle: don't disconnect the notebook or delete `/content` files. The user will close this session after the orchestrator reviews the handoff, and the new worker re-registers colab-mcp for its own worktree.

---
