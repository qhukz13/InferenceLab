# START HERE: Inference Lab handoff (2026-12-10)

**Migration status: PREPARED, not complete.** Morphy is installed, the bridge is verified read-only, and this package is written. Still pending: the Colab session's handoff, the provider verification, and worker creation. Kaggle CLI auth is done (`qhukz13`).

## What this project is
Hardware-specific LLM inference research. The aim is the most **measured** speed and usable model capacity on 1× T4 (Colab), 2× T4 (Kaggle) and, later, a 4 GB Pascal desktop. Research comes first; existing open-source code is reused; every claim needs raw evidence; quality is preserved. The primary model is **Qwen4-35B-A3B** (MoE, Q4).

- Repo: `/home/qhukz/Projects/InferenceLab`, branch `main`, local only (no remote).
- Rules for every agent: `CLAUDE.md` / `AGENTS.md`.

## Read in this order
1. `handoff/PROJECT_CONTEXT.md`: full mission, method, research candidates.
2. `handoff/CURRENT_STATE.md`: what is verified, in progress, blocked or unknown.
3. `handoff/HARDWARE_PROFILES.md`: all three platforms and the Qwen4 memory budget.
4. `handoff/RESEARCH_OBJECTIVES.md`: questions per platform, techniques, success criteria.
5. `handoff/ROADMAP.md`: milestones and the task board (IDs, owners, acceptance, budgets).
6. `handoff/DECISIONS.md`: decisions so far (D-01…D-12).
7. `handoff/ORCHESTRATOR_INSTRUCTIONS.md`: your role, first-session checklist, migration sequence, git and review rules.
8. `handoff/COLAB_WORKER.md`, `handoff/KAGGLE_WORKER.md`: worker briefs to hand out.
9. `handoff/DASHBOARDS.md`: the 3 Morphy cards to build.
10. `handoff/COLAB_SESSION_HANDOFF_REQUEST.md`: what the active Colab session will deliver (`handoff/COLAB_SESSION_HANDOFF.md` once written).

Reference docs:
- `docs/MORPHY_RESEARCH.md`: Morphy capabilities, bridge, plans, and the Codex/colab-mcp blocker.
- `docs/COLAB_SETUP.md`, `docs/KAGGLE_SETUP.md`: platform workflows.
- `docs/MODEL_SELECTION.md`: Qwen4 tensor breakdown.
- `docs/HARDWARE_REPORT.md`: Colab measurements.
- `benchmarks/METHODOLOGY.md`: the shared benchmark method and experiment record format.

## Your next steps
1. ORC-01: verify Morphy in the installed version and update `docs/MORPHY_RESEARCH.md`.
2. Propose the final provider assignment to the user (D-12: Colab→Claude, Kaggle→Codex or Antigravity).
3. Wait for Session A's handoff → ORC-02.
4. Create the workers in their own copies.
5. ORC-03: dashboards.
6. Start KAG-01 (Kaggle auth is ready) once the Kaggle worker exists.

Don't start GPU experiments yourself; workers run them within budget.

## Bootstrap prompt for the new Morphy Assistant session
> You are the Lead Research Engineer and Orchestrator of Inference Lab, a hardware-specific LLM inference research project at `/home/qhukz/Projects/InferenceLab` (git, branch `main`, local only). Read `/home/qhukz/Projects/InferenceLab/handoff/START_HERE.md` and every file it lists before doing anything else. That package is your complete context; the previous Claude sessions' chats are not available to you.
>
> Then do ORC-01 from `handoff/ORCHESTRATOR_INSTRUCTIONS.md`:
> - Verify, in this installed Morphy, the providers, the `morph-ctl.mjs` bridge, "Work in its own copy" worktrees (branch names and paths), and whether a Claude chat in a worktree loads colab-mcp.
> - Report back with:
>   - (1) the project state in 10 lines;
>   - (2) the verified Morphy capabilities vs documented-only vs unsupported;
>   - (3) your recommended provider assignment for the Colab and Kaggle workers, with evidence;
>   - (4) what you need from me.
>
> Constraints:
> - Don't create worker chats, change Morphy settings, start GPU work or touch the active Colab session until I confirm.
> - Stay on Morphy Freemium; $0 budget.
> - No pushes and no destructive git.
> - Never present estimates as measurements.
