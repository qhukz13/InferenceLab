# InferenceLab

Hardware-specific LLM inference research. Targets: Colab 1x Tesla T4 (single-GPU), Kaggle 2x Tesla T4 (multi-GPU, primary for 30-35B MoE), later a home desktop (Xeon E5-2670, 32 GB RAM, GTX 1050 Ti SM61 4 GB). Profiles: `handoff/HARDWARE_PROFILES.md`.

Entry point for new agents: `handoff/START_HERE.md` (orchestrator and workers; see also `AGENTS.md`). `docs/PROJECT_STATE.md` is the active Colab session's live log until its handoff.

## Rules
- The dev host (this Void Linux box, no NVIDIA GPU) is NOT an inference target. GPU work runs in Colab via the `colab` MCP server (`docs/COLAB_SETUP.md`) or as Kaggle batch kernels via the official CLI (`docs/KAGGLE_SETUP.md`).
- `/content` in Colab is ephemeral: copy results back into `results/` and commit after each meaningful experiment.
- No measured number without a raw log in `results/`. Mark estimates as estimates.
- $0 budget: no paid APIs, no Colab keep-alive, no quota circumvention. Ask before mounting Google Drive.
- Don't commit model weights, build artifacts or secrets. Remote: `origin` = https://github.com/qhukz13/InferenceLab (**public**). Only the orchestrator pushes (main + worker branches, after review); workers never push. No force-push.
- **README.md is kept current.** After every merge into `main` and every big step (a milestone done, a new accepted result, a platform or backend change), update `README.md` in the same push: platform status table, "Measured so far" (accepted numbers only, each linked to its record; flag estimates and caveats), reproduction steps if they changed. Only the orchestrator edits it; workers report what should change.
- Bounded experiment batches (≤10 experiments / ≤30 GPU-minutes) before checking in with the user.
- CUDA 13 dropped Pascal (sm_61): desktop builds need CUDA ≤ 12.x. T4 (sm_75) is still supported by CUDA 13.
