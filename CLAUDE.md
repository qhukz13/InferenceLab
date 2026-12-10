# InferenceLab

Hardware-specific LLM inference research. Primary target: Google Colab Tesla T4 (SM75, 15 GiB VRAM, ~12 GiB RAM, 2 vCPU). Secondary: home desktop (Xeon E5-2670, 32 GB RAM, GTX 1050 Ti SM61 4 GB).

Read `docs/PROJECT_STATE.md` first — it is the resume point after context resets or runtime loss.

## Rules
- The dev host (this Void Linux box, no NVIDIA GPU) is NOT an inference target. All GPU work runs in Colab via the `colab` MCP server (see `docs/COLAB_SETUP.md`).
- `/content` in Colab is ephemeral: copy results back into `results/` and commit after each meaningful experiment.
- No measured number without a raw log in `results/`. Mark estimates as estimates.
- $0 budget: no paid APIs, no Colab keep-alive, no quota circumvention. Ask before mounting Google Drive.
- Don't commit model weights, build artifacts or secrets. Don't push without asking.
- Bounded experiment batches (≤10 experiments / ≤30 GPU-minutes) before checking in with the user.
- CUDA 13 dropped Pascal (sm_61): desktop builds need CUDA ≤ 12.x. T4 (sm_75) is still supported by CUDA 13.
