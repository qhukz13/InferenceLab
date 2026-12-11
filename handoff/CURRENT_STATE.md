# Current state (updated 2026-12-10 ~20:40 UTC by the Morphy orchestrator; ORC-02 merged Session A's handoff)

Legend: **[V]** verified by a command or file in this repo · **[U]** user-reported · **[E]** estimate · **[?]** unknown; must come from the Colab session's handoff.

## Repository [V]
- Path: `/home/qhukz/Projects/InferenceLab`. It's its own git repo (the parent `~/Projects` is a separate repo with no commits; ignore it).
- Branch `main`, no other branches, one worktree, no remote, nothing pushed. Check the latest with `git log --oneline`.
- Commits: `8502fc3` Phase 0 → `bf0d50c` Colab MCP hook → `2362d60` Kaggle pipeline → `08ee97b` roadmap/profiles → `31c1938` (**Session A**: MCP verified, build restarted, Tier A model) → `82610f4` handoff package → this update. Session A commits to the same `main` checkout.

## Sessions
| Session | Where | Status |
|---|---|---|
| **A: Colab** ("Colab connection and project state") | Claude Desktop, cwd = repo `main` checkout | **Handed off** (`9ec9207`, `handoff/COLAB_SESSION_HANDOFF.md`). The user must close it before the Colab Worker connects: it may still hold the single-use colab-mcp handshake |
| **B: Kaggle/planning** (wrote this package) | Claude Desktop | Ends after this handoff |
| **Orchestrator** | Morphy, Claude chat `chat-mxhxe233` (Opus 5.5), cwd = repo `main` checkout | Active since 2026-12-10 ~19:16 UTC. **Counts as 1 of the 3 Freemium agents** (it's a normal chat, not Morphy's built-in assistant) |
| Morphy | AppImage, vault mode (`~/Documents/Morphy Vault`) | No worker chats yet: provider decision pending (see `docs/MORPHY_RESEARCH.md` → Verified in the installed app) |

## Components
| Component | Files | Status |
|---|---|---|
| Colab MCP | `scripts/colab-mcp-browser.sh`, `docs/COLAB_SETUP.md`; local-scope config in `~/.claude.json` for `/home/qhukz/Projects/InferenceLab` (pinned `googlecolab/colab-mcp@b9ab389`, env `BROWSER` hook + `COLAB_NOTEBOOK_URL`) | **[V] working** (Session A, `31c1938`). Tools after connect: `add_code_cell`, `add_text_cell`, `update_cell`, `run_code_cell` (**blocks until the cell finishes**, so start long jobs with `nohup … &` and poll), `get_cells`, `move_cell`, `delete_cell`. File transfer via `%%writefile` is verified by md5. The server is single-use per process. Gotchas are listed in `docs/COLAB_SETUP.md` |
| Hardware probe | `tools/hw_probe.py` | [V] ran on Colab. Multi-GPU branch (Kaggle) untested |
| Colab build resume | `scripts/bootstrap-colab.sh` | Written; whether Session A used it **[?]** |
| Colab llama.cpp build | `/content/llama.cpp` @ `42db93ea2` (2026-12-10; **has `qwen4exp`** [V]), CMake: CUDA ON, sm 75, Release, `GGML_NATIVE=ON`, `BUILD_SHARED_LIBS=ON`, `GGML_CUDA_FA=ON`; nvcc 13.0.88, gcc 13.3, cmake 3.31.10 | **Session A handoff [V]: build running at 19:11 UTC** (pid 17564, 18 %, 43 CUDA objects, `-j2`, targets bench/cli/server/perplexity/gguf-split); est. done 19:30–19:50 [E]. Whether it finished, and whether the runtime survived, is **[?]** until the Colab Worker checks (`bootstrap-colab.sh status`). The earlier "slow `fattn.cu`" claim was wrong: the old build was suspended in tmux (state `T`); those units take ~1–2 min. History: at probe time (18:37 UTC): unfinished (67 objects, no CUDA lib/llama-bench). Session A's own log (`docs/PROJECT_STATE.md`, ~18:45 UTC): an earlier full build was found **suspended in tmux**, killed, and **restarted via `bootstrap-colab.sh`** (bench/cli/server/perplexity/gguf-split only, log `/content/inferencelab/build.log`). Slow units: `fattn.cu`, `gated-delta-net-mma.cu`. Completion **[?]** |
| Colab models | `/content/models/Qwen3.5-4B-Q4_K_M.gguf` (ggml-org, 3 032 091 584 B, size checked against HF; Tier A, same gated-delta-net family as Qwen4) | per Session A's log **[U/session]**; still present only if the runtime wasn't recycled |
| Shared bench harness | `benchmarks/run_llama_bench.py`, `benchmarks/suites/*.json`, `benchmarks/METHODOLOGY.md` | [V] tested against a fake llama-bench only. **Never run on a GPU** |
| GPU comm bench | `tools/gpu_comm_bench.py` | Written, **never run** |
| GGUF budget tool | `tools/gguf_header.py` | [V] used for the Qwen4 breakdown (`results/models/qwen4-35b-a3b-Q4_K_M-ggml-org.json`) |
| Kaggle pipeline | `tools/kaggle_pack.py`, `kaggle/{build,run}_main.py`, `kaggle/configs/*.json`, `scripts/kaggle.sh`, `docs/KAGGLE_SETUP.md` | Packing [V] locally; Kaggle CLI 2.2.5 runs via `uvx --with six kaggle` [V]. **Never pushed.** Auth verified (user `qhukz13`); ready for KAG-01a |
| Profiles | `profiles/colab-t4.json` (from probe), `profiles/kaggle-dual-t4.json` (user-measured, including 9.89 GB/s P2P) | [V]/[U] |
| Model selection | `docs/MODEL_SELECTION.md` | Qwen4 identity and tensor sizes [V]; memory fit [E] |
| Morphy research | `docs/MORPHY_RESEARCH.md` | docs + local read-only checks [V] |
| Research candidates | `handoff/PROJECT_CONTEXT.md` table | All 11 repos exist and are active (checked 2026-12-10 via GitHub API; licenses MIT/Apache-2.0, TensorRT-LLM NOASSERTION). **No hands-on evaluation yet** |

## Benchmark results
- Hardware microbenchmarks only (Colab probe; Kaggle P2P from the user).
- **No LLM inference benchmark has been run on any platform yet** [V, Session A handoff §6].

## Blockers
1. ~~Kaggle API token~~ **Resolved 2026-12-10**: token in `~/.kaggle/access_token` and username `qhukz13` in `~/.kaggle/username` (both chmod 600, never commit). `kaggle kernels list --mine` authenticates [V]. Phone verification (needed for GPU + internet in kernels) is still unverified: the first push will show it.
2. ~~Colab session handoff~~ **Resolved**: `9ec9207`, merged here (ORC-02). Remaining: the user closes Session A.
3. **Codex can't use colab-mcp's dynamic tools** (open Codex issue #23441; feature flag "under development"). This affects the Colab Worker provider choice; see `ORCHESTRATOR_INSTRUCTIONS.md`.

4. **AI quota (2026-12-10 ~19:16 UTC, from Morphy's `plan-usage.json`)** [V]: Antigravity weekly Gemini 100 % used (resets 2026-12-14 13:02 UTC) and Claude/GPT 100 % (resets 2026-12-11 15:52 UTC), so it is **unusable now**. Codex (Plus) weekly 79 % used (resets 2026-12-12 19:32 UTC). Claude Pro 31 % session / 35 % week.

5. **Colab GPU quota exhausted** (user-reported 2026-12-11) [U]. No Colab GPU work until it resets; the reset time isn't published by Google. Don't work around it (no other accounts). The Colab Worker continues with 0-GPU work: records, COL-01d desk study, RES-01b, COL-02 plan.

## Colab runtime facts (from Session A, see `handoff/COLAB_SESSION_HANDOFF.md` for cell ids and quirks)
- Same VM as the probe (`0a4d16134391`) at 19:11 UTC; 1 physical core; 12.67 GiB RAM (~10.5 usable), no swap; 109 GB disk free.
- `/content/models/Qwen3.5-4B-Q4_K_M.gguf` (ggml-org, `main`, unpinned revision, 3 032 091 584 B = HF size).
- colab-mcp quirks: `run_code_cell` blocks until done (use `nohup … &` + short polls, wrap in `timeout`); `!pgrep/pkill -f X` matches its own cell; never read a tty; notebook cell 14 must not be re-run.

## State files
`docs/PROJECT_STATE.md` was Session A's live log; per D-09 it is now a pointer to this file. Dashboards read the files listed in `orchestration/README.md`.
