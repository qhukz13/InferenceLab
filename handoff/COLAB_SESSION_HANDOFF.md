# Colab session (Session A) handoff

Written 2026-12-10, runtime clock ~19:12 UTC. Branch `main`. The HEAD and clean status are those of the commit that adds this file (`git log -1 -- handoff/COLAB_SESSION_HANDOFF.md`).

Legend: **[V]** verified by command output (raw log in the repo) · **[E]** estimate.

## 1. Completed work

| Commit | What |
|---|---|
| `8502fc3` | Colab MCP setup doc, `scripts/colab_probe.py` (now `tools/hw_probe.py`), `scripts/bootstrap-colab.sh` |
| `bf0d50c` | `$BROWSER` hook so colab-mcp opens the T4 notebook directly |
| `2362d60` / `08ee97b` | Committed by the Kaggle session from my files: `results/hw/probe-2026-12-10.json`, `docs/HARDWARE_REPORT.md`, `profiles/colab-t4.json` (rebuilt by it) |
| `31c1938` | MCP verification checklist, Colab gotchas, build restart, Tier A model on the runtime |
| this commit | this handoff + `results/colab/runtime-state-2026-12-10T1911Z.txt` |

Done in the runtime:
- Hardware probe [V] (see `docs/HARDWARE_REPORT.md`).
- Found that an earlier full-target build had been **suspended (state `T`) in a tmux shell** and was making no progress. Killed it and restarted it through `bootstrap-colab.sh` [V].
- Downloaded the Tier A model [V].

**No LLM inference benchmark was run.** `llama-bench` was not built yet at handoff.

## 2. Colab MCP

- Server: `uvx --from git+https://github.com/googlecolab/colab-mcp@b9ab389 colab-mcp`, local scope, `$BROWSER=scripts/colab-mcp-browser.sh`, `COLAB_NOTEBOOK_URL` = the user's T4 notebook (in `~/.claude.json`, not in the repo).
- `open_colab_browser_connection` returned `true` on the **first call** in a fresh session. The `$BROWSER` hook worked.
- Tools advertised after connect [V]: `add_code_cell(cellIndex, language, code)`, `add_text_cell(cellIndex, content)`, `update_cell(cellId, content)`, `run_code_cell(cellId)`, `get_cells(cellIndexStart?, cellIndexEnd?, includeOutputs?)`, `move_cell(cellId, cellIndex)`, `delete_cell(cellId)`. The checklist in `docs/COLAB_SETUP.md` is filled in.
- What worked: Python and `!shell` cells; `%%writefile` for file transfer (md5 verified against the repo); reading results back by printing in a cell and comparing a content hash locally.

Quirks:
- **`run_code_cell` blocks until the cell finishes.** There is no async, timeout, or cancel. Start long jobs with `nohup … &` and poll with short cells. Wrap every probe in `timeout`.
- A cell reading a tty (`cat /proc/<pid>/fd/1` of a tmux process) **hung ~20 min** until the user interrupted it in the browser.
- In a `!` line, `pgrep -f X` / `pkill -f X` match the cell's own shell when its text contains `X`. `pkill -f "cmake --build"` killed its own cell (output `^C`). Use `pgrep -x <comm>` or put the check in a script file.
- Output size: ~60-line JSON and ~50-line logs came back fine. Very large outputs were not tested.
- The notebook keeps every added cell. They are not deleted, so the notebook grows.

## 3. Runtime state at handoff

Raw log: `results/colab/runtime-state-2026-12-10T1911Z.txt` [V]. The runtime was **alive**: uptime 1:07, same VM as the probe (hostname `0a4d16134391`).

- `/content/llama.cpp`: `42db93ea2bf0b25015d3daa2013a007dd565610b` (2026-12-10), full (non-shallow) clone, clean tree, **has `src/models/qwen4exp.cpp`**.
- Build: **running** [V], pid 17564, started 19:07:59 UTC by `bootstrap-colab.sh`. Targets: `llama-cli llama-bench llama-server llama-perplexity llama-gguf-split`, `-j2`. Log: `/content/inferencelab/build.log`, which ends with `time` output when done.
  - At 19:11: 43 CUDA objects done, log at `[18%]` (mmid/mmq/mmvf/mmvq).
  - `fattn.cu.o` finished 19:09 and `gated-delta-net-mma.cu.o` 19:08, about 1–2 min each once actually running.
  - Total build time **[E] ~20–40 min**, so the build should be done before the new worker connects. Check with `!bash /content/inferencelab/scripts/bootstrap-colab.sh status`.
- `build/bin` at handoff: only `libggml-base*`, `libggml-cpu*`, `llama-{gemma3,llava,minicpmv,qwen2vl}-cli`. **No `llama-bench` yet.**
- `/content/models/Qwen3.5-4B-Q4_K_M.gguf`: from `ggml-org/Qwen3.5-4B-GGUF`, `main` branch (revision not pinned), 3 032 091 584 B, which equals HF `x-linked-size` [V].
- `/content/inferencelab/`: `scripts/{colab_probe.py,bootstrap-colab.sh}`, `probe.json`, `build.log`, `dl.log`.
- pip packages installed by me: **none**.
- Disk 3.8 G used / 109 G free. RAM 10 Gi available. GPU idle (267 MiB used). No OOM in dmesg.

## 4. Notebook state

The notebook is the user's T4 notebook (the URL is in `COLAB_NOTEBOOK_URL`). Cells by index, with their IDs:

| # | Cell ID | Purpose |
|---|---|---|
| 0–2 | (user's) | empty cell, a heading, the user's FP16 GEMM check (23.4 TFLOPS) |
| 3 | `DTabpUo0Pg5S` | sanity check + `mkdir /content/inferencelab/scripts` (**run first** after a fresh runtime) |
| 4 | `pD9e1rWgPkF4` | `%%writefile` bootstrap-colab.sh |
| 5 | `uJx94XW-PskA` | `%%writefile` colab_probe.py (old name; repo now has `tools/hw_probe.py`) |
| 6 | `QnP5ogp7PuC6` | md5 + run probe |
| 7 | `Zgx0kum3Pyti` | run bootstrap |
| 8, 10, 13 | `JVwo8vy8P0SV`, `rs5AMvhmP-so`, `oTJYsysUQU3b` | status probes (disposable) |
| 9 | `yyI4rtS-P53i` | probe.json content hash |
| 11 | `WcfFDsieQFv_` | grep for qwen4exp support |
| 12 | `iUoKAfToQNz_` | background download of the Tier A model |
| 14 | `W2RQblFjQWnM` | kill the suspended build + restart + checks (**don't re-run**: its pkill lines kill running builds) |
| 15–16 | `SyfqRgmZXgsY`, `qL6Jd28qXkzI` | handoff state capture |

On the same runtime, a new connection needs to re-run nothing. On a fresh runtime, follow section 7.

## 5. Dependency versions [V]

nvcc 13.0 (V13.0.88) · cmake 3.31.10 · gcc 13.3.0 · Python 3.13.18 · torch 2.14.1+cu130 · Triton 3.8.0 · driver 580.82.07 · llama.cpp `42db93ea2`.

CMake flags: `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`, `CMAKE_BUILD_TYPE=Release`, `GGML_NATIVE=ON`, `BUILD_SHARED_LIBS=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_FA_ALL_QUANTS=OFF` (FA quants: q4_0, q8_0, f16, bf16, f8_e4m3). `LLAMA_CURL=OFF` is passed by the bootstrap on reconfigure. No ccache.

## 6. Experiments and benchmarks

| Experiment | Command | Raw output | Reps / variance | Status |
|---|---|---|---|---|
| Hardware probe | `!python /content/inferencelab/scripts/colab_probe.py` | `results/hw/probe-2026-12-10.json` | 1 run, no variance measured. FP16 GEMM 22.28 vs 23.4 TFLOPS in the user's own cell (~5 %) | done |
| llama.cpp build | `bootstrap-colab.sh` | `results/colab/runtime-state-…txt` | — | running at handoff |
| LLM inference bench | — | — | — | **not run** |

Failed or wasted:
- The pre-existing full-target build sat suspended in tmux for ~20 min with no progress, then was killed.
- A status cell hung for ~20 min on a tty read.
- An over-broad `pkill -f` killed its own cell. That was harmless.

## 7. Known issues and limitations

- **Suspended tmux build**: someone or something started `cmake --build build -j2` (all targets) in the Colab terminal's tmux, and it ended up stopped (`T`). Always check `ps -eo stat,comm` before assuming a build is progressing.
- `fattn.cu` / `gated-delta-net-mma.cu` are **not** pathologically slow, contrary to what `31c1938` and `docs/PROJECT_STATE.md` imply. That was the suspension. They took ~1–2 min each.
- RAM: 12.67 GiB total, ~10.5 usable, no swap. The Qwen4 Q4_K_M plan (`-ncmoe ~15`) is RAM-tight. There is 1 physical CPU core.
- `bootstrap-colab.sh status` uses `pgrep -f "cmake --build"`. That is fine from a script file, but inline `!pgrep -f` self-matches.
- `/content` is ephemeral. Idle disconnects will wipe the build. Rebuild cost [E] ~30 min.

## 8. Reproduction from a fresh runtime

```python
# cell 1
!mkdir -p /content/inferencelab/scripts /content/models
# cell 2: %%writefile /content/inferencelab/scripts/bootstrap-colab.sh   (paste repo file, verify md5)
# cell 3: clones llama.cpp at HEAD if missing, configures CUDA/sm75/Release, builds in background
!bash /content/inferencelab/scripts/bootstrap-colab.sh
# to reproduce this exact revision: before cell 3, run  !git clone https://github.com/ggml-org/llama.cpp /content/llama.cpp && git -C /content/llama.cpp checkout 42db93ea2
# cell 4: model (background)
!nohup curl -sSL --retry 3 -o /content/models/Qwen3.5-4B-Q4_K_M.gguf https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf > /content/inferencelab/dl.log 2>&1 &
# poll (short cells only)
!bash /content/inferencelab/scripts/bootstrap-colab.sh status
```

## 9. Recommended next tasks

1. Confirm the build finished: `status`, `ls build/bin | grep llama-bench`, `tail build.log` for the `real` time. Record the build time.
2. Smoke test: `llama-cli -m /content/models/Qwen3.5-4B-Q4_K_M.gguf -ngl 99 -p "…" -n 32` (in a `timeout 120`).
3. **Next experiment:** `single-gpu-small` suite via `benchmarks/run_llama_bench.py` on Qwen3.5-4B Q4_K_M: pp512 / tg128, -ngl 99, FA on/off, 3 reps. Copy JSON to `results/colab/` and write `docs/BASELINE_REPORT.md`. [E] tg128 ceiling ≈ 80 t/s from 250 GB/s / 3.03 GB.
4. Then 7–9B (Qwen3.5-9B Q4_K_M) for the bandwidth-bound reference point.
5. Qwen4-35B-A3B on one T4 (`-ncmoe` sweep) only after Kaggle EXP-K0001, given the RAM limits.

## 10. Answers to `handoff/CURRENT_STATE.md` [?] items

- *Whether Session A used `bootstrap-colab.sh`*: **yes** [V]. The running build (pid 17564) was started by it.
- *Colab llama.cpp build completion*: **not complete at handoff** [V]. It was at 18 %, 43 CUDA objects, running healthily. Expected done [E] by ~19:30–19:50 UTC.
- *Has Session A run an LLM inference benchmark*: **no** [V].
- *Work after the probe that lived in the runtime*: build restart + Tier A model download (section 3). Nothing else.
