# Prebuilt sm_75 llama.cpp binaries for Colab: options and plan

- **Author and date:** Colab Worker, 2026-12-11. A desk study that used 0 GPU-min.
- **Status:** PLAN ONLY. I created no workflow, release, upload or Colab connection. Publishing needs the orchestrator's and the user's OK.
- **Evidence:** a figure without a log path comes from the files in [Sources](#sources). [E] marks an estimate.

## 1. Problem

- **The rebuild is long.** A fresh Colab runtime needs a llama.cpp rebuild. The measured time was 83m34.8s (`real`, `-j2`, 1 core / 2 threads), with the T4 attached and idle the whole time (`results/colab/col01a-build-verify-2026-12-10T2059Z.txt`). That is about 2.8× a 30-GPU-min batch, spent on compilation.
- **The baseline build.** Every accepted Colab number (EXP-C0001..C0003) comes from that build:
  - llama.cpp `42db93ea2bf0b25015d3daa2013a007dd565610b` (build 13178), nvcc 13.0.88, gcc 13.3.0;
  - `CMAKE_CUDA_ARCHITECTURES=75`, Release, `BUILD_SHARED_LIBS=ON`, `GGML_NATIVE=ON` (AVX-512 F/BW/VL);
  - `GGML_CUDA_FA=ON`, `FA_ALL_QUANTS=OFF`, `GRAPHS=ON`.
- **What counts as a match.** Any prebuilt binary has to match this build closely, or pass an equivalence check (§5).

**Colab target environment (measured):**

| Item | Value | Source |
|---|---|---|
| OS | Ubuntu 24.04 (gcc `13.3.0-6ubuntu2~24.04.1`) | `results/hw/probe-2026-12-10.json` `.toolchain.gcc` |
| Driver | 580.82.07 | probe; `EXP-C0001/metadata.json:39` |
| CUDA toolkit | `/usr/local/cuda`, nvcc V13.0.88; torch 2.14.1+cu130 | probe |
| CUDA libraries the baseline build uses | `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13` under `/usr/local/cuda/targets/x86_64-linux/lib`; `libcuda.so.1` in `/usr/lib64-nvidia` | `ldd` in the col01a log |
| CPU | Xeon @ 2.00 GHz, 1 core / 2 threads; AVX2, AVX-512 F/BW/VL; no VNNI, no BF16 | probe `.cpu.isa` |
| Not recorded | exact cuBLAS minor version; whether `libnccl.so.2` exists; glibc version | to check in the first cell (§5) |

## 2. Options

### (a) GitHub Actions in our public repo, published as a release asset

**How it would work.** None of this exists yet.
- A `workflow_dispatch`-only workflow on `ubuntu-24.04`. Only accounts with write access can trigger it.
- **Toolchain:** install the *same pinned apt package list* as `kaggle/configs/build.json`: nvcc 13.0.88, cudart 13.0.96, cuBLAS 13.1.1.3, from NVIDIA's apt repo. (a) and (b) then share one toolchain definition. The alternative is the `nvidia/cuda:13.0.x-devel-ubuntu24.04` container pinned by digest, which is the pattern upstream uses (`release.yml:358`).
- **Flags:**
  - the baseline flags, plus `GGML_NATIVE=OFF`, `GGML_BACKEND_DL=ON` and `GGML_CPU_ALL_VARIANTS=ON`. With these, the AVX-512 CPU variant is picked at run time on Colab, as upstream does (`release.yml:412-418`);
  - `GGML_CUDA_NCCL=OFF`, since one GPU needs no NCCL; upstream sets the same (`release.yml:420`);
  - `CMAKE_CUDA_ARCHITECTURES=75`, which gives SASS plus PTX, same as the baseline;
  - `CMAKE_INSTALL_RPATH=$ORIGIN`.
- **Package contents:** `bin/` and `build-info.json`. The JSON records the flags, the dpkg versions, `ldd`, `cuobjdump --list-elf` and the sha256.
- **Publishing:** `gh release create` with `GITHUB_TOKEN` (`contents: write`), as a prerelease with a tag like `llamacpp-42db93ea2-sm75-cu130-r1`. Third-party actions are pinned by SHA. Optional: build-provenance attestation.
- **Colab side:** an unauthenticated `curl -L` of a public asset, then a sha256 check. No secret goes into the notebook.

**Cost.**
- **Money: $0.** "The use of standard GitHub-hosted runners is free: … In public repositories."
- **Runner:** 4 vCPU, 16 GB RAM, 14 GB SSD. The job limit is 6 h.
- **Build time:** about 50–60 min [E]. This is scaled from the Kaggle CPU build on 4 vCPU (Xeon @ 2.2 GHz): `build_s` 3053 plus `apt_s` 131.
- **Disk:** the CUDA packages plus the build tree should fit in 14 GB [E]. The first run should log `df -h` to confirm.
- **Assets:** must be under 2 GiB per file. Our tarballs are 0.2–0.45 GB.
- **On Colab:** download and unpack take about 1–2 min [E] of runtime instead of 84 min.
- **Later revisions:** with ccache in the Actions cache (upstream does this, `release.yml:401-406`), rebuilds become incremental.

**Is it allowed?**
- **GitHub terms.** They only forbid activity "unrelated to the production, testing, deployment, or publication of the software project associated with the repository". Building the binaries this repo's benchmarks run is directly related. We would download the asset a few times per session, which is not CDN use.
- **No quota circumvention.** No Colab or Kaggle quota is touched. The change removes about 84 min of idle-GPU compile from each Colab session, so it uses *less* GPU quota and gains no extra quota.
- **Licensing.** llama.cpp is MIT; ship its `LICENSE`. The CUDA libraries are not bundled because Colab already has them, so no NVIDIA redistribution question comes up.
- **Secrets.** Only the built-in `GITHUB_TOKEN` is used.

**Reproducibility: best of the options.**
- Everything is pinned in reviewed files: the llama.cpp SHA, package versions or container digest, action SHAs, and the flags.
- Anyone can re-run it. The run log is public; the orchestrator copies it into `results/`, because log retention is limited.
- GitHub shows each asset's sha256 `digest`, as it does on upstream assets (evidence log).

**Risks.**
- The first run may hit disk or time limits. Mitigation: the `df` step and a timeout.
- It is a new build, so §5's equivalence check is required before its numbers are compared with EXP-C0001..3.

### (b) Reusing the Kaggle CPU-built tarball (KAG-01a v2)

**What it is** (`results/kaggle/build/20261211-144026Z/build-info.json`, `verify.txt`):
- llama.cpp `42db93ea2`, nvcc 13.0.88, cudart 13.0.96, cuBLAS 13.1.1.3, NCCL 2.28.3.
- Built in image `kaggle-images/python@sha256:7de5e149…`, which is Ubuntu noble per `apt.log`, with `enable_gpu=false` (0 GPU-min).
- Flags: `BUILD_SHARED_LIBS=OFF`, `GGML_NATIVE=OFF`, AVX2/FMA/F16C, `GGML_CUDA_NCCL=ON`, `CMAKE_CUDA_ARCHITECTURES=75`. `cuobjdump --list-elf` shows sm_75.
- Tarball: 436,166,541 B, sha256 `762b2a69b43c98f936e8052d646a2403ee35a2aa47e25c0a4b5271054cd7ed90`. It holds 7 binaries of 98–113 MB each.

**Correction to the brief.** The tarball is *not* statically linked against CUDA.
- ggml and llama are static. The CUDA stack is dynamic: `NEEDED` lists `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, `libcuda.so.1` and **`libnccl.so.2`**, plus `libssl.so.3`, `libcrypto.so.3` and `libgomp.so.1`.
- `RUNPATH` is `/usr/local/cuda/lib64` (from `readelf -d` in `verify.txt`).
- So the check below is about whether Colab's libraries match.

**Compatibility with Colab:**

| Requirement | Kaggle tarball | Colab | Verdict |
|---|---|---|---|
| Driver | CUDA 13.0 runtime. NVIDIA: "CUDA 13.x \| >= 580" | 580.82.07 | **OK** |
| Device code | sm_75 SASS present, so the driver does not need to JIT PTX. NVIDIA's minor-version caveat ("PTX will not work on older drivers") does not apply | T4 sm_75 | **OK** |
| `libcudart.so.13` | built with 13.0.96 | present (same SONAME, minor version not recorded) | OK by SONAME; check in the first cell |
| `libcublas(Lt).so.13` | built with 13.1.1.3 | present, version not recorded | likely OK, because llama.cpp only uses long-standing cuBLAS entry points [E]; check in the first cell |
| `libnccl.so.2` | **NEEDED** (the loader fails hard if it is missing) | Not recorded. Indirect hint: the Colab build's re-run configure in `build.log` printed only one warning, the ccache one, and no `NCCL not found` (`ggml-cuda/CMakeLists.txt:183-190`, FindNCCL looks in `/usr/local/cuda`). So NCCL was *probably* found | **UNVERIFIED: the main risk** |
| glibc / libstdc++ | built on Ubuntu 24.04 | Ubuntu 24.04 | OK (same release; exact glibc not recorded) |
| `libssl.so.3`, `libgomp.so.1` | NEEDED | standard on 24.04 [E] | likely OK |
| `RUNPATH` `/usr/local/cuda/lib64` | — | the baseline build found the CUDA libraries in `targets/x86_64-linux/lib`; `lib64` normally links there [E] | OK; otherwise set `LD_LIBRARY_PATH` |
| CPU ISA | AVX2 only, no AVX-512 | AVX-512 F/BW/VL | Runs, but loses the AVX-512 CPU paths |

**What this means.**
- For GPU-resident benchmarks the CUDA kernels should be the same: same revision, same nvcc, sm_75, FA defaults. GRAPHS is on by default for llama.cpp builds (`CMakeLists.txt:172`), and `FA_QUANTS` uses the default list.
- The AVX2-only CPU side does not matter for GPU-resident models [E]. It is a confound for EXP-C0004, where the experts run on the CPU (see its plan).
- `GGML_CUDA_NCCL=ON` is useless on one GPU and is the main reason the binary might fail to load.

**Getting it to Colab is the real problem.**
- The tarball is a Kaggle kernel output; a copy is on the dev host, outside the repo.
- A Kaggle API download needs a token (`docs/KAGGLE_SETUP.md:9`). A token in the notebook is a secret, which is not allowed.
- colab-mcp has no file upload. Pushing 436 MB as base64 through cells is impractical.
- Drive needs the user's approval and a manual upload.
- So in practice (b) **needs the same public release-asset channel as (a)**. The orchestrator would upload the existing tarball, with its sha256 checked at each hop: Kaggle output → dev host → GitHub. That is a publishing step and needs the orchestrator's and the user's OK.

**Cost.**
- No build cost, because the tarball already exists.
- A future revision costs about 53 min of Kaggle CPU kernel time and 0 GPU-min, plus a manual download and upload by the orchestrator.

**Is it allowed?**
- Yes. It is a CPU-only Kaggle kernel doing a normal build, with no GPU quota involved. The publishing step is the same as in (a).

**Reproducibility: good.**
- The kernel source and config are in the repo (`kaggle/build_main.py`, `kaggle/configs/build.json`), along with the image digest, package versions, logs and sha256.
- It is weaker than (a) for two reasons. The base image is Kaggle's, and its availability later is not under our control. The upload hop is manual, with no automated provenance.

### (c) ccache or a partial build on Colab

**ccache.**
- The cache has to outlive the runtime, and `/content` is ephemeral. That leaves Drive (ask the user first), or downloading a cache from a public place. A cache is the same distribution problem as (a)/(b), only bigger and harder to verify than the binaries.
- It only helps *later* revisions. A cold first build gains nothing.

**Partial build.**
- What can be trimmed at `42db93ea2`:
  - Targets: all of them link libggml-cuda, which dominates the build (77 `*.cu` plus 136 `template-instances/*`).
  - `GGML_CUDA_FA_QUANTS` (default `q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3`, `ggml/CMakeLists.txt:208`) can be cut to `f16-f16;q8_0-q8_0`. That still covers COL-02 E1/E2.
  - The `mmq*` and `mmf*` instances are globbed unconditionally (`ggml-cuda/CMakeLists.txt:119-121`), so no flag removes them.
- Estimated saving: 10–30 % [E], which still leaves about 60 min or more with the GPU attached [E].
- A trimmed FA set is also a changed build, so the baselines would need re-measurement.

**Colab CPU runtime build: excluded.** The orchestrator's rule rules out CPU-runtime tricks for GPU work, and the output would not survive switching to a GPU runtime without Drive.

**Summary for (c):**
- **Cost:** 60–84 min of GPU runtime per fresh session.
- **Allowed?** Yes, but wasteful.
- **Reproducibility:** the same as today.

### (d) Found while checking: upstream llama.cpp release binaries

Evidence: `prebuilt-evidence/upstream-releases-20261211T2100Z.txt`.

**What upstream builds.**
- `release.yml` builds `ubuntu-cuda` x64 with CUDA 12.8.2 and 13.5.0 in `nvidia/cuda` containers, with NCCL off and CPU variants on.
- It sets no `CMAKE_CUDA_ARCHITECTURES`, so the default list applies. In that list sm_75 is **`75-virtual` only, which means PTX only** (`ggml-cuda/CMakeLists.txt:48`).

**Status of our pin.**
- Tag `b13178` → `42db93ea2` exists, but the **Release run 48603441827 was cancelled**, so there is no release for our pin (HTTP 404).
- The nearest published release is `b13171` (`88405c1a`), 7 builds older. Its assets: `llama-…-ubuntu-cuda-12.8-x64` is 231 MB, and the matching `cudart-…-12.8` is 594 MB.

**Which build could run on Colab.**
- **The 13.5 build cannot.** Its sm_75 code is PTX only, and NVIDIA states that "Applications that compile device code to PTX will not work on older drivers". Driver 580 is the 13.0 family.
- **The 12.8 build is allowed,** because the driver is newer than the toolkit, so PTX JIT works. But:
  - it needs the bundled cudart-12 tarball;
  - the first load JIT-compiles every kernel it uses on 1 CPU core. That takes minutes to tens of minutes [E] on *every* fresh runtime, since the JIT cache is ephemeral too;
  - the speed of driver-JIT code versus nvcc SASS has not been measured.

**What it would cost us.** It changes the llama.cpp revision and the CUDA major version. All accepted Colab baselines and Kaggle's D-19 baseline would need re-measurement.

**Verdict:** not recommended. At most a last-resort "does anything run" fallback.

## 3. Comparison

| | (a) GH Actions | (b) Kaggle tarball | (c) ccache / partial | (d) upstream 12.8 |
|---|---|---|---|---|
| Colab GPU-runtime cost per fresh session | ~1–2 min [E] | ~1–2 min [E] | 60–84 min (84 measured) | download + JIT, minutes to tens of minutes [E] |
| One-off cost | write the workflow; ~50–60 min of Actions per revision [E]; $0 | 0 (exists); a manual upload | 0 | 0 |
| Same revision and nvcc as the baseline | yes | yes | yes | **no** (newer revision, CUDA 12.8) |
| Build differences from the baseline | CPU variants instead of native; NCCL off | AVX2 only; static; NCCL on | none, or FA quants if trimmed | many |
| Secret-free download in Colab | yes (public asset) | only through a public asset | n/a | yes |
| Needs a publishing OK | **yes** | **yes** | no | no |
| Reproducibility | best (YAML, re-runnable, public log) | good (kernel source and logs; manual hop) | as today | upstream's process, not ours |
| Open risk | first-run disk/time | `libnccl.so.2` on Colab; AVX2 for CPU experts | — | PTX JIT time; revision change |
| Allowed under our rules | yes | yes | yes (Drive only with the user's OK) | yes |

## 4. Recommendation

1. **The first Colab session after the quota resets uses (b).** This only happens if the orchestrator and the user approve publishing the existing Kaggle tarball (sha256 `762b2a69…`) as a prerelease asset of `qhukz13/InferenceLab`. It is the cheapest path because the binary already exists, built from the same revision with the same nvcc.
   - Run the §5 checks first.
   - If `libnccl.so.2` is missing, point `LD_LIBRARY_PATH` at an NCCL that Colab already has (for example the copy bundled with torch, if present [unverified]). NCCL is only resolved at load time; it is not used on one GPU.
   - If that fails too, fall back to (c), a full rebuild, which needs the orchestrator's OK for about 84 GPU-runtime minutes.
2. **Medium term, (a) becomes the standard path.** One workflow, the same apt toolchain as (b), producing a `colab` variant (NCCL off, CPU variants) and, if the orchestrator and the Kaggle worker want it, a `kaggle` variant (NCCL on). Kaggle can also download public assets without a token. It also covers future revision bumps reproducibly.
3. **(c) is only a fallback. (d) is not recommended.**

## 5. Acceptance check for any prebuilt binary

This is for the first session, takes about 5 GPU-min [E], and goes into a new EXP record with `baseline_ref` EXP-C0001.

1. **Integrity:** `sha256sum` matches the published digest.
2. **Loader:**
   - `ldd bin/llama-bench | grep 'not found'` must print nothing. The check for `libcuda.so.1` comes free with it.
   - `ldconfig -p | grep -E 'nccl|cublas|cudart'` and `ls -l /usr/local/cuda/lib64` record which library versions are actually used.
3. **Identity:**
   - `llama-bench --version` must show build 13178 / `42db93ea2`.
   - `cuobjdump --list-elf` must show sm_75.
4. **Equivalence:** re-run EXP-C0001's Qwen3.5-4B Q4_K_M pp512/tg128 with FA on, `--abba 2`, with clock logging. That takes about 3–4 GPU-min [E] plus a 3 GB download.
   - **Pass:** prefill within 2× max(within, between) sd, decode within 10 % (D-16), and median busy SM clock within 5 % of EXP-C0001's FA-on runs.
   - **Fail:** the binary is a changed variable, and EXP-C0001..3 need re-measurement before any comparison.

## Sources

| What | Where |
|---|---|
| Colab build time, flags, `ldd` | `results/colab/col01a-build-verify-2026-12-10T2059Z.txt` |
| Colab OS, driver, CPU ISA, toolkit | `results/hw/probe-2026-12-10.json`; `results/colab/experiments/EXP-C0001/metadata.json` |
| Kaggle tarball: toolchain, flags, `NEEDED`, sha256 | `results/kaggle/build/20261211-144026Z/{build-info.json,verify.txt,apt.log}`; `kaggle/configs/build.json`; `kaggle/build_main.py:58-77` |
| llama.cpp CMake defaults and NCCL logic | `42db93ea2`: `ggml/CMakeLists.txt:117-118,206-211`; `CMakeLists.txt:172`; `ggml/src/ggml-cuda/CMakeLists.txt:41-52,119-121,183-190`; `ggml/cmake/FindNCCL.cmake` (excerpts in the evidence log) |
| Upstream release job, tag, cancelled run, `b13171` assets | `.github/workflows/release.yml:330-460`; `results/colab/plans/prebuilt-evidence/upstream-releases-20261211T2100Z.txt` |
| GitHub Actions pricing, runner, limits, terms; release limits; NVIDIA compatibility | `results/colab/plans/prebuilt-evidence/docs-quotes-2026-12-11.md` (verbatim quotes with URLs) |
| Kaggle token requirement | `docs/KAGGLE_SETUP.md:9` |
