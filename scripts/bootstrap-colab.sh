#!/usr/bin/env bash
# Resume (or create) the llama.cpp CUDA build on a Colab T4 runtime.
# Non-destructive: never deletes /content/llama.cpp or its build dir.
# Builds only the binaries we benchmark with, in the background, logging to
# /content/inferencelab/build.log. Re-running is safe (incremental).
#
# Usage (in a Colab cell):  !bash /content/inferencelab/scripts/bootstrap-colab.sh [status]
set -euo pipefail

LLAMA=/content/llama.cpp
WORK=/content/inferencelab
LOG=$WORK/build.log
TARGETS="llama-cli llama-bench llama-server llama-perplexity llama-gguf-split llama-fit-params"
mkdir -p "$WORK"

if [[ "${1:-}" == "status" ]]; then
  if pgrep -f "cmake --build" >/dev/null; then echo "BUILD RUNNING"; else echo "BUILD NOT RUNNING"; fi
  ls "$LLAMA/build/bin" 2>/dev/null | tr '\n' ' '; echo
  tail -n 5 "$LOG" 2>/dev/null || true
  exit 0
fi

# CUDA toolkit: Colab ships it under /usr/local/cuda but nvcc is not always on PATH.
if ! command -v nvcc >/dev/null && [[ -x /usr/local/cuda/bin/nvcc ]]; then
  export PATH=/usr/local/cuda/bin:$PATH
fi
command -v nvcc >/dev/null || { echo "nvcc not found: CUDA toolkit missing"; exit 2; }
nvcc --version | tail -1

if [[ ! -d $LLAMA/.git ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA"
fi

cd "$LLAMA"
echo "llama.cpp rev: $(git log -1 --format='%h %cd' --date=short)"

# Reuse existing configuration if it matches what we want; otherwise reconfigure
# in place (cmake reconfigure keeps compatible object files).
want_ok=1
if [[ -f build/CMakeCache.txt ]]; then
  grep -q '^GGML_CUDA:BOOL=ON' build/CMakeCache.txt || want_ok=0
  grep -q '^CMAKE_CUDA_ARCHITECTURES:.*=75$' build/CMakeCache.txt || want_ok=0
  grep -q '^CMAKE_BUILD_TYPE:.*=Release' build/CMakeCache.txt || want_ok=0
else
  want_ok=0
fi

if [[ $want_ok == 0 ]]; then
  echo "configuring build/"
  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_NATIVE=ON
else
  echo "existing CMake config OK (CUDA, sm75, Release) - resuming incremental build"
fi

if pgrep -f "cmake --build" >/dev/null; then
  echo "a build is already running; use 'status'"; exit 0
fi

# shellcheck disable=SC2086
nohup bash -c "time cmake --build build -j2 --target $TARGETS" >"$LOG" 2>&1 &
echo "build started in background (pid $!), log: $LOG"
