#!/usr/bin/env bash
# Kaggle workflow wrapper (official kaggle CLI). Requires a Kaggle API token:
#   https://www.kaggle.com/settings/api -> "Generate New Token", then either
#   `uvx --with six kaggle auth login`, or save it to ~/.kaggle/access_token (chmod 600).
# Usage:
#   scripts/kaggle.sh push build|run|probe-cpu [CONFIG]
#                                                 pack + push (run = GPU; probe-cpu = CPU-only; build = per
#                                                 "accelerator" in kaggle/configs/build.json, default GPU);
#                                                 CONFIG overrides the kernel's default config (e.g. a run config)
#   scripts/kaggle.sh status build|run|probe-cpu
#   scripts/kaggle.sh fetch build|run|probe-cpu   download outputs to results/kaggle/<kernel>/<UTC timestamp>Z/
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE=(uvx --with six kaggle)
USER_NAME="${KAGGLE_USERNAME:-$(cat ~/.kaggle/username 2>/dev/null || true)}"
[[ -n $USER_NAME ]] || { echo "set KAGGLE_USERNAME (or put it in ~/.kaggle/username)"; exit 2; }
declare -A SLUG=([build]=inferencelab-llamacpp-build [run]=inferencelab-run [probe-cpu]=inferencelab-cpu-toolchain-probe)
cmd=${1:?push|status|fetch}; k=${2:?build|run|probe-cpu}
[[ -n ${SLUG[$k]:-} ]] || { echo "unknown kernel $k"; exit 2; }
case $cmd in
  push)
    dir=$(python3 tools/kaggle_pack.py "$k" --user "$USER_NAME" ${3:+--config "$3"})
    # the repo is public: keep kernel URLs out of anything that gets logged/committed
    "${KAGGLE[@]}" kernels push -p "$dir" 2>&1 | sed -E 's#https?://(www\.)?kaggle\.com/code/[^ ]+#<kernel URL>#g' ;;
  status)
    "${KAGGLE[@]}" kernels status "$USER_NAME/${SLUG[$k]}" ;;
  fetch)
    out="results/kaggle/$k/$(date -u +%Y%m%d-%H%M%SZ)"; mkdir -p "$out"
    # skip binary tarballs; we only keep logs + JSON in git
    "${KAGGLE[@]}" kernels output "$USER_NAME/${SLUG[$k]}" -p "$out" --file-pattern '.*\.(json|log|txt|csv)$'
    echo "$out" ;;
  *) echo "unknown command $cmd"; exit 2 ;;
esac
