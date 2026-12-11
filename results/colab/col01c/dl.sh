#!/usr/bin/env bash
set -u
cd /content/models
dl() { # url file
  echo "=== $2 start $(date -u +%FT%TZ)"
  curl -sSI "$1" | grep -i -E "^(x-repo-commit|x-linked-etag|x-linked-size):"
  curl -sSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2" && echo "dl rc=0 end $(date -u +%FT%TZ)"
  ls -l "$2"; sha256sum "$2"
}
dl https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF/resolve/1379f25c6b505a3fc737bd7818cb09389cf807c1/Qwen3.5-9B-Q4_K_M.gguf Qwen3.5-9B-Q4_K_M.gguf
dl https://huggingface.co/ggml-org/Qwen3-14B-GGUF/resolve/af3732ec4e23a1dfff21a0479cd3545ace763e38/Qwen3-14B-Q4_K_M.gguf Qwen3-14B-Q4_K_M.gguf
echo DL_DONE
