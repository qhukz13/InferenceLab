#!/usr/bin/env bash
cd /content/inferencelab
for i in $(seq 1 120); do grep -q DL_DONE col01c/dl.log && break; sleep 5; done
grep -q DL_DONE col01c/dl.log || { echo "DL not done, abort"; exit 1; }
echo "downloads done $(date -u +%FT%TZ)"
bash col01c/run_exp.sh EXP-C0002 /content/models/Qwen3.5-9B-Q4_K_M.gguf 262144
bash col01c/run_exp.sh EXP-C0003 /content/models/Qwen3-14B-Q4_K_M.gguf 40960
echo CHAIN_DONE; date -u +%FT%TZ
