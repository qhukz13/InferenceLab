#!/usr/bin/env bash
set -u
cd /content/inferencelab
E=exp/EXP-C0001
B=/content/llama.cpp/build/bin
M=/content/models/Qwen3.5-4B-Q4_K_M.gguf
W=/content/inferencelab/data/wikitext-2-raw/wiki.test.raw
date -u +%FT%TZ > $E/part2.start
timeout 600 nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv -lms 500 > $E/gpu_clocks_part2.csv 2>&1 &
SMI=$!
for c in fa_off fa_on; do
  python benchmarks/run_llama_bench.py --bin $B --model $M --suite benchmarks/suites/single-gpu-small.json --out $E/bench_rev/$c --only $c --timeout 900
done
sha256sum $W > $E/wikitext.sha256
for fa in on off; do
  echo "=== ppl fa=$fa start $(date -u +%FT%TZ)"
  ( time timeout 600 $B/llama-perplexity -m $M -f $W -c 512 --chunks 32 -ngl 99 -fa $fa ) > $E/ppl-fa$fa.log 2>&1
  echo "ppl fa=$fa rc=$? end $(date -u +%FT%TZ)"
  grep -E "Final estimate" $E/ppl-fa$fa.log
done
kill $SMI
echo DONE_RC=0
date -u +%FT%TZ
