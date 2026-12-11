#!/usr/bin/env bash
# usage: run_exp.sh EXP MODEL NATIVE_CTX
set -u
EXP=$1; M=$2; NCTX=$3
cd /content/inferencelab
E=exp/$EXP; mkdir -p $E
B=/content/llama.cpp/build/bin
W=/content/inferencelab/data/wikitext-2-raw/wiki.test.raw
date -u +%FT%TZ > $E/start
timeout 1800 nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv -lms 500 > $E/gpu_all.csv 2>&1 &
SMI=$!
echo "##### $EXP $M"
echo "=== smoke start $(date -u +%FT%TZ)"
( time timeout 300 $B/llama-cli -m $M -ngl 99 -st -rea off --temp 0 --seed 42 -n 64 -p "Answer in one sentence: what is the capital of France, and which river flows through it?" < /dev/null > $E/smoke.stdout.txt 2> $E/smoke.stderr.txt ) 2> $E/smoke.time.txt
echo "smoke rc=$? end $(date -u +%FT%TZ)"
grep -a -A3 "^> Answer" $E/smoke.stdout.txt | head -6
echo "=== bench start $(date -u +%FT%TZ)"
python benchmarks/run_llama_bench.py --bin $B --model $M --suite benchmarks/suites/single-gpu-small.json --out $E/bench --abba 2 --timeout 900
echo "bench rc=$? end $(date -u +%FT%TZ)"
echo "=== ppl start $(date -u +%FT%TZ)"
( time timeout 900 $B/llama-perplexity -m $M -f $W -c 512 --chunks 32 -ngl 99 -fa on ) > $E/ppl-faon.log 2>&1
echo "ppl rc=$? end $(date -u +%FT%TZ)"
grep -a "Final estimate" $E/ppl-faon.log
echo "=== ctx fit(on, default margin) start $(date -u +%FT%TZ)"
timeout 300 $B/llama-cli -m $M -ngl 99 -fa on -st -rea off --temp 0 -n 16 -p "Say hi." -v --log-file $E/ctx-fit.log < /dev/null > $E/ctx-fit.stdout.txt 2>&1
echo "ctx fit rc=$? end $(date -u +%FT%TZ)"
echo "=== ctx native $NCTX fit off start $(date -u +%FT%TZ)"
timeout 300 $B/llama-cli -m $M -ngl 99 -fa on -c $NCTX -fit off -st -rea off --temp 0 -n 16 -p "Say hi." -v --log-file $E/ctx-native.log < /dev/null > $E/ctx-native.stdout.txt 2>&1
echo "ctx native rc=$? end $(date -u +%FT%TZ)"
kill $SMI
echo "EXP_DONE $EXP $(date -u +%FT%TZ)"
