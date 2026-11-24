#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES=0,1
exec 8>/tmp/fdh-webshop-skill-on-off-line-sdar.lock
flock -n 8 || exit 1
bash run.sh sdar --batch-size 8 --tasks "${1:-30}" >> logs/sdar.log 2>&1 &
worker=$!
printf '%d\n' "$worker" > logs/sdar-fixed-pid
wait "$worker"
result=$?
printf 'SDAR fixed exit=%d\n' "$result" > logs/sdar-fixed-exit
env -u LLM_JUDGE_API_KEY bash run.sh report --tasks "${1:-30}"
exit "$result"
