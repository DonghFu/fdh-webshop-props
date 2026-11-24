#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES=2,3
exec 8>/tmp/fdh-webshop-skill-on-off-line-adaptive.lock
flock -n 8 || exit 1
bash run.sh adaptive --batch-size 1 --tasks "${1:-30}" >> logs/adaptive-resume.log 2>&1 &
worker=$!
printf '%d\n' "$worker" > logs/adaptive-resume-pid
wait "$worker"
result=$?
printf 'Adaptive resume exit=%d\n' "$result" > logs/adaptive-resume-exit
env -u LLM_JUDGE_API_KEY bash run.sh report --tasks "${1:-30}"
exit "$result"
