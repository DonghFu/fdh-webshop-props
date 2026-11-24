#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${LLM_JUDGE_API_KEY:?Set LLM_JUDGE_API_KEY for the adaptive arm}"
mkdir -p logs
exec 9>/tmp/fdh-webshop-skill-on-off-line.lock
flock -n 9 || { echo "Experiment already running on this host"; exit 1; }

env -u LLM_JUDGE_API_KEY CUDA_VISIBLE_DEVICES=0,1 bash run.sh sdar --batch-size 8 >> logs/sdar.log 2>&1 &
sdar=$!
CUDA_VISIBLE_DEVICES=2,3 bash run.sh adaptive --batch-size 1 >> logs/adaptive.log 2>&1 &
adaptive=$!
printf 'SDAR=%d\nADAPTIVE=%d\n' "$sdar" "$adaptive" > logs/worker-pids
wait "$sdar"; sdar_exit=$?
wait "$adaptive"; adaptive_exit=$?
printf 'SDAR exit=%d\nAdaptive exit=%d\n' "$sdar_exit" "$adaptive_exit" > logs/exit-status
env -u LLM_JUDGE_API_KEY bash run.sh report
((sdar_exit == 0 && adaptive_exit == 0))
