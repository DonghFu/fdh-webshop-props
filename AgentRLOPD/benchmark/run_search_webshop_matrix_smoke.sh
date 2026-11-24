#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --resume ) ]]; then
  echo "Usage: bash benchmark/run_search_webshop_matrix_smoke.sh [--resume]" >&2
  exit 2
fi
resume=${1:-}
shopt -s nullglob

for task in search webshop; do
  for size in 4b 8b; do
    for method in grpo gigpo rlsd sdar stepopsd agentopsd; do
      if [[ $resume == --resume ]]; then
        completed=(checkpoints/search_webshop_smoke/${method}_${task}_${size}_s0_*/completed.json)
        if (( ${#completed[@]} > 0 )); then
          echo "===== SKIP completed $method / $task / $size ====="
          continue
        fi
      fi
      echo "===== SMOKE $method / $task / $size ====="
      bash benchmark/run_search_webshop_smoke.sh "$task" "$size" --method "$method"
    done
  done
done

echo "ALL 24 SEARCH/WEBSHOP SMOKE RUNS PASSED"
