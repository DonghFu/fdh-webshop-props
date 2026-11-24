#!/usr/bin/env bash
set -eo pipefail

task="${1:?Usage: bash benchmark/run_search_webshop_matrix_full.sh search|webshop}"
if [[ "$task" != search && "$task" != webshop ]]; then
  echo "Unknown task: $task" >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
shopt -s nullglob
comparison_dir="checkpoints/${task}_comparison"

for size in 4b 8b; do
  for method in grpo gigpo rlsd sdar stepopsd agentopsd; do
    completed=("${comparison_dir}"/${method}_${task}_${size}_s0_full_*/completed.json)
    if (( ${#completed[@]} > 0 )); then
      echo "===== SKIP completed $method / $task / $size ====="
      continue
    fi
    echo "===== FULL $method / $task / $size ====="
    bash benchmark/run_search_webshop_full.sh "$task" "$size" --method "$method"
  done
done

echo "ALL 12 $task FULL RUNS FINISHED"
