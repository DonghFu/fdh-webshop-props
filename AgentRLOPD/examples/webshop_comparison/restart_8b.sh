#!/usr/bin/env bash
# Destructive restart for the original dedicated eight-GPU 8B task allocation.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ "${1:-}" == "--plan" && "$#" == 1 ]]; then
  exec bash examples/webshop_comparison/clean_8b.sh --plan
fi
if [[ "$#" -gt 0 ]]; then
  echo "Usage: bash examples/webshop_comparison/restart_8b.sh [--plan]" >&2
  exit 2
fi

bash examples/webshop_comparison/clean_8b.sh
run_stamp=$(date +%Y%m%d_%H%M%S)
mkdir -p analysis
output_root="checkpoints/webshop_1k_8b_${run_stamp}"
echo "[restart] new output: $output_root"
bash examples/webshop_comparison/run_8b.sh \
  --catalog 1k --steps 150 \
  --methods grpo gigpo rlsd sdar stepopsd agentopsd esopd \
  --output-root "$output_root" \
  2>&1 | tee "analysis/webshop_1k_8b_${run_stamp}_launch.txt"
