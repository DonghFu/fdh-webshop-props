#!/usr/bin/env bash
set -eo pipefail

task="${1:?Usage: bash benchmark/run_search_webshop_smoke.sh search|webshop 4b|8b [--preflight-only]}"
size="${2:?Usage: bash benchmark/run_search_webshop_smoke.sh search|webshop 4b|8b [--preflight-only]}"
shift 2

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source /root/miniconda3/etc/profile.d/conda.sh
if [[ "$task" == "search" ]]; then
  conda activate verl-agent
elif [[ "$task" == "webshop" ]]; then
  conda activate verl-webshop
else
  echo "Unknown task: $task" >&2
  exit 2
fi

python -m benchmark.search_webshop_smoke --task "$task" --model "$size" "$@"
