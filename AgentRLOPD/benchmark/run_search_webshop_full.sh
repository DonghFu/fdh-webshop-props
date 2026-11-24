#!/usr/bin/env bash
set -eo pipefail

task="${1:?Usage: bash benchmark/run_search_webshop_full.sh search|webshop 4b|8b --method METHOD}"
size="${2:?Usage: bash benchmark/run_search_webshop_full.sh search|webshop 4b|8b --method METHOD}"
shift 2

cd "$(dirname "${BASH_SOURCE[0]}")/.."
source /root/miniconda3/etc/profile.d/conda.sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$task" == "search" ]]; then
  conda activate verl-agent
elif [[ "$task" == "webshop" ]]; then
  conda activate verl-webshop
  export DATASETS_MAX_WORKERS=1
else
  echo "Unknown task: $task" >&2
  exit 2
fi

python -m benchmark.search_webshop_full --task "$task" --model "$size" "$@"
