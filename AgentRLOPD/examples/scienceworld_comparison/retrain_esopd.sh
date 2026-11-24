#!/usr/bin/env bash
# Run on a fresh 8-H100 allocation. No Git, package install or deletion here.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
model="${1:-4b}"
if [[ $# -gt 0 ]]; then shift; fi
source examples/scienceworld_comparison/activate.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
exec python -B -u -m benchmark.scienceworld_esopd_retrain --model "$model" "$@"
