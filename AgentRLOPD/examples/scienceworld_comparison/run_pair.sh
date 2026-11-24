#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
model="${1:?Usage: bash examples/scienceworld_comparison/run_pair.sh 1p7b|4b|8b [--methods grpo sdar ...] [--steps 150] [--append]}"
shift
source examples/scienceworld_comparison/activate.sh
export SCIENCEWORLD_CODE_REVISION="${SCIENCEWORLD_CODE_REVISION:-$(git -c safe.directory="$PWD" rev-parse HEAD 2>/dev/null || true)}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
exec python -u -m benchmark.scienceworld_matrix --model "$model" "$@"
