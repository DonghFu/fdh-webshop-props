#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
size="${1:?Usage: run.sh 1p7b|4b|8b [--stage smoke] [--methods grpo sdar ...] [--steps 150]}"
shift
source examples/appworld_comparison/activate.sh
export APPWORLD_CODE_REVISION="${APPWORLD_CODE_REVISION:-$(git -c safe.directory="$PWD" rev-parse HEAD 2>/dev/null || true)}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec python -u -m benchmark.appworld_matrix --model "$size" "$@"
