#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source examples/scienceworld_comparison/activate.sh
export CUDA_VISIBLE_DEVICES=""
python -u -m benchmark.scienceworld_data --data-root "$SCIENCEWORLD_DATA_ROOT" --download "$@"
python -u -m benchmark.scienceworld_probe --data-root "$SCIENCEWORLD_DATA_ROOT"
