#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source examples/appworld_comparison/activate.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
exec python -B -u -m benchmark.appworld_smoke_suite "$@"
