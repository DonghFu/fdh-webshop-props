#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source examples/appworld_comparison/activate.sh
export CUDA_VISIBLE_DEVICES=""
"$APPWORLD_SERVER_PYTHON" -u -m benchmark.appworld_data --root "$APPWORLD_ROOT" --download "$@"
python -u -m benchmark.appworld_data --root "$APPWORLD_ROOT"
"$APPWORLD_SERVER_PYTHON" -u -m benchmark.appworld_probe \
  --root "$APPWORLD_ROOT" --server-python "$APPWORLD_SERVER_PYTHON" \
  --verify-solutions --output analysis/appworld_server_preflight.json
