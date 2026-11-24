#!/usr/bin/env bash
# Stop and DELETE old 8B artifacts in the original dedicated allocation.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${WEBSHOP_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate "${WEBSHOP_CONDA_ENV:-verl-webshop}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export WEBSHOP_GPU_DEVICES="${WEBSHOP_GPU_DEVICES:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES="$WEBSHOP_GPU_DEVICES"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "${1:-}" == "--plan" && "$#" == 1 ]]; then
  exec python -u -m benchmark.webshop_restart
fi
if [[ "$#" -gt 0 ]]; then
  echo "Usage: bash examples/webshop_comparison/clean_8b.sh [--plan]" >&2
  exit 2
fi
# Validate all recipes and the environment before stopping/deleting old runs.
python -u - <<'PY'
from pathlib import Path
from benchmark.webshop_matrix import METHODS, build_command, preflight, resolve_config
from benchmark.webshop_java import configure_java
configure_java()
for method in METHODS:
    resolve_config(build_command("8b", method, Path("checkpoints/webshop_1k_8b_preflight")), method)
preflight("8b", "grpo", "1k")
PY
exec python -u -m benchmark.webshop_restart --execute
