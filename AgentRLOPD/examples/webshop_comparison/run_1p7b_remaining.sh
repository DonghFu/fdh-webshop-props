#!/usr/bin/env bash
# Five remaining methods, matched catalog1k; use a fresh idle 8-GPU allocation.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${WEBSHOP_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate "${WEBSHOP_CONDA_ENV:-verl-webshop}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false DATASETS_MAX_WORKERS=1
exec python -u -m benchmark.webshop_remaining "$@"
