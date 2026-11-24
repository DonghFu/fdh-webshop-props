#!/usr/bin/env bash
# Run inside an idle training allocation. No Git, installation or process cleanup.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${WEBSHOP_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate "${WEBSHOP_CONDA_ENV:-verl-webshop}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -u -m benchmark.webshop_official_reference "$@"
