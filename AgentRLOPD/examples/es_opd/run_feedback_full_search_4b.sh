#!/usr/bin/env bash
# Developer machine updates shared code. No Git or package installation here.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl-agent
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export SEARCH_DATA="${SEARCH_DATA:-/gemini/space/sqs1/datasets/searchR1}"
export SEARCH_PROCESSED="${SEARCH_PROCESSED:-/gemini/space/sqs1/datasets/searchR1_processed_direct}"
export E5_MODEL="${E5_MODEL:-$MODELS_ROOT/e5-base-v2}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD"
unset JAVA_HOME JVM_PATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
exec python -B -u -m benchmark.feedback_full "$@"
