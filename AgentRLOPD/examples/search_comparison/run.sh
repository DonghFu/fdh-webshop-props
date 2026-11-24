#!/usr/bin/env bash
set -eo pipefail
size="${1:?Usage: bash examples/search_comparison/run.sh 1.7b|4b|8b [arguments]}"
shift
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${SEARCH_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate "${SEARCH_CONDA_ENV:-verl-agent}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export SEARCH_DATA="${SEARCH_DATA:-/gemini/space/sqs1/datasets/searchR1}"
export SEARCH_PROCESSED="${SEARCH_PROCESSED:-/gemini/space/sqs1/datasets/searchR1_processed_direct}"
export E5_MODEL="${E5_MODEL:-/gemini/space/sqs1/models/e5-base-v2}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false DATASETS_MAX_WORKERS=1
export PYTHONUNBUFFERED=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
exec python -u -m benchmark.search_matrix --model "$size" "$@"
