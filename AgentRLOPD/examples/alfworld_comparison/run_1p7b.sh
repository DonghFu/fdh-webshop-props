#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${COMPARISON_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate verl-agent
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-/gemini/space/sqs1/datasets/alfworld}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
exec python -u -m benchmark.onep7_comparison --task alfworld "$@"
