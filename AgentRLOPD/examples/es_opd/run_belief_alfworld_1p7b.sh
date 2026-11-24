#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${COMPARISON_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate verl-agent
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-/gemini/space/sqs1/datasets/alfworld}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
exec python -B -u -m benchmark.esopd_belief_alfworld --model 1.7b "$@"
