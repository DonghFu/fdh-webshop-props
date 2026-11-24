#!/usr/bin/env bash
# Existing verified GPU image; AppWorld itself lives in a separate CPU env.
source "${APPWORLD_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate "${APPWORLD_CONDA_ENV:-verl-agent}"
export PYTHONPATH="$PWD"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export APPWORLD_ROOT="${APPWORLD_ROOT:-/gemini/space/sqs1/datasets/appworld}"
export APPWORLD_SERVER_PYTHON="${APPWORLD_SERVER_PYTHON:-/root/miniconda3/envs/appworld/bin/python}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
