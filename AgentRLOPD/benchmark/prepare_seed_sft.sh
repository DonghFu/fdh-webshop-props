#!/usr/bin/env bash
# SEED author's two-stage ALFWorld SFT pipeline, configured for local Qwen3.
set -euo pipefail

size="${1:?Usage: bash benchmark/prepare_seed_sft.sh 4b|8b smoke|full}"
stage="${2:?Usage: bash benchmark/prepare_seed_sft.sh 4b|8b smoke|full}"
case "$size" in 4b) model_name=Qwen3-4B ;; 8b) model_name=Qwen3-8B ;; *) exit 2 ;; esac
case "$stage" in smoke|full) ;; *) exit 2 ;; esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
seed_root="$root/third_party/SEED"
# The author scripts invoke `conda run` from child Bash processes. Activating
# an environment only defines `conda` as a function in the calling shell, so
# also expose the executable to those children through PATH.
conda_executable="${CONDA_EXE:-/root/miniconda3/bin/conda}"
if [[ ! -x "$conda_executable" ]]; then
  echo "Conda executable not found: $conda_executable" >&2
  exit 1
fi
export PATH="$(dirname "$conda_executable"):$PATH"
# Conda may export HOST=x86_64-conda-linux-gnu. The author script also uses
# HOST as the vLLM bind address, so override the build triplet explicitly.
export HOST="${POLICY_HOST:-127.0.0.1}"
# The server environment has an HTTP proxy that returns 503 for loopback URLs.
# Both curl readiness checks and Python's API clients need a local bypass.
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export MODEL_PATH="$MODELS_ROOT/$model_name"
export ALFWORLD_DATA="${ALFWORLD_DATA:-/gemini/space/sqs1/datasets/alfworld}"
export CONDA_ENV="${CONDA_ENV:-verl-agent}"
export VLLM_CONDA_ENV="$CONDA_ENV"
export SFT_CONDA_ENV="$CONDA_ENV"
export MODEL_NAME="$model_name"
export POLICY_MODEL="$model_name"
# The Qwen-self variant uses the same local vLLM service for policy rollouts
# and hindsight-skill annotations. These can be overridden for another teacher.
export SKILL_BASE_URL="${SKILL_BASE_URL:-http://127.0.0.1:60001/v1}"
export SKILL_API_KEY="${SKILL_API_KEY:-EMPTY}"
export SKILL_MODEL="${SKILL_MODEL:-$model_name}"
export DATA_PARALLEL_SIZE="${DATA_PARALLEL_SIZE:-1}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
export RUN_MODE="$stage"
export TRAINER_LOGGER="${TRAINER_LOGGER:-['console']}"

if [[ ! -f "$MODEL_PATH/config.json" || ! -d "$ALFWORLD_DATA" ]]; then
  echo "Missing model or ALFWorld data: $MODEL_PATH / $ALFWORLD_DATA" >&2
  exit 1
fi

data_dir="$root/checkpoints/seed_sft_data_${size}_${stage}"
sft_dir="$root/checkpoints/seed_sft_train_${size}_${stage}"
export_dir="$MODELS_ROOT/${model_name}-alfworld-seed-sft"
if [[ "$stage" == smoke ]]; then
  export_dir="${export_dir}-smoke"
  export NPROC_PER_NODE=1 SFT_CUDA_VISIBLE_DEVICES=0 TRAIN_BATCH_SIZE=1 TOTAL_EPOCHS=1
else
  export NPROC_PER_NODE=8 TOTAL_EPOCHS=3
fi

mkdir -p "$data_dir" "$sft_dir"
cd "$seed_root"
echo "[SEED SFT] Preparing $model_name/$stage with author pipeline"
OUTPUT_DIR="$data_dir" bash scripts/sft/alfworld/prepare_data.sh 2>&1 | tee "$data_dir/prepare.log"
echo "[SEED SFT] Training and exporting $export_dir"
DATA_DIR="$data_dir" OUTPUT_DIR="$sft_dir" EXPORT_MODEL_DIR="$export_dir" \
  bash scripts/sft/alfworld/train_sft.sh 2>&1 | tee "$sft_dir/train.log"
test -f "$export_dir/config.json"
echo "[SEED SFT] Ready: $export_dir"
