#!/usr/bin/env bash
# First verify one complete update for each size, then train fresh 150-step runs.
# Shared code must already be updated on the developer machine. No Git here.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export WEBSHOP_CONDA_ENV="${WEBSHOP_CONDA_ENV:-verl-webshop}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export JAVA_HOME="${JAVA_HOME:-/root/miniconda3/envs/verl-webshop/lib/jvm}"
export JVM_PATH="${JVM_PATH:-$JAVA_HOME/lib/server/libjvm.so}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
export PYTHONDONTWRITEBYTECODE=1
# vLLM 0.8.2 CuMemAllocator rejects expandable_segments=True. Use the
# default allocator, including when an old terminal/image exported the flag.
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF

run_stamp=$(date +%Y%m%d_%H%M%S)_${BASHPID}
mkdir -p analysis
for steps in 1 150; do
  for size in 1.7b 4b 8b; do
    model_tag=${size/./p}
    phase=full
    if [[ "$steps" == 1 ]]; then phase=smoke; fi
    output="checkpoints/webshop_ref_${model_tag}_esopd_micro1_${phase}_${run_stamp}"
    echo "[serial] model=$size phase=$phase steps=$steps output=$output"
    bash examples/webshop_comparison/run_remaining.sh \
      --model-size "$size" --methods esopd --steps "$steps" \
      --output-root "$output" --execute \
      2>&1 | tee "analysis/webshop_ref_${model_tag}_esopd_micro1_${phase}_${run_stamp}_launch.txt"
  done
done
