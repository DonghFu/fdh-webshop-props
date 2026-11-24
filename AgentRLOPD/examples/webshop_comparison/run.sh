#!/usr/bin/env bash
set -eo pipefail
size="${1:?Usage: bash examples/webshop_comparison/run.sh 4b|8b [--methods grpo gigpo rlsd sdar stepopsd agentopsd esopd]}"
shift
if [[ "$size" != 4b && "$size" != 8b ]]; then
  echo "Expected 4b or 8b, got: $size" >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${WEBSHOP_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate "${WEBSHOP_CONDA_ENV:-verl-webshop}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export CUDA_VISIBLE_DEVICES="${WEBSHOP_GPU_DEVICES:-0,1,2,3,4,5,6,7}"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false DATASETS_MAX_WORKERS=1
export _JAVA_OPTIONS="${_JAVA_OPTIONS:--XX:+UseSerialGC -Xss512k -Xmx1g}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
# The Python launcher locates the actual JVM and preserves an existing valid
# JAVA_HOME/JVM_PATH. bin/java may be a link or wrapper into a nested JDK.
exec python -u -m benchmark.webshop_matrix --model "$size" "$@"
