#!/usr/bin/env bash
# Serial independent audits; an unsuccessful task is reported at the end.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [[ "${1:-}" == --one ]]; then
  task="${2:?Missing task}"
  audit_root="${3:?Missing audit root}"
  source /root/miniconda3/etc/profile.d/conda.sh
  unset JAVA_HOME JVM_PATH
  case "$task" in
    alfworld|search) conda activate verl-agent ;;
    scienceworld) source examples/scienceworld_comparison/activate.sh ;;
    webshop) conda activate verl-webshop ;;
    *) echo "Unknown audit task: $task" >&2; exit 2 ;;
  esac
  exec bash examples/es_opd/run_feedback_pilot.sh audit \
    --task "$task" --output-root "$audit_root/$task" \
    --skip-completed --retry-failed
fi

export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-/gemini/space/sqs1/datasets/alfworld}"
export SCIENCEWORLD_CONDA_ENV="${SCIENCEWORLD_CONDA_ENV:-verl-scienceworld}"
export SCIENCEWORLD_DATA_ROOT="${SCIENCEWORLD_DATA_ROOT:-/gemini/space/sqs1/datasets}"
export SEARCH_DATA="${SEARCH_DATA:-/gemini/space/sqs1/datasets/searchR1}"
export SEARCH_PROCESSED="${SEARCH_PROCESSED:-/gemini/space/sqs1/datasets/searchR1_processed_direct}"
export E5_MODEL="${E5_MODEL:-$MODELS_ROOT/e5-base-v2}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
audit_root="${FEEDBACK_AUDIT_ROOT:-checkpoints/feedback_signal_audit_4b_s0_v1}"
run_stamp="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
mkdir -p analysis
tasks=("$@")
if [[ ${#tasks[@]} -eq 0 ]]; then tasks=(alfworld scienceworld search webshop); fi
failures=0
for task in "${tasks[@]}"; do
  echo "[feedback-audit] task=$task"
  if bash examples/es_opd/run_feedback_audits_4b.sh --one "$task" "$audit_root" \
    2>&1 | tee "analysis/feedback_audit_${task}_${run_stamp}_launch.txt"; then
    echo "[feedback-audit] completed or verified: $task"
  else
    failures=$((failures+1))
    echo "[feedback-audit] FAILED $task; retained log; checking next independent task" >&2
  fi
done
if [[ $failures -ne 0 ]]; then
  echo "[feedback-audit] $failures audit task(s) failed; do not start their short matrices" >&2
  exit 1
fi
echo "[feedback-audit] all requested tasks verified"
