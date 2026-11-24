#!/usr/bin/env bash
# Fresh calibration and fresh matrix after an action-alignment code change.
# No Git, checkpoint deletion, process termination, installation or resume.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
task="${1:-scienceworld}"
case "$task" in scienceworld|search) ;; *) echo "Usage: $0 scienceworld|search" >&2; exit 2 ;; esac
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export SCIENCEWORLD_CONDA_ENV="${SCIENCEWORLD_CONDA_ENV:-verl-scienceworld}"
export SCIENCEWORLD_DATA_ROOT="${SCIENCEWORLD_DATA_ROOT:-/gemini/space/sqs1/datasets}"
export SEARCH_DATA="${SEARCH_DATA:-/gemini/space/sqs1/datasets/searchR1}"
export SEARCH_PROCESSED="${SEARCH_PROCESSED:-/gemini/space/sqs1/datasets/searchR1_processed_direct}"
export E5_MODEL="${E5_MODEL:-$MODELS_ROOT/e5-base-v2}"
export FEEDBACK_AUDIT_ROOT="${FEEDBACK_AUDIT_ROOT:-checkpoints/feedback_signal_audit_4b_s0_alignment_v2}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
run_stamp="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_${BASHPID}"
mkdir -p analysis
bash examples/es_opd/run_feedback_audits_4b.sh "$task"
source /root/miniconda3/etc/profile.d/conda.sh
unset JAVA_HOME JVM_PATH
if [[ "$task" == scienceworld ]]; then
  source examples/scienceworld_comparison/activate.sh
else
  conda activate verl-agent
fi
bash examples/es_opd/run_feedback_pilot.sh matrix \
  --task "$task" --steps 20 \
  --audit-root "$FEEDBACK_AUDIT_ROOT/$task" \
  --output-root "checkpoints/feedback_pilot_${task}_4b_20_alignment_v2_${run_stamp}" \
  2>&1 | tee "analysis/feedback_pilot_${task}_4b_alignment_v2_${run_stamp}_launch.txt"
