#!/usr/bin/env bash
# One idle 8-GPU allocation: GRPO then SDAR, each fresh, with isolated 1k retrieval.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

model_size="${1:-}"
case "$model_size" in
  1.7b) model_name=Qwen3-1.7B; run_label=1p7b ;;
  4b) model_name=Qwen3-4B; run_label=4b ;;
  *) echo "Usage: $0 {1.7b|4b} [--output-root NEW_DIRECTORY]" >&2; exit 2 ;;
esac
shift
pair_root="checkpoints/webshop_ref_${run_label}_$(date +%Y%m%d_%H%M%S)_$$"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-root)
      [[ $# -ge 2 && -n "$2" ]] || { echo "--output-root requires a new directory" >&2; exit 2; }
      pair_root="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

source "${WEBSHOP_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate "${WEBSHOP_CONDA_ENV:-verl-webshop}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false DATASETS_MAX_WORKERS=1
# Do not inherit a path to another editable checkout in Ray workers or CPU probes.
export PYTHONPATH="$PWD"
pair_root=$(python -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$pair_root")
mkdir -p "$(dirname "$pair_root")"
mkdir "$pair_root"  # Refuse reuse; never resume an old checkpoint.
exec > >(tee "$pair_root/launch.log") 2>&1
echo "[pair] model=$model_name; output=$pair_root"
echo "[pair] GRPO then SDAR; 8 GPUs; 150 steps each; fresh foundation model for each method"
echo "[pair] Released-code sampling; the paper's unpublished fixed task lists are not available"

python -u -m benchmark.webshop_data_manifest --probe-index-content \
  --output "$pair_root/data_manifest.json"
python - "$pair_root/data_manifest.json" <<'PY'
import json, sys
from pathlib import Path
from benchmark.webshop_official_reference import ROOT, validate_matched_data_manifest
manifest = json.loads(Path(sys.argv[1]).read_text())
contract = json.loads((ROOT / "analysis/webshop_published_data_contract_20261015.json").read_text())
validate_matched_data_manifest(manifest, contract)
print("[pair] PASS: audited data hashes and all 1000 original index texts match", flush=True)
PY

for method in grpo sdar; do
  echo "[pair] START $method / $model_name"
  python -u -m benchmark.webshop_official_reference \
    --method "$method" --mode train --layout paper8 \
    --model-size "$model_size" --model "$MODELS_ROOT/$model_name" \
    --retrieval catalog1k --training-steps 150 --save-freq 10 \
    --gpus 0,1,2,3,4,5,6,7 --output "$pair_root/$method" --execute
  echo "[pair] FINISHED $method / $model_name"
done
echo "[pair] Both methods completed. Small Git-return evidence: analysis/webshop_official_*.json"
