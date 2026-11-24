#!/usr/bin/env bash
# Activate a manually prepared image environment; never create/install packages.
source "${SCIENCEWORLD_CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
conda activate "${SCIENCEWORLD_CONDA_ENV:-verl-scienceworld}"
if [[ -x "$CONDA_PREFIX/lib/jvm/bin/java" ]]; then
  export JAVA_HOME="$CONDA_PREFIX/lib/jvm"
elif [[ -x "$CONDA_PREFIX/bin/java" ]]; then
  export JAVA_HOME="$CONDA_PREFIX"
else
  echo "Java not found in ScienceWorld environment: $CONDA_PREFIX" >&2
  return 1
fi
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export SCIENCEWORLD_DATA_ROOT="${SCIENCEWORLD_DATA_ROOT:-/gemini/space/sqs1/datasets}"
export MODELS_ROOT="${MODELS_ROOT:-/gemini/space/sqs1/models}"
