#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /gemini/space/fdh/verl-agent
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="/gemini/space/fdh/AgentRLOPD"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export _JAVA_OPTIONS="-XX:+UseSerialGC -Xss512k -Xmx2g"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ALLREDUCE_USE_SYMM_MEM=0 NCCL_CUMEM_ENABLE=0
exec python experiment.py "$@"
