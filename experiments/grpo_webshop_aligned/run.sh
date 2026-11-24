#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fdh=$(cd "$work/../.." && pwd)
cd "$fdh/AgentRLOPD"
env_root="$fdh/verl-agent"
export JAVA_HOME="$env_root/share/webshop-java/usr/lib/jvm/java-11-openjdk-amd64"
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
export PATH="$env_root/bin:$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1,2,3 RAY_ADDRESS=local
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 DATASETS_MAX_WORKERS=1
export _JAVA_OPTIONS='-XX:+UseSerialGC -Xss512k -Xmx1g' WANDB_MODE=disabled
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
exec "$env_root/bin/python" -u -m verl.trainer.main_ppo --config-path "$work" --config-name resolved "$@"
