#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 {binary|beta} OUTPUT_DIR [--prepare-only]" >&2
    exit 2
}

[[ $# -ge 2 && $# -le 3 ]] || usage
variant=$1
case "$variant" in binary|beta) ;; *) usage ;; esac
mode=${3:-}
[[ -z "$mode" || "$mode" == --prepare-only ]] || usage

here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=cf3420ae806a580d4f5d5e02c6b43838d747091a
if ! git -C "$repo" cat-file -e "$base^{commit}"; then
    echo "Fetch the repository history so that source base $base is available." >&2
    exit 1
fi

: "${WEBSHOP_VERL_ENV:?Set WEBSHOP_VERL_ENV to the verl-agent environment prefix}"
: "${WEBSHOP_MODEL_DIR:?Set WEBSHOP_MODEL_DIR to the local Qwen3-1.7B model}"
: "${WEBSHOP_ASSETS_DIR:?Set WEBSHOP_ASSETS_DIR to the WebShop-1K catalog and indexes}"
: "${WEBSHOP_PARQUET_DIR:?Set WEBSHOP_PARQUET_DIR to the WebShop train/test Parquet directory}"
: "${WEBSHOP_SKILL_API_KEY_FILE:?Set WEBSHOP_SKILL_API_KEY_FILE to a credential file outside the repository}"
for required_path in "$WEBSHOP_VERL_ENV" "$WEBSHOP_MODEL_DIR" "$WEBSHOP_ASSETS_DIR" \
    "$WEBSHOP_PARQUET_DIR" "$WEBSHOP_SKILL_API_KEY_FILE"; do
    if [[ "$required_path" != /* ]]; then
        echo "WebShop dependency paths must be absolute." >&2
        exit 2
    fi
done
python="$WEBSHOP_VERL_ENV/bin/python"
test -x "$python"
test -r "$WEBSHOP_MODEL_DIR/config.json"
test -r "$WEBSHOP_ASSETS_DIR/items_shuffle_1000.json"
test -d "$WEBSHOP_ASSETS_DIR/indexes"
test -r "$WEBSHOP_PARQUET_DIR/train.parquet"
test -r "$WEBSHOP_PARQUET_DIR/test.parquet"
test -r "$WEBSHOP_SKILL_API_KEY_FILE"
test -s "$WEBSHOP_SKILL_API_KEY_FILE"

mkdir -p "$2"
out=$(cd "$2" && pwd)
if [[ -e "$out/variant.txt" ]]; then
    if [[ $(cat "$out/variant.txt") != "$variant" ]]; then
        echo "This run directory belongs to a different variant." >&2
        exit 2
    fi
    cmp -s "$here/eval_panel.json" "$out/eval_panel.json"
    cmp -s "$here/eval_panel.json" "$out/recovery/prior_eval_panel.json"
else
    if [[ -e "$out/resolved.yaml" || -e "$out/checkpoints" ]]; then
        echo "Use a new output directory or a run created by this launcher." >&2
        exit 2
    fi
    mkdir -p "$out/recovery"
    "$python" - "$here/resolved.template.yaml" "$out" "$repo" <<'PY'
import json
import os
from pathlib import Path
import sys

template, output, repository = map(Path, sys.argv[1:])
paths = {
    "@OUTPUT@": str(output),
    "@PARQUET@": os.environ["WEBSHOP_PARQUET_DIR"],
    "@MODEL@": os.environ["WEBSHOP_MODEL_DIR"],
    "@SKILLS@": str(repository / "AgentRLOPD/skills/alfworld"),
    "@RUN_NAME@": output.name,
}
lines = []
for line in template.read_text().splitlines():
    key, separator, value = line.partition(": ")
    replacement = next(((marker, path) for marker, path in paths.items() if value.startswith(marker)), None)
    if replacement:
        marker, path = replacement
        line = key + separator + json.dumps(path + value[len(marker):])
    lines.append(line)
(output / "resolved.yaml").write_text("\n".join(lines) + "\n")
PY
    cp "$here/eval_panel.json" "$out/eval_panel.json"
    cp "$here/eval_panel.json" "$out/recovery/prior_eval_panel.json"
    printf '%s\n' "$variant" > "$out/variant.txt"
fi
cp "$here/recovery/"{supervisor.py,train.py,storage_retry.py,sitecustomize.py} "$out/recovery/"

runtime_root=$(mktemp -d /tmp/fdh-props-code.XXXXXX)
git -C "$repo" archive "$base" \
    AgentRLOPD/agent_system AgentRLOPD/es_opd AgentRLOPD/verl AgentRLOPD/webshop_online_props \
    | tar -xf - -C "$runtime_root"
runtime="$runtime_root/AgentRLOPD"
cp -a "$here/source/." "$runtime/"
cp "$here/variants/$variant/skills.py" "$runtime/webshop_online_props/skills.py"
cp -a "$WEBSHOP_ASSETS_DIR" "$runtime/webshop-data"
webshop="$runtime/agent_system/environments/env_package/webshop/webshop"
ln -sfn "$runtime/webshop-data" "$webshop/data"
ln -sfn "$runtime/webshop-data/indexes" "$webshop/search_engine/indexes"
printf '%s\n' "$runtime" > "$out/runtime_path"

if [[ "$mode" == --prepare-only ]]; then
    printf 'Prepared %s in %s\nRuntime source: %s\n' "$variant" "$out" "$runtime"
    exit 0
fi

export PROPS_RUN="$out"
export PROPS_PREVIOUS_CONFIG="$out/resolved.yaml"
export PROPS_IO_ATTEMPT="$out/recovery"
export PROPS_LOG="$out/train.log"
export PROPS_IO_LOCAL
PROPS_IO_LOCAL=$(mktemp -d /tmp/fdh-props-io.XXXXXX)
cp "$out/recovery/"{supervisor.py,train.py,storage_retry.py,sitecustomize.py} "$PROPS_IO_LOCAL/"
printf '%s\n' "$PROPS_IO_LOCAL" > "$out/recovery/local_path"
export PROPS_SHARED_READ_RETRY=1
export JAVA_HOME="${JAVA_HOME:-$WEBSHOP_VERL_ENV/share/webshop-java/usr/lib/jvm/java-11-openjdk-amd64}"
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
test -r "$JVM_PATH"
export PATH="$WEBSHOP_VERL_ENV/bin:$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PROPS_IO_LOCAL:$runtime" CUDA_VISIBLE_DEVICES=0,1,2,3 RAY_ADDRESS=local
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 DATASETS_MAX_WORKERS=1
export _JAVA_OPTIONS='-XX:+UseSerialGC -Xss512k -Xmx1g' WANDB_MODE=disabled
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv > "$out/gpus.csv"
hostname > "$out/hostname"
cd "$runtime"
exec "$python" -u "$PROPS_IO_LOCAL/supervisor.py"
