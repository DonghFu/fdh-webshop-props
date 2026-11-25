set -euo pipefail
root=/gemini/space/fdh/experiments/webshop_memory_v1
cd "$root/code"
mapfile -t prior < /tmp/webshop-online-props-production
export PROPS_RUN="${prior[0]}"
test "$PROPS_RUN" = /gemini/space/fdh/experiments/props_webshop_online6_h30_20261124_172010_1635
export PROPS_ATTEMPT=resume35_memory_v1_20261125
export PROPS_PREVIOUS_CONFIG="$PROPS_RUN/attempts/resume35_exclude40_20261125_094501/retry-policy/resolved.yaml"
export JAVA_HOME=/gemini/space/fdh/verl-agent/share/webshop-java/usr/lib/jvm/java-11-openjdk-amd64
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
export PATH="/gemini/space/fdh/verl-agent/bin:$JAVA_HOME/bin:$PATH" PYTHONPATH="$root/code:$root" CUDA_VISIBLE_DEVICES=0,1,2,3 RAY_ADDRESS=local
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 DATASETS_MAX_WORKERS=1
export _JAVA_OPTIONS='-XX:+UseSerialGC -Xss512k -Xmx1g' WANDB_MODE=disabled
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
test -s /gemini/space/fdh/.secrets/deepseek_api_key
test -s "$PROPS_PREVIOUS_CONFIG"
log="$PROPS_RUN.$PROPS_ATTEMPT.$(TZ=Asia/Shanghai date +%H%M%S).log"
if ps -p "${prior[1]}" -o stat= | grep -qv '^Z'; then echo 'PROPS launcher still alive'; exit 1; fi
nohup setsid bash -c '"$1" -u "$2/run_optimized.py"; rc=$?; echo "$rc" >"${3%.log}.exit"; exit "$rc"' _ /gemini/space/fdh/verl-agent/bin/python "$root" "$log" >"$log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$PROPS_RUN" "$pid" "$log" "$PROPS_ATTEMPT" >/tmp/webshop-online-props-production.next
mv /tmp/webshop-online-props-production.next /tmp/webshop-online-props-production
cat /tmp/webshop-online-props-production
