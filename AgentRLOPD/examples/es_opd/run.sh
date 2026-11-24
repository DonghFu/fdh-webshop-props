#!/usr/bin/env bash
set -euo pipefail
ES_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ES_ROOT"
export PYTHONPATH="$ES_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python -m es_opd.launch "$@"
