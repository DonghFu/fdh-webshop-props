#!/usr/bin/env bash
set -eo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_grpo_sdar_reference.sh" 1.7b "$@"
