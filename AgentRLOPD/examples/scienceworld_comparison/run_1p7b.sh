#!/usr/bin/env bash
set -eo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_pair.sh" 1p7b "$@"
