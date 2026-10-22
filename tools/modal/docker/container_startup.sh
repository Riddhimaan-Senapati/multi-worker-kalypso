#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export VLLM_VERSION_OVERRIDE=0.13.0rc4
source "${KALYPSO_VENV:-/opt/venv}/bin/activate"
exec python tools/bench_v2/cli/run_cli.py --execute-trial "$@"
