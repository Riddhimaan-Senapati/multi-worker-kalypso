#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
source "${KALYPSO_VENV:-/opt/venv}/bin/activate"
exec python -m tools.bench_v2.runner
