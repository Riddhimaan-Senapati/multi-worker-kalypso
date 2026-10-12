#!/usr/bin/env bash
# Bounded 7B comparison; trailing runpod.py options override these defaults.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
if [[ -n "${KALYPSO_PYTHON:-}" ]]; then
    benchmark_python="$KALYPSO_PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
    benchmark_python="$VIRTUAL_ENV/bin/python"
elif [[ -x /opt/venv/bin/python ]]; then
    benchmark_python=/opt/venv/bin/python
else
    benchmark_python=python3
fi
exec "$benchmark_python" runpod.py \
    --profile a40-7b --model "${MODEL:-Qwen/Qwen2.5-7B-Instruct}" \
    --suite short --repeats 3 --timeout medec=900 --total-timeout 1800 "$@"
