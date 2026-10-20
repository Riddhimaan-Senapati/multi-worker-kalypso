#!/usr/bin/env bash
# Upload current project, run detached, and sync results every five minutes.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$repo_root/.venv/bin/python" ]]; then
    runner_python="$repo_root/.venv/bin/python"
else
    runner_python="${PYTHON:-python3}"
fi
exec "$runner_python" "$repo_root/tools/manage_modal_run.py" "$@"
