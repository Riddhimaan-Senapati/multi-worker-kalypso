#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
# Accept the same model flag as runpod.py, while preserving vLLM passthrough.
serve_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "--model requires a model ID or path" >&2; exit 2; }
            export MODEL="$2"; shift 2 ;;
        --model=*)
            export MODEL="${1#--model=}"
            [[ -n "$MODEL" ]] || { echo "--model requires a model ID or path" >&2; exit 2; }
            shift ;;
        *) serve_args+=("$1"); shift ;;
    esac
done
set -- ${serve_args[@]+"${serve_args[@]}"}
venv="${KALYPSO_VENV:-${VIRTUAL_ENV:-}}"
if [[ -z "$venv" ]]; then
    if [[ -x /opt/venv/bin/python ]]; then
        venv=/opt/venv
    else
        venv="$repo_root/.venv"
    fi
fi
if [[ ! -f "$venv/bin/activate" ]]; then
    echo "Virtual environment not found: $venv. Run tools/setup_runpod.sh first." >&2
    exit 1
fi
source "$venv/bin/activate"

# The wheel's console script can import site-packages while model-inspection
# subprocesses import this checkout from cwd. Require one installed checkout.
python - "$repo_root" <<'PY'
import json
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(sys.argv[1]).resolve()
try:
    direct_url = json.loads(distribution("vllm").read_text("direct_url.json") or "{}")
except PackageNotFoundError:
    direct_url = {}

url = urlsplit(direct_url.get("url", ""))
installed_here = (
    direct_url.get("dir_info", {}).get("editable", False)
    and url.scheme == "file"
    and Path(unquote(url.path)).resolve() == root
)
if not installed_here or not (root / "vllm/_version.py").is_file() or not list(
    (root / "vllm").glob("_C*.so")
):
    raise SystemExit(
        "This checkout is not installed with its native extensions in the active "
        "environment. On RunPod, first run:\n"
        f"  cd {root}\n"
        "  bash tools/setup_runpod.sh\n"
        "Then run bash tools/serve_gpu.sh again."
    )
PY


# Conservative defaults also support small GPUs. runpod.py passes the tested
# A40 batch limits through MAX_NUM_SEQS/MAX_NUM_BATCHED_TOKENS. Full Contract-NLI
# includes documents over 11k tokens; use MAX_MODEL_LEN=32768 for that dataset.
# Passthrough CLI flags override these defaults.

exec vllm serve "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.3}" \
    --enable-prefix-caching \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-512}" \
    --max-model-len "${MAX_MODEL_LEN:-2048}" \
    --max-num-seqs "${MAX_NUM_SEQS:-2}" \
    --dtype float16 \
    --host "${HOST:-127.0.0.1}" \
    --port "${PORT:-8000}" \
    "$@"
