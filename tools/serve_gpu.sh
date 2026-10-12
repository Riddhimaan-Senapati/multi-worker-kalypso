#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source "${KALYPSO_VENV:-$repo_root/.venv}/bin/activate"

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


# 2048 keeps memory low on 8 GiB machines. The benchmark clients send
# longer documents; contract-nli tokenizes to 2743, so pass
# --max-model-len 8192 to run them. Passthrough flags override this one
# because argparse keeps the last value of a repeated flag.

exec vllm serve "${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.3}" \
    --enable-prefix-caching \
    --max-num-batched-tokens 512 \
    --max-model-len 2048 \
    --max-num-seqs 2 \
    --dtype float16 \
    --host "${HOST:-127.0.0.1}" \
    --port "${PORT:-8000}" \
    "$@"
