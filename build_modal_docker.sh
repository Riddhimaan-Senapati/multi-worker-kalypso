#!/usr/bin/env bash
# Build/publish the reusable Python/CUDA/ICP base only when dependencies change.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$repo_root/.venv/bin/python" ]]; then
    runner_python="$repo_root/.venv/bin/python"
else
    runner_python="${PYTHON:-python3}"
fi
if [[ "${1:-}" == --help ]]; then
    echo "Usage: ./build_modal_docker.sh [docker buildx build options]"
    echo "Publishes KALYPSO_MODAL_BASE_TAG (default: viniciuscsreis/kalypso-runpod:modal-base)."
    exit 0
fi
cd "$repo_root"
mkdir -p .cache/modal
image_tag="${KALYPSO_MODAL_BASE_TAG:-viniciuscsreis/kalypso-runpod:modal-base}"
docker buildx build --platform linux/amd64 --file docker/Dockerfile.modal \
    --tag "$image_tag" --push --progress plain \
    --metadata-file .cache/modal/image-build.json "$@" .
"$runner_python" - "$image_tag" <<'PY'
import json
import re
import sys
from pathlib import Path
metadata = json.loads(Path('.cache/modal/image-build.json').read_text())
digest = metadata['containerimage.digest']
assert re.fullmatch(r'sha256:[0-9a-f]{64}', digest), digest
repository = sys.argv[1].rsplit(':', 1)[0]
reference = repository + '@' + digest
path = Path('.cache/modal/image-ref.txt')
path.with_suffix('.tmp').write_text(reference + '\n')
path.with_suffix('.tmp').replace(path)
print(f'Base publicada: {reference}')
print('Próximas execuções: ./run_modal.sh --sample --model-fast --runs 1')
PY
