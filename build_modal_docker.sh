#!/usr/bin/env bash
# Build the reusable dependency image locally and print the manual push command.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --help ]]; then
    echo "Usage: ./build_modal_docker.sh [docker buildx build options]"
    echo "Builds KALYPSO_MODAL_BASE_TAG locally (default: viniciuscsreis/kalypso-runpod:modal-base)."
    echo "Prints the docker push command; does not publish the image."
    exit 0
fi
cd "$repo_root"
mkdir -p .cache/modal
image_tag="${KALYPSO_MODAL_BASE_TAG:-viniciuscsreis/kalypso-runpod:modal-base}"
docker buildx build --platform linux/amd64 --file docker/Dockerfile.waiting_http_server \
    --tag "$image_tag" --load --progress plain \
    --metadata-file .cache/modal/image-build.json "$@" .
# A local build digest may differ from the registry manifest digest. Save the
# tag so subsequent runs select the image after it has been pushed manually.
printf '%s\n' "$image_tag" > .cache/modal/image-ref.tmp
mv .cache/modal/image-ref.tmp .cache/modal/image-ref.txt
printf 'Built locally: %s\n' "$image_tag"
printf '\nRun this command to publish the image:\n'
printf 'docker push %q\n' "$image_tag"
printf '\nAfter pushing: ./run_modal.sh --sample --model-fast --runs 1\n'
