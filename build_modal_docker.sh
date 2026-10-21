#!/usr/bin/env bash
# Build the reusable dependency image locally and print the manual push command.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --help ]]; then
    echo "Usage: ./build_modal_docker.sh [docker buildx build options]"
    echo "Builds viniciuscsreis/kalypso-runpod:modal-base locally."
    echo "Prints the docker push command; does not publish the image."
    exit 0
fi
cd "$repo_root"
image_tag="viniciuscsreis/kalypso-runpod:modal-base"
docker buildx build --platform linux/amd64 --file docker/Dockerfile.waiting_http_server \
    --tag "$image_tag" --load --progress plain \
    "$@" .
printf 'Built locally: %s\n' "$image_tag"
printf '\nRun this command to publish the image:\n'
printf 'docker push %q\n' "$image_tag"
printf '\nAfter pushing: ./run_modal.sh --sample --model-fast --runs 1\n'
