#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
docker build --platform linux/amd64 -f tools/modal/docker/Dockerfile.modal -t viniciuscsreis/kalypso-runpod:latest .
docker push viniciuscsreis/kalypso-runpod:latest
