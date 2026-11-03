#!/usr/bin/env bash
# Install the external vllm_bench CLI into the Kalypso venv, with the fork patch.
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
src="$root/src"
venv="$root/venv"
cli="$root/vllm_bench_src"

if [[ ! -d "$cli/.git" ]]; then
    git clone --quiet https://github.com/viniciusCSreis/vllm_benchmark "$cli"
fi
git -C "$cli" fetch --quiet origin
git -C "$cli" checkout --quiet a8a94f1
if ! git -C "$cli" diff --quiet; then
    git -C "$cli" checkout --quiet -- .
fi
git -C "$cli" apply "$src/docs/patches/vllm-benchmark-kalypso-fork.patch"

"$venv/bin/python" -m pip install --quiet -e "$cli" --no-deps
"$venv/bin/vllm_bench" --help >/dev/null
echo "vllm_bench installed from $cli"
