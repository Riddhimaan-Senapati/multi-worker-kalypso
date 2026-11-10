#!/usr/bin/env bash
# Install the external vllm_bench CLI (release v0.1.4) into the Kalypso venv.
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
venv="$root/venv"
cli="$root/vllm_bench_src"

if [[ ! -d "$cli/.git" ]]; then
    git clone --quiet https://github.com/viniciusCSreis/vllm_benchmark "$cli"
fi
git -C "$cli" fetch --quiet origin
# Drop the old fork patch if this checkout still carries it.
git -C "$cli" checkout --quiet -- .
git -C "$cli" checkout --quiet v0.1.4

"$venv/bin/python" -m pip install --quiet -e "$cli" --no-deps
"$venv/bin/vllm_bench" --help >/dev/null
echo "vllm_bench installed from $cli"
