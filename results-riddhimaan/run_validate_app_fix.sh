#!/usr/bin/env bash
# Exercise the deployed-app fix on 20 claims.
set -uo pipefail
cd /Users/ridd/Projects/multi-worker-kalypso
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
VB=/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench/bin/vllm_bench
echo "=== START $(date +%H:%M:%S)"
"$VB" run_scenarios --config _validate_app_fix \
  --benchmark fever_no_cascade_model --scenario baseline
echo "=== END   $(date +%H:%M:%S) rc=$?"
