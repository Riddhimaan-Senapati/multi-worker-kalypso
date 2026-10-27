#!/usr/bin/env bash
# Replace the L40S 3-GPU round_robin repeats lost to capacity errors.
set -uo pipefail
cd /Users/ridd/Projects/multi-worker-kalypso
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
VB=/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench/bin/vllm_bench

echo "=== START $(date +%H:%M:%S) round_robin L40S:3"
"$VB" run_scenarios --config modal_full_fever_l40s \
  --benchmark fever_no_cascade_model --scenario round_robin
echo "=== END   $(date +%H:%M:%S) rc=$?"
