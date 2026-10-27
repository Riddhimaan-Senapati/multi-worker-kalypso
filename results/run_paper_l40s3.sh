#!/usr/bin/env bash
# Re-run the L40S 3-GPU cell, one scenario per invocation.
# The first attempt lost all 12 trials to a single "local client disconnected"
# app stop. One app per scenario caps that loss at three trials.
set -uo pipefail
cd /Users/ridd/Projects/multi-worker-kalypso
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
VB=/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench/bin/vllm_bench

run() {
  echo "=== START $(date +%H:%M:%S) $*"
  "$@"
  echo "=== END   $(date +%H:%M:%S) rc=$? $*"
}

for scenario in baseline round_robin affinity_hash cost_aware; do
  run "$VB" run_scenarios --config modal_full_fever_l40s \
    --benchmark fever_no_cascade_model --scenario "$scenario"
done

echo "=== L40S3 DONE $(date +%H:%M:%S)"
