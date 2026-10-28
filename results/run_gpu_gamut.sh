#!/usr/bin/env bash
# Fill the remaining cells of the full-FEVER layout x GPU matrix.
# Each cell is its own Modal app, so a failure in one does not stop the rest.
set -uo pipefail
cd /Users/ridd/Projects/multi-worker-kalypso
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
VB=/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench/bin/vllm_bench

run() {
  echo "=== START $(date +%H:%M:%S) $*"
  "$@"
  echo "=== END   $(date +%H:%M:%S) rc=$? $*"
}

run "$VB" run_scenarios --config modal_full_fever_single_a100 \
  --benchmark fever_no_cascade_model --scenario baseline

run "$VB" run_scenarios --config modal_full_fever_baseline_l40s \
  --benchmark fever_no_cascade_model --scenario baseline

run "$VB" run_scenarios --config modal_full_fever_single \
  --benchmark fever_no_cascade_model --scenario baseline

run "$VB" run_scenarios --config modal_full_fever_l40s \
  --benchmark fever_no_cascade_model \
  --scenario baseline round_robin affinity_hash cost_aware

echo "=== GAMUT DONE $(date +%H:%M:%S)"
