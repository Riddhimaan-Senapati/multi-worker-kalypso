#!/usr/bin/env bash
# Three repeats of every cell in the full-FEVER layout x GPU matrix.
# Ordered by value: the two coordinator sets first, then the four baselines.
# Every config sets runs: 3. A failed trial does not stop the remaining trials.
set -uo pipefail
cd /Users/ridd/Projects/multi-worker-kalypso
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
VB=/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench/bin/vllm_bench

run() {
  echo "=== START $(date +%H:%M:%S) $*"
  "$@"
  echo "=== END   $(date +%H:%M:%S) rc=$? $*"
}

run "$VB" run_scenarios --config modal_full_fever \
  --benchmark fever_no_cascade_model \
  --scenario baseline round_robin affinity_hash cost_aware

run "$VB" run_scenarios --config modal_full_fever_l40s \
  --benchmark fever_no_cascade_model \
  --scenario baseline round_robin affinity_hash cost_aware

for cell in modal_full_fever_baseline modal_full_fever_baseline_l40s \
            modal_full_fever_single_a100 modal_full_fever_single; do
  run "$VB" run_scenarios --config "$cell" \
    --benchmark fever_no_cascade_model --scenario baseline
done

echo "=== PAPER TABLE DONE $(date +%H:%M:%S)"
