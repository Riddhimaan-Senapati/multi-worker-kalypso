#!/usr/bin/env bash
# Two more L40S 3-GPU round_robin repeats. Earlier attempts lost trials to a
# client disconnect that stopped the Modal app mid-run.
set -uo pipefail
cd /Users/ridd/Projects/multi-worker-kalypso
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
VB=/private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench/bin/vllm_bench
echo "=== START $(date +%H:%M:%S)"
"$VB" run_scenarios --config _paper_l40s_retry \
  --benchmark fever_no_cascade_model --scenario round_robin
echo "=== END   $(date +%H:%M:%S) rc=$?"
