#!/usr/bin/env bash
set -euo pipefail
cd /Users/ridd/Projects/multi-worker-kalypso
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
exec /private/var/folders/5p/lfrs00fd0w94kttwx47pd57h0000gn/T/opencode/vbench/bin/vllm_bench run_scenarios \
  --config modal_full_fever \
  --benchmark fever_no_cascade_model \
  --scenario baseline round_robin affinity_hash cost_aware
