#!/usr/bin/env bash
# Generate the per-scenario, per-GPU-class full-corpus configs.
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
src="$root/src"
configs="$src/.vllm_bench/configs"

for scenario in baseline round_robin affinity_hash cost_aware; do
    for gpu_class in l40s a100-40g; do
        cat > "$configs/slurm_full_${scenario}_${gpu_class}.yaml" <<EOF
name: slurm_full_${scenario}_${gpu_class}
provider: external
runs: 1
global_args:
  model: Qwen/Qwen2.5-7B-Instruct
  max_model_len: 8192
  max_num_seqs: 8
  max_num_batched_tokens: 1024
  gpu_memory_utilization: 0.9
  dtype: float16
benchmarks:
  fever_no_cascade_model:
    script_args:
      dataset_percentage: 1
      cascade: false
EOF
    done
done

echo "configs written:"
ls "$configs"/slurm_full_*.yaml
