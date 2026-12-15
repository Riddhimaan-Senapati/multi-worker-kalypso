#!/usr/bin/env bash
# Generate the per-scenario, per-GPU-class full-corpus configs and the smoke
# gate's configs (2 % of the claims, on the bundled minimal index).
# MODEL selects the model (default Qwen/Qwen2.5-7B-Instruct); any other model
# gets configs suffixed with its lowercased name, as run_scenario.sh expects.
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
src="${SRC:-$root/src}"
configs="$src/.vllm_bench/configs"
model="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
model_tag=""
if [[ "$model" != "Qwen/Qwen2.5-7B-Instruct" ]]; then
    model_tag="_$(basename "$model" | tr 'A-Z.' 'a-z_')"
fi

write_config() {
    local name="$1" share="$2" replicas="${3:-1}"
    local services=""
    if [[ "$replicas" != 1 ]]; then
        services="services:
  worker:
    replicas: $replicas"
    fi
    cat > "$configs/$name.yaml" <<EOF
name: $name
provider: external
runs: 1
global_args:
  model: $model
  max_model_len: 8192
  max_num_seqs: 8
  max_num_batched_tokens: 1024
  gpu_memory_utilization: 0.9
  dtype: float16
$services
benchmarks:
  fever_no_cascade_model:
    script_args:
      dataset_percentage: $share
      cascade: false
EOF
}

for scenario in baseline round_robin affinity_hash cost_aware lmetric; do
    for gpu_class in l40s a100-40g; do
        write_config "slurm_full_${scenario}_${gpu_class}$model_tag" 1
    done
    write_config "slurm_full_${scenario}_l40s_4w$model_tag" 1 3
done
for scenario in baseline round_robin affinity_hash cost_aware lmetric; do
    write_config "slurm_smoke_${scenario}$model_tag" 0.02
    write_config "slurm_smoke_${scenario}_4w$model_tag" 0.02 3
done

echo "configs written:"
ls "$configs"/slurm_*.yaml
