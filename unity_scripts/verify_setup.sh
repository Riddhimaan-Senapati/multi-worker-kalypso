#!/usr/bin/env bash
# Static checks that work on a login node (no GPU driver, so no vllm import).
set -uo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
src="${SRC:-$root/src}"
venv="$root/venv"
assets="$root/fever_assets"
cache=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache

status=0
check() {
    local label="$1"; shift
    if "$@" >/dev/null 2>&1; then
        echo "ok    $label"
    else
        echo "FAIL  $label"
        status=1
    fi
}

check "venv python" test -x "$venv/bin/python"
check "vllm 0.13.0rc4 metadata" bash -c "source '$venv/bin/activate' && python -c 'from importlib.metadata import version; assert version(\"vllm\") == \"0.13.0rc4\"'"
check "vllm imported from source" test -f "$venv/lib/python3.12/site-packages/__editable__.vllm-0.13.0rc4.pth"
check "vllm_bench CLI" "$venv/bin/vllm_bench" --help
check "coordinator flag" grep -q kalypso_coordinator "$src/vllm/entrypoints/openai/cli_args.py"
check "colbert + faiss import" "$venv/bin/python" -c "import colbert, faiss"
check "colbert checkpoint cached" test -d "$cache/models--colbert-ir--colbertv2.0"
check "qwen 7b cached" test -d "$cache/models--Qwen--Qwen2.5-7B-Instruct"
check "fever collection" test -f "$assets/fever/collections/wikipedia.tsv"
check "fever index" test -d "$assets/fever/indexes/fever_claims_1000_minimal"
for scenario in baseline round_robin affinity_hash cost_aware lmetric; do
    for gpu_class in l40s a100-40g l40s_4w; do
        check "config slurm_full_${scenario}_${gpu_class}" \
            test -f "$src/.vllm_bench/configs/slurm_full_${scenario}_${gpu_class}.yaml"
    done
done
check "config slurm_smoke_baseline" test -f "$src/.vllm_bench/configs/slurm_smoke_baseline.yaml"
check "run script" test -f "$root/run_scenario.sh"
check "result collector" test -f "$root/collect_results.py"
check "full sbatch template" test -f "$root/kalypso_full.sbatch"
check "4w sbatch template" test -f "$root/kalypso_full_4w.sbatch"
check "full collection" test -f "$root/fever_assets/full/collections/wikipedia.tsv"
check "full index" test -d "$root/fever_assets/full/indexes/wikipedia/indexes/fever_factool_wikipedia_colbert"

echo
if [[ "$status" -eq 0 ]]; then
    echo "code setup ready; GPU imports are checked inside the job"
else
    echo "code setup incomplete"
fi
exit "$status"
