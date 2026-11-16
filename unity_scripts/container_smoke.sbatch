#!/usr/bin/env bash
# Offline smoke of the Kalypso container on one GH200: a single engine, then a
# leader plus one worker (round_robin) sharing the GPU. Each runs a sem_filter
# and sem_map over six statements. It fails on a non-200 query, a served-model
# 404 in any log, or a server that does not start.
#   sbatch container_smoke.sbatch
#   sbatch -d afterok:<build job> container_smoke.sbatch
#SBATCH -J kalypso-ctr-smoke
#SBATCH -p arm-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:gh200:1
#SBATCH -c 8
#SBATCH --mem=96g
#SBATCH -t 01:30:00
#SBATCH -o /work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/kalypso_container/run-%j.out
set -uo pipefail

dir=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/kalypso_container
hf=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache
sif="${SIF:-$dir/kalypso_arm64.sif}"
model=Qwen/Qwen2.5-7B-Instruct
base=$(( 30000 + SLURM_JOB_ID % 10000 ))
home="$dir/cache-$SLURM_JOB_ID"
mkdir -p "$home"
[[ -f "$dir/rows.csv" ]] || cat > "$dir/rows.csv" <<'EOF'
data
The Eiffel Tower is in Paris.
Bananas are a type of fish.
Water boils at 100 degrees Celsius at sea level.
The Moon is made of cheese.
Mount Everest is the tallest mountain above sea level.
Cats are reptiles.
EOF
fail=0

# Apptainer resets HOME to the read-only /home and ignores --env HOME, so mount
# a per-job directory as home; flashinfer writes its JIT workspace under it.
# --cleanenv and PYTHONNOUSERSITE keep the host's ~/.local x86 packages out.
serve() {  # gpu port log util [extra vllm args]
    local gpu=$1 port=$2 log=$3 util=$4; shift 4
    CUDA_VISIBLE_DEVICES=$gpu apptainer run --nv --cleanenv --home "$home:/cache" \
        --bind "$hf:/hf,$dir:/data" \
        --env HF_HUB_CACHE=/hf,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,PYTHONNOUSERSITE=1,XDG_CACHE_HOME=/cache/.cache,FLASHINFER_WORKSPACE_BASE=/cache \
        "$sif" "$model" --port "$port" --enable-prefix-caching --no-async-scheduling \
        --max-model-len 8192 --gpu-memory-utilization "$util" --dtype float16 "$@" > "$log" 2>&1 &
    echo $!
}
wait_up() { for _ in $(seq 1 180); do curl -sf "localhost:$1/health" >/dev/null && return 0; kill -0 "$2" 2>/dev/null || return 1; sleep 5; done; return 1; }
query() {  # port label
    local resp="$dir/resp-$2-$SLURM_JOB_ID.json" out
    out=$(curl -s -o "$resp" -w '%{http_code}' -X POST "localhost:$1/v1/semantic/query" \
        -H 'Content-Type: application/json' \
        -d '{"data_path":"/data/rows.csv","ops":[{"op":"sem_filter","args":{"prompt":"Is this statement factually true? Answer True or False."}},{"op":"sem_map","args":{"prompt":"Explain in one short sentence why the statement is true."}}]}')
    echo "$2: HTTP $out $(python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print("rows kept",d.get("num_output_rows"))' "$resp" 2>/dev/null || head -c 300 "$resp")"
    [[ "$out" == 200 ]] || fail=1
}
check_logs() {
    for log in "$@"; do
        grep -q "does not exist" "$log" && { echo "FAIL: served-model 404 in $(basename "$log")"; fail=1; }
        echo "tracebacks in $(basename "$log"): $(grep -c Traceback "$log")"
    done
}

echo "== single engine, offline ($sif on $(hostname))"
L="$dir/single-$SLURM_JOB_ID.log"; pid=$(serve 0 $base "$L" 0.85)
if wait_up $base $pid; then
    # Offline this is the snapshot path; the API still answers to $model.
    grep -m1 -o "served_model_name=[^,]*" "$L"
    query $base single
else
    echo "single engine failed to start"; tail -40 "$L"; fail=1
fi
check_logs "$L"; kill $pid 2>/dev/null; wait $pid 2>/dev/null

echo "== leader + one worker (round_robin) on one GPU, offline"
WL="$dir/worker-$SLURM_JOB_ID.log"; LL="$dir/leader-$SLURM_JOB_ID.log"
# One GH200 per node: leader and worker share it at 0.4 each.
wpid=$(serve 0 $((base+1)) "$WL" 0.4)
wait_up $((base+1)) $wpid || { echo "worker failed"; tail -40 "$WL"; fail=1; }
lpid=$(serve 0 $((base+2)) "$LL" 0.4 --workers "127.0.0.1:$((base+1))" --kalypso-coordinator round_robin)
if wait_up $((base+2)) $lpid; then
    query $((base+2)) multi
    echo "worker chat calls: $(grep -c 'POST /v1/chat/completions' "$WL")"
else
    echo "leader failed"; tail -40 "$LL"; fail=1
fi
check_logs "$WL" "$LL"; kill $lpid $wpid 2>/dev/null; wait 2>/dev/null
[[ $fail == 0 ]] && echo "CONTAINER SMOKE PASS" || echo "CONTAINER SMOKE FAIL"
exit $fail
