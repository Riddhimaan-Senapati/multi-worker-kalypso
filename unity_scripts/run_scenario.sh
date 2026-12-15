#!/usr/bin/env bash
# Run one FEVER scenario three times against engines on the allocated node.
# Layout matches the paper's 3-GPU cell: worker 0, ColBERT 1, leader 2.
# The baseline starts no worker, so GPU 0 stays idle as in the paper sandbox.
# SMOKE=1 is the smoke gate instead: one repeat on the bundled minimal index with
# ColBERT on the CPU. The baseline runs the leader on GPU 0; a coordinator runs
# the worker on GPU 0 and the leader on GPU 1. It fails on a failed run, no
# completed LLM request, a served-model 404, or a 500.
# SRC selects the source tree (default src/), so a branch can be smoke-tested in
# its own directory without touching src/ or its results.
# WORKERS sets the worker engines, one GPUS:MEMORY entry each: a comma list of
# GPUs (two or more run the engine tensor-parallel) and the engine's
# --gpu-memory-utilization on each of them. LEADER sets the leader the same
# way. The defaults, WORKERS="0:0.9" and LEADER="2:0.9", are the paper layout.
# LAYOUT=4w changes those defaults to three workers on GPUs 0-2 and the
# leader on GPU 3, with ColBERT on the CPU.
# Engines may share a GPU if their shares sum to at most 1, e.g.
# WORKERS="0:0.45 0:0.45 3:0.9", or span GPUs, e.g. WORKERS="0,1:0.9"
# LEADER="3,4:0.9". Engines that share a GPU start one after another so vLLM's
# memory profiling does not see a neighbour that is still loading. MODEL picks
# the model; prep_configs.sh must have written its configs. ICP_GPU moves
# ColBERT off GPU 1 in full runs; its memory is not in the share check. A non-default
# model or layout files results under unity_<class>[_<model>][_<layout>],
# baseline included, so each such directory holds a whole matrix.
set -euo pipefail

scenario="${1:?scenario name}"
repeats="${2:-3}"
root=/project/pi_dagarwal_umass_edu/project_4/kalypso
src="${SRC:-$root/src}"
venv="$root/venv"
smoke="${SMOKE:-0}"
layout="${LAYOUT:-3gpu}"
hf=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache
model="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
job="${SLURM_JOB_ID:-manual}"

base_port=$(( 20000 + job % 10000 ))
icp_port=$(( base_port + 2 ))
leader_port=0

if [[ "$smoke" == 1 ]]; then
    assets="$root/fever_assets/fever"
    index=fever_claims_1000_minimal
    index_dir="$assets/indexes/$index"
    icp_gpu="" leader_gpu=0
    [[ "$scenario" == baseline ]] || leader_gpu=1
else
    assets="$root/fever_assets/full"
    index=fever_factool_wikipedia_colbert
    index_dir="$assets/indexes/wikipedia/indexes/$index"
    icp_gpu="${ICP_GPU:-1}" leader_gpu=2
fi

# Engine specs are GPUS:MEMORY: a comma list of GPU indices (more than one
# runs the engine tensor-parallel across them) and the engine's
# --gpu-memory-utilization, which applies on each of its GPUs.
parse_engine() {
    local spec="$1" what="$2" gpu
    if [[ ! "$spec" =~ ^([0-9]+(,[0-9]+)*):(0?\.[0-9]+|1(\.0+)?)$ ]]; then
        echo "invalid $what entry '$spec': expected GPUS:MEMORY, e.g. 0:0.45 or 0,1:0.9" >&2
        exit 1
    fi
    parsed_gpus="${BASH_REMATCH[1]}" parsed_mem="${BASH_REMATCH[3]}"
    local -A seen=()
    for gpu in ${parsed_gpus//,/ }; do
        if [[ -n "${seen[$gpu]:-}" ]]; then
            echo "invalid $what entry '$spec': GPU $gpu listed twice" >&2
            exit 1
        fi
        seen[$gpu]=1
    done
}

# LAYOUT=4w is a preset: three workers on GPUs 0-2, the leader on GPU 3 and
# ColBERT on the CPU. Its configs and results carry a _4w class suffix.
default_workers="0:0.9"
class_suffix=""
case "$layout" in
    3gpu) ;;
    4w)
        icp_gpu="" leader_gpu=3
        default_workers="0:0.9 1:0.9 2:0.9"
        class_suffix="_4w"
        ;;
    *)
        echo "unknown LAYOUT: $layout (use 3gpu or 4w)" >&2
        exit 2
        ;;
esac

default_leader="$leader_gpu:0.9"
leader_spec="${LEADER:-$default_leader}"
parse_engine "$leader_spec" LEADER
leader_gpus="$parsed_gpus" leader_mem="$parsed_mem"

read -ra worker_specs <<<"${WORKERS:-$default_workers}"
worker_gpus=() worker_mems=()
for spec in "${worker_specs[@]}"; do
    parse_engine "$spec" WORKERS
    worker_gpus+=("$parsed_gpus")
    worker_mems+=("$parsed_mem")
done
# Worker ports follow the leader's within a repeat's block of ten.
if (( ${#worker_specs[@]} < 1 || ${#worker_specs[@]} > 8 )); then
    echo "WORKERS needs 1 to 8 entries, got ${#worker_specs[@]}" >&2
    exit 1
fi

# Configs and combined results are named for the model and the layout, so a
# run never files next to one served differently. The defaults add nothing.
model_tag=""
if [[ "$model" != "Qwen/Qwen2.5-7B-Instruct" ]]; then
    model_tag="$(basename "$model" | tr 'A-Z.' 'a-z_')"
fi
layout_parts=()
if [[ "${worker_specs[*]}" != "$default_workers" ]]; then
    layout_parts+=("w$(IFS=_; echo "${worker_specs[*]}")")
fi
if [[ "$leader_spec" != "$default_leader" ]]; then
    layout_parts+=("l$leader_spec")
fi
layout_tag="$(IFS=_; echo "${layout_parts[*]:-}" | tr ':,' '-+')"
# A baseline on fewer GPUs has another LEADER; LAYOUT_TAG files it with the
# coordinators it belongs to.
layout_tag="${LAYOUT_TAG:-$layout_tag}"

[[ "$scenario" == baseline ]] && worker_specs=() worker_gpus=() worker_mems=()
engine_shares() {
    local gpu
    for gpu in ${1//,/ }; do
        echo "$gpu:$2"
    done
}
if ! {
    engine_shares "$leader_gpus" "$leader_mem"
    for i in "${!worker_gpus[@]}"; do
        engine_shares "${worker_gpus[i]}" "${worker_mems[i]}"
    done
} | awk -F: -v icp="$icp_gpu" '
        { share[$1] += $2 }
        END {
            if (icp != "" && (icp in share))
                printf "warning: an engine shares the ColBERT GPU %s\n", icp
            for (gpu in share) if (share[gpu] > 1.0001) {
                printf "GPU %s: memory shares sum to %.2f\n", gpu, share[gpu]
                bad = 1
            }
            exit bad
        }' >&2; then
    exit 1
fi

mkdir -p "$root/logs" "$root/colbert_extensions" "$src/results"

for path in "$assets/collections/wikipedia.tsv" "$index_dir"; do
    if [[ ! -e "$path" ]]; then
        echo "missing FEVER asset: $path" >&2
        exit 1
    fi
done

export HF_HOME="$hf"
export HF_HUB_CACHE="$hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PATH="$venv/bin:$PATH"
# The venv's editable install points at src/; put the selected tree first.
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_PYTHON="$venv/bin/python"
export VLLM_LOGGING_LEVEL=WARNING

engine_log="$root/logs/$scenario-$job"

# ColBERT builds decompress_residuals on first load and needs nvcc. Unity's
# toolkit lives under /modules, and no module system is initialized in batch
# jobs, so point torch at it directly. Torch built against 12.9 accepts 12.8
# with a warning because only the major version is enforced.
cuda_home=/modules/uri_apps/software/CUDA/12.8.0
export CUDA_HOME="$cuda_home"
export PATH="$cuda_home/bin:$PATH"
arch=$("$venv/bin/python" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')
case "$arch" in
    8.9) gpu_class=l40s ;;
    8.0) gpu_class=a100-40g ;;
    *)   gpu_class="sm_${arch//./_}" ;;
esac
gpu_class="${gpu_class}${class_suffix}"
config="slurm_full_${scenario}_${gpu_class}${model_tag:+_$model_tag}"
[[ "$smoke" == 1 ]] && config="slurm_smoke_$scenario$class_suffix${model_tag:+_$model_tag}"
if [[ ! -f "$src/.vllm_bench/configs/$config.yaml" ]]; then
    echo "missing config $config.yaml for detected sm_$arch" >&2
    exit 1
fi
export TORCH_CUDA_ARCH_LIST="$arch"
export TORCH_EXTENSIONS_DIR="$root/colbert_extensions/cuda-$arch"
[[ "$smoke" == 1 ]] && TORCH_EXTENSIONS_DIR="$root/colbert_extensions/cpu"
mkdir -p "$TORCH_EXTENSIONS_DIR"

# Build the ColBERT residual extensions once per arch. Four co-scheduled jobs
# would otherwise compile the same kernels at the same moment.
(
    flock 9
    if [[ "$smoke" != 1 && ! -f "$TORCH_EXTENSIONS_DIR/.ready" ]]; then
        echo "== compiling ColBERT extensions for sm_$arch"
        "$venv/bin/python" - <<'PY'
from colbert.indexing.codecs.residual import ResidualCodec
ResidualCodec.try_load_torch_extensions(True)
print("ColBERT extensions ready")
PY
        touch "$TORCH_EXTENSIONS_DIR/.ready"
    fi
) 9>"$root/colbert_extensions/.lock"

CUDA_VISIBLE_DEVICES="$icp_gpu" \
TORCH_EXTENSIONS_DIR="$TORCH_EXTENSIONS_DIR" \
"$venv/bin/python" "$src/vllm/kalypso/icp/vector_service.py" \
    --host 127.0.0.1 --port "$icp_port" --backend colbert \
    --colbert-wiki-path "$src/vllm/kalypso/icp/colbert_wiki" \
    --colbert-index-name "$index" \
    --colbert-experiment-root "$assets/indexes" \
    --colbert-experiment wikipedia \
    --colbert-collection "$assets/collections/wikipedia.tsv" \
    --colbert-root "$assets" \
    > "$engine_log-fever_icp.log" 2>&1 &
icp_pid=$!

engine_pids=()
stop_engines() {
    for pid in "${engine_pids[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${engine_pids[@]:-}"; do
        wait "$pid" 2>/dev/null || true
    done
    engine_pids=()
}
cleanup() {
    stop_engines
    kill "$icp_pid" 2>/dev/null || true
    wait "$icp_pid" 2>/dev/null || true
}
trap cleanup EXIT

wait_http() {
    local url="$1" name="$2" pid="$3" log="$4" attempts="${5:-360}"
    for _ in $(seq 1 "$attempts"); do
        if curl -sf --max-time 2 "$url" >/dev/null; then
            echo "$name healthy on $url"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "$name exited before becoming healthy" >&2
            tail -60 "$log" >&2 || true
            return 1
        fi
        if [[ -f "$log" ]] && grep -qE "EngineCore failed to start|Engine core initialization failed" "$log"; then
            echo "$name engine core failed" >&2
            tail -60 "$log" >&2 || true
            return 1
        fi
        sleep 5
    done
    echo "$name did not become healthy" >&2
    tail -60 "$log" >&2 || true
    return 1
}

# Engines of the current repeat, in start order; the leader is last.
engine_names=() engine_gpus=() engine_mems=() engine_ports=() engine_logs=()

shares_gpu() {
    local a b
    for a in ${1//,/ }; do
        for b in ${2//,/ }; do
            [[ "$a" == "$b" ]] && return 0
        done
    done
    return 1
}

# Start one engine on GPUS, a comma list; more than one runs it
# tensor-parallel. Every earlier engine of this repeat that shares one of its
# GPUs must be healthy first, so no two engines profile memory at once.
start_engine() {
    local name="$1" gpus="$2" mem="$3" port="$4" log="$5" i tp
    shift 5
    for i in "${!engine_names[@]}"; do
        if shares_gpu "${engine_gpus[i]}" "$gpus"; then
            wait_http "http://127.0.0.1:${engine_ports[i]}/health" \
                "${engine_names[i]}" "${engine_pids[i]}" "${engine_logs[i]}"
        fi
    done
    tp=$(( $(tr -cd , <<<"$gpus" | wc -c) + 1 ))
    if (( tp > 1 )); then
        set -- --tensor-parallel-size "$tp" "$@"
    fi
    CUDA_VISIBLE_DEVICES="$gpus" \
    MODEL="$model" \
    GPU_MEMORY_UTILIZATION="$mem" DTYPE=float16 MAX_MODEL_LEN=8192 \
    MAX_NUM_SEQS=8 MAX_NUM_BATCHED_TOKENS=1024 \
    PORT="$port" SERVER_HOST=127.0.0.1 \
    bash "$src/tools/serve_gpu.sh" "$@" > "$log" 2>&1 &
    engine_pids+=("$!")
    engine_names+=("$name") engine_gpus+=("$gpus") engine_mems+=("$mem")
    engine_ports+=("$port") engine_logs+=("$log")
}

start_engines() {
    local repeat="$1" i worker_urls=() leader_args=()
    engine_names=() engine_gpus=() engine_mems=() engine_ports=() engine_logs=()
    for i in "${!worker_gpus[@]}"; do
        local port=$(( leader_port + 1 + i ))
        start_engine "worker$(( i + 1 ))" "${worker_gpus[i]}" "${worker_mems[i]}" \
            "$port" "$engine_log-worker$(( i + 1 ))-r$repeat.log"
        worker_urls+=("127.0.0.1:$port")
    done
    if [[ "$scenario" != "baseline" ]]; then
        leader_args=(--workers "${worker_urls[@]}" --kalypso-coordinator "$scenario")
    fi
    start_engine leader "$leader_gpus" "$leader_mem" "$leader_port" \
        "$engine_log-leader-r$repeat.log" "${leader_args[@]}"
}

# Save every engine's /metrics. vllm_bench takes one URL per service, so it
# scrapes the leader and the first worker only; these snapshots cover all.
snapshot_metrics() {
    local phase="$1" dir="$2" i
    mkdir -p "$dir"
    for i in "${!engine_names[@]}"; do
        curl -sf --max-time 10 "http://127.0.0.1:${engine_ports[i]}/metrics" \
            > "$dir/${engine_names[i]}-$phase.prom" \
            || echo "warning: no /metrics from ${engine_names[i]}" >&2
    done
}

write_layout() {
    local dir="$1" i
    mkdir -p "$dir"
    {
        echo "engine gpus gpu_memory_utilization port"
        for i in "${!engine_names[@]}"; do
            echo "${engine_names[i]} ${engine_gpus[i]} ${engine_mems[i]} ${engine_ports[i]}"
        done
        echo "fever_icp ${icp_gpu:-cpu} - $icp_port"
        echo
        nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null || true
    } > "$dir/layout.txt"
}

wait_http "http://127.0.0.1:$icp_port/health" fever_icp "$icp_pid" "$engine_log-fever_icp.log" 720

urls=(--service-url "fever_icp=http://127.0.0.1:$icp_port")

for repeat in $(seq 1 "$repeats"); do
    echo "== $scenario repeat $repeat/$repeats"
    leader_port=$(( base_port + repeat * 10 ))
    repeat_urls=("${urls[@]}" "--service-url" "leader=http://127.0.0.1:$leader_port")
    if [[ "$scenario" != "baseline" ]]; then
        # The 4w configs declare three worker replicas, one URL each; other
        # layouts declare one worker service and name the first worker.
        url_count=1
        [[ -n "$class_suffix" ]] && url_count="${#worker_gpus[@]}"
        for (( i = 0; i < url_count; i++ )); do
            repeat_urls+=("--service-url" "worker=http://127.0.0.1:$(( leader_port + 1 + i ))")
        done
    fi
    start_engines "$repeat"
    for i in "${!engine_names[@]}"; do
        wait_http "http://127.0.0.1:${engine_ports[i]}/health" "${engine_names[i]}" \
            "${engine_pids[i]}" "${engine_logs[i]}"
    done
    metrics_dir="$engine_log-r$repeat-engine_metrics"
    write_layout "$metrics_dir"
    snapshot_metrics before "$metrics_dir"

    cd "$src"
    "$venv/bin/vllm_bench" run_only \
        --current-dir "$src" \
        --config "$config" \
        --benchmark fever_no_cascade_model \
        --scenario "$scenario" \
        "${repeat_urls[@]}" \
        --service-project-dir "$src"

    snapshot_metrics after "$metrics_dir"
    stop_engines
done

result_parent="$src/results/external-$config"
mapfile -t runs < <(ls -d "$result_parent"/run* 2>/dev/null | sort)
if [[ "${#runs[@]}" -lt "$repeats" ]]; then
    echo "expected $repeats result directories under $result_parent, found ${#runs[@]}" >&2
    exit 1
fi
this_job=("${runs[@]: -$repeats}")
for i in "${!this_job[@]}"; do
    run="${this_job[i]}"
    result="$run/data/fever_no_cascade_model/$scenario/run_1/result.json"
    if [[ ! -f "$result" ]]; then
        echo "missing result.json at $result" >&2
        exit 1
    fi
    # Keep the engine snapshots with the trial, so collect_results.py files them.
    cp -r "$engine_log-r$(( i + 1 ))-engine_metrics" "$(dirname "$result")/engine_metrics"
    "$venv/bin/python" - "$result" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
print(sys.argv[1])
print("  status:", result.get("status"), "latency_s:", result.get("latency_sec"), "rows:", result.get("output_rows"))
PY
done

if [[ "$smoke" == 1 ]]; then
    run="${this_job[-1]}/data/fever_no_cascade_model/$scenario/run_1"
    "$venv/bin/python" - "$run/result.json" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
requests = (result.get("engines") or [{}])[0].get("requests")
if result.get("status") != "ok":
    raise SystemExit("SMOKE FAIL: status is not ok")
if not isinstance(requests, (int, float)) or requests < 1:
    raise SystemExit("SMOKE FAIL: the leader completed no LLM request")
PY
    for log in "$engine_log-leader-r1.log" "$engine_log"-worker*-r1.log; do
        if [[ -f "$log" ]] && grep -q "does not exist" "$log"; then
            echo "SMOKE FAIL: $(basename "$log") rejected the served model" >&2
            exit 1
        fi
    done
    if grep -q "500 Internal Server Error" "$run/benchmark.log"; then
        echo "SMOKE FAIL: client saw a 500" >&2
        exit 1
    fi
    echo "SMOKE PASS: ${this_job[-1]} (0 rows kept is normal at 20 claims)"
    exit 0
fi

# File this job's repeats next to the other scenarios of the same GPU class,
# so one directory holds the whole matrix and one report compares it.
label="$gpu_class${model_tag:+_$model_tag}${layout_tag:+_$layout_tag}"
combined="$src/results/unity_$label"
"$venv/bin/python" "$root/collect_results.py" "$src/results" "$label" \
    "$scenario" "${this_job[@]}"
echo "per-run results: $result_parent"
echo "combined results: $combined"
echo "report: vllm_bench report $combined"
