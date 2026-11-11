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
set -euo pipefail

scenario="${1:?scenario name}"
repeats="${2:-3}"
root=/project/pi_dagarwal_umass_edu/project_4/kalypso
src="${SRC:-$root/src}"
venv="$root/venv"
smoke="${SMOKE:-0}"
hf=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache
model="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
job="${SLURM_JOB_ID:-manual}"

base_port=$(( 20000 + job % 10000 ))
icp_port=$(( base_port + 2 ))
leader_port=0
worker_port=0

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
    icp_gpu=1 leader_gpu=2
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
config="slurm_full_${scenario}_${gpu_class}"
[[ "$smoke" == 1 ]] && config="slurm_smoke_$scenario"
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
        sleep 5
    done
    echo "$name did not become healthy" >&2
    tail -60 "$log" >&2 || true
    return 1
}

start_engines() {
    local repeat="$1"
    if [[ "$scenario" != "baseline" ]]; then
        CUDA_VISIBLE_DEVICES=0 \
        MODEL="$model" \
        GPU_MEMORY_UTILIZATION=0.9 DTYPE=float16 MAX_MODEL_LEN=8192 \
        MAX_NUM_SEQS=8 MAX_NUM_BATCHED_TOKENS=1024 \
        PORT="$worker_port" SERVER_HOST=127.0.0.1 \
        bash "$src/tools/serve_gpu.sh" > "$engine_log-worker-r$repeat.log" 2>&1 &
        engine_pids+=("$!")
    fi
    local leader_args=()
    if [[ "$scenario" != "baseline" ]]; then
        leader_args=(--workers "127.0.0.1:$worker_port" --kalypso-coordinator "$scenario")
    fi
    CUDA_VISIBLE_DEVICES="$leader_gpu" \
    MODEL="$model" \
    GPU_MEMORY_UTILIZATION=0.9 DTYPE=float16 MAX_MODEL_LEN=8192 \
    MAX_NUM_SEQS=8 MAX_NUM_BATCHED_TOKENS=1024 \
    PORT="$leader_port" SERVER_HOST=127.0.0.1 \
    bash "$src/tools/serve_gpu.sh" "${leader_args[@]}" \
        > "$engine_log-leader-r$repeat.log" 2>&1 &
    engine_pids+=("$!")
}

wait_http "http://127.0.0.1:$icp_port/health" fever_icp "$icp_pid" "$engine_log-fever_icp.log" 720

urls=(--service-url "fever_icp=http://127.0.0.1:$icp_port")

for repeat in $(seq 1 "$repeats"); do
    echo "== $scenario repeat $repeat/$repeats"
    leader_port=$(( base_port + repeat * 10 ))
    worker_port=$(( leader_port + 1 ))
    repeat_urls=("${urls[@]}" "--service-url" "leader=http://127.0.0.1:$leader_port")
    if [[ "$scenario" != "baseline" ]]; then
        repeat_urls+=("--service-url" "worker=http://127.0.0.1:$worker_port")
    fi
    start_engines "$repeat"
    if [[ "$scenario" != "baseline" ]]; then
        wait_http "http://127.0.0.1:$worker_port/health" worker "${engine_pids[0]}" "$engine_log-worker-r$repeat.log"
    fi
    wait_http "http://127.0.0.1:$leader_port/health" leader "${engine_pids[-1]}" "$engine_log-leader-r$repeat.log"

    cd "$src"
    "$venv/bin/vllm_bench" run_only \
        --current-dir "$src" \
        --config "$config" \
        --benchmark fever_no_cascade_model \
        --scenario "$scenario" \
        "${repeat_urls[@]}" \
        --service-project-dir "$src"

    stop_engines
done

result_parent="$src/results/external-$config"
mapfile -t runs < <(ls -d "$result_parent"/run* 2>/dev/null | sort)
if [[ "${#runs[@]}" -lt "$repeats" ]]; then
    echo "expected $repeats result directories under $result_parent, found ${#runs[@]}" >&2
    exit 1
fi
this_job=("${runs[@]: -$repeats}")
for run in "${this_job[@]}"; do
    result="$run/data/fever_no_cascade_model/$scenario/run_1/result.json"
    if [[ ! -f "$result" ]]; then
        echo "missing result.json at $result" >&2
        exit 1
    fi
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
    for log in "$engine_log-leader-r1.log" "$engine_log-worker-r1.log"; do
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
combined="$src/results/unity_$gpu_class"
"$venv/bin/python" "$root/collect_results.py" "$src/results" "$gpu_class" \
    "$scenario" "${this_job[@]}"
echo "per-run results: $result_parent"
echo "combined results: $combined"
echo "report: vllm_bench report $combined"
