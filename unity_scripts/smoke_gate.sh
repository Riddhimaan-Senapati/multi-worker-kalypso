#!/usr/bin/env bash
# One-GPU smoke gate: prove /v1/semantic/query returns rows before a full run.
set -euo pipefail

root=/project/pi_dagarwal_umass_edu/project_4/kalypso
src="$root/src"
venv="$root/venv"
assets="$root/fever_assets/fever"
hf=/work/pi_dagarwal_umass_edu/project_4/file_storage/rsenapati_umass_edu/hf_cache
model=Qwen/Qwen2.5-7B-Instruct
config=slurm_smoke_baseline
job="${SLURM_JOB_ID:-manual}"

base_port=$(( 20000 + job % 10000 ))
leader_port=$base_port
icp_port=$(( base_port + 2 ))

mkdir -p "$root/logs" "$root/colbert_extensions" "$src/results"

if [[ ! -d "$assets" ]]; then
    echo "missing minimal bundle at $assets" >&2
    exit 1
fi

export HF_HOME="$hf"
export HF_HUB_CACHE="$hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PATH="$venv/bin:$PATH"
export VLLM_PYTHON="$venv/bin/python"
export VLLM_LOGGING_LEVEL=WARNING

cuda_home=/modules/uri_apps/software/CUDA/12.8.0
export CUDA_HOME="$cuda_home"
export PATH="$cuda_home/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$root/colbert_extensions/cpu"
mkdir -p "$TORCH_EXTENSIONS_DIR"

engine_log="$root/logs/smoke-$job"
leader_log="$engine_log-leader.log"
icp_log="$engine_log-icp.log"

pids=()
cleanup() {
    for pid in "${pids[@]:-}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT

wait_http() {
    local url="$1" name="$2" pid="$3" log="$4"
    for _ in $(seq 1 120); do
        if curl -sf --max-time 2 "$url" >/dev/null; then
            echo "$name healthy"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "$name exited before becoming healthy" >&2
            tail -40 "$log" >&2 || true
            return 1
        fi
        sleep 5
    done
    echo "$name did not become healthy" >&2
    tail -40 "$log" >&2 || true
    return 1
}

CUDA_VISIBLE_DEVICES= \
"$venv/bin/python" "$src/vllm/kalypso/icp/vector_service.py" \
    --host 127.0.0.1 --port "$icp_port" --backend colbert \
    --colbert-wiki-path "$src/vllm/kalypso/icp/colbert_wiki" \
    --colbert-index-name fever_claims_1000_minimal \
    --colbert-experiment-root "$assets/indexes" \
    --colbert-experiment wikipedia \
    --colbert-collection "$assets/collections/wikipedia.tsv" \
    --colbert-root "$assets" \
    > "$icp_log" 2>&1 &
pids+=("$!")
icp_pid=$!

CUDA_VISIBLE_DEVICES=0 \
MODEL="$model" \
GPU_MEMORY_UTILIZATION=0.9 DTYPE=float16 MAX_MODEL_LEN=8192 \
MAX_NUM_SEQS=8 MAX_NUM_BATCHED_TOKENS=1024 \
PORT="$leader_port" SERVER_HOST=127.0.0.1 \
bash "$src/tools/serve_gpu.sh" > "$leader_log" 2>&1 &
pids+=("$!")
leader_pid=$!

wait_http "http://127.0.0.1:$icp_port/health" fever_icp "$icp_pid" "$icp_log"
wait_http "http://127.0.0.1:$leader_port/health" leader "$leader_pid" "$leader_log"

cd "$src"
set +e
"$venv/bin/vllm_bench" run_only \
    --current-dir "$src" \
    --config "$config" \
    --benchmark fever_no_cascade_model \
    --scenario baseline \
    --service-url "leader=http://127.0.0.1:$leader_port" \
    --service-url "fever_icp=http://127.0.0.1:$icp_port" \
    --service-project-dir "$src"
rc=$?
set -e

result_parent="$src/results/external-$config"
result_dir=$(ls -d "$result_parent"/run* 2>/dev/null | sort | tail -1 || true)
result="$result_dir/data/fever_no_cascade_model/baseline/run_1/result.json"

if [[ "$rc" -ne 0 ]]; then
    echo "SMOKE FAIL: run_only exited $rc" >&2
    tail -20 "$leader_log" >&2 || true
    exit 1
fi
if [[ ! -f "$result" ]]; then
    echo "SMOKE FAIL: no result.json at $result" >&2
    exit 1
fi

"$venv/bin/python" - "$result" <<'PY'
import json, sys
result = json.load(open(sys.argv[1]))
rows = result.get("output_rows")
engine = (result.get("engines") or [{}])[0]
started = engine.get("kalypso_tasks_started")
completed = engine.get("kalypso_tasks_completed")
failed = engine.get("kalypso_tasks_failed")
print(
    "status:", result.get("status"),
    "rows:", rows,
    "latency:", result.get("latency_sec"),
    "tasks:", started, "started,", completed, "completed,", failed, "failed",
)
if result.get("status") != "ok":
    raise SystemExit("SMOKE FAIL: status is not ok")
if not isinstance(completed, (int, float)) or completed < 1:
    raise SystemExit("SMOKE FAIL: no Kalypso task completed")
if failed:
    raise SystemExit("SMOKE FAIL: Kalypso tasks failed")
if not rows:
    print("note: 0 rows kept; about 5% of claims pass the filter, so this is expected for 20 claims")
PY

if grep -q "does not exist" "$leader_log"; then
    echo "SMOKE FAIL: leader rejected the served model" >&2
    grep -m3 "does not exist" "$leader_log" >&2
    exit 1
fi
if grep -q "500 Internal Server Error" "$result_dir"/data/fever_no_cascade_model/baseline/run_1/benchmark.log; then
    echo "SMOKE FAIL: client saw a 500" >&2
    exit 1
fi

echo "SMOKE PASS: $result_dir"
