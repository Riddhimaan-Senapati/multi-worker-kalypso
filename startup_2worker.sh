source ./kalypso_env/bin/activate

trap 'kill $PID0 $PID1 2>/dev/null; exit' INT TERM
trap 'kill $PID0 $PID1 2>/dev/null' EXIT

hf download Qwen/Qwen2.5-0.5B-Instruct

vllm serve \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --gpu-memory-utilization 0.4 \
  --enable-prefix-caching \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --dtype half \
  --port 8003 & PID0=$!

until curl -sf localhost:8003/health >/dev/null; do sleep 2; done

echo "first worker loaded"

vllm serve \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --gpu-memory-utilization 0.4 \
  --enable-prefix-caching \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --dtype half \
  --port 8005 & PID1=$!

until curl -sf localhost:8005/health >/dev/null; do sleep 2; done
echo "second worker loaded"

wait
echo "exit message"
 