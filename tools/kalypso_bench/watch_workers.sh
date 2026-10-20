#!/usr/bin/env bash
# Live per-engine table of vLLM metrics for a local Kalypso cluster.
# Usage: bash tools/kalypso_bench/watch_workers.sh [port ...]   (default: 8000 8001)
# The first port is labelled leader. Counters are totals since engine start.
# Env:   INTERVAL seconds between refreshes (default 1)
#        ONCE=1 prints one snapshot and exits
ports=("$@")
[ "${#ports[@]}" -eq 0 ] && ports=(8000 8001)
interval="${INTERVAL:-1}"

metric() {  # sum every sample of one metric name in a /metrics dump
    awk -v m="$2" '$1 ~ "^"m"({|$)" { s += $NF } END { printf "%d", s }' <<<"$1"
}

while true; do
    out=$(printf '%-6s %-7s %7s %7s %8s %10s %9s %9s %8s %8s %8s %8s %8s %8s' \
        PORT ROLE RUNNING WAITING DONE PROMPT_TOK GEN_TOK CACHE_HIT PREEMPT \
        K_QUEUE K_RUN K_DONE K_RETRY K_FAIL)
    for p in "${ports[@]}"; do
        role=worker; [ "$p" = "${ports[0]}" ] && role=leader
        m=$(curl -s --noproxy '*' --max-time 1 "http://127.0.0.1:$p/metrics")
        if [ -z "$m" ]; then
            out+=$'\n'$(printf '%-6s %-7s %s' "$p" "$role" "DOWN")
            continue
        fi
        q=$(metric "$m" vllm:prefix_cache_queries_total)
        h=$(metric "$m" vllm:prefix_cache_hits_total)
        rate="-"; [ "$q" -gt 0 ] && rate="$(( 100 * h / q ))%"
        kq=-; kr=-; kd=-; kt=-; kf=-
        if [ "$(metric "$m" kalypso:scheduler_info)" -gt 0 ]; then
            kq=$(metric "$m" kalypso:tasks_queued)
            kr=$(metric "$m" kalypso:tasks_running)
            kd=$(metric "$m" kalypso:tasks_completed_total)
            kt=$(metric "$m" kalypso:task_retries_total)
            kf=$(metric "$m" kalypso:tasks_failed_total)
        fi
        out+=$'\n'$(printf '%-6s %-7s %7s %7s %8s %10s %9s %9s %8s %8s %8s %8s %8s %8s' "$p" "$role" \
            "$(metric "$m" vllm:num_requests_running)" \
            "$(metric "$m" vllm:num_requests_waiting)" \
            "$(metric "$m" vllm:request_success_total)" \
            "$(metric "$m" vllm:prompt_tokens_total)" \
            "$(metric "$m" vllm:generation_tokens_total)" \
            "$rate" \
            "$(metric "$m" vllm:num_preemptions_total)" \
            "$kq" "$kr" "$kd" "$kt" "$kf")
    done
    [ -n "${ONCE:-}" ] && { echo "$out"; exit 0; }
    clear
    date '+%H:%M:%S  (Ctrl+C to quit)'
    echo "$out"
    sleep "$interval"
done
