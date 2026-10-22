"""Prometheus snapshots, counter deltas, and scheduler/engine sampling."""

import json
import time
from contextlib import contextmanager
from threading import Event, Thread

import requests

from ..settings import HOST, LEADER_PORT

COUNTERS = {
    "requests": "vllm:request_success_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "cache_queries": "vllm:prefix_cache_queries_total",
    "cache_hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
}


SCHEDULER_COUNTERS = {
    "transport_retries": "kalypso:remote_transport_retries_total",
    "transport_failures": "kalypso:remote_transport_failures_total",
    "started": "kalypso:tasks_started_total",
    "completed": "kalypso:tasks_completed_total",
    "retries": "kalypso:task_retries_total",
    "failed": "kalypso:tasks_failed_total",
    "cancelled": "kalypso:tasks_cancelled_total",
    "forced_admissions": "kalypso:forced_admissions_total",
    "queue_wait_sum": "kalypso:task_queue_wait_seconds_sum",
    "queue_wait_count": "kalypso:task_queue_wait_seconds_count",
    "execution_sum": "kalypso:task_execution_seconds_sum",
    "execution_count": "kalypso:task_execution_seconds_count",
}


SCHEDULER_GAUGES = {
    "queued": "kalypso:tasks_queued",
    "running": "kalypso:tasks_running",
    "deferred_parents": "kalypso:deferred_parents",
    "deferred_budget_bytes": "kalypso:deferred_budget_bytes",
}


def metrics_snapshot(ports):
    snapshot = {}
    for port in ports:
        values = {}
        try:
            response = requests.get(f"http://{HOST}:{port}/metrics", timeout=5)
            response.raise_for_status()
            for line in response.text.splitlines():
                if not line.startswith(("vllm:", "kalypso:")):
                    continue
                sample, value, *_ = line.split()
                name = sample.split("{", 1)[0]
                values[name] = values.get(name, 0.0) + float(value)
            snapshot[str(port)] = {"values": values}
        except (requests.RequestException, ValueError) as exc:
            snapshot[str(port)] = {"values": {}, "error": str(exc)}
    return snapshot


def metric_deltas(before, after):
    engines = []
    for port, end in after.items():
        start = before[port]
        row = {
            "engine": "leader" if int(port) == LEADER_PORT else "worker",
            "port": port,
        }
        for key, metric in COUNTERS.items():
            first, last = start["values"].get(metric), end["values"].get(metric)
            # Unavailable metrics and counter resets are missing, not zero work.
            row[key] = (
                last - first
                if first is not None and last is not None and last >= first
                else None
            )
        row["error"] = end.get("error") or start.get("error", "")
        engines.append(row)
    return engines


def scheduler_deltas(before, after):
    if any(
        s.get("error") or not s["values"].get("kalypso:scheduler_info")
        for s in (before, after)
    ):
        return {}
    result = {}
    for key, metric in SCHEDULER_COUNTERS.items():
        # Stage labels are created on first use. With instrumentation enabled,
        # an absent stage counter is zero, rather than unavailable telemetry.
        delta = after["values"].get(metric, 0) - before["values"].get(metric, 0)
        result[key] = delta if delta >= 0 else None
    return result


@contextmanager
def scheduler_monitor(folder, run_id, interval=0.25, ports=None):
    """Save per-query leader telemetry, including initial and final samples."""
    stop = Event()
    samples = []
    started = time.monotonic()

    def capture(log):
        snapshots = metrics_snapshot(ports or [LEADER_PORT])
        snapshot = snapshots[str(LEADER_PORT)]
        available = bool(snapshot["values"].get("kalypso:scheduler_info"))
        sample = {
            "elapsed_sec": time.monotonic() - started,
            "available": available,
            "error": snapshot.get("error", ""),
        }
        for key, metric in {**SCHEDULER_GAUGES, **SCHEDULER_COUNTERS}.items():
            sample[key] = snapshot["values"].get(metric, 0) if available else None
        # Reuse the scheduler scrape and collect the worker in the same poll.
        # These counters remain available even without scheduler instrumentation.
        sample["engines"] = [
            {
                "engine": "leader" if int(port) == LEADER_PORT else "worker",
                "port": port,
                "error": data.get("error", ""),
                **{key: data["values"].get(metric) for key, metric in COUNTERS.items()},
            }
            for port, data in snapshots.items()
        ]
        samples.append(sample)
        log.write(json.dumps(sample) + "\n")
        log.flush()

    with (folder / f"run_{run_id}_scheduler.jsonl").open("w") as log:
        capture(log)

        def monitor():
            while not stop.wait(interval):
                capture(log)

        thread = Thread(target=monitor)
        thread.start()
        try:
            yield samples
        finally:
            stop.set()
            thread.join()
            capture(log)
