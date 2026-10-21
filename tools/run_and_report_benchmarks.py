#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run BioDEX or MedEC benchmarks, collect worker metrics, and generate reports.

Quick check: python tools/run_and_report_benchmarks.py --sample --model-fast --runs 1
Use --coordinators single_worker to check one configuration.

Automatically use up to two visible CUDA GPUs, sharing one if necessary,
or use the CPU when no CUDA GPUs are available.
"""

import argparse
import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext, suppress
from datetime import datetime
from pathlib import Path
from threading import Event, Lock, Thread

import requests
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

# Edit these constants to configure the experiment.
COORDINATORS = [
    "round_robin",
    "affinity_hash",
    "anti_affinity",
    "cost_aware",
    "single_worker",
]
RUNS = 5
BENCHMARKS = {
    "biodex": {"label": "BioDEX", "client": "client_biodex_map_icp.py", "icp": True},
    "medec": {
        "label": "MedEC",
        "client": "client_medec_filter_map_map.py",
        "icp": False,
    },
}
FULL_DATASET = True  # False uses the selected benchmark's bundled sample.
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("KALYPSO_RESULTS_DIR", REPO_ROOT / "results"))
PYTHON = sys.executable
HOST = "127.0.0.1"
ICP_PORT = 8000
WORKER_PORT = 8001
LEADER_PORT = 8002

DEFAULT_MODEL = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "max_num_seqs": 128,
    "max_num_batched_tokens": 16384,
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.95,
}
FAST_MODEL = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "max_num_seqs": 128,
    "max_num_batched_tokens": 8192,
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.9,
}
CPU_MODEL = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "max_num_seqs": 2,
    "max_num_batched_tokens": 512,
    "max_model_len": 8192,
}
LOG_COLORS = {
    "icp": "\033[36m",  # Cyan.
    "worker": "\033[33m",  # Yellow.
    "leader": "\033[35m",  # Magenta.
    "benchmark": "\033[32m",  # Green.
}
RESET_COLOR = "\033[0m"
LOG_LOCK = Lock()


def environment(**values):
    return {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "NO_COLOR": "1",  # Apply our own colors in the terminal, not in log files.
        "VLLM_LOGGING_COLOR": "0",
        "NO_PROXY": f"localhost,{HOST}",
        "no_proxy": f"localhost,{HOST}",
        **values,
    }


def stream_logs(stream, log_path):
    label = log_path.stem
    color = LOG_COLORS.get(label, LOG_COLORS["benchmark"])
    if label != "icp":
        label = f"{log_path.parent.name}/{label}"
    with stream, log_path.open("w", encoding="utf-8") as log:
        for line in stream:
            log.write(line)
            log.flush()
            with LOG_LOCK:
                print(f"{color}[{label}] {line.rstrip()}{RESET_COLOR}", flush=True)


@contextmanager
def logged_process(command, log_path, **env):
    """Stream stdout and stderr to both the terminal and a file."""
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=environment(**env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    log_thread = Thread(target=stream_logs, args=(process.stdout, log_path))
    log_thread.start()
    try:
        yield process
    finally:
        # Stop the entire group, including vLLM's engine subprocesses.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        log_thread.join()


@contextmanager
def server(command, port, log_path, **env):
    """Wait for model loading before starting the next server or benchmark."""
    with logged_process(command, log_path, **env) as process:
        while process.poll() is None:
            try:
                response = requests.get(f"http://{HOST}:{port}/health", timeout=1)
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"Server exited; see {log_path}")
        yield


def run_benchmark(folder, run_id, model, full_dataset=FULL_DATASET, benchmark="biodex"):
    response_path = folder / f"run_{run_id}.json"
    started = time.perf_counter()
    with logged_process(
        [
            str(PYTHON),
            f"vllm/kalypso/benchmark/{BENCHMARKS[benchmark]['client']}",
            "--model-name",
            model["model"],
            "--endpoint",
            f"http://{HOST}:{LEADER_PORT}/v1/semantic/query",
        ],
        folder / f"run_{run_id}.log",
        CUDA_VISIBLE_DEVICES="",
        FINAL_BENCHMARK=str(int(full_dataset)),
        BIODEX_ICP_ADDRESS=HOST,
        BIODEX_ICP_PORT=str(ICP_PORT),
        KALYPSO_RESULT_PATH=str(response_path),
    ) as process:
        returncode = process.wait()
        runtime = time.perf_counter() - started
        if returncode:
            raise subprocess.CalledProcessError(returncode, process.args)
    response = json.loads(response_path.read_text())
    # Compare row contents, ignoring row order and response IDs/timing.
    rows = sorted(json.dumps(row, sort_keys=True) for row in response["results"])
    return runtime, rows, response.get("latency_sec")


def save_results(folder, runtimes, outputs):
    results = []
    for index, runtime in enumerate(runtimes):
        results.append(
            {
                "run_id": index + 1,
                "runtime_sec": runtime,
                "similar_to": [
                    other + 1
                    for other, rows in enumerate(outputs)
                    if rows == outputs[index]
                ],
            }
        )
    (folder / "result.json").write_text(json.dumps(results, indent=2))


def report(output, runtimes, model, benchmark="biodex"):
    summary = {
        name: {
            "median_sec": statistics.median(times),
            "avg_sec": statistics.mean(times),
        }
        for name, times in runtimes.items()
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    if not summary:
        return
    fig = Figure(figsize=(10, 5), layout="constrained")
    ax = fig.subplots()
    positions = list(range(len(summary)))
    for offset, key, label, color in [
        (-0.2, "median_sec", "Median", "#2563eb"),
        (0.2, "avg_sec", "Average", "#ea580c"),
    ]:
        bars = ax.bar(
            [x + offset for x in positions],
            [values[key] for values in summary.values()],
            width=0.4,
            label=label,
            color=color,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks(positions, list(summary))
    ax.set_ylabel("Benchmark runtime (seconds)")
    ax.set_title(
        f"{BENCHMARKS[benchmark]['label']} coordinator runtimes\n{model['model']}"
    )
    ax.margins(y=0.18)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, alpha=0.2)
    ax.legend()
    fig.savefig(output / "runtime_comparison.png", dpi=160)
    fig.savefig(output / "runtime_comparison.svg")


def select_runtime(model_fast=False):
    import torch

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not count:
        return CPU_MODEL.copy(), "", ""

    # Child processes need the original device IDs, not PyTorch's remapped IDs.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [device.strip() for device in visible.split(",")][:count]
        if visible is not None
        else [str(index) for index in range(count)]
    )
    model = (FAST_MODEL if model_fast else DEFAULT_MODEL).copy()
    if count == 1:
        model = {**model, "gpu_memory_utilization": 0.5}
    return model, devices[min(count, 2) - 1], devices[0]


COUNTERS = {
    "requests": "vllm:request_success_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "cache_queries": "vllm:prefix_cache_queries_total",
    "cache_hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
}


# These are scheduler stage-task attempts, distinct from vLLM requests.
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
def scheduler_monitor(folder, run_id, interval=0.25):
    """Save per-query leader telemetry, including initial and final samples."""
    stop = Event()
    samples = []
    started = time.monotonic()

    def capture(log):
        snapshot = metrics_snapshot([LEADER_PORT])[str(LEADER_PORT)]
        available = bool(snapshot["values"].get("kalypso:scheduler_info"))
        sample = {
            "elapsed_sec": time.monotonic() - started,
            "available": available,
            "error": snapshot.get("error", ""),
        }
        for key, metric in {**SCHEDULER_GAUGES, **SCHEDULER_COUNTERS}.items():
            sample[key] = snapshot["values"].get(metric, 0) if available else None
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


def report_scheduler(output, records):
    rows = []
    for record in records:
        counters = record.get("scheduler", {})
        if not counters:
            continue
        samples = [s for s in record.get("scheduler_samples", []) if s["available"]]
        row = {
            "coordinator": record["coordinator"],
            "run_id": record["run_id"],
            "status": record["status"],
            **counters,
            "transport_retries": counters.get("transport_retries"),
            "transport_failures": counters.get("transport_failures"),
        }
        for key in ("queued", "running"):
            row[f"sampled_peak_{key}"] = max((s[key] for s in samples), default=None)
        for key, numerator, denominator in (
            ("avg_queue_wait_sec", "queue_wait_sum", "queue_wait_count"),
            ("avg_execution_sec", "execution_sum", "execution_count"),
        ):
            count = counters.get(denominator)
            total = counters.get(numerator)
            row[key] = total / count if count and total is not None else None
        rows.append(row)
    if not rows:
        if records:
            with (output / "summary.md").open("a") as summary:
                summary.write(
                    "\nScheduler telemetry unavailable; "
                    "task charts were not generated. "
                    "Use the instrumented Kalypso sources.\n"
                )
        return
    with (output / "scheduler.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        if row["status"] == "ok":
            groups.setdefault(row["coordinator"], []).append(row)
    with (output / "summary.md").open("a") as summary:
        summary.write("\n## Kalypso pipeline scheduler\n\n")
        summary.write(
            "| Coordinator | Completed tasks | Retries | Failed attempts | "
            "Peak queued (sampled) | HTTP retries |\n"
        )
        summary.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for name, runs in groups.items():
            values = [
                statistics.mean(r[key] for r in runs if r[key] is not None)
                if any(r[key] is not None for r in runs)
                else None
                for key in (
                    "completed",
                    "retries",
                    "failed",
                    "sampled_peak_queued",
                    "transport_retries",
                )
            ]
            summary.write(
                f"| {name} | "
                + " | ".join(f"{v:.1f}" if v is not None else "n/a" for v in values)
                + " |\n"
            )
        summary.write(
            "\nCounts are per stage task, summed across stages on the leader. "
            "Filtered tasks count as completed; retry attempts do not. "
            "These differ from vLLM request counts and preemptions.\n"
            "Queue peaks come from 250 ms polling and can miss brief spikes. "
            "Wait/execution means come from exact scheduler histogram deltas. "
            "Servers retain caches between repeats.\n"
            "HTTP retries are additional inference attempts on the same worker, "
            "separate from scheduler/generation retries. A lost response may "
            "cause duplicate GPU work; successful-run latency includes retries.\n"
        )
    for filename, keys, title, ylabel in (
        (
            "http_retries.png",
            ("transport_retries", "transport_failures"),
            "HTTP transport events (including partial failed queries)",
            "HTTP events per query",
        ),
        (
            "task_counts.png",
            ("completed", "retries", "failed", "cancelled"),
            "Kalypso stage tasks per query",
            "task count",
        ),
        (
            "queue_peak.png",
            ("sampled_peak_queued", "sampled_peak_running"),
            "Peak scheduler load (250 ms samples)",
            "tasks",
        ),
        (
            "task_wait_time.png",
            ("avg_queue_wait_sec", "avg_execution_sec"),
            "Mean task attempt wait and execution time",
            "seconds",
        ),
    ):
        plot_groups = groups
        if filename == "http_retries.png":
            plot_groups = {}
            for row in rows:
                plot_groups.setdefault(row["coordinator"], []).append(row)
        if not plot_groups or not any(
            row.get(key) is not None
            for runs in plot_groups.values()
            for row in runs
            for key in keys
        ):
            continue
        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        positions = list(range(len(plot_groups)))
        width = 0.8 / len(keys)
        for index, key in enumerate(keys):
            x, means, errors = [], [], []
            for position, runs in zip(positions, plot_groups.values()):
                values = [r[key] for r in runs if r[key] is not None]
                if not values:
                    continue
                x.append(position + (index - (len(keys) - 1) / 2) * width)
                means.append(statistics.mean(values))
                errors.append(statistics.stdev(values) if len(values) > 1 else 0)
            ax.bar(
                x,
                means,
                width=width,
                yerr=errors,
                capsize=3,
                label=key.replace("_", " "),
            )
        ax.set_xticks(positions, list(plot_groups), rotation=20)
        ax.set(title=title, ylabel=ylabel)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        fig.savefig(output / filename, dpi=150)

    fig = Figure(figsize=(11, 10), layout="constrained")
    axes = fig.subplots(4, 1, sharex=True)
    seen = set()
    for record in records:
        samples = [s for s in record.get("scheduler_samples", []) if s["available"]]
        if not samples:
            continue
        name = record["coordinator"]
        label = name if name not in seen else "_nolegend_"
        color = f"C{list(groups).index(name) % 10}" if name in groups else "gray"
        for ax, key in zip(axes, ("queued", "running", "completed", "retries")):
            baseline = samples[0][key] if key in SCHEDULER_COUNTERS else 0
            ax.step(
                [s["elapsed_sec"] for s in samples],
                [s[key] - baseline for s in samples],
                where="post",
                label=label,
                color=color,
                alpha=0.7,
            )
            ax.set_ylabel(key + " tasks")
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylim(-0.05, max(1, ax.get_ylim()[1]))
        seen.add(name)
    axes[0].set_title("Kalypso task progress (each repeat starts at t=0)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1, 1))
    axes[-1].set_xlabel("seconds since query monitoring started")
    fig.savefig(output / "task_queue_timeline.png", dpi=150)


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


@contextmanager
def worker_monitor(folder, ports):
    """Use ONCE mode so redirected logs contain no terminal clear codes."""
    stop = Event()

    def capture(log):
        log.write(datetime.now().isoformat() + "\n")
        log.flush()
        try:
            subprocess.run(
                ["bash", "tools/kalypso_bench/watch_workers.sh", *map(str, ports)],
                cwd=REPO_ROOT,
                env=environment(ONCE="1"),
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log.write(f"Monitor error: {exc}\n")
        log.flush()

    def monitor():
        with (folder / "workers.log").open("w") as log:
            capture(log)
            while not stop.wait(5):
                capture(log)
            # Short samples may finish between polls; always log final counters.
            capture(log)

    thread = Thread(target=monitor)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def prefix_cache_hit_rate(record):
    engines = record["engines"]
    if not engines or any(
        e[k] is None for e in engines for k in ("cache_hits", "cache_queries")
    ):
        return None
    queries = sum(e["cache_queries"] for e in engines)
    return 100 * sum(e["cache_hits"] for e in engines) / queries if queries else None


def report_cache_hits_by_run(output, records):
    series = {}
    for record in records:
        if record["status"] != "ok":
            continue
        rate = prefix_cache_hit_rate(record)
        if rate is not None:
            series.setdefault(record["coordinator"], {})[record["run_id"]] = rate
    if not series:
        return
    run_ids = sorted({run_id for runs in series.values() for run_id in runs})
    positions = {run_id: index for index, run_id in enumerate(run_ids)}
    width = 0.8 / len(series)
    fig = Figure(figsize=(max(10, len(run_ids) * 2), 5), layout="constrained")
    ax = fig.subplots()
    for index, (name, runs) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width
        bars = ax.bar(
            [positions[run_id] + offset for run_id in runs],
            list(runs.values()),
            width=width,
            label=name,
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set(
        title="Prefix-cache hit rate by run (higher is better)\n"
        "Caches are retained between runs within each coordinator",
        ylabel="% of queried tokens",
        xticks=list(range(len(run_ids))),
        xticklabels=[f"Run {run_id}" for run_id in run_ids],
        ylim=(0, 105),
        yticks=list(range(0, 101, 20)),
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(output / "cache_hit_rate_by_run.png", dpi=150)
    fig.savefig(output / "cache_hit_rate_by_run.svg")


def report_workers(output, records, benchmark="biodex"):
    (output / "worker_metrics.json").write_text(json.dumps(records, indent=2))
    engine_rows = [
        {"coordinator": r["coordinator"], "run_id": r["run_id"], **e}
        for r in records
        for e in r["engines"]
    ]
    if engine_rows:
        with (output / "per_engine.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(engine_rows[0]))
            writer.writeheader()
            writer.writerows(engine_rows)
    groups = {}
    for record in records:
        if record["status"] == "ok":
            groups.setdefault(record["coordinator"], []).append(record)

    hit_rate = prefix_cache_hit_rate

    lines = [
        f"# {BENCHMARKS[benchmark]['label']} run summary",
        "",
        "See config.json for dataset, model, repeats and cache policy.",
        "",
        "| Coordinator | Successful runs | Query latency (s) | Cache hit (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, rows in groups.items():
        latencies = [r["latency_sec"] for r in rows if r.get("latency_sec") is not None]
        rates = [hit_rate(r) for r in rows if hit_rate(r) is not None]
        latency = f"{statistics.mean(latencies):.3f}" if latencies else "n/a"
        rate = f"{statistics.mean(rates):.2f}" if rates else "n/a"
        lines.append(f"| {name} | {len(rows)} | {latency} | {rate} |")
    failures = [r for r in records if r["status"] != "ok"]
    lines += [
        "",
        f"Failed queries: {len(failures)}. "
        f"Completed queries: {sum(map(len, groups.values()))}.",
        "Query latency is the server response latency; "
        "runtime_comparison includes client startup.",
        "Charts show means with sample standard deviations across successful repeats.",
        "cache_hit_rate_by_run.png shows individual repeats without averaging.",
        "Engine load ranks prompt-token deltas within each query, "
        "then averages each rank.",
        "Missing metrics are shown as n/a and omitted from charts.",
        "Logs: icp.log, coordinator/{leader,worker,workers,run_N}.log.",
    ]
    if not records:
        lines += ["No queries completed; check service logs for startup failures."]
    (output / "summary.md").write_text("\n".join(lines) + "\n")

    for filename, getter, title, ylabel in [
        (
            "latency.png",
            lambda r: r.get("latency_sec"),
            "Query latency (lower is better)",
            "seconds",
        ),
        (
            "cache_hit_rate.png",
            hit_rate,
            "Prefix-cache hit rate (higher is better)",
            "% of queried tokens",
        ),
    ]:
        series = {
            name: [value for r in rows if (value := getter(r)) is not None]
            for name, rows in groups.items()
        }
        series = {name: values for name, values in series.items() if values}
        if not series:
            continue
        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        ax.bar(
            list(series),
            [statistics.mean(v) for v in series.values()],
            yerr=[statistics.stdev(v) if len(v) > 1 else 0 for v in series.values()],
            capsize=4,
        )
        ax.set(title=title, ylabel=ylabel)
        ax.tick_params(axis="x", labelrotation=20)
        if filename == "cache_hit_rate.png":
            ax.set_ylim(0, 100)
        fig.savefig(output / filename, dpi=150)

    report_cache_hits_by_run(output, records)

    loads = {
        name: [
            sorted((e["prompt_tokens"] for e in r["engines"]), reverse=True)
            for r in rows
            if r["engines"]
            and all(e["prompt_tokens"] is not None for e in r["engines"])
        ]
        for name, rows in groups.items()
    }
    loads = {name: values for name, values in loads.items() if values}
    if loads:
        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        bottom = [0.0] * len(loads)
        for rank in range(max(len(v) for runs in loads.values() for v in runs)):
            values = [
                statistics.mean(v[rank] if rank < len(v) else 0 for v in runs)
                for runs in loads.values()
            ]
            ax.bar(
                list(loads),
                values,
                bottom=bottom,
                label=f"Rank {rank + 1} (busiest first)",
            )
            bottom = [a + b for a, b in zip(bottom, values)]
        ax.set(
            title="Work per engine, ranked by load within each query",
            ylabel="prompt tokens processed",
        )
        ax.tick_params(axis="x", labelrotation=20)
        ax.set_ylim(0, max(bottom) * 1.1 if max(bottom) else 1)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        fig.savefig(output / "engine_load.png", dpi=150)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-fast", action="store_true")
    parser.add_argument(
        "--benchmark",
        choices=BENCHMARKS,
        default="biodex",
        help="Benchmark workload (default: biodex).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        default=not FULL_DATASET,
        help="Use the selected benchmark's bundled 10-record sample.",
    )
    parser.add_argument(
        "--runs", type=int, default=RUNS, help="Repeats per coordinator (default: 5)."
    )
    parser.add_argument(
        "--coordinators", nargs="+", choices=COORDINATORS, default=COORDINATORS
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be positive")
    return args


def main():
    args = parse_args()
    model, worker_gpu, leader_gpu = select_runtime(args.model_fast)
    cpu = not leader_gpu
    output = (
        OUTPUT_ROOT / datetime.now().strftime("result-%Y_%m_%d_%H_%M_%S")
    ).resolve()
    output.mkdir(parents=True)
    print(
        f"Results: {output}\nBenchmark: {args.benchmark}\nModel: {model['model']}",
        flush=True,
    )
    device_info = (
        "CPU"
        if cpu
        else f"CUDA: worker={worker_gpu}, leader={leader_gpu} "
        f"(memory utilization per server: {model['gpu_memory_utilization']})"
    )
    print(f"Devices: {device_info}", flush=True)

    serve_script = "tools/serve_cpu.sh" if cpu else "tools/serve_gpu.sh"
    serve_command = ["bash", serve_script, "--host", HOST]
    for key, value in model.items():
        if key != "model":
            serve_command.extend(["--" + key.replace("_", "-"), str(value)])

    runtimes = {}
    records = []
    (output / "config.json").write_text(
        json.dumps(
            {
                "model": model,
                "benchmark": args.benchmark,
                "sample": args.sample,
                "runs": args.runs,
                "coordinators": args.coordinators,
                "cache_policy": (
                    "Servers restart per coordinator; cache stays warm between repeats."
                ),
            },
            indent=2,
        )
    )
    icp_command = [
        str(PYTHON),
        "vllm/kalypso/icp/vector_service.py",
        "--host",
        HOST,
        "--port",
        str(ICP_PORT),
        "--backend",
        "faiss",
    ]
    try:
        with (
            server(icp_command, ICP_PORT, output / "icp.log", CUDA_VISIBLE_DEVICES="")
            if BENCHMARKS[args.benchmark]["icp"]
            else nullcontext()
        ):
            for name in args.coordinators:
                folder = output / name
                folder.mkdir()
                runtimes[name] = []
                outputs = []
                leader_command = serve_command.copy()
                # Without --workers, the leader uses its local engine only.
                if name != "single_worker":
                    leader_command.extend(
                        [
                            "--workers",
                            f"http://{HOST}:{WORKER_PORT}",
                            "--kalypso-coordinator",
                            name,
                        ]
                    )

                print(f"[{name}] Starting worker and leader...", flush=True)
                with (
                    server(
                        serve_command,
                        WORKER_PORT,
                        folder / "worker.log",
                        MODEL=model["model"],
                        CUDA_VISIBLE_DEVICES=worker_gpu,
                        PORT=str(WORKER_PORT),
                    )
                    if name != "single_worker"
                    else nullcontext(),
                    server(
                        leader_command,
                        LEADER_PORT,
                        folder / "leader.log",
                        MODEL=model["model"],
                        CUDA_VISIBLE_DEVICES=leader_gpu,
                        PORT=str(LEADER_PORT),
                    ),
                    worker_monitor(
                        folder,
                        [LEADER_PORT]
                        + ([WORKER_PORT] if name != "single_worker" else []),
                    ),
                ):
                    ports = [LEADER_PORT] + (
                        [WORKER_PORT] if name != "single_worker" else []
                    )
                    for run_id in range(1, args.runs + 1):
                        print(
                            f"[{name}] {BENCHMARKS[args.benchmark]['label']} "
                            f"run {run_id}/{args.runs}...",
                            flush=True,
                        )
                        before = metrics_snapshot(ports)
                        (folder / f"run_{run_id}_metrics_before.json").write_text(
                            json.dumps(before, indent=2)
                        )
                        record = {
                            "coordinator": name,
                            "benchmark": args.benchmark,
                            "run_id": run_id,
                            "status": "failed",
                        }
                        started = time.perf_counter()
                        samples = []
                        try:
                            with scheduler_monitor(folder, run_id) as samples:
                                runtime, rows, latency = run_benchmark(
                                    folder,
                                    run_id,
                                    model,
                                    full_dataset=not args.sample,
                                    benchmark=args.benchmark,
                                )
                            record.update(
                                status="ok",
                                runtime_sec=runtime,
                                latency_sec=latency,
                                output_rows=len(rows),
                            )
                        except BaseException as exc:
                            record.update(
                                error=str(exc),
                                runtime_sec=time.perf_counter() - started,
                            )
                            raise
                        finally:
                            after = metrics_snapshot(ports)
                            (folder / f"run_{run_id}_metrics_after.json").write_text(
                                json.dumps(after, indent=2)
                            )
                            record["scheduler"] = scheduler_deltas(
                                before[str(LEADER_PORT)], after[str(LEADER_PORT)]
                            )
                            record["scheduler_samples"] = samples
                            record["engines"] = metric_deltas(before, after)
                            records.append(record)
                            (folder / f"run_{run_id}_metrics.json").write_text(
                                json.dumps(record, indent=2)
                            )
                        runtimes[name].append(runtime)
                        outputs.append(rows)
                        save_results(folder, runtimes[name], outputs)
                        print(f"[{name}] Run {run_id}: {runtime:.3f}s", flush=True)

    finally:
        report(
            output,
            {name: times for name, times in runtimes.items() if times},
            model,
            benchmark=args.benchmark,
        )
        report_workers(output, records, benchmark=args.benchmark)
        report_scheduler(output, records)

    print(f"Done. Report: {output / 'runtime_comparison.png'}")
    return output


if __name__ == "__main__":
    main()
