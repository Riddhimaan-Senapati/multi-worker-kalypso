"""Worker logs, cache hit rates, engine load, and query summaries."""

import csv
import json
import os
import statistics
import subprocess
from contextlib import contextmanager
from datetime import datetime
from threading import Event, Thread

from matplotlib.figure import Figure

from ..settings import REPO_ROOT
from .labels import benchmark_label
from .throughput import report_throughput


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
                env={**os.environ, "ONCE": "1"},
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
        "Servers restart before each run; prefix caches start empty",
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
        f"# {benchmark_label(benchmark)} run summary",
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
        "Logs: coordinator/run_N.log, "
        "coordinator/run_N_servers/{icp,leader,worker,workers}.log.",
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
    report_throughput(output, records)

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
