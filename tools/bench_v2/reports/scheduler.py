"""Scheduler task counts, queue timelines, and retry reports."""

import csv
import statistics

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .metrics import SCHEDULER_COUNTERS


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
            "Leader and workers restart before every run; prefix caches start empty.\n"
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
