"""Throughput reports from saved engine counters; no inference required."""

import csv
import math

from matplotlib.figure import Figure

METRICS = ("requests", "prompt_tokens", "generation_tokens")
TITLES = ("Inference requests", "Prompt tokens", "Generated tokens")


def total_counter(engines, key):
    """A missing engine counter makes the total unknown, rather than zero."""
    values = [engine.get(key) for engine in engines]
    if not values or any(v is None or not math.isfinite(v) for v in values):
        return None
    return sum(values)


def throughput_samples(record, window=1.0):
    """Interval rates and cumulative tokens, summing all engines in a trial.

    Windows span at least one second, except the last shorter interval.
    Missing scrapes and counter resets break the rate series instead of creating
    false zeroes or negative rates. Cumulative series use the first valid sample.
    """
    samples = record.get("scheduler_samples", [])
    rows = []
    for key in METRICS:
        baseline = previous = None
        last_counters = {}
        for index, sample in enumerate(samples):
            elapsed = sample["elapsed_sec"]
            engines = sample.get("engines", [])
            value = total_counter(engines, key)
            counters = {
                engine.get("port", engine["engine"]): engine.get(key)
                for engine in engines
                if engine.get(key) is not None
            }
            reset = any(
                name in last_counters and count < last_counters[name]
                for name, count in counters.items()
            )
            last_counters.update(counters)
            row = dict(
                elapsed_sec=elapsed,
                metric=key,
                counter=value,
                cumulative=None,
                per_sec=None,
                interval_sec=None,
            )
            if value is None:
                previous = None
            else:
                if baseline is None:
                    baseline = value
                if reset or (previous is not None and value < previous[1]):
                    # A restart invalidates comparison with the initial counter.
                    baseline = None
                    previous = None
                elif baseline is not None:
                    row["cumulative"] = value - baseline
                if previous is not None:
                    duration = elapsed - previous[0]
                    if duration > 0 and (
                        duration >= window or index == len(samples) - 1
                    ):
                        row.update(
                            per_sec=(value - previous[1]) / duration,
                            interval_sec=duration,
                        )
                        previous = (elapsed, value)
                else:
                    previous = (elapsed, value)
            rows.append(row)
    return rows


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def report_throughput(output, records):
    """Write per-trial averages and timelines, including labelled partial runs."""
    averages, timeline = [], []
    for record in records:
        identity = {key: record[key] for key in ("coordinator", "run_id", "status")}
        duration = record.get("runtime_sec")
        if duration and duration > 0:
            for engine in record.get("engines", []):
                row = {**identity, "engine": engine["engine"], "runtime_sec": duration}
                for key in METRICS:
                    value = engine.get(key)
                    row[key] = value
                    row[key + "_per_sec"] = (
                        value / duration if value is not None else None
                    )
                averages.append(row)
        timeline.extend({**identity, **sample} for sample in throughput_samples(record))
    write_csv(output / "throughput.csv", averages)
    write_csv(output / "throughput_timeline.csv", timeline)

    def label(record):
        name = f"{record['coordinator']} / run {record['run_id']}"
        return name if record["status"] == "ok" else name + " (partial)"

    if averages:
        fig = Figure(
            figsize=(15, max(4, len(records) * 0.38 + 2)), layout="constrained"
        )
        axes = fig.subplots(1, 3, sharey=True)
        for ax, key, title in zip(axes, METRICS, TITLES):
            for position, record in enumerate(records):
                matching = [
                    r
                    for r in averages
                    if all(r[k] == record[k] for k in ("coordinator", "run_id"))
                ]
                left = 0
                for engine in matching:
                    value = engine[key + "_per_sec"]
                    if value is None:
                        ax.text(0, position, "n/a", va="center")
                        continue
                    role = engine["engine"]
                    ax.barh(
                        position,
                        value,
                        left=left,
                        color="C0" if role == "leader" else "C1",
                    )
                    left += value
            ax.set_yticks(range(len(records)), [label(r) for r in records])
            ax.set(
                title=title, xlabel="requests/s" if key == "requests" else "tokens/s"
            )
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
        axes[0].invert_yaxis()
        fig.suptitle("Trial-average throughput (blue: leader; orange: worker)")
        fig.savefig(output / "throughput.png", dpi=150)
        fig.savefig(output / "throughput.svg")

    for filename, field, title in (
        ("token_throughput_timeline", "per_sec", "Token throughput"),
        ("tokens_timeline", "cumulative", "Cumulative tokens"),
    ):
        if not any(row[field] is not None for row in timeline):
            continue
        fig = Figure(figsize=(12, 8), layout="constrained")
        axes = fig.subplots(2, 1, sharex=True)
        for ax, key, heading in zip(axes, METRICS[1:], TITLES[1:]):
            for record in records:
                selected = [
                    r
                    for r in timeline
                    if r["metric"] == key
                    and all(r[k] == record[k] for k in ("coordinator", "run_id"))
                ]
                # Unemitted sub-window rates are skipped; failed scrapes break lines.
                selected = [
                    r
                    for r in selected
                    if field != "per_sec"
                    or r[field] is not None
                    or r["counter"] is None
                    or r["cumulative"] is None
                ]
                if not selected:
                    continue
                ax.plot(
                    [r["elapsed_sec"] for r in selected],
                    [
                        r[field] if r[field] is not None else float("nan")
                        for r in selected
                    ],
                    label=label(record),
                    linewidth=1.4,
                    alpha=0.8,
                )
            ax.set(title=heading, ylabel="tokens/s" if field == "per_sec" else "tokens")
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.2)
        axes[0].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
        axes[-1].set_xlabel(
            "Seconds since query monitoring started (each trial starts at 0)"
        )
        fig.suptitle(title + " — leader + worker")
        fig.savefig(output / (filename + ".png"), dpi=150)
        fig.savefig(output / (filename + ".svg"))

    with (output / "summary.md").open("a") as handle:
        handle.write("""
## Throughput

[Trial averages](throughput.png): engine counter deltas divided by client runtime
(including client startup). Blue is leader; orange is worker. Failed or cancelled
trials are labelled partial and shown individually. Missing counters are unavailable.

New runs save [token rates over time](token_throughput_timeline.png) and
[cumulative tokens](tokens_timeline.png), summing leader and worker. Counters are
sampled with the scheduler monitor (250 ms plus scrape time). Rate windows span
at least one second, except the final interval. Missing samples and counter resets
break rate lines. Old results without sampled engine counters cannot produce
these timelines.

Requests are internal successful vLLM calls, not completed benchmark queries.
Prompt tokens include prefix-cache reuse and do not measure uncached GPU work.
CSV data: throughput.csv and throughput_timeline.csv. Figures also have SVG versions.
""")
