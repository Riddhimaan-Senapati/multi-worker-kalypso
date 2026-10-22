"""Save CSV/JSON summaries and plots using existing engine telemetry."""

import csv
import json
import statistics

from .measurements import GAUGES


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def generate(output, records):
    (output / "summary.json").write_text(json.dumps(records, indent=2))
    runs, engines = [], []
    for record in records:
        runs.append(
            {
                key: record.get(key)
                for key in (
                    "coordinator",
                    "repeat",
                    "status",
                    "runtime_sec",
                    "latency_sec",
                    "output_rows",
                    "error",
                )
            }
        )
        engines.extend(
            {
                "coordinator": record["coordinator"],
                "repeat": record["repeat"],
                "status": record["status"],
                **engine,
            }
            for engine in record["engines"]
        )
    write_csv(output / "runs.csv", runs)
    write_csv(output / "engines.csv", engines)
    successful = [r for r in records if r["status"] == "ok"]
    if not successful:
        return
    # Import plotting only after raw measurements and summaries are safely saved.
    from matplotlib.figure import Figure

    names = list(dict.fromkeys(r["coordinator"] for r in successful))
    figure = Figure(figsize=(13, 9), layout="constrained")
    metrics = [
        ("Runtime (s)", None),
        ("Inference requests / s", "requests_per_sec"),
        ("Prompt tokens / s", "prompt_tokens_per_sec"),
        ("Generated tokens / s", "generation_tokens_per_sec"),
        ("Prefix-cache hit rate", "cache_hit_rate"),
        ("Preemptions", "preemptions"),
    ]
    for axis, (title, key) in zip(figure.subplots(2, 3).flat, metrics):
        for index, name in enumerate(names):
            values = []
            for record in successful:
                if record["coordinator"] != name:
                    continue
                if key is None:
                    value = record["runtime_sec"]
                elif key == "cache_hit_rate":
                    queries = [e["cache_queries"] for e in record["engines"]]
                    hits = [e["cache_hits"] for e in record["engines"]]
                    value = (
                        sum(hits) / sum(queries)
                        if queries
                        and all(v is not None for v in queries + hits)
                        and sum(queries)
                        else None
                    )
                else:
                    parts = [e[key] for e in record["engines"]]
                    value = (
                        sum(parts)
                        if parts and all(v is not None for v in parts)
                        else None
                    )
                if value is not None:
                    values.append(value)
            if values:
                axis.bar(
                    index,
                    statistics.mean(values),
                    yerr=statistics.stdev(values) if len(values) > 1 else 0,
                    capsize=3,
                )
        axis.set_title(title)
        axis.set_xticks(range(len(names)), names, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Successful repeats: mean and sample standard deviation")
    figure.savefig(output / "comparison.png", dpi=150)

    figure = Figure(figsize=(12, 9), layout="constrained")
    axes = figure.subplots(3, 1)
    for record in records:
        folder = output / record["coordinator"] / f"run_{record['repeat']}"
        samples = (
            [
                json.loads(line)
                for line in (folder / "samples.jsonl").read_text().splitlines()
            ]
            if (folder / "samples.jsonl").exists()
            else []
        )
        for engine in record["engines"]:
            name = engine["engine"]
            label = (
                f"{record['coordinator']}/{record['repeat']}/{name} "
                f"({record['status']})"
            )
            for axis, (key, metric) in zip(axes, GAUGES.items()):
                values = [
                    s["engines"]
                    .get(name, {})
                    .get("values", {})
                    .get(metric, float("nan"))
                    for s in samples
                ]
                axis.plot([s["elapsed_sec"] for s in samples], values, label=label)
                axis.set_title(key.replace("_", " "))
                axis.set_xlabel("Seconds since initial metric snapshot")
                axis.grid(alpha=0.2)
    axes[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    figure.savefig(output / "activity.png", dpi=150)
