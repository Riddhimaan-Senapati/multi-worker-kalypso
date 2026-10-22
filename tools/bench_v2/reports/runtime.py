"""Runtime comparisons and output consistency across repeats."""

import json
import statistics

from matplotlib.figure import Figure

from .labels import benchmark_label
from .layout import data_path, image_path


def save_results(folder, runtimes, outputs, run_ids=None):
    run_ids = list(range(1, len(runtimes) + 1)) if run_ids is None else run_ids
    results = []
    for index, runtime in enumerate(runtimes):
        results.append(
            {
                "run_id": run_ids[index],
                "runtime_sec": runtime,
                "similar_to": [
                    run_ids[other]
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
    data_path(output, "summary.json").write_text(json.dumps(summary, indent=2))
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
    ax.set_title(f"{benchmark_label(benchmark)} coordinator runtimes\n{model['model']}")
    ax.margins(y=0.18)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, alpha=0.2)
    ax.legend()
    fig.savefig(image_path(output, "runtime_comparison.png"), dpi=160)
