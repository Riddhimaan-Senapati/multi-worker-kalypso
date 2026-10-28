# SPDX-License-Identifier: Apache-2.0
"""Summarize the full-FEVER paper batch into one markdown file with charts.

The Modal counterpart of `tools/kalypso_bench/summarize.py`: that script reads a
`run_matrix.py` folder, this one reads the CLI's `results/modal-<config>/runNNN`
layout. Both write summary.md, runs.csv, per_engine.csv and three cross-run
charts into one folder.

    python modal_fever/summarize_runs.py [--out results/modal-paper-summary]

Needs matplotlib for the charts; without it the tables and CSVs are still
written. The runs are fixed by `PAPER_RUNS` in paper_table.py, so the numbers
here always match `python modal_fever/paper_table.py`.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import paper_table  # noqa: E402  (same directory, imported after the path fix)

GPU_ORDER = {"A100-40GB": 0, "L40S": 1}
LAYOUT_ORDER = {"1 GPU shared": 1, "2 GPU": 2, "3 GPU": 3}
SCENARIOS = ["baseline", "round_robin", "affinity_hash", "cost_aware"]


def engine_samples(service_dir):
    """Peak GPU memory and total for one service, from its own device samples."""
    peak = total = 0.0
    for path in service_dir.glob("gpu_samples.jsonl"):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            for device in record.get("devices", []):
                peak = max(peak, device.get("memory_used_mib") or 0.0)
                total = max(total, device.get("memory_total_mib") or 0.0)
    return peak, total


def peak_kv(metrics_path):
    peak = 0.0
    if not metrics_path.exists():
        return peak
    for line in metrics_path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        leader = record.get("engines", {}).get("leader-1", {})
        value = leader.get("values", {}).get("vllm:kv_cache_usage_perc")
        if value is not None:
            peak = max(peak, value)
    return peak


def load():
    """Every trial in the paper batch, with its engines and memory readings."""
    trials = []
    for config, layout, gpu in paper_table.CELLS:
        for name in paper_table.PAPER_RUNS.get(config, ()):
            run = paper_table.results_directory(Path("results"), config) / name
            if not run.is_dir():
                continue
            config_yaml = run / "config.yaml"
            reserve_fraction = 0.0
            for line in config_yaml.read_text().splitlines():
                if line.startswith("  gpu_memory_utilization:"):
                    reserve_fraction = float(line.split(":")[1])
            for result in sorted(run.glob("data/*/*/run_*/result.json")):
                payload = json.loads(result.read_text())
                trial_dir = result.parent
                peak_mib, total_mib = engine_samples(
                    trial_dir / "services" / "leader-1"
                )
                trials.append(
                    {
                        "cell": config,
                        "layout": layout,
                        "gpu": gpu,
                        "run": name,
                        "scenario": payload["scenario"],
                        "repeat": payload["repeat"],
                        "status": payload["status"],
                        "latency": payload["latency_sec"],
                        "rows": payload["output_rows"],
                        "error": payload["error"] or "",
                        "engines": payload.get("engines") or [],
                        "reserve_fraction": reserve_fraction,
                        "gpu_total_gib": total_mib / 1024,
                        "reserve_gib": total_mib * reserve_fraction / 1024,
                        "peak_gib": peak_mib / 1024,
                        "peak_kv": 100 * peak_kv(trial_dir / "metrics_samples.jsonl"),
                    }
                )
    return trials


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(value, digits=1, unit=""):
    if value is None:
        return "n/a"
    mean, spread = value
    text = f"{mean:.{digits}f}{unit}"
    return f"{text} ± {spread:.{digits}f}{unit}" if spread else text


def ok_trials(trials, **match):
    return [
        t
        for t in trials
        if t["status"] == "ok" and all(t[k] == v for k, v in match.items())
    ]


def write_csvs(out, trials):
    rows = []
    for t in trials:
        engines = t["engines"]
        rows.append(
            {
                "layout": t["layout"],
                "gpu": t["gpu"],
                "cell": t["cell"],
                "run": t["run"],
                "scenario": t["scenario"],
                "repeat": t["repeat"],
                "status": t["status"],
                "latency_sec": t["latency"],
                "output_rows": t["rows"],
                "engines": len(engines),
                "requests": sum(e.get("requests") or 0 for e in engines) or None,
                "prompt_tokens": sum(e.get("prompt_tokens") or 0 for e in engines)
                or None,
                "generation_tokens": sum(
                    e.get("generation_tokens") or 0 for e in engines
                )
                or None,
                "cache_hit_rate": (engines[0].get("cache_hit_rate") if engines else None),
                "preemptions": sum(e.get("preemptions") or 0 for e in engines),
                "kalypso_forced_admissions": engines[0].get(
                    "kalypso_forced_admissions"
                )
                if engines
                else None,
                "gpu_card_gib": round(t["gpu_total_gib"], 1),
                "leader_reserve_gib": round(t["reserve_gib"], 1),
                "peak_gpu_gib": round(t["peak_gib"], 1),
                "peak_kv_cache_pct": round(t["peak_kv"], 2),
                "error": t["error"],
            }
        )
    engine_rows = []
    for t in trials:
        for e in t["engines"]:
            engine_rows.append(
                {
                    "layout": t["layout"],
                    "gpu": t["gpu"],
                    "cell": t["cell"],
                    "run": t["run"],
                    "scenario": t["scenario"],
                    "repeat": t["repeat"],
                    "engine": e["engine"],
                    "requests": e.get("requests"),
                    "prompt_tokens": e.get("prompt_tokens"),
                    "generation_tokens": e.get("generation_tokens"),
                    "cache_queries": e.get("cache_queries"),
                    "cache_hits": e.get("cache_hits"),
                    "preemptions": e.get("preemptions"),
                    "kalypso_tasks_started": e.get("kalypso_tasks_started"),
                    "kalypso_task_retries": e.get("kalypso_task_retries"),
                    "queue_time_mean_sec": e.get("queue_time_mean_sec"),
                    "kalypso_task_queue_wait_mean_sec": e.get(
                        "kalypso_task_queue_wait_mean_sec"
                    ),
                }
            )
    for name, data in (("runs.csv", rows), ("per_engine.csv", engine_rows)):
        if data:
            with (out / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)


def bar_panel(ax, labels, series, colours, ylabel, title):
    """Grouped bars with error bars for a list of (label, values) series."""
    width = 0.8 / len(series)
    for index, (name, stats) in enumerate(series.items()):
        means = [(m or 0) for m, _ in stats]
        errors = [(s or 0) for _, s in stats]
        offsets = [i + (index - (len(series) - 1) / 2) * width for i in range(len(labels))]
        ax.bar(
            offsets,
            means,
            width=width,
            yerr=errors,
            capsize=3,
            label=name,
            color=colours[index % len(colours)],
        )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)


def make_charts(out, trials):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping charts")
        return []

    colours = ["#4C72B0", "#C44E52", "#55A868"]
    written = []

    # 1. Latency by layout and GPU class, baseline scenario only.
    layouts = sorted(LAYOUT_ORDER, key=LAYOUT_ORDER.get)
    series = {}
    for gpu in ("A100-40GB", "L40S"):
        series[gpu] = [
            mean_std(
                [t["latency"] for t in ok_trials(trials, layout=l, gpu=gpu, scenario="baseline")]
            )
            for l in layouts
        ]
    fig, ax = plt.subplots(figsize=(8, 4))
    bar_panel(
        ax,
        layouts,
        series,
        colours,
        "seconds",
        "Baseline latency by layout and GPU class (lower is better)",
    )
    fig.tight_layout()
    fig.savefig(out / "latency_by_cell.png", dpi=150)
    plt.close(fig)
    written.append("latency_by_cell.png")

    # 2. Coordinators on the 3-GPU cells, both GPU classes.
    cluster = {}
    for gpu in ("A100-40GB", "L40S"):
        cluster[gpu] = [
            mean_std([t["latency"] for t in ok_trials(trials, layout="3 GPU", gpu=gpu, scenario=s)])
            for s in SCENARIOS
        ]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    bar_panel(
        ax,
        SCENARIOS,
        cluster,
        colours,
        "seconds",
        "Coordinators on 3 GPUs: 1,000 claims, 3 repeats (lower is better)",
    )
    fig.tight_layout()
    fig.savefig(out / "coordinators_by_gpu.png", dpi=150)
    plt.close(fig)
    written.append("coordinators_by_gpu.png")

    # 3. Memory: what each cell reserved for the leader against what it used,
    # and how much of the KV cache was live. This is the constraint view.
    cells = [
        (layout, gpu)
        for layout in layouts
        for gpu in ("A100-40GB", "L40S")
        if ok_trials(trials, layout=layout, gpu=gpu, scenario="baseline")
    ]
    labels = [f"{l.replace(' GPU shared', '')} {g}" for l, g in cells]
    reserve = [ok_trials(trials, layout=l, gpu=g, scenario="baseline")[0]["reserve_gib"] for l, g in cells]
    total = [ok_trials(trials, layout=l, gpu=g, scenario="baseline")[0]["gpu_total_gib"] for l, g in cells]
    peak = [
        mean_std([t["peak_gib"] for t in ok_trials(trials, layout=l, gpu=g, scenario="baseline")])
        for l, g in cells
    ]
    kv = [
        mean_std([t["peak_kv"] for t in ok_trials(trials, layout=l, gpu=g, scenario="baseline")])
        for l, g in cells
    ]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    positions = range(len(cells))
    for index, (layout, gpu) in enumerate(cells):
        sel = ok_trials(trials, layout=layout, gpu=gpu, scenario="baseline")
        totals = [t["gpu_total_gib"] for t in sel]
        # One dot per trial: averaging across a 40 GiB and an 80 GiB card would
        # put "used" above "total".
        left.vlines(index, min(totals), max(totals), color="#DDDDDD", linewidth=16)
        left.scatter(
            [index] * len(sel),
            [t["peak_gib"] for t in sel],
            color="#C44E52",
            s=36,
            zorder=3,
            label="peak used, one dot per repeat" if index == 0 else None,
        )
        reserve = statistics.median(t["reserve_gib"] for t in sel)
        left.hlines(
            reserve,
            index - 0.3,
            index + 0.3,
            color="#4C72B0",
            linewidth=4,
            label="reserved for leader" if index == 0 else None,
        )
    left.plot([], [], color="#DDDDDD", linewidth=10, label="GPU total")
    left.set_xticks(list(positions))
    left.set_xticklabels(labels, rotation=20, fontsize=8)
    left.set_ylabel("GiB")
    left.set_title("Reserved versus used, per card")
    left.legend(fontsize=7, loc="upper left")

    right.bar(
        positions,
        [(m or 0) for m, _ in kv],
        yerr=[(s or 0) for _, s in kv],
        capsize=3,
        width=0.55,
        color="#55A868",
    )
    right.set_xticks(list(positions))
    right.set_xticklabels(labels, rotation=20, fontsize=8)
    right.set_ylabel("% of KV cache")
    right.set_title("Peak KV cache occupancy")
    fig.suptitle("Memory constraint per cell, baseline scenario", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "memory_constraint.png", dpi=150)
    plt.close(fig)
    written.append("memory_constraint.png")
    return written


def build_markdown(trials, charts):
    layouts = sorted(LAYOUT_ORDER, key=LAYOUT_ORDER.get)
    lines = [
        "# Full-FEVER results: layout, GPU class and coordinator",
        "",
        "- Model: Qwen2.5-7B-Instruct, float16, `max_model_len: 8192`, `max_num_seqs: 8`",
        "- Data: 1,000 FEVER claims, full 5.4M-document ColBERT index, no cascade",
        "- Repeats: three per scenario. Each repeat is a fresh Modal sandbox on",
        "  freshly allocated GPUs, so the spreads include hardware variation",
        "- Leader reserve is `gpu_memory_utilization` times the card, 0.9 on its own",
        "  GPU and 0.5 when it shares one with ColBERT",
        "",
        "Values are mean ± sample deviation over successful repeats.",
        "",
        "## Layout and GPU class",
        "",
        "| Cell | Latency (s) | Rows | Cache hit | Leader reserve | Peak used | Peak KV | n |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for layout in layouts:
        for gpu in ("A100-40GB", "L40S"):
            sel = ok_trials(trials, layout=layout, gpu=gpu, scenario="baseline")
            if not sel:
                continue
            latency = mean_std([t["latency"] for t in sel])
            rows = mean_std([t["rows"] for t in sel])
            hit = mean_std([100 * (t["engines"][0].get("cache_hit_rate") or 0) for t in sel if t["engines"]])
            reserves = sorted({round(t["reserve_gib"]) for t in sel})
            reserve = (
                f"{reserves[0]} GiB"
                if len(reserves) == 1
                else f"{reserves[0]}–{reserves[-1]} GiB"
            )
            lines.append(
                f"| {layout}, {gpu} | {fmt(latency)} | {fmt(rows, 0)} | "
                f"{fmt(hit, 1, ' %')} | {reserve} | "
                f"{fmt(mean_std([t['peak_gib'] for t in sel]))} GiB | "
                f"{fmt(mean_std([t['peak_kv'] for t in sel]), 1, ' %')} | {len(sel)}/3 |"
            )

    odd = [t for t in trials if t["status"] == "ok" and t["gpu_total_gib"] > 50 and t["gpu"].startswith("A100")]
    if odd:
        listed = ", ".join(
            f"{t['cell'].split('_')[-1]} {t['scenario']} rep {t['repeat']}" for t in odd
        )
        lines += [
            "",
            f"Note: {len(odd)} A100 trials reported an 80 GiB card while the rest reported 40 GiB, "
            "so Modal did not always allocate the requested size. Those repeats are "
            f"{listed}. Latency does not track the larger card.",
        ]

    lines += [
        "",
        "## Coordinators on three GPUs",
        "",
        "A cluster scenario admits against twice the KV budget of the baseline, because",
        "the API server multiplies the per-GPU budget by the worker count, so part of each",
        "speedup is extra admitted concurrency rather than only the second GPU.",
        "",
        "| Scenario | A100-40GB (s) | Speedup | L40S (s) | Speedup | n A / L |",
        "|---|---|---|---|---|---|",
    ]
    for scenario in SCENARIOS:
        row = []
        for gpu in ("A100-40GB", "L40S"):
            sel = ok_trials(trials, layout="3 GPU", gpu=gpu, scenario=scenario)
            base = ok_trials(trials, layout="3 GPU", gpu=gpu, scenario="baseline")
            latency = mean_std([t["latency"] for t in sel])
            base_latency = mean_std([t["latency"] for t in base])[0]
            speedup = (
                f"{base_latency / latency[0]:.2f}×"
                if base_latency and latency[0]
                else "n/a"
            )
            row.append((latency, speedup, sel))
        lines.append(
            f"| {scenario} | {fmt(row[0][0])} | {row[0][1]} | {fmt(row[1][0])} | "
            f"{row[1][1]} | {len(row[0][2])} / {len(row[1][2])} |"
        )

    lines += [
        "",
        "## Work per engine",
        "",
        "Mean over successful repeats, by engine name. On the 3-GPU cells the leader",
        "takes the last card and the worker the first.",
        "",
        "| Cell | Scenario | Engine | Requests | Prompt tokens | Cached | Generated | Kalypso tasks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for layout in layouts:
        for gpu in ("A100-40GB", "L40S"):
            for scenario in SCENARIOS:
                sel = ok_trials(trials, layout=layout, gpu=gpu, scenario=scenario)
                if not sel or len(sel[0]["engines"]) < 2:
                    continue
                for engine in ("leader-1", "worker-1"):
                    rows = [
                        e
                        for t in sel
                        for e in t["engines"]
                        if e["engine"] == engine
                    ]
                    if not rows:
                        continue
                    def mean_or_na(key):
                        values = [r.get(key) for r in rows if r.get(key) is not None]
                        return f"{statistics.mean(values):.0f}" if values else "n/a"

                    lines.append(
                        f"| {layout}, {gpu} | {scenario} | {engine} | "
                        f"{mean_or_na('requests')} | {mean_or_na('prompt_tokens')} | "
                        f"{mean_or_na('cache_hits')} | {mean_or_na('generation_tokens')} | "
                        f"{mean_or_na('kalypso_tasks_completed')} |"
                    )

    failures = [t for t in trials if t["status"] != "ok"]
    if failures:
        lines += ["", "## Failed trials", ""]
        for t in failures:
            lines.append(
                f"- {t['cell']} {t['run']} {t['scenario']} repeat {t['repeat']}: {t['error']}"
            )

    if charts:
        lines += ["", "## Charts", ""] + [f"![{c}]({c})" for c in charts]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/modal-paper-summary", type=Path)
    arguments = parser.parse_args()

    trials = load()
    if not trials:
        print("No trials found for the paper batch")
        return 1
    arguments.out.mkdir(parents=True, exist_ok=True)
    write_csvs(arguments.out, trials)
    charts = make_charts(arguments.out, trials)
    markdown = build_markdown(trials, charts)
    (arguments.out / "summary.md").write_text(markdown)
    print(markdown)
    print(f"Wrote {arguments.out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
