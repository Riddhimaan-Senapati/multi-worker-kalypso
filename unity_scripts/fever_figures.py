# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draw the FEVER coordinator figures in the BioDEX report format.

Reads a GPU class's combined result directory, results/unity_<class>/, which
collect_results.py fills, and writes a two-page PDF, one PNG per page, and the
derived values the charts show:

    python unity_scripts/fever_figures.py <results dir> [l40s] [a100-40g]

The class defaults to l40s. Output goes to <results>/unity_<class>/
paper_figures/: fever_<class>.pdf holds both pages. Only matplotlib is needed.
Bars are means of the successful trials; dots are the individual trials.
"""

import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BENCHMARK = "fever_no_cascade_model"
SCENARIOS = ["baseline", "round_robin", "affinity_hash", "cost_aware", "lmetric"]
LABELS = {
    "baseline": "Baseline",
    "round_robin": "Round\nrobin",
    "affinity_hash": "Affinity\nhash",
    "cost_aware": "Cost\naware",
    "lmetric": "LMetric",
}
NAMES = {s: LABELS[s].replace("\n", " ") for s in SCENARIOS}
# The palette of vllm_bench reports_v2 and the BioDEX figure.
INK = "#17343D"
TEAL = "#167C78"
MUTED = "#526471"
RULE = "#DDE5E9"
COLORS = {
    "baseline": "#7C8795",
    "round_robin": "#4C78A8",
    "affinity_hash": "#24968D",
    "cost_aware": "#B78037",
    "lmetric": "#8C5A9E",
}
THREE_GPU_ENGINES = {"leader-1": ("Leader engine", "#4C78A8"),
                     "worker-1": ("Worker engine", "#24968D")}
FOUR_GPU_ENGINES = {"leader-1": ("Leader engine", "#4C78A8"),
                    "worker-1": ("Worker 1", "#24968D"),
                    "worker-2": ("Worker 2", "#5FB3AC"),
                    "worker-3": ("Worker 3", "#9CCFC9")}
ENGINES = THREE_GPU_ENGINES
QUEUE_COLORS = ("#4C78A8", "#A9C4DE")
GPU_NAMES = {"l40s": "L40S", "a100-40g": "A100-40GB", "l40s_4w": "L40S"}
GPU_HEADERS = {"l40s": "L40S", "a100-40g": "A100-40GB", "l40s_4w": "L40S 4-GPU"}
GPU_COUNTS = {"l40s": 3, "a100-40g": 3, "l40s_4w": 4}


def weighted(engines, key):
    """Mean of a per-engine mean, weighted by each engine's request count."""
    pairs = [(e[key], e["requests"]) for e in engines
             if e.get(key) is not None and e.get("requests")]
    count = sum(n for _, n in pairs)
    return sum(v * n for v, n in pairs) / count if count else None


def trial(result, claims):
    engines = result["engines"]
    hits = sum(e["cache_hits"] for e in engines)
    queries = sum(e["cache_queries"] for e in engines)
    requests = sum(e["requests"] for e in engines)
    latency = weighted(engines, "request_latency_mean_sec")
    queue = weighted(engines, "queue_time_mean_sec")
    return {
        "repeat": result["repeat"],
        "status": result["status"],
        "latency_sec": result["latency_sec"],
        "runtime_sec": result["runtime_sec"],
        "output_rows": result["output_rows"],
        "cache_hit_pct": 100 * hits / queries if queries else None,
        "claims_per_sec": claims / result["latency_sec"],
        "requests_per_sec": requests / result["runtime_sec"],
        "request_latency_sec": latency,
        "queue_sec": queue,
        "other_request_sec": latency - queue,
        "ttft_sec": weighted(engines, "time_to_first_token_mean_sec"),
        "prompt_tokens": sum(e["prompt_tokens"] for e in engines),
        "uncached_tokens": queries - hits,
        "requests": requests,
        "generation_tokens": sum(e["generation_tokens"] for e in engines),
        "task_retries": sum(e.get("kalypso_task_retries") or 0
                            for e in engines),
        "tasks_failed": sum(e.get("kalypso_tasks_failed") or 0
                            for e in engines),
        "preemptions": sum(e.get("preemptions") or 0 for e in engines),
        "by_engine": {
            e["engine"]: {"prompt_tokens": e["prompt_tokens"],
                          "requests": e["requests"]}
            for e in engines
        },
    }


def load(combined):
    groups, claims, config = {}, None, None
    manifest = json.loads((combined / "run.json").read_text())
    for scenario in SCENARIOS:
        rows = []
        for item in manifest["trials"]:
            if item["scenario"] != scenario:
                continue
            base = (combined / "data" / item["benchmark"] / scenario
                    / f"run_{item['repeat']}")
            result = json.loads((base / "result.json").read_text())
            dataset = json.loads((base / "dataset.json").read_text())
            claims = dataset["selected_records"]
            config = result["global_args"]
            rows.append(trial(result, claims))
        if not rows:
            raise SystemExit(f"No {scenario} trials in {combined}/run.json")
        groups[scenario] = rows
    return groups, claims, config


def ok(rows):
    return [r for r in rows if r["status"] == "ok"]


def avg(rows, key):
    return mean(r[key] for r in ok(rows))


def style(axis, title, unit):
    axis.set_title(title, loc="left", color=INK, weight="bold", fontsize=10.5,
                   pad=14)
    axis.set_ylabel(unit, fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#A5AFB7")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E4E8EB", linewidth=0.7)
    axis.tick_params(axis="both", labelsize=8.5, length=0, pad=5)
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    axis.set_xlim(-0.6, len(SCENARIOS) - 0.4)
    axis.set_xticks(range(len(SCENARIOS)), [LABELS[s] for s in SCENARIOS])


def dots(axis, index, values):
    if len(values) < 2:
        return
    step = 0.22 / (len(values) - 1)
    axis.scatter([index - 0.11 + i * step for i in range(len(values))], values,
                 s=14, facecolor="white", edgecolor=INK, linewidth=0.7,
                 zorder=3)


def finish(axis, tops, fmt, ceiling=None, headroom=1.22):
    upper = ceiling or max(max(v for _, v, _ in tops) * headroom, 1e-9)
    axis.set_ylim(0, upper)
    for index, label_value, peak in tops:
        axis.text(index, peak + upper * 0.045, fmt(label_value), ha="center",
                  color=INK, fontsize=8.5)


def bars(axis, groups, key, title, unit, fmt, scale=1, ceiling=None):
    style(axis, title, unit)
    tops = []
    for index, scenario in enumerate(SCENARIOS):
        values = [r[key] / scale for r in ok(groups[scenario])]
        value = mean(values)
        axis.bar(index, value, color=COLORS[scenario], width=0.64)
        dots(axis, index, values)
        tops.append((index, value, max(values)))
    finish(axis, tops, fmt, ceiling)


def by_engine(axis, groups, key, title, unit, fmt, scale=1):
    style(axis, title, unit)
    tops = []
    for index, scenario in enumerate(SCENARIOS):
        rows = ok(groups[scenario])
        bottom = 0
        for engine, (_, color) in ENGINES.items():
            height = mean(r["by_engine"].get(engine, {}).get(key, 0) / scale
                          for r in rows)
            axis.bar(index, height, bottom=bottom, color=color, width=0.64)
            bottom += height
        values = [r[key] / scale for r in rows]
        dots(axis, index, values)
        tops.append((index, bottom, max(values)))
    # Leave room above the bars for the legend.
    finish(axis, tops, fmt, headroom=1.55)
    axis.legend(handles=[Patch(color=c, label=n) for n, c in ENGINES.values()],
                loc="upper right", frameon=False, fontsize=8, handlelength=1.2)


def queue_split(axis, groups):
    style(axis, "(e) Mean engine-request latency", "Seconds per request")
    tops = []
    for index, scenario in enumerate(SCENARIOS):
        rows = ok(groups[scenario])
        queue = avg(rows, "queue_sec")
        other = avg(rows, "other_request_sec")
        axis.bar(index, queue, color=QUEUE_COLORS[0], width=0.64)
        axis.bar(index, other, bottom=queue, color=QUEUE_COLORS[1], width=0.64)
        axis.text(index, queue / 2, f"{queue:.2f}", ha="center", va="center",
                  color="white", fontsize=8)
        values = [r["request_latency_sec"] for r in rows]
        dots(axis, index, values)
        tops.append((index, queue + other, max(values)))
    finish(axis, tops, lambda v: f"{v:.2f}", headroom=1.35)
    axis.legend(handles=[Patch(color=QUEUE_COLORS[0], label="Queue"),
                         Patch(color=QUEUE_COLORS[1],
                               label="Other request time")],
                loc="upper right", frameon=False, fontsize=8, handlelength=1.2)


def page(header, number, title, subtitle, setup, headline, notes):
    figure = plt.figure(figsize=(8.5, 11), facecolor="white")
    figure.text(0.075, 0.962, header, fontsize=9, weight="bold", color=TEAL)
    figure.text(0.925, 0.962, f"{number} / 2", fontsize=9, ha="right",
                color=INK)
    figure.text(0.075, 0.915, title, fontsize=24, weight="bold", color=INK)
    figure.text(0.075, 0.885, subtitle, fontsize=9.5, color=INK)
    figure.text(0.075, 0.862, setup, fontsize=9.5, color=MUTED)
    figure.text(0.075, 0.828, headline, fontsize=11, weight="bold", color=TEAL)
    for y in (0.815, 0.105):
        figure.add_artist(Line2D([0.075, 0.925], [y, y], color=RULE,
                                 linewidth=0.8,
                                 transform=figure.transFigure))
    for index, note in enumerate(notes):
        figure.text(0.075, 0.088 - index * 0.016, note, fontsize=7.5,
                    color=MUTED)
    axes = figure.subplots(3, 2)
    figure.subplots_adjust(left=0.1, right=0.94, bottom=0.155, top=0.765,
                           wspace=0.34, hspace=0.72)
    return figure, axes.flat


def draw(results, gpu_class):
    global ENGINES
    ENGINES = FOUR_GPU_ENGINES if gpu_class.endswith("_4w") else THREE_GPU_ENGINES
    combined = results / f"unity_{gpu_class}"
    groups, claims, config = load(combined)
    out = combined / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)
    gpu = GPU_NAMES.get(gpu_class, gpu_class)
    header_gpu = GPU_HEADERS.get(gpu_class, gpu)
    gpu_count = GPU_COUNTS.get(gpu_class, 3)
    model = config["model"].split("/")[-1]
    trials = {s: len(ok(groups[s])) for s in SCENARIOS}
    n = min(trials.values())
    header = f"KALYPSO / UNITY {header_gpu.upper()} / FEVER"
    subtitle = (f"FEVER: {claims:,} claims, full 5.4M-document ColBERT index "
                f"| {model}")
    layout_note = " | 3 workers" if gpu_class.endswith("_4w") else ""
    setup = (f"Unity (Slurm): {gpu_count} reserved {gpu} GPUs{layout_note} | "
             f"{n} trials per policy | Prefix caching enabled | No cascade")

    latency = {s: avg(groups[s], "latency_sec") for s in SCENARIOS}
    coordinators = SCENARIOS[1:]
    best = min(coordinators, key=latency.get)
    worst = max(coordinators, key=latency.get)
    spread = 100 * (latency[worst] - latency[best]) / latency[worst]
    speedup = latency["baseline"] / latency[best]
    headline1 = (f"{NAMES[best]}: {speedup:.2f}x vs baseline | "
                 f"coordinators within {spread:.1f}% of each other")

    rows_kept = [r["output_rows"] for s in SCENARIOS for r in ok(groups[s])]
    failed = sum(r["tasks_failed"] for s in SCENARIOS for r in groups[s])
    preempted = sum(r["preemptions"] for s in SCENARIOS for r in groups[s])
    headline2 = (f"Same {claims:,} claims | {min(rows_kept)}-{max(rows_kept)} "
                 f"rows kept | {failed:g} failed tasks | "
                 f"{preempted:g} preemptions")

    pdf_path = out / f"fever_{gpu_class}.pdf"
    with PdfPages(pdf_path) as pdf:
        figure, axes = page(
            header, 1, "Coordinator performance", subtitle, setup,
            headline1,
            [
                "Latency covers the complete semantic query; the request rate "
                "uses benchmark runtime.",
                "Request means are weighted by request counts; cache rates are "
                "weighted by queried tokens.",
                f"Bars: mean of n = {n} trials; dots: individual trials. "
                f"Baseline uses 1 LLM engine; other policies use {len(ENGINES)}.",
                "Input processing rate counts claims, not useful output. Each "
                "claim makes 2 LLM calls (map, filter).",
            ])
        bars(axes[0], groups, "latency_sec", "(a) Complete-query latency",
             "Seconds", lambda v: f"{v:.1f}")
        bars(axes[1], groups, "cache_hit_pct", "(b) Prefix-cache hit rate",
             "Percent of queried tokens", lambda v: f"{v:.2f}",
             ceiling=max(25, max(r["cache_hit_pct"] for s in SCENARIOS
                                 for r in ok(groups[s])) * 1.4))
        bars(axes[2], groups, "claims_per_sec", "(c) Input processing rate",
             "Claims per query-second", lambda v: f"{v:.2f}")
        bars(axes[3], groups, "requests_per_sec",
             "(d) Internal LLM request rate", "Requests per benchmark-second",
             lambda v: f"{v:.2f}")
        queue_split(axes[4], groups)
        bars(axes[5], groups, "ttft_sec", "(f) Mean time to first token",
             "Seconds per request", lambda v: f"{v:.2f}")
        pdf.savefig(figure)
        figure.savefig(out / f"fever_{gpu_class}_performance.png", dpi=200)
        plt.close(figure)

        figure, axes = page(
            header, 2, "Execution and result validity", subtitle,
            setup, headline2,
            [
                "Validity: rows kept are claims the filter accepted; label "
                "accuracy is not scored here.",
                "Requests = map + filter calls per claim plus retries. Logical "
                "prompts include cached tokens.",
                "Uncached tokens = prefix queries - prefix hits. Retries are "
                "Kalypso task retries on the leader.",
                f"Source: {combined.name}/ (sources.json maps each trial to "
                "its run); values in analysis.json.",
            ])
        by_engine(axes[0], groups, "prompt_tokens",
                  "(a) Logical prompt-token volume", "Millions of tokens",
                  lambda v: f"{v:.3f}", 1e6)
        bars(axes[1], groups, "uncached_tokens",
             "(b) Uncached prefix-query tokens", "Millions of tokens",
             lambda v: f"{v:.3f}", 1e6)
        by_engine(axes[2], groups, "requests",
                  "(c) Completed internal LLM requests", "Requests",
                  lambda v: f"{v:,.0f}")
        bars(axes[3], groups, "task_retries", "(d) Kalypso task retries",
             "Retries", lambda v: f"{v:.1f}".removesuffix(".0"),
             ceiling=max(5, max(r["task_retries"] for s in SCENARIOS
                                for r in ok(groups[s])) * 1.3))
        bars(axes[4], groups, "generation_tokens",
             "(e) Generated-token volume", "Thousands of tokens",
             lambda v: f"{v:.2f}", 1e3)
        bars(axes[5], groups, "output_rows", "(f) Rows kept by the filter",
             f"Claims out of {claims:,}", lambda v: f"{v:.1f}")
        pdf.savefig(figure)
        figure.savefig(out / f"fever_{gpu_class}_validity.png", dpi=200)
        plt.close(figure)

    analysis = {
        "gpu_class": gpu_class,
        "claims": claims,
        "global_args": config,
        "headlines": [headline1, headline2],
        "means": {s: {k: avg(groups[s], k) for k in (
            "latency_sec", "cache_hit_pct", "claims_per_sec",
            "requests_per_sec", "request_latency_sec", "queue_sec", "ttft_sec",
            "prompt_tokens", "uncached_tokens", "requests",
            "generation_tokens", "task_retries", "output_rows")}
            for s in SCENARIOS},
        "trials": groups,
    }
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2))
    return pdf_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    # The report uses the L40S cell for now; pass a100-40g to draw it too.
    for name in sys.argv[2:] or ["l40s"]:
        print(draw(Path(sys.argv[1]), name))
