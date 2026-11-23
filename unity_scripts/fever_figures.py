# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draw the FEVER coordinator figures in the BioDEX report format.

Writes a two-page PDF, one PNG per page, and analysis.json with the derived
values the charts show. Two inputs are accepted. A Unity label's combined
directory, results/unity_<label>/, which collect_results.py fills:

    python unity_scripts/fever_figures.py <results dir> [l40s] [a100-40g]

The label defaults to l40s; output goes to <results>/unity_<label>/
paper_figures/fever_<label>.pdf. Or any vllm_bench run directories, such as a
Modal cell and its baseline, which are separate configs and so separate runs:

    python unity_scripts/fever_figures.py --runs \\
        results/modal-full_fever_tp2_l40s/run001 \\
        results/modal-full_fever_tp2_baseline_l40s/run001 \\
        [--name tp2_l40s] [--gpu L40S] [--out DIR]

Each scenario must come from exactly one run directory. Output defaults to
<first run>/paper_figures/. The GPU name defaults to the Modal config's.
Engines' GPUs and TP come from each engine's layout.json (written by
.vllm_bench/scripts/start_engine.py) when present, and card sizes from the
leader's gpu_samples.jsonl; a mix of card sizes is flagged on the page.
Panels whose metric a run did not record (the kalypso_* counters went with
vllm/kalypso/metrics.py) say so instead of plotting zero.

Only matplotlib is needed. Bars are means of the successful trials; dots are
the individual trials.
"""

import argparse
import json
import re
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
# Stacked by role, so every worker counts however many a layout has.
ENGINES = {"leader": ("Leader engine", "#4C78A8"),
           "worker": ("Worker engines", "#24968D")}
QUEUE_COLORS = ("#4C78A8", "#A9C4DE")
GPU_NAMES = {"l40s": "L40S", "a100-40g": "A100-40GB"}
PROVIDERS = {"modal": "Modal", "external": "Unity (Slurm)"}


def weighted(engines, key):
    """Mean of a per-engine mean, weighted by each engine's request count."""
    pairs = [(e[key], e["requests"]) for e in engines
             if e.get(key) is not None and e.get("requests")]
    count = sum(n for _, n in pairs)
    return sum(v * n for v, n in pairs) / count if count else None


def engine_role(name):
    return "leader" if name.startswith("leader") else "worker"


def recorded_sum(engines, key):
    """Sum a counter over engines, or None when no engine recorded it."""
    if not any(e.get(key) is not None for e in engines):
        return None
    return sum(e.get(key) or 0 for e in engines)


def trial(result, claims):
    engines = result["engines"]
    by_role = {}
    for e in engines:
        slot = by_role.setdefault(engine_role(e["engine"]),
                                  {"prompt_tokens": 0, "requests": 0})
        slot["prompt_tokens"] += e["prompt_tokens"] or 0
        slot["requests"] += e["requests"] or 0
    hits = sum(e["cache_hits"] or 0 for e in engines)
    queries = sum(e["cache_queries"] or 0 for e in engines)
    requests = sum(e["requests"] or 0 for e in engines)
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
        "other_request_sec": (latency - queue
                              if latency is not None and queue is not None
                              else None),
        "ttft_sec": weighted(engines, "time_to_first_token_mean_sec"),
        "prompt_tokens": sum(e["prompt_tokens"] or 0 for e in engines),
        "uncached_tokens": queries - hits,
        "requests": requests,
        "generation_tokens": sum(e["generation_tokens"] or 0 for e in engines),
        "task_retries": recorded_sum(engines, "kalypso_task_retries"),
        "tasks_failed": recorded_sum(engines, "kalypso_tasks_failed"),
        "preemptions": recorded_sum(engines, "preemptions"),
        "engine_count": len(engines),
        "by_engine": by_role,
    }


def trial_layout(base):
    """Engines' GPUs and TP, and the card sizes, for one trial directory."""
    engines = []
    for service in sorted((base / "services").glob("*")):
        path = service / "layout.json"
        if path.is_file():
            engines.append(json.loads(path.read_text()))
    memory = []
    samples = base / "services" / "leader-1" / "gpu_samples.jsonl"
    if samples.is_file():
        with samples.open() as lines:
            first = next(lines, "")
        if first.strip():
            memory = [d["memory_total_mib"]
                      for d in json.loads(first).get("devices", [])]
    return {"engines": engines, "memory_mib": memory}


def describe(layout, short=False):
    """E.g. 'leader GPUs 3,4 TP2 + 1 worker (GPUs 0,1 TP2)', or None.

    short drops the GPU lists: 'leader TP2 + 2 workers TP2'.
    """
    if short:
        def tp(engines):
            sizes = sorted({e["tensor_parallel_size"] for e in engines})
            return "" if sizes == [1] else " TP" + "/".join(map(str, sizes))
        leaders = [e for e in layout["engines"] if e["role"] == "leader"]
        workers = [e for e in layout["engines"] if e["role"] == "worker"]
        if not leaders:
            return None
        text = "leader" + tp(leaders)
        if workers:
            text += (f" + {len(workers)} worker{'s' * (len(workers) > 1)}"
                     + tp(workers))
        return text

    def one(engine):
        gpus = str(engine["cuda_visible_devices"])
        tp = engine["tensor_parallel_size"]
        return (f"GPU{'s' if ',' in gpus else ''} {gpus}"
                + (f" TP{tp}" if tp > 1 else ""))

    leaders = [e for e in layout["engines"] if e["role"] == "leader"]
    workers = [e for e in layout["engines"] if e["role"] == "worker"]
    if not leaders:
        return None
    text = f"leader {one(leaders[0])}"
    if workers:
        text += (f" + {len(workers)} worker{'s' * (len(workers) > 1)} ("
                 + "; ".join(one(w) for w in workers) + ")")
    return text


def load(run_dirs):
    """Group trials by scenario across run directories.

    Each scenario must come from one directory: two would mix configs.
    """
    groups, layouts, origin = {}, {}, {}
    claims, config, provider, memory = set(), None, None, set()
    for run_dir in run_dirs:
        manifest = json.loads((run_dir / "run.json").read_text())
        provider = provider or manifest.get("provider")
        for item in manifest["trials"]:
            scenario = item["scenario"]
            if item["benchmark"] != BENCHMARK or scenario not in SCENARIOS:
                continue
            if origin.setdefault(scenario, run_dir) != run_dir:
                raise SystemExit(f"{scenario} trials in both {origin[scenario]}"
                                 f" and {run_dir}; pass one of them")
            base = (run_dir / "data" / BENCHMARK / scenario
                    / f"run_{item['repeat']}")
            result = json.loads((base / "result.json").read_text())
            dataset = json.loads((base / "dataset.json").read_text())
            claims.add(dataset["selected_records"])
            # The coordinators' config describes the cell; the baseline's
            # differs only in its GPUs.
            if scenario != "baseline" or config is None:
                config = result["global_args"]
            groups.setdefault(scenario, []).append(
                trial(result, dataset["selected_records"]))
            layout = trial_layout(base)
            layouts.setdefault(scenario, layout)
            memory.update(layout["memory_mib"])
    missing = [s for s in SCENARIOS if s not in groups]
    if missing:
        raise SystemExit(f"No {', '.join(missing)} trials in "
                         + ", ".join(map(str, run_dirs)))
    if len(claims) != 1:
        raise SystemExit(f"Runs used different claim counts: {sorted(claims)}")
    return {"groups": groups, "claims": claims.pop(), "config": config,
            "provider": provider, "layouts": layouts, "memory_mib": memory,
            "origin": origin}


def modal_gpu(run_dir):
    """The GPU type of a Modal run's config.yaml, e.g. L40S of 'L40S:5'."""
    path = run_dir / "config.yaml"
    if not path.is_file():
        return None
    match = re.search(r"^\s+gpu:\s*['\"]?([^'\"\s:]+)", path.read_text(),
                      re.M)
    return match[1] if match else None


def ok(rows):
    return [r for r in rows if r["status"] == "ok"]


def avg(rows, key):
    """Mean over successful trials that recorded the metric, else None."""
    values = [r[key] for r in ok(rows) if r[key] is not None]
    return mean(values) if values else None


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


def not_recorded(axis, title, unit):
    style(axis, title, unit)
    axis.set_yticks([])
    axis.text(0.5, 0.5, "Not recorded by this run", ha="center",
              va="center", color=MUTED, fontsize=9, transform=axis.transAxes)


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
    if all(avg(groups[s], key) is None for s in SCENARIOS):
        not_recorded(axis, title, unit)
        return
    style(axis, title, unit)
    tops = []
    for index, scenario in enumerate(SCENARIOS):
        values = [r[key] / scale for r in ok(groups[scenario])
                  if r[key] is not None]
        if not values:
            continue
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
        for role, (_, color) in ENGINES.items():
            height = mean(r["by_engine"].get(role, {}).get(key, 0) / scale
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
    title, unit = "(e) Mean engine-request latency", "Seconds per request"
    if all(avg(groups[s], "other_request_sec") is None for s in SCENARIOS):
        not_recorded(axis, title, unit)
        return
    style(axis, title, unit)
    tops = []
    for index, scenario in enumerate(SCENARIOS):
        rows = ok(groups[scenario])
        queue = avg(rows, "queue_sec")
        other = avg(rows, "other_request_sec")
        if queue is None or other is None:
            continue
        axis.bar(index, queue, color=QUEUE_COLORS[0], width=0.64)
        axis.bar(index, other, bottom=queue, color=QUEUE_COLORS[1], width=0.64)
        axis.text(index, queue / 2, f"{queue:.2f}", ha="center", va="center",
                  color="white", fontsize=8)
        values = [r["request_latency_sec"] for r in rows
                  if r["request_latency_sec"] is not None]
        dots(axis, index, values)
        tops.append((index, queue + other, max(values)))
    finish(axis, tops, fmt=lambda v: f"{v:.2f}", headroom=1.35)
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


def count_text(value, noun):
    return f"{noun} not recorded" if value is None else f"{value:g} {noun}"


def draw(run_dirs, name, gpu, out):
    data = load(run_dirs)
    groups, claims, config = data["groups"], data["claims"], data["config"]
    out.mkdir(parents=True, exist_ok=True)
    model = config["model"].split("/")[-1]
    trials = {s: len(ok(groups[s])) for s in SCENARIOS}
    n = min(trials.values())
    provider = PROVIDERS.get(data["provider"], data["provider"] or "vllm_bench")
    header = f"KALYPSO / {provider.split()[0].upper()} {gpu.upper()} / FEVER"
    subtitle = (f"FEVER: {claims:,} claims, full 5.4M-document ColBERT index "
                f"| {model}")
    layout = data["layouts"]["round_robin"]
    count = len(layout["memory_mib"])
    setup = None
    for short in (False, True):
        cell = describe(layout, short)
        if cell:
            cell = f"{count or ''}x {gpu}, {cell}".removeprefix("x ")
        else:
            # Runs from before layout.json: the paper's one-GPU-per-engine cell.
            cell = f"{count or 3} reserved {gpu} GPUs"
        setup = f"{provider}: {cell} | {n} trials per policy"
        # The full GPU lists stay in analysis.json when they do not fit.
        if len(setup) <= 95:
            break

    latency = {s: avg(groups[s], "latency_sec") for s in SCENARIOS}
    coordinators = SCENARIOS[1:]
    best = min(coordinators, key=latency.get)
    worst = max(coordinators, key=latency.get)
    spread = 100 * (latency[worst] - latency[best]) / latency[worst]
    speedup = latency["baseline"] / latency[best]
    headline1 = (f"{NAMES[best]}: {speedup:.2f}x vs baseline | "
                 f"coordinators within {spread:.1f}% of each other")

    rows_kept = [r["output_rows"] for s in SCENARIOS for r in ok(groups[s])]
    failed = (None if all(r["tasks_failed"] is None
                          for s in SCENARIOS for r in groups[s])
              else sum(r["tasks_failed"] or 0
                       for s in SCENARIOS for r in groups[s]))
    preempted = (None if all(r["preemptions"] is None
                             for s in SCENARIOS for r in groups[s])
                 else sum(r["preemptions"] or 0
                          for s in SCENARIOS for r in groups[s]))
    headline2 = (f"Same {claims:,} claims | {min(rows_kept)}-{max(rows_kept)} "
                 f"rows kept | {count_text(failed, 'failed tasks')} | "
                 f"{count_text(preempted, 'preemptions')}")

    engines = {s: max(r["engine_count"] for r in groups[s]) for s in SCENARIOS}
    coordinator_engines = sorted({engines[s] for s in coordinators})
    engine_note = (f"Baseline uses {engines['baseline']} LLM engine"
                   f"{'s' * (engines['baseline'] > 1)}; other policies use "
                   + "/".join(map(str, coordinator_engines)) + ".")
    baseline_cell = describe(data["layouts"]["baseline"], short=True)
    if baseline_cell:
        engine_note += f" Baseline: {baseline_cell}."
    memory_note = None
    if len(data["memory_mib"]) > 1:
        sizes = " / ".join(f"{m / 1024:.0f}" for m in sorted(data["memory_mib"]))
        memory_note = (f"WARNING: trials ran on mixed GPU memory sizes "
                       f"({sizes} GiB); see analysis.json.")

    pdf_path = out / f"fever_{name}.pdf"
    with PdfPages(pdf_path) as pdf:
        notes = [
            "Latency covers the complete semantic query; the request rate "
            "uses benchmark runtime. Prefix caching on; no cascade.",
            "Request means are weighted by request counts; cache rates are "
            "weighted by queried tokens.",
            f"Bars: mean of n = {n} trials; dots: individual trials. "
            + engine_note,
            "Input processing rate counts claims, not useful output. Each "
            "claim makes 2 LLM calls (map, filter).",
        ]
        if memory_note:
            notes.append(memory_note)
        figure, axes = page(header, 1, "Coordinator performance", subtitle,
                            setup, headline1, notes)
        bars(axes[0], groups, "latency_sec", "(a) Complete-query latency",
             "Seconds", lambda v: f"{v:.1f}")
        hit_rates = [r["cache_hit_pct"] for s in SCENARIOS
                     for r in ok(groups[s]) if r["cache_hit_pct"] is not None]
        bars(axes[1], groups, "cache_hit_pct", "(b) Prefix-cache hit rate",
             "Percent of queried tokens", lambda v: f"{v:.2f}",
             ceiling=max(25, max(hit_rates, default=0) * 1.4))
        bars(axes[2], groups, "claims_per_sec", "(c) Input processing rate",
             "Claims per query-second", lambda v: f"{v:.2f}")
        bars(axes[3], groups, "requests_per_sec",
             "(d) Internal LLM request rate", "Requests per benchmark-second",
             lambda v: f"{v:.2f}")
        queue_split(axes[4], groups)
        bars(axes[5], groups, "ttft_sec", "(f) Mean time to first token",
             "Seconds per request", lambda v: f"{v:.2f}")
        pdf.savefig(figure)
        figure.savefig(out / f"fever_{name}_performance.png", dpi=200)
        plt.close(figure)

        sources = ", ".join(sorted({p.parent.name + "/" + p.name
                                    for p in data["origin"].values()}))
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
                f"Source: {sources}; values in analysis.json.",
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
        retries = [r["task_retries"] for s in SCENARIOS for r in ok(groups[s])
                   if r["task_retries"] is not None]
        bars(axes[3], groups, "task_retries", "(d) Kalypso task retries",
             "Retries", lambda v: f"{v:.1f}".removesuffix(".0"),
             ceiling=max(5, max(retries, default=0) * 1.3))
        bars(axes[4], groups, "generation_tokens",
             "(e) Generated-token volume", "Thousands of tokens",
             lambda v: f"{v:.2f}", 1e3)
        bars(axes[5], groups, "output_rows", "(f) Rows kept by the filter",
             f"Claims out of {claims:,}", lambda v: f"{v:.1f}")
        pdf.savefig(figure)
        figure.savefig(out / f"fever_{name}_validity.png", dpi=200)
        plt.close(figure)

    analysis = {
        "name": name,
        "gpu": gpu,
        "provider": data["provider"],
        "claims": claims,
        "global_args": config,
        "sources": {s: str(p) for s, p in data["origin"].items()},
        "layouts": data["layouts"],
        "gpu_memory_mib": sorted(data["memory_mib"]),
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


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("results", nargs="?",
                        help="results dir holding unity_<label>/")
    parser.add_argument("labels", nargs="*", default=None,
                        help="Unity labels (default: l40s)")
    parser.add_argument("--runs", nargs="+", type=Path,
                        help="vllm_bench run directories to combine")
    parser.add_argument("--name", help="figure name (default: run dir name)")
    parser.add_argument("--gpu", help="GPU name (default: from config.yaml)")
    parser.add_argument("--out", type=Path, help="output directory")
    args = parser.parse_args()

    if args.runs:
        if args.results:
            parser.error("pass either --runs or a results dir, not both")
        first = args.runs[0]
        name = args.name or first.parent.name.removeprefix("modal-")
        gpu = (args.gpu or modal_gpu(first)
               or parser.error("--gpu is required: no gpu in config.yaml"))
        print(draw(args.runs, name, gpu, args.out or first / "paper_figures"))
        return
    if not args.results:
        parser.error("pass a results dir or --runs")
    # The report uses the L40S cell for now; pass a100-40g to draw it too.
    for label in args.labels or ["l40s"]:
        combined = Path(args.results) / f"unity_{label}"
        gpu = args.gpu or GPU_NAMES.get(label.split("_")[0], label)
        print(draw([combined], label, gpu, args.out or combined / "paper_figures"))


if __name__ == "__main__":
    main()
