#!/usr/bin/env python3
"""Summarize a run_matrix.py results folder.

Writes summary.md, runs.csv, per_engine.csv and three charts (latency,
per-engine prompt tokens, prefix-cache hit rate) into the results folder.

    python tools/kalypso_bench/summarize.py results/contract-nli-mac/<timestamp>

Agreement compares each run's output with the first successful C0 (single
engine) run: the set of (contract, hypothesis) pairs judged entailed, and
the explanation text for pairs both runs kept. Decoding is greedy
(temperature 0), so routing should not change answers; small differences
can come from numeric effects of different batching.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

COUNTERS = {
    "requests": "vllm:request_success_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "cache_queries": "vllm:prefix_cache_queries_total",
    "cache_hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
}
LABEL = re.compile(r"LABEL_ID:\s*([\w-]+)")


def load_runs(root: Path) -> list[dict]:
    runs = []
    for run_json in sorted(root.glob("*/contract-nli-*/run.json")):
        run = json.loads(run_json.read_text())
        run["dir"] = run_json.parent
        runs.append(run)
    return runs


def engine_deltas(run: dict) -> list[dict]:
    before_path = run["dir"] / "metrics_before.json"
    after_path = run["dir"] / "metrics_after.json"
    if not (before_path.exists() and after_path.exists()):
        return []
    before = json.loads(before_path.read_text())
    after = json.loads(after_path.read_text())
    rows = []
    for index, port in enumerate(after):
        row = {"engine": "leader" if index == 0 else f"worker:{port}", "port": port}
        for key, metric in COUNTERS.items():
            row[key] = after[port].get(metric, 0.0) - before.get(port, {}).get(metric, 0.0)
        rows.append(row)
    return rows


def answers(run: dict) -> dict[tuple, str] | None:
    """Map (contract idx, hypothesis label) -> final explanation text."""
    path = run["dir"] / "response.json"
    if run.get("status") != "ok" or not path.exists():
        return None
    out = {}
    for row in json.loads(path.read_text()).get("results", []):
        match = LABEL.search(json.dumps(row.get("input_context")))
        label = match.group(1) if match else "?"
        value = row["outputs"][-1]["value"] if row.get("outputs") else ""
        out[(row.get("idx"), label)] = str(value).strip()
    return out


def agreement(reference: dict, other: dict) -> tuple[float, float | None]:
    ref_keys, keys = set(reference), set(other)
    union = ref_keys | keys
    pair_agreement = len(ref_keys & keys) / len(union) if union else 1.0
    common = ref_keys & keys
    text_match = (
        sum(reference[k] == other[k] for k in common) / len(common) if common else None
    )
    return pair_agreement, text_match


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(mean, std, digits=1, pct=False) -> str:
    if mean is None:
        return "n/a"
    scale, unit = (100, "%") if pct else (1, "")
    text = f"{mean * scale:.{digits}f}{unit}"
    return text if not std else f"{text} ± {std * scale:.{digits}f}{unit}"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = Path(sys.argv[1]).resolve()
    runs = load_runs(root)
    if not runs:
        print(f"No runs found under {root}")
        return 1
    config = json.loads((root / "config.json").read_text())

    reference = next(
        (r for r in runs if r["config"] == "C0" and answers(r) is not None), None
    )
    reference_answers = answers(reference) if reference else None

    run_rows, engine_rows = [], []
    for run in runs:
        engines = engine_deltas(run)
        for engine in engines:
            engine_rows.append({"config": run["config_name"], "repeat": run["repeat"], **engine})
        prompt = [e["prompt_tokens"] for e in engines]
        queries = sum(e["cache_queries"] for e in engines)
        hits = sum(e["cache_hits"] for e in engines)
        row = {
            "config": run["config_name"],
            "repeat": run["repeat"],
            "status": run["status"],
            "latency_sec": run.get("client_latency_sec"),
            "output_rows": run.get("num_output_rows"),
            "requests": sum(e["requests"] for e in engines),
            "prompt_tokens": sum(prompt),
            "cache_hit_rate": hits / queries if queries else None,
            "imbalance": (max(prompt) / statistics.mean(prompt))
            if len(prompt) > 1 and statistics.mean(prompt) else None,
            "preemptions": sum(e["preemptions"] for e in engines),
            "pair_agreement": None,
            "text_agreement": None,
            "error": run.get("error", ""),
        }
        own = answers(run)
        if reference_answers is not None and own is not None:
            row["pair_agreement"], row["text_agreement"] = agreement(reference_answers, own)
        run_rows.append(row)

    for name, rows in (("runs.csv", run_rows), ("per_engine.csv", engine_rows)):
        if rows:
            with (root / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    # Aggregate per configuration, in run order.
    order = list(dict.fromkeys(r["config"] for r in run_rows))
    groups = {name: [r for r in run_rows if r["config"] == name] for name in order}
    ok = {name: [r for r in rows if r["status"] == "ok"] for name, rows in groups.items()}
    baseline = mean_std([r["latency_sec"] for r in ok.get(order[0], [])])[0] \
        if order and order[0].startswith("C0") else None

    data = config["data"]
    lines = [
        "# Contract-NLI coordinator comparison",
        "",
        f"- Machine: {config['machine'].get('cpu')}, {config['machine'].get('cpu_count')} cores, "
        f"{config['machine'].get('memory_bytes', 0) / 2**30:.0f} GiB; "
        f"{config['args']['threads']} threads per engine",
        f"- Model: {config['model']}, max model length {config['args']['max_model_len']}",
        f"- Data: {data['source']}, {len(data['contracts'])} contracts × "
        f"{len(data['hypotheses'])} hypotheses",
        f"- Commit: {config['machine'].get('git_revision', '')[:7]} "
        f"({config['machine'].get('git_branch')})",
        "",
        "Values are mean ± standard deviation over successful repeats. Latency is "
        "client-side for the whole query. Imbalance is max ÷ mean prompt tokens "
        "across engines (1.00 = even). Agreement is against the first C0 run.",
        "",
        "| Config | Runs ok | Latency (s) | Speedup vs C0 | Cache hit rate | "
        "Imbalance | Preemptions | Output rows | Pair agreement | Text agreement |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in order:
        rows = ok[name]
        latency = mean_std([r["latency_sec"] for r in rows])
        speedup = f"{baseline / latency[0]:.2f}×" if baseline and latency[0] else "n/a"
        lines.append(
            f"| {name} | {len(rows)}/{len(groups[name])} | {fmt(*latency)} | {speedup} | "
            f"{fmt(*mean_std([r['cache_hit_rate'] for r in rows]), pct=True)} | "
            f"{fmt(*mean_std([r['imbalance'] for r in rows]), digits=2)} | "
            f"{fmt(*mean_std([r['preemptions'] for r in rows]), digits=0)} | "
            f"{fmt(*mean_std([r['output_rows'] for r in rows]), digits=1)} | "
            f"{fmt(*mean_std([r['pair_agreement'] for r in rows]), pct=True)} | "
            f"{fmt(*mean_std([r['text_agreement'] for r in rows]), pct=True)} |"
        )

    lines += ["", "## Work per engine (mean over successful repeats)", "",
              "Averaged by engine name. When the busiest engine changes between "
              "repeats (affinity_hash), this hides per-run skew; use the Imbalance "
              "column or the ranked engine-load chart for balance.", "",
              "| Config | Engine | Requests | Prompt tokens | Cached tokens | Generated tokens | Preemptions |",
              "|---|---|---|---|---|---|---|"]
    for name in order:
        repeats = {r["repeat"] for r in ok[name]}
        engines = [e for e in engine_rows if e["config"] == name and e["repeat"] in repeats]
        for engine in dict.fromkeys(e["engine"] for e in engines):
            sel = [e for e in engines if e["engine"] == engine]
            avg = {k: statistics.mean(e[k] for e in sel) for k in COUNTERS}
            lines.append(
                f"| {name} | {engine} | {avg['requests']:.0f} | {avg['prompt_tokens']:.0f} | "
                f"{avg['cache_hits']:.0f} | {avg['generation_tokens']:.0f} | {avg['preemptions']:.0f} |"
            )

    failures = [r for r in run_rows if r["status"] != "ok"]
    if failures:
        lines += ["", "## Failed runs", ""]
        lines += [f"- {r['config']} repeat {r['repeat']}: {r['error']}" for r in failures]
    if data.get("skipped_over_token_limit"):
        lines += ["", f"Contracts skipped as too long: {', '.join(data['skipped_over_token_limit'])}"]

    charts = make_charts(root, order, ok, engine_rows)
    if charts:
        lines += ["", "## Charts", ""] + [f"![{c}]({c})" for c in charts]

    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {root / 'summary.md'}")
    return 0


def make_charts(root: Path, order, ok, engine_rows) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping charts")
        return []

    labels = [name.split("_", 1)[1] if "_" in name else name for name in order]
    written = []

    def bar_chart(filename, key, ylabel, title, scale=1.0):
        stats = [mean_std([r[key] for r in ok[name]]) for name in order]
        means = [(m or 0) * scale for m, _ in stats]
        errors = [(s or 0) * scale for _, s in stats]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(labels, means, yerr=errors, capsize=4, color="#4C72B0")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(root / filename, dpi=150)
        plt.close(fig)
        written.append(filename)

    bar_chart("latency.png", "latency_sec", "seconds", "Query latency (lower is better)")
    bar_chart("cache_hit_rate.png", "cache_hit_rate", "% of prompt tokens",
              "Prefix-cache hit rate (higher is better)", scale=100)

    # Stacked prompt tokens per engine, ranked by load within each run before
    # averaging. Averaging by engine name would hide skew whenever the busiest
    # engine differs between repeats, as with affinity_hash, whose keys change
    # every run.
    ranked = {}
    for name in order:
        per_run = []
        for repeat in sorted({r["repeat"] for r in ok[name]}):
            loads = sorted((e["prompt_tokens"] for e in engine_rows
                            if e["config"] == name and e["repeat"] == repeat), reverse=True)
            per_run.append(loads)
        ranked[name] = per_run
    max_engines = max((len(l) for runs in ranked.values() for l in runs), default=0)
    rank_names = ["busiest", "2nd busiest", "3rd busiest", "4th busiest"]
    fig, ax = plt.subplots(figsize=(9.5, 4))
    bottom = [0.0] * len(order)
    for rank in range(max_engines):
        heights = []
        for name in order:
            values = [loads[rank] for loads in ranked[name] if len(loads) > rank]
            heights.append(statistics.mean(values) if values else 0.0)
        label = "least busy" if rank == max_engines - 1 and rank else rank_names[rank]
        ax.bar(labels, heights, bottom=bottom, label=label)
        bottom = [b + h for b, h in zip(bottom, heights)]
    ax.set_ylabel("prompt tokens processed")
    ax.set_title("Work per engine, ranked by load within each run\n(equal segments = balanced)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(root / "engine_load.png", dpi=150)
    plt.close(fig)
    written.append("engine_load.png")
    return written


if __name__ == "__main__":
    sys.exit(main())
