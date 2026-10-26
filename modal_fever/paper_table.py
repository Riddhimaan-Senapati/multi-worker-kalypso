# SPDX-License-Identifier: Apache-2.0
"""Build the full-FEVER paper tables from recorded CLI runs.

Reads the newest run directory of each matrix config, requires the requested
number of repeats per scenario, and prints Markdown. Nothing here starts a
provider or contacts an engine.
"""

import argparse
import json
import statistics
from pathlib import Path

CELLS = [
    ("modal_full_fever_single_a100", "1 GPU shared", "A100-40GB"),
    ("modal_full_fever_single", "1 GPU shared", "L40S"),
    ("modal_full_fever_baseline", "2 GPU", "A100-40GB"),
    ("modal_full_fever_baseline_l40s", "2 GPU", "L40S"),
    ("modal_full_fever", "3 GPU", "A100-40GB"),
    ("modal_full_fever_l40s", "3 GPU", "L40S"),
]
SCENARIOS = ["baseline", "round_robin", "affinity_hash", "cost_aware"]
# Display name -> leading metric for average and spread.
METRICS = {
    "latency": "latency_sec",
    "prompt tokens/s": "prompt_tokens_per_sec",
    "generation tokens/s": "generation_tokens_per_sec",
    "leader cache hit": "cache_hit_rate",
    "kalypso queue wait": "kalypso_task_queue_wait_mean_sec",
}


def results_directory(results_root, config):
    """CLI result directories are `<provider>-<config>`, as in modal-full_fever."""
    provider, _, name = config.partition("_")
    return results_root / f"{provider}-{name}"


def newest_run(results_root, config):
    """Return the highest runNNN directory holding at least one trial result."""
    found = []
    for path in results_directory(results_root, config).glob("run*"):
        if any(path.glob("data/*/*/run_*/result.json")):
            found.append(path)
    return max(found, key=lambda p: int(p.name.removeprefix("run"))) if found else None


def load_trials(run_directory):
    """Read every trial result in a run directory, sorted by scenario and repeat."""
    trials = []
    for path in run_directory.glob("data/*/*/run_*/result.json"):
        payload = json.loads(path.read_text())
        leader = next(
            (e for e in payload.get("engines") or [] if e["engine"] == "leader-1"), {}
        )
        trials.append(
            {
                "benchmark": payload["benchmark"],
                "scenario": payload["scenario"],
                "repeat": payload["repeat"],
                "status": payload["status"],
                "rows": payload.get("output_rows"),
                # Latency is the whole-request time; the rest come from the leader.
                "latency_sec": payload.get("latency_sec"),
                **{
                    key: leader.get(key)
                    for key in METRICS.values()
                    if key != "latency_sec"
                },
            }
        )
    return sorted(trials, key=lambda t: (t["scenario"], t["repeat"]))


def summarise(trials):
    """Mean and sample deviation per metric, ignoring trials that did not pass."""
    passed = [t for t in trials if t["status"] == "ok"]
    summary = {"n": len(passed), "attempted": len(trials), "rows": None}
    for label, key in METRICS.items():
        values = [t[key] for t in passed if isinstance(t[key], (int, float))]
        summary[label] = (
            (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0)
            if values
            else None
        )
    rows = [t["rows"] for t in passed if t["rows"] is not None]
    if rows:
        summary["rows"] = (statistics.mean(rows), min(rows), max(rows))
    return summary


def by_scenario(trials):
    grouped = {}
    for trial in trials:
        grouped.setdefault(trial["scenario"], []).append(trial)
    return {name: summarise(items) for name, items in grouped.items()}


def collect(results_root):
    """Return {config: {"layout", "gpu", "run", "summary"}} for cells with trials."""
    collected = {}
    for config, layout, gpu in CELLS:
        run = newest_run(results_root, config)
        if run is None:
            continue
        summary = by_scenario(load_trials(run))
        collected[config] = {
            "layout": layout,
            "gpu": gpu,
            "run": run.name,
            "summary": summary,
        }
    return collected


def pair(value):
    if value is None:
        return "n/a"
    mean, spread = value
    return f"{mean:.1f} ± {spread:.1f}"


def table_layout(collected, repeats):
    lines = [
        "| Layout | GPU | Latency (s) | Rows | Leader cache hit | Kalypso queue wait (s) | n |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for config, layout, gpu in CELLS:
        cell = collected.get(config)
        summary = (cell or {}).get("summary", {}).get("baseline")
        if not summary:
            lines.append(f"| {layout} | {gpu} | no baseline trial | | | | |")
            continue
        rows = summary["rows"]
        row_text = f"{rows[0]:.0f} ({rows[1]:.0f} to {rows[2]:.0f})" if rows else "n/a"
        hit = summary["leader cache hit"]
        hit_text = f"{100 * hit[0]:.1f} %" if hit else "n/a"
        lines.append(
            f"| {layout} | {gpu} | {pair(summary['latency'])} | {row_text} | "
            f"{hit_text} | {pair(summary['kalypso queue wait'])} | "
            f"{summary['n']}/{repeats} |"
        )
    return "\n".join(lines)


def table_coordinators(collected, repeats):
    lines = [
        "| Scenario | A100-40GB:3 (s) | L40S:3 (s) | Speedup A / L | n A / L |",
        "| --- | --- | --- | --- | --- |",
    ]
    a100 = collected.get("modal_full_fever", {}).get("summary", {})
    l40s = collected.get("modal_full_fever_l40s", {}).get("summary", {})
    for scenario in SCENARIOS:
        a, l = a100.get(scenario), l40s.get(scenario)
        a_lat = a["latency"][0] if a and a["latency"] else None
        l_lat = l["latency"][0] if l and l["latency"] else None
        a_base = a100.get("baseline", {}).get("latency")
        l_base = l40s.get("baseline", {}).get("latency")
        speedup = (
            f"{a_base[0] / a_lat:.2f} / {l_base[0] / l_lat:.2f}"
            if a_lat and l_lat and a_base and l_base
            else "n/a"
        )
        counts = f"{a['n'] if a else 0} / {l['n'] if l else 0}"
        lines.append(
            f"| {scenario} | {pair(a['latency']) if a else 'n/a'} | "
            f"{pair(l['latency']) if l else 'n/a'} | {speedup} | {counts} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="results", type=Path)
    parser.add_argument("--repeats", default=3, type=int)
    arguments = parser.parse_args()

    collected = collect(arguments.root)
    print("## Layout matrix\n")
    print(table_layout(collected, arguments.repeats))
    print("\n## Coordinators\n")
    print(table_coordinators(collected, arguments.repeats))
    print("\nRuns read:")
    for config, _, _ in CELLS:
        cell = collected.get(config)
        print(f"- {config}: {cell['run'] if cell else 'missing'}")


if __name__ == "__main__":
    main()
