# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Merge vllm_bench run directories that together make one run.

When Modal lacks capacity, one matrix ends up split across several launches
(see tools/modal_capacity_retry.py), each with its own runNNN directory. This
copies the best trial for each (benchmark, scenario, repeat) into one
directory: the latest `ok` trial, else the latest one. It refuses to merge
runs whose image or CLI version differ, or whose project snapshots differ in
anything but documentation (DOC_SUFFIXES), since then the trials did not run
the same code; --allow-project-diff overrides the snapshot check.

    python tools/merge_modal_runs.py results/modal-compare_coordinators/run006 \
        results/modal-compare_coordinators/run007

The output, merged_run006_run007 next to the inputs unless --output is
given, holds config.yaml (from the run whose config lists the most
scenarios), project.zip, run.json, data/, MERGED.md naming each trial's
source, and reports regenerated with `vllm_bench report`.
"""

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SAME = ("schema_version", "cli_version", "provider", "image")
DOC_SUFFIXES = (".md", ".pdf", ".txt")


def snapshot_diff(a, b):
    """Paths whose contents differ between two runs' project.zip files."""
    def crcs(run):
        with zipfile.ZipFile(run / "project.zip") as bundle:
            return {i.filename: i.CRC for i in bundle.infolist()
                    if not i.is_dir()}
    left, right = crcs(a), crcs(b)
    return sorted(p for p in left.keys() | right.keys()
                  if left.get(p) != right.get(p))


def load_run(run):
    data = json.loads((run / "run.json").read_text())
    sha = run / "project.sha256"
    data["_project"] = sha.read_text().split()[0] if sha.exists() else None
    return data


def trial_dir(run, trial):
    return (run / "data" / trial["benchmark"] / trial["scenario"]
            / f"run_{trial['repeat']}")


def trial_status(path):
    try:
        return json.loads((path / "result.json").read_text()).get("status")
    except (OSError, ValueError):
        return None


def scenario_count(run):
    config = yaml.safe_load((run / "config.yaml").read_text()) or {}
    return sum(len(b.get("scenarios", []))
               for b in (config.get("benchmarks") or {}).values())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path,
                        help="run directories, oldest first")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-report", action="store_true",
                        help="skip `vllm_bench report`")
    parser.add_argument("--vllm-bench", default=shutil.which("vllm_bench"))
    parser.add_argument("--allow-project-diff", action="store_true",
                        help="merge even if the snapshots differ in code")
    args = parser.parse_args()

    runs = [r.resolve() for r in args.runs]
    if len(runs) < 2:
        parser.error("give at least two run directories")
    meta = {run: load_run(run) for run in runs}
    first = meta[runs[0]]
    diffs = {}
    for run in runs[1:]:
        for key in SAME:
            if meta[run].get(key) != first.get(key):
                sys.exit(f"{run.name} differs from {runs[0].name} in {key}: "
                         f"{meta[run].get(key)!r} != {first.get(key)!r}")
        if meta[run]["_project"] == first["_project"]:
            continue
        changed = snapshot_diff(runs[0], run)
        code = [p for p in changed if not p.endswith(DOC_SUFFIXES)]
        if code and not args.allow_project_diff:
            sys.exit(f"{run.name}'s project snapshot differs from "
                     f"{runs[0].name}'s in code: {code}")
        if changed:
            diffs[run.name] = changed
            print(f"note: {run.name} snapshot differs in {changed}")

    output = (args.output or runs[0].parent / (
        "merged_" + "_".join(r.name for r in runs))).resolve()
    if output.exists():
        sys.exit(f"{output} already exists")

    # Trial order: as the fullest config lists them, then any others.
    config_run = max(runs, key=scenario_count)
    order = []
    for run in [config_run, *runs]:
        for trial in meta[run]["trials"]:
            key = (trial["benchmark"], trial["scenario"], trial["repeat"])
            if key not in order:
                order.append(key)

    chosen = {}
    for key in order:
        trial = dict(zip(("benchmark", "scenario", "repeat"), key))
        found = [(run, trial_status(trial_dir(run, trial))) for run in runs
                 if trial_dir(run, trial).is_dir()]
        ok = [run for run, status in found if status == "ok"]
        if ok or found:
            chosen[key] = (ok or [run for run, _ in found])[-1]

    output.mkdir(parents=True)
    shutil.copy2(config_run / "config.yaml", output / "config.yaml")
    for name in ("project.zip", "project.sha256"):
        if (runs[0] / name).exists():
            shutil.copy2(runs[0] / name, output / name)
    for key, run in chosen.items():
        trial = dict(zip(("benchmark", "scenario", "repeat"), key))
        shutil.copytree(trial_dir(run, trial), trial_dir(output, trial))

    run_json = {k: first[k] for k in SAME if k in first}
    run_json["trials"] = [
        dict(zip(("benchmark", "scenario", "repeat"), key)) for key in chosen
    ]
    (output / "run.json").write_text(json.dumps(run_json, indent=2) + "\n")

    lines = [f"# {output.name}", "",
             f"One run merged from {len(runs)} launches of the same code "
             f"({runs[0].name} snapshot sha256 {(first['_project'] or 'none')[:8]}...), "
             f"image and CLI {first.get('cli_version')}. config.yaml is "
             f"{config_run.name}'s. Trial data is copied unchanged.",
             *([""] + [f"Snapshot differences from {runs[0].name}: {name} "
                       f"changed {', '.join(paths)}."
                       for name, paths in diffs.items()]
               if diffs else []),
             "",
             "| benchmark | scenario | repeat | status | source |",
             "|---|---|---|---|---|"]
    for key in order:
        run = chosen.get(key)
        status = (trial_status(trial_dir(run, dict(zip(
            ("benchmark", "scenario", "repeat"), key)))) if run else "missing")
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {status} | "
                     f"{run.name if run else '-'} |")
    (output / "MERGED.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {output}")

    if args.no_report:
        return 0
    if not args.vllm_bench:
        print("vllm_bench not found; run `vllm_bench report` yourself")
        return 0
    return subprocess.run([args.vllm_bench, "report", str(output)],
                          cwd=REPO).returncode


if __name__ == "__main__":
    sys.exit(main())
