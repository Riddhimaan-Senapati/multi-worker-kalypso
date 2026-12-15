#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""File one scenario's repeats into the GPU class's combined result directory.

`vllm_bench run_only` writes every call to a fresh
results/external-<config>/runNNN/ holding one trial, so a matrix of five
scenarios x three repeats ends up in fifteen directories that no report can
compare. run_scenario.sh calls this after its repeats, and the trials land in
one vllm_bench run directory per GPU class:

    results/unity_<class>/
        run.json          every trial, in scenario order
        config.yaml       the leader config of the last scenario filed
        sources.json      which runNNN each trial was copied from
        data/fever_no_cascade_model/<scenario>/run_<repeat>/

Filing a scenario again replaces its trials, so a rerun never mixes with the
old one. `vllm_bench report results/unity_<class>` then compares all scenarios.
The runNNN directories stay where they are.

    collect_results.py <results dir> <class> <scenario> <runNNN dir>...

To backfill a class from the per-scenario directories already on disk, taking
the last three complete runs of each scenario:

    collect_results.py <results dir> <class> --all

<class> is the label run_scenario.sh files under: the GPU class, then the
model tag for a non-default MODEL (l40s_qwen2_5-14b-instruct). --all finds the
runs by config name, which carries the model but not the WORKERS/LEADER
layout, so it cannot backfill a layout-tagged label: runs of every layout share
one external-<config> directory. File those per job instead.
"""

import fcntl
import json
import re
import shutil
import sys
from pathlib import Path

BENCHMARK = "fever_no_cascade_model"
ORDER = ["baseline", "round_robin", "affinity_hash", "cost_aware", "lmetric"]
REPEATS = 3


def trial_dir(run: Path, scenario: str) -> Path:
    return run / "data" / BENCHMARK / scenario / "run_1"


def file_scenario(target: Path, scenario: str, runs: list[Path]) -> None:
    for run in runs:
        if not (trial_dir(run, scenario) / "result.json").is_file():
            raise SystemExit(f"missing result.json for {scenario} in {run}")
    scenario_dir = target / "data" / BENCHMARK / scenario
    shutil.rmtree(scenario_dir, ignore_errors=True)
    sources_path = target / "sources.json"
    sources = (json.loads(sources_path.read_text())
               if sources_path.exists() else {})
    sources[scenario] = {}
    for repeat, run in enumerate(runs, 1):
        dest = scenario_dir / f"run_{repeat}"
        shutil.copytree(trial_dir(run, scenario), dest)
        result = json.loads((dest / "result.json").read_text())
        result["repeat"] = repeat
        (dest / "result.json").write_text(json.dumps(result, indent=2))
        sources[scenario][str(repeat)] = str(run)
    sources_path.write_text(json.dumps(sources, indent=2))
    shutil.copy(runs[-1] / "config.yaml", target / "config.yaml")

    manifest = json.loads((runs[-1] / "run.json").read_text())
    present = [p.name for p in (target / "data" / BENCHMARK).iterdir()
               if p.is_dir()]
    present.sort(key=lambda s: (ORDER.index(s) if s in ORDER else len(ORDER),
                                s))
    manifest["trials"] = [
        {"benchmark": BENCHMARK, "scenario": s, "repeat": int(m[1])}
        for s in present
        for m in sorted(
            (re.fullmatch(r"run_(\d+)", p.name)
             for p in (target / "data" / BENCHMARK / s).iterdir()),
            key=lambda m: int(m[1]) if m else 0)
        if m
    ]
    (target / "run.json").write_text(json.dumps(manifest, indent=2))


def main(argv: list[str]) -> None:
    if len(argv) < 4:
        raise SystemExit(__doc__)
    results, gpu_class = Path(argv[1]), argv[2]
    target = results / f"unity_{gpu_class}"
    target.mkdir(parents=True, exist_ok=True)
    if argv[3] == "--all":
        jobs = []
        for scenario in ORDER:
            parent = results / f"external-slurm_full_{scenario}_{gpu_class}"
            # A lost job leaves a runNNN without result.json, and a rerun adds
            # newer ones, so keep the last REPEATS complete runs.
            runs = [r for r in sorted(parent.glob("run[0-9][0-9][0-9]"))
                    if (trial_dir(r, scenario) / "result.json").is_file()]
            if runs:
                jobs.append((scenario, runs[-REPEATS:]))
        if not jobs:
            raise SystemExit(
                f"no external-slurm_full_<scenario>_{gpu_class}/ runs in "
                f"{results}; --all takes a GPU class with an optional model "
                "tag, not a layout tag")
    else:
        jobs = [(argv[3], [Path(p) for p in argv[4:]])]
    # Five scenario jobs of one class can finish at the same moment.
    with open(target / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for scenario, runs in jobs:
            if not runs:
                raise SystemExit(f"no runs given for {scenario}")
            file_scenario(target, scenario, runs)
            print(f"{scenario}: {len(runs)} trials -> {target}")


if __name__ == "__main__":
    main(sys.argv)
