# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run vllm_bench scenarios on Modal, rerunning those Modal had no GPUs for.

Modal answers "Insufficient capacity to create sandbox." when a GPU type is
scarce (L40S:4 often is). Those failures are not billed. This wrapper runs
`vllm_bench run_scenarios`, reads each trial's result.json from the run
directories it created, and after a cool-down reruns only the scenarios whose
trials failed for capacity. It stops when every trial is ok, on any other
failure, or after --max-retries.

Every launch writes its own runNNN directory; combine them afterwards with
tools/merge_modal_runs.py. Run it from WSL, Linux or macOS (see AGENTS.md):

    python tools/modal_capacity_retry.py --config modal_7b --benchmark medec \
        --scenarios baseline round_robin affinity_hash cost_aware lmetric

It prints the merge command for the run directories it created at the end.
"""

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CAPACITY = "insufficient capacity"


def log(message):
    print(f"[capacity-retry {datetime.now():%H:%M:%S}] {message}", flush=True)


def config_value(config, key):
    """Read a top-level key from a .vllm_bench config, following `extends`."""
    configs = REPO / ".vllm_bench" / "configs"
    seen = set()
    name = config
    while name and name not in seen:
        seen.add(name)
        data = yaml.safe_load((configs / f"{name}.yaml").read_text()) or {}
        if key in data:
            return data[key]
        name = Path(data["extends"]).stem if data.get("extends") else None
    base = yaml.safe_load((configs / "base.yaml").read_text()) or {}
    return base.get(key)


def results_dir(config):
    provider = config_value(config, "provider") or "modal"
    return REPO / "results" / f"{provider}-{config_value(config, 'name')}"


def run_numbers(parent):
    if not parent.is_dir():
        return set()
    return {
        int(match[1])
        for path in parent.iterdir()
        if path.is_dir() and (match := re.fullmatch(r"run(\d+)", path.name))
    }


def trial_status(run, benchmark, scenario):
    """(status, error) per repeat of one scenario in one run directory."""
    out = {}
    root = run / "data" / benchmark / scenario
    for trial in sorted(root.glob("run_*")) if root.is_dir() else []:
        result = trial / "result.json"
        try:
            data = json.loads(result.read_text())
        except (OSError, ValueError):
            out[trial.name] = ("missing", "no readable result.json")
            continue
        out[trial.name] = (data.get("status"), data.get("error") or "")
    return out


def best_status(runs, benchmark, scenario):
    """Best status of each repeat across runs: ok wins, else the latest."""
    best = {}
    for run in runs:
        for repeat, status in trial_status(run, benchmark, scenario).items():
            if best.get(repeat, (None,))[0] != "ok":
                best[repeat] = status + (run.name,)
    return best


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--scenarios", nargs="+", required=True)
    parser.add_argument("--cooldown-min", type=float, default=20.0,
                        help="wait before each rerun (default 20)")
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--vllm-bench", default=shutil.which("vllm_bench"),
                        help="vllm_bench executable (default: on PATH)")
    args = parser.parse_args()
    if not args.vllm_bench:
        parser.error("vllm_bench not found; pass --vllm-bench")

    parent = results_dir(args.config)
    before = run_numbers(parent)
    pending = list(args.scenarios)
    for attempt in range(args.max_retries + 1):
        if attempt:
            log(f"retry {attempt}/{args.max_retries} for {pending} after "
                f"{args.cooldown_min:g} min cool-down")
            time.sleep(args.cooldown_min * 60)
        cmd = [args.vllm_bench, "run_scenarios", "--config", args.config,
               "--benchmark", args.benchmark, "--scenario", *pending]
        log("running: " + shlex.join(cmd))
        subprocess.run(cmd, cwd=REPO)

        runs = [parent / f"run{n:03d}"
                for n in sorted(run_numbers(parent) - before)]
        pending, hard = [], []
        for scenario in args.scenarios:
            best = best_status(runs, args.benchmark, scenario)
            log(f"  {scenario}: {best or 'no trials'}")
            failed = [s for s in best.values() if s[0] != "ok"]
            if best and not failed:
                continue
            pending.append(scenario)
            if not best or any(CAPACITY not in s[1].lower() for s in failed):
                hard.append(scenario)
        if not pending:
            log("DONE: every trial ok")
            break
        if hard:
            log(f"STOP: {hard} failed for a reason other than capacity")
            break
    else:
        log(f"GIVE UP after {args.max_retries} retries; pending {pending}")

    if runs:
        rel = [str(r.relative_to(REPO)) for r in runs]
        log("run directories: " + " ".join(rel))
        if len(runs) > 1 and not pending:
            log("merge with: python tools/merge_modal_runs.py " + " ".join(rel))
    return 0 if not pending else 2


if __name__ == "__main__":
    sys.exit(main())
