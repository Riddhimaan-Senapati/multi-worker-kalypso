#!/usr/bin/env python3
"""Measure three A40 batch configurations within a shared work budget.

Runs one GPU at a time; does not claim an optimum outside the measured grid.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import statistics
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [(64, 8192), (128, 16384), (256, 16384)]


def summarize_trial(report, seqs, tokens):
    rows = report["benchmarks"]
    complete = bool(rows) and all(row["status"] == "ok" for row in rows)
    return {
        "max_num_seqs": seqs, "max_num_batched_tokens": tokens,
        "complete": complete,
        "outputs": [row.get("num_output_rows") for row in rows],
        "first_seconds": rows[0].get("latency_sec") if complete else None,
        "cached_median_seconds": statistics.median(row["latency_sec"] for row in rows[1:])
        if complete and len(rows) > 1 else None,
    }


def select_candidate(trials):
    complete = [row for row in trials if row["complete"] and row["cached_median_seconds"] is not None]
    if not complete:
        return None
    # Output counts are only a minimum comparability check, not an accuracy test.
    reference = complete[0]["outputs"]
    comparable = [row for row in complete if row["outputs"] == reference]
    if len(comparable) < 2:
        return None
    return min(comparable, key=lambda row: row["cached_median_seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--benchmark", choices=("medec", "contract-nli", "biodex"), default="medec")
    parser.add_argument("--budget", type=float, default=1800, help="Shared work budget in seconds")
    parser.add_argument("--trial-timeout", type=float, default=900, help="Per request limit")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--estimate", action="store_true", help="Only print commands; no GPU or processes")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.repeats < 2 or any(not math.isfinite(x) or x <= 0 for x in (args.budget, args.trial_timeout)):
        parser.error("Use at least two repeats and positive finite time budgets")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.output_dir.resolve() / f"tune-a40-{stamp}"
    if not args.estimate:
        output.mkdir(parents=True)
    started = time.monotonic()
    trials = []
    interrupted = False
    try:
        for seqs, tokens in CANDIDATES:
            remaining = args.budget - (time.monotonic() - started)
            if remaining <= 0:
                break
            trial_dir = output / f"seq{seqs}-tokens{tokens}"
            command = [sys.executable, str(ROOT / "runpod.py"), "--profile", "a40-7b",
                       "--model", args.model, "--gpus", args.gpu, args.gpu,
                       "--scenarios", "single_gpu", "--benchmarks", args.benchmark,
                       "--max-num-seqs", str(seqs), "--max-num-batched-tokens", str(tokens),
                       "--repeats", str(args.repeats), "--total-timeout", str(remaining),
                       "--timeout", f"{args.benchmark}={args.trial_timeout}", "--output-dir", str(trial_dir)]
            if args.estimate:
                import shlex
                print(shlex.join(command))
                continue
            # Forward one termination signal ourselves. Sending SIGINT to the
            # foreground group and then TERM could interrupt the runner's cleanup.
            child = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
            try:
                code = child.wait()
            except KeyboardInterrupt:
                child.terminate()
                child.wait()  # Runner saves partial reports and stops its own groups.
                interrupted = True
                break
            reports = sorted(trial_dir.glob("runpod-*/report.json"))
            trial = summarize_trial(json.loads(reports[-1].read_text()), seqs, tokens) if reports else {
                "max_num_seqs": seqs, "max_num_batched_tokens": tokens, "complete": False}
            trial.update(exit_code=code, report=str(reports[-1]) if reports else None)
            trials.append(trial)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if not args.estimate:
            (output / "tuning.json").write_text(json.dumps({"model": args.model, "benchmark": args.benchmark,
                "memory_utilization": 0.95, "max_model_len": 32768,
                "elapsed_seconds": round(time.monotonic() - started, 3), "interrupted": interrupted,
                "trials": trials, "candidate": select_candidate(trials),
                "note": "Candidate only among tested configurations with matching output-count vectors; rank uses cached repeats. Validate accuracy and the target workload separately."}, indent=2) + "\n")
            print(f"Tuning results: {output}")
    return 130 if interrupted else 0 if args.estimate or select_candidate(trials) else 1


if __name__ == "__main__":
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    sys.exit(main())
