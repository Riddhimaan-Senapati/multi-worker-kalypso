"""Combine independent Modal trials using their saved measurements."""

import json
import shutil

from .gpu import report_gpu
from .runtime import report, save_results
from .scheduler import report_scheduler
from .workers import report_workers


def aggregate_trials(root):
    """Merge independent trials into the same report layout as a local matrix."""
    manifest = json.loads((root / "run.json").read_text())
    output = root / "result-parallel"
    output.mkdir(exist_ok=True)
    records, configs, missing = [], [], []
    successes = {}
    trial_models = {}
    for trial in manifest["trials"]:
        name, repeat = trial["coordinator"], trial["repeat"]
        sources = sorted((root / trial["path"]).glob("result-*/config.json"))
        if not sources:
            missing.append(trial["path"])
            continue
        source = sources[0].parent
        config = json.loads(sources[0].read_text())
        # A dedicated baseline GPU uses the normal memory fraction, while a
        # user-requested shared GPU divides memory between the two engines.
        comparable_model = {
            key: value
            for key, value in config["model"].items()
            if key != "gpu_memory_utilization"
        }
        if configs and comparable_model != {
            key: value
            for key, value in configs[0]["model"].items()
            if key != "gpu_memory_utilization"
        }:
            raise ValueError(
                "Cannot combine trials with different model configurations"
            )
        trial_models[trial["path"]] = config["model"]
        configs.append(config)
        folder = output / name
        folder.mkdir(exist_ok=True)
        for path in (source / name).glob(f"run_{repeat}*"):
            target = folder / path.name
            if path.is_dir():
                shutil.copytree(path, target, dirs_exist_ok=True)
            else:
                shutil.copy2(path, target)
        metrics = folder / f"run_{repeat}_metrics.json"
        if not metrics.exists():
            missing.append(trial["path"])
            continue
        record = json.loads(metrics.read_text())
        records.append(record)
        if record["status"] == "ok":
            response = json.loads((folder / f"run_{repeat}.json").read_text())
            rows = sorted(
                json.dumps(row, sort_keys=True) for row in response["results"]
            )
            successes.setdefault(name, []).append((repeat, record["runtime_sec"], rows))
    if configs:
        config = {
            **configs[0],
            "runs": manifest["runs"],
            "coordinators": manifest["coordinators"].split(","),
            "execution": "parallel independent Modal trials",
            "trial_models": trial_models,
        }
        (output / "config.json").write_text(json.dumps(config, indent=2))
        runtimes = {}
        for name, values in successes.items():
            values.sort()
            ids, times, rows = map(list, zip(*values))
            runtimes[name] = times
            save_results(output / name, times, rows, ids)
        report(output, runtimes, config["model"], benchmark=manifest["benchmark"])
    report_workers(output, records, benchmark=manifest["benchmark"])
    report_scheduler(output, records)
    report_gpu(output, records)
    (output / "missing_trials.json").write_text(json.dumps(missing, indent=2))
    if missing:
        with (output / "summary.md").open("a") as summary:
            summary.write(
                f"\nTrials without final query measurements: {len(missing)}. "
                "See missing_trials.json and ../trials/ for startup logs.\n"
            )
    print(f"Combined summary: {output / 'summary.md'}", flush=True)
    return output
