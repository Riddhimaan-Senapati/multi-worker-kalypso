"""Generate one combined report from independent Modal trial measurements."""

import json

from .gpu import report_gpu
from .layout import data_path
from .runtime import report, save_results
from .scheduler import report_scheduler
from .workers import report_workers


def aggregate_trials(root):
    manifest_path = root / "data/run.json"
    if not manifest_path.exists():
        manifest_path = root / "run.json"  # Older downloaded runs.
    manifest = json.loads(manifest_path.read_text())
    records, configs, missing = [], [], []
    successes, trial_models = {}, {}
    for trial in manifest["trials"]:
        name, repeat = trial["coordinator"], trial["repeat"]
        folder = root / "data" / trial["path"]
        config_path = folder / "config.json"
        if not config_path.exists():
            sources = sorted((root / trial["path"]).glob("result-*/config.json"))
            if not sources:
                missing.append(trial["path"])
                continue
            config_path = sources[0]
            folder = config_path.parent / name
        config = json.loads(config_path.read_text())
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
        data_path(root, "config.json").write_text(json.dumps(config, indent=2))
        runtimes = {}
        for name, values in successes.items():
            values.sort()
            ids, times, rows = map(list, zip(*values))
            runtimes[name] = times
            folder = data_path(root, f"coordinators/{name}/result.json").parent
            save_results(folder, times, rows, ids)
        report(root, runtimes, config["model"], benchmark=manifest["benchmark"])
    report_workers(root, records, benchmark=manifest["benchmark"])
    report_scheduler(root, records)
    report_gpu(root, records)
    data_path(root, "missing_trials.json").write_text(json.dumps(missing, indent=2))
    print(f"Report images: {root / 'images'}", flush=True)
    return root
