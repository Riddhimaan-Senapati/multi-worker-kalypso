"""Read the single YAML configuration; command-line overrides are unnecessary."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "tools/bench_v2/config.yaml"
COORDINATORS = {"single_worker", "round_robin", "affinity_hash", "cost_aware"}
CLIENTS = {
    "biodex": "client_biodex_map_icp.py",
    "medec": "client_medec_filter_map_map.py",
}


def is_valid_coordinators(names):
    # It is a list.
    if not isinstance(names, list):
        return False

    # The list is not empty.
    if not names:
        return False

    for name in names:
        # Each name is a string.
        if not isinstance(name, str):
            return False

        # Each name is present in COORDINATORS.
        if name not in COORDINATORS:
            return False

    # There are no repeated names: a set removes duplicates.
    return len(names) == len(set(names))


def load_config(path=CONFIG_PATH):
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a mapping")
    required = {
        "provider",
        "benchmark",
        "model",
        "model_args",
        "coordinators",
        "runs",
        "dataset_percentage",
        "startup_timeout",
        "benchmark_timeout",
        "sample_interval",
    }
    if set(config) - required - {"dataset", "provider", "modal"} or required - set(
        config
    ):
        raise ValueError(f"Use these configuration keys: {sorted(required)}")
    if config["provider"] != "local":
        raise ValueError("provider must be local")
    if config["benchmark"] not in CLIENTS:
        raise ValueError("benchmark must be biodex or medec")
    if not isinstance(config["model"], str) or not config["model"].strip():
        raise ValueError("model must be a nonempty model ID")
    if not isinstance(config["model_args"], dict):
        raise ValueError("model_args must be a mapping of vLLM settings")
    names = config["coordinators"]
    if not is_valid_coordinators(names):
        raise ValueError(
            f"coordinators must be a unique list from {sorted(COORDINATORS)}"
        )
    for key in ["runs", "startup_timeout", "benchmark_timeout", "sample_interval"]:
        if type(config[key]) not in (int, float) or not 0 < config[key] < float("inf"):
            raise ValueError(f"{key} must be positive and finite")
    if type(config["runs"]) is not int:
        raise ValueError("runs must be an integer")
    fraction = config["dataset_percentage"]
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("dataset_percentage must be greater than 0 and at most 1")
    provider = config.get("provider", "local")
    if provider not in {"local", "modal"}:
        raise ValueError("provider must be local or modal")
    if provider == "modal":
        settings = config.get("modal", {})
        if not isinstance(settings, dict):
            raise ValueError("modal must be a mapping")
        for key in ["image", "gpu", "results_volume", "cache_volume"]:
            if not isinstance(settings.get(key), str) or not settings[key].strip():
                raise ValueError(f"modal.{key} must be a nonempty string")
        timeout = settings.get("timeout")
        if type(timeout) is not int or not 1 <= timeout <= 86400:
            raise ValueError(
                "modal.timeout must be an integer between 1 and 86400 seconds"
            )
        if timeout < config["startup_timeout"] + config["benchmark_timeout"] + 60:
            raise ValueError("modal.timeout must allow startup, benchmark, and cleanup")
        reference = settings.get("download_run")
        if reference is not None and (
            not isinstance(reference, str)
            or not reference
            or any(
                c
                not in (
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                )
                for c in reference
            )
        ):
            raise ValueError("modal.download_run must be a run ID or null")
    return config
