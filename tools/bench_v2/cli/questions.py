"""Interactive benchmark configuration using generic terminal inputs."""

import json

import yaml

from .constants import BENCHMARKS, COORDINATORS
from .inputs import prompt, select


def ask_questions(args):
    args.benchmark = select("Benchmark", args.benchmark, BENCHMARKS)
    args.model = prompt("Hugging Face model ID", args.model)
    args.model_args = prompt(
        "Model args (YAML/JSON mapping)",
        json.dumps(args.model_args),
        yaml.safe_load,
    )

    args.gpu = prompt(
        "GPU allocation per trial (blank uses provider default)", args.gpu
    )

    def runs(value):
        value = int(value)
        if value < 1:
            raise ValueError("must be a positive integer")
        return value

    args.runs = prompt("Repeats per coordinator", args.runs, runs)
    from_names = ", ".join(COORDINATORS)
    print(f"Available coordinators: {from_names}")

    def coordinators(value):
        names = (
            [name.strip() for name in value.split(",")]
            if value not in {"", "all"}
            else []
        )
        if len(names) != len(set(names)) or not set(names) <= set(COORDINATORS):
            raise ValueError("use unique coordinator names separated by commas")
        return ",".join(names)

    args.coordinators = prompt(
        "Coordinators (comma-separated names or all)",
        args.coordinators or "all",
        coordinators,
    )

    def percentage(value):
        value = float(value)
        if not 0 < value <= 1:
            raise ValueError("must be greater than 0 and at most 1")
        return value

    args.dataset_percentage = prompt(
        "Dataset fraction (0.1 = 10%, 1 = all)", args.dataset_percentage, percentage
    )

    def hours(value):
        value = int(value)
        if value < 1:
            raise ValueError("must be positive")
        return value

    args.timeout_hours = prompt("Trial timeout in hours", args.timeout_hours, hours)
