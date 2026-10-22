"""Prepare numbered result directories, selected inputs, and source snapshots."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config_validation import BenchmarkConfig
from .contracts import Trial
from .project import create_project


@dataclass
class PreparedRun:
    config: BenchmarkConfig
    root: Path
    output: Path
    archive: Path
    trials: list[Trial]


def reserve_run(root, provider, benchmark):
    directory = root / "results" / provider
    directory.mkdir(parents=True, exist_ok=True)
    last_id = max(
        (
            int(match.group(1))
            for path in directory.iterdir()
            if path.is_dir() and (match := re.fullmatch(r"run(\d+)-.+", path.name))
        ),
        default=0,
    )
    output = directory / f"run{last_id + 1:03d}-{benchmark}"
    output.mkdir()
    return output


def prepare_run(config, root):
    root = root.resolve()
    output = reserve_run(root, config.provider, config.benchmark)
    archive, config = create_project(root, output, config)
    trials = [
        Trial(coordinator=name, repeat=repeat)
        for name in config.coordinators
        for repeat in range(1, config.runs + 1)
    ]
    manifest = {
        "schema_version": 1,
        "provider": config.provider,
        "benchmark": config.benchmark,
        "trials": [trial.model_dump() for trial in trials],
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2))
    return PreparedRun(config, root, output, archive, trials)
