"""Read the public result contract. Reports never import runner internals."""

import json
from dataclasses import dataclass
from pathlib import Path

from ..contracts import Trial, TrialResult


@dataclass
class ReportData:
    root: Path
    output: Path
    records: list[dict]

    def directory(self, record):
        if (self.root / "result.json").exists():
            return self.root
        return self.root / record["coordinator"] / f"run_{record['repeat']}"


def load_data(result_dir):
    root = Path(result_dir)
    records = []
    if (root / "run.json").exists():
        manifest = json.loads((root / "run.json").read_text())
        for item in manifest["trials"]:
            trial = Trial.model_validate(item)
            path = root / trial.directory / "result.json"
            result = (
                TrialResult.model_validate_json(path.read_text())
                if path.exists()
                else TrialResult(
                    benchmark=manifest["benchmark"],
                    **trial.model_dump(),
                    error="No runner result; see runner.log",
                )
            )
            records.append(result.model_dump())
    else:
        records.append(
            TrialResult.model_validate_json(
                (root / "result.json").read_text()
            ).model_dump()
        )
    output = root / "reports"
    output.mkdir(exist_ok=True)
    return ReportData(root, output, records)


def read_samples(path):
    if not path.exists():
        return []
    samples = []
    for line in path.read_text().splitlines():
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # Keep complete samples from interrupted runs.
    return samples


def engine_total(record, key):
    parts = [engine.get(key) for engine in record["engines"]]
    return sum(parts) if parts and all(part is not None for part in parts) else None
