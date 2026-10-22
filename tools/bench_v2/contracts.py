"""The environment and result formats shared by providers, runners, and reports."""

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .config_validation import Coordinator


class Trial(BaseModel):
    coordinator: Coordinator
    repeat: int = Field(gt=0)

    @property
    def directory(self):
        return Path(self.coordinator) / f"run_{self.repeat}"


class RunnerEnvironment(BaseModel):
    project_zip: Path
    output_dir: Path
    coordinator: Coordinator
    repeat: int = Field(gt=0)
    start_icp: bool

    @classmethod
    def read(cls):
        return cls(
            project_zip=os.environ["KALYPSO_PROJECT_ZIP"],
            output_dir=os.environ["KALYPSO_OUTPUT_DIR"],
            coordinator=os.environ["KALYPSO_COORDINATOR"],
            repeat=os.environ["KALYPSO_REPEAT"],
            start_icp=os.environ["START_ICP"],
        )

    def as_env(self):
        return {
            "KALYPSO_PROJECT_ZIP": str(self.project_zip),
            "KALYPSO_OUTPUT_DIR": str(self.output_dir),
            "KALYPSO_COORDINATOR": self.coordinator,
            "KALYPSO_REPEAT": str(self.repeat),
            "START_ICP": "1" if self.start_icp else "0",
        }


class TrialResult(BaseModel):
    schema_version: Literal[1] = 1
    benchmark: str
    coordinator: Coordinator
    repeat: int
    status: Literal["ok", "failed", "cancelled"] = "failed"
    runtime_sec: float | None = None
    latency_sec: float | None = None
    output_rows: int | None = None
    error: str | None = None
    model_args: dict[str, Any] = Field(default_factory=dict)
    devices: list[str] = Field(default_factory=list)
    engines: list[dict[str, Any]] = Field(default_factory=list)

    def save(self, directory):
        (directory / "result.json").write_text(self.model_dump_json(indent=2))
