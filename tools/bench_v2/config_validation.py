"""Readable configuration rules, validated by Pydantic."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Coordinator = Literal["single_worker", "round_robin", "affinity_hash", "cost_aware"]


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )

    provider: Literal["local"]
    benchmark: Literal["biodex", "medec", "contract_nli"]
    model: str = Field(min_length=1)
    model_args: dict[str, Any]
    coordinators: list[Coordinator] = Field(min_length=1)
    runs: int = Field(gt=0)
    dataset_percentage: float = Field(gt=0, le=1)
    startup_timeout: float = Field(gt=0)
    benchmark_timeout: float = Field(gt=0)
    sample_interval: float = Field(gt=0)
    dataset: dict[str, int] | None = None

    @field_validator("coordinators")
    @classmethod
    def unique_coordinators(cls, names):
        if len(names) != len(set(names)):
            raise ValueError("coordinators must not contain repeated names")
        return names


def validate_config(data):
    return BenchmarkConfig.model_validate(data)
