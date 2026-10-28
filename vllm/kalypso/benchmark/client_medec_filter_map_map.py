import json
import os
from pathlib import Path

import scenarios
from builder import (
    SemanticQueryBuilder as BaseSemanticQueryBuilder,
    response_summary,
)
from cli_utils import dataset_path, parse_query_args

DEFAULT_MEDEC_CSV = dataset_path(
    "MEDEC-TrainingSet-1000.csv",
    "medec/MEDEC-TrainingSet-1000.csv",
)
DEFAULT_CASCADE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_CASCADE_API_BASE = "http://localhost:8006/v1"
DEFAULT_CASCADE_LOW_THRESHOLD = 0.5
DEFAULT_CASCADE_HIGH_THRESHOLD = 1.0

class SemanticQueryBuilder(BaseSemanticQueryBuilder):

    def sem_filter(
        self,
        prompt: str,
        *,
        max_tokens: int = 8,
        cascade: bool = False,
        cascade_model: str | None = None,
        cascade_api_base: str | None = None,
        cascade_max_tokens: int = 8,
        cascade_low_threshold: float | None = None,
        cascade_high_threshold: float | None = None,
    ):
        args = {
            "prompt": prompt,
            "max_tokens": max_tokens,
        }
        if cascade:
            args.update({
                "cascade": True,
                "cascade_model": cascade_model or DEFAULT_CASCADE_MODEL,
                "cascade_api_base": cascade_api_base or DEFAULT_CASCADE_API_BASE,
                "cascade_max_tokens": cascade_max_tokens,
                "cascade_low_threshold": (
                    cascade_low_threshold
                    if cascade_low_threshold is not None
                    else DEFAULT_CASCADE_LOW_THRESHOLD
                ),
                "cascade_high_threshold": (
                    cascade_high_threshold
                    if cascade_high_threshold is not None
                    else DEFAULT_CASCADE_HIGH_THRESHOLD
                ),
            })

        self.plan.append(
            {
                "op": "sem_filter",
                "args": args,
            }
        )
        return self

if __name__ == "__main__":
    model_name, endpoint = parse_query_args()

    medec_csv = os.environ.get("MEDEC_CSV", str(DEFAULT_MEDEC_CSV))
    filter_only = os.environ.get("MEDEC_FILTER_ONLY", "0") == "1"

    query = (
        SemanticQueryBuilder(medec_csv, model_name=model_name)
        .sem_filter(
            scenarios.MEDEC_ERROR_FILTER,
            max_tokens=128,
        )
        .sem_map(scenarios.MEDEC_ERROR_SENTENCE_ID_MAP)
        .sem_map(scenarios.MEDEC_CORRECTED_SENTENCE_MAP)
    )

    result, latency = query.execute(endpoint)

    if result_path := os.environ.get("KALYPSO_RESULT_PATH"):
        Path(result_path).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\nResponse Summary:")
    print(json.dumps(response_summary(result), indent=2))
    print(f"\nTotal request time: {latency:.3f} seconds")
