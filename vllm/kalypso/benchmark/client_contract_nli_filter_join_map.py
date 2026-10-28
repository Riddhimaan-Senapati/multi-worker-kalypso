import json
import os
from pathlib import Path

import scenarios
from builder import (
    SemanticQueryBuilder as BaseSemanticQueryBuilder,
    response_summary,
)
from cli_utils import dataset_path, parse_query_args

DEFAULT_CONTRACT_DIR = dataset_path(
    "contract-nli/contracts",
    "contract-nli/contracts",
)
DEFAULT_HYPOTHESIS_DIR = dataset_path(
    "contract-nli/hypotheses",
    "contract-nli/hypotheses",
)

class SemanticQueryBuilder(BaseSemanticQueryBuilder):

    def sem_filter(self, prompt: str):
        self.plan.append(
            {
                "op": "sem_filter",
                "args": {
                    "prompt": prompt,
                },
            }
        )
        return self

    def sem_join(self, instruction: str, right_table: str):
        self.plan.append(
            {
                "op": "join",
                "args": {
                    "instruction": instruction,
                    "right_table": right_table,
                },
            }
        )
        return self

def build_query(
    contract_dir: str, hypothesis_dir: str, model_name: str | None = None
) -> SemanticQueryBuilder:
    return (
        SemanticQueryBuilder(contract_dir, model_name=model_name)
        .sem_filter(scenarios.CONTRACT_NLI_VALID_CONTRACT)
        .sem_join(
            scenarios.CONTRACT_NLI_ENTAILMENT_JOIN,
            hypothesis_dir,
        )
        .sem_map(scenarios.CONTRACT_NLI_EXPLAIN_ENTAILMENT)
    )

if __name__ == "__main__":
    model_name, endpoint = parse_query_args()

    contract_dir = os.environ.get(
        "CONTRACT_NLI_CONTRACT_DIR",
        str(DEFAULT_CONTRACT_DIR),
    )
    hypothesis_dir = os.environ.get(
        "CONTRACT_NLI_HYPOTHESIS_DIR",
        str(DEFAULT_HYPOTHESIS_DIR),
    )

    query = build_query(contract_dir, hypothesis_dir, model_name=model_name)

    result, latency = query.execute(endpoint)

    if result_path := os.environ.get("KALYPSO_RESULT_PATH"):
        Path(result_path).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\nResponse Summary:")
    print(json.dumps(response_summary(result), indent=2))
    print(f"\nTotal request time: {latency:.3f} seconds")
