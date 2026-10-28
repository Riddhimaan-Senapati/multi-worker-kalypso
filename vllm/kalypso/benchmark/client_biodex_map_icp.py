import json
import os
from pathlib import Path

import scenarios
from builder import (
    SemanticQueryBuilder as BaseSemanticQueryBuilder,
    response_summary,
)
from cli_utils import dataset_path, parse_query_args

DEFAULT_ICP_ADDRESS = "127.0.0.1"
DEFAULT_ICP_PORT = 8080
DEFAULT_ICP_TOP_K = 17
# 6634
DEFAULT_ICP_HIGH_THRESHOLD = 0.95
DEFAULT_ICP_LOW_THRESHOLD = 0.865
DEFAULT_ICP_ORACLE_MAX_TOKENS = 8

DEFAULT_ARTICLE_DIR = dataset_path("articles_500", "biodex/articles_500")
DEFAULT_REACTION_DIR = dataset_path("reactions", "biodex/reactions")

class SemanticQueryBuilder(BaseSemanticQueryBuilder):

    def cartesian_product(
        self,
        right_table: str,
        *,
        icp: bool = False,
        icp_address: str = DEFAULT_ICP_ADDRESS,
        icp_port: int = DEFAULT_ICP_PORT,
        icp_top_k: int | None = DEFAULT_ICP_TOP_K,
        icp_low_threshold: float | None = None,
        icp_high_threshold: float | None = None,
        icp_oracle_fallback: bool = False,
        icp_oracle_instruction: str | None = None,
        icp_oracle_max_tokens: int = DEFAULT_ICP_ORACLE_MAX_TOKENS,
    ):
        args = {
            "right_table": right_table,
            "icp": icp,
            "icp_address": icp_address,
            "icp_port": icp_port,
        }
        if icp_low_threshold is not None or icp_high_threshold is not None:
            args["icp_low_threshold"] = icp_low_threshold
            args["icp_high_threshold"] = icp_high_threshold
        else:
            args["icp_top_k"] = icp_top_k

        if icp_oracle_fallback:
            args["icp_oracle_fallback"] = True
            args["icp_oracle_max_tokens"] = icp_oracle_max_tokens
            if icp_oracle_instruction is not None:
                args["icp_oracle_instruction"] = icp_oracle_instruction

        self.plan.append(
            {
                "op": "cp",
                "args": args,
            }
        )
        return self

if __name__ == "__main__":
    model_name, endpoint = parse_query_args()

    article_dir = os.environ.get("BIODEX_ARTICLE_DIR", str(DEFAULT_ARTICLE_DIR))
    reaction_dir = os.environ.get("BIODEX_REACTION_DIR", str(DEFAULT_REACTION_DIR))
    icp_address = os.environ.get("BIODEX_ICP_ADDRESS", DEFAULT_ICP_ADDRESS)
    icp_port = int(os.environ.get("BIODEX_ICP_PORT", str(DEFAULT_ICP_PORT)))
    icp_low_threshold = float(
        os.environ.get(
            "BIODEX_ICP_LOW_THRESHOLD",
            str(DEFAULT_ICP_LOW_THRESHOLD),
        )
    )
    icp_high_threshold = float(
        os.environ.get(
            "BIODEX_ICP_HIGH_THRESHOLD",
            str(DEFAULT_ICP_HIGH_THRESHOLD),
        )
    )
    icp_oracle_max_tokens = int(
        os.environ.get(
            "BIODEX_ICP_ORACLE_MAX_TOKENS",
            str(DEFAULT_ICP_ORACLE_MAX_TOKENS),
        )
    )

    query = (
        SemanticQueryBuilder(article_dir, model_name=model_name)
        .sem_map(scenarios.BIODEX_MAP_REACTIONS)
        .cartesian_product(
            reaction_dir,
            icp=True,
            icp_address=icp_address,
            icp_port=icp_port,
            icp_low_threshold=icp_low_threshold,
            icp_high_threshold=icp_high_threshold,
            icp_oracle_fallback=True,
            icp_oracle_instruction=scenarios.BIODEX_JOIN_REACTION,
            icp_oracle_max_tokens=icp_oracle_max_tokens,
        )
    )

    result, latency = query.execute(endpoint, echo_errors=True)

    result_path = os.environ.get("KALYPSO_RESULT_PATH") or os.environ.get(
        "BIODEX_RESULT_PATH"
    )
    if result_path:
        Path(result_path).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\nResponse Summary:")
    print(json.dumps(response_summary(result), indent=2))
    print(f"\nTotal request time: {latency:.3f} seconds")
