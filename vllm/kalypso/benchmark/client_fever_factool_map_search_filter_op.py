import json
import os

import scenarios
from builder import (
    SemanticQueryBuilder as BaseSemanticQueryBuilder,
    check_cascade_server,
    response_summary,
)
from cli_utils import dataset_path, parse_query_args

DEFAULT_ICP_ADDRESS = "127.0.0.1"
DEFAULT_ICP_PORT = 8080
DEFAULT_ICP_CP_ID = "wiki"
DEFAULT_ICP_TOP_K = 5
DEFAULT_CASCADE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_CASCADE_API_BASE = "http://localhost:8004/v1"
DEFAULT_CASCADE_LOW_THRESHOLD = 0.7
DEFAULT_CASCADE_HIGH_THRESHOLD = 0.9

DEFAULT_FEVER_CLAIMS_CSV = dataset_path(
    "fever_claims_sample_1000_data.csv",
    "fever/fever_claims_sample_1000_data.csv",
)

class SemanticQueryBuilder(BaseSemanticQueryBuilder):

    def indexed_search(
        self,
        right_table: str | None = None,
        *,
        icp_address: str = DEFAULT_ICP_ADDRESS,
        icp_port: int = DEFAULT_ICP_PORT,
        icp_cp_id: str = DEFAULT_ICP_CP_ID,
        icp_top_k: int = DEFAULT_ICP_TOP_K,
    ):
        self.plan.append(
            {
                "op": "indexed_search",
                "args": {
                    "right_table": right_table,
                    "icp_address": icp_address,
                    "icp_port": icp_port,
                    "icp_cp_id": icp_cp_id,
                    "icp_top_k": icp_top_k,
                },
            }
        )
        return self

    def cartesian_product(
        self,
        right_table: str | None = None,
        *,
        icp: bool = False,
        icp_address: str = DEFAULT_ICP_ADDRESS,
        icp_port: int = DEFAULT_ICP_PORT,
        icp_cp_id: str = DEFAULT_ICP_CP_ID,
        icp_top_k: int = DEFAULT_ICP_TOP_K,
    ):
        self.plan.append(
            {
                "op": "cp",
                "args": {
                    "right_table": right_table,
                    "icp": icp,
                    "icp_address": icp_address,
                    "icp_port": icp_port,
                    "icp_cp_id": icp_cp_id,
                    "icp_top_k": icp_top_k,
                },
            }
        )
        return self

    def sem_filter(
        self,
        prompt: str,
        *,
        cascade: bool = False,
        cascade_model: str | None = None,
        cascade_api_base: str | None = None,
        cascade_max_tokens: int = 8,
        cascade_low_threshold: float | None = None,
        cascade_high_threshold: float | None = None,
    ):
        args = {
            "prompt": prompt,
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

    fever_claims_csv = os.environ.get("FEVER_CLAIMS_CSV", str(DEFAULT_FEVER_CLAIMS_CSV))
    icp_address = os.environ.get("FEVER_ICP_ADDRESS", DEFAULT_ICP_ADDRESS)
    icp_port = int(os.environ.get("FEVER_ICP_PORT", str(DEFAULT_ICP_PORT)))
    icp_cp_id = os.environ.get("FEVER_ICP_CP_ID", DEFAULT_ICP_CP_ID)
    icp_top_k = int(os.environ.get("FEVER_ICP_TOP_K", str(DEFAULT_ICP_TOP_K)))
    cascade_model = os.environ.get("FEVER_CASCADE_MODEL", DEFAULT_CASCADE_MODEL)
    cascade_api_base = os.environ.get("FEVER_CASCADE_API_BASE", DEFAULT_CASCADE_API_BASE)
    cascade_max_tokens = int(os.environ.get("FEVER_CASCADE_MAX_TOKENS", "8"))
    cascade_low_threshold = float(os.environ.get(
        "FEVER_CASCADE_LOW_THRESHOLD",
        str(DEFAULT_CASCADE_LOW_THRESHOLD),
    ))
    cascade_high_threshold = float(os.environ.get(
        "FEVER_CASCADE_HIGH_THRESHOLD",
        str(DEFAULT_CASCADE_HIGH_THRESHOLD),
    ))
    use_cascade = os.environ.get("FEVER_USE_CASCADE", "1") == "1"
    if use_cascade:
        check_cascade_server(
            os.environ.get("FEVER_CASCADE_CHECK_API_BASE", cascade_api_base)
        )

    query = (
        SemanticQueryBuilder(fever_claims_csv, model_name=model_name)
        .sem_map(scenarios.FEVER_FACTOOL_QUERY_MAP)
        .indexed_search(
            icp_address=icp_address,
            icp_port=icp_port,
            icp_cp_id=icp_cp_id,
            icp_top_k=icp_top_k,
        )
        
        .sem_filter(
            scenarios.FEVER_FACTOOL_SUPPORT_FILTER,
            cascade=use_cascade,
            cascade_model=cascade_model,
            cascade_api_base=cascade_api_base,
            cascade_max_tokens=cascade_max_tokens,
            cascade_low_threshold=cascade_low_threshold,
            cascade_high_threshold=cascade_high_threshold,
        )
    )

    result, latency = query.execute(endpoint, echo_errors=True)
    if result_path := os.environ.get("KALYPSO_RESULT_PATH"):
        with open(result_path, "w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)

    print("\nResponse Summary:")
    print(json.dumps(response_summary(result), indent=2))
    print(f"\nTotal request time: {latency:.3f} seconds")
