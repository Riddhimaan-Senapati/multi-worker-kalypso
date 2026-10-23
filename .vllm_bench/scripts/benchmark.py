"""Adapt existing Kalypso clients to the standalone CLI script contract."""

import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from datasets import prepare_dataset
from vllm_bench import bench_util

CLIENTS = {
    "fever": "client_fever_factool_map_search_filter_op.py",
    "medec": "client_medec_filter_map_map.py",
    "biodex": "client_biodex_map_icp.py",
    "contract_nli": "client_contract_nli_filter_join_map.py",
}


def run(name):
    dataset_path = bench_util.get_benchmark_arg("dataset_path")
    if dataset_path:
        # This path already belongs to the servers; do not sample or upload it.
        dataset = Path(dataset_path)
        remote = str
    else:
        dataset = prepare_dataset("contract-nli" if name == "contract_nli" else name)
        remote = bench_util.get_service_path
    environment = {
        **os.environ,
        "KALYPSO_RESULT_PATH": str(bench_util.get_output_dir() / "response.json"),
    }
    if name == "medec":
        environment["MEDEC_CSV"] = remote(
            dataset if dataset_path else dataset / "MEDEC-TrainingSet-1000.csv"
        )
    elif name == "biodex":
        environment["BIODEX_ARTICLE_DIR"] = remote(dataset / "articles_500")
        environment["BIODEX_REACTION_DIR"] = remote(dataset / "reactions")
        icp = urlsplit(bench_util.get_service_url("icp", internal=True))
        environment.update(
            BIODEX_ICP_ADDRESS=bench_util.get_service_url("icp", internal=True),
            BIODEX_ICP_PORT=str(icp.port or (443 if icp.scheme == "https" else 80)),
        )
    elif name == "fever":
        environment["FEVER_CLAIMS_CSV"] = remote(
            dataset if dataset_path else dataset / "fever_claims_sample_1000_data.csv"
        )
        icp = urlsplit(bench_util.get_service_url("fever_icp", internal=True))
        cascade = bench_util.get_benchmark_arg("cascade", False)
        environment.update(
            FEVER_ICP_ADDRESS=bench_util.get_service_url("fever_icp", internal=True),
            FEVER_ICP_PORT=str(icp.port or (443 if icp.scheme == "https" else 80)),
            FEVER_USE_CASCADE="1" if cascade else "0",
        )
        if cascade:
            environment.update(
                FEVER_CASCADE_MODEL=bench_util.get_service_args("cascade")["model"],
                FEVER_CASCADE_API_BASE=(
                    bench_util.get_service_url("cascade", internal=True) + "/v1"
                ),
                FEVER_CASCADE_CHECK_API_BASE=(
                    bench_util.get_service_url("cascade") + "/v1"
                ),
            )
    else:
        environment["CONTRACT_NLI_CONTRACT_DIR"] = remote(dataset / "contracts")
        environment["CONTRACT_NLI_HYPOTHESIS_DIR"] = remote(dataset / "hypotheses")
    command = [
        sys.executable,
        str(bench_util.get_project_dir() / "vllm/kalypso/benchmark" / CLIENTS[name]),
        "--model-name",
        bench_util.get_service_args("leader")["model"],
        "--endpoint",
        bench_util.get_leader_url() + "/v1/semantic/query",
    ]
    subprocess.run(command, env=environment, check=True)
