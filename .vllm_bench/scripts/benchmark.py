"""Adapt existing Kalypso clients to the standalone CLI script contract."""

import os
import subprocess
import sys
from pathlib import Path

from vllm_bench import bench_util, enviroment

CLIENTS = {
    "fever": "client_fever_factool_map_search_filter_op.py",
    "medec": "client_medec_filter_map_map.py",
    "biodex": "client_biodex_map_icp.py",
    "contract_nli": "client_contract_nli_filter_join_map.py",
}

DATASETS = {
    "medec": (
        "medec/MEDEC-TrainingSet-1000.csv",
        {"MEDEC_CSV": "MEDEC-TrainingSet-1000.csv"},
    ),
    "fever": (
        "fever/fever_claims_sample_1000_data.csv",
        {"FEVER_CLAIMS_CSV": "fever_claims_sample_1000_data.csv"},
    ),
    "biodex": (
        "biodex/articles_500/*.txt",
        {"BIODEX_ARTICLE_DIR": "articles_500", "BIODEX_REACTION_DIR": "reactions"},
    ),
    "contract_nli": (
        "contract-nli/contracts/*.txt",
        {
            "CONTRACT_NLI_CONTRACT_DIR": "contracts",
            "CONTRACT_NLI_HYPOTHESIS_DIR": "hypotheses",
        },
    ),
}


def run(name):
    print(f"Preparing {name} benchmark inputs...", flush=True)
    records, inputs = DATASETS[name]
    dataset_path = enviroment.get_arg("dataset_path")
    if dataset_path:
        # This path already belongs to the servers; do not sample or upload it.
        dataset = Path(dataset_path)
        remote = str
    else:
        folder = name.replace("_", "-")
        dataset = (
            bench_util.prepare_dataset(
                enviroment.project_dir / "data/full" / f"{folder}.zip",
                records,
                enviroment.get_arg("dataset_percentage", 1.0),
            )
            / folder
        )
        remote = bench_util.get_service_path
    print("Resolving input paths and uploading inputs for remote services...", flush=True)
    environment = {
        **os.environ,
        "KALYPSO_RESULT_PATH": str(enviroment.output_dir / "response.json"),
        **{
            variable: remote(
                dataset if dataset_path and records.endswith(".csv") else dataset / path
            )
            for variable, path in inputs.items()
        },
    }
    if name in {"biodex", "fever"}:
        icp = enviroment.get_service(
            "fever_icp" if name == "fever" else "icp", internal=True
        )
        environment[name.upper() + "_ICP_ADDRESS"] = icp.url
        environment[name.upper() + "_ICP_PORT"] = str(icp.port)
    if name == "fever":
        cascade = enviroment.get_arg("cascade", False)
        environment["FEVER_USE_CASCADE"] = "1" if cascade else "0"
        if cascade:
            environment.update(
                FEVER_CASCADE_MODEL=enviroment.get_service("cascade").args["model"],
                FEVER_CASCADE_API_BASE=(
                    enviroment.get_service("cascade", internal=True).url + "/v1"
                ),
                FEVER_CASCADE_CHECK_API_BASE=(
                    enviroment.get_service("cascade").url + "/v1"
                ),
            )
    command = [
        sys.executable,
        str(enviroment.project_dir / "vllm/kalypso/benchmark" / CLIENTS[name]),
        "--model-name",
        enviroment.leader.args["model"],
        "--endpoint",
        enviroment.leader.url + "/v1/semantic/query",
    ]
    print(f"Starting {name} client: {command}", flush=True)
    subprocess.run(command, env=environment, check=True)
    if name == "medec" and not dataset_path:
        save_medec_scores(dataset / inputs["MEDEC_CSV"])


def save_medec_scores(csv_path):
    """Save MEDEC accuracy as scores.json in the trial directory for reports.

    Scoring problems are logged without failing the completed benchmark."""
    sys.path.insert(0, str(enviroment.project_dir / "tools"))
    try:
        import score_medec

        result = score_medec.score(enviroment.output_dir / "response.json", csv_path)
    except Exception as error:
        print(f"MEDEC scoring skipped: {error}", flush=True)
        return
    finally:
        sys.path.pop(0)
    detection = result["detection"]
    print(
        f"MEDEC scores: f1 {detection['f1']:.3f}, accuracy {detection['accuracy']:.3f}, "
        f"sentence ID end to end {result['sentence_id']['end_to_end_accuracy']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    name = enviroment.benchmark
    run("fever" if name.startswith("fever_") else name)
