"""Start BioDEX's FAISS service or FEVER's ColBERT service."""

import json
import os
import sys
from pathlib import Path

from vllm_bench import bench_util, enviroment

if __name__ == "__main__":
    service = enviroment.get_service()
    fever = service.group == "fever_icp"
    icl_gpu = service.args.get("icl_gpu", False)
    python = sys.executable
    if not fever and icl_gpu:
        if not bench_util.is_gpu_available():
            raise ValueError("icl_gpu requires an allocated NVIDIA GPU")
        if Path("/opt/venv/bin/python").is_file():
            python = "/opt/venv/bin/python"
    command = [
        python,
        "vllm/kalypso/icp/vector_service.py",
        "--host",
        "0.0.0.0",
        "--port",
        str(service.port),
        "--backend",
        "colbert" if fever else "faiss",
    ]
    environment = dict(os.environ)
    if fever:
        for option in ["wiki_path", "experiment_root", "collection", "root"]:
            variable = "FEVER_COLBERT_" + option.upper()
            path = os.environ.get(variable)
            if not path or not Path(path).exists():
                raise ValueError(
                    f"Set {variable} in services.fever_icp.environment to an existing "
                    "container path. FEVER claims do not include the Wikipedia index."
                )
            command.extend(["--colbert-" + option.replace("_", "-"), path])
        command.extend(
            [
                "--colbert-index-name",
                os.environ.get(
                    "FEVER_COLBERT_INDEX_NAME", "fever_factool_wikipedia_colbert"
                ),
                "--colbert-experiment",
                os.environ.get("FEVER_COLBERT_EXPERIMENT", "wikipedia"),
            ]
        )
    else:
        environment["ICP_EMBEDDING_DEVICE"] = "cuda" if icl_gpu else "cpu"
        if not icl_gpu:
            environment["CUDA_VISIBLE_DEVICES"] = ""
    enviroment.output_dir.joinpath("startup.json").write_text(
        json.dumps(
            {
                "command": command,
                "backend": "colbert" if fever else "faiss",
                "gpu_count": bench_util.get_gpu_count(),
                "embedding_device": environment.get("ICP_EMBEDDING_DEVICE", "auto"),
                "environment": bench_util.redact_environment(environment),
            },
            indent=2,
        )
    )
    os.execve(python, command, environment)
