"""Start BioDEX's FAISS service or FEVER's ColBERT service."""

import json
import os
import sys
from pathlib import Path

from vllm_bench import bench_util, enviroment

if __name__ == "__main__":
    service = enviroment.get_service()
    fever = service.group == "fever_icp"
    command = [
        sys.executable,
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
        environment["CUDA_VISIBLE_DEVICES"] = ""
    enviroment.output_dir.joinpath("startup.json").write_text(
        json.dumps(
            {
                "command": command,
                "backend": "colbert" if fever else "faiss",
                "gpu_count": bench_util.get_gpu_count(),
            },
            indent=2,
        )
    )
    os.execve(sys.executable, command, environment)
