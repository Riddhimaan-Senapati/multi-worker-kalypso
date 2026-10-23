"""Start FEVER retrieval against an existing ColBERT Wikipedia index."""

import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

from vllm_bench import bench_util

if __name__ == "__main__":
    command = [
        sys.executable,
        "vllm/kalypso/icp/vector_service.py",
        "--host",
        "0.0.0.0",
        "--port",
        str(urlsplit(bench_util.get_service()["url"]).port),
        "--backend",
        "colbert",
    ]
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
    os.execv(sys.executable, command)
