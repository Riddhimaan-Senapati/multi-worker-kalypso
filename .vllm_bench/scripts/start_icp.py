"""Start BioDEX's FAISS service or FEVER's ColBERT service."""

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

from vllm_bench import bench_util, enviroment


def prepare_fever_environment(environment):
    """Use configured assets or unpack the bundled index into writable storage."""
    paths = ("WIKI_PATH", "EXPERIMENT_ROOT", "COLLECTION", "ROOT")
    if any("FEVER_COLBERT_" + name not in environment for name in paths):
        archive = enviroment.project_dir / "data/full/fever_with_indexes.zip"
        folder = Path(tempfile.mkdtemp(prefix="kalypso-fever-"))
        print(
            f"Extracting FEVER retrieval assets from {archive} to {folder}", flush=True
        )
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(folder)
        root = folder / "fever"
        defaults = {
            "WIKI_PATH": root / "colbert_wiki",
            "EXPERIMENT_ROOT": root / "indexes",
            "COLLECTION": root / "collections/wikipedia.tsv",
            "ROOT": root,
            "INDEX_NAME": "fever_claims_1000_minimal",
            "EXPERIMENT": "wikipedia",
        }
        for name, value in defaults.items():
            environment.setdefault("FEVER_COLBERT_" + name, str(value))


if __name__ == "__main__":
    service = enviroment.get_service()
    fever = service.group == "fever_icp"
    icl_gpu = service.args.get("icl_gpu", False)
    python = sys.executable
    if icl_gpu and not bench_util.is_gpu_available():
        raise ValueError("icl_gpu requires an allocated NVIDIA GPU")
    virtual_env = Path("/opt/venv" if icl_gpu else "/opt/venv-cpu")
    if (virtual_env / "bin/python").is_file():
        python = str(virtual_env / "bin/python")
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
    if python != sys.executable:
        environment["VIRTUAL_ENV"] = str(virtual_env)
        environment["PATH"] = f"{virtual_env / 'bin'}:{environment['PATH']}"
    if not icl_gpu:
        environment["CUDA_VISIBLE_DEVICES"] = ""
    if fever:
        prepare_fever_environment(environment)
        environment.setdefault(
            "TORCH_EXTENSIONS_DIR",
            "/opt/kalypso/colbert_extensions/" + ("cuda" if icl_gpu else "cpu"),
        )
        for option in ["wiki_path", "experiment_root", "collection", "root"]:
            variable = "FEVER_COLBERT_" + option.upper()
            path = environment.get(variable)
            if not path or not Path(path).exists():
                raise ValueError(
                    f"Set {variable} in services.fever_icp.environment to an existing "
                    "container path."
                )
            command.extend(["--colbert-" + option.replace("_", "-"), path])
        command.extend(
            [
                "--colbert-index-name",
                environment.get(
                    "FEVER_COLBERT_INDEX_NAME", "fever_factool_wikipedia_colbert"
                ),
                "--colbert-experiment",
                environment.get("FEVER_COLBERT_EXPERIMENT", "wikipedia"),
            ]
        )
    else:
        environment["ICP_EMBEDDING_DEVICE"] = "cuda" if icl_gpu else "cpu"
    enviroment.output_dir.joinpath("startup.json").write_text(
        json.dumps(
            {
                "command": command,
                "backend": "colbert" if fever else "faiss",
                "gpu_count": bench_util.get_gpu_count(),
                "embedding_device": "cuda" if icl_gpu else "cpu",
                "environment": bench_util.redact_environment(environment),
            },
            indent=2,
        )
    )
    os.execve(python, command, environment)
