import argparse
import os
import zipfile
from pathlib import Path


# DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-14B-Instruct"
# DEFAULT_MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
DEFAULT_MODEL_NAME = "meta-llama/Llama-3.3-70B-Instruct"
DEFAULT_PORT = 8003
DEFAULT_ROUTE = "/v1/semantic/query"

SAMPLE_DATA_ROOT = Path(__file__).resolve().parent / "sample_data"
FULL_DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "full"


def dataset_path(sample: str, full: str) -> Path:
    """Resolve a dataset file against the 10-record sample tree, or against
    the vendored full tree when FINAL_BENCHMARK=1. `sample` and `full` are
    relative to their respective roots. The vendored zip is extracted on
    first use; extracted trees stay untracked."""
    if os.environ.get("FINAL_BENCHMARK", "0") != "1":
        return SAMPLE_DATA_ROOT / sample
    path = FULL_DATA_ROOT / full
    if path.exists():
        return path
    dataset = full.split("/", 1)[0]
    zip_path = FULL_DATA_ROOT / f"{dataset}.zip"
    if not zip_path.exists():
        raise SystemExit(
            f"{path} does not exist and no vendored archive was found at "
            f"{zip_path}. The archives live under data/full in the repository."
        )
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(FULL_DATA_ROOT)
    return path


def parse_query_args() -> tuple[str, str]:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Model name to include with the request or local example.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="Server port for the semantic query endpoint.",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Optional full endpoint URL. Overrides --port when provided.",
    )
    args = parser.parse_args()
    endpoint = args.endpoint or f"http://localhost:{args.port}{DEFAULT_ROUTE}"
    return args.model_name, endpoint
