"""Start BioDEX's existing FAISS service."""

import os
import sys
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
        "faiss",
    ]
    os.execve(sys.executable, command, {**os.environ, "CUDA_VISIBLE_DEVICES": ""})
