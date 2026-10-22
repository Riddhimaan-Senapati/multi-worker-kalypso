"""Shared paths and service addresses."""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path(os.environ.get("KALYPSO_RESULTS_DIR", REPO_ROOT / "results"))
PYTHON = sys.executable
HOST = "127.0.0.1"
ICP_PORT = 8000
WORKER_PORT = 8001
LEADER_PORT = 8002
