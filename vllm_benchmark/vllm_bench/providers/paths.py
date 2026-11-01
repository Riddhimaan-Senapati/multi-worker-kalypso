"""Stable paths exposed to user scripts in service containers.

Containers are Linux, so these stay POSIX paths on Windows hosts too.
"""

from pathlib import PurePosixPath

CONTAINER_TRIAL = PurePosixPath("/run/vllm-bench/trial")
CONTAINER_PROJECT = PurePosixPath("/workspace/project")

CONTAINER_LIBRARY = PurePosixPath("/opt/vllm-bench-lib")
