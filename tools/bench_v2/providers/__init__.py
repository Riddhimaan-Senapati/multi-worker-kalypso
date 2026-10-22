"""Execution provider interface and shared run preparation."""

import re
from abc import ABC, abstractmethod
from pathlib import Path

from ..project import create_project


class Provider(ABC):
    @abstractmethod
    def run(self, config: dict, root: Path) -> int:
        """Prepare and execute a run, returning its exit status."""


def get_provider(name):
    if name == "local":
        from .local import LocalProvider

        return LocalProvider()
    if name == "modal":
        from tools.modal.provider import ModalProvider

        return ModalProvider()
    raise ValueError(f"Unknown provider: {name}")


def reserve_run(root, provider, benchmark):
    """Number runs across benchmarks within this provider's result directory."""
    directory = root / "results" / provider
    directory.mkdir(parents=True, exist_ok=True)
    last_id = max(
        (
            int(match.group(1))
            for path in directory.iterdir()
            if path.is_dir() and (match := re.fullmatch(r"run(\d+)-.+", path.name))
        ),
        default=0,
    )
    output = directory / f"run{last_id + 1:03d}-{benchmark}"
    output.mkdir()
    return output


def prepare_run(config, root):
    output = reserve_run(root, config["provider"], config["benchmark"])
    project = create_project(root, output, config)
    return output, project
