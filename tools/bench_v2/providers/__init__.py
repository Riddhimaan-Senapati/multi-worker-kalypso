"""Select an execution provider without coupling the runner to infrastructure."""

from .local import LocalProvider


def get_provider(name):
    if name == "local":
        return LocalProvider()
    raise ValueError(f"Unknown provider: {name}")
