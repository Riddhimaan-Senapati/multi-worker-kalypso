#!/usr/bin/env python3
"""Package the working tree, including uncommitted edits, for Modal."""

import gzip
import hashlib
import os
import subprocess
import tarfile
from pathlib import Path

EXCLUDED = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    "build",
    "dist",
    "results",
    ".env",
    ".codex",
    ".claude",
    ".idea",
    ".vscode",
    "node_modules",
    ".DS_Store",
}


def pack_project(root, archive):
    # Respect repository ignore rules, while retaining benchmark inputs even
    # when a local ignore rule excludes their file extension.
    try:
        listing = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            capture_output=True,
        )
    except FileNotFoundError:
        listing = None
    if listing is not None and listing.returncode == 0:
        names = set(listing.stdout.decode().split("\0")) - {""}
        inputs = list((root / "data/full").glob("*.zip"))
        inputs += list((root / "vllm/kalypso/benchmark/sample_data").rglob("*"))
        names.update(str(path.relative_to(root)) for path in inputs if path.is_file())
    else:
        names = set()
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(
                name
                for name in dirs
                if name not in EXCLUDED and not (Path(directory) / name).is_symlink()
            )
            names.update(
                str((Path(directory) / name).relative_to(root)) for name in files
            )
    with (
        gzip.GzipFile(fileobj=archive, mode="wb", filename="", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as bundle,
    ):
        for name in sorted(names):
            relative = Path(name)
            path = root / relative
            if (
                any(
                    part in EXCLUDED
                    or part.startswith(".env.")
                    or part.endswith(".egg-info")
                    for part in relative.parts
                )
                or any(parent.is_symlink() for parent in path.parents if parent != root)
                or path.is_symlink()
                or not path.is_file()
                or path.suffix in {".pyc", ".pyo", ".so", ".dylib"}
            ):
                continue
            info = bundle.gettarinfo(str(path), arcname=name)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with path.open("rb") as source:
                bundle.addfile(info, source)


def create_archive(root, destination):
    """Save the reproducible source snapshot mounted into Modal containers."""
    with destination.open("wb") as archive:
        pack_project(root.resolve(), archive)
    with destination.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    print(
        f"Project tar.gz: {destination.stat().st_size / 1024**2:.1f} MiB, "
        f"sha256={digest}",
        flush=True,
    )
    return digest
