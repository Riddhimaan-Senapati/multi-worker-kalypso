#!/usr/bin/env python3
"""Upload a project archive to the container's /run endpoint and stream its log."""

import argparse
import gzip
import hashlib
import http.client
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from urllib.parse import urlsplit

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
    """Save a reproducible snapshot of the working tree."""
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Container URL, e.g. http://localhost:8080")
    parser.add_argument(
        "--archive", type=Path, required=True, help="Project .tar.gz to upload"
    )
    args = parser.parse_args(argv)
    url = urlsplit(args.url)
    if url.scheme != "http" or not url.hostname or url.query or url.fragment:
        parser.error("Expected an http base URL without query or fragment")
    length = args.archive.stat().st_size
    headers = {
        "Content-Type": "application/gzip",
        "Content-Length": str(length),
        "Authorization": f"Bearer {os.environ['KALYPSO_UPLOAD_TOKEN']}",
    }
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=None)
    try:
        with args.archive.open("rb") as archive:
            print(f"Uploading {length / 1024**2:.1f} MiB ...", flush=True)
            connection.request("POST", url.path.rstrip("/") + "/run", archive, headers)
            response = connection.getresponse()
            if response.status != 200:
                print(response.read().decode(errors="replace"), file=sys.stderr)
                return 1
            for line in response:
                event = json.loads(line)
                if event["event"] == "output":
                    print(event["text"], end="", flush=True)
                elif event["event"] == "started":
                    print(f"Remote project: {event['project']}", flush=True)
                elif event["event"] == "finished":
                    code = event["exit_code"]
                    print(f"\ncontainer_startup.sh exited with code {code}", flush=True)
                    return code if 0 <= code <= 255 else 1
                elif event["event"] == "error":
                    print(event["message"], file=sys.stderr)
                    return 1
            print("Connection ended without an exit code", file=sys.stderr)
            return 1
    except (OSError, http.client.HTTPException, ValueError) as error:
        print(f"Upload failed: {error}", file=sys.stderr)
        return 1
    finally:
        connection.close()


if __name__ == "__main__":
    sys.exit(main())
