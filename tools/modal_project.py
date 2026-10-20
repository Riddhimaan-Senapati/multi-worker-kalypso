"""Package current sources and restore them beside the base image's native files."""

import hashlib
import os
import shutil
import stat
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

BASE_IMAGE = "viniciuscsreis/kalypso-runpod:modal-base"
# setup.py extracts these Python packages from the same wheel as the CUDA .so
# files. They are absent from git, so the source ZIP alone cannot provide them.
WHEEL_PACKAGES = ("vllm/vllm_flash_attn", "vllm/third_party/triton_kernels")
EXCLUDED = {
    ".git",
    ".venv",
    "venv",
    ".cache",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".codex",
    ".claude",
    ".idea",
    ".vscode",
    "results",
    "build",
    "dist",
    "node_modules",
    ".DS_Store",
}


def image_reference(root):
    saved = root / ".cache/modal/image-ref.txt"
    return os.environ.get("KALYPSO_MODAL_IMAGE") or (
        saved.read_text().strip() if saved.exists() else BASE_IMAGE
    )


def allowed(path):
    return (
        not any(part in EXCLUDED or part.endswith(".egg-info") for part in path.parts)
        and not any(
            part.startswith(".env") and part != ".env.example" for part in path.parts
        )
        and path.suffix not in {".so", ".dylib", ".pyc", ".pyo"}
    )


def create_archive(root, destination):
    """Include tracked files and local edits; exclude host artifacts and outputs."""
    root = root.resolve()
    files = (
        subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            check=True,
            capture_output=True,
        )
        .stdout.decode()
        .split("\0")
    )
    # Benchmark input archives/sample CSVs must survive local ignore settings.
    inputs = list((root / "data/full").glob("*.zip"))
    inputs += list((root / "vllm/kalypso/benchmark/sample_data").rglob("*"))
    files += [p.relative_to(root).as_posix() for p in inputs if p.is_file()]
    count = 0
    with zipfile.ZipFile(destination, "w", compresslevel=1) as archive:
        for name in sorted(set(files)):
            relative = PurePosixPath(name)
            source = root / name
            if (
                not name
                or not allowed(relative)
                or source.is_symlink()
                or not source.is_file()
            ):
                continue
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = (
                stat.S_IFREG | stat.S_IMODE(source.stat().st_mode)
            ) << 16
            info.compress_type = (
                zipfile.ZIP_STORED
                if source.suffix in {".zip", ".gz", ".png", ".jpg"}
                else zipfile.ZIP_DEFLATED
            )
            archive.writestr(info, source.read_bytes(), compresslevel=1)
            count += 1
    with destination.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(
        f"Project ZIP: {count} files, "
        f"{destination.stat().st_size / 1024**2:.1f} MiB, sha256={digest}",
        flush=True,
    )
    return digest


def extract_project(archive_path, root, native_root=None):
    """Replace stale Python sources; retain compatible precompiled native files."""
    native_root = native_root or Path("/workspace/multi-worker-kalypso")
    if root.resolve() == native_root.resolve():
        raise ValueError("The source destination must differ from the native base")
    with zipfile.ZipFile(archive_path) as archive:
        # Validate the complete archive before changing the image checkout.
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or not allowed(path):
                raise ValueError(f"Invalid project archive member: {info.filename}")
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        for info in archive.infolist():
            archive.extract(info, root)
            mode = (info.external_attr >> 16) & 0o777
            if mode and not info.is_dir():
                (root / info.filename).chmod(mode)
    if native_root.exists():
        for package in WHEEL_PACKAGES:
            for source in (native_root / package).rglob("*.py"):
                target = root / source.relative_to(native_root)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
        for source in native_root.rglob("*.so"):
            target = root / source.relative_to(native_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source)
        # Generated during image installation, sometimes absent in a git checkout.
        version = root / "vllm/_version.py"
        if not version.exists() and (native_root / "vllm/_version.py").exists():
            shutil.copy2(native_root / "vllm/_version.py", version)
    print(
        f"Project extracted to {root}; image CUDA extensions and wheel Python "
        "packages retained.",
        flush=True,
    )


if __name__ == "__main__":
    import sys

    extract_project(Path(sys.argv[1]), Path(sys.argv[2]))
