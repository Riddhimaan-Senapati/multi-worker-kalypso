"""Select benchmark inputs and archive the source used by a run."""

import csv
import hashlib
import io
import math
import subprocess
import zipfile
from pathlib import Path

import yaml

EXCLUDED = {
    ".git",
    ".venv",
    "venv",
    "results",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".codex",
    ".claude",
    ".idea",
    ".vscode",
}


def select_dataset(source, fraction):
    """Return a subset ZIP and exact input counts, preserving reference data."""
    if not 0 < fraction <= 1:
        raise ValueError("dataset_percentage must be greater than 0 and at most 1")
    output = io.BytesIO()
    with zipfile.ZipFile(source) as original:
        replacement = {}
        if source.stem == "biodex":
            articles = sorted(
                (
                    name
                    for name in original.namelist()
                    if name.startswith("biodex/articles_500/") and name.endswith(".txt")
                ),
                key=lambda name: int(Path(name).stem),
            )
            total = len(articles)
            count = math.ceil(total * fraction)
            excluded = set(articles[count:])
        else:
            name = "medec/MEDEC-TrainingSet-1000.csv"
            rows = list(csv.reader(io.StringIO(original.read(name).decode("utf-8"))))
            total = len(rows) - 1
            count = math.ceil(total * fraction)
            selected = io.StringIO(newline="")
            csv.writer(selected).writerows(rows[: count + 1])
            replacement[name] = selected.getvalue().encode("utf-8")
            excluded = set()
        if total <= 0:
            raise ValueError(f"No input records in {source}")
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as subset:
            for entry in original.infolist():
                if entry.filename not in excluded:
                    subset.writestr(
                        entry, replacement.get(entry.filename, original.read(entry))
                    )
    return output.getvalue(), {"total_records": total, "selected_records": count}


def create_project(root, output, config):
    dataset_name = f"data/full/{config['benchmark']}.zip"
    dataset, counts = select_dataset(root / dataset_name, config["dataset_percentage"])
    config = {**config, "dataset": counts}
    config_text = yaml.safe_dump(config, sort_keys=False)
    (output / "config.yaml").write_text(config_text)
    names = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
        )
        .decode()
        .split("\0")
    )
    if (root / "vllm/_version.py").is_file():
        names.append("vllm/_version.py")
    archive = output / "project.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(
            set(names) - {"", dataset_name, "tools/bench_v2/config.yaml"}
        ):
            path = root / name
            relative = Path(name)
            if (
                any(
                    part in EXCLUDED
                    or part.startswith(".env")
                    or part.endswith(".egg-info")
                    for part in relative.parts
                )
                or relative.is_relative_to("data/full")
                or any((root / parent).is_symlink() for parent in relative.parents)
                or path.is_symlink()
                or not path.is_file()
                or path.suffix in {".pyc", ".pyo", ".so", ".dylib"}
            ):
                continue
            bundle.write(path, name)
        bundle.writestr(dataset_name, dataset)
        bundle.writestr("tools/bench_v2/config.yaml", config_text)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (output / "project.sha256").write_text(f"{digest}  project.zip\n")
    project = output / "project"
    extract_project(archive, project, root)
    print(
        f"Dataset: {counts['selected_records']}/{counts['total_records']} records",
        flush=True,
    )
    print(f"Results: {output}\nProject SHA256: {digest}", flush=True)
    return project


def extract_project(archive, project, native_root):
    """Extract an already-selected snapshot without applying the fraction twice."""
    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(project)
    # Native extensions are installed dependencies, not portable project sources.
    for library in (native_root / "vllm").rglob("*.so"):
        target = project / library.relative_to(native_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(library.resolve())
    config = yaml.safe_load((project / "tools/bench_v2/config.yaml").read_text())
    with zipfile.ZipFile(project / f"data/full/{config['benchmark']}.zip") as inputs:
        inputs.extractall(project / "data/full")
    return project
