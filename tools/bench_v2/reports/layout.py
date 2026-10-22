"""Paths for numbered runs, report images, and supporting data."""

import re

TIME_CHARTS = {
    "gpu_usage.png",
    "task_queue_timeline.png",
    "token_throughput_timeline.png",
    "tokens_timeline.png",
}


def reserve_run(root, benchmark):
    """Reserve the next number across all benchmarks under this results root."""
    root.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(match[1])
        for path in root.iterdir()
        if path.is_dir() and (match := re.fullmatch(r"r(\d+)_.+", path.name))
    ]
    counter = max(numbers, default=0) + 1
    destination = root / f"r{counter:03d}_{benchmark}"
    destination.mkdir()
    return destination


def data_path(output, filename):
    path = output / "data" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def image_path(output, filename):
    category = "by_time" if filename in TIME_CHARTS else "final_report"
    path = output / "images" / category / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def downloaded_path(output, relative):
    """Keep one copy of trial data; charts are generated locally after download."""
    parts = relative.parts
    if parts[0] in {"result-parallel", "images"} or relative.suffix in {
        ".png",
        ".svg",
        ".md",
    }:
        return None
    if parts[0] == "trials" and len(parts) > 3:
        rest = list(parts[3:])
        if rest[0] == "data" or rest[0].startswith("result-"):
            rest.pop(0)
        if rest and rest[0] == "coordinators":
            rest = rest[2:]
        elif rest and rest[0] == parts[1]:
            rest.pop(0)
        if (
            rest
            and rest[0]
            not in {"config.json", "run.json", "completion.json", "console.log"}
            and not rest[0].startswith("run_")
        ):
            return None
        return data_path(output, "/".join((*parts[:3], *rest)))
    return data_path(output, relative.as_posix())
