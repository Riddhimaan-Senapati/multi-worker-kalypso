"""Run one archived benchmark trial in a single-use GPU container."""

import json
import os
import signal
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path


def execute_trial(config, run_id, coordinator, repeat):
    import modal
    from tools.bench_v2.project import extract_project

    settings = config["modal"]
    volume = modal.Volume.from_name(settings["results_volume"])
    cache = modal.Volume.from_name(settings["cache_volume"])
    output = Path("/kalypso-results") / run_id
    folder = output / coordinator / f"run_{repeat}"
    folder.mkdir(parents=True, exist_ok=True)
    process = None
    try:
        with tempfile.TemporaryDirectory(prefix="kalypso-") as directory:
            project = extract_project(
                Path("/kalypso-input/project.zip"),
                Path(directory),
                Path("/opt/kalypso-project"),
            )
            # Reuse model downloads across runs, with separate cache slots for
            # concurrent coordinator/repeat containers.
            cache_root = Path("/kalypso-cache") / coordinator / f"run_{repeat}"
            environment = {
                **os.environ,
                "PYTHONPATH": str(project),
                "PYTHONUNBUFFERED": "1",
                "KALYPSO_RESULTS_DIR": str(output),
                "KALYPSO_TRIAL": "1",
                "KALYPSO_COORDINATOR": coordinator,
                "KALYPSO_REPEAT": str(repeat),
                "HF_HOME": str(cache_root / "huggingface"),
                "VLLM_CACHE_ROOT": str(cache_root / "vllm"),
                "XDG_CACHE_HOME": str(cache_root),
            }
            with (folder / "console.log").open("w") as log:
                process = subprocess.Popen(
                    ["bash", "tools/modal/docker/container_startup.sh"],
                    cwd=project,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    status = process.wait()
                finally:
                    # The runner owns separate service process groups. Give it
                    # time to stop those services and persist partial records.
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=45)
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if status:
                raise RuntimeError(
                    f"{coordinator}/{repeat} exited with status {status}"
                )
    finally:
        # Each container writes only its own trial directory, then commits it.
        # Root manifests and combined reports belong to the local orchestrator.
        volume.commit()
        cache.commit()
        (folder / "completion.json").write_text(json.dumps({"cleanup_complete": True}))
        volume.commit()
    return {"coordinator": coordinator, "repeat": repeat, "status": "ok"}


def create_app(archive, settings):
    import modal

    volume = modal.Volume.from_name(settings["results_volume"], create_if_missing=True)
    cache = modal.Volume.from_name(settings["cache_volume"], create_if_missing=True)
    image = (
        modal.Image.from_registry(settings["image"])
        .entrypoint([])
        .add_local_file(archive, "/kalypso-input/project.zip", copy=False)
    )
    app = modal.App("kalypso-benchmarks")
    function = app.function(
        image=image,
        gpu=settings["gpu"],
        cpu=8,
        memory=32768,
        timeout=settings["timeout"],
        retries=0,
        single_use_containers=True,
        volumes={"/kalypso-results": volume, "/kalypso-cache": cache},
    )(execute_trial)
    return app, function, volume
