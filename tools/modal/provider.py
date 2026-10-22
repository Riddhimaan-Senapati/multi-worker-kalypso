"""Submit the YAML trial matrix, download committed results, and report locally."""

import json
import signal
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from threading import Event

import yaml

from tools.bench_v2.providers import Provider, prepare_run, reserve_run
from tools.bench_v2.reports import generate

from .runtime import create_app


class ModalProvider(Provider):
    def run(self, config, root):
        reference = config["modal"].get("download_run")
        if reference:
            return download(config, reference, root)
        output, _ = prepare_run(config, root)
        return run(config, output)


def trial_matrix(config):
    return [
        {"coordinator": name, "repeat": repeat, "status": "pending"}
        for name in config["coordinators"]
        for repeat in range(1, config["runs"] + 1)
    ]


@contextmanager
def stopping():
    stop = Event()
    previous = {
        sig: signal.signal(sig, lambda *_: stop.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def save_manifest(output, manifest):
    (output / "modal_run.json").write_text(json.dumps(manifest, indent=2))


def download_files(volume, run_id, output):
    from modal.types import FileEntryType

    output.mkdir(parents=True, exist_ok=True)
    for entry in volume.listdir(run_id, recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        relative = PurePosixPath(entry.path).relative_to(run_id)
        if ".." in relative.parts:
            raise ValueError(f"Invalid result path: {entry.path}")
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        # Never replace an existing file with an interrupted transfer.
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                volume.read_file_into_fileobj(entry.path, stream)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(target)


def report(output, manifest):
    records = []
    for item in manifest["trials"]:
        path = output / item["coordinator"] / f"run_{item['repeat']}" / "result.json"
        records.append(
            json.loads(path.read_text())
            if path.exists()
            else {
                "coordinator": item["coordinator"],
                "repeat": item["repeat"],
                "status": item["status"] if item["status"] != "ok" else "failed",
                "error": item.get("error", "Trial did not save a result"),
                "engines": [],
            }
        )
    generate(output, records)
    return records


def download(config, run_id, root):
    import modal

    volume = modal.Volume.from_name(config["modal"]["results_volume"])
    saved = yaml.safe_load(b"".join(volume.read_file(f"{run_id}/config.yaml")))
    output = reserve_run(root, "modal", saved["benchmark"])
    download_files(volume, run_id, output)
    manifest = json.loads((output / "modal_run.json").read_text())
    report(output, manifest)
    print(f"Downloaded results: {output}", flush=True)
    return 0


def cancel_pending(pending, volume, run_id):
    for item, call in pending:
        item["status"] = "cancelled"
        try:
            call.cancel()
        except Exception as exc:
            item["error"] = str(exc)
    # A cancelled call can report completion before remote cleanup commits.
    # Keep the attached app alive until its completion markers are visible.
    deadline = time.monotonic() + 45
    remaining = list(pending)
    while remaining and time.monotonic() < deadline:
        try:
            committed = {entry.path for entry in volume.listdir(run_id, recursive=True)}
            remaining = [
                (item, call)
                for item, call in remaining
                if (
                    f"{run_id}/{item['coordinator']}/run_{item['repeat']}"
                    "/completion.json"
                )
                not in committed
            ]
        except Exception:
            pass
        if remaining:
            time.sleep(1)
    for item, call in remaining:
        try:
            call.cancel(terminate_containers=True)
        except Exception as exc:
            item["error"] = str(exc)


def run(config, output):
    import modal

    settings = config["modal"]
    run_id = output.name
    app, function, volume = create_app(output / "project.zip", settings)
    manifest = {
        "run_id": run_id,
        "image": settings["image"],
        "gpu": settings["gpu"],
        "trials": trial_matrix(config),
    }
    print(
        f"Modal run: {run_id}\nResults volume: {settings['results_volume']}/{run_id}",
        flush=True,
    )
    save_manifest(output, manifest)
    with volume.batch_upload() as upload:
        for name in ["config.yaml", "project.zip", "project.sha256", "modal_run.json"]:
            upload.put_file(output / name, f"{run_id}/{name}")
    pending = []
    downloaded = False
    with stopping() as stop:
        try:
            with modal.enable_output(), app.run(detach=False):
                manifest["app_id"] = app.app_id
                functions = {}
                try:
                    # Spawn every trial before waiting: the matrix runs in parallel.
                    for item in manifest["trials"]:
                        if stop.is_set():
                            break
                        gpu = (
                            settings["gpu"].split(":", 1)[0] + ":1"
                            if item["coordinator"] == "single_worker"
                            else settings["gpu"]
                        )
                        if gpu not in functions:
                            functions[gpu] = function.with_options(gpu=gpu)
                        try:
                            call = functions[gpu].spawn(
                                config, run_id, item["coordinator"], item["repeat"]
                            )
                            item.update(
                                status="submitted", gpu=gpu, call_id=call.object_id
                            )
                            pending.append((item, call))
                        except Exception as exc:
                            item.update(status="failed", error=str(exc))
                        save_manifest(output, manifest)
                    while pending and not stop.is_set():
                        for item, call in pending[:]:
                            try:
                                call.get(timeout=0)
                            except TimeoutError:
                                continue
                            except Exception as exc:
                                item.update(status="failed", error=str(exc))
                            else:
                                item["status"] = "ok"
                            pending.remove((item, call))
                            save_manifest(output, manifest)
                        if pending:
                            stop.wait(0.5)
                finally:
                    if pending:
                        cancel_pending(pending, volume, run_id)
        except Exception as exc:
            manifest["error"] = str(exc)
            print(f"Modal run failed: {exc}", flush=True)
        finally:
            for item in manifest["trials"]:
                if item["status"] in {"pending", "submitted"}:
                    item["status"] = "cancelled" if stop.is_set() else "failed"
            save_manifest(output, manifest)
            try:
                with volume.batch_upload(force=True) as upload:
                    upload.put_file(
                        output / "modal_run.json", f"{run_id}/modal_run.json"
                    )
                download_files(volume, run_id, output)
                downloaded = True
            except Exception as exc:
                print(
                    f"Download failed: {exc}. "
                    f"Set modal.download_run: {run_id} to retry.",
                    flush=True,
                )
            records = report(output, manifest)
        if stop.is_set():
            return 130
    return 0 if downloaded and all(r["status"] == "ok" for r in records) else 1
