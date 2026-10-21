#!/usr/bin/env python3
"""Launch detached Modal benchmarks and recover/sync their results locally."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from uuid import uuid4

from modal.exception import NotFoundError

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "kalypso-benchmark-results"
try:
    from .modal_project import image_reference
    from .upload_project import create_archive
except ImportError:
    from modal_project import image_reference
    from upload_project import create_archive
RUN_PATTERN = r"\d{8}T\d{6}Z-[0-9a-f]{8}"
APP_PATTERN = r"ap-[A-Za-z0-9]+"


def modal_command(*args):
    return [sys.executable, "-u", "-m", "modal", *args]


def cli(*args):
    result = subprocess.run(
        modal_command(*args), cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def resolve_run(reference):
    if re.fullmatch(RUN_PATTERN, reference):
        return reference, None
    match = re.search(APP_PATTERN, reference)
    if not match:
        raise ValueError("Informe um run ID, um app ID ap-... ou o link do Modal.")
    app_id = match.group()
    logs = cli("app", "logs", app_id, "--search", "Results volume:", "--tail", "50")
    match = re.search(rf"Results volume:\s*{VOLUME}/({RUN_PATTERN})", logs)
    if not match:
        raise ValueError(f"Run ID não encontrado nos logs de {app_id}.")
    return match.group(1), app_id


def download_run(run_id, volume=None):
    """Replace individual files atomically; interrupted downloads keep old copies."""
    import modal
    from modal.types import FileEntryType

    destination = ROOT / "results/modal" / run_id
    destination.mkdir(parents=True, exist_ok=True)
    state_path = destination / ".download-state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    volume = volume if volume is not None else modal.Volume.from_name(VOLUME)
    updated = 0
    entries = volume.listdir(run_id, recursive=True)
    if not entries:
        raise FileNotFoundError(f"Resultados ainda não disponíveis: {run_id}")
    for entry in entries:
        relative = PurePosixPath(entry.path).relative_to(run_id)
        if ".." in relative.parts:
            raise ValueError(f"Caminho remoto inválido: {entry.path}")
        target = destination.joinpath(*relative.parts)
        if entry.type == FileEntryType.DIRECTORY:
            target.mkdir(parents=True, exist_ok=True)
            continue
        if entry.type != FileEntryType.FILE:
            continue
        if (
            target.name == "summary.md"
            and (target.parent / ".recovered-report.json").exists()
        ):
            # A saved local recovery will be replaced by the remote report below.
            state.pop(relative.as_posix(), None)
        signature = [entry.mtime, entry.size]
        key = relative.as_posix()
        if (
            state.get(key) == signature
            and target.is_file()
            and target.stat().st_size == entry.size
        ):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=".download-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                volume.read_file_into_fileobj(entry.path, stream)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        if target.name == "summary.md":
            (target.parent / ".recovered-report.json").unlink(missing_ok=True)
        state[key] = signature
        write_json(state_path, state)
        updated += 1
    print(
        f"[{datetime.now():%H:%M:%S}] {updated} arquivo(s) atualizado(s): "
        f"{destination}",
        flush=True,
    )
    return destination


def app_state(app_id):
    apps = json.loads(cli("app", "list", "--json"))
    return next((app["state"] for app in apps if app["app_id"] == app_id), None)


def completion_status(run_id, volume=None):
    """A terminal marker is published only after the remote commits its files."""
    import modal

    volume = volume if volume is not None else modal.Volume.from_name(VOLUME)
    try:
        record = json.loads(b"".join(volume.read_file(f"{run_id}/completion.json")))
    except (NotFoundError, FileNotFoundError):
        return None
    if (
        record.get("run_id") == run_id
        and record.get("results_committed") is True
        and record.get("status") in {"completed", "failed"}
    ):
        return record["status"]
    raise ValueError("Confirmação remota de conclusão inválida")


def stop_app(app_id):
    if app_state(app_id) != "stopped":
        print(f"Encerrando app {app_id} após salvar os resultados...", flush=True)
        cli("app", "stop", "--yes", app_id)
    if app_state(app_id) != "stopped":
        raise RuntimeError(
            f"App {app_id} ainda está encerrando; vou verificar novamente."
        )
    print(f"App {app_id}: stopped", flush=True)


def remote_status(destination):
    path = destination / "run.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text()).get("status")
    except json.JSONDecodeError:
        return None  # A live snapshot may catch a file being rewritten.


def recover_summary(destination):
    """Recover reports from finished queries if a hard kill skipped finalization."""
    import run_and_report_benchmarks as benchmark

    for folder in destination.glob("result-*"):
        marker = folder / ".recovered-report.json"
        if not folder.is_dir() or (
            (folder / "summary.md").exists() and not marker.exists()
        ):
            continue
        records = []
        for path in sorted(folder.glob("*/run_*_metrics.json")):
            records.append(json.loads(path.read_text()))
        if not records or not (folder / "config.json").exists():
            continue
        config = json.loads((folder / "config.json").read_text())
        runtimes = {}
        for record in records:
            if record["status"] == "ok":
                runtimes.setdefault(record["coordinator"], []).append(
                    record["runtime_sec"]
                )
        benchmark.report(
            folder,
            runtimes,
            config["model"],
            benchmark=config.get("benchmark", "biodex"),
        )
        benchmark.report_workers(
            folder, records, benchmark=config.get("benchmark", "biodex")
        )
        benchmark.report_scheduler(folder, records)
        with (folder / "summary.md").open("a") as summary:
            summary.write(
                "\nPartial report recovered locally from saved per-query records. "
                "Queries interrupted before their final record was saved "
                "are excluded.\n"
            )
        write_json(marker, {"source": "saved per-query records", "partial": True})
        print(f"Resumo parcial recuperado: {folder / 'summary.md'}", flush=True)


def launch(run_id, arguments, destination, wake, metadata):
    command = modal_command(
        "run",
        "--detach",
        "tools/run_modal_benchmarks.py",
        *arguments,
        "--run-id",
        run_id,
        "--no-download",
    )
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
        env={
            **os.environ,
            "KALYPSO_MODAL_IMAGE": metadata.get("image", image_reference(ROOT)),
            "KALYPSO_PROJECT_ARCHIVE": str(destination / "project.tar.gz"),
        },
    )

    def logs():
        try:
            with process.stdout, (destination / "launcher.log").open("a") as log:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    if "KALYPSO_RUN_FINISHED" in line:
                        wake.set()
                    match = re.search(APP_PATTERN, line)
                    if match and not metadata.get("app_id"):
                        metadata["app_id"] = match.group()
                        write_json(destination / ".local-run.json", metadata)
        finally:
            process.wait()
            wake.set()

    thread = threading.Thread(target=logs, daemon=True)
    thread.start()
    return process, thread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--download-only",
        metavar="ID_OR_URL",
        help="Baixar uma execução existente e sair.",
    )
    group.add_argument(
        "--watch",
        metavar="ID_OR_URL",
        help="Retomar downloads de uma execução existente.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=300,
        help="Intervalo entre downloads, em segundos (300).",
    )
    args, forwarded = parser.parse_known_args(argv)
    if args.interval <= 0:
        parser.error("--interval precisa ser positivo")
    if (args.download_only or args.watch) and forwarded:
        parser.error("Opções do benchmark só podem ser usadas ao iniciar uma execução.")
    if any(
        arg.split("=", 1)[0] in {"--run-id", "--download", "--no-download"}
        for arg in forwarded
    ):
        parser.error("O script gerencia --run-id e --download automaticamente.")
    reference = args.download_only or args.watch
    run_id, app_id = (
        resolve_run(reference)
        if reference
        else (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid4().hex[:8],
            None,
        )
    )
    destination = ROOT / "results/modal" / run_id
    destination.mkdir(parents=True, exist_ok=True)
    metadata_path = destination / ".local-run.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if app_id:
        metadata["app_id"] = app_id
    metadata["run_id"] = run_id
    write_json(metadata_path, metadata)
    print(f"Run ID: {run_id}\nResultados: {destination}", flush=True)
    if args.download_only:
        download_run(run_id)
        recover_summary(destination)
        return 0

    if not args.watch:
        metadata["image"] = image_reference(ROOT)
        metadata["source_sha256"] = create_archive(ROOT, destination / "project.tar.gz")
        write_json(metadata_path, metadata)

    wake = threading.Event()
    process, log_thread = (
        (None, None)
        if args.watch
        else launch(run_id, forwarded, destination, wake, metadata)
    )
    print(
        f"Downloads a cada {args.interval:g}s. Ctrl+C encerra o acompanhamento local.",
        flush=True,
    )
    print(f"Para retomar: ./run_modal.sh --watch {run_id}", flush=True)
    next_download = 0.0
    try:
        while True:
            completion = None
            try:
                completion = completion_status(run_id)
            except Exception as exc:
                print(f"Confirmação de conclusão indisponível: {exc}", flush=True)
            launcher_exited = process is not None and process.poll() is not None
            stopped = False
            if (
                completion is None
                and (process is None or launcher_exited)
                and metadata.get("app_id")
            ):
                try:
                    stopped = app_state(metadata["app_id"]) == "stopped"
                except Exception as exc:
                    print(f"Estado do app indisponível: {exc}", flush=True)
            downloaded = False
            missing = False
            if (
                time.monotonic() >= next_download
                or completion
                or launcher_exited
                or stopped
            ):
                try:
                    download_run(run_id)
                    downloaded = True
                except Exception as exc:
                    missing = isinstance(exc, (FileNotFoundError, NotFoundError))
                    print(
                        "Aguardando resultados no volume..."
                        if missing
                        else f"Download indisponível; vou tentar novamente: {exc}",
                        flush=True,
                    )
                next_download = time.monotonic() + args.interval
            status = remote_status(destination) if downloaded else None
            # Legacy run.json alone is not a commit confirmation. Only trust it
            # after our launching CLI exits, or when the app is already stopped.
            launcher_succeeded = launcher_exited and process.returncode == 0
            terminal = completion or (status if launcher_succeeded else None)
            if stopped and missing:
                print("App encerrado sem arquivos disponíveis no volume.", flush=True)
                return 1
            if downloaded and (terminal in {"completed", "failed"} or stopped):
                if not metadata.get("app_id"):
                    print(
                        "App ID indisponível; use --watch com o link do app "
                        "para encerrá-lo.",
                        flush=True,
                    )
                    return 1
                try:
                    stop_app(metadata["app_id"])
                except Exception as exc:
                    print(
                        f"Não foi possível confirmar o encerramento: {exc}", flush=True
                    )
                else:
                    recover_summary(destination)
                    print(
                        f"Execução encerrada; resultados baixados em {destination}",
                        flush=True,
                    )
                    return 0 if (terminal or status) == "completed" else 1
            if launcher_exited and not metadata.get("app_id"):
                return process.returncode or 1
            # Check completion promptly without downloading the folder every time.
            wake.wait(min(5, max(0, next_download - time.monotonic())))
            wake.clear()
    except KeyboardInterrupt:
        print(
            "\nAcompanhamento encerrado. Para retomar: "
            f"./run_modal.sh --watch {run_id}",
            flush=True,
        )
        return 130
    finally:
        # Stop only the local CLI. --detach keeps submitted remote work alive.
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if log_thread is not None:
            log_thread.join(timeout=5)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
