"""Recover final reports from persisted trial measurements."""

import json


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def recover_summary(destination):
    """Recover reports from finished queries if a hard kill skipped finalization."""
    from . import aggregate_trials, report, report_gpu, report_scheduler, report_workers

    combined = None
    manifest_path = destination / "run.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        combined = destination / "result-parallel"
        marker = combined / ".recovered-report.json"
        if (
            manifest.get("trials")
            and not manifest.get("smoke_test")
            and (
                manifest.get("orchestration") == "local"
                or not (combined / "summary.md").exists()
                or marker.exists()
            )
        ):
            aggregate_trials(destination)
            if manifest.get("status") != "completed":
                with (combined / "summary.md").open("a") as summary:
                    summary.write(
                        "\nPartial report recovered locally from saved trials.\n"
                    )
                write_json(marker, {"source": "saved trial records", "partial": True})
            else:
                marker.unlink(missing_ok=True)

    for folder in destination.rglob("result-*"):
        if folder == combined:
            continue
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
        report(
            folder,
            runtimes,
            config["model"],
            benchmark=config.get("benchmark", "biodex"),
        )
        report_workers(folder, records, benchmark=config.get("benchmark", "biodex"))
        report_scheduler(folder, records)
        report_gpu(folder, records)
        with (folder / "summary.md").open("a") as summary:
            summary.write(
                "\nPartial report recovered locally from saved per-query records. "
                "Queries interrupted before their final record was saved "
                "are excluded.\n"
            )
        write_json(marker, {"source": "saved per-query records", "partial": True})
        print(f"Partial summary recovered: {folder / 'summary.md'}", flush=True)
