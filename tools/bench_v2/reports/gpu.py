"""Sample physical GPU utilization and framebuffer memory with nvidia-smi."""

import csv
import io
import json
import statistics
import subprocess
import time
from contextlib import contextmanager
from threading import Event, Thread

from matplotlib.figure import Figure

FIELDS = (
    "index",
    "uuid",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "power.draw",
)
KEYS = (
    "gpu_index",
    "gpu_uuid",
    "gpu_utilization_pct",
    "memory_utilization_pct",
    "memory_used_mib",
    "memory_total_mib",
    "temperature_c",
    "power_w",
)


def gpu_snapshot():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=" + ",".join(FIELDS),
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    devices = []
    for values in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
        row = dict(zip(KEYS[:2], (v.strip() for v in values[:2])))
        for key, value in zip(KEYS[2:], values[2:]):
            try:
                row[key] = float(value)
            except ValueError:
                row[key] = None  # Some devices do not expose power/temperature.
        devices.append(row)
    return devices


@contextmanager
def gpu_monitor(path, interval=1.0):
    """Capture startup, query, and shutdown; CPU-only runs record unavailability."""
    stop = Event()
    samples = []
    started = time.monotonic()

    with path.open("w") as log:

        def capture():
            sample = {"elapsed_sec": time.monotonic() - started, "devices": []}
            try:
                sample["devices"] = gpu_snapshot()
            except (OSError, subprocess.SubprocessError) as exc:
                sample["error"] = str(exc)
            samples.append(sample)
            log.write(json.dumps(sample) + "\n")
            log.flush()
            return "error" not in sample

        available = capture()

        def monitor():
            while not stop.wait(interval):
                capture()

        thread = Thread(target=monitor) if available else None
        if thread:
            thread.start()
        try:
            yield samples
        finally:
            stop.set()
            if thread:
                thread.join()
                capture()


def report_gpu(output, records):
    """Export raw samples, per-trial summaries, and utilization/memory timelines."""
    rows, summaries = [], []
    for record in records:
        identity = {k: record[k] for k in ("coordinator", "run_id", "status")}
        devices = {}
        for sample in record.get("gpu_samples", []):
            for device in sample["devices"]:
                row = {**identity, "elapsed_sec": sample["elapsed_sec"], **device}
                rows.append(row)
                devices.setdefault(device["gpu_uuid"], []).append(row)
        for uuid, samples in devices.items():
            summary = {**identity, "gpu_uuid": uuid, "samples": len(samples)}
            for key in KEYS[2:]:
                values = [s[key] for s in samples if s.get(key) is not None]
                summary["avg_" + key] = statistics.mean(values) if values else None
                summary["peak_" + key] = max(values) if values else None
            summaries.append(summary)
    for filename, data in [("gpu_samples.csv", rows), ("gpu_summary.csv", summaries)]:
        if data:
            with (output / filename).open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    (output / "gpu_summary.json").write_text(json.dumps(summaries, indent=2))
    if rows:
        fig = Figure(figsize=(12, 8), layout="constrained")
        axes = fig.subplots(2, 1, sharex=True)
        for record in records:
            selected = [
                r
                for r in rows
                if all(r[k] == record[k] for k in ("coordinator", "run_id"))
            ]
            for uuid in dict.fromkeys(r["gpu_uuid"] for r in selected):
                samples = [r for r in selected if r["gpu_uuid"] == uuid]
                label = (
                    f"{record['coordinator']} / run {record['run_id']} / "
                    f"GPU {samples[0]['gpu_index']}"
                )
                if record["status"] != "ok":
                    label += " (partial)"
                for ax, key in zip(axes, ("gpu_utilization_pct", "memory_used_mib")):
                    ax.plot(
                        [s["elapsed_sec"] for s in samples],
                        [s.get(key) for s in samples],
                        label=label,
                    )
        axes[0].set(ylabel="GPU utilization (%)", ylim=(0, 105))
        axes[1].set(
            ylabel="GPU memory used (MiB)", xlabel="Seconds since service startup"
        )
        axes[0].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
        fig.suptitle("Physical GPU utilization and memory (startup through shutdown)")
        fig.savefig(output / "gpu_usage.png", dpi=150)
        fig.savefig(output / "gpu_usage.svg")
    with (output / "summary.md").open("a") as summary:
        summary.write("\n## GPU utilization and memory\n\n")
        if not rows:
            summary.write(
                "GPU measurements unavailable "
                "(nvidia-smi missing or no accessible GPU).\n"
            )
            return
        summary.write(
            "See [GPU timelines](gpu_usage.png), gpu_samples.csv and gpu_summary.csv "
            "for utilization, memory used/total, memory-controller activity, "
            "temperature, and power. Summaries contain sampled means and peaks.\n\n"
            "Sampling covers service startup through shutdown, at one second plus "
            "nvidia-smi execution time. Values describe all visible physical GPUs, "
            "including other processes sharing a GPU. Memory is framebuffer usage "
            "in MiB; memory utilization (%) measures memory-controller activity. "
            "CPU RAM is not measured. Short spikes may fall between samples.\n"
        )
