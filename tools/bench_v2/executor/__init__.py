"""Execute supplied commands; configuration and measurements belong to callers."""

import subprocess

from .processes import logged_process, servers


def execute(specifications, command, log_path, environment, trial_report):
    """Start all supplied services together, run the client, then stop services.

    The CLI includes ICP in specifications only when required. The report owns
    monitors, result parsing, timing, and persistence, including failed runs.
    """
    with (
        trial_report,
        servers(specifications),
        trial_report.query(),
        logged_process(command, log_path, **environment) as process,
    ):
        returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
