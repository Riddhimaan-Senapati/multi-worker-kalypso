"""Prepare benchmark output directories and preserve the saved run settings."""

import os
import shutil
from datetime import datetime

from bench_v2.reports.layout import data_path
from bench_v2.settings import OUTPUT_ROOT

from .constants import LAST_RUN_PATH


def prepare_output_directory():
    """Create the output directory and copy settings for a local run."""
    output = (
        OUTPUT_ROOT
        if os.environ.get("KALYPSO_TRIAL")
        else OUTPUT_ROOT / datetime.now().strftime("result-%Y_%m_%d_%H_%M_%S")
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("KALYPSO_TRIAL"):
        shutil.copyfile(LAST_RUN_PATH, data_path(output, "run.yaml"))
    return output
