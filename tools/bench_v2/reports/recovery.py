"""Rebuild the combined report from downloaded trial measurements."""

import json

from .aggregate import aggregate_trials


def recover_summary(destination):
    manifest = destination / "data/run.json"
    if not manifest.exists():
        manifest = destination / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("trials"):
        aggregate_trials(destination)
