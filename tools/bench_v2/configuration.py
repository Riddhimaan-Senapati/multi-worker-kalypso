"""Read the user YAML once and return validated configuration."""

from pathlib import Path

import yaml

from .config_validation import validate_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "tools/bench_v2/config.yaml"


def load_config(path=CONFIG_PATH):
    return validate_config(yaml.safe_load(path.read_text()))
