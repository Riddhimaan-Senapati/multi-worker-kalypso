"""Load, validate, and save benchmark run settings."""

import argparse
from pathlib import Path

import yaml

from .constants import LAST_RUN_PATH, SETTING_COMMENTS


def load_config(source):
    """Read a settings mapping from a YAML/JSON file or inline text."""
    config = yaml.safe_load(
        source
        if source.lstrip().startswith(("{", "[")) or "\n" in source or ": " in source
        else Path(source).read_text()
    )
    if not isinstance(config, dict):
        raise ValueError("config must be a YAML mapping")
    return config


def validate_config(config, parser):
    """Check saved settings against the configured command-line arguments."""
    actions = {
        action.dest: action
        for action in parser._actions
        if action.dest not in {"help", "config", "rerun", "non_interactive"}
    }
    for key, value in config.items():
        if key not in actions:
            raise ValueError(f"unknown config key: {key}")
        action = actions[key]
        expected = (
            dict
            if key == "model_args"
            else action.type
            or (
                bool
                if isinstance(
                    action,
                    (argparse.BooleanOptionalAction, argparse._StoreTrueAction),
                )
                else str
            )
        )
        valid = (
            type(value) in (int, float)
            if expected is float
            else type(value) is expected
        )
        if not valid:
            raise ValueError(f"{key} must be {expected.__name__}")
        if expected is float:
            config[key] = float(value)
        if action.choices and value not in action.choices:
            raise ValueError(f"{key} must be one of {action.choices}")


def save_last_run(settings):
    sections = [
        "# Last execution settings. Edit values, then run: python run_cli.py --rerun"
    ]
    for name, value in settings.items():
        comment = "\n".join("# " + line for line in SETTING_COMMENTS[name].splitlines())
        sections.append(
            comment + "\n" + yaml.safe_dump({name: value}, sort_keys=False).rstrip()
        )
    LAST_RUN_PATH.write_text("\n\n".join(sections) + "\n")
