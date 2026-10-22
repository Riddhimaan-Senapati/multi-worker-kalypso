#!/usr/bin/env python3
"""Read config.yaml and delegate the run to its execution provider."""

import sys
from pathlib import Path


def main():
    if len(sys.argv) != 1:
        raise SystemExit(
            "Edit tools/bench_v2/config.yaml; this command accepts no arguments."
        )
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.bench_v2.configuration import ROOT, load_config
    from tools.bench_v2.providers import get_provider

    config = load_config()
    return get_provider(config["provider"]).run(config, ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
