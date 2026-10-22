#!/usr/bin/env python3
"""Read config.yaml and delegate the run to its execution provider."""
from tools.bench_v2.configuration import ROOT, load_config
from tools.bench_v2.providers import get_provider

def main():
    config = load_config()
    return get_provider(config["provider"]).run(config, ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
