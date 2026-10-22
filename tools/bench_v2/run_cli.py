"""Run with: python -m tools.bench_v2.run_cli"""

from .artifacts import prepare_run
from .configuration import ROOT, load_config
from .providers import get_provider


def main():
    config = load_config()
    prepared = prepare_run(config, ROOT)
    return get_provider(config.provider).run(prepared)


if __name__ == "__main__":
    raise SystemExit(main())
