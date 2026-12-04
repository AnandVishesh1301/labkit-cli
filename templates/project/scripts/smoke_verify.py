"""CLI: python -m scripts.smoke_verify --cell <cell.yaml>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pipelines.smoke_verify as smoke_verify
from {{package}}.config import ConfigError, load_config
from {{package}}.utils.logging_setup import setup_logging


def main() -> int:
    """Parse args, load config, run; exit 2 if the upstream gate fails."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", type=Path, required=True)
    setup_logging()
    try:
        smoke_verify.run(load_config(ap.parse_args().cell))
    except (ConfigError, smoke_verify.GateError) as err:
        print(f"gate failed: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
