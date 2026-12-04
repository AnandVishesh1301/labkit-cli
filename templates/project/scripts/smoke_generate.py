"""CLI: python -m scripts.smoke_generate --cell <cell.yaml>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pipelines.smoke_generate as smoke_generate
from {{package}}.config import ConfigError, load_config
from {{package}}.utils.logging_setup import setup_logging
from {{package}}.utils.run_io import IdentityDriftError


def main() -> int:
    """Parse args, load config, run the pipeline; exit 2 on contract errors."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", type=Path, required=True)
    setup_logging()
    try:
        smoke_generate.run(load_config(ap.parse_args().cell))
    except (ConfigError, IdentityDriftError) as err:
        print(f"contract error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
