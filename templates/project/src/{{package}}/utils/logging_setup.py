"""Configure loguru once per script."""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logging(log_file: Path | None = None, level: str = "INFO") -> None:
    """Log to stderr (captured by the labkit runner) and optionally a file."""
    logger.remove()
    logger.add(sys.stderr, level=level)
    if log_file is not None:
        logger.add(log_file, level=level)
