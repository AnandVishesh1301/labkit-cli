"""Seed every RNG a cell uses."""

from __future__ import annotations

import os
import random


def seed_everything(seed: int) -> None:
    """Seed python, numpy (if installed) and torch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
