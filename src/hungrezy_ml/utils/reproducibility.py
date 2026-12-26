"""Reproducibility helpers.

Rule for the project: never use global random state (np.random.rand, random.random) in
library code. Create a Generator with `make_rng(seed)` and pass it in explicitly. Two
experiments with the same seed then produce the same splits, samples and model inits.
"""

from __future__ import annotations

import random

import numpy as np

from hungrezy_ml.config import DEFAULT_SEED


def make_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Return an independent NumPy Generator (PCG64) for the given seed."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    return np.random.default_rng(seed)


def seed_everything(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Seed the global RNGs that third-party code might still use, and return a Generator.

    PyTorch seeding is added here in the phase that introduces PyTorch.
    """
    rng = make_rng(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 — only for third-party code that uses the legacy API
    return rng
