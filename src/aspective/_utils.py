"""Helpers shared across modules."""

from numbers import Integral

import numpy as np


def _grid(values, low, high, base=10.0):
    """A candidate grid: ``values`` points log-spaced from ``base**low`` to ``base**high``,
    or ``values`` itself when it is a sequence."""
    if isinstance(values, Integral):
        return np.logspace(low, high, values, base=base)
    return np.asarray(values, dtype=float)
