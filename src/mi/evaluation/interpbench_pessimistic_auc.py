"""Sort ROC points and remove points that make the curve decrease, as InterpBench does.

The code comes from ``interp_utils/circuit_discovery/pessimistic_roc.py`` in
``FlyingPumba/InterpBench@ecdaabd14e6f02e3f5fb271f1f23de09cafc4d6f``.
The pinned InterpBench version does not include this file, so the module copies
the function that prepares the ROC points.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def make_monotonically_increasing(
    xs: Sequence[float],
    ys: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the kept and removed x and y coordinates of a monotone ROC curve."""

    indices = np.lexsort((ys, xs))
    new_xs = list(np.asarray(xs, dtype=np.float64)[indices])
    new_ys = list(np.asarray(ys, dtype=np.float64)[indices])
    current_idx = 0
    removed_xs: list[float] = []
    removed_ys: list[float] = []
    while current_idx < len(new_ys) - 1:
        if new_ys[current_idx] > new_ys[current_idx + 1]:
            removed_xs.append(new_xs.pop(current_idx + 1))
            removed_ys.append(new_ys.pop(current_idx + 1))
        else:
            current_idx += 1
    if not bool(np.all(np.diff(new_xs) >= 0)):
        raise AssertionError("not sorted")
    if not bool(np.all(np.diff(new_ys) >= 0)):
        raise AssertionError("not sorted")
    return (
        np.asarray(new_xs, dtype=np.float64),
        np.asarray(new_ys, dtype=np.float64),
        np.asarray(removed_xs, dtype=np.float64),
        np.asarray(removed_ys, dtype=np.float64),
    )
