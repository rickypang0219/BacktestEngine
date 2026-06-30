"""Numba state machines shared by the vectorized baseline strategies."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def zscore_update_positions(
    positions: np.ndarray,
    long_entry: np.ndarray,
    short_entry: np.ndarray,
    long_exit: np.ndarray,
    short_exit: np.ndarray,
) -> None:
    """Update a flat/long/short state machine without direct reversals."""
    for i in range(1, len(positions)):
        previous = positions[i - 1]
        if previous == 0.0:
            if long_entry[i]:
                positions[i] = 1.0
            elif short_entry[i]:
                positions[i] = -1.0
        elif previous == 1.0:
            positions[i] = 0.0 if long_exit[i] else 1.0
        else:
            positions[i] = 0.0 if short_exit[i] else -1.0


@njit(cache=True)
def threshold_update_positions(
    positions: np.ndarray,
    long_entry: np.ndarray,
    short_entry: np.ndarray,
    long_exit: np.ndarray,
    short_exit: np.ndarray,
) -> None:
    """Entry-first state machine used by min-max, MA, robust and ROC models."""
    for i in range(1, len(positions)):
        if long_entry[i]:
            positions[i] = 1.0
        elif short_entry[i]:
            positions[i] = -1.0
        else:
            positions[i] = positions[i - 1]

        if (positions[i] == 1.0 and long_exit[i]) or (
            positions[i] == -1.0 and short_exit[i]
        ):
            positions[i] = 0.0


# Compatibility names matching the original accelerated model functions. They
# intentionally share one implementation because their transition rules are
# identical.
min_max_update_positions = threshold_update_positions
ma_diff_update_positions = threshold_update_positions
robust_update_positions = threshold_update_positions
roc_update_positions = threshold_update_positions


@njit(cache=True)
def percentile_update_positions(
    positions: np.ndarray,
    values: np.ndarray,
    upper_percentile: np.ndarray,
    lower_percentile: np.ndarray,
    median_percentile: np.ndarray,
    period: int,
) -> None:
    """Enter at rolling tails and exit at the rolling median.

    The original implementation contained direct-reversal branches after the
    median exit checks. Those branches were unreachable because lower <= median
    <= upper, so this function states the effective behavior explicitly.
    """
    for i in range(period, len(values)):
        previous = positions[i - 1]
        if previous == 0.0:
            if values[i] > upper_percentile[i]:
                positions[i] = 1.0
            elif values[i] < lower_percentile[i]:
                positions[i] = -1.0
        elif previous == 1.0:
            positions[i] = 0.0 if values[i] <= median_percentile[i] else 1.0
        else:
            positions[i] = 0.0 if values[i] >= median_percentile[i] else -1.0


__all__ = [
    "zscore_update_positions",
    "threshold_update_positions",
    "min_max_update_positions",
    "percentile_update_positions",
    "ma_diff_update_positions",
    "robust_update_positions",
    "roc_update_positions",
]
