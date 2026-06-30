"""Strategies emit a target position per bar from data available up to that bar."""

from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit


@njit(cache=True)
def zscore_update_positions(
    position: np.ndarray,
    long_entry: np.ndarray,
    short_entry: np.ndarray,
    long_exit: np.ndarray,
    short_exit: np.ndarray,
) -> None:
    for i in range(1, len(position)):
        if position[i - 1] == 0:
            if long_entry[i]:
                position[i] = 1
            elif short_entry[i]:
                position[i] = -1
        elif position[i - 1] == 1:
            if long_exit[i]:
                position[i] = 0
            else:
                position[i] = 1
        elif position[i - 1] == -1:
            if short_exit[i]:
                position[i] = 0
            else:
                position[i] = -1


class Strategy:
    """Base class. Subclasses precompute a target-position array (vectorised,
    numba-accelerated) which the event loop consumes bar by bar via
    `on_bar(i)` — signal at bar i uses only data up to and including bar i."""

    def __init__(self, data: pl.DataFrame, factor_col: str = "close") -> None:
        self.data = data
        self.timestamp = data["timestamp"]
        self.factor = data[factor_col]
        self._target = np.zeros(len(data))

    def compute_signals(self) -> None:
        raise NotImplementedError

    def on_bar(self, bar_index: int) -> float:
        return self._target[bar_index]

    def trade_info(self) -> pl.DataFrame:
        return pl.DataFrame(
            {"timestamp": self.timestamp, "signal_position": self._target}
        )


class ZScoreStrategy(Strategy):
    """Mean-reversion-style z-score strategy.

    Long when z > threshold, exit long when z <= 0.
    Short when z < -threshold, exit short when z >= 0.
    """

    def __init__(
        self,
        data: pl.DataFrame,
        window: int = 20,
        threshold: float = 1.5,
        factor_col: str = "close",
    ) -> None:
        super().__init__(data, factor_col)
        self.window = window
        self.threshold = threshold
        self.zscore = np.zeros(len(data))

    def compute_signals(self) -> None:
        rolling_mean = self.factor.rolling_mean(window_size=self.window).to_numpy()
        rolling_std = self.factor.rolling_std(window_size=self.window).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (self.factor.to_numpy() - rolling_mean) / rolling_std
        z = np.where((rolling_std == 0) | np.isnan(z), 0.0, z)
        self.zscore = z

        long_entry = (z > self.threshold).astype(np.int64)
        long_exit = (z <= 0).astype(np.int64)
        short_entry = (z < -self.threshold).astype(np.int64)
        short_exit = (z >= 0).astype(np.int64)

        position = np.zeros(len(z))
        zscore_update_positions(
            position, long_entry, short_entry, long_exit, short_exit
        )
        self._target = position
