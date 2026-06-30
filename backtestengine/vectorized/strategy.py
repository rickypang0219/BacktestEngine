"""Strategies turn price data into a target-position array (vectorized).

A strategy returns ``positions`` of shape ``(n,)`` in ``[-1, 1]``, where
``positions[i]`` is the desired exposure decided using data **up to and
including bar i**. The engine then earns ``positions[i]`` over the bar i -> i+1
return, so there is no lookahead as long as the position array is causal
(rolling windows end at i, state machines read i-1).

``param_space`` declares the grid that ``Backtest.optimize`` sweeps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from .data import DataHandler


class Strategy(ABC):
    """Base class. Subclasses implement :meth:`generate_positions` and may
    declare a :attr:`param_space` (``{name: [values...]}``) for optimization."""

    #: default parameter grid swept by ``Backtest.optimize`` when none is given
    param_space: dict[str, Sequence] = {}

    def __init__(self, **params) -> None:
        self.params = params

    def _resolve(self, overrides: dict) -> dict:
        return {**self.params, **overrides}

    @abstractmethod
    def generate_positions(self, data: "DataHandler", **overrides) -> np.ndarray:
        """Return target positions in [-1, 1], shape ``(data.n,)``."""

    def __repr__(self) -> str:
        kv = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{type(self).__name__}({kv})"


# --------------------------------------------------------------------------- #
@njit(cache=True)
def _zscore_state_machine(z: np.ndarray, threshold: float) -> np.ndarray:
    """Long when z > thr, exit long when z <= 0; short when z < -thr, exit
    short when z >= 0. Mirrors the event-driven ZScoreStrategy."""
    n = len(z)
    pos = np.zeros(n)
    for i in range(1, n):
        prev = pos[i - 1]
        if prev == 0.0:
            if z[i] > threshold:
                pos[i] = 1.0
            elif z[i] < -threshold:
                pos[i] = -1.0
        elif prev == 1.0:
            pos[i] = 0.0 if z[i] <= 0.0 else 1.0
        else:  # prev == -1
            pos[i] = 0.0 if z[i] >= 0.0 else -1.0
    return pos


class ZScoreStrategy(Strategy):
    """Mean-reversion-style rolling z-score strategy."""

    param_space = {
        "window": [10, 20, 30, 40, 60],
        "threshold": [1.0, 1.5, 2.0, 2.5, 3.0],
    }

    def __init__(
        self, window: int = 20, threshold: float = 2.0, factor_col: str = "close"
    ) -> None:
        super().__init__(window=window, threshold=threshold)
        self.factor_col = factor_col

    def zscore(self, data: "DataHandler", window: int) -> np.ndarray:
        factor = data.df[self.factor_col]
        mean = factor.rolling_mean(window_size=window).to_numpy()
        std = factor.rolling_std(window_size=window).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (factor.to_numpy() - mean) / std
        return np.where((std == 0) | np.isnan(z), 0.0, z)

    def generate_positions(self, data: "DataHandler", **overrides) -> np.ndarray:
        p = self._resolve(overrides)
        z = self.zscore(data, int(p["window"]))
        return _zscore_state_machine(z, float(p["threshold"]))


class MACrossStrategy(Strategy):
    """Moving-average crossover: long when fast MA > slow MA, else short."""

    param_space = {
        "fast": [5, 10, 20, 30],
        "slow": [50, 100, 150, 200],
    }

    def __init__(
        self, fast: int = 20, slow: int = 100, factor_col: str = "close"
    ) -> None:
        super().__init__(fast=fast, slow=slow)
        self.factor_col = factor_col

    def generate_positions(self, data: "DataHandler", **overrides) -> np.ndarray:
        p = self._resolve(overrides)
        fast, slow = int(p["fast"]), int(p["slow"])
        if fast >= slow:
            return np.zeros(data.n)  # invalid combo -> flat
        factor = data.df[self.factor_col]
        fast_ma = factor.rolling_mean(window_size=fast).to_numpy()
        slow_ma = factor.rolling_mean(window_size=slow).to_numpy()
        pos = np.sign(fast_ma - slow_ma)
        return np.where(np.isnan(pos), 0.0, pos)
