"""Baseline factor strategies for vectorized research and optimization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from .data import DataHandler
from .position_kernels import (
    ma_diff_update_positions,
    min_max_update_positions,
    percentile_update_positions,
    robust_update_positions,
    roc_update_positions,
)
from .strategy import Strategy, ZScoreStrategy


def _factor_values(data: DataHandler, factor_col: str) -> tuple[pl.Series, np.ndarray]:
    if factor_col not in data.df.columns:
        raise ValueError(f"factor column {factor_col!r} is not present in data")
    series = data.df[factor_col]
    values = series.to_numpy().astype(np.float64)
    return series, values


def _validate_period(period: int) -> None:
    if period < 1:
        raise ValueError("period/window must be at least 1")


def _validate_non_negative_threshold(threshold: float) -> None:
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("threshold must be finite and non-negative")


def _threshold_positions(
    long_entry: np.ndarray,
    short_entry: np.ndarray,
    long_exit: np.ndarray,
    short_exit: np.ndarray,
    updater,
) -> np.ndarray:
    positions = np.zeros(len(long_entry), dtype=np.float64)
    updater(positions, long_entry, short_entry, long_exit, short_exit)
    return positions


class MinMaxStrategy(Strategy):
    """Scale a factor into its trailing min/max range and trade the tails."""

    param_space: dict[str, Sequence] = {
        "window": [10, 20, 30, 40, 60],
        "threshold": [0.1, 0.2, 0.3, 0.4],
    }

    def __init__(
        self, window: int = 20, threshold: float = 0.2, factor_col: str = "close"
    ) -> None:
        super().__init__(window=window, threshold=threshold)
        self.factor_col = factor_col

    def generate_positions(self, data: DataHandler, **overrides) -> np.ndarray:
        params = self._resolve(overrides)
        window = int(params["window"])
        threshold = float(params["threshold"])
        _validate_period(window)
        if not 0.0 < threshold < 0.5:
            raise ValueError("min-max threshold must be between 0 and 0.5")

        factor, values = _factor_values(data, self.factor_col)
        rolling_min = factor.rolling_min(window_size=window).to_numpy()
        rolling_max = factor.rolling_max(window_size=window).to_numpy()
        width = rolling_max - rolling_min
        scaled = np.zeros_like(values)
        valid = np.isfinite(width) & (width != 0.0) & np.isfinite(values)
        np.divide(values - rolling_min, width, out=scaled, where=valid)

        return _threshold_positions(
            valid & (scaled > 1.0 - threshold),
            valid & (scaled < threshold),
            scaled <= 0.5,
            scaled >= 0.5,
            min_max_update_positions,
        )


class PercentileStrategy(Strategy):
    """Enter outside rolling quantiles and exit at the rolling median."""

    param_space: dict[str, Sequence] = {
        "period": [10, 20, 30, 40, 60],
        "threshold": [0.1, 0.2, 0.3, 0.4],
    }

    def __init__(
        self, period: int = 20, threshold: float = 0.2, factor_col: str = "close"
    ) -> None:
        super().__init__(period=period, threshold=threshold)
        self.factor_col = factor_col

    def generate_positions(self, data: DataHandler, **overrides) -> np.ndarray:
        params = self._resolve(overrides)
        period = int(params["period"])
        threshold = float(params["threshold"])
        _validate_period(period)
        if not 0.0 < threshold < 0.5:
            raise ValueError("percentile threshold must be between 0 and 0.5")

        factor, values = _factor_values(data, self.factor_col)
        lower = factor.rolling_quantile(
            quantile=threshold + 1e-8,
            window_size=period,
            interpolation="linear",
        ).to_numpy()
        upper = factor.rolling_quantile(
            quantile=1.0 - threshold - 1e-8,
            window_size=period,
            interpolation="linear",
        ).to_numpy()
        median = factor.rolling_quantile(
            quantile=0.5,
            window_size=period,
            interpolation="linear",
        ).to_numpy()

        positions = np.zeros(data.n, dtype=np.float64)
        percentile_update_positions(positions, values, upper, lower, median, period)
        return positions


class MADiffStrategy(Strategy):
    """Trade the normalized distance between a factor and its trailing mean."""

    param_space: dict[str, Sequence] = {
        "window": [10, 20, 30, 40, 60],
        "threshold": [0.01, 0.025, 0.05, 0.1],
    }

    def __init__(
        self, window: int = 20, threshold: float = 0.05, factor_col: str = "close"
    ) -> None:
        super().__init__(window=window, threshold=threshold)
        self.factor_col = factor_col

    def generate_positions(self, data: DataHandler, **overrides) -> np.ndarray:
        params = self._resolve(overrides)
        window = int(params["window"])
        threshold = float(params["threshold"])
        _validate_period(window)
        _validate_non_negative_threshold(threshold)

        factor, values = _factor_values(data, self.factor_col)
        rolling_mean = factor.rolling_mean(window_size=window).to_numpy()
        denominator = np.abs(rolling_mean)
        ma_diff = np.zeros_like(values)
        valid = np.isfinite(denominator) & (denominator != 0.0)
        np.divide(
            values - rolling_mean,
            denominator,
            out=ma_diff,
            where=valid,
        )

        return _threshold_positions(
            ma_diff > threshold,
            ma_diff < -threshold,
            ma_diff <= 0.0,
            ma_diff >= 0.0,
            ma_diff_update_positions,
        )


class RobustStrategy(Strategy):
    """Robust z-score using trailing median and interquartile range."""

    param_space: dict[str, Sequence] = {
        "period": [10, 20, 30, 40, 60],
        "threshold": [0.5, 1.0, 1.5, 2.0],
    }

    def __init__(
        self, period: int = 20, threshold: float = 1.0, factor_col: str = "close"
    ) -> None:
        super().__init__(period=period, threshold=threshold)
        self.factor_col = factor_col

    def generate_positions(self, data: DataHandler, **overrides) -> np.ndarray:
        params = self._resolve(overrides)
        period = int(params["period"])
        threshold = float(params["threshold"])
        _validate_period(period)
        _validate_non_negative_threshold(threshold)

        factor, values = _factor_values(data, self.factor_col)
        upper = factor.rolling_quantile(0.75, window_size=period).to_numpy()
        lower = factor.rolling_quantile(0.25, window_size=period).to_numpy()
        median = factor.rolling_quantile(0.5, window_size=period).to_numpy()
        iqr = upper - lower
        scaled = np.zeros_like(values)
        valid = np.isfinite(iqr) & (iqr != 0.0) & np.isfinite(values)
        np.divide(values - median, iqr, out=scaled, where=valid)

        return _threshold_positions(
            scaled > threshold,
            scaled < -threshold,
            scaled <= 0.0,
            scaled >= 0.0,
            robust_update_positions,
        )


class ROCStrategy(Strategy):
    """Trade trailing rate-of-change normalized by absolute lagged value."""

    param_space: dict[str, Sequence] = {
        "period": [1, 5, 10, 20, 30],
        "threshold": [0.01, 0.025, 0.05, 0.1],
    }

    def __init__(
        self, period: int = 10, threshold: float = 0.05, factor_col: str = "close"
    ) -> None:
        super().__init__(period=period, threshold=threshold)
        self.factor_col = factor_col

    def generate_positions(self, data: DataHandler, **overrides) -> np.ndarray:
        params = self._resolve(overrides)
        period = int(params["period"])
        threshold = float(params["threshold"])
        _validate_period(period)
        _validate_non_negative_threshold(threshold)

        _, values = _factor_values(data, self.factor_col)
        roc = np.zeros_like(values)
        if period < len(values):
            lagged = values[:-period]
            current = values[period:]
            denominator = np.abs(lagged)
            valid = (
                np.isfinite(current) & np.isfinite(denominator) & (denominator != 0.0)
            )
            np.divide(
                current - lagged,
                denominator,
                out=roc[period:],
                where=valid,
            )

        return _threshold_positions(
            roc > threshold,
            roc < -threshold,
            roc <= 0.0,
            roc >= 0.0,
            roc_update_positions,
        )


BASELINE_STRATEGIES: dict[str, type[Strategy]] = {
    "z_score": ZScoreStrategy,
    "min_max": MinMaxStrategy,
    "percentile": PercentileStrategy,
    "ma_diff": MADiffStrategy,
    "robust": RobustStrategy,
    "roc": ROCStrategy,
}


def get_baseline_strategy(name: str) -> type[Strategy]:
    """Return a baseline strategy class by its stable registry name."""
    try:
        return BASELINE_STRATEGIES[name]
    except KeyError as exc:
        available = ", ".join(BASELINE_STRATEGIES)
        raise ValueError(
            f"baseline strategy {name!r} not found; available: {available}"
        ) from exc


__all__ = [
    "MinMaxStrategy",
    "PercentileStrategy",
    "MADiffStrategy",
    "RobustStrategy",
    "ROCStrategy",
    "BASELINE_STRATEGIES",
    "get_baseline_strategy",
]
