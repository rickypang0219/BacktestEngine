"""Event-driven adapters for the canonical baseline signal models."""

from __future__ import annotations

import polars as pl

from ..vectorized.baselines import (
    MADiffStrategy as VectorizedMADiffStrategy,
)
from ..vectorized.baselines import (
    MinMaxStrategy as VectorizedMinMaxStrategy,
)
from ..vectorized.baselines import (
    PercentileStrategy as VectorizedPercentileStrategy,
)
from ..vectorized.baselines import (
    ROCStrategy as VectorizedROCStrategy,
)
from ..vectorized.baselines import (
    RobustStrategy as VectorizedRobustStrategy,
)
from ..vectorized.data import DataHandler
from ..vectorized.strategy import Strategy as VectorizedStrategy
from .strategy import Strategy, ZScoreStrategy


class _VectorizedSignalAdapter(Strategy):
    """Expose a canonical vectorized signal model to the event loop.

    Signal generation is shared intentionally; the event-driven engine remains
    responsible for order sizing, next-open execution, fills and OMS state.
    """

    def __init__(
        self,
        data: pl.DataFrame,
        vectorized_strategy: VectorizedStrategy,
        factor_col: str,
    ) -> None:
        super().__init__(data, factor_col)
        self.vectorized_strategy = vectorized_strategy

    def compute_signals(self) -> None:
        data = DataHandler.from_polars(self.data)
        if data.n != len(self.data):
            raise ValueError(
                "event-driven baseline data cannot contain null close prices"
            )
        self._target = self.vectorized_strategy.generate_positions(data)


class MinMaxStrategy(_VectorizedSignalAdapter):
    def __init__(
        self,
        data: pl.DataFrame,
        window: int = 20,
        threshold: float = 0.2,
        factor_col: str = "close",
    ) -> None:
        super().__init__(
            data,
            VectorizedMinMaxStrategy(window, threshold, factor_col),
            factor_col,
        )


class PercentileStrategy(_VectorizedSignalAdapter):
    def __init__(
        self,
        data: pl.DataFrame,
        period: int = 20,
        threshold: float = 0.2,
        factor_col: str = "close",
    ) -> None:
        super().__init__(
            data,
            VectorizedPercentileStrategy(period, threshold, factor_col),
            factor_col,
        )


class MADiffStrategy(_VectorizedSignalAdapter):
    def __init__(
        self,
        data: pl.DataFrame,
        window: int = 20,
        threshold: float = 0.05,
        factor_col: str = "close",
    ) -> None:
        super().__init__(
            data,
            VectorizedMADiffStrategy(window, threshold, factor_col),
            factor_col,
        )


class RobustStrategy(_VectorizedSignalAdapter):
    def __init__(
        self,
        data: pl.DataFrame,
        period: int = 20,
        threshold: float = 1.0,
        factor_col: str = "close",
    ) -> None:
        super().__init__(
            data,
            VectorizedRobustStrategy(period, threshold, factor_col),
            factor_col,
        )


class ROCStrategy(_VectorizedSignalAdapter):
    def __init__(
        self,
        data: pl.DataFrame,
        period: int = 10,
        threshold: float = 0.05,
        factor_col: str = "close",
    ) -> None:
        super().__init__(
            data,
            VectorizedROCStrategy(period, threshold, factor_col),
            factor_col,
        )


EVENT_BASELINE_STRATEGIES: dict[str, type[Strategy]] = {
    "z_score": ZScoreStrategy,
    "min_max": MinMaxStrategy,
    "percentile": PercentileStrategy,
    "ma_diff": MADiffStrategy,
    "robust": RobustStrategy,
    "roc": ROCStrategy,
}


def get_baseline_strategy(name: str) -> type[Strategy]:
    """Return an event-driven baseline strategy class by registry name."""
    try:
        return EVENT_BASELINE_STRATEGIES[name]
    except KeyError as exc:
        available = ", ".join(EVENT_BASELINE_STRATEGIES)
        raise ValueError(
            f"event-driven baseline strategy {name!r} not found; available: {available}"
        ) from exc


__all__ = [
    "MinMaxStrategy",
    "PercentileStrategy",
    "MADiffStrategy",
    "RobustStrategy",
    "ROCStrategy",
    "EVENT_BASELINE_STRATEGIES",
    "get_baseline_strategy",
]
