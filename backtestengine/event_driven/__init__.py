"""Bar-by-bar event-driven execution and FIFO accounting backend."""

from .baselines import (
    EVENT_BASELINE_STRATEGIES,
    MADiffStrategy,
    MinMaxStrategy,
    PercentileStrategy,
    ROCStrategy,
    RobustStrategy,
    get_baseline_strategy,
)
from .data import load_yfinance
from .engine import BacktestEngine
from .metrics import (
    compute_metrics,
    compute_trade_metrics,
    format_metrics,
    format_trade_metrics,
)
from .plotting import plot_backtest
from .strategy import Strategy, ZScoreStrategy

# Both public backends use the same class name. The explicit module path tells
# users which execution model they selected.
Backtest = BacktestEngine

__all__ = [
    "Backtest",
    "BacktestEngine",
    "Strategy",
    "ZScoreStrategy",
    "MinMaxStrategy",
    "PercentileStrategy",
    "MADiffStrategy",
    "RobustStrategy",
    "ROCStrategy",
    "EVENT_BASELINE_STRATEGIES",
    "get_baseline_strategy",
    "load_yfinance",
    "compute_metrics",
    "compute_trade_metrics",
    "format_metrics",
    "format_trade_metrics",
    "plot_backtest",
]
