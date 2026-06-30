"""Bar-by-bar event-driven execution and FIFO accounting backend."""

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
    "load_yfinance",
    "compute_metrics",
    "compute_trade_metrics",
    "format_metrics",
    "format_trade_metrics",
    "plot_backtest",
]
