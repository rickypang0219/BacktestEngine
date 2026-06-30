"""Fast vectorized research and parameter-optimization backend."""

from .backtest import Backtest, Result
from .baselines import (
    BASELINE_STRATEGIES,
    MADiffStrategy,
    MinMaxStrategy,
    PercentileStrategy,
    ROCStrategy,
    RobustStrategy,
    get_baseline_strategy,
)
from .data import DataHandler
from .engine import (
    batch_equity_curve,
    equity_curve,
    fixed_share_equity_curve,
    fixed_share_portfolio,
)
from .metrics import compute_metrics
from .plotting import heatmap, plot_equity, plot_returns
from .posttrade import PostTrade
from .strategy import MACrossStrategy, Strategy, ZScoreStrategy

__all__ = [
    "Backtest",
    "Result",
    "DataHandler",
    "PostTrade",
    "Strategy",
    "ZScoreStrategy",
    "MACrossStrategy",
    "MinMaxStrategy",
    "PercentileStrategy",
    "MADiffStrategy",
    "RobustStrategy",
    "ROCStrategy",
    "BASELINE_STRATEGIES",
    "get_baseline_strategy",
    "equity_curve",
    "batch_equity_curve",
    "fixed_share_equity_curve",
    "fixed_share_portfolio",
    "compute_metrics",
    "heatmap",
    "plot_returns",
    "plot_equity",
]
