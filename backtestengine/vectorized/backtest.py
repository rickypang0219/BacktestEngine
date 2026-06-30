"""Backtest — ties data + strategy + post-trade into run / optimize / heatmap.

bt = Backtest(strategy, data, post_trade)
result = bt.run()                  # single equity curve + metrics + trades
grid   = bt.optimize()             # vectorized parameter sweep
bt.plot_heatmap(metric="sharpe")   # 2-parameter heatmap
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from . import engine, metrics
from .data import DataHandler
from .posttrade import PostTrade
from .strategy import Strategy


@dataclass
class Result:
    equity: np.ndarray
    net_returns: np.ndarray
    signal_positions: np.ndarray  # strategy state, never an OMS weight
    position_shares: np.ndarray
    traded_quantity: np.ndarray
    fill_price: np.ndarray
    commissions: np.ndarray
    metrics: dict[str, float]
    trade_log: pl.DataFrame = field(default_factory=pl.DataFrame)
    trade_stats: dict[str, float] = field(default_factory=dict)

    @property
    def positions(self) -> np.ndarray:
        """Backward-compatible alias for the strategy signal series."""
        return self.signal_positions


class Backtest:
    def __init__(
        self,
        strategy: Strategy,
        data: DataHandler,
        post_trade: PostTrade | None = None,
        initial_capital: float = 1_000_000.0,
        commission_rate: float = 0.0005,
        slippage_bps: float = 0.0,
        periods_per_year: int = 252,
        mode: str = "fixed_share",
        allocation: float = 0.30,
        fill: str = "next_open",
    ) -> None:
        """``mode``:
          * ``"fixed_share"`` (default) — deploy ``allocation`` of equity at
            entry and hold the shares until the signal changes. No per-bar
            rebalancing; matches the event-driven engine's accounting.
          * ``"constant_fraction"`` — keep exposure pinned to
            ``signal * allocation`` of equity every bar (implicit daily
            rebalancing; fastest, but has volatility drag on shorts).
        ``allocation`` is the fraction of equity committed per trade
        (e.g. 0.30 = 30%)."""
        if mode not in ("fixed_share", "constant_fraction"):
            raise ValueError(f"unknown mode: {mode!r}")
        if fill not in ("close", "next_open"):
            raise ValueError(f"unknown fill: {fill!r}")
        if not 0.0 <= allocation <= 1.0:
            raise ValueError("allocation must be between 0 and 1")
        self.strategy = strategy
        self.data = data
        self.post_trade = post_trade
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_bps = slippage_bps
        self.periods_per_year = periods_per_year
        self.mode = mode
        self.allocation = allocation
        self.fill = fill

        self._opt_result: pl.DataFrame | None = None
        self._opt_params: list[str] = []

    # ------------------------------------------------------------------- run
    def run(self, **param_overrides) -> Result:
        """Single backtest. ``param_overrides`` override the strategy params."""
        positions = self.strategy.generate_positions(self.data, **param_overrides)
        if self.mode == "fixed_share":
            (
                equity,
                position_shares,
                traded_quantity,
                fill_price,
                commissions,
            ) = engine.fixed_share_portfolio(
                self.data.close,
                positions,
                self.initial_capital,
                self.allocation,
                self.commission_rate,
                self.slippage_bps,
                fill=self.fill,
                open_prices=self.data.open,
            )
            net = np.empty_like(equity)
            net[0] = equity[0] / self.initial_capital - 1.0
            net[1:] = equity[1:] / equity[:-1] - 1.0
        else:
            equity, net = engine.equity_curve(
                self.data.close,
                positions * self.allocation,
                self.initial_capital,
                self.commission_rate,
                self.slippage_bps,
            )
            position_shares = np.full_like(positions, np.nan, dtype=np.float64)
            traded_quantity = np.full_like(positions, np.nan, dtype=np.float64)
            fill_price = np.full_like(positions, np.nan, dtype=np.float64)
            commissions = np.full_like(positions, np.nan, dtype=np.float64)
        m = metrics.compute_metrics(
            equity, net, self.initial_capital, self.periods_per_year
        )

        trade_log, trade_stats = pl.DataFrame(), {}
        if self.post_trade is not None:
            if self.mode == "fixed_share":
                trade_log = self.post_trade.build_trade_log_from_fills(
                    self.data.timestamp,
                    traded_quantity,
                    fill_price,
                    commissions,
                )
            else:
                trade_log = self.post_trade.build_trade_log(
                    self.data.timestamp,
                    self.data.close,
                    positions,
                    equity,
                    allocation=self.allocation,
                )
            trade_stats = self.post_trade.stats(trade_log)

        return Result(
            equity=equity,
            net_returns=net,
            signal_positions=positions,
            position_shares=position_shares,
            traded_quantity=traded_quantity,
            fill_price=fill_price,
            commissions=commissions,
            metrics=m,
            trade_log=trade_log,
            trade_stats=trade_stats,
        )

    # -------------------------------------------------------------- optimize
    def optimize(
        self,
        param_grid: dict | None = None,
        sort_by: str = "sharpe",
        descending: bool = True,
    ) -> pl.DataFrame:
        """Sweep a parameter grid and return a polars frame of params + metrics,
        sorted by ``sort_by``. Positions for every combo are stacked into one
        ``(n, k)`` matrix and scored in a single vectorized pass.

        This is in-sample optimization. Use a separate test period or a
        walk-forward process before treating the selected metrics as evidence
        of out-of-sample performance.
        """
        grid = param_grid or self.strategy.param_space
        if not grid:
            raise ValueError("no param_grid given and strategy declares no param_space")

        names = list(grid)
        combos = [dict(zip(names, vals)) for vals in itertools.product(*grid.values())]

        P = np.empty((self.data.n, len(combos)))
        for j, combo in enumerate(combos):
            P[:, j] = self.strategy.generate_positions(self.data, **combo)

        if self.mode == "fixed_share":
            equity = np.empty_like(P)
            net = np.empty_like(P)
            for j in range(P.shape[1]):
                equity[:, j], net[:, j] = engine.fixed_share_equity_curve(
                    self.data.close,
                    P[:, j],
                    self.initial_capital,
                    self.allocation,
                    self.commission_rate,
                    self.slippage_bps,
                    fill=self.fill,
                    open_prices=self.data.open,
                )
        else:
            equity, net = engine.batch_equity_curve(
                self.data.close,
                P * self.allocation,
                self.initial_capital,
                self.commission_rate,
                self.slippage_bps,
            )
        m = metrics.batch_metrics(
            equity, net, self.initial_capital, self.periods_per_year
        )

        cols: dict[str, Any] = {name: [c[name] for c in combos] for name in names}
        cols.update({k: v for k, v in m.items()})
        df = pl.DataFrame(cols)
        if sort_by in df.columns:
            df = df.sort(sort_by, descending=descending)

        self._opt_result = df
        self._opt_params = names
        return df

    def best_params(self, metric: str = "sharpe") -> dict:
        """Best parameter set from the last ``optimize`` (by ``metric``)."""
        if self._opt_result is None:
            self.optimize(sort_by=metric)
        assert self._opt_result is not None
        row = self._opt_result.sort(metric, descending=True).row(0, named=True)
        return {p: row[p] for p in self._opt_params}

    def optimize_and_plot_heatmap(
        self,
        param_grid: dict | None = None,
        metric: str = "sharpe",
        **plot_kwargs,
    ) -> tuple[pl.DataFrame, object]:
        """Optimize a two-parameter grid and immediately plot its heatmap."""
        result = self.optimize(param_grid=param_grid, sort_by=metric)
        plot = self.plot_heatmap(metric=metric, **plot_kwargs)
        return result, plot

    # ------------------------------------------------------------ visualize
    def plot_heatmap(
        self,
        metric: str = "sharpe",
        x: str | None = None,
        y: str | None = None,
        output_path: str | None = "vectorized_heatmap.png",
        show: bool = False,
        vmin: float | None = -2.0,
        vmax: float | None = 3.5,
        center: float | None = 1.0,
    ):
        """Plot a Seaborn 2D parameter heatmap.

        A heatmap has exactly three dimensions: x parameter, y parameter and
        the metric encoded by colour. Optimization results with more than two
        parameter columns are rejected instead of silently dropping axes.
        """
        from .plotting import heatmap

        if self._opt_result is None:
            self.optimize(sort_by=metric)
        assert self._opt_result is not None

        n_dimensions = len(self._opt_params) + 1  # parameters + colour metric
        if n_dimensions > 3:
            raise ValueError(
                "2D heatmap supports at most 3 dimensions "
                f"(x, y, metric); got {n_dimensions}: "
                f"{self._opt_params + [metric]!r}"
            )
        if len(self._opt_params) != 2:
            raise ValueError(
                "2D heatmap requires exactly two parameter axes; "
                f"got {self._opt_params!r}"
            )

        x = x or self._opt_params[0]
        y = y or self._opt_params[1]
        if x == y or {x, y} != set(self._opt_params):
            raise ValueError(
                f"x and y must be the two optimized parameters {self._opt_params!r}"
            )
        return heatmap(
            self._opt_result,
            x=x,
            y=y,
            metric=metric,
            output_path=output_path,
            show=show,
            vmin=vmin,
            vmax=vmax,
            center=center,
        )

    def plot_returns(
        self,
        result: Result | None = None,
        output_path: str | None = "vectorized_returns.png",
        show: bool = False,
    ):
        """Plot cumulative strategy return against buy-and-hold."""
        from .plotting import plot_returns

        result = result or self.run()
        return plot_returns(
            self.data.timestamp,
            result.equity,
            self.data.close,
            self.initial_capital,
            output_path=output_path,
            show=show,
        )
