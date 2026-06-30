from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes

from backtestengine.event_driven import Backtest as BacktestEngine
from backtestengine.event_driven import Strategy as EventStrategy
from backtestengine.vectorized import (
    Backtest,
    DataHandler,
    PostTrade,
    ZScoreStrategy,
    fixed_share_portfolio,
)
from backtestengine.vectorized import Strategy as VectorStrategy
from backtestengine.vectorized.plotting import heatmap


def market_frame(open_: list[float], close: list[float]) -> pl.DataFrame:
    n = len(close)
    timestamps = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
            "volume": np.full(n, 1_000.0),
        }
    )


class FixedSignals(VectorStrategy):
    param_space = {"variant": [0]}

    def __init__(self, signals: np.ndarray) -> None:
        super().__init__()
        self.signals = signals

    def generate_positions(self, data: DataHandler, **overrides) -> np.ndarray:
        return self.signals.copy()


class EventFixedSignals(EventStrategy):
    def __init__(self, data: pl.DataFrame, signals: np.ndarray) -> None:
        super().__init__(data)
        self.signals = signals

    def compute_signals(self) -> None:
        self._target = self.signals.copy()


class FixedShareAccountingTests(unittest.TestCase):
    def test_price_move_does_not_rebalance_unchanged_signal(self) -> None:
        close = np.array([100.0, 110.0, 121.0, 125.0])
        open_ = np.array([100.0, 100.0, 110.0, 121.0])
        signals = np.ones(4)

        _, shares, traded, _, _ = fixed_share_portfolio(
            close,
            signals,
            initial_capital=1_000_000.0,
            allocation=0.30,
            commission_rate=0.0,
            fill="next_open",
            open_prices=open_,
        )

        np.testing.assert_allclose(shares, [0.0, 3_000.0, 3_000.0, 3_000.0])
        np.testing.assert_allclose(traded, [0.0, 3_000.0, 0.0, 0.0])

    def test_vectorized_matches_event_driven_bar_for_bar(self) -> None:
        frame = market_frame(
            [100.0, 101.0, 109.0, 104.0, 98.0, 102.0],
            [100.0, 108.0, 105.0, 99.0, 101.0, 103.0],
        )
        signals = np.array([1.0, 1.0, -1.0, -1.0, 0.0, 0.0])
        allocation = 0.30
        commission = 0.0005
        slippage = 2.0

        vector = Backtest(
            FixedSignals(signals),
            DataHandler.from_polars(frame),
            allocation=allocation,
            commission_rate=commission,
            slippage_bps=slippage,
            fill="next_open",
        ).run()
        event_engine = BacktestEngine(
            frame,
            EventFixedSignals(frame, signals),
            allocation=allocation,
            commission_rate=commission,
            slippage_bps=slippage,
        )
        event = event_engine.run()

        np.testing.assert_allclose(vector.positions, signals)
        np.testing.assert_allclose(
            vector.position_shares, event["position_shares"].to_numpy(), rtol=1e-12
        )
        np.testing.assert_allclose(
            vector.equity, event["equity"].to_numpy(), rtol=1e-12
        )
        event_traded = np.zeros(len(frame))
        for fill in event_engine.fills:
            event_traded[fill.bar_index] = fill.quantity
        np.testing.assert_allclose(vector.traded_quantity, event_traded, rtol=1e-12)

    def test_optimize_uses_same_next_open_execution_as_run(self) -> None:
        frame = market_frame(
            [100.0, 150.0, 80.0, 120.0],
            [100.0, 90.0, 110.0, 100.0],
        )
        signals = np.array([1.0, 1.0, 0.0, 0.0])
        backtest = Backtest(
            FixedSignals(signals),
            DataHandler.from_polars(frame),
            commission_rate=0.0,
            fill="next_open",
        )

        run_return = backtest.run().metrics["total_return"]
        optimized_return = backtest.optimize()["total_return"][0]
        self.assertAlmostEqual(run_return, optimized_return, places=14)

    def test_trade_log_uses_actual_next_open_fills(self) -> None:
        frame = market_frame(
            [100.0, 103.0, 107.0, 109.0],
            [100.0, 106.0, 108.0, 110.0],
        )
        signals = np.array([1.0, 1.0, 0.0, 0.0])
        result = Backtest(
            FixedSignals(signals),
            DataHandler.from_polars(frame),
            post_trade=PostTrade(commission_rate=0.0),
            commission_rate=0.0,
            fill="next_open",
        ).run()

        self.assertEqual(result.trade_log.height, 1)
        self.assertEqual(result.trade_log["entry_price"][0], 103.0)
        self.assertEqual(result.trade_log["exit_price"][0], 109.0)

    def test_future_data_does_not_change_past_signals(self) -> None:
        base = market_frame(
            [100.0] * 8,
            [100.0, 101.0, 99.0, 102.0, 98.0, 103.0, 97.0, 104.0],
        )
        changed = base.with_columns(
            pl.when(pl.int_range(pl.len()) == 7)
            .then(10_000.0)
            .otherwise(pl.col("close"))
            .alias("close")
        )
        strategy = ZScoreStrategy(window=3, threshold=0.5)
        original = strategy.generate_positions(DataHandler.from_polars(base))
        mutated = strategy.generate_positions(DataHandler.from_polars(changed))

        np.testing.assert_array_equal(original[:7], mutated[:7])

    def test_optimizer_heatmap_uses_two_parameter_axes(self) -> None:
        frame = market_frame(
            [100.0, 101.0, 102.0, 103.0],
            [100.0, 102.0, 101.0, 104.0],
        )
        backtest = Backtest(
            FixedSignals(np.array([0.0, 1.0, 1.0, 0.0])),
            DataHandler.from_polars(frame),
            commission_rate=0.0,
        )
        result = backtest.optimize({"window": [10, 20], "multiplier": [1.0, 2.0]})

        ax = cast(
            Axes,
            heatmap(
                result,
                x="window",
                y="multiplier",
                output_path=None,
                show=False,
            ),
        )
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["10", "20"])
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["1.0", "2.0"])
        self.assertEqual(len(ax.texts), 4)
        plt.close()

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "heatmap.png"
            optimized, returned = backtest.optimize_and_plot_heatmap(
                {"window": [10, 20], "multiplier": [1.0, 2.0]},
                output_path=str(output),
            )
            self.assertEqual(optimized.height, 4)
            self.assertEqual(returned, str(output))
            self.assertTrue(output.is_file())

    def test_heatmap_rejects_more_than_three_dimensions(self) -> None:
        frame = market_frame(
            [100.0, 101.0, 102.0, 103.0],
            [100.0, 102.0, 101.0, 104.0],
        )
        backtest = Backtest(
            FixedSignals(np.array([0.0, 1.0, 1.0, 0.0])),
            DataHandler.from_polars(frame),
            commission_rate=0.0,
        )
        backtest.optimize(
            {
                "window": [10, 20],
                "multiplier": [1.0, 2.0],
                "lookback": [3, 5],
            }
        )

        with self.assertRaisesRegex(ValueError, "at most 3 dimensions"):
            backtest.plot_heatmap()

    def test_plot_returns_writes_strategy_vs_market_figure(self) -> None:
        frame = market_frame(
            [100.0, 101.0, 102.0, 103.0],
            [100.0, 102.0, 101.0, 104.0],
        )
        backtest = Backtest(
            FixedSignals(np.array([0.0, 1.0, 1.0, 0.0])),
            DataHandler.from_polars(frame),
            commission_rate=0.0,
        )
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "returns.png"
            returned = backtest.plot_returns(output_path=str(output))
            self.assertEqual(returned, str(output))
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
