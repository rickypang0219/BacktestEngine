from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from backtestengine.vectorized import (
    BASELINE_STRATEGIES,
    Backtest,
    DataHandler,
    MinMaxStrategy,
    PercentileStrategy,
    ROCStrategy,
    get_baseline_strategy,
)


def baseline_frame(n: int = 80) -> pl.DataFrame:
    index = np.arange(n, dtype=np.float64)
    close = 100.0 + index * 0.15 + np.sin(index / 2.5) * 4.0
    return pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n)],
            "open": close - 0.2,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 1_000.0),
            "factor": np.cos(index / 3.0) + index * 0.01,
        }
    )


class BaselineStrategyTests(unittest.TestCase):
    def test_registry_contains_all_baseline_models(self) -> None:
        self.assertEqual(
            set(BASELINE_STRATEGIES),
            {"z_score", "min_max", "percentile", "ma_diff", "robust", "roc"},
        )
        self.assertIs(get_baseline_strategy("min_max"), MinMaxStrategy)
        with self.assertRaisesRegex(ValueError, "not found"):
            get_baseline_strategy("unknown")

    def test_every_baseline_is_discrete_causal_and_backtestable(self) -> None:
        frame = baseline_frame()
        changed = frame.with_columns(
            pl.when(pl.int_range(pl.len()) == frame.height - 1)
            .then(10_000.0)
            .otherwise(pl.col("factor"))
            .alias("factor")
        )
        data = DataHandler.from_polars(frame)
        changed_data = DataHandler.from_polars(changed)

        for name, strategy_type in BASELINE_STRATEGIES.items():
            with self.subTest(strategy=name):
                strategy = strategy_type(factor_col="factor")
                positions = strategy.generate_positions(data)
                changed_positions = strategy.generate_positions(changed_data)

                self.assertEqual(positions.shape, (data.n,))
                self.assertTrue(np.isin(positions, (-1.0, 0.0, 1.0)).all())
                np.testing.assert_array_equal(positions[:-1], changed_positions[:-1])

                result = Backtest(
                    strategy,
                    data,
                    commission_rate=0.0,
                    fill="next_open",
                ).run()
                self.assertEqual(len(result.equity), data.n)

    def test_every_baseline_supports_two_parameter_optimization(self) -> None:
        data = DataHandler.from_polars(baseline_frame())
        for name, strategy_type in BASELINE_STRATEGIES.items():
            with self.subTest(strategy=name):
                strategy = strategy_type(factor_col="factor")
                grid = {
                    parameter: list(values)[:2]
                    for parameter, values in strategy.param_space.items()
                }
                optimized = Backtest(
                    strategy,
                    data,
                    commission_rate=0.0,
                ).optimize(grid)
                self.assertEqual(optimized.height, 4)
                self.assertIn("sharpe", optimized.columns)

    def test_min_max_warmup_is_deterministically_flat(self) -> None:
        data = DataHandler.from_polars(baseline_frame())
        positions = MinMaxStrategy(
            window=20, threshold=0.2, factor_col="factor"
        ).generate_positions(data)
        np.testing.assert_array_equal(positions[:19], np.zeros(19))

    def test_percentile_and_roc_validate_parameter_domains(self) -> None:
        data = DataHandler.from_polars(baseline_frame())
        with self.assertRaisesRegex(ValueError, "between 0 and 0.5"):
            PercentileStrategy(threshold=0.5).generate_positions(data)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            ROCStrategy(period=0).generate_positions(data)


if __name__ == "__main__":
    unittest.main()
