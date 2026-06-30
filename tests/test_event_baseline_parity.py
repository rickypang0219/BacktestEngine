from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from backtestengine.event_driven import (
    EVENT_BASELINE_STRATEGIES,
    Backtest as EventBacktest,
)
from backtestengine.event_driven import get_baseline_strategy as get_event_strategy
from backtestengine.vectorized import (
    BASELINE_STRATEGIES,
    Backtest as VectorizedBacktest,
    DataHandler,
)


def parity_frame(n: int = 100) -> pl.DataFrame:
    index = np.arange(n, dtype=np.float64)
    close = 100.0 + index * 0.08 + np.sin(index / 2.7) * 3.5
    return pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n)],
            "open": close + np.cos(index / 4.0) * 0.3,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 1_000.0),
            "factor": np.cos(index / 3.2) + index * 0.008,
        }
    )


class EventBaselineParityTests(unittest.TestCase):
    def test_event_registry_contains_new_baselines(self) -> None:
        self.assertEqual(set(EVENT_BASELINE_STRATEGIES), set(BASELINE_STRATEGIES))
        self.assertIs(get_event_strategy("robust"), EVENT_BASELINE_STRATEGIES["robust"])

    def test_new_baselines_match_signal_oms_shares_and_equity(self) -> None:
        frame = parity_frame()
        vectorized_data = DataHandler.from_polars(frame)
        allocation = 0.30
        commission = 0.0005
        slippage = 1.5

        for name in ("min_max", "percentile", "ma_diff", "robust", "roc"):
            with self.subTest(strategy=name):
                vectorized_strategy = BASELINE_STRATEGIES[name](factor_col="factor")
                event_strategy = EVENT_BASELINE_STRATEGIES[name](
                    frame, factor_col="factor"
                )

                vectorized = VectorizedBacktest(
                    vectorized_strategy,
                    vectorized_data,
                    allocation=allocation,
                    commission_rate=commission,
                    slippage_bps=slippage,
                    fill="next_open",
                ).run()
                event = EventBacktest(
                    frame,
                    event_strategy,
                    allocation=allocation,
                    commission_rate=commission,
                    slippage_bps=slippage,
                ).run()

                np.testing.assert_array_equal(
                    vectorized.signal_positions,
                    event["signal_position"].to_numpy(),
                )
                np.testing.assert_allclose(
                    vectorized.position_shares,
                    event["position_shares"].to_numpy(),
                    rtol=1e-12,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    vectorized.equity,
                    event["equity"].to_numpy(),
                    rtol=1e-12,
                    atol=1e-8,
                )


if __name__ == "__main__":
    unittest.main()
