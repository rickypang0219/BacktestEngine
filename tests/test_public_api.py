from __future__ import annotations

import unittest

from backtestengine.event_driven.engine import BacktestEngine
from backtestengine.vectorized.backtest import Backtest as VectorizedBacktest


class PublicApiTests(unittest.TestCase):
    def test_vectorized_backend_has_uniform_backtest_name(self) -> None:
        from backtestengine.vectorized import Backtest

        self.assertIs(Backtest, VectorizedBacktest)

    def test_event_driven_backend_has_uniform_backtest_name(self) -> None:
        from backtestengine.event_driven import Backtest

        self.assertIs(Backtest, BacktestEngine)

    def test_top_level_does_not_choose_a_backend_implicitly(self) -> None:
        import backtestengine

        self.assertFalse(hasattr(backtestengine, "Backtest"))
        self.assertEqual(backtestengine.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
