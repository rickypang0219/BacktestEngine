"""Run a z-score strategy backtest on NVDA daily data and build the report."""

import polars as pl

from backtest.data import load_yfinance
from backtest.engine import BacktestEngine
from backtest.metrics import (
    compute_metrics,
    compute_trade_metrics,
    format_metrics,
    format_trade_metrics,
)
from backtest.plotting import plot_backtest
from backtest.strategy import ZScoreStrategy

SYMBOL = "NVDA"
PERIOD = "5y"
WINDOW = 20
THRESHOLD = 2.0
INITIAL_CAPITAL = 1_000_000.0
COMMISSION_RATE = 0.0005  # 5 bps per side
SLIPPAGE_BPS = 1.0


def main() -> None:
    print(f"Downloading {SYMBOL} {PERIOD} daily data from yfinance...")
    data = load_yfinance(SYMBOL, period=PERIOD, interval="1d")
    print(f"  {len(data)} bars: {data['timestamp'][0]} -> {data['timestamp'][-1]}")

    strategy = ZScoreStrategy(data, window=WINDOW, threshold=THRESHOLD)
    engine = BacktestEngine(
        data,
        strategy,
        initial_capital=INITIAL_CAPITAL,
        commission_rate=COMMISSION_RATE,
        slippage_bps=SLIPPAGE_BPS,
    )

    print("Running event-loop backtest...")
    results = engine.run()
    trades = engine.trades()
    closed_trades = engine.closed_trades()
    metrics = compute_metrics(results, INITIAL_CAPITAL)
    trade_metrics = compute_trade_metrics(closed_trades)

    print(f"\n=== {SYMBOL} z-score(window={WINDOW}, threshold={THRESHOLD}) ===")
    print(format_metrics(metrics, n_trades=len(trades)))
    print("\n--- Round-trip trade stats (FIFO) ---")
    print(format_trade_metrics(trade_metrics))

    if not closed_trades.is_empty():
        print("\n--- Lot-by-lot ledger (last 10 closed trades) ---")
        with pl.Config(tbl_rows=10, tbl_cols=-1):
            print(closed_trades.tail(10))

    report = plot_backtest(
        results,
        trades,
        metrics,
        INITIAL_CAPITAL,
        title=f"{SYMBOL} Z-Score 策略回測 (window={WINDOW}, threshold={THRESHOLD})",
        zscore=strategy.zscore,
        threshold=THRESHOLD,
        closed_trades=closed_trades,
        trade_metrics=trade_metrics,
        output_path="backtest_report.html",
    )
    print(f"\nInteractive report saved to: {report}")


if __name__ == "__main__":
    main()
