"""Export OHLCV data to CSV + Parquet for the Rust backtester, and write
reference metrics from the Python engine for cross-validation."""

import json
from pathlib import Path

from backtestengine.event_driven import (
    Backtest as BacktestEngine,
    ZScoreStrategy,
    compute_metrics,
    load_yfinance,
)

SYMBOL = "NVDA"
OUT = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data = load_yfinance(SYMBOL, period="5y", interval="1d")
    data = data.with_columns(
        data["timestamp"].dt.strftime("%Y-%m-%d").alias("timestamp")
    )
    data.write_csv(OUT / f"{SYMBOL}.csv")
    data.write_parquet(OUT / f"{SYMBOL}.parquet")
    print(f"wrote {len(data)} bars -> {OUT / f'{SYMBOL}.csv'} (+ .parquet)")

    # reference run for validating the Rust port (same costs as Rust defaults)
    import polars as pl

    data2 = pl.read_csv(OUT / f"{SYMBOL}.csv").with_columns(
        pl.col("timestamp").str.to_datetime("%Y-%m-%d")
    )
    strategy = ZScoreStrategy(data2, window=20, threshold=1.5)
    engine = BacktestEngine(
        data2,
        strategy,
        initial_capital=1_000_000.0,
        commission_rate=0.0005,
        slippage_bps=1.0,
        allocation=0.30,
    )
    results = engine.run()
    metrics = compute_metrics(results, 1_000_000.0)
    metrics["n_trades"] = len(engine.trades())
    metrics["final_equity"] = float(results["equity"][-1])
    (OUT / "reference_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
