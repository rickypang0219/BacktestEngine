"""Demo of the vectorized backtester on data/NVDA.csv."""

import time

import polars as pl

from backtestengine.vectorized import (
    Backtest,
    DataHandler,
    PostTrade,
    ZScoreStrategy,
)


def main() -> None:
    data = DataHandler.from_csv("data/NVDA.csv")
    print(f"Loaded {data!r}")

    strategy = ZScoreStrategy(window=20, threshold=2.0)
    post_trade = PostTrade(commission_rate=0.0005, slippage_bps=1.0)
    bt = Backtest(
        strategy,
        data,
        post_trade=post_trade,
        allocation=0.30,
        commission_rate=0.0005,
        slippage_bps=1.0,
        fill="next_open",
    )

    # ---- single run ------------------------------------------------------
    t0 = time.perf_counter()
    result = bt.run()
    dt = (time.perf_counter() - t0) * 1e3
    print(f"\n=== single run (window=20, threshold=2.0)  [{dt:.1f} ms] ===")
    for k, v in result.metrics.items():
        print(f"  {k:18s}: {v:>10.4f}")
    print("\n  trade stats:")
    for k, v in result.trade_stats.items():
        print(f"    {k:16s}: {v:>12.2f}")
    print("\n  last 5 trades:")
    with pl.Config(tbl_rows=5, tbl_cols=-1):
        print(result.trade_log.tail(5))

    # ---- parameter sweep -------------------------------------------------
    t0 = time.perf_counter()
    grid = bt.optimize(sort_by="sharpe")
    dt = (time.perf_counter() - t0) * 1e3
    n = grid.height
    print(
        f"\n=== optimize: {n} combos swept in {dt:.1f} ms ({dt / n:.3f} ms/combo) ==="
    )
    with pl.Config(tbl_rows=8, tbl_cols=-1):
        print(grid.head(8))

    print(f"\n  best params (by sharpe): {bt.best_params('sharpe')}")

    # ---- heatmap ---------------------------------------------------------
    path = bt.plot_heatmap(metric="sharpe")
    print(f"\nHeatmap saved to: {path}")


if __name__ == "__main__":
    main()
