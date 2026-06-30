"""Data loading helpers — yfinance into a polars OHLCV frame."""

from __future__ import annotations

import polars as pl
import yfinance as yf


def load_yfinance(
    symbol: str,
    period: str = "5y",
    interval: str = "1d",
) -> pl.DataFrame:
    """Download OHLCV from yfinance into a polars DataFrame with columns:
    timestamp, open, high, low, close, volume."""
    raw = yf.download(
        symbol, period=period, interval=interval, auto_adjust=True, progress=False
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no data for {symbol}")

    # yfinance >=0.2 returns MultiIndex columns even for a single ticker
    if hasattr(raw.columns, "nlevels") and raw.columns.nlevels > 1:
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.reset_index()

    df = pl.from_pandas(raw)
    date_col = "Datetime" if "Datetime" in df.columns else "Date"
    return (
        df.select(
            pl.col(date_col).alias("timestamp"),
            pl.col("Open").cast(pl.Float64).alias("open"),
            pl.col("High").cast(pl.Float64).alias("high"),
            pl.col("Low").cast(pl.Float64).alias("low"),
            pl.col("Close").cast(pl.Float64).alias("close"),
            pl.col("Volume").cast(pl.Float64).alias("volume"),
        )
        .drop_nulls()
        .sort("timestamp")
    )
