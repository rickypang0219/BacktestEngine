"""DataHandler — load an OHLCV series into a polars frame + numpy arrays.

Accepts CSV / Parquet / an existing polars frame. The schema mirrors the
event-driven engine: ``timestamp, open, high, low, close, volume``. Numpy
views are cached so the vectorized engine can crunch them without re-copying.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

REQUIRED = ("timestamp", "open", "high", "low", "close", "volume")


class DataHandler:
    def __init__(self, df: pl.DataFrame) -> None:
        missing = set(REQUIRED) - set(df.columns)
        if missing:
            raise ValueError(f"data is missing columns: {sorted(missing)}")

        # Parse a string timestamp to datetime; leave already-typed ones alone.
        if df.schema["timestamp"] == pl.Utf8:
            df = df.with_columns(
                pl.col("timestamp").str.to_datetime(strict=False, exact=False)
            )
        self.df = df.sort("timestamp").drop_nulls(subset=["close"])

        self.timestamp = self.df["timestamp"].to_list()
        self.open = self.df["open"].to_numpy().astype(np.float64)
        self.high = self.df["high"].to_numpy().astype(np.float64)
        self.low = self.df["low"].to_numpy().astype(np.float64)
        self.close = self.df["close"].to_numpy().astype(np.float64)
        self.volume = self.df["volume"].to_numpy().astype(np.float64)
        self.n = self.df.height

    # ---------------------------------------------------------- constructors
    @classmethod
    def from_csv(cls, path: str | Path) -> "DataHandler":
        return cls(pl.read_csv(path))

    @classmethod
    def from_parquet(cls, path: str | Path) -> "DataHandler":
        return cls(pl.read_parquet(path))

    @classmethod
    def from_polars(cls, df: pl.DataFrame) -> "DataHandler":
        return cls(df)

    @classmethod
    def load(cls, path: str | Path) -> "DataHandler":
        """Auto-detect by extension (.csv / .parquet)."""
        path = Path(path)
        if path.suffix == ".parquet":
            return cls.from_parquet(path)
        return cls.from_csv(path)

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        return f"DataHandler(n={self.n}, {self.timestamp[0]} -> {self.timestamp[-1]})"
