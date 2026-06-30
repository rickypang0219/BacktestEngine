"""PostTrade — a vectorized trade log from a position series.

Each maximal run of a constant non-zero position sign is one trade: you enter
at the close of the bar the position turns on, and exit at the close of the bar
it turns off (or the last bar). This is **position-level**, not lot-level: it
matches the discrete long/flat/short positions a vectorized strategy emits, and
needs no FIFO queue, so it stays fast.

For partial-lot FIFO matching (averaging in/out, true IB-style lots), use the
event-driven engine in ``backtest/`` on the optimal parameters this finds.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from backtestengine.event_driven.ledger import LotBook


class PostTrade:
    def __init__(
        self, commission_rate: float = 0.0005, slippage_bps: float = 0.0
    ) -> None:
        self.cost_rate = commission_rate + slippage_bps / 10_000.0

    def build_trade_log_from_fills(
        self,
        timestamps: list,
        traded_quantity: np.ndarray,
        fill_price: np.ndarray,
        commissions: np.ndarray,
    ) -> pl.DataFrame:
        """Build closed round trips from actual OMS fills.

        This avoids assigning the signal bar's close to a trade that really
        executed on the following bar. Open lots are intentionally excluded
        from closed-trade statistics.
        """
        book = LotBook()
        for i, quantity in enumerate(traded_quantity):
            if quantity == 0.0:
                continue
            book.on_fill(
                bar_index=i,
                timestamp=timestamps[i],
                quantity=float(quantity),
                fill_price=float(fill_price[i]),
                commission=float(commissions[i]),
            )

        if not book.trades:
            return pl.DataFrame()
        return pl.DataFrame(
            {
                "side": [t.side for t in book.trades],
                "quantity": [t.quantity for t in book.trades],
                "entry_time": [t.entry_time for t in book.trades],
                "entry_price": [t.entry_price for t in book.trades],
                "exit_time": [t.exit_time for t in book.trades],
                "exit_price": [t.exit_price for t in book.trades],
                "bars_held": [t.bars_held for t in book.trades],
                "gross_pnl": [t.gross_pnl for t in book.trades],
                "commission": [t.commission for t in book.trades],
                "return_pct": [t.return_pct for t in book.trades],
                "pnl": [t.net_pnl for t in book.trades],
            }
        )

    def build_trade_log(
        self,
        timestamps: list,
        close: np.ndarray,
        positions: np.ndarray,
        equity: np.ndarray | None = None,
        allocation: float = 1.0,
    ) -> pl.DataFrame:
        """One row per round-trip: entry/exit time & price, direction, return,
        approximate PnL (in currency if ``equity`` is supplied), bars held."""
        n = len(close)
        sign = np.sign(positions).astype(np.int64)

        # Segment boundaries: indices where the sign changes (+ array ends).
        change = np.flatnonzero(np.diff(sign) != 0) + 1
        bounds = np.concatenate(([0], change, [n]))

        rows = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            direction = sign[a]
            if direction == 0:
                continue
            exit_idx = min(b, n - 1)  # bar the position closed/flipped on
            weight = float(abs(positions[a]))
            entry_px = float(close[a])
            exit_px = float(close[exit_idx])
            ret = direction * (exit_px / entry_px - 1.0)
            net_ret = ret - 2.0 * weight * self.cost_rate  # entry + exit cost
            notional = (
                (float(equity[a]) if equity is not None else 1.0) * weight * allocation
            )
            rows.append(
                {
                    "side": "LONG" if direction > 0 else "SHORT",
                    "weight": weight,
                    "entry_time": timestamps[a],
                    "entry_price": entry_px,
                    "exit_time": timestamps[exit_idx],
                    "exit_price": exit_px,
                    "bars_held": int(exit_idx - a),
                    "return_pct": float(net_ret),
                    "pnl": float(net_ret * notional),
                }
            )

        if not rows:
            return pl.DataFrame()
        return pl.DataFrame(rows)

    @staticmethod
    def stats(trade_log: pl.DataFrame) -> dict[str, float]:
        """Per-trade summary statistics."""
        if trade_log.is_empty():
            return {"n_trades": 0.0}
        pnl = trade_log["pnl"].to_numpy()
        ret = trade_log["return_pct"].to_numpy()
        bars = trade_log["bars_held"].to_numpy()
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        gross_profit = float(wins.sum())
        gross_loss = float(-losses.sum())
        return {
            "n_trades": float(len(pnl)),
            "win_rate": float(len(wins) / len(pnl)),
            "avg_return": float(ret.mean()),
            "avg_win": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss": float(-losses.mean()) if len(losses) else 0.0,
            "profit_factor": gross_profit / gross_loss if gross_loss > 0 else np.inf,
            "best_trade": float(pnl.max()),
            "worst_trade": float(pnl.min()),
            "avg_bars_held": float(bars.mean()),
        }
