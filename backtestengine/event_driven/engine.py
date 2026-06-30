"""Event-loop based backtest engine.

Per bar i the loop:
  1. pushes a MarketEvent
  2. ExecutionHandler fills any order queued on bar i-1 at bar i's OPEN
     (plus slippage), charging commission -> FillEvent
  3. Portfolio marks to market at bar i's CLOSE
  4. Strategy emits a SignalEvent using data up to bar i
  5. Portfolio converts the signal into an OrderEvent (in shares), which is
     queued for execution at bar i+1's open

This ordering guarantees no lookahead: decisions made on bar i's close are
executed at bar i+1's open.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import polars as pl

from .events import (
    EventType,
    FillEvent,
    MarketEvent,
    OrderEvent,
    SignalEvent,
)
from .ledger import LotBook
from .strategy import Strategy


class BacktestEngine:
    def __init__(
        self,
        data: pl.DataFrame,
        strategy: Strategy,
        initial_capital: float = 1_000_000.0,
        commission_rate: float = 0.0005,
        slippage_bps: float = 0.0,
        min_commission: float = 0.0,
        allocation: float = 0.30,
    ) -> None:
        """`data` must contain: timestamp, open, high, low, close, volume."""
        required = {"timestamp", "open", "high", "low", "close", "volume"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"data is missing columns: {missing}")

        self.data = data
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_bps = slippage_bps
        self.min_commission = min_commission
        if not 0.0 <= allocation <= 1.0:
            raise ValueError("allocation must be between 0 and 1")
        self.allocation = allocation

        self.n = len(data)
        self.timestamps = data["timestamp"].to_list()
        self.open = data["open"].to_numpy()
        self.close = data["close"].to_numpy()

        # state
        self.cash = initial_capital
        self.shares = 0.0
        self.pending_order: OrderEvent | None = None

        # per-bar records
        self.equity = np.full(self.n, initial_capital)
        self.position_shares = np.zeros(self.n)
        self.position_dir = np.zeros(self.n)
        self.signal_position = np.zeros(self.n)
        self.commissions = np.zeros(self.n)
        self.traded_value = np.zeros(self.n)
        self.fills: list[FillEvent] = []
        self.lotbook = LotBook()

    # ------------------------------------------------------------- handlers
    def _execute_pending(self, i: int) -> None:
        """Fill the order queued on the previous bar at this bar's open."""
        order = self.pending_order
        self.pending_order = None
        if order is None or order.quantity == 0:
            return

        side = 1.0 if order.quantity > 0 else -1.0
        slip = self.open[i] * self.slippage_bps / 10_000.0
        fill_price = self.open[i] + side * slip
        notional = abs(order.quantity) * fill_price
        commission = max(notional * self.commission_rate, self.min_commission)

        self.cash -= order.quantity * fill_price + commission
        self.shares += order.quantity
        self.commissions[i] += commission
        self.traded_value[i] += notional

        self.fills.append(
            FillEvent(
                bar_index=i,
                timestamp=self.timestamps[i],
                quantity=order.quantity,
                fill_price=fill_price,
                commission=commission,
                slippage=abs(slip) * abs(order.quantity),
            )
        )

        # FIFO round-trip matching for lot-level PnL.
        self.lotbook.on_fill(
            bar_index=i,
            timestamp=self.timestamps[i],
            quantity=order.quantity,
            fill_price=fill_price,
            commission=commission,
        )

    def _on_signal(self, signal: SignalEvent) -> OrderEvent | None:
        """Translate target direction (-1/0/1) into an order in shares,
        sized off current equity at this bar's close."""
        i = signal.bar_index
        equity = self.cash + self.shares * self.close[i]
        target_shares = (
            signal.target_position * self.allocation * equity / self.close[i]
        )
        delta = target_shares - self.shares
        # ignore dust rebalances when direction is unchanged
        current_dir = np.sign(self.shares)
        if signal.target_position == current_dir and current_dir != 0:
            return None
        if delta == 0:
            return None
        return OrderEvent(bar_index=i, timestamp=signal.timestamp, quantity=delta)

    # ----------------------------------------------------------------- run
    def run(self) -> pl.DataFrame:
        self.strategy.compute_signals()
        events: deque = deque()

        for i in range(self.n):
            events.append(MarketEvent(bar_index=i, timestamp=self.timestamps[i]))

            while events:
                event = events.popleft()

                if event.type is EventType.MARKET:
                    # 1) fill order queued on the previous bar at this open
                    self._execute_pending(i)
                    # 2) strategy reacts to this bar -> signal
                    target = self.strategy.on_bar(i)
                    self.signal_position[i] = target
                    events.append(
                        SignalEvent(
                            bar_index=i,
                            timestamp=self.timestamps[i],
                            target_position=float(target),
                        )
                    )

                elif event.type is EventType.SIGNAL:
                    order = self._on_signal(event)
                    if order is not None:
                        events.append(order)

                elif event.type is EventType.ORDER:
                    # queue for execution at next bar's open
                    self.pending_order = event

            # mark to market at close
            self.equity[i] = self.cash + self.shares * self.close[i]
            self.position_shares[i] = self.shares
            self.position_dir[i] = np.sign(self.shares)

        return self.results()

    # ------------------------------------------------------------- results
    def results(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "timestamp": self.timestamps,
                "open": self.open,
                "high": self.data["high"],
                "low": self.data["low"],
                "close": self.close,
                "volume": self.data["volume"],
                "position": self.position_dir,
                "signal_position": self.signal_position,
                "position_shares": self.position_shares,
                "equity": self.equity,
                "commission": self.commissions,
                "traded_value": self.traded_value,
            }
        )

    def trades(self) -> pl.DataFrame:
        if not self.fills:
            return pl.DataFrame()
        return pl.DataFrame(
            {
                "timestamp": [f.timestamp for f in self.fills],
                "bar_index": [f.bar_index for f in self.fills],
                "side": ["BUY" if f.quantity > 0 else "SELL" for f in self.fills],
                "quantity": [f.quantity for f in self.fills],
                "fill_price": [f.fill_price for f in self.fills],
                "commission": [f.commission for f in self.fills],
            }
        )

    def closed_trades(self) -> pl.DataFrame:
        """Round-trip trades (FIFO-matched): one row per closed lot, with
        entry/exit price and net PnL — IB-style lot-by-lot ledger."""
        t = self.lotbook.trades
        if not t:
            return pl.DataFrame()
        return pl.DataFrame(
            {
                "side": [x.side for x in t],
                "quantity": [x.quantity for x in t],
                "entry_time": [x.entry_time for x in t],
                "entry_price": [x.entry_price for x in t],
                "exit_time": [x.exit_time for x in t],
                "exit_price": [x.exit_price for x in t],
                "bars_held": [x.bars_held for x in t],
                "gross_pnl": [x.gross_pnl for x in t],
                "commission": [x.commission for x in t],
                "net_pnl": [x.net_pnl for x in t],
                "return_pct": [x.return_pct for x in t],
            }
        )
