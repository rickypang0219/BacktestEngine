"""Lot-level (round-trip) trade tracking with FIFO matching.

Every fill is fed to `LotBook.on_fill`. Fills in the SAME direction as the
current net position open new lots; fills in the OPPOSITE direction close
existing lots FIFO (oldest first), each match producing a closed `Trade`.
A fill that crosses zero closes all open lots and opens a new one with the
remainder.

PnL uses signed quantities so longs and shorts share one formula:

    gross_pnl = (exit_price - entry_price) * lot_signed_qty

Commission is split pro-rata onto each matched portion (entry side from the
lot, exit side from the closing fill). Slippage is already baked into the
fill price, so it is not subtracted again here.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class Lot:
    """An open position slice still waiting to be closed."""

    entry_bar: int
    entry_time: datetime
    entry_price: float
    quantity: float  # signed: + long, - short
    commission: float  # entry-side commission still attached to this slice


@dataclass(slots=True)
class Trade:
    """A closed round-trip: one entry slice matched against one exit slice."""

    side: str  # "LONG" or "SHORT"
    quantity: float  # absolute shares closed
    entry_bar: int
    entry_time: datetime
    entry_price: float
    exit_bar: int
    exit_time: datetime
    exit_price: float
    gross_pnl: float
    commission: float  # entry + exit commission allocated to this round-trip
    net_pnl: float
    return_pct: float  # net pnl / entry notional
    bars_held: int


class LotBook:
    """FIFO ledger that turns a stream of fills into closed round-trip trades."""

    def __init__(self) -> None:
        self._open: deque[Lot] = deque()
        self.trades: list[Trade] = []

    def on_fill(
        self,
        bar_index: int,
        timestamp: datetime,
        quantity: float,
        fill_price: float,
        commission: float,
    ) -> None:
        """Match a fill against open lots FIFO, recording any closed trades."""
        if quantity == 0:
            return

        net = self._net_qty()
        # Same direction (or flat) -> purely opening / adding.
        if net == 0 or (net > 0) == (quantity > 0):
            self._open_lot(bar_index, timestamp, quantity, fill_price, commission)
            return

        # Opposite direction -> close lots FIFO, possibly crossing zero.
        remaining = quantity  # signed, opposite sign to net
        # Commission on the closing fill is split pro-rata across the shares it
        # actually closes. We allocate against the original fill quantity.
        exit_comm_per_share = commission / abs(quantity)

        while remaining != 0 and self._open:
            lot = self._open[0]
            close_qty = min(abs(lot.quantity), abs(remaining))  # shares to close
            self._record_trade(
                lot,
                exit_bar=bar_index,
                exit_time=timestamp,
                exit_price=fill_price,
                close_qty=close_qty,
                exit_commission=close_qty * exit_comm_per_share,
            )

            # Shrink or drop the lot.
            lot_sign = 1.0 if lot.quantity > 0 else -1.0
            new_lot_qty = (abs(lot.quantity) - close_qty) * lot_sign
            if new_lot_qty == 0:
                self._open.popleft()
            else:
                # Keep the entry commission attached to the still-open remainder.
                kept = abs(new_lot_qty) / abs(lot.quantity)
                lot.commission *= kept
                lot.quantity = new_lot_qty

            rem_sign = 1.0 if remaining > 0 else -1.0
            remaining = (abs(remaining) - close_qty) * rem_sign

        # Crossed zero: leftover opens a new lot in the new direction.
        if remaining != 0:
            leftover_comm = exit_comm_per_share * abs(remaining)
            self._open_lot(
                bar_index, timestamp, remaining, fill_price, leftover_comm
            )

    # ------------------------------------------------------------- internals
    def _net_qty(self) -> float:
        return sum(lot.quantity for lot in self._open)

    def _open_lot(
        self,
        bar_index: int,
        timestamp: datetime,
        quantity: float,
        fill_price: float,
        commission: float,
    ) -> None:
        self._open.append(
            Lot(
                entry_bar=bar_index,
                entry_time=timestamp,
                entry_price=fill_price,
                quantity=quantity,
                commission=commission,
            )
        )

    def _record_trade(
        self,
        lot: Lot,
        exit_bar: int,
        exit_time: datetime,
        exit_price: float,
        close_qty: float,
        exit_commission: float,
    ) -> None:
        lot_sign = 1.0 if lot.quantity > 0 else -1.0
        signed_closed = close_qty * lot_sign
        gross = (exit_price - lot.entry_price) * signed_closed

        # Entry commission allocated to the portion being closed.
        entry_commission = lot.commission * (close_qty / abs(lot.quantity))
        commission = entry_commission + exit_commission
        net = gross - commission

        entry_notional = lot.entry_price * close_qty
        self.trades.append(
            Trade(
                side="LONG" if lot_sign > 0 else "SHORT",
                quantity=close_qty,
                entry_bar=lot.entry_bar,
                entry_time=lot.entry_time,
                entry_price=lot.entry_price,
                exit_bar=exit_bar,
                exit_time=exit_time,
                exit_price=exit_price,
                gross_pnl=gross,
                commission=commission,
                net_pnl=net,
                return_pct=net / entry_notional if entry_notional else 0.0,
                bars_held=exit_bar - lot.entry_bar,
            )
        )
