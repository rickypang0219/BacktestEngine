"""Event definitions for the event-driven backtest engine.

Event flow per bar:
    MarketEvent -> (Strategy) -> SignalEvent -> (Portfolio) -> OrderEvent
    -> (ExecutionHandler) -> FillEvent -> (Portfolio updates state)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class EventType(Enum):
    MARKET = "MARKET"
    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"


@dataclass(slots=True)
class MarketEvent:
    """New bar available at index `bar_index`."""

    bar_index: int
    timestamp: datetime
    type: EventType = EventType.MARKET


@dataclass(slots=True)
class SignalEvent:
    """Strategy's desired target position in [-1, 0, 1] (fraction of equity)."""

    bar_index: int
    timestamp: datetime
    target_position: float
    type: EventType = EventType.SIGNAL


@dataclass(slots=True)
class OrderEvent:
    """Order in shares. Positive = buy, negative = sell.

    Executed at the NEXT bar's open to avoid lookahead bias.
    """

    bar_index: int
    timestamp: datetime
    quantity: float
    type: EventType = EventType.ORDER


@dataclass(slots=True)
class FillEvent:
    """Executed order with price, commission and slippage applied."""

    bar_index: int
    timestamp: datetime
    quantity: float
    fill_price: float
    commission: float
    slippage: float
    type: EventType = EventType.FILL
