"""Vectorized P&L core — turn a position array into an equity curve.

Convention (close-to-close, no lookahead):
  * ``positions[i]`` is the exposure decided at bar i's close.
  * It earns the bar i -> i+1 return, i.e. ``gross[i] = positions[i-1] * r[i]``
    where ``r[i] = close[i]/close[i-1] - 1``.
  * Re-balancing from ``positions[i-1]`` to ``positions[i]`` incurs a cost
    ``|Δposition| * (commission_rate + slippage_bps/1e4)`` charged at bar i.

This is intentionally a frictionless close-to-close approximation built for
speed, not a fill simulation. For exact next-open fills, slippage and
lot-level accounting, use the event-driven engine in ``backtest/``.

Both a single-series path and a batched ``(n, k)`` path (k parameter combos at
once) are provided so ``Backtest.optimize`` can sweep a whole grid in one go.
"""

from __future__ import annotations

import numpy as np
from numba import njit


def _returns(close: np.ndarray) -> np.ndarray:
    r = np.zeros_like(close)
    r[1:] = close[1:] / close[:-1] - 1.0
    return r


def equity_curve(
    close: np.ndarray,
    positions: np.ndarray,
    initial_capital: float = 1_000_000.0,
    commission_rate: float = 0.0005,
    slippage_bps: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(equity, net_returns)`` for one position series."""
    r = _returns(close)

    prev_pos = np.zeros_like(positions)
    prev_pos[1:] = positions[:-1]
    gross = prev_pos * r

    turnover = np.empty_like(positions)
    turnover[0] = abs(positions[0])
    turnover[1:] = np.abs(positions[1:] - positions[:-1])
    cost_rate = commission_rate + slippage_bps / 10_000.0

    net = gross - turnover * cost_rate
    equity = initial_capital * np.cumprod(1.0 + net)
    return equity, net


def batch_equity_curve(
    close: np.ndarray,
    P: np.ndarray,  # (n, k)
    initial_capital: float = 1_000_000.0,
    commission_rate: float = 0.0005,
    slippage_bps: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized over k parameter combinations at once. ``P`` is ``(n, k)``;
    returns ``(equity, net)`` each ``(n, k)``."""
    r = _returns(close)[:, None]

    prev_pos = np.zeros_like(P)
    prev_pos[1:, :] = P[:-1, :]
    gross = prev_pos * r

    turnover = np.empty_like(P)
    turnover[0, :] = np.abs(P[0, :])
    turnover[1:, :] = np.abs(P[1:, :] - P[:-1, :])
    cost_rate = commission_rate + slippage_bps / 10_000.0

    net = gross - turnover * cost_rate
    equity = initial_capital * np.cumprod(1.0 + net, axis=0)
    return equity, net


# --------------------------------------------------------------------------- #
# Fixed-share mode: signal and OMS state are deliberately separate:
#
# * ``positions`` is the strategy direction (-1/0/1), not a live portfolio
#   weight.
# * ``shares`` is the OMS position.  It is sized once when the signal changes
#   and remains fixed while the signal is unchanged.
#
# Consequently a price move changes the market value/exposure of the OMS
# position but never creates a rebalance order by itself.
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _fixed_share_loop(
    close: np.ndarray,
    eff: np.ndarray,  # effective signal per bar (already lagged by 1)
    initial_capital: float,
    allocation: float,
    cost_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = close.shape[0]
    equity = np.empty(n)
    share_path = np.empty(n)
    traded_quantity = np.zeros(n)
    fill_price = np.full(n, np.nan)
    commission = np.zeros(n)
    cash = initial_capital
    shares = 0.0
    prev = 0.0
    for i in range(n):
        if eff[i] != prev:  # signal changed -> re-target shares (the only trade)
            eq = cash + shares * close[i]
            target = eff[i] * allocation * eq / close[i]
            delta = target - shares
            fee = abs(delta) * close[i] * cost_rate
            cash -= delta * close[i] + fee
            shares = target
            prev = eff[i]
            traded_quantity[i] = delta
            fill_price[i] = close[i]
            commission[i] = fee
        equity[i] = cash + shares * close[i]
        share_path[i] = shares
    return equity, share_path, traded_quantity, fill_price, commission


@njit(cache=True)
def _fixed_share_next_open_loop(
    close: np.ndarray,
    open_: np.ndarray,
    positions: np.ndarray,
    initial_capital: float,
    allocation: float,
    rate: float,
    slip_bps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decide target at close[i]; fill the order at open[i+1] (queued), with
    slippage on the open and commission on notional. Trades only on a direction
    change. This mirrors the event-driven engine's arithmetic exactly."""
    n = close.shape[0]
    equity = np.empty(n)
    share_path = np.empty(n)
    traded_quantity = np.zeros(n)
    fill_price = np.full(n, np.nan)
    commission = np.zeros(n)
    cash = initial_capital
    shares = 0.0
    pending = 0.0
    for i in range(n):
        if pending != 0.0:  # fill order queued on the previous bar at this open
            side = 1.0 if pending > 0.0 else -1.0
            fill = open_[i] + side * open_[i] * slip_bps / 10_000.0
            fee = abs(pending) * fill * rate
            cash -= pending * fill + fee
            shares += pending
            traded_quantity[i] = pending
            fill_price[i] = fill
            commission[i] = fee
            pending = 0.0
        eq = cash + shares * close[i]
        target = positions[i] * allocation * eq / close[i]
        cur_dir = np.sign(shares)
        if not (positions[i] == cur_dir and cur_dir != 0.0):
            delta = target - shares
            if delta != 0.0:
                pending = delta  # queue for next bar's open
        equity[i] = cash + shares * close[i]
        share_path[i] = shares
    return equity, share_path, traded_quantity, fill_price, commission


def _validate_fixed_share_inputs(
    close: np.ndarray,
    positions: np.ndarray,
    allocation: float,
    fill: str,
    open_prices: np.ndarray | None,
) -> None:
    if close.ndim != 1 or positions.ndim != 1 or len(close) != len(positions):
        raise ValueError("close and positions must be 1-D arrays of equal length")
    if not 0.0 <= allocation <= 1.0:
        raise ValueError("allocation must be between 0 and 1")
    if fill not in ("close", "next_open"):
        raise ValueError("fill must be 'close' or 'next_open'")
    if np.any(~np.isfinite(close)) or np.any(close <= 0):
        raise ValueError("close prices must be finite and strictly positive")
    invalid_signal = np.any(~np.isfinite(positions)) or np.any(
        ~np.isin(positions, (-1.0, 0.0, 1.0))
    )
    if invalid_signal:
        raise ValueError("fixed_share positions are direction signals: only -1, 0, 1")
    if fill == "next_open":
        if open_prices is None:
            raise ValueError("fill='next_open' requires open_prices")
        if open_prices.shape != close.shape:
            raise ValueError("open_prices must have the same shape as close")
        if np.any(~np.isfinite(open_prices)) or np.any(open_prices <= 0):
            raise ValueError("open prices must be finite and strictly positive")


def fixed_share_portfolio(
    close: np.ndarray,
    positions: np.ndarray,
    initial_capital: float = 1_000_000.0,
    allocation: float = 0.30,
    commission_rate: float = 0.0005,
    slippage_bps: float = 0.0,
    fill: str = "close",
    open_prices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate fixed-share OMS accounting.

    Returns ``(equity, shares, traded_quantity, fill_price, commission)``.
    The signal is lagged to its executable bar; ``shares`` only changes on an
    actual signal transition.
    """
    close = np.asarray(close, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)
    if open_prices is not None:
        open_prices = np.asarray(open_prices, dtype=np.float64)
    _validate_fixed_share_inputs(close, positions, allocation, fill, open_prices)

    if fill == "next_open":
        assert open_prices is not None
        return _fixed_share_next_open_loop(
            close,
            open_prices,
            positions,
            initial_capital,
            allocation,
            commission_rate,
            slippage_bps,
        )

    eff = np.zeros_like(positions)
    eff[1:] = positions[:-1]
    cost_rate = commission_rate + slippage_bps / 10_000.0
    return _fixed_share_loop(close, eff, initial_capital, allocation, cost_rate)


def fixed_share_equity_curve(
    close: np.ndarray,
    positions: np.ndarray,
    initial_capital: float = 1_000_000.0,
    allocation: float = 0.30,
    commission_rate: float = 0.0005,
    slippage_bps: float = 0.0,
    fill: str = "close",
    open_prices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold fixed shares between signal changes; trade only on a position
    change, deploying ``allocation`` of current equity. Returns
    ``(equity, net_returns)``.

    ``fill``:
      * ``"close"`` (default) — signal at bar i-1 fills at bar i's close.
      * ``"next_open"`` — decide at bar i's close, fill at bar i+1's open with
        slippage on the open (matches the event-driven engine)."""
    equity, _, _, _, _ = fixed_share_portfolio(
        close,
        positions,
        initial_capital,
        allocation,
        commission_rate,
        slippage_bps,
        fill,
        open_prices,
    )
    net = np.empty_like(equity)
    net[0] = equity[0] / initial_capital - 1.0
    net[1:] = equity[1:] / equity[:-1] - 1.0
    return equity, net
