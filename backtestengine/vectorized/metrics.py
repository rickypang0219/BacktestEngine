"""Vectorized performance metrics — single series and batched (axis=0).

The batched form powers ``Backtest.optimize``: feed it the ``(n, k)`` equity
and net-return matrices and get one metric value per column (parameter combo)
in a single numpy pass.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def _as_2d(a: np.ndarray) -> tuple[np.ndarray, bool]:
    if a.ndim == 1:
        return a[:, None], True
    return a, False


def batch_metrics(
    equity: np.ndarray,  # (n, k) or (n,)
    net: np.ndarray,  # (n, k) or (n,)
    initial_capital: float,
    periods_per_year: int = 252,
) -> dict[str, np.ndarray]:
    """Metrics per column. Scalars in -> length-1 arrays out; callers that
    pass 1-D arrays get length-1 arrays back (see :func:`compute_metrics`)."""
    eq, _ = _as_2d(equity)
    nt, _ = _as_2d(net)
    n = eq.shape[0]
    years = n / periods_per_year

    total_return = eq[-1] / initial_capital - 1.0
    cagr = np.where(
        years > 0, (eq[-1] / initial_capital) ** (1.0 / max(years, EPS)) - 1.0, 0.0
    )

    mean = nt.mean(axis=0)
    std = nt.std(axis=0, ddof=1)
    ann_vol = std * np.sqrt(periods_per_year)
    sharpe = np.where(std > EPS, mean / (std + EPS) * np.sqrt(periods_per_year), 0.0)

    downside = np.sqrt(np.mean(np.minimum(nt, 0.0) ** 2, axis=0))
    sortino = np.where(
        downside > EPS, mean / (downside + EPS) * np.sqrt(periods_per_year), 0.0
    )

    running_max = np.maximum.accumulate(eq, axis=0)
    drawdown = eq / running_max - 1.0
    mdd = -drawdown.min(axis=0)
    calmar = np.where(mdd > EPS, cagr / (mdd + EPS), 0.0)

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annual_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
    }


def compute_metrics(
    equity: np.ndarray,
    net: np.ndarray,
    initial_capital: float,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Single-series convenience wrapper around :func:`batch_metrics`."""
    out = batch_metrics(equity, net, initial_capital, periods_per_year)
    return {k: float(np.asarray(v).reshape(-1)[0]) for k, v in out.items()}
