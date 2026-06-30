"""Performance metrics computed from the engine's per-bar results."""

from __future__ import annotations

import numpy as np
import polars as pl


def max_drawdown(equity: np.ndarray) -> tuple[float, int, int]:
    """Return (max drawdown as positive fraction, peak index, trough index)."""
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1.0
    trough = int(np.argmin(drawdown))
    peak = int(np.argmax(equity[: trough + 1])) if trough > 0 else 0
    return float(-drawdown[trough]), peak, trough


def compute_metrics(
    results: pl.DataFrame,
    initial_capital: float,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    equity = results["equity"].to_numpy().astype(np.float64)
    commission = results["commission"].to_numpy()
    traded_value = results["traded_value"].to_numpy()
    n = len(equity)

    returns = np.diff(equity) / equity[:-1]
    total_return = equity[-1] / initial_capital - 1.0
    years = n / periods_per_year
    cagr = (equity[-1] / initial_capital) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    ann_vol = float(np.std(returns, ddof=1) * np.sqrt(periods_per_year))
    excess = returns - risk_free_rate / periods_per_year
    sharpe = (
        float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(periods_per_year))
        if np.std(excess, ddof=1) > 0
        else 0.0
    )
    downside = excess[excess < 0]
    sortino = (
        float(np.mean(excess) / np.std(downside, ddof=1) * np.sqrt(periods_per_year))
        if len(downside) > 1 and np.std(downside, ddof=1) > 0
        else 0.0
    )

    mdd, _, _ = max_drawdown(equity)
    calmar = cagr / mdd if mdd > 0 else 0.0

    avg_equity = float(np.mean(equity))
    annual_turnover = (
        float(np.sum(traded_value)) / avg_equity / years if years > 0 else 0.0
    )

    win_rate = float(np.mean(returns > 0)) if len(returns) else 0.0
    gross_profit = float(np.sum(returns[returns > 0]))
    gross_loss = float(-np.sum(returns[returns < 0]))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "annual_volatility": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": float(calmar),
        "max_drawdown": float(mdd),
        "annual_turnover": annual_turnover,
        "total_commission": float(np.sum(commission)),
        "total_traded_value": float(np.sum(traded_value)),
        "win_rate_daily": win_rate,
        "profit_factor": float(profit_factor),
        "n_bars": float(n),
    }


def compute_trade_metrics(closed_trades: pl.DataFrame) -> dict[str, float]:
    """Per-round-trip statistics from the FIFO-matched closed-trade ledger."""
    if closed_trades.is_empty():
        return {
            "n_trades": 0.0,
            "trade_win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "win_loss_ratio": 0.0,
            "trade_profit_factor": 0.0,
            "avg_pnl": 0.0,
            "best_trade": 0.0,
            "worst_trade": 0.0,
            "avg_bars_held": 0.0,
        }

    pnl = closed_trades["net_pnl"].to_numpy().astype(np.float64)
    bars_held = closed_trades["bars_held"].to_numpy().astype(np.float64)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    gross_profit = float(np.sum(wins))
    gross_loss = float(-np.sum(losses))
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(-np.mean(losses)) if len(losses) else 0.0

    return {
        "n_trades": float(len(pnl)),
        "trade_win_rate": float(len(wins) / len(pnl)),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "win_loss_ratio": avg_win / avg_loss if avg_loss > 0 else np.inf,
        "trade_profit_factor": gross_profit / gross_loss if gross_loss > 0 else np.inf,
        "avg_pnl": float(np.mean(pnl)),
        "best_trade": float(np.max(pnl)),
        "worst_trade": float(np.min(pnl)),
        "avg_bars_held": float(np.mean(bars_held)),
    }


def format_trade_metrics(tm: dict[str, float]) -> str:
    lines = [
        f"  Closed Trades     : {int(tm['n_trades']):>10d}",
        f"  Trade Win Rate    : {tm['trade_win_rate']:>10.2%}",
        f"  Avg Win           : {tm['avg_win']:>10,.2f}",
        f"  Avg Loss          : {tm['avg_loss']:>10,.2f}",
        f"  Win/Loss Ratio    : {tm['win_loss_ratio']:>10.3f}",
        f"  Profit Factor     : {tm['trade_profit_factor']:>10.3f}",
        f"  Avg PnL / Trade   : {tm['avg_pnl']:>10,.2f}",
        f"  Best Trade        : {tm['best_trade']:>10,.2f}",
        f"  Worst Trade       : {tm['worst_trade']:>10,.2f}",
        f"  Avg Bars Held     : {tm['avg_bars_held']:>10.1f}",
    ]
    return "\n".join(lines)


def format_metrics(metrics: dict[str, float], n_trades: int = 0) -> str:
    lines = [
        f"  Total Return      : {metrics['total_return']:>10.2%}",
        f"  CAGR              : {metrics['cagr']:>10.2%}",
        f"  Annual Volatility : {metrics['annual_volatility']:>10.2%}",
        f"  Sharpe Ratio      : {metrics['sharpe']:>10.3f}",
        f"  Sortino Ratio     : {metrics['sortino']:>10.3f}",
        f"  Calmar Ratio      : {metrics['calmar']:>10.3f}",
        f"  Max Drawdown      : {metrics['max_drawdown']:>10.2%}",
        f"  Annual Turnover   : {metrics['annual_turnover']:>10.2f}x",
        f"  Total Commission  : {metrics['total_commission']:>10,.2f}",
        f"  Win Rate (daily)  : {metrics['win_rate_daily']:>10.2%}",
        f"  Profit Factor     : {metrics['profit_factor']:>10.3f}",
        f"  Trades            : {n_trades:>10d}",
        f"  Bars              : {int(metrics['n_bars']):>10d}",
    ]
    return "\n".join(lines)
