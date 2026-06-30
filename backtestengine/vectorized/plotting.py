"""Visualizations for the vectorized backend."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
import seaborn as sns
from matplotlib.axes import Axes

BG = "#131722"
GRID = "#2a2e39"
TEXT = "#d1d4dc"
GREEN = "#26a69a"
RED = "#ef5350"
YELLOW = "#f5c542"


def heatmap(
    opt_result: pl.DataFrame,
    x: str,
    y: str,
    metric: str = "sharpe",
    output_path: str | Path | None = "vectorized_heatmap.png",
    show: bool = False,
    vmin: float | None = -2.0,
    vmax: float | None = 3.5,
    center: float | None = 1.0,
    cmap: str = "coolwarm_r",
    annot: bool = True,
    fmt: str = ".2f",
) -> str | Axes:
    """Pivot optimizer output into a Seaborn ``y × x`` metric heatmap.

    Parameter labels match the matrix cells exactly. The extra endpoint labels
    in the original reference implementation were grid edges, not cell labels,
    and would mislabel a Seaborn heatmap.
    """
    required = {x, y, metric}
    missing = required - set(opt_result.columns)
    if missing:
        raise ValueError(f"heatmap input is missing columns: {sorted(missing)}")
    if x == y:
        raise ValueError("heatmap x and y must be distinct parameter columns")

    table = (
        opt_result.select(x, y, metric)
        .group_by([y, x])
        .agg(pl.col(metric).mean())
        .sort([y, x])
        .to_pandas()
    )
    matrix = (
        table.pivot(index=y, columns=x, values=metric)
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    if matrix.empty:
        raise ValueError("heatmap input contains no parameter results")

    width = max(7.0, 0.72 * len(matrix.columns) + 3.0)
    height = max(5.0, 0.58 * len(matrix.index) + 2.5)
    fig, ax = plt.subplots(figsize=(width, height))
    sns.heatmap(
        matrix,
        ax=ax,
        annot=annot,
        fmt=fmt,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=center,
        annot_kws={"size": 7},
        cbar_kws={"label": metric},
    )
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"Heatmap of Parameter Set · {metric}")
    fig.tight_layout()

    if output_path is not None:
        output_path = str(output_path)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    if output_path is not None and not show:
        plt.close(fig)
        return output_path
    return ax


def plot_returns(
    timestamps: list,
    equity: np.ndarray,
    close: np.ndarray,
    initial_capital: float,
    title: str = "Cumulative Return of Market vs Strategy",
    output_path: str | Path | None = "vectorized_returns.png",
    show: bool = False,
) -> str | Axes:
    """Matplotlib comparison of strategy and buy-and-hold cumulative returns."""
    strategy_return = equity / initial_capital - 1.0
    benchmark_return = close / close[0] - 1.0

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(timestamps, benchmark_return, label="Market", linewidth=1.3)
    ax.plot(timestamps, strategy_return, label="Strategy", linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    if output_path is not None:
        output_path = str(output_path)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    if output_path is not None and not show:
        plt.close(fig)
        return output_path
    return ax


def plot_equity(
    timestamps: list,
    equity: np.ndarray,
    close: np.ndarray,
    initial_capital: float,
    title: str = "Vectorized backtest run",
    output_path: str = "vectorized_run.html",
) -> str:
    """Strategy equity vs buy & hold (% return)."""
    strat = (equity / initial_capital - 1.0) * 100
    bh = (close / close[0] - 1.0) * 100
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=timestamps, y=strat, name="策略收益", line=dict(color=GREEN, width=2)
        )
    )
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=bh,
            name="買入持有",
            line=dict(color=YELLOW, width=1.2, dash="dot"),
        )
    )
    fig.update_layout(
        title=f"<b>{title}</b>",
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=TEXT),
        yaxis_title="收益率 %",
        height=500,
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
