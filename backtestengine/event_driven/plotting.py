"""Interactive plotly dashboard for backtest results (dark theme).

The price panel marks each FIFO round-trip trade with entry/exit arrows
coloured by outcome (green = winning trade, red = losing trade), and the
report ends with a scrollable lot-by-lot trade-history table.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .metrics import max_drawdown

BG = "#131722"
PANEL = "#1c2230"
GRID = "#2a2e39"
TEXT = "#d1d4dc"
DIM = "#787b86"
GREEN = "#26a69a"
RED = "#ef5350"
YELLOW = "#f5c542"
BLUE = "#42a5f5"
PINK = "#f48fb1"


def _metric_annotations(metrics: dict[str, float], n_trades: int) -> str:
    return (
        f"<b>收益率</b> {metrics['total_return']:.2%}    "
        f"<b>年化收益率</b> {metrics['cagr']:.2%}    "
        f"<b>最大回撤</b> {metrics['max_drawdown']:.2%}    "
        f"<b>波動率</b> {metrics['annual_volatility']:.2%}    "
        f"<b>夏普比率</b> {metrics['sharpe']:.3f}    "
        f"<b>卡瑪比率</b> {metrics['calmar']:.3f}    "
        f"<b>年換手率</b> {metrics['annual_turnover']:.2f}x    "
        f"<b>總佣金</b> {metrics['total_commission']:,.0f}    "
        f"<b>成交筆數</b> {n_trades}"
    )


def _add_roundtrip_markers(fig: go.Figure, closed_trades: pl.DataFrame) -> None:
    """Entry/exit arrows for each round-trip, green if the trade won, red if
    it lost. Long entry = ▲ / exit = ▼; short entry = ▼ / exit = ▲."""
    win: dict[str, list] = {"x": [], "y": [], "sym": [], "cd": []}
    loss: dict[str, list] = {"x": [], "y": [], "sym": [], "cd": []}

    for r in closed_trades.iter_rows(named=True):
        bucket = win if r["net_pnl"] >= 0 else loss
        long = r["side"] == "LONG"
        cd_common = [
            r["side"],
            r["net_pnl"],
            r["return_pct"],
            r["bars_held"],
        ]
        # entry
        bucket["x"].append(r["entry_time"])
        bucket["y"].append(r["entry_price"] * 0.985)
        bucket["sym"].append("triangle-up" if long else "triangle-down")
        bucket["cd"].append(["進場", r["entry_price"], *cd_common])
        # exit
        bucket["x"].append(r["exit_time"])
        bucket["y"].append(r["exit_price"] * 1.015)
        bucket["sym"].append("triangle-down" if long else "triangle-up")
        bucket["cd"].append(["出場", r["exit_price"], *cd_common])

    hover = (
        "%{customdata[2]} · %{customdata[0]}<br>"
        "價格 %{customdata[1]:.2f}<br>"
        "該筆淨利 %{customdata[3]:,.0f} (%{customdata[4]:.2%})<br>"
        "持倉 %{customdata[5]} bars<extra></extra>"
    )
    for bucket, color, name in (
        (win, GREEN, "盈利交易"),
        (loss, RED, "虧損交易"),
    ):
        if not bucket["x"]:
            continue
        fig.add_trace(
            go.Scatter(
                x=bucket["x"],
                y=bucket["y"],
                mode="markers",
                marker=dict(
                    symbol=bucket["sym"],
                    size=11,
                    color=color,
                    line=dict(width=1, color="rgba(255,255,255,0.55)"),
                ),
                name=name,
                customdata=bucket["cd"],
                hovertemplate=hover,
            ),
            row=1,
            col=1,
        )


def _fallback_fill_markers(fig: go.Figure, trades: pl.DataFrame) -> None:
    """Plain BUY/SELL squares when no round-trip ledger is supplied."""
    buys = trades.filter(pl.col("side") == "BUY")
    sells = trades.filter(pl.col("side") == "SELL")
    if len(buys):
        fig.add_trace(
            go.Scatter(
                x=buys["timestamp"].to_list(),
                y=buys["fill_price"].to_numpy() * 0.985,
                mode="markers+text",
                text=["B"] * len(buys),
                textposition="middle center",
                textfont=dict(color="white", size=9),
                marker=dict(symbol="square", size=14, color=GREEN),
                name="買入",
            ),
            row=1,
            col=1,
        )
    if len(sells):
        fig.add_trace(
            go.Scatter(
                x=sells["timestamp"].to_list(),
                y=sells["fill_price"].to_numpy() * 1.015,
                mode="markers+text",
                text=["S"] * len(sells),
                textposition="middle center",
                textfont=dict(color="white", size=9),
                marker=dict(symbol="square", size=14, color=RED),
                name="賣出",
            ),
            row=1,
            col=1,
        )


def _fmt_dt(v) -> str:
    if isinstance(v, datetime):
        return v.strftime("%Y-%m-%d")
    return str(v)[:10]


def _trade_table_html(closed_trades: pl.DataFrame | None) -> str:
    """A scrollable lot-by-lot trade-history table."""
    if closed_trades is None or closed_trades.is_empty():
        return '<p class="dim">沒有已平倉交易。</p>'

    rows = []
    for i, r in enumerate(closed_trades.iter_rows(named=True), 1):
        pnl_cls = "pos" if r["net_pnl"] >= 0 else "neg"
        side_cls = "long" if r["side"] == "LONG" else "short"
        side_label = "多" if r["side"] == "LONG" else "空"
        rows.append(
            "<tr>"
            f"<td class='num dim'>{i}</td>"
            f"<td><span class='tag {side_cls}'>{side_label}</span></td>"
            f"<td class='num'>{r['quantity']:,.2f}</td>"
            f"<td>{_fmt_dt(r['entry_time'])}</td>"
            f"<td class='num'>{r['entry_price']:,.2f}</td>"
            f"<td>{_fmt_dt(r['exit_time'])}</td>"
            f"<td class='num'>{r['exit_price']:,.2f}</td>"
            f"<td class='num'>{r['bars_held']}</td>"
            f"<td class='num'>{r['gross_pnl']:,.0f}</td>"
            f"<td class='num'>{r['commission']:,.0f}</td>"
            f"<td class='num {pnl_cls}'>{r['net_pnl']:,.0f}</td>"
            f"<td class='num {pnl_cls}'>{r['return_pct']:.2%}</td>"
            "</tr>"
        )

    header = (
        "<tr>"
        "<th>#</th><th>方向</th><th>數量</th>"
        "<th>進場時間</th><th>進場價</th>"
        "<th>出場時間</th><th>出場價</th>"
        "<th>持倉<br>(bars)</th>"
        "<th>毛利</th><th>佣金</th><th>淨利</th><th>收益率</th>"
        "</tr>"
    )
    return (
        "<div class='table-wrap'><table class='trades'>"
        f"<thead>{header}</thead><tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def _trade_stats_html(tm: dict[str, float] | None) -> str:
    if not tm or tm.get("n_trades", 0) == 0:
        return ""
    chips = [
        ("筆數", f"{int(tm['n_trades'])}", ""),
        ("勝率", f"{tm['trade_win_rate']:.2%}", ""),
        ("平均盈利", f"{tm['avg_win']:,.0f}", "pos"),
        ("平均虧損", f"{tm['avg_loss']:,.0f}", "neg"),
        ("盈虧比", f"{tm['win_loss_ratio']:.2f}", ""),
        ("獲利因子", f"{tm['trade_profit_factor']:.2f}", ""),
        ("最佳一筆", f"{tm['best_trade']:,.0f}", "pos"),
        ("最差一筆", f"{tm['worst_trade']:,.0f}", "neg"),
        ("平均持倉", f"{tm['avg_bars_held']:.1f} bars", ""),
    ]
    spans = "".join(
        f"<span class='chip'>{label} <b class='{cls}'>{val}</b></span>"
        for label, val, cls in chips
    )
    return f"<div class='stats'>{spans}</div>"


_TEMPLATE = """<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<title>{title}</title>
<style>
  :root {{ --bg:{bg}; --panel:{panel}; --grid:{grid}; --text:{text};
           --dim:{dim}; --green:{green}; --red:{red}; }}
  html,body {{ margin:0; background:var(--bg); color:var(--text);
    font-family:"Helvetica Neue",Arial,"PingFang TC","Microsoft JhengHei",sans-serif; }}
  .wrap {{ max-width:1400px; margin:0 auto; padding:8px 16px 48px; }}
  h2 {{ font-size:16px; font-weight:600; margin:28px 0 10px; }}
  .dim {{ color:var(--dim); }}
  .stats {{ display:flex; flex-wrap:wrap; gap:8px; margin:6px 0 14px; }}
  .chip {{ background:var(--panel); border:1px solid var(--grid);
    border-radius:6px; padding:6px 12px; font-size:13px; color:var(--dim); }}
  .chip b {{ color:var(--text); margin-left:4px; font-weight:600; }}
  .pos {{ color:var(--green); }}
  .neg {{ color:var(--red); }}
  .table-wrap {{ max-height:420px; overflow-y:auto; border:1px solid var(--grid);
    border-radius:8px; }}
  table.trades {{ border-collapse:collapse; width:100%; font-size:13px;
    font-variant-numeric:tabular-nums; }}
  table.trades thead th {{ position:sticky; top:0; background:var(--panel);
    color:var(--dim); font-weight:600; text-align:right; padding:8px 12px;
    border-bottom:1px solid var(--grid); white-space:nowrap; z-index:1; }}
  table.trades td {{ padding:7px 12px; border-bottom:1px solid var(--grid);
    text-align:left; }}
  table.trades td.num {{ text-align:right; }}
  table.trades tbody tr:hover {{ background:rgba(255,255,255,0.03); }}
  .tag {{ display:inline-block; min-width:18px; text-align:center;
    border-radius:4px; padding:1px 6px; font-size:12px; font-weight:600; }}
  .tag.long {{ background:rgba(38,166,154,0.18); color:var(--green); }}
  .tag.short {{ background:rgba(239,83,80,0.18); color:var(--red); }}
</style></head>
<body><div class="wrap">
  {fig}
  <h2>逐筆交易歷史 <span class="dim">· lot-by-lot（FIFO 配對，可捲動）</span></h2>
  {stats}
  {table}
</div></body></html>
"""


def plot_backtest(
    results: pl.DataFrame,
    trades: pl.DataFrame,
    metrics: dict[str, float],
    initial_capital: float,
    title: str = "Backtest",
    zscore: np.ndarray | None = None,
    threshold: float | None = None,
    closed_trades: pl.DataFrame | None = None,
    trade_metrics: dict[str, float] | None = None,
    output_path: str = "backtest_report.html",
) -> str:
    ts = results["timestamp"].to_list()
    equity = results["equity"].to_numpy()
    close = results["close"].to_numpy()

    has_z = zscore is not None
    rows = 5 if has_z else 4
    row_heights = [0.40, 0.12, 0.22, 0.13, 0.13] if has_z else [0.45, 0.13, 0.25, 0.17]
    subplot_titles = ["價格 / 交易訊號", "成交量", "資產走勢", "回撤"]
    if has_z:
        subplot_titles.insert(2, "Z-Score")

    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    # ---- row 1: candlestick + trade markers -------------------------------
    fig.add_trace(
        go.Candlestick(
            x=ts,
            open=results["open"],
            high=results["high"],
            low=results["low"],
            close=results["close"],
            name="OHLC",
            increasing_line_color=GREEN,
            increasing_fillcolor=GREEN,
            decreasing_line_color=RED,
            decreasing_fillcolor=RED,
        ),
        row=1,
        col=1,
    )

    if closed_trades is not None and not closed_trades.is_empty():
        _add_roundtrip_markers(fig, closed_trades)
    elif len(trades):
        _fallback_fill_markers(fig, trades)

    # ---- row 2: volume -----------------------------------------------------
    open_ = results["open"].to_numpy()
    vol_colors = np.where(close >= open_, GREEN, RED)
    fig.add_trace(
        go.Bar(
            x=ts,
            y=results["volume"],
            marker_color=vol_colors,
            name="成交量",
            opacity=0.6,
        ),
        row=2,
        col=1,
    )

    next_row = 3
    # ---- z-score panel -----------------------------------------------------
    if has_z:
        fig.add_trace(
            go.Scatter(x=ts, y=zscore, line=dict(color=BLUE, width=1), name="z-score"),
            row=next_row,
            col=1,
        )
        if threshold is not None:
            for level, color in ((threshold, GREEN), (-threshold, RED), (0, GRID)):
                fig.add_hline(
                    y=level,
                    line=dict(color=color, width=1, dash="dot"),
                    row=next_row,  # pyright: ignore[reportArgumentType]
                    col=1,  # pyright: ignore[reportArgumentType]
                )
        next_row += 1

    # ---- equity curve vs buy & hold ---------------------------------------
    strat_ret = (equity / initial_capital - 1) * 100
    bh_ret = (close / close[0] - 1) * 100
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=strat_ret,
            name="策略收益",
            line=dict(color=GREEN, width=2),
            fill="tozeroy",
            fillcolor="rgba(38,166,154,0.08)",
        ),
        row=next_row,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=bh_ret,
            name="買入持有",
            line=dict(color=YELLOW, width=1.2, dash="dot"),
        ),
        row=next_row,
        col=1,
    )
    next_row += 1

    # ---- drawdown ----------------------------------------------------------
    running_max = np.maximum.accumulate(equity)
    dd = (equity / running_max - 1) * 100
    mdd, peak, trough = max_drawdown(equity)
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=dd,
            name="回撤",
            line=dict(color=RED, width=1),
            fill="tozeroy",
            fillcolor="rgba(239,83,80,0.25)",
        ),
        row=next_row,
        col=1,
    )
    fig.add_annotation(
        x=ts[trough],
        y=dd[trough],
        text=f"MDD {mdd:.2%}",
        showarrow=True,
        arrowcolor=RED,
        font=dict(color=RED, size=10),
        row=next_row,
        col=1,
    )

    n_trades = len(trades)
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><sup>{_metric_annotations(metrics, n_trades)}</sup>",
            font=dict(color=TEXT, size=18),
            x=0.01,
        ),
        template="plotly_dark",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=TEXT, family="Helvetica Neue, Arial"),
        height=1100,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.035, x=0.5, xanchor="center"),
        hovermode="x unified",
        margin=dict(l=60, r=30, t=110, b=40),
    )
    fig.update_xaxes(
        gridcolor=GRID, showspikes=True, spikecolor=GRID, spikemode="across"
    )
    fig.update_yaxes(gridcolor=GRID)
    fig.update_yaxes(title_text="收益率 %", row=next_row - 1, col=1)
    fig.update_yaxes(title_text="回撤 %", row=next_row, col=1)
    for ann in getattr(fig.layout, "annotations", ()):
        ann.font = dict(color=TEXT, size=12)

    # ---- assemble custom page with scrollable trade-history table ----------
    fig_html = fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="bt-chart")
    page = _TEMPLATE.format(
        title=title,
        bg=BG,
        panel=PANEL,
        grid=GRID,
        text=TEXT,
        dim=DIM,
        green=GREEN,
        red=RED,
        fig=fig_html,
        stats=_trade_stats_html(trade_metrics),
        table=_trade_table_html(closed_trades),
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page)
    return output_path
