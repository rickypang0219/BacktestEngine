# BacktestEngine

Event-loop based backtest engine with interactive plotly visualization.

## Architecture

Event flow per bar (no lookahead — signal at bar `i` close, fill at bar `i+1` open):

```
MarketEvent ─▶ Strategy ─▶ SignalEvent ─▶ Portfolio ─▶ OrderEvent
                                                          │ (queued)
              next bar's open ◀── ExecutionHandler ◀──────┘
                   │
               FillEvent (commission + slippage applied)
```

- `backtest/engine.py` — event loop, portfolio accounting, execution simulation
- `backtest/strategy.py` — `Strategy` base class + `ZScoreStrategy` (numba-accelerated)
- `backtest/metrics.py` — Sharpe, Sortino, Calmar, MDD, turnover, commission, etc.
- `backtest/plotting.py` — dark-theme interactive plotly dashboard
- `backtest/data.py` — yfinance → polars OHLCV loader

## Usage

```bash
uv run python main.py            # NVDA daily z-score backtest
open backtest_report.html        # interactive report
```

```python
from backtest import BacktestEngine, ZScoreStrategy, compute_metrics
from backtest.data import load_yfinance

data = load_yfinance("NVDA", period="5y")
strategy = ZScoreStrategy(data, window=20, threshold=1.5)
engine = BacktestEngine(data, strategy, initial_capital=1_000_000,
                        commission_rate=0.0005, slippage_bps=1.0)
results = engine.run()
metrics = compute_metrics(results, 1_000_000)
trades = engine.trades()
```

Custom strategies: subclass `Strategy`, implement `compute_signals()` filling
`self._target` with per-bar target direction in {-1, 0, 1}.

## Rust + Tauri replay app (`tauri-app/`)

Rust port of the engine with a Tauri desktop frontend (TradingView
lightweight-charts). Press **▶ 回放** to run the backtest bar-by-bar and watch
PnL/metrics update live, like a real-time trading feed. Speed slider,
pause/stop, and strategy parameters are adjustable in the UI.

- `src-tauri/src/engine.rs` — event loop (`VecDeque` queue), portfolio, fills
- `src-tauri/src/strategy.rs` — z-score strategy (rolling stats, ddof=1)
- `src-tauri/src/metrics.rs` — same formulas as the Python version
- `src-tauri/src/data.rs` — data handler, reads external OHLCV CSV
- `dist/` — static frontend (no node needed), vendored lightweight-charts

```bash
# 1. export data (and Python reference metrics) for the Rust engine
PYTHONPATH=. uv run python scripts/export_data.py

# 2. validate the Rust engine against the Python reference
cd tauri-app/src-tauri && cargo test

# 3. launch the desktop app
cargo run
```

The replay streams Tauri `bar` events (OHLCV + position + equity + running
metrics) from a tokio task to the webview; the engine itself is synchronous
and identical in semantics to the Python version (signal on bar i close,
fill at bar i+1 open).
