# BacktestEngine

Event-loop based backtest engine with interactive plotly visualization.

## Install as a reusable library

The distribution and main Python namespace are both named `backtestengine`.
Choose the execution model explicitly:

```python
from backtestengine.vectorized import Backtest
# or:
from backtestengine.event_driven import Backtest
```

For development, install it into another project's environment in editable
mode. Changes made in this repository will become available immediately:

```bash
cd /path/to/another-project
uv add --editable /Users/kachunpang/BacktestEngine
```

With `pip`:

```bash
python -m pip install -e /Users/kachunpang/BacktestEngine
```

You can then import it from any working directory:

```python
from backtestengine.vectorized import (
    Backtest,
    DataHandler,
    MACrossStrategy,
    PostTrade,
    ZScoreStrategy,
    fixed_share_portfolio,
)

data = DataHandler.from_csv("/absolute/path/to/OHLCV.csv")
strategy = ZScoreStrategy(window=20, threshold=2.0)
backtest = Backtest(strategy, data, allocation=0.30)
result = backtest.run()

print(result.metrics)
print(result.position_shares)

grid, heatmap_path = backtest.optimize_and_plot_heatmap(
    {
        "window": [10, 20, 30, 40],
        "threshold": [1.0, 1.5, 2.0, 2.5],
    },
    metric="sharpe",
    output_path="sharpe_heatmap.png",
)
backtest.plot_returns(result, output_path="returns.png")
```

The heatmap accepts exactly two parameter axes plus one colour metric. It
rejects optimization grids with three or more parameter axes because those
would exceed the three dimensions representable by a 2D heatmap.

### Baseline vectorized strategies

```python
from backtestengine.vectorized import (
    MADiffStrategy,
    MinMaxStrategy,
    PercentileStrategy,
    ROCStrategy,
    RobustStrategy,
    ZScoreStrategy,
    get_baseline_strategy,
)

strategy = RobustStrategy(
    period=20,
    threshold=1.0,
    factor_col="factor",  # defaults to "close"
)

# Registry alternative: returns the strategy class.
strategy_type = get_baseline_strategy("roc")
strategy = strategy_type(period=10, threshold=0.05)
```

Stable registry names are `z_score`, `min_max`, `percentile`, `ma_diff`,
`robust`, and `roc`. All rolling calculations are trailing/causal and all
strategies emit only `-1`, `0`, or `1`.

The same baseline names are available in the event-driven backend:

```python
from backtestengine.event_driven import (
    Backtest,
    RobustStrategy,
)

strategy = RobustStrategy(
    data,
    period=20,
    threshold=1.0,
    factor_col="factor",
)
results = Backtest(data, strategy).run()
```

Both backends share the signal generator. The event-driven backend then applies
its own order, next-open fill, commission, FIFO ledger and OMS accounting.

## Development commands

```bash
make init-dev  # install the project and development tools with uv
make check     # Ruff format check, Ruff lint and Pyright
make fix       # format and apply safe lint fixes
make test      # run the unittest suite
make freeze    # refresh uv.lock, requirements.txt and dev.txt
```

For a fixed, non-editable artifact, build and install the wheel:

```bash
cd /Users/kachunpang/BacktestEngine
uv build

cd /path/to/another-project
uv add /Users/kachunpang/BacktestEngine/dist/backtestengine-0.1.0-py3-none-any.whl
```

The event-driven API uses the same public class name:

```python
from backtestengine.event_driven import (
    Backtest,
    ZScoreStrategy,
    compute_metrics,
)
```

Only the `backtestengine` namespace is public. The former top-level `vecbt`
and `backtest` compatibility imports have been removed.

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
from backtestengine.event_driven import (
    Backtest,
    ZScoreStrategy,
    compute_metrics,
    load_yfinance,
)

data = load_yfinance("NVDA", period="5y")
strategy = ZScoreStrategy(data, window=20, threshold=1.5)
engine = Backtest(data, strategy, initial_capital=1_000_000,
                  allocation=0.30,
                  commission_rate=0.0005, slippage_bps=1.0)
results = engine.run()
metrics = compute_metrics(results, 1_000_000)
trades = engine.trades()
```

Custom strategies: subclass `Strategy`, implement `compute_signals()` filling
`self._target` with per-bar target direction in {-1, 0, 1}.

`signal_position` and the OMS position are different states. A signal of `1`
means “stay long”; it is not a portfolio weight to re-target every bar. On a
new signal the OMS invests 30% of equity by default, converts that notional to
shares using the signal-time close, executes at the next open, and holds those
shares unchanged until the signal changes.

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
