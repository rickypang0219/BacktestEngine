#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

mod data;
mod engine;
mod metrics;
mod strategy;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};

use crate::engine::{BacktestEngine, EngineParams, Fill, TradeRecord};
use crate::metrics::{compute_metrics, Metrics};
use crate::strategy::ZScoreStrategy;

#[derive(Default)]
struct ReplayControl {
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    speed_ms: Arc<AtomicU64>,
}

#[derive(Debug, Serialize)]
struct DataInfo {
    n_bars: usize,
    start: String,
    end: String,
}

#[derive(Debug, Deserialize)]
struct ReplayParams {
    path: String,
    window: usize,
    threshold: f64,
    initial_capital: f64,
    commission_rate: f64,
    slippage_bps: f64,
    speed_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
struct BarUpdate {
    i: usize,
    n: usize,
    timestamp: String,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
    zscore: f64,
    position: f64,
    equity: f64,
    pnl: f64,
    return_pct: f64,
    drawdown_pct: f64,
    buy_hold_pct: f64,
    fill: Option<Fill>,
    closed_trades: Vec<TradeRecord>,
    metrics: Metrics,
}

#[tauri::command]
fn load_data(path: String) -> Result<DataInfo, String> {
    let d = data::load_csv(&path)?;
    Ok(DataInfo {
        n_bars: d.len(),
        start: d.timestamp[0].clone(),
        end: d.timestamp[d.len() - 1].clone(),
    })
}

#[tauri::command]
fn pause_replay(state: State<ReplayControl>) {
    state.paused.store(true, Ordering::Relaxed);
}

#[tauri::command]
fn resume_replay(state: State<ReplayControl>) {
    state.paused.store(false, Ordering::Relaxed);
}

#[tauri::command]
fn stop_replay(state: State<ReplayControl>) {
    state.cancel.store(true, Ordering::Relaxed);
    state.paused.store(false, Ordering::Relaxed);
}

#[tauri::command]
fn set_speed(state: State<ReplayControl>, speed_ms: u64) {
    state.speed_ms.store(speed_ms, Ordering::Relaxed);
}

#[tauri::command]
async fn start_replay(
    app: AppHandle,
    state: State<'_, ReplayControl>,
    params: ReplayParams,
) -> Result<DataInfo, String> {
    if state.running.swap(true, Ordering::SeqCst) {
        return Err("replay already running".into());
    }
    state.cancel.store(false, Ordering::Relaxed);
    state.paused.store(false, Ordering::Relaxed);
    state.speed_ms.store(params.speed_ms, Ordering::Relaxed);

    let ohlcv = match data::load_csv(&params.path) {
        Ok(d) => d,
        Err(e) => {
            state.running.store(false, Ordering::SeqCst);
            return Err(e);
        }
    };
    let info = DataInfo {
        n_bars: ohlcv.len(),
        start: ohlcv.timestamp[0].clone(),
        end: ohlcv.timestamp[ohlcv.len() - 1].clone(),
    };

    let running = state.running.clone();
    let paused = state.paused.clone();
    let cancel = state.cancel.clone();
    let speed_ms = state.speed_ms.clone();

    tauri::async_runtime::spawn(async move {
        let strategy = ZScoreStrategy::new(&ohlcv.close, params.window, params.threshold);
        let engine_params = EngineParams {
            initial_capital: params.initial_capital,
            allocation: 0.30,
            commission_rate: params.commission_rate,
            slippage_bps: params.slippage_bps,
            min_commission: 0.0,
        };
        let mut engine = BacktestEngine::new(ohlcv, strategy, engine_params);
        let n = engine.data.len();
        let first_close = engine.data.close[0];
        let mut running_max = f64::MIN;

        for i in 0..n {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            while paused.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(40)).await;
            }

            let (fill, closed_trades) = engine.step(i);
            running_max = running_max.max(engine.equity[i]);

            let m = compute_metrics(
                &engine.equity[..=i],
                &engine.commissions[..=i],
                &engine.traded_value[..=i],
                params.initial_capital,
                engine.fills.len(),
            );

            let update = BarUpdate {
                i,
                n,
                timestamp: engine.data.timestamp[i].clone(),
                open: engine.data.open[i],
                high: engine.data.high[i],
                low: engine.data.low[i],
                close: engine.data.close[i],
                volume: engine.data.volume[i],
                zscore: engine.strategy.zscore[i],
                position: engine.position_dir[i],
                equity: engine.equity[i],
                pnl: engine.equity[i] - params.initial_capital,
                return_pct: (engine.equity[i] / params.initial_capital - 1.0) * 100.0,
                drawdown_pct: (engine.equity[i] / running_max - 1.0) * 100.0,
                buy_hold_pct: (engine.data.close[i] / first_close - 1.0) * 100.0,
                fill,
                closed_trades,
                metrics: m,
            };
            let _ = app.emit("bar", &update);

            let delay = speed_ms.load(Ordering::Relaxed);
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            } else if i % 64 == 0 {
                tokio::task::yield_now().await;
            }
        }

        let final_metrics = compute_metrics(
            &engine.equity,
            &engine.commissions,
            &engine.traded_value,
            params.initial_capital,
            engine.fills.len(),
        );
        let _ = app.emit("replay_done", &final_metrics);
        running.store(false, Ordering::SeqCst);
    });

    Ok(info)
}

fn main() {
    tauri::Builder::default()
        .manage(ReplayControl::default())
        .invoke_handler(tauri::generate_handler![
            load_data,
            start_replay,
            pause_replay,
            resume_replay,
            stop_replay,
            set_speed
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Validate the Rust engine against the Python reference run
    /// (data/reference_metrics.json, produced by scripts/export_data.py).
    #[test]
    fn matches_python_reference() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
        let csv_path = format!("{root}/data/NVDA.csv");
        let ref_path = format!("{root}/data/reference_metrics.json");

        let ohlcv = data::load_csv(&csv_path).expect("load csv");
        let strategy = ZScoreStrategy::new(&ohlcv.close, 20, 1.5);
        let mut engine = BacktestEngine::new(ohlcv, strategy, EngineParams::default());
        engine.run();

        let m = compute_metrics(
            &engine.equity,
            &engine.commissions,
            &engine.traded_value,
            1_000_000.0,
            engine.fills.len(),
        );

        let reference: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&ref_path).expect("read ref"))
                .expect("parse ref");
        let r = |k: &str| reference[k].as_f64().unwrap();

        let close = |a: f64, b: f64, tol: f64, name: &str| {
            assert!(
                (a - b).abs() <= tol * (1.0 + b.abs()),
                "{name}: rust={a} python={b}"
            );
        };
        close(
            engine.equity[engine.equity.len() - 1],
            r("final_equity"),
            1e-6,
            "final_equity",
        );
        close(m.total_return, r("total_return"), 1e-9, "total_return");
        close(m.sharpe, r("sharpe"), 1e-9, "sharpe");
        close(m.sortino, r("sortino"), 1e-9, "sortino");
        close(m.calmar, r("calmar"), 1e-9, "calmar");
        close(m.max_drawdown, r("max_drawdown"), 1e-9, "max_drawdown");
        close(m.annual_turnover, r("annual_turnover"), 1e-9, "annual_turnover");
        close(m.total_commission, r("total_commission"), 1e-6, "total_commission");
        assert_eq!(m.n_trades as f64, r("n_trades"), "n_trades");
    }

    /// FIFO trade ledger must reconcile with portfolio accounting:
    /// realized gross PnL + open unrealized PnL - all commissions
    /// == final equity - initial capital.
    #[test]
    fn trade_ledger_reconciles() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
        let ohlcv = data::load_csv(&format!("{root}/data/NVDA.csv")).expect("load csv");
        let n = ohlcv.len();
        let last_close = ohlcv.close[n - 1];

        let strategy = ZScoreStrategy::new(&ohlcv.close, 20, 1.5);
        let mut engine = BacktestEngine::new(ohlcv, strategy, EngineParams::default());
        engine.run();

        assert!(!engine.closed_trades.is_empty());
        for t in &engine.closed_trades {
            assert!(t.qty > 0.0);
            assert!(t.mae_pct <= 1e-12 && t.mfe_pct >= -1e-12, "excursion signs");
        }

        let realized_gross: f64 = engine.closed_trades.iter().map(|t| t.pnl_gross).sum();
        let unrealized: f64 = engine
            .open_lots()
            .iter()
            .map(|(qty, price)| qty * (last_close - price))
            .sum();
        let total_commission: f64 = engine.commissions.iter().sum();
        let pnl_from_ledger = realized_gross + unrealized - total_commission;
        let pnl_from_equity = engine.equity[n - 1] - engine.params.initial_capital;
        assert!(
            (pnl_from_ledger - pnl_from_equity).abs() < 1e-6,
            "ledger {pnl_from_ledger} != equity {pnl_from_equity}"
        );
    }
}
