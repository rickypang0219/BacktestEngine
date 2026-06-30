//! Event-loop based backtest engine (port of the Python version).
//!
//! Per bar i the loop, driven by a `VecDeque` event queue:
//!   MarketEvent -> fill order queued on bar i-1 at bar i's OPEN
//!              -> Strategy emits SignalEvent (data up to bar i)
//!   SignalEvent -> Portfolio sizes an OrderEvent in shares
//!   OrderEvent  -> queued for execution at bar i+1's open
//!
//! Decisions made on bar i's close execute at bar i+1's open: no lookahead.

use std::collections::VecDeque;

use serde::Serialize;

use crate::data::Ohlcv;
use crate::strategy::ZScoreStrategy;

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[derive(Debug)]
enum Event {
    Market { bar_index: usize },
    Signal { bar_index: usize, target: f64 },
    Order { quantity: f64 },
}

#[derive(Debug, Clone, Serialize)]
pub struct Fill {
    pub bar_index: usize,
    pub timestamp: String,
    pub side: String,
    pub quantity: f64,
    pub fill_price: f64,
    pub commission: f64,
}

/// An open FIFO lot. `qty` is signed: positive = long, negative = short.
#[derive(Debug, Clone)]
struct Lot {
    qty: f64,
    price: f64,
    bar_index: usize,
    timestamp: String,
    comm_per_share: f64,
    /// worst adverse excursion while open, as a fraction (<= 0)
    mae: f64,
    /// best favorable excursion while open, as a fraction (>= 0)
    mfe: f64,
}

/// A closed round-trip (or partial round-trip) produced by FIFO matching.
#[derive(Debug, Clone, Serialize)]
pub struct TradeRecord {
    pub side: String,
    pub entry_timestamp: String,
    pub exit_timestamp: String,
    pub qty: f64,
    pub entry_price: f64,
    pub exit_price: f64,
    pub pnl_gross: f64,
    pub commission: f64,
    pub pnl_net: f64,
    pub return_pct: f64,
    pub holding_bars: usize,
    pub mae_pct: f64,
    pub mfe_pct: f64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct EngineParams {
    pub initial_capital: f64,
    pub allocation: f64,
    pub commission_rate: f64,
    pub slippage_bps: f64,
    pub min_commission: f64,
}

impl Default for EngineParams {
    fn default() -> Self {
        Self {
            initial_capital: 1_000_000.0,
            allocation: 0.30,
            commission_rate: 0.0005,
            slippage_bps: 1.0,
            min_commission: 0.0,
        }
    }
}

pub struct BacktestEngine {
    pub data: Ohlcv,
    pub strategy: ZScoreStrategy,
    pub params: EngineParams,

    cash: f64,
    shares: f64,
    pending_order: Option<f64>,

    pub equity: Vec<f64>,
    pub position_dir: Vec<f64>,
    pub commissions: Vec<f64>,
    pub traded_value: Vec<f64>,
    pub fills: Vec<Fill>,
    lots: VecDeque<Lot>,
    pub closed_trades: Vec<TradeRecord>,
}

impl BacktestEngine {
    pub fn new(data: Ohlcv, strategy: ZScoreStrategy, params: EngineParams) -> Self {
        let n = data.len();
        Self {
            data,
            strategy,
            cash: params.initial_capital,
            shares: 0.0,
            pending_order: None,
            equity: vec![params.initial_capital; n],
            position_dir: vec![0.0; n],
            commissions: vec![0.0; n],
            traded_value: vec![0.0; n],
            fills: vec![],
            lots: VecDeque::new(),
            closed_trades: vec![],
            params,
        }
    }

    /// FIFO lot matching. A fill first closes opposite-side lots from the
    /// front of the queue (each matched chunk becomes a TradeRecord); any
    /// remainder opens a new lot (this is how a +1 -> -1 flip splits).
    fn match_fill(
        &mut self,
        mut qty: f64,
        price: f64,
        commission: f64,
        i: usize,
    ) -> Vec<TradeRecord> {
        let comm_per_share = commission / qty.abs();
        let mut closed = vec![];

        while qty != 0.0 {
            let Some(lot) = self.lots.front_mut() else { break };
            if lot.qty * qty >= 0.0 {
                break; // same side: nothing to close
            }
            let side = sign(lot.qty);
            let matched = qty.abs().min(lot.qty.abs());
            let pnl_gross = matched * (price - lot.price) * side;
            let comm = matched * (lot.comm_per_share + comm_per_share);
            closed.push(TradeRecord {
                side: if side > 0.0 { "LONG" } else { "SHORT" }.to_string(),
                entry_timestamp: lot.timestamp.clone(),
                exit_timestamp: self.data.timestamp[i].clone(),
                qty: matched,
                entry_price: lot.price,
                exit_price: price,
                pnl_gross,
                commission: comm,
                pnl_net: pnl_gross - comm,
                return_pct: (price / lot.price - 1.0) * side * 100.0,
                holding_bars: i - lot.bar_index,
                mae_pct: lot.mae * 100.0,
                mfe_pct: lot.mfe * 100.0,
            });
            lot.qty -= side * matched;
            qty += side * matched;
            if lot.qty == 0.0 {
                self.lots.pop_front();
            }
        }

        if qty != 0.0 {
            self.lots.push_back(Lot {
                qty,
                price,
                bar_index: i,
                timestamp: self.data.timestamp[i].clone(),
                comm_per_share,
                mae: 0.0,
                mfe: 0.0,
            });
        }
        self.closed_trades.extend(closed.iter().cloned());
        closed
    }

    fn execute_pending(&mut self, i: usize) -> (Option<Fill>, Vec<TradeRecord>) {
        let Some(quantity) = self.pending_order.take() else {
            return (None, vec![]);
        };
        if quantity == 0.0 {
            return (None, vec![]);
        }
        let side = sign(quantity);
        let slip = self.data.open[i] * self.params.slippage_bps / 10_000.0;
        let fill_price = self.data.open[i] + side * slip;
        let notional = quantity.abs() * fill_price;
        let commission = (notional * self.params.commission_rate).max(self.params.min_commission);

        self.cash -= quantity * fill_price + commission;
        self.shares += quantity;
        self.commissions[i] += commission;
        self.traded_value[i] += notional;

        let fill = Fill {
            bar_index: i,
            timestamp: self.data.timestamp[i].clone(),
            side: if quantity > 0.0 { "BUY" } else { "SELL" }.to_string(),
            quantity,
            fill_price,
            commission,
        };
        self.fills.push(fill.clone());
        let closed = self.match_fill(quantity, fill_price, commission, i);
        (Some(fill), closed)
    }

    fn on_signal(&self, i: usize, target: f64) -> Option<f64> {
        let equity = self.cash + self.shares * self.data.close[i];
        let target_shares = target * self.params.allocation * equity / self.data.close[i];
        let delta = target_shares - self.shares;
        let current_dir = sign(self.shares);
        if target == current_dir && current_dir != 0.0 {
            return None;
        }
        if delta == 0.0 {
            return None;
        }
        Some(delta)
    }

    /// Advance the event loop by one bar. Returns the fill executed on this
    /// bar's open (if any) and the trades it closed. Call with i = 0..n.
    pub fn step(&mut self, i: usize) -> (Option<Fill>, Vec<TradeRecord>) {
        let mut events: VecDeque<Event> = VecDeque::new();
        let mut bar_fill = None;
        let mut bar_closed = vec![];

        events.push_back(Event::Market { bar_index: i });
        while let Some(event) = events.pop_front() {
            match event {
                Event::Market { bar_index } => {
                    let (fill, closed) = self.execute_pending(bar_index);
                    bar_fill = fill;
                    bar_closed = closed;
                    let target = self.strategy.on_bar(bar_index);
                    events.push_back(Event::Signal { bar_index, target });
                }
                Event::Signal { bar_index, target } => {
                    if let Some(quantity) = self.on_signal(bar_index, target) {
                        events.push_back(Event::Order { quantity });
                    }
                }
                Event::Order { quantity } => {
                    // queued: fills at the next bar's open
                    self.pending_order = Some(quantity);
                }
            }
        }

        self.equity[i] = self.cash + self.shares * self.data.close[i];
        self.position_dir[i] = sign(self.shares);

        // track MAE/MFE on open lots using this bar's extremes. Closed chunks
        // were removed above, so the exit bar's range doesn't count for them.
        for lot in &mut self.lots {
            let side = sign(lot.qty);
            let up = self.data.high[i] / lot.price - 1.0;
            let dn = self.data.low[i] / lot.price - 1.0;
            let (favorable, adverse) = if side > 0.0 { (up, dn) } else { (-dn, -up) };
            lot.mfe = lot.mfe.max(favorable);
            lot.mae = lot.mae.min(adverse);
        }
        (bar_fill, bar_closed)
    }

    pub fn run(&mut self) {
        for i in 0..self.data.len() {
            self.step(i);
        }
    }

    /// (signed qty, entry price) of lots still open.
    pub fn open_lots(&self) -> Vec<(f64, f64)> {
        self.lots.iter().map(|l| (l.qty, l.price)).collect()
    }
}
