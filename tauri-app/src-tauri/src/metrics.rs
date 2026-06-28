//! Performance metrics — formulas match the Python implementation
//! (sample std with ddof=1, 252 periods per year).

use serde::Serialize;

const PERIODS_PER_YEAR: f64 = 252.0;

fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        0.0
    } else {
        x.iter().sum::<f64>() / x.len() as f64
    }
}

fn std_ddof1(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let m = mean(x);
    let var = x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() - 1) as f64;
    var.sqrt()
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Metrics {
    pub total_return: f64,
    pub cagr: f64,
    pub annual_volatility: f64,
    pub sharpe: f64,
    pub sortino: f64,
    pub calmar: f64,
    pub max_drawdown: f64,
    pub annual_turnover: f64,
    pub total_commission: f64,
    pub win_rate_daily: f64,
    pub profit_factor: f64,
    pub n_trades: usize,
}

pub fn compute_metrics(
    equity: &[f64],
    commissions: &[f64],
    traded_value: &[f64],
    initial_capital: f64,
    n_trades: usize,
) -> Metrics {
    let n = equity.len();
    if n < 2 {
        return Metrics {
            n_trades,
            ..Default::default()
        };
    }

    let returns: Vec<f64> = (1..n).map(|i| equity[i] / equity[i - 1] - 1.0).collect();
    let total_return = equity[n - 1] / initial_capital - 1.0;
    let years = n as f64 / PERIODS_PER_YEAR;
    let cagr = (equity[n - 1] / initial_capital).powf(1.0 / years) - 1.0;

    let ret_std = std_ddof1(&returns);
    let annual_volatility = ret_std * PERIODS_PER_YEAR.sqrt();
    let sharpe = if ret_std > 0.0 {
        mean(&returns) / ret_std * PERIODS_PER_YEAR.sqrt()
    } else {
        0.0
    };
    let downside: Vec<f64> = returns.iter().copied().filter(|r| *r < 0.0).collect();
    let down_std = std_ddof1(&downside);
    let sortino = if downside.len() > 1 && down_std > 0.0 {
        mean(&returns) / down_std * PERIODS_PER_YEAR.sqrt()
    } else {
        0.0
    };

    let mut running_max = f64::MIN;
    let mut max_drawdown = 0.0_f64;
    for &e in equity {
        running_max = running_max.max(e);
        max_drawdown = max_drawdown.max(1.0 - e / running_max);
    }
    let calmar = if max_drawdown > 0.0 {
        cagr / max_drawdown
    } else {
        0.0
    };

    let avg_equity = mean(equity);
    let annual_turnover = traded_value.iter().sum::<f64>() / avg_equity / years;

    let wins = returns.iter().filter(|r| **r > 0.0).count();
    let win_rate_daily = wins as f64 / returns.len() as f64;
    let gross_profit: f64 = returns.iter().filter(|r| **r > 0.0).sum();
    let gross_loss: f64 = -returns.iter().filter(|r| **r < 0.0).sum::<f64>();
    let profit_factor = if gross_loss > 0.0 {
        gross_profit / gross_loss
    } else {
        f64::INFINITY
    };

    Metrics {
        total_return,
        cagr,
        annual_volatility,
        sharpe,
        sortino,
        calmar,
        max_drawdown,
        annual_turnover,
        total_commission: commissions.iter().sum(),
        win_rate_daily,
        profit_factor,
        n_trades,
    }
}
