//! Data handler — reads OHLCV bars from an external CSV file.
//! Expected header: timestamp,open,high,low,close,volume

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Ohlcv {
    pub timestamp: Vec<String>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
}

impl Ohlcv {
    pub fn len(&self) -> usize {
        self.timestamp.len()
    }
}

pub fn load_csv(path: &str) -> Result<Ohlcv, String> {
    // relative paths also resolve against the repo root as a fallback,
    // since the app's cwd depends on how it was launched
    let mut resolved = path.to_string();
    if !std::path::Path::new(&resolved).exists() {
        let fallback = format!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../{}"), path);
        if std::path::Path::new(&fallback).exists() {
            resolved = fallback;
        }
    }
    let path = resolved.as_str();
    let mut reader = csv::Reader::from_path(path)
        .map_err(|e| format!("cannot open {path}: {e}"))?;

    let headers = reader
        .headers()
        .map_err(|e| format!("bad header: {e}"))?
        .clone();
    let col = |name: &str| -> Result<usize, String> {
        headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
            .ok_or_else(|| format!("missing column '{name}' in {path}"))
    };
    let (i_ts, i_o, i_h, i_l, i_c, i_v) = (
        col("timestamp")?,
        col("open")?,
        col("high")?,
        col("low")?,
        col("close")?,
        col("volume")?,
    );

    let mut data = Ohlcv {
        timestamp: vec![],
        open: vec![],
        high: vec![],
        low: vec![],
        close: vec![],
        volume: vec![],
    };
    for (row_idx, record) in reader.records().enumerate() {
        let record = record.map_err(|e| format!("row {row_idx}: {e}"))?;
        let f = |i: usize| -> Result<f64, String> {
            record[i]
                .parse::<f64>()
                .map_err(|e| format!("row {row_idx} col {i}: {e}"))
        };
        data.timestamp.push(record[i_ts].to_string());
        data.open.push(f(i_o)?);
        data.high.push(f(i_h)?);
        data.low.push(f(i_l)?);
        data.close.push(f(i_c)?);
        data.volume.push(f(i_v)?);
    }
    if data.len() == 0 {
        return Err(format!("{path} contains no rows"));
    }
    Ok(data)
}
