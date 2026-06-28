//! Z-score strategy — port of the Python/numba implementation.
//! Long when z > threshold, exit long when z <= 0;
//! short when z < -threshold, exit short when z >= 0.

/// Rolling mean/std (sample std, ddof=1, matching polars defaults).
/// Entries before the window is full are NaN.
fn rolling_mean_std(x: &[f64], window: usize) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut mean = vec![f64::NAN; n];
    let mut std = vec![f64::NAN; n];
    if window == 0 || window > n {
        return (mean, std);
    }
    let w = window as f64;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for i in 0..n {
        sum += x[i];
        sum_sq += x[i] * x[i];
        if i >= window {
            sum -= x[i - window];
            sum_sq -= x[i - window] * x[i - window];
        }
        if i >= window - 1 {
            let m = sum / w;
            // sample variance, guard tiny negatives from float error
            let var = ((sum_sq - sum * sum / w) / (w - 1.0)).max(0.0);
            mean[i] = m;
            std[i] = var.sqrt();
        }
    }
    (mean, std)
}

pub struct ZScoreStrategy {
    pub window: usize,
    pub threshold: f64,
    pub zscore: Vec<f64>,
    target: Vec<f64>,
}

impl ZScoreStrategy {
    pub fn new(factor: &[f64], window: usize, threshold: f64) -> Self {
        let n = factor.len();
        let (mean, std) = rolling_mean_std(factor, window);

        let mut z = vec![0.0; n];
        for i in 0..n {
            let v = (factor[i] - mean[i]) / std[i];
            z[i] = if std[i] == 0.0 || v.is_nan() { 0.0 } else { v };
        }

        let mut target = vec![0.0; n];
        for i in 1..n {
            let prev = target[i - 1];
            target[i] = if prev == 0.0 {
                if z[i] > threshold {
                    1.0
                } else if z[i] < -threshold {
                    -1.0
                } else {
                    0.0
                }
            } else if prev == 1.0 {
                if z[i] <= 0.0 {
                    0.0
                } else {
                    1.0
                }
            } else {
                if z[i] >= 0.0 {
                    0.0
                } else {
                    -1.0
                }
            };
        }

        Self {
            window,
            threshold,
            zscore: z,
            target,
        }
    }

    /// Target direction for this bar, using data up to and including bar i.
    pub fn on_bar(&self, i: usize) -> f64 {
        self.target[i]
    }
}
