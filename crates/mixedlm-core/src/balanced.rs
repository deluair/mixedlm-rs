//! Closed-form Gaussian one-way random intercept fit for balanced panels.
use crate::{EstimationMethod, MixedLmError};

/// Summary for the intercept-only model with IID residuals.
#[derive(Debug, Clone, Copy)]
pub struct BalancedFit {
    /// Grand mean.
    pub intercept: f64,
    /// Between-group variance, constrained nonnegative.
    pub group_variance: f64,
    /// Within-group variance.
    pub residual_variance: f64,
    /// Log likelihood including the REML fixed-effect determinant when applicable.
    pub log_lik: f64,
}

/// Fit contiguous equal-sized groups, each containing `width` observations.
/// Each row of the conceptual groups-by-width matrix must be one whole group.
/// Uses guarded within-group moments and an online between-group sum.
pub fn fit_balanced(
    y: &[f64],
    width: usize,
    method: EstimationMethod,
) -> Result<BalancedFit, MixedLmError> {
    if width < 2 || y.len() / width < 2 || !y.len().is_multiple_of(width) {
        return Err(MixedLmError::InvalidInput(
            "need at least two complete groups of size >= 2".into(),
        ));
    }
    let m = width as f64;
    // Unroll short panels with full SIMD blocks and at most one tail value.
    let (mean, between, within) = match width {
        8 => moments(y, 8),
        9 => moments(y, 9),
        16 => moments(y, 16),
        17 => moments(y, 17),
        24 => moments(y, 24),
        25 => moments(y, 25),
        32 => moments(y, 32),
        33 => moments(y, 33),
        40 => moments(y, 40),
        41 => moments(y, 41),
        48 => moments(y, 48),
        49 => moments(y, 49),
        56 => moments(y, 56),
        57 => moments(y, 57),
        64 => moments(y, 64),
        65 => moments(y, 65),
        _ => moments(y, width),
    };
    let n = y.len() as f64;
    let groups = (y.len() / width) as f64;
    let reml = f64::from(method == EstimationMethod::Reml);
    let dw = n - groups;
    let db = groups - reml;
    let mut residual = within / dw;
    let mut total = m * between / db;
    if total <= residual {
        residual = (within + m * between) / (dw + db);
        total = residual;
    }
    let ll = -0.5
        * ((dw + db) * (1.0 + std::f64::consts::TAU.ln())
            + dw * residual.ln()
            + db * total.ln()
            + reml * n.ln());
    if !ll.is_finite() {
        return Err(MixedLmError::InvalidInput(
            "non-finite data or degenerate within-group variance".into(),
        ));
    }
    Ok(BalancedFit {
        intercept: mean,
        group_variance: (total - residual) / m,
        residual_variance: residual,
        log_lik: ll,
    })
}

fn reduce(v: [f64; 8]) -> f64 {
    let a = (v[0] + v[2]) + (v[4] + v[6]);
    let b = (v[1] + v[3]) + (v[5] + v[7]);
    a + b
}

#[inline(always)]
fn moments(y: &[f64], width: usize) -> (f64, f64, f64) {
    let inv_m = (width as f64).recip();
    let mut mean = 0.;
    let mut between = 0.;
    let mut within = 0.;
    for (i, row) in y.chunks_exact(width).enumerate() {
        // Accumulate both moments in parallel. If the subtraction below
        // would lose more than eight bits, recompute around a local origin.
        let (blocks, tail) = row.as_chunks::<8>();
        let mut sums = [0.; 8];
        let mut squares = [0.; 8];
        let mut iter = blocks.iter();
        if let Some(first) = iter.next() {
            for j in 0..8 {
                let d = first[j];
                sums[j] = d;
                squares[j] = d * d;
            }
        }
        for block in iter {
            for j in 0..8 {
                let d = block[j];
                sums[j] += d;
                squares[j] = d.mul_add(d, squares[j]);
            }
        }
        let mut sum = reduce(sums);
        let mut ss = ((squares[0] + squares[1]) + (squares[2] + squares[3]))
            + ((squares[4] + squares[5]) + (squares[6] + squares[7]));
        for &d in tail {
            sum += d;
            ss = d.mul_add(d, ss);
        }
        let mut avg = sum * inv_m;
        let scatter = (-avg).mul_add(sum, ss);
        if width > 256 || !(scatter > ss / 256. && scatter.is_finite()) {
            let origin = row[0];
            let offset = row.iter().map(|x| x - origin).sum::<f64>() * inv_m;
            avg = origin + offset;
            within += row
                .iter()
                .map(|&x| ((x - origin) - offset).powi(2))
                .sum::<f64>();
        } else {
            within += scatter;
        }
        let delta = avg - mean;
        mean += delta / (i + 1) as f64;
        between = delta.mul_add(avg - mean, between);
    }
    (mean, between, within)
}
