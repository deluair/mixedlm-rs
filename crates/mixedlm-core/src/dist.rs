//! Statistical distributions, special functions, and Gauss-Hermite / Gauss-Legendre quadrature.

use std::f64::consts::PI;
use std::f64::consts::SQRT_2;

use crate::error::MixedLmError;
use crate::linalg::DenseMatrix;

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Complementary error function `erfc(x)` using rational Chebyshev approximation (Cody 1969).
pub fn erfc_approx(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x.is_sign_positive() {
            0.0
        } else {
            2.0
        };
    }
    let ax = x.abs();
    let res = if ax < 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_5,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
        ];
        let z = ax * ax;
        let num = (((A[4] * z + A[0]) * z + A[1]) * z + A[2]) * z + A[3];
        let den = (((z + B[0]) * z + B[1]) * z + B[2]) * z + B[3];
        1.0 - ax * (num / den)
    } else if ax < 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_375,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let mut num = C[8];
        for &c in &C[..8] {
            num = num * ax + c;
        }
        let mut den = 1.0;
        for &d in &D {
            den = den * ax + d;
        }
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * (num / den)
    } else if ax < 26.6 {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_228e-2,
            6.587_491_615_298_378e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822,
            1.872_952_849_923_460_5,
            5.279_051_029_514_285e-1,
            6.051_834_131_244_132e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let z = 1.0 / (ax * ax);
        let mut num = P[5];
        for &p in &P[..5] {
            num = num * z + p;
        }
        let mut den = 1.0;
        for &q in &Q {
            den = den * z + q;
        }
        let rat = z * num / den;
        let base = (INV_SQRT_2PI * SQRT_2 - rat) / ax;
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * base
    } else {
        0.0
    };
    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Standard normal cumulative distribution function `Phi(x)`.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc_approx(-x / SQRT_2)
}

/// Upper-tail standard normal survival function `1 - Phi(x)`.
#[inline]
pub fn norm_sf(x: f64) -> f64 {
    0.5 * erfc_approx(x / SQRT_2)
}

/// Inverse standard normal CDF (Acklam's approximation + Halley refinement).
pub fn norm_ppf(p: f64) -> Result<f64, MixedLmError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(MixedLmError::InvalidInput(format!(
            "norm_ppf probability must lie strictly in (0, 1), got {p}"
        )));
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    for _ in 0..2 {
        let err = norm_cdf(x) - p;
        let pdf = norm_pdf(x);
        if pdf > 0.0 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    Ok(x)
}

/// Natural log of the gamma function `ln(Gamma(z))` via Lanczos approximation.
pub fn lgamma(z: f64) -> f64 {
    const G: f64 = 7.0;
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        PI.ln() - (PI * z).sin().abs().ln() - lgamma(1.0 - z)
    } else {
        let z1 = z - 1.0;
        let mut x = COEF[0];
        for (i, &c) in COEF.iter().enumerate().skip(1) {
            x += c / (z1 + i as f64);
        }
        let t = z1 + G + 0.5;
        0.5 * (2.0 * PI).ln() + (z1 + 0.5) * t.ln() - t + x.ln()
    }
}

/// Digamma function `psi(x) = d/dx ln(Gamma(x))` for `x > 0`.
pub fn digamma(mut x: f64) -> f64 {
    let mut res = 0.0;
    while x < 8.0 {
        res -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    res += x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0))));
    res
}

/// Trigamma function `psi'(x) = d^2/dx^2 ln(Gamma(x))` for `x > 0`.
pub fn trigamma(mut x: f64) -> f64 {
    let mut res = 0.0;
    while x < 8.0 {
        res += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    res + inv
        + 0.5 * inv2
        + inv2
            * inv
            * (1.0 / 6.0
                - inv2
                    * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 * (1.0 / 30.0 - inv2 * 5.0 / 66.0))))
}

/// Regularized incomplete beta function `I_x(a, b)` via modified Lentz continued fraction.
pub fn betainc(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - betainc(1.0 - x, b, a);
    }
    let ln_front = a * x.ln() + b * (1.0 - x).ln() - (lgamma(a) + lgamma(b) - lgamma(a + b));
    let front = ln_front.exp() / a;

    const TINY: f64 = 1e-30;
    const EPS: f64 = 1e-15;
    let mut f = 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - (a + b) * x / (a + 1.0);
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    f *= d;

    for m in 1..=200 {
        let mf = m as f64;
        let num_even = mf * (b - mf) * x / ((a + 2.0 * mf - 1.0) * (a + 2.0 * mf));
        d = 1.0 + num_even * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + num_even / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        f *= d * c;

        let num_odd = -((a + mf) * (a + b + mf) * x) / ((a + 2.0 * mf) * (a + 2.0 * mf + 1.0));
        d = 1.0 + num_odd * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + num_odd / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        f *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    (front * f).clamp(0.0, 1.0)
}

/// Student's t cumulative distribution function `P(T <= t)` for `df > 0`.
pub fn t_cdf(t: f64, df: f64) -> f64 {
    if !df.is_finite() || df > 1e7 {
        return norm_cdf(t);
    }
    if t == 0.0 {
        return 0.5;
    }
    let x = df / (df + t * t);
    let ib = betainc(x, 0.5 * df, 0.5);
    if t > 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

/// Two-sided p-value `P(|T| >= |t|)` for Student's t distribution.
#[inline]
pub fn t_two_sided_p(t: f64, df: f64) -> f64 {
    if !t.is_finite() {
        return 0.0;
    }
    if !df.is_finite() || df > 1e7 {
        return 2.0 * norm_sf(t.abs());
    }
    let x = df / (df + t * t);
    betainc(x, 0.5 * df, 0.5).clamp(0.0, 1.0)
}

/// Inverse Student's t CDF via bracketed bisection.
pub fn t_ppf(p: f64, df: f64) -> Result<f64, MixedLmError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(MixedLmError::InvalidInput(format!(
            "t_ppf probability must lie in (0, 1), got {p}"
        )));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(MixedLmError::InvalidInput(format!(
            "t_ppf df must be positive, got {df}"
        )));
    }
    if df > 1e7 {
        return norm_ppf(p);
    }
    if (p - 0.5).abs() < 1e-15 {
        return Ok(0.0);
    }
    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let target = if p > 0.5 { p } else { 1.0 - p };
    let mut lo = 0.0;
    let mut hi = norm_ppf(target)?.max(1.0);
    while t_cdf(hi, df) < target {
        hi *= 2.0;
        if hi > 1e12 {
            break;
        }
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if t_cdf(mid, df) < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-12 * (1.0 + mid.abs()) {
            break;
        }
    }
    Ok(sign * 0.5 * (lo + hi))
}

/// Upper-tail F distribution p-value `P(F_{df1, df2} >= f_stat)`.
pub fn f_sf(f_stat: f64, df1: f64, df2: f64) -> f64 {
    if !f_stat.is_finite() {
        return 0.0;
    }
    if f_stat <= 0.0 {
        return 1.0;
    }
    if !df2.is_finite() || df2 > 1e7 {
        return chi2_sf(f_stat * df1, df1);
    }
    let x = df2 / (df2 + df1 * f_stat);
    betainc(x, 0.5 * df2, 0.5 * df1).clamp(0.0, 1.0)
}

/// Upper-tail chi-squared survival function `P(Chi2_df >= x)` via regularized incomplete gamma.
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if df <= 0.0 {
        return if x <= 0.0 { 1.0 } else { 0.0 };
    }
    if x <= 0.0 {
        return 1.0;
    }
    let a = 0.5 * df;
    let z = 0.5 * x;
    if z < a + 1.0 {
        1.0 - gamma_p_series(a, z)
    } else {
        gamma_q_cf(a, z)
    }
}

/// Boundary-aware mixture chi-squared p-value: `sum_k w_k * P(Chi2_{df_k} >= x)`.
///
/// Used for variance-component likelihood ratio tests (Self & Liang 1987, Stram & Lee 1994),
/// such as `0.5 * chi2(q) + 0.5 * chi2(q - 1)` when testing components on the parameter boundary.
pub fn mixture_chi2_sf(x: f64, components: &[(f64, usize)]) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let mut total = 0.0;
    for &(weight, df) in components {
        if weight > 0.0 {
            if df == 0 {
                // Point mass at 0 contributes 0 to P(X >= x) for x > 0
            } else {
                total += weight * chi2_sf(x, df as f64);
            }
        }
    }
    total.clamp(0.0, 1.0)
}

fn gamma_p_series(a: f64, x: f64) -> f64 {
    let mut ap = a;
    let mut sum = 1.0 / a;
    let mut del = sum;
    for _ in 0..400 {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * 1e-15 {
            break;
        }
    }
    (sum * (-x + a * x.ln() - lgamma(a)).exp()).clamp(0.0, 1.0)
}

fn gamma_q_cf(a: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-30;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=400 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    ((-x + a * x.ln() - lgamma(a)).exp() * h).clamp(0.0, 1.0)
}

/// Computes `n`-point physicists' Gauss-Hermite nodes and weights (`integral e^{-x^2} f(x) dx`).
pub fn gauss_hermite(n: usize) -> Result<(Vec<f64>, Vec<f64>), MixedLmError> {
    if n == 0 {
        return Err(MixedLmError::InvalidInput(
            "Gauss-Hermite quadrature requires n >= 1".to_string(),
        ));
    }
    if n == 1 {
        return Ok((vec![0.0], vec![PI.sqrt()]));
    }
    let mut jac = DenseMatrix::zeros(n, n);
    for i in 0..(n - 1) {
        let off = (0.5 * ((i + 1) as f64)).sqrt();
        jac.set(i, i + 1, off);
        jac.set(i + 1, i, off);
    }
    let (evals, evecs) = jac.sym_eigen()?;
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(n);
    let sqrt_pi = PI.sqrt();
    for (k, &eval) in evals.iter().enumerate() {
        let v0 = evecs.get(0, k);
        pairs.push((eval, sqrt_pi * v0 * v0));
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1).collect();
    Ok((nodes, weights))
}
