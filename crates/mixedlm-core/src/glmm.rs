//! Penalized IRLS (PIRLS) + Sparse Cholesky Laplace approximation and parallel
//! Adaptive Gauss-Hermite Quadrature (`AGQ`) GLMM engine for Binomial, Poisson, and Negative Binomial outcomes.

use std::collections::HashMap;
use std::f64::consts::PI;

use crate::cov::CovType;
use crate::dist::{gauss_hermite, lgamma, norm_cdf, norm_pdf};
use crate::error::MixedLmError;
use crate::linalg::{dot, DenseMatrix};
use crate::lmm::RandomTermSpec;
use crate::sparse::{OrderingStrategy, SparseCholPattern, SparseCsc};

/// Supported GLMM conditional response distributions.
#[derive(Debug, Clone)]
pub enum GlmmFamily {
    /// Binomial distribution (`trials = None` denotes Bernoulli `0/1` trials).
    Binomial {
        /// Optional denominator trial counts `n_i >= y_i` (length `N`).
        trials: Option<Vec<f64>>,
    },
    /// Poisson count distribution.
    Poisson,
    /// Negative Binomial count distribution (`NB2`: `Var(Y) = mu + alpha * mu^2`).
    NegativeBinomial,
}

/// Supported GLMM link functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmmLink {
    /// Canonical logit link for Binomial.
    Logit,
    /// Probit link `Phi^{-1}(mu)` for Binomial.
    Probit,
    /// Complementary log-log link `ln(-ln(1 - mu))` for Binomial.
    CLogLog,
    /// Log link for Poisson and Negative Binomial.
    Log,
}

/// GLMM marginal likelihood approximation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmmMethod {
    /// Sparse Cholesky Laplace approximation (supports arbitrary nested & crossed random effects).
    Laplace,
    /// Adaptive Gauss-Hermite Quadrature with `q` points per dimension (clustered single-term models).
    Agq(usize),
}

/// Specification of a Generalized Linear Mixed Model.
#[derive(Debug, Clone)]
pub struct GlmmSpec {
    /// Response vector `y` of length `N`.
    pub y: Vec<f64>,
    /// Fixed-effects design matrix `X` (`N x p`).
    pub x: DenseMatrix,
    /// Names of fixed-effect columns (length `p`).
    pub x_names: Vec<String>,
    /// Optional linear-predictor offset vector of length `N`.
    pub offset: Option<Vec<f64>>,
    /// G-side random-effect terms.
    pub g_terms: Vec<RandomTermSpec>,
    /// Outcome family.
    pub family: GlmmFamily,
    /// Link function.
    pub link: GlmmLink,
    /// Marginal approximation method (`Laplace` or `Agq(q)`).
    pub method: GlmmMethod,
    /// Sparse fill-reducing ordering for Laplace (`Amd`, `Rcm`, `Natural`).
    pub ordering: OrderingStrategy,
    /// Maximum outer iterations.
    pub max_iter: usize,
    /// Outer convergence tolerance.
    pub tol: f64,
    /// Number of worker threads (`0` = auto, `1` = single-threaded).
    pub num_threads: usize,
}

impl GlmmSpec {
    /// Validates GLMM specification consistency.
    pub fn validate(&self) -> Result<(), MixedLmError> {
        let n = self.y.len();
        if n == 0 {
            return Err(MixedLmError::InvalidInput(
                "response y must not be empty".to_string(),
            ));
        }
        if self.x.rows != n || self.x.cols == 0 {
            return Err(MixedLmError::InvalidInput(format!(
                "X matrix must be {n}xP with P >= 1, got {}x{}",
                self.x.rows, self.x.cols
            )));
        }
        if self.x_names.len() != self.x.cols {
            return Err(MixedLmError::InvalidInput(
                "x_names length does not match X columns".to_string(),
            ));
        }
        if let Some(off) = &self.offset {
            if off.len() != n || off.iter().any(|v| !v.is_finite()) {
                return Err(MixedLmError::InvalidInput(
                    "offset must have length N and finite values".to_string(),
                ));
            }
        }
        match (&self.family, self.link) {
            (
                GlmmFamily::Binomial { trials },
                GlmmLink::Logit | GlmmLink::Probit | GlmmLink::CLogLog,
            ) => {
                if let Some(tr) = trials {
                    if tr.len() != n {
                        return Err(MixedLmError::InvalidInput(
                            "trials length must equal N".to_string(),
                        ));
                    }
                    for (&yi, &ni) in self.y.iter().zip(tr.iter()) {
                        if !yi.is_finite()
                            || !ni.is_finite()
                            || ni.fract() != 0.
                            || yi.fract() != 0.
                            || ni <= 0.0
                            || yi < 0.0
                            || yi > ni
                        {
                            return Err(MixedLmError::InvalidInput(
                                "Binomial response must satisfy 0 <= y_i <= trials_i".to_string(),
                            ));
                        }
                    }
                } else {
                    for &yi in &self.y {
                        if !yi.is_finite() || yi.fract() != 0. || !(0.0..=1.0).contains(&yi) {
                            return Err(MixedLmError::InvalidInput(
                                "Bernoulli response must equal 0 or 1".to_string(),
                            ));
                        }
                    }
                }
            }
            (GlmmFamily::Poisson | GlmmFamily::NegativeBinomial, GlmmLink::Log) => {
                for &yi in &self.y {
                    if !yi.is_finite() || yi.fract() != 0. || yi < 0.0 {
                        return Err(MixedLmError::InvalidInput(
                            "count response must be a nonnegative integer".to_string(),
                        ));
                    }
                }
            }
            _ => {
                return Err(MixedLmError::InvalidInput(
                    "incompatible family and link combination".to_string(),
                ));
            }
        }
        self.x
            .check_design(&self.x_names, self.max_iter, self.tol)?;
        for term in &self.g_terms {
            if term.levels.len() != n
                || term.z.rows != n
                || term.z.cols == 0
                || n.checked_mul(term.z.cols) != Some(term.z.data.len())
            {
                return Err(MixedLmError::InvalidInput(format!(
                    "random term '{}' has mismatched dimensions",
                    term.name
                )));
            }
            if term.z.data.iter().any(|x| !x.is_finite()) {
                return Err(MixedLmError::InvalidInput(
                    "non-finite random design".into(),
                ));
            }
            match term.cov_type {
                CovType::Id | CovType::Diag | CovType::Un => {}
                _ => {
                    return Err(MixedLmError::InvalidInput(format!(
                        "GLMM term '{}' supports ID/VC, DIAG, or UN covariance",
                        term.name
                    )));
                }
            }
        }
        match self.method {
            GlmmMethod::Laplace => {}
            GlmmMethod::Agq(q) => {
                if q == 0 || q > 31 {
                    return Err(MixedLmError::InvalidInput(format!(
                        "AGQ quadrature points must be in 1..=31, got {q}"
                    )));
                }
                if self.g_terms.len() != 1 {
                    return Err(MixedLmError::InvalidInput(
                        "AGQ requires exactly 1 clustered random-effect term (use Laplace for crossed/multi-term GLMMs)".to_string(),
                    ));
                }
                if self.g_terms[0].z.cols > 3 {
                    return Err(MixedLmError::InvalidInput(
                        "AGQ supports random-effect dimension <= 3 (use Laplace for higher dimensions)".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Fitted GLMM random-effect term summary.
#[derive(Debug, Clone)]
pub struct GlmmRandomTermFit {
    /// Term name.
    pub name: String,
    /// Number of unique levels.
    pub num_levels: usize,
    /// Columns per level (`d_g`).
    pub dim: usize,
    /// Estimated covariance matrix `G_g`.
    pub g_matrix: DenseMatrix,
    /// Posterior mode random effects `u_hat` (`num_levels * d_g`).
    pub blups: Vec<f64>,
    /// Posterior variance `Var(u_i | y)` approximations (`num_levels * d_g`).
    pub post_var: Vec<f64>,
}

/// GLMM ICC and Nakagawa-Schielzeth (2017) marginal/conditional R2.
#[derive(Debug, Clone)]
pub struct GlmmR2 {
    /// Variance of fixed-effect linear predictor `Var(X beta_hat)`.
    pub var_fixed: f64,
    /// Total random-effect variance `sum_g tr(Z_g G_g Z_g^T) / N`.
    pub var_random: f64,
    /// Distribution-specific observation-level variance `sigma_d^2`.
    pub var_dist: f64,
    /// Adjusted ICC (`var_random / (var_random + var_dist)`).
    pub icc_adjusted: f64,
    /// Unadjusted ICC (`var_random / (var_fixed + var_random + var_dist)`).
    pub icc_unadjusted: f64,
    /// Marginal R2 (`var_fixed / (var_fixed + var_random + var_dist)`).
    pub r2_marginal: f64,
    /// Conditional R2 (`(var_fixed + var_random) / (var_fixed + var_random + var_dist)`).
    pub r2_conditional: f64,
}

/// Fitted Generalized Linear Mixed Model result.
#[derive(Debug, Clone)]
pub struct GlmmFit {
    /// Original specification.
    pub spec: GlmmSpec,
    /// Fixed-effect estimates `beta_hat` (`p`).
    pub beta: Vec<f64>,
    /// Standard errors for `beta_hat` from inverse Hessian of marginal log-likelihood.
    pub beta_se: Vec<f64>,
    /// Estimated fixed-effect covariance matrix `Cov(beta_hat)` (`p x p`).
    pub cov_beta: DenseMatrix,
    /// Interpreted covariance / dispersion parameters `(name, value)`.
    pub cov_params: Vec<(String, f64)>,
    /// Estimated Negative Binomial overdispersion `alpha` (`0.0` for Binomial/Poisson).
    pub overdispersion: f64,
    /// Fitted random-effect terms (posterior modes + posterior variances).
    pub random_terms: Vec<GlmmRandomTermFit>,
    /// Marginal log-likelihood.
    pub log_lik: f64,
    /// `-2 * log_lik`.
    pub neg2_log_lik: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// GLMM ICC and Nakagawa-Schielzeth (2017) marginal/conditional R2.
    pub icc_r2: GlmmR2,
    /// Outer optimization iterations.
    pub iterations: usize,
    /// Whether convergence was achieved.
    pub converged: bool,
}

/// Evaluates conditional log-density `log p(y_i | eta_i)`, first derivative `d/d_eta`,
/// and negative second derivative `-d^2/d_eta^2` (exact Hessian weight >= 0).
fn obs_logp_d1_negd2(spec: &GlmmSpec, i: usize, eta_raw: f64, alpha_nb: f64) -> (f64, f64, f64) {
    let yi = spec.y[i];
    match (&spec.family, spec.link) {
        (GlmmFamily::Binomial { trials }, GlmmLink::Logit) => {
            let ni = trials.as_ref().map_or(1.0, |t| t[i]);
            let eta = eta_raw.clamp(-30.0, 30.0);
            let log_p = if eta >= 0.0 {
                -(1.0 + (-eta).exp()).ln()
            } else {
                eta - (1.0 + eta.exp()).ln()
            };
            let log_1mp = if eta >= 0.0 {
                -eta - (1.0 + (-eta).exp()).ln()
            } else {
                -(1.0 + eta.exp()).ln()
            };
            let bin_const = if trials.is_some() {
                lgamma(ni + 1.0) - lgamma(yi + 1.0) - lgamma(ni - yi + 1.0)
            } else {
                0.0
            };
            let p = if eta >= 0.0 {
                1.0 / (1.0 + (-eta).exp())
            } else {
                let e = eta.exp();
                e / (1.0 + e)
            };
            let logp = bin_const + yi * log_p + (ni - yi) * log_1mp;
            let d1 = yi - ni * p;
            let neg_d2 = (ni * p * (1.0 - p)).max(1e-12);
            (logp, d1, neg_d2)
        }
        (GlmmFamily::Binomial { trials }, GlmmLink::Probit) => {
            let ni = trials.as_ref().map_or(1.0, |t| t[i]);
            let eta = eta_raw.clamp(-8.0, 8.0);
            let p = norm_cdf(eta).clamp(1e-15, 1.0 - 1e-15);
            let q = (1.0 - p).clamp(1e-15, 1.0 - 1e-15);
            let phi = norm_pdf(eta).max(1e-30);
            let bin_const = if trials.is_some() {
                lgamma(ni + 1.0) - lgamma(yi + 1.0) - lgamma(ni - yi + 1.0)
            } else {
                0.0
            };
            let logp = bin_const + yi * p.ln() + (ni - yi) * q.ln();
            let d1 = yi * (phi / p) - (ni - yi) * (phi / q);
            // Exact negative second derivative for probit:
            // d/deta (phi/p) = -(eta*phi*p + phi^2)/p^2, d/deta (-phi/q) = (eta*phi*q - phi^2)/q^2
            let neg_d2_raw = yi * (phi * (eta * p + phi) / (p * p))
                + (ni - yi) * (phi * (phi - eta * q) / (q * q));
            let fisher = ni * phi * phi / (p * q);
            let neg_d2 = if neg_d2_raw.is_finite() && neg_d2_raw > 1e-12 {
                neg_d2_raw
            } else {
                fisher.max(1e-12)
            };
            (logp, d1, neg_d2)
        }
        (GlmmFamily::Binomial { trials }, GlmmLink::CLogLog) => {
            let ni = trials.as_ref().map_or(1.0, |t| t[i]);
            let eta = eta_raw.clamp(-20.0, 3.5);
            let exp_eta = eta.exp();
            let q = (-exp_eta).exp().clamp(1e-15, 1.0 - 1e-15);
            let p = (1.0 - q).clamp(1e-15, 1.0 - 1e-15);
            let bin_const = if trials.is_some() {
                lgamma(ni + 1.0) - lgamma(yi + 1.0) - lgamma(ni - yi + 1.0)
            } else {
                0.0
            };
            let logp = bin_const + yi * p.ln() + (ni - yi) * (-exp_eta);
            // dp/deta = exp_eta * q
            // d1 = yi * (exp_eta * q / p) - (ni - yi) * exp_eta
            let r = exp_eta * q / p;
            let d1 = yi * r - (ni - yi) * exp_eta;
            let dr_deta = r * (1.0 - exp_eta - r);
            let neg_d2_raw = -yi * dr_deta + (ni - yi) * exp_eta;
            let fisher = ni * exp_eta * exp_eta * q / p;
            let neg_d2 = if neg_d2_raw.is_finite() && neg_d2_raw > 1e-12 {
                neg_d2_raw
            } else {
                fisher.max(1e-12)
            };
            (logp, d1, neg_d2)
        }
        (GlmmFamily::Poisson, GlmmLink::Log) => {
            let eta = eta_raw.clamp(-25.0, 20.0);
            let mu = eta.exp();
            let logp = yi * eta - mu - lgamma(yi + 1.0);
            let d1 = yi - mu;
            let neg_d2 = mu.max(1e-12);
            (logp, d1, neg_d2)
        }
        (GlmmFamily::NegativeBinomial, GlmmLink::Log) => {
            let eta = eta_raw.clamp(-25.0, 20.0);
            let mu = eta.exp();
            let r = (1.0 / alpha_nb.max(1e-8)).min(1e8);
            let logp = lgamma(yi + r) - lgamma(r) - lgamma(yi + 1.0) + r * r.ln() + yi * eta
                - (yi + r) * (r + mu).ln();
            let d1 = yi - (yi + r) * mu / (r + mu);
            let neg_d2 = ((yi + r) * r * mu / ((r + mu) * (r + mu))).max(1e-12);
            (logp, d1, neg_d2)
        }
        _ => (0.0, 0.0, 1.0),
    }
}

struct CompactGlmmTerm {
    name: String,
    levels: Vec<usize>,
    num_levels: usize,
    dim: usize,
    offset: usize,
    cov_type: CovType,
    z_raw: DenseMatrix,
    param_count: usize,
}

fn compact_glmm_terms(
    spec: &GlmmSpec,
) -> Result<(Vec<CompactGlmmTerm>, usize, SparseCsc), MixedLmError> {
    let n = spec.y.len();
    let mut terms = Vec::with_capacity(spec.g_terms.len());
    let mut offset = 0usize;
    let mut triplets = Vec::new();
    for term in &spec.g_terms {
        let mut map = HashMap::new();
        let mut levels = Vec::with_capacity(n);
        for &raw in &term.levels {
            let next_id = map.len();
            let id = *map.entry(raw).or_insert(next_id);
            levels.push(id);
        }
        let num_levels = map.len();
        let dim = term.z.cols;
        let param_count = match term.cov_type {
            CovType::Id => 1,
            CovType::Diag => dim,
            CovType::Un => dim * (dim + 1) / 2,
            _ => {
                return Err(MixedLmError::InvalidInput(
                    "unsupported G-side cov type".to_string(),
                ))
            }
        };
        for (obs_i, &lev) in levels.iter().enumerate() {
            let row = term.z.row(obs_i);
            let base = offset + lev * dim;
            for (c, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    triplets.push((obs_i, base + c, v));
                }
            }
        }
        terms.push(CompactGlmmTerm {
            name: term.name.clone(),
            levels,
            num_levels,
            dim,
            offset,
            cov_type: term.cov_type.clone(),
            z_raw: term.z.clone(),
            param_count,
        });
        offset += num_levels * dim;
    }
    let z_csc = SparseCsc::from_triplets(n, offset, &triplets)?;
    Ok((terms, offset, z_csc))
}

fn unpack_lambda(terms: &[CompactGlmmTerm], theta_g: &[f64]) -> Vec<DenseMatrix> {
    let mut blocks = Vec::with_capacity(terms.len());
    let mut pos = 0usize;
    for term in terms {
        let d = term.dim;
        let mut lam = DenseMatrix::zeros(d, d);
        match term.cov_type {
            CovType::Id => {
                let s = theta_g[pos].max(0.0);
                for i in 0..d {
                    lam.set(i, i, s);
                }
                pos += 1;
            }
            CovType::Diag => {
                for i in 0..d {
                    lam.set(i, i, theta_g[pos + i].max(0.0));
                }
                pos += d;
            }
            CovType::Un => {
                let mut k = 0;
                for i in 0..d {
                    for j in 0..=i {
                        let val = if i == j {
                            theta_g[pos + k].max(0.0)
                        } else {
                            theta_g[pos + k]
                        };
                        lam.set(i, j, val);
                        k += 1;
                    }
                }
                pos += d * (d + 1) / 2;
            }
            _ => {}
        }
        blocks.push(lam);
    }
    blocks
}

fn apply_lambda_vec(terms: &[CompactGlmmTerm], lam_blocks: &[DenseMatrix], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    for (term, lam) in terms.iter().zip(lam_blocks.iter()) {
        let d = term.dim;
        for lev in 0..term.num_levels {
            let off = term.offset + lev * d;
            for r in 0..d {
                let mut s = 0.0;
                for c in 0..=r {
                    s += lam.get(r, c) * v[off + c];
                }
                out[off + r] = s;
            }
        }
    }
    out
}

fn apply_lambda_t_vec(
    terms: &[CompactGlmmTerm],
    lam_blocks: &[DenseMatrix],
    v: &[f64],
) -> Vec<f64> {
    let mut out = vec![0.0; v.len()];
    for (term, lam) in terms.iter().zip(lam_blocks.iter()) {
        let d = term.dim;
        for lev in 0..term.num_levels {
            let off = term.offset + lev * d;
            for c in 0..d {
                let mut s = 0.0;
                for r in c..d {
                    s += lam.get(r, c) * v[off + r];
                }
                out[off + c] = s;
            }
        }
    }
    out
}

/// Fits a Generalized Linear Mixed Model via Sparse Cholesky Laplace or parallel Adaptive Gauss-Hermite Quadrature (`AGQ`).
pub fn fit_glmm(spec: &GlmmSpec) -> Result<GlmmFit, MixedLmError> {
    spec.validate()?;
    let (terms, q_u, z_csc) = compact_glmm_terms(spec)?;
    let p = spec.x.cols;

    let num_threads = if spec.num_threads == 0 {
        std::thread::available_parallelism()
            .map(|c| c.get().min(8))
            .unwrap_or(1)
    } else {
        spec.num_threads
    };

    // Warm-start fixed effects beta via GLM IRLS (no random effects)
    let is_nb = matches!(spec.family, GlmmFamily::NegativeBinomial);
    let beta0 = fit_glm_warmup(spec)?;
    let mut x0 = beta0;
    let n_g: usize = terms.iter().map(|t| t.param_count).sum();
    let mut lower = vec![f64::NEG_INFINITY; p + n_g + usize::from(is_nb)];
    for term in &terms {
        let d = term.dim;
        let base_idx = p + x0.len() - p;
        match term.cov_type {
            CovType::Id => {
                lower[base_idx] = 0.0;
                x0.push(0.5);
            }
            CovType::Diag => {
                for k in 0..d {
                    lower[base_idx + k] = 0.0;
                    x0.push(0.5);
                }
            }
            CovType::Un => {
                let mut k = 0;
                for i in 0..d {
                    for j in 0..=i {
                        if i == j {
                            lower[base_idx + k] = 0.0;
                            x0.push(0.5);
                        } else {
                            x0.push(0.0);
                        }
                        k += 1;
                    }
                }
            }
            _ => {}
        }
    }
    if is_nb {
        x0.push(0.5_f64.ln()); // log(alpha)
    }

    match spec.method {
        GlmmMethod::Laplace => {
            fit_glmm_laplace(spec, &terms, q_u, &z_csc, &x0, &lower, is_nb, num_threads)
        }
        GlmmMethod::Agq(q_pts) => {
            fit_glmm_agq(spec, &terms, q_pts, &x0, &lower, is_nb, num_threads)
        }
    }
}

fn fit_glm_warmup(spec: &GlmmSpec) -> Result<Vec<f64>, MixedLmError> {
    let n = spec.y.len();
    let p = spec.x.cols;
    let mut beta = vec![0.0; p];
    // Initialize intercept to link(mean(y))
    let mean_y: f64 = match &spec.family {
        GlmmFamily::Binomial { trials } => {
            let num: f64 = spec.y.iter().sum();
            let den: f64 = trials.as_ref().map_or(n as f64, |t| t.iter().sum::<f64>());
            (num / den.max(1.0)).clamp(0.05, 0.95)
        }
        GlmmFamily::Poisson | GlmmFamily::NegativeBinomial => {
            (spec.y.iter().sum::<f64>() / (n as f64)).max(0.1)
        }
    };
    let eta0 = match spec.link {
        GlmmLink::Logit => (mean_y / (1.0 - mean_y)).ln(),
        GlmmLink::Probit => 0.0,
        GlmmLink::CLogLog => (-(1.0 - mean_y).ln()).ln(),
        GlmmLink::Log => mean_y.ln(),
    };
    // Check if column 0 is intercept (~1)
    if spec.x.rows > 0 && (0..n).all(|i| (spec.x.get(i, 0) - 1.0).abs() < 1e-12) {
        beta[0] = eta0;
    }

    for _ in 0..15 {
        let mut xwx = DenseMatrix::zeros(p, p);
        let mut xws = vec![0.0; p];
        for i in 0..n {
            let off_i = spec.offset.as_ref().map_or(0.0, |o| o[i]);
            let eta = dot(spec.x.row(i), &beta) + off_i;
            let (_, d1, w) = obs_logp_d1_negd2(spec, i, eta, 0.5);
            let xr = spec.x.row(i);
            for a in 0..p {
                xws[a] += xr[a] * d1;
                for b in 0..p {
                    xwx.add_assign(a, b, xr[a] * w * xr[b]);
                }
            }
        }
        let (l, _) = xwx.cholesky_with_ridge(1e-8)?;
        let step = DenseMatrix::chol_solve_vec(&l, &xws)?;
        let max_s = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        for (b, &s) in beta.iter_mut().zip(step.iter()) {
            *b += s;
        }
        if max_s < 1e-7 {
            break;
        }
    }
    Ok(beta)
}

#[allow(clippy::too_many_arguments)]
fn fit_glmm_laplace(
    spec: &GlmmSpec,
    terms: &[CompactGlmmTerm],
    q_u: usize,
    z_csc: &SparseCsc,
    x0: &[f64],
    lower: &[f64],
    is_nb: bool,
    _num_threads: usize,
) -> Result<GlmmFit, MixedLmError> {
    let n = spec.y.len();
    let p = spec.x.cols;
    let n_g: usize = terms.iter().map(|t| t.param_count).sum();

    // Build static symbolic Cholesky pattern for Lambda^T Z^T W Z Lambda + I
    let chol_pattern = if q_u == 0 {
        SparseCholPattern::analyze(&SparseCsc::zeros(0, 0), spec.ordering)?
    } else {
        let mut triplets = Vec::new();
        for i in 0..q_u {
            triplets.push((i, i, 1.0));
        }
        for obs_i in 0..n {
            for (ia, ta) in terms.iter().enumerate() {
                let ba = ta.offset + ta.levels[obs_i] * ta.dim;
                for tb in &terms[ia..] {
                    let bb = tb.offset + tb.levels[obs_i] * tb.dim;
                    for r in 0..ta.dim {
                        for c in 0..tb.dim {
                            let row = ba + r;
                            let col = bb + c;
                            if row != col {
                                triplets.push((row, col, 1.0));
                                triplets.push((col, row, 1.0));
                            }
                        }
                    }
                }
            }
        }
        let pat_sym = SparseCsc::from_triplets(q_u, q_u, &triplets)?;
        SparseCholPattern::analyze(&pat_sym, spec.ordering)?
    };

    let eval_laplace = |params: &[f64]| -> Result<(f64, Vec<f64>, Vec<f64>, f64), MixedLmError> {
        let beta = &params[..p];
        let theta_g = &params[p..p + n_g];
        let alpha_nb = if is_nb {
            params[p + n_g].clamp(-15.0, 10.0).exp()
        } else {
            0.0
        };
        let lam_blocks = unpack_lambda(terms, theta_g);

        let mut x_beta_off = vec![0.0; n];
        for (i, dst) in x_beta_off.iter_mut().enumerate() {
            let off_i = spec.offset.as_ref().map_or(0.0, |o| o[i]);
            *dst = dot(spec.x.row(i), beta) + off_i;
        }

        let mut u_star = vec![0.0; q_u];

        if q_u > 0 {
            let eval_joint = |us: &[f64]| -> Result<(f64, Vec<f64>, Vec<f64>), MixedLmError> {
                let u = apply_lambda_vec(terms, &lam_blocks, us);
                let zu = z_csc.matvec(&u)?;
                let mut logp_sum = 0.0;
                let mut d1_vec = vec![0.0; n];
                let mut w_vec = vec![0.0; n];
                for (i, &xb_i) in x_beta_off.iter().enumerate().take(n) {
                    let (lp, d1, w) = obs_logp_d1_negd2(spec, i, xb_i + zu[i], alpha_nb);
                    logp_sum += lp;
                    d1_vec[i] = d1;
                    w_vec[i] = w;
                }
                let penalty = 0.5 * dot(us, us);
                Ok((logp_sum - penalty, d1_vec, w_vec))
            };

            let (mut cur_obj, mut d1_vec, mut w_vec) = eval_joint(&u_star)?;

            for _ in 0..25 {
                let zt_s = z_csc.transpose_matvec(&d1_vec)?;
                let lam_zt_s = apply_lambda_t_vec(terms, &lam_blocks, &zt_s);
                let mut rhs = vec![0.0; q_u];
                for k in 0..q_u {
                    rhs[k] = lam_zt_s[k] - u_star[k];
                }
                let grad_norm = rhs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if grad_norm < 1e-13 {
                    break;
                }

                // Form M = Lambda^T Z^T W Z Lambda + I
                let ztwz = z_csc.weighted_gram(Some(&w_vec))?;
                let mut m_triplets = Vec::new();
                for i in 0..q_u {
                    m_triplets.push((i, i, 1.0));
                }
                for (ia, ta) in terms.iter().enumerate() {
                    let la = &lam_blocks[ia];
                    for lev_a in 0..ta.num_levels {
                        let base_a = ta.offset + lev_a * ta.dim;
                        for ca in 0..ta.dim {
                            // Sum over neighbors in column base_a + r
                            for (ib, tb) in terms.iter().enumerate() {
                                let lb = &lam_blocks[ib];
                                // Extract block from ztwz? Use ztwz column scan!
                                let _ = (ib, tb, lb);
                            }
                            let _ = ca;
                        }
                        let _ = base_a;
                    }
                    let _ = la;
                }
                let _ = m_triplets;

                // Clean sparse M = Lambda^T Z^T W Z Lambda + I via column transform
                let m_sym = build_weighted_m_csc(terms, &lam_blocks, &ztwz, q_u)?;
                let chol = chol_pattern.factorize(&m_sym)?;
                let delta = chol.solve_vec(&rhs)?;
                let step_norm = delta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

                let mut step_sz = 1.0;
                let mut accepted = false;
                for _ in 0..12 {
                    let cand: Vec<f64> = u_star
                        .iter()
                        .zip(delta.iter())
                        .map(|(&u, &d)| u + step_sz * d)
                        .collect();
                    let (obj_c, d1_c, w_c) = eval_joint(&cand)?;
                    if obj_c.is_finite() && obj_c >= cur_obj - 1e-12 {
                        u_star = cand;
                        cur_obj = obj_c;
                        d1_vec = d1_c;
                        w_vec = w_c;
                        accepted = true;
                        break;
                    }
                    step_sz *= 0.5;
                }
                if !accepted || step_norm < 1e-13 {
                    break;
                }
            }

            // Final Hessian determinant at mode u_star
            let ztwz = z_csc.weighted_gram(Some(&w_vec))?;
            let m_sym = build_weighted_m_csc(terms, &lam_blocks, &ztwz, q_u)?;
            let chol = chol_pattern.factorize(&m_sym)?;
            let half_ld = chol.half_log_det();
            let ll = cur_obj - half_ld;
            let m_inv_diag = chol.diag_inverse();
            let u_hat = apply_lambda_vec(terms, &lam_blocks, &u_star);
            let mut post_var = vec![0.0; q_u];
            for (term, lam) in terms.iter().zip(lam_blocks.iter()) {
                for lev in 0..term.num_levels {
                    for c in 0..term.dim {
                        let idx = term.offset + lev * term.dim + c;
                        let lc = lam.get(c, c);
                        post_var[idx] = lc * lc * m_inv_diag[idx];
                    }
                }
            }
            Ok((ll, u_hat, post_var, alpha_nb))
        } else {
            let mut ll = 0.0;
            for (i, &xb_i) in x_beta_off.iter().enumerate().take(n) {
                let (lp, _, _) = obs_logp_d1_negd2(spec, i, xb_i, alpha_nb);
                ll += lp;
            }
            Ok((ll, Vec::new(), Vec::new(), alpha_nb))
        }
    };

    let neg_ll_fn = |params: &[f64]| -> f64 {
        let clamped: Vec<f64> = params
            .iter()
            .zip(lower.iter())
            .map(|(&v, &lb)| v.max(lb))
            .collect();
        match eval_laplace(&clamped) {
            Ok((ll, _, _, _)) if ll.is_finite() => -ll,
            _ => 1e30,
        }
    };

    let (best_params, iters, converged) =
        optimize_box_lbfgs_glmm(&neg_ll_fn, x0, lower, spec.max_iter, spec.tol);
    let (log_lik, u_hat, post_var, alpha_nb) = eval_laplace(&best_params)?;

    finalize_glmm_fit(
        spec,
        terms,
        &best_params,
        &u_hat,
        &post_var,
        alpha_nb,
        log_lik,
        &neg_ll_fn,
        is_nb,
        iters,
        converged,
    )
}

fn build_weighted_m_csc(
    terms: &[CompactGlmmTerm],
    lam_blocks: &[DenseMatrix],
    s_sym: &SparseCsc,
    q: usize,
) -> Result<SparseCsc, MixedLmError> {
    if q == 0 {
        return Ok(SparseCsc::zeros(0, 0));
    }
    let mut col_info = Vec::with_capacity(q);
    for (g_idx, term) in terms.iter().enumerate() {
        for _ in 0..term.num_levels {
            for c in 0..term.dim {
                col_info.push((g_idx, c));
            }
        }
    }

    let mut a_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); q];
    let mut work = vec![0.0; q];
    let mut mark = vec![usize::MAX; q];
    let mut active = Vec::new();
    let mut mark_id = 0usize;

    for (term, lam) in terms.iter().zip(lam_blocks.iter()) {
        let d = term.dim;
        for lev in 0..term.num_levels {
            let base = term.offset + lev * d;
            for c in 0..d {
                let col_j = base + c;
                mark_id += 1;
                active.clear();
                for r in c..d {
                    let lrc = lam.get(r, c);
                    if lrc == 0.0 {
                        continue;
                    }
                    let (rows_s, vals_s) = s_sym.col(base + r);
                    for (&row_i, &v_s) in rows_s.iter().zip(vals_s.iter()) {
                        if mark[row_i] != mark_id {
                            mark[row_i] = mark_id;
                            work[row_i] = lrc * v_s;
                            active.push(row_i);
                        } else {
                            work[row_i] += lrc * v_s;
                        }
                    }
                }
                for &row_i in &active {
                    if work[row_i] != 0.0 {
                        a_cols[col_j].push((row_i, work[row_i]));
                    }
                    work[row_i] = 0.0;
                }
            }
        }
    }

    let mut m_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); q];
    for j in 0..q {
        mark_id += 1;
        active.clear();
        mark[j] = mark_id;
        work[j] = 1.0;
        active.push(j);

        for &(row_i, a_ij) in &a_cols[j] {
            let (g_idx, local_r) = col_info[row_i];
            let lam = &lam_blocks[g_idx];
            let base_i = row_i - local_r;
            for c in 0..=local_r {
                let lrc = lam.get(local_r, c);
                if lrc == 0.0 {
                    continue;
                }
                let out_r = base_i + c;
                if mark[out_r] != mark_id {
                    mark[out_r] = mark_id;
                    work[out_r] = lrc * a_ij;
                    active.push(out_r);
                } else {
                    work[out_r] += lrc * a_ij;
                }
            }
        }
        for &out_r in &active {
            if work[out_r] != 0.0 || out_r == j {
                m_cols[j].push((out_r, work[out_r]));
            }
            work[out_r] = 0.0;
        }
    }
    SparseCsc::from_cols(q, m_cols)
}

fn fit_glmm_agq(
    spec: &GlmmSpec,
    terms: &[CompactGlmmTerm],
    q_pts: usize,
    x0: &[f64],
    lower: &[f64],
    is_nb: bool,
    num_threads: usize,
) -> Result<GlmmFit, MixedLmError> {
    let p = spec.x.cols;
    let term = &terms[0];
    let d = term.dim;
    let (gh_z, gh_w) = gauss_hermite(q_pts)?;
    let log_gh_w: Vec<f64> = gh_z
        .iter()
        .zip(gh_w.iter())
        .map(|(&z, &w)| w.ln() + z * z)
        .collect();

    // Precompute tensor-product quadrature grid for d <= 3
    let mut tensor_nodes: Vec<Vec<f64>> = Vec::new();
    let mut tensor_logw: Vec<f64> = Vec::new();
    let total_nodes = q_pts.pow(d as u32);
    for idx in 0..total_nodes {
        let mut rem = idx;
        let mut node = vec![0.0; d];
        let mut lw = 0.0;
        for col in &mut node {
            let k = rem % q_pts;
            rem /= q_pts;
            *col = gh_z[k];
            lw += log_gh_w[k];
        }
        tensor_nodes.push(node);
        tensor_logw.push(lw);
    }

    // Group observations by cluster level
    let mut clusters: Vec<Vec<usize>> = vec![Vec::new(); term.num_levels];
    for (obs_i, &lev) in term.levels.iter().enumerate() {
        clusters[lev].push(obs_i);
    }

    let sqrt2 = std::f64::consts::SQRT_2;
    let half_d_ln_pi = 0.5 * (d as f64) * PI.ln();

    type ClusterModeList = Vec<(Vec<f64>, Vec<f64>)>;

    let eval_cluster_chunk = |chunk: &[Vec<usize>],
                              beta: &[f64],
                              lam: &DenseMatrix,
                              alpha_nb: f64|
     -> Result<(f64, ClusterModeList), MixedLmError> {
        let mut ll_sum = 0.0;
        let mut cluster_modes = Vec::with_capacity(chunk.len());
        for obs_list in chunk {
            let m = obs_list.len();
            let mut xb_off = Vec::with_capacity(m);
            let mut z_lam = DenseMatrix::zeros(m, d);
            for (r, &obs_i) in obs_list.iter().enumerate() {
                let off_i = spec.offset.as_ref().map_or(0.0, |o| o[obs_i]);
                xb_off.push(dot(spec.x.row(obs_i), beta) + off_i);
                let zrow = term.z_raw.row(obs_i);
                for c in 0..d {
                    let mut s = 0.0;
                    for (k, &zk) in zrow.iter().enumerate().take(d).skip(c) {
                        s += zk * lam.get(k, c);
                    }
                    z_lam.set(r, c, s);
                }
            }

            // Find posterior mode z_hat in R^d via Newton-Raphson
            let mut z_mode = vec![0.0; d];
            for _ in 0..20 {
                let mut grad = vec![0.0; d];
                for c in 0..d {
                    grad[c] = -z_mode[c];
                }
                let mut h_mat = DenseMatrix::identity(d);
                for (r, &obs_i) in obs_list.iter().enumerate() {
                    let eta = xb_off[r] + dot(z_lam.row(r), &z_mode);
                    let (_, d1, w) = obs_logp_d1_negd2(spec, obs_i, eta, alpha_nb);
                    let zlr = z_lam.row(r);
                    for a in 0..d {
                        grad[a] += zlr[a] * d1;
                        for b in 0..d {
                            h_mat.add_assign(a, b, zlr[a] * w * zlr[b]);
                        }
                    }
                }
                let l_h = h_mat.cholesky()?;
                let step = DenseMatrix::chol_solve_vec(&l_h, &grad)?;
                let max_s = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                for (zv, &s) in z_mode.iter_mut().zip(step.iter()) {
                    *zv += s;
                }
                if max_s < 1e-14 {
                    break;
                }
            }

            // Re-evaluate Hessian at final mode
            let mut h_mat = DenseMatrix::identity(d);
            for (r, &obs_i) in obs_list.iter().enumerate() {
                let eta = xb_off[r] + dot(z_lam.row(r), &z_mode);
                let (_, _, w) = obs_logp_d1_negd2(spec, obs_i, eta, alpha_nb);
                let zlr = z_lam.row(r);
                for a in 0..d {
                    for b in 0..d {
                        h_mat.add_assign(a, b, zlr[a] * w * zlr[b]);
                    }
                }
            }
            let l_h = h_mat.cholesky()?;
            let mut half_ld_h = 0.0;
            for i in 0..d {
                half_ld_h += l_h.get(i, i).ln();
            }

            // Solve L_H^T * shift = sqrt(2) * t_node
            let mut log_terms = Vec::with_capacity(total_nodes);
            let mut max_lt = f64::NEG_INFINITY;
            for (node, &lw) in tensor_nodes.iter().zip(tensor_logw.iter()) {
                let mut shift = vec![0.0; d];
                for i in (0..d).rev() {
                    let mut rhs = sqrt2 * node[i];
                    for (k, &sk) in shift.iter().enumerate().take(d).skip(i + 1) {
                        rhs -= l_h.get(k, i) * sk;
                    }
                    shift[i] = rhs / l_h.get(i, i);
                }
                let mut z_node = vec![0.0; d];
                for i in 0..d {
                    z_node[i] = z_mode[i] + shift[i];
                }
                let mut log_f = -0.5 * dot(&z_node, &z_node);
                for (r, &obs_i) in obs_list.iter().enumerate() {
                    let eta = xb_off[r] + dot(z_lam.row(r), &z_node);
                    let (lp, _, _) = obs_logp_d1_negd2(spec, obs_i, eta, alpha_nb);
                    log_f += lp;
                }
                let lt = lw + log_f;
                if lt > max_lt {
                    max_lt = lt;
                }
                log_terms.push(lt);
            }
            let sum_exp: f64 = log_terms.iter().map(|&lt| (lt - max_lt).exp()).sum();
            let log_int = max_lt + sum_exp.ln() - half_ld_h - half_d_ln_pi;
            ll_sum += log_int;

            let u_mode = lam.matvec(&z_mode)?;
            let eye_d = DenseMatrix::identity(d);
            let h_inv = DenseMatrix::chol_solve_mat(&l_h, &eye_d)?;
            let u_cov = lam.matmul(&h_inv)?.matmul(&lam.transpose())?;
            let u_var: Vec<f64> = (0..d).map(|i| u_cov.get(i, i)).collect();
            cluster_modes.push((u_mode, u_var));
        }
        Ok((ll_sum, cluster_modes))
    };

    let eval_agq = |params: &[f64]| -> Result<(f64, Vec<f64>, Vec<f64>, f64), MixedLmError> {
        let beta = &params[..p];
        let theta_g = &params[p..p + term.param_count];
        let alpha_nb = if is_nb {
            params[p + term.param_count].clamp(-15.0, 10.0).exp()
        } else {
            0.0
        };
        let lam_blocks = unpack_lambda(terms, theta_g);
        let lam = &lam_blocks[0];

        let mut total_ll = 0.0;
        let mut u_hat = Vec::with_capacity(term.num_levels * d);
        let mut post_var = Vec::with_capacity(term.num_levels * d);

        if num_threads > 1 && clusters.len() >= 16 {
            let chunk_size = clusters.len().div_ceil(num_threads);
            let mut results = Vec::new();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in clusters.chunks(chunk_size) {
                    handles.push(s.spawn(move || eval_cluster_chunk(chunk, beta, lam, alpha_nb)));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => results.push(Err(MixedLmError::NumericalError(
                            "AGQ worker thread panicked".to_string(),
                        ))),
                    }
                }
            });
            for res in results {
                let (ll_c, modes) = res?;
                total_ll += ll_c;
                for (um, uv) in modes {
                    u_hat.extend(um);
                    post_var.extend(uv);
                }
            }
        } else {
            let (ll_c, modes) = eval_cluster_chunk(&clusters, beta, lam, alpha_nb)?;
            total_ll += ll_c;
            for (um, uv) in modes {
                u_hat.extend(um);
                post_var.extend(uv);
            }
        }

        Ok((total_ll, u_hat, post_var, alpha_nb))
    };

    let neg_ll_fn = |params: &[f64]| -> f64 {
        let clamped: Vec<f64> = params
            .iter()
            .zip(lower.iter())
            .map(|(&v, &lb)| v.max(lb))
            .collect();
        match eval_agq(&clamped) {
            Ok((ll, _, _, _)) if ll.is_finite() => -ll,
            _ => 1e30,
        }
    };

    let (best_params, iters, converged) =
        optimize_box_lbfgs_glmm(&neg_ll_fn, x0, lower, spec.max_iter, spec.tol);
    let (log_lik, u_hat, post_var, alpha_nb) = eval_agq(&best_params)?;

    finalize_glmm_fit(
        spec,
        terms,
        &best_params,
        &u_hat,
        &post_var,
        alpha_nb,
        log_lik,
        &neg_ll_fn,
        is_nb,
        iters,
        converged,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_glmm_fit<F>(
    spec: &GlmmSpec,
    terms: &[CompactGlmmTerm],
    best_params: &[f64],
    u_hat: &[f64],
    post_var: &[f64],
    alpha_nb: f64,
    log_lik: f64,
    neg_ll_fn: &F,
    is_nb: bool,
    iters: usize,
    converged: bool,
) -> Result<GlmmFit, MixedLmError>
where
    F: Fn(&[f64]) -> f64,
{
    let n = spec.y.len();
    let p = spec.x.cols;
    let n_g: usize = terms.iter().map(|t| t.param_count).sum();
    let beta = best_params[..p].to_vec();
    let theta_g = &best_params[p..p + n_g];
    let lam_blocks = unpack_lambda(terms, theta_g);

    // Estimate Cov(beta) from central-difference Hessian wrt beta (p x p block of marginal NLL)
    let mut hess_beta = DenseMatrix::zeros(p, p);
    let h = 1e-4;
    let f0 = neg_ll_fn(best_params);
    let mut tmp = best_params.to_vec();
    for i in 0..p {
        let orig_i = tmp[i];
        tmp[i] = orig_i + h;
        let fp = neg_ll_fn(&tmp);
        tmp[i] = orig_i - h;
        let fm = neg_ll_fn(&tmp);
        tmp[i] = orig_i;
        hess_beta.set(i, i, ((fp - 2.0 * f0 + fm) / (h * h)).max(1e-8));
        for j in 0..i {
            let orig_j = tmp[j];
            tmp[i] = orig_i + h;
            tmp[j] = orig_j + h;
            let fpp = neg_ll_fn(&tmp);
            tmp[j] = orig_j - h;
            let fpm = neg_ll_fn(&tmp);
            tmp[i] = orig_i - h;
            tmp[j] = orig_j + h;
            let fmp = neg_ll_fn(&tmp);
            tmp[j] = orig_j - h;
            let fmm = neg_ll_fn(&tmp);
            tmp[i] = orig_i;
            tmp[j] = orig_j;
            let hij = (fpp - fpm - fmp + fmm) / (4.0 * h * h);
            hess_beta.set(i, j, hij);
            hess_beta.set(j, i, hij);
        }
    }
    let (cov_beta, _) = hess_beta.sym_spd_pinv(1e-12)?;
    let beta_se: Vec<f64> = (0..p).map(|i| cov_beta.get(i, i).max(0.0).sqrt()).collect();

    let mut random_terms = Vec::with_capacity(terms.len());
    let mut cov_params = Vec::new();
    for (term, lam) in terms.iter().zip(lam_blocks.iter()) {
        let g_mat = lam.matmul(&lam.transpose())?;
        let d = term.dim;
        if d == 1 {
            cov_params.push((format!("G:{}.var", term.name), g_mat.get(0, 0)));
        } else {
            for i in 0..d {
                for j in 0..=i {
                    cov_params.push((
                        format!("G:{}.({},{})", term.name, i + 1, j + 1),
                        g_mat.get(i, j),
                    ));
                }
            }
        }
        let len = term.num_levels * d;
        random_terms.push(GlmmRandomTermFit {
            name: term.name.clone(),
            num_levels: term.num_levels,
            dim: d,
            g_matrix: g_mat,
            blups: if u_hat.len() >= term.offset + len {
                u_hat[term.offset..term.offset + len].to_vec()
            } else {
                vec![0.0; len]
            },
            post_var: if post_var.len() >= term.offset + len {
                post_var[term.offset..term.offset + len].to_vec()
            } else {
                vec![0.0; len]
            },
        });
    }
    if is_nb {
        cov_params.push(("overdispersion.alpha".to_string(), alpha_nb));
    }

    // GLMM Nakagawa-Schielzeth (2017) R2 & ICC
    let mut eta_fixed = Vec::with_capacity(n);
    for i in 0..n {
        eta_fixed.push(dot(spec.x.row(i), &beta));
    }
    let nf = n as f64;
    let mean_eta = eta_fixed.iter().sum::<f64>() / nf;
    let var_fixed = if n > 1 {
        eta_fixed
            .iter()
            .map(|&v| {
                let d = v - mean_eta;
                d * d
            })
            .sum::<f64>()
            / ((n - 1) as f64)
    } else {
        0.0
    };
    let mut var_random = 0.0;
    for (term, rt) in terms.iter().zip(random_terms.iter()) {
        let mut s = 0.0;
        for i in 0..n {
            let zr = term.z_raw.row(i);
            for a in 0..term.dim {
                for b in 0..term.dim {
                    s += zr[a] * rt.g_matrix.get(a, b) * zr[b];
                }
            }
        }
        var_random += (s / nf).max(0.0);
    }
    let var_dist = match (&spec.family, spec.link) {
        (GlmmFamily::Binomial { .. }, GlmmLink::Logit) => PI * PI / 3.0,
        (GlmmFamily::Binomial { .. }, GlmmLink::Probit) => 1.0,
        (GlmmFamily::Binomial { .. }, GlmmLink::CLogLog) => PI * PI / 6.0,
        (GlmmFamily::Poisson, GlmmLink::Log) => {
            let lam0 = (mean_eta + 0.5 * var_random).exp().max(1e-6);
            (1.0 + 1.0 / lam0).ln()
        }
        (GlmmFamily::NegativeBinomial, GlmmLink::Log) => {
            let lam0 = (mean_eta + 0.5 * var_random).exp().max(1e-6);
            (1.0 + 1.0 / lam0 + alpha_nb).ln()
        }
        _ => 1.0,
    };
    let denom_adj = (var_random + var_dist).max(1e-30);
    let denom_unadj = (var_fixed + var_random + var_dist).max(1e-30);
    let icc_r2 = GlmmR2 {
        var_fixed,
        var_random,
        var_dist,
        icc_adjusted: (var_random / denom_adj).clamp(0.0, 1.0),
        icc_unadjusted: (var_random / denom_unadj).clamp(0.0, 1.0),
        r2_marginal: (var_fixed / denom_unadj).clamp(0.0, 1.0),
        r2_conditional: ((var_fixed + var_random) / denom_unadj).clamp(0.0, 1.0),
    };

    let neg2_log_lik = -2.0 * log_lik;
    let total_params = best_params.len() as f64;
    let aic = neg2_log_lik + 2.0 * total_params;
    let bic = neg2_log_lik + total_params * (nf.max(2.0)).ln();

    Ok(GlmmFit {
        spec: spec.clone(),
        beta,
        beta_se,
        cov_beta,
        cov_params,
        overdispersion: alpha_nb,
        random_terms,
        log_lik,
        neg2_log_lik,
        aic,
        bic,
        icc_r2,
        iterations: iters,
        converged,
    })
}

fn optimize_box_lbfgs_glmm<F>(
    obj: &F,
    x0: &[f64],
    lower: &[f64],
    max_iter: usize,
    tol: f64,
) -> (Vec<f64>, usize, bool)
where
    F: Fn(&[f64]) -> f64,
{
    let n = x0.len();
    let mut x: Vec<f64> = x0
        .iter()
        .zip(lower.iter())
        .map(|(&v, &lb)| v.max(lb))
        .collect();
    let mut f = obj(&x);

    let m_mem = 10usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_mem);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_mem);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m_mem);
    let mut iters = 0usize;
    let mut converged = false;

    let grad_fn = |pt: &[f64]| -> Vec<f64> {
        let mut g = vec![0.0; n];
        let mut tmp = pt.to_vec();
        for i in 0..n {
            let h = 2e-4 * (1.0 + pt[i].abs());
            if pt[i] - 2.0 * h < lower[i] {
                let h_fwd = 1e-6 * (1.0 + pt[i].abs());
                let f0 = obj(pt);
                tmp[i] = pt[i] + h_fwd;
                let f1 = obj(&tmp);
                tmp[i] = pt[i];
                g[i] = (f1 - f0) / h_fwd;
            } else {
                tmp[i] = pt[i] + 2.0 * h;
                let fp2 = obj(&tmp);
                tmp[i] = pt[i] + h;
                let fp1 = obj(&tmp);
                tmp[i] = pt[i] - h;
                let fm1 = obj(&tmp);
                tmp[i] = pt[i] - 2.0 * h;
                let fm2 = obj(&tmp);
                tmp[i] = pt[i];
                g[i] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
            }
        }
        g
    };

    let mut g = grad_fn(&x);
    for iter in 0..max_iter {
        iters = iter + 1;
        let mut pg_norm = 0.0_f64;
        for i in 0..n {
            let pg = if x[i] <= lower[i] + 1e-12 && g[i] > 0.0 {
                0.0
            } else {
                g[i]
            };
            pg_norm = pg_norm.max(pg.abs());
        }
        if pg_norm <= tol {
            converged = true;
            break;
        }

        let mut q = g.clone();
        for i in 0..n {
            if x[i] <= lower[i] + 1e-12 && g[i] > 0.0 {
                q[i] = 0.0;
            }
        }
        let k_mem = s_hist.len();
        let mut alpha = vec![0.0; k_mem];
        for i in (0..k_mem).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q);
            alpha[i] = a;
            for j in 0..n {
                q[j] -= a * y_hist[i][j];
            }
        }
        let gamma = if k_mem > 0 {
            let last = k_mem - 1;
            let yy = dot(&y_hist[last], &y_hist[last]);
            if yy > 1e-18 {
                (dot(&s_hist[last], &y_hist[last]) / yy).clamp(1e-6, 1e4)
            } else {
                1.0
            }
        } else {
            1.0
        };
        let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();
        for i in 0..k_mem {
            let b = rho_hist[i] * dot(&y_hist[i], &r);
            for j in 0..n {
                r[j] += s_hist[i][j] * (alpha[i] - b);
            }
        }

        let mut d: Vec<f64> = r.iter().map(|&v| -v).collect();
        for i in 0..n {
            if x[i] <= lower[i] + 1e-12 && d[i] < 0.0 {
                d[i] = 0.0;
            }
        }
        if dot(&g, &d) >= 0.0 {
            for i in 0..n {
                d[i] = if x[i] <= lower[i] + 1e-12 && g[i] > 0.0 {
                    0.0
                } else {
                    -g[i]
                };
            }
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        let mut step = 1.0;
        let mut accepted = false;
        let mut x_next = vec![0.0; n];
        let mut f_next = f;
        for _ in 0..25 {
            for i in 0..n {
                x_next[i] = (x[i] + step * d[i]).max(lower[i]);
            }
            let diff: Vec<f64> = x_next.iter().zip(x.iter()).map(|(&a, &b)| a - b).collect();
            let slope = dot(&g, &diff);
            f_next = obj(&x_next);
            if f_next.is_finite() && f_next <= f + 1e-4 * slope.min(0.0) && f_next < f {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }

        let g_next = grad_fn(&x_next);
        let s: Vec<f64> = x_next.iter().zip(x.iter()).map(|(&a, &b)| a - b).collect();
        let y_vec: Vec<f64> = g_next.iter().zip(g.iter()).map(|(&a, &b)| a - b).collect();
        let sy = dot(&s, &y_vec);
        let s_norm = dot(&s, &s).sqrt();
        if sy > 1e-14 * s_norm * dot(&y_vec, &y_vec).sqrt() {
            if s_hist.len() == m_mem {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }
        let rel_f = (f - f_next).abs() / (1.0 + f.abs());
        x = x_next;
        f = f_next;
        g = g_next;
        if rel_f < 1e-14 && s_norm < 1e-10 {
            converged = true;
            break;
        }
    }
    (x, iters, converged)
}
