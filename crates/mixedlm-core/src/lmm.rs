//! Bates-Maechler-Bolker-Walker (2015) sparse Cholesky profiled REML/ML engine
//! and Henderson's Mixed Model Equations for nested and crossed LMMs.

use std::collections::{BTreeMap, HashMap};

use crate::cov::CovType;
use crate::error::MixedLmError;
use crate::linalg::{dot, DenseMatrix};
use crate::sparse::{OrderingStrategy, SparseCholFactor, SparseCholPattern, SparseCsc};

/// Likelihood estimation criterion for linear mixed models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimationMethod {
    /// Restricted Maximum Likelihood (REML).
    Reml,
    /// Maximum Likelihood (ML).
    Ml,
}

/// Specification of a single G-side random-effect term `Z_g * u_g`, `u_g ~ N(0, I_L \otimes G_g)`.
#[derive(Debug, Clone)]
pub struct RandomTermSpec {
    /// Term name (e.g., `"school"`, `"classroom"`, `"subject"`).
    pub name: String,
    /// Group/level assignment of length `N` (indices in `0..num_levels`).
    pub levels: Vec<usize>,
    /// Random-effect design matrix `Z_g` (`N x d_g`).
    pub z: DenseMatrix,
    /// Covariance structure for the `d_g x d_g` per-level matrix `G_g` (`Id`, `Diag`, or `Un`).
    pub cov_type: CovType,
}

/// Specification of the R-side repeated-measures / spatial residual covariance structure.
#[derive(Debug, Clone)]
pub struct RepeatedSpec {
    /// Subject / cluster assignment of length `N`.
    pub subjects: Vec<usize>,
    /// Visit / repeated-measure slot index of length `N` (in `0..dim`).
    pub visit_indices: Vec<usize>,
    /// Optional spatial coordinates of length `N` (each of dimension `d`) for `SP(POW)`.
    pub coords: Option<Vec<Vec<f64>>>,
    /// Repeated-measures covariance structure (`Id`, `Un`, `Cs`, `Ar1`, `Arh1`, `Toep`, `SpPow`).
    pub cov_type: CovType,
    /// Maximum visit / repeated-measure dimension `dim`.
    pub dim: usize,
}

/// Complete specification of a Linear Mixed Model `y = X beta + Z u + e`.
#[derive(Debug, Clone)]
pub struct LmmSpec {
    /// Response vector `y` of length `N`.
    pub y: Vec<f64>,
    /// Fixed-effects design matrix `X` (`N x p`).
    pub x: DenseMatrix,
    /// Names of fixed-effect columns (length `p`).
    pub x_names: Vec<String>,
    /// Optional positive prior observation weights `w` of length `N`.
    pub weights: Option<Vec<f64>>,
    /// G-side random-effect terms (supports arbitrary nested and crossed terms).
    pub g_terms: Vec<RandomTermSpec>,
    /// Optional R-side repeated-measures / spatial covariance structure.
    pub r_side: Option<RepeatedSpec>,
    /// Estimation criterion (`Reml` or `Ml`).
    pub method: EstimationMethod,
    /// Sparse fill-reducing ordering strategy (`Amd`, `Rcm`, or `Natural`).
    pub ordering: OrderingStrategy,
    /// Maximum optimizer iterations.
    pub max_iter: usize,
    /// Convergence tolerance.
    pub tol: f64,
    /// Number of worker threads (`0` = auto via `available_parallelism`, `1` = single-threaded).
    pub num_threads: usize,
}

impl LmmSpec {
    /// Validates dimensions, finiteness, and covariance configurations.
    pub fn validate(&self) -> Result<(), MixedLmError> {
        let n = self.y.len();
        if n == 0 {
            return Err(MixedLmError::InvalidInput(
                "response vector y must not be empty".to_string(),
            ));
        }
        if self.x.rows != n || self.x.cols == 0 {
            return Err(MixedLmError::InvalidInput(format!(
                "X matrix must be {n}xP with P >= 1, got {}x{}",
                self.x.rows, self.x.cols
            )));
        }
        if self.x_names.len() != self.x.cols {
            return Err(MixedLmError::InvalidInput(format!(
                "x_names length {} does not match X columns {}",
                self.x_names.len(),
                self.x.cols
            )));
        }
        if self.y.iter().any(|v| !v.is_finite()) {
            return Err(MixedLmError::InvalidInput(
                "y contains non-finite values".to_string(),
            ));
        }
        if self.x.data.iter().any(|v| !v.is_finite()) {
            return Err(MixedLmError::InvalidInput(
                "X contains non-finite values".to_string(),
            ));
        }
        if let Some(w) = &self.weights {
            if w.len() != n {
                return Err(MixedLmError::InvalidInput(
                    "weights length must equal N".to_string(),
                ));
            }
            if w.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(MixedLmError::InvalidInput(
                    "weights must be finite and strictly positive".to_string(),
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
            if term.z.data.iter().any(|v| !v.is_finite()) {
                return Err(MixedLmError::InvalidInput(format!(
                    "random term '{}' Z matrix contains non-finite values",
                    term.name
                )));
            }
            match term.cov_type {
                CovType::Id | CovType::Diag | CovType::Un => {}
                _ => {
                    return Err(MixedLmError::InvalidInput(format!(
                        "G-side term '{}' supports ID/VC, DIAG, or UN covariance, got {}",
                        term.name,
                        term.cov_type.label()
                    )));
                }
            }
        }
        if let Some(rep) = &self.r_side {
            if rep.subjects.len() != n || rep.visit_indices.len() != n {
                return Err(MixedLmError::InvalidInput(
                    "repeated spec subjects/visit_indices length must equal N".to_string(),
                ));
            }
            if rep.dim == 0 {
                return Err(MixedLmError::InvalidInput(
                    "repeated spec dim must be >= 1".to_string(),
                ));
            }
            if !matches!(rep.cov_type, CovType::Id | CovType::Diag | CovType::SpPow) {
                let mut pairs = std::collections::HashSet::new();
                if rep
                    .subjects
                    .iter()
                    .zip(&rep.visit_indices)
                    .any(|pair| !pairs.insert(pair))
                {
                    return Err(MixedLmError::InvalidInput(
                        "duplicate subject/visit pair".into(),
                    ));
                }
            }
            let _ = rep.cov_type.num_params(rep.dim)?;
            if rep.visit_indices.iter().any(|&v| v >= rep.dim) {
                return Err(MixedLmError::InvalidInput(format!(
                    "visit index out of range 0..{}",
                    rep.dim
                )));
            }
            if let Some(coords) = &rep.coords {
                if coords.len() != n {
                    return Err(MixedLmError::InvalidInput(
                        "spatial coords length must equal N".to_string(),
                    ));
                }
                if let Some(first) = coords.first() {
                    let d = first.len();
                    if coords
                        .iter()
                        .any(|c| c.len() != d || c.iter().any(|v| !v.is_finite()))
                    {
                        return Err(MixedLmError::InvalidInput(
                            "spatial coords must have uniform dimension and finite values"
                                .to_string(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Fitted random-effect term summary including covariance matrix `G_g`, BLUPs, and PEVs.
#[derive(Debug, Clone)]
pub struct RandomTermFit {
    /// Term name.
    pub name: String,
    /// Number of unique levels in this term.
    pub num_levels: usize,
    /// Columns per level (`d_g`).
    pub dim: usize,
    /// Covariance structure used.
    pub cov_type: CovType,
    /// Estimated `d_g x d_g` covariance matrix `G_g` (already scaled by `sigma_e^2` when profiled).
    pub g_matrix: DenseMatrix,
    /// Conditional EBLUP vector of length `num_levels * d_g` (`level * d_g + col`).
    pub blups: Vec<f64>,
    /// Conditional prediction error variances `Var(u_i | y, beta_hat)` of length `num_levels * d_g`.
    pub cond_pev: Vec<f64>,
    /// Unconditional Henderson MME prediction error variances `Var(u_i - u_hat_i)` of length `num_levels * d_g`.
    pub uncond_pev: Vec<f64>,
}

/// Fitted Linear Mixed Model result.
#[derive(Debug, Clone)]
pub struct LmmFit {
    /// Original model specification.
    pub spec: LmmSpec,
    /// Fixed-effect estimates `beta_hat` (`p`).
    pub beta: Vec<f64>,
    /// Unadjusted covariance matrix `Phi = (X^T V^{-1} X)^{-1}` (`p x p`).
    pub phi: DenseMatrix,
    /// Profiled or estimated residual variance `sigma_e^2` (1.0 when absorbed into heteroskedastic R-side).
    pub sigma2_resid: f64,
    /// Interpreted variance/correlation parameters `(name, value)`.
    pub cov_params: Vec<(String, f64)>,
    /// G-side fitted random-effect terms (BLUPs, PEVs, `G_g` matrices).
    pub random_terms: Vec<RandomTermFit>,
    /// Estimated R-side covariance parameter vector (in `CovType` parameterization), empty if no `r_side`.
    pub r_theta: Vec<f64>,
    /// Number of variance-covariance parameters estimated.
    pub num_cov_params: usize,
    /// Conditional fitted values `X beta + Z u_hat` (`N`).
    pub fitted_conditional: Vec<f64>,
    /// Marginal fitted values `X beta` (`N`).
    pub fitted_marginal: Vec<f64>,
    /// Log-likelihood (`REML` or `ML`).
    pub log_lik: f64,
    /// `-2 * log_lik`.
    pub neg2_log_lik: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Corrected AIC.
    pub aicc: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Nonzeros in the sparse Cholesky factor `L`.
    pub sparse_nnz_l: usize,
    /// Total random-effect columns `q_u`.
    pub total_re_cols: usize,
    /// Optimizer iterations taken.
    pub iterations: usize,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
}

/// Internal representation of a G-side term with compacted contiguous levels `0..num_levels`.
#[derive(Debug, Clone)]
pub(crate) struct CompactGTerm {
    pub(crate) name: String,
    pub(crate) levels: Vec<usize>,
    pub(crate) num_levels: usize,
    pub(crate) dim: usize,
    pub(crate) offset: usize,
    pub(crate) cov_type: CovType,
    pub(crate) z_raw: DenseMatrix,
    pub(crate) param_count: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct RepBlock {
    pub(crate) obs_indices: Vec<usize>,
    pub(crate) visit_indices: Vec<usize>,
    pub(crate) coords: Option<Vec<Vec<f64>>>,
    pub(crate) pattern_key: Option<Vec<usize>>,
}

#[derive(Debug, Clone)]
pub(crate) struct PatternStats {
    pub(crate) visit_indices: Vec<usize>,
    pub(crate) count: usize,
    pub(crate) sum_yy: Vec<f64>,
    pub(crate) sum_xy: Vec<f64>,
    pub(crate) sum_xx: Vec<f64>,
}

/// Internal sparse Cholesky workspace reused across evaluations and inference.
#[derive(Debug, Clone)]
pub(crate) struct SparseWorkspace {
    pub(crate) n: usize,
    pub(crate) p: usize,
    pub(crate) q_u: usize,
    pub(crate) g_terms: Vec<CompactGTerm>,
    pub(crate) z_csc: SparseCsc,
    pub(crate) chol_pattern: SparseCholPattern,
    pub(crate) rep_cov_type: CovType,
    pub(crate) rep_dim: usize,
    pub(crate) rep_blocks: Vec<RepBlock>,
    pub(crate) pattern_stats: Option<Vec<PatternStats>>,
    pub(crate) profiled_r: bool,
    pub(crate) pure_id_r: bool,
    // Precomputed Gram matrices when `pure_id_r == true`
    pub(crate) ztz_base: Option<SparseCsc>,
    pub(crate) ztx_base: Option<DenseMatrix>,
    pub(crate) zty_base: Option<Vec<f64>>,
    pub(crate) xtx_base: Option<DenseMatrix>,
    pub(crate) xty_base: Option<Vec<f64>>,
    pub(crate) yty_base: f64,
    pub(crate) sum_log_w: f64,
    pub(crate) eff_weights: Vec<f64>,
    pub(crate) num_threads: usize,
}

impl SparseWorkspace {
    pub(crate) fn build(spec: &LmmSpec) -> Result<Self, MixedLmError> {
        let n = spec.y.len();
        let p = spec.x.cols;

        // Compact each G-side term's level IDs to 0..num_levels
        let mut g_terms = Vec::with_capacity(spec.g_terms.len());
        let mut offset = 0usize;
        let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
        for term in &spec.g_terms {
            let mut map: HashMap<usize, usize> = HashMap::new();
            let mut compact_levels = Vec::with_capacity(n);
            for &raw_lvl in &term.levels {
                let next_id = map.len();
                let id = *map.entry(raw_lvl).or_insert(next_id);
                compact_levels.push(id);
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
            for (obs_i, &lev) in compact_levels.iter().enumerate() {
                let row = term.z.row(obs_i);
                let col_base = offset + lev * dim;
                for (c, &val) in row.iter().enumerate() {
                    if val != 0.0 {
                        triplets.push((obs_i, col_base + c, val));
                    }
                }
            }
            g_terms.push(CompactGTerm {
                name: term.name.clone(),
                levels: compact_levels,
                num_levels,
                dim,
                offset,
                cov_type: term.cov_type.clone(),
                z_raw: term.z.clone(),
                param_count,
            });
            offset += num_levels * dim;
        }
        let q_u = offset;
        let z_csc = SparseCsc::from_triplets(n, q_u, &triplets)?;

        let eff_weights = match &spec.weights {
            Some(w) => w.clone(),
            None => vec![1.0; n],
        };
        let sum_log_w: f64 = eff_weights.iter().map(|&w| w.ln()).sum();

        // Repeated-measures blocks
        let (rep_cov_type, rep_dim, rep_blocks) = if let Some(rep) = &spec.r_side {
            let mut by_subj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (i, &s) in rep.subjects.iter().enumerate() {
                by_subj.entry(s).or_default().push(i);
            }
            let use_pat = !matches!(rep.cov_type, CovType::SpPow) || rep.coords.is_none();
            let mut blocks = Vec::with_capacity(by_subj.len());
            for (_, mut obs) in by_subj {
                obs.sort_by_key(|&i| (rep.visit_indices[i], i));
                let vis: Vec<usize> = obs.iter().map(|&i| rep.visit_indices[i]).collect();
                let coords = rep
                    .coords
                    .as_ref()
                    .map(|all_c| obs.iter().map(|&i| all_c[i].clone()).collect());
                let pattern_key = if use_pat { Some(vis.clone()) } else { None };
                blocks.push(RepBlock {
                    obs_indices: obs,
                    visit_indices: vis,
                    coords,
                    pattern_key,
                });
            }
            (rep.cov_type.clone(), rep.dim, blocks)
        } else {
            (CovType::Id, 1, Vec::new())
        };

        let pure_id_r = spec.r_side.is_none() || matches!(rep_cov_type, CovType::Id);
        // Profiled sigma_e^2 works whenever diagonal of R_tilde is constant 1.0 (Id, Cs, Ar1, Toep, SpPow)
        let profiled_r = matches!(
            rep_cov_type,
            CovType::Id | CovType::Cs | CovType::Ar1 | CovType::Toep | CovType::SpPow
        );

        // Build static super-pattern for Lambda^T Z^T R^{-1} Z Lambda + I
        // Two RE blocks (g1, l1) and (g2, l2) interact if they share an observation (always)
        // OR share a repeated-measures subject block (when !pure_id_r).
        let chol_pattern = if q_u == 0 {
            SparseCholPattern::analyze(&SparseCsc::zeros(0, 0), spec.ordering)?
        } else {
            let mut pat_triplets: Vec<(usize, usize, f64)> = Vec::new();
            for i in 0..q_u {
                pat_triplets.push((i, i, 1.0));
            }
            if pure_id_r && g_terms.len() == 1 {
                let d = g_terms[0].dim;
                if d > 1 {
                    for base in (0..q_u).step_by(d) {
                        add_block_clique_triplets(&[(base, d)], &mut pat_triplets);
                    }
                }
            } else if pure_id_r {
                let mut active_blocks = Vec::with_capacity(g_terms.len());
                for obs_i in 0..n {
                    active_blocks.clear();
                    for t in &g_terms {
                        let base = t.offset + t.levels[obs_i] * t.dim;
                        active_blocks.push((base, t.dim));
                    }
                    add_block_clique_triplets(&active_blocks, &mut pat_triplets);
                }
            } else {
                for blk in &rep_blocks {
                    let mut active_blocks: Vec<(usize, usize)> = Vec::new();
                    for &obs_i in &blk.obs_indices {
                        for t in &g_terms {
                            let base = t.offset + t.levels[obs_i] * t.dim;
                            active_blocks.push((base, t.dim));
                        }
                    }
                    active_blocks.sort_unstable();
                    active_blocks.dedup();
                    add_block_clique_triplets(&active_blocks, &mut pat_triplets);
                }
            }
            let pat_sym = SparseCsc::from_triplets(q_u, q_u, &pat_triplets)?;
            SparseCholPattern::analyze(&pat_sym, spec.ordering)?
        };

        let (ztz_base, ztx_base, zty_base, xtx_base, xty_base, yty_base) = if pure_id_r {
            let ztz = z_csc.weighted_gram(Some(&eff_weights))?;
            let mut wx = DenseMatrix::zeros(n, p);
            let mut wy = vec![0.0; n];
            for i in 0..n {
                let wi = eff_weights[i];
                wy[i] = wi * spec.y[i];
                let x_row = spec.x.row(i);
                let wx_row = wx.row_mut(i);
                for j in 0..p {
                    wx_row[j] = wi * x_row[j];
                }
            }
            let ztx = z_csc.transpose_mul_dense(&wx)?;
            let zty = z_csc.transpose_matvec(&wy)?;
            let xtx = spec.x.transpose_mul(&wx)?;
            let xty = spec.x.transpose_matvec(&wy)?;
            let yty = dot(&spec.y, &wy);
            (Some(ztz), Some(ztx), Some(zty), Some(xtx), Some(xty), yty)
        } else {
            (None, None, None, None, None, 0.0)
        };

        let pattern_stats = if !pure_id_r
            && q_u == 0
            && spec.weights.is_none()
            && rep_blocks.iter().all(|b| b.pattern_key.is_some())
        {
            let mut groups: BTreeMap<Vec<usize>, Vec<&RepBlock>> = BTreeMap::new();
            for blk in &rep_blocks {
                if let Some(ref key) = blk.pattern_key {
                    groups.entry(key.clone()).or_default().push(blk);
                }
            }
            let mut stats = Vec::with_capacity(groups.len());
            for (vis, blks) in groups {
                let m = vis.len();
                let mut sum_yy = vec![0.0; m * m];
                let mut sum_xy = vec![0.0; m * m * p];
                let mut sum_xx = vec![0.0; m * m * p * p];
                for blk in &blks {
                    for (a, &oa) in blk.obs_indices.iter().enumerate() {
                        let ya = spec.y[oa];
                        let xa = spec.x.row(oa);
                        for (b, &ob) in blk.obs_indices.iter().enumerate() {
                            let yb = spec.y[ob];
                            let xb = spec.x.row(ob);
                            sum_yy[a * m + b] += ya * yb;
                            let xy_off = (a * m + b) * p;
                            let xx_base = (a * m + b) * p * p;
                            for j in 0..p {
                                sum_xy[xy_off + j] += ya * xb[j];
                                let xaj = xa[j];
                                let row_xx = xx_base + j * p;
                                for k in 0..p {
                                    sum_xx[row_xx + k] += xaj * xb[k];
                                }
                            }
                        }
                    }
                }
                stats.push(PatternStats {
                    visit_indices: vis,
                    count: blks.len(),
                    sum_yy,
                    sum_xy,
                    sum_xx,
                });
            }
            Some(stats)
        } else {
            None
        };

        let num_threads = if spec.num_threads == 0 {
            std::thread::available_parallelism()
                .map(|c| c.get().min(8))
                .unwrap_or(1)
        } else {
            spec.num_threads
        };

        Ok(Self {
            n,
            p,
            q_u,
            g_terms,
            z_csc,
            chol_pattern,
            rep_cov_type,
            rep_dim,
            rep_blocks,
            pattern_stats,
            profiled_r,
            pure_id_r,
            ztz_base,
            ztx_base,
            zty_base,
            xtx_base,
            xty_base,
            yty_base,
            sum_log_w,
            eff_weights,
            num_threads,
        })
    }

    /// Maps each column `0..q_u` to `(term_idx, local_col)`.
    fn col_to_term_info(&self) -> Vec<(usize, usize)> {
        let mut info = Vec::with_capacity(self.q_u);
        for (g_idx, term) in self.g_terms.iter().enumerate() {
            for _ in 0..term.num_levels {
                for c in 0..term.dim {
                    info.push((g_idx, c));
                }
            }
        }
        info
    }

    /// Builds `Lambda_g` (`d_g x d_g` lower triangular) for each G-side term from parameter vector `theta_g`.
    /// When `theta_g` uses Cholesky entries directly (`diag >= 0`), `G_g = Lambda_g * Lambda_g^T`.
    fn unpack_lambda_blocks(&self, theta_g: &[f64]) -> Vec<DenseMatrix> {
        let mut blocks = Vec::with_capacity(self.g_terms.len());
        let mut pos = 0usize;
        for term in &self.g_terms {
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

    /// Total number of G-side parameters in `theta_g`.
    pub(crate) fn num_g_params(&self) -> usize {
        self.g_terms.iter().map(|t| t.param_count).sum()
    }

    /// Number of R-side correlation/variance parameters optimized (excluding profiled `sigma_e^2` if `profiled_r`).
    pub(crate) fn num_r_opt_params(&self) -> Result<usize, MixedLmError> {
        if self.pure_id_r {
            return Ok(0);
        }
        let full_q = self.rep_cov_type.num_params(self.rep_dim)?;
        if self.profiled_r {
            Ok(full_q.saturating_sub(1))
        } else {
            Ok(full_q)
        }
    }

    /// Expands `r_opt` into the full `CovType` parameter vector (prepending `theta[0] = 0.0` so `sigma^2 = 1.0` when `profiled_r`).
    pub(crate) fn expand_r_theta(&self, r_opt: &[f64]) -> Vec<f64> {
        if self.pure_id_r {
            return vec![0.0];
        }
        if self.profiled_r {
            let mut full = Vec::with_capacity(r_opt.len() + 1);
            full.push(0.0); // log(1.0) = 0 -> residual scale = 1.0
            full.extend_from_slice(r_opt);
            full
        } else {
            r_opt.to_vec()
        }
    }
}

fn add_block_clique_triplets(blocks: &[(usize, usize)], triplets: &mut Vec<(usize, usize, f64)>) {
    for (idx_a, &(base_a, dim_a)) in blocks.iter().enumerate() {
        for &(base_b, dim_b) in &blocks[idx_a..] {
            for r in 0..dim_a {
                for c in 0..dim_b {
                    let row = base_a + r;
                    let col = base_b + c;
                    if row != col {
                        triplets.push((row, col, 1.0));
                        triplets.push((col, row, 1.0));
                    }
                }
            }
        }
    }
}

/// Evaluation state returned by sparse Cholesky deviance computation.
struct DevianceEval<'a> {
    neg2_ll: f64,
    sigma2_resid: f64,
    beta: Vec<f64>,
    phi: DenseMatrix,
    c_y: Vec<f64>,
    c_x: DenseMatrix,
    chol: SparseCholFactor<'a>,
    lambda_blocks: Vec<DenseMatrix>,
    r_full_theta: Vec<f64>,
}

impl SparseWorkspace {
    /// Computes `Lambda^T * v` where `v` has length `q_u`.
    fn apply_lambda_t_vec(&self, lam_blocks: &[DenseMatrix], v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.q_u];
        for (term, lam) in self.g_terms.iter().zip(lam_blocks.iter()) {
            let d = term.dim;
            for lev in 0..term.num_levels {
                let off = term.offset + lev * d;
                for c in 0..d {
                    let mut sum = 0.0;
                    for r in c..d {
                        sum += lam.get(r, c) * v[off + r];
                    }
                    out[off + c] = sum;
                }
            }
        }
        out
    }

    /// Computes `Lambda * v` where `v` has length `q_u`.
    fn apply_lambda_vec(&self, lam_blocks: &[DenseMatrix], v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.q_u];
        for (term, lam) in self.g_terms.iter().zip(lam_blocks.iter()) {
            let d = term.dim;
            for lev in 0..term.num_levels {
                let off = term.offset + lev * d;
                for r in 0..d {
                    let mut sum = 0.0;
                    for c in 0..=r {
                        sum += lam.get(r, c) * v[off + c];
                    }
                    out[off + r] = sum;
                }
            }
        }
        out
    }

    /// Computes `Lambda^T * M` where `M` is `q_u x p`.
    fn apply_lambda_t_mat(&self, lam_blocks: &[DenseMatrix], m: &DenseMatrix) -> DenseMatrix {
        let p = m.cols;
        let mut out = DenseMatrix::zeros(self.q_u, p);
        for (term, lam) in self.g_terms.iter().zip(lam_blocks.iter()) {
            let d = term.dim;
            for lev in 0..term.num_levels {
                let off = term.offset + lev * d;
                for c in 0..d {
                    let out_row = out.row_mut(off + c);
                    for r in c..d {
                        let lrc = lam.get(r, c);
                        if lrc == 0.0 {
                            continue;
                        }
                        let m_row = m.row(off + r);
                        for j in 0..p {
                            out_row[j] += lrc * m_row[j];
                        }
                    }
                }
            }
        }
        out
    }

    /// Computes `Lambda^T * S * Lambda + I` as a sparse CSC matrix matching `chol_pattern`.
    fn form_lambda_s_lambda_plus_i(
        &self,
        lam_blocks: &[DenseMatrix],
        s_sym: &SparseCsc,
    ) -> Result<SparseCsc, MixedLmError> {
        let q = self.q_u;
        if q == 0 {
            return Ok(SparseCsc::zeros(0, 0));
        }
        // Group s_sym entries by block-row and block-col, or compute column-by-column:
        // Since Lambda is block-diagonal with small d_g x d_g blocks:
        // Step 1: Compute A = S * Lambda (column block j multiplied by Lambda_{term(j)}).
        // Step 2: Compute M = Lambda^T * A + I (row block i multiplied by Lambda_{term(i)}^T).
        let col_info = self.col_to_term_info();

        // Step 1: A = S * Lambda
        let mut a_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); q];
        let mut work = vec![0.0; q];
        let mut mark = vec![usize::MAX; q];
        let mut active = Vec::new();
        let mut mark_id = 0usize;

        for (term, lam) in self.g_terms.iter().zip(lam_blocks.iter()) {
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
                    let dst = &mut a_cols[col_j];
                    for &row_i in &active {
                        if work[row_i] != 0.0 {
                            dst.push((row_i, work[row_i]));
                        }
                        work[row_i] = 0.0;
                    }
                }
            }
        }

        // Step 2: M[:, j] = Lambda^T * A[:, j] + e_j
        // Since Lambda^T transforms each row block `(base_i, d_i)` independently:
        let mut m_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); q];
        for j in 0..q {
            mark_id += 1;
            active.clear();
            // Add identity e_j
            mark[j] = mark_id;
            work[j] = 1.0;
            active.push(j);

            for &(row_i, a_ij) in &a_cols[j] {
                let (g_idx, local_r) = col_info[row_i];
                let term = &self.g_terms[g_idx];
                let lam = &lam_blocks[g_idx];
                let d = term.dim;
                let base_i = row_i - local_r;
                // (Lambda^T)_{c, r} = Lambda_{r, c} for c <= r
                for c in 0..=local_r {
                    let lrc = lam.get(local_r, c);
                    if lrc == 0.0 {
                        continue;
                    }
                    let out_r = base_i + c;
                    if out_r >= j {
                        // We only need lower triangle + diagonal or full sym; store full sym for SparseCsc
                    }
                    if mark[out_r] != mark_id {
                        mark[out_r] = mark_id;
                        work[out_r] = lrc * a_ij;
                        active.push(out_r);
                    } else {
                        work[out_r] += lrc * a_ij;
                    }
                    let _ = d;
                }
            }
            let dst = &mut m_cols[j];
            for &out_r in &active {
                if work[out_r] != 0.0 || out_r == j {
                    dst.push((out_r, work[out_r]));
                }
                work[out_r] = 0.0;
            }
        }
        SparseCsc::from_cols(q, m_cols)
    }

    /// Evaluates `-2 * log_lik` (and full state) for `(theta_g, r_opt)`.
    fn eval_deviance<'a>(
        &'a self,
        spec: &LmmSpec,
        theta_g: &[f64],
        r_opt: &[f64],
    ) -> Result<DevianceEval<'a>, MixedLmError> {
        let lam_blocks = self.unpack_lambda_blocks(theta_g);
        let r_full_theta = self.expand_r_theta(r_opt);

        // Step 1: Obtain Z^T R^{-1} Z, Z^T R^{-1} X, Z^T R^{-1} y, X^T R^{-1} X, X^T R^{-1} y, y^T R^{-1} y, log|R|
        let (zt_rinv_z, zt_rinv_x, zt_rinv_y, xt_rinv_x, xt_rinv_y, yt_rinv_y, logdet_r) =
            if self.pure_id_r {
                let ztz = self
                    .ztz_base
                    .as_ref()
                    .ok_or_else(|| MixedLmError::NumericalError("missing ztz_base".to_string()))?;
                let ztx = self
                    .ztx_base
                    .as_ref()
                    .ok_or_else(|| MixedLmError::NumericalError("missing ztx_base".to_string()))?;
                let zty = self
                    .zty_base
                    .as_ref()
                    .ok_or_else(|| MixedLmError::NumericalError("missing zty_base".to_string()))?;
                let xtx = self
                    .xtx_base
                    .as_ref()
                    .ok_or_else(|| MixedLmError::NumericalError("missing xtx_base".to_string()))?;
                let xty = self
                    .xty_base
                    .as_ref()
                    .ok_or_else(|| MixedLmError::NumericalError("missing xty_base".to_string()))?;
                (
                    ztz.clone(),
                    ztx.clone(),
                    zty.clone(),
                    xtx.clone(),
                    xty.clone(),
                    self.yty_base,
                    -self.sum_log_w,
                )
            } else if let Some(ref pstats) = self.pattern_stats {
                let (xtx, xty, yty, logdet) = self.eval_pattern_grams(pstats, &r_full_theta)?;
                (
                    SparseCsc::zeros(0, 0),
                    DenseMatrix::zeros(0, self.p),
                    Vec::new(),
                    xtx,
                    xty,
                    yty,
                    logdet,
                )
            } else {
                self.compute_r_side_grams(spec, &r_full_theta)?
            };

        // Step 2: Sparse Cholesky of M = Lambda^T (Z^T R^{-1} Z) Lambda + I
        let m_sym = self.form_lambda_s_lambda_plus_i(&lam_blocks, &zt_rinv_z)?;
        let chol = self.chol_pattern.factorize(&m_sym)?;
        let half_ld_l = chol.half_log_det();

        let (c_y, c_x) = if self.q_u == 0 {
            (Vec::new(), DenseMatrix::zeros(0, self.p))
        } else {
            let lam_zty = self.apply_lambda_t_vec(&lam_blocks, &zt_rinv_y);
            let lam_ztx = self.apply_lambda_t_mat(&lam_blocks, &zt_rinv_x);
            let cy = chol.forward_solve_permuted(&lam_zty)?;
            let cx = chol.forward_solve_dense(&lam_ztx)?;
            (cy, cx)
        };

        // Step 3: X^T V^{-1} X = X^T R^{-1} X - C_X^T C_X
        let mut xvx = xt_rinv_x;
        let mut xvy = xt_rinv_y;
        let mut yvy = yt_rinv_y;
        if self.q_u > 0 {
            let ctc = c_x.transpose_mul(&c_x)?;
            for (d, &s) in xvx.data.iter_mut().zip(ctc.data.iter()) {
                *d -= s;
            }
            let ct_cy = c_x.transpose_matvec(&c_y)?;
            for (d, &s) in xvy.iter_mut().zip(ct_cy.iter()) {
                *d -= s;
            }
            yvy -= dot(&c_y, &c_y);
        }

        let rxx_lower = xvx.cholesky()?;
        let beta = DenseMatrix::chol_solve_vec(&rxx_lower, &xvy)?;
        let phi = {
            let eye = DenseMatrix::identity(self.p);
            DenseMatrix::chol_solve_mat(&rxx_lower, &eye)?
        };

        let r_vinv_r = (yvy - dot(&beta, &xvy)).max(0.0);
        let mut ld_rxx_half = 0.0;
        for i in 0..self.p {
            ld_rxx_half += rxx_lower.get(i, i).ln();
        }

        let n_f = self.n as f64;
        let df_reml = (self.n.saturating_sub(self.p)).max(1) as f64;
        let two_pi = 2.0 * std::f64::consts::PI;

        let (neg2_ll, sigma2_resid) = if self.profiled_r {
            let denom = match spec.method {
                EstimationMethod::Ml => n_f,
                EstimationMethod::Reml => df_reml,
            };
            let sigma2 = r_vinv_r / denom;
            if !sigma2.is_finite() || sigma2 <= 0. {
                return Err(MixedLmError::NumericalError(
                    "degenerate profiled variance".into(),
                ));
            }
            let n2ll = match spec.method {
                EstimationMethod::Ml => {
                    n_f * (two_pi * sigma2).ln() + n_f + logdet_r + 2.0 * half_ld_l
                }
                EstimationMethod::Reml => {
                    df_reml * (two_pi * sigma2).ln()
                        + df_reml
                        + logdet_r
                        + 2.0 * half_ld_l
                        + 2.0 * ld_rxx_half
                }
            };
            (n2ll, sigma2)
        } else {
            let n2ll = match spec.method {
                EstimationMethod::Ml => n_f * two_pi.ln() + logdet_r + 2.0 * half_ld_l + r_vinv_r,
                EstimationMethod::Reml => {
                    df_reml * two_pi.ln()
                        + logdet_r
                        + 2.0 * half_ld_l
                        + 2.0 * ld_rxx_half
                        + r_vinv_r
                }
            };
            (n2ll, 1.0)
        };

        Ok(DevianceEval {
            neg2_ll,
            sigma2_resid,
            beta,
            phi,
            c_y,
            c_x,
            chol,
            lambda_blocks: lam_blocks,
            r_full_theta,
        })
    }

    /// Computes `(Z^T R^{-1} Z, Z^T R^{-1} X, Z^T R^{-1} y, X^T R^{-1} X, X^T R^{-1} y, y^T R^{-1} y, log|R|)`
    /// for block-diagonal repeated-measures `R_b` (caching Cholesky `L_R^{(b)}` by missingness pattern).
    #[allow(clippy::type_complexity)]
    fn compute_r_side_grams(
        &self,
        spec: &LmmSpec,
        r_theta: &[f64],
    ) -> Result<
        (
            SparseCsc,
            DenseMatrix,
            Vec<f64>,
            DenseMatrix,
            Vec<f64>,
            f64,
            f64,
        ),
        MixedLmError,
    > {
        let mut pat_cache: HashMap<Vec<usize>, (DenseMatrix, f64)> = HashMap::new();
        for blk in &self.rep_blocks {
            if let Some(key) = &blk.pattern_key {
                if !pat_cache.contains_key(key) {
                    let r_b =
                        self.rep_cov_type
                            .build_submatrix(self.rep_dim, r_theta, key, None)?;
                    let l_b = r_b.cholesky()?;
                    let mut ld = 0.0;
                    for i in 0..l_b.rows {
                        ld += 2.0 * l_b.get(i, i).ln();
                    }
                    pat_cache.insert(key.clone(), (l_b, ld));
                }
            }
        }

        struct BlockContrib {
            xtx: DenseMatrix,
            xty: Vec<f64>,
            yty: f64,
            logdet: f64,
            ztx_rows: Vec<(usize, Vec<f64>)>,
            zty_rows: Vec<(usize, f64)>,
            ztz_triplets: Vec<(usize, usize, f64)>,
        }

        let eval_blocks = |slice: &[RepBlock]| -> Result<BlockContrib, MixedLmError> {
            let mut xtx = DenseMatrix::zeros(self.p, self.p);
            let mut xty = vec![0.0; self.p];
            let mut yty = 0.0;
            let mut logdet = 0.0;
            let mut ztx_rows: Vec<(usize, Vec<f64>)> = Vec::new();
            let mut zty_rows: Vec<(usize, f64)> = Vec::new();
            let mut ztz_triplets: Vec<(usize, usize, f64)> = Vec::new();

            for blk in slice {
                let m = blk.obs_indices.len();
                let (l_b, ld_b) = if let Some(key) = &blk.pattern_key {
                    let (lb, ld) = pat_cache.get(key).ok_or_else(|| {
                        MixedLmError::NumericalError("pattern cache miss".to_string())
                    })?;
                    (lb.clone(), *ld)
                } else {
                    let r_b = self.rep_cov_type.build_submatrix(
                        self.rep_dim,
                        r_theta,
                        &blk.visit_indices,
                        blk.coords.as_deref(),
                    )?;
                    let lb = r_b.cholesky()?;
                    let mut ld = 0.0;
                    for i in 0..lb.rows {
                        ld += 2.0 * lb.get(i, i).ln();
                    }
                    (lb, ld)
                };
                logdet += ld_b;

                // Apply observation weights w_i if present: R_eff = D^{-1/2} R_b D^{-1/2} => L_eff = D^{-1/2} L_b
                let mut l_eff = l_b;
                for (loc_i, &obs_i) in blk.obs_indices.iter().enumerate() {
                    let wi = self.eff_weights[obs_i];
                    if wi != 1.0 {
                        let inv_sqrt_w = 1.0 / wi.sqrt();
                        logdet -= wi.ln();
                        let row = l_eff.row_mut(loc_i);
                        for v in row.iter_mut().take(loc_i + 1) {
                            *v *= inv_sqrt_w;
                        }
                    }
                }

                // Whiten [X_b, y_b] -> L_eff^{-1} X_b, L_eff^{-1} y_b
                let mut x_b = DenseMatrix::zeros(m, self.p);
                let mut y_b = vec![0.0; m];
                for (loc_i, &obs_i) in blk.obs_indices.iter().enumerate() {
                    x_b.row_mut(loc_i).copy_from_slice(spec.x.row(obs_i));
                    y_b[loc_i] = spec.y[obs_i];
                }
                let wx_b = DenseMatrix::forward_solve_mat(&l_eff, &x_b)?;
                let wy_b = DenseMatrix::forward_solve_vec(&l_eff, &y_b)?;

                yty += dot(&wy_b, &wy_b);
                for (r, &yr) in wy_b.iter().enumerate().take(m) {
                    let xr = wx_b.row(r);
                    for i in 0..self.p {
                        xty[i] += xr[i] * yr;
                        for j in 0..self.p {
                            xtx.add_assign(i, j, xr[i] * xr[j]);
                        }
                    }
                }

                // Whiten active Z columns for this block
                if self.q_u > 0 {
                    let mut col_map: HashMap<usize, usize> = HashMap::new();
                    let mut local_cols: Vec<usize> = Vec::new();
                    for &obs_i in &blk.obs_indices {
                        for t in &self.g_terms {
                            let base = t.offset + t.levels[obs_i] * t.dim;
                            for c in 0..t.dim {
                                let gcol = base + c;
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    col_map.entry(gcol)
                                {
                                    e.insert(local_cols.len());
                                    local_cols.push(gcol);
                                }
                            }
                        }
                    }
                    let k_loc = local_cols.len();
                    let mut z_loc = DenseMatrix::zeros(m, k_loc);
                    for (loc_i, &obs_i) in blk.obs_indices.iter().enumerate() {
                        for t in &self.g_terms {
                            let base = t.offset + t.levels[obs_i] * t.dim;
                            let zrow = t.z_raw.row(obs_i);
                            for (c, &zv) in zrow.iter().enumerate().take(t.dim) {
                                let gcol = base + c;
                                if let Some(&lcol) = col_map.get(&gcol) {
                                    z_loc.set(loc_i, lcol, zv);
                                }
                            }
                        }
                    }
                    let wz_loc = DenseMatrix::forward_solve_mat(&l_eff, &z_loc)?;
                    for (lcol, &gcol) in local_cols.iter().enumerate() {
                        let mut zty_val = 0.0;
                        let mut ztx_row = vec![0.0; self.p];
                        for (r, &wy_r) in wy_b.iter().enumerate().take(m) {
                            let wz_rl = wz_loc.get(r, lcol);
                            zty_val += wz_rl * wy_r;
                            let xr = wx_b.row(r);
                            for j in 0..self.p {
                                ztx_row[j] += wz_rl * xr[j];
                            }
                        }
                        zty_rows.push((gcol, zty_val));
                        ztx_rows.push((gcol, ztx_row));

                        for (lcol2, &gcol2) in local_cols.iter().enumerate() {
                            let mut s = 0.0;
                            for r in 0..m {
                                s += wz_loc.get(r, lcol) * wz_loc.get(r, lcol2);
                            }
                            if s != 0.0 {
                                ztz_triplets.push((gcol, gcol2, s));
                            }
                        }
                    }
                }
            }

            Ok(BlockContrib {
                xtx,
                xty,
                yty,
                logdet,
                ztx_rows,
                zty_rows,
                ztz_triplets,
            })
        };

        let parts: Vec<BlockContrib> = if self.num_threads > 1 && self.rep_blocks.len() >= 128 {
            let chunk_size = self.rep_blocks.len().div_ceil(self.num_threads);
            let mut results = Vec::new();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in self.rep_blocks.chunks(chunk_size) {
                    handles.push(s.spawn(move || eval_blocks(chunk)));
                }
                for h in handles {
                    match h.join() {
                        Ok(res) => results.push(res),
                        Err(_) => results.push(Err(MixedLmError::NumericalError(
                            "worker thread panicked".to_string(),
                        ))),
                    }
                }
            });
            let mut ok_parts = Vec::with_capacity(results.len());
            for r in results {
                ok_parts.push(r?);
            }
            ok_parts
        } else {
            vec![eval_blocks(&self.rep_blocks)?]
        };

        let mut xtx = DenseMatrix::zeros(self.p, self.p);
        let mut xty = vec![0.0; self.p];
        let mut yty = 0.0;
        let mut logdet = 0.0;
        let mut ztx = DenseMatrix::zeros(self.q_u, self.p);
        let mut zty = vec![0.0; self.q_u];
        let mut ztz_triplets = Vec::new();

        for part in parts {
            for (d, &s) in xtx.data.iter_mut().zip(part.xtx.data.iter()) {
                *d += s;
            }
            for (d, &s) in xty.iter_mut().zip(part.xty.iter()) {
                *d += s;
            }
            yty += part.yty;
            logdet += part.logdet;
            for (gcol, row_vals) in part.ztx_rows {
                let dst = ztx.row_mut(gcol);
                for j in 0..self.p {
                    dst[j] += row_vals[j];
                }
            }
            for (gcol, v) in part.zty_rows {
                zty[gcol] += v;
            }
            ztz_triplets.extend(part.ztz_triplets);
        }

        let ztz = SparseCsc::from_triplets(self.q_u, self.q_u, &ztz_triplets)?;
        Ok((ztz, ztx, zty, xtx, xty, yty, logdet))
    }

    fn eval_pattern_grams(
        &self,
        pstats: &[PatternStats],
        r_theta: &[f64],
    ) -> Result<(DenseMatrix, Vec<f64>, f64, f64), MixedLmError> {
        let p = self.p;
        let mut xtx = DenseMatrix::zeros(p, p);
        let mut xty = vec![0.0; p];
        let mut yty = 0.0;
        let mut logdet = 0.0;

        for ps in pstats {
            let m = ps.visit_indices.len();
            let r_b = self.rep_cov_type.build_submatrix(
                self.rep_dim,
                r_theta,
                &ps.visit_indices,
                None,
            )?;
            let (r_inv, ld_b) = r_b.spd_inv_logdet()?;
            logdet += (ps.count as f64) * ld_b;

            for a in 0..m {
                for b in 0..m {
                    let r_ab = r_inv.get(a, b);
                    if r_ab == 0.0 {
                        continue;
                    }
                    yty += r_ab * ps.sum_yy[a * m + b];
                    let xy_off = (a * m + b) * p;
                    let xx_base = (a * m + b) * p * p;
                    for (j, xty_j) in xty.iter_mut().enumerate().take(p) {
                        *xty_j += r_ab * ps.sum_xy[xy_off + j];
                        let row_xx = xx_base + j * p;
                        for k in 0..p {
                            xtx.add_assign(j, k, r_ab * ps.sum_xx[row_xx + k]);
                        }
                    }
                }
            }
        }
        Ok((xtx, xty, yty, logdet))
    }

    /// Evaluates `-2 * log_lik` and exact analytical gradient w.r.t. `r_opt` using pattern sufficient stats.
    fn eval_pattern_deviance_and_grad(
        &self,
        spec: &LmmSpec,
        pstats: &[PatternStats],
        r_opt: &[f64],
    ) -> Result<(f64, Vec<f64>), MixedLmError> {
        let p = self.p;
        let r_full_theta = self.expand_r_theta(r_opt);
        let q_full = r_full_theta.len();

        let mut xvx = DenseMatrix::zeros(p, p);
        let mut xvy = vec![0.0; p];
        let mut yvy = 0.0;
        let mut logdet_r = 0.0;

        struct PatCache<'s> {
            ps: &'s PatternStats,
            r_inv: DenseMatrix,
            d1_list: Vec<DenseMatrix>,
        }
        let mut cache = Vec::with_capacity(pstats.len());
        for ps in pstats {
            let m = ps.visit_indices.len();
            let r_b = self.rep_cov_type.build_submatrix(
                self.rep_dim,
                &r_full_theta,
                &ps.visit_indices,
                None,
            )?;
            let (r_inv, ld_b) = r_b.spd_inv_logdet()?;
            logdet_r += (ps.count as f64) * ld_b;

            for a in 0..m {
                for b in 0..m {
                    let r_ab = r_inv.get(a, b);
                    if r_ab == 0.0 {
                        continue;
                    }
                    yvy += r_ab * ps.sum_yy[a * m + b];
                    let xy_off = (a * m + b) * p;
                    let xx_base = (a * m + b) * p * p;
                    for (j, xvy_j) in xvy.iter_mut().enumerate().take(p) {
                        *xvy_j += r_ab * ps.sum_xy[xy_off + j];
                        let row_xx = xx_base + j * p;
                        for k in 0..p {
                            xvx.add_assign(j, k, r_ab * ps.sum_xx[row_xx + k]);
                        }
                    }
                }
            }
            let d1_list = self.rep_cov_type.deriv1_submatrix(
                self.rep_dim,
                &r_full_theta,
                &ps.visit_indices,
                None,
            )?;
            cache.push(PatCache { ps, r_inv, d1_list });
        }

        let rxx = xvx.cholesky()?;
        let beta = DenseMatrix::chol_solve_vec(&rxx, &xvy)?;
        let phi = DenseMatrix::chol_solve_mat(&rxx, &DenseMatrix::identity(p))?;
        let r_vinv_r = (yvy - dot(&beta, &xvy)).max(0.0);
        let mut ld_rxx_half = 0.0;
        for i in 0..p {
            ld_rxx_half += rxx.get(i, i).ln();
        }

        let n_f = self.n as f64;
        let df_reml = (self.n.saturating_sub(p)).max(1) as f64;
        let two_pi = 2.0 * std::f64::consts::PI;

        let (neg2_ll, sigma2) = if self.profiled_r {
            let denom = match spec.method {
                EstimationMethod::Ml => n_f,
                EstimationMethod::Reml => df_reml,
            };
            let s2 = r_vinv_r / denom;
            if !s2.is_finite() || s2 <= 0. {
                return Err(MixedLmError::NumericalError(
                    "degenerate profiled variance".into(),
                ));
            }
            let n2ll = match spec.method {
                EstimationMethod::Ml => n_f * (two_pi * s2).ln() + n_f + logdet_r,
                EstimationMethod::Reml => {
                    df_reml * (two_pi * s2).ln() + df_reml + logdet_r + 2.0 * ld_rxx_half
                }
            };
            (n2ll, s2)
        } else {
            let n2ll = match spec.method {
                EstimationMethod::Ml => n_f * two_pi.ln() + logdet_r + r_vinv_r,
                EstimationMethod::Reml => {
                    df_reml * two_pi.ln() + logdet_r + 2.0 * ld_rxx_half + r_vinv_r
                }
            };
            (n2ll, 1.0)
        };

        let start_k = usize::from(self.profiled_r);
        let mut grad = vec![0.0; r_opt.len()];
        let is_reml = matches!(spec.method, EstimationMethod::Reml);
        let inv_s2 = 1.0 / sigma2;

        for (g_idx, k) in (start_k..q_full).enumerate() {
            let mut tr_term = 0.0;
            let mut ycy = 0.0;
            let mut xcy = vec![0.0; p];
            let mut xcx = DenseMatrix::zeros(p, p);

            for pc in &cache {
                let m = pc.ps.visit_indices.len();
                let d1 = &pc.d1_list[k];
                tr_term += (pc.ps.count as f64) * pc.r_inv.trace_product(d1)?;
                let c_mat = pc.r_inv.matmul(d1)?.matmul(&pc.r_inv)?;
                for a in 0..m {
                    for b in 0..m {
                        let c_ab = c_mat.get(a, b);
                        if c_ab == 0.0 {
                            continue;
                        }
                        ycy += c_ab * pc.ps.sum_yy[a * m + b];
                        let xy_off = (a * m + b) * p;
                        let xx_base = (a * m + b) * p * p;
                        for (j, xcy_j) in xcy.iter_mut().enumerate().take(p) {
                            *xcy_j += c_ab * pc.ps.sum_xy[xy_off + j];
                            let row_xx = xx_base + j * p;
                            for col_k in 0..p {
                                xcx.add_assign(j, col_k, c_ab * pc.ps.sum_xx[row_xx + col_k]);
                            }
                        }
                    }
                }
            }
            let rcr = ycy - 2.0 * dot(&beta, &xcy) + dot(&beta, &xcx.matvec(&beta)?);
            let tr_proj = if is_reml {
                phi.trace_product(&xcx)?
            } else {
                0.0
            };
            grad[g_idx] = tr_term - tr_proj - inv_s2 * rcr;
        }
        Ok((neg2_ll, grad))
    }
}

/// Fits a Linear Mixed Model via sparse Cholesky profiled REML or ML and Henderson's MME.
pub fn fit_lmm(spec: &LmmSpec) -> Result<LmmFit, MixedLmError> {
    spec.validate()?;
    let ws = SparseWorkspace::build(spec)?;

    let n_g = ws.num_g_params();
    let n_r = ws.num_r_opt_params()?;
    let dim_opt = n_g + n_r;

    // Initial OLS residual variance for sensible starting values
    let init_var = compute_ols_resid_var(spec);

    let mut x0 = Vec::with_capacity(dim_opt);
    for term in &ws.g_terms {
        let d = term.dim;
        // Relative SD ~ 0.5 when profiled, or ~ (0.3 * init_var).sqrt() when unprofiled
        let sd_init = if ws.profiled_r {
            0.5
        } else {
            (0.3 * init_var).sqrt().max(0.05)
        };
        match term.cov_type {
            CovType::Id => x0.push(sd_init),
            CovType::Diag => {
                for _ in 0..d {
                    x0.push(sd_init);
                }
            }
            CovType::Un => {
                for i in 0..d {
                    for j in 0..=i {
                        x0.push(if i == j { sd_init } else { 0.0 });
                    }
                }
            }
            _ => {}
        }
    }
    if !ws.pure_id_r {
        let full_r0 = ws.rep_cov_type.default_theta(ws.rep_dim, 0.7 * init_var)?;
        if ws.profiled_r {
            x0.extend_from_slice(&full_r0[1..]);
        } else {
            x0.extend_from_slice(&full_r0);
        }
    }

    // Track which indices have lower bound 0.0 (diagonal of G-side Lambda)
    let mut lower_bounds = vec![f64::NEG_INFINITY; dim_opt];
    let mut pos = 0usize;
    for term in &ws.g_terms {
        let d = term.dim;
        match term.cov_type {
            CovType::Id => {
                lower_bounds[pos] = 0.0;
                pos += 1;
            }
            CovType::Diag => {
                for k in 0..d {
                    lower_bounds[pos + k] = 0.0;
                }
                pos += d;
            }
            CovType::Un => {
                let mut k = 0;
                for i in 0..d {
                    for j in 0..=i {
                        if i == j {
                            lower_bounds[pos + k] = 0.0;
                        }
                        k += 1;
                    }
                }
                pos += d * (d + 1) / 2;
            }
            _ => {}
        }
    }

    let balanced = if let [term] = ws.g_terms.as_slice() {
        let width = ws.n / term.num_levels;
        if ws.p == 1
            && term.dim == 1
            && spec.weights.is_none()
            && spec.r_side.is_none()
            && width >= 2
            && ws.n.is_multiple_of(width)
            && spec.x.data.iter().chain(&term.z_raw.data).all(|&v| v == 1.)
            && term
                .levels
                .iter()
                .enumerate()
                .all(|(i, &id)| id == i / width)
        {
            Some(crate::balanced::fit_balanced(&spec.y, width, spec.method)?)
        } else {
            None
        }
    } else {
        None
    };
    let (best_x, total_iters, converged) = if let Some(fit) = balanced {
        (
            vec![(fit.group_variance / fit.residual_variance).sqrt()],
            0,
            true,
        )
    } else if let Some(solution) = intercept_root(&ws, spec) {
        solution
    } else if dim_opt == 0 {
        (Vec::new(), 0, true)
    } else if let Some(ref pstats) = ws.pattern_stats {
        let eval_fg = |x: &[f64]| -> (f64, Vec<f64>) {
            match ws.eval_pattern_deviance_and_grad(spec, pstats, x) {
                Ok((val, g)) if val.is_finite() => (val, g),
                _ => (1e30, vec![0.0; dim_opt]),
            }
        };
        optimize_lbfgs_exact_grad(&eval_fg, &x0, spec.max_iter, spec.tol)
    } else {
        let obj = |x: &[f64]| -> f64 {
            let mut clamped = x.to_vec();
            for (v, &lb) in clamped.iter_mut().zip(lower_bounds.iter()) {
                if *v < lb {
                    *v = lb;
                }
                if !v.is_finite() {
                    return 1e30;
                }
            }
            let tg = &clamped[..n_g];
            let tr = &clamped[n_g..];
            match ws.eval_deviance(spec, tg, tr) {
                Ok(ev) if ev.neg2_ll.is_finite() => ev.neg2_ll,
                _ => 1e30,
            }
        };
        optimize_box_lbfgs_and_nelder(&obj, &x0, &lower_bounds, spec.max_iter, spec.tol)
    };

    let theta_g = &best_x[..n_g];
    let r_opt = &best_x[n_g..];
    let eval = ws.eval_deviance(spec, theta_g, r_opt)?;

    // Build G-side RandomTermFits: BLUPs + conditional & unconditional PEVs
    let random_terms = compute_random_term_fits(&ws, &eval)?;

    // Build conditional & marginal fitted values
    let mut fitted_marginal = vec![0.0; ws.n];
    for (i, fm) in fitted_marginal.iter_mut().enumerate().take(ws.n) {
        *fm = dot(spec.x.row(i), &eval.beta);
    }
    let mut u_all = Vec::with_capacity(ws.q_u);
    for rt in &random_terms {
        u_all.extend_from_slice(&rt.blups);
    }
    let zu = if ws.q_u > 0 {
        ws.z_csc.matvec(&u_all)?
    } else {
        vec![0.0; ws.n]
    };
    let mut fitted_conditional = vec![0.0; ws.n];
    for i in 0..ws.n {
        fitted_conditional[i] = fitted_marginal[i] + zu[i];
    }

    // Interpreted covariance parameters
    let mut cov_params = Vec::new();
    for rt in &random_terms {
        let d = rt.dim;
        if d == 1 {
            cov_params.push((format!("G:{}.var", rt.name), rt.g_matrix.get(0, 0)));
        } else {
            for i in 0..d {
                for j in 0..=i {
                    cov_params.push((
                        format!("G:{}.({},{})", rt.name, i + 1, j + 1),
                        rt.g_matrix.get(i, j),
                    ));
                }
            }
        }
    }
    let mut full_r_theta = eval.r_full_theta.clone();
    if ws.profiled_r {
        full_r_theta[0] = eval.sigma2_resid.ln();
    }
    if ws.pure_id_r {
        cov_params.push(("R:residual.var".to_string(), eval.sigma2_resid));
    } else {
        let r_interp = ws
            .rep_cov_type
            .interpret_params(ws.rep_dim, &full_r_theta, "R:repeated")?;
        cov_params.extend(r_interp);
    }

    let num_cov_params = dim_opt + usize::from(ws.profiled_r);
    let log_lik = -0.5 * eval.neg2_ll;
    let d_params = match spec.method {
        EstimationMethod::Ml => (ws.p + num_cov_params) as f64,
        EstimationMethod::Reml => num_cov_params as f64,
    };
    let n_eff = match spec.method {
        EstimationMethod::Ml => ws.n as f64,
        EstimationMethod::Reml => ws.n.saturating_sub(ws.p).max(1) as f64,
    };
    let aic = eval.neg2_ll + 2.0 * d_params;
    let aicc = if n_eff > d_params + 1.0 {
        aic + 2.0 * d_params * (d_params + 1.0) / (n_eff - d_params - 1.0)
    } else {
        f64::NAN
    };
    let bic_n = if ws.rep_blocks.is_empty() {
        n_eff
    } else {
        (ws.rep_blocks.len() as f64).max(2.0)
    };
    let bic = eval.neg2_ll + d_params * bic_n.ln();

    // Scale Phi by sigma2_resid when profiled!
    let mut phi_scaled = eval.phi;
    if ws.profiled_r {
        for v in &mut phi_scaled.data {
            *v *= eval.sigma2_resid;
        }
    }

    // Scale R theta so `r_theta` always carries full unprofiled residual covariance params
    let r_theta_out = if spec.r_side.is_some() {
        full_r_theta
    } else {
        Vec::new()
    };

    Ok(LmmFit {
        spec: spec.clone(),
        beta: eval.beta,
        phi: phi_scaled,
        sigma2_resid: eval.sigma2_resid,
        cov_params,
        random_terms,
        r_theta: r_theta_out,
        num_cov_params,
        fitted_conditional,
        fitted_marginal,
        log_lik,
        neg2_log_lik: eval.neg2_ll,
        aic,
        aicc,
        bic,
        sparse_nnz_l: ws.chol_pattern.nnz_l(),
        total_re_cols: ws.q_u,
        iterations: total_iters,
        converged,
    })
}

fn compute_random_term_fits(
    ws: &SparseWorkspace,
    eval: &DevianceEval<'_>,
) -> Result<Vec<RandomTermFit>, MixedLmError> {
    let mut out = Vec::with_capacity(ws.g_terms.len());
    if ws.q_u == 0 {
        return Ok(out);
    }

    // Solve u* = L^{-T} (c_y - C_X beta_hat), unpermute
    let mut rhs_perm = eval.c_y.clone();
    for (k, rk) in rhs_perm.iter_mut().enumerate() {
        *rk -= dot(eval.c_x.row(k), &eval.beta);
    }
    let u_star = eval.chol.backward_solve_unpermute(&rhs_perm)?;
    let u_all = ws.apply_lambda_vec(&eval.lambda_blocks, &u_star);

    // Conditional variance: diag of Lambda * (L L^T)^{-1} * Lambda^T * sigma2_resid
    // Exact entries of M^{-1} = (L L^T)^{-1} on pattern(L) via Takahashi's recursion:
    let m_inv_diag = eval.chol.diag_inverse();
    // Note: if d_g > 1 and CovType::Un, off-diagonals within each d_g x d_g block are also in pattern(L)!
    // For full exact d_g x d_g block transformation, let's get full M^{-1} diagonal blocks via solve or Takahashi.
    // Wait: for d_g == 1, diag(Lambda * M^{-1} * Lambda^T) == lambda^2 * m_inv_diag!
    // For d_g > 1, let's compute exact block diagonals from Takahashi or direct column solve when small.
    // Actually, for `Diag` and `Id`, Lambda is diagonal so diag(Lambda * M^{-1} * Lambda^T) == lambda_ii^2 * m_inv_diag[i]!
    // For `Un` with d_g > 1, let's solve the d_g columns per level only when needed or extract from Takahashi!
    // Wait: Takahashi's `diag_inverse` already computes Z_vals on ALL pattern(L) entries, and we can easily
    // expose block extraction, or compute K = Lambda * P^T L^{-T} C_X for unconditional PEV:
    let mut l_inv_t_cx = eval.c_x.clone();
    let n_q = ws.q_u;
    for k in (0..n_q).rev() {
        let start = eval.chol.pattern.l_col_ptr[k];
        let end = eval.chol.pattern.l_col_ptr[k + 1];
        let l_kk = eval.chol.l_vals[start];
        for c in 0..ws.p {
            let mut sum = l_inv_t_cx.get(k, c);
            for idx in (start + 1)..end {
                let r = eval.chol.pattern.l_row_idx[idx];
                sum -= eval.chol.l_vals[idx] * l_inv_t_cx.get(r, c);
            }
            l_inv_t_cx.set(k, c, sum / l_kk);
        }
    }
    let mut m_inv_lam_ztx = DenseMatrix::zeros(n_q, ws.p);
    for (k, &orig) in eval.chol.pattern.perm.iter().enumerate() {
        m_inv_lam_ztx
            .row_mut(orig)
            .copy_from_slice(l_inv_t_cx.row(k));
    }
    let mut k_fixed = DenseMatrix::zeros(n_q, ws.p);
    for (term, lam) in ws.g_terms.iter().zip(eval.lambda_blocks.iter()) {
        let d = term.dim;
        for lev in 0..term.num_levels {
            let off = term.offset + lev * d;
            for r in 0..d {
                let dst = k_fixed.row_mut(off + r);
                for c in 0..=r {
                    let lrc = lam.get(r, c);
                    if lrc == 0.0 {
                        continue;
                    }
                    let src = m_inv_lam_ztx.row(off + c);
                    for j in 0..ws.p {
                        dst[j] += lrc * src[j];
                    }
                }
            }
        }
    }

    let mut phi_scaled = eval.phi.clone();
    let scale = if ws.profiled_r {
        eval.sigma2_resid
    } else {
        1.0
    };
    for v in &mut phi_scaled.data {
        *v *= scale;
    }

    for (term, lam) in ws.g_terms.iter().zip(eval.lambda_blocks.iter()) {
        let d = term.dim;
        let mut g_mat = lam.matmul(&lam.transpose())?;
        for v in &mut g_mat.data {
            *v *= scale;
        }
        let len = term.num_levels * d;
        let blups = u_all[term.offset..term.offset + len].to_vec();
        let mut cond_pev = vec![0.0; len];
        let mut uncond_pev = vec![0.0; len];

        if d == 1 || !matches!(term.cov_type, CovType::Un) {
            for lev in 0..term.num_levels {
                for c in 0..d {
                    let idx = lev * d + c;
                    let gcol = term.offset + idx;
                    let lc = lam.get(c, c);
                    let cpev = scale * lc * lc * m_inv_diag[gcol];
                    let k_row = k_fixed.row(gcol);
                    let phi_k = phi_scaled.matvec(k_row)?;
                    let upe = cpev + dot(k_row, &phi_k);
                    cond_pev[idx] = cpev.max(0.0);
                    uncond_pev[idx] = upe.max(0.0);
                }
            }
        } else {
            // Exact d x d M^{-1} block for correlated random slopes via forward/backward sparse solve
            let mut unit = vec![0.0; n_q];
            for lev in 0..term.num_levels {
                let off = term.offset + lev * d;
                let mut blk_minv = DenseMatrix::zeros(d, d);
                for c in 0..d {
                    unit[off + c] = 1.0;
                    let sol = eval.chol.solve_vec(&unit)?;
                    unit[off + c] = 0.0;
                    for r in 0..d {
                        blk_minv.set(r, c, sol[off + r]);
                    }
                }
                let lam_blk = lam.matmul(&blk_minv)?.matmul(&lam.transpose())?;
                for c in 0..d {
                    let idx = lev * d + c;
                    let gcol = off + c;
                    let cpev = scale * lam_blk.get(c, c);
                    let k_row = k_fixed.row(gcol);
                    let phi_k = phi_scaled.matvec(k_row)?;
                    let upe = cpev + dot(k_row, &phi_k);
                    cond_pev[idx] = cpev.max(0.0);
                    uncond_pev[idx] = upe.max(0.0);
                }
            }
        }

        out.push(RandomTermFit {
            name: term.name.clone(),
            num_levels: term.num_levels,
            dim: d,
            cov_type: term.cov_type.clone(),
            g_matrix: g_mat,
            blups,
            cond_pev,
            uncond_pev,
        });
    }

    Ok(out)
}

// For a single random intercept, Z'WZ is diagonal. Differentiate the
// profiled deviance in variance-ratio units, including the REML trace.
// Return None to retain the general optimizer if no interior root is bracketed.
fn intercept_root(ws: &SparseWorkspace, spec: &LmmSpec) -> Option<(Vec<f64>, usize, bool)> {
    if !ws.pure_id_r
        || ws.g_terms.len() != 1
        || ws.g_terms[0].dim != 1
        || !ws.g_terms[0].z_raw.data.iter().all(|&z| z == 1.)
    {
        return None;
    }
    let xx = ws.xtx_base.as_ref()?;
    let xy = ws.xty_base.as_ref()?;
    let zx = ws.ztx_base.as_ref()?;
    let zy = ws.zty_base.as_ref()?;
    let weights = &ws.ztz_base.as_ref()?.values;
    let reml = spec.method == EstimationMethod::Reml;
    let df = (ws.n - if reml { ws.p } else { 0 }) as f64;
    let score = |ratio: f64| -> Option<f64> {
        let mut a = xx.clone();
        let mut b = xy.clone();
        let mut c = ws.yty_base;
        for (i, &y) in zy.iter().enumerate() {
            let f = ratio / (1. + ratio * weights[i]);
            let x = zx.row(i);
            c -= f * y * y;
            for (j, &u) in x.iter().enumerate() {
                b[j] -= f * u * y;
                for (v, w) in a.row_mut(j).iter_mut().zip(x) {
                    *v -= f * u * w;
                }
            }
        }
        let (inv, _) = a.spd_inv_logdet().ok()?;
        let beta = inv.matvec(&b).ok()?;
        let sigma = (c - dot(&beta, &b)) / df;
        if sigma <= 0. {
            return None;
        }
        let mut grad = 0.;
        for (i, &y) in zy.iter().enumerate() {
            let x = zx.row(i);
            let f = 1. / (1. + ratio * weights[i]);
            let leverage = if reml {
                x.iter()
                    .enumerate()
                    .map(|(j, v)| v * dot(inv.row(j), x))
                    .sum()
            } else {
                0.
            };
            grad += weights[i] * f - f * f * (leverage + (y - dot(x, &beta)).powi(2) / sigma);
        }
        grad.is_finite().then_some(grad)
    };
    if score(0.)? >= 0. {
        return None;
    }
    let mut lo = 0.;
    let mut hi = 1.;
    let mut bracketed = false;
    for iter in 2..=spec.max_iter {
        if !bracketed {
            if score(hi)? < 0. {
                lo = hi;
                hi *= 2.;
                continue;
            }
            bracketed = true;
            continue;
        }
        let mid = (lo + hi) * 0.5;
        if score(mid)? < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= spec.tol.clamp(1e-14, 1e-12) * (1. + mid) {
            return Some((vec![((lo + hi) * 0.5).sqrt()], iter, true));
        }
    }
    None
}

fn compute_ols_resid_var(spec: &LmmSpec) -> f64 {
    let n = spec.y.len();
    let p = spec.x.cols;
    let mut xtx = DenseMatrix::zeros(p, p);
    let mut xty = vec![0.0; p];
    let mut yty = 0.0;
    for i in 0..n {
        let wi = spec.weights.as_ref().map_or(1.0, |w| w[i]);
        let yi = spec.y[i];
        yty += wi * yi * yi;
        let xr = spec.x.row(i);
        for a in 0..p {
            xty[a] += wi * xr[a] * yi;
            for b in 0..p {
                xtx.add_assign(a, b, wi * xr[a] * xr[b]);
            }
        }
    }
    let rss = if let Ok((l, _)) = xtx.cholesky_with_ridge(1e-10) {
        if let Ok(beta) = DenseMatrix::chol_solve_vec(&l, &xty) {
            (yty - dot(&beta, &xty)).max(1e-6)
        } else {
            yty.max(1e-6)
        }
    } else {
        yty.max(1e-6)
    };
    (rss / (n.saturating_sub(p).max(1) as f64)).max(1e-4)
}

/// Box-constrained Projected L-BFGS + Nelder-Mead polish for exact interior & boundary convergence.
fn optimize_box_lbfgs_and_nelder<F>(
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

    let grad_fn = |pt: &[f64], lb: &[f64]| -> Vec<f64> {
        let mut g = vec![0.0; n];
        let mut tmp = pt.to_vec();
        for i in 0..n {
            let h = 1e-6 * (1.0 + pt[i].abs());
            if pt[i] - h < lb[i] {
                let f0 = obj(pt);
                tmp[i] = pt[i] + h;
                let f1 = obj(&tmp);
                tmp[i] = pt[i];
                g[i] = (f1 - f0) / h;
            } else {
                tmp[i] = pt[i] + h;
                let fp = obj(&tmp);
                tmp[i] = pt[i] - h;
                let fm = obj(&tmp);
                tmp[i] = pt[i];
                g[i] = (fp - fm) / (2.0 * h);
            }
        }
        g
    };

    let mut g = grad_fn(&x, lower);

    for iter in 0..max_iter {
        iters = iter + 1;
        // Projected gradient norm: zero out negative components pointing outside active lower bound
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

        // Two-loop L-BFGS direction on free variables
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

        // Search direction d = -r, projected onto feasible cone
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

        // Backtracking projected line search
        let mut step = 1.0;
        let mut accepted = false;
        let mut x_next = vec![0.0; n];
        let mut f_next = f;
        for _ in 0..30 {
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

        let g_next = grad_fn(&x_next, lower);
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

        let rel_f_change = (f - f_next).abs() / (1.0 + f.abs());
        x = x_next;
        f = f_next;
        g = g_next;
        if rel_f_change < 1e-13 && s_norm < 1e-9 {
            converged = true;
            break;
        }
    }

    // Short Nelder-Mead polish for small-parameter exact boundary / flat-valley accuracy
    if n <= 12 {
        let (nm_x, nm_f, nm_conv) = nelder_mead_box(obj, &x, lower, 150 * n, tol.min(1e-9));
        if nm_f < f {
            x = nm_x;
            converged = converged || nm_conv;
        }
    }

    (x, iters, converged)
}

fn nelder_mead_box<F>(
    obj: &F,
    x0: &[f64],
    lower: &[f64],
    max_evals: usize,
    tol: f64,
) -> (Vec<f64>, f64, bool)
where
    F: Fn(&[f64]) -> f64,
{
    let n = x0.len();
    if n == 0 {
        return (Vec::new(), obj(&[]), true);
    }
    let clamp = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .zip(lower.iter())
            .map(|(&a, &lb)| a.max(lb))
            .collect()
    };

    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    let p0 = clamp(x0);
    let f0 = obj(&p0);
    simplex.push((p0.clone(), f0));
    for i in 0..n {
        let mut pi = p0.clone();
        let delta = 0.02 * (1.0 + pi[i].abs());
        pi[i] = (pi[i] + delta).max(lower[i]);
        let fi = obj(&pi);
        simplex.push((pi, fi));
    }

    let mut evals = n + 1;
    let mut converged = false;
    while evals < max_evals {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let f_best = simplex[0].1;
        let f_worst = simplex[n].1;
        let mut max_span = 0.0_f64;
        for i in 1..=n {
            for j in 0..n {
                max_span = max_span.max((simplex[i].0[j] - simplex[0].0[j]).abs());
            }
        }
        if (f_worst - f_best).abs() <= tol * 1e-3 && max_span <= 1e-7 {
            converged = true;
            break;
        }

        let mut centroid = vec![0.0; n];
        for (pt, _) in simplex.iter().take(n) {
            for (c, &v) in centroid.iter_mut().zip(pt.iter()) {
                *c += v;
            }
        }
        for c in &mut centroid {
            *c /= n as f64;
        }

        // Reflection
        let xr: Vec<f64> = (0..n)
            .map(|j| (centroid[j] + (centroid[j] - simplex[n].0[j])).max(lower[j]))
            .collect();
        let fr = obj(&xr);
        evals += 1;

        if fr < simplex[n - 1].1 && fr >= f_best {
            simplex[n] = (xr, fr);
            continue;
        }
        if fr < f_best {
            let xe: Vec<f64> = (0..n)
                .map(|j| (centroid[j] + 2.0 * (xr[j] - centroid[j])).max(lower[j]))
                .collect();
            let fe = obj(&xe);
            evals += 1;
            simplex[n] = if fe < fr { (xe, fe) } else { (xr, fr) };
            continue;
        }

        // Contraction
        let xc: Vec<f64> = if fr < f_worst {
            (0..n)
                .map(|j| (centroid[j] + 0.5 * (xr[j] - centroid[j])).max(lower[j]))
                .collect()
        } else {
            (0..n)
                .map(|j| (centroid[j] + 0.5 * (simplex[n].0[j] - centroid[j])).max(lower[j]))
                .collect()
        };
        let fc = obj(&xc);
        evals += 1;
        if fc < f_worst.min(fr) {
            simplex[n] = (xc, fc);
            continue;
        }

        // Shrink
        let best_pt = simplex[0].0.clone();
        for (pt, val) in simplex.iter_mut().skip(1) {
            for j in 0..n {
                pt[j] = (best_pt[j] + 0.5 * (pt[j] - best_pt[j])).max(lower[j]);
            }
            *val = obj(pt);
            evals += 1;
        }
    }
    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    (simplex[0].0.clone(), simplex[0].1, converged)
}

/// Unconstrained L-BFGS using exact analytical gradients and Armijo backtracking.
fn optimize_lbfgs_exact_grad<F>(
    eval_fg: &F,
    x0: &[f64],
    max_iter: usize,
    tol: f64,
) -> (Vec<f64>, usize, bool)
where
    F: Fn(&[f64]) -> (f64, Vec<f64>),
{
    let n = x0.len();
    let mut x = x0.to_vec();
    let (mut f, mut g) = eval_fg(&x);
    let m_mem = 12usize;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_mem);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_mem);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m_mem);
    let mut iters = 0usize;
    let mut converged = false;

    for iter in 0..max_iter {
        iters = iter + 1;
        let g_norm = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_norm <= tol {
            converged = true;
            break;
        }
        let mut q = g.clone();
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
        if dot(&g, &d) >= 0.0 {
            d = g.iter().map(|&v| -v).collect();
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        let mut step = 1.0;
        let slope = dot(&g, &d);
        let mut accepted = false;
        let mut x_next = vec![0.0; n];
        let mut f_next = f;
        let mut g_next = g.clone();
        for _ in 0..30 {
            for i in 0..n {
                x_next[i] = x[i] + step * d[i];
            }
            let (fn_val, gn_val) = eval_fg(&x_next);
            if fn_val.is_finite() && fn_val <= f + 1e-4 * step * slope {
                f_next = fn_val;
                g_next = gn_val;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }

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
        if rel_f < 1e-15 && s_norm < 1e-11 {
            converged = true;
            break;
        }
    }
    (x, iters, converged)
}
