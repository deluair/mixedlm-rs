//! Finite-sample inference (Satterthwaite 1946, Kenward-Roger 1997 / 2009 KR2),
//! boundary-aware variance-component LRTs, ICC, and Nakagawa-Schielzeth / Johnson R2.

use std::collections::VecDeque;

use crate::cov::CovType;
use crate::dist::{chi2_sf, f_sf, mixture_chi2_sf, t_ppf, t_two_sided_p};
use crate::error::MixedLmError;
use crate::linalg::{dot, DenseMatrix};
use crate::lmm::{LmmFit, LmmSpec, PatternStats, SparseWorkspace};

/// Denominator degrees of freedom approximation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DdfMethod {
    /// Kenward-Roger (1997) bias-corrected covariance `Phi_A`, scaled F, and DDF.
    KenwardRoger,
    /// Kenward-Roger (2009) KR2 second-order bias correction (parameterization-invariant).
    KenwardRoger2,
    /// Satterthwaite (1946) moment-matching denominator degrees of freedom.
    Satterthwaite,
    /// Residual degrees of freedom (`N - rank(X)`).
    Residual,
}

/// Result of a fixed-effect / linear combination `ESTIMATE` (`l^T beta`).
#[derive(Debug, Clone)]
pub struct EstimateResult {
    /// Label describing the parameter or estimable function.
    pub label: String,
    /// Point estimate `l^T beta`.
    pub estimate: f64,
    /// Standard error (KR/KR2 adjusted when selected).
    pub se: f64,
    /// Denominator degrees of freedom.
    pub df: f64,
    /// Student's t-statistic (`estimate / se`).
    pub t_stat: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    /// Lower `1 - alpha` confidence interval bound.
    pub lower_ci: f64,
    /// Upper `1 - alpha` confidence interval bound.
    pub upper_ci: f64,
}

/// Result of a multi-df `CONTRAST` hypothesis test `L * beta = 0`.
#[derive(Debug, Clone)]
pub struct ContrastResult {
    /// Contrast label.
    pub label: String,
    /// Numerator degrees of freedom `rank(L)`.
    pub ndf: usize,
    /// Denominator degrees of freedom.
    pub ddf: f64,
    /// Kenward-Roger scaling factor `lambda` (1.0 for non-KR or 1-df).
    pub scale_lambda: f64,
    /// Scaled F statistic `lambda * F_0`.
    pub f_stat: f64,
    /// Unscaled Wald F statistic `F_0`.
    pub unscaled_f: f64,
    /// P-value from `F(ndf, ddf)`.
    pub p_value: f64,
}

/// Precomputed Kenward-Roger / Satterthwaite matrices (`Phi`, `Phi_A`, `P_i^*`, `W`).
#[derive(Debug, Clone)]
pub struct KrPrecompute {
    /// Unadjusted fixed-effect covariance `Phi = (X^T V^{-1} X)^{-1}`.
    pub phi: DenseMatrix,
    /// Kenward-Roger bias-corrected covariance `Phi_A`.
    pub phi_a: DenseMatrix,
    /// `P_i^* = X^T V^{-1} V_i V^{-1} X` for each variance-covariance parameter `i`.
    pub p_star: Vec<DenseMatrix>,
    /// Inverse expected REML Fisher information `W = I_REML^+` (`q x q`).
    pub w: DenseMatrix,
}

/// Null distribution specification for variance-component likelihood ratio tests.
#[derive(Debug, Clone)]
pub enum LrtNull {
    /// Standard chi-squared null `chi2(df)`.
    Chi2(usize),
    /// Boundary mixture `0.5 * chi2(q) + 0.5 * chi2(q - 1)` (Self & Liang 1987, Stram & Lee 1994).
    /// For `q = 1`, this equals `0.5 * delta_0 + 0.5 * chi2(1)`.
    BoundaryMixture(usize),
    /// Custom mixture of `(weight, df)` pairs.
    Mixture(Vec<(f64, usize)>),
}

/// Result of a likelihood ratio test comparing nested models.
#[derive(Debug, Clone)]
pub struct LrtResult {
    /// Likelihood ratio test statistic `2 * (LL_full - LL_reduced)` (clamped >= 0).
    pub lr_stat: f64,
    /// Full model `-2 * log_lik`.
    pub neg2_ll_full: f64,
    /// Reduced model `-2 * log_lik`.
    pub neg2_ll_reduced: f64,
    /// Null distribution description.
    pub null_description: String,
    /// P-value under the specified (possibly boundary-aware) null distribution.
    pub p_value: f64,
}

/// Intraclass correlation breakdown for a single random-effect term.
#[derive(Debug, Clone)]
pub struct TermIcc {
    /// Random-effect term name.
    pub name: String,
    /// Average random-effect variance contribution `tr(Z_g G_g Z_g^T) / N`.
    pub variance: f64,
    /// Adjusted ICC (`var_g / (var_random_total + var_resid)`).
    pub icc_adjusted: f64,
    /// Unadjusted ICC (`var_g / (var_fixed + var_random_total + var_resid)`).
    pub icc_unadjusted: f64,
}

/// Intraclass Correlation Coefficient (ICC) and Nakagawa-Schielzeth (2013) / Johnson (2014) R2.
#[derive(Debug, Clone)]
pub struct IccR2Result {
    /// Variance of fixed-effect linear predictor `Var(X beta_hat)`.
    pub var_fixed: f64,
    /// Total random-effect variance `sum_g tr(Z_g G_g Z_g^T) / N`.
    pub var_random: f64,
    /// Mean residual / observation-level variance `tr(R) / N`.
    pub var_resid: f64,
    /// Total adjusted ICC (`var_random / (var_random + var_resid)`).
    pub icc_adjusted: f64,
    /// Total unadjusted ICC (`var_random / (var_fixed + var_random + var_resid)`).
    pub icc_unadjusted: f64,
    /// Nakagawa-Schielzeth marginal R2 (`var_fixed / (var_fixed + var_random + var_resid)`).
    pub r2_marginal: f64,
    /// Nakagawa-Schielzeth conditional R2 (`(var_fixed + var_random) / (var_fixed + var_random + var_resid)`).
    pub r2_conditional: f64,
    /// Per-random-term ICC breakdown.
    pub term_iccs: Vec<TermIcc>,
}

/// Computes variance-component likelihood ratio test comparing `full` vs `reduced` model.
///
/// Supports boundary-aware `0.5 * chi2(q) + 0.5 * chi2(q - 1)` null distributions
/// (Self & Liang 1987; Stram & Lee 1994) as well as standard `Chi2(df)` or custom mixtures.
pub fn variance_component_lrt(
    full: &LmmFit,
    reduced: &LmmFit,
    null: LrtNull,
) -> Result<LrtResult, MixedLmError> {
    if full.spec.method != reduced.spec.method {
        return Err(MixedLmError::InvalidInput(
            "LRT requires both models to use the same estimation method (REML or ML)".to_string(),
        ));
    }
    if full.spec.y != reduced.spec.y || full.spec.weights != reduced.spec.weights {
        return Err(MixedLmError::InvalidInput(
            "LRT models must have the same responses in order and identical weights".to_string(),
        ));
    }
    if full.spec.method == crate::EstimationMethod::Reml && full.spec.x.data != reduced.spec.x.data
    {
        return Err(MixedLmError::InvalidInput(
            "REML comparisons require identical fixed designs".into(),
        ));
    }
    let lr_stat = (reduced.neg2_log_lik - full.neg2_log_lik).max(0.0);
    let (p_value, null_description) = match &null {
        LrtNull::Chi2(df) => {
            if *df == 0 {
                return Err(MixedLmError::InvalidInput(
                    "Chi2 LRT df must be >= 1".to_string(),
                ));
            }
            (chi2_sf(lr_stat, *df as f64), format!("chi2({df})"))
        }
        LrtNull::BoundaryMixture(q) => {
            if *q == 0 {
                return Err(MixedLmError::InvalidInput(
                    "BoundaryMixture q must be >= 1".to_string(),
                ));
            }
            let comps = vec![(0.5, *q), (0.5, q - 1)];
            let p = mixture_chi2_sf(lr_stat, &comps);
            let desc = if *q == 1 {
                "0.5*delta_0 + 0.5*chi2(1)".to_string()
            } else {
                format!("0.5*chi2({q}) + 0.5*chi2({})", q - 1)
            };
            (p, desc)
        }
        LrtNull::Mixture(comps) => {
            if comps.is_empty() {
                return Err(MixedLmError::InvalidInput(
                    "Mixture LRT requires at least one component".to_string(),
                ));
            }
            let w_sum: f64 = comps.iter().map(|c| c.0).sum();
            if !w_sum.is_finite() || (w_sum - 1.0).abs() > 1e-6 || comps.iter().any(|c| c.0 < 0.0) {
                return Err(MixedLmError::InvalidInput(
                    "Mixture LRT weights must be non-negative and sum to 1".to_string(),
                ));
            }
            let p = mixture_chi2_sf(lr_stat, comps);
            let parts: Vec<String> = comps
                .iter()
                .map(|(w, df)| format!("{w:.3}*chi2({df})"))
                .collect();
            (p, parts.join(" + "))
        }
    };
    Ok(LrtResult {
        lr_stat,
        neg2_ll_full: full.neg2_log_lik,
        neg2_ll_reduced: reduced.neg2_log_lik,
        null_description,
        p_value,
    })
}

/// Computes ICC (adjusted and unadjusted) and Nakagawa-Schielzeth (2013) / Johnson (2014)
/// marginal and conditional R2 for a fitted LMM.
pub fn compute_icc_and_r2(fit: &LmmFit) -> Result<IccR2Result, MixedLmError> {
    let n = fit.spec.y.len();
    let nf = n as f64;

    // 1. Fixed-effect variance Var(X beta_hat) (population / sample variance with N or N-1?
    // Nakagawa & Schielzeth 2013 & R `performance::r2_nakagawa` use `var(fitted_marginal)` with N-1 when N > 1)
    let mean_xb: f64 = fit.fitted_marginal.iter().sum::<f64>() / nf;
    let var_fixed = if n > 1 {
        fit.fitted_marginal
            .iter()
            .map(|&v| {
                let d = v - mean_xb;
                d * d
            })
            .sum::<f64>()
            / ((n - 1) as f64)
    } else {
        0.0
    };

    // 2. Random-effect variance per term: (1/N) * sum_{i=1}^N z_{g,i}^T G_g z_{g,i} (Johnson 2014)
    let mut term_vars = Vec::with_capacity(fit.random_terms.len());
    let mut var_random = 0.0;
    for (term_spec, term_fit) in fit.spec.g_terms.iter().zip(fit.random_terms.iter()) {
        let d = term_fit.dim;
        let g_mat = &term_fit.g_matrix;
        let mut sum_quad = 0.0;
        for i in 0..n {
            let z_row = term_spec.z.row(i);
            for a in 0..d {
                for b in 0..d {
                    sum_quad += z_row[a] * g_mat.get(a, b) * z_row[b];
                }
            }
        }
        let vg = (sum_quad / nf).max(0.0);
        var_random += vg;
        term_vars.push((term_fit.name.clone(), vg));
    }

    // 3. Mean diagonal residual variance tr(R) / N
    let var_resid = if let Some(rep) = &fit.spec.r_side {
        let mut sum_diag = 0.0;
        let full_idx: Vec<usize> = (0..rep.dim).collect();
        if matches!(rep.cov_type, CovType::SpPow) {
            // SpPow has constant diagonal sigma^2
            let sub = rep
                .cov_type
                .build_submatrix(rep.dim, &fit.r_theta, &[0], None)?;
            let s2 = sub.get(0, 0);
            for i in 0..n {
                let wi = fit.spec.weights.as_ref().map_or(1.0, |w| w[i]);
                sum_diag += s2 / wi;
            }
        } else {
            let full_r = rep
                .cov_type
                .build_submatrix(rep.dim, &fit.r_theta, &full_idx, None)?;
            for i in 0..n {
                let v = rep.visit_indices[i];
                let wi = fit.spec.weights.as_ref().map_or(1.0, |w| w[i]);
                sum_diag += full_r.get(v, v) / wi;
            }
        }
        (sum_diag / nf).max(0.0)
    } else {
        let mut sum_diag = 0.0;
        for i in 0..n {
            let wi = fit.spec.weights.as_ref().map_or(1.0, |w| w[i]);
            sum_diag += fit.sigma2_resid / wi;
        }
        (sum_diag / nf).max(0.0)
    };

    let denom_adj = (var_random + var_resid).max(1e-30);
    let denom_unadj = (var_fixed + var_random + var_resid).max(1e-30);

    let icc_adjusted = (var_random / denom_adj).clamp(0.0, 1.0);
    let icc_unadjusted = (var_random / denom_unadj).clamp(0.0, 1.0);
    let r2_marginal = (var_fixed / denom_unadj).clamp(0.0, 1.0);
    let r2_conditional = ((var_fixed + var_random) / denom_unadj).clamp(0.0, 1.0);

    let term_iccs = term_vars
        .into_iter()
        .map(|(name, vg)| TermIcc {
            name,
            variance: vg,
            icc_adjusted: (vg / denom_adj).clamp(0.0, 1.0),
            icc_unadjusted: (vg / denom_unadj).clamp(0.0, 1.0),
        })
        .collect();

    Ok(IccR2Result {
        var_fixed,
        var_random,
        var_resid,
        icc_adjusted,
        icc_unadjusted,
        r2_marginal,
        r2_conditional,
        term_iccs,
    })
}

/// Computes Kenward-Roger (1997) or KR2 (2009) bias-corrected covariance `Phi_A` and auxiliary matrices.
/// Works seamlessly for both block-diagonal (nested/repeated) AND crossed random-effect models.
pub fn compute_kr(fit: &LmmFit, kr2: bool) -> Result<KrPrecompute, MixedLmError> {
    let spec = &fit.spec;
    let ws = SparseWorkspace::build(spec)?;
    if let Some(ref pstats) = ws.pattern_stats {
        return compute_kr_pattern_blocks(fit, &ws, pstats, kr2);
    }
    let comps = find_obs_components(spec, &ws);

    if comps.len() > 1 {
        compute_kr_component_blocks(fit, &ws, &comps, kr2)
    } else {
        compute_kr_woodbury_sparse(fit, &ws, kr2)
    }
}

/// Fast pattern-sufficient-statistics KR / KR2 for unweighted repeated-measures models.
fn compute_kr_pattern_blocks(
    fit: &LmmFit,
    ws: &SparseWorkspace,
    pstats: &[PatternStats],
    kr2: bool,
) -> Result<KrPrecompute, MixedLmError> {
    let spec = &fit.spec;
    let rep = spec.r_side.as_ref().ok_or_else(|| {
        MixedLmError::InvalidInput("missing r_side in compute_kr_pattern_blocks".to_string())
    })?;
    let p = ws.p;
    let q = rep.cov_type.num_params(rep.dim)?;

    let mut p_star = vec![DenseMatrix::zeros(p, p); q];
    let mut q_mats = vec![vec![DenseMatrix::zeros(p, p); q]; q];
    let mut r_mats = if kr2 {
        vec![vec![DenseMatrix::zeros(p, p); q]; q]
    } else {
        Vec::new()
    };
    let mut tr_vv = DenseMatrix::zeros(q, q);
    let mut tr_v_d2_v_d1 = if kr2 {
        vec![vec![vec![0.0; q]; q]; q]
    } else {
        Vec::new()
    };
    let mut sum_x_v_d2_v_dm_v_x = if kr2 {
        vec![vec![vec![DenseMatrix::zeros(p, p); q]; q]; q]
    } else {
        Vec::new()
    };

    let contract_xx = |c_mat: &DenseMatrix, ps: &PatternStats, dst: &mut DenseMatrix| {
        let m = ps.visit_indices.len();
        for a in 0..m {
            for b in 0..m {
                let c_ab = c_mat.get(a, b);
                if c_ab == 0.0 {
                    continue;
                }
                let xx_base = (a * m + b) * p * p;
                for j in 0..p {
                    let row_xx = xx_base + j * p;
                    for k in 0..p {
                        dst.add_assign(j, k, c_ab * ps.sum_xx[row_xx + k]);
                    }
                }
            }
        }
    };

    for ps in pstats {
        let cnt = ps.count as f64;
        let v = rep
            .cov_type
            .build_submatrix(rep.dim, &fit.r_theta, &ps.visit_indices, None)?;
        let (v_inv, _) = v.spd_inv_logdet()?;
        let dv = rep
            .cov_type
            .deriv1_submatrix(rep.dim, &fit.r_theta, &ps.visit_indices, None)?;

        let mut vinv_dv = Vec::with_capacity(q);
        let mut vinv_dv_vinv = Vec::with_capacity(q);
        for dvk in &dv {
            let vd = v_inv.matmul(dvk)?;
            let vdv = vd.matmul(&v_inv)?;
            vinv_dv.push(vd);
            vinv_dv_vinv.push(vdv);
        }

        for i in 0..q {
            contract_xx(&vinv_dv_vinv[i], ps, &mut p_star[i]);
            for j in 0..=i {
                let tr_ij = cnt * vinv_dv[i].trace_product(&vinv_dv[j])?;
                tr_vv.add_assign(i, j, tr_ij);
                if i != j {
                    tr_vv.add_assign(j, i, tr_ij);
                }
                let c_qij = vinv_dv[i].matmul(&vinv_dv_vinv[j])?;
                contract_xx(&c_qij, ps, &mut q_mats[i][j]);
                if i != j {
                    let c_qji = c_qij.transpose();
                    contract_xx(&c_qji, ps, &mut q_mats[j][i]);
                }
            }
        }

        if kr2 {
            let d2v =
                rep.cov_type
                    .deriv2_submatrix(rep.dim, &fit.r_theta, &ps.visit_indices, None)?;
            for (i, d2_row) in d2v.iter().enumerate().take(q) {
                for (j, d2ij) in d2_row.iter().enumerate().take(i + 1) {
                    if d2ij.data.iter().all(|&val| val == 0.0) {
                        continue;
                    }
                    let vinv_d2ij = v_inv.matmul(d2ij)?;
                    let c_rij = vinv_d2ij.matmul(&v_inv)?;
                    contract_xx(&c_rij, ps, &mut r_mats[i][j]);
                    if i != j {
                        contract_xx(&c_rij, ps, &mut r_mats[j][i]);
                    }
                    for (m_k, vinv_dvm) in vinv_dv.iter().enumerate() {
                        let tr_full = cnt * vinv_d2ij.trace_product(vinv_dvm)?;
                        tr_v_d2_v_d1[m_k][i][j] += tr_full;
                        if i != j {
                            tr_v_d2_v_d1[m_k][j][i] += tr_full;
                        }
                        let c_cross = c_rij.matmul(&vinv_dv[m_k])?;
                        contract_xx(&c_cross, ps, &mut sum_x_v_d2_v_dm_v_x[m_k][i][j]);
                        if i != j {
                            contract_xx(&c_cross, ps, &mut sum_x_v_d2_v_dm_v_x[m_k][j][i]);
                        }
                    }
                }
            }
        }
    }

    let phi = &fit.phi;
    let mut info = DenseMatrix::zeros(q, q);
    for i in 0..q {
        let phi_pi = phi.matmul(&p_star[i])?;
        for j in 0..=i {
            let tr_q = phi.trace_product(&q_mats[i][j])?;
            let phi_pj = phi.matmul(&p_star[j])?;
            let tr_pp = phi_pi.trace_product(&phi_pj)?;
            let val = 0.5 * (tr_vv.get(i, j) - 2.0 * tr_q + tr_pp);
            info.set(i, j, val);
            info.set(j, i, val);
        }
    }
    let (w, _) = info.sym_spd_pinv(1e-12)?;

    if kr2 {
        for (m_k, plane) in tr_v_d2_v_d1.iter_mut().enumerate() {
            let phi_pm = phi.matmul(&p_star[m_k])?;
            for (i, row_vec) in plane.iter_mut().enumerate() {
                for (j, cell) in row_vec.iter_mut().enumerate().take(i + 1) {
                    let tr_q = phi.trace_product(&sum_x_v_d2_v_dm_v_x[m_k][i][j])?;
                    let phi_rij = phi.matmul(&r_mats[i][j])?;
                    let tr_proj = phi_rij.trace_product(&phi_pm)?;
                    *cell = *cell - 2.0 * tr_q + tr_proj;
                }
            }
            for i in 0..q {
                let (head, tail) = plane.split_at_mut(i + 1);
                for (j_off, row_j) in tail.iter().enumerate() {
                    head[i][i + 1 + j_off] = row_j[i];
                }
            }
        }
    }

    finalize_kr_precompute(phi, &w, &p_star, &q_mats, &r_mats, &tr_v_d2_v_d1, kr2)
}

/// Partitions observations `0..N` into independent connected components under G-side and R-side links.
pub(crate) fn find_obs_components(spec: &LmmSpec, ws: &SparseWorkspace) -> Vec<Vec<usize>> {
    let n = ws.n;
    if n == 0 {
        return Vec::new();
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    // Connect consecutive observations sharing any random-effect level
    for term in &ws.g_terms {
        let mut by_lvl: Vec<Vec<usize>> = vec![Vec::new(); term.num_levels];
        for (obs_i, &lev) in term.levels.iter().enumerate() {
            by_lvl[lev].push(obs_i);
        }
        for grp in by_lvl {
            for pair in grp.windows(2) {
                adj[pair[0]].push(pair[1]);
                adj[pair[1]].push(pair[0]);
            }
        }
    }
    // Connect consecutive observations sharing a repeated-measures subject
    for blk in &ws.rep_blocks {
        for pair in blk.obs_indices.windows(2) {
            adj[pair[0]].push(pair[1]);
            adj[pair[1]].push(pair[0]);
        }
    }

    let mut visited = vec![false; n];
    let mut comps = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    let _ = spec;
    comps
}

/// Parameter descriptor on the natural (G) + CovType (R) scale for KR / Satterthwaite.
#[derive(Clone)]
enum KrParamKind {
    GId { term_idx: usize },
    GDiag { term_idx: usize, col: usize },
    GUn { term_idx: usize, a: usize, b: usize },
    RId,
    RRepeated { param_idx: usize },
}

fn collect_kr_params(fit: &LmmFit, ws: &SparseWorkspace) -> Result<Vec<KrParamKind>, MixedLmError> {
    let mut params = Vec::new();
    for (term_idx, term) in ws.g_terms.iter().enumerate() {
        match term.cov_type {
            CovType::Id => params.push(KrParamKind::GId { term_idx }),
            CovType::Diag => {
                for col in 0..term.dim {
                    params.push(KrParamKind::GDiag { term_idx, col });
                }
            }
            CovType::Un => {
                for a in 0..term.dim {
                    for b in 0..=a {
                        params.push(KrParamKind::GUn { term_idx, a, b });
                    }
                }
            }
            _ => {}
        }
    }
    if ws.pure_id_r {
        params.push(KrParamKind::RId);
    } else {
        let q_r = ws.rep_cov_type.num_params(ws.rep_dim)?;
        for param_idx in 0..q_r {
            params.push(KrParamKind::RRepeated { param_idx });
        }
    }
    let _ = fit;
    Ok(params)
}

fn g_deriv_matrix(kind: &KrParamKind, dim: usize) -> DenseMatrix {
    let mut d = DenseMatrix::zeros(dim, dim);
    match *kind {
        KrParamKind::GId { .. } => {
            for i in 0..dim {
                d.set(i, i, 1.0);
            }
        }
        KrParamKind::GDiag { col, .. } => {
            d.set(col, col, 1.0);
        }
        KrParamKind::GUn { a, b, .. } => {
            d.set(a, b, 1.0);
            d.set(b, a, 1.0);
        }
        _ => {}
    }
    d
}

/// Fast block-by-block KR / KR2 computation when the dataset decomposes into multiple components.
fn compute_kr_component_blocks(
    fit: &LmmFit,
    ws: &SparseWorkspace,
    comps: &[Vec<usize>],
    kr2: bool,
) -> Result<KrPrecompute, MixedLmError> {
    let spec = &fit.spec;
    let p = ws.p;
    let params = collect_kr_params(fit, ws)?;
    let q = params.len();

    // Map each observation to its repeated block index (if any)
    let mut obs_to_rep_subj = vec![usize::MAX; ws.n];
    if let Some(rep) = &spec.r_side {
        for (i, &s) in rep.subjects.iter().enumerate() {
            obs_to_rep_subj[i] = s;
        }
    }

    struct Acc {
        p_star: Vec<DenseMatrix>,
        q_mats: Vec<Vec<DenseMatrix>>,
        r_mats: Vec<Vec<DenseMatrix>>,
        tr_vv: DenseMatrix,
        tr_v_d2_v_d1: Vec<Vec<Vec<f64>>>,
        sum_x_v_d2_v_dm_v_x: Vec<Vec<Vec<DenseMatrix>>>,
    }
    impl Acc {
        fn new(p: usize, q: usize, kr2: bool) -> Self {
            Self {
                p_star: vec![DenseMatrix::zeros(p, p); q],
                q_mats: vec![vec![DenseMatrix::zeros(p, p); q]; q],
                r_mats: if kr2 {
                    vec![vec![DenseMatrix::zeros(p, p); q]; q]
                } else {
                    Vec::new()
                },
                tr_vv: DenseMatrix::zeros(q, q),
                tr_v_d2_v_d1: if kr2 {
                    vec![vec![vec![0.0; q]; q]; q]
                } else {
                    Vec::new()
                },
                sum_x_v_d2_v_dm_v_x: if kr2 {
                    vec![vec![vec![DenseMatrix::zeros(p, p); q]; q]; q]
                } else {
                    Vec::new()
                },
            }
        }
        fn merge(&mut self, other: Self, p: usize, q: usize, kr2: bool) {
            for (d, s) in self.p_star.iter_mut().zip(other.p_star.iter()) {
                for (a, &b) in d.data.iter_mut().zip(s.data.iter()) {
                    *a += b;
                }
            }
            for i in 0..q {
                for j in 0..q {
                    for (a, &b) in self.q_mats[i][j]
                        .data
                        .iter_mut()
                        .zip(other.q_mats[i][j].data.iter())
                    {
                        *a += b;
                    }
                }
            }
            for (a, &b) in self.tr_vv.data.iter_mut().zip(other.tr_vv.data.iter()) {
                *a += b;
            }
            if kr2 {
                for i in 0..q {
                    for j in 0..q {
                        for (a, &b) in self.r_mats[i][j]
                            .data
                            .iter_mut()
                            .zip(other.r_mats[i][j].data.iter())
                        {
                            *a += b;
                        }
                    }
                }
                for m_k in 0..q {
                    for i in 0..q {
                        for j in 0..q {
                            self.tr_v_d2_v_d1[m_k][i][j] += other.tr_v_d2_v_d1[m_k][i][j];
                            for k in 0..(p * p) {
                                self.sum_x_v_d2_v_dm_v_x[m_k][i][j].data[k] +=
                                    other.sum_x_v_d2_v_dm_v_x[m_k][i][j].data[k];
                            }
                        }
                    }
                }
            }
        }
    }

    let eval_chunk = |chunk: &[Vec<usize>]| -> Result<Acc, MixedLmError> {
        let mut acc = Acc::new(p, q, kr2);
        for obs in chunk {
            let m = obs.len();
            let mut x_b = DenseMatrix::zeros(m, p);
            for (r, &obs_i) in obs.iter().enumerate() {
                x_b.row_mut(r).copy_from_slice(spec.x.row(obs_i));
            }
            let mut v = DenseMatrix::zeros(m, m);
            let mut dv = vec![DenseMatrix::zeros(m, m); q];
            let mut d2v = if kr2 {
                vec![vec![DenseMatrix::zeros(m, m); q]; q]
            } else {
                Vec::new()
            };

            // Add G-side contributions to V and dv
            for (term_idx, term) in ws.g_terms.iter().enumerate() {
                let g_mat = &fit.random_terms[term_idx].g_matrix;
                let d = term.dim;
                for (ra, &ia) in obs.iter().enumerate() {
                    let la = term.levels[ia];
                    let za = term.z_raw.row(ia);
                    for (rb, &ib) in obs.iter().enumerate().take(ra + 1) {
                        if term.levels[ib] != la {
                            continue;
                        }
                        let zb = term.z_raw.row(ib);
                        let mut val = 0.0;
                        for (c1, &za_c1) in za.iter().enumerate().take(d) {
                            for (c2, &zb_c2) in zb.iter().enumerate().take(d) {
                                val += za_c1 * g_mat.get(c1, c2) * zb_c2;
                            }
                        }
                        v.add_assign(ra, rb, val);
                        if ra != rb {
                            v.add_assign(rb, ra, val);
                        }
                    }
                }
                // First derivatives for parameters belonging to this term
                for (p_idx, pk) in params.iter().enumerate() {
                    let belongs = match *pk {
                        KrParamKind::GId { term_idx: ti }
                        | KrParamKind::GDiag { term_idx: ti, .. }
                        | KrParamKind::GUn { term_idx: ti, .. } => ti == term_idx,
                        _ => false,
                    };
                    if !belongs {
                        continue;
                    }
                    let d_mat = g_deriv_matrix(pk, d);
                    for (ra, &ia) in obs.iter().enumerate() {
                        let la = term.levels[ia];
                        let za = term.z_raw.row(ia);
                        for (rb, &ib) in obs.iter().enumerate().take(ra + 1) {
                            if term.levels[ib] != la {
                                continue;
                            }
                            let zb = term.z_raw.row(ib);
                            let mut val = 0.0;
                            for (c1, &za_c1) in za.iter().enumerate().take(d) {
                                for (c2, &zb_c2) in zb.iter().enumerate().take(d) {
                                    val += za_c1 * d_mat.get(c1, c2) * zb_c2;
                                }
                            }
                            if val != 0.0 {
                                dv[p_idx].add_assign(ra, rb, val);
                                if ra != rb {
                                    dv[p_idx].add_assign(rb, ra, val);
                                }
                            }
                        }
                    }
                }
            }

            // Add R-side contributions to V, dv, d2v
            if ws.pure_id_r {
                let r_idx = q - 1;
                for (ra, &ia) in obs.iter().enumerate() {
                    let wi = ws.eff_weights[ia];
                    v.add_assign(ra, ra, fit.sigma2_resid / wi);
                    dv[r_idx].add_assign(ra, ra, 1.0 / wi);
                }
            } else if let Some(rep) = &spec.r_side {
                let mut by_subj: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
                    std::collections::BTreeMap::new();
                for (loc_i, &obs_i) in obs.iter().enumerate() {
                    by_subj
                        .entry(obs_to_rep_subj[obs_i])
                        .or_default()
                        .push((loc_i, obs_i));
                }
                let r_offset = params
                    .iter()
                    .position(|pk| matches!(pk, KrParamKind::RRepeated { .. }))
                    .unwrap_or(q);
                for (_, pairs) in by_subj {
                    let vis: Vec<usize> =
                        pairs.iter().map(|&(_, oi)| rep.visit_indices[oi]).collect();
                    let coords_sub = rep.coords.as_ref().map(|all_c| {
                        pairs
                            .iter()
                            .map(|&(_, oi)| all_c[oi].clone())
                            .collect::<Vec<_>>()
                    });
                    let r_sub = rep.cov_type.build_submatrix(
                        rep.dim,
                        &fit.r_theta,
                        &vis,
                        coords_sub.as_deref(),
                    )?;
                    let d1_sub = rep.cov_type.deriv1_submatrix(
                        rep.dim,
                        &fit.r_theta,
                        &vis,
                        coords_sub.as_deref(),
                    )?;
                    let d2_sub = if kr2 {
                        Some(rep.cov_type.deriv2_submatrix(
                            rep.dim,
                            &fit.r_theta,
                            &vis,
                            coords_sub.as_deref(),
                        )?)
                    } else {
                        None
                    };
                    for (a, &(loc_a, obs_a)) in pairs.iter().enumerate() {
                        let wa = ws.eff_weights[obs_a].sqrt();
                        for (b, &(loc_b, obs_b)) in pairs.iter().enumerate() {
                            let scale = 1.0 / (wa * ws.eff_weights[obs_b].sqrt());
                            v.add_assign(loc_a, loc_b, r_sub.get(a, b) * scale);
                            for (k, d1k) in d1_sub.iter().enumerate() {
                                dv[r_offset + k].add_assign(loc_a, loc_b, d1k.get(a, b) * scale);
                            }
                            if let Some(ref d2) = d2_sub {
                                for k1 in 0..d1_sub.len() {
                                    for k2 in 0..d1_sub.len() {
                                        d2v[r_offset + k1][r_offset + k2].add_assign(
                                            loc_a,
                                            loc_b,
                                            d2[k1][k2].get(a, b) * scale,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let chol = v.cholesky()?;
            let vinv_x = DenseMatrix::chol_solve_mat(&chol, &x_b)?;
            let mut vinv_dv = Vec::with_capacity(q);
            let mut dv_vx = Vec::with_capacity(q);
            let mut vinv_dv_vx = Vec::with_capacity(q);
            for dvk in &dv {
                vinv_dv.push(DenseMatrix::chol_solve_mat(&chol, dvk)?);
                let d_vx = dvk.matmul(&vinv_x)?;
                let vd_vx = DenseMatrix::chol_solve_mat(&chol, &d_vx)?;
                dv_vx.push(d_vx);
                vinv_dv_vx.push(vd_vx);
            }

            for i in 0..q {
                let pi_b = vinv_x.transpose_mul(&dv_vx[i])?;
                for (dst, &src) in acc.p_star[i].data.iter_mut().zip(pi_b.data.iter()) {
                    *dst += src;
                }
                for j in 0..=i {
                    let tr_ij = vinv_dv[i].trace_product(&vinv_dv[j])?;
                    acc.tr_vv.add_assign(i, j, tr_ij);
                    if i != j {
                        acc.tr_vv.add_assign(j, i, tr_ij);
                    }
                    let qij_b = dv_vx[i].transpose_mul(&vinv_dv_vx[j])?;
                    if i == j {
                        for (dst, &src) in acc.q_mats[i][j].data.iter_mut().zip(qij_b.data.iter()) {
                            *dst += src;
                        }
                    } else {
                        let qji_b = qij_b.transpose();
                        for (dst, &src) in acc.q_mats[i][j].data.iter_mut().zip(qij_b.data.iter()) {
                            *dst += src;
                        }
                        for (dst, &src) in acc.q_mats[j][i].data.iter_mut().zip(qji_b.data.iter()) {
                            *dst += src;
                        }
                    }
                }
            }

            if kr2 {
                for (i, d2_row) in d2v.iter().enumerate().take(q) {
                    for (j, d2ij) in d2_row.iter().enumerate().take(i + 1) {
                        if d2ij.data.iter().all(|&val| val == 0.0) {
                            continue;
                        }
                        let d2_vx = d2ij.matmul(&vinv_x)?;
                        let r_ij_b = vinv_x.transpose_mul(&d2_vx)?;
                        for (dst, &src) in acc.r_mats[i][j].data.iter_mut().zip(r_ij_b.data.iter())
                        {
                            *dst += src;
                        }
                        if i != j {
                            for (dst, &src) in
                                acc.r_mats[j][i].data.iter_mut().zip(r_ij_b.data.iter())
                            {
                                *dst += src;
                            }
                        }
                        let vinv_d2ij = DenseMatrix::chol_solve_mat(&chol, d2ij)?;
                        for (m_k, vinv_dvm) in vinv_dv.iter().enumerate() {
                            let tr_full = vinv_d2ij.trace_product(vinv_dvm)?;
                            acc.tr_v_d2_v_d1[m_k][i][j] += tr_full;
                            if i != j {
                                acc.tr_v_d2_v_d1[m_k][j][i] += tr_full;
                            }
                            let cross = d2_vx.transpose_mul(&vinv_dv_vx[m_k])?;
                            for (dst, &src) in acc.sum_x_v_d2_v_dm_v_x[m_k][i][j]
                                .data
                                .iter_mut()
                                .zip(cross.data.iter())
                            {
                                *dst += src;
                            }
                            if i != j {
                                for (dst, &src) in acc.sum_x_v_d2_v_dm_v_x[m_k][j][i]
                                    .data
                                    .iter_mut()
                                    .zip(cross.data.iter())
                                {
                                    *dst += src;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(acc)
    };

    let mut total_acc = if ws.num_threads > 1 && comps.len() >= 16 {
        let chunk_size = comps.len().div_ceil(ws.num_threads);
        let mut results = Vec::new();
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in comps.chunks(chunk_size) {
                handles.push(s.spawn(move || eval_chunk(chunk)));
            }
            for h in handles {
                match h.join() {
                    Ok(r) => results.push(r),
                    Err(_) => results.push(Err(MixedLmError::NumericalError(
                        "KR worker thread panicked".to_string(),
                    ))),
                }
            }
        });
        let mut comb = Acc::new(p, q, kr2);
        for r in results {
            comb.merge(r?, p, q, kr2);
        }
        comb
    } else {
        eval_chunk(comps)?
    };

    let phi = &fit.phi;
    // Assemble exact REML expected Fisher information I_REML = 0.5 * tr(P V_i P V_j)
    // = 0.5 * [tr(V^{-1} V_i V^{-1} V_j) - 2 tr(Phi Q_{ij}) + tr(Phi P_i^* Phi P_j^*)]
    let mut info = DenseMatrix::zeros(q, q);
    for i in 0..q {
        let phi_pi = phi.matmul(&total_acc.p_star[i])?;
        for j in 0..=i {
            let tr_q = phi.trace_product(&total_acc.q_mats[i][j])?;
            let phi_pj = phi.matmul(&total_acc.p_star[j])?;
            let tr_pp = phi_pi.trace_product(&phi_pj)?;
            let val = 0.5 * (total_acc.tr_vv.get(i, j) - 2.0 * tr_q + tr_pp);
            info.set(i, j, val);
            info.set(j, i, val);
        }
    }
    let (w, _) = info.sym_spd_pinv(1e-12)?;

    if kr2 {
        for (m_k, plane) in total_acc.tr_v_d2_v_d1.iter_mut().enumerate() {
            let phi_pm = phi.matmul(&total_acc.p_star[m_k])?;
            for (i, row_vec) in plane.iter_mut().enumerate() {
                for (j, cell) in row_vec.iter_mut().enumerate().take(i + 1) {
                    let tr_q = phi.trace_product(&total_acc.sum_x_v_d2_v_dm_v_x[m_k][i][j])?;
                    let phi_rij = phi.matmul(&total_acc.r_mats[i][j])?;
                    let tr_proj = phi_rij.trace_product(&phi_pm)?;
                    *cell = *cell - 2.0 * tr_q + tr_proj;
                }
            }
            for i in 0..q {
                let (head, tail) = plane.split_at_mut(i + 1);
                for (j_off, row_j) in tail.iter().enumerate() {
                    head[i][i + 1 + j_off] = row_j[i];
                }
            }
        }
    }

    finalize_kr_precompute(
        phi,
        &w,
        &total_acc.p_star,
        &total_acc.q_mats,
        &total_acc.r_mats,
        &total_acc.tr_v_d2_v_d1,
        kr2,
    )
}

/// Exact Woodbury + sparse Cholesky KR / KR2 computation for crossed random effects (single connected component).
fn compute_kr_woodbury_sparse(
    fit: &LmmFit,
    ws: &SparseWorkspace,
    kr2: bool,
) -> Result<KrPrecompute, MixedLmError> {
    let spec = &fit.spec;
    let n = ws.n;
    let p = ws.p;
    let q_u = ws.q_u;
    let params = collect_kr_params(fit, ws)?;
    let q = params.len();

    // Build PSD square root Lambda_g of G_g for each term
    let mut lam_blocks = Vec::with_capacity(ws.g_terms.len());
    for rt in &fit.random_terms {
        let d = rt.dim;
        let (evals, evecs) = rt.g_matrix.sym_eigen()?;
        let mut lam = DenseMatrix::zeros(d, d);
        for (k, &lam_k) in evals.iter().enumerate() {
            let s = lam_k.max(0.0).sqrt();
            if s > 0.0 {
                for r in 0..d {
                    lam.set(r, k, evecs.get(r, k) * s);
                }
            }
        }
        lam_blocks.push(lam);
    }

    // Precompute R-side block Cholesky factors L_R^{(b)} and R^{-1}
    let mut r_chols: Vec<DenseMatrix> = Vec::with_capacity(ws.rep_blocks.len());
    if !ws.pure_id_r {
        for blk in &ws.rep_blocks {
            let r_sub = ws.rep_cov_type.build_submatrix(
                ws.rep_dim,
                &fit.r_theta,
                &blk.visit_indices,
                blk.coords.as_deref(),
            )?;
            let mut l_b = r_sub.cholesky()?;
            for (loc_i, &obs_i) in blk.obs_indices.iter().enumerate() {
                let wi = ws.eff_weights[obs_i];
                if wi != 1.0 {
                    let inv_sw = 1.0 / wi.sqrt();
                    for v in l_b.row_mut(loc_i).iter_mut().take(loc_i + 1) {
                        *v *= inv_sw;
                    }
                }
            }
            r_chols.push(l_b);
        }
    }

    let apply_rinv_mat = |a: &DenseMatrix| -> Result<DenseMatrix, MixedLmError> {
        let cols = a.cols;
        let mut out = DenseMatrix::zeros(n, cols);
        if ws.pure_id_r {
            let inv_s2 = 1.0 / fit.sigma2_resid.max(1e-15);
            for (i, &weight) in ws.eff_weights.iter().enumerate() {
                let scale = weight * inv_s2;
                let src = a.row(i);
                let dst = out.row_mut(i);
                for c in 0..cols {
                    dst[c] = src[c] * scale;
                }
            }
        } else {
            for (blk, l_b) in ws.rep_blocks.iter().zip(r_chols.iter()) {
                let m = blk.obs_indices.len();
                let mut a_b = DenseMatrix::zeros(m, cols);
                for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                    a_b.row_mut(r).copy_from_slice(a.row(obs_i));
                }
                let sol = DenseMatrix::chol_solve_mat(l_b, &a_b)?;
                for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                    out.row_mut(obs_i).copy_from_slice(sol.row(r));
                }
            }
        }
        Ok(out)
    };

    // Build M = Lambda^T * (Z^T R^{-1} Z) * Lambda + I using sparse Cholesky
    let z_dense_rinv_z = if q_u > 0 {
        let mut z_mat = ws.z_csc.to_dense();
        let rinv_z = apply_rinv_mat(&z_mat)?;
        let s = z_mat.transpose_mul(&rinv_z)?;
        let _ = &mut z_mat;
        Some(s)
    } else {
        None
    };

    // Assemble M = Lambda^T S Lambda + I (dense if q_u <= 1200 or sparse pattern)
    // Using sparse Cholesky on our prebuilt pattern:
    let m_chol_pattern = &ws.chol_pattern;
    let m_csc = if let Some(ref s_mat) = z_dense_rinv_z {
        let mut triplets = Vec::new();
        for i in 0..q_u {
            triplets.push((i, i, 1.0));
        }
        // Lambda^T * S * Lambda
        let mut full_lam = DenseMatrix::zeros(q_u, q_u);
        for (term, lam) in ws.g_terms.iter().zip(lam_blocks.iter()) {
            let d = term.dim;
            for lev in 0..term.num_levels {
                let off = term.offset + lev * d;
                for r in 0..d {
                    for c in 0..d {
                        full_lam.set(off + r, off + c, lam.get(r, c));
                    }
                }
            }
        }
        let m_dense = full_lam.transpose_mul(s_mat)?.matmul(&full_lam)?;
        for i in 0..q_u {
            for j in 0..q_u {
                let v = m_dense.get(i, j);
                if v != 0.0 && i != j {
                    triplets.push((i, j, v));
                } else if i == j && v != 0.0 {
                    triplets.push((i, i, v));
                }
            }
        }
        crate::sparse::SparseCsc::from_triplets(q_u, q_u, &triplets)?
    } else {
        crate::sparse::SparseCsc::zeros(0, 0)
    };
    let m_chol = m_chol_pattern.factorize(&m_csc)?;

    let apply_lam_dense = |mat: &DenseMatrix| -> DenseMatrix {
        let mut out = DenseMatrix::zeros(q_u, mat.cols);
        for (term, lam) in ws.g_terms.iter().zip(lam_blocks.iter()) {
            let d = term.dim;
            for lev in 0..term.num_levels {
                let off = term.offset + lev * d;
                for r in 0..d {
                    let dst = out.row_mut(off + r);
                    for c in 0..d {
                        let lrc = lam.get(r, c);
                        if lrc != 0.0 {
                            let src = mat.row(off + c);
                            for j in 0..mat.cols {
                                dst[j] += lrc * src[j];
                            }
                        }
                    }
                }
            }
        }
        out
    };
    let apply_lam_t_dense = |mat: &DenseMatrix| -> DenseMatrix {
        let mut out = DenseMatrix::zeros(q_u, mat.cols);
        for (term, lam) in ws.g_terms.iter().zip(lam_blocks.iter()) {
            let d = term.dim;
            for lev in 0..term.num_levels {
                let off = term.offset + lev * d;
                for c in 0..d {
                    let dst = out.row_mut(off + c);
                    for r in 0..d {
                        let lrc = lam.get(r, c);
                        if lrc != 0.0 {
                            let src = mat.row(off + r);
                            for j in 0..mat.cols {
                                dst[j] += lrc * src[j];
                            }
                        }
                    }
                }
            }
        }
        out
    };

    let apply_vinv_mat = |a: &DenseMatrix| -> Result<DenseMatrix, MixedLmError> {
        let mut b = apply_rinv_mat(a)?;
        if q_u > 0 {
            let ztb = ws.z_csc.transpose_mul_dense(&b)?;
            let lam_ztb = apply_lam_t_dense(&ztb);
            let sol = m_chol.solve_dense(&lam_ztb)?;
            let lam_sol = apply_lam_dense(&sol);
            let z_lam_sol = ws.z_csc.mul_dense(&lam_sol)?;
            let w = apply_rinv_mat(&z_lam_sol)?;
            for (dst, &src) in b.data.iter_mut().zip(w.data.iter()) {
                *dst -= src;
            }
        }
        Ok(b)
    };

    let u_mat = apply_vinv_mat(&spec.x)?;
    let zt_u = if q_u > 0 {
        ws.z_csc.transpose_mul_dense(&u_mat)?
    } else {
        DenseMatrix::zeros(0, p)
    };

    let mut a_mats = Vec::with_capacity(q);
    let mut b_mats = Vec::with_capacity(q);
    let mut p_star = Vec::with_capacity(q);

    for pk in &params {
        let a_i = match *pk {
            KrParamKind::GId { .. } | KrParamKind::GDiag { .. } | KrParamKind::GUn { .. } => {
                let term_idx = match *pk {
                    KrParamKind::GId { term_idx }
                    | KrParamKind::GDiag { term_idx, .. }
                    | KrParamKind::GUn { term_idx, .. } => term_idx,
                    _ => 0,
                };
                let term = &ws.g_terms[term_idx];
                let d_mat = g_deriv_matrix(pk, term.dim);
                let mut dz = DenseMatrix::zeros(q_u, p);
                for lev in 0..term.num_levels {
                    let off = term.offset + lev * term.dim;
                    for r in 0..term.dim {
                        let dst = dz.row_mut(off + r);
                        for c in 0..term.dim {
                            let drc = d_mat.get(r, c);
                            if drc != 0.0 {
                                let src = zt_u.row(off + c);
                                for j in 0..p {
                                    dst[j] += drc * src[j];
                                }
                            }
                        }
                    }
                }
                ws.z_csc.mul_dense(&dz)?
            }
            KrParamKind::RId => {
                let mut out = DenseMatrix::zeros(n, p);
                for (i, &weight) in ws.eff_weights.iter().enumerate() {
                    let inv_w = 1.0 / weight;
                    let src = u_mat.row(i);
                    let dst = out.row_mut(i);
                    for j in 0..p {
                        dst[j] = src[j] * inv_w;
                    }
                }
                out
            }
            KrParamKind::RRepeated { param_idx } => {
                let mut out = DenseMatrix::zeros(n, p);
                for blk in &ws.rep_blocks {
                    let m = blk.obs_indices.len();
                    let d1_all = ws.rep_cov_type.deriv1_submatrix(
                        ws.rep_dim,
                        &fit.r_theta,
                        &blk.visit_indices,
                        blk.coords.as_deref(),
                    )?;
                    let mut d1 = d1_all[param_idx].clone();
                    for (ra, &oa) in blk.obs_indices.iter().enumerate() {
                        let wa = ws.eff_weights[oa].sqrt();
                        for (rb, &ob) in blk.obs_indices.iter().enumerate() {
                            d1.set(ra, rb, d1.get(ra, rb) / (wa * ws.eff_weights[ob].sqrt()));
                        }
                    }
                    let mut u_b = DenseMatrix::zeros(m, p);
                    for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                        u_b.row_mut(r).copy_from_slice(u_mat.row(obs_i));
                    }
                    let du = d1.matmul(&u_b)?;
                    for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                        out.row_mut(obs_i).copy_from_slice(du.row(r));
                    }
                }
                out
            }
        };
        p_star.push(u_mat.transpose_mul(&a_i)?);
        b_mats.push(apply_vinv_mat(&a_i)?);
        a_mats.push(a_i);
    }

    let mut q_mats = vec![vec![DenseMatrix::zeros(p, p); q]; q];
    for i in 0..q {
        for j in 0..=i {
            let qij = a_mats[i].transpose_mul(&b_mats[j])?;
            if i == j {
                q_mats[i][j] = qij;
            } else {
                q_mats[j][i] = qij.transpose();
                q_mats[i][j] = qij;
            }
        }
    }

    // Exact tr(V^{-1} V_i V^{-1} V_j) via M^{-1} and Z^T V^{-1} Z without N x N matrices
    let m_inv = m_chol.dense_inverse()?;
    let m_inv2 = m_inv.matmul(&m_inv)?;
    let mut tr_vv = DenseMatrix::zeros(q, q);

    if ws.pure_id_r {
        let inv_s2 = 1.0 / fit.sigma2_resid.max(1e-15);
        let s_mat = z_dense_rinv_z
            .as_ref()
            .cloned()
            .unwrap_or_else(|| DenseMatrix::zeros(0, 0));
        let lam_dense = if q_u > 0 {
            let mut l = DenseMatrix::zeros(q_u, q_u);
            for (term, lam) in ws.g_terms.iter().zip(lam_blocks.iter()) {
                let d = term.dim;
                for lev in 0..term.num_levels {
                    let off = term.offset + lev * d;
                    for r in 0..d {
                        for c in 0..d {
                            l.set(off + r, off + c, lam.get(r, c));
                        }
                    }
                }
            }
            l
        } else {
            DenseMatrix::zeros(0, 0)
        };
        let s_lam = s_mat.matmul(&lam_dense)?;
        let k_z = if q_u > 0 {
            let mid = s_lam.matmul(&m_inv)?.matmul(&s_lam.transpose())?;
            let mut kz = s_mat.clone();
            for (dst, &src) in kz.data.iter_mut().zip(mid.data.iter()) {
                *dst -= src;
            }
            kz
        } else {
            DenseMatrix::zeros(0, 0)
        };
        let k_z2_r = if q_u > 0 {
            let mut m12 = m_inv.clone();
            for (dst, &src) in m12.data.iter_mut().zip(m_inv2.data.iter()) {
                *dst += src;
            }
            let mid = s_lam.matmul(&m12)?.matmul(&s_lam.transpose())?;
            let mut kz2 = s_mat;
            for (dst, &src) in kz2.data.iter_mut().zip(mid.data.iter()) {
                *dst -= src;
            }
            for v in &mut kz2.data {
                *v *= inv_s2;
            }
            kz2
        } else {
            DenseMatrix::zeros(0, 0)
        };

        let mut tr_m2 = 0.0;
        for v in &m_inv.data {
            tr_m2 += v * v;
        }

        for i in 0..q {
            for j in 0..=i {
                let val = match (&params[i], &params[j]) {
                    (KrParamKind::RId, KrParamKind::RId) => {
                        inv_s2 * inv_s2 * ((n - q_u) as f64 + tr_m2)
                    }
                    (KrParamKind::RId, pk_g) | (pk_g, KrParamKind::RId) => {
                        let term_idx = match *pk_g {
                            KrParamKind::GId { term_idx }
                            | KrParamKind::GDiag { term_idx, .. }
                            | KrParamKind::GUn { term_idx, .. } => term_idx,
                            _ => 0,
                        };
                        let term = &ws.g_terms[term_idx];
                        let d_mat = g_deriv_matrix(pk_g, term.dim);
                        let mut tr = 0.0;
                        for lev in 0..term.num_levels {
                            let off = term.offset + lev * term.dim;
                            for r in 0..term.dim {
                                for c in 0..term.dim {
                                    tr += k_z2_r.get(off + r, off + c) * d_mat.get(c, r);
                                }
                            }
                        }
                        tr
                    }
                    (pk_a, pk_b) => {
                        // tr(K_z G_i K_z G_j)
                        let ti_a = match *pk_a {
                            KrParamKind::GId { term_idx }
                            | KrParamKind::GDiag { term_idx, .. }
                            | KrParamKind::GUn { term_idx, .. } => term_idx,
                            _ => 0,
                        };
                        let ti_b = match *pk_b {
                            KrParamKind::GId { term_idx }
                            | KrParamKind::GDiag { term_idx, .. }
                            | KrParamKind::GUn { term_idx, .. } => term_idx,
                            _ => 0,
                        };
                        let ta = &ws.g_terms[ti_a];
                        let tb = &ws.g_terms[ti_b];
                        let da = g_deriv_matrix(pk_a, ta.dim);
                        let db = g_deriv_matrix(pk_b, tb.dim);
                        // Compute K_z * G_a (nonzeros only on term a columns)
                        let mut tr = 0.0;
                        for la in 0..ta.num_levels {
                            let off_a = ta.offset + la * ta.dim;
                            for lb in 0..tb.num_levels {
                                let off_b = tb.offset + lb * tb.dim;
                                // sum_{ra, ca, rb, cb} K_z[off_a+ca, off_b+rb] * db[rb, cb] * K_z[off_b+cb, off_a+ra] * da[ra, ca]
                                for ra in 0..ta.dim {
                                    for ca in 0..ta.dim {
                                        let da_val = da.get(ra, ca);
                                        if da_val == 0.0 {
                                            continue;
                                        }
                                        for rb in 0..tb.dim {
                                            for cb in 0..tb.dim {
                                                let db_val = db.get(rb, cb);
                                                if db_val == 0.0 {
                                                    continue;
                                                }
                                                tr += k_z.get(off_a + ca, off_b + rb)
                                                    * db_val
                                                    * k_z.get(off_b + cb, off_a + ra)
                                                    * da_val;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        tr
                    }
                };
                tr_vv.set(i, j, val);
                tr_vv.set(j, i, val);
            }
        }
    } else {
        // General crossed + repeated R: build Woodbury trace context ONCE and compute tr(V^{-1} V_i V^{-1} V_j)
        let wt_ctx = WoodburyTraceCtx::build(ws, &lam_blocks, &m_inv, &r_chols)?;
        let eye = DenseMatrix::identity(n);
        let mut vinv_vi_list = Vec::with_capacity(q);
        for pk in &params {
            let vi = wt_ctx.apply_v_kind(fit, ws, pk, &eye)?;
            vinv_vi_list.push(wt_ctx.apply_vinv_col(&vi)?);
        }
        for i in 0..q {
            for j in 0..=i {
                let val = vinv_vi_list[i].trace_product(&vinv_vi_list[j])?;
                tr_vv.set(i, j, val);
                tr_vv.set(j, i, val);
            }
        }

        let phi = &fit.phi;
        let mut info = DenseMatrix::zeros(q, q);
        for i in 0..q {
            let phi_pi = phi.matmul(&p_star[i])?;
            for j in 0..=i {
                let tr_q = phi.trace_product(&q_mats[i][j])?;
                let phi_pj = phi.matmul(&p_star[j])?;
                let tr_pp = phi_pi.trace_product(&phi_pj)?;
                let val = 0.5 * (tr_vv.get(i, j) - 2.0 * tr_q + tr_pp);
                info.set(i, j, val);
                info.set(j, i, val);
            }
        }
        let (w, _) = info.sym_spd_pinv(1e-12)?;

        let mut r_mats = if kr2 {
            vec![vec![DenseMatrix::zeros(p, p); q]; q]
        } else {
            Vec::new()
        };
        let mut tr_v_d2_v_d1 = if kr2 {
            vec![vec![vec![0.0; q]; q]; q]
        } else {
            Vec::new()
        };

        if kr2 {
            let r_offset = params
                .iter()
                .position(|pk| matches!(pk, KrParamKind::RRepeated { .. }))
                .unwrap_or(q);
            let q_r = q.saturating_sub(r_offset);
            let mut d2_blocks_all = Vec::with_capacity(ws.rep_blocks.len());
            for blk in &ws.rep_blocks {
                let d2_all = ws.rep_cov_type.deriv2_submatrix(
                    ws.rep_dim,
                    &fit.r_theta,
                    &blk.visit_indices,
                    blk.coords.as_deref(),
                )?;
                d2_blocks_all.push(d2_all);
            }

            for k1 in 0..q_r {
                for k2 in 0..=k1 {
                    let mut d2_full = DenseMatrix::zeros(n, n);
                    let mut any_nz = false;
                    for (blk, d2_all) in ws.rep_blocks.iter().zip(d2_blocks_all.iter()) {
                        let d2 = &d2_all[k1][k2];
                        if d2.data.iter().all(|&v| v == 0.0) {
                            continue;
                        }
                        any_nz = true;
                        for (ra, &oa) in blk.obs_indices.iter().enumerate() {
                            let wa = ws.eff_weights[oa].sqrt();
                            for (rb, &ob) in blk.obs_indices.iter().enumerate() {
                                let val = d2.get(ra, rb) / (wa * ws.eff_weights[ob].sqrt());
                                if val != 0.0 {
                                    d2_full.set(oa, ob, val);
                                }
                            }
                        }
                    }
                    if !any_nz {
                        continue;
                    }
                    let d2_u = d2_full.matmul(&u_mat)?;
                    let rij = u_mat.transpose_mul(&d2_u)?;
                    r_mats[r_offset + k1][r_offset + k2] = rij.clone();
                    if k1 != k2 {
                        r_mats[r_offset + k2][r_offset + k1] = rij.clone();
                    }

                    let vinv_d2 = wt_ctx.apply_vinv_col(&d2_full)?;
                    let phi_rij = phi.matmul(&rij)?;
                    for m_k in 0..q {
                        let tr_full = vinv_d2.trace_product(&vinv_vi_list[m_k])?;
                        let tr_q = phi.trace_product(&d2_u.transpose_mul(&b_mats[m_k])?)?;
                        let phi_pm = phi.matmul(&p_star[m_k])?;
                        let tr_proj = phi_rij.trace_product(&phi_pm)?;
                        let val = tr_full - 2.0 * tr_q + tr_proj;
                        tr_v_d2_v_d1[m_k][r_offset + k1][r_offset + k2] = val;
                        if k1 != k2 {
                            tr_v_d2_v_d1[m_k][r_offset + k2][r_offset + k1] = val;
                        }
                    }
                }
            }
        }

        return finalize_kr_precompute(phi, &w, &p_star, &q_mats, &r_mats, &tr_v_d2_v_d1, kr2);
    }

    let phi = &fit.phi;
    let mut info = DenseMatrix::zeros(q, q);
    for i in 0..q {
        let phi_pi = phi.matmul(&p_star[i])?;
        for j in 0..=i {
            let tr_q = phi.trace_product(&q_mats[i][j])?;
            let phi_pj = phi.matmul(&p_star[j])?;
            let tr_pp = phi_pi.trace_product(&phi_pj)?;
            let val = 0.5 * (tr_vv.get(i, j) - 2.0 * tr_q + tr_pp);
            info.set(i, j, val);
            info.set(j, i, val);
        }
    }
    let (w, _) = info.sym_spd_pinv(1e-12)?;

    let r_mats = if kr2 {
        vec![vec![DenseMatrix::zeros(p, p); q]; q]
    } else {
        Vec::new()
    };
    let tr_v_d2_v_d1 = if kr2 {
        vec![vec![vec![0.0; q]; q]; q]
    } else {
        Vec::new()
    };

    finalize_kr_precompute(phi, &w, &p_star, &q_mats, &r_mats, &tr_v_d2_v_d1, kr2)
}

struct WoodburyTraceCtx<'a> {
    n: usize,
    q_u: usize,
    pz: DenseMatrix,
    m_inv: &'a DenseMatrix,
    r_chols: &'a [DenseMatrix],
    rep_blocks: &'a [crate::lmm::RepBlock],
}

impl<'a> WoodburyTraceCtx<'a> {
    fn build(
        ws: &'a SparseWorkspace,
        lam_blocks: &[DenseMatrix],
        m_inv: &'a DenseMatrix,
        r_chols: &'a [DenseMatrix],
    ) -> Result<Self, MixedLmError> {
        let n = ws.n;
        let q_u = ws.q_u;
        let z_dense = ws.z_csc.to_dense();
        let mut lam_dense = DenseMatrix::zeros(q_u, q_u);
        for (term, lam) in ws.g_terms.iter().zip(lam_blocks.iter()) {
            let d = term.dim;
            for lev in 0..term.num_levels {
                let off = term.offset + lev * d;
                for r in 0..d {
                    for c in 0..d {
                        lam_dense.set(off + r, off + c, lam.get(r, c));
                    }
                }
            }
        }
        let z_lam = z_dense.matmul(&lam_dense)?;
        let mut pz = DenseMatrix::zeros(n, q_u);
        for (blk, l_b) in ws.rep_blocks.iter().zip(r_chols.iter()) {
            let m = blk.obs_indices.len();
            let mut sub = DenseMatrix::zeros(m, q_u);
            for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                sub.row_mut(r).copy_from_slice(z_lam.row(obs_i));
            }
            let sol = DenseMatrix::chol_solve_mat(l_b, &sub)?;
            for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                pz.row_mut(obs_i).copy_from_slice(sol.row(r));
            }
        }
        Ok(Self {
            n,
            q_u,
            pz,
            m_inv,
            r_chols,
            rep_blocks: &ws.rep_blocks,
        })
    }

    fn apply_v_kind(
        &self,
        fit: &LmmFit,
        ws: &SparseWorkspace,
        pk: &KrParamKind,
        rhs: &DenseMatrix,
    ) -> Result<DenseMatrix, MixedLmError> {
        let cols = rhs.cols;
        match *pk {
            KrParamKind::GId { .. } | KrParamKind::GDiag { .. } | KrParamKind::GUn { .. } => {
                let term_idx = match *pk {
                    KrParamKind::GId { term_idx }
                    | KrParamKind::GDiag { term_idx, .. }
                    | KrParamKind::GUn { term_idx, .. } => term_idx,
                    _ => 0,
                };
                let term = &ws.g_terms[term_idx];
                let d_mat = g_deriv_matrix(pk, term.dim);
                let zt_r = ws.z_csc.transpose_mul_dense(rhs)?;
                let mut dz = DenseMatrix::zeros(self.q_u, cols);
                for lev in 0..term.num_levels {
                    let off = term.offset + lev * term.dim;
                    for r in 0..term.dim {
                        let dst = dz.row_mut(off + r);
                        for c in 0..term.dim {
                            let drc = d_mat.get(r, c);
                            if drc != 0.0 {
                                let src = zt_r.row(off + c);
                                for j in 0..cols {
                                    dst[j] += drc * src[j];
                                }
                            }
                        }
                    }
                }
                ws.z_csc.mul_dense(&dz)
            }
            KrParamKind::RRepeated { param_idx } => {
                let mut out = DenseMatrix::zeros(self.n, cols);
                for blk in self.rep_blocks {
                    let m = blk.obs_indices.len();
                    let d1_all = ws.rep_cov_type.deriv1_submatrix(
                        ws.rep_dim,
                        &fit.r_theta,
                        &blk.visit_indices,
                        blk.coords.as_deref(),
                    )?;
                    let mut d1 = d1_all[param_idx].clone();
                    for (ra, &oa) in blk.obs_indices.iter().enumerate() {
                        let wa = ws.eff_weights[oa].sqrt();
                        for (rb, &ob) in blk.obs_indices.iter().enumerate() {
                            d1.set(ra, rb, d1.get(ra, rb) / (wa * ws.eff_weights[ob].sqrt()));
                        }
                    }
                    let mut r_b = DenseMatrix::zeros(m, cols);
                    for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                        r_b.row_mut(r).copy_from_slice(rhs.row(obs_i));
                    }
                    let prod = d1.matmul(&r_b)?;
                    for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                        out.row_mut(obs_i).copy_from_slice(prod.row(r));
                    }
                }
                Ok(out)
            }
            KrParamKind::RId => Ok(rhs.clone()),
        }
    }

    fn apply_vinv_col(&self, rhs: &DenseMatrix) -> Result<DenseMatrix, MixedLmError> {
        let mut b = DenseMatrix::zeros(self.n, rhs.cols);
        for (blk, l_b) in self.rep_blocks.iter().zip(self.r_chols.iter()) {
            let m = blk.obs_indices.len();
            let mut r_b = DenseMatrix::zeros(m, rhs.cols);
            for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                r_b.row_mut(r).copy_from_slice(rhs.row(obs_i));
            }
            let sol = DenseMatrix::chol_solve_mat(l_b, &r_b)?;
            for (r, &obs_i) in blk.obs_indices.iter().enumerate() {
                b.row_mut(obs_i).copy_from_slice(sol.row(r));
            }
        }
        if self.q_u > 0 {
            let pzt_r = self.pz.transpose_mul(rhs)?;
            let corr = self.pz.matmul(&self.m_inv.matmul(&pzt_r)?)?;
            for (dst, &src) in b.data.iter_mut().zip(corr.data.iter()) {
                *dst -= src;
            }
        }
        Ok(b)
    }
}

fn finalize_kr_precompute(
    phi: &DenseMatrix,
    w: &DenseMatrix,
    p_star: &[DenseMatrix],
    q_mats: &[Vec<DenseMatrix>],
    r_mats: &[Vec<DenseMatrix>],
    tr_v_d2_v_d1: &[Vec<Vec<f64>>],
    kr2: bool,
) -> Result<KrPrecompute, MixedLmError> {
    let p = phi.rows;
    let q = p_star.len();
    let mut inner = DenseMatrix::zeros(p, p);
    for i in 0..q {
        let pi_phi = p_star[i].matmul(phi)?;
        for j in 0..q {
            let wij = w.get(i, j);
            if wij == 0.0 {
                continue;
            }
            let pi_phi_pj = pi_phi.matmul(&p_star[j])?;
            for r in 0..p {
                for c in 0..p {
                    let mut term = q_mats[i][j].get(r, c) - pi_phi_pj.get(r, c);
                    if kr2 && !r_mats.is_empty() {
                        term -= 0.25 * r_mats[i][j].get(r, c);
                    }
                    inner.add_assign(r, c, 2.0 * wij * term);
                }
            }
        }
    }

    if kr2 && !tr_v_d2_v_d1.is_empty() {
        let mut s_m = vec![0.0; q];
        for (m_k, sm) in s_m.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (i, row_i) in tr_v_d2_v_d1[m_k].iter().enumerate() {
                for (j, &tval) in row_i.iter().enumerate() {
                    acc += w.get(i, j) * tval;
                }
            }
            *sm = acc;
        }
        let w_s = w.matvec(&s_m)?;
        for l in 0..q {
            let coef = 0.25 * w_s[l];
            for k in 0..(p * p) {
                inner.data[k] += coef * p_star[l].data[k];
            }
        }
    }

    let phi_inner = phi.matmul(&inner)?;
    let lambda_kr = phi_inner.matmul(phi)?;
    let mut phi_a = phi.clone();
    for k in 0..(p * p) {
        phi_a.data[k] += lambda_kr.data[k];
    }
    phi_a.symmetrize()?;
    if phi_a.cholesky().is_err() {
        phi_a = phi.clone();
    }

    Ok(KrPrecompute {
        phi: phi.clone(),
        phi_a,
        p_star: p_star.to_vec(),
        w: w.clone(),
    })
}

fn satterthwaite_ddf(
    l_mat: &DenseMatrix,
    phi: &DenseMatrix,
    p_star: &[DenseMatrix],
    w: &DenseMatrix,
    fallback_df: f64,
) -> Result<(f64, usize), MixedLmError> {
    let l_phi_lt = l_mat.matmul(phi)?.matmul(&l_mat.transpose())?;
    let (evals, evecs) = l_phi_lt.sym_eigen()?;
    let max_eval = evals.iter().copied().fold(0.0_f64, f64::max);
    if max_eval <= 1e-14 {
        return Ok((fallback_df, 0));
    }
    let cutoff = 1e-12 * max_eval;
    let q = p_star.len();

    let mut dphi = Vec::with_capacity(q);
    for pm in p_star {
        dphi.push(phi.matmul(pm)?.matmul(phi)?);
    }

    let mut nu_list = Vec::new();
    for (k, &lam) in evals.iter().enumerate() {
        if lam <= cutoff {
            continue;
        }
        let ek: Vec<f64> = (0..l_mat.rows).map(|r| evecs.get(r, k)).collect();
        let ck = l_mat.transpose_matvec(&ek)?;
        let mut grad = vec![0.0; q];
        for m in 0..q {
            let dphi_ck = dphi[m].matvec(&ck)?;
            grad[m] = dot(&ck, &dphi_ck);
        }
        let w_grad = w.matvec(&grad)?;
        let denom = dot(&grad, &w_grad);
        if denom > 1e-16 * lam * lam {
            let nu_k = (2.0 * lam * lam / denom).clamp(1.0, 1e6);
            nu_list.push(nu_k);
        } else {
            nu_list.push(fallback_df);
        }
    }

    let rank = nu_list.len();
    if rank == 0 {
        return Ok((fallback_df, 0));
    }
    if rank == 1 {
        return Ok((nu_list[0], 1));
    }
    let mut e_sum = 0.0;
    for &nu_m in &nu_list {
        if nu_m <= 2.001 {
            return Ok((nu_list.iter().copied().fold(f64::INFINITY, f64::min), rank));
        }
        e_sum += nu_m / (nu_m - 2.0);
    }
    let rf = rank as f64;
    if e_sum <= rf + 1e-12 {
        return Ok((fallback_df, rank));
    }
    let ddf = (2.0 * e_sum / (e_sum - rf)).clamp(1.0, 1e6);
    Ok((ddf, rank))
}

fn kr_f_test(
    l_mat: &DenseMatrix,
    beta: &[f64],
    kr: &KrPrecompute,
    fallback_df: f64,
) -> Result<(f64, usize, f64, f64, f64), MixedLmError> {
    let p = beta.len();
    let q = kr.p_star.len();
    let l_beta = l_mat.matvec(beta)?;
    let l_phi_a_lt = l_mat.matmul(&kr.phi_a)?.matmul(&l_mat.transpose())?;
    let (pinv_s, rank) = l_phi_a_lt.sym_spd_pinv(1e-12)?;
    if rank == 0 {
        return Err(MixedLmError::SingularMatrix(
            "contrast matrix L has zero rank under Phi_A".to_string(),
        ));
    }
    let pinv_l_beta = pinv_s.matvec(&l_beta)?;
    let unscaled_f = (dot(&l_beta, &pinv_l_beta) / (rank as f64)).max(0.0);

    let theta_mat = l_mat.transpose_mul(&pinv_s)?.matmul(l_mat)?;
    let mut m_mats = Vec::with_capacity(q);
    let mut tr_m = vec![0.0; q];
    for (i, tr_val) in tr_m.iter_mut().enumerate() {
        let mi = theta_mat
            .matmul(&kr.phi)?
            .matmul(&kr.p_star[i])?
            .matmul(&kr.phi)?;
        let mut tr = 0.0;
        for r in 0..p {
            tr += mi.get(r, r);
        }
        *tr_val = tr;
        m_mats.push(mi);
    }

    let mut a1 = 0.0;
    let mut a2 = 0.0;
    for i in 0..q {
        for j in 0..q {
            let wij = kr.w.get(i, j);
            if wij == 0.0 {
                continue;
            }
            a1 += wij * tr_m[i] * tr_m[j];
            let tr_ij = m_mats[i].trace_product(&m_mats[j])?;
            a2 += wij * tr_ij;
        }
    }

    let lf = rank as f64;
    if a2 <= 1e-14 {
        let ddf = fallback_df.min(1e6);
        return Ok((1.0, rank, ddf, unscaled_f, unscaled_f));
    }

    let b = (a1 + 6.0 * a2) / (2.0 * lf);
    let g_val = ((lf + 1.0) * a1 - (lf + 4.0) * a2) / ((lf + 2.0) * a2);
    let denom_c = 3.0 * lf + 2.0 * (1.0 - g_val);
    let (e_star, v_star) = if denom_c.abs() > 1e-12 {
        let c1 = g_val / denom_c;
        let c2 = (lf - g_val) / denom_c;
        let c3 = (lf + 2.0 - g_val) / denom_c;
        let d1 = 1.0 - c2 * b;
        let d2 = 1.0 - c3 * b;
        let d_e = 1.0 - a2 / lf;
        if d1 > 1e-6 && d2 > 1e-6 && d_e > 1e-6 && (1.0 + c1 * b) > 0.0 {
            let e_s = 1.0 / d_e;
            let v_s = (2.0 / lf) * (1.0 + c1 * b) / (d1 * d1 * d2);
            (e_s, v_s)
        } else {
            (1.0 + a2 / lf, (2.0 / lf) * (1.0 + b))
        }
    } else {
        (1.0 + a2 / lf, (2.0 / lf) * (1.0 + b))
    };

    let rho = (lf * v_star) / (2.0 * e_star * e_star);
    if rho <= 1.0 + 1e-12 {
        let ddf = fallback_df.min(1e6);
        return Ok((1.0, rank, ddf, unscaled_f, unscaled_f));
    }
    let ddf = (4.0 + (lf + 2.0) / (rho - 1.0)).clamp(1.0, 1e6);
    let lambda = if rank == 1 {
        1.0
    } else {
        (ddf / ((ddf - 2.0).max(1e-3) * e_star)).clamp(0.1, 2.0)
    };
    let scaled_f = (lambda * unscaled_f).max(0.0);
    Ok((lambda, rank, ddf, unscaled_f, scaled_f))
}

/// Evaluates an `ESTIMATE` linear combination `l^T beta` with specified `DdfMethod`.
pub fn estimate(
    fit: &LmmFit,
    label: &str,
    l_vec: &[f64],
    ddf_method: DdfMethod,
    alpha: f64,
) -> Result<EstimateResult, MixedLmError> {
    let kr_opt = match ddf_method {
        DdfMethod::Residual => None,
        DdfMethod::Satterthwaite | DdfMethod::KenwardRoger => Some(compute_kr(fit, false)?),
        DdfMethod::KenwardRoger2 => Some(compute_kr(fit, true)?),
    };
    estimate_with_kr(fit, label, l_vec, ddf_method, kr_opt.as_ref(), alpha)
}

/// Evaluates an `ESTIMATE` using a precomputed `KrPrecompute`.
pub fn estimate_with_kr(
    fit: &LmmFit,
    label: &str,
    l_vec: &[f64],
    ddf_method: DdfMethod,
    kr_pre: Option<&KrPrecompute>,
    alpha: f64,
) -> Result<EstimateResult, MixedLmError> {
    let p = fit.beta.len();
    if l_vec.len() != p {
        return Err(MixedLmError::InvalidInput(format!(
            "estimate l_vec length {} does not match beta length {p}",
            l_vec.len()
        )));
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(MixedLmError::InvalidInput(format!(
            "alpha must lie in (0, 1), got {alpha}"
        )));
    }
    let est = dot(l_vec, &fit.beta);
    let cov_mat = match ddf_method {
        DdfMethod::KenwardRoger | DdfMethod::KenwardRoger2 => {
            &kr_pre
                .ok_or_else(|| MixedLmError::InvalidInput("missing KrPrecompute".to_string()))?
                .phi_a
        }
        _ => &fit.phi,
    };
    let cov_l = cov_mat.matvec(l_vec)?;
    let var = dot(l_vec, &cov_l).max(0.0);
    let se = var.sqrt();

    let res_df = (fit.spec.y.len().saturating_sub(p)).max(1) as f64;
    let l_row = DenseMatrix::from_vec(1, p, l_vec.to_vec())?;
    let df = match ddf_method {
        DdfMethod::Residual => res_df,
        DdfMethod::Satterthwaite => {
            let kr = kr_pre
                .ok_or_else(|| MixedLmError::InvalidInput("missing KrPrecompute".to_string()))?;
            let (d, _) = satterthwaite_ddf(&l_row, &fit.phi, &kr.p_star, &kr.w, res_df)?;
            d
        }
        DdfMethod::KenwardRoger | DdfMethod::KenwardRoger2 => {
            let kr = kr_pre
                .ok_or_else(|| MixedLmError::InvalidInput("missing KrPrecompute".to_string()))?;
            let (_, _, d, _, _) = kr_f_test(&l_row, &fit.beta, kr, res_df)?;
            d
        }
    };

    let t_stat = if se > 1e-15 { est / se } else { 0.0 };
    let p_value = if se > 1e-15 {
        t_two_sided_p(t_stat, df)
    } else {
        1.0
    };
    let crit = t_ppf(1.0 - 0.5 * alpha, df)?;
    Ok(EstimateResult {
        label: label.to_string(),
        estimate: est,
        se,
        df,
        t_stat,
        p_value,
        lower_ci: est - crit * se,
        upper_ci: est + crit * se,
    })
}

/// Evaluates a multi-row `CONTRAST` hypothesis test `L * beta = 0` with specified `DdfMethod`.
pub fn contrast(
    fit: &LmmFit,
    label: &str,
    l_mat: &DenseMatrix,
    ddf_method: DdfMethod,
) -> Result<ContrastResult, MixedLmError> {
    let kr_opt = match ddf_method {
        DdfMethod::Residual => None,
        DdfMethod::Satterthwaite | DdfMethod::KenwardRoger => Some(compute_kr(fit, false)?),
        DdfMethod::KenwardRoger2 => Some(compute_kr(fit, true)?),
    };
    contrast_with_kr(fit, label, l_mat, ddf_method, kr_opt.as_ref())
}

/// Evaluates a multi-row `CONTRAST` using a precomputed `KrPrecompute`.
pub fn contrast_with_kr(
    fit: &LmmFit,
    label: &str,
    l_mat: &DenseMatrix,
    ddf_method: DdfMethod,
    kr_pre: Option<&KrPrecompute>,
) -> Result<ContrastResult, MixedLmError> {
    let p = fit.beta.len();
    if l_mat.cols != p || l_mat.rows == 0 {
        return Err(MixedLmError::InvalidInput(format!(
            "contrast matrix L must be R x {p} with R >= 1"
        )));
    }
    let res_df = (fit.spec.y.len().saturating_sub(p)).max(1) as f64;
    let (scale_lambda, ndf, ddf, unscaled_f, f_stat) = match ddf_method {
        DdfMethod::KenwardRoger | DdfMethod::KenwardRoger2 => {
            let kr = kr_pre
                .ok_or_else(|| MixedLmError::InvalidInput("missing KrPrecompute".to_string()))?;
            kr_f_test(l_mat, &fit.beta, kr, res_df)?
        }
        DdfMethod::Satterthwaite => {
            let kr = kr_pre
                .ok_or_else(|| MixedLmError::InvalidInput("missing KrPrecompute".to_string()))?;
            let (ddf, rank) = satterthwaite_ddf(l_mat, &fit.phi, &kr.p_star, &kr.w, res_df)?;
            let l_beta = l_mat.matvec(&fit.beta)?;
            let l_phi_lt = l_mat.matmul(&fit.phi)?.matmul(&l_mat.transpose())?;
            let (pinv_s, r_eff) = l_phi_lt.sym_spd_pinv(1e-12)?;
            let ndf = rank.max(r_eff).max(1);
            let f0 = (dot(&l_beta, &pinv_s.matvec(&l_beta)?) / (ndf as f64)).max(0.0);
            (1.0, ndf, ddf, f0, f0)
        }
        DdfMethod::Residual => {
            let l_beta = l_mat.matvec(&fit.beta)?;
            let l_phi_lt = l_mat.matmul(&fit.phi)?.matmul(&l_mat.transpose())?;
            let (pinv_s, rank) = l_phi_lt.sym_spd_pinv(1e-12)?;
            let ndf = rank.max(1);
            let f0 = (dot(&l_beta, &pinv_s.matvec(&l_beta)?) / (ndf as f64)).max(0.0);
            (1.0, ndf, res_df, f0, f0)
        }
    };
    let p_value = f_sf(f_stat, ndf as f64, ddf);
    Ok(ContrastResult {
        label: label.to_string(),
        ndf,
        ddf,
        scale_lambda,
        f_stat,
        unscaled_f,
        p_value,
    })
}
