//! G-side and R-side covariance structures (`ID`/`VC`, `DIAG`, `UN`, `CS`, `AR(1)`, `ARH(1)`, `TOEP`, `SP(POW)`).

use crate::error::MixedLmError;
use crate::linalg::DenseMatrix;

/// Supported G-side and R-side covariance structures (SPSS `MIXED` / SAS `PROC MIXED` / `lme4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CovType {
    /// Scaled identity / Variance Components (`sigma^2 * I_m`). Alias: `ID`, `VC`.
    Id,
    /// Diagonal heterogeneous variances (`diag(sigma_1^2, ..., sigma_m^2)`), e.g., uncorrelated random slopes.
    Diag,
    /// Unstructured symmetric positive definite `m x m` matrix (`L * L^T` via log-Cholesky).
    Un,
    /// Compound symmetry (`sigma^2 * ((1 - rho) * I + rho * J)`).
    Cs,
    /// First-order autoregressive (`sigma^2 * rho^{|i - j|}`).
    Ar1,
    /// Heterogeneous first-order autoregressive (`sigma_i * sigma_j * rho^{|i - j|}`).
    Arh1,
    /// Stationary Toeplitz (`sigma_{|i - j|}`, guaranteed SPD via Levinson-Durbin PACF).
    Toep,
    /// Spatial power (`sigma^2 * rho^{d_{ij}}`, `rho in (0, 1)`).
    SpPow,
}

impl CovType {
    /// Parses a covariance structure name (case-insensitive).
    pub fn parse(name: &str) -> Result<Self, MixedLmError> {
        let up = name.trim().to_ascii_uppercase();
        match up.as_str() {
            "ID" | "VC" | "IDENTITY" => Ok(Self::Id),
            "DIAG" | "DIAGONAL" => Ok(Self::Diag),
            "UN" | "UNSTRUCTURED" => Ok(Self::Un),
            "CS" | "COMPOUND_SYMMETRY" => Ok(Self::Cs),
            "AR(1)" | "AR1" => Ok(Self::Ar1),
            "ARH(1)" | "ARH1" => Ok(Self::Arh1),
            "TOEP" | "TOEPLITZ" => Ok(Self::Toep),
            "SP(POW)" | "SPPOW" | "SP_POW" => Ok(Self::SpPow),
            _ => Err(MixedLmError::InvalidInput(format!(
                "unsupported covariance structure: '{name}'"
            ))),
        }
    }

    /// Canonical label string.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Id => "ID",
            Self::Diag => "DIAG",
            Self::Un => "UN",
            Self::Cs => "CS",
            Self::Ar1 => "AR(1)",
            Self::Arh1 => "ARH(1)",
            Self::Toep => "TOEP",
            Self::SpPow => "SP(POW)",
        }
    }

    /// Number of unconstrained optimization parameters `theta` for a block of dimension `dim`.
    pub fn num_params(&self, dim: usize) -> Result<usize, MixedLmError> {
        if dim == 0 {
            return Err(MixedLmError::InvalidInput(
                "covariance block dimension must be >= 1".to_string(),
            ));
        }
        match self {
            Self::Id => Ok(1),
            Self::Diag => Ok(dim),
            Self::Un => Ok(dim * (dim + 1) / 2),
            Self::Cs | Self::Ar1 | Self::SpPow => Ok(if dim == 1 { 1 } else { 2 }),
            Self::Arh1 => Ok(if dim == 1 { 1 } else { dim + 1 }),
            Self::Toep => Ok(dim),
        }
    }

    /// Builds default unconstrained initial parameters `theta` given an initial variance scale `init_var`.
    pub fn default_theta(&self, dim: usize, init_var: f64) -> Result<Vec<f64>, MixedLmError> {
        let q = self.num_params(dim)?;
        let var = init_var.max(1e-4);
        let log_sd = 0.5 * var.ln();
        let mut theta = vec![0.0; q];
        match self {
            Self::Id => {
                theta[0] = var.ln();
            }
            Self::Diag => {
                for slot in &mut theta {
                    *slot = var.ln();
                }
            }
            Self::Un => {
                let mut idx = 0;
                for i in 0..dim {
                    for j in 0..=i {
                        theta[idx] = if i == j { log_sd } else { 0.0 };
                        idx += 1;
                    }
                }
            }
            Self::Cs => {
                theta[0] = var.ln();
                if dim > 1 {
                    theta[1] = 0.0;
                }
            }
            Self::Ar1 => {
                theta[0] = var.ln();
                if dim > 1 {
                    theta[1] = 0.3_f64.atanh();
                }
            }
            Self::Arh1 => {
                for slot in theta.iter_mut().take(dim) {
                    *slot = var.ln();
                }
                if dim > 1 {
                    theta[dim] = 0.3_f64.atanh();
                }
            }
            Self::Toep => {
                theta[0] = var.ln();
            }
            Self::SpPow => {
                theta[0] = var.ln();
                if dim > 1 {
                    theta[1] = 0.0;
                }
            }
        }
        Ok(theta)
    }

    /// Converts unconstrained `theta` into the lower-triangular relative-covariance factor `Lambda`
    /// such that `G = Lambda * Lambda^T` (used by Bates-Maechler-Bolker-Walker sparse Cholesky).
    pub fn build_cholesky_factor(
        &self,
        dim: usize,
        theta: &[f64],
    ) -> Result<DenseMatrix, MixedLmError> {
        let q = self.num_params(dim)?;
        if theta.len() != q {
            return Err(MixedLmError::InvalidInput(format!(
                "{} expected {q} parameters for dim={dim}, got {}",
                self.label(),
                theta.len()
            )));
        }
        match self {
            Self::Id => {
                let sd = Self::safe_exp(0.5 * theta[0]);
                let mut l = DenseMatrix::zeros(dim, dim);
                for i in 0..dim {
                    l.set(i, i, sd);
                }
                Ok(l)
            }
            Self::Diag => {
                let mut l = DenseMatrix::zeros(dim, dim);
                for (i, &t) in theta.iter().enumerate().take(dim) {
                    l.set(i, i, Self::safe_exp(0.5 * t));
                }
                Ok(l)
            }
            Self::Un => {
                let mut l = DenseMatrix::zeros(dim, dim);
                let mut k = 0;
                for i in 0..dim {
                    for j in 0..=i {
                        let val = if i == j {
                            Self::safe_exp(theta[k])
                        } else {
                            theta[k]
                        };
                        l.set(i, j, val);
                        k += 1;
                    }
                }
                Ok(l)
            }
            _ => {
                let idx_all: Vec<usize> = (0..dim).collect();
                let mat = self.build_submatrix(dim, theta, &idx_all, None)?;
                mat.cholesky()
            }
        }
    }

    #[inline]
    fn cs_rho(dim: usize, raw: f64) -> f64 {
        if dim <= 1 {
            return 0.0;
        }
        let lo = -1.0 / ((dim - 1) as f64) + 1e-4;
        let hi = 1.0 - 1e-4;
        let sig = 1.0 / (1.0 + (-raw.clamp(-25.0, 25.0)).exp());
        lo + (hi - lo) * sig
    }

    #[inline]
    fn cs_drho(dim: usize, raw: f64) -> f64 {
        if dim <= 1 {
            return 0.0;
        }
        let lo = -1.0 / ((dim - 1) as f64) + 1e-4;
        let hi = 1.0 - 1e-4;
        let sig = 1.0 / (1.0 + (-raw.clamp(-25.0, 25.0)).exp());
        (hi - lo) * sig * (1.0 - sig)
    }

    #[inline]
    fn bounded_tanh(raw: f64) -> f64 {
        0.999 * raw.clamp(-12.0, 12.0).tanh()
    }

    #[inline]
    fn bounded_dtanh(raw: f64) -> f64 {
        let clamped = raw.clamp(-12.0, 12.0);
        let t = clamped.tanh();
        0.999 * (1.0 - t * t)
    }

    #[inline]
    fn bounded_sigmoid(raw: f64) -> f64 {
        let lo = 1e-5;
        let hi = 1.0 - 1e-5;
        let sig = 1.0 / (1.0 + (-raw.clamp(-20.0, 20.0)).exp());
        lo + (hi - lo) * sig
    }

    #[inline]
    fn bounded_dsigmoid(raw: f64) -> f64 {
        let lo = 1e-5;
        let hi = 1.0 - 1e-5;
        let sig = 1.0 / (1.0 + (-raw.clamp(-20.0, 20.0)).exp());
        (hi - lo) * sig * (1.0 - sig)
    }

    #[inline]
    pub(crate) fn safe_exp(raw: f64) -> f64 {
        raw.clamp(-25.0, 25.0).exp()
    }

    /// Levinson-Durbin conversion from partial autocorrelations `pacf[0..dim-1]` in `(-1, 1)`
    /// to autocorrelation sequence `r[0..dim]` (`r[0] = 1.0`). Guarantees SPD Toeplitz matrix.
    fn pacf_to_acf(pacf: &[f64]) -> Vec<f64> {
        let m = pacf.len() + 1;
        let mut acf = vec![0.0; m];
        acf[0] = 1.0;
        if m == 1 {
            return acf;
        }
        let mut phi = vec![vec![0.0; m]; m];
        for k in 1..m {
            let pkk = pacf[k - 1];
            phi[k][k] = pkk;
            for j in 1..k {
                phi[k][j] = phi[k - 1][j] - pkk * phi[k - 1][k - j];
            }
            let mut sum = 0.0;
            for j in 1..=k {
                sum += phi[k][j] * acf[k - j];
            }
            acf[k] = sum;
        }
        acf
    }

    /// Builds the `m x m` covariance matrix for the specified `indices` (visit indices in `0..dim`)
    /// or spatial coordinates `coords` (for `SP(POW)`).
    pub fn build_submatrix(
        &self,
        dim: usize,
        theta: &[f64],
        indices: &[usize],
        coords: Option<&[Vec<f64>]>,
    ) -> Result<DenseMatrix, MixedLmError> {
        let expected = self.num_params(dim)?;
        if theta.len() != expected {
            return Err(MixedLmError::InvalidInput(format!(
                "{} expected {expected} parameters for dim={dim}, got {}",
                self.label(),
                theta.len()
            )));
        }
        let m = indices.len();
        for &idx in indices {
            if idx >= dim {
                return Err(MixedLmError::InvalidInput(format!(
                    "covariance index {idx} out of bounds for dim={dim}"
                )));
            }
        }
        let mut mat = DenseMatrix::zeros(m, m);
        match self {
            Self::Id => {
                let s2 = Self::safe_exp(theta[0]);
                for i in 0..m {
                    mat.set(i, i, s2);
                }
            }
            Self::Diag => {
                let vars: Vec<f64> = theta.iter().map(|&t| Self::safe_exp(t)).collect();
                for (a, &ia) in indices.iter().enumerate() {
                    mat.set(a, a, vars[ia]);
                }
            }
            Self::Un => {
                let mut l = DenseMatrix::zeros(dim, dim);
                let mut k = 0;
                for i in 0..dim {
                    for j in 0..=i {
                        let val = if i == j {
                            Self::safe_exp(theta[k])
                        } else {
                            theta[k]
                        };
                        l.set(i, j, val);
                        k += 1;
                    }
                }
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let limit = ia.min(ib);
                        let mut sum = 0.0;
                        for c in 0..=limit {
                            sum += l.get(ia, c) * l.get(ib, c);
                        }
                        mat.set(a, b, sum);
                        mat.set(b, a, sum);
                    }
                }
            }
            Self::Cs => {
                let s2 = Self::safe_exp(theta[0]);
                let rho = if dim > 1 {
                    Self::cs_rho(dim, theta[1])
                } else {
                    0.0
                };
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let val = if ia == ib { s2 } else { s2 * rho };
                        mat.set(a, b, val);
                        mat.set(b, a, val);
                    }
                }
            }
            Self::Ar1 => {
                let s2 = Self::safe_exp(theta[0]);
                let rho = if dim > 1 {
                    Self::bounded_tanh(theta[1])
                } else {
                    0.0
                };
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let lag = ia.abs_diff(ib) as i32;
                        let val = if lag == 0 { s2 } else { s2 * rho.powi(lag) };
                        mat.set(a, b, val);
                        mat.set(b, a, val);
                    }
                }
            }
            Self::Arh1 => {
                let sds: Vec<f64> = theta[..dim]
                    .iter()
                    .map(|&v| Self::safe_exp(0.5 * v))
                    .collect();
                let rho = if dim > 1 {
                    Self::bounded_tanh(theta[dim])
                } else {
                    0.0
                };
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let lag = ia.abs_diff(ib) as i32;
                        let corr = if lag == 0 { 1.0 } else { rho.powi(lag) };
                        let val = sds[ia] * sds[ib] * corr;
                        mat.set(a, b, val);
                        mat.set(b, a, val);
                    }
                }
            }
            Self::Toep => {
                let s2 = Self::safe_exp(theta[0]);
                let pacf: Vec<f64> = theta[1..].iter().map(|&v| Self::bounded_tanh(v)).collect();
                let acf = Self::pacf_to_acf(&pacf);
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let lag = ia.abs_diff(ib);
                        let val = s2 * acf[lag];
                        mat.set(a, b, val);
                        mat.set(b, a, val);
                    }
                }
            }
            Self::SpPow => {
                let s2 = Self::safe_exp(theta[0]);
                let rho = if dim > 1 {
                    Self::bounded_sigmoid(theta[1])
                } else {
                    0.5
                };
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let dist = if let Some(pts) = coords {
                            let pa = &pts[a];
                            let pb = &pts[b];
                            pa.iter()
                                .zip(pb.iter())
                                .map(|(&x, &y)| (x - y) * (x - y))
                                .sum::<f64>()
                                .sqrt()
                        } else {
                            (ia.abs_diff(ib)) as f64
                        };
                        let val = if dist == 0.0 { s2 } else { s2 * rho.powf(dist) };
                        mat.set(a, b, val);
                        mat.set(b, a, val);
                    }
                }
            }
        }
        Ok(mat)
    }

    /// Computes first derivatives `dS / dtheta_p` for `p = 0..q`.
    pub fn deriv1_submatrix(
        &self,
        dim: usize,
        theta: &[f64],
        indices: &[usize],
        coords: Option<&[Vec<f64>]>,
    ) -> Result<Vec<DenseMatrix>, MixedLmError> {
        let q = self.num_params(dim)?;
        if theta.len() != q {
            return Err(MixedLmError::InvalidInput(
                "deriv1_submatrix parameter length mismatch".to_string(),
            ));
        }
        let m = indices.len();
        let mut out = vec![DenseMatrix::zeros(m, m); q];
        match self {
            Self::Id => {
                let s2 = Self::safe_exp(theta[0]);
                for i in 0..m {
                    out[0].set(i, i, s2);
                }
            }
            Self::Diag => {
                let vars: Vec<f64> = theta.iter().map(|&t| Self::safe_exp(t)).collect();
                for (a, &ia) in indices.iter().enumerate() {
                    out[ia].set(a, a, vars[ia]);
                }
            }
            Self::Cs => {
                let s2 = Self::safe_exp(theta[0]);
                let rho = if dim > 1 {
                    Self::cs_rho(dim, theta[1])
                } else {
                    0.0
                };
                let drho = if dim > 1 {
                    Self::cs_drho(dim, theta[1])
                } else {
                    0.0
                };
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let same = ia == ib;
                        let v0 = if same { s2 } else { s2 * rho };
                        out[0].set(a, b, v0);
                        out[0].set(b, a, v0);
                        if dim > 1 && !same {
                            let v1 = s2 * drho;
                            out[1].set(a, b, v1);
                            out[1].set(b, a, v1);
                        }
                    }
                }
            }
            Self::Ar1 => {
                let s2 = Self::safe_exp(theta[0]);
                let rho = if dim > 1 {
                    Self::bounded_tanh(theta[1])
                } else {
                    0.0
                };
                let drho = if dim > 1 {
                    Self::bounded_dtanh(theta[1])
                } else {
                    0.0
                };
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let lag = ia.abs_diff(ib) as i32;
                        let v0 = if lag == 0 { s2 } else { s2 * rho.powi(lag) };
                        out[0].set(a, b, v0);
                        out[0].set(b, a, v0);
                        if dim > 1 && lag > 0 {
                            let v1 = s2 * (lag as f64) * rho.powi(lag - 1) * drho;
                            out[1].set(a, b, v1);
                            out[1].set(b, a, v1);
                        }
                    }
                }
            }
            Self::Arh1 => {
                let sds: Vec<f64> = theta[..dim]
                    .iter()
                    .map(|&v| Self::safe_exp(0.5 * v))
                    .collect();
                let rho = if dim > 1 {
                    Self::bounded_tanh(theta[dim])
                } else {
                    0.0
                };
                let drho = if dim > 1 {
                    Self::bounded_dtanh(theta[dim])
                } else {
                    0.0
                };
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let lag = ia.abs_diff(ib) as i32;
                        let corr = if lag == 0 { 1.0 } else { rho.powi(lag) };
                        let val = sds[ia] * sds[ib] * corr;
                        if ia == ib {
                            out[ia].set(a, b, val);
                        } else {
                            out[ia].add_assign(a, b, 0.5 * val);
                            out[ia].add_assign(b, a, 0.5 * val);
                            out[ib].add_assign(a, b, 0.5 * val);
                            out[ib].add_assign(b, a, 0.5 * val);
                            if dim > 1 {
                                let dval =
                                    sds[ia] * sds[ib] * (lag as f64) * rho.powi(lag - 1) * drho;
                                out[dim].set(a, b, dval);
                                out[dim].set(b, a, dval);
                            }
                        }
                    }
                }
            }
            Self::SpPow => {
                let s2 = Self::safe_exp(theta[0]);
                let rho = if dim > 1 {
                    Self::bounded_sigmoid(theta[1])
                } else {
                    0.5
                };
                let drho = if dim > 1 {
                    Self::bounded_dsigmoid(theta[1])
                } else {
                    0.0
                };
                for (a, &ia) in indices.iter().enumerate() {
                    for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                        let dist = if let Some(pts) = coords {
                            let pa = &pts[a];
                            let pb = &pts[b];
                            pa.iter()
                                .zip(pb.iter())
                                .map(|(&x, &y)| (x - y) * (x - y))
                                .sum::<f64>()
                                .sqrt()
                        } else {
                            (ia.abs_diff(ib)) as f64
                        };
                        let v0 = if dist == 0.0 { s2 } else { s2 * rho.powf(dist) };
                        out[0].set(a, b, v0);
                        out[0].set(b, a, v0);
                        if dim > 1 && dist > 0.0 {
                            let v1 = s2 * dist * rho.powf(dist - 1.0) * drho;
                            out[1].set(a, b, v1);
                            out[1].set(b, a, v1);
                        }
                    }
                }
            }
            Self::Un => {
                let mut l = DenseMatrix::zeros(dim, dim);
                let mut param_rc = Vec::with_capacity(q);
                let mut k = 0;
                for i in 0..dim {
                    for j in 0..=i {
                        let val = if i == j {
                            Self::safe_exp(theta[k])
                        } else {
                            theta[k]
                        };
                        l.set(i, j, val);
                        param_rc.push((i, j, if i == j { val } else { 1.0 }));
                        k += 1;
                    }
                }
                for (p_idx, &(r, c, sk)) in param_rc.iter().enumerate() {
                    let mat = &mut out[p_idx];
                    for (a, &ia) in indices.iter().enumerate() {
                        for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                            let mut val = 0.0;
                            if ia == r && c <= ib {
                                val += sk * l.get(ib, c);
                            }
                            if ib == r && c <= ia {
                                val += sk * l.get(ia, c);
                            }
                            if val != 0.0 {
                                mat.set(a, b, val);
                                mat.set(b, a, val);
                            }
                        }
                    }
                }
            }
            Self::Toep => {
                let h = 1e-4;
                let inv_12h = 1.0 / (12.0 * h);
                let mut t = theta.to_vec();
                for p in 0..q {
                    let orig = t[p];
                    t[p] = orig + 2.0 * h;
                    let s_p2 = self.build_submatrix(dim, &t, indices, coords)?;
                    t[p] = orig + h;
                    let s_p1 = self.build_submatrix(dim, &t, indices, coords)?;
                    t[p] = orig - h;
                    let s_m1 = self.build_submatrix(dim, &t, indices, coords)?;
                    t[p] = orig - 2.0 * h;
                    let s_m2 = self.build_submatrix(dim, &t, indices, coords)?;
                    t[p] = orig;
                    for k in 0..out[p].data.len() {
                        out[p].data[k] = (-s_p2.data[k] + 8.0 * s_p1.data[k] - 8.0 * s_m1.data[k]
                            + s_m2.data[k])
                            * inv_12h;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Computes second derivatives `d^2 S / (dtheta_p dtheta_r)` for KR2 (2009) bias correction.
    pub fn deriv2_submatrix(
        &self,
        dim: usize,
        theta: &[f64],
        indices: &[usize],
        coords: Option<&[Vec<f64>]>,
    ) -> Result<Vec<Vec<DenseMatrix>>, MixedLmError> {
        let q = self.num_params(dim)?;
        let m = indices.len();
        let mut out = vec![vec![DenseMatrix::zeros(m, m); q]; q];
        if matches!(self, Self::Id) {
            let s2 = Self::safe_exp(theta[0]);
            for i in 0..m {
                out[0][0].set(i, i, s2);
            }
            return Ok(out);
        }
        if matches!(self, Self::Diag) {
            let vars: Vec<f64> = theta.iter().map(|&t| Self::safe_exp(t)).collect();
            for (a, &ia) in indices.iter().enumerate() {
                out[ia][ia].set(a, a, vars[ia]);
            }
            return Ok(out);
        }
        if matches!(self, Self::Un) {
            let mut l = DenseMatrix::zeros(dim, dim);
            let mut param_rc = Vec::with_capacity(q);
            let mut k = 0;
            for i in 0..dim {
                for j in 0..=i {
                    let val = if i == j {
                        Self::safe_exp(theta[k])
                    } else {
                        theta[k]
                    };
                    l.set(i, j, val);
                    param_rc.push((i, j, if i == j { val } else { 1.0 }));
                    k += 1;
                }
            }
            for (p1, &(r1, c1, s1)) in param_rc.iter().enumerate() {
                for (p2, &(r2, c2, s2)) in param_rc.iter().enumerate().take(p1 + 1) {
                    if c1 != c2 {
                        continue;
                    }
                    let mut mat = DenseMatrix::zeros(m, m);
                    let mut any = false;
                    let s12 = s1 * s2;
                    let diag_self = p1 == p2 && r1 == c1;
                    for (a, &ia) in indices.iter().enumerate() {
                        for (b, &ib) in indices.iter().enumerate().take(a + 1) {
                            let mut val = 0.0;
                            if ia == r1 && ib == r2 {
                                val += s12;
                            }
                            if ia == r2 && ib == r1 {
                                val += s12;
                            }
                            if diag_self {
                                if ia == r1 && c1 <= ib {
                                    val += s1 * l.get(ib, c1);
                                }
                                if ib == r1 && c1 <= ia {
                                    val += s1 * l.get(ia, c1);
                                }
                            }
                            if val != 0.0 {
                                mat.set(a, b, val);
                                mat.set(b, a, val);
                                any = true;
                            }
                        }
                    }
                    if any {
                        out[p1][p2] = mat.clone();
                        if p1 != p2 {
                            out[p2][p1] = mat;
                        }
                    }
                }
            }
            return Ok(out);
        }
        let h = 1e-4;
        let inv_2h = 0.5 / h;
        let mut t = theta.to_vec();
        for r in 0..q {
            let orig = t[r];
            t[r] = orig + h;
            let d1_p = self.deriv1_submatrix(dim, &t, indices, coords)?;
            t[r] = orig - h;
            let d1_m = self.deriv1_submatrix(dim, &t, indices, coords)?;
            t[r] = orig;
            for p in 0..=r {
                for k in 0..(m * m) {
                    let val = (d1_p[p].data[k] - d1_m[p].data[k]) * inv_2h;
                    out[p][r].data[k] = val;
                    out[r][p].data[k] = val;
                }
            }
        }
        for p in 0..q {
            for r in (p + 1)..q {
                let (left, right) = out.split_at_mut(r);
                for (dst, &src) in left[p][r].data.iter_mut().zip(right[0][p].data.iter()) {
                    *dst = 0.5 * (*dst + src);
                }
                right[0][p].data.copy_from_slice(&left[p][r].data);
            }
        }
        Ok(out)
    }

    /// Returns human-readable interpreted covariance parameters.
    pub fn interpret_params(
        &self,
        dim: usize,
        theta: &[f64],
        prefix: &str,
    ) -> Result<Vec<(String, f64)>, MixedLmError> {
        let q = self.num_params(dim)?;
        if theta.len() != q {
            return Err(MixedLmError::InvalidInput(
                "interpret_params length mismatch".to_string(),
            ));
        }
        let mut out = Vec::new();
        match self {
            Self::Id => {
                out.push((format!("{prefix}.var"), Self::safe_exp(theta[0])));
            }
            Self::Diag => {
                for (i, &t) in theta.iter().enumerate() {
                    out.push((format!("{prefix}.var({})", i + 1), Self::safe_exp(t)));
                }
            }
            Self::Un => {
                let idx_all: Vec<usize> = (0..dim).collect();
                let mat = self.build_submatrix(dim, theta, &idx_all, None)?;
                for i in 0..dim {
                    for j in 0..=i {
                        out.push((format!("{prefix}.un({},{})", i + 1, j + 1), mat.get(i, j)));
                    }
                }
            }
            Self::Cs => {
                out.push((format!("{prefix}.var"), Self::safe_exp(theta[0])));
                if dim > 1 {
                    out.push((format!("{prefix}.rho"), Self::cs_rho(dim, theta[1])));
                }
            }
            Self::Ar1 => {
                out.push((format!("{prefix}.var"), Self::safe_exp(theta[0])));
                if dim > 1 {
                    out.push((format!("{prefix}.rho"), Self::bounded_tanh(theta[1])));
                }
            }
            Self::Arh1 => {
                for (i, &t) in theta[..dim].iter().enumerate() {
                    out.push((format!("{prefix}.var({})", i + 1), Self::safe_exp(t)));
                }
                if dim > 1 {
                    out.push((format!("{prefix}.rho"), Self::bounded_tanh(theta[dim])));
                }
            }
            Self::Toep => {
                let s2 = Self::safe_exp(theta[0]);
                let pacf: Vec<f64> = theta[1..].iter().map(|&v| Self::bounded_tanh(v)).collect();
                let acf = Self::pacf_to_acf(&pacf);
                out.push((format!("{prefix}.var"), s2));
                for (lag, &r) in acf.iter().enumerate().skip(1) {
                    out.push((format!("{prefix}.toep_cov({lag})"), s2 * r));
                }
            }
            Self::SpPow => {
                out.push((format!("{prefix}.var"), Self::safe_exp(theta[0])));
                if dim > 1 {
                    out.push((format!("{prefix}.rho"), Self::bounded_sigmoid(theta[1])));
                }
            }
        }
        Ok(out)
    }
}
