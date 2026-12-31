//! Contiguous dense linear algebra primitives.

use crate::error::MixedLmError;

/// Contiguous row-major dense `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Row-major entries of length `rows * cols`.
    pub data: Vec<f64>,
}

impl DenseMatrix {
    /// Creates a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    /// Creates a matrix from a flat row-major vector, checking exact length.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, MixedLmError> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(MixedLmError::InvalidInput(format!(
                "matrix shape {rows}x{cols} does not match data length {}",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns entry `(r, c)`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Sets entry `(r, c)` to `val`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    /// Adds `val` to entry `(r, c)`.
    #[inline]
    pub fn add_assign(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] += val;
    }

    /// Returns a slice for row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Returns a mutable slice for row `r`.
    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    /// Returns the transpose `self^T`.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let row = self.row(r);
            for (c, &val) in row.iter().enumerate() {
                out.set(c, r, val);
            }
        }
        out
    }

    /// Matrix multiplication `self * rhs`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, MixedLmError> {
        if self.cols != rhs.rows {
            return Err(MixedLmError::InvalidInput(format!(
                "matmul dimension mismatch: {}x{} * {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            let a_row = self.row(i);
            let c_row = out.row_mut(i);
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = rhs.row(k);
                for j in 0..rhs.cols {
                    c_row[j] += aik * b_row[j];
                }
            }
        }
        Ok(out)
    }

    /// Computes `self^T * rhs`.
    pub fn transpose_mul(&self, rhs: &Self) -> Result<Self, MixedLmError> {
        if self.rows != rhs.rows {
            return Err(MixedLmError::InvalidInput(format!(
                "transpose_mul dimension mismatch: ({}x{})^T * {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = Self::zeros(self.cols, rhs.cols);
        for k in 0..self.rows {
            let a_row = self.row(k);
            let b_row = rhs.row(k);
            for (i, &aki) in a_row.iter().enumerate() {
                if aki == 0.0 {
                    continue;
                }
                let c_row = out.row_mut(i);
                for j in 0..rhs.cols {
                    c_row[j] += aki * b_row[j];
                }
            }
        }
        Ok(out)
    }

    /// Computes `self * v`.
    pub fn matvec(&self, v: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        if self.cols != v.len() {
            return Err(MixedLmError::InvalidInput(format!(
                "matvec dimension mismatch: {}x{} * {}",
                self.rows,
                self.cols,
                v.len()
            )));
        }
        let mut out = vec![0.0; self.rows];
        for (i, dst) in out.iter_mut().enumerate() {
            let row = self.row(i);
            let mut sum = 0.0;
            for j in 0..self.cols {
                sum += row[j] * v[j];
            }
            *dst = sum;
        }
        Ok(out)
    }

    /// Computes `self^T * v`.
    pub fn transpose_matvec(&self, v: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        if self.rows != v.len() {
            return Err(MixedLmError::InvalidInput(format!(
                "transpose_matvec dimension mismatch: ({}x{})^T * {}",
                self.rows,
                self.cols,
                v.len()
            )));
        }
        let mut out = vec![0.0; self.cols];
        for (i, &vi) in v.iter().enumerate() {
            if vi == 0.0 {
                continue;
            }
            let row = self.row(i);
            for j in 0..self.cols {
                out[j] += row[j] * vi;
            }
        }
        Ok(out)
    }

    /// Computes `tr(A * B)` without allocating `A * B`.
    pub fn trace_product(&self, other: &Self) -> Result<f64, MixedLmError> {
        if self.rows != other.cols || self.cols != other.rows {
            return Err(MixedLmError::InvalidInput(format!(
                "trace_product dimension mismatch: {}x{} vs {}x{}",
                self.rows, self.cols, other.rows, other.cols
            )));
        }
        let mut tr = 0.0;
        for i in 0..self.rows {
            let row = self.row(i);
            for (j, &rj) in row.iter().enumerate() {
                tr += rj * other.get(j, i);
            }
        }
        Ok(tr)
    }

    /// Computes `tr(A * B)` assuming `A` and `B` are both symmetric of the same dimension.
    pub fn sym_trace_product(&self, other: &Self) -> Result<f64, MixedLmError> {
        if self.rows != other.rows || self.cols != other.cols || self.rows != self.cols {
            return Err(MixedLmError::InvalidInput(format!(
                "sym_trace_product dimension mismatch: {}x{} vs {}x{}",
                self.rows, self.cols, other.rows, other.cols
            )));
        }
        let mut sum = 0.0;
        for (&a, &b) in self.data.iter().zip(other.data.iter()) {
            sum += a * b;
        }
        Ok(sum)
    }

    /// Symmetrizes `(self + self^T) / 2` in place.
    pub fn symmetrize(&mut self) -> Result<(), MixedLmError> {
        if self.rows != self.cols {
            return Err(MixedLmError::InvalidInput(
                "cannot symmetrize non-square matrix".to_string(),
            ));
        }
        for i in 0..self.rows {
            for j in (i + 1)..self.cols {
                let avg = 0.5 * (self.get(i, j) + self.get(j, i));
                self.set(i, j, avg);
                self.set(j, i, avg);
            }
        }
        Ok(())
    }

    /// Returns the lower-triangular Cholesky factor `L` (`A = L * L^T`).
    pub fn cholesky(&self) -> Result<Self, MixedLmError> {
        if self.rows != self.cols {
            return Err(MixedLmError::InvalidInput(
                "cholesky requires a square matrix".to_string(),
            ));
        }
        let n = self.rows;
        let mut l = Self::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.5 * (self.get(i, j) + self.get(j, i));
                for k in 0..j {
                    sum -= l.get(i, k) * l.get(j, k);
                }
                if i == j {
                    if !sum.is_finite() || sum <= f64::EPSILON * self.get(i, i).abs() {
                        return Err(MixedLmError::SingularMatrix(format!(
                            "matrix is not positive definite at pivot {i} (value={sum})"
                        )));
                    }
                    l.set(i, j, sum.sqrt());
                } else {
                    let diag = l.get(j, j);
                    l.set(i, j, sum / diag);
                }
            }
        }
        Ok(l)
    }

    /// Cholesky with small adaptive diagonal ridge fallback.
    pub fn cholesky_with_ridge(&self, min_ridge: f64) -> Result<(Self, f64), MixedLmError> {
        if let Ok(l) = self.cholesky() {
            return Ok((l, 0.0));
        }
        let n = self.rows;
        let scale = (0..n).map(|i| self.get(i, i).abs()).fold(1.0_f64, f64::max);
        let mut ridge = min_ridge.max(1e-12 * scale);
        for _ in 0..16 {
            let mut m = self.clone();
            for i in 0..n {
                m.add_assign(i, i, ridge);
            }
            if let Ok(l) = m.cholesky() {
                return Ok((l, ridge));
            }
            ridge *= 10.0;
        }
        Err(MixedLmError::SingularMatrix(
            "failed to obtain positive definite matrix even with ridge".to_string(),
        ))
    }

    /// Forward solve `L * Y = B` where `L` is lower triangular.
    pub fn forward_solve_mat(l: &Self, b: &Self) -> Result<Self, MixedLmError> {
        let n = l.rows;
        if n != l.cols || n != b.rows {
            return Err(MixedLmError::InvalidInput(
                "forward_solve_mat dimension mismatch".to_string(),
            ));
        }
        let m = b.cols;
        let mut y = Self::zeros(n, m);
        for i in 0..n {
            let l_row = l.row(i);
            let lii = l_row[i];
            for c in 0..m {
                let mut sum = b.get(i, c);
                for (k, &lk) in l_row.iter().enumerate().take(i) {
                    sum -= lk * y.get(k, c);
                }
                y.set(i, c, sum / lii);
            }
        }
        Ok(y)
    }

    /// Forward solve `L * y = b` where `L` is lower triangular.
    pub fn forward_solve_vec(l: &Self, b: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        let n = l.rows;
        if n != l.cols || n != b.len() {
            return Err(MixedLmError::InvalidInput(
                "forward_solve_vec dimension mismatch".to_string(),
            ));
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let row = l.row(i);
            let mut sum = b[i];
            for k in 0..i {
                sum -= row[k] * y[k];
            }
            y[i] = sum / row[i];
        }
        Ok(y)
    }

    /// Solves `L * L^T * x = b` given lower Cholesky factor `L`.
    pub fn chol_solve_vec(l: &Self, b: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        let n = l.rows;
        if n != l.cols || n != b.len() {
            return Err(MixedLmError::InvalidInput(
                "chol_solve_vec dimension mismatch".to_string(),
            ));
        }
        let y = Self::forward_solve_vec(l, b)?;
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for (k, &xk) in x.iter().enumerate().skip(i + 1) {
                sum -= l.get(k, i) * xk;
            }
            x[i] = sum / l.get(i, i);
        }
        Ok(x)
    }

    /// Solves `L * L^T * X = B` given lower Cholesky factor `L`.
    pub fn chol_solve_mat(l: &Self, b: &Self) -> Result<Self, MixedLmError> {
        let n = l.rows;
        if n != l.cols || n != b.rows {
            return Err(MixedLmError::InvalidInput(
                "chol_solve_mat dimension mismatch".to_string(),
            ));
        }
        let m = b.cols;
        let y = Self::forward_solve_mat(l, b)?;
        let mut x = Self::zeros(n, m);
        for i in (0..n).rev() {
            let lii = l.get(i, i);
            for c in 0..m {
                let mut sum = y.get(i, c);
                for k in (i + 1)..n {
                    sum -= l.get(k, i) * x.get(k, c);
                }
                x.set(i, c, sum / lii);
            }
        }
        Ok(x)
    }

    /// Computes `(A^-1, log|A|)` for a symmetric positive definite matrix `A`.
    pub fn spd_inv_logdet(&self) -> Result<(Self, f64), MixedLmError> {
        let l = self.cholesky()?;
        let n = l.rows;
        let mut logdet = 0.0;
        for i in 0..n {
            logdet += 2.0 * l.get(i, i).ln();
        }
        let eye = Self::identity(n);
        let inv = Self::chol_solve_mat(&l, &eye)?;
        Ok((inv, logdet))
    }

    /// Computes `log|A|` for a symmetric positive definite matrix `A`.
    pub fn spd_logdet(&self) -> Result<f64, MixedLmError> {
        let l = self.cholesky()?;
        let mut logdet = 0.0;
        for i in 0..l.rows {
            logdet += 2.0 * l.get(i, i).ln();
        }
        Ok(logdet)
    }

    /// Solves a general square linear system `A * x = b` via Gaussian elimination with partial pivoting.
    pub fn lu_solve_vec(&self, b: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        if self.rows != self.cols || self.rows != b.len() {
            return Err(MixedLmError::InvalidInput(
                "lu_solve_vec dimension mismatch".to_string(),
            ));
        }
        let n = self.rows;
        let mut a = self.clone();
        let mut rhs = b.to_vec();
        for k in 0..n {
            let mut piv_row = k;
            let mut piv_val = a.get(k, k).abs();
            for i in (k + 1)..n {
                let v = a.get(i, k).abs();
                if v > piv_val {
                    piv_val = v;
                    piv_row = i;
                }
            }
            if !piv_val.is_finite() || piv_val <= 1e-15 {
                return Err(MixedLmError::SingularMatrix(format!(
                    "zero pivot at column {k}"
                )));
            }
            if piv_row != k {
                for j in k..n {
                    let tmp = a.get(k, j);
                    a.set(k, j, a.get(piv_row, j));
                    a.set(piv_row, j, tmp);
                }
                rhs.swap(k, piv_row);
            }
            let akk = a.get(k, k);
            for i in (k + 1)..n {
                let factor = a.get(i, k) / akk;
                if factor == 0.0 {
                    continue;
                }
                a.set(i, k, 0.0);
                for j in (k + 1)..n {
                    let v = a.get(i, j) - factor * a.get(k, j);
                    a.set(i, j, v);
                }
                rhs[i] -= factor * rhs[k];
            }
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = rhs[i];
            for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                sum -= a.get(i, j) * xj;
            }
            x[i] = sum / a.get(i, i);
        }
        Ok(x)
    }

    /// Computes eigenvalues (descending) and orthonormal eigenvectors of a symmetric matrix via Jacobi rotations.
    pub fn sym_eigen(&self) -> Result<(Vec<f64>, Self), MixedLmError> {
        if self.rows != self.cols {
            return Err(MixedLmError::InvalidInput(
                "sym_eigen requires a square matrix".to_string(),
            ));
        }
        let n = self.rows;
        if n == 0 {
            return Ok((Vec::new(), Self::zeros(0, 0)));
        }
        let mut a = self.clone();
        a.symmetrize()?;
        let mut v = Self::identity(n);
        let max_rotations = 50 * n * n;
        for _ in 0..max_rotations {
            let mut max_off = 0.0;
            let mut p = 0;
            let mut q = 0;
            for i in 0..n {
                for j in (i + 1)..n {
                    let val = a.get(i, j).abs();
                    if val > max_off {
                        max_off = val;
                        p = i;
                        q = j;
                    }
                }
            }
            if max_off <= 1e-14 {
                break;
            }
            let app = a.get(p, p);
            let aqq = a.get(q, q);
            let apq = a.get(p, q);
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            a.set(p, p, app - t * apq);
            a.set(q, q, aqq + t * apq);
            a.set(p, q, 0.0);
            a.set(q, p, 0.0);

            for r in 0..n {
                if r != p && r != q {
                    let arp = a.get(r, p);
                    let arq = a.get(r, q);
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    a.set(r, p, new_rp);
                    a.set(p, r, new_rp);
                    a.set(r, q, new_rq);
                    a.set(q, r, new_rq);
                }
                let vrp = v.get(r, p);
                let vrq = v.get(r, q);
                v.set(r, p, c * vrp - s * vrq);
                v.set(r, q, s * vrp + c * vrq);
            }
        }
        let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a.get(i, i), i)).collect();
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut evals = Vec::with_capacity(n);
        let mut evecs = Self::zeros(n, n);
        for (new_col, (val, old_col)) in pairs.into_iter().enumerate() {
            evals.push(val);
            for r in 0..n {
                evecs.set(r, new_col, v.get(r, old_col));
            }
        }
        Ok((evals, evecs))
    }

    /// Moore-Penrose pseudoinverse for a symmetric matrix via eigendecomposition.
    pub fn sym_pinv(&self, tol: f64) -> Result<(Self, usize), MixedLmError> {
        let (evals, evecs) = self.sym_eigen()?;
        let n = self.rows;
        let max_eval = evals
            .iter()
            .copied()
            .fold(0.0_f64, |acc, x| acc.max(x.abs()));
        let cutoff = tol.max(1e-12 * max_eval);
        let mut out = Self::zeros(n, n);
        let mut rank = 0usize;
        for (k, &lam) in evals.iter().enumerate() {
            if lam.abs() > cutoff {
                rank += 1;
                let inv_lam = 1.0 / lam;
                for i in 0..n {
                    let vik = evecs.get(i, k) * inv_lam;
                    for j in 0..n {
                        out.add_assign(i, j, vik * evecs.get(j, k));
                    }
                }
            }
        }
        Ok((out, rank))
    }

    /// Inverse of a positive-semidefinite/general symmetric matrix with small eigenvalues filtered.
    pub fn sym_spd_pinv(&self, tol: f64) -> Result<(Self, usize), MixedLmError> {
        let (evals, evecs) = self.sym_eigen()?;
        let n = self.rows;
        let max_eval = evals.iter().copied().fold(0.0_f64, |acc, x| acc.max(x));
        let cutoff = tol.max(1e-12 * max_eval);
        let mut out = Self::zeros(n, n);
        let mut rank = 0usize;
        for (k, &lam) in evals.iter().enumerate() {
            if lam > cutoff {
                rank += 1;
                let inv_lam = 1.0 / lam;
                for i in 0..n {
                    let vik = evecs.get(i, k) * inv_lam;
                    for j in 0..n {
                        out.add_assign(i, j, vik * evecs.get(j, k));
                    }
                }
            }
        }
        Ok((out, rank))
    }
}

/// Dot product of two slices of equal length.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Quadratic form `x^T A x`.
pub fn quad_form(x: &[f64], a: &DenseMatrix) -> Result<f64, MixedLmError> {
    let ax = a.matvec(x)?;
    Ok(dot(x, &ax))
}

impl DenseMatrix {
    /// Independent columns in original order, selected by column-pivoted
    /// Householder QR after scaling each column to unit norm.
    pub fn independent_columns(&self) -> Result<Vec<usize>, MixedLmError> {
        if self.rows.checked_mul(self.cols) != Some(self.data.len())
            || self.data.iter().any(|v| !v.is_finite())
        {
            return Err(MixedLmError::InvalidInput(
                "invalid fixed-effect matrix".into(),
            ));
        }
        let mut a = self.transpose();
        for j in 0..self.cols {
            let col = a.row_mut(j);
            let scale = col.iter().fold(0_f64, |s, x| s.max(x.abs()));
            if scale > 0. {
                let norm = col.iter().map(|x| (x / scale).powi(2)).sum::<f64>().sqrt();
                for x in col {
                    *x = (*x / scale) / norm;
                }
            }
        }
        let mut pivots: Vec<_> = (0..self.cols).collect();
        let mut rank = 0;
        let cutoff = (f64::EPSILON.sqrt()).max(f64::EPSILON * self.rows.max(self.cols) as f64);
        for k in 0..self.rows.min(self.cols) {
            let mut best = k;
            let mut norm2 = 0.;
            for (j, &idx) in pivots.iter().enumerate().skip(k) {
                let v = &a.row(idx)[k..];
                let n = dot(v, v);
                if n > norm2 {
                    best = j;
                    norm2 = n;
                }
            }
            if norm2.sqrt() <= cutoff {
                break;
            }
            pivots.swap(k, best);
            let mut v = a.row(pivots[k])[k..].to_vec();
            v[0] += norm2.sqrt().copysign(v[0]);
            let factor = 2. / dot(&v, &v);
            for &j in &pivots[k + 1..] {
                let col = &mut a.row_mut(j)[k..];
                let mult = factor * dot(&v, col);
                for (x, b) in col.iter_mut().zip(&v) {
                    *x -= mult * b;
                }
            }
            rank += 1;
        }
        pivots.truncate(rank);
        pivots.sort_unstable();
        Ok(pivots)
    }
    pub(crate) fn check_design(
        &self,
        names: &[String],
        max_iter: usize,
        tol: f64,
    ) -> Result<(), MixedLmError> {
        if self.rows <= self.cols || max_iter == 0 || !tol.is_finite() || tol <= 0. {
            return Err(MixedLmError::InvalidInput(
                "require N > p, positive max_iter and finite positive tolerance".into(),
            ));
        }
        let kept = self.independent_columns()?;
        if kept.len() != self.cols {
            let aliases: Vec<_> = names
                .iter()
                .enumerate()
                .filter(|(i, _)| !kept.contains(i))
                .map(|(_, s)| s.as_str())
                .collect();
            return Err(MixedLmError::InvalidInput(format!(
                "rank-deficient fixed effects, remove aliased columns {aliases:?}"
            )));
        }
        Ok(())
    }
}
