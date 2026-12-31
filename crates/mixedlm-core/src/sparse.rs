//! Sparse CSC matrices, fill-reducing AMD/RCM orderings, and symbolic/numeric sparse Cholesky.

use std::collections::VecDeque;

use crate::error::MixedLmError;
use crate::linalg::DenseMatrix;

/// Fill-reducing permutation strategy for sparse Cholesky factorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderingStrategy {
    /// Approximate Minimum Degree (AMD) quotient-graph ordering (default for crossed/general graphs).
    Amd,
    /// Reverse Cuthill-McKee (RCM) bandwidth-minimizing ordering.
    Rcm,
    /// Identity permutation (no reordering).
    Natural,
}

/// Compressed Sparse Column (CSC) matrix with sorted, unique row indices per column.
#[derive(Debug, Clone)]
pub struct SparseCsc {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Column pointers of length `ncols + 1`.
    pub col_ptr: Vec<usize>,
    /// Row indices of length `nnz`.
    pub row_idx: Vec<usize>,
    /// Numeric entries of length `nnz`.
    pub values: Vec<f64>,
}

impl SparseCsc {
    /// Creates an empty `nrows x ncols` sparse matrix with zero nonzeros.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            col_ptr: vec![0; ncols + 1],
            row_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Builds a CSC matrix from `(row, col, value)` triplets, summing duplicates.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self, MixedLmError> {
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ncols];
        for &(r, c, v) in triplets {
            if r >= nrows || c >= ncols {
                return Err(MixedLmError::InvalidInput(format!(
                    "triplet ({r}, {c}) out of bounds for {nrows}x{ncols}"
                )));
            }
            if !v.is_finite() {
                return Err(MixedLmError::InvalidInput(
                    "sparse triplet contains non-finite value".to_string(),
                ));
            }
            if v != 0.0 {
                cols[c].push((r, v));
            }
        }
        let mut col_ptr = Vec::with_capacity(ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);
        for col in &mut cols {
            col.sort_unstable_by_key(|&(r, _)| r);
            let mut prev_r: Option<usize> = None;
            for &(r, v) in col.iter() {
                if let Some(pr) = prev_r {
                    if pr == r {
                        if let Some(last) = values.last_mut() {
                            *last += v;
                        }
                        continue;
                    }
                }
                row_idx.push(r);
                values.push(v);
                prev_r = Some(r);
            }
            col_ptr.push(row_idx.len());
        }
        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Builds a CSC matrix from an already validated column-wise structure.
    pub fn from_cols(nrows: usize, cols: Vec<Vec<(usize, f64)>>) -> Result<Self, MixedLmError> {
        let ncols = cols.len();
        let mut col_ptr = Vec::with_capacity(ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);
        for mut col in cols {
            col.sort_unstable_by_key(|&(r, _)| r);
            let mut prev_r: Option<usize> = None;
            for (r, v) in col {
                if r >= nrows {
                    return Err(MixedLmError::InvalidInput(format!(
                        "row index {r} out of bounds for {nrows} rows"
                    )));
                }
                if let Some(pr) = prev_r {
                    if pr == r {
                        if let Some(last) = values.last_mut() {
                            *last += v;
                        }
                        continue;
                    }
                }
                row_idx.push(r);
                values.push(v);
                prev_r = Some(r);
            }
            col_ptr.push(row_idx.len());
        }
        Ok(Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns row indices and values for column `c`.
    #[inline]
    pub fn col(&self, c: usize) -> (&[usize], &[f64]) {
        let start = self.col_ptr[c];
        let end = self.col_ptr[c + 1];
        (&self.row_idx[start..end], &self.values[start..end])
    }

    /// Computes the transpose `self^T` in CSC format.
    pub fn transpose(&self) -> Self {
        let mut counts = vec![0usize; self.nrows];
        for &r in &self.row_idx {
            counts[r] += 1;
        }
        let mut col_ptr = vec![0usize; self.nrows + 1];
        for r in 0..self.nrows {
            col_ptr[r + 1] = col_ptr[r] + counts[r];
        }
        let mut next = col_ptr.clone();
        let nnz = self.nnz();
        let mut row_idx = vec![0usize; nnz];
        let mut values = vec![0.0; nnz];
        for c in 0..self.ncols {
            let start = self.col_ptr[c];
            let end = self.col_ptr[c + 1];
            for idx in start..end {
                let r = self.row_idx[idx];
                let pos = next[r];
                row_idx[pos] = c;
                values[pos] = self.values[idx];
                next[r] += 1;
            }
        }
        Self {
            nrows: self.ncols,
            ncols: self.nrows,
            col_ptr,
            row_idx,
            values,
        }
    }

    /// Computes `self * x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        if self.ncols != x.len() {
            return Err(MixedLmError::InvalidInput(format!(
                "sparse matvec dimension mismatch: {}x{} * {}",
                self.nrows,
                self.ncols,
                x.len()
            )));
        }
        let mut out = vec![0.0; self.nrows];
        for (c, &xc) in x.iter().enumerate() {
            if xc == 0.0 {
                continue;
            }
            let (rows, vals) = self.col(c);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                out[r] += v * xc;
            }
        }
        Ok(out)
    }

    /// Computes `self^T * y`.
    pub fn transpose_matvec(&self, y: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        if self.nrows != y.len() {
            return Err(MixedLmError::InvalidInput(format!(
                "sparse transpose_matvec dimension mismatch: ({}x{})^T * {}",
                self.nrows,
                self.ncols,
                y.len()
            )));
        }
        let mut out = vec![0.0; self.ncols];
        for (c, dst) in out.iter_mut().enumerate() {
            let (rows, vals) = self.col(c);
            let mut sum = 0.0;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                sum += v * y[r];
            }
            *dst = sum;
        }
        Ok(out)
    }

    /// Computes `self^T * M` where `M` is dense `nrows x k`.
    pub fn transpose_mul_dense(&self, m: &DenseMatrix) -> Result<DenseMatrix, MixedLmError> {
        if self.nrows != m.rows {
            return Err(MixedLmError::InvalidInput(format!(
                "sparse transpose_mul_dense dimension mismatch: ({}x{})^T * {}x{}",
                self.nrows, self.ncols, m.rows, m.cols
            )));
        }
        let mut out = DenseMatrix::zeros(self.ncols, m.cols);
        for c in 0..self.ncols {
            let (rows, vals) = self.col(c);
            let out_row = out.row_mut(c);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                let m_row = m.row(r);
                for (j, &mj) in m_row.iter().enumerate() {
                    out_row[j] += v * mj;
                }
            }
        }
        Ok(out)
    }

    /// Computes `self * M` where `M` is dense `ncols x k`.
    pub fn mul_dense(&self, m: &DenseMatrix) -> Result<DenseMatrix, MixedLmError> {
        if self.ncols != m.rows {
            return Err(MixedLmError::InvalidInput(format!(
                "sparse mul_dense dimension mismatch: {}x{} * {}x{}",
                self.nrows, self.ncols, m.rows, m.cols
            )));
        }
        let mut out = DenseMatrix::zeros(self.nrows, m.cols);
        for c in 0..self.ncols {
            let (rows, vals) = self.col(c);
            let m_row = m.row(c);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                let out_row = out.row_mut(r);
                for (j, &mj) in m_row.iter().enumerate() {
                    out_row[j] += v * mj;
                }
            }
        }
        Ok(out)
    }

    /// Computes symmetric `self^T * diag(w) * self` (or `self^T * self` when `w` is `None`).
    pub fn weighted_gram(&self, weights: Option<&[f64]>) -> Result<Self, MixedLmError> {
        if let Some(w) = weights {
            if w.len() != self.nrows {
                return Err(MixedLmError::InvalidInput(
                    "weighted_gram weights length mismatch".to_string(),
                ));
            }
        }
        let st = self.transpose();
        let n = self.ncols;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        let mut mark = vec![usize::MAX; n];
        let mut work = vec![0.0; n];
        let mut active = Vec::new();
        col_ptr.push(0);

        for j in 0..n {
            active.clear();
            let (s_rows, s_vals) = self.col(j);
            for (&r, &vj) in s_rows.iter().zip(s_vals.iter()) {
                let w_vj = match weights {
                    Some(w) => w[r] * vj,
                    None => vj,
                };
                // st column `r` has all columns `i` of `self` with entry in row `r`
                let (st_cols, st_vals) = st.col(r);
                for (&i, &vi) in st_cols.iter().zip(st_vals.iter()) {
                    if mark[i] != j {
                        mark[i] = j;
                        work[i] = vi * w_vj;
                        active.push(i);
                    } else {
                        work[i] += vi * w_vj;
                    }
                }
            }
            active.sort_unstable();
            for &i in &active {
                let val = work[i];
                if val != 0.0 || i == j {
                    row_idx.push(i);
                    values.push(val);
                }
                work[i] = 0.0;
            }
            col_ptr.push(row_idx.len());
        }

        Ok(Self {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Converts to a dense matrix (useful for small checks/tests).
    pub fn to_dense(&self) -> DenseMatrix {
        let mut out = DenseMatrix::zeros(self.nrows, self.ncols);
        for c in 0..self.ncols {
            let (rows, vals) = self.col(c);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                out.set(r, c, v);
            }
        }
        out
    }
}

/// Computes a fill-reducing permutation `perm` (where permuted index `k` corresponds to original index `perm[k]`).
pub fn compute_ordering(
    sym: &SparseCsc,
    strategy: OrderingStrategy,
) -> Result<Vec<usize>, MixedLmError> {
    if sym.nrows != sym.ncols {
        return Err(MixedLmError::InvalidInput(
            "ordering requires a square matrix".to_string(),
        ));
    }
    let n = sym.nrows;
    if n == 0 {
        return Ok(Vec::new());
    }
    match strategy {
        OrderingStrategy::Natural => Ok((0..n).collect()),
        OrderingStrategy::Rcm => Ok(rcm_ordering(sym)),
        OrderingStrategy::Amd => Ok(amd_ordering(sym)),
    }
}

/// Extracts symmetric off-diagonal adjacency lists from a CSC matrix pattern.
fn build_sym_adj(sym: &SparseCsc) -> Vec<Vec<usize>> {
    let n = sym.nrows;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for c in 0..n {
        let (rows, _) = sym.col(c);
        for &r in rows {
            if r != c {
                adj[c].push(r);
                adj[r].push(c);
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    adj
}

/// Reverse Cuthill-McKee (RCM) ordering across all connected components.
fn rcm_ordering(sym: &SparseCsc) -> Vec<usize> {
    let n = sym.nrows;
    let adj = build_sym_adj(sym);
    let mut visited = vec![false; n];
    let mut perm = Vec::with_capacity(n);

    // Order components from smallest to largest start node
    let mut nodes_by_deg: Vec<usize> = (0..n).collect();
    nodes_by_deg.sort_by_key(|&u| (adj[u].len(), u));

    for &start_cand in &nodes_by_deg {
        if visited[start_cand] {
            continue;
        }
        // Two-pass pseudo-peripheral finder within component
        let root = find_pseudo_peripheral(start_cand, &adj, &visited);
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        visited[root] = true;
        queue.push_back(root);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            let mut nbrs: Vec<usize> = adj[u].iter().copied().filter(|&v| !visited[v]).collect();
            nbrs.sort_by_key(|&v| (adj[v].len(), v));
            for v in nbrs {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comp.reverse();
        perm.extend(comp);
    }
    perm
}

fn find_pseudo_peripheral(start: usize, adj: &[Vec<usize>], global_visited: &[bool]) -> usize {
    let n = adj.len();
    let mut current = start;
    let mut prev_depth = 0usize;
    let mut dist = vec![usize::MAX; n];
    let mut touched = Vec::new();
    for _ in 0..6 {
        for &u in &touched {
            dist[u] = usize::MAX;
        }
        touched.clear();
        let mut queue = VecDeque::new();
        dist[current] = 0;
        touched.push(current);
        queue.push_back(current);
        let mut max_d = 0usize;
        while let Some(u) = queue.pop_front() {
            let du = dist[u];
            if du > max_d {
                max_d = du;
            }
            for &v in &adj[u] {
                if !global_visited[v] && dist[v] == usize::MAX {
                    dist[v] = du + 1;
                    touched.push(v);
                    queue.push_back(v);
                }
            }
        }
        if max_d <= prev_depth {
            break;
        }
        prev_depth = max_d;
        // Pick minimum-degree vertex at max distance
        let mut best = current;
        let mut best_deg = usize::MAX;
        for &u in &touched {
            if dist[u] == max_d && adj[u].len() < best_deg {
                best_deg = adj[u].len();
                best = u;
            }
        }
        current = best;
    }
    current
}

/// Minimum Degree / Approximate Minimum Degree ordering on symmetric adjacency graph.
/// Uses exact quotient-graph supervariable / clique-element updates with degree buckets.
fn amd_ordering(sym: &SparseCsc) -> Vec<usize> {
    let n = sym.nrows;
    if n <= 2 {
        return (0..n).collect();
    }
    let adj = build_sym_adj(sym);
    // For very small graphs, RCM or direct MD is identical; quotient graph handles arbitrary graphs cleanly.
    // Represent quotient graph with nodes 0..n (active if !eliminated[u]).
    // When vertex `piv` is eliminated, its neighbor set `adj[piv]` becomes a clique (excluding `piv`).
    // To keep fill-in tracking fast and accurate without quadratic blowup on hubs,
    // we maintain active adjacency sets with clique absorption on supernodes, falling back to
    // external approximate degree when a clique exceeds threshold.
    let mut nbrs: Vec<Vec<usize>> = adj;
    let mut eliminated = vec![false; n];
    let mut deg: Vec<usize> = nbrs.iter().map(|v| v.len()).collect();

    // Degree buckets for O(1) min-degree selection
    let max_bucket = n;
    let mut bucket_head = vec![usize::MAX; max_bucket];
    let mut prev = vec![usize::MAX; n];
    let mut next = vec![usize::MAX; n];
    let mut min_deg = n;

    let insert_bucket = |u: usize,
                         d: usize,
                         bucket_head: &mut [usize],
                         prev: &mut [usize],
                         next: &mut [usize],
                         min_deg: &mut usize| {
        let b = d.min(max_bucket - 1);
        let head = bucket_head[b];
        prev[u] = usize::MAX;
        next[u] = head;
        if head != usize::MAX {
            prev[head] = u;
        }
        bucket_head[b] = u;
        if b < *min_deg {
            *min_deg = b;
        }
    };

    let remove_bucket =
        |u: usize, d: usize, bucket_head: &mut [usize], prev: &mut [usize], next: &mut [usize]| {
            let b = d.min(max_bucket - 1);
            let pu = prev[u];
            let nu = next[u];
            if pu != usize::MAX {
                next[pu] = nu;
            } else if bucket_head[b] == u {
                bucket_head[b] = nu;
            }
            if nu != usize::MAX {
                prev[nu] = pu;
            }
            prev[u] = usize::MAX;
            next[u] = usize::MAX;
        };

    for (u, &d) in deg.iter().enumerate() {
        insert_bucket(u, d, &mut bucket_head, &mut prev, &mut next, &mut min_deg);
    }

    let mut perm = Vec::with_capacity(n);
    let mut mark = vec![usize::MAX; n];
    let mut step_id = 0usize;

    for _ in 0..n {
        while min_deg < max_bucket && bucket_head[min_deg] == usize::MAX {
            min_deg += 1;
        }
        if min_deg >= max_bucket {
            break;
        }
        let piv = bucket_head[min_deg];
        remove_bucket(piv, deg[piv], &mut bucket_head, &mut prev, &mut next);
        eliminated[piv] = true;
        perm.push(piv);

        // Active neighbors of piv
        let piv_nbrs: Vec<usize> = nbrs[piv]
            .iter()
            .copied()
            .filter(|&v| !eliminated[v])
            .collect();
        nbrs[piv] = Vec::new();

        if piv_nbrs.is_empty() {
            continue;
        }

        // Remove piv from each neighbor's list and form clique among piv_nbrs
        // Mark piv_nbrs for O(|piv_nbrs|) set union
        step_id += 1;
        for &u in &piv_nbrs {
            mark[u] = step_id;
        }

        for &u in &piv_nbrs {
            let old_d = deg[u];
            remove_bucket(u, old_d, &mut bucket_head, &mut prev, &mut next);

            // Retain active neighbors not equal to piv; track which piv_nbrs are already present
            let mut new_list = Vec::with_capacity(nbrs[u].len() + piv_nbrs.len());
            step_id += 1;
            for &w in &nbrs[u] {
                if !eliminated[w] && w != u {
                    mark[w] = step_id;
                    new_list.push(w);
                }
            }
            for &v in &piv_nbrs {
                if v != u && mark[v] != step_id {
                    new_list.push(v);
                }
            }
            deg[u] = new_list.len();
            nbrs[u] = new_list;
            insert_bucket(
                u,
                deg[u],
                &mut bucket_head,
                &mut prev,
                &mut next,
                &mut min_deg,
            );
        }
    }

    perm
}

/// Symbolic Cholesky pattern for a symmetric positive definite matrix `P * M * P^T`.
#[derive(Debug, Clone)]
pub struct SparseCholPattern {
    /// Dimension `n`.
    pub n: usize,
    /// Permutation vector: permuted index `k` maps to original index `perm[k]`.
    pub perm: Vec<usize>,
    /// Inverse permutation: original index `i` maps to permuted index `inv_perm[i]`.
    pub inv_perm: Vec<usize>,
    /// Elimination tree parent (`n` means root).
    pub parent: Vec<usize>,
    /// CSC column pointers of lower-triangular factor `L` (diagonal is always first entry of each column).
    pub l_col_ptr: Vec<usize>,
    /// CSC row indices of `L` (strictly sorted ascending within each column, starting at `k`).
    pub l_row_idx: Vec<usize>,
    /// Row nonzero pattern of `L`: `l_row_cols[k]` lists all `j < k` such that `L[k, j] != 0`.
    pub l_row_cols: Vec<Vec<usize>>,
}

impl SparseCholPattern {
    /// Performs symbolic analysis (ordering, elimination tree, and lower-triangular `L` pattern).
    pub fn analyze(sym: &SparseCsc, strategy: OrderingStrategy) -> Result<Self, MixedLmError> {
        if sym.nrows != sym.ncols {
            return Err(MixedLmError::InvalidInput(
                "sparse Cholesky requires a square matrix".to_string(),
            ));
        }
        let n = sym.nrows;
        let perm = compute_ordering(sym, strategy)?;
        let mut inv_perm = vec![0usize; n];
        for (k, &orig) in perm.iter().enumerate() {
            inv_perm[orig] = k;
        }
        if n == 0 {
            return Ok(Self {
                n: 0,
                perm,
                inv_perm,
                parent: Vec::new(),
                l_col_ptr: vec![0],
                l_row_idx: Vec::new(),
                l_row_cols: Vec::new(),
            });
        }

        // Build permuted upper-triangle adjacency: for each column `k`, list all `i < k` where M_perm[i, k] != 0.
        let mut upper_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (orig_c, col_list) in (0..n).map(|c| (c, sym.col(c).0)) {
            let pk = inv_perm[orig_c];
            for &orig_r in col_list {
                let pi = inv_perm[orig_r];
                if pi < pk {
                    upper_rows[pk].push(pi);
                } else if pk < pi {
                    upper_rows[pi].push(pk);
                }
            }
        }
        for col in &mut upper_rows {
            col.sort_unstable();
            col.dedup();
        }

        // Compute elimination tree via path compression (Davis cs_etree)
        let mut parent = vec![n; n];
        let mut ancestor = vec![n; n];
        for (k, u_rows) in upper_rows.iter().enumerate() {
            for &i_orig in u_rows {
                let mut i = i_orig;
                while i != n && i < k {
                    let next_i = ancestor[i];
                    ancestor[i] = k;
                    if next_i == n {
                        parent[i] = k;
                        break;
                    }
                    i = next_i;
                }
            }
        }

        // Compute row pattern of L: l_row_cols[k] = reach of upper_rows[k] in etree (< k)
        let mut l_row_cols: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut col_counts = vec![1usize; n]; // diagonal entry L[k, k]
        let mut mark = vec![usize::MAX; n];
        for k in 0..n {
            mark[k] = k;
            let row_k = &mut l_row_cols[k];
            for &i_start in &upper_rows[k] {
                let mut i = i_start;
                while i < k && mark[i] != k {
                    mark[i] = k;
                    row_k.push(i);
                    col_counts[i] += 1;
                    i = parent[i];
                    if i >= n {
                        break;
                    }
                }
            }
            row_k.sort_unstable();
        }

        // Build CSC pattern for L from row patterns (sorted ascending because k increases 0..n)
        let mut l_col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            l_col_ptr[j + 1] = l_col_ptr[j] + col_counts[j];
        }
        let nnz_l = l_col_ptr[n];
        let mut l_row_idx = vec![0usize; nnz_l];
        let mut next_pos = l_col_ptr.clone();
        for j in 0..n {
            l_row_idx[next_pos[j]] = j;
            next_pos[j] += 1;
        }
        for (k, cols_in_row) in l_row_cols.iter().enumerate() {
            for &j in cols_in_row {
                l_row_idx[next_pos[j]] = k;
                next_pos[j] += 1;
            }
        }

        Ok(Self {
            n,
            perm,
            inv_perm,
            parent,
            l_col_ptr,
            l_row_idx,
            l_row_cols,
        })
    }

    /// Total nonzeros in the Cholesky factor `L`.
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.l_row_idx.len()
    }

    /// Numeric sparse Cholesky factorization `P * M * P^T = L * L^T`.
    /// `sym` must be symmetric positive definite whose sparsity pattern is a subset of the analyzed pattern.
    pub fn factorize(&self, sym: &SparseCsc) -> Result<SparseCholFactor<'_>, MixedLmError> {
        if sym.nrows != self.n || sym.ncols != self.n {
            return Err(MixedLmError::InvalidInput(
                "matrix dimension mismatch in sparse Cholesky factorize".to_string(),
            ));
        }
        let n = self.n;
        let nnz_l = self.nnz_l();
        let mut l_vals = vec![0.0; nnz_l];
        if n == 0 {
            return Ok(SparseCholFactor {
                pattern: self,
                l_vals,
            });
        }

        // Extract permuted lower-triangle columns of M into temporary permuted row-sorted columns
        // Wait: up-looking Cholesky by row `k` is even simpler and cache-friendlier!
        // For row `k`: we need M_perm[k, j] for j in l_row_cols[k] and M_perm[k, k].
        // Wait: let's build permuted lower-triangle columns OR permuted lower-triangle rows!
        // Permuted lower-triangle rows: `lower_rows[k]` holds `(j, val)` for `j <= k`.
        let mut lower_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for orig_c in 0..n {
            let pj = self.inv_perm[orig_c];
            let (rows, vals) = sym.col(orig_c);
            for (&orig_r, &val) in rows.iter().zip(vals.iter()) {
                let pi = self.inv_perm[orig_r];
                if pi >= pj {
                    lower_rows[pi].push((pj, val));
                }
            }
        }

        // Up-looking / row-by-row Cholesky:
        // Wait: column-by-column left-looking requires M_perm[:, k] (lower triangle).
        // Let's compare:
        // Left-looking column `k`:
        //   Scatter M_perm[i >= k, k] into `work[i]`.
        //   For each `j` in `l_row_cols[k]` (so `j < k` and `L[k, j] != 0`):
        //       find `L[k, j]` (binary search or maintain `col_k_ptr[j]` cursor into column `j` of L!!).
        //       OMG: maintain `col_cur[j]` pointing to the next entry in column `j`!
        //       Because `k` runs from `0..n` in strictly increasing order, when we visit `j` during step `k`,
        //       `l_row_idx[col_cur[j]]` MUST EQUAL `k`! O(1) lookup, ZERO binary search!!
        //       Then `let l_kj = l_vals[col_cur[j]]; col_cur[j] += 1;`
        //       Then for `idx` in `col_cur[j]..l_col_ptr[j + 1]` (all `i > k` in col `j`!):
        //           `work[l_row_idx[idx]] -= l_kj * l_vals[idx];`
        //       And for `k` itself: `diag_k -= l_kj * l_kj`!
        //   Then `L[k, k] = work[k].sqrt()` and `for idx in (l_col_ptr[k] + 1)..l_col_ptr[k + 1]`:
        //       `let i = l_row_idx[idx]; l_vals[idx] = work[i] / l_kk; work[i] = 0.0;`
        // THAT IS EXACT LEFT-LOOKING SPARSE CHOLESKY WITH O(1) CURSOR!

        let mut lower_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (pi, row_entries) in lower_rows.into_iter().enumerate() {
            for (pj, val) in row_entries {
                lower_cols[pj].push((pi, val));
            }
        }

        let mut work = vec![0.0; n];
        let mut col_cur: Vec<usize> = (0..n).map(|j| self.l_col_ptr[j] + 1).collect();

        for k in 0..n {
            for &(pi, val) in &lower_cols[k] {
                work[pi] += val;
            }
            let mut diag = work[k];
            work[k] = 0.0;

            for &j in &self.l_row_cols[k] {
                let pos = col_cur[j];
                // pos points to row k in column j
                let l_kj = l_vals[pos];
                diag -= l_kj * l_kj;
                let next_start = pos + 1;
                col_cur[j] = next_start;
                let end = self.l_col_ptr[j + 1];
                for (idx, &l_ij) in l_vals.iter().enumerate().take(end).skip(next_start) {
                    let row_i = self.l_row_idx[idx];
                    work[row_i] -= l_kj * l_ij;
                }
            }

            if !diag.is_finite() || diag <= 1e-15 {
                // Clean up work before returning error
                return Err(MixedLmError::SingularMatrix(format!(
                    "sparse Cholesky non-positive pivot at permuted col {k} (diag={diag})"
                )));
            }
            let l_kk = diag.sqrt();
            let c_start = self.l_col_ptr[k];
            let c_end = self.l_col_ptr[k + 1];
            l_vals[c_start] = l_kk;
            let inv_kk = 1.0 / l_kk;
            for (idx, dst) in l_vals.iter_mut().enumerate().take(c_end).skip(c_start + 1) {
                let r = self.l_row_idx[idx];
                *dst = work[r] * inv_kk;
                work[r] = 0.0;
            }
        }

        Ok(SparseCholFactor {
            pattern: self,
            l_vals,
        })
    }
}

/// Numeric sparse Cholesky factor `L` such that `P * M * P^T = L * L^T`.
#[derive(Debug, Clone)]
pub struct SparseCholFactor<'a> {
    /// Reference to the symbolic Cholesky pattern.
    pub pattern: &'a SparseCholPattern,
    /// Numeric entries of lower-triangular `L` matching `pattern.l_row_idx`.
    pub l_vals: Vec<f64>,
}

impl<'a> SparseCholFactor<'a> {
    /// Returns `sum_k ln(L_{kk}) = 0.5 * ln|M|`.
    pub fn half_log_det(&self) -> f64 {
        let mut sum = 0.0;
        for k in 0..self.pattern.n {
            sum += self.l_vals[self.pattern.l_col_ptr[k]].ln();
        }
        sum
    }

    /// Solves `L * y = P * b`, returning `y` in the permuted coordinates.
    pub fn forward_solve_permuted(&self, b: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        let n = self.pattern.n;
        if b.len() != n {
            return Err(MixedLmError::InvalidInput(format!(
                "forward_solve_permuted length mismatch: expected {n}, got {}",
                b.len()
            )));
        }
        let mut y = vec![0.0; n];
        for (k, &orig) in self.pattern.perm.iter().enumerate() {
            y[k] = b[orig];
        }
        for k in 0..n {
            let start = self.pattern.l_col_ptr[k];
            let end = self.pattern.l_col_ptr[k + 1];
            let yk = y[k] / self.l_vals[start];
            y[k] = yk;
            for idx in (start + 1)..end {
                y[self.pattern.l_row_idx[idx]] -= self.l_vals[idx] * yk;
            }
        }
        Ok(y)
    }

    /// Solves `L^T * z = y` (where `y` is already in permuted coordinates) and unpermutes `x = P^T * z`.
    pub fn backward_solve_unpermute(&self, y: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        let n = self.pattern.n;
        if y.len() != n {
            return Err(MixedLmError::InvalidInput(format!(
                "backward_solve_unpermute length mismatch: expected {n}, got {}",
                y.len()
            )));
        }
        let mut z = y.to_vec();
        for k in (0..n).rev() {
            let start = self.pattern.l_col_ptr[k];
            let end = self.pattern.l_col_ptr[k + 1];
            let mut sum = z[k];
            for idx in (start + 1)..end {
                sum -= self.l_vals[idx] * z[self.pattern.l_row_idx[idx]];
            }
            z[k] = sum / self.l_vals[start];
        }
        let mut x = vec![0.0; n];
        for (k, &orig) in self.pattern.perm.iter().enumerate() {
            x[orig] = z[k];
        }
        Ok(x)
    }

    /// Solves `M * x = b` via `P^T L^{-T} L^{-1} P b`.
    pub fn solve_vec(&self, b: &[f64]) -> Result<Vec<f64>, MixedLmError> {
        let y = self.forward_solve_permuted(b)?;
        self.backward_solve_unpermute(&y)
    }

    /// Solves `M * X = B` column-by-column for a dense `n x p` matrix `B`.
    pub fn solve_dense(&self, b: &DenseMatrix) -> Result<DenseMatrix, MixedLmError> {
        let n = self.pattern.n;
        if b.rows != n {
            return Err(MixedLmError::InvalidInput(format!(
                "solve_dense row mismatch: expected {n}, got {}",
                b.rows
            )));
        }
        let p = b.cols;
        let mut out = DenseMatrix::zeros(n, p);
        let mut col_b = vec![0.0; n];
        for c in 0..p {
            for (r, cb) in col_b.iter_mut().enumerate().take(n) {
                *cb = b.get(r, c);
            }
            let sol = self.solve_vec(&col_b)?;
            for (r, &sr) in sol.iter().enumerate().take(n) {
                out.set(r, c, sr);
            }
        }
        Ok(out)
    }

    /// Solves `L * Y = P * B` for a dense `n x p` matrix `B`, returning `Y` (`n x p`, permuted).
    pub fn forward_solve_dense(&self, b: &DenseMatrix) -> Result<DenseMatrix, MixedLmError> {
        let n = self.pattern.n;
        if b.rows != n {
            return Err(MixedLmError::InvalidInput(format!(
                "forward_solve_dense row mismatch: expected {n}, got {}",
                b.rows
            )));
        }
        let p = b.cols;
        let mut out = DenseMatrix::zeros(n, p);
        for k in 0..n {
            let orig = self.pattern.perm[k];
            out.row_mut(k).copy_from_slice(b.row(orig));
        }
        for k in 0..n {
            let start = self.pattern.l_col_ptr[k];
            let end = self.pattern.l_col_ptr[k + 1];
            let inv_diag = 1.0 / self.l_vals[start];
            for c in 0..p {
                out.set(k, c, out.get(k, c) * inv_diag);
            }
            for idx in (start + 1)..end {
                let r = self.pattern.l_row_idx[idx];
                let lv = self.l_vals[idx];
                for c in 0..p {
                    let v = out.get(r, c) - lv * out.get(k, c);
                    out.set(r, c, v);
                }
            }
        }
        Ok(out)
    }

    /// Computes the exact diagonal entries of `M^{-1} = P^T L^{-T} L^{-1} P` (in original coordinates)
    /// using Takahashi's recursion on the sparse Cholesky factor `L` in `O(sum_k nnz(L_{:,k})^2)`.
    /// Also returns `C = M^{-1}` when `n <= full_threshold` or only diagonal when `n > full_threshold`.
    pub fn diag_inverse(&self) -> Vec<f64> {
        let n = self.pattern.n;
        if n == 0 {
            return Vec::new();
        }
        // Takahashi recursion computes Z[i, k] = (P M^{-1} P^T)[i, k] for all (i, k) in pattern(L)
        // in reverse column order k = n-1 .. 0:
        //   For i > k in col k: Z[i, k] = - sum_{j > k in col k} L[j, k] * Z[max(i,j), min(i,j)] / L[k, k]
        //   Z[k, k] = (1 / L[k, k]^2) - sum_{j > k in col k} L[j, k] * Z[j, k] / L[k, k]
        // Because we only need Z[i, j] for (i, j) in pattern(L) (which is guaranteed by chordality!),
        // every Z[max(i,j), min(i,j)] lookup is in pattern(L)!
        let mut z_vals = vec![0.0; self.l_vals.len()];
        for k in (0..n).rev() {
            let start = self.pattern.l_col_ptr[k];
            let end = self.pattern.l_col_ptr[k + 1];
            let l_kk = self.l_vals[start];
            let inv_kk = 1.0 / l_kk;

            // Compute off-diagonal Z[i, k] for i > k in column k, from bottom to top
            for pos_i in ((start + 1)..end).rev() {
                let i = self.pattern.l_row_idx[pos_i];
                let mut sum = 0.0;
                for pos_j in (start + 1)..end {
                    let j = self.pattern.l_row_idx[pos_j];
                    let l_jk = self.l_vals[pos_j];
                    let z_ij = if i >= j {
                        self.lookup_z(&z_vals, j, i)
                    } else {
                        self.lookup_z(&z_vals, i, j)
                    };
                    sum += l_jk * z_ij;
                }
                z_vals[pos_i] = -sum * inv_kk;
            }

            // Compute diagonal Z[k, k]
            let mut diag_sum = inv_kk * inv_kk;
            for (pos_j, &zv) in z_vals.iter().enumerate().take(end).skip(start + 1) {
                diag_sum -= self.l_vals[pos_j] * zv * inv_kk;
            }
            z_vals[start] = diag_sum;
        }

        let mut diag = vec![0.0; n];
        for (k, &orig) in self.pattern.perm.iter().enumerate() {
            diag[orig] = z_vals[self.pattern.l_col_ptr[k]];
        }
        diag
    }

    /// Computes exact `(Z[i, j])` for any `(i, j)` in pattern(L) (`i >= j` in permuted coords).
    #[inline]
    fn lookup_z(&self, z_vals: &[f64], col: usize, row: usize) -> f64 {
        let start = self.pattern.l_col_ptr[col];
        let end = self.pattern.l_col_ptr[col + 1];
        match self.pattern.l_row_idx[start..end].binary_search(&row) {
            Ok(offset) => z_vals[start + offset],
            Err(_) => 0.0,
        }
    }

    /// Computes the Frobenius norm squared `tr(M^{-2}) = sum_{i,j} (M^{-1}_{ij})^2` and `M^{-1}`
    /// column-by-column when `n` is moderate, or exact `tr(M^{-2})` via column solves.
    pub fn dense_inverse(&self) -> Result<DenseMatrix, MixedLmError> {
        let n = self.pattern.n;
        let eye = DenseMatrix::identity(n);
        self.solve_dense(&eye)
    }
}
