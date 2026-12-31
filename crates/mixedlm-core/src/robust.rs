//! Fixed-effect covariance for GLS conditional on the fitted marginal covariance.
//! Clusters are connected components of the random and repeated designs.
use crate::{
    inference::find_obs_components, linalg::dot, lmm::SparseWorkspace, DenseMatrix as Mat, LmmFit,
    MixedLmError as Error,
};
use std::collections::BTreeMap;

/// Sandwich and cluster resampling options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vcov {
    /// HC0 through HC3 on Cholesky-whitened observations.
    Hc(u8),
    /// CRV1 (G/(G-1)), CRV2 (working-model correction), CRV3 (unscaled).
    Cluster(u8),
    /// Bartlett kernel in input order within each component, or globally for OLS.
    Hac(usize),
    /// Pairs bootstrap of independent components with covariance parameters held fixed.
    Bootstrap(usize, u64),
}

/// Covariance and influence diagnostics in the original fixed-effect basis.
pub struct Robust {
    /// Estimated covariance.
    pub covariance: Mat,
    /// Number of independent components.
    pub clusters: usize,
    /// Largest diagonal of the whitened hat matrix.
    pub max_leverage: f64,
}

fn whiten(fit: &LmmFit, ids: &[usize], root: &Mat) -> Result<(Mat, Vec<f64>), Error> {
    let s = &fit.spec;
    let m = ids.len();
    let mut design = Mat::zeros(m, s.x.cols);
    let mut residual = vec![0.; m];
    for (a, &i) in ids.iter().enumerate() {
        design.row_mut(a).copy_from_slice(s.x.row(i));
        residual[a] = s.y[i] - fit.fitted_marginal[i];
    }
    let mut b = design.matmul(root)?;
    let weight = |i: usize| s.weights.as_ref().map_or(1., |w| w[i]);
    if s.g_terms.is_empty() && s.r_side.is_none() {
        for (a, &i) in ids.iter().enumerate() {
            let f = (weight(i) / fit.sigma2_resid).sqrt();
            for x in b.row_mut(a) {
                *x *= f;
            }
            residual[a] *= f;
        }
        return Ok((b, residual));
    }
    if m > 2048 {
        return Err(Error::InvalidInput(
            "robust whitening limited to 2048 observations per connected component".into(),
        ));
    }
    let mut v = Mat::zeros(m, m);
    if let Some(r) = &s.r_side {
        let mut blocks = BTreeMap::new();
        for (a, &i) in ids.iter().enumerate() {
            blocks.entry(r.subjects[i]).or_insert_with(Vec::new).push(a);
        }
        for rows in blocks.values() {
            let visits: Vec<_> = rows.iter().map(|&a| r.visit_indices[ids[a]]).collect();
            let coords = r
                .coords
                .as_ref()
                .map(|c| rows.iter().map(|&a| c[ids[a]].clone()).collect::<Vec<_>>());
            let sub =
                r.cov_type
                    .build_submatrix(r.dim, &fit.r_theta, &visits, coords.as_deref())?;
            for (a, &i) in rows.iter().enumerate() {
                for (c, &j) in rows.iter().enumerate() {
                    v.set(
                        i,
                        j,
                        sub.get(a, c) / (weight(ids[i]) * weight(ids[j])).sqrt(),
                    );
                }
            }
        }
    } else {
        for (a, &i) in ids.iter().enumerate() {
            v.set(a, a, fit.sigma2_resid / weight(i));
        }
    }
    for (term, est) in s.g_terms.iter().zip(&fit.random_terms) {
        for (a, &i) in ids.iter().enumerate() {
            let gz = est.g_matrix.matvec(term.z.row(i))?;
            for (c, &j) in ids.iter().enumerate().take(a + 1) {
                if term.levels[i] == term.levels[j] {
                    let add = dot(&gz, term.z.row(j));
                    v.add_assign(a, c, add);
                    if a != c {
                        v.add_assign(c, a, add);
                    }
                }
            }
        }
    }
    let l = v.cholesky()?;
    Ok((
        Mat::forward_solve_mat(&l, &b)?,
        Mat::forward_solve_vec(&l, &residual)?,
    ))
}

fn outer(out: &mut Mat, a: &[f64], b: &[f64], scale: f64) {
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out.add_assign(i, j, scale * x * y);
        }
    }
}

// In the normalized basis B = V^(-1/2) X chol(Phi), sum B_g'B_g = I.
// The small p x p eigensystem applies the cluster correction without an m x m inverse.
fn corrected(gram: &Mat, score: &[f64], power: f64) -> Result<Vec<f64>, Error> {
    let (e, q) = gram.sym_eigen()?;
    let mut z = q.transpose_matvec(score)?;
    for (x, h) in z.iter_mut().zip(e) {
        if 1. - h <= 1e-12 {
            return Err(Error::SingularMatrix("unit cluster leverage".into()));
        }
        *x /= (1. - h).powf(power);
    }
    q.matvec(&z)
}

fn bootstrap(
    blocks: &[(Mat, Vec<f64>)],
    reps: usize,
    mut seed: u64,
    p: usize,
) -> Result<Mat, Error> {
    let mut mean = vec![0.; p];
    let mut cov = Mat::zeros(p, p);
    let mut gram = Mat::zeros(p, p);
    let mut score = vec![0.; p];
    for k in 1..=reps {
        gram.data.fill(0.);
        score.fill(0.);
        for _ in blocks {
            // SplitMix64, multiply-high mapping to group indices.
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            let idx = (((z ^ (z >> 31)) as u128 * blocks.len() as u128) >> 64) as usize;
            let (g, s) = &blocks[idx];
            for (x, y) in gram.data.iter_mut().zip(&g.data) {
                *x += y;
            }
            for (x, y) in score.iter_mut().zip(s) {
                *x += y;
            }
        }
        let mut delta = Mat::chol_solve_vec(&gram.cholesky()?, &score)?;
        for (x, m) in delta.iter_mut().zip(&mut mean) {
            *x -= *m;
            *m += *x / k as f64;
        }
        outer(
            &mut cov,
            &delta,
            &delta,
            (k - 1) as f64 / k as f64 / (reps - 1) as f64,
        );
    }
    Ok(cov)
}

/// Compute a GLS sandwich or component bootstrap covariance. HC and HAC are
/// order-dependent after whitening. Singular adjustments or resamples fail.
pub fn robust(fit: &LmmFit, method: Vcov) -> Result<Robust, Error> {
    let s = &fit.spec;
    let n = s.y.len();
    let p = s.x.cols;
    let root = fit.phi.cholesky()?;
    let plain = s.g_terms.is_empty() && s.r_side.is_none();
    let mut groups = if plain && matches!(method, Vcov::Hc(_) | Vcov::Hac(_)) {
        vec![(0..n).collect()]
    } else {
        find_obs_components(s, &SparseWorkspace::build(s)?)
    };
    let count = if plain { n } else { groups.len() };
    if matches!(
        method,
        Vcov::Hc(4..) | Vcov::Cluster(0 | 4..) | Vcov::Bootstrap(0..=1, _)
    ) || (count < 2 && matches!(method, Vcov::Cluster(_) | Vcov::Bootstrap(..)))
        || matches!(method,Vcov::Hac(l) if groups.iter().all(|g|g.len()<=l))
    {
        return Err(Error::InvalidInput(
            "invalid covariance option, bandwidth, or too few independent clusters".into(),
        ));
    }
    let mut meat = Mat::zeros(p, p);
    let mut blocks = Vec::new();
    let mut max_leverage = 0_f64;
    for ids in groups.drain(..) {
        let (b, e) = whiten(fit, &ids, &root)?;
        for (i, &r) in e.iter().enumerate() {
            let x = b.row(i);
            let h = dot(x, x);
            max_leverage = max_leverage.max(h);
            match method {
                Vcov::Hc(k) => {
                    if k >= 2 && 1. - h <= 1e-12 {
                        return Err(Error::SingularMatrix("unit leverage".into()));
                    }
                    let scale = match k {
                        1 => n as f64 / (n - p) as f64,
                        2 => 1. / (1. - h),
                        3 => 1. / (1. - h).powi(2),
                        _ => 1.,
                    };
                    outer(&mut meat, x, x, scale * r * r);
                }
                Vcov::Hac(l) => {
                    outer(&mut meat, x, x, r * r);
                    for lag in 1..=i.min(l) {
                        let w = (1. - lag as f64 / (l + 1) as f64) * r * e[i - lag];
                        outer(&mut meat, x, b.row(i - lag), w);
                        outer(&mut meat, b.row(i - lag), x, w);
                    }
                }
                _ => {}
            }
        }
        match method {
            Vcov::Cluster(k) => {
                let mut u = b.transpose_matvec(&e)?;
                if k > 1 {
                    u = corrected(&b.transpose_mul(&b)?, &u, if k == 2 { 0.5 } else { 1. })?;
                }
                outer(
                    &mut meat,
                    &u,
                    &u,
                    if k == 1 {
                        count as f64 / (count - 1) as f64
                    } else {
                        1.
                    },
                );
            }
            Vcov::Bootstrap(..) => blocks.push((b.transpose_mul(&b)?, b.transpose_matvec(&e)?)),
            _ => {}
        }
    }
    if let Vcov::Bootstrap(reps, seed) = method {
        meat = bootstrap(&blocks, reps, seed, p)?;
    }
    let covariance = root.matmul(&meat)?.matmul(&root.transpose())?;
    Ok(Robust {
        covariance,
        clusters: count,
        max_leverage,
    })
}
