use mixedlm_core::{
    fit_glmm, CovType, DenseMatrix, GlmmFamily, GlmmLink, GlmmMethod, GlmmSpec, OrderingStrategy,
    RandomTermSpec,
};

fn lcg_uniform(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
}

fn lcg_normal(seed: &mut u64) -> f64 {
    let mut u = 0.0;
    for _ in 0..12 {
        u += lcg_uniform(seed);
    }
    u - 6.0
}

#[test]
fn binomial_logit_probit_cloglog_laplace_and_agq() {
    let mut seed = 0xBEEF_1234_5678_u64;
    let n_clusters = 30usize;
    let m = 10usize;
    let n = n_clusters * m;

    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 2);
    let mut levels = Vec::with_capacity(n);
    let mut z_data = Vec::with_capacity(n);

    for c in 0..n_clusters {
        let u = 0.7 * lcg_normal(&mut seed);
        for _ in 0..m {
            let x1 = lcg_normal(&mut seed);
            let eta = -0.3 + 0.9 * x1 + u;
            let p = 1.0 / (1.0 + (-eta).exp());
            let yi = if lcg_uniform(&mut seed) < p { 1.0 } else { 0.0 };
            y.push(yi);
            x_data.push(1.0);
            x_data.push(x1);
            levels.push(c);
            z_data.push(1.0);
        }
    }

    for (link, method) in [
        (GlmmLink::Logit, GlmmMethod::Laplace),
        (GlmmLink::Logit, GlmmMethod::Agq(9)),
        (GlmmLink::Probit, GlmmMethod::Agq(7)),
        (GlmmLink::CLogLog, GlmmMethod::Laplace),
    ] {
        let spec = GlmmSpec {
            y: y.clone(),
            x: DenseMatrix::from_vec(n, 2, x_data.clone()).expect("X"),
            x_names: vec!["intercept".into(), "x1".into()],
            offset: None,
            g_terms: vec![RandomTermSpec {
                name: "cluster".into(),
                levels: levels.clone(),
                z: DenseMatrix::from_vec(n, 1, z_data.clone()).expect("Z"),
                cov_type: CovType::Id,
            }],
            family: GlmmFamily::Binomial { trials: None },
            link,
            method,
            ordering: OrderingStrategy::Amd,
            max_iter: 80,
            tol: 1e-6,
            num_threads: 0,
        };
        let fit = fit_glmm(&spec).expect("binomial GLMM fit");
        assert!(fit.log_lik.is_finite());
        assert!(fit.beta[1] > 0.2);
        assert!(fit.icc_r2.r2_conditional >= fit.icc_r2.r2_marginal);
        assert!(fit.icc_r2.icc_adjusted >= 0.0 && fit.icc_r2.icc_adjusted <= 1.0);
    }
}

#[test]
fn poisson_and_negbin_count_glmm_and_crossed_laplace() {
    let mut seed = 0x1122_3344_5566_u64;
    let n_a = 20usize;
    let n_b = 8usize;
    let n = n_a * n_b;

    let ua: Vec<f64> = (0..n_a).map(|_| 0.45 * lcg_normal(&mut seed)).collect();
    let ub: Vec<f64> = (0..n_b).map(|_| 0.35 * lcg_normal(&mut seed)).collect();

    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 2);
    let mut lev_a = Vec::with_capacity(n);
    let mut lev_b = Vec::with_capacity(n);
    let z1 = DenseMatrix::from_vec(n, 1, vec![1.0; n]).expect("Z");

    for (a, &ua_a) in ua.iter().enumerate().take(n_a) {
        for (b, &ub_b) in ub.iter().enumerate().take(n_b) {
            let x1 = 0.5 * lcg_normal(&mut seed);
            let eta = 0.8 + 0.6 * x1 + ua_a + ub_b;
            let lam = eta.exp().min(30.0);
            // Draw Poisson via Knuth
            let l_bound = (-lam).exp();
            let mut k = 0u32;
            let mut prod = 1.0;
            loop {
                k += 1;
                prod *= lcg_uniform(&mut seed);
                if prod <= l_bound {
                    break;
                }
            }
            y.push((k - 1) as f64);
            x_data.push(1.0);
            x_data.push(x1);
            lev_a.push(a);
            lev_b.push(b);
        }
    }

    // Crossed Poisson Laplace
    let spec_pois_crossed = GlmmSpec {
        y: y.clone(),
        x: DenseMatrix::from_vec(n, 2, x_data.clone()).expect("X"),
        x_names: vec!["intercept".into(), "x1".into()],
        offset: None,
        g_terms: vec![
            RandomTermSpec {
                name: "A".into(),
                levels: lev_a.clone(),
                z: z1.clone(),
                cov_type: CovType::Id,
            },
            RandomTermSpec {
                name: "B".into(),
                levels: lev_b,
                z: z1.clone(),
                cov_type: CovType::Id,
            },
        ],
        family: GlmmFamily::Poisson,
        link: GlmmLink::Log,
        method: GlmmMethod::Laplace,
        ordering: OrderingStrategy::Amd,
        max_iter: 80,
        tol: 1e-6,
        num_threads: 0,
    };
    let fit_crossed = fit_glmm(&spec_pois_crossed).expect("crossed Poisson Laplace");
    assert!(fit_crossed.log_lik.is_finite());
    assert_eq!(fit_crossed.random_terms.len(), 2);

    // Clustered Negative Binomial AGQ(7)
    let spec_nb = GlmmSpec {
        y,
        x: DenseMatrix::from_vec(n, 2, x_data).expect("X"),
        x_names: vec!["intercept".into(), "x1".into()],
        offset: None,
        g_terms: vec![RandomTermSpec {
            name: "A".into(),
            levels: lev_a,
            z: z1,
            cov_type: CovType::Id,
        }],
        family: GlmmFamily::NegativeBinomial,
        link: GlmmLink::Log,
        method: GlmmMethod::Agq(7),
        ordering: OrderingStrategy::Amd,
        max_iter: 80,
        tol: 1e-6,
        num_threads: 0,
    };
    let fit_nb = fit_glmm(&spec_nb).expect("NB AGQ");
    assert!(fit_nb.log_lik.is_finite());
    assert!(fit_nb.overdispersion > 0.0);
}

#[test]
fn glmm_validation_guards() {
    let bad = GlmmSpec {
        y: vec![2.0, 0.0], // invalid Bernoulli (>1 without trials)
        x: DenseMatrix::from_vec(2, 1, vec![1.0, 1.0]).expect("X"),
        x_names: vec!["intercept".into()],
        offset: None,
        g_terms: Vec::new(),
        family: GlmmFamily::Binomial { trials: None },
        link: GlmmLink::Logit,
        method: GlmmMethod::Laplace,
        ordering: OrderingStrategy::Amd,
        max_iter: 10,
        tol: 1e-6,
        num_threads: 1,
    };
    assert!(fit_glmm(&bad).is_err());

    let mut bad_nan = bad.clone();
    bad_nan.y = vec![f64::NAN, 0.0];
    assert!(fit_glmm(&bad_nan).is_err());

    let mut bad_agq0 = bad.clone();
    bad_agq0.y = vec![1.0, 0.0];
    bad_agq0.method = GlmmMethod::Agq(0);
    assert!(fit_glmm(&bad_agq0).is_err());
}

#[test]
fn negbin_low_overdispersion_boundary_converges() {
    // Generate Poisson counts (alpha -> 0 boundary) and fit Negative Binomial
    let mut seed = 0x4242_1337_9999_u64;
    let n_clusters = 25usize;
    let m = 8usize;
    let n = n_clusters * m;
    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 2);
    let mut lev = Vec::with_capacity(n);
    let z1 = DenseMatrix::from_vec(n, 1, vec![1.0; n]).expect("Z");
    for c in 0..n_clusters {
        let u = 0.3 * lcg_normal(&mut seed);
        for _ in 0..m {
            let x1 = 0.5 * lcg_normal(&mut seed);
            let lam = (0.9 + 0.4 * x1 + u).exp().min(20.0);
            let l_bound = (-lam).exp();
            let mut k = 0u32;
            let mut prod = 1.0;
            loop {
                k += 1;
                prod *= lcg_uniform(&mut seed);
                if prod <= l_bound {
                    break;
                }
            }
            y.push((k - 1) as f64);
            x_data.push(1.0);
            x_data.push(x1);
            lev.push(c);
        }
    }
    let spec = GlmmSpec {
        y,
        x: DenseMatrix::from_vec(n, 2, x_data).expect("X"),
        x_names: vec!["intercept".into(), "x1".into()],
        offset: None,
        g_terms: vec![RandomTermSpec {
            name: "cluster".into(),
            levels: lev,
            z: z1,
            cov_type: CovType::Id,
        }],
        family: GlmmFamily::NegativeBinomial,
        link: GlmmLink::Log,
        method: GlmmMethod::Agq(7),
        ordering: OrderingStrategy::Amd,
        max_iter: 80,
        tol: 1e-6,
        num_threads: 1,
    };
    let fit = fit_glmm(&spec).expect("NB boundary fit");
    assert!(fit.log_lik.is_finite());
    assert!(fit.overdispersion.is_finite() && fit.overdispersion >= 0.0);
}
