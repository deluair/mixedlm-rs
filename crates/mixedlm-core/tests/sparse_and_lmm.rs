use mixedlm_core::{
    compute_icc_and_r2, compute_kr, contrast_with_kr, decode_lmm_binary, encode_lmm_binary,
    estimate_with_kr, fit_lmm, variance_component_lrt, CovType, CsvTable, DdfMethod, DenseMatrix,
    EstimationMethod, LmmSpec, LrtNull, OrderingStrategy, RandomTermSpec, RepeatedSpec,
    SparseCholPattern, SparseCsc,
};

fn lcg_normal(seed: &mut u64) -> f64 {
    let mut u = 0.0;
    for _ in 0..12 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        u += ((*seed >> 11) as f64) / ((1u64 << 53) as f64);
    }
    u - 6.0
}

#[test]
fn sparse_amd_rcm_cholesky_and_takahashi_exact() {
    // 2-way crossed bipartite graph 12 x 10 -> q = 22
    let mut triplets = Vec::new();
    for i in 0..22 {
        triplets.push((i, i, 4.0));
    }
    for a in 0..12 {
        let b1 = 12 + (a * 3) % 10;
        let b2 = 12 + (a * 7 + 1) % 10;
        for b in [b1, b2] {
            triplets.push((a, b, 0.75));
            triplets.push((b, a, 0.75));
        }
    }
    let sym = SparseCsc::from_triplets(22, 22, &triplets).expect("valid sparse matrix");
    let pat_nat = SparseCholPattern::analyze(&sym, OrderingStrategy::Natural).expect("nat");
    let pat_rcm = SparseCholPattern::analyze(&sym, OrderingStrategy::Rcm).expect("rcm");
    let pat_amd = SparseCholPattern::analyze(&sym, OrderingStrategy::Amd).expect("amd");

    assert!(pat_amd.nnz_l() <= pat_nat.nnz_l());
    assert!(pat_rcm.nnz_l() <= 22 * 23 / 2);

    let f_nat = pat_nat.factorize(&sym).expect("factor nat");
    let f_rcm = pat_rcm.factorize(&sym).expect("factor rcm");
    let f_amd = pat_amd.factorize(&sym).expect("factor amd");

    assert!((f_nat.half_log_det() - f_amd.half_log_det()).abs() < 1e-12);
    assert!((f_nat.half_log_det() - f_rcm.half_log_det()).abs() < 1e-12);

    let rhs: Vec<f64> = (0..22).map(|i| (i as f64 + 1.0) * 0.3).collect();
    let x_nat = f_nat.solve_vec(&rhs).expect("solve nat");
    let x_amd = f_amd.solve_vec(&rhs).expect("solve amd");
    let x_rcm = f_rcm.solve_vec(&rhs).expect("solve rcm");
    for i in 0..22 {
        assert!((x_nat[i] - x_amd[i]).abs() < 1e-12);
        assert!((x_nat[i] - x_rcm[i]).abs() < 1e-12);
    }

    let diag_tak = f_amd.diag_inverse();
    let inv_full = f_amd.dense_inverse().expect("dense inv");
    for (i, &dt) in diag_tak.iter().enumerate() {
        assert!((dt - inv_full.get(i, i)).abs() < 1e-12);
    }
}

#[test]
fn nested_and_crossed_lmm_reml_ml_kr_sat_icc_r2() {
    let mut seed = 0x1234_5678_9ABC_DEF0_u64;
    let n_subj = 24usize;
    let n_item = 12usize;
    let n = n_subj * n_item;

    let u_subj_int: Vec<f64> = (0..n_subj).map(|_| 0.9 * lcg_normal(&mut seed)).collect();
    let u_subj_slp: Vec<f64> = (0..n_subj).map(|_| 0.4 * lcg_normal(&mut seed)).collect();
    let u_item: Vec<f64> = (0..n_item).map(|_| 0.6 * lcg_normal(&mut seed)).collect();

    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 2);
    let mut subj_lev = Vec::with_capacity(n);
    let mut item_lev = Vec::with_capacity(n);
    let mut z_subj_data = Vec::with_capacity(n * 2);
    let mut z_item_data = Vec::with_capacity(n);

    for s in 0..n_subj {
        for (it, &u_it) in u_item.iter().enumerate().take(n_item) {
            let x1 = lcg_normal(&mut seed);
            subj_lev.push(s);
            item_lev.push(it);
            x_data.push(1.0);
            x_data.push(x1);
            z_subj_data.push(1.0);
            z_subj_data.push(x1);
            z_item_data.push(1.0);
            let yi = 2.0
                + 1.5 * x1
                + u_subj_int[s]
                + u_subj_slp[s] * x1
                + u_it
                + 0.5 * lcg_normal(&mut seed);
            y.push(yi);
        }
    }

    let spec = LmmSpec {
        y,
        x: DenseMatrix::from_vec(n, 2, x_data).expect("X"),
        x_names: vec!["intercept".into(), "x1".into()],
        weights: None,
        g_terms: vec![
            RandomTermSpec {
                name: "subject".into(),
                levels: subj_lev,
                z: DenseMatrix::from_vec(n, 2, z_subj_data).expect("Zs"),
                cov_type: CovType::Un,
            },
            RandomTermSpec {
                name: "item".into(),
                levels: item_lev,
                z: DenseMatrix::from_vec(n, 1, z_item_data).expect("Zi"),
                cov_type: CovType::Id,
            },
        ],
        r_side: None,
        method: EstimationMethod::Reml,
        ordering: OrderingStrategy::Amd,
        max_iter: 150,
        tol: 1e-8,
        num_threads: 0,
    };

    let fit = fit_lmm(&spec).expect("crossed REML fit");
    assert!((fit.beta[0] - 2.0).abs() < 0.6);
    assert!((fit.beta[1] - 1.5).abs() < 0.4);
    assert_eq!(fit.random_terms.len(), 2);
    assert_eq!(fit.random_terms[0].blups.len(), n_subj * 2);
    assert!(fit.random_terms[0]
        .uncond_pev
        .iter()
        .zip(fit.random_terms[0].cond_pev.iter())
        .all(|(&u, &c)| u >= c - 1e-12));

    let kr = compute_kr(&fit, true).expect("KR2 on crossed model");
    let est_sat = estimate_with_kr(
        &fit,
        "x1",
        &[0.0, 1.0],
        DdfMethod::Satterthwaite,
        Some(&kr),
        0.05,
    )
    .expect("Satterthwaite");
    let est_kr = estimate_with_kr(
        &fit,
        "x1",
        &[0.0, 1.0],
        DdfMethod::KenwardRoger2,
        Some(&kr),
        0.05,
    )
    .expect("KR2");
    assert!(est_sat.df > 5.0 && est_sat.df < 100.0);
    assert!(est_kr.df > 5.0 && est_kr.df < 100.0);
    assert!(est_kr.se >= est_sat.se - 1e-10);

    let l_con = DenseMatrix::from_vec(1, 2, vec![0.0, 1.0]).expect("contrast");
    let con = contrast_with_kr(&fit, "slope", &l_con, DdfMethod::KenwardRoger2, Some(&kr))
        .expect("contrast");
    assert!(con.p_value < 0.01);

    let icc_r2 = compute_icc_and_r2(&fit).expect("ICC/R2");
    assert!(icc_r2.r2_conditional > icc_r2.r2_marginal);
    assert!(icc_r2.icc_adjusted > icc_r2.icc_unadjusted);
    assert!(icc_r2.r2_conditional <= 1.0);

    // Boundary LRT comparing crossed model vs reduced model dropping `item`
    let mut spec_red = spec.clone();
    spec_red.g_terms.pop();
    let fit_red = fit_lmm(&spec_red).expect("reduced fit");
    let lrt = variance_component_lrt(&fit, &fit_red, LrtNull::BoundaryMixture(1)).expect("LRT");
    assert!(lrt.lr_stat > 5.0);
    assert!(lrt.p_value < 0.02);

    // Binary encode/decode roundtrip
    let encoded = encode_lmm_binary(&spec);
    let decoded = decode_lmm_binary(&encoded).expect("decode MXLM");
    let fit_dec = fit_lmm(&decoded).expect("fit decoded");
    assert!((fit.log_lik - fit_dec.log_lik).abs() < 1e-12);
}

#[test]
fn all_repeated_measures_cov_structures_fit_and_kr2() {
    let mut seed = 0xCAFE_BABE_0001_u64;
    let n_subj = 45usize;
    let n_visits = 4usize;
    let n = n_subj * n_visits;
    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 2);
    let mut subjects = Vec::with_capacity(n);
    let mut visits = Vec::with_capacity(n);
    let mut coords = Vec::with_capacity(n);

    for s in 0..n_subj {
        let subj_eff = 0.7 * lcg_normal(&mut seed);
        let mut prev_e = 0.0;
        for v in 0..n_visits {
            let x1 = (v as f64) * 0.5 + 0.2 * lcg_normal(&mut seed);
            prev_e = 0.55 * prev_e + 0.6 * lcg_normal(&mut seed);
            subjects.push(s);
            visits.push(v);
            coords.push(vec![v as f64, (s % 3) as f64 * 0.1]);
            x_data.push(1.0);
            x_data.push(x1);
            y.push(1.0 + 0.8 * x1 + subj_eff + prev_e);
        }
    }

    for cov in [
        CovType::Id,
        CovType::Un,
        CovType::Cs,
        CovType::Ar1,
        CovType::Arh1,
        CovType::Toep,
        CovType::SpPow,
    ] {
        let spec = LmmSpec {
            y: y.clone(),
            x: DenseMatrix::from_vec(n, 2, x_data.clone()).expect("X"),
            x_names: vec!["intercept".into(), "x1".into()],
            weights: None,
            g_terms: Vec::new(),
            r_side: Some(RepeatedSpec {
                subjects: subjects.clone(),
                visit_indices: visits.clone(),
                coords: if matches!(cov, CovType::SpPow) {
                    Some(coords.clone())
                } else {
                    None
                },
                cov_type: cov.clone(),
                dim: n_visits,
            }),
            method: EstimationMethod::Reml,
            ordering: OrderingStrategy::Amd,
            max_iter: 150,
            tol: 1e-8,
            num_threads: 0,
        };
        let fit = fit_lmm(&spec).expect("repeated fit");
        assert!(fit.log_lik.is_finite(), "non-finite LL for {}", cov.label());
        let kr = compute_kr(&fit, true).expect("KR2 for repeated structure");
        let est = estimate_with_kr(
            &fit,
            "x1",
            &[0.0, 1.0],
            DdfMethod::KenwardRoger2,
            Some(&kr),
            0.05,
        )
        .expect("estimate");
        assert!(est.df > 1.0 && est.se > 0.0);
        let ir = compute_icc_and_r2(&fit).expect("R2");
        assert!(ir.r2_marginal >= 0.0 && ir.r2_marginal <= 1.0);
    }
}

#[test]
fn csv_parser_and_random_formula() {
    let csv_text = "\
y,x1,school,class
10.1,1.0,S1,C1
11.2,2.0,S1,C1
9.8,1.5,S1,C2
12.3,3.0,S2,C3
13.0,2.5,S2,C4
";
    let tbl = CsvTable::parse(csv_text).expect("parse csv");
    let y = tbl.get_f64_col("y").expect("y");
    assert_eq!(y.len(), 5);
    let (x, names) = tbl.build_x_matrix(&["x1".into()], true).expect("x");
    assert_eq!(names, vec!["(Intercept)", "x1"]);
    assert_eq!(x.cols, 2);
    let g_terms = tbl
        .parse_random_clauses("(1|school) + (1+x1||class)")
        .expect("random clauses");
    assert_eq!(g_terms.len(), 2);
    assert_eq!(g_terms[0].cov_type, CovType::Id);
    assert_eq!(g_terms[1].cov_type, CovType::Diag);
    assert_eq!(g_terms[1].z.cols, 2);
}
