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

#[test]
fn csv_natural_visit_ordering_invariant_to_row_order() {
    // Subject 1 starts at visits 2, 3; Subject 2 has visit 1 (and test float visits like 10 vs 2)
    let csv_a = "\
y,x1,subj,visit
5.0,1.0,S1,2
6.0,2.0,S1,3
4.0,0.5,S2,1
7.0,3.0,S2,10
";
    let csv_b = "\
y,x1,subj,visit
4.0,0.5,S2,1
5.0,1.0,S1,2
6.0,2.0,S1,3
7.0,3.0,S2,10
";
    let ta = CsvTable::parse(csv_a).expect("parse A");
    let tb = CsvTable::parse(csv_b).expect("parse B");
    let ra = ta
        .build_repeated_spec("subj", "visit", CovType::Ar1, None)
        .expect("rep A");
    let rb = tb
        .build_repeated_spec("subj", "visit", CovType::Ar1, None)
        .expect("rep B");
    // In csv_a: row0=visit 2 -> index 1, row1=visit 3 -> index 2, row2=visit 1 -> index 0, row3=visit 10 -> index 3
    assert_eq!(ra.visit_indices, vec![1, 2, 0, 3]);
    assert_eq!(rb.visit_indices, vec![0, 1, 2, 3]);
    assert_eq!(ra.dim, 4);

    // Non-numeric visit labels sorted lexicographically
    let csv_str = "\
y,subj,visit
1.0,S1,w3
2.0,S1,w1
3.0,S2,w2
";
    let ts = CsvTable::parse(csv_str).expect("parse str");
    let rs = ts
        .build_repeated_spec("subj", "visit", CovType::Ar1, None)
        .expect("rep str");
    assert_eq!(rs.visit_indices, vec![2, 0, 1]);
}

#[test]
fn crossed_plus_repeated_ar1_kr2_matches_dense_reference() {
    // Crossed subject x item + AR(1) repeated measures across visits within subject
    let mut seed = 0x9988_7766_5544_u64;
    let n_subj = 10usize;
    let n_visits = 3usize;
    let n_items = 4usize;
    let n = n_subj * n_visits;

    let u_subj: Vec<f64> = (0..n_subj).map(|_| 0.8 * lcg_normal(&mut seed)).collect();
    let u_item: Vec<f64> = (0..n_items).map(|_| 0.7 * lcg_normal(&mut seed)).collect();

    let mut y = Vec::with_capacity(n);
    let mut x_data = Vec::with_capacity(n * 2);
    let mut subj_lev = Vec::with_capacity(n);
    let mut item_lev = Vec::with_capacity(n);
    let mut visit_idx = Vec::with_capacity(n);

    for (s, &us) in u_subj.iter().enumerate().take(n_subj) {
        let mut e = 0.0;
        for v in 0..n_visits {
            let it = (s + v) % n_items;
            let x1 = (v as f64) * 0.6 + 0.3 * lcg_normal(&mut seed);
            e = 0.6 * e + 0.5 * lcg_normal(&mut seed);
            subj_lev.push(s);
            item_lev.push(it);
            visit_idx.push(v);
            x_data.push(1.0);
            x_data.push(x1);
            y.push(1.2 + 0.9 * x1 + us + u_item[it] + e);
        }
    }

    let z1 = DenseMatrix::from_vec(n, 1, vec![1.0; n]).expect("Z1");
    let spec = LmmSpec {
        y,
        x: DenseMatrix::from_vec(n, 2, x_data).expect("X"),
        x_names: vec!["intercept".into(), "x1".into()],
        weights: None,
        g_terms: vec![
            RandomTermSpec {
                name: "subj".into(),
                levels: subj_lev.clone(),
                z: z1.clone(),
                cov_type: CovType::Id,
            },
            RandomTermSpec {
                name: "item".into(),
                levels: item_lev.clone(),
                z: z1,
                cov_type: CovType::Id,
            },
        ],
        r_side: Some(RepeatedSpec {
            subjects: subj_lev.clone(),
            visit_indices: visit_idx.clone(),
            coords: None,
            cov_type: CovType::Ar1,
            dim: n_visits,
        }),
        method: EstimationMethod::Reml,
        ordering: OrderingStrategy::Amd,
        max_iter: 200,
        tol: 1e-10,
        num_threads: 1,
    };

    let fit = fit_lmm(&spec).expect("crossed + AR(1) fit");
    let kr2 = compute_kr(&fit, true).expect("KR2 on crossed + AR(1)");

    // Independent explicit N x N dense Kenward-Roger 2009 computation
    let p = 2usize;
    let q = 4usize; // G_subj, G_item, R_var, R_rho
    let mut dv = vec![DenseMatrix::zeros(n, n); q];
    let mut d2v = vec![vec![DenseMatrix::zeros(n, n); q]; q];
    let mut v = DenseMatrix::zeros(n, n);

    let g_s = fit.random_terms[0].g_matrix.get(0, 0);
    let g_i = fit.random_terms[1].g_matrix.get(0, 0);
    for a in 0..n {
        for b in 0..n {
            if subj_lev[a] == subj_lev[b] {
                v.add_assign(a, b, g_s);
                dv[0].add_assign(a, b, 1.0);
            }
            if item_lev[a] == item_lev[b] {
                v.add_assign(a, b, g_i);
                dv[1].add_assign(a, b, 1.0);
            }
        }
    }
    for s in 0..n_subj {
        let idx: Vec<usize> = (0..n).filter(|&i| subj_lev[i] == s).collect();
        let vis: Vec<usize> = idx.iter().map(|&i| visit_idx[i]).collect();
        let r_b = CovType::Ar1
            .build_submatrix(n_visits, &fit.r_theta, &vis, None)
            .expect("R_b");
        let d1_b = CovType::Ar1
            .deriv1_submatrix(n_visits, &fit.r_theta, &vis, None)
            .expect("d1_b");
        let d2_b = CovType::Ar1
            .deriv2_submatrix(n_visits, &fit.r_theta, &vis, None)
            .expect("d2_b");
        for (ra, &ia) in idx.iter().enumerate() {
            for (rb, &ib) in idx.iter().enumerate() {
                v.add_assign(ia, ib, r_b.get(ra, rb));
                dv[2].add_assign(ia, ib, d1_b[0].get(ra, rb));
                dv[3].add_assign(ia, ib, d1_b[1].get(ra, rb));
                d2v[2][2].add_assign(ia, ib, d2_b[0][0].get(ra, rb));
                d2v[2][3].add_assign(ia, ib, d2_b[0][1].get(ra, rb));
                d2v[3][2].add_assign(ia, ib, d2_b[1][0].get(ra, rb));
                d2v[3][3].add_assign(ia, ib, d2_b[1][1].get(ra, rb));
            }
        }
    }

    let (v_inv, _) = v.spd_inv_logdet().expect("V inv");
    let x = &spec.x;
    let phi = x
        .transpose_mul(&v_inv.matmul(x).expect("VX"))
        .expect("XVX")
        .spd_inv_logdet()
        .expect("Phi")
        .0;
    let vinv_x = v_inv.matmul(x).expect("VinvX");
    let p_proj = {
        let mid = vinv_x
            .matmul(&phi)
            .expect("vp")
            .matmul(&vinv_x.transpose())
            .expect("vpv");
        let mut pm = v_inv.clone();
        for (d, &s) in pm.data.iter_mut().zip(mid.data.iter()) {
            *d -= s;
        }
        pm
    };

    let mut p_star = Vec::with_capacity(q);
    for dvk in &dv {
        p_star.push(
            vinv_x
                .transpose_mul(&dvk.matmul(&vinv_x).expect("dx"))
                .expect("xdx"),
        );
    }
    let mut info = DenseMatrix::zeros(q, q);
    for i in 0..q {
        for j in 0..q {
            let pvi = p_proj.matmul(&dv[i]).expect("pvi");
            let pvj = p_proj.matmul(&dv[j]).expect("pvj");
            info.set(i, j, 0.5 * pvi.trace_product(&pvj).expect("tr"));
        }
    }
    let (w, _) = info.sym_spd_pinv(1e-12).expect("W");

    let mut inner = DenseMatrix::zeros(p, p);
    for i in 0..q {
        for j in 0..q {
            let qij = vinv_x
                .transpose_mul(
                    &dv[i]
                        .matmul(&v_inv.matmul(&dv[j].matmul(&vinv_x).expect("1")).expect("2"))
                        .expect("3"),
                )
                .expect("Qij");
            let rij = vinv_x
                .transpose_mul(&d2v[i][j].matmul(&vinv_x).expect("4"))
                .expect("Rij");
            let pi_phi_pj = p_star[i]
                .matmul(&phi)
                .expect("p1")
                .matmul(&p_star[j])
                .expect("p2");
            for r in 0..p {
                for c in 0..p {
                    inner.add_assign(
                        r,
                        c,
                        2.0 * w.get(i, j)
                            * (qij.get(r, c) - pi_phi_pj.get(r, c) - 0.25 * rij.get(r, c)),
                    );
                }
            }
        }
    }
    // KR2 s_m term
    for (m_k, dvm) in dv.iter().enumerate().take(q) {
        let mut s_m = 0.0;
        let pvm = p_proj.matmul(dvm).expect("pvm");
        for (i, d2_row) in d2v.iter().enumerate().take(q) {
            for (j, d2_ij) in d2_row.iter().enumerate().take(q) {
                let pvij = p_proj.matmul(d2_ij).expect("pvij");
                s_m += w.get(i, j) * pvij.trace_product(&pvm).expect("tr_kr2");
            }
        }
        for (l, p_l) in p_star.iter().enumerate().take(q) {
            let coef = 0.25 * w.get(l, m_k) * s_m;
            for k in 0..(p * p) {
                inner.data[k] += coef * p_l.data[k];
            }
        }
    }
    let lam_kr = phi.matmul(&inner).expect("1").matmul(&phi).expect("2");
    let mut phi_a_ref = phi.clone();
    for k in 0..(p * p) {
        phi_a_ref.data[k] += lam_kr.data[k];
    }
    phi_a_ref.symmetrize().expect("sym");

    for r in 0..p {
        for c in 0..p {
            assert!(
                (kr2.phi_a.get(r, c) - phi_a_ref.get(r, c)).abs() < 1e-10,
                "KR2 Phi_A mismatch at ({r},{c}): got {}, ref {}",
                kr2.phi_a.get(r, c),
                phi_a_ref.get(r, c)
            );
        }
    }
}

#[test]
fn crossed_boundary_zero_variance_and_single_obs_groups() {
    let mut seed = 0xDEAD_BEEF_1234_u64;
    // Unbalanced crossed design with single-observation clusters and zero variance on B
    let mut y = Vec::new();
    let mut x_data = Vec::new();
    let mut lev_a = Vec::new();
    let mut lev_b = Vec::new();
    let u_a: Vec<f64> = (0..12).map(|_| 0.9 * lcg_normal(&mut seed)).collect();
    for (a, &ua_val) in u_a.iter().enumerate() {
        let count = if a < 3 { 1 } else { 5 }; // single-observation groups m = 1!
        for k in 0..count {
            let b = (a * 3 + k) % 15;
            let x1 = lcg_normal(&mut seed);
            y.push(1.0 + 0.7 * x1 + ua_val + 0.5 * lcg_normal(&mut seed));
            x_data.push(1.0);
            x_data.push(x1);
            lev_a.push(a);
            lev_b.push(b);
        }
    }
    let n = y.len();
    let z1 = DenseMatrix::from_vec(n, 1, vec![1.0; n]).expect("Z");
    let spec = LmmSpec {
        y,
        x: DenseMatrix::from_vec(n, 2, x_data).expect("X"),
        x_names: vec!["intercept".into(), "x1".into()],
        weights: None,
        g_terms: vec![
            RandomTermSpec {
                name: "A".into(),
                levels: lev_a,
                z: z1.clone(),
                cov_type: CovType::Id,
            },
            RandomTermSpec {
                name: "B".into(),
                levels: lev_b,
                z: z1,
                cov_type: CovType::Id,
            },
        ],
        r_side: None,
        method: EstimationMethod::Reml,
        ordering: OrderingStrategy::Amd,
        max_iter: 150,
        tol: 1e-8,
        num_threads: 1,
    };
    let fit = fit_lmm(&spec).expect("boundary/unbalanced crossed fit");
    assert!(fit.log_lik.is_finite());
    assert!(fit.random_terms[1].g_matrix.get(0, 0) < 0.2);
    let kr = compute_kr(&fit, true).expect("KR2 at boundary");
    let est = estimate_with_kr(
        &fit,
        "x1",
        &[0.0, 1.0],
        DdfMethod::KenwardRoger2,
        Some(&kr),
        0.05,
    )
    .expect("estimate at boundary");
    assert!(est.df.is_finite() && est.df >= 1.0);
}

#[test]
fn malformed_inputs_and_crafted_mxlm_headers_return_err() {
    // 1. NaN / Inf / empty y / mismatched weights
    let base = LmmSpec {
        y: vec![1.0, 2.0, 3.0],
        x: DenseMatrix::from_vec(3, 1, vec![1.0, 1.0, 1.0]).expect("X"),
        x_names: vec!["intercept".into()],
        weights: None,
        g_terms: Vec::new(),
        r_side: None,
        method: EstimationMethod::Reml,
        ordering: OrderingStrategy::Amd,
        max_iter: 50,
        tol: 1e-8,
        num_threads: 1,
    };
    let mut bad_nan = base.clone();
    bad_nan.y[1] = f64::NAN;
    assert!(fit_lmm(&bad_nan).is_err());

    let mut bad_inf = base.clone();
    bad_inf.x.set(0, 0, f64::INFINITY);
    assert!(fit_lmm(&bad_inf).is_err());

    let mut bad_w = base.clone();
    bad_w.weights = Some(vec![1.0, -0.5, 1.0]);
    assert!(fit_lmm(&bad_w).is_err());

    let mut bad_empty = base.clone();
    bad_empty.y.clear();
    assert!(fit_lmm(&bad_empty).is_err());

    // 2. Malformed CSV
    assert!(CsvTable::parse("").is_err());
    assert!(CsvTable::parse("a,b\n\"unclosed").is_err());
    assert!(CsvTable::parse("a,b\n1,2\n3").is_err());
    let tbl = CsvTable::parse("y,x\nnot_a_num,1.0\n").expect("parse");
    assert!(tbl.get_f64_col("y").is_err());

    // 3. Truncated and crafted giant MXLM headers must return Err without panic/OOM
    let valid_bytes = encode_lmm_binary(&base);
    assert!(decode_lmm_binary(&valid_bytes[..12]).is_err());
    let mut bad_magic = valid_bytes.clone();
    bad_magic[0] = b'X';
    assert!(decode_lmm_binary(&bad_magic).is_err());

    let mut giant_n = Vec::new();
    giant_n.extend_from_slice(b"MXLM");
    giant_n.extend_from_slice(&1u32.to_le_bytes()); // version
    giant_n.extend_from_slice(&u64::MAX.to_le_bytes()); // giant n
    giant_n.extend_from_slice(&1u32.to_le_bytes()); // p
    giant_n.extend_from_slice(&0u32.to_le_bytes()); // method
    giant_n.extend_from_slice(&0u32.to_le_bytes()); // ordering
    giant_n.extend_from_slice(&50u32.to_le_bytes()); // max_iter
    giant_n.extend_from_slice(&1e-8f64.to_le_bytes()); // tol
    giant_n.extend_from_slice(&1u32.to_le_bytes()); // threads
    assert!(decode_lmm_binary(&giant_n).is_err());

    let mut giant_p = Vec::new();
    giant_p.extend_from_slice(b"MXLM");
    giant_p.extend_from_slice(&1u32.to_le_bytes());
    giant_p.extend_from_slice(&10u64.to_le_bytes());
    giant_p.extend_from_slice(&u32::MAX.to_le_bytes()); // giant p
    giant_p.extend_from_slice(&0u32.to_le_bytes());
    giant_p.extend_from_slice(&0u32.to_le_bytes());
    giant_p.extend_from_slice(&50u32.to_le_bytes());
    giant_p.extend_from_slice(&1e-8f64.to_le_bytes());
    giant_p.extend_from_slice(&1u32.to_le_bytes());
    assert!(decode_lmm_binary(&giant_p).is_err());
}
