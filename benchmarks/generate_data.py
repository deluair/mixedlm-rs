#!/usr/bin/env python3
"""Deterministic seeded data generators for mixedlm-rs parity and scale benchmarks."""

from __future__ import annotations

import numpy as np


def generate_nested_lmm(n_schools: int = 25, n_classes: int = 4, m_per_class: int = 8, seed: int = 20261) -> dict:
    """Generates a 3-level nested LMM (students in classes in schools) with random slopes."""
    rng = np.random.default_rng(seed)
    n = n_schools * n_classes * m_per_class
    u_school = rng.normal(0.0, 0.85, size=n_schools)
    u_class_int = rng.normal(0.0, 0.55, size=n_schools * n_classes)
    u_class_slp = rng.normal(0.0, 0.30, size=n_schools * n_classes)

    y = np.empty(n, dtype=np.float64)
    x = np.empty((n, 3), dtype=np.float64)
    school_lev = []
    class_lev = []
    z_school = []
    z_class = []

    idx = 0
    for s in range(n_schools):
        for c in range(n_classes):
            cid = s * n_classes + c
            for _ in range(m_per_class):
                x1 = float(rng.normal())
                x2 = float(rng.normal())
                x[idx] = [1.0, x1, x2]
                y[idx] = (
                    2.5
                    + 1.3 * x1
                    - 0.7 * x2
                    + u_school[s]
                    + u_class_int[cid]
                    + u_class_slp[cid] * x1
                    + float(rng.normal(0.0, 0.65))
                )
                school_lev.append(s)
                class_lev.append(cid)
                z_school.append([1.0])
                z_class.append([1.0, x1])
                idx += 1

    return {
        "y": y.tolist(),
        "x": x.tolist(),
        "x_names": ["intercept", "x1", "x2"],
        "g_terms": [
            {"name": "school", "levels": school_lev, "z": z_school, "cov_type": "ID"},
            {"name": "class", "levels": class_lev, "z": z_class, "cov_type": "UN"},
        ],
        "method": "REML",
        "ddf": "KR2",
        "tol": 1e-11,
    }


def generate_crossed_lmm(n_a: int = 18, n_b: int = 14, n_obs: int = 240, seed: int = 20262) -> dict:
    """Generates an unbalanced 2-way crossed random-effects LMM (A x B)."""
    rng = np.random.default_rng(seed)
    ua = rng.normal(0.0, 0.9, size=n_a)
    ub = rng.normal(0.0, 0.7, size=n_b)
    y = np.empty(n_obs, dtype=np.float64)
    x = np.empty((n_obs, 3), dtype=np.float64)
    lev_a = []
    lev_b = []
    z1 = [[1.0] for _ in range(n_obs)]

    for i in range(n_obs):
        a = int((i * 7 + rng.integers(0, 3)) % n_a)
        b = int((i * 11 + rng.integers(0, 3)) % n_b)
        x1 = float(rng.normal())
        x2 = float(rng.normal())
        x[i] = [1.0, x1, x2]
        y[i] = 1.8 + 1.25 * x1 - 0.85 * x2 + ua[a] + ub[b] + float(rng.normal(0.0, 0.6))
        lev_a.append(a)
        lev_b.append(b)

    return {
        "y": y.tolist(),
        "x": x.tolist(),
        "x_names": ["intercept", "x1", "x2"],
        "g_terms": [
            {"name": "A", "levels": lev_a, "z": z1, "cov_type": "ID"},
            {"name": "B", "levels": lev_b, "z": z1, "cov_type": "ID"},
        ],
        "method": "REML",
        "ddf": "KR2",
        "tol": 1e-11,
        "max_iter": 200,
    }


def generate_repeated_lmm(
    n_subjects: int = 120,
    n_visits: int = 4,
    cov_type: str = "AR(1)",
    seed: int = 20263,
) -> dict:
    """Generates a longitudinal repeated-measures dataset with dropout."""
    rng = np.random.default_rng(seed)
    true_cov = np.array(
        [
            [1.00, 0.62, 0.40, 0.25],
            [0.62, 1.35, 0.68, 0.44],
            [0.40, 0.68, 1.60, 0.72],
            [0.25, 0.44, 0.72, 1.85],
        ],
        dtype=np.float64,
    )
    chol = np.linalg.cholesky(true_cov)

    y_list = []
    x_list = []
    subj_list = []
    visit_list = []
    coords_list = []

    for s in range(n_subjects):
        trt = 1.0 if (s % 2 == 1) else 0.0
        base = float(rng.normal())
        eps = chol @ rng.normal(size=n_visits)
        for v in range(n_visits):
            if v >= 2 and rng.random() < 0.06 * v:
                continue
            vf = float(v)
            mu = 5.0 + 0.7 * trt + 0.4 * vf + 0.35 * trt * vf - 0.3 * base
            y_list.append(float(mu + eps[v]))
            x_list.append([1.0, trt, vf, trt * vf, base])
            subj_list.append(s)
            visit_list.append(v)
            coords_list.append([vf, 0.1 * (s % 4)])

    r_side: dict = {
        "subjects": subj_list,
        "visit_indices": visit_list,
        "cov_type": cov_type,
        "dim": n_visits,
    }
    if cov_type == "SP(POW)":
        r_side["coords"] = coords_list

    return {
        "y": y_list,
        "x": x_list,
        "x_names": ["intercept", "trt", "visit", "trt_x_visit", "baseline"],
        "g_terms": [],
        "r_side": r_side,
        "method": "REML",
        "ddf": "KR2",
        "tol": 1e-11,
        "max_iter": 250,
    }


def generate_binomial_glmm(n_clusters: int = 80, m_per_cluster: int = 8, q_points: int = 9, seed: int = 20264) -> dict:
    """Generates a clustered Binomial-Logit GLMM dataset."""
    rng = np.random.default_rng(seed)
    y = []
    x = []
    levels = []
    z = []
    for c in range(n_clusters):
        u = float(rng.normal(0.0, 0.75))
        for _ in range(m_per_cluster):
            x1 = float(rng.normal())
            x2 = 1.0 if rng.random() < 0.5 else 0.0
            eta = -0.35 + 0.9 * x1 + 0.45 * x2 + u
            prob = 1.0 / (1.0 + np.exp(-eta))
            yi = 1.0 if rng.random() < prob else 0.0
            y.append(yi)
            x.append([1.0, x1, x2])
            levels.append(c)
            z.append([1.0])

    return {
        "y": y,
        "x": x,
        "x_names": ["intercept", "x1", "x2"],
        "g_terms": [{"name": "cluster", "levels": levels, "z": z, "cov_type": "ID"}],
        "family": "BINOMIAL",
        "link": "LOGIT",
        "method": "AGQ",
        "q_points": q_points,
        "tol": 1e-9,
        "max_iter": 120,
    }


def generate_poisson_glmm(n_clusters: int = 60, m_per_cluster: int = 8, q_points: int = 9, seed: int = 20265) -> dict:
    """Generates a clustered Poisson-Log GLMM dataset."""
    rng = np.random.default_rng(seed)
    y = []
    x = []
    levels = []
    z = []
    for c in range(n_clusters):
        u = float(rng.normal(0.0, 0.45))
        for _ in range(m_per_cluster):
            x1 = float(rng.normal(0.0, 0.6))
            eta = 0.7 + 0.55 * x1 + u
            yi = float(rng.poisson(np.exp(eta)))
            y.append(yi)
            x.append([1.0, x1])
            levels.append(c)
            z.append([1.0])
    return {
        "y": y,
        "x": x,
        "x_names": ["intercept", "x1"],
        "g_terms": [{"name": "cluster", "levels": levels, "z": z, "cov_type": "ID"}],
        "family": "POISSON",
        "link": "LOG",
        "method": "AGQ",
        "q_points": q_points,
        "tol": 1e-9,
        "max_iter": 120,
    }
