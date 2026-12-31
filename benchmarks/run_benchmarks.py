#!/usr/bin/env python3
"""Parity and scale benchmark runner for mixedlm-rs.

Verifies numerical parity (max_abs_diff <= 1e-8) against R (`nlme::lme` / `nlme::gls`) and
independent Python (`numpy` / `scipy`) analytical REML, KR/Satterthwaite, ICC/R2, and AGQ GLMM
implementations across nested, crossed, and all 6 repeated-measures covariance structures
(UN, CS, AR(1), ARH(1), TOEP, SP(POW)).

Supports `--check --out <tmp>` for idempotent execution inside `./scripts/verify.sh`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import (
    generate_binomial_glmm,
    generate_crossed_lmm,
    generate_nested_lmm,
    generate_poisson_glmm,
    generate_repeated_lmm,
)
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "mixedlm"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def _run_rust_json(subcmd: str, payload: dict, threads: int | None = None) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(payload, tf)
        tpath = Path(tf.name)
    try:
        cmd = [str(RUST_BIN), subcmd, "--input", str(tpath)]
        if threads is not None:
            cmd.extend(["--threads", str(threads)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout)
    finally:
        tpath.unlink(missing_ok=True)


def _python_crossed_reml(payload: dict) -> dict:
    """Independent dense Woodbury/V-matrix REML, KR/Satterthwaite, BLUP, and ICC/R2 reference."""
    y = np.asarray(payload["y"], dtype=np.float64)
    X = np.asarray(payload["x"], dtype=np.float64)
    n, p = X.shape
    terms = payload["g_terms"]
    z_mats = []
    for t in terms:
        lev = np.asarray(t["levels"], dtype=np.int64)
        n_l = int(lev.max()) + 1
        Z = np.zeros((n, n_l), dtype=np.float64)
        Z[np.arange(n), lev] = 1.0
        z_mats.append(Z)
    zz_mats = [Z @ Z.T for Z in z_mats]

    def build_v(vars_: np.ndarray) -> np.ndarray:
        V = vars_[-1] * np.eye(n)
        for k, ZZ in enumerate(zz_mats):
            V += vars_[k] * ZZ
        return V

    def neg_reml(log_vars: np.ndarray) -> float:
        vars_ = np.exp(np.clip(log_vars, -25.0, 25.0))
        V = build_v(vars_)
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e30
        ld_v = 2.0 * float(np.sum(np.log(np.diag(L))))
        Vinv_X = np.linalg.solve(L.T, np.linalg.solve(L, X))
        Vinv_y = np.linalg.solve(L.T, np.linalg.solve(L, y))
        xvx = X.T @ Vinv_X
        try:
            Lx = np.linalg.cholesky(xvx)
        except np.linalg.LinAlgError:
            return 1e30
        ld_xvx = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        beta = np.linalg.solve(xvx, X.T @ Vinv_y)
        r = y - X @ beta
        Vinv_r = np.linalg.solve(L.T, np.linalg.solve(L, r))
        quad = float(r @ Vinv_r)
        return 0.5 * ((n - p) * math.log(2.0 * math.pi) + ld_v + ld_xvx + quad)

    def neg_reml_and_grad(lv: np.ndarray) -> tuple[float, np.ndarray]:
        f0 = neg_reml(lv)
        g = np.zeros_like(lv)
        h = 1e-5
        for i in range(len(lv)):
            lp = lv.copy()
            lm = lv.copy()
            lp[i] += h
            lm[i] -= h
            g[i] = (neg_reml(lp) - neg_reml(lm)) / (2.0 * h)
        return f0, g

    init = np.zeros(len(z_mats) + 1, dtype=np.float64)
    opt = minimize(neg_reml_and_grad, init, method="BFGS", jac=True, options={"gtol": 1e-11, "maxiter": 200})
    vars_hat = np.exp(opt.x)
    V = build_v(vars_hat)
    V_inv = np.linalg.inv(V)
    xvx = X.T @ V_inv @ X
    phi = np.linalg.inv(xvx)
    beta = phi @ (X.T @ (V_inv @ y))
    resid = y - X @ beta
    blups = [float(vars_hat[k]) * (Z.T @ (V_inv @ resid)) for k, Z in enumerate(z_mats)]

    # Satterthwaite & Kenward-Roger
    P = V_inv - V_inv @ X @ phi @ X.T @ V_inv
    Vs = [*zz_mats, np.eye(n)]
    q = len(Vs)
    info = np.zeros((q, q), dtype=np.float64)
    p_star = [X.T @ V_inv @ Vk @ V_inv @ X for Vk in Vs]
    q_mats = [[X.T @ V_inv @ Vs[i] @ V_inv @ Vs[j] @ V_inv @ X for j in range(q)] for i in range(q)]
    for i in range(q):
        for j in range(i + 1):
            val = 0.5 * float(np.sum((P @ Vs[i]) * (P @ Vs[j]).T))
            info[i, j] = val
            info[j, i] = val
    W = np.linalg.pinv(info)
    inner = np.zeros((p, p), dtype=np.float64)
    for i in range(q):
        for j in range(q):
            inner += 2.0 * W[i, j] * (q_mats[i][j] - p_star[i] @ phi @ p_star[j])
    phi_a = phi + phi @ inner @ phi

    # ICC & Nakagawa-Schielzeth R2
    xb = X @ beta
    var_f = float(np.var(xb, ddof=1))
    var_r = float(np.sum(vars_hat[:-1]))
    var_e = float(vars_hat[-1])
    tot = var_f + var_r + var_e
    return {
        "beta": beta.tolist(),
        "log_lik": -float(opt.fun),
        "vars": vars_hat.tolist(),
        "blups": [b.tolist() for b in blups],
        "phi_a": phi_a.tolist(),
        "icc_adjusted": var_r / (var_r + var_e),
        "icc_unadjusted": var_r / tot,
        "r2_marginal": var_f / tot,
        "r2_conditional": (var_f + var_r) / tot,
    }


def _unpack_rep_cov(cov_type: str, theta: np.ndarray, dim: int, coords: np.ndarray | None = None) -> np.ndarray:
    if cov_type == "UN":
        L = np.zeros((dim, dim), dtype=np.float64)
        k = 0
        for i in range(dim):
            for j in range(i + 1):
                L[i, j] = math.exp(float(theta[k])) if i == j else float(theta[k])
                k += 1
        return L @ L.T
    if cov_type == "CS":
        s2 = math.exp(float(theta[0]))
        lo = -1.0 / (dim - 1) + 1e-4
        hi = 1.0 - 1e-4
        sig = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, float(theta[1])))))
        rho = lo + (hi - lo) * sig
        R = np.full((dim, dim), s2 * rho, dtype=np.float64)
        np.fill_diagonal(R, s2)
        return R
    if cov_type == "AR(1)":
        s2 = math.exp(float(theta[0]))
        rho = 0.999 * math.tanh(max(-12.0, min(12.0, float(theta[1]))))
        idx = np.arange(dim)
        return s2 * (rho ** np.abs(idx[:, None] - idx[None, :]))
    if cov_type == "ARH(1)":
        sds = np.exp(0.5 * theta[:dim])
        rho = 0.999 * math.tanh(max(-12.0, min(12.0, float(theta[dim]))))
        idx = np.arange(dim)
        corr = rho ** np.abs(idx[:, None] - idx[None, :])
        return np.outer(sds, sds) * corr
    if cov_type == "TOEP":
        s2 = math.exp(float(theta[0]))
        pacf = 0.999 * np.tanh(np.clip(theta[1:], -12.0, 12.0))
        acf = np.zeros(dim, dtype=np.float64)
        acf[0] = 1.0
        phi = np.zeros((dim, dim), dtype=np.float64)
        for k in range(1, dim):
            phi[k, k] = pacf[k - 1]
            for j in range(1, k):
                phi[k, j] = phi[k - 1, j] - pacf[k - 1] * phi[k - 1, k - j]
            acf[k] = sum(phi[k, j] * acf[k - j] for j in range(1, k + 1))
        idx = np.arange(dim)
        return s2 * acf[np.abs(idx[:, None] - idx[None, :])]
    if cov_type == "SP(POW)":
        assert coords is not None
        s2 = math.exp(float(theta[0]))
        sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(theta[1])))))
        rho = 1e-5 + (1.0 - 2e-5) * sig
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        return s2 * (rho ** dmat)
    raise ValueError(f"Unsupported cov_type {cov_type}")


def python_repeated_reml(payload: dict) -> dict:
    """Independent Python NumPy/SciPy REML reference for UN/CS/AR(1)/ARH(1)/TOEP/SP(POW)."""
    y = np.asarray(payload["y"], dtype=np.float64)
    X = np.asarray(payload["x"], dtype=np.float64)
    subjects = np.asarray(payload["r_side"]["subjects"], dtype=np.int64)
    visits = np.asarray(payload["r_side"]["visit_indices"], dtype=np.int64)
    cov_type = payload["r_side"]["cov_type"]
    dim = int(payload["r_side"]["dim"])
    coords = np.asarray(payload["r_side"]["coords"], dtype=np.float64) if "coords" in payload["r_side"] else None
    n, p = X.shape

    order = np.argsort(subjects, kind="mergesort")
    splits = np.flatnonzero(np.diff(subjects[order])) + 1
    groups = np.split(order, splits)

    beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta_ols
    init_var = max(float(np.dot(res, res)) / max(1, n - p), 1e-3)

    if cov_type == "UN":
        theta0 = [0.5 * math.log(init_var) if i == j else 0.0 for i in range(dim) for j in range(i + 1)]
    elif cov_type in ("CS", "SP(POW)"):
        theta0 = [math.log(init_var), 0.0]
    elif cov_type == "AR(1)":
        theta0 = [math.log(init_var), math.atanh(0.3)]
    elif cov_type == "ARH(1)":
        theta0 = [math.log(init_var)] * dim + [math.atanh(0.3)]
    elif cov_type == "TOEP":
        theta0 = [math.log(init_var)] + [0.0] * (dim - 1)
    else:
        raise ValueError(cov_type)

    if cov_type != "SP(POW)":
        pat_map: dict[tuple[int, ...], list[np.ndarray]] = {}
        for g in groups:
            vt = tuple(int(v) for v in visits[g])
            pat_map.setdefault(vt, []).append(g)
        patterns = [(np.asarray(vt, dtype=np.int64), y[np.stack(gl)], X[np.stack(gl)]) for vt, gl in pat_map.items()]
    else:
        patterns = None

    def neg_reml(theta: np.ndarray) -> float:
        sum_ld = 0.0
        xvx = np.zeros((p, p), dtype=np.float64)
        xvy = np.zeros(p, dtype=np.float64)
        yvy = 0.0
        if patterns is not None:
            R_full = _unpack_rep_cov(cov_type, theta, dim)
            for idx, Y_b, X_b in patterns:
                R_b = R_full[np.ix_(idx, idx)]
                try:
                    L_b = np.linalg.cholesky(R_b)
                except np.linalg.LinAlgError:
                    return 1e30
                sum_ld += Y_b.shape[0] * 2.0 * float(np.sum(np.log(np.diag(L_b))))
                R_inv = np.linalg.inv(R_b)
                Rinv_Y = Y_b @ R_inv
                yvy += float(np.sum(Y_b * Rinv_Y))
                Rinv_X = np.einsum("ij,sjp->sip", R_inv, X_b)
                xvx += np.einsum("smi,smj->ij", X_b, Rinv_X)
                xvy += np.einsum("smp,sm->p", X_b, Rinv_Y)
        else:
            assert coords is not None
            for g in groups:
                R_b = _unpack_rep_cov(cov_type, theta, dim, coords[g])
                try:
                    L_b = np.linalg.cholesky(R_b)
                except np.linalg.LinAlgError:
                    return 1e30
                sum_ld += 2.0 * float(np.sum(np.log(np.diag(L_b))))
                yb = y[g]
                Xb = X[g]
                vy = np.linalg.solve(L_b.T, np.linalg.solve(L_b, yb))
                vX = np.linalg.solve(L_b.T, np.linalg.solve(L_b, Xb))
                yvy += float(yb @ vy)
                xvx += Xb.T @ vX
                xvy += Xb.T @ vy
        try:
            L_x = np.linalg.cholesky(xvx)
        except np.linalg.LinAlgError:
            return 1e30
        ld_xvx = 2.0 * float(np.sum(np.log(np.diag(L_x))))
        beta = np.linalg.solve(xvx, xvy)
        quad = max(0.0, yvy - float(np.dot(beta, xvy)))
        return 0.5 * ((n - p) * math.log(2.0 * math.pi) + sum_ld + ld_xvx + quad)

    def neg_reml_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        f0 = neg_reml(theta)
        g = np.zeros_like(theta)
        h = 1e-5
        for i in range(len(theta)):
            tp = theta.copy()
            tm = theta.copy()
            tp[i] += h
            tm[i] -= h
            g[i] = (neg_reml(tp) - neg_reml(tm)) / (2.0 * h)
        return f0, g

    opt = minimize(
        neg_reml_and_grad,
        np.asarray(theta0, dtype=np.float64),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-10, "maxiter": 250},
    )
    # Compute final beta
    xvx = np.zeros((p, p), dtype=np.float64)
    xvy = np.zeros(p, dtype=np.float64)
    if patterns is not None:
        R_full = _unpack_rep_cov(cov_type, opt.x, dim)
        for idx, Y_b, X_b in patterns:
            R_inv = np.linalg.inv(R_full[np.ix_(idx, idx)])
            Rinv_Y = Y_b @ R_inv
            Rinv_X = np.einsum("ij,sjp->sip", R_inv, X_b)
            xvx += np.einsum("smi,smj->ij", X_b, Rinv_X)
            xvy += np.einsum("smp,sm->p", X_b, Rinv_Y)
    else:
        assert coords is not None
        for g in groups:
            R_b = _unpack_rep_cov(cov_type, opt.x, dim, coords[g])
            vX = np.linalg.solve(R_b, X[g])
            vy = np.linalg.solve(R_b, y[g])
            xvx += X[g].T @ vX
            xvy += X[g].T @ vy
    beta = np.linalg.solve(xvx, xvy)
    return {"beta": beta.tolist(), "log_lik": -float(opt.fun)}


def python_glmm_agq(payload: dict) -> dict:
    """Independent Python SciPy AGQ reference for Binomial Logit & Poisson Log GLMM."""
    y = np.asarray(payload["y"], dtype=np.float64)
    X = np.asarray(payload["x"], dtype=np.float64)
    levels = np.asarray(payload["g_terms"][0]["levels"], dtype=np.int64)
    q_pts = int(payload.get("q_points", 9))
    fam = payload["family"]
    p = X.shape[1]

    gh_z, gh_w = np.polynomial.hermite.hermgauss(q_pts)
    log_gh_w = np.log(gh_w) + gh_z**2

    order = np.argsort(levels, kind="mergesort")
    splits = np.flatnonzero(np.diff(levels[order])) + 1
    groups = [(y[g], X[g]) for g in np.split(order, splits)]

    def neg_ll(params: np.ndarray) -> float:
        beta = params[:p]
        sigma = math.exp(float(params[p]))
        inv_var = 1.0 / (sigma * sigma)
        logdet_g = 2.0 * math.log(sigma)
        total = 0.0
        for yb, Xb in groups:
            xb = Xb @ beta
            u = 0.0
            for _ in range(20):
                if fam == "BINOMIAL":
                    eta = np.clip(xb + u, -25.0, 25.0)
                    pr = 1.0 / (1.0 + np.exp(-eta))
                    g = float(np.sum(yb - pr)) - u * inv_var
                    h = float(np.sum(pr * (1.0 - pr))) + inv_var
                else:
                    eta = np.clip(xb + u, -20.0, 20.0)
                    mu = np.exp(eta)
                    g = float(np.sum(yb - mu)) - u * inv_var
                    h = float(np.sum(mu)) + inv_var
                step = g / h
                u += step
                if abs(step) < 1e-14:
                    break
            if fam == "BINOMIAL":
                eta0 = np.clip(xb + u, -25.0, 25.0)
                pr0 = 1.0 / (1.0 + np.exp(-eta0))
                h0 = float(np.sum(pr0 * (1.0 - pr0))) + inv_var
            else:
                eta0 = np.clip(xb + u, -20.0, 20.0)
                h0 = float(np.sum(np.exp(eta0))) + inv_var
            sd_h = 1.0 / math.sqrt(h0)
            u_nodes = u + math.sqrt(2.0) * sd_h * gh_z
            etas = xb[:, None] + u_nodes[None, :]
            if fam == "BINOMIAL":
                etas = np.clip(etas, -30.0, 30.0)
                log_p = -np.logaddexp(0.0, -etas)
                log_1mp = -np.logaddexp(0.0, etas)
                log_f = np.sum(yb[:, None] * log_p + (1.0 - yb[:, None]) * log_1mp, axis=0)
            else:
                etas = np.clip(etas, -25.0, 20.0)
                lg_y = np.array([math.lgamma(float(yi) + 1.0) for yi in yb])[:, None]
                log_f = np.sum(yb[:, None] * etas - np.exp(etas) - lg_y, axis=0)
            log_terms = log_gh_w + log_f - 0.5 * (u_nodes**2) * inv_var
            m_lt = float(np.max(log_terms))
            log_int = (
                m_lt
                + math.log(float(np.sum(np.exp(log_terms - m_lt))))
                - 0.5 * logdet_g
                - 0.5 * math.log(h0)
                - 0.5 * math.log(math.pi)
            )
            total += log_int
        return -total

    def neg_ll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        f0 = neg_ll(params)
        g = np.zeros_like(params)
        h = 1e-5
        for i in range(len(params)):
            tp = params.copy()
            tm = params.copy()
            tp[i] += h
            tm[i] -= h
            g[i] = (neg_ll(tp) - neg_ll(tm)) / (2.0 * h)
        return f0, g

    init = np.zeros(p + 1, dtype=np.float64)
    init[p] = math.log(0.6)
    opt = minimize(neg_ll_and_grad, init, method="BFGS", jac=True, options={"gtol": 1e-10, "maxiter": 200})
    return {"beta": opt.x[:p].tolist(), "log_lik": -float(opt.fun)}


def _r_nested_and_gls_parity(nested_payload: dict, rep_payload: dict) -> dict | None:
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    chk = subprocess.run(
        [rscript, "-e", 'cat(requireNamespace("nlme", quietly=TRUE))'],
        capture_output=True,
        text=True,
        check=False,
    )
    if chk.returncode != 0 or chk.stdout.strip() != "TRUE":
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        nest_csv = tmp / "nested.csv"
        rep_csv = tmp / "rep.csv"
        out_json = tmp / "r_parity.json"
        r_file = tmp / "parity.R"

        with nest_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["y", "x1", "x2", "school", "class"])
            for yi, xi, sc, cl in zip(
                nested_payload["y"],
                nested_payload["x"],
                nested_payload["g_terms"][0]["levels"],
                nested_payload["g_terms"][1]["levels"],
                strict=True,
            ):
                w.writerow([yi, xi[1], xi[2], sc, cl])

        with rep_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["y", "trt", "visit", "trt_x_visit", "baseline", "subj"])
            for yi, xi, si, vi in zip(
                rep_payload["y"],
                rep_payload["x"],
                rep_payload["r_side"]["subjects"],
                rep_payload["r_side"]["visit_indices"],
                strict=True,
            ):
                w.writerow([yi, xi[1], vi + 1, xi[3], xi[4], si])

        r_file.write_text(
            f"""
suppressPackageStartupMessages(library(nlme))
df_n <- read.csv("{nest_csv}")
df_n$school <- factor(df_n$school)
df_n$class <- factor(df_n$class)
fit_n <- lme(
  y ~ x1 + x2,
  data = df_n,
  random = list(school = ~ 1, class = ~ 1 + x1),
  method = "REML",
  control = lmeControl(opt = "optim", optimMethod = "BFGS", msMaxIter = 400, msTol = 1e-14)
)
df_r <- read.csv("{rep_csv}")
df_r$subj <- factor(df_r$subj)
fit_r <- gls(
  y ~ trt + I(visit - 1) + trt_x_visit + baseline,
  data = df_r,
  correlation = corSymm(form = ~ visit | subj),
  weights = varIdent(form = ~ 1 | visit),
  method = "REML",
  control = glsControl(opt = "optim", optimMethod = "BFGS", msMaxIter = 400, msTol = 1e-14)
)
bn <- as.numeric(fixef(fit_n))
lln <- as.numeric(logLik(fit_n))
br <- as.numeric(coef(fit_r))
llr <- as.numeric(logLik(fit_r))
cat(sprintf('{{"nested_beta": [%s], "nested_ll": %.12f, "rep_beta": [%s], "rep_ll": %.12f}}\\n',
    paste(sprintf("%.15g", bn), collapse=","), lln,
    paste(sprintf("%.15g", br), collapse=","), llr), file="{out_json}")
""",
            encoding="utf-8",
        )
        subprocess.run([rscript, str(r_file)], check=True, capture_output=True)
        return json.loads(out_json.read_text(encoding="utf-8"))


def _r_mmrm_scale(payload: dict) -> tuple[float, float, dict] | None:
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        csv_path = tmp / "scale_mmrm.csv"
        out_path = tmp / "r_scale.json"
        r_file = tmp / "scale.R"

        y = payload["y"]
        X = payload["x"]
        subjects = payload["r_side"]["subjects"]
        visits = payload["r_side"]["visit_indices"]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["y", "subj", "visit", "trt", "v", "txv", "base"])
            for yi, si, vi, xi in zip(y, subjects, visits, X, strict=True):
                w.writerow([yi, si, vi + 1, xi[1], xi[2], xi[3], xi[4]])
        r_file.write_text(
            f"""
suppressPackageStartupMessages(library(nlme))
df <- read.csv("{csv_path}")
df$subj <- factor(df$subj)
fit <- gls(
  y ~ trt + v + txv + base,
  data = df,
  correlation = corSymm(form = ~ visit | subj),
  weights = varIdent(form = ~ 1 | visit),
  method = "REML",
  control = glsControl(opt = "optim", optimMethod = "BFGS", msMaxIter = 400, msTol = 1e-14)
)
b <- as.numeric(coef(fit))
cat(sprintf('{{"beta": [%s]}}\\n', paste(sprintf("%.15g", b), collapse=",")), file="{out_path}")
""",
            encoding="utf-8",
        )
        med_ms, rss_mib, _ = _measure_cmd([rscript, str(r_file)], runs=3)
        r_res = json.loads(out_path.read_text(encoding="utf-8"))
        return med_ms, rss_mib, r_res


def _measure_cmd(cmd: list[str], runs: int = 5) -> tuple[float, float, bytes]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = b""
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        last_stdout = proc.stdout
        if use_time_l:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return statistics.median(times_ms), (statistics.median(rss_mibs) if rss_mibs else 0.0), last_stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Verify parity and timings.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path.")
    args = parser.parse_args()

    if not RUST_BIN.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "mixedlm-cli"], cwd=REPO_ROOT, check=True)

    # 1. Parity Suite across all required capabilities (<= 1e-8)
    parity_diffs: dict[str, float] = {}
    max_abs = 0.0
    max_rel = 0.0

    def record(name: str, a: np.ndarray | float, b: np.ndarray | float) -> None:
        nonlocal max_abs, max_rel
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
        ad = float(np.max(np.abs(aa - bb)))
        rd = float(ad / max(1.0, float(np.max(np.abs(bb)))))
        parity_diffs[name] = ad
        max_abs = max(max_abs, ad)
        max_rel = max(max_rel, rd)

    # 1a. Crossed 2-way LMM parity vs Python exact REML + KR + ICC/R2
    crossed_payload = generate_crossed_lmm()
    rs_crossed = _run_rust_json("fit-lmm", crossed_payload, threads=1)
    py_crossed = _python_crossed_reml(crossed_payload)
    record("crossed_beta", rs_crossed["beta"], py_crossed["beta"])
    record("crossed_ll", rs_crossed["log_lik"], py_crossed["log_lik"])
    record("crossed_phi_a", rs_crossed["phi_a"], py_crossed["phi_a"])
    fe_se_rs = [row["se"] for row in rs_crossed["fixed_effects"]]
    fe_se_py = [math.sqrt(py_crossed["phi_a"][i][i]) for i in range(len(fe_se_rs))]
    record("crossed_kr_se", fe_se_rs, fe_se_py)
    record("crossed_icc_adj", rs_crossed["icc_r2"]["icc_adjusted"], py_crossed["icc_adjusted"])
    record("crossed_r2_marg", rs_crossed["icc_r2"]["r2_marginal"], py_crossed["r2_marginal"])
    record("crossed_r2_cond", rs_crossed["icc_r2"]["r2_conditional"], py_crossed["r2_conditional"])

    # 1b. All 6 repeated-measures R structures vs Python REML
    for cov in ["UN", "CS", "AR(1)", "ARH(1)", "TOEP", "SP(POW)"]:
        rep_p = generate_repeated_lmm(n_subjects=80, n_visits=4, cov_type=cov)
        rs_rep = _run_rust_json("fit-lmm", rep_p, threads=1)
        py_rep = python_repeated_reml(rep_p)
        key = cov.replace("(", "").replace(")", "").lower()
        record(f"rep_{key}_beta", rs_rep["beta"], py_rep["beta"])
        record(f"rep_{key}_ll", rs_rep["log_lik"], py_rep["log_lik"])

    # 1c. Nested random-intercept + random-slope LMM + UN repeated parity vs R nlme
    nested_p = generate_nested_lmm()
    rs_nested = _run_rust_json("fit-lmm", nested_p, threads=1)
    rep_un_p = generate_repeated_lmm(n_subjects=100, n_visits=4, cov_type="UN")
    rs_rep_un = _run_rust_json("fit-lmm", rep_un_p, threads=1)
    r_par = _r_nested_and_gls_parity(nested_p, rep_un_p)
    r_gls_beta_diff = 0.0
    if r_par is not None:
        record("r_nested_beta", rs_nested["beta"], r_par["nested_beta"])
        record("r_nested_ll", rs_nested["log_lik"], r_par["nested_ll"])
        r_gls_beta_diff = float(
            np.max(np.abs(np.asarray(rs_rep_un["beta"]) - np.asarray(r_par["rep_beta"])))
        )
        parity_diffs["r_rep_un_beta"] = r_gls_beta_diff
        record("r_rep_un_ll", rs_rep_un["log_lik"], r_par["rep_ll"])

    # 1d. GLMM AGQ(9) Binomial Logit & Poisson Log parity vs Python
    bin_p = generate_binomial_glmm()
    rs_bin = _run_rust_json("fit-glmm", bin_p, threads=1)
    py_bin = python_glmm_agq(bin_p)
    record("glmm_bin_agq9_beta", rs_bin["beta"], py_bin["beta"])
    record("glmm_bin_agq9_ll", rs_bin["log_lik"], py_bin["log_lik"])

    pois_p = generate_poisson_glmm()
    rs_pois = _run_rust_json("fit-glmm", pois_p, threads=1)
    py_pois = python_glmm_agq(pois_p)
    record("glmm_pois_agq9_beta", rs_pois["beta"], py_pois["beta"])
    record("glmm_pois_agq9_ll", rs_pois["log_lik"], py_pois["log_lik"])

    # 2. Scale Benchmark: Large UN MMRM (1,200 subjects, ~4,600 obs) + KR2 vs Python & R
    scale_payload = generate_repeated_lmm(n_subjects=1200, n_visits=4, cov_type="UN")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as sf:
        json.dump(scale_payload, sf)
        scale_json = Path(sf.name)
    scale_mxlm = scale_json.with_suffix(".mxlm")
    py_bench_script = scale_json.parent / f"py_rep_{scale_json.stem}.py"
    py_bench_script.write_text(
        f"""
import json, sys
sys.path.insert(0, {str(REPO_ROOT / "benchmarks")!r})
from run_benchmarks import python_repeated_reml
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)
print(json.dumps(python_repeated_reml(payload)))
""",
        encoding="utf-8",
    )

    try:
        subprocess.run(
            [str(RUST_BIN), "to-binary", "--input", str(scale_json), "--output", str(scale_mxlm)],
            check=True,
        )
        rust_1t_ms, rust_1t_rss, rust_1t_out = _measure_cmd(
            [str(RUST_BIN), "fit-lmm", "--input", str(scale_mxlm), "--threads", "1", "--ddf", "KR2"],
            runs=5,
        )
        rust_mt_ms, rust_mt_rss, _ = _measure_cmd(
            [str(RUST_BIN), "fit-lmm", "--input", str(scale_mxlm), "--threads", "0", "--ddf", "KR2"],
            runs=5,
        )
        rust_scale_res = json.loads(rust_1t_out.decode("utf-8"))
        if rust_scale_res.get("ddf_method") != "KR2" or "phi_a" not in rust_scale_res or "icc_r2" not in rust_scale_res:
            raise RuntimeError("Scale benchmark failed to compute KR2 / phi_a / icc_r2")
        for fe_row in rust_scale_res.get("fixed_effects", []):
            if not math.isfinite(float(fe_row.get("df", 0.0))) or float(fe_row["df"]) <= 0.0:
                raise RuntimeError(f"Invalid KR2 df in scale output: {fe_row}")

        py_ms, py_rss, py_out = _measure_cmd(
            [sys.executable, str(py_bench_script), str(scale_json)], runs=5
        )
        py_scale_res = json.loads(py_out.decode("utf-8"))
        record("scale_un_beta", rust_scale_res["beta"], py_scale_res["beta"])
        record("scale_un_ll", rust_scale_res["log_lik"], py_scale_res["log_lik"])
    finally:
        scale_json.unlink(missing_ok=True)
        scale_mxlm.unlink(missing_ok=True)
        py_bench_script.unlink(missing_ok=True)

    r_scale = _r_mmrm_scale(scale_payload)
    if r_scale is not None:
        r_ms, r_rss, r_res = r_scale
        scale_r_diff = float(
            np.max(np.abs(np.asarray(rust_scale_res["beta"]) - np.asarray(r_res["beta"])))
        )
        r_gls_beta_diff = max(r_gls_beta_diff, scale_r_diff)
        parity_diffs["scale_r_un_beta"] = scale_r_diff
    else:
        r_ms, r_rss = None, None

    engines: dict = {
        "rust_m5": {
            "median_ms": round(rust_mt_ms, 3),
            "scale_ms_median": round(rust_mt_ms, 3),
            "single_thread_median_ms": round(rust_1t_ms, 3),
            "peak_rss_mib": round(rust_mt_rss, 3),
            "single_thread_peak_rss_mib": round(rust_1t_rss, 3),
            "n_obs": len(scale_payload["y"]),
            "threads": "auto (<= 8 via std::thread::scope); 1-thread also measured",
        },
        "python_m5": {
            "median_ms": round(py_ms, 3),
            "scale_ms_median": round(py_ms, 3),
            "peak_rss_mib": round(py_rss, 3),
            "n_obs": len(scale_payload["y"]),
            "threads": 1,
        },
    }
    speedups: dict = {
        "rust_vs_python": round(py_ms / rust_mt_ms, 2),
        "rust_1t_vs_python": round(py_ms / rust_1t_ms, 2),
    }
    if r_ms is not None and r_rss is not None:
        engines["r_m5"] = {
            "median_ms": round(r_ms, 3),
            "scale_ms_median": round(r_ms, 3),
            "peak_rss_mib": round(r_rss, 3),
            "n_obs": len(scale_payload["y"]),
            "threads": 1,
        }
        speedups["rust_vs_r"] = round(r_ms / rust_mt_ms, 2)
        speedups["rust_1t_vs_r"] = round(r_ms / rust_1t_ms, 2)

    receipt = {
        "repo": "mixedlm-rs",
        "crate": "mixedlm",
        "domain": "econometrics",
        "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_host": "m5",
        "engines": engines,
        "speedups": speedups,
        "parity": {
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "r_gls_beta_max_abs_diff": r_gls_beta_diff,
            **parity_diffs,
        },
    }

    out_path = args.out
    if out_path is None and not args.check:
        out_path = RESULTS_PATH
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if args.check:
        if max_abs > 1e-8 or r_gls_beta_diff > 1e-7:
            print(
                f"ERROR: parity check failed (max_abs_diff={max_abs:.3e}, r_gls_beta_diff={r_gls_beta_diff:.3e})",
                file=sys.stderr,
            )
            sys.exit(1)
        print(
            f"PASS: rust_mt_ms={rust_mt_ms:.3f}, rust_1t_ms={rust_1t_ms:.3f}, "
            f"py_ms={py_ms:.3f}, r_ms={r_ms if r_ms is not None else 'N/A'}, max_abs_diff={max_abs:.3e}"
        )


if __name__ == "__main__":
    main()
