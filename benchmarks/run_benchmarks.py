#!/usr/bin/env python3
"""Same-machine one-way REML comparisons and independent regression checks."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from parity import REPO_ROOT as ROOT
from parity import RUST_BIN, _run_rust_json, parity, python_glmm_agq
from scipy.linalg import solve_triangular

HERE = ROOT / "benchmarks"
DATA = ROOT / "data"
CMS = DATA / "cms_hcris_fy2024_sth.csv"
FF = DATA / "ff49_daily_2000_2026.csv.gz"
STATA = os.getenv("STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
RUNS = 9
FIELDS = ("intercept", "group_variance", "residual_variance", "log_lik_per_row")


def run(*args, cwd=ROOT):
    return subprocess.run(
        args, text=True, capture_output=True, cwd=cwd, check=True, timeout=120
    ).stdout.strip()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(tmp):
    manifest = (DATA / "MANIFEST.md").read_text()
    hashes = {p.name: digest(p.read_bytes()) for p in (CMS, FF)}
    raw = gzip.decompress(FF.read_bytes())
    hashes[FF.stem] = digest(raw)
    for h in hashes.values():
        if h not in manifest:
            raise ValueError("manifest checksum mismatch")
    rows = list(csv.reader(raw.decode().splitlines()))
    assert len(rows) == 6749 and len(set(rows[0])) == 50
    panel = tmp / "panel.csv"
    with panel.open("w") as out:
        out.write("day,y\n")
        prev = ""
        for row in rows[1:]:
            assert len(row) == 50 and row[0] > prev
            prev = row[0]
            for y in row[1:]:
                assert math.isfinite(float(y))
                out.write(f"{prev},{y}\n")
    hashes["panel.csv"] = digest(panel.read_bytes())
    return hashes


def hospital():
    args = [
        RUST_BIN,
        "fit-csv",
        "--input",
        CMS,
        "--y",
        "alos",
        "--x",
        "rural,teaching",
        "--random",
        "(1|state)",
        "--ddf",
        "residual",
        "--vcov",
    ]
    fit = json.loads(run(*args, "CRV2"))
    assert fit["converged"] and fit["n_obs"] == 2977 and fit["robust"]["clusters"] == 55
    with CMS.open() as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 2977 and len(rows[0]) == 18
    ids = np.array([r["state"] for r in rows])
    y = np.array([float(r["alos"]) for r in rows])
    np.testing.assert_allclose(
        y, [float(r["ip_days"]) / float(r["discharges"]) for r in rows], rtol=1e-14
    )
    x = np.array([[1, float(r["rural"]), float(r["teaching"])] for r in rows])
    tau, s2 = (v["value"] for v in fit["cov_params"])
    # Independent, observation-space GLS and block hat matrices at fitted V.
    blocks = []
    for g in np.unique(ids):
        take = ids == g
        l = np.linalg.cholesky(tau + s2 * np.eye(take.sum()))
        blocks.append(
            solve_triangular(l, np.column_stack([x[take], y[take]]), lower=True)
        )
    z = np.vstack(blocks)
    a = z[:, :3]
    beta = np.linalg.lstsq(a, z[:, 3], rcond=None)[0]
    phi = np.linalg.inv(a.T @ a)
    ref = {
        k: np.zeros((3, 3))
        for k in ("HC0", "HC1", "HC2", "HC3", "CRV1", "CRV2", "CRV3", "HAC:2")
    }
    for block in blocks:
        b = block[:, :3]
        e = block[:, 3] - b @ beta
        residual = np.eye(len(b)) - b @ phi @ b.T
        ev, q = np.linalg.eigh(residual)
        for k in range(1, 4):
            u = b.T @ q @ ((q.T @ e) * ev ** (-(k - 1) / 2))
            ref[f"CRV{k}"] += np.outer(u, u)
        scores = b * e[:, None]
        ref["HC0"] += scores.T @ scores
        for k in (2, 3):
            ref[f"HC{k}"] += scores.T @ (scores / np.diag(residual)[:, None] ** (k - 1))
        for lag in (1, 2):
            cross = scores[lag:].T @ scores[:-lag]
            ref["HAC:2"] += (1 - lag / 3) * (cross + cross.T)
    ref["HAC:2"] += ref["HC0"]
    ref["HC1"] = ref["HC0"] * len(y) / (len(y) - 3)
    ref["CRV1"] *= len(blocks) / (len(blocks) - 1)
    errors = {
        "beta": float(np.max(abs(beta - fit["beta"]))),
        "phi": float(np.max(abs(phi - fit["phi"]))),
    }
    for method, meat in ref.items():
        result = json.loads(run(*args, method))["robust"]
        errors[method] = float(np.max(abs(phi @ meat @ phi - result["covariance"])))
    assert max(errors.values()) <= 1e-10
    boot = json.loads(run(*args, "BOOT:999:42"))["robust"]["se"]
    assert all(math.isfinite(v) and v > 0 for v in boot)
    r = np.fromstring(
        run(
            "Rscript",
            "-e",
            """
library(nlme)
d <- read.csv("data/cms_hcris_fy2024_sth.csv")
m <- lme(alos ~ rural+teaching, random=~1|state, data=d, method="REML")
cat(sprintf("%.17g", c(fixef(m),as.numeric(logLik(m)))))
""",
        ),
        sep=" ",
    )
    diff = np.abs(r - [*fit["beta"], fit["log_lik"]])
    assert max(diff) < 1e-6
    levels = np.unique(ids, return_inverse=True)[1].tolist()
    binary = {
        "family": "BINOMIAL",
        "method": "AGQ",
        "q_points": 9,
        "y": x[:, 2].tolist(),
        "x": x[:, :2].tolist(),
        "g_terms": [
            {"name": "state", "levels": levels, "z": [[1]] * len(ids), "cov_type": "ID"}
        ],
    }
    glmm = _run_rust_json("fit-glmm", binary, threads=1)
    reference = python_glmm_agq(binary)
    delta = np.abs(
        np.array([*glmm["beta"], glmm["log_lik"]])
        - [*reference["beta"], reference["log_lik"]]
    )
    assert glmm["converged"] and max(delta) < 1e-6, (glmm["converged"], delta)
    return {
        "teaching_logit_agq9": {
            "beta": glmm["beta"],
            "log_lik": glmm["log_lik"],
            "scipy_beta_ll_abs": delta.tolist(),
        },
        "beta": fit["beta"],
        "model_se": np.sqrt(np.diag(fit["phi"])).tolist(),
        "crv2_se": fit["robust"]["se"],
        "bootstrap_se": boot,
        "log_lik": fit["log_lik"],
        "group_variance": tau,
        "residual_variance": s2,
        "icc": fit["icc_r2"]["icc_adjusted"],
        "max_leverage": fit["robust"]["max_leverage"],
        "rows": len(y),
        "clusters": len(blocks),
        "fixed_v_max_abs": errors,
        "nlme_beta_ll_abs": diff.tolist(),
    }


def measure(tmp):
    flags = ["-O3", "-mcpu=native"]
    run(
        "clang",
        *flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        HERE / "panel.c",
        "-o",
        tmp / "panel_c",
    )
    shutil.copy(HERE / "bench_stata.do", tmp)
    commands = {
        "Rust": [RUST_BIN.parent / "examples" / "panel"],
        "Clang": [tmp / "panel_c"],
        "NumPy": [sys.executable, HERE / "panel.py"],
        "R nlme": ["Rscript", HERE / "panel.R"],
        "Stata mixed": [STATA, "-b", "do", "bench_stata.do"],
    }
    samples = {k: [] for k in commands}
    order = list(commands)
    output = tmp / "result.txt"
    for i in range(RUNS):
        for engine in order[i % len(order) :] + order[: i % len(order)]:
            output.unlink(missing_ok=True)
            t0 = time.perf_counter_ns()
            result = run(*commands[engine], cwd=tmp)
            wall = (time.perf_counter_ns() - t0) / 1e6
            if engine == "Stata mixed":
                if not output.exists():
                    raise RuntimeError((tmp / "bench_stata.log").read_text()[-500:])
                result, stata_version = output.read_text().splitlines()
            ms, *est = map(float, result.split())
            assert 0 < ms <= wall + 1 and all(map(math.isfinite, est))
            samples[engine].append(
                {
                    "compute_ms": ms,
                    "wall_ms": wall,
                    "est": dict(zip(FIELDS, est, strict=True)),
                }
            )
        print(f"five engines, round {i + 1}/{RUNS}", flush=True)
    # Outside all timers, verify that native CSV -> full sparse fit
    # (including BLUPs) agrees with the summary-only kernel.
    full = json.loads(
        run(
            RUST_BIN,
            "fit-csv",
            "--input",
            tmp / "panel.csv",
            "--y",
            "y",
            "--random",
            "(1|day)",
            "--ddf",
            "residual",
        )
    )
    assert full["converged"] and full["n_obs"] == 330652
    full_est = [
        full["beta"][0],
        full["cov_params"][0]["value"],
        full["sigma2_resid"],
        full["log_lik"] / full["n_obs"],
    ]
    summary = {}
    ref = samples["Rust"][0]["est"]
    full_diff = dict(
        zip(FIELDS, abs(np.array(full_est) - list(ref.values())).tolist(), strict=True)
    )
    assert max(full_diff.values()) <= 1e-10
    for key, values in samples.items():
        diffs = {f: max(abs(row["est"][f] - ref[f]) for row in values) for f in FIELDS}
        assert max(diffs.values()) <= 1e-10, (key, diffs)
        summary[key] = {
            field: statistics.median(row[field] for row in values)
            for field in ["compute_ms", "wall_ms"]
        }
        summary[key].update(max_abs=diffs, runs=values)
    for item in summary.values():
        item["compute_ratio"] = item["compute_ms"] / summary["Rust"]["compute_ms"]
        item["wall_ratio"] = item["wall_ms"] / summary["Rust"]["wall_ms"]
    versions = {
        "stata": stata_version,
        "r": run("Rscript", "--version"),
        "r_packages": run(
            "Rscript",
            "-e",
            'for(p in c("nlme","data.table")) cat(p,as.character(packageVersion(p))," ")',
        ),
        "rust": run("rustc", "-V"),
        "clang": run("clang", "--version").splitlines()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
    }
    return {
        "versions": versions,
        "sparse_csv_abs": full_diff,
        "engines": summary,
        "clang_flags": flags,
        "rustflags": os.environ["RUSTFLAGS"],
    }


def table(data):
    lines = [
        "| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max absolute difference |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, item in data["engines"].items():
        lines.append(
            f"| {key} | {item['compute_ms']:.6f} | {item['wall_ms']:.3f} | {item['compute_ratio']:.2f}× | {item['wall_ratio']:.2f}× | {max(item['max_abs'].values()):.3e} |"
        )
    return "\n".join(lines)


def main():
    if not __debug__:
        raise RuntimeError("benchmark requires assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name in ["VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[name] = "1"
    os.environ["RUSTFLAGS"] = "-C target-cpu=native"
    subprocess.run(
        ["cargo", "build", "--release", "--bins", "--examples"], check=True, cwd=ROOT
    )
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        hashes = prepare(tmp)
        cms = hospital()
        generated = parity()
        receipt = measure(tmp)
    receipt.update(
        measured_utc=datetime.now(UTC).isoformat(),
        sha256=hashes,
        host={
            "cpu": run("sysctl", "-n", "machdep.cpu.brand_string"),
            "arch": platform.machine(),
            "macos": platform.mac_ver()[0],
            "cores": int(run("sysctl", "-n", "hw.ncpu")),
            "memory_bytes": int(run("sysctl", "-n", "hw.memsize")),
        },
        model="REML y ~ 1 + (1|day)",
        observations=6748 * 49,
        groups=6748,
        group_size=49,
        timing="Rotating fresh processes, one in-process fit per run. Wall includes startup, CSV ingestion, fit and exit.",
        hospital=cms,
        generated_fixture_abs=generated,
    )
    print(table(receipt))
    dest = HERE / "results.json"
    if args.check:
        saved = json.loads(dest.read_text())
        assert (
            saved["sha256"] == hashes
            and table(saved) in (ROOT / "README.md").read_text()
        )
        assert saved["engines"].keys() == receipt["engines"].keys()
        for name, item in saved["engines"].items():
            rows = item["runs"]
            assert len(rows) >= 7
            for metric in ("compute_ms", "wall_ms"):
                assert all(math.isfinite(r[metric]) and r[metric] > 0 for r in rows)
                assert item[metric] == statistics.median(r[metric] for r in rows)
                ratio = metric.removesuffix("_ms") + "_ratio"
                assert item[ratio] == item[metric] / saved["engines"]["Rust"][metric]
            for f in FIELDS:
                baseline = saved["engines"]["Rust"]["runs"][0]["est"][f]
                assert (
                    max(abs(row["est"][f] - baseline) for row in rows)
                    == item["max_abs"][f]
                    <= 1e-10
                )
                assert (
                    abs(receipt["engines"][name]["runs"][0]["est"][f] - baseline)
                    <= 1e-10
                )
        for field in ("beta", "model_se", "crv2_se", "bootstrap_se"):
            np.testing.assert_allclose(
                saved["hospital"][field], cms[field], atol=1e-10, rtol=0
            )
    else:
        dest.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
