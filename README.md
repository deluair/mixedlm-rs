# mixedlm-rs

Pure `std` Rust sparse Cholesky Linear Mixed Models (`LMM`) and Generalized Linear Mixed Models (`GLMM`) engine (`#![forbid(unsafe_code)]`, zero external crate dependencies).

Designed as a high-throughput replacement for SPSS `MIXED` & `GENLINMIXED`, R `lme4`/`lmerTest`, and SAS `PROC MIXED` on large nested and crossed random-effects panels and longitudinal repeated-measures designs.

## Capabilities

- **Sparse Cholesky Profiled REML & ML (`fit_lmm`)**:
  - Bates-Maechler-Bolker-Walker (2015 `lme4`) sparse Cholesky factorization of $\Lambda(\theta)^\top Z^\top R^{-1} Z \Lambda(\theta) + I = P^\top L(\theta) L(\theta)^\top P$ and Henderson's Mixed Model Equations.
  - Supports **nested AND crossed** multi-way random intercepts and correlated (`UN`) or uncorrelated (`DIAG`) random slopes, with **AMD** (Approximate Minimum Degree) and **RCM** (Reverse Cuthill-McKee) fill-reducing sparse orderings.
- **Repeated-Measures Residual Covariance Structures ($R$)**:
  - `ID` (scaled identity)
  - `UN` (unstructured via log-Cholesky parameterization)
  - `CS` (compound symmetry)
  - `AR(1)` and `ARH(1)` (homogeneous & heterogeneous first-order autoregressive)
  - `TOEP` (stationary Toeplitz via Levinson-Durbin PACF guaranteeing strict positive definiteness)
  - `SP(POW)` (spatial / continuous-time power $\rho^{d_{ij}}$ over 1D or multi-dimensional coordinates)
  - Pattern-grouped sufficient-statistics contraction with exact analytical REML/ML gradients for pure repeated-measures workloads.
- **Finite-Sample Inference & Diagnostics (`inference`)**:
  - Exact **Satterthwaite (1946)** and **Kenward-Roger (1997 / 2009 KR2)** finite-sample denominator degrees of freedom, scaled $F^* / t^*$ statistics, and small-sample adjusted covariance $\hat{\Phi}_A$ (supporting both block-diagonal repeated models and crossed random effects via Woodbury + sparse $L$).
  - Conditional and unconditional (Henderson MME) **BLUPs & Prediction Error Variances (PEVs)** via Takahashi sparse inverse recursion.
  - **Boundary-aware variance-component LRTs** (`0.5 * chi2(q) + 0.5 * chi2(q - 1)`, Self & Liang 1987 / Stram & Lee 1994).
  - **ICC** (adjusted & unadjusted, total & per-term) and **Nakagawa & Schielzeth (2013) / Johnson (2014)** marginal & conditional $R^2$.
- **Non-Gaussian GLMMs (`fit_glmm`)**:
  - **Penalized IRLS (PIRLS) + Sparse Cholesky Laplace** approximation (supporting arbitrary nested & crossed random effects) and parallel **Adaptive Gauss-Hermite Quadrature (`AGQ`)** via `std::thread::scope` for clustered Binomial (`Logit`, `Probit`, `CLogLog`), Poisson (`Log`), and Negative Binomial (`Log`) outcomes, including GLMM Nakagawa-Schielzeth (2017) marginal & conditional $R^2$.

## Workspace Layout

- `crates/mixedlm-core`: Pure `std` library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/mixedlm-cli`: Zero-dependency `mixedlm` CLI (`fit-lmm`, `fit-csv`, `fit-glmm`, `lrt`, `to-binary`, `benchmark`) supporting JSON, RFC-4180 CSV (with `lme4`-style random formulas), and native binary (`MXLM`) inputs
- `benchmarks/`: Deterministic data generator (`generate_data.py`), parity/scale runner (`run_benchmarks.py`) against R `nlme::lme` / `nlme::gls` and Python `numpy`/`scipy`, and `results.json`
- `scripts/verify.sh`: Local CI gate (zero `.github/workflows`, zero-leakage scan, `fmt`, `clippy -D warnings`, `cargo test --release`, `ruff`, idempotent parity/scale benchmark)

## CLI Usage

```bash
cargo build --release -p mixedlm-cli
./target/release/mixedlm fit-lmm --input model.json
./target/release/mixedlm fit-csv --input panel.csv --y score --x time,trt --random "(1|school)+(1+time|class)" --ddf KR2
./target/release/mixedlm fit-glmm --input glmm.json
./target/release/mixedlm lrt --full full.json --reduced reduced.json --null boundary --q 1
./target/release/mixedlm to-binary --input model.json --output model.mxlm
./target/release/mixedlm fit-lmm --input model.mxlm
```

## Measured Parity & Scale Benchmark

Evaluated on Apple Silicon (`primary_host = "m5"`) across a 1,200-subject (`N = 4,443` obs) longitudinal `UN` REML mixed model (plus full KR2 DDF & ICC/$R^2$ in Rust), alongside non-circular parity checks for 3-level nested LMM (`R nlme::lme`), 2-way crossed LMM + KR/ICC/$R^2$, all 6 repeated-measures $R$ structures (`UN`, `CS`, `AR(1)`, `ARH(1)`, `TOEP`, `SP(POW)`), and Binomial/Poisson `AGQ(9)` GLMMs:

- **Thread-count disclosure:** `mixedlm` supports both `--threads 1` (single-threaded) and `--threads 0` (`auto <= 8` via `std::thread::scope`). Both single-threaded and multi-threaded Rust timings are measured and disclosed alongside 1-thread Python and R baselines.

| Engine | Median Time (ms) | Peak RSS (MiB) | Speedup | Max Abs Diff |
|---|---:|---:|---:|---:|
| `mixedlm` (`rust_m5`, release, `<= 8` threads) | 15.870 | 3.469 | 315.50x vs Python / 279.50x vs R | 9.68e-09 |
| `mixedlm` (`rust_m5`, release, `1` thread) | 16.700 | 3.484 | 299.84x vs Python / 265.62x vs R | 9.68e-09 |
| Python (`numpy`/`scipy` REML, `1` thread) | 5007.146 | 73.625 | 1.00x | reference |
| R (`nlme::gls`, `1` thread) | 4435.768 | 184.266 | 1.13x vs Python | reference (`logLik` diff `4.22e-11`, `beta` diff `8.30e-08`) |

## Local Verification

```bash
./scripts/verify.sh
```
