# mixedlm-rs

Fit linear and generalized linear mixed models from Rust or a local CLI. The two crates have no external Rust dependencies and forbid unsafe code.

## Hospital length of stay

The [FY 2024 CMS HCRIS extract](data/MANIFEST.md) contains 2,977 hospital reports in 55 state and territory codes. Each report receives equal weight. The outcome is inpatient days divided by discharges, checked row by row. The Gaussian model uses REML, fixed rural and teaching indicators and a random intercept by state code.

| Fixed effect | Estimate, days | Model SE | CRV2 SE | Cluster bootstrap SE |
|---|---:|---:|---:|---:|
| Intercept | 4.25294 | 0.11610 | 0.13054 | 0.12885 |
| Rural | −0.06467 | 0.13646 | 0.09703 | 0.09243 |
| Teaching | 0.75928 | 0.13524 | 0.09066 | 0.08845 |

Teaching hospitals averaged 0.76 additional days per discharge after adjustment for rural status and the state intercept. The estimated state variance was 0.06460 days² and residual variance was 13.18616 days², giving an adjusted ICC of 0.00488. The largest observed report average was 184.69 days. The linear model retains that long tail. These are descriptive associations within the extract.

The bootstrap used 999 draws of whole state-code clusters with seed 42 and fixed variance components. R `nlme::lme` gave a maximum coefficient difference of 8.57 × 10⁻⁸ or less. An independent NumPy calculation of all eight sandwich matrices at the same fitted covariance agreed within 3 × 10⁻¹⁶. CRV2 here uses a symmetric leverage correction in whitened coordinates. Other choices of matrix square root can give different estimates.

A separate binomial logit model of teaching status on the rural indicator with a state random intercept gave a rural coefficient of 0.18821 log odds. Nine-point adaptive quadrature and a separate SciPy implementation agreed within 2.44 × 10⁻⁸ on both fixed coefficients.

## Run locally

```sh
cargo build --release --bins
target/release/mixedlm fit-csv --input data/cms_hcris_fy2024_sth.csv \
  --y alos --x rural,teaching --random '(1|state)' --ddf residual --vcov CRV2

target/release/mixedlm fit-csv --input data/cms_hcris_fy2024_sth.csv \
  --y alos --x rural,teaching --random '(1|state)' --ddf KR2 --vcov BOOT:999:42
```

`fit-csv` adds an intercept unless given `--no-intercept`. A term such as `(1+time|subject)` fits correlated random coefficients. Use `||` for a diagonal covariance. Give nested units globally unique labels. Use `--repeated 'AR(1)' --subject subject --visit visit` for discrete ordered visits. For irregular distance use `SP(POW)` with `--coords`.

- CSV reads UTF-8 and quoted fields. By default an incomplete model row fails. `--omit-missing` removes rows with empty fields, dots, NA, N/A, NaN or null in selected columns, including group labels. Check `omitted` and `n_obs`.
- A scaled column-pivoted Householder QR rejects aliased fixed effects by default. `--drop-aliased` selects independent columns and lists exclusions under `aliased`. Examine the retained coefficients before interpreting contrasts.
- `--vcov` accepts HC0–HC3, CRV1–CRV3, `HAC:lags` or `BOOT:draws:seed`. The separate `robust` object preserves the original model-based tests. HC and Bartlett HAC operate on whitened rows in input order. HAC restarts at independent components, except in ordinary regression where it spans the series. CRV1 multiplies by G/(G−1). CRV3 uses the unscaled inverse residual projection. Singular resamples and unit leverage adjustments fail.
- `fit-lmm --input model.json` accepts numeric `y`, row-major `x`, and `g_terms` with `name`, integer `levels`, matrix `z` and `cov_type`. JSON arrays must be complete and finite. `to-binary` converts LMM specifications to MXLM. For `fit-glmm`, specify `family`, `link`, and `method` (Laplace or AGQ). Set `q_points` for AGQ.

## Same-host panel benchmark

The [daily 49-industry extract](data/MANIFEST.md) has 6,748 dates from January 2000 through October 2026. Stacking all 49 decimal returns once per date gives 330,652 observations. All engines fit the same intercept-only REML model with a random date intercept and independent residuals. This measures cross-industry comovement under a simple working covariance. It ignores serial dependence and persistent industry effects.

| Engine | Compute ms | Wall ms | Compute / Rust | Wall / Rust | Max absolute difference |
|---|---:|---:|---:|---:|---:|
| Rust | 0.041833 | 17.740 | 1.00× | 1.00× | 0.000e+00 |
| Clang | 0.042000 | 19.946 | 1.00× | 1.12× | 4.441e-16 |
| NumPy | 0.684875 | 74.974 | 16.37× | 4.23× | 1.776e-15 |
| R nlme | 637.000000 | 771.336 | 15227.21× | 43.48× | 1.155e-14 |
| Stata mixed | 2513.000000 | 3289.198 | 60072.19× | 185.42× | 3.496e-11 |

The table comes from [results.json](benchmarks/results.json). Each cell reports the median of nine fresh processes per engine on one Apple M4. Engine order rotates. Compute uses one fit inside each process, including Stata `timer on 1`. Wall time spans launch, loading the same two-column CSV, fitting, output and exit. Shared decompression and reshaping occur before the benchmark. Ratios divide each median by the Rust median.

Rust, C and NumPy use the balanced variance decomposition. Rust uses guarded sums of squares and recenters poorly conditioned groups. C centers on the first observation. Both native builds target the host CPU with optimization level 3. R `nlme::lme` and StataNow SE `mixed, reml` perform iterative general-purpose fits and construct richer model objects. The measured speed ratios apply only to this workload. Sub-millisecond kernel times are sensitive to cache state and scheduling.

Maximum absolute differences compare every run against the first Rust run for the intercept, two variance components and REML log likelihood **per observation**. The gate is 1 × 10⁻¹⁰. The complete sparse Rust CSV fit also runs outside the timers and must match the summary fit. Independent iterative optimizers on other models have separate tolerances and individual discrepancies in the receipt.

## Model scope and limits

- `fit_lmm` uses sparse Cholesky and Henderson equations for nested and crossed intercepts and slopes under ML or REML. Residual structures include ID, diagonal, UN, CS, AR(1), ARH(1), Toeplitz and spatial power. Outputs include BLUPs, conditional and unconditional prediction error variances, ICC and marginal and conditional R².
- Satterthwaite, Kenward–Roger and KR2 are finite-sample approximations. Inspect `converged` and covariance boundaries. The likelihood-ratio command requires matching observations and weights and, under REML, identical fixed designs. The caller must establish nesting and justify the selected reference distribution.
- Robust GLS treats fitted variance components as fixed. Clusters are connected components of random and repeated factors. Dense whitening supports up to 2,048 observations per component. Crossed terms can join all observations into one component, precluding cluster inference.
- Laplace supports crossed GLMMs. AGQ accepts one clustered term with up to three random coefficients and 1–31 nodes per dimension. Families include binomial, Poisson and negative binomial. SPSS and SAS outputs were not independently verified.

## Verification

`./scripts/verify.sh` runs local file checks, formatting, Clippy, release tests, Ruff, empirical comparisons and generated regression fixtures. No hosted CI runs. The full benchmark environment uses macOS, Rust with Clippy and rustfmt, Clang, uv, Rscript with nlme and data.table, Python with NumPy and SciPy, and a licensed Stata SE. Set `MIXEDLM_PYTHON` and `STATA` to override the executable paths. The full gate requires all engines.

To refresh the receipt, run `/tmp/sota-venv/bin/python benchmarks/run_benchmarks.py` and replace the timing table with its output. The verification command checks the saved table and reruns the fits without rewriting the receipt. See the [codebase ledger](docs/CODEBASE_LEDGER.md) for numerical conventions and remaining limitations.
