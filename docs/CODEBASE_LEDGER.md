# Codebase ledger

## 2026-12-31 | Architecture and numerical conventions

- `mixedlm-core` and `mixedlm-cli` use the Rust standard library. `lmm.rs` compacts levels by first appearance, builds the sparse random-equation pattern, profiles fixed effects and solves Henderson equations. For ID, CS, AR(1), Toeplitz and spatial power the residual scale is profiled. UN and ARH(1) carry their scales in the residual parameters.
- `balanced::fit_balanced` estimates the mean and two variances from contiguous complete groups. With group size m and group count G, the two residual subspaces have dimensions N − G and G − 1 under REML. ML uses G in the second denominator. When the between mean square falls below the within mean square, pool sums of squares at zero group variance. The REML determinant includes log N.
- `fit_lmm` uses this reduction for sorted balanced unit-intercept designs, then evaluates the sparse model for predictions and covariance. The single-intercept score solver uses diagonal group cross-products and includes the REML trace correction. Unbracketed cases retain the bounded general optimizer. Multiple terms still require sparse refactorization.
- `robust.rs` uses marginal residuals, within-component Cholesky whitening and the Cholesky factor of the unadjusted fixed covariance. Component scores are normalized so their design cross-products sum to identity. CRV2 and CRV3 use powers −1/2 and −1 of the residual projection block through a fixed-effect-size eigensystem. The pairs bootstrap resamples these blocks and resolves GLS with fixed variance components.
- `inference.rs` implements approximate denominator degrees of freedom. Residual-df fallbacks exist for degenerate moments. A supplied boundary mixture is a modeling assumption. LRT checks cannot prove nesting.

## 2026-12-31 | Repairs and verification

- Replaced generated timing claims, stale machine tags and CLI-only timers. Raw samples, versions, sample sizes, checksums and per-statistic errors are in [results.json](../benchmarks/results.json). The old numerical comparisons remain in `benchmarks/parity.py`. UN now refines its finite-difference optimizer with the analytical REML score.
- Removed the silent fixed-design ridge fallback. Pivoted QR checks rank before fitting. CSV handles Unicode, BOM, duplicate headers and explicit complete cases. Manual checks on the hospital extract with one masked outcome and a repeated predictor rejected both in strict mode and reported one omission and one alias when enabled. JSON serialization preserves small floating-point values.
- Corrected response and weight matching for LRTs, REML fixed-design comparability, duplicate correlated visits, noninteger GLMM counts, invalid optimizer controls, profiled variance floors and undefined AICc. Single-term sparse patterns no longer allocate a clique per row.
- Local verification covers release tests, formatting, Clippy, Ruff, file hygiene, independent hospital GLS and covariance calculations, R hospital REML, SciPy quadrature, and the five-engine panel comparison. Timings are descriptive. Only parity and receipt consistency are gated.

## Open issues as of 2026-12-31

- **High**. No SPSS or SAS reference run. KR and Satterthwaite behavior at singular covariance boundaries and for arbitrary contrasts lacks exhaustive independent validation.
- **Medium**. Dense robust whitening caps connected components at 2,048 observations. A fully connected crossed model supplies only one independent cluster. Neither a cluster correction nor a cluster bootstrap is identifiable there.
- **Medium**. The one-component score search can select a local stationary point on multimodal profiles. The general optimizer and GLMM likelihoods use numerical derivatives in some paths. Check convergence and sensitivity for difficult designs.
- **Medium**. The timed summary omits prediction and inference. Its ratios do not measure the speed of random slopes, repeated residual covariance optimization, KR or GLMM. Staged extract provenance limits are in the [manifest](../data/MANIFEST.md).
