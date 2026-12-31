//! `mixedlm-core`: Pure `std` sparse Cholesky Linear Mixed Models (LMM) and GLMM engine.
//!
//! Fits nested and crossed random-intercept / random-slope Linear Mixed Models via profiled REML
//! and ML using Bates-Maechler-Bolker-Walker (2015) sparse Cholesky factorization with fill-reducing
//! AMD/RCM orderings and Henderson's Mixed Model Equations; supports repeated-measures residual
//! covariance structures (`ID`, `UN`, `CS`, `AR(1)`, `ARH(1)`, `TOEP`, `SP(POW)`); computes exact
//! Satterthwaite (1946) and Kenward-Roger (1997 / 2009 KR2) finite-sample degrees of freedom,
//! conditional/unconditional BLUPs & PEVs, boundary-aware variance-component LRTs, ICC, and
//! Nakagawa-Schielzeth / Johnson marginal and conditional $R^2$, plus Laplace and parallel Adaptive
//! Gauss-Hermite Quadrature (`AGQ`) GLMMs for Binomial, Poisson, and Negative Binomial outcomes.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod balanced;
/// Native little-endian binary (`MXLM`) encoder/decoder for fast large-panel I/O.
pub mod binio;
/// G-side and R-side covariance structures (`ID`/`VC`, `DIAG`, `UN`, `CS`, `AR(1)`, `ARH(1)`, `TOEP`, `SP(POW)`).
pub mod cov;
/// RFC-4180 CSV parser and formula-style mixed-model dataset extractor.
pub mod csv;
/// Statistical distributions, special functions, mixture chi2 LRT, and Gauss-Hermite quadrature.
pub mod dist;
/// Error types.
pub mod error;
/// Non-Gaussian GLMM estimation (`Laplace` sparse Cholesky & parallel `AGQ`).
pub mod glmm;
/// Finite-sample inference (Satterthwaite, Kenward-Roger / KR2, boundary LRTs, ICC, Nakagawa R2).
pub mod inference;
/// Zero-dependency JSON parser and serializer.
pub mod json;
/// Contiguous dense linear algebra primitives.
pub mod linalg;
/// Sparse Cholesky profiled REML/ML engine and Henderson's MME.
pub mod lmm;
pub mod robust;
/// Sparse CSC matrices, AMD/RCM fill-reducing orderings, and symbolic/numeric sparse Cholesky.
pub mod sparse;

pub use binio::{decode_lmm_binary, encode_lmm_binary};
pub use cov::CovType;
pub use csv::CsvTable;
pub use error::MixedLmError;
pub use glmm::{
    fit_glmm, GlmmFamily, GlmmFit, GlmmLink, GlmmMethod, GlmmR2, GlmmRandomTermFit, GlmmSpec,
};
pub use inference::{
    compute_icc_and_r2, compute_kr, contrast, contrast_with_kr, estimate, estimate_with_kr,
    variance_component_lrt, ContrastResult, DdfMethod, EstimateResult, IccR2Result, KrPrecompute,
    LrtNull, LrtResult, TermIcc,
};
pub use json::JsonValue;
pub use linalg::DenseMatrix;
pub use lmm::{
    fit_lmm, EstimationMethod, LmmFit, LmmSpec, RandomTermFit, RandomTermSpec, RepeatedSpec,
};
pub use sparse::{
    compute_ordering, OrderingStrategy, SparseCholFactor, SparseCholPattern, SparseCsc,
};
