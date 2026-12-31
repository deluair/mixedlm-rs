//! Error types for `mixedlm-core`.

use std::fmt;

/// Error type returned by all operations in `mixedlm-core`.
#[derive(Debug, Clone, PartialEq)]
pub enum MixedLmError {
    /// Invalid input dimension, malformed data, or mismatched matrix shapes.
    InvalidInput(String),
    /// Matrix is singular or not positive definite during decomposition or inversion.
    SingularMatrix(String),
    /// Iterative optimizer failed to converge within the allowed tolerance or budget.
    ConvergenceFailure(String),
    /// Numerical overflow, underflow, or non-finite intermediate value encountered.
    NumericalError(String),
    /// JSON, CSV, or binary parsing error.
    ParseError(String),
}

impl fmt::Display for MixedLmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
            Self::NumericalError(msg) => write!(f, "numerical error: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
        }
    }
}

impl std::error::Error for MixedLmError {}
