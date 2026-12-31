//! RFC-4180 CSV parser and tabular mixed-model dataset extractor.

use std::collections::HashMap;

use crate::cov::CovType;
use crate::error::MixedLmError;
use crate::linalg::DenseMatrix;
use crate::lmm::{RandomTermSpec, RepeatedSpec};

/// Parsed tabular CSV dataset with header names and rows.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column names in header order.
    pub headers: Vec<String>,
    /// Data rows (`n_rows` x `n_cols`).
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Parses a CSV string with a header row.
    pub fn parse(input: &str) -> Result<Self, MixedLmError> {
        let mut lines = Vec::new();
        let mut cur_row = Vec::new();
        let mut cur_field = String::new();
        let mut in_quotes = false;
        let mut chars = input.trim_start_matches('\u{feff}').chars().peekable();

        while let Some(b) = chars.next() {
            if in_quotes {
                if b == '"' {
                    if chars.peek().copied() == Some('"') {
                        cur_field.push('"');
                        chars.next();
                        continue;
                    }
                    in_quotes = false;
                } else {
                    cur_field.push(b);
                }
            } else {
                match b {
                    '"' => in_quotes = true,
                    ',' => {
                        cur_row.push(cur_field.trim().to_string());
                        cur_field.clear();
                    }
                    '\n' => {
                        cur_row.push(cur_field.trim().to_string());
                        cur_field.clear();
                        if cur_row.len() > 1 || !cur_row[0].is_empty() {
                            lines.push(cur_row);
                        }
                        cur_row = Vec::new();
                    }
                    '\r' => {}
                    _ => cur_field.push(b),
                }
            }
        }
        if !cur_field.is_empty() || !cur_row.is_empty() {
            cur_row.push(cur_field.trim().to_string());
            if cur_row.len() > 1 || !cur_row[0].is_empty() {
                lines.push(cur_row);
            }
        }
        if in_quotes {
            return Err(MixedLmError::ParseError(
                "unterminated quoted CSV field".to_string(),
            ));
        }
        if lines.is_empty() {
            return Err(MixedLmError::ParseError("empty CSV input".to_string()));
        }
        let headers = lines.remove(0);
        let ncols = headers.len();
        if headers.iter().any(String::is_empty)
            || headers
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != ncols
        {
            return Err(MixedLmError::ParseError(
                "empty or duplicate CSV column name".into(),
            ));
        }
        for (idx, r) in lines.iter().enumerate() {
            if r.len() != ncols {
                return Err(MixedLmError::ParseError(format!(
                    "CSV row {} has {} columns, expected {ncols}",
                    idx + 1,
                    r.len()
                )));
            }
        }
        Ok(Self {
            headers,
            rows: lines,
        })
    }

    /// Finds the index of a named column.
    pub fn col_index(&self, name: &str) -> Result<usize, MixedLmError> {
        self.headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| MixedLmError::InvalidInput(format!("CSV missing column '{name}'")))
    }

    /// Remove incomplete observations using only the named columns.
    pub fn retain_complete(&mut self, columns: &[&str]) -> Result<usize, MixedLmError> {
        let indices = columns
            .iter()
            .map(|c| self.col_index(c))
            .collect::<Result<Vec<_>, _>>()?;
        let before = self.rows.len();
        self.rows.retain(|row| {
            indices.iter().all(|&i| {
                let s = row[i].as_str();
                !["", ".", "NA", "N/A", "NaN", "null"]
                    .iter()
                    .any(|v| s.eq_ignore_ascii_case(v))
            })
        });
        Ok(before - self.rows.len())
    }

    /// Extracts a numeric `f64` column.
    pub fn get_f64_col(&self, name: &str) -> Result<Vec<f64>, MixedLmError> {
        let idx = self.col_index(name)?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let val: f64 = row[idx].parse().map_err(|_| {
                MixedLmError::ParseError(format!(
                    "non-numeric value '{}' in column '{name}' at row {}",
                    row[idx],
                    r_idx + 1
                ))
            })?;
            if !val.is_finite() {
                return Err(MixedLmError::ParseError(format!(
                    "non-finite value in column '{name}' at row {}",
                    r_idx + 1
                )));
            }
            out.push(val);
        }
        Ok(out)
    }

    /// Encodes a grouping column (string or integer labels) into contiguous `0..L` indices.
    pub fn get_factor_col(&self, name: &str) -> Result<Vec<usize>, MixedLmError> {
        let idx = self.col_index(name)?;
        let mut map: HashMap<&str, usize> = HashMap::new();
        let mut out = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let key = row[idx].as_str();
            let next_id = map.len();
            let id = *map.entry(key).or_insert(next_id);
            out.push(id);
        }
        Ok(out)
    }

    /// Builds fixed-effects matrix `X` and column names from specified predictor columns.
    pub fn build_x_matrix(
        &self,
        x_cols: &[String],
        add_intercept: bool,
    ) -> Result<(DenseMatrix, Vec<String>), MixedLmError> {
        let n = self.rows.len();
        let mut cols_data: Vec<Vec<f64>> = Vec::new();
        let mut names = Vec::new();
        if add_intercept {
            cols_data.push(vec![1.0; n]);
            names.push("(Intercept)".to_string());
        }
        for col in x_cols {
            let trimmed = col.trim();
            if trimmed.is_empty() {
                continue;
            }
            cols_data.push(self.get_f64_col(trimmed)?);
            names.push(trimmed.to_string());
        }
        if cols_data.is_empty() {
            return Err(MixedLmError::InvalidInput(
                "fixed-effects design X must have at least 1 column".to_string(),
            ));
        }
        let p = cols_data.len();
        let mut mat = DenseMatrix::zeros(n, p);
        for (c, col_vec) in cols_data.iter().enumerate() {
            for (r, &v) in col_vec.iter().enumerate() {
                mat.set(r, c, v);
            }
        }
        Ok((mat, names))
    }

    /// Parses lme4-style random-effect clauses such as `"(1|school) + (1+x1|class)"` or `"(1+x1||id)"`.
    /// `||` maps to uncorrelated `CovType::Diag`; `|` with >1 term maps to `CovType::Un`;
    /// single intercept `(1|group)` maps to `CovType::Id`.
    pub fn parse_random_clauses(&self, formula: &str) -> Result<Vec<RandomTermSpec>, MixedLmError> {
        let trimmed = formula.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let mut clauses = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (idx, ch) in trimmed.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                '+' if depth == 0 => {
                    clauses.push(&trimmed[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
        clauses.push(&trimmed[start..]);

        let mut terms = Vec::new();
        let n = self.rows.len();
        for raw_clause in clauses {
            let clause = raw_clause.trim();
            if clause.is_empty() {
                continue;
            }
            let inner = clause
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .unwrap_or(clause)
                .trim();

            let (lhs, rhs, uncorr) = if let Some((l, r)) = inner.split_once("||") {
                (l.trim(), r.trim(), true)
            } else if let Some((l, r)) = inner.split_once('|') {
                (l.trim(), r.trim(), false)
            } else {
                return Err(MixedLmError::ParseError(format!(
                    "invalid random-effect clause '{clause}', expected '(1|group)' or '(1+x|group)'"
                )));
            };

            let levels = self.get_factor_col(rhs)?;
            let mut z_cols: Vec<Vec<f64>> = Vec::new();
            // Split LHS by '+' or whitespace
            for tok in lhs.replace('+', " ").split_whitespace() {
                if tok == "1" {
                    z_cols.push(vec![1.0; n]);
                } else if tok == "0" {
                    // Explicit no-intercept
                } else {
                    z_cols.push(self.get_f64_col(tok)?);
                }
            }
            if z_cols.is_empty() {
                return Err(MixedLmError::ParseError(format!(
                    "random-effect clause '{clause}' produced 0 Z columns"
                )));
            }
            let d = z_cols.len();
            let mut z = DenseMatrix::zeros(n, d);
            for (c, cv) in z_cols.iter().enumerate() {
                for (r, &v) in cv.iter().enumerate() {
                    z.set(r, c, v);
                }
            }
            let cov_type = if d == 1 {
                CovType::Id
            } else if uncorr {
                CovType::Diag
            } else {
                CovType::Un
            };
            terms.push(RandomTermSpec {
                name: rhs.to_string(),
                levels,
                z,
                cov_type,
            });
        }
        Ok(terms)
    }

    /// Builds a `RepeatedSpec` from CSV columns, sorting distinct visit levels naturally
    /// (numerically when all parse as finite `f64`, otherwise lexicographically).
    pub fn build_repeated_spec(
        &self,
        subject_col: &str,
        visit_col: &str,
        cov_type: CovType,
        coord_cols: Option<&[String]>,
    ) -> Result<RepeatedSpec, MixedLmError> {
        let subjects = self.get_factor_col(subject_col)?;
        let vis_col_idx = self.col_index(visit_col)?;
        let mut distinct: Vec<&str> = Vec::new();
        let mut seen: HashMap<&str, ()> = HashMap::new();
        for row in &self.rows {
            let raw = row[vis_col_idx].as_str();
            if seen.insert(raw, ()).is_none() {
                distinct.push(raw);
            }
        }

        let mut parsed_nums: Vec<(f64, &str)> = Vec::with_capacity(distinct.len());
        let mut all_numeric = true;
        for &raw in &distinct {
            match raw.parse::<f64>() {
                Ok(val) if val.is_finite() => parsed_nums.push((val, raw)),
                _ => {
                    all_numeric = false;
                    break;
                }
            }
        }

        let mut visit_map: HashMap<&str, usize> = HashMap::with_capacity(distinct.len());
        if all_numeric {
            parsed_nums.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
            for (idx, (_, raw)) in parsed_nums.into_iter().enumerate() {
                visit_map.insert(raw, idx);
            }
        } else {
            distinct.sort_unstable();
            for (idx, raw) in distinct.into_iter().enumerate() {
                visit_map.insert(raw, idx);
            }
        }

        let mut visit_indices = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let raw = row[vis_col_idx].as_str();
            let id = visit_map.get(raw).copied().ok_or_else(|| {
                MixedLmError::ParseError(format!("missing visit mapping for '{raw}'"))
            })?;
            visit_indices.push(id);
        }
        let dim = visit_map.len().max(1);
        let coords = if let Some(ccols) = coord_cols {
            let mut cols = Vec::with_capacity(ccols.len());
            for cname in ccols {
                cols.push(self.get_f64_col(cname.trim())?);
            }
            let mut pts = vec![vec![0.0; cols.len()]; self.rows.len()];
            for (c, cv) in cols.iter().enumerate() {
                for (r, &v) in cv.iter().enumerate() {
                    pts[r][c] = v;
                }
            }
            Some(pts)
        } else {
            None
        };
        Ok(RepeatedSpec {
            subjects,
            visit_indices,
            coords,
            cov_type,
            dim,
        })
    }
}
