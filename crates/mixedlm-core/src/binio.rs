//! Native little-endian binary format (`MXLM`) for fast large-panel LMM/GLMM I/O.

use crate::cov::CovType;
use crate::error::MixedLmError;
use crate::linalg::DenseMatrix;
use crate::lmm::{EstimationMethod, LmmSpec, RandomTermSpec, RepeatedSpec};
use crate::sparse::OrderingStrategy;

const MAGIC: &[u8; 4] = b"MXLM";
const VERSION: u32 = 1;

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    write_u32(buf, b.len() as u32);
    buf.extend_from_slice(b);
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn check_count(
        &self,
        count: usize,
        elem_size: usize,
        label: &str,
    ) -> Result<usize, MixedLmError> {
        let total_bytes = count.checked_mul(elem_size).ok_or_else(|| {
            MixedLmError::ParseError(format!("MXLM byte size overflow for '{label}'"))
        })?;
        if total_bytes > self.remaining() {
            return Err(MixedLmError::ParseError(format!(
                "MXLM header declares {count} '{label}' ({total_bytes} bytes), exceeding remaining {} bytes",
                self.remaining()
            )));
        }
        Ok(count)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], MixedLmError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| MixedLmError::ParseError("binary offset overflow".to_string()))?;
        if end > self.data.len() {
            return Err(MixedLmError::ParseError(
                "unexpected EOF in binary MXLM stream".to_string(),
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, MixedLmError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, MixedLmError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f64(&mut self) -> Result<f64, MixedLmError> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> Result<String, MixedLmError> {
        let len = self.read_u32()? as usize;
        self.check_count(len, 1, "string")?;
        let b = self.read_bytes(len)?;
        std::str::from_utf8(b)
            .map(ToString::to_string)
            .map_err(|e| MixedLmError::ParseError(format!("invalid UTF-8 in MXLM: {e}")))
    }
}

/// Serializes an `LmmSpec` into the compact native `MXLM` binary format.
pub fn encode_lmm_binary(spec: &LmmSpec) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(MAGIC);
    write_u32(&mut buf, VERSION);

    let n = spec.y.len();
    let p = spec.x.cols;
    write_u64(&mut buf, n as u64);
    write_u32(&mut buf, p as u32);
    write_u32(
        &mut buf,
        match spec.method {
            EstimationMethod::Reml => 0,
            EstimationMethod::Ml => 1,
        },
    );
    write_u32(
        &mut buf,
        match spec.ordering {
            OrderingStrategy::Amd => 0,
            OrderingStrategy::Rcm => 1,
            OrderingStrategy::Natural => 2,
        },
    );
    write_u32(&mut buf, spec.max_iter as u32);
    write_f64(&mut buf, spec.tol);
    write_u32(&mut buf, spec.num_threads as u32);

    for &yi in &spec.y {
        write_f64(&mut buf, yi);
    }
    for &xij in &spec.x.data {
        write_f64(&mut buf, xij);
    }
    for name in &spec.x_names {
        write_str(&mut buf, name);
    }

    match &spec.weights {
        Some(w) => {
            buf.push(1);
            for &wi in w {
                write_f64(&mut buf, wi);
            }
        }
        None => buf.push(0),
    }

    write_u32(&mut buf, spec.g_terms.len() as u32);
    for term in &spec.g_terms {
        write_str(&mut buf, &term.name);
        write_str(&mut buf, term.cov_type.label());
        write_u32(&mut buf, term.z.cols as u32);
        for &lev in &term.levels {
            write_u64(&mut buf, lev as u64);
        }
        for &zij in &term.z.data {
            write_f64(&mut buf, zij);
        }
    }

    match &spec.r_side {
        Some(rep) => {
            buf.push(1);
            write_str(&mut buf, rep.cov_type.label());
            write_u32(&mut buf, rep.dim as u32);
            for &s in &rep.subjects {
                write_u64(&mut buf, s as u64);
            }
            for &v in &rep.visit_indices {
                write_u32(&mut buf, v as u32);
            }
            match &rep.coords {
                Some(coords) => {
                    let cd = coords.first().map_or(0, Vec::len);
                    buf.push(1);
                    write_u32(&mut buf, cd as u32);
                    for pt in coords {
                        for &val in pt {
                            write_f64(&mut buf, val);
                        }
                    }
                }
                None => buf.push(0),
            }
        }
        None => buf.push(0),
    }
    buf
}

/// Decodes an `LmmSpec` from a native `MXLM` binary buffer.
pub fn decode_lmm_binary(bytes: &[u8]) -> Result<LmmSpec, MixedLmError> {
    let mut rd = Reader {
        data: bytes,
        pos: 0,
    };
    let magic = rd.read_bytes(4)?;
    if magic != MAGIC {
        return Err(MixedLmError::ParseError(
            "invalid MXLM magic header".to_string(),
        ));
    }
    let ver = rd.read_u32()?;
    if ver != VERSION {
        return Err(MixedLmError::ParseError(format!(
            "unsupported MXLM version {ver}"
        )));
    }
    let n_raw = rd.read_u64()?;
    let n = usize::try_from(n_raw)
        .map_err(|_| MixedLmError::ParseError("MXLM n exceeds usize".to_string()))?;
    let p = rd.read_u32()? as usize;
    let method = match rd.read_u32()? {
        0 => EstimationMethod::Reml,
        1 => EstimationMethod::Ml,
        m => return Err(MixedLmError::ParseError(format!("invalid method code {m}"))),
    };
    let ordering = match rd.read_u32()? {
        0 => OrderingStrategy::Amd,
        1 => OrderingStrategy::Rcm,
        2 => OrderingStrategy::Natural,
        o => {
            return Err(MixedLmError::ParseError(format!(
                "invalid ordering code {o}"
            )))
        }
    };
    let max_iter = rd.read_u32()? as usize;
    let tol = rd.read_f64()?;
    if !tol.is_finite() || tol <= 0.0 {
        return Err(MixedLmError::ParseError(
            "MXLM tolerance must be finite and positive".to_string(),
        ));
    }
    let num_threads = rd.read_u32()? as usize;

    rd.check_count(n, 8, "y")?;
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        y.push(rd.read_f64()?);
    }
    let np = n
        .checked_mul(p)
        .ok_or_else(|| MixedLmError::ParseError("MXLM n*p overflow".to_string()))?;
    rd.check_count(np, 8, "x")?;
    let mut x_data = Vec::with_capacity(np);
    for _ in 0..np {
        x_data.push(rd.read_f64()?);
    }
    let x = DenseMatrix::from_vec(n, p, x_data)?;
    rd.check_count(p, 4, "x_names")?;
    let mut x_names = Vec::with_capacity(p);
    for _ in 0..p {
        x_names.push(rd.read_str()?);
    }

    let has_w = rd.read_bytes(1)?[0];
    let weights = if has_w != 0 {
        rd.check_count(n, 8, "weights")?;
        let mut w = Vec::with_capacity(n);
        for _ in 0..n {
            w.push(rd.read_f64()?);
        }
        Some(w)
    } else {
        None
    };

    let n_g = rd.read_u32()? as usize;
    rd.check_count(n_g, 12, "g_terms")?;
    let mut g_terms = Vec::with_capacity(n_g);
    for _ in 0..n_g {
        let name = rd.read_str()?;
        let cov_str = rd.read_str()?;
        let cov_type = CovType::parse(&cov_str)?;
        let d = rd.read_u32()? as usize;
        rd.check_count(n, 8, "g_term.levels")?;
        let mut levels = Vec::with_capacity(n);
        for _ in 0..n {
            let lv = rd.read_u64()?;
            levels.push(
                usize::try_from(lv)
                    .map_err(|_| MixedLmError::ParseError("level exceeds usize".to_string()))?,
            );
        }
        let nd = n
            .checked_mul(d)
            .ok_or_else(|| MixedLmError::ParseError("MXLM n*d overflow".to_string()))?;
        rd.check_count(nd, 8, "g_term.z")?;
        let mut z_data = Vec::with_capacity(nd);
        for _ in 0..nd {
            z_data.push(rd.read_f64()?);
        }
        let z = DenseMatrix::from_vec(n, d, z_data)?;
        g_terms.push(RandomTermSpec {
            name,
            levels,
            z,
            cov_type,
        });
    }

    let has_r = rd.read_bytes(1)?[0];
    let r_side = if has_r != 0 {
        let cov_str = rd.read_str()?;
        let cov_type = CovType::parse(&cov_str)?;
        let dim = rd.read_u32()? as usize;
        rd.check_count(n, 8, "r_side.subjects")?;
        let mut subjects = Vec::with_capacity(n);
        for _ in 0..n {
            let s = rd.read_u64()?;
            subjects.push(
                usize::try_from(s)
                    .map_err(|_| MixedLmError::ParseError("subject exceeds usize".to_string()))?,
            );
        }
        rd.check_count(n, 4, "r_side.visit_indices")?;
        let mut visit_indices = Vec::with_capacity(n);
        for _ in 0..n {
            visit_indices.push(rd.read_u32()? as usize);
        }
        let has_coords = rd.read_bytes(1)?[0];
        let coords = if has_coords != 0 {
            let cd = rd.read_u32()? as usize;
            let ncd = n
                .checked_mul(cd)
                .ok_or_else(|| MixedLmError::ParseError("MXLM n*cd overflow".to_string()))?;
            rd.check_count(ncd, 8, "r_side.coords")?;
            let mut pts = Vec::with_capacity(n);
            for _ in 0..n {
                let mut pt = Vec::with_capacity(cd);
                for _ in 0..cd {
                    pt.push(rd.read_f64()?);
                }
                pts.push(pt);
            }
            Some(pts)
        } else {
            None
        };
        Some(RepeatedSpec {
            subjects,
            visit_indices,
            coords,
            cov_type,
            dim,
        })
    } else {
        None
    };

    Ok(LmmSpec {
        y,
        x,
        x_names,
        weights,
        g_terms,
        r_side,
        method,
        ordering,
        max_iter,
        tol,
        num_threads,
    })
}
