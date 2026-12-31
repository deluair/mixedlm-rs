//! Zero-dependency CLI (`mixedlm`) for sparse Cholesky LMM/GLMM fitting, LRT, and benchmarking.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;
use std::time::Instant;

use mixedlm_core::robust::{robust, Vcov};
use mixedlm_core::{
    compute_icc_and_r2, compute_kr, contrast_with_kr, decode_lmm_binary, encode_lmm_binary,
    estimate_with_kr, fit_glmm, fit_lmm, variance_component_lrt, ContrastResult, CovType, CsvTable,
    DdfMethod, DenseMatrix, EstimateResult, EstimationMethod, GlmmFamily, GlmmLink, GlmmMethod,
    GlmmSpec, JsonValue, LmmFit, LmmSpec, LrtNull, MixedLmError, OrderingStrategy, RandomTermSpec,
    RepeatedSpec,
};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("mixedlm error: {err}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<(), MixedLmError> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err(MixedLmError::InvalidInput("missing subcommand".to_string()));
    }
    match args[1].as_str() {
        "--help" | "-h" | "help" => {
            print_usage();
            Ok(())
        }
        "--version" | "-V" => {
            println!("mixedlm {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "fit-lmm" => handle_fit_lmm(&args[2..]),
        "fit-csv" => handle_fit_csv(&args[2..]),
        "fit-glmm" => handle_fit_glmm(&args[2..]),
        "lrt" => handle_lrt(&args[2..]),
        "to-binary" => handle_to_binary(&args[2..]),
        "benchmark" => handle_benchmark(&args[2..]),
        other => {
            print_usage();
            Err(MixedLmError::InvalidInput(format!(
                "unknown subcommand '{other}'"
            )))
        }
    }
}

fn print_usage() {
    eprintln!(
        "mixedlm — Sparse Cholesky LMM & GLMM Engine\n\
         Usage:\n\
           mixedlm fit-lmm   --input <file.json|file.mxlm|-> [--output <out.json>] [--threads N]\n\
           mixedlm fit-csv   --input <data.csv> --y <col> --x <c1,c2> [--omit-missing] [--drop-aliased] [--vcov <method>] [--random \"(1|g)\"] [--repeated <cov> --subject <col> --visit <col>] [--output <out.json>]\n\
           mixedlm fit-glmm  --input <file.json|-> [--output <out.json>] [--threads N]\n\
           mixedlm lrt       --full <full.json|full.mxlm> --reduced <red.json|red.mxlm> [--null boundary|chi2] [--q <df>]\n\
           mixedlm to-binary --input <file.json> --output <file.mxlm>\n\
           mixedlm benchmark [--n-obs 12000] [--threads 1]"
    );
}

fn read_text(path: &str) -> Result<String, MixedLmError> {
    if path == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| MixedLmError::ParseError(format!("stdin read failed: {e}")))?;
        Ok(buf)
    } else {
        fs::read_to_string(path)
            .map_err(|e| MixedLmError::ParseError(format!("failed to read '{path}': {e}")))
    }
}

fn read_bytes(path: &str) -> Result<Vec<u8>, MixedLmError> {
    if path == "-" {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| MixedLmError::ParseError(format!("stdin read failed: {e}")))?;
        Ok(buf)
    } else {
        fs::read(path)
            .map_err(|e| MixedLmError::ParseError(format!("failed to read '{path}': {e}")))
    }
}

fn write_text(path: Option<&str>, content: &str) -> Result<(), MixedLmError> {
    if let Some(p) = path {
        fs::write(p, format!("{content}\n"))
            .map_err(|e| MixedLmError::InvalidInput(format!("failed to write '{p}': {e}")))
    } else {
        println!("{content}");
        Ok(())
    }
}

fn get_f64_vec(obj: &JsonValue, key: &str) -> Result<Vec<f64>, MixedLmError> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| MixedLmError::InvalidInput(format!("missing array field '{key}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(
            v.as_f64().ok_or_else(|| {
                MixedLmError::InvalidInput(format!("non-numeric entry in '{key}'"))
            })?,
        );
    }
    Ok(out)
}

fn get_usize_vec(obj: &JsonValue, key: &str) -> Result<Vec<usize>, MixedLmError> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| MixedLmError::InvalidInput(format!("missing array field '{key}'")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(
            v.as_usize().ok_or_else(|| {
                MixedLmError::InvalidInput(format!("non-integer entry in '{key}'"))
            })?,
        );
    }
    Ok(out)
}

fn parse_matrix(val: &JsonValue, label: &str) -> Result<DenseMatrix, MixedLmError> {
    if let Some(rows) = val.as_array() {
        let nrows = rows.len();
        if nrows == 0 {
            return Err(MixedLmError::InvalidInput(format!(
                "matrix '{label}' has 0 rows"
            )));
        }
        let first_row = rows[0].as_array().ok_or_else(|| {
            MixedLmError::InvalidInput(format!("matrix '{label}' must be 2D array"))
        })?;
        let ncols = first_row.len();
        let mut data = Vec::with_capacity(nrows * ncols);
        for row in rows {
            let r_arr = row.as_array().ok_or_else(|| {
                MixedLmError::InvalidInput(format!("matrix '{label}' row is not an array"))
            })?;
            if r_arr.len() != ncols {
                return Err(MixedLmError::InvalidInput(format!(
                    "matrix '{label}' has ragged row lengths"
                )));
            }
            for cell in r_arr {
                data.push(cell.as_f64().ok_or_else(|| {
                    MixedLmError::InvalidInput(format!("non-numeric cell in '{label}'"))
                })?);
            }
        }
        DenseMatrix::from_vec(nrows, ncols, data)
    } else if val.get("rows").is_some() && val.get("cols").is_some() && val.get("data").is_some() {
        let rows = val
            .get("rows")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| MixedLmError::InvalidInput(format!("invalid '{label}.rows'")))?;
        let cols = val
            .get("cols")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| MixedLmError::InvalidInput(format!("invalid '{label}.cols'")))?;
        let data = get_f64_vec(val, "data")?;
        DenseMatrix::from_vec(rows, cols, data)
    } else {
        Err(MixedLmError::InvalidInput(format!(
            "matrix '{label}' must be 2D array or {{rows, cols, data}}"
        )))
    }
}

fn parse_g_terms(req: &JsonValue) -> Result<Vec<RandomTermSpec>, MixedLmError> {
    let Some(arr) = req.get("g_terms").and_then(JsonValue::as_array) else {
        return Ok(Vec::new());
    };
    let mut terms = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let name = item
            .get("name")
            .and_then(JsonValue::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("g_term_{idx}"));
        let levels = get_usize_vec(item, "levels")?;
        let z_val = item
            .get("z")
            .ok_or_else(|| MixedLmError::InvalidInput(format!("g_term '{name}' missing 'z'")))?;
        let z = parse_matrix(z_val, &format!("{name}.z"))?;
        let cov_str = item
            .get("cov_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("ID");
        let cov_type = CovType::parse(cov_str)?;
        terms.push(RandomTermSpec {
            name,
            levels,
            z,
            cov_type,
        });
    }
    Ok(terms)
}

fn parse_ddf_str(s: &str) -> Result<DdfMethod, MixedLmError> {
    match s.trim().to_ascii_uppercase().as_str() {
        "KR" | "KR1" | "KENWARDROGER" | "KENWARD_ROGER" => Ok(DdfMethod::KenwardRoger),
        "KR2" | "KENWARDROGER2" | "KENWARD_ROGER2" => Ok(DdfMethod::KenwardRoger2),
        "SATTERTHWAITE" | "SAT" => Ok(DdfMethod::Satterthwaite),
        "RESIDUAL" | "RES" => Ok(DdfMethod::Residual),
        other => Err(MixedLmError::InvalidInput(format!(
            "unsupported ddf method '{other}'"
        ))),
    }
}

fn parse_ordering_str(s: &str) -> Result<OrderingStrategy, MixedLmError> {
    match s.trim().to_ascii_uppercase().as_str() {
        "AMD" => Ok(OrderingStrategy::Amd),
        "RCM" => Ok(OrderingStrategy::Rcm),
        "NATURAL" | "NONE" => Ok(OrderingStrategy::Natural),
        other => Err(MixedLmError::InvalidInput(format!(
            "unsupported sparse ordering '{other}'"
        ))),
    }
}

fn parse_lmm_spec_json(
    req: &JsonValue,
    threads_override: Option<usize>,
) -> Result<LmmSpec, MixedLmError> {
    let y = get_f64_vec(req, "y")?;
    let x_val = req
        .get("x")
        .ok_or_else(|| MixedLmError::InvalidInput("missing 'x'".to_string()))?;
    let x = parse_matrix(x_val, "x")?;
    let x_names = if let Some(arr) = req.get("x_names").and_then(JsonValue::as_array) {
        arr.iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect()
    } else {
        (0..x.cols).map(|i| format!("x{i}")).collect()
    };
    let weights = if req
        .get("weights")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
    {
        Some(get_f64_vec(req, "weights")?)
    } else {
        None
    };
    let g_terms = parse_g_terms(req)?;
    let r_side = if let Some(rep_obj) = req.get("r_side") {
        if matches!(rep_obj, JsonValue::Null) {
            None
        } else {
            let subjects = get_usize_vec(rep_obj, "subjects")?;
            let visit_indices = get_usize_vec(rep_obj, "visit_indices")?;
            let dim = rep_obj
                .get("dim")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| {
                    MixedLmError::InvalidInput("r_side missing integer 'dim'".to_string())
                })?;
            let cov_str = rep_obj
                .get("cov_type")
                .and_then(JsonValue::as_str)
                .unwrap_or("UN");
            let cov_type = CovType::parse(cov_str)?;
            let coords = if let Some(c_arr) = rep_obj.get("coords").and_then(JsonValue::as_array) {
                let mut pts = Vec::with_capacity(c_arr.len());
                for pt in c_arr {
                    let row = pt.as_array().ok_or_else(|| {
                        MixedLmError::InvalidInput("coords must be array of arrays".to_string())
                    })?;
                    let mut pvec = Vec::with_capacity(row.len());
                    for v in row {
                        pvec.push(v.as_f64().ok_or_else(|| {
                            MixedLmError::InvalidInput("non-numeric coord".to_string())
                        })?);
                    }
                    pts.push(pvec);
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
        }
    } else {
        None
    };

    let method = match req
        .get("method")
        .and_then(JsonValue::as_str)
        .unwrap_or("REML")
        .to_ascii_uppercase()
        .as_str()
    {
        "REML" => EstimationMethod::Reml,
        "ML" => EstimationMethod::Ml,
        other => {
            return Err(MixedLmError::InvalidInput(format!(
                "unsupported method '{other}'"
            )))
        }
    };

    let ordering = parse_ordering_str(
        req.get("ordering")
            .and_then(JsonValue::as_str)
            .unwrap_or("AMD"),
    )?;
    let max_iter = req
        .get("max_iter")
        .and_then(JsonValue::as_usize)
        .unwrap_or(150);
    let tol = req.get("tol").and_then(JsonValue::as_f64).unwrap_or(1e-9);
    let num_threads = threads_override.unwrap_or_else(|| {
        req.get("num_threads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0)
    });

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

fn load_lmm_spec_any(
    path: &str,
    threads_override: Option<usize>,
) -> Result<(LmmSpec, Option<JsonValue>), MixedLmError> {
    if path.ends_with(".mxlm") || path.ends_with(".bin") {
        let bytes = read_bytes(path)?;
        let mut spec = decode_lmm_binary(&bytes)?;
        if let Some(t) = threads_override {
            spec.num_threads = t;
        }
        Ok((spec, None))
    } else {
        let raw = read_text(path)?;
        let req = JsonValue::parse(&raw)?;
        let spec = parse_lmm_spec_json(&req, threads_override)?;
        Ok((spec, Some(req)))
    }
}

fn handle_fit_lmm(args: &[String]) -> Result<(), MixedLmError> {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut threads_override: Option<usize> = None;
    let mut ddf_override: Option<DdfMethod> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input_path = Some(
                    args.get(i)
                        .ok_or_else(|| {
                            MixedLmError::InvalidInput("missing --input path".to_string())
                        })?
                        .clone(),
                );
            }
            "--output" | "-o" => {
                i += 1;
                output_path = Some(
                    args.get(i)
                        .ok_or_else(|| {
                            MixedLmError::InvalidInput("missing --output path".to_string())
                        })?
                        .clone(),
                );
            }
            "--threads" => {
                i += 1;
                let t = args
                    .get(i)
                    .ok_or_else(|| {
                        MixedLmError::InvalidInput("missing --threads value".to_string())
                    })?
                    .parse::<usize>()
                    .map_err(|_| {
                        MixedLmError::InvalidInput("invalid --threads integer".to_string())
                    })?;
                threads_override = Some(t);
            }
            "--ddf" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --ddf value".to_string()))?;
                ddf_override = Some(parse_ddf_str(s)?);
            }
            other => {
                return Err(MixedLmError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )));
            }
        }
        i += 1;
    }

    let inp = input_path
        .ok_or_else(|| MixedLmError::InvalidInput("--input <file> is required".to_string()))?;
    let (spec, req_opt) = load_lmm_spec_any(&inp, threads_override)?;
    let ddf_method = if let Some(d) = ddf_override {
        d
    } else if let Some(ref req) = req_opt {
        parse_ddf_str(req.get("ddf").and_then(JsonValue::as_str).unwrap_or("KR2"))?
    } else {
        DdfMethod::KenwardRoger2
    };

    let fit = fit_lmm(&spec)?;
    let out = lmm_fit_to_json(&fit, ddf_method, req_opt.as_ref())?;
    write_text(output_path.as_deref(), &out.to_json_pretty())
}

fn handle_fit_csv(args: &[String]) -> Result<(), MixedLmError> {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut y_col: Option<String> = None;
    let mut x_cols: Vec<String> = Vec::new();
    let mut add_intercept = true;
    let mut vcov = None;
    let mut omit = false;
    let mut drop_aliases = false;
    let mut random_formula = String::new();
    let mut rep_cov_str: Option<String> = None;
    let mut subj_col: Option<String> = None;
    let mut visit_col: Option<String> = None;
    let mut coord_cols: Option<Vec<String>> = None;
    let mut method = EstimationMethod::Reml;
    let mut ddf = DdfMethod::KenwardRoger2;
    let mut ordering = OrderingStrategy::Amd;
    let mut num_threads = 0usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" | "--csv" => {
                i += 1;
                input_path = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --input".to_string()))?
                        .clone(),
                );
            }
            "--output" | "-o" => {
                i += 1;
                output_path = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --output".to_string()))?
                        .clone(),
                );
            }
            "--y" => {
                i += 1;
                y_col = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --y".to_string()))?
                        .clone(),
                );
            }
            "--x" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --x".to_string()))?;
                x_cols = raw.split(',').map(|s| s.trim().to_string()).collect();
            }
            "--omit-missing" => omit = true,
            "--drop-aliased" => drop_aliases = true,
            "--vcov" => {
                i += 1;
                vcov = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --vcov method".into()))?
                        .to_ascii_uppercase(),
                );
            }
            "--no-intercept" => add_intercept = false,
            "--random" => {
                i += 1;
                random_formula = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --random".to_string()))?
                    .clone();
            }
            "--repeated" => {
                i += 1;
                rep_cov_str = Some(
                    args.get(i)
                        .ok_or_else(|| {
                            MixedLmError::InvalidInput("missing --repeated".to_string())
                        })?
                        .clone(),
                );
            }
            "--subject" => {
                i += 1;
                subj_col = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --subject".to_string()))?
                        .clone(),
                );
            }
            "--visit" => {
                i += 1;
                visit_col = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --visit".to_string()))?
                        .clone(),
                );
            }
            "--coords" => {
                i += 1;
                let raw = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --coords".to_string()))?;
                coord_cols = Some(raw.split(',').map(|s| s.trim().to_string()).collect());
            }
            "--method" => {
                i += 1;
                let m = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --method".to_string()))?;
                method = match m.to_ascii_uppercase().as_str() {
                    "REML" => EstimationMethod::Reml,
                    "ML" => EstimationMethod::Ml,
                    _ => return Err(MixedLmError::InvalidInput(format!("unknown method '{m}'"))),
                };
            }
            "--ddf" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --ddf".to_string()))?;
                ddf = parse_ddf_str(s)?;
            }
            "--ordering" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --ordering".to_string()))?;
                ordering = parse_ordering_str(s)?;
            }
            "--threads" => {
                i += 1;
                num_threads = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --threads".to_string()))?
                    .parse()
                    .map_err(|_| MixedLmError::InvalidInput("invalid --threads".to_string()))?;
            }
            other => {
                return Err(MixedLmError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )));
            }
        }
        i += 1;
    }

    let inp = input_path
        .ok_or_else(|| MixedLmError::InvalidInput("--input <data.csv> required".to_string()))?;
    let yc = y_col.ok_or_else(|| MixedLmError::InvalidInput("--y <col> required".to_string()))?;
    let raw_csv = read_text(&inp)?;
    let mut table = CsvTable::parse(&raw_csv)?;
    let mut columns = vec![yc.as_str()];
    columns.extend(x_cols.iter().map(String::as_str).filter(|x| !x.is_empty()));
    columns.extend(
        random_formula
            .split(['(', ')', '+', '|', ' '])
            .map(str::trim)
            .filter(|x| !matches!(*x, "" | "0" | "1")),
    );
    if rep_cov_str.is_some() {
        columns.extend(subj_col.as_deref());
        columns.extend(visit_col.as_deref());
        columns.extend(coord_cols.iter().flatten().map(String::as_str));
    }
    let omitted = table.retain_complete(&columns)?;
    if omitted > 0 && !omit {
        return Err(MixedLmError::InvalidInput(format!(
            "{omitted} incomplete observations, use --omit-missing for complete cases"
        )));
    }
    let y = table.get_f64_col(&yc)?;
    let (mut x, mut x_names) = table.build_x_matrix(&x_cols, add_intercept)?;
    let mut aliases = Vec::new();
    if drop_aliases {
        let kept = x.independent_columns()?;
        let mut reduced = DenseMatrix::zeros(x.rows, kept.len());
        for i in 0..x.rows {
            for (j, &k) in kept.iter().enumerate() {
                reduced.set(i, j, x.get(i, k));
            }
        }
        aliases = x_names
            .iter()
            .enumerate()
            .filter(|(i, _)| !kept.contains(i))
            .map(|(_, s)| JsonValue::String(s.clone()))
            .collect();
        x_names = kept.iter().map(|&i| x_names[i].clone()).collect();
        x = reduced;
    }
    let g_terms = table.parse_random_clauses(&random_formula)?;
    let r_side = if let Some(cov_s) = rep_cov_str {
        let sc = subj_col.ok_or_else(|| {
            MixedLmError::InvalidInput("--subject <col> required with --repeated".to_string())
        })?;
        let vc = visit_col.ok_or_else(|| {
            MixedLmError::InvalidInput("--visit <col> required with --repeated".to_string())
        })?;
        let cov_type = CovType::parse(&cov_s)?;
        Some(table.build_repeated_spec(&sc, &vc, cov_type, coord_cols.as_deref())?)
    } else {
        None
    };

    let spec = LmmSpec {
        y,
        x,
        x_names,
        weights: None,
        g_terms,
        r_side,
        method,
        ordering,
        max_iter: 150,
        tol: 1e-9,
        num_threads,
    };
    let fit = fit_lmm(&spec)?;
    let mut out = lmm_fit_to_json(&fit, ddf, None)?;
    if let JsonValue::Object(ref mut obj) = out {
        obj.insert("omitted".into(), JsonValue::Number(omitted as f64));
        obj.insert("aliased".into(), JsonValue::Array(aliases));
        if let Some(label) = vcov {
            let err = || {
                MixedLmError::InvalidInput(
                    "expected HC0..HC3, CRV1..CRV3, HAC:lags or BOOT:reps:seed".into(),
                )
            };
            let parts: Vec<_> = label.split(':').collect();
            let method = match parts.as_slice() {
                ["HC0"] => Vcov::Hc(0),
                ["HC1"] => Vcov::Hc(1),
                ["HC2"] => Vcov::Hc(2),
                ["HC3"] => Vcov::Hc(3),
                ["CRV1"] => Vcov::Cluster(1),
                ["CRV2"] => Vcov::Cluster(2),
                ["CRV3"] => Vcov::Cluster(3),
                ["HAC", l] => Vcov::Hac(l.parse().map_err(|_| err())?),
                ["BOOT", n, seed] => Vcov::Bootstrap(
                    n.parse().map_err(|_| err())?,
                    seed.parse().map_err(|_| err())?,
                ),
                _ => return Err(err()),
            };
            let result = robust(&fit, method)?;
            let cov = &result.covariance;
            let se = (0..cov.rows)
                .map(|i| JsonValue::Number(cov.get(i, i).sqrt()))
                .collect();
            obj.insert(
                "robust".into(),
                JsonValue::Object(BTreeMap::from([
                    ("method".into(), JsonValue::String(label)),
                    ("covariance".into(), json_matrix(cov)),
                    ("se".into(), JsonValue::Array(se)),
                    ("clusters".into(), JsonValue::Number(result.clusters as f64)),
                    (
                        "max_leverage".into(),
                        JsonValue::Number(result.max_leverage),
                    ),
                ])),
            );
        }
    }
    write_text(output_path.as_deref(), &out.to_json_pretty())
}

fn handle_fit_glmm(args: &[String]) -> Result<(), MixedLmError> {
    let mut input_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut threads_override: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                input_path = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --input".to_string()))?
                        .clone(),
                );
            }
            "--output" | "-o" => {
                i += 1;
                output_path = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --output".to_string()))?
                        .clone(),
                );
            }
            "--threads" => {
                i += 1;
                threads_override = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --threads".to_string()))?
                        .parse()
                        .map_err(|_| MixedLmError::InvalidInput("invalid --threads".to_string()))?,
                );
            }
            other => {
                return Err(MixedLmError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
        i += 1;
    }

    let inp = input_path
        .ok_or_else(|| MixedLmError::InvalidInput("--input <file.json|-> required".to_string()))?;
    let raw = read_text(&inp)?;
    let req = JsonValue::parse(&raw)?;
    let y = get_f64_vec(&req, "y")?;
    let x = parse_matrix(
        req.get("x")
            .ok_or_else(|| MixedLmError::InvalidInput("missing 'x'".to_string()))?,
        "x",
    )?;
    let x_names = if let Some(arr) = req.get("x_names").and_then(JsonValue::as_array) {
        arr.iter()
            .filter_map(JsonValue::as_str)
            .map(ToString::to_string)
            .collect()
    } else {
        (0..x.cols).map(|c| format!("x{c}")).collect()
    };
    let offset = if req
        .get("offset")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
    {
        Some(get_f64_vec(&req, "offset")?)
    } else {
        None
    };
    let g_terms = parse_g_terms(&req)?;
    let fam_str = req
        .get("family")
        .and_then(JsonValue::as_str)
        .unwrap_or("BINOMIAL")
        .to_ascii_uppercase();
    let family = match fam_str.as_str() {
        "BINOMIAL" | "BERNOULLI" => {
            let trials = if req
                .get("trials")
                .is_some_and(|v| !matches!(v, JsonValue::Null))
            {
                Some(get_f64_vec(&req, "trials")?)
            } else {
                None
            };
            GlmmFamily::Binomial { trials }
        }
        "POISSON" => GlmmFamily::Poisson,
        "NEGBIN" | "NEGATIVE_BINOMIAL" | "NB" => GlmmFamily::NegativeBinomial,
        other => {
            return Err(MixedLmError::InvalidInput(format!(
                "unsupported family '{other}'"
            )))
        }
    };
    let default_link = match family {
        GlmmFamily::Binomial { .. } => "LOGIT",
        GlmmFamily::Poisson | GlmmFamily::NegativeBinomial => "LOG",
    };
    let link_str = req
        .get("link")
        .and_then(JsonValue::as_str)
        .unwrap_or(default_link)
        .to_ascii_uppercase();
    let link = match link_str.as_str() {
        "LOGIT" => GlmmLink::Logit,
        "PROBIT" => GlmmLink::Probit,
        "CLOGLOG" => GlmmLink::CLogLog,
        "LOG" => GlmmLink::Log,
        other => {
            return Err(MixedLmError::InvalidInput(format!(
                "unsupported link '{other}'"
            )))
        }
    };
    let meth_str = req
        .get("method")
        .and_then(JsonValue::as_str)
        .unwrap_or("LAPLACE")
        .to_ascii_uppercase();
    let method = match meth_str.as_str() {
        "LAPLACE" => GlmmMethod::Laplace,
        "AGQ" | "QUAD" => GlmmMethod::Agq(
            req.get("q_points")
                .and_then(JsonValue::as_usize)
                .unwrap_or(9),
        ),
        other => {
            return Err(MixedLmError::InvalidInput(format!(
                "unsupported GLMM method '{other}'"
            )))
        }
    };
    let ordering = parse_ordering_str(
        req.get("ordering")
            .and_then(JsonValue::as_str)
            .unwrap_or("AMD"),
    )?;
    let max_iter = req
        .get("max_iter")
        .and_then(JsonValue::as_usize)
        .unwrap_or(80);
    let tol = req.get("tol").and_then(JsonValue::as_f64).unwrap_or(1e-7);
    let num_threads = threads_override.unwrap_or_else(|| {
        req.get("num_threads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0)
    });

    let spec = GlmmSpec {
        y,
        x,
        x_names,
        offset,
        g_terms,
        family,
        link,
        method,
        ordering,
        max_iter,
        tol,
        num_threads,
    };
    let fit = fit_glmm(&spec)?;
    let out = glmm_fit_to_json(&fit);
    write_text(output_path.as_deref(), &out.to_json_pretty())
}

fn handle_lrt(args: &[String]) -> Result<(), MixedLmError> {
    let mut full_path: Option<String> = None;
    let mut red_path: Option<String> = None;
    let mut null_kind = "boundary".to_string();
    let mut q_df = 1usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--full" => {
                i += 1;
                full_path = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --full".to_string()))?
                        .clone(),
                );
            }
            "--reduced" => {
                i += 1;
                red_path = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --reduced".to_string()))?
                        .clone(),
                );
            }
            "--null" => {
                i += 1;
                null_kind = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --null".to_string()))?
                    .to_ascii_lowercase();
            }
            "--q" => {
                i += 1;
                q_df = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --q".to_string()))?
                    .parse()
                    .map_err(|_| MixedLmError::InvalidInput("invalid --q".to_string()))?;
            }
            other => {
                return Err(MixedLmError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
        i += 1;
    }
    let fp = full_path.ok_or_else(|| MixedLmError::InvalidInput("--full required".to_string()))?;
    let rp =
        red_path.ok_or_else(|| MixedLmError::InvalidInput("--reduced required".to_string()))?;
    let (spec_f, _) = load_lmm_spec_any(&fp, None)?;
    let (spec_r, _) = load_lmm_spec_any(&rp, None)?;
    let fit_f = fit_lmm(&spec_f)?;
    let fit_r = fit_lmm(&spec_r)?;
    let null = match null_kind.as_str() {
        "boundary" => LrtNull::BoundaryMixture(q_df),
        "chi2" => LrtNull::Chi2(q_df),
        other => {
            return Err(MixedLmError::InvalidInput(format!(
                "unknown --null '{other}'"
            )))
        }
    };
    let lrt = variance_component_lrt(&fit_f, &fit_r, null)?;
    let mut m = BTreeMap::new();
    m.insert("lr_stat".to_string(), JsonValue::Number(lrt.lr_stat));
    m.insert(
        "neg2_ll_full".to_string(),
        JsonValue::Number(lrt.neg2_ll_full),
    );
    m.insert(
        "neg2_ll_reduced".to_string(),
        JsonValue::Number(lrt.neg2_ll_reduced),
    );
    m.insert("null".to_string(), JsonValue::String(lrt.null_description));
    m.insert("p_value".to_string(), JsonValue::Number(lrt.p_value));
    println!("{}", JsonValue::Object(m).to_json_pretty());
    Ok(())
}

fn handle_to_binary(args: &[String]) -> Result<(), MixedLmError> {
    let mut inp: Option<String> = None;
    let mut out: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                i += 1;
                inp = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --input".to_string()))?
                        .clone(),
                );
            }
            "--output" | "-o" => {
                i += 1;
                out = Some(
                    args.get(i)
                        .ok_or_else(|| MixedLmError::InvalidInput("missing --output".to_string()))?
                        .clone(),
                );
            }
            other => {
                return Err(MixedLmError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
        i += 1;
    }
    let ip = inp.ok_or_else(|| MixedLmError::InvalidInput("--input required".to_string()))?;
    let op = out.ok_or_else(|| MixedLmError::InvalidInput("--output required".to_string()))?;
    let raw = read_text(&ip)?;
    let req = JsonValue::parse(&raw)?;
    let spec = parse_lmm_spec_json(&req, None)?;
    spec.validate()?;
    let encoded = encode_lmm_binary(&spec);
    fs::write(&op, encoded)
        .map_err(|e| MixedLmError::InvalidInput(format!("failed to write '{op}': {e}")))
}

fn handle_benchmark(args: &[String]) -> Result<(), MixedLmError> {
    let mut n_obs = 12_000usize;
    let mut threads = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--n-obs" => {
                i += 1;
                n_obs = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --n-obs".to_string()))?
                    .parse()
                    .map_err(|_| MixedLmError::InvalidInput("invalid --n-obs".to_string()))?;
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or_else(|| MixedLmError::InvalidInput("missing --threads".to_string()))?
                    .parse()
                    .map_err(|_| MixedLmError::InvalidInput("invalid --threads".to_string()))?;
            }
            other => {
                return Err(MixedLmError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )))
            }
        }
        i += 1;
    }
    // Deterministic crossed random-effects LMM benchmark (A x B with random slopes)
    let n_a = 120usize;
    let n_b = 100usize;
    let mut state = 0x5EED_CAFE_BABE_1234_u64;
    let mut next_norm = || -> f64 {
        let mut u = 0.0;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            u += ((state >> 11) as f64) / ((1u64 << 53) as f64);
        }
        u - 6.0
    };
    let u_a: Vec<f64> = (0..n_a).map(|_| 0.8 * next_norm()).collect();
    let u_b: Vec<f64> = (0..n_b).map(|_| 0.6 * next_norm()).collect();
    let mut y = Vec::with_capacity(n_obs);
    let mut x_data = Vec::with_capacity(n_obs * 3);
    let mut lev_a = Vec::with_capacity(n_obs);
    let mut lev_b = Vec::with_capacity(n_obs);
    let z1 = DenseMatrix::from_vec(n_obs, 1, vec![1.0; n_obs])?;
    for k in 0..n_obs {
        let a = (k * 17) % n_a;
        let b = (k * 31 + k / n_a) % n_b;
        let x1 = next_norm();
        let x2 = next_norm();
        lev_a.push(a);
        lev_b.push(b);
        x_data.push(1.0);
        x_data.push(x1);
        x_data.push(x2);
        y.push(1.5 + 0.9 * x1 - 0.5 * x2 + u_a[a] + u_b[b] + 0.7 * next_norm());
    }
    let spec = LmmSpec {
        y,
        x: DenseMatrix::from_vec(n_obs, 3, x_data)?,
        x_names: vec!["intercept".into(), "x1".into(), "x2".into()],
        weights: None,
        g_terms: vec![
            RandomTermSpec {
                name: "A".into(),
                levels: lev_a,
                z: z1.clone(),
                cov_type: CovType::Id,
            },
            RandomTermSpec {
                name: "B".into(),
                levels: lev_b,
                z: z1,
                cov_type: CovType::Id,
            },
        ],
        r_side: None,
        method: EstimationMethod::Reml,
        ordering: OrderingStrategy::Amd,
        max_iter: 120,
        tol: 1e-8,
        num_threads: threads,
    };
    let t0 = Instant::now();
    let fit = fit_lmm(&spec)?;
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut m = BTreeMap::new();
    m.insert("n_obs".to_string(), JsonValue::Number(n_obs as f64));
    m.insert("elapsed_ms".to_string(), JsonValue::Number(dt_ms));
    m.insert("log_lik".to_string(), JsonValue::Number(fit.log_lik));
    m.insert(
        "sparse_nnz_l".to_string(),
        JsonValue::Number(fit.sparse_nnz_l as f64),
    );
    m.insert("converged".to_string(), JsonValue::Bool(fit.converged));
    println!("{}", JsonValue::Object(m).to_json_pretty());
    Ok(())
}

fn json_matrix(m: &DenseMatrix) -> JsonValue {
    let rows = (0..m.rows)
        .map(|r| JsonValue::Array(m.row(r).iter().map(|&v| JsonValue::Number(v)).collect()))
        .collect();
    JsonValue::Array(rows)
}

fn lmm_fit_to_json(
    fit: &LmmFit,
    ddf_method: DdfMethod,
    req_opt: Option<&JsonValue>,
) -> Result<JsonValue, MixedLmError> {
    let mut root = BTreeMap::new();
    root.insert("n_obs".into(), JsonValue::Number(fit.spec.y.len() as f64));
    root.insert("converged".to_string(), JsonValue::Bool(fit.converged));
    root.insert(
        "iterations".to_string(),
        JsonValue::Number(fit.iterations as f64),
    );
    root.insert("log_lik".to_string(), JsonValue::Number(fit.log_lik));
    root.insert(
        "neg2_log_lik".to_string(),
        JsonValue::Number(fit.neg2_log_lik),
    );
    root.insert("aic".to_string(), JsonValue::Number(fit.aic));
    root.insert("aicc".to_string(), JsonValue::Number(fit.aicc));
    root.insert("bic".to_string(), JsonValue::Number(fit.bic));
    root.insert(
        "sigma2_resid".to_string(),
        JsonValue::Number(fit.sigma2_resid),
    );
    root.insert(
        "sparse_nnz_l".to_string(),
        JsonValue::Number(fit.sparse_nnz_l as f64),
    );
    root.insert(
        "total_re_cols".to_string(),
        JsonValue::Number(fit.total_re_cols as f64),
    );
    root.insert(
        "beta".to_string(),
        JsonValue::Array(fit.beta.iter().map(|&v| JsonValue::Number(v)).collect()),
    );
    root.insert("phi".to_string(), json_matrix(&fit.phi));

    let cov_arr = fit
        .cov_params
        .iter()
        .map(|(k, v)| {
            let mut m = BTreeMap::new();
            m.insert("name".to_string(), JsonValue::String(k.clone()));
            m.insert("value".to_string(), JsonValue::Number(*v));
            JsonValue::Object(m)
        })
        .collect();
    root.insert("cov_params".to_string(), JsonValue::Array(cov_arr));

    let kr_opt = match ddf_method {
        DdfMethod::Residual => None,
        DdfMethod::Satterthwaite | DdfMethod::KenwardRoger => Some(compute_kr(fit, false)?),
        DdfMethod::KenwardRoger2 => Some(compute_kr(fit, true)?),
    };
    let ddf_label = match ddf_method {
        DdfMethod::KenwardRoger => "KR",
        DdfMethod::KenwardRoger2 => "KR2",
        DdfMethod::Satterthwaite => "SATTERTHWAITE",
        DdfMethod::Residual => "RESIDUAL",
    };
    root.insert(
        "ddf_method".to_string(),
        JsonValue::String(ddf_label.to_string()),
    );
    if let Some(ref kr) = kr_opt {
        root.insert("phi_a".to_string(), json_matrix(&kr.phi_a));
    }
    let mut fixed_rows = Vec::with_capacity(fit.beta.len());
    for (i, name) in fit.spec.x_names.iter().enumerate() {
        let mut l = vec![0.0; fit.beta.len()];
        l[i] = 1.0;
        let est = estimate_with_kr(fit, name, &l, ddf_method, kr_opt.as_ref(), 0.05)?;
        fixed_rows.push(estimate_to_json(&est));
    }
    root.insert("fixed_effects".to_string(), JsonValue::Array(fixed_rows));

    let blup_arr = fit
        .random_terms
        .iter()
        .map(|rt| {
            let mut tm = BTreeMap::new();
            tm.insert("name".to_string(), JsonValue::String(rt.name.clone()));
            tm.insert(
                "num_levels".to_string(),
                JsonValue::Number(rt.num_levels as f64),
            );
            tm.insert("dim".to_string(), JsonValue::Number(rt.dim as f64));
            tm.insert("g_matrix".to_string(), json_matrix(&rt.g_matrix));
            tm.insert(
                "blups".to_string(),
                JsonValue::Array(rt.blups.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            tm.insert(
                "cond_pev".to_string(),
                JsonValue::Array(rt.cond_pev.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            tm.insert(
                "uncond_pev".to_string(),
                JsonValue::Array(
                    rt.uncond_pev
                        .iter()
                        .map(|&v| JsonValue::Number(v))
                        .collect(),
                ),
            );
            JsonValue::Object(tm)
        })
        .collect();
    root.insert("random_terms".to_string(), JsonValue::Array(blup_arr));

    let icc_r2 = compute_icc_and_r2(fit)?;
    let mut ir_map = BTreeMap::new();
    ir_map.insert("var_fixed".to_string(), JsonValue::Number(icc_r2.var_fixed));
    ir_map.insert(
        "var_random".to_string(),
        JsonValue::Number(icc_r2.var_random),
    );
    ir_map.insert("var_resid".to_string(), JsonValue::Number(icc_r2.var_resid));
    ir_map.insert(
        "icc_adjusted".to_string(),
        JsonValue::Number(icc_r2.icc_adjusted),
    );
    ir_map.insert(
        "icc_unadjusted".to_string(),
        JsonValue::Number(icc_r2.icc_unadjusted),
    );
    ir_map.insert(
        "r2_marginal".to_string(),
        JsonValue::Number(icc_r2.r2_marginal),
    );
    ir_map.insert(
        "r2_conditional".to_string(),
        JsonValue::Number(icc_r2.r2_conditional),
    );
    root.insert("icc_r2".to_string(), JsonValue::Object(ir_map));

    if let Some(req) = req_opt {
        if let Some(cons) = req.get("contrasts").and_then(JsonValue::as_array) {
            let mut out = Vec::with_capacity(cons.len());
            for item in cons {
                let lbl = item
                    .get("label")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("contrast");
                let l_val = item.get("l_rows").ok_or_else(|| {
                    MixedLmError::InvalidInput("contrast missing 'l_rows'".to_string())
                })?;
                let l_mat = parse_matrix(l_val, "contrast.l_rows")?;
                let res = contrast_with_kr(fit, lbl, &l_mat, ddf_method, kr_opt.as_ref())?;
                out.push(contrast_to_json(&res));
            }
            root.insert("contrasts".to_string(), JsonValue::Array(out));
        }
    }

    Ok(JsonValue::Object(root))
}

fn glmm_fit_to_json(fit: &mixedlm_core::GlmmFit) -> JsonValue {
    let mut root = BTreeMap::new();
    root.insert("converged".to_string(), JsonValue::Bool(fit.converged));
    root.insert(
        "iterations".to_string(),
        JsonValue::Number(fit.iterations as f64),
    );
    root.insert("log_lik".to_string(), JsonValue::Number(fit.log_lik));
    root.insert(
        "neg2_log_lik".to_string(),
        JsonValue::Number(fit.neg2_log_lik),
    );
    root.insert("aic".to_string(), JsonValue::Number(fit.aic));
    root.insert("bic".to_string(), JsonValue::Number(fit.bic));
    root.insert(
        "overdispersion".to_string(),
        JsonValue::Number(fit.overdispersion),
    );
    root.insert(
        "beta".to_string(),
        JsonValue::Array(fit.beta.iter().map(|&v| JsonValue::Number(v)).collect()),
    );
    root.insert(
        "beta_se".to_string(),
        JsonValue::Array(fit.beta_se.iter().map(|&v| JsonValue::Number(v)).collect()),
    );
    root.insert("cov_beta".to_string(), json_matrix(&fit.cov_beta));
    let cov_arr = fit
        .cov_params
        .iter()
        .map(|(k, v)| {
            let mut m = BTreeMap::new();
            m.insert("name".to_string(), JsonValue::String(k.clone()));
            m.insert("value".to_string(), JsonValue::Number(*v));
            JsonValue::Object(m)
        })
        .collect();
    root.insert("cov_params".to_string(), JsonValue::Array(cov_arr));
    let rt_arr = fit
        .random_terms
        .iter()
        .map(|rt| {
            let mut m = BTreeMap::new();
            m.insert("name".to_string(), JsonValue::String(rt.name.clone()));
            m.insert(
                "num_levels".to_string(),
                JsonValue::Number(rt.num_levels as f64),
            );
            m.insert("dim".to_string(), JsonValue::Number(rt.dim as f64));
            m.insert("g_matrix".to_string(), json_matrix(&rt.g_matrix));
            m.insert(
                "blups".to_string(),
                JsonValue::Array(rt.blups.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            m.insert(
                "post_var".to_string(),
                JsonValue::Array(rt.post_var.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            JsonValue::Object(m)
        })
        .collect();
    root.insert("random_terms".to_string(), JsonValue::Array(rt_arr));
    let mut ir = BTreeMap::new();
    ir.insert(
        "var_fixed".to_string(),
        JsonValue::Number(fit.icc_r2.var_fixed),
    );
    ir.insert(
        "var_random".to_string(),
        JsonValue::Number(fit.icc_r2.var_random),
    );
    ir.insert(
        "var_dist".to_string(),
        JsonValue::Number(fit.icc_r2.var_dist),
    );
    ir.insert(
        "icc_adjusted".to_string(),
        JsonValue::Number(fit.icc_r2.icc_adjusted),
    );
    ir.insert(
        "icc_unadjusted".to_string(),
        JsonValue::Number(fit.icc_r2.icc_unadjusted),
    );
    ir.insert(
        "r2_marginal".to_string(),
        JsonValue::Number(fit.icc_r2.r2_marginal),
    );
    ir.insert(
        "r2_conditional".to_string(),
        JsonValue::Number(fit.icc_r2.r2_conditional),
    );
    root.insert("icc_r2".to_string(), JsonValue::Object(ir));
    JsonValue::Object(root)
}

fn estimate_to_json(r: &EstimateResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("label".to_string(), JsonValue::String(r.label.clone()));
    m.insert("estimate".to_string(), JsonValue::Number(r.estimate));
    m.insert("se".to_string(), JsonValue::Number(r.se));
    m.insert("df".to_string(), JsonValue::Number(r.df));
    m.insert("t_stat".to_string(), JsonValue::Number(r.t_stat));
    m.insert("p_value".to_string(), JsonValue::Number(r.p_value));
    m.insert("lower_ci".to_string(), JsonValue::Number(r.lower_ci));
    m.insert("upper_ci".to_string(), JsonValue::Number(r.upper_ci));
    JsonValue::Object(m)
}

fn contrast_to_json(r: &ContrastResult) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("label".to_string(), JsonValue::String(r.label.clone()));
    m.insert("ndf".to_string(), JsonValue::Number(r.ndf as f64));
    m.insert("ddf".to_string(), JsonValue::Number(r.ddf));
    m.insert(
        "scale_lambda".to_string(),
        JsonValue::Number(r.scale_lambda),
    );
    m.insert("f_stat".to_string(), JsonValue::Number(r.f_stat));
    m.insert("unscaled_f".to_string(), JsonValue::Number(r.unscaled_f));
    m.insert("p_value".to_string(), JsonValue::Number(r.p_value));
    JsonValue::Object(m)
}
