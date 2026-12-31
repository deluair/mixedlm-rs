use std::fs;
use std::process::Command;

#[test]
fn cli_fit_lmm_csv_binary_lrt_and_benchmark() {
    let bin = env!("CARGO_BIN_EXE_mixedlm");
    let tmp_dir = std::env::temp_dir().join(format!("mixedlm_cli_test_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir).expect("create tmp dir");

    let json_path = tmp_dir.join("req.json");
    let bin_path = tmp_dir.join("req.mxlm");
    let csv_path = tmp_dir.join("data.csv");

    let req_json = r#"{
        "y": [10.2, 11.1, 12.4, 9.5, 10.4, 11.8, 13.1, 14.0, 15.2, 8.9, 9.8, 11.0],
        "x": [[1, 0], [1, 1], [1, 2], [1, 0], [1, 1], [1, 2], [1, 0], [1, 1], [1, 2], [1, 0], [1, 1], [1, 2]],
        "x_names": ["intercept", "time"],
        "g_terms": [
            {"name": "subj", "levels": [0,0,0,1,1,1,2,2,2,3,3,3], "z": [[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1]], "cov_type": "ID"}
        ],
        "method": "REML",
        "ddf": "KR2"
    }"#;
    fs::write(&json_path, req_json).expect("write json");

    let out_fit = Command::new(bin)
        .args(["fit-lmm", "--input", json_path.to_str().expect("p")])
        .output()
        .expect("run fit-lmm");
    assert!(
        out_fit.status.success(),
        "{}",
        String::from_utf8_lossy(&out_fit.stderr)
    );
    let stdout = String::from_utf8_lossy(&out_fit.stdout);
    assert!(stdout.contains("icc_r2"));
    assert!(stdout.contains("fixed_effects"));

    let out_bin = Command::new(bin)
        .args([
            "to-binary",
            "--input",
            json_path.to_str().expect("p"),
            "--output",
            bin_path.to_str().expect("p"),
        ])
        .output()
        .expect("run to-binary");
    assert!(out_bin.status.success());

    let out_fit_bin = Command::new(bin)
        .args(["fit-lmm", "--input", bin_path.to_str().expect("p")])
        .output()
        .expect("run fit-lmm binary");
    assert!(out_fit_bin.status.success());
    let bin_stdout = String::from_utf8_lossy(&out_fit_bin.stdout);
    assert!(bin_stdout.contains("\"ddf_method\": \"KR2\""));
    assert!(bin_stdout.contains("\"phi_a\""));

    // Reduced model for CLI LRT subcommand
    let red_json = r#"{
        "y": [10.2, 11.1, 12.4, 9.5, 10.4, 11.8, 13.1, 14.0, 15.2, 8.9, 9.8, 11.0],
        "x": [[1, 0], [1, 1], [1, 2], [1, 0], [1, 1], [1, 2], [1, 0], [1, 1], [1, 2], [1, 0], [1, 1], [1, 2]],
        "x_names": ["intercept", "time"],
        "g_terms": [],
        "method": "REML"
    }"#;
    let red_path = tmp_dir.join("red.json");
    fs::write(&red_path, red_json).expect("write reduced json");
    let out_lrt = Command::new(bin)
        .args([
            "lrt",
            "--full",
            json_path.to_str().expect("p"),
            "--reduced",
            red_path.to_str().expect("p"),
            "--null",
            "boundary",
            "--q",
            "1",
        ])
        .output()
        .expect("run lrt");
    assert!(
        out_lrt.status.success(),
        "{}",
        String::from_utf8_lossy(&out_lrt.stderr)
    );
    let lrt_out = String::from_utf8_lossy(&out_lrt.stdout);
    assert!(lrt_out.contains("lr_stat") && lrt_out.contains("0.5*delta_0 + 0.5*chi2(1)"));

    // CLI fit-glmm subcommand
    let glmm_json = r#"{
        "y": [1,0,1,0, 1,1,0,1, 0,0,1,0, 1,1,1,0, 0,1,0,0, 1,0,1,1],
        "x": [[1,0],[1,1],[1,0],[1,1],[1,0],[1,1],[1,0],[1,1],[1,0],[1,1],[1,0],[1,1],
              [1,0],[1,1],[1,0],[1,1],[1,0],[1,1],[1,0],[1,1],[1,0],[1,1],[1,0],[1,1]],
        "g_terms": [{"name":"c","levels":[0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5],"z":[[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1],[1]],"cov_type":"ID"}],
        "family": "BINOMIAL",
        "link": "LOGIT",
        "method": "AGQ",
        "q_points": 5
    }"#;
    let glmm_path = tmp_dir.join("glmm.json");
    fs::write(&glmm_path, glmm_json).expect("write glmm");
    let out_glmm = Command::new(bin)
        .args(["fit-glmm", "--input", glmm_path.to_str().expect("p")])
        .output()
        .expect("run fit-glmm");
    assert!(
        out_glmm.status.success(),
        "{}",
        String::from_utf8_lossy(&out_glmm.stderr)
    );
    assert!(String::from_utf8_lossy(&out_glmm.stdout).contains("icc_r2"));

    // Error exit codes on malformed inputs & unknown subcommands
    let bad_cmd = Command::new(bin)
        .args(["unknown-subcmd"])
        .output()
        .expect("run unknown");
    assert!(!bad_cmd.status.success());

    let bad_mxlm_path = tmp_dir.join("bad.mxlm");
    fs::write(
        &bad_mxlm_path,
        b"MXLM\x01\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff",
    )
    .expect("write bad mxlm");
    let bad_mxlm = Command::new(bin)
        .args(["fit-lmm", "--input", bad_mxlm_path.to_str().expect("p")])
        .output()
        .expect("run bad mxlm");
    assert!(!bad_mxlm.status.success());

    let csv_txt = "\
y,x1,group
10.2,0.0,A
11.1,1.0,A
12.4,2.0,A
9.5,0.0,B
10.4,1.0,B
11.8,2.0,B
13.1,0.0,C
14.0,1.0,C
15.2,2.0,C
8.9,0.0,D
9.8,1.0,D
11.0,2.0,D
";
    fs::write(&csv_path, csv_txt).expect("write csv");
    let out_csv = Command::new(bin)
        .args([
            "fit-csv",
            "--input",
            csv_path.to_str().expect("p"),
            "--y",
            "y",
            "--x",
            "x1",
            "--random",
            "(1|group)",
        ])
        .output()
        .expect("run fit-csv");
    assert!(
        out_csv.status.success(),
        "{}",
        String::from_utf8_lossy(&out_csv.stderr)
    );

    let out_bench = Command::new(bin)
        .args(["benchmark", "--n-obs", "600", "--threads", "1"])
        .output()
        .expect("run benchmark");
    assert!(out_bench.status.success());

    let _ = fs::remove_dir_all(&tmp_dir);
}
