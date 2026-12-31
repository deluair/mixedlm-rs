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
