//! GH #1457 tests:
//!
//! 1. Fixed-point (`PlugIn`) filtered forecasts default to `n_draws = 1`
//!    (running 1 `P`-particle filter instead of 200 identical copies) and fan
//!    out from a single filtered checkpoint when `--n-draws > 1`.
//! 2. Multi-origin `--origins SPEC` runs a single checkpointed particle-filter
//!    pass per unique parameter draw across all requested origins and produces
//!    BYTE-FOR-BYTE identical forecast artifacts (`forecast/<stream>.tsv`,
//!    `forecast-samples.tsv`, `forecast.json`, and stored prediction IDs) to
//!    standalone `--origin T` runs, for both fixed-point (`PlugIn`) and
//!    posterior (`Posterior`) fits, while remaining 100% compatible with
//!    `camdl score`.
//! 3. Flag combination refusals (`--origin` + `--origins`, `--origins` without
//!    `--horizon`, `--origins` with `--label`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let p = Path::new(&manifest).join("../../target/release/camdl");
    assert!(p.exists(), "release camdl binary missing: {}", p.display());
    p
}

fn camdlc_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let p = Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe");
    assert!(p.exists(), "camdlc.exe missing: {}", p.display());
    p
}

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn tempdir(tag: &str) -> Tmp {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir()
        .join(format!("camdl_rolling_predict_{tag}_{}_{ns}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

fn isolated_store() -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "camdl-store-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

fn run_camdl(args: &[&str]) -> Output {
    Command::new(camdl_bin())
        .env("CAMDL_STORE", isolated_store())
        .args(args)
        .env("CAMDL_NO_UPDATE_CHECK", "1")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .output()
        .expect("spawn camdl")
}

fn assert_ok(out: &Output, ctx: &str) {
    assert!(
        out.status.success(),
        "{ctx} failed (status {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

const SIR_MODEL: &str = r#"time_unit = 'days

compartments { S, I, R }

let N = S + I + R

parameters {
  beta  : rate  in [0.05, 1.5]
  gamma : rate  in [0.02, 0.5]
}

transitions {
  infection : S --> I @ beta * S * I / N
  recovery  : I --> R @ gamma * I
}

init {
  S = 990
  I = 10
  R = 0
}

simulate {
  from = 0 'days
  to   = 50 'days
  dt   = 1 'days
}

observations {
  daily_cases {
    columns       { time : time, daily_cases : count }
    covers        = closing_at(time, 1 'days)
    projected     = incidence(infection)
    emit_schedule = every 1 'days
    daily_cases   ~ poisson(rate = projected + 0.1)
  }
}
"#;

fn setup_fixture(tag: &str) -> (Tmp, PathBuf, PathBuf, PathBuf) {
    let tmp = tempdir(tag);
    let dsl = tmp.0.join("sir.camdl");
    let ir = tmp.0.join("sir.ir.json");
    std::fs::write(&dsl, SIR_MODEL).unwrap();
    let comp = Command::new(camdlc_bin())
        .arg(&dsl)
        .arg("-o")
        .arg(&ir)
        .output()
        .expect("spawn camdlc");
    assert_ok(&comp, "compile sir.camdl");

    let params = tmp.0.join("point.toml");
    std::fs::write(&params, "beta = 0.35\ngamma = 0.12\n").unwrap();

    // Synthesize 45 days of observations deterministically.
    let raw_obs = tmp.0.join("raw_obs.tsv");
    let sim = run_camdl(&[
        "simulate",
        ir.to_str().unwrap(),
        "--params",
        params.to_str().unwrap(),
        "--seed",
        "13",
        "--obs-only",
        raw_obs.to_str().unwrap(),
    ]);
    assert_ok(&sim, "simulate obs");

    let raw = std::fs::read_to_string(&raw_obs).unwrap();
    let mut lines = raw.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    let t_col = header.iter().position(|&c| c == "time").unwrap();
    let y_col = header.iter().position(|&c| c == "daily_cases").unwrap();
    let mut data_tsv = String::from("time\tdaily_cases\n");
    for line in lines {
        let cols: Vec<&str> = line.split('\t').collect();
        let t: f64 = cols[t_col].parse().unwrap();
        if (1.0..=45.0).contains(&t) {
            data_tsv.push_str(&format!("{}\t{}\n", cols[t_col], cols[y_col]));
        }
    }
    let data = tmp.0.join("daily_cases.tsv");
    std::fs::write(&data, data_tsv).unwrap();

    (tmp, ir, params, data)
}

#[test]
fn fixed_point_forecast_defaults_to_one_draw_and_fans_out_single_filter() {
    let (tmp, ir, params, data) = setup_fixture("fp_default");
    let store = tmp.0.join("store");
    let data_arg = format!("daily_cases={}", data.display());

    // 1. Omitting `--n-draws` on a fixed-point filtered forecast defaults to 1
    //    draw (running 1 filter of 32 particles, NOT 200 copies).
    let out1_dir = tmp.0.join("out_default");
    let out = run_camdl(&[
        "predict",
        ir.to_str().unwrap(),
        "--params",
        params.to_str().unwrap(),
        "--data",
        &data_arg,
        "--origin",
        "28",
        "--horizon",
        "7 days",
        "--particles",
        "32",
        "--seed",
        "7",
        "--label",
        "fp1",
        "--store",
        store.to_str().unwrap(),
        "-o",
        out1_dir.to_str().unwrap(),
    ]);
    assert_ok(&out, "fixed-point default n-draws predict");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out1_dir.join("forecast.json")).unwrap())
            .unwrap();
    assert_eq!(
        doc["n_draws"],
        serde_json::json!(1),
        "fixed-point filtered forecast must default to n_draws = 1, got: {doc:#}"
    );
    assert_eq!(doc["particles"]["n"], serde_json::json!(32));

    // `camdl score` must recompute and score it cleanly.
    let sc = run_camdl(&[
        "score",
        "@fp1",
        "--data",
        &data_arg,
        "--store",
        store.to_str().unwrap(),
    ]);
    assert_ok(&sc, "score @fp1");

    // 2. Explicit `--n-draws 4` fans out from 1 filtered checkpoint and scores cleanly.
    let out4_dir = tmp.0.join("out_4");
    let out = run_camdl(&[
        "predict",
        ir.to_str().unwrap(),
        "--params",
        params.to_str().unwrap(),
        "--data",
        &data_arg,
        "--origin",
        "28",
        "--horizon",
        "7 days",
        "--n-draws",
        "4",
        "--particles",
        "32",
        "--seed",
        "7",
        "--label",
        "fp4",
        "--store",
        store.to_str().unwrap(),
        "-o",
        out4_dir.to_str().unwrap(),
    ]);
    assert_ok(&out, "fixed-point n-draws=4 predict");
    let doc4: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out4_dir.join("forecast.json")).unwrap())
            .unwrap();
    assert_eq!(doc4["n_draws"], serde_json::json!(4));
    assert_eq!(doc4["particles"]["n"], serde_json::json!(32));

    let sc4 = run_camdl(&[
        "score",
        "@fp4",
        "--data",
        &data_arg,
        "--store",
        store.to_str().unwrap(),
    ]);
    assert_ok(&sc4, "score @fp4");
}

#[test]
fn rolling_origins_is_bit_identical_to_standalone_single_origins_and_scoreable() {
    let (tmp, ir, params, data) = setup_fixture("rolling_fp");
    let data_arg = format!("daily_cases={}", data.display());

    // Test both default (n_draws = 1) and explicit fan-out (n_draws = 3).
    for (tag, extra_draws) in [("d1", &[][..]), ("d3", &["--n-draws", "3"][..])] {
        let store_single = tmp.0.join(format!("store_single_{tag}"));
        let store_rolling = tmp.0.join(format!("store_rolling_{tag}"));
        let rolling_out = tmp.0.join(format!("rolling_out_{tag}"));

        // Standalone single-origin predictions for origins 21, 28, 35.
        let mut single_dirs = Vec::new();
        for orig in ["21", "28", "35"] {
            let dir = tmp.0.join(format!("single_{tag}_{orig}"));
            let mut args = vec![
                "predict",
                ir.to_str().unwrap(),
                "--params",
                params.to_str().unwrap(),
                "--data",
                &data_arg,
                "--origin",
                orig,
                "--horizon",
                "7 days",
                "--particles",
                "32",
                "--seed",
                "19",
                "--store",
                store_single.to_str().unwrap(),
                "-o",
                dir.to_str().unwrap(),
            ];
            args.extend_from_slice(extra_draws);
            let out = run_camdl(&args);
            assert_ok(&out, &format!("standalone origin {orig} ({tag})"));
            single_dirs.push((orig, dir));
        }

        // Single-pass rolling forecast using `--origins 21..35:7`.
        let mut r_args = vec![
            "predict",
            ir.to_str().unwrap(),
            "--params",
            params.to_str().unwrap(),
            "--data",
            &data_arg,
            "--origins",
            "21..35:7",
            "--horizon",
            "7 days",
            "--particles",
            "32",
            "--seed",
            "19",
            "--store",
            store_rolling.to_str().unwrap(),
            "-o",
            rolling_out.to_str().unwrap(),
        ];
        r_args.extend_from_slice(extra_draws);
        let r_out = run_camdl(&r_args);
        assert_ok(&r_out, &format!("rolling --origins 21..35:7 ({tag})"));
        let stderr = String::from_utf8_lossy(&r_out.stderr);
        assert!(
            stderr.contains("rolling forecast completed for 3 origins (21..35) from 1 filter pass(es)"),
            "expected single filter pass message, got stderr:\n{stderr}"
        );

        // Check `origins.tsv` index table and verify byte-for-byte identity at
        // every single origin!
        let index = std::fs::read_to_string(rolling_out.join("origins.tsv")).unwrap();
        let index_lines: Vec<&str> = index.lines().collect();
        assert_eq!(index_lines.len(), 4, "header + 3 origins:\n{index}");

        for (i, (orig, single_dir)) in single_dirs.iter().enumerate() {
            let roll_dir = rolling_out.join(format!("origin_{orig}"));
            for rel in ["forecast/daily_cases.tsv", "forecast-samples.tsv", "forecast.json"] {
                let want = std::fs::read(single_dir.join(rel)).unwrap();
                let got = std::fs::read(roll_dir.join(rel)).unwrap();
                assert_eq!(
                    got, want,
                    "{tag} origin {orig} {rel} differs between rolling and standalone!"
                );
            }
            // Score the stored prediction produced by `--origins` via its ID prefix.
            let row_cols: Vec<&str> = index_lines[i + 1].split('\t').collect();
            let pred_id = &row_cols[2][..12];
            let sc = run_camdl(&[
                "score",
                pred_id,
                "--data",
                &data_arg,
                "--store",
                store_rolling.to_str().unwrap(),
            ]);
            assert_ok(&sc, &format!("score rolling prediction {orig} ({tag})"));
        }
    }
}

#[test]
fn rolling_origins_refuses_invalid_combinations() {
    let (tmp, ir, params, data) = setup_fixture("rolling_err");
    let store = tmp.0.join("store");
    let data_arg = format!("daily_cases={}", data.display());

    // 1. --origin and --origins together
    let out = run_camdl(&[
        "predict",
        ir.to_str().unwrap(),
        "--params",
        params.to_str().unwrap(),
        "--data",
        &data_arg,
        "--origin",
        "21",
        "--origins",
        "21,28",
        "--horizon",
        "7 days",
        "--store",
        store.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cannot be used together"));

    // 2. --origins without --horizon
    let out = run_camdl(&[
        "predict",
        ir.to_str().unwrap(),
        "--params",
        params.to_str().unwrap(),
        "--data",
        &data_arg,
        "--origins",
        "21,28",
        "--store",
        store.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--horizon"));

    // 3. --origins with --label
    let out = run_camdl(&[
        "predict",
        ir.to_str().unwrap(),
        "--params",
        params.to_str().unwrap(),
        "--data",
        &data_arg,
        "--origins",
        "21,28",
        "--horizon",
        "7 days",
        "--label",
        "nope",
        "--store",
        store.to_str().unwrap(),
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--label"));
}

#[test]
fn rolling_origins_on_posterior_fit_is_bit_identical_to_standalone() {
    let (tmp, ir, _params, data) = setup_fixture("rolling_post");
    let store = tmp.0.join("store");

    // Fit a small PMMH run with training rows through day 20 (`holdout_after = 20`).
    let fit_toml = tmp.0.join("fit_pmmh.toml");
    std::fs::write(
        &fit_toml,
        format!(
            r#"[model]
camdl = "{}"

[data]
holdout_after = 20

[data.observations]
daily_cases = "{}"

[fixed]

[estimate]
beta  = {{ start = 0.35, bounds = [0.1, 1.0], prior = {{ flat = {{}} }} }}
gamma = {{ start = 0.12, bounds = [0.05, 0.4], prior = {{ flat = {{}} }} }}

[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
iterations = 20
burn_in = 10
particles = 24
starts = "single"
"#,
            ir.display(),
            data.display()
        ),
    )
    .unwrap();
    let fit_out = run_camdl(&[
        "fit",
        "run",
        fit_toml.to_str().unwrap(),
        "--label",
        "post",
        "--progress",
        "none",
        "--store",
        store.to_str().unwrap(),
    ]);
    assert_ok(&fit_out, "fit PMMH");

    let data_arg = format!("daily_cases={}", data.display());
    // Standalone single-origin forecasts at origins 24, 28, 32.
    let mut single_dirs = Vec::new();
    for orig in ["24", "28", "32"] {
        let dir = tmp.0.join(format!("post_single_{orig}"));
        let out = run_camdl(&[
            "predict",
            "@post",
            "--data",
            &data_arg,
            "--origin",
            orig,
            "--horizon",
            "4 days",
            "--n-draws",
            "4",
            "--particles",
            "16",
            "--seed",
            "5",
            "--store",
            store.to_str().unwrap(),
            "-o",
            dir.to_str().unwrap(),
        ]);
        assert_ok(&out, &format!("posterior standalone origin {orig}"));
        single_dirs.push((orig, dir));
    }

    // Rolling forecast on a fresh copy of the fit? Use `--force` so it actually
    // recomputes through `run_rolling_checkpoints` rather than reusing the
    // standalone predictions!
    let rolling_out = tmp.0.join("post_rolling");
    let r_out = run_camdl(&[
        "predict",
        "@post",
        "--data",
        &data_arg,
        "--origins",
        "24,28,32",
        "--horizon",
        "4 days",
        "--n-draws",
        "4",
        "--particles",
        "16",
        "--seed",
        "5",
        "--force",
        "--store",
        store.to_str().unwrap(),
        "-o",
        rolling_out.to_str().unwrap(),
    ]);
    assert_ok(&r_out, "posterior rolling --origins 24,28,32");
    let stderr = String::from_utf8_lossy(&r_out.stderr);
    assert!(
        stderr.contains("rolling forecast completed for 3 origins (24..32) from 2 filter pass(es)"),
        "expected 2 filter passes (1 per posterior draw, not 6), got stderr:\n{stderr}"
    );

    for (orig, single_dir) in &single_dirs {
        let roll_dir = rolling_out.join(format!("origin_{orig}"));
        for rel in ["forecast/daily_cases.tsv", "forecast-samples.tsv", "forecast.json"] {
            let want = std::fs::read(single_dir.join(rel)).unwrap();
            let got = std::fs::read(roll_dir.join(rel)).unwrap();
            assert_eq!(
                got, want,
                "posterior origin {orig} {rel} differs between rolling and standalone!"
            );
        }
    }
}

/// gh#1460: `camdl score --from-manifest` scores every prediction in a
/// multi-origin `--origins` manifest in one invocation, writes a single score
/// manifest, and under `-o DIR` writes combined stacked TSVs (with a leading
/// `prediction` column) plus `scores.tsv`. Output columns depend on the
/// `--from-manifest` command form, NOT on how many predictions are listed:
/// an N = 1 `--origins` manifest writes the exact same columns as N = 3.
#[test]
fn score_from_manifest_supports_multi_origin_and_single_origin_origins_manifests() {
    let (tmp, ir, params, data) = setup_fixture("score_multi_manifest");
    let store = tmp.0.join("store");
    let data_arg = format!("daily_cases={}", data.display());

    // 1. Multi-origin (N = 3) rolling predict + score --from-manifest -o + --manifest.
    let pred_m3 = tmp.0.join("pred_m3.json");
    let out = run_camdl(&[
        "predict",
        ir.to_str().unwrap(),
        "--params",
        params.to_str().unwrap(),
        "--data",
        &data_arg,
        "--origins",
        "21,28,35",
        "--horizon",
        "7 days",
        "--particles",
        "24",
        "--seed",
        "19",
        "--store",
        store.to_str().unwrap(),
        "--manifest",
        pred_m3.to_str().unwrap(),
    ]);
    assert_ok(&out, "predict --origins 21,28,35 --manifest");

    // `--label` with multi-origin `--from-manifest` must be refused.
    let bad_label = run_camdl(&[
        "score",
        "--from-manifest",
        pred_m3.to_str().unwrap(),
        "--data",
        &data_arg,
        "--label",
        "nope",
        "--store",
        store.to_str().unwrap(),
    ]);
    assert!(
        !bad_label.status.success(),
        "score --from-manifest with N>1 and --label must fail"
    );

    let score_m3 = tmp.0.join("score_m3.json");
    let out_dir3 = tmp.0.join("scored_3");
    let sc3 = run_camdl(&[
        "score",
        "--from-manifest",
        pred_m3.to_str().unwrap(),
        "--data",
        &data_arg,
        "--store",
        store.to_str().unwrap(),
        "--manifest",
        score_m3.to_str().unwrap(),
        "-o",
        out_dir3.to_str().unwrap(),
    ]);
    assert_ok(&sc3, "score --from-manifest (N=3)");

    // Score manifest lists 3 score results.
    let sm3: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&score_m3).unwrap()).unwrap();
    let score_entries: Vec<&serde_json::Value> = sm3["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == "score")
        .collect();
    assert_eq!(score_entries.len(), 3, "score manifest must list 3 score entries");

    // Combined TSVs and scores.tsv index exist and contain all 3 origins.
    let st3 = std::fs::read_to_string(out_dir3.join("scored_targets.tsv")).unwrap();
    let hdr3: Vec<&str> = st3.lines().next().unwrap().split('\t').collect();
    assert_eq!(hdr3[0], "prediction", "leading column must be `prediction`: {hdr3:?}");
    let orig_col = hdr3.iter().position(|&c| c == "origin").expect("origin column");
    let origins_seen: std::collections::BTreeSet<&str> = st3
        .lines()
        .skip(1)
        .map(|l| l.split('\t').nth(orig_col).unwrap())
        .collect();
    assert_eq!(
        origins_seen,
        std::collections::BTreeSet::from(["21", "28", "35"]),
        "stacked scored_targets.tsv must contain all 3 origins"
    );
    assert_eq!(st3.lines().count(), 1 + 3 * 7, "header + 3 origins x 7 daily targets");

    let idx3 = std::fs::read_to_string(out_dir3.join("scores.tsv")).unwrap();
    assert_eq!(
        idx3.lines().next().unwrap(),
        "origin\torigin_date\tprediction_id\tscore_id\tfolder"
    );
    assert_eq!(idx3.lines().count(), 4, "scores.tsv header + 3 origins");

    // 2. Single-origin (N = 1) `--origins 21` manifest must produce IDENTICAL
    //    column headers across every exported table (including `prediction`).
    let pred_m1 = tmp.0.join("pred_m1.json");
    let out1 = run_camdl(&[
        "predict",
        ir.to_str().unwrap(),
        "--params",
        params.to_str().unwrap(),
        "--data",
        &data_arg,
        "--origins",
        "21",
        "--horizon",
        "7 days",
        "--particles",
        "24",
        "--seed",
        "19",
        "--store",
        store.to_str().unwrap(),
        "--manifest",
        pred_m1.to_str().unwrap(),
    ]);
    assert_ok(&out1, "predict --origins 21 --manifest");

    let out_dir1 = tmp.0.join("scored_1");
    let sc1 = run_camdl(&[
        "score",
        "--from-manifest",
        pred_m1.to_str().unwrap(),
        "--data",
        &data_arg,
        "--store",
        store.to_str().unwrap(),
        "-o",
        out_dir1.to_str().unwrap(),
    ]);
    assert_ok(&sc1, "score --from-manifest (N=1 from --origins)");

    for table in [
        "scored_targets.tsv",
        "summary_targets.tsv",
        "joint_targets.tsv",
        "joint_summary_targets.tsv",
        "scores.tsv",
    ] {
        let t1 = std::fs::read_to_string(out_dir1.join(table))
            .unwrap_or_else(|e| panic!("missing {table} in N=1 export: {e}"));
        let t3 = std::fs::read_to_string(out_dir3.join(table))
            .unwrap_or_else(|e| panic!("missing {table} in N=3 export: {e}"));
        assert_eq!(
            t1.lines().next().unwrap(),
            t3.lines().next().unwrap(),
            "{table}: N=1 from --origins manifest must have identical columns to N=3"
        );
    }
    let st1 = std::fs::read_to_string(out_dir1.join("scored_targets.tsv")).unwrap();
    assert_eq!(st1.lines().count(), 1 + 7, "N=1 header + 7 daily targets");
}
