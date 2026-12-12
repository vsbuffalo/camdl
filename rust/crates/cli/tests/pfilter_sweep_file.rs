//! `camdl pfilter --sweep-file FILE` scores every row of a design file and
//! writes one row per design point (`docs/camdl-run-spec.md`, "Scoring a
//! design"). Each point is scored exactly as the single call at its values
//! would score it, on the same seeds, and stored on the run store as that
//! call's `Pfilter` result, so a row equals the single call, a stored point
//! is reused, and the table, rendered from the stored points, does not depend
//! on the thread schedule. A point at which the filter fails is a stored
//! result too; a point that does not complete for a reason a rerun could
//! change is not.
//!
//! End-to-end via the release `camdl` binary, with `camdlc.exe` on PATH.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../target/release/camdl")
}

fn camdlc_exe() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe")
}

/// A two-parameter SIR. `gamma` reaches 60 so that a design can hold a point
/// at which every particle's `I` is 0 by the end of the series.
const MODEL: &str = r#"time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate in [0.05, 5.0]
  gamma : rate in [0.01, 60.0]
}
let N = S + I + R
transitions {
  infection : S --> I @ beta * S * I / N
  recovery  : I --> R @ gamma * I
}
observations {
  cases {
    columns       { time : time, cases : count }
    projected     = I
    emit_schedule = every 2 'days
    cases ~ poisson(rate = projected)
  }
}
init { S = 990  I = 10 }
simulate { from = 0 'days  to = 10 'days }
scenarios {
  slow_recovery { set = { gamma = 0.5 } }
}
"#;

const DATA: &str = "time\tcases\n2\t3\n4\t1\n6\t0\n8\t0\n10\t0\n";

/// `beta` is estimated and `gamma` is set by `[fixed]`.
const FIT: &str = r#"[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
beta = { bounds = [0.1, 3.0], start = 0.8 }

[fixed]
gamma = 1.5

[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 1
particles = 200
iterations = 2
cooling = 0.9
"#;

/// Three design points, none of which collapses.
const DESIGN: &str = "beta\tgamma\n0.8\t1.5\n1.0\t1.2\n0.6\t1.8\n";

fn fixture(dir: &Path) {
    assert!(camdl_bin().exists(), "release camdl binary missing — run `make build-rust`");
    assert!(camdlc_exe().exists(), "camdlc.exe missing — run `make build-ocaml`");
    std::fs::write(dir.join("model.camdl"), MODEL).unwrap();
    std::fs::write(dir.join("cases.tsv"), DATA).unwrap();
    std::fs::write(dir.join("fit.toml"), FIT).unwrap();
    std::fs::write(dir.join("design.tsv"), DESIGN).unwrap();
    let shim = dir.join("bin");
    std::fs::create_dir_all(&shim).unwrap();
    // `pfilter` compiles the `.camdl` with the `camdlc` first on PATH.
    std::os::unix::fs::symlink(camdlc_exe(), shim.join("camdlc")).unwrap();
}

/// `camdl pfilter model.camdl ARGS` in `dir`, storing under `dir/store`.
fn pfilter(dir: &Path, args: &[&str]) -> Output {
    let path = std::env::var("PATH").unwrap_or_default();
    Command::new(camdl_bin())
        .env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_STORE", dir.join("store"))
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .current_dir(dir)
        .arg("pfilter")
        .arg("model.camdl")
        .args(args)
        .output()
        .unwrap()
}

/// The text without ANSI escape sequences (the status lines are coloured).
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for n in chars.by_ref() {
                if n.is_ascii_alphabetic() { break; }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn stderr(out: &Output) -> String {
    strip_ansi(&String::from_utf8_lossy(&out.stderr))
}

/// One row of the design table, by column name.
type Row = std::collections::BTreeMap<String, String>;

fn table(text: &str) -> Vec<Row> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().expect("a header").split('\t').collect();
    lines
        .map(|l| {
            let cells: Vec<&str> = l.split('\t').collect();
            assert_eq!(cells.len(), header.len(), "row {l:?} against header {header:?}");
            header.iter().zip(cells).map(|(h, c)| (h.to_string(), c.to_string())).collect()
        })
        .collect()
}

/// The design run `ARGS --sweep-file design.tsv -o landscape.tsv` in `dir`,
/// which must succeed, and its table.
fn design(dir: &Path, args: &[&str]) -> (Vec<Row>, String) {
    let mut all = vec!["--sweep-file", "design.tsv", "-o", "landscape.tsv"];
    all.extend_from_slice(args);
    let out = pfilter(dir, &all);
    let err = stderr(&out);
    assert!(out.status.success(), "design run failed:\n{err}");
    let text = std::fs::read_to_string(dir.join("landscape.tsv")).unwrap();
    (table(&text), err)
}

/// What the single call stored: its `run_id`, and the summary fields of its
/// `loglik.toml`, as written.
struct Single {
    run_id: String,
    loglik: String,
    loglik_se: Option<String>,
    replicate_loglik_sd: Option<String>,
    replicate_ess: Option<String>,
    replicates_tsv: Option<String>,
}

fn single(dir: &Path, args: &[&str]) -> Single {
    let out = pfilter(dir, args);
    let err = stderr(&out);
    assert!(out.status.success(), "single call failed:\n{err}");
    let run_id = err.lines()
        .find_map(|l| l.trim_start().strip_prefix("camdl cat "))
        .unwrap_or_else(|| panic!("no `camdl cat` hint:\n{err}"))
        .trim().to_string();
    let leaf = err.lines()
        .find_map(|l| l.trim_start().strip_prefix("stored "))
        .unwrap_or_else(|| panic!("no `stored` line:\n{err}"))
        .trim().to_string();
    let toml = std::fs::read_to_string(dir.join(&leaf).join("loglik.toml")).unwrap();
    let field = |k: &str| toml.lines().find_map(|l| l.strip_prefix(k)).map(str::to_string);
    let replicates_tsv = std::fs::read_to_string(dir.join(&leaf).join("replicates.tsv")).ok();
    Single {
        run_id,
        loglik: field("loglik = ").expect("loglik"),
        loglik_se: field("loglik_se = "),
        replicate_loglik_sd: field("replicate_loglik_sd = "),
        replicate_ess: field("replicate_ess = "),
        replicates_tsv,
    }
}

const COMMON: [&str; 5] = ["--fit", "fit.toml", "--particles", "200", "--seed"];

/// Every row's `loglik`, `loglik_se`, `replicate_loglik_sd`, `replicate_ess`
/// and `run_id` equal the single call at that row's values, for one replicate
/// and for three, and multi-replicate `loglik` matches log-mean-exp of the
/// individual replicates (not their arithmetic mean).
#[test]
fn each_row_equals_the_single_call_at_its_values() {
    for replicates in ["1", "3"] {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path());
        let mut args: Vec<&str> = COMMON.to_vec();
        args.extend(["1", "--replicates", replicates]);
        let (rows, _) = design(dir.path(), &args);
        assert_eq!(rows.len(), 3);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["point_id"], i.to_string());
            let beta = format!("beta={}", row["sweep:beta"]);
            let gamma = format!("gamma={}", row["sweep:gamma"]);
            // A store of its own, so the call computes and stores rather than
            // finding the design's leaf.
            let own = tempfile::tempdir().unwrap();
            fixture(own.path());
            let mut one = args.clone();
            one.extend(["--param", &beta, "--param", &gamma]);
            let s = single(own.path(), &one);
            let design_ll: f64 = row["loglik"].parse().unwrap();
            let single_ll: f64 = s.loglik.parse().unwrap();
            assert!(design_ll.is_finite(), "point {i} must score finite: {design_ll}");
            assert_eq!(design_ll.to_bits(), single_ll.to_bits(),
                "point {i}: the design row and the single call must score the same number");
            assert_eq!(row["run_id"], s.run_id, "point {i}: one stored leaf");
            match replicates {
                "1" => {
                    assert_eq!(row["loglik_se"], "", "no SE for one replicate");
                    assert_eq!(row["replicate_loglik_sd"], "", "no spread for one replicate");
                    assert_eq!(row["replicate_ess"], "", "no replicate ESS for one replicate");
                }
                _ => {
                    assert_eq!(
                        row["loglik_se"].parse::<f64>().unwrap().to_bits(),
                        s.loglik_se.as_deref().expect("an SE").parse::<f64>().unwrap().to_bits(),
                        "point {i}: jackknife SE");
                    assert_eq!(
                        row["replicate_loglik_sd"].parse::<f64>().unwrap().to_bits(),
                        s.replicate_loglik_sd.as_deref().expect("a spread").parse::<f64>().unwrap().to_bits(),
                        "point {i}: sample SD over replicates");
                    assert_eq!(
                        row["replicate_ess"].parse::<f64>().unwrap().to_bits(),
                        s.replicate_ess.as_deref().expect("an ESS").parse::<f64>().unwrap().to_bits(),
                        "point {i}: Kish replicate ESS");
                    // Cross-check against replicates.tsv using log-mean-exp directly.
                    let rep_rows = table(s.replicates_tsv.as_deref().expect("replicates.tsv"));
                    assert_eq!(rep_rows.len(), 3);
                    assert!(rep_rows.iter().all(|r| r["status"] == "ok"));
                    let rep_lls: Vec<f64> = rep_rows.iter().map(|r| r["loglik"].parse::<f64>().unwrap()).collect();
                    let (want_lme, want_se) = numerics::logmeanexp_with_se(&rep_lls);
                    assert_eq!(design_ll.to_bits(), want_lme.to_bits(), "loglik must be log-mean-exp");
                    assert_eq!(row["loglik_se"].parse::<f64>().unwrap().to_bits(), want_se.to_bits());
                    assert_eq!(
                        row["replicate_ess"].parse::<f64>().unwrap().to_bits(),
                        numerics::replicate_ess(&rep_lls).to_bits()
                    );
                }
            }
            assert_eq!(row["n_collapsed"], "0");
            assert_eq!(row["n_failed"], "0");
            assert_eq!(row["failure"], "");
        }
    }
}

/// A design run again finds every point stored; a design whose first
/// row was scored by a single call computes only the other rows.
#[test]
fn stored_points_are_reused() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    let mut args: Vec<&str> = COMMON.to_vec();
    args.push("1");
    let (first, err) = design(dir.path(), &args);
    assert_eq!(err.matches("stored point ").count(), 3, "{err}");
    let (again, err) = design(dir.path(), &args);
    assert_eq!(err.matches("cached point ").count(), 3, "every point is found stored:\n{err}");
    assert_eq!(err.matches("stored point ").count(), 0, "{err}");
    assert_eq!(first, again, "the rerun's table is the first run's");

    let fresh = tempfile::tempdir().unwrap();
    fixture(fresh.path());
    let mut one = args.clone();
    one.extend(["--param", "beta=0.8", "--param", "gamma=1.5"]);
    single(fresh.path(), &one);
    let (rows, err) = design(fresh.path(), &args);
    assert_eq!(err.matches("cached point 0 ").count(), 1, "point 0 was stored by the single call:\n{err}");
    assert_eq!(err.matches("stored point ").count(), 2, "only points 1 and 2 are computed:\n{err}");
    assert_eq!(rows, first);
}

/// The table does not depend on the thread schedule.
#[test]
fn the_table_is_byte_identical_across_thread_counts() {
    let mut tables = Vec::new();
    for parallel in ["1", "4"] {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path());
        let mut args: Vec<&str> = COMMON.to_vec();
        args.extend(["1", "--replicates", "2", "--parallel", parallel]);
        design(dir.path(), &args);
        tables.push(std::fs::read(dir.path().join("landscape.tsv")).unwrap());
    }
    assert_eq!(tables[0], tables[1], "--parallel 1 and --parallel 4 must write the same bytes");
}

/// The design run of `design` on observations `cases`, two replicates per
/// point: the exit status, the table (when one was written) and stderr.
fn failing(cases: &str, design: &str) -> (Option<i32>, Vec<Row>, String) {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    std::fs::write(dir.path().join("cases.tsv"), cases).unwrap();
    std::fs::write(dir.path().join("design.tsv"), design).unwrap();
    let mut args = vec!["--sweep-file", "design.tsv", "-o", "landscape.tsv"];
    args.extend(COMMON);
    args.extend(["1", "--replicates", "2"]);
    let out = pfilter(dir.path(), &args);
    let rows = std::fs::read_to_string(dir.path().join("landscape.tsv"))
        .map(|t| table(&t))
        .unwrap_or_default();
    (out.status.code(), rows, stderr(&out))
}

/// Point 1 collapsed in every replicate (genuine zero likelihood) while points
/// 0 and 2 were scored.
fn assert_point_1_collapsed(rows: &[Row], err: &str, cause: &str) {
    assert_eq!(rows.len(), 3, "{err}");
    let row = &rows[1];
    assert_eq!(row["loglik"], "-inf", "{err}");
    assert_eq!(row["loglik_se"], "", "no SE when all replicates collapsed");
    assert_eq!(row["replicate_loglik_sd"], "", "no spread when all replicates collapsed");
    assert_eq!(row["replicate_ess"], "", "no ESS when all replicates collapsed");
    assert_eq!(row["n_collapsed"], "2");
    assert_eq!(row["n_failed"], "0");
    assert_eq!(row["run_id"].len(), 64, "a collapsed point is stored: {row:?}");
    assert!(row["failure"].contains(cause), "the failure names its cause: {:?}", row["failure"]);
    assert!(!row["failure"].starts_with("error: "), "{:?}", row["failure"]);
    for i in [0, 2] {
        assert!(rows[i]["loglik"].parse::<f64>().unwrap().is_finite(), "point {i} is scored");
        assert!(rows[i]["loglik_se"].parse::<f64>().unwrap().is_finite());
        assert!(rows[i]["replicate_loglik_sd"].parse::<f64>().unwrap().is_finite());
        assert!(rows[i]["replicate_ess"].parse::<f64>().unwrap().is_finite());
        assert_eq!(rows[i]["n_collapsed"], "0");
        assert_eq!(rows[i]["n_failed"], "0");
        assert_eq!(rows[i]["failure"], "");
        assert_eq!(rows[i]["run_id"].len(), 64);
    }
    assert!(err.contains("1 of 3 design points collapsed in every replicate"), "{err}");
}

/// Point 1 failed computationally in every replicate while points 0 and 2 were
/// scored. Combined `loglik` is withheld (empty cell), not `-inf`.
fn assert_point_1_failed(rows: &[Row], err: &str, cause: &str) {
    assert_eq!(rows.len(), 3, "{err}");
    let row = &rows[1];
    assert_eq!(row["loglik"], "", "computational failure withholds combined loglik: {row:?}");
    assert_eq!(row["loglik_se"], "", "no SE over failed replicates");
    assert_eq!(row["replicate_loglik_sd"], "", "no spread over failed replicates");
    assert_eq!(row["replicate_ess"], "", "no ESS over failed replicates");
    assert_eq!(row["n_collapsed"], "0");
    assert_eq!(row["n_failed"], "2");
    assert_eq!(row["run_id"].len(), 64, "a failed point is stored: {row:?}");
    assert!(row["failure"].contains(cause), "the failure names its cause: {:?}", row["failure"]);
    assert!(!row["failure"].starts_with("error: "), "{:?}", row["failure"]);
    for i in [0, 2] {
        assert!(rows[i]["loglik"].parse::<f64>().unwrap().is_finite(), "point {i} is scored");
        assert!(rows[i]["loglik_se"].parse::<f64>().unwrap().is_finite());
        assert!(rows[i]["replicate_loglik_sd"].parse::<f64>().unwrap().is_finite());
        assert!(rows[i]["replicate_ess"].parse::<f64>().unwrap().is_finite());
        assert_eq!(rows[i]["n_collapsed"], "0");
        assert_eq!(rows[i]["n_failed"], "0");
        assert_eq!(rows[i]["failure"], "");
        assert_eq!(rows[i]["run_id"].len(), 64);
    }
    assert!(err.contains("1 of 3 design points failed computationally"), "{err}");
}

/// Genuine zero likelihood: every replicate scores `-inf`. At `gamma = 50`
/// every particle's `I` is 0 by the last observation, of 2 cases, which a
/// Poisson with rate 0 scores `-inf` (`ObservedOutsideSupport`). This is
/// counted in `n_collapsed`, NOT `n_failed`, and `loglik = -inf`.
#[test]
fn a_point_that_scores_minus_inf_is_a_row() {
    let (code, rows, err) = failing(
        "time\tcases\n2\t3\n4\t1\n6\t0\n8\t0\n10\t2\n",
        "beta\tgamma\n1.0\t1.0\n0.1\t50\n1.1\t1.0\n",
    );
    assert_eq!(code, Some(0), "{err}");
    assert_point_1_collapsed(&rows, &err, "the log-likelihood is -inf at these parameters");
}

/// Computational failure: the filter stops early with `PFDegenerate { EssCollapsed }`.
/// Counted in `n_failed` (not `n_collapsed`), with combined `loglik` withheld.
#[test]
fn a_point_where_the_filter_stops_with_an_error_is_a_row() {
    let cases = "time\tcases\n6\t8\n8\t9\n10\t8\n";
    let (code, rows, err) = failing(cases, "beta\tgamma\n1.0\t1.0\n0.1\t50\n1.2\t1.0\n");
    assert_eq!(code, Some(0), "{err}");
    assert_point_1_failed(&rows, &err, "EssCollapsed");
    // The message depends only on the point, so the table does too.
    let (_, again, _) = failing(cases, "beta\tgamma\n1.0\t1.0\n0.1\t50\n1.2\t1.0\n");
    assert_eq!(rows, again, "a rerun writes the same table");

    // Every point failed: the table is written and the run fails.
    let (code, rows, err) = failing(cases, "beta\tgamma\n0.1\t50\n0.12\t45\n");
    assert_eq!(code, Some(3), "every point failed:\n{err}");
    assert_eq!(rows.len(), 2, "the table is still written");
    assert!(rows.iter().all(|r| r["loglik"].is_empty() && r["run_id"].len() == 64 && r["n_failed"] == "2" && r["n_collapsed"] == "0"));
    assert!(err.contains("every one of the 2 design points failed computationally"), "{err}");
}

/// The refusals beside `--sweep-file`.
#[test]
fn what_is_refused_beside_a_design() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    let refused = |extra: &[&str], needle: &str| {
        let mut args = vec!["--sweep-file", "design.tsv", "--fit", "fit.toml", "--particles", "50"];
        args.extend_from_slice(extra);
        let out = pfilter(dir.path(), &args);
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(1), "{extra:?} must be refused:\n{err}");
        assert!(err.contains(needle), "{extra:?}: expected {needle:?} in:\n{err}");
        assert!(!dir.path().join("store").exists(), "{extra:?}: nothing may be scored");
    };
    refused(&["--param", "gamma=1.5"],
        "parameter `gamma` is both a column of --sweep-file design.tsv and pinned by `--param gamma=1.5`");
    refused(&["--scenario", "slow_recovery"],
        "--sweep-file design.tsv and --scenario slow_recovery: parameter `gamma` is controlled by both the sweep and scenario `slow_recovery`");
    for (flag, value) in [
        ("--trace", "trace.tsv"),
        ("--pf-health", "health.tsv"),
        ("--save-final-state", "final.tsv"),
        ("--save-paths", "paths.tsv"),
        ("--save-filtering", "filtering.tsv"),
        ("--save-filtered-streams", "streams.tsv"),
        ("--save-prequential", "preq"),
    ] {
        refused(&[flag, value], &format!("--sweep-file design.tsv cannot be combined with {flag}"));
        assert!(!dir.path().join(value).exists(), "{flag}: no file may be written");
    }
    // An `[estimate]` parameter the file has no column for has no value.
    std::fs::write(dir.path().join("design.tsv"), "gamma\n1.5\n1.2\n").unwrap();
    refused(&[], "parameter 'beta' has no value");
}

/// A design file's own `point_id` column names the rows of the table, in file
/// order.
#[test]
fn rows_are_written_under_the_files_point_ids() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    std::fs::write(
        dir.path().join("design.tsv"),
        "point_id\tbeta\tgamma\n4\t0.71\t1.43\n7\t1.12\t1.61\n9\t0.93\t1.27\n",
    ).unwrap();
    let mut args: Vec<&str> = COMMON.to_vec();
    args.push("1");
    let (rows, _) = design(dir.path(), &args);
    let ids: Vec<&str> = rows.iter().map(|r| r["point_id"].as_str()).collect();
    assert_eq!(ids, ["4", "7", "9"], "each row is written under its own id, in file order");
    assert_eq!(rows[2]["sweep:beta"], "0.93");
}

/// `camdl design lhs` writes a design over the fit's `[estimate]`
/// parameter, and `pfilter --sweep-file` scores it with the fit's `[fixed]`
/// value for the other. Every design point is a row, under the design's id and
/// at the design's value, and a scored row equals the single call there.
#[test]
fn a_design_from_design_lhs_is_scored() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    let path = std::env::var("PATH").unwrap_or_default();
    let out = Command::new(camdl_bin())
        .env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("PATH", format!("{}:{path}", dir.path().join("bin").display()))
        .current_dir(dir.path())
        .args(["design", "lhs", "model.camdl", "--fit", "fit.toml", "--n", "6", "--seed", "1",
               "-o", "design.tsv"])
        .output()
        .unwrap();
    assert!(out.status.success(), "design lhs failed:\n{}", stderr(&out));
    let lhs = table(&std::fs::read_to_string(dir.path().join("design.tsv")).unwrap());
    assert_eq!(lhs.len(), 6);
    assert!(lhs.iter().all(|r| r.len() == 2 && r.contains_key("beta")),
        "the design varies the one [estimate] parameter: {lhs:?}");

    let mut args: Vec<&str> = COMMON.to_vec();
    args.extend(["1", "--replicates", "2"]);
    let (rows, err) = design(dir.path(), &args);
    assert_eq!(rows.len(), 6, "{err}");
    for (row, point) in rows.iter().zip(&lhs) {
        assert_eq!(row["point_id"], point["point_id"]);
        assert_eq!(row["sweep:beta"], point["beta"], "the value scored is the design's");
        assert_eq!(row["run_id"].len(), 64, "every point is stored: {row:?}");
        if row["n_failed"] != "0" {
            assert!(!row["failure"].is_empty(), "{row:?}");
        }
    }
    let scored = rows.iter().find(|r| r["n_failed"] == "0").expect("a scored point");
    let own = tempfile::tempdir().unwrap();
    fixture(own.path());
    let beta = format!("beta={}", scored["sweep:beta"]);
    let mut one = args.clone();
    one.extend(["--param", &beta]);
    let s = single(own.path(), &one);
    assert_eq!(scored["loglik"].parse::<f64>().unwrap().to_bits(), s.loglik.parse::<f64>().unwrap().to_bits());
    assert_eq!(scored["run_id"], s.run_id);
}

/// Observations under which the filter collapses at `gamma = 50`: every
/// particle's `I` is 0 by the last observation, of 2 cases.
const COLLAPSE_CASES: &str = "time\tcases\n2\t3\n4\t1\n6\t0\n8\t0\n10\t2\n";

/// `camdl cat HANDLE` in `dir`, reading the store under `dir/store`.
fn cat(dir: &Path, handle: &str) -> Output {
    Command::new(camdl_bin())
        .env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_STORE", dir.join("store"))
        .current_dir(dir)
        .args(["cat", handle])
        .output()
        .unwrap()
}

/// A single call at which the filter collapses is a completed result that
/// holds the failure: the rerun finds it stored, and exits with the same
/// status and message.
#[test]
fn a_collapsed_point_is_stored_and_reused() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    std::fs::write(dir.path().join("cases.tsv"), COLLAPSE_CASES).unwrap();
    let args = ["--fit", "fit.toml", "--particles", "200", "--seed", "1", "--param", "beta=0.1", "--param", "gamma=50"];
    let cause = |err: &str| -> String {
        err.lines().find(|l| l.contains("the log-likelihood is -inf at these parameters"))
            .unwrap_or_else(|| panic!("no failure line:\n{err}")).to_string()
    };

    let first = pfilter(dir.path(), &args);
    let err = stderr(&first);
    assert_eq!(first.status.code(), Some(3), "a collapsed filter is FILTER_FAILED:\n{err}");
    let folder = err.lines()
        .find_map(|l| l.trim_start().strip_prefix("stored "))
        .unwrap_or_else(|| panic!("the collapsed run is stored:\n{err}"))
        .trim().to_string();
    let toml = std::fs::read_to_string(Path::new(&folder).join("loglik.toml")).unwrap();
    assert!(toml.contains("schema = \"camdl.pfilter-loglik/2\"\n"), "{toml}");
    assert!(toml.contains("loglik = -inf\n"), "a genuinely collapsed run records loglik = -inf:\n{toml}");
    assert!(toml.contains("n_collapsed = 1\n"), "{toml}");
    assert!(!toml.contains("n_failed ="), "genuine collapse is not a computational failure:\n{toml}");
    assert!(toml.contains("failure = ") && toml.contains("the log-likelihood is -inf"), "{toml}");

    let again = pfilter(dir.path(), &args);
    let err_again = stderr(&again);
    assert_eq!(again.status.code(), Some(3), "{err_again}");
    assert!(err_again.lines().any(|l| l.trim_start().starts_with(&format!("cached {folder}"))),
        "the rerun is a cache hit:\n{err_again}");
    assert!(!err_again.lines().any(|l| l.trim_start().starts_with("stored ")), "{err_again}");
    assert_eq!(cause(&err_again), cause(&err), "the stored failure is the one reported");
}

/// A design with a point at which the filter collapses exits 0, holds its
/// `--label`, and its table, failure row included, is rendered from the
/// stored points: by `camdl cat @L`, and by a rerun that computes nothing.
#[test]
fn a_design_with_an_infeasible_point_takes_its_label() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    std::fs::write(dir.path().join("cases.tsv"), COLLAPSE_CASES).unwrap();
    std::fs::write(dir.path().join("design.tsv"), "beta\tgamma\n1.0\t1.0\n0.1\t50\n1.1\t1.0\n").unwrap();
    let mut args = vec!["--sweep-file", "design.tsv", "-o", "landscape.tsv", "--label", "scan"];
    args.extend(COMMON);
    args.extend(["1", "--replicates", "2"]);

    let out = pfilter(dir.path(), &args);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(0), "{err}");
    let written = std::fs::read(dir.path().join("landscape.tsv")).unwrap();
    assert_point_1_collapsed(&table(&String::from_utf8_lossy(&written)), &err,
        "the log-likelihood is -inf at these parameters");

    let shown = cat(dir.path(), "@scan");
    assert!(shown.status.success(), "@scan names the design: {}", stderr(&shown));
    assert_eq!(shown.stdout, written, "`camdl cat @scan` renders the design's table");

    std::fs::remove_file(dir.path().join("landscape.tsv")).unwrap();
    let out = pfilter(dir.path(), &args);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(0), "{err}");
    assert_eq!(err.matches("cached point ").count(), 3, "every point, the failed one included, is reused:\n{err}");
    assert_eq!(err.matches("stored point ").count(), 0, "{err}");
    assert_eq!(std::fs::read(dir.path().join("landscape.tsv")).unwrap(), written,
        "the rerun's table, rendered from the store, is the first run's");
}

/// A point the store cannot write did not complete: the failure is not a
/// property of the point. The design reports it, writes no table and exits
/// non-zero; once the store is writable, a rerun computes only that point.
#[test]
fn a_point_the_store_cannot_write_is_not_completed() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    let mut args = vec!["--sweep-file", "design.tsv", "-o", "landscape.tsv"];
    args.extend(COMMON);
    args.push("1");

    // Points 0 and 2 of the full design, stored first.
    std::fs::write(dir.path().join("design.tsv"), "beta\tgamma\n0.8\t1.5\n0.6\t1.8\n").unwrap();
    let out = pfilter(dir.path(), &args);
    assert!(out.status.success(), "{}", stderr(&out));

    // The settings directory their parameter directories sit in is made
    // read-only, so the one new point cannot be placed.
    fn find(dir: &Path, prefix: &str) -> Option<PathBuf> {
        for e in std::fs::read_dir(dir).ok()?.flatten() {
            let p = e.path();
            if !p.is_dir() {
                continue;
            }
            if e.file_name().to_string_lossy().starts_with(prefix) {
                return Some(p);
            }
            if let Some(found) = find(&p, prefix) {
                return Some(found);
            }
        }
        None
    }
    let settings = find(&dir.path().join("store"), "pf-n200-r1-").expect("the settings directory");
    std::fs::set_permissions(&settings, std::fs::Permissions::from_mode(0o555)).unwrap();
    std::fs::write(dir.path().join("design.tsv"), DESIGN).unwrap();
    std::fs::remove_file(dir.path().join("landscape.tsv")).unwrap();
    let out = pfilter(dir.path(), &args);
    std::fs::set_permissions(&settings, std::fs::Permissions::from_mode(0o755)).unwrap();
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "a point that did not complete fails the run:\n{err}");
    assert!(err.contains("1 of 3 design points did not complete"), "{err}");
    assert!(err.contains("point 1: "), "the point and its cause are named:\n{err}");
    assert!(!dir.path().join("landscape.tsv").exists(), "no table is written without every point");

    let out = pfilter(dir.path(), &args);
    let err = stderr(&out);
    assert!(out.status.success(), "{err}");
    assert_eq!(err.matches("stored point 1 ").count(), 1, "the point that did not complete is computed:\n{err}");
    assert_eq!(err.matches("cached point ").count(), 2, "{err}");
}

/// A single call whose filter stops with an error, asked for its trace, is
/// stored with the failure, and the trace it has no state to be written from
/// is not stored: neither when the run is computed nor when a rerun computes
/// it again to add the trace. Both exit with `FILTER_FAILED`.
#[test]
fn an_errored_run_stores_no_by_product() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    std::fs::write(dir.path().join("cases.tsv"), "time\tcases\n6\t8\n8\t9\n10\t8\n").unwrap();
    let args = ["--fit", "fit.toml", "--particles", "200", "--seed", "1", "--param", "beta=0.1", "--param", "gamma=50",
        "--trace", "trace.tsv"];
    // The first call stores the run; the second reproduces it for its trace,
    // keeps nothing, and says the run was reused.
    let mut folders = Vec::new();
    for verb in ["stored ", "cached "] {
        let out = pfilter(dir.path(), &args);
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(3), "{err}");
        assert!(err.contains("EssCollapsed"), "{err}");
        assert!(!dir.path().join("trace.tsv").exists(), "no trace is exported:\n{err}");
        assert!(err.contains("no by-product asked for was stored or exported"), "the failed trace is named:\n{err}");
        // The run's own report, `stored <folder>` or `cached <folder>`; the
        // compile's `cached IR for <model>` line is not one.
        let report = |l: &str, v: &str| l.trim_start().strip_prefix(v).filter(|rest| !rest.starts_with("IR for "))
            .map(str::to_string);
        let other = if verb == "stored " { "cached " } else { "stored " };
        assert!(!err.lines().any(|l| report(l, other).is_some()), "{verb}call:\n{err}");
        folders.push(err.lines()
            .find_map(|l| report(l, verb))
            .unwrap_or_else(|| panic!("the run is reported {verb}:\n{err}"))
            .trim().to_string());
    }
    assert_eq!(folders[0], folders[1], "one stored run");
    let run = Path::new(&folders[0]);
    let toml = std::fs::read_to_string(run.join("loglik.toml")).unwrap();
    assert!(toml.contains("n_failed = 1\n") && toml.contains("EssCollapsed"), "{toml}");
    let left: Vec<String> = std::fs::read_dir(run).unwrap().flatten()
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n != ".attempts")
        .flat_map(|n| {
            let sub: Vec<String> = std::fs::read_dir(run.join(&n)).map(|d| d.flatten()
                .map(|e| format!("{n}/{}", e.file_name().to_string_lossy())).collect()).unwrap_or_default();
            // The store's own `.staging/` is left empty once a claim in it
            // ends; a by-product's folder would be `<kind>/…`.
            if !sub.is_empty() { sub } else if n.starts_with('.') { vec![] } else { vec![n] }
        })
        .collect();
    assert!(left.is_empty(), "the run's folder holds no by-product and no claim: {left:?}");
}

/// `--replicates-out PATH` writes one row per replicate (with `status`: `ok`,
/// `collapsed`, or `failed`) for `--sweep-file`, single-point, and `--no-store`
/// calls, matching the combined design table under log-mean-exp.
#[test]
fn replicates_out_writes_per_replicate_rows_with_status() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    std::fs::write(dir.path().join("cases.tsv"), COLLAPSE_CASES).unwrap();
    std::fs::write(dir.path().join("design.tsv"), "beta\tgamma\n1.0\t1.0\n0.1\t50\n1.1\t1.0\n").unwrap();
    let mut args = vec![
        "--sweep-file", "design.tsv",
        "-o", "landscape.tsv",
        "--replicates-out", "reps.tsv",
    ];
    args.extend(COMMON);
    args.extend(["1", "--replicates", "3"]);
    let out = pfilter(dir.path(), &args);
    let err = stderr(&out);
    assert!(out.status.success(), "{err}");

    let summary = table(&std::fs::read_to_string(dir.path().join("landscape.tsv")).unwrap());
    let reps = table(&std::fs::read_to_string(dir.path().join("reps.tsv")).unwrap());
    assert_eq!(reps.len(), 9, "3 points × 3 replicates");
    for (pt_idx, pt) in summary.iter().enumerate() {
        let pt_reps: Vec<&Row> = reps.iter().filter(|r| r["point_id"] == pt["point_id"]).collect();
        assert_eq!(pt_reps.len(), 3);
        assert_eq!(
            pt_reps.iter().map(|r| r["replicate"].as_str()).collect::<Vec<_>>(),
            ["1", "2", "3"]
        );
        if pt_idx == 1 {
            assert!(pt_reps.iter().all(|r| r["status"] == "collapsed" && r["loglik"] == "-inf"), "{pt_reps:?}");
        } else {
            assert!(pt_reps.iter().all(|r| r["status"] == "ok"), "{pt_reps:?}");
            let vals: Vec<f64> = pt_reps.iter().map(|r| r["loglik"].parse().unwrap()).collect();
            let (lme, se) = numerics::logmeanexp_with_se(&vals);
            assert_eq!(pt["loglik"].parse::<f64>().unwrap().to_bits(), lme.to_bits());
            assert_eq!(pt["loglik_se"].parse::<f64>().unwrap().to_bits(), se.to_bits());
            assert_eq!(pt_reps[0]["run_id"], pt["run_id"]);
        }
    }

    // Error point: status = "failed" and empty loglik cell.
    let err_dir = tempfile::tempdir().unwrap();
    fixture(err_dir.path());
    std::fs::write(err_dir.path().join("cases.tsv"), "time\tcases\n6\t8\n8\t9\n10\t8\n").unwrap();
    std::fs::write(err_dir.path().join("design.tsv"), "beta\tgamma\n1.0\t1.0\n0.1\t50\n").unwrap();
    let mut err_args = vec![
        "--sweep-file", "design.tsv",
        "-o", "landscape.tsv",
        "--replicates-out", "reps.tsv",
        "--no-store",
    ];
    err_args.extend(COMMON);
    err_args.extend(["1", "--replicates", "2"]);
    let out = pfilter(err_dir.path(), &err_args);
    assert!(out.status.success(), "{}", stderr(&out));
    let reps = table(&std::fs::read_to_string(err_dir.path().join("reps.tsv")).unwrap());
    assert_eq!(reps.len(), 4);
    assert!(reps[0..2].iter().all(|r| r["status"] == "ok" && r["run_id"].is_empty()));
    assert!(reps[2..4].iter().all(|r| r["status"] == "failed" && r["loglik"].is_empty() && r["run_id"].is_empty()));

    // Single-point call (both --replicates 3 and --replicates 1).
    let single_dir = tempfile::tempdir().unwrap();
    fixture(single_dir.path());
    let out = pfilter(single_dir.path(), &[
        "--fit", "fit.toml", "--particles", "200", "--seed", "1",
        "--param", "beta=0.8", "--param", "gamma=1.5",
        "--replicates", "3", "--replicates-out", "single_reps.tsv",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let srows = table(&std::fs::read_to_string(single_dir.path().join("single_reps.tsv")).unwrap());
    assert_eq!(srows.len(), 3);
    assert!(srows.iter().all(|r| r["status"] == "ok" && !r.contains_key("point_id")));

    let out = pfilter(single_dir.path(), &[
        "--fit", "fit.toml", "--particles", "200", "--seed", "1",
        "--param", "beta=0.8", "--param", "gamma=1.5",
        "--replicates", "1", "--replicates-out", "one_rep.tsv",
    ]);
    assert!(out.status.success(), "{}", stderr(&out));
    let orows = table(&std::fs::read_to_string(single_dir.path().join("one_rep.tsv")).unwrap());
    assert_eq!(orows.len(), 1);
    assert_eq!(orows[0]["replicate"], "1");
    assert_eq!(orows[0]["seed"], "1");
    assert_eq!(orows[0]["status"], "ok");
}
