//! `camdl eval` evaluates a forcing, a parameter or a `let` binding by
//! name, and refuses a let that has no value without a simulation, saying
//! what it reads.
//!
//! A let is evaluated from its entry in the model's `lets`, which the
//! compiler lowers on its own with every nested let inlined. A let that reads
//! a compartment (directly or through another let) or `dt` is refused, as is
//! an indexed let that reads the index of the transition using it.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let bin = Path::new(&manifest).join("../../target/release/camdl");
    assert!(
        bin.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test` (gh#105)",
        bin.display()
    );
    bin
}

fn camdl(dir: &Path, args: &[&str]) -> Output {
    Command::new(binary()).env_remove("CLICOLOR_FORCE").args(args).current_dir(dir).output().expect("spawn camdl")
}

const MODEL: &str = r#"
compartments { S, I, R }
parameters {
  beta  : rate
  gamma : rate
  amp   : probability
}
forcing {
  seasonal : sinusoidal 'ratio {
    baseline  = 1.0
    amplitude = 0.2
    period    = 365 'days
    phase     = 0 'days
  }
}
let N = S + I + R
let doy = mod(t, 365.0 'days) / (1.0 'days)
let seas = 1.0 + amp * seasonal(t)
let force = beta * seas * I / N
let per_step = gamma * dt
transitions {
  infection : S --> I @ force * S * (1.0 + 0.001 * doy)
  recovery  : I --> R @ gamma * I
}
init {
  S = 990
  I = 10
}
simulate {
  from = 0 'days
  to   = 10 'days
  dt   = 1 'days
}
"#;

fn fixture(dir: &Path) {
    std::fs::write(dir.join("m.camdl"), MODEL).unwrap();
    std::fs::write(dir.join("p.toml"), "beta = 0.3\ngamma = 0.1\namp = 0.5\n").unwrap();
}

/// The value rows of `stdout`, each split into its columns as numbers.
fn rows(stdout: &str) -> Vec<Vec<f64>> {
    stdout.lines().skip(1).map(|l| l.split('\t').map(|v| v.parse().unwrap()).collect()).collect()
}

fn eval(dir: &Path, expr: &str, at: &str) -> Output {
    camdl(dir, &["eval", "m.camdl", "--params", "p.toml", "--expr", expr, "--at", at])
}

#[test]
fn a_forcing_evaluates_by_name() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let out = eval(tmp.path(), "seasonal", "0");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout.lines().nth(1), Some("0\t1"), "stdout: {stdout}");
}

/// `seas` reads a parameter and a forcing; at each time it is
/// `1 + amp × seasonal(t)`, checked against the forcing evaluated beside it.
#[test]
fn a_let_reading_a_parameter_and_a_forcing_evaluates_by_name() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let out = eval(tmp.path(), "seasonal,seas", "0,30,91.25,200");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout.lines().next(), Some("t\tseasonal\tseas"), "stdout: {stdout}");
    let rs = rows(&stdout);
    assert_eq!(rs.len(), 4, "stdout: {stdout}");
    for r in rs {
        assert_eq!(r[2], 1.0 + 0.5 * r[1], "row {r:?}");
    }
}

/// `doy` reads only `t`, so the compiler hoists it into a shared binding at
/// its use; by name it is evaluated from its own lowering.
#[test]
fn a_hoisted_let_evaluates_by_name() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let out = eval(tmp.path(), "doy", "400");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(rows(&stdout), vec![vec![400.0, 35.0]], "stdout: {stdout}");
}

fn refused(dir: &Path, expr: &str) -> String {
    let out = eval(dir, expr, "0");
    assert!(!out.status.success(), "'{expr}' must be refused; stdout: {}", String::from_utf8_lossy(&out.stdout));
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn a_let_reading_a_compartment_is_refused_naming_it() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let stderr = refused(tmp.path(), "N");
    assert!(stderr.contains("'N' reads compartment 'S'"), "stderr: {stderr}");
    assert!(stderr.contains("camdl simulate"), "stderr: {stderr}");
    assert!(stderr.contains("quantities"), "stderr: {stderr}");
}

#[test]
fn a_let_reading_a_compartment_through_another_let_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let stderr = refused(tmp.path(), "force");
    assert!(stderr.contains("'force' reads compartment 'I'"), "stderr: {stderr}");
}

#[test]
fn a_let_reading_dt_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let stderr = refused(tmp.path(), "per_step");
    assert!(stderr.contains("'per_step' reads `dt`"), "stderr: {stderr}");
}

const STRATIFIED: &str = r#"
compartments { S, I, R }
dimensions { age = [young, old] }
stratify(by = age)
tables {
  C_age[from: age, to: age] : positive = [[10.0, 3.0], [3.0, 7.0]]
  k_age[age]                : positive = [1.0, 2.5]
}
parameters {
  beta  : rate
  gamma : rate
}
let w[a in age] = beta * C_age[a, b]
let kl[a in age] = beta * k_age[a]
transitions {
  infection[a in age, b in age] : S[a] --> I[a] @ w[a] * S[a] * I[b] / 1000.0
  recovery[a in age] : I[a] --> R[a] @ kl[a] * gamma / beta * I[a]
}
init {
  S[young] = 990
  I[young] = 10
}
simulate {
  from = 0 'days
  to   = 10 'days
  dt   = 1 'days
}
"#;

/// A cell of an indexed let evaluates by its cell name; the let's bare name
/// is refused with the cells listed; a let whose body reads the index of the
/// transition using it is refused naming that index.
#[test]
fn indexed_lets_evaluate_by_cell_and_a_use_site_index_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("m.camdl"), STRATIFIED).unwrap();
    std::fs::write(tmp.path().join("p.toml"), "beta = 0.2\ngamma = 0.1\n").unwrap();

    let out = eval(tmp.path(), "kl_young,kl_old", "0");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let rs = rows(&String::from_utf8_lossy(&out.stdout));
    assert_eq!(rs, vec![vec![0.0, 0.2, 0.2 * 2.5]]);

    let stderr = refused(tmp.path(), "kl");
    assert!(stderr.contains("kl_young, kl_old"), "stderr: {stderr}");

    let stderr = refused(tmp.path(), "w");
    assert!(stderr.contains("reads the index 'b'"), "stderr: {stderr}");
}

const QUANTITIES: &str = r#"
compartments { S, I, R }
dimensions { age = [young, old] }
stratify(by = age)
tables {
  k_age[age] : positive = [1.0, 2.5]
}
parameters {
  beta  : rate
  gamma : rate
  amp   : probability
}
forcing {
  seasonal : sinusoidal 'ratio {
    baseline  = 1.0
    amplitude = 0.2
    period    = 365 'days
    phase     = 0 'days
  }
}
transitions {
  infection[a in age] : S[a] --> I[a] @ beta * S[a] * I[a] / (S[a] + I[a] + R[a] + 1.0 'count)
  recovery[a in age] : I[a] --> R[a] @ gamma * I[a]
}
quantities {
  season          = 1.0 + amp * seasonal(t)
  per_age[a in age] = beta * k_age[a]
  prevalence      = I[young] / 1000.0
  peak            = max(I[young])
}
init {
  S[young] = 990
  I[young] = 10
}
simulate {
  from = 0 'days
  to   = 10 'days
  dt   = 1 'days
}
"#;

/// A series quantity that reads no compartment is a curve over time: one
/// column, or one per stratum cell. A series that reads state and a scalar
/// reduction are refused.
#[test]
fn a_state_free_series_quantity_evaluates_and_others_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("m.camdl"), QUANTITIES).unwrap();
    std::fs::write(tmp.path().join("p.toml"), "beta = 0.2\ngamma = 0.1\namp = 0.5\n").unwrap();

    let out = eval(tmp.path(), "seasonal,season,per_age", "0,91.25");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        stdout.lines().next(),
        Some("t\tseasonal\tseason\tper_age[young]\tper_age[old]"),
        "stdout: {stdout}"
    );
    for r in rows(&stdout) {
        assert_eq!(r[2], 1.0 + 0.5 * r[1], "row {r:?}");
        assert_eq!(&r[3..], &[0.2, 0.2 * 2.5], "row {r:?}");
    }

    let stderr = refused(tmp.path(), "prevalence");
    assert!(stderr.contains("'prevalence' reads compartment 'I_young'"), "stderr: {stderr}");
    let stderr = refused(tmp.path(), "peak");
    assert!(stderr.contains("'peak' is a scalar quantity"), "stderr: {stderr}");
}

/// A value is written as the shortest decimal that reads back as the same
/// `f64`, so a small rate is not rounded to zero by a fixed number of places.
#[test]
fn a_small_value_is_written_without_rounding() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let out = camdl(
        tmp.path(),
        &["eval", "m.camdl", "--params", "p.toml", "--param", "beta=3e-8", "--expr", "beta", "--at", "0"],
    );
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let value = stdout.lines().nth(1).and_then(|l| l.split('\t').nth(1)).expect("a value row");
    assert_eq!(value.parse::<f64>().unwrap(), 3e-8, "stdout: {stdout}");
}

/// The command left `dev`; the old spelling is refused with the new one.
#[test]
fn dev_eval_is_refused_naming_camdl_eval() {
    let tmp = tempfile::tempdir().unwrap();
    fixture(tmp.path());
    let out = camdl(tmp.path(), &["dev", "eval", "m.camdl", "--params", "p.toml", "--expr", "beta", "--at", "0"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("`camdl dev eval` is now `camdl eval`"), "stderr: {stderr}");
}

const SUMMER: &str = r#"
compartments { S, I, R }
parameters {
  beta       : rate
  gamma      : rate
  summer_red : probability
}
forcing {
  summer_hol : sinusoidal 'ratio {
    baseline  = 0.5
    amplitude = 0.5
    period    = 365 'days
    phase     = 0 'days
  }
}
let summer_factor = 1.0 - summer_red * summer_hol(t)
transitions {
  infection : S --> I @ beta * summer_factor * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init {
  S = 990
  I = 10
}
simulate {
  from = 0 'days
  to   = 10 'days
  dt   = 1 'days
}
"#;

fn summer(dir: &Path) {
    std::fs::write(dir.join("m.camdl"), SUMMER).unwrap();
    std::fs::write(dir.join("p.toml"), "beta = 0.3\ngamma = 0.1\nsummer_red = 0.4\n").unwrap();
}

fn eval_define(dir: &Path, model: &str, define: &str) -> Output {
    camdl(dir, &["eval", model, "--params", "p.toml", "--define", define, "--at", "0,50,91.25,200"])
}

/// A `--define` is evaluated as the model's own `let` of the same
/// expression is, and is written after the `--expr` columns.
#[test]
fn a_define_equals_the_models_let_of_the_same_expression() {
    let tmp = tempfile::tempdir().unwrap();
    summer(tmp.path());
    let out = camdl(tmp.path(), &[
        "eval", "m.camdl", "--params", "p.toml", "--expr", "summer_factor",
        "--define", "sf = 1 - summer_red * summer_hol(t)", "--from", "0", "--to", "365", "--every", "7",
    ]);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout.lines().next(), Some("t\tsummer_factor\tsf"), "stdout: {stdout}");
    let rs = rows(&stdout);
    assert_eq!(rs.len(), 53, "stdout: {stdout}");
    assert!(rs.iter().any(|r| r[1] != 1.0), "the curve must vary, or the comparison shows nothing");
    for r in rs {
        assert_eq!(r[1], r[2], "row {r:?}");
    }
}

fn define_refused(dir: &Path, model: &str, define: &str) -> String {
    let out = eval_define(dir, model, define);
    assert!(!out.status.success(), "'{define}' must be refused; stdout: {}", String::from_utf8_lossy(&out.stdout));
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn a_define_that_is_not_one_valid_scalar_definition_is_refused_with_its_reason() {
    let tmp = tempfile::tempdir().unwrap();
    summer(tmp.path());
    let cases = [
        ("beta = 2", "E278"),
        ("x = 1 compartments { Q }", "E127"),
        ("x[a in age] = 1", "E127"),
        ("y = nosuch * 2", "undeclared name 'nosuch'"),
        ("z = beta + 1.0 'days", "dimension mismatch: + in --define 'z'"),
        ("w : rate = summer_red", "--define 'w' must have dimension"),
        ("q = I / (S + I + R)", "'q' reads compartment 'I'"),
    ];
    for (define, expected) in cases {
        let stderr = define_refused(tmp.path(), "m.camdl", define);
        assert!(stderr.contains(expected), "'{define}': expected {expected:?} in\n{stderr}");
    }
}

#[test]
fn a_define_with_a_compiled_model_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    summer(tmp.path());
    let out = camdl(tmp.path(), &["dev", "compile", "m.camdl", "-o", "m.ir.json"]);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let stderr = define_refused(tmp.path(), "m.ir.json", "sf = 1 - summer_red");
    assert!(stderr.contains("`--define` needs the model's source"), "stderr: {stderr}");
}
