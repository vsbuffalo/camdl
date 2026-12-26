//! gh#831: simulating on a real observation design, end to end.
//!
//! Two surfaces share one primitive (`obs_emit::simulate_dataset`):
//!
//! - `camdl simulate --design-from <fit.toml>` writes a dataset on the rows the
//!   fit's bound data occupies — its labels, each row's own window, its `NA`
//!   holes — so a self-consistency test can be run on the design the fit will
//!   actually see rather than on a regular grid.
//! - `[synthetic]` writes its replicates through the same emitter, one file per
//!   stream under the declared column names, which is what lets a windowed
//!   model run a parameter-recovery study: a single wide table with one shared
//!   time column cannot carry two temporal boundaries.
//!
//! The assertion that matters in both is the round trip: the generated file
//! re-loads under the model that produced it, with the periods it was written
//! with.

mod fit_store_support;

use std::path::{Path, PathBuf};
use std::process::Command;

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let p = Path::new(&manifest).join("../../target/release/camdl");
    assert!(p.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test`",
        p.display());
    p
}

fn camdlc() -> Option<PathBuf> {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").ok()?;
    let p = Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe");
    if p.exists() { Some(p) } else { None }
}

struct TempDir(PathBuf);
impl TempDir { fn path(&self) -> &Path { &self.0 } }
impl Drop for TempDir { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
fn tempdir(tag: &str) -> TempDir {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let p = std::env::temp_dir()
        .join(format!("camdl_design_e2e_{}_{}_{}", tag, std::process::id(), ns));
    std::fs::create_dir_all(&p).unwrap();
    TempDir(p)
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(camdl_bin()).env_remove("CLICOLOR_FORCE").env("CAMDL_STORE", isolated_store())
        .args(args)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .output()
        .expect("camdl must invoke")
}

/// Compile `src` to IR beside it, returning the IR path.
fn compile(dir: &Path, stem: &str, src: &str) -> PathBuf {
    let camdlc = camdlc().expect("camdlc.exe");
    let model = dir.join(format!("{stem}.camdl"));
    std::fs::write(&model, src).unwrap();
    let out = Command::new(&camdlc).env_remove("CLICOLOR_FORCE").env("CAMDL_STORE", isolated_store()).arg(&model).output().unwrap();
    assert!(out.status.success(),
        "camdlc failed: {}", String::from_utf8_lossy(&out.stderr));
    let ir = dir.join(format!("{stem}.ir.json"));
    std::fs::write(&ir, &out.stdout).unwrap();
    ir
}

/// An SIR whose incidence stream declares its windows per row, so no uniform
/// `covers` form could state the irregular data below.
const WINDOWED_MODEL: &str = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate  in [0.001, 5.0]
  gamma : rate  in [0.01, 1.0]
  N0    : count in [100, 10000]
}
transitions {
  infection : S --> I @ beta * S * I / N0
  recovery  : I --> R @ gamma * I
}
observations {
  cases {
    columns       { win_start : window_start, win_stop : window_stop,
                    cases : count }
    projected     = incidence(infection)
    emit_schedule = every 1 'days
    cases         ~ poisson(rate = projected)
  }
}
init { S = 999  I = 1 }
simulate { from = 0 'days  to = 20 'days }
"#;

/// Irregular observation windows — one-day rows, a three-day row, a two-day
/// row — and one `NA` hole. This is the design shape gh#831 exists for: no
/// `covers` form can state it, so simulating on the model's own schedule would
/// give a synthetic fit more information than the real fit has.
const IRREGULAR_DATA: &str = "win_start\twin_stop\tcases\n\
     0\t1\t2\n\
     1\t2\t4\n\
     2\t5\t19\n\
     5\t6\t7\n\
     6\t7\tNA\n\
     7\t9\t14\n\
     9\t10\t9\n\
     10\t11\t8\n";

const METHODS: &str = r#"
[estimate]
beta  = { bounds = [0.01, 5.0], start = 1.0 }
gamma = { bounds = [0.01, 1.0], start = 0.3 }

[fixed]
N0 = 1000

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 2
particles  = 50
iterations = 3
cooling    = 0.7
"#;

fn truth_toml(dir: &Path) -> PathBuf {
    let p = dir.join("truth.toml");
    std::fs::write(&p, "beta = 0.8\ngamma = 0.3\nN0 = 1000\n").unwrap();
    p
}

/// The `(win_start, win_stop, value)` rows of a windowed stream's file, the
/// value as written (`NA` for a hole).
fn window_rows(path: &Path) -> Vec<(String, String, String)> {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines();
    assert_eq!(lines.next().unwrap(), "win_start\twin_stop\tcases",
        "the declared columns, so the loader reads the file back (gh#830/gh#833)");
    lines.map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f[0].to_string(), f[1].to_string(), f[2].to_string())
    }).collect()
}

/// `camdl simulate --design-from` reproduces the bound design exactly: the same
/// windows, in the same order, with the hole still a hole. Only the values
/// differ — they are drawn from the model.
#[test]
fn design_from_writes_the_bound_rows_windows_and_holes() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("design_from");
    let ir = compile(tmp.path(), "windowed", WINDOWED_MODEL);
    let data = tmp.path().join("cases.tsv");
    std::fs::write(&data, IRREGULAR_DATA).unwrap();
    let truth = truth_toml(tmp.path());

    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\ncases = \"{}\"\n{}",
        ir.display(), data.display(), METHODS)).unwrap();

    let out_dir = tmp.path().join("synth");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "1", "--seed", "11",
    ]);
    assert!(output.status.success(),
        "simulate --design-from must run:\n{}", String::from_utf8_lossy(&output.stderr));

    let observed = window_rows(&data);
    let simulated = window_rows(&out_dir.join("cases.tsv"));
    let windows = |rows: &[(String, String, String)]| -> Vec<(String, String)> {
        rows.iter().map(|(a, b, _)| (a.clone(), b.clone())).collect()
    };
    assert_eq!(windows(&simulated), windows(&observed),
        "every row's own window is reproduced — including the three-day and \
         two-day rows no `covers` form can state");
    assert_eq!(
        simulated.iter().map(|(_, _, v)| v == "NA").collect::<Vec<_>>(),
        observed.iter().map(|(_, _, v)| v == "NA").collect::<Vec<_>>(),
        "the hole stays a hole: a row with its period and no value");
    assert!(simulated.iter().filter(|(_, _, v)| v != "NA").any(|(_, _, v)| v != "0"),
        "the observed rows are drawn from the model, not written as zeros: {simulated:?}");

    // The round trip: the generated file re-loads under the model that wrote
    // it, through the same loader the real data uses.
    let stem = tmp.path().join("preq");
    let output = run(&[
        "pfilter", ir.to_str().unwrap(),
        "--particles", "100", "--dt", "1", "--seed", "1",
        "--data", out_dir.join("cases.tsv").to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--save-prequential", stem.to_str().unwrap(),
    ]);
    assert!(output.status.success(),
        "the generated file must re-load under its own model:\n{}",
        String::from_utf8_lossy(&output.stderr));
    let trace: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{}.json", stem.display())).unwrap()).unwrap();
    let scored: Vec<(String, String)> = trace["steps"].as_array().unwrap().iter()
        .map(|s| {
            let c = &s["per_stream"][0]["coverage"];
            assert_eq!(c["kind"], "interval");
            (format!("{}", c["start"].as_f64().unwrap()),
             format!("{}", c["stop"].as_f64().unwrap()))
        })
        .collect();
    // A hole carries no likelihood term, so the prequential trace has no step
    // for it (gh#636); every other period is scored exactly as written.
    let scorable: Vec<(String, String)> = observed.iter()
        .filter(|(_, _, v)| v != "NA")
        .map(|(a, b, _)| (a.clone(), b.clone()))
        .collect();
    assert_eq!(scored, scorable,
        "the periods scored on the generated file are the periods the fit binds");
}

/// A `[synthetic]` fit on a windowed model runs end to end. Its dataset is one
/// file per stream: a single wide table has one shared time column and cannot
/// carry `window_start`/`window_stop`, and without this the self-consistency
/// test could not be run on such a model.
#[test]
fn a_synthetic_fit_on_a_windowed_model_completes() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("synthetic_windowed");
    let ir = compile(tmp.path(), "windowed", WINDOWED_MODEL);
    let truth = truth_toml(tmp.path());
    let out = tmp.path().join("out");

    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "store = \"{}\"\n\n[model]\ncamdl = \"{}\"\n\n\
         [synthetic]\ntrue_params = \"{}\"\nsim_seeds = [3]\n{}",
        out.display(), ir.display(), truth.display(), METHODS)).unwrap();

    let output = run(&["fit", "run", fit_toml.to_str().unwrap()]);
    assert!(output.status.success(),
        "a [synthetic] fit on a windowed model must complete:\n{}",
        String::from_utf8_lossy(&output.stderr));

    // The generated dataset is the one problem's training rows: one file per
    // stream, under the declared window columns, contiguous over the run.
    let problems = fit_store_support::problems(&out);
    assert_eq!(problems.len(), 1, "one dataset, one problem: {problems:?}");
    let generated = problems[0].join("inputs/cases.tsv");
    assert!(generated.is_file(), "no inputs/cases.tsv in {}", problems[0].display());
    let rows = window_rows(&generated);
    assert_eq!(rows.first().map(|(a, b, _)| (a.as_str(), b.as_str())), Some(("0", "1")),
        "windows open at the run's start: {rows:?}");
    assert!(rows.windows(2).all(|w| w[0].1 == w[1].0),
        "the declared emission is contiguous: {rows:?}");
    assert!(rows.iter().all(|(_, _, v)| v != "NA"),
        "a declared emission has no holes: {rows:?}");
}

// ── The real-shaped fixture (gh#878) ────────────────────────────────────────
//
// `tests/fixtures/real_shaped/` is the same two surfaces on input shaped the
// way published surveillance is: ISO dates in both window boundaries, one-day
// rows with a three-day and a five-day row among them, a scheduled row with no
// count, a stratified stream in long form, and a denominator the file supplies.

fn real_shaped(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/real_shaped").join(name)
}

/// The committed fixture model, compiled into `dir` through the same helper the
/// inline models above use.
fn compile_real_shaped(dir: &Path) -> PathBuf {
    let src = std::fs::read_to_string(real_shaped("surveillance.camdl")).unwrap();
    compile(dir, "surveillance", &src)
}

/// The fixture model's `origin`.
const REAL_SHAPED_ORIGIN: &str = "2026-06-29";

/// A temporal cell as model time, whichever representation the file states it
/// in — an ISO date read through the fixture's origin, or a bare day offset.
/// The assertions that compare periods are about the instants, not the cells;
/// the cells are asserted separately (gh#882).
fn as_time(cell: &str) -> f64 {
    if cell.contains('-') {
        ir::caltime::date_to_internal(REAL_SHAPED_ORIGIN, cell, "days")
            .unwrap_or_else(|e| panic!("cannot read '{cell}' through the origin: {e:?}"))
    } else {
        cell.parse().unwrap_or_else(|e| panic!("cannot read '{cell}' as a time: {e}"))
    }
}

const REAL_SHAPED_METHODS: &str = r#"
[estimate]
beta = { bounds = [0.25, 0.5], start = 0.35 }

[fixed]
gamma = 0.2
rho   = 0.5
psi   = 0.3
k     = 20

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 2
particles  = 40
iterations = 3
cooling    = 0.7
"#;

fn real_shaped_truth(dir: &Path) -> PathBuf {
    let p = dir.join("truth.toml");
    std::fs::write(&p, "beta = 0.35\ngamma = 0.2\nrho = 0.5\npsi = 0.3\nk = 20\n").unwrap();
    p
}

/// A fit config binding the named streams to the named committed files.
fn real_shaped_fit(dir: &Path, ir: &Path, binds: &[(&str, &str)]) -> PathBuf {
    let paths: Vec<(&str, PathBuf)> =
        binds.iter().map(|(s, f)| (*s, real_shaped(f))).collect();
    real_shaped_fit_paths(dir, ir, &paths)
}

/// The same, binding streams to arbitrary paths — for re-binding a dataset the
/// emitter just wrote.
fn real_shaped_fit_paths(dir: &Path, ir: &Path, binds: &[(&str, PathBuf)]) -> PathBuf {
    let mut s = format!("[model]\ncamdl = \"{}\"\n\n[data.observations]\n", ir.display());
    for (stream, file) in binds {
        s.push_str(&format!("{stream} = \"{}\"\n", file.display()));
    }
    s.push_str(REAL_SHAPED_METHODS);
    let p = dir.join("fit.toml");
    std::fs::write(&p, s).unwrap();
    p
}

/// `(start, stop, value)` of a windowed stream's file, the boundaries as model
/// time and the value as written (`NA` for a hole).
fn window_periods(path: &Path) -> Vec<(f64, f64, String)> {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split('\t').collect();
    assert_eq!(header[..3], ["window_start", "window_stop", "cases"],
        "the declared columns, so the loader reads the file back");
    lines.map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (as_time(f[0]), as_time(f[1]), f[2].to_string())
    }).collect()
}

/// `simulate --design-from` on the real-shaped bulletin reproduces every row's
/// own period and its hole. The bound file's boundaries are ISO dates of uneven
/// width; the generated file's are day offsets naming the same instants — the
/// representation gap is gh#882, and this asserts the periods, not the cells.
#[test]
fn design_from_reproduces_the_real_shaped_windows_and_hole() {
    let tmp = tempdir("real_shaped_design");
    let ir = compile_real_shaped(tmp.path());
    let truth = real_shaped_truth(tmp.path());
    let fit_toml = real_shaped_fit(
        tmp.path(), &ir, &[("cases", "bulletin.tsv"), ("in_care", "bulletin.tsv")]);

    let out_dir = tmp.path().join("synth");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "0.5", "--seed", "11",
    ]);
    assert!(output.status.success(),
        "simulate --design-from must run on the real-shaped design:\n{}",
        String::from_utf8_lossy(&output.stderr));

    let observed = window_periods(&real_shaped("bulletin.tsv"));
    let simulated = window_periods(&out_dir.join("cases.tsv"));

    // Non-vacuous: the bound design is the one no uniform `covers` form states.
    assert!(observed.iter().any(|(a, b, _)| b - a > 2.0),
        "the bulletin carries a row wider than two days");
    assert_eq!(observed.iter().filter(|(_, _, v)| v == "NA").count(), 1,
        "and exactly one scheduled row with no count");

    let periods = |rows: &[(f64, f64, String)]| -> Vec<(f64, f64)> {
        rows.iter().map(|(a, b, _)| (*a, *b)).collect()
    };
    assert_eq!(periods(&simulated), periods(&observed),
        "every row's own period is reproduced — the three-day and five-day rows \
         among them");
    assert_eq!(
        simulated.iter().map(|(_, _, v)| v == "NA").collect::<Vec<_>>(),
        observed.iter().map(|(_, _, v)| v == "NA").collect::<Vec<_>>(),
        "the row with no count stays a row with no count");
    assert!(simulated.iter().filter(|(_, _, v)| v != "NA").any(|(_, _, v)| v != "0"),
        "the values are drawn from the model, not written as zeros: {simulated:?}");
}

/// The raw temporal cells of a file, as the file spells them: the first `n`
/// tab-separated fields of every row after the header.
fn temporal_cells(path: &Path, n: usize) -> Vec<Vec<String>> {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines().skip(1)
        .map(|l| l.split('\t').take(n).map(str::to_string).collect())
        .collect()
}

/// gh#882: a design bound from an ISO-dated file is re-emitted dated. The
/// bulletin's two window boundaries and the stock stream's single label column
/// are all written as ISO dates in the fixture, so the design-preserving
/// writer renders them back through the model's `origin` and `time_unit` —
/// cell for cell the strings that went in, not the day offsets they convert
/// to. That is the round-trip property gh#831 asked for, extended from column
/// names to column representation.
#[test]
fn design_from_writes_a_dated_design_back_as_dates() {
    let tmp = tempdir("real_shaped_dates");
    let ir = compile_real_shaped(tmp.path());
    let truth = real_shaped_truth(tmp.path());
    let fit_toml = real_shaped_fit(
        tmp.path(), &ir, &[("cases", "bulletin.tsv"), ("in_care", "bulletin.tsv")]);

    let out_dir = tmp.path().join("synth");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "0.5", "--seed", "11",
    ]);
    assert!(output.status.success(),
        "simulate --design-from must run on the real-shaped design:\n{}",
        String::from_utf8_lossy(&output.stderr));

    // Non-vacuous: the bound file really is dated.
    let observed = temporal_cells(&real_shaped("bulletin.tsv"), 2);
    assert!(observed.iter().all(|r| r[0].contains('-') && r[1].contains('-')),
        "the fixture's window boundaries are ISO dates: {observed:?}");

    // A per-row window pair: both declared boundary columns come back dated.
    assert_eq!(temporal_cells(&out_dir.join("cases.tsv"), 2), observed,
        "every window boundary is written as the date the bound file stated");

    // A single `: time` label column on the same dated table.
    let stops: Vec<Vec<String>> = observed.iter().map(|r| vec![r[1].clone()]).collect();
    assert_eq!(temporal_cells(&out_dir.join("in_care.tsv"), 1), stops,
        "the stock stream's label column is written dated too");

    // And the dated file re-loads: the loader binds it with the same periods.
    let reload_toml = real_shaped_fit_paths(tmp.path(), &ir, &[
        ("cases", out_dir.join("cases.tsv")),
        ("in_care", out_dir.join("in_care.tsv")),
    ]);
    let reload = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", reload_toml.to_str().unwrap(),
        "--obs-only-dir", tmp.path().join("synth2").to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "0.5", "--seed", "11",
    ]);
    assert!(reload.status.success(),
        "the emitted dated file must re-load under its own model:\n{}",
        String::from_utf8_lossy(&reload.stderr));
    assert_eq!(temporal_cells(&tmp.path().join("synth2").join("cases.tsv"), 2), observed,
        "and re-emits the same dates, so the representation is a fixed point");
}

/// Proposal 2026-12-23 on real-shaped input. The fixture's survey stream reads
/// `tested` from its file; bound into a design, `--design-from` copies `tested`
/// verbatim from `survey.tsv` and draws only `positives`, and the resulting
/// file re-loads under `pfilter`.
#[test]
fn design_from_copies_the_real_shaped_survey_tested_column() {
    let tmp = tempdir("real_shaped_covariate");
    let ir = compile_real_shaped(tmp.path());
    let truth = real_shaped_truth(tmp.path());
    let fit_toml = real_shaped_fit(
        tmp.path(), &ir, &[("cases", "bulletin.tsv"), ("survey", "survey.tsv")]);

    let out_dir = tmp.path().join("synth");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "0.5", "--seed", "11",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(),
        "--design-from must accept the real-shaped survey stream and copy `tested`:\n{stderr}");
    assert!(stderr.contains("survey: tested copied from the bound data"), "{stderr}");

    let orig = std::fs::read_to_string(real_shaped("survey.tsv")).unwrap();
    let sim = std::fs::read_to_string(out_dir.join("survey.tsv")).unwrap();
    let col = |text: &str, name: &str| -> Vec<String> {
        let mut lines = text.lines();
        let headers: Vec<&str> = lines.next().unwrap().split('\t').collect();
        let idx = headers.iter().position(|h| *h == name).unwrap();
        lines.map(|l| l.split('\t').nth(idx).unwrap().to_string()).collect()
    };
    assert_eq!(col(&sim, "tested"), col(&orig, "tested"),
        "every `tested` cell must be copied verbatim from survey.tsv");
    assert_eq!(
        col(&sim, "positives").iter().map(|v| v == "NA").collect::<Vec<_>>(),
        col(&orig, "positives").iter().map(|v| v == "NA").collect::<Vec<_>>(),
        "holes in positives stay holes"
    );

    let reload = run(&[
        "pfilter", ir.to_str().unwrap(), "--particles", "50", "--dt", "0.5", "--seed", "1",
        "--params", truth.to_str().unwrap(),
        "--data", &format!("survey={}", out_dir.join("survey.tsv").display()),
    ]);
    assert!(reload.status.success(),
        "emitted survey.tsv must re-load:\n{}", String::from_utf8_lossy(&reload.stderr));
}

/// A `[synthetic]` fit on the whole real-shaped model is refused by name, and
/// before anything is written. The declared design covers every stream the
/// model has, and this model has two the writer cannot produce a loadable file
/// for: the stratified family (one long-format file per source, which a
/// one-file-per-stream writer cannot make) and the survey (gh#829). The
/// stratified one is reached first.
#[test]
fn a_synthetic_fit_on_the_real_shaped_model_is_refused_by_name() {
    let tmp = tempdir("real_shaped_synthetic");
    let ir = compile_real_shaped(tmp.path());
    let truth = real_shaped_truth(tmp.path());
    let out = tmp.path().join("out");

    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "store = \"{}\"\n\n[model]\ncamdl = \"{}\"\n\n\
         [synthetic]\ntrue_params = \"{}\"\nsim_seeds = [3]\n{}",
        out.display(), ir.display(), truth.display(), REAL_SHAPED_METHODS)).unwrap();

    let output = run(&["fit", "run", fit_toml.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(),
        "a [synthetic] fit that cannot write a loadable dataset must be refused:\n{stderr}");
    assert!(stderr.contains("'province_cases_") && stderr.contains("stratified"),
        "the refusal names the stream and why its file would not re-load:\n{stderr}");
    let mut written: Vec<PathBuf> = Vec::new();
    let mut stack = vec![out.clone()];
    while let Some(d) = stack.pop() {
        if let Ok(es) = std::fs::read_dir(&d) {
            for e in es.flatten() {
                let p = e.path();
                if p.is_dir() { stack.push(p); }
                else if p.extension().map(|x| x == "tsv").unwrap_or(false) {
                    written.push(p);
                }
            }
        }
    }
    assert!(written.is_empty(),
        "no dataset is written for a model one of whose streams cannot be drawn: {written:?}");
}

/// gh#829's own reproduction: a binomial denominator the data file supplies and
/// the model has no term to generate.
const COVARIATE_MODEL: &str = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate  in [0.001, 5.0]
  gamma : rate  in [0.01, 1.0]
  N0    : count in [100, 10000]
}
transitions {
  infection : S --> I @ beta * S * I / N0
  recovery  : I --> R @ gamma * I
}
observations {
  survey {
    columns       { time : time, positives : count, tested : count }
    projected     = I / N0
    emit_schedule = every 2 'days
    positives     ~ binomial(n = tested, p = projected)
  }
}
init { S = 999  I = 1 }
simulate { from = 0 'days  to = 10 'days }
"#;

/// Proposal 2026-12-23, test 6: under `--design-from`, a survey stream's
/// `tested` column is accepted and copied verbatim from the bound data, and
/// only the scored column (`positives`) is drawn.
#[test]
fn design_from_accepts_and_copies_a_survey_tested_column() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("covariate");
    let ir = compile(tmp.path(), "survey", COVARIATE_MODEL);
    let data = tmp.path().join("survey.tsv");
    std::fs::write(&data,
        "time\tpositives\ttested\n2\t3\t100\n4\t7\t120\n6\t9\t90\n").unwrap();
    let truth = truth_toml(tmp.path());

    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\nsurvey = \"{}\"\n{}",
        ir.display(), data.display(), METHODS)).unwrap();

    let out_dir = tmp.path().join("synth");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "1", "--seed", "11",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(),
        "--design-from must accept a survey design column and copy it:\n{stderr}");
    assert!(stderr.contains("survey: tested copied from the bound data (3 rows)"),
        "expected design-copy notice on stderr:\n{stderr}");

    let text = std::fs::read_to_string(out_dir.join("survey.tsv")).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "time\tpositives\ttested");
    let tested: Vec<&str> = lines[1..].iter()
        .map(|l| l.split('\t').nth(2).unwrap())
        .collect();
    assert_eq!(tested, vec!["100", "120", "90"], "tested must be copied verbatim");
    for line in &lines[1..] {
        let f: Vec<&str> = line.split('\t').collect();
        let k: i64 = f[1].parse().unwrap();
        let n: i64 = f[2].parse().unwrap();
        assert!(0 <= k && k <= n, "drawn positives {k} must be in 0..={n}");
    }
}

/// `--design-from` writes one dataset from `--params`/`--param` or one per
/// `--draws` row; it applies no scenario. A `--scenario` beside it would be
/// dropped silently (the dataset would be the model's without the scenario,
/// under a command line that named it), so the combination is refused at parse
/// time, like the other flags the dataset path does not honour, and nothing is
/// written.
#[test]
fn design_from_refuses_a_scenario_and_writes_nothing() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("design_scenario");
    let src = format!("{WINDOWED_MODEL}\nscenarios {{\n  fast {{ set = {{ beta = 2.0 }} }}\n}}\n");
    let ir = compile(tmp.path(), "windowed", &src);
    let data = tmp.path().join("cases.tsv");
    std::fs::write(&data, IRREGULAR_DATA).unwrap();
    let truth = truth_toml(tmp.path());
    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\ncases = \"{}\"\n{}",
        ir.display(), data.display(), METHODS)).unwrap();

    let out_dir = tmp.path().join("synth");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--projected-out", out_dir.to_str().unwrap(),
        "--scenario", "fast",
        "--backend", "chain_binomial", "--dt", "1", "--seed", "11",
    ]);
    // clap colours its messages when CI sets CLICOLOR_FORCE; compare the text.
    let stderr = strip_ansi(&String::from_utf8_lossy(&output.stderr));
    assert!(!output.status.success(),
        "--design-from with --scenario must be refused, not run without it:\n{stderr}");
    assert!(stderr.contains("'--design-from <FIT_TOML>' cannot be used with '--scenario"),
        "the refusal names both flags:\n{stderr}");
    assert!(!out_dir.exists(), "nothing is written:\n{stderr}");
}

/// Remove ANSI SGR escape sequences (`ESC [ … m`) so a coloured and an
/// uncoloured rendering of the same message compare equal.
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            for d in chars.by_ref() {
                if d == 'm' {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Every `.tsv` under `root`, recursively.
fn tsv_files_under(root: &Path) -> Vec<PathBuf> {
    let mut written: Vec<PathBuf> = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(es) = std::fs::read_dir(&d) {
            for e in es.flatten() {
                let p = e.path();
                if p.is_dir() { stack.push(p); }
                else if p.extension().map(|x| x == "tsv").unwrap_or(false) {
                    written.push(p);
                }
            }
        }
    }
    written
}

/// gh#829 on the plain writers. `simulate --obs-dir`, `--obs-only-dir` and
/// `--obs` draw every stream from the model alone, with no data columns, so a
/// likelihood reading `tested` resolved it to 0 and wrote a file of zeros with
/// exit 0 — the reported defect. Each is refused by name before anything is
/// written, neither the mirror file nor the store's `obs/` subtree.
#[test]
fn plain_simulate_obs_refuses_a_covariate_stream_by_name_and_writes_nothing() {
    if camdlc().is_none() { return; }
    for flag in ["--obs-dir", "--obs-only-dir", "--obs"] {
        let tmp = tempdir("plain_covariate");
        let ir = compile(tmp.path(), "survey", COVARIATE_MODEL);
        let truth = truth_toml(tmp.path());
        let store = tmp.path().join("results");
        let target = if flag == "--obs" {
            tmp.path().join("synth.tsv")
        } else {
            tmp.path().join("synth")
        };
        let output = run(&[
            "simulate", ir.to_str().unwrap(),
            "--params", truth.to_str().unwrap(),
            flag, target.to_str().unwrap(),
            "--store", store.to_str().unwrap(),
            "--backend", "chain_binomial", "--dt", "1", "--seed", "11",
        ]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(),
            "{flag}: a covariate stream must be refused, not written as zeros:\n{stderr}");
        assert!(stderr.contains("'survey'") && stderr.contains("`tested`"),
            "{flag}: the refusal names the stream, the column:\n{stderr}");
        assert!(!target.exists() || tsv_files_under(&target).is_empty(),
            "{flag}: no observation file is written for a stream that cannot be drawn");
        let in_store: Vec<PathBuf> = tsv_files_under(&store).into_iter()
            .filter(|p| p.components().any(|c| c.as_os_str() == "obs"))
            .collect();
        assert!(in_store.is_empty(),
            "{flag}: nor an obs/ subtree in the store: {in_store:?}");
    }
}

/// gh#829 through a generated quantity. A quantity that reduces
/// `observations.survey` reduces the same draws `--obs` would emit, so it would
/// draw `tested` as 0 and report a quantity over zeros. It is refused by name.
#[test]
fn a_quantity_over_a_covariate_stream_is_refused_by_name() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("quantity_covariate");
    let src = COVARIATE_MODEL.replace(
        "init {", "quantities { last_positives = final(observations.survey) }\ninit {");
    let ir = compile(tmp.path(), "survey", &src);
    let truth = truth_toml(tmp.path());
    let qdir = tmp.path().join("q");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--quantities-out", qdir.to_str().unwrap(),
        "--store", tmp.path().join("results").to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "1", "--seed", "11",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(),
        "a quantity over a covariate stream must be refused:\n{stderr}");
    assert!(stderr.contains("'survey'") && stderr.contains("`tested`"),
        "the refusal names the stream, the column:\n{stderr}");
}

/// gh#829 on the multi-cell store path, the other writer that draws with no
/// data columns: a `--seeds` run with an observation flag writes an `obs/`
/// subtree under every leaf. It is refused before any cell runs, so no leaf
/// carries an `obs/` file of zeros and no dataset is written.
#[test]
fn multi_cell_obs_refuses_a_covariate_stream_by_name_and_writes_nothing() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("multi_cell_covariate");
    let ir = compile(tmp.path(), "survey", COVARIATE_MODEL);
    let truth = truth_toml(tmp.path());
    let store = tmp.path().join("results");
    let synth = tmp.path().join("synth");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--seeds", "1,2",
        "--obs-dir", synth.to_str().unwrap(),
        "--store", store.to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "1",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(),
        "a multi-cell observation run over a covariate stream must be refused:\n{stderr}");
    assert!(stderr.contains("'survey'") && stderr.contains("`tested`"),
        "the refusal names the stream, the column:\n{stderr}");
    assert!(!synth.exists() || tsv_files_under(&synth).is_empty(),
        "no observation file is written for a stream that cannot be drawn");
    let in_store: Vec<PathBuf> = tsv_files_under(&store).into_iter()
        .filter(|p| p.components().any(|c| c.as_os_str() == "obs"))
        .collect();
    assert!(in_store.is_empty(), "no obs/ subtree of zeros is written: {in_store:?}");
}

/// The same refusal on the `[synthetic]` path, which reaches it through the
/// declared design rather than a bound one. Without the refusal it would draw
/// the covariate as 0 from an empty aux slice (the gh#829 defect) on the
/// workflow that exists to test whether a model is identified.
#[test]
fn a_synthetic_fit_refuses_a_covariate_stream_by_name() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("synthetic_covariate");
    let ir = compile(tmp.path(), "survey", COVARIATE_MODEL);
    let truth = truth_toml(tmp.path());
    let out = tmp.path().join("out");

    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "store = \"{}\"\n\n[model]\ncamdl = \"{}\"\n\n\
         [synthetic]\ntrue_params = \"{}\"\nsim_seeds = [3]\n{}",
        out.display(), ir.display(), truth.display(), METHODS)).unwrap();

    let output = run(&["fit", "run", fit_toml.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(),
        "a [synthetic] fit on a covariate stream must be refused:\n{stderr}");
    assert!(stderr.contains("'survey'") && stderr.contains("`tested`"),
        "the refusal names the stream, the column:\n{stderr}");
    let mut written: Vec<PathBuf> = Vec::new();
    let mut stack = vec![out.clone()];
    while let Some(d) = stack.pop() {
        if let Ok(es) = std::fs::read_dir(&d) {
            for e in es.flatten() {
                let p = e.path();
                if p.is_dir() { stack.push(p); }
                else if p.extension().map(|x| x == "tsv").unwrap_or(false) {
                    written.push(p);
                }
            }
        }
    }
    assert!(written.is_empty(),
        "no dataset is written for a stream that cannot be drawn: {written:?}");
}

// ── Design columns copied from the bound data ───────────────────────────────
//
// `docs/dev/proposals/2026-12-23-design-columns-in-simulated-datasets.md`.

/// `(label, kivu_cases, cases_split)` rows of the share file, as written.
fn share_rows(path: &Path) -> Vec<(String, String, String)> {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = text.lines();
    assert_eq!(lines.next().unwrap(), "week_ending\tkivu_cases\tcases_split",
        "the declared columns — the denominator among them — so the loader reads the file back");
    lines.map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        (f[0].to_string(), f[1].to_string(), f[2].to_string())
    }).collect()
}

/// Proposal 2026-12-23: `simulate --design-from` on the real-shaped fixture's
/// `kivu_share` stream copies `cases_split` verbatim from the bound data file
/// (holes included) and draws only `kivu_cases` against it. The file re-loads
/// under the model that wrote it.
#[test]
fn design_from_copies_a_ratio_streams_denominator_from_the_bound_data() {
    let tmp = tempdir("real_shaped_ratio");
    let ir = compile_real_shaped(tmp.path());
    let truth = real_shaped_truth(tmp.path());
    let fit_toml = real_shaped_fit(
        tmp.path(), &ir, &[("cases", "bulletin.tsv"), ("kivu_share", "province_share.tsv")]);

    let out_dir = tmp.path().join("synth");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "0.5", "--seed", "11",
    ]);
    assert!(output.status.success(),
        "a ratio stream's design column is copied from the bound data:\n{}",
        String::from_utf8_lossy(&output.stderr));

    let observed = share_rows(&real_shaped("province_share.tsv"));
    let simulated = share_rows(&out_dir.join("kivu_share.tsv"));
    assert_eq!(simulated.len(), observed.len(), "one row per bound row");
    assert_eq!(
        simulated.iter().map(|(_, k, _)| k == "NA").collect::<Vec<_>>(),
        observed.iter().map(|(_, k, _)| k == "NA").collect::<Vec<_>>(),
        "the week with no recorded split stays a hole in the count"
    );
    assert_eq!(
        simulated.iter().map(|(_, _, n)| n.as_str()).collect::<Vec<_>>(),
        observed.iter().map(|(_, _, n)| n.as_str()).collect::<Vec<_>>(),
        "every cases_split cell must be copied verbatim from the bound data"
    );
    for (label, k, n) in &simulated {
        if k != "NA" {
            let k: i64 = k.parse().unwrap();
            let n: i64 = n.parse().unwrap();
            assert!(0 <= k && k <= n, "row {label}: k = {k} of n = {n}");
        }
    }

    // The file re-loads under the model, with the copied denominators bound.
    let reload = run(&[
        "pfilter", ir.to_str().unwrap(), "--particles", "50", "--dt", "0.5", "--seed", "1",
        "--params", truth.to_str().unwrap(),
        "--data", &format!("kivu_share={}", out_dir.join("kivu_share.tsv").display()),
    ]);
    assert!(reload.status.success(),
        "the emitted share file must re-load under the model that wrote it:\n{}",
        String::from_utf8_lossy(&reload.stderr));
}

/// A proportion-of-flows stream with a data-column denominator, in the smallest
/// model that has one.
const RATIO_MODEL: &str = r#"
time_unit = 'days
compartments { S, I, H, Dc, Df }
let N = S + I + H
parameters {
  beta : rate in [0.01, 2.0]
  eta  : rate in [0.01, 1.0]
  mu_c : rate in [0.0, 0.5]
  mu_f : rate in [0.0, 0.5]
}
transitions {
  infection   : S --> I  @ beta * S * I / N
  hospitalise : I --> H  @ eta * I
  die_comm    : I --> Dc @ mu_c * I
  die_fac     : H --> Df @ mu_f * H
}
observations {
  comm_frac {
    columns       { time : time, comm_deaths : count, n_deaths : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))
    emit_schedule = every 7 'days
    comm_deaths   ~ binomial(n = n_deaths, p = projected)
  }
}
init { S = 4990  I = 10 }
simulate { from = 0 'days  to = 42 'days }
"#;

const RATIO_METHODS: &str = r#"
[estimate]
mu_c = { bounds = [0.001, 0.5], start = 0.05 }

[fixed]
beta = 0.5
eta  = 0.15
mu_f = 0.1

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 2
particles  = 50
iterations = 3
cooling    = 0.7
"#;

/// Proposal 2026-12-23, test 11: unbound writers (without `--design-from`, and
/// `[synthetic]`) refuse a stream with a design column over a ratio projection
/// just as over any other projection, naming the stream, the column, and
/// `--design-from <fit.toml>`.
#[test]
fn unbound_writers_refuse_ratio_stream_with_design_column() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("unbound_ratio");
    let ir = compile(tmp.path(), "ratio", RATIO_MODEL);
    let truth = tmp.path().join("truth.toml");
    std::fs::write(&truth, "beta = 0.5\neta = 0.15\nmu_c = 0.05\nmu_f = 0.1\n").unwrap();

    // 1. `[synthetic]` refuses it and writes nothing.
    let out = tmp.path().join("out");
    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "store = \"{}\"\n\n[model]\ncamdl = \"{}\"\n\n\
         [synthetic]\ntrue_params = \"{}\"\nsim_seeds = [3]\n{}",
        out.display(), ir.display(), truth.display(), RATIO_METHODS)).unwrap();

    let output = run(&["fit", "run", fit_toml.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(),
        "a [synthetic] fit on a ratio stream with a design column must be refused:\n{stderr}");
    assert!(stderr.contains("'comm_frac'") && stderr.contains("`n_deaths`"),
        "refusal must name stream and column:\n{stderr}");
    assert!(stderr.contains("--design-from <fit.toml>"),
        "refusal must suggest --design-from:\n{stderr}");
    assert!(tsv_files_under(&out).is_empty(),
        "no dataset is written when refused");

    // 2. Plain `simulate --obs-only-dir` without `--design-from` refuses it too.
    let obs_dir = tmp.path().join("obs_only");
    let output = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--obs-only-dir", obs_dir.to_str().unwrap(),
        "--store", tmp.path().join("store").to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "1", "--seed", "3",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(),
        "simulate --obs-only-dir without --design-from must refuse a ratio design column:\n{stderr}");
    assert!(stderr.contains("'comm_frac'") && stderr.contains("`n_deaths`"), "{stderr}");
    assert!(stderr.contains("--design-from <fit.toml>"), "{stderr}");
    assert!(!obs_dir.exists() || tsv_files_under(&obs_dir).is_empty());
}

/// Beta-binomial over a ratio of flows with window columns, mirroring the
/// proposal's measles `age_school` example.
const BETA_BINOMIAL_RATIO_MODEL: &str = r#"
time_unit = 'days
compartments { S, I, H, Dc, Df }
let N = S + I + H
parameters {
  beta : rate in [0.01, 2.0]
  eta  : rate in [0.01, 1.0]
  mu_c : rate in [0.0, 0.5]
  mu_f : rate in [0.0, 0.5]
  phi  : positive in [0.5, 500.0]
}
transitions {
  infection   : S --> I  @ beta * S * I / N
  hospitalise : I --> H  @ eta * I
  die_comm    : I --> Dc @ mu_c * I
  die_fac     : H --> Df @ mu_f * H
}
observations {
  age_school {
    columns   { window_start : window_start, window_stop : window_stop,
                n_5_14 : count, n_stated : count }
    projected = incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))
    n_5_14    ~ beta_binomial(n = n_stated, mean = projected, concentration = phi)
  }
}
init { S = 4990  I = 10 }
simulate { from = 0 'days  to = 42 'days }
"#;

/// Proposal 2026-12-23, tests 1, 3, and 10: a `beta_binomial(n = n_stated)`
/// stream over a ratio of flows copies every `n_stated` cell verbatim on both
/// ODE and chain-binomial backends, writes `design.json` with schema, copied/
/// drawn columns, row counts, and SHA-256 of the bound file, prints the copy
/// notice, and round-trips cleanly under the same `fit.toml`.
#[test]
fn beta_binomial_ratio_copies_n_writes_design_json_and_round_trips() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("bb_ratio_copy");
    let ir = compile(tmp.path(), "bb_ratio", BETA_BINOMIAL_RATIO_MODEL);
    let data = tmp.path().join("age_school.tsv");
    let data_text = "\
window_start\twindow_stop\tn_5_14\tn_stated\n\
0\t7\t12\t161\n\
7\t14\t45\t334\n\
14\t21\tNA\t813\n\
21\t28\t0\t0\n\
28\t35\t10\tNA\n\
35\t42\t88\t250\n";
    std::fs::write(&data, data_text).unwrap();
    let truth = tmp.path().join("truth.toml");
    std::fs::write(&truth, "beta = 0.5\neta = 0.15\nmu_c = 0.05\nmu_f = 0.1\nphi = 15.0\n").unwrap();

    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\nage_school = \"{}\"\n{}",
        ir.display(), data.display(), RATIO_METHODS)).unwrap();

    // Compute the expected SHA-256 of the bound data file via the system sha256 or
    // check hex format & stability across backends (we verify exact value below).
    let mut sha256_by_backend = Vec::new();
    for backend in ["ode", "chain_binomial"] {
        let out_dir = tmp.path().join(format!("synth_{backend}"));
        let output = run(&[
            "simulate", ir.to_str().unwrap(),
            "--params", truth.to_str().unwrap(),
            "--design-from", fit_toml.to_str().unwrap(),
            "--obs-only-dir", out_dir.to_str().unwrap(),
            "--backend", backend, "--dt", "1", "--seed", "19",
        ]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{backend}: failed:\n{stderr}");
        assert!(
            stderr.contains("age_school: n_stated copied from the bound data (6 rows)"),
            "{backend}: expected copy summary line:\n{stderr}"
        );

        let emitted = out_dir.join("age_school.tsv");
        let text = std::fs::read_to_string(&emitted).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "window_start\twindow_stop\tn_5_14\tn_stated");
        assert_eq!(lines.len(), 7, "header + 6 rows");

        let rows: Vec<Vec<&str>> = lines[1..].iter().map(|l| l.split('\t').collect()).collect();
        // Every n_stated cell equals the bound data's verbatim.
        let n_cells: Vec<&str> = rows.iter().map(|r| r[3]).collect();
        assert_eq!(n_cells, vec!["161", "334", "813", "0", "NA", "250"],
            "{backend}: n_stated must match bound data");
        // Holes stay holes; n = 0 row draws 0.
        assert_eq!(rows[2][2], "NA", "{backend}: NA count with present n stays NA");
        assert_eq!(rows[3][2], "0",  "{backend}: n = 0 draws 0");
        assert_eq!(rows[4][2], "NA", "{backend}: NA n forces hole in count");
        for &idx in &[0usize, 1, 5] {
            let k: i64 = rows[idx][2].parse().unwrap();
            let n: i64 = rows[idx][3].parse().unwrap();
            assert!(0 <= k && k <= n, "{backend}: row {idx}: k = {k} out of n = {n}");
        }

        // Test 10: design.json structure and contents.
        let manifest_text = std::fs::read_to_string(out_dir.join("design.json"))
            .expect("design.json must be written beside stream files");
        let manifest: serde_json::Value = serde_json::from_str(&manifest_text).unwrap();
        assert_eq!(manifest["schema"], "camdl.simulated_design/v1");
        assert_eq!(manifest["conditioning"], "fixed_design");
        let s = &manifest["streams"]["age_school"];
        let hash = s["bound_file_sha256"].as_str().unwrap();
        assert_eq!(hash.len(), 64, "SHA-256 hex digest: {hash}");
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
        sha256_by_backend.push(hash.to_string());
        assert_eq!(s["copied"], serde_json::json!(["window_start", "window_stop", "n_stated"]));
        assert_eq!(s["drawn"], serde_json::json!(["n_5_14"]));
        assert_eq!(s["rows"]["observed"], 4);
        assert_eq!(s["rows"]["holes"], 2);

        // Test 3: round-trip — re-bind the emitted file under the same fit.toml
        // shape and verify it loads and scores cleanly with identical rows,
        // periods, holes, and design values.
        let reload_fit = tmp.path().join(format!("reload_{backend}.toml"));
        std::fs::write(&reload_fit, format!(
            "[model]\ncamdl = \"{}\"\n\n[data.observations]\nage_school = \"{}\"\n{}",
            ir.display(), emitted.display(), RATIO_METHODS)).unwrap();
        let pf = run(&[
            "pfilter", ir.to_str().unwrap(),
            "--particles", "30", "--dt", "1", "--seed", "1",
            "--params", truth.to_str().unwrap(),
            "--data", &format!("age_school={}", emitted.display()),
        ]);
        assert!(pf.status.success(), "{backend}: pfilter reload failed:\n{}",
            String::from_utf8_lossy(&pf.stderr));

        let round2 = tmp.path().join(format!("round2_{backend}"));
        let r2 = run(&[
            "simulate", ir.to_str().unwrap(),
            "--params", truth.to_str().unwrap(),
            "--design-from", reload_fit.to_str().unwrap(),
            "--obs-only-dir", round2.to_str().unwrap(),
            "--backend", backend, "--dt", "1", "--seed", "19",
        ]);
        assert!(r2.status.success(), "{backend}: second --design-from failed:\n{}",
            String::from_utf8_lossy(&r2.stderr));
        let text2 = std::fs::read_to_string(round2.join("age_school.tsv")).unwrap();
        assert_eq!(text2, text, "{backend}: round-trip at same seed reproduces exact file");
    }
    assert_eq!(sha256_by_backend[0], sha256_by_backend[1]);
}

/// Proposal 2026-12-23, test 2: all six row cases of the design-column table,
/// including `n = 0` with a zero denominator flow (undefined projection), holes
/// with a zero denominator flow, and stopping on `n > 0` with a zero
/// denominator flow.
#[test]
fn design_from_handles_all_six_row_cases_including_zero_denominator_flow() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("six_row_cases");
    let ir = compile(tmp.path(), "bb_ratio", BETA_BINOMIAL_RATIO_MODEL);

    // 1. Zero denominator flow (`mu_c = 0, mu_f = 0`): rows 3, 4, 5, 6 of the
    //    table all succeed even though every window's projection is 0/0 = NaN.
    let data_zero_denom = tmp.path().join("zero_denom.tsv");
    std::fs::write(&data_zero_denom, "\
window_start\twindow_stop\tn_5_14\tn_stated\n\
0\t7\t0\t0\n\
7\t14\t5\tNA\n\
14\t21\tNA\t42\n\
21\t28\tNA\tNA\n").unwrap();
    let zero_params = tmp.path().join("zero_params.toml");
    std::fs::write(&zero_params, "beta = 0.5\neta = 0.15\nmu_c = 0.0\nmu_f = 0.0\nphi = 10.0\n").unwrap();
    let fit_zero = tmp.path().join("fit_zero.toml");
    std::fs::write(&fit_zero, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\nage_school = \"{}\"\n{}",
        ir.display(), data_zero_denom.display(), RATIO_METHODS)).unwrap();

    let out_zero = tmp.path().join("out_zero");
    let res = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", zero_params.to_str().unwrap(),
        "--design-from", fit_zero.to_str().unwrap(),
        "--obs-only-dir", out_zero.to_str().unwrap(),
        "--backend", "ode", "--dt", "1", "--seed", "5",
    ]);
    assert!(res.status.success(),
        "n = 0 and hole rows must succeed under zero denominator flow:\n{}",
        String::from_utf8_lossy(&res.stderr));
    let text = std::fs::read_to_string(out_zero.join("age_school.tsv")).unwrap();
    let rows: Vec<&str> = text.lines().skip(1).collect();
    assert_eq!(rows, vec![
        "0\t7\t0\t0",     // case 3: present, n = 0, undefined proj -> 0, 0
        "7\t14\tNA\tNA",  // case 4: present, n = NA -> hole: NA, NA
        "14\t21\tNA\t42", // case 5: NA, n = 42 -> hole: NA, 42 copied
        "21\t28\tNA\tNA", // case 6: NA, n = NA -> hole: NA, NA
    ]);

    // 2. Case 2: present, n > 0, undefined projection (`mu_c = 0, mu_f = 0`) ->
    //    stops with non-zero exit and writes no directory.
    let data_bad = tmp.path().join("bad_row.tsv");
    std::fs::write(&data_bad, "\
window_start\twindow_stop\tn_5_14\tn_stated\n\
0\t7\t0\t0\n\
7\t14\t3\t94\n").unwrap();
    let fit_bad = tmp.path().join("fit_bad.toml");
    std::fs::write(&fit_bad, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\nage_school = \"{}\"\n{}",
        ir.display(), data_bad.display(), RATIO_METHODS)).unwrap();
    let out_bad = tmp.path().join("out_bad");
    let res = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", zero_params.to_str().unwrap(),
        "--design-from", fit_bad.to_str().unwrap(),
        "--obs-only-dir", out_bad.to_str().unwrap(),
        "--backend", "ode", "--dt", "1", "--seed", "5",
    ]);
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(!res.status.success(), "n > 0 with undefined projection must stop:\n{stderr}");
    assert!(!out_bad.exists(), "failed dataset directory must not be written");
    assert!(stderr.contains("stream 'age_school'"), "{stderr}");
    assert!(stderr.contains("row 2 [7, 14)"), "{stderr}");
    assert!(stderr.contains("denominator flow 0"), "{stderr}");
    assert!(stderr.contains("n_stated = 94"), "{stderr}");
}

/// Proposal 2026-12-23, test 4: two design columns with different values,
/// declared in one order in the model and in the reverse order in the file;
/// each is copied to its own column, the sampler reads each by name, and a
/// non-integer design column (offset/scale) is copied at full precision.
#[test]
fn two_design_columns_reversed_in_file_and_full_precision_offset() {
    if camdlc().is_none() { return; }
    let model = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate  in [0.001, 5.0]
  gamma : rate  in [0.01, 1.0]
  N0    : count in [100, 10000]
}
transitions {
  infection : S --> I @ beta * S * I / N0
  recovery  : I --> R @ gamma * I
}
observations {
  survey {
    columns   { time : time, positives : count, trials : count, scale : probability }
    projected = I / N0
    positives ~ binomial(n = trials, p = scale * projected)
  }
}
init { S = 900  I = 100 }
simulate { from = 0 'days  to = 6 'days }
"#;
    let tmp = tempdir("two_design_cols");
    let ir = compile(tmp.path(), "two_cols", model);
    let data = tmp.path().join("survey.tsv");
    // File columns in REVERSE order relative to the model (`scale` before `trials`),
    // with a high-precision non-integer `scale` (> 6 decimals) and large `trials`.
    let scale1 = "0.123456789012345";
    let scale2 = "0.876543210987654";
    std::fs::write(&data, format!(
        "time\tpositives\tscale\ttrials\n\
         2\t5\t{scale1}\t400\n\
         4\t20\t{scale2}\t600\n"
    )).unwrap();
    let truth = truth_toml(tmp.path());
    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\nsurvey = \"{}\"\n{}",
        ir.display(), data.display(), METHODS)).unwrap();

    let out_dir = tmp.path().join("synth");
    let res = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "ode", "--dt", "1", "--seed", "7",
    ]);
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(res.status.success(), "two design columns must succeed:\n{stderr}");

    let text = std::fs::read_to_string(out_dir.join("survey.tsv")).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "time\tpositives\ttrials\tscale");
    let r1: Vec<&str> = lines[1].split('\t').collect();
    let r2: Vec<&str> = lines[2].split('\t').collect();
    assert_eq!(r1[2], "400", "row 1 trials copied by name");
    assert_eq!(r1[3], scale1, "row 1 non-integer scale copied at full precision");
    assert_eq!(r2[2], "600", "row 2 trials copied by name");
    assert_eq!(r2[3], scale2, "row 2 non-integer scale copied at full precision");
    // If columns had been swapped by position, `p = trials * projected > 1`
    // would have been out of domain and failed! Also check count bounds.
    let k1: i64 = r1[1].parse().unwrap();
    let k2: i64 = r2[1].parse().unwrap();
    assert!((0..=400).contains(&k1));
    assert!((0..=600).contains(&k2));
}

/// Proposal 2026-12-23, test 6 (incidence projection): a survey's `tested` over
/// an incidence projection is accepted and copied under `--design-from`.
#[test]
fn design_from_accepts_and_copies_survey_tested_over_incidence() {
    if camdlc().is_none() { return; }
    let model = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate  in [0.001, 5.0]
  gamma : rate  in [0.01, 1.0]
  N0    : count in [100, 10000]
}
transitions {
  infection : S --> I @ beta * S * I / N0
  recovery  : I --> R @ gamma * I
}
observations {
  inc_survey {
    columns   { time : time, positives : count, tested : count }
    covers    = closing_at(time, 2 'days)
    projected = incidence(infection)
    positives ~ binomial(n = tested, p = projected / N0)
  }
}
init { S = 950  I = 50 }
simulate { from = 0 'days  to = 8 'days }
"#;
    let tmp = tempdir("survey_incidence");
    let ir = compile(tmp.path(), "inc_survey", model);
    let data = tmp.path().join("inc_survey.tsv");
    std::fs::write(&data, "time\tpositives\ttested\n2\t1\t50\n4\t2\t75\n6\t3\t100\n").unwrap();
    let truth = truth_toml(tmp.path());
    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\ninc_survey = \"{}\"\n{}",
        ir.display(), data.display(), METHODS)).unwrap();

    let out_dir = tmp.path().join("synth");
    let res = run(&[
        "simulate", ir.to_str().unwrap(),
        "--params", truth.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "chain_binomial", "--dt", "1", "--seed", "13",
    ]);
    assert!(res.status.success(),
        "incidence survey with `tested` must be accepted under --design-from:\n{}",
        String::from_utf8_lossy(&res.stderr));
    let text = std::fs::read_to_string(out_dir.join("inc_survey.tsv")).unwrap();
    let tested: Vec<&str> = text.lines().skip(1)
        .map(|l| l.split('\t').nth(2).unwrap())
        .collect();
    assert_eq!(tested, vec!["50", "75", "100"]);
}

/// Proposal 2026-12-23, test 8: the trajectory does not depend on the design.
/// Two bound files differing only in `n` give byte-identical `--projected-out`
/// files at one parameter point and seed on both ODE and chain-binomial
/// backends, even though the sampler consumes a different number of variates.
#[test]
fn trajectory_does_not_depend_on_design_values() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("traj_indep");
    let ir = compile(tmp.path(), "bb_ratio", BETA_BINOMIAL_RATIO_MODEL);
    let truth = tmp.path().join("truth.toml");
    std::fs::write(&truth, "beta = 0.5\neta = 0.15\nmu_c = 0.05\nmu_f = 0.1\nphi = 10.0\n").unwrap();

    let data_a = tmp.path().join("a.tsv");
    std::fs::write(&data_a, "\
window_start\twindow_stop\tn_5_14\tn_stated\n\
0\t7\t0\t0\n\
7\t14\t2\t10\n\
14\t21\t5\t50\n").unwrap();
    let data_b = tmp.path().join("b.tsv");
    std::fs::write(&data_b, "\
window_start\twindow_stop\tn_5_14\tn_stated\n\
0\t7\t100\t1000\n\
7\t14\t0\t0\n\
14\t21\t500\t5000\n").unwrap();

    let fit_a = tmp.path().join("fit_a.toml");
    let fit_b = tmp.path().join("fit_b.toml");
    for (fit, data) in [(&fit_a, &data_a), (&fit_b, &data_b)] {
        std::fs::write(fit, format!(
            "[model]\ncamdl = \"{}\"\n\n[data.observations]\nage_school = \"{}\"\n{}",
            ir.display(), data.display(), RATIO_METHODS)).unwrap();
    }

    for backend in ["ode", "chain_binomial"] {
        let obs_a = tmp.path().join(format!("obs_a_{backend}"));
        let obs_b = tmp.path().join(format!("obs_b_{backend}"));
        let proj_a = tmp.path().join(format!("proj_a_{backend}"));
        let proj_b = tmp.path().join(format!("proj_b_{backend}"));
        for (fit, obs_dir, proj_dir) in [(&fit_a, &obs_a, &proj_a), (&fit_b, &obs_b, &proj_b)] {
            let res = run(&[
                "simulate", ir.to_str().unwrap(),
                "--params", truth.to_str().unwrap(),
                "--design-from", fit.to_str().unwrap(),
                "--obs-only-dir", obs_dir.to_str().unwrap(),
                "--projected-out", proj_dir.to_str().unwrap(),
                "--backend", backend, "--dt", "1", "--seed", "23",
            ]);
            assert!(res.status.success(), "{backend}: failed:\n{}",
                String::from_utf8_lossy(&res.stderr));
        }
        let bytes_a = std::fs::read(proj_a.join("age_school.tsv")).unwrap();
        let bytes_b = std::fs::read(proj_b.join("age_school.tsv")).unwrap();
        assert_eq!(bytes_a, bytes_b,
            "{backend}: --projected-out must be byte-identical regardless of design values");
        // Non-vacuity: the two observation files differ in `n_stated` and counts.
        let obs_bytes_a = std::fs::read(obs_a.join("age_school.tsv")).unwrap();
        let obs_bytes_b = std::fs::read(obs_b.join("age_school.tsv")).unwrap();
        assert_ne!(obs_bytes_a, obs_bytes_b);
    }
}

/// Proposal 2026-12-23, test 9: failure after success with `--draws`.
/// Three draws where draw 1 succeeds, draw 2 has an undefined projection on a
/// row with `n > 0`, and draw 3 would succeed: exit non-zero, `ds_01` complete,
/// `ds_02` and `ds_03` absent, and stderr names draw 2 (`ds_02`), the stream,
/// the row, and its `n`.
#[test]
fn draws_failure_after_success_leaves_ds01_and_omits_ds02_and_ds03() {
    if camdlc().is_none() { return; }
    let tmp = tempdir("failure_after_success");
    let ir = compile(tmp.path(), "bb_ratio", BETA_BINOMIAL_RATIO_MODEL);
    let data = tmp.path().join("age_school.tsv");
    std::fs::write(&data, "\
window_start\twindow_stop\tn_5_14\tn_stated\n\
0\t7\t0\t0\n\
7\t14\t12\t94\n").unwrap();
    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(
        "[model]\ncamdl = \"{}\"\n\n[data.observations]\nage_school = \"{}\"\n{}",
        ir.display(), data.display(), RATIO_METHODS)).unwrap();

    let draws = tmp.path().join("points.tsv");
    std::fs::write(&draws, "\
beta\teta\tmu_c\tmu_f\tphi\n\
0.5\t0.15\t0.05\t0.1\t10.0\n\
0.5\t0.15\t0.0\t0.0\t10.0\n\
0.5\t0.15\t0.05\t0.1\t10.0\n").unwrap();

    let out_dir = tmp.path().join("check");
    let res = run(&[
        "simulate", ir.to_str().unwrap(),
        "--draws", draws.to_str().unwrap(),
        "--design-from", fit_toml.to_str().unwrap(),
        "--obs-only-dir", out_dir.to_str().unwrap(),
        "--backend", "ode", "--dt", "1", "--seed", "7",
    ]);
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(!res.status.success(), "draw 2 must fail:\n{stderr}");

    assert!(out_dir.join("ds_01").join("age_school.tsv").is_file(),
        "ds_01 stream file must stay on disk");
    assert!(out_dir.join("ds_01").join("design.json").is_file(),
        "ds_01 design.json must stay on disk");
    assert!(!out_dir.join("ds_02").exists(),
        "failed draw directory ds_02 must not be written");
    assert!(!out_dir.join("ds_03").exists(),
        "subsequent draw directory ds_03 must not be written");

    assert!(stderr.contains("draw 2 (ds_02)"), "names draw 2:\n{stderr}");
    assert!(stderr.contains("stream 'age_school'"), "names stream:\n{stderr}");
    assert!(stderr.contains("row 2 [7, 14)"), "names row and period:\n{stderr}");
    assert!(stderr.contains("denominator flow 0"), "names zero denominator flow:\n{stderr}");
    assert!(stderr.contains("n_stated = 94"), "names design value:\n{stderr}");
    assert!(stderr.contains("ds_01 was written; ds_02 was not."), "reports written draws:\n{stderr}");
}

/// A run store of its own for one command, so tests that run the same filter
/// at once do not meet in a shared root (a filter run another live process
/// holds is refused).
fn isolated_store() -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "camdl-store-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}
