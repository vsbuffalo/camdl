//! Past a stream's last data row, a free-forward `camdl predict` writes the
//! periods the stream declares, up to `simulate { to }`
//! (`docs/engineering/forecasting.md` §1.5).
//!
//! The declared periods come from a uniform `covers` form, which tiles time
//! at its width from the stream's last row, or else from the stream's
//! `emit_schedule`. A stream that declares neither (an instant stream, or a
//! window-column stream, with no `emit_schedule`) writes no row past its data,
//! and the run says so. The spacing of the stream's past rows is never read:
//! each fixture below has rows whose spacing would suggest a different
//! rhythm from the declared one.
//!
//! A row past the data has one role, in the prediction and in its score:
//! `held_out` where the fit holds a held-out row at that time, `future`
//! otherwise.
//!
//! The model is `tests/fixtures/forecast/two_cadence_sir.camdl`, a
//! chain-binomial SIR that runs to day 63, predicted at a parameter point
//! except where a stored fit is needed for its held-out rows.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn binary() -> PathBuf {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release/camdl");
    assert!(bin.exists(), "release camdl binary missing: {} — run `make build-rust`", bin.display());
    bin
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/forecast").join(name)
}

fn run(dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(binary()).env_remove("CLICOLOR_FORCE")
        .args(args)
        .current_dir(dir)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_STORE", dir.join("results"))
        .output()
        .expect("spawn camdl")
}

/// Everything the command said, on either channel.
fn said(o: &std::process::Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

fn walk(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            if e.path().is_dir() { stack.push(e.path()) } else { found.push(e.path()) }
        }
    }
    found
}

/// The one file named `name` under the store.
fn the_file(dir: &Path, name: &str) -> PathBuf {
    let found: Vec<PathBuf> = walk(&dir.join("results")).into_iter()
        .filter(|p| p.file_name().is_some_and(|n| n == name))
        .collect();
    assert_eq!(found.len(), 1, "one {name}: {found:?}");
    found[0].clone()
}

/// Rows of a TSV as header-keyed maps.
fn rows(path: &Path) -> Vec<HashMap<String, String>> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let header: Vec<String> = lines.next().unwrap().split('\t').map(String::from).collect();
    lines.map(|l| header.iter().cloned().zip(l.split('\t').map(String::from)).collect()).collect()
}

/// The free-forward rows of the predictive table of `stream`, read from the prediction's
/// `predictive/` folder (the `observed/` folder holds a file of the same
/// name).
fn predictive(dir: &Path, stream: &str) -> Vec<HashMap<String, String>> {
    let manifest = the_file(dir, "predictive.json");
    rows(&manifest.parent().unwrap().join("predictive").join(format!("{stream}.tsv")))
        .into_iter()
        .filter(|r| r["mode"] == "free_forward")
        .collect()
}

/// The `time` of each free-forward row of `stream`.
fn ff_times(dir: &Path, stream: &str) -> Vec<f64> {
    predictive(dir, stream).iter().map(|r| r["time"].parse().unwrap()).collect()
}

/// The fixture model with its observation block replaced by `observations`
/// and, when given, an `output` block.
fn model(observations: &str, output: Option<&str>) -> String {
    let src = std::fs::read_to_string(fixture("two_cadence_sir.camdl")).unwrap();
    let start = src.find("observations {").expect("an observations block");
    let mut out = src[..start].to_string();
    out.push_str(observations);
    if let Some(o) = output {
        out.push('\n');
        out.push_str(o);
        out.push('\n');
    }
    out
}

/// A free-forward prediction of `model_src` at a parameter point, with each
/// `(stream, file, contents)` bound as data. Returns what the run said.
fn predict_at_a_point(dir: &Path, model_src: &str, data: &[(&str, &str, &str)]) -> String {
    std::fs::write(dir.join("model.camdl"), model_src).unwrap();
    let mut args: Vec<String> = ["predict", "model.camdl", "--condition", "none", "--n-draws", "4",
        "--param", "beta=0.5", "--param", "gamma=0.25", "--param", "rho=0.5", "--param", "k=10",
        "--param", "N0=1000", "--param", "I0=5"]
        .into_iter().map(String::from).collect();
    for (stream, file, contents) in data {
        std::fs::write(dir.join(file), contents).unwrap();
        args.push("--data".into());
        args.push(format!("{stream}={file}"));
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = run(dir, &args);
    assert!(out.status.success(), "predict: {}", said(&out));
    said(&out)
}

/// A weekly incidence stream tiled by `closing_at(time, 7 'days)`.
const WEEKLY_TILED: &str = r#"observations {
  weekly_cases {
    columns       { time : time, weekly_cases : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(infection)
    weekly_cases ~ neg_binomial(mean = rho * projected, r = k)
  }
}
"#;

/// Weekly rows ending on days 7 to 42.
const WEEKLY_TO_42: &str = "time\tweekly_cases\n7\t13\n14\t89\n21\t135\n28\t127\n35\t7\n42\t0\n";

/// An output grid every 14 days, which records no snapshot at the end of
/// every other week.
const FORTNIGHTLY_GRID: &str = "output { trajectories { every = 14 'days } }";

#[test]
fn a_declared_tiling_writes_its_periods_past_the_data_to_simulate_to() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    predict_at_a_point(dir, &model(WEEKLY_TILED, Some(FORTNIGHTLY_GRID)), &[("weekly_cases", "weekly.tsv", WEEKLY_TO_42)]);
    assert_eq!(
        ff_times(dir, "weekly_cases"),
        [7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0],
        "the 7-day tiling continues from the last row to simulate {{ to }} = 63",
    );
}

/// A window-column stream whose `emit_schedule` gives its periods.
const WINDOWED_SCHEDULED: &str = r#"observations {
  weekly_cases {
    columns       { opens : window_start, closes : window_stop, weekly_cases : count }
    projected     = incidence(infection)
    emit_schedule = every 7 'days
    weekly_cases ~ neg_binomial(mean = rho * projected, r = k)
  }
}
"#;

const WINDOWS_WITH_GAPS: &str =
    "opens\tcloses\tweekly_cases\n0\t7\t13\n7\t14\t89\n21\t28\t127\n35\t42\t0\n";

#[test]
fn an_emit_schedule_writes_its_periods_past_the_data_to_simulate_to() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    predict_at_a_point(dir, &model(WINDOWED_SCHEDULED, None), &[("weekly_cases", "weekly.tsv", WINDOWS_WITH_GAPS)]);
    assert_eq!(
        ff_times(dir, "weekly_cases"),
        [7.0, 14.0, 28.0, 42.0, 49.0, 56.0, 63.0],
        "the schedule's periods [42, 49), [49, 56) and [56, 63) follow the data",
    );
}

/// Two streams that declare no rhythm: a state read at the instants its rows
/// name, and per-row windows, neither with an `emit_schedule`.
const NO_RHYTHM: &str = r#"observations {
  prevalence {
    columns       { time : time, prevalence : count }
    projected     = I
    prevalence ~ poisson(rate = rho * projected)
  }
  windowed {
    columns       { opens : window_start, closes : window_stop, windowed : count }
    projected     = incidence(infection)
    windowed ~ neg_binomial(mean = rho * projected, r = k)
  }
}
"#;

#[test]
fn a_stream_with_no_declared_rhythm_writes_no_row_past_its_data_and_says_so() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let text = predict_at_a_point(dir, &model(NO_RHYTHM, None), &[
        ("prevalence", "prevalence.tsv", "time\tprevalence\n7\t5\n14\t20\n21\t30\n28\t25\n35\t12\n42\t4\n"),
        ("windowed", "windowed.tsv", "opens\tcloses\twindowed\n0\t7\t13\n7\t14\t89\n14\t21\t135\n21\t28\t127\n28\t35\t7\n35\t42\t0\n"),
    ]);
    let weeks = [7.0, 14.0, 21.0, 28.0, 35.0, 42.0];
    assert_eq!(ff_times(dir, "prevalence"), weeks, "an instant stream with no schedule stops at its data");
    assert_eq!(ff_times(dir, "windowed"), weeks, "a window-column stream with no schedule stops at its data");
    for stream in ["prevalence", "windowed"] {
        let note = text.lines()
            .find(|l| l.contains(&format!("stream '{stream}'")) && l.contains("past its data"))
            .unwrap_or_else(|| panic!("a note names '{stream}':\n{text}"));
        assert!(text.contains("emit_schedule"), "the note for '{stream}' says to add an emit_schedule: {note}\n{text}");
    }
}

/// An output grid that records no snapshot on day 56.
const GRID_WITHOUT_DAY_56: &str =
    "output { trajectories { at = [0, 7, 14, 21, 28, 35, 42, 49, 63] } }";

#[test]
fn a_tail_is_not_cut_short_where_the_output_grid_has_no_time() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    predict_at_a_point(dir, &model(WEEKLY_TILED, Some(GRID_WITHOUT_DAY_56)), &[("weekly_cases", "weekly.tsv", WEEKLY_TO_42)]);
    assert_eq!(
        ff_times(dir, "weekly_cases"),
        [7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0],
        "every declared week to simulate {{ to }} is written, whatever the output grid records",
    );
}

/// The roles of a stored fit's free-forward rows past its data, in the
/// prediction and in its score. `holdout_after = 24` over weekly rows to day
/// 42: the rows ending 28, 35 and 42 are held out, and the weeks ending 49,
/// 56 and 63 have no row in the fit's data. The score's outcomes cover every
/// week to 63.
#[test]
fn a_row_past_the_data_takes_one_role_in_the_prediction_and_its_score() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("model.camdl"), model(WEEKLY_TILED, None)).unwrap();
    std::fs::write(dir.join("weekly.tsv"), WEEKLY_TO_42).unwrap();
    std::fs::copy(fixture("weekly_cases.tsv"), dir.join("outcomes.tsv")).unwrap();
    std::fs::write(dir.join("fit.toml"), r#"store = "results"

[model]
camdl = "model.camdl"

[data]
holdout_after = 24.0

[data.observations]
weekly_cases = "weekly.tsv"

[estimate]
beta = { bounds = [0.2, 1.0], start = 0.5 }

[fixed]
gamma = 0.25
rho   = 0.5
k     = 10.0
N0    = 1000
I0    = 5

[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
particles = 100
iterations = 60
burn_in = 20
thin = 1
"#).unwrap();
    let out = run(dir, &["fit", "run", "fit.toml", "--seed", "1", "--label", "fit"]);
    assert!(out.status.success(), "fit run: {}", said(&out));
    let out = run(dir, &["predict", "@fit", "--condition", "none", "--n-draws", "4", "--label", "p"]);
    assert!(out.status.success(), "predict: {}", said(&out));
    let out = run(dir, &["score", "@p", "--data", "weekly_cases=outcomes.tsv"]);
    assert!(out.status.success(), "score: {}", said(&out));

    let expected: Vec<(f64, &str)> = vec![
        (7.0, "trained"), (14.0, "trained"), (21.0, "trained"),
        (28.0, "held_out"), (35.0, "held_out"), (42.0, "held_out"),
        (49.0, "future"), (56.0, "future"), (63.0, "future"),
    ];
    let predicted: Vec<(f64, String)> = predictive(dir, "weekly_cases").iter()
        .map(|r| (r["time"].parse().unwrap(), r["role"].clone()))
        .collect();
    let scored: Vec<(f64, String)> = rows(&the_file(dir, "scored_rows.tsv")).iter()
        .map(|r| (r["t_stop"].parse().unwrap(), r["role"].clone()))
        .collect();
    let expected: Vec<(f64, String)> = expected.into_iter().map(|(t, r)| (t, r.to_string())).collect();
    assert_eq!(predicted, expected, "the prediction's roles");
    assert_eq!(scored, expected, "the score's roles, row for row the prediction's");
}
