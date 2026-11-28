//! A free-forward `camdl predict` row past the data has one role, in the
//! prediction and in its score: `held_out` where the fit holds a held-out row
//! at that time, `future` otherwise.
//!
//! The model is `tests/fixtures/forecast/two_cadence_sir.camdl`, a
//! chain-binomial SIR that runs to day 63.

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
