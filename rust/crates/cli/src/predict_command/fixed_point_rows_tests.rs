//! A fixed point given `--holdout-after` records its rows after the cut as
//! target rows (gh#1429): its free-forward prediction predicts each of them,
//! or, when one cannot be predicted, says which and why. Under the default
//! stream selection such a stream is left out, with a warning and an entry in
//! `report.json`; a stream `--stream` asked for refuses the request; and when
//! no stream is left the request is refused.

use super::*;

/// A closed SIR model with one stream per way a row after the cut can fall
/// outside the periods a stream declares:
///
/// - `prev`, the number infected read at each row's time, a state read whose
///   `emit_schedule` gives the weekly instants 7, 14, 21, ...;
/// - `daily`, the infections of the day each row closes;
/// - `win`, the infections of each row's own window
///   (`window_start`/`window_stop`), with no `emit_schedule`;
/// - `weekly`, the infections of the seven days each row closes, with an
///   `emit_schedule` whose weeks close at 7, 14, 21, ...;
/// - `survey`, positives out of the row's `tested`, a design column.
const ROWS_MODEL: &str = r#"
time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters {
  beta  : rate        in [0.05, 2.0]  ~ log_normal(mu = -0.7, sigma = 0.3)
  gamma : rate        in [0.05, 1.0]
  rho   : probability in [0.05, 1.0]
  N0    : count
  I0    : count
}
transitions {
  infection : S --> I  @ beta * S * I / N
  recovery  : I --> R  @ gamma * I
}
init {
  S = N0 - I0
  I = I0
  R = 0
}
simulate { from = 0 'days  to = 30 'days }
observations {
  prev {
    columns       { time : time, prev : count }
    projected     = I
    emit_schedule = every 7 'days
    prev ~ poisson(rate = rho * projected)
  }
  daily {
    columns       { time : time, daily : count }
    covers        = closing_at(time, 1 'days)
    projected     = incidence(infection)
    emit_schedule = every 1 'days
    daily ~ poisson(rate = rho * projected)
  }
  win {
    columns       { window_start : window_start, window_stop : window_stop, win : count }
    projected     = incidence(infection)
    win ~ poisson(rate = rho * projected)
  }
  weekly {
    columns       { time : time, weekly : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(infection)
    emit_schedule = every 7 'days
    weekly ~ poisson(rate = rho * projected)
  }
  survey {
    columns       { time : time, positives : count, tested : count }
    projected     = I / N
    emit_schedule = every 7 'days
    positives ~ binomial(n = tested, p = projected)
  }
}
"#;

const ROWS_POINT: &str = "beta = 0.5\ngamma = 0.25\nrho = 0.5\nN0 = 1000\nI0 = 5\n";

/// A fresh store and working directory holding [`ROWS_MODEL`], its point and
/// `files`.
fn rows_workdir(files: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf, tempfile::TempDir) {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    std::fs::write(cwd.path().join("rows.camdl"), ROWS_MODEL).unwrap();
    std::fs::write(cwd.path().join("rows_point.toml"), ROWS_POINT).unwrap();
    for (name, text) in files {
        std::fs::write(cwd.path().join(name), text).unwrap();
    }
    (fresh, root, cwd)
}

/// The free-forward fixed-point prediction of [`ROWS_MODEL`] cut after
/// `cut`, with `extra` arguments (each `--data` among them).
fn rows_predict(cwd: &Path, root: &Path, cut: &str, extra: &[&str]) -> Output {
    let line: Vec<&str> = [
        &["predict", "rows.camdl", "--params", "rows_point.toml", "--condition", "none", "--n-draws", "4", "--holdout-after", cut][..],
        extra,
    ]
    .concat();
    predict_in(cwd, root, &line)
}

/// The one stored prediction's folder.
fn the_prediction(root: &Path) -> PathBuf {
    let found = predictions(root);
    assert_eq!(found.len(), 1, "{found:#?}");
    found[0].0.clone()
}

/// The rows of `predictive/<stream>.tsv` in `folder`.
fn predictive_rows(folder: &Path, stream: &str) -> Vec<BTreeMap<String, String>> {
    let path = folder.join(format!("predictive/{stream}.tsv"));
    tsv_rows(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

/// The roles of the rows of `rows` labelled `t`.
fn roles_at(rows: &[BTreeMap<String, String>], t: f64) -> Vec<String> {
    rows.iter().filter(|r| r["time"].parse::<f64>().unwrap() == t).map(|r| r["role"].clone()).collect()
}

/// Assert that the prediction under `root` holds a `held_out` row of
/// `stream` at each time of `held_out`, and none `held_out` elsewhere.
fn assert_held_out_rows(root: &Path, stream: &str, held_out: &[f64]) {
    let rows = predictive_rows(&the_prediction(root), stream);
    for &t in held_out {
        assert_eq!(roles_at(&rows, t), ["held_out"], "{stream}: the row after the cut at t = {t}: {rows:#?}");
    }
    let held: Vec<f64> =
        rows.iter().filter(|r| r["role"] == "held_out").map(|r| r["time"].parse::<f64>().unwrap()).collect();
    assert_eq!(held, held_out, "{stream}: the held-out rows are the rows after the cut: {rows:#?}");
}

/// Case 1: rows after the cut at times off the stream's declared periods.
/// `prev` declares the instants 7, 14, 21, 28; its rows after the cut are
/// at 17 and 24, which no declared instant is, and each is predicted at its
/// own time.
#[test]
fn a_fixed_point_predicts_its_rows_off_the_declared_periods() {
    let prev = "time\tprev\n7\t3\n14\t5\n17\t6\n24\t4\n";
    let (_fresh, root, cwd) = rows_workdir(&[("prev.tsv", prev)]);
    let out = rows_predict(cwd.path(), &root, "14", &["--data", "prev=prev.tsv"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_held_out_rows(&root, "prev", &[17.0, 24.0]);
}

/// Case 3: a stream whose rows come from window columns and which has no
/// `emit_schedule` declares no rhythm, so it has no periods past its data;
/// its rows after the cut are predicted over their own windows.
#[test]
fn a_fixed_point_predicts_the_window_rows_of_a_stream_with_no_schedule() {
    let win = "window_start\twindow_stop\twin\n0\t5\t4\n5\t10\t9\n10\t12\t7\n12\t15\t11\n";
    let (_fresh, root, cwd) = rows_workdir(&[("win.tsv", win)]);
    let out = rows_predict(cwd.path(), &root, "10", &["--data", "win=win.tsv"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_held_out_rows(&root, "win", &[12.0, 15.0]);
}

/// Case 4: a stream whose rows report weeks that close at 10, 17, 24, 31
/// while its `emit_schedule` closes weeks at 7, 14, 21, 28: the two
/// disagree, so no period past the data is declared, and the rows after the
/// cut are predicted over the weeks they report.
#[test]
fn a_fixed_point_predicts_its_rows_where_the_schedule_conflicts() {
    let weekly = "time\tweekly\n10\t20\n17\t40\n24\t35\n";
    let (_fresh, root, cwd) = rows_workdir(&[("weekly.tsv", weekly)]);
    let out = rows_predict(cwd.path(), &root, "17", &["--data", "weekly=weekly.tsv"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_held_out_rows(&root, "weekly", &[24.0]);
}

/// Case 5: a likelihood that reads a design column. The target rows record
/// each row's `tested`, so each row after the cut is predicted at its own
/// number tested, not at zero.
#[test]
fn a_fixed_point_predicts_its_rows_at_their_recorded_design() {
    let survey = "time\tpositives\ttested\n7\t1\t40\n14\t5\t40\n21\t8\t400\n28\tNA\t400\n";
    let (_fresh, root, cwd) = rows_workdir(&[("survey.tsv", survey)]);
    let out = rows_predict(cwd.path(), &root, "14", &["--data", "survey=survey.tsv"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_held_out_rows(&root, "survey", &[21.0, 28.0]);
    let rows = predictive_rows(&the_prediction(&root), "survey");
    for t in [21.0, 28.0] {
        let r = rows.iter().find(|r| r["time"].parse::<f64>().unwrap() == t).unwrap();
        assert!(r["q95"].parse::<f64>().unwrap() > 0.0, "drawn at tested = 400, not 0: {r:?}");
    }
}

/// Case 5, refused: a row after the cut whose design column is `NA` has no
/// value to draw its prediction at. Asked for by `--stream`, the request is
/// refused, naming the row and the column.
#[test]
fn a_fixed_point_refuses_a_row_after_the_cut_with_no_design() {
    let survey = "time\tpositives\ttested\n7\t1\t40\n14\t5\t40\n21\t8\tNA\n28\t3\t40\n";
    let (_fresh, root, cwd) = rows_workdir(&[("survey.tsv", survey)]);
    let out = rows_predict(cwd.path(), &root, "14", &["--data", "survey=survey.tsv", "--stream", "survey"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("--stream asked for stream `survey`") && err.contains("t = 21") && err.contains("tested"), "{err}");
    assert!(predictions(&root).is_empty(), "nothing is stored: {err}");
}

/// Case 2: rows after the cut that end after `simulate { to }`, which the
/// run does not reach. Under the default selection the stream is left out,
/// with a warning naming its rows and an entry in `report.json`, and the
/// other stream is predicted; asked for by `--stream` the request is
/// refused; and with no other stream bound, no stream is left and the
/// request is refused.
#[test]
fn a_fixed_point_refuses_its_rows_past_the_end_of_the_run() {
    let daily = (1..=33).fold("time\tdaily\n".to_string(), |s, t| s + &format!("{t}\t{}\n", 2 + t % 5));
    let prev = "time\tprev\n7\t3\n14\t5\n21\t6\n28\t4\n";
    let files = [("daily.tsv", daily.as_str()), ("prev.tsv", prev)];
    let both = ["--data", "daily=daily.tsv", "--data", "prev=prev.tsv"];

    let (_fresh, root, cwd) = rows_workdir(&files);
    let out = rows_predict(cwd.path(), &root, "20", &both);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(err.contains("daily") && err.contains("t = 31") && err.contains("t = 33") && err.contains("t = 30"), "the warning names the rows and the end of the run: {err}");
    let folder = the_prediction(&root);
    assert!(!folder.join("predictive/daily.tsv").exists(), "daily is left out");
    assert_held_out_rows(&root, "prev", &[21.0, 28.0]);
    let report: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(folder.join("report.json")).unwrap()).unwrap();
    let skipped = report["skipped"].as_array().unwrap();
    let daily_entry = skipped.iter().find(|s| s["stream"] == "daily").unwrap_or_else(|| panic!("{report:#}"));
    assert!(daily_entry["reason"]["held_out_rows_refused"]["refusal"].as_str().is_some_and(|r| r.contains("t = 31")), "{report:#}");

    let (_fresh, root, cwd) = rows_workdir(&files);
    let out = rows_predict(cwd.path(), &root, "20", &[&both[..], &["--stream", "daily"]].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("--stream") && err.contains("t = 31"), "{err}");
    assert!(predictions(&root).is_empty(), "nothing is stored: {err}");

    let (_fresh, root, cwd) = rows_workdir(&files);
    let out = rows_predict(cwd.path(), &root, "20", &["--data", "daily=daily.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("no observation stream can be predicted") && err.contains("t = 31"), "{err}");
    assert!(predictions(&root).is_empty(), "nothing is stored: {err}");
}

/// A fit of [`ROWS_MODEL`]'s `prev` stream, its rows after day 14 held out.
const ROWS_FIT: &str = r#"[model]
camdl = "rows.camdl"

[data]
holdout_after = 14.0

[data.observations]
prev = "prev.tsv"

[estimate]
beta = { bounds = [0.2, 1.0], start = 0.5 }

[fixed]
gamma = 0.25
rho   = 0.5
N0    = 1000
I0    = 5

[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 1
particles = 20
iterations = 12
burn_in = 2
thin = 1
"#;

/// A stored fit's held-out rows of its training file are predicted as rows
/// of their stream, as a fixed point's rows after the cut are: `prev`'s
/// held-out rows at 17 and 24 are off the instants its `emit_schedule`
/// declares, and each is predicted at its own time.
#[test]
fn a_stored_fits_held_out_rows_off_the_declared_periods_are_predicted() {
    let prev = "time\tprev\n7\t3\n14\t5\n17\t6\n24\t4\n";
    let (_fresh, root, cwd) = rows_workdir(&[("prev.tsv", prev), ("rows_fit.toml", ROWS_FIT)]);
    let fitted = predict_in(cwd.path(), &root, &["fit", "run", "rows_fit.toml", "--label", "rows"]);
    assert!(fitted.status.success(), "{}", String::from_utf8_lossy(&fitted.stderr));
    let out = predict_in(cwd.path(), &root, &["predict", "@rows", "--condition", "none", "--n-draws", "4"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_held_out_rows(&root, "prev", &[17.0, 24.0]);
}

/// A stored fit keeps no design column of its held-out rows, so a held-out
/// row of a stream whose likelihood reads one has nothing to be drawn at.
/// `@fit`'s survey rows after day 24 are left out of the free-forward
/// prediction alone, with a warning naming the stream, the rows and the
/// remedy and an entry in `report.json`; survey's training rows and its
/// one-step band are written, and the other streams' held-out rows are
/// predicted.
#[test]
fn a_stored_fits_held_out_rows_with_no_design_are_left_out_alone() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let out = predict_in(cwd.path(), &root, &["predict", "@fit", "--n-draws", "4", "--particles", "20"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(
        err.contains("warning: predict:") && err.contains("`survey`") && err.contains("t = 28, t = 35, t = 42")
            && err.contains("tested") && err.contains("--data survey=FILE"),
        "{err}"
    );
    let folder = the_prediction(&root);
    let survey = predictive_rows(&folder, "survey");
    let at = |condition: &str| -> Vec<f64> {
        survey.iter().filter(|r| r["condition"] == condition).map(|r| r["time"].parse::<f64>().unwrap()).collect()
    };
    assert_eq!(at("none"), [7.0, 14.0, 21.0], "survey's free-forward rows are its training rows: {survey:#?}");
    assert_eq!(at("filter"), [7.0, 14.0, 21.0], "survey's one-step band is written: {survey:#?}");
    let report: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(folder.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["skipped"], serde_json::json!([]), "{report:#}");
    assert_eq!(report["omitted_rows"][0]["stream"], "survey", "{report:#}");
    assert_eq!(report["omitted_rows"][0]["times"], serde_json::json!([28.0, 35.0, 42.0]), "{report:#}");
    let daily: Vec<f64> = predictive_rows(&folder, "daily_cases")
        .iter()
        .filter(|r| r["condition"] == "none" && r["role"] == "held_out")
        .map(|r| r["time"].parse::<f64>().unwrap())
        .collect();
    assert_eq!(daily, (25..=63).map(f64::from).collect::<Vec<_>>());
}

/// `--data` supplying a stream only some of its rows after the training
/// rows: the fit's held-out rows after the supplied ones are still
/// predicted as held-out rows, not as `future` rows past the data.
/// `@fit`'s daily rows after day 24 are held out; the file given holds the
/// rows through day 30.
#[test]
fn a_stored_fits_held_out_rows_after_the_supplied_rows_are_predicted() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let through_30: String = daily
        .lines()
        .enumerate()
        .filter(|(i, l)| *i == 0 || l.split_once('\t').is_some_and(|(t, _)| t.parse::<u32>().unwrap() <= 30))
        .map(|(_, l)| format!("{l}\n"))
        .collect();
    std::fs::write(cwd.path().join("daily_30.tsv"), through_30).unwrap();
    let out = predict_in(
        cwd.path(),
        &root,
        &["predict", "@fit", "--condition", "none", "--n-draws", "4", "--data", "daily_cases=daily_30.tsv"],
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let held: Vec<f64> = (25..=63).map(f64::from).collect();
    assert_held_out_rows(&root, "daily_cases", &held);
}

/// A row with no value whose design column is given is predicted at that
/// design (gh#1430): the survey row at day 14 has `positives` `NA` and
/// `tested` 400, and its free-forward band is drawn from `binomial(400, p)`,
/// not from a denominator of zero.
#[test]
fn a_row_with_no_value_is_predicted_at_its_design() {
    let survey = "time\tpositives\ttested\n7\t1\t400\n14\tNA\t400\n21\t8\t400\n";
    let (_fresh, root, cwd) = rows_workdir(&[("survey.tsv", survey)]);
    let line = [
        "predict", "rows.camdl", "--params", "rows_point.toml", "--data", "survey=survey.tsv", "--condition", "none",
        "--n-draws", "4",
    ];
    let out = predict_in(cwd.path(), &root, &line);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let rows = predictive_rows(&the_prediction(&root), "survey");
    let at_14 = rows.iter().find(|r| r["time"] == "14").unwrap_or_else(|| panic!("{rows:#?}"));
    assert!(at_14["q95"].parse::<f64>().unwrap() > 0.0, "drawn at tested = 400, not 0: {at_14:?}");
}
