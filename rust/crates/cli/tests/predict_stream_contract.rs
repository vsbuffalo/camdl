//! D76: which of the model's observation streams `camdl predict` covers, and
//! what its exit status says about them, in every mode.
//!
//! | situation                                                         | exit |
//! | ----------------------------------------------------------------- | ---- |
//! | 1. every eligible stream produced                                 | 0    |
//! | 2. every eligible stream produced, streams with no data skipped   | 0    |
//! | 3. a stream with no bound data asked for by `--stream`            | 1    |
//! | 4. that, beside a stream that could be produced: nothing written  | 1    |
//! | 5. no stream eligible                                             | 1    |
//! | 6. an eligible stream a forecast refuses, not asked for           | 0    |
//! |    asked for by `--stream`: nothing written                       | 1    |
//! | 7. a stream with no target within a forecast's reach, not asked   | 0    |
//! |    for; asked for by `--stream`: nothing written                  | 1    |
//!
//! A stream asked for that will produce nothing, for a reason known before
//! anything is computed, refuses the whole request in every mode. A refused
//! stream not asked for is left out with a warning and skipped with the reason
//! `forecast_refused`; with no forecastable stream left, the forecast is an
//! error naming each refusal. An eligible stream that fails while it is
//! produced (a non-finite value, say) fails the run with exit 1, and the other
//! streams are still written.
//!
//! A stream is eligible when the fit bound data to it. The "no stream
//! eligible" row is `predict_streams::tests::d76_row5_no_eligible_stream_is_refused`:
//! a fit cannot run with no stream bound, so the CLI never reaches it except
//! through `--stream`, which is the third row.
//!
//! The fixture is `tests/fixtures/forecast/two_cadence_sir.camdl`, a
//! chain-binomial SIR reported daily (`daily_cases`) and weekly
//! (`weekly_cases`), fitted by PMMH with `holdout_after = 24`. A fit that
//! binds only the daily file leaves `weekly_cases` with no bound data.

mod fit_store_support;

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
        .env("CAMDL_STORE", dir.join("store"))
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .output()
        .expect("spawn camdl")
}

fn stderr(o: &std::process::Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

const BOTH: &str = "daily_cases = \"daily_cases.tsv\"\nweekly_cases = \"weekly_cases.tsv\"";
const DAILY_ONLY: &str = "daily_cases = \"daily_cases.tsv\"";

/// Fit `model` (the fixture's text, possibly edited) in `dir` with the
/// `[data.observations]` bindings `bound`, labelled `fit`.
fn fit_model(dir: &Path, model: &str, bound: &str) {
    std::fs::write(dir.join("model.camdl"), model).unwrap();
    std::fs::copy(fixture("daily_cases.tsv"), dir.join("daily_cases.tsv")).unwrap();
    std::fs::copy(fixture("weekly_cases.tsv"), dir.join("weekly_cases.tsv")).unwrap();
    std::fs::write(dir.join("fit.toml"), format!(r#"store = "store"

[model]
camdl = "model.camdl"

[data]
holdout_after = 24.0

[data.observations]
{bound}

[estimate]
beta = {{ bounds = [0.2, 1.0], start = 0.5 }}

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
"#)).unwrap();
    let out = run(dir, &["fit", "run", "fit.toml", "--seed", "1", "--label", "fit"]);
    assert!(out.status.success(), "fit run: {}", stderr(&out));
}

fn fit(dir: &Path, bound: &str) {
    fit_model(dir, &std::fs::read_to_string(fixture("two_cadence_sir.camdl")).unwrap(), bound);
}

/// The one prediction folder in the store under `dir` holding `file`.
fn predict_dir(dir: &Path, file: &str) -> PathBuf {
    let mut found: Vec<PathBuf> =
        fit_store_support::predictions(&dir.join("store")).into_iter().filter(|d| d.join(file).is_file()).collect();
    assert_eq!(found.len(), 1, "one predict directory holding {file}: {found:?}");
    found.remove(0)
}

fn json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn names(v: &serde_json::Value) -> Vec<String> {
    v.as_array().unwrap_or_else(|| panic!("not a list: {v}")).iter()
        .map(|s| s.as_str().map(String::from).unwrap_or_else(|| s["stream"].as_str().unwrap().to_string()))
        .collect()
}

fn forecast(dir: &Path, extra: &[&str]) -> std::process::Output {
    let mut args = vec!["predict", "@fit", "--horizon", "1 weeks", "--n-draws", "2"];
    args.extend_from_slice(extra);
    run(dir, &args)
}

fn free_forward(dir: &Path, extra: &[&str]) -> std::process::Output {
    let mut args = vec!["predict", "@fit", "--condition", "none", "--n-draws", "2"];
    args.extend_from_slice(extra);
    run(dir, &args)
}

// ── Forecast mode ───────────────────────────────────────────────────────────

/// Row 1: both streams bound, none asked for: both forecast, exit 0, and
/// `forecast.json` says so.
#[test]
fn d76_row1_every_eligible_stream_is_forecast_and_the_exit_status_is_0() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), BOTH);
    let out = forecast(tmp.path(), &[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let m = json(&predict_dir(tmp.path(), "forecast.json").join("forecast.json"));
    assert_eq!(m["schema"], "camdl.forecast/v12");
    assert_eq!(names(&m["produced"]), ["daily_cases", "weekly_cases"]);
    assert_eq!(m["skipped"], serde_json::json!([]));
    assert!(m.get("failed").is_none(), "the manifest lists no failed streams: {m}");
}

/// Row 2: the weekly stream has no bound data and nobody asked for it. It is
/// skipped with `no_bound_data`, named on stderr, in `report.json` and in
/// `forecast.json`; the daily forecast is written and the exit status is 0.
#[test]
fn d76_row2_an_unbound_stream_not_asked_for_is_skipped_and_the_exit_status_is_0() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), DAILY_ONLY);
    let out = forecast(tmp.path(), &[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(stderr(&out).contains("skipped stream `weekly_cases` (no_bound_data)"), "{}", stderr(&out));
    let fdir = predict_dir(tmp.path(), "forecast.json");
    assert!(fdir.join("forecast/daily_cases.tsv").is_file());
    assert!(!fdir.join("forecast/weekly_cases.tsv").exists());
    let m = json(&fdir.join("forecast.json"));
    assert_eq!(names(&m["produced"]), ["daily_cases"]);
    assert_eq!(m["skipped"], serde_json::json!([{ "stream": "weekly_cases", "reason": "no_bound_data" }]));
    assert!(m.get("failed").is_none(), "the manifest lists no failed streams: {m}");
    let report = json(&fdir.join("report.json"));
    assert_eq!(report["failures"], serde_json::json!([]), "a skipped stream is not a failure");
    assert_eq!(report["skipped"], m["skipped"]);
}

/// Row 3: `--stream weekly_cases`, which has no bound data: exit 1, naming it.
#[test]
fn d76_row3_an_unbound_stream_asked_for_makes_the_exit_status_1() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), DAILY_ONLY);
    let out = forecast(tmp.path(), &["--stream", "weekly_cases"]);
    assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));
    let err = stderr(&out);
    assert!(err.contains("weekly_cases") && err.contains("bound no data"), "{err}");
}

/// No forecast was written under the store in `dir`.
fn no_forecast_written(dir: &Path) {
    let written: Vec<PathBuf> = fit_store_support::predictions(&dir.join("store")).into_iter()
        .filter(|d| d.join("forecast.json").is_file()).collect();
    assert!(written.is_empty(), "a refused request writes no forecast: {written:?}");
}

/// No free-forward or one-step predictive was written under the store in
/// `dir`.
fn no_predictive_written(dir: &Path) {
    let written: Vec<PathBuf> = fit_store_support::predictions(&dir.join("store")).into_iter()
        .filter(|d| d.join("predictive.json").is_file()).collect();
    assert!(written.is_empty(), "a refused request writes no predictive: {written:?}");
}

/// Row 4: both streams asked for, the weekly one with no bound data. The
/// request is refused before anything is computed, naming the stream, and
/// nothing is written.
#[test]
fn d76_row4_a_stream_asked_for_with_no_bound_data_refuses_the_request() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), DAILY_ONLY);
    let out = forecast(tmp.path(), &["--stream", "daily_cases", "--stream", "weekly_cases"]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("--stream asked for stream `weekly_cases`") && err.contains("bound no data")
        && err.contains("Nothing was written"), "{err}");
    no_forecast_written(tmp.path());
}

/// Row 7: a stream asked for whose next period ends after the reach. With
/// `holdout_after = 24` the weekly stream's next week ends at day 28, past a
/// two-day reach. Asked for, it refuses the request and nothing is written;
/// not asked for, it is skipped with `no_target_within_horizon` and the
/// daily forecast is written, exit 0.
#[test]
fn d76_row7_a_stream_asked_for_with_no_target_within_the_reach_refuses_the_request() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), BOTH);
    let short = |extra: &[&str]| {
        let mut args = vec!["predict", "@fit", "--horizon", "2 days", "--n-draws", "2"];
        args.extend_from_slice(extra);
        run(tmp.path(), &args)
    };
    let out = short(&["--stream", "daily_cases", "--stream", "weekly_cases"]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("--stream asked for stream `weekly_cases`, which cannot be forecast")
        && err.contains("lengthen --horizon") && err.contains("No forecast was written"), "{err}");
    no_forecast_written(tmp.path());

    let out = short(&[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let m = json(&predict_dir(tmp.path(), "forecast.json").join("forecast.json"));
    assert_eq!(names(&m["produced"]), ["daily_cases"]);
    assert_eq!(m["skipped"], serde_json::json!([{ "stream": "weekly_cases", "reason": "no_target_within_horizon" }]));
}

/// The fixture with its weekly stream made a state read with no
/// `emit_schedule`, which declares no rhythm to forecast, so the forecast
/// refuses it.
fn weekly_without_rhythm() -> String {
    let model = std::fs::read_to_string(fixture("two_cadence_sir.camdl")).unwrap();
    let weekly = "    covers        = closing_at(time, 7 'days)\n    projected     = incidence(infection)\n    emit_schedule = every 7 'days\n    weekly_cases ~ neg_binomial(mean = rho * projected, r = k)";
    assert!(model.contains(weekly), "the fixture's weekly block moved");
    model.replace(weekly, "    projected     = I\n    weekly_cases ~ poisson(rate = rho * projected)")
}

/// Row 6: both streams bound, none asked for, and the weekly one refused a
/// forecast. It is left out with a warning naming the refusal, recorded in
/// `report.json` and `forecast.json` as skipped with the reason
/// `forecast_refused`; the daily forecast is written and the exit status is
/// 0. Its rows still condition the filter: `conditioning_rows` lists them.
#[test]
fn d76_row6_an_eligible_stream_refused_a_forecast_is_left_out_with_a_warning() {
    let tmp = tempfile::tempdir().unwrap();
    fit_model(tmp.path(), &weekly_without_rhythm(), BOTH);
    let out = forecast(tmp.path(), &[]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("warning: predict: stream `weekly_cases` is left out of the forecast")
        && err.contains("emit_schedule"), "{err}");
    let fdir = predict_dir(tmp.path(), "forecast.json");
    assert!(fdir.join("forecast/daily_cases.tsv").is_file());
    assert!(!fdir.join("forecast/weekly_cases.tsv").exists());
    let m = json(&fdir.join("forecast.json"));
    assert_eq!(names(&m["produced"]), ["daily_cases"]);
    assert!(m.get("failed").is_none(), "the manifest lists no failed streams: {m}");
    assert_eq!(names(&m["skipped"]), ["weekly_cases"]);
    let refusal = m["skipped"][0]["reason"]["forecast_refused"]["refusal"].as_str()
        .unwrap_or_else(|| panic!("no refusal recorded: {}", m["skipped"]));
    assert!(refusal.contains("emit_schedule"), "{refusal}");
    let report = json(&fdir.join("report.json"));
    assert_eq!(report["failures"], serde_json::json!([]), "a stream left out by default is not a failure");
    assert_eq!(report["skipped"], m["skipped"]);
    let conditioned: Vec<&str> = m["conditioning_rows"]["streams"].as_array().unwrap().iter()
        .map(|s| s["stream"].as_str().unwrap()).collect();
    assert!(conditioned.contains(&"weekly_cases"), "the refused stream's rows condition the filter: {conditioned:?}");
}

/// Row 6 under `--stream`: the refused weekly stream asked for, with the
/// daily one, refuses the request with the refusal's message, and nothing is
/// written.
#[test]
fn d76_row6_a_stream_asked_for_and_refused_a_forecast_refuses_the_request() {
    let tmp = tempfile::tempdir().unwrap();
    fit_model(tmp.path(), &weekly_without_rhythm(), BOTH);
    let out = forecast(tmp.path(), &["--stream", "daily_cases", "--stream", "weekly_cases"]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("--stream asked for stream `weekly_cases`")
        && err.contains("stream 'weekly_cases' is refused a forecast") && err.contains("emit_schedule"), "{err}");
    no_forecast_written(tmp.path());
}

/// Row 6 with no forecastable stream left: the refused weekly stream alone
/// is an error naming its refusal, whether it was asked for or is the only
/// stream bound.
#[test]
fn d76_row6_no_forecastable_stream_left_is_an_error_naming_each_refusal() {
    let tmp = tempfile::tempdir().unwrap();
    fit_model(tmp.path(), &weekly_without_rhythm(), BOTH);
    let out = forecast(tmp.path(), &["--stream", "weekly_cases"]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("stream 'weekly_cases' is refused a forecast") && err.contains("emit_schedule"), "{err}");
}

// ── Free-forward and one-step modes ─────────────────────────────────────────

/// Row 1 in the default mode (free-forward and one-step): both streams
/// produced, exit 0, and `predictive.json` says so.
#[test]
fn d76_row1_the_default_mode_produces_every_eligible_stream_and_exits_0() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), BOTH);
    let out = run(tmp.path(), &["predict", "@fit", "--n-draws", "2"]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let m = json(&predict_dir(tmp.path(), "predictive.json").join("predictive.json"));
    assert_eq!(names(&m["produced"]), ["daily_cases", "weekly_cases"]);
    assert_eq!(m["skipped"], serde_json::json!([]));
    assert!(m.get("failed").is_none(), "the manifest lists no failed streams: {m}");
}

/// Row 2 under `--condition none`: the unbound weekly stream is skipped by
/// name, not dropped silently, and the exit status is 0.
#[test]
fn d76_row2_free_forward_names_the_unbound_stream_it_skips_and_exits_0() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), DAILY_ONLY);
    let out = free_forward(tmp.path(), &[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(stderr(&out).contains("skipped stream `weekly_cases` (no_bound_data)"), "{}", stderr(&out));
    let pdir = predict_dir(tmp.path(), "predictive.json");
    let m = json(&pdir.join("predictive.json"));
    assert_eq!(names(&m["produced"]), ["daily_cases"]);
    assert_eq!(m["skipped"], serde_json::json!([{ "stream": "weekly_cases", "reason": "no_bound_data" }]));
    assert!(m.get("failed").is_none(), "the manifest lists no failed streams: {m}");
    assert_eq!(json(&pdir.join("report.json"))["skipped"], m["skipped"]);
}

/// Row 3 under `--condition none`: `--stream weekly_cases` alone.
#[test]
fn d76_row3_free_forward_an_unbound_stream_asked_for_makes_the_exit_status_1() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), DAILY_ONLY);
    let out = free_forward(tmp.path(), &["--stream", "weekly_cases"]);
    assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));
    assert!(stderr(&out).contains("stream `weekly_cases`") && stderr(&out).contains("bound no data"),
        "{}", stderr(&out));
}

/// Row 4 under `--condition none` and `--condition filter`: the weekly
/// stream asked for with no bound data refuses the request, naming it, and
/// nothing is written.
#[test]
fn d76_row4_free_forward_and_one_step_refuse_a_request_for_an_unbound_stream() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), DAILY_ONLY);
    for condition in ["none", "filter"] {
        let out = run(tmp.path(), &["predict", "@fit", "--condition", condition, "--n-draws", "2",
            "--stream", "weekly_cases", "--stream", "daily_cases"]);
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(1), "--condition {condition}: {err}");
        assert!(err.contains("--stream asked for stream `weekly_cases`") && err.contains("bound no data")
            && err.contains("Nothing was written"), "--condition {condition}: {err}");
        no_predictive_written(tmp.path());
    }
}

/// Several streams asked for, each bound: both are produced, and the
/// selection is recorded as a set.
#[test]
fn several_streams_asked_for_are_recorded_as_a_set() {
    let tmp = tempfile::tempdir().unwrap();
    fit(tmp.path(), BOTH);
    let out = free_forward(tmp.path(), &["--stream", "weekly_cases", "--stream", "daily_cases"]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let m = json(&predict_dir(tmp.path(), "predictive.json").join("predictive.json"));
    assert_eq!(names(&m["produced"]), ["daily_cases", "weekly_cases"]);
    assert_eq!(m["options"]["stream"], serde_json::json!(["daily_cases", "weekly_cases"]),
        "several streams are recorded as a set");
}
