//! `camdl score` on the predictions of this module's fixture, checked by
//! running the release binary: the one-step score against `pfilter`'s
//! log-likelihood, the ODE score against the observation density computed
//! from `simulate`'s trajectory, the outcomes kept out of the prediction, the
//! refusal of an outcome file that disagrees with the prediction, the
//! recomputed prediction against the stored one, and the labels a score
//! carries.

use super::*;

/// `camdl score` in `cwd`, as a line of words.
fn score_in(cwd: &Path, root: &Path, line: &[&str]) -> Output {
    let args: Vec<String> = std::iter::once("score").chain(line.iter().copied()).map(str::to_string).collect();
    camdl(cwd, root, &args, &[])
}

/// Every stored score under `root`: its folder and identity record.
fn scores(root: &Path) -> Vec<(PathBuf, serde_json::Value)> {
    folders(root).into_iter().filter(|(_, id, _)| id["kind"] == crate::fit_store::Score::KIND).map(|(p, id, _)| (p, id)).collect()
}

/// The one score under `root`.
fn the_score(root: &Path) -> PathBuf {
    let found = scores(root);
    assert_eq!(found.len(), 1, "{found:#?}");
    found[0].0.clone()
}

fn read(folder: &Path, file: &str) -> String {
    std::fs::read_to_string(folder.join(file)).unwrap_or_else(|e| panic!("{}: {e}", folder.join(file).display()))
}

fn ok(out: &Output, what: &str) -> String {
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{what}:\n{err}");
    err
}

/// The seed `camdl predict` runs draw 0's filter at, for base seed `seed`
/// (`forecast_driver::draw_seed`), written out so a change to it fails here.
fn draw_zero_seed(seed: u64) -> u64 {
    seed ^ 0x9E37_79B9_7F4A_7C15
}

/// At a fixed point on the chain-binomial backend, with one copy of the
/// point, the per-row one-step log scores over every row sum to `pfilter`'s
/// log-likelihood at the same particles and seed: each row's score is the
/// log of the filter's incremental likelihood at that row (pomp's
/// `cond_logLik`), and they are computed from the same particles.
#[test]
fn the_one_step_score_sums_to_the_pfilter_log_likelihood() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition",
            "filter", "--n-draws", "1", "--particles", "200", "--seed", "7", "--label", "os",
        ]),
        "predict",
    );
    ok(&score_in(cwd.path(), &root, &["@os", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let folder = the_score(&root);
    let sum = |rows: Vec<BTreeMap<String, String>>| -> (usize, f64) {
        (rows.len(), rows.iter().map(|r| r["log_score"].parse::<f64>().unwrap()).sum())
    };
    let (n, per_stream) = sum(tsv_rows(&read(&folder, "scored_rows.tsv")));
    let (n_joint, joint) = sum(tsv_rows(&read(&folder, "joint_rows.tsv")));
    assert_eq!((n, n_joint), (63, 63), "every row of the one stream, and one joint row per row");

    let seed = draw_zero_seed(7).to_string();
    ok(
        &predict_in(cwd.path(), &root, &[
            "pfilter", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--particles",
            "200", "--seed", &seed,
        ]),
        "pfilter",
    );
    let pf = folders(&root).into_iter().find(|(_, id, _)| id["kind"] == "pfilter").expect("a stored pfilter run").0;
    let loglik: f64 = toml::from_str::<toml::Table>(&read(&pf, "loglik.toml")).unwrap()["loglik"].as_float().unwrap();
    assert!((per_stream - loglik).abs() <= 1e-9 * loglik.abs(), "per-stream sum {per_stream} vs pfilter {loglik}");
    assert!((joint - loglik).abs() <= 1e-9 * loglik.abs(), "joint sum {joint} vs pfilter {loglik}");
}

/// The natural log of `y!`, for a small count.
fn ln_factorial(y: u64) -> f64 {
    (2..=y).map(|k| (k as f64).ln()).sum()
}

/// On the ODE backend at a fixed point, the free-forward score of each row is
/// the observation density at the deterministic trajectory: here the Poisson
/// log mass of the observed count at `rho` times the day's infections, read
/// from `simulate`'s trajectory (four decimals) and computed here.
#[test]
fn the_ode_score_is_the_observation_density_at_the_trajectory() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--backend",
            "ode", "--n-draws", "1", "--label", "ode_point",
        ]),
        "predict",
    );
    ok(&score_in(cwd.path(), &root, &["@ode_point", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let folder = the_score(&root);
    let manifest: serde_json::Value = serde_json::from_str(&read(&folder, "score.json")).unwrap();
    assert_eq!(manifest["requests"]["free_forward"]["basis"], serde_json::json!({"ode_free_forward": {"samples_per_draw": 1}}));
    let rows = tsv_rows(&read(&folder, "scored_rows.tsv"));

    let sim = predict_in(cwd.path(), &root, &["simulate", "model.camdl", "--params", "point.toml", "--backend", "ode", "-o", "traj.tsv"]);
    ok(&sim, "simulate");
    let traj = tsv_rows(&std::fs::read_to_string(cwd.path().join("traj.tsv")).unwrap());
    let flow_at = |t: f64| -> f64 {
        traj.iter().find(|r| r["time"].parse::<f64>().unwrap() == t).map(|r| r["flow_infection"].parse().unwrap()).unwrap()
    };
    let rho = 0.5;
    let mut n = 0;
    for r in rows.iter().filter(|r| r["stream"] == "daily_cases") {
        let t: f64 = r["t_stop"].parse().unwrap();
        let y: u64 = r["observed"].parse().unwrap();
        let rate = rho * flow_at(t);
        let expected = y as f64 * rate.ln() - rate - ln_factorial(y);
        let got: f64 = r["log_score"].parse().unwrap();
        assert!((got - expected).abs() < 1e-3, "t = {t}: score {got} vs density {expected}");
        n += 1;
    }
    assert_eq!(n, 63);
}

/// The outcomes enter the score and never the prediction: an edited outcome
/// of the prediction's target row, the daily row of day 63 that `--data`
/// supplied after `@fit`'s training rows, makes another score of the same
/// prediction, and the prediction's files are the same bytes before and
/// after it is scored.
#[test]
fn a_held_out_outcome_changes_the_score_and_never_the_prediction() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "@fit", "--condition", "filter", "--n-draws", "2", "--particles", "40", "--data",
            "daily_cases=daily_cases.tsv", "--label", "held",
        ]),
        "predict",
    );
    let found = predictions(&root);
    assert_eq!(found.len(), 1);
    let (prediction, before_id) = found[0].clone();
    let before = files_under(&prediction);
    ok(&score_in(cwd.path(), &root, &["@held", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let edited: String = daily
        .lines()
        .map(|l| match l.split_once('\t') {
            Some(("63", _)) => "63\t99\n".to_string(),
            _ => format!("{l}\n"),
        })
        .collect();
    assert_ne!(edited, daily);
    std::fs::write(cwd.path().join("edited.tsv"), &edited).unwrap();
    ok(&score_in(cwd.path(), &root, &["@held", "--data", "daily_cases=edited.tsv"]), "score of the edited outcome");
    let ids: Vec<String> = scores(&root).iter().map(|(_, id)| id["run_id"].as_str().unwrap().to_string()).collect();
    assert_eq!(ids.len(), 2, "the edited outcome is another score: {ids:?}");
    assert_ne!(ids[0], ids[1]);
    let after = predictions(&root);
    assert_eq!(after.len(), 1, "no prediction is added");
    assert_eq!(after[0].1, before_id, "the prediction's identity is unchanged");
    let mut now = files_under(&prediction);
    now.retain(|name, _| !name.starts_with("scores/"));
    assert_eq!(now, before, "the prediction's files are the same bytes with and without its scores");
    // Only the edited row's score moves: its outcome is evaluated, and the
    // filter assimilates no outcome.
    let by_time = |folder: &Path| -> BTreeMap<String, String> {
        tsv_rows(&read(folder, "scored_rows.tsv"))
            .into_iter()
            .filter(|r| r["stream"] == "daily_cases")
            .map(|r| (r["t_stop"].clone(), r["log_score"].clone()))
            .collect()
    };
    let found = scores(&root);
    let (a, b) = (by_time(&found[0].0), by_time(&found[1].0));
    let mut differ: Vec<f64> = a.iter().filter(|(t, s)| b.get(*t) != Some(s)).map(|(t, _)| t.parse().unwrap()).collect();
    differ.sort_by(f64::total_cmp);
    assert_eq!(differ, [63.0], "the edited row's score alone moves: {differ:?}");
}

/// An outcome file whose rows differ from the ones the prediction conditioned
/// on, in one row, is refused, naming the stream and the row.
#[test]
fn an_outcome_file_that_disagrees_with_the_prediction_is_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition",
            "none", "--n-draws", "2", "--holdout-after", "20", "--label", "ff",
        ]),
        "predict",
    );
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let edited: String = daily
        .lines()
        .map(|l| match l.split_once('\t') {
            Some(("10", _)) => "10\t77\n".to_string(),
            _ => format!("{l}\n"),
        })
        .collect();
    std::fs::write(cwd.path().join("edited.tsv"), edited).unwrap();
    let out = score_in(cwd.path(), &root, &["@ff", "--data", "daily_cases=edited.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("row 10 of 'daily_cases'") && err.contains("77"), "names the stream, the row and its value: {err}");
    assert!(scores(&root).is_empty(), "nothing is stored");
    // A file that lacks a conditioning row is refused too.
    let short: String = daily.lines().take(5).map(|l| format!("{l}\n")).collect();
    std::fs::write(cwd.path().join("short.tsv"), short).unwrap();
    let out = score_in(cwd.path(), &root, &["@ff", "--data", "daily_cases=short.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("row 5 (time 5) is missing"), "{err}");
}

/// Every mode each backend has, from both parameter sources, is scored: the
/// score computes the prediction again with its outcomes bound, and writes a
/// score only when the run id and every file it computes equal the stored
/// prediction's byte for byte. A free-forward or one-step score's
/// `summary_rows.tsv` then has one row per (stream, mode, role), and a
/// forecast's `summary_targets.tsv` one per (stream, role, lead), each the
/// count of the scored rows with that key.
#[test]
fn the_score_recomputes_every_prediction_and_pools_nothing() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let data = ["--data", "daily_cases=daily_cases.tsv", "--data", "weekly_cases=weekly_cases.tsv", "--data", "survey=survey.tsv"];
    let lines: Vec<(&str, Vec<&str>, Vec<&str>)> = vec![
        ("posterior, both modes", [&["predict", "@fit", "--n-draws", "6", "--particles", "20"][..], &data].concat(), data.to_vec()),
        ("posterior forecast", vec!["predict", "@fit", "--horizon", "2 weeks", "--stream", "daily_cases", "--stream", "weekly_cases", "--n-draws", "6", "--particles", "20"], data.to_vec()),
        ("ODE posterior", vec!["predict", "@ode", "--n-draws", "4"], data.to_vec()),
        ("fixed point, both modes", vec!["predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--n-draws", "3", "--particles", "20"], vec!["--data", "daily_cases=daily_cases.tsv"]),
        ("fixed-point forecast", vec!["predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--horizon", "10 days", "--n-draws", "3", "--particles", "20", "--holdout-after", "24"], vec!["--data", "daily_cases=daily_cases.tsv"]),
    ];
    for (i, (what, predict, outcomes)) in lines.iter().enumerate() {
        let label = format!("p{i}");
        let line = [predict.as_slice(), &["--label", &label]].concat();
        ok(&predict_in(cwd.path(), &root, &line), what);
        let handle = format!("@{label}");
        let err = ok(&score_in(cwd.path(), &root, &[[handle.as_str()].as_slice(), outcomes.as_slice()].concat()), what);
        assert!(err.contains("row(s) scored"), "{what}: {err}");
    }
    let found = scores(&root);
    assert_eq!(found.len(), lines.len(), "{found:#?}");
    for (folder, _) in &found {
        let forecast = folder.to_string_lossy().contains("/forecast-");
        let (rows_file, summary_file, by) = match forecast {
            true => ("scored_targets.tsv", "summary_targets.tsv", "lead"),
            false => ("scored_rows.tsv", "summary_rows.tsv", "condition"),
        };
        let rows = tsv_rows(&read(folder, rows_file));
        let summary = tsv_rows(&read(folder, summary_file));
        assert!(!rows.is_empty() && !summary.is_empty(), "{}", folder.display());
        let key = |r: &BTreeMap<String, String>| (r["scenario"].clone(), r["stream"].clone(), r["role"].clone(), r[by].clone());
        let mut counted: BTreeMap<_, usize> = BTreeMap::new();
        for r in &rows {
            *counted.entry(key(r)).or_default() += 1;
        }
        let keys: Vec<_> = summary.iter().map(key).collect();
        let distinct: std::collections::BTreeSet<_> = keys.iter().cloned().collect();
        assert_eq!(keys.len(), distinct.len(), "one summary row per key: {}", folder.display());
        for s in &summary {
            assert_eq!(s["n"].parse::<usize>().unwrap(), counted[&key(s)], "{s:?}");
        }
        assert_eq!(counted.len(), summary.len(), "every key of the scored rows is summarized");
    }
    // The posterior's scores keep its trained and held-out rows apart, and
    // a forecast's targets apart by lead.
    let all = tsv_rows(&read(&found.iter().find(|(p, _)| p.to_string_lossy().contains("/predict/all-")).unwrap().0, "summary_rows.tsv"));
    assert!(all.iter().any(|r| r["role"] == "trained") && all.iter().any(|r| r["role"] == "held_out"), "{all:?}");
    let fc = tsv_rows(&read(&found.iter().find(|(p, _)| p.to_string_lossy().contains("/predict/forecast-")).unwrap().0, "summary_targets.tsv"));
    let leads: std::collections::BTreeSet<&str> = fc.iter().filter(|r| r["stream"] == "daily_cases").map(|r| r["lead"].as_str()).collect();
    assert!(leads.len() > 1, "one summary row per lead: {fc:?}");
}

/// A fixed point's rows after `--holdout-after` are held out as declared,
/// which the score of its free-forward prediction records as its
/// conditioning. The prediction records those rows as its target rows, so
/// the free-forward rows it writes for their days are `held_out`. The
/// prediction's and the score's manifests record the training extent as
/// `declared`, and the score carries the label that says so. Without
/// `--holdout-after` the extent and the conditioning are unknown. A stored
/// fit's held-out rows are `held_out` too, with the extent `verified` and no
/// such label.
#[test]
fn a_fixed_points_held_out_rows_are_labelled_as_declared() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let base = ["predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition", "none", "--n-draws", "2"];
    ok(&predict_in(cwd.path(), &root, &[base.as_slice(), &["--holdout-after", "20", "--label", "declared"]].concat()), "predict");
    ok(&score_in(cwd.path(), &root, &["@declared", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let folder = the_score(&root);
    let manifest: serde_json::Value = serde_json::from_str(&read(&folder, "score.json")).unwrap();
    assert_eq!(manifest["conditioning"], serde_json::json!({"hold_out_declared": {"trained_through": 20.0}}), "{manifest:#}");
    assert_eq!(manifest["training_extent"], "declared", "{manifest:#}");
    assert!(manifest["labels"].as_array().unwrap().contains(&serde_json::json!("held out as declared, not verified")), "{manifest:#}");
    let prediction = predictions(&root).into_iter().next().unwrap().0;
    let predictive: serde_json::Value = serde_json::from_str(&read(&prediction, "predictive.json")).unwrap();
    assert_eq!(predictive["training_extent"], "declared", "{predictive:#}");
    let rows = tsv_rows(&read(&folder, "scored_rows.tsv"));
    let role_at = |t: f64| rows.iter().find(|r| r["stream"] == "daily_cases" && r["t_stop"].parse::<f64>().unwrap() == t).unwrap()["role"].clone();
    assert_eq!(role_at(20.0), "trained");
    assert_eq!(role_at(21.0), "held_out");
    assert_eq!(role_at(63.0), "held_out");

    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(&predict_in(cwd.path(), &root, &[base.as_slice(), &["--label", "unknown"]].concat()), "predict");
    ok(&score_in(cwd.path(), &root, &["@unknown", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let folder = the_score(&root);
    let manifest: serde_json::Value = serde_json::from_str(&read(&folder, "score.json")).unwrap();
    assert_eq!(manifest["conditioning"], serde_json::json!("unknown"), "{manifest:#}");
    assert_eq!(manifest["training_extent"], "unknown", "{manifest:#}");
    assert!(manifest["labels"].as_array().unwrap().is_empty(), "{manifest:#}");
    assert!(tsv_rows(&read(&folder, "scored_rows.tsv")).iter().all(|r| r["role"] == "unknown"));

    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = ["predict", "@fit", "--condition", "none", "--n-draws", "2", "--label", "fitted"];
    ok(&predict_in(cwd.path(), &root, &line), "predict");
    ok(&score_in(cwd.path(), &root, &["@fitted", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let folder = the_score(&root);
    let manifest: serde_json::Value = serde_json::from_str(&read(&folder, "score.json")).unwrap();
    assert_eq!(manifest["training_extent"], "verified", "{manifest:#}");
    assert!(tsv_rows(&read(&folder, "scored_rows.tsv")).iter().any(|r| r["role"] == "held_out"), "a stored fit's held-out row");
    assert!(manifest["labels"].as_array().unwrap().is_empty(), "{manifest:#}");
}

/// A fixed point given `--holdout-after` is posed again from its stored rows
/// alone: its outcomes may be given as the rows after the cut on their own
/// (`--data-held-out`), and that score is the score of the whole file.
#[test]
fn a_fixed_points_held_out_rows_may_be_given_alone() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = ["predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition", "none", "--n-draws", "2", "--holdout-after", "20", "--label", "cut"];
    ok(&predict_in(cwd.path(), &root, &line), "predict");
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let mut lines = daily.lines();
    let header = lines.next().unwrap();
    let tail: String = std::iter::once(header)
        .chain(lines.filter(|l| l.split('\t').next().unwrap().parse::<f64>().unwrap() > 20.0))
        .map(|l| format!("{l}\n"))
        .collect();
    std::fs::write(cwd.path().join("tail.tsv"), tail).unwrap();
    ok(&score_in(cwd.path(), &root, &["@cut", "--data-held-out", "daily_cases=tail.tsv"]), "score of the rows after the cut");
    ok(&score_in(cwd.path(), &root, &["@cut", "--data", "daily_cases=daily_cases.tsv"]), "score of the whole file");
    let found = scores(&root);
    assert_eq!(found.len(), 1, "the two spellings give one score: {found:#?}");
    let rows = tsv_rows(&read(&found[0].0, "scored_rows.tsv"));
    assert!(rows.iter().any(|r| r["t_stop"] == "30"), "a row after the cut is scored: {rows:?}");
}

/// A forecast read under `--covariate pop=realised` is labelled conditional
/// on covariates observed after the origin, and so is its score.
#[test]
fn a_realised_covariate_labels_the_score() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = [&["predict"][..], &forced_forecast(&["--covariate", "pop=realised", "--label", "realised"])].concat();
    ok(&predict_in(cwd.path(), &root, &line), "predict");
    ok(&score_in(cwd.path(), &root, &["@realised", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let folder = the_score(&root);
    let manifest: serde_json::Value = serde_json::from_str(&read(&folder, "score.json")).unwrap();
    assert_eq!(manifest["covariates"], serde_json::json!({"pop": "realised"}), "{manifest:#}");
    assert!(
        crate::fit::input_labels::carries(&manifest, crate::fit::input_labels::REALISED_COVARIATES),
        "{manifest:#}"
    );
    // The same forecast stated prospective carries no such label.
    let line = [&["predict"][..], &forced_forecast(&["--covariate", "pop=prospective", "--label", "prospective"])].concat();
    ok(&predict_in(cwd.path(), &root, &line), "predict");
    ok(&score_in(cwd.path(), &root, &["@prospective", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let other = scores(&root).into_iter().find(|(p, _)| *p != folder).unwrap().0;
    let manifest: serde_json::Value = serde_json::from_str(&read(&other, "score.json")).unwrap();
    assert!(manifest["labels"].as_array().unwrap().is_empty(), "{manifest:#}");
}

/// `camdl show` and `camdl cat` read a score: `show` names the prediction it
/// scores, and `cat` prints its summary by default.
#[test]
fn show_and_cat_read_a_score() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(&predict_in(cwd.path(), &root, &[FIXED, &["--label", "ff"]].concat()), "predict");
    ok(&score_in(cwd.path(), &root, &["@ff", "--data", "daily_cases=daily_cases.tsv", "--label", "sc"]), "score");
    let folder = the_score(&root);
    let show = camdl(cwd.path(), &root, &["show".into(), "@sc".into()], &[]);
    let text = String::from_utf8_lossy(&show.stdout);
    assert!(show.status.success(), "{}", String::from_utf8_lossy(&show.stderr));
    assert!(text.contains("score") && text.contains("summary_rows.tsv"), "{text}");
    let cat = camdl(cwd.path(), &root, &["cat".into(), folder.to_string_lossy().into_owned()], &[]);
    assert!(cat.status.success(), "{}", String::from_utf8_lossy(&cat.stderr));
    assert_eq!(String::from_utf8_lossy(&cat.stdout), read(&folder, "summary_rows.tsv"));
}

/// Two observation blocks that read one data source through `from surv`.
const SHARED: &str = r#"
time_unit = 'days
compartments { S, I, R }
let N = S + I + R
parameters {
  beta  : rate        in [0.001, 2.0]
  gamma : rate        in [0.001, 1.0]
  rho   : probability in [0.0,   1.0]
  N0    : count       in [100,   100000]
  I0    : count       in [1,     1000]
  k     : real        in [0.1,   100.0]
}
transitions {
  infection : S --> I  @ beta * S * (I / N)
  recovery  : I --> R  @ gamma * I
}
observations {
  weekly from surv {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(infection)
    emit_schedule = every 7 'days
    cases         ~ neg_binomial(mean = rho * projected, r = k)
  }
  recovered from surv {
    columns       { time : time, recs : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(recovery)
    emit_schedule = every 7 'days
    recs          ~ neg_binomial(mean = rho * projected, r = k)
  }
}
init {
  S = N0 - I0
  I = I0
}
simulate { from = 0 'days  to = 63 'days }
"#;

/// Two blocks that read one source are two streams: each keeps its own name
/// in `scored_rows.tsv`, beside the source, and its own rows in
/// `summary_rows.tsv`. A
/// fixed point bound through the blocks of a shared source is scored.
#[test]
fn two_streams_reading_one_source_are_scored_apart() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let surv = (1..=8).fold("time\tcases\trecs\n".to_string(), |s, w| s + &format!("{}\t{}\t{}\n", 7 * w, 3 + 2 * w, w));
    std::fs::write(cwd.path().join("shared.camdl"), SHARED).unwrap();
    std::fs::write(cwd.path().join("surv.tsv"), surv).unwrap();
    std::fs::write(cwd.path().join("shared.toml"), "beta = 0.5\ngamma = 0.25\nrho = 0.5\nN0 = 1000\nI0 = 5\nk = 5.0\n").unwrap();
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "shared.camdl", "--params", "shared.toml", "--data", "weekly=surv.tsv", "--data", "recovered=surv.tsv",
            "--condition", "none", "--n-draws", "2", "--holdout-after", "28", "--label", "shared",
        ]),
        "predict",
    );
    ok(&score_in(cwd.path(), &root, &["@shared", "--data", "surv=surv.tsv"]), "score");
    let folder = the_score(&root);
    let rows = tsv_rows(&read(&folder, "scored_rows.tsv"));
    for stream in ["weekly", "recovered"] {
        let mine: Vec<_> = rows.iter().filter(|r| r["stream"] == stream).collect();
        assert_eq!(mine.len(), 8, "{stream}: {rows:?}");
        assert!(mine.iter().all(|r| r["source"] == "surv"));
    }
    let summary = tsv_rows(&read(&folder, "summary_rows.tsv"));
    for stream in ["weekly", "recovered"] {
        for (role, n) in [("trained", "4"), ("held_out", "4")] {
            let r: Vec<_> = summary.iter().filter(|r| r["stream"] == stream && r["role"] == role).collect();
            assert_eq!(r.len(), 1, "{stream} {role}: {summary:?}");
            assert_eq!(r[0]["n"], n, "never pooled across the blocks of one source: {summary:?}");
        }
    }
}

/// A fit with no holdout scores in sample on its own rows, and the outcome
/// rows past its data are held out, so a score that reads them is labelled
/// held out from the end of the fit's last row.
#[test]
fn a_fit_with_no_holdout_is_labelled_held_out_past_its_data() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let cut: String = daily.lines().take(25).map(|l| format!("{l}\n")).collect();
    std::fs::write(cwd.path().join("daily24.tsv"), cut).unwrap();
    let fit = super::FIT.replace("holdout_after = 24.0\n", "").replace(
        "daily_cases = \"daily_cases.tsv\"\nweekly_cases = \"weekly_cases.tsv\"\nsurvey = \"survey.tsv\"",
        "daily_cases = \"daily24.tsv\"",
    );
    assert!(!fit.contains("holdout_after") && fit.contains("daily24.tsv"), "the fixture's fit moved");
    std::fs::write(cwd.path().join("fit_all.toml"), fit).unwrap();
    ok(&predict_in(cwd.path(), &root, &["fit", "run", "fit_all.toml", "--label", "all"]), "fit");
    let one_step = ["predict", "@all", "--condition", "filter", "--n-draws", "4", "--particles", "20"];
    ok(&predict_in(cwd.path(), &root, &[&one_step[..], &["--label", "os_all"]].concat()), "predict");
    ok(
        &predict_in(cwd.path(), &root, &[&one_step[..], &["--data", "daily_cases=daily_cases.tsv", "--label", "os_past"]].concat()),
        "predict past its rows",
    );
    ok(&score_in(cwd.path(), &root, &["@os_all", "--data", "daily_cases=daily24.tsv"]), "score on its own rows");
    ok(&score_in(cwd.path(), &root, &["@os_past", "--data", "daily_cases=daily_cases.tsv"]), "score past its rows");
    let found = scores(&root);
    assert_eq!(found.len(), 2);
    let mut seen = Vec::new();
    for (folder, _) in &found {
        let m: serde_json::Value = serde_json::from_str(&read(folder, "score.json")).unwrap();
        let roles: Vec<String> = tsv_rows(&read(folder, "scored_rows.tsv")).into_iter().map(|r| r["role"].clone()).collect();
        seen.push((m["conditioning"].clone(), roles.iter().any(|r| r == "held_out")));
    }
    assert!(seen.contains(&(serde_json::json!("in_sample"), false)), "{seen:?}");
    assert!(seen.iter().any(|(c, held)| *held && c["hold_out_tail"]["train_end"] == serde_json::json!(24.0)), "{seen:?}");
}

/// A one-step prediction from a stored fit given its rows after the training
/// rows, scored against them, sums over every row to `pfilter`'s
/// log-likelihood of the whole file at the same point, particles and seed:
/// the prediction's filter runs through the supplied rows, and the score
/// evaluates the last row's outcome at the density the filter would have
/// assimilated it at. The point is an IF2 run's winner, which `predict`
/// predicts from in one copy here (`--n-draws 1`), and which
/// `fit summary --params-only` writes.
#[test]
fn a_one_step_score_of_supplied_rows_ties_with_the_pfilter_on_the_whole_file() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let if2 = super::FIT.split("[method]").next().unwrap().to_string()
        + "[method]\nalgorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 30\niterations = 3\ncooling = 0.9\n";
    std::fs::write(cwd.path().join("fit_if2.toml"), if2).unwrap();
    ok(&predict_in(cwd.path(), &root, &["fit", "run", "fit_if2.toml", "--label", "scout"]), "fit");
    let summary = predict_in(cwd.path(), &root, &["fit", "summary", "@scout", "--params-only"]);
    ok(&summary, "fit summary");
    std::fs::write(cwd.path().join("winner.toml"), &summary.stdout).unwrap();
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "@scout", "--condition", "filter", "--stream", "daily_cases", "--particles", "200", "--seed", "7",
            "--n-draws", "1", "--data", "daily_cases=daily_cases.tsv", "--label", "held",
        ]),
        "predict",
    );
    ok(&score_in(cwd.path(), &root, &["@held", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let rows = tsv_rows(&read(&the_score(&root), "scored_rows.tsv"));
    let rows: Vec<_> = rows.iter().filter(|r| r["stream"] == "daily_cases").collect();
    assert_eq!(rows.len(), 63);
    assert!(rows.iter().any(|r| r["role"] == "held_out"));
    let sum: f64 = rows.iter().map(|r| r["log_score"].parse::<f64>().unwrap()).sum();
    let seed = draw_zero_seed(7).to_string();
    ok(
        &predict_in(cwd.path(), &root, &[
            "pfilter", "model.camdl", "--params", "winner.toml", "--data", "daily_cases=daily_cases.tsv", "--particles",
            "200", "--seed", &seed,
        ]),
        "pfilter",
    );
    let pf = folders(&root).into_iter().find(|(_, id, _)| id["kind"] == "pfilter").unwrap().0;
    let loglik: f64 = toml::from_str::<toml::Table>(&read(&pf, "loglik.toml")).unwrap()["loglik"].as_float().unwrap();
    assert!((sum - loglik).abs() <= 1e-9 * loglik.abs(), "score sum {sum} vs pfilter {loglik}");
}

/// A held-out row after the end of the run (`simulate { to }`, day 63) is
/// made predictable only by extending the run or dropping the row, and the
/// messages about it say so: the free-forward prediction that leaves it out,
/// and the score that refuses its outcome after the rows a one-step
/// prediction predicts. Neither names `--data`, which refuses such a row.
#[test]
fn a_row_after_the_run_names_the_run_as_its_remedy() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    std::fs::write(cwd.path().join("daily_long.tsv"), format!("{daily}64\t0\n65\t0\n")).unwrap();
    std::fs::write(cwd.path().join("fit_long.toml"), super::FIT.replace("\"daily_cases.tsv\"", "\"daily_long.tsv\"")).unwrap();
    ok(&predict_in(cwd.path(), &root, &["fit", "run", "fit_long.toml", "--label", "long"]), "fit");

    let err = ok(&predict_in(cwd.path(), &root, &["predict", "@long", "--condition", "none", "--n-draws", "2"]), "ff");
    let warning = err.lines().find(|l| l.contains("leaves out")).unwrap_or_else(|| panic!("a warning:\n{err}"));
    assert!(warning.contains("t = 64, t = 65") && warning.contains("extend `simulate { to }`"), "{warning}");
    assert!(!warning.contains("--data"), "{warning}");

    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "@long", "--condition", "filter", "--stream", "daily_cases", "--n-draws", "2", "--particles",
            "20", "--data", "daily_cases=daily_cases.tsv", "--label", "os",
        ]),
        "one-step",
    );
    let out = score_in(cwd.path(), &root, &["@os", "--data", "daily_cases=daily_long.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    assert!(err.contains("after the end of the run, t = 63") && err.contains("Extend `simulate { to }`"), "{err}");
    assert!(!err.contains("--data"), "{err}");
}

/// The one-step prediction at `--seed SEED` of two copies of the point at 3
/// particles, the rows after day 20 held out when `holdout` is set, and the
/// store and working directory it ran in.
fn degenerating(seed: &str, holdout: bool) -> (tempfile::TempDir, PathBuf, tempfile::TempDir, Output) {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let cut: &[&str] = if holdout { &["--holdout-after", "20"] } else { &[] };
    let out = predict_in(cwd.path(), &root, &[
        &["predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition",
          "filter", "--n-draws", "2", "--particles", "3", "--seed", seed, "--label", "deg"][..],
        cut,
    ].concat());
    (fresh, root, cwd, out)
}

/// A draw whose one-step filter collapses on a row the prediction conditions
/// on fails the prediction, as it fails a forecast: dropping it would leave
/// out the draw under which the rows were least probable. At seed 4, draw 0
/// of two collapses at t = 29: with the rows after day 20 held out the
/// prediction conditions on none of them and succeeds, and conditioned on
/// every row it fails, naming the draw, the stop and the remedy. A score assimilates
/// no row, so it never collapses a filter the prediction did not.
#[test]
fn a_draw_collapsing_on_a_row_after_the_cut_fails_the_prediction_that_conditions_on_it() {
    let (_fresh, _root, _cwd, out) = degenerating("4", true);
    ok(&out, "predict, the rows after day 20 held out");
    let (_fresh, _root, _cwd, out) = degenerating("4", false);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "a collapsed draw must fail the prediction:\n{err}");
    assert!(err.contains("1 of 2 posterior draws lost its particles (first: copy 0 of the fixed point, at the stop at t = 29"), "{err}");
    assert!(err.contains("--particles"), "{err}");
}

/// A draw whose one-step filter collapses on a conditioning row fails the
/// prediction. At seed 2, draw 1 of two collapses before day 20.
#[test]
fn a_draw_collapsing_on_a_conditioning_row_fails_the_prediction() {
    let (_fresh, _root, _cwd, out) = degenerating("2", true);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "a collapsed draw must fail the prediction:\n{err}");
    assert!(err.contains("1 of 2 posterior draws lost its particles (first: copy 1 of the fixed point"), "{err}");
}

/// The refusals of `--data` and of the outcome rows.
#[test]
fn the_outcome_refusals() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--horizon",
            "5 days", "--n-draws", "2", "--particles", "10", "--holdout-after", "20", "--label", "fc",
        ]),
        "predict",
    );
    let refused = |line: &[&str], says: &str| {
        let out = score_in(cwd.path(), &root, line);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{line:?}: {err}");
        assert!(err.contains(says), "{line:?}: {err}");
    };
    refused(&["@fc", "--data", "survey=survey.tsv"], "binds no stream source `survey`");
    refused(&["@fc", "--data", "daily_cases=daily_cases.tsv", "--data", "daily_cases=daily_cases.tsv"], "names stream `daily_cases` twice");
    refused(&["@fc", "--data", "daily_cases=absent.tsv"], "absent.tsv: it does not exist");
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let dup: String =
        daily.lines().flat_map(|l| if l.starts_with("22\t") { vec![l, l] } else { vec![l] }).map(|l| format!("{l}\n")).collect();
    std::fs::write(cwd.path().join("dup.tsv"), dup).unwrap();
    refused(&["@fc", "--data", "daily_cases=dup.tsv"], "both measure the target ending at 22");
    assert!(scores(&root).is_empty(), "nothing is stored");
}

/// A stored prediction file edited by hand is refused before anything is
/// scored: the store finds the file's digest changed, with its size and
/// modification time kept.
#[test]
fn a_hand_edited_prediction_is_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(&predict_in(cwd.path(), &root, &[FIXED, &["--label", "ff"]].concat()), "predict");
    let (folder, _) = predictions(&root).into_iter().next().unwrap();
    let file = folder.join("predictive/daily_cases.tsv");
    let mut bytes = std::fs::read(&file).unwrap();
    let last = bytes.len() - 2;
    bytes[last] = if bytes[last] == b'1' { b'2' } else { b'1' };
    let mtime = std::fs::metadata(&file).unwrap().modified().unwrap();
    let mut perms = std::fs::metadata(&file).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    perms.set_readonly(false);
    std::fs::set_permissions(&file, perms).unwrap();
    std::fs::write(&file, bytes).unwrap();
    std::fs::File::options().write(true).open(&file).unwrap().set_modified(mtime).unwrap();
    let out = score_in(cwd.path(), &root, &["@ff", "--data", "daily_cases=daily_cases.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("damaged") && err.contains("predictive/daily_cases.tsv"), "{err}");
    assert!(scores(&root).is_empty());
}

/// A stored prediction whose file has changed size is refused by its handle
/// as damaged, naming the file, not as a prediction that is not stored.
#[test]
fn a_prediction_whose_file_changed_size_is_refused_as_damaged() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(&predict_in(cwd.path(), &root, &[FIXED, &["--label", "ff"]].concat()), "predict");
    let (folder, _) = predictions(&root).into_iter().next().unwrap();
    let file = folder.join("predictive/daily_cases.tsv");
    let mut perms = std::fs::metadata(&file).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    perms.set_readonly(false);
    std::fs::set_permissions(&file, perms).unwrap();
    let mut bytes = std::fs::read(&file).unwrap();
    bytes.push(b'\n');
    std::fs::write(&file, bytes).unwrap();
    let out = score_in(cwd.path(), &root, &["@ff", "--data", "daily_cases=daily_cases.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("is damaged: the file `predictive/daily_cases.tsv` has changed size"), "{err}");
    assert!(scores(&root).is_empty());
}

/// An outcome row after the conditioning rows that ends before the last of
/// them is refused: the one-step pass would assimilate it before rows the
/// prediction predicted. The data loader refuses such a file, whose rows are
/// out of time order, before the pass is posed; a stored fit and a fixed
/// point's `--holdout-after` both cut by a row's end, so their held-out rows
/// all end after their conditioning rows.
#[test]
fn an_outcome_row_before_the_last_conditioning_row_is_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--condition",
            "filter", "--n-draws", "2", "--particles", "10", "--holdout-after", "20", "--label", "os",
        ]),
        "predict",
    );
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let early: String = daily
        .lines()
        .flat_map(|l| if l.starts_with("20\t") { vec![l.to_string(), "15\t3".to_string()] } else { vec![l.to_string()] })
        .map(|l| l + "\n")
        .collect();
    std::fs::write(cwd.path().join("early.tsv"), early).unwrap();
    let out = score_in(cwd.path(), &root, &["@os", "--data", "daily_cases=early.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("not in chronological order"), "{err}");
    assert!(scores(&root).is_empty());
}

/// The fixture model with `daily_cases` replaced by a stream of calendar
/// months, each row's period given by its window columns, run to day 120,
/// and its data file: four months of 31, 28, 31 and 30 days.
fn monthly(cwd: &Path) {
    let model = std::fs::read_to_string(cwd.join("model.camdl")).unwrap();
    let monthly = model
        .replace(
            "  daily_cases {\n    columns       { time : time, daily_cases : count }\n    covers        = closing_at(time, 1 'days)\n    projected     = incidence(infection)\n    emit_schedule = every 1 'days\n",
            "  daily_cases {\n    columns       { start : window_start, stop : window_stop, daily_cases : count }\n    projected     = incidence(infection)\n",
        )
        .replace("to = 63 'days", "to = 120 'days");
    assert!(monthly.contains("window_start") && monthly.contains("to = 120 'days"), "the fixture's daily stream moved");
    std::fs::write(cwd.join("monthly.camdl"), monthly).unwrap();
    std::fs::write(cwd.join("months.tsv"), "start\tstop\tdaily_cases\n0\t31\t385\n31\t59\t6\n59\t90\t0\n90\t120\t0\n").unwrap();
}

/// A one-step score of a stream of calendar months has one summary row per
/// role: the rows' periods of 28 to 31 days do not split the stream's
/// summary. The point declares no training rows, so every row is `unknown`.
#[test]
fn a_one_step_score_of_a_monthly_stream_has_one_summary_row_per_role() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    monthly(cwd.path());
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "monthly.camdl", "--params", "point.toml", "--data", "daily_cases=months.tsv", "--condition",
            "filter", "--n-draws", "2", "--particles", "100", "--label", "months",
        ]),
        "predict",
    );
    ok(&score_in(cwd.path(), &root, &["@months", "--data", "daily_cases=months.tsv"]), "score");
    let summary = tsv_rows(&read(&the_score(&root), "summary_rows.tsv"));
    let mine: Vec<_> = summary.iter().filter(|r| r["stream"] == "daily_cases").collect();
    let roles: Vec<(&str, &str)> = mine.iter().map(|r| (r["role"].as_str(), r["n"].as_str())).collect();
    assert_eq!(roles, [("unknown", "4")], "one summary row per role: {summary:?}");
}

/// The header row of a score's file `file`.
fn header_of(folder: &Path, file: &str) -> Vec<String> {
    read(folder, file).lines().next().unwrap_or_default().split('\t').map(str::to_string).collect()
}

/// A one-step score of `@fit`'s daily and weekly streams, given their rows
/// after the training rows, which end at day 24: its folder.
fn two_stream_one_step(root: &Path, cwd: &Path) -> PathBuf {
    let data = ["--data", "daily_cases=daily_cases.tsv", "--data", "weekly_cases=weekly_cases.tsv"];
    ok(
        &predict_in(cwd, root, &[
            &["predict", "@fit", "--stream", "daily_cases", "--stream", "weekly_cases"][..], &data,
            &["--condition", "filter", "--n-draws", "2", "--particles", "40", "--label", "two"],
        ]
        .concat()),
        "predict",
    );
    ok(&score_in(cwd, root, &[&["@two"][..], &data].concat()), "score");
    the_score(root)
}

/// The joint rows of a one-step score are in files of their own: no
/// per-stream file holds one, and the joint summary's held-out
/// `log_score_sum` is the sum of the held-out joint rows' log scores, the
/// one-step score of every held-out row together.
#[test]
fn a_one_step_scores_joint_rows_are_in_their_own_files() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let folder = two_stream_one_step(&root, cwd.path());
    for file in ["scored_rows.tsv", "summary_rows.tsv"] {
        let rows = tsv_rows(&read(&folder, file));
        assert!(!rows.is_empty(), "{file}");
        assert!(rows.iter().all(|r| r["stream"] == "daily_cases" || r["stream"] == "weekly_cases"), "{file}: {rows:?}");
        assert!(!header_of(&folder, file).contains(&"streams".to_string()), "{file}");
    }
    let joints = tsv_rows(&read(&folder, "joint_rows.tsv"));
    let held: Vec<f64> = joints.iter().filter(|r| r["role"] == "held_out").map(|r| r["log_score"].parse().unwrap()).collect();
    assert!(!held.is_empty(), "{joints:?}");
    assert!(
        joints.iter().any(|r| r["streams"] == "daily_cases,weekly_cases"),
        "a stop where both streams end scores them together: {joints:?}"
    );
    let summary = tsv_rows(&read(&folder, "joint_summary_rows.tsv"));
    let row: Vec<_> = summary.iter().filter(|r| r["role"] == "held_out").collect();
    assert_eq!(row.len(), 1, "{summary:?}");
    assert_eq!(row[0]["n"], held.len().to_string());
    let sum: f64 = row[0]["log_score_sum"].parse().unwrap();
    let want: f64 = held.iter().sum();
    assert!((sum - want).abs() <= 1e-9 * want.abs().max(1.0), "joint summary {sum} vs the joint rows' sum {want}");
}

/// The two layouts share their first columns through `in_90`. A forecast
/// score's files carry `origin`, `periods_ahead` and `lead` and no `mode`;
/// a data-row score's carry `mode` and none of the three.
#[test]
fn the_two_layouts_share_a_core_and_carry_their_own_columns() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let rows = two_stream_one_step(&root, cwd.path());
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--horizon",
            "10 days", "--n-draws", "2", "--particles", "20", "--holdout-after", "24", "--label", "fc",
        ]),
        "predict",
    );
    ok(&score_in(cwd.path(), &root, &["@fc", "--data", "daily_cases=daily_cases.tsv"]), "score");
    let targets = scores(&root).into_iter().map(|(p, _)| p).find(|p| *p != rows).unwrap();
    let has = |folder: &Path, file: &str, col: &str| header_of(folder, file).iter().any(|c| c == col);
    for file in ["scored_rows.tsv", "summary_rows.tsv", "joint_rows.tsv", "joint_summary_rows.tsv"] {
        assert!(!has(&rows, file, "periods_ahead"), "{file} has no periods_ahead");
        assert!(!has(&rows, file, "mode"), "{file} has no mode");
        assert!(!rows.join(file.replace("rows", "targets")).exists(), "a data-row score writes no target file");
    }
    for file in ["scored_rows.tsv", "joint_rows.tsv"] {
        assert!(has(&rows, file, "origin") && has(&rows, file, "lead"), "{file} has an origin and a lead");
    }
    for file in ["summary_rows.tsv", "joint_summary_rows.tsv"] {
        assert!(!has(&rows, file, "origin") && !has(&rows, file, "lead"), "{file} is keyed without lead");
    }
    for file in ["scored_rows.tsv", "summary_rows.tsv"] {
        assert!(has(&rows, file, "condition"), "{file} has a condition");
    }
    for file in ["scored_targets.tsv", "summary_targets.tsv", "joint_targets.tsv", "joint_summary_targets.tsv"] {
        assert!(!has(&targets, file, "mode") && !has(&targets, file, "condition"), "{file} has no mode or condition");
        assert!(has(&targets, file, "lead"), "{file} has a lead");
        assert!(!targets.join(file.replace("targets", "rows")).exists(), "a forecast score writes no data-row file");
    }
    for col in ["origin", "periods_ahead"] {
        assert!(has(&targets, "scored_targets.tsv", col), "scored_targets.tsv has {col}");
    }
    let core = |folder: &Path, file: &str| -> Vec<String> {
        let h = header_of(folder, file);
        let end = h.iter().position(|c| c == "weights_reliable").expect("the core ends at weights_reliable") + 1;
        h[..end].to_vec()
    };
    assert_eq!(core(&rows, "scored_rows.tsv"), core(&targets, "scored_targets.tsv"), "one shared core");
    // No particle dies after a forecast's origin, so every target's mixture
    // is whole: 2 draws of 20 particles.
    for file in ["scored_targets.tsv", "joint_targets.tsv"] {
        for r in tsv_rows(&read(&targets, file)) {
            assert_eq!((r["surviving_mass"].as_str(), r["n_particles"].as_str(), r["n_live"].as_str()), ("1", "40", "40"), "{file}: {r:?}");
            assert_eq!(r["log_score"], r["log_score_given_survival"], "{file}: {r:?}");
            assert_eq!(r["weights_reliable"], "", "a parameter point carries no importance weights: {file}: {r:?}");
        }
    }
    // The forecast is of a parameter point; the one-step rows are of `@fit`'s
    // draws, too few for reliable weights: every held-out row after the first
    // is predicted at importance weights marked unreliable, and no training
    // row is.
    for file in ["summary_targets.tsv", "joint_summary_targets.tsv"] {
        for r in tsv_rows(&read(&targets, file)) {
            assert_eq!(r["n_unreliable"], "0", "{file}: {r:?}");
        }
    }
    for file in ["summary_rows.tsv", "joint_summary_rows.tsv"] {
        for r in tsv_rows(&read(&rows, file)) {
            let (n, k): (usize, usize) = (r["n"].parse().unwrap(), r["n_unreliable"].parse().unwrap());
            match r["role"].as_str() {
                "held_out" => assert!(k > 0 && k <= n, "{file}: {r:?}"),
                _ => assert_eq!(k, 0, "{file}: {r:?}"),
            }
        }
    }

    let manifest: serde_json::Value = serde_json::from_str(&read(&targets, "score.json")).unwrap();
    assert_eq!(manifest["schema"], "camdl.score/v9");
    assert!(manifest["requests"]["forecast"].is_object(), "score.json records the request: {manifest:#}");
}

/// A forecast of the survey, its design file stated realised, is labelled
/// conditional on design values observed after the origin, and records the
/// statement in its options and its `design` block. Its score computes it
/// again from the stored statement (byte for byte, or nothing is written),
/// and copies the label and the statement.
#[test]
fn a_realised_design_labels_the_forecast_and_its_score() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = [
        "predict", "@fit", "--horizon", "2 weeks", "--stream", "survey", "--design", "survey=design.tsv",
        "--design-provenance", "survey=realised", "--n-draws", "4", "--particles", "20", "--label", "rd",
    ];
    ok(&predict_in(cwd.path(), &root, &line), "predict");
    let stored = predictions(&root);
    assert_eq!(stored.len(), 1);
    // The resolved provenance is in the prediction's identity: the canonical
    // options its `settings` holds.
    let identity = stored[0].1.to_string();
    assert!(identity.contains(r#"\"design\":{\"survey\":\"realised\"}"#), "{identity}");
    let fc: serde_json::Value = serde_json::from_str(&read(&stored[0].0, "forecast.json")).unwrap();
    assert_eq!(fc["labels"], serde_json::json!([crate::fit::input_labels::REALISED_DESIGN]), "{fc:#}");
    assert_eq!(fc["options"]["forecast"]["design"], serde_json::json!({ "survey": "realised" }));
    assert_eq!(fc["design"]["sources"][0]["source"], "survey");
    assert_eq!(fc["design"]["sources"][0]["provenance"], "realised");
    assert_eq!(fc["design"]["sources"][0]["streams"], serde_json::json!(["survey"]));
    // The outcome rows were observed with the design values the forecast
    // read, written as `60.0` where the design file wrote `60`: the numbers
    // the likelihood reads are equal, and the forecast is scored.
    let survey = std::fs::read_to_string(cwd.path().join("survey.tsv")).unwrap();
    let performed: String = survey
        .lines()
        .map(|l| match l.split('\t').next() {
            Some("28") => "28\t6\t60.0".to_string(),
            Some("35") => "35\t9\t70".to_string(),
            _ => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    assert!(performed.contains("28\t6\t60.0"), "the survey fixture has a row at day 28");
    std::fs::write(cwd.path().join("performed.tsv"), performed).unwrap();
    ok(&score_in(cwd.path(), &root, &["@rd", "--data", "survey=performed.tsv"]), "score");
    let manifest: serde_json::Value = serde_json::from_str(&read(&the_score(&root), "score.json")).unwrap();
    assert!(crate::fit::input_labels::carries(&manifest, crate::fit::input_labels::REALISED_DESIGN), "{manifest:#}");
    assert!(!crate::fit::input_labels::carries(&manifest, crate::fit::input_labels::REALISED_COVARIATES));
    assert_eq!(manifest["design"], serde_json::json!({ "survey": "realised" }));
}

/// A forecast is scored only against outcomes observed under the design
/// values it read, whatever their stated provenance. The survey's outcome
/// rows were observed with tested = 40, and a forecast whose design file,
/// stated realised or prospective, gives 60 and 70 is refused a score: the
/// refusal names the target, both values and the remedy, every target is
/// checked first, and nothing is written.
#[test]
fn a_score_against_outcomes_of_another_design_is_refused_and_writes_nothing() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    for provenance in ["realised", "prospective"] {
        let label = format!("d_{provenance}");
        let stated = format!("survey={provenance}");
        let line = [
            "predict", "@fit", "--horizon", "2 weeks", "--stream", "survey", "--design", "survey=design.tsv",
            "--design-provenance", &stated, "--n-draws", "4", "--particles", "20", "--label", &label,
        ];
        ok(&predict_in(cwd.path(), &root, &line), "predict");
        let out = score_in(cwd.path(), &root, &[&format!("@{label}"), "--data", "survey=survey.tsv"]);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "{provenance}: scored:\n{err}");
        for want in [
            "the score is refused, and nothing is written",
            &format!(
                "the forecast of 'survey' for t = 28 read tested = 60 from its design (stated {provenance}), and the \
                 outcome row was observed with tested = 40."
            ),
            "--design-provenance survey=realised, and score that forecast.",
        ] {
            assert!(err.contains(want), "{provenance}: missing {want:?} in:\n{err}");
        }
        assert!(scores(&root).is_empty(), "{provenance}: nothing is written");
    }
}

/// Each row of `stream` in a score's `file`, as `(t_stop, origin, lead,
/// assimilated_through)`.
fn predicted_from_cells(folder: &Path, file: &str, stream: Option<&str>) -> Vec<(String, String, String, String)> {
    tsv_rows(&read(folder, file))
        .into_iter()
        .filter(|r| stream.is_none_or(|s| r["stream"] == s))
        .map(|r| (r["t_stop"].clone(), r["origin"].clone(), r["lead"].clone(), r["assimilated_through"].clone()))
        .collect()
}

/// `(t_stop, origin, lead, assimilated_through)` as a score writes them, for
/// whole-day times; an empty conditioning end is `None`.
fn cells(stop: i64, origin: i64, through: Option<i64>) -> (String, String, String, String) {
    (stop.to_string(), origin.to_string(), (stop - origin).to_string(), through.map(|t| t.to_string()).unwrap_or_default())
}

/// The second row of the proposal's origin example table, in a one-step
/// score of the daily and the weekly stream: each weekly row is predicted
/// from the end of the daily row a day before it, its origin and its
/// conditioning end, with lead 1 day, and not from the daily row ending with
/// it. The joint row at a stop carries the same record, and the first stop
/// is predicted from the start of the run with nothing assimilated.
#[test]
fn a_weekly_row_is_predicted_from_the_daily_row_before_it() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let folder = two_stream_one_step(&root, cwd.path());
    let weekly = predicted_from_cells(&folder, "scored_rows.tsv", Some("weekly_cases"));
    assert_eq!(weekly.len(), 9, "{weekly:?}");
    for (w, row) in weekly.iter().enumerate() {
        let stop = 7 * (w as i64 + 1);
        assert_eq!(*row, cells(stop, stop - 1, Some(stop - 1)), "the weekly row ending {stop}");
    }
    let daily = predicted_from_cells(&folder, "scored_rows.tsv", Some("daily_cases"));
    assert_eq!(daily[0], cells(1, 0, None), "the first row is predicted from the start of the run");
    assert_eq!(daily[1], cells(2, 1, Some(1)));
    let joints = predicted_from_cells(&folder, "joint_rows.tsv", None);
    assert!(joints.contains(&cells(14, 13, Some(13))), "{joints:?}");
}

/// The first, third and fourth rows of the origin example table, with the
/// weekly stream alone: a row is predicted from the end of the previous
/// week, with lead 7 days, and the first row from the start of the run. An
/// `NA` row ends a week and so is an origin, but assimilates nothing, so the
/// row after it keeps the week before as its conditioning end; every other
/// row is assimilated after it is predicted, so it conditions the rows after
/// it. A free-forward score's rows are predicted from the start of the run.
#[test]
fn an_na_row_moves_the_conditioning_end_and_not_the_origin() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let weekly = std::fs::read_to_string(cwd.path().join("weekly_cases.tsv")).unwrap();
    let with_na: String = weekly.lines().map(|l| if l.starts_with("14\t") { "14\tNA\n".to_string() } else { format!("{l}\n") }).collect();
    assert_ne!(with_na, weekly, "the fixture's weekly row 14 moved");
    std::fs::write(cwd.path().join("weekly_na.tsv"), with_na).unwrap();
    let data = ["--data", "weekly_cases=weekly_na.tsv"];
    let base = ["predict", "model.camdl", "--params", "point.toml", "--n-draws", "2"];
    let one_step = ["--condition", "filter", "--particles", "40", "--label", "os"];
    ok(&predict_in(cwd.path(), &root, &[&base[..], &data, &one_step].concat()), "predict");
    ok(&score_in(cwd.path(), &root, &[&["@os"][..], &data].concat()), "score");
    let folder = the_score(&root);
    let rows = tsv_rows(&read(&folder, "scored_rows.tsv"));
    let from: Vec<(&str, &str, &str, &str, &str)> = rows
        .iter()
        .map(|r| (r["t_stop"].as_str(), r["role"].as_str(), r["origin"].as_str(), r["lead"].as_str(), r["assimilated_through"].as_str()))
        .collect();
    assert_eq!(
        from,
        [
            ("7", "unknown", "0", "7", ""),
            ("21", "unknown", "14", "7", "7"),
            ("28", "unknown", "21", "7", "21"),
            ("35", "unknown", "28", "7", "28"),
            ("42", "unknown", "35", "7", "35"),
            ("49", "unknown", "42", "7", "42"),
            ("56", "unknown", "49", "7", "49"),
            ("63", "unknown", "56", "7", "56"),
        ],
        "the NA row of day 14 is not scored and assimilates nothing, and is the origin of day 21; the row of \
         day 28 conditions day 35"
    );
    assert!(rows.iter().all(|r| r["condition"] == "filter"), "{rows:?}");

    ok(&predict_in(cwd.path(), &root, &[&base[..], &data, &["--condition", "none", "--label", "ff"]].concat()), "predict");
    ok(&score_in(cwd.path(), &root, &[&["@ff"][..], &data].concat()), "score");
    let ff = scores(&root).into_iter().map(|(p, _)| p).find(|p| *p != folder).unwrap();
    let rows = tsv_rows(&read(&ff, "scored_rows.tsv"));
    assert!(!rows.is_empty(), "{rows:?}");
    for r in &rows {
        assert_eq!((r["condition"].as_str(), r["origin"].as_str(), r["assimilated_through"].as_str()), ("none", "0", ""), "{r:?}");
        assert_eq!(r["lead"], r["t_stop"], "a free-forward row's lead is its end: {r:?}");
    }
}

/// An outcome row after the conditioning rows that measures no target of a
/// forecast, here one past the horizon, is not scored, and the score names
/// how many such rows each stream has; the rows that measure a target are
/// scored.
#[test]
fn an_outcome_row_past_a_forecasts_horizon_is_named_as_not_scored() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(
        &predict_in(cwd.path(), &root, &[
            "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--horizon",
            "5 days", "--n-draws", "2", "--particles", "10", "--holdout-after", "20", "--label", "fc",
        ]),
        "predict",
    );
    // The header and the rows of days 1 to 26: the targets end at days 21 to
    // 25, so day 26 is the one row past the horizon.
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let through_26: String = daily.lines().take(27).map(|l| format!("{l}\n")).collect();
    assert!(through_26.lines().last().unwrap().starts_with("26\t"), "{through_26}");
    std::fs::write(cwd.path().join("through_26.tsv"), through_26).unwrap();
    let err = ok(&score_in(cwd.path(), &root, &["@fc", "--data", "daily_cases=through_26.tsv"]), "score");
    assert!(err.contains("score: 5 row(s) scored"), "{err}");
    assert!(
        err.contains("score: 1 outcome row(s) of 'daily_cases' past the prediction's data are not scored in the forecast"),
        "{err}"
    );
}

/// The fixture model with a recovery rate that cannot be evaluated while R
/// holds exactly 12, so a particle whose step starts there dies, and a daily
/// likelihood with a floor of 0.5 on its rate, so a dead particle's density
/// is never zero and the filter's record tells it apart from a live particle
/// at density zero. Written to `dying.camdl` in `cwd`.
fn write_dying_model(cwd: &Path) {
    let model = std::fs::read_to_string(cwd.join("model.camdl")).unwrap();
    let dying = model
        .replace("recovery  : I --> R  @ gamma * I", "recovery  : I --> R  @ gamma * I * (R - 12 'count) / (R - 12 'count)")
        .replace("daily_cases ~ poisson(rate = rho * projected)", "daily_cases ~ poisson(rate = rho * projected + 0.5)");
    assert!(dying.contains("(R - 12 'count)") && dying.contains("projected + 0.5"), "the fixture model moved");
    std::fs::write(cwd.join("dying.camdl"), dying).unwrap();
}

/// A one-step prediction and its score on [`write_dying_model`], three
/// copies of the point at 200 particles each: the prediction's and the
/// score's folders.
fn dying_one_step(root: &Path, cwd: &Path) -> (PathBuf, PathBuf) {
    write_dying_model(cwd);
    let data = ["--data", "daily_cases=daily_cases.tsv"];
    ok(
        &predict_in(cwd, root, &[
            &["predict", "dying.camdl", "--params", "point.toml"][..], &data,
            &["--condition", "filter", "--n-draws", "3", "--particles", "200", "--label", "dying"],
        ]
        .concat()),
        "predict",
    );
    ok(&score_in(cwd, root, &[&["@dying"][..], &data].concat()), "score");
    let (prediction, _) = predictions(root).into_iter().next().unwrap();
    (prediction, the_score(root))
}

/// Where some particles die, the one-step band of a row is drawn from the
/// particles the score reads, the live ones: its quantiles are the scored
/// row's.
#[test]
fn a_one_step_band_and_its_score_read_the_live_particles_alone() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let (prediction, score) = dying_one_step(&root, cwd.path());
    let bands = tsv_rows(&read(&prediction, "predictive/daily_cases.tsv"));
    let scored = tsv_rows(&read(&score, "scored_rows.tsv"));
    assert_eq!(bands.len(), scored.len(), "one band per scored row");
    for (b, s) in bands.iter().zip(&scored) {
        assert_eq!(b["time"], s["t_stop"]);
        for q in ["q05", "q25", "q50", "q75", "q95"] {
            assert_eq!(b[q], s[q], "{q} of the row ending {}", s["t_stop"]);
        }
    }
}

/// Where some particles die, a one-step row's log score is the joint log
/// density of the outcome and of no failure: each live particle at weight
/// 1/N and a dead one at zero, the filter's likelihood increment at the row.
/// So the per-row scores sum to `pfilter`'s log-likelihood at the same
/// particles and seed, as they do where none dies
/// (`the_one_step_score_sums_to_the_pfilter_log_likelihood`). The joint
/// rows, of the one stream, read the same mixture.
#[test]
fn a_one_step_log_score_is_the_joint_density_of_the_outcome_and_survival() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    write_dying_model(cwd.path());
    let data = ["--data", "daily_cases=daily_cases.tsv"];
    ok(
        &predict_in(cwd.path(), &root, &[
            &["predict", "dying.camdl", "--params", "point.toml"][..], &data,
            &["--condition", "filter", "--n-draws", "1", "--particles", "200", "--seed", "7", "--label", "os"],
        ]
        .concat()),
        "predict",
    );
    ok(&score_in(cwd.path(), &root, &[&["@os"][..], &data].concat()), "score");
    let folder = the_score(&root);
    let manifest: serde_json::Value = serde_json::from_str(&read(&folder, "score.json")).unwrap();
    let notes = manifest["notes"].to_string();
    assert!(notes.contains("had particles whose simulation step failed"), "some particle died: {notes}");
    let sum = |file: &str| -> f64 { tsv_rows(&read(&folder, file)).iter().map(|r| r["log_score"].parse::<f64>().unwrap()).sum() };
    let (per_row, joint) = (sum("scored_rows.tsv"), sum("joint_rows.tsv"));
    let seed = draw_zero_seed(7).to_string();
    ok(
        &predict_in(cwd.path(), &root, &[
            &["pfilter", "dying.camdl", "--params", "point.toml"][..], &data, &["--particles", "200", "--seed", &seed],
        ]
        .concat()),
        "pfilter",
    );
    let pf = folders(&root).into_iter().find(|(_, id, _)| id["kind"] == "pfilter").expect("a stored pfilter run").0;
    let loglik: f64 = toml::from_str::<toml::Table>(&read(&pf, "loglik.toml")).unwrap()["loglik"].as_float().unwrap();
    assert!((per_row - loglik).abs() <= 1e-9 * loglik.abs(), "per-row sum {per_row} vs pfilter {loglik}");
    assert!((per_row - joint).abs() <= 1e-9 * per_row.abs(), "per-row sum {per_row} vs joint sum {joint}");
}

/// The recovery rate of [`write_dying_model`] under the fixture's plain
/// Poisson likelihood for the daily cases. A particle dies at the first
/// substep of a day, before any of the day's flow, so its dead state gives a
/// positive count density zero, as a live particle's state can. The filter's
/// record says which particles it held dead: the band of a one-step row and
/// its score read the live particles alone. Each row's joint log score is
/// `pfilter`'s at the same particles and seed, row by row in its
/// prequential trace, and the scores sum to its log-likelihood. Each row
/// reports its surviving mass, the share of the particles alive, and its
/// log score given survival, which exceeds the joint one by −ln s; the band
/// reports the same, and the summary counts the rows with a failure.
#[test]
fn a_dead_particle_at_density_zero_is_no_state_of_a_one_step_row() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let model = std::fs::read_to_string(cwd.path().join("model.camdl")).unwrap();
    let plain = model
        .replace("recovery  : I --> R  @ gamma * I", "recovery  : I --> R  @ gamma * I * (R - 12 'count) / (R - 12 'count)");
    assert!(plain.contains("(R - 12 'count)") && plain.contains("daily_cases ~ poisson(rate = rho * projected)"), "the fixture model moved");
    std::fs::write(cwd.path().join("plain.camdl"), plain).unwrap();
    let data = ["--data", "daily_cases=daily_cases.tsv"];
    let predicted = ok(
        &predict_in(cwd.path(), &root, &[
            &["predict", "plain.camdl", "--params", "point.toml"][..], &data,
            &["--condition", "filter", "--n-draws", "1", "--particles", "200", "--seed", "7", "--label", "plain"],
        ]
        .concat()),
        "predict",
    );
    let scored_err = ok(&score_in(cwd.path(), &root, &[&["@plain"][..], &data].concat()), "score");
    let folder = the_score(&root);
    let manifest: serde_json::Value = serde_json::from_str(&read(&folder, "score.json")).unwrap();
    let notes = manifest["notes"].to_string();
    assert!(notes.contains("had particles whose simulation step failed"), "some particle died: {notes}");
    assert_eq!(manifest["survival"]["joint"], serde_json::json!(["log_score"]));
    assert!(manifest["survival"]["given_survival"].as_array().unwrap().iter().any(|c| c == "crps"));
    let (prediction, _) = predictions(&root).into_iter().next().unwrap();
    let bands = tsv_rows(&read(&prediction, "predictive/daily_cases.tsv"));
    let scored = tsv_rows(&read(&folder, "scored_rows.tsv"));
    assert_eq!(bands.len(), scored.len(), "one band per scored row");
    for (b, s) in bands.iter().zip(&scored) {
        for q in ["q05", "q25", "q50", "q75", "q95"] {
            assert_eq!(b[q], s[q], "{q} of the row ending {}", s["t_stop"]);
        }
    }
    let per_row: f64 = scored.iter().map(|r| r["log_score"].parse::<f64>().unwrap()).sum();
    let seed = draw_zero_seed(7).to_string();
    ok(
        &predict_in(cwd.path(), &root, &[
            &["pfilter", "plain.camdl", "--params", "point.toml"][..], &data,
            &["--particles", "200", "--seed", &seed, "--save-prequential", "q"],
        ]
        .concat()),
        "pfilter",
    );
    let pf = folders(&root).into_iter().find(|(_, id, _)| id["kind"] == "pfilter").expect("a stored pfilter run").0;
    let loglik: f64 = toml::from_str::<toml::Table>(&read(&pf, "loglik.toml")).unwrap()["loglik"].as_float().unwrap();
    assert!((per_row - loglik).abs() <= 1e-9 * loglik.abs(), "per-row sum {per_row} vs pfilter {loglik}");
    let num = |r: &BTreeMap<String, String>, c: &str| -> f64 { r[c].parse().unwrap_or_else(|_| panic!("{c}: {r:?}")) };
    let mut failed = Vec::new();
    for (b, s) in bands.iter().zip(&scored) {
        let mass = num(s, "surviving_mass");
        let (joint, given) = (num(s, "log_score"), num(s, "log_score_given_survival"));
        assert!((given - joint + mass.ln()).abs() <= 1e-12 * joint.abs().max(1.0), "{s:?}");
        assert_eq!(s["n_particles"], "200");
        assert!((mass - num(s, "n_live") / 200.0).abs() <= 1e-15, "one draw: s is the share alive: {s:?}");
        for c in ["surviving_mass", "n_particles", "n_live"] {
            assert_eq!(b[c], s[c], "the band's {c} at {}", s["t_stop"]);
        }
        if mass < 1.0 {
            failed.push(mass);
        } else {
            assert_eq!((s["surviving_mass"].as_str(), s["n_live"].as_str()), ("1", "200"));
        }
    }
    assert!(!failed.is_empty(), "some row had a failure");
    let smallest = failed.iter().copied().fold(1.0, f64::min);
    assert_eq!(manifest["survival"]["rows_with_failure"], failed.len());
    assert_eq!(manifest["survival"]["min_surviving_mass"].as_f64(), Some(smallest));
    let (pred, _) = predictions(&root).into_iter().next().unwrap();
    let pmanifest: serde_json::Value = serde_json::from_str(&read(&pred, "predictive.json")).unwrap();
    assert_eq!(pmanifest["survival"]["rows_with_failure"], failed.len());
    let shown = crate::quantile::fmt_value(smallest);
    for (what, err) in [("predict", &predicted), ("score", &scored_err)] {
        let line = err.lines().find(|l| l.contains("warning:")).unwrap_or_else(|| panic!("{what} warns:\n{err}"));
        assert!(line.contains(&format!("{} ", failed.len())) && line.contains(&format!("smallest surviving mass {shown}")), "{what}: {line}");
        assert!(line.contains("computational"), "{what}: {line}");
    }
    // A reused prediction and a reused score warn as well.
    let again = ok(
        &predict_in(cwd.path(), &root, &[
            &["predict", "plain.camdl", "--params", "point.toml"][..], &data,
            &["--condition", "filter", "--n-draws", "1", "--particles", "200", "--seed", "7", "--label", "plain"],
        ]
        .concat()),
        "predict again",
    );
    assert!(again.contains("reused") && again.contains("warning:"), "{again}");
    let again = ok(&score_in(cwd.path(), &root, &[&["@plain"][..], &data].concat()), "score again");
    assert!(again.contains("reused") && again.contains("warning:"), "{again}");
    let summary = tsv_rows(&read(&folder, "summary_rows.tsv"));
    assert_eq!(summary.len(), 1);
    assert_eq!(summary[0]["n_rows_with_failure"], failed.len().to_string());
    assert_eq!(num(&summary[0], "min_surviving_mass"), failed.iter().copied().fold(1.0, f64::min));
    let trace: serde_json::Value = serde_json::from_str(&read(cwd.path(), "q.json")).unwrap();
    let steps = trace["steps"].as_array().unwrap();
    assert_eq!(steps.len(), scored.len(), "one prequential step per scored row");
    for (s, step) in scored.iter().zip(steps) {
        assert_eq!(s["t_stop"].parse::<f64>().unwrap(), step["t"].as_f64().unwrap());
        let (a, b) = (s["log_score"].parse::<f64>().unwrap(), step["per_stream"][0]["log_score"].as_f64().unwrap());
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "the row ending {}: score {a}, pfilter {b}", s["t_stop"]);
    }
}

/// Every predicted row records its origin, and its lead is the end of what
/// it measures minus that origin: in the default prediction's two requests,
/// told apart by `condition`, in its tables and its score, and in a
/// forecast's score. A free-forward row is predicted from the start of the
/// run, past the data included; a one-step row from a time before its end.
/// The data-row summary is keyed by `condition` and not by lead. The daily
/// rows here end at day 40, so free-forward writes rows past them to the end
/// of the run, day 63; every stream's rows are labelled with their end.
#[test]
fn every_predicted_row_records_its_origin_and_its_lead() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let through_40: String = daily.lines().take(41).map(|l| format!("{l}\n")).collect();
    std::fs::write(cwd.path().join("through_40.tsv"), through_40).unwrap();
    let data = ["--data", "daily_cases=through_40.tsv", "--data", "weekly_cases=weekly_cases.tsv"];
    let point = ["predict", "model.camdl", "--params", "point.toml", "--n-draws", "2"];
    let base = [&point[..], &["--holdout-after", "24"]].concat();
    ok(&predict_in(cwd.path(), &root, &[&point[..], &data, &["--particles", "20", "--label", "both"]].concat()), "predict");
    ok(&score_in(cwd.path(), &root, &[&["@both"][..], &data].concat()), "score");
    let num = |r: &BTreeMap<String, String>, c: &str| -> f64 { r[c].parse().unwrap_or_else(|_| panic!("{c}: {r:?}")) };

    let (prediction, _) = predictions(&root).into_iter().next().unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for stream in ["daily_cases", "weekly_cases"] {
        for r in tsv_rows(&read(&prediction, &format!("predictive/{stream}.tsv"))) {
            assert_eq!(num(&r, "lead"), num(&r, "time") - num(&r, "origin"), "{stream}: {r:?}");
            match r["condition"].as_str() {
                "none" => assert_eq!(r["origin"], "0", "{r:?}"),
                "filter" => assert!(num(&r, "origin") < num(&r, "time"), "{r:?}"),
                other => panic!("condition {other}: {r:?}"),
            }
            seen.insert((r["condition"].clone(), r["role"].clone()));
        }
    }
    assert!(seen.contains(&("none".to_string(), "future".to_string())), "a free-forward row past the data: {seen:?}");
    assert!(seen.contains(&("filter".to_string(), "unknown".to_string())), "{seen:?}");

    let score = the_score(&root);
    let rows = tsv_rows(&read(&score, "scored_rows.tsv"));
    for r in &rows {
        assert_eq!(num(r, "lead"), num(r, "t_stop") - num(r, "origin"), "{r:?}");
    }
    let conditions: std::collections::BTreeSet<&str> = rows.iter().map(|r| r["condition"].as_str()).collect();
    assert_eq!(conditions, ["filter", "none"].into(), "the two requests' rows, apart");
    let summary = tsv_rows(&read(&score, "summary_rows.tsv"));
    for r in &summary {
        let n = rows
            .iter()
            .filter(|s| s["stream"] == r["stream"] && s["condition"] == r["condition"] && s["role"] == r["role"])
            .count();
        assert_eq!(r["n"].parse::<usize>().unwrap(), n, "one summary row per (stream, condition, role): {r:?}");
    }

    ok(
        &predict_in(cwd.path(), &root, &[&base[..], &data, &["--horizon", "10 days", "--particles", "20", "--label", "fc"]].concat()),
        "predict",
    );
    ok(&score_in(cwd.path(), &root, &[&["@fc"][..], &data].concat()), "score");
    let fc = scores(&root).into_iter().map(|(p, _)| p).find(|p| *p != score).unwrap();
    let targets = tsv_rows(&read(&fc, "scored_targets.tsv"));
    assert!(!targets.is_empty());
    for r in &targets {
        assert_eq!(r["origin"], "24", "{r:?}");
        assert_eq!(num(r, "lead"), num(r, "t_stop") - 24.0, "{r:?}");
    }
}

/// A forecast's score records how its draws' states at the origin were
/// computed, read from the prediction's own options: from the PGAS fit's
/// stored states, each draw's samples are its forward replicates and no
/// filter ran; from a filter, each draw's samples are its particles.
#[test]
fn a_forecast_score_records_the_state_source_and_samples_per_draw() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let forecast = |extra: &[&str], label: &str| -> serde_json::Value {
        let base = ["predict", "@pgas", "--horizon", "1 weeks", "--stream", "daily_cases", "--n-draws", "4"];
        ok(&predict_in(cwd.path(), &root, &[&base[..], extra, &["--label", label]].concat()), "predict");
        let before: Vec<PathBuf> = scores(&root).into_iter().map(|(p, _)| p).collect();
        let (handle, score_label) = (format!("@{label}"), format!("s_{label}"));
        ok(&score_in(cwd.path(), &root, &[&handle, "--data", "daily_cases=daily_cases.tsv", "--label", &score_label]), "score");
        let folder = scores(&root).into_iter().map(|(p, _)| p).find(|p| !before.contains(p)).expect("a new score");
        let manifest: serde_json::Value = serde_json::from_str(&read(&folder, "score.json")).unwrap();
        manifest["requests"]["forecast"].clone()
    };
    let fit = forecast(&["--state-source", "fit", "--replicates", "5"], "from_states");
    assert_eq!(fit["basis"], serde_json::json!({"fit_states": {"replicates_per_draw": 5}}), "{fit:#}");
    assert_eq!((fit["n_draws"].as_u64(), fit["samples_per_draw"].as_u64()), (Some(4), Some(5)), "{fit:#}");
    assert_eq!(fit["provenance"], serde_json::json!({"posterior": {"n_draws": 4}}), "{fit:#}");
    let filter = forecast(&["--particles", "20"], "from_filter");
    assert_eq!(filter["basis"], "filtered", "{filter:#}");
    assert_eq!((filter["n_draws"].as_u64(), filter["samples_per_draw"].as_u64()), (Some(4), Some(20)), "{filter:#}");

    // compare reads each basis back, differences the two at every lead, and
    // names the forecast no filter produced.
    let out = camdl(cwd.path(), &root, &["compare", "@s_from_states", "@s_from_filter", "--format", "json"].map(String::from), &[]);
    ok(&out, "compare");
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let tables = doc["tables"].as_array().unwrap_or_else(|| panic!("{doc:#}"));
    assert_eq!(tables.len(), 7, "one table per lead: {doc:#}");
    for t in tables {
        let basis = |name: &str| t["rows"].as_array().unwrap().iter().find(|r| r["name"] == name).map(|r| r["basis"].clone());
        assert_eq!(basis("@s_from_states"), Some(serde_json::json!({"fit_states": {"replicates_per_draw": 5}})), "{t:#}");
        assert_eq!(basis("@s_from_filter"), Some(serde_json::json!("filtered")), "{t:#}");
        assert!(t["filter_settings_unchecked"].as_str()
            .is_some_and(|n| n.contains("'@s_from_states' was predicted without a particle filter")), "{t:#}");
    }
}
