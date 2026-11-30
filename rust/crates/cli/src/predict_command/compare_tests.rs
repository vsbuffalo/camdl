//! `camdl compare` on stored scores, checked by running the release binary
//! on this module's fixture: a held-out comparison of two stored fits is the
//! difference of their stored scores, a score compare computes is stored and
//! reused, and scores at different leads or reaches are refused.

use super::*;

fn ok(out: &Output, what: &str) -> String {
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{what}:\n{err}");
    err
}

fn run(cwd: &Path, root: &Path, line: &[&str]) -> Output {
    camdl(cwd, root, &line.iter().map(|s| s.to_string()).collect::<Vec<_>>(), &[])
}

/// The fixture's three outcome files, as `--data` arguments.
const DATA: &[&str] =
    &["--data", "daily_cases=daily_cases.tsv", "--data", "weekly_cases=weekly_cases.tsv", "--data", "survey=survey.tsv"];

/// Every stored score under `root`: its folder.
fn score_folders(root: &Path) -> Vec<PathBuf> {
    folders(root).into_iter().filter(|(_, id, _)| id["kind"] == crate::fit_store::Score::KIND).map(|(p, _, _)| p).collect()
}

/// The sum of a one-step score's joint log scores over its rows of `role`:
/// the elpd compare reports for it.
fn joint_sum(folder: &Path, role: &str) -> (usize, f64) {
    let rows = tsv_rows(&std::fs::read_to_string(folder.join("joint_rows.tsv")).unwrap());
    let joint: Vec<f64> = rows
        .iter()
        .filter(|r| r["role"] == role)
        .map(|r| r["log_score"].parse::<f64>().unwrap())
        .collect();
    (joint.len(), joint.iter().sum())
}

/// The rows of `compare --format json`, by name.
fn compared(out: &Output) -> BTreeMap<String, serde_json::Value> {
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!("{e}: {}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
    });
    doc["rows"].as_array().unwrap().iter().map(|r| (r["name"].as_str().unwrap().to_string(), r.clone())).collect()
}

/// Two stored fits that held their rows after day 24 out, each predicted
/// one-step given the files they were given (`camdl predict --data`) and
/// scored by `camdl score` against them:
/// `compare` finds the two stored scores, computes nothing, and reports each
/// row's elpd as the sum of its score's joint log scores over the held-out
/// rows, and Δelpd as their difference.
#[test]
fn a_held_out_compare_of_two_stored_fits_differences_their_stored_scores() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let opts = ["--condition", "filter", "--n-draws", "4", "--particles", "30"];
    for (fit, label) in [("@fit", "p_fit"), ("@other", "p_other")] {
        ok(&predict_in(cwd.path(), &root, &[&["predict", fit][..], &opts, DATA, &["--label", label]].concat()), "predict");
        ok(&run(cwd.path(), &root, &[&["score", &format!("@{label}")][..], DATA].concat()), "score");
    }
    let before = folders(&root).len();
    let out = run(cwd.path(), &root, &[
        "compare", "@fit", "@other", "--condition", "filter", "--draws", "4", "--particles", "30", "--replicates", "1",
        "--format", "json",
    ]);
    ok(&out, "compare");
    assert_eq!(folders(&root).len(), before, "compare found the stored scores and stored nothing");
    let rows = compared(&out);
    let mut stored: Vec<(usize, f64)> =
        score_folders(&root).iter().map(|s| joint_sum(s, "held_out")).collect();
    let mut shown: Vec<(usize, f64)> = rows
        .values()
        .map(|r| (r["t_score"].as_u64().unwrap() as usize, r["elpd"].as_f64().unwrap()))
        .collect();
    stored.sort_by(|a, b| a.1.total_cmp(&b.1));
    shown.sort_by(|a, b| a.1.total_cmp(&b.1));
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
    assert!(
        shown.len() == 2 && shown.iter().zip(&stored).all(|(s, t)| s.0 == t.0 && close(s.1, t.1)),
        "each row is one stored score's held-out rows: {shown:?} vs {stored:?}"
    );
    assert!(stored.iter().all(|(n, _)| *n > 0), "{stored:?}");
    for r in rows.values() {
        assert_eq!(r["role"], "held_out", "{r}");
        assert!(r["conditioning"]["hold_out_tail"]["train_end"] == serde_json::json!(24.0), "{r}");
    }
    let base = doc_baseline(&out);
    let other = rows.keys().find(|k| **k != base).unwrap().clone();
    let delta = rows[&other]["delta_elpd"].as_f64().unwrap();
    let want = rows[&other]["elpd"].as_f64().unwrap() - rows[&base]["elpd"].as_f64().unwrap();
    assert!(close(delta, want), "Δelpd {delta} is the difference of the stored sums, {want}");
    assert!(close(want, stored[0].1 - stored[1].1), "the baseline is the higher elpd");
}

fn doc_baseline(out: &Output) -> String {
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    doc["baseline"].as_str().unwrap().to_string()
}

/// A score compare needs and does not find is computed, from a prediction
/// it computes, and stored; a second compare of the same fits finds both
/// and computes nothing, and prints the same table.
#[test]
fn a_missing_score_is_computed_once_and_reused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = [&["compare", "@fit", "@other", "--draws", "4", "--particles", "20", "--replicates", "1"][..], DATA].concat();
    let start = folders(&root).len();
    let first = run(cwd.path(), &root, &line);
    ok(&first, "first compare");
    assert_eq!(score_folders(&root).len(), 2, "one score per fit");
    assert_eq!(predictions(&root).len(), 2, "one prediction per fit");
    let after_first = folders(&root).len();
    assert!(after_first > start);
    let second = run(cwd.path(), &root, &line);
    let err = ok(&second, "second compare");
    assert_eq!(folders(&root).len(), after_first, "nothing is stored again");
    assert!(err.contains("reused the stored score"), "{err}");
    assert_eq!(first.stdout, second.stdout, "the same table");
    let table = String::from_utf8_lossy(&first.stdout);
    assert!(table.contains("role") && table.contains("held_out"), "{table}");
    assert!(table.contains("mean WIS") && table.contains("cov50"), "{table}");
    assert!(table.contains("filter noise not measured") || table.contains("within noise"), "{table}");
}

/// The held-out rows of a stored fit are scored only against outcome files
/// or a stored score: with neither, compare says so and stores no score.
/// `--in-sample` compares the training rows, which need no file.
#[test]
fn held_out_rows_need_their_outcomes_and_in_sample_rows_do_not() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let base = ["compare", "@fit", "@other", "--draws", "4", "--particles", "20", "--replicates", "1"];
    let out = run(cwd.path(), &root, &base);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("--data STREAM=FILE") && err.contains("--in-sample"), "{err}");
    assert!(score_folders(&root).is_empty());
    let out = run(cwd.path(), &root, &[&base[..], &["--in-sample", "--format", "json"]].concat());
    ok(&out, "compare --in-sample");
    let rows = compared(&out);
    for r in rows.values() {
        assert_eq!(r["role"], "trained", "{r}");
        assert_eq!(r["conditioning"], "in_sample", "{r}");
        assert!(r["derivation"]["overrides"].as_array().unwrap().contains(&serde_json::json!("in_sample_forced")), "{r}");
    }
}

/// Forecast scores are compared lead by lead, one table each, and two
/// forecasts that reach to different leads are refused, naming the field.
/// One reach written two ways is one forecast.
#[test]
fn forecasts_are_compared_per_lead_and_refused_at_different_leads_or_reaches() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    // Each forecast's folder, `predict/forecast-<id12>`, read off what predict
    // says it wrote.
    let fc = |fit: &str, horizon: &str, label: &str| -> String {
        let said = ok(
            &predict_in(cwd.path(), &root, &[
                "predict", fit, "--horizon", horizon, "--stream", "daily_cases", "--n-draws", "4", "--particles", "20",
                "--label", label,
            ]),
            "predict",
        );
        ok(&run(cwd.path(), &root, &[&["score", &format!("@{label}")][..], DATA].concat()), "score");
        let at = said.find("predict/forecast-").unwrap_or_else(|| panic!("no forecast folder in:\n{said}"));
        said[at..at + "predict/forecast-".len() + 12].to_string()
    };
    fc("@fit", "3 days", "a3");
    let b3 = fc("@other", "3 days", "b3");
    fc("@other", "5 days", "b5");
    let out = run(cwd.path(), &root, &["compare", "@a3", "@b3"]);
    let table = ok(&out, "compare per lead");
    let _ = table;
    let text = String::from_utf8_lossy(&out.stdout);
    assert_eq!(text.matches("Scored steps:").count(), 3, "one table per lead:\n{text}");
    assert!(text.contains("lead") && text.contains("future"), "{text}");

    let out = run(cwd.path(), &root, &["compare", "@a3", "@b5"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("different leads"), "{err}");

    // The same reach in model time, written as a bare number, is the
    // prediction `3 days` made, stored in the same folder and compared as it
    // is.
    assert_eq!(fc("@other", "3", "b3n"), b3, "one reach written two ways is one prediction");
    ok(&run(cwd.path(), &root, &["compare", "@a3", "@b3n"]), "compare one reach written two ways");
}

/// A one-step score and a forecast score, of the data-row and the target
/// layout, are refused together: the one-step rows have no lead and the
/// forecast's have one per target.
#[test]
fn a_one_step_score_and_a_forecast_score_are_refused_together() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    for (fit, mode, label) in [("@fit", &["--condition", "filter"][..], "os"), ("@other", &["--horizon", "3 days", "--stream", "daily_cases"][..], "fc")] {
        ok(
            &predict_in(cwd.path(), &root, &[&["predict", fit][..], mode, DATA, &["--n-draws", "4", "--particles", "20", "--label", label]].concat()),
            "predict",
        );
        ok(&run(cwd.path(), &root, &[&["score", &format!("@{label}")][..], DATA].concat()), "score");
    }
    let out = run(cwd.path(), &root, &["compare", "@os", "@fc"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("different leads") && err.contains("'@os' at —") && err.contains("'@fc' at 1, 2, 3"), "{err}");
}

/// Each fixture data file cut to its header and the rows after day 24, the
/// training extent of `@fit`: the files `--data-held-out` takes.
fn write_held_out_files(cwd: &Path) {
    for f in ["daily_cases.tsv", "weekly_cases.tsv", "survey.tsv"] {
        let text = std::fs::read_to_string(cwd.join(f)).unwrap();
        let mut lines = text.lines();
        let mut out = format!("{}\n", lines.next().unwrap());
        for l in lines.filter(|l| l.split('\t').next().unwrap().parse::<f64>().unwrap() > 24.0) {
            out += &format!("{l}\n");
        }
        std::fs::write(cwd.join(format!("held_{f}")), out).unwrap();
    }
}

const HELD: &[&str] = &[
    "--data-held-out", "daily_cases=held_daily_cases.tsv", "--data-held-out", "weekly_cases=held_weekly_cases.tsv",
    "--data-held-out", "survey=held_survey.tsv",
];

/// A stream's held-out rows given alone (`--data-held-out`) are the outcome
/// the whole file gives: the score of a prediction against the whole files is
/// found again, not computed, when the same rows are given as held-out files,
/// and `compare` reads them too. A file with a row that does not end after
/// the conditioning rows is refused, naming the row, and so is a stream given
/// both ways.
#[test]
fn held_out_rows_given_alone_are_the_outcome_the_whole_file_gives() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    write_held_out_files(cwd.path());
    ok(&predict_in(cwd.path(), &root, &[
        &["predict", "@fit", "--condition", "filter", "--n-draws", "4", "--particles", "20", "--label", "p"][..], DATA,
    ].concat()), "predict");
    ok(&run(cwd.path(), &root, &[&["score", "@p"][..], DATA].concat()), "score of the whole files");
    assert_eq!(score_folders(&root).len(), 1);
    let err = ok(&run(cwd.path(), &root, &[&["score", "@p"][..], HELD].concat()), "score of the held-out files");
    assert!(err.contains("reused the stored score"), "one outcome stated two ways is one score: {err}");
    assert_eq!(score_folders(&root).len(), 1);

    let out = run(cwd.path(), &root, &[
        "score", "@p", "--data", "daily_cases=daily_cases.tsv", "--data-held-out", "daily_cases=held_daily_cases.tsv",
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("--data and --data-held-out both give the rows of stream `daily_cases`"), "{err}");

    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let early: String = daily.lines().enumerate().filter(|(i, l)| *i == 0 || l.split('\t').next().unwrap().parse::<f64>().unwrap() >= 24.0)
        .map(|(_, l)| format!("{l}\n")).collect();
    std::fs::write(cwd.path().join("early.tsv"), early).unwrap();
    let out = run(cwd.path(), &root, &["score", "@p", "--data-held-out", "daily_cases=early.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("row 1 of 'daily_cases' (time 24) ends at t = 24"), "{err}");
    assert_eq!(score_folders(&root).len(), 1, "nothing more is stored");

    let line = [&["compare", "@fit", "@other", "--draws", "4", "--particles", "20", "--replicates", "1"][..], HELD].concat();
    ok(&run(cwd.path(), &root, &line), "compare --data-held-out");

    // What the store records of the outcome tables names the files given,
    // not the scratch files a held-out file is completed into.
    let text = store_text(&root);
    assert!(!text.contains("camdl-score-held-out-"), "a scratch path is recorded");
    assert!(text.contains("held_daily_cases.tsv"), "the held-out file given is recorded");
}

/// Every text file under `root`, concatenated.
fn store_text(root: &Path) -> String {
    let mut text = String::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let path = e.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Ok(t) = std::fs::read_to_string(&path) {
                text += &t;
            }
        }
    }
    text
}

/// Every prediction compare makes runs its filters at one particle count,
/// `--particles` or, for a fit run, the count `camdl predict` would use (the
/// fixture's PMMH filter's 50). A stored prediction at another count is
/// refused before anything is computed, naming each input's count, where a
/// fit run's came from, and the `--particles` that agrees with it; given
/// that count, the stored score is compared against a fit run, each predicted
/// at five seeds under `--replicates 5`, the stored one posed again from its
/// own seed.
#[test]
fn one_particle_count_for_every_prediction_and_a_stored_one_at_another_is_refused_first() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(&predict_in(cwd.path(), &root, &[
        &["predict", "@fit", "--condition", "filter", "--n-draws", "4", "--particles", "20", "--label", "p20"][..], DATA,
    ].concat()), "predict");
    ok(&run(cwd.path(), &root, &[&["score", "@p20"][..], DATA].concat()), "score");
    let before = folders(&root).len();
    let out = run(cwd.path(), &root, &[&["compare", "@p20", "@other", "--draws", "4"][..], DATA].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("'@p20' 20 (stored)"), "{err}");
    assert!(
        err.contains("'@other' 50 (a fit run, which compare predicts at the count of its fit's own filter)"),
        "{err}"
    );
    assert!(err.contains("pass --particles 20"), "{err}");
    assert_eq!(folders(&root).len(), before, "refused before anything is computed");

    let out = run(cwd.path(), &root, &[
        &["compare", "@p20", "@other", "--draws", "4", "--particles", "20", "--replicates", "5", "--format", "json"][..],
        DATA,
    ].concat());
    ok(&out, "compare at the stored count");
    for r in compared(&out).values() {
        assert_eq!(r["derivation"]["particles"], 20, "{r}");
        assert_eq!(r["derivation"]["replicates"], 5, "{r}");
        assert!(r["mc_se_elpd"].as_f64().is_some_and(f64::is_finite), "{r}");
    }
    assert_eq!(predictions(&root).len(), 10, "five predictions of each input");
}

/// A fit run is compared against a stored score with no waiver: the stored
/// score's prediction ran its filters at the count compare predicts the fit
/// run at (its PMMH filter's 50, as `camdl predict` defaults to). By default
/// compare compares the stored score as it is and predicts the fit run once:
/// one new prediction, no filter-noise SE, and one note saying so and naming
/// `--replicates 5`.
#[test]
fn a_fit_run_compares_against_a_stored_score_with_no_waiver_and_one_prediction() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(&predict_in(cwd.path(), &root, &[
        &["predict", "@fit", "--condition", "filter", "--n-draws", "4", "--label", "p"][..], DATA,
    ].concat()), "predict");
    ok(&run(cwd.path(), &root, &[&["score", "@p", "--label", "s"][..], DATA].concat()), "score");
    let before = predictions(&root).len();
    let out = run(cwd.path(), &root, &[&["compare", "@s", "@other", "--draws", "4", "--format", "json"][..], DATA].concat());
    ok(&out, "compare");
    assert_eq!(predictions(&root).len(), before + 1, "one prediction of the fit run, and none of the stored score");
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(
        doc["filter_noise_unassessed"].as_str().is_some_and(|s| s.contains("not assessed") && s.contains("--replicates 5")),
        "{doc:#}"
    );
    let rows = compared(&out);
    assert_eq!(rows.len(), 2);
    for r in rows.values() {
        assert_eq!(r["derivation"]["replicates"], 1, "{r}");
        assert_eq!(r["derivation"]["particles"], 50, "{r}");
        assert!(r["mc_se_elpd"].is_null(), "{r}");
        assert_eq!(r["role"], "held_out", "{r}");
    }
    let table = run(cwd.path(), &root, &[&["compare", "@s", "@other", "--draws", "4"][..], DATA].concat());
    let text = format!("{}{}", String::from_utf8_lossy(&table.stdout), ok(&table, "compare table"));
    assert_eq!(text.matches("filter noise not assessed").count(), 1, "{text}");
    assert_eq!(predictions(&root).len(), before + 1, "the second compare reuses what the first stored");
}

/// A fit whose file sets `[predict] particles` is predicted at that count by
/// `camdl predict` and by `camdl compare` when no `--particles` is given, and
/// the manifest records the count and its source; `--particles` overrides
/// it. A PGAS fit, with no filtering count of its own, is predicted at 500.
#[test]
fn a_fits_predict_particles_sets_predict_and_compare_and_the_flag_overrides_it() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let set = FIT.replace("[method]", "[predict]\nparticles = 37\n\n[method]");
    std::fs::write(cwd.path().join("fit_set.toml"), set).unwrap();
    ok(&run(cwd.path(), &root, &["fit", "run", "fit_set.toml", "--seed", "3", "--label", "set", "--progress", "none"]), "fit");
    // The manifest of the prediction `line` stores, or `None` when it reuses
    // one already stored.
    let predict = |fit: &str, extra: &[&str], label: &str| -> Option<serde_json::Value> {
        let before: Vec<PathBuf> = predictions(&root).into_iter().map(|(p, _)| p).collect();
        ok(&predict_in(cwd.path(), &root, &[
            &["predict", fit, "--condition", "filter", "--n-draws", "2", "--label", label][..], extra, DATA,
        ].concat()), label);
        let new: Vec<PathBuf> = predictions(&root).into_iter().map(|(p, _)| p).filter(|p| !before.contains(p)).collect();
        assert!(new.len() <= 1, "{new:?}");
        new.first().map(|f| serde_json::from_slice(&std::fs::read(f.join("predictive.json")).unwrap()).unwrap())
    };
    let m = predict("@set", &[], "by_config").expect("a new prediction");
    assert_eq!(m["particles"], serde_json::json!({ "n": 37, "source": "fit_config" }), "{m:#}");
    assert_eq!(m["options"]["particles"], 37, "{m:#}");
    let m = predict("@set", &["--particles", "20"], "by_flag").expect("a new prediction");
    assert_eq!(m["particles"], serde_json::json!({ "n": 20, "source": "flag" }), "{m:#}");
    assert!(
        predict("@set", &["--particles", "37"], "equal_flag").is_none(),
        "--particles at the fit's default is the prediction the default made"
    );
    let m = predict("@pgas", &[], "pgas_default").expect("a new prediction");
    assert_eq!(m["particles"], serde_json::json!({ "n": 500, "source": "default" }), "{m:#}");

    let out = run(cwd.path(), &root, &[&["compare", "@set", "@by_config", "--draws", "2", "--format", "json"][..], DATA].concat());
    ok(&out, "compare at the fit's [predict] particles");
    for r in compared(&out).values() {
        assert_eq!(r["derivation"]["particles"], 37, "{r}");
    }
}

/// An outcome file that no compared prediction reads is refused, naming
/// its stream, and so is a set of files that gives no row past the rows the
/// predictions conditioned on.
#[test]
fn an_outcome_file_that_answers_nothing_is_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let base = ["compare", "@fit", "@other", "--draws", "4", "--particles", "20", "--replicates", "1"];
    let out = run(cwd.path(), &root, &[&base[..], &["--data", "kases=daily_cases.tsv"]].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("--data kases=…: no compared prediction binds a stream or stream source `kases`"), "{err}");
    assert!(err.contains("`daily_cases`"), "{err}");
    assert!(score_folders(&root).is_empty() && predictions(&root).is_empty(), "nothing is computed");

    let daily = std::fs::read_to_string(cwd.path().join("daily_cases.tsv")).unwrap();
    let training: String = daily.lines().enumerate()
        .filter(|(i, l)| *i == 0 || l.split('\t').next().unwrap().parse::<f64>().unwrap() <= 24.0)
        .map(|(_, l)| format!("{l}\n")).collect();
    std::fs::write(cwd.path().join("training.tsv"), training).unwrap();
    let out = run(cwd.path(), &root, &[&base[..], &["--data", "daily_cases=training.tsv"]].concat());
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("the outcome files give no one_step row past the rows its prediction conditioned on")
        && err.contains("--in-sample"), "{err}");
}

/// A one-step comparison of a model whose recovery rate cannot be evaluated
/// at one state, so some particles fail, against the fixture's model:
/// compare differences the joint log scores, so the failing model's elpd is
/// the sum of its score's joint `log_score`, and it reports for each model
/// how many compared rows had a failure and the smallest surviving mass.
#[test]
fn compare_differences_the_joint_score_and_reports_the_rows_with_failures() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let model = std::fs::read_to_string(cwd.path().join("model.camdl")).unwrap();
    let plain = model
        .replace("recovery  : I --> R  @ gamma * I", "recovery  : I --> R  @ gamma * I * (R - 12 'count) / (R - 12 'count)");
    assert!(plain.contains("(R - 12 'count)"), "the fixture model moved");
    std::fs::write(cwd.path().join("plain.camdl"), plain).unwrap();
    let data = ["--data", "daily_cases=daily_cases.tsv"];
    for (file, label) in [("plain.camdl", "plain"), ("model.camdl", "base")] {
        ok(
            &predict_in(cwd.path(), &root, &[
                &["predict", file, "--params", "point.toml"][..], &data,
                &["--condition", "filter", "--n-draws", "1", "--particles", "200", "--seed", "7", "--label", label],
            ]
            .concat()),
            "predict",
        );
    }
    let line = [&["compare", "@plain", "@base"][..], &data, &["--replicates", "1"]].concat();
    let out = run(cwd.path(), &root, &[&line[..], &["--format", "json"]].concat());
    ok(&out, "compare");
    let rows = compared(&out);
    let plain_score = score_folders(&root)
        .into_iter()
        .find(|s| std::fs::read_to_string(s.join("score.json")).unwrap().contains("\"rows_with_failure\": 3"))
        .expect("the failing model's score");
    let scored = tsv_rows(&std::fs::read_to_string(plain_score.join("scored_rows.tsv")).unwrap());
    let failed: Vec<f64> =
        scored.iter().map(|r| r["surviving_mass"].parse::<f64>().unwrap()).filter(|s| *s < 1.0).collect();
    assert_eq!(failed.len(), 3, "the fixture's failing rows");
    let (_, joint) = joint_sum(&plain_score, "unknown");
    let elpd = rows["@plain"]["elpd"].as_f64().unwrap();
    assert!((elpd - joint).abs() <= 1e-9 * joint.abs(), "elpd {elpd} vs the joint log scores' sum {joint}");
    let given: f64 = scored.iter().map(|r| r["log_score_given_survival"].parse::<f64>().unwrap()).sum();
    assert!(given > elpd + 0.1, "the score given survival is not what compare differences: {given} vs {elpd}");
    assert_eq!(rows["@plain"]["rows_with_failure"], 3);
    assert_eq!(rows["@plain"]["min_surviving_mass"].as_f64(), Some(failed.iter().copied().fold(1.0, f64::min)));
    assert_eq!(rows["@base"]["rows_with_failure"], 0);
    let table = run(cwd.path(), &root, &line);
    let text = String::from_utf8_lossy(&table.stdout);
    assert!(
        text.contains("'@plain': 3 of 63 compared rows had particles whose simulation step failed"),
        "{text}"
    );
    assert_eq!(text.matches("compared rows had particles whose simulation step failed").count(), 1, "{text}");
}

/// Two forecasts of one reach from different origins, the end of `@fit`'s
/// training rows (day 24) and day 25, are refused, naming the origins once
/// although each of the three leads is its own table.
#[test]
fn forecasts_from_different_origins_are_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let later: &[&str] = &["--origin", "25", "--data", "daily_cases=daily_cases.tsv"];
    for (fit, origin, label) in [("@fit", &[][..], "end"), ("@other", later, "later")] {
        let line = ["predict", fit, "--horizon", "3 days", "--stream", "daily_cases", "--n-draws", "3", "--particles", "20", "--label", label];
        ok(&predict_in(cwd.path(), &root, &[&line[..], origin].concat()), "predict");
        ok(&run(cwd.path(), &root, &[&["score", &format!("@{label}")][..], DATA].concat()), "score");
    }
    let out = run(cwd.path(), &root, &["compare", "@end", "@later"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(
        err.contains("the compared forecasts are issued from different origins (origin): '@end' t = 24; '@later' t = 25"),
        "{err}"
    );
    assert_eq!(err.matches("issued from different origins").count(), 1, "{err}");
}

/// `camdl show` of a forecast lists the scores stored inside it, each by its
/// folder, label and the streams whose outcomes it scored, in the text and
/// in the JSON.
#[test]
fn show_of_a_forecast_lists_its_scores() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    ok(&predict_in(cwd.path(), &root, &[
        "predict", "@fit", "--horizon", "3 days", "--stream", "daily_cases", "--n-draws", "3", "--particles", "20",
        "--label", "fc",
    ]), "predict");
    let out = run(cwd.path(), &root, &["show", "@fc"]);
    ok(&out, "show before a score");
    assert!(!String::from_utf8_lossy(&out.stdout).contains("scores"), "{}", String::from_utf8_lossy(&out.stdout));
    ok(&run(cwd.path(), &root, &[&["score", "@fc", "--label", "sc"][..], DATA].concat()), "score");
    let folder = score_folders(&root).pop().expect("a score");
    let dir = folder.file_name().unwrap().to_string_lossy().into_owned();

    let out = run(cwd.path(), &root, &["show", "@fc"]);
    ok(&out, "show");
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().skip_while(|l| l.trim() != "scores").nth(1).unwrap_or_else(|| panic!("a scores field:\n{text}"));
    assert!(line.contains(&format!("scores/{dir}/ @sc")) && line.contains("outcomes of ") && line.contains("daily_cases"), "{text}");

    let out = run(cwd.path(), &root, &["show", "@fc", "--format", "json"]);
    ok(&out, "show --format json");
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let scores = v["scores"].as_array().unwrap_or_else(|| panic!("{v:#}"));
    assert_eq!(scores.len(), 1, "{v:#}");
    assert_eq!(scores[0]["label"], "sc", "{v:#}");
    assert!(scores[0]["path"].as_str().unwrap().ends_with(&dir), "{v:#}");
}

/// An outcome file given with `--data` that holds only the rows after the
/// ones the prediction conditioned on is refused as such, naming
/// `--data-held-out` as the flag that takes it, rather than as a file whose
/// first row differs from the prediction's.
#[test]
fn a_held_out_only_file_given_with_data_names_data_held_out() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    write_held_out_files(cwd.path());
    ok(&predict_in(cwd.path(), &root, &[
        &["predict", "@fit", "--condition", "filter", "--n-draws", "4", "--particles", "20", "--label", "p"][..], DATA,
    ].concat()), "predict");
    let out = run(cwd.path(), &root, &["score", "@p", "--data", "daily_cases=held_daily_cases.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("holds none of the") && err.contains("(through time 24): its first row is at time 25"), "{err}");
    assert!(err.contains("--data-held-out daily_cases=held_daily_cases.tsv"), "{err}");
    assert!(score_folders(&root).is_empty(), "nothing is stored");
}

/// A replicate's prediction that fails is named in the error by its place
/// among the replicates and its seed, the first's plus its place less one.
/// A filter of a few particles loses them at some seeds and not others, so
/// some compare at `--replicates 3` reaches a replicate that fails.
#[test]
fn a_failed_replicate_is_named_with_its_seed() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let (seed, err) = ["3", "4", "5"]
        .into_iter()
        .flat_map(|particles| (1..=10u64).map(move |seed| (particles, seed)))
        .find_map(|(particles, seed)| {
            let seed_text = seed.to_string();
            let out = run(cwd.path(), &root, &[
                "compare", "@fit", "@other", "--in-sample", "--condition", "filter", "--draws", "1", "--particles",
                particles, "--replicates", "3", "--seed", &seed_text,
            ]);
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            (!out.status.success() && err.contains(" of 3, the prediction at seed ")).then_some((seed, err))
        })
        .expect("a compare whose later replicate fails");
    let key = " of 3, the prediction at seed ";
    let at = err.find(key).unwrap();
    let place: u64 = err[..at].rsplit("replicate ").next().unwrap().parse().unwrap_or_else(|e| panic!("{e}: {err}"));
    let failed: u64 = err[at + key.len()..].split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
    assert!(err.contains("error loading the scores of '@"), "the input is named: {err}");
    assert!((2..=3).contains(&place), "a later replicate: {err}");
    assert_eq!(failed, seed + place - 1, "{err}");
}
