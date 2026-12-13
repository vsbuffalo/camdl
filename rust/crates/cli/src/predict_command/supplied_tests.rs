//! Rows supplied to a prediction from a stored fit with `--data` and
//! `--data-held-out`, checked by running the release binary on `@fit`: which
//! rows enter the prediction's identity, the refusals of rows the prediction
//! cannot condition on, the address key, and the identity a stored
//! prediction is posed again with.
//!
//! `@fit` trains on the rows ending at or before day 24: daily cases through
//! day 24, weekly cases through day 21 (weeks 1 to 3) and the survey through
//! day 21. `weekly_cases.tsv` holds weeks 1 to 9, the last ending at day 63,
//! the end of the run.

use super::*;

/// The one-step prediction of `@fit` the tests vary.
const ONE_STEP: &[&str] = &["predict", "@fit", "--condition", "filter", "--n-draws", "4", "--particles", "20"];

/// `ONE_STEP` followed by `extra`.
fn one_step(extra: &[&'static str]) -> Vec<&'static str> {
    [ONE_STEP, extra].concat()
}

/// The weekly cases with week `week`'s count replaced by `count`.
fn weekly_with(week: u32, count: &str) -> String {
    let weekly = std::fs::read_to_string(Path::new(FORECAST).join("weekly_cases.tsv")).unwrap();
    weekly
        .lines()
        .map(|l| match l.split_once('\t') {
            Some((t, _)) if t == (7 * week).to_string() => format!("{t}\t{count}\n"),
            _ => format!("{l}\n"),
        })
        .collect()
}

/// The weekly cases after the training rows alone, weeks 4 to 9.
fn weekly_held_out() -> String {
    let weekly = std::fs::read_to_string(Path::new(FORECAST).join("weekly_cases.tsv")).unwrap();
    weekly
        .lines()
        .enumerate()
        .filter(|(i, l)| *i == 0 || l.split_once('\t').is_some_and(|(t, _)| t.parse::<u32>().unwrap() > 21))
        .map(|(_, l)| format!("{l}\n"))
        .collect()
}

/// The folder of the prediction `camdl predict` reports writing or reusing.
fn folder_of(stderr: &str) -> PathBuf {
    for line in stderr.lines() {
        if let Some(rest) = line.strip_prefix("predict: reused the stored prediction ") {
            return PathBuf::from(rest.trim());
        }
        if let Some(rest) = line.strip_prefix("wrote ") {
            let path = Path::new(rest.trim());
            if let Some(dir) = path.ancestors().find(|a| a.join("identity.json").is_file()) {
                return dir.to_path_buf();
            }
        }
    }
    panic!("no prediction folder is named in:\n{stderr}")
}

/// The run id and folder of the prediction `line` makes in `cwd`, after
/// `files` are written there.
fn predicted(cwd: &Path, root: &Path, line: &[&str], files: &[(&str, String)]) -> (String, PathBuf) {
    for (name, text) in files {
        std::fs::write(cwd.join(name), text).unwrap();
    }
    let out = predict_in(cwd, root, line);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{line:?}:\n{err}");
    let folder = folder_of(&err);
    let id: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("identity.json")).unwrap()).unwrap();
    (id["run_id"].as_str().unwrap().to_string(), folder)
}

/// The stderr of `line`, which must fail.
fn refused(cwd: &Path, root: &Path, line: &[&str], files: &[(&str, String)]) -> String {
    for (name, text) in files {
        std::fs::write(cwd.join(name), text).unwrap();
    }
    let out = predict_in(cwd, root, line);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(!out.status.success(), "{line:?} was not refused:\n{err}");
    err
}

/// The address key the prediction's predictive manifest records.
fn address_key(folder: &Path) -> String {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("predictive.json")).unwrap()).unwrap();
    manifest["address_key"].as_str().unwrap_or_else(|| panic!("no address_key in {manifest:#}")).to_string()
}

/// The weekly rows after the training rows, weeks 4 to 9, bound to a one-step
/// prediction: weeks 4 to 8 are assimilated before the prediction of week 9,
/// which ends at the last stop and is assimilated before none. Changing week
/// 9's value leaves the run id unchanged; changing week 4's changes it and
/// the address key. The held-out rows alone, given by `--data-held-out`, give
/// the run id of the whole file. Week 9 is recorded in `target_rows/` with its
/// dates and no value.
#[test]
fn only_the_rows_a_one_step_prediction_assimilates_enter_its_identity() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let (none, none_folder) = predicted(cwd.path(), &root, ONE_STEP, &[]);
    let none_weights = draw_weights(&none_folder);
    assert_eq!(
        (&none_weights["updated_after_training"], &none_weights["origins"], &none_weights["file"]),
        (&serde_json::json!(false), &serde_json::json!([]), &serde_json::Value::Null),
        "no row after the training rows conditions a prediction: {none_weights:#}"
    );
    let (base, base_folder) =
        predicted(cwd.path(), &root, &one_step(&["--data", "weekly_cases=weekly.tsv"]), &[("weekly.tsv", weekly_with(9, "0"))]);
    assert_ne!(base, none, "the supplied rows enter the identity");
    let id: serde_json::Value = serde_json::from_slice(&std::fs::read(base_folder.join("identity.json")).unwrap()).unwrap();
    let identity = &id["identity"];
    assert_eq!(identity["conditioning"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()), Some(vec!["weekly_cases".to_string()]), "{id:#}");
    assert_eq!(identity["target_rows"].as_object().map(|o| o.keys().cloned().collect::<Vec<_>>()), Some(vec!["weekly_cases".to_string()]), "{id:#}");
    assert_eq!(
        std::fs::read_to_string(base_folder.join("target_rows/weekly_cases.tsv")).unwrap(),
        "position\tlabel\tmeasures\tstart\tend\n8\t63\tperiod\t56\t63\n",
        "week 9, its value left out"
    );

    let (last, _) =
        predicted(cwd.path(), &root, &one_step(&["--data", "weekly_cases=weekly.tsv"]), &[("weekly.tsv", weekly_with(9, "999"))]);
    assert_eq!(last, base, "the value of a row assimilated before no prediction is not in the identity");
    let (first, first_folder) =
        predicted(cwd.path(), &root, &one_step(&["--data", "weekly_cases=weekly.tsv"]), &[("weekly.tsv", {
            let mut w = weekly_with(9, "0");
            w = w.replace("\n28\t127\n", "\n28\t128\n");
            w
        })]);
    assert_ne!(first, base, "the value of a row assimilated before a prediction is");
    assert_ne!(address_key(&first_folder), address_key(&base_folder), "and so is the address key");

    let (held, _) = predicted(
        cwd.path(),
        &root,
        &one_step(&["--data-held-out", "weekly_cases=held.tsv"]),
        &[("held.tsv", weekly_held_out())],
    );
    let (whole, _) = predicted(cwd.path(), &root, &one_step(&["--data", "weekly_cases=weekly_cases.tsv"]), &[]);
    assert_eq!(held, whole, "the held-out rows alone give the identity of the whole file");
}

/// A forecast from the end of the training rows reads a supplied file only
/// through its origin, which is the training rows: its identity is the one
/// it has without the file. A free-forward prediction assimilates no row and
/// predicts every supplied one, so they enter its identity as target rows.
#[test]
fn rows_a_prediction_reads_only_through_its_training_rows_change_nothing() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let forecast = ["predict", "@fit", "--horizon", "2 weeks", "--stream", "daily_cases", "--n-draws", "4", "--particles", "20"];
    let (plain, _) = predicted(cwd.path(), &root, &forecast, &[]);
    let (given, _) = predicted(cwd.path(), &root, &[&forecast[..], &["--data", "weekly_cases=weekly_cases.tsv"]].concat(), &[]);
    assert_eq!(given, plain, "a forecast from the training end");

    let free = ["predict", "@fit", "--condition", "none", "--n-draws", "4"];
    let (plain, _) = predicted(cwd.path(), &root, &free, &[]);
    let (given, folder) = predicted(cwd.path(), &root, &[&free[..], &["--data", "weekly_cases=weekly_cases.tsv"]].concat(), &[]);
    assert_ne!(given, plain, "a free-forward prediction's target rows");
    let id: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("identity.json")).unwrap()).unwrap();
    assert_eq!(id["identity"]["conditioning"], serde_json::json!({}), "{id:#}");
    let record = std::fs::read_to_string(folder.join("target_rows/weekly_cases.tsv")).unwrap();
    assert_eq!(record.lines().count(), 7, "weeks 4 to 9 under a header:\n{record}");
}

/// Each refusal of a supplied row reaches the user with its message: rows
/// that do not begin with the training rows; a survey row ending at day 23,
/// after the survey's training rows and at or before the training extent,
/// day 24, the end of the daily training rows; a row ending after the run;
/// one stream given by both flags; `--data PATH` without a stream; and
/// `--data-held-out` on a fixed point.
#[test]
fn a_supplied_row_the_prediction_cannot_condition_on_is_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let err = refused(cwd.path(), &root, &one_step(&["--data", "weekly_cases=w.tsv"]), &[("w.tsv", weekly_with(2, "90"))]);
    assert!(err.contains("row 2 of 'weekly_cases' (time 14) has value 90 in the rows given and value 89"), "{err}");

    let survey = std::fs::read_to_string(Path::new(FORECAST).join("survey.tsv")).unwrap();
    let interleaved: String = survey.lines().take(4).map(|l| format!("{l}\n")).collect::<String>() + "23\t3\t40\n";
    let err = refused(cwd.path(), &root, &one_step(&["--data", "survey=s.tsv"]), &[("s.tsv", interleaved)]);
    assert!(err.contains("row 4 of 'survey' (time 23) ends at t = 23, at or before the training extent, t = 24"), "{err}");
    assert!(err.contains("'daily_cases' (training rows to t = 24)"), "{err}");

    let late = std::fs::read_to_string(Path::new(FORECAST).join("weekly_cases.tsv")).unwrap() + "70\t0\n";
    let err = refused(cwd.path(), &root, &one_step(&["--data", "weekly_cases=w.tsv"]), &[("w.tsv", late)]);
    assert!(err.contains("row 10 of 'weekly_cases' (time 70) ends at t = 70, after the end of the run, t = 63"), "{err}");

    let err = refused(
        cwd.path(),
        &root,
        &one_step(&["--data", "weekly_cases=weekly_cases.tsv", "--data-held-out", "weekly_cases=held.tsv"]),
        &[("held.tsv", weekly_held_out())],
    );
    assert!(err.contains("--data and --data-held-out both give the rows of stream `weekly_cases`"), "{err}");

    let err = refused(cwd.path(), &root, &one_step(&["--data", "weekly_cases.tsv"]), &[]);
    assert!(err.contains("a prediction from a stored fit takes --data STREAM=FILE"), "{err}");

    let err = refused(cwd.path(), &root, &[FIXED, &["--data-held-out", "daily_cases=daily_cases_held_out.tsv"]].concat(), &[]);
    assert!(err.contains("--data-held-out") && err.contains("is a model file"), "{err}");
}

/// A prediction given supplied rows is posed again from its identity with
/// them: `camdl score` computes it again, requires the stored run id and
/// every stored file, `target_rows/` included, and scores it.
#[test]
fn a_prediction_is_posed_again_with_its_supplied_rows() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    predicted(cwd.path(), &root, &one_step(&["--data", "weekly_cases=weekly_cases.tsv", "--label", "given"]), &[]);
    let args: Vec<String> = ["score", "@given", "--data", "weekly_cases=weekly_cases.tsv"].map(String::from).into();
    let out = camdl(cwd.path(), &root, &args, &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

/// Every result file of the prediction in `folder`, by its path there.
fn result_files(folder: &Path) -> BTreeMap<String, Vec<u8>> {
    let run: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("run.json")).unwrap()).unwrap();
    run["files"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, f)| f["role"] == "result")
        .map(|(name, _)| (name.clone(), std::fs::read(folder.join(name)).unwrap()))
        .collect()
}

/// The one-step rows of `weekly_cases` the prediction in `folder` wrote, by
/// the end of the week each predicts: the band cells and the
/// predicted-from columns.
fn weekly_one_step(folder: &Path) -> BTreeMap<String, BTreeMap<String, String>> {
    let text = std::fs::read_to_string(folder.join("predictive/weekly_cases.tsv")).unwrap();
    tsv_rows(&text)
        .into_iter()
        .filter(|r| r["condition"] == "filter" && r["quantity"] == "observation")
        .map(|r| (r["time"].clone(), r))
        .collect()
}

/// What the one-step section of the prediction in `folder` says of its draw
/// weights; `null` when it says nothing.
fn draw_weights(folder: &Path) -> serde_json::Value {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("predictive.json")).unwrap()).unwrap();
    manifest["conditioning_rows"]["filter"]["draw_weights"].clone()
}

/// The band cells of a row.
fn band_of(row: &BTreeMap<String, String>) -> Vec<String> {
    ["q05", "q25", "q50", "q75", "q95"].iter().map(|q| row[*q].clone()).collect()
}

/// With weeks 4 to 9 supplied to a one-step prediction, the filter
/// assimilates weeks 4 to 8 and predicts week 9 without its value. Changing
/// week 4's value leaves week 4's own band identical (it is drawn before
/// week 4 is assimilated, from the same seed) and changes the bands of the
/// weeks after it; changing week 9's value, computed again, changes no file
/// at all. The supplied rows are written as one-step rows with role
/// `held_out`, an origin at the latest row end before them (the end of the
/// week before, or day 24, the last daily row, for week 4) and the lead from
/// it; `observed/` shows the conditioning rows and not week 9.
#[test]
fn a_one_step_prediction_predicts_its_supplied_rows_from_the_rows_before_them() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = one_step(&["--data", "weekly_cases=weekly.tsv"]);
    let (_, base_folder) = predicted(cwd.path(), &root, &line, &[("weekly.tsv", weekly_with(9, "0"))]);
    let base = weekly_one_step(&base_folder);
    for week in 4..=9 {
        let row = &base[&(7 * week).to_string()];
        assert_eq!(row["role"], "held_out", "week {week}: {row:?}");
        // Week 4 is predicted from day 24, the end of the last daily row.
        let (origin, lead) = if week == 4 { ("24".to_string(), "4") } else { ((7 * week - 7).to_string(), "7") };
        assert_eq!((row["origin"].as_str(), row["lead"].as_str()), (origin.as_str(), lead), "week {week}");
    }
    assert_eq!(base["21"]["role"], "trained");
    let observed = std::fs::read_to_string(base_folder.join("observed/weekly_cases.tsv")).unwrap();
    let times: Vec<String> = tsv_rows(&observed).into_iter().map(|r| r["time"].clone()).collect();
    assert_eq!(times, ["7", "14", "21", "28", "35", "42", "49", "56"], "the conditioning rows, and not week 9");
    let files = result_files(&base_folder);
    // Weeks 5 to 9 are predicted after week 4, a row with a value after the
    // training rows, and under the default policy the draws are reweighted
    // by the rows before each: one origin per week from week 5 on.
    let weights = draw_weights(&base_folder);
    assert_eq!(weights["parameter_update"], "reweight", "{weights:#}");
    assert_eq!(weights["updated_after_training"], true, "{weights:#}");
    assert_eq!(weights["file"], "weights.tsv", "{weights:#}");
    assert_eq!(weights["origins"].as_array().unwrap().len(), 5, "{weights:#}");

    let (_, changed_folder) = predicted(cwd.path(), &root, &line, &[("weekly.tsv", weekly_with(9, "0").replace("\n28\t127\n", "\n28\t140\n"))]);
    let changed = weekly_one_step(&changed_folder);
    assert_eq!(band_of(&changed["28"]), band_of(&base["28"]), "week 4's own band is drawn before week 4 is assimilated");
    assert!(
        (5..=9).any(|w| band_of(&changed[&(7 * w).to_string()]) != band_of(&base[&(7 * w).to_string()])),
        "a conditioning row's value moves the bands after it"
    );

    // The target's value is not read: computed again with week 9 changed,
    // every file is the one stored.
    std::fs::write(cwd.path().join("weekly.tsv"), weekly_with(9, "999")).unwrap();
    let (_, again) = predicted(cwd.path(), &root, &[&line[..], &["--force"]].concat(), &[]);
    assert_eq!(result_files(&again), files, "a target row's value changes no file");
}

/// The default prediction given supplied rows writes the rows of both its
/// requests, told apart by `condition`: the supplied weeks are predicted
/// free-forward and one-step, each with role `held_out`.
#[test]
fn the_default_prediction_predicts_supplied_rows_under_both_requests() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = ["predict", "@fit", "--n-draws", "4", "--particles", "20", "--data", "weekly_cases=weekly_cases.tsv"];
    let (_, folder) = predicted(cwd.path(), &root, &line, &[]);
    let text = std::fs::read_to_string(folder.join("predictive/weekly_cases.tsv")).unwrap();
    let rows = tsv_rows(&text);
    for condition in ["none", "filter"] {
        let held: Vec<&str> = rows
            .iter()
            .filter(|r| r["condition"] == condition && r["quantity"] == "observation" && r["role"] == "held_out")
            .map(|r| r["time"].as_str())
            .collect();
        assert_eq!(held, ["28", "35", "42", "49", "56", "63"], "condition {condition}");
    }
}

/// `camdl score` in `cwd`, as a line of words after `score`.
fn score(cwd: &Path, root: &Path, line: &[&str]) -> Output {
    let args: Vec<String> = std::iter::once("score").chain(line.iter().copied()).map(str::to_string).collect();
    camdl(cwd, root, &args, &[])
}

/// The scored rows of the one score under `root`.
fn scored_rows(root: &Path) -> Vec<BTreeMap<String, String>> {
    let found: Vec<PathBuf> = folders(root)
        .into_iter()
        .filter(|(_, id, _)| id["kind"] == crate::fit_store::Score::KIND)
        .map(|(p, _, _)| p)
        .collect();
    assert_eq!(found.len(), 1, "{found:?}");
    tsv_rows(&std::fs::read_to_string(found[0].join("scored_rows.tsv")).unwrap())
}

/// A score of a one-step prediction given weeks 4 to 9 scores every row the
/// prediction holds, week 9's outcome evaluated and not assimilated, and no
/// row it does not hold: each scored weekly row is a row of the prediction's
/// `predictive/weekly_cases.tsv`. Scored against another value of week 9,
/// only week 9's score moves.
#[test]
fn a_score_evaluates_the_target_rows_and_scores_no_row_the_prediction_does_not_hold() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let (_, folder) =
        predicted(cwd.path(), &root, &one_step(&["--data", "weekly_cases=weekly_cases.tsv", "--label", "os"]), &[]);
    let predicted_times: Vec<String> = weekly_one_step(&folder).into_keys().collect();
    let out = score(cwd.path(), &root, &["@os", "--data", "weekly_cases=weekly_cases.tsv"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let weekly = |rows: Vec<BTreeMap<String, String>>| -> BTreeMap<String, BTreeMap<String, String>> {
        rows.into_iter()
            .filter(|r| r["stream"] == "weekly_cases" && r["quantity"] == "observation")
            .map(|r| (r["t_stop"].clone(), r))
            .collect()
    };
    let first = weekly(scored_rows(&root));
    assert!(first.keys().all(|t| predicted_times.contains(t)), "{:?} against {predicted_times:?}", first.keys());
    assert_eq!(first.keys().count(), 9, "weeks 1 to 9");
    assert_eq!(first["63"]["role"], "held_out");
    assert!(first["63"]["log_score"].parse::<f64>().unwrap().is_finite());

    // Another outcome of week 9, in a store of its own.
    let other = tempfile::tempdir().unwrap();
    let root2 = other.path().join("camdl-store");
    let cwd2 = workdir(&root2);
    predicted(cwd2.path(), &root2, &one_step(&["--data", "weekly_cases=weekly_cases.tsv", "--label", "os"]), &[]);
    std::fs::write(cwd2.path().join("w9.tsv"), weekly_with(9, "3")).unwrap();
    let out = score(cwd2.path(), &root2, &["@os", "--data", "weekly_cases=w9.tsv"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let second = weekly(scored_rows(&root2));
    for (t, row) in &first {
        let same = row["log_score"] == second[t]["log_score"];
        assert_eq!(same, t != "63", "week ending {t}: {} against {}", row["log_score"], second[t]["log_score"]);
    }
}

/// A held-out one-step score of a prediction that holds no held-out rows is
/// refused, naming the `camdl predict` command that makes one; so is a fixed
/// point's, which needs a stored fit. A fixed point's free-forward score of
/// the rows after its cut is unchanged.
#[test]
fn a_held_out_one_step_score_needs_a_prediction_that_holds_the_rows() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    predicted(cwd.path(), &root, &one_step(&["--label", "plain"]), &[]);
    let out = score(cwd.path(), &root, &["@plain", "--data", "weekly_cases=weekly_cases.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    assert!(err.contains("camdl predict RUN --condition filter --data weekly_cases=FILE"), "{err}");

    let point = [
        "predict", "model.camdl", "--params", "point.toml", "--data", "daily_cases=daily_cases.tsv", "--n-draws", "2",
        "--particles", "20", "--holdout-after", "20",
    ];
    predicted(cwd.path(), &root, &[&point[..], &["--condition", "filter", "--label", "pt"]].concat(), &[]);
    let out = score(cwd.path(), &root, &["@pt", "--data", "daily_cases=daily_cases.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    assert!(err.contains("One-step predictions past the training rows need a stored fit"), "{err}");

    predicted(cwd.path(), &root, &[&point[..8], &point[10..], &["--condition", "none", "--label", "ff"]].concat(), &[]);
    let out = score(cwd.path(), &root, &["@ff", "--data", "daily_cases=daily_cases.tsv"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

/// A stored prediction whose target-row record was edited is not the
/// prediction its identity names, and its score is refused.
#[test]
fn a_score_of_a_prediction_with_an_edited_target_record_is_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let (_, folder) =
        predicted(cwd.path(), &root, &one_step(&["--data", "weekly_cases=weekly_cases.tsv", "--label", "os"]), &[]);
    let record = folder.join("target_rows/weekly_cases.tsv");
    let text = std::fs::read_to_string(&record).unwrap();
    std::fs::write(&record, text.replace("\t56\t63", "\t57\t63")).unwrap();
    let out = score(cwd.path(), &root, &["@os", "--data", "weekly_cases=weekly_cases.tsv"]);
    assert!(!out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

/// A forecast of `@fit`'s daily cases a week past `extra`'s origin.
fn later(extra: &[&'static str]) -> Vec<&'static str> {
    let forecast = ["predict", "@fit", "--horizon", "1 weeks", "--stream", "daily_cases", "--n-draws", "4", "--particles", "20"];
    [&forecast[..], extra].concat()
}

/// The daily cases with day `day`'s count replaced by `count`.
fn daily_with(day: u32, count: &str) -> String {
    let daily = std::fs::read_to_string(Path::new(FORECAST).join("daily_cases.tsv")).unwrap();
    daily
        .lines()
        .map(|l| match l.split_once('\t') {
            Some((t, _)) if t == day.to_string() => format!("{t}\t{count}\n"),
            _ => format!("{l}\n"),
        })
        .collect()
}

/// The daily cases after the training rows alone, days 25 to 63.
fn daily_held_out() -> String {
    let daily = std::fs::read_to_string(Path::new(FORECAST).join("daily_cases.tsv")).unwrap();
    daily
        .lines()
        .enumerate()
        .filter(|(i, l)| *i == 0 || l.split_once('\t').is_some_and(|(t, _)| t.parse::<u32>().unwrap() > 24))
        .map(|(_, l)| format!("{l}\n"))
        .collect()
}

/// A forecast from day 30, after `@fit`'s training rows (through day 24),
/// given the daily cases: the filter runs through days 25 to 30 and reads no
/// row after them. Changing day 35's count leaves the run id unchanged and,
/// computed again, every file; changing day 27's changes the run id and the
/// forecast. Its targets are the days after 30, with leads from 30, and its
/// manifest records the origin and the conditioning rows through it, and says
/// the parameters were not updated by them. The held-out rows alone, given by
/// `--data-held-out`, give the run id of the whole file.
#[test]
fn a_forecast_from_a_later_origin_conditions_on_the_rows_through_it_and_reads_none_after() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let line = later(&["--origin", "30", "--data", "daily_cases=daily.tsv"]);
    let (base, folder) = predicted(cwd.path(), &root, &line, &[("daily.tsv", daily_with(35, "0"))]);
    let files = result_files(&folder);
    let manifest: serde_json::Value = serde_json::from_slice(&files["forecast.json"]).unwrap();
    assert_eq!(manifest["origin"]["t"], 30.0, "{manifest:#}");
    assert_eq!(manifest["conditioning_rows"]["through"]["t"], 30.0, "{manifest:#}");
    let daily = manifest["conditioning_rows"]["streams"].as_array().unwrap().iter().find(|s| s["stream"] == "daily_cases").unwrap();
    assert_eq!(daily["rows"], 30, "days 1 to 30");
    // Days 25 to 30 lie after the training rows: under the default policy
    // they weight the draws at the origin.
    let w = &manifest["conditioning_rows"]["draw_weights"];
    assert_eq!((&w["parameter_update"], &w["updated_after_training"], &w["file"]), (&"reweight".into(), &true.into(), &"weights.tsv".into()), "{w:#}");
    assert_eq!(w["origins"].as_array().unwrap().iter().map(|o| o["origin"].clone()).collect::<Vec<_>>(), [serde_json::json!(30.0)], "{w:#}");
    assert!(files.contains_key("weights.tsv"));
    let table = tsv_rows(std::str::from_utf8(&files["forecast/daily_cases.tsv"]).unwrap());
    let ends: Vec<&str> = table.iter().map(|r| r["t_stop"].as_str()).collect();
    assert_eq!(ends, ["31", "32", "33", "34", "35", "36", "37"]);
    assert_eq!((table[0]["lead"].as_str(), table[0]["periods_ahead"].as_str()), ("1", "1"));

    let (after, _) = predicted(cwd.path(), &root, &line, &[("daily.tsv", daily_with(35, "99"))]);
    assert_eq!(after, base, "a row after the origin is not in the identity");
    let (_, again) = predicted(cwd.path(), &root, &[&line[..], &["--force"]].concat(), &[]);
    assert_eq!(result_files(&again), files, "a row after the origin changes no file");

    let (between, between_folder) = predicted(cwd.path(), &root, &line, &[("daily.tsv", daily_with(27, "40"))]);
    assert_ne!(between, base, "a row between the training end and the origin is in the identity");
    assert_ne!(
        result_files(&between_folder)["forecast/daily_cases.tsv"],
        files["forecast/daily_cases.tsv"],
        "and it moves the forecast"
    );

    let (held, _) = predicted(
        cwd.path(),
        &root,
        &later(&["--origin", "30", "--data-held-out", "daily_cases=held.tsv"]),
        &[("held.tsv", daily_held_out())],
    );
    let (whole, _) = predicted(cwd.path(), &root, &later(&["--origin", "30", "--data", "daily_cases=daily_cases.tsv"]), &[]);
    assert_eq!(held, whole, "the held-out rows alone give the identity of the whole file");
}

/// `--origin` at the end of the training rows, day 24, is the forecast from
/// the end of the training rows, with the same run id as the forecast asked
/// for without it, and its draws keep equal weights.
#[test]
fn an_origin_at_the_training_end_is_the_forecast_from_it() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let (plain, folder) = predicted(cwd.path(), &root, &later(&[]), &[]);
    let (at_end, _) = predicted(cwd.path(), &root, &later(&["--origin", "24"]), &[]);
    let (given, _) = predicted(cwd.path(), &root, &later(&["--origin", "24", "--data", "daily_cases=daily_cases.tsv"]), &[]);
    assert_eq!((at_end.as_str(), given.as_str()), (plain.as_str(), plain.as_str()));
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("forecast.json")).unwrap()).unwrap();
    let w = &manifest["conditioning_rows"]["draw_weights"];
    assert_eq!((&w["updated_after_training"], &w["origins"], &w["file"]), (&false.into(), &serde_json::json!([]), &serde_json::Value::Null), "{w:#}");
    assert!(!folder.join("weights.tsv").exists());
}

/// Each refusal of `--origin` reaches the user with its message: without
/// `--horizon`; before the end of the training rows (on a fit or a fixed point
/// with `--holdout-after`); at no row's end; after the last row given; and
/// rows that do not begin with the training rows. Nothing is stored.
#[test]
fn an_origin_the_forecast_cannot_be_made_from_is_refused() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    let err = refused(cwd.path(), &root, &[ONE_STEP, &["--origin", "30"]].concat(), &[]);
    assert!(err.contains("--origin \"30\" moves a forecast's origin, and no forecast is asked for"), "{err}");

    let err = refused(cwd.path(), &root, &later(&["--origin", "20", "--data", "daily_cases=daily_cases.tsv"]), &[]);
    assert!(err.contains("--origin t = 20 is before the end of the fit's training rows, t = 24"), "{err}");

    let err = refused(cwd.path(), &root, &later(&["--origin", "30.5", "--data", "daily_cases=daily_cases.tsv"]), &[]);
    assert!(
        err.contains("--origin t = 30.5 is not a time at which a row of the data the forecast is given ends")
            && err.contains("on either side are t = 30 and t = 31"),
        "{err}"
    );

    let err = refused(cwd.path(), &root, &later(&["--origin", "30"]), &[]);
    assert!(err.contains("--origin t = 30 is after the end of the last row of the data the forecast is given, t = 24"), "{err}");

    let err = refused(cwd.path(), &root, &later(&["--origin", "30", "--data", "daily_cases=d.tsv"]), &[("d.tsv", daily_with(3, "50"))]);
    assert!(err.contains("row 3 of 'daily_cases' (time 3) has value 50 in the rows given and value 6"), "{err}");

    // Fixed-point `--origin` refusals mirror stored-fit refusals.
    let err = refused(cwd.path(), &root, &[&FIXED[..6], &["--n-draws", "4", "--origin", "30"]].concat(), &[]);
    assert!(err.contains("--origin \"30\" moves a forecast's origin, and no forecast is asked for"), "{err}");

    let err = refused(cwd.path(), &root, &[&FIXED[..6], &["--n-draws", "4", "--horizon", "1 weeks", "--origin", "30.5"]].concat(), &[]);
    assert!(
        err.contains("--origin t = 30.5 is not a time at which a row of the data the forecast is given ends")
            && err.contains("on either side are t = 30 and t = 31"),
        "{err}"
    );

    let err = refused(cwd.path(), &root, &[&FIXED[..6], &["--n-draws", "4", "--horizon", "1 weeks", "--origin", "100"]].concat(), &[]);
    assert!(err.contains("--origin t = 100 is after the end of the last row of the data the forecast is given, t = 63"), "{err}");

    let err = refused(
        cwd.path(),
        &root,
        &[&FIXED[..6], &["--n-draws", "4", "--horizon", "1 weeks", "--holdout-after", "30", "--origin", "20"]].concat(),
        &[],
    );
    assert!(err.contains("--origin t = 20 is before the end of the fit's training rows, t = 30"), "{err}");
    assert!(predictions(&root).is_empty(), "nothing is stored");
}

/// Fixed-point `predict` accepts `--origin` (with or without `--holdout-after`),
/// `score --from-manifest` resolves the prediction directly from its output
/// manifest, and `score -o DIR` creates `DIR` when its parent exists.
#[test]
fn fixed_point_origin_score_from_manifest_and_export_dir() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);

    // 1. Fixed point with `--origin 30 --horizon '1 weeks'` (no `--holdout-after`).
    let pred_manifest = cwd.path().join("pred.json");
    let (_, folder) = predicted(
        cwd.path(),
        &root,
        &[
            &FIXED[..6],
            &[
                "--n-draws", "4", "--particles", "20", "--horizon", "1 weeks", "--origin", "30",
                "--manifest", pred_manifest.to_str().unwrap(),
            ],
        ]
        .concat(),
        &[],
    );
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("forecast.json")).unwrap()).unwrap();
    assert_eq!(manifest["origin"]["t"], serde_json::json!(30.0), "{manifest:#}");
    assert_eq!(manifest["training_extent"], serde_json::json!("unknown"), "{manifest:#}");
    assert_eq!(manifest["conditioning_rows"]["through"]["t"], serde_json::json!(30.0), "{manifest:#}");

    // 2. `score --from-manifest pred.json -o exported_score` creates `exported_score`
    //    when its parent exists, and scores days 31..=37 from origin 30.
    let export_dir = cwd.path().join("exported_score");
    assert!(!export_dir.exists());
    let out = score(
        cwd.path(),
        &root,
        &[
            "--from-manifest", pred_manifest.to_str().unwrap(),
            "--data", "daily_cases=daily_cases.tsv",
            "-o", export_dir.to_str().unwrap(),
        ],
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(export_dir.join("scored_targets.tsv").is_file(), "score -o must create DIR and write files");
    assert!(export_dir.join("joint_summary_targets.tsv").is_file());
    let rows = tsv_rows(&std::fs::read_to_string(export_dir.join("scored_targets.tsv")).unwrap());
    assert_eq!(rows.len(), 7, "days 31 to 37: {rows:?}");
    assert!(rows.iter().all(|r| r["origin"] == "30" && r["stream"] == "daily_cases"), "{rows:?}");
    assert_eq!(rows[0]["lead"], "1");

    // Missing parent of `-o DIR` is still refused before scoring.
    let missing_parent = cwd.path().join("no_such_parent").join("exported");
    let out = score(
        cwd.path(),
        &root,
        &[
            "--from-manifest", pred_manifest.to_str().unwrap(),
            "--data", "daily_cases=daily_cases.tsv",
            "-o", missing_parent.to_str().unwrap(),
        ],
    );
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("does not exist"));

    // 3. Fixed point with `--origin 63` at the last row of `daily_cases.tsv` (no rows after).
    let (_, last_folder) = predicted(
        cwd.path(),
        &root,
        &[&FIXED[..6], &["--n-draws", "4", "--particles", "20", "--horizon", "1 weeks", "--origin", "63"]].concat(),
        &[],
    );
    let last_m: serde_json::Value = serde_json::from_slice(&std::fs::read(last_folder.join("forecast.json")).unwrap()).unwrap();
    assert_eq!(last_m["origin"]["t"], serde_json::json!(63.0), "{last_m:#}");
    assert_eq!(last_m["training_extent"], serde_json::json!("unknown"), "{last_m:#}");

    // 4. Fixed point with BOTH `--holdout-after 24` AND `--origin 30`: declared training extent,
    //    conditioning through 30, and score recomputes byte-for-byte.
    let both_manifest = cwd.path().join("pred_both.json");
    let (_, both_folder) = predicted(
        cwd.path(),
        &root,
        &[
            &FIXED[..6],
            &[
                "--n-draws", "4", "--particles", "20", "--horizon", "1 weeks",
                "--holdout-after", "24", "--origin", "30",
                "--manifest", both_manifest.to_str().unwrap(),
            ],
        ]
        .concat(),
        &[],
    );
    let both_m: serde_json::Value = serde_json::from_slice(&std::fs::read(both_folder.join("forecast.json")).unwrap()).unwrap();
    assert_eq!(both_m["origin"]["t"], serde_json::json!(30.0), "{both_m:#}");
    assert_eq!(both_m["training_extent"], serde_json::json!("declared"), "{both_m:#}");
    assert_eq!(both_m["conditioning_rows"]["through"]["t"], serde_json::json!(30.0), "{both_m:#}");
    let score_manifest = cwd.path().join("score_out.json");
    let out = score(
        cwd.path(),
        &root,
        &[
            "--from-manifest",
            both_manifest.to_str().unwrap(),
            "--data",
            "daily_cases=daily_cases.tsv",
            "--manifest",
            score_manifest.to_str().unwrap(),
        ],
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");

    // 5. `score --from-manifest` refuses a manifest that lists no prediction
    //    (e.g. a score manifest).
    let out = score(
        cwd.path(),
        &root,
        &["--from-manifest", score_manifest.to_str().unwrap(), "--data", "daily_cases=daily_cases.tsv"],
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(err.contains("lists no prediction result"), "{err}");
}

/// A score of a forecast from day 30 evaluates its targets' outcomes, each
/// with origin 30, and refuses an outcome file whose rows through the origin
/// differ from the rows the forecast conditioned on.
#[test]
fn a_score_of_a_later_origin_forecast_evaluates_its_targets() {
    let fresh = tempfile::tempdir().unwrap();
    let root = fresh.path().join("camdl-store");
    let cwd = workdir(&root);
    predicted(cwd.path(), &root, &later(&["--origin", "30", "--data", "daily_cases=daily_cases.tsv", "--label", "lo"]), &[]);
    std::fs::write(cwd.path().join("d27.tsv"), daily_with(27, "40")).unwrap();
    let out = score(cwd.path(), &root, &["@lo", "--data", "daily_cases=d27.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{err}");
    assert!(err.contains("row 27 of 'daily_cases' (time 27)"), "{err}");

    let out = score(cwd.path(), &root, &["@lo", "--data", "daily_cases=daily_cases.tsv"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    // Days 38 to 63 are past the reach; days 25 to 30, which the forecast
    // conditioned on, are not counted among the rows it does not score.
    assert!(
        err.contains("score: 26 outcome row(s) of 'daily_cases' past the prediction's data are not scored in the forecast"),
        "{err}"
    );
    let found: Vec<PathBuf> = folders(&root)
        .into_iter()
        .filter(|(_, id, _)| id["kind"] == crate::fit_store::Score::KIND)
        .map(|(p, _, _)| p)
        .collect();
    assert_eq!(found.len(), 1, "{found:?}");
    let rows = tsv_rows(&std::fs::read_to_string(found[0].join("scored_targets.tsv")).unwrap());
    assert_eq!(rows.len(), 7, "days 31 to 37");
    assert!(rows.iter().all(|r| r["origin"] == "30" && r["stream"] == "daily_cases"), "{rows:?}");
    assert_eq!(rows[0]["lead"], "1");
}
