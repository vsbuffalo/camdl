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
    let (none, _) = predicted(cwd.path(), &root, ONE_STEP, &[]);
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
