//! gh#585: a fit that declares `holdout_after` trains on the truncated
//! series, and writes the applied training window into its run's
//! `fit.meta.json`. A rerun that hits the cache keeps the recorded window.
//! `camdl compare` refuses to score the held-out rows of a stored fit, and
//! scores its training rows under `--in-sample`.

mod fit_store_support;

use std::path::{Path, PathBuf};
use std::process::Command;

fn binary() -> PathBuf {
    let manifest = env!("CARGO_MANIFEST_DIR");
    Path::new(manifest).join("../../target/release/camdl")
}

fn skip_if_missing_binary() -> PathBuf {
    let bin = binary();
    assert!(
        bin.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test`",
        bin.display()
    );
    bin
}

fn golden_ir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../ocaml/golden/seir_observations.ir.json")
}

fn find_fit_meta(root: &Path) -> Option<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().is_some_and(|n| n == "fit.meta.json") {
                return Some(p);
            }
        }
    }
    None
}

/// `camdl compare` refuses to score the held-out rows of a stored
/// `holdout_after` fit, alone or beside a fit that held nothing out;
/// `--in-sample` scores the training rows; and a fit whose stored
/// `fit.meta.json` was edited is refused as damaged.
#[test]
fn compare_refuses_the_held_out_rows_of_a_stored_fit() {
    let bin = skip_if_missing_binary();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    let write_fit = |name: &str, beta: f64, holdout_line: &str| {
        let sub = dir.join(name);
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("obs.tsv"),
            "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();
        std::fs::write(sub.join("fit.toml"), format!(r#"
store = "../results"

[model]
camdl = "{ir}"

[data]
{holdout_line}
[data.observations]
weekly_cases = "obs.tsv"

[estimate.I0]
bounds = [1, 1000]
start  = 5

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
beta     = {beta}

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 1
particles  = 50
iterations = 1
cooling    = 0.5

# I0 sets only the initial state, so IF2 perturbs it at t = 0 only.
[method.perturbation]
I0 = {{ initial_state = true }}

[config]
dt = 1.0
"#, ir = golden_ir().canonicalize().unwrap().display())).unwrap();
        sub
    };

    let fit_a = write_fit("a", 0.10, "holdout_after = 21.0");
    let fit_b = write_fit("b", 0.15, "holdout_after = 21.0");
    let fit_c = write_fit("c", 0.10, "");

    // The three fits share the store `dir/results`, which `compare` reads.
    let store = dir.join("results");
    let mut run_a = None;
    for (sub, label) in [(&fit_a, "a"), (&fit_b, "b"), (&fit_c, "c")] {
        let before = fit_store_support::runs(&store);
        let out = Command::new(&bin).env_remove("CLICOLOR_FORCE")
            .args(["fit", "run", "fit.toml", "--seed", "1", "--label", label])
            .current_dir(sub)
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .output().expect("spawn camdl");
        assert!(out.status.success(), "fit run in {} failed:\nstderr={}",
            sub.display(), String::from_utf8_lossy(&out.stderr));
        if label == "a" {
            run_a = fit_store_support::runs(&store).into_iter().find(|r| !before.contains(r));
        }
    }
    let run_a = run_a.expect("fit a stored a run");

    let compare = |paths: &[&str], extra: &[&str]| {
        let mut args = vec!["compare"];
        args.extend_from_slice(paths);
        args.extend_from_slice(&["--format", "json", "--particles", "100"]);
        args.extend_from_slice(extra);
        Command::new(&bin).env_remove("CLICOLOR_FORCE")
            .args(&args)
            .current_dir(dir)
            .env("CAMDL_STORE", &store)
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .output().expect("spawn camdl")
    };

    // A stored fit keeps the dates of its held-out rows, not their values,
    // so compare refuses to score them before computing, and says how to
    // compare on the training rows instead.
    for pair in [["@a", "@b"], ["@a", "@c"]] {
        let out = compare(&pair, &[]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{pair:?}: held-out rows must not be scored:\n{stderr}");
        assert_held_out_refusal(&stderr);
    }

    // --in-sample scores each fit on its training rows, t = 7, 14 and 21.
    let out = compare(&["@a", "@b"], &["--in-sample"]);
    assert!(out.status.success(), "--in-sample compare failed:\nstderr={}",
        String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    for row in v["rows"].as_array().unwrap() {
        assert_eq!(row["conditioning"], serde_json::json!("in_sample"));
        assert_eq!(row["t_score"], serde_json::json!(3), "the three training rows: {row}");
    }

    // A fit whose `fit.meta.json` was edited after it ran is damaged, and
    // compare refuses it by its folder and the file that changed.
    let meta_path = run_a.join("fit.meta.json");
    let mut meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
    meta.as_object_mut().unwrap().remove("training_partition");
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    let out = compare(&["@a", "@b"], &["--in-sample"]);
    assert!(!out.status.success(), "an edited fit must be refused");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("names a fit run that did not complete and is not read")
        && stderr.contains("is damaged") && stderr.contains("fit.meta.json"),
        "must name the damaged run and the edited file:\n{stderr}");
}

/// The refusal `compare` gives a stored fit that held rows out, compared
/// with no outcome file: it says the held-out rows' values are not stored,
/// how to give them, and the in-sample alternative.
fn assert_held_out_refusal(stderr: &str) {
    assert!(stderr.contains("the held-out rows lie past") && stderr.contains("--data STREAM=FILE")
        && stderr.contains("--data-held-out") && stderr.contains("--in-sample"),
        "the refusal says rows were held out, how to give their outcomes, and the \
         in-sample alternative:\n{stderr}");
}

/// gh#585: `pfilter --score-from TIME` assimilates the full
/// series but scores the trace only at t > TIME, recording the boundary
/// (`score_from`, and `t0` as its index twin). The total log-likelihood is
/// unchanged — only the trace is windowed.
#[test]
fn pfilter_score_from_windows_the_trace_not_the_likelihood() {
    let bin = skip_if_missing_binary();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    std::fs::write(dir.join("obs.tsv"),
        "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();
    std::fs::write(dir.join("theta.toml"),
        "sigma = 0.25\ngamma = 0.3\nrho = 0.5\nk = 10.0\np_detect = 0.5\n\
         N0 = 1000\nbeta = 0.1\nI0 = 5\n").unwrap();

    let run = |extra: &[&str], stem: &str| {
        let mut args = vec![
            "pfilter",
            golden_path(),
            "--data", "weekly_cases=obs.tsv",
            "--params", "theta.toml",
            "--particles", "200",
            "--dt", "1",
            "--seed", "1",
            "--save-prequential", stem,
        ];
        args.extend_from_slice(extra);
        Command::new(&bin).env_remove("CLICOLOR_FORCE")
            .args(&args)
            .current_dir(dir)
            .env("CAMDL_STORE", dir.join("store"))
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .output()
            .expect("spawn camdl")
    };

    let full = run(&[], "full");
    assert!(full.status.success(), "plain pfilter failed:\nstderr={}",
        String::from_utf8_lossy(&full.stderr));
    let windowed = run(&["--score-from", "21"], "tail");
    assert!(windowed.status.success(), "--score-from pfilter failed:\nstderr={}",
        String::from_utf8_lossy(&windowed.stderr));

    // Same filter pass: identical total log-likelihood on stdout.
    assert_eq!(
        String::from_utf8_lossy(&full.stdout).trim(),
        String::from_utf8_lossy(&windowed.stdout).trim(),
        "--score-from must not change the total log-likelihood");

    let read = |name: &str| -> serde_json::Value {
        serde_json::from_str(
            &std::fs::read_to_string(dir.join(name)).unwrap()).unwrap()
    };
    let full_trace = read("full.json");
    let tail_trace = read("tail.json");
    assert_eq!(full_trace["steps"].as_array().unwrap().len(), 5);
    assert_eq!(full_trace["score_from"], serde_json::Value::Null);

    // t = 7, 14, 21 assimilated but not scored; t = 28, 35 scored.
    assert_eq!(tail_trace["t0"], serde_json::json!(3));
    assert_eq!(tail_trace["score_from"], serde_json::json!(21.0));
    let steps = tail_trace["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 2, "only the two post-boundary steps are scored");
    assert_eq!(steps[0]["t"], serde_json::json!(28.0));
    // Assimilation makes the windowed scores conditional on the earlier
    // observations: the scored step must be identical to the same step of
    // the full trace (same filter, same seed, same draws).
    assert_eq!(steps[0]["log_score"],
        full_trace["steps"][3]["log_score"],
        "the scored tail must be the same filter pass, windowed");

    // A boundary at/after the last observation scores nothing — refused.
    let bad = run(&["--score-from", "35"], "none");
    assert!(!bad.status.success(), "--score-from at last obs must be refused");
    assert!(String::from_utf8_lossy(&bad.stderr).contains("nothing"),
        "must say nothing would be scored");
}

fn golden_path() -> &'static str {
    // Leaked once per test binary: Command::args wants &str lifetimes.
    Box::leak(golden_ir().canonicalize().unwrap()
        .to_string_lossy().into_owned().into_boxed_str())
}

#[test]
fn fit_run_applies_holdout_and_records_the_training_window() {
    let bin = skip_if_missing_binary();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    std::fs::write(dir.join("obs.tsv"),
        "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();
    let toml_src = format!(r#"
store = "results"

[model]
camdl = "{ir}"

[data]
holdout_after = 21.0

[data.observations]
weekly_cases = "obs.tsv"

[estimate.I0]
bounds = [1, 1000]
start  = 5

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
beta     = 0.1

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 1
particles  = 50
iterations = 1
cooling    = 0.5

# I0 sets only the initial state, so IF2 perturbs it at t = 0 only.
[method.perturbation]
I0 = {{ initial_state = true }}

[config]
dt = 1.0
"#, ir = golden_ir().canonicalize().unwrap().display());
    std::fs::write(dir.join("fit.toml"), toml_src).unwrap();

    let run = || {
        Command::new(&bin).env_remove("CLICOLOR_FORCE")
            .args(["fit", "run", "fit.toml", "--seed", "1"])
            .current_dir(dir)
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .output()
            .expect("spawn camdl")
    };

    let out = run();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(),
        "fit run with holdout_after failed:\nstdout={}\nstderr={stderr}",
        String::from_utf8_lossy(&out.stdout));

    // The banner names the training window and what was withheld.
    assert!(stderr.contains("holdout:") && stderr.contains("withheld"),
        "the fit banner must print the training window:\n{stderr}");

    // fit.meta.json carries the applied window, the non-leakage record of
    // `docs/dev/proposals/2026-08-29-honest-predictive-evaluation.md` §3.7.3(b).
    let meta_path = find_fit_meta(&dir.join("results"))
        .expect("fit run wrote a fit.meta.json under results/");
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
    assert_eq!(meta["training_partition"]["extent"]["t"], serde_json::json!(21.0),
        "fit.meta.json must record the applied training window: {meta}");

    // An all-cache-hit rerun rewrites the sidecar without re-loading data —
    // the recorded proof must survive (sticky, like `label`).
    let out2 = run();
    assert!(out2.status.success(), "cache-hit rerun failed:\nstderr={}",
        String::from_utf8_lossy(&out2.stderr));
    let meta2: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
    assert_eq!(meta2["training_partition"]["extent"]["t"], serde_json::json!(21.0),
        "a cache-hit rerun must not erase the recorded training window");
}

/// A two-stream fit (`weekly_cases` every 7 days, `detection` every 14) with
/// a `[data.holdout]` file for `weekly_cases` only: training t = 7, 14, 21
/// and held-out rows t = 28, 35. `detection`'s training file is the caller's,
/// so a test can make it end before or after the held-out rows.
fn write_partial_holdout_fit(sub: &Path, store: &str, beta: f64, detection_tsv: &str) {
    std::fs::create_dir_all(sub).unwrap();
    std::fs::write(sub.join("cases.tsv"),
        "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n").unwrap();
    std::fs::write(sub.join("cases_holdout.tsv"),
        "time\tweekly_cases\n28\t4\n35\t5\n").unwrap();
    std::fs::write(sub.join("detection.tsv"), detection_tsv).unwrap();
    std::fs::write(sub.join("fit.toml"), format!(r#"
store = "{store}"

[model]
camdl = "{ir}"

[data.observations]
weekly_cases = "cases.tsv"
detection = "detection.tsv"

[data.holdout]
weekly_cases = "cases_holdout.tsv"

[estimate.I0]
bounds = [1, 1000]
start  = 5

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
beta     = {beta}

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 1
particles  = 50
iterations = 1
cooling    = 0.5

# I0 sets only the initial state, so IF2 perturbs it at t = 0 only.
[method.perturbation]
I0 = {{ initial_state = true }}

[config]
dt = 1.0
"#, ir = golden_ir().canonicalize().unwrap().display())).unwrap();
}

fn fit_run(bin: &Path, sub: &Path, label: &str) -> std::process::Output {
    Command::new(bin).env_remove("CLICOLOR_FORCE")
        .args(["fit", "run", "fit.toml", "--seed", "1", "--label", label])
        .current_dir(sub)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .output()
        .expect("spawn camdl")
}

/// `[data.holdout]` records `train_end` as the latest training time over
/// every bound stream, not only the streams that have a holdout file. A
/// stream without one whose training runs past another stream's held-out
/// rows would be scored by `compare` as held out although θ was fitted to
/// it, so the fit refuses it and names that stream.
#[test]
fn partial_holdout_refuses_training_data_inside_the_held_out_window() {
    let bin = skip_if_missing_binary();
    let tmp = tempfile::tempdir().unwrap();

    // `detection` trains at t = 14, 28, 42: past the first held-out row of
    // `weekly_cases` (t = 28).
    let leaky = tmp.path().join("leaky");
    write_partial_holdout_fit(&leaky, "results", 0.10, "time\tdetection\n14\t1\n28\t0\n42\t1\n");
    let out = fit_run(&bin, &leaky, "leaky");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(),
        "a stream training past the held-out rows must be refused:\n{stderr}");
    assert!(stderr.contains("'detection'") && stderr.contains("holdout_after"),
        "the error must name the stream whose training runs past the \
         held-out rows, and the fix:\n{stderr}");

    // Streams may end training at different times as long as every held-out
    // row lies after the latest: `detection` ends at t = 14, `weekly_cases`
    // at t = 21, so the recorded window ends at t = 21.
    let ok = tmp.path().join("ok");
    write_partial_holdout_fit(&ok, "results", 0.10, "time\tdetection\n14\t1\n");
    let out = fit_run(&bin, &ok, "ok");
    assert!(out.status.success(), "a valid partial holdout must fit:\nstderr={}",
        String::from_utf8_lossy(&out.stderr));
    let meta_path = find_fit_meta(&ok.join("results")).unwrap();
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
    assert_eq!(meta["training_partition"]["extent"]["t"], serde_json::json!(21.0),
        "train_end is the latest training time over all streams: {meta}");
}

/// Two stored `[data.holdout]` fits whose training data ends before the
/// recorded `train_end`: `compare` refuses to score their held-out rows, and
/// under `--in-sample` scores their training rows, each scored file checked
/// against the hash the fit recorded for it.
#[test]
fn compare_refuses_a_partial_holdout_and_scores_its_training_rows_in_sample() {
    let bin = skip_if_missing_binary();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    // Two valid partial-holdout fits: `detection` ends training at t = 14,
    // before the recorded train_end = 21.
    let fits = [dir.join("a"), dir.join("b")];
    for ((sub, beta), label) in fits.iter().zip([0.10, 0.15]).zip(["a", "b"]) {
        write_partial_holdout_fit(sub, "../results", beta, "time\tdetection\n14\t1\n");
        let out = fit_run(&bin, sub, label);
        assert!(out.status.success(), "fit run in {} failed:\nstderr={}",
            sub.display(), String::from_utf8_lossy(&out.stderr));
    }
    let compare = |extra: &[&str]| {
        Command::new(&bin).env_remove("CLICOLOR_FORCE")
            .args(["compare", "@a", "@b",
                   "--format", "json", "--particles", "100", "--replicates", "1"])
            .args(extra)
            .current_dir(dir)
            .env("CAMDL_STORE", dir.join("results"))
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .output().expect("spawn camdl")
    };

    let out = compare(&[]);
    assert!(!out.status.success(), "the held-out rows must not be scored");
    assert_held_out_refusal(&String::from_utf8_lossy(&out.stderr));

    // In sample, the training rows are scored: t = 7, 14 and 21.
    let out = compare(&["--in-sample"]);
    assert!(out.status.success(), "in-sample partial-holdout compare failed:\nstderr={}",
        String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json output");
    for row in v["rows"].as_array().unwrap() {
        assert_eq!(row["conditioning"], serde_json::json!("in_sample"), "{row}");
        assert_eq!(row["t_score"], serde_json::json!(3), "{row}");
    }
    assert!(v["data_change_unchecked"].is_null(), "every scored file was checked:\n{v}");
    assert!(v["data_changed"].is_null(), "nothing changed:\n{v}");
}

/// gh#585: every method records the applied training window, not only IF2 and
/// pfilter. Each method's runner trains on the truncated series (they all build
/// their config through `FitRunConfig::build`, which applies the declaration),
/// and a PMMH, PGAS, MH or NLopt fit that left the record out would be refused
/// by `compare` as if its θ had seen the held-out rows: the record is the only
/// thing `compare` accepts as the proof that it did not.
#[test]
fn every_method_records_the_training_window() {
    let bin = skip_if_missing_binary();
    let methods = [
        ("pmmh", "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 1\n\
                  particles = 30\niterations = 20\nburn_in = 5\n"),
        ("pgas", "algorithm = \"pgas\"\nbackend = \"chain_binomial\"\nchains = 1\n\
                  particles = 30\nsweeps = 10\nburn_in = 2\n"),
        ("mh", "algorithm = \"mh\"\nbackend = \"ode\"\nchains = 1\n\
                iterations = 20\nburn_in = 5\n"),
        ("nl-sbplx", "algorithm = \"nl-sbplx\"\nbackend = \"ode\"\nchains = 1\n"),
    ];
    for (name, method) in methods {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        std::fs::write(dir.join("obs.tsv"),
            "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();
        std::fs::write(dir.join("fit.toml"), format!(r#"
store = "results"

[model]
camdl = "{ir}"

[data]
holdout_after = 21.0

[data.observations]
weekly_cases = "obs.tsv"

[estimate.beta]
bounds = [0.01, 0.5]
start  = 0.1
prior  = {{ uniform = {{}} }}

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
I0       = 5

[method]
{method}
[config]
dt = 1.0
"#, ir = golden_path())).unwrap();
        let out = Command::new(&bin).env_remove("CLICOLOR_FORCE")
            .args(["fit", "run", "fit.toml", "--seed", "1"])
            .current_dir(dir)
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .output()
            .expect("spawn camdl");
        assert!(out.status.success(), "{name}: fit run with holdout_after failed:\n{}",
            String::from_utf8_lossy(&out.stderr));
        let meta_path = find_fit_meta(&dir.join("results"))
            .unwrap_or_else(|| panic!("{name}: no fit.meta.json under results/"));
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
        assert_eq!(meta["training_partition"]["extent"]["t"], serde_json::json!(21.0),
            "{name}: fit.meta.json must record the applied training window: {meta}");
    }
}

/// A stored run's result files are a function of its identity. A held-out
/// value, with its date unchanged, is not part of the problem's identity
/// (which holds the training lines and the held-out dates), so after it
/// changes a recompute under `--force` has the same run id and must write the
/// same `mle_params.toml`, for each method that writes one.
#[test]
fn a_held_out_value_does_not_reach_the_stored_estimate() {
    let bin = skip_if_missing_binary();
    let methods = [
        ("if2", "algorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 1\n\
                 particles = 50\niterations = 1\ncooling = 0.5\n"),
        ("nl-sbplx", "algorithm = \"nl-sbplx\"\nbackend = \"ode\"\nchains = 1\n"),
    ];
    for (name, method) in methods {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let obs = |last: u32| format!("time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t{last}\n");
        std::fs::write(dir.join("obs.tsv"), obs(5)).unwrap();
        std::fs::write(dir.join("fit.toml"), format!(r#"
store = "results"

[model]
camdl = "{ir}"

[data]
holdout_after = 21.0

[data.observations]
weekly_cases = "obs.tsv"

[estimate.beta]
bounds = [0.01, 0.5]
start  = 0.1

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
I0       = 5

[method]
{method}
[config]
dt = 1.0
"#, ir = golden_path())).unwrap();
        let run = |extra: &[&str]| {
            let mut args = vec!["fit", "run", "fit.toml", "--seed", "1"];
            args.extend_from_slice(extra);
            let out = Command::new(&bin).env_remove("CLICOLOR_FORCE")
                .args(&args)
                .current_dir(dir)
                .env("CAMDL_SKIP_VERSION_CHECK", "1")
                .output()
                .expect("spawn camdl");
            assert!(out.status.success(), "{name} {args:?}:\n{}", String::from_utf8_lossy(&out.stderr));
        };
        let store = dir.join("results");
        run(&[]);
        let first = fit_store_support::the_run(&store);
        let id = fit_store_support::run_id(&first);
        let before = std::fs::read_to_string(first.join("mle_params.toml")).unwrap();

        std::fs::write(dir.join("obs.tsv"), obs(50)).unwrap();
        run(&["--force"]);
        let second = fit_store_support::the_run(&store);
        assert_eq!(fit_store_support::run_id(&second), id, "{name}: a held-out value is not in the identity");
        let after = std::fs::read_to_string(second.join("mle_params.toml")).unwrap();
        assert_eq!(after, before, "{name}: one run id, one mle_params.toml");
    }
}
