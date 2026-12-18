//! `camdl profile --fit` profiles the problem the fit config states (gh#1059).
//!
//! A profile of a fit config is read against `fit run` of the same config, so
//! each cell must score the same data and estimate the same nuisance set:
//!
//! * a `[data] holdout_after` is applied as `fit run` applies it, so the
//!   held-out rows enter no cell's likelihood;
//! * `[data.holdout]` files are checked against the training data as `fit run`
//!   checks them;
//! * the estimated set is the config's `[estimate]` less the swept and pinned
//!   names, without `--rw-sd`, on any per-cell algorithm;
//! * a `--starts` rule binds the per-cell estimated set, not the swept
//!   parameter, which each cell pins; without `--starts` the rule is `fit
//!   run`'s default, `--starts-chains` and `--allow-nonconverged-source` mean
//!   what they mean on `fit run`;
//! * the run prints one table row per cell, read back from its leaves.
//!
//! Every case runs the deterministic `nl-sbplx` cell on the ODE backend
//! except the one that checks IF2 runs without `--rw-sd`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../target/release/camdl")
}

fn camdlc_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe")
}

const MODEL: &str = r#"time_unit = 'days

compartments { S, I, R }

parameters {
  beta  : rate         in [0.05, 1.0]
  gamma : rate         in [0.01, 0.5]
  N0    : count        in [100, 100000]
  I0    : count        in [1, 1000]
  rho   : probability  in [0.1, 0.9]
  k     : positive     in [1.0, 100.0]
}

let N = S + I + R

transitions {
  infection : S --> I  @ beta * S * I / N
  recovery  : I --> R  @ gamma * I
}

init {
  I = I0
  S = N0 - I0
}

observations {
  weekly_cases {
    columns       { time : time, weekly_cases : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(infection)
    emit_schedule = every 7 'days
    weekly_cases  ~ neg_binomial(mean = rho * projected, r = k)
  }
}

simulate {
  from = 0 'days
  to   = 56 'days
}
"#;

/// Simulated from the model at beta = 0.4, gamma = 0.15, N0 = 10000, I0 = 10,
/// rho = 0.6, k = 10 (chain_binomial, dt = 1, seed 7).
const DATA: &str = "time\tweekly_cases\n7\t47\n14\t111\n21\t474\n28\t1066\n\
                    35\t1471\n42\t533\n49\t300\n56\t40\n";

/// A fit config estimating `beta` and `gamma`; `extra_data` goes into `[data]`.
fn fit_toml(extra_data: &str) -> String {
    format!(
        r#"[model]
camdl = "sir.camdl"

[data]
{extra_data}
[data.observations]
weekly_cases = "weekly_cases.tsv"

[estimate]
beta = {{ bounds = [0.05, 1.0], start = 0.4 }}
gamma = {{ bounds = [0.01, 0.5], start = 0.15 }}

[fixed]
N0 = 10000
I0 = 10
rho = 0.6
k = 10.0

[method]
algorithm = "nl-sbplx"
backend = "ode"
chains = 1
"#
    )
}

fn workdir(fit: &str) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("sir.camdl"), MODEL).unwrap();
    std::fs::write(tmp.path().join("weekly_cases.tsv"), DATA).unwrap();
    std::fs::write(tmp.path().join("fit.toml"), fit).unwrap();
    tmp
}

fn profile(dir: &Path, args: &[&str]) -> Output {
    Command::new(binary())
        .env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDLC", camdlc_bin())
        .env("CAMDL_STORE", dir.join("store"))
        .current_dir(dir)
        .arg("profile")
        .arg("sir.camdl")
        .args(args)
        .output()
        .expect("spawn camdl profile")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_ok(o: &Output, what: &str) {
    assert!(o.status.success(), "{what}: expected success, got:\n{}", stderr(o));
}

fn assert_refused(o: &Output, what: &str, needles: &[&str]) {
    let err = stderr(o);
    assert!(!o.status.success(), "{what}: must be refused, but exited 0:\n{err}");
    for n in needles {
        assert!(err.contains(n), "{what}: the refusal must mention `{n}`:\n{err}");
    }
}

/// Every profile point folder stored under `dir`'s store, found by the
/// `"kind": "profile_point"` of its `identity.json`.
fn point_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.join("store")];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() && !e.file_name().to_string_lossy().starts_with('.') {
                stack.push(p);
            } else if p.file_name().is_some_and(|n| n == "identity.json") {
                let v: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
                if v["kind"] == "profile_point" {
                    found.push(d.clone());
                }
            }
        }
    }
    found.sort();
    found
}

/// The file `name` of every profile point stored under `dir`.
fn point_files(dir: &Path, name: &str) -> Vec<PathBuf> {
    point_dirs(dir).into_iter().map(|d| d.join(name)).collect()
}

const NL: [&str; 4] = ["--algorithm", "nl-sbplx", "--backend", "ode"];

/// `final_loglik` and the `[mle]` table of every cell the run under `dir`
/// wrote, sorted, for comparing two profiles cell for cell.
fn cells(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = point_files(dir, "mle.toml")
        .iter()
        .map(|f| {
            let t: toml::Table = std::fs::read_to_string(f).unwrap().parse().unwrap();
            format!("focal={} final_loglik={} mle={}", t["focal"], t["final_loglik"], t["mle"])
        })
        .collect();
    out.sort();
    out
}

/// Item 1 of gh#1059: with `holdout_after = 35` the fit trains on rows
/// t <= 35, and a profile cell scores exactly those rows, the training rows of
/// the stored problem: each cell equals the cell of a profile of the same
/// config without `holdout_after` whose data file holds only the training rows.
#[test]
fn a_holdout_after_is_applied_as_fit_run_applies_it() {
    let train = "time\tweekly_cases\n7\t47\n14\t111\n21\t474\n28\t1066\n35\t1471\n";
    let args = || -> Vec<&'static str> {
        let mut v: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.12,0.15",
            "--n-starts", "1", "--starts", "single"];
        v.extend_from_slice(&NL);
        v
    };
    let reference = {
        let tmp = workdir(&fit_toml(""));
        std::fs::write(tmp.path().join("weekly_cases.tsv"), train).unwrap();
        let o = profile(tmp.path(), &args());
        assert_ok(&o, "the training rows, no holdout");
        cells(tmp.path())
    };
    assert_eq!(reference.len(), 2, "one cell per grid value: {reference:?}");
    let tmp = workdir(&fit_toml("holdout_after = 35\n"));
    let o = profile(tmp.path(), &args());
    assert_ok(&o, "holdout_after = 35");
    assert_eq!(cells(tmp.path()), reference, "every cell must fit the training rows only");
}

/// `[data.holdout]` files are checked against the training data when the
/// problem is resolved, as `fit run` checks them: rows that reach into the
/// training data are refused, and a holdout after it leaves every cell scoring
/// the training data alone.
#[test]
fn explicit_holdout_files_are_checked_against_the_training_data() {
    let train = "time\tweekly_cases\n7\t47\n14\t111\n21\t474\n28\t1066\n35\t1471\n";
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
        "--rw-sd", "beta=auto", "--n-starts", "1"];
    args.extend_from_slice(&NL);
    let holdout_fit = fit_toml("[data.holdout]\nweekly_cases = \"holdout.tsv\"\n");

    let tmp = workdir(&holdout_fit);
    std::fs::write(tmp.path().join("holdout.tsv"),
        "time\tweekly_cases\n35\t1471\n42\t533\n49\t300\n").unwrap();
    let o = profile(tmp.path(), &args);
    assert_refused(&o, "a holdout overlapping the training rows",
        &["[data.holdout]", "held-out row"]);
    assert!(point_files(tmp.path(), "mle.toml").is_empty(),
        "a refused profile must store no cell");

    let reference = {
        let tmp = workdir(&fit_toml(""));
        std::fs::write(tmp.path().join("weekly_cases.tsv"), train).unwrap();
        let o = profile(tmp.path(), &args);
        assert_ok(&o, "the training rows, no holdout");
        cells(tmp.path())
    };
    let tmp = workdir(&holdout_fit);
    std::fs::write(tmp.path().join("weekly_cases.tsv"), train).unwrap();
    std::fs::write(tmp.path().join("holdout.tsv"),
        "time\tweekly_cases\n42\t533\n49\t300\n56\t40\n").unwrap();
    let o = profile(tmp.path(), &args);
    assert_ok(&o, "a holdout after the training rows");
    assert_eq!(cells(tmp.path()), reference, "the cells must score the training rows only");
}

/// Items 3 and 4 of gh#1059: `gamma` is listed in `[estimate]` and swept, so
/// each cell pins it and estimates `beta` alone. A `from_posterior` source
/// with a `beta` column and no `gamma` column binds every parameter a cell
/// estimates and must be accepted; every chain then starts at its row.
#[test]
fn a_swept_estimate_parameter_needs_no_column_in_a_starts_source() {
    let tmp = workdir(&fit_toml(""));
    let dir = tmp.path();
    std::fs::write(dir.join("draws.tsv"), "chain\tbeta\n0\t0.33\n1\t0.33\n").unwrap();
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.12,0.15",
        "--rw-sd", "beta=auto", "--n-starts", "2", "--starts", "from_posterior=draws.tsv"];
    args.extend_from_slice(&NL);
    let o = profile(dir, &args);
    assert_ok(&o, "from_posterior without the swept column");
    let runs = point_files(dir, "provenance.json");
    assert!(!runs.is_empty(), "no point stored");
    for run in &runs {
        let text = std::fs::read_to_string(run).unwrap();
        assert!(text.contains("0.33"),
            "every chain must start at the source's beta = 0.33 ({}):\n{text}", run.display());
    }
}

/// Listing the swept parameter in `[fixed]` stays refused, naming the block.
#[test]
fn a_swept_fixed_parameter_is_refused() {
    let fit = fit_toml("").replace("rho = 0.6\n", "rho = 0.6\ngamma = 0.15\n")
        .replace("gamma = { bounds = [0.01, 0.5], start = 0.15 }\n", "");
    let tmp = workdir(&fit);
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.12,0.15",
        "--rw-sd", "beta=auto", "--n-starts", "1"];
    args.extend_from_slice(&NL);
    let o = profile(tmp.path(), &args);
    assert_refused(&o, "a swept [fixed] parameter", &["'gamma' is in both `--sweep`", "[fixed]",
        "a swept parameter is listed in [estimate]"]);
}
/// The `[mle]` table of every `mle.toml` the run wrote.
fn mle_tables(dir: &Path) -> Vec<toml::Table> {
    let files = point_files(dir, "mle.toml");
    assert!(!files.is_empty(), "no mle.toml under {}", dir.display());
    files
        .iter()
        .map(|f| {
            let t: toml::Table = std::fs::read_to_string(f).unwrap().parse().unwrap();
            t["mle"].as_table().expect("[mle]").clone()
        })
        .collect()
}

/// Item 2 of gh#1059: an nl-* cell reads no step, so with `--fit` it needs no
/// `--rw-sd`; it estimates `[estimate]` less the swept `gamma`, i.e. `beta`.
#[test]
fn an_nlopt_profile_of_a_fit_config_needs_no_rw_sd() {
    let tmp = workdir(&fit_toml(""));
    let dir = tmp.path();
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.12,0.15",
        "--n-starts", "1", "--starts", "single"];
    args.extend_from_slice(&NL);
    let o = profile(dir, &args);
    assert_ok(&o, "nl-sbplx --fit without --rw-sd");
    for mle in mle_tables(dir) {
        let names: Vec<&String> = mle.keys().collect();
        assert_eq!(names, vec!["beta"], "each cell estimates [estimate] less the swept gamma");
    }
}

/// An IF2 profile of a fit config steps each parameter by its `[estimate]`
/// `rw_sd` or the automatic default, as `fit run` does; `--rw-sd` is optional.
#[test]
fn an_if2_profile_of_a_fit_config_takes_the_automatic_step() {
    let tmp = workdir(&fit_toml(""));
    let dir = tmp.path();
    let o = profile(dir, &["--fit", "fit.toml", "--algorithm", "if2", "--sweep", "gamma=0.15",
        "--n-starts", "1", "--starts", "single", "--particles", "50", "--iterations", "2"]);
    assert_ok(&o, "if2 --fit without --rw-sd");
    let tables = mle_tables(dir);
    assert_eq!(tables.len(), 1);
    assert!(tables[0].contains_key("beta") && !tables[0].contains_key("gamma"),
        "the cell estimates beta and pins gamma: {:?}", tables[0]);
}

/// A profile is of a fit problem: without `--fit` it is refused, and the
/// refusal names the issue that tracks flags-only profiles.
#[test]
fn a_profile_without_a_fit_problem_is_refused() {
    let tmp = workdir(&fit_toml(""));
    let mut args: Vec<&str> = vec!["--sweep", "gamma=0.15", "--rw-sd", "beta=auto"];
    args.extend_from_slice(&NL);
    let o = profile(tmp.path(), &args);
    assert_refused(&o, "no --fit", &["--fit", "not accepted yet"]);
    assert!(point_files(tmp.path(), "mle.toml").is_empty(),
        "a refused profile must store no cell");
}

/// With `--fit`, an explicit `--rw-sd` list that leaves out an `[estimate]`
/// parameter would hold it at its start in every cell, while the config says
/// it is estimated: refused, naming it.
#[test]
fn an_rw_sd_list_short_of_the_fit_estimate_is_refused() {
    let fit = fit_toml("").replace(
        "[fixed]\nN0 = 10000\nI0 = 10\nrho = 0.6\n",
        "rho = { bounds = [0.1, 0.9], start = 0.6 }\n\n[fixed]\nN0 = 10000\nI0 = 10\n");
    let tmp = workdir(&fit);
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
        "--rw-sd", "beta=auto", "--n-starts", "1", "--starts", "single"];
    args.extend_from_slice(&NL);
    let o = profile(tmp.path(), &args);
    assert_refused(&o, "--rw-sd beta with rho also in [estimate]", &["leaves out rho"]);
}

/// Item 6 of gh#1059: `fit run` takes no `--fixed` (a held parameter is a
/// `[fixed]` entry of the config), and `profile --help` must not say it does.
#[test]
fn profile_help_does_not_offer_fixed_on_fit_run() {
    let tmp = workdir(&fit_toml(""));
    let o = Command::new(binary())
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .current_dir(tmp.path())
        .args(["fit", "run", "fit.toml", "--fixed", "gamma=0.15"])
        .output()
        .unwrap();
    assert!(!o.status.success(), "fit run --fixed must be rejected");
    let help = profile(tmp.path(), &["--help"]);
    let text = String::from_utf8_lossy(&help.stdout);
    assert!(text.contains("`camdl fit run` takes no `--fixed`"),
        "profile --help must say fit run takes no --fixed:\n{text}");
    assert!(!text.contains("(if2, profile, fit run)"),
        "profile --help still lists fit run for --fixed:\n{text}");
}

/// An explicit `--rw-sd` list is a hash map; the cells must estimate its
/// names in one order (the model's), or a start rule that draws per parameter
/// in that order hands each run's draws to different parameters, and the same
/// invocation, with the same run key, stores different estimates from one
/// process to the next. Four runs in fresh directories must agree byte for
/// byte.
#[test]
fn an_explicit_rw_sd_list_profiles_reproducibly() {
    let fit = fit_toml("").replace(
        "[fixed]\nN0 = 10000\nI0 = 10\nrho = 0.6\nk = 10.0\n",
        "rho = { bounds = [0.1, 0.9], start = 0.6 }\nk = { bounds = [1.0, 100.0], start = 10.0 }\n\n\
         [fixed]\nN0 = 10000\nI0 = 10\n");
    let mut seen: Vec<Vec<String>> = Vec::new();
    for _ in 0..4 {
        let tmp = workdir(&fit);
        let dir = tmp.path();
        let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
            "--rw-sd", "beta=auto,rho=auto,k=auto", "--n-starts", "2", "--starts", "uniform"];
        args.extend_from_slice(&NL);
        let o = profile(dir, &args);
        assert_ok(&o, "explicit --rw-sd list");
        let mut files = point_files(dir, "mle.toml");
        files.sort();
        seen.push(files.iter().map(|f| std::fs::read_to_string(f).unwrap()).collect());
    }
    for run in &seen[1..] {
        assert_eq!(run, &seen[0], "the same invocation must store the same cells");
    }
}

/// The starts rule every cell's chains were drawn under, from each point's
/// `provenance.json` `init_provenance`.
fn starts_rules(dir: &Path) -> Vec<String> {
    fn find(v: &serde_json::Value) -> Option<String> {
        match v {
            serde_json::Value::Object(m) => {
                if let Some(ip) = m.get("init_provenance") {
                    return ip.get("method").and_then(|s| s.as_str()).map(String::from);
                }
                m.values().find_map(find)
            }
            serde_json::Value::Array(a) => a.iter().find_map(find),
            _ => None,
        }
    }
    let runs = point_files(dir, "provenance.json");
    assert!(!runs.is_empty(), "no point under {}", dir.display());
    runs.iter()
        .map(|r| {
            let v: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(r).unwrap()).unwrap();
            find(&v).unwrap_or_else(|| panic!("no init_provenance in {}", r.display()))
        })
        .collect()
}

/// gh#1059: without `--starts` a profile draws each cell's chains by the rule
/// `fit run` defaults to: `from_prior` when every parameter a cell estimates
/// has a prior to draw from, `uniform_unconstrained` otherwise. The swept
/// parameter is pinned, so its prior (or lack of one) does not count.
#[test]
fn the_default_starts_rule_is_the_one_fit_run_defaults_to() {
    let with_prior = fit_toml("").replace(
        "beta = { bounds = [0.05, 1.0], start = 0.4 }",
        "beta = { bounds = [0.05, 1.0], start = 0.4, prior = { uniform = {} } }");
    for (fit, rule, line) in [
        (with_prior, "from_prior", "every estimated parameter declares a prior"),
        (fit_toml(""), "uniform_unconstrained", "no sampleable prior on beta"),
    ] {
        let tmp = workdir(&fit);
        let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.12,0.15",
            "--n-starts", "2"];
        args.extend_from_slice(&NL);
        let o = profile(tmp.path(), &args);
        assert_ok(&o, rule);
        assert!(starts_rules(tmp.path()).iter().all(|r| r == rule),
            "every cell must start under `{rule}`: {:?}", starts_rules(tmp.path()));
        assert!(stderr(&o).contains(line), "the run must say why `{rule}`:\n{}", stderr(&o));
    }
}

/// A draws file of three chains: 0 and 1 agree on `beta` near 0.33, chain 2
/// sits at 0.9.
const THREE_CHAINS: &str = "chain\tbeta\n\
    0\t0.330\n0\t0.332\n0\t0.331\n0\t0.333\n0\t0.330\n0\t0.332\n\
    1\t0.331\n1\t0.333\n1\t0.330\n1\t0.332\n1\t0.331\n1\t0.333\n\
    2\t0.900\n2\t0.902\n2\t0.901\n2\t0.903\n2\t0.900\n2\t0.902\n";

/// Every `beta` start value recorded in the `provenance.json` of each point under `dir`.
fn beta_starts(dir: &Path) -> Vec<f64> {
    fn walk(v: &serde_json::Value, out: &mut Vec<f64>) {
        match v {
            serde_json::Value::Object(m) => {
                if let Some(chains) = m.get("init_provenance").and_then(|ip| ip.get("chains")) {
                    for c in chains.as_array().into_iter().flatten() {
                        if let Some(b) = c.get("beta").and_then(|b| b.get("value")) {
                            out.push(b.as_f64().unwrap());
                        }
                    }
                    return;
                }
                m.values().for_each(|x| walk(x, out));
            }
            serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    for r in point_files(dir, "provenance.json") {
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(r).unwrap()).unwrap();
        walk(&v, &mut out);
    }
    out
}

/// gh#1059 (gh#1056 on `profile`): `--starts-chains` restricts a
/// `from_posterior` rule to those chains of its source, as on `fit run`, and
/// the subset is keyed: the same profile without it is a different run.
#[test]
fn starts_chains_restricts_a_from_posterior_rule() {
    let tmp = workdir(&fit_toml(""));
    let dir = tmp.path();
    std::fs::write(dir.join("draws.tsv"), THREE_CHAINS).unwrap();
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
        "--n-starts", "6", "--starts", "from_posterior=draws.tsv", "--starts-chains", "0,1"];
    args.extend_from_slice(&NL);
    let o = profile(dir, &args);
    assert_ok(&o, "--starts-chains 0,1");
    let starts = beta_starts(dir);
    assert!(!starts.is_empty(), "no recorded starts");
    assert!(starts.iter().all(|b| (0.329..0.334).contains(b)),
        "every start must come from chains 0 and 1: {starts:?}");

    // Without the subset the starts are drawn from every chain of the
    // source, chain 2 (beta near 0.9) included, so the profile stores points
    // beside the first ones and leaves them in place.
    let before: Vec<PathBuf> = point_dirs(dir);
    let whole: Vec<&str> = args.iter().copied()
        .filter(|a| *a != "--starts-chains" && *a != "0,1").collect();
    assert_ok(&profile(dir, &whole), "the whole cloud");
    let after = point_dirs(dir);
    assert!(before.iter().all(|p| after.contains(p)),
        "the points of the chain subset stay stored");
    assert!(after.len() > before.len(),
        "the whole cloud must store points the subset did not: {} then {}",
        before.len(), after.len());
    assert!(beta_starts(dir).iter().any(|b| *b > 0.8),
        "the whole cloud must start a chain from chain 2 of the source");
}

/// A chain subset names chains of a `from_posterior` source; on any other
/// rule, the default included, it is refused, as on `fit run`.
#[test]
fn starts_chains_without_from_posterior_is_refused() {
    let tmp = workdir(&fit_toml(""));
    for extra in [&[][..], &["--starts", "uniform"][..]] {
        let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
            "--n-starts", "2", "--starts-chains", "0,1"];
        args.extend_from_slice(&NL);
        args.extend_from_slice(extra);
        let o = profile(tmp.path(), &args);
        assert_refused(&o, "--starts-chains without from_posterior",
            &["--starts-chains", "from_posterior"]);
    }
}

/// gh#1059: a starts source that is not converged is refused unless
/// `--allow-nonconverged-source` is passed, as on `fit run`. Chains 0 and 2
/// of the source disagree on `beta`, so their own R̂ fails the gate.
#[test]
fn a_nonconverged_starts_source_is_refused_unless_allowed() {
    let tmp = workdir(&fit_toml(""));
    let dir = tmp.path();
    std::fs::write(dir.join("draws.tsv"), THREE_CHAINS).unwrap();
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
        "--n-starts", "2", "--starts", "from_posterior=draws.tsv", "--starts-chains", "0,2"];
    args.extend_from_slice(&NL);
    let o = profile(dir, &args);
    assert_refused(&o, "a disagreeing chain subset",
        &["the selected chains disagree", "--allow-nonconverged-source"]);
    assert!(!stderr(&o).contains("camdl fit run"),
        "the remedy must not name another command:\n{}", stderr(&o));
    assert!(point_files(dir, "mle.toml").is_empty(),
        "a refused profile must store no cell");

    args.push("--allow-nonconverged-source");
    let o = profile(dir, &args);
    assert_ok(&o, "--allow-nonconverged-source");
    assert!(stderr(&o).contains("starting from them anyway"),
        "the run must say it started from them anyway:\n{}", stderr(&o));
}

/// The flag lifts the refusal of a sourced rule's verdict; on a rule with no
/// verdict, the default included, it would change nothing and is refused.
#[test]
fn allow_nonconverged_source_without_a_fit_source_is_refused() {
    let tmp = workdir(&fit_toml(""));
    for extra in [&[][..], &["--starts", "uniform"][..]] {
        let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
            "--n-starts", "2", "--allow-nonconverged-source"];
        args.extend_from_slice(&NL);
        args.extend_from_slice(extra);
        let o = profile(tmp.path(), &args);
        assert_refused(&o, "--allow-nonconverged-source without a source",
            &["--allow-nonconverged-source", "would change nothing"]);
    }
}

/// Each leaf's `(focal gamma, final_loglik, mle beta, run_id)`.
fn leaves(dir: &Path) -> Vec<(f64, f64, f64, String)> {
    let num = |v: &toml::Value| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)).unwrap();
    point_files(dir, "mle.toml").iter().map(|f| {
        let t: toml::Table = std::fs::read_to_string(f).unwrap().parse().unwrap();
        let run: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(f.with_file_name("identity.json")).unwrap()).unwrap();
        (num(&t["focal"]["gamma"]), num(&t["final_loglik"]), num(&t["mle"]["beta"]),
         run["run_id"].as_str().unwrap().to_string())
    }).collect()
}

/// Item 5 of gh#1059: the run collects its cells into one table, one row per
/// grid cell: the swept value, the best log-likelihood over the cell's
/// starts, the estimates at that start, how many starts completed, and the
/// best start's run id. TSV to `--output` (or stdout), JSON with
/// `--format json`; a rerun served from the store prints the same table.
#[test]
fn the_run_writes_one_table_row_per_cell() {
    let tmp = workdir(&fit_toml(""));
    let dir = tmp.path();
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.12,0.15",
        "--n-starts", "2", "--starts", "uniform", "-o", "table.tsv"];
    args.extend_from_slice(&NL);
    let o = profile(dir, &args);
    assert_ok(&o, "profile -o table.tsv");
    let table = std::fs::read_to_string(dir.join("table.tsv")).expect("table.tsv written");
    let mut lines = table.lines();
    assert_eq!(lines.next().unwrap(),
        "gamma\tloglik\tbeta\tloglik_spread_starts\tstarts_n_completed\tn_starts\trun_id");
    let rows: Vec<Vec<&str>> = lines.map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), 2, "one row per cell:\n{table}");

    let leaves = leaves(dir);
    assert_eq!(leaves.len(), 4);
    for row in &rows {
        let gamma: f64 = row[0].parse().unwrap();
        let cell: Vec<&(f64, f64, f64, String)> =
            leaves.iter().filter(|l| l.0 == gamma).collect();
        assert_eq!(cell.len(), 2, "two starts at gamma = {gamma}");
        let best = cell.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let worst = cell.iter().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        assert_eq!(row[1].parse::<f64>().unwrap(), best.1, "loglik is the cell's best");
        assert_eq!(row[2].parse::<f64>().unwrap(), best.2, "beta is the best start's");
        assert_eq!(row[3].parse::<f64>().unwrap(), best.1 - worst.1, "spread over starts");
        assert_eq!((row[4], row[5]), ("2", "2"));
        assert_eq!(row[6], best.3, "the best start's run id");
    }

    // JSON, to stdout, from the store: the same cells.
    let json_args: Vec<&str> = args.iter().copied()
        .filter(|a| *a != "-o" && *a != "table.tsv")
        .chain(["--format", "json"]).collect();
    let o = profile(dir, &json_args);
    assert_ok(&o, "profile --format json");
    assert!(stderr(&o).contains("profile: 4 of 4 points already stored"),
        "the rerun is served from the store:\n{}", stderr(&o));
    let doc: serde_json::Value = serde_json::from_slice(&o.stdout)
        .unwrap_or_else(|e| panic!("stdout is not JSON ({e}):\n{}", String::from_utf8_lossy(&o.stdout)));
    let cells = doc["cells"].as_array().expect("cells");
    assert_eq!(cells.len(), 2);
    for (cell, row) in cells.iter().zip(&rows) {
        assert_eq!(cell["focal"]["gamma"].as_f64().unwrap(), row[0].parse::<f64>().unwrap());
        assert_eq!(cell["loglik"].as_f64().unwrap(), row[1].parse::<f64>().unwrap());
        assert_eq!(cell["estimates"]["beta"].as_f64().unwrap(), row[2].parse::<f64>().unwrap());
        assert_eq!(cell["run_id"].as_str().unwrap(), row[6]);
    }
    assert_eq!(doc["likelihood_objective"], "full");
}

/// `docs/dev/proposals/2026-10-26-parameter-roles.md` §4.2: `--fixed` naming a parameter the fit config lists in
/// `[estimate]` poses a conditional problem: the parameter is held at the
/// value in every cell and leaves the stored problem's `[estimate]`, so the
/// stored problem differs from that of the profile without `--fixed`. A
/// `--fixed-file` holding the parameter at the same value poses the same
/// problem, so its point is the one `--fixed` stored.
#[test]
fn fixed_over_a_fit_estimate_parameter_holds_it_in_a_conditional_problem() {
    let fit = fit_toml("").replace(
        "[fixed]\nN0 = 10000\nI0 = 10\nrho = 0.6\n",
        "rho = { bounds = [0.1, 0.9], start = 0.6 }\n\n[fixed]\nN0 = 10000\nI0 = 10\n");
    let tmp = workdir(&fit);
    let dir = tmp.path();
    std::fs::write(dir.join("hold.toml"), "rho = 0.5\n").unwrap();
    let base = |extra: &[&'static str]| -> Vec<&'static str> {
        let mut v: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
            "--n-starts", "1", "--starts", "single"];
        v.extend_from_slice(&NL);
        v.extend_from_slice(extra);
        v
    };
    let problem_ids = |dir: &Path| -> Vec<String> {
        point_dirs(dir).iter().map(|d| {
            let v: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(d.join("identity.json")).unwrap()).unwrap();
            v["identity"]["problem"]["run_id"].as_str().unwrap().to_string()
        }).collect()
    };
    let o = profile(dir, &base(&[]));
    assert_ok(&o, "the profile without --fixed");
    let free = problem_ids(dir);
    assert_eq!(free.len(), 1, "one cell: {free:?}");

    let o = profile(dir, &base(&["--fixed", "rho=0.5"]));
    assert_ok(&o, "--fixed over an [estimate] parameter");
    let all = problem_ids(dir);
    assert_eq!(all.len(), 2, "one more cell: {all:?}");
    let held: Vec<&String> = all.iter().filter(|id| **id != free[0]).collect();
    assert_eq!(held.len(), 1, "the conditional problem is stored under its own id: {all:?}");

    let mut roles = 0;
    for f in point_files(dir, "provenance.json") {
        let text = std::fs::read_to_string(&f).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let rho = &v["provenance"]["parameters_provenance"]["rho"];
        if rho["role"] == "fixed" && rho["value"].as_f64() == Some(0.5) { roles += 1; }
    }
    assert_eq!(roles, 1, "exactly the conditional profile's cell holds rho = 0.5 as fixed");

    let o = profile(dir, &base(&["--fixed-file", "hold.toml"]));
    assert_ok(&o, "--fixed-file over an [estimate] parameter");
    assert!(stderr(&o).contains("1 of 1 points already stored"), "{}", stderr(&o));
    assert_eq!(problem_ids(dir), all, "the same conditional problem");

    let o = profile(dir, &base(&["--fixed", "k=12"]));
    assert_ok(&o, "--fixed over a [fixed] entry");
}

/// gh#1059: the starts rule comes from `--starts`, else from the --fit
/// config's `[method] starts`, else from the default `fit run` takes; the run
/// says which. `--starts-chains` qualifies the rule in force, the file's
/// included.
#[test]
fn the_starts_rule_is_the_flag_then_the_config_then_the_default() {
    let fit = fit_toml("").replace("chains = 1\n", "chains = 1\nstarts = \"lhs\"\n");
    let tmp = workdir(&fit);
    let dir = tmp.path();
    let run = |extra: &[&'static str], out: &str| {
        let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
            "--n-starts", "2", "-o", "t.tsv"];
        args.extend_from_slice(&NL);
        args.extend_from_slice(extra);
        let o = profile(dir, &args);
        assert_ok(&o, out);
        assert!(stderr(&o).contains(out), "the run must say where the rule came from:\n{}",
            stderr(&o));
        let _ = std::fs::remove_dir_all(dir.join("store"));
    };
    run(&[], "profile: starts: lhs (one independent draw per chain) — from the --fit config's [method] starts");
    assert!(starts_rules_after(dir, &[]).iter().all(|r| r == "lhs"));
    run(&["--starts", "uniform"], "profile: starts: uniform (one independent draw per chain) — from --starts");
    assert!(starts_rules_after(dir, &["--starts", "uniform"]).iter().all(|r| r == "uniform"));
    let tmp2 = workdir(&fit_toml(""));
    let o = profile(tmp2.path(), &{
        let mut v: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15", "--n-starts", "2"];
        v.extend_from_slice(&NL);
        v
    });
    assert_ok(&o, "the default");
    assert!(stderr(&o).contains("profile: starts: uniform_unconstrained (one independent draw per chain) — default: no sampleable prior on beta"), "{}", stderr(&o));

    // `--starts-chains` restricts the config's own from_posterior rule.
    let fit = fit_toml("").replace("chains = 1\n",
        "chains = 1\nstarts = { from_posterior = \"draws.tsv\" }\n");
    let tmp3 = workdir(&fit);
    std::fs::write(tmp3.path().join("draws.tsv"), THREE_CHAINS).unwrap();
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
        "--n-starts", "4", "--starts-chains", "0,1"];
    args.extend_from_slice(&NL);
    assert_ok(&profile(tmp3.path(), &args), "--starts-chains on the config's rule");
    assert!(beta_starts(tmp3.path()).iter().all(|b| (0.329..0.334).contains(b)),
        "every start from chains 0 and 1: {:?}", beta_starts(tmp3.path()));
}

/// Run the profile `the_starts_rule_is_…` runs again with `extra`, and read
/// the rule each stored cell started under.
fn starts_rules_after(dir: &Path, extra: &[&str]) -> Vec<String> {
    let mut args: Vec<&str> = vec!["--fit", "fit.toml", "--sweep", "gamma=0.15",
        "--n-starts", "2", "-o", "t.tsv"];
    args.extend_from_slice(&NL);
    args.extend_from_slice(extra);
    assert_ok(&profile(dir, &args), "rerun");
    starts_rules(dir)
}

/// When `--algorithm` and `--backend` are omitted, `camdl profile --fit`
/// inherits both from the fit's `[method]` if it names a profile optimizer
/// (`if2`, `nl-sbplx`, `nl-bobyqa`, `nl-lbfgs`), says so in its startup line,
/// stores the exact same point IDs as passing the flags explicitly, and lets
/// `--algorithm` override.
#[test]
fn profile_inherits_algorithm_and_backend_from_fit_method() {
    let tmp = workdir(&fit_toml(""));
    let dir = tmp.path();

    // No --algorithm / --backend: inherits nl-sbplx on ode from fit.toml.
    let o = profile(dir, &["--fit", "fit.toml", "--sweep", "gamma=0.12,0.15",
        "--n-starts", "1", "--starts", "single"]);
    assert_ok(&o, "inherit [method] from fit.toml");
    let err = stderr(&o);
    assert!(
        err.contains("profile: using --fit 'fit.toml' for priors / bounds / [fixed] and [method] (nl-sbplx on ode)"),
        "startup line must report inherited [method]:\n{err}"
    );

    // Explicitly passing the same flags reuses the exact same stored points.
    let o2 = profile(dir, &["--fit", "fit.toml", "--sweep", "gamma=0.12,0.15",
        "--algorithm", "nl-sbplx", "--backend", "ode", "--n-starts", "1", "--starts", "single"]);
    assert_ok(&o2, "explicit flags match inherited");
    assert!(
        stderr(&o2).contains("2 of 2 points already stored"),
        "inherited and explicit flags must share store identity:\n{}",
        stderr(&o2)
    );

    // Overriding --algorithm without repeating --backend ode works cleanly.
    let o3 = profile(dir, &["--fit", "fit.toml", "--sweep", "gamma=0.12",
        "--algorithm", "nl-bobyqa", "--n-starts", "1", "--starts", "single"]);
    assert_ok(&o3, "override --algorithm nl-bobyqa without --backend");
    assert!(stderr(&o3).contains("nl-bobyqa"), "{}", stderr(&o3));
}

/// `--sweep-file` profiles explicit paired multi-parameter design points
/// (one cell per TSV row, non-Cartesian), reuses stored points when rows grow,
/// and enforces the same bounds and `[fixed]` rules as `--sweep`.
#[test]
fn profile_sweep_file_profiles_paired_parameters_and_reuses_store() {
    let fit = fit_toml("").replace(
        "[fixed]\nN0 = 10000\nI0 = 10\nrho = 0.6\n",
        "rho = { bounds = [0.1, 0.9], start = 0.6 }\n\n[fixed]\nN0 = 10000\nI0 = 10\n",
    );
    let tmp = workdir(&fit);
    let dir = tmp.path();

    std::fs::write(
        dir.join("pairs.tsv"),
        "beta\tgamma\n0.3\t0.1\n0.4\t0.15\n0.5\t0.2\n",
    )
    .unwrap();
    let o = profile(dir, &[
        "--fit", "fit.toml",
        "--sweep-file", "pairs.tsv",
        "--n-starts", "1",
        "--starts", "single",
        "-o", "out.tsv",
    ]);
    assert_ok(&o, "profile --sweep-file");
    let tsv = std::fs::read_to_string(dir.join("out.tsv")).unwrap();
    let rows: Vec<&str> = tsv.lines().collect();
    assert_eq!(rows.len(), 4, "1 header + 3 paired rows (not 3x3 Cartesian):\n{tsv}");
    let header: Vec<&str> = rows[0].split('\t').collect();
    assert_eq!(&header[..4], &["beta", "gamma", "loglik", "rho"]);

    // Adding a 4th row reuses the first 3 stored points.
    std::fs::write(
        dir.join("pairs4.tsv"),
        "beta\tgamma\n0.3\t0.1\n0.4\t0.15\n0.5\t0.2\n0.45\t0.18\n",
    )
    .unwrap();
    let o4 = profile(dir, &[
        "--fit", "fit.toml",
        "--sweep-file", "pairs4.tsv",
        "--n-starts", "1",
        "--starts", "single",
        "-o", "out4.tsv",
    ]);
    assert_ok(&o4, "profile --sweep-file reuse");
    assert!(
        stderr(&o4).contains("3 of 4 points already stored"),
        "growing --sweep-file must reuse earlier points:\n{}",
        stderr(&o4)
    );

    // Out-of-bounds value in --sweep-file is refused.
    std::fs::write(dir.join("oob.tsv"), "beta\tgamma\n0.4\t0.99\n").unwrap();
    let o_oob = profile(dir, &["--fit", "fit.toml", "--sweep-file", "oob.tsv", "--n-starts", "1"]);
    assert_refused(&o_oob, "--sweep-file out of bounds", &["--sweep-file", "gamma", "outside"]);

    // Sweeping a [fixed] parameter in --sweep-file is refused.
    std::fs::write(dir.join("fixed_col.tsv"), "k\tgamma\n10.0\t0.15\n").unwrap();
    let o_fix = profile(dir, &["--fit", "fit.toml", "--sweep-file", "fixed_col.tsv", "--n-starts", "1"]);
    assert_refused(&o_fix, "--sweep-file naming [fixed] param", &["--sweep-file", "k", "[estimate]"]);
}

/// Help text and `camdl docs profile` discoverability checks.
#[test]
fn fit_run_help_points_to_profile_and_docs_profile_resolves() {
    let tmp = workdir(&fit_toml(""));
    let fit_help = Command::new(binary())
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .current_dir(tmp.path())
        .args(["fit", "run", "--help"])
        .output()
        .unwrap();
    assert!(fit_help.status.success());
    let fit_text = String::from_utf8_lossy(&fit_help.stdout);
    assert!(
        fit_text.contains("camdl profile --sweep"),
        "`fit run --help` must point to `camdl profile --sweep`:\n{fit_text}"
    );

    let prof_help = profile(tmp.path(), &["--help"]);
    assert!(prof_help.status.success());
    let prof_text = String::from_utf8_lossy(&prof_help.stdout);
    assert!(prof_text.contains("--sweep-file"), "`profile --help` must document --sweep-file");
    assert!(prof_text.contains("[estimate]"), "`profile --help` must say swept params belong in [estimate]");

    let docs = Command::new(binary())
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .current_dir(tmp.path())
        .args(["docs", "profile"])
        .output()
        .unwrap();
    assert!(docs.status.success(), "`camdl docs profile` must succeed:\n{}", stderr(&docs));
    assert!(String::from_utf8_lossy(&docs.stdout).contains("## Profile likelihoods"));
}
