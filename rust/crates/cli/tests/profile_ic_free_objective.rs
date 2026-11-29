//! `profile --fit` and `pfilter --fit` score the likelihood
//! the fit config defines, including `ic_free`.
//!
//! `ic_free = true` makes `fit run` maximise the conditional likelihood
//! `log p(y₂:T | y₁, θ)`: the filter weights and resamples at y₁ but leaves
//! y₁'s term out. A profile of that fit must score the same objective, or its
//! curve sits `log p(y₁ | θ)` away from the fit's maximum — several nats here —
//! and the two cannot be compared.
//!
//! The check is a known value. At the fit's own MLE θ̂, with every parameter
//! pinned so the profile cell only evaluates θ̂:
//!
//! * `pfilter` on the full series gives `log p(y₁:T | θ̂)`;
//! * `pfilter` on the first row alone gives `log p(y₁ | θ̂)`;
//! * their difference is the conditional likelihood, which is what `fit run`
//!   reports and what the profile cell must store.
//!
//! The particle-filter estimates differ by Monte Carlo noise (a 500-particle
//! clean evaluation in the profile cell); the tolerance is well inside the
//! first observation's term, which the test also requires to be large.

use std::path::{Path, PathBuf};
use std::process::Command;

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../target/release/camdl")
}

fn camdlc_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe")
}

/// A closed SIR whose initial infecteds are drawn (`I ~ poisson`), so the
/// swarm has the spread at t=0 that `ic_free` conditions on.
const MODEL: &str = r#"time_unit = 'days

compartments { S, I, R }

parameters {
  beta  : rate         in [0.05, 1.0]  ~ log_normal(mu = -1.0, sigma = 0.5)
  gamma : rate         in [0.01, 0.5]  ~ log_normal(mu = -2.0, sigma = 0.5)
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
  I ~ poisson(rate = I0)
  S = N0 - I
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

const FIT: &str = r#"ic_free = true
store = "camdl-store"

[model]
camdl = "sir.camdl"

[data.observations]
weekly_cases = "weekly_cases.tsv"

[estimate]
beta = { bounds = [0.05, 1.0], start = 0.4 }
gamma = { bounds = [0.01, 0.5], start = 0.15 }

[fixed]
N0 = 10000
I0 = 10
rho = 0.6
k = 10.0

[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 1
particles = 300
iterations = 10
cooling = 0.5
"#;

fn camdl(bin: &Path, dir: &Path) -> Command {
    let mut c = Command::new(bin);
    c.env_remove("CLICOLOR_FORCE");
    c.env("CAMDL_SKIP_VERSION_CHECK", "1");
    c.env("CAMDLC", camdlc_bin());
    c.env("CAMDL_STORE", dir.join("camdl-store"));
    c.current_dir(dir);
    c
}

fn run(cmd: &mut Command, what: &str) -> String {
    let out = cmd.output().unwrap_or_else(|e| panic!("spawn {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Every file named `name` under `root`, recursively.
fn find_all(root: &Path, name: &str) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().is_some_and(|n| n == name) {
                found.push(p);
            }
        }
    }
    found
}

/// `camdl pfilter` at the MLE over `data`: the log-likelihood it prints.
fn pfilter_loglik(bin: &Path, dir: &Path, mle: &Path, data: &str) -> f64 {
    let stdout = run(
        camdl(bin, dir).args([
            "pfilter", "sir.camdl",
            "--params", mle.to_str().unwrap(),
            "--data", data,
            "--particles", "20000",
            "--seed", "11",
        ]),
        "pfilter",
    );
    stdout
        .lines()
        .find_map(|l| l.trim().parse::<f64>().ok())
        .unwrap_or_else(|| panic!("pfilter printed no log-likelihood:\n{stdout}"))
}

#[test]
fn profile_scores_the_ic_free_objective_of_the_fit_it_profiles() {
    let bin = binary();
    assert!(bin.exists(), "release camdl binary missing: {} — run `make build-rust`", bin.display());
    let dir = tempfile::tempdir().expect("tempdir");
    let d = dir.path();
    std::fs::write(d.join("sir.camdl"), MODEL).unwrap();
    std::fs::write(d.join("weekly_cases.tsv"), DATA).unwrap();
    let first_row: String = DATA.lines().take(2).map(|l| format!("{}\n", l.trim())).collect();
    std::fs::write(d.join("first_obs.tsv"), first_row).unwrap();
    std::fs::write(d.join("fit.toml"), FIT).unwrap();

    run(camdl(&bin, d).args(["fit", "run", "fit.toml", "--seed", "3", "--no-progress"]), "fit run");
    let mle_paths = find_all(&d.join("camdl-store"), "mle_params.toml");
    assert_eq!(mle_paths.len(), 1, "one fit leaf expected: {mle_paths:?}");
    let mle_path = &mle_paths[0];
    let mle: toml::Value = toml::from_str(&std::fs::read_to_string(mle_path).unwrap()).unwrap();
    let beta = mle["beta"].as_float().unwrap();
    let gamma = mle["gamma"].as_float().unwrap();
    let fit_ll = mle["provenance"]["log_likelihood"].as_float().unwrap();

    // The known value: the conditional likelihood at θ̂, as `pfilter` computes
    // it from the full series and the first row alone.
    let full = pfilter_loglik(&bin, d, mle_path, "weekly_cases.tsv");
    let first = pfilter_loglik(&bin, d, mle_path, "first_obs.tsv");
    let conditional = full - first;
    assert!(
        first < -2.0,
        "the first observation's term must be large enough to detect: log p(y₁|θ̂) = {first}"
    );
    assert!(
        (fit_ll - conditional).abs() < 0.5,
        "fit run must report the conditional likelihood: fit {fit_ll}, \
         pfilter full {full} − first {first} = {conditional}"
    );

    // The profile at θ̂: focal beta at the fit's value, gamma held at the
    // fit's value, so the one cell scores exactly θ̂. A held parameter is a
    // `[fixed]` entry in a copy of the config (`--fixed` over `[estimate]` is
    // refused, `docs/dev/proposals/2026-10-26-parameter-roles.md` §4.2).
    std::fs::write(d.join("held.toml"), FIT
        .replace("gamma = { bounds = [0.01, 0.5], start = 0.15 }\n", "")
        .replace("[fixed]\n", &format!("[fixed]\ngamma = {gamma}\n"))).unwrap();
    run(
        camdl(&bin, d).args([
            "profile", "sir.camdl",
            "--fit", "held.toml",
            "--sweep", &format!("beta={beta},{}", beta + 0.05),
            "--particles", "500",
            "--iterations", "2",
            "--n-starts", "1",
            "--rw-sd", "auto",
            "--no-progress",
        ]),
        "profile",
    );
    // Each stored point is `(focal beta, provenance.json)`; the cell at the
    // fit's beta is the one with the smallest focal value.
    let mut cells: Vec<(f64, serde_json::Value)> =
        find_all(&d.join("camdl-store"), "identity.json")
            .iter()
            .filter_map(|p| {
                let id: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
                if id["kind"] != "profile_point" {
                    return None;
                }
                let prov = std::fs::read_to_string(p.with_file_name("provenance.json")).unwrap();
                Some((id["identity"]["focal"]["beta"].as_f64().unwrap(),
                      serde_json::from_str(&prov).unwrap()))
            })
            .collect();
    cells.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(cells.len(), 2, "one stored point per sweep value");
    let at_mle = &cells[0].1;
    let profile_ll = at_mle["best_loglik"].as_f64().expect("finite cell loglik");

    assert_eq!(
        at_mle["likelihood_objective"], "conditional_on_first_observation",
        "the cell record must name the objective it scored"
    );
    assert!(
        (profile_ll - conditional).abs() < 1.0 && (profile_ll - fit_ll).abs() < 1.0,
        "the profile at the fit's MLE must score the fit's conditional likelihood: \
         profile {profile_ll}, fit {fit_ll}, pfilter conditional {conditional}, \
         pfilter full {full}"
    );
}

/// `camdl pfilter` at `mle` with extra arguments: (printed loglik, stderr).
fn pfilter_with(bin: &Path, dir: &Path, mle: &Path, extra: &[&str]) -> (f64, String) {
    let out = camdl(bin, dir)
        .args(["pfilter", "sir.camdl", "--params", mle.to_str().unwrap(),
               "--particles", "20000", "--seed", "11"])
        .args(extra)
        .output()
        .expect("spawn pfilter");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "pfilter failed:\n{stderr}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let ll = stdout
        .lines()
        .find_map(|l| l.trim().parse::<f64>().ok())
        .unwrap_or_else(|| panic!("pfilter printed no log-likelihood:\n{stdout}"));
    (ll, stderr)
}

/// The identity records of the stored filter runs in the run store
/// `camdl-store/`.
fn pfilter_records(dir: &Path) -> Vec<serde_json::Value> {
    find_all(&dir.join("camdl-store"), "identity.json")
        .iter()
        .map(|p| serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(p).unwrap()).unwrap())
        .filter(|r| r["kind"] == "pfilter")
        .collect()
}

#[test]
fn pfilter_with_fit_scores_the_fit_objective_and_without_it_the_full_likelihood() {
    let bin = binary();
    assert!(bin.exists(), "release camdl binary missing: {} — run `make build-rust`", bin.display());
    let dir = tempfile::tempdir().expect("tempdir");
    let d = dir.path();
    std::fs::write(d.join("sir.camdl"), MODEL).unwrap();
    std::fs::write(d.join("weekly_cases.tsv"), DATA).unwrap();
    let first_row: String = DATA.lines().take(2).map(|l| format!("{}\n", l.trim())).collect();
    std::fs::write(d.join("first_obs.tsv"), first_row).unwrap();
    std::fs::write(d.join("fit.toml"), FIT).unwrap();
    std::fs::write(d.join("full.toml"), FIT.replace("ic_free = true", "ic_free = false")).unwrap();

    run(camdl(&bin, d).args(["fit", "run", "fit.toml", "--seed", "3", "--no-progress"]), "fit run");
    let mle_paths = find_all(&d.join("camdl-store"), "mle_params.toml");
    assert_eq!(mle_paths.len(), 1, "one fit leaf expected: {mle_paths:?}");
    let mle_path = &mle_paths[0];
    let mle: toml::Value = toml::from_str(&std::fs::read_to_string(mle_path).unwrap()).unwrap();
    let fit_ll = mle["provenance"]["log_likelihood"].as_float().unwrap();

    // Without --fit: the full likelihood, log p(y₁:T | θ̂).
    let (full, _) = pfilter_with(&bin, d, mle_path, &["--data", "weekly_cases.tsv"]);
    let (first, _) = pfilter_with(&bin, d, mle_path, &["--data", "first_obs.tsv"]);
    assert!(
        first < -2.0,
        "the first observation's term must be large enough to detect: log p(y₁|θ̂) = {first}"
    );

    // With the ic_free fit: the fit's conditional objective.
    let (conditional, stderr) = pfilter_with(&bin, d, mle_path, &["--fit", "fit.toml"]);
    assert!(
        stderr.contains("objective: conditional on the first observation (ic_free = true in fit.toml)"),
        "pfilter --fit must say which objective it scored:\n{stderr}"
    );
    assert!(
        (conditional - fit_ll).abs() < 0.5,
        "pfilter --fit at the fit's MLE must score the fit's objective: \
         pfilter --fit {conditional}, fit {fit_ll}, pfilter full {full}, first {first}"
    );
    // Same seed and particles as the full run, so the paths are the same and
    // the two differ by exactly that run's y₁ increment, near `first`.
    assert!(
        ((full - conditional) - first).abs() < 0.5,
        "without --fit, pfilter must score the full likelihood: \
         full {full} − conditional {conditional} should be ≈ log p(y₁|θ̂) = {first}"
    );

    // A fit without ic_free scores the full likelihood, bit-identically to the
    // run without --fit, and shares its stored leaf.
    let (full_via_fit, stderr) = pfilter_with(&bin, d, mle_path, &["--fit", "full.toml"]);
    assert!(stderr.contains("objective: full likelihood"), "{stderr}");
    assert_eq!(full_via_fit, full, "a non-ic_free --fit must score the full likelihood");
    assert!(
        stderr.contains("cached"),
        "a non-ic_free pfilter --fit must hit the leaf of the same evaluation without --fit:\n{stderr}"
    );

    let objectives: Vec<String> = pfilter_records(d)
        .iter()
        .map(|r| r["identity"]["config"]["objective"].as_str().unwrap_or("<missing>").to_string())
        .collect();
    assert!(objectives.contains(&"ConditionalOnFirstObservation".to_string()), "{objectives:?}");
    assert!(objectives.contains(&"Full".to_string()), "{objectives:?}");
}

#[test]
fn pfilter_with_an_ic_free_fit_refuses_a_deterministic_init() {
    let bin = binary();
    assert!(bin.exists(), "release camdl binary missing: {} — run `make build-rust`", bin.display());
    let dir = tempfile::tempdir().expect("tempdir");
    let d = dir.path();
    let deterministic = MODEL.replace("I ~ poisson(rate = I0)", "I = I0");
    assert_ne!(deterministic, MODEL);
    std::fs::write(d.join("sir.camdl"), deterministic).unwrap();
    std::fs::write(d.join("weekly_cases.tsv"), DATA).unwrap();
    std::fs::write(d.join("fit.toml"), FIT).unwrap();
    std::fs::write(
        d.join("theta.toml"),
        "beta = 0.4\ngamma = 0.15\nN0 = 10000\nI0 = 10\nrho = 0.6\nk = 10.0\n",
    ).unwrap();
    let out = camdl(&bin, d)
        .args(["pfilter", "sir.camdl", "--fit", "fit.toml", "--params", "theta.toml",
               "--particles", "100"])
        .output()
        .expect("spawn pfilter");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "a deterministic init under ic_free must be refused:\n{stderr}");
    assert!(
        stderr.contains("ic_free = true is not supported for this model with the `pfilter` algorithm"),
        "the refusal must be validate_ic_free's:\n{stderr}"
    );
}
