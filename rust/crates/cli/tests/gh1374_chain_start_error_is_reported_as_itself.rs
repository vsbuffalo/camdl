//! gh#1374. An error raised when a chain's start is scored is reported under
//! its own class, with the start's values.
//!
//! The model's infection rate is `a * S * I / N` with `a` in `[-3, 3]`, so a
//! start with a negative `a` has a negative rate: an error that depends on
//! the parameter values, which `SimError::is_structural` does not class as
//! structural. `starts = "lhs"` over four chains puts one start in each
//! quarter of `[-3, 3]`, so two of the four starts are negative whatever the
//! seed.
//!
//! PMMH's start evaluation ends the fit on any error but a filter refusal.
//! It calls the error structural only when `is_structural` does. The ODE
//! `mh` method starts a chain from -inf when its start cannot be evaluated,
//! and says so with the error.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn camdl_bin() -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release/camdl");
    assert!(p.exists(), "release camdl binary missing: {} - run `make build-rust`", p.display());
    p
}

fn camdlc_bin() -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../ocaml/_build/default/bin/camdlc.exe");
    assert!(p.exists(), "camdlc missing: {} - run `make build`", p.display());
    p
}

const MODEL: &str = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  a     : real  in [-3.0, 3.0]
  gamma : rate  in [0.01, 1.0]
}
transitions {
  infection : S --> I @ a * 1 'per_day * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
observations {
  cases {
    columns       { time : time, cases : count }
    projected     = I
    emit_schedule = every 1 'days
    cases ~ poisson(rate = 0.5 * projected + 0.5)
  }
}
init { S = 990  I = 10 }
simulate { from = 0 'days  to = 10 'days }
"#;

const DATA: &str = "time\tcases\n1\t8\n2\t13\n3\t22\n4\t36\n5\t57\n6\t85\n7\t118\n8\t150\n9\t170\n10\t172\n";

fn fit_toml(method: &str) -> String {
    format!(
        "store = \"out\"\n[model]\ncamdl = \"m.ir.json\"\n[data.observations]\ncases = \"cases.tsv\"\n\
         [estimate]\na = {{ prior = {{ flat = {{}} }} }}\n[fixed]\ngamma = 0.3\n\
         [method]\n{method}chains = 4\niterations = 20\nstarts = \"lhs\"\nburn_in = 5\n"
    )
}

/// Runs `camdl fit run fit.toml` on [`MODEL`] with `method` as the start of
/// the `[method]` table, in a fresh directory.
fn fit(method: &str) -> Output {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    std::fs::write(dir.join("m.camdl"), MODEL).unwrap();
    let compiled = Command::new(camdlc_bin()).env_remove("CLICOLOR_FORCE").arg(dir.join("m.camdl")).output().unwrap();
    assert!(compiled.status.success(), "camdlc: {}", String::from_utf8_lossy(&compiled.stderr));
    std::fs::write(dir.join("m.ir.json"), &compiled.stdout).unwrap();
    std::fs::write(dir.join("cases.tsv"), DATA).unwrap();
    std::fs::write(dir.join("fit.toml"), fit_toml(method)).unwrap();
    Command::new(camdl_bin())
        .env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .args(["fit", "run", "fit.toml", "--seed", "2", "--progress", "none"])
        .current_dir(dir)
        .output()
        .unwrap()
}

#[test]
fn pmmh_reports_a_negative_rate_at_a_start_with_the_start_and_not_as_structural() {
    let out = fit("algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nparticles = 200\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    let line = stderr.lines().find(|l| l.contains("init-eval failed")).unwrap_or_else(|| panic!("an init-eval error: {stderr}"));
    assert!(!line.contains("structural"), "{line}");
    assert!(line.contains("init-eval failed at its start (a=-"), "{line}");
    assert!(line.contains("negative propensity"), "{line}");
}

#[test]
fn ode_mh_says_which_starts_could_not_be_evaluated_and_why() {
    let out = fit("algorithm = \"mh\"\nbackend = \"ode\"\n");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let unevaluated: Vec<&str> = stderr.lines()
        .filter(|l| l.contains("the log-likelihood could not be evaluated at its start (a=-"))
        .collect();
    assert_eq!(unevaluated.len(), 2, "one line for each negative start:\n{stderr}");
    for line in unevaluated {
        assert!(line.contains("negative"), "the error's text: {line}");
    }
    // The chains ran: the sampler's report follows the start evaluation.
    assert!(!stderr.contains("init-eval failed"), "{stderr}");
    assert!(stderr.contains("acceptance rates"), "{stderr}");
}
