//! Three claims of `docs/camdl-run-spec.md` that the code must hold.
//!
//! * IF2's `mle_params.toml` `[provenance]` states the uncertainty of the
//!   log-likelihood it records: the re-score's Monte Carlo standard error and
//!   particle count, not a zero and the swarm's size.
//! * `profile --fit` seeds an `[estimate]` entry with no `start`
//!   (`beta = {}`) the way `fit run` does (run-spec §1.4, §6.3).
//! * The resolver's refusals name the flag the user passed and fixes that
//!   exist (§1.3).
//!
//! Each fit is tiny; the model is a three-compartment SIR with Poisson cases.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let bin = Path::new(&manifest).join("../../target/release/camdl");
    assert!(
        bin.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test` (gh#105)",
        bin.display()
    );
    bin
}

const MODEL: &str = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate  in [0.001, 5.0]
  gamma : rate  in [0.01, 1.0]
  N0    : count in [100, 10000]
}
transitions {
  infection : S --> I @ beta * S * I / N0
  recovery  : I --> R @ gamma * I
}
observations {
  cases {
    columns       { time : time, cases : count }
    projected     = I
    emit_schedule = every 1 'days
    cases ~ poisson(rate = projected)
  }
}
init { S = 999  I = 1 }
simulate { from = 0 'days  to = 6 'days }
"#;

fn fixture(dir: &Path) {
    std::fs::write(dir.join("sir.camdl"), MODEL).unwrap();
    std::fs::write(dir.join("cases.tsv"), "time\tcases\n1\t2\n2\t4\n3\t8\n4\t6\n5\t4\n6\t2\n")
        .unwrap();
}

fn camdl(dir: &Path, args: &[&str]) -> Output {
    Command::new(binary()).env_remove("CLICOLOR_FORCE")
        .args(args)
        .current_dir(dir)
        .env("CAMDL_STORE", dir.join("out").join("camdl-store"))
        .output()
        .expect("spawn camdl")
}

fn stderr(o: &Output) -> String { String::from_utf8_lossy(&o.stderr).into_owned() }

fn ok(o: &Output, what: &str) -> String {
    let e = stderr(o);
    assert!(o.status.success(), "{what} failed: {e}");
    e
}

fn find_files(root: &Path, name: &str, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() { find_files(&p, name, out); }
        else if p.file_name().is_some_and(|n| n == name) { out.push(p); }
    }
}

/// Every profile point folder under the store `root`: a folder whose
/// `identity.json` has `"kind": "profile_point"`. Entries whose name starts
/// with `.` are skipped.
fn profile_points(root: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let p = e.path();
        if !p.is_dir() || e.file_name().to_string_lossy().starts_with('.') { continue; }
        let is_point = std::fs::read_to_string(p.join("identity.json")).ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .is_some_and(|v| v["kind"] == "profile_point");
        if is_point { out.push(p) } else { profile_points(&p, out) }
    }
}

// ─── A: IF2 provenance records the re-score's uncertainty ───────────────────

const IF2_SWARM: usize = 31;
const RESCORE_PARTICLES: usize = 77;

#[test]
fn if2_provenance_records_the_rescore_standard_error_and_particle_count() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    std::fs::write(dir.join("fit.toml"), format!(r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "cases.tsv"
[estimate]
beta  = {{ start = 0.4 }}
gamma = {{ start = 0.15 }}
[fixed]
N0 = 1000
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 2
particles = {IF2_SWARM}
iterations = 3
cooling = 0.5
loglik_eval = {{ n_particles = {RESCORE_PARTICLES}, n_replicates = 3 }}
dt_check = {{ enabled = false }}
"#)).unwrap();
    ok(&camdl(dir, &["fit", "run", "fit.toml", "--seed", "1"]), "fit run");

    let mut found = Vec::new();
    find_files(&dir.join("out"), "mle_params.toml", &mut found);
    assert_eq!(found.len(), 1, "one mle_params.toml expected: {found:?}");
    let text = std::fs::read_to_string(&found[0]).unwrap();
    let doc: toml::Value = text.parse().unwrap();
    let prov = &doc["provenance"];

    let sd = prov["loglik_sd"].as_float().unwrap();
    assert!(sd > 0.0 && sd.is_finite(),
        "loglik_sd is the re-score's standard error, nonzero for a stochastic filter: {text}");
    assert_eq!(prov["n_particles"].as_integer(), Some(RESCORE_PARTICLES as i64),
        "n_particles is the re-score's particle count, not the swarm's ({IF2_SWARM}): {text}");
    assert!(prov["ess_mean"].as_float().is_some_and(|v| v > 0.0),
        "the re-score's mean effective sample size is recorded: {text}");
}

// ─── B: profile seeds `beta = {}` the way fit run does ──────────────────────

/// Both parameters are estimated with no `start`; nothing else gives them a
/// value.
const BARE_ESTIMATE_FIT: &str = r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "cases.tsv"
[estimate]
beta  = {}
gamma = {}
[fixed]
N0 = 1000
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 1
particles = 20
iterations = 2
cooling = 0.5
loglik_eval = { n_particles = 20, n_replicates = 2 }
dt_check = { enabled = false }
"#;

#[test]
fn profile_fit_needs_no_start_for_the_swept_or_the_nuisance_parameter() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    std::fs::write(dir.join("fit.toml"), BARE_ESTIMATE_FIT).unwrap();
    // `beta` is swept (no start needed); `gamma` is a nuisance with no start
    // (drawn within its bounds, as `fit run` would).
    let out = camdl(dir, &["profile", "sir.camdl", "--fit", "fit.toml",
                           "--sweep", "beta=lin(0.2,0.4,2)",
                           "--particles", "20", "--iterations", "2", "--n-starts", "1",
                           "--rw-sd", "auto", "--output", "p.tsv", "--seed", "1"]);
    let e = ok(&out, "profile --fit with `beta = {}`, `gamma = {}`");
    assert!(!e.contains("has no value"), "stderr: {e}");
    let mut points = Vec::new();
    profile_points(&dir.join("out"), &mut points);
    assert!(!points.is_empty(), "premise: the profile stored points");
    let unbound: Vec<_> = points.iter()
        .filter_map(|p| serde_json::from_str::<serde_json::Value>(
            &std::fs::read_to_string(p.join("provenance.json")).unwrap()).ok())
        .filter(|v| {
            let pp = &v["provenance"]["parameters_provenance"];
            pp["gamma"]["role"] == "estimated"
                && pp["gamma"].get("value").is_none()
                && pp["gamma"].get("source").is_none()
                && pp["beta"]["role"] == "focal"
                && pp["beta"].get("value").is_none()
                && pp["beta"].get("source").is_none()
        })
        .collect();
    assert_eq!(unbound.len(), points.len(),
        "every point's provenance.json records unbound estimated/focal params without invented values");
}

// ─── C: the resolver's refusals name real flags and fixes ───────────────────

#[test]
fn an_unset_parameter_is_not_told_to_declare_a_default_in_the_model() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    let out = camdl(dir, &["simulate", "sir.camdl", "--seed", "1"]);
    assert!(!out.status.success());
    let e = stderr(&out);
    assert!(e.contains("has no value"), "stderr: {e}");
    assert!(!e.contains("declare a default"),
        "the DSL never writes a parameter value, so that fix does not exist: {e}");
    for fix in ["--params", "--param", "scenario"] {
        assert!(e.contains(fix), "the hint names {fix}: {e}");
    }
}

#[test]
fn an_unknown_name_in_a_params_file_names_params_not_fixed_file() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    std::fs::write(dir.join("typo.toml"), "bta = 0.3\n").unwrap();
    let out = camdl(dir, &["simulate", "sir.camdl", "--params", "typo.toml", "--seed", "1"]);
    assert!(!out.status.success());
    let e = stderr(&out);
    assert!(e.contains("unknown parameter 'bta' from --params typo.toml"), "stderr: {e}");
    assert!(!e.contains("--fixed"), "simulate has no --fixed flag: {e}");
}

#[test]
fn an_unknown_name_given_to_param_names_param_not_fixed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    let out = camdl(dir, &["simulate", "sir.camdl", "--param", "bta=0.3", "--seed", "1"]);
    assert!(!out.status.success());
    let e = stderr(&out);
    assert!(e.contains("unknown parameter 'bta' from --param"), "stderr: {e}");
    assert!(!e.contains("--fixed"), "simulate has no --fixed flag: {e}");
}

#[test]
fn an_inference_command_still_names_fixed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    std::fs::write(dir.join("fit.toml"), BARE_ESTIMATE_FIT).unwrap();
    let out = camdl(dir, &["profile", "sir.camdl", "--fit", "fit.toml",
                           "--sweep", "beta=lin(0.2,0.4,2)",
                           "--particles", "20", "--iterations", "2", "--n-starts", "1",
                           "--rw-sd", "auto", "--fixed", "bta=0.3", "--seed", "1"]);
    assert!(!out.status.success());
    let e = stderr(&out);
    assert!(e.contains("unknown parameter 'bta' from --fixed"), "stderr: {e}");
}
