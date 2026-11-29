//! `algorithm = "mh"` on `backend = "ode"`: Metropolis-Hastings over the
//! deterministic ODE likelihood
//! (`docs/dev/proposals/2026-06-15-ode-gradient-inference.md`).
//!
//! Each recovery test writes a small SIR, simulates synthetic observations at
//! a known beta on the ODE backend, runs an `mh` + `ode` fit from a start far
//! from the truth, and checks that the posterior mean is finite, in bounds
//! and moved toward the truth. That covers the whole path: the
//! `Algorithm::Mh` config variant, the dispatch arm, and the ODE likelihood
//! (`sim::inference::ode_loglik::compute_ode_loglik`) that `pmmh::run_method`
//! calls for `mh`. A chain that never moves, or degenerates to a bound, fails
//! the band.
//!
//! The tests run the release `camdl` binary and return early, passing, when it
//! or `camdlc.exe` is missing.

use std::path::{Path, PathBuf};
use std::process::Command;

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    Path::new(&manifest).join("../../target/release/camdl")
}

fn camdlc() -> Option<PathBuf> {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").ok()?;
    let p = Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe");
    if p.exists() { Some(p) } else { None }
}

struct TempDir(PathBuf);
impl TempDir { fn path(&self) -> &Path { &self.0 } }
impl Drop for TempDir { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
fn tempdir(tag: &str) -> TempDir {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let base = std::env::temp_dir().join(format!(
        "camdl_mhode_{}_{}_{}", tag, std::process::id(), ns));
    std::fs::create_dir_all(&base).unwrap();
    TempDir(base)
}

const TRUE_BETA: f64 = 0.8;
// Below the truth (0.8), not above. A start above it (e.g. 1.8, R0 = 6) burns
// the epidemic out: I(t) reaches exactly 0 well before the data end, so
// prevalence data with late cases scores -inf at the start, and the fit
// refuses a chain that starts at -inf (gh#226). 0.4 (R0 = 1.33) is a
// sustained but weak epidemic that keeps prevalence above 0, so the starting
// log-likelihood is finite and the chain climbs toward 0.8 from far away.
const START_BETA: f64 = 0.4;
/// Warm-up steps discarded from the posterior. Interpolated into the fit.toml
/// below and passed to `beta_samples`, so the two agree.
const BURN_IN: usize = 400;

/// SIR with a weakly-informative `~` prior on beta; gamma + N0 fixed. R0 ≈ 2.7
/// over 60 days gives a clear epidemic, so the observations identify beta well.
/// `projected` selects the observation projection (the state `I` or
/// `incidence(infection)`), which is the only thing the two recovery tests
/// differ in. Returns the compiled IR path.
fn write_model_proj(dir: &Path, camdl: &Path, projected: &str, integ: &str) -> PathBuf {
    // Only an interval (incidence) stream states what each row covers; a
    // prevalence stream must not (E348). The cadence is the emit_schedule's.
    let covers = if projected.starts_with("incidence(") {
        "    covers        = closing_at(time, 2 'days)\n"
    } else {
        ""
    };
    let src = format!(r#"
time_unit = 'days
compartments {{ S, I, R }}
parameters {{
  beta  : rate  in [0.05, 5.0] ~ log_normal(mu = 0.0, sigma = 1.0)
  gamma : rate  in [0.01, 1.0]
  N0    : count in [100, 100000]
}}
transitions {{
  infection : S --> I @ beta * S * I / N0
  recovery  : I --> R @ gamma * I
}}
observations {{
  cases {{
    columns       {{ time : time, cases : count }}
{covers}    projected     = {projected}
    emit_schedule = every 2 'days
    cases ~ poisson(rate = projected)
  }}
}}
init {{ S = 9990  I = 10 }}
simulate {{ from = 0 'days  to = 60 'days  {integ} }}
"#);
    let model_path = dir.join("sir.camdl");
    std::fs::write(&model_path, &src).unwrap();
    let ir_path = dir.join("sir.ir.json");
    let out = Command::new(camdl).env_remove("CLICOLOR_FORCE").arg(&model_path).output().unwrap();
    assert!(out.status.success(),
        "camdlc failed: {}", String::from_utf8_lossy(&out.stderr));
    std::fs::write(&ir_path, &out.stdout).unwrap();
    ir_path
}

/// Walk `dir` for every file named `name`.
fn find_named(dir: &Path, name: &str) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(entries) = std::fs::read_dir(&d) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() { stack.push(p); }
                else if p.file_name().and_then(|n| n.to_str()) == Some(name) {
                    found.push(p);
                }
            }
        }
    }
    found
}

/// Walk `dir` for every `trace.tsv`. The mh method writes one per chain at
/// `<method_dir>/chain_<N>/trace.tsv`.
fn find_traces(dir: &Path) -> Vec<PathBuf> {
    find_named(dir, "trace.tsv")
}

/// Post-burn-in beta samples from a trace.tsv. Columns are
/// `step, log_likelihood, log_posterior, accepted, <params...>`; the beta and
/// step columns are resolved by header name, not position. The trace also
/// carries warm-up rows (`step < burn_in`), which are filtered out: the
/// posterior mean is over the post-burn-in tail only.
fn beta_samples(trace: &Path, burn_in: usize) -> Vec<f64> {
    let text = std::fs::read_to_string(trace).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let header = lines.next().expect("trace header");
    let cols: Vec<&str> = header.split('\t').collect();
    let beta_col = cols.iter().position(|h| *h == "beta")
        .unwrap_or_else(|| panic!("no `beta` column in trace header: {header}"));
    let step_col = cols.iter().position(|h| *h == "step")
        .unwrap_or_else(|| panic!("no `step` column in trace header: {header}"));
    lines.filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        let step: usize = f.get(step_col)?.parse().ok()?;
        if step < burn_in { return None; }  // warm-up: not a posterior draw
        f.get(beta_col)?.parse::<f64>().ok()
    }).collect()
}

/// The recovery harness: write the SIR with the given observation
/// `projected`, simulate synthetic data at `TRUE_BETA` on the ODE backend, run
/// an `mh` + `ode` fit from `START_BETA`, and return (posterior beta mean, out
/// dir, tmp guard, the fit's stderr). The caller keeps the tmp guard alive.
/// Returns `None` when the release binary or camdlc is missing, so the test
/// returns early.
fn recover_beta(tag: &str, projected: &str) -> Option<(f64, PathBuf, TempDir, String)> {
    recover_beta_integ(tag, projected, "")
}

/// As `recover_beta`, but with an explicit `simulate {}` integrator clause
/// (e.g. `integrator = rk45 { atol = 1e-8  rtol = 1e-6 }`). The clause applies
/// to both the synthetic data generation and the fit (`compute_ode_loglik`
/// reads the model's declared integrator), so this drives rk45 through the
/// whole fit path.
fn recover_beta_integ(
    tag: &str,
    projected: &str,
    integ: &str,
) -> Option<(f64, PathBuf, TempDir, String)> {
    let bin = camdl_bin();
    if !bin.exists() || camdlc().is_none() {
        eprintln!("skip: release camdl / camdlc.exe missing (run `make build`)");
        return None;
    }
    let tmp = tempdir(tag);
    let ir = write_model_proj(tmp.path(), &camdlc().unwrap(), projected, integ);

    let truth = tmp.path().join("truth.toml");
    std::fs::write(&truth, format!("beta = {TRUE_BETA}\ngamma = 0.3\nN0 = 10000\n")).unwrap();
    let data = tmp.path().join("cases.tsv");
    let sim = Command::new(&bin).env_remove("CLICOLOR_FORCE")
        .env("CAMDL_STORE", tmp.path().join("camdl-store"))
        .args(["simulate"]).arg(&ir)
        .args(["--params"]).arg(&truth)
        .args(["--backend", "ode", "--dt", "1", "--seed", "1", "--obs-only"]).arg(&data)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .output().unwrap();
    assert!(sim.status.success(),
        "simulate (data gen) failed: {}", String::from_utf8_lossy(&sim.stderr));
    assert!(data.exists(), "synthetic data not written");

    let out = tmp.path().join("out");
    let fit_toml = tmp.path().join("fit.toml");
    std::fs::write(&fit_toml, format!(r#"
store = "{out}"

[model]
camdl = "{ir}"

[data.observations]
cases = "{data}"

[estimate]
beta = {{ bounds = [0.05, 5.0], start = {START_BETA} }}

[fixed]
gamma = 0.3
N0 = 10000

[method]
algorithm = "mh"
backend = "ode"
starts = "single"
chains = 2
iterations = 1500
burn_in = {burn_in}
"#, out = out.display(), ir = ir.display(), data = data.display(), burn_in = BURN_IN)).unwrap();

    let run = Command::new(&bin).env_remove("CLICOLOR_FORCE")
        .args(["fit", "run"]).arg(&fit_toml)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .output().unwrap();
    let stderr = String::from_utf8_lossy(&run.stderr).into_owned();
    assert!(run.status.success(), "mh+ode `fit run` must succeed (exit 0):\n{stderr}");

    let traces = find_traces(&out);
    assert!(!traces.is_empty(), "no chain trace.tsv produced under {}", out.display());
    let betas: Vec<f64> = traces.iter().flat_map(|t| beta_samples(t, BURN_IN)).collect();
    assert!(betas.len() >= 100,
        "too few post-burn-in beta samples ({}) — the mh chains didn't run", betas.len());
    let mean = betas.iter().sum::<f64>() / betas.len() as f64;
    Some((mean, out, tmp, stderr))
}

#[test]
fn mh_ode_recovers_known_beta() {
    let Some((mean, out, _tmp, stderr)) = recover_beta("recovery", "I") else { return };

    assert!(mean.is_finite() && (0.05..=5.0).contains(&mean),
        "posterior beta mean {mean} not finite/in-bounds");
    // Moved from the start (`START_BETA`) toward the truth (0.8): a generous
    // band that catches a stuck or degenerate chain without being flaky.
    assert!((0.45..=1.35).contains(&mean),
        "mh+ode did not recover beta: posterior mean {mean:.3} (truth {TRUE_BETA}, \
         start {START_BETA}). Expected the chain to move from {START_BETA} toward \
         {TRUE_BETA}; a mean near {START_BETA} means it never moved, near a bound \
         means it degenerated.");

    // gh#52, gh#227: the deterministic ODE dt-check runs on the mh path and
    // writes a verdict to fit_state.toml. The defect was an mh path that wrote
    // `dt_check: None`, so the check never ran.
    let states = find_named(&out, "fit_state.toml");
    assert!(!states.is_empty(), "no fit_state.toml produced under {}", out.display());
    let any_dt_check = states.iter()
        .filter_map(|p| std::fs::read_to_string(p).ok())
        .any(|t| t.contains("[dt_check]"));
    assert!(any_dt_check,
        "mh+ode fit_state.toml has no [dt_check] block — the ODE dt-check did \
         not run on the mh path (regression: gh#227 wiring).");

    // gh#901: the convergence summary names the method that wrote it. `mh`
    // shares the PMMH runner and gets its own `mh_summary.json`; the defect was
    // a runner that wrote the label `pmmh` into it. The key is `method`, so a
    // wrong value contradicts the file's name.
    let summaries = find_named(&out, "mh_summary.json");
    assert!(!summaries.is_empty(),
        "an mh method leaf must write mh_summary.json under {}", out.display());
    let text = std::fs::read_to_string(&summaries[0]).expect("read mh_summary.json");
    let v: serde_json::Value = serde_json::from_str(&text).expect("parse mh_summary.json");
    assert_eq!(v["method"], serde_json::json!("mh"),
        "mh_summary.json must name `mh`, not the runner it shares:\n{text}");
    assert!(v.get("stage").is_none(),
        "and must not carry the old `stage` key (gh#901):\n{text}");

    // gh#909: the lines a user reads name `mh` too. The defect was a runner
    // that printed "pmmh complete in … (N PF evaluations …)" on a path that
    // runs no particle filter, and named `pmmh` in its opening line, error
    // prefixes and `diagnostics.json` entries as well.
    let done = stderr.lines().find(|l| l.contains(" complete in "))
        .unwrap_or_else(|| panic!("no completion line on stderr:\n{stderr}"));
    assert!(done.starts_with("mh complete in ") && done.contains("ODE likelihood evaluations")
            && !done.contains("PF"),
        "the completion line must name mh and its ODE evaluations: {done}");
    assert!(!stderr.lines().any(|l| l.starts_with("pmmh")),
        "no stderr line of an mh run may name pmmh:\n{stderr}");
    for diag in find_named(&out, "diagnostics.json") {
        let raw = std::fs::read_to_string(&diag).unwrap();
        let entries: serde_json::Value = serde_json::from_str(&raw).unwrap();
        for e in entries.as_array().into_iter().flatten() {
            assert_eq!(e["method"], serde_json::json!("mh"),
                "diagnostics.json entries name the method that ran: {e}");
        }
    }
}

/// gh#166: the same recovery, but the observation projects
/// `incidence(infection)`, so the fit scores through the augmented
/// per-interval flow that `compute_ode_loglik` sums from `snapshot.flows`.
/// Recovering beta from incidence data checks that the ODE likelihood
/// consumes the augmented flow, and that incidence scoring (sum the
/// per-interval flows, fold, score) works.
#[test]
fn mh_ode_recovers_known_beta_from_incidence() {
    let Some((mean, _out, _tmp, _)) = recover_beta("incidence", "incidence(infection)") else { return };

    assert!(mean.is_finite() && (0.05..=5.0).contains(&mean),
        "incidence posterior beta mean {mean} not finite/in-bounds");
    assert!((0.45..=1.35).contains(&mean),
        "mh+ode did not recover beta from INCIDENCE observations: posterior mean \
         {mean:.3} (truth {TRUE_BETA}, start {START_BETA}). A failure here means the \
         augmented incidence is not flowing correctly through compute_ode_loglik.");
}

/// gh#166: rk45 through `camdl fit`. The same recovery, but the model declares
/// `integrator = rk45 { ... }`, so both the synthetic data generation and
/// `compute_ode_loglik` run the adaptive integrator. Recovering beta checks
/// that the inference path honours the declared integrator (it reads
/// `model.simulation.integrator`), not only forward `simulate`.
#[test]
fn mh_ode_recovers_known_beta_rk45() {
    let Some((mean, _out, _tmp, _)) = recover_beta_integ(
        "recovery_rk45",
        "I",
        "integrator = rk45 { atol = 1e-8  rtol = 1e-6 }",
    ) else { return };

    assert!(mean.is_finite() && (0.05..=5.0).contains(&mean),
        "rk45 mh+ode posterior beta mean {mean} not finite/in-bounds");
    assert!((0.45..=1.35).contains(&mean),
        "mh+ode on a model declaring `integrator = rk45` did not recover beta: \
         posterior mean {mean:.3} (truth {TRUE_BETA}, start {START_BETA}). A failure \
         here means rk45 is not honored on the fit path (compute_ode_loglik).");
}

/// `mh` scores the deterministic ODE skeleton, so every record of its
/// log-likelihood names that class, `ode_marginal`: `fit_state.toml`, and the
/// report `fit summary` builds from the leaf, as the chains' progress does
/// (`LoglikType::from(FitAlgorithm::Mh)`). A filter's `marginal` would
/// read as comparable to a PMMH or pfilter estimate on the chain-binomial
/// model, which it is not.
#[test]
fn mh_records_its_loglik_as_the_ode_marginal() {
    let Some((_, out, _tmp, _)) = recover_beta("loglik_type", "I") else { return };
    let states = find_named(&out, "fit_state.toml");
    assert_eq!(states.len(), 1, "one mh leaf under {}", out.display());
    let state: toml::Value = toml::from_str(&std::fs::read_to_string(&states[0]).unwrap()).unwrap();
    assert_eq!(state.get("loglik_type").and_then(|v| v.as_str()), Some("ode_marginal"),
        "fit_state.toml's loglik_type");

    let leaf = states[0].parent().unwrap();
    let summary = Command::new(camdl_bin()).env_remove("CLICOLOR_FORCE")
        .args(["fit", "summary"]).arg(leaf).args(["--format", "json"])
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_STORE", &out)
        .output().unwrap();
    assert!(summary.status.success(), "fit summary: {}", String::from_utf8_lossy(&summary.stderr));
    let doc: serde_json::Value = serde_json::from_slice(&summary.stdout).unwrap();
    assert_eq!(doc["methods"][0]["loglik_type"], serde_json::json!("ode_marginal"),
        "the report's loglik_type");
}
