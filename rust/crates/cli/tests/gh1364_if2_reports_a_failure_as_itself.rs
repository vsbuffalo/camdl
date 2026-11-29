//! gh#1364. Two places in the IF2 driver must report a failure under its own
//! cause.
//!
//! When every chain's final estimate scores −∞, the driver scores the chains'
//! starts to decide between "the start is impossible" and "the perturbed
//! swarm left the feasible region". If the filter cannot run at a start (a
//! structural error), that error is the report; neither message about the
//! data applies, because the start was never scored.
//!
//! The start pre-flight of a spread rule aborts the fit on any error other
//! than a filter refusal. It calls the error structural only when
//! `SimError::is_structural` says so.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn camdl_bin() -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release/camdl");
    assert!(p.exists(), "release camdl binary missing: {} - run `make build-rust`", p.display());
    p
}

fn camdlc_bin() -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../ocaml/_build/default/bin/camdlc.exe");
    assert!(p.exists(), "camdlc missing: {} - run `make build-ocaml`", p.display());
    p
}

fn compile(camdlc: &Path, dir: &Path, model: &str) {
    std::fs::write(dir.join("m.camdl"), model).unwrap();
    let out = Command::new(camdlc).env_remove("CLICOLOR_FORCE").arg(dir.join("m.camdl")).output().unwrap();
    assert!(out.status.success(), "camdlc: {}", String::from_utf8_lossy(&out.stderr));
    std::fs::write(dir.join("m.ir.json"), &out.stdout).unwrap();
}

fn camdl(dir: &Path, args: &[&str]) -> Output {
    Command::new(camdl_bin()).env_remove("CLICOLOR_FORCE")
        .args(args).current_dir(dir).env("CAMDL_SKIP_VERSION_CHECK", "1").output().unwrap()
}

/// The initial prevalence is `scale·a²` and a binomial count is observed out
/// of it, so a value of `a` whose prevalence is below an observed count
/// scores −∞. Both are symmetric in `a`.
const START_MODEL: &str = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  a     : real  in [-3.0, 3.0]
  gamma : rate  in [0.01, 1.0]
  scale : count in [1.0, 1000.0]
}
transitions {
  infection : S --> I @ a * a * 1 'per_day * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
observations {
  cases {
    columns       { time : time, cases : count }
    projected     = I
    emit_schedule = every 0.001 'days
    cases ~ binomial(n = projected, p = 0.5)
  }
}
init { S = 900  I = scale * a * a }
simulate { from = 0 'days  to = 30 'days }
"#;

/// Five observations one step apart, then one 30 days later. The last
/// window is 30,000 steps per particle.
const START_DATA: &str = "time\tcases\n0.001\t41\n0.002\t39\n0.003\t42\n0.004\t40\n0.005\t38\n30\t10\n";

/// The clean evaluation's particle count: 400,000 × 30,000 steps is 1.2e10
/// particle-steps for the last window, over the filter's budget of 1e10
/// (`sim::inference::degeneracy::ITER_BUDGET`), which is checked before the
/// window is propagated. IF2's own 200 particles stay far under it.
const CLEAN_EVAL_PARTICLES: usize = 400_000;

const START_FIT: &str = r#"store = "out"
[model]
camdl = "m.ir.json"
[data.observations]
cases = "cases.tsv"
[estimate]
a = { start = 0.9 }
[fixed]
gamma = 0.3
scale = 100
[config]
dt = 0.001
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 1
particles = 200
iterations = 10
cooling = 0.9
starts = "single"
[method.loglik_eval]
n_particles = 400000
n_replicates = 1
[method.perturbation]
a = 0.6666666666666666
"#;

/// The start a = 0.9 is feasible (the filter gives it a finite
/// log-likelihood at 2,000 particles), and at the clean evaluation's particle
/// count the filter refuses it for the compute budget, a structural error. A
/// step of 2/3 in `a`'s transformed coordinate spreads the swarm over both
/// signs, so its mean lands near a = 0, where the prevalence is below the
/// observed counts: the final estimate scores −∞ in the first three windows
/// and the filter stops there, before the window that exceeds the budget.
/// That path depends on the seed: the test uses seed 2, and at some other
/// seeds the final estimate is feasible and the clean evaluation itself
/// reports the budget, which the second assertion on the fit's stderr
/// detects. The driver then scores the start, and the budget error is what
/// it must report.
#[test]
fn a_start_the_filter_cannot_run_at_is_reported_as_that_error() {
    let camdlc = camdlc_bin();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    compile(&camdlc, dir, START_MODEL);
    std::fs::write(dir.join("cases.tsv"), START_DATA).unwrap();
    std::fs::write(dir.join("fit.toml"), START_FIT).unwrap();
    std::fs::write(dir.join("start.toml"), "a = 0.9\ngamma = 0.3\nscale = 100\n").unwrap();

    // Control: the data do not rule the start out.
    let pf = camdl(dir, &["pfilter", "m.ir.json", "--fit", "fit.toml", "--params", "start.toml",
        "--particles", "2000", "--seed", "2", "--no-store"]);
    assert!(pf.status.success(), "pfilter at the start: {}", String::from_utf8_lossy(&pf.stderr));
    let start_ll: f64 = String::from_utf8_lossy(&pf.stdout).trim().parse().expect("pfilter prints the log-likelihood");
    assert!(start_ll.is_finite(), "the start must be feasible, got {start_ll}");

    // Control: at the clean evaluation's particle count the filter refuses
    // the start for the budget (exit status 3).
    let particles = CLEAN_EVAL_PARTICLES.to_string();
    let pf = camdl(dir, &["pfilter", "m.ir.json", "--fit", "fit.toml", "--params", "start.toml",
        "--particles", &particles, "--seed", "2", "--no-store"]);
    let pf_err = String::from_utf8_lossy(&pf.stderr);
    assert!(!pf.status.success() && pf_err.contains("PFIterationBudget"),
        "the filter must refuse the start for the budget at {particles} particles:\n{pf_err}");

    let fit = camdl(dir, &["fit", "run", "fit.toml", "--seed", "2", "--force", "--progress", "none", "--no-dt-check"]);
    let err = String::from_utf8_lossy(&fit.stderr);
    assert!(!fit.status.success(), "every final estimate is -inf, so the fit refuses:\n{err}");
    // The failure came from scoring the start, not from the clean evaluation
    // of the final estimate, which reports the same budget under its own name.
    assert!(!err.contains("loglik-eval: structural error"),
        "the final estimate must score -inf for this test to reach the start:\n{err}");
    assert!(err.contains("could not run at chain 0's start"),
        "the refusal must say the filter could not run at the start:\n{err}");
    assert!(err.contains("compute budget exceeded"),
        "the refusal must carry the filter's own error:\n{err}");
    assert!(!err.contains("starting values sit in an impossible region"),
        "the start was not scored; it must not be called impossible:\n{err}");
    assert!(!err.contains("Initial log-likelihood is -inf at starting parameters"),
        "the start was not scored; no finding may say it scored -inf:\n{err}");
    assert!(!err.contains("the perturbed swarm is not"),
        "the start was not scored; it must not be called feasible either:\n{err}");
}

/// Infection is at rate `a·S·I/N`, negative for a < 0.
const PREFLIGHT_MODEL: &str = r#"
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
    cases ~ binomial(n = projected, p = 0.5)
  }
}
init { S = 990  I = 10 }
simulate { from = 0 'days  to = 5 'days }
"#;

const PREFLIGHT_DATA: &str = "time\tcases\n1\t4\n2\t7\n3\t9\n4\t12\n5\t15\n";

fn preflight_fit(dt: &str) -> String {
    format!(r#"store = "out"
[model]
camdl = "m.ir.json"
[data.observations]
cases = "cases.tsv"
[estimate]
a = {{}}
[fixed]
gamma = 0.3
[config]
dt = {dt}
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 4
particles = 200
iterations = 10
cooling = 0.9
starts = "lhs"
[method.perturbation]
a = 0.03
"#)
}

/// Latin-hypercube starts over a ∈ [−3, 3] put a chain at a < 0, where the infection rate is negative: `NegativePropensity`, which
/// `SimError::is_structural` classes as depending on the parameter values.
/// The pre-flight still aborts the fit, and names the error and the start
/// without calling it structural. A step of 1e-9 days makes the first window
/// cost 2e11 particle-steps at every start, over the budget: that error is
/// structural and keeps the word.
#[test]
fn the_start_preflight_says_structural_only_for_a_structural_error() {
    let camdlc = camdlc_bin();
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    compile(&camdlc, dir, PREFLIGHT_MODEL);
    std::fs::write(dir.join("cases.tsv"), PREFLIGHT_DATA).unwrap();
    let run = |dt: &str| {
        std::fs::write(dir.join("fit.toml"), preflight_fit(dt)).unwrap();
        camdl(dir, &["fit", "run", "fit.toml", "--seed", "2", "--force", "--progress", "none", "--no-dt-check"])
    };

    let negative = run("1.0");
    let err = String::from_utf8_lossy(&negative.stderr);
    assert!(!negative.status.success(), "a start with a negative rate cannot run:\n{err}");
    assert!(err.contains("start pre-flight failed") && err.contains("negative propensity"),
        "the pre-flight must report the negative rate:\n{err}");
    assert!(!err.contains("structural"),
        "a negative rate at one start is not a structural error:\n{err}");
    assert!(err.contains("at its drawn start (a=-"),
        "the pre-flight must name the start the error was raised at:\n{err}");

    let budget = run("0.000000001");
    let err = String::from_utf8_lossy(&budget.stderr);
    assert!(!budget.status.success(), "the budget refuses every start:\n{err}");
    assert!(err.contains("start pre-flight failed with structural error")
        && err.contains("compute budget exceeded"),
        "the budget is a structural error and must be reported as one:\n{err}");
}
