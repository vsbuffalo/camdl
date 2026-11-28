//! `camdl simulate --allow-degenerate-rates` reports the operations it coerced
//! (gh#1360).
//!
//! Under the flag a rate operation with no defined value evaluates to 0, and
//! the command ends with an `eval-stats summary` giving how many times that
//! happened. The fixture's infection rate is `beta * S * S / (S + I)` and its
//! initial state has `S = I = 0`, so the rate divides by zero at every step of
//! the run. The summary must be printed on the default evaluation path, with
//! the count the string-keyed path (`CAMDL_EVAL_UNRESOLVED`) reports for the
//! same run.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn camdl_bin() -> PathBuf {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release/camdl");
    assert!(bin.exists(), "release camdl binary missing: {} — run `make build`", bin.display());
    bin
}

const MODEL: &str = r#"time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate in [0.1, 5.0]
  gamma : rate in [0.1, 5.0]
}
transitions {
  infection : S --> I @ beta * S * S / (S + I)
  recovery  : I --> R @ gamma * I
}
init { S = 0  I = 0  R = 5 }
simulate { from = 0 'days  to = 10 'days }
"#;

/// Run `camdl simulate` on the fixture in `dir` under `--allow-degenerate-rates`,
/// with `env` set.
fn simulate(dir: &Path, env: &[(&str, &str)]) -> Output {
    std::fs::write(dir.join("model.camdl"), MODEL).unwrap();
    let mut cmd = Command::new(camdl_bin());
    cmd.env_remove("CLICOLOR_FORCE")
        .env_remove("CAMDL_EVAL_UNRESOLVED")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_IR_CACHE_DIR", dir.join("irc"))
        .env("CAMDL_STORE", dir.join("out").join("camdl-store"))
        .current_dir(dir)
        .args([
            "simulate", "model.camdl", "--param", "beta=1.0", "--param", "gamma=0.5",
            "--seed", "1", "--stdout", "--allow-degenerate-rates",
        ]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn camdl")
}

fn text(o: &Output) -> String {
    format!(
        "status={:?}\nstdout:\n{}\nstderr:\n{}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// The `div_by_zero` count in the run's `eval-stats summary`, or `None` when
/// the command printed no summary.
fn div_by_zero(o: &Output) -> Option<u64> {
    let stderr = String::from_utf8_lossy(&o.stderr);
    let mut lines = stderr.lines().skip_while(|l| !l.contains("eval-stats summary"));
    lines.next()?;
    lines
        .find_map(|l| l.trim().strip_prefix("div_by_zero:").map(|n| n.trim().to_string()))
        .map(|n| n.parse().unwrap_or_else(|e| panic!("div_by_zero count {n:?}: {e}\n{}", text(o))))
}

#[test]
fn simulate_reports_coerced_divisions_alike_on_both_evaluation_paths() {
    let default_dir = tempfile::tempdir().unwrap();
    let unresolved_dir = tempfile::tempdir().unwrap();
    let default = simulate(default_dir.path(), &[]);
    let unresolved = simulate(unresolved_dir.path(), &[("CAMDL_EVAL_UNRESOLVED", "1")]);
    assert!(default.status.success(), "{}", text(&default));
    assert!(unresolved.status.success(), "{}", text(&unresolved));

    let reference = div_by_zero(&unresolved)
        .unwrap_or_else(|| panic!("the string-keyed path prints a summary:\n{}", text(&unresolved)));
    assert!(reference > 0, "the fixture divides by zero:\n{}", text(&unresolved));
    assert_eq!(
        div_by_zero(&default),
        Some(reference),
        "the default path must print the summary, with the string-keyed path's count:\n{}",
        text(&default),
    );
    assert_eq!(default.stdout, unresolved.stdout, "the two paths simulate the same trajectory");
}
