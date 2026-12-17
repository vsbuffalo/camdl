//! gh#1216: the flags of `camdlc check`, `camdlc inspect` and `camdlc doctest`.
//!
//! The flag parsing lives in `ocaml/bin/camdlc.ml`, the compiler's entry
//! point, which no OCaml test links, so these run the built compiler:
//!
//! - `inspect --help`, `doctest --help` and `render --help` print help and
//!   exit 0, as the error for an unknown flag and the Makefile tell the
//!   reader to run them;
//! - `inspect --ir`, which no report read, is refused as an unknown flag;
//! - `--count` with `--transitions` prints counts, and with `--transition NAME`
//!   counts only the declarations that name matches.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo_root() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../..").canonicalize().unwrap()
}

/// The real camdlc built by the OCaml frontend (`make build-ocaml`), run
/// directly so the runtime/compiler version handshake is not in play.
fn camdlc() -> Option<PathBuf> {
    let cc = repo_root().join("ocaml/_build/default/bin/camdlc.exe");
    if cc.exists() {
        Some(cc)
    } else {
        eprintln!("skipping: camdlc not built at {} (run `make build-ocaml`)", cc.display());
        None
    }
}

const SIR: &str = "time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate in [0.001, 2.0]
  gamma : rate in [0.001, 1.0]
}
transitions {
  infection : S --> I @ beta * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init {
  S = 990
  I = 10
}
simulate { from = 0 'days
  to = 50 'days }
";

fn run(cc: &Path, args: &[&str]) -> Output {
    Command::new(cc)
        .args(args)
        .env("NO_COLOR", "1")
        .output()
        .expect("spawn camdlc")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn all_output(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

fn write(dir: &Path, name: &str, text: &str) -> String {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p.to_str().unwrap().to_string()
}

#[test]
fn subcommands_take_help() {
    let Some(cc) = camdlc() else { return };
    let o = run(&cc, &["inspect", "--help"]);
    assert!(o.status.success(), "inspect --help: {}", all_output(&o));
    assert!(stdout(&o).contains("--transitions"), "inspect --help lists no flags: {}", stdout(&o));

    let o = run(&cc, &["doctest", "--help"]);
    assert!(o.status.success(), "doctest --help: {}", all_output(&o));
    assert!(stdout(&o).contains("--gate"), "doctest --help lists no flags: {}", stdout(&o));

    let o = run(&cc, &["render", "--help"]);
    assert!(o.status.success(), "render --help: {}", all_output(&o));
    assert!(stdout(&o).contains("--format"), "render --help lists no flags: {}", stdout(&o));
}

#[test]
fn inspect_refuses_ir_flag() {
    let Some(cc) = camdlc() else { return };
    let dir = tempfile::tempdir().unwrap();
    let model = write(dir.path(), "sir.camdl", SIR);
    let o = run(&cc, &["inspect", &model, "--ir"]);
    assert!(!o.status.success(), "--ir accepted: {}", all_output(&o));
    assert!(all_output(&o).contains("unknown flag '--ir'"), "{}", all_output(&o));
}

#[test]
fn count_wins_and_is_narrowed_by_the_name() {
    let Some(cc) = camdlc() else { return };
    let dir = tempfile::tempdir().unwrap();
    let model = write(dir.path(), "sir.camdl", SIR);

    let o = run(&cc, &["inspect", &model, "--transitions", "--count"]);
    assert!(o.status.success(), "{}", all_output(&o));
    let out = stdout(&o);
    assert!(out.contains("all combos"), "--transitions --count printed no counts:\n{out}");
    assert!(!out.contains('@'), "--transitions --count printed rates:\n{out}");

    let o = run(&cc, &["inspect", &model, "--transition", "infection", "--count"]);
    assert!(o.status.success(), "{}", all_output(&o));
    let out = stdout(&o);
    assert!(out.contains("infection"), "the named transition is missing:\n{out}");
    assert!(!out.contains("recovery"), "--transition infection --count counted recovery:\n{out}");
}

/// gh#1455: `inspect --parameters --format json` emits a machine-readable array
/// with each parameter's kind, declared bounds, domain, search scale, runtime
/// transform tag, symbol, and description — matching the runtime's kind support
/// and transform rules.
#[test]
fn inspect_parameters_json_reports_kind_bounds_domain_and_search_scale() {
    let Some(cc) = camdlc() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = r#"time_unit = 'days
compartments { S, I, R }
parameters {
  #' Basic reproduction number.
  #' @symbol R_0
  R0 : positive
  #' Seasonal amplitude.
  #' @symbol a
  amplitude : probability
  #' Imported infections.
  #' @symbol \iota
  iota : count in [0, 50]
  beta : rate in [0.05, 1.0]
  delta : real
  lat : duration
  t_peak : instant
}
transitions {
  infection : S --> I @ beta * (1 + amplitude * cos(2 * 3.14159 * (t - t_peak) / (365 'days))) * (R0 / R0) * (1 + 0 * delta) * S * (I + iota) / (S + I + R)
  recovery  : I --> R @ (1 / lat) * I
}
init {
  S = 990
  I = 10
}
simulate { from = 0 'days  to = 50 'days }
"#;
    let model = write(dir.path(), "params.camdl", src);

    let o = run(&cc, &["inspect", &model, "--parameters", "--format", "json"]);
    assert!(o.status.success(), "inspect --parameters --format json: {}", all_output(&o));
    let rows: serde_json::Value =
        serde_json::from_str(&stdout(&o)).expect("valid JSON array");
    let arr = rows.as_array().expect("top-level JSON array");
    let by_name = |n: &str| -> &serde_json::Value {
        arr.iter()
            .find(|v| v["name"].as_str() == Some(n))
            .unwrap_or_else(|| panic!("missing parameter `{n}` in:\n{rows:#}"))
    };

    // Unbounded positive: domain [0, null], log scale / lower_bounded transform.
    let r0 = by_name("R0");
    assert_eq!(r0["kind"], "positive");
    assert_eq!(r0["declared_bounds"], serde_json::Value::Null);
    assert_eq!(r0["domain"], serde_json::json!([0.0, null]));
    assert_eq!(r0["search_scale"], "log");
    assert_eq!(r0["transform"], "lower_bounded");
    assert_eq!(r0["symbol"], "R_0");
    assert_eq!(r0["description"], "Basic reproduction number.");

    // Unbounded probability: domain [0, 1], logit scale / interval transform.
    let amp = by_name("amplitude");
    assert_eq!(amp["kind"], "probability");
    assert_eq!(amp["declared_bounds"], serde_json::Value::Null);
    assert_eq!(amp["domain"], serde_json::json!([0.0, 1.0]));
    assert_eq!(amp["search_scale"], "logit");
    assert_eq!(amp["transform"], "interval");
    assert_eq!(amp["symbol"], "a");
    assert_eq!(amp["description"], "Seasonal amplitude.");

    // Bounded count with lo == 0: domain [0, 50], linear logit / interval transform.
    let iota = by_name("iota");
    assert_eq!(iota["kind"], "count");
    assert_eq!(iota["declared_bounds"], serde_json::json!([0.0, 50.0]));
    assert_eq!(iota["domain"], serde_json::json!([0.0, 50.0]));
    assert_eq!(iota["search_scale"], "logit");
    assert_eq!(iota["transform"], "interval");
    assert_eq!(iota["symbol"], "\\iota");
    assert_eq!(iota["description"], "Imported infections.");

    // Bounded positive rate with lo > 0: log_logit / log_interval transform.
    let beta = by_name("beta");
    assert_eq!(beta["kind"], "rate");
    assert_eq!(beta["declared_bounds"], serde_json::json!([0.05, 1.0]));
    assert_eq!(beta["domain"], serde_json::json!([0.05, 1.0]));
    assert_eq!(beta["search_scale"], "log_logit");
    assert_eq!(beta["transform"], "log_interval");
    assert_eq!(beta["symbol"], serde_json::Value::Null);
    assert_eq!(beta["description"], serde_json::Value::Null);

    // Unbounded real: domain [null, null], identity.
    let delta = by_name("delta");
    assert_eq!(delta["kind"], "real");
    assert_eq!(delta["declared_bounds"], serde_json::Value::Null);
    assert_eq!(delta["domain"], serde_json::json!([null, null]));
    assert_eq!(delta["search_scale"], "identity");
    assert_eq!(delta["transform"], "identity");

    // Unbounded duration: [0, null], log / lower_bounded.
    let lat = by_name("lat");
    assert_eq!(lat["kind"], "duration");
    assert_eq!(lat["domain"], serde_json::json!([0.0, null]));
    assert_eq!(lat["search_scale"], "log");
    assert_eq!(lat["transform"], "lower_bounded");

    // Unbounded instant: [null, null], identity.
    let tp = by_name("t_peak");
    assert_eq!(tp["kind"], "instant");
    assert_eq!(tp["domain"], serde_json::json!([null, null]));
    assert_eq!(tp["search_scale"], "identity");
    assert_eq!(tp["transform"], "identity");

    // `--format=json` produces identical output.
    let o_eq = run(&cc, &["inspect", &model, "--parameters", "--format=json"]);
    assert!(o_eq.status.success(), "{}", all_output(&o_eq));
    assert_eq!(stdout(&o_eq), stdout(&o));

    // `--format text` prints text.
    let o_txt = run(&cc, &["inspect", &model, "--parameters", "--format", "text"]);
    assert!(o_txt.status.success(), "{}", all_output(&o_txt));
    assert!(stdout(&o_txt).contains("declared parameters"));

    // Invalid format and `--format json` on another report are refused cleanly.
    let o_bad = run(&cc, &["inspect", &model, "--parameters", "--format", "yaml"]);
    assert!(!o_bad.status.success());
    assert!(all_output(&o_bad).contains("unknown --format 'yaml'"));

    let o_wrong = run(&cc, &["inspect", &model, "--summary", "--format", "json"]);
    assert!(!o_wrong.status.success());
    assert!(all_output(&o_wrong).contains("supported only with --parameters"));
}
