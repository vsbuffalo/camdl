//! `camdl profile --fit fit.toml` must apply the fit config's own scenario.
//!
//! A profile that read `[estimate]`, `[fixed]` and `[data]` from the fit
//! config but not its top-level `scenario` / `enable` / `disable` would
//! profile the unmodified model under a config naming a scenario. `profile`
//! combines the config's selection with `--scenario` / `--enable` /
//! `--disable` by one rule (`util::combine_fit_scenario`): either alone
//! selects, both must name the same scenario, anything else is refused.
//!
//! Scenario `Z` sets `N0 = 5000`. Runs under a scenario use a fit config whose
//! `[fixed]` does not pin `N0`, so the scenario supplies it; the no-scenario
//! run pins `[fixed] N0 = 1000`. The assertions read the resolved `N0` each
//! cell's `provenance.json` records, and the cell log-likelihoods. Only `beta` is
//! given a random-walk scale, so `N0` is neither estimated nor focal. A config
//! that pins `N0` to another value under a scenario that sets it names two
//! values for one parameter and is refused (run spec §1.3).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .expect("CARGO_MANIFEST_DIR set under cargo test");
    let p = Path::new(&manifest).join("../../target/release/camdl");
    assert!(
        p.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test` (gh#105)",
        p.display()
    );
    p
}

fn camdlc_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .expect("CARGO_MANIFEST_DIR set under cargo test");
    let p = Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe");
    assert!(p.exists(), "camdlc.exe missing: {} - run `make build`", p.display());
    p
}

struct Tmp(PathBuf);
impl Tmp {
    fn path(&self) -> &Path { &self.0 }
}
impl Drop for Tmp {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

fn tempdir(tag: &str) -> Tmp {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let base = std::env::temp_dir().join(format!(
        "camdl_profile_fit_scenario_{}_{}_{}", tag, std::process::id(), ns));
    std::fs::create_dir_all(&base).unwrap();
    Tmp(base)
}

const MODEL: &str = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : rate  in [0.0, 1.0]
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
    projected  = I
    emit_schedule = every 1 'days
    cases ~ poisson(rate = projected)
  }
}
init { S = 990  I = 10 }
simulate { from = 0 'days  to = 6 'days }
interventions {
  vax : transfer(fraction = 0.9, from = S, to = R) at [2]
}
scenarios {
  Z { set = { N0 = 5000 } }
  W { set = { N0 = 2000 } }
}
"#;

const CASES_TSV: &str = "time\tcases\n1\t10\n2\t11\n3\t10\n4\t12\n5\t11\n6\t10\n";

/// Model, data and a fit config `<name>.toml` in `dir`; `top` is spliced in
/// above `[model]` (e.g. `scenario = "Z"`). `[fixed]` pins `N0` to `n0`
/// (`None`: not pinned, so a scenario supplies it).
fn setup(dir: &Path, name: &str, n0: Option<f64>, top: &str) -> (PathBuf, PathBuf) {
    let model_src = dir.join("m.camdl");
    std::fs::write(&model_src, MODEL).unwrap();
    let out = Command::new(camdlc_bin()).env_remove("CLICOLOR_FORCE").arg(&model_src).output().unwrap();
    assert!(out.status.success(),
        "camdlc failed: {}", String::from_utf8_lossy(&out.stderr));
    let ir = dir.join("m.ir.json");
    std::fs::write(&ir, &out.stdout).unwrap();
    let data = dir.join("cases.tsv");
    std::fs::write(&data, CASES_TSV).unwrap();
    let fit = dir.join(format!("{name}.toml"));
    std::fs::write(&fit, format!(r#"{top}
[model]
camdl = "{ir}"
[data.observations]
cases = "{data}"
[estimate]
beta  = {{ bounds = [0.01, 1.0], start = 0.3 }}
gamma = {{ bounds = [0.01, 1.0], start = 0.1 }}
[fixed]
{n0}
"#, ir = ir.display(), data = data.display(),
    n0 = n0.map(|v| format!("N0 = {v}")).unwrap_or_default())).unwrap();
    (ir, fit)
}

/// Run `camdl profile` with `cwd` as the working directory and `cwd/store`
/// as its run store.
fn profile(cwd: &Path, ir: &Path, fit: &Path, extra: &[&str]) -> Output {
    std::fs::create_dir_all(cwd).unwrap();
    Command::new(camdl_bin()).env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_STORE", cwd.join("store"))
        .current_dir(cwd)
        .args(["profile", &ir.to_string_lossy(), "--fit", &fit.to_string_lossy()])
        .args(["--sweep", "gamma=0.1,0.5", "--particles", "50", "--iterations", "3",
               "--n-starts", "1", "--rw-sd", "beta=0.02", "--seed", "1"])
        .args(extra)
        .output()
        .expect("spawn camdl profile")
}

fn ok(out: Output) -> Output {
    assert!(out.status.success(), "camdl profile failed:\n{}",
        String::from_utf8_lossy(&out.stderr));
    out
}

/// Every profile point folder under `cwd/store`, sorted by path.
fn cells(cwd: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![cwd.join("store")];
    while let Some(dir) = stack.pop() {
        if let Ok(b) = std::fs::read_to_string(dir.join("identity.json")) {
            let v: serde_json::Value = serde_json::from_str(&b).unwrap();
            if v["kind"] == "profile_point" {
                found.push(dir.clone());
            }
        }
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for e in entries.flatten() {
                if e.path().is_dir() && !e.file_name().to_string_lossy().starts_with('.') {
                    stack.push(e.path());
                }
            }
        }
    }
    found.sort();
    found
}

/// `(resolved N0, its source, best_loglik)` for each cell, in order of the
/// focal `gamma` value.
fn n0_and_loglik(cwd: &Path) -> Vec<(f64, String, f64)> {
    let mut rows: Vec<(f64, f64, String, f64)> = cells(cwd).iter().map(|p| {
        let read = |f: &str| -> serde_json::Value {
            serde_json::from_slice(&std::fs::read(p.join(f)).unwrap()).unwrap()
        };
        let focal = read("identity.json")["identity"]["focal"]["gamma"].as_f64().unwrap();
        let prov = read("provenance.json");
        let n0 = &prov["provenance"]["parameters_provenance"]["N0"];
        (focal,
         n0["value"].as_f64().unwrap_or_else(|| panic!("no N0 value in {}", p.display())),
         n0["source"].as_str().unwrap().to_string(),
         prov["best_loglik"].as_f64().unwrap())
    }).collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(rows.len(), 2, "expected two profile cells under {}", cwd.display());
    rows.into_iter().map(|(_, a, b, c)| (a, b, c)).collect()
}

#[test]
fn config_scenario_is_applied() {
    let tmp = tempdir("cfg");
    let (ir, pinned) = setup(tmp.path(), "fit_pinned", Some(1000.0), "");
    let (_, plain) = setup(tmp.path(), "fit", None, "");
    let (_, with_z) = setup(tmp.path(), "fit_z", None, "scenario = \"Z\"");

    ok(profile(&tmp.path().join("none"), &ir, &pinned, &[]));
    ok(profile(&tmp.path().join("cfg"), &ir, &with_z, &[]));
    ok(profile(&tmp.path().join("flag"), &ir, &plain, &["--scenario", "Z"]));

    let none = n0_and_loglik(&tmp.path().join("none"));
    let cfg = n0_and_loglik(&tmp.path().join("cfg"));
    let flag = n0_and_loglik(&tmp.path().join("flag"));
    for (n0, source, _) in &none {
        assert_eq!((*n0, source.as_str()), (1000.0, "fit_toml_fixed"));
    }
    for (n0, source, _) in &cfg {
        assert_eq!((*n0, source.as_str()), (5000.0, "scenario"),
            "the fit config's `scenario = \"Z\"` must set N0 = 5000");
    }
    assert_eq!(cfg, flag,
        "the config's scenario and the same name on --scenario must profile identically");
    assert_ne!(cfg.iter().map(|r| r.2).collect::<Vec<_>>(),
               none.iter().map(|r| r.2).collect::<Vec<_>>(),
        "the scenario must move the cell log-likelihoods");
}

#[test]
fn flag_agreeing_with_the_config_scenario_runs() {
    let tmp = tempdir("agree");
    let (ir, with_z) = setup(tmp.path(), "fit_z", None, "scenario = \"Z\"");
    ok(profile(&tmp.path().join("cfg"), &ir, &with_z, &[]));
    ok(profile(&tmp.path().join("both"), &ir, &with_z, &["--scenario", "Z"]));
    assert_eq!(n0_and_loglik(&tmp.path().join("cfg")),
               n0_and_loglik(&tmp.path().join("both")));
}

/// The same toggles on the flag and in the config select the same problem,
/// as the same scenario name does; a different toggle is still refused.
#[test]
fn flag_repeating_the_config_toggles_runs() {
    let tmp = tempdir("same_toggles");
    let (ir, fit) = setup(tmp.path(), "fit_vax", Some(1000.0), "enable = [\"vax\"]");
    ok(profile(&tmp.path().join("cfg"), &ir, &fit, &[]));
    ok(profile(&tmp.path().join("both"), &ir, &fit, &["--enable", "vax"]));
    assert_eq!(n0_and_loglik(&tmp.path().join("cfg")),
               n0_and_loglik(&tmp.path().join("both")),
        "a flag restating the config's toggles must profile as the config alone");
    let cwd = tmp.path().join("conflict");
    let out = profile(&cwd, &ir, &fit, &["--disable", "vax"]);
    assert!(!out.status.success(), "config enable vax with --disable vax must be refused");
    assert!(String::from_utf8_lossy(&out.stderr).contains("neither silently wins"));
}

#[test]
fn flag_disagreeing_with_the_config_scenario_is_refused() {
    let tmp = tempdir("conflict");
    let (ir, with_z) = setup(tmp.path(), "fit_z", None, "scenario = \"Z\"");
    let cwd = tmp.path().join("run");
    let out = profile(&cwd, &ir, &with_z, &["--scenario", "W"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(),
        "config scenario Z with --scenario W must be refused; stderr:\n{stderr}");
    assert!(stderr.contains("`Z`") && stderr.contains("`W`"),
        "the refusal must name both scenarios; stderr:\n{stderr}");
    assert!(cells(&cwd).is_empty(), "a refused run must write no cell");
}

/// A scenario (from the config or the flag) that sets a parameter `[fixed]`
/// pins to another value is refused, naming both values and both sources, the
/// rule `fit run` applies to the same file.
#[test]
fn scenario_against_a_pinned_fixed_value_is_refused() {
    let tmp = tempdir("collide");
    let (ir, cfg) = setup(tmp.path(), "fit_z", Some(1000.0), "scenario = \"Z\"");
    let (_, plain) = setup(tmp.path(), "fit", Some(1000.0), "");
    for (what, fit, extra) in [("config scenario", &cfg, &[][..]),
                               ("--scenario", &plain, &["--scenario", "Z"][..])] {
        let cwd = tmp.path().join(what.replace(' ', "_"));
        let out = profile(&cwd, &ir, fit, extra);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{what}: must be refused; stderr:\n{stderr}");
        for line in [
            "parameter `N0` is given two values: by scenario `Z` and by [fixed] in",
            "[fixed]:   N0 = 1000",
            "scenario:  N0 = 5000    (set N0 = 5000)",
            "Fix: remove `N0` from scenario `Z`",
        ] {
            assert!(stderr.contains(line), "{what}: diagnostic lacks {line:?}; stderr:\n{stderr}");
        }
        assert!(cells(&cwd).is_empty(), "{what}: a refused run must write no cell");
    }
}
