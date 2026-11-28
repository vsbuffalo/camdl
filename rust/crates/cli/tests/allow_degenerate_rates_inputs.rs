//! `--allow-degenerate-rates` (and its fit-config spelling, `[config]
//! allow_degenerate_rates = true`) changes what every simulating command
//! computes: a rate that divides by an empty compartment is `0` under it and a
//! `NumericalCollapse` error without it. So each command must both *apply* it
//! and *key* it (proposal 2026-11-17, phase 1c):
//!
//! - `profile` takes the flag (through the shared `InferenceCore`) and the
//!   fit-config field, and must apply them to every cell;
//! - `pfilter` applies the flag and must put it in its run identity, or a run
//!   with it and a run without it share one stored leaf; with `--fit` it must
//!   also apply the fit config's field (gh#1235);
//! - commands that replay a stored fit (`camdl predict`, `compare`) must replay
//!   it under the fit's own setting, as they already do for forcing
//!   extrapolation.
//!
//! The fixture's infection rate is `beta * S * S / (S + I)`: once the epidemic
//! has run its course `S + I` is 0, and the rate divides by zero.

mod fit_store_support;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let bin = Path::new(&manifest).join("../../target/release/camdl");
    assert!(bin.exists(), "release camdl binary missing: {} — run `make build`", bin.display());
    bin
}

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn tempdir(tag: &str) -> Tmp {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir()
        .join(format!("camdl_degenerate_{tag}_{}_{ns}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

/// The collapsing model over `days` days, with `beta`/`gamma` bounded by
/// `[lo, 5]` (a high `lo` makes the collapse certain at every θ in the box).
fn model(days: u32, lo: f64) -> String {
    format!(
        r#"time_unit = 'days
compartments {{ S, I, R }}
parameters {{
  beta  : rate  in [{lo}, 5.0] ~ log_normal(mu = 1.0, sigma = 0.3)
  gamma : rate  in [{lo}, 5.0] ~ log_normal(mu = 1.0, sigma = 0.3)
}}
transitions {{
  infection : S --> I @ beta * S * S / (S + I)
  recovery  : I --> R @ gamma * I
}}
observations {{
  cases {{
    columns       {{ time : time, cases : count }}
    covers        = closing_at(time, 1 'days)
    projected     = incidence(infection)
    emit_schedule = every 1 'days
    cases ~ poisson(rate = projected + 0.5)
  }}
}}
init {{ S = 10  I = 1 }}
simulate {{ from = 0 'days  to = {days} 'days }}
"#
    )
}

/// Two cases a day for five days, then none, through day `days`.
fn cases(days: u32) -> String {
    let mut s = String::from("time\tcases\n");
    for t in 1..=days {
        s.push_str(&format!("{t}\t{}\n", if t <= 5 { 2 } else { 0 }));
    }
    s
}

fn camdl(dir: &Path, args: &[&str]) -> Output {
    Command::new(camdl_bin())
        .env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_STORE", std::path::Path::new(&dir.join("out")).join("camdl-store"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("spawn camdl")
}

fn text(o: &Output) -> String {
    format!(
        "status={:?}\nstdout:\n{}\nstderr:\n{}",
        o.status,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

// ── profile ─────────────────────────────────────────────────────────────────

/// The `loglik` column of the profile table on stdout, one per cell.
fn profile_logliks(o: &Output) -> Vec<f64> {
    let stdout = String::from_utf8_lossy(&o.stdout);
    let mut lines = stdout.lines().skip_while(|l| !l.starts_with("beta\tloglik"));
    let header: Vec<&str> = lines.next().unwrap_or_else(|| panic!("no profile table:\n{}", text(o)))
        .split('\t').collect();
    let col = header.iter().position(|c| *c == "loglik").unwrap();
    lines.map(|l| l.split('\t').nth(col).unwrap().parse::<f64>().unwrap()).collect()
}

/// A fit file over the fixture with `beta` swept and `gamma` estimated, its
/// data the fixture's `cases.tsv`, and `allow_degenerate_rates = {flag}` when
/// `flag` is given.
fn profile_fit_toml(flag: Option<bool>) -> String {
    let config = match flag {
        Some(f) => format!("[config]\nallow_degenerate_rates = {f}\n\n"),
        None => String::new(),
    };
    format!(
        "[model]\ncamdl = \"model.camdl\"\n\n[data.observations]\ncases = \"cases.tsv\"\n\n{config}\
         [estimate]\ngamma = {{ bounds = [0.1, 5.0], start = 1.0 }}\nbeta = {{ bounds = [0.1, 5.0] }}\n\n\
         [fixed]\n")
}

fn run_profile(dir: &Path, fit: &str, extra: &[&str]) -> Output {
    let mut args = vec![
        "profile", "model.camdl", "--fit", fit,
        "--sweep", "beta=1.0", "--starts", "from_params=start.toml",
        "--algorithm", "if2", "--particles", "20", "--iterations", "2",
        "--n-starts", "1", "--rw-sd", "gamma=0.02", "--seed", "1",
    ];
    args.extend_from_slice(extra);
    camdl(dir, &args)
}

fn profile_fixture(tag: &str) -> Tmp {
    let tmp = tempdir(tag);
    std::fs::write(tmp.0.join("model.camdl"), model(40, 0.1)).unwrap();
    std::fs::write(tmp.0.join("cases.tsv"), cases(40)).unwrap();
    std::fs::write(tmp.0.join("start.toml"), "gamma = 1.0\n").unwrap();
    std::fs::write(tmp.0.join("plain.toml"), profile_fit_toml(None)).unwrap();
    std::fs::write(tmp.0.join("off.toml"), profile_fit_toml(Some(false))).unwrap();
    std::fs::write(tmp.0.join("on.toml"), profile_fit_toml(Some(true))).unwrap();
    tmp
}

/// Without the setting every particle of every cell reaches `S + I = 0` and
/// dies, so the cell has no finite log-likelihood; with it, the rate is 0 there
/// and the cell scores. Before the fix `profile` read the flag and never
/// applied it, so both runs printed `NaN`.
#[test]
fn profile_applies_allow_degenerate_rates() {
    let tmp = profile_fixture("profile_flag");
    let without = run_profile(&tmp.0, "plain.toml", &[]);
    assert!(without.status.success(), "{}", text(&without));
    assert!(profile_logliks(&without).iter().all(|l| l.is_nan()),
        "the control: without the flag the collapsing model has no finite cell\n{}", text(&without));

    let with = run_profile(&tmp.0, "plain.toml", &["--allow-degenerate-rates"]);
    assert!(with.status.success(), "{}", text(&with));
    let ll = profile_logliks(&with);
    assert!(!ll.is_empty() && ll.iter().all(|l| l.is_finite()),
        "with --allow-degenerate-rates every cell must score a finite log-likelihood, got {ll:?}\n{}",
        text(&with));
}

/// The same setting read from the `--fit` config's `[config]` table.
#[test]
fn profile_applies_the_fit_configs_allow_degenerate_rates() {
    let tmp = profile_fixture("profile_config");
    let off = run_profile(&tmp.0, "off.toml", &[]);
    assert!(off.status.success(), "{}", text(&off));
    assert!(profile_logliks(&off).iter().all(|l| l.is_nan()), "{}", text(&off));

    let on = run_profile(&tmp.0, "on.toml", &[]);
    assert!(on.status.success(), "{}", text(&on));
    let ll = profile_logliks(&on);
    assert!(!ll.is_empty() && ll.iter().all(|l| l.is_finite()),
        "`[config] allow_degenerate_rates = true` must reach every cell, got {ll:?}\n{}", text(&on));
}

// ── pfilter ─────────────────────────────────────────────────────────────────

/// Every stored filter run in the run store `<dir>/out/camdl-store/`: its run id and
/// the loglik its `loglik.toml` holds.
fn pfilter_leaves(dir: &Path) -> Vec<(String, f64)> {
    fn walk(d: &Path, out: &mut Vec<(String, f64)>) {
        if let Ok(b) = std::fs::read_to_string(d.join("identity.json")) {
            let v: serde_json::Value = serde_json::from_str(&b).unwrap();
            if v["kind"] == "pfilter" {
                let ll: toml::Value = toml::from_str(&std::fs::read_to_string(d.join("loglik.toml")).unwrap()).unwrap();
                out.push((v["run_id"].as_str().unwrap().to_string(), ll["loglik"].as_float().unwrap()));
            }
        }
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            if e.path().is_dir() { walk(&e.path(), out) }
        }
    }
    let mut out = Vec::new();
    walk(&dir.join("out/camdl-store"), &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Over ten days some particles reach `S + I = 0` and some do not, so the
/// filter scores both with and without the flag, to different values. They are
/// two computations and must be two leaves. Before the fix the flag was not in
/// pfilter's identity: the second run printed its own loglik and reported the
/// first's leaf as "cached", so the store held one value for both.
#[test]
fn pfilter_keys_allow_degenerate_rates() {
    let tmp = tempdir("pfilter");
    std::fs::write(tmp.0.join("model.camdl"), model(10, 0.1)).unwrap();
    std::fs::write(tmp.0.join("cases.tsv"), cases(10)).unwrap();
    let run = |extra: &[&str]| {
        let mut args = vec![
            "pfilter", "model.camdl", "--param", "beta=1", "--param", "gamma=1",
            "--data", "cases.tsv", "--particles", "50", "--seed", "1",
        ];
        args.extend_from_slice(extra);
        let o = camdl(&tmp.0, &args);
        assert!(o.status.success(), "{}", text(&o));
        String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().unwrap()
    };
    let without = run(&[]);
    let with = run(&["--allow-degenerate-rates"]);
    assert!((without - with).abs() > 1e-6,
        "the control: the flag changes this filter's loglik ({without} vs {with})");

    let leaves = pfilter_leaves(&tmp.0);
    assert_eq!(leaves.len(), 2,
        "a run with --allow-degenerate-rates and one without must be two leaves, got {leaves:?}");
    let mut stored: Vec<f64> = leaves.iter().map(|l| l.1).collect();
    stored.sort_by(f64::total_cmp);
    let mut printed = vec![without, with];
    printed.sort_by(f64::total_cmp);
    for (s, p) in stored.iter().zip(&printed) {
        assert!((s - p).abs() < 1e-3,
            "each leaf holds its own run's loglik: stored {stored:?}, printed {printed:?}");
    }
}

/// A fit config over the ten-day fixture with `[config]
/// allow_degenerate_rates = {flag}`, its data the fixture's `cases.tsv`, and
/// `beta`, `gamma` in `[0.8, 1.2]`, where some particles reach `S + I = 0` and
/// some do not.
fn partial_collapse_fit_config(flag: bool) -> String {
    format!(
        "[model]\ncamdl = \"model.camdl\"\n\n[data.observations]\ncases = \"cases.tsv\"\n\n\
         [config]\nallow_degenerate_rates = {flag}\n\n\
         [estimate]\nbeta = {{ bounds = [0.8, 1.2], start = 1.0 }}\n\
         gamma = {{ bounds = [0.8, 1.2], start = 1.0 }}\n\n[fixed]\n")
}

fn partial_collapse_fixture(tag: &str) -> Tmp {
    let tmp = tempdir(tag);
    std::fs::write(tmp.0.join("model.camdl"), model(10, 0.1)).unwrap();
    std::fs::write(tmp.0.join("cases.tsv"), cases(10)).unwrap();
    std::fs::write(tmp.0.join("on.toml"), partial_collapse_fit_config(true)).unwrap();
    std::fs::write(tmp.0.join("off.toml"), partial_collapse_fit_config(false)).unwrap();
    tmp
}

/// `pfilter --fit` scores under the fit config's `[config]
/// allow_degenerate_rates`, as `fit run` did. Only some particles collapse, so
/// the filter scores either way — without the setting it drops the collapsed
/// particles and returns a different finite log-likelihood, with no error.
/// Before the fix `pfilter` applied only the CLI flag: the run under the
/// setting's config returned the value of the run without it, and shared its
/// leaf.
#[test]
fn pfilter_applies_the_fit_configs_allow_degenerate_rates() {
    let tmp = partial_collapse_fixture("pfilter_config");
    let run = |extra: &[&str]| {
        let mut args = vec![
            "pfilter", "model.camdl", "--param", "beta=1", "--param", "gamma=1",
            "--data", "cases.tsv", "--particles", "50", "--seed", "1",
        ];
        args.extend_from_slice(extra);
        let o = camdl(&tmp.0, &args);
        assert!(o.status.success(), "{}", text(&o));
        String::from_utf8_lossy(&o.stdout).trim().parse::<f64>().unwrap()
    };
    let off = run(&["--fit", "off.toml"]);
    let flagged = run(&["--fit", "off.toml", "--allow-degenerate-rates"]);
    assert!((off - flagged).abs() > 1e-6,
        "the control: the flag changes this filter's loglik ({off} vs {flagged})");
    let on = run(&["--fit", "on.toml"]);
    assert!((on - flagged).abs() < 1e-9,
        "the fit config's setting must score as the flag does: config {on}, flag {flagged}, \
         neither {off}");

    let leaves = pfilter_leaves(&tmp.0);
    assert_eq!(leaves.len(), 2,
        "the config's run shares the flagged run's leaf, not the unflagged one's: {leaves:?}");
}

// ── replaying a stored fit ──────────────────────────────────────────────────

/// A PGAS fit under `[config] allow_degenerate_rates = true` of the model with
/// `beta, gamma ∈ [2, 5]`, where every trajectory reaches `S + I = 0` within
/// the 40 observed days. Returns the work dir and the fit run's folder.
fn degenerate_fit(tag: &str) -> (Tmp, String) {
    let tmp = tempdir(tag);
    std::fs::write(tmp.0.join("model.camdl"), model(40, 2.0)).unwrap();
    std::fs::write(tmp.0.join("cases.tsv"), cases(40)).unwrap();
    std::fs::write(tmp.0.join("fit.toml"), r#"[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[config]
allow_degenerate_rates = true

[estimate]
beta  = { bounds = [2.0, 5.0], start = 3.0 }
gamma = { bounds = [2.0, 5.0], start = 3.0 }

[fixed]

[method]
algorithm = "pgas"
backend = "chain_binomial"
chains = 2
particles = 50
sweeps = 30
burn_in = 10
thin = 1
"#).unwrap();
    let o = camdl(&tmp.0, &["fit", "run", "fit.toml", "--seed", "1", "--progress", "none"]);
    assert!(o.status.success(), "fit run: {}", text(&o));
    let leaf = fit_store_support::the_run(&tmp.0.join("out/camdl-store"));
    assert_eq!(fit_store_support::run_inputs(&leaf)["method"], "pgas");
    (tmp, leaf.to_string_lossy().into_owned())
}

/// `camdl predict` replays the fit's model forward from each draw. The fit was
/// made under `allow_degenerate_rates`, so the replay must be too; before the
/// fix it ran without it and the free-forward horizon failed with
/// `NumericalCollapse`.
#[test]
fn fit_predict_replays_the_fits_allow_degenerate_rates() {
    let (tmp, leaf) = degenerate_fit("predict");
    let o = camdl(&tmp.0, &["predict", &leaf, "--condition", "none"]);
    let all = text(&o);
    assert!(!all.contains("NumericalCollapse"), "the replay must not collapse:\n{all}");
    assert!(o.status.success(), "{all}");
}

/// `compare` scores a chain-binomial fit by a particle filter at its posterior
/// draws, run as a `camdl pfilter` child. Every particle collapses without the
/// fit's `allow_degenerate_rates`, so before the fix the child failed with
/// `AllParticlesDead` and the fit could not be scored.
#[test]
fn compare_replays_the_fits_allow_degenerate_rates() {
    let (tmp, leaf) = degenerate_fit("compare");
    let o = camdl(&tmp.0, &["compare", &leaf, &leaf]);
    let all = text(&o);
    assert!(!all.contains("AllParticlesDead"), "the scoring filter must not collapse:\n{all}");
    assert!(o.status.success(), "{all}");
}

/// The distinct run ids recorded in the `identity.json`s of the run store
/// under `root`.
fn run_ids(root: &Path) -> std::collections::BTreeSet<String> {
    fn walk(d: &Path, out: &mut std::collections::BTreeSet<String>) {
        if let Ok(b) = std::fs::read_to_string(d.join("identity.json")) {
            let v: serde_json::Value = serde_json::from_str(&b).unwrap();
            if let Some(id) = v["run_id"].as_str() {
                out.insert(id.to_string());
            }
        }
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            if e.path().is_dir() { walk(&e.path(), out) }
        }
    }
    let mut out = std::collections::BTreeSet::new();
    walk(root, &mut out);
    out
}

/// `simulate --draws posterior --fit` replays the fit's model from each
/// posterior draw. The fit was made under `allow_degenerate_rates`, and every
/// trajectory at its draws reaches `S + I = 0`, so the replay must run under
/// the fit's setting: it is the same computation as the replay given
/// `--allow-degenerate-rates`, so the flagged run adds no run id. Before the
/// fix the replay read only simulate's own flag and failed with
/// `NumericalCollapse` (gh#1235).
#[test]
fn simulate_posterior_replays_the_fits_allow_degenerate_rates() {
    let (tmp, leaf) = degenerate_fit("simulate_posterior");
    let replay = |extra: &[&str]| {
        let mut args = vec![
            "simulate", "model.camdl", "--draws", "posterior", "--fit", &leaf, "--n-draws", "4",
            "--seed", "1",
        ];
        args.extend_from_slice(extra);
        camdl(&tmp.0, &args)
    };
    let o = replay(&[]);
    let all = text(&o);
    assert!(!all.contains("NumericalCollapse"), "the replay must not collapse:\n{all}");
    assert!(o.status.success(), "{all}");
    let after = run_ids(&tmp.0.join("out"));
    assert!(!after.is_empty(), "the replay stored its cells:\n{all}");
    let o = replay(&["--allow-degenerate-rates"]);
    assert!(o.status.success(), "{}", text(&o));
    assert_eq!(run_ids(&tmp.0.join("out")), after,
        "the fit's setting and the flag are one computation, so the flagged replay is served from the store");
}

// ── a value fixed when the model is built ───────────────────────────────────

/// `--allow-degenerate-rates` covers rates evaluated while a model runs. A
/// forcing's structural value (here an `interpolated` knot value) is computed
/// once, when the model is built, and one written as `1 / 0` has no value: the
/// run is refused with or without the flag, naming the forcing and the value.
/// Before the fix the knot was `0` under both, and the run succeeded with the
/// forcing zeroed (gh#1359).
///
/// The model is a compiled golden with the knot rewritten, so the test reads
/// what the runtime does with that IR whatever the compiler accepts.
#[test]
fn simulate_refuses_an_undefined_forcing_value_with_or_without_the_flag() {
    let golden = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../../ocaml/golden/flu_data_forcing.ir.json");
    let mut ir: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&golden).unwrap()).unwrap();
    let forcing = &mut ir["model"]["time_functions"][0];
    assert_eq!(forcing["name"], "clim");
    forcing["kind"]["interpolated"]["values"][0] = serde_json::json!({
        "bin_op": { "op": "div", "left": { "const": 1.0 }, "right": { "const": 0.0 } }
    });
    let tmp = tempdir("structural_value");
    std::fs::write(tmp.0.join("m.ir.json"), serde_json::to_string(&ir).unwrap()).unwrap();

    let run = |extra: &[&str]| {
        let mut args = vec![
            "simulate", "m.ir.json", "--seed", "1",
            "--param", "beta=0.5", "--param", "sigma=0.2", "--param", "gamma=0.2",
            "--param", "rho=0.5", "--param", "k=10", "--param", "N0=1000", "--param", "I0=10",
        ];
        args.extend_from_slice(extra);
        camdl(&tmp.0, &args)
    };
    for extra in [&[][..], &["--allow-degenerate-rates"][..]] {
        let o = run(extra);
        let all = text(&o);
        assert!(!o.status.success(), "the run must be refused ({extra:?}):\n{all}");
        assert!(all.contains("forcing 'clim'"), "must name the forcing ({extra:?}):\n{all}");
        assert!(all.contains("interpolation knot value"), "must name the value ({extra:?}):\n{all}");
        assert!(all.contains("division by zero"), "must name the operation ({extra:?}):\n{all}");
    }
}
