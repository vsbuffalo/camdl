//! Integration tests for `docs/dev/proposals/2026-12-21-no-invented-starts.md`.
//!
//! Tests 2, 9, 12, and 15 live at the unit/sim layer (`sim/tests/no_invented_starts.rs`,
//! `fit::chain_starts::tests`, `fit::layout::tests`, `fit::pf_noise::tests`,
//! `fit::pmmh::tests`). This file covers Tests 1, 3, 4, 5, 6, 7, 8, 10, 11, 13,
//! 14, 16, 17, 18, and 19.

mod fit_store_support;

#[allow(dead_code)]
#[path = "../../sim/tests/source_scan/mod.rs"]
mod source_scan;

use std::collections::BTreeMap;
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

fn run_camdl(cwd: &Path, args: &[&str]) -> Output {
    let bin = binary();
    assert!(bin.exists(), "release camdl binary missing: {}", bin.display());
    let camdlc = camdlc_bin();
    assert!(camdlc.exists(), "camdlc missing: {}", camdlc.display());
    Command::new(&bin)
        .current_dir(cwd)
        .env("CAMDL_COMPILER", &camdlc)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("NO_COLOR", "1")
        .args(args)
        .output()
        .expect("spawn camdl")
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn assert_ok(out: &Output, ctx: &str) -> String {
    assert!(
        out.status.success(),
        "{ctx} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        stdout_str(out),
        stderr_str(out),
    );
    stderr_str(out)
}

/// Parse `chain_starts.tsv` into `(columns, rows)` skipping `#` comments.
fn parse_chain_starts(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let txt = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut lines = txt.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let cols: Vec<String> = lines.next().expect("header").split('\t').map(String::from).collect();
    let rows: Vec<Vec<String>> = lines
        .map(|l| l.split('\t').map(String::from).collect())
        .collect();
    (cols, rows)
}

fn col_idx(cols: &[String], name: &str) -> usize {
    cols.iter()
        .position(|c| c == name)
        .unwrap_or_else(|| panic!("column `{name}` missing from {cols:?}"))
}

fn find_files_named(root: &Path, name: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            find_files_named(&p, name, out);
        } else if p.file_name().and_then(|s| s.to_str()) == Some(name) {
            out.push(p);
        }
    }
}

fn profile_point_dirs(store_root: &Path) -> Vec<PathBuf> {
    let mut dirs = fit_store_support::folders_of(store_root, "profile_point");
    dirs.sort();
    dirs
}

/// Standard SIR model with Poisson weekly cases.
const SIR_MODEL: &str = r#"
time_unit = 'days

compartments { S, I, R }

parameters {
    beta  : rate        in [0.05, 1.5]
    gamma : rate        in [0.05, 0.5]
    rho   : probability in [0.1, 0.9]
    N0    : count       in [100, 100000]
    I0    : count       in [1, 1000]
}

let N = S + I + R

init {
    S = N0 - I0
    I = I0
}

transitions {
    infection : S --> I @ beta * S * I / N
    recovery  : I --> R @ gamma * I
}

observations {
    cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        cases ~ poisson(rate = rho * projected)
    }
}

simulate {
    from = 0 'days
    to   = 35 'days
    dt   = 1 'days
}
"#;

const SIR_OBS: &str = "time\tcases\n7\t12\n14\t18\n21\t22\n28\t20\n35\t15\n";

/// SIR model with a Fourier forcing whose period is parameter `P`.
fn fourier_sir(p_decl: &str) -> String {
    format!(
        r#"
time_unit = 'days

compartments {{ S, I, R }}

parameters {{
    beta  : rate        in [0.05, 1.5]
    gamma : rate        in [0.05, 0.5]
    rho   : probability in [0.1, 0.9]
    {p_decl}
    N0    : count       in [100, 100000]
    I0    : count       in [1, 1000]
}}

forcing {{
    seasonal : fourier 'ratio {{
        period    = P
        harmonics = [[0.15, 0.05]]
    }}
}}

let N = S + I + R

init {{
    S = N0 - I0
    I = I0
}}

transitions {{
    infection : S --> I @ beta * (1 + seasonal(t)) * S * I / N
    recovery  : I --> R @ gamma * I
}}

observations {{
    cases {{
        columns       {{ time : time, cases : count }}
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        cases ~ poisson(rate = rho * projected)
    }}
}}

simulate {{
    from = 0 'days
    to   = 35 'days
    dt   = 1 'days
}}
"#
    )
}

// ── Test 1: Fourier period 0 in start table (first and last) ────────────────

#[test]
fn test_1_fourier_period_zero_in_start_table_refused_in_either_row_order() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(
        dir.join("fourier.camdl"),
        fourier_sir("P : duration in [0 'days, 400 'days]"),
    )
    .unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    for (label, rows, expected_bad_chain) in [
        ("zero_first", "beta\tP\n0.4\t0\n0.5\t30\n", "chain 0"),
        ("zero_last", "beta\tP\n0.5\t30\n0.4\t0\n", "chain 1"),
    ] {
        let starts_file = format!("starts_{label}.tsv");
        std::fs::write(dir.join(&starts_file), rows).unwrap();
        let fit_file = format!("fit_{label}.toml");
        std::fs::write(
            dir.join(&fit_file),
            format!(
                r#"
[model]
camdl = "fourier.camdl"

[data.observations]
cases = "obs.tsv"

[estimate]
beta = {{ bounds = [0.05, 1.5] }}
P    = {{ bounds = [0, 400] }}

[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10

[method]
algorithm = "nl-sbplx"
backend = "ode"
chains = 2
starts = {{ from_table = "{starts_file}" }}
dt_check = {{ enabled = false }}
"#
            ),
        )
        .unwrap();

        let store = dir.join(format!("store_{label}"));
        let out = run_camdl(
            dir,
            &[
                "fit", "run", &fit_file,
                "--store", store.to_str().unwrap(),
                "--seed", "1",
                "--progress", "none",
            ],
        );
        assert!(
            !out.status.success(),
            "{label}: row with P = 0 must be refused"
        );
        let e = stderr_str(&out);
        assert!(
            e.contains("fourier forcing period must be positive"),
            "{label}: expected fourier period error, got:\n{e}"
        );
        assert!(
            e.contains(expected_bad_chain),
            "{label}: build must succeed and refuse {expected_bad_chain} specifically, got:\n{e}"
        );
    }
}

// ── Test 3: Fixed Fourier period 0 fails during preparation ─────────────────

#[test]
fn test_3_fixed_fourier_period_zero_fails_in_preparation_with_no_starts_drawn() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(
        dir.join("fourier.camdl"),
        fourier_sir("P : duration in [0 'days, 400 'days]"),
    )
    .unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();
    std::fs::write(
        dir.join("fit.toml"),
        r#"
[model]
camdl = "fourier.camdl"

[data.observations]
cases = "obs.tsv"

[estimate]
beta = { bounds = [0.05, 1.5] }

[fixed]
P     = 0
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10

[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 2
particles = 20
iterations = 2
cooling = 0.7
starts = "uniform"
loglik_eval = { n_particles = 20, n_replicates = 2 }
dt_check = { enabled = false }
"#,
    )
    .unwrap();

    let store = dir.join("store");
    let out = run_camdl(
        dir,
        &[
            "fit", "run", "fit.toml",
            "--store", store.to_str().unwrap(),
            "--seed", "1",
            "--progress", "none",
        ],
    );
    assert!(!out.status.success(), "fixed P = 0 must fail");
    let e = stderr_str(&out);
    assert!(
        e.contains("fourier forcing period must be positive"),
        "expected fourier period error, got:\n{e}"
    );
    let mut start_files = Vec::new();
    find_files_named(&store, "chain_starts.tsv", &mut start_files);
    assert!(
        start_files.is_empty(),
        "no chain_starts.tsv may be written when fixed P = 0 fails in preparation: {start_files:?}"
    );
}

// ── Test 4: nl-lbfgs refuses estimated intervention fire time ───────────────

#[test]
fn test_4_nl_lbfgs_refuses_estimated_intervention_fire_time_even_when_midpoint_before_t_start() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let model = r#"
time_unit = 'days

compartments { S, I, R, V }

parameters {
    beta  : rate        in [0.05, 1.5]
    gamma : rate        in [0.05, 0.5]
    t_sia : duration    in [0 'days, 45 'days]
    N0    : count       in [100, 100000]
}

init { S = N0 - 10  I = 10 }

transitions {
    infection : S --> I @ beta * S * I / N0
    recovery  : I --> R @ gamma * I
}

interventions {
    sia : transfer(fraction = 0.5, from = S, to = V) at [t_sia]
}

scenarios {
    with_sia {
        enable = [sia]
    }
}

observations {
    cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 5 'days)
        projected     = incidence(infection)
        emit_schedule = every 5 'days
        cases ~ poisson(rate = projected)
    }
}

simulate {
    from = 10 'days
    to   = 50 'days
    dt   = 1 'days
}
"#;
    std::fs::write(dir.join("sia.camdl"), model).unwrap();
    std::fs::write(
        dir.join("obs.tsv"),
        "time\tcases\n15\t5\n20\t8\n25\t10\n30\t7\n35\t5\n",
    )
    .unwrap();
    // The run starts at day 10. The refusal must not depend on where the
    // bounds of `t_sia` lie: wholly before the run, straddling its start with
    // a middle (7.5) before it, and wholly inside it.
    for (tag, bounds) in [("before", "[0, 9]"), ("straddling", "[0, 15]"), ("inside", "[20, 40]")] {
        let fname = format!("fit_{tag}.toml");
        std::fs::write(
            dir.join(&fname),
            format!(
                r#"
scenario = "with_sia"

[model]
camdl = "sia.camdl"

[data.observations]
cases = "obs.tsv"

[estimate]
beta  = {{ bounds = [0.05, 1.5] }}
t_sia = {{ bounds = {bounds} }}

[fixed]
gamma = 0.2
N0    = 1000

[method]
algorithm = "nl-lbfgs"
backend = "ode"
chains = 2
starts = "uniform"
dt_check = {{ enabled = false }}
"#
            ),
        )
        .unwrap();

        let store = dir.join(format!("store_{tag}"));
        let out = run_camdl(
            dir,
            &[
                "fit", "run", &fname,
                "--store", store.to_str().unwrap(),
                "--seed", "1",
                "--progress", "none",
            ],
        );
        assert!(
            !out.status.success(),
            "{tag}: nl-lbfgs must refuse an intervention whose fire time reads an estimated parameter"
        );
        let e = stderr_str(&out);
        assert!(
            e.contains("estimated parameter `t_sia` sets the fire time of"),
            "{tag}: the refusal must be the fire-time one and name `t_sia`, got:\n{e}"
        );
    }
}

// ── Test 5: profile over swept Fourier period including 0 ───────────────────

#[test]
fn test_5_profile_swept_fourier_period_including_zero_fails_only_zero_point() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(
        dir.join("fourier.camdl"),
        fourier_sir("P : duration in [0 'days, 400 'days]"),
    )
    .unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();
    std::fs::write(
        dir.join("fit.toml"),
        r#"
[model]
camdl = "fourier.camdl"

[data.observations]
cases = "obs.tsv"

[estimate]
beta = { bounds = [0.05, 1.5] }
P    = { bounds = [0, 400] }

[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10

[method]
algorithm = "nl-sbplx"
backend = "ode"
chains = 1
starts = "uniform"
dt_check = { enabled = false }
"#,
    )
    .unwrap();

    let store = dir.join("store");
    let out = run_camdl(
        dir,
        &[
            "profile", "fourier.camdl",
            "--fit", "fit.toml",
            "--store", store.to_str().unwrap(),
            "--sweep", "P=0,30,60",
            "--n-starts", "1",
            "--output", "prof.tsv",
            "--seed", "1",
        ],
    );
    let e = stderr_str(&out);
    let points = profile_point_dirs(&store);
    assert_eq!(
        points.len(),
        3,
        "expected 3 stored profile points (0, 30, 60), got {} (stderr:\n{e})",
        points.len()
    );

    let mut saw_zero_failed = false;
    let mut good_points = 0usize;
    for pt in &points {
        let id = fit_store_support::json(&pt.join("identity.json"));
        let p_val = id["identity"]["focal"]["P"]
            .as_f64()
            .unwrap_or_else(|| panic!("cannot find focal P in {id}"));
        let run = fit_store_support::json(&pt.join("run.json"));
        let status = run["status"].as_str().unwrap_or("");
        if p_val == 0.0 {
            let err_text = run["failure"]["reason"].as_str().unwrap_or("");
            assert!(
                status == "failed" && err_text.contains("fourier forcing period must be positive"),
                "P = 0 point must fail with fourier period error; run.json = {run}"
            );
            saw_zero_failed = true;
        } else {
            assert_eq!(status, "completed", "P = {p_val} point must complete; run.json = {run}");
            let prov = fit_store_support::json(&pt.join("provenance.json"));
            assert!(
                prov["best_loglik"].as_f64().is_some_and(f64::is_finite),
                "P = {p_val} must have finite best_loglik; prov = {prov}"
            );
            good_points += 1;
        }
    }
    assert!(saw_zero_failed, "P = 0 point missing");
    assert_eq!(good_points, 2, "P = 30 and P = 60 points must both complete");
}

// ── Test 6: Source-level invariant over the 14 fitting/profile/design files ─

#[test]
fn test_6_no_default_params_or_estimated_value_writes_in_fit_profile_design() {
    let cli_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let files = [
        "fit/runner.rs",
        "fit/chain_starts.rs",
        "fit/init.rs",
        "fit/starts.rs",
        "fit/pmmh.rs",
        "fit/pgas.rs",
        "fit/nlopt_method.rs",
        "fit/mod.rs",
        "fit/config_v2.rs",
        "fit/steps.rs",
        "fit/run_config.rs",
        "fit_command.rs",
        "profile.rs",
        "design.rs",
    ];

    let mut default_params_hits = Vec::new();
    let mut compiled_new_hits = Vec::new();
    let mut with_value_hits = Vec::new();

    for rel in files {
        let path = cli_src.join(rel);
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let code = source_scan::without_test_items(&source_scan::without_comments(&raw));
        let lines: Vec<&str> = code.lines().collect();

        for (i, line) in lines.iter().enumerate() {
            let lineno = i + 1;
            if contains_ident(line, "default_params") {
                default_params_hits.push(format!("{rel}:{lineno}: {}", line.trim()));
            }
            if line.contains("CompiledModel::new(") {
                compiled_new_hits.push(format!("{rel}:{lineno}: {}", line.trim()));
            }
            if line.contains(".with_value(") {
                // `config_v2.rs` sets fixed parameter values in a loop that
                // skips every estimated parameter first (`self.problem.estimate.contains_key`).
                let guarded_fixed_only = rel == "fit/config_v2.rs" && {
                    let window_start = i.saturating_sub(15);
                    let window = lines[window_start..=i].join("\n");
                    window.contains("self.problem.estimate.contains_key")
                        && window.contains("unbound.push")
                        && window.contains("continue;")
                };
                if !guarded_fixed_only {
                    with_value_hits.push(format!("{rel}:{lineno}: {}", line.trim()));
                }
            }
        }
    }

    assert!(
        default_params_hits.is_empty(),
        "non-test fit/profile/design code must not name `default_params`:\n  {}",
        default_params_hits.join("\n  ")
    );
    assert!(
        compiled_new_hits.is_empty(),
        "non-test fit/profile/design code must use `CompiledModel::with_unbound`, not `CompiledModel::new`:\n  {}",
        compiled_new_hits.join("\n  ")
    );
    assert!(
        with_value_hits.is_empty(),
        "non-test fit/profile/design code must not write values into estimated parameters:\n  {}",
        with_value_hits.join("\n  ")
    );
}

fn contains_ident(line: &str, ident: &str) -> bool {
    let mut from = 0;
    while let Some(off) = line[from..].find(ident) {
        let at = from + off;
        let before = line[..at].chars().next_back();
        let after = line[at + ident.len()..].chars().next();
        let before_ok = !before.is_some_and(|c| c.is_alphanumeric() || c == '_');
        let after_ok = !after.is_some_and(|c| c.is_alphanumeric() || c == '_');
        if before_ok && after_ok {
            return true;
        }
        from = at + ident.len();
    }
    false
}

// ── Test 7: `single` requires written start even when IR carries a default ──

#[test]
fn test_7_single_requires_written_start_even_when_ir_has_default() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let model = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
    beta  : rate     in [0.05, 1.5]
    sigma : positive in [10, 500]
    gamma : rate     in [0.05, 0.5]
    rho   : probability in [0.1, 0.9]
    N0    : count    in [100, 100000]
    I0    : count    in [1, 1000]
}
let N = S + I + R
init { S = N0 - I0  I = I0 }
transitions {
    infection : S --> I @ beta * S * I / N
    recovery  : I --> R @ gamma * I
}
observations {
    cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        cases ~ neg_binomial(mean = rho * projected, r = sigma)
    }
}
simulate { from = 0 'days  to = 35 'days  dt = 1 'days }
"#;
    std::fs::write(dir.join("sir_nb.camdl"), model).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    // Compile to IR and inject a default value for `sigma` (simulating a model
    // carrying a default parameter value) to confirm it is cleared for an
    // estimated parameter and never satisfies `starts = "single"`.
    let compile_out = Command::new(camdlc_bin())
        .current_dir(dir)
        .args(["sir_nb.camdl", "-o", "sir_nb.ir.json"])
        .output()
        .expect("run camdlc");
    assert!(
        compile_out.status.success(),
        "camdlc failed: {}",
        stderr_str(&compile_out)
    );
    let mut ir: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("sir_nb.ir.json")).unwrap()).unwrap();
    for p in ir["model"]["parameters"].as_array_mut().unwrap() {
        if p["name"] == "sigma" {
            p["value"]["init"] = serde_json::json!(50.0);
        }
    }
    std::fs::write(
        dir.join("sir_nb_default.ir.json"),
        serde_json::to_vec_pretty(&ir).unwrap(),
    )
    .unwrap();

    let fit_missing = r#"
[model]
camdl = "sir_nb_default.ir.json"

[data.observations]
cases = "obs.tsv"

[estimate]
sigma = { bounds = [10, 500] }

[fixed]
beta  = 0.4
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10

[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 2
particles = 20
iterations = 2
cooling = 0.7
starts = "single"
loglik_eval = { n_particles = 20, n_replicates = 2 }
dt_check = { enabled = false }
"#;
    std::fs::write(dir.join("fit_missing.toml"), fit_missing).unwrap();
    let store_missing = dir.join("store_missing");
    let out = run_camdl(
        dir,
        &[
            "fit", "run", "fit_missing.toml",
            "--store", store_missing.to_str().unwrap(),
            "--seed", "1",
            "--progress", "none",
        ],
    );
    assert!(
        !out.status.success(),
        "starts = single without written start must be refused"
    );
    let e = stderr_str(&out);
    assert!(e.contains("sigma"), "refusal must name sigma, got:\n{e}");

    // Now add `start = 100`: runs and records 100 for every chain.
    let fit_ok = fit_missing.replace(
        "sigma = { bounds = [10, 500] }",
        "sigma = { bounds = [10, 500], start = 100 }",
    );
    std::fs::write(dir.join("fit_ok.toml"), fit_ok).unwrap();
    let store_ok = dir.join("store_ok");
    let out = run_camdl(
        dir,
        &[
            "fit", "run", "fit_ok.toml",
            "--store", store_ok.to_str().unwrap(),
            "--seed", "1",
            "--progress", "none",
        ],
    );
    let e_ok = assert_ok(&out, "single with written start");
    assert!(
        !e_ok.contains("does not read `[estimate].start`"),
        "single must not print unused-starts note:\n{e_ok}"
    );
    let run = fit_store_support::the_run(&store_ok);
    let (cols, rows) = parse_chain_starts(&run.join("chain_starts.tsv"));
    let s_col = col_idx(&cols, "sigma");
    assert_eq!(rows.len(), 2, "expected 2 chains");
    for row in &rows {
        let v: f64 = row[s_col].parse().unwrap();
        assert!((v - 100.0).abs() < 1e-12, "expected 100, got {v}");
    }
}

// ── Test 8: Non-reading rules ignore written starts + clean unused note ─────

#[test]
fn test_8_non_reading_rules_ignore_written_starts_and_print_clean_note() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let prior_model = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
    beta  : rate        in [0.05, 1.5] ~ log_normal(mu = -0.9, sigma = 0.25)
    gamma : rate        in [0.05, 0.5]
    rho   : probability in [0.1, 0.9]
    N0    : count       in [100, 100000]
    I0    : count       in [1, 1000]
}
let N = S + I + R
init { S = N0 - I0  I = I0 }
transitions {
    infection : S --> I @ beta * S * I / N
    recovery  : I --> R @ gamma * I
}
observations {
    cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        cases ~ poisson(rate = rho * projected)
    }
}
simulate { from = 0 'days  to = 35 'days  dt = 1 'days }
"#;
    std::fs::write(dir.join("sir.camdl"), prior_model).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();
    std::fs::write(dir.join("table.tsv"), "beta\n0.35\n0.65\n").unwrap();
    std::fs::write(dir.join("params.toml"), "beta = 0.42\n").unwrap();
    std::fs::write(
        dir.join("posterior.tsv"),
        "chain\tdraw\tbeta\tlog_lik\n0\t0\t0.33\t-10.0\n0\t1\t0.44\t-9.5\n1\t0\t0.55\t-9.8\n1\t1\t0.66\t-9.6\n",
    )
    .unwrap();

    // Create a complete MLE source fit for `from_mle`.
    let mle_store = dir.join("store_mle_src");
    std::fs::write(
        dir.join("fit_mle_src.toml"),
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta = { bounds = [0.05, 1.5] }
[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10
[method]
algorithm = "nl-sbplx"
backend = "ode"
chains = 1
starts = "uniform"
dt_check = { enabled = false }
"#,
    )
    .unwrap();
    let out = run_camdl(
        dir,
        &[
            "fit", "run", "fit_mle_src.toml",
            "--store", mle_store.to_str().unwrap(),
            "--label", "mle_src",
            "--seed", "1",
            "--progress", "none",
        ],
    );
    assert_ok(&out, "mle source fit");

    let rules: Vec<(&str, String)> = vec![
        ("uniform", "\"uniform\"".into()),
        ("lhs", "\"lhs\"".into()),
        ("uniform_unconstrained", "\"uniform_unconstrained\"".into()),
        ("from_prior", "\"from_prior\"".into()),
        ("from_table", "{ from_table = \"table.tsv\" }".into()),
        ("from_posterior", "{ from_posterior = \"posterior.tsv\" }".into()),
        ("from_params", "{ from_params = \"params.toml\" }".into()),
        ("from_mle", "{ from_mle = \"@mle_src\" }".into()),
    ];

    for (tag, starts_expr) in &rules {
        let mut bytes = Vec::new();
        for (variant, beta_line, expect_note) in [
            ("none", "beta = { bounds = [0.05, 1.5] }", false),
            ("s1", "beta = { bounds = [0.05, 1.5], start = 0.25 }", true),
            ("s2", "beta = { bounds = [0.05, 1.5], start = 0.95 }", true),
        ] {
            let fname = format!("fit_{tag}_{variant}.toml");
            std::fs::write(
                dir.join(&fname),
                format!(
                    r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
{beta_line}
[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 2
particles = 60
iterations = 2
cooling = 0.7
starts = {starts_expr}
loglik_eval = {{ n_particles = 40, n_replicates = 2 }}
dt_check = {{ enabled = false }}
"#
                ),
            )
            .unwrap();
            let store = dir.join(format!("store_{tag}_{variant}"));
            if *tag == "from_mle" {
                fit_store_support::copy_tree(&mle_store, &store);
            }
            let out = run_camdl(
                dir,
                &[
                    "fit", "run", &fname,
                    "--store", store.to_str().unwrap(),
                    "--seed", "3",
                    "--progress", "none",
                ],
            );
            let e = assert_ok(&out, &format!("{tag}/{variant}"));
            if expect_note {
                assert!(
                    e.contains("beta") && e.contains("does not read `[estimate].start`"),
                    "{tag}/{variant}: expected unused-starts note naming beta, got:\n{e}"
                );
                assert!(
                    !e.contains("pre-run likelihood check") && !e.contains("It still sets"),
                    "{tag}/{variant}: unused-starts note must not mention pre-run check:\n{e}"
                );
            } else {
                assert!(
                    !e.contains("does not read `[estimate].start`"),
                    "{tag}/{variant}: unexpected unused-starts note:\n{e}"
                );
            }
            let run = fit_store_support::runs_of_method(&store, "if2").pop().unwrap();
            bytes.push(std::fs::read(run.join("chain_starts.tsv")).unwrap());
        }
        assert_eq!(
            bytes[0], bytes[1],
            "{tag}: chain_starts.tsv must be byte-identical with start = 0.25 vs no start"
        );
        assert_eq!(
            bytes[0], bytes[2],
            "{tag}: chain_starts.tsv must be byte-identical with start = 0.95 vs no start"
        );
    }

    // Check every algorithm prints the unused-starts note without a pre-run check sentence.
    let algos = [
        ("if2", "algorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 20\niterations = 2\ncooling = 0.7\nstarts = \"uniform\"\nloglik_eval = { n_particles = 20, n_replicates = 2 }\ndt_check = { enabled = false }"),
        ("pgas", "algorithm = \"pgas\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 15\nsweeps = 4\nburn_in = 1\nstarts = \"uniform\""),
        ("pmmh", "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 15\niterations = 8\nburn_in = 2\nthin = 1\nstarts = \"uniform\""),
        ("mh", "algorithm = \"mh\"\nbackend = \"ode\"\nchains = 2\niterations = 15\nburn_in = 5\nthin = 1\nstarts = \"uniform\"\ndt_check = { enabled = false }"),
        ("nl_sbplx", "algorithm = \"nl-sbplx\"\nbackend = \"ode\"\nchains = 2\nstarts = \"uniform\"\ndt_check = { enabled = false }"),
    ];
    for (name, method_block) in algos {
        let fname = format!("fit_algo_{name}.toml");
        std::fs::write(
            dir.join(&fname),
            format!(
                r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta = {{ bounds = [0.05, 1.5], start = 0.4 }}
[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10
[method]
{method_block}
"#
            ),
        )
        .unwrap();
        let store = dir.join(format!("store_algo_{name}"));
        let out = run_camdl(
            dir,
            &[
                "fit", "run", &fname,
                "--store", store.to_str().unwrap(),
                "--seed", "3",
                "--progress", "none",
            ],
        );
        let e = assert_ok(&out, &format!("algo {name}"));
        assert!(
            e.contains("beta") && e.contains("does not read `[estimate].start`"),
            "{name}: expected unused-starts note naming beta, got:\n{e}"
        );
        assert!(
            !e.contains("pre-run likelihood check") && !e.contains("It still sets"),
            "{name}: note must not mention pre-run check, got:\n{e}"
        );
    }
}

// ── Test 10: Larger model with `from_mle` from smaller model ────────────────

#[test]
fn test_10_from_mle_larger_model_requires_starts_for_added_params_only() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("sir.camdl"), SIR_MODEL).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    // Small fit: estimates `beta` only.
    std::fs::write(
        dir.join("fit_small.toml"),
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta = { bounds = [0.05, 1.5] }
[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10
[method]
algorithm = "nl-sbplx"
backend = "ode"
chains = 1
starts = "uniform"
dt_check = { enabled = false }
"#,
    )
    .unwrap();
    let small_store = dir.join("store_small");
    let out = run_camdl(
        dir,
        &[
            "fit", "run", "fit_small.toml",
            "--store", small_store.to_str().unwrap(),
            "--label", "small",
            "--seed", "1",
            "--progress", "none",
        ],
    );
    assert_ok(&out, "small fit");
    let small_run = fit_store_support::the_run(&small_store);
    let small_mle: toml::Value =
        toml::from_str(&std::fs::read_to_string(small_run.join("mle_params.toml")).unwrap())
            .unwrap();
    let small_beta = small_mle["beta"].as_float().unwrap();

    // Larger fit: estimates `beta`, `gamma`, `rho`, no written starts -> refused naming gamma & rho.
    let large_missing = r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta  = { bounds = [0.05, 1.5] }
gamma = { bounds = [0.05, 0.5] }
rho   = { bounds = [0.1, 0.9] }
[fixed]
N0 = 1000
I0 = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 2
particles = 60
iterations = 2
cooling = 0.7
starts = { from_mle = "@small" }
loglik_eval = { n_particles = 40, n_replicates = 2 }
dt_check = { enabled = false }
"#;
    std::fs::write(dir.join("fit_large_missing.toml"), large_missing).unwrap();
    let store_missing = dir.join("store_large_missing");
    fit_store_support::copy_tree(&small_store, &store_missing);
    let out = run_camdl(
        dir,
        &[
            "fit", "run", "fit_large_missing.toml",
            "--store", store_missing.to_str().unwrap(),
            "--seed", "1",
            "--progress", "none",
        ],
    );
    assert!(!out.status.success(), "missing starts for added params must fail");
    let e = stderr_str(&out);
    assert!(
        e.contains("gamma") && e.contains("rho"),
        "refusal must name each added parameter (gamma, rho), got:\n{e}"
    );

    // Provide written starts for `gamma` and `rho` only (NOT `beta`).
    let large_ok = large_missing
        .replace(
            "gamma = { bounds = [0.05, 0.5] }",
            "gamma = { bounds = [0.05, 0.5], start = 0.22 }",
        )
        .replace(
            "rho   = { bounds = [0.1, 0.9] }",
            "rho   = { bounds = [0.1, 0.9], start = 0.55 }",
        );
    std::fs::write(dir.join("fit_large_ok.toml"), large_ok).unwrap();
    let store_ok = dir.join("store_large_ok");
    fit_store_support::copy_tree(&small_store, &store_ok);
    let out = run_camdl(
        dir,
        &[
            "fit", "run", "fit_large_ok.toml",
            "--store", store_ok.to_str().unwrap(),
            "--seed", "1",
            "--progress", "none",
        ],
    );
    assert_ok(&out, "large fit with written starts for added params");
    let large_run = fit_store_support::runs_of_method(&store_ok, "if2").pop().unwrap();
    let (cols, rows) = parse_chain_starts(&large_run.join("chain_starts.tsv"));
    let b_col = col_idx(&cols, "beta");
    let g_col = col_idx(&cols, "gamma");
    let r_col = col_idx(&cols, "rho");
    for row in &rows {
        let b: f64 = row[b_col].parse().unwrap();
        let g: f64 = row[g_col].parse().unwrap();
        let r: f64 = row[r_col].parse().unwrap();
        assert!((b - small_beta).abs() < 1e-9, "beta {b} != small MLE {small_beta}");
        assert!((g - 0.22).abs() < 1e-12, "gamma {g} != 0.22");
        assert!((r - 0.55).abs() < 1e-12, "rho {r} != 0.55");
    }
}

// ── Test 11: All methods run with no written starts; fit.meta.json unbound ──

#[test]
fn test_11_all_methods_run_without_starts_and_fit_meta_has_no_estimated_value() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("sir.camdl"), SIR_MODEL).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    let methods = [
        ("if2", "algorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 60\niterations = 2\ncooling = 0.7\nloglik_eval = { n_particles = 40, n_replicates = 2 }\ndt_check = { enabled = false }"),
        ("pgas", "algorithm = \"pgas\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 15\nsweeps = 4\nburn_in = 1"),
        ("pmmh", "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 15\niterations = 8\nburn_in = 2\nthin = 1"),
        ("mh", "algorithm = \"mh\"\nbackend = \"ode\"\nchains = 2\niterations = 15\nburn_in = 5\nthin = 1\ndt_check = { enabled = false }"),
        ("nl_sbplx", "algorithm = \"nl-sbplx\"\nbackend = \"ode\"\nchains = 2\ndt_check = { enabled = false }"),
    ];

    for (name, method_block) in methods {
        let fname = format!("fit_{name}.toml");
        std::fs::write(
            dir.join(&fname),
            format!(
                r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta  = {{ bounds = [0.05, 1.5], prior = {{ flat = {{}} }} }}
gamma = {{ bounds = [0.05, 0.5], prior = {{ flat = {{}} }} }}
[fixed]
rho = 0.5
N0  = 1000
I0  = 10
[method]
{method_block}
"#
            ),
        )
        .unwrap();
        let store = dir.join(format!("store_{name}"));
        let out = run_camdl(
            dir,
            &[
                "fit", "run", &fname,
                "--store", store.to_str().unwrap(),
                "--seed", "5",
                "--progress", "none",
            ],
        );
        assert_ok(&out, &format!("default starts {name}"));
        let run = fit_store_support::the_run(&store);
        let meta = fit_store_support::json(&run.join("fit.meta.json"));
        let pp = &meta["parameters_provenance"];
        for est in ["beta", "gamma"] {
            assert_eq!(pp[est]["role"], "estimated", "{name}: {est} role");
            assert!(
                pp[est].get("value").is_none(),
                "{name}: fit.meta.json must not hold a value for estimated `{est}`: {}",
                pp[est]
            );
            assert!(
                pp[est].get("source").is_none(),
                "{name}: fit.meta.json must not hold a source for estimated `{est}`: {}",
                pp[est]
            );
        }
        assert!(
            pp["rho"]["value"].as_f64().is_some(),
            "{name}: fixed param rho should still record its value"
        );
    }
}

// ── Test 13: PMMH & MH pre-run check vector equals the start chain 0 runs from ─

#[test]
fn test_13_pmmh_and_mh_preflight_vector_equals_chain_0_start() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let nb_sir = SIR_MODEL.replace(
        "cases ~ poisson(rate = rho * projected)",
        "cases ~ neg_binomial(mean = rho * projected, r = 5.0)",
    );
    std::fs::write(dir.join("sir.camdl"), nb_sir).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    for (algo, summary_file, method_block) in [
        (
            "pmmh",
            "pmmh_summary.json",
            "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 60\niterations = 10\nburn_in = 3\nthin = 1\nstarts = \"uniform\"",
        ),
        (
            "mh",
            "mh_summary.json",
            "algorithm = \"mh\"\nbackend = \"ode\"\nchains = 2\niterations = 20\nburn_in = 5\nthin = 1\nstarts = \"uniform\"\ndt_check = { enabled = false }",
        ),
    ] {
        let mut recorded = Vec::new();
        for (tag, est_block) in [
            (
                "no_start",
                "beta = { bounds = [0.25, 0.7], prior = { flat = {} } }\ngamma = { bounds = [0.1, 0.25], prior = { flat = {} } }",
            ),
            (
                "with_start",
                "beta = { bounds = [0.25, 0.7], prior = { flat = {} }, start = 0.65 }\ngamma = { bounds = [0.1, 0.25], prior = { flat = {} }, start = 0.22 }",
            ),
        ] {
            let fname = format!("fit_{algo}_{tag}.toml");
            std::fs::write(
                dir.join(&fname),
                format!(
                    r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
{est_block}
[fixed]
rho = 0.5
N0  = 1000
I0  = 10
[method]
{method_block}
"#
                ),
            )
            .unwrap();
            let store = dir.join(format!("store_{algo}_{tag}"));
            let out = run_camdl(
                dir,
                &[
                    "fit", "run", &fname,
                    "--store", store.to_str().unwrap(),
                    "--seed", "9",
                    "--progress", "none",
                ],
            );
            let e_out = assert_ok(&out, &format!("{algo}/{tag}"));
            let run = fit_store_support::the_run(&store);
            let (cols, rows) = parse_chain_starts(&run.join("chain_starts.tsv"));
            let c_col = col_idx(&cols, "chain_id");
            let b_col = col_idx(&cols, "beta");
            let g_col = col_idx(&cols, "gamma");
            let st_col = col_idx(&cols, "status");
            let chain0_row = rows.iter()
                .find(|r| r[c_col] == "0" && r[st_col] == "accepted")
                .expect("chain 0's accepted row");
            let c0_beta: f64 = chain0_row[b_col].parse().unwrap();
            let c0_gamma: f64 = chain0_row[g_col].parse().unwrap();

            let summary = fit_store_support::json(&run.join(summary_file));
            let pf = &summary["preflight_params"];
            let pf_beta = pf["beta"].as_f64().expect("preflight_params.beta");
            let pf_gamma = pf["gamma"].as_f64().expect("preflight_params.gamma");
            assert!((pf_beta - c0_beta).abs() < 1e-12, "{algo}: beta {pf_beta} != {c0_beta}");
            assert!((pf_gamma - c0_gamma).abs() < 1e-12, "{algo}: gamma {pf_gamma} != {c0_gamma}");

            if algo == "pmmh" {
                let state_txt = std::fs::read_to_string(run.join("fit_state.toml")).unwrap();
                let state: toml::Value = toml::from_str(&state_txt).unwrap();
                let pf_noise = state
                    .get("pf_noise")
                    .unwrap_or_else(|| panic!("no pf_noise in fit_state.toml:\n{state_txt}\nstderr:\n{e_out}"));
                let theta = pf_noise
                    .get("theta")
                    .and_then(|v| v.as_table())
                    .unwrap_or_else(|| panic!("no pf_noise.theta in fit_state.toml:\n{state_txt}"));
                assert!((theta["beta"].as_float().unwrap() - c0_beta).abs() < 1e-12);
                assert!((theta["gamma"].as_float().unwrap() - c0_gamma).abs() < 1e-12);
            }
            recorded.push((pf_beta, pf_gamma));
        }
        assert_eq!(
            recorded[0], recorded[1],
            "{algo}: written start must not change preflight_params"
        );
    }
}

// ── Test 14: PMMH preflight vector follows both kinds of redraw of chain 0 ─

#[test]
fn test_14_pmmh_preflight_is_at_the_start_chain_0_runs_from_after_either_redraw() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    // Part A: chain 0's first drawn start fails `check_params` (Fourier P <= 0),
    // is redrawn to P > 0, and `preflight_params` holds that redrawn vector.
    std::fs::write(
        dir.join("fourier_neg.camdl"),
        fourier_sir("P : real dim T in [-10 'days, 10 'days]"),
    )
    .unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();
    std::fs::write(
        dir.join("fit_check_redraw.toml"),
        r#"
[model]
camdl = "fourier_neg.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta = { bounds = [0.2, 0.8], prior = { flat = {} } }
P    = { bounds = [-10, 10], prior = { flat = {} } }
[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10
[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
particles = 60
iterations = 6
burn_in = 2
thin = 1
starts = "uniform"
"#,
    )
    .unwrap();

    // Find a seed where chain 0's attempt 0 drew P <= 0 and was redrawn.
    let mut part_a_verified = false;
    for seed in 1u64..=20 {
        let store = dir.join(format!("store_a_{seed}"));
        let seed_s = seed.to_string();
        let out = run_camdl(
            dir,
            &[
                "fit", "run", "fit_check_redraw.toml",
                "--store", store.to_str().unwrap(),
                "--seed", &seed_s,
                "--progress", "none",
            ],
        );
        assert_ok(&out, &format!("part A seed {seed}"));
        let run = fit_store_support::the_run(&store);
        let (cols, rows) = parse_chain_starts(&run.join("chain_starts.tsv"));
        let c_col = col_idx(&cols, "chain_id");
        let st_col = col_idx(&cols, "status");
        let p_col = col_idx(&cols, "P");
        let b_col = col_idx(&cols, "beta");

        let c0_rows: Vec<&Vec<String>> = rows.iter().filter(|r| r[c_col] == "0").collect();
        if c0_rows.len() >= 2 && c0_rows[0][st_col] == "rejected" {
            let rej_p: f64 = c0_rows[0][p_col].parse().unwrap();
            let acc_row = c0_rows.iter().find(|r| r[st_col] == "accepted").unwrap();
            let acc_p: f64 = acc_row[p_col].parse().unwrap();
            let acc_b: f64 = acc_row[b_col].parse().unwrap();
            assert!(rej_p <= 0.0, "expected rejected P <= 0, got {rej_p}");
            assert!(acc_p > 0.0, "expected accepted P > 0, got {acc_p}");

            let summary = fit_store_support::json(&run.join("pmmh_summary.json"));
            let pf_p = summary["preflight_params"]["P"].as_f64().unwrap();
            let pf_b = summary["preflight_params"]["beta"].as_f64().unwrap();
            assert!(
                (pf_p - acc_p).abs() < 1e-12 && (pf_b - acc_b).abs() < 1e-12,
                "preflight_params ({pf_b}, {pf_p}) must match redrawn start ({acc_b}, {acc_p}), not rejected P={rej_p}"
            );
            part_a_verified = true;
            break;
        }
    }
    assert!(part_a_verified, "failed to observe a chain-0 check_params redraw in seeds 1..=20");

    // Part B: chain 0's first drawn start passes `check_params` and the filter
    // refuses it (its ESS collapses on Poisson observations). PMMH redraws
    // chain 0, and `preflight_params` holds the start `chain_starts.tsv`
    // records as accepted, not the refused one.
    std::fs::write(dir.join("sir_pois.camdl"), SIR_MODEL).unwrap();
    std::fs::write(dir.join("obs_pois.tsv"), SIR_OBS).unwrap();
    std::fs::write(
        dir.join("fit_ll_redraw.toml"),
        r#"
[model]
camdl = "sir_pois.camdl"
[data.observations]
cases = "obs_pois.tsv"
[estimate]
beta  = { bounds = [0.25, 0.7], prior = { flat = {} } }
gamma = { bounds = [0.1, 0.25], prior = { flat = {} } }
[fixed]
rho = 0.5
N0  = 1000
I0  = 10
[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 2
particles = 60
iterations = 8
burn_in = 2
thin = 1
starts = "uniform"
"#,
    )
    .unwrap();

    let mut part_b_verified = false;
    let mut part_b_log = Vec::new();
    for seed in [9u64, 1, 2, 3, 4, 5, 6, 7, 8, 10] {
        let store = dir.join(format!("store_b_{seed}"));
        let seed_s = seed.to_string();
        let out = run_camdl(
            dir,
            &[
                "fit", "run", "fit_ll_redraw.toml",
                "--store", store.to_str().unwrap(),
                "--seed", &seed_s,
                "--progress", "none",
            ],
        );
        if !out.status.success() {
            part_b_log.push(format!("seed {seed} FAIL: {}", stderr_str(&out).lines().rev().take(3).collect::<Vec<_>>().join(" | ")));
            continue;
        }
        let run = fit_store_support::the_run(&store);
        let cs_txt = std::fs::read_to_string(run.join("chain_starts.tsv")).unwrap();
        let (cols, rows) = parse_chain_starts(&run.join("chain_starts.tsv"));
        let c_col = col_idx(&cols, "chain_id");
        let st_col = col_idx(&cols, "status");
        let b_col = col_idx(&cols, "beta");
        let g_col = col_idx(&cols, "gamma");

        let c0_rows: Vec<&Vec<String>> = rows.iter().filter(|r| r[c_col] == "0").collect();
        part_b_log.push(format!("seed {seed} OK c0_rows={} cs:\n{cs_txt}", c0_rows.len()));
        if c0_rows.len() >= 2 && c0_rows[0][st_col] == "rejected" {
            let first_b: f64 = c0_rows[0][b_col].parse().unwrap();
            let first_g: f64 = c0_rows[0][g_col].parse().unwrap();
            let acc_row = c0_rows.iter().find(|r| r[st_col] == "accepted").unwrap();
            let acc_b: f64 = acc_row[b_col].parse().unwrap();
            let acc_g: f64 = acc_row[g_col].parse().unwrap();
            let summary = fit_store_support::json(&run.join("pmmh_summary.json"));
            let pf_b = summary["preflight_params"]["beta"].as_f64().unwrap();
            let pf_g = summary["preflight_params"]["gamma"].as_f64().unwrap();
            assert!(
                (pf_b - acc_b).abs() < 1e-12 && (pf_g - acc_g).abs() < 1e-12,
                "preflight_params ({pf_b}, {pf_g}) must be the start chain 0 runs from ({acc_b}, {acc_g})"
            );
            assert!(
                (first_b - acc_b).abs() > 1e-9 || (first_g - acc_g).abs() > 1e-9,
                "the refused start ({first_b}, {first_g}) and the accepted one ({acc_b}, {acc_g}) must differ"
            );
            part_b_verified = true;
            break;
        }
    }
    assert!(
        part_b_verified,
        "failed to observe a chain-0 likelihood redraw:\n{}",
        part_b_log.join("\n")
    );
}

// ── Test 16 & Test 17: profile `--rw-sd` conversion ─────────────────────────

#[test]
fn test_16_profile_rw_sd_deterministic_without_start_and_sensitive_to_written_start() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let model = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
    beta  : rate     in [0.05, 1.5]
    gamma : rate     in [0.05, 0.5]
    x     : positive in [1, 100]
    rho   : probability in [0.1, 0.9]
    N0    : count    in [100, 100000]
    I0    : count    in [1, 1000]
}
let N = S + I + R
init { S = N0 - I0  I = I0 }
transitions {
    infection : S --> I @ beta * S * I / N
    recovery  : I --> R @ gamma * I
}
observations {
    cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        cases ~ neg_binomial(mean = rho * projected, r = x)
    }
}
simulate { from = 0 'days  to = 35 'days  dt = 1 'days }
"#;
    std::fs::write(dir.join("sir_x.camdl"), model).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    // (1) No written start: `--rw-sd x=1.0` gives the exact same `z_sd` at two seeds.
    let fit_no_start = r#"
[model]
camdl = "sir_x.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta = { bounds = [0.05, 1.5] }
x    = { bounds = [1, 100] }
[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 1
particles = 20
iterations = 2
cooling = 0.7
loglik_eval = { n_particles = 20, n_replicates = 2 }
dt_check = { enabled = false }
"#;
    std::fs::write(dir.join("fit_none.toml"), fit_no_start).unwrap();

    let run_profile = |fit_name: &str, store_name: &str, seed: &str| -> (f64, String) {
        let store = dir.join(store_name);
        let out = run_camdl(
            dir,
            &[
                "profile", "sir_x.camdl",
                "--fit", fit_name,
                "--store", store.to_str().unwrap(),
                "--sweep", "beta=0.4",
                "--particles", "20",
                "--iterations", "2",
                "--n-starts", "1",
                "--rw-sd", "x=1.0",
                "--output", &format!("{store_name}.tsv"),
                "--seed", seed,
            ],
        );
        assert_ok(&out, &format!("profile {fit_name} seed {seed}"));
        let pts = profile_point_dirs(&store);
        assert_eq!(pts.len(), 1);
        let prov = fit_store_support::json(&pts[0].join("provenance.json"));
        let z_sd = prov["provenance"]["step_conversions"]["x"]["z_sd"]
            .as_f64()
            .expect("step_conversions.x.z_sd");
        let id = fit_store_support::json(&pts[0].join("identity.json"))["run_id"]
            .as_str()
            .unwrap()
            .to_string();
        (z_sd, id)
    };

    let (z1, _) = run_profile("fit_none.toml", "store_s1", "1");
    let (z2, _) = run_profile("fit_none.toml", "store_s2", "2");
    assert_eq!(z1.to_bits(), z2.to_bits(), "z_sd must be seed-independent without written start");

    // (2) Changing written `start` from 15 to 50 changes both `z_sd` and run id.
    std::fs::write(
        dir.join("fit_15.toml"),
        fit_no_start.replace(
            "x    = { bounds = [1, 100] }",
            "x    = { bounds = [1, 100], start = 15 }",
        ),
    )
    .unwrap();
    std::fs::write(
        dir.join("fit_50.toml"),
        fit_no_start.replace(
            "x    = { bounds = [1, 100] }",
            "x    = { bounds = [1, 100], start = 50 }",
        ),
    )
    .unwrap();
    let (z15, id15) = run_profile("fit_15.toml", "store_15", "1");
    let (z50, id50) = run_profile("fit_50.toml", "store_50", "1");
    assert!((z15 - z50).abs() > 1e-6, "z_sd must change between start=15 ({z15}) and start=50 ({z50})");
    assert_ne!(id15, id50, "profile point run id must change when z_sd changes");
}

#[test]
fn test_17_profile_natural_rw_sd_refused_for_open_ended_param_without_start() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let open_model = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
    beta  : rate
    gamma : rate        in [0.05, 0.5]
    rho   : probability in [0.1, 0.9]
    N0    : count       in [100, 100000]
    I0    : count       in [1, 1000]
}
let N = S + I + R
init { S = N0 - I0  I = I0 }
transitions {
    infection : S --> I @ beta * S * I / N
    recovery  : I --> R @ gamma * I
}
observations {
    cases {
        columns       { time : time, cases : count }
        covers        = closing_at(time, 7 'days)
        projected     = incidence(infection)
        emit_schedule = every 7 'days
        cases ~ poisson(rate = rho * projected)
    }
}
simulate { from = 0 'days  to = 35 'days  dt = 1 'days }
"#;
    std::fs::write(dir.join("open.camdl"), open_model).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();
    std::fs::write(
        dir.join("fit_open.toml"),
        r#"
[model]
camdl = "open.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta  = {}
gamma = { bounds = [0.05, 0.5] }
[fixed]
rho = 0.5
N0  = 1000
I0  = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 1
particles = 20
iterations = 2
cooling = 0.7
loglik_eval = { n_particles = 20, n_replicates = 2 }
dt_check = { enabled = false }
"#,
    )
    .unwrap();

    let store = dir.join("store");
    let out = run_camdl(
        dir,
        &[
            "profile", "open.camdl",
            "--fit", "fit_open.toml",
            "--store", store.to_str().unwrap(),
            "--sweep", "gamma=0.2",
            "--particles", "20",
            "--iterations", "2",
            "--n-starts", "1",
            "--rw-sd", "beta=0.05",
            "--output", "prof.tsv",
            "--seed", "1",
        ],
    );
    assert!(
        !out.status.success(),
        "natural-scale --rw-sd on open-ended beta without written start must be refused"
    );
    let e = stderr_str(&out);
    assert!(
        e.contains("`beta`: cannot convert natural-scale `--rw-sd"),
        "the refusal must be the natural-scale conversion one and name beta, got:\n{e}"
    );
}

// ── Test 18: profile shares nuisance starts across every grid point ─────────

#[test]
fn test_18_profile_reuses_nuisance_starts_across_grid_and_needs_no_swept_start() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("sir.camdl"), SIR_MODEL).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();
    std::fs::write(
        dir.join("fit.toml"),
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta  = { bounds = [0.05, 1.5] }
gamma = { bounds = [0.05, 0.5] }
[fixed]
rho = 0.5
N0  = 1000
I0  = 10
[method]
algorithm = "nl-sbplx"
backend = "ode"
chains = 2
starts = "uniform"
dt_check = { enabled = false }
"#,
    )
    .unwrap();

    let store = dir.join("store");
    let out = run_camdl(
        dir,
        &[
            "profile", "sir.camdl",
            "--fit", "fit.toml",
            "--store", store.to_str().unwrap(),
            "--sweep", "beta=0.2,0.4,0.6",
            "--n-starts", "2",
            "--output", "prof.tsv",
            "--seed", "7",
        ],
    );
    assert_ok(&out, "profile multi-grid multi-start");
    let pts = profile_point_dirs(&store);
    assert_eq!(pts.len(), 6, "expected 3 grid points × 2 starts = 6 stored points");

    let mut starts_by_focal: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for pt in &pts {
        let id = fit_store_support::json(&pt.join("identity.json"));
        let focal_beta = id["identity"]["focal"]["beta"].as_f64().unwrap();
        let start_gamma = id["identity"]["start"]["gamma"].as_f64().unwrap();
        let prov = fit_store_support::json(&pt.join("provenance.json"));
        let pp = &prov["provenance"]["parameters_provenance"];
        assert!(pp["beta"].get("value").is_none(), "swept beta needs no written start");
        starts_by_focal
            .entry(focal_beta.to_bits())
            .or_default()
            .push(start_gamma.to_bits());
    }
    assert_eq!(starts_by_focal.len(), 3, "expected 3 distinct focal beta values");
    let mut start_sets: Vec<Vec<u64>> = starts_by_focal
        .into_values()
        .map(|mut v| {
            v.sort_unstable();
            v
        })
        .collect();
    for s in &start_sets {
        assert_eq!(s.len(), 2, "each grid point must have 2 starts");
    }
    let first = start_sets.remove(0);
    for other in start_sets {
        assert_eq!(first, other, "every grid point must receive the exact same nuisance starts");
    }
}

// ── Test 19: `design lhs` byte-identical regardless of written starts ───────

#[test]
fn test_19_design_lhs_byte_identical_regardless_of_written_starts() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("sir.camdl"), SIR_MODEL).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    let mut outputs: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
    for (tag, est) in [
        ("none", "beta = { bounds = [0.05, 1.5] }\ngamma = { bounds = [0.05, 0.5] }"),
        ("s1", "beta = { bounds = [0.05, 1.5], start = 0.2 }\ngamma = { bounds = [0.05, 0.5], start = 0.1 }"),
        ("s2", "beta = { bounds = [0.05, 1.5], start = 1.2 }\ngamma = { bounds = [0.05, 0.5], start = 0.45 }"),
    ] {
        let fname = format!("fit_{tag}.toml");
        std::fs::write(
            dir.join(&fname),
            format!(
                r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
{est}
[fixed]
rho = 0.5
N0  = 1000
I0  = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 2
particles = 20
iterations = 2
cooling = 0.7
"#
            ),
        )
        .unwrap();
        let out = run_camdl(
            dir,
            &["design", "lhs", "sir.camdl", "--fit", &fname, "--n", "5", "--seed", "11"],
        );
        assert_ok(&out, &format!("design lhs {tag}"));
        outputs.insert(tag, out.stdout);
    }

    assert_eq!(outputs["none"], outputs["s1"], "design lhs must ignore written starts (s1)");
    assert_eq!(outputs["none"], outputs["s2"], "design lhs must ignore written starts (s2)");

    // The design this command wrote for this config and seed before estimated
    // parameters were left unbound (camdl at `cac29c4bc`).
    const DESIGN_BEFORE: [(f64, f64); 5] = [
        (0.1867685185454392, 0.08371689596529791),
        (1.464554985199934, 0.16484207311665838),
        (0.054507694040815916, 0.3580598600046637),
        (0.24268119338981214, 0.07491930752075718),
        (0.5934930070468694, 0.30105941299685973),
    ];
    let text = String::from_utf8(outputs["none"].clone()).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "point_id\tbeta\tgamma");
    assert_eq!(lines.len(), 6, "header + 5 LHS rows");
    for (i, (line, (beta, gamma))) in lines[1..].iter().zip(DESIGN_BEFORE).enumerate() {
        let cells: Vec<&str> = line.split('\t').collect();
        assert_eq!(cells[0], i.to_string());
        for (name, cell, want) in [("beta", cells[1], beta), ("gamma", cells[2], gamma)] {
            let got: f64 = cell.parse().unwrap();
            assert!(
                (got - want).abs() <= LHS_PIN_REL_TOL * want.abs(),
                "point {i}, `{name}`: design lhs wrote {got}, and wrote {want} before"
            );
        }
    }
}

/// Relative tolerance of the `design lhs` pin. Both parameters are drawn on
/// the log scale through `f64::powf`, whose last bits the Rust standard
/// library leaves to the platform.
const LHS_PIN_REL_TOL: f64 = 1e-12;
