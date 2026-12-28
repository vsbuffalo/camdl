//! End-to-end integration tests for
//! `docs/dev/proposals/2026-12-21-reproducible-chain-starts.md`:
//!
//! 1. Committed known-answer start table (`fixtures/reproducible_starts/`).
//! 2. Inputs that must not change a start (9 invariance cases + 4 negative controls).
//! 3. Parity between `camdl fit starts` and `camdl fit run` across IF2, PGAS,
//!    PMMH, MH, NLopt, and a Fourier model with `check_params` redraws, plus
//!    `--seed` / `fit_seeds` rules.
//! 4. Fourier `check_params` redraw notes on stderr of `fit starts` and `fit run`.
//! 5. Validation and unused `starts`/`start_scale` startup notes.
//! 6. LHS unchanged (`camdl design lhs` and `starts = "lhs"`).
//! 7. Pipeline from a table to a fit: screening (`simulate`/`pfilter --sweep-file`),
//!    3-cell factorial alignment (including a `check_params`-redraw cell), and
//!    no-store / no-data (unanchored vs. anchored).

mod fit_store_support;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Relative tolerance for committed known-answer checks on mapped values that
/// call `f64::powf` (log scale) or `f64::exp` (`uniform_unconstrained` sigmoid).
/// The Rust standard library documents both as having platform- and
/// version-dependent precision (`library/std/src/num/f64.rs`, "Unspecified
/// precision").
const MAPPED_VALUE_REL_TOL: f64 = 1e-15;

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../target/release/camdl")
}

fn camdlc_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe")
}

fn fixture_dir() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("tests/fixtures/reproducible_starts")
}

fn run_camdl(cwd: &Path, args: &[&str]) -> Output {
    let bin = binary();
    assert!(bin.exists(), "release camdl binary missing: {}", bin.display());
    let camdlc = camdlc_bin();
    assert!(camdlc.exists(), "camdlc missing: {}", camdlc.display());
    Command::new(&bin)
        .current_dir(cwd)
        .env("CAMDL_COMPILER", &camdlc)
        .env("CAMDLC", &camdlc)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("NO_COLOR", "1")
        .args(args)
        .output()
        .expect("spawn camdl")
}

fn stdout_str(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr_str(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn assert_ok(o: &Output, ctx: &str) -> (String, String) {
    assert!(
        o.status.success(),
        "{ctx} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        stdout_str(o),
        stderr_str(o),
    );
    (stdout_str(o), stderr_str(o))
}

/// Parse a `point_id\t<params...>` TSV into `(header, Vec<BTreeMap<col, f64>>)`.
fn parse_starts_tsv(text: &str) -> (Vec<String>, Vec<BTreeMap<String, f64>>) {
    assert!(!text.contains('#'), "start table TSV must contain no `#` comment lines:\n{text}");
    assert!(text.ends_with('\n'), "start table TSV must end with a newline");
    let mut lines = text.lines().filter(|l| !l.is_empty());
    let header: Vec<String> = lines.next().expect("header").split('\t').map(String::from).collect();
    assert_eq!(header[0], "point_id", "column 0 must be point_id, got {header:?}");
    let mut rows = Vec::new();
    for (idx, line) in lines.enumerate() {
        let cells: Vec<&str> = line.split('\t').collect();
        assert_eq!(cells.len(), header.len(), "row {idx} width mismatch: {line}");
        assert_eq!(cells[0], idx.to_string(), "row {idx} point_id mismatch");
        let mut map = BTreeMap::new();
        for (col, cell) in header[1..].iter().zip(&cells[1..]) {
            let v: f64 = cell.parse().unwrap_or_else(|e| panic!("row {idx} {col}={cell}: {e}"));
            map.insert(col.clone(), v);
        }
        rows.push(map);
    }
    (header, rows)
}

/// Parse `chain_starts.tsv`, returning the initial `check_params`-passing row
/// per chain (first row that is either `accepted` or `rejected` with an ESS /
/// filter reason — i.e. skipping `check_params` rejections which have empty
/// ESS and `fourier` reason).
fn parse_chain_starts_initial_post_check(path: &Path) -> BTreeMap<usize, BTreeMap<String, f64>> {
    let txt = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut lines = txt.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let cols: Vec<String> = lines.next().expect("header").split('\t').map(String::from).collect();
    let cid_i = cols.iter().position(|c| c == "chain_id").unwrap();
    let status_i = cols.iter().position(|c| c == "status").unwrap();
    let reason_i = cols.iter().position(|c| c == "reason").unwrap();
    let ess_i = cols.iter().position(|c| c == "ess").unwrap();
    let param_start = cols
        .iter()
        .position(|c| c == "parent_chain")
        .or_else(|| cols.iter().position(|c| c == "source"))
        .unwrap()
        + 1;
    let param_end = ess_i;

    let mut out: BTreeMap<usize, BTreeMap<String, f64>> = BTreeMap::new();
    for line in lines {
        let cells: Vec<&str> = line.split('\t').collect();
        let cid: usize = cells[cid_i].parse().unwrap();
        if out.contains_key(&cid) {
            continue;
        }
        let status = cells[status_i];
        let reason = cells[reason_i];
        let ess = cells[ess_i];
        // A `check_params` rejection has status=="rejected", empty ess, and a check_params reason.
        if status == "rejected" && ess.is_empty() && reason.contains("fourier") {
            continue;
        }
        let mut row = BTreeMap::new();
        for idx in param_start..param_end {
            row.insert(cols[idx].clone(), cells[idx].parse::<f64>().unwrap());
        }
        out.insert(cid, row);
    }
    out
}

const SIR_OBS: &str = "time\tcases\n7\t12\n14\t18\n21\t22\n28\t20\n35\t15\n";
const SIR_OBS_ALT: &str = "time\tcases\n7\t50\n14\t80\n21\t95\n28\t60\n35\t30\n";

fn sir_model(rho_decl: &str, with_table: bool, with_scenario: bool, anchored: bool) -> String {
    let table_block = if with_table {
        "forcing {\n    cal : interpolated 'ratio {\n        data = external(\"cal\")\n        time_col = \"time\"\n        value_col = \"mult\"\n        method = constant\n    }\n}\n"
    } else {
        ""
    };
    let mult_expr = if with_table { " * cal" } else { "" };
    let scenario_block = if with_scenario {
        "scenarios {\n    baseline { set = { gamma = 0.2 } }\n    fast { set = { gamma = 0.35 } }\n}\n"
    } else {
        ""
    };
    let sim_from = if anchored { "first_obs" } else { "0 'days" };
    format!(
        r#"
time_unit = 'days

compartments {{ S, I, R }}

parameters {{
    beta  : rate        in [0.05, 5.0]
    gamma : rate        in [0.01, 2.0]
    {rho_decl}
    N0    : count       in [100, 100000]
    I0    : count       in [1, 1000]
}}

{table_block}
let N = S + I + R

init {{
    S = N0 - I0
    I = I0
}}

transitions {{
    infection : S --> I @ beta{mult_expr} * S * I / N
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

{scenario_block}
simulate {{
    from = {sim_from}
    to   = 35 'days
    dt   = 1 'days
}}
"#
    )
}

fn fourier_model() -> String {
    r#"
time_unit = 'days

compartments { S, I, R }

parameters {
    beta  : rate        in [0.05, 5.0]
    gamma : rate        in [0.01, 2.0]
    rho   : probability in [0.05, 0.95]
    P     : real dim T  in [-10 'days, 10 'days]
    N0    : count       in [100, 100000]
    I0    : count       in [1, 1000]
}

forcing {
    seasonal : fourier 'ratio {
        period    = P
        harmonics = [[0.15, 0.05]]
    }
}

let N = S + I + R

init {
    S = N0 - I0
    I = I0
}

transitions {
    infection : S --> I @ beta * (1 + seasonal(t)) * S * I / N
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
"#
    .to_string()
}

// ── 1. Committed known-answer table ─────────────────────────────────────────

#[test]
fn committed_known_answer_start_table_matches_fit_starts() {
    let fx = fixture_dir();
    let expected_text = std::fs::read_to_string(fx.join("starts.tsv"))
        .expect("committed fixture starts.tsv must exist");
    let (exp_hdr, exp_rows) = parse_starts_tsv(&expected_text);

    let (actual_text, _stderr) = assert_ok(
        &run_camdl(&fx, &["fit", "starts", "fit.toml", "--seed", "7"]),
        "fit starts on committed fixture",
    );
    let (act_hdr, act_rows) = parse_starts_tsv(&actual_text);
    assert_eq!(act_hdr, exp_hdr);
    assert_eq!(act_rows.len(), exp_rows.len());
    for (i, (act, exp)) in act_rows.iter().zip(&exp_rows).enumerate() {
        // `beta` is log-scaled under `uniform_unconstrained`: check relative tol 1e-15.
        let rel_b = (act["beta"] - exp["beta"]).abs() / exp["beta"].abs();
        assert!(rel_b <= MAPPED_VALUE_REL_TOL, "row {i} beta rel err {rel_b}");
        // `rho` is linear-scaled under `uniform_unconstrained` (uses exp for sigmoid):
        // check relative tol 1e-15 (and exact bits on same platform).
        let rel_r = (act["rho"] - exp["rho"]).abs() / exp["rho"].abs();
        assert!(rel_r <= MAPPED_VALUE_REL_TOL, "row {i} rho rel err {rel_r}");
    }
}

// ── 2. Inputs that must not change a start (+ negative controls) ────────────

#[test]
fn inputs_that_must_not_change_a_start_and_negative_controls() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    std::fs::write(
        dir.join("model_a.camdl"),
        sir_model("rho : probability in [0.05, 0.95]", true, true, false),
    )
    .unwrap();
    // Variant declaring `rho` as `positive` instead of `probability` (2e).
    std::fs::write(
        dir.join("model_b.camdl"),
        sir_model("rho : positive in [0.001, 10.0]", true, true, false),
    )
    .unwrap();
    std::fs::write(dir.join("obs1.tsv"), SIR_OBS).unwrap();
    std::fs::write(dir.join("obs2.tsv"), SIR_OBS_ALT).unwrap();
    std::fs::write(dir.join("cal1.tsv"), "time\tmult\n0\t1.0\n35\t1.0\n").unwrap();
    std::fs::write(dir.join("cal2.tsv"), "time\tmult\n0\t2.0\n35\t0.5\n").unwrap();

    let run_starts = |name: &str, toml: &str, extra: &[&str]| -> Vec<BTreeMap<String, f64>> {
        let p = dir.join(format!("{name}.toml"));
        std::fs::write(&p, toml).unwrap();
        let mut args = vec!["fit", "starts", p.to_str().unwrap(), "--seed", "7"];
        args.extend_from_slice(extra);
        let (out, _) = assert_ok(&run_camdl(dir, &args), name);
        parse_starts_tsv(&out).1
    };

    let base_toml = r#"
[model]
camdl = "model_a.camdl"

[data.observations]
cases = "obs1.tsv"

[data.tables]
cal = "cal1.tsv"

[estimate.beta]
bounds      = [0.05, 5.0]
starts      = [0.1, 1.5]
start_scale = "log"

[estimate.rho]
bounds      = [0.05, 0.95]
starts      = [0.15, 0.85]
start_scale = "linear"

[fixed]
gamma = 0.2
N0    = 1000
I0    = 10

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 4
particles  = 30
iterations = 2
cooling    = 0.7
starts     = "uniform_unconstrained"
"#;
    let base = run_starts("base", base_toml, &[]);
    let assert_shared_eq = |label: &str, other: &[BTreeMap<String, f64>], params: &[&str], rows: usize| {
        for c in 0..rows {
            for &p in params {
                assert_eq!(
                    base[c][p].to_bits(),
                    other[c][p].to_bits(),
                    "{label}: row {c} param {p} changed ({} vs {})",
                    base[c][p],
                    other[c][p],
                );
            }
        }
    };

    // 1. Estimated parameter added (`gamma` moved from fixed to estimate) and removed (`rho` fixed).
    let added = run_starts(
        "added",
        &base_toml
            .replace("[fixed]\ngamma = 0.2\n", "[estimate.gamma]\nbounds = [0.01, 2.0]\nstarts = [0.05, 0.5]\nstart_scale = \"log\"\n\n[fixed]\n"),
        &[],
    );
    assert_shared_eq("added gamma", &added, &["beta", "rho"], 4);

    let removed = run_starts(
        "removed",
        &base_toml
            .replace("[estimate.rho]\nbounds      = [0.05, 0.95]\nstarts      = [0.15, 0.85]\nstart_scale = \"linear\"\n", "")
            .replace("[fixed]\n", "[fixed]\nrho = 0.5\n"),
        &[],
    );
    assert_shared_eq("removed rho", &removed, &["beta"], 4);

    // 2. `bounds` narrowed and widened around fixed `starts` (2b).
    let bounds_narrow = run_starts("bounds_narrow", &base_toml.replace("bounds      = [0.05, 5.0]", "bounds      = [0.08, 2.5]"), &[]);
    assert_shared_eq("bounds narrowed", &bounds_narrow, &["beta", "rho"], 4);
    // Widen `beta`'s bounds inside model_a's wider variant (`beta : rate in [0.005, 50.0]`).
    std::fs::write(
        dir.join("model_wide.camdl"),
        sir_model("rho : probability in [0.05, 0.95]", true, true, false)
            .replace("beta  : rate        in [0.05, 5.0]", "beta  : rate        in [0.005, 50.0]"),
    )
    .unwrap();
    let bounds_wide = run_starts(
        "bounds_wide",
        &base_toml
            .replace("model_a.camdl", "model_wide.camdl")
            .replace("bounds      = [0.05, 5.0]", "bounds      = [0.01, 25.0]"),
        &[],
    );
    assert_shared_eq("bounds widened", &bounds_wide, &["beta", "rho"], 4);

    // 3. `--chains 1` and `--chains 12` share prefix rows with 4 chains (2d).
    let c1 = run_starts("c1", base_toml, &["--chains", "1"]);
    let c12 = run_starts("c12", base_toml, &["--chains", "12"]);
    assert_eq!(c1.len(), 1);
    assert_eq!(c12.len(), 12);
    assert_shared_eq("chains 1 prefix", &c1, &["beta", "rho"], 1);
    assert_shared_eq("chains 12 prefix", &c12, &["beta", "rho"], 4);

    // 4. Model variant with different `ParamKind` for `rho` (2e).
    let kind_b = run_starts("kind_b", &base_toml.replace("model_a.camdl", "model_b.camdl"), &[]);
    assert_shared_eq("different ParamKind", &kind_b, &["beta", "rho"], 4);

    // 5. `[method]` changed across if2, pgas, pmmh, mh, nl-sbplx with rule held at uniform_unconstrained.
    for (tag, method_block) in [
        ("pgas", "algorithm = \"pgas\"\nbackend = \"chain_binomial\"\nchains = 4\nparticles = 20\nsweeps = 4\nburn_in = 1\nstarts = \"uniform_unconstrained\"\n"),
        ("pmmh", "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 4\nparticles = 20\niterations = 10\nburn_in = 2\nstarts = \"uniform_unconstrained\"\n"),
        ("mh", "algorithm = \"mh\"\nbackend = \"ode\"\nchains = 4\niterations = 10\nburn_in = 2\nstarts = \"uniform_unconstrained\"\n"),
        ("sbplx", "algorithm = \"nl-sbplx\"\nbackend = \"ode\"\nchains = 4\nstarts = \"uniform_unconstrained\"\n"),
    ] {
        let mut t = base_toml.split("[method]").next().unwrap().to_string();
        t.push_str("[method]\n");
        t.push_str(method_block);
        let m = run_starts(tag, &t, &[]);
        assert_shared_eq(tag, &m, &["beta", "rho"], 4);
    }

    // 6. `[fixed]` value changed.
    let fixed_diff = run_starts("fixed_diff", &base_toml.replace("gamma = 0.2", "gamma = 0.45"), &[]);
    assert_shared_eq("fixed changed", &fixed_diff, &["beta", "rho"], 4);

    // 7. Observation file and `[data.tables]` table replaced by others — tested
    //    both on an unanchored model and on an anchored model (`from = first_obs,
    //    to = last_obs`) that actually reads the observation file.
    let data_diff = run_starts(
        "data_diff",
        &base_toml.replace("obs1.tsv", "obs2.tsv").replace("cal1.tsv", "cal2.tsv"),
        &[],
    );
    assert_shared_eq("obs and table changed", &data_diff, &["beta", "rho"], 4);

    std::fs::write(
        dir.join("model_anchored.camdl"),
        sir_model("rho : probability in [0.05, 0.95]", true, true, true),
    )
    .unwrap();
    let anc_obs1 = run_starts(
        "anc_obs1",
        &base_toml.replace("model_a.camdl", "model_anchored.camdl"),
        &[],
    );
    let anc_obs2 = run_starts(
        "anc_obs2",
        &base_toml
            .replace("model_a.camdl", "model_anchored.camdl")
            .replace("obs1.tsv", "obs2.tsv"),
        &[],
    );
    assert_shared_eq("anchored obs1", &anc_obs1, &["beta", "rho"], 4);
    assert_shared_eq("anchored obs2", &anc_obs2, &["beta", "rho"], 4);

    // 8. Scenario changed.
    let scen_base = run_starts(
        "scen_base",
        &base_toml.replace("gamma = 0.2\n", "").replace("[model]", "scenario = \"baseline\"\n\n[model]"),
        &[],
    );
    let scen_fast = run_starts(
        "scen_fast",
        &base_toml.replace("gamma = 0.2\n", "").replace("[model]", "scenario = \"fast\"\n\n[model]"),
        &[],
    );
    assert_shared_eq("scenario baseline", &scen_base, &["beta", "rho"], 4);
    assert_shared_eq("scenario fast", &scen_fast, &["beta", "rho"], 4);

    // 9. Under `from_prior`, changing one parameter's prior leaves the other bit-identical.
    let fp_a = run_starts(
        "fp_a",
        r#"
[model]
camdl = "model_a.camdl"
[data.observations]
cases = "obs1.tsv"
[data.tables]
cal = "cal1.tsv"
[estimate.beta]
bounds = [0.05, 5.0]
prior  = { log_normal = { mu = -1.0, sigma = 0.3 } }
[estimate.rho]
bounds = [0.05, 0.95]
prior  = { beta = { alpha = 2.0, beta = 2.0 } }
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 4
particles = 30
iterations = 2
cooling = 0.7
starts = "from_prior"
"#,
        &[],
    );
    let fp_b = run_starts(
        "fp_b",
        r#"
[model]
camdl = "model_a.camdl"
[data.observations]
cases = "obs1.tsv"
[data.tables]
cal = "cal1.tsv"
[estimate.beta]
bounds = [0.05, 5.0]
prior  = { log_normal = { mu = -1.0, sigma = 0.3 } }
[estimate.rho]
bounds = [0.05, 0.95]
prior  = { beta = { alpha = 8.0, beta = 2.0 } }
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 4
particles = 30
iterations = 2
cooling = 0.7
starts = "from_prior"
"#,
        &[],
    );
    for c in 0..4 {
        assert_eq!(fp_a[c]["beta"].to_bits(), fp_b[c]["beta"].to_bits(), "from_prior beta must be unchanged when rho prior changes");
        assert_ne!(fp_a[c]["rho"].to_bits(), fp_b[c]["rho"].to_bits(), "rho prior change must change rho");
    }

    // Negative controls: seed, rule, starts range, start_scale each change the table.
    let diff_seed = {
        let p = dir.join("base.toml");
        let (o, _) = assert_ok(&run_camdl(dir, &["fit", "starts", p.to_str().unwrap(), "--seed", "8"]), "diff seed");
        parse_starts_tsv(&o).1
    };
    assert_ne!(base[0]["beta"].to_bits(), diff_seed[0]["beta"].to_bits(), "different seed must change starts");

    let diff_rule = run_starts("diff_rule", &base_toml.replace("uniform_unconstrained", "uniform"), &[]);
    assert_ne!(base[0]["beta"].to_bits(), diff_rule[0]["beta"].to_bits(), "different rule must change starts");

    let diff_box = run_starts("diff_box", &base_toml.replace("[0.1, 1.5]", "[0.2, 3.0]"), &[]);
    assert_ne!(base[0]["beta"].to_bits(), diff_box[0]["beta"].to_bits(), "different starts range must change starts");
    assert_eq!(base[0]["rho"].to_bits(), diff_box[0]["rho"].to_bits(), "sibling rho must remain equal");

    let diff_scale = run_starts("diff_scale", &base_toml.replace("start_scale = \"log\"", "start_scale = \"linear\""), &[]);
    assert_ne!(base[0]["beta"].to_bits(), diff_scale[0]["beta"].to_bits(), "different start_scale must change starts");
    assert_eq!(base[0]["rho"].to_bits(), diff_scale[0]["rho"].to_bits(), "sibling rho must remain equal");
}

// ── 3 & 4. Parity with `camdl fit run`, seed rules, Fourier redraw notes ────

#[test]
fn parity_with_fit_run_across_all_methods_seed_rules_and_fourier_redraw_notes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("sir.camdl"), sir_model("rho : probability in [0.05, 0.95]", false, false, false)).unwrap();
    std::fs::write(dir.join("fourier.camdl"), fourier_model()).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    // Parity across IF2, PGAS, PMMH, MH.
    for (tag, method_block, method_dir_name) in [
        (
            "if2",
            "algorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 30\niterations = 2\ncooling = 0.7\nstarts = \"uniform_unconstrained\"\n[method.perturbation]\nbeta = 0.05\nrho = 0.05\n",
            "if2",
        ),
        (
            "pgas",
            "algorithm = \"pgas\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 20\nsweeps = 4\nburn_in = 1\nstarts = \"uniform_unconstrained\"\n",
            "pgas",
        ),
        (
            "pmmh",
            "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 2\nparticles = 20\niterations = 6\nburn_in = 2\nstarts = \"uniform_unconstrained\"\n[method.proposal]\nbeta = 0.05\nrho = 0.05\n",
            "pmmh",
        ),
        (
            "mh",
            "algorithm = \"mh\"\nbackend = \"ode\"\nchains = 2\niterations = 10\nburn_in = 2\nstarts = \"uniform_unconstrained\"\n[method.proposal]\nbeta = 0.05\nrho = 0.05\n",
            "mh",
        ),
    ] {
        let cfg = dir.join(format!("fit_{tag}.toml"));
        std::fs::write(
            &cfg,
            format!(
                r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds      = [0.05, 5.0]
starts      = [0.2, 0.8]
start_scale = "log"
prior       = {{ log_normal = {{ mu = -1.0, sigma = 0.3 }} }}
[estimate.rho]
bounds      = [0.05, 0.95]
starts      = [0.2, 0.8]
start_scale = "linear"
prior       = {{ beta = {{ alpha = 2.0, beta = 2.0 }} }}
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
{method_block}
"#
            ),
        )
        .unwrap();

        let (tsv, starts_err) = assert_ok(
            &run_camdl(dir, &["fit", "starts", cfg.to_str().unwrap(), "--seed", "7"]),
            &format!("fit starts {tag}"),
        );
        assert!(
            !starts_err.contains("was redrawn whole"),
            "{tag}: clean config must not print check_params redraw note:\n{starts_err}"
        );
        let (_, expected_rows) = parse_starts_tsv(&tsv);

        let store = dir.join(format!("store_{tag}"));
        let (_, run_err) = assert_ok(
            &run_camdl(
                dir,
                &[
                    "fit", "run", cfg.to_str().unwrap(),
                    "--seed", "7",
                    "--store", store.to_str().unwrap(),
                    "--progress", "none",
                ],
            ),
            &format!("fit run {tag}"),
        );
        assert!(
            !run_err.contains("was redrawn whole"),
            "{tag}: clean fit run must not print check_params redraw note:\n{run_err}"
        );
        let runs = fit_store_support::runs_of_method(&store, method_dir_name);
        assert_eq!(runs.len(), 1);
        let actual = parse_chain_starts_initial_post_check(&runs[0].join("chain_starts.tsv"));
        for (cid, exp) in expected_rows.iter().enumerate() {
            for p in ["beta", "rho"] {
                assert_eq!(
                    actual[&cid][p].to_bits(),
                    exp[p].to_bits(),
                    "{tag} chain {cid} param {p}: fit starts != fit run chain_starts.tsv",
                );
            }
        }
    }

    // Parity for NLopt (`nl-sbplx`): deterministic optimizer run with `uniform_unconstrained`
    // vs `--starts from_table=<fit starts output>` produces identical `chain_results.tsv`.
    let nlopt_cfg = dir.join("fit_nlopt.toml");
    std::fs::write(
        &nlopt_cfg,
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds      = [0.05, 5.0]
starts      = [0.2, 0.8]
start_scale = "log"
[estimate.rho]
bounds      = [0.05, 0.95]
starts      = [0.2, 0.8]
start_scale = "linear"
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
algorithm = "nl-sbplx"
backend   = "ode"
chains    = 2
max_evals = 20
dt_check  = { enabled = false }
starts    = "uniform_unconstrained"
"#,
    )
    .unwrap();
    let nlopt_tsv = dir.join("nlopt_starts.tsv");
    assert_ok(
        &run_camdl(
            dir,
            &["fit", "starts", nlopt_cfg.to_str().unwrap(), "--seed", "7", "-o", nlopt_tsv.to_str().unwrap()],
        ),
        "fit starts nlopt",
    );
    let store_nl_direct = dir.join("store_nl_direct");
    let store_nl_tbl = dir.join("store_nl_tbl");
    let (_, nl_run_err) = assert_ok(
        &run_camdl(dir, &["fit", "run", nlopt_cfg.to_str().unwrap(), "--seed", "7", "--store", store_nl_direct.to_str().unwrap(), "--progress", "none"]),
        "fit run nlopt direct",
    );
    assert!(
        !nl_run_err.contains("was redrawn whole"),
        "clean nl-sbplx fit run must not print check_params redraw note:\n{nl_run_err}"
    );
    assert_ok(
        &run_camdl(
            dir,
            &[
                "fit", "run", nlopt_cfg.to_str().unwrap(),
                "--starts", &format!("from_table={}", nlopt_tsv.display()),
                "--seed", "7",
                "--store", store_nl_tbl.to_str().unwrap(),
                "--progress", "none",
            ],
        ),
        "fit run nlopt from_table",
    );
    // Issue 5: compare NLopt's recorded eval-1 start points in `opt_trace.tsv`
    // (written with exact round-trip `{v}`) bit-for-bit against `fit starts`.
    let (_, nl_expected) = parse_starts_tsv(&std::fs::read_to_string(&nlopt_tsv).unwrap());
    let nl_direct_dir = &fit_store_support::runs_of_method(&store_nl_direct, "nl-sbplx")[0];
    let opt_trace = std::fs::read_to_string(nl_direct_dir.join("opt_trace.tsv")).unwrap();
    let mut trace_lines = opt_trace.lines();
    let trace_hdr: Vec<&str> = trace_lines.next().unwrap().split('\t').collect();
    let col_chain = trace_hdr.iter().position(|h| *h == "chain").unwrap();
    let col_eval = trace_hdr.iter().position(|h| *h == "eval").unwrap();
    let col_beta = trace_hdr.iter().position(|h| *h == "beta").unwrap();
    let col_rho = trace_hdr.iter().position(|h| *h == "rho").unwrap();
    let mut eval1: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for line in trace_lines {
        if line.trim().is_empty() { continue; }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols[col_eval] == "1" {
            let cid: usize = cols[col_chain].parse().unwrap();
            let b: f64 = cols[col_beta].parse().unwrap();
            let r: f64 = cols[col_rho].parse().unwrap();
            eval1.insert(cid, (b, r));
        }
    }
    assert_eq!(eval1.len(), nl_expected.len(), "expected one eval=1 row per chain in opt_trace.tsv");
    for (cid, exp) in nl_expected.iter().enumerate() {
        let (b, r) = eval1[&cid];
        assert_eq!(b.to_bits(), exp["beta"].to_bits(), "nl-sbplx chain {cid} beta eval-1 start != fit starts");
        assert_eq!(r.to_bits(), exp["rho"].to_bits(), "nl-sbplx chain {cid} rho eval-1 start != fit starts");
    }
    let res_direct = std::fs::read_to_string(nl_direct_dir.join("chain_results.tsv")).unwrap();
    let res_tbl = std::fs::read_to_string(fit_store_support::runs_of_method(&store_nl_tbl, "nl-sbplx")[0].join("chain_results.tsv")).unwrap();
    assert_eq!(res_direct, res_tbl, "nl-sbplx direct vs from_table must produce identical chain_results.tsv");

    // Seed rules: default seed is 1; `--seed` + `fit_seeds` refused; multi-seed `fit_seeds` refused.
    let (tsv_default, _) = assert_ok(&run_camdl(dir, &["fit", "starts", nlopt_cfg.to_str().unwrap()]), "default seed");
    let (tsv_seed1, _) = assert_ok(&run_camdl(dir, &["fit", "starts", nlopt_cfg.to_str().unwrap(), "--seed", "1"]), "explicit seed 1");
    assert_eq!(tsv_default, tsv_seed1, "default seed of `fit starts` must be 1");

    // File name deliberately avoids "fit_seeds" so the refusal check cannot match the path.
    let cfg_seeds_one = dir.join("one_seed.toml");
    std::fs::write(&cfg_seeds_one, format!("fit_seeds = [7]\n{}", std::fs::read_to_string(&nlopt_cfg).unwrap())).unwrap();
    let (tsv_fit_seeds_7, _) = assert_ok(&run_camdl(dir, &["fit", "starts", cfg_seeds_one.to_str().unwrap()]), "single fit_seeds");
    assert_eq!(tsv_fit_seeds_7, std::fs::read_to_string(&nlopt_tsv).unwrap());
    let conflict = run_camdl(dir, &["fit", "starts", cfg_seeds_one.to_str().unwrap(), "--seed", "7"]);
    assert!(!conflict.status.success(), "--seed with fit_seeds must be refused");
    let conflict_err = stderr_str(&conflict);
    assert!(
        conflict_err.contains("declares `fit_seeds`, which replaces it, so the flag would change nothing"),
        "expected exact --seed + fit_seeds refusal, got:\n{conflict_err}"
    );

    let cfg_seeds_multi = dir.join("fit_seeds_multi.toml");
    std::fs::write(&cfg_seeds_multi, format!("fit_seeds = [1, 2]\n{}", std::fs::read_to_string(&nlopt_cfg).unwrap())).unwrap();
    let multi = run_camdl(dir, &["fit", "starts", cfg_seeds_multi.to_str().unwrap()]);
    assert!(!multi.status.success(), "multi-seed fit_seeds must be refused");
    assert!(stderr_str(&multi).contains("one seed"));

    // Fourier model with `P` box spanning negative values -> `check_params` redraws & notes on BOTH commands.
    let fourier_cfg = dir.join("fit_fourier.toml");
    std::fs::write(
        &fourier_cfg,
        r#"
[model]
camdl = "fourier.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds      = [0.05, 5.0]
starts      = [0.2, 0.8]
start_scale = "log"
[estimate.P]
bounds      = [-10, 10]
starts      = [-8, 8]
start_scale = "linear"
[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10
[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 8
particles  = 30
iterations = 2
cooling    = 0.7
starts     = "uniform_unconstrained"
[method.perturbation]
beta = 0.05
P    = 0.05
"#,
    )
    .unwrap();
    let (f_tsv, f_starts_err) = assert_ok(
        &run_camdl(dir, &["fit", "starts", fourier_cfg.to_str().unwrap(), "--seed", "7"]),
        "fit starts fourier",
    );
    let (_, f_exp) = parse_starts_tsv(&f_tsv);
    let store_f = dir.join("store_fourier");
    let (_, f_run_err) = assert_ok(
        &run_camdl(dir, &["fit", "run", fourier_cfg.to_str().unwrap(), "--seed", "7", "--store", store_f.to_str().unwrap(), "--progress", "none"]),
        "fit run fourier",
    );
    let f_actual = parse_chain_starts_initial_post_check(
        &fit_store_support::runs_of_method(&store_f, "if2")[0].join("chain_starts.tsv"),
    );
    for (cid, exp) in f_exp.iter().enumerate() {
        assert_eq!(f_actual[&cid]["beta"].to_bits(), exp["beta"].to_bits(), "fourier chain {cid} beta parity");
        assert_eq!(f_actual[&cid]["P"].to_bits(), exp["P"].to_bits(), "fourier chain {cid} P parity");
        assert!(exp["P"] > 0.0, "accepted Fourier P must be > 0");
    }
    // At least one chain must have been redrawn on P <= 0, and both commands must name the exact same chains.
    let mut redrawn_rows = Vec::new();
    for cid in 0..8 {
        let row_tag = format!("row {cid} was redrawn whole: check_params refused its first draw");
        let chain_tag = format!("chain {cid} was redrawn whole: check_params refused its first draw");
        let in_starts = f_starts_err.contains(&row_tag);
        let in_run = f_run_err.contains(&chain_tag);
        assert_eq!(in_starts, in_run, "redraw note mismatch for chain {cid}:\nfit starts:\n{f_starts_err}\nfit run:\n{f_run_err}");
        if in_starts {
            redrawn_rows.push(cid);
        }
    }
    assert!(!redrawn_rows.is_empty(), "expected at least one Fourier check_params redraw in 8 chains");
    assert!(f_starts_err.contains("fourier forcing period must be positive"));
    assert!(f_run_err.contains("fourier forcing period must be positive"));
}

// ── 5. Validation and unused notes end-to-end ───────────────────────────────

#[test]
fn validation_and_unused_start_box_notes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("sir.camdl"), sir_model("rho : probability in [0.05, 0.95]", false, false, false)).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    // Bare `starts` without `start_scale` is refused naming param and both spellings.
    let bare = dir.join("bare.toml");
    std::fs::write(
        &bare,
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
starts = [0.2, 0.8]
[fixed]
gamma = 0.2
rho = 0.5
N0 = 1000
I0 = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 2
particles = 20
iterations = 2
cooling = 0.7
starts = "uniform_unconstrained"
"#,
    )
    .unwrap();
    let out = run_camdl(dir, &["fit", "starts", bare.to_str().unwrap()]);
    assert!(!out.status.success());
    let err = stderr_str(&out);
    assert!(err.contains("beta") && err.contains("\"linear\"") && err.contains("\"log\""), "{err}");

    // `start_scale = "log"` with lower draw bound <= 0 is refused (use an
    // unwalled `beta : rate` so `starts = [0.0, 0.8]` is inside resolved bounds [0, inf)).
    std::fs::write(
        dir.join("sir_unwalled.camdl"),
        sir_model("rho : probability in [0.05, 0.95]", false, false, false)
            .replace("beta  : rate        in [0.05, 5.0]", "beta  : rate"),
    )
    .unwrap();
    let bad_log = dir.join("bad_log.toml");
    std::fs::write(
        &bad_log,
        std::fs::read_to_string(&bare)
            .unwrap()
            .replace("sir.camdl", "sir_unwalled.camdl")
            .replace("starts = [0.2, 0.8]", "starts = [0.0, 0.8]\nstart_scale = \"log\""),
    )
    .unwrap();
    let out = run_camdl(dir, &["fit", "starts", bad_log.to_str().unwrap()]);
    assert!(!out.status.success());
    let err = stderr_str(&out);
    assert!(
        err.contains("strictly positive lower draw bound"),
        "expected log-scale non-positive bound refusal, got:\n{err}"
    );

    // Also refuse `start_scale = "log"` when the draw box comes from `bounds` with lower <= 0.
    let bad_log_bounds = dir.join("bad_log_bounds.toml");
    std::fs::write(
        &bad_log_bounds,
        std::fs::read_to_string(&bare)
            .unwrap()
            .replace("sir.camdl", "sir_unwalled.camdl")
            .replace("starts = [0.2, 0.8]", "bounds = [0.0, 0.8]\nstart_scale = \"log\""),
    )
    .unwrap();
    let out_b = run_camdl(dir, &["fit", "starts", bad_log_bounds.to_str().unwrap()]);
    assert!(!out_b.status.success());
    let err_b = stderr_str(&out_b);
    assert!(
        err_b.contains("strictly positive lower draw bound"),
        "expected log-scale non-positive bounds refusal, got:\n{err_b}"
    );

    // `from_prior` ignores `starts`/`start_scale` on a param with a prior (emitting note
    // and drawing the exact same prior values as without `starts`/`start_scale`),
    // and uses them on a param without a prior (flat).
    let fp_cfg = dir.join("fp_mixed.toml");
    let fp_toml = r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds      = [0.05, 5.0]
starts      = [0.2, 0.8]
start_scale = "log"
prior       = { log_normal = { mu = -1.0, sigma = 0.3 } }
[estimate.rho]
bounds      = [0.05, 0.95]
starts      = [0.3, 0.4]
start_scale = "linear"
prior       = { flat = {} }
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 4
particles = 20
iterations = 2
cooling = 0.7
starts = "from_prior"
"#;
    std::fs::write(&fp_cfg, fp_toml).unwrap();
    let (tsv, err) = assert_ok(&run_camdl(dir, &["fit", "starts", fp_cfg.to_str().unwrap(), "--seed", "7"]), "fp mixed");
    assert!(
        err.contains("ignores `starts`/`start_scale` on parameter(s) with a sampleable prior: beta (`starts`, `start_scale`)."),
        "expected exact unused-box note naming beta on the note line:\n{err}"
    );
    assert!(!err.contains("rho (`starts`"), "rho has no prior so its starts box IS used:\n{err}");
    let (_, rows) = parse_starts_tsv(&tsv);
    // Compare against the same config with `starts`/`start_scale` removed from `beta`:
    // proves `from_prior` genuinely drew `beta` from its prior, not from `[0.2, 0.8]`.
    let fp_clean = dir.join("fp_clean.toml");
    std::fs::write(
        &fp_clean,
        fp_toml.replace("starts      = [0.2, 0.8]\nstart_scale = \"log\"\n", ""),
    )
    .unwrap();
    let (tsv_clean, _) = assert_ok(&run_camdl(dir, &["fit", "starts", fp_clean.to_str().unwrap(), "--seed", "7"]), "fp clean");
    let (_, rows_clean) = parse_starts_tsv(&tsv_clean);
    for (c, (r, rc)) in rows.iter().zip(&rows_clean).enumerate() {
        assert_eq!(r["beta"].to_bits(), rc["beta"].to_bits(), "chain {c}: from_prior beta must ignore starts/start_scale");
        assert!((0.3..=0.4).contains(&r["rho"]), "flat-prior rho must draw inside its starts box [0.3, 0.4], got {}", r["rho"]);
    }

    // `single` ignores `starts`/`start_scale` and emits unused note.
    let single_cfg = dir.join("single_unused.toml");
    std::fs::write(
        &single_cfg,
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds      = [0.05, 5.0]
start       = 0.4
starts      = [0.2, 0.8]
start_scale = "log"
[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 4
particles = 20
iterations = 2
cooling = 0.7
starts = "single"
"#,
    )
    .unwrap();
    let (s_tsv, s_err) = assert_ok(&run_camdl(dir, &["fit", "starts", single_cfg.to_str().unwrap(), "--seed", "7"]), "single unused");
    assert!(
        s_err.contains("does not draw from a box, so `starts`/`start_scale` is ignored for: beta (`starts`, `start_scale`)."),
        "expected exact unused-box note for single naming beta on the note line:\n{s_err}"
    );
    assert!(s_err.contains("writing 1 unique row"), "{s_err}");
    assert_eq!(parse_starts_tsv(&s_tsv).1.len(), 1);
}

// ── 6. Parameter-keyed LHS ──────────────────────────────────────────────────

#[test]
fn design_lhs_and_starts_lhs_match_and_are_invariant_to_extra_estimated_param() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("sir.camdl"), sir_model("rho : probability in [0.1, 0.9]", false, false, false)).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();
    let cfg_two = dir.join("lhs_two.toml");
    std::fs::write(
        &cfg_two,
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds = [0.05, 1.5]
[estimate.rho]
bounds = [0.1, 0.9]
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 4
particles  = 20
iterations = 2
cooling    = 0.7
starts     = "lhs"
"#,
    )
    .unwrap();

    // Second fit.toml estimating one extra parameter (`gamma`).
    let cfg_three = dir.join("lhs_three.toml");
    std::fs::write(
        &cfg_three,
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds = [0.05, 1.5]
[estimate.gamma]
bounds = [0.05, 0.8]
[estimate.rho]
bounds = [0.1, 0.9]
[fixed]
N0    = 1000
I0    = 10
[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 4
particles  = 20
iterations = 2
cooling    = 0.7
starts     = "lhs"
"#,
    )
    .unwrap();

    let (design_tsv, _) = assert_ok(
        &run_camdl(dir, &["design", "lhs", "sir.camdl", "--fit", "lhs_two.toml", "--n", "4", "--seed", "7"]),
        "design lhs",
    );
    let (starts_two_tsv, _) = assert_ok(
        &run_camdl(dir, &["fit", "starts", "lhs_two.toml", "--seed", "7"]),
        "fit starts lhs (two params)",
    );
    let (starts_three_tsv, _) = assert_ok(
        &run_camdl(dir, &["fit", "starts", "lhs_three.toml", "--seed", "7"]),
        "fit starts lhs (three params)",
    );
    assert_eq!(design_tsv, starts_two_tsv, "design lhs and fit starts lhs with bounds only must be byte-identical");

    let (_, rows_two) = parse_starts_tsv(&starts_two_tsv);
    let (_, rows_three) = parse_starts_tsv(&starts_three_tsv);
    assert_eq!(rows_two.len(), 4);
    assert_eq!(rows_three.len(), 4);

    // Known-answer bit pins for the parameter-keyed LHS sampler.
    let expected: [(u64, u64); 4] = [
        (0x3fbc3c3c607591b7, 0x3fea9adf4dbeda65),
        (0x3ff1eb5b65eef921, 0x3fc2fd65cf64e853),
        (0x3fcf3ab2a60f6aca, 0x3fe0dcdbf1c0c9c9),
        (0x3fd636c4f34c89c5, 0x3fda7e1b0803b380),
    ];
    for (i, (beta_bits, rho_bits)) in expected.iter().enumerate() {
        assert_eq!(
            rows_two[i]["beta"].to_bits(),
            *beta_bits,
            "LHS row {i} `beta` drifted from known-answer pin"
        );
        assert_eq!(
            rows_two[i]["rho"].to_bits(),
            *rho_bits,
            "LHS row {i} `rho` drifted from known-answer pin"
        );
        assert_eq!(
            rows_two[i]["beta"].to_bits(),
            rows_three[i]["beta"].to_bits(),
            "LHS row {i} `beta` must not change when adding estimated parameter `gamma`"
        );
        assert_eq!(
            rows_two[i]["rho"].to_bits(),
            rows_three[i]["rho"].to_bits(),
            "LHS row {i} `rho` must not change when adding estimated parameter `gamma`"
        );
    }
}

// ── 7. Pipeline: screening, 3-cell factorial alignment, no-store/no-data ───

#[test]
fn pipeline_screening_factorial_alignment_and_no_store_no_data() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    std::fs::write(dir.join("sir_a.camdl"), sir_model("rho : probability in [0.05, 0.95]", false, false, false)).unwrap();
    std::fs::write(dir.join("sir_b.camdl"), sir_model("rho : positive in [0.001, 10.0]", false, false, false)).unwrap();
    std::fs::write(dir.join("sir_c.camdl"), fourier_model()).unwrap();
    std::fs::write(dir.join("sir_anchored.camdl"), sir_model("rho : probability in [0.05, 0.95]", false, false, true)).unwrap();
    std::fs::write(dir.join("obs.tsv"), SIR_OBS).unwrap();

    // (a) No store & no data: unanchored model with missing obs file + nonexistent store succeeds.
    let cfg_nodata = dir.join("nodata.toml");
    std::fs::write(
        &cfg_nodata,
        r#"
[model]
camdl = "sir_a.camdl"
[data.observations]
cases = "does_not_exist.tsv"
[estimate.beta]
bounds      = [0.05, 5.0]
starts      = [0.2, 0.8]
start_scale = "log"
[estimate.rho]
bounds      = [0.05, 0.95]
starts      = [0.2, 0.8]
start_scale = "linear"
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 4
particles  = 20
iterations = 2
cooling    = 0.7
starts     = "uniform_unconstrained"
"#,
    )
    .unwrap();
    let ghost_store = dir.join("never_created_store");
    let (_, nodata_err) = assert_ok(
        &run_camdl(dir, &["fit", "starts", cfg_nodata.to_str().unwrap(), "--seed", "7", "--store", ghost_store.to_str().unwrap()]),
        "unanchored fit starts with missing obs",
    );
    assert!(!ghost_store.exists(), "camdl fit starts must never create a store directory");
    assert!(nodata_err.contains("scale=log (explicit)") && nodata_err.contains("scale=linear (explicit)"), "{nodata_err}");

    // Anchored model with missing obs fails with the anchor resolver's own error
    // (config filename deliberately avoids the word "anchor").
    let cfg_anchored = dir.join("first_obs_nodata.toml");
    std::fs::write(&cfg_anchored, std::fs::read_to_string(&cfg_nodata).unwrap().replace("sir_a.camdl", "sir_anchored.camdl")).unwrap();
    let out_anc = run_camdl(dir, &["fit", "starts", cfg_anchored.to_str().unwrap(), "--seed", "7"]);
    assert!(!out_anc.status.success(), "anchored model with missing obs must fail");
    let anc_err = stderr_str(&out_anc);
    assert!(
        anc_err.contains("resolving this model's start and observation anchors from [data]"),
        "expected anchor resolver error, got:\n{anc_err}"
    );

    // (b) Screening: `simulate --sweep-file` and `pfilter --sweep-file` accept `fit starts` TSV (spread + single).
    let cfg_a = dir.join("cell_a.toml");
    std::fs::write(&cfg_a, std::fs::read_to_string(&cfg_nodata).unwrap().replace("does_not_exist.tsv", "obs.tsv")).unwrap();
    std::fs::write(dir.join("fixed_a.toml"), "gamma = 0.2\nN0 = 1000\nI0 = 10\n").unwrap();
    let starts_a = dir.join("starts_a.tsv");
    assert_ok(
        &run_camdl(dir, &["fit", "starts", cfg_a.to_str().unwrap(), "--seed", "7", "-o", starts_a.to_str().unwrap()]),
        "fit starts cell_a",
    );
    let sim_store_a = dir.join("sim_store_a");
    assert_ok(
        &run_camdl(
            dir,
            &[
                "simulate", "sir_a.camdl",
                "--params", "fixed_a.toml",
                "--sweep-file", "starts_a.tsv",
                "--store", sim_store_a.to_str().unwrap(),
                "--progress", "none",
            ],
        ),
        "simulate --sweep-file starts_a.tsv",
    );
    let pf_store_a = dir.join("pf_store_a");
    assert_ok(
        &run_camdl(
            dir,
            &[
                "pfilter", "sir_a.camdl",
                "--fit", "cell_a.toml",
                "--sweep-file", "starts_a.tsv",
                "--particles", "20",
                "--store", pf_store_a.to_str().unwrap(),
                "--progress", "none",
            ],
        ),
        "pfilter --sweep-file starts_a.tsv",
    );

    // Point rule (`single`, chains=4) writes 1 row and both simulate/pfilter accept it.
    let cfg_single = dir.join("cell_single.toml");
    std::fs::write(
        &cfg_single,
        r#"
[model]
camdl = "sir_a.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds = [0.05, 5.0]
start  = 0.4
[estimate.rho]
bounds = [0.05, 0.95]
start  = 0.5
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 4
particles  = 20
iterations = 2
cooling    = 0.7
starts     = "single"
"#,
    )
    .unwrap();
    let starts_single = dir.join("starts_single.tsv");
    assert_ok(
        &run_camdl(dir, &["fit", "starts", cfg_single.to_str().unwrap(), "--seed", "7", "-o", starts_single.to_str().unwrap()]),
        "fit starts single",
    );
    assert_eq!(parse_starts_tsv(&std::fs::read_to_string(&starts_single).unwrap()).1.len(), 1);
    let sim_store_s = dir.join("sim_store_s");
    assert_ok(
        &run_camdl(
            dir,
            &[
                "simulate", "sir_a.camdl",
                "--params", "fixed_a.toml",
                "--sweep-file", "starts_single.tsv",
                "--store", sim_store_s.to_str().unwrap(),
                "--progress", "none",
            ],
        ),
        "simulate --sweep-file starts_single.tsv",
    );
    let pf_store_s = dir.join("pf_store_s");
    assert_ok(
        &run_camdl(
            dir,
            &[
                "pfilter", "sir_a.camdl",
                "--fit", "cell_single.toml",
                "--sweep-file", "starts_single.tsv",
                "--particles", "20",
                "--store", pf_store_s.to_str().unwrap(),
                "--progress", "none",
            ],
        ),
        "pfilter --sweep-file starts_single.tsv",
    );

    // (c) 3-cell factorial alignment:
    // Cell B adds estimated `gamma` and changes `rho`'s ParamKind to `positive`.
    let cfg_b = dir.join("cell_b.toml");
    std::fs::write(
        &cfg_b,
        r#"
[model]
camdl = "sir_b.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds      = [0.05, 5.0]
starts      = [0.2, 0.8]
start_scale = "log"
[estimate.gamma]
bounds      = [0.01, 2.0]
starts      = [0.1, 0.4]
start_scale = "log"
[estimate.rho]
bounds      = [0.001, 10.0]
starts      = [0.2, 0.8]
start_scale = "linear"
[fixed]
N0 = 1000
I0 = 10
[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 4
particles  = 20
iterations = 2
cooling    = 0.7
starts     = "uniform_unconstrained"
"#,
    )
    .unwrap();
    let starts_b = dir.join("starts_b.tsv");
    assert_ok(
        &run_camdl(dir, &["fit", "starts", cfg_b.to_str().unwrap(), "--seed", "7", "-o", starts_b.to_str().unwrap()]),
        "fit starts cell_b",
    );
    let rows_a = parse_starts_tsv(&std::fs::read_to_string(&starts_a).unwrap()).1;
    let rows_b = parse_starts_tsv(&std::fs::read_to_string(&starts_b).unwrap()).1;
    for c in 0..4 {
        assert_eq!(rows_a[c]["beta"].to_bits(), rows_b[c]["beta"].to_bits(), "cell A vs B row {c} beta");
        assert_eq!(rows_a[c]["rho"].to_bits(), rows_b[c]["rho"].to_bits(), "cell A vs B row {c} rho");
    }

    // Fit both cells via `from_table` and assert exact bit parity in `chain_starts.tsv`.
    let store_a = dir.join("store_a");
    let store_b = dir.join("store_b");
    assert_ok(
        &run_camdl(dir, &["fit", "run", "cell_a.toml", "--starts", "from_table=starts_a.tsv", "--seed", "7", "--store", store_a.to_str().unwrap(), "--progress", "none"]),
        "fit run cell_a from_table",
    );
    assert_ok(
        &run_camdl(dir, &["fit", "run", "cell_b.toml", "--starts", "from_table=starts_b.tsv", "--seed", "7", "--store", store_b.to_str().unwrap(), "--progress", "none"]),
        "fit run cell_b from_table",
    );
    let cs_a = parse_chain_starts_initial_post_check(&fit_store_support::runs_of_method(&store_a, "if2")[0].join("chain_starts.tsv"));
    let cs_b = parse_chain_starts_initial_post_check(&fit_store_support::runs_of_method(&store_b, "if2")[0].join("chain_starts.tsv"));
    for c in 0..4 {
        assert_eq!(cs_a[&c]["beta"].to_bits(), rows_a[c]["beta"].to_bits());
        assert_eq!(cs_b[&c]["beta"].to_bits(), rows_a[c]["beta"].to_bits());
        assert_eq!(cs_a[&c]["rho"].to_bits(), rows_a[c]["rho"].to_bits());
        assert_eq!(cs_b[&c]["rho"].to_bits(), rows_a[c]["rho"].to_bits());
    }

    // Cell C adds Fourier period `P` whose first draw `check_params` refuses in at least one row.
    let cfg_c = dir.join("cell_c.toml");
    std::fs::write(
        &cfg_c,
        r#"
[model]
camdl = "sir_c.camdl"
[data.observations]
cases = "obs.tsv"
[estimate.beta]
bounds      = [0.05, 5.0]
starts      = [0.2, 0.8]
start_scale = "log"
[estimate.rho]
bounds      = [0.05, 0.95]
starts      = [0.2, 0.8]
start_scale = "linear"
[estimate.P]
bounds      = [-10, 10]
starts      = [-8, 8]
start_scale = "linear"
[fixed]
gamma = 0.2
N0    = 1000
I0    = 10
[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 4
particles  = 20
iterations = 2
cooling    = 0.7
starts     = "uniform_unconstrained"
"#,
    )
    .unwrap();
    let (tsv_c, err_c) = assert_ok(
        &run_camdl(dir, &["fit", "starts", cfg_c.to_str().unwrap(), "--seed", "7"]),
        "fit starts cell_c",
    );
    let rows_c = parse_starts_tsv(&tsv_c).1;
    let mut redrawn = 0usize;
    let mut aligned = 0usize;
    for c in 0..4 {
        let noted = err_c.contains(&format!("row {c} was redrawn whole: check_params refused its first draw"));
        if noted {
            redrawn += 1;
            assert_ne!(rows_c[c]["beta"].to_bits(), rows_a[c]["beta"].to_bits(), "redrawn row {c} must diverge from cell A");
        } else {
            aligned += 1;
            assert_eq!(rows_c[c]["beta"].to_bits(), rows_a[c]["beta"].to_bits(), "non-redrawn row {c} beta must align with cell A");
            assert_eq!(rows_c[c]["rho"].to_bits(), rows_a[c]["rho"].to_bits(), "non-redrawn row {c} rho must align with cell A");
        }
    }
    assert!(redrawn >= 1 && aligned >= 1, "expected both redrawn ({redrawn}) and aligned ({aligned}) rows in cell C:\n{err_c}");
}
