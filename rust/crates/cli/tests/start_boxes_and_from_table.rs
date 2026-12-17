//! End-to-end tests for gh#1452 and gh#1453:
//! 1. Startup warning when resolved bounds cut off >5% of a fixed prior's mass.
//! 2. Per-parameter `[estimate.<p>] starts = [lo, hi]` draws starts inside the
//!    box without walling an unbounded parameter's search.
//! 3. `starts = { from_table = "starts.tsv" }` assigns row `i` to chain `i`,
//!    stores `inputs/starts.tsv` in the run, and refuses fewer rows than chains.

mod fit_store_support;

use std::path::{Path, PathBuf};
use std::process::Command;

fn binary() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../target/release/camdl")
}

fn camdlc_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe")
}

const UNBOUNDED_SIR: &str = r#"
time_unit = 'days

compartments { S, I, R }

parameters {
    beta  : rate
    gamma : rate
    rho   : probability
    N0    : count
    I0    : count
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

fn parse_chain_starts(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let txt = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut body = txt.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let cols: Vec<String> = body.next().expect("header").split('\t').map(String::from).collect();
    let rows: Vec<Vec<String>> = body
        .map(|l| l.split('\t').map(String::from).collect())
        .collect();
    (cols, rows)
}

#[test]
fn start_box_unwalled_search_and_prior_truncation_warning() {
    let bin = binary();
    assert!(bin.exists(), "release camdl binary missing: {}", bin.display());
    let camdlc = camdlc_bin();
    assert!(camdlc.exists(), "camdlc missing: {}", camdlc.display());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let model = dir.join("sir.camdl");
    std::fs::write(&model, UNBOUNDED_SIR).unwrap();
    let data = dir.join("obs.tsv");
    std::fs::write(&data, "time\tcases\n7\t3\n14\t5\n21\t7\n28\t6\n35\t4\n").unwrap();

    // (1) Unwalled `beta` (model has no `in [lo, hi]`) with `[estimate.beta] starts = [0.2, 0.5]`
    //     under IF2 `starts = "lhs"`: succeeds even though search bounds are [0, inf),
    //     and every chain starts inside [0.2, 0.5].
    let fit_box = dir.join("fit_start_box.toml");
    std::fs::write(
        &fit_box,
        r#"
[model]
camdl = "sir.camdl"

[data.observations]
cases = "obs.tsv"

[estimate.beta]
starts = [0.2, 0.5]

[fixed]
gamma = 0.2
rho   = 0.5
N0    = 1000
I0    = 10

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 3
particles  = 30
iterations = 2
cooling    = 0.7
starts     = "lhs"

[method.perturbation]
beta = 0.05
"#,
    )
    .unwrap();

    let store_box = dir.join("store_box");
    let out = Command::new(&bin)
        .args(["fit", "run"])
        .arg(&fit_box)
        .args(["--seed", "1"])
        .arg("--store")
        .arg(&store_box)
        .env("CAMDLC", &camdlc)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "IF2 with unwalled beta + starts box failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let runs = fit_store_support::runs_of_method(&store_box, "if2");
    assert_eq!(runs.len(), 1);
    let (cols, rows) = parse_chain_starts(&runs[0].join("chain_starts.tsv"));
    let status_col = cols.iter().position(|c| c == "status").unwrap();
    let beta_col = cols.iter().position(|c| c == "beta").unwrap();
    let accepted: Vec<_> = rows.iter().filter(|r| r[status_col] == "accepted").collect();
    assert_eq!(accepted.len(), 3, "expected 3 accepted chains, got rows: {rows:?}");
    for r in &rows {
        let b: f64 = r[beta_col].parse().unwrap();
        assert!((0.2..=0.5).contains(&b), "beta start {b} outside [0.2, 0.5]");
    }

    // (2) Prior truncation warning: Beta(12, 8) on `rho` cut at [0, 0.5] cuts >80% above 0.5.
    let fit_trunc = dir.join("fit_trunc.toml");
    std::fs::write(
        &fit_trunc,
        r#"
[model]
camdl = "sir.camdl"

[data.observations]
cases = "obs.tsv"

[estimate.rho]
bounds = [0.01, 0.5]
prior  = { beta = { alpha = 12.0, beta = 8.0 } }

[fixed]
beta  = 0.35
gamma = 0.2
N0    = 1000
I0    = 10

[method]
algorithm  = "pmmh"
backend    = "chain_binomial"
chains     = 2
particles  = 20
iterations = 4
burn_in    = 1
starts     = "from_prior"

[method.proposal]
rho = 0.1
"#,
    )
    .unwrap();

    let store_trunc = dir.join("store_trunc");
    let out = Command::new(&bin)
        .args(["fit", "run"])
        .arg(&fit_trunc)
        .args(["--seed", "1"])
        .arg("--store")
        .arg(&store_trunc)
        .env("CAMDLC", &camdlc)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "PMMH with truncated prior failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("rho") && stderr.contains("above 0.5") && stderr.contains("starts = [lo, hi]"),
        "expected prior-truncation warning in stderr, got:\n{stderr}"
    );
}

#[test]
fn from_table_assigns_row_i_to_chain_i_and_refuses_short_table() {
    let bin = binary();
    assert!(bin.exists(), "release camdl binary missing: {}", bin.display());
    let camdlc = camdlc_bin();
    assert!(camdlc.exists(), "camdlc missing: {}", camdlc.display());

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let model = dir.join("sir.camdl");
    std::fs::write(&model, UNBOUNDED_SIR).unwrap();
    let data = dir.join("obs.tsv");
    std::fs::write(&data, "time\tcases\n7\t3\n14\t5\n21\t7\n28\t6\n35\t4\n").unwrap();

    let starts_tsv = dir.join("starts.tsv");
    std::fs::write(&starts_tsv, "beta\tgamma\n0.25\t0.15\n0.35\t0.20\n0.45\t0.25\n").unwrap();

    let fit_tbl = dir.join("fit_table.toml");
    std::fs::write(
        &fit_tbl,
        r#"
[model]
camdl = "sir.camdl"

[data.observations]
cases = "obs.tsv"

[estimate.beta]
bounds = [0.05, 1.5]

[estimate.gamma]
bounds = [0.05, 1.0]

[fixed]
rho = 0.5
N0  = 1000
I0  = 10

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 3
particles  = 30
iterations = 2
cooling    = 0.7
starts     = { from_table = "starts.tsv" }

[method.perturbation]
beta  = 0.05
gamma = 0.05
"#,
    )
    .unwrap();

    let store_tbl = dir.join("store_tbl");
    let out = Command::new(&bin)
        .args(["fit", "run"])
        .arg(&fit_tbl)
        .args(["--seed", "7"])
        .arg("--store")
        .arg(&store_tbl)
        .env("CAMDLC", &camdlc)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "IF2 with from_table failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let runs = fit_store_support::runs_of_method(&store_tbl, "if2");
    assert_eq!(runs.len(), 1);
    assert!(runs[0].join("inputs/starts.tsv").is_file(), "starts.tsv must be stored in inputs/");
    let (cols, rows) = parse_chain_starts(&runs[0].join("chain_starts.tsv"));
    let chain_col = cols.iter().position(|c| c == "chain_id").unwrap();
    let src_col = cols.iter().position(|c| c == "source").unwrap();
    let beta_col = cols.iter().position(|c| c == "beta").unwrap();
    let gamma_col = cols.iter().position(|c| c == "gamma").unwrap();
    assert_eq!(rows.len(), 3);
    let expected = [(0, 0.25, 0.15), (1, 0.35, 0.20), (2, 0.45, 0.25)];
    for (r, &(cid, eb, eg)) in rows.iter().zip(&expected) {
        assert_eq!(r[chain_col], cid.to_string());
        assert_eq!(r[src_col], format!("from_table:chain-{cid}"));
        let b: f64 = r[beta_col].parse().unwrap();
        let g: f64 = r[gamma_col].parse().unwrap();
        assert!((b - eb).abs() < 1e-12, "chain {cid} beta {b} != {eb}");
        assert!((g - eg).abs() < 1e-12, "chain {cid} gamma {g} != {eg}");
    }

    // Fewer rows than chains is refused cleanly.
    let short_tsv = dir.join("short.tsv");
    std::fs::write(&short_tsv, "beta\tgamma\n0.25\t0.15\n0.35\t0.20\n").unwrap();
    let out_short = Command::new(&bin)
        .args(["fit", "run"])
        .arg(&fit_tbl)
        .args(["--starts", &format!("from_table={}", short_tsv.display()), "--seed", "7"])
        .arg("--store")
        .arg(&store_tbl)
        .env("CAMDLC", &camdlc)
        .output()
        .unwrap();
    assert!(!out_short.status.success(), "short start table must fail");
    let stderr = String::from_utf8_lossy(&out_short.stderr);
    assert!(
        stderr.contains("only 2 data row") && stderr.contains("3 chain"),
        "expected short-table message, got:\n{stderr}"
    );
}
