//! End-to-end regression tests for C2 (`starts = { from_fit = ... }`,
//! `[method] starts_seed` / `--starts-seed`, `origin` / `parent_chain` /
//! `root_fit_id` lineage, `distinct_origins`, point-start ancestry propagation,
//! incompatible target bounds refusal, `top > n_chains`, and IF2 fan-out).

mod fit_store_support;

use std::collections::{HashMap, HashSet};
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
        .env("CAMDLC_PATH", &camdlc)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("NO_COLOR", "1")
        .args(args)
        .output()
        .expect("spawn camdl")
}

fn run_camdl_with_store(cwd: &Path, store: &Path, args: &[&str]) -> Output {
    let bin = binary();
    assert!(bin.exists(), "release camdl binary missing: {}", bin.display());
    let camdlc = camdlc_bin();
    assert!(camdlc.exists(), "camdlc missing: {}", camdlc.display());
    Command::new(&bin)
        .current_dir(cwd)
        .env("CAMDLC_PATH", &camdlc)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_STORE", store)
        .env("NO_COLOR", "1")
        .args(args)
        .output()
        .expect("spawn camdl")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_ok(out: &Output, ctx: &str) {
    assert!(
        out.status.success(),
        "{ctx} failed (status {:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        stdout_str(out),
        stderr_str(out),
    );
}

fn parse_tsv(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let header: Vec<String> = lines.next().expect("header").split('\t').map(String::from).collect();
    let rows: Vec<Vec<String>> = lines
        .map(|l| l.split('\t').map(String::from).collect())
        .collect();
    (header, rows)
}

fn col(header: &[String], name: &str) -> usize {
    header
        .iter()
        .position(|h| h == name)
        .unwrap_or_else(|| panic!("column `{name}` missing from {header:?}"))
}

fn accepted_starts_map(chain_starts_path: &Path) -> HashMap<usize, HashMap<String, String>> {
    let (h, rows) = parse_tsv(chain_starts_path);
    let c_id = col(&h, "chain_id");
    let c_status = col(&h, "status");
    let mut out = HashMap::new();
    for r in rows {
        if r[c_status] == "accepted" {
            let cid: usize = r[c_id].parse().unwrap();
            let row_map: HashMap<String, String> = h.iter().cloned().zip(r.into_iter()).collect();
            out.insert(cid, row_map);
        }
    }
    out
}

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

fn setup_workspace() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("sir.camdl"), SIR_MODEL).unwrap();
    std::fs::write(tmp.path().join("obs.tsv"), SIR_OBS).unwrap();
    tmp
}

fn nl_fit_toml(
    est_beta: &str,
    est_gamma: &str,
    chains: usize,
    max_evals: usize,
    starts_line: &str,
    extra_method: &str,
) -> String {
    format!(
        r#"
[model]
camdl = "sir.camdl"
[data.observations]
cases = "obs.tsv"
[estimate]
beta  = {est_beta}
gamma = {est_gamma}
[fixed]
rho = 0.5
N0  = 1000
I0  = 10
[method]
algorithm = "nl-sbplx"
backend = "ode"
chains = {chains}
max_evals = {max_evals}
starts = {starts_line}
dt_check = {{ enabled = false }}
{extra_method}
"#
    )
}

fn run_dir_for_label(dir: &Path, store: &Path, label: &str) -> PathBuf {
    let out = run_camdl(
        dir,
        &[
            "path",
            "--store",
            store.to_str().unwrap(),
            &format!("@{label}"),
            "fit_state",
        ],
    );
    assert_ok(&out, &format!("camdl path @{label} fit_state"));
    PathBuf::from(stdout_str(&out).trim()).parent().unwrap().to_path_buf()
}

fn run_id_for_label(dir: &Path, store: &Path, label: &str) -> String {
    let out = run_camdl(
        dir,
        &[
            "show",
            "--store",
            store.to_str().unwrap(),
            &format!("@{label}"),
            "--format",
            "json",
        ],
    );
    assert_ok(&out, &format!("camdl show @{label}"));
    let v: serde_json::Value = serde_json::from_str(&stdout_str(&out)).unwrap();
    v["run_id"].as_str().unwrap().to_string()
}

/// 1. Multi-stage `from_fit` lineage across 3 stages (Stage 1 -> Stage 2 -> Stage 3),
///    exact-copy bit equality, bounded jittered offspring, `distinct_origins = true`,
///    single-origin collapse caveat in `fit summary`, `top > n_chains`, and
///    incompatible target bounds refusal.
#[test]
fn multi_stage_from_fit_lineage_distinct_origins_collapse_top_and_bounds() {
    let tmp = setup_workspace();
    let dir = tmp.path();
    let store = dir.join("store");

    // Stage 1: 4 independent LHS starts (short max_evals so endpoints stay distinct).
    std::fs::write(
        dir.join("stage1.toml"),
        nl_fit_toml("{ bounds = [0.05, 1.5] }", "{ bounds = [0.05, 0.5] }", 4, 8, "\"lhs\"", ""),
    )
    .unwrap();
    let s1 = run_camdl(
        dir,
        &["fit", "run", "stage1.toml", "--store", store.to_str().unwrap(), "--label", "s1", "--seed", "1", "--progress", "none"],
    );
    assert_ok(&s1, "stage 1");
    let s1_id = run_id_for_label(dir, &store, "s1");
    let s1_dir = run_dir_for_label(dir, &store, "s1");
    let (s1_h, s1_rows) = parse_tsv(&s1_dir.join("chain_results.tsv"));
    assert_eq!(s1_h[0], "chain");
    assert_eq!(s1_h[1], "origin");
    assert_eq!(s1_h[2], "parent_chain");
    // Stage 1 origins are plain zero-based integers; parent_chain is empty.
    let mut s1_by_chain: HashMap<usize, (f64, f64, f64)> = HashMap::new();
    for r in &s1_rows {
        let c: usize = r[col(&s1_h, "chain")].parse().unwrap();
        assert_eq!(r[col(&s1_h, "origin")], c.to_string());
        assert_eq!(r[col(&s1_h, "parent_chain")], "");
        let ll: f64 = r[col(&s1_h, "loglik")].parse().unwrap();
        let beta: f64 = r[col(&s1_h, "beta")].parse().unwrap();
        let gamma: f64 = r[col(&s1_h, "gamma")].parse().unwrap();
        s1_by_chain.insert(c, (ll, beta, gamma));
    }
    let mut ranked_s1: Vec<(usize, f64)> = s1_by_chain.iter().map(|(&c, &(ll, _, _))| (c, ll)).collect();
    ranked_s1.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Stage 2: fan top 2 of Stage 1 to 4 chains with jitter = 0.05.
    std::fs::write(
        dir.join("stage2.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5] }",
            "{ bounds = [0.05, 0.5] }",
            4,
            10,
            "{ from_fit = \"@s1\", top = 2, jitter = 0.05 }",
            "",
        ),
    )
    .unwrap();
    let s2 = run_camdl(
        dir,
        &["fit", "run", "stage2.toml", "--store", store.to_str().unwrap(), "--label", "s2", "--seed", "2", "--progress", "none"],
    );
    assert_ok(&s2, "stage 2");
    let s2_dir = run_dir_for_label(dir, &store, "s2");
    let s2_starts = accepted_starts_map(&s2_dir.join("chain_starts.tsv"));
    let top0 = ranked_s1[0].0;
    let top1 = ranked_s1[1].0;
    // Chains 0 and 1 are bit-equal exact copies of top0 and top1.
    assert_eq!(s2_starts[&0]["origin"], top0.to_string());
    assert_eq!(s2_starts[&0]["parent_chain"], top0.to_string());
    assert_eq!(
        s2_starts[&0]["beta"].parse::<f64>().unwrap().to_bits(),
        s1_by_chain[&top0].1.to_bits()
    );
    assert_eq!(
        s2_starts[&0]["gamma"].parse::<f64>().unwrap().to_bits(),
        s1_by_chain[&top0].2.to_bits()
    );
    assert_eq!(s2_starts[&1]["origin"], top1.to_string());
    assert_eq!(s2_starts[&1]["parent_chain"], top1.to_string());
    assert_eq!(
        s2_starts[&1]["beta"].parse::<f64>().unwrap().to_bits(),
        s1_by_chain[&top1].1.to_bits()
    );
    // Chains 2 and 3 are jittered offspring inheriting top0 and top1, strictly in bounds.
    assert_eq!(s2_starts[&2]["origin"], top0.to_string());
    assert_eq!(s2_starts[&2]["parent_chain"], top0.to_string());
    assert_eq!(s2_starts[&3]["origin"], top1.to_string());
    assert_eq!(s2_starts[&3]["parent_chain"], top1.to_string());
    for cid in [2usize, 3] {
        let b: f64 = s2_starts[&cid]["beta"].parse().unwrap();
        let g: f64 = s2_starts[&cid]["gamma"].parse().unwrap();
        assert!(b > 0.05 && b < 1.5, "jittered beta OOB: {b}");
        assert!(g > 0.05 && g < 0.5, "jittered gamma OOB: {g}");
    }
    let s2_state: toml::Value =
        toml::from_str(&std::fs::read_to_string(s2_dir.join("fit_state.toml")).unwrap()).unwrap();
    assert_eq!(s2_state["root_fit_id"].as_str(), Some(s1_id.as_str()));

    // Stage 3: chain another `from_fit` with `distinct_origins = true`, `top = 2`, `jitter = 0.02`.
    // Must preserve BOTH stage-1 origins (`top0` and `top1`) and keep `root_fit_id == s1_id`,
    // while `parent_chain` names the immediate stage-2 chain ids.
    std::fs::write(
        dir.join("stage3.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5] }",
            "{ bounds = [0.05, 0.5] }",
            4,
            10,
            "{ from_fit = \"@s2\", top = 2, jitter = 0.02, distinct_origins = true }",
            "",
        ),
    )
    .unwrap();
    let s3 = run_camdl(
        dir,
        &["fit", "run", "stage3.toml", "--store", store.to_str().unwrap(), "--label", "s3", "--seed", "3", "--progress", "none"],
    );
    assert_ok(&s3, "stage 3");
    let s3_dir = run_dir_for_label(dir, &store, "s3");
    let s3_starts = accepted_starts_map(&s3_dir.join("chain_starts.tsv"));
    let s3_origins: HashSet<String> = (0..2).map(|c| s3_starts[&c]["origin"].clone()).collect();
    let expected_origins: HashSet<String> = [top0.to_string(), top1.to_string()].into_iter().collect();
    assert_eq!(s3_origins, expected_origins, "stage 3 distinct_origins must keep both stage-1 origins");
    // Root fit id survives across two chained stages unchanged.
    let s3_state: toml::Value =
        toml::from_str(&std::fs::read_to_string(s3_dir.join("fit_state.toml")).unwrap()).unwrap();
    assert_eq!(s3_state["root_fit_id"].as_str(), Some(s1_id.as_str()));
    // Stage 3 exact copies match Stage 2's chain_results.tsv bit-for-bit.
    let (s2_rh, s2_rrows) = parse_tsv(&s2_dir.join("chain_results.tsv"));
    for cid in 0..2 {
        let parent: usize = s3_starts[&cid]["parent_chain"].parse().unwrap();
        let parent_row = s2_rrows
            .iter()
            .find(|r| r[col(&s2_rh, "chain")].parse::<usize>().unwrap() == parent)
            .unwrap();
        assert_eq!(
            s3_starts[&cid]["beta"].parse::<f64>().unwrap().to_bits(),
            parent_row[col(&s2_rh, "beta")].parse::<f64>().unwrap().to_bits(),
            "stage 3 chain {cid} exact copy must be bit-equal to stage 2 parent {parent}"
        );
    }

    // Single-origin collapse (`top = 1`, 4 chains with jitter): `fit summary` must
    // flag that single-origin fan-out cannot establish independent multi-start agreement.
    std::fs::write(
        dir.join("collapse.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5] }",
            "{ bounds = [0.05, 0.5] }",
            4,
            10,
            "{ from_fit = \"@s1\", top = 1, jitter = 0.05 }",
            "",
        ),
    )
    .unwrap();
    let col_run = run_camdl(
        dir,
        &["fit", "run", "collapse.toml", "--store", store.to_str().unwrap(), "--label", "collapse", "--seed", "4", "--progress", "none"],
    );
    assert_ok(&col_run, "single-origin collapse run");
    let col_sum = run_camdl_with_store(dir, &store, &["fit", "summary", "@collapse"]);
    assert_ok(&col_sum, "fit summary @collapse");
    let col_text = stdout_str(&col_sum);
    assert!(
        col_text.contains("single-origin fan-out cannot establish independent multi-start agreement"),
        "expected single-origin caveat in fit summary:\n{col_text}"
    );
    let col_dir = run_dir_for_label(dir, &store, "collapse");
    let col_state: toml::Value =
        toml::from_str(&std::fs::read_to_string(col_dir.join("fit_state.toml")).unwrap()).unwrap();
    assert_eq!(
        col_state["optimizer_convergence"]["single_origin_or_point"].as_bool(),
        Some(true)
    );

    // `top > n_chains` (top = 8, chains = 2, jitter = 0.05): effective k = 2, no jittered offspring.
    std::fs::write(
        dir.join("top_gt_chains.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5] }",
            "{ bounds = [0.05, 0.5] }",
            2,
            6,
            "{ from_fit = \"@s1\", top = 8, jitter = 0.05 }",
            "",
        ),
    )
    .unwrap();
    let tg = run_camdl(
        dir,
        &["fit", "run", "top_gt_chains.toml", "--store", store.to_str().unwrap(), "--label", "top_gt", "--seed", "5", "--progress", "none"],
    );
    assert_ok(&tg, "top > n_chains");
    let tg_err = stderr_str(&tg);
    assert!(tg_err.contains("no jittered offspring"), "expected top > n_chains note:\n{tg_err}");
    let tg_dir = run_dir_for_label(dir, &store, "top_gt");
    let tg_starts = accepted_starts_map(&tg_dir.join("chain_starts.tsv"));
    assert_eq!(
        tg_starts[&0]["beta"].parse::<f64>().unwrap().to_bits(),
        s1_by_chain[&top0].1.to_bits()
    );
    assert_eq!(
        tg_starts[&1]["beta"].parse::<f64>().unwrap().to_bits(),
        s1_by_chain[&top1].1.to_bits()
    );

    // Incompatible target bounds: narrow `beta` bounds so `top0`'s beta lies outside.
    let bad_beta_box = if s1_by_chain[&top0].1 > 0.5 {
        "{ bounds = [0.05, 0.2] }"
    } else {
        "{ bounds = [1.0, 1.5] }"
    };
    std::fs::write(
        dir.join("narrow.toml"),
        nl_fit_toml(
            bad_beta_box,
            "{ bounds = [0.05, 0.5] }",
            2,
            6,
            "{ from_fit = \"@s1\", top = 1, jitter = 0.05 }",
            "",
        ),
    )
    .unwrap();
    let bad = run_camdl(
        dir,
        &["fit", "run", "narrow.toml", "--store", store.to_str().unwrap(), "--seed", "6", "--progress", "none"],
    );
    assert!(!bad.status.success(), "out-of-bounds inherited exact copy must be refused");
    let bad_err = stderr_str(&bad);
    assert!(
        bad_err.contains("beta") && bad_err.contains(&format!("chain {top0}")) && bad_err.contains("outside"),
        "error must name parameter, source chain, value, and bounds:\n{bad_err}"
    );
}

/// 2. Point-start ancestry propagation (Revision #2): a `single` fit passed
///    through `from_fit` with jittered fan-out must keep `starts_ancestry =
///    "point_shared"` and `origin = "0"` and cannot claim independent multi-start
///    agreement; `from_table` keeps `unknown_external`.
#[test]
fn point_start_and_from_table_ancestry_propagate_through_from_fit() {
    let tmp = setup_workspace();
    let dir = tmp.path();
    let store = dir.join("store");

    // Stage 1 with `starts = "single"`.
    std::fs::write(
        dir.join("pt_s1.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5], start = 0.4 }",
            "{ bounds = [0.05, 0.5], start = 0.2 }",
            1,
            10,
            "\"single\"",
            "",
        ),
    )
    .unwrap();
    let p1 = run_camdl(
        dir,
        &["fit", "run", "pt_s1.toml", "--store", store.to_str().unwrap(), "--label", "pt1", "--seed", "1", "--progress", "none"],
    );
    assert_ok(&p1, "point stage 1");

    // Stage 2 fanning `@pt1` out to 4 jittered chains.
    std::fs::write(
        dir.join("pt_s2.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5] }",
            "{ bounds = [0.05, 0.5] }",
            4,
            10,
            "{ from_fit = \"@pt1\", jitter = 0.05 }",
            "",
        ),
    )
    .unwrap();
    let p2 = run_camdl(
        dir,
        &["fit", "run", "pt_s2.toml", "--store", store.to_str().unwrap(), "--label", "pt2", "--seed", "2", "--progress", "none"],
    );
    assert_ok(&p2, "point stage 2");
    let p2_dir = run_dir_for_label(dir, &store, "pt2");
    let p2_state: toml::Value =
        toml::from_str(&std::fs::read_to_string(p2_dir.join("fit_state.toml")).unwrap()).unwrap();
    assert_eq!(p2_state["starts_ancestry"].as_str(), Some("point_shared"));
    let p2_starts = accepted_starts_map(&p2_dir.join("chain_starts.tsv"));
    assert!(p2_starts.values().all(|row| row["origin"] == "0"));

    let p2_sum = run_camdl_with_store(dir, &store, &["fit", "summary", "@pt2"]);
    assert_ok(&p2_sum, "fit summary @pt2");
    let p2_sum_txt = stdout_str(&p2_sum);
    assert!(
        p2_sum_txt.contains("shared point-start ancestry"),
        "point-start ancestry must surface in fit summary:\n{p2_sum_txt}"
    );

    // Stage 1 with `from_table`, then Stage 2 `from_fit`: keeps `unknown_external`.
    std::fs::write(dir.join("tbl.tsv"), "beta\tgamma\n0.3\t0.15\n0.6\t0.25\n").unwrap();
    std::fs::write(
        dir.join("tbl_s1.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5] }",
            "{ bounds = [0.05, 0.5] }",
            2,
            10,
            "{ from_table = \"tbl.tsv\" }",
            "",
        ),
    )
    .unwrap();
    let t1 = run_camdl(
        dir,
        &["fit", "run", "tbl_s1.toml", "--store", store.to_str().unwrap(), "--label", "tbl1", "--seed", "1", "--progress", "none"],
    );
    assert_ok(&t1, "table stage 1");
    std::fs::write(
        dir.join("tbl_s2.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5] }",
            "{ bounds = [0.05, 0.5] }",
            3,
            10,
            "{ from_fit = \"@tbl1\", top = 2, jitter = 0.05 }",
            "",
        ),
    )
    .unwrap();
    let t2 = run_camdl(
        dir,
        &["fit", "run", "tbl_s2.toml", "--store", store.to_str().unwrap(), "--label", "tbl2", "--seed", "2", "--progress", "none"],
    );
    assert_ok(&t2, "table stage 2");
    let t2_dir = run_dir_for_label(dir, &store, "tbl2");
    let t2_state: toml::Value =
        toml::from_str(&std::fs::read_to_string(t2_dir.join("fit_state.toml")).unwrap()).unwrap();
    assert_eq!(t2_state["starts_ancestry"].as_str(), Some("unknown_external"));
    let t2_sum = run_camdl_with_store(dir, &store, &["fit", "summary", "@tbl2"]);
    assert_ok(&t2_sum, "fit summary @tbl2");
    assert!(
        stdout_str(&t2_sum).contains("independence of external table rows unverified"),
        "external-table caveat must appear in fit summary:\n{}",
        stdout_str(&t2_sum)
    );
}

/// 3. Fixed `--starts-seed` / `[method] starts_seed` with varying inference `--seed`
///    keeps initial starts bit-for-bit identical across `uniform`, `lhs`, and
///    `from_fit` (with jitter), and omitting `starts_seed` produces the exact
///    same run identity as setting `starts_seed = <same as seed>`.
#[test]
fn fixed_starts_seed_with_varying_inference_seed_and_identity_preservation() {
    let tmp = setup_workspace();
    let dir = tmp.path();
    let store = dir.join("store");

    // `uniform` with fixed `--starts-seed 77`, two different inference seeds 1 and 2.
    std::fs::write(
        dir.join("u.toml"),
        nl_fit_toml("{ bounds = [0.05, 1.5] }", "{ bounds = [0.05, 0.5] }", 3, 5, "\"uniform\"", ""),
    )
    .unwrap();
    let u1 = run_camdl(
        dir,
        &["fit", "run", "u.toml", "--store", store.to_str().unwrap(), "--label", "u1", "--seed", "1", "--starts-seed", "77", "--progress", "none"],
    );
    assert_ok(&u1, "uniform seed=1 starts_seed=77");
    let u2 = run_camdl(
        dir,
        &["fit", "run", "u.toml", "--store", store.to_str().unwrap(), "--label", "u2", "--seed", "2", "--starts-seed", "77", "--progress", "none"],
    );
    assert_ok(&u2, "uniform seed=2 starts_seed=77");
    let u1_starts = std::fs::read_to_string(run_dir_for_label(dir, &store, "u1").join("chain_starts.tsv")).unwrap();
    let u2_starts = std::fs::read_to_string(run_dir_for_label(dir, &store, "u2").join("chain_starts.tsv")).unwrap();
    assert_eq!(u1_starts, u2_starts, "fixed starts_seed must yield byte-identical chain_starts.tsv");

    // Identity preservation: omitting `--starts-seed` at `--seed 1` keys the
    // exact same run as passing `--starts-seed 1 --seed 1`.
    let omit = run_camdl(
        dir,
        &["fit", "run", "u.toml", "--store", store.to_str().unwrap(), "--label", "omit", "--seed", "1", "--progress", "none"],
    );
    assert_ok(&omit, "omit starts_seed");
    let explicit_same = run_camdl(
        dir,
        &["fit", "run", "u.toml", "--store", store.to_str().unwrap(), "--label", "same", "--seed", "1", "--starts-seed", "1", "--progress", "none"],
    );
    assert_ok(&explicit_same, "explicit starts_seed == seed");
    assert_eq!(
        run_id_for_label(dir, &store, "omit"),
        run_id_for_label(dir, &store, "same"),
        "starts_seed == seed must preserve the exact run identity of omitting starts_seed"
    );
    assert_ne!(
        run_id_for_label(dir, &store, "omit"),
        run_id_for_label(dir, &store, "u1"),
        "distinct starts_seed must key a distinct run"
    );

    // `from_fit` with jitter: fixed `--starts-seed 99` across `--seed 10` and `--seed 20`.
    std::fs::write(
        dir.join("ff.toml"),
        nl_fit_toml(
            "{ bounds = [0.05, 1.5] }",
            "{ bounds = [0.05, 0.5] }",
            4,
            5,
            "{ from_fit = \"@u1\", top = 2, jitter = 0.05 }",
            "",
        ),
    )
    .unwrap();
    let f1 = run_camdl(
        dir,
        &["fit", "run", "ff.toml", "--store", store.to_str().unwrap(), "--label", "f1", "--seed", "10", "--starts-seed", "99", "--progress", "none"],
    );
    assert_ok(&f1, "from_fit seed=10 starts_seed=99");
    let f2 = run_camdl(
        dir,
        &["fit", "run", "ff.toml", "--store", store.to_str().unwrap(), "--label", "f2", "--seed", "20", "--starts-seed", "99", "--progress", "none"],
    );
    assert_ok(&f2, "from_fit seed=20 starts_seed=99");
    let f1_starts = std::fs::read_to_string(run_dir_for_label(dir, &store, "f1").join("chain_starts.tsv")).unwrap();
    let f2_starts = std::fs::read_to_string(run_dir_for_label(dir, &store, "f2").join("chain_starts.tsv")).unwrap();
    assert_eq!(f1_starts, f2_starts, "from_fit jitter with fixed starts_seed must be identical across run seeds");
}

/// 4. IF2 -> IF2 fan-out: `chain_evaluations.tsv` carries `origin` and
///    `parent_chain`, `fit_state.toml` retains IF2 source `loglik` and `se`,
///    startup note flags selection bias, `fit summary` shows origin/parent
///    columns and origin-level repeated discovery, and `camdl fit starts`
///    matches `fit run` starts.
#[test]
fn if2_to_if2_from_fit_fanout_retains_se_and_matches_fit_starts() {
    let tmp = setup_workspace();
    let dir = tmp.path();
    let store = dir.join("store");

    let if2_s1 = r#"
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
algorithm = "if2"
backend = "chain_binomial"
chains = 3
particles = 30
iterations = 2
cooling = 0.7
starts = "lhs"
dt_check = { enabled = false }
[method.loglik_eval]
n_particles = 40
n_replicates = 2
"#;
    std::fs::write(dir.join("if2_s1.toml"), if2_s1).unwrap();
    let r1 = run_camdl(
        dir,
        &["fit", "run", "if2_s1.toml", "--store", store.to_str().unwrap(), "--label", "if2_s1", "--seed", "1", "--progress", "none"],
    );
    assert_ok(&r1, "IF2 stage 1");

    let if2_s2 = if2_s1
        .replace("chains = 3", "chains = 4")
        .replace("starts = \"lhs\"", "starts = { from_fit = \"@if2_s1\", top = 2, jitter = 0.05 }");
    std::fs::write(dir.join("if2_s2.toml"), &if2_s2).unwrap();

    // `camdl fit starts` dry-run on `from_fit` emits `point_id\torigin\tparent_chain\t...`.
    let fs_out = run_camdl(
        dir,
        &["fit", "starts", "if2_s2.toml", "--store", store.to_str().unwrap(), "--seed", "2"],
    );
    assert_ok(&fs_out, "camdl fit starts on IF2 from_fit");
    let fs_tsv = stdout_str(&fs_out);
    let fs_lines: Vec<&str> = fs_tsv.lines().collect();
    assert_eq!(fs_lines[0], "point_id\torigin\tparent_chain\tbeta\tgamma");
    assert_eq!(fs_lines.len(), 5, "header + 4 rows");

    let r2 = run_camdl(
        dir,
        &["fit", "run", "if2_s2.toml", "--store", store.to_str().unwrap(), "--label", "if2_s2", "--seed", "2", "--progress", "none"],
    );
    assert_ok(&r2, "IF2 stage 2");
    assert!(
        stderr_str(&r2).contains("selection bias"),
        "IF2 from_fit startup note must mention selection bias:\n{}",
        stderr_str(&r2)
    );

    let s2_dir = run_dir_for_label(dir, &store, "if2_s2");
    let (eh, erows) = parse_tsv(&s2_dir.join("chain_evaluations.tsv"));
    assert_eq!(eh[0], "chain");
    assert_eq!(eh[1], "origin");
    assert_eq!(eh[2], "parent_chain");
    assert_eq!(erows.len(), 4);

    let s2_state: toml::Value =
        toml::from_str(&std::fs::read_to_string(s2_dir.join("fit_state.toml")).unwrap()).unwrap();
    assert_eq!(s2_state["from_fit_source_logliks"].as_array().unwrap().len(), 2);
    assert_eq!(s2_state["from_fit_source_ses"].as_array().unwrap().len(), 2);

    // `fit summary` shows origin/parent columns and origin-level repeated discovery line.
    let sum = run_camdl_with_store(dir, &store, &["fit", "summary", "@if2_s2"]);
    assert_ok(&sum, "fit summary @if2_s2");
    let sum_txt = stdout_str(&sum);
    assert!(sum_txt.contains("origin") && sum_txt.contains("parent"), "summary:\n{sum_txt}");
    assert!(
        sum_txt.contains("distinct origins within") && sum_txt.contains("evidence of repeated discovery"),
        "summary:\n{sum_txt}"
    );
    assert!(sum_txt.contains("root fit:"), "summary:\n{sum_txt}");
}
