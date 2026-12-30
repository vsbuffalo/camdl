//! End-to-end tests for two-stage `camdl profile` workflows:
//! - `--starts from_profile=@label` and `--starts from_profile=<manifest.json>`
//!   with `--starts-top`, `--starts-jitter`, `--starts-distinct-origins`, and
//!   `--starts-seed`
//! - `origin` and `parent_run_id` propagation across chained `from_profile`
//!   stages and point-start ancestry preservation
//! - `--points-out` and `camdl cat --manifest <FILE> points` / `table`
//! - IF2 `[method]` inheritance (`particles`, `iterations`, `cooling`,
//!   `cooling_target_iters`) under `camdl profile --fit`

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

const SIR_MODEL: &str = r#"
time_unit = 'days

compartments { S, I, R }

let N = S + I + R

parameters {
  beta  : rate        in [0.05, 1.5]
  gamma : rate        in [0.05, 0.8]
  rho   : probability in [0.1, 0.9]
}

transitions {
  infection : S --> I @ beta * S * I / N
  recovery  : I --> R @ gamma * I
}

init { S = 990  I = 10  R = 0 }

simulate { from = 0 'days  to = 20 'days }

observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 1 'days)
    projected     = incidence(infection)
    emit_schedule = every 1 'days
    cases ~ poisson(rate = rho * projected + 0.5)
  }
}
"#;

fn cases_tsv() -> String {
    let mut s = String::from("time\tcases\n");
    for t in 1..=20 {
        s.push_str(&format!("{t}\t{}\n", 3 + t));
    }
    s
}

fn fit_if2_toml(particles: usize, iterations: usize, cooling: f64, target_iters: usize) -> String {
    format!(
        r#"[model]
camdl = "sir.ir.json"

[data.observations]
cases = "cases.tsv"

[estimate]
beta  = {{ bounds = [0.05, 1.5] }}
gamma = {{ bounds = [0.05, 0.8] }}
rho   = {{ bounds = [0.1, 0.9] }}

[fixed]

[method]
algorithm            = "if2"
backend              = "chain_binomial"
chains               = 2
particles            = {particles}
iterations           = {iterations}
cooling              = {cooling}
cooling_target_iters = {target_iters}
starts               = "lhs"
"#
    )
}

fn binaries() -> &'static (PathBuf, PathBuf) {
    static BINS: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    BINS.get_or_init(|| {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let camdl = manifest.join("../../target/release/camdl");
        let camdlc = manifest.join("../../../ocaml/_build/default/bin/camdlc.exe");
        assert!(camdl.exists(), "release camdl missing: {} — run `make build`", camdl.display());
        assert!(camdlc.exists(), "camdlc missing: {} — run `make build`", camdlc.display());
        (camdl, camdlc)
    })
}

struct Workspace {
    dir: tempfile::TempDir,
    store: PathBuf,
}

impl Workspace {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        std::fs::write(p.join("sir.camdl"), SIR_MODEL).unwrap();
        std::fs::write(p.join("cases.tsv"), cases_tsv()).unwrap();
        let (_, camdlc) = binaries();
        let out = Command::new(camdlc)
            .env_clear()
            .arg(p.join("sir.camdl"))
            .output()
            .unwrap();
        assert!(out.status.success(), "camdlc: {}", String::from_utf8_lossy(&out.stderr));
        std::fs::write(p.join("sir.ir.json"), out.stdout).unwrap();
        let store = p.join("store");
        Workspace { dir, store }
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.dir.path().join(rel)
    }

    fn run(&self, args: &[&str]) -> Output {
        let (camdl, camdlc) = binaries();
        let mut cmd = Command::new(camdl);
        cmd.current_dir(self.dir.path()).env_clear();
        for k in ["PATH", "TMPDIR"] {
            if let Some(v) = std::env::var_os(k) {
                cmd.env(k, v);
            }
        }
        cmd.env("HOME", self.path("home"))
            .env("CAMDL_SKIP_VERSION_CHECK", "1")
            .env("CAMDLC", camdlc)
            .env("CAMDL_IR_CACHE_DIR", self.path("ir-cache"))
            .env("CAMDL_STORE", &self.store)
            .args(args)
            .output()
            .expect("spawn camdl")
    }

    fn ok(&self, args: &[&str]) -> Output {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "camdl {:?} failed:\nstdout:\n{}\nstderr:\n{}",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        out
    }

    fn err(&self, args: &[&str]) -> String {
        let out = self.run(args);
        assert!(
            !out.status.success(),
            "expected failure for camdl {:?}, but succeeded:\nstdout:\n{}",
            args,
            String::from_utf8_lossy(&out.stdout),
        );
        String::from_utf8_lossy(&out.stderr).into_owned()
    }

    /// Locate a stored `profile_point` folder by full run id.
    fn point_folder(&self, run_id: &str) -> PathBuf {
        let out = self.ok(&["path", run_id, "mle"]);
        let mle_path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        mle_path.parent().unwrap().to_path_buf()
    }
}

/// Parse a TSV into `(header, rows_as_maps)`.
fn parse_tsv_maps(text: &str) -> (Vec<String>, Vec<HashMap<String, String>>) {
    let mut lines = text.lines();
    let header: Vec<String> = lines.next().expect("header").split('\t').map(str::to_string).collect();
    let rows = lines
        .filter(|l| !l.is_empty())
        .map(|l| {
            header
                .iter()
                .cloned()
                .zip(l.split('\t').map(str::to_string))
                .collect::<HashMap<_, _>>()
        })
        .collect();
    (header, rows)
}

#[test]
fn two_and_three_stage_from_profile_preserves_origins_exact_copies_and_points_cat() {
    let ws = Workspace::new();
    std::fs::write(ws.path("stage1.toml"), fit_if2_toml(30, 3, 0.2, 10)).unwrap();
    std::fs::write(ws.path("stage2.toml"), fit_if2_toml(40, 3, 0.5, 10)).unwrap();

    // ── Stage 1: 2 focal cells × 4 LHS starts ────────────────────────────────
    ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "stage1.toml",
        "--sweep", "beta=0.3,0.5",
        "--n-starts", "4",
        "--seed", "11",
        "--label", "stage1",
        "--manifest", "stage1.json",
        "-o", "stage1_table.tsv",
        "--points-out", "stage1_points.tsv",
        "--progress", "none",
    ]);

    let s1_points_bytes = std::fs::read(ws.path("stage1_points.tsv")).unwrap();
    let s1_table_bytes = std::fs::read(ws.path("stage1_table.tsv")).unwrap();

    // `camdl cat --manifest stage1.json points` and `camdl cat @stage1 points`
    // match `--points-out` byte-for-byte.
    let cat_m_points = ws.ok(&["cat", "--manifest", "stage1.json", "points"]);
    assert_eq!(cat_m_points.stdout, s1_points_bytes, "cat --manifest points matches --points-out");
    let cat_l_points = ws.ok(&["cat", "@stage1", "points"]);
    assert_eq!(cat_l_points.stdout, s1_points_bytes, "cat @stage1 points matches --points-out");

    // `camdl cat --manifest stage1.json table` and `camdl cat @stage1` match `-o`.
    let cat_m_table = ws.ok(&["cat", "--manifest", "stage1.json", "table"]);
    assert_eq!(cat_m_table.stdout, s1_table_bytes, "cat --manifest table matches -o");
    let cat_l_table = ws.ok(&["cat", "@stage1"]);
    assert_eq!(cat_l_table.stdout, s1_table_bytes, "cat @stage1 matches -o");

    let s1_text = String::from_utf8(s1_points_bytes).unwrap();
    let (s1_hdr, s1_rows) = parse_tsv_maps(&s1_text);
    assert_eq!(
        s1_hdr,
        vec!["beta", "seed", "start", "origin", "final_loglik", "gamma", "rho", "completed", "run_id"]
    );
    assert_eq!(s1_rows.len(), 8, "2 cells × 4 starts = 8 points");
    for row in &s1_rows {
        assert_eq!(row["origin"], row["start"], "stage-1 LHS origin equals start index");
        assert_eq!(row["completed"], "true");
    }

    // Group stage-1 rows by beta, sorted by final_loglik descending (matching from_profile ranking).
    let mut s1_by_beta: BTreeMap<String, Vec<&HashMap<String, String>>> = BTreeMap::new();
    for r in &s1_rows {
        s1_by_beta.entry(r["beta"].clone()).or_default().push(r);
    }
    for group in s1_by_beta.values_mut() {
        group.sort_by(|a, b| {
            let la: f64 = a["final_loglik"].parse().unwrap();
            let lb: f64 = b["final_loglik"].parse().unwrap();
            let sa: u32 = a["start"].parse().unwrap();
            let sb: u32 = b["start"].parse().unwrap();
            lb.total_cmp(&la).then_with(|| sa.cmp(&sb))
        });
    }

    // ── Stage 2: from_profile=@stage1, top=2, jitter=0.05, distinct_origins ──
    ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "stage2.toml",
        "--sweep", "beta=0.3,0.5",
        "--starts", "from_profile=@stage1",
        "--starts-top", "2",
        "--starts-jitter", "0.05",
        "--starts-distinct-origins",
        "--n-starts", "4",
        "--seed", "22",
        "--label", "stage2",
        "--manifest", "stage2.json",
        "--points-out", "stage2_points.tsv",
        "--progress", "none",
    ]);

    let s2_points_bytes = std::fs::read(ws.path("stage2_points.tsv")).unwrap();
    let s2_text = String::from_utf8(s2_points_bytes.clone()).unwrap();
    let (_, s2_rows) = parse_tsv_maps(&s2_text);
    assert_eq!(s2_rows.len(), 8);

    // Same run with manifest path (`from_profile=stage1.json`) produces byte-identical points.
    ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "stage2.toml",
        "--sweep", "beta=0.3,0.5",
        "--starts", "from_profile=stage1.json",
        "--starts-top", "2",
        "--starts-jitter", "0.05",
        "--starts-distinct-origins",
        "--n-starts", "4",
        "--seed", "22",
        "--points-out", "stage2_from_manifest_points.tsv",
        "--progress", "none",
    ]);
    assert_eq!(
        std::fs::read(ws.path("stage2_from_manifest_points.tsv")).unwrap(),
        s2_points_bytes,
        "from_profile=stage1.json matches from_profile=@stage1 byte-for-byte"
    );

    // Check per-cell exact copies, jittered offspring inside bounds, origins, and parent_run_id.
    let s2_manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(ws.path("stage2.json")).unwrap()).unwrap();
    let s2_manifest_attrs: HashMap<String, &serde_json::Value> = s2_manifest["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == "profile_point")
        .map(|r| (r["run_id"].as_str().unwrap().to_string(), &r["attributes"]))
        .collect();

    for (beta_str, ranked_s1) in &s1_by_beta {
        let top0 = ranked_s1[0];
        let top1 = ranked_s1[1];
        let top0_gamma: f64 = top0["gamma"].parse().unwrap();
        let top0_rho: f64 = top0["rho"].parse().unwrap();
        let top1_gamma: f64 = top1["gamma"].parse().unwrap();
        let top1_rho: f64 = top1["rho"].parse().unwrap();

        let cell_rows: Vec<&HashMap<String, String>> =
            s2_rows.iter().filter(|r| &r["beta"] == beta_str).collect();
        assert_eq!(cell_rows.len(), 4);

        for row in cell_rows {
            let si: usize = row["start"].parse().unwrap();
            let parent = if si.is_multiple_of(2) { top0 } else { top1 };
            assert_eq!(
                row["origin"], parent["origin"],
                "beta={beta_str} start={si} must inherit parent's stage-1 origin"
            );
            let run_id = &row["run_id"];
            let attr = s2_manifest_attrs[run_id];
            assert_eq!(attr["origin"].as_str(), Some(parent["origin"].as_str()));
            assert_eq!(attr["parent_run_id"].as_str(), Some(parent["run_id"].as_str()));

            let folder = ws.point_folder(run_id);
            let id_json: serde_json::Value =
                serde_json::from_slice(&std::fs::read(folder.join("identity.json")).unwrap()).unwrap();
            let st_gamma = id_json["identity"]["start"]["gamma"].as_f64().unwrap();
            let st_rho = id_json["identity"]["start"]["rho"].as_f64().unwrap();

            if si == 0 {
                assert_eq!(st_gamma.to_bits(), top0_gamma.to_bits(), "start 0 gamma bit-equal to top0");
                assert_eq!(st_rho.to_bits(), top0_rho.to_bits(), "start 0 rho bit-equal to top0");
            } else if si == 1 {
                assert_eq!(st_gamma.to_bits(), top1_gamma.to_bits(), "start 1 gamma bit-equal to top1");
                assert_eq!(st_rho.to_bits(), top1_rho.to_bits(), "start 1 rho bit-equal to top1");
            } else {
                let (pg, pr) = if si.is_multiple_of(2) { (top0_gamma, top0_rho) } else { (top1_gamma, top1_rho) };
                assert!(
                    st_gamma != pg || st_rho != pr,
                    "jittered start {si} must move away from parent"
                );
                assert!((0.05..=0.8).contains(&st_gamma), "jittered gamma {st_gamma} inside [0.05, 0.8]");
                assert!((0.1..=0.9).contains(&st_rho), "jittered rho {st_rho} inside [0.1, 0.9]");
            }
        }
    }

    // ── Stage 3: chained from_profile=@stage2 preserves stage-1 origins ──────
    ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "stage2.toml",
        "--sweep", "beta=0.3,0.5",
        "--starts", "from_profile=@stage2",
        "--starts-top", "2",
        "--starts-jitter", "0.02",
        "--starts-distinct-origins",
        "--n-starts", "3",
        "--seed", "33",
        "--points-out", "stage3_points.tsv",
        "--progress", "none",
    ]);
    let s3_text = std::fs::read_to_string(ws.path("stage3_points.tsv")).unwrap();
    let (_, s3_rows) = parse_tsv_maps(&s3_text);
    assert_eq!(s3_rows.len(), 6);
    for (beta_str, ranked_s1) in &s1_by_beta {
        let allowed_origins = [ranked_s1[0]["origin"].as_str(), ranked_s1[1]["origin"].as_str()];
        let cell_rows: Vec<&HashMap<String, String>> =
            s3_rows.iter().filter(|r| &r["beta"] == beta_str).collect();
        // Because stage 2 only has 2 distinct stage-1 origins, stage 3 with
        // `--starts-top 2 --starts-distinct-origins` must have both stage-1
        // origins in starts 0 and 1 (never collapsing to 1 origin).
        let o0 = cell_rows.iter().find(|r| r["start"] == "0").unwrap()["origin"].as_str();
        let o1 = cell_rows.iter().find(|r| r["start"] == "1").unwrap()["origin"].as_str();
        assert_ne!(o0, o1, "distinct_origins keeps two distinct stage-1 origins in stage 3");
        assert!(allowed_origins.contains(&o0), "stage 3 origin {o0} came from stage 1");
        assert!(allowed_origins.contains(&o1), "stage 3 origin {o1} came from stage 1");
    }

    // ── Missing focal value in source profile is an error ────────────────────
    let missing_err = ws.err(&[
        "profile", "sir.ir.json",
        "--fit", "stage2.toml",
        "--sweep", "beta=0.3,0.9",
        "--starts", "from_profile=@stage1",
        "--n-starts", "2",
        "--progress", "none",
    ]);
    assert!(
        missing_err.contains("beta=0.9") && missing_err.contains("no matching focal value"),
        "missing focal cell error: {missing_err}"
    );

    // ── Incompatible target bounds refuse exact copy (never silently clip) ───
    let narrow_toml = fit_if2_toml(30, 2, 0.5, 10)
        .replace("rho   = { bounds = [0.1, 0.9] }", "rho   = { bounds = [0.899, 0.9] }");
    std::fs::write(ws.path("narrow.toml"), narrow_toml).unwrap();
    let bounds_err = ws.err(&[
        "profile", "sir.ir.json",
        "--fit", "narrow.toml",
        "--sweep", "beta=0.3",
        "--starts", "from_profile=@stage1",
        "--n-starts", "2",
        "--progress", "none",
    ]);
    assert!(
        bounds_err.contains("outside the target bounds") && bounds_err.contains("rho"),
        "bounds refusal error: {bounds_err}"
    );

    // ── `from_profile` is refused on `camdl fit run` ─────────────────────────
    let fit_err = ws.err(&[
        "fit", "run", "stage1.toml",
        "--starts", "from_profile=@stage1",
        "--progress", "none",
    ]);
    assert!(
        fit_err.contains("applies to `camdl profile` only"),
        "fit run refusal: {fit_err}"
    );
}

#[test]
fn point_start_ancestry_does_not_fabricate_distinct_origins_across_from_profile() {
    let ws = Workspace::new();
    let fit = fit_if2_toml(25, 2, 0.5, 10).replace(
        "gamma = { bounds = [0.05, 0.8] }\nrho   = { bounds = [0.1, 0.9] }",
        "gamma = { bounds = [0.05, 0.8], start = 0.2 }\nrho   = { bounds = [0.1, 0.9], start = 0.5 }",
    );
    std::fs::write(ws.path("single.toml"), fit).unwrap();

    ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "single.toml",
        "--sweep", "beta=0.3",
        "--starts", "single",
        "--n-starts", "2",
        "--seed", "5",
        "--label", "s1_single",
        "--points-out", "s1_single.tsv",
        "--progress", "none",
    ]);
    let (_, r1) = parse_tsv_maps(&std::fs::read_to_string(ws.path("s1_single.tsv")).unwrap());
    assert!(r1.iter().all(|r| r["origin"] == "0"), "single starts share origin 0: {r1:?}");

    ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "single.toml",
        "--sweep", "beta=0.3",
        "--starts", "from_profile=@s1_single",
        "--starts-top", "2",
        "--starts-jitter", "0.05",
        "--starts-distinct-origins",
        "--n-starts", "3",
        "--seed", "6",
        "--points-out", "s2_single.tsv",
        "--progress", "none",
    ]);
    let (_, r2) = parse_tsv_maps(&std::fs::read_to_string(ws.path("s2_single.tsv")).unwrap());
    assert!(
        r2.iter().all(|r| r["origin"] == "0"),
        "point-start ancestry must stay origin 0 through from_profile: {r2:?}"
    );
}

#[test]
fn profile_fit_inherits_if2_method_settings_with_cli_override_and_reports_sources() {
    let ws = Workspace::new();
    std::fs::write(ws.path("if2_custom.toml"), fit_if2_toml(35, 4, 0.1, 15)).unwrap();

    // Omit --particles, --iterations, --cooling, --cooling-target-iters: all 4 inherited.
    let out1 = ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "if2_custom.toml",
        "--sweep", "beta=0.3",
        "--n-starts", "1",
        "--seed", "7",
        "--points-out", "inherited.tsv",
        "--progress", "none",
    ]);
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(
        stderr1.contains("35 particles × 4 iterations, cooling 0.1 at 15 iters")
            && stderr1.contains("particles: --fit [method]")
            && stderr1.contains("cooling: --fit [method]"),
        "stderr should report inherited IF2 settings and their sources:\n{stderr1}"
    );

    let (_, rows1) = parse_tsv_maps(&std::fs::read_to_string(ws.path("inherited.tsv")).unwrap());
    let id1: serde_json::Value = serde_json::from_slice(
        &std::fs::read(ws.point_folder(&rows1[0]["run_id"]).join("identity.json")).unwrap(),
    )
    .unwrap();
    let cell1 = &id1["identity"]["method"]["cell"]["If2"];
    assert_eq!(cell1["particles"], 35);
    assert_eq!(cell1["iterations"], 4);
    assert_eq!(cell1["cooling"], 0.1);
    assert_eq!(cell1["cooling_target_iters"], 15);

    // Override only --particles and --cooling on the CLI; iterations and cooling_target_iters stay inherited.
    let out2 = ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "if2_custom.toml",
        "--sweep", "beta=0.3",
        "--particles", "25",
        "--cooling", "0.5",
        "--n-starts", "1",
        "--seed", "7",
        "--points-out", "overridden.tsv",
        "--progress", "none",
    ]);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        stderr2.contains("25 particles × 4 iterations, cooling 0.5 at 15 iters")
            && stderr2.contains("particles: --particles")
            && stderr2.contains("iterations: --fit [method]")
            && stderr2.contains("cooling: --cooling")
            && stderr2.contains("cooling_target_iters: --fit [method]"),
        "stderr should report mixed CLI and --fit [method] sources:\n{stderr2}"
    );

    let (_, rows2) = parse_tsv_maps(&std::fs::read_to_string(ws.path("overridden.tsv")).unwrap());
    let id2: serde_json::Value = serde_json::from_slice(
        &std::fs::read(ws.point_folder(&rows2[0]["run_id"]).join("identity.json")).unwrap(),
    )
    .unwrap();
    let cell2 = &id2["identity"]["method"]["cell"]["If2"];
    assert_eq!(cell2["particles"], 25);
    assert_eq!(cell2["iterations"], 4);
    assert_eq!(cell2["cooling"], 0.5);
    assert_eq!(cell2["cooling_target_iters"], 15);
}

#[test]
fn starts_seed_decouples_profile_starts_from_inference_seed() {
    let ws = Workspace::new();
    std::fs::write(ws.path("fit.toml"), fit_if2_toml(25, 2, 0.5, 10)).unwrap();

    ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "fit.toml",
        "--sweep", "beta=0.3",
        "--n-starts", "2",
        "--seed", "10",
        "--starts-seed", "99",
        "--points-out", "a.tsv",
        "--progress", "none",
    ]);
    ws.ok(&[
        "profile", "sir.ir.json",
        "--fit", "fit.toml",
        "--sweep", "beta=0.3",
        "--n-starts", "2",
        "--seed", "20",
        "--starts-seed", "99",
        "--points-out", "b.tsv",
        "--progress", "none",
    ]);

    let (_, ra) = parse_tsv_maps(&std::fs::read_to_string(ws.path("a.tsv")).unwrap());
    let (_, rb) = parse_tsv_maps(&std::fs::read_to_string(ws.path("b.tsv")).unwrap());
    assert_eq!(ra.len(), 2);
    assert_eq!(rb.len(), 2);
    for (a, b) in ra.iter().zip(rb.iter()) {
        assert_ne!(a["run_id"], b["run_id"], "different --seed produces distinct IF2 runs");
        let ia: serde_json::Value = serde_json::from_slice(
            &std::fs::read(ws.point_folder(&a["run_id"]).join("identity.json")).unwrap(),
        )
        .unwrap();
        let ib: serde_json::Value = serde_json::from_slice(
            &std::fs::read(ws.point_folder(&b["run_id"]).join("identity.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            ia["identity"]["start"], ib["identity"]["start"],
            "same --starts-seed produces identical drawn start vectors"
        );
    }
}

#[test]
fn non_finite_points_appear_as_incomplete_in_points_table_and_are_dropped_by_from_profile() {
    let ws = Workspace::new();
    // Binomial count out of prevalence I: initial prevalence = 100 * a^2;
    // when a = 0.0, I = 0 < observed count 5 so the filter scores -inf.
    let model = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  a     : real  in [-2.0, 2.0]
  gamma : rate  in [0.05, 0.8]
  scale : count in [1.0, 1000.0]
}
transitions {
  infection : S --> I @ 0.5 'per_day * S * I / (S + I + R)
  recovery  : I --> R @ gamma * I
}
init { S = 900  I = scale * a * a  R = 0 }
simulate { from = 0 'days  to = 5 'days }
observations {
  cases {
    columns       { time : time, cases : count }
    projected     = I
    emit_schedule = every 1 'days
    cases ~ binomial(n = projected, p = 0.5)
  }
}
"#;
    std::fs::write(ws.path("prev.camdl"), model).unwrap();
    let (_, camdlc) = binaries();
    let out = Command::new(camdlc).env_clear().arg(ws.path("prev.camdl")).output().unwrap();
    assert!(out.status.success(), "camdlc: {}", String::from_utf8_lossy(&out.stderr));
    std::fs::write(ws.path("prev.ir.json"), out.stdout).unwrap();
    std::fs::write(ws.path("prev_cases.tsv"), "time\tcases\n0\t5\n1\t5\n2\t5\n3\t5\n4\t5\n5\t5\n").unwrap();
    // Start 0 has a = 0.0 (impossible -> -inf), start 1 has a = 0.8 (finite).
    std::fs::write(ws.path("starts.tsv"), "a\n0.0\n0.8\n").unwrap();
    std::fs::write(
        ws.path("prev_fit.toml"),
        r#"[model]
camdl = "prev.ir.json"

[data.observations]
cases = "prev_cases.tsv"

[estimate]
a     = { bounds = [-2.0, 2.0] }
gamma = { bounds = [0.05, 0.8] }

[fixed]
scale = 100

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 2
particles  = 40
iterations = 2
cooling    = 0.9
starts     = { from_table = "starts.tsv" }

[method.perturbation]
a = 0.01
"#,
    )
    .unwrap();

    ws.ok(&[
        "profile", "prev.ir.json",
        "--fit", "prev_fit.toml",
        "--sweep", "gamma=0.2",
        "--n-starts", "2",
        "--seed", "3",
        "--label", "prev_s1",
        "--manifest", "prev_s1.json",
        "--points-out", "prev_s1_points.tsv",
        "--progress", "none",
    ]);

    let pts_text = std::fs::read_to_string(ws.path("prev_s1_points.tsv")).unwrap();
    let cat_text = String::from_utf8(ws.ok(&["cat", "--manifest", "prev_s1.json", "points"]).stdout).unwrap();
    assert_eq!(cat_text, pts_text);

    let (_, rows) = parse_tsv_maps(&pts_text);
    assert_eq!(rows.len(), 2);
    let r0 = rows.iter().find(|r| r["start"] == "0").unwrap();
    let r1 = rows.iter().find(|r| r["start"] == "1").unwrap();
    assert_eq!(r0["completed"], "false");
    assert_eq!(r0["final_loglik"], "-inf");
    assert_eq!(r1["completed"], "true");
    assert!(r1["final_loglik"].parse::<f64>().unwrap().is_finite());

    // Stage 2 from `@prev_s1` drops the non-finite start 0 and inherits only start 1 (origin "1").
    ws.ok(&[
        "profile", "prev.ir.json",
        "--fit", "prev_fit.toml",
        "--sweep", "gamma=0.2",
        "--starts", "from_profile=@prev_s1",
        "--starts-top", "2",
        "--starts-jitter", "0.02",
        "--n-starts", "2",
        "--seed", "4",
        "--points-out", "prev_s2_points.tsv",
        "--progress", "none",
    ]);
    let (_, r2) = parse_tsv_maps(&std::fs::read_to_string(ws.path("prev_s2_points.tsv")).unwrap());
    assert_eq!(r2.len(), 2);
    assert!(
        r2.iter().all(|r| r["origin"] == "1"),
        "stage 2 must drop non-finite start 0 and inherit only finite start 1: {r2:?}"
    );
}

