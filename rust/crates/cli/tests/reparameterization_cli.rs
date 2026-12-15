//! CLI end-to-end tests for fit reparameterizations (§7 & §8):
//! - `camdl inspect --reparameterization NAME`
//! - `camdl eval --reparameterization NAME` (§7 table values)
//! - Mutual-exclusivity refusal (`--reparameterization` + `--no-reparameterizations`)
//! - Fixture `tests/fixtures/reparameterization/fit.toml` doc sync and PMMH
//!   execution under all 3 selections (file's `total_and_share`,
//!   `--reparameterization generation_time`, `--no-reparameterizations`)
//! - The 4 run-identity invariants (§8.6)
//! - ODE `mh` reparameterization execution

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .expect("CARGO_MANIFEST_DIR set under cargo test");
    let p = Path::new(&manifest).join("../../target/release/camdl");
    assert!(
        p.exists(),
        "release camdl binary missing: {} - run `make build-rust` or `make test`",
        p.display()
    );
    p
}

fn camdl_cmd(cwd: &Path, store: &Path) -> Command {
    let mut cmd = Command::new(camdl_bin());
    cmd.current_dir(cwd);
    cmd.env("CAMDL_STORE", store);
    cmd.env("CAMDL_IR_CACHE_DIR", cwd.join("ir-cache"));
    cmd.env_remove("CLICOLOR_FORCE");
    if std::env::var_os("CAMDLC").is_none() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let camdlc = Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe");
        assert!(
            camdlc.exists(),
            "OCaml compiler missing at {} - run `make build-ocaml` or `make build`",
            camdlc.display()
        );
        cmd.env("CAMDLC", camdlc);
        cmd.env("CAMDL_SKIP_VERSION_CHECK", "1");
    }
    cmd
}

fn fixture_dir() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("tests/fixtures/reparameterization")
}

fn tempdir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!(
        "camdl_reparam_cli_{}_{}_{}_{}",
        tag,
        std::process::id(),
        ns,
        n
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn copy_fixture(dst: &Path) {
    let src = fixture_dir();
    for file in ["model.camdl", "fit.toml", "cases.tsv"] {
        std::fs::copy(src.join(file), dst.join(file)).unwrap();
    }
}

fn single_run_id(store: &Path) -> String {
    let mut ids = Vec::new();
    for entry in walk_identity_json(store) {
        let text = std::fs::read_to_string(&entry).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        if v["kind"].as_str() == Some("fit_run") {
            ids.push(v["run_id"].as_str().unwrap().to_string());
        }
    }
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 1, "expected 1 fit_run in {}, found {:?}", store.display(), ids);
    ids.pop().unwrap()
}

fn single_leaf_dir(store: &Path) -> PathBuf {
    let mut dirs = Vec::new();
    for entry in walk_identity_json(store) {
        let text = std::fs::read_to_string(&entry).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        if v["kind"].as_str() == Some("fit_run") {
            dirs.push(entry.parent().unwrap().to_path_buf());
        }
    }
    assert_eq!(dirs.len(), 1, "expected 1 fit_run leaf dir in {}, found {:?}", store.display(), dirs);
    dirs.pop().unwrap()
}

fn all_run_ids_and_problems(store: &Path) -> (Vec<String>, Vec<String>) {
    let mut run_ids = Vec::new();
    let mut problem_ids = Vec::new();
    for entry in walk_identity_json(store) {
        let text = std::fs::read_to_string(&entry).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        match v["kind"].as_str() {
            Some("fit_run") => run_ids.push(v["run_id"].as_str().unwrap().to_string()),
            Some("fit") => problem_ids.push(v["run_id"].as_str().unwrap().to_string()),
            _ => {}
        }
    }
    run_ids.sort();
    run_ids.dedup();
    problem_ids.sort();
    problem_ids.dedup();
    (run_ids, problem_ids)
}

fn walk_identity_json(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            out.extend(walk_identity_json(&p));
        } else if p.file_name().and_then(|s| s.to_str()) == Some("identity.json") {
            out.push(p);
        }
    }
    out
}

#[test]
fn fixture_fit_toml_matches_proposal_doc() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let proposal = Path::new(&manifest)
        .join("../../../docs/dev/proposals/2026-12-14-fit-parameterizations.md");
    assert!(
        proposal.exists(),
        "proposal doc missing at {}",
        proposal.display()
    );
    let doc = std::fs::read_to_string(&proposal).unwrap();
    let fixture = std::fs::read_to_string(fixture_dir().join("fit.toml")).unwrap();
    let needle = format!("```toml\n{fixture}```");
    assert!(
        doc.contains(&needle),
        "fixtures/reparameterization/fit.toml drifted from docs/dev/proposals/2026-12-14-fit-parameterizations.md"
    );
}

#[test]
fn inspect_and_eval_reparameterization_match_proposal_table() {
    let dir = tempdir("inspect_eval");
    let store = dir.join("store");
    let model = fixture_dir().join("model.camdl");

    // 1. camdl inspect --reparameterization generation_time
    let out = camdl_cmd(&dir, &store)
        .args(["inspect", model.to_str().unwrap(), "--reparameterization", "generation_time"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("generation_time"), "{stdout}");
    assert!(stdout.contains("mean intrinsic generation interval"), "{stdout}");
    assert!(stdout.contains("Replaces"), "{stdout}");
    assert!(stdout.contains("to_model"), "{stdout}");
    assert!(stdout.contains("from_model"), "{stdout}");
    assert!(stdout.contains("Jacobian"), "{stdout}");

    // 2. camdl eval --reparameterization generation_time at (d_E=8.5, d_I=5) (§7 table)
    let out = camdl_cmd(&dir, &store)
        .args([
            "eval",
            model.to_str().unwrap(),
            "--reparameterization",
            "generation_time",
            "--param",
            "d_E=8.5",
            "--param",
            "d_I=5",
            "--param",
            "R0=4",
            "--param",
            "rho=0.5",
            "--param",
            "N0=100000",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let eval_out = String::from_utf8_lossy(&out.stdout);
    assert!(eval_out.contains("Reparameterization: generation_time"), "{eval_out}");
    assert!(eval_out.contains("11.625"), "expected G = 11.625:\n{eval_out}");
    assert!(eval_out.contains("0.7311827957"), "expected f = 68/93:\n{eval_out}");
    assert!(eval_out.contains("Sign of joint determinant det(d theta / d q): -1"), "{eval_out}");
    let expected_joint = format!("{:.10}", 18.6_f64.ln());
    let expected_combined = format!("{:.10}", 42.5_f64.ln());
    assert!(
        eval_out.contains(&expected_joint),
        "expected joint log|det J| ≈ {expected_joint} (log 18.6):\n{eval_out}"
    );
    assert!(
        eval_out.contains(&expected_combined),
        "expected combined log|det| ≈ {expected_combined} (log 42.5):\n{eval_out}"
    );
    assert!(eval_out.contains("8.5000000000"), "{eval_out}");
    assert!(eval_out.contains("5.0000000000"), "{eval_out}");
    assert!(eval_out.contains("Unit-free rcond(S):"), "{eval_out}");
    assert!(eval_out.contains("Central-FD max |S_fd-S|:"), "{eval_out}");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cli_selection_flags_are_mutually_exclusive() {
    let dir = tempdir("mutex");
    let store = dir.join("store");
    // Does not even need fit.toml to exist: clap must refuse before reading any file.
    let out = camdl_cmd(&dir, &store)
        .args([
            "fit",
            "run",
            "nonexistent.toml",
            "--reparameterization",
            "total_and_share",
            "--no-reparameterizations",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "must refuse mutually exclusive selection flags");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("cannot be used with"),
        "expected clap conflict message, got:\n{stderr}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn fixture_pmmh_runs_under_all_three_selections() {
    let dir = tempdir("three_selections");
    copy_fixture(&dir);
    // Keep the integration test snappy (40 iterations instead of 400) while preserving
    // the exact structure, proposal sub-tables, and selection keys of the fixture.
    let fit_text = std::fs::read_to_string(dir.join("fit.toml"))
        .unwrap()
        .replace("particles = 200", "particles = 40")
        .replace("iterations = 400", "iterations = 40")
        .replace("burn_in = 100", "burn_in = 10");
    std::fs::write(dir.join("fit.toml"), &fit_text).unwrap();

    let store = dir.join("shared-store");

    // 1. File's own selection: total_and_share
    let out1 = camdl_cmd(&dir, &store)
        .args(["fit", "run", "fit.toml", "--store", store.to_str().unwrap(), "--progress", "none"])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "total_and_share run failed:\n{}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(
        err1.contains("R0=0.1000 (written), total_and_share.total=0.0300 (written), total_and_share.share=0.2500 (written), rho=0.1000 (written)"),
        "expected active variable order and written tags:\n{err1}"
    );
    assert!(
        err1.contains("unused proposal scales"),
        "expected unused scales line:\n{err1}"
    );

    // 2. CLI override: --reparameterization generation_time (replaces file list)
    let out2 = camdl_cmd(&dir, &store)
        .args([
            "fit",
            "run",
            "fit.toml",
            "--store",
            store.to_str().unwrap(),
            "--reparameterization",
            "generation_time",
            "--progress",
            "none",
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "generation_time run failed:\n{}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        err2.contains("R0=0.1000 (written), generation_time.G=0.0300 (written), generation_time.f=0.2500 (written), rho=0.1000 (written)"),
        "expected generation_time active order:\n{err2}"
    );

    // 3. CLI override: --no-reparameterizations
    let out3 = camdl_cmd(&dir, &store)
        .args([
            "fit",
            "run",
            "fit.toml",
            "--store",
            store.to_str().unwrap(),
            "--no-reparameterizations",
            "--progress",
            "none",
        ])
        .output()
        .unwrap();
    assert!(
        out3.status.success(),
        "no-reparameterizations run failed:\n{}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let err3 = String::from_utf8_lossy(&out3.stderr);
    assert!(
        err3.contains("R0=0.1000, d_E=0.0800, d_I=0.0800, rho=0.1000"),
        "expected unmapped active order:\n{err3}"
    );

    // All three runs must share ONE fit_problem and produce THREE distinct fit_runs!
    let (runs, problems) = all_run_ids_and_problems(&store);
    assert_eq!(problems.len(), 1, "all 3 parameterizations must share one FitProblem: {problems:?}");
    assert_eq!(runs.len(), 3, "each parameterization must have its own FitRun: {runs:?}");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn four_run_identity_invariants() {
    let dir = tempdir("run_identity_4");
    copy_fixture(&dir);
    let base_model = std::fs::read_to_string(dir.join("model.camdl")).unwrap();
    let short_fit = std::fs::read_to_string(dir.join("fit.toml"))
        .unwrap()
        .replace("particles = 200", "particles = 25")
        .replace("iterations = 400", "iterations = 20")
        .replace("burn_in = 100", "burn_in = 5");
    std::fs::write(dir.join("fit.toml"), &short_fit).unwrap();

    let run_id_for = |label: &str, model_src: &str, extra_args: &[&str]| -> String {
        let sub = dir.join(label);
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("model.camdl"), model_src).unwrap();
        std::fs::write(sub.join("fit.toml"), &short_fit).unwrap();
        std::fs::copy(dir.join("cases.tsv"), sub.join("cases.tsv")).unwrap();
        let store = sub.join("store");
        let mut cmd = camdl_cmd(&sub, &store);
        cmd.args(["fit", "run", "fit.toml", "--store", store.to_str().unwrap(), "--progress", "none"]);
        cmd.args(extra_args);
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "run `{label}` failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        single_run_id(&store)
    };

    // Baseline IDs: no-map and total_and_share
    let base_none = run_id_for("base_none", &base_model, &["--no-reparameterizations"]);
    let base_ts = run_id_for("base_ts", &base_model, &[]);

    // 1. Adding an unselected map to model.camdl leaves BOTH no-map and total_and_share unchanged.
    let added_map = format!(
        "{base_model}\nreparameterizations {{\n  extra_alt {{\n    replaces = [d_E, d_I]\n    coordinates {{ u : duration  v : probability }}\n    to_model {{ d_E = u * v  d_I = u * (1 - v) }}\n    from_model {{ u = d_E + d_I  v = d_E / (d_E + d_I) }}\n  }}\n}}\n"
    );
    assert_eq!(
        run_id_for("added_none", &added_map, &["--no-reparameterizations"]),
        base_none,
        "1a: adding an unselected map must not change no-map run ID"
    );
    assert_eq!(
        run_id_for("added_ts", &added_map, &[]),
        base_ts,
        "1b: adding an unselected map must not change other-map run ID"
    );

    // 2. Editing an equation of an unselected map (generation_time) leaves BOTH unchanged.
    let edited_unselected = base_model.replace("0.625", "0.75");
    assert_ne!(edited_unselected, base_model);
    assert_eq!(
        run_id_for("edit_unsel_none", &edited_unselected, &["--no-reparameterizations"]),
        base_none,
        "2a: editing an unselected map equation must not change no-map run ID"
    );
    assert_eq!(
        run_id_for("edit_unsel_ts", &edited_unselected, &[]),
        base_ts,
        "2b: editing an unselected map equation must not change other-map run ID"
    );

    // 3. Editing an equation of the selected map (total_and_share) CHANGES its run ID.
    let edited_selected = base_model
        .replace("d_E = total * share", "d_E = total * (1 - share)")
        .replace("d_I = total * (1 - share)", "d_I = total * share")
        .replace("share = d_E / (d_E + d_I)", "share = d_I / (d_E + d_I)");
    assert_ne!(
        run_id_for("edit_sel_ts", &edited_selected, &[]),
        base_ts,
        "3: editing an equation of the selected map must change its run ID"
    );
    assert_eq!(
        run_id_for("edit_sel_none", &edited_selected, &["--no-reparameterizations"]),
        base_none,
        "3b: editing total_and_share still leaves no-map run ID unchanged"
    );

    // 4. Editing only a map's #' doc comment changes neither run ID.
    let edited_doc = base_model.replace(
        "Sample the two durations as their sum and the latent stage's share of it.",
        "Updated documentation comment for total_and_share.",
    );
    assert_ne!(edited_doc, base_model);
    assert_eq!(
        run_id_for("edit_doc_none", &edited_doc, &["--no-reparameterizations"]),
        base_none,
        "4a: editing a map's doc comment must not change no-map run ID"
    );
    assert_eq!(
        run_id_for("edit_doc_ts", &edited_doc, &[]),
        base_ts,
        "4b: editing a map's doc comment must not change selected-map run ID"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn ode_mh_reparameterization_runs_end_to_end() {
    let dir = tempdir("ode_mh");
    copy_fixture(&dir);
    let mh_fit = r#"
[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
d_E = { start = 8.0, prior = { log_normal = { mu = 2.14, sigma = 0.18 } } }
d_I = { start = 5.0, prior = { log_normal = { mu = 1.61, sigma = 0.30 } } }
R0 = { start = 4.0, prior = { log_uniform = { lower = 1.0, upper = 20.0 } } }
rho = { start = 0.5, prior = { beta = { alpha = 5.0, beta = 5.0 } } }

[fixed]
N0 = 100000

[method]
algorithm = "mh"
backend = "ode"
chains = 2
iterations = 60
burn_in = 20
starts = "single"
reparameterizations = ["generation_time"]
dt_check = { enabled = false }

[method.proposal]
R0 = 0.1
rho = 0.1

[method.proposal.generation_time]
G = 0.03
f = 0.25
"#;
    std::fs::write(dir.join("fit_mh.toml"), mh_fit).unwrap();
    let store = dir.join("store");
    let out = camdl_cmd(&dir, &store)
        .args(["fit", "run", "fit_mh.toml", "--store", store.to_str().unwrap(), "--progress", "none"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "ODE mh reparam fit failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("generation_time.G=0.0300 (written)"), "{stderr}");
    let leaf_dir = single_leaf_dir(&store);
    let run_inputs: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(leaf_dir.join("run_inputs.json")).unwrap())
            .unwrap();
    let val_arr = run_inputs["reparameterization_validation"]
        .as_array()
        .expect("ODE mh run_inputs.json records reparameterization_validation");
    assert_eq!(val_arr.len(), 1);
    assert_eq!(val_arr[0]["map_name"], "generation_time");
    assert!(val_arr[0]["points_checked"].as_u64().unwrap() >= 26);
    std::fs::remove_dir_all(&dir).ok();
}

fn read_mle_params(store: &Path) -> (f64, std::collections::BTreeMap<String, f64>) {
    let mut found = Vec::new();
    for id_path in walk_identity_json(store) {
        let text = std::fs::read_to_string(&id_path).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        if v["kind"].as_str() == Some("fit_run") {
            let folder = id_path.parent().unwrap();
            let mle_path = folder.join("mle_params.toml");
            if mle_path.exists() {
                found.push(mle_path);
            }
        }
    }
    assert_eq!(found.len(), 1, "expected 1 mle_params.toml in {}", store.display());
    let text = std::fs::read_to_string(&found[0]).unwrap();
    let doc: toml::Table = text.parse().unwrap();
    let ll = doc["provenance"]["log_likelihood"].as_float().unwrap();
    let mut params = std::collections::BTreeMap::new();
    for (k, v) in &doc {
        if let Some(x) = v.as_float() {
            params.insert(k.clone(), x);
        }
    }
    (ll, params)
}

#[test]
fn nlopt_sbplx_bobyqa_and_lbfgs_recover_same_mle_without_determinant_penalty() {
    let dir = tempdir("nlopt_mle_invariance");
    copy_fixture(&dir);

    let run_opt = |tag: &str, algo: &str, reparam: &str| -> (f64, std::collections::BTreeMap<String, f64>) {
        let fit_text = format!(
            r#"
[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
d_E = {{ start = 7.0 }}
d_I = {{ start = 6.0 }}

[fixed]
R0 = 4.0
rho = 0.5
N0 = 100000

[method]
algorithm = "{algo}"
backend = "ode"
chains = 1
tolerance = 1e-7
max_evals = 2000
starts = "single"
dt_check = {{ enabled = false }}
{reparam}
"#
        );
        let fit_file = dir.join(format!("fit_{tag}.toml"));
        std::fs::write(&fit_file, fit_text).unwrap();
        let store = dir.join(format!("store_{tag}"));
        let out = camdl_cmd(&dir, &store)
            .args([
                "fit",
                "run",
                fit_file.to_str().unwrap(),
                "--store",
                store.to_str().unwrap(),
                "--progress",
                "none",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "nlopt `{tag}` failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        read_mle_params(&store)
    };

    // Baseline unmapped nl-sbplx MLE
    let (ll_base, p_base) = run_opt("sbplx_base", "nl-sbplx", "");

    // All three optimizers under `generation_time` must hit the EXACT same likelihood
    // optimum (zero determinant penalty!).
    for algo in ["nl-sbplx", "nl-bobyqa", "nl-lbfgs"] {
        let (ll_map, p_map) = run_opt(
            &format!("{algo}_gt"),
            algo,
            r#"reparameterizations = ["generation_time"]"#,
        );
        assert!(
            (ll_map - ll_base).abs() < 1e-2,
            "{algo} with generation_time: ll={ll_map:.6} vs base={ll_base:.6} (determinant penalty leak?)"
        );
        assert!(
            (p_map["d_E"] - p_base["d_E"]).abs() < 5e-2 && (p_map["d_I"] - p_base["d_I"]).abs() < 5e-2,
            "{algo} with generation_time: MLE ({:.4}, {:.4}) vs base ({:.4}, {:.4})",
            p_map["d_E"],
            p_map["d_I"],
            p_base["d_E"],
            p_base["d_I"]
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn mle_methods_refuse_boxed_targets() {
    let dir = tempdir("mle_refuse_boxed");
    copy_fixture(&dir);

    for (algo, backend, extra) in [
        ("nl-sbplx", "ode", "chains = 1\ndt_check = { enabled = false }"),
        ("nl-bobyqa", "ode", "chains = 1\ndt_check = { enabled = false }"),
        ("nl-lbfgs", "ode", "chains = 1\ndt_check = { enabled = false }"),
        ("if2", "chain_binomial", "chains = 1\nparticles = 20\niterations = 2\ncooling = 0.9\ndt_check = { enabled = false }"),
    ] {
        let fit_text = format!(
            r#"
[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
d_E = {{ start = 8.0, bounds = [2.0, 20.0] }}
d_I = {{ start = 5.0 }}

[fixed]
R0 = 4.0
rho = 0.5
N0 = 100000

[method]
algorithm = "{algo}"
backend = "{backend}"
starts = "single"
reparameterizations = ["total_and_share"]
{extra}
"#
        );
        let fit_file = dir.join(format!("fit_boxed_{algo}.toml"));
        std::fs::write(&fit_file, fit_text).unwrap();
        let store = dir.join(format!("store_{algo}"));
        let out = camdl_cmd(&dir, &store)
            .args([
                "fit",
                "run",
                fit_file.to_str().unwrap(),
                "--store",
                store.to_str().unwrap(),
                "--progress",
                "none",
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "{algo} must refuse boxed target d_E under reparameterization"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("box") || stderr.contains("narrower"),
            "{algo} refusal should mention boxed target, got:\n{stderr}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn if2_reparameterization_runs_with_subtable_perturbations_and_refuses_simplex_overlap() {
    let dir = tempdir("if2_reparam");
    copy_fixture(&dir);

    let fit_if2 = r#"
[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
d_E = { start = 8.0 }
d_I = { start = 5.0 }
R0 = { start = 4.0 }
rho = { start = 0.5 }

[fixed]
N0 = 100000

[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 1
particles = 100
iterations = 4
cooling = 0.8
starts = "single"
reparameterizations = ["total_and_share"]
dt_check = { enabled = false }

[method.loglik_eval]
n_particles = 100
n_replicates = 2

[method.perturbation]
R0 = 0.005
rho = 0.005
d_E = 0.04

[method.perturbation.total_and_share]
total = 0.005
share = 0.015

[method.perturbation.generation_time]
G = 0.03
"#;
    std::fs::write(dir.join("fit_if2.toml"), fit_if2).unwrap();
    let store = dir.join("store_if2");
    let out = camdl_cmd(&dir, &store)
        .args([
            "fit",
            "run",
            "fit_if2.toml",
            "--store",
            store.to_str().unwrap(),
            "--progress",
            "none",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "IF2 reparam fit failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("total_and_share.total"), "{stderr}");
    assert!(stderr.contains("total_and_share.share"), "{stderr}");
    assert!(stderr.contains("unused perturbation scales"), "{stderr}");

    let (ll, mle) = read_mle_params(&store);
    assert!(ll.is_finite(), "IF2 MLE loglik must be finite, got {ll}");
    assert!(mle["d_E"] > 0.0 && mle["d_I"] > 0.0, "canonical MLE params: {mle:?}");

    // Simplex overlap refusal:
    let simplex_model = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  a : probability
  b : probability
  gamma : rate
}
transitions {
  inf : S --> I @ (a + b) * 0.5 'per_day * S * I / (S + I + R)
  rec : I --> R @ gamma * I
}
init { S = 990  I = 10  R = 0 }
observations {
  cases {
    columns { time : time, cases : count }
    covers = closing_at(time, 7 'days)
    projected = incidence(inf)
    emit_schedule = every 7 'days
    cases ~ poisson(rate = projected)
  }
}
simulate { from = 0 'days  to = 35 'days  dt = 1 'days }
reparameterizations {
  ab_alt {
    replaces = [a, b]
    coordinates { u : probability  v : probability }
    to_model { a = u  b = v }
    from_model { u = a  v = b }
  }
}
"#;
    std::fs::write(dir.join("simplex.camdl"), simplex_model).unwrap();
    let simplex_fit = r#"
[model]
camdl = "simplex.camdl"

[data.observations]
cases = "cases.tsv"

[[simplex_groups]]
params = ["a", "b"]

[estimate]
a = { start = 0.6 }
b = { start = 0.4 }

[fixed]
gamma = 0.2

[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 1
particles = 20
iterations = 2
cooling = 0.8
starts = "single"
reparameterizations = ["ab_alt"]
dt_check = { enabled = false }
"#;
    std::fs::write(dir.join("fit_simplex.toml"), simplex_fit).unwrap();
    let store_s = dir.join("store_simplex");
    let out_s = camdl_cmd(&dir, &store_s)
        .args([
            "fit",
            "run",
            "fit_simplex.toml",
            "--store",
            store_s.to_str().unwrap(),
            "--progress",
            "none",
        ])
        .output()
        .unwrap();
    assert!(!out_s.status.success(), "must refuse simplex_groups overlap with selected map");
    let stderr_s = String::from_utf8_lossy(&out_s.stderr);
    assert!(stderr_s.contains("simplex_groups"), "{stderr_s}");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn pgas_nuts_reparameterization_runs_end_to_end_and_refuses_boxed_targets() {
    let dir = tempdir("pgas_nuts_reparam");
    copy_fixture(&dir);

    let fit_pgas = r#"
[model]
camdl = "model.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
d_E = { start = 8.0, prior = { log_normal = { mu = 2.14, sigma = 0.18 } } }
d_I = { start = 5.0, prior = { log_normal = { mu = 1.61, sigma = 0.30 } } }
rho = { start = 0.5, prior = { beta = { alpha = 5.0, beta = 5.0 } } }

[fixed]
R0 = 4.0
N0 = 100000

[method]
algorithm = "pgas"
backend = "chain_binomial"
chains = 2
particles = 25
sweeps = 12
burn_in = 4
thin = 1
starts = "single"
reparameterizations = ["generation_time"]
"#;
    std::fs::write(dir.join("fit_pgas.toml"), fit_pgas).unwrap();
    let store = dir.join("store_pgas");
    let out = camdl_cmd(&dir, &store)
        .args([
            "fit",
            "run",
            "fit_pgas.toml",
            "--store",
            store.to_str().unwrap(),
            "--progress",
            "none",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "PGAS NUTS reparam fit failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("reparameterizations: [generation_time]"),
        "expected reparameterizations printout:\n{stderr}"
    );

    // Boxed target must be refused by PGAS:
    let fit_pgas_boxed = fit_pgas.replace(
        "d_E = { start = 8.0, prior = { log_normal = { mu = 2.14, sigma = 0.18 } } }",
        "d_E = { start = 8.0, bounds = [2.0, 20.0], prior = { log_normal = { mu = 2.14, sigma = 0.18 } } }",
    );
    std::fs::write(dir.join("fit_pgas_boxed.toml"), fit_pgas_boxed).unwrap();
    let store_b = dir.join("store_pgas_boxed");
    let out_b = camdl_cmd(&dir, &store_b)
        .args([
            "fit",
            "run",
            "fit_pgas_boxed.toml",
            "--store",
            store_b.to_str().unwrap(),
            "--progress",
            "none",
        ])
        .output()
        .unwrap();
    assert!(!out_b.status.success(), "PGAS must refuse boxed target under reparameterization");
    let stderr_b = String::from_utf8_lossy(&out_b.stderr);
    assert!(stderr_b.contains("box") || stderr_b.contains("narrower"), "{stderr_b}");

    // Verify `camdl fit summary` reports the active reparameterization selection
    // and the run record carries per-map validation stats (§4).
    let run_id = single_run_id(&store);
    let leaf_dir = single_leaf_dir(&store);
    let run_inputs_text = std::fs::read_to_string(leaf_dir.join("run_inputs.json"))
        .expect("run_inputs.json exists");
    let run_inputs: serde_json::Value = serde_json::from_str(&run_inputs_text).unwrap();
    let val_arr = run_inputs["reparameterization_validation"]
        .as_array()
        .expect("run_inputs.json records reparameterization_validation");
    assert_eq!(val_arr.len(), 1);
    assert_eq!(val_arr[0]["map_name"], "generation_time");
    assert!(val_arr[0]["points_checked"].as_u64().unwrap() >= 26);
    assert!(val_arr[0]["max_round_trip_err"].as_f64().unwrap() < 1e-9);

    let sum_out = camdl_cmd(&dir, &store)
        .args(["fit", "summary", &run_id])
        .output()
        .unwrap();
    assert!(
        sum_out.status.success(),
        "fit summary failed:\n{}",
        String::from_utf8_lossy(&sum_out.stderr)
    );
    let sum_text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&sum_out.stdout),
        String::from_utf8_lossy(&sum_out.stderr)
    );
    assert!(
        sum_text.contains("reparameterizations: generation_time"),
        "expected fit summary to display active reparameterization:\n{sum_text}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn map_listing_order_invariance_and_profile_notice() {
    let dir = tempdir("order_and_profile");
    copy_fixture(&dir);

    // Add a second disjoint 2-coord map on (R0, rho) so we can test listing
    // two maps in both orders ["total_and_share", "r0_rho"] vs ["r0_rho", "total_and_share"].
    let orig_model = std::fs::read_to_string(dir.join("model.camdl")).unwrap();
    let two_map_model = orig_model.replace(
        "transitions {",
        r#"reparameterizations {
  r0_rho {
    replaces = [R0, rho]
    coordinates {
      r_scaled : positive
      p_rep    : probability
    }
    to_model {
      R0  = r_scaled * 1.0
      rho = p_rep
    }
    from_model {
      r_scaled = R0
      p_rep    = rho
    }
  }
}

transitions {"#,
    );
    std::fs::write(dir.join("model_two.camdl"), two_map_model).unwrap();

    let fit_base = |order: &str| {
        format!(
            r#"
[model]
camdl = "model_two.camdl"

[data.observations]
cases = "cases.tsv"

[estimate]
d_E = {{ start = 8.0, prior = {{ log_normal = {{ mu = 2.14, sigma = 0.18 }} }} }}
d_I = {{ start = 5.0, prior = {{ log_normal = {{ mu = 1.61, sigma = 0.30 }} }} }}
R0 = {{ start = 4.0, prior = {{ log_uniform = {{ lower = 1.0, upper = 20.0 }} }} }}
rho = {{ start = 0.5, prior = {{ beta = {{ alpha = 5.0, beta = 5.0 }} }} }}

[fixed]
N0 = 100000

[method]
algorithm = "mh"
backend = "ode"
chains = 1
iterations = 40
burn_in = 10
starts = "single"
reparameterizations = {order}
"#
        )
    };
    std::fs::write(dir.join("fit_ab.toml"), fit_base(r#"["total_and_share", "r0_rho"]"#)).unwrap();
    std::fs::write(dir.join("fit_ba.toml"), fit_base(r#"["r0_rho", "total_and_share"]"#)).unwrap();

    let store_ab = dir.join("store_ab");
    let store_ba = dir.join("store_ba");
    for (cfg, st) in [("fit_ab.toml", &store_ab), ("fit_ba.toml", &store_ba)] {
        let out = camdl_cmd(&dir, st)
            .args(["fit", "run", cfg, "--store", st.to_str().unwrap(), "--progress", "none"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "fit {cfg} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let id_ab = single_run_id(&store_ab);
    let id_ba = single_run_id(&store_ba);
    assert_eq!(
        id_ab, id_ba,
        "listing disjoint maps in different orders must yield the same run id: {id_ab} vs {id_ba}"
    );

    // `camdl profile --fit` ignores [method] reparameterizations and prints one clear notice.
    let store_prof = dir.join("store_prof");
    let prof_out = camdl_cmd(&dir, &store_prof)
        .args([
            "profile",
            "model.camdl",
            "--fit",
            "fit.toml",
            "--sweep",
            "R0=3,5",
            "--algorithm",
            "nl-sbplx",
            "--backend",
            "ode",
        ])
        .output()
        .unwrap();
    let prof_stderr = String::from_utf8_lossy(&prof_out.stderr);
    assert!(
        prof_stderr.contains("ignoring [method] reparameterizations"),
        "expected profile --fit notice about ignoring reparameterizations:\n{prof_stderr}"
    );

    // Verify the §20.5 example in docs/camdl-language-spec.md compiles cleanly when wrapped in a model.
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let spec_path = Path::new(&manifest).join("../../../docs/camdl-language-spec.md");
    let spec_text = std::fs::read_to_string(&spec_path).unwrap();
    let sec_start = spec_text
        .find("### 20.5 Reparameterizations")
        .expect("§20.5 heading in language spec");
    let after = &spec_text[sec_start..];
    let fence_start = after.find("```camdl\n").expect("```camdl block in §20.5") + "```camdl\n".len();
    let fence_end = after[fence_start..].find("\n```").expect("closing fence in §20.5");
    let snippet = &after[fence_start..fence_start + fence_end];
    let spec_model = format!(
        "time_unit = 'days\ncompartments {{ S, E, I, R }}\n\
         parameters {{ d_E : duration  d_I : duration  R0 : positive  N0 : count }}\n\
         {snippet}\n\
         transitions {{\n\
           inf : S --> E @ (R0 / d_I) * S * I / N0\n\
           pro : E --> I @ E / d_E\n\
           rec : I --> R @ I / d_I\n\
         }}\n\
         init {{ S = N0 - 1  E = 0  I = 1  R = 0 }}\n\
         simulate {{ from = 0 'days  to = 10 'days }}\n"
    );
    let spec_camdl = dir.join("spec_20_5.camdl");
    std::fs::write(&spec_camdl, spec_model).unwrap();
    let chk = camdl_cmd(&dir, &store_ab)
        .args(["check", spec_camdl.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "§20.5 language-spec example failed `camdl check`:\n{}",
        String::from_utf8_lossy(&chk.stderr)
    );

    std::fs::remove_dir_all(&dir).ok();
}
