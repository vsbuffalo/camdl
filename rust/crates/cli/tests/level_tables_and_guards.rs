//! End-to-end integration tests for compile-time `level(D)` tables and static guards:
//! 1. Shared environmental noise (`overdispersed(..., noise = env[mixing[a]])`) +
//!    mapped hazards + guarded reductions + windowed flow projections on
//!    fixed-seed chain-binomial: byte-exact trajectory and projected-flow match
//!    against an explicit 0/1 membership-matrix baseline (proving shared driver
//!    identity and draw-order preservation).
//! 2. Non-overdispersed mapped hazards + guarded reductions + windowed flow
//!    projections across all three backends (ODE, Gillespie, chain-binomial):
//!    exact equivalence against the explicit baseline.

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    Path::new(&manifest).join("../../..").canonicalize().unwrap()
}

fn camdlc_bin() -> PathBuf {
    let p = repo_root().join("ocaml/_build/default/bin/camdlc.exe");
    assert!(p.exists(), "branch-built camdlc.exe missing at {}", p.display());
    p
}

fn camdl_bin() -> PathBuf {
    let p = repo_root().join("rust/target/release/camdl");
    assert!(p.exists(), "branch-built camdl missing at {}", p.display());
    p
}

fn tempdir(tag: &str) -> PathBuf {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("camdl_de_{}_{}_{}", tag, std::process::id(), ns));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn compile_ir(dir: &Path, name: &str, src: &str) -> PathBuf {
    let camdl_path = dir.join(format!("{name}.camdl"));
    let ir_path = dir.join(format!("{name}.ir.json"));
    std::fs::write(&camdl_path, src).unwrap();
    let out = Command::new(camdlc_bin())
        .args([camdl_path.to_str().unwrap(), "-o", ir_path.to_str().unwrap()])
        .output()
        .expect("run camdlc");
    assert!(
        out.status.success(),
        "camdlc failed for {name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    ir_path
}

fn run_sim(
    store_dir: &Path,
    ir: &Path,
    backend: &str,
    params: &[&str],
    traj: &Path,
    obs_dir: Option<&Path>,
) {
    let mut cmd = Command::new(camdl_bin());
    cmd.env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .args([
            "simulate",
            ir.to_str().unwrap(),
            "--store",
            store_dir.to_str().unwrap(),
            "--backend",
            backend,
            "--dt",
            "1",
            "--seed",
            "12345",
            "-o",
            traj.to_str().unwrap(),
        ]);
    if let Some(od) = obs_dir {
        cmd.args(["--obs-dir", od.to_str().unwrap()]);
    }
    let out = cmd.args(params).output().expect("run simulate");
    assert!(
        out.status.success(),
        "simulate {backend} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn non_comment_lines(s: &str) -> Vec<&str> {
    s.lines().filter(|l| !l.starts_with('#')).collect()
}

fn assert_trajectories_match_ignoring_group_suffix(lifted_tsv: &str, explicit_tsv: &str, label: &str) {
    let mut l_lines = lifted_tsv.lines().filter(|l| !l.starts_with('#'));
    let mut e_lines = explicit_tsv.lines().filter(|l| !l.starts_with('#'));

    let l_hdr: Vec<&str> = l_lines.next().expect("lifted header").split('\t').collect();
    let e_hdr: Vec<&str> = e_lines.next().expect("explicit header").split('\t').collect();
    assert_eq!(
        l_hdr.len(),
        e_hdr.len(),
        "{label}: column count mismatch: lifted={l_hdr:?} explicit={e_hdr:?}"
    );
    for (lh, eh) in l_hdr.iter().zip(e_hdr.iter()) {
        if lh != eh {
            let expected_with_child = format!("{lh}_child");
            let expected_with_adult = format!("{lh}_adult");
            assert!(
                *eh == expected_with_child || *eh == expected_with_adult,
                "{label}: unexpected header mismatch: lifted={lh} explicit={eh}"
            );
        }
    }

    let l_rows: Vec<&str> = l_lines.collect();
    let e_rows: Vec<&str> = e_lines.collect();
    assert_eq!(
        l_rows, e_rows,
        "{label}: trajectory data rows differ between lifted and explicit"
    );
}

#[test]
fn shared_noise_lifted_level_maps_match_explicit_fixed_seed_chain_binomial() {
    let dir = tempdir("shared_noise");
    let store = dir.join("store");

    let lifted_src = r#"
time_unit = 'days
dimensions {
  cohort  = [k00..k03]
  contact = [child, adult]
  report  = [u5, o5]
}
compartments { S, I, R }
stratify(by = cohort)
parameters {
  beta  : rate in [0.01, 2.0]
  gamma : rate in [0.01, 1.0]
  sigma_env[contact] : positive dim T in [0.001, 1.0]
}
tables {
  mixing[cohort]    : level(contact) = [child, child, adult, adult]
  reporting[cohort] : level(report)  = [u5, u5, o5, o5]
  mu[contact]       : rate 'per_year = [0.01, 0.05]
  C[src: contact, dst: contact] : real = [[2.0, 1.0], [1.0, 2.0]]
}
noise {
  env[g in contact] : gamma_white_noise(intensity = sigma_env[g])
}
let I_grp[g in contact] = sum(a in cohort where mixing[a] == g, I[a])
let N = S + I + R
transitions {
  inf[a in cohort] : S[a] --> I[a]
    @ overdispersed(beta * S[a] * sum(g in contact, C[src = mixing[a], dst = g] * I_grp[g]) / N, noise = env[mixing[a]])
  recovery[a in cohort] : I[a] --> R[a] @ (gamma + mu[mixing[a]]) * I[a]
}
init {
  S[a in cohort] = 500
  I[k00] = 10  I[k01] = 5  I[k02] = 3  I[k03] = 2
  R[a in cohort] = 0
}
observations {
  u5_rec {
    columns { time : time, n_rec : count }
    projected = sum(a in cohort where reporting[a] == u5, incidence(recovery[a]))
    n_rec ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
  }
}
simulate { from = 0 'days  to = 28 'days }
"#;

    let explicit_src = r#"
time_unit = 'days
dimensions {
  cohort  = [k00, k01, k02, k03]
  contact = [child, adult]
}
compartments { S, I, R }
stratify(by = cohort)
parameters {
  beta  : rate in [0.01, 2.0]
  gamma : rate in [0.01, 1.0]
  sigma_env[contact] : positive dim T in [0.001, 1.0]
}
tables {
  in_grp[cohort, contact] : positive = [[1, 0], [1, 0], [0, 1], [0, 1]]
  mu[contact]       : rate 'per_year = [0.01, 0.05]
  C[src: contact, dst: contact] : real = [[2.0, 1.0], [1.0, 2.0]]
}
noise {
  env[g in contact] : gamma_white_noise(intensity = sigma_env[g])
}
let I_grp[g in contact] = sum(a in cohort where in_grp[a, g] == 1, I[a])
let N = S + I + R
transitions {
  inf[a in cohort, g in contact] : S[a] --> I[a]
    @ overdispersed(beta * S[a] * sum(h in contact, C[src = g, dst = h] * I_grp[h]) / N, noise = env[g])
    where in_grp[a, g] == 1
  recovery[a in cohort, g in contact] : I[a] --> R[a]
    @ (gamma + mu[g]) * I[a]
    where in_grp[a, g] == 1
}
init {
  S[a in cohort] = 500
  I[k00] = 10  I[k01] = 5  I[k02] = 3  I[k03] = 2
  R[a in cohort] = 0
}
observations {
  u5_rec {
    columns { time : time, n_rec : count }
    projected = incidence(recovery[k00, child]) + incidence(recovery[k01, child])
    n_rec ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
  }
}
simulate { from = 0 'days  to = 28 'days }
"#;

    let ir_lifted = compile_ir(&dir, "lifted_noise", lifted_src);
    let ir_explicit = compile_ir(&dir, "explicit_noise", explicit_src);
    let params = [
        "--param", "beta=0.3",
        "--param", "gamma=0.1",
        "--param", "sigma_env_child=0.05",
        "--param", "sigma_env_adult=0.08",
    ];

    let t_l = dir.join("lifted_cb.tsv");
    let t_e = dir.join("explicit_cb.tsv");
    let o_l = dir.join("lifted_obs_cb");
    let o_e = dir.join("explicit_obs_cb");
    run_sim(&store, &ir_lifted, "chain-binomial", &params, &t_l, Some(&o_l));
    run_sim(&store, &ir_explicit, "chain-binomial", &params, &t_e, Some(&o_e));

    assert_trajectories_match_ignoring_group_suffix(
        &std::fs::read_to_string(&t_l).unwrap(),
        &std::fs::read_to_string(&t_e).unwrap(),
        "fixed-seed chain-binomial shared-noise",
    );
    assert_eq!(
        non_comment_lines(&std::fs::read_to_string(o_l.join("u5_rec.tsv")).unwrap()),
        non_comment_lines(&std::fs::read_to_string(o_e.join("u5_rec.tsv")).unwrap()),
        "fixed-seed chain-binomial u5_rec observation stream differs between lifted and explicit"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mapped_hazards_and_flow_projections_match_explicit_across_three_backends() {
    let dir = tempdir("three_backends");
    let store = dir.join("store");

    let lifted_src = r#"
time_unit = 'days
dimensions {
  cohort  = [k00..k03]
  contact = [child, adult]
  report  = [u5, o5]
}
compartments { S, I, R }
stratify(by = cohort)
parameters {
  beta  : rate in [0.01, 2.0]
  gamma : rate in [0.01, 1.0]
}
tables {
  mixing[cohort]    : level(contact) = [child, child, adult, adult]
  reporting[cohort] : level(report)  = [u5, u5, o5, o5]
  mu[contact]       : rate 'per_year = [0.01, 0.05]
  C[src: contact, dst: contact] : real = [[2.0, 1.0], [1.0, 2.0]]
}
let I_grp[g in contact] = sum(a in cohort where mixing[a] == g, I[a])
let N = S + I + R
transitions {
  inf[a in cohort] : S[a] --> I[a]
    @ beta * S[a] * sum(g in contact, C[src = mixing[a], dst = g] * I_grp[g]) / N
  recovery[a in cohort] : I[a] --> R[a] @ (gamma + mu[mixing[a]]) * I[a]
}
init {
  S[a in cohort] = 500
  I[k00] = 10  I[k01] = 5  I[k02] = 3  I[k03] = 2
  R[a in cohort] = 0
}
observations {
  u5_rec {
    columns { time : time, n_rec : count }
    projected = sum(a in cohort where reporting[a] == u5, incidence(recovery[a]))
    n_rec ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
  }
}
simulate { from = 0 'days  to = 28 'days }
"#;

    let explicit_src = r#"
time_unit = 'days
dimensions {
  cohort  = [k00, k01, k02, k03]
  contact = [child, adult]
}
compartments { S, I, R }
stratify(by = cohort)
parameters {
  beta  : rate in [0.01, 2.0]
  gamma : rate in [0.01, 1.0]
}
tables {
  in_grp[cohort, contact] : positive = [[1, 0], [1, 0], [0, 1], [0, 1]]
  mu[contact]       : rate 'per_year = [0.01, 0.05]
  C[src: contact, dst: contact] : real = [[2.0, 1.0], [1.0, 2.0]]
}
let I_grp[g in contact] = sum(a in cohort where in_grp[a, g] == 1, I[a])
let N = S + I + R
transitions {
  inf[a in cohort, g in contact] : S[a] --> I[a]
    @ beta * S[a] * sum(h in contact, C[src = g, dst = h] * I_grp[h]) / N
    where in_grp[a, g] == 1
  recovery[a in cohort, g in contact] : I[a] --> R[a]
    @ (gamma + mu[g]) * I[a]
    where in_grp[a, g] == 1
}
init {
  S[a in cohort] = 500
  I[k00] = 10  I[k01] = 5  I[k02] = 3  I[k03] = 2
  R[a in cohort] = 0
}
observations {
  u5_rec {
    columns { time : time, n_rec : count }
    projected = incidence(recovery[k00, child]) + incidence(recovery[k01, child])
    n_rec ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
  }
}
simulate { from = 0 'days  to = 28 'days }
"#;

    let ir_lifted = compile_ir(&dir, "lifted_3b", lifted_src);
    let ir_explicit = compile_ir(&dir, "explicit_3b", explicit_src);
    let params = ["--param", "beta=0.3", "--param", "gamma=0.1"];

    for backend in ["ode", "gillespie", "chain-binomial"] {
        let t_l = dir.join(format!("lifted_{backend}.tsv"));
        let t_e = dir.join(format!("explicit_{backend}.tsv"));
        let o_l = dir.join(format!("lifted_obs_{backend}"));
        let o_e = dir.join(format!("explicit_obs_{backend}"));
        run_sim(&store, &ir_lifted, backend, &params, &t_l, Some(&o_l));
        run_sim(&store, &ir_explicit, backend, &params, &t_e, Some(&o_e));

        assert_trajectories_match_ignoring_group_suffix(
            &std::fs::read_to_string(&t_l).unwrap(),
            &std::fs::read_to_string(&t_e).unwrap(),
            &format!("{backend} mapped hazards"),
        );
        assert_eq!(
            non_comment_lines(&std::fs::read_to_string(o_l.join("u5_rec.tsv")).unwrap()),
            non_comment_lines(&std::fs::read_to_string(o_e.join("u5_rec.tsv")).unwrap()),
            "{backend} u5_rec observation stream differs between lifted and explicit"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn level_map_compiled_identity_and_provenance() {
    let dir = tempdir("level_identity");
    let store = dir.join("store");

    let csv = "place,district_of\nv3,d2\nv1,d1\nv2,d1\n";
    let tsv = "place\tdistrict_of\nv2\td1\nv3\td2\nv1\td1\n";
    std::fs::write(dir.join("places.csv"), csv).unwrap();
    std::fs::write(dir.join("places.tsv"), tsv).unwrap();

    let mk = |dist_rhs: &str, prov_rhs: &str| {
        format!(
            r#"
time_unit = 'days
dimensions {{
  place    = [v1, v2, v3]
  district = [d1, d2, d_unused]
  province = [north, south]
}}
compartments {{ S, I, R }}
stratify(by = place)
parameters {{
  coverage[province] : rate in [0.01, 1.0]
}}
tables {{
  district_of[place]    : level(district) = {dist_rhs}
  province_of[district] : level(province) = {prov_rhs}
}}
transitions {{
  vax[v in place] : S[v] --> R[v] @ coverage[province_of[district_of[v]]] * S[v]
}}
init {{ S[v in place] = 100  I[v in place] = 0  R[v in place] = 0 }}
simulate {{ from = 0 'days  to = 5 'days }}
"#
        )
    };

    let ir_inline = compile_ir(&dir, "inline", &mk("[d1, d1, d2]", "[north, south, north]"));
    let ir_csv = compile_ir(&dir, "csv", &mk("read(\"places.csv\")", "[north, south, north]"));
    let ir_tsv = compile_ir(&dir, "tsv", &mk("read(\"places.tsv\")", "[north, south, north]"));
    let ir_unused = compile_ir(&dir, "unused", &mk("[d1, d1, d2]", "[north, south, south]"));
    let ir_used = compile_ir(&dir, "used", &mk("[d1, d1, d2]", "[north, north, north]"));

    let model_hash_of = |ir: &Path| -> String {
        let raw = std::fs::read_to_string(ir).unwrap();
        let m = ir::from_str(&raw).expect("parse IR");
        ir::model_hash::model_ir_hash(&m).to_hex()
    };

    let h_inline = model_hash_of(&ir_inline);
    assert_eq!(h_inline, model_hash_of(&ir_csv), "shuffled CSV must preserve model_hash");
    assert_eq!(h_inline, model_hash_of(&ir_tsv), "shuffled TSV must preserve model_hash");
    assert_eq!(h_inline, model_hash_of(&ir_unused), "unused level cell edit must preserve model_hash");
    assert_ne!(h_inline, model_hash_of(&ir_used), "used level cell edit must change model_hash");

    // Verify run-store identity: inline and CSV share the exact same canonical
    // `model.digest` in `identity.json` (1 distinct model digest), while changing
    // a used level cell produces a second distinct `model.digest` and trajectory.
    let traj_inline = dir.join("traj_inline.tsv");
    let traj_csv = dir.join("traj_csv.tsv");
    let traj_used = dir.join("traj_used.tsv");
    let params = ["--param", "coverage_north=0.1", "--param", "coverage_south=0.2"];

    let collect_model_digests = |root: &Path| -> std::collections::BTreeSet<String> {
        fn walk(p: &Path, acc: &mut std::collections::BTreeSet<String>) {
            if let Ok(rd) = std::fs::read_dir(p) {
                for ent in rd.flatten() {
                    let path = ent.path();
                    if path.is_dir() {
                        walk(&path, acc);
                    } else if path.file_name().and_then(|s| s.to_str()) == Some("identity.json") {
                        let txt = std::fs::read_to_string(&path).unwrap();
                        let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
                        if let Some(d) = v["identity"]["model"]["digest"].as_str() {
                            acc.insert(d.to_string());
                        }
                    }
                }
            }
        }
        let mut s = std::collections::BTreeSet::new();
        walk(root, &mut s);
        s
    };

    run_sim(&store, &ir_inline, "ode", &params, &traj_inline, None);
    let d1 = collect_model_digests(&store);
    assert_eq!(d1.len(), 1, "first run must record 1 model digest");
    assert_eq!(
        d1.iter().next().unwrap().len(),
        64,
        "recorded store model digest must be 64-hex"
    );

    run_sim(&store, &ir_csv, "ode", &params, &traj_csv, None);
    let d2 = collect_model_digests(&store);
    assert_eq!(d2, d1, "equivalent CSV level table must record identical model digest");
    assert_eq!(
        std::fs::read_to_string(&traj_inline).unwrap(),
        std::fs::read_to_string(&traj_csv).unwrap(),
        "inline and CSV trajectories must be byte-identical"
    );

    run_sim(&store, &ir_used, "ode", &params, &traj_used, None);
    let d3 = collect_model_digests(&store);
    assert_eq!(d3.len(), 2, "changing a used level cell must record a second distinct model digest");
    assert_ne!(
        std::fs::read_to_string(&traj_inline).unwrap(),
        std::fs::read_to_string(&traj_used).unwrap(),
        "changing a used level cell must change the trajectory"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn alpha_renaming_named_vs_positional_and_arg_permutation_emit_identical_trajectories() {
    let dir = tempdir("alpha_named_perm");
    let store = dir.join("store");

    let base_src = r#"
time_unit = 'days
dimensions {
  place    = [p0, p1, p2]
  district = [d0, d1]
  region   = [north, south]
}
compartments { S, I, R }
stratify(by = place)
parameters {
  beta[region] : rate in [0.01, 2.0]
  gamma        : rate in [0.01, 1.0]
}
tables {
  dist_of[v: place]           : level(district) = [d0, d0, d1]
  reg_of[d: district]         : level(region)   = [north, south]
  C[src: region, dst: region] : real            = [[2.0, 0.5], [0.5, 1.5]]
}
let I_reg[g in region] = sum(v in place where reg_of[dist_of[v]] == g, I[v])
transitions {
  inf[v in place] : S[v] --> I[v]
    @ beta[reg_of[dist_of[v]]] * S[v] * sum(g in region, C[reg_of[dist_of[v]], g] * I_reg[g]) / (300 'count)
  rec[v in place] : I[v] --> R[v] @ gamma * I[v]
}
init { S[v in place] = 100  I[p0] = 6  I[p1] = 3  I[p2] = 2  R[v in place] = 0 }
observations {
  north_rec {
    columns { time : time, n : count }
    projected = sum(v in place where reg_of[dist_of[v]] == north, incidence(rec[v]))
    n ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
  }
}
simulate { from = 0 'days  to = 21 'days }
"#;

    let permuted_src = r#"
time_unit = 'days
dimensions {
  place    = [p0, p1, p2]
  district = [d0, d1]
  region   = [north, south]
}
compartments { S, I, R }
stratify(by = place)
parameters {
  beta[region] : rate in [0.01, 2.0]
  gamma        : rate in [0.01, 1.0]
}
tables {
  dist_of[v: place]           : level(district) = [d0, d0, d1]
  reg_of[d: district]         : level(region)   = [north, south]
  C[src: region, dst: region] : real            = [[2.0, 0.5], [0.5, 1.5]]
}
let I_reg[r in region] = sum(x in place where reg_of[d = dist_of[v = x]] == r, I[place = x])
transitions {
  inf[x in place] : S[place = x] --> I[place = x]
    @ beta[reg_of[d = dist_of[v = x]]] * S[place = x] * sum(r in region, C[dst = r, src = reg_of[d = dist_of[v = x]]] * I_reg[region = r]) / (300 'count)
  rec[x in place] : I[place = x] --> R[place = x] @ gamma * I[place = x]
}
init { S[x in place] = 100  I[place = p0] = 6  I[place = p1] = 3  I[place = p2] = 2  R[x in place] = 0 }
observations {
  north_rec {
    columns { time : time, n : count }
    projected = sum(x in place where reg_of[d = dist_of[v = x]] == north, incidence(rec[place = x]))
    n ~ poisson(rate = projected)
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
  }
}
simulate { from = 0 'days  to = 21 'days }
"#;

    let ir_base = compile_ir(&dir, "base", base_src);
    let ir_perm = compile_ir(&dir, "perm", permuted_src);
    let h_base = ir::model_hash::model_ir_hash(&ir::from_str(&std::fs::read_to_string(&ir_base).unwrap()).unwrap()).to_hex();
    let h_perm = ir::model_hash::model_ir_hash(&ir::from_str(&std::fs::read_to_string(&ir_perm).unwrap()).unwrap()).to_hex();
    assert_eq!(h_base, h_perm, "alpha-renamed/named/permuted model must have identical model_ir_hash");

    let params = ["--param", "beta_north=0.4", "--param", "beta_south=0.2", "--param", "gamma=0.1"];
    for backend in ["ode", "gillespie", "chain-binomial"] {
        let tb = dir.join(format!("base_{backend}.tsv"));
        let tp = dir.join(format!("perm_{backend}.tsv"));
        let ob = dir.join(format!("obs_base_{backend}"));
        let op = dir.join(format!("obs_perm_{backend}"));
        run_sim(&store, &ir_base, backend, &params, &tb, Some(&ob));
        run_sim(&store, &ir_perm, backend, &params, &tp, Some(&op));
        assert_eq!(
            std::fs::read_to_string(&tb).unwrap(),
            std::fs::read_to_string(&tp).unwrap(),
            "{backend} trajectory differs under alpha-renaming / named-arg permutation"
        );
        assert_eq!(
            non_comment_lines(&std::fs::read_to_string(ob.join("north_rec.tsv")).unwrap()),
            non_comment_lines(&std::fs::read_to_string(op.join("north_rec.tsv")).unwrap()),
            "{backend} observation stream differs under alpha-renaming / named-arg permutation"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
