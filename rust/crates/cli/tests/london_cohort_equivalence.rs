//! Self-contained London-shaped cohort equivalence regression fixtures:
//! 1. Unstaged 45-cohort child-only model (`[k00..k44]` + external adult
//!    compartments `SA, EA, IA, RA`) comparing the explicit 14-declaration
//!    (229-assignment) `events {}` + numeric `in_school` baseline against the
//!    lifted `advance(cohort)` + 5 explicit adult exits + `level(age_group)`
//!    table + `env[stage[c]]` shared noise model. Verifies nonzero `M[k44]` and
//!    `R[k44]` both reach `RA`, checks pre/post-promotion totals, ODE
//!    trajectories, and fixed-seed chain-binomial trajectories.
//! 2. Separate Erlang-staged cross-family check confirming that `advance(cohort)`
//!    preserves stage-by-stage occupancy within the stratified family while a
//!    cross-family `transfer(fraction = 1, from = I[k03], to = IA)` enters the
//!    first stage of `IA` (spec §9.4.1).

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
    let p = std::env::temp_dir().join(format!("camdl_london_fx_{}_{}_{}", tag, std::process::id(), ns));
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
    dt: &str,
    params: &[&str],
    traj: &Path,
) {
    let out = Command::new(camdl_bin())
        .env_remove("CLICOLOR_FORCE")
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .args([
            "simulate",
            ir.to_str().unwrap(),
            "--store",
            store_dir.to_str().unwrap(),
            "--backend",
            backend,
            "--dt",
            dt,
            "--seed",
            "777",
            "-o",
            traj.to_str().unwrap(),
        ])
        .args(params)
        .output()
        .expect("run simulate");
    assert!(
        out.status.success(),
        "simulate {backend} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn parse_tsv_map(text: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let mut lines = text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty());
    let hdr: Vec<String> = lines
        .next()
        .expect("tsv header")
        .split('\t')
        .map(str::to_string)
        .collect();
    let rows: Vec<Vec<String>> = lines
        .map(|l| l.split('\t').map(str::to_string).collect())
        .collect();
    (hdr, rows)
}

#[test]
fn unstaged_45_cohort_child_only_matches_explicit_including_m_and_r_to_ra() {
    let dir = tempdir("unstaged45");
    let store = dir.join("store");

    // 15 pre-school cohorts (k00..k14), 30 school-age cohorts (k15..k44)
    let in_school_vals = (0..45)
        .map(|i| if i < 15 { "0" } else { "1" })
        .collect::<Vec<_>>()
        .join(", ");
    let stage_vals = (0..45)
        .map(|i| if i < 15 { "pre" } else { "sch" })
        .collect::<Vec<_>>()
        .join(", ");

    let explicit_src = format!(
        r#"
time_unit = 'days
dimensions {{
  coh = [k00..k44]
}}
compartments {{ M, S, E, I, R, SA, EA, IA, RA }}
stratify(by = coh, only = [M, S, E, I, R])
parameters {{
  beta_sch : rate in [0.01, 2.0]
  beta_hom : rate in [0.01, 2.0]
  sigma    : rate in [0.01, 1.0]
  gamma    : rate in [0.01, 1.0]
  waning   : rate in [0.001, 0.1]
  sd_se    : positive in [0.0, 2.0]
}}
tables {{
  in_school[coh] : real = [{in_school_vals}]
  term_starts    : instant[] = [10 'days, 25 'days, 40 'days]
}}
let sigma_se = sd_se * sd_se * 1.0 'days
let I_pre = sum(c in coh where in_school[c] == 0, I[c])
let I_sch = sum(c in coh where in_school[c] == 1, I[c])
let N_all = sum(c in coh, M[c] + S[c] + E[c] + I[c] + R[c]) + SA + EA + IA + RA
noise {{
  env_pre : gamma_white_noise(intensity = sigma_se)
  env_sch : gamma_white_noise(intensity = sigma_se)
  env_adu : gamma_white_noise(intensity = sigma_se)
}}
transitions {{
  infection_pre[c in coh] : S[c] --> E[c] @ overdispersed(beta_hom * (I_pre + I_sch) / N_all * S[c], noise = env_pre) where in_school[c] == 0
  infection_sch[c in coh] : S[c] --> E[c] @ overdispersed((beta_sch * I_sch + beta_hom * (I_pre + I_sch)) / N_all * S[c], noise = env_sch) where in_school[c] == 1
  infection_adu           : SA   --> EA   @ overdispersed(beta_hom * (I_pre + I_sch + IA) / N_all * SA, noise = env_adu)
  latency[c in coh]   : E[c] --> I[c] @ sigma * E[c]
  latency_adu         : EA   --> IA   @ sigma * EA
  recovery[c in coh]  : I[c] --> R[c] @ gamma * I[c]
  recovery_adu        : IA   --> RA   @ gamma * IA
  birth               : --> M[k00] @ deterministic(50.0 'count / (1.0 'days))
  wane[c in coh]      : M[c] --> S[c] @ waning * M[c]
}}
events {{
  shift_M[(a, b) in consecutive(coh)] : {{ M[b] = M[a]  at = term_starts }}
  shift_S[(a, b) in consecutive(coh)] : {{ S[b] = S[a]  at = term_starts }}
  shift_E[(a, b) in consecutive(coh)] : {{ E[b] = E[a]  at = term_starts }}
  shift_I[(a, b) in consecutive(coh)] : {{ I[b] = I[a]  at = term_starts }}
  shift_R[(a, b) in consecutive(coh)] : {{ R[b] = R[a]  at = term_starts }}
  zero_M : {{ M[k00] = 0.0  at = term_starts }}
  zero_S : {{ S[k00] = 0.0  at = term_starts }}
  zero_E : {{ E[k00] = 0.0  at = term_starts }}
  zero_I : {{ I[k00] = 0.0  at = term_starts }}
  zero_R : {{ R[k00] = 0.0  at = term_starts }}
  leave_SA : {{ SA = SA + S[k44]          at = term_starts }}
  leave_EA : {{ EA = EA + E[k44]          at = term_starts }}
  leave_IA : {{ IA = IA + I[k44]          at = term_starts }}
  leave_RA : {{ RA = RA + R[k44] + M[k44] at = term_starts }}
}}
init {{
  # Nonzero M[k44] AND R[k44] together to verify both reach RA at promotion
  M[c in coh] = 25
  S[c in coh] = 200
  E[c in coh] = 4
  I[c in coh] = 3
  R[c in coh] = 150
  SA = 1000
  EA = 10
  IA = 5
  RA = 5000
}}
simulate {{ from = 0 'days  to = 45 'days }}
"#
    );

    let lifted_src = format!(
        r#"
time_unit = 'days
dimensions {{
  coh       = [k00..k44]
  age_group = [pre, sch]
}}
compartments {{ M, S, E, I, R, SA, EA, IA, RA }}
stratify(by = coh, only = [M, S, E, I, R])
parameters {{
  beta_sch : rate in [0.01, 2.0]
  beta_hom : rate in [0.01, 2.0]
  sigma    : rate in [0.01, 1.0]
  gamma    : rate in [0.01, 1.0]
  waning   : rate in [0.001, 0.1]
  sd_se    : positive in [0.0, 2.0]
}}
tables {{
  stage[coh]     : level(age_group) = [{stage_vals}]
  in_school[coh] : real             = [{in_school_vals}]
  term_starts    : instant[]        = [10 'days, 25 'days, 40 'days]
}}
let sigma_se = sd_se * sd_se * 1.0 'days
let I_pre = sum(c in coh where stage[c] == pre, I[c])
let I_sch = sum(c in coh where stage[c] == sch, I[c])
let N_all = sum(c in coh, M[c] + S[c] + E[c] + I[c] + R[c]) + SA + EA + IA + RA
noise {{
  env[g in age_group] : gamma_white_noise(intensity = sigma_se)
  env_adu             : gamma_white_noise(intensity = sigma_se)
}}
transitions {{
  infection[c in coh] : S[c] --> E[c] @ overdispersed((beta_sch * in_school[c] * I_sch + beta_hom * (I_pre + I_sch)) / N_all * S[c], noise = env[stage[c]])
  infection_adu       : SA   --> EA   @ overdispersed(beta_hom * (I_pre + I_sch + IA) / N_all * SA, noise = env_adu)
  latency[c in coh]   : E[c] --> I[c] @ sigma * E[c]
  latency_adu         : EA   --> IA   @ sigma * EA
  recovery[c in coh]  : I[c] --> R[c] @ gamma * I[c]
  recovery_adu        : IA   --> RA   @ gamma * IA
  birth               : --> M[k00] @ deterministic(50.0 'count / (1.0 'days))
  wane[c in coh]      : M[c] --> S[c] @ waning * M[c]
}}
events {{
  promote : advance(coh) at term_starts
  leave_S : transfer(fraction = 1, from = S[k44], to = SA) at term_starts
  leave_E : transfer(fraction = 1, from = E[k44], to = EA) at term_starts
  leave_I : transfer(fraction = 1, from = I[k44], to = IA) at term_starts
  leave_R : transfer(fraction = 1, from = R[k44], to = RA) at term_starts
  leave_M : transfer(fraction = 1, from = M[k44], to = RA) at term_starts
}}
init {{
  M[c in coh] = 25
  S[c in coh] = 200
  E[c in coh] = 4
  I[c in coh] = 3
  R[c in coh] = 150
  SA = 1000
  EA = 10
  IA = 5
  RA = 5000
}}
simulate {{ from = 0 'days  to = 45 'days }}
"#
    );

    let ir_exp = compile_ir(&dir, "explicit", &explicit_src);
    let ir_lift = compile_ir(&dir, "lifted", &lifted_src);

    // Lifted IR must be strictly smaller and have 6 interventions vs 229
    let exp_json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&ir_exp).unwrap()).unwrap();
    let lift_json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&ir_lift).unwrap()).unwrap();
    assert_eq!(exp_json["model"]["interventions"].as_array().unwrap().len(), 229);
    assert_eq!(lift_json["model"]["interventions"].as_array().unwrap().len(), 6);

    let params = [
        "--param", "beta_sch=0.6",
        "--param", "beta_hom=0.2",
        "--param", "sigma=0.125",
        "--param", "gamma=0.2",
        "--param", "waning=0.005",
        "--param", "sd_se=0.15",
    ];

    // 1. Fixed-seed chain-binomial with shared environmental noise (`env[stage[c]]`):
    //    verify all 229 compartments match AND both nonzero M[k44] and R[k44] reach RA!
    let cb_exp = dir.join("cb_exp.tsv");
    let cb_lift = dir.join("cb_lift.tsv");
    run_sim(&store, &ir_exp, "chain-binomial", "1", &params, &cb_exp);
    run_sim(&store, &ir_lift, "chain-binomial", "1", &params, &cb_lift);

    let (hce, rce) = parse_tsv_map(&std::fs::read_to_string(&cb_exp).unwrap());
    let (hcl, rcl) = parse_tsv_map(&std::fs::read_to_string(&cb_lift).unwrap());
    assert_eq!(rce.len(), rcl.len());

    let comp_cols: Vec<String> = hce
        .iter()
        .filter(|c| {
            c.starts_with("M_k")
                || c.starts_with("S_k")
                || c.starts_with("E_k")
                || c.starts_with("I_k")
                || c.starts_with("R_k")
                || matches!(c.as_str(), "SA" | "EA" | "IA" | "RA")
        })
        .cloned()
        .collect();
    assert_eq!(comp_cols.len(), 229);

    for (t_i, (row_e, row_l)) in rce.iter().zip(rcl.iter()).enumerate() {
        for c in &comp_cols {
            let ve: f64 = row_e[hce.iter().position(|x| x == c).unwrap()].parse().unwrap();
            let vl: f64 = row_l[hcl.iter().position(|x| x == c).unwrap()].parse().unwrap();
            assert_eq!(
                ve, vl,
                "fixed-seed chain-binomial mismatch at row {t_i} compartment {c}: exp={ve} lift={vl}"
            );
        }
    }

    // Explicitly verify that at t=10 promotion, BOTH nonzero M[k44] and R[k44] jumped into RA
    let idx_ra = hcl.iter().position(|x| x == "RA").unwrap();
    let idx_mk44 = hcl.iter().position(|x| x == "M_k44").unwrap();
    let idx_rk44 = hcl.iter().position(|x| x == "R_k44").unwrap();
    let ra_t9: f64 = rcl[9][idx_ra].parse().unwrap();
    let mk44_t9: f64 = rcl[9][idx_mk44].parse().unwrap();
    let rk44_t9: f64 = rcl[9][idx_rk44].parse().unwrap();
    let ra_t10: f64 = rcl[10][idx_ra].parse().unwrap();
    assert!(mk44_t9 > 15.0 && rk44_t9 > 140.0, "pre-promotion M[k44] and R[k44] must both be nonzero");
    assert!(
        ra_t10 - ra_t9 >= rk44_t9 + mk44_t9 - 5.0,
        "both M[k44] ({mk44_t9}) and R[k44] ({rk44_t9}) must reach RA at t=10; delta_RA={}",
        ra_t10 - ra_t9
    );

    // 2. Deterministic ODE comparison on the non-overdispersed twin (matching m5c_cohort_termly_c2.camdl)
    let explicit_det = explicit_src
        .replace("sd_se    : positive in [0.0, 2.0]\n", "")
        .replace("let sigma_se = sd_se * sd_se * 1.0 'days\n", "")
        .replace(
            "noise {\n  env_pre : gamma_white_noise(intensity = sigma_se)\n  env_sch : gamma_white_noise(intensity = sigma_se)\n  env_adu : gamma_white_noise(intensity = sigma_se)\n}\n",
            "",
        )
        .replace(
            "overdispersed(beta_hom * (I_pre + I_sch) / N_all * S[c], noise = env_pre)",
            "beta_hom * (I_pre + I_sch) / N_all * S[c]",
        )
        .replace(
            "overdispersed((beta_sch * I_sch + beta_hom * (I_pre + I_sch)) / N_all * S[c], noise = env_sch)",
            "(beta_sch * I_sch + beta_hom * (I_pre + I_sch)) / N_all * S[c]",
        )
        .replace(
            "overdispersed(beta_hom * (I_pre + I_sch + IA) / N_all * SA, noise = env_adu)",
            "beta_hom * (I_pre + I_sch + IA) / N_all * SA",
        );
    let lifted_det = lifted_src
        .replace("sd_se    : positive in [0.0, 2.0]\n", "")
        .replace("let sigma_se = sd_se * sd_se * 1.0 'days\n", "")
        .replace(
            "noise {\n  env[g in age_group] : gamma_white_noise(intensity = sigma_se)\n  env_adu             : gamma_white_noise(intensity = sigma_se)\n}\n",
            "",
        )
        .replace(
            "overdispersed((beta_sch * in_school[c] * I_sch + beta_hom * (I_pre + I_sch)) / N_all * S[c], noise = env[stage[c]])",
            "(beta_sch * in_school[c] * I_sch + beta_hom * (I_pre + I_sch)) / N_all * S[c]",
        )
        .replace(
            "overdispersed(beta_hom * (I_pre + I_sch + IA) / N_all * SA, noise = env_adu)",
            "beta_hom * (I_pre + I_sch + IA) / N_all * SA",
        );
    let ir_exp_det = compile_ir(&dir, "explicit_det", &explicit_det);
    let ir_lift_det = compile_ir(&dir, "lifted_det", &lifted_det);
    let det_params = [
        "--param", "beta_sch=0.6",
        "--param", "beta_hom=0.2",
        "--param", "sigma=0.125",
        "--param", "gamma=0.2",
        "--param", "waning=0.005",
    ];
    let ode_exp = dir.join("ode_exp.tsv");
    let ode_lift = dir.join("ode_lift.tsv");
    run_sim(&store, &ir_exp_det, "ode", "0.25", &det_params, &ode_exp);
    run_sim(&store, &ir_lift_det, "ode", "0.25", &det_params, &ode_lift);

    let (he, re) = parse_tsv_map(&std::fs::read_to_string(&ode_exp).unwrap());
    let (hl, rl) = parse_tsv_map(&std::fs::read_to_string(&ode_lift).unwrap());
    assert_eq!(re.len(), rl.len());

    let mut max_abs_ode = 0.0_f64;
    for (row_e, row_l) in re.iter().zip(rl.iter()) {
        for c in &comp_cols {
            let ve: f64 = row_e[he.iter().position(|x| x == c).unwrap()].parse().unwrap();
            let vl: f64 = row_l[hl.iter().position(|x| x == c).unwrap()].parse().unwrap();
            max_abs_ode = max_abs_ode.max((ve - vl).abs());
        }
    }
    assert!(
        max_abs_ode < 1e-6,
        "ODE 229-compartment trajectory diverged: max_abs={max_abs_ode}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn staged_cross_family_adult_transfer_enters_first_stage_while_advance_preserves_stages() {
    let dir = tempdir("staged_cross_family");
    let store = dir.join("store");

    let src = r#"
time_unit = 'days
dimensions {
  coh = [k00..k02]
}
compartments { S, I, R, IA, RA }
stratify(by = coh, only = [S, I, R])
tables {
  promo : instant[] = [2 'days]
}
transitions {
  rec[c in coh] : I[c] --> R[c] via erlang(stages = 3, mean = 1000000 'days)
  rec_a         : IA   --> RA   via erlang(stages = 3, mean = 1000000 'days)
}
events {
  promote : advance(coh) at promo
  leave_I : transfer(fraction = 1, from = I[k02], to = IA) at promo
}
init {
  S[c in coh] = 0
  # Put all I[k01] into stage 2 and all I[k02] into stage 3 so stage preservation
  # vs cross-family stage-1 entry are directly observable at t=2.
  stage(I[k00], 1) = 0  stage(I[k00], 2) = 0    stage(I[k00], 3) = 0
  stage(I[k01], 1) = 0  stage(I[k01], 2) = 100  stage(I[k01], 3) = 0
  stage(I[k02], 1) = 0  stage(I[k02], 2) = 0    stage(I[k02], 3) = 40
  R[c in coh] = 0
  stage(IA, 1) = 0  stage(IA, 2) = 0  stage(IA, 3) = 0
  RA = 0
}
simulate { from = 0 'days  to = 3 'days }
"#;

    let ir = compile_ir(&dir, "staged_boundary", src);
    let traj = dir.join("staged_ode.tsv");
    run_sim(&store, &ir, "ode", "1", &[], &traj);

    let (hdr, rows) = parse_tsv_map(&std::fs::read_to_string(&traj).unwrap());
    let get = |row: usize, col: &str| -> f64 {
        let idx = hdr
            .iter()
            .position(|x| x == col)
            .unwrap_or_else(|| panic!("missing column {col} in {hdr:?}"));
        rows[row][idx].parse().unwrap()
    };

    // Immediately after promotion at t=2:
    // 1. advance(coh) moved I[k01] stage-by-stage into I[k02] (GroupedTransfer):
    //    I_k02_s2 carries the ~100 from I_k01_s2, NOT stage 1!
    assert!(
        get(2, "I_k02_s2") > 95.0 && get(2, "I_k02_s1") < 1.0,
        "advance(coh) must preserve Erlang stage 2 from k01 to k02: s1={}, s2={}, s3={}",
        get(2, "I_k02_s1"),
        get(2, "I_k02_s2"),
        get(2, "I_k02_s3")
    );
    // 2. Cross-family transfer(from = I[k02], to = IA) sends I[k02] total (~40)
    //    into IA's FIRST stage (IA_s1), NOT IA_s3 (spec §9.4.1).
    assert!(
        get(2, "IA_s1") > 35.0 && get(2, "IA_s3") < 1.0,
        "cross-family transfer from I[k02] to IA must enter IA stage 1: s1={}, s2={}, s3={}",
        get(2, "IA_s1"),
        get(2, "IA_s2"),
        get(2, "IA_s3")
    );

    let _ = std::fs::remove_dir_all(&dir);
}
