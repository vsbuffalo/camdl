//! Regression tests for rolling-origin forecast invariants on multi-age,
//! multi-stream stochastic models with correlated `JointGamma` noise, calendar
//! anchors, step forcings, and scheduled structural events.
//!
//! Distinguishes exact byte-level equality (rolling checkpoints vs standalone
//! `--origin`, training-end vs rolling, future-observation isolation, target
//! grid invariance) from Monte Carlo distributional agreement (`simulate` vs
//! `predict --horizon` under distinct RNG streams).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn binary() -> PathBuf {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/release/camdl");
    assert!(bin.exists(), "release camdl binary missing: {} — run `make build-rust`", bin.display());
    bin
}

fn run(dir: &Path, store: &Path, args: &[&str]) -> std::process::Output {
    Command::new(binary())
        .env_remove("CLICOLOR_FORCE")
        .args(args)
        .current_dir(dir)
        .env("CAMDL_SKIP_VERSION_CHECK", "1")
        .env("CAMDL_STORE", store)
        .output()
        .expect("spawn camdl")
}

fn stderr(o: &std::process::Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn origin_subdir(roll_dir: &Path, orig_t: i64) -> PathBuf {
    let tsv = std::fs::read_to_string(roll_dir.join("origins.tsv")).expect("read origins.tsv");
    for line in tsv.lines().skip(1) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 4 && cols[0].parse::<f64>().ok().is_some_and(|v| (v - orig_t as f64).abs() < 1e-6) {
            let label = if !cols[1].is_empty() { cols[1] } else { cols[0] };
            let cand = roll_dir.join(format!("origin_{label}"));
            if cand.exists() {
                return cand;
            }
            let cand2 = roll_dir.join(format!("origin_{orig_t}"));
            if cand2.exists() {
                return cand2;
            }
            return PathBuf::from(cols[3]);
        }
    }
    panic!("origin {orig_t} not found in {}", roll_dir.join("origins.tsv").display());
}

fn read_tsv(path: &Path) -> (Vec<String>, Vec<Vec<String>>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut lines = text.lines();
    let header: Vec<String> = lines.next().expect("tsv header").split('\t').map(str::to_string).collect();
    let rows = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split('\t').map(str::to_string).collect())
        .collect();
    (header, rows)
}

fn col_idx(header: &[String], name: &str) -> usize {
    header.iter().position(|h| h == name).unwrap_or_else(|| panic!("missing column '{name}' in {header:?}"))
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let num: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let dx = xs.iter().map(|x| (x - mx).powi(2)).sum::<f64>().sqrt();
    let dy = ys.iter().map(|y| (y - my).powi(2)).sum::<f64>().sqrt();
    num / (dx * dy)
}

const MODEL_3AGE: &str = r#"
origin = date("1950-01-01")
time_unit = 'days

compartments { S, E, I, R }

dimensions {
  age   = [pre, sch, adu]
  shock = [common, p_pre, p_sch, p_adu]
}

stratify(by = age)

parameters {
  R0          : positive dim 1
  sigma       : rate
  gamma       : rate
  birth_rate  : rate
  mu_age_pre  : rate
  mu_age_sch  : rate
  mu_death    : rate
  amp         : probability
  iota        : rate
  q_env       : duration
  rho_common  : probability
  rho_rep     : probability
  psi_obs     : positive dim 1
  phi_age     : positive dim 1
  S0_pre      : count
  S0_sch      : count
  S0_adu      : count
  I0_pre      : count
  I0_sch      : count
  I0_adu      : count
  R0_pre      : count
  R0_sch      : count
  R0_adu      : count
}

let priv = 1 - rho_common
let beta_base = R0 * gamma
let N_tot = sum(a in age, S[a] + E[a] + I[a] + R[a])

tables {
  W[a: age, s: shock] : probability = [
    [rho_common, priv,    0,    0],
    [rho_common,    0, priv,    0],
    [rho_common,    0,    0, priv]
  ]
  C[a: age, b: age] : positive = [
    [1.2, 0.8, 0.2],
    [0.8, 2.2, 0.3],
    [0.2, 0.3, 0.5]
  ]
}

noise {
  env[age] : gamma_white_noise(intensity = q_env, fractions = W)
}

forcing {
  term_step : interpolated 'ratio {
    data      = "term_step.tsv"
    time_col  = "time"
    value_col = "value"
    method    = constant
  }
  seas : sinusoidal 'ratio {
    baseline  = 1.0
    amplitude = amp
    period    = 364 'days
    phase     = 0 'days
  }
}

transitions {
  births                :         --> S[pre] @ birth_rate * N_tot
  infection[a in age]   : S[a]    --> E[a]   @ overdispersed(S[a] * (beta_base * term_step * seas * sum(b in age, C[a, b] * I[b]) / N_tot + iota), noise = env[a])
  progression[a in age] : E[a]    --> I[a]   @ sigma * E[a]
  recovery[a in age]    : I[a]    --> R[a]   @ gamma * I[a]
  age_S_pre             : S[pre]  --> S[sch] @ mu_age_pre * S[pre]
  age_R_pre             : R[pre]  --> R[sch] @ mu_age_pre * R[pre]
  age_S_sch             : S[sch]  --> S[adu] @ mu_age_sch * S[sch]
  age_R_sch             : R[sch]  --> R[adu] @ mu_age_sch * R[sch]
  death_S[a in age]     : S[a]    -->        @ mu_death * S[a]
  death_R[a in age]     : R[a]    -->        @ mu_death * R[a]
}

events {
  school_intake_S : transfer(from = S[pre], to = S[sch], fraction = 0.05)
                    at [140 'days, 252 'days]
  school_intake_R : transfer(from = R[pre], to = R[sch], fraction = 0.05)
                    at [140 'days, 252 'days]
}

observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 7 'days)
    projected     = sum(a in age, incidence(recovery[a]))
    emit_schedule = every 7 'days
    cases         ~ normal(mean = rho_rep * projected, sd = sqrt(rho_rep * (1 - rho_rep) * projected * 1 'count + (psi_obs * rho_rep * projected)^2) + 1e-6 'count)
  }
  age_school {
    columns   { window_start : window_start, window_stop : window_stop, k_sch : count, n_stated : count }
    let c_sch = incidence(recovery[sch])
    let c_tot = sum(a in age, incidence(recovery[a]))
    k_sch     ~ beta_binomial(n = n_stated, mean = (c_sch + 0.5 'count) / (c_tot + 1.5 'count), concentration = phi_age)
  }
}

init {
  S[pre] = S0_pre
  S[sch] = S0_sch
  S[adu] = S0_adu
  E[pre] = 5
  E[sch] = 10
  E[adu] = 2
  I[pre] = I0_pre
  I[sch] = I0_sch
  I[adu] = I0_adu
  R[pre] = R0_pre
  R[sch] = R0_sch
  R[adu] = R0_adu
}

simulate {
  from = 0 'days
  to   = 336 'days
  dt   = 1 'days
}
"#;

const PARAMS_3AGE: &str = "\
R0 = 9.0
sigma = 0.125
gamma = 0.2
birth_rate = 0.00012
mu_age_pre = 0.00055
mu_age_sch = 0.00027
mu_death = 0.00012
amp = 0.22
iota = 0.000015
q_env = 0.025
rho_common = 0.7
rho_rep = 0.55
psi_obs = 0.12
phi_age = 30.0
S0_pre = 12000
S0_sch = 10000
S0_adu = 6000
I0_pre = 40
I0_sch = 80
I0_adu = 15
R0_pre = 8000
R0_sch = 40000
R0_adu = 124000
";

/// Exact byte-level invariants on a 3-age, 2-stream (weekly counts + 4-weekly
/// `FlowBindings` age share), correlated-`JointGamma`, calendar-anchored,
/// event-bearing SEIR model:
///
/// 1. Training-end default == `--origin T` == `--origins T` == batch `--origins`
///    at `T` (exact byte equality).
/// 2. Aligned later origins in a `--origins` batch == standalone `--origin`
///    (exact byte equality), including `--n-draws 4`, `--covariate ...=hold`,
///    and `camdl score --from-manifest` recompute verification.
/// 3. Weekly `cases` target grid (`t_start, t_stop, periods_ahead, lead`) is
///    invariant to forecasting 4-weekly `age_school` alongside it, and
///    straddling origins strictly before `max_origin` match standalone runs.
/// 4. Perturbing all observations strictly after an origin leaves earlier
///    origins byte-identical while updating later origins.
#[test]
fn rolling_vs_standalone_exact_invariants_multi_age_multi_stream() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    std::fs::write(dir.join("model.camdl"), MODEL_3AGE).unwrap();
    std::fs::write(dir.join("params.toml"), PARAMS_3AGE).unwrap();
    // Step forcing changes every 112 days (> 56-day horizon at some origins, <= at others).
    std::fs::write(dir.join("term_step.tsv"), "time\tvalue\n0\t1.0\n112\t1.08\n224\t0.94\n336\t1.0\n").unwrap();

    let mut cases_tmpl = String::from("time\tcases\n");
    for w in 1..=48 {
        cases_tmpl.push_str(&format!("{}\t10\n", w * 7));
    }
    std::fs::write(dir.join("cases_tmpl.tsv"), cases_tmpl).unwrap();

    let mut age_tmpl = String::from("window_start\twindow_stop\tk_sch\tn_stated\n");
    let mut age_design = String::from("window_start\twindow_stop\tn_stated\n");
    for k in 0..12 {
        let s = k * 28;
        let e = s + 28;
        age_tmpl.push_str(&format!("{s}\t{e}\t40\t80\n"));
        age_design.push_str(&format!("{s}\t{e}\t80\n"));
    }
    std::fs::write(dir.join("age_tmpl.tsv"), age_tmpl).unwrap();
    std::fs::write(dir.join("age_design.tsv"), age_design).unwrap();
    std::fs::write(
        dir.join("design_fit.toml"),
        "[model]\ncamdl = \"model.camdl\"\n[data.observations]\ncases = \"cases_tmpl.tsv\"\nage_school = \"age_tmpl.tsv\"\n[estimate]\n[fixed]\n",
    )
    .unwrap();

    // Generate synthetic 336-day 2-stream dataset from the model itself.
    let sim = run(
        dir,
        &dir.join("st_sim"),
        &[
            "simulate",
            "model.camdl",
            "--params",
            "params.toml",
            "--seed",
            "42",
            "--design-from",
            "design_fit.toml",
            "--obs-dir",
            "sim_obs",
        ],
    );
    assert!(sim.status.success(), "simulate failed:\n{}", stderr(&sim));

    let (ch, crows) = read_tsv(&dir.join("sim_obs/cases.tsv"));
    let (ti, ci) = (col_idx(&ch, "time"), col_idx(&ch, "cases"));
    let mut cases_tsv = String::from("time\tcases\n");
    let mut cases_pert = String::from("time\tcases\n");
    for r in &crows {
        let t: f64 = r[ti].parse().unwrap();
        let c: f64 = r[ci].parse().unwrap();
        cases_tsv.push_str(&format!("{}\t{}\n", r[ti], r[ci]));
        let cp = if t > 140.0 { (c * 10.0 + 500.0).round() as i64 } else { c.round() as i64 };
        cases_pert.push_str(&format!("{}\t{cp}\n", r[ti]));
    }
    std::fs::write(dir.join("cases.tsv"), cases_tsv).unwrap();
    std::fs::write(dir.join("cases_pert.tsv"), cases_pert).unwrap();

    let (ah, arows) = read_tsv(&dir.join("sim_obs/age_school.tsv"));
    let (wsi, wei, ki, ni) = (
        col_idx(&ah, "window_start"),
        col_idx(&ah, "window_stop"),
        col_idx(&ah, "k_sch"),
        col_idx(&ah, "n_stated"),
    );
    let mut age_tsv = String::from("window_start\twindow_stop\tk_sch\tn_stated\n");
    let mut age_pert = String::from("window_start\twindow_stop\tk_sch\tn_stated\n");
    for r in &arows {
        let we: f64 = r[wei].parse().unwrap();
        let k: i64 = r[ki].parse::<f64>().unwrap().round() as i64;
        let n: i64 = r[ni].parse::<f64>().unwrap().round() as i64;
        age_tsv.push_str(&format!("{}\t{}\t{k}\t{n}\n", r[wsi], r[wei]));
        let kp = if we > 140.0 { n - k } else { k };
        age_pert.push_str(&format!("{}\t{}\t{kp}\t{n}\n", r[wsi], r[wei]));
    }
    std::fs::write(dir.join("age_school.tsv"), age_tsv).unwrap();
    std::fs::write(dir.join("age_pert.tsv"), age_pert).unwrap();

    let needs_step = |orig: i64, horizon: i64| [112, 224, 336].iter().any(|&s| orig < s && s <= orig + horizon);

    // Horizon 56 days; origins 112 (training end), 140 (at event t=140), 168 (crosses step t=224).
    let base = vec![
        "predict",
        "model.camdl",
        "--params",
        "params.toml",
        "--data",
        "cases=cases.tsv",
        "--data",
        "age_school=age_school.tsv",
        "--design",
        "age_school=age_design.tsv",
        "--design-provenance",
        "age_school=realised",
        "--holdout-after",
        "112",
        "--horizon",
        "56 days",
        "--particles",
        "80",
        "--seed",
        "11",
    ];
    fn with_cov<'a>(base: &[&'a str], needs: bool, extra: &[&'a str]) -> Vec<&'a str> {
        let mut a = base.to_vec();
        if needs {
            a.extend_from_slice(&["--covariate", "term_step=realised"]);
        }
        a.extend_from_slice(extra);
        a
    }

    // Invariant 1: training-end default == --origin 112 == --origins 112 == batch origin 112.
    let st_roll = dir.join("st_roll");
    let st_sing = dir.join("st_sing");
    let o_def = run(dir, &st_sing, &with_cov(&base, needs_step(112, 56), &["-o", "te_def"]));
    assert!(o_def.status.success(), "te_def failed:\n{}", stderr(&o_def));
    let o_112 = run(dir, &st_sing, &with_cov(&base, needs_step(112, 56), &["--origin", "112", "-o", "sing_112"]));
    assert!(o_112.status.success(), "sing_112 failed:\n{}", stderr(&o_112));
    let o_r112 = run(dir, &st_roll, &with_cov(&base, needs_step(112, 56), &["--origins", "112", "-o", "r_112"]));
    assert!(o_r112.status.success(), "r_112 failed:\n{}", stderr(&o_r112));

    let mut batch_args = base.clone();
    batch_args.extend_from_slice(&[
        "--covariate",
        "term_step=realised",
        "--origins",
        "112,140,168",
        "--manifest",
        "m_batch.json",
        "-o",
        "r_batch",
    ]);
    let o_batch = run(dir, &st_roll, &batch_args);
    assert!(o_batch.status.success(), "r_batch failed:\n{}", stderr(&o_batch));

    for orig in [140, 168] {
        let out_name = format!("sing_{orig}");
        let orig_s = orig.to_string();
        let res = run(dir, &st_sing, &with_cov(&base, needs_step(orig, 56), &["--origin", &orig_s, "-o", &out_name]));
        assert!(res.status.success(), "sing_{orig} failed:\n{}", stderr(&res));
    }

    for fname in ["forecast/cases.tsv", "forecast/age_school.tsv", "forecast-samples.tsv"] {
        let b_def = std::fs::read(dir.join("te_def").join(fname)).unwrap();
        let b_s112 = std::fs::read(dir.join("sing_112").join(fname)).unwrap();
        let b_r112 = std::fs::read(origin_subdir(&dir.join("r_112"), 112).join(fname)).unwrap();
        let b_b112 = std::fs::read(origin_subdir(&dir.join("r_batch"), 112).join(fname)).unwrap();
        assert_eq!(b_def, b_s112, "training-end default != --origin 112 for {fname}");
        assert_eq!(b_def, b_r112, "training-end default != --origins 112 for {fname}");
        assert_eq!(b_def, b_b112, "training-end default != batch origin 112 for {fname}");
        for orig in [140, 168] {
            let b_s = std::fs::read(dir.join(format!("sing_{orig}")).join(fname)).unwrap();
            let b_r = std::fs::read(origin_subdir(&dir.join("r_batch"), orig).join(fname)).unwrap();
            assert_eq!(b_s, b_r, "standalone != batch rolling at origin {orig} for {fname}");
        }
    }

    // Score verifies byte-identical recompute from t_start across all 3 origins.
    let sc = run(
        dir,
        &st_roll,
        &[
            "score",
            "--from-manifest",
            "m_batch.json",
            "--data",
            "cases=cases.tsv",
            "--data",
            "age_school=age_school.tsv",
            "-o",
            "batch_scores",
        ],
    );
    assert!(sc.status.success(), "score --from-manifest failed:\n{}", stderr(&sc));

    // Invariant 2 (n_draws > 1 fan-out) & Invariant 4 (covariate hold): exact equality.
    let mut hold_batch = base.clone();
    hold_batch.extend_from_slice(&[
        "--covariate",
        "term_step=hold",
        "--n-draws",
        "3",
        "--origins",
        "140,168",
        "-o",
        "r_hold",
    ]);
    let o_hb = run(dir, &dir.join("st_hb"), &hold_batch);
    assert!(o_hb.status.success(), "r_hold failed:\n{}", stderr(&o_hb));
    let mut hold_168 = base.clone();
    hold_168.extend_from_slice(&[
        "--covariate",
        "term_step=hold",
        "--n-draws",
        "3",
        "--origin",
        "168",
        "-o",
        "s_hold_168",
    ]);
    let o_hs = run(dir, &dir.join("st_hs"), &hold_168);
    assert!(o_hs.status.success(), "s_hold_168 failed:\n{}", stderr(&o_hs));
    for fname in ["forecast/cases.tsv", "forecast/age_school.tsv", "forecast-samples.tsv"] {
        assert_eq!(
            std::fs::read(origin_subdir(&dir.join("r_hold"), 168).join(fname)).unwrap(),
            std::fs::read(dir.join("s_hold_168").join(fname)).unwrap(),
            "hold + n_draws=3 rolling != standalone at origin 168 for {fname}"
        );
    }

    // Invariant 5: weekly `cases` target grid identical with vs without age_school forecast,
    // and straddling origin 126 (< max_origin 168) matches standalone bit-for-bit.
    let mut mid_batch = base.clone();
    mid_batch.extend_from_slice(&[
        "--covariate",
        "term_step=realised",
        "--origins",
        "126,168",
        "-o",
        "r_mid",
    ]);
    let o_mid = run(dir, &dir.join("st_mid_r"), &mid_batch);
    assert!(o_mid.status.success(), "r_mid failed:\n{}", stderr(&o_mid));
    let o_mid_s = run(dir, &dir.join("st_mid_s"), &with_cov(&base, needs_step(126, 56), &["--origin", "126", "-o", "s_mid_126"]));
    assert!(o_mid_s.status.success(), "s_mid_126 failed:\n{}", stderr(&o_mid_s));
    for fname in ["forecast/cases.tsv", "forecast/age_school.tsv", "forecast-samples.tsv"] {
        assert_eq!(
            std::fs::read(origin_subdir(&dir.join("r_mid"), 126).join(fname)).unwrap(),
            std::fs::read(dir.join("s_mid_126").join(fname)).unwrap(),
            "straddling origin 126 (< max_origin) differed from standalone for {fname}"
        );
    }
    let o_cases_only = run(
        dir,
        &dir.join("st_co"),
        &[
            "predict",
            "model.camdl",
            "--params",
            "params.toml",
            "--data",
            "cases=cases.tsv",
            "--data",
            "age_school=age_school.tsv",
            "--stream",
            "cases",
            "--holdout-after",
            "112",
            "--horizon",
            "56 days",
            "--particles",
            "80",
            "--seed",
            "11",
            "--covariate",
            "term_step=realised",
            "--origins",
            "126,168",
            "-o",
            "r_cases_only",
        ],
    );
    assert!(o_cases_only.status.success(), "r_cases_only failed:\n{}", stderr(&o_cases_only));
    for orig in [126, 168] {
        let (h1, r1) = read_tsv(&origin_subdir(&dir.join("r_mid"), orig).join("forecast/cases.tsv"));
        let (h2, r2) = read_tsv(&origin_subdir(&dir.join("r_cases_only"), orig).join("forecast/cases.tsv"));
        let grid = |h: &[String], rows: &[Vec<String>]| -> Vec<[String; 4]> {
            let (a, b, c, d) = (
                col_idx(h, "t_start"),
                col_idx(h, "t_stop"),
                col_idx(h, "periods_ahead"),
                col_idx(h, "lead"),
            );
            rows.iter().map(|r| [r[a].clone(), r[b].clone(), r[c].clone(), r[d].clone()]).collect()
        };
        assert_eq!(grid(&h1, &r1), grid(&h2, &r2), "cases target grid changed at origin {orig}");
    }

    // Invariant 6: perturbing all observations strictly after t = 140 leaves
    // origins 112 and 140 byte-identical, while origin 168 updates.
    let o_pert = run(
        dir,
        &dir.join("st_pert"),
        &[
            "predict",
            "model.camdl",
            "--params",
            "params.toml",
            "--data",
            "cases=cases_pert.tsv",
            "--data",
            "age_school=age_pert.tsv",
            "--design",
            "age_school=age_design.tsv",
            "--design-provenance",
            "age_school=realised",
            "--covariate",
            "term_step=realised",
            "--holdout-after",
            "112",
            "--horizon",
            "56 days",
            "--particles",
            "80",
            "--seed",
            "11",
            "--origins",
            "112,140,168",
            "-o",
            "r_pert",
        ],
    );
    assert!(o_pert.status.success(), "r_pert failed:\n{}", stderr(&o_pert));
    for orig in [112, 140] {
        for fname in ["forecast/cases.tsv", "forecast/age_school.tsv", "forecast-samples.tsv"] {
            assert_eq!(
                std::fs::read(origin_subdir(&dir.join("r_batch"), orig).join(fname)).unwrap(),
                std::fs::read(origin_subdir(&dir.join("r_pert"), orig).join(fname)).unwrap(),
                "future observation leakage at origin {orig} in {fname}"
            );
        }
    }
    assert_ne!(
        std::fs::read(origin_subdir(&dir.join("r_batch"), 168).join("forecast/cases.tsv")).unwrap(),
        std::fs::read(origin_subdir(&dir.join("r_pert"), 168).join("forecast/cases.tsv")).unwrap(),
        "origin 168 failed to assimilate perturbed observations in (140, 168]"
    );
}

/// Monte Carlo distributional invariant (Invariant 4): correlated `JointGamma`
/// transmission noise during `camdl predict --horizon` reproduces both the
/// marginal scale and cross-age correlation of `camdl simulate`.
#[test]
fn joint_gamma_cross_age_correlation_matches_simulate_mc() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();

    let model = r#"
time_unit = 'days
compartments { S, I, R }
dimensions {
  age   = [pre, sch]
  shock = [common, p_pre, p_sch]
}
stratify(by = age)
parameters {
  beta       : rate
  gamma      : rate
  q_env      : duration
  rho_common : probability
}
let priv = 1 - rho_common
tables {
  W[a: age, s: shock] : probability = [
    [rho_common, priv, 0],
    [rho_common, 0, priv]
  ]
}
noise {
  env[age] : gamma_white_noise(intensity = q_env, fractions = W)
}
transitions {
  infection[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I[a] / (S[a] + I[a] + R[a]), noise = env[a])
  recovery[a in age]  : I[a] --> R[a] @ gamma * I[a]
}
observations {
  inc_pre {
    columns { time : time, y : count }
    covers = closing_at(time, 7 'days)
    projected = incidence(infection[pre])
    emit_schedule = every 7 'days
    y ~ normal(mean = projected, sd = 500 'count)
  }
  inc_sch {
    columns { time : time, y : count }
    covers = closing_at(time, 7 'days)
    projected = incidence(infection[sch])
    emit_schedule = every 7 'days
    y ~ normal(mean = projected, sd = 500 'count)
  }
}
init {
  S[pre] = 50000
  S[sch] = 50000
  I[pre] = 200
  I[sch] = 200
}
simulate {
  from = 0 'days
  to   = 35 'days
  dt   = 1 'days
}
"#;
    std::fs::write(dir.join("jg.camdl"), model).unwrap();

    for (tag, rho) in [("indep", 0.0_f64), ("corr", 0.85_f64)] {
        let pfile = format!("p_{tag}.toml");
        std::fs::write(
            dir.join(&pfile),
            format!("beta = 0.25\ngamma = 0.1\nq_env = 0.5\nrho_common = {rho}\n"),
        )
        .unwrap();

        let sim_dir = format!("sim_{tag}");
        let sim = run(
            dir,
            &dir.join(format!("st_sim_{tag}")),
            &["simulate", "jg.camdl", "--params", &pfile, "--seeds", "1:300", "--obs-dir", &sim_dir],
        );
        assert!(sim.status.success(), "simulate {tag} failed:\n{}", stderr(&sim));

        let (ph, prows) = read_tsv(&dir.join(&sim_dir).join("inc_pre.tsv"));
        let (sh, srows) = read_tsv(&dir.join(&sim_dir).join("inc_sch.tsv"));
        let (pti, pyi) = (col_idx(&ph, "time"), col_idx(&ph, "y"));
        let (sti, syi) = (col_idx(&sh, "time"), col_idx(&sh, "y"));

        let mut pre_7 = Vec::new();
        let mut pre_s = Vec::new();
        let mut sch_s = Vec::new();
        for r in &prows {
            let t: f64 = r[pti].parse().unwrap();
            let y: f64 = r[pyi].parse().unwrap();
            if (t - 7.0).abs() < 1e-6 {
                pre_7.push(y);
            } else if (t - 28.0).abs() < 1e-6 {
                pre_s.push(y);
            }
        }
        for r in &srows {
            let t: f64 = r[sti].parse().unwrap();
            if (t - 28.0).abs() < 1e-6 {
                sch_s.push(r[syi].parse::<f64>().unwrap());
            }
        }
        let y7 = (pre_7.iter().sum::<f64>() / pre_7.len() as f64).round() as i64;
        std::fs::write(dir.join("inc_pre.tsv"), format!("time\ty\n7\t{y7}\n14\t1000\n21\t2000\n28\t5000\n")).unwrap();
        std::fs::write(dir.join("inc_sch.tsv"), format!("time\ty\n7\t{y7}\n14\t1000\n21\t2000\n28\t5000\n")).unwrap();

        let pred_dir = format!("pred_{tag}");
        let pred = run(
            dir,
            &dir.join(format!("st_pred_{tag}")),
            &[
                "predict",
                "jg.camdl",
                "--params",
                &pfile,
                "--data",
                "inc_pre=inc_pre.tsv",
                "--data",
                "inc_sch=inc_sch.tsv",
                "--origin",
                "7",
                "--horizon",
                "21 days",
                "--n-draws",
                "60",
                "--particles",
                "40",
                "--seed",
                "9",
                "-o",
                &pred_dir,
            ],
        );
        assert!(pred.status.success(), "predict {tag} failed:\n{}", stderr(&pred));

        let (fh, frows) = read_tsv(&dir.join(&pred_dir).join("forecast-samples.tsv"));
        let (smi, sti_f, tsi, vi) = (
            col_idx(&fh, "sample"),
            col_idx(&fh, "stream"),
            col_idx(&fh, "t_stop"),
            col_idx(&fh, "value"),
        );
        let mut by_sample: BTreeMap<String, (Option<f64>, Option<f64>)> = BTreeMap::new();
        for r in &frows {
            if (r[tsi].parse::<f64>().unwrap() - 28.0).abs() < 1e-6 {
                let entry = by_sample.entry(r[smi].clone()).or_insert((None, None));
                let v: f64 = r[vi].parse().unwrap();
                match r[sti_f].as_str() {
                    "inc_pre" => entry.0 = Some(v),
                    "inc_sch" => entry.1 = Some(v),
                    _ => {}
                }
            }
        }
        let mut pre_p = Vec::new();
        let mut sch_p = Vec::new();
        for (a, b) in by_sample.values() {
            pre_p.push(a.unwrap());
            sch_p.push(b.unwrap());
        }

        let corr_sim = pearson(&pre_s, &sch_s);
        let corr_pred = pearson(&pre_p, &sch_p);
        let mean_sim = pre_s.iter().sum::<f64>() / pre_s.len() as f64;
        let mean_pred = pre_p.iter().sum::<f64>() / pre_p.len() as f64;
        assert!(
            ((mean_pred - mean_sim) / mean_sim).abs() < 0.25,
            "{tag}: predict mean {mean_pred:.1} departed from simulate mean {mean_sim:.1}"
        );
        if rho == 0.0 {
            assert!(corr_sim.abs() < 0.20, "simulate indep corr={corr_sim:.3}");
            assert!(corr_pred.abs() < 0.25, "predict indep corr={corr_pred:.3}");
        } else {
            assert!(corr_sim > 0.55, "simulate corr={corr_sim:.3}");
            assert!(corr_pred > 0.55, "predict corr={corr_pred:.3}");
            assert!((corr_pred - corr_sim).abs() < 0.20, "corr mismatch: sim={corr_sim:.3} pred={corr_pred:.3}");
        }
    }
}
