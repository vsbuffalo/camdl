//! CLI end-to-end tests for correlated environmental noise:
//! - `camdl eval --noise [NAME]` (evaluated matrix, q=0 nominal label, invalid
//!   parameter refusal, external-table binding and exact column equality)
//! - `camdl fit run` PGAS Axis-3 CLI preflight refusal
//! - `camdl simulate --backend gillespie` / `--backend ode` capability refusal
//! - `camdl pfilter --save-paths` compatibility

use std::path::{Path, PathBuf};
use std::process::Command;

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

fn camdl_cmd(cwd: &Path) -> Command {
    let mut cmd = Command::new(camdl_bin());
    cmd.current_dir(cwd);
    cmd.env("CAMDL_STORE", cwd.join("camdl-store"));
    cmd.env_remove("CLICOLOR_FORCE");
    if std::env::var_os("CAMDLC").is_none() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let camdlc = Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe");
        if camdlc.exists() {
            cmd.env("CAMDLC", camdlc);
            cmd.env("CAMDL_SKIP_VERSION_CHECK", "1");
        }
    }
    cmd
}

fn golden_path(rel: &str) -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    Path::new(&manifest).join("../../../ocaml/golden").join(rel)
}

fn tempdir(tag: &str) -> PathBuf {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!(
        "camdl_correlated_noise_{}_{}_{}",
        tag,
        std::process::id(),
        ns
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn inspect_noise_via_camdl_cli_shows_structure_and_symbolic_correlations() {
    let tmp = tempdir("inspect_noise");
    let model = golden_path("sir_correlated_noise.camdl");

    let out = camdl_cmd(&tmp)
        .args(["inspect", model.to_str().unwrap(), "--noise", "--ascii"])
        .output()
        .expect("camdl inspect --noise");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "camdl inspect --noise failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("Noise process: env"), "stdout:\n{stdout}");
    assert!(stdout.contains("Output axes:   a: age (3 outputs)"), "stdout:\n{stdout}");
    assert!(stdout.contains("Component axis: s: shock (5 components)"), "stdout:\n{stdout}");
    assert!(stdout.contains("Implied correlation matrix (symbolic"), "stdout:\n{stdout}");
}

#[test]
fn eval_noise_prints_evaluated_matrix_and_q_zero_nominal_label() {
    let tmp = tempdir("eval_noise");
    let model = golden_path("sir_correlated_noise.camdl");

    // 1. Evaluated numeric matrix at q = 0.4, u = 0.3, r = 2/7 (~0.2857142857142857).
    let out = camdl_cmd(&tmp)
        .args([
            "eval",
            model.to_str().unwrap(),
            "--noise",
            "env",
            "--param",
            "beta=0.4",
            "--param",
            "sigma=0.2",
            "--param",
            "gamma=0.1",
            "--param",
            "S0=500",
            "--param",
            "I0=10",
            "--param",
            "q=0.4",
            "--param",
            "u=0.3",
            "--param",
            "r=0.2857142857142857",
        ])
        .output()
        .expect("camdl eval --noise");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "eval --noise failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("Noise process: env (evaluated)"), "stdout:\n{stdout}");
    assert!(stdout.contains("Marginal intensity: q = 0.4000"), "stdout:\n{stdout}");
    assert!(stdout.contains("Implied correlation matrix:"), "stdout:\n{stdout}");
    assert!(stdout.contains("0.5000"), "expected 0.5000 pre-school corr in:\n{stdout}");
    assert!(stdout.contains("0.3000"), "expected 0.3000 adult corr in:\n{stdout}");

    // 2. q = 0.0 prints explicit nominal variance-sharing label.
    let out_q0 = camdl_cmd(&tmp)
        .args([
            "eval",
            model.to_str().unwrap(),
            "--noise",
            "--param",
            "beta=0.4",
            "--param",
            "sigma=0.2",
            "--param",
            "gamma=0.1",
            "--param",
            "S0=500",
            "--param",
            "I0=10",
            "--param",
            "q=0.0",
            "--param",
            "u=0.3",
            "--param",
            "r=0.5",
        ])
        .output()
        .expect("camdl eval --noise q=0");
    let stdout_q0 = String::from_utf8_lossy(&out_q0.stdout);
    let stderr_q0 = String::from_utf8_lossy(&out_q0.stderr);
    assert!(out_q0.status.success(), "eval --noise q=0 failed:\n{stderr_q0}");
    assert!(
        stdout_q0.contains("Nominal variance-sharing matrix (q = 0: all multipliers are identically 1 and Pearson correlation is undefined)"),
        "expected q=0 label in:\n{stdout_q0}"
    );

    // 3. Invalid parameter (u = 1.5 -> out of [0, 1]) exits non-zero.
    let out_bad = camdl_cmd(&tmp)
        .args([
            "eval",
            model.to_str().unwrap(),
            "--noise",
            "env",
            "--param",
            "beta=0.4",
            "--param",
            "sigma=0.2",
            "--param",
            "gamma=0.1",
            "--param",
            "S0=500",
            "--param",
            "I0=10",
            "--param",
            "q=0.4",
            "--param",
            "u=1.5",
            "--param",
            "r=0.5",
        ])
        .output()
        .expect("camdl eval --noise invalid");
    assert!(!out_bad.status.success(), "invalid u=1.5 must exit non-zero");
}

#[test]
fn eval_noise_external_table_valid_and_exact_column_inequality_refused() {
    let tmp = tempdir("ext_table");
    let model = tmp.join("ext.camdl");
    std::fs::write(
        &model,
        r#"
time_unit = 'days
dimensions {
  age   = [c, a]
  shock = [all, c_only, a_only]
}
compartments { S, I, R }
stratify(by = age)
parameters {
  beta  : rate
  gamma : rate
  q     : positive dim T
}
tables {
  W[a: age, s: shock] : probability = external("alloc_w")
}
noise {
  env[age] : gamma_white_noise(intensity = q, fractions = W)
}
transitions {
  inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / (S + I + R), noise = env[a])
  rec[a in age] : I[a] --> R[a] @ gamma * I[a]
}
init { S[a in age] = 500  I[a in age] = 5 }
simulate { from = 0 'days  to = 10 'days }
"#,
    )
    .unwrap();

    // Valid TSV: exact equality 0.4 == 0.40 in column `all`.
    let good_tsv = tmp.join("good_w.tsv");
    std::fs::write(
        &good_tsv,
        "a\ts\tW\n\
         c\tall\t0.4\n\
         c\tc_only\t0.6\n\
         c\ta_only\t0.0\n\
         a\tall\t0.40\n\
         a\tc_only\t0.0\n\
         a\ta_only\t0.6\n",
    )
    .unwrap();
    let out_good = camdl_cmd(&tmp)
        .args([
            "eval",
            model.to_str().unwrap(),
            "--noise",
            "env",
            "--param",
            "beta=0.2",
            "--param",
            "gamma=0.1",
            "--param",
            "q=0.25",
            "--table",
            &format!("alloc_w={}", good_tsv.display()),
        ])
        .output()
        .expect("eval --noise valid external table");
    let stdout_good = String::from_utf8_lossy(&out_good.stdout);
    let stderr_good = String::from_utf8_lossy(&out_good.stderr);
    assert!(
        out_good.status.success(),
        "valid external table failed:\nstdout:\n{stdout_good}\nstderr:\n{stderr_good}"
    );
    assert!(stdout_good.contains("0.4000"), "expected 0.4000 corr in:\n{stdout_good}");

    // Bad TSV: 0.400000000000 vs 0.400000000001 -> exact inequality MUST fail!
    let bad_tsv = tmp.join("bad_w.tsv");
    std::fs::write(
        &bad_tsv,
        "a\ts\tW\n\
         c\tall\t0.400000000000\n\
         c\tc_only\t0.600000000000\n\
         c\ta_only\t0.0\n\
         a\tall\t0.400000000001\n\
         a\tc_only\t0.0\n\
         a\ta_only\t0.599999999999\n",
    )
    .unwrap();
    let out_bad = camdl_cmd(&tmp)
        .args([
            "eval",
            model.to_str().unwrap(),
            "--noise",
            "env",
            "--param",
            "beta=0.2",
            "--param",
            "gamma=0.1",
            "--param",
            "q=0.25",
            "--table",
            &format!("alloc_w={}", bad_tsv.display()),
        ])
        .output()
        .expect("eval --noise unequal external table");
    let stderr_bad = String::from_utf8_lossy(&out_bad.stderr);
    assert!(
        !out_bad.status.success(),
        "unequal column entries in external table must fail"
    );
    assert!(
        stderr_bad.contains("unequal non-zero fractions"),
        "expected exact-equality message, got:\n{stderr_bad}"
    );
}

#[test]
fn simulate_refuses_gillespie_and_ode_for_correlated_noise() {
    let tmp = tempdir("sim_refuse");
    let model = golden_path("sir_correlated_noise.camdl");

    for backend in ["gillespie", "ode"] {
        let out = camdl_cmd(&tmp)
            .args([
                "simulate",
                model.to_str().unwrap(),
                "--backend",
                backend,
                "--param",
                "q=0.4",
                "--param",
                "u=0.3",
                "--param",
                "r=0.5",
                "--param",
                "beta=0.4",
                "--param",
                "sigma=0.2",
                "--param",
                "gamma=0.1",
                "--param",
                "S0=500",
                "--param",
                "I0=10",
            ])
            .output()
            .expect("camdl simulate");
        assert!(
            !out.status.success(),
            "simulate --backend {backend} must refuse correlated noise model"
        );
    }
}

#[test]
fn fit_run_refuses_pgas_for_correlated_noise_at_cli_preflight() {
    let tmp = tempdir("pgas_refuse");
    let model = tmp.join("corr_obs.camdl");
    std::fs::write(
        &model,
        r#"
time_unit = 'days
dimensions {
  age   = [pre, school, adult]
  shock = [common, children, pre_only, school_only, adult_only]
}
compartments { S, I, R }
stratify(by = age)
parameters {
  beta  : rate
  gamma : rate
  q     : positive dim T
  u     : probability
  r     : probability
  rho   : probability
}
let v             = (1 - u) * r
let private_child = (1 - u) * (1 - r)
let private_adult = 1 - u
tables {
  W[a: age, s: shock] : probability = [
    [u, v, private_child,             0,             0],
    [u, v,             0, private_child,             0],
    [u, 0,             0,             0, private_adult]
  ]
}
noise {
  env[age] : gamma_white_noise(intensity = q, fractions = W)
}
let N = S + I + R
transitions {
  inf[a in age] : S[a] --> I[a] @ overdispersed(beta * S[a] * I / N, noise = env[a])
  rec[a in age] : I[a] --> R[a] @ gamma * I[a]
}
observations {
  cases {
    columns { time : time, cases : count }
    covers = closing_at(time, 7 'days)
    projected = sum(a in age, incidence(inf[a]))
    emit_schedule = every 7 'days
    cases ~ poisson(rate = rho * projected)
  }
}
init { S[a in age] = 500  I[a in age] = 5 }
simulate { from = 0 'days  to = 21 'days  dt = 1 'days }
"#,
    )
    .unwrap();

    let obs_path = tmp.join("cases.tsv");
    std::fs::write(
        &obs_path,
        "time\tcases\n\
         7\t5\n\
         14\t12\n\
         21\t20\n",
    )
    .unwrap();

    let fit_toml = tmp.join("fit.toml");
    std::fs::write(
        &fit_toml,
        format!(
            r#"
[model]
camdl = "{}"

[data]
file = "{}"

[fixed]
gamma = 0.1
rho = 0.5
q = 0.4
u = 0.3
r = 0.5

[estimate.beta]
start = 0.4
bounds = [0.05, 2.0]
prior = {{ uniform = {{}} }}

[method]
algorithm = "pgas"
backend = "chain_binomial"
chains = 1
particles = 16
sweeps = 5
burn_in = 1
"#,
            model.display(),
            obs_path.display()
        ),
    )
    .unwrap();

    let out = camdl_cmd(&tmp)
        .args(["fit", "run", fit_toml.to_str().unwrap()])
        .output()
        .expect("camdl fit run pgas");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success(),
        "PGAS must be refused for correlated noise:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let combined = format!("{stdout}\n{stderr}");
    assert!(
        combined.contains("PGAS does not support correlated joint environmental noise")
            && combined.contains("env")
            && combined.contains("pmmh"),
        "expected PGAS refusal naming process and suggesting pmmh/if2, got:\n{combined}"
    );
}
