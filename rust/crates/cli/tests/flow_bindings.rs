//! End-to-end CLI tests for stream-local accumulated flow bindings (IR 0.57):
//!
//! 1. Regularized `beta_binomial` with Form 1 (`projected = ...`): compiles via
//!    `camdlc`, runs `simulate --obs`, `simulate --projected-out` (writes
//!    `projected`), ODE `fit run` (L-BFGS), and `predict`.
//! 2. Form 2 (omitted `projected`, D2(a)): `simulate --projected-out` emits
//!    temporal columns plus one column per declared flow binding (`adults`,
//!    `preschool`), and ODE `fit run` produces the same optimal log-likelihood
//!    as Form 1.
//! 3. Indexed flow bindings (`let inc[a in age] = incidence(infect[a])`) with a
//!    weighted sum across strata: compiles, simulates, projects, and fits.
//! 4. Equivalence under `--allow-degenerate-rates`: `FlowRatio` and
//!    `FlowBindings` both fail loudly with `UndefinedFlowKernel` on `0/0` with
//!    `n > 0` even when `--allow-degenerate-rates` is set (never silently
//!    coercing `0/0` to `0.0` or classifying it as `Collapsed`).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn camdl_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let p = Path::new(&manifest).join("../../target/release/camdl");
    assert!(
        p.exists(),
        "release camdl binary missing: {} — build release bins first",
        p.display()
    );
    p
}

fn camdlc_bin() -> PathBuf {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let p = Path::new(&manifest).join("../../../ocaml/_build/default/bin/camdlc.exe");
    assert!(p.exists(), "camdlc.exe missing: {} — run `make build-ocaml`", p.display());
    p
}

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn tempdir(tag: &str) -> Tmp {
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir()
        .join(format!("camdl_flow_bindings_{tag}_{}_{ns}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

fn compile_dsl(dir: &Path, name: &str, src: &str) -> PathBuf {
    let dsl = dir.join(format!("{name}.camdl"));
    let ir = dir.join(format!("{name}.ir.json"));
    std::fs::write(&dsl, src).unwrap();
    let out = Command::new(camdlc_bin())
        .arg(&dsl)
        .arg("-o")
        .arg(&ir)
        .output()
        .expect("spawn camdlc");
    assert!(
        out.status.success(),
        "camdlc failed for {name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    ir
}

fn isolated_store() -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "camdl-store-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

fn run_camdl(args: &[&str]) -> Output {
    Command::new(camdl_bin())
        .env("CAMDL_STORE", isolated_store())
        .args(args)
        .env("CAMDL_NO_UPDATE_CHECK", "1")
        .output()
        .expect("spawn camdl")
}

fn assert_ok(out: &Output, ctx: &str) {
    assert!(
        out.status.success(),
        "{ctx} failed (status {:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn regularized_bb_dsl(omit_projected: bool) -> String {
    let obs_body = if omit_projected {
        r#"    let adults    = incidence(infect[adult])
    let preschool = incidence(infect[preschool])
    adult_cases ~ beta_binomial(
      n     = n_tested,
      alpha = ((adults + tau * p0) / (adults + preschool + tau)) * conc,
      beta  = (1 - (adults + tau * p0) / (adults + preschool + tau)) * conc
    )"#
    } else {
        r#"    let adults    = incidence(infect[adult])
    let preschool = incidence(infect[preschool])
    projected = (adults + tau * p0) / (adults + preschool + tau)
    adult_cases ~ beta_binomial(
      n     = n_tested,
      alpha = projected * conc,
      beta  = (1 - projected) * conc
    )"#
    };

    format!(
        r#"time_unit = 'days

compartments {{ S, I, R }}

dimensions {{
  age = [preschool, adult]
}}

stratify(by = age)

let N = sum(b in age, S[b] + I[b] + R[b])

parameters {{
  beta  : rate        in [0.05, 2.0]
  gamma : rate        in [0.05, 1.0]
  tau   : count       in [0.1, 100.0]
  p0    : probability in [0.05, 0.95]
  conc  : positive    in [1.0, 200.0]
}}

transitions {{
  infect[a in age]  : S[a] --> I[a] @ beta * S[a] * (I[preschool] + I[adult]) / N
  recover[a in age] : I[a] --> R[a] @ gamma * I[a]
}}

init {{
  S[preschool] = 995
  I[preschool] = 5
  R[preschool] = 0
  S[adult]     = 995
  I[adult]     = 5
  R[adult]     = 0
}}

simulate {{
  from = 0 'days
  to   = 28 'days
  dt   = 1 'days
}}

scenarios {{
  baseline {{
    set = {{
      beta  = 0.5
      gamma = 0.2
      tau   = 5.0
      p0    = 0.4
      conc  = 20.0
    }}
  }}
}}

observations {{
  age_share {{
    columns {{ time : time, adult_cases : count, n_tested : count }}
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
{obs_body}
  }}
}}
"#
    )
}

#[test]
fn regularized_beta_binomial_form1_and_form2_e2e() {
    let tmp = tempdir("reg_bb");
    let ir1 = compile_dsl(&tmp.0, "form1", &regularized_bb_dsl(false));
    let ir2 = compile_dsl(&tmp.0, "form2", &regularized_bb_dsl(true));

    // Check IR parses and has FlowBindings with expected projected Option.
    let m1 = ir::from_str(&std::fs::read_to_string(&ir1).unwrap()).unwrap();
    let m2 = ir::from_str(&std::fs::read_to_string(&ir2).unwrap()).unwrap();
    assert!(matches!(
        &m1.observations[0].projection,
        ir::observation::Projection::FlowBindings { bindings, projected: Some(_) }
        if bindings.len() == 2 && bindings[0].name == "adults" && bindings[1].name == "preschool"
    ));
    assert!(matches!(
        &m2.observations[0].projection,
        ir::observation::Projection::FlowBindings { bindings, projected: None }
        if bindings.len() == 2 && bindings[0].name == "adults" && bindings[1].name == "preschool"
    ));

    // Write observation data for weekly windows (t = 7, 14, 21, 28).
    let data_dir = tmp.0.join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    let data_tsv = data_dir.join("age_share.tsv");
    std::fs::write(
        &data_tsv,
        "time\tadult_cases\tn_tested\n7\t20\t40\n14\t22\t40\n21\t19\t40\n28\t21\t40\n",
    )
    .unwrap();

    // Write fit TOMLs for Form 1 and Form 2 (used for both --design-from and fit run).
    let fit_toml_1 = tmp.0.join("fit_f1.toml");
    let fit_toml_2 = tmp.0.join("fit_f2.toml");
    for (fit_toml, ir_path) in [(&fit_toml_1, &ir1), (&fit_toml_2, &ir2)] {
        std::fs::write(
            fit_toml,
            format!(
                r#"[model]
camdl = "{}"

[data.observations]
age_share = "{}"

[method]
algorithm = "nl-lbfgs"
backend = "ode"
chains = 1
max_evals = 40

[fixed]
gamma = 0.2
conc = 20.0

[estimate]
beta = {{ start = 0.5, bounds = [0.05, 2.0] }}
tau  = {{ start = 5.0, bounds = [0.1, 100.0] }}
p0   = {{ start = 0.4, bounds = [0.05, 0.95] }}
"#,
                ir_path.display(),
                data_tsv.display()
            ),
        )
        .unwrap();
    }

    let base_params = [
        "--param",
        "beta=0.5",
        "--param",
        "gamma=0.2",
        "--param",
        "tau=5.0",
        "--param",
        "p0=0.4",
        "--param",
        "conc=20.0",
    ];

    // 1. `simulate --projected-out` for Form 1 writes `projected` column.
    let proj1_dir = tmp.0.join("proj1");
    let mut args1 = vec![
        "simulate",
        ir1.to_str().unwrap(),
        "--backend",
        "ode",
        "--design-from",
        fit_toml_1.to_str().unwrap(),
        "--projected-out",
        proj1_dir.to_str().unwrap(),
    ];
    args1.extend_from_slice(&base_params);
    let out = run_camdl(&args1);
    assert_ok(&out, "simulate --projected-out form1");
    let proj1_tsv = std::fs::read_to_string(proj1_dir.join("age_share.tsv")).unwrap();
    let header1 = proj1_tsv.lines().next().unwrap();
    assert!(
        header1.split('\t').any(|c| c == "projected"),
        "Form 1 projected-out must include `projected` column, got header: {header1}"
    );

    // 2. `simulate --projected-out` for Form 2 (D2(a)) writes `<binding_name>` columns, no `projected`.
    let proj2_dir = tmp.0.join("proj2");
    let mut args2 = vec![
        "simulate",
        ir2.to_str().unwrap(),
        "--backend",
        "ode",
        "--design-from",
        fit_toml_2.to_str().unwrap(),
        "--projected-out",
        proj2_dir.to_str().unwrap(),
    ];
    args2.extend_from_slice(&base_params);
    let out = run_camdl(&args2);
    assert_ok(&out, "simulate --projected-out form2");
    let proj2_tsv = std::fs::read_to_string(proj2_dir.join("age_share.tsv")).unwrap();
    let header2 = proj2_tsv.lines().next().unwrap();
    let cols2: Vec<&str> = header2.split('\t').collect();
    assert!(
        !cols2.contains(&"projected")
            && cols2.contains(&"adults")
            && cols2.contains(&"preschool"),
        "Form 2 projected-out (D2(a)) must write `adults` and `preschool` columns (and no `projected`), got header: {header2}"
    );
    assert_eq!(proj2_tsv.lines().count(), 5, "header + 4 weekly rows");

    // 3. `simulate --obs-only-dir` succeeds on both Form 1 and Form 2.
    let obs1_dir = tmp.0.join("obs1");
    let mut oargs1 = vec![
        "simulate",
        ir1.to_str().unwrap(),
        "--seed",
        "7",
        "--design-from",
        fit_toml_1.to_str().unwrap(),
        "--obs-only-dir",
        obs1_dir.to_str().unwrap(),
    ];
    oargs1.extend_from_slice(&base_params);
    let out = run_camdl(&oargs1);
    assert_ok(&out, "simulate --obs-only-dir form1");
    let obs2_dir = tmp.0.join("obs2");
    let mut oargs2 = vec![
        "simulate",
        ir2.to_str().unwrap(),
        "--seed",
        "7",
        "--design-from",
        fit_toml_2.to_str().unwrap(),
        "--obs-only-dir",
        obs2_dir.to_str().unwrap(),
    ];
    oargs2.extend_from_slice(&base_params);
    let out = run_camdl(&oargs2);
    assert_ok(&out, "simulate --obs-only-dir form2");

    // 4. ODE L-BFGS fit on both Form 1 and Form 2 succeeds and reaches identical loglik.
    let mut best_lls = Vec::new();
    let store_dir = tmp.0.join("store");
    for (tag, fit_toml) in [("f1", &fit_toml_1), ("f2", &fit_toml_2)] {
        let manifest = tmp.0.join(format!("manifest_{tag}.json"));
        let out = run_camdl(&[
            "fit",
            "run",
            fit_toml.to_str().unwrap(),
            "--label",
            tag,
            "--store",
            store_dir.to_str().unwrap(),
            "--manifest",
            manifest.to_str().unwrap(),
        ]);
        assert_ok(&out, &format!("fit run {tag}"));
        let cat = run_camdl(&[
            "cat",
            "--store",
            store_dir.to_str().unwrap(),
            "--manifest",
            manifest.to_str().unwrap(),
            "chain_results",
        ]);
        assert_ok(&cat, &format!("cat chain_results {tag}"));
        let text = String::from_utf8_lossy(&cat.stdout);
        let header: Vec<&str> = text.lines().next().unwrap().split('\t').collect();
        let ll_idx = header.iter().position(|&c| c == "loglik").expect("loglik col");
        let row: Vec<&str> = text.lines().nth(1).unwrap().split('\t').collect();
        let ll: f64 = row[ll_idx].parse().unwrap();
        assert!(ll.is_finite(), "{tag} ODE fit loglik must be finite, got {ll}");
        best_lls.push(ll);
    }
    assert!(
        (best_lls[0] - best_lls[1]).abs() < 1e-6,
        "Form 1 and Form 2 ODE L-BFGS fits must reach the same loglik: {} vs {}",
        best_lls[0],
        best_lls[1]
    );

    // 5. `camdl predict` works on both Form 1 and Form 2 (both ODE `--condition none`
    //    on the stored fit run AND chain-binomial fixed-origin filtered forecast).
    let params_toml = tmp.0.join("params.toml");
    std::fs::write(
        &params_toml,
        "beta = 0.5\ngamma = 0.2\ntau = 5.0\np0 = 0.4\nconc = 20.0\n",
    )
    .unwrap();
    let data_arg = format!("age_share={}", data_tsv.display());
    for (tag, ir_path) in [("f1", &ir1), ("f2", &ir2)] {
        let pred_ode_dir = tmp.0.join(format!("pred_ode_{tag}"));
        let run_ref = format!("@{tag}");
        let out = run_camdl(&[
            "predict",
            &run_ref,
            "--condition",
            "none",
            "--store",
            store_dir.to_str().unwrap(),
            "--n-draws",
            "5",
            "--seed",
            "9",
            "--output",
            pred_ode_dir.to_str().unwrap(),
        ]);
        assert_ok(&out, &format!("predict ode {tag}"));
        let entries: Vec<_> = std::fs::read_dir(&pred_ode_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(!entries.is_empty(), "{tag} ODE predict output dir must be non-empty");

        let pred_pf_dir = tmp.0.join(format!("pred_pf_{tag}"));
        let out = run_camdl(&[
            "predict",
            ir_path.to_str().unwrap(),
            "--params",
            params_toml.to_str().unwrap(),
            "--data",
            &data_arg,
            "--design",
            &data_arg,
            "--design-provenance",
            "age_share=realised",
            "--origin",
            "14",
            "--horizon",
            "14",
            "--n-draws",
            "5",
            "--particles",
            "32",
            "--seed",
            "9",
            "--output",
            pred_pf_dir.to_str().unwrap(),
        ]);
        assert_ok(&out, &format!("predict chain-binomial {tag}"));
        let pf_entries: Vec<_> = std::fs::read_dir(&pred_pf_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(!pf_entries.is_empty(), "{tag} PF predict output dir must be non-empty");
    }
}

#[test]
fn indexed_flow_bindings_weighted_sum_e2e() {
    let tmp = tempdir("indexed_fb");
    let src = r#"time_unit = 'days

compartments { S, I, R }

dimensions {
  age = [young, old]
}

stratify(by = age)

let N = sum(b in age, S[b] + I[b] + R[b])

parameters {
  beta  : rate     in [0.05, 2.0]
  gamma : rate     in [0.05, 1.0]
  tau   : count    in [0.1, 100.0]
}

tables {
  w[age] : positive = [0.2, 0.8]
}

transitions {
  infect[a in age]  : S[a] --> I[a] @ beta * S[a] * (I[young] + I[old]) / N
  recover[a in age] : I[a] --> R[a] @ gamma * I[a]
}

init {
  S[young] = 995
  I[young] = 5
  R[young] = 0
  S[old]   = 995
  I[old]   = 5
  R[old]   = 0
}

simulate {
  from = 0 'days
  to   = 21 'days
  dt   = 1 'days
}

scenarios {
  baseline {
    set = {
      beta  = 0.5
      gamma = 0.2
      tau   = 2.0
    }
  }
}

observations {
  weighted_cases {
    columns { time : time, cases : count }
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
    let inc[a in age] = incidence(infect[a])
    projected = sum(a in age, w[a] * inc[a]) + tau
    cases ~ poisson(rate = projected)
  }
}
"#;
    let ir_path = compile_dsl(&tmp.0, "indexed", src);
    let data_dir = tmp.0.join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    let data_tsv = data_dir.join("weighted_cases.tsv");
    std::fs::write(&data_tsv, "time\tcases\n7\t15\n14\t35\n21\t50\n").unwrap();

    let fit_toml = tmp.0.join("fit.toml");
    std::fs::write(
        &fit_toml,
        format!(
            r#"[model]
camdl = "{}"

[data.observations]
weighted_cases = "{}"

[method]
algorithm = "nl-lbfgs"
backend = "ode"
chains = 1
max_evals = 30

[fixed]
gamma = 0.2
tau = 2.0

[estimate]
beta = {{ start = 0.5, bounds = [0.05, 2.0] }}
"#,
            ir_path.display(),
            data_tsv.display()
        ),
    )
    .unwrap();

    let proj_dir = tmp.0.join("proj");
    let out = run_camdl(&[
        "simulate",
        ir_path.to_str().unwrap(),
        "--backend",
        "ode",
        "--param",
        "beta=0.5",
        "--param",
        "gamma=0.2",
        "--param",
        "tau=2.0",
        "--design-from",
        fit_toml.to_str().unwrap(),
        "--projected-out",
        proj_dir.to_str().unwrap(),
    ]);
    assert_ok(&out, "indexed flow bindings simulate --projected-out");
    let proj_tsv = std::fs::read_to_string(proj_dir.join("weighted_cases.tsv")).unwrap();
    assert_eq!(proj_tsv.lines().count(), 4, "header + 3 rows");

    let store_dir = tmp.0.join("store");
    let out = run_camdl(&[
        "fit",
        "run",
        fit_toml.to_str().unwrap(),
        "--store",
        store_dir.to_str().unwrap(),
    ]);
    assert_ok(&out, "indexed flow bindings ODE fit");
}

#[test]
fn flow_ratio_and_flow_bindings_refuse_zero_denom_even_with_allow_degenerate_rates() {
    let tmp = tempdir("degen_equiv");
    let mk_dsl = |obs_block: &str| {
        format!(
            r#"time_unit = 'days
compartments {{ Dc, Df }}
parameters {{
  dummy : positive
}}
transitions {{
  comm : --> Dc @ deterministic(0.0)
  fac  : --> Df @ deterministic(0.0)
}}
init {{
  Dc = 0
  Df = 0
}}
simulate {{
  from = 0 'days
  to   = 7 'days
  dt   = 1 'days
}}
scenarios {{
  baseline {{
    set = {{
      dummy = 1.0
    }}
  }}
}}
observations {{
  frac {{
    columns {{ time : time, k : count, n : count }}
    covers = closing_at(time, 7 'days)
    emit_schedule = every 7 'days
{obs_block}
  }}
}}
"#
        )
    };

    let ir_ratio = compile_dsl(
        &tmp.0,
        "ratio",
        &mk_dsl(
            r#"    projected = incidence(comm) / (incidence(comm) + incidence(fac))
    k ~ binomial(n = n, p = projected)"#,
        ),
    );
    let ir_bindings = compile_dsl(
        &tmp.0,
        "bindings",
        &mk_dsl(
            r#"    let c = incidence(comm)
    let f = incidence(fac)
    projected = c / (c + f)
    k ~ binomial(n = n, p = projected)"#,
        ),
    );

    let data_dir = tmp.0.join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::write(data_dir.join("frac.tsv"), "time\tk\tn\n7\t2\t5\n").unwrap();

    for (tag, ir_path) in [("FlowRatio", &ir_ratio), ("FlowBindings", &ir_bindings)] {
        let out = run_camdl(&[
            "pfilter",
            ir_path.to_str().unwrap(),
            "--scenario",
            "baseline",
            "--data",
            data_dir.to_str().unwrap(),
            "--particles",
            "8",
            "--seed",
            "1",
            "--allow-degenerate-rates",
        ]);
        assert!(
            !out.status.success(),
            "{tag} with 0/0 and n>0 must fail pfilter even under --allow-degenerate-rates; stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.to_lowercase().contains("undefined")
                || stderr.to_lowercase().contains("denominator")
                || stderr.to_lowercase().contains("flow"),
            "{tag} pfilter failure must report undefined flow kernel, got stderr:\n{stderr}"
        );
    }
}
