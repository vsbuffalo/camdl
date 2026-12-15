//! Statistical oracle tests for reparameterized PMMH/MH (§8 tests #1, #2, #5, #6).
//!
//! 1. Exact exponential prior oracle (`s ~ Gamma(2, 1)`, `f ~ Uniform(0, 1)`).
//! 2. Boxed exponential prior oracle (`(0.5, 3.0)` exact out-of-box rejection,
//!    exact truncated mean 1.2764, zero out-of-box draws, positive rejection count).
//! 3. Poisson posterior oracle (`counts = [3, 5, 6]`, `mean(x) = mean(y) = 2`,
//!    `Cov(x, y) = -7/6`).
//! 4. Exact resume matches plan fingerprint, refuses changed plan, and allows
//!    canonical warm start under another plan.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use sim::inference::parameter_plan::{ParameterPlan, PlanCapabilities};
use sim::inference::pmmh::{run_pmmh, PMMHConfig};
use sim::inference::prior::Prior;
use sim::inference::types::{EstimatedParam, Transform};

fn camdlc_bin() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repo root");
    let local = repo_root.join("ocaml/_build/default/bin/camdlc.exe");
    assert!(
        local.exists(),
        "OCaml compiler binary missing at {} — run `make build-ocaml`",
        local.display()
    );
    local
}

fn compile_two_exp_model(boxed: bool) -> ir::Model {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let bounds = if boxed { " in [0.5, 3.0]" } else { "" };
    let src = format!(
        r#"
time_unit = 'days
compartments {{ S, E, I, R }}
parameters {{
  d_E : duration{bounds} ~ exponential(rate = 1.0)
  d_I : duration{bounds} ~ exponential(rate = 1.0)
  N0  : count
}}
reparameterizations {{
  total_and_share {{
    replaces = [d_E, d_I]
    coordinates {{
      total : duration
      share : probability
    }}
    to_model {{
      d_E = total * share
      d_I = total * (1 - share)
    }}
    from_model {{
      total = d_E + d_I
      share = d_E / (d_E + d_I)
    }}
  }}
  generation_time {{
    replaces = [d_E, d_I]
    coordinates {{
      G : duration
      f : probability
    }}
    to_model {{
      d_E = G * f
      d_I = G * (1 - f) / 0.625
    }}
    from_model {{
      G = d_E + 0.625 * d_I
      f = d_E / G
    }}
  }}
}}
transitions {{
  inf : S --> E @ (2.0 / d_I) * S * I / N0
  pro : E --> I @ E / d_E
  rec : I --> R @ I / d_I
}}
init {{ S = N0 - 1  E = 0  I = 1  R = 0 }}
simulate {{ from = 0 'days  to = 10 'days }}
"#
    );
    let path = std::env::temp_dir().join(format!(
        "camdl_pmmh_oracle_{}_{n}.camdl",
        std::process::id()
    ));
    std::fs::write(&path, src).expect("write model");
    let out = Command::new(camdlc_bin()).arg(&path).output().expect("camdlc");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "camdlc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    ir::from_str(&String::from_utf8(out.stdout).unwrap()).unwrap()
}

fn build_est(model: &ir::Model, boxed: bool) -> (Vec<EstimatedParam>, Vec<Prior>, Vec<f64>, Vec<String>) {
    let (lo, hi) = if boxed { (0.5, 3.0) } else { (0.0, f64::INFINITY) };
    let idx_e = model.parameters.iter().position(|p| p.name == "d_E").unwrap();
    let idx_i = model.parameters.iter().position(|p| p.name == "d_I").unwrap();
    let mut base = vec![100.0; model.parameters.len()];
    base[idx_e] = 1.2;
    base[idx_i] = 1.2;
    let names: Vec<String> = model.parameters.iter().map(|p| p.name.clone()).collect();
    let est = vec![
        EstimatedParam {
            name: "d_E".into(),
            index: idx_e,
            initial: 1.2,
            transform: Transform::for_domain(lo, hi, false).unwrap(),
        },
        EstimatedParam {
            name: "d_I".into(),
            index: idx_i,
            initial: 1.2,
            transform: Transform::for_domain(lo, hi, false).unwrap(),
        },
    ];
    let priors = vec![
        Prior::from_ir(&ir::parameter::PriorDist::Exponential(
            ir::parameter::ExponentialPrior { rate: 1.0 },
        )),
        Prior::from_ir(&ir::parameter::PriorDist::Exponential(
            ir::parameter::ExponentialPrior { rate: 1.0 },
        )),
    ];
    (est, priors, base, names)
}

#[test]
fn exact_exponential_prior_oracle_unboxed() {
    let model = compile_two_exp_model(false);
    let (est, priors, base, names) = build_est(&model, false);
    let plan = ParameterPlan::build(&est, &model, &["total_and_share".into()], PlanCapabilities::PMMH_OR_MH).unwrap();

    let cfg = PMMHConfig {
        n_steps: 25_000,
        n_particles: 1,
        dt: 1.0,
        proposal_sd: vec![0.5, 1.0],
        adapt: true,
        adapt_start: 200,
        adapt_stop: 3_000,
        burn_in: 3_000,
        thin: 1,
    };
    let res = run_pmmh(
        &plan,
        &priors,
        &base,
        &names,
        &cfg,
        &|_params, _seed| Ok(0.0),
        42,
        None,
        None,
        "oracle".into(),
    )
    .unwrap();
    assert_eq!(res.n_out_of_box_rejections, 0);

    let idx_e = est[0].index;
    let idx_i = est[1].index;
    let n = res.steps.len() as f64;
    let mut sum_s = 0.0;
    let mut sum_f = 0.0;
    let mut sum_e = 0.0;
    let mut sum_i = 0.0;
    for st in &res.steps {
        let x = st.params[idx_e];
        let y = st.params[idx_i];
        let s = x + y;
        let f = x / s;
        sum_s += s;
        sum_f += f;
        sum_e += x;
        sum_i += y;
    }
    let mean_s = sum_s / n;
    let mean_f = sum_f / n;
    let mean_e = sum_e / n;
    let mean_i = sum_i / n;
    // Omitting joint Jacobian gives mean_s ≈ 1.0; double-counting gives ≈ 3.0.
    assert!(
        (mean_s - 2.0).abs() < 0.08,
        "expected E[s] ≈ 2.0 (Gamma(2,1)), got {mean_s:.4}"
    );
    assert!(
        (mean_f - 0.5).abs() < 0.03,
        "expected E[f] ≈ 0.5 (Uniform(0,1)), got {mean_f:.4}"
    );
    assert!((mean_e - 1.0).abs() < 0.06, "expected E[d_E] ≈ 1.0, got {mean_e:.4}");
    assert!((mean_i - 1.0).abs() < 0.06, "expected E[d_I] ≈ 1.0, got {mean_i:.4}");
}

#[test]
fn boxed_exponential_prior_oracle_exact_rejection() {
    let model = compile_two_exp_model(true);
    let (est, priors, base, names) = build_est(&model, true);
    let plan_map = ParameterPlan::build(&est, &model, &["total_and_share".into()], PlanCapabilities::PMMH_OR_MH).unwrap();
    let plan_nomap = ParameterPlan::scalar(&est);

    let cfg = PMMHConfig {
        n_steps: 25_000,
        n_particles: 1,
        dt: 1.0,
        proposal_sd: vec![0.4, 0.8],
        adapt: true,
        adapt_start: 200,
        adapt_stop: 3_000,
        burn_in: 3_000,
        thin: 1,
    };

    let filter_calls = AtomicUsize::new(0);
    let res_map = run_pmmh(
        &plan_map,
        &priors,
        &base,
        &names,
        &cfg,
        &|params, _seed| {
            filter_calls.fetch_add(1, Ordering::Relaxed);
            // Exact rejection must prevent any out-of-box point from reaching the filter!
            let x = params[est[0].index];
            let y = params[est[1].index];
            assert!(x > 0.5 && x < 3.0, "out-of-box x={x} reached filter!");
            assert!(y > 0.5 && y < 3.0, "out-of-box y={y} reached filter!");
            Ok(0.0)
        },
        101,
        None,
        None,
        "boxed_map".into(),
    )
    .unwrap();
    assert!(
        res_map.n_out_of_box_rejections > 500,
        "expected substantial out-of-box rejections, got {}",
        res_map.n_out_of_box_rejections
    );
    // Filter should not be called on out-of-box rejected proposals (+1 for init, +8 for MAP reeval).
    let calls = filter_calls.load(Ordering::Relaxed);
    assert!(
        calls <= cfg.n_steps - res_map.n_out_of_box_rejections + 20,
        "filter was called on out-of-box proposals: calls={calls}, oob={}",
        res_map.n_out_of_box_rejections
    );

    let res_nomap = run_pmmh(
        &plan_nomap,
        &priors,
        &base,
        &names,
        &cfg,
        &|_params, _seed| Ok(0.0),
        101,
        None,
        None,
        "boxed_nomap".into(),
    )
    .unwrap();

    // Analytic mean of Exp(1) truncated to (0.5, 3.0):
    // (1.5*e^-0.5 - 4*e^-3) / (e^-0.5 - e^-3) ≈ 1.276402
    let expected_mean = (1.5 * (-0.5_f64).exp() - 4.0 * (-3.0_f64).exp())
        / ((-0.5_f64).exp() - (-3.0_f64).exp());
    assert!((expected_mean - 1.2764).abs() < 1e-4);

    for (label, res) in [("reparam", &res_map), ("no_map", &res_nomap)] {
        let n = res.steps.len() as f64;
        let mean_e: f64 = res.steps.iter().map(|s| s.params[est[0].index]).sum::<f64>() / n;
        let mean_i: f64 = res.steps.iter().map(|s| s.params[est[1].index]).sum::<f64>() / n;
        for st in &res.steps {
            let x = st.params[est[0].index];
            let y = st.params[est[1].index];
            assert!(x > 0.5 && x < 3.0, "{label}: kept draw x={x} out of box");
            assert!(y > 0.5 && y < 3.0, "{label}: kept draw y={y} out of box");
        }
        assert!(
            (mean_e - expected_mean).abs() < 0.04,
            "{label}: E[d_E] = {mean_e:.4}, expected {expected_mean:.4}"
        );
        assert!(
            (mean_i - expected_mean).abs() < 0.04,
            "{label}: E[d_I] = {mean_i:.4}, expected {expected_mean:.4}"
        );
    }
}

#[test]
fn poisson_posterior_oracle_recovers_exact_means_and_covariance() {
    let model = compile_two_exp_model(false);
    let (est, priors, base, names) = build_est(&model, false);
    let plan = ParameterPlan::build(&est, &model, &["total_and_share".into()], PlanCapabilities::PMMH_OR_MH).unwrap();

    // Counts 3, 5, 6 (n = 3, K = 14) from Poisson(s = d_E + d_I).
    // Exact posterior: s ~ Gamma(16, rate=4), f ~ Uniform(0, 1) independent.
    // E[d_E] = E[d_I] = 2.0, Cov(d_E, d_I) = -7/6 ≈ -1.1667.
    let counts = [3.0_f64, 5.0, 6.0];
    let log_lik = |params: &[f64], _seed: u64| -> Result<f64, sim::SimError> {
        let s = params[est[0].index] + params[est[1].index];
        let mut ll = 0.0;
        for &y in &counts {
            ll += y * s.ln() - s; // dropping constant -ln(y!)
        }
        Ok(ll)
    };

    let cfg = PMMHConfig {
        n_steps: 25_000,
        n_particles: 1,
        dt: 1.0,
        proposal_sd: vec![0.3, 0.9],
        adapt: true,
        adapt_start: 200,
        adapt_stop: 3_000,
        burn_in: 3_000,
        thin: 1,
    };
    let res = run_pmmh(&plan, &priors, &base, &names, &cfg, &log_lik, 77, None, None, "pois".into())
        .unwrap();

    let n = res.steps.len() as f64;
    let xs: Vec<f64> = res.steps.iter().map(|s| s.params[est[0].index]).collect();
    let ys: Vec<f64> = res.steps.iter().map(|s| s.params[est[1].index]).collect();
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let cov: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| (x - mx) * (y - my))
        .sum::<f64>()
        / n;
    let expected_cov = -7.0 / 6.0;
    assert!((mx - 2.0).abs() < 0.06, "E[d_E] = {mx:.4}, expected 2.0");
    assert!((my - 2.0).abs() < 0.06, "E[d_I] = {my:.4}, expected 2.0");
    assert!(
        (cov - expected_cov).abs() < 0.08,
        "Cov(d_E, d_I) = {cov:.4}, expected {expected_cov:.4}"
    );
}

#[test]
fn exact_resume_requires_matching_plan_while_warm_start_succeeds() {
    let model = compile_two_exp_model(false);
    let (est, priors, base, names) = build_est(&model, false);
    let plan_ts = ParameterPlan::build(&est, &model, &["total_and_share".into()], PlanCapabilities::PMMH_OR_MH).unwrap();
    let plan_gt = ParameterPlan::build(&est, &model, &["generation_time".into()], PlanCapabilities::PMMH_OR_MH).unwrap();
    let plan_scalar = ParameterPlan::scalar(&est);

    let cfg1 = PMMHConfig {
        n_steps: 200,
        n_particles: 1,
        dt: 1.0,
        proposal_sd: vec![0.4, 0.8],
        adapt: true,
        adapt_start: 50,
        adapt_stop: 150,
        burn_in: 50,
        thin: 1,
    };
    let r1 = run_pmmh(&plan_ts, &priors, &base, &names, &cfg1, &|_, _| Ok(0.0), 9, None, None, "h".into())
        .unwrap();

    // Exact resume under the same plan succeeds.
    let cfg2 = PMMHConfig {
        n_steps: 400,
        n_particles: cfg1.n_particles,
        dt: cfg1.dt,
        proposal_sd: cfg1.proposal_sd.clone(),
        adapt: cfg1.adapt,
        adapt_start: cfg1.adapt_start,
        adapt_stop: cfg1.adapt_stop,
        burn_in: cfg1.burn_in,
        thin: cfg1.thin,
    };
    let r2 = run_pmmh(
        &plan_ts,
        &priors,
        &base,
        &names,
        &cfg2,
        &|_, _| Ok(0.0),
        9,
        None,
        Some(r1.resume_state.clone()),
        "h".into(),
    )
    .expect("same-plan resume must succeed");
    assert_eq!(r2.n_steps, 400);

    // Exact resume under a different map or scalar plan is refused!
    assert!(
        run_pmmh(
            &plan_gt,
            &priors,
            &base,
            &names,
            &cfg2,
            &|_, _| Ok(0.0),
            9,
            None,
            Some(r1.resume_state.clone()),
            "h".into(),
        )
        .is_err(),
        "exact resume with a different map must be refused"
    );
    assert!(
        run_pmmh(
            &plan_scalar,
            &priors,
            &base,
            &names,
            &cfg2,
            &|_, _| Ok(0.0),
            9,
            None,
            Some(r1.resume_state.clone()),
            "h".into(),
        )
        .is_err(),
        "exact resume with scalar plan after reparam must be refused"
    );

    // Canonical warm start under a different map (using saved canonical model params) succeeds!
    let warm_base = r1.resume_state.params.clone();
    let r_warm = run_pmmh(
        &plan_gt,
        &priors,
        &warm_base,
        &names,
        &cfg1,
        &|_, _| Ok(0.0),
        10,
        None,
        None,
        "h2".into(),
    )
    .expect("canonical warm start under different map must succeed");
    assert!(!r_warm.steps.is_empty());
}
