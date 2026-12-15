//! Stage 4 gradient and PGAS/NUTS reparameterization verification tests (§6 & §8):
//!
//! 1. Closed-form Bayesian pullback oracle for `generation_time` (§6):
//!    dh/du = d_E * a_E + d_I * a_I + 2,
//!    dh/dv = G * f * (1 - f) * (a_E - a_I / 0.625) + 1 - 2 * f.
//! 2. Full PGAS/NUTS complete-data log-posterior target gradient (transition +
//!    observation + non-trivial priors + joint Jacobian + second-derivative
//!    trace term r + scalar constraint correction) verified against central
//!    finite differences for 2-coord (`generation_time`) and 3-coord `(G, f, r)`.
//! 3. ODE forward-sensitivity likelihood gradient pulled back with
//!    `include_jacobian_grad = false` (nl-lbfgs) verified against central
//!    finite differences of `compute_ode_loglik`.
//! 4. End-to-end `run_pgas_with_plan` under NUTS (`use_nuts = true`) and
//!    MH-within-Gibbs (`use_nuts = false`), plus boxed-target refusal and
//!    exact-resume plan-fingerprint refusal.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use sim::compiled_model::CompiledModel;
use sim::inference::multi_stream_obs::{
    dense_cells, BoundObs, MultiStreamObsModel, StreamProjection, StreamSpec,
};
use sim::inference::ode_grad::det_grad;
use sim::inference::parameter_plan::{DecodeOutcome, ParameterPlan, PlanCapabilities};
use sim::inference::particle_filter::Observation;
use sim::inference::pgas::{
    build_substep_grid, complete_data_loglik, run_pgas_with_plan, simulate_reference,
    PGASConfig,
};
use sim::inference::pgas_grad::{complete_data_loglik_grad, resolve_rate_grad_for_run};
use sim::inference::prior::Prior;
use sim::inference::types::{EstimatedParam, Transform};
use sim::inference::compute_ode_loglik;
use sim::rng::{BinomialAlgorithm, StatefulRng};
use sim::schedule::StepPolicy;

static COUNTER: AtomicU64 = AtomicU64::new(0);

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

fn compile_camdl(src: &str, with_state_grad: bool) -> ir::Model {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "camdl_reparam_grad_{}_{}.camdl",
        std::process::id(),
        n
    ));
    std::fs::write(&path, src).unwrap();
    let mut cmd = Command::new(camdlc_bin());
    cmd.arg(&path);
    if !with_state_grad {
        cmd.arg("--no-state-grad");
    }
    let out = cmd.output().expect("camdlc must run");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "camdlc failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = String::from_utf8(out.stdout).unwrap();
    let mut model = ir::from_str(&json).expect("valid IR 0.55");
    for p in &mut model.parameters {
        if p.value.resolved_value().is_none() {
            let v = match p.name.as_str() {
                "d_E" => 6.0,
                "d_I" => 4.0,
                "R0" => 3.2,
                "rho" => 0.5,
                _ => 1.0,
            };
            p.value = p.value.with_value(v);
        }
    }
    model
}

const SEIR_REPARAM_SRC: &str = r#"
time_unit = 'days

compartments { S, E, I, R }

parameters {
  d_E : duration
  d_I : duration
  R0  : positive
  rho : probability
}

let N = S + E + I + R
let beta = R0 / d_I

transitions {
  exposure : S --> E @ beta * S * I / N
  onset    : E --> I @ (1 / d_E) * E
  recovery : I --> R @ (1 / d_I) * I
}

init { S = 980  E = 10  I = 10  R = 0 }

observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 5 'days)
    projected     = incidence(onset)
    emit_schedule = every 5 'days
    cases         ~ poisson(rate = rho * projected)
  }
}

simulate { from = 0 'days  to = 25 'days  dt = 1 'days }

reparameterizations {
  generation_time {
    replaces = [d_E, d_I]
    coordinates {
      G : duration
      f : probability
    }
    to_model {
      d_E = G * f
      d_I = G * (1 - f) / 0.625
    }
    from_model {
      G = d_E + 0.625 * d_I
      f = d_E / G
    }
  }

  three_coord {
    replaces = [d_E, d_I, R0]
    coordinates {
      G : duration
      f : probability
      r : rate
    }
    to_model {
      d_E = G * f
      d_I = G * (1 - f) / 0.625
      R0  = G * r
    }
    from_model {
      G = d_E + 0.625 * d_I
      f = d_E / G
      r = R0 / G
    }
  }
}
"#;

fn est_and_priors(model: &ir::Model, include_r0: bool) -> (Vec<EstimatedParam>, Vec<Prior>, Vec<f64>) {
    let idx = |name: &str| model.parameters.iter().position(|p| p.name == name).unwrap();
    let mut base = vec![0.0; model.parameters.len()];
    base[idx("d_E")] = 6.0;
    base[idx("d_I")] = 4.0;
    base[idx("R0")] = 3.2;
    base[idx("rho")] = 0.5;

    let mut est = vec![
        EstimatedParam {
            name: "d_E".into(),
            index: idx("d_E"),
            initial: 6.0,
            transform: Transform::LowerBounded { lo: 0.0 },
        },
        EstimatedParam {
            name: "d_I".into(),
            index: idx("d_I"),
            initial: 4.0,
            transform: Transform::LowerBounded { lo: 0.0 },
        },
    ];
    let mut priors = vec![
        Prior::from_ir(&ir::parameter::PriorDist::LogNormal(
            ir::parameter::LogNormalPrior { mu: 1.8, sigma: 0.3 },
        )),
        Prior::from_ir(&ir::parameter::PriorDist::Gamma(
            ir::parameter::GammaPrior { shape: 4.0, rate: 0.8 },
        )),
    ];
    if include_r0 {
        est.push(EstimatedParam {
            name: "R0".into(),
            index: idx("R0"),
            initial: 3.2,
            transform: Transform::LowerBounded { lo: 0.0 },
        });
        priors.push(Prior::from_ir(&ir::parameter::PriorDist::Exponential(
            ir::parameter::ExponentialPrior { rate: 0.25 },
        )));
    }
    est.push(EstimatedParam {
        name: "rho".into(),
        index: idx("rho"),
        initial: 0.5,
        transform: Transform::Interval { lo: 0.0, hi: 1.0 },
    });
    priors.push(Prior::from_ir(&ir::parameter::PriorDist::Beta(
        ir::parameter::BetaPrior { alpha: 3.0, beta: 4.0 },
    )));
    (est, priors, base)
}

#[test]
fn closed_form_bayesian_pullback_oracle_matches_proposal_section_6() {
    let model = compile_camdl(SEIR_REPARAM_SRC, false);
    let (est, _, base) = est_and_priors(&model, false);
    let plan = ParameterPlan::build(&est, &model, &["generation_time".into()], PlanCapabilities::GRADIENT_SAMPLER).unwrap();

    // Test at several (d_E, d_I, rho) points and arbitrary model-scale gradients a = (a_E, a_I, a_rho).
    let points = [(8.5, 5.0, 0.5), (3.2, 7.4, 0.2), (12.0, 1.8, 0.85)];
    let grads = [(1.7, -2.3, 0.9), (-0.4, 3.1, -1.5)];

    for &(de, di, rho) in &points {
        let mut theta = base.clone();
        theta[est[0].index] = de;
        theta[est[1].index] = di;
        theta[est[2].index] = rho;
        let z = plan.try_encode(&theta).unwrap();

        let c = 0.625_f64;
        let g = de + c * di;
        let f = de / g;

        for &(ae, ai, arho) in &grads {
            let gz = plan.pullback(&z, &[ae, ai, arho], true).unwrap();
            // §6 exact closed form:
            //   dh/du = d_E * a_E + d_I * a_I + 2
            //   dh/dv = G * f * (1 - f) * (a_E - a_I / c) + 1 - 2 * f
            let expected_du = de * ae + di * ai + 2.0;
            let expected_dv = g * f * (1.0 - f) * (ae - ai / c) + 1.0 - 2.0 * f;
            // Untouched scalar rho on logit transform:
            //   d rho / dz_rho = rho * (1 - rho), d/dz log|d rho/dz| = 1 - 2*rho
            let expected_drho = arho * rho * (1.0 - rho) + (1.0 - 2.0 * rho);

            assert!(
                (gz[0] - expected_du).abs() < 1e-11,
                "dh/du mismatch: got {}, expected {}",
                gz[0],
                expected_du
            );
            assert!(
                (gz[1] - expected_dv).abs() < 1e-11,
                "dh/dv mismatch: got {}, expected {}",
                gz[1],
                expected_dv
            );
            assert!(
                (gz[2] - expected_drho).abs() < 1e-11,
                "dh/dz_rho mismatch: got {}, expected {}",
                gz[2],
                expected_drho
            );
        }
    }
}

fn build_cases_obs_model(
    compiled: &Arc<CompiledModel>,
    obs_times: &[f64],
    obs_vals: &[f64],
) -> MultiStreamObsModel {
    let onset_idx = compiled
        .model
        .transitions
        .iter()
        .position(|t| t.name == "onset")
        .unwrap();
    let (bound, _) = BoundObs::bind(
        0.0,
        vec![StreamSpec::dense(
            0.0,
            StreamProjection::FlowSum(vec![onset_idx]),
            compiled.model.observations[0].clone(),
            dense_cells(obs_vals.to_vec()),
            obs_times.to_vec(),
        )],
    )
    .unwrap();
    MultiStreamObsModel::new(bound, Arc::clone(compiled)).unwrap()
}

#[test]
fn pgas_nuts_target_gradient_matches_central_finite_differences() {
    let model = compile_camdl(SEIR_REPARAM_SRC, false);
    let compiled = Arc::new(CompiledModel::new(model.clone()).unwrap());

    for (map_name, include_r0) in [("generation_time", false), ("three_coord", true)] {
        let (est, priors, base) = est_and_priors(&model, include_r0);
        let plan = ParameterPlan::build(&est, &model, &[map_name.into()], PlanCapabilities::GRADIENT_SAMPLER).unwrap();

        let obs_times = vec![5.0, 10.0, 15.0, 20.0, 25.0];
        let obs_vals = vec![8.0, 18.0, 35.0, 60.0, 90.0];
        let observations: Vec<Observation> = obs_times
            .iter()
            .map(|&t| Observation { time: t, value: 0.0 })
            .collect();
        let obs_model = build_cases_obs_model(&compiled, &obs_times, &obs_vals);

        let dt = 1.0;
        let grid = build_substep_grid(0.0, dt, &observations, StepPolicy::Snap).unwrap();
        let mut rng = StatefulRng::new(42);
        let traj = simulate_reference(&compiled, &base, 25.0, dt, &mut rng).unwrap();

        let d = est.len();
        let mut model_to_est = vec![None; model.parameters.len()];
        let mut est_to_model = Vec::with_capacity(d);
        for (i, spec) in est.iter().enumerate() {
            model_to_est[spec.index] = Some(i);
            est_to_model.push(spec.index);
        }
        let rate_grads = resolve_rate_grad_for_run(&compiled.resolved.rate_grads_indexed, &model_to_est);

        let eval_target = |z: &[f64]| -> (f64, Vec<f64>) {
            let mut params = base.clone();
            let DecodeOutcome::Valid(mapped) = plan.decode_checked(z, &mut params).unwrap() else {
                panic!("unexpected out-of-box");
            };
            let (ll, mut grad_theta) = complete_data_loglik_grad(
                &compiled,
                &traj,
                &params,
                &observations,
                dt,
                &obs_model,
                d,
                &rate_grads,
                &grid.obs_at_substep,
                &est_to_model,
            )
            .unwrap();
            let mut log_p = ll + mapped.log_det_constraint + mapped.log_det_joint;
            for i in 0..d {
                let (pv, pg) = priors[i].log_density_and_grad_theta(params[est[i].index]);
                log_p += pv;
                grad_theta[i] += pg;
            }
            let grad_z = plan.pullback(z, &grad_theta, true).unwrap();
            (log_p, grad_z)
        };

        let eval_value_only = |z: &[f64]| -> f64 {
            let mut params = base.clone();
            let DecodeOutcome::Valid(mapped) = plan.decode_checked(z, &mut params).unwrap() else {
                panic!("unexpected out-of-box");
            };
            let ll = complete_data_loglik(
                &compiled,
                &traj,
                &params,
                &observations,
                dt,
                &obs_model,
                &grid.obs_at_substep,
            )
            .unwrap()
            .total;
            let lp: f64 = plan
                .prior_points_at(z, &params)
                .iter()
                .zip(priors.iter())
                .map(|(pt, p)| p.log_density(pt))
                .sum();
            ll + lp + mapped.log_det_constraint + mapped.log_det_joint
        };

        let z0 = plan.try_encode(&base).unwrap();
        let (val0, grad_analytic) = eval_target(&z0);
        let val_check = eval_value_only(&z0);
        assert!(
            (val0 - val_check).abs() < 1e-10,
            "{map_name}: value mismatch {val0} vs {val_check}"
        );

        let h = 1e-6;
        for j in 0..d {
            let mut zp = z0.clone();
            let mut zm = z0.clone();
            zp[j] += h;
            zm[j] -= h;
            let fd = (eval_value_only(&zp) - eval_value_only(&zm)) / (2.0 * h);
            let tol = 1e-5 * (1.0 + fd.abs().max(grad_analytic[j].abs()));
            assert!(
                (grad_analytic[j] - fd).abs() < tol,
                "{map_name} coord {j}: analytic={} vs fd={} (diff={:.2e})",
                grad_analytic[j],
                fd,
                (grad_analytic[j] - fd).abs()
            );
        }
    }
}

#[test]
fn ode_lbfgs_likelihood_pullback_matches_central_finite_differences() {
    let model = compile_camdl(SEIR_REPARAM_SRC, true);
    let compiled = Arc::new(CompiledModel::new(model.clone()).unwrap());
    let (est, _, base) = est_and_priors(&model, true);
    let plan = ParameterPlan::build(&est, &model, &["three_coord".into()], PlanCapabilities::LIKELIHOOD_ONLY).unwrap();

    let obs_times = vec![5.0, 10.0, 15.0, 20.0, 25.0];
    let obs_vals = vec![8.0, 18.0, 35.0, 60.0, 90.0];
    let obs_model = build_cases_obs_model(&compiled, &obs_times, &obs_vals);
    let est_indices: Vec<usize> = est.iter().map(|p| p.index).collect();
    let dt = 1.0;

    let z0 = plan.try_encode(&base).unwrap();
    let mut theta0 = base.clone();
    assert!(matches!(plan.decode_model_only(&z0, &mut theta0).unwrap(), DecodeOutcome::Valid(_)));
    let (ll0, grad_theta) =
        det_grad(&compiled, &obs_model, &obs_times, dt, dt, &theta0, &est_indices).unwrap();
    let grad_z = plan.pullback(&z0, &grad_theta, false).unwrap();

    let eval_ll = |z: &[f64]| -> f64 {
        let mut p = base.clone();
        assert!(matches!(plan.decode_model_only(z, &mut p).unwrap(), DecodeOutcome::Valid(_)));
        compute_ode_loglik(&compiled, &obs_model, &obs_times, dt, &p, dt).unwrap()
    };
    assert!((ll0 - eval_ll(&z0)).abs() < 1e-10);

    let h = 1e-6;
    for j in 0..z0.len() {
        let mut zp = z0.clone();
        let mut zm = z0.clone();
        zp[j] += h;
        zm[j] -= h;
        let fd = (eval_ll(&zp) - eval_ll(&zm)) / (2.0 * h);
        let tol = 1e-4 * (1.0 + fd.abs().max(grad_z[j].abs()));
        assert!(
            (grad_z[j] - fd).abs() < tol,
            "ODE L-BFGS coord {j}: analytic={} vs fd={} (diff={:.2e})",
            grad_z[j],
            fd,
            (grad_z[j] - fd).abs()
        );
    }
}

#[test]
fn pgas_runs_with_reparameterization_under_nuts_and_mh_and_refuses_boxed_targets() {
    let model = compile_camdl(SEIR_REPARAM_SRC, false);
    let compiled = Arc::new(CompiledModel::new(model.clone()).unwrap());
    let (est, priors, base) = est_and_priors(&model, false);
    let plan = ParameterPlan::build(&est, &model, &["generation_time".into()], PlanCapabilities::GRADIENT_SAMPLER).unwrap();

    let obs_times = vec![5.0, 10.0, 15.0, 20.0, 25.0];
    let obs_vals = vec![8.0, 18.0, 35.0, 60.0, 90.0];
    let observations: Vec<Observation> = obs_times
        .iter()
        .map(|&t| Observation { time: t, value: 0.0 })
        .collect();
    let obs_model = build_cases_obs_model(&compiled, &obs_times, &obs_vals);

    for use_nuts in [true, false] {
        let cfg = PGASConfig {
            binomial: BinomialAlgorithm::Btpe,
            n_particles: 25,
            n_sweeps: 30,
            burn_in: 10,
            thin: 1,
            dt: 1.0,
            use_nuts,
            dense_mass: true,
            max_tree_depth: 6,
            trajectory_warmup: 0,
            csmc_sweeps_per_nuts: 1,
            step_policy: StepPolicy::Snap,
            ancestor_sampling: true,
        };
        let res = run_pgas_with_plan(
            &compiled,
            &est,
            &plan,
            &priors,
            &base,
            &cfg,
            &observations,
            &obs_model,
            99,
            None,
            None,
            None,
            "pgas_reparam".into(),
        )
        .unwrap();
        assert_eq!(res.sweeps.len(), 20);
        for sw in &res.sweeps {
            assert!(sw.params[est[0].index] > 0.0 && sw.params[est[0].index].is_finite());
            assert!(sw.params[est[1].index] > 0.0 && sw.params[est[1].index].is_finite());
            assert!(sw.params[est[2].index] > 0.0 && sw.params[est[2].index] < 1.0);
        }
        assert_eq!(res.resume_state.plan_fingerprint, plan.fingerprint());

        // Exact resume under a different plan must be refused.
        let scalar_plan = ParameterPlan::scalar(&est);
        let mut cfg_ext = cfg;
        cfg_ext.n_sweeps = 40;
        let err = match run_pgas_with_plan(
            &compiled,
            &est,
            &scalar_plan,
            &priors,
            &base,
            &cfg_ext,
            &observations,
            &obs_model,
            99,
            None,
            None,
            Some(res.resume_state.clone()),
            "pgas_reparam".into(),
        ) {
            Ok(_) => panic!("mismatched plan fingerprint must refuse exact resume"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("plan"), "unexpected error: {err}");
    }

    // Boxed target must be refused for PGAS.
    let mut boxed_est = est.clone();
    boxed_est[0].transform = Transform::LogInterval { lo: 1.0, hi: 20.0 };
    let err = ParameterPlan::build(&boxed_est, &model, &["generation_time".into()], PlanCapabilities::GRADIENT_SAMPLER)
        .unwrap_err();
    assert!(err.contains("box") || err.contains("narrower"), "{err}");

    // Runtime map-fault propagation: use a genuinely unboxed map (`affine_shift`)
    // that passes startup validation at all design points (|u|, |v| <= 3) and
    // at the starting point (beta = 0.05 -> u = 9.95), then leaves the positive
    // kind domain (beta = 10 - u <= 0) as soon as sampling or perturbation steps
    // past u = 10. PGAS/NUTS, PGAS/MH, and IF2 must each halt with an error
    // naming the kind-domain fault rather than silently rejecting or writing NaN.
    let fault_src = r#"
time_unit = 'days
compartments { S, I, R }
parameters {
  beta  : positive
  gamma : positive
  N0    : count
}
reparameterizations {
  affine_shift {
    replaces = [beta, gamma]
    coordinates {
      u : real
      v : real
    }
    to_model {
      beta  = 10.0 - u
      gamma = 10.0 - v
    }
    from_model {
      u = 10.0 - beta
      v = 10.0 - gamma
    }
  }
}
transitions {
  onset : S --> I @ (beta / (1 'days)) * S * I / N0
  rec   : I --> R @ (gamma / (1 'days)) * I
}
init { S = N0 - 10  I = 10  R = 0 }
observations {
  cases {
    columns { time : time, cases : count }
    covers = closing_at(time, 1 'days)
    projected = incidence(onset)
    emit_schedule = every 1 'days
    cases ~ poisson(rate = projected + 0.1)
  }
}
simulate { from = 0 'days  to = 5 'days  dt = 1 'days }
"#;
    let fault_model = compile_camdl(fault_src, false);
    let fault_compiled = Arc::new(CompiledModel::new(fault_model.clone()).unwrap());
    let fault_idx = |name: &str| fault_compiled.param_index[name];
    let mut fault_base = vec![0.0; fault_model.parameters.len()];
    fault_base[fault_idx("beta")] = 0.05;
    fault_base[fault_idx("gamma")] = 0.25;
    fault_base[fault_idx("N0")] = 1000.0;
    let fault_est = vec![
        EstimatedParam {
            name: "beta".into(),
            index: fault_idx("beta"),
            initial: 0.05,
            transform: Transform::for_domain(0.0, f64::INFINITY, true).unwrap(),
        },
        EstimatedParam {
            name: "gamma".into(),
            index: fault_idx("gamma"),
            initial: 0.25,
            transform: Transform::for_domain(0.0, f64::INFINITY, true).unwrap(),
        },
    ];
    let fault_plan = ParameterPlan::build(
        &fault_est,
        &fault_model,
        &["affine_shift".into()],
        PlanCapabilities::GRADIENT_SAMPLER,
    )
    .expect("unboxed affine_shift passes startup validation with production capabilities");
    assert!(!fault_plan.has_boxed_joint_target());

    let fault_priors = vec![
        Prior::from_ir(&ir::parameter::PriorDist::LogNormal(
            ir::parameter::LogNormalPrior { mu: 0.05_f64.ln(), sigma: 1.0 },
        )),
        Prior::from_ir(&ir::parameter::PriorDist::LogNormal(
            ir::parameter::LogNormalPrior { mu: 0.25_f64.ln(), sigma: 1.0 },
        )),
    ];
    let fault_obs_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let fault_counts = vec![2.0, 3.0, 4.0, 3.0, 2.0];
    let fault_obs_model = build_cases_obs_model(&fault_compiled, &fault_obs_times, &fault_counts);
    let fault_observations: Vec<Observation> = fault_obs_times
        .iter()
        .zip(&fault_counts)
        .map(|(&t, &c)| Observation { time: t, value: c })
        .collect();

    // 1. PGAS/NUTS and PGAS/MH halt on runtime kind-domain map fault.
    for use_nuts in [true, false] {
        let cfg_fault = PGASConfig {
            binomial: BinomialAlgorithm::Btpe,
            n_particles: 12,
            n_sweeps: 20,
            burn_in: 5,
            thin: 1,
            dt: 1.0,
            use_nuts,
            dense_mass: false,
            max_tree_depth: 3,
            trajectory_warmup: 0,
            csmc_sweeps_per_nuts: 1,
            step_policy: StepPolicy::Snap,
            ancestor_sampling: true,
        };
        let err = match run_pgas_with_plan(
            &fault_compiled,
            &fault_est,
            &fault_plan,
            &fault_priors,
            &fault_base,
            &cfg_fault,
            &fault_observations,
            &fault_obs_model,
            77,
            None,
            None,
            None,
            "pgas_fault".into(),
        ) {
            Ok(_) => panic!(
                "PGAS (use_nuts={use_nuts}) must halt on runtime kind-domain map fault"
            ),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("outside kind domain") && err.contains("affine_shift"),
            "PGAS (use_nuts={use_nuts}) returned unexpected error (expected runtime kind-domain fault): {err}"
        );
    }

    // 2. IF2 halts on runtime kind-domain map fault instead of writing NaN.
    use sim::inference::chain_binomial_process::ChainBinomialProcess;
    use sim::inference::if2::{run_if2_with_plan, CoolingSchedule, IF2Config};
    use sim::inference::types::{If2Step, PerturbAt, Perturbation, ZSd};
    let steps_if2 = vec![
        If2Step::Single(Perturbation { sd: ZSd::new(1.0).unwrap(), at: PerturbAt::EveryObservation });
        fault_est.len()
    ];
    let if2_cfg = IF2Config {
        n_particles: 32,
        n_iterations: 3,
        cooling: CoolingSchedule { fraction: 0.5, target_iters: 3 },
        dt: 1.0,
        t_start: 0.0,
        steps: steps_if2,
        simplex_groups: Vec::new(),
        binomial: BinomialAlgorithm::Btpe,
        skip_first_obs_from_loglik: false,
        max_substeps: 100_000,
    };
    let process = ChainBinomialProcess::new(Arc::clone(&fault_compiled));
    let err_if2 = match run_if2_with_plan(
        &process,
        &fault_obs_model,
        &fault_base,
        &fault_est,
        &fault_plan,
        &if2_cfg,
        77,
        None,
    ) {
        Ok(_) => panic!("IF2 must halt on runtime kind-domain map fault"),
        Err(e) => e.to_string(),
    };
    assert!(
        err_if2.contains("outside kind domain") && err_if2.contains("affine_shift"),
        "IF2 returned unexpected error (expected runtime kind-domain fault): {err_if2}"
    );
}
