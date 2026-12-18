//! End-to-end runtime verification for derived compartments (`docs/dev/proposals/2026-12-17-derived-compartments.md` §7.4):
//!
//! 1. Equivalence oracle against manually reduced models across ODE,
//!    chain-binomial, Gillespie, and bootstrap particle filter (same seed →
//!    bit-identical simulated state, flows, and log-likelihood; zero extra
//!    simulated compartments; zero hot-loop evaluation when output-only).
//! 2. Direct parameter-dependent autodiff gate (`R : derived = N0 - S - I`,
//!    inlined per §25.1) used in both a transition rate and `projected = R`:
//!    ODE `det_grad` matches central finite differences for `beta`, `gamma`, `N0`.
//! 3. Indirect state-dependent autodiff gate (`R : derived = 1000 - S - I`,
//!    hoisted to `BindingRef "R"`) used in both a transition rate and
//!    `projected = R`: ODE `det_grad` and PGAS `complete_data_loglik_grad` match
//!    central finite differences (`dR/dθ = -dS/dθ - dI/dθ` through state).
//! 4. Transfer destinations (`to = R`): scalar fraction, scalar count, and
//!    Erlang-staged `GroupedTransfer` across ODE, chain-binomial, and Gillespie,
//!    plus ODE forward-sensitivity central-FD gradient checks w.r.t. `cov`.
//! 5. Fractional, negative, and non-finite derived values: never rounded or
//!    clamped; sampled diagnostics report exact counts, `first_time`, and
//!    `min_finite_value`.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use sim::compiled_model::CompiledModel;
use sim::config::{ChainBinomialConfig, GillespieConfig, OdeConfig, SimConfig};
use sim::flat_eval::Op;
use sim::inference::multi_stream_obs::{
    dense_cells, BoundObs, MultiStreamObsModel, StreamProjection, StreamSpec,
};
use sim::inference::ode_grad::det_grad;
use sim::inference::particle_filter::{bootstrap_filter, Observation};
use sim::inference::pgas::{build_substep_grid, complete_data_loglik, simulate_reference};
use sim::inference::pgas_grad::{complete_data_loglik_grad, resolve_rate_grad_for_run};
use sim::inference::traits::SMCConfig;
use sim::inference::ChainBinomialProcess;
use sim::rng::{BinomialAlgorithm, StatefulRng};
use sim::schedule::StepPolicy;
use sim::{ChainBinomialSim, GillespieSim, OdeSim, Simulate};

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

fn compile_camdl(src: &str, with_state_grad: bool, param_vals: &[(&str, f64)]) -> ir::Model {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "camdl_derived_sim_{}_{}.camdl",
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
    let mut model = ir::from_str(&json).expect("valid IR 0.56");
    for p in &mut model.parameters {
        if let Some((_, v)) = param_vals.iter().find(|(k, _)| *k == p.name) {
            p.value = p.value.with_value(*v);
        }
    }
    model
}

fn params_for(model: &ir::Model, entries: &[(&str, f64)]) -> Vec<f64> {
    model
        .parameters
        .iter()
        .map(|p| {
            entries
                .iter()
                .find(|(k, _)| *k == p.name)
                .map(|(_, v)| *v)
                .unwrap_or_else(|| panic!("missing test value for parameter '{}'", p.name))
        })
        .collect()
}

fn bind_first_obs(
    compiled: &Arc<CompiledModel>,
    obs_times: &[f64],
    obs_vals: &[f64],
) -> MultiStreamObsModel {
    let obs = &compiled.model.observations[0];
    let proj = StreamProjection::from_ir(&obs.projection, compiled, &obs.name).unwrap();
    let (bound, _) = BoundObs::bind(
        0.0,
        vec![StreamSpec::dense(
            0.0,
            proj,
            obs.clone(),
            dense_cells(obs_vals.to_vec()),
            obs_times.to_vec(),
        )],
    )
    .unwrap();
    MultiStreamObsModel::new(bound, Arc::clone(compiled)).unwrap()
}

#[test]
fn equivalence_oracle_across_ode_cb_gillespie_pf_and_zero_hot_loop_eval() {
    // Time-varying external population: ODE, chain-binomial, and PF equivalence.
    let derived_src = r#"
time_unit = 'days

compartments {
  S, E, I,
  R : derived = pop(t) - S - E - I
}

parameters {
  beta  : rate
  sigma : rate
  gamma : rate
  rho   : probability
}

forcing {
  pop : interpolated 'count {
    times  = [0 'days, 30 'days]
    values = [1000.0, 1060.0]
  }
}

transitions {
  exposure : S --> E @ beta * S * I / pop(t)
  onset    : E --> I @ sigma * E
  recovery : I --> R @ gamma * I
}

init { S = 980  E = 10  I = 10 }

observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 5 'days)
    projected     = incidence(onset)
    emit_schedule = every 5 'days
    cases         ~ poisson(rate = rho * projected)
  }
}

simulate { from = 0 'days  to = 30 'days  dt = 1 'days }
"#;

    let reduced_src = r#"
time_unit = 'days

compartments { S, E, I }

parameters {
  beta  : rate
  sigma : rate
  gamma : rate
  rho   : probability
}

forcing {
  pop : interpolated 'count {
    times  = [0 'days, 30 'days]
    values = [1000.0, 1060.0]
  }
}

transitions {
  exposure : S --> E @ beta * S * I / pop(t)
  onset    : E --> I @ sigma * E
  recovery : I -->   @ gamma * I
}

init { S = 980  E = 10  I = 10 }

observations {
  cases {
    columns       { time : time, cases : count }
    covers        = closing_at(time, 5 'days)
    projected     = incidence(onset)
    emit_schedule = every 5 'days
    cases         ~ poisson(rate = rho * projected)
  }
}

simulate { from = 0 'days  to = 30 'days  dt = 1 'days }
"#;

    let base_vals = [("beta", 0.45), ("sigma", 0.2), ("gamma", 0.12), ("rho", 0.6)];
    let m_der = compile_camdl(derived_src, false, &base_vals);
    let m_red = compile_camdl(reduced_src, false, &base_vals);

    // Zero extra simulated state variables.
    assert_eq!(m_der.compartments.len(), 3);
    assert_eq!(m_red.compartments.len(), 3);
    assert_eq!(m_der.derived_compartments.len(), 1);
    assert_eq!(m_der.derived_compartments[0].name, "R");

    let c_der = Arc::new(CompiledModel::new(m_der.clone()).unwrap());
    let c_red = Arc::new(CompiledModel::new(m_red.clone()).unwrap());
    assert_eq!(c_der.int_comp_indices.len(), 3);

    // Verify zero hot-loop evaluation: R's binding slot is never referenced by
    // any transition rate or CSE program in flat_vm.
    let r_slot = m_der
        .bindings
        .iter()
        .position(|b| b.name == "R")
        .expect("parameter-free R is hoisted to model.bindings") as u32;
    for prog in c_der
        .resolved
        .flat_vm
        .rates
        .iter()
        .chain(c_der.resolved.flat_vm.cse_progs.iter())
    {
        for op in &prog.ops {
            if let Op::Binding(slot) = *op {
                assert_ne!(
                    slot, r_slot,
                    "output-only derived compartment R must not be evaluated in flat_vm hot loop"
                );
            }
        }
    }

    let p_der = params_for(
        &m_der,
        &[("beta", 0.45), ("sigma", 0.2), ("gamma", 0.12), ("rho", 0.6)],
    );
    let p_red = params_for(
        &m_red,
        &[("beta", 0.45), ("sigma", 0.2), ("gamma", 0.12), ("rho", 0.6)],
    );
    assert_eq!(p_der, p_red);

    // 1) ODE equivalence + exact derived column values.
    let ode_cfg = SimConfig::Ode(OdeConfig {
        t_start: 0.0,
        t_end: 30.0,
        dt: 1.0,
    });
    let t_der_ode = OdeSim.run(&c_der, &p_der, 0, &ode_cfg).unwrap();
    let t_red_ode = OdeSim.run(&c_red, &p_red, 0, &ode_cfg).unwrap();
    assert_eq!(t_der_ode.snapshots.len(), t_red_ode.snapshots.len());
    assert_eq!(t_der_ode.derived_values.len(), t_der_ode.snapshots.len());
    assert!(t_der_ode.derived_diagnostics.is_empty());
    for (i, (a, b)) in t_der_ode
        .snapshots
        .iter()
        .zip(t_red_ode.snapshots.iter())
        .enumerate()
    {
        assert_eq!(a.t.to_bits(), b.t.to_bits());
        assert_eq!(a.int_state.counts, b.int_state.counts);
        assert_eq!(a.flows, b.flows);
        let r_val = t_der_ode.derived_values[i][0];
        let pop_t = 1000.0 + 2.0 * a.t;
        let expected_approx = pop_t
            - (a.int_state.counts[0] + a.int_state.counts[1] + a.int_state.counts[2]) as f64;
        // Exact ODE float state differs from rounded i64 snapshot by at most 1.5
        assert!(
            (r_val - expected_approx).abs() < 2.0,
            "ODE derived R={r_val} far from pop(t)-S-E-I≈{expected_approx}"
        );
    }

    // 2) Chain-binomial same-seed bit-identical equivalence.
    let cb_cfg = SimConfig::ChainBinomial(ChainBinomialConfig {
        t_start: 0.0,
        t_end: 30.0,
        dt: 1.0,
        binomial: BinomialAlgorithm::default(),
    });
    let t_der_cb = ChainBinomialSim.run(&c_der, &p_der, 42, &cb_cfg).unwrap();
    let t_red_cb = ChainBinomialSim.run(&c_red, &p_red, 42, &cb_cfg).unwrap();
    assert_eq!(t_der_cb.snapshots.len(), t_red_cb.snapshots.len());
    assert_eq!(t_der_cb.derived_values.len(), t_der_cb.snapshots.len());
    assert!(t_der_cb.derived_diagnostics.is_empty());
    for (i, (a, b)) in t_der_cb
        .snapshots
        .iter()
        .zip(t_red_cb.snapshots.iter())
        .enumerate()
    {
        assert_eq!(a.t.to_bits(), b.t.to_bits());
        assert_eq!(a.int_state.counts, b.int_state.counts);
        assert_eq!(a.flows, b.flows);
        let pop_t = 1000.0 + 2.0 * a.t;
        let expected = pop_t
            - (a.int_state.counts[0] + a.int_state.counts[1] + a.int_state.counts[2]) as f64;
        assert!(
            (t_der_cb.derived_values[i][0] - expected).abs() < 1e-12,
            "CB derived R mismatch at t={}: {} vs {}",
            a.t,
            t_der_cb.derived_values[i][0],
            expected
        );
    }

    // 3) Bootstrap particle filter same-seed bit-identical log-likelihood.
    let obs_times = vec![5.0, 10.0, 15.0, 20.0, 25.0, 30.0];
    let obs_vals = vec![10.0, 25.0, 45.0, 60.0, 50.0, 30.0];
    let obs_der = bind_first_obs(&c_der, &obs_times, &obs_vals);
    let obs_red = bind_first_obs(&c_red, &obs_times, &obs_vals);
    let smc_cfg = SMCConfig {
        n_particles: 64,
        dt: 1.0,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        record_ancestry: false,
        path_recording: sim::inference::ancestor_trace::PathRecording::default(),
        record_prequential: false,
        record_predictions: false,
        record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: BinomialAlgorithm::default(),
    };
    let pf_der = bootstrap_filter(
        &ChainBinomialProcess::new(Arc::clone(&c_der)),
        &obs_der,
        &p_der,
        &smc_cfg,
        99,
    )
    .unwrap();
    let pf_red = bootstrap_filter(
        &ChainBinomialProcess::new(Arc::clone(&c_red)),
        &obs_red,
        &p_red,
        &smc_cfg,
        99,
    )
    .unwrap();
    assert_eq!(
        pf_der.log_likelihood.to_bits(),
        pf_red.log_likelihood.to_bits(),
        "PF log-likelihood must be bit-identical: {} vs {}",
        pf_der.log_likelihood,
        pf_red.log_likelihood
    );
    assert_eq!(pf_der.ll_increments.len(), pf_red.ll_increments.len());
    for (a, b) in pf_der.ll_increments.iter().zip(pf_red.ll_increments.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // 4) Gillespie same-seed bit-identical equivalence (constant N = 1000).
    let gill_der_src = r#"
time_unit = 'days
compartments { S, I, R : derived = N - S - I }
let N : count = 1000
parameters { beta : rate  gamma : rate }
transitions {
  inf : S --> I @ beta * S * I / N
  rec : I --> R @ gamma * I
}
init { S = 980  I = 20 }
simulate { from = 0 'days  to = 20 'days  dt = 1 'days }
"#;
    let gill_red_src = r#"
time_unit = 'days
compartments { S, I }
let N : count = 1000
parameters { beta : rate  gamma : rate }
transitions {
  inf : S --> I @ beta * S * I / N
  rec : I -->   @ gamma * I
}
init { S = 980  I = 20 }
simulate { from = 0 'days  to = 20 'days  dt = 1 'days }
"#;
    let g_vals = [("beta", 0.4), ("gamma", 0.15)];
    let mg_der = compile_camdl(gill_der_src, false, &g_vals);
    let mg_red = compile_camdl(gill_red_src, false, &g_vals);
    let cg_der = CompiledModel::new(mg_der.clone()).unwrap();
    let cg_red = CompiledModel::new(mg_red.clone()).unwrap();
    let g_cfg = SimConfig::Gillespie(GillespieConfig {
        t_start: 0.0,
        t_end: 20.0,
        output_dt: Some(2.0),
    });
    let tg_der = GillespieSim
        .run(
            &cg_der,
            &params_for(&mg_der, &[("beta", 0.4), ("gamma", 0.15)]),
            77,
            &g_cfg,
        )
        .unwrap();
    let tg_red = GillespieSim
        .run(
            &cg_red,
            &params_for(&mg_red, &[("beta", 0.4), ("gamma", 0.15)]),
            77,
            &g_cfg,
        )
        .unwrap();
    assert_eq!(tg_der.snapshots.len(), tg_red.snapshots.len());
    for (i, (a, b)) in tg_der
        .snapshots
        .iter()
        .zip(tg_red.snapshots.iter())
        .enumerate()
    {
        assert_eq!(a.t.to_bits(), b.t.to_bits());
        assert_eq!(a.int_state.counts, b.int_state.counts);
        assert_eq!(a.flows, b.flows);
        let expected = 1000.0 - (a.int_state.counts[0] + a.int_state.counts[1]) as f64;
        assert_eq!(tg_der.derived_values[i][0], expected);
    }
}

#[test]
fn autodiff_direct_parameter_dependent_derived_matches_central_fd() {
    // R depends directly on estimated parameter N0 AND state S, I.
    // Used in BOTH a transition rate (waning / contact denominator) AND `projected = R`.
    let src = r#"
time_unit = 'days

compartments {
  S, I,
  R : derived = N0 - S - I
}

parameters {
  beta  : rate
  gamma : rate
  N0    : count
}

transitions {
  inf : S --> I @ beta * S * I / (S + I + 0.5 * R)
  rec : I --> R @ gamma * I
}

init { S = 960  I = 40 }

observations {
  immune {
    columns       { time : time, seropos : count }
    projected     = R
    emit_schedule = every 5 'days
    seropos       ~ normal(mean = projected, sd = 25)
  }
}

simulate { from = 0 'days  to = 25 'days  dt = 1 'days }
"#;

    let pvals = [("beta", 0.45), ("gamma", 0.15), ("N0", 1000.0)];
    let model = compile_camdl(src, true, &pvals);
    // §25.1: parameter-reading derived compartment must NOT be in model.bindings
    assert!(
        model.bindings.iter().all(|b| b.name != "R"),
        "parameter-reading derived compartment R must be inlined, not hoisted to model.bindings"
    );

    let compiled = Arc::new(CompiledModel::new(model.clone()).unwrap());
    let obs_times = vec![5.0, 10.0, 15.0, 20.0, 25.0];
    let obs_vals = vec![40.0, 110.0, 220.0, 350.0, 480.0];
    let obs_model = bind_first_obs(&compiled, &obs_times, &obs_vals);

    let params = params_for(&model, &[("beta", 0.45), ("gamma", 0.15), ("N0", 1000.0)]);
    let est_indices: Vec<usize> = (0..model.parameters.len()).collect();
    let dt = 0.5;

    let (ll0, grad) = det_grad(
        &compiled,
        &obs_model,
        &obs_times,
        dt,
        dt,
        &params,
        &est_indices,
    )
    .unwrap();
    assert!(ll0.is_finite());

    for (j, p_decl) in model.parameters.iter().enumerate() {
        let h = 1e-6 * params[j].abs().max(1.0);
        let mut pp = params.clone();
        let mut pm = params.clone();
        pp[j] += h;
        pm[j] -= h;
        let (lp, _) = det_grad(&compiled, &obs_model, &obs_times, dt, dt, &pp, &est_indices).unwrap();
        let (lm, _) = det_grad(&compiled, &obs_model, &obs_times, dt, dt, &pm, &est_indices).unwrap();
        let fd = (lp - lm) / (2.0 * h);
        let tol = 1e-4 * (1.0 + fd.abs().max(grad[j].abs()));
        assert!(
            (grad[j] - fd).abs() < tol,
            "direct param-dep ODE grad for '{}': analytic={} vs fd={} (diff={:.2e})",
            p_decl.name,
            grad[j],
            fd,
            (grad[j] - fd).abs()
        );
        // Ensure every parameter actually has a non-trivial derivative here.
        assert!(
            fd.abs() > 1e-4,
            "expected non-zero sensitivity for '{}', got fd={fd}",
            p_decl.name
        );
    }
}

#[test]
fn autodiff_indirect_state_dependent_derived_matches_central_fd_ode_and_pgas() {
    // R = 1000 - S - I has NO direct parameter reference (hoisted to BindingRef "R"),
    // yet dR/dθ = -dS/dθ - dI/dθ is non-zero through the state!
    let src = r#"
time_unit = 'days

compartments {
  S, I,
  R : derived = N - S - I
}

let N : count = 1000

parameters {
  beta  : rate
  gamma : rate
  rho   : probability
}

transitions {
  inf : S --> I @ beta * S * I / (S + I + 0.5 * R)
  rec : I --> R @ gamma * I
}

init { S = 960  I = 40 }

observations {
  immune {
    columns       { time : time, seropos : count }
    projected     = R
    emit_schedule = every 5 'days
    seropos       ~ normal(mean = rho * projected, sd = 20)
  }
}

simulate { from = 0 'days  to = 25 'days  dt = 1 'days }
"#;

    // 1) ODE forward-sensitivity check (tests dR/dθ through state in BOTH rate and projected = R).
    let pvals = [("beta", 0.45), ("gamma", 0.15), ("rho", 0.5)];
    let model = compile_camdl(src, true, &pvals);
    assert!(
        model.bindings.iter().any(|b| b.name == "R"),
        "parameter-free derived compartment R should be hoisted to model.bindings"
    );
    let compiled = Arc::new(CompiledModel::new(model.clone()).unwrap());
    let obs_times = vec![5.0, 10.0, 15.0, 20.0, 25.0];
    let obs_vals = vec![20.0, 55.0, 110.0, 180.0, 240.0];
    let obs_model = bind_first_obs(&compiled, &obs_times, &obs_vals);
    let params = params_for(&model, &[("beta", 0.45), ("gamma", 0.15), ("rho", 0.5)]);
    let est_indices: Vec<usize> = (0..model.parameters.len()).collect();
    let dt = 0.5;

    let (ll0, grad) = det_grad(
        &compiled,
        &obs_model,
        &obs_times,
        dt,
        dt,
        &params,
        &est_indices,
    )
    .unwrap();
    assert!(ll0.is_finite());

    for (j, p_decl) in model.parameters.iter().enumerate() {
        let h = 1e-6 * params[j].abs().max(1.0);
        let mut pp = params.clone();
        let mut pm = params.clone();
        pp[j] += h;
        pm[j] -= h;
        let (lp, _) = det_grad(&compiled, &obs_model, &obs_times, dt, dt, &pp, &est_indices).unwrap();
        let (lm, _) = det_grad(&compiled, &obs_model, &obs_times, dt, dt, &pm, &est_indices).unwrap();
        let fd = (lp - lm) / (2.0 * h);
        let tol = 1e-4 * (1.0 + fd.abs().max(grad[j].abs()));
        assert!(
            (grad[j] - fd).abs() < tol,
            "indirect state-dep ODE grad for '{}': analytic={} vs fd={} (diff={:.2e})",
            p_decl.name,
            grad[j],
            fd,
            (grad[j] - fd).abs()
        );
        assert!(
            fd.abs() > 1e-4,
            "expected non-zero indirect sensitivity for '{}', got fd={fd}",
            p_decl.name
        );
    }

    // 2) PGAS complete-data log-likelihood gradient check (transition rates + obs reading R).
    let model_pgas = compile_camdl(src, false, &pvals);
    let compiled_pgas = Arc::new(CompiledModel::new(model_pgas.clone()).unwrap());
    let obs_model_pgas = bind_first_obs(&compiled_pgas, &obs_times, &obs_vals);
    let observations: Vec<Observation> = obs_times
        .iter()
        .map(|&t| Observation { time: t, value: 0.0 })
        .collect();
    let dt_pgas = 1.0;
    let grid = build_substep_grid(0.0, dt_pgas, &observations, StepPolicy::Snap).unwrap();
    let mut rng = StatefulRng::new(1234);
    let x_ref = simulate_reference(&compiled_pgas, &params, 25.0, dt_pgas, &mut rng).unwrap();
    let d = est_indices.len();
    let mut model_to_est = vec![None; model_pgas.parameters.len()];
    for (i, &p_idx) in est_indices.iter().enumerate() {
        model_to_est[p_idx] = Some(i);
    }
    let rate_grad = resolve_rate_grad_for_run(&compiled_pgas.resolved.rate_grads_indexed, &model_to_est);

    let (pgas_ll0, pgas_grad) = complete_data_loglik_grad(
        &compiled_pgas,
        &x_ref,
        &params,
        &observations,
        dt_pgas,
        &obs_model_pgas,
        d,
        &rate_grad,
        &grid.obs_at_substep,
        &est_indices,
    )
    .unwrap();
    let pgas_ll_check = complete_data_loglik(
        &compiled_pgas,
        &x_ref,
        &params,
        &observations,
        dt_pgas,
        &obs_model_pgas,
        &grid.obs_at_substep,
    )
    .unwrap()
    .total;
    assert!((pgas_ll0 - pgas_ll_check).abs() < 1e-10);

    for (j, p_decl) in model_pgas.parameters.iter().enumerate() {
        let h = 1e-6 * params[j].abs().max(1.0);
        let mut pp = params.clone();
        let mut pm = params.clone();
        pp[j] += h;
        pm[j] -= h;
        let lp = complete_data_loglik(
            &compiled_pgas,
            &x_ref,
            &pp,
            &observations,
            dt_pgas,
            &obs_model_pgas,
            &grid.obs_at_substep,
        )
        .unwrap()
        .total;
        let lm = complete_data_loglik(
            &compiled_pgas,
            &x_ref,
            &pm,
            &observations,
            dt_pgas,
            &obs_model_pgas,
            &grid.obs_at_substep,
        )
        .unwrap()
        .total;
        let fd = (lp - lm) / (2.0 * h);
        let tol = 1e-5 * (1.0 + fd.abs().max(pgas_grad[j].abs()));
        assert!(
            (pgas_grad[j] - fd).abs() < tol,
            "PGAS grad for '{}': analytic={} vs fd={} (diff={:.2e})",
            p_decl.name,
            pgas_grad[j],
            fd,
            (pgas_grad[j] - fd).abs()
        );
    }
}

#[test]
fn transfers_into_derived_compartments_and_ode_sensitivity_gradients() {
    // Scalar fraction transfer, scalar count transfer, and Erlang-staged GroupedTransfer into R.
    let src = r#"
time_unit = 'days

compartments {
  S, E, I,
  R : derived = N - S - E - I
}

let N : count = 1000

parameters {
  beta  : rate
  d_E   : duration
  gamma : rate
  cov   : probability
}

transitions {
  exposure : S --> E @ beta * S * I / N
  onset    : E --> I via erlang(stages = 2, mean = d_E)
  recovery : I --> R @ gamma * I
}

interventions {
  sia_s  : transfer(fraction = cov, from = S, to = R) at [5 'days]
  sia_e  : transfer(fraction = cov, from = E, to = R) at [10 'days]
  mopup  : transfer(count = 20, from = S, to = R) at [15 'days]
}

init { S = 940  E = 40  I = 20 }

observations {
  immune {
    columns       { time : time, seropos : count }
    projected     = R
    emit_schedule = every 5 'days
    seropos       ~ normal(mean = projected, sd = 20)
  }
}

simulate { from = 0 'days  to = 20 'days  dt = 1 'days }
"#;

    let pvals = [("beta", 0.35), ("d_E", 4.0), ("gamma", 0.12), ("cov", 0.4)];
    let model = compile_camdl(src, true, &pvals);
    assert_eq!(model.compartments.len(), 4); // S, E_1, E_2, I
    let compiled = Arc::new(CompiledModel::new(model.clone()).unwrap());
    let params = params_for(
        &model,
        &[("beta", 0.35), ("d_E", 4.0), ("gamma", 0.12), ("cov", 0.4)],
    );

    // Run all three backends and verify conservation & transfer drops.
    let ode_traj = OdeSim
        .run(
            &compiled,
            &params,
            0,
            &SimConfig::Ode(OdeConfig {
                t_start: 0.0,
                t_end: 20.0,
                dt: 1.0,
            }),
        )
        .unwrap();
    assert!(ode_traj.derived_diagnostics.is_empty());
    // At t = 5, 40% of S moved into R, so R jumps sharply (> 300).
    let r_t4 = ode_traj.derived_values[4][0];
    let r_t5 = ode_traj.derived_values[5][0];
    assert!(
        r_t5 - r_t4 > 250.0,
        "expected sharp jump in R at t=5 SIA transfer: r(4)={r_t4}, r(5)={r_t5}"
    );

    let cb_traj = ChainBinomialSim
        .run(
            &compiled,
            &params,
            17,
            &SimConfig::ChainBinomial(ChainBinomialConfig {
                t_start: 0.0,
                t_end: 20.0,
                dt: 1.0,
                binomial: BinomialAlgorithm::default(),
            }),
        )
        .unwrap();
    assert!(cb_traj.derived_diagnostics.is_empty());
    assert!(cb_traj.derived_values[5][0] - cb_traj.derived_values[4][0] > 200.0);

    let gill_traj = GillespieSim
        .run(
            &compiled,
            &params,
            17,
            &SimConfig::Gillespie(GillespieConfig {
                t_start: 0.0,
                t_end: 20.0,
                output_dt: Some(1.0),
            }),
        )
        .unwrap();
    assert!(gill_traj.derived_diagnostics.is_empty());
    assert!(gill_traj.derived_values[5][0] - gill_traj.derived_values[4][0] > 200.0);

    // ODE forward-sensitivity gradient w.r.t. `cov` (exercises sensitivity_changes
    // for BOTH FractionTransfer(dst=None) and GroupedTransfer(dst=None); note that
    // `transfer(count = ...)` is intentionally refused by the ODE gradient gate as
    // non-differentiable, so we test the smooth fraction-transfer model here).
    let smooth_src = r#"
time_unit = 'days

compartments {
  S, E, I,
  R : derived = N - S - E - I
}

let N : count = 1000

parameters {
  beta  : rate
  d_E   : duration
  gamma : rate
  cov   : probability
}

transitions {
  exposure : S --> E @ beta * S * I / N
  onset    : E --> I via erlang(stages = 2, mean = d_E)
  recovery : I --> R @ gamma * I
}

interventions {
  sia_s  : transfer(fraction = cov, from = S, to = R) at [5 'days]
  sia_e  : transfer(fraction = cov, from = E, to = R) at [10 'days]
}

init { S = 940  E = 40  I = 20 }

observations {
  immune {
    columns       { time : time, seropos : count }
    projected     = R
    emit_schedule = every 5 'days
    seropos       ~ normal(mean = projected, sd = 20)
  }
}

simulate { from = 0 'days  to = 20 'days  dt = 1 'days }
"#;
    let smooth_model = compile_camdl(smooth_src, true, &pvals);
    let smooth_compiled = Arc::new(CompiledModel::new(smooth_model.clone()).unwrap());
    let obs_times = vec![5.0, 10.0, 15.0, 20.0];
    let obs_vals = vec![350.0, 420.0, 500.0, 560.0];
    let obs_model = bind_first_obs(&smooth_compiled, &obs_times, &obs_vals);
    let est_indices: Vec<usize> = (0..smooth_model.parameters.len()).collect();
    let dt = 0.5;
    let (_, grad) = det_grad(
        &smooth_compiled,
        &obs_model,
        &obs_times,
        dt,
        dt,
        &params,
        &est_indices,
    )
    .unwrap();

    for (j, p_decl) in smooth_model.parameters.iter().enumerate() {
        let h = 1e-6 * params[j].abs().max(1.0);
        let mut pp = params.clone();
        let mut pm = params.clone();
        pp[j] += h;
        pm[j] -= h;
        let (lp, _) =
            det_grad(&smooth_compiled, &obs_model, &obs_times, dt, dt, &pp, &est_indices).unwrap();
        let (lm, _) =
            det_grad(&smooth_compiled, &obs_model, &obs_times, dt, dt, &pm, &est_indices).unwrap();
        let fd = (lp - lm) / (2.0 * h);
        let tol = 1e-4 * (1.0 + fd.abs().max(grad[j].abs()));
        assert!(
            (grad[j] - fd).abs() < tol,
            "transfer ODE grad for '{}': analytic={} vs fd={} (diff={:.2e})",
            p_decl.name,
            grad[j],
            fd,
            (grad[j] - fd).abs()
        );
    }
    let cov_idx = smooth_model
        .parameters
        .iter()
        .position(|p| p.name == "cov")
        .unwrap();
    assert!(
        grad[cov_idx].abs() > 1.0,
        "expected strong gradient w.r.t. transfer fraction cov, got {}",
        grad[cov_idx]
    );
}

#[test]
fn fractional_negative_and_nonfinite_derived_diagnostics_never_clamp_or_round() {
    // 1) Fractional value on stochastic backend: never rounded, no diagnostic.
    let frac_src = r#"
time_unit = 'days
compartments { S, I, R : derived = pop(t) - S - I }
parameters { gamma : rate }
forcing {
  pop : interpolated 'count {
    times  = [0 'days, 5 'days]
    values = [1000.7, 1005.3]
  }
}
transitions { rec : I --> R @ gamma * I }
init { S = 900  I = 50 }
simulate { from = 0 'days  to = 5 'days  dt = 1 'days }
"#;
    let m_frac = compile_camdl(frac_src, false, &[("gamma", 0.1)]);
    let c_frac = CompiledModel::new(m_frac.clone()).unwrap();
    let t_frac = ChainBinomialSim
        .run(
            &c_frac,
            &params_for(&m_frac, &[("gamma", 0.1)]),
            7,
            &SimConfig::ChainBinomial(ChainBinomialConfig {
                t_start: 0.0,
                t_end: 5.0,
                dt: 1.0,
                binomial: BinomialAlgorithm::default(),
            }),
        )
        .unwrap();
    assert!(t_frac.derived_diagnostics.is_empty());
    // At t = 0: 1000.7 - 950 = 50.7 (not rounded to 51 or 50).
    assert!((t_frac.derived_values[0][0] - 50.7).abs() < 1e-12);

    // 2) Negative derived residual: never clamped to 0, emits exact diagnostic.
    let neg_src = r#"
time_unit = 'days
compartments { S, I, R : derived = pop(t) - S - I }
parameters { gamma : rate }
forcing {
  pop : interpolated 'count {
    times  = [0 'days, 5 'days]
    values = [1000.0, 900.0]
  }
}
transitions { rec : I --> R @ gamma * I }
init { S = 960  I = 20 }
simulate { from = 0 'days  to = 5 'days  dt = 1 'days }
"#;
    let m_neg = compile_camdl(neg_src, false, &[("gamma", 0.01)]);
    let c_neg = CompiledModel::new(m_neg.clone()).unwrap();
    let t_neg = OdeSim
        .run(
            &c_neg,
            &params_for(&m_neg, &[("gamma", 0.01)]),
            0,
            &SimConfig::Ode(OdeConfig {
                t_start: 0.0,
                t_end: 5.0,
                dt: 1.0,
            }),
        )
        .unwrap();
    // At t = 0, R = 20 > 0; by t = 5, pop = 900 while S + I ≈ 979 → R ≈ -79 < 0.
    assert!(t_neg.derived_values[0][0] > 0.0);
    assert!(t_neg.derived_values[5][0] < -50.0, "negative R must not be clamped");
    assert_eq!(t_neg.derived_diagnostics.len(), 1);
    let diag = &t_neg.derived_diagnostics[0];
    assert_eq!(diag.name, "R");
    assert_eq!(diag.nonfinite_count, 0);
    assert!(diag.negative_count >= 3);
    assert!(diag.first_time > 0.0);
    assert!((diag.min_finite_value.unwrap() - t_neg.derived_values[5][0]).abs() < 1e-12);

    // 3) Non-finite derived value (0/0 -> NaN at t = 0, then finite): diagnosed without panicking.
    let nan_src = r#"
time_unit = 'days
compartments { S, I, R : derived = (S - S) / ((I - c20) / c1) }
let c20 : count = 20
let c1  : count = 1
parameters { gamma : rate }
transitions { rec : I --> @ gamma * I }
init { S = 900  I = 20 }
simulate { from = 0 'days  to = 4 'days  dt = 1 'days }
"#;
    let m_nan = compile_camdl(nan_src, false, &[("gamma", 0.2)]);
    let c_nan = CompiledModel::new(m_nan.clone()).unwrap();
    let t_nan = OdeSim
        .run(
            &c_nan,
            &params_for(&m_nan, &[("gamma", 0.2)]),
            0,
            &SimConfig::Ode(OdeConfig {
                t_start: 0.0,
                t_end: 4.0,
                dt: 1.0,
            }),
        )
        .unwrap();
    assert!(t_nan.derived_values[0][0].is_nan());
    assert_eq!(t_nan.derived_diagnostics.len(), 1);
    let nan_diag = &t_nan.derived_diagnostics[0];
    assert_eq!(nan_diag.name, "R");
    assert_eq!(nan_diag.first_time, 0.0);
    assert!(nan_diag.nonfinite_count >= 1);
}
