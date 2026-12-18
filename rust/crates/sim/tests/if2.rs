//! IF2 integration tests on a hand-built chain-binomial SIR: convergence from
//! a dispersed start, bounds held by the interval transform, an uncooled swarm
//! that keeps moving, the step fixed in z, and the configured binomial sampler
//! reaching the particle draws; plus checks of the parameter transforms.

use sim::inference::if2::{If2Step, ZSd};
use std::collections::HashMap;
use std::sync::Arc;
use ir::{
    expr::{BinOpExpr, BinOpWrap, BinOp, Expr, ParamExpr, PopExpr, PopSumExpr},
    model::{Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule, SimulationConfig},
    parameter::Parameter,
    transition::{Transition, StoichiometryEntry, DrawMethod},
    Model,
};
use sim::{
    compiled_model::CompiledModel,
    chain_binomial::{step_one, StepScratch},
    inference::{
        obs_loglik::negbin_logpmf,
        if2::{run_if2, IF2Config, EstimatedParam, Transform},
        ChainBinomialProcess,
        traits::ObservationModel,
        ParticleState,
    },
    rng::StatefulRng,
};

/// Test-only observation model: observes flow_accumulators[1] (recovery flow)
/// with NegBin(obs, projected, k=10) likelihood.
struct NegBinFlowObs {
    observations: Vec<f64>,
    obs_times: Vec<f64>,
    flow_index: usize,
}

impl ObservationModel<ParticleState> for NegBinFlowObs {
    fn log_likelihood(&self, state: &ParticleState, obs_idx: usize, _params: &[f64]) -> f64 {
        let projected = state.flow_accumulators[self.flow_index] as f64;
        negbin_logpmf(self.observations[obs_idx], projected.max(0.1), 10.0)
    }
    fn n_observations(&self) -> usize { self.observations.len() }
    fn obs_time(&self, obs_idx: usize) -> f64 { self.obs_times[obs_idx] }
    fn n_streams(&self) -> usize { 1 }
    fn sample(&self, _state: &ParticleState, _obs_idx: usize, _params: &[f64], _rng: &mut StatefulRng) -> Vec<f64> { vec![] }
    fn mean(&self, _state: &ParticleState, _obs_idx: usize, _params: &[f64]) -> Vec<f64> { vec![] }
}

fn sir_model() -> (CompiledModel, Vec<f64>) {
    let model = Model {
        constants: vec![],
        derived_compartments: vec![],
        reparameterizations: vec![],
        ic_grad: Default::default(),
        name: "sir_if2_test".into(),
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None,
        origin: None, origin_rata_die: None,
        compartments: vec![
            Compartment { name: "S".into(), kind: CompartmentKind::Integer },
            Compartment { name: "I".into(), kind: CompartmentKind::Integer },
            Compartment { name: "R".into(), kind: CompartmentKind::Integer },
        ],
        transitions: vec![
            Transition {
                rate_state_grad: Default::default(),
                name: "infection".into(),
                stoichiometry: vec![
                    StoichiometryEntry("S".into(), -1),
                    StoichiometryEntry("I".into(), 1),
                ],
                rate: Expr::BinOp(BinOpWrap { bin_op: BinOpExpr {
                    op: BinOp::Div,
                    left: Box::new(Expr::BinOp(BinOpWrap { bin_op: BinOpExpr {
                        op: BinOp::Mul,
                        left: Box::new(Expr::BinOp(BinOpWrap { bin_op: BinOpExpr {
                            op: BinOp::Mul,
                            left: Box::new(Expr::Param(ParamExpr { param: "beta".into() })),
                            right: Box::new(Expr::Pop(PopExpr { pop: "S".into() })),
                        }})),
                        right: Box::new(Expr::Pop(PopExpr { pop: "I".into() })),
                    }})),
                    right: Box::new(Expr::PopSum(PopSumExpr { pop_sum: vec!["S".into(), "I".into(), "R".into()] })),
                }}),
                metadata: None,
                draw_method: DrawMethod::Poisson, rate_grad: Default::default(), lineage: None,
            },
            Transition {
                rate_state_grad: Default::default(),
                name: "recovery".into(),
                stoichiometry: vec![
                    StoichiometryEntry("I".into(), -1),
                    StoichiometryEntry("R".into(), 1),
                ],
                rate: Expr::BinOp(BinOpWrap { bin_op: BinOpExpr {
                    op: BinOp::Mul,
                    left: Box::new(Expr::Param(ParamExpr { param: "gamma".into() })),
                    right: Box::new(Expr::Pop(PopExpr { pop: "I".into() })),
                }}),
                metadata: None,
                draw_method: DrawMethod::Poisson, rate_grad: Default::default(), lineage: None,
            },
        ],
        noise_processes: vec![],
        ode_equations: vec![],
        time_functions: vec![],
        tables: vec![],
        interventions: vec![],
        observations: vec![],
        bindings: vec![],
        per_eval_bindings: vec![],
        parameters: vec![
            Parameter { name: "beta".into(), value: ir::parameter::ParamValue::Estimated { init: Some(0.3), bounds: Some((0.01, 2.0)), prior: ir::parameter::PriorSpec::Flat }, param_kind: None, param_dim: None },
            Parameter { name: "gamma".into(), value: ir::parameter::ParamValue::Estimated { init: Some(0.1), bounds: Some((0.01, 1.0)), prior: ir::parameter::PriorSpec::Flat }, param_kind: None, param_dim: None },
        ],
        initial_conditions: InitialConditions::constants({
            let mut m = HashMap::new();
            m.insert("S".into(), 990.0);
            m.insert("I".into(), 10.0);
            m
        }),
        output: OutputConfig {
            times: OutputSchedule::AtTimes(vec![0.0, 80.0]),
            trajectory: true,
            observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0, t_end: 80.0,
            dt: Some(1.0), rng_seed: Some(42),
            integrator: Default::default(),
            t_end_anchor: None, t_start_anchor: None,
        },
        presets: vec![],
        model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
        lets: Vec::new(),
    };

    let compiled = CompiledModel::new(model).unwrap();
    let params = compiled.default_params.clone();
    (compiled, params)
}

/// Generate synthetic weekly data from a single simulation.
/// Returns (obs_times, obs_values) for the recovery flow.
fn generate_data(compiled: &CompiledModel, params: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut rng = StatefulRng::new(42);
    let n_int = compiled.int_local_to_global.len();
    let n_tr = compiled.model.transitions.len();
    // Manual forward driver: reads `flow_accumulators`, the per-transition
    // tally, directly. No per-stream `acc` here → 0.
    let mut state = ParticleState::new(n_int, n_tr, 0);
    let (init, _) = compiled.initial_state_mean(params).unwrap();
    state.counts.copy_from_slice(&init.counts);

    let mut scratch = StepScratch::new(compiled);
    let mut real = sim::state::RealState::new(compiled.real_local_to_global.len());
    let mut obs_times = Vec::new();
    let mut obs_values = Vec::new();
    let mut t = 0.0;
    let plan = sim::effect_plan::EffectPlan::build(compiled, params, 0.0, 77.0, sim::effect_plan::FireClock::Grid { dt: 1.0 }, sim::effect_plan::Origin::Init).unwrap();
    while t < 77.0 {
        for _ in 0..7 {
            sim::effects::split_due_batch(compiled, plan.batch_ending_substep(t as u64), &mut scratch.effect_batch);
            step_one(compiled, &mut state.counts, &mut state.flow_accumulators, &mut state.determ_carry, &mut real, params, t, 1.0, None, &mut rng, &mut scratch).unwrap();
            t += 1.0;
        }
        // Project: recovery flow (index 1)
        let cases = state.flow_accumulators[1] as f64;
        obs_times.push(t);
        obs_values.push(cases);
        state.reset_flows();
    }
    (obs_times, obs_values)
}

#[test]
fn test_if2_converges_from_dispersed_start() {
    let (compiled, true_params) = sir_model();
    let (obs_times, obs_values) = generate_data(&compiled, &true_params);

    let compiled = Arc::new(compiled);
    let process = ChainBinomialProcess::new(compiled.clone());
    let obs_model = NegBinFlowObs {
        observations: obs_values,
        obs_times,
        flow_index: 1,
    };

    // Start from dispersed parameters (beta=0.8, gamma=0.3 — wrong by 2-3×)
    let mut start_params = true_params.clone();
    start_params[0] = 0.8;  // beta (true: 0.3)
    start_params[1] = 0.3;  // gamma (true: 0.1)

    let if2_params = vec![
        EstimatedParam {
            name: "beta".into(), index: 0, initial: 0.8,
            transform: Transform::Interval { lo: 0.01, hi: 2.0 },
        },
        EstimatedParam {
            name: "gamma".into(), index: 1, initial: 0.3,
            transform: Transform::Interval { lo: 0.01, hi: 1.0 },
        },
    ];

    let config = IF2Config {
        n_particles: 200,
        n_iterations: 30,
        cooling: sim::inference::if2::CoolingSchedule { fraction: 0.90, target_iters: 50 }, simplex_groups: vec![],
        // Steps in z: natural 0.05 and 0.01 converted once at each box's
        // midpoint, as `build_if2_params_from_specs` converts them.
        steps: vec![
            If2Step::every_observation(ZSd::new(Transform::Interval { lo: 0.01, hi: 2.0 }.step_from_natural(0.05, 0.8)).unwrap()),
            If2Step::every_observation(ZSd::new(Transform::Interval { lo: 0.01, hi: 1.0 }.step_from_natural(0.01, 0.3)).unwrap()),
        ],
        dt: 1.0,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: sim::rng::BinomialAlgorithm::Btpe,
    };

    let result = run_if2(
        &process, &obs_model, &start_params, &if2_params, &config, 42,
    ).unwrap();

    let final_beta = result.mle[0];
    let final_gamma = result.mle[1];

    eprintln!("IF2 converged: beta={:.4}, gamma={:.4}, loglik={:.2}",
        final_beta, final_gamma, result.final_loglik);

    // Should converge toward true values.
    assert!((final_beta - 0.3).abs() < 0.15,
        "IF2 beta={:.3}, expected ~0.3 (started at 0.8)", final_beta);
    assert!((final_gamma - 0.1).abs() < 0.05,
        "IF2 gamma={:.3}, expected ~0.1 (started at 0.3)", final_gamma);

    // Log-likelihood must be finite and better than the first iteration
    let first_ll = result.iterations[0].if2_perturbed_loglik;
    let last_ll = result.final_loglik;
    assert!(last_ll.is_finite(), "final loglik should be finite, got {}", last_ll);
    assert!(last_ll >= first_ll - 5.0,
        "loglik should not degrade: first={:.1}, last={:.1}", first_ll, last_ll);

    // The last few iterations should have stable loglik (not oscillating wildly)
    let tail_lls: Vec<f64> = result.iterations.iter().rev().take(5)
        .map(|it| it.if2_perturbed_loglik).filter(|l| l.is_finite()).collect();
    if tail_lls.len() >= 3 {
        let mean_ll = tail_lls.iter().sum::<f64>() / tail_lls.len() as f64;
        let max_dev = tail_lls.iter().map(|&l| (l - mean_ll).abs()).fold(0.0f64, f64::max);
        assert!(max_dev < 20.0,
            "tail loglik oscillating too much: mean={:.1}, max_dev={:.1}", mean_ll, max_dev);
    }
}

#[test]
fn test_if2_respects_bounds() {
    let (compiled, true_params) = sir_model();
    let (obs_times, obs_values) = generate_data(&compiled, &true_params);

    let compiled = Arc::new(compiled);
    let process = ChainBinomialProcess::new(compiled.clone());
    let obs_model = NegBinFlowObs {
        observations: obs_values,
        obs_times,
        flow_index: 1,
    };

    // Use tight bounds to test enforcement
    let if2_params = vec![
        EstimatedParam {
            name: "beta".into(), index: 0, initial: 0.3,
            transform: Transform::Interval { lo: 0.1, hi: 0.5 },
        },
        EstimatedParam {
            name: "gamma".into(), index: 1, initial: 0.1,
            transform: Transform::Interval { lo: 0.05, hi: 0.2 },
        },
    ];

    let config = IF2Config {
        n_particles: 100,
        n_iterations: 20,
        cooling: sim::inference::if2::CoolingSchedule { fraction: 0.95, target_iters: 50 }, simplex_groups: vec![],
        steps: vec![
            // 0.1 is aggressive: beta would escape without bounds.
            If2Step::every_observation(ZSd::new(0.1).unwrap()),
            If2Step::every_observation(ZSd::new(0.03).unwrap()),
        ],
        dt: 1.0,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: sim::rng::BinomialAlgorithm::Btpe,
    };

    let result = run_if2(
        &process, &obs_model, &true_params, &if2_params, &config, 42,
    ).unwrap();

    // All iterations should have beta in [0.1, 0.5] and gamma in [0.05, 0.2]
    for it in &result.iterations {
        let beta = it.param_means[0];
        let gamma = it.param_means[1];
        assert!((0.1..=0.5).contains(&beta),
            "beta={:.4} outside bounds [0.1, 0.5] at iter {}", beta, it.iteration);
        assert!((0.05..=0.2).contains(&gamma),
            "gamma={:.4} outside bounds [0.05, 0.2] at iter {}", gamma, it.iteration);
    }
}

#[test]
fn test_if2_no_cooling_explores() {
    let (compiled, true_params) = sir_model();
    let (obs_times, obs_values) = generate_data(&compiled, &true_params);

    let compiled = Arc::new(compiled);
    let process = ChainBinomialProcess::new(compiled.clone());
    let obs_model = NegBinFlowObs {
        observations: obs_values,
        obs_times,
        flow_index: 1,
    };

    let if2_params = vec![
        EstimatedParam {
            name: "beta".into(), index: 0, initial: 0.3,
            transform: Transform::Interval { lo: 0.01, hi: 2.0 },
        },
    ];

    // No cooling (cooling_fraction = 1.0) — perturbations don't shrink
    let config = IF2Config {
        n_particles: 100,
        n_iterations: 15,
        cooling: sim::inference::if2::CoolingSchedule { fraction: 1.0, target_iters: 50 }, simplex_groups: vec![],
        steps: vec![If2Step::every_observation(ZSd::new(0.02).unwrap())],
        dt: 1.0,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: sim::rng::BinomialAlgorithm::Btpe,
    };

    let result = run_if2(
        &process, &obs_model, &true_params, &if2_params, &config, 42,
    ).unwrap();

    // With no cooling, beta should still be wandering (not converged tight)
    let betas: Vec<f64> = result.iterations.iter().map(|it| it.param_means[0]).collect();
    let beta_range = betas.iter().cloned().fold(f64::INFINITY, f64::min)
        ..=betas.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let spread = *beta_range.end() - *beta_range.start();

    // Should have noticeable spread (>1% of value) across iterations
    assert!(spread > 0.003,
        "no-cooling beta spread={:.4} — should be wandering, not converging", spread);
}

/// A likelihood that is flat in every parameter: IF2's swarm is then its
/// perturbation kernel alone.
struct FlatObs { obs_times: Vec<f64> }

impl ObservationModel<ParticleState> for FlatObs {
    fn log_likelihood(&self, _state: &ParticleState, _obs_idx: usize, _params: &[f64]) -> f64 { 0.0 }
    fn n_observations(&self) -> usize { self.obs_times.len() }
    fn obs_time(&self, obs_idx: usize) -> f64 { self.obs_times[obs_idx] }
    fn n_streams(&self) -> usize { 1 }
    fn sample(&self, _state: &ParticleState, _obs_idx: usize, _params: &[f64], _rng: &mut StatefulRng) -> Vec<f64> { vec![] }
    fn mean(&self, _state: &ParticleState, _obs_idx: usize, _params: &[f64]) -> Vec<f64> { vec![] }
}

/// IF2's step is fixed in z. A parameter on the interval map over [0, 1] that
/// starts at 0.999 (z = 6.9) and takes a step of 0.1 in z over one uncooled
/// iteration of 10 observations (11 perturbations, one at t = 0) moves by
/// about 0.1·√11 ≈ 0.33 in z, so the swarm stays above 0.99. Converting a
/// natural-scale step at each particle's value would instead divide it by
/// dθ/dz ≈ 1e-3 there: a step of ~100 in z that throws the swarm across the
/// whole interval.
#[test]
fn the_if2_step_is_fixed_in_z_near_an_end() {
    let (compiled, true_params) = sir_model();
    let compiled = Arc::new(compiled);
    let process = ChainBinomialProcess::new(compiled.clone());
    let obs_model = FlatObs { obs_times: (1..=10).map(|t| t as f64).collect() };
    let if2_params = vec![EstimatedParam {
        name: "beta".into(), index: 0, initial: 0.999,
        transform: Transform::Interval { lo: 0.0, hi: 1.0 },
    }];
    let config = IF2Config {
        n_particles: 200,
        n_iterations: 1,
        cooling: sim::inference::if2::CoolingSchedule { fraction: 1.0, target_iters: 50 }, simplex_groups: vec![],
        steps: vec![If2Step::every_observation(ZSd::new(0.1).unwrap())],
        dt: 1.0,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: sim::rng::BinomialAlgorithm::Btpe,
    };
    let result = run_if2(&process, &obs_model, &true_params, &if2_params, &config, 7).unwrap();
    let mean = result.iterations[0].param_means[0];
    assert!(mean > 0.99, "the swarm left the end it started at: mean {mean}");
}

// ── Transform tests ─────────────────────────────────────────────────────

#[test]
fn log_transform_clamps_to_bounds() {
    let param = EstimatedParam {
        name: "test".into(), index: 0, initial: 1.0,
        transform: Transform::for_domain(0.01, 100.0, true).expect("domain"),
    };
    // Extreme positive z → exp(z) → clamped to hi
    assert_eq!(param.from_transformed(1000.0), 100.0);
    // Extreme negative z → exp(z) → clamped to lo
    assert_eq!(param.from_transformed(-1000.0), 0.01);
    // Normal z → within bounds
    let v = param.from_transformed(1.0); // e^1 ≈ 2.718
    assert!(v > 0.01 && v < 100.0);
}

#[test]
fn logit_transform_enforces_bounds() {
    let param = EstimatedParam {
        name: "test".into(), index: 0, initial: 0.5,
        transform: Transform::Interval { lo: 0.0, hi: 1.0 },
    };
    // Any z → result in [lo, hi] (saturates at bounds for extreme z)
    let v1 = param.from_transformed(100.0);
    let v2 = param.from_transformed(-100.0);
    let v3 = param.from_transformed(0.0);
    assert!((0.0..=1.0).contains(&v1), "logit(100) = {} not in [0,1]", v1);
    assert!((0.0..=1.0).contains(&v2), "logit(-100) = {} not in [0,1]", v2);
    assert!((v3 - 0.5).abs() < 1e-10, "logit(0) should be 0.5, got {}", v3);
    // Moderate z → strictly interior
    let v4 = param.from_transformed(2.0);
    assert!(v4 > 0.01 && v4 < 0.99, "logit(2) = {} should be interior", v4);
}

#[test]
fn log_round_trip_within_bounds() {
    let param = EstimatedParam {
        name: "test".into(), index: 0, initial: 5.0,
        transform: Transform::for_domain(0.001, 1000.0, true).expect("domain"),
    };
    for &x in &[0.0011, 0.01, 1.0, 10.0, 100.0, 999.0] {
        let z = param.to_transformed(x);
        let back = param.from_transformed(z);
        assert!((back - x).abs() < 1e-10 * x, "round-trip failed: {} → {} → {}", x, z, back);
    }
    // A value on an end has no finite coordinate and is moved inward, to
    // within 1e-9 relative of the end.
    for &x in &[0.001, 1000.0] {
        let back = param.from_transformed(param.to_transformed(x));
        assert!(back != x && (back - x).abs() < 1e-8 * x, "{x} → {back}");
    }
}

#[test]
fn logit_round_trip() {
    let param = EstimatedParam {
        name: "test".into(), index: 0, initial: 0.5,
        transform: Transform::Interval { lo: 0.0, hi: 1.0 },
    };
    for &x in &[0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99] {
        let z = param.to_transformed(x);
        let back = param.from_transformed(z);
        assert!((back - x).abs() < 1e-8, "round-trip failed: {} → {} → {}", x, z, back);
    }
}

#[test]
fn scaled_logit_round_trip() {
    // Logit on [0.01, 0.10] — the s0 case
    let param = EstimatedParam {
        name: "s0".into(), index: 0, initial: 0.03,
        transform: Transform::Interval { lo: 0.01, hi: 0.10 },
    };
    for &x in &[0.015, 0.03, 0.05, 0.08, 0.095] {
        let z = param.to_transformed(x);
        let back = param.from_transformed(z);
        assert!((back - x).abs() < 1e-8, "scaled logit round-trip: {} → {} → {}", x, z, back);
    }
}

// ── Cooling schedule regression tests ──────────────────────────────────

/// Verify cooling schedule matches pomp's cooling.fraction.50 semantics.
#[test]
fn cooling_cf50_matches_pomp_semantics() {
    let cf50 = 0.05_f64;
    let target_iters = 50_usize;
    let n_obs = 100_usize;

    let total_target_steps = target_iters as f64 * n_obs as f64;
    let per_step = cf50.powf(2.0 / total_target_steps);

    let steps_halfway = (target_iters / 2) * (1 + n_obs);
    let cooling_halfway = per_step.powi(steps_halfway as i32);

    let ratio = cooling_halfway / cf50;
    assert!(ratio > 0.8 && ratio < 1.0,
        "halfway cooling should be close to cf50={}: got {:.6} (ratio={:.4})",
        cf50, cooling_halfway, ratio);

    let steps_full = target_iters * (1 + n_obs);
    let cooling_full = per_step.powi(steps_full as i32);
    let expected_full = cf50 * cf50;
    let ratio_full = cooling_full / expected_full;
    assert!(ratio_full > 0.5 && ratio_full < 1.0,
        "full cooling should be close to cf50²={:.6}: got {:.6} (ratio={:.4})",
        expected_full, cooling_full, ratio_full);
}

#[test]
fn cooling_per_step_valid_range() {
    for &cf50 in &[0.01_f64, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99] {
        for &n_obs in &[10, 50, 100, 500] {
            for &target_iters in &[30, 50, 100] {
                let total = target_iters as f64 * n_obs as f64;
                let per_step = cf50.powf(2.0 / total);
                assert!(per_step > 0.0 && per_step < 1.0,
                    "per_step={} for cf50={}, n_obs={}, target_iters={}",
                    per_step, cf50, n_obs, target_iters);
                assert!(per_step > 0.9,
                    "per_step={} suspiciously aggressive for cf50={}, n_obs={}, target_iters={}",
                    per_step, cf50, n_obs, target_iters);
            }
        }
    }
}

#[test]
fn cooling_fraction_1_means_no_cooling() {
    let per_step = 1.0_f64.powf(2.0 / (50.0 * 100.0));
    assert_eq!(per_step, 1.0, "cf50=1.0 should give per_step=1.0");
}

#[test]
fn cooling_decreases_monotonically() {
    let cf50 = 0.05_f64;
    let n_obs = 50_usize;
    let target_iters = 50_usize;
    let per_step = cf50.powf(2.0 / (target_iters as f64 * n_obs as f64));

    let mut prev = 1.0_f64;
    for iter in 0..100 {
        let global_step = iter * (1 + n_obs);
        let cooling_now = per_step.powi(global_step as i32);
        assert!(cooling_now <= prev + 1e-15,
            "cooling not monotonically decreasing at iter {}: {} > {}",
            iter, cooling_now, prev);
        assert!(cooling_now >= 0.0, "cooling went negative at iter {}", iter);
        prev = cooling_now;
    }
}

/// gh#747: the sampler named on `SMCConfig` / `IF2Config` is the one the
/// particles draw with. Same seed, same everything, only the sampler differs:
/// the log-likelihoods must differ (BTRS accepts different values from the same
/// stream) and each must reproduce itself. The SIR epidemic puts infection draws
/// at `n·p ≥ 10`, where the two samplers diverge; below that both route to
/// the same BINV code, so a pure-death model at small `n` could not tell them
/// apart. Mutation check: hard-wiring `Btpe` back into `bootstrap_filter` (or
/// `run_if2`) makes the pair equal and fails these.
fn sir_pf_loglik(binomial: sim::rng::BinomialAlgorithm) -> f64 {
    let (compiled, params) = sir_model();
    let (obs_times, observations) = generate_data(&compiled, &params);
    let process = ChainBinomialProcess::new(Arc::new(compiled));
    let obs_model = NegBinFlowObs { observations, obs_times, flow_index: 1 };
    let config = sim::inference::traits::SMCConfig {
        n_particles: 200, dt: 1.0, t_start: 0.0, skip_first_obs_from_loglik: false,
        record_ancestry: false, path_recording: Default::default(), record_prequential: false, record_predictions: false, record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET, binomial,
    };
    sim::inference::particle_filter::bootstrap_filter(&process, &obs_model, &params, &config, 7)
        .unwrap().log_likelihood
}

#[test]
fn the_binomial_sampler_reaches_the_bootstrap_filter() {
    use sim::rng::BinomialAlgorithm::{Btpe, Btrs};
    let (btpe, btrs) = (sir_pf_loglik(Btpe), sir_pf_loglik(Btrs));
    assert!(btpe.is_finite() && btrs.is_finite(), "btpe {btpe}, btrs {btrs}");
    assert_ne!(btpe.to_bits(), btrs.to_bits(),
        "the filter returned the same loglik under both samplers ({btpe}) — the \
         config's `binomial` is not reaching the particle draws");
    assert_eq!(btrs.to_bits(), sir_pf_loglik(Btrs).to_bits(), "btrs must reproduce itself");
}

fn sir_if2_final_loglik(binomial: sim::rng::BinomialAlgorithm) -> f64 {
    let (compiled, params) = sir_model();
    let (obs_times, observations) = generate_data(&compiled, &params);
    let process = ChainBinomialProcess::new(Arc::new(compiled));
    let obs_model = NegBinFlowObs { observations, obs_times, flow_index: 1 };
    let if2_params = vec![EstimatedParam {
        name: "beta".into(), index: 0, initial: params[0],
        transform: Transform::Interval { lo: 0.01, hi: 2.0 },
    }];
    let config = IF2Config {
        n_particles: 100, n_iterations: 2,
        cooling: sim::inference::if2::CoolingSchedule { fraction: 0.9, target_iters: 50 },
        simplex_groups: vec![],
        steps: vec![If2Step::every_observation(ZSd::new(Transform::Interval { lo: 0.01, hi: 2.0 }.step_from_natural(0.02, params[0])).unwrap())], dt: 1.0, t_start: 0.0, skip_first_obs_from_loglik: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET, binomial,
    };
    run_if2(&process, &obs_model, &params, &if2_params, &config, 7).unwrap().final_loglik
}

#[test]
fn the_binomial_sampler_reaches_if2() {
    use sim::rng::BinomialAlgorithm::{Btpe, Btrs};
    let (btpe, btrs) = (sir_if2_final_loglik(Btpe), sir_if2_final_loglik(Btrs));
    assert!(btpe.is_finite() && btrs.is_finite(), "btpe {btpe}, btrs {btrs}");
    assert_ne!(btpe.to_bits(), btrs.to_bits(),
        "IF2 returned the same loglik under both samplers ({btpe}) — the config's \
         `binomial` is not reaching the particle draws");
    assert_eq!(btrs.to_bits(), sir_if2_final_loglik(Btrs).to_bits(), "btrs must reproduce itself");
}

// ── PR 2: IF2 DeathMask general regression tests ──────────────────────────

mod death_mask_tests {
    use super::*;
    use sim::error::{CollapseKind, PFDegenerateKind, SimError};
    use sim::inference::traits::ProcessModel;

    /// Minimal synthetic process with controllable per-particle failures,
    /// non-assimilating stop tracking, and custom `validate_params`.
    struct ControlledFailureProcess {
        /// Fail with a per-particle-recoverable error when `params[0] > kill_above`.
        kill_above: f64,
        /// If `Some(t_fail)`, fail with a structural error (`GammaDrawOverflow`)
        /// at `t >= t_fail`.
        structural_at_t: Option<f64>,
        /// If `Some((lo, hi))`, `validate_params` rejects `lo < params[0] < hi`
        /// (a non-convex hole so valid particles can average into an infeasible MLE).
        infeasible_mean_band: Option<(f64, f64)>,
    }

    impl ProcessModel for ControlledFailureProcess {
        type State = ParticleState;
        type Scratch = ();

        fn n_compartments(&self) -> usize { 1 }
        fn n_transitions(&self) -> usize { 1 }

        fn initial_state_draw(
            &self,
            _params: &[f64],
            _rng: &mut StatefulRng,
        ) -> Result<ParticleState, SimError> {
            let mut s = ParticleState::new(1, 1, 0);
            s.counts[0] = 0; // counts[0] records how many steps this particle took
            Ok(s)
        }

        fn step(
            &self,
            state: &mut ParticleState,
            params: &[f64],
            t: f64,
            _dt: f64,
            _staged: Option<&sim::resolved_expr::StagedEval>,
            _rng: &mut StatefulRng,
            _scratch: &mut (),
            _due_effects: &[usize],
        ) -> Result<(), SimError> {
            if let Some(tf) = self.structural_at_t {
                if t >= tf {
                    return Err(SimError::GammaDrawOverflow { shape: 1e-6, scale: 1e305 });
                }
            }
            if params[0] > self.kill_above {
                // Mark a sentinel in `counts[0]` before dying: if this dead
                // trajectory is ever resumed without resampling, `step` will
                // observe `counts[0] == -999` and panic!
                state.counts[0] = -999;
                return Err(SimError::NumericalCollapse { kind: CollapseKind::DivByZero, t });
            }
            assert_ne!(
                state.counts[0], -999,
                "dead particle resumed propagation at t={t} without being replaced by resampling!"
            );
            state.counts[0] += 1;
            Ok(())
        }

        fn new_scratch(&self) {}

        fn validate_params(&self, params: &[f64], _t: f64, _dt: f64) -> Result<(), SimError> {
            if let Some((lo, hi)) = self.infeasible_mean_band {
                if params[0] > lo && params[0] < hi {
                    return Err(SimError::InvalidNoiseAllocation {
                        process: "synthetic".into(),
                        reason: sim::error::NoiseAllocationError::RowSumMismatch {
                            output: "out0".into(),
                            sum: 1.5,
                        },
                    });
                }
            }
            Ok(())
        }
    }

    struct SparseAssimObs {
        times: Vec<f64>,
        assimilates: Vec<bool>,
    }

    impl ObservationModel<ParticleState> for SparseAssimObs {
        fn log_likelihood(&self, state: &ParticleState, obs_idx: usize, params: &[f64]) -> f64 {
            assert_ne!(
                state.counts[0], -999,
                "dead particle was scored at obs_idx={obs_idx} instead of receiving -inf!"
            );
            // Smooth Gaussian preference around params[0] = 0.2
            let d = params[0] - 0.2;
            -0.5 * d * d / (0.1 * 0.1)
        }
        fn n_observations(&self) -> usize { self.times.len() }
        fn obs_time(&self, obs_idx: usize) -> f64 { self.times[obs_idx] }
        fn assimilates_at(&self, obs_idx: usize) -> bool { self.assimilates[obs_idx] }
        fn n_streams(&self) -> usize { 1 }
        fn sample(&self, _: &ParticleState, _: usize, _: &[f64], _: &mut StatefulRng) -> Vec<f64> { vec![] }
        fn mean(&self, _: &ParticleState, _: usize, _: &[f64]) -> Vec<f64> { vec![] }
    }

    fn base_config(n_particles: usize, n_iterations: usize, sd: f64) -> (Vec<EstimatedParam>, IF2Config) {
        let ep = vec![EstimatedParam {
            name: "theta".into(),
            index: 0,
            initial: 0.4,
            transform: Transform::Identity,
        }];
        let cfg = IF2Config {
            n_particles,
            n_iterations,
            cooling: sim::inference::if2::CoolingSchedule { fraction: 0.9, target_iters: 50 },
            simplex_groups: vec![],
            steps: vec![If2Step::every_observation(ZSd::new(sd).unwrap())],
            dt: 1.0,
            t_start: 0.0,
            skip_first_obs_from_loglik: false,
            max_substeps: sim::inference::degeneracy::ITER_BUDGET,
            binomial: sim::rng::BinomialAlgorithm::Btpe,
        };
        (ep, cfg)
    }

    /// Deaths in a non-assimilating window persist across subsequent
    /// non-assimilating windows (never resumed, never scored), are replaced
    /// upon resampling at the next assimilation event, and leave all
    /// diagnostics finite.
    #[test]
    fn if2_death_persists_across_non_assimilating_windows_and_clears_on_resample() {
        let process = ControlledFailureProcess {
            kill_above: 0.45,
            structural_at_t: None,
            infeasible_mean_band: None,
        };
        // Windows 0 and 1 do NOT assimilate; window 2 assimilates; window 3
        // does not; window 4 assimilates.
        let obs = SparseAssimObs {
            times: vec![2.0, 4.0, 6.0, 8.0, 10.0],
            assimilates: vec![false, false, true, false, true],
        };
        let (ep, cfg) = base_config(80, 3, 0.25);
        let res = run_if2(&process, &obs, &[0.4], &ep, &cfg, 123).unwrap();
        assert!(
            res.iterations.iter().any(|it| it.n_dead_particles > 0),
            "expected some perturbed particles to exceed kill_above and die recoverably"
        );
        for it in &res.iterations {
            assert!(it.param_means[0].is_finite(), "param_means must be finite");
            for d in &it.param_diag {
                assert!(d.weighted_var_ratio.is_finite(), "wvr must be finite: {d:?}");
                assert!(d.q_ratio.is_finite(), "q_ratio must be finite: {d:?}");
            }
        }
        assert!(res.mle[0] <= 0.45, "surviving swarm mean {} must stay in valid region", res.mle[0]);
    }

    /// When every particle dies (even during a non-assimilating window), IF2
    /// bails cleanly with `PFDegenerate(AllParticlesDead)`.
    #[test]
    fn if2_all_particles_dead_bails_with_all_particles_dead() {
        let process = ControlledFailureProcess {
            kill_above: -10.0, // every particle dies on the first window
            structural_at_t: None,
            infeasible_mean_band: None,
        };
        let obs = SparseAssimObs {
            times: vec![2.0, 4.0],
            assimilates: vec![false, true],
        };
        let (ep, cfg) = base_config(20, 1, 0.05);
        let err = match run_if2(&process, &obs, &[0.4], &ep, &cfg, 7) {
            Err(e) => e,
            Ok(_) => panic!("expected AllParticlesDead error"),
        };
        assert!(
            matches!(err, SimError::PFDegenerate { kind: PFDegenerateKind::AllParticlesDead, .. }),
            "expected AllParticlesDead, got {err:?}"
        );
    }

    /// A structural error (such as stochastic `GammaDrawOverflow`) is NOT
    /// absorbed by `DeathMask` and propagates immediately.
    #[test]
    fn if2_structural_error_is_not_absorbed_by_death_mask() {
        let process = ControlledFailureProcess {
            kill_above: 1e9,
            structural_at_t: Some(1.0),
            infeasible_mean_band: None,
        };
        let obs = SparseAssimObs {
            times: vec![3.0],
            assimilates: vec![true],
        };
        let (ep, cfg) = base_config(20, 1, 0.05);
        let err = match run_if2(&process, &obs, &[0.4], &ep, &cfg, 7) {
            Err(e) => e,
            Ok(_) => panic!("expected GammaDrawOverflow error"),
        };
        assert!(matches!(err, SimError::GammaDrawOverflow { .. }), "got {err:?}");
    }

    /// Final swarm-mean validation: when individual particles are valid on
    /// either side of a non-convex hole (`validate_params` rejects `(0.1, 0.9)`
    /// while accepting `<= 0.1` and `>= 0.9`), an infeasible swarm mean is
    /// refused explicitly rather than silently returned or projected.
    #[test]
    fn if2_rejects_infeasible_final_swarm_mean() {
        // Every individual particle at 0.0 or 1.0 is valid, and observation
        // likelihood is symmetric around 0.5 so the swarm stays bimodal and
        // its mean lands inside (0.1, 0.9), failing final `validate_params`.
        struct BimodalHoleProcess;
        impl ProcessModel for BimodalHoleProcess {
            type State = ParticleState;
            type Scratch = ();
            fn n_compartments(&self) -> usize { 1 }
            fn n_transitions(&self) -> usize { 1 }
            fn initial_state_draw(&self, _: &[f64], _: &mut StatefulRng) -> Result<ParticleState, SimError> {
                Ok(ParticleState::new(1, 1, 0))
            }
            fn step(
                &self, _: &mut ParticleState, _: &[f64], _: f64, _: f64,
                _: Option<&sim::resolved_expr::StagedEval>, _: &mut StatefulRng, _: &mut (), _: &[usize],
            ) -> Result<(), SimError> { Ok(()) }
            fn new_scratch(&self) {}
            fn validate_params(&self, params: &[f64], _t: f64, _dt: f64) -> Result<(), SimError> {
                if params[0] > 0.25 && params[0] < 0.75 {
                    return Err(SimError::InvalidNoiseAllocation {
                        process: "hole".into(),
                        reason: sim::error::NoiseAllocationError::RowSumMismatch {
                            output: "o".into(),
                            sum: 2.0,
                        },
                    });
                }
                Ok(())
            }
        }
        struct SymmetricBimodalObs;
        impl ObservationModel<ParticleState> for SymmetricBimodalObs {
            fn log_likelihood(&self, _: &ParticleState, _: usize, params: &[f64]) -> f64 {
                // Equal peaks at 0.0 and 1.0.
                let d0 = (params[0] - 0.0).abs();
                let d1 = (params[0] - 1.0).abs();
                let d = d0.min(d1);
                -0.5 * (d / 0.15).powi(2)
            }
            fn n_observations(&self) -> usize { 1 }
            fn obs_time(&self, _: usize) -> f64 { 1.0 }
            fn n_streams(&self) -> usize { 1 }
            fn sample(&self, _: &ParticleState, _: usize, _: &[f64], _: &mut StatefulRng) -> Vec<f64> { vec![] }
            fn mean(&self, _: &ParticleState, _: usize, _: &[f64]) -> Vec<f64> { vec![] }
        }
        let ep = vec![EstimatedParam {
            name: "theta".into(), index: 0, initial: 0.5,
            transform: Transform::Identity,
        }];
        let cfg = IF2Config {
            n_particles: 200, n_iterations: 1,
            cooling: sim::inference::if2::CoolingSchedule { fraction: 0.9, target_iters: 50 },
            simplex_groups: vec![],
            steps: vec![If2Step::every_observation(ZSd::new(0.6).unwrap())],
            dt: 1.0, t_start: 0.0, skip_first_obs_from_loglik: false,
            max_substeps: sim::inference::degeneracy::ITER_BUDGET,
            binomial: sim::rng::BinomialAlgorithm::Btpe,
        };
        let err = match run_if2(&BimodalHoleProcess, &SymmetricBimodalObs, &[0.5], &ep, &cfg, 42) {
            Err(e) => e,
            Ok(_) => panic!("expected final swarm-mean validation error"),
        };
        assert!(
            matches!(err, SimError::Validation(ref msg) if msg.contains("final swarm-mean")),
            "expected final swarm-mean validation error, got {err:?}"
        );
    }
}
