//! Tests for intervention application, including that FractionTransfer uses floor, not round.

use std::collections::HashMap;
use ir::{
    expr::{ConstExpr, Expr},
    intervention::{Action, FractionTransfer, Intervention, InterventionSchedule},
    model::{Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule, SimulationConfig},
    Model,
    parameter::Parameter,
};
use sim::{
    compiled_model::CompiledModel,
    state::{IntState, RealState},
};

fn int_comp(name: &str) -> Compartment {
    Compartment { name: name.into(), kind: CompartmentKind::Integer }
}

/// Test adapter: apply the scheduled interventions the run's effect plan fires
/// at boundary `t`.
#[allow(clippy::too_many_arguments)]
fn apply_interventions_at(
    t: f64,
    model: &CompiledModel,
    plan: &sim::effect_plan::EffectPlan,
    t_start: f64,
    dt: f64,
    int_s: &mut sim::state::IntState,
    real_s: &mut sim::state::RealState,
    params: &[f64],
) -> Result<bool, sim::error::SimError> {
    let mut batch = sim::schedule::EffectBatch::default();
    sim::effects::split_due_batch(model, &plan_batch_at(plan, t_start, t), &mut batch);
    sim::intervention::apply_effect_batch(t, model, &batch.intervention_idx, dt, int_s, real_s, params)
}

/// The batch an [`EffectPlan`] fires at the boundary `t` of a walk from
/// `t_start` (the origin batch at `t_start` itself).
fn plan_batch_at(plan: &sim::effect_plan::EffectPlan, t_start: f64, t: f64) -> Vec<usize> {
    if (t - t_start).abs() < 1e-9 {
        return plan.at_origin().to_vec();
    }
    plan.times().iter().position(|&x| (x - t).abs() < 1e-9).map_or(Vec::new(), |i| plan.batch(i).to_vec())
}

/// A Grid plan for `model` over `[t_start, t_end]` at step `dt`.
fn grid_plan(model: &CompiledModel, t_start: f64, t_end: f64, dt: f64) -> sim::effect_plan::EffectPlan {
    sim::effect_plan::EffectPlan::build(
        model, &model.default_params, t_start, t_end,
        sim::effect_plan::FireClock::Grid { dt }, sim::effect_plan::Origin::Init,
    )
    .unwrap()
}

fn minimal_model_with_interventions(
    compartments: Vec<Compartment>,
    params: Vec<Parameter>,
    interventions: Vec<Intervention>,
) -> Model {
    Model {
        constants: vec![],
        derived_compartments: vec![],
        reparameterizations: vec![],
        ic_grad: Default::default(),
        name: "test".into(),
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None,
        origin: None, origin_rata_die: None,
        compartments,
        transitions: vec![],
        noise_processes: vec![],
        ode_equations: vec![],
        time_functions: vec![],
        tables: vec![],
        interventions,
        observations: vec![],
        bindings: vec![],
        per_eval_bindings: vec![],
        parameters: params,
        initial_conditions: InitialConditions::default(),
        output: OutputConfig {
            times: OutputSchedule::AtTimes(vec![0.0]),
            trajectory: true,
            observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0,
            t_end: 100.0,
            dt: None,
            rng_seed: Some(42),
            integrator: Default::default(),
            t_end_anchor: None, t_start_anchor: None,
        },
        presets: vec![],
        model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
        lets: Vec::new(),
    }
}

/// FractionTransfer uses floor, not round.
/// source=1, fraction=0.6: floor(0.6) = 0, round(0.6) = 1.
/// This test ensures we transfer 0 (floor), not 1 (round).
#[test]
fn test_fraction_transfer_uses_floor_not_round() {
    let intervention = Intervention {
        name: "test_iv".into(),
        base_name: None,
        fire: ir::intervention::FireSource::Scheduled(InterventionSchedule::AtTimes(vec![30.0])),
        kind: ir::intervention::InterventionKind::Scenario, actions: vec![
            Action::FractionTransfer(FractionTransfer {
                src: "S".into(),
                dst: Some("V".into()),
                fraction: Expr::Const(ConstExpr { value: 0.6 }),
                fraction_grad: Default::default(),
            }),
        ],
        schedule_sources: vec![],
    };

    let model = CompiledModel::new(minimal_model_with_interventions(
        vec![int_comp("S"), int_comp("V")],
        vec![],
        vec![intervention],
    )).unwrap();

    let mut int_s = IntState::from_vec(vec![1, 0]); // S=1, V=0
    let mut real_s = RealState::new(0);

    let plan = grid_plan(&model, 0.0, 100.0, 1.0);
    apply_interventions_at(30.0, &model, &plan, 0.0, 1.0, &mut int_s, &mut real_s, &[]).unwrap();

    // floor(1 * 0.6) = floor(0.6) = 0: no transfer should happen
    assert_eq!(int_s.counts[0], 1, "S should remain 1 (no transfer)");
    assert_eq!(int_s.counts[1], 0, "V should remain 0 (no transfer)");
}

/// Sanity check: fraction=0.8, source=5 → floor(5*0.8) = floor(4.0) = 4 transferred.
#[test]
fn test_fraction_transfer_floor_larger() {
    let intervention = Intervention {
        name: "test_iv".into(),
        base_name: None,
        fire: ir::intervention::FireSource::Scheduled(InterventionSchedule::AtTimes(vec![30.0])),
        kind: ir::intervention::InterventionKind::Scenario, actions: vec![
            Action::FractionTransfer(FractionTransfer {
                src: "S".into(),
                dst: Some("V".into()),
                fraction: Expr::Const(ConstExpr { value: 0.8 }),
                fraction_grad: Default::default(),
            }),
        ],
        schedule_sources: vec![],
    };

    let model = CompiledModel::new(minimal_model_with_interventions(
        vec![int_comp("S"), int_comp("V")],
        vec![],
        vec![intervention],
    )).unwrap();

    let mut int_s = IntState::from_vec(vec![5, 0]); // S=5, V=0
    let mut real_s = RealState::new(0);

    let plan = grid_plan(&model, 0.0, 100.0, 1.0);
    apply_interventions_at(30.0, &model, &plan, 0.0, 1.0, &mut int_s, &mut real_s, &[]).unwrap();

    // floor(5 * 0.8) = floor(4.0) = 4
    assert_eq!(int_s.counts[0], 1, "S should be 1 after 4 transferred");
    assert_eq!(int_s.counts[1], 4, "V should be 4 after transfer");
}

/// Regression test for chain_binomial firing a scheduled intervention twice
/// per firing time: once in `step_one` at t+dt, once in
/// `run_chain_binomial` after `t += dt`. Two fires make the retained fraction
/// (1-f)², so a 50% transfer on S=1000 leaves S=250 instead of 500.
/// See docs/dev/incidents/2026-04-17-chain-binomial-double-fire.md.
#[test]
fn chain_binomial_fires_scheduled_intervention_exactly_once() {
    use sim::{
        config::{ChainBinomialConfig, SimConfig},
        simulate::Simulate,
        ChainBinomialSim,
    };
    use ir::intervention::InterventionSchedule;

    let intervention = Intervention {
        name: "sia".into(),
        base_name: None,
        fire: ir::intervention::FireSource::Scheduled(InterventionSchedule::AtTimes(vec![10.0])),
        kind: ir::intervention::InterventionKind::Scenario,
        actions: vec![Action::FractionTransfer(FractionTransfer {
            src: "S".into(),
            dst: Some("V".into()),
            fraction: Expr::Const(ConstExpr { value: 0.5 }),
            fraction_grad: Default::default(),
        })],
        schedule_sources: vec![],
    };

    // Build a model with a known starting state (S=1000, V=0) and
    // outputs at every integer t so we can observe the post-firing state.
    let mut init = HashMap::new();
    init.insert("S".to_string(), 1000.0);
    init.insert("V".to_string(), 0.0);
    let model = Model {
        constants: vec![],
        derived_compartments: vec![],
        reparameterizations: vec![],
        ic_grad: Default::default(),
        name: "double_fire_regression".into(),
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None, origin: None, origin_rata_die: None,
        compartments: vec![int_comp("S"), int_comp("V")],
        transitions: vec![],
        noise_processes: vec![],
        ode_equations: vec![],
        time_functions: vec![],
        tables: vec![],
        observations: vec![],
        bindings: vec![],
        per_eval_bindings: vec![],
        parameters: vec![],
        initial_conditions: InitialConditions::constants(init),
        output: OutputConfig {
            times: OutputSchedule::AtTimes((0..=20).map(|t| t as f64).collect()),
            trajectory: true, observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0, t_end: 20.0,
            dt: Some(1.0), rng_seed: Some(42),
            integrator: Default::default(),
            t_end_anchor: None, t_start_anchor: None,
        },
        interventions: vec![intervention],
        presets: vec![],
        model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
        lets: Vec::new(),
    };
    let compiled = CompiledModel::new(model).unwrap();
    let params = compiled.default_params.clone();

    let cfg = SimConfig::ChainBinomial(ChainBinomialConfig {
        t_start: 0.0, t_end: 20.0, dt: 1.0,
        binomial: sim::rng::BinomialAlgorithm::Btpe,
    });
    let traj = ChainBinomialSim.run(&compiled, &params, 42, &cfg).unwrap();

    let s_after = traj.snapshots.iter()
        .find(|s| s.t >= 15.0)
        .expect("trajectory should reach t=15")
        .int_state.counts[0];
    assert_eq!(s_after, 500,
        "one 50% fractional transfer must leave S=500; double-firing would \
         give S=250 (got S={})", s_after);
}
