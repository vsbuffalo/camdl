//! Regression tests for gh#1447: `@ deterministic(rate)` under chain-binomial
//! maintains a per-transition fractional carry (`DETERM_CARRY_INIT = 0.5`) so
//! low-rate deterministic transitions (`rate * dt < 0.5`) do not vanish under
//! step-size refinement, and carry state travels consistently across forward
//! simulation, resume/splicing, bootstrap filtering, IF2, and PGAS.

use std::collections::HashMap;
use std::sync::Arc;

use ir::{
    expr::{
        BinOp, BinOpExpr, BinOpWrap, ConstExpr, Expr, ParamExpr, PopExpr, ProjectedExpr, TimeExpr,
        UnOp, UnOpExpr, UnOpWrap,
    },
    model::{
        Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule,
        RegularOutputSchedule, SimulationConfig,
    },
    observation::{
        ColumnRole, Likelihood, NormalLikelihood, ObsColumn, ObservationModel as IrObs,
        ObservationSchedule, Projection,
    },
    parameter::{ParamKind, ParamValue, Parameter, PriorSpec},
    transition::{DrawMethod, StoichiometryEntry, Transition},
    Diffable, Model,
};
use sim::{
    chain_binomial::{
        deterministic_step_count, run_chain_binomial, run_chain_binomial_with_observer, step_one,
        Resume, StartState, StepScratch, DETERM_CARRY_INIT,
    },
    compiled_model::CompiledModel,
    config::{ChainBinomialConfig, OdeConfig, SimConfig},
    inference::{
        bootstrap_filter, dense_cells,
        if2::{run_if2, CoolingSchedule, EstimatedParam, IF2Config, If2Step, Transform, ZSd},
        multi_stream_obs::{StreamProjection, StreamSpec},
        particle_filter::Observation,
        pgas::{
            build_obs_at_substep, complete_data_loglik, csmc_as, pgas_effect_plan,
            simulate_reference,
        },
        pgas_grad::{complete_data_loglik_grad, resolve_rate_grad_for_run},
        pgas_init::{unconditional_smc_pass, UnconditionalPass},
        traits::SMCConfig,
        BoundObs, ChainBinomialProcess, MultiStreamObsModel,
    },
    rng::{BinomialAlgorithm, StatefulRng},
    simulate::Simulate,
    state::{RealState, Trajectory},
    OdeSim,
};

fn param(name: &str) -> Expr {
    Expr::Param(ParamExpr { param: name.into() })
}

fn pop(name: &str) -> Expr {
    Expr::Pop(PopExpr { pop: name.into() })
}

fn c(value: f64) -> Expr {
    Expr::Const(ConstExpr { value })
}

fn bin(op: BinOp, left: Expr, right: Expr) -> Expr {
    Expr::BinOp(BinOpWrap {
        bin_op: BinOpExpr { op, left: Box::new(left), right: Box::new(right) },
    })
}

fn un(op: UnOp, arg: Expr) -> Expr {
    Expr::UnOp(UnOpWrap { un_op: UnOpExpr { op, arg: Box::new(arg) } })
}

fn fixed(name: &str, value: f64) -> Parameter {
    Parameter { name: name.into(), value: ParamValue::Fixed { value }, param_kind: None, param_dim: None }
}

fn est(name: &str, init: f64, lo: f64, hi: f64) -> Parameter {
    Parameter {
        name: name.into(),
        value: ParamValue::Estimated {
            init: Some(init),
            bounds: Some((lo, hi)),
            prior: PriorSpec::Flat,
        },
        param_kind: None,
        param_dim: None,
    }
}

fn ir_normal_incidence(name: &str, transition: &str, sd: f64) -> IrObs {
    IrObs {
        name: name.into(),
        source: name.into(),
        columns: vec![
            ObsColumn { name: "time".into(), role: ColumnRole::Time },
            ObsColumn { name: name.into(), role: ColumnRole::Value(ParamKind::Count) },
        ],
        scored: name.into(),
        emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
        stratum: vec![],
        covers: None,
        projection: Projection::CumulativeFlow(transition.into()),
        projection_state_grad: Default::default(),
        projection_flow_grad: Default::default(),
        likelihood: Likelihood::Normal(NormalLikelihood {
            mean: Diffable::new(Expr::Projected(ProjectedExpr { projected: () })),
            sd: Diffable::new(c(sd)),
        }),
    }
}

fn build_model(
    name: &str,
    comps: &[&str],
    transitions: Vec<Transition>,
    parameters: Vec<Parameter>,
    init: &[(&str, f64)],
    t_end: f64,
    output_step: f64,
    observations: Vec<IrObs>,
) -> Model {
    Model {
        constants: vec![],
        derived_compartments: vec![],
        reparameterizations: vec![],
        ic_grad: Default::default(),
        name: name.into(),
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None,
        origin: None,
        origin_rata_die: None,
        compartments: comps
            .iter()
            .map(|nm| Compartment { name: (*nm).into(), kind: CompartmentKind::Integer })
            .collect(),
        transitions,
        noise_processes: vec![],
        ode_equations: vec![],
        time_functions: vec![],
        tables: vec![],
        interventions: vec![],
        observations,
        bindings: vec![],
        per_eval_bindings: vec![],
        parameters,
        initial_conditions: InitialConditions::constants(
            init.iter().map(|(k, v)| ((*k).into(), *v)).collect::<HashMap<String, f64>>(),
        ),
        output: OutputConfig {
            times: OutputSchedule::Regular(RegularOutputSchedule { start: 0.0, step: output_step }),
            trajectory: true,
            observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0,
            t_end,
            dt: Some(1.0),
            rng_seed: Some(1),
            integrator: Default::default(),
            t_end_anchor: None,
            t_start_anchor: None,
        },
        presets: vec![],
        model_structure: None,
        balance: None,
        identity_tracked_compartments: vec![],
        quantities: vec![],
        contrasts: vec![],
        lets: vec![],
    }
}

fn determ_inflow(name: &str, dst: &str, rate: Expr) -> Transition {
    Transition {
        rate_state_grad: Default::default(),
        name: name.into(),
        stoichiometry: vec![StoichiometryEntry(dst.into(), 1)],
        rate,
        metadata: None,
        draw_method: DrawMethod::Deterministic,
        rate_grad: Default::default(),
        lineage: None,
    }
}

fn determ_transfer(name: &str, src: &str, dst: &str, rate: Expr) -> Transition {
    Transition {
        rate_state_grad: Default::default(),
        name: name.into(),
        stoichiometry: vec![StoichiometryEntry(src.into(), -1), StoichiometryEntry(dst.into(), 1)],
        rate,
        metadata: None,
        draw_method: DrawMethod::Deterministic,
        rate_grad: Default::default(),
        lineage: None,
    }
}

fn poisson_transfer(name: &str, src: &str, dst: &str, rate: Expr) -> Transition {
    Transition {
        rate_state_grad: Default::default(),
        name: name.into(),
        stoichiometry: vec![StoichiometryEntry(src.into(), -1), StoichiometryEntry(dst.into(), 1)],
        rate,
        metadata: None,
        draw_method: DrawMethod::Poisson,
        rate_grad: Default::default(),
        lineage: None,
    }
}

fn final_count(compiled: &CompiledModel, traj: &Trajectory, comp: &str) -> i64 {
    let g = compiled.comp_index[comp];
    let local = compiled.global_to_int[g].expect("int compartment");
    traj.snapshots.last().expect("non-empty trajectory").int_state.counts[local]
}

fn smc_cfg(n_particles: usize, dt: f64) -> SMCConfig {
    SMCConfig {
        n_particles,
        dt,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        record_ancestry: false,
        path_recording: Default::default(),
        record_prequential: false,
        record_predictions: false,
        record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: BinomialAlgorithm::Btpe,
    }
}

/// gh#1447 direct repro: a constant low-rate deterministic inflow where
/// `rate * dt < 0.5` across `dt = 0.25, 0.125, 0.0625` must preserve cumulative
/// flow `round(rate * T)` instead of collapsing to 0.
#[test]
fn low_rate_deterministic_inflow_is_dt_invariant() {
    const RATE: f64 = 1.2;
    const T_END: f64 = 100.0;
    let model = build_model(
        "low_rate_inflow",
        &["Rub"],
        vec![determ_inflow("rub_notified", "Rub", param("r"))],
        vec![fixed("r", RATE)],
        &[("Rub", 0.0)],
        T_END,
        10.0,
        vec![],
    );
    let compiled = CompiledModel::new(model).unwrap();

    for dt in [1.0, 0.25, 0.125, 0.0625] {
        let cfg = ChainBinomialConfig { t_start: 0.0, t_end: T_END, dt, binomial: BinomialAlgorithm::Btpe };
        let traj = run_chain_binomial(&compiled, &compiled.default_params, 1, &cfg).unwrap();
        let rub = final_count(&compiled, &traj, "Rub");
        assert_eq!(
            rub, 120,
            "dt={dt} (rate*dt={:.4}): cumulative deterministic flow must equal 120, got {rub}",
            RATE * dt
        );
    }
}

/// Non-dyadic step `dt = 0.1` with `rate = 1.0`: `10 * 0.1 = 0.9999999999999999`
/// in IEEE-754. Starting carry at `0.5` prevents lagging by 1 event at integer
/// horizons.
#[test]
fn non_dyadic_step_has_no_ieee754_under_rounding_lag() {
    let model = build_model(
        "non_dyadic_inflow",
        &["Rub"],
        vec![determ_inflow("inflow", "Rub", c(1.0))],
        vec![],
        &[("Rub", 0.0)],
        10.0,
        1.0,
        vec![],
    );
    let compiled = CompiledModel::new(model).unwrap();
    let cfg = ChainBinomialConfig { t_start: 0.0, t_end: 10.0, dt: 0.1, binomial: BinomialAlgorithm::Btpe };
    let traj = run_chain_binomial(&compiled, &[], 1, &cfg).unwrap();
    for snap in &traj.snapshots {
        let expected = snap.t.round() as i64;
        assert_eq!(
            snap.int_state.counts[0], expected,
            "at t={}, expected {expected}, got {}",
            snap.t, snap.int_state.counts[0]
        );
    }
}

/// Seasonal low-rate influx mirroring #1447's spring rubella background where
/// peak `rate * dt` crosses `0.5` as `dt` is halved (`0.25 → 0.125 → 0.0625`).
/// Chain-binomial must converge to the ODE integral rather than dropping to 0.
#[test]
fn seasonal_low_rate_inflow_converges_to_ode_across_dt_halving() {
    // r(t) = 1.5 * (1 + sin(2π t / 365))  -> peak 3.0/day:
    //   dt=0.25   => peak rate*dt = 0.75 (off-peak < 0.5)
    //   dt=0.125  => peak rate*dt = 0.375 (every step < 0.5!)
    //   dt=0.0625 => peak rate*dt = 0.1875 (every step < 0.5!)
    const T_END: f64 = 365.0;
    let omega = 2.0 * std::f64::consts::PI / 365.0;
    let rate = bin(
        BinOp::Mul,
        c(1.5),
        bin(
            BinOp::Add,
            c(1.0),
            un(UnOp::Sin, bin(BinOp::Mul, c(omega), Expr::Time(TimeExpr { time: () }))),
        ),
    );
    let model = build_model(
        "seasonal_rubella",
        &["Rub"],
        vec![determ_inflow("rub_notified", "Rub", rate)],
        vec![],
        &[("Rub", 0.0)],
        T_END,
        365.0,
        vec![],
    );
    let compiled = CompiledModel::new(model).unwrap();

    let ode_traj = OdeSim
        .run(
            &compiled,
            &[],
            1,
            &SimConfig::Ode(OdeConfig { t_start: 0.0, t_end: T_END, dt: 0.25 }),
        )
        .unwrap();
    let ode_rub = final_count(&compiled, &ode_traj, "Rub");
    // Analytical integral over one full period is 1.5 * 365 = 547.5 -> 548.
    assert!((ode_rub - 548).abs() <= 1, "ODE integral sanity check: got {ode_rub}");

    for dt in [0.25, 0.125, 0.0625] {
        let cfg = ChainBinomialConfig { t_start: 0.0, t_end: T_END, dt, binomial: BinomialAlgorithm::Btpe };
        let traj = run_chain_binomial(&compiled, &[], 1, &cfg).unwrap();
        let rub = final_count(&compiled, &traj, "Rub");
        assert!(
            (rub - ode_rub).abs() <= 2,
            "dt={dt}: seasonal deterministic influx must stay near ODE {ode_rub}, got {rub}"
        );
    }
}

/// Sourced deterministic transition `A --> B @ deterministic(k * A)` with low
/// rate (`rate * dt < 0.5`) must not freeze and must converge toward the ODE as
/// `dt → 0`, while conserving `A + B == A0`.
#[test]
fn low_rate_sourced_deterministic_converges_to_ode_and_conserves() {
    const K: f64 = 0.02;
    const A0: i64 = 10;
    const T_END: f64 = 100.0;
    let model = build_model(
        "low_rate_sourced",
        &["A", "B"],
        vec![determ_transfer("decay", "A", "B", bin(BinOp::Mul, param("k"), pop("A")))],
        vec![fixed("k", K)],
        &[("A", A0 as f64), ("B", 0.0)],
        T_END,
        10.0,
        vec![],
    );
    let compiled = CompiledModel::new(model).unwrap();
    let ode_b = A0 as f64 * (1.0 - (-K * T_END).exp()); // ~8.65

    for dt in [1.0, 0.25, 0.125, 0.0625] {
        let cfg = ChainBinomialConfig { t_start: 0.0, t_end: T_END, dt, binomial: BinomialAlgorithm::Btpe };
        let traj = run_chain_binomial(&compiled, &compiled.default_params, 1, &cfg).unwrap();
        let a = final_count(&compiled, &traj, "A");
        let b = final_count(&compiled, &traj, "B");
        assert_eq!(a + b, A0, "dt={dt}: conservation violated");
        assert!(
            (b as f64 - ode_b).abs() <= 1.5,
            "dt={dt}: sourced low-rate decay should approach {ode_b:.2}, got {b}"
        );
    }
}

/// When a sourced deterministic exit is clamped to `n_src`, unused excess
/// demand must NOT remain banked in the carry to drain future arrivals.
#[test]
fn sourced_deterministic_clamp_resets_carry_without_banking_excess() {
    // Demand = 0.5 + 10.0 = 10.5, n_src = 2 -> emits 2 and resets carry to 0.0.
    let (count, next) = deterministic_step_count(DETERM_CARRY_INIT, 10.0, 1.0, Some(2));
    assert_eq!(count, 2);
    assert_eq!(next, 0.0, "clamped excess must reset carry to 0.0, got {next}");

    // Unclamped exact exhaustion: demand = 0.5 + 2.0 = 2.5, n_src = 2 -> raw=2 == n_src,
    // not clamped, carry stays 0.5.
    let (count2, next2) = deterministic_step_count(DETERM_CARRY_INIT, 2.0, 1.0, Some(2));
    assert_eq!(count2, 2);
    assert!((next2 - 0.5).abs() < 1e-12);
}

/// Bootstrap particle filter (`dt_check` scenario from gh#1447): log-likelihood
/// on a low-rate `@ deterministic(r)` inflow observed by incidence stays stable
/// across `dt = 0.25, 0.125, 0.0625` instead of collapsing by tens of nats.
#[test]
fn bootstrap_filter_dt_invariance_under_low_rate_deterministic_inflow() {
    const RATE: f64 = 1.2; // r * dt = 0.3, 0.15, 0.075 — all < 0.5
    const T_END: f64 = 30.0;
    let obs_ir = ir_normal_incidence("cases", "rub_notified", 2.0);
    let model = build_model(
        "pf_low_rate_determ",
        &["Rub"],
        vec![determ_inflow("rub_notified", "Rub", param("r"))],
        vec![fixed("r", RATE)],
        &[("Rub", 0.0)],
        T_END,
        5.0,
        vec![obs_ir.clone()],
    );
    let compiled = Arc::new(CompiledModel::new(model).unwrap());
    let obs_times: Vec<f64> = (1..=6).map(|k| k as f64 * 5.0).collect();
    // Each 5-day bin accumulates 1.2 * 5 = 6.0 exact deterministic events.
    let obs_vals = vec![6.0; obs_times.len()];
    let spec = StreamSpec::dense(
        0.0,
        StreamProjection::FlowSum(vec![0]),
        obs_ir,
        dense_cells(obs_vals),
        obs_times,
    );
    let (bound, _) = BoundObs::bind(0.0, vec![spec]).unwrap();
    let obs_model = MultiStreamObsModel::new(bound, Arc::clone(&compiled)).unwrap();
    let process = ChainBinomialProcess::new(Arc::clone(&compiled));

    let mut lls = Vec::new();
    for dt in [1.0, 0.25, 0.125, 0.0625] {
        let cfg = smc_cfg(32, dt);
        let res = bootstrap_filter(&process, &obs_model, &compiled.default_params, &cfg, 42).unwrap();
        lls.push((dt, res.log_likelihood));
    }

    // Exact 6 events per 5-day bin matches obs=6.0 at every dt; log-likelihood
    // must be identical across all four step sizes (zero drop on dt halving).
    let base_ll = lls[0].1;
    for (dt, ll) in lls {
        assert!(
            (ll - base_ll).abs() < 1e-9,
            "dt={dt}: pfilter loglik {ll} drifted from dt=1.0 baseline {base_ll}"
        );
    }
}

/// IF2 must reset `determ_carry` between iterations and copy it during
/// resampling; after multiple iterations, `bootstrap_filter` at the final
/// parameters must see non-vanished flows when `r * dt < 0.5`.
#[test]
fn if2_resets_and_resamples_determ_carry_cleanly() {
    const T_END: f64 = 25.0;
    let obs_ir = ir_normal_incidence("cases", "rub_notified", 2.0);
    let model = build_model(
        "if2_low_rate_determ",
        &["Rub"],
        vec![determ_inflow("rub_notified", "Rub", param("r"))],
        vec![est("r", 1.2, 0.1, 5.0)],
        &[("Rub", 0.0)],
        T_END,
        5.0,
        vec![obs_ir.clone()],
    );
    let compiled = Arc::new(CompiledModel::new(model).unwrap());
    let obs_times: Vec<f64> = (1..=5).map(|k| k as f64 * 5.0).collect();
    let obs_vals = vec![6.0; obs_times.len()];
    let spec = StreamSpec::dense(
        0.0,
        StreamProjection::FlowSum(vec![0]),
        obs_ir,
        dense_cells(obs_vals),
        obs_times,
    );
    let (bound, _) = BoundObs::bind(0.0, vec![spec]).unwrap();
    let obs_model = MultiStreamObsModel::new(bound, Arc::clone(&compiled)).unwrap();
    let process = ChainBinomialProcess::new(Arc::clone(&compiled));

    // dt = 0.125 => r * dt = 0.15 < 0.5 throughout IF2.
    let dt = 0.125;
    let if2_params = vec![EstimatedParam {
        index: 0,
        name: "r".into(),
        initial: 1.2,
        transform: Transform::Interval { lo: 0.1, hi: 5.0 },
    }];
    let cfg = IF2Config {
        n_particles: 40,
        n_iterations: 4,
        cooling: CoolingSchedule { fraction: 0.5, target_iters: 50 },
        simplex_groups: vec![],
        steps: vec![If2Step::every_observation(ZSd::new(0.05).unwrap())],
        dt,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: BinomialAlgorithm::Btpe,
    };
    let if2_res =
        run_if2(&process, &obs_model, &compiled.default_params, &if2_params, &cfg, 7).unwrap();
    assert!(if2_res.final_loglik.is_finite(), "IF2 loglik must be finite");
    // Final loglik must reflect ~6 events/bin (normal sd=2 -> ~-8.06 total),
    // NOT 0 events/bin (which would be ~-30.56).
    let pf_at_final = bootstrap_filter(
        &process,
        &obs_model,
        &if2_res.mle,
        &smc_cfg(32, dt),
        7,
    )
    .unwrap();
    assert!(
        pf_at_final.log_likelihood > -12.0,
        "IF2 final params ({:?}) yielded vanished-inflow pfilter loglik {}",
        if2_res.mle,
        pf_at_final.log_likelihood
    );
}

/// PGAS parity (`simulate_reference`, `complete_data_loglik`,
/// `complete_data_loglik_grad`, `csmc_as`, and `unconditional_smc_pass`) on a
/// mixed stochastic + low-rate deterministic inflow model (`rate * dt < 0.5`).
#[test]
fn pgas_value_gradient_csmc_and_init_agree_with_low_rate_deterministic_carry() {
    const DT: f64 = 0.125;
    const T_END: f64 = 20.0;
    let obs_ir = ir_normal_incidence("cases", "rub_notified", 2.0);
    let model = build_model(
        "pgas_low_rate_determ",
        &["I", "R", "Rub"],
        vec![
            poisson_transfer("recover", "I", "R", bin(BinOp::Mul, param("gamma"), pop("I"))),
            determ_inflow("rub_notified", "Rub", param("r")),
        ],
        vec![est("gamma", 0.1, 0.01, 1.0), fixed("r", 1.2)],
        &[("I", 50.0), ("R", 0.0), ("Rub", 0.0)],
        T_END,
        5.0,
        vec![obs_ir.clone()],
    );
    let compiled = Arc::new(CompiledModel::new(model).unwrap());
    let params = compiled.default_params.clone();
    let obs_times: Vec<f64> = (1..=4).map(|k| k as f64 * 5.0).collect();
    let obs_vals = vec![6.0; obs_times.len()];
    let observations: Vec<Observation> = obs_times
        .iter()
        .zip(&obs_vals)
        .map(|(&t, &v)| Observation { time: t, value: v })
        .collect();
    let spec = StreamSpec::dense(
        0.0,
        StreamProjection::FlowSum(vec![1]),
        obs_ir,
        dense_cells(obs_vals),
        obs_times,
    );
    let (bound, _) = BoundObs::bind(0.0, vec![spec]).unwrap();
    let obs_model = MultiStreamObsModel::new(bound, Arc::clone(&compiled)).unwrap();

    let mut rng = StatefulRng::new(11);
    let reference = simulate_reference(&compiled, &params, T_END, DT, &mut rng).unwrap();
    let total_rub_flow: u64 = reference.substeps.iter().map(|s| s.flows[1]).sum();
    assert_eq!(total_rub_flow, 24, "1.2 * 20 = 24 deterministic flows at dt={DT}");

    let obs_at_substep = build_obs_at_substep(&observations, 0.0, DT).unwrap();
    let grid: Vec<(f64, f64)> = reference.substeps.iter().map(|r| (r.t0, r.dt_substep)).collect();
    let plan = pgas_effect_plan(&compiled, &params, DT, &grid).unwrap();

    let cdl = complete_data_loglik(
        &compiled, &reference, &params, &observations, DT, &obs_model, &obs_at_substep,
    )
    .unwrap();
    assert!(cdl.total.is_finite(), "complete_data_loglik must be finite, got {}", cdl.total);

    let model_to_est = vec![Some(0), None];
    let est_to_model = vec![0usize];
    let rate_grads = resolve_rate_grad_for_run(&compiled.resolved.rate_grads_indexed, &model_to_est);
    let (grad_lp, _grad) = complete_data_loglik_grad(
        &compiled, &reference, &params, &observations, DT, &obs_model, 1, &rate_grads,
        &obs_at_substep, &est_to_model,
    )
    .unwrap();
    assert!(
        (cdl.total - grad_lp).abs() < 1e-12,
        "complete_data_loglik ({}) and complete_data_loglik_grad ({grad_lp}) must agree",
        cdl.total
    );

    // CSMC-AS sweep with ancestor sampling enabled must keep deterministic
    // flows intact and return a finite-density trajectory.
    let (updated, _diag) = csmc_as(
        &compiled, &params, &observations, &reference, 16, DT, &obs_model, 17,
        &obs_at_substep, &plan, BinomialAlgorithm::Btpe, true,
    )
    .unwrap();
    let updated_rub: u64 = updated.substeps.iter().map(|s| s.flows[1]).sum();
    assert_eq!(updated_rub, 24, "CSMC-AS must preserve deterministic cumulative flow");
    let cdl_updated = complete_data_loglik(
        &compiled, &updated, &params, &observations, DT, &obs_model, &obs_at_substep,
    )
    .unwrap();
    assert!(cdl_updated.total.is_finite());

    // Unconditional initialization pass must also propagate carry cleanly.
    let init_pass = unconditional_smc_pass(
        &compiled, &params, &grid, 16, DT, &obs_model, 23, &obs_at_substep, &plan,
        BinomialAlgorithm::Btpe,
    )
    .unwrap();
    let UnconditionalPass::Path(init_traj) = init_pass else {
        panic!("expected unconditional_smc_pass to produce a valid path");
    };
    let init_rub: u64 = init_traj.substeps.iter().map(|s| s.flows[1]).sum();
    assert_eq!(init_rub, 24);
    let cdl_init = complete_data_loglik(
        &compiled, &init_traj, &params, &observations, DT, &obs_model, &obs_at_substep,
    )
    .unwrap();
    assert!(cdl_init.total.is_finite());
}

/// Splitting a chain-binomial run at `T*` with a low-rate `@ deterministic(r)`
/// transition and resuming via `StartState::determ_carry` reproduces the
/// continuous trajectory byte-for-byte.
#[test]
fn splice_resume_with_determ_carry_is_byte_identical() {
    const DT: f64 = 0.25;
    const T_STAR: f64 = 7.0;
    const T_END: f64 = 20.0;
    let model = build_model(
        "splice_determ",
        &["Rub"],
        vec![determ_inflow("rub_notified", "Rub", c(1.3))],
        vec![],
        &[("Rub", 0.0)],
        T_END,
        1.0,
        vec![],
    );
    let compiled = CompiledModel::new(model).unwrap();

    let full = run_chain_binomial(
        &compiled,
        &[],
        99,
        &ChainBinomialConfig { t_start: 0.0, t_end: T_END, dt: DT, binomial: BinomialAlgorithm::Btpe },
    )
    .unwrap();

    let mut captured_rng = StatefulRng::new(0);
    let mut captured_carry = Vec::new();
    let head = run_chain_binomial_with_observer(
        &compiled,
        &[],
        99,
        &ChainBinomialConfig { t_start: 0.0, t_end: T_STAR, dt: DT, binomial: BinomialAlgorithm::Btpe },
        None,
        None,
        Resume {
            start: None,
            capture_final_rng: Some(&mut captured_rng),
            capture_final_determ_carry: Some(&mut captured_carry),
        },
    )
    .unwrap();

    let at_star = head.snapshots.last().unwrap();
    let start = StartState {
        int_s: at_star.int_state.clone(),
        real_s: at_star.real_state.clone(),
        rng: Some(captured_rng),
        determ_carry: Some(captured_carry),
    };
    let tail = run_chain_binomial_with_observer(
        &compiled,
        &[],
        99,
        &ChainBinomialConfig { t_start: T_STAR, t_end: T_END, dt: DT, binomial: BinomialAlgorithm::Btpe },
        None,
        None,
        Resume { start: Some(&start), capture_final_rng: None, capture_final_determ_carry: None },
    )
    .unwrap();

    let full_tail: Vec<_> = full.snapshots.iter().filter(|s| s.t >= T_STAR - 1e-9).collect();
    assert_eq!(tail.snapshots.len(), full_tail.len());
    for (a, b) in tail.snapshots.iter().zip(full_tail.iter()) {
        assert_eq!(a.t, b.t);
        assert_eq!(a.int_state.counts, b.int_state.counts, "mismatch at t={}", a.t);
    }
}

/// Guardrail: `step_one` fails loudly if a caller passes a mis-sized
/// `determ_carry` slice for a model with `@ deterministic(...)`.
#[test]
fn step_one_rejects_empty_determ_carry_for_deterministic_model() {
    let model = build_model(
        "determ_guard",
        &["Rub"],
        vec![determ_inflow("rub_notified", "Rub", c(1.0))],
        vec![],
        &[("Rub", 0.0)],
        1.0,
        1.0,
        vec![],
    );
    let compiled = CompiledModel::new(model).unwrap();
    let mut counts = vec![0i64];
    let mut flows = vec![0u64];
    let mut real = RealState::new(0);
    let mut rng = StatefulRng::new(1);
    let mut scratch = StepScratch::new(&compiled);
    let err = step_one(
        &compiled, &mut counts, &mut flows, &mut [], &mut real, &[], 0.0, 1.0, None, &mut rng,
        &mut scratch,
    )
    .expect_err("empty determ_carry must be rejected for deterministic model");
    assert!(format!("{err:?}").contains("determ_carry"));
}
