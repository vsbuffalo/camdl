//! A bootstrap filter started after a stop (`SwarmStart::At`), and the
//! restart state taken from a sampled path (`RestartState::at_end_of`).
//!
//! Continuation: a filter run from `t_start` and checkpointed after stop `k`,
//! and a second filter started from that checkpoint, compute bit-identical
//! outputs at every stop after `k`: likelihood increments, ESS, the
//! prequential record (joint and per-stream log-likelihoods, predictive
//! draws, held-out log-likelihoods, death flags) and the final particles.
//! The checkpoint is taken at every stop of a fixture whose stops include
//! one where a stream's bin stays open, an `NA` row, a declared period start
//! that ends no row, and an intervention firing at `t_start`, at a stop and
//! between stops.
//!
//! Reconstruction: the restart state replayed from a path at each of its
//! stops equals the state defined directly from the path's per-substep
//! flows: each slot's count is the sum of its flows over the substeps since
//! its last scheduled reset, and the counts are the path's counts there.

use std::collections::HashMap;
use std::sync::Arc;

use ir::{
    expr::{BinOp, BinOpExpr, BinOpWrap, ConstExpr, Expr, ParamExpr, PopExpr, PopSumExpr, ProjectedExpr},
    intervention::{AbsoluteTransfer, Action, Intervention, InterventionSchedule},
    model::{
        Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule,
        SimulationConfig,
    },
    observation::{
        Likelihood, NegBinomialLikelihood, ObservationModel as IrObs, ObservationSchedule,
        PoissonLikelihood, Projection,
    },
    parameter::Parameter,
    transition::{DrawMethod, StoichiometryEntry, Transition},
    Model,
};
use sim::compiled_model::CompiledModel;
use sim::inference::{
    multi_stream_obs::{MultiStreamObsModel, Period, StreamProjection, StreamSpec},
    particle_filter::{bootstrap_filter_from, PFilterResult, SwarmCheckpoint, SwarmStart},
    pgas::{build_obs_at_substep, simulate_reference, PGASTrajectory},
    restart::RestartState,
    traits::{ObservationModel, SMCConfig},
    BoundObs, ChainBinomialProcess, ObsCell, PrequentialStops,
};

const DT: f64 = 1.0;
const N_PARTICLES: usize = 100;
const SEEDS: [u64; 3] = [1, 7, 20261129];
const T_END: f64 = 90.0;

fn p(name: &str) -> Expr {
    Expr::Param(ParamExpr { param: name.into() })
}
fn c(name: &str) -> Expr {
    Expr::Pop(PopExpr { pop: name.into() })
}
fn mul(a: Expr, b: Expr) -> Expr {
    Expr::BinOp(BinOpWrap { bin_op: BinOpExpr { op: BinOp::Mul, left: Box::new(a), right: Box::new(b) } })
}
fn div(a: Expr, b: Expr) -> Expr {
    Expr::BinOp(BinOpWrap { bin_op: BinOpExpr { op: BinOp::Div, left: Box::new(a), right: Box::new(b) } })
}
fn param(name: &str, value: f64) -> Parameter {
    Parameter { name: name.into(), value: ir::parameter::ParamValue::Fixed { value }, param_kind: None, param_dim: None }
}
fn transition(name: &str, sto: Vec<StoichiometryEntry>, rate: Expr) -> Transition {
    Transition {
        rate_state_grad: Default::default(),
        name: name.into(), stoichiometry: sto, rate, metadata: None,
        draw_method: DrawMethod::Poisson, rate_grad: Default::default(), lineage: None,
    }
}
fn incidence_block(name: &str, flow: &str, likelihood: Likelihood) -> IrObs {
    IrObs {
        name: name.into(),
        source: name.into(),
        columns: vec![
            ir::observation::ObsColumn { name: "time".into(), role: ir::observation::ColumnRole::Time },
            ir::observation::ObsColumn { name: name.into(), role: ir::observation::ColumnRole::Value(ir::parameter::ParamKind::Count) },
        ],
        scored: name.into(),
        emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
        stratum: vec![],
        covers: None,
        projection: Projection::CumulativeFlow(flow.into()),
        projection_state_grad: Default::default(),
        projection_flow_grad: Default::default(),
        likelihood,
    }
}
fn projected() -> Expr {
    Expr::Projected(ProjectedExpr { projected: () })
}

/// A closed SIR of 10 000 with weekly-ish infections (negative binomial)
/// and recoveries on another cadence (Poisson), and an intervention moving
/// 300 susceptibles to R at t = 0 (an effect at the start of the run, which a
/// started swarm must not apply again), at t = 21 (a stop of the infection
/// stream) and at t = 46 (no stop).
fn sir() -> Arc<CompiledModel> {
    let n = Expr::PopSum(PopSumExpr { pop_sum: vec!["S".into(), "I".into(), "R".into()] });
    let m = Model {
        constants: vec![],
        derived_compartments: vec![],
        reparameterizations: vec![],
        ic_grad: Default::default(),
        name: "filter_restart".into(),
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None,
        origin: None,
        origin_rata_die: None,
        compartments: ["S", "I", "R"].iter()
            .map(|n| Compartment { name: (*n).into(), kind: CompartmentKind::Integer })
            .collect(),
        transitions: vec![
            transition("infection",
                vec![StoichiometryEntry("S".into(), -1), StoichiometryEntry("I".into(), 1)],
                div(mul(mul(p("beta"), c("S")), c("I")), n)),
            transition("recovery",
                vec![StoichiometryEntry("I".into(), -1), StoichiometryEntry("R".into(), 1)],
                mul(p("gamma"), c("I"))),
        ],
        noise_processes: vec![],
        ode_equations: vec![],
        time_functions: vec![],
        tables: vec![],
        interventions: vec![Intervention {
            name: "cull".into(),
            base_name: None,
            fire: ir::intervention::FireSource::Scheduled(InterventionSchedule::AtTimes(vec![0.0, 21.0, 46.0])),
            kind: ir::intervention::InterventionKind::Scenario,
            actions: vec![Action::AbsoluteTransfer(AbsoluteTransfer {
                src: "S".into(),
                dst: Some("R".into()),
                count: Expr::Const(ConstExpr { value: 300.0 }),
            })],
            schedule_sources: vec![],
        }],
        observations: vec![
            incidence_block("cases", "infection", Likelihood::NegBinomial(NegBinomialLikelihood {
                mean: ir::Diffable::new(mul(p("rho"), projected())),
                dispersion: ir::Diffable::new(p("k")),
            })),
            incidence_block("recovered", "recovery", Likelihood::Poisson(PoissonLikelihood {
                rate: ir::Diffable::new(mul(p("rho"), projected())),
            })),
        ],
        bindings: vec![],
        per_eval_bindings: vec![],
        parameters: vec![param("beta", 0.4), param("gamma", 0.15), param("rho", 0.6), param("k", 10.0)],
        initial_conditions: InitialConditions::constants({
            let mut h = HashMap::new();
            h.insert("S".into(), 9990.0);
            h.insert("I".into(), 10.0);
            h.insert("R".into(), 0.0);
            h
        }),
        output: OutputConfig {
            times: OutputSchedule::AtTimes(vec![0.0, T_END]),
            trajectory: true,
            observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0,
            t_end: T_END,
            dt: Some(DT),
            rng_seed: Some(1),
            integrator: Default::default(),
            t_end_anchor: None, t_start_anchor: None,
        },
        presets: vec![],
        model_structure: None,
        balance: None,
        identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
        lets: Vec::new(),
    };
    Arc::new(CompiledModel::new(m).unwrap())
}

/// The two streams. `cases` closes at 7, 14, 21, 28, 35 (`NA`), 42, then has
/// trailing held-out periods to 63. `recovered` has periods [0, 10),
/// [10, 17), a gap, [24, 31), [31, 45) and [45, 60): its bin stays open at
/// the `cases` stops 21, 35 and 42, and t = 24 opens a period without ending
/// a row.
fn bind(compiled: &Arc<CompiledModel>) -> MultiStreamObsModel {
    bind_with(compiled, false)
}

/// [`bind`], or with `fill_gap` the same streams with a `recovered` period
/// [17, 24) holding `NA`: a model that resets the `recovered` bin at t = 17,
/// where [`bind`]'s keeps it open, as a forecast's targets do at the end of
/// the training rows.
fn bind_with(compiled: &Arc<CompiledModel>, fill_gap: bool) -> MultiStreamObsModel {
    let flow = |name: &str| compiled.model.transitions.iter().position(|t| t.name == name).unwrap();
    let cases_ends = [7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0];
    let cases: Vec<Option<ObsCell>> = vec![
        Some(ObsCell::Scalar(15.0)), Some(ObsCell::Scalar(120.0)), Some(ObsCell::Scalar(600.0)),
        Some(ObsCell::Scalar(1500.0)), None, Some(ObsCell::Scalar(700.0)),
        Some(ObsCell::HeldOut(300.0)), Some(ObsCell::HeldOut(100.0)), None,
    ];
    let mut rec_periods: Vec<(f64, f64)> = vec![(0.0, 10.0), (10.0, 17.0), (24.0, 31.0), (31.0, 45.0), (45.0, 60.0)];
    let mut recovered: Vec<Option<ObsCell>> = vec![
        Some(ObsCell::Scalar(10.0)), Some(ObsCell::Scalar(60.0)), Some(ObsCell::Scalar(500.0)),
        Some(ObsCell::Scalar(1800.0)), Some(ObsCell::HeldOut(900.0)),
    ];
    if fill_gap {
        rec_periods.insert(2, (17.0, 24.0));
        recovered.insert(2, None);
    }
    let rec_periods: Vec<Period> = rec_periods.iter().map(|&(a, b)| Period::new(a, b).unwrap()).collect();
    let specs = vec![
        StreamSpec::dense_covering(StreamProjection::FlowSum(vec![flow("infection")]),
            compiled.model.observations[0].clone(), cases, Period::contiguous(0.0, &cases_ends).unwrap()),
        StreamSpec::dense_covering(StreamProjection::FlowSum(vec![flow("recovery")]),
            compiled.model.observations[1].clone(), recovered, rec_periods),
    ];
    let (bound, report) = BoundObs::bind(0.0, specs).expect("fixture binds");
    assert!(!report.is_fatal(), "{:?}", report.findings());
    MultiStreamObsModel::new(bound, compiled.clone()).unwrap()
}

fn smc() -> SMCConfig {
    SMCConfig {
        n_particles: N_PARTICLES,
        dt: DT,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        record_ancestry: false, path_recording: Default::default(),
        record_prequential: true,
        record_predictions: false,
        record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: sim::rng::BinomialAlgorithm::Btpe,
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn index_of(obs: &MultiStreamObsModel, t: f64) -> usize {
    obs.obs_times().iter().position(|&u| u == t)
        .unwrap_or_else(|| panic!("no stop at t = {t} in {:?}", obs.obs_times()))
}

/// Every per-stop output of `a` and `b` after stop `k`, and their final
/// particles, bit for bit.
fn assert_same_after(a: &PFilterResult, b: &PFilterResult, k: usize, what: &str) {
    let n = a.ll_increments.len();
    assert_eq!(n, b.ll_increments.len(), "{what}: stop count");
    assert_eq!(bits(&a.ll_increments[k + 1..]), bits(&b.ll_increments[k + 1..]), "{what}: increments");
    assert_eq!(bits(&a.ess_trace[k + 1..]), bits(&b.ess_trace[k + 1..]), "{what}: ESS");
    assert_eq!(bits(&a.logw_var_trace[k + 1..]), bits(&b.logw_var_trace[k + 1..]), "{what}: log-weight variance");
    let (pa, pb) = (a.prequential.as_ref().unwrap(), b.prequential.as_ref().unwrap());
    for i in k + 1..n {
        let t = pa.obs_times[i];
        assert_eq!(pa.obs_times[i].to_bits(), pb.obs_times[i].to_bits(), "{what}: stop time {i}");
        assert_eq!(bits(&pa.log_liks[i]), bits(&pb.log_liks[i]), "{what}: joint log-liks at t = {t}");
        assert_eq!(pa.dead[i], pb.dead[i], "{what}: death flags at t = {t}");
        for si in 0..pa.per_stream_samples[i].len() {
            assert_eq!(bits(&pa.per_stream_samples[i][si]), bits(&pb.per_stream_samples[i][si]),
                "{what}: predictive draws, stream {si}, t = {t}");
            assert_eq!(bits(&pa.per_stream_log_liks[i][si]), bits(&pb.per_stream_log_liks[i][si]),
                "{what}: per-stream log-liks, stream {si}, t = {t}");
        }
        assert_eq!(pa.per_stream_held_out_log_liks[i].len(), pb.per_stream_held_out_log_liks[i].len());
        for (x, y) in pa.per_stream_held_out_log_liks[i].iter().zip(&pb.per_stream_held_out_log_liks[i]) {
            assert_eq!(bits(x), bits(y), "{what}: held-out log-liks at t = {t}");
        }
    }
    let fs = |r: &PFilterResult| r.final_states.as_ref().unwrap().iter()
        .map(|s| (s.counts.clone(), s.flow_accumulators.clone(), s.acc.clone()))
        .collect::<Vec<_>>();
    assert_eq!(fs(a), fs(b), "{what}: final particles");
}

fn run(
    process: &ChainBinomialProcess,
    obs: &MultiStreamObsModel,
    params: &[f64],
    seed: u64,
    start: SwarmStart<'_>,
    capture_after: Option<usize>,
) -> Result<(PFilterResult, Option<SwarmCheckpoint>), sim::SimError> {
    bootstrap_filter_from(process, obs, params, &smc(), seed, &PrequentialStops::every(), start, capture_after)
}

/// The fixture is what the module comment says: an `NA` row, a held-out
/// cell, a reset-only boundary, a bin open at a stop of the other stream.
#[test]
fn the_fixture_has_the_shapes_a_restart_must_carry() {
    let compiled = sir();
    let obs = bind(&compiled);
    let t24 = index_of(&obs, 24.0);
    assert!(!obs.assimilates_at(t24), "t = 24 only opens a period");
    assert!(!obs.assimilates_at(index_of(&obs, 35.0)), "t = 35 is an NA row of cases");
    let at21: Vec<bool> = obs.resets_at(index_of(&obs, 21.0)).collect();
    assert_eq!(at21, vec![true, false], "at t = 21 the cases bin resets and the recovered bin stays open");
    assert!(obs.holds_held_out_at(index_of(&obs, 49.0)));
}

/// C1a: a filter continued from its own checkpoint after any stop computes
/// what the uninterrupted filter computes at every later stop.
#[test]
fn a_filter_continued_from_its_checkpoint_is_the_uninterrupted_filter() {
    let compiled = sir();
    let process = ChainBinomialProcess::new(compiled.clone());
    let params = &compiled.default_params;
    let obs = bind(&compiled);
    let n_stops = obs.n_observations();
    for seed in SEEDS {
        let (full, _) = run(&process, &obs, params, seed, SwarmStart::InitialLaw, None).unwrap();
        assert!(full.log_likelihood.is_finite(), "seed {seed}: the fixture filters");
        for k in 0..n_stops {
            let what = format!("seed {seed}, checkpoint after stop {k} (t = {})", obs.obs_time(k));
            let (captured, checkpoint) = run(&process, &obs, params, seed, SwarmStart::InitialLaw, Some(k)).unwrap();
            let checkpoint = checkpoint.expect("a checkpoint was asked for");
            assert_same_after(&full, &captured, 0, &format!("{what}: capturing changes nothing"));
            assert_eq!(checkpoint.t(), obs.obs_time(k), "{what}: the clock lands on the stop");
            let (resumed, _) = run(&process, &obs, params, seed,
                SwarmStart::At { stop: k, checkpoint: &checkpoint }, None).unwrap();
            assert_same_after(&full, &resumed, k, &what);
            let tail = full.ll_increments[k + 1..].iter().fold(0.0, |a, &b| a + b);
            assert_eq!(tail.to_bits(), resumed.log_likelihood.to_bits(), "{what}: the log-likelihood after the stop");
        }
    }
}

/// A started swarm refuses a stop at another time than its checkpoint's, and
/// a record at a stop it does not visit.
#[test]
fn a_started_swarm_refuses_another_stop_and_an_earlier_record() {
    let compiled = sir();
    let process = ChainBinomialProcess::new(compiled.clone());
    let params = &compiled.default_params;
    let obs = bind(&compiled);
    let k = index_of(&obs, 21.0);
    let (_, checkpoint) = run(&process, &obs, params, 1, SwarmStart::InitialLaw, Some(k)).unwrap();
    let checkpoint = checkpoint.unwrap();
    let err = run(&process, &obs, params, 1, SwarmStart::At { stop: k + 1, checkpoint: &checkpoint }, None)
        .err().expect("another stop is refused");
    assert!(err.to_string().contains("the checkpoint at t = 21"), "{err}");
    let err = bootstrap_filter_from(&process, &obs, params, &smc(), 1, &PrequentialStops::only([k, k + 2]),
        SwarmStart::At { stop: k, checkpoint: &checkpoint }, None)
        .err().expect("a record at the stop itself is refused");
    assert!(err.to_string().contains(&format!("record was asked for at stop {k}")), "{err}");
}

/// The state at the end of `path` defined directly: each slot's count is its
/// flows' sum over the substeps ending after its last scheduled reset at or
/// before the end, and the counts are the path's counts there.
fn direct_restart(
    path: &PGASTrajectory,
    obs: &MultiStreamObsModel,
    end_stop: usize,
) -> (Vec<i64>, Vec<(String, f64, u64)>) {
    let t_end = obs.obs_time(end_stop);
    let counts = path.substeps.last().unwrap().counts_after.clone();
    let slots = obs.incidence_streams();
    let mut out = Vec::new();
    for (k, (name, flows)) in slots.iter().enumerate() {
        let opened = (0..=end_stop).rev()
            .find(|&i| obs.resets_at(i).nth(k).unwrap())
            .map_or(0.0, |i| obs.obs_time(i));
        let count: u64 = path.substeps.iter()
            .filter(|r| r.t0 + r.dt_substep > opened + 1e-9 && r.t0 + r.dt_substep <= t_end + 1e-9)
            .map(|r| flows.iter().map(|&f| r.flows[f]).sum::<u64>())
            .sum();
        out.push((name.clone(), opened, count));
    }
    (counts, out)
}

/// C1b: the restart state replayed from a path, at each of its stops, is the
/// state defined directly from the path.
#[test]
fn the_restart_state_replayed_from_a_path_is_the_path_state_at_the_stop() {
    let compiled = sir();
    let obs = bind(&compiled);
    let params = &compiled.default_params;
    let observations: Vec<sim::inference::particle_filter::Observation> = obs.obs_times().iter()
        .map(|&t| sim::inference::particle_filter::Observation { time: t, value: 0.0 })
        .collect();
    let mut open_somewhere = false;
    for seed in SEEDS {
        let mut rng = sim::rng::StatefulRng::new(seed);
        let path = simulate_reference(&compiled, params, 63.0, DT, &mut rng).unwrap();
        for k in 0..obs.n_observations() {
            let t = obs.obs_time(k);
            let what = format!("seed {seed}, stop {k} (t = {t})");
            let n_sub = sim::time::interval_steps(0.0, t, DT);
            let prefix = PGASTrajectory { initial_counts: path.initial_counts.clone(), substeps: path.substeps[..n_sub].to_vec() };
            let map = build_obs_at_substep(&observations[..=k], 0.0, DT).unwrap();
            let r = RestartState::at_end_of(&prefix, &obs, &map, 0.0).unwrap();
            let (counts, bins) = direct_restart(&prefix, &obs, k);
            assert_eq!(r.t, t, "{what}: time");
            assert_eq!(r.counts, counts, "{what}: counts");
            let got: Vec<(String, f64, u64)> = r.bins.iter().map(|b| (b.slot.clone(), b.opened_at, b.count)).collect();
            assert_eq!(got, bins, "{what}: bins");
            open_somewhere |= r.bins.iter().any(|b| b.count > 0);
        }
    }
    assert!(open_somewhere, "some stop holds an open bin with flow in it");
}

/// A restart state replicated into a swarm places each bin in its slot by
/// name, and refuses bins that name other slots.
#[test]
fn a_replicated_swarm_places_bins_by_slot_name() {
    let compiled = sir();
    let obs = bind(&compiled);
    let slots: Vec<String> = obs.incidence_streams().into_iter().map(|(n, _)| n).collect();
    assert_eq!(slots, vec!["cases".to_string(), "recovered".to_string()]);
    let bin = |slot: &str, count| sim::inference::restart::OpenBin { slot: slot.into(), opened_at: 17.0, count };
    let r = RestartState { t: 21.0, counts: vec![9000, 500, 500], bins: vec![bin("recovered", 40), bin("cases", 3)] };
    let c = SwarmCheckpoint::replicate(&r, 4, &slots, 2, 1, sim::rng::BinomialAlgorithm::Btpe).unwrap();
    assert!(c.states().iter().all(|s| s.acc == vec![3, 40] && s.counts == vec![9000, 500, 500]));
    let wrong = RestartState { bins: vec![bin("cases", 3), bin("deaths", 1)], ..r };
    let err = SwarmCheckpoint::replicate(&wrong, 4, &slots, 2, 1, sim::rng::BinomialAlgorithm::Btpe)
        .err().expect("a bin of another slot is refused");
    assert!(err.to_string().contains("\"deaths\""), "{err}");
}

/// A restart state of one observation model, rebased onto a model that also
/// resets a slot at the stop, is the state defined directly on that model:
/// the slot is empty and opened at the stop.
#[test]
fn a_restart_state_rebased_onto_a_model_with_a_reset_at_the_stop_has_that_bin_empty() {
    let compiled = sir();
    let (fit, forecast) = (bind(&compiled), bind_with(&compiled, true));
    let (k, kf) = (index_of(&fit, 17.0), index_of(&forecast, 17.0));
    assert_eq!(fit.resets_at(k).collect::<Vec<_>>(), vec![false, false], "the fit's model keeps both bins open at 17");
    assert_eq!(forecast.resets_at(kf).collect::<Vec<_>>(), vec![false, true]);
    let observations: Vec<sim::inference::particle_filter::Observation> = fit.obs_times().iter()
        .map(|&t| sim::inference::particle_filter::Observation { time: t, value: 0.0 })
        .collect();
    for seed in SEEDS {
        let mut rng = sim::rng::StatefulRng::new(seed);
        let path = simulate_reference(&compiled, &compiled.default_params, 17.0, DT, &mut rng).unwrap();
        let map = build_obs_at_substep(&observations[..=k], 0.0, DT).unwrap();
        let r = RestartState::at_end_of(&path, &fit, &map, 0.0).unwrap();
        assert!(r.bins[1].count > 0, "seed {seed}: the fit's recovered bin holds flow at 17");
        let rebased = r.with_resets_of(&forecast, kf).unwrap();
        let (counts, bins) = direct_restart(&path, &forecast, kf);
        assert_eq!(rebased.counts, counts);
        let got: Vec<(String, f64, u64)> = rebased.bins.iter().map(|b| (b.slot.clone(), b.opened_at, b.count)).collect();
        assert_eq!(got, bins, "seed {seed}");
        assert_eq!((got[1].1, got[1].2), (17.0, 0));
    }
}
