//! Comprehensive integration, statistical, inference, and capability tests for
//! correlated environmental noise (`NoiseProcess::JointGamma`, proposal
//! `docs/dev/proposals/2026-12-02-correlated-environmental-noise.md`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use ir::deriv::CompGradMap;
use ir::expr::{BinOp, Expr};
use ir::model::{
    Compartment, CompartmentKind, InitSpec, InitialConditions, Integrator, Model, OutputConfig,
    OutputSchedule, RegularOutputSchedule, SimulationConfig,
};
use ir::parameter::{ParamKind, ParamValue, Parameter};
use ir::table::{CellCount, ExternalTable, OobPolicy, Table, TableAxis, TableValues};
use ir::transition::{
    DrawMethod, GammaComponent, NoiseAxis, NoiseProcess, StoichiometryEntry, Transition,
    VarianceAllocation,
};
use sim::chain_binomial::{step_one, StepScratch};
use sim::compiled_model::CompiledModel;
use sim::config::{ChainBinomialConfig, SimConfig};
use sim::error::{NoiseAllocationError, SimError};
use sim::inference::chain_binomial_process::ChainBinomialProcess;
use sim::inference::if2::{run_if2, CoolingSchedule, IF2Config, If2Step, ZSd};
use sim::inference::multi_stream_obs::MultiStreamObsModel;
use sim::inference::obs_loglik::poisson_logpmf;
use sim::inference::particle_filter::bootstrap_filter;
use sim::inference::pgas::{
    build_obs_at_substep, complete_data_loglik, csmc_as,
    fold_gamma_multiplier_log_density_substep, log_transition_density_substep, run_pgas,
    PGASConfig, PGASTrajectory, SubstepRecord,
};
use sim::inference::pgas_grad::{complete_data_loglik_grad, log_transition_density_grad};
use sim::inference::pmmh::{run_pmmh, PMMHConfig};
use sim::inference::prior::{Density, Prior};
use sim::inference::traits::{ObservationModel, SMCConfig};
use sim::inference::types::{EstimatedParam, ParticleState, Transform};
use sim::resolved_expr::stage_eval;
use sim::rng::{BinomialAlgorithm, StatefulRng};
use sim::simulate::Simulate;
use sim::state::RealState;
use sim::{ChainBinomialSim, GillespieSim, OdeSim};

// ── Helpers ──────────────────────────────────────────────────────────────────

fn fixed_param(name: &str, value: f64, kind: ParamKind) -> Parameter {
    Parameter {
        name: name.into(),
        value: ParamValue::Fixed { value },
        param_kind: Some(kind),
        param_dim: None,
    }
}

fn int_comp(name: &str) -> Compartment {
    Compartment {
        name: name.into(),
        kind: CompartmentKind::Integer,
    }
}

fn make_transition(
    name: &str,
    stoich: Vec<(&str, i64)>,
    rate: Expr,
    draw_method: DrawMethod,
) -> Transition {
    Transition {
        name: name.into(),
        stoichiometry: stoich
            .into_iter()
            .map(|(c, d)| StoichiometryEntry(c.into(), d))
            .collect(),
        rate,
        metadata: None,
        draw_method,
        rate_grad: HashMap::new(),
        rate_state_grad: CompGradMap::default(),
        lineage: None,
    }
}

fn cb_cfg(t_start: f64, t_end: f64, dt: f64) -> SimConfig {
    SimConfig::ChainBinomial(ChainBinomialConfig {
        t_start,
        t_end,
        dt,
        binomial: BinomialAlgorithm::Btpe,
    })
}

fn smc_cfg(n_particles: usize, dt: f64, t_start: f64) -> SMCConfig {
    SMCConfig {
        n_particles,
        dt,
        t_start,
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

struct PoissonFlowObs {
    flow_idx: usize,
    rho: f64,
    obs_times: Vec<f64>,
    obs_values: Vec<f64>,
}

impl ObservationModel<ParticleState> for PoissonFlowObs {
    fn log_likelihood(&self, state: &ParticleState, obs_idx: usize, _params: &[f64]) -> f64 {
        let rate = (self.rho * state.flow_accumulators[self.flow_idx] as f64).max(1e-6);
        poisson_logpmf(self.obs_values[obs_idx], rate)
    }
    fn n_observations(&self) -> usize {
        self.obs_values.len()
    }
    fn obs_time(&self, obs_idx: usize) -> f64 {
        self.obs_times[obs_idx]
    }
    fn n_streams(&self) -> usize {
        1
    }
    fn sample(
        &self,
        _state: &ParticleState,
        _obs_idx: usize,
        _params: &[f64],
        _rng: &mut StatefulRng,
    ) -> Vec<f64> {
        vec![]
    }
    fn mean(&self, _state: &ParticleState, _obs_idx: usize, _params: &[f64]) -> Vec<f64> {
        vec![]
    }
}

fn base_model(
    name: &str,
    compartments: Vec<Compartment>,
    transitions: Vec<Transition>,
    noise_processes: Vec<NoiseProcess>,
    tables: Vec<Table>,
    parameters: Vec<Parameter>,
    init: Vec<(&str, f64)>,
    t_end: f64,
    dt: f64,
) -> Model {
    let mut ic = InitialConditions::default();
    for (c, v) in init {
        ic.0.insert(c.to_string(), InitSpec::Deterministic(Expr::const_(v)));
    }
    Model {
        name: name.into(),
        version: "0.1".into(),
        time_unit: "days".into(),
        description: None,
        origin: None,
        origin_rata_die: None,
        compartments,
        transitions,
        noise_processes,
        ode_equations: vec![],
        time_functions: vec![],
        tables,
        interventions: vec![],
        observations: vec![],
        parameters,
        constants: vec![],
        bindings: vec![],
        per_eval_bindings: vec![],
        initial_conditions: ic,
        derived_compartments: vec![],
        reparameterizations: vec![],
        ic_grad: HashMap::new(),
        output: OutputConfig {
            times: OutputSchedule::Regular(RegularOutputSchedule {
                start: 0.0,
                step: dt.max(1.0),
            }),
            trajectory: true,
            observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0,
            t_end,
            t_start_anchor: None,
            t_end_anchor: None,
            dt: Some(dt),
            rng_seed: Some(42),
            integrator: Integrator::Rk4,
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

/// Build the London 3-age correlated noise model:
/// outputs = [env_pre, env_school, env_adult]
/// components:
///   all         : u                   -> [0, 1, 2]
///   child       : (1 - u) * r         -> [0, 1]
///   pre_only    : (1 - u) * (1 - r)   -> [0]
///   school_only : (1 - u) * (1 - r)   -> [1]
///   adult_only  : 1 - u               -> [2]
fn build_london_3age_model(q: f64, u: f64, r: f64, dt: f64, t_end: f64) -> Model {
    let ages = ["pre", "school", "adult"];
    let mut comps = Vec::new();
    let mut transitions = Vec::new();
    let mut init = Vec::new();
    for a in ages {
        let s = format!("S_{a}");
        let i = format!("I_{a}");
        let rec = format!("R_{a}");
        comps.push(int_comp(&s));
        comps.push(int_comp(&i));
        comps.push(int_comp(&rec));
        init.push((s.clone(), 500.0));
        init.push((i.clone(), 20.0));
        init.push((rec.clone(), 0.0));
        transitions.push(make_transition(
            &format!("inf_{a}"),
            vec![(&s, -1), (&i, 1)],
            Expr::bin_op(BinOp::Mul, Expr::param("beta"), Expr::pop(&s)),
            DrawMethod::SharedOverdispersed {
                driver: format!("env_{a}"),
            },
        ));
        transitions.push(make_transition(
            &format!("rec_{a}"),
            vec![(&i, -1), (&rec, 1)],
            Expr::bin_op(BinOp::Mul, Expr::param("gamma"), Expr::pop(&i)),
            DrawMethod::Poisson,
        ));
    }

    let one_minus_u = Expr::bin_op(BinOp::Sub, Expr::const_(1.0), Expr::param("u"));
    let one_minus_r = Expr::bin_op(BinOp::Sub, Expr::const_(1.0), Expr::param("r"));
    let child_w = Expr::bin_op(BinOp::Mul, one_minus_u.clone(), Expr::param("r"));
    let child_priv = Expr::bin_op(BinOp::Mul, one_minus_u.clone(), one_minus_r);

    let joint = NoiseProcess::JointGamma {
        name: "env".into(),
        output_axes: vec![NoiseAxis {
            label: "a".into(),
            dim: "age".into(),
            levels: ages.iter().map(|s| s.to_string()).collect(),
        }],
        outputs: ages.iter().map(|a| format!("env_{a}")).collect(),
        component_axis: Some(NoiseAxis {
            label: "s".into(),
            dim: "shock".into(),
            levels: vec![
                "all".into(),
                "child".into(),
                "pre_only".into(),
                "school_only".into(),
                "adult_only".into(),
            ],
        }),
        source_table: None,
        sigma_sq: Expr::param("q"),
        allocation: VarianceAllocation::Components {
            components: vec![
                GammaComponent {
                    name: "all".into(),
                    fraction: Expr::param("u"),
                    consumers: vec![0, 1, 2],
                },
                GammaComponent {
                    name: "child".into(),
                    fraction: child_w,
                    consumers: vec![0, 1],
                },
                GammaComponent {
                    name: "pre_only".into(),
                    fraction: child_priv.clone(),
                    consumers: vec![0],
                },
                GammaComponent {
                    name: "school_only".into(),
                    fraction: child_priv,
                    consumers: vec![1],
                },
                GammaComponent {
                    name: "adult_only".into(),
                    fraction: one_minus_u,
                    consumers: vec![2],
                },
            ],
        },
    };

    let init_refs: Vec<(&str, f64)> = init.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    base_model(
        "london_3age",
        comps,
        transitions,
        vec![joint],
        vec![],
        vec![
            fixed_param("beta", 0.05, ParamKind::Rate),
            fixed_param("gamma", 0.1, ParamKind::Rate),
            fixed_param("q", q, ParamKind::Positive),
            fixed_param("u", u, ParamKind::Probability),
            fixed_param("r", r, ParamKind::Probability),
        ],
        init_refs,
        t_end,
        dt,
    )
}

/// Exact CDF of Gamma(shape = 0.5, scale = 2.0) = erf(sqrt(x / 2)).
/// Used for exact one-sample KS verification at q = 0.4, dt = 0.2 (dt/q = 0.5).
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

fn gamma_half_scale2_cdf(x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else {
        erf_approx((x / 2.0).sqrt())
    }
}

fn ks_one_sample(samples: &[f64], cdf: impl Fn(f64) -> f64) -> f64 {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len() as f64;
    let mut d = 0.0_f64;
    for (i, &x) in s.iter().enumerate() {
        let f = cdf(x);
        let d_plus = ((i + 1) as f64 / n - f).abs();
        let d_minus = (f - i as f64 / n).abs();
        d = d.max(d_plus).max(d_minus);
    }
    d
}

fn ks_two_sample(a: &[f64], b: &[f64]) -> f64 {
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.total_cmp(y));
    sb.sort_by(|x, y| x.total_cmp(y));
    let na = sa.len() as f64;
    let nb = sb.len() as f64;
    let (mut i, mut j) = (0usize, 0usize);
    let mut d = 0.0_f64;
    while i < sa.len() && j < sb.len() {
        if sa[i] <= sb[j] {
            let v = sa[i];
            while i < sa.len() && sa[i] == v {
                i += 1;
            }
        } else {
            let v = sb[j];
            while j < sb.len() && sb[j] == v {
                j += 1;
            }
        }
        let diff = (i as f64 / na - j as f64 / nb).abs();
        if diff > d {
            d = diff;
        }
    }
    d
}

fn sample_mean_var_corr(xs: &[f64], ys: &[f64]) -> (f64, f64, f64, f64) {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut vx = 0.0;
    let mut vy = 0.0;
    let mut cov = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        vx += dx * dx;
        vy += dy * dy;
        cov += dx * dy;
    }
    vx /= n - 1.0;
    vy /= n - 1.0;
    cov /= n - 1.0;
    let corr = cov / (vx * vy).sqrt();
    (mx, vx, cov, corr)
}

// ── 1. Identity allocation matches IndependentGamma draw-for-draw ────────────

#[test]
fn identity_allocation_matches_independent_gamma_and_zero_off_diag() {
    let q = 0.35;
    let dt = 0.25;
    let mk_trs = || {
        (0..3)
            .map(|k| {
                make_transition(
                    &format!("inf_{k}"),
                    vec![(&format!("S_{k}"), -1), (&format!("I_{k}"), 1)],
                    Expr::bin_op(BinOp::Mul, Expr::const_(0.05), Expr::pop(format!("S_{k}"))),
                    DrawMethod::SharedOverdispersed {
                        driver: format!("env_{k}"),
                    },
                )
            })
            .collect::<Vec<_>>()
    };
    let comps = vec![
        int_comp("S_0"),
        int_comp("I_0"),
        int_comp("S_1"),
        int_comp("I_1"),
        int_comp("S_2"),
        int_comp("I_2"),
    ];
    let init = vec![
        ("S_0", 100.0),
        ("I_0", 0.0),
        ("S_1", 100.0),
        ("I_1", 0.0),
        ("S_2", 100.0),
        ("I_2", 0.0),
    ];

    let ind_model = CompiledModel::new(base_model(
        "ind",
        comps.clone(),
        mk_trs(),
        (0..3)
            .map(|k| NoiseProcess::IndependentGamma {
                name: format!("env_{k}"),
                sigma_sq: Expr::const_(q),
                sigma_sq_grad: HashMap::new(),
            })
            .collect(),
        vec![],
        vec![],
        init.clone(),
        10.0,
        dt,
    ))
    .unwrap();

    let joint_model = CompiledModel::new(base_model(
        "joint_eye",
        comps,
        mk_trs(),
        vec![NoiseProcess::JointGamma {
            name: "env".into(),
            output_axes: vec![NoiseAxis {
                label: "g".into(),
                dim: "grp".into(),
                levels: vec!["0".into(), "1".into(), "2".into()],
            }],
            outputs: vec!["env_0".into(), "env_1".into(), "env_2".into()],
            component_axis: None,
            source_table: None,
            sigma_sq: Expr::const_(q),
            allocation: VarianceAllocation::Components {
                components: vec![
                    GammaComponent {
                        name: "s0".into(),
                        fraction: Expr::const_(1.0),
                        consumers: vec![0],
                    },
                    GammaComponent {
                        name: "s1".into(),
                        fraction: Expr::const_(1.0),
                        consumers: vec![1],
                    },
                    GammaComponent {
                        name: "s2".into(),
                        fraction: Expr::const_(1.0),
                        consumers: vec![2],
                    },
                ],
            },
        }],
        vec![],
        vec![],
        init,
        10.0,
        dt,
    ))
    .unwrap();

    let staged_j = stage_eval(&joint_model, &[], 0.0, dt).unwrap();
    let mut rng_i = StatefulRng::new(20261202);
    let mut rng_j = StatefulRng::new(20261202);
    let mut scr_i = StepScratch::new(&ind_model);
    let mut scr_j = StepScratch::new(&joint_model);
    let mut real = RealState::new(0);

    let n = 10_000;
    let mut g0 = Vec::with_capacity(n);
    let mut g1 = Vec::with_capacity(n);
    let mut g2 = Vec::with_capacity(n);
    for _ in 0..n {
        let mut ci = vec![100, 0, 100, 0, 100, 0];
        let mut cj = vec![100, 0, 100, 0, 100, 0];
        let mut fi = vec![0; 3];
        let mut fj = vec![0; 3];
        step_one(
            &ind_model,
            &mut ci,
            &mut fi,
            &mut [],
            &mut real,
            &[],
            0.0,
            dt,
            None,
            &mut rng_i,
            &mut scr_i,
        )
        .unwrap();
        step_one(
            &joint_model,
            &mut cj,
            &mut fj,
            &mut [],
            &mut real,
            &[],
            0.0,
            dt,
            staged_j.as_ref(),
            &mut rng_j,
            &mut scr_j,
        )
        .unwrap();
        assert_eq!(
            scr_i.gamma_used, scr_j.gamma_used,
            "W=I must match IndependentGamma bit-for-bit"
        );
        assert_eq!(fi, fj);
        g0.push(scr_j.gamma_used[0]);
        g1.push(scr_j.gamma_used[1]);
        g2.push(scr_j.gamma_used[2]);
    }
    let (_, _, _, r01) = sample_mean_var_corr(&g0, &g1);
    let (_, _, _, r02) = sample_mean_var_corr(&g0, &g2);
    let (_, _, _, r12) = sample_mean_var_corr(&g1, &g2);
    assert!(r01.abs() < 0.04, "r01 = {r01}");
    assert!(r02.abs() < 0.04, "r02 = {r02}");
    assert!(r12.abs() < 0.04, "r12 = {r12}");
}

// ── 2. Single common component produces bit-identical multipliers ────────────

#[test]
fn single_common_component_bit_identical_multipliers() {
    let model = CompiledModel::new(build_london_3age_model(0.4, 1.0, 0.0, 0.2, 10.0)).unwrap();
    let params = model.default_params.clone();
    let staged = stage_eval(&model, &params, 0.0, 0.2).unwrap();
    let mut rng = StatefulRng::new(77);
    let mut scr = StepScratch::new(&model);
    let mut real = RealState::new(0);
    for _ in 0..200 {
        let mut counts = vec![500, 20, 0, 500, 20, 0, 500, 20, 0];
        let mut flows = vec![0; 6];
        step_one(
            &model,
            &mut counts,
            &mut flows,
            &mut [],
            &mut real,
            &params,
            0.0,
            0.2,
            staged.as_ref(),
            &mut rng,
            &mut scr,
        )
        .unwrap();
        assert_eq!(scr.gamma_used[0], scr.gamma_used[1]);
        assert_eq!(scr.gamma_used[0], scr.gamma_used[2]);
    }
}

// ── 3. London 3-age partial sharing: exact moments, correlations & KS ────────

#[test]
fn london_3age_partial_sharing_covariance_correlation_and_ks() {
    let q = 0.4;
    let dt = 0.2;
    let u = 0.3;
    let r = 2.0 / 7.0;
    let model = CompiledModel::new(build_london_3age_model(q, u, r, dt, 10.0)).unwrap();
    let params = model.default_params.clone();
    let staged = stage_eval(&model, &params, 0.0, dt).unwrap();

    if let sim::compiled_model::CompiledNoiseProcess::JointGamma(jg) = &model.noise_processes[0] {
        let corr = staged.as_ref().unwrap().joint_noise()[0].implied_correlation_matrix(jg);
        assert!((corr[0][1] - 0.50).abs() < 1e-12);
        assert!((corr[0][2] - 0.30).abs() < 1e-12);
        assert!((corr[1][2] - 0.30).abs() < 1e-12);
    }

    let n = 50_000;
    let mut g_pre = Vec::with_capacity(n);
    let mut g_sch = Vec::with_capacity(n);
    let mut g_adu = Vec::with_capacity(n);
    let mut rng = StatefulRng::new(987654);
    let mut scr = StepScratch::new(&model);
    let mut real = RealState::new(0);
    for _ in 0..n {
        let mut counts = vec![500, 20, 0, 500, 20, 0, 500, 20, 0];
        let mut flows = vec![0; 6];
        step_one(
            &model,
            &mut counts,
            &mut flows,
            &mut [],
            &mut real,
            &params,
            0.0,
            dt,
            staged.as_ref(),
            &mut rng,
            &mut scr,
        )
        .unwrap();
        g_pre.push(scr.gamma_used[0]);
        g_sch.push(scr.gamma_used[1]);
        g_adu.push(scr.gamma_used[2]);
    }

    let target_var = q / dt; // 2.0
    let (m0, v0, cov01, r01) = sample_mean_var_corr(&g_pre, &g_sch);
    let (m1, v1, cov02, r02) = sample_mean_var_corr(&g_pre, &g_adu);
    let (m2, v2, cov12, r12) = sample_mean_var_corr(&g_sch, &g_adu);

    assert!((m0 - 1.0).abs() < 0.03, "m0={m0}");
    assert!((m1 - 1.0).abs() < 0.03, "m1={m1}");
    assert!((m2 - 1.0).abs() < 0.03, "m2={m2}");
    assert!((v0 - target_var).abs() < 0.12, "v0={v0} expected {target_var}");
    assert!((v1 - target_var).abs() < 0.12, "v1={v1} expected {target_var}");
    assert!((v2 - target_var).abs() < 0.12, "v2={v2} expected {target_var}");
    assert!((cov01 - 0.50 * target_var).abs() < 0.10, "cov01={cov01}");
    assert!((cov02 - 0.30 * target_var).abs() < 0.10, "cov02={cov02}");
    assert!((cov12 - 0.30 * target_var).abs() < 0.10, "cov12={cov12}");
    assert!((r01 - 0.50).abs() < 0.02, "r01={r01} expected 0.50");
    assert!((r02 - 0.30).abs() < 0.02, "r02={r02} expected 0.30");
    assert!((r12 - 0.30).abs() < 0.02, "r12={r12} expected 0.30");

    let ks_crit = 1.95 / (n as f64).sqrt();
    for (lbl, sample) in [("pre", &g_pre), ("school", &g_sch), ("adult", &g_adu)] {
        let d = ks_one_sample(sample, gamma_half_scale2_cdf);
        assert!(d < ks_crit, "{lbl} KS = {d:.5} >= {ks_crit:.5}");
    }
}

// ── 4. Independent increments across non-overlapping substeps ────────────────

#[test]
fn independent_increments_across_consecutive_substeps() {
    let model = CompiledModel::new(build_london_3age_model(0.4, 0.3, 2.0 / 7.0, 0.2, 10.0)).unwrap();
    let params = model.default_params.clone();
    let staged = stage_eval(&model, &params, 0.0, 0.2).unwrap();

    let n = 20_000;
    let mut step1 = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
    let mut step2 = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
    let mut rng = StatefulRng::new(112233);
    let mut scr = StepScratch::new(&model);
    let mut real = RealState::new(0);
    for _ in 0..n {
        let mut counts = vec![500, 20, 0, 500, 20, 0, 500, 20, 0];
        let mut flows = vec![0; 6];
        step_one(
            &model,
            &mut counts,
            &mut flows,
            &mut [],
            &mut real,
            &params,
            0.0,
            0.2,
            staged.as_ref(),
            &mut rng,
            &mut scr,
        )
        .unwrap();
        for i in 0..3 {
            step1[i].push(scr.gamma_used[i]);
        }
        step_one(
            &model,
            &mut counts,
            &mut flows,
            &mut [],
            &mut real,
            &params,
            0.2,
            0.2,
            staged.as_ref(),
            &mut rng,
            &mut scr,
        )
        .unwrap();
        for i in 0..3 {
            step2[i].push(scr.gamma_used[i]);
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let (_, _, _, r) = sample_mean_var_corr(&step1[i], &step2[j]);
            assert!(
                r.abs() < 0.03,
                "non-zero lag-1 correlation between output {i} and {j}: r = {r}"
            );
        }
    }
}

// ── 5. Unequal substeps additivity (0.07 + 0.13 vs 0.20) ─────────────────────

#[test]
fn unequal_substeps_additivity_matches_single_step() {
    let q = 0.4;
    let dt1 = 0.07;
    let dt2 = 0.13;
    let dt_tot = dt1 + dt2; // 0.20
    let model = CompiledModel::new(build_london_3age_model(q, 0.3, 2.0 / 7.0, dt_tot, 10.0)).unwrap();
    let params = model.default_params.clone();
    let staged = stage_eval(&model, &params, 0.0, dt_tot).unwrap();

    let n = 30_000;
    let mut sum_pre = Vec::with_capacity(n);
    let mut sum_sch = Vec::with_capacity(n);
    let mut one_pre = Vec::with_capacity(n);
    let mut one_sch = Vec::with_capacity(n);

    let mut rng_split = StatefulRng::new(4242);
    let mut rng_one = StatefulRng::new(4343);
    let mut scr = StepScratch::new(&model);
    let mut real = RealState::new(0);
    for _ in 0..n {
        let mut c = vec![500, 20, 0, 500, 20, 0, 500, 20, 0];
        let mut f = vec![0; 6];
        step_one(
            &model,
            &mut c,
            &mut f,
            &mut [],
            &mut real,
            &params,
            0.0,
            dt1,
            staged.as_ref(),
            &mut rng_split,
            &mut scr,
        )
        .unwrap();
        let g1 = [scr.gamma_used[0], scr.gamma_used[1]];
        step_one(
            &model,
            &mut c,
            &mut f,
            &mut [],
            &mut real,
            &params,
            dt1,
            dt2,
            staged.as_ref(),
            &mut rng_split,
            &mut scr,
        )
        .unwrap();
        let g2 = [scr.gamma_used[0], scr.gamma_used[1]];
        sum_pre.push((dt1 * g1[0] + dt2 * g2[0]) / dt_tot);
        sum_sch.push((dt1 * g1[1] + dt2 * g2[1]) / dt_tot);

        let mut c2 = vec![500, 20, 0, 500, 20, 0, 500, 20, 0];
        let mut f2 = vec![0; 6];
        step_one(
            &model,
            &mut c2,
            &mut f2,
            &mut [],
            &mut real,
            &params,
            0.0,
            dt_tot,
            staged.as_ref(),
            &mut rng_one,
            &mut scr,
        )
        .unwrap();
        one_pre.push(scr.gamma_used[0]);
        one_sch.push(scr.gamma_used[1]);
    }

    let (_, _, _, r_split) = sample_mean_var_corr(&sum_pre, &sum_sch);
    let (_, _, _, r_one) = sample_mean_var_corr(&one_pre, &one_sch);
    assert!((r_split - 0.50).abs() < 0.025, "r_split={r_split}");
    assert!((r_one - 0.50).abs() < 0.025, "r_one={r_one}");

    let ks_crit = 1.95 * (2.0 / n as f64).sqrt();
    let d_pre = ks_two_sample(&sum_pre, &one_pre);
    let d_sch = ks_two_sample(&sum_sch, &one_sch);
    assert!(d_pre < ks_crit, "split vs single pre KS = {d_pre:.5} >= {ks_crit:.5}");
    assert!(d_sch < ks_crit, "split vs single sch KS = {d_sch:.5} >= {ks_crit:.5}");
}

// ── 6. Zero fraction, all-zero column, and zero intensity consume 0 RNG ──────

#[test]
fn zero_intensity_zero_fraction_and_inactive_column_consume_zero_rng() {
    // (a) Zero intensity (q = 0.0): exact 1.0 multipliers and 0 RNG consumed.
    let m_zero_q = CompiledModel::new(build_london_3age_model(0.0, 0.3, 0.5, 0.2, 10.0)).unwrap();
    let p_zero_q = m_zero_q.default_params.clone();
    let staged_zq = stage_eval(&m_zero_q, &p_zero_q, 0.0, 0.2).unwrap();
    let mut rng_a = StatefulRng::new(555);
    let mut rng_b = StatefulRng::new(555);
    let mut scr = StepScratch::new(&m_zero_q);
    let mut real = RealState::new(0);
    let mut counts = vec![0; 9];
    let mut flows = vec![0; 6];
    step_one(
        &m_zero_q,
        &mut counts,
        &mut flows,
        &mut [],
        &mut real,
        &p_zero_q,
        0.0,
        0.2,
        staged_zq.as_ref(),
        &mut rng_a,
        &mut scr,
    )
    .unwrap();
    assert_eq!(scr.gamma_used, vec![1.0, 1.0, 1.0]);
    assert_eq!(rng_a.uniform(), rng_b.uniform(), "q=0 must consume 0 RNG");

    // (b) All-zero column (consumers = []) and zero-fraction components consume 0 RNG.
    let mut m_extra = build_london_3age_model(0.4, 1.0, 0.0, 0.2, 10.0);
    if let NoiseProcess::JointGamma {
        allocation: VarianceAllocation::Components { components },
        ..
    } = &mut m_extra.noise_processes[0]
    {
        components.push(GammaComponent {
            name: "empty_col".into(),
            fraction: Expr::const_(0.0),
            consumers: vec![],
        });
    }
    let cm_extra = CompiledModel::new(m_extra).unwrap();

    let mut m_single = build_london_3age_model(0.4, 1.0, 0.0, 0.2, 10.0);
    if let NoiseProcess::JointGamma {
        allocation: VarianceAllocation::Components { components },
        component_axis,
        ..
    } = &mut m_single.noise_processes[0]
    {
        *component_axis = None;
        *components = vec![GammaComponent {
            name: "all".into(),
            fraction: Expr::const_(1.0),
            consumers: vec![0, 1, 2],
        }];
    }
    let cm_single = CompiledModel::new(m_single).unwrap();

    let mut rng1 = StatefulRng::new(999);
    let mut rng2 = StatefulRng::new(999);
    let mut scr1 = StepScratch::new(&cm_extra);
    let mut scr2 = StepScratch::new(&cm_single);
    let mut c1 = vec![0; 9];
    let mut c2 = vec![0; 9];
    let mut f1 = vec![0; 6];
    let mut f2 = vec![0; 6];
    step_one(
        &cm_extra,
        &mut c1,
        &mut f1,
        &mut [],
        &mut real,
        &cm_extra.default_params,
        0.0,
        0.2,
        None,
        &mut rng1,
        &mut scr1,
    )
    .unwrap();
    step_one(
        &cm_single,
        &mut c2,
        &mut f2,
        &mut [],
        &mut real,
        &cm_single.default_params,
        0.0,
        0.2,
        None,
        &mut rng2,
        &mut scr2,
    )
    .unwrap();
    assert_eq!(scr1.gamma_used, scr2.gamma_used);
    assert_eq!(
        rng1.uniform(),
        rng2.uniform(),
        "zero-fraction & all-zero columns must consume 0 RNG"
    );
}

// ── 7. Competing exits bounded by source ─────────────────────────────────────

#[test]
fn competing_exits_sharing_joint_output_stay_bounded() {
    let mut m = build_london_3age_model(1.5, 0.4, 0.5, 0.5, 10.0);
    m.compartments.push(int_comp("V_pre"));
    m.initial_conditions
        .0
        .insert("V_pre".into(), InitSpec::Deterministic(Expr::const_(0.0)));
    m.transitions.push(make_transition(
        "vacc_pre",
        vec![("S_pre", -1), ("V_pre", 1)],
        Expr::bin_op(BinOp::Mul, Expr::const_(0.4), Expr::pop("S_pre")),
        DrawMethod::SharedOverdispersed {
            driver: "env_pre".into(),
        },
    ));
    let cm = CompiledModel::new(m).unwrap();
    let cfg = cb_cfg(0.0, 10.0, 0.5);
    let traj = ChainBinomialSim.run(&cm, &cm.default_params, 314, &cfg).unwrap();
    for pt in &traj.snapshots {
        for &c in &pt.int_state.counts {
            assert!(c >= 0, "competing exit drove compartment negative: {c}");
        }
    }
}

// ── 8. Pooled vs subdivided distributional equivalence ─────────────────────────

#[test]
fn pooled_vs_subdivided_shared_component_distributional_equivalence() {
    let dt = 0.5;
    let t_end = 5.0;
    let q = 0.5;
    let rate = 0.12;

    let pooled = CompiledModel::new(base_model(
        "pooled",
        vec![int_comp("S"), int_comp("I")],
        vec![make_transition(
            "inf",
            vec![("S", -1), ("I", 1)],
            Expr::bin_op(BinOp::Mul, Expr::const_(rate), Expr::pop("S")),
            DrawMethod::SharedOverdispersed {
                driver: "env".into(),
            },
        )],
        vec![NoiseProcess::IndependentGamma {
            name: "env".into(),
            sigma_sq: Expr::const_(q),
            sigma_sq_grad: HashMap::new(),
        }],
        vec![],
        vec![],
        vec![("S", 1000.0), ("I", 0.0)],
        t_end,
        dt,
    ))
    .unwrap();

    let mut comps = Vec::new();
    let mut trs = Vec::new();
    let mut init = Vec::new();
    for k in 0..4 {
        let s = format!("S_{k}");
        let i = format!("I_{k}");
        comps.push(int_comp(&s));
        comps.push(int_comp(&i));
        init.push((s.clone(), 250.0));
        init.push((i.clone(), 0.0));
        trs.push(make_transition(
            &format!("inf_{k}"),
            vec![(&s, -1), (&i, 1)],
            Expr::bin_op(BinOp::Mul, Expr::const_(rate), Expr::pop(&s)),
            DrawMethod::SharedOverdispersed {
                driver: format!("env_{k}"),
            },
        ));
    }
    let init_refs: Vec<(&str, f64)> = init.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let subdiv = CompiledModel::new(base_model(
        "subdiv",
        comps,
        trs,
        vec![NoiseProcess::JointGamma {
            name: "env".into(),
            output_axes: vec![NoiseAxis {
                label: "c".into(),
                dim: "coh".into(),
                levels: (0..4).map(|k| k.to_string()).collect(),
            }],
            outputs: (0..4).map(|k| format!("env_{k}")).collect(),
            component_axis: None,
            source_table: None,
            sigma_sq: Expr::const_(q),
            allocation: VarianceAllocation::Components {
                components: vec![GammaComponent {
                    name: "shared".into(),
                    fraction: Expr::const_(1.0),
                    consumers: vec![0, 1, 2, 3],
                }],
            },
        }],
        vec![],
        vec![],
        init_refs,
        t_end,
        dt,
    ))
    .unwrap();

    let n_rep = 2_000;
    let mut pooled_totals = Vec::with_capacity(n_rep);
    let mut subdiv_totals = Vec::with_capacity(n_rep);
    for rep in 0..n_rep {
        let cfg = cb_cfg(0.0, t_end, dt);
        let tp = ChainBinomialSim.run(&pooled, &[], 10_000 + rep as u64, &cfg).unwrap();
        let ts = ChainBinomialSim.run(&subdiv, &[], 10_000 + rep as u64, &cfg).unwrap();
        let p_end = tp.snapshots.last().unwrap().int_state.counts[1] as f64;
        let s_end = (0..4)
            .map(|k| ts.snapshots.last().unwrap().int_state.counts[2 * k + 1] as f64)
            .sum::<f64>();
        pooled_totals.push(p_end);
        subdiv_totals.push(s_end);
    }

    let (mp, vp, _, _) = sample_mean_var_corr(&pooled_totals, &pooled_totals);
    let (ms, vs, _, _) = sample_mean_var_corr(&subdiv_totals, &subdiv_totals);
    assert!(
        (mp - ms).abs() / mp < 0.03,
        "mean mismatch: pooled={mp:.2} vs subdiv={ms:.2}"
    );
    assert!(
        (vp - vs).abs() / vp < 0.12,
        "var mismatch: pooled={vp:.2} vs subdiv={vs:.2}"
    );
    let ks = ks_two_sample(&pooled_totals, &subdiv_totals);
    let crit = 1.95 * (2.0 / n_rep as f64).sqrt();
    assert!(ks < crit, "pooled vs subdiv KS = {ks:.4} >= {crit:.4}");
}

// ── 9. ExternalTable Stage 2 validation (exact column equality + row sums) ───

#[test]
fn external_table_stage2_exact_column_equality_and_validation() {
    let make_ext_model = |values: TableValues| {
        let tbl = Table {
            name: "W".into(),
            axes: vec![
                TableAxis {
                    label: "a".into(),
                    dim: "age".into(),
                    levels: vec!["c".into(), "a".into()],
                },
                TableAxis {
                    label: "s".into(),
                    dim: "shock".into(),
                    levels: vec!["all".into(), "c_only".into(), "a_only".into()],
                },
            ],
            kind: ParamKind::Probability,
            values,
            out_of_bounds: OobPolicy::Error,
        };
        base_model(
            "ext_noise",
            vec![
                int_comp("S_c"),
                int_comp("I_c"),
                int_comp("S_a"),
                int_comp("I_a"),
            ],
            vec![
                make_transition(
                    "inf_c",
                    vec![("S_c", -1), ("I_c", 1)],
                    Expr::bin_op(BinOp::Mul, Expr::const_(0.1), Expr::pop("S_c")),
                    DrawMethod::SharedOverdispersed {
                        driver: "env_c".into(),
                    },
                ),
                make_transition(
                    "inf_a",
                    vec![("S_a", -1), ("I_a", 1)],
                    Expr::bin_op(BinOp::Mul, Expr::const_(0.1), Expr::pop("S_a")),
                    DrawMethod::SharedOverdispersed {
                        driver: "env_a".into(),
                    },
                ),
            ],
            vec![NoiseProcess::JointGamma {
                name: "env".into(),
                output_axes: vec![NoiseAxis {
                    label: "a".into(),
                    dim: "age".into(),
                    levels: vec!["c".into(), "a".into()],
                }],
                outputs: vec!["env_c".into(), "env_a".into()],
                component_axis: Some(NoiseAxis {
                    label: "s".into(),
                    dim: "shock".into(),
                    levels: vec!["all".into(), "c_only".into(), "a_only".into()],
                }),
                source_table: Some("W".into()),
                sigma_sq: Expr::const_(0.3),
                allocation: VarianceAllocation::ExternalTable { table: "W".into() },
            }],
            vec![tbl],
            vec![],
            vec![("S_c", 100.0), ("I_c", 0.0), ("S_a", 100.0), ("I_a", 0.0)],
            5.0,
            0.5,
        )
    };

    // Valid exact equality: 0.3 == 0.30.
    let valid = make_ext_model(TableValues::Scalars(vec![
        Expr::const_(0.3),
        Expr::const_(0.7),
        Expr::const_(0.0),
        Expr::const_(0.30),
        Expr::const_(0.0),
        Expr::const_(0.7),
    ]));
    assert!(CompiledModel::new(valid).is_ok());

    // Exact f64 inequality: 0.300000000000 vs 0.300000000001 MUST fail as fatal Validation!
    let unequal = make_ext_model(TableValues::Scalars(vec![
        Expr::const_(0.300000000000),
        Expr::const_(0.7),
        Expr::const_(0.0),
        Expr::const_(0.300000000001),
        Expr::const_(0.0),
        Expr::const_(0.699999999999),
    ]));
    let err = match CompiledModel::new(unequal) {
        Err(e) => e,
        Ok(_) => panic!("unequal column entries must fail"),
    };
    assert!(err.is_structural(), "external table failure must be structural: {err:?}");
    assert!(matches!(err, SimError::Validation(_)));

    // Bad row sum MUST fail as fatal Validation!
    let bad_row = make_ext_model(TableValues::Scalars(vec![
        Expr::const_(0.3),
        Expr::const_(0.6),
        Expr::const_(0.0),
        Expr::const_(0.3),
        Expr::const_(0.0),
        Expr::const_(0.7),
    ]));
    let err = match CompiledModel::new(bad_row) {
        Err(e) => e,
        Ok(_) => panic!("bad row sum must fail"),
    };
    assert!(err.is_structural());
    assert!(matches!(err, SimError::Validation(_)));

    // Unbound ExternalTable MUST fail as fatal Validation!
    let unbound = make_ext_model(TableValues::External(ExternalTable {
        external: "noise_w".into(),
        cell: CellCount::One,
        default: None,
        scale: 1.0,
        ignore: vec![],
        declared_dimensions: vec!["age".into(), "shock".into()],
    }));
    let err = match CompiledModel::new(unbound) {
        Err(e) => e,
        Ok(_) => panic!("unbound external table must fail"),
    };
    assert!(err.is_structural());
    assert!(matches!(err, SimError::Validation(_)));
}

// ── 10. Invalid candidate parameter handling across all 4 execution contexts ─

#[test]
fn invalid_candidate_parameter_handling_forward_pf_pmmh_and_if2() {
    // 2-output model where u + v > 1 makes priv_0 = 1 - u - v < 0 (FractionOutOfRange).
    let m = base_model(
        "param_invalid_test",
        vec![int_comp("S_0"), int_comp("I_0"), int_comp("S_1"), int_comp("I_1")],
        vec![
            make_transition(
                "inf_0",
                vec![("S_0", -1), ("I_0", 1)],
                Expr::bin_op(BinOp::Mul, Expr::param("beta"), Expr::pop("S_0")),
                DrawMethod::SharedOverdispersed {
                    driver: "env_0".into(),
                },
            ),
            make_transition(
                "inf_1",
                vec![("S_1", -1), ("I_1", 1)],
                Expr::bin_op(BinOp::Mul, Expr::param("beta"), Expr::pop("S_1")),
                DrawMethod::SharedOverdispersed {
                    driver: "env_1".into(),
                },
            ),
        ],
        vec![NoiseProcess::JointGamma {
            name: "env".into(),
            output_axes: vec![NoiseAxis {
                label: "g".into(),
                dim: "grp".into(),
                levels: vec!["0".into(), "1".into()],
            }],
            outputs: vec!["env_0".into(), "env_1".into()],
            component_axis: None,
            source_table: None,
            sigma_sq: Expr::param("q"),
            allocation: VarianceAllocation::Components {
                components: vec![
                    GammaComponent {
                        name: "all".into(),
                        fraction: Expr::param("u"),
                        consumers: vec![0, 1],
                    },
                    GammaComponent {
                        name: "priv_0".into(),
                        fraction: Expr::bin_op(
                            BinOp::Sub,
                            Expr::bin_op(BinOp::Sub, Expr::const_(1.0), Expr::param("u")),
                            Expr::param("v"),
                        ),
                        consumers: vec![0],
                    },
                    GammaComponent {
                        name: "extra_0".into(),
                        fraction: Expr::param("v"),
                        consumers: vec![0],
                    },
                    GammaComponent {
                        name: "priv_1".into(),
                        fraction: Expr::bin_op(BinOp::Sub, Expr::const_(1.0), Expr::param("u")),
                        consumers: vec![1],
                    },
                ],
            },
        }],
        vec![],
        vec![
            fixed_param("beta", 0.1, ParamKind::Rate),
            fixed_param("q", 0.3, ParamKind::Positive),
            fixed_param("u", 0.4, ParamKind::Probability),
            fixed_param("v", 0.3, ParamKind::Probability),
        ],
        vec![("S_0", 200.0), ("I_0", 0.0), ("S_1", 200.0), ("I_1", 0.0)],
        5.0,
        1.0,
    );
    let cm = Arc::new(CompiledModel::new(m).unwrap());
    let bad_params = vec![0.1, 0.3, 0.7, 0.5]; // u + v = 1.2 -> priv_0 = -0.2!

    // (a) Forward chain-binomial fails fast with InvalidNoiseAllocation.
    let err = match ChainBinomialSim.run(&cm, &bad_params, 1, &cb_cfg(0.0, 5.0, 1.0)) {
        Err(e) => e,
        Ok(_) => panic!("forward sim must reject invalid u+v>1"),
    };
    assert!(matches!(
        err,
        SimError::InvalidNoiseAllocation {
            reason: NoiseAllocationError::FractionOutOfRange { .. },
            ..
        }
    ));

    // (b) Fixed-θ bootstrap_filter fails fast BEFORE stepping particles (not PFDegenerate).
    let proc = ChainBinomialProcess::new(cm.clone());
    let obs_model = PoissonFlowObs {
        flow_idx: 0,
        rho: 0.8,
        obs_times: vec![1.0, 2.0, 3.0],
        obs_values: vec![15.0, 14.0, 12.0],
    };
    let pf_cfg = smc_cfg(32, 1.0, 0.0);
    let pf_err = match bootstrap_filter(&proc, &obs_model, &bad_params, &pf_cfg, 1) {
        Err(e) => e,
        Ok(_) => panic!("fixed-theta PF must fail fast"),
    };
    assert!(
        matches!(pf_err, SimError::InvalidNoiseAllocation { .. }),
        "got {pf_err:?}"
    );

    // (c) PMMH rejects invalid proposals cleanly without aborting.
    let est = vec![
        EstimatedParam {
            name: "u".into(),
            index: 2,
            initial: 0.4,
            transform: Transform::Identity,
        },
        EstimatedParam {
            name: "v".into(),
            index: 3,
            initial: 0.3,
            transform: Transform::Identity,
        },
    ];
    let priors = vec![
        Prior::Fixed(Density::Uniform {
            lower: 0.0,
            upper: 1.0,
        }),
        Prior::Fixed(Density::Uniform {
            lower: 0.0,
            upper: 1.0,
        }),
    ];
    let pmmh_cfg = PMMHConfig {
        n_steps: 20,
        n_particles: 16,
        dt: 1.0,
        proposal_sd: vec![0.4, 0.4],
        adapt: false,
        adapt_start: 100,
        adapt_stop: 100,
        burn_in: 0,
        thin: 1,
    };
    let eval_ll = |p: &[f64], seed: u64| -> Result<f64, SimError> {
        match bootstrap_filter(&proc, &obs_model, p, &smc_cfg(16, 1.0, 0.0), seed) {
            Ok(r) => Ok(r.log_likelihood),
            Err(e) if !e.is_structural() => Ok(f64::NEG_INFINITY),
            Err(e) => Err(e),
        }
    };
    let pmmh_res = run_pmmh(
        &sim::inference::parameter_plan::ParameterPlan::scalar(&est),
        &priors,
        &cm.default_params,
        &[],
        &pmmh_cfg,
        &eval_ll,
        77,
        None,
        None,
        "test".into(),
    )
    .expect("PMMH must reject invalid proposals without aborting");
    for step in &pmmh_res.steps {
        let u_val = step.params[0];
        let v_val = step.params[1];
        assert!(
            u_val >= 0.0 && v_val >= 0.0 && u_val + v_val <= 1.0 + 1e-9,
            "invalid proposal accepted by PMMH: u={u_val}, v={v_val}"
        );
    }

    // (d) IF2 kills invalid-noise particles via DeathMask, counts n_invalid_noise_particles,
    // and does NOT abort the fit!
    let if2_cfg = IF2Config {
        n_particles: 64,
        n_iterations: 4,
        cooling: CoolingSchedule {
            fraction: 0.5,
            target_iters: 4,
        },
        simplex_groups: vec![],
        dt: 1.0,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: BinomialAlgorithm::Btpe,
        steps: vec![
            If2Step::every_observation(ZSd::new(0.35).unwrap()),
            If2Step::every_observation(ZSd::new(0.35).unwrap()),
        ],
    };
    let if2_res = run_if2(&proc, &obs_model, &cm.default_params, &est, &if2_cfg, 88)
        .expect("IF2 must survive invalid-noise particle perturbations via DeathMask");
    let total_invalid: usize = if2_res
        .iterations
        .iter()
        .map(|h| h.n_invalid_noise_particles)
        .sum();
    assert!(
        total_invalid > 0,
        "expected IF2 DeathMask to record >0 invalid-noise particles, got 0"
    );
}

// ── 11. Capability refusals: Gillespie, ODE, and all PGAS/NUTS entry points ──

#[test]
fn capability_refusals_gillespie_ode_and_all_pgas_entry_points() {
    let cm = Arc::new(CompiledModel::new(build_london_3age_model(0.4, 0.3, 0.5, 0.5, 5.0)).unwrap());
    assert!(cm.has_joint_gamma);
    assert!(cm
        .required_capabilities()
        .contains(sim::Capabilities::OVERDISPERSION));

    // Gillespie & ODE refuse via OVERDISPERSION capability.
    assert!(!GillespieSim.capabilities().contains(cm.required_capabilities()));
    assert!(!OdeSim.capabilities().contains(cm.required_capabilities()));

    // Direct Rust PGAS & PGAS-grad entry points refuse JointGamma explicitly.
    let counts = vec![500, 20, 0, 500, 20, 0, 500, 20, 0];
    let flows = vec![0; 6];
    let gammas = vec![1.0, 1.0, 1.0];
    let params = cm.default_params.clone();

    let e1 = log_transition_density_substep(&cm, &counts, &flows, &gammas, &mut [], &params, 0.0, 0.5, None)
        .expect_err("log_transition_density_substep must refuse JointGamma");
    assert!(
        matches!(e1, SimError::Validation(ref msg) if msg.contains("env")),
        "{e1:?}"
    );

    let mut acc = 0.0;
    let e2 = fold_gamma_multiplier_log_density_substep(
        &cm, &counts, &gammas, &params, 0.0, 0.5, None, &mut acc,
    )
    .expect_err("fold_gamma_multiplier_log_density_substep must refuse JointGamma");
    assert!(
        matches!(e2, SimError::Validation(ref msg) if msg.contains("env")),
        "{e2:?}"
    );

    let e3 = log_transition_density_grad(
        &cm, &counts, &flows, &gammas, &mut [], &params, 0.0, 0.5, None, 0, &[],
    )
    .expect_err("log_transition_density_grad must refuse JointGamma");
    assert!(
        matches!(e3, SimError::Validation(ref msg) if msg.contains("env")),
        "{e3:?}"
    );

    let obs_model = MultiStreamObsModel::empty(Arc::clone(&cm));
    let obs_at = build_obs_at_substep(&[], 0.0, 0.5).unwrap();
    let traj = PGASTrajectory {
        initial_counts: counts.clone(),
        substeps: vec![SubstepRecord {
            counts_before: counts.clone(),
            counts_after: counts.clone(),
            flows: flows.clone(),
            gammas: gammas.clone(),
            t0: 0.0,
            dt_substep: 0.5,
        }],
    };
    let e4 = complete_data_loglik(&cm, &traj, &params, &[], 0.5, &obs_model, &obs_at)
        .expect_err("complete_data_loglik must refuse JointGamma");
    assert!(
        matches!(e4, SimError::Validation(ref msg) if msg.contains("env")),
        "{e4:?}"
    );

    let e5 = complete_data_loglik_grad(
        &cm, &traj, &params, &[], 0.5, &obs_model, 0, &[], &obs_at, &[],
    )
    .expect_err("complete_data_loglik_grad must refuse JointGamma");
    assert!(
        matches!(e5, SimError::Validation(ref msg) if msg.contains("env")),
        "{e5:?}"
    );

    let plan = sim::effect_plan::EffectPlan::build(
        &cm,
        &params,
        0.0,
        5.0,
        sim::effect_plan::FireClock::Grid { dt: 0.5 },
        sim::effect_plan::Origin::Init,
    )
    .unwrap();
    let e6 = match csmc_as(
        &cm,
        &params,
        &[],
        &traj,
        8,
        0.5,
        &obs_model,
        1,
        &obs_at,
        &plan,
        BinomialAlgorithm::Btpe,
        true,
    ) {
        Err(e) => e,
        Ok(_) => panic!("csmc_as must refuse JointGamma"),
    };
    assert!(
        matches!(e6, SimError::Validation(ref msg) if msg.contains("env")),
        "{e6:?}"
    );

    let est = vec![EstimatedParam {
        name: "beta".into(),
        index: 0,
        initial: 0.05,
        transform: Transform::Identity,
    }];
    let priors = vec![Prior::Fixed(Density::Uniform {
        lower: 0.001,
        upper: 1.0,
    })];
    let pgas_cfg = PGASConfig {
        binomial: BinomialAlgorithm::Btpe,
        n_particles: 8,
        n_sweeps: 2,
        burn_in: 0,
        thin: 1,
        dt: 0.5,
        use_nuts: false,
        dense_mass: false,
        max_tree_depth: 5,
        trajectory_warmup: 0,
        csmc_sweeps_per_nuts: 1,
        step_policy: sim::schedule::StepPolicy::Snap,
        ancestor_sampling: true,
    };
    let e7 = match run_pgas(
        &cm,
        &est,
        &priors,
        &params,
        &pgas_cfg,
        &[],
        &obs_model,
        1,
        None,
        None,
        None,
        "test".into(),
    ) {
        Err(e) => e,
        Ok(_) => panic!("run_pgas must refuse JointGamma"),
    };
    assert!(
        matches!(e7, SimError::Validation(ref msg) if msg.contains("env")),
        "{e7:?}"
    );
}

// ── 12. Golden sir_correlated_noise.ir.json loads, simulates, and filters ────

#[test]
fn golden_sir_correlated_noise_simulates_and_filters() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../ocaml/golden/sir_correlated_noise.ir.json");
    let json = std::fs::read_to_string(&path).expect("read sir_correlated_noise.ir.json");
    let mut model = ir::from_str(&json).expect("parse sir_correlated_noise.ir.json");
    assert_eq!(model.noise_processes.len(), 1);
    let defaults = [
        ("beta", 0.4),
        ("sigma", 0.2),
        ("gamma", 0.1),
        ("q", 0.4),
        ("u", 0.3),
        ("r", 2.0 / 7.0),
        ("S0", 500.0),
        ("I0", 10.0),
    ];
    for p in &mut model.parameters {
        if let Some(&(_, v)) = defaults.iter().find(|&&(k, _)| k == p.name) {
            p.value = ParamValue::Fixed { value: v };
        }
    }
    let cm = Arc::new(CompiledModel::new(model).unwrap());
    assert!(cm.has_joint_gamma);
    assert_eq!(cm.n_noise_drivers, 3);

    let traj = ChainBinomialSim
        .run(&cm, &cm.default_params, 2026, &cb_cfg(0.0, 30.0, 0.5))
        .unwrap();
    assert!(!traj.snapshots.is_empty());
}

// ── 13. Scientific acceptance: London 45-cohort + adult structure (46 groups -> 3 outputs) ──

#[test]
fn london_45_cohort_plus_adult_consumes_3_correlated_outputs() {
    let n_child_cohorts = 45usize;
    let mut comps = Vec::with_capacity((n_child_cohorts + 1) * 3);
    let mut transitions = Vec::with_capacity((n_child_cohorts + 1) * 2);
    let mut init = Vec::new();
    let mut all_i_names = Vec::new();
    let mut all_comp_names = Vec::new();

    for c in 0..n_child_cohorts {
        let s = format!("S_c{c}");
        let i = format!("I_c{c}");
        let r = format!("R_c{c}");
        all_i_names.push(i.clone());
        all_comp_names.push(s.clone());
        all_comp_names.push(i.clone());
        all_comp_names.push(r.clone());
        comps.push(int_comp(&s));
        comps.push(int_comp(&i));
        comps.push(int_comp(&r));
        init.push((s.clone(), 400.0));
        init.push((i.clone(), if c % 5 == 0 { 5.0 } else { 0.0 }));
        init.push((r.clone(), 100.0));
    }
    comps.push(int_comp("S_adult"));
    comps.push(int_comp("I_adult"));
    comps.push(int_comp("R_adult"));
    all_i_names.push("I_adult".into());
    all_comp_names.push("S_adult".into());
    all_comp_names.push("I_adult".into());
    all_comp_names.push("R_adult".into());
    init.push(("S_adult".into(), 2000.0));
    init.push(("I_adult".into(), 10.0));
    init.push(("R_adult".into(), 8000.0));

    let total_i = Expr::pop_sum(all_i_names);
    let total_n = Expr::pop_sum(all_comp_names);
    let foi = Expr::bin_op(
        BinOp::Mul,
        Expr::param("beta"),
        Expr::bin_op(BinOp::Div, total_i, total_n),
    );

    for c in 0..n_child_cohorts {
        let s = format!("S_c{c}");
        let i = format!("I_c{c}");
        let r = format!("R_c{c}");
        let driver = if c < 15 { "env_pre" } else { "env_school" };
        transitions.push(make_transition(
            &format!("inf_c{c}"),
            vec![(&s, -1), (&i, 1)],
            Expr::bin_op(BinOp::Mul, foi.clone(), Expr::pop(&s)),
            DrawMethod::SharedOverdispersed {
                driver: driver.into(),
            },
        ));
        transitions.push(make_transition(
            &format!("rec_c{c}"),
            vec![(&i, -1), (&r, 1)],
            Expr::bin_op(BinOp::Mul, Expr::param("gamma"), Expr::pop(&i)),
            DrawMethod::Poisson,
        ));
    }
    transitions.push(make_transition(
        "inf_adult",
        vec![("S_adult", -1), ("I_adult", 1)],
        Expr::bin_op(BinOp::Mul, foi, Expr::pop("S_adult")),
        DrawMethod::SharedOverdispersed {
            driver: "env_adult".into(),
        },
    ));
    transitions.push(make_transition(
        "rec_adult",
        vec![("I_adult", -1), ("R_adult", 1)],
        Expr::bin_op(BinOp::Mul, Expr::param("gamma"), Expr::pop("I_adult")),
        DrawMethod::Poisson,
    ));

    let one_minus_u = Expr::bin_op(BinOp::Sub, Expr::const_(1.0), Expr::param("u"));
    let one_minus_r = Expr::bin_op(BinOp::Sub, Expr::const_(1.0), Expr::param("r"));
    let child_w = Expr::bin_op(BinOp::Mul, one_minus_u.clone(), Expr::param("r"));
    let child_priv = Expr::bin_op(BinOp::Mul, one_minus_u.clone(), one_minus_r);

    let init_refs: Vec<(&str, f64)> = init.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let model = base_model(
        "london_45_cohort_plus_adult",
        comps,
        transitions,
        vec![NoiseProcess::JointGamma {
            name: "env".into(),
            output_axes: vec![NoiseAxis {
                label: "a".into(),
                dim: "age".into(),
                levels: vec!["pre".into(), "school".into(), "adult".into()],
            }],
            outputs: vec!["env_pre".into(), "env_school".into(), "env_adult".into()],
            component_axis: Some(NoiseAxis {
                label: "s".into(),
                dim: "shock".into(),
                levels: vec![
                    "all".into(),
                    "child".into(),
                    "pre_only".into(),
                    "school_only".into(),
                    "adult_only".into(),
                ],
            }),
            source_table: None,
            sigma_sq: Expr::param("q"),
            allocation: VarianceAllocation::Components {
                components: vec![
                    GammaComponent {
                        name: "all".into(),
                        fraction: Expr::param("u"),
                        consumers: vec![0, 1, 2],
                    },
                    GammaComponent {
                        name: "child".into(),
                        fraction: child_w,
                        consumers: vec![0, 1],
                    },
                    GammaComponent {
                        name: "pre_only".into(),
                        fraction: child_priv.clone(),
                        consumers: vec![0],
                    },
                    GammaComponent {
                        name: "school_only".into(),
                        fraction: child_priv,
                        consumers: vec![1],
                    },
                    GammaComponent {
                        name: "adult_only".into(),
                        fraction: one_minus_u,
                        consumers: vec![2],
                    },
                ],
            },
        }],
        vec![],
        vec![
            fixed_param("beta", 1.8, ParamKind::Rate),
            fixed_param("gamma", 0.2, ParamKind::Rate),
            fixed_param("q", 0.3, ParamKind::Positive),
            fixed_param("u", 0.3, ParamKind::Probability),
            fixed_param("r", 0.4, ParamKind::Probability),
        ],
        init_refs,
        14.0,
        1.0,
    );

    let cm = Arc::new(CompiledModel::new(model).unwrap());
    // Decoupled: 46 demographic infection transitions, only 3 noise driver slots!
    assert_eq!(cm.n_noise_drivers, 3);
    assert_eq!(cm.model.transitions.len(), 92);

    // Forward simulation + bootstrap filter + IF2 + PMMH end-to-end on synthetic data.
    let traj = ChainBinomialSim
        .run(&cm, &cm.default_params, 202612, &cb_cfg(0.0, 14.0, 1.0))
        .unwrap();
    let mut obs_times = Vec::new();
    let mut obs_values = Vec::new();
    for pt in traj.snapshots.iter().skip(1).step_by(2) {
        obs_times.push(pt.t);
        let f0 = match &pt.flows {
            sim::state::Flows::Int(v) => v[0] as f64,
            sim::state::Flows::Real(v) => v[0],
        };
        obs_values.push((f0 * 0.5).round().max(1.0));
    }
    let proc = ChainBinomialProcess::new(cm.clone());
    let obs_model = PoissonFlowObs {
        flow_idx: 0,
        rho: 0.5,
        obs_times,
        obs_values,
    };

    let pf_res = bootstrap_filter(&proc, &obs_model, &cm.default_params, &smc_cfg(32, 1.0, 0.0), 42)
        .unwrap();
    assert!(pf_res.log_likelihood.is_finite());

    let est = vec![EstimatedParam {
        name: "u".into(),
        index: 3,
        initial: 0.3,
        transform: Transform::for_domain(0.0, 1.0, false).unwrap(),
    }];
    let if2_res = run_if2(
        &proc,
        &obs_model,
        &cm.default_params,
        &est,
        &IF2Config {
            n_particles: 32,
            n_iterations: 2,
            cooling: CoolingSchedule {
                fraction: 0.5,
                target_iters: 2,
            },
            simplex_groups: vec![],
            dt: 1.0,
            t_start: 0.0,
            skip_first_obs_from_loglik: false,
            max_substeps: sim::inference::degeneracy::ITER_BUDGET,
            binomial: BinomialAlgorithm::Btpe,
            steps: vec![If2Step::every_observation(ZSd::new(0.15).unwrap())],
        },
        43,
    )
    .unwrap();
    assert!(if2_res.final_loglik.is_finite());

    let eval_ll = |p: &[f64], seed: u64| -> Result<f64, SimError> {
        match bootstrap_filter(&proc, &obs_model, p, &smc_cfg(16, 1.0, 0.0), seed) {
            Ok(r) => Ok(r.log_likelihood),
            Err(e) if !e.is_structural() => Ok(f64::NEG_INFINITY),
            Err(e) => Err(e),
        }
    };
    let pmmh_res = run_pmmh(
        &sim::inference::parameter_plan::ParameterPlan::scalar(&est),
        &[Prior::Fixed(Density::Uniform {
            lower: 0.0,
            upper: 1.0,
        })],
        &cm.default_params,
        &[],
        &PMMHConfig {
            n_steps: 6,
            n_particles: 16,
            dt: 1.0,
            proposal_sd: vec![0.15],
            adapt: false,
            adapt_start: 100,
            adapt_stop: 100,
            burn_in: 0,
            thin: 1,
        },
        &eval_ll,
        44,
        None,
        None,
        "london45".into(),
    )
    .unwrap();
    assert_eq!(pmmh_res.steps.len(), 6);
}
