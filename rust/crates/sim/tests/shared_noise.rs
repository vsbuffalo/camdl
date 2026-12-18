//! Comprehensive verification suite for shared environmental stochasticity (`noise {}`).
//!
//! Covers all 9 required properties:
//!   1. Backward compatibility of existing independent `@ overdispersed(rate, sigma_sq)`.
//!   2. Shared realization per step: transitions referencing the same driver receive the
//!      exact same Gamma multiplier `g_d` on every substep.
//!   3. Distinct drivers remain independent, even with identical intensity.
//!   4. Independent particles (`pfilter`) and simulation replicates do not share realizations.
//!   5. Population subdivision preserves aggregate environmental variance and cross-cohort
//!      covariance (including multi-group partitions: positive within-group, ~0 between-group),
//!      contrasting with variance collapse under independent overdispersion.
//!   6. Exact aggregate distributional equivalence at finite `dt`, with competing mortality,
//!      and for shared-driver inflows (source-less Poisson transitions).
//!   7. Competing risk bounds, backend refusals (`gillespie`, `ode`), `via erlang`
//!      competing-exit stage-count invariance, and `CompiledModel::new` boundary validation.
//!   8. Deterministic noise-off (`sigma_sq = 0`): `g_d == 1.0`, zero RNG draw, bit-identical
//!      to a non-overdispersed chain-binomial model under the same seed.
//!   9. Reproducibility (identical seeds, thread-count invariance) and PGAS/NUTS exactness
//!      (energy parity, finite-difference gradient match on source-grouped, mixed shared+unshared,
//!      and inflow models, single-scoring check, `g_d == 0.0` edge case, and truncated `gammas`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use ir::deriv::{CompGradMap, DerivEntry};
use ir::expr::{BinOp, Expr};
use ir::model::{
    Compartment, CompartmentKind, InitSpec, InitialConditions, Integrator, Model, OutputConfig,
    OutputSchedule, RegularOutputSchedule, SimulationConfig,
};
use ir::parameter::{ParamKind, ParamValue, Parameter};
use ir::transition::{DrawMethod, NoiseProcess, StoichiometryEntry, Transition};
use sim::chain_binomial::{step_one, StepScratch};
use sim::compiled_model::CompiledModel;
use sim::config::{ChainBinomialConfig, SimConfig};
use sim::inference::chain_binomial_process::ChainBinomialProcess;
use sim::inference::particle_filter::bootstrap_filter;
use sim::inference::pgas::{
    build_obs_at_substep, complete_data_loglik, log_transition_density_substep, simulate_reference,
    PGASTrajectory, SubstepRecord,
};
use sim::inference::pgas_grad::{complete_data_loglik_grad, resolve_rate_grad_for_run};
use sim::inference::traits::{ProcessModel, SMCConfig};
use sim::inference::types::ParticleState;
use sim::inference::MultiStreamObsModel;
use sim::rng::{BinomialAlgorithm, StatefulRng};
use sim::simulate::Simulate;
use sim::state::RealState;
use sim::{ChainBinomialSim, GillespieSim, OdeSim};

// ── Helpers ──────────────────────────────────────────────────────────────────

fn load_golden(rel: &str) -> Model {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {path:?}: {e}"));
    ir::from_str(&text).unwrap_or_else(|e| panic!("failed to parse {path:?}: {e}"))
}

fn fixed_param(name: &str, value: f64, kind: ParamKind) -> Parameter {
    Parameter {
        name: name.into(),
        value: ParamValue::Fixed { value },
        param_kind: Some(kind),
        param_dim: None,
    }
}

fn int_comp(name: &str) -> Compartment {
    Compartment { name: name.into(), kind: CompartmentKind::Integer }
}

fn local_int_idx(compiled: &CompiledModel, name: &str) -> usize {
    let global = compiled.comp_index[name];
    compiled
        .int_local_to_global
        .iter()
        .position(|&g| g == global)
        .unwrap_or_else(|| panic!("compartment {name} is not an integer compartment"))
}

fn cb_cfg(t_start: f64, t_end: f64, dt: f64) -> SimConfig {
    SimConfig::ChainBinomial(ChainBinomialConfig {
        t_start,
        t_end,
        dt,
        binomial: BinomialAlgorithm::Btpe,
    })
}

fn base_model(
    name: &str,
    compartments: Vec<Compartment>,
    transitions: Vec<Transition>,
    noise_processes: Vec<NoiseProcess>,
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
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None,
        origin: None,
        origin_rata_die: None,
        compartments,
        transitions,
        noise_processes,
        ode_equations: vec![],
        time_functions: vec![],
        tables: vec![],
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
            times: OutputSchedule::Regular(RegularOutputSchedule { start: 0.0, step: dt }),
            trajectory: true,
            observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0,
            t_start_anchor: None,
            t_end,
            t_end_anchor: None,
            dt: Some(dt),
            rng_seed: Some(42),
            integrator: Integrator::default(),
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

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn variance(xs: &[f64]) -> f64 {
    let m = mean(xs);
    xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() as f64 - 1.0)
}

fn covariance(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let mx = mean(xs);
    let my = mean(ys);
    xs.iter()
        .zip(ys.iter())
        .map(|(x, y)| (x - mx) * (y - my))
        .sum::<f64>()
        / (xs.len() as f64 - 1.0)
}

fn correlation(xs: &[f64], ys: &[f64]) -> f64 {
    let vx = variance(xs);
    let vy = variance(ys);
    covariance(xs, ys) / (vx * vy).sqrt()
}

fn param_vec(compiled: &CompiledModel) -> Vec<f64> {
    let mut params = vec![0.0; compiled.param_index.len()];
    for p in &compiled.model.parameters {
        if let Some(v) = p.value.resolved_value() {
            params[compiled.param_index[p.name.as_str()]] = v;
        }
    }
    params
}

fn apply_scenario_params(model: &mut Model, scenario_name: &str) {
    let preset = model
        .presets
        .iter()
        .find(|p| p.name == scenario_name)
        .unwrap_or_else(|| panic!("scenario {scenario_name} not found"))
        .clone();
    for p in &mut model.parameters {
        if let Some(&v) = preset.params.get(&p.name) {
            p.value = ParamValue::Fixed { value: v };
        }
    }
}

#[derive(Clone, Copy)]
enum NoiseMode {
    None,
    Independent,
    Shared,
}

fn build_cohort_hazard_model(
    k: usize,
    s_per_cohort: f64,
    lambda: f64,
    mu: f64,
    sigma_sq: f64,
    dt: f64,
    t_end: f64,
    mode: NoiseMode,
) -> Model {
    let mut comps = Vec::new();
    let mut transitions = Vec::new();
    let mut init = Vec::new();
    for c in 0..k {
        let s = format!("S_{c}");
        let i = format!("I_{c}");
        let d = format!("D_{c}");
        comps.push(int_comp(&s));
        comps.push(int_comp(&i));
        comps.push(int_comp(&d));
        init.push((s.clone(), s_per_cohort));
        init.push((i.clone(), 0.0));
        init.push((d.clone(), 0.0));

        let dm = match mode {
            NoiseMode::None => DrawMethod::Poisson,
            NoiseMode::Independent => DrawMethod::Overdispersed {
                sigma_sq: Expr::param("sigma_env"),
                sigma_sq_grad: HashMap::new(),
            },
            NoiseMode::Shared => DrawMethod::SharedOverdispersed { driver: "env".into() },
        };
        let mut rate_grad = HashMap::new();
        rate_grad.insert("lambda".into(), DerivEntry::Grad(Expr::pop(&s)));

        transitions.push(Transition {
            name: format!("inf_{c}"),
            stoichiometry: vec![StoichiometryEntry(s.clone(), -1), StoichiometryEntry(i, 1)],
            rate: Expr::bin_op(BinOp::Mul, Expr::param("lambda"), Expr::pop(&s)),
            metadata: None,
            draw_method: dm,
            rate_grad,
            rate_state_grad: CompGradMap::default(),
            lineage: None,
        });
        if mu > 0.0 {
            let mut mgrad = HashMap::new();
            mgrad.insert("mu".into(), DerivEntry::Grad(Expr::pop(&s)));
            transitions.push(Transition {
                name: format!("mort_{c}"),
                stoichiometry: vec![StoichiometryEntry(s.clone(), -1), StoichiometryEntry(d, 1)],
                rate: Expr::bin_op(BinOp::Mul, Expr::param("mu"), Expr::pop(&s)),
                metadata: None,
                draw_method: DrawMethod::Poisson,
                rate_grad: mgrad,
                rate_state_grad: CompGradMap::default(),
                lineage: None,
            });
        }
    }
    let noise_processes = match mode {
        NoiseMode::Shared => {
            let mut sgrad = HashMap::new();
            sgrad.insert("sigma_env".into(), DerivEntry::Grad(Expr::const_(1.0)));
            vec![NoiseProcess::IndependentGamma {
                name: "env".into(),
                sigma_sq: Expr::param("sigma_env"),
                sigma_sq_grad: sgrad,
            }]
        }
        _ => vec![],
    };
    let mut params = vec![
        fixed_param("lambda", lambda, ParamKind::Rate),
        fixed_param("sigma_env", sigma_sq, ParamKind::Positive),
    ];
    if mu > 0.0 {
        params.push(fixed_param("mu", mu, ParamKind::Rate));
    }
    let init_refs: Vec<(&str, f64)> = init.iter().map(|(s, v)| (s.as_str(), *v)).collect();
    base_model(
        "cohort_hazard",
        comps,
        transitions,
        noise_processes,
        params,
        init_refs,
        t_end,
        dt,
    )
}

// ── Req 1: Existing unshared overdispersed models retain exact behavior ──────

#[test]
fn req1_existing_unshared_overdispersion_unchanged() {
    let mut model = load_golden("../../../ocaml/golden/sir_overdispersion.ir.json");
    assert!(model.noise_processes.is_empty());
    let defaults = [
        ("beta", 0.4),
        ("gamma", 0.1),
        ("sigma_se", 0.1),
        ("rho", 0.5),
        ("k", 10.0),
        ("N0", 1000.0),
        ("S0", 990.0),
        ("I0", 10.0),
    ];
    for p in &mut model.parameters {
        if p.value.resolved_value().is_none() {
            let v = defaults.iter().find(|(n, _)| *n == p.name).map(|&(_, v)| v).unwrap_or(0.5);
            p.value = ParamValue::Fixed { value: v };
        }
    }
    let compiled = Arc::new(CompiledModel::new(model).unwrap());
    let params = param_vec(&compiled);
    let cfg = cb_cfg(0.0, 20.0, 1.0);
    let r1 = ChainBinomialSim.run(&compiled, &params, 12345, &cfg).unwrap();
    let r2 = ChainBinomialSim.run(&compiled, &params, 12345, &cfg).unwrap();
    let c1: Vec<&Vec<i64>> = r1.snapshots.iter().map(|s| &s.int_state.counts).collect();
    let c2: Vec<&Vec<i64>> = r2.snapshots.iter().map(|s| &s.int_state.counts).collect();
    assert_eq!(c1, c2);

    // PGAS reference trajectory records unshared gammas without any driver prefix.
    let mut rng = StatefulRng::new(99);
    let traj = simulate_reference(&compiled, &params, 20.0, 1.0, &mut rng).unwrap();
    assert!(
        traj.substeps.iter().any(|s| !s.gammas.is_empty()),
        "unshared overdispersed model should still record per-transition gammas"
    );
    let obs_model = MultiStreamObsModel::empty(Arc::clone(&compiled));
    let oas = build_obs_at_substep(&[], 0.0, 1.0).unwrap();
    let ll = complete_data_loglik(&compiled, &traj, &params, &[], 1.0, &obs_model, &oas).unwrap();
    assert!(ll.total.is_finite());
}

// ── Req 2: Transitions referencing the same driver share the exact multiplier ─

#[test]
fn req2_same_driver_gives_bit_identical_multiplier_per_step() {
    let mut model = load_golden("../../../ocaml/golden/sir_shared_noise.ir.json");
    apply_scenario_params(&mut model, "baseline");
    let compiled = CompiledModel::new(model).unwrap();
    let params = param_vec(&compiled);

    let mut counts: Vec<i64> = compiled
        .int_local_to_global
        .iter()
        .map(|&g| {
            let name = &compiled.model.compartments[g].name;
            if name.starts_with("S_") {
                2500
            } else if name.starts_with("I_") {
                10
            } else {
                0
            }
        })
        .collect();
    let mut flows = vec![0u64; compiled.model.transitions.len()];
    let mut real = RealState::new(compiled.real_local_to_global.len());
    let mut scratch = StepScratch::new(&compiled);
    let mut rng = StatefulRng::new(2026);

    let idx_of = |name: &str| {
        compiled
            .model
            .transitions
            .iter()
            .position(|t| t.name == name)
            .unwrap()
    };
    let c1 = idx_of("infection_c1_child");
    let c2 = idx_of("infection_c2_child");
    let c3 = idx_of("infection_c3_adult");
    let c4 = idx_of("infection_c4_adult");

    let mut distinct_seen = 0usize;
    for step in 0..20 {
        step_one(
            &compiled,
            &mut counts,
            &mut flows,
            &mut [],
            &mut real,
            &params,
            step as f64,
            1.0,
            None,
            &mut rng,
            &mut scratch,
        )
        .unwrap();

        assert_eq!(scratch.gamma_used.len(), 2, "2 shared drivers drawn unconditionally");
        let g_child = scratch.gamma_used[0];
        let g_adult = scratch.gamma_used[1];
        if (g_child - g_adult).abs() > 1e-12 {
            distinct_seen += 1;
        }

        let drawn: HashMap<usize, f64> = scratch.noise_drawn.iter().copied().collect();
        assert_eq!(drawn[&c1].to_bits(), g_child.to_bits());
        assert_eq!(drawn[&c2].to_bits(), g_child.to_bits());
        assert_eq!(drawn[&c3].to_bits(), g_adult.to_bits());
        assert_eq!(drawn[&c4].to_bits(), g_adult.to_bits());
    }
    assert_eq!(distinct_seen, 20, "child and adult drivers must draw distinct realizations");
}

// ── Req 3: Distinct drivers remain independent even with identical intensity ─

#[test]
fn req3_distinct_drivers_with_identical_intensity_are_independent() {
    let model = base_model(
        "two_drivers",
        vec![int_comp("S1"), int_comp("I1"), int_comp("S2"), int_comp("I2")],
        vec![
            Transition {
                name: "inf1".into(),
                stoichiometry: vec![StoichiometryEntry("S1".into(), -1), StoichiometryEntry("I1".into(), 1)],
                rate: Expr::bin_op(BinOp::Mul, Expr::param("lam"), Expr::pop("S1")),
                metadata: None,
                draw_method: DrawMethod::SharedOverdispersed { driver: "d1".into() },
                rate_grad: HashMap::new(),
                rate_state_grad: CompGradMap::default(),
                lineage: None,
            },
            Transition {
                name: "inf2".into(),
                stoichiometry: vec![StoichiometryEntry("S2".into(), -1), StoichiometryEntry("I2".into(), 1)],
                rate: Expr::bin_op(BinOp::Mul, Expr::param("lam"), Expr::pop("S2")),
                metadata: None,
                draw_method: DrawMethod::SharedOverdispersed { driver: "d2".into() },
                rate_grad: HashMap::new(),
                rate_state_grad: CompGradMap::default(),
                lineage: None,
            },
        ],
        vec![
            NoiseProcess::IndependentGamma { name: "d1".into(), sigma_sq: Expr::param("sigma"), sigma_sq_grad: HashMap::new() },
            NoiseProcess::IndependentGamma { name: "d2".into(), sigma_sq: Expr::param("sigma"), sigma_sq_grad: HashMap::new() },
        ],
        vec![
            fixed_param("lam", 0.2, ParamKind::Rate),
            fixed_param("sigma", 0.25, ParamKind::Positive),
        ],
        vec![("S1", 5000.0), ("I1", 0.0), ("S2", 5000.0), ("I2", 0.0)],
        1.0,
        1.0,
    );
    let compiled = CompiledModel::new(model).unwrap();
    let params = param_vec(&compiled);
    let mut rng = StatefulRng::new(777);
    let mut scratch = StepScratch::new(&compiled);
    let mut real = RealState::new(0);

    let n = 4000;
    let mut g1s = Vec::with_capacity(n);
    let mut g2s = Vec::with_capacity(n);
    let mut f1s = Vec::with_capacity(n);
    let mut f2s = Vec::with_capacity(n);
    for _ in 0..n {
        let mut counts = vec![5000, 0, 5000, 0];
        let mut flows = vec![0u64; 2];
        step_one(&compiled, &mut counts, &mut flows, &mut [], &mut real, &params, 0.0, 1.0, None, &mut rng, &mut scratch)
            .unwrap();
        g1s.push(scratch.gamma_used[0]);
        g2s.push(scratch.gamma_used[1]);
        f1s.push(flows[0] as f64);
        f2s.push(flows[1] as f64);
    }
    let corr_g = correlation(&g1s, &g2s);
    let corr_f = correlation(&f1s, &f2s);
    assert!(corr_g.abs() < 0.06, "distinct drivers should be uncorrelated, got corr_g = {corr_g}");
    assert!(corr_f.abs() < 0.06, "flows on distinct drivers should be uncorrelated, got corr_f = {corr_f}");
}

// ── Req 4: Independent particles & replicates do not share realizations ──────

#[test]
fn req4_independent_particles_and_replicates_do_not_share_realizations() {
    let mut model = load_golden("../../../ocaml/golden/sir_shared_noise.ir.json");
    apply_scenario_params(&mut model, "baseline");
    let compiled = Arc::new(CompiledModel::new(model).unwrap());
    let params = param_vec(&compiled);
    let s1_idx = local_int_idx(&compiled, "S_c1");

    // Replicates with distinct seeds have independent environmental realizations.
    let n_rep = 200;
    let cfg = cb_cfg(0.0, 20.0, 1.0);
    let final_s1: Vec<f64> = (0..n_rep as u64)
        .map(|rep| {
            let tr = ChainBinomialSim.run(&compiled, &params, 4242 + rep, &cfg).unwrap();
            tr.snapshots.last().unwrap().int_state.counts[s1_idx] as f64
        })
        .collect();
    assert!(
        variance(&final_s1) > 100.0,
        "replicates must draw independent environmental shocks; var = {}",
        variance(&final_s1)
    );
    let lag1 = correlation(&final_s1[..n_rep - 1], &final_s1[1..]);
    assert!(lag1.abs() < 0.25, "consecutive replicates should be independent, lag1 = {lag1}");

    // Particle filter: runs cleanly on a shared-driver model and independent particles
    // receive distinct driver realizations.
    let process = ChainBinomialProcess::new(Arc::clone(&compiled));
    let obs_model = MultiStreamObsModel::empty(Arc::clone(&compiled));
    let smc_cfg = SMCConfig {
        n_particles: 64,
        dt: 1.0,
        t_start: 0.0,
        skip_first_obs_from_loglik: false,
        record_ancestry: false,
        path_recording: Default::default(),
        record_prequential: false,
        record_predictions: false,
        record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        binomial: BinomialAlgorithm::Btpe,
    };
    let res = bootstrap_filter(&process, &obs_model, &params, &smc_cfg, 9001).unwrap();
    assert!(res.log_likelihood.is_finite());

    let mut init_rng = StatefulRng::new(9001);
    let init_state: ParticleState = process.initial_state_draw(&params, &mut init_rng).unwrap();
    let mut particle_s1 = Vec::with_capacity(64);
    let mut scratch = StepScratch::new(&compiled);
    for p in 0..64u64 {
        let mut st = init_state.clone();
        let mut p_rng = StatefulRng::new(10_000 + p);
        for step in 0..5 {
            process
                .step(&mut st, &params, step as f64, 1.0, None, &mut p_rng, &mut scratch, &[])
                .unwrap();
        }
        particle_s1.push(st.counts[s1_idx] as f64);
    }
    assert!(
        variance(&particle_s1) > 10.0,
        "independent particles must receive distinct driver realizations; var = {}",
        variance(&particle_s1)
    );
}

// ── Req 5 & 6: Exact subdivision equivalence, variance & covariance structure ─

#[test]
fn req5_and_req6_subdivision_exact_equivalence_and_covariance_structure() {
    // Subdivide S_tot = 10_000 into K = 10 identical cohorts (S_c = 1_000) with
    // identical constant hazard lambda = 0.2 and competing mortality mu = 0.05,
    // finite dt = 1.0, sigma_env = 0.25.
    //
    // Conditional on G ~ Gamma(dt/sigma_sq, sigma_sq/dt):
    //   p_inf(G) = (G*lambda / (G*lambda + mu)) * (1 - exp(-(G*lambda + mu)*dt))
    //   p_mort(G) = (mu / (G*lambda + mu)) * (1 - exp(-(G*lambda + mu)*dt))
    //
    // Independent Multinomial(S_c; p_inf(G), p_mort(G), 1 - p_inf - p_mort) across
    // c = 1..K sum EXACTLY to Multinomial(sum S_c; p_inf(G), p_mort(G), ...), so
    // the 1-compartment and K-cohort shared-driver models have IDENTICAL aggregate
    // distributions even at finite dt with competing mortality.
    let k = 10usize;
    let s_tot = 10_000.0;
    let s_c = s_tot / k as f64;
    let lambda = 0.2;
    let mu = 0.05;
    let sigma_sq = 0.25;
    let dt = 1.0;
    let n_reps = 4000usize;

    let m_single = CompiledModel::new(build_cohort_hazard_model(
        1, s_tot, lambda, mu, sigma_sq, dt, dt, NoiseMode::Shared,
    ))
    .unwrap();
    let m_shared = CompiledModel::new(build_cohort_hazard_model(
        k, s_c, lambda, mu, sigma_sq, dt, dt, NoiseMode::Shared,
    ))
    .unwrap();
    let m_indep = CompiledModel::new(build_cohort_hazard_model(
        k, s_c, lambda, mu, sigma_sq, dt, dt, NoiseMode::Independent,
    ))
    .unwrap();

    let run_one_step = |cm: &CompiledModel, seed: u64| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let params = param_vec(cm);
        let n_cohorts = cm.model.compartments.len() / 3;
        let s_indices: Vec<usize> = (0..n_cohorts)
            .map(|c| local_int_idx(cm, &format!("S_{c}")))
            .collect();
        let mut rng = StatefulRng::new(seed);
        let mut scratch = StepScratch::new(cm);
        let mut real = RealState::new(0);
        let mut tot_inf = Vec::with_capacity(n_reps);
        let mut tot_mort = Vec::with_capacity(n_reps);
        let mut c0_inf = Vec::with_capacity(n_reps);
        let mut c1_inf = Vec::with_capacity(n_reps);
        for _ in 0..n_reps {
            let mut counts = vec![0i64; cm.int_local_to_global.len()];
            for &s_idx in &s_indices {
                counts[s_idx] = (s_tot / n_cohorts as f64) as i64;
            }
            let mut flows = vec![0u64; cm.model.transitions.len()];
            step_one(cm, &mut counts, &mut flows, &mut [], &mut real, &params, 0.0, dt, None, &mut rng, &mut scratch)
                .unwrap();
            let mut sum_i = 0.0;
            let mut sum_m = 0.0;
            for c in 0..n_cohorts {
                let fi = flows[2 * c] as f64;
                let fm = flows[2 * c + 1] as f64;
                sum_i += fi;
                sum_m += fm;
                if c == 0 {
                    c0_inf.push(fi);
                }
                if c == 1 {
                    c1_inf.push(fi);
                }
            }
            tot_inf.push(sum_i);
            tot_mort.push(sum_m);
        }
        (tot_inf, tot_mort, c0_inf, c1_inf)
    };

    let (inf_1, mort_1, _, _) = run_one_step(&m_single, 101);
    let (inf_sh, mort_sh, sh_c0, sh_c1) = run_one_step(&m_shared, 202);
    let (inf_in, _, in_c0, in_c1) = run_one_step(&m_indep, 303);

    // Exact analytical moments of p_inf(G) via high-sample MC on G alone (N = 200k).
    let mut g_rng = StatefulRng::new(9999);
    let ps: Vec<f64> = (0..200_000)
        .map(|_| {
            let g = g_rng.gamma_multiplier(sigma_sq, dt).unwrap();
            let r_i = g * lambda;
            let r_tot = r_i + mu;
            if r_tot <= 0.0 {
                0.0
            } else {
                (r_i / r_tot) * (1.0 - (-r_tot * dt).exp())
            }
        })
        .collect();
    let e_p = mean(&ps);
    let var_p = variance(&ps);
    let e_p1mp = mean(&ps.iter().map(|&p| p * (1.0 - p)).collect::<Vec<_>>());
    let analytic_mean = s_tot * e_p;
    let analytic_var_shared = s_tot * e_p1mp + s_tot * s_tot * var_p;
    let analytic_cov_shared = s_c * s_c * var_p;
    let analytic_var_indep = s_tot * e_p1mp + k as f64 * (s_c * s_c * var_p);

    assert!((mean(&inf_1) - analytic_mean).abs() / analytic_mean < 0.03);
    assert!((mean(&inf_sh) - analytic_mean).abs() / analytic_mean < 0.03);
    assert!((mean(&inf_in) - analytic_mean).abs() / analytic_mean < 0.03);

    let v_single = variance(&inf_1);
    let v_shared = variance(&inf_sh);
    let v_indep = variance(&inf_in);
    assert!(
        (v_shared - analytic_var_shared).abs() / analytic_var_shared < 0.08,
        "shared variance {v_shared:.1} should match analytical {analytic_var_shared:.1}"
    );
    assert!(
        (v_single - v_shared).abs() / v_single < 0.10,
        "K=10 shared variance {v_shared:.1} should match K=1 variance {v_single:.1}"
    );
    assert!(
        (mean(&mort_1) - mean(&mort_sh)).abs() / mean(&mort_1) < 0.02,
        "competing mortality mean should match"
    );
    assert!(
        (variance(&mort_1) - variance(&mort_sh)).abs() / variance(&mort_1) < 0.10,
        "competing mortality variance should match"
    );
    assert!(
        (v_indep - analytic_var_indep).abs() / analytic_var_indep < 0.08,
        "independent variance {v_indep:.1} should match collapsed analytical {analytic_var_indep:.1}"
    );
    assert!(
        v_shared > 5.0 * v_indep,
        "shared variance ({v_shared:.1}) must far exceed collapsed independent variance ({v_indep:.1})"
    );

    let cov_sh = covariance(&sh_c0, &sh_c1);
    let cov_in = covariance(&in_c0, &in_c1);
    assert!(
        (cov_sh - analytic_cov_shared).abs() / analytic_cov_shared < 0.10,
        "shared cross-cohort cov {cov_sh:.1} should match analytical {analytic_cov_shared:.1}"
    );
    assert!(
        cov_in.abs() < 0.08 * analytic_cov_shared,
        "independent cross-cohort cov {cov_in:.1} should be ~0"
    );
}

#[test]
fn req5_multigroup_partition_within_vs_between_covariance() {
    // 3 broad groups x 5 cohorts = 15 cohorts; each group shares its own driver.
    let n_groups = 3usize;
    let per_group = 5usize;
    let n_cohorts = n_groups * per_group;
    let mut comps = Vec::new();
    let mut transitions = Vec::new();
    let mut init = Vec::new();
    let mut drivers = Vec::new();
    for g in 0..n_groups {
        drivers.push(NoiseProcess::IndependentGamma {
            name: format!("drv_{g}"),
            sigma_sq: Expr::param("sigma_env"),
            sigma_sq_grad: HashMap::new(),
        });
    }
    for c in 0..n_cohorts {
        let g = c / per_group;
        let s = format!("S_{c}");
        let i = format!("I_{c}");
        comps.push(int_comp(&s));
        comps.push(int_comp(&i));
        init.push((s.clone(), 2000.0));
        init.push((i.clone(), 0.0));
        transitions.push(Transition {
            name: format!("inf_{c}"),
            stoichiometry: vec![StoichiometryEntry(s.clone(), -1), StoichiometryEntry(i, 1)],
            rate: Expr::bin_op(BinOp::Mul, Expr::param("lam"), Expr::pop(&s)),
            metadata: None,
            draw_method: DrawMethod::SharedOverdispersed { driver: format!("drv_{g}") },
            rate_grad: HashMap::new(),
            rate_state_grad: CompGradMap::default(),
            lineage: None,
        });
    }
    let init_refs: Vec<(&str, f64)> = init.iter().map(|(s, v)| (s.as_str(), *v)).collect();
    let model = base_model(
        "multigroup_15",
        comps,
        transitions,
        drivers,
        vec![
            fixed_param("lam", 0.2, ParamKind::Rate),
            fixed_param("sigma_env", 0.25, ParamKind::Positive),
        ],
        init_refs,
        1.0,
        1.0,
    );
    let compiled = CompiledModel::new(model).unwrap();
    let params = param_vec(&compiled);
    let s_indices: Vec<usize> = (0..n_cohorts)
        .map(|c| local_int_idx(&compiled, &format!("S_{c}")))
        .collect();
    let mut rng = StatefulRng::new(555);
    let mut scratch = StepScratch::new(&compiled);
    let mut real = RealState::new(0);

    let n_reps = 2000;
    let mut flow_series: Vec<Vec<f64>> = vec![Vec::with_capacity(n_reps); n_cohorts];
    for _ in 0..n_reps {
        let mut counts = vec![0i64; compiled.int_local_to_global.len()];
        for &s_idx in &s_indices {
            counts[s_idx] = 2000;
        }
        let mut flows = vec![0u64; n_cohorts];
        step_one(&compiled, &mut counts, &mut flows, &mut [], &mut real, &params, 0.0, 1.0, None, &mut rng, &mut scratch)
            .unwrap();
        for c in 0..n_cohorts {
            flow_series[c].push(flows[c] as f64);
        }
    }

    for i in 0..n_cohorts {
        for j in (i + 1)..n_cohorts {
            let r = correlation(&flow_series[i], &flow_series[j]);
            if i / per_group == j / per_group {
                assert!(r > 0.85, "within-group pair ({i},{j}) should be strongly correlated, got {r}");
            } else {
                assert!(r.abs() < 0.10, "between-group pair ({i},{j}) should be uncorrelated, got {r}");
            }
        }
    }
}

#[test]
fn req6_shared_driver_inflows_exact_poisson_additivity() {
    // Source-less inflows: K=5 Poisson(G * r * dt) sharing one driver G must match
    // 1 inflow Poisson(G * K * r * dt) in mean and variance.
    let k = 5usize;
    let r_each = 40.0;
    let sigma_sq = 0.25;
    let dt = 1.0;

    let make_inflow = |n: usize, r: f64| {
        let mut comps = Vec::new();
        let mut transitions = Vec::new();
        let mut init = Vec::new();
        for c in 0..n {
            let nm = format!("I_{c}");
            comps.push(int_comp(&nm));
            init.push((nm.clone(), 0.0));
            transitions.push(Transition {
                name: format!("imp_{c}"),
                stoichiometry: vec![StoichiometryEntry(nm, 1)],
                rate: Expr::const_(r),
                metadata: None,
                draw_method: DrawMethod::SharedOverdispersed { driver: "env".into() },
                rate_grad: HashMap::new(),
                rate_state_grad: CompGradMap::default(),
                lineage: None,
            });
        }
        let init_refs: Vec<(&str, f64)> = init.iter().map(|(s, v)| (s.as_str(), *v)).collect();
        CompiledModel::new(base_model(
            "inflow",
            comps,
            transitions,
            vec![NoiseProcess::IndependentGamma {
                name: "env".into(),
                sigma_sq: Expr::const_(sigma_sq),
                sigma_sq_grad: HashMap::new(),
            }],
            vec![],
            init_refs,
            dt,
            dt,
        ))
        .unwrap()
    };

    let m1 = make_inflow(1, k as f64 * r_each);
    let mk = make_inflow(k, r_each);

    let sample_sum = |cm: &CompiledModel, seed: u64| -> Vec<f64> {
        let mut rng = StatefulRng::new(seed);
        let mut scratch = StepScratch::new(cm);
        let mut real = RealState::new(0);
        let mut out = Vec::with_capacity(5000);
        for _ in 0..5000 {
            let mut counts = vec![0i64; cm.int_local_to_global.len()];
            let mut flows = vec![0u64; cm.model.transitions.len()];
            step_one(cm, &mut counts, &mut flows, &mut [], &mut real, &[], 0.0, dt, None, &mut rng, &mut scratch)
                .unwrap();
            out.push(flows.iter().sum::<u64>() as f64);
        }
        out
    };

    let s1 = sample_sum(&m1, 111);
    let sk = sample_sum(&mk, 222);
    let mu_tot = k as f64 * r_each * dt;
    let var_analytic = mu_tot + mu_tot * mu_tot * sigma_sq;
    assert!((mean(&s1) - mu_tot).abs() / mu_tot < 0.03);
    assert!((mean(&sk) - mu_tot).abs() / mu_tot < 0.03);
    assert!((variance(&s1) - var_analytic).abs() / var_analytic < 0.08);
    assert!((variance(&sk) - var_analytic).abs() / var_analytic < 0.08);
}

// ── Req 7: Competing risks, backend refusal, Erlang invariance, validation ───

#[test]
fn req7_competing_risks_nonnegative_and_backends_refuse_overdispersion() {
    let model = build_cohort_hazard_model(4, 100.0, 2.0, 1.5, 4.0, 1.0, 20.0, NoiseMode::Shared);
    let compiled = CompiledModel::new(model).unwrap();
    let params = param_vec(&compiled);

    // Chain-binomial keeps counts non-negative even under large sigma_sq = 4.0 and high rates.
    let cfg = cb_cfg(0.0, 20.0, 1.0);
    for seed in 0..20u64 {
        let tr = ChainBinomialSim.run(&compiled, &params, 333 + seed, &cfg).unwrap();
        for snap in &tr.snapshots {
            for &c in &snap.int_state.counts {
                assert!(c >= 0, "competing risk produced negative count: {c}");
            }
        }
    }

    // Shared noise raises Capabilities::OVERDISPERSION, which ChainBinomial provides
    // and Gillespie / ODE refuse at dispatch.
    let required = compiled.required_capabilities();
    assert!(
        required.contains(sim::Capabilities::OVERDISPERSION),
        "shared noise model must require Capabilities::OVERDISPERSION"
    );
    assert!(ChainBinomialSim.capabilities().contains(sim::Capabilities::OVERDISPERSION));
    assert!(!GillespieSim.capabilities().contains(sim::Capabilities::OVERDISPERSION));
    assert!(!OdeSim.capabilities().contains(sim::Capabilities::OVERDISPERSION));
    assert!(!(required - GillespieSim.capabilities()).is_empty());
    assert!(!(required - OdeSim.capabilities()).is_empty());
    assert!((required - ChainBinomialSim.capabilities()).is_empty());
}

#[test]
fn req7_erlang_stage_count_invariance_with_shared_noise() {
    let make_erlang = |stages: usize| {
        let mut comps = vec![int_comp("I"), int_comp("D")];
        let mut transitions = Vec::new();
        let mut init = vec![("I".to_string(), 0.0), ("D".to_string(), 0.0)];
        for s in 1..=stages {
            let name = format!("E_s{s}");
            comps.push(int_comp(&name));
            init.push((name.clone(), 1200.0 / stages as f64));
        }
        for s in 1..=stages {
            let src = format!("E_s{s}");
            transitions.push(Transition {
                name: format!("e_death_s{s}"),
                stoichiometry: vec![StoichiometryEntry(src.clone(), -1), StoichiometryEntry("D".into(), 1)],
                rate: Expr::bin_op(BinOp::Mul, Expr::param("mu"), Expr::pop(&src)),
                metadata: None,
                draw_method: DrawMethod::SharedOverdispersed { driver: "mort_env".into() },
                rate_grad: HashMap::new(),
                rate_state_grad: CompGradMap::default(),
                lineage: None,
            });
        }
        let init_refs: Vec<(&str, f64)> = init.iter().map(|(s, v)| (s.as_str(), *v)).collect();
        CompiledModel::new(base_model(
            "erlang_shared_exit",
            comps,
            transitions,
            vec![NoiseProcess::IndependentGamma {
                name: "mort_env".into(),
                sigma_sq: Expr::param("sigma"),
                sigma_sq_grad: HashMap::new(),
            }],
            vec![
                fixed_param("mu", 0.3, ParamKind::Rate),
                fixed_param("sigma", 0.3, ParamKind::Positive),
            ],
            init_refs,
            1.0,
            1.0,
        ))
        .unwrap()
    };

    let m1 = make_erlang(1);
    let m3 = make_erlang(3);

    let sample_exits = |cm: &CompiledModel, stages: usize, seed: u64| -> Vec<f64> {
        let params = param_vec(cm);
        let stage_indices: Vec<usize> = (1..=stages)
            .map(|s| local_int_idx(cm, &format!("E_s{s}")))
            .collect();
        let mut rng = StatefulRng::new(seed);
        let mut scratch = StepScratch::new(cm);
        let mut real = RealState::new(0);
        let mut exits = Vec::with_capacity(4000);
        for _ in 0..4000 {
            let mut counts = vec![0i64; cm.int_local_to_global.len()];
            for &idx in &stage_indices {
                counts[idx] = (1200 / stages) as i64;
            }
            let mut flows = vec![0u64; stages];
            step_one(cm, &mut counts, &mut flows, &mut [], &mut real, &params, 0.0, 1.0, None, &mut rng, &mut scratch)
                .unwrap();
            exits.push(flows.iter().sum::<u64>() as f64);
        }
        exits
    };

    let e1 = sample_exits(&m1, 1, 701);
    let e3 = sample_exits(&m3, 3, 702);
    assert!((mean(&e1) - mean(&e3)).abs() / mean(&e1) < 0.02);
    assert!(
        (variance(&e1) - variance(&e3)).abs() / variance(&e1) < 0.08,
        "Erlang stages=1 var ({:.1}) vs stages=3 var ({:.1}) must match",
        variance(&e1),
        variance(&e3)
    );
}

#[test]
fn req7_compiled_model_boundary_rejects_malformed_drivers() {
    // 1. Duplicate driver name.
    let mut dup = build_cohort_hazard_model(1, 100.0, 0.1, 0.0, 0.1, 1.0, 1.0, NoiseMode::Shared);
    dup.noise_processes.push(dup.noise_processes[0].clone());
    assert!(CompiledModel::new(dup).is_err(), "duplicate driver must be rejected");

    // 2. Unknown driver referenced by transition.
    let mut unk = build_cohort_hazard_model(1, 100.0, 0.1, 0.0, 0.1, 1.0, 1.0, NoiseMode::Shared);
    unk.transitions[0].draw_method = DrawMethod::SharedOverdispersed { driver: "nope".into() };
    assert!(CompiledModel::new(unk).is_err(), "unknown driver must be rejected");

    // 3. State-dependent driver sigma_sq.
    let mut st = build_cohort_hazard_model(1, 100.0, 0.1, 0.0, 0.1, 1.0, 1.0, NoiseMode::Shared);
    if let NoiseProcess::IndependentGamma { sigma_sq, .. } = &mut st.noise_processes[0] {
        *sigma_sq = Expr::bin_op(BinOp::Mul, Expr::const_(0.001), Expr::pop("S_0"));
    }
    assert!(CompiledModel::new(st).is_err(), "state-dependent driver intensity must be rejected");
}

// ── Req 8: Deterministic noise-off (sigma_sq = 0) matches plain chain-binomial

#[test]
fn req8_zero_intensity_matches_plain_chain_binomial_bit_for_bit() {
    let m_plain = CompiledModel::new(build_cohort_hazard_model(
        4, 500.0, 0.25, 0.05, 0.0, 1.0, 15.0, NoiseMode::None,
    ))
    .unwrap();
    let m_zero = CompiledModel::new(build_cohort_hazard_model(
        4, 500.0, 0.25, 0.05, 0.0, 1.0, 15.0, NoiseMode::Shared,
    ))
    .unwrap();
    let p_plain = param_vec(&m_plain);
    let p_zero = param_vec(&m_zero);
    let cfg = cb_cfg(0.0, 15.0, 1.0);
    let r_plain = ChainBinomialSim.run(&m_plain, &p_plain, 8080, &cfg).unwrap();
    let r_zero = ChainBinomialSim.run(&m_zero, &p_zero, 8080, &cfg).unwrap();

    let c_plain: Vec<&Vec<i64>> = r_plain.snapshots.iter().map(|s| &s.int_state.counts).collect();
    let c_zero: Vec<&Vec<i64>> = r_zero.snapshots.iter().map(|s| &s.int_state.counts).collect();
    assert_eq!(
        c_plain, c_zero,
        "sigma_sq = 0 must consume zero RNG draws and match plain chain-binomial bit-for-bit"
    );

    // Also verify gamma_used[0] == 1.0 directly.
    let mut counts = vec![0i64; m_zero.int_local_to_global.len()];
    for c in 0..4 {
        counts[local_int_idx(&m_zero, &format!("S_{c}"))] = 500;
    }
    let mut flows = vec![0u64; m_zero.model.transitions.len()];
    let mut real = RealState::new(0);
    let mut scratch = StepScratch::new(&m_zero);
    let mut rng = StatefulRng::new(1);
    step_one(&m_zero, &mut counts, &mut flows, &mut [], &mut real, &p_zero, 0.0, 1.0, None, &mut rng, &mut scratch)
        .unwrap();
    assert_eq!(scratch.gamma_used, vec![1.0]);
}

// ── Req 9: Reproducibility, thread-count invariance, and PGAS/NUTS exactness ─

#[test]
fn req9_reproducibility_and_thread_count_invariance() {
    use rayon::prelude::*;

    let mut model = load_golden("../../../ocaml/golden/sir_shared_noise.ir.json");
    apply_scenario_params(&mut model, "baseline");
    let compiled = Arc::new(CompiledModel::new(model).unwrap());
    let params = param_vec(&compiled);
    let cfg = cb_cfg(0.0, 20.0, 1.0);

    let run_in_pool = |n_threads: usize| -> Vec<Vec<Vec<i64>>> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n_threads).build().unwrap();
        pool.install(|| {
            (0..16u64)
                .into_par_iter()
                .map(|i| {
                    let tr = ChainBinomialSim.run(&compiled, &params, 20261201 + i, &cfg).unwrap();
                    tr.snapshots.into_iter().map(|s| s.int_state.counts).collect()
                })
                .collect()
        })
    };

    let r1 = run_in_pool(1);
    let r4 = run_in_pool(4);
    assert_eq!(r1, r4, "thread-count invariance violated");
}

fn check_pgas_grad_fd(compiled: &Arc<CompiledModel>, params: &[f64], check_names: &[&str], t_end: f64, dt: f64) {
    let mut rng = StatefulRng::new(4242);
    let traj = simulate_reference(compiled, params, t_end, dt, &mut rng).unwrap();
    let obs_model = MultiStreamObsModel::empty(Arc::clone(compiled));
    let oas = build_obs_at_substep(&[], compiled.model.simulation.t_start, dt).unwrap();

    let ll_only = complete_data_loglik(compiled, &traj, params, &[], dt, &obs_model, &oas).unwrap();
    assert!(ll_only.total.is_finite(), "complete_data_loglik must be finite");

    let est_indices: Vec<usize> = check_names
        .iter()
        .map(|n| compiled.param_index[*n])
        .collect();
    let mut model_to_est = vec![None; compiled.model.parameters.len()];
    for (e, &m) in est_indices.iter().enumerate() {
        model_to_est[m] = Some(e);
    }
    let rate_grads = resolve_rate_grad_for_run(&compiled.resolved.rate_grads_indexed, &model_to_est);

    let (ll_grad, grad) = complete_data_loglik_grad(
        compiled,
        &traj,
        params,
        &[],
        dt,
        &obs_model,
        est_indices.len(),
        &rate_grads,
        &oas,
        &est_indices,
    )
    .unwrap();

    assert!(
        (ll_only.total - ll_grad).abs() < 1e-11 * ll_only.total.abs().max(1.0),
        "energy parity failed: pgas={} vs pgas_grad={}",
        ll_only.total,
        ll_grad
    );

    for (e, &name) in check_names.iter().enumerate() {
        let m_idx = est_indices[e];
        let eps = (1e-5 * params[m_idx].abs()).max(1e-8);
        let mut p_plus = params.to_vec();
        let mut p_minus = params.to_vec();
        p_plus[m_idx] += eps;
        p_minus[m_idx] -= eps;
        let lp = complete_data_loglik(compiled, &traj, &p_plus, &[], dt, &obs_model, &oas)
            .unwrap()
            .total;
        let lm = complete_data_loglik(compiled, &traj, &p_minus, &[], dt, &obs_model, &oas)
            .unwrap()
            .total;
        let fd = (lp - lm) / (2.0 * eps);
        let an = grad[e];
        let rel = if fd.abs() > 1e-10 { (an - fd).abs() / fd.abs() } else { (an - fd).abs() };
        assert!(
            rel < 1e-5,
            "gradient mismatch for {name}: analytic={an:.8e}, fd={fd:.8e}, rel={rel:.2e}"
        );
    }
}

#[test]
fn req9_pgas_grad_matches_fd_for_shared_golden_and_mixed_and_inflows() {
    // 1. Compiled 4-cohort, 2-group golden model (source-grouped shared drivers).
    let mut golden = load_golden("../../../ocaml/golden/sir_shared_noise.ir.json");
    apply_scenario_params(&mut golden, "baseline");
    golden.simulation.t_end = 10.0;
    let c_golden = Arc::new(CompiledModel::new(golden).unwrap());
    let p_golden = param_vec(&c_golden);
    check_pgas_grad_fd(&c_golden, &p_golden, &["beta", "gamma", "sigma_env_child", "sigma_env_adult"], 10.0, 1.0);

    // 2. Mixed shared + unshared overdispersion in one model.
    let mut mixed = build_cohort_hazard_model(2, 1000.0, 0.2, 0.05, 0.2, 1.0, 8.0, NoiseMode::Shared);
    mixed.parameters.push(fixed_param("sigma_unshared", 0.15, ParamKind::Positive));
    let mut ugrad = HashMap::new();
    ugrad.insert("sigma_unshared".into(), DerivEntry::Grad(Expr::const_(1.0)));
    mixed.transitions[2].draw_method = DrawMethod::Overdispersed {
        sigma_sq: Expr::param("sigma_unshared"),
        sigma_sq_grad: ugrad,
    };
    let c_mixed = Arc::new(CompiledModel::new(mixed).unwrap());
    let p_mixed = param_vec(&c_mixed);
    check_pgas_grad_fd(&c_mixed, &p_mixed, &["lambda", "mu", "sigma_env", "sigma_unshared"], 8.0, 1.0);

    // 3. Shared-driver inflows (source-less Poisson transitions).
    let mut sgrad = HashMap::new();
    sgrad.insert("sigma_imp".into(), DerivEntry::Grad(Expr::const_(1.0)));
    let mut rgrad = HashMap::new();
    rgrad.insert("r_imp".into(), DerivEntry::Grad(Expr::const_(1.0)));
    let inflow_model = base_model(
        "shared_inflow_grad",
        vec![int_comp("I_0"), int_comp("I_1"), int_comp("I_2")],
        (0..3)
            .map(|c| Transition {
                name: format!("imp_{c}"),
                stoichiometry: vec![StoichiometryEntry(format!("I_{c}"), 1)],
                rate: Expr::param("r_imp"),
                metadata: None,
                draw_method: DrawMethod::SharedOverdispersed { driver: "imp_env".into() },
                rate_grad: rgrad.clone(),
                rate_state_grad: CompGradMap::default(),
                lineage: None,
            })
            .collect(),
        vec![NoiseProcess::IndependentGamma {
            name: "imp_env".into(),
            sigma_sq: Expr::param("sigma_imp"),
            sigma_sq_grad: sgrad,
        }],
        vec![
            fixed_param("r_imp", 12.0, ParamKind::Rate),
            fixed_param("sigma_imp", 0.25, ParamKind::Positive),
        ],
        vec![("I_0", 0.0), ("I_1", 0.0), ("I_2", 0.0)],
        6.0,
        1.0,
    );
    let c_inflow = Arc::new(CompiledModel::new(inflow_model).unwrap());
    let p_inflow = param_vec(&c_inflow);
    check_pgas_grad_fd(&c_inflow, &p_inflow, &["r_imp", "sigma_imp"], 6.0, 1.0);
}

#[test]
fn req9_pgas_scores_shared_driver_gamma_exactly_once_not_per_transition() {
    // K = 10 cohorts sharing 1 driver with dt = 1.0, sigma_sq = 0.25 -> shape = rate = 4.0,
    // so ln Gamma(4) = ln(3!) = ln(6) exactly.
    let k = 10usize;
    let sigma_sq = 0.25;
    let dt = 1.0;
    let m = build_cohort_hazard_model(k, 500.0, 0.2, 0.0, sigma_sq, dt, dt, NoiseMode::Shared);
    let compiled = Arc::new(CompiledModel::new(m).unwrap());
    let params = param_vec(&compiled);

    let g = 1.37_f64;
    let mut counts_before = vec![0i64; compiled.int_local_to_global.len()];
    let mut counts_after = vec![0i64; compiled.int_local_to_global.len()];
    let mut flows = vec![0u64; k];
    for c in 0..k {
        let s_idx = local_int_idx(&compiled, &format!("S_{c}"));
        let i_idx = local_int_idx(&compiled, &format!("I_{c}"));
        counts_before[s_idx] = 500;
        flows[c] = 120;
        counts_after[s_idx] = 380;
        counts_after[i_idx] = 120;
    }

    let td = log_transition_density_substep(
        &compiled,
        &counts_before,
        &flows,
        &[g],
        &mut [],
        &params,
        0.0,
        dt,
        None,
    )
    .unwrap();
    let shape = dt / sigma_sq; // 4.0
    let rate = dt / sigma_sq;  // 4.0
    let ln_gamma_4 = 6.0_f64.ln();
    let expected_gamma_ll = shape * rate.ln() - ln_gamma_4 + (shape - 1.0) * g.ln() - rate * g;

    let traj = PGASTrajectory {
        initial_counts: counts_before.clone(),
        substeps: vec![SubstepRecord {
            counts_before,
            counts_after,
            flows,
            gammas: vec![g],
            t0: 0.0,
            dt_substep: dt,
        }],
    };
    let obs_model = MultiStreamObsModel::empty(Arc::clone(&compiled));
    let oas = build_obs_at_substep(&[], 0.0, dt).unwrap();
    let ll = complete_data_loglik(&compiled, &traj, &params, &[], dt, &obs_model, &oas).unwrap();

    assert!(
        (ll.transition - (td + expected_gamma_ll)).abs() < 1e-11,
        "shared driver must be scored ONCE: got {}, expected {} (td={}, gamma_ll={})",
        ll.transition,
        td + expected_gamma_ll,
        td,
        expected_gamma_ll
    );
}

#[test]
fn req9_pgas_zero_gamma_and_truncated_gammas_edge_cases() {
    let m = build_cohort_hazard_model(2, 500.0, 0.2, 0.0, 0.25, 1.0, 1.0, NoiseMode::Shared);
    let compiled = Arc::new(CompiledModel::new(m).unwrap());
    let params = param_vec(&compiled);

    let mut counts_before = vec![0i64; compiled.int_local_to_global.len()];
    for c in 0..2 {
        counts_before[local_int_idx(&compiled, &format!("S_{c}"))] = 500;
    }

    // 1. Truncated gammas (empty when n_drivers == 1) -> -inf.
    let td_trunc = log_transition_density_substep(
        &compiled, &counts_before, &[0, 0], &[], &mut [], &params, 0.0, 1.0, None,
    )
    .unwrap();
    assert_eq!(td_trunc, f64::NEG_INFINITY);

    // 2. g_d == 0.0 with zero flows -> 0.0 (no fall-through to Poisson inflow).
    let td_zero_ok = log_transition_density_substep(
        &compiled, &counts_before, &[0, 0], &[0.0], &mut [], &params, 0.0, 1.0, None,
    )
    .unwrap();
    assert_eq!(td_zero_ok, 0.0);

    // 3. g_d == 0.0 with nonzero flow -> -inf in BOTH pgas and pgas_grad.
    let td_zero_bad = log_transition_density_substep(
        &compiled, &counts_before, &[1, 0], &[0.0], &mut [], &params, 0.0, 1.0, None,
    )
    .unwrap();
    assert_eq!(td_zero_bad, f64::NEG_INFINITY);

    let mut counts_after = counts_before.clone();
    let s0 = local_int_idx(&compiled, "S_0");
    let i0 = local_int_idx(&compiled, "I_0");
    counts_after[s0] -= 1;
    counts_after[i0] += 1;
    let traj_bad = PGASTrajectory {
        initial_counts: counts_before.clone(),
        substeps: vec![SubstepRecord {
            counts_before,
            counts_after,
            flows: vec![1, 0],
            gammas: vec![0.0],
            t0: 0.0,
            dt_substep: 1.0,
        }],
    };
    let obs_model = MultiStreamObsModel::empty(Arc::clone(&compiled));
    let oas = build_obs_at_substep(&[], 0.0, 1.0).unwrap();
    let est_indices = vec![compiled.param_index["lambda"]];
    let mut model_to_est = vec![None; compiled.model.parameters.len()];
    model_to_est[est_indices[0]] = Some(0);
    let rate_grads = resolve_rate_grad_for_run(&compiled.resolved.rate_grads_indexed, &model_to_est);
    let (ll_grad_bad, _) = complete_data_loglik_grad(
        &compiled,
        &traj_bad,
        &params,
        &[],
        1.0,
        &obs_model,
        1,
        &rate_grads,
        &oas,
        &est_indices,
    )
    .unwrap();
    assert_eq!(ll_grad_bad, f64::NEG_INFINITY, "pgas_grad must return -inf when g_d == 0 and flow > 0");
}
