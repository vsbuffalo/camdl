//! Stream-local accumulated flow bindings (`Projection::FlowBindings`) and
//! `Expr::ObsFlowRef` tests:
//!
//! 1. Strict missing-flow-context checks: `ObsFlowRef` MUST NEVER default to
//!    `0.0` when `EvalCtx::obs_flows` is `None` or out of bounds (`eval_resolved`
//!    panics; `eval_expr` returns `Err(SimError::Validation(_))`).
//! 2. Semantic equivalence: `FlowRatio`, `FlowBindings` Form 1 (with `projected`),
//!    and `FlowBindings` Form 2 (without `projected`) produce bit-identical
//!    log-likelihoods, identical `UndefinedFlowKernel` diagnostics, identical
//!    `is_genuine_zero_weight() == false` (so `pfilter` fails rather than
//!    collapsing), and identical `NaN` / `-inf` behavior EVEN under
//!    `EvalSettings { allow_degenerate_rates: true }`.
//! 3. Exact ODE `det_grad` finite-difference oracle for:
//!    - regularized `beta_binomial` under both Form 1 (`projection_flow_grad` +
//!      `proj_grad` + `grad`) and Form 2 (`flow_grad` + `grad`), verifying Form 1
//!      and Form 2 agree to `< 1e-12` and both match central finite differences
//!      across dynamic (`beta`) and observation (`tau`, `p0`, `conc`) parameters;
//!    - unregularized `FlowRatio` ≡ `FlowBindings` Form 1 ≡ `FlowBindings` Form 2
//!      ODE gradients matching each other and central finite differences.

use std::collections::HashMap;
use std::sync::Arc;

use ir::{
    deriv::{DerivEntry, FlowGradMap, GradMap},
    expr::{BinOp, Expr, ProjectedExpr},
    model::{
        Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule,
        SimulationConfig,
    },
    observation::{
        BetaBinomialLikelihood, BinomialLikelihood, ColumnRole, Covers, Likelihood, ObsColumn,
        ObsFlowBinding, ObservationModel as IrObs, ObservationSchedule, Projection,
    },
    parameter::{ParamKind, ParamValue, Parameter},
    transition::{DrawMethod, StoichiometryEntry, Transition},
    Diffable, Model,
};
use sim::{
    compiled_model::{CompiledModel, EvalSettings},
    config::OdeConfig,
    error::SimError,
    inference::{
        chain_binomial_process::ChainBinomialProcess,
        dense_cells,
        multi_stream_obs::{
            BoundObs, MultiStreamObsModel, StreamProjection, StreamSpec, StreamTimes,
        },
        obs_attempt::NegInfCause,
        obs_loglik::binom_logpmf,
        ode_grad::det_grad,
        particle_filter::bootstrap_filter,
        traits::SMCConfig,
    },
    ode::run_ode,
    propensity::{eval_expr, EvalCtx},
    resolved_expr::{eval_resolved, ResolvedExpr},
    state::{IntState, RealState},
};

fn projected() -> Expr {
    Expr::Projected(ProjectedExpr { projected: () })
}

fn deterministic(name: &str, target: &str, k: f64) -> Transition {
    Transition {
        rate_state_grad: Default::default(),
        name: name.into(),
        stoichiometry: vec![StoichiometryEntry(target.into(), 1)],
        rate: Expr::const_(k),
        metadata: None,
        draw_method: DrawMethod::Deterministic,
        rate_grad: Default::default(),
        lineage: None,
    }
}

fn col(name: &str, kind: ParamKind) -> ObsColumn {
    ObsColumn { name: name.into(), role: ColumnRole::Value(kind) }
}

fn two_flow_model(
    kc: f64,
    kf: f64,
    observations: Vec<IrObs>,
    eval: EvalSettings,
) -> Arc<CompiledModel> {
    let m = Model {
        constants: vec![],
        derived_compartments: vec![],
        reparameterizations: vec![],
        ic_grad: Default::default(),
        name: "flow_bindings_equiv".into(),
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None,
        origin: None,
        origin_rata_die: None,
        compartments: vec![
            Compartment { name: "Dc".into(), kind: CompartmentKind::Integer },
            Compartment { name: "Df".into(), kind: CompartmentKind::Integer },
        ],
        transitions: vec![deterministic("comm", "Dc", kc), deterministic("fac", "Df", kf)],
        noise_processes: vec![],
        ode_equations: vec![],
        time_functions: vec![],
        tables: vec![],
        interventions: vec![],
        observations,
        bindings: vec![],
        per_eval_bindings: vec![],
        parameters: vec![Parameter {
            name: "dummy".into(),
            value: ParamValue::Fixed { value: 0.0 },
            param_kind: None,
            param_dim: None,
        }],
        initial_conditions: InitialConditions::constants(HashMap::from([
            ("Dc".into(), 0.0),
            ("Df".into(), 0.0),
        ])),
        output: OutputConfig {
            times: OutputSchedule::AtTimes(vec![0.0, 21.0]),
            trajectory: true,
            observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0,
            t_end: 21.0,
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
        lets: Vec::new(),
    };
    let mut cm = CompiledModel::new(m).unwrap();
    cm.eval = eval;
    Arc::new(cm)
}

fn obs_base(projection: Projection, likelihood: Likelihood) -> IrObs {
    IrObs {
        name: "comm_frac".into(),
        source: "comm_frac".into(),
        columns: vec![
            ObsColumn { name: "time".into(), role: ColumnRole::Time },
            col("comm_frac", ParamKind::Count),
            col("n_deaths", ParamKind::Count),
        ],
        scored: "comm_frac".into(),
        emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
        stratum: vec![],
        covers: Some(Covers::Until { offset: 0.0, span: 7.0 }),
        projection,
        projection_state_grad: Default::default(),
        projection_flow_grad: Default::default(),
        likelihood,
    }
}

fn bind_one(
    compiled: Arc<CompiledModel>,
    times: Vec<f64>,
    cells: Vec<f64>,
    aux: Vec<Vec<(String, f64)>>,
) -> MultiStreamObsModel {
    let om = compiled.model.observations[0].clone();
    let projection = StreamProjection::from_ir(&om.projection, &compiled, &om.name).unwrap();
    let spec = StreamSpec {
        times: StreamTimes::contiguous_for(&projection, 0.0, times).unwrap(),
        projection,
        ir_model: om,
        observations: dense_cells(cells),
        aux,
    };
    MultiStreamObsModel::new(BoundObs::bind(0.0, vec![spec]).unwrap().0, compiled).unwrap()
}

fn build_equiv_streams() -> [IrObs; 3] {
    let a = Expr::obs_flow_ref("a");
    let b = Expr::obs_flow_ref("b");
    let ratio_expr = Expr::bin_op(BinOp::Div, a.clone(), Expr::bin_op(BinOp::Add, a, b));

    // Form 0: FlowRatio
    let s_ratio = obs_base(
        Projection::FlowRatio {
            numerator: vec!["comm".into()],
            denominator: vec!["comm".into(), "fac".into()],
        },
        Likelihood::Binomial(BinomialLikelihood {
            n: Expr::obs_column_ref("n_deaths"),
            p: Diffable::new(projected()),
        }),
    );

    // Form 1: FlowBindings with explicit `projected = a / (a + b)`
    let s_form1 = obs_base(
        Projection::FlowBindings {
            bindings: vec![
                ObsFlowBinding { name: "a".into(), flows: vec!["comm".into()] },
                ObsFlowBinding { name: "b".into(), flows: vec!["fac".into()] },
            ],
            projected: Some(ratio_expr.clone()),
        },
        Likelihood::Binomial(BinomialLikelihood {
            n: Expr::obs_column_ref("n_deaths"),
            p: Diffable::new(projected()),
        }),
    );

    // Form 2: FlowBindings with omitted `projected`, `p = a / (a + b)` directly in likelihood
    let s_form2 = obs_base(
        Projection::FlowBindings {
            bindings: vec![
                ObsFlowBinding { name: "a".into(), flows: vec!["comm".into()] },
                ObsFlowBinding { name: "b".into(), flows: vec!["fac".into()] },
            ],
            projected: None,
        },
        Likelihood::Binomial(BinomialLikelihood {
            n: Expr::obs_column_ref("n_deaths"),
            p: Diffable::new(ratio_expr),
        }),
    );

    [s_ratio, s_form1, s_form2]
}

// ── 1. Strict missing-flow-context checks (no silent zero default) ──────────

#[test]
#[should_panic(expected = "ObsFlowRef")]
fn obs_flow_ref_panics_when_context_missing() {
    let compiled = two_flow_model(1.0, 1.0, vec![], EvalSettings::default());
    let int_s = IntState::new(compiled.int_local_to_global.len());
    let real_s = RealState::new(compiled.real_local_to_global.len());
    let ctx = EvalCtx {
        model: &compiled,
        int_s: &int_s,
        real_s: &real_s,
        params: &compiled.default_params,
        t: 0.0,
        dt: 1.0,
        projected: None,
        aux: None,
        int_float_override: None,
        per_eval: None,
        obs_flows: None,
        in_observation: true,
    };
    let _ = eval_resolved(&ResolvedExpr::ObsFlowRef(0), &ctx);
}

#[test]
#[should_panic(expected = "ObsFlowRef")]
fn obs_flow_ref_panics_when_slot_out_of_bounds() {
    let compiled = two_flow_model(1.0, 1.0, vec![], EvalSettings::default());
    let int_s = IntState::new(compiled.int_local_to_global.len());
    let real_s = RealState::new(compiled.real_local_to_global.len());
    let ctx = EvalCtx {
        model: &compiled,
        int_s: &int_s,
        real_s: &real_s,
        params: &compiled.default_params,
        t: 0.0,
        dt: 1.0,
        projected: None,
        aux: None,
        int_float_override: None,
        per_eval: None,
        obs_flows: Some(&[]),
        in_observation: true,
    };
    let _ = eval_resolved(&ResolvedExpr::ObsFlowRef(0), &ctx);
}

#[test]
fn eval_expr_obs_flow_ref_returns_validation_err() {
    let compiled = two_flow_model(1.0, 1.0, vec![], EvalSettings::default());
    let int_s = IntState::new(compiled.int_local_to_global.len());
    let real_s = RealState::new(compiled.real_local_to_global.len());
    let ctx = EvalCtx {
        model: &compiled,
        int_s: &int_s,
        real_s: &real_s,
        params: &compiled.default_params,
        t: 0.0,
        dt: 1.0,
        projected: None,
        aux: None,
        int_float_override: None,
        per_eval: None,
        obs_flows: None,
        in_observation: true,
    };
    let err = eval_expr(&Expr::obs_flow_ref("a"), &ctx)
        .expect_err("eval_expr must refuse ObsFlowRef instead of defaulting to 0.0");
    assert!(
        matches!(err, SimError::Validation(_)),
        "expected SimError::Validation, got {err:?}"
    );
}

// ── 2. Semantic equivalence: FlowRatio ≡ FlowBindings Form 1 ≡ Form 2 ──────

#[test]
fn flow_ratio_and_flow_bindings_forms_are_semantically_identical() {
    let labels = ["FlowRatio", "FlowBindings(projected)", "FlowBindings(no projected)"];
    let counts = vec![0i64; 2];

    for allow_degen in [false, true] {
        let eval = EvalSettings { allow_degenerate_rates: allow_degen, ..EvalSettings::default() };
        let streams = build_equiv_streams();

        // (a) Positive denominator: 21 and 35 events → p = 21/56.
        let mut lls_pos = Vec::new();
        for (i, s) in streams.iter().cloned().enumerate() {
            let compiled = two_flow_model(3.0, 5.0, vec![s], eval);
            let obs = bind_one(
                compiled.clone(),
                vec![7.0],
                vec![8.0],
                vec![vec![("n_deaths".into(), 20.0)]],
            );
            let mut acc = vec![0u64; obs.n_interval_streams()];
            obs.fold_into_acc(&[21, 35], &mut acc);
            let ll = obs.log_likelihood_from_flows_and_counts(
                &acc,
                &counts,
                0,
                &compiled.default_params,
            );
            let want = binom_logpmf(8, 20, 21.0 / 56.0);
            assert_eq!(
                ll, want,
                "{} (allow_degen={allow_degen}): positive denom ll mismatch",
                labels[i]
            );
            lls_pos.push(ll);
        }
        assert_eq!(lls_pos[0], lls_pos[1]);
        assert_eq!(lls_pos[0], lls_pos[2]);

        // (b) Zero denominator with n = 0, k = 0 → exact 0.0 across all three.
        for (i, s) in streams.iter().cloned().enumerate() {
            let compiled = two_flow_model(0.0, 0.0, vec![s], eval);
            let obs = bind_one(
                compiled.clone(),
                vec![7.0],
                vec![0.0],
                vec![vec![("n_deaths".into(), 0.0)]],
            );
            let mut acc = vec![0u64; obs.n_interval_streams()];
            obs.fold_into_acc(&[0, 0], &mut acc);
            let ll = obs.log_likelihood_from_flows_and_counts(
                &acc,
                &counts,
                0,
                &compiled.default_params,
            );
            assert_eq!(
                ll, 0.0,
                "{} (allow_degen={allow_degen}): 0/0 with n=0 must score 0.0",
                labels[i]
            );
        }

        // (c) Zero denominator with n = 5, k = 2 → -inf + UndefinedFlowKernel +
        //     NOT genuine zero weight EVEN when allow_degenerate_rates = true!
        for (i, s) in streams.iter().cloned().enumerate() {
            let compiled = two_flow_model(0.0, 0.0, vec![s], eval);
            let obs = bind_one(
                compiled.clone(),
                vec![7.0],
                vec![2.0],
                vec![vec![("n_deaths".into(), 5.0)]],
            );
            let mut acc = vec![0u64; obs.n_interval_streams()];
            obs.fold_into_acc(&[0, 0], &mut acc);
            let ll = obs.log_likelihood_from_flows_and_counts(
                &acc,
                &counts,
                0,
                &compiled.default_params,
            );
            assert_eq!(
                ll,
                f64::NEG_INFINITY,
                "{} (allow_degen={allow_degen}): 0/0 with n>0 must score -inf (never coerce to 0.0)",
                labels[i]
            );

            // Inspect attempt / cause via bootstrap_filter collapse diagnostic.
            let process = ChainBinomialProcess::new(compiled.clone());
            let cfg = SMCConfig {
                n_particles: 8,
                dt: 1.0,
                t_start: 0.0,
                skip_first_obs_from_loglik: false,
                record_ancestry: false,
                path_recording: Default::default(),
                record_prequential: false,
                record_predictions: false,
                record_stream_means: false,
                max_substeps: sim::inference::degeneracy::ITER_BUDGET,
                binomial: sim::rng::BinomialAlgorithm::Btpe,
            };
            let res = bootstrap_filter(&process, &obs, &compiled.default_params, &cfg, 42)
                .expect("bootstrap_filter returns Ok with collapse");
            assert_eq!(
                res.log_likelihood,
                f64::NEG_INFINITY,
                "{} (allow_degen={allow_degen}): expected -inf loglik",
                labels[i]
            );
            let report = res
                .collapse
                .expect("zero-denom window with n>0 must attach a FilterCollapse");
            assert_eq!(report.attempts.len(), 1);
            assert!(
                report.attempts[0]
                    .neg_inf_causes
                    .iter()
                    .any(|(c, _)| matches!(c, NegInfCause::UndefinedFlowKernel { .. })),
                "{} (allow_degen={allow_degen}): expected UndefinedFlowKernel, got {:?}",
                labels[i],
                report.attempts[0].neg_inf_causes
            );
            assert!(
                !report.is_genuine_zero_likelihood(),
                "{} (allow_degen={allow_degen}): UndefinedFlowKernel must NEVER be classified as genuine zero likelihood (Collapsed)",
                labels[i]
            );
        }
    }
}

// ── 3. ODE det_grad FD oracle: regularized BetaBinomial & unregularized ratio ─

fn load_seir_base() -> Model {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let path = std::path::PathBuf::from(&manifest)
        .join("../../../ocaml/golden/seir_observations.ir.json");
    let mut model: Model = ir::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    model.initial_conditions = InitialConditions::constants(HashMap::from([
        ("S".to_string(), 9990.0),
        ("E".to_string(), 0.0),
        ("I".to_string(), 10.0),
        ("R".to_string(), 0.0),
    ]));
    model.ic_grad = HashMap::new();
    model.simulation.t_end = 56.0;
    for p in &mut model.parameters {
        if p.value.resolved_value().is_none() {
            let v = match p.name.as_str() {
                "beta" => 0.6,
                "sigma" => 0.2,
                "gamma" => 0.1,
                "k" => 8.0,
                "rho" => 0.5,
                "p_detect" => 0.8,
                "N0" => 10000.0,
                "I0" => 10.0,
                _ => 0.5,
            };
            p.value = p.value.with_value(v);
        }
    }
    model
}

fn add_param(model: &mut Model, name: &str, val: f64, kind: ParamKind) {
    model.parameters.push(Parameter {
        name: name.into(),
        value: ParamValue::Estimated {
            init: Some(val),
            bounds: Some((1e-4, 1000.0)),
            prior: ir::parameter::PriorSpec::Flat,
        },
        param_kind: Some(kind),
        param_dim: None,
    });
}

fn params_vec(compiled: &CompiledModel) -> Vec<f64> {
    let mut params = vec![0.0; compiled.param_index.len()];
    for p in &compiled.model.parameters {
        params[compiled.param_index[p.name.as_str()]] = p.value.resolved_value().unwrap();
    }
    params
}

/// Build the regularized BetaBinomial model on SEIR (`a = incidence(infection)`,
/// `b = incidence(recovery)`):
///   `m = (a + tau * p0) / (a + b + tau)`
///   `alpha = m * conc`, `beta = (1 - m) * conc`
/// Either Form 1 (`projected = m`) or Form 2 (`projected: None`, `m` inline).
fn seir_regularized_bb_model(with_projected: bool) -> Model {
    let mut model = load_seir_base();
    add_param(&mut model, "tau", 5.0, ParamKind::Positive);
    add_param(&mut model, "p0", 0.35, ParamKind::Probability);
    add_param(&mut model, "conc", 12.0, ParamKind::Positive);

    let a = Expr::obs_flow_ref("a");
    let b = Expr::obs_flow_ref("b");
    let tau = Expr::param("tau");
    let p0 = Expr::param("p0");
    let conc = Expr::param("conc");

    let add = |l: Expr, r: Expr| Expr::bin_op(BinOp::Add, l, r);
    let sub = |l: Expr, r: Expr| Expr::bin_op(BinOp::Sub, l, r);
    let mul = |l: Expr, r: Expr| Expr::bin_op(BinOp::Mul, l, r);
    let div = |l: Expr, r: Expr| Expr::bin_op(BinOp::Div, l, r);

    let num = add(a.clone(), mul(tau.clone(), p0.clone()));
    let den = add(add(a.clone(), b.clone()), tau.clone());
    let den_sq = mul(den.clone(), den.clone());
    let m = div(num.clone(), den.clone());

    // Exact analytic partials of m = (a + tau * p0) / (a + b + tau):
    //   ∂m/∂a   = (den - num) / den^2 = (b + tau * (1 - p0)) / den^2
    //   ∂m/∂b   = -num / den^2
    //   ∂m/∂tau = (p0 * den - num) / den^2
    //   ∂m/∂p0  = tau / den
    let dm_da = div(sub(den.clone(), num.clone()), den_sq.clone());
    let dm_db = div(sub(Expr::const_(0.0), num.clone()), den_sq.clone());
    let dm_dtau = div(sub(mul(p0.clone(), den.clone()), num.clone()), den_sq.clone());
    let dm_dp0 = div(tau.clone(), den.clone());

    let neg = |e: Expr| Expr::bin_op(BinOp::Sub, Expr::const_(0.0), e);

    let alpha_grad: GradMap = HashMap::from([
        ("tau".into(), DerivEntry::Grad(mul(dm_dtau.clone(), conc.clone()))),
        ("p0".into(), DerivEntry::Grad(mul(dm_dp0.clone(), conc.clone()))),
        ("conc".into(), DerivEntry::Grad(m.clone())),
    ]);
    let beta_grad: GradMap = HashMap::from([
        ("tau".into(), DerivEntry::Grad(mul(neg(dm_dtau.clone()), conc.clone()))),
        ("p0".into(), DerivEntry::Grad(mul(neg(dm_dp0.clone()), conc.clone()))),
        ("conc".into(), DerivEntry::Grad(sub(Expr::const_(1.0), m.clone()))),
    ]);

    let (projection, proj_flow_grad, alpha_diff, beta_diff) = if with_projected {
        let proj = Projection::FlowBindings {
            bindings: vec![
                ObsFlowBinding { name: "a".into(), flows: vec!["infection".into()] },
                ObsFlowBinding { name: "b".into(), flows: vec!["recovery".into()] },
            ],
            projected: Some(m),
        };
        let pfg = FlowGradMap(HashMap::from([
            ("a".into(), DerivEntry::Grad(dm_da)),
            ("b".into(), DerivEntry::Grad(dm_db)),
        ]));
        let alpha_d = Diffable {
            expr: mul(projected(), conc.clone()),
            grad: alpha_grad,
            proj_grad: Some(DerivEntry::Grad(conc.clone())),
            flow_grad: Default::default(),
        };
        let beta_d = Diffable {
            expr: mul(sub(Expr::const_(1.0), projected()), conc.clone()),
            grad: beta_grad,
            proj_grad: Some(DerivEntry::Grad(neg(conc))),
            flow_grad: Default::default(),
        };
        (proj, pfg, alpha_d, beta_d)
    } else {
        let proj = Projection::FlowBindings {
            bindings: vec![
                ObsFlowBinding { name: "a".into(), flows: vec!["infection".into()] },
                ObsFlowBinding { name: "b".into(), flows: vec!["recovery".into()] },
            ],
            projected: None,
        };
        let alpha_d = Diffable {
            expr: mul(m.clone(), conc.clone()),
            grad: alpha_grad,
            proj_grad: None,
            flow_grad: FlowGradMap(HashMap::from([
                ("a".into(), DerivEntry::Grad(mul(dm_da.clone(), conc.clone()))),
                ("b".into(), DerivEntry::Grad(mul(dm_db.clone(), conc.clone()))),
            ])),
        };
        let beta_d = Diffable {
            expr: mul(sub(Expr::const_(1.0), m), conc.clone()),
            grad: beta_grad,
            proj_grad: None,
            flow_grad: FlowGradMap(HashMap::from([
                ("a".into(), DerivEntry::Grad(mul(neg(dm_da), conc.clone()))),
                ("b".into(), DerivEntry::Grad(mul(neg(dm_db), conc))),
            ])),
        };
        (proj, FlowGradMap::default(), alpha_d, beta_d)
    };

    let obs = IrObs {
        name: "age_share".into(),
        source: "age_share".into(),
        columns: vec![
            ObsColumn { name: "time".into(), role: ColumnRole::Time },
            col("age_share", ParamKind::Count),
            col("n_tested", ParamKind::Count),
        ],
        scored: "age_share".into(),
        emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
        stratum: vec![],
        covers: Some(Covers::Until { offset: 0.0, span: 7.0 }),
        projection,
        projection_state_grad: Default::default(),
        projection_flow_grad: proj_flow_grad,
        likelihood: Likelihood::BetaBinomial(BetaBinomialLikelihood {
            n: Expr::obs_column_ref("n_tested"),
            alpha: alpha_diff,
            beta: beta_diff,
        }),
    };
    model.observations = vec![obs];
    model
}

#[test]
fn flow_bindings_ode_det_grad_matches_finite_differences_form1_and_form2() {
    let dt = 1.0;
    let obs_times: Vec<f64> = (1..=8).map(|w| (w * 7) as f64).collect();

    let c1 = Arc::new(CompiledModel::new(seir_regularized_bb_model(true)).unwrap());
    let c2 = Arc::new(CompiledModel::new(seir_regularized_bb_model(false)).unwrap());

    let params = params_vec(&c1);
    let est = vec![
        c1.param_index["beta"],
        c1.param_index["tau"],
        c1.param_index["p0"],
        c1.param_index["conc"],
    ];
    let names = ["beta", "tau", "p0", "conc"];

    // Synthesize realistic counts from an ODE run at true params.
    let cfg = OdeConfig { t_start: 0.0, t_end: 56.0, dt };
    let traj = run_ode(&c1, &params, &cfg, None, None).unwrap();
    let tr_inf = c1.model.transitions.iter().position(|t| t.name == "infection").unwrap();
    let tr_rec = c1.model.transitions.iter().position(|t| t.name == "recovery").unwrap();

    let n_tested = 100.0;
    let mut k_obs = Vec::new();
    let mut acc_a: f64 = 0.0;
    let mut acc_b: f64 = 0.0;
    let mut next_idx = 0usize;
    for (i, snap) in traj.snapshots.iter().enumerate() {
        if i > 0 {
            let sim::state::Flows::Real(ref f) = snap.flows else {
                panic!("ODE trajectory must have real flows");
            };
            acc_a += f[tr_inf];
            acc_b += f[tr_rec];
        }
        if next_idx < obs_times.len() && (snap.t - obs_times[next_idx]).abs() < 1e-9 {
            let m = (acc_a + 5.0 * 0.35) / (acc_a + acc_b + 5.0);
            k_obs.push((n_tested * m).round());
            acc_a = 0.0;
            acc_b = 0.0;
            next_idx += 1;
        }
    }
    assert_eq!(k_obs.len(), obs_times.len());
    let aux: Vec<Vec<(String, f64)>> =
        obs_times.iter().map(|_| vec![("n_tested".into(), n_tested)]).collect();

    let obs1 = bind_one(c1.clone(), obs_times.clone(), k_obs.clone(), aux.clone());
    let obs2 = bind_one(c2.clone(), obs_times.clone(), k_obs, aux);

    let (ll1, grad1) = det_grad(&c1, &obs1, &obs_times, dt, dt, &params, &est).unwrap();
    let (ll2, grad2) = det_grad(&c2, &obs2, &obs_times, dt, dt, &params, &est).unwrap();

    assert!(ll1.is_finite(), "Form 1 loglik must be finite, got {ll1}");
    assert!(
        (ll1 - ll2).abs() < 1e-12,
        "Form 1 and Form 2 loglik must match: {ll1} vs {ll2}"
    );
    for (i, name) in names.iter().enumerate() {
        assert!(
            (grad1[i] - grad2[i]).abs() < 1e-10,
            "Form 1 vs Form 2 gradient mismatch on {name}: {} vs {}",
            grad1[i],
            grad2[i]
        );
    }

    // Central finite-difference check against Form 1 (and therefore Form 2).
    let eps = 1e-6;
    for (i, &midx) in est.iter().enumerate() {
        let mut pp = params.clone();
        let mut pm = params.clone();
        pp[midx] += eps;
        pm[midx] -= eps;
        let (llp, _) = det_grad(&c1, &obs1, &obs_times, dt, dt, &pp, &est).unwrap();
        let (llm, _) = det_grad(&c1, &obs1, &obs_times, dt, dt, &pm, &est).unwrap();
        let fd = (llp - llm) / (2.0 * eps);
        let rel = if fd.abs() > 1e-8 {
            (grad1[i] - fd).abs() / fd.abs()
        } else {
            (grad1[i] - fd).abs()
        };
        assert!(
            rel < 1e-5,
            "det_grad ∂/∂{} = {} vs FD {} (rel err {:.2e})",
            names[i],
            grad1[i],
            fd,
            rel
        );
        // Non-vacuity: every gradient component must be materially nonzero.
        assert!(
            grad1[i].abs() > 1e-4,
            "∂/∂{} must be materially nonzero, got {}",
            names[i],
            grad1[i]
        );
    }
}

/// Unregularized `FlowRatio` ≡ `FlowBindings` Form 1 (with `projected`) ≡
/// `FlowBindings` Form 2 (without `projected`): all three produce identical
/// ODE log-likelihoods and gradients, matching central finite differences.
#[test]
fn flow_ratio_and_flow_bindings_unregularized_ode_det_grad_match_and_equal_fd() {
    let dt = 1.0;
    let obs_times: Vec<f64> = (1..=6).map(|w| (w * 7) as f64).collect();

    let a = Expr::obs_flow_ref("a");
    let b = Expr::obs_flow_ref("b");
    let add = |l: Expr, r: Expr| Expr::bin_op(BinOp::Add, l, r);
    let sub = |l: Expr, r: Expr| Expr::bin_op(BinOp::Sub, l, r);
    let mul = |l: Expr, r: Expr| Expr::bin_op(BinOp::Mul, l, r);
    let div = |l: Expr, r: Expr| Expr::bin_op(BinOp::Div, l, r);
    let den = add(a.clone(), b.clone());
    let den_sq = mul(den.clone(), den.clone());
    let ratio = div(a.clone(), den.clone());
    let dr_da = div(b.clone(), den_sq.clone());
    let dr_db = div(sub(Expr::const_(0.0), a.clone()), den_sq);

    let mk_model = |form: usize| -> Model {
        let mut model = load_seir_base();
        let (projection, proj_flow_grad, p_diff) = match form {
            0 => (
                Projection::FlowRatio {
                    numerator: vec!["infection".into()],
                    denominator: vec!["infection".into(), "recovery".into()],
                },
                FlowGradMap::default(),
                Diffable {
                    expr: projected(),
                    grad: GradMap::new(),
                    proj_grad: Some(DerivEntry::Grad(Expr::const_(1.0))),
                    flow_grad: FlowGradMap::default(),
                },
            ),
            1 => (
                Projection::FlowBindings {
                    bindings: vec![
                        ObsFlowBinding { name: "a".into(), flows: vec!["infection".into()] },
                        ObsFlowBinding { name: "b".into(), flows: vec!["recovery".into()] },
                    ],
                    projected: Some(ratio.clone()),
                },
                FlowGradMap(HashMap::from([
                    ("a".into(), DerivEntry::Grad(dr_da.clone())),
                    ("b".into(), DerivEntry::Grad(dr_db.clone())),
                ])),
                Diffable {
                    expr: projected(),
                    grad: GradMap::new(),
                    proj_grad: Some(DerivEntry::Grad(Expr::const_(1.0))),
                    flow_grad: FlowGradMap::default(),
                },
            ),
            _ => (
                Projection::FlowBindings {
                    bindings: vec![
                        ObsFlowBinding { name: "a".into(), flows: vec!["infection".into()] },
                        ObsFlowBinding { name: "b".into(), flows: vec!["recovery".into()] },
                    ],
                    projected: None,
                },
                FlowGradMap::default(),
                Diffable {
                    expr: ratio.clone(),
                    grad: GradMap::new(),
                    proj_grad: None,
                    flow_grad: FlowGradMap(HashMap::from([
                        ("a".into(), DerivEntry::Grad(dr_da.clone())),
                        ("b".into(), DerivEntry::Grad(dr_db.clone())),
                    ])),
                },
            ),
        };
        model.observations = vec![IrObs {
            name: "inf_share".into(),
            source: "inf_share".into(),
            columns: vec![
                ObsColumn { name: "time".into(), role: ColumnRole::Time },
                col("inf_share", ParamKind::Count),
                col("n_tested", ParamKind::Count),
            ],
            scored: "inf_share".into(),
            emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
            stratum: vec![],
            covers: Some(Covers::Until { offset: 0.0, span: 7.0 }),
            projection,
            projection_state_grad: Default::default(),
            projection_flow_grad: proj_flow_grad,
            likelihood: Likelihood::Binomial(BinomialLikelihood {
                n: Expr::obs_column_ref("n_tested"),
                p: p_diff,
            }),
        }];
        model
    };

    let c0 = Arc::new(CompiledModel::new(mk_model(0)).unwrap());
    let c1 = Arc::new(CompiledModel::new(mk_model(1)).unwrap());
    let c2 = Arc::new(CompiledModel::new(mk_model(2)).unwrap());
    let params = params_vec(&c0);
    let est = vec![c0.param_index["beta"], c0.param_index["gamma"]];
    let names = ["beta", "gamma"];

    let k_obs = vec![75.0, 72.0, 68.0, 60.0, 48.0, 35.0];
    let aux: Vec<Vec<(String, f64)>> =
        obs_times.iter().map(|_| vec![("n_tested".into(), 100.0)]).collect();
    let o0 = bind_one(c0.clone(), obs_times.clone(), k_obs.clone(), aux.clone());
    let o1 = bind_one(c1.clone(), obs_times.clone(), k_obs.clone(), aux.clone());
    let o2 = bind_one(c2.clone(), obs_times.clone(), k_obs, aux);

    let (ll0, g0) = det_grad(&c0, &o0, &obs_times, dt, dt, &params, &est).unwrap();
    let (ll1, g1) = det_grad(&c1, &o1, &obs_times, dt, dt, &params, &est).unwrap();
    let (ll2, g2) = det_grad(&c2, &o2, &obs_times, dt, dt, &params, &est).unwrap();

    assert!(ll0.is_finite());
    assert!((ll0 - ll1).abs() < 1e-12, "FlowRatio vs Form 1 ll: {ll0} vs {ll1}");
    assert!((ll0 - ll2).abs() < 1e-12, "FlowRatio vs Form 2 ll: {ll0} vs {ll2}");
    for i in 0..est.len() {
        assert!((g0[i] - g1[i]).abs() < 1e-10, "FlowRatio vs Form 1 grad[{}]: {} vs {}", names[i], g0[i], g1[i]);
        assert!((g0[i] - g2[i]).abs() < 1e-10, "FlowRatio vs Form 2 grad[{}]: {} vs {}", names[i], g0[i], g2[i]);
    }

    let eps = 1e-6;
    for (i, &midx) in est.iter().enumerate() {
        let mut pp = params.clone();
        let mut pm = params.clone();
        pp[midx] += eps;
        pm[midx] -= eps;
        let (llp, _) = det_grad(&c0, &o0, &obs_times, dt, dt, &pp, &est).unwrap();
        let (llm, _) = det_grad(&c0, &o0, &obs_times, dt, dt, &pm, &est).unwrap();
        let fd = (llp - llm) / (2.0 * eps);
        let rel = (g0[i] - fd).abs() / fd.abs().max(1e-8);
        assert!(rel < 1e-5, "∂/∂{} = {} vs FD {} (rel {:.2e})", names[i], g0[i], fd, rel);
        assert!(g0[i].abs() > 1e-2, "∂/∂{} must be nonzero, got {}", names[i], g0[i]);
    }
}

/// ODE gradient capability refuses a FlowBindings likelihood argument that
/// reads a compartment directly (e.g. `rate = rho * c * S / N0`), since
/// `Diffable` carries no `∂arg/∂compartment` term; moving the compartment read
/// into `projected = c * S / N0` with `rate = rho * projected` is accepted and
/// matches central finite differences on both dynamic (`beta`) and observation
/// (`rho`) parameters.
#[test]
fn flow_bindings_direct_compartment_in_likelihood_refused_and_projected_matches_fd() {
    use ir::deriv::CompGradMap;
    use ir::observation::PoissonLikelihood;
    use sim::inference::gradient_capability::preflight_gradient_ode;
    use std::collections::HashSet;

    let mul = |l: Expr, r: Expr| Expr::bin_op(BinOp::Mul, l, r);
    let div = |l: Expr, r: Expr| Expr::bin_op(BinOp::Div, l, r);
    let c_ref = Expr::obs_flow_ref("c");
    let s_pop = Expr::pop("S");
    let rho_e = Expr::param("rho");
    let n0_e = Expr::param("N0");

    // 1. Direct compartment `S` inside a FlowBindings likelihood argument:
    //    `rate = rho * c * S / N0`. Must be refused by `preflight_gradient_ode`.
    let mut direct_model = load_seir_base();
    let direct_rate_expr = div(mul(mul(rho_e.clone(), c_ref.clone()), s_pop.clone()), n0_e.clone());
    let direct_obs = IrObs {
        name: "cases".into(),
        source: "cases".into(),
        columns: vec![
            ObsColumn { name: "time".into(), role: ColumnRole::Time },
            col("cases", ParamKind::Count),
        ],
        scored: "cases".into(),
        emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
        stratum: vec![],
        covers: Some(Covers::Until { offset: 0.0, span: 7.0 }),
        projection: Projection::FlowBindings {
            bindings: vec![ObsFlowBinding { name: "c".into(), flows: vec!["infection".into()] }],
            projected: None,
        },
        projection_state_grad: Default::default(),
        projection_flow_grad: Default::default(),
        likelihood: Likelihood::Poisson(PoissonLikelihood {
            rate: Diffable {
                expr: direct_rate_expr,
                grad: HashMap::from([(
                    "rho".into(),
                    DerivEntry::Grad(div(mul(c_ref.clone(), s_pop.clone()), n0_e.clone())),
                )]),
                proj_grad: None,
                flow_grad: FlowGradMap(HashMap::from([(
                    "c".into(),
                    DerivEntry::Grad(div(mul(rho_e.clone(), s_pop.clone()), n0_e.clone())),
                )])),
            },
        }),
    };
    direct_model.observations = vec![direct_obs];
    let direct_compiled = Arc::new(CompiledModel::new(direct_model).unwrap());
    let direct_params = params_vec(&direct_compiled);
    let est_set: HashSet<&str> = HashSet::from(["beta", "rho"]);
    let err = preflight_gradient_ode(&direct_compiled, &direct_params, &est_set)
        .expect_err("FlowBindings likelihood reading compartment directly must be refused");
    let msg = err.to_string();
    assert!(
        msg.contains("FlowBindings") && msg.contains("rate") && msg.contains("projected"),
        "expected refusal naming FlowBindings, rate, and projected; got: {msg}"
    );

    // 2. Equivalent formulation moving the compartment read into `projected = c * S / N0`
    //    with `rate = rho * projected`: accepted and matches central finite differences.
    let mut proj_model = load_seir_base();
    let proj_expr = div(mul(c_ref.clone(), s_pop.clone()), n0_e.clone());
    let proj_obs = IrObs {
        name: "cases".into(),
        source: "cases".into(),
        columns: vec![
            ObsColumn { name: "time".into(), role: ColumnRole::Time },
            col("cases", ParamKind::Count),
        ],
        scored: "cases".into(),
        emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
        stratum: vec![],
        covers: Some(Covers::Until { offset: 0.0, span: 7.0 }),
        projection: Projection::FlowBindings {
            bindings: vec![ObsFlowBinding { name: "c".into(), flows: vec!["infection".into()] }],
            projected: Some(proj_expr),
        },
        projection_state_grad: CompGradMap(HashMap::from([(
            "S".into(),
            DerivEntry::Grad(div(c_ref, n0_e.clone())),
        )])),
        projection_flow_grad: FlowGradMap(HashMap::from([(
            "c".into(),
            DerivEntry::Grad(div(s_pop, n0_e)),
        )])),
        likelihood: Likelihood::Poisson(PoissonLikelihood {
            rate: Diffable {
                expr: mul(rho_e.clone(), projected()),
                grad: HashMap::from([("rho".into(), DerivEntry::Grad(projected()))]),
                proj_grad: Some(DerivEntry::Grad(rho_e)),
                flow_grad: Default::default(),
            },
        }),
    };
    proj_model.observations = vec![proj_obs];
    let proj_compiled = Arc::new(CompiledModel::new(proj_model).unwrap());
    let params = params_vec(&proj_compiled);
    preflight_gradient_ode(&proj_compiled, &params, &est_set)
        .expect("FlowBindings reading compartment through projected must be accepted");

    let dt = 1.0;
    let obs_times = vec![7.0, 14.0, 21.0, 28.0];
    let k_obs = vec![30.0, 80.0, 200.0, 400.0];
    let aux = vec![vec![]; obs_times.len()];
    let obs_model = bind_one(proj_compiled.clone(), obs_times.clone(), k_obs, aux);
    let est = vec![proj_compiled.param_index["beta"], proj_compiled.param_index["rho"]];
    let names = ["beta", "rho"];
    let (ll, grad) = det_grad(&proj_compiled, &obs_model, &obs_times, dt, dt, &params, &est).unwrap();
    assert!(ll.is_finite());

    let eps = 1e-6;
    for (i, &midx) in est.iter().enumerate() {
        let mut pp = params.clone();
        let mut pm = params.clone();
        pp[midx] += eps;
        pm[midx] -= eps;
        let (llp, _) = det_grad(&proj_compiled, &obs_model, &obs_times, dt, dt, &pp, &est).unwrap();
        let (llm, _) = det_grad(&proj_compiled, &obs_model, &obs_times, dt, dt, &pm, &est).unwrap();
        let fd = (llp - llm) / (2.0 * eps);
        let rel = (grad[i] - fd).abs() / fd.abs().max(1e-8);
        assert!(rel < 1e-5, "∂/∂{} = {} vs FD {} (rel {:.2e})", names[i], grad[i], fd, rel);
        assert!(grad[i].abs() > 1e-3, "∂/∂{} must be nonzero, got {}", names[i], grad[i]);
    }
}

/// Non-finite flow derivatives (such as `d/dc sqrt(c) = 0.5 / sqrt(c)` at
/// zero accumulated flow) must propagate to the ODE gradient rather than being
/// silently dropped to `0.0`, matching the `StreamProjection::Expr` arm.
#[test]
fn flow_bindings_non_finite_sqrt_derivative_at_zero_flow_propagates() {
    use ir::expr::UnOp;
    use ir::observation::PoissonLikelihood;

    let mul = |l: Expr, r: Expr| Expr::bin_op(BinOp::Mul, l, r);
    let add = |l: Expr, r: Expr| Expr::bin_op(BinOp::Add, l, r);
    let div = |l: Expr, r: Expr| Expr::bin_op(BinOp::Div, l, r);
    let c_ref = Expr::obs_flow_ref("c");
    let sqrt_c = Expr::un_op(UnOp::Sqrt, c_ref.clone());
    let dsqrt_dc = div(Expr::const_(0.5), sqrt_c.clone());
    let rho_e = Expr::param("rho");

    for with_projected in [true, false] {
        // Zero initial infecteds -> infection flow c == 0 over the window, so
        // `sqrt(c) = 0` (rate = 1.0, finite loglik) while `d(sqrt(c))/dc = +inf`.
        let mut model = load_seir_base();
        model.initial_conditions = InitialConditions::constants(HashMap::from([
            ("S".to_string(), 10000.0),
            ("E".to_string(), 0.0),
            ("I".to_string(), 0.0),
            ("R".to_string(), 0.0),
        ]));
        let (projection, proj_flow_grad, rate_diff) = if with_projected {
            (
                Projection::FlowBindings {
                    bindings: vec![ObsFlowBinding { name: "c".into(), flows: vec!["infection".into()] }],
                    projected: Some(sqrt_c.clone()),
                },
                FlowGradMap(HashMap::from([("c".into(), DerivEntry::Grad(dsqrt_dc.clone()))])),
                Diffable {
                    expr: add(mul(rho_e.clone(), projected()), Expr::const_(1.0)),
                    grad: HashMap::from([("rho".into(), DerivEntry::Grad(projected()))]),
                    proj_grad: Some(DerivEntry::Grad(rho_e.clone())),
                    flow_grad: Default::default(),
                },
            )
        } else {
            (
                Projection::FlowBindings {
                    bindings: vec![ObsFlowBinding { name: "c".into(), flows: vec!["infection".into()] }],
                    projected: None,
                },
                Default::default(),
                Diffable {
                    expr: add(mul(rho_e.clone(), sqrt_c.clone()), Expr::const_(1.0)),
                    grad: HashMap::from([("rho".into(), DerivEntry::Grad(sqrt_c.clone()))]),
                    proj_grad: None,
                    flow_grad: FlowGradMap(HashMap::from([(
                        "c".into(),
                        DerivEntry::Grad(mul(rho_e.clone(), dsqrt_dc.clone())),
                    )])),
                },
            )
        };
        model.observations = vec![IrObs {
            name: "cases".into(),
            source: "cases".into(),
            columns: vec![
                ObsColumn { name: "time".into(), role: ColumnRole::Time },
                col("cases", ParamKind::Count),
            ],
            scored: "cases".into(),
            emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
            stratum: vec![],
            covers: Some(Covers::Until { offset: 0.0, span: 7.0 }),
            projection,
            projection_state_grad: Default::default(),
            projection_flow_grad: proj_flow_grad,
            likelihood: Likelihood::Poisson(PoissonLikelihood { rate: rate_diff }),
        }];
        let compiled = Arc::new(CompiledModel::new(model).unwrap());
        let params = params_vec(&compiled);
        let obs_times = vec![7.0];
        let obs_model = bind_one(compiled.clone(), obs_times.clone(), vec![2.0], vec![vec![]]);
        let est = vec![compiled.param_index["beta"]];
        let (ll, grad) = det_grad(&compiled, &obs_model, &obs_times, 1.0, 1.0, &params, &est).unwrap();
        assert!(ll.is_finite(), "rate = 1.0 must score finitely, got {ll}");
        assert!(
            !grad[0].is_finite(),
            "with_projected={with_projected}: non-finite d(sqrt(c))/dc at c=0 must propagate, got grad={}",
            grad[0]
        );
    }
}

/// `MultiStreamObsModel::sample` distinguishes an unscheduled stream
/// (`SAMPLE_NOT_SCHEDULED`, NaN) from a scheduled stream whose observation
/// kernel is undefined (`SAMPLE_UNDEFINED`, `-inf`), including on held-out or
/// missing (`NA`) rows.
#[test]
fn sample_streams_distinguishes_not_scheduled_from_undefined() {
    use sim::inference::multi_stream_obs::SAMPLE_UNDEFINED;
    use sim::inference::traits::ObservationModel;
    use sim::inference::ParticleState;
    use sim::rng::StatefulRng;

    // Two streams: stream 0 (unregularized 0/0 FlowBindings) scheduled at t=7
    // with a missing (`NA`) observation and n=10; stream 1 (Poisson) scheduled
    // only at t=14 (so not scheduled at t=7).
    let mut model = load_seir_base();
    let a = Expr::obs_flow_ref("a");
    let b = Expr::obs_flow_ref("b");
    let ratio = Expr::bin_op(BinOp::Div, a.clone(), Expr::bin_op(BinOp::Add, a, b));
    let s0 = IrObs {
        name: "frac".into(),
        source: "frac".into(),
        columns: vec![
            ObsColumn { name: "time".into(), role: ColumnRole::Time },
            col("frac", ParamKind::Count),
            col("n_tested", ParamKind::Count),
        ],
        scored: "frac".into(),
        emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
        stratum: vec![],
        covers: Some(Covers::Until { offset: 0.0, span: 7.0 }),
        projection: Projection::FlowBindings {
            bindings: vec![
                ObsFlowBinding { name: "a".into(), flows: vec!["infection".into()] },
                ObsFlowBinding { name: "b".into(), flows: vec!["recovery".into()] },
            ],
            projected: Some(ratio),
        },
        projection_state_grad: Default::default(),
        projection_flow_grad: Default::default(),
        likelihood: Likelihood::Binomial(BinomialLikelihood {
            n: Expr::obs_column_ref("n_tested"),
            p: Diffable::new(projected()),
        }),
    };
    let s1 = IrObs {
        name: "later".into(),
        source: "later".into(),
        columns: vec![
            ObsColumn { name: "time".into(), role: ColumnRole::Time },
            col("later", ParamKind::Count),
        ],
        scored: "later".into(),
        emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
        stratum: vec![],
        covers: Some(Covers::Until { offset: 0.0, span: 7.0 }),
        projection: Projection::CumulativeFlow("infection".into()),
        projection_state_grad: Default::default(),
        projection_flow_grad: Default::default(),
        likelihood: Likelihood::Poisson(ir::observation::PoissonLikelihood {
            rate: Diffable::new(projected()),
        }),
    };
    model.observations = vec![s0, s1];
    let compiled = Arc::new(CompiledModel::new(model).unwrap());
    let om0 = compiled.model.observations[0].clone();
    let om1 = compiled.model.observations[1].clone();
    let proj0 = StreamProjection::from_ir(&om0.projection, &compiled, &om0.name).unwrap();
    let proj1 = StreamProjection::from_ir(&om1.projection, &compiled, &om1.name).unwrap();
    let (bound, _) = BoundObs::bind(
        0.0,
        vec![
            StreamSpec {
                times: StreamTimes::contiguous_for(&proj0, 0.0, vec![7.0]).unwrap(),
                projection: proj0,
                ir_model: om0,
                observations: vec![None], // Missing (NA) row!
                aux: vec![vec![("n_tested".into(), 10.0)]],
            },
            StreamSpec {
                times: StreamTimes::contiguous_for(&proj1, 0.0, vec![14.0]).unwrap(),
                projection: proj1,
                ir_model: om1,
                observations: dense_cells(vec![5.0]),
                aux: vec![vec![]],
            },
        ],
    )
    .unwrap();
    let obs_model = MultiStreamObsModel::new(bound, compiled.clone()).unwrap();
    let params = params_vec(&compiled);
    let state = ParticleState {
        counts: vec![10000, 0, 0, 0],
        flow_accumulators: vec![0; compiled.model.transitions.len()],
        acc: vec![0; obs_model.n_interval_streams()],
        noise: vec![],
        determ_carry: vec![],
    };
    let mut rng = StatefulRng::new(7);
    // At obs_idx = 0 (t = 7): stream 0 is scheduled (missing row) with 0/0 -> SAMPLE_UNDEFINED (-inf);
    // stream 1 is not scheduled -> SAMPLE_NOT_SCHEDULED (NaN).
    let draws = obs_model.sample(&state, 0, &params, &mut rng);
    assert_eq!(draws[0], SAMPLE_UNDEFINED, "undefined kernel must return SAMPLE_UNDEFINED (-inf), got {}", draws[0]);
    assert!(draws[1].is_nan(), "unscheduled stream must return SAMPLE_NOT_SCHEDULED (NaN), got {}", draws[1]);
}
