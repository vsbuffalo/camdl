//! The degenerate-operation counters and the strict-mode error agree across
//! the three rate evaluators (gh#1360).
//!
//! A rate operation with no defined value (a division or modulus by zero, a
//! power that is not finite, a square root of a negative, a logarithm of a
//! non-positive, another unary operation that returns NaN) is *degenerate*.
//! Under `EvalSettings::allow_degenerate_rates` each evaluator coerces it to
//! `0.0` and adds one to the matching `sim::eval_stats` counter; the command
//! line prints the counters that moved at the end of a run. Without the
//! setting nothing is coerced, so no counter moves and the run stops with a
//! `SimError::NumericalCollapse` naming the operation.
//!
//! The evaluators are the flat bytecode the default propensity path runs
//! (`flat_eval`), the tree walk `eval_resolved`, and the string-keyed
//! `eval_expr` that `EvalSettings::eval_unresolved` routes propensities
//! through. Each test here holds them to one value, one set of counter
//! increments and one error kind per degenerate operation.
//!
//! The counters are process-global, so every test takes [`COUNTERS`] for its
//! whole body and reads increments as a difference.

use std::collections::HashMap;
use std::sync::Mutex;

use ir::{
    expr::{
        BinOp, BinOpExpr, BinOpWrap, BindingRefWrap, CondExpr, CondWrap, ConstExpr, Expr, PopExpr,
        UnOp, UnOpExpr, UnOpWrap,
    },
    model::{Binding, Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule, SimulationConfig},
    transition::{StoichiometryEntry, Transition},
    Model,
};
use sim::{
    compiled_model::CompiledModel,
    config::{ChainBinomialConfig, SimConfig},
    eval_stats::EvalStats,
    propensity::{eval_expr, eval_propensities, EvalCtx},
    resolved_expr::eval_resolved,
    simulate::Simulate,
    state::{IntState, RealState},
    ChainBinomialSim, CollapseKind, EvalSettings, SimError,
};

static COUNTERS: Mutex<()> = Mutex::new(());

const ALLOW: EvalSettings =
    EvalSettings { allow_degenerate_rates: true, eval_unresolved: false, no_binding_cache: false };
const ALLOW_UNRESOLVED: EvalSettings =
    EvalSettings { allow_degenerate_rates: true, eval_unresolved: true, no_binding_cache: false };
const STRICT: EvalSettings =
    EvalSettings { allow_degenerate_rates: false, eval_unresolved: false, no_binding_cache: false };
const STRICT_UNRESOLVED: EvalSettings =
    EvalSettings { allow_degenerate_rates: false, eval_unresolved: true, no_binding_cache: false };

/// Run `f` and return its result with the counters that moved during it.
fn counting<T>(f: impl FnOnce() -> T) -> (T, EvalStats) {
    let before = EvalStats::snapshot();
    let out = f();
    (out, EvalStats::snapshot().diff_since(&before))
}

/// The three degenerate-operation counters, in the order
/// (`div_by_zero`, `pow_nan_inf`, `unop_nan`).
fn ops(s: &EvalStats) -> (u64, u64, u64) {
    (s.div_by_zero, s.pow_nan_inf, s.unop_nan)
}

// ── expression builders ─────────────────────────────────────────────────────

fn c(value: f64) -> Expr {
    Expr::Const(ConstExpr { value })
}
fn s() -> Expr {
    Expr::Pop(PopExpr { pop: "S".into() })
}
fn bin(op: BinOp, left: Expr, right: Expr) -> Expr {
    Expr::BinOp(BinOpWrap { bin_op: BinOpExpr { op, left: Box::new(left), right: Box::new(right) } })
}
fn un(op: UnOp, arg: Expr) -> Expr {
    Expr::UnOp(UnOpWrap { un_op: UnOpExpr { op, arg: Box::new(arg) } })
}
fn cond(pred: Expr, then: Expr, else_: Expr) -> Expr {
    Expr::Cond(CondWrap { cond: CondExpr { pred: Box::new(pred), then: Box::new(then), else_: Box::new(else_) } })
}
/// `S - k`: with `S = 1`, zero for `k = 1` and negative for `k = 2`. It reads
/// the state, so no compile-time pass can evaluate the operation it feeds.
fn s_minus(k: f64) -> Expr {
    bin(BinOp::Sub, s(), c(k))
}
/// `exp(1000 * S)`: `+inf` at `S = 1`, by overflow. No operation in it is
/// degenerate.
fn overflow() -> Expr {
    un(UnOp::Exp, bin(BinOp::Mul, c(1000.0), s()))
}

/// A model of one compartment `S` whose transitions leave it at `rates`, with
/// the given `bindings`.
fn model(rates: &[Expr], bindings: Vec<Binding>) -> Model {
    Model {
        constants: vec![],
        ic_grad: Default::default(),
        name: "gh1360".into(),
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None,
        origin: None,
        origin_rata_die: None,
        compartments: vec![Compartment { name: "S".into(), kind: CompartmentKind::Integer }],
        transitions: rates
            .iter()
            .enumerate()
            .map(|(i, rate)| Transition {
                rate_state_grad: Default::default(),
                name: format!("leave_{i}"),
                stoichiometry: vec![StoichiometryEntry("S".into(), -1)],
                rate: rate.clone(),
                metadata: None,
                draw_method: Default::default(),
                rate_grad: HashMap::new(),
                lineage: None,
            })
            .collect(),
        ode_equations: vec![],
        time_functions: vec![],
        tables: vec![],
        interventions: vec![],
        observations: vec![],
        bindings,
        per_eval_bindings: vec![],
        parameters: vec![],
        initial_conditions: InitialConditions::default(),
        output: OutputConfig { times: OutputSchedule::AtTimes(vec![0.0]), trajectory: true, observations: false },
        simulation: SimulationConfig {
            t_start: 0.0,
            t_end: 1.0,
            dt: None,
            rng_seed: Some(42),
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
    }
}

fn compiled(m: &Model, eval: EvalSettings) -> CompiledModel {
    CompiledModel::new(m.clone()).expect("the model compiles").with_eval_settings(eval)
}

/// The propensity vector of `m` at `S = 1`, `t = 0`, on the path `m`'s
/// settings name.
fn propensities(m: &CompiledModel) -> Result<Vec<f64>, SimError> {
    let int_s = IntState::from_vec(vec![1]);
    let real_s = RealState::new(0);
    let mut out = Vec::new();
    eval_propensities(m, &int_s, &real_s, &[], 0.0, 1.0, None, &mut out).map(|()| out)
}

/// One degenerate-operation case: a rate, the counters one evaluation of it
/// moves under `allow_degenerate_rates` (`div_by_zero`, `pow_nan_inf`,
/// `unop_nan`), and the kind the strict error names.
struct Case {
    name: &'static str,
    rate: Expr,
    counts: (u64, u64, u64),
    strict: Option<CollapseKind>,
}

fn cases() -> Vec<Case> {
    let case = |name, rate, counts, strict| Case { name, rate, counts, strict };
    vec![
        case("division by zero", bin(BinOp::Div, s(), s_minus(1.0)), (1, 0, 0), Some(CollapseKind::DivByZero)),
        case("modulus by zero", bin(BinOp::Mod, s(), s_minus(1.0)), (1, 0, 0), Some(CollapseKind::ModByZero)),
        case("power that is infinite", bin(BinOp::Pow, s_minus(1.0), c(-1.0)), (0, 1, 0), Some(CollapseKind::PowNanInf)),
        case("power that is NaN", bin(BinOp::Pow, s_minus(2.0), c(0.5)), (0, 1, 0), Some(CollapseKind::PowNanInf)),
        case("log of zero", un(UnOp::Log, s_minus(1.0)), (0, 0, 1), Some(CollapseKind::LogNonPositive)),
        case("log of a negative", un(UnOp::Log, s_minus(2.0)), (0, 0, 1), Some(CollapseKind::LogNonPositive)),
        case("sqrt of a negative", un(UnOp::Sqrt, s_minus(2.0)), (0, 0, 1), Some(CollapseKind::SqrtNegative)),
        // sin(+inf) is NaN; the overflowing `exp` under it is not degenerate.
        case("unary NaN", un(UnOp::Sin, overflow()), (0, 0, 1), Some(CollapseKind::UnOpNan)),
        // Two degenerate operations in one rate: both are coerced and counted;
        // the strict error names the first in evaluation order.
        case(
            "division by zero plus log of zero",
            bin(BinOp::Add, bin(BinOp::Div, s(), s_minus(1.0)), un(UnOp::Log, s_minus(1.0))),
            (1, 0, 1),
            Some(CollapseKind::DivByZero),
        ),
        // A degenerate operation feeding a defined one: exp(0) = 1 once the
        // division is coerced, and only the division is counted.
        case(
            "exp of a division by zero",
            un(UnOp::Exp, bin(BinOp::Div, s(), s_minus(1.0))),
            (1, 0, 0),
            Some(CollapseKind::DivByZero),
        ),
        // The degenerate operation sits on the branch the condition does not
        // take, so it is never evaluated.
        case("untaken branch", cond(s(), c(2.0), bin(BinOp::Div, s(), s_minus(1.0))), (0, 0, 0), None),
        // A rate that is not finite although no operation in it is degenerate.
        // The rate guard coerces it to 0 under the setting, and refuses it
        // otherwise with the kind that names no operation.
        case("overflow", overflow(), (0, 0, 0), Some(CollapseKind::NonFiniteRate)),
    ]
}

/// The differential check: for each degenerate operation, the flat evaluator
/// (the default propensity path), `eval_resolved` and `eval_expr` (directly,
/// and as the `eval_unresolved` propensity path) return the same value and
/// move the same counters.
#[test]
fn every_evaluator_coerces_and_counts_each_degenerate_operation_alike() {
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    for Case { name, rate, counts, .. } in cases() {
        let ir = model(std::slice::from_ref(&rate), vec![]);
        let flat = compiled(&ir, ALLOW);
        let unresolved = compiled(&ir, ALLOW_UNRESOLVED);
        let int_s = IntState::from_vec(vec![1]);
        let real_s = RealState::new(0);
        let ctx = EvalCtx {
            model: &flat, int_s: &int_s, real_s: &real_s, params: &[], t: 0.0, dt: 1.0,
            projected: None, aux: None, int_float_override: None, per_eval: None,
        };

        let (p_flat, n_flat) = counting(|| propensities(&flat).expect("coerced"));
        let (p_unresolved, n_unresolved) = counting(|| propensities(&unresolved).expect("coerced"));
        let (v_resolved, n_resolved) = counting(|| eval_resolved(&flat.resolved.rates[0], &ctx));
        let (v_expr, n_expr) = counting(|| eval_expr(&rate, &ctx).expect("coerced"));

        assert_eq!(ops(&n_expr), counts, "[{name}] eval_expr counters");
        assert_eq!(ops(&n_resolved), counts, "[{name}] eval_resolved counters");
        assert_eq!(ops(&n_flat), counts, "[{name}] flat (default path) counters");
        assert_eq!(ops(&n_unresolved), counts, "[{name}] eval_unresolved path counters");

        assert_eq!(p_flat[0].to_bits(), p_unresolved[0].to_bits(), "[{name}] the two propensity paths");
        // The propensity paths apply the rate guard, which coerces a
        // non-finite rate; the bare evaluators return the rate itself.
        assert_eq!(v_resolved.to_bits(), v_expr.to_bits(), "[{name}] eval_resolved vs eval_expr");
        if v_expr.is_finite() {
            assert_eq!(p_flat[0].to_bits(), v_expr.to_bits(), "[{name}] flat vs eval_expr");
        } else {
            assert_eq!(p_flat[0], 0.0, "[{name}] the guard coerces a non-finite rate to 0");
        }
    }
}

/// Without the setting both propensity paths refuse the rate with the kind of
/// the operation that collapsed (the first in evaluation order), not with a
/// division by zero whatever the operation was.
#[test]
fn the_strict_error_names_the_operation_that_collapsed() {
    for Case { name, rate, strict, .. } in cases() {
        let ir = model(std::slice::from_ref(&rate), vec![]);
        for (path, settings) in [("default", STRICT), ("eval_unresolved", STRICT_UNRESOLVED)] {
            match (strict, propensities(&compiled(&ir, settings))) {
                (None, Ok(p)) => assert_eq!(p, vec![2.0], "[{name}, {path}]"),
                (Some(want), Err(SimError::NumericalCollapse { kind, .. })) => {
                    assert_eq!(kind, want, "[{name}, {path}] the kind the strict error names");
                }
                (want, got) => panic!("[{name}, {path}] expected {want:?}, got {got:?}"),
            }
        }
    }
}

/// Without the setting nothing is coerced, so no counter moves, on either
/// propensity path or in a bare evaluator: the error reports the operation.
#[test]
fn a_refused_operation_is_not_counted() {
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    for Case { name, rate, .. } in cases() {
        let ir = model(std::slice::from_ref(&rate), vec![]);
        for (path, settings) in [("default", STRICT), ("eval_unresolved", STRICT_UNRESOLVED)] {
            let m = compiled(&ir, settings);
            let (_, moved) = counting(|| propensities(&m));
            assert_eq!(moved.total(), 0, "[{name}, {path}] propensity path: {moved:?}");
        }
        let m = compiled(&ir, STRICT);
        let int_s = IntState::from_vec(vec![1]);
        let real_s = RealState::new(0);
        let ctx = EvalCtx {
            model: &m, int_s: &int_s, real_s: &real_s, params: &[], t: 0.0, dt: 1.0,
            projected: None, aux: None, int_float_override: None, per_eval: None,
        };
        let (_, moved) = counting(|| eval_resolved(&m.resolved.rates[0], &ctx));
        assert_eq!(moved.total(), 0, "[{name}] eval_resolved: {moved:?}");
        let (_, moved) = counting(|| eval_expr(&rate, &ctx));
        assert_eq!(moved.total(), 0, "[{name}] eval_expr: {moved:?}");
    }
}

/// A counter counts evaluations that were coerced, so the paths agree where
/// they evaluate an operation the same number of times. They do not for an
/// operation inside a binding that more than one rate reads: the default path
/// evaluates the binding once per propensity vector and reuses the value, and
/// the string-keyed path evaluates it at each reference, as the default path
/// does with the binding cache off (`EvalSettings::no_binding_cache`). Two
/// rates read the binding here, so the counts are 1, 2 and 2; the values agree.
#[test]
fn a_degenerate_operation_in_a_shared_binding_is_counted_once_per_evaluation() {
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let shared = Binding { name: "b0".into(), expr: bin(BinOp::Div, s(), s_minus(1.0)) };
    let read = || Expr::BindingRef(BindingRefWrap { binding_ref: "b0".into() });
    let ir = model(&[bin(BinOp::Add, read(), c(1.0)), bin(BinOp::Add, read(), c(2.0))], vec![shared]);
    let uncached = EvalSettings { no_binding_cache: true, ..ALLOW };
    for (path, settings, evaluations) in
        [("default", ALLOW, 1), ("no_binding_cache", uncached, 2), ("eval_unresolved", ALLOW_UNRESOLVED, 2)]
    {
        let (p, moved) = counting(|| propensities(&compiled(&ir, settings)).expect("coerced"));
        assert_eq!(p, vec![1.0, 2.0], "[{path}] the coerced binding is 0 in both rates");
        assert_eq!(ops(&moved), (evaluations, 0, 0), "[{path}] one count per evaluation of the binding");
    }
}

/// The issue's reproduction: a committed spatial fixture whose coupling term
/// divides by an empty patch's population, run on chain-binomial. Under the
/// setting the default path and the string-keyed path report the same,
/// non-zero, number of divisions by zero and simulate the same trajectory.
#[test]
fn a_full_run_counts_the_same_on_the_default_and_the_string_keyed_path() {
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let ir = ir::from_str(include_str!("fixtures/fold_empty_patch_coupled_unfolded.ir.json"))
        .expect("the fixture parses");
    let run = |settings: EvalSettings| {
        let m = compiled(&ir, settings);
        let config = SimConfig::ChainBinomial(ChainBinomialConfig {
            t_start: m.model.simulation.t_start,
            t_end: m.model.simulation.t_end,
            dt: 1.0,
            binomial: sim::rng::BinomialAlgorithm::Btpe,
        });
        let (traj, moved) = counting(|| ChainBinomialSim.run(&m, &m.default_params, 1, &config));
        let snapshots = traj.map(|t| {
            t.snapshots.iter().map(|s| (s.t.to_bits(), s.int_state.counts.clone())).collect::<Vec<_>>()
        });
        (snapshots, moved)
    };

    let (default, n_default) = run(ALLOW);
    let (unresolved, n_unresolved) = run(ALLOW_UNRESOLVED);
    assert!(n_unresolved.div_by_zero > 0, "the fixture divides by zero: {n_unresolved:?}");
    assert_eq!(n_default, n_unresolved, "default path vs eval_unresolved");
    assert_eq!(default.expect("the run succeeds"), unresolved.expect("the run succeeds"));

    for settings in [STRICT, STRICT_UNRESOLVED] {
        let (result, moved) = run(settings);
        assert!(
            matches!(result, Err(SimError::NumericalCollapse { kind: CollapseKind::DivByZero, .. })),
            "the strict run stops at the division by zero, got {result:?}",
        );
        assert_eq!(moved.total(), 0, "a refused operation is not counted: {moved:?}");
    }
}
