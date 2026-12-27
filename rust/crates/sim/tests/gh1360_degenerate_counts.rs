//! The degenerate-operation counters and the strict-mode error agree across
//! the three rate evaluators (gh#1360).
//!
//! A rate operation with no defined value (a division or modulus by zero, a
//! power that is not finite, a square root of a negative, a logarithm of a
//! non-positive, another unary operation that returns NaN) is *degenerate*.
//! Under `EvalSettings::allow_degenerate_rates` each evaluator coerces it to
//! `0.0` and adds one to the matching `sim::eval_stats` counter; the command
//! line prints the counters that moved at the end of a run.
//!
//! The evaluators are the flat bytecode the default propensity path runs
//! (`flat_eval`), the tree walk `eval_resolved`, and the string-keyed
//! `eval_expr` that `EvalSettings::eval_unresolved` routes propensities
//! through. Under the setting the tests hold them to one value and one set of
//! counter increments per degenerate operation.
//!
//! Without the setting nothing is coerced. `eval_expr` stops at the first
//! degenerate operation and returns a `SimError::NumericalCollapse` naming it,
//! counting nothing. The flat bytecode and `eval_resolved` cannot return an
//! error: they give the operation the value NaN, count it, and continue, and
//! the rate guard refuses the rate when the NaN reaches it. `min`, `max`, a
//! comparison and a condition's predicate pass a NaN operand on (gh#1382, the
//! last test in this file), so a degenerate operation anywhere a rate
//! evaluates reaches it. The two of them count alike; their counts differ from
//! `eval_expr`'s by design.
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
    config::{ChainBinomialConfig, GillespieConfig, OdeConfig, SimConfig},
    eval_stats::EvalStats,
    propensity::{eval_expr, eval_propensities, EvalCtx},
    resolved_expr::eval_resolved,
    simulate::Simulate,
    state::{IntState, RealState},
    ChainBinomialSim, CollapseKind, EvalSettings, GillespieSim, OdeSim, SimError,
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
        derived_compartments: vec![],
        reparameterizations: vec![],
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
        noise_processes: vec![],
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
        lets: Vec::new(),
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

/// One degenerate-operation case: a rate; the counters (`div_by_zero`,
/// `pow_nan_inf`, `unop_nan`) one evaluation of it moves under
/// `allow_degenerate_rates`, on every evaluator; the counters one evaluation
/// moves without the setting in the flat bytecode and `eval_resolved`; and the
/// kind the strict error names.
struct Case {
    name: &'static str,
    rate: Expr,
    counts: (u64, u64, u64),
    strict_counts: (u64, u64, u64),
    strict: Option<CollapseKind>,
}

fn cases() -> Vec<Case> {
    let case = |name, rate, counts, strict_counts, strict| Case { name, rate, counts, strict_counts, strict };
    let div = || bin(BinOp::Div, s(), s_minus(1.0));
    vec![
        case("division by zero", div(), (1, 0, 0), (1, 0, 0), Some(CollapseKind::DivByZero)),
        case("modulus by zero", bin(BinOp::Mod, s(), s_minus(1.0)), (1, 0, 0), (1, 0, 0), Some(CollapseKind::ModByZero)),
        case(
            "power that is infinite",
            bin(BinOp::Pow, s_minus(1.0), c(-1.0)),
            (0, 1, 0),
            (0, 1, 0),
            Some(CollapseKind::PowNanInf),
        ),
        case(
            "power that is NaN",
            bin(BinOp::Pow, s_minus(2.0), c(0.5)),
            (0, 1, 0),
            (0, 1, 0),
            Some(CollapseKind::PowNanInf),
        ),
        case("log of zero", un(UnOp::Log, s_minus(1.0)), (0, 0, 1), (0, 0, 1), Some(CollapseKind::LogNonPositive)),
        case("log of a negative", un(UnOp::Log, s_minus(2.0)), (0, 0, 1), (0, 0, 1), Some(CollapseKind::LogNonPositive)),
        case("sqrt of a negative", un(UnOp::Sqrt, s_minus(2.0)), (0, 0, 1), (0, 0, 1), Some(CollapseKind::SqrtNegative)),
        // sin(+inf) is NaN; the overflowing `exp` under it is not degenerate.
        case("unary NaN", un(UnOp::Sin, overflow()), (0, 0, 1), (0, 0, 1), Some(CollapseKind::UnOpNan)),
        // Two degenerate operations in one rate: both are counted; the strict
        // error names the first in evaluation order.
        case(
            "division by zero plus log of zero",
            bin(BinOp::Add, div(), un(UnOp::Log, s_minus(1.0))),
            (1, 0, 1),
            (1, 0, 1),
            Some(CollapseKind::DivByZero),
        ),
        // A degenerate operation feeding a defined one. Under the setting the
        // division is coerced, exp(0) = 1, and only the division is counted.
        // Without it the division's NaN passes through `exp`, whose NaN result
        // the infallible evaluators count as a second operation.
        case("exp of a division by zero", un(UnOp::Exp, div()), (1, 0, 0), (1, 0, 1), Some(CollapseKind::DivByZero)),
        // A degenerate operation under `min`, `max`, a comparison, or as a
        // condition's predicate (gh#1382). Under the setting the division is
        // 0 and the outer operation applies to it. Without it the division's
        // NaN makes the outer operation NaN, so the rate guard refuses the
        // rate; `f64::min`, `f64::max` and a comparison would each return a
        // finite number from a NaN operand.
        case("min of a division by zero", bin(BinOp::Min, div(), c(2.0)), (1, 0, 0), (1, 0, 0), Some(CollapseKind::DivByZero)),
        case("max of a division by zero", bin(BinOp::Max, div(), c(2.0)), (1, 0, 0), (1, 0, 0), Some(CollapseKind::DivByZero)),
        case(
            "comparison of a division by zero",
            bin(BinOp::Lt, div(), c(0.5)),
            (1, 0, 0),
            (1, 0, 0),
            Some(CollapseKind::DivByZero),
        ),
        case(
            "condition on a division by zero",
            cond(div(), c(2.0), c(3.0)),
            (1, 0, 0),
            (1, 0, 0),
            Some(CollapseKind::DivByZero),
        ),
        case(
            "condition on a comparison of a division by zero",
            cond(bin(BinOp::Gt, div(), c(0.5)), c(2.0), c(3.0)),
            (1, 0, 0),
            (1, 0, 0),
            Some(CollapseKind::DivByZero),
        ),
        // The degenerate operation sits on the branch the condition does not
        // take, so it is never evaluated.
        case("untaken branch", cond(s(), c(2.0), div()), (0, 0, 0), (0, 0, 0), None),
        // A defined predicate guarding the division, the way a model avoids
        // it: `S - 1 > 0` is false at `S = 1`, so the else branch is taken.
        case("guarded division", cond(bin(BinOp::Gt, s_minus(1.0), c(0.0)), div(), c(2.0)), (0, 0, 0), (0, 0, 0), None),
        // A rate that is not finite although no operation in it is degenerate.
        // The rate guard coerces it to 0 under the setting, and refuses it
        // otherwise with the kind that names no operation.
        case("overflow", overflow(), (0, 0, 0), (0, 0, 0), Some(CollapseKind::NonFiniteRate)),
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
        obs_flows: None, in_observation: false };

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
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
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

/// Without the setting the flat bytecode (the default propensity path) and
/// `eval_resolved` count every degenerate operation they evaluate, and count
/// alike. `eval_expr` stops at the first one with an error and counts nothing,
/// directly and as the `eval_unresolved` propensity path. The refusal of a
/// rate on the default path, which evaluates it once more through `eval_expr`
/// to name the operation, adds nothing to the count.
#[test]
fn without_the_setting_the_infallible_evaluators_count_and_eval_expr_does_not() {
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    for Case { name, rate, strict_counts, .. } in cases() {
        let ir = model(std::slice::from_ref(&rate), vec![]);
        let m = compiled(&ir, STRICT);
        let int_s = IntState::from_vec(vec![1]);
        let real_s = RealState::new(0);
        let ctx = EvalCtx {
            model: &m, int_s: &int_s, real_s: &real_s, params: &[], t: 0.0, dt: 1.0,
            projected: None, aux: None, int_float_override: None, per_eval: None,
        obs_flows: None, in_observation: false };

        let (_, n_flat) = counting(|| propensities(&m));
        let (_, n_resolved) = counting(|| eval_resolved(&m.resolved.rates[0], &ctx));
        assert_eq!(ops(&n_resolved), strict_counts, "[{name}] eval_resolved counters");
        assert_eq!(ops(&n_flat), strict_counts, "[{name}] flat (default path) counters");

        let (_, n_expr) = counting(|| eval_expr(&rate, &ctx));
        assert_eq!(n_expr.total(), 0, "[{name}] eval_expr: {n_expr:?}");
        let (_, n_unresolved) = counting(|| propensities(&compiled(&ir, STRICT_UNRESOLVED)));
        assert_eq!(n_unresolved.total(), 0, "[{name}] eval_unresolved path: {n_unresolved:?}");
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

/// A degenerate operation in a table index (gh#1382). `NaN as i64` is 0, an
/// in-range row, so the strict NaN of the division would select row 0 and
/// give a finite rate; the lookup instead gives NaN and both propensity paths
/// refuse the rate at the division. Under the setting the index is 0 on every
/// path and the rate is row 0.
#[test]
fn a_degenerate_operation_in_a_table_index_is_refused_without_the_setting() {
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use ir::{
        expr::{TableLookupExpr, TableLookupWrap},
        parameter::ParamKind,
        table::{OobPolicy, Table, TableValues},
    };
    let lookup = Expr::TableLookup(TableLookupWrap {
        table_lookup: TableLookupExpr { table: "rows".into(), indices: vec![bin(BinOp::Div, s(), s_minus(1.0))] },
    });
    let mut ir = model(&[lookup], vec![]);
    ir.tables.push(Table {
        name: "rows".into(),
        axes: vec![],
        kind: ParamKind::Real,
        values: TableValues::Scalars(vec![c(2.0), c(3.0)]),
        out_of_bounds: OobPolicy::Error,
    });
    for (path, settings) in [("default", STRICT), ("eval_unresolved", STRICT_UNRESOLVED)] {
        let got = propensities(&compiled(&ir, settings));
        assert!(
            matches!(got, Err(SimError::NumericalCollapse { kind: CollapseKind::DivByZero, .. })),
            "[{path}] the strict path refuses the rate at the division, got {got:?}",
        );
    }
    for (path, settings) in [("default", ALLOW), ("eval_unresolved", ALLOW_UNRESOLVED)] {
        let (p, moved) = counting(|| propensities(&compiled(&ir, settings)).expect("coerced"));
        assert_eq!(p, vec![2.0], "[{path}] the coerced index selects row 0");
        assert_eq!(ops(&moved), (1, 0, 0), "[{path}] the division is counted once");
    }
}

/// A NaN that no degenerate operation produced: `exp(1000 * S) - exp(1000 * S)`
/// is `inf - inf`. No per-operation check fires, so `eval_expr` returns it as
/// a value too, and under `min`, as a condition's predicate and as a table
/// index it must stay NaN there as well, or the string-keyed path would give a
/// number where the default path gives NaN (gh#1382). Both paths then refuse
/// the rate as `NonFiniteRate` without the setting, and the guard coerces it
/// to 0 under it, with no counter moving.
#[test]
fn a_nan_from_arithmetic_that_is_not_degenerate_gives_the_same_outcome_on_both_paths() {
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    use ir::{
        expr::{TableLookupExpr, TableLookupWrap},
        parameter::ParamKind,
        table::{OobPolicy, Table, TableValues},
    };
    let nan = || bin(BinOp::Sub, overflow(), overflow());
    let rates = [
        ("min", bin(BinOp::Min, nan(), c(1.0))),
        ("condition", cond(nan(), c(2.0), c(3.0))),
        (
            "table index",
            Expr::TableLookup(TableLookupWrap {
                table_lookup: TableLookupExpr { table: "rows".into(), indices: vec![nan()] },
            }),
        ),
    ];
    let mut wrong = Vec::new();
    for (name, rate) in rates {
        let mut ir = model(std::slice::from_ref(&rate), vec![]);
        ir.tables.push(Table {
            name: "rows".into(),
            axes: vec![],
            kind: ParamKind::Real,
            values: TableValues::Scalars(vec![c(2.0), c(3.0)]),
            out_of_bounds: OobPolicy::Error,
        });
        for (path, settings) in [("default", STRICT), ("eval_unresolved", STRICT_UNRESOLVED)] {
            let got = propensities(&compiled(&ir, settings));
            if !matches!(got, Err(SimError::NumericalCollapse { kind: CollapseKind::NonFiniteRate, .. })) {
                wrong.push(format!("[{name}, {path}, allow = false] want NonFiniteRate, got {got:?}"));
            }
        }
        for (path, settings) in [("default", ALLOW), ("eval_unresolved", ALLOW_UNRESOLVED)] {
            let (p, moved) = counting(|| propensities(&compiled(&ir, settings)));
            if p.as_ref().ok() != Some(&vec![0.0]) || ops(&moved) != (0, 0, 0) {
                wrong.push(format!("[{name}, {path}, allow = true] want Ok([0.0]) uncounted, got {p:?}, {moved:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "paths with the wrong outcome:\n{}", wrong.join("\n"));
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

    // Without the setting both paths stop at the division by zero. The default
    // path has counted the divisions it evaluated before the guard refused the
    // rate; `eval_expr` returned the error and counted nothing.
    for (settings, counts) in [(STRICT, true), (STRICT_UNRESOLVED, false)] {
        let (result, moved) = run(settings);
        assert!(
            matches!(result, Err(SimError::NumericalCollapse { kind: CollapseKind::DivByZero, .. })),
            "the strict run stops at the division by zero, got {result:?}",
        );
        assert_eq!(moved.div_by_zero > 0, counts, "eval_unresolved = {}: {moved:?}", settings.eval_unresolved);
        assert_eq!(moved.total(), moved.div_by_zero, "no other counter moves: {moved:?}");
    }
}

/// The issue's reproduction (gh#1382): a division by zero inside `min`, `max`,
/// a comparison or a condition's predicate stops a strict run on
/// chain-binomial, Gillespie and the ODE backend, on the default and the
/// string-keyed path, with the error that names the division. Under the
/// setting every such run completes. A condition whose predicate is defined
/// still guards the division: that run completes without the setting.
///
/// Each rate is `beta * S * f(I / R)` with `R = 0`, written on the first
/// transition of the gh#1360 fixture: `S` is `S_p0` (990), `I` is `I_p0` (10)
/// and the empty denominator `R` is `I_p2` (0).
#[test]
fn an_undefined_value_under_min_max_or_a_condition_stops_a_strict_run() {
    let _guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let pop = |name: &str| Expr::Pop(PopExpr { pop: name.into() });
    let ratio = || bin(BinOp::Div, pop("I_p0"), pop("I_p2"));
    let rate = |f: Expr| {
        bin(BinOp::Mul, bin(BinOp::Mul, Expr::Param(ir::expr::ParamExpr { param: "beta".into() }), pop("S_p0")), f)
    };
    let undefined = [
        ("min", bin(BinOp::Min, ratio(), c(1.0))),
        ("max", bin(BinOp::Max, ratio(), c(0.0))),
        ("condition", cond(ratio(), c(1.0), c(0.5))),
        ("condition on a comparison", cond(bin(BinOp::Lt, ratio(), c(0.5)), c(0.5), c(1.0))),
    ];
    let guarded = cond(bin(BinOp::Gt, pop("I_p2"), c(0.0)), ratio(), c(0.0));

    let mut base = ir::from_str(include_str!("fixtures/fold_empty_patch_coupled_unfolded.ir.json"))
        .expect("the fixture parses");
    base.transitions.truncate(1);
    let (t_start, t_end) = (base.simulation.t_start, base.simulation.t_end);
    let backends: Vec<(&str, Box<dyn Simulate>, SimConfig)> = vec![
        (
            "chain_binomial",
            Box::new(ChainBinomialSim),
            SimConfig::ChainBinomial(ChainBinomialConfig {
                t_start,
                t_end,
                dt: 1.0,
                binomial: sim::rng::BinomialAlgorithm::Btpe,
            }),
        ),
        ("gillespie", Box::new(GillespieSim), SimConfig::Gillespie(GillespieConfig { t_start, t_end, output_dt: None })),
        ("ode", Box::new(OdeSim), SimConfig::Ode(OdeConfig { t_start, t_end, dt: 0.1 })),
    ];
    let run = |f: &Expr, settings: EvalSettings, sim: &dyn Simulate, config: &SimConfig| {
        let mut ir = base.clone();
        ir.transitions[0].rate = rate(f.clone());
        let m = compiled(&ir, settings);
        sim.run(&m, &m.default_params, 1, config).map(|_| ())
    };
    // Every (backend, rate, setting) whose outcome is wrong, so a failure
    // reports all of them.
    let mut wrong = Vec::new();
    for (backend, sim, config) in &backends {
        let cases = undefined.iter().map(|(name, f)| (*name, f, false)).chain([("guarded", &guarded, true)]);
        for (name, f, defined) in cases {
            for settings in [STRICT, STRICT_UNRESOLVED, ALLOW, ALLOW_UNRESOLVED] {
                let result = run(f, settings, sim.as_ref(), config);
                let right = if defined || settings.allow_degenerate_rates {
                    result.is_ok()
                } else {
                    matches!(result, Err(SimError::NumericalCollapse { kind: CollapseKind::DivByZero, .. }))
                };
                if !right {
                    wrong.push(format!(
                        "[{backend}, {name}, allow = {}, eval_unresolved = {}] got {result:?}",
                        settings.allow_degenerate_rates, settings.eval_unresolved,
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "runs with the wrong outcome:\n{}", wrong.join("\n"));
}
