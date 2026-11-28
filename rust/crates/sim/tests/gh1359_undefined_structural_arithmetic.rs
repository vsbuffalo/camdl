//! gh#1359 — a structural forcing value written as arithmetic with no defined
//! result is refused when the model is built.
//!
//! A structural value is one a forcing fixes at construction: a `piecewise`
//! breakpoint or value, an `interpolated` knot, a `periodic_spline` period, a
//! `bspline` window bound or breakpoint. `CompiledModel::new` evaluates each
//! once. A division or modulus by zero, a power that is not finite, the square
//! root of a negative number, the logarithm of a non-positive number and an
//! `exp` that overflows used to evaluate to `0.0` there, so a rate multiplying
//! the forcing was zero with no diagnostic. The rate evaluator
//! (`propensity::eval_expr`) refuses the same arithmetic with
//! `SimError::NumericalCollapse`. A sum, product or quotient that overflows was
//! kept as an infinity, which is refused here as well.
//!
//! Each test builds a one-compartment model holding one forcing `f` and asserts
//! that `CompiledModel::new` returns a `Validation` error naming the forcing,
//! which of its values is at fault, and the operation.

use ir::{
    expr::{BinOp, Expr, UnOp},
    model::{Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule, SimulationConfig},
    parameter::{ParamValue, Parameter},
    time_func::{
        BSpline, BSplineKnots, Fourier, InterpMethod, Interpolated, PeriodicSpline, Piecewise,
        SplineCoefs, SplineLink, TimeFuncKind, TimeFunction,
    },
    Model,
};
use sim::compiled_model::{CompiledModel, EvalSettings};
use sim::error::SimError;

/// One compartment, one forcing `f`, one fixed parameter `v` (= 1).
fn model_with(kind: TimeFuncKind) -> Model {
    Model {
        ic_grad: Default::default(),
        name: "gh1359".into(),
        version: "0.3".into(),
        time_unit: "days".into(),
        description: None,
        origin: None,
        origin_rata_die: None,
        compartments: vec![Compartment { name: "S".into(), kind: CompartmentKind::Integer }],
        transitions: vec![],
        ode_equations: vec![],
        time_functions: vec![TimeFunction { name: "f".into(), kind, dim: (0, 0), lag: None, data_source: None }],
        tables: vec![],
        interventions: vec![],
        observations: vec![],
        bindings: vec![],
        per_eval_bindings: vec![],
        constants: vec![],
        parameters: vec![Parameter {
            name: "v".into(),
            value: ParamValue::Fixed { value: 1.0 },
            param_kind: None,
            param_dim: None,
        }],
        initial_conditions: InitialConditions::default(),
        output: OutputConfig {
            times: OutputSchedule::AtTimes(vec![0.0]),
            trajectory: true,
            observations: false,
        },
        simulation: SimulationConfig {
            t_start: 0.0,
            t_end: 1.0,
            dt: None,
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
    }
}

fn c(v: f64) -> Expr {
    Expr::const_(v)
}

/// `piecewise { breakpoints = [60], values = [first, 0.3] }`.
fn piecewise_with_first_value(first: Expr) -> TimeFuncKind {
    TimeFuncKind::Piecewise(Piecewise { breakpoints: vec![c(60.0)], values: vec![first, c(0.3)] })
}

/// The `Validation` message `CompiledModel::new` refuses `kind` with.
fn refusal(kind: TimeFuncKind) -> String {
    match CompiledModel::new(model_with(kind)) {
        Err(SimError::Validation(msg)) => msg,
        Err(other) => panic!("expected a Validation refusal, got {other:?}"),
        Ok(compiled) => panic!(
            "the model must not build; its forcing compiled to {:?}",
            compiled.time_func_cache[0].kind
        ),
    }
}

/// Asserts the refusal of a piecewise forcing whose first value is `value`
/// names the forcing, the value's role, and `operation`.
fn assert_piecewise_value_refused(value: Expr, operation: &str) {
    let msg = refusal(piecewise_with_first_value(value));
    assert!(msg.contains("forcing 'f'"), "must name the forcing: {msg}");
    assert!(msg.contains("piecewise value"), "must name which value: {msg}");
    assert!(msg.contains(operation), "must name the operation ({operation}): {msg}");
}

// ── one test per undefined operation ────────────────────────────────────────

#[test]
fn division_by_zero_is_refused() {
    assert_piecewise_value_refused(Expr::bin_op(BinOp::Div, c(1.0), c(0.0)), "division by zero");
}

#[test]
fn modulus_by_zero_is_refused() {
    assert_piecewise_value_refused(Expr::bin_op(BinOp::Mod, c(5.0), c(0.0)), "modulus by zero");
}

/// `(-8)^0.5` is NaN.
#[test]
fn power_with_a_nan_result_is_refused() {
    assert_piecewise_value_refused(
        Expr::bin_op(BinOp::Pow, c(-8.0), c(0.5)),
        "power whose result is not finite",
    );
}

/// `0^(-1)` is `+inf`.
#[test]
fn power_with_an_infinite_result_is_refused() {
    assert_piecewise_value_refused(
        Expr::bin_op(BinOp::Pow, c(0.0), c(-1.0)),
        "power whose result is not finite",
    );
}

#[test]
fn sqrt_of_a_negative_is_refused() {
    assert_piecewise_value_refused(Expr::un_op(UnOp::Sqrt, c(-4.0)), "square root of a negative number");
}

#[test]
fn log_of_zero_is_refused() {
    assert_piecewise_value_refused(
        Expr::un_op(UnOp::Log, c(0.0)),
        "logarithm of a number that is not positive",
    );
}

#[test]
fn log_of_a_negative_is_refused() {
    assert_piecewise_value_refused(
        Expr::un_op(UnOp::Log, c(-2.0)),
        "logarithm of a number that is not positive",
    );
}

/// `exp(1000)` overflows to `+inf`, which the evaluator used to replace with
/// `0.0`.
#[test]
fn function_that_overflows_is_refused() {
    assert_piecewise_value_refused(Expr::un_op(UnOp::Exp, c(1000.0)), "result too large for a number");
}

/// `1e308 * 10` overflows to `+inf`. The evaluator used to return the infinity,
/// and a rate multiplying the forcing was then not finite: a numerical collapse
/// when the model ran, and a rate of `0` under `allow_degenerate_rates`.
#[test]
fn product_that_overflows_is_refused() {
    assert_piecewise_value_refused(
        Expr::bin_op(BinOp::Mul, c(1e308), c(10.0)),
        "result too large for a number",
    );
}

/// `1e308 / 1e-10` overflows with a divisor that is not zero.
#[test]
fn quotient_that_overflows_is_refused() {
    assert_piecewise_value_refused(
        Expr::bin_op(BinOp::Div, c(1e308), c(1e-10)),
        "result too large for a number",
    );
}

/// The undefined operation is found wherever it sits in the value: `0.5 + 1/0`
/// evaluated to `0.5` before.
#[test]
fn an_undefined_operation_nested_in_a_value_is_refused() {
    let nested = Expr::bin_op(BinOp::Add, c(0.5), Expr::bin_op(BinOp::Div, c(1.0), c(0.0)));
    assert_piecewise_value_refused(nested, "division by zero");
}

// ── the control: defined arithmetic still builds ────────────────────────────

#[test]
fn defined_arithmetic_in_a_structural_value_still_builds() {
    let value = Expr::bin_op(
        BinOp::Add,
        Expr::bin_op(BinOp::Div, c(1.0), c(4.0)),
        Expr::un_op(UnOp::Sqrt, Expr::bin_op(BinOp::Pow, c(2.0), c(2.0))),
    );
    let compiled = CompiledModel::new(model_with(piecewise_with_first_value(value)))
        .expect("1/4 + sqrt(2^2) is defined");
    match &compiled.time_func_cache[0].kind {
        sim::compiled_model::CompiledTimeFuncKind::Piecewise { values, .. } => {
            assert_eq!(values, &[2.25, 0.3]);
        }
        other => panic!("expected a piecewise forcing, got {other:?}"),
    }
}

// ── every structural site names itself ──────────────────────────────────────

fn one_over_zero() -> Expr {
    Expr::bin_op(BinOp::Div, c(1.0), c(0.0))
}

fn assert_site_refused(kind: TimeFuncKind, what: &str) {
    let msg = refusal(kind);
    assert!(msg.contains("forcing 'f'"), "must name the forcing: {msg}");
    assert!(msg.contains(what), "must name the value ({what}): {msg}");
    assert!(msg.contains("division by zero"), "must name the operation: {msg}");
}

#[test]
fn piecewise_breakpoint_is_refused() {
    assert_site_refused(
        TimeFuncKind::Piecewise(Piecewise { breakpoints: vec![one_over_zero()], values: vec![c(1.0), c(0.3)] }),
        "piecewise breakpoint",
    );
}

#[test]
fn interpolation_knot_time_is_refused() {
    assert_site_refused(
        TimeFuncKind::Interpolated(Interpolated::knots(
            vec![one_over_zero(), c(10.0)],
            vec![c(1.0), c(2.0)],
            InterpMethod::Linear,
        )),
        "interpolation knot time",
    );
}

#[test]
fn interpolation_knot_value_is_refused() {
    assert_site_refused(
        TimeFuncKind::Interpolated(Interpolated::knots(
            vec![c(0.0), c(10.0)],
            vec![one_over_zero(), c(2.0)],
            InterpMethod::Linear,
        )),
        "interpolation knot value",
    );
}

#[test]
fn periodic_spline_period_is_refused() {
    assert_site_refused(
        TimeFuncKind::PeriodicSpline(PeriodicSpline {
            period: one_over_zero(),
            n_basis: 4,
            degree: 3,
            coefs: vec![c(1.0); 4],
            link: SplineLink::Identity,
        }),
        "periodic_spline period",
    );
}

#[test]
fn bspline_window_end_is_refused() {
    assert_site_refused(
        TimeFuncKind::BSpline(BSpline {
            knots: BSplineKnots::Uniform { lower: c(0.0), upper: one_over_zero(), n_intervals: 2 },
            degree: 1,
            coefs: SplineCoefs::Explicit { coefs: vec![c(1.0); 3] },
            link: SplineLink::Identity,
        }),
        "bspline window end",
    );
}

/// A Fourier period is a live coefficient; `CompiledModel::new` evaluates it
/// once, at the default parameters, to refuse a non-positive period. `2 + 1/0`
/// evaluated to `2` there before, and passed that check.
#[test]
fn fourier_period_is_refused() {
    assert_site_refused(
        TimeFuncKind::Fourier(Fourier {
            period: Expr::bin_op(BinOp::Add, c(2.0), one_over_zero()),
            harmonics: vec![(c(1.0), c(0.0))],
        }),
        "fourier period",
    );
}

// ── `--allow-degenerate-rates` does not apply ───────────────────────────────

/// `allow_degenerate_rates` is a policy for rates evaluated during a run. It
/// is applied to a model that has been built (`with_eval_settings`), so it
/// cannot turn the refusal into a zero.
#[test]
fn allow_degenerate_rates_does_not_change_the_outcome() {
    let build = || {
        CompiledModel::new(model_with(piecewise_with_first_value(one_over_zero()))).map(|m| {
            m.with_eval_settings(EvalSettings { allow_degenerate_rates: true, ..EvalSettings::default() })
        })
    };
    match build() {
        Err(SimError::Validation(msg)) => {
            assert!(msg.contains("division by zero"), "{msg}");
            assert!(
                msg.contains("--allow-degenerate-rates"),
                "the refusal must say the flag does not apply: {msg}"
            );
        }
        Err(other) => panic!("expected a Validation refusal, got {other:?}"),
        Ok(compiled) => panic!(
            "allow_degenerate_rates must not build the model; its forcing compiled to {:?}",
            compiled.time_func_cache[0].kind
        ),
    }
}
