use std::cell::RefCell;

use crate::{
    compiled_model::{CompiledModel, CompiledTimeFuncKind},
    error::{SimError, CollapseKind},
    flat_eval::{self, FlatCache},
    resolved_expr::{eval_resolved, ResolvedExpr},
    state::{IntState, RealState},
};
use ir::expr::{BinOp, Expr, UnOp};

/// Per-thread scratch + binding cache for the flat-bytecode propensity path
/// (`flat_eval`). Thread-local for the same reason the
/// `resolved_expr` `BINDING_CACHE` is: PF/PGAS parallelise across particles, so
/// each worker owns its own scratch buffer and cache and there is no
/// cross-particle aliasing. Starts at `FlatCache::new(0)` + an empty `Vec`; both
/// are sized lazily on first use against the active model's binding count.
struct FlatState {
    cache: FlatCache,
    scratch: Vec<f64>,
}

thread_local! {
    static FLAT_STATE: RefCell<FlatState> =
        RefCell::new(FlatState { cache: FlatCache::new(0), scratch: Vec::new() });
}

thread_local! {
    /// Propensity vectors this thread evaluated through the string-keyed path
    /// ([`crate::EvalSettings::eval_unresolved`]).
    static UNRESOLVED_EVALS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Test hook: read and reset how many propensity vectors this thread has
/// evaluated through the string-keyed path since the last call, so a test can
/// tell which path a model took.
pub fn take_unresolved_propensity_evals() -> u64 {
    UNRESOLVED_EVALS.with(|c| c.replace(0))
}

/// Read and reset this thread's flat-evaluator binding-cache hit count. Reached
/// through `resolved_expr::take_binding_cache_hits`, the hook the A/B gate
/// reads.
pub(crate) fn take_flat_binding_cache_hits() -> u64 {
    FLAT_STATE.with(|st| st.borrow_mut().cache.take_hits())
}

/// Add a workspace-local flat-cache hit count (e.g. from `ode.rs`, which owns
/// its own `FlatCache` to avoid per-stage TLS lookups) into this thread's
/// tally so `resolved_expr::take_binding_cache_hits` reports it identically.
pub(crate) fn add_flat_binding_cache_hits(hits: u64) {
    if hits > 0 {
        FLAT_STATE.with(|st| st.borrow_mut().cache.add_hits(hits));
    }
}

/// Evaluation context: all read-only simulation state an expression can read
/// at one evaluation point (model, compartment state, parameters, time, step,
/// and the observation-scoring extras). Passed by reference to `eval_expr`,
/// `eval_resolved` and `flat_eval::eval_flat`.
pub struct EvalCtx<'a> {
    pub model:  &'a CompiledModel,
    pub int_s:  &'a IntState,
    pub real_s: &'a RealState,
    pub params: &'a [f64],
    pub t:      f64,
    /// Runtime integrator step, read by `Expr::Dt`: the dt the simulator is
    /// advancing at, distinct from any compile-time time literal in the model.
    /// It lets a discretization-correction expression be written in terms of
    /// the step, as in pomp's `(1-exp(-(γ+μ)*dt))/dt`, rather than with a
    /// fixed literal such as `(1 - exp(-(γ+μ) * 1 'days))`, which is right only
    /// at dt = 1 day; a model written with `dt` keeps its effective R0
    /// independent of the step.
    pub dt:     f64,
    /// Projected observation value, set only when evaluating likelihood
    /// expressions. `Expr::Projected` returns this value and errors if None;
    /// `ResolvedExpr::Projected` reads `None` as 0.0.
    pub projected: Option<f64>,
    /// Per-observation auxiliary data, keyed by declared column name (a binomial
    /// denominator `n = tested`, a person-time offset). Only set when scoring an
    /// observation likelihood; `Expr::ObsColumnRef` / `ResolvedExpr::ObsColumnRef`
    /// looks its name up here. `None` (or a missing name) outside the likelihood
    /// scoring path — a referenced-but-absent aux is a binder error, not reached
    /// at eval (the cell is then a hole).
    pub aux: Option<&'a [(String, f64)]>,
    /// The ODE backend carries integer compartment state as f64 between
    /// snapshots. When Some, `Pop` and `PopSum` read from this slice (indexed
    /// by local-int index) instead of casting `int_s.counts[]` to f64, so RK4
    /// integration is not quantized by per-substep rounding.
    pub int_float_override: Option<&'a [f64]>,
    /// The per-eval binding values (`model.per_eval_bindings`), computed once
    /// for this θ-stable span (a whole trajectory or likelihood eval).
    /// `ResolvedExpr::PerEvalRef(slot)` reads `per_eval[slot]` directly.
    /// Owned by whoever holds θ (a backend run or inference particle) and lent
    /// in as data, so there is no shared mutable cache to alias across
    /// particles, and the values belong to the θ they were computed at.
    /// `None` means on-demand eval (byte-identical, not amortized), so a path
    /// that has not staged the values is still correct.
    pub per_eval: Option<&'a [f64]>,
    /// Accumulated flow values for a `FlowBindings` observation stream, indexed
    /// in the stream's declared `bindings` order (`ResolvedExpr::ObsFlowRef(slot)`).
    /// `None` outside a `FlowBindings` observation evaluation.
    pub obs_flows: Option<&'a [f64]>,
    /// True while evaluating an observation projection or likelihood expression.
    /// Prevents `--allow-degenerate-rates` from coercing `0 / 0` (or other
    /// undefined observation arithmetic) to `0.0`, preserving exact semantic
    /// equivalence between `FlowRatio` and `FlowBindings`.
    pub in_observation: bool,
}

/// What [`eval_expr`] gives a degenerate operation: one with no defined value,
/// of kind `kind`. Under `--allow-degenerate-rates` the operation is coerced
/// to `0.0` and `count`, its [`crate::eval_stats`] counter, is incremented.
/// Otherwise it is the error that names the operation, and nothing is
/// counted: evaluation stops there and the caller receives the error. The
/// infallible evaluators have no error to return, so they count under either
/// setting (`resolved_expr::degenerate`).
#[cold]
fn collapse(ctx: &EvalCtx<'_>, kind: CollapseKind, count: fn()) -> Result<f64, SimError> {
    if ctx.in_observation {
        // Observation expressions never coerce undefined arithmetic (e.g. 0/0)
        // to 0.0 under --allow-degenerate-rates.
        return Ok(f64::NAN);
    }
    if ctx.model.eval.allow_degenerate_rates {
        count();
        Ok(0.0)
    } else {
        Err(SimError::NumericalCollapse { kind, t: ctx.t })
    }
}

/// Evaluate a single expression. No allocations in steady state.
pub fn eval_expr(expr: &Expr, ctx: &EvalCtx<'_>) -> Result<f64, SimError> {
    match expr {
        Expr::Const(c) => Ok(c.value),
        Expr::UnitLiteral(w) => Ok(w.unit_literal.value),

        Expr::ConstRef(c) => ctx.model.const_values.get(c.const_ref.as_str())
            .copied()
            .ok_or_else(|| SimError::UnknownConstant(c.const_ref.clone())),

        Expr::Param(p) => {
            let idx = ctx.model.param_index.get(p.param.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownParameter(p.param.clone()))?;
            Ok(ctx.params[idx])
        }

        Expr::Pop(p) => {
            let global = ctx.model.comp_index.get(p.pop.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownCompartment(p.pop.clone()))?;
            if let Some(local) = ctx.model.global_to_int[global] {
                let v = match ctx.int_float_override {
                    Some(f) => f[local],
                    None => ctx.int_s.counts[local] as f64,
                };
                Ok(v)
            } else if let Some(local) = ctx.model.global_to_real[global] {
                Ok(ctx.real_s.values[local])
            } else {
                Err(SimError::UnknownCompartment(p.pop.clone()))
            }
        }

        Expr::PopSum(ps) => {
            let mut sum = 0.0;
            for name in &ps.pop_sum {
                let global = ctx.model.comp_index.get(name.as_str())
                    .copied()
                    .ok_or_else(|| SimError::UnknownCompartment(name.clone()))?;
                if let Some(local) = ctx.model.global_to_int[global] {
                    let v = match ctx.int_float_override {
                        Some(f) => f[local],
                        None => ctx.int_s.counts[local] as f64,
                    };
                    sum += v;
                } else if let Some(local) = ctx.model.global_to_real[global] {
                    sum += ctx.real_s.values[local];
                }
            }
            Ok(sum)
        }

        Expr::Time(_) => Ok(ctx.t),

        Expr::Dt(_) => Ok(ctx.dt),

        Expr::BinOp(w) => {
            let a = eval_expr(&w.bin_op.left, ctx)?;
            let b = eval_expr(&w.bin_op.right, ctx)?;
            // A degenerate operation is a typed error, or under
            // `--allow-degenerate-rates` a counted 0 ([`collapse`]).
            match w.bin_op.op {
                BinOp::Add => Ok(a + b),
                BinOp::Sub => Ok(a - b),
                BinOp::Mul => Ok(a * b),
                BinOp::Div => {
                    if b == 0.0 {
                        collapse(ctx, CollapseKind::DivByZero, crate::eval_stats::inc_div_by_zero)
                    } else { Ok(a / b) }
                }
                BinOp::Pow => {
                    let r = a.powf(b);
                    if r.is_nan() || r.is_infinite() {
                        collapse(ctx, CollapseKind::PowNanInf, crate::eval_stats::inc_pow_nan_inf)
                    } else { Ok(r) }
                }
                BinOp::Mod => {
                    if b == 0.0 {
                        collapse(ctx, CollapseKind::ModByZero, crate::eval_stats::inc_div_by_zero)
                    } else { Ok(a.rem_euclid(b)) }
                }
                // NaN for a NaN operand, as in `eval_resolved`. No
                // degenerate operation reaches here as NaN, since this
                // evaluator returns its error or its coerced 0; a NaN operand
                // comes from arithmetic such as `inf - inf`.
                BinOp::Min | BinOp::Max | BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge
                    if a.is_nan() || b.is_nan() => Ok(f64::NAN),
                BinOp::Min => Ok(a.min(b)),
                BinOp::Max => Ok(a.max(b)),
                BinOp::Eq  => Ok(if a == b { 1.0 } else { 0.0 }),
                BinOp::Neq => Ok(if a != b { 1.0 } else { 0.0 }),
                BinOp::Lt  => Ok(if a <  b { 1.0 } else { 0.0 }),
                BinOp::Gt  => Ok(if a >  b { 1.0 } else { 0.0 }),
                BinOp::Le  => Ok(if a <= b { 1.0 } else { 0.0 }),
                BinOp::Ge  => Ok(if a >= b { 1.0 } else { 0.0 }),
            }
        }

        Expr::UnOp(w) => {
            let a = eval_expr(&w.un_op.arg, ctx)?;
            // Sqrt of a negative and log of a non-positive have no real
            // result. Each is flagged specifically, so the user sees "Sqrt of
            // negative" / "Log of non-positive" instead of a value that
            // poisons the rate; `ln(0) = −inf` would also pass the is_nan
            // guard below.
            if matches!(w.un_op.op, UnOp::Sqrt) && a < 0.0 {
                return collapse(ctx, CollapseKind::SqrtNegative, crate::eval_stats::inc_unop_nan);
            }
            if matches!(w.un_op.op, UnOp::Log) && a <= 0.0 {
                return collapse(ctx, CollapseKind::LogNonPositive, crate::eval_stats::inc_unop_nan);
            }
            let result = match w.un_op.op {
                UnOp::Neg   => -a,
                UnOp::Exp   => a.exp(),
                UnOp::Log   => a.ln(),   // a > 0 guaranteed by check above
                UnOp::Sqrt  => a.sqrt(),  // a ≥ 0 guaranteed by check above
                UnOp::Abs   => a.abs(),
                UnOp::Floor => a.floor(),
                UnOp::Ceil  => a.ceil(),
                UnOp::Sin   => a.sin(),
                UnOp::Cos   => a.cos(),
                UnOp::Tanh  => a.tanh(),
            };
            if result.is_nan() {
                collapse(ctx, CollapseKind::UnOpNan, crate::eval_stats::inc_unop_nan)
            } else {
                Ok(result)
            }
        }

        Expr::Cond(w) => {
            // A NaN predicate makes the condition NaN, as in `eval_resolved`.
            let pred = eval_expr(&w.cond.pred, ctx)?;
            if pred > 0.0 {
                eval_expr(&w.cond.then, ctx)
            } else if pred.is_nan() {
                Ok(f64::NAN)
            } else {
                eval_expr(&w.cond.else_, ctx)
            }
        }

        Expr::TimeFunc(w) => {
            let idx = ctx.model.time_func_index.get(w.time_func.name.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownTimeFunction(w.time_func.name.clone()))?;
            let tf = &ctx.model.time_func_cache[idx];
            // A single evaluation-time shift, uniform across every forcing
            // kind, matching `eval_resolved`'s `TimeFunc` arm. `lag` is already
            // in model time units, so `t − lag` is a direct subtraction.
            // Absent lag ⇒ `ctx.t` unchanged.
            let t_eff = match &tf.lag {
                Some(lag) => ctx.t - eval_resolved(lag, ctx),
                None => ctx.t,
            };
            Ok(tf.value_at(t_eff, ctx))
        }

        Expr::ForcingBasis(w) => {
            let idx = ctx.model.time_func_index.get(w.forcing_basis.name.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownTimeFunction(w.forcing_basis.name.clone()))?;
            let tf = &ctx.model.time_func_cache[idx];
            let t_eff = match &tf.lag {
                Some(lag) => ctx.t - eval_resolved(lag, ctx),
                None => ctx.t,
            };
            tf.note_evaluated_at(t_eff);
            Ok(eval_forcing_basis(&tf.kind, t_eff, w.forcing_basis.index as usize, w.forcing_basis.space))
        }

        Expr::TableLookup(w) => {
            let idx = ctx.model.table_index.get(w.table_lookup.table.as_str())
                .copied()
                .ok_or_else(|| SimError::UnknownTable(w.table_lookup.table.clone()))?;
            let table = &ctx.model.model.tables[idx];
            let cached = &ctx.model.table_values_cache[idx];
            // Only single-index lookups supported (OCaml compiler pre-flattens multi-dim)
            if w.table_lookup.indices.len() != 1 {
                return Err(SimError::TableLookup(format!(
                    "table '{}' requires exactly 1 index, got {}",
                    w.table_lookup.table, w.table_lookup.indices.len()
                )));
            }
            let raw = eval_expr(&w.table_lookup.indices[0], ctx)?;
            // `NaN as i64` is 0, an in-range row; NaN, as in `eval_resolved`.
            if raw.is_nan() {
                return Ok(f64::NAN);
            }
            let table_idx = raw.floor() as i64;
            table_lookup(table, cached, table_idx, ctx)
        }

        Expr::Projected(_) => {
            ctx.projected.ok_or_else(|| SimError::Validation(
                "Projected expression used outside observation likelihood context".into()
            ))
        }

        Expr::ObsColumnRef(w) => {
            let name = w.obs_column_ref.as_str();
            ctx.aux
                .and_then(|kvs| kvs.iter().find(|(k, _)| k == name).map(|(_, v)| *v))
                .ok_or_else(|| SimError::Validation(format!(
                    "observation aux column '{name}' referenced outside a scored \
                     observation (no per-observation value bound)"
                )))
        }

        Expr::ObsFlowRef(w) => Err(SimError::Validation(format!(
            "observation flow binding '{}' referenced without a flow-binding context \
             (ObsFlowRef is only valid via eval_resolved inside its enclosing observation stream)",
            w.obs_flow_ref
        ))),

        // Unreachable when `CompiledModel::new` was used; see the arm in
        // `resolve_expr`. A hard error rather than a fabricated number,
        // because an anchor has no value until a run binds its data.
        Expr::ObsAnchor(w) => Err(SimError::Validation(format!(
            "an unresolved observation anchor ({}) reached expression evaluation. \
             Anchors are substituted by the runtime resolver before compile, and \
             CompiledModel::new refuses a model that still carries one — reaching \
             here means a path built a compiled model without resolving first",
            w.obs_anchor
        ))),

        Expr::UncheckedDim(w) => {
            // A dimensional escape is a type-level assertion only; at
            // runtime it is the identity.
            eval_expr(&w.unchecked_dim.inner, ctx)
        }
        Expr::Reduce(w) => {
            // n-ary sum; left-fold to match the OCaml `List.fold_left (+)`
            // Add-chain order. The fold starts at +0.0, where `eval_resolved`
            // starts at -0.0, so an empty Reduce differs in the sign of zero.
            let mut acc = 0.0;
            for t in &w.reduce {
                acc += eval_expr(t, ctx)?;
            }
            Ok(acc)
        }
        Expr::BindingRef(w) => {
            // Find the binding by name and evaluate its body on demand
            // (`eval_resolved` uses the resolved slot and the binding cache).
            let b = ctx.model.model.bindings.iter()
                .find(|b| b.name == w.binding_ref)
                .ok_or_else(|| SimError::Validation(
                    format!("reference to unknown binding '{}'", w.binding_ref)))?;
            eval_expr(&b.expr, ctx)
        }
        Expr::PerEvalRef(w) => {
            // On demand by name, as for BindingRef (the unresolved path,
            // `CAMDL_EVAL_UNRESOLVED`, ignores staged per-eval values).
            let b = ctx.model.model.per_eval_bindings.iter()
                .find(|b| b.name == w.per_eval_ref)
                .ok_or_else(|| SimError::Validation(
                    format!("reference to unknown per-eval binding '{}'", w.per_eval_ref)))?;
            eval_expr(&b.expr, ctx)
        }
    }
}

/// Perform a table lookup using the table's OobPolicy, evaluating the selected
/// value expression (a live `ResolvedExpr`) against `ctx`.
fn table_lookup(
    table: &ir::table::Table,
    cached: &[ResolvedExpr],
    idx: i64,
    ctx: &EvalCtx<'_>,
) -> Result<f64, SimError> {
    use ir::table::OobPolicy;
    let n = cached.len() as i64;
    let i = match table.out_of_bounds {
        // Out-of-range table lookups fail loud; there is no clamp or wrap
        // policy, because silent flat extrapolation or wrapping masks model
        // bugs.
        OobPolicy::Error => {
            if idx < 0 || idx >= n {
                return Err(SimError::TableLookup(format!(
                    "table '{}': index {} out of bounds [0, {})", table.name, idx, n
                )));
            }
            idx
        }
    };
    Ok(eval_resolved(&cached[i as usize], ctx))
}

// ── Pure per-kind forcing math ──────────────────────────────────────────────
//
// Each function takes already-evaluated scalar coefficients (+ structural
// arrays) and `t`. Keeping the closed-form math pure lets the oracle tests
// (interpolation.rs / periodic_forcing.rs / fourier_oracle.rs) exercise it
// directly, and lets `eval_forcing` (below) be a thin coefficient-resolution
// shim.

/// `baseline + amplitude · sin(2π(t − phase)/period)`.
#[inline]
pub fn sinusoidal_value(amplitude: f64, period: f64, phase: f64, baseline: f64, t: f64) -> f64 {
    baseline + amplitude * (2.0 * std::f64::consts::PI * (t - phase) / period).sin()
}

/// Step function: `values[i]` applies for `t ∈ [breakpoints[i-1], breakpoints[i])`;
/// `values[0]` before the first breakpoint, `values[last]` after the last.
#[inline]
pub fn piecewise_value(breakpoints: &[f64], values: &[f64], t: f64) -> f64 {
    if values.is_empty() { return 0.0; }
    let mut result = values[0];
    for (i, &bp) in breakpoints.iter().enumerate() {
        if t >= bp && i + 1 < values.len() {
            result = values[i + 1];
        }
    }
    result
}

/// Linear interpolation between knots; clamps to the endpoint values outside
/// the knot range.
#[inline]
pub fn interpolated_value(times: &[f64], values: &[f64], t: f64) -> f64 {
    // Compiled forcings are checked aligned and non-empty at construction
    // (`CompiledModel::new`); this total-on-empty guard only protects the pub
    // helper called directly with arbitrary arrays.
    if times.is_empty() || values.is_empty() { return 0.0; }
    if t <= times[0] { return values[0]; }
    if t >= *times.last().unwrap() { return *values.last().unwrap(); }
    // Binary search for the bracketing interval `[hi-1, hi]` (knots are strictly
    // increasing), mirroring `constant_value`, in O(log n) per lookup. Both the
    // exact-knot (`Ok`) and strictly-interior (`Err`) cases resolve to the
    // first bracket a linear scan over the knots would find, so the lerp
    // operands are those of that scan (`interp_tests` checks this
    // bit-for-bit). The endpoint guards above ensure
    // `times[0] < t < times.last()`, so `hi ∈ [1, len-1]` and both indices are
    // in range.
    let hi = match times.binary_search_by(|x| x.partial_cmp(&t).unwrap()) {
        Ok(i) | Err(i) => i,
    };
    let frac = (t - times[hi - 1]) / (times[hi] - times[hi - 1]);
    values[hi - 1] + frac * (values[hi] - values[hi - 1])
}

/// Linear interpolation between knots with a monotonic bracket hint;
/// bit-for-bit identical to [`interpolated_value`] (same left-open,
/// right-closed bracket `(times[hi-1], times[hi]]` and same lerp arithmetic).
#[inline]
pub fn interpolated_value_hinted(times: &[f64], values: &[f64], t: f64, hint: &mut usize) -> f64 {
    if times.is_empty() || values.is_empty() { return 0.0; }
    if t <= times[0] { return values[0]; }
    if t >= *times.last().unwrap() { return *values.last().unwrap(); }
    let h = *hint;
    let hi = if h + 1 < times.len() && times[h] < t && t <= times[h + 1] {
        h + 1
    } else if h + 2 < times.len() && times[h + 1] < t && t <= times[h + 2] {
        *hint = h + 1;
        h + 2
    } else {
        let idx = match times.binary_search_by(|x| x.partial_cmp(&t).unwrap()) {
            Ok(i) | Err(i) => i,
        };
        *hint = idx - 1;
        idx
    };
    let frac = (t - times[hi - 1]) / (times[hi] - times[hi - 1]);
    values[hi - 1] + frac * (values[hi] - values[hi - 1])
}

/// Piecewise-constant lookup: value at the largest grid point ≤ t. Matches
/// pomp's `covariate_table(order = "constant")`.
#[inline]
pub fn constant_value(times: &[f64], values: &[f64], t: f64) -> f64 {
    // See `interpolated_value`: empty/mismatched knots are rejected at
    // construction; this guard only covers direct callers of the pub helper.
    if times.is_empty() || values.is_empty() { return 0.0; }
    if t <= times[0] { return values[0]; }
    if t >= *times.last().unwrap() { return *values.last().unwrap(); }
    match times.binary_search_by(|x| x.partial_cmp(&t).unwrap()) {
        Ok(i) => values[i],
        Err(i) => values[i - 1], // insertion point; i-1 is the last point <= t
    }
}

/// Piecewise-constant lookup with a monotonic bracket hint; bit-for-bit
/// identical to [`constant_value`].
#[inline]
pub fn constant_value_hinted(times: &[f64], values: &[f64], t: f64, hint: &mut usize) -> f64 {
    if times.is_empty() || values.is_empty() { return 0.0; }
    if t <= times[0] { return values[0]; }
    if t >= *times.last().unwrap() { return *values.last().unwrap(); }
    let h = *hint;
    if h + 1 < times.len() && times[h] <= t && t < times[h + 1] {
        return values[h];
    }
    if h + 2 < times.len() && times[h + 1] <= t && t < times[h + 2] {
        *hint = h + 1;
        return values[h + 1];
    }
    let idx = match times.binary_search_by(|x| x.partial_cmp(&t).unwrap()) {
        Ok(i) => i,
        Err(i) => i - 1,
    };
    *hint = idx;
    values[idx]
}

/// Which periodic bin `t` falls in (equal sub-intervals over `period`), or
/// `None` if degenerate (`n == 0` or `period ≤ 0`).
#[inline]
pub fn periodic_bin(period: f64, n: usize, t: f64) -> Option<usize> {
    if n == 0 || period <= 0.0 { return None; }
    let phase = t.rem_euclid(period);
    let step = period / n as f64;
    let i = (phase / step).floor() as usize;
    Some(i.min(n - 1))
}

/// Step value of a periodic forcing at `t`.
#[inline]
pub fn periodic_value(period: f64, values: &[f64], t: f64) -> f64 {
    match periodic_bin(period, values.len(), t) {
        Some(i) => values[i],
        None => 0.0,
    }
}

/// One Fourier term `a·cos(arg) + b·sin(arg)` with `arg = phase·(k+1)` (`k`
/// 0-based; `phase = 2π·t/period`).
#[inline]
pub fn fourier_term(phase: f64, k: usize, a: f64, b: f64) -> f64 {
    let arg = phase * (k as f64 + 1.0);
    a * arg.cos() + b * arg.sin()
}

/// Finite Fourier series `Σ_k a_k cos(2π k t/period) + b_k sin(…)`. No
/// baseline — the model author writes `1 + fourier(t)`, matching the sinusoidal
/// convention of leaving baseline composition to the rate.
#[inline]
pub fn fourier_value(period_inv: f64, harmonics: &[(f64, f64)], t: f64) -> f64 {
    let phase = 2.0 * std::f64::consts::PI * t * period_inv;
    harmonics.iter().enumerate()
        .map(|(k, (a, b))| fourier_term(phase, k, *a, *b))
        .sum()
}

/// Evaluate a compiled time function at time `t`, resolving its live scalar
/// coefficients against `ctx.params`. Structural arrays (interpolation knots,
/// the cubic-spline basis, piecewise steps) are already `f64` and pass
/// straight through to the pure math above.
///
/// Coefficients are resolved on every call; there is no per-`(forcing, t)`
/// memo, so each evaluated reference to a forcing resolves them again.
/// `Periodic`
/// evaluates only the selected bin's value, `Fourier` each harmonic
/// coefficient inline, and `PeriodicSpline` only the `degree + 1`
/// coefficients nonzero at `t`, so none allocates.
pub fn eval_forcing(kind: &CompiledTimeFuncKind, t: f64, ctx: &EvalCtx<'_>) -> f64 {
    match kind {
        CompiledTimeFuncKind::Sinusoidal { amplitude, period, phase, baseline } =>
            sinusoidal_value(
                eval_resolved(amplitude, ctx),
                eval_resolved(period, ctx),
                eval_resolved(phase, ctx),
                eval_resolved(baseline, ctx),
                t),
        CompiledTimeFuncKind::Piecewise { breakpoints, values } =>
            piecewise_value(breakpoints, values, t),
        CompiledTimeFuncKind::Interpolated { times, values } =>
            interpolated_value(times, values, t),
        CompiledTimeFuncKind::Constant { times, values } =>
            constant_value(times, values, t),
        CompiledTimeFuncKind::CubicSpline(spline) => spline.eval(t),
        CompiledTimeFuncKind::Periodic { period, values } => {
            let p = eval_resolved(period, ctx);
            match periodic_bin(p, values.len(), t) {
                Some(i) => eval_resolved(&values[i], ctx),
                None => 0.0,
            }
        }
        CompiledTimeFuncKind::Fourier { period, harmonics } => {
            // `period` is live; `period_inv = 1/period` per evaluation. A
            // non-positive runtime period yields 0 (the build check rejects a
            // non-positive default).
            let p = eval_resolved(period, ctx);
            if p <= 0.0 { return 0.0; }
            let phase = 2.0 * std::f64::consts::PI * t / p;
            harmonics.iter().enumerate()
                .map(|(k, (a, b))| fourier_term(phase, k, eval_resolved(a, ctx), eval_resolved(b, ctx)))
                .sum()
        }
        CompiledTimeFuncKind::PeriodicSpline(ps) => ps.eval(t, |c| eval_resolved(c, ctx)),
        CompiledTimeFuncKind::BSpline(b) => b.eval(t, |c| eval_resolved(c, ctx)),
    }
}

/// Evaluate a compiled time function at `t`, accelerating table lookups
/// (`Interpolated` / `Constant`) with a per-caller monotonic bracket `hint`.
/// Bit-for-bit identical to [`eval_forcing`].
#[inline]
pub fn eval_forcing_hinted(
    kind: &CompiledTimeFuncKind,
    t: f64,
    ctx: &EvalCtx<'_>,
    hint: &mut usize,
) -> f64 {
    match kind {
        CompiledTimeFuncKind::Interpolated { times, values } =>
            interpolated_value_hinted(times, values, t, hint),
        CompiledTimeFuncKind::Constant { times, values } =>
            constant_value_hinted(times, values, t, hint),
        other => eval_forcing(other, t, ctx),
    }
}

/// Basis function `k` of a spline forcing at `t`: the value of a
/// `forcing_basis` node, ∂f/∂cₖ before the link. `t` is already shifted by the
/// forcing's lag; each kind clamps or wraps it exactly as its value does.
/// `ir::validate` and `CompiledModel::new` refuse a non-spline target or an
/// index past the basis count; a path that bypassed both gets NaN (the
/// strict-mode sentinel the propensity guard and the likelihood catch), never a
/// plausible-looking 0.
pub fn eval_forcing_basis(kind: &CompiledTimeFuncKind, t: f64, k: usize, space: ir::expr::BasisSpace) -> f64 {
    match kind {
        CompiledTimeFuncKind::BSpline(b) => b.basis(t, k, space),
        CompiledTimeFuncKind::PeriodicSpline(ps) if k < ps.n_basis() && space.is_spline() => ps.basis(t, k),
        CompiledTimeFuncKind::PeriodicSpline(_) => f64::NAN,
        CompiledTimeFuncKind::Sinusoidal { .. }
        | CompiledTimeFuncKind::Piecewise { .. }
        | CompiledTimeFuncKind::Interpolated { .. }
        | CompiledTimeFuncKind::Constant { .. }
        | CompiledTimeFuncKind::CubicSpline(_)
        | CompiledTimeFuncKind::Periodic { .. }
        | CompiledTimeFuncKind::Fourier { .. } => f64::NAN,
    }
}

/// The post-evaluation guard every backend applies to a raw transition rate
/// `p` (transition `tr_idx`, evaluated at time `t`) before using it as a
/// propensity. The backends share this definition, so they agree about which
/// rates are usable.
///
/// - A non-finite `p` is never a usable rate. NaN is the strict-mode sentinel a
///   degenerate sub-expression leaves (Div0 / Pow-NaN / Sqrt-neg / Log≤0),
///   possibly from an out-of-range table lookup, which is attributed first as a
///   named `SimError::TableLookup` (the caller clears the thread-local record
///   before evaluating, where attribution matters). ±inf is an overflow (e.g.
///   `exp`) that escaped the per-op guards. Under `--allow-degenerate-rates` it
///   is coerced to a 0 rate; otherwise `SimError::NumericalCollapse`, whose
///   kind is that of the first degenerate operation `eval_expr` meets in the
///   rate, or `CollapseKind::NonFiniteRate` when it meets none.
/// - A negative `p` means the rate expression has left the region the model
///   defines: `SimError::NegativePropensity`, naming the transition.
///
/// `ctx` is the context the rate was evaluated in: `p` is the rate of
/// `ctx.model`'s transition `tr_idx` at `ctx.t`.
///
/// The accept branch is a single comparison pair; the refusal work lives in the
/// out-of-line [`refuse_propensity`] so the hot path stays small.
#[inline]
pub(crate) fn guard_propensity(p: f64, tr_idx: usize, ctx: &EvalCtx<'_>) -> Result<f64, SimError> {
    if p.is_finite() && p >= 0.0 {
        return Ok(p);
    }
    refuse_propensity(p, tr_idx, ctx)
}

#[cold]
#[inline(never)]
fn refuse_propensity(p: f64, tr_idx: usize, ctx: &EvalCtx<'_>) -> Result<f64, SimError> {
    let (model, t) = (ctx.model, ctx.t);
    let transition = &model.model.transitions[tr_idx];
    let name = &transition.name;
    let p = if p.is_finite() {
        p
    } else {
        if let Some((table_idx, index, len)) = crate::resolved_expr::take_table_oob() {
            let table_name = &model.model.tables[table_idx].name;
            return Err(SimError::TableLookup(format!(
                "table '{table_name}': index {index} out of bounds [0, {len}) \
                 while evaluating rate of transition '{name}' at t={t} \
                 (the index is computed from model state/parameters; widen the \
                 table or fix the index expression)"
            )));
        }
        if model.eval.allow_degenerate_rates {
            0.0
        } else {
            // The infallible evaluators return NaN for a degenerate operation
            // without saying which one. `eval_expr` stops at the first
            // degenerate operation it meets with the error that names it, so
            // the rate is evaluated once more through it, on this refusal path
            // only; it counts nothing here. A rate it evaluates without error
            // is non-finite with no degenerate operation in it. When more
            // than one operation is degenerate, it names the first in
            // evaluation order.
            return Err(match eval_expr(&transition.rate, ctx) {
                Err(e) => e,
                Ok(_) => SimError::NumericalCollapse { kind: CollapseKind::NonFiniteRate, t },
            });
        }
    };
    if p < 0.0 {
        return Err(SimError::NegativePropensity { transition: name.clone(), value: p, t });
    }
    Ok(p)
}

/// Evaluate all propensities into `out` (cleared and refilled in-place).
/// No allocation if `out` is already the right size.
///
/// By default each rate runs as its `flat_eval` tape; with
/// `EvalSettings::eval_unresolved` it goes through `eval_expr` instead. The
/// errors are a non-finite parameter (`SimError::NonFiniteParameter`, checked
/// first) and whatever `guard_propensity` refuses: an out-of-range table
/// lookup, a numerical collapse, or a negative propensity.
pub fn eval_propensities(
    model: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    params: &[f64],
    t: f64,
    dt: f64,
    // The per-eval binding values for this θ-span, staged once by the caller
    // (`stage_per_eval`) and lent into every rate eval. `None` ⇒ on-demand
    // (byte-identical).
    per_eval: Option<&[f64]>,
    out: &mut Vec<f64>,
) -> Result<(), SimError> {
    // Detect non-finite parameter values before rate eval runs. Scan the flat
    // slice first (fast path, zero HashMap probing); only on a non-finite value
    // look up the parameter's name to build the error.
    if params.iter().any(|v| !v.is_finite()) {
        for (name, &idx) in model.param_index.iter() {
            let v = params[idx];
            if !v.is_finite() {
                return Err(SimError::NonFiniteParameter {
                    name: name.clone(),
                    value: v,
                    t,
                });
            }
        }
    }

    let ctx = EvalCtx { model, int_s, real_s, params, t, dt, projected: None, aux: None, int_float_override: None, per_eval, obs_flows: None, in_observation: false };

    // Bench/validation switch (`EvalSettings::eval_unresolved`): on → every
    // rate through the string-keyed `eval_expr` path. Read once per propensity
    // vector, so the default path pays one branch. `eval_expr` evaluates a
    // binding reference on demand, by name, and never reads the binding cache,
    // so this path serves no cache hits; the scope entered below activates the
    // tree walk's cache, which nothing on this path reads.
    if model.eval.eval_unresolved {
        crate::trace::eval_unresolved_notice();
        UNRESOLVED_EVALS.with(|c| c.set(c.get() + 1));
        let _cache = crate::resolved_expr::CacheScope::enter(model);
        out.clear();
        for (i, tr) in model.model.transitions.iter().enumerate() {
            // See the default path below.
            crate::resolved_expr::clear_table_oob();
            // Errors (NumericalCollapse) propagate directly; in the
            // non-degenerate case it returns the same value as the default
            // path, so the guard below and the trajectory are unchanged.
            let p = eval_expr(&tr.rate, &ctx)?;
            out.push(guard_propensity(p, i, &ctx)?);
        }
        return Ok(());
    }

    // The flat-bytecode propensity path, built once at construction.
    let vm = &model.resolved.flat_vm;
    let n_tr = model.model.transitions.len();
    let n_tf = model.time_func_cache.len();
    FLAT_STATE.with(|st| {
        let st = &mut *st.borrow_mut();
        st.cache.ensure_sized(vm.n_bindings, vm.cse_progs.len(), n_tf);
        let cache_on = !crate::resolved_expr::binding_cache_disabled(model);
        if cache_on {
            st.cache.activate();
        } else {
            st.cache.deactivate();
        }
        let need = flat_eval::scratch_capacity(vm);
        if st.scratch.capacity() < need {
            st.scratch.reserve(need - st.scratch.len());
        }
        out.clear();
        if cache_on {
            flat_eval::prepare_cse(vm, &ctx, &mut st.scratch, &mut st.cache);
            for i in 0..n_tr {
                let p = flat_eval::eval_rate_prepared(vm, i, &ctx, &mut st.scratch, &mut st.cache);
                out.push(guard_propensity(p, i, &ctx)?);
            }
        } else {
            for i in 0..n_tr {
                if vm.rates[i].has_table_lookup {
                    crate::resolved_expr::clear_table_oob();
                }
                let p = flat_eval::eval_flat(vm, &vm.rates[i], &ctx, &mut st.scratch, &mut st.cache);
                out.push(guard_propensity(p, i, &ctx)?);
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod interp_tests {
    use super::{
        constant_value, constant_value_hinted, interpolated_value, interpolated_value_hinted,
    };

    /// An O(n) linear scan, the reference oracle: the binary search must
    /// reproduce it bit-for-bit (same bracketing interval, same lerp operands
    /// and order), not merely approximately.
    fn ref_linear_scan(times: &[f64], values: &[f64], t: f64) -> f64 {
        if times.is_empty() || values.is_empty() { return 0.0; }
        if t <= times[0] { return values[0]; }
        if t >= *times.last().unwrap() { return *values.last().unwrap(); }
        for i in 0..times.len() - 1 {
            if t >= times[i] && t <= times[i + 1] {
                let frac = (t - times[i]) / (times[i + 1] - times[i]);
                return values[i] + frac * (values[i + 1] - values[i]);
            }
        }
        *values.last().unwrap()
    }

    #[test]
    fn interpolated_matches_linear_scan_bit_for_bit() {
        // Irregular, strictly-increasing knots with irrational-ish spacing so
        // exact-knot and strictly-interior branches both fire, and so the lerp
        // has real rounding to expose any operand/order divergence.
        let times: Vec<f64> = (0..64).map(|i| (i as f64) * 1.3 + (i as f64).sqrt()).collect();
        let values: Vec<f64> = (0..64).map(|i| (i as f64 * 0.37).sin() * 3.0 + 1.0).collect();

        let mut ts = vec![f64::MIN, -5.0, times[0], *times.last().unwrap(), 1e9];
        for i in 0..times.len() {
            ts.push(times[i]); // exact knot
            if i + 1 < times.len() {
                let lo = times[i];
                let hi = times[i + 1];
                ts.push((lo + hi) * 0.5); // interior
                ts.push(lo + (hi - lo) * 1e-6); // just above a knot
                ts.push(hi - (hi - lo) * 1e-6); // just below the next knot
            }
        }
        for &t in &ts {
            let got = interpolated_value(&times, &values, t);
            let want = ref_linear_scan(&times, &values, t);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "binary-search interpolation diverged from linear scan at t={t}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn interpolated_known_values_and_clamps() {
        let times = [0.0, 1.0, 2.0];
        let values = [10.0, 20.0, 40.0];
        assert_eq!(interpolated_value(&times, &values, 0.5), 15.0); // lerp 10..20
        assert_eq!(interpolated_value(&times, &values, 1.5), 30.0); // lerp 20..40
        assert_eq!(interpolated_value(&times, &values, 1.0), 20.0); // exact interior knot
        assert_eq!(interpolated_value(&times, &values, 0.0), 10.0); // exact first knot
        assert_eq!(interpolated_value(&times, &values, 2.0), 40.0); // exact last knot
        assert_eq!(interpolated_value(&times, &values, -1.0), 10.0); // clamp low
        assert_eq!(interpolated_value(&times, &values, 5.0), 40.0); // clamp high
    }

    #[test]
    fn interpolated_single_and_empty() {
        assert_eq!(interpolated_value(&[], &[], 3.0), 0.0);
        assert_eq!(interpolated_value(&[5.0], &[7.0], 3.0), 7.0); // t below the lone knot
        assert_eq!(interpolated_value(&[5.0], &[7.0], 9.0), 7.0); // t above the lone knot
        assert_eq!(interpolated_value(&[5.0], &[7.0], 5.0), 7.0); // t on the lone knot
    }

    #[test]
    fn hinted_interpolated_and_constant_match_unhinted_bit_for_bit() {
        let times: Vec<f64> = (0..64).map(|i| (i as f64) * 1.3 + (i as f64).sqrt()).collect();
        let values: Vec<f64> = (0..64).map(|i| (i as f64 * 0.37).sin() * 3.0 + 1.0).collect();

        // Build a query sequence covering forward RK4-like stage progression,
        // exact knots, backward sweeps, out-of-bounds clamps, and non-monotonic jumps.
        let mut queries = vec![-10.0, times[0], times[0] + 1e-6];
        let mut t = times[0];
        let dt = 0.25;
        while t <= *times.last().unwrap() + 1.0 {
            queries.push(t);
            queries.push(t + 0.5 * dt);
            queries.push(t + 0.5 * dt);
            queries.push(t + dt);
            t += dt;
        }
        // Exact knots forward and backward.
        for &tk in &times {
            queries.push(tk);
        }
        for &tk in times.iter().rev() {
            queries.push(tk);
            queries.push(tk - 1e-9);
            queries.push(tk + 1e-9);
        }
        // Pseudo-random jumps across the full domain and clamps.
        let mut x = 123456789u64;
        for _ in 0..200 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let frac = ((x >> 11) as f64) / ((1u64 << 53) as f64);
            queries.push(-5.0 + frac * (*times.last().unwrap() + 15.0));
        }

        let mut h_interp = 0usize;
        let mut h_const = 0usize;
        for &q in &queries {
            let got_i = interpolated_value_hinted(&times, &values, q, &mut h_interp);
            let want_i = interpolated_value(&times, &values, q);
            assert_eq!(
                got_i.to_bits(),
                want_i.to_bits(),
                "interpolated_value_hinted diverged at t={q}: {got_i} vs {want_i}"
            );

            let got_c = constant_value_hinted(&times, &values, q, &mut h_const);
            let want_c = constant_value(&times, &values, q);
            assert_eq!(
                got_c.to_bits(),
                want_c.to_bits(),
                "constant_value_hinted diverged at t={q}: {got_c} vs {want_c}"
            );
        }

        // Edge cases: empty and single-knot tables with arbitrary stale hint.
        let mut stale = 99usize;
        assert_eq!(interpolated_value_hinted(&[], &[], 3.0, &mut stale), 0.0);
        assert_eq!(constant_value_hinted(&[], &[], 3.0, &mut stale), 0.0);
        assert_eq!(interpolated_value_hinted(&[5.0], &[7.0], 3.0, &mut stale), 7.0);
        assert_eq!(constant_value_hinted(&[5.0], &[7.0], 9.0, &mut stale), 7.0);
    }
}
