//! Pre-resolved expression trees for hot-path evaluation.
//!
//! `ResolvedExpr` mirrors `ir::expr::Expr` but replaces all string-keyed
//! lookups (param names, compartment names, time function names, table names)
//! with pre-resolved `usize` indices. Constructed once at `CompiledModel::new()`
//! time, evaluated billions of times in the inference inner loop.
//!
//! The resolver (`resolve_expr`) validates all names against the model's index
//! maps, surfacing errors at model construction. The evaluator (`eval_resolved`)
//! returns `f64`, not `Result`: no HashMap probes, just array indexing. A
//! degenerate or out-of-range evaluation returns NaN, which the caller's rate
//! check turns into a typed error.

use std::cell::RefCell;
use std::collections::HashMap;

use ir::expr::{BinOp, Expr, UnOp};
use ir::deriv::{CompGradMap, DerivEntry, FlowGradMap, UnsupportedReason};
use ir::table::OobPolicy;

use crate::error::SimError;
use crate::propensity::EvalCtx;

// ── Resolved expression tree ─────────────────────────────────────────────────

/// Pre-resolved expression. All string lookups replaced by `usize` indices.
#[derive(Debug, Clone)]
pub enum ResolvedExpr {
    Const(f64),
    /// Index into `params[]`.
    Param(usize),
    /// Local integer compartment index → `int_s.counts[i] as f64`.
    IntPop(usize),
    /// Local real compartment index → `real_s.values[i]`.
    RealPop(usize),
    /// Sum of integer compartments by local index (common fast path).
    IntPopSum(Vec<usize>),
    /// Sum mixing integer and real compartments (rare — stratified models
    /// that combine integer and real compartments in a single `pop_sum`).
    MixedPopSum {
        int_indices: Vec<usize>,
        real_indices: Vec<usize>,
    },
    Time,
    Dt,  // the runtime integrator step
    BinOp {
        op: BinOp,
        left: Box<ResolvedExpr>,
        right: Box<ResolvedExpr>,
    },
    UnOp {
        op: UnOp,
        arg: Box<ResolvedExpr>,
    },
    Cond {
        pred: Box<ResolvedExpr>,
        then_: Box<ResolvedExpr>,
        else_: Box<ResolvedExpr>,
    },
    /// Index into `time_func_cache[]`.
    TimeFunc(usize),
    /// Basis function `index` of the spline forcing `time_func_cache[tf]`, at
    /// that forcing's own evaluation time. Appears in gradient expressions
    /// only.
    ForcingBasis { tf: usize, index: u32, space: ir::expr::BasisSpace },
    /// Table index + resolved sub-expression for the lookup index.
    TableLookup {
        table_idx: usize,
        /// Cached OOB policy (avoids indirection through model at eval time).
        oob: OobPolicy,
        /// Cached table length.
        table_len: usize,
        index: Box<ResolvedExpr>,
    },
    /// Returns `ctx.projected` (observation likelihood context only).
    Projected,
    /// Per-observation auxiliary data column referenced by name (e.g. a binomial
    /// denominator `n = tested`). Reads `ctx.aux` by name; observation
    /// likelihood context only.
    ObsColumnRef(String),
    /// Stream-local accumulated flow binding referenced by slot index into
    /// `ctx.obs_flows` (in the stream's declared `bindings` order). Observation
    /// context only; panics if evaluated without `ctx.obs_flows` or out of bounds.
    ObsFlowRef(usize),
    /// Dimensional escape; transparent at eval time (identity over
    /// `inner`). The asserted dimension is not stored here: the compiler's
    /// dimension checker has already consumed it.
    UncheckedDim { inner: Box<ResolvedExpr> },
    /// n-ary sum over already-resolved terms. Evaluated as a left-fold to
    /// match the OCaml Add-chain order bit-for-bit.
    Reduce(Vec<ResolvedExpr>),
    /// Reference to a model-level binding (a hoisted `let`) by slot, evaluated
    /// from `ctx.model.resolved.bindings[slot]`, memoized within one
    /// propensity-vector evaluation by the binding cache below.
    BindingRef(usize),
    /// Reference to a model-level per-eval binding by slot: a body of
    /// parameters, tables and constants only, hoisted out of the integration
    /// loop by the compiler's loop-invariant code motion (LICM) pass, which is
    /// the only producer. Read from the staged scratch `ctx.per_eval` when the
    /// caller provides one, otherwise evaluated on demand from
    /// `ctx.model.resolved.per_eval_bindings[slot]`.
    PerEvalRef(usize),
}

/// Returns true if the expression references compartment state (Pop, PopSum),
/// directly or through a hoisted binding body in `bindings`
/// (`resolved.bindings`, slot order). Used to check whether an expression can
/// be evaluated at a fixed state or needs per-particle evaluation.
///
/// A `BindingRef` is followed into its body rather than assumed state-derived:
/// the compiler also hoists a parameter-free constant `let` (`let s2 = 0.08
/// 'days`) into a binding, and treating every binding as state made such a
/// constant read as compartment state at every call site of this check.
/// Evaluating a `BindingRef` outside the propensity cache recomputes its body
/// on demand (`eval_resolved`), so a state-free body is exact at any state.
pub fn references_state(expr: &ResolvedExpr, bindings: &[ResolvedExpr]) -> bool {
    let read = |e: &ResolvedExpr| references_state(e, bindings);
    match expr {
        ResolvedExpr::IntPop(_)
        | ResolvedExpr::RealPop(_)
        | ResolvedExpr::IntPopSum(_)
        | ResolvedExpr::MixedPopSum { .. } => true,
        ResolvedExpr::BinOp { left, right, .. } => read(left) || read(right),
        ResolvedExpr::UnOp { arg, .. } => read(arg),
        ResolvedExpr::Cond { pred, then_, else_ } => read(pred) || read(then_) || read(else_),
        ResolvedExpr::TableLookup { index, .. } => read(index),
        ResolvedExpr::UncheckedDim { inner } => read(inner),
        ResolvedExpr::Reduce(terms) => terms.iter().any(read),
        // Bindings are topologically ordered (a body references only earlier
        // slots), so this recursion terminates. A slot outside `bindings` is
        // treated as state, the conservative answer.
        ResolvedExpr::BindingRef(slot) => bindings.get(*slot).is_none_or(read),
        // Per-eval bindings never reference state: `CompiledModel::new` rejects
        // any state (or time-varying) reference via `per_eval_staging_violation`.
        ResolvedExpr::PerEvalRef(_) => false,
        _ => false,
    }
}

/// The local index of the first real (ODE) compartment `expr` reads — directly
/// (`RealPop`, the real members of a `MixedPopSum`) or through a hoisted
/// binding body in `bindings` (`ctx.model.resolved.bindings`) — or `None` if it
/// reads no real state. The real-state sibling of [`references_state`].
///
/// The observation value path evaluates projections against a real state that
/// is never written, so this is what refuses such a projection. The match is
/// exhaustive on purpose: a new variant must be classified here.
pub fn first_real_state_read(expr: &ResolvedExpr, bindings: &[ResolvedExpr]) -> Option<usize> {
    let read = |e: &ResolvedExpr| first_real_state_read(e, bindings);
    match expr {
        ResolvedExpr::RealPop(local) => Some(*local),
        ResolvedExpr::MixedPopSum { real_indices, .. } => real_indices.first().copied(),
        ResolvedExpr::BinOp { left, right, .. } => read(left).or_else(|| read(right)),
        ResolvedExpr::UnOp { arg, .. } => read(arg),
        ResolvedExpr::Cond { pred, then_, else_ } =>
            read(pred).or_else(|| read(then_)).or_else(|| read(else_)),
        ResolvedExpr::TableLookup { index, .. } => read(index),
        ResolvedExpr::UncheckedDim { inner } => read(inner),
        ResolvedExpr::Reduce(terms) => terms.iter().find_map(read),
        // Bindings are topologically ordered (a body references only earlier
        // slots), so this recursion terminates.
        ResolvedExpr::BindingRef(slot) => bindings.get(*slot).and_then(read),
        // Per-eval bindings are param/table-only (`per_eval_staging_violation`).
        ResolvedExpr::PerEvalRef(_)
        | ResolvedExpr::Const(_)
        | ResolvedExpr::Param(_)
        | ResolvedExpr::IntPop(_)
        | ResolvedExpr::IntPopSum(_)
        | ResolvedExpr::Time
        | ResolvedExpr::Dt
        | ResolvedExpr::TimeFunc(_)
        | ResolvedExpr::ForcingBasis { .. }
        | ResolvedExpr::Projected
        | ResolvedExpr::ObsColumnRef(_)
        | ResolvedExpr::ObsFlowRef(_) => None,
    }
}

/// The per-eval staging contract, checked in Rust as well as in the OCaml LICM
/// pass (`licm.ml is_invariant`). The body of per-eval binding `slot` is staged
/// once per θ-stable span (`stage_per_eval`, against empty compartment states)
/// and then read every substep, and `eval_per_eval_scratch` lends body `slot`
/// only the already-filled prefix `&scratch[..slot]`. So the body must be both:
///   - loop-invariant: a function of parameters, tables, and constants only; and
///   - topologically ordered: any `PerEvalRef` it contains must point to a
///     strictly earlier slot (`< slot`).
///
/// Returns `Some(kind)` naming the first node that breaks the contract, or `None`
/// if the body is well-formed.
///
/// The invariance half is strictly stronger than [`references_state`]: it rejects
/// time-varying nodes (`Time` / `Dt` / `TimeFunc`) as well as compartment state.
/// A state-referencing body would panic on the empty staging state
/// (`IntState::new(0)`, index out of bounds); a time-varying one would be
/// staged at one time and read, wrong, at every later substep. The ordering
/// half closes the same panic class from the other direction: a forward or
/// self `PerEvalRef(slot' >= slot)` reads an unfilled scratch slot (staged
/// path) or recurses forever (on-demand fallback). The match is exhaustive on
/// purpose: a new `ResolvedExpr` variant must be classified here, not silently
/// treated as well-formed.
pub fn per_eval_staging_violation(expr: &ResolvedExpr, slot: usize) -> Option<&'static str> {
    match expr {
        // Invariant leaves: constant for the whole span once θ is bound.
        ResolvedExpr::Const(_) | ResolvedExpr::Param(_) => None,
        // An earlier per-eval binding is itself well-formed by this same check;
        // a forward or self reference breaks the topological staging order.
        ResolvedExpr::PerEvalRef(other) if *other >= slot => {
            Some("a forward or cyclic per-eval reference")
        }
        ResolvedExpr::PerEvalRef(_) => None,
        ResolvedExpr::TableLookup { index, .. } => per_eval_staging_violation(index, slot),

        // Compartment state: would panic on the empty staging state.
        ResolvedExpr::IntPop(_)
        | ResolvedExpr::RealPop(_)
        | ResolvedExpr::IntPopSum(_)
        | ResolvedExpr::MixedPopSum { .. } => Some("compartment state (Pop / PopSum)"),
        // A hoisted binding is refused without inspecting its body.
        ResolvedExpr::BindingRef(_) => Some("a state-derived binding"),

        // Time-varying: would be staged at one time and read at every later
        // substep.
        ResolvedExpr::Time => Some("simulation time (t)"),
        ResolvedExpr::Dt => Some("the integrator step (dt)"),
        ResolvedExpr::TimeFunc(_) => Some("a forcing (time-function)"),
        ResolvedExpr::ForcingBasis { .. } => Some("a forcing basis function"),

        // Observation-context only, never valid in the dynamics.
        ResolvedExpr::Projected => Some("the observation projection"),
        ResolvedExpr::ObsColumnRef(_) => Some("an observation data column"),
        ResolvedExpr::ObsFlowRef(_) => Some("an observation flow binding"),

        // Compound: well-formed iff every child is.
        ResolvedExpr::BinOp { left, right, .. } => per_eval_staging_violation(left, slot)
            .or_else(|| per_eval_staging_violation(right, slot)),
        ResolvedExpr::UnOp { arg, .. } => per_eval_staging_violation(arg, slot),
        ResolvedExpr::Cond { pred, then_, else_ } => per_eval_staging_violation(pred, slot)
            .or_else(|| per_eval_staging_violation(then_, slot))
            .or_else(|| per_eval_staging_violation(else_, slot)),
        ResolvedExpr::UncheckedDim { inner } => per_eval_staging_violation(inner, slot),
        ResolvedExpr::Reduce(terms) => {
            terms.iter().find_map(|t| per_eval_staging_violation(t, slot))
        }
    }
}

// ── Resolution context ───────────────────────────────────────────────────────

/// Borrows all index maps needed to resolve an `Expr` → `ResolvedExpr`.
/// Constructed once during `CompiledModel::new()`.
pub struct ResolveCtx<'a> {
    pub comp_index: &'a HashMap<String, usize>,
    pub param_index: &'a HashMap<String, usize>,
    pub time_func_index: &'a HashMap<String, usize>,
    pub table_index: &'a HashMap<String, usize>,
    pub global_to_int: &'a [Option<usize>],
    pub global_to_real: &'a [Option<usize>],
    /// Per-table: (oob_policy, cached_values_len).
    pub table_meta: &'a [(OobPolicy, usize)],
    /// Model-level binding name → slot. `BindingRef(name)` resolves to
    /// `ResolvedExpr::BindingRef(slot)`, like Param/Pop/TableLookup.
    pub binding_index: &'a HashMap<String, usize>,
    /// Per-eval binding name → slot. `PerEvalRef(name)` resolves to
    /// `ResolvedExpr::PerEvalRef(slot)`.
    pub per_eval_index: &'a HashMap<String, usize>,
    /// Model constant name → value. `ConstRef(name)` resolves to
    /// `ResolvedExpr::Const(value)`: a constant is a literal by another name.
    pub const_values: &'a HashMap<String, f64>,
    /// Stream-local accumulated flow binding name → slot index (`0..bindings.len()`).
    /// `Some` only while resolving a `FlowBindings` observation stream's `projected`,
    /// `projection_flow_grad`, `projection_state_grad`, or `likelihood`; `None` elsewhere.
    pub obs_flow_index: Option<&'a HashMap<String, usize>>,
}

/// Resolve an `Expr` tree into a `ResolvedExpr` tree.
///
/// All name-not-found errors surface here at model construction time.
/// The resulting `ResolvedExpr` can be evaluated infallibly.
pub fn resolve_expr(expr: &Expr, ctx: &ResolveCtx<'_>) -> Result<ResolvedExpr, SimError> {
    match expr {
        Expr::Const(c) => Ok(ResolvedExpr::Const(c.value)),
        // A unit literal is a constant; its dimension was consumed by the
        // compiler's dimension checker.
        Expr::UnitLiteral(w) => Ok(ResolvedExpr::Const(w.unit_literal.value)),

        Expr::ConstRef(c) => {
            let v = *ctx.const_values.get(c.const_ref.as_str())
                .ok_or_else(|| SimError::UnknownConstant(c.const_ref.clone()))?;
            Ok(ResolvedExpr::Const(v))
        }

        Expr::Param(p) => {
            let idx = *ctx.param_index.get(p.param.as_str())
                .ok_or_else(|| SimError::UnknownParameter(p.param.clone()))?;
            Ok(ResolvedExpr::Param(idx))
        }

        Expr::Pop(p) => {
            let global = *ctx.comp_index.get(p.pop.as_str())
                .ok_or_else(|| SimError::UnknownCompartment(p.pop.clone()))?;
            if let Some(local) = ctx.global_to_int[global] {
                Ok(ResolvedExpr::IntPop(local))
            } else if let Some(local) = ctx.global_to_real[global] {
                Ok(ResolvedExpr::RealPop(local))
            } else {
                Err(SimError::UnknownCompartment(p.pop.clone()))
            }
        }

        Expr::PopSum(ps) => {
            let mut int_indices = Vec::new();
            let mut real_indices = Vec::new();
            for name in &ps.pop_sum {
                let global = *ctx.comp_index.get(name.as_str())
                    .ok_or_else(|| SimError::UnknownCompartment(name.clone()))?;
                if let Some(local) = ctx.global_to_int[global] {
                    int_indices.push(local);
                } else if let Some(local) = ctx.global_to_real[global] {
                    real_indices.push(local);
                }
            }
            if real_indices.is_empty() {
                Ok(ResolvedExpr::IntPopSum(int_indices))
            } else {
                Ok(ResolvedExpr::MixedPopSum { int_indices, real_indices })
            }
        }

        Expr::Time(_) => Ok(ResolvedExpr::Time),
        Expr::Dt(_)   => Ok(ResolvedExpr::Dt),

        Expr::BinOp(w) => {
            let left = resolve_expr(&w.bin_op.left, ctx)?;
            let right = resolve_expr(&w.bin_op.right, ctx)?;
            Ok(ResolvedExpr::BinOp {
                op: w.bin_op.op.clone(),
                left: Box::new(left),
                right: Box::new(right),
            })
        }

        Expr::UnOp(w) => {
            let arg = resolve_expr(&w.un_op.arg, ctx)?;
            Ok(ResolvedExpr::UnOp {
                op: w.un_op.op.clone(),
                arg: Box::new(arg),
            })
        }

        Expr::Cond(w) => {
            let pred = resolve_expr(&w.cond.pred, ctx)?;
            let then_ = resolve_expr(&w.cond.then, ctx)?;
            let else_ = resolve_expr(&w.cond.else_, ctx)?;
            Ok(ResolvedExpr::Cond {
                pred: Box::new(pred),
                then_: Box::new(then_),
                else_: Box::new(else_),
            })
        }

        Expr::TimeFunc(w) => {
            let idx = *ctx.time_func_index.get(w.time_func.name.as_str())
                .ok_or_else(|| SimError::UnknownTimeFunction(w.time_func.name.clone()))?;
            Ok(ResolvedExpr::TimeFunc(idx))
        }

        // The target's kind and the index range are checked against the IR by
        // `ir::validate` (the resolution context carries no forcing kinds);
        // evaluation of an invalid target is NaN, never a panic.
        Expr::ForcingBasis(w) => {
            let tf = *ctx.time_func_index.get(w.forcing_basis.name.as_str())
                .ok_or_else(|| SimError::UnknownTimeFunction(w.forcing_basis.name.clone()))?;
            Ok(ResolvedExpr::ForcingBasis { tf, index: w.forcing_basis.index, space: w.forcing_basis.space })
        }

        Expr::TableLookup(w) => {
            let table_idx = *ctx.table_index.get(w.table_lookup.table.as_str())
                .ok_or_else(|| SimError::UnknownTable(w.table_lookup.table.clone()))?;
            if w.table_lookup.indices.len() != 1 {
                return Err(SimError::TableLookup(format!(
                    "table '{}' requires exactly 1 index, got {}",
                    w.table_lookup.table, w.table_lookup.indices.len()
                )));
            }
            let index = resolve_expr(&w.table_lookup.indices[0], ctx)?;
            let (oob, table_len) = &ctx.table_meta[table_idx];
            Ok(ResolvedExpr::TableLookup {
                table_idx,
                oob: oob.clone(),
                table_len: *table_len,
                index: Box::new(index),
            })
        }

        Expr::Projected(_) => Ok(ResolvedExpr::Projected),

        Expr::ObsColumnRef(w) => {
            // Resolved by name at eval against `ctx.aux` (filled per
            // observation by the scoring loop) — no index map to consult here.
            Ok(ResolvedExpr::ObsColumnRef(w.obs_column_ref.clone()))
        }

        Expr::ObsFlowRef(w) => {
            let slot = ctx
                .obs_flow_index
                .and_then(|m| m.get(w.obs_flow_ref.as_str()).copied())
                .ok_or_else(|| SimError::Validation(format!(
                    "observation flow binding '{}' referenced outside its enclosing \
                     FlowBindings observation stream (or not declared in that stream)",
                    w.obs_flow_ref
                )))?;
            Ok(ResolvedExpr::ObsFlowRef(slot))
        }

        // Deliberately not given a `ResolvedExpr` counterpart. An anchor has no
        // value until a run binds its data, so the only correct thing to do at
        // resolution is refuse; a resolved form would create a second place
        // that could quietly produce a number.
        Expr::ObsAnchor(w) => Err(SimError::Validation(format!(
            "an unresolved observation anchor ({}) reached expression resolution. \
             Anchors are substituted by the runtime resolver before compile, and \
             CompiledModel::new refuses a model that still carries one — reaching \
             here means a path built a compiled model without resolving first",
            w.obs_anchor
        ))),

        Expr::UncheckedDim(w) => {
            let inner = resolve_expr(&w.unchecked_dim.inner, ctx)?;
            Ok(ResolvedExpr::UncheckedDim { inner: Box::new(inner) })
        }
        Expr::Reduce(w) => {
            let terms = w.reduce.iter()
                .map(|e| resolve_expr(e, ctx))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ResolvedExpr::Reduce(terms))
        }
        Expr::BindingRef(w) => {
            let slot = *ctx.binding_index.get(w.binding_ref.as_str())
                .ok_or_else(|| SimError::Validation(
                    format!("reference to unknown binding '{}'", w.binding_ref)))?;
            Ok(ResolvedExpr::BindingRef(slot))
        }
        Expr::PerEvalRef(w) => {
            let slot = *ctx.per_eval_index.get(w.per_eval_ref.as_str())
                .ok_or_else(|| SimError::Validation(
                    format!("reference to unknown per-eval binding '{}'", w.per_eval_ref)))?;
            Ok(ResolvedExpr::PerEvalRef(slot))
        }
    }
}

// ── Binding evaluation cache ─────────────────────────────────────────────────
//
// A hoisted binding (`N[l]`, `I_agg[l]`, …) is referenced once per destination
// stratum, so a spatial model reads each one many times per evaluation, and
// `BindingRef` would otherwise re-evaluate its body on every reference. Within
// one propensity-vector evaluation (a single state snapshot) a binding's value
// is constant, so it is memoized: computed once per state, reused across all
// rate trees.
//
// Correctness:
// - thread-local: PF/PGAS parallelise across particles; each worker owns its
//   cache, so there is no cross-particle aliasing.
// - `active` only inside a `CacheScope`: the cache holds one state's values.
//   Observation-likelihood and gradient evals run at other states and outside
//   this scope, so they fall through to on-demand eval, byte-identical to
//   uncached evaluation.
// - O(1) invalidation: a generation counter bumped per `CacheScope::enter`; a
//   slot is fresh iff its stamp equals the current generation.
//
// `tests/gate_binding_cache_ab.rs` asserts that cache on and cache off give
// identical trajectories.

#[derive(Default)]
struct BindingCache {
    val:    Vec<f64>,
    stamp:  Vec<u32>,
    gen:    u32,
    active: bool,
    /// Lifetime hit count on this thread. Read by the A/B gate to prove the
    /// cache actually served hits (else byte-identity proves nothing). Not used
    /// on the hot path beyond a single increment per hit.
    hits:   u64,
}

thread_local! {
    static BINDING_CACHE: RefCell<BindingCache> = RefCell::new(BindingCache::default());
}

thread_local! {
    /// The most recent out-of-range table lookup hit by the infallible fast
    /// evaluator on this thread, as `(table_idx, index, len)`. `eval_resolved`
    /// returns `f64`, not `Result`, so on an out-of-range index it records the
    /// offending lookup here and returns `f64::NAN`. The NaN propagates to the
    /// `Result`-returning rate check (`propensity::guard_propensity`), whose
    /// callers clear this before each rate and which, when a rate is not
    /// finite, reads it to report a `SimError::TableLookup` naming the table,
    /// index and length rather than a generic `NumericalCollapse`, as a
    /// per-particle error rather than a process-wide panic. Per-thread,
    /// matching the particle-parallel PF/PGAS model (each worker owns its
    /// cell).
    static LAST_TABLE_OOB: std::cell::Cell<Option<(usize, i64, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Clear this thread's pending table-OOB record. Called before each rate is
/// evaluated, so an out-of-range lookup from an earlier evaluation is never
/// attributed to a later one.
#[inline]
pub fn clear_table_oob() {
    LAST_TABLE_OOB.with(|c| c.set(None));
}

/// Take (read and clear) this thread's pending table-OOB record. The rate
/// check calls this when a rate is not finite, to build a named
/// `SimError::TableLookup`. Returns `(table_idx, floored_index, table_len)`.
#[inline]
pub fn take_table_oob() -> Option<(usize, i64, usize)> {
    LAST_TABLE_OOB.with(|c| c.take())
}

/// The value the infallible evaluators (`eval_resolved` and the flat bytecode)
/// give a degenerate operation: one with no defined value, such as a division
/// by zero or the logarithm of a non-positive.
///
/// `count`, the operation's [`crate::eval_stats`] counter, is incremented on
/// every such evaluation, under either setting. Under `allow`
/// (`EvalSettings::allow_degenerate_rates`) the value is `0.0`. Otherwise it
/// is NaN, which the rate guard (`propensity::guard_propensity`) refuses when
/// it reaches the rate.
///
/// `min`, `max`, the comparisons, a condition's predicate and a table index
/// each give NaN for a NaN operand, where the `f64` operations would give a
/// number, so the NaN reaches the value of the whole expression. The
/// count is kept without the setting because an expression that is not a rate
/// has no guard, and these evaluators cannot return an error, so there the
/// count is the only record. A NaN that later operations propagate is counted
/// again at each one that tests its result (`exp(x / 0)` counts the division
/// and the `exp`). `eval_expr` returns an error instead and counts only what
/// it coerces (`propensity::collapse`).
///
/// Out of line and cold: a caller's defined-value path carries only the branch
/// to here.
#[cold]
#[inline(never)]
pub(crate) fn degenerate(allow: bool, count: fn()) -> f64 {
    count();
    if allow {
        0.0
    } else {
        f64::NAN
    }
}

#[inline]
fn record_table_oob(table_idx: usize, index: i64, len: usize) {
    LAST_TABLE_OOB.with(|c| c.set(Some((table_idx, index, len))));
}

thread_local! {
    /// Per-thread test/bench override of the cache state. `None` → fall through
    /// to the model's own setting (`EvalSettings::no_binding_cache`).
    static CACHE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the binding cache is off for an evaluation of `model`: the
/// per-thread override (set by the A/B gate) when there is one, so cache-on and
/// cache-off can be compared in one process; otherwise the model's own
/// `EvalSettings::no_binding_cache` (`CAMDL_NO_BINDING_CACHE`, which the
/// command-line crate reads; this library reads no environment variable).
pub(crate) fn binding_cache_disabled(model: &crate::CompiledModel) -> bool {
    if let Some(off) = CACHE_OVERRIDE.with(|c| c.get()) {
        return off;
    }
    model.eval.no_binding_cache
}

/// Test/bench hook: force the binding cache off (`true`) or on (`false`) for the
/// current thread, overriding the process default. The A/B gate uses it to
/// run cache-on and cache-off in one process and assert byte-identity.
pub fn set_binding_cache_disabled(off: bool) {
    CACHE_OVERRIDE.with(|c| c.set(Some(off)));
}

/// Test/bench hook: read and reset this thread's cumulative binding-cache hit
/// count. The A/B gate calls it after a cache-on run to assert hits > 0 (the
/// cache served reuse — so byte-identity is a non-vacuous claim).
///
/// Counts both caches: the tree walk's `BINDING_CACHE` (used under
/// `CAMDL_EVAL_UNRESOLVED` and by the ODE derivative path) and the flat
/// evaluator's per-thread `FlatCache` (the default propensity path).
pub fn take_binding_cache_hits() -> u64 {
    let tree = BINDING_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        let n = c.hits;
        c.hits = 0;
        n
    });
    tree.wrapping_add(crate::propensity::take_flat_binding_cache_hits())
}

/// RAII scope that activates the binding cache for one propensity-vector
/// evaluation of a model. `enter` bumps the generation (invalidating the prior
/// state's values) and marks the cache active, unless the cache is off for
/// that model ([`binding_cache_disabled`]); `Drop` deactivates what `enter`
/// activated, so any eval outside the propensity loop never reads a stale
/// value.
pub struct CacheScope {
    active: bool,
}

impl CacheScope {
    #[inline]
    pub fn enter(model: &crate::CompiledModel) -> Self {
        let n_bindings = model.resolved.bindings.len();
        let active = !binding_cache_disabled(model);
        if active {
            BINDING_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.val.len() != n_bindings {
                    c.val = vec![0.0; n_bindings];
                    c.stamp = vec![0; n_bindings];
                    c.gen = 0;
                }
                c.gen = c.gen.wrapping_add(1);
                if c.gen == 0 {
                    // Generation wrapped: clear stamps so no stale slot aliases gen 0.
                    c.stamp.iter_mut().for_each(|s| *s = 0);
                    c.gen = 1;
                }
                c.active = true;
            });
        }
        CacheScope { active }
    }
}

impl Drop for CacheScope {
    #[inline]
    fn drop(&mut self) {
        if self.active {
            BINDING_CACHE.with(|c| c.borrow_mut().active = false);
        }
    }
}

// ── Infallible evaluator ─────────────────────────────────────────────────────

/// Evaluate a pre-resolved expression. Returns `f64`, not `Result`: all name
/// validation happened at resolve time, and a degenerate operation or an
/// out-of-range table lookup returns NaN (0.0 for the degenerate operations
/// under `allow_degenerate_rates`) for the caller's rate check to report.
#[inline]
pub fn eval_resolved(expr: &ResolvedExpr, ctx: &EvalCtx<'_>) -> f64 {
    match expr {
        ResolvedExpr::Const(v) => *v,

        ResolvedExpr::Param(idx) => ctx.params[*idx],

        ResolvedExpr::IntPop(local) => match ctx.int_float_override {
            Some(f) => f[*local],
            None => ctx.int_s.counts[*local] as f64,
        },

        ResolvedExpr::RealPop(local) => ctx.real_s.values[*local],

        ResolvedExpr::IntPopSum(indices) => match ctx.int_float_override {
            Some(f) => indices.iter().map(|&i| f[i]).sum(),
            None => indices.iter().map(|&i| ctx.int_s.counts[i] as f64).sum(),
        },

        ResolvedExpr::MixedPopSum { int_indices, real_indices } => {
            let int_sum: f64 = match ctx.int_float_override {
                Some(f) => int_indices.iter().map(|&i| f[i]).sum(),
                None => int_indices.iter().map(|&i| ctx.int_s.counts[i] as f64).sum(),
            };
            let real_sum: f64 = real_indices.iter().map(|&i| ctx.real_s.values[i]).sum();
            int_sum + real_sum
        }

        ResolvedExpr::Time => ctx.t,
        ResolvedExpr::Dt   => ctx.dt,

        ResolvedExpr::BinOp { op, left, right } => {
            let a = eval_resolved(left, ctx);
            let b = eval_resolved(right, ctx);
            // eval_resolved returns f64, not Result. To match eval_expr's
            // typed error, the degenerate paths return NaN by default, and
            // the rate check downstream (`propensity::guard_propensity`)
            // turns a non-finite rate into SimError::NumericalCollapse.
            // Under `allow_degenerate_rates` they return 0.0 instead, EXCEPT
            // inside observation expressions (`ctx.in_observation == true`),
            // where `0 / 0` must always produce `NaN` so `FlowRatio` and
            // `FlowBindings` have identical observation semantics.
            let allow = ctx.model.eval.allow_degenerate_rates && !ctx.in_observation;
            match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => {
                    if b == 0.0 { degenerate(allow, crate::eval_stats::inc_div_by_zero) } else { a / b }
                }
                BinOp::Pow => {
                    let r = a.powf(b);
                    if r.is_nan() || r.is_infinite() {
                        degenerate(allow, crate::eval_stats::inc_pow_nan_inf)
                    } else { r }
                }
                BinOp::Mod => {
                    if b == 0.0 { degenerate(allow, crate::eval_stats::inc_div_by_zero) } else { a.rem_euclid(b) }
                }
                // `f64::min`, `f64::max` and a comparison give a number for a
                // NaN operand, which would hide a degenerate operation from the
                // rate guard, so a NaN operand makes them NaN.
                BinOp::Min | BinOp::Max | BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge
                    if a.is_nan() || b.is_nan() => f64::NAN,
                BinOp::Min => a.min(b),
                BinOp::Max => a.max(b),
                BinOp::Eq  => if a == b { 1.0 } else { 0.0 },
                BinOp::Neq => if a != b { 1.0 } else { 0.0 },
                BinOp::Lt  => if a <  b { 1.0 } else { 0.0 },
                BinOp::Gt  => if a >  b { 1.0 } else { 0.0 },
                BinOp::Le  => if a <= b { 1.0 } else { 0.0 },
                BinOp::Ge  => if a >= b { 1.0 } else { 0.0 },
            }
        }

        ResolvedExpr::UnOp { op, arg } => {
            let a = eval_resolved(arg, ctx);
            let allow = ctx.model.eval.allow_degenerate_rates && !ctx.in_observation;
            let result = match op {
                UnOp::Neg   => -a,
                UnOp::Exp   => a.exp(),
                // A logarithm of a non-positive and a square root of a
                // negative have no real value: NaN here, so the check below
                // coerces and counts them with every other undefined result.
                UnOp::Log   => if a > 0.0 { a.ln() } else { f64::NAN },
                UnOp::Sqrt  => if a >= 0.0 { a.sqrt() } else { f64::NAN },
                UnOp::Abs   => a.abs(),
                UnOp::Floor => a.floor(),
                UnOp::Ceil  => a.ceil(),
                UnOp::Sin   => a.sin(),
                UnOp::Cos   => a.cos(),
                UnOp::Tanh  => a.tanh(),
            };
            if result.is_nan() { degenerate(allow, crate::eval_stats::inc_unop_nan) } else { result }
        }

        // A NaN predicate selects neither branch: the condition is NaN, so a
        // degenerate operation in the predicate reaches the rate guard.
        ResolvedExpr::Cond { pred, then_, else_ } => {
            let p = eval_resolved(pred, ctx);
            if p > 0.0 {
                eval_resolved(then_, ctx)
            } else if p.is_nan() {
                f64::NAN
            } else {
                eval_resolved(else_, ctx)
            }
        }

        ResolvedExpr::TimeFunc(idx) => {
            // Apply the optional evaluation-time shift, uniform across every
            // forcing kind. This is the compiled/inference hot path
            // (PGAS/IF2/PF/ODE), so the shift must be applied here as well as
            // on the unresolved `eval_expr` path, or a lagged forcing would be
            // silently unshifted during inference. `lag` is already in model
            // time units.
            let tf = &ctx.model.time_func_cache[*idx];
            let t_eff = match &tf.lag {
                Some(lag) => ctx.t - eval_resolved(lag, ctx),
                None => ctx.t,
            };
            tf.value_at(t_eff, ctx)
        }

        // The same lag as the forcing's value, so ∂f/∂cₖ is taken at the time
        // the value is.
        ResolvedExpr::ForcingBasis { tf, index, space } => {
            let tf = &ctx.model.time_func_cache[*tf];
            let t_eff = match &tf.lag {
                Some(lag) => ctx.t - eval_resolved(lag, ctx),
                None => ctx.t,
            };
            tf.note_evaluated_at(t_eff);
            crate::propensity::eval_forcing_basis(&tf.kind, t_eff, *index as usize, *space)
        }

        ResolvedExpr::TableLookup { table_idx, oob, table_len, index } => {
            let cached = &ctx.model.table_values_cache[*table_idx];
            let raw = eval_resolved(index, ctx);
            // `NaN as i64` is 0, an in-range row, which would hide a
            // degenerate operation in the index from the rate guard.
            if raw.is_nan() {
                return f64::NAN;
            }
            let table_idx_val = raw.floor() as i64;
            let n = *table_len as i64;
            match oob {
                // Out-of-range table lookups fail loud: the index is a model
                // assertion ("never out of range"), and a violation is a model
                // bug, not something to silently clamp or wrap.
                //
                // This evaluator returns `f64` and is called from many hot
                // sites that do not return `Result` (the inference inner loop
                // among them), so it cannot `panic!` (one bad particle must
                // not crash the whole process) and cannot return `Result`
                // without changing those callers. Instead it records the
                // offending lookup on a thread-local (`LAST_TABLE_OOB`) and
                // returns NaN, which the rate check turns into a named
                // `SimError::TableLookup`, a per-particle error. A
                // compile-time-constant index out of range is rejected
                // earlier, by `ir::validate`
                // (`TableLookupConstantIndexOutOfRange`); this arm fires only
                // for a state- or parameter-dependent index. The unresolved
                // evaluator (`eval_expr`, propensity.rs) returns `Result` and
                // reports `SimError::TableLookup` for the same condition
                // directly (via `table_lookup()`).
                OobPolicy::Error => {
                    if table_idx_val < 0 || table_idx_val >= n {
                        crate::eval_stats::inc_table_oob();
                        record_table_oob(*table_idx, table_idx_val, *table_len);
                        return f64::NAN;
                    }
                    // Table values are `ResolvedExpr` (const or
                    // param-referencing); evaluate the selected entry.
                    eval_resolved(&cached[table_idx_val as usize], ctx)
                }
            }
        }

        ResolvedExpr::Projected => {
            // In observation likelihood context, projected is always Some.
            // Outside that context this variant does not appear: the resolver
            // produces it only from Expr::Projected, which appears only in
            // likelihood fields.
            ctx.projected.unwrap_or(0.0)
        }

        ResolvedExpr::ObsColumnRef(name) => {
            // Per-observation aux value, looked up by name in `ctx.aux` (filled
            // by the scoring loop). Only appears in a likelihood; outside that
            // context (no aux) it floors to 0.0, like `Projected`. A
            // referenced-but-absent aux is a binder error (the cell is a hole),
            // so this miss is not reached on the scored path.
            ctx.aux
                .and_then(|kvs| kvs.iter().find(|(k, _)| k == name).map(|(_, v)| *v))
                .unwrap_or(0.0)
        }

        ResolvedExpr::ObsFlowRef(slot) => {
            // Strict contract: never default a missing or out-of-bounds
            // flow-binding context to 0.0.
            let flows = ctx.obs_flows.expect(
                "internal error: ResolvedExpr::ObsFlowRef evaluated without ctx.obs_flows",
            );
            *flows.get(*slot).unwrap_or_else(|| {
                panic!(
                    "internal error: ResolvedExpr::ObsFlowRef({slot}) out of bounds (obs_flows len {})",
                    flows.len()
                )
            })
        }

        ResolvedExpr::UncheckedDim { inner } => {
            eval_resolved(inner, ctx)
        }
        // Left-fold (sum() seeds -0.0) → bit-identical to the OCaml
        // `((t0+t1)+…)` Add-chain (-0.0 + t0 == t0). Empty Reduce → -0.0.
        // NaN propagates naturally.
        ResolvedExpr::Reduce(terms) => terms.iter().map(|t| eval_resolved(t, ctx)).sum(),
        // Evaluate the binding's body. Bindings are topologically ordered (a
        // binding only references earlier ones), so this recursion terminates.
        ResolvedExpr::BindingRef(slot) => {
            // Memoized within one propensity-vector evaluation (see BindingCache).
            let hit = BINDING_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active && *slot < c.stamp.len() && c.stamp[*slot] == c.gen {
                    c.hits = c.hits.wrapping_add(1);
                    Some(c.val[*slot])
                } else {
                    None
                }
            });
            match hit {
                Some(v) => v,
                None => {
                    // The borrow is released before recursing: a binding body
                    // may reference earlier bindings, which re-enter this arm.
                    let v = eval_resolved(&ctx.model.resolved.bindings[*slot], ctx);
                    BINDING_CACHE.with(|c| {
                        let mut c = c.borrow_mut();
                        if c.active && *slot < c.val.len() {
                            c.val[*slot] = v;
                            c.stamp[*slot] = c.gen;
                        }
                    });
                    v
                }
            }
        }
        // A per-eval binding body is param/table/const-only and constant
        // within a θ-stable span. When the caller has staged it
        // (`ctx.per_eval == Some(scratch)`, filled once per span by
        // `eval_per_eval_scratch`), read the precomputed value by index. When
        // nothing is staged, evaluate the body on demand, which gives the same
        // value. Bodies are topologically ordered (a body references only
        // earlier slots), so the fallback recursion terminates; correctness
        // does not depend on staging.
        ResolvedExpr::PerEvalRef(slot) => match ctx.per_eval {
            Some(scratch) => scratch[*slot],
            None => eval_resolved(&ctx.model.resolved.per_eval_bindings[*slot], ctx),
        },
    }
}

/// Stage the per-eval bindings for one θ-stable span.
///
/// Evaluate every `model.resolved.per_eval_bindings[i]` once, in topological
/// order, into a scratch `Vec`. Each body is param/table/const-only
/// (`CompiledModel::new` refuses any other through
/// [`per_eval_staging_violation`]), so its value is constant for the whole span
/// the caller is about to loop over (one trajectory or likelihood eval at a
/// fixed θ). The caller lends the returned slice into every loop iteration via
/// `EvalCtx::per_eval`, turning each `PerEvalRef` into a single array index
/// instead of a re-evaluation of the body.
///
/// Body `i` may reference earlier slots (`< i`); we lend the already-filled
/// prefix `&scratch[..i]`, so those `PerEvalRef(j)` reads hit the staged value
/// rather than recursing. The scratch is owned by the caller and passed as
/// data; there is no shared mutable cache, so nothing can alias across
/// particles or serve a value computed at a different θ.
///
/// `t`/`dt` satisfy the one `EvalCtx` type but cannot be read by a per-eval body
/// (no `Time`/`Dt`/state/forcing/`BindingRef`), so their values do not affect the
/// result.
pub fn eval_per_eval_scratch(
    model: &crate::CompiledModel,
    params: &[f64],
    t: f64,
    dt: f64,
) -> Vec<f64> {
    let bindings = &model.resolved.per_eval_bindings;
    // A per-eval body reads no compartment or forcing state, so these empty
    // states are never indexed; they exist only to satisfy `EvalCtx`.
    let int_s = crate::state::IntState::new(0);
    let real_s = crate::state::RealState::new(0);
    let mut scratch: Vec<f64> = Vec::with_capacity(bindings.len());
    for i in 0..bindings.len() {
        let v = {
            let ctx = EvalCtx {
                model,
                int_s: &int_s,
                real_s: &real_s,
                params,
                t,
                dt,
                projected: None,
                aux: None,
                int_float_override: None,
                // Lend the prefix already filled, so `PerEvalRef(j<i)` reads the
                // staged value instead of recursing.
                per_eval: Some(&scratch[..i]),
            obs_flows: None, in_observation: false };
            eval_resolved(&bindings[i], &ctx)
        };
        scratch.push(v);
    }
    scratch
}

/// Tolerance for variance-allocation output row sums `|sum_s w_{i,s} - 1.0|`.
///
/// Matches the compiler's constant row-sum check (`E396`). No silent
/// normalization or repair is ever performed: rows outside `1 ± 1e-9` are
/// rejected explicitly.
pub const FRACTION_ROW_SUM_TOL: f64 = 1e-9;

/// Returns `Some(reason)` if `expr` references any node disallowed inside a
/// `JointGamma` intensity or variance-fraction expression (compartment state,
/// simulation time `t`, substep `dt`, forcings, or observation-context nodes),
/// directly or transitively through hoisted bindings.
pub fn first_disallowed_joint_noise_dep(
    expr: &ResolvedExpr,
    bindings: &[ResolvedExpr],
    per_eval_bindings: &[ResolvedExpr],
) -> Option<&'static str> {
    let check = |e: &ResolvedExpr| first_disallowed_joint_noise_dep(e, bindings, per_eval_bindings);
    match expr {
        ResolvedExpr::Const(_) | ResolvedExpr::Param(_) => None,
        ResolvedExpr::IntPop(_)
        | ResolvedExpr::RealPop(_)
        | ResolvedExpr::IntPopSum(_)
        | ResolvedExpr::MixedPopSum { .. } => Some("compartment state"),
        ResolvedExpr::Time => Some("simulation time `t`"),
        ResolvedExpr::Dt => Some("substep `dt`"),
        ResolvedExpr::TimeFunc(_) | ResolvedExpr::ForcingBasis { .. } => Some("a time-varying forcing"),
        ResolvedExpr::Projected => Some("`projected`"),
        ResolvedExpr::ObsColumnRef(_) => Some("an observation data column"),
        ResolvedExpr::ObsFlowRef(_) => Some("an observation flow binding"),
        ResolvedExpr::BinOp { left, right, .. } => check(left).or_else(|| check(right)),
        ResolvedExpr::UnOp { arg, .. } => check(arg),
        ResolvedExpr::Cond { pred, then_, else_ } => {
            check(pred).or_else(|| check(then_)).or_else(|| check(else_))
        }
        ResolvedExpr::TableLookup { index, .. } => check(index),
        ResolvedExpr::UncheckedDim { inner } => check(inner),
        ResolvedExpr::Reduce(terms) => terms.iter().find_map(check),
        ResolvedExpr::BindingRef(slot) => bindings
            .get(*slot)
            .map_or(Some("an out-of-range binding"), check),
        ResolvedExpr::PerEvalRef(slot) => per_eval_bindings
            .get(*slot)
            .map_or(Some("an out-of-range per-eval binding"), check),
    }
}

/// Validated intensity and component variance fractions for one
/// [`crate::compiled_model::CompiledJointGamma`] process at a fixed parameter
/// vector `θ`.
///
/// Private fields guarantee that downstream stepping code can only ever receive
/// an allocation checked by [`StagedJointGamma::evaluate`]: finite `intensity >= 0`,
/// every component fraction `w_s ∈ [0, 1]`, and every output row sum within
/// `1 ± FRACTION_ROW_SUM_TOL`.
#[derive(Debug, Clone)]
pub struct StagedJointGamma {
    intensity: f64,
    fractions: Vec<f64>,
    row_sums: Vec<f64>,
}

impl StagedJointGamma {
    /// Evaluate and validate a compiled joint-gamma process against `eval_ctx`.
    ///
    /// Evaluates `sigma_sq` and every component's `fraction` (including
    /// inactive components, so the declared allocation matrix is always
    /// validated as a whole). Fails with [`SimError::InvalidNoiseAllocation`]
    /// on any violated constraint; never clamps or renormalizes.
    pub fn evaluate(
        process: &crate::compiled_model::CompiledJointGamma,
        eval_ctx: &EvalCtx<'_>,
    ) -> Result<Self, SimError> {
        use crate::error::NoiseAllocationError;

        let intensity = eval_resolved(&process.sigma_sq, eval_ctx);
        if !intensity.is_finite() {
            return Err(SimError::InvalidNoiseAllocation {
                process: process.name.clone(),
                reason: NoiseAllocationError::NonFiniteIntensity { value: intensity },
            });
        }
        if intensity < 0.0 {
            return Err(SimError::InvalidNoiseAllocation {
                process: process.name.clone(),
                reason: NoiseAllocationError::NegativeIntensity { value: intensity },
            });
        }

        let mut fractions = Vec::with_capacity(process.components.len());
        let mut row_sums = vec![0.0_f64; process.outputs.len()];
        for comp in &process.components {
            let w = eval_resolved(&comp.fraction, eval_ctx);
            if !w.is_finite() {
                return Err(SimError::InvalidNoiseAllocation {
                    process: process.name.clone(),
                    reason: NoiseAllocationError::NonFiniteFraction {
                        component: comp.name.clone(),
                        value: w,
                    },
                });
            }
            if !(0.0..=1.0).contains(&w) {
                return Err(SimError::InvalidNoiseAllocation {
                    process: process.name.clone(),
                    reason: NoiseAllocationError::FractionOutOfRange {
                        component: comp.name.clone(),
                        value: w,
                    },
                });
            }
            fractions.push(w);
            for &driver in &comp.consumers {
                let local_i = driver - process.base_driver;
                row_sums[local_i] += w;
            }
        }

        for (i, &r) in row_sums.iter().enumerate() {
            if !r.is_finite() || (r - 1.0).abs() > FRACTION_ROW_SUM_TOL {
                return Err(SimError::InvalidNoiseAllocation {
                    process: process.name.clone(),
                    reason: NoiseAllocationError::RowSumMismatch {
                        output: process.output_names[i].clone(),
                        sum: r,
                    },
                });
            }
        }

        Ok(Self {
            intensity,
            fractions,
            row_sums,
        })
    }

    #[inline]
    pub fn intensity(&self) -> f64 {
        self.intensity
    }

    #[inline]
    pub fn fractions(&self) -> &[f64] {
        &self.fractions
    }

    #[inline]
    pub fn row_sums(&self) -> &[f64] {
        &self.row_sums
    }

    /// Implied symmetric correlation / variance-sharing matrix
    /// `R[i][j] = (Σ_{s: i,j ∈ consumers_s} w_s) / sqrt(r_i * r_j)`.
    pub fn implied_correlation_matrix(
        &self,
        process: &crate::compiled_model::CompiledJointGamma,
    ) -> Vec<Vec<f64>> {
        let n = process.outputs.len();
        let mut shared = vec![vec![0.0_f64; n]; n];
        for (c_idx, comp) in process.components.iter().enumerate() {
            let w = self.fractions[c_idx];
            for &di in &comp.consumers {
                let i = di - process.base_driver;
                for &dj in &comp.consumers {
                    let j = dj - process.base_driver;
                    shared[i][j] += w;
                }
            }
        }
        let mut corr = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            corr[i][i] = 1.0;
            for j in (i + 1)..n {
                let denom = (self.row_sums[i] * self.row_sums[j]).sqrt();
                let r = if denom > 0.0 {
                    (shared[i][j] / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                corr[i][j] = r;
                corr[j][i] = r;
            }
        }
        corr
    }
}

/// Per-parameter-vector staged values for a θ-stable execution span:
/// hoisted `per_eval_bindings` plus validated [`StagedJointGamma`] allocations
/// for every `JointGamma` noise process in declaration order.
///
/// Private fields ensure `joint_noise` can only come from [`StagedEval::evaluate`].
#[derive(Debug, Clone)]
pub struct StagedEval {
    bindings: Vec<f64>,
    joint_noise: Vec<StagedJointGamma>,
}

impl StagedEval {
    /// Stage per-eval bindings and evaluate/validate every `JointGamma` noise
    /// process once for `params`.
    ///
    /// Returns `Ok(None)` with zero allocation when the model has neither
    /// `per_eval_bindings` nor any `JointGamma` noise process.
    pub fn evaluate(
        model: &crate::CompiledModel,
        params: &[f64],
        t: f64,
        dt: f64,
    ) -> Result<Option<Self>, SimError> {
        let has_pe = !model.resolved.per_eval_bindings.is_empty();
        let has_jg = model.has_joint_gamma;
        if !has_pe && !has_jg {
            return Ok(None);
        }
        let bindings = if has_pe {
            eval_per_eval_scratch(model, params, t, dt)
        } else {
            Vec::new()
        };
        let joint_noise = if has_jg {
            let int_s = crate::state::IntState::new(model.int_local_to_global.len());
            let real_s = crate::state::RealState::new(model.real_local_to_global.len());
            let pe_ref = if bindings.is_empty() {
                None
            } else {
                Some(bindings.as_slice())
            };
            let ctx = EvalCtx {
                model,
                int_s: &int_s,
                real_s: &real_s,
                params,
                t,
                dt,
                projected: None,
                aux: None,
                int_float_override: None,
                per_eval: pe_ref,
            obs_flows: None, in_observation: false };
            let mut staged = Vec::new();
            for np in &model.noise_processes {
                if let crate::compiled_model::CompiledNoiseProcess::JointGamma(jg) = np {
                    staged.push(StagedJointGamma::evaluate(jg, &ctx)?);
                }
            }
            staged
        } else {
            Vec::new()
        };
        Ok(Some(Self {
            bindings,
            joint_noise,
        }))
    }

    #[inline]
    pub fn bindings(&self) -> Option<&[f64]> {
        if self.bindings.is_empty() {
            None
        } else {
            Some(self.bindings.as_slice())
        }
    }

    #[inline]
    pub fn joint_noise(&self) -> &[StagedJointGamma] {
        &self.joint_noise
    }
}

/// Convenience wrapper for [`StagedEval::evaluate`].
#[inline]
pub fn stage_eval(
    model: &crate::CompiledModel,
    params: &[f64],
    t: f64,
    dt: f64,
) -> Result<Option<StagedEval>, SimError> {
    StagedEval::evaluate(model, params, t, dt)
}

/// Stage the per-eval bindings for one θ-stable span, or `None` when the model
/// has no per-eval bindings (LICM off, or nothing hoistable). The backends and
/// inference methods call this at each θ-stable boundary: `Some` is computed
/// once and lent into the span's rate evals; `None` falls through to on-demand
/// eval. `t`/`dt` are inert (a per-eval body reads no `Time`/`Dt`).
#[inline]
pub fn stage_per_eval(
    model: &crate::CompiledModel,
    params: &[f64],
    t: f64,
    dt: f64,
) -> Option<Vec<f64>> {
    if model.resolved.per_eval_bindings.is_empty() {
        None
    } else {
        Some(eval_per_eval_scratch(model, params, t, dt))
    }
}

// ── Resolved derivative entries (obs/σ² gradient carriers) ───────────────────

/// Resolved analogue of [`ir::deriv::DerivEntry`]: one differentiable
/// argument's per-parameter gradient entry, carried into the runtime obs/σ²
/// gradient eval.
///
/// `Grad` holds the resolved `∂arg/∂param` expression, evaluated with the value
/// evaluator [`eval_resolved`], the same way `pgas_grad` consumes a
/// transition's `rate_grad`. `Unsupported` is carried (so the fit-time
/// gradient preflight, `cli/src/fit/coeff_guard.rs`, can read its `code` and
/// refuse the fit with that reason) but is not evaluated on a gated path: the
/// preflight rejects any estimated parameter it covers before a gradient is
/// taken.
#[derive(Debug, Clone)]
pub enum ResolvedDerivEntry {
    /// A real `∂arg/∂param` expression (resolved for hot-path evaluation).
    Grad(ResolvedExpr),
    /// The derivative could not be emitted; the stable `code` is the refusal
    /// reason the preflight reports. Not evaluated in a gated fit.
    Unsupported { code: UnsupportedReason },
}

/// One differentiable argument's resolved gradient map: `(model_param_idx,
/// entry)` pairs, the obs/σ² analogue of `ResolvedModel::rate_grads_indexed`.
///
/// Keyed by model parameter index (the eval filters to the run's estimated set
/// via `estimated_to_model`). An absent model-param key is a genuine zero
/// (as in `rate_grad`, the compiler omits a folded `Const 0.0`).
pub type ResolvedGradMap = Vec<(usize, ResolvedDerivEntry)>;

/// Resolve an IR `HashMap<String, DerivEntry>` gradient map into a
/// [`ResolvedGradMap`]. Mirrors the `rate_grads_indexed` construction
/// (`compiled_model.rs`): each `Grad` expression is resolved for hot-path eval
/// and its parameter name is mapped to a model parameter index; an
/// `Unsupported` entry carries its `code` forward for the preflight.
///
/// A key that is not a declared model parameter is a malformed IR and is
/// refused, as on the rate path: a dropped gradient component reads as zero to
/// NUTS, which would then optimize a different model than the simulator's
/// likelihood.
pub(crate) fn resolve_grad_map(
    grad: &std::collections::HashMap<String, DerivEntry>,
    ctx: &ResolveCtx<'_>,
) -> Result<ResolvedGradMap, SimError> {
    let mut out = Vec::with_capacity(grad.len());
    for (name, entry) in grad {
        let model_idx = *ctx.param_index.get(name.as_str()).ok_or_else(|| {
            SimError::Validation(format!(
                "a compiler-emitted gradient (rate/observation/σ²) references unknown \
                 parameter '{}' — every grad key must be a declared model parameter. \
                 A dropped gradient component is silently treated as zero by \
                 gradient-based inference (NUTS), which then optimizes a different \
                 model than the simulator. This is a malformed IR (likely a typo'd \
                 or stale autodiff key).",
                name
            ))
        })?;
        let resolved = match entry {
            DerivEntry::Grad(e) => ResolvedDerivEntry::Grad(resolve_expr(e, ctx)?),
            DerivEntry::Unsupported { code, .. } =>
                ResolvedDerivEntry::Unsupported { code: *code },
        };
        out.push((model_idx, resolved));
    }
    // `grad` is a `HashMap`, so the push order above is per-process random
    // (`RandomState` is seeded per process). Order the resolved entries by
    // parameter index so this list is a function of the model alone. The
    // consumers index or assign rather than accumulate (`eval_emitted_grad`
    // finds by index, `pgas_grad::log_transition_density_grad` writes
    // `d_rate[est_idx]`), so their numbers do not depend on the order; the
    // sort keeps a consumer that sums over the list, as the compartment-keyed
    // sibling below does, reproducible, since floating-point addition is not
    // associative.
    out.sort_by_key(|(model_idx, _)| *model_idx);
    Ok(out)
}

/// A resolved compartment-keyed gradient map: `(compartment_idx,
/// ResolvedDerivEntry)` pairs, the resolved form of `rate_state_grad`
/// (∂rate/∂compartment). A newtype, not an alias for [`ResolvedGradMap`],
/// because its `usize`s are compartment indices, not parameter indices: the
/// two are structurally identical, so a swap into the parameter path would
/// silently mis-index the ODE sensitivity assembly. Distinct types make that a
/// compile error.
pub struct ResolvedCompGradMap(pub Vec<(usize, ResolvedDerivEntry)>);

/// Resolve a [`CompGradMap`] (compartment → DerivEntry) into a
/// [`ResolvedCompGradMap`]. Mirrors [`resolve_grad_map`], but resolves each key as
/// a compartment name via `ctx.comp_index`, the resolver the `CompGradMap`
/// newtype forces (`ir::deriv`). A key that is not a declared compartment is a
/// malformed IR and is refused, as on the parameter path: a dropped
/// ∂rate/∂compartment component reads as zero to the ODE sensitivity, which
/// would then integrate a different `J_x` than the model's dynamics.
pub(crate) fn resolve_comp_grad_map(
    grad: &CompGradMap,
    ctx: &ResolveCtx<'_>,
) -> Result<ResolvedCompGradMap, SimError> {
    let mut out = Vec::with_capacity(grad.0.len());
    for (name, entry) in grad.iter() {
        let comp_idx = *ctx.comp_index.get(name.as_str()).ok_or_else(|| {
            SimError::Validation(format!(
                "rate_state_grad references unknown compartment '{}' — every \
                 ∂rate/∂compartment key must be a declared compartment. A dropped \
                 component is silently treated as zero by the ODE forward \
                 sensitivity, integrating a different J_x than the model's \
                 dynamics. Malformed IR (likely a stale WrtPop autodiff key).",
                name
            ))
        })?;
        let resolved = match entry {
            DerivEntry::Grad(e) => ResolvedDerivEntry::Grad(resolve_expr(e, ctx)?),
            DerivEntry::Unsupported { code, .. } =>
                ResolvedDerivEntry::Unsupported { code: *code },
        };
        out.push((comp_idx, resolved));
    }
    // This list's order is the summation order of
    // `total += drate/dx_j * S[j, p]` in `ode::sensitivity_derivs`, and floating-
    // point addition is not associative. `CompGradMap` iteration is `HashMap`
    // iteration, whose order Rust seeds per process, so without this sort the
    // forward-sensitivity gradient, and every consumer of `det_grad` (the
    // gradient MLE `nl-lbfgs` on the `ode` backend), would differ in its last
    // bits from run to run, and a rerun of a published result would not
    // reproduce it.
    out.sort_by_key(|(comp_idx, _)| *comp_idx);
    Ok(ResolvedCompGradMap(out))
}

/// A resolved flow-binding-keyed gradient map: `(flow_slot, ResolvedDerivEntry)`
/// pairs, sorted by `flow_slot` for deterministic summation order.
#[derive(Debug, Clone, Default)]
pub struct ResolvedFlowGradMap(pub Vec<(usize, ResolvedDerivEntry)>);

/// Resolve a [`FlowGradMap`] (`binding_name → DerivEntry`) into a
/// [`ResolvedFlowGradMap`], looking up each key in `ctx.obs_flow_index`.
pub(crate) fn resolve_flow_grad_map(
    grad: &FlowGradMap,
    ctx: &ResolveCtx<'_>,
) -> Result<ResolvedFlowGradMap, SimError> {
    if grad.0.is_empty() {
        return Ok(ResolvedFlowGradMap(Vec::new()));
    }
    let flow_index = ctx.obs_flow_index.ok_or_else(|| {
        SimError::Validation(
            "flow_grad map present on an observation stream without FlowBindings".into(),
        )
    })?;
    let mut out = Vec::with_capacity(grad.0.len());
    for (name, entry) in grad.iter() {
        let slot = *flow_index.get(name.as_str()).ok_or_else(|| {
            SimError::Validation(format!(
                "flow_grad references unknown flow binding '{name}'"
            ))
        })?;
        let resolved = match entry {
            DerivEntry::Grad(e) => ResolvedDerivEntry::Grad(resolve_expr(e, ctx)?),
            DerivEntry::Unsupported { code, .. } => {
                ResolvedDerivEntry::Unsupported { code: *code }
            }
        };
        out.push((slot, resolved));
    }
    out.sort_by_key(|(slot, _)| *slot);
    Ok(ResolvedFlowGradMap(out))
}

/// Evaluate a compiler-emitted gradient map's `∂arg/∂θ` for model parameter
/// index `model_idx`.
///
/// - `Grad(e)`  → `eval_resolved(e, ctx)` (the value evaluator, as for
///   `rate_grad`);
/// - absent key → genuine `0.0` (the parameter does not enter this argument);
/// - `Unsupported` → unreachable on a gated path: the fit-time gradient
///   preflight refused any estimated parameter it covers before a gradient was
///   taken. Trips a `debug_assert!` (so a regression surfaces in tests) and
///   falls back to `0.0` in release.
///
/// The observation likelihood arguments, the σ² overdispersion term, and the
/// ODE `det_grad` all route through this function, so the obs, σ² and ODE
/// gradients turn an emitted entry into a number the same way.
#[inline]
pub(crate) fn eval_emitted_grad(
    grad: &[(usize, ResolvedDerivEntry)],
    model_idx: usize,
    ctx: &EvalCtx<'_>,
) -> f64 {
    match grad.iter().find(|(mi, _)| *mi == model_idx) {
        Some((_, entry)) => eval_deriv_entry(entry, ctx),
        None => 0.0,
    }
}

/// Evaluate a single resolved gradient entry to a number. A real `Grad` is the
/// value evaluator; an `Unsupported` is unreachable on a gated path (the
/// fit-time preflight refused any estimated parameter it covers before a gradient
/// was taken), so it trips a `debug_assert!` in tests and falls back to `0.0` in
/// release. The rate path iterates its (already est-indexed) entries and calls
/// this directly; the obs/σ² path reaches it via [`eval_emitted_grad`]'s
/// find-by-index, so the `Grad`/`Unsupported` policy is written only here.
#[inline]
pub(crate) fn eval_deriv_entry(entry: &ResolvedDerivEntry, ctx: &EvalCtx<'_>) -> f64 {
    match entry {
        ResolvedDerivEntry::Grad(e) => eval_resolved(e, ctx),
        ResolvedDerivEntry::Unsupported { code } => {
            debug_assert!(
                false,
                "ungated Unsupported gradient ({code:?}) reached eval — the fit-time \
                 preflight invariant (coeff_guard/P4 for rate, P5 for obs/σ²) was violated"
            );
            0.0
        }
    }
}

// ── Resolved observation likelihood ──────────────────────────────────────────

/// A resolved `∂arg/∂projected`: `None` = genuine zero (the argument does not
/// read the projection output), `Some(entry)` = the derivative or a
/// nonsmooth-of-projection refusal. Resolved once at construction; consumed by
/// `dlogp_dprojected`, the chain-rule factor through the projection.
pub type ResolvedProjGrad = Option<ResolvedDerivEntry>;

/// Pre-resolved observation likelihood. All `Expr` fields replaced by
/// `ResolvedExpr`, and each differentiable argument carries its resolved
/// gradient map ([`ResolvedGradMap`], the obs analogue of
/// `ResolvedModel::rate_grads_indexed`). Constructed at closure-build time,
/// captured by obs closures; evaluates with params at call time.
///
/// The `*_grad` carriers are populated by [`resolve_likelihood`] from the
/// compiler-emitted IR `*_grad` maps and consumed by
/// `eval_likelihood_resolved_grad` via [`eval_emitted_grad`]. `n`
/// (Binomial/BetaBinomial) carries no gradient: it must be θ-independent.
#[derive(Debug, Clone)]
pub enum ResolvedLikelihood {
    Poisson {
        rate: ResolvedExpr, rate_grad: ResolvedGradMap, rate_proj: ResolvedProjGrad, rate_flow: ResolvedFlowGradMap,
    },
    NegBinomial {
        mean: ResolvedExpr, mean_grad: ResolvedGradMap, mean_proj: ResolvedProjGrad, mean_flow: ResolvedFlowGradMap,
        dispersion: ResolvedExpr, dispersion_grad: ResolvedGradMap, dispersion_proj: ResolvedProjGrad, dispersion_flow: ResolvedFlowGradMap,
    },
    Normal {
        mean: ResolvedExpr, mean_grad: ResolvedGradMap, mean_proj: ResolvedProjGrad, mean_flow: ResolvedFlowGradMap,
        sd: ResolvedExpr, sd_grad: ResolvedGradMap, sd_proj: ResolvedProjGrad, sd_flow: ResolvedFlowGradMap,
    },
    Binomial {
        n: ResolvedExpr,
        p: ResolvedExpr, p_grad: ResolvedGradMap, p_proj: ResolvedProjGrad, p_flow: ResolvedFlowGradMap,
    },
    BetaBinomial {
        n: ResolvedExpr,
        alpha: ResolvedExpr, alpha_grad: ResolvedGradMap, alpha_proj: ResolvedProjGrad, alpha_flow: ResolvedFlowGradMap,
        beta: ResolvedExpr, beta_grad: ResolvedGradMap, beta_proj: ResolvedProjGrad, beta_flow: ResolvedFlowGradMap,
    },
    Beta {
        mean: ResolvedExpr, mean_grad: ResolvedGradMap, mean_proj: ResolvedProjGrad, mean_flow: ResolvedFlowGradMap,
        concentration: ResolvedExpr, concentration_grad: ResolvedGradMap, concentration_proj: ResolvedProjGrad, concentration_flow: ResolvedFlowGradMap,
    },
    Bernoulli {
        p: ResolvedExpr, p_grad: ResolvedGradMap, p_proj: ResolvedProjGrad, p_flow: ResolvedFlowGradMap,
    },
    /// Zero-inflated NegBinomial. Differentiable in all three arguments, so it
    /// carries the same `_grad`/`_proj`/`_flow` triples as every other family.
    ZeroInflatedNegBinomial {
        mean: ResolvedExpr, mean_grad: ResolvedGradMap, mean_proj: ResolvedProjGrad, mean_flow: ResolvedFlowGradMap,
        dispersion: ResolvedExpr, dispersion_grad: ResolvedGradMap, dispersion_proj: ResolvedProjGrad, dispersion_flow: ResolvedFlowGradMap,
        pi: ResolvedExpr, pi_grad: ResolvedGradMap, pi_proj: ResolvedProjGrad, pi_flow: ResolvedFlowGradMap,
    },
}

impl ResolvedLikelihood {
    /// Every argument expression the value path evaluates, with its DSL name.
    /// Excludes the `_grad`/`_proj` derivative maps (gradient path only).
    pub fn value_args(&self) -> Vec<(&'static str, &ResolvedExpr)> {
        match self {
            ResolvedLikelihood::Poisson { rate, .. } => vec![("rate", rate)],
            ResolvedLikelihood::NegBinomial { mean, dispersion, .. } =>
                vec![("mean", mean), ("dispersion", dispersion)],
            ResolvedLikelihood::Normal { mean, sd, .. } => vec![("mean", mean), ("sd", sd)],
            ResolvedLikelihood::Binomial { n, p, .. } => vec![("n", n), ("p", p)],
            ResolvedLikelihood::BetaBinomial { n, alpha, beta, .. } =>
                vec![("n", n), ("alpha", alpha), ("beta", beta)],
            ResolvedLikelihood::Beta { mean, concentration, .. } =>
                vec![("mean", mean), ("concentration", concentration)],
            ResolvedLikelihood::Bernoulli { p, .. } => vec![("p", p)],
            ResolvedLikelihood::ZeroInflatedNegBinomial { mean, dispersion, pi, .. } =>
                vec![("mean", mean), ("dispersion", dispersion), ("pi", pi)],
        }
    }
}

/// Resolve a single argument's `∂arg/∂projected` (`Diffable::proj_grad`).
fn resolve_proj_grad(
    pg: &Option<DerivEntry>,
    ctx: &ResolveCtx<'_>,
) -> Result<ResolvedProjGrad, SimError> {
    Ok(match pg {
        None => None,
        Some(DerivEntry::Grad(e)) => Some(ResolvedDerivEntry::Grad(resolve_expr(e, ctx)?)),
        Some(DerivEntry::Unsupported { code, .. }) => {
            Some(ResolvedDerivEntry::Unsupported { code: *code })
        }
    })
}

/// Resolve a `Likelihood` into a `ResolvedLikelihood`, resolving each argument
/// expression, its `∂arg/∂θ` gradient map, and its `∂arg/∂projected` derivative.
pub fn resolve_likelihood(
    lik: &ir::observation::Likelihood,
    ctx: &ResolveCtx<'_>,
) -> Result<ResolvedLikelihood, SimError> {
    use ir::observation::Likelihood;
    match lik {
        Likelihood::Poisson(p) => Ok(ResolvedLikelihood::Poisson {
            rate: resolve_expr(&p.rate.expr, ctx)?,
            rate_grad: resolve_grad_map(&p.rate.grad, ctx)?,
            rate_proj: resolve_proj_grad(&p.rate.proj_grad, ctx)?,
            rate_flow: resolve_flow_grad_map(&p.rate.flow_grad, ctx)?,
        }),
        Likelihood::NegBinomial(nb) => Ok(ResolvedLikelihood::NegBinomial {
            mean: resolve_expr(&nb.mean.expr, ctx)?,
            mean_grad: resolve_grad_map(&nb.mean.grad, ctx)?,
            mean_proj: resolve_proj_grad(&nb.mean.proj_grad, ctx)?,
            mean_flow: resolve_flow_grad_map(&nb.mean.flow_grad, ctx)?,
            dispersion: resolve_expr(&nb.dispersion.expr, ctx)?,
            dispersion_grad: resolve_grad_map(&nb.dispersion.grad, ctx)?,
            dispersion_proj: resolve_proj_grad(&nb.dispersion.proj_grad, ctx)?,
            dispersion_flow: resolve_flow_grad_map(&nb.dispersion.flow_grad, ctx)?,
        }),
        Likelihood::Normal(n) => Ok(ResolvedLikelihood::Normal {
            mean: resolve_expr(&n.mean.expr, ctx)?,
            mean_grad: resolve_grad_map(&n.mean.grad, ctx)?,
            mean_proj: resolve_proj_grad(&n.mean.proj_grad, ctx)?,
            mean_flow: resolve_flow_grad_map(&n.mean.flow_grad, ctx)?,
            sd: resolve_expr(&n.sd.expr, ctx)?,
            sd_grad: resolve_grad_map(&n.sd.grad, ctx)?,
            sd_proj: resolve_proj_grad(&n.sd.proj_grad, ctx)?,
            sd_flow: resolve_flow_grad_map(&n.sd.flow_grad, ctx)?,
        }),
        Likelihood::Binomial(b) => Ok(ResolvedLikelihood::Binomial {
            n: resolve_expr(&b.n, ctx)?,
            p: resolve_expr(&b.p.expr, ctx)?,
            p_grad: resolve_grad_map(&b.p.grad, ctx)?,
            p_proj: resolve_proj_grad(&b.p.proj_grad, ctx)?,
            p_flow: resolve_flow_grad_map(&b.p.flow_grad, ctx)?,
        }),
        Likelihood::BetaBinomial(bb) => Ok(ResolvedLikelihood::BetaBinomial {
            n: resolve_expr(&bb.n, ctx)?,
            alpha: resolve_expr(&bb.alpha.expr, ctx)?,
            alpha_grad: resolve_grad_map(&bb.alpha.grad, ctx)?,
            alpha_proj: resolve_proj_grad(&bb.alpha.proj_grad, ctx)?,
            alpha_flow: resolve_flow_grad_map(&bb.alpha.flow_grad, ctx)?,
            beta: resolve_expr(&bb.beta.expr, ctx)?,
            beta_grad: resolve_grad_map(&bb.beta.grad, ctx)?,
            beta_proj: resolve_proj_grad(&bb.beta.proj_grad, ctx)?,
            beta_flow: resolve_flow_grad_map(&bb.beta.flow_grad, ctx)?,
        }),
        Likelihood::Beta(b) => Ok(ResolvedLikelihood::Beta {
            mean: resolve_expr(&b.mean.expr, ctx)?,
            mean_grad: resolve_grad_map(&b.mean.grad, ctx)?,
            mean_proj: resolve_proj_grad(&b.mean.proj_grad, ctx)?,
            mean_flow: resolve_flow_grad_map(&b.mean.flow_grad, ctx)?,
            concentration: resolve_expr(&b.concentration.expr, ctx)?,
            concentration_grad: resolve_grad_map(&b.concentration.grad, ctx)?,
            concentration_proj: resolve_proj_grad(&b.concentration.proj_grad, ctx)?,
            concentration_flow: resolve_flow_grad_map(&b.concentration.flow_grad, ctx)?,
        }),
        Likelihood::Bernoulli(b) => Ok(ResolvedLikelihood::Bernoulli {
            p: resolve_expr(&b.p.expr, ctx)?,
            p_grad: resolve_grad_map(&b.p.grad, ctx)?,
            p_proj: resolve_proj_grad(&b.p.proj_grad, ctx)?,
            p_flow: resolve_flow_grad_map(&b.p.flow_grad, ctx)?,
        }),
        Likelihood::ZeroInflatedNegBinomial(zi) => {
            Ok(ResolvedLikelihood::ZeroInflatedNegBinomial {
                mean: resolve_expr(&zi.mean.expr, ctx)?,
                mean_grad: resolve_grad_map(&zi.mean.grad, ctx)?,
                mean_proj: resolve_proj_grad(&zi.mean.proj_grad, ctx)?,
                mean_flow: resolve_flow_grad_map(&zi.mean.flow_grad, ctx)?,
                dispersion: resolve_expr(&zi.dispersion.expr, ctx)?,
                dispersion_grad: resolve_grad_map(&zi.dispersion.grad, ctx)?,
                dispersion_proj: resolve_proj_grad(&zi.dispersion.proj_grad, ctx)?,
                dispersion_flow: resolve_flow_grad_map(&zi.dispersion.flow_grad, ctx)?,
                pi: resolve_expr(&zi.pi.expr, ctx)?,
                pi_grad: resolve_grad_map(&zi.pi.grad, ctx)?,
                pi_proj: resolve_proj_grad(&zi.pi.proj_grad, ctx)?,
                pi_flow: resolve_flow_grad_map(&zi.pi.flow_grad, ctx)?,
            })
        }
    }
}
