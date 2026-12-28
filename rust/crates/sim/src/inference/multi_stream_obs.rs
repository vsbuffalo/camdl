//! The observation model of a fit: every observation stream of a model, bound
//! to its data, scored against simulator state.
//!
//! [`BoundObs::bind`] validates the streams and their data and merges their
//! schedules onto one union axis of boundaries; [`MultiStreamObsModel::new`]
//! resolves each stream's likelihood against the compiled model. The
//! likelihood expressions are resolved once and evaluated with the parameter
//! vector of each call, so every inference method scores with the current
//! value of an observation-level parameter (a dispersion, a reporting rate).
//!
//! A stream's [`StreamProjection`] says what it reads. An incidence stream
//! accumulates flows into its own bins between its reset boundaries; a
//! prevalence or expression stream reads the compartment counts at the
//! observation instant and has no bin.

use std::cell::RefCell;
use std::sync::Arc;
use crate::compiled_model::CompiledModel;
use crate::rng::StatefulRng;
use crate::propensity::EvalCtx;
use crate::resolved_expr::{ResolvedExpr, ResolvedLikelihood, eval_resolved};
use crate::state::{IntState, RealState};
use crate::time::TIME_TIE_EPS;

// Per-thread scratch `IntState`, so that scoring a particle allocates nothing
// per stream and per observation. Each rayon worker grows its own once and
// reuses it.
thread_local! {
    static SCRATCH_INT: RefCell<IntState> = RefCell::new(IntState::from_vec(Vec::new()));
}

// There is deliberately no zero-filled variant of the helper below. A
// likelihood argument can read compartment state (`p = projected / N` with
// `N = S + I + R`), and evaluating it against an empty state turns such a
// denominator into zero.

/// Run `f` with the thread's scratch `IntState`, its first `counts.len()`
/// entries copied from `counts`.
fn with_scratch_int_from_counts<R>(counts: &[i64], f: impl FnOnce(&IntState) -> R) -> R {
    SCRATCH_INT.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let n = counts.len();
        if borrow.counts.len() < n {
            borrow.counts.resize(n, 0);
        }
        borrow.counts[..n].copy_from_slice(counts);
        f(&borrow)
    })
}
use score::trace::Coverage;
use super::traits::ObservationModel;
use super::types::ParticleState;
use super::obs_attempt::{NegInfCause, ObsCellState, StreamAttempt};
use super::obs_model::{
    eval_trial_count, explain_likelihood_neg_inf_with_flows,
    resolve_likelihood_from_model,
    eval_likelihood_resolved_with_override,
    eval_likelihood_resolved_grad_with_override,
    dlogp_dprojected_with_flows, dlogp_dobs_flow,
    try_sample_obs_resolved_with_flows, eval_obs_mean_resolved_with_flows,
};

/// Sentinel returned by [`MultiStreamObsModel::sample_streams`] when a stream
/// is not scheduled at a union observation time (another stream's cadence).
pub const SAMPLE_NOT_SCHEDULED: f64 = f64::NAN;

/// Sentinel returned by [`MultiStreamObsModel::sample_streams`] when a stream
/// IS scheduled at a union observation time, but its observation kernel is
/// undefined at the particle's state (e.g. `0 / 0` flow ratio against `n > 0`).
/// Distinct from [`SAMPLE_NOT_SCHEDULED`] so callers can distinguish an
/// unscheduled cell from an undefined kernel on a held-out or missing row.
pub const SAMPLE_UNDEFINED: f64 = f64::NEG_INFINITY;

/// Collect every design (aux) column name referenced (by `Expr::ObsColumnRef`)
/// anywhere in a likelihood's argument expressions, returned once each in order
/// of first appearance. These are the per-observation columns that must be
/// present at every row whose value is present.
pub fn aux_refs_in_likelihood(lik: &ir::observation::Likelihood) -> Vec<String> {
    use ir::observation::Likelihood as L;
    let mut out: Vec<String> = Vec::new();
    // The argument *expressions* (a `Diffable` arg contributes its `.expr`; `n`
    // is a bare `Expr` and can itself be an aux data-column reference, so it is
    // included).
    let args: Vec<&ir::expr::Expr> = match lik {
        L::Poisson(p) => vec![&p.rate.expr],
        L::NegBinomial(nb) => vec![&nb.mean.expr, &nb.dispersion.expr],
        L::Normal(n) => vec![&n.mean.expr, &n.sd.expr],
        L::Binomial(b) => vec![&b.n, &b.p.expr],
        L::BetaBinomial(bb) => vec![&bb.n, &bb.alpha.expr, &bb.beta.expr],
        L::Beta(b) => vec![&b.mean.expr, &b.concentration.expr],
        L::Bernoulli(b) => vec![&b.p.expr],
        L::ZeroInflatedNegBinomial(zi) => vec![&zi.mean.expr, &zi.dispersion.expr, &zi.pi.expr],
    };
    for e in args {
        collect_obs_column_refs(e, &mut out);
    }
    out
}

fn collect_obs_column_refs(e: &ir::expr::Expr, out: &mut Vec<String>) {
    use ir::expr::Expr;
    match e {
        Expr::ObsColumnRef(w) => {
            if !out.iter().any(|n| n == &w.obs_column_ref) {
                out.push(w.obs_column_ref.clone());
            }
        }
        Expr::BinOp(w) => {
            collect_obs_column_refs(&w.bin_op.left, out);
            collect_obs_column_refs(&w.bin_op.right, out);
        }
        Expr::UnOp(w) => collect_obs_column_refs(&w.un_op.arg, out),
        Expr::Cond(w) => {
            collect_obs_column_refs(&w.cond.pred, out);
            collect_obs_column_refs(&w.cond.then, out);
            collect_obs_column_refs(&w.cond.else_, out);
        }
        Expr::TableLookup(w) => {
            for ix in &w.table_lookup.indices {
                collect_obs_column_refs(ix, out);
            }
        }
        Expr::UncheckedDim(w) => collect_obs_column_refs(&w.unchecked_dim.inner, out),
        Expr::Reduce(w) => {
            for t in &w.reduce {
                collect_obs_column_refs(t, out);
            }
        }
        Expr::Const(_) | Expr::UnitLiteral(_) | Expr::ConstRef(_) | Expr::Param(_) | Expr::Pop(_) | Expr::PopSum(_)
        | Expr::Time(_) | Expr::Dt(_) | Expr::TimeFunc(_) | Expr::ForcingBasis(_) | Expr::Projected(_)
        // A forcing breakpoint or flow binding, never an aux data column.
        | Expr::ObsAnchor(_) | Expr::ObsFlowRef(_)
        | Expr::BindingRef(_) | Expr::PerEvalRef(_) => {}
    }
}

/// The trial count `n` of a binomial / beta-binomial likelihood, if the
/// family has one. Every other family has no capping `n` to check at bind.
fn trials_expr(lik: &ir::observation::Likelihood) -> Option<&ir::expr::Expr> {
    use ir::observation::Likelihood as L;
    match lik {
        L::Binomial(b) => Some(&b.n),
        L::BetaBinomial(bb) => Some(&bb.n),
        _ => None,
    }
}

/// Evaluate a trial-count expression from what the data file alone supplies:
/// numeric literals and the row's aux columns, combined by arithmetic.
///
/// `Some(n)` means `n` is the same for every particle and every parameter
/// vector, so `value <= n` is decidable at bind. `None` means `n` reads
/// something that varies (a compartment, a parameter, time, a table, a named
/// constant) or an operator this evaluator does not reproduce; that `n` is
/// scored per particle at run time and is not judged here. The operator set is
/// deliberately small: a node it does not know returns `None`, which leaves the
/// check to the run-time scoring rather than guessing a value.
fn static_trials(e: &ir::expr::Expr, aux_row: &[(String, f64)]) -> Option<f64> {
    use ir::expr::{BinOp, Expr, UnOp};
    match e {
        Expr::Const(c) => Some(c.value),
        Expr::ObsColumnRef(w) => aux_row
            .iter()
            .find(|(k, _)| k == &w.obs_column_ref)
            .map(|(_, v)| *v),
        Expr::BinOp(w) => {
            let l = static_trials(&w.bin_op.left, aux_row)?;
            let r = static_trials(&w.bin_op.right, aux_row)?;
            match w.bin_op.op {
                BinOp::Add => Some(l + r),
                BinOp::Sub => Some(l - r),
                BinOp::Mul => Some(l * r),
                BinOp::Div => Some(l / r),
                BinOp::Min => Some(l.min(r)),
                BinOp::Max => Some(l.max(r)),
                _ => None,
            }
        }
        Expr::UnOp(w) => {
            let a = static_trials(&w.un_op.arg, aux_row)?;
            match w.un_op.op {
                UnOp::Neg => Some(-a),
                UnOp::Abs => Some(a.abs()),
                UnOp::Floor => Some(a.floor()),
                UnOp::Ceil => Some(a.ceil()),
                _ => None,
            }
        }
        _ => None,
    }
}

/// How a finding names the trial count: the column when `n` is one bare aux
/// column, otherwise "trial count n" (an expression of the row's data and
/// constants).
fn trials_label(e: &ir::expr::Expr) -> String {
    match e {
        ir::expr::Expr::ObsColumnRef(w) => format!("denominator '{}'", w.obs_column_ref),
        _ => "trial count n".to_string(),
    }
}

/// The binder's checks of one scored value against the row's design columns:
/// every column the likelihood reads is present, and a trial count is a
/// non-negative whole number no smaller than the value.
/// `who` names the row in a finding ("row 3", "held-out value") and
/// `at_time` is its closing time. Returns the findings and whether the row
/// has zero trials (a non-identifying row, not an invalid one).
fn scored_row_findings(
    stream_name: &str,
    who: &str,
    at_time: Option<f64>,
    observed: f64,
    aux_row: &[(String, f64)],
    required: &[String],
    trials: Option<&ir::expr::Expr>,
) -> (Vec<Finding>, bool) {
    let mut findings = Vec::new();
    let mut zero_trials = false;
        // present-together: every referenced aux column must be present
        // at a scored cell. (A missing aux should have been turned into
        // a hole by the loader; if it reaches here, it is a hard error —
        // `binomial(n = NaN)` must be unconstructible.)
        for col in required {
            if !aux_row.iter().any(|(k, _)| k == col) {
                findings.push(Finding {
                    severity: Severity::Error,
                    message: format!(
                        "observation stream '{}' {}: scored value present \
                         but referenced aux column '{}' is missing — value and \
                         every aux column must be present together, or the row \
                         is a hole",
                        stream_name, who, col
                    ),
                });
            }
        }
        // `n >= 0` and `value <= n` for a binomial denominator.
        //
        // `n == 0` is not an error. Zero trials has exactly one possible
        // outcome, so the term is exactly 0 for every parameter value
        // (non-identifying, not invalid), and the kernel computes it
        // (`obs_loglik::beta_binomial_logpmf`). Stan admits it too
        // (`check_nonnegative` on the population size). Surveillance data
        // carries a zero denominator on any day nobody was examined, and
        // writing those rows NA instead would destroy real information
        // wherever the same column is also bound as a count.
        //
        // `value <= n` still applies at n = 0, where it rejects a positive
        // count against zero trials.
        if let Some(n_expr) = trials {
            if let Some(n) = static_trials(n_expr, aux_row) {
                let dn = trials_label(n_expr);
                // The row's closing time, so a finding can be read
                // against the data file by date as well as by index.
                let at = match at_time {
                    Some(t) => format!(" (t = {t})"),
                    None => String::new(),
                };
                // NaN arm explicit: `n < 0.0` alone is false for NaN,
                // which would let a NaN count past this error and
                // into the `value <= n` comparisons below.
                if n.is_nan() || n < 0.0 {
                    findings.push(Finding {
                        severity: Severity::Error,
                        message: format!(
                            "observation stream '{}' {}{}: {} = {} must be >= 0",
                            stream_name, who, at, dn, n
                        ),
                    });
                } else if n.fract() != 0.0 {
                    // The likelihood scores `round(n)` trials; a
                    // fractional count would silently become a
                    // different integer than the one written.
                    findings.push(Finding {
                        severity: Severity::Error,
                        message: format!(
                            "observation stream '{}' {}{}: {} = {} is not an \
                             integer; a trial count must be a whole number (wrap the \
                             expression in floor() or ceil() to choose the rounding)",
                            stream_name, who, at, dn, n
                        ),
                    });
                } else if n == 0.0 {
                    zero_trials = true;
                    if observed > 0.0 {
                        findings.push(Finding {
                            severity: Severity::Error,
                            message: format!(
                                "observation stream '{}' {}{}: scored value {} \
                                 against {} = 0 — no trials cannot \
                                 yield a positive count",
                                stream_name, who, at, observed, dn
                            ),
                        });
                    }
                } else if observed > n {
                    findings.push(Finding {
                        severity: Severity::Error,
                        message: format!(
                            "observation stream '{}' {}{}: scored value {} exceeds \
                             {} = {} (value ≤ n required) — check the \
                             data file (a transposed row?)",
                            stream_name, who, at, observed, dn, n
                        ),
                    });
                }
            }
        }
    (findings, zero_trials)
}

/// Why a held-out value cannot be scored against `aux` (its design values),
/// by the checks the binder applies to an observed value
/// ([`scored_row_findings`]); `None` when it can. A forecast binds a
/// held-out value only when this is `None`, so a held-out row the binder
/// would refuse refuses its own score, never the prediction.
pub fn held_out_value_refusal(
    ir_model: &ir::observation::ObservationModel,
    at_time: f64,
    value: f64,
    aux: &[(String, f64)],
) -> Option<String> {
    let required = aux_refs_in_likelihood(&ir_model.likelihood);
    let (findings, _) = scored_row_findings(
        &ir_model.name, "held-out value", Some(at_time), value, aux, &required,
        trials_expr(&ir_model.likelihood),
    );
    let errors: Vec<&str> = findings.iter()
        .filter(|f| f.severity == Severity::Error)
        .map(|f| f.message.as_str())
        .collect();
    (!errors.is_empty()).then(|| errors.join("; "))
}

/// One observation cell on a stream's grid.
///
/// A stream's per-observation data is `Vec<Option<ObsCell>>`: `None` is a
/// hole, a scheduled time with no observed value. It contributes no term to
/// the joint log-likelihood (the unobserved value is marginalized), and the
/// incidence accumulators still reset on schedule. `Some(ObsCell::Scalar(v))`
/// is an observed scalar value `v`.
///
/// A hole is not an observed zero: `None` omits the likelihood factor, and
/// `Some(Scalar(0.0))` scores the density at `y = 0`.
///
/// `Some(ObsCell::HeldOut(v))` is a held-out value `v`: a row the
/// filter must not learn from, kept so a forecast can be scored against it. It
/// contributes to nothing the filter does (no assimilation event, no term in
/// the weights, no resampling, no state conditioning), so for every filtering
/// purpose it is a hole; only the scoring likelihood
/// ([`MultiStreamObsModel::held_out_log_likelihood_per_stream_from_flows_and_counts`])
/// evaluates it. It is a separate variant rather than a flag so that every
/// match on a cell says whether it assimilates or only evaluates.
///
/// A per-observation denominator or offset is a declared aux column bound
/// from `columns { }` and read by the likelihood by name, not a cell variant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ObsCell {
    /// A single observed scalar value, assimilated by the filter.
    Scalar(f64),
    /// A held-out scalar value, evaluated by the scoring likelihood only.
    HeldOut(f64),
}

/// Which cells a likelihood evaluation reads: the filter's joint
/// assimilation likelihood reads the observed values and ignores held-out
/// ones; the scoring likelihood reads the held-out values only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LikelihoodUse {
    Assimilate,
    ScoreHeldOut,
}

/// Wrap a dense `Vec<f64>` of observed values into the
/// `Vec<Option<ObsCell>>` cell representation, every entry observed
/// (`Some(ObsCell::Scalar(_))`) and none a hole.
pub fn dense_cells(values: Vec<f64>) -> Vec<Option<ObsCell>> {
    values.into_iter().map(|v| Some(ObsCell::Scalar(v))).collect()
}

/// How a stream projects simulator state into the scalar `projected` value
/// passed to the likelihood.
#[derive(Clone)]
pub enum StreamProjection {
    /// Sum of per-transition flow counters, reset after each observation.
    /// Used for incidence data (`CumulativeFlow`).
    FlowSum(Vec<usize>),
    /// Two flow sums over the same window; the value is their quotient, read
    /// when the window closes (`FlowRatio`). NaN when the denominator flow is
    /// zero; see [`flow_ratio`].
    FlowRatio { numerator: Vec<usize>, denominator: Vec<usize> },
    /// One or more named accumulated flow sums over the row's window,
    /// optionally combined by a scalar `projected` expression referencing
    /// `ResolvedExpr::ObsFlowRef(0..bindings.len())`.
    FlowBindings {
        bindings: Vec<(String, Vec<usize>)>,
        projected: Option<ResolvedExpr>,
    },
    /// Sum of integer compartment counts read at the observation instant.
    /// Used for prevalence data (`CurrentPop`, `CurrentPopSum`). No reset.
    IntCompSum(Vec<usize>),
    /// Arbitrary expression over state, evaluated at the observation instant.
    /// Used for `DerivedExpr` (e.g. `B1 + B2`, `I/(S+I+R)`). No reset.
    Expr(ResolvedExpr),
}

impl StreamProjection {
    /// Classify as incidence (`TemporalKind::Interval`, taken over the row's
    /// window) or prevalence (`TemporalKind::Instant`). [`Self::from_ir`]
    /// maps each IR projection to a variant of the same kind as
    /// [`ir::observation::Projection::temporal_kind`] gives it.
    pub fn temporal_kind(&self) -> ir::observation::TemporalKind {
        use ir::observation::TemporalKind;
        match self {
            StreamProjection::FlowSum(_)
            | StreamProjection::FlowRatio { .. }
            | StreamProjection::FlowBindings { .. } => TemporalKind::Interval,
            StreamProjection::IntCompSum(_) | StreamProjection::Expr(_) => TemporalKind::Instant,
        }
    }

    /// True for projections that accumulate between observations and must be
    /// reset: exactly the `Interval` (incidence) kind.
    pub fn resets_after_observation(&self) -> bool {
        self.temporal_kind() == ir::observation::TemporalKind::Interval
    }

    /// Resolve an IR projection against the compiled model: flow names to
    /// transition indices, compartment names to integer-compartment indices,
    /// and a `DerivedExpr` through the shared expression resolver.
    ///
    /// Errors name the observation stream `obs_name`. A name that does not
    /// resolve is an error, and so is a `DerivedExpr` that reads a real-valued
    /// compartment.
    pub fn from_ir(
        projection: &ir::observation::Projection,
        compiled: &CompiledModel,
        obs_name: &str,
    ) -> Result<Self, String> {
        use ir::observation::Projection as P;
        match projection {
            P::CumulativeFlow(flow_name) => {
                let idx = compiled.model.transitions.iter()
                    .position(|tr| tr.name == *flow_name)
                    .ok_or_else(|| format!(
                        "observation '{}': incidence projection references flow '{}', \
                         but no transition with that name exists",
                        obs_name, flow_name))?;
                Ok(StreamProjection::FlowSum(vec![idx]))
            }
            P::CumulativeFlowSum(flow_names) => {
                // Un-indexed `incidence()` over a stratified transition family:
                // the compiler resolved the family to explicit per-stratum
                // transition names (`docs/camdl-language-spec.md` §25.4). Sum
                // their cumulative flows.
                let mut idxs = Vec::with_capacity(flow_names.len());
                for fname in flow_names {
                    let idx = compiled.model.transitions.iter()
                        .position(|tr| tr.name == *fname)
                        .ok_or_else(|| format!(
                            "observation '{}': incidence-sum projection references \
                             flow '{}', but no transition with that name exists",
                            obs_name, fname))?;
                    idxs.push(idx);
                }
                Ok(StreamProjection::FlowSum(idxs))
            }
            P::CurrentPop(comp_name) => {
                let local = resolve_int_comp(compiled, comp_name)
                    .ok_or_else(|| format!(
                        "observation '{}': prevalence projection references \
                         compartment '{}', which is not an integer compartment \
                         in this model",
                        obs_name, comp_name))?;
                Ok(StreamProjection::IntCompSum(vec![local]))
            }
            P::CurrentPopSum(names) => {
                let mut idxs = Vec::with_capacity(names.len());
                for n in names {
                    let local = resolve_int_comp(compiled, n).ok_or_else(|| format!(
                        "observation '{}': prevalence-sum projection references \
                         compartment '{}', which is not an integer compartment",
                        obs_name, n))?;
                    idxs.push(local);
                }
                Ok(StreamProjection::IntCompSum(idxs))
            }
            P::DerivedExpr(expr) => {
                use ir::table::OobPolicy;
                use crate::resolved_expr::{resolve_expr, ResolveCtx};
                let table_meta: Vec<(OobPolicy, usize)> = compiled.model.tables.iter()
                    .zip(&compiled.table_values_cache)
                    .map(|(t, cached)| (t.out_of_bounds.clone(), cached.len()))
                    .collect();
                let ctx = ResolveCtx {
                    comp_index: &compiled.comp_index,
                    param_index: &compiled.param_index,
                    time_func_index: &compiled.time_func_index,
                    table_index: &compiled.table_index,
                    global_to_int: &compiled.global_to_int,
                    global_to_real: &compiled.global_to_real,
                    table_meta: &table_meta,
                    binding_index: &compiled.binding_index,
                    per_eval_index: &compiled.per_eval_index,
                    const_values: &compiled.const_values,
                    obs_flow_index: None,
                };
                let resolved = resolve_expr(expr, &ctx).map_err(|e| format!(
                    "observation '{}': cannot resolve state-snapshot expression: {:?}",
                    obs_name, e))?;
                // The value path (`MultiStreamObsModel`, the ODE scorer,
                // `simulate --obs`) evaluates this against a real state that
                // is never written, so a real compartment would read as zero.
                if let Some(local) = crate::resolved_expr::first_real_state_read(
                    &resolved, &compiled.resolved.bindings,
                ) {
                    let name = &compiled.model.compartments
                        [compiled.real_local_to_global[local]].name;
                    return Err(format!(
                        "observation '{}': its projection reads the real-valued \
                         (ODE) compartment '{}', which observation scoring and \
                         emission do not yet support — it would be read as zero \
                         (gh#681). Observe integer compartments or flows only.",
                        obs_name, name));
                }
                Ok(StreamProjection::Expr(resolved))
            }
            P::FlowRatio { numerator, denominator } => {
                // Each side resolves exactly as a `CumulativeFlowSum` does; the
                // two lists become two bins.
                let resolve = |names: &[String], side: &str| -> Result<Vec<usize>, String> {
                    names.iter().map(|fname| {
                        compiled.model.transitions.iter()
                            .position(|tr| tr.name == *fname)
                            .ok_or_else(|| format!(
                                "observation '{}': the {} of its flow ratio references \
                                 flow '{}', but no transition with that name exists",
                                obs_name, side, fname))
                    }).collect()
                };
                Ok(StreamProjection::FlowRatio {
                    numerator: resolve(numerator, "numerator")?,
                    denominator: resolve(denominator, "denominator")?,
                })
            }
            P::FlowBindings { bindings, projected } => {
                use ir::table::OobPolicy;
                use crate::resolved_expr::{resolve_expr, ResolveCtx};
                use std::collections::HashMap;
                let mut resolved_bindings = Vec::with_capacity(bindings.len());
                let mut flow_map = HashMap::with_capacity(bindings.len());
                for (slot, b) in bindings.iter().enumerate() {
                    let mut idxs = Vec::with_capacity(b.flows.len());
                    for fname in &b.flows {
                        let idx = compiled.model.transitions.iter()
                            .position(|tr| tr.name == *fname)
                            .ok_or_else(|| format!(
                                "observation '{}': flow binding '{}' references flow '{}', \
                                 but no transition with that name exists",
                                obs_name, b.name, fname))?;
                        idxs.push(idx);
                    }
                    flow_map.insert(b.name.clone(), slot);
                    resolved_bindings.push((b.name.clone(), idxs));
                }
                let resolved_proj = match projected {
                    None => None,
                    Some(expr) => {
                        let table_meta: Vec<(OobPolicy, usize)> = compiled.model.tables.iter()
                            .zip(&compiled.table_values_cache)
                            .map(|(t, cached)| (t.out_of_bounds.clone(), cached.len()))
                            .collect();
                        let ctx = ResolveCtx {
                            comp_index: &compiled.comp_index,
                            param_index: &compiled.param_index,
                            time_func_index: &compiled.time_func_index,
                            table_index: &compiled.table_index,
                            global_to_int: &compiled.global_to_int,
                            global_to_real: &compiled.global_to_real,
                            table_meta: &table_meta,
                            binding_index: &compiled.binding_index,
                            per_eval_index: &compiled.per_eval_index,
                            const_values: &compiled.const_values,
                            obs_flow_index: Some(&flow_map),
                        };
                        let r = resolve_expr(expr, &ctx).map_err(|e| format!(
                            "observation '{}': cannot resolve flow-bindings projected expression: {:?}",
                            obs_name, e))?;
                        if let Some(local) = crate::resolved_expr::first_real_state_read(
                            &r, &compiled.resolved.bindings,
                        ) {
                            let name = &compiled.model.compartments
                                [compiled.real_local_to_global[local]].name;
                            return Err(format!(
                                "observation '{}': its projection reads the real-valued \
                                 (ODE) compartment '{}', which observation scoring and \
                                 emission do not yet support — it would be read as zero \
                                 (gh#681). Observe integer compartments or flows only.",
                                obs_name, name));
                        }
                        Some(r)
                    }
                };
                Ok(StreamProjection::FlowBindings {
                    bindings: resolved_bindings,
                    projected: resolved_proj,
                })
            }
        }
    }
}

/// `num / den` over one window: the fraction of the window's events that were
/// of the numerator's kind. With a zero denominator the stream measures a
/// fraction of events that did not occur, so the value is `NaN`, which every
/// likelihood family handles: under `binomial` / `beta_binomial` a row with
/// `n = 0` scores exactly 0 and a row with `n > 0` is refused with the
/// argument named; under `beta` and `bernoulli` the row is refused. The value
/// is deliberately not 0: a particle that produced no deaths must not pass a
/// row that recorded some.
pub fn flow_ratio(num: f64, den: f64) -> f64 {
    if den == 0.0 { f64::NAN } else { num / den }
}

/// Evaluate a pre-resolved [`StreamProjection`] at a single snapshot
/// of (flows, counts, params). Shared by the scoring path for instant streams
/// (`MultiStreamObsModel::project_stream_from_acc`), the CLI's projection of
/// a recorded trajectory (`cli/src/main.rs`, `project_coverages`) and the
/// reactive-trigger evaluator (`reactive.rs`).
///
/// For `FlowSum` and `FlowRatio`, `flows` holds per-transition counts over
/// the window being read; the caller computes that interval delta. Scoring
/// does not come through here for these: it reads the per-stream bins.
///
/// For `IntCompSum` and `Expr`, `counts` is the integer-compartment
/// state at the observation instant; `flows` is unread. `t` is the time an
/// `Expr` is evaluated at.
pub fn eval_stream_projection(
    projection: &StreamProjection,
    flows: &[u64],
    counts: &[i64],
    params: &[f64],
    compiled: &CompiledModel,
    real_s: &RealState,
    t: f64,
) -> f64 {
    eval_stream_projection_with_flows(projection, flows, counts, params, compiled, real_s, t).0
}

/// Evaluate a pre-resolved [`StreamProjection`] at a single snapshot, returning
/// `(projected, obs_flows)` where `obs_flows` is `Some(binding_values)` for
/// [`StreamProjection::FlowBindings`] and `None` for all other variants.
pub fn eval_stream_projection_with_flows(
    projection: &StreamProjection,
    flows: &[u64],
    counts: &[i64],
    params: &[f64],
    compiled: &CompiledModel,
    real_s: &RealState,
    t: f64,
) -> (f64, Option<Vec<f64>>) {
    match projection {
        StreamProjection::FlowSum(idxs) => {
            (idxs.iter().map(|&i| flows[i] as f64).sum(), None)
        }
        StreamProjection::FlowRatio { numerator, denominator } => (
            flow_ratio(
                numerator.iter().map(|&i| flows[i] as f64).sum(),
                denominator.iter().map(|&i| flows[i] as f64).sum(),
            ),
            None,
        ),
        StreamProjection::FlowBindings { bindings, projected } => {
            let flow_vals: Vec<f64> = bindings
                .iter()
                .map(|(_, idxs)| idxs.iter().map(|&i| flows[i] as f64).sum())
                .collect();
            let proj = match projected {
                Some(expr) => with_scratch_int_from_counts(counts, |scratch| {
                    let ctx = EvalCtx {
                        model: compiled, int_s: scratch, real_s, params,
                        t, dt: 0.0, projected: None, aux: None,
                        int_float_override: None, per_eval: None,
                        obs_flows: Some(&flow_vals), in_observation: true,
                    };
                    eval_resolved(expr, &ctx)
                }),
                None => f64::NAN,
            };
            (proj, Some(flow_vals))
        }
        StreamProjection::IntCompSum(idxs) => {
            (idxs.iter().map(|&i| counts[i] as f64).sum(), None)
        }
        StreamProjection::Expr(expr) => {
            let val = with_scratch_int_from_counts(counts, |scratch| {
                let ctx = EvalCtx {
                    model: compiled, int_s: scratch, real_s, params,
                    // dt: 0.0 — observation projection runs at obs
                    // boundaries with no integrator step in scope.
                    t, dt: 0.0, projected: None, aux: None, int_float_override: None, per_eval: None,
                    obs_flows: None, in_observation: true,
                };
                eval_resolved(expr, &ctx)
            });
            (val, None)
        }
    }
}

fn resolve_int_comp(compiled: &CompiledModel, name: &str) -> Option<usize> {
    let global = *compiled.comp_index.get(name)?;
    compiled.global_to_int[global]
}

/// Resolve a `DerivedExpr` projection's `∂proj/∂compartment` (IR `CompGradMap`,
/// compartment name → derivative) into the form the ODE observation gradient
/// chains through the trajectory, `∂projected/∂θ = Σ_j (∂proj/∂x_j)·∂x_j/∂θ`:
/// a list of `(int_local_comp, ∂proj/∂comp)`, whose compartment index is the
/// one `state_sens` uses. A nonsmooth (`DerivEntry::Unsupported`) entry is
/// dropped: the gradient gate refuses such a model before scoring, so the
/// dropped term is never reached. An empty map gives an empty list.
fn resolve_projection_state_grad(
    grad: &ir::deriv::CompGradMap,
    obs_flow_index: Option<&std::collections::HashMap<String, usize>>,
    compiled: &CompiledModel,
) -> Result<Vec<(usize, ResolvedExpr)>, crate::error::SimError> {
    use crate::error::SimError;
    use crate::resolved_expr::{resolve_expr, ResolveCtx};
    if grad.0.is_empty() {
        return Ok(Vec::new());
    }
    let table_meta: Vec<(ir::table::OobPolicy, usize)> = compiled.model.tables.iter()
        .zip(&compiled.table_values_cache)
        .map(|(t, cached)| (t.out_of_bounds.clone(), cached.len()))
        .collect();
    let ctx = ResolveCtx {
        comp_index: &compiled.comp_index,
        param_index: &compiled.param_index,
        time_func_index: &compiled.time_func_index,
        table_index: &compiled.table_index,
        global_to_int: &compiled.global_to_int,
        global_to_real: &compiled.global_to_real,
        table_meta: &table_meta,
        binding_index: &compiled.binding_index,
        per_eval_index: &compiled.per_eval_index,
        const_values: &compiled.const_values,
        obs_flow_index,
    };
    let mut out = Vec::with_capacity(grad.0.len());
    for (comp_name, entry) in grad.0.iter() {
        match entry {
            ir::deriv::DerivEntry::Grad(expr) => {
                // A ∂proj/∂(real compartment) entry is dropped, not an error: real
                // compartments carry no int-local forward sensitivity, and the
                // gradient gate refuses any model with real compartments, so
                // this entry is never consumed on the gradient path. Erroring
                // here would break the shared obs-model constructor for the
                // gradient-free methods (`mh`/`pgas`/…), which never read it.
                let Some(local) = resolve_int_comp(compiled, comp_name) else {
                    continue;
                };
                let resolved = resolve_expr(expr, &ctx).map_err(|e| SimError::Validation(
                    format!("cannot resolve ∂projection/∂{comp_name}: {e:?}")))?;
                out.push((local, resolved));
            }
            // Nonsmooth projection gradient — refused by the capability gate; skip.
            ir::deriv::DerivEntry::Unsupported { .. } => {}
        }
    }
    // This list's order is the summation order of
    // `dp[k] += g * state_sens[j*d + k]` in `ode_loglik_and_grad`'s
    // `StreamProjection::Expr` arm, and floating-point addition is not
    // associative. `CompGradMap` iteration is `HashMap` iteration, whose order
    // Rust seeds per process, so without this sort a `DerivedExpr` stream's
    // observation gradient would differ in its last bits from run to run.
    // `resolve_comp_grad_map` sorts `rate_state_grad` for the same reason.
    out.sort_by_key(|(local, _)| *local);
    Ok(out)
}

/// Resolve a `FlowBindings` projection's `∂proj/∂flow_binding` into a sorted
/// list of `(flow_slot, ResolvedExpr)`.
fn resolve_projection_flow_grad(
    grad: &ir::deriv::FlowGradMap,
    obs_flow_index: Option<&std::collections::HashMap<String, usize>>,
    compiled: &CompiledModel,
) -> Result<Vec<(usize, ResolvedExpr)>, crate::error::SimError> {
    use crate::error::SimError;
    use crate::resolved_expr::{resolve_expr, ResolveCtx};
    if grad.0.is_empty() {
        return Ok(Vec::new());
    }
    let flow_index = obs_flow_index.ok_or_else(|| {
        SimError::Validation(
            "projection_flow_grad present on an observation stream without FlowBindings".into(),
        )
    })?;
    let table_meta: Vec<(ir::table::OobPolicy, usize)> = compiled.model.tables.iter()
        .zip(&compiled.table_values_cache)
        .map(|(t, cached)| (t.out_of_bounds.clone(), cached.len()))
        .collect();
    let ctx = ResolveCtx {
        comp_index: &compiled.comp_index,
        param_index: &compiled.param_index,
        time_func_index: &compiled.time_func_index,
        table_index: &compiled.table_index,
        global_to_int: &compiled.global_to_int,
        global_to_real: &compiled.global_to_real,
        table_meta: &table_meta,
        binding_index: &compiled.binding_index,
        per_eval_index: &compiled.per_eval_index,
        const_values: &compiled.const_values,
        obs_flow_index: Some(flow_index),
    };
    let mut out = Vec::with_capacity(grad.0.len());
    for (name, entry) in grad.0.iter() {
        match entry {
            ir::deriv::DerivEntry::Grad(expr) => {
                let slot = *flow_index.get(name.as_str()).ok_or_else(|| {
                    SimError::Validation(format!(
                        "projection_flow_grad references unknown flow binding '{name}'"
                    ))
                })?;
                let resolved = resolve_expr(expr, &ctx).map_err(|e| SimError::Validation(
                    format!("cannot resolve ∂projection/∂{name}: {e:?}")))?;
                out.push((slot, resolved));
            }
            ir::deriv::DerivEntry::Unsupported { .. } => {}
        }
    }
    out.sort_by_key(|(slot, _)| *slot);
    Ok(out)
}

#[cfg(test)]
mod real_state_projection_tests {
    use super::StreamProjection;
    use crate::compiled_model::CompiledModel;
    use ir::expr::{BinOp, Expr};
    use ir::observation::Projection;

    /// `sir_reservoir`: integer S, I, R plus a real (ODE) reservoir `W`.
    /// `extra_bindings` are appended to the model's hoisted bindings.
    fn sir_reservoir(extra_bindings: Vec<ir::model::Binding>) -> CompiledModel {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let path = std::path::PathBuf::from(&manifest)
            .join("../../../ocaml/golden/sir_reservoir.ir.json");
        let mut model: ir::Model =
            ir::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for p in &mut model.parameters {
            if p.value.resolved_value().is_none() {
                p.value = p.value.with_value(0.5);
            }
        }
        model.bindings.extend(extra_bindings);
        CompiledModel::new(model).unwrap()
    }

    fn refusal(compiled: &CompiledModel, expr: Expr) -> String {
        match StreamProjection::from_ir(&Projection::DerivedExpr(expr), compiled, "env") {
            Ok(_) => panic!("a projection reading real state must be refused (gh#681)"),
            Err(e) => e,
        }
    }

    /// gh#681: the value path scores a `DerivedExpr` projection against a
    /// real state that is never written (always zero), so `I + W` is scored
    /// as `I`. Until the real state is threaded through, building the
    /// projection must refuse, naming the stream and the real compartment.
    #[test]
    fn derived_expr_reading_real_compartment_is_refused() {
        let compiled = sir_reservoir(vec![]);

        // `projected = I + W` — the issue's reproduction (a mixed pop_sum).
        let err = refusal(&compiled, Expr::pop_sum(vec!["I".into(), "W".into()]));
        assert!(err.contains("'env'") && err.contains("'W'") && err.contains("gh#681"),
            "the refusal must name the stream, the real compartment and the issue: {err}");

        // A bare real compartment inside arithmetic.
        let err = refusal(&compiled, Expr::bin_op(BinOp::Mul, Expr::const_(2.0), Expr::pop("W")));
        assert!(err.contains("'W'"), "{err}");
    }

    /// gh#681: the same zero is reached through a hoisted binding whose body
    /// reads the real compartment.
    #[test]
    fn derived_expr_reading_real_state_through_a_binding_is_refused() {
        let compiled = sir_reservoir(vec![ir::model::Binding {
            name: "W_obs".into(),
            expr: Expr::pop("W"),
        }]);
        let err = refusal(&compiled, Expr::binding_ref("W_obs"));
        assert!(err.contains("'W'") && err.contains("gh#681"), "{err}");
    }

    /// A Poisson observation of the state `I` whose `rate` is `rate_expr`.
    fn poisson_obs(rate_expr: Expr) -> ir::observation::ObservationModel {
        use ir::observation::{ColumnRole, Likelihood, ObsColumn, PoissonLikelihood};
        ir::observation::ObservationModel {
            name: "env".into(),
            source: "env".into(),
            columns: vec![
                ObsColumn { name: "time".into(), role: ColumnRole::Time },
                ObsColumn { name: "env".into(),
                            role: ColumnRole::Value(ir::parameter::ParamKind::Count) },
            ],
            scored: "env".into(),
            emit_schedule: None,
            stratum: vec![],
            covers: None,
            projection: Projection::CurrentPop("I".into()),
            projection_state_grad: Default::default(),
            projection_flow_grad: Default::default(),
            likelihood: Likelihood::Poisson(PoissonLikelihood {
                rate: ir::Diffable::new(rate_expr),
            }),
        }
    }

    fn build(
        compiled: CompiledModel, obs: ir::observation::ObservationModel,
    ) -> Result<super::MultiStreamObsModel, crate::error::SimError> {
        let compiled = std::sync::Arc::new(compiled);
        let projection = StreamProjection::from_ir(&obs.projection, &compiled, &obs.name)
            .unwrap();
        let bound = crate::inference::BoundObs::bind(0.0, vec![super::StreamSpec::dense(
            0.0, projection, obs, crate::inference::dense_cells(vec![3.0]), vec![7.0],
        )]).unwrap().0;
        super::MultiStreamObsModel::new(bound, compiled)
    }

    /// gh#681, the likelihood-argument half: `rate = projected + W` is
    /// evaluated against the same never-written real state as the projection,
    /// so it is scored as `rate = projected`. Building the model must refuse.
    #[test]
    fn likelihood_argument_reading_real_compartment_is_refused() {
        let rate = Expr::bin_op(BinOp::Add, Expr::Projected(ir::expr::ProjectedExpr {
            projected: () }), Expr::pop("W"));
        let err = match build(sir_reservoir(vec![]), poisson_obs(rate)) {
            Ok(_) => panic!("a likelihood argument reading real state must be refused (gh#681)"),
            Err(e) => format!("{e}"),
        };
        assert!(err.contains("'env'") && err.contains("'W'") && err.contains("rate")
            && err.contains("gh#681"),
            "the refusal must name the stream, the argument, the compartment and the issue: {err}");

        // An integer-only argument still builds.
        let ok_rate = Expr::bin_op(BinOp::Mul, Expr::const_(0.5), Expr::binding_ref("N"));
        build(sir_reservoir(vec![]), poisson_obs(ok_rate))
            .expect("an integer-only likelihood argument must still build");
    }

    /// gh#681: the emission builders (`simulate --obs`, `camdl predict`) must
    /// return the refusal as an error the CLI can report, not panic with it.
    #[test]
    fn obs_samplers_return_the_real_state_refusal_as_an_error() {
        use crate::inference::obs_model::{compile_obs_mean_pf, compile_obs_sample_pf};
        let compiled = std::sync::Arc::new(sir_reservoir(vec![]));
        let params = compiled.default_params.clone();
        let rate = Expr::bin_op(BinOp::Add, Expr::Projected(ir::expr::ProjectedExpr {
            projected: () }), Expr::pop("W"));
        let obs = poisson_obs(rate);
        let err = match compile_obs_sample_pf(&obs, compiled.clone(), &params) {
            Ok(_) => panic!("the sampler builder must refuse (gh#681)"),
            Err(e) => format!("{e}"),
        };
        assert!(err.contains("'env'") && err.contains("'W'") && err.contains("gh#681"), "{err}");
        assert!(compile_obs_mean_pf(&obs, compiled.clone(), &params).is_err(),
            "the mean builder must refuse (gh#681)");

        // Control: an integer-only rate still builds both.
        let ok = poisson_obs(Expr::binding_ref("N"));
        assert!(compile_obs_sample_pf(&ok, compiled.clone(), &params).is_ok());
        assert!(compile_obs_mean_pf(&ok, compiled, &params).is_ok());
    }

    /// Integer-only projections, including through an integer-only binding
    /// (`N = S + I + R`), are unaffected.
    #[test]
    fn derived_expr_over_integer_state_is_accepted() {
        let compiled = sir_reservoir(vec![]);
        for expr in [
            Expr::pop_sum(vec!["S".into(), "I".into()]),
            Expr::bin_op(BinOp::Div, Expr::pop("I"), Expr::binding_ref("N")),
        ] {
            StreamProjection::from_ir(&Projection::DerivedExpr(expr), &compiled, "env")
                .expect("an integer-only projection must still build");
        }
    }
}

#[cfg(test)]
mod projection_state_grad_tests {
    use super::resolve_projection_state_grad;
    use crate::compiled_model::CompiledModel;
    use ir::deriv::{CompGradMap, DerivEntry};
    use ir::expr::{ConstExpr, Expr};
    use ir::model::CompartmentKind;
    use std::collections::HashMap;

    /// A `∂proj/∂(real compartment)` entry is dropped, not an error: real
    /// compartments carry no int-local forward sensitivity, and the gradient
    /// gate refuses any model with real compartments, so the entry is never
    /// scored. Erroring here would break the shared obs-model constructor for
    /// the gradient-free methods (`mh`/`pgas`/…), which never read it.
    /// `sir_reservoir` has a real reservoir compartment.
    #[test]
    fn resolve_drops_real_compartment_entries_without_error() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let path = std::path::PathBuf::from(&manifest)
            .join("../../../ocaml/golden/sir_reservoir.ir.json");
        let mut model: ir::Model =
            ir::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        // Fill any unresolved parameter so CompiledModel::new resolves (the value
        // is irrelevant — this test resolves only constant gradient expressions).
        for p in &mut model.parameters {
            if p.value.resolved_value().is_none() {
                p.value = p.value.with_value(0.5);
            }
        }
        let compiled = CompiledModel::new(model).unwrap();

        // Find an int compartment and the real (reservoir) compartment by kind, so
        // the test doesn't hard-code names.
        let int_comp = compiled.model.compartments.iter()
            .find(|c| matches!(c.kind, CompartmentKind::Integer)).unwrap().name.clone();
        let real_comp = compiled.model.compartments.iter()
            .find(|c| matches!(c.kind, CompartmentKind::Real)).unwrap().name.clone();

        // A mixed projection gradient touching both.
        let mut inner: HashMap<String, DerivEntry> = HashMap::new();
        inner.insert(int_comp.clone(), DerivEntry::Grad(Expr::Const(ConstExpr { value: 1.0 })));
        inner.insert(real_comp, DerivEntry::Grad(Expr::Const(ConstExpr { value: 2.0 })));

        let resolved = resolve_projection_state_grad(&CompGradMap(inner), None, &compiled)
            .expect("a real-compartment gradient entry must be dropped, not an error");
        // Only the int compartment survives; the real one is skipped.
        assert_eq!(resolved.len(), 1, "the real compartment entry must be dropped");
        let expected = compiled.global_to_int[compiled.comp_index[int_comp.as_str()]].unwrap();
        assert_eq!(resolved[0].0, expected, "the surviving entry is the int compartment");
    }

    /// gh#682: the resolved `∂projection/∂compartment` list must be ordered by
    /// compartment index. Its order is the summation order of
    /// `∂projected/∂θ_k = Σ_j (∂proj/∂x_j)·state_sens[j,k]` in
    /// `ode_loglik_and_grad`, and `HashMap` iteration order is per-process random,
    /// so an unordered list makes the ODE observation gradient differ in its last
    /// bits from run to run.
    ///
    /// Each iteration builds a fresh `HashMap` (`RandomState` re-keys per map), so
    /// twelve rounds over four compartments leave an accidental pass — a random
    /// order is sorted about one time in 24 — vanishingly unlikely.
    #[test]
    fn resolve_orders_projection_state_grad_by_compartment_index() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let path = std::path::PathBuf::from(&manifest)
            .join("../../../ocaml/golden/seir_observations.ir.json");
        let mut model: ir::Model =
            ir::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for p in &mut model.parameters {
            if p.value.resolved_value().is_none() {
                p.value = p.value.with_value(0.5);
            }
        }
        let compiled = CompiledModel::new(model).unwrap();

        let int_comps: Vec<String> = compiled.model.compartments.iter()
            .filter(|c| matches!(c.kind, CompartmentKind::Integer))
            .map(|c| c.name.clone())
            .collect();
        assert!(int_comps.len() >= 2, "need several int compartments to order");

        for round in 0..12 {
            let mut inner: HashMap<String, DerivEntry> = HashMap::new();
            for (i, name) in int_comps.iter().enumerate() {
                inner.insert(
                    name.clone(),
                    DerivEntry::Grad(Expr::Const(ConstExpr { value: i as f64 + 1.0 })),
                );
            }
            let resolved = resolve_projection_state_grad(&CompGradMap(inner), None, &compiled).unwrap();
            let idxs: Vec<usize> = resolved.iter().map(|(j, _)| *j).collect();
            assert_eq!(idxs.len(), int_comps.len(), "every int compartment resolves");
            assert!(
                idxs.windows(2).all(|w| w[0] < w[1]),
                "round {round}: ∂projection/∂compartment is not ordered by compartment \
                 index: {idxs:?}"
            );
        }
    }
}

/// Severity of a [`Finding`] emitted by [`BoundObs::bind`]. `Error` is fatal
/// (no `BoundObs` escapes); `Warn`/`Info` are advisory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warn,
    Info,
}

/// A single diagnostic produced while validating observation streams. The
/// `message` is the located, actionable text: it names the stream, the
/// offending rows or times, and the fix.
#[derive(Debug, Clone)]
pub struct Finding {
    pub severity: Severity,
    pub message: String,
}

/// Outcome of validating a set of observation streams. Carries the findings;
/// the verdict is computed from them, not stored.
#[derive(Debug, Clone)]
pub struct BindReport {
    findings: Vec<Finding>,
}

impl BindReport {
    fn new(findings: Vec<Finding>) -> Self {
        BindReport { findings }
    }

    pub fn findings(&self) -> &[Finding] {
        &self.findings
    }

    /// The most severe finding's severity, `Info` when there are none.
    pub fn verdict(&self) -> Severity {
        if self.findings.iter().any(|f| f.severity == Severity::Error) {
            Severity::Error
        } else if self.findings.iter().any(|f| f.severity == Severity::Warn) {
            Severity::Warn
        } else {
            Severity::Info
        }
    }

    /// True iff any finding is an `Error`. Equivalent to
    /// `self.verdict() == Severity::Error`, but reads at the call site.
    pub fn is_fatal(&self) -> bool {
        self.findings.iter().any(|f| f.severity == Severity::Error)
    }

    /// Render the findings as a single, newline-joined diagnostic string for
    /// surfacing through a CLI error path. One line per finding, prefixed by
    /// its severity.
    pub fn render(&self) -> String {
        self.findings
            .iter()
            .map(|f| match f.severity {
                Severity::Error => format!("error: {}", f.message),
                Severity::Warn => format!("warning: {}", f.message),
                Severity::Info => format!("info: {}", f.message),
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// One validated stream inside a [`BoundObs`]. Private — the only way to
/// obtain a `BoundStream` is through [`BoundObs::bind`].
///
/// Each stream keeps its own schedule (`times`) and records its membership in
/// the shared union axis (`at_union`). `cells` and `aux` are indexed by this
/// stream's own observation index, not the union index.
struct BoundStream {
    ir_model: ir::observation::ObservationModel,
    projection: StreamProjection,
    /// Per-observation cells, indexed by this stream's own observation index
    /// (`cells.len() == times.len()`). `None` is a hole: a scheduled
    /// observation whose value is missing (no likelihood term; the incidence
    /// bin still resets, because the stream is scheduled here). Distinct from
    /// "not scheduled" (a sibling's union time), which is `at_union == None`.
    cells: Vec<Option<ObsCell>>,
    /// Membership of this stream in the union axis: for each union index,
    /// `Some(local)` if this stream is scheduled at that time (`local` indexes
    /// `cells`/`times`/`aux`), `None` if not (a sibling's time, or a reset-only
    /// boundary). Invariant (`bind`): `at_union.len() == BoundObs.times.len()`.
    at_union: Vec<Option<usize>>,
    /// Where this stream's accumulator resets, per union index, a schedule
    /// independent of where it scores. For an interval stream it is the set of
    /// period starts strictly inside the run, which includes a leading
    /// boundary no observation closes whenever the first period opens after
    /// the run's start; for an instant stream it is empty, there being no
    /// accumulator. Invariant (`bind`):
    /// `reset_at_union.len() == BoundObs.times.len()`.
    reset_at_union: Vec<bool>,
    /// What this stream's observations are, instants or periods. Carried into
    /// the model so that it can report what each scored value covered
    /// ([`MultiStreamObsModel::per_stream_coverage`]).
    times: StreamTimes,
    /// Per-observation auxiliary data (a binomial denominator `n = tested`, a
    /// person-time offset), indexed by this stream's own observation index,
    /// each a name→value list the likelihood reads by `Expr::ObsColumnRef`.
    /// An entry is empty when the stream references no aux column or the
    /// cell is a hole. Invariant (`bind`): `aux.len() == cells.len()`, and at
    /// a non-hole cell every referenced aux column is present.
    aux: Vec<Vec<(String, f64)>>,
}

/// A validated, model-shaped observation set. The only way to obtain one is
/// [`BoundObs::bind`], which checks every construction-time invariant, so
/// [`MultiStreamObsModel::new`] consumes it without re-checking.
///
/// `times` is the union axis: every stream's scoring times and every declared
/// period start inside the run, sorted, with boundaries within
/// [`TIME_TIE_EPS`] merged. Each stream carries its own schedule and an
/// `at_union` membership map; a homogeneous model is the special case where
/// every stream is scheduled at every union time. Holes (scheduled but
/// missing) live in each stream's `cells`; not scheduled (a sibling's
/// cadence) is `at_union == None`.
pub struct BoundObs {
    /// The union observation axis.
    times: Vec<f64>,
    streams: Vec<BoundStream>,
}

impl BoundObs {
    /// Validate and construct from per-stream raw [`StreamSpec`]s. The checks,
    /// each a fatal finding naming the stream:
    ///
    /// - at least one stream;
    /// - each stream has at least one observation, its scoring times are
    ///   finite and strictly increasing, and it has one cell per time;
    /// - the stream's `times` variant (instants or periods) is the kind its
    ///   projection reads, and declared periods do not overlap;
    /// - every aux column the likelihood reads is present at each row with a
    ///   value, and a trial count is a non-negative whole number no smaller
    ///   than the value.
    ///
    /// Streams may sit on different cadences: there is no requirement that
    /// one stream's times equal another's.
    ///
    /// On any `Error` finding the result is `Err(report)` and no `BoundObs`
    /// escapes. Otherwise it merges every stream's schedule, and every
    /// declared period's start, to the union axis and returns
    /// `Ok((bound, report))`. Each stream carries two maps over that axis:
    /// `at_union`, its own local cell index where it scores (`None` where it
    /// does not), and `reset_at_union`, where its accumulator resets. The two
    /// coincide when every period opens at the previous one's stop and the
    /// first at the run's start; a first period opening later puts a boundary
    /// on the axis where nothing scores and one bin resets.
    ///
    /// A row with no trials and a zero count is turned into a hole here, so
    /// the filters treat it as they treat an `NA` row.
    ///
    /// `run_start` is the simulation's `t_start`. A period that opens at the
    /// run's start contributes no boundary: every accumulator is empty there by
    /// construction, so a reset would be a no-op, one that costs a zero-length
    /// filter step and a resampling draw, moving every Monte Carlo estimate off
    /// its path. A period opening before the run is the loader's error to
    /// raise, not this function's; one opening after it keeps its boundary,
    /// which is the leading-edge reset the declaration exists to state.
    pub fn bind(
        run_start: f64,
        mut streams: Vec<StreamSpec>,
    ) -> Result<(BoundObs, BindReport), BindReport> {
        let mut findings: Vec<Finding> = Vec::new();

        // (1) Empty stream list.
        if streams.is_empty() {
            findings.push(Finding {
                severity: Severity::Error,
                message: "at least one observation stream required".to_string(),
            });
            return Err(BindReport::new(findings));
        }

        // (2,3) Per-stream schedule validity. Each stream has its own
        // schedule, so the checks run per stream. Findings accumulate; the
        // union is built only from validated schedules below.
        for spec in &streams {
            // The stream's schedule: the boundary each observation is scored
            // at, derived from `spec.times` (a declared period closes at its
            // own stop, not at the row's label).
            let closes = spec.times.closes();
            // (2) Empty observation series — a header row but no data rows.
            // Left unchecked this panics downstream (`closes[0]` on a
            // zero-length vec).
            if closes.is_empty() {
                findings.push(Finding {
                    severity: Severity::Error,
                    message: format!(
                        "observation stream '{}' has no observations — the data file \
                         has a header row but no data rows. A particle filter needs at \
                         least one observation; check that the --data file is non-empty \
                         and that its time/value columns parse.",
                        spec.ir_model.name
                    ),
                });
            }
            // Non-finite times (NaN / ±inf) must be rejected here: the union
            // merge sorts the times, and `NaN.partial_cmp` is `None`, which
            // would panic the sort. The CLI time-column parser also refuses a
            // non-finite time with a located message; this check keeps `bind`
            // from panicking on any input.
            if let Some(bad) = closes.iter().find(|t| !t.is_finite()) {
                findings.push(Finding {
                    severity: Severity::Error,
                    message: format!(
                        "observation stream '{}' has a non-finite observation time \
                         ({}); times must be finite — NaN and infinities are not valid \
                         observation times. Fix or remove the offending data row.",
                        spec.ir_model.name, bad
                    ),
                });
            }
            // (3) Each stream's own observation times must be strictly
            // increasing.
            if let Some(w) = closes.windows(2).find(|w| w[1] <= w[0]) {
                findings.push(Finding {
                    severity: Severity::Error,
                    message: format!(
                        "observation stream '{}' has non-increasing observation \
                         times ({} then {}); observation times must be strictly increasing — \
                         remove duplicate rows or sort the --data file by time.",
                        spec.ir_model.name, w[0], w[1]
                    ),
                });
            }
            // Cells are indexed by this stream's own schedule:
            // `cells.len() == closes.len()` (the `at_union` walk indexes
            // `cells[local]` for each scheduled union time).
            if spec.observations.len() != closes.len() {
                findings.push(Finding {
                    severity: Severity::Error,
                    message: format!(
                        "observation stream '{}': {} cells but {} observation times \
                         (internal binder error — cells must match the stream's own \
                         schedule length)",
                        spec.ir_model.name, spec.observations.len(), closes.len()
                    ),
                });
            }
            // (3b) The `times` variant must agree with what the projection
            // reads. An accumulating projection reads an interval and a state
            // read reads an instant, so a disagreement is an illegal state
            // rather than a choice.
            if spec.times.temporal_kind() != spec.projection.temporal_kind() {
                use ir::observation::TemporalKind;
                let (carries, reads) = match spec.projection.temporal_kind() {
                    TemporalKind::Interval => (
                        "instant readings",
                        "accumulates a flow over an interval (incidence)",
                    ),
                    TemporalKind::Instant => (
                        "periods to accumulate over",
                        "reads state at an instant (prevalence, or a derived expression)",
                    ),
                };
                findings.push(Finding {
                    severity: Severity::Error,
                    message: format!(
                        "observation stream '{}' carries {}, but its projection {} — \
                         only an accumulating projection has a window to state, and \
                         only a state read is an instant.",
                        spec.ir_model.name, carries, reads
                    ),
                });
            }
            // Declared periods must be ordered and must not overlap: an overlap
            // would score the shared span twice. A gap is legal here. The
            // flow between two periods belongs to no bin, and the
            // start-anchored reset schedule discards it without a special
            // case: the bin scores at the earlier stop, keeps accumulating
            // through the gap with nothing reading it, and is zeroed when the
            // next period opens. Whether a gap is *intended* is a question
            // about the `covers` form (a missing row under `covers = day(t)`
            // is a mistake; a stated gap under `window_start`/`window_stop`
            // is the point), and this binder cannot see the form; the loader,
            // which can, enforces that rule.
            //
            // A period need not end at the row's own label: `covers = day(D)`
            // closes at `D + 1`. The schedule is derived from the stops
            // (`StreamTimes::closes`), so there is no second time vector for
            // a window to disagree with.
            //
            // A start within `TIME_TIE_EPS` of the previous stop is the same
            // boundary computed two ways (a label plus a span against the
            // next label), not an overlap.
            if let Some(periods) = spec.times.periods() {
                for (i, w) in periods.windows(2).enumerate() {
                    if w[1].start() < w[0].stop() - TIME_TIE_EPS {
                        findings.push(Finding {
                            severity: Severity::Error,
                            message: format!(
                                "observation stream '{}': declared period {} covers \
                                 [{}, {}) but period {} starts at {} — they overlap, \
                                 so the flow in the shared span would be scored \
                                 twice. Check the declared width against the spacing \
                                 between rows.",
                                spec.ir_model.name, i, w[0].start(), w[0].stop(),
                                i + 1, w[1].start()
                            ),
                        });
                    }
                }
            }
        }

        // An empty aux vector means "this stream declares no aux columns", the
        // common scalar-outcome case (every `StreamSpec::dense` site already
        // fills it length-matched). Normalize it to per-observation empties so
        // the downstream `aux.len() == cells.len()` invariant holds. A non-empty
        // but wrong-length aux is a hard error below (a binder bug).
        for spec in &mut streams {
            if spec.aux.is_empty() && !spec.observations.is_empty() {
                spec.aux = vec![Vec::new(); spec.observations.len()];
            }
        }

        // (5) Per-observation auxiliary data: the aux vector must be
        // length-matched to the cells, every referenced aux column present at
        // a non-hole cell, and a trial count a non-negative whole number no
        // smaller than the value (`scored_row_findings`).
        for spec in &streams {
            let stream_name = &spec.ir_model.name;
            let required = aux_refs_in_likelihood(&spec.ir_model.likelihood);
            let trials = trials_expr(&spec.ir_model.likelihood);
            let close_times = spec.times.closes();
            // Zero-trial rows are reported once per stream with the row list,
            // not once per row.
            let mut zero_denom_rows: Vec<usize> = Vec::new();

            if spec.aux.len() != spec.observations.len() {
                findings.push(Finding {
                    severity: Severity::Error,
                    message: format!(
                        "observation stream '{}': aux data has {} rows but {} \
                         observation cells (internal binder error)",
                        stream_name, spec.aux.len(), spec.observations.len()
                    ),
                });
                continue;
            }

            for (i, (cell, aux_row)) in
                spec.observations.iter().zip(spec.aux.iter()).enumerate()
            {
                // A held-out value is checked as an observed one is: its
                // likelihood is evaluated for scoring, so `binomial(n = NaN)`
                // must be as unconstructible there. It is not counted in the
                // zero-trials warning below, which is about rows the filter
                // treats as `NA`.
                let (observed, held_out) = match cell {
                    // A hole scores no term; the missing-together rule made it a
                    // hole upstream, so no aux check applies here.
                    None => continue,
                    Some(ObsCell::Scalar(v)) => (*v, false),
                    Some(ObsCell::HeldOut(v)) => (*v, true),
                };
                let who = format!("row {i}");
                let (row_findings, zero_trials) = scored_row_findings(
                    stream_name, &who, close_times.get(i).copied(), observed, aux_row,
                    &required, trials,
                );
                findings.extend(row_findings);
                if zero_trials && !held_out {
                    zero_denom_rows.push(i);
                }
            }

            // One warning per stream, naming the rows, so a zero-effort row is
            // not silently indistinguishable from a missing one. `NA` means
            // "we do not know what happened"; `n = 0` means "we know nobody
            // was examined". The filters treat them as one row (below), and
            // they are different claims about the world.
            if !zero_denom_rows.is_empty() {
                let shown: Vec<String> =
                    zero_denom_rows.iter().take(8).map(|r| r.to_string()).collect();
                let more = if zero_denom_rows.len() > 8 {
                    format!(", +{} more", zero_denom_rows.len() - 8)
                } else {
                    String::new()
                };
                findings.push(Finding {
                    severity: Severity::Warn,
                    message: format!(
                        "observation stream '{}': {} of {} rows have {} = 0 \
                         (rows {}{}). With no trials there is one possible outcome, so \
                         these rows carry no information and are fitted exactly as NA rows \
                         are. If those rows are MISSING rather than zero-effort, write them \
                         as NA, so the data file says so.",
                        stream_name,
                        zero_denom_rows.len(),
                        spec.observations.len(),
                        trials.map(trials_label).unwrap_or_else(|| "?".to_string()),
                        shown.join(", "),
                        more,
                    ),
                });
            }
        }

        let report = BindReport::new(findings);
        if report.is_fatal() {
            return Err(report);
        }

        // A row whose likelihood is the same for every particle and every
        // parameter vector, by its structure alone, is missing to the filters.
        // It becomes a hole here, so that it and an `NA` row are one row to
        // everything downstream: no assimilation event, no likelihood term, no
        // resampling, no IF2 perturbation. The only such row the binder knows
        // without analysing the likelihood symbolically is a binomial or
        // beta-binomial count with zero trials read from the data (`0` of `0`):
        // with no trials there is one possible outcome, and the kernels score
        // it exactly 0 whatever the other arguments are. A positive count
        // against zero trials was refused above and never reaches here.
        for spec in &mut streams {
            let Some(n_expr) = trials_expr(&spec.ir_model.likelihood) else { continue };
            for (cell, aux_row) in spec.observations.iter_mut().zip(spec.aux.iter()) {
                // Only an observed value: a held-out one is already missing to
                // the filters, and scoring it at zero trials gives exactly 0.
                let zero_count = match cell {
                    Some(ObsCell::Scalar(v)) => *v == 0.0,
                    Some(ObsCell::HeldOut(_)) | None => false,
                };
                if zero_count && static_trials(n_expr, aux_row) == Some(0.0) {
                    *cell = None;
                }
            }
        }

        // Union axis: the sorted-unique merge of every boundary the integrator
        // must stop at: every stream's schedule (where it scores), plus every
        // declared period's start (where its bin resets) that lies inside the
        // run. For contiguous periods each start after the first coincides
        // with the previous stop and dedups away; the first start is the one
        // new boundary, the one that lets the first bin open where the
        // declaration says instead of at `t_start`, unless it is `t_start`,
        // where the bin is already empty and a boundary would only cost a
        // resampling draw (see the doc comment). Two boundaries within
        // [`TIME_TIE_EPS`] are one instant: a stop is a label plus a span and
        // the next start is the next label, and off a whole-unit axis
        // (`day(time)` on `'weeks`, span 1/7) the two arithmetics land a few
        // ulps apart on the same boundary.
        let inside_run = |start: f64| start > run_start + TIME_TIE_EPS;
        let same = |a: f64, b: f64| (a - b).abs() <= TIME_TIE_EPS;
        let mut times: Vec<f64> = streams
            .iter()
            .flat_map(|s| {
                let mut b = s.times.closes();
                if let Some(ps) = s.times.periods() {
                    b.extend(ps.iter().map(Period::start).filter(|&st| inside_run(st)));
                }
                b
            })
            .collect();
        // Finiteness is enforced by the per-stream validation above (a
        // non-finite time is a fatal finding → early return before this sort),
        // so `partial_cmp` never returns `None` here.
        times.sort_by(|a, b| a.partial_cmp(b).expect("observation times are finite (checked above)"));
        times.dedup_by(|later, kept| same(*later, *kept));

        // Each stream keeps its own schedule; `at_union` records, per union
        // index, this stream's own local cell index (or `None` where a sibling
        // observes but this stream does not). Built by a two-pointer walk over
        // the sorted union and the stream's own sorted (subset) schedule.
        let bound_streams = streams
            .into_iter()
            .map(|spec| {
                let closes = spec.times.closes();
                let mut at_union = Vec::with_capacity(times.len());
                let mut local = 0usize;
                for &ut in &times {
                    if local < closes.len() && same(closes[local], ut) {
                        at_union.push(Some(local));
                        local += 1;
                    } else {
                        at_union.push(None);
                    }
                }
                debug_assert_eq!(
                    local, closes.len(),
                    "every stream observation time must appear in the union",
                );
                // Where this stream's bin resets: its own schedule, distinct
                // from where it scores.
                let reset_at_union: Vec<bool> = match spec.times.periods() {
                    // Declared: the bin opens at each period's start. Starts are
                    // strictly increasing (ordering checked above) and every
                    // one inside the run was merged into the union, so the same
                    // two-pointer walk that built `at_union` applies. There is
                    // no reset at the final stop: no period opens there. A start
                    // at the run's own start has no boundary and needs no reset.
                    Some(periods) => {
                        let starts: Vec<f64> = periods
                            .iter()
                            .map(Period::start)
                            .filter(|&st| inside_run(st))
                            .collect();
                        let mut out = Vec::with_capacity(times.len());
                        let mut k = 0usize;
                        for &ut in &times {
                            if k < starts.len() && same(starts[k], ut) {
                                out.push(true);
                                k += 1;
                            } else {
                                out.push(false);
                            }
                        }
                        debug_assert_eq!(
                            k, starts.len(),
                            "every declared period start must appear in the union",
                        );
                        out
                    }
                    None => match spec.times.temporal_kind() {
                        // An interval stream with no declared periods: reset
                        // right after scoring, at every stop.
                        ir::observation::TemporalKind::Interval =>
                            at_union.iter().map(|o| o.is_some()).collect(),
                        // Instant: no accumulator, so nothing ever resets,
                        // stated here rather than borrowed from the score map.
                        ir::observation::TemporalKind::Instant => vec![false; times.len()],
                    },
                };
                BoundStream {
                    ir_model: spec.ir_model,
                    projection: spec.projection,
                    cells: spec.observations,
                    at_union,
                    reset_at_union,
                    times: spec.times,
                    aux: spec.aux,
                }
            })
            .collect();

        Ok((BoundObs { times, streams: bound_streams }, report))
    }

    /// The union observation axis: every stream's scoring times and every
    /// declared period start inside the run, sorted and merged.
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// Whether union index `union_idx` is an assimilation event: some stream
    /// scheduled there holds an observed value (not a hole or a held-out
    /// value). A reset-only boundary (a declared period's start) schedules no
    /// stream; a row every stream holds as `NA` schedules them all and
    /// observes none. [`MultiStreamObsModel`] records this at construction and
    /// answers [`ObservationModel::assimilates_at`](super::traits::ObservationModel::assimilates_at)
    /// from the record.
    pub fn assimilates_at(&self, union_idx: usize) -> bool {
        self.streams.iter().any(|s| match s.at_union[union_idx] {
            Some(local) => match s.cells[local] {
                Some(ObsCell::Scalar(_)) => true,
                // A held-out value is never assimilated.
                Some(ObsCell::HeldOut(_)) | None => false,
            },
            None => false,
        })
    }

    /// Whether some stream scheduled at union index `union_idx` holds a
    /// held-out value, which the scoring likelihood evaluates there.
    pub fn holds_held_out_at(&self, union_idx: usize) -> bool {
        self.streams.iter().any(|s| match s.at_union[union_idx] {
            Some(local) => match s.cells[local] {
                Some(ObsCell::HeldOut(_)) => true,
                Some(ObsCell::Scalar(_)) | None => false,
            },
            None => false,
        })
    }

    /// How many union indices are assimilation events. IF2 perturbs and cools
    /// once per such event, so this is the count its cooling is sized from.
    pub fn n_assimilation_events(&self) -> usize {
        (0..self.times.len()).filter(|&u| self.assimilates_at(u)).count()
    }

    /// What stream `stream_idx`'s observations are: its instants, or the
    /// periods its rows cover.
    pub fn stream_times(&self, stream_idx: usize) -> &StreamTimes {
        &self.streams[stream_idx].times
    }

    /// Test-only: a stream's `at_union` membership over the union axis.
    #[cfg(test)]
    pub(crate) fn at_union_for_test(&self, stream_idx: usize) -> &[Option<usize>] {
        &self.streams[stream_idx].at_union
    }

    /// Test-only: where a stream's accumulator resets, over the union axis.
    #[cfg(test)]
    pub(crate) fn reset_at_union_for_test(&self, stream_idx: usize) -> &[bool] {
        &self.streams[stream_idx].reset_at_union
    }
}

/// A half-open observation period, `[start, stop)`, on the model's internal
/// time axis. Constructed only through [`Period::new`], which refuses a
/// non-finite endpoint and `stop <= start`, so a `Period` in hand is a
/// non-empty, correctly ordered window.
///
/// An interval stream ([`StreamProjection::temporal_kind`] is `Interval`)
/// carries one `Period` per observation ([`StreamTimes::Intervals`]), built
/// from the stream's `covers` declaration rather than inferred from row
/// spacing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Period {
    start: f64,
    stop: f64,
}

impl Period {
    /// The only constructor. Rejects a non-finite endpoint or `stop <= start`
    /// (zero- or negative-width), naming both endpoints.
    pub fn new(start: f64, stop: f64) -> Result<Self, String> {
        if !start.is_finite() || !stop.is_finite() {
            return Err(format!(
                "a period's endpoints must be finite (got start={start}, stop={stop})"
            ));
        }
        // No NaN arm is needed: the finiteness check above has already
        // returned on a NaN endpoint.
        if stop <= start {
            return Err(format!(
                "a period must have positive width (stop > start); got \
                 [{start}, {stop})"
            ));
        }
        Ok(Period { start, stop })
    }

    pub fn start(&self) -> f64 {
        self.start
    }

    pub fn stop(&self) -> f64 {
        self.stop
    }

    pub fn width(&self) -> f64 {
        self.stop - self.start
    }

    /// Contiguous periods closing at each of `stops`, the first opening at
    /// `open_at`: `[open_at, s₀), [s₀, s₁), …`. This is the schedule a stream
    /// declaring `covers = closing_at(time, Δ)` has when Δ equals the row
    /// spacing, and the shape a fixture means when all it states is a list of
    /// observation times. Fails on the first pair that is not strictly
    /// increasing — including a first stop equal to `open_at`, which would be
    /// a zero-width bin.
    pub fn contiguous(open_at: f64, stops: &[f64]) -> Result<Vec<Period>, String> {
        let mut prev = open_at;
        stops
            .iter()
            .map(|&stop| {
                let p = Period::new(prev, stop)?;
                prev = stop;
                Ok(p)
            })
            .collect()
    }
}

/// When a stream's observations happen. The variant is fixed by the
/// stream's projection: an accumulating projection (`incidence(...)`,
/// `FlowSum`) reads an interval, a state read (`projected = I`) reads an
/// instant. `bind` rejects a variant that disagrees with the projection.
///
/// There is no variant for an interval stream that has not said what its rows
/// cover: the compiler requires the declaration (E350), the loader builds the
/// periods from it, and a fixture states them with [`Self::contiguous_for`].
///
/// The closing boundaries are derived from the periods, never stored beside
/// them: [`Self::closes`] is the only source of a stream's schedule, so a
/// declared window and the time it is scored at cannot disagree.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamTimes {
    /// Read the state at each instant. One boundary per observation.
    Instants(Vec<f64>),
    /// Accumulate over each declared half-open period. The row's own label
    /// need not be its scoring time: `covers = day(D)` puts row `D` in the
    /// bucket closing at `D + 1`.
    Intervals(Vec<Period>),
}

impl StreamTimes {
    /// The stream's schedule: the boundary each observation is scored at. For
    /// an instant reading that is the instant itself; for a period it is the
    /// period's stop.
    pub fn closes(&self) -> Vec<f64> {
        match self {
            StreamTimes::Instants(ts) => ts.clone(),
            StreamTimes::Intervals(ps) => ps.iter().map(Period::stop).collect(),
        }
    }

    /// One entry per observation, in every variant.
    pub fn len(&self) -> usize {
        match self {
            StreamTimes::Instants(ts) => ts.len(),
            StreamTimes::Intervals(ps) => ps.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The periods, or `None` for an instant stream.
    pub fn periods(&self) -> Option<&[Period]> {
        match self {
            StreamTimes::Intervals(ps) => Some(ps),
            StreamTimes::Instants(_) => None,
        }
    }

    /// The kind this variant claims, for agreement-checking against the
    /// stream's projection.
    pub fn temporal_kind(&self) -> ir::observation::TemporalKind {
        use ir::observation::TemporalKind;
        match self {
            StreamTimes::Instants(_) => TemporalKind::Instant,
            StreamTimes::Intervals(_) => TemporalKind::Interval,
        }
    }

    /// The times a stream with `projection` reads at when all a fixture states
    /// is a list of labels: the labels themselves for a state read, and for an
    /// accumulating projection the contiguous periods closing at each label,
    /// the first opening at `open_at` — the run's start
    /// ([`Period::contiguous`]). The loader never calls this; it builds the
    /// periods from the stream's `covers` declaration.
    pub fn contiguous_for(
        projection: &StreamProjection,
        open_at: f64,
        labels: Vec<f64>,
    ) -> Result<Self, String> {
        use ir::observation::TemporalKind;
        Ok(match projection.temporal_kind() {
            TemporalKind::Instant => StreamTimes::Instants(labels),
            TemporalKind::Interval => StreamTimes::Intervals(Period::contiguous(open_at, &labels)?),
        })
    }

    /// What row `k` was accumulated over: a period answers from its own
    /// endpoints; an instant has no span.
    pub fn coverage(&self, k: usize) -> Coverage {
        match self {
            StreamTimes::Instants(_) => Coverage::Instant,
            StreamTimes::Intervals(ps) => {
                Coverage::Interval { start: ps[k].start(), stop: ps[k].stop() }
            }
        }
    }
}

/// One observation stream.
struct Stream {
    /// IR-level observation block name. Used by `stream_names()` for
    /// output schemas (`paths.tsv` columns, posterior-predictive
    /// labels).
    name: String,
    projection: StreamProjection,
    /// ∂projection/∂compartment for a `DerivedExpr` (nonlinear) projection,
    /// resolved and keyed by int-local compartment index (matching `state_sens`).
    /// The ODE observation gradient evaluates each at the trajectory state and
    /// sums its products with the forward sensitivity,
    /// `∂projected/∂θ = Σ_j (∂proj/∂x_j)·∂x_j/∂θ`. Empty for the other
    /// projections, whose gradient `ode_loglik_and_grad` reads directly.
    projection_state_grad: Vec<(usize, ResolvedExpr)>,
    /// ∂projection/∂flow_binding for a `FlowBindings { projected: Some(e) }`
    /// projection, keyed by local flow slot `0..bindings.len()`.
    projection_flow_grad: Vec<(usize, ResolvedExpr)>,
    /// Resolved likelihood expression tree, evaluated with the parameters of
    /// each call.
    resolved: ResolvedLikelihood,
    /// Membership over the model's union observation axis: for each union
    /// index, `Some(local)` if this stream is scheduled there (`local` indexes
    /// `observations`/`aux`), `None` if not scheduled (a sibling's cadence,
    /// no term). For a homogeneous model `at_union[i] == Some(i)`.
    at_union: Vec<Option<usize>>,
    /// Where this stream's accumulator resets, per union index: its own
    /// schedule, distinct from `at_union`. Read only by
    /// [`MultiStreamObsModel::new`], which copies it into each of the stream's
    /// [`IntervalSlot`]s; `reset_due_acc` reads the slots.
    reset_at_union: Vec<bool>,
    /// What this stream's observations are, instants or periods, so
    /// [`MultiStreamObsModel::per_stream_coverage`] can say what each scored
    /// value was accumulated over.
    times: StreamTimes,
    /// Per-observation cells indexed by this stream's own observation index
    /// (not the union index; resolve via `at_union`). `None` is a hole: no
    /// likelihood term, and the incidence bin still resets on its schedule.
    observations: Vec<Option<ObsCell>>,
    /// Per-observation auxiliary data (binomial `n`, Poisson offset), indexed
    /// by this stream's own observation index; read by `Expr::ObsColumnRef`.
    aux: Vec<Vec<(String, f64)>>,
}

/// The observation model of a fit: every bound stream with its resolved
/// likelihood, scored along the union axis `obs_times`.
///
/// The likelihoods are resolved at construction and evaluated with the
/// parameters of each call, so an observation-level parameter (a dispersion,
/// a reporting rate) is re-read at every evaluation.
pub struct MultiStreamObsModel {
    streams: Vec<Stream>,
    obs_times: Vec<f64>,
    compiled: Arc<CompiledModel>,
    /// Zero real state, never written. Sound only because
    /// [`StreamProjection::from_ir`] refuses a projection, and the likelihood
    /// resolver a likelihood argument, that reads a real compartment;
    /// `RealState` has no interior mutability.
    real_s: RealState,
    /// One entry per `acc` bin, in the order of the `ParticleState.acc`
    /// layout. A `FlowSum` stream owns one bin; a `FlowRatio` stream owns two
    /// consecutive bins, numerator first, on the same reset schedule.
    /// `stream_idx` points back into `streams`; `flow_indices` are the
    /// per-transition indices the bin sums. Prevalence/`Instant` streams own
    /// no bin.
    interval_slots: Vec<IntervalSlot>,
    /// Per-stream → `acc` bin range (len == `streams.len()`): `Some(range)` for
    /// an Interval stream, `None` for a prevalence/`Instant` stream. The
    /// scoring fork reads the bins at `range.first ..` for `Some` and projects
    /// from `counts` for `None`.
    stream_bins: Vec<Option<BinRange>>,
    /// Per union index, whether it is an assimilation event
    /// ([`BoundObs::assimilates_at`], recorded at construction).
    assimilation: Vec<bool>,
    /// Per union index, whether some stream holds a held-out value there
    /// ([`BoundObs::holds_held_out_at`], recorded at construction).
    held_out: Vec<bool>,
}

/// Where a stream's bins live in the dense `acc` vector: `len` consecutive
/// slots from `first`: one for a `FlowSum`, two for a `FlowRatio` (numerator
/// at `first`, denominator at `first + 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BinRange {
    first: usize,
    len: usize,
}

/// One `acc` bin. `flow_indices` is the transition set the bin sums: a
/// `FlowSum` stream's `idxs`, or one side of a `FlowRatio`; the fold sums
/// `flow_accumulators` over them once per interval into `acc[k]`.
struct IntervalSlot {
    stream_idx: usize,
    flow_indices: Vec<usize>,
    /// Per union index, whether this bin is zeroed there. The reset schedule
    /// is the bin's own, not the stream's score schedule: a declared period
    /// opens at its start, which for the first period is a boundary where
    /// nothing is scored at all. Resetting at the score positions
    /// (`at_union`) instead would let the first bin span `[t_start, stop_0)`
    /// however far `start_0` sits inside it.
    reset_at_union: Vec<bool>,
}

/// Specification for building one observation stream.
///
/// `observations` is the per-observation cell vector: `None` = hole (no term,
/// reset still fires), `Some(ObsCell::Scalar(v))` = observed value `v`,
/// `Some(ObsCell::HeldOut(v))` = a held-out value, scored and never
/// assimilated. Dense call sites build it with [`dense_cells`] (all observed,
/// no holes); the CLI loader emits `None` for an `NA` token.
pub struct StreamSpec {
    pub projection: StreamProjection,
    pub ir_model: ir::observation::ObservationModel,
    pub observations: Vec<Option<ObsCell>>,
    /// When this stream's observations happen, instants or periods. The
    /// boundary each observation is scored at is [`StreamTimes::closes`],
    /// never a separately stored time that could disagree with a declared
    /// window.
    pub times: StreamTimes,
    /// Per-observation auxiliary data (a binomial denominator `n = tested`, a
    /// person-time offset), indexed by observation index, each a name→value
    /// list the likelihood reads by name. The loader fills this; dense call
    /// sites pass empties via [`StreamSpec::dense`]. `bind` reads an empty
    /// vector as all-empty rows and otherwise requires
    /// `aux.len() == observations.len()`.
    pub aux: Vec<Vec<(String, f64)>>,
}

impl StreamSpec {
    /// The fixture constructor: a scalar-outcome stream with no auxiliary data
    /// whose times are given as a list of labels. An accumulating projection
    /// gets the contiguous periods closing at each label, the first opening at
    /// `open_at` — the run's start, the same value the `bind` call is given
    /// ([`StreamTimes::contiguous_for`]); a state read is at the labels. The
    /// aux vector is all-empty, length-matched to `observations`.
    ///
    /// Panics when the labels do not increase strictly from `open_at`: this
    /// builds test fixtures, and a malformed fixture is a red test. Data files
    /// go through the loader, which reports the row instead.
    pub fn dense(
        open_at: f64,
        projection: StreamProjection,
        ir_model: ir::observation::ObservationModel,
        observations: Vec<Option<ObsCell>>,
        labels: Vec<f64>,
    ) -> Self {
        let aux = vec![Vec::new(); observations.len()];
        let times = StreamTimes::contiguous_for(&projection, open_at, labels)
            .unwrap_or_else(|e| panic!("StreamSpec::dense for '{}': {e}", ir_model.name));
        StreamSpec { projection, ir_model, observations, times, aux }
    }

    /// Build a spec whose stream states the period each row covers explicitly.
    /// The schedule is derived from the periods' stops, so a row's label and
    /// the boundary it is scored at cannot disagree.
    pub fn dense_covering(
        projection: StreamProjection,
        ir_model: ir::observation::ObservationModel,
        observations: Vec<Option<ObsCell>>,
        periods: Vec<Period>,
    ) -> Self {
        let aux = vec![Vec::new(); observations.len()];
        StreamSpec {
            projection,
            ir_model,
            observations,
            times: StreamTimes::Intervals(periods),
            aux,
        }
    }
}

impl MultiStreamObsModel {
    /// Create an empty observation model (no streams, no data).
    /// Used when only the transition density is needed (e.g., gradient tests
    /// with no observation data). `log_likelihood_from_flows_and_counts`
    /// returns 0.0. For trait-generic contexts (PF, IF2) that don't need it,
    /// prefer `NullObsModel`.
    pub fn empty(compiled: Arc<CompiledModel>) -> Self {
        let real_s = RealState::new(compiled.real_local_to_global.len());
        MultiStreamObsModel {
            streams: vec![],
            obs_times: vec![],
            compiled,
            real_s,
            interval_slots: vec![],
            stream_bins: vec![],
            assimilation: vec![],
            held_out: vec![],
        }
    }

    /// Consume a validated [`BoundObs`] and resolve each stream's likelihood
    /// against `compiled`.
    ///
    /// The data invariants are established by [`BoundObs::bind`] and not
    /// re-checked here. This constructor resolves each likelihood and
    /// projection gradient against `compiled`, which fails with a `SimError`
    /// when a stream references an unknown parameter, compartment or table, or
    /// a likelihood argument reads a real compartment. It also lays out the
    /// `acc` bins.
    pub fn new(
        bound: BoundObs,
        compiled: Arc<CompiledModel>,
    ) -> Result<Self, crate::error::SimError> {
        let assimilation: Vec<bool> =
            (0..bound.times.len()).map(|u| bound.assimilates_at(u)).collect();
        let held_out: Vec<bool> =
            (0..bound.times.len()).map(|u| bound.holds_held_out_at(u)).collect();
        let BoundObs { times: obs_times, streams: bound_streams } = bound;

        let mut streams = Vec::with_capacity(bound_streams.len());
        for spec in bound_streams {
            let obs_flow_map: Option<std::collections::HashMap<String, usize>> =
                match &spec.ir_model.projection {
                    ir::observation::Projection::FlowBindings { bindings, .. } => Some(
                        bindings
                            .iter()
                            .enumerate()
                            .map(|(i, b)| (b.name.clone(), i))
                            .collect(),
                    ),
                    _ => None,
                };
            let resolved = resolve_likelihood_from_model(
                &spec.ir_model.likelihood, &spec.ir_model.projection, &compiled, &spec.ir_model.name,
            )?;
            let projection_state_grad = resolve_projection_state_grad(
                &spec.ir_model.projection_state_grad,
                obs_flow_map.as_ref(),
                &compiled,
            )?;
            let projection_flow_grad = resolve_projection_flow_grad(
                &spec.ir_model.projection_flow_grad,
                obs_flow_map.as_ref(),
                &compiled,
            )?;
            streams.push(Stream {
                name: spec.ir_model.name.clone(),
                projection: spec.projection,
                projection_state_grad,
                projection_flow_grad,
                resolved,
                at_union: spec.at_union,
                reset_at_union: spec.reset_at_union,
                times: spec.times,
                observations: spec.cells,
                aux: spec.aux,
            });
        }

        // The `acc` layout: one bin per `FlowSum` (incidence) stream, two
        // per `FlowRatio` stream, and `bindings.len()` per `FlowBindings` stream,
        // in stream order, which is the dense `acc` index. `stream_bins[si]` is
        // the range stream `si` owns; prevalence/`Instant` streams own none.
        let mut interval_slots: Vec<IntervalSlot> = Vec::new();
        let mut stream_bins: Vec<Option<BinRange>> = Vec::with_capacity(streams.len());
        for (si, s) in streams.iter().enumerate() {
            let slot = |flow_indices: &[usize]| IntervalSlot {
                stream_idx: si,
                flow_indices: flow_indices.to_vec(),
                reset_at_union: s.reset_at_union.clone(),
            };
            match &s.projection {
                StreamProjection::FlowSum(idxs) => {
                    stream_bins.push(Some(BinRange { first: interval_slots.len(), len: 1 }));
                    interval_slots.push(slot(idxs));
                }
                StreamProjection::FlowRatio { numerator, denominator } => {
                    // Two consecutive bins on the stream's one reset schedule,
                    // numerator first, so both fold and reset with the rest
                    // and nothing in the fold/reset seam knows about ratios.
                    stream_bins.push(Some(BinRange { first: interval_slots.len(), len: 2 }));
                    interval_slots.push(slot(numerator));
                    interval_slots.push(slot(denominator));
                }
                StreamProjection::FlowBindings { bindings, .. } => {
                    stream_bins.push(Some(BinRange {
                        first: interval_slots.len(),
                        len: bindings.len(),
                    }));
                    for (_, idxs) in bindings {
                        interval_slots.push(slot(idxs));
                    }
                }
                StreamProjection::IntCompSum(_) | StreamProjection::Expr(_) => {
                    stream_bins.push(None);
                }
            }
        }

        let real_s = RealState::new(compiled.real_local_to_global.len());

        Ok(MultiStreamObsModel {
            streams,
            obs_times,
            compiled,
            real_s,
            interval_slots,
            stream_bins,
            assimilation,
            held_out,
        })
    }

    /// The length of each particle's `acc` bin vector: one bin per `FlowSum`
    /// (incidence) stream and two per flow-ratio stream. Despite the name it
    /// counts bins, not streams.
    pub fn n_interval_streams(&self) -> usize {
        self.interval_slots.len()
    }

    /// Number of declared observation streams — the length of every per-stream
    /// vector this type produces (`log_likelihood_per_stream_from_flows_and_counts`,
    /// `per_stream_observed`, `stream_names`). Counts every stream, incidence and
    /// prevalence alike, unlike [`Self::n_interval_streams`].
    pub fn n_streams(&self) -> usize {
        self.streams.len()
    }

    /// The declared stream names, in the same order as every per-stream vector
    /// (`log_likelihood_per_stream_from_flows_and_counts`, `per_stream_observed`).
    /// A per-stream column is labelled from this, so a label and the value
    /// under it come from the same ordering.
    pub fn stream_names(&self) -> Vec<String> {
        self.streams.iter().map(|s| s.name.clone()).collect()
    }

    /// The `acc` bins as `(name, flow_indices)`, in dense `acc` order, from
    /// which an `inc_<name>` output column is built: a posterior-trajectory
    /// writer sums per-transition flows over `flow_indices` (the same set
    /// scoring uses), so the emitted incidence is the model's declared
    /// projection, never a finite difference of compartment counts, which is
    /// wrong when events or `balance` move individuals. A `FlowSum` stream is
    /// one entry under its own name; a `FlowRatio` stream is two,
    /// `<stream>_numerator` then `<stream>_denominator`: the two counts are
    /// what a reader wants to see, and the ratio is one division away.
    /// Prevalence/`Instant` streams own no incidence column and are absent
    /// here.
    pub fn incidence_streams(&self) -> Vec<(String, Vec<usize>)> {
        self.interval_slots.iter().enumerate()
            .map(|(k, slot)| {
                let s = &self.streams[slot.stream_idx];
                let name = match (&s.projection, self.stream_bins[slot.stream_idx]) {
                    (StreamProjection::FlowRatio { .. }, Some(b)) if k == b.first => {
                        format!("{}_numerator", s.name)
                    }
                    (StreamProjection::FlowRatio { .. }, Some(_)) => {
                        format!("{}_denominator", s.name)
                    }
                    (StreamProjection::FlowBindings { bindings, .. }, Some(b)) => {
                        format!("{}_{}", s.name, bindings[k - b.first].0)
                    }
                    _ => s.name.clone(),
                };
                (name, slot.flow_indices.clone())
            })
            .collect()
    }

    /// The `acc` slot names owned by stream `stream_name`, matching
    /// [`Self::incidence_streams`]. Used by `--state-source fit` checkpoint
    /// alignment checks to inspect every interval bin belonging to a stream
    /// without hardcoding projection-variant naming conventions.
    pub fn stream_slot_names(&self, stream_name: &str) -> Vec<String> {
        let Some((si, s)) = self.streams.iter().enumerate().find(|(_, s)| s.name == stream_name)
        else {
            return Vec::new();
        };
        match (&s.projection, self.stream_bins[si]) {
            (StreamProjection::FlowSum(_), Some(_)) => vec![s.name.clone()],
            (StreamProjection::FlowRatio { .. }, Some(_)) => vec![
                format!("{}_numerator", s.name),
                format!("{}_denominator", s.name),
            ],
            (StreamProjection::FlowBindings { bindings, .. }, Some(_)) => bindings
                .iter()
                .map(|(bname, _)| format!("{}_{}", s.name, bname))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Fold this interval's per-transition `flow_accumulators` into the
    /// per-stream `acc`: for each Interval slot `k`,
    /// `acc[k] += Σ_{i ∈ flow_indices(k)} flow_accumulators[i]`. Called once
    /// per observation interval, after the substeps and before scoring. Never
    /// zeroes `flow_accumulators`.
    pub fn fold_into_acc(&self, flow_accumulators: &[u64], acc: &mut [u64]) {
        for (k, slot) in self.interval_slots.iter().enumerate() {
            let bin: u64 = slot.flow_indices.iter()
                .map(|&i| flow_accumulators[i])
                .sum();
            acc[k] += bin;
        }
    }

    /// Sorted unique transition indices whose incidence flows are read by at
    /// least one Interval observation stream. Used by the ODE likelihood path
    /// to skip integrating and accumulating unobserved transition flows.
    pub fn observed_flow_indices(&self) -> Vec<usize> {
        let mut indices: Vec<usize> = self
            .interval_slots
            .iter()
            .flat_map(|slot| slot.flow_indices.iter().copied())
            .collect();
        indices.sort_unstable();
        indices.dedup();
        indices
    }

    /// Real-valued fold for the deterministic ODE path: identical to
    /// [`fold_into_acc`] but over `f64` flows (the ODE backend's continuous
    /// `rate·dt` accumulation, never rounded).
    pub fn fold_into_acc_real(&self, flow_accumulators: &[f64], acc: &mut [f64]) {
        self.fold_into_acc_real_blocks(flow_accumulators, acc, 1);
    }

    /// Block-strided sibling of [`fold_into_acc_real`]: `src` carries `width`
    /// consecutive values per transition (`src[i*width + c]`) and `acc` carries
    /// `width` per Interval slot (`acc[k*width + c]`).
    ///
    /// The ODE gradient path folds the forward sensitivity `∂flow/∂θ` this way:
    /// `d` gradient columns per transition, laid out transition-major, so no
    /// contiguous `&[f64]` view of one column exists and the scalar signature
    /// cannot serve. `fold_into_acc_real` is the `width == 1` case and delegates
    /// here, so a sensitivity bin is folded by the same slot map, in the same
    /// order, as the value bin it differentiates.
    pub fn fold_into_acc_real_blocks(&self, src: &[f64], acc: &mut [f64], width: usize) {
        for (k, slot) in self.interval_slots.iter().enumerate() {
            for c in 0..width {
                let bin: f64 = slot.flow_indices.iter()
                    .map(|&i| src[i * width + c])
                    .sum();
                acc[k * width + c] += bin;
            }
        }
    }

    /// Zero the `acc` bins whose reset schedule fires at union index
    /// `union_idx`. A bin not due here keeps accumulating toward its own next
    /// boundary. The schedule is the slot's own, not the stream's score
    /// positions — see [`IntervalSlot::reset_at_union`].
    pub fn reset_due_acc(&self, union_idx: usize, acc: &mut [u64]) {
        for (k, slot) in self.interval_slots.iter().enumerate() {
            if slot.reset_at_union[union_idx] {
                acc[k] = 0;
            }
        }
    }

    /// Per interval slot, in `acc` order, whether [`Self::reset_due_acc`]
    /// zeroes its bin at union index `union_idx`.
    pub fn resets_at(&self, union_idx: usize) -> impl Iterator<Item = bool> + '_ {
        self.interval_slots.iter().map(move |slot| slot.reset_at_union[union_idx])
    }

    /// Real-valued sibling of [`reset_due_acc`] for the ODE path.
    pub fn reset_due_acc_real(&self, union_idx: usize, acc: &mut [f64]) {
        self.reset_due_acc_real_blocks(union_idx, acc, 1);
    }

    /// Block-strided sibling of [`reset_due_acc_real`], zeroing the whole
    /// `width`-wide block `acc[k*width .. (k+1)*width]` of each due slot. The
    /// gradient path's `∂flow/∂θ` accumulator must close on the same schedule as
    /// the value accumulator; `reset_due_acc_real` is the `width == 1` case and
    /// delegates here so the due-predicate is evaluated in exactly one place.
    pub fn reset_due_acc_real_blocks(&self, union_idx: usize, acc: &mut [f64], width: usize) {
        for (k, slot) in self.interval_slots.iter().enumerate() {
            if slot.reset_at_union[union_idx] {
                acc[k * width..(k + 1) * width].fill(0.0);
            }
        }
    }

    /// Project stream `stream_idx` for scoring given the per-stream folded
    /// `acc` and the integer `counts`, and extract any `FlowBindings`
    /// accumulated flow values from `acc`. A `FlowSum` stream reads its
    /// already-summed bin directly (no `idxs` re-sum); a `FlowRatio` stream
    /// reads its two bins and takes their quotient; a `FlowBindings` stream
    /// reads its bound bins and evaluates its optional `projected` expression;
    /// a prevalence/`Instant` stream projects from `counts` via
    /// `eval_stream_projection` (flows unused). Returns `(projected, obs_flows)`
    /// where `obs_flows` is `Some(values)` for `FlowBindings` and `None` for
    /// all other projections.
    fn project_stream_and_flows_from_acc(
        &self,
        stream_idx: usize,
        acc: &[u64],
        counts: &[i64],
        params: &[f64],
        t: f64,
    ) -> (f64, Option<Vec<f64>>) {
        match (&self.streams[stream_idx].projection, self.stream_bins[stream_idx]) {
            (StreamProjection::FlowSum(_), Some(b)) => (acc[b.first] as f64, None),
            (StreamProjection::FlowRatio { .. }, Some(b)) => {
                debug_assert_eq!(b.len, 2, "a ratio stream owns two bins");
                (flow_ratio(acc[b.first] as f64, acc[b.first + 1] as f64), None)
            }
            (StreamProjection::FlowBindings { projected, .. }, Some(b)) => {
                let flow_vals: Vec<f64> = (0..b.len).map(|j| acc[b.first + j] as f64).collect();
                let proj = match projected {
                    Some(expr) => with_scratch_int_from_counts(counts, |scratch| {
                        let ctx = EvalCtx {
                            model: &self.compiled, int_s: scratch, real_s: &self.real_s,
                            params, t, dt: 0.0, projected: None, aux: None,
                            int_float_override: None, per_eval: None,
                            obs_flows: Some(&flow_vals), in_observation: true,
                        };
                        eval_resolved(expr, &ctx)
                    }),
                    None => f64::NAN,
                };
                (proj, Some(flow_vals))
            }
            (StreamProjection::IntCompSum(_) | StreamProjection::Expr(_), None) => {
                let val = eval_stream_projection(
                    &self.streams[stream_idx].projection,
                    // Interval flows are never read for an `Instant` stream;
                    // pass an empty slice to make that explicit.
                    &[], counts, params, &self.compiled, &self.real_s, t,
                );
                (val, None)
            }
            _ => unreachable!(
                "an interval projection owns a bin range and an instant one owns none, \
                 by construction"
            ),
        }
    }

    fn project_stream_from_acc(
        &self,
        stream_idx: usize,
        acc: &[u64],
        counts: &[i64],
        params: &[f64],
        t: f64,
    ) -> f64 {
        self.project_stream_and_flows_from_acc(stream_idx, acc, counts, params, t).0
    }

    /// Real-acc sibling of [`project_stream_and_flows_from_acc`]: the Interval
    /// bins are already `f64` (the ODE path) and are read directly.
    fn project_stream_and_flows_from_acc_real(
        &self,
        stream_idx: usize,
        acc: &[f64],
        counts: &[i64],
        params: &[f64],
        t: f64,
    ) -> (f64, Option<Vec<f64>>) {
        match (&self.streams[stream_idx].projection, self.stream_bins[stream_idx]) {
            (StreamProjection::FlowSum(_), Some(b)) => (acc[b.first], None),
            (StreamProjection::FlowRatio { .. }, Some(b)) => {
                debug_assert_eq!(b.len, 2, "a ratio stream owns two bins");
                (flow_ratio(acc[b.first], acc[b.first + 1]), None)
            }
            (StreamProjection::FlowBindings { projected, .. }, Some(b)) => {
                let flow_vals: Vec<f64> = acc[b.first..b.first + b.len].to_vec();
                let proj = match projected {
                    Some(expr) => with_scratch_int_from_counts(counts, |scratch| {
                        let ctx = EvalCtx {
                            model: &self.compiled, int_s: scratch, real_s: &self.real_s,
                            params, t, dt: 0.0, projected: None, aux: None,
                            int_float_override: None, per_eval: None,
                            obs_flows: Some(&flow_vals), in_observation: true,
                        };
                        eval_resolved(expr, &ctx)
                    }),
                    None => f64::NAN,
                };
                (proj, Some(flow_vals))
            }
            (StreamProjection::IntCompSum(_) | StreamProjection::Expr(_), None) => {
                let val = eval_stream_projection(
                    &self.streams[stream_idx].projection,
                    &[], counts, params, &self.compiled, &self.real_s, t,
                );
                (val, None)
            }
            _ => unreachable!(
                "an interval projection owns a bin range and an instant one owns none, \
                 by construction"
            ),
        }
    }

    /// The joint observed value at each union index: the sum, across all bound
    /// streams scheduled and observed there, of the cell value: the `--trace`
    /// `observed` column, beside the summed prediction quantiles of the
    /// filter's prediction diagnostics. The prequential trace does not use it:
    /// it scores each stream against its own value
    /// ([`per_stream_observed`]). A stream not scheduled at this index
    /// (`at_union == None`), a hole or a held-out value contributes nothing,
    /// as in [`score_streams`], so the recorded observation and the scored
    /// predictive share one convention. At a step where some streams hold a
    /// hole the value is the sum over the present streams only; at a step
    /// where none is present it is 0, which the `--trace` writer prints as
    /// `NA` by asking [`per_stream_observed`]. The returned vector has length
    /// `self.obs_times.len()`.
    pub fn joint_observed(&self) -> Vec<f64> {
        (0..self.obs_times.len())
            .map(|union_idx| {
                self.streams
                    .iter()
                    .map(|s| match s.at_union[union_idx] {
                        Some(local) => match s.observations[local] {
                            Some(ObsCell::Scalar(v)) => v,
                            // Not an observation the filter scored.
                            Some(ObsCell::HeldOut(_)) | None => 0.0,
                        },
                        None => 0.0,
                    })
                    .sum::<f64>()
            })
            .collect()
    }

    /// Per-stream sibling of [`joint_observed`]: the observed value of each
    /// stream at each union index, shape `[obs_idx][stream]` (length
    /// `obs_times.len()` × `streams.len()`). Feeds the per-stream
    /// prequential `y_obs` column.
    ///
    /// A stream not scheduled at this union index (`at_union == None`), a hole
    /// or a held-out value yields `f64::NAN`, the "no observation here"
    /// marker, not 0. `build_trace` skips a stream whose `y_obs` is
    /// non-finite, so an absent stream contributes no per-stream row at that
    /// step. ([`joint_observed`] sums across streams and counts an absent one
    /// as 0.)
    pub fn per_stream_observed(&self) -> Vec<Vec<f64>> {
        (0..self.obs_times.len())
            .map(|union_idx| {
                self.streams
                    .iter()
                    .map(|s| match s.at_union[union_idx] {
                        Some(local) => match s.observations[local] {
                            Some(ObsCell::Scalar(v)) => v,
                            // Not an observation the filter scored.
                            Some(ObsCell::HeldOut(_)) | None => f64::NAN,
                        },
                        None => f64::NAN,
                    })
                    .collect()
            })
            .collect()
    }

    /// Whether a warm-up precedes the first observation: the first observed
    /// period opens — or the first observed instant sits — strictly after the
    /// run's start, so the process ran unobserved before any datum was
    /// assimilated. `false` when the first observation's window opens at the
    /// run's start (its predictive is issued from the initial-state law with
    /// nothing else), and when nothing is observed at all. Feeds the
    /// prequential trace's `StartsAtPrior` warning.
    pub fn first_observation_opens_after_run_start(&self, run_start: f64) -> bool {
        let Some(idx) = self.first_observation_idx() else { return false };
        self.streams.iter().any(|s| match s.at_union[idx] {
            Some(local) => match s.observations[local] {
                Some(ObsCell::Scalar(_)) => match s.times.coverage(local) {
                    Coverage::Interval { start, .. } => start > run_start,
                    Coverage::Instant => self.obs_times[idx] > run_start,
                    Coverage::Unrecorded => false,
                },
                // `idx` is an assimilation event; a held-out value or a hole
                // there is not what was assimilated.
                Some(ObsCell::HeldOut(_)) | None => false,
            },
            None => false,
        })
    }

    /// Sibling of [`per_stream_observed`] for what each value was accumulated
    /// over: `[obs_idx][stream]`, `None` where the stream is not scheduled at
    /// that union index ([`StreamTimes::coverage`]). Feeds the per-stream
    /// prequential record that `compare`'s window gate reads.
    pub fn per_stream_coverage(&self) -> Vec<Vec<Option<Coverage>>> {
        (0..self.obs_times.len())
            .map(|union_idx| {
                self.streams
                    .iter()
                    .map(|s| s.at_union[union_idx].map(|local| s.times.coverage(local)))
                    .collect()
            })
            .collect()
    }

    /// Shared per-stream scoring loop. `project(stream_idx, t)` supplies the
    /// projected value for each stream, the only thing that differs between the
    /// integer (PGAS/PF) and real (ODE) accumulator paths. Hole handling, union
    /// mapping, and likelihood evaluation are identical, so they live here once.
    ///
    /// Returns the per-stream log-likelihood contributions, length
    /// `self.streams.len()`. A stream not scheduled at this union index
    /// (a sibling's cadence) or a hole (value missing) yields `0.0`, the
    /// omitted-factor convention. The joint log-likelihood is `.iter().sum()`
    /// of this vector, so the joint is the sum of the per-stream terms by
    /// construction.
    ///
    /// `use_` says which cells are read. Under
    /// [`LikelihoodUse::Assimilate`] a held-out value is omitted like a hole,
    /// so the joint the filter weights with never sees it. Under
    /// [`LikelihoodUse::ScoreHeldOut`] only held-out values are evaluated, and
    /// every other entry (not scheduled, a hole, an observed value) is NaN: a
    /// scorer must not read a missing term as a log-likelihood of 0.
    fn score_streams(
        &self,
        obs_idx: usize,
        counts: &[i64],
        params: &[f64],
        use_: LikelihoodUse,
        project: impl Fn(usize, f64) -> (f64, Option<Vec<f64>>),
    ) -> Vec<f64> {
        let absent = match use_ {
            LikelihoodUse::Assimilate => 0.0,
            LikelihoodUse::ScoreHeldOut => f64::NAN,
        };
        let t = self.obs_times[obs_idx];
        (0..self.streams.len()).map(|si| {
            let s = &self.streams[si];
            // `obs_idx` indexes the union axis; `at_union` maps it to this
            // stream's own local cell. Not scheduled here (a sibling's cadence)
            // ⇒ omit the term entirely.
            let local = match s.at_union[obs_idx] {
                Some(l) => l,
                None => return absent,
            };
            // Hole: scheduled but value missing. Omit the likelihood factor
            // (log-contribution 0): marginalized, not scored as zero. The
            // accumulator reset is not gated on value presence: the filter
            // loop resets on each bin's schedule regardless, so a hole still
            // closes the incidence bin on schedule (as pomp's `accumvars` do).
            // A held-out value is a hole to the assimilation likelihood and
            // the only thing the scoring likelihood reads.
            let observed = match (s.observations[local], use_) {
                (Some(ObsCell::Scalar(v)), LikelihoodUse::Assimilate) => v,
                (Some(ObsCell::HeldOut(v)), LikelihoodUse::ScoreHeldOut) => v,
                (Some(ObsCell::HeldOut(_)), LikelihoodUse::Assimilate)
                | (Some(ObsCell::Scalar(_)), LikelihoodUse::ScoreHeldOut)
                | (None, _) => return absent,
            };
            let (projected, obs_flows) = project(si, t);
            // The likelihood's p/mean/sd expressions can reference
            // compartment state (e.g. `p = projected / N` with
            // `N = S + I + R`), so they are evaluated against the actual
            // counts. Against a zero state such a denominator is 0, the
            // argument NaN, and the binomial sampler clamps the NaN to low
            // values, producing surveys inconsistent with the true prevalence.
            with_scratch_int_from_counts(counts, |int_s| {
                eval_likelihood_resolved_with_override(
                    &s.resolved, t, projected, obs_flows.as_deref(), observed, &s.aux[local],
                    params, &self.compiled, int_s, &self.real_s, None,
                )
            })
        }).collect()
    }

    /// Project + score from raw per-particle arrays. Used by PGAS which
    /// carries `counts` and the per-stream `acc` as flat Vec<i64>/Vec<u64> and
    /// has no `ParticleState`.
    ///
    /// `acc` is the folded bin vector, length `n_interval_streams()`, indexed
    /// by `stream_bins`. An Interval stream reads its bins directly; a
    /// prevalence stream projects from `counts`.
    pub fn log_likelihood_from_flows_and_counts(
        &self,
        acc: &[u64],
        counts: &[i64],
        obs_idx: usize,
        params: &[f64],
    ) -> f64 {
        self.score_streams(obs_idx, counts, params, LikelihoodUse::Assimilate, |si, t| {
            self.project_stream_and_flows_from_acc(si, acc, counts, params, t)
        }).iter().sum()
    }

    /// Per-stream sibling of [`log_likelihood_from_flows_and_counts`]: the
    /// vector of per-stream log-likelihood contributions whose sum is the
    /// joint. A stream not scheduled here or a hole contributes `0.0`. Used by
    /// the prequential recorder to expose per-stream scores; uses no RNG.
    pub fn log_likelihood_per_stream_from_flows_and_counts(
        &self,
        acc: &[u64],
        counts: &[i64],
        obs_idx: usize,
        params: &[f64],
    ) -> Vec<f64> {
        self.score_streams(obs_idx, counts, params, LikelihoodUse::Assimilate, |si, t| {
            self.project_stream_and_flows_from_acc(si, acc, counts, params, t)
        })
    }

    /// The scoring likelihood: per stream, the log-likelihood of the
    /// held-out value at union index `obs_idx` under this particle's state,
    /// through the same `score_streams` seam the filter's likelihood uses, so a
    /// held-out value is evaluated by exactly the code that would have scored
    /// it had it been assimilated. NaN for a stream holding no held-out
    /// value here. Uses no RNG and changes no state.
    pub fn held_out_log_likelihood_per_stream_from_flows_and_counts(
        &self,
        acc: &[u64],
        counts: &[i64],
        obs_idx: usize,
        params: &[f64],
    ) -> Vec<f64> {
        self.score_streams(obs_idx, counts, params, LikelihoodUse::ScoreHeldOut, |si, t| {
            self.project_stream_and_flows_from_acc(si, acc, counts, params, t)
        })
    }

    /// Real-acc sibling of [`log_likelihood_from_flows_and_counts`] for the
    /// deterministic ODE path: the Interval bins are `f64` (un-rounded
    /// continuous flow), so scoring reads them directly.
    pub fn log_likelihood_from_flows_and_counts_real(
        &self,
        acc: &[f64],
        counts: &[i64],
        obs_idx: usize,
        params: &[f64],
    ) -> f64 {
        self.score_streams(obs_idx, counts, params, LikelihoodUse::Assimilate, |si, t| {
            self.project_stream_and_flows_from_acc_real(si, acc, counts, params, t)
        }).iter().sum()
    }

    /// Per-stream sibling of [`log_likelihood_from_flows_and_counts_real`]:
    /// the vector whose sum is that joint, through the same `score_streams`
    /// seam. The ODE prequential reads it, so each stream of a deterministic
    /// trajectory is scored exactly as the ODE likelihood scored it.
    pub fn log_likelihood_per_stream_from_flows_and_counts_real(
        &self,
        acc: &[f64],
        counts: &[i64],
        obs_idx: usize,
        params: &[f64],
    ) -> Vec<f64> {
        self.score_streams(obs_idx, counts, params, LikelihoodUse::Assimilate, |si, t| {
            self.project_stream_and_flows_from_acc_real(si, acc, counts, params, t)
        })
    }

    /// One draw per stream from the observation model at union index
    /// `obs_idx`, given the real-valued Interval bins of a deterministic ODE
    /// trajectory. The real-acc sibling of the particle path's
    /// [`ObservationModel::sample`]; both route through `sample_streams`.
    pub fn sample_from_flows_and_counts_real(
        &self,
        acc: &[f64],
        counts: &[i64],
        obs_idx: usize,
        params: &[f64],
        rng: &mut StatefulRng,
    ) -> Vec<f64> {
        self.sample_streams(obs_idx, counts, params, rng, |si, t| {
            self.project_stream_and_flows_from_acc_real(si, acc, counts, params, t)
        })
    }

    /// Shared per-stream sampling loop, the sampling twin of
    /// `score_streams`: `project(stream_idx, t)` supplies each stream's
    /// projected value and optional flow-binding values, the only thing that
    /// differs between the integer (particle) and real (ODE) accumulator paths.
    /// A stream not scheduled at this union index (a sibling's cadence) yields
    /// [`SAMPLE_NOT_SCHEDULED`] (`NaN`) and consumes no RNG.
    ///
    /// Uses [`try_sample_obs_resolved_with_flows`] rather than an infallible
    /// sampler: when the observation kernel is undefined (for example, an
    /// unregularized `0 / 0` flow ratio against `n > 0` trials), returns
    /// [`SAMPLE_UNDEFINED`] (`-inf`) without consuming RNG and never fabricates
    /// `0.0`.
    fn sample_streams(
        &self,
        obs_idx: usize,
        counts: &[i64],
        params: &[f64],
        rng: &mut StatefulRng,
        project: impl Fn(usize, f64) -> (f64, Option<Vec<f64>>),
    ) -> Vec<f64> {
        let t = self.obs_times[obs_idx];
        (0..self.streams.len()).map(|si| {
            let s = &self.streams[si];
            let local = match s.at_union[obs_idx] {
                Some(l) => l,
                None => return SAMPLE_NOT_SCHEDULED,
            };
            let (projected, obs_flows) = project(si, t);
            // Likelihood arguments are evaluated against the actual state,
            // as in `score_streams`.
            with_scratch_int_from_counts(counts, |int_s| {
                try_sample_obs_resolved_with_flows(
                    &s.resolved, t, projected, obs_flows.as_deref(), &s.aux[local], params,
                    &self.compiled, int_s, &self.real_s, rng,
                ).unwrap_or(SAMPLE_UNDEFINED)
            })
        }).collect()
    }

    /// Score with every compartment count zero, for tests that exercise
    /// incidence streams alone; a prevalence stream reads an empty state.
    /// `acc` is the folded bin vector.
    #[doc(hidden)]
    pub fn log_likelihood_from_flows(
        &self, acc: &[u64], obs_idx: usize, params: &[f64],
    ) -> f64 {
        let zeros = vec![0i64; self.compiled.int_local_to_global.len()];
        self.log_likelihood_from_flows_and_counts(acc, &zeros, obs_idx, params)
    }

    // ── The failure-path diagnostic (what the model managed here) ──────────

    /// Whether stream `stream_idx` projects through a flow ratio or stream-local
    /// flow bindings (where an empty window can produce `0 / 0 = NaN`). Used to
    /// attach the flow-ratio regularization hint only when relevant.
    pub fn stream_uses_flow_projection(&self, stream_idx: usize) -> bool {
        self.streams.get(stream_idx).is_some_and(|s| {
            matches!(
                s.projection,
                StreamProjection::FlowRatio { .. } | StreamProjection::FlowBindings { .. }
            )
        })
    }

    /// Whether stream `stream_idx` had an observation at union index
    /// `obs_idx`, and if so whether it carried an observed or a held-out value.
    ///
    /// Every state but `Scored` contributes `0.0` to the joint
    /// log-likelihood, so only this accessor can tell them apart from outside.
    pub fn cell_state(&self, stream_idx: usize, obs_idx: usize) -> ObsCellState {
        let s = &self.streams[stream_idx];
        match s.at_union[obs_idx] {
            None => ObsCellState::NotScheduled,
            Some(local) => match s.observations[local] {
                Some(ObsCell::Scalar(v)) => ObsCellState::Scored { y_obs: v },
                Some(ObsCell::HeldOut(v)) => ObsCellState::HeldOut { y_held_out: v },
                None => ObsCellState::Hole,
            },
        }
    }

    /// One stream's projected quantity for one particle at union index
    /// `obs_idx` — the value the likelihood family is built on, not the
    /// family's mean.
    ///
    /// The public face of the same fork the scoring path takes: an Interval
    /// (incidence) stream reads its folded bin `acc[k]`; a prevalence /
    /// `Instant` stream projects from `counts`. It can be NaN — an `Expr`
    /// projection such as `I/(S+I+R)` at zero population — and the NaN is
    /// returned rather than laundered.
    pub fn project_stream(
        &self,
        stream_idx: usize,
        acc: &[u64],
        counts: &[i64],
        params: &[f64],
        obs_idx: usize,
    ) -> f64 {
        let t = self.obs_times[obs_idx];
        self.project_stream_from_acc(stream_idx, acc, counts, params, t)
    }

    /// The observation's time on the model axis.
    pub fn obs_time(&self, obs_idx: usize) -> f64 {
        self.obs_times[obs_idx]
    }

    /// The union observation axis this model scores along — every boundary
    /// the filter must stop at, in order ([`BoundObs::times`]). A driver that
    /// takes an axis as an argument must be handed this one: it steps the
    /// process along it and indexes this model by position along it.
    pub fn obs_times(&self) -> &[f64] {
        &self.obs_times
    }

    /// Refuse an axis that is not this model's own. `run_pgas`,
    /// `compute_ode_loglik` and the ODE NUTS sampler take the axis as a
    /// separate argument and score by position along it, so a caller that
    /// rebuilt the list from the rows' labels agrees with the model only when
    /// every period closes at its label (`closing_at`); under `day(time)` it is
    /// one boundary short and never scores the last row, and under a form with
    /// an offset it scores every row at the wrong boundary. Exact
    /// comparison: the axis a caller should hand over is [`Self::obs_times`],
    /// and anything else is a different list, not a rounding of this one.
    pub fn check_axis(&self, axis: &[f64]) -> Result<(), String> {
        let own = &self.obs_times;
        let first_diff = (0..axis.len().max(own.len()))
            .find(|&i| axis.get(i) != own.get(i));
        match first_diff {
            None => Ok(()),
            Some(i) => Err(format!(
                "observation axis handed to the driver is not the observation model's own: \
                 {} entries against the model's {} boundaries, first difference at index {} \
                 ({} handed, {} in the model). The model scores by position along its union \
                 of declared period boundaries (`MultiStreamObsModel::obs_times`); a list \
                 rebuilt from the rows' labels matches it only under `closing_at`.",
                axis.len(), own.len(), i,
                axis.get(i).map(|t| t.to_string()).unwrap_or_else(|| "nothing".into()),
                own.get(i).map(|t| t.to_string()).unwrap_or_else(|| "nothing".into()),
            )),
        }
    }

    /// The same instant as a calendar label, when the model declares an
    /// `origin`. Uses the one-to-one renderer, so two observations less than a
    /// day apart do not collapse onto the same label: the label has to name
    /// one measurement to be worth more than the index.
    pub fn obs_date(&self, obs_idx: usize) -> Option<String> {
        let origin = self.compiled.model.origin.as_deref()?;
        ir::caltime::internal_to_date_hires(
            origin,
            self.obs_times[obs_idx],
            &self.compiled.model.time_unit,
        )
        .ok()
    }

    /// Whether stream `si`'s accumulated flow bins are empty in a way that
    /// leaves a windowed-flow observation kernel undefined (e.g. a `FlowRatio`
    /// with zero denominator events, or a `FlowBindings` stream where a bound
    /// accumulated flow is zero over the row's window).
    fn is_zero_flow_undefined(&self, si: usize, acc: &[u64]) -> bool {
        match (&self.streams[si].projection, self.stream_bins[si]) {
            (StreamProjection::FlowRatio { .. }, Some(b)) => acc[b.first + 1] == 0,
            (StreamProjection::FlowBindings { .. }, Some(b)) => {
                (b.first..b.first + b.len).any(|k| acc[k] == 0)
            }
            _ => false,
        }
    }

    /// What the ensemble managed at union index `obs_idx`, one record per
    /// declared stream. For the failure path only: it re-scores and
    /// re-projects, and is called when a chain is being abandoned.
    ///
    /// `live` carries one `(acc, counts)` pair per live particle, in any order.
    /// Dead particles must not be passed: a particle killed earlier by the
    /// process model carries `−∞` without the observation model having been
    /// consulted, so folding it into these counts would report a process-model
    /// failure as a unanimous observation refusal. Their number is passed
    /// separately as `n_dead` and reported beside the live reductions.
    ///
    /// A stream not scheduled here yields a `NotScheduled` record with no
    /// projection summary: its accumulator is mid-interval and there is no
    /// observation to read it against.
    pub fn stream_attempts(
        &self,
        obs_idx: usize,
        live: &[(&[u64], &[i64])],
        n_dead: usize,
        params: &[f64],
    ) -> Vec<StreamAttempt> {
        let n_streams = self.streams.len();
        let t = self.obs_time(obs_idx);
        let date = self.obs_date(obs_idx);
        let cells: Vec<ObsCellState> =
            (0..n_streams).map(|si| self.cell_state(si, obs_idx)).collect();

        let mut projections: Vec<Vec<f64>> = vec![Vec::with_capacity(live.len()); n_streams];
        let mut n_nan = vec![0usize; n_streams];
        let mut n_zero = vec![0usize; n_streams];
        let mut causes: Vec<Vec<(NegInfCause, usize)>> = vec![Vec::new(); n_streams];

        for &(acc, counts) in live {
            // One call to `score_streams` per particle, so the per-stream
            // terms explained below are the terms the filter weighted with.
            let scores = self.score_streams(obs_idx, counts, params, LikelihoodUse::Assimilate, |si, ti| {
                self.project_stream_and_flows_from_acc(si, acc, counts, params, ti)
            });
            for si in 0..n_streams {
                if matches!(cells[si], ObsCellState::NotScheduled) {
                    continue;
                }
                let s = &self.streams[si];
                let (projected, obs_flows) =
                    self.project_stream_and_flows_from_acc(si, acc, counts, params, t);
                let has_projected = !matches!(
                    s.projection,
                    StreamProjection::FlowBindings { projected: None, .. }
                );
                if has_projected {
                    if projected.is_nan() {
                        n_nan[si] += 1;
                    } else {
                        if projected == 0.0 {
                            n_zero[si] += 1;
                        }
                        projections[si].push(projected);
                    }
                }
                // A `Hole` has no value to score against, so it can neither
                // refuse nor be explained.
                let Some(observed) = cells[si].y_obs() else { continue };
                if scores[si] != f64::NEG_INFINITY {
                    continue;
                }
                let local = s.at_union[obs_idx].expect("a scored cell has a local index");
                let mut cause = with_scratch_int_from_counts(counts, |int_s| {
                    explain_likelihood_neg_inf_with_flows(
                        &s.resolved, t, projected, obs_flows.as_deref(), observed,
                        &s.aux[local], params, &self.compiled, int_s, &self.real_s,
                    )
                });
                // Dedicated diagnostic when a windowed-flow stream evaluates a
                // likelihood argument to NaN because its denominator flow was
                // zero over the window (gh#1456). `UndefinedFlowKernel` keeps
                // `is_genuine_zero_weight() == false`, so the collapse stays
                // `ReplicateOutcome::Failed` (never reinterpreted as genuine
                // zero likelihood). No fabricated probes: reads only the actual
                // particle state and trial count `n`.
                if let NegInfCause::ArgumentNaN { arg } = &cause {
                    if arg != "n" && self.is_zero_flow_undefined(si, acc) {
                        let n_trials = with_scratch_int_from_counts(counts, |int_s| {
                            eval_trial_count(
                                &s.resolved, t, projected, obs_flows.as_deref(),
                                &s.aux[local], params, &self.compiled, int_s, &self.real_s,
                            )
                        });
                        cause = NegInfCause::UndefinedFlowKernel {
                            arg: arg.clone(),
                            n_trials,
                        };
                    }
                }
                match causes[si].iter_mut().find(|(c, _)| *c == cause) {
                    Some((_, n)) => *n += 1,
                    None => causes[si].push((cause, 1)),
                }
            }
        }

        (0..n_streams)
            .map(|si| {
                // `f64::total_cmp` rather than `partial_cmp().unwrap()`: the
                // NaN projections are already excluded, and a total order can
                // never panic if one ever slips through.
                let mut vals = std::mem::take(&mut projections[si]);
                vals.sort_by(f64::total_cmp);
                let n_neg_inf: usize = causes[si].iter().map(|(_, n)| *n).sum();
                StreamAttempt {
                    stream: self.streams[si].name.clone(),
                    time: t,
                    date: date.clone(),
                    cell: cells[si],
                    projected_max: vals.last().copied(),
                    // Lower median, so the reported value is one a particle
                    // actually held rather than an interpolated fiction.
                    projected_median: vals.get(vals.len().saturating_sub(1) / 2).copied(),
                    n_projected_zero: n_zero[si],
                    n_projected_nan: n_nan[si],
                    n_neg_inf,
                    neg_inf_causes: std::mem::take(&mut causes[si]),
                    n_live: live.len(),
                    n_dead,
                    n_particles: live.len() + n_dead,
                }
            })
            .collect()
    }

    /// Gradient of `log_likelihood_from_flows_and_counts` w.r.t. estimated
    /// parameters: the observation term of PGAS's complete-data gradient
    /// (`pgas_grad.rs`). Returns a fresh `Vec<f64>` of length
    /// `estimated_to_model.len()`, summed across all streams.
    ///
    /// Mirrors `log_likelihood_from_flows_and_counts` exactly in stream
    /// iteration order and projection evaluation; only the inner per-stream
    /// step changes from "score" to "score-grad".
    pub fn log_likelihood_grad_from_flows_and_counts(
        &self,
        acc: &[u64],
        counts: &[i64],
        obs_idx: usize,
        params: &[f64],
        estimated_to_model: &[usize],
    ) -> Vec<f64> {
        let d = estimated_to_model.len();
        let mut grad = vec![0.0; d];
        let t = self.obs_times[obs_idx];
        for si in 0..self.streams.len() {
            let s = &self.streams[si];
            // Not scheduled at this union index ⇒ no term, no gradient.
            // Mirrors the scoring seam exactly.
            let local = match s.at_union[obs_idx] {
                Some(l) => l,
                None => continue,
            };
            // Hole: no term, so no gradient contribution (∂/∂θ of an omitted
            // factor is 0). A held-out value is no term of the fitting
            // likelihood either.
            let observed = match s.observations[local] {
                Some(ObsCell::Scalar(v)) => v,
                Some(ObsCell::HeldOut(_)) | None => continue,
            };
            let (projected, obs_flows) =
                self.project_stream_and_flows_from_acc(si, acc, counts, params, t);
            with_scratch_int_from_counts(counts, |int_s| {
                eval_likelihood_resolved_grad_with_override(
                    &s.resolved, t, projected, obs_flows.as_deref(), observed, &s.aux[local],
                    params, &self.compiled, int_s, &self.real_s, None,
                    estimated_to_model, &mut grad,
                );
            });
        }
        grad
    }

    /// The deterministic ODE likelihood and its `∇_θ`, scored from the
    /// forward-sensitivity records (the observation half of `ode_grad::det_grad`).
    /// For each obs time and each stream:
    ///
    /// - `value += log p(y | projected)`, with `projected` computed continuously
    ///   from the record (the incidence `inc` or the prevalence `counts`, both
    ///   unrounded), so the value is smooth in θ;
    /// - `grad += factor1 + factor2`, where factor 1 is the θ-direct term
    ///   ([`eval_likelihood_resolved_grad`], `projected` held fixed, the same seam
    ///   PGAS uses) and factor 2 is the trajectory chain
    ///   `(∂logp/∂projected)·(∂projected/∂θ)` ([`dlogp_dprojected`] times the
    ///   projection's sensitivity). The sensitivity is the per-stream bin
    ///   `acc_sens[slot]` for a `FlowSum` stream, the quotient rule over two such
    ///   bins for a `FlowRatio`, `Σ_selected state_sens` off the record for an
    ///   `IntCompSum` stream, and `Σ_j (∂proj/∂x_j)·state_sens[j]` for an `Expr`
    ///   stream.
    ///
    /// An `Interval` stream is scored against its per-stream bin, not the record's
    /// `inc`: the record closes on the union observation axis, so under
    /// heterogeneous cadences a stream's own reporting window spans several records.
    /// The bins are folded before scoring and reset on each bin's own schedule
    /// after it, the same two-level structure
    /// [`compute_ode_loglik`](crate::inference::compute_ode_loglik) uses, and the
    /// value and sensitivity bins go through the same slot map.
    ///
    /// The cases that cannot be differentiated soundly (a nonsmooth `DerivedExpr`
    /// projection among them) are refused before this is called, by
    /// `gradient_capability::preflight_gradient_ode` in `det_grad`. This function
    /// fails only when the number of records differs from the number of
    /// observation times.
    ///
    /// `records[i]` corresponds to `obs_times[i]` (the recorder emits one per obs
    /// time, in order). `estimated_to_model` maps each of the `d` gradient columns
    /// to its model parameter index.
    pub(crate) fn ode_loglik_and_grad(
        &self,
        records: &[crate::ode::ObsSensitivity],
        params: &[f64],
        estimated_to_model: &[usize],
    ) -> Result<(f64, Vec<f64>), crate::error::SimError> {
        use crate::error::SimError;
        let d = estimated_to_model.len();
        if records.len() != self.obs_times.len() {
            return Err(SimError::Validation(format!(
                "ODE gradient: {} sensitivity records but {} observation times",
                records.len(),
                self.obs_times.len()
            )));
        }
        let mut total_ll = 0.0;
        let mut grad = vec![0.0; d];
        // Per-stream incidence bins, kept as the value path
        // (`compute_ode_loglik`) keeps them: the recorder hands us `rec.inc` /
        // `rec.inc_sens`, the per-transition tally over the interval since the
        // previous union observation time (the recorder's analogue of the value
        // path's `cum_flows`); the per-stream bin below is what a stream is actually
        // scored against, and it is zeroed only on that bin's own reset schedule.
        // Scored against `rec.inc` instead, a 14-day stream would lose its first
        // week to a sibling's 7-day observation and be scored against half its
        // window. `acc_sens` is the same bins, `d` gradient columns wide, folded and
        // reset by the block-strided siblings so the sensitivity cannot bin
        // differently from the value it differentiates.
        let mut acc: Vec<f64> = vec![0.0; self.n_interval_streams()];
        let mut acc_sens: Vec<f64> = vec![0.0; self.n_interval_streams() * d];
        for (obs_idx, rec) in records.iter().enumerate() {
            let t = self.obs_times[obs_idx];
            // Fold before scoring, as `compute_ode_loglik` does.
            self.fold_into_acc_real(&rec.inc, &mut acc);
            self.fold_into_acc_real_blocks(&rec.inc_sens, &mut acc_sens, d);
            // The recorder emits one record per obs time, in order; a mismatch means
            // the output grid drifted from the obs grid (a caller bug the recorder's
            // own overshoot check should already have caught).
            debug_assert!(
                (rec.t - t).abs() < 1e-9,
                "record {obs_idx} at t={} does not match obs time {t}",
                rec.t
            );
            // Rounded int-state scratch for any likelihood arg that reads a `Pop`
            // directly (rare); the prevalence projection below uses the continuous
            // `rec.counts`, so the value stays smooth in θ where it matters. The
            // real-compartment state is the trajectory's value at this obs time.
            let counts_i64: Vec<i64> =
                rec.counts.iter().map(|&c| c.round().max(0.0) as i64).collect();
            let real_s = RealState::from_vec(rec.real.clone());
            for si in 0..self.streams.len() {
                let s = &self.streams[si];
                let local = match s.at_union[obs_idx] {
                    Some(l) => l,
                    None => continue,
                };
                // A held-out value is no term of the fitting likelihood.
                let observed = match s.observations[local] {
                    Some(ObsCell::Scalar(v)) => v,
                    Some(ObsCell::HeldOut(_)) | None => continue,
                };
                // Continuous `projected`, `∂projected/∂θ`, and optional `obs_flows` slice
                // (for `FlowBindings`), read off the record.
                let (projected, dproj, obs_flows_range): (f64, Vec<f64>, Option<BinRange>) = match &s.projection {
                    StreamProjection::FlowSum(_) => {
                        // Read the per-stream bin, not `rec.inc`: the record is the
                        // union-interval tally, and only `acc` carries this
                        // stream's own reporting window. Every `FlowSum` stream
                        // owns a bin by construction (`stream_bins`).
                        let slot = self.stream_bins[si]
                            .expect("a FlowSum stream must own an Interval acc slot")
                            .first;
                        let p = acc[slot];
                        let dp = acc_sens[slot * d..(slot + 1) * d].to_vec();
                        (p, dp, None)
                    }
                    StreamProjection::FlowRatio { .. } => {
                        // The two bins and their sensitivity blocks, numerator at
                        // `first` and denominator at `first + 1`, folded and reset
                        // by the same slot map as the values. The quotient rule:
                        // ∂(a/b)/∂θ_k = (b·∂a_k − a·∂b_k) / b². With b = 0 the
                        // value is NaN and the contribution is 0, the convention
                        // every kernel in `obs_loglik.rs` follows at its −∞ floor.
                        let b = self.stream_bins[si]
                            .expect("a FlowRatio stream must own two Interval acc slots");
                        let (na, nb) = (b.first, b.first + 1);
                        let (a_v, b_v) = (acc[na], acc[nb]);
                        let p = flow_ratio(a_v, b_v);
                        let mut dp = vec![0.0; d];
                        if b_v != 0.0 {
                            for k in 0..d {
                                let da = acc_sens[na * d + k];
                                let db = acc_sens[nb * d + k];
                                dp[k] = (b_v * da - a_v * db) / (b_v * b_v);
                            }
                        }
                        (p, dp, None)
                    }
                    StreamProjection::FlowBindings { projected: proj_expr_opt, .. } => {
                        let b = self.stream_bins[si]
                            .expect("a FlowBindings stream must own Interval acc slots");
                        let flow_vals = &acc[b.first..b.first + b.len];
                        let mut dp = vec![0.0; d];
                        let p = if let Some(proj_expr) = proj_expr_opt {
                            let placeholder = crate::state::IntState::new(rec.counts.len());
                            let ctx = crate::propensity::EvalCtx {
                                model: &self.compiled, int_s: &placeholder, real_s: &real_s,
                                params, t, dt: 0.0, projected: None, aux: None,
                                int_float_override: Some(&rec.counts), per_eval: None,
                                obs_flows: Some(flow_vals), in_observation: true,
                            };
                            let pv = eval_resolved(proj_expr, &ctx);
                            for (slot, dproj_dflow) in &s.projection_flow_grad {
                                let g = eval_resolved(dproj_dflow, &ctx);
                                let bin_idx = b.first + *slot;
                                for k in 0..d {
                                    dp[k] += g * acc_sens[bin_idx * d + k];
                                }
                            }
                            for (j, dproj_dcomp) in &s.projection_state_grad {
                                let g = eval_resolved(dproj_dcomp, &ctx);
                                for k in 0..d {
                                    dp[k] += g * rec.state_sens[j * d + k];
                                }
                            }
                            pv
                        } else {
                            f64::NAN
                        };
                        (p, dp, Some(b))
                    }
                    StreamProjection::IntCompSum(idxs) => {
                        let p = idxs.iter().map(|&i| rec.counts[i]).sum();
                        let mut dp = vec![0.0; d];
                        for &i in idxs {
                            for k in 0..d {
                                dp[k] += rec.state_sens[i * d + k];
                            }
                        }
                        (p, dp, None)
                    }
                    StreamProjection::Expr(value_expr) => {
                        // Continuous eval at the trajectory state (`rec.counts`,
                        // unrounded), so the projected value is smooth in θ. Its
                        // ∂/∂compartment chains through the forward sensitivity S:
                        // ∂projected/∂θ_k = Σ_j (∂proj/∂x_j) · state_sens[j,k].
                        // The int-state is a placeholder; the continuous state
                        // rides `int_float_override`.
                        //
                        // An empty resolved gradient here would make the whole
                        // factor 2 silently zero. The capability gate refuses a
                        // DerivedExpr with no ∂proj/∂compartment, and `det_grad`,
                        // the only caller of `ode_loglik_and_grad`, runs the gate
                        // first; the assertion keeps a new caller that skips the
                        // gate from producing a zero gradient unnoticed.
                        debug_assert!(
                            !s.projection_state_grad.is_empty(),
                            "DerivedExpr stream '{}' reached ODE scoring with an empty projection \
                             gradient — the capability gate should have refused it (silent-zero \
                             factor-2)",
                            s.name
                        );
                        let placeholder = crate::state::IntState::new(rec.counts.len());
                        let ctx = crate::propensity::EvalCtx {
                            model: &self.compiled, int_s: &placeholder, real_s: &real_s,
                            params, t, dt: 0.0, projected: None, aux: None,
                            int_float_override: Some(&rec.counts), per_eval: None,
                            obs_flows: None, in_observation: true,
                        };
                        let p = eval_resolved(value_expr, &ctx);
                        let mut dp = vec![0.0; d];
                        for (j, dproj_dcomp) in &s.projection_state_grad {
                            let g = eval_resolved(dproj_dcomp, &ctx);
                            for k in 0..d {
                                dp[k] += g * rec.state_sens[j * d + k];
                            }
                        }
                        (p, dp, None)
                    }
                };
                let obs_flows: Option<&[f64]> =
                    obs_flows_range.map(|b| &acc[b.first..b.first + b.len]);
                // Value, factor 1, factor 2a (`dlogp_dprojected`), and factor 2b
                // (`dlogp_dobs_flow` for direct `ObsFlowRef` in likelihood args)
                // inside the scratch; pass continuous `rec.counts` via
                // `int_float_override` so any state or derived-binding reads inside
                // likelihood args or their compiler-emitted gradients match the
                // unrounded continuous `projected` value computed above.
                let (dl_dproj, dl_dflow) = with_scratch_int_from_counts(&counts_i64, |int_s| {
                    total_ll += eval_likelihood_resolved_with_override(
                        &s.resolved, t, projected, obs_flows, observed, &s.aux[local],
                        params, &self.compiled, int_s, &real_s, Some(&rec.counts),
                    );
                    eval_likelihood_resolved_grad_with_override(
                        &s.resolved, t, projected, obs_flows, observed, &s.aux[local],
                        params, &self.compiled, int_s, &real_s, Some(&rec.counts),
                        estimated_to_model, &mut grad,
                    );
                    let dl_dp = dlogp_dprojected_with_flows(
                        &s.resolved, t, projected, obs_flows, observed, &s.aux[local],
                        params, &self.compiled, int_s, &real_s, Some(&rec.counts),
                    );
                    let dl_df = obs_flows.map(|fv| {
                        dlogp_dobs_flow(
                            &s.resolved, t, projected, fv, observed, &s.aux[local],
                            params, &self.compiled, int_s, &real_s, Some(&rec.counts),
                        )
                    });
                    (dl_dp, dl_df)
                });
                if dl_dproj != 0.0 {
                    for k in 0..d {
                        grad[k] += dl_dproj * dproj[k];
                    }
                }
                if let (Some(b), Some(dl_df)) = (obs_flows_range, dl_dflow) {
                    for (slot, &g_flow) in dl_df.iter().enumerate() {
                        if g_flow != 0.0 {
                            let bin_idx = b.first + slot;
                            for k in 0..d {
                                grad[k] += g_flow * acc_sens[bin_idx * d + k];
                            }
                        }
                    }
                }
            }
            // Reset after scoring: only the bins whose reset schedule fires at
            // this union index are zeroed; a stream on a longer cadence keeps
            // accumulating toward its own next observation. The value path's
            // `reset_due_acc_real`, extended to the sensitivity block.
            self.reset_due_acc_real(obs_idx, &mut acc);
            self.reset_due_acc_real_blocks(obs_idx, &mut acc_sens, d);
        }
        Ok((total_ll, grad))
    }
}

impl ObservationModel<ParticleState> for MultiStreamObsModel {
    fn log_likelihood(
        &self, state: &ParticleState, obs_idx: usize, params: &[f64],
    ) -> f64 {
        // The trait path (PF / IF2 / PMMH via PF) delegates to the flat path
        // PGAS uses, so both score through `score_streams`, including its
        // evaluation of state-dependent likelihood arguments against the
        // actual counts. A second summation loop here could be changed
        // without the other. `acc` is the folded bin vector (the filter folds
        // `flow_accumulators` into it before scoring).
        self.log_likelihood_from_flows_and_counts(
            &state.acc, &state.counts, obs_idx, params,
        )
    }

    fn log_likelihood_per_stream(
        &self, state: &ParticleState, obs_idx: usize, params: &[f64],
    ) -> Vec<f64> {
        // Per-stream breakdown of `log_likelihood`, through the same
        // `score_streams` seam, so `.iter().sum()` of this is byte-equal to
        // `log_likelihood`.
        self.log_likelihood_per_stream_from_flows_and_counts(
            &state.acc, &state.counts, obs_idx, params,
        )
    }

    fn held_out_log_likelihood_per_stream(
        &self, state: &ParticleState, obs_idx: usize, params: &[f64],
    ) -> Vec<f64> {
        self.held_out_log_likelihood_per_stream_from_flows_and_counts(
            &state.acc, &state.counts, obs_idx, params,
        )
    }

    /// Recorded from [`BoundObs::holds_held_out_at`] at construction.
    fn holds_held_out_at(&self, union_idx: usize) -> bool {
        self.held_out[union_idx]
    }

    fn collapse_attempts(
        &self, obs_idx: usize, live: &[&ParticleState], n_dead: usize, params: &[f64],
    ) -> Vec<crate::inference::obs_attempt::StreamAttempt> {
        // The same record PGAS's initialization builds when its swarm
        // collapses: one scoring seam, so the causes named here are the ones
        // the filter's weights came from.
        let live: Vec<(&[u64], &[i64])> =
            live.iter().map(|s| (s.acc.as_slice(), s.counts.as_slice())).collect();
        MultiStreamObsModel::stream_attempts(self, obs_idx, &live, n_dead, params)
    }

    fn n_observations(&self) -> usize { self.obs_times.len() }
    fn obs_time(&self, obs_idx: usize) -> f64 { self.obs_times[obs_idx] }
    fn n_streams(&self) -> usize {
        MultiStreamObsModel::n_streams(self)
    }

    /// The first union index carrying an observation. Not necessarily 0: a
    /// declared period opening after the run's start, or a conditioning hole,
    /// puts a reset-only boundary first, and a stream's own leading rows may
    /// be holes.
    fn first_observation_idx(&self) -> Option<usize> {
        (0..self.obs_times.len()).find(|&union_idx| self.assimilates_at(union_idx))
    }

    /// Recorded from [`BoundObs::assimilates_at`] at construction.
    fn assimilates_at(&self, union_idx: usize) -> bool {
        self.assimilation[union_idx]
    }

    fn stream_names(&self) -> Vec<String> {
        MultiStreamObsModel::stream_names(self)
    }

    fn sample(
        &self, state: &ParticleState, obs_idx: usize,
        params: &[f64], rng: &mut StatefulRng,
    ) -> Vec<f64> {
        // Not scheduled at this union index (a sibling's cadence): NaN marks
        // the absent cell and no RNG is consumed for it — `sample_streams`.
        self.sample_streams(obs_idx, &state.counts, params, rng, |si, t| {
            self.project_stream_and_flows_from_acc(si, &state.acc, &state.counts, params, t)
        })
    }

    fn mean(
        &self, state: &ParticleState, obs_idx: usize, params: &[f64],
    ) -> Vec<f64> {
        let t = self.obs_times[obs_idx];
        (0..self.streams.len()).map(|si| {
            let s = &self.streams[si];
            // Not scheduled at this union index: no value here (NaN placeholder,
            // preserving the output-vector shape). Homogeneous: always `Some`.
            let local = match s.at_union[obs_idx] {
                Some(l) => l,
                None => return f64::NAN,
            };
            let (projected, obs_flows) = self.project_stream_and_flows_from_acc(
                si, &state.acc, &state.counts, params, t,
            );
            // Likelihood arguments read the actual state, as in `score_streams`.
            with_scratch_int_from_counts(&state.counts, |int_s| {
                eval_obs_mean_resolved_with_flows(
                    &s.resolved, t, projected, obs_flows.as_deref(), &s.aux[local], params,
                    &self.compiled, int_s, &self.real_s,
                )
            })
        }).collect()
    }

    // Per-stream incidence bins. The trait-object filters (PF / IF2) reach
    // these through the trait; PGAS calls the inherent methods directly on
    // the concrete type. Both resolve to the same implementations above.
    fn n_interval_streams(&self) -> usize {
        MultiStreamObsModel::n_interval_streams(self)
    }
    fn fold_into_acc(&self, flow_accumulators: &[u64], acc: &mut [u64]) {
        MultiStreamObsModel::fold_into_acc(self, flow_accumulators, acc)
    }
    fn reset_due_acc(&self, union_idx: usize, acc: &mut [u64]) {
        MultiStreamObsModel::reset_due_acc(self, union_idx, acc)
    }
}

/// No-op observation model for contexts that only need transition density
/// (e.g., gradient tests with no observation data). Returns 0.0 log-likelihood,
/// empty samples/means, zero observations.
pub struct NullObsModel;

impl ObservationModel<ParticleState> for NullObsModel {
    fn log_likelihood(&self, _state: &ParticleState, _obs_idx: usize, _params: &[f64]) -> f64 {
        0.0
    }
    fn n_observations(&self) -> usize { 0 }
    fn obs_time(&self, _obs_idx: usize) -> f64 { 0.0 }
    fn n_streams(&self) -> usize { 0 }
}

#[cfg(test)]
mod bind_tests {
    //! Construction-time invariants for observation streams, checked by
    //! `BoundObs::bind`. Each fatal check returns `Err(report)` with
    //! `report.is_fatal()` and an actionable, located message; the happy path
    //! returns `Ok((bound, report))` with a non-fatal verdict, including for
    //! streams on different schedules.
    use super::{BoundObs, dense_cells, Period, Severity, StreamProjection, StreamSpec};
    use ir::observation::{
        Likelihood, ObservationModel as IrObservationModel, ObservationSchedule,
        PoissonLikelihood, Projection,
    };
    use ir::expr::{Expr, ProjectedExpr};

    /// Minimal IR observation block. `bind`'s validation runs before any
    /// likelihood resolution, so the likelihood here only has to be
    /// constructible — it is never resolved in these checks.
    pub(super) fn ir_obs(name: &str) -> IrObservationModel {
        use ir::observation::{ColumnRole, ObsColumn};
        IrObservationModel {
            name: name.into(),
            source: name.into(),
            columns: vec![
                ObsColumn { name: "time".into(), role: ColumnRole::Time },
                ObsColumn { name: name.into(), role: ColumnRole::Value(ir::parameter::ParamKind::Count) },
            ],
            scored: name.into(),
            emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
            stratum: vec![],
            covers: None,
            projection: Projection::CumulativeFlow("inc".into()),
            projection_state_grad: Default::default(),
            projection_flow_grad: Default::default(),
            likelihood: Likelihood::Poisson(PoissonLikelihood {
                rate: ir::Diffable::new(Expr::Projected(ProjectedExpr { projected: () })),
            }),
        }
    }

    pub(super) fn spec(name: &str, obs_times: Vec<f64>, observations: Vec<f64>) -> StreamSpec {
        StreamSpec::dense(
            0.0,
            StreamProjection::FlowSum(vec![0]),
            ir_obs(name),
            dense_cells(observations),
            obs_times,
        )
    }

    /// Extract the fatal `BindReport` from a `bind` call expected to fail —
    /// without requiring `BoundObs: Debug` (the `Ok` half is private-fielded).
    fn expect_fatal(
        r: Result<(super::BoundObs, super::BindReport), super::BindReport>,
        ctx: &str,
    ) -> super::BindReport {
        match r {
            Ok(_) => panic!("{ctx}"),
            Err(report) => report,
        }
    }

    #[test]
    fn empty_stream_list_is_fatal() {
        let report = expect_fatal(
            BoundObs::bind(0.0, vec![]),
            "an empty stream list must be rejected",
        );
        assert!(report.is_fatal());
        assert_eq!(report.verdict(), Severity::Error);
        assert!(report.findings().iter().any(|f|
            f.message.contains("at least one observation stream")));
    }

    #[test]
    fn empty_obs_times_is_fatal() {
        // A header row but no data rows. Left unchecked this panics downstream
        // on `obs_times[0]`.
        let report = expect_fatal(
            BoundObs::bind(0.0, vec![spec("cases", vec![], vec![])]),
            "a stream with no observations must be rejected",
        );
        assert!(report.is_fatal());
        assert!(report.findings().iter().any(|f|
            f.message.contains("no observations") && f.message.contains("cases")),
            "message must name the stream and the cause: {:?}", report.findings());
    }

    /// An instant stream stated as labels. A malformed time list — repeated,
    /// out of order, non-finite — is representable only in this shape: a
    /// period cannot be built from one (`Period::new` refuses it), so for an
    /// interval stream the state never reaches `bind`.
    fn instant_spec(name: &str, obs_times: Vec<f64>, observations: Vec<f64>) -> StreamSpec {
        let mut ir = ir_obs(name);
        ir.projection = Projection::CurrentPop("I".into());
        StreamSpec::dense(
            0.0,
            StreamProjection::IntCompSum(vec![0]),
            ir,
            dense_cells(observations),
            obs_times,
        )
    }

    #[test]
    fn non_increasing_obs_times_is_fatal() {
        // gh#188: [3.0, 3.0] passed unchecked and silently dropped one
        // likelihood (build_obs_at_substep last-wins; exact grid drops the suffix).
        let dup = expect_fatal(
            BoundObs::bind(0.0, vec![instant_spec(
                "cases", vec![1.0, 3.0, 3.0, 6.0], vec![0.0, 0.0, 0.0, 0.0],
            )]),
            "duplicate observation times must be rejected",
        );
        assert!(dup.is_fatal());
        assert!(dup.findings().iter().any(|f|
            f.message.contains("strictly increasing") && f.message.contains("cases")),
            "message must name the stream and the rule: {:?}", dup.findings());

        let oo = expect_fatal(
            BoundObs::bind(0.0, vec![instant_spec(
                "cases", vec![1.0, 6.0, 3.0], vec![0.0, 0.0, 0.0],
            )]),
            "out-of-order observation times must be rejected",
        );
        assert!(oo.is_fatal());

        // The same lists cannot even be stated as periods.
        assert!(Period::contiguous(0.0, &[1.0, 3.0, 3.0, 6.0]).is_err());
        assert!(Period::contiguous(0.0, &[1.0, 6.0, 3.0]).is_err());
    }

    #[test]
    fn non_finite_obs_time_is_fatal_not_a_panic() {
        // A NaN/inf time token must produce a located fatal finding, not a
        // panic. The union merge sorts the times; `NaN.partial_cmp` is `None`,
        // which would `.expect`-panic at the sort if bind did not reject
        // non-finite times first.
        let nan = expect_fatal(
            BoundObs::bind(0.0, vec![instant_spec(
                "cases", vec![1.0, f64::NAN, 3.0], vec![0.0, 0.0, 0.0],
            )]),
            "a NaN observation time must be rejected, not panic",
        );
        assert!(nan.is_fatal());
        assert!(nan.findings().iter().any(|f|
            f.message.contains("finite") && f.message.contains("cases")),
            "message must name the stream and the rule: {:?}", nan.findings());

        let inf = expect_fatal(
            BoundObs::bind(0.0, vec![instant_spec(
                "cases", vec![1.0, f64::INFINITY], vec![0.0, 0.0],
            )]),
            "an infinite observation time must be rejected",
        );
        assert!(inf.is_fatal());

        // A period refuses the same endpoints at construction.
        assert!(Period::contiguous(0.0, &[1.0, f64::NAN, 3.0]).is_err());
        assert!(Period::contiguous(0.0, &[1.0, f64::INFINITY]).is_err());
    }

    #[test]
    fn bind_merges_heterogeneous_schedules() {
        // Two streams on different schedules bind to the sorted-unique union
        // axis. AFP-like {1,3,8} + ES-like {5} → union {1,3,5,8}. Each
        // stream's `at_union` records, per union index, its own local cell
        // index (or None where it is not scheduled: a sibling's time).
        let (bound, report) = BoundObs::bind(0.0, vec![
            spec("afp", vec![1.0, 3.0, 8.0], vec![10.0, 11.0, 12.0]),
            spec("es", vec![5.0], vec![20.0]),
        ]).expect("heterogeneous schedules must bind to the union axis");
        assert!(!report.is_fatal(), "a valid heterogeneous input is not fatal");

        // The union axis is the sorted-unique merge of both schedules.
        assert_eq!(bound.times(), &[1.0, 3.0, 5.0, 8.0]);

        // afp is scheduled at union indices 0,1,3 (times 1,3,8 → local 0,1,2),
        // not at union index 2 (time 5, an ES-only time).
        assert_eq!(
            bound.at_union_for_test(0),
            &[Some(0), Some(1), None, Some(2)],
            "afp membership over the union",
        );
        // es is scheduled only at union-index 2 (time 5 → local 0).
        assert_eq!(
            bound.at_union_for_test(1),
            &[None, None, Some(0), None],
            "es membership over the union",
        );

        // A third stream on yet another cadence also binds.
        let (bound3, _) = BoundObs::bind(0.0, vec![
            spec("afp", vec![1.0, 3.0, 8.0], vec![10.0, 11.0, 12.0]),
            spec("es", vec![5.0], vec![20.0]),
            spec("sero", vec![2.0, 6.0], vec![30.0, 31.0]),
        ]).expect("a third cadence must also bind");
        assert_eq!(bound3.times(), &[1.0, 2.0, 3.0, 5.0, 6.0, 8.0]);
    }

    #[test]
    fn happy_path_multi_stream_binds_and_collapses_axis() {
        // Two streams sharing one strictly-increasing schedule: Ok, non-fatal,
        // one shared axis, per-stream values preserved with the equal-length
        // invariant holding by construction.
        let (bound, report) = BoundObs::bind(0.0, vec![
            spec("a", vec![1.0, 2.0, 3.0], vec![10.0, 11.0, 12.0]),
            spec("b", vec![1.0, 2.0, 3.0], vec![20.0, 21.0, 22.0]),
        ]).expect("a homogeneous, strictly-increasing multi-stream input must bind");

        // Negative control: the verdict is not fatal on valid input.
        assert!(!report.is_fatal(), "valid input must not produce a fatal report");
        assert_ne!(report.verdict(), Severity::Error);
        assert!(report.findings().is_empty(), "valid dense input has no findings");

        // Homogeneous: the union equals the shared axis, and every stream is
        // scheduled at every union index (`at_union[i] == Some(i)`).
        assert_eq!(bound.times(), &[1.0, 2.0, 3.0]);
        for s in &bound.streams {
            assert_eq!(s.cells.len(), bound.times().len());
            assert_eq!(s.at_union, vec![Some(0), Some(1), Some(2)]);
        }
        assert_eq!(bound.streams[0].cells, dense_cells(vec![10.0, 11.0, 12.0]));
        assert_eq!(bound.streams[1].cells, dense_cells(vec![20.0, 21.0, 22.0]));
    }
}

#[cfg(test)]
mod period_and_covers_tests {
    //! gh#833: `Period::new`'s own invariants, `StreamTimes`' derived schedule
    //! and coverage, and `BoundObs::bind`'s validation of a declared stream —
    //! kind agreement, ordering, no overlap, and the reset-only boundaries a
    //! declared start (leading or interior) puts on the union axis.
    use super::{
        bind_tests::spec, dense_cells, BoundObs, Coverage, Period, StreamProjection, StreamSpec,
        StreamTimes,
    };
    use ir::observation::{
        ColumnRole, Likelihood, ObsColumn, ObservationModel as IrObservationModel,
        ObservationSchedule, PoissonLikelihood, Projection,
    };
    use ir::expr::{Expr, ProjectedExpr};

    fn expect_fatal(
        r: Result<(BoundObs, super::BindReport), super::BindReport>,
        ctx: &str,
    ) -> super::BindReport {
        match r {
            Ok(_) => panic!("{ctx}"),
            Err(report) => report,
        }
    }

    /// What each variant says a row covered (gh#833, `compare`'s window
    /// gate). An instant has no span; a period answers from its own endpoints
    /// — including across a gap, where the union spacing would lie.
    #[test]
    fn coverage_follows_the_variant() {
        let iv = |s: f64, e: f64| Coverage::Interval { start: s, stop: e };

        let inst = StreamTimes::Instants(vec![1.0, 2.0]);
        assert_eq!(inst.coverage(0), Coverage::Instant);
        assert_eq!(inst.coverage(1), Coverage::Instant);

        let decl = StreamTimes::Intervals(vec![
            Period::new(2.0, 3.0).unwrap(), Period::new(5.0, 6.0).unwrap(),
        ]);
        assert_eq!(decl.coverage(0), iv(2.0, 3.0));
        assert_eq!(decl.coverage(1), iv(5.0, 6.0), "not [3, 6): the gap is not covered");
    }

    /// A fixture that states only its labels gets contiguous periods from the
    /// run's start — the `closing_at` reading — and a first label at the run's
    /// start is the zero-width bin `Period` does not admit.
    #[test]
    fn contiguous_periods_close_at_each_label_from_the_run_start() {
        let ps = Period::contiguous(0.5, &[3.0, 4.0, 6.0]).unwrap();
        assert_eq!(ps, vec![
            Period::new(0.5, 3.0).unwrap(),
            Period::new(3.0, 4.0).unwrap(),
            Period::new(4.0, 6.0).unwrap(),
        ]);
        assert!(Period::contiguous(0.0, &[]).unwrap().is_empty());

        let e = Period::contiguous(3.0, &[3.0, 4.0]).unwrap_err();
        assert!(e.contains("[3, 3)"), "names the zero-width bin: {e}");
        let e = Period::contiguous(0.0, &[4.0, 3.0]).unwrap_err();
        assert!(e.contains("[4, 3)"), "names the inverted pair: {e}");

        let inc = StreamProjection::FlowSum(vec![0]);
        assert_eq!(
            StreamTimes::contiguous_for(&inc, 0.0, vec![7.0, 14.0]).unwrap(),
            StreamTimes::Intervals(Period::contiguous(0.0, &[7.0, 14.0]).unwrap()),
        );
        let prev = StreamProjection::IntCompSum(vec![0]);
        assert_eq!(
            StreamTimes::contiguous_for(&prev, 0.0, vec![7.0, 14.0]).unwrap(),
            StreamTimes::Instants(vec![7.0, 14.0]),
            "a state read is at its labels; `open_at` plays no part",
        );
    }

    /// Periods whose boundaries were computed two ways — a stop as `label +
    /// span`, the next start as the next label — off a whole-unit axis: the
    /// union must hold one boundary where they agree to within
    /// [`TIME_TIE_EPS`], not two a few ulps apart that the filter would step
    /// between.
    #[test]
    fn boundaries_a_few_ulps_apart_merge_to_one_union_entry() {
        let one_day = 1.0 / 7.0;
        let labels: Vec<f64> = (0..40).map(|k| 1.0 + f64::from(k) * one_day).collect();
        assert!(labels.windows(2).any(|w| w[0] + one_day != w[1]), "non-vacuous fixture");
        let periods: Vec<Period> = labels.iter().map(|&d| Period::new(d, d + one_day).unwrap()).collect();
        let n = periods.len();
        let s = spec_covering("cases", periods, vec![1.0; n]);
        let (bound, report) = BoundObs::bind(0.0, vec![s]).expect("binds");
        assert!(!report.is_fatal(), "{:?}", report.findings());
        assert_eq!(bound.times().len(), n + 1, "the first opening, then one stop per row");
        assert_eq!(bound.at_union_for_test(0).iter().filter(|c| c.is_some()).count(), n,
            "every row is scheduled at exactly one union boundary");
    }


    /// A first period opening at the run's start puts no boundary on the axis:
    /// the accumulator is empty there by construction, and a reset would only
    /// cost a zero-length step and a resampling draw, taking every Monte Carlo
    /// estimate off its path. The same period opening after the start keeps
    /// its boundary — that is the leading-edge reset.
    #[test]
    fn a_period_opening_at_the_run_start_adds_no_boundary() {
        let periods = vec![Period::new(0.0, 7.0).unwrap(), Period::new(7.0, 14.0).unwrap()];
        let s = spec_covering("cases", periods.clone(), vec![3.0, 4.0]);
        let (bound, _) = BoundObs::bind(0.0, vec![s]).expect("binds");
        assert_eq!(bound.times(), &[7.0, 14.0], "no boundary at t_start = 0");
        assert_eq!(bound.at_union_for_test(0), &[Some(0), Some(1)]);
        assert_eq!(bound.reset_at_union_for_test(0), &[true, false],
            "resets at 7 (the second period opens) and nowhere else");

        // Run starting earlier: the same declaration now opens inside the run.
        let s = spec_covering("cases", periods, vec![3.0, 4.0]);
        let (bound, _) = BoundObs::bind(-3.0, vec![s]).expect("binds");
        assert_eq!(bound.times(), &[0.0, 7.0, 14.0], "the start is inside the run");
        assert_eq!(bound.reset_at_union_for_test(0), &[true, true, false]);
    }

    #[test]
    fn period_new_rejects_zero_and_negative_width_and_non_finite() {
        assert!(Period::new(1.0, 1.0).is_err(), "zero width rejected");
        assert!(Period::new(2.0, 1.0).is_err(), "negative width rejected");
        assert!(Period::new(f64::NAN, 1.0).is_err(), "non-finite start rejected");
        assert!(Period::new(0.0, f64::INFINITY).is_err(), "non-finite stop rejected");

        let p = Period::new(1.0, 2.0).expect("positive width accepted");
        assert_eq!(p.start(), 1.0);
        assert_eq!(p.stop(), 2.0);
        assert_eq!(p.width(), 1.0);
    }

    /// A prevalence (`Instant`-kind) stream, for the kind-mismatch check.
    fn spec_prevalence(name: &str, obs_times: Vec<f64>, observations: Vec<f64>) -> StreamSpec {
        let ir_model = IrObservationModel {
            name: name.into(),
            source: name.into(),
            columns: vec![
                ObsColumn { name: "time".into(), role: ColumnRole::Time },
                ObsColumn { name: name.into(), role: ColumnRole::Value(ir::parameter::ParamKind::Count) },
            ],
            scored: name.into(),
            emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
            stratum: vec![],
            covers: None,
            projection: Projection::CurrentPop("I".into()),
            projection_state_grad: Default::default(),
            projection_flow_grad: Default::default(),
            likelihood: Likelihood::Poisson(PoissonLikelihood {
                rate: ir::Diffable::new(Expr::Projected(ProjectedExpr { projected: () })),
            }),
        };
        StreamSpec::dense(
            0.0,
            StreamProjection::IntCompSum(vec![0]),
            ir_model,
            dense_cells(observations),
            obs_times,
        )
    }

    /// An incidence stream that states the period each row covers.
    fn spec_covering(name: &str, periods: Vec<Period>, observations: Vec<f64>) -> StreamSpec {
        StreamSpec::dense_covering(
            StreamProjection::FlowSum(vec![0]),
            super::bind_tests::ir_obs(name),
            dense_cells(observations),
            periods,
        )
    }

    #[test]
    fn periods_on_a_prevalence_stream_are_fatal() {
        // A state read has no window to state.
        let mut s = spec_prevalence("prev", vec![1.0, 2.0], vec![5.0, 6.0]);
        s.times = StreamTimes::Intervals(vec![
            Period::new(0.0, 1.0).unwrap(),
            Period::new(1.0, 2.0).unwrap(),
        ]);
        let report = expect_fatal(
            BoundObs::bind(0.0, vec![s]),
            "declared periods on a prevalence stream must be rejected",
        );
        assert!(report.findings().iter().any(|f|
            f.message.contains("prev") && f.message.contains("instant")),
            "message must name the stream and explain why: {:?}", report.findings());
    }

    #[test]
    fn instant_readings_on_an_incidence_stream_are_fatal() {
        // The other direction: an accumulating projection cannot be read at an
        // instant. Without this check the mismatch is silently scored.
        let mut s = spec("cases", vec![1.0, 2.0], vec![5.0, 6.0]);
        s.times = StreamTimes::Instants(vec![1.0, 2.0]);
        let report = expect_fatal(
            BoundObs::bind(0.0, vec![s]),
            "instant readings on an incidence stream must be rejected",
        );
        assert!(report.findings().iter().any(|f|
            f.message.contains("cases") && f.message.contains("accumulates")),
            "message must name the stream and explain why: {:?}", report.findings());
    }

    #[test]
    fn a_declared_gap_binds_and_the_uncovered_span_belongs_to_no_bin() {
        // Periods [2,3) and [5,6): the flow over (3,5) is covered by neither
        // row and must be discarded, not folded into a neighbour. With
        // start-anchored resets that needs no new mechanism: the bin scores
        // at 3, keeps accumulating (3,5) with nothing reading it, and is
        // zeroed at 5 when the second period opens — so the span vanishes.
        // Both starts and both stops are boundaries the integrator stops at.
        let s = spec_covering(
            "cases",
            vec![Period::new(2.0, 3.0).unwrap(), Period::new(5.0, 6.0).unwrap()],
            vec![3.0, 4.0],
        );
        let (bound, report) = BoundObs::bind(0.0, vec![s])
            .expect("a gap stated by per-row periods is legal (proposal rules table)");
        assert!(!report.is_fatal(), "{:?}", report.findings());
        assert_eq!(bound.times(), &[2.0, 3.0, 5.0, 6.0]);
        assert_eq!(bound.at_union_for_test(0), &[None, Some(0), None, Some(1)],
            "rows score at their stops, 3 and 6; nothing scores at 2 or 5");
        assert_eq!(bound.reset_at_union_for_test(0), &[true, false, true, false],
            "the bin opens at 2 and again at 5 — the reset at 5 is what discards (3,5)");
    }

    #[test]
    fn overlapping_declared_periods_are_fatal_and_named_as_overlap() {
        // period 0 = [0,3), period 1 = [1,4). The flow in [1,3) belongs to
        // both, so it would be scored twice. A different mistake from a gap,
        // and the message has to say which — the usual cause is a declared
        // width wider than the spacing between rows.
        let s = spec_covering(
            "cases",
            vec![Period::new(0.0, 3.0).unwrap(), Period::new(1.0, 4.0).unwrap()],
            vec![0.0, 0.0],
        );
        let report = expect_fatal(
            BoundObs::bind(0.0, vec![s]),
            "overlapping declared periods must be rejected",
        );
        assert!(report.findings().iter().any(|f|
            f.message.contains("cases") && f.message.contains("scored twice")),
            "message must name the stream and the overlap: {:?}", report.findings());
        assert!(!report.findings().iter().any(|f| f.message.contains("covered by neither")),
            "an overlap must not be reported as a gap: {:?}", report.findings());
    }

    #[test]
    fn a_declared_window_moves_the_scoring_boundary() {
        // The correction gh#833 exists to make. A file labels its rows 1, 2, 3
        // and `covers = day(time)` says row D covers [D, D+1). So the rows are
        // scored in the buckets closing at 2, 3, 4 — one bucket later than the
        // closing reading (`spec`: each row closes at its label), which closes
        // them at 1, 2, 3 and therefore reads the file a day early.
        //
        // This is asserted, not assumed: if the schedule were taken from the
        // row labels, both axes below would read [1, 2, 3].
        let undeclared = spec("cases", vec![1.0, 2.0, 3.0], vec![10.0, 11.0, 12.0]);
        let declared = spec_covering(
            "cases",
            vec![
                Period::new(1.0, 2.0).unwrap(),
                Period::new(2.0, 3.0).unwrap(),
                Period::new(3.0, 4.0).unwrap(),
            ],
            vec![10.0, 11.0, 12.0],
        );

        let (bound_u, _) = BoundObs::bind(0.0, vec![undeclared]).expect("closing binds");
        let (bound_d, report_d) = BoundObs::bind(0.0, vec![declared]).expect("declared binds");
        assert!(!report_d.is_fatal(), "a contiguous declaration is valid: {:?}", report_d.findings());

        assert_eq!(bound_u.times(), &[1.0, 2.0, 3.0], "the closing reading closes at the row labels");
        // The declared axis carries the first period's start (1) as a boundary
        // where nothing scores and the bin opens, then closes one bucket later
        // than the labels.
        assert_eq!(bound_d.times(), &[1.0, 2.0, 3.0, 4.0],
            "day(D) opens at the first label and closes each row at D+1");
        assert_eq!(bound_d.at_union_for_test(0), &[None, Some(0), Some(1), Some(2)],
            "rows SCORE at 2,3,4 — one bucket later; nothing scores at the opening boundary");
        assert_eq!(bound_d.reset_at_union_for_test(0), &[true, true, true, false],
            "the bin opens at 1 and at each subsequent start; no period opens at the last stop");
        assert_ne!(bound_u.at_union_for_test(0), bound_d.at_union_for_test(0),
            "the declaration must MOVE the scoring boundary");
    }

    #[test]
    fn a_multi_day_window_scores_at_its_stop_and_keeps_its_width() {
        // A weekly row covering seven days. Its schedule is the stop; its
        // width is 7.
        let s = spec_covering(
            "weekly",
            vec![Period::new(0.0, 7.0).unwrap(), Period::new(7.0, 14.0).unwrap()],
            vec![100.0, 120.0],
        );
        let (bound, report) = BoundObs::bind(0.0, vec![s]).expect("a weekly declaration binds");
        assert!(!report.is_fatal());
        assert_eq!(bound.times(), &[7.0, 14.0],
            "each row is scored at its stop; the first week opens AT the run's start, \
             where the bin is already empty, so no boundary is added there");
        assert_eq!(bound.at_union_for_test(0), &[Some(0), Some(1)]);

        // The periods survive binding: they are not validated and dropped.
        let periods = bound.stream_times(0).periods().expect("declared periods survive bind");
        assert_eq!(periods.len(), 2);
        assert_eq!(periods[0].width(), 7.0);
        assert_eq!(periods[1].width(), 7.0);
    }

    #[test]
    fn a_declared_first_period_opens_at_its_own_start_not_at_t_start() {
        // The leading-window defect. A stream declaring [5,6),[6,7) must reset
        // its accumulator at 5 — a boundary no observation closes — so the bin
        // scored at 6 holds one unit of flow, not everything since t_start.
        // That needs 5 on the union axis and a reset schedule that fires
        // there; with an axis of the stops alone and resets at the score
        // positions, the first bin silently spans [t_start, 6).
        let s = spec_covering(
            "cases",
            vec![Period::new(5.0, 6.0).unwrap(), Period::new(6.0, 7.0).unwrap()],
            vec![3.0, 4.0],
        );
        let (bound, report) = BoundObs::bind(0.0, vec![s]).expect("a contiguous declaration binds");
        assert!(!report.is_fatal());

        assert_eq!(bound.times(), &[5.0, 6.0, 7.0],
            "the first period's START is a boundary the integrator must stop at");
        assert_eq!(bound.at_union_for_test(0), &[None, Some(0), Some(1)],
            "nothing is SCORED at 5; the two rows score at their stops");
        assert_eq!(bound.reset_at_union_for_test(0), &[true, true, false],
            "the bin resets where each period OPENS (5 and 6), never at the final stop");
    }

    #[test]
    fn contiguous_periods_from_the_run_start_reset_where_they_score() {
        // Periods [0,1), [1,2), [2,3): the first opens at the run's start, so
        // no leading boundary; each later one opens at the previous stop, so
        // the bin resets where the previous row scored. No period opens at the
        // last stop, so nothing resets there — there is nothing left to
        // accumulate into.
        let (bound, _) = BoundObs::bind(0.0, vec![
            spec("cases", vec![1.0, 2.0, 3.0], vec![10.0, 11.0, 12.0]),
        ]).expect("binds");
        assert_eq!(bound.times(), &[1.0, 2.0, 3.0]);
        assert_eq!(bound.at_union_for_test(0), &[Some(0), Some(1), Some(2)]);
        assert_eq!(bound.reset_at_union_for_test(0), &[true, true, false]);
    }

    #[test]
    fn a_fixture_stated_as_labels_binds_as_contiguous_periods() {
        // `spec` gives only labels; an incidence stream reads them as the
        // periods closing at each, the first opening at the run's start — so
        // its schedule is the labels and its periods are explicit.
        let (bound, report) = BoundObs::bind(0.0, vec![
            spec("cases", vec![1.0, 2.0, 3.0], vec![10.0, 11.0, 12.0]),
        ]).expect("binds");
        assert!(!report.is_fatal());
        assert_eq!(bound.times(), &[1.0, 2.0, 3.0]);
        assert_eq!(
            bound.stream_times(0),
            &StreamTimes::Intervals(Period::contiguous(0.0, &[1.0, 2.0, 3.0]).unwrap()),
        );
        assert_eq!(bound.stream_times(0).periods().map(|ps| ps.len()), Some(3));
    }
}

#[cfg(test)]
mod temporal_kind_tests {
    //! `StreamProjection::temporal_kind()` classifies incidence vs
    //! prevalence, and `resets_after_observation()` is exactly the `Interval`
    //! (incidence) kind.
    use super::StreamProjection;
    use crate::resolved_expr::ResolvedExpr;
    use ir::observation::TemporalKind;

    #[test]
    fn temporal_kind_and_reset_agree_for_every_variant() {
        let flow = StreamProjection::FlowSum(vec![0]); // incidence
        let comp = StreamProjection::IntCompSum(vec![0]); // prevalence
        let expr = StreamProjection::Expr(ResolvedExpr::Const(0.0)); // prevalence-family

        assert_eq!(flow.temporal_kind(), TemporalKind::Interval);
        let ratio = StreamProjection::FlowRatio { numerator: vec![0], denominator: vec![0, 1] };
        assert_eq!(ratio.temporal_kind(), TemporalKind::Interval);
        assert!(ratio.resets_after_observation(), "a ratio is taken over the row's window");
        assert_eq!(comp.temporal_kind(), TemporalKind::Instant);
        assert_eq!(expr.temporal_kind(), TemporalKind::Instant);

        // the reset predicate is exactly "is this Interval"
        for p in [&flow, &comp, &expr] {
            assert_eq!(
                p.resets_after_observation(),
                p.temporal_kind() == TemporalKind::Interval
            );
        }
        // and concretely: only incidence resets
        assert!(flow.resets_after_observation());
        assert!(!comp.resets_after_observation());
        assert!(!expr.resets_after_observation());
    }
}

#[cfg(test)]
mod hole_scoring_tests {
    //! Holes at the scoring seam (`log_likelihood_from_flows_and_counts`). A
    //! hole (`None`) omits the stream's likelihood factor entirely
    //! (log-contribution 0); an observed zero (`Some(ObsCell::Scalar(0.0))`)
    //! scores the density at `y = 0`. The
    //! reset-survives-a-hole property is a filter-loop property and lives in
    //! `tests/sparse_holes_reset.rs`.
    use std::collections::HashMap;
    use std::sync::Arc;
    use super::{dense_cells, BoundObs, MultiStreamObsModel, ObsCell, StreamProjection, StreamSpec};
    use crate::compiled_model::CompiledModel;
    use crate::inference::ParticleState;
    use crate::inference::traits::ObservationModel;
    use ir::{
        expr::{BinOp, BinOpExpr, BinOpWrap, Expr, ParamExpr, ProjectedExpr},
        model::{
            Compartment, CompartmentKind, InitialConditions, OutputConfig,
            OutputSchedule, SimulationConfig,
        },
        observation::{
            Likelihood, ObservationModel as IrObs, ObservationSchedule,
            PoissonLikelihood, Projection,
        },
        parameter::{ParamValue, Parameter},
        transition::{DrawMethod, StoichiometryEntry, Transition},
        Model,
    };

    /// SIR with an incidence stream `cases = incidence(recovery)` and a
    /// Poisson likelihood `rate = rho * projected`. The projected value is
    /// the cumulative `recovery` flow over the interval; the likelihood is a
    /// pure function of (projected, observed), so scoring at a fixed
    /// (flows, counts) lets us isolate the hole-vs-observed-zero behaviour.
    fn model() -> Arc<CompiledModel> {
        let m = Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "hole_scoring".into(),
            version: "0.3".into(),
            time_unit: "days".into(),
            description: None,
            origin: None, origin_rata_die: None,
            compartments: vec![
                Compartment { name: "S".into(), kind: CompartmentKind::Integer },
                Compartment { name: "I".into(), kind: CompartmentKind::Integer },
                Compartment { name: "R".into(), kind: CompartmentKind::Integer },
            ],
            transitions: vec![
                Transition {
                    rate_state_grad: Default::default(),
                    name: "recovery".into(),
                    stoichiometry: vec![
                        StoichiometryEntry("I".into(), -1),
                        StoichiometryEntry("R".into(), 1),
                    ],
                    rate: Expr::BinOp(BinOpWrap { bin_op: BinOpExpr {
                        op: BinOp::Mul,
                        left: Box::new(Expr::Param(ParamExpr { param: "gamma".into() })),
                        right: Box::new(Expr::Pop(ir::expr::PopExpr { pop: "I".into() })),
                    }}),
                    metadata: None,
                    draw_method: DrawMethod::Poisson, rate_grad: Default::default(), lineage: None,
                },
            ],
            noise_processes: vec![],
            ode_equations: vec![],
            time_functions: vec![],
            tables: vec![],
            interventions: vec![],
            observations: vec![
                IrObs {
                    name: "cases".into(),
                    source: "cases".into(),
                    columns: vec![
                        ir::observation::ObsColumn { name: "time".into(), role: ir::observation::ColumnRole::Time },
                        ir::observation::ObsColumn { name: "cases".into(), role: ir::observation::ColumnRole::Value(ir::parameter::ParamKind::Count) },
                    ],
                    scored: "cases".into(),
                    emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
                    stratum: vec![],
                    covers: None,
                    projection: Projection::CumulativeFlow("recovery".into()),
                    projection_state_grad: Default::default(),
                    projection_flow_grad: Default::default(),
                    likelihood: Likelihood::Poisson(PoissonLikelihood {
                        // rate = rho * projected
                        rate: ir::Diffable::new(Expr::BinOp(BinOpWrap { bin_op: BinOpExpr {
                            op: BinOp::Mul,
                            left: Box::new(Expr::Param(ParamExpr { param: "rho".into() })),
                            right: Box::new(Expr::Projected(ProjectedExpr { projected: () })),
                        }})),
                    }),
                },
            ],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: vec![
                Parameter { name: "gamma".into(), value: ParamValue::Fixed { value: 0.1 }, param_kind: None, param_dim: None },
                Parameter { name: "rho".into(), value: ParamValue::Fixed { value: 0.5 }, param_kind: None, param_dim: None },
            ],
            initial_conditions: InitialConditions::constants({
                let mut h = HashMap::new();
                h.insert("S".into(), 950.0); h.insert("I".into(), 40.0); h.insert("R".into(), 10.0); h
            }),
            output: OutputConfig {
                times: OutputSchedule::AtTimes(vec![0.0, 30.0]),
                trajectory: true, observations: false,
            },
            simulation: SimulationConfig {
                t_start: 0.0, t_end: 30.0,
                dt: Some(1.0), rng_seed: Some(42),
                integrator: Default::default(),
                t_end_anchor: None, t_start_anchor: None,
            },
            presets: vec![],
            model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        };
        Arc::new(CompiledModel::new(m).unwrap())
    }

    /// Build a single-stream incidence obs model from explicit cells.
    fn obs_model(cells: Vec<Option<ObsCell>>, obs_times: Vec<f64>) -> MultiStreamObsModel {
        let compiled = model();
        let rec = compiled.model.transitions.iter()
            .position(|t| t.name == "recovery").unwrap();
        let spec = StreamSpec::dense(
            0.0,
            StreamProjection::FlowSum(vec![rec]),
            compiled.model.observations[0].clone(),
            cells,
            obs_times,
        );
        MultiStreamObsModel::new(
            BoundObs::bind(0.0, vec![spec]).expect("bind").0, compiled).unwrap()
    }

    /// The drivers that take the axis as an argument index the model by
    /// position along it, so the only axis they may be handed is the model's
    /// own (gh#833); a list that is shorter, or differs anywhere, is refused
    /// naming the first disagreement.
    #[test]
    fn the_obs_model_refuses_an_axis_that_is_not_its_own() {
        let m = obs_model(dense_cells(vec![1.0, 2.0, 3.0]), vec![3.0, 4.0, 5.0]);
        assert_eq!(m.obs_times(), &[3.0, 4.0, 5.0]);
        assert!(m.check_axis(&[3.0, 4.0, 5.0]).is_ok());
        let e = m.check_axis(&[3.0, 4.0]).unwrap_err();
        assert!(e.contains("2 entries against the model's 3") && e.contains("index 2"), "{e}");
        let e = m.check_axis(&[3.0, 4.5, 5.0]).unwrap_err();
        assert!(e.contains("index 1") && e.contains("4.5 handed, 4 in the model"), "{e}");
    }

    /// gh#268: `joint_observed()` is the per-union-index cross-stream sum used as
    /// the `--trace` `observed` column. It must
    /// mirror `score_streams`'s union/hole handling: a stream not scheduled at a
    /// union index contributes nothing, and a hole (`None`) contributes nothing.
    /// Two streams on staggered cadences exercise the `at_union == None` gap that
    /// the same-cadence integration tests don't reach.
    #[test]
    fn joint_observed_sums_scheduled_streams_and_omits_holes() {
        let compiled = model();
        let rec = compiled.model.transitions.iter()
            .position(|t| t.name == "recovery").unwrap();
        let mut ir_a = compiled.model.observations[0].clone();
        ir_a.name = "a".into();
        let mut ir_b = compiled.model.observations[0].clone();
        ir_b.name = "b".into();
        // a: t ∈ {1, 3}, value 10 at t=1 and a hole at t=3.
        let spec_a = StreamSpec::dense(
            0.0,
            StreamProjection::FlowSum(vec![rec]),
            ir_a,
            vec![Some(ObsCell::Scalar(10.0)), None],
            vec![1.0, 3.0],
        );
        // b: t ∈ {2}, value 20.
        let spec_b = StreamSpec::dense(
            0.0,
            StreamProjection::FlowSum(vec![rec]),
            ir_b,
            dense_cells(vec![20.0]),
            vec![2.0],
        );
        let m = MultiStreamObsModel::new(
            BoundObs::bind(0.0, vec![spec_a, spec_b]).expect("bind").0, compiled,
        ).unwrap();
        // union axis = [1, 2, 3]:
        //   t=1: a=10 (scheduled+observed), b not scheduled        -> 10
        //   t=2: a not scheduled,           b=20                    -> 20
        //   t=3: a hole (omitted),          b not scheduled         ->  0
        assert_eq!(m.joint_observed(), vec![10.0, 20.0, 0.0]);
    }

    /// (a) A `None` cell contributes exactly 0 to the joint log-likelihood,
    /// identical to having no observation at that index, and differs from
    /// `Some(Scalar(0.0))`, which scores the Poisson density at y = 0.
    #[test]
    fn hole_contributes_zero_and_differs_from_observed_zero() {
        let times = vec![7.0, 14.0, 21.0];
        // A non-trivial flow so `projected = rho * 100 = 50` and the Poisson
        // log-pmf at y = 0 is clearly nonzero (≈ -50). counts unused by this
        // likelihood but must be a valid slice.
        let flows = vec![100u64];
        let counts = vec![900i64, 40, 60];
        let params = model().default_params.clone();

        // Hole at obs_idx 1.
        let holed = obs_model(
            vec![Some(ObsCell::Scalar(30.0)), None, Some(ObsCell::Scalar(20.0))],
            times.clone());
        // Observed zero at obs_idx 1 (same elsewhere).
        let zeroed = obs_model(
            vec![Some(ObsCell::Scalar(30.0)), Some(ObsCell::Scalar(0.0)), Some(ObsCell::Scalar(20.0))],
            times.clone());

        let ll_hole = holed.log_likelihood_from_flows_and_counts(&flows, &counts, 1, &params);
        let ll_zero = zeroed.log_likelihood_from_flows_and_counts(&flows, &counts, 1, &params);

        // The hole contributes exactly 0.0 (omitted factor).
        assert_eq!(ll_hole, 0.0,
            "a hole must contribute exactly 0 to the joint log-likelihood, got {ll_hole}");
        // The observed-zero scores the Poisson density at y=0 with mean 50:
        // log P(0; 50) = -50. Far from zero — proves hole ≠ observed-zero.
        assert!(ll_zero.is_finite() && ll_zero < -10.0,
            "observed-zero must score the density (≈ -50 here), got {ll_zero}");
        assert_ne!(ll_hole, ll_zero,
            "hole (omit term) must DIFFER from observed-zero (score y=0): \
             hole={ll_hole} zero={ll_zero}");
    }

    /// (a, cont.) A hole at one index leaves every other index scored exactly
    /// as in the all-dense series — the hole is local, not a global skip.
    #[test]
    fn non_hole_indices_are_unaffected_by_a_hole_elsewhere() {
        let times = vec![7.0, 14.0, 21.0];
        let flows = vec![100u64];
        let counts = vec![900i64, 40, 60];
        let params = model().default_params.clone();

        let holed = obs_model(
            vec![Some(ObsCell::Scalar(30.0)), None, Some(ObsCell::Scalar(20.0))],
            times.clone());
        let dense = obs_model(
            dense_cells(vec![30.0, 99.0, 20.0]), // index-1 value irrelevant to 0 and 2
            times.clone());

        for idx in [0usize, 2] {
            let h = holed.log_likelihood_from_flows_and_counts(&flows, &counts, idx, &params);
            let d = dense.log_likelihood_from_flows_and_counts(&flows, &counts, idx, &params);
            assert_eq!(h, d,
                "obs_idx {idx} must score identically whether or not index 1 is a hole: \
                 holed={h} dense={d}");
        }
    }

    /// (c) Cells built by `dense_cells` score finitely, and the flat and
    /// trait (`ParticleState`) paths agree on them exactly.
    #[test]
    fn dense_cells_scoring_is_unchanged() {
        let times = vec![7.0, 14.0, 21.0];
        let flows = vec![100u64];
        let counts = vec![900i64, 40, 60];
        let params = model().default_params.clone();
        let values = vec![30.0, 45.0, 20.0];

        let m = obs_model(dense_cells(values.clone()), times.clone());

        // Also build via the trait path (ParticleState) to confirm both seams
        // agree on dense cells. The model has one `FlowSum(vec![recovery])`
        // stream ⇒ one `acc` slot; the seam reads `acc[0]` directly. `flows`
        // here is that already-summed per-stream bin (single transition), so the
        // flat `acc` arg and `state.acc` are the same vector.
        let state = ParticleState {
            counts: counts.clone(),
            flow_accumulators: flows.clone(),
            acc: flows.clone(),
            noise: Vec::new(),
            determ_carry: Vec::new(),
        };
        for idx in 0..3 {
            let flat = m.log_likelihood_from_flows_and_counts(&flows, &counts, idx, &params);
            let via_state = m.log_likelihood(&state, idx, &params);
            assert!(flat.is_finite(), "dense scoring must be finite at idx {idx}, got {flat}");
            assert_eq!(flat, via_state,
                "flat and trait paths must agree on dense cells at idx {idx}: \
                 flat={flat} state={via_state}");
        }
    }

    /// gh#269 matrix-drift guard: the joint log-likelihood must equal the sum
    /// of the per-stream contributions — structurally, since both route through
    /// `score_streams` (`.iter().sum()` is the joint, the Vec is per-stream).
    /// A 2-stream model with both streams scheduled and observed at the index makes
    /// each term nonzero (so the sum is a real check, not 0 == 0).
    #[test]
    fn sum_of_per_stream_loglik_equals_joint() {
        let compiled = model();
        let rec = compiled.model.transitions.iter()
            .position(|t| t.name == "recovery").unwrap();
        let mut ir_a = compiled.model.observations[0].clone();
        ir_a.name = "a".into();
        let mut ir_b = compiled.model.observations[0].clone();
        ir_b.name = "b".into();
        // Both streams on the same cadence so both are scheduled at every union
        // index — distinct observed values so the two terms differ.
        let times = vec![7.0, 14.0];
        let spec_a = StreamSpec::dense(
            0.0, StreamProjection::FlowSum(vec![rec]), ir_a,
            dense_cells(vec![30.0, 25.0]), times.clone());
        let spec_b = StreamSpec::dense(
            0.0, StreamProjection::FlowSum(vec![rec]), ir_b,
            dense_cells(vec![40.0, 55.0]), times.clone());
        let m = MultiStreamObsModel::new(
            BoundObs::bind(0.0, vec![spec_a, spec_b]).expect("bind").0, compiled,
        ).unwrap();

        let counts = vec![900i64, 40, 60];
        // One `acc` slot per Interval stream (two FlowSum streams ⇒ 2 slots).
        let acc = vec![100u64, 100u64];
        let params = model().default_params.clone();
        let state = ParticleState {
            counts: counts.clone(),
            flow_accumulators: vec![100u64],
            acc: acc.clone(),
            noise: Vec::new(),
            determ_carry: Vec::new(),
        };

        for idx in 0..times.len() {
            let joint = m.log_likelihood_from_flows_and_counts(&acc, &counts, idx, &params);
            let per_stream =
                m.log_likelihood_per_stream_from_flows_and_counts(&acc, &counts, idx, &params);
            assert_eq!(per_stream.len(), 2, "two streams ⇒ two contributions");
            // Each stream contributes a real (nonzero, finite) term here.
            for (si, &v) in per_stream.iter().enumerate() {
                assert!(v.is_finite() && v != 0.0,
                    "stream {si} at idx {idx} must contribute a real term, got {v}");
            }
            let sum: f64 = per_stream.iter().sum();
            assert_eq!(sum, joint,
                "Σ per_stream ({sum}) must equal joint ({joint}) at idx {idx}");
            // Trait path agrees too (uses the same seam).
            let via_state = m.log_likelihood_per_stream(&state, idx, &params);
            assert_eq!(via_state, per_stream,
                "trait per-stream must match flat per-stream at idx {idx}");
            assert_eq!(via_state.iter().sum::<f64>(),
                m.log_likelihood(&state, idx, &params),
                "trait: Σ per_stream must equal joint log_likelihood at idx {idx}");
        }
    }
}

