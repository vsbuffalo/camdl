//! Evaluates a model's observation likelihoods from the IR: the log-density
//! (dmeasure), its gradients with respect to the estimated parameters and to
//! the projected value, a sampler (rmeasure), the mean, and the explanation of
//! a `−∞` term.
//!
//! Each likelihood argument is an IR expression, resolved once against the
//! compiled model and evaluated with `projected` set to the projected
//! observation value.

use std::sync::Arc;
use crate::compiled_model::CompiledModel;
use crate::rng::StatefulRng;
use crate::propensity::EvalCtx;
use crate::resolved_expr::{
    ResolvedDerivEntry, ResolvedFlowGradMap, ResolvedProjGrad,
    ResolvedLikelihood, ResolveCtx, resolve_likelihood, eval_resolved, eval_emitted_grad,
    eval_deriv_entry,
};
use crate::state::{IntState, RealState};
use crate::inference::obs_loglik::{
    negbin_logpmf, zi_negbin_logpmf, zi_negbin_logpmf_grad, discretized_normal_logpmf_tol,
    poisson_logpmf, DEFAULT_TOL,
    negbin_logpmf_grad, discretized_normal_logpmf_grad, poisson_logpmf_grad,
    beta_binomial_logpmf_grad, beta_logpdf, beta_logpdf_grad, is_probability, is_trial_count,
};
use crate::inference::obs_attempt::NegInfCause;
use crate::inference::types::LOG_PROB_FLOOR;
use ir::observation::ObservationModel;
use rand::prelude::Distribution;
use rand_distr::{Gamma, Normal};

/// Resolve a Likelihood using the compiled model's index maps.
///
/// A resolve failure (an unknown parameter, compartment or table name inside
/// a likelihood expression) returns the underlying `SimError`, so the CLI can
/// report it as a diagnostic.
///
/// Refuses an argument that reads a real (ODE) compartment. Every value-path
/// evaluator (`MultiStreamObsModel`, `compile_obs_sample_pf`,
/// `compile_obs_mean_pf`, `compile_obs_loglik_pf`) passes a real state that is
/// never written, so the compartment would read as zero. `obs_name` names the
/// stream in the error.
pub(crate) fn resolve_likelihood_from_model(
    likelihood: &ir::observation::Likelihood,
    projection: &ir::observation::Projection,
    compiled: &CompiledModel,
    obs_name: &str,
) -> Result<ResolvedLikelihood, crate::error::SimError> {
    let resolved = resolve_likelihood_unchecked(likelihood, projection, compiled)?;
    for (arg, expr) in resolved.value_args() {
        if let Some(local) = crate::resolved_expr::first_real_state_read(
            expr, &compiled.resolved.bindings,
        ) {
            let name = &compiled.model.compartments[compiled.real_local_to_global[local]].name;
            return Err(crate::error::SimError::Validation(format!(
                "observation '{obs_name}': its likelihood argument `{arg}` reads the \
                 real-valued (ODE) compartment '{name}', which observation scoring and \
                 emission do not yet support — it would be read as zero (gh#681). \
                 Use integer compartments, flows, parameters or data columns only."
            )));
        }
    }
    Ok(resolved)
}

fn resolve_likelihood_unchecked(
    likelihood: &ir::observation::Likelihood,
    projection: &ir::observation::Projection,
    compiled: &CompiledModel,
) -> Result<ResolvedLikelihood, crate::error::SimError> {
    use ir::table::OobPolicy;
    use std::collections::HashMap;
    let table_meta: Vec<(OobPolicy, usize)> = compiled.model.tables.iter()
        .zip(&compiled.table_values_cache)
        .map(|(t, cached)| (t.out_of_bounds.clone(), cached.len()))
        .collect();
    let obs_flow_map: Option<HashMap<String, usize>> = match projection {
        ir::observation::Projection::FlowBindings { bindings, .. } => Some(
            bindings
                .iter()
                .enumerate()
                .map(|(i, b)| (b.name.clone(), i))
                .collect(),
        ),
        _ => None,
    };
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
        obs_flow_index: obs_flow_map.as_ref(),
    };
    resolve_likelihood(likelihood, &ctx)
}

/// Non-empty explanatory hint when an observation draw is undefined on a stream
/// that projects through a flow ratio or stream-local flow bindings and
/// evaluated a non-finite argument or draw.
pub fn flow_ratio_undefined_hint(is_flow_projection: bool, value: f64) -> &'static str {
    if is_flow_projection && !value.is_finite() {
        " — for example, an unregularized 0 / 0 flow ratio against n > 0 trials; \
         regularize with stream-local flow bindings"
    } else {
        ""
    }
}

/// The variance a Normal likelihood's `sd` argument implies: `sd²` for a
/// non-negative finite `sd` (including the `sd = 0` point-mass limit of the
/// discretized Normal, `#1459`), and `NaN` for negative, infinite, or `NaN`
/// `sd`. Squaring a negative `sd` would make the likelihood even in `sd` —
/// `sd = -3` scoring as `sd = 3`, a mirror mode at the negative reflection —
/// so strictly negative `sd` remains out of the domain (`gh#651`). One helper
/// for the value, the classifier, the sampler and all gradient arms, so they
/// cannot disagree about it.
fn normal_variance(sd: f64) -> f64 {
    if sd >= 0.0 && sd.is_finite() { sd * sd } else { f64::NAN }
}

/// Evaluate a resolved likelihood at (projected, observed, params).
///
/// `t` is the observation time. Likelihood expressions may reference
/// `time` (e.g. a reporting ramp `rho_t = rho_max/(1+exp(-(t-t_rep)/w_rep))`);
/// passing a frozen 0.0 silently corrupts any time-varying observation
/// model. Callers thread the actual observation time
/// (`MultiStreamObsModel::obs_times[obs_idx]`).
#[allow(dead_code)]
pub(crate) fn eval_likelihood_resolved(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    observed: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
) -> f64 {
    eval_likelihood_resolved_with_override(
        likelihood, t, projected, None, observed, aux, params, compiled, int_s, real_s, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_likelihood_resolved_with_override(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: Option<&[f64]>,
    observed: f64,
    // Per-observation auxiliary data (e.g. a binomial denominator `n = tested`),
    // keyed by declared column name. `Expr::ObsColumnRef` reads from this. Empty
    // when the likelihood references no aux column.
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    int_float_override: Option<&[f64]>,
) -> f64 {
    let ctx = |proj: f64| EvalCtx {
        model: compiled, int_s, real_s, params, t, dt: 0.0, projected: Some(proj),
        aux: Some(aux), int_float_override, per_eval: None, obs_flows, in_observation: true,
    };

    match likelihood {
        ResolvedLikelihood::NegBinomial { mean, dispersion, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let k = eval_resolved(dispersion, &ctx(projected));
            negbin_logpmf(observed, m, k)
        }
        ResolvedLikelihood::Normal { mean, sd, .. } => {
            // `Normal` is He et al. (2010)'s discretized-Normal *count*
            // likelihood (`discretized_normal_logpmf`).
            // A clearly-fractional observation probably means the user
            // intended a continuous Normal PDF; say so once so the
            // silent-coercion failure mode is visible. The flag keeps the
            // repeat off the run-notes lock on this hot path.
            if observed.is_finite() && (observed - observed.round()).abs() > 1e-6 {
                use std::sync::atomic::{AtomicBool, Ordering};
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    crate::run_notes::record(
                        crate::run_notes::RunNote::NonIntegerNormalObservation { observed });
                }
            }
            let m = eval_resolved(mean, &ctx(projected));
            let s = eval_resolved(sd, &ctx(projected));
            discretized_normal_logpmf_tol(observed, m, normal_variance(s), DEFAULT_TOL)
        }
        ResolvedLikelihood::Poisson { rate, .. } => {
            let r = eval_resolved(rate, &ctx(projected));
            poisson_logpmf(observed, r)
        }
        ResolvedLikelihood::Binomial { n, p, .. } => {
            // `NaN.round()` is NaN, `NaN.max(0.0)` is `0.0` (`f64::max`
            // returns the non-NaN operand) and `0.0 as u64` is `0`, so without
            // this a NaN observation is scored as an observed zero — a
            // perfectly ordinary density for a datum that is not there. A hole
            // is not a zero, and every family whose log-pmf takes the observed
            // value as an `f64` refuses a NaN in `obs_loglik.rs`; this family
            // rounds to `u64` first, which is why the refusal has to be here.
            if observed.is_nan() { return f64::NEG_INFINITY; }
            let n_val = eval_resolved(n, &ctx(projected));
            let p_val = eval_resolved(p, &ctx(projected));
            // A trial count that is NaN or negative is out of the domain:
            // `NaN.round().max(0.0)` and `(-5.0).round().max(0.0)` are both
            // `0.0`, which would score the row as a zero-trial observation
            // (exactly 0 for k = 0) instead of refusing it.
            if !is_trial_count(n_val) { return f64::NEG_INFINITY; }
            let k = observed.round().max(0.0) as u64;
            let n_int = n_val.round().max(0.0) as u64;
            // `binom_logpmf` scores `p >= 1` as `p = 1` and `p <= 0` as
            // `p = 0`, so `p = 1.3` with `k = n` would score 0. For the
            // observation family an out-of-range `p` is out of the domain.
            // Checked here rather than in `binom_logpmf`, which the initial-
            // condition Binomial law also calls: refusing there is a separate
            // decision. After the zero-trials row, which scores exactly 0
            // whatever `p` is — `binom_logpmf` orders its own NaN check the
            // same way, and a NaN `p` gets `-inf` from both.
            if n_int != 0 && !is_probability(p_val) {
                return f64::NEG_INFINITY;
            }
            crate::inference::obs_loglik::binom_logpmf(k, n_int, p_val)
        }
        ResolvedLikelihood::BetaBinomial { n, alpha, beta, .. } => {
            // The Binomial guard above, for the same reason: a NaN rounds to
            // `0.0` and casts to `k = 0`, so a datum that is not there would
            // score as an observed zero. The gradient helper
            // (`beta_binomial_logpmf_grad`) returns the zero gradient of
            // `-inf` for a NaN `k`, so this guard also keeps the value and the
            // gradient in agreement about the same observation.
            if observed.is_nan() { return f64::NEG_INFINITY; }
            let n_val = eval_resolved(n, &ctx(projected));
            let alpha_val = eval_resolved(alpha, &ctx(projected));
            let beta_val = eval_resolved(beta, &ctx(projected));
            // See the Binomial arm: a NaN or negative `n` is not zero trials.
            if !is_trial_count(n_val) { return f64::NEG_INFINITY; }
            let k = observed.round().max(0.0) as u64;
            let n_int = n_val.round().max(0.0) as u64;
            crate::inference::obs_loglik::beta_binomial_logpmf(k, n_int, alpha_val, beta_val)
        }
        ResolvedLikelihood::Beta { mean, concentration, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let c = eval_resolved(concentration, &ctx(projected));
            beta_logpdf(observed, m, c)
        }
        ResolvedLikelihood::Bernoulli { p, .. } => {
            let p_val = eval_resolved(p, &ctx(projected));
            crate::inference::obs_loglik::bernoulli_logpmf(observed, p_val)
        }
        ResolvedLikelihood::ZeroInflatedNegBinomial { mean, dispersion, pi, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let k = eval_resolved(dispersion, &ctx(projected));
            let p = eval_resolved(pi, &ctx(projected));
            zi_negbin_logpmf(observed, m, k, p)
        }
    }
}

/// Evaluate the trial count `n` of a `Binomial` or `BetaBinomial` likelihood
/// on the actual particle state (diagnostic path only — never fabricates a
/// probe). Returns `None` for other families or if `n` is non-finite / negative.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_trial_count(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: Option<&[f64]>,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
) -> Option<u64> {
    let n_expr = match likelihood {
        ResolvedLikelihood::Binomial { n, .. }
        | ResolvedLikelihood::BetaBinomial { n, .. } => n,
        _ => return None,
    };
    let ctx = EvalCtx {
        model: compiled, int_s, real_s, params, t, dt: 0.0, projected: Some(projected),
        aux: Some(aux), int_float_override: None, per_eval: None, obs_flows, in_observation: true,
    };
    let n_val = eval_resolved(n_expr, &ctx);
    if is_trial_count(n_val) && n_val.is_finite() {
        Some(n_val.round().max(0.0) as u64)
    } else {
        None
    }
}

/// Says which `−∞` guard [`eval_likelihood_resolved`] took, for one particle
/// at one stream.
///
/// Call only when that function has already returned `−∞`: this is the
/// explanation, not the decision. The value function stays the sole authority
/// on whether a term is `−∞`; if the guard walk here ever drifts from it the
/// result is [`NegInfCause::Unclassified`], never a wrong log-density.
///
/// Failure-path only (`pgas_init`'s collapse report). It re-evaluates each
/// likelihood argument through the same `EvalCtx` the value function builds, so
/// the arguments it classifies are the ones that were scored.
///
/// The guards are walked in each family's own order, because the order decides
/// the result: `beta_binomial_logpmf` checks `n == 0` first, before the shape
/// parameters are read, so a zero-effort survey row is exactly `0.0` whatever
/// the shapes are.
// Signature deliberately mirrors `eval_likelihood_resolved` argument for
// argument: the two must be handed the same inputs or the explanation is not
// about the term that was scored.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn explain_likelihood_neg_inf(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    observed: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
) -> NegInfCause {
    explain_likelihood_neg_inf_with_flows(
        likelihood, t, projected, None, observed, aux, params, compiled, int_s, real_s,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn explain_likelihood_neg_inf_with_flows(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: Option<&[f64]>,
    observed: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
) -> NegInfCause {
    let ctx = |proj: f64| EvalCtx {
        model: compiled, int_s, real_s, params, t, dt: 0.0, projected: Some(proj),
        aux: Some(aux), int_float_override: None, per_eval: None, obs_flows, in_observation: true,
    };
    let nan = |arg: &str| NegInfCause::ArgumentNaN { arg: arg.to_string() };
    let domain = |arg: &str, value: f64| NegInfCause::ArgumentOutOfDomain {
        arg: arg.to_string(),
        value,
    };
    let outside = NegInfCause::ObservedOutsideSupport { observed };

    if observed.is_nan() {
        return NegInfCause::ObservationNotFinite;
    }

    // The count families round the observed value and the denominator into
    // `u64` before the guards see them, so the explanation must too.
    let k_of = |y: f64| y.round().max(0.0) as u64;

    match likelihood {
        ResolvedLikelihood::Poisson { rate, .. } => {
            let r = eval_resolved(rate, &ctx(projected));
            if r.is_nan() {
                nan("rate")
            } else if r <= 0.0 && observed.round() != 0.0 {
                outside
            } else {
                NegInfCause::Unclassified
            }
        }
        ResolvedLikelihood::NegBinomial { mean, dispersion, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let d = eval_resolved(dispersion, &ctx(projected));
            if m.is_nan() {
                nan("mean")
            } else if d.is_nan() {
                nan("dispersion")
            } else if m <= 0.0 && observed.round() != 0.0 {
                outside
            } else if d <= 0.0 {
                domain("dispersion", d)
            } else {
                NegInfCause::Unclassified
            }
        }
        ResolvedLikelihood::ZeroInflatedNegBinomial { mean, dispersion, pi, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let d = eval_resolved(dispersion, &ctx(projected));
            let p = eval_resolved(pi, &ctx(projected));
            if m.is_nan() {
                nan("mean")
            } else if d.is_nan() {
                nan("dispersion")
            } else if p.is_nan() {
                // A model argument, not data: `zi_negbin_logpmf` rejects it
                // with the out-of-range `pi` below.
                nan("pi")
            } else if !is_probability(p) {
                // Not a mixture weight, whatever the observation.
                domain("pi", p)
            } else if observed.round() != 0.0 && p >= 1.0 {
                // All mass at zero: a positive count is impossible.
                domain("pi", p)
            } else if m <= 0.0 && observed.round() != 0.0 {
                outside
            } else if d <= 0.0 {
                domain("dispersion", d)
            } else {
                NegInfCause::Unclassified
            }
        }
        ResolvedLikelihood::Normal { mean, sd, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let s = eval_resolved(sd, &ctx(projected));
            let var = normal_variance(s);
            if m.is_nan() {
                nan("mean")
            } else if s.is_nan() {
                nan("sd")
            } else if !var.is_finite() || var < 0.0 {
                domain("sd", s)
            } else if var == 0.0 && !m.is_finite() {
                domain("mean", m)
            } else {
                // Past the domain guard (sd >= 0 with finite variance; finite
                // mean at sd == 0), the discretized-Normal probability is
                // floored at `tol`, so it never reaches `-inf`.
                NegInfCause::Unclassified
            }
        }
        ResolvedLikelihood::Binomial { n, p, .. } => {
            let n_val = eval_resolved(n, &ctx(projected));
            let p_val = eval_resolved(p, &ctx(projected));
            let k = k_of(observed);
            let n_int = k_of(n_val);
            if n_val.is_nan() {
                // Checked before the zero-trials guard: `NaN.round().max(0.0)`
                // is `0.0` (`f64::max` returns the non-NaN operand), so a NaN
                // denominator reaches the value function's `n == 0` branch and
                // would otherwise be reported as a data-only zero-trials row.
                nan("n")
            } else if !is_trial_count(n_val) {
                domain("n", n_val)
            } else if n_int == 0 && k != 0 {
                NegInfCause::ZeroTrialsPositiveCount
            } else if p_val.is_nan() {
                nan("p")
            } else if n_int != 0 && !is_probability(p_val) {
                // The value arm's domain check, in the same position.
                domain("p", p_val)
            } else if k > n_int {
                NegInfCause::CountExceedsTrials
            } else if (p_val <= 0.0 && k != 0) || (p_val >= 1.0 && k != n_int) {
                outside
            } else {
                NegInfCause::Unclassified
            }
        }
        ResolvedLikelihood::BetaBinomial { n, alpha, beta, .. } => {
            let n_val = eval_resolved(n, &ctx(projected));
            let a = eval_resolved(alpha, &ctx(projected));
            let b = eval_resolved(beta, &ctx(projected));
            let k = k_of(observed);
            let n_int = k_of(n_val);
            if n_val.is_nan() {
                nan("n")
            } else if !is_trial_count(n_val) {
                domain("n", n_val)
            } else if n_int == 0 && k != 0 {
                NegInfCause::ZeroTrialsPositiveCount
            } else if a.is_nan() {
                nan("alpha")
            } else if b.is_nan() {
                nan("beta")
            } else if k > n_int {
                NegInfCause::CountExceedsTrials
            } else if (a == 0.0 && b > 0.0 && b.is_finite() && k != 0)
                || (b == 0.0 && a > 0.0 && a.is_finite() && k != n_int)
            {
                // One-sided boundary point-mass limits (`mean = 0` or `mean = 1`
                // with positive finite concentration): valid degenerate
                // distribution whose support excludes `k`, matching Binomial.
                outside
            } else if a <= 0.0 || !a.is_finite() {
                domain("alpha", a)
            } else if b <= 0.0 || !b.is_finite() {
                domain("beta", b)
            } else {
                NegInfCause::Unclassified
            }
        }
        ResolvedLikelihood::Beta { mean, concentration, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let c = eval_resolved(concentration, &ctx(projected));
            if m.is_nan() {
                nan("mean")
            } else if c.is_nan() {
                nan("concentration")
            } else if !(observed > 0.0 && observed < 1.0) {
                outside
            } else if c <= 0.0 {
                domain("concentration", c)
            } else if !(m > 0.0 && m < 1.0) {
                // `a = mean·φ` or `b = (1−mean)·φ` non-positive.
                domain("mean", m)
            } else {
                NegInfCause::Unclassified
            }
        }
        ResolvedLikelihood::Bernoulli { p, .. } => {
            // The family's two `-inf` routes: a NaN `p` and a `p` outside
            // `[0, 1]`. Past them the probability is floored
            // at `LOG_PROB_FLOOR` before the log, so every in-domain `p`
            // scores finitely.
            let p_val = eval_resolved(p, &ctx(projected));
            if p_val.is_nan() {
                nan("p")
            } else if !is_probability(p_val) {
                domain("p", p_val)
            } else {
                NegInfCause::Unclassified
            }
        }
    }
}

/// Gradient of `eval_likelihood_resolved` w.r.t. estimated parameters.
///
/// Accumulates into `grad[i] += d(log L)/d(θ_i)` for each estimated parameter,
/// chain-ruling through every likelihood-argument expression that may depend
/// on θ. Mirrors `eval_likelihood_resolved` exactly so the gradient and the
/// scalar match.
///
/// The `∂arg/∂θ` factor comes from the compiler-emitted gradient map
/// (`*_grad`, resolved into each arm's `*_grad` carrier), evaluated through
/// [`eval_emitted_grad`](crate::resolved_expr::eval_emitted_grad), the same
/// evaluator the ODE backend uses for `rate_grad`. Because the OCaml autodiff
/// inlines a `DerivedExpr` projection into the argument before differentiating,
/// a parameter that reaches an observation through the projection
/// (`projected = qgam · prevalence`) contributes its chain-rule term
/// `∂L/∂projected · ∂projected/∂θ`; differentiating the argument alone would
/// make that term zero. The per-distribution `∂logpmf/∂arg` factors
/// (`negbin_logpmf_grad`, …) are computed at runtime.
#[allow(dead_code)]
pub(crate) fn eval_likelihood_resolved_grad(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    observed: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    estimated_to_model: &[usize],
    grad: &mut [f64],
) {
    eval_likelihood_resolved_grad_with_override(
        likelihood, t, projected, None, observed, aux, params, compiled, int_s, real_s,
        None, estimated_to_model, grad,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_likelihood_resolved_grad_with_override(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: Option<&[f64]>,
    observed: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    int_float_override: Option<&[f64]>,
    estimated_to_model: &[usize],
    grad: &mut [f64],
) {
    let ctx_at = |proj: f64| EvalCtx {
        model: compiled, int_s, real_s, params, t, dt: 0.0,
        projected: Some(proj), aux: Some(aux), int_float_override, per_eval: None,
        obs_flows, in_observation: true,
    };
    let ctx = ctx_at(projected);

    match likelihood {
        ResolvedLikelihood::NegBinomial { mean, mean_grad, dispersion, dispersion_grad, .. } => {
            let m = eval_resolved(mean, &ctx);
            let k = eval_resolved(dispersion, &ctx);
            let (d_mu, d_k) = negbin_logpmf_grad(observed, m, k);
            for (i, &model_idx) in estimated_to_model.iter().enumerate() {
                let dm = eval_emitted_grad(mean_grad, model_idx, &ctx);
                let dk = eval_emitted_grad(dispersion_grad, model_idx, &ctx);
                grad[i] += d_mu * dm + d_k * dk;
            }
        }
        ResolvedLikelihood::Normal { mean, mean_grad, sd, sd_grad, .. } => {
            // Discretized-normal in the implementation; gradients w.r.t.
            // (mean, variance) come from `discretized_normal_logpmf_grad`,
            // then chain-ruled to (mean, sd) via d(var)/d(sd) = 2·sd.
            let m = eval_resolved(mean, &ctx);
            let s = eval_resolved(sd, &ctx);
            let var = normal_variance(s);
            let (d_mu, d_var) = discretized_normal_logpmf_grad(observed, m, var, DEFAULT_TOL);
            // Short-circuit when both partials are 0 (including the sd == 0
            // boundary, the tol floor, and out-of-domain guards): `sd_grad`
            // itself can be ±∞ at sd = 0 (e.g. d/dx sqrt(x) at x = 0), and
            // `0.0 * inf` would produce NaN.
            if d_mu != 0.0 || d_var != 0.0 {
                // d(log L)/d(sd) = d(log L)/d(var) · d(var)/d(sd) = d_var · 2·sd.
                // The `2·sd` Jacobian stays in this runtime factor — the emitted
                // `sd_grad` is ∂sd/∂θ, not ∂var/∂θ.
                let d_sd = d_var * 2.0 * s;
                for (i, &model_idx) in estimated_to_model.iter().enumerate() {
                    let dm = if d_mu != 0.0 { eval_emitted_grad(mean_grad, model_idx, &ctx) } else { 0.0 };
                    let ds = if d_sd != 0.0 { eval_emitted_grad(sd_grad, model_idx, &ctx) } else { 0.0 };
                    grad[i] += d_mu * dm + d_sd * ds;
                }
            }
        }
        ResolvedLikelihood::Poisson { rate, rate_grad, .. } => {
            let r = eval_resolved(rate, &ctx);
            let d_rate = poisson_logpmf_grad(observed, r);
            for (i, &model_idx) in estimated_to_model.iter().enumerate() {
                let dr = eval_emitted_grad(rate_grad, model_idx, &ctx);
                grad[i] += d_rate * dr;
            }
        }
        ResolvedLikelihood::Binomial { n, p, p_grad, .. } => {
            // log p(k|n,p) = log C(n,k) + k·log(p) + (n-k)·log(1-p)
            // n is integer-valued (rounded) and θ-independent (the gradient
            // capability gate, `inference::gradient_capability`, refuses an
            // estimated parameter that reaches `n`); it carries no gradient.
            // d/dp = k/p - (n-k)/(1-p)
            // The zero gradient of the value arm's `-inf`, as every
            // `*_logpmf_grad` in `obs_loglik.rs` returns for a NaN argument.
            // Without it the NaN would become `k = 0` and this would
            // accumulate a finite `-n/(1 - p)` at a point the value function
            // rejects: a `-inf` value paired with a nonzero gradient.
            if observed.is_nan() { return; }
            let n_val = eval_resolved(n, &ctx);
            let p_val = eval_resolved(p, &ctx);
            // The zero gradient of the value arm's `-inf` for a NaN or
            // negative `n`.
            if !is_trial_count(n_val) { return; }
            let n_int = n_val.round().max(0.0) as u64;
            let k_obs = observed.round().max(0.0) as u64;
            if p_val > 0.0 && p_val < 1.0 && k_obs <= n_int {
                let d_p = k_obs as f64 / p_val - (n_int - k_obs) as f64 / (1.0 - p_val);
                for (i, &model_idx) in estimated_to_model.iter().enumerate() {
                    let dp = eval_emitted_grad(p_grad, model_idx, &ctx);
                    grad[i] += d_p * dp;
                }
            }
        }
        ResolvedLikelihood::BetaBinomial { n, alpha, alpha_grad, beta, beta_grad, .. } => {
            // log L = log C(n,k) + lgamma(k+α) + lgamma(n−k+β) + lgamma(α+β)
            //         − lgamma(n+α+β) − lgamma(α) − lgamma(β)
            // n is integer-valued (rounded) and θ-independent (refused by the
            // gradient capability gate otherwise); it carries no gradient,
            // exactly as the Binomial arm treats its `n`.
            // The combinatorial log C(n,k) term carries no α/β dependence. The
            // remaining gradient w.r.t. (α, β) comes from
            // `beta_binomial_logpmf_grad`, then chain-rules to each estimated
            // param via the emitted α/β gradient maps.
            let n_val = eval_resolved(n, &ctx);
            let alpha_val = eval_resolved(alpha, &ctx);
            let beta_val = eval_resolved(beta, &ctx);
            // The zero gradient of the value arm's `-inf` for a NaN or
            // negative `n`.
            if !is_trial_count(n_val) { return; }
            let n_round = n_val.round().max(0.0);
            let (d_alpha, d_beta) =
                beta_binomial_logpmf_grad(observed, n_round, alpha_val, beta_val);
            for (i, &model_idx) in estimated_to_model.iter().enumerate() {
                let da = eval_emitted_grad(alpha_grad, model_idx, &ctx);
                let db = eval_emitted_grad(beta_grad, model_idx, &ctx);
                grad[i] += d_alpha * da + d_beta * db;
            }
        }
        ResolvedLikelihood::Beta { mean, mean_grad, concentration, concentration_grad, .. } => {
            // log f = (a−1)ln x + (b−1)ln(1−x) + lgamma(φ) − lgamma(a) − lgamma(b),
            // a = mean·φ, b = (1−mean)·φ. The (mean, φ) partials from
            // `beta_logpdf_grad` chain-rule to each estimated param via the
            // emitted mean/concentration gradient maps.
            let m = eval_resolved(mean, &ctx);
            let c = eval_resolved(concentration, &ctx);
            let (d_mean, d_conc) = beta_logpdf_grad(observed, m, c);
            for (i, &model_idx) in estimated_to_model.iter().enumerate() {
                let dm = eval_emitted_grad(mean_grad, model_idx, &ctx);
                let dc = eval_emitted_grad(concentration_grad, model_idx, &ctx);
                grad[i] += d_mean * dm + d_conc * dc;
            }
        }
        ResolvedLikelihood::Bernoulli { p, p_grad, .. } => {
            // log L = log(p)         if observed > 0.5
            //       = log(1 - p)     otherwise
            // At the endpoints the value is floored at `LOG_PROB_FLOOR`, so
            // the gradient below is exact only when 0 < p < 1.
            let p_val = eval_resolved(p, &ctx);
            // The zero gradient of the value function's `-inf`, as every
            // `*_logpmf_grad` in `obs_loglik.rs` returns for an invalid
            // argument. A NaN `observed` is false for `> 0.5` and
            // would otherwise take the `1 - p` branch and accumulate a finite
            // gradient at a point the value function rejects; a NaN or
            // out-of-range `p_val` already falls out of the range test below,
            // and is named here with the value function's own domain test so
            // the two guards read together.
            if observed.is_nan() || !is_probability(p_val) { return; }
            if p_val > 0.0 && p_val < 1.0 {
                let d_log = if observed > 0.5 { 1.0 / p_val } else { -1.0 / (1.0 - p_val) };
                for (i, &model_idx) in estimated_to_model.iter().enumerate() {
                    let dp = eval_emitted_grad(p_grad, model_idx, &ctx);
                    grad[i] += d_log * dp;
                }
            }
        }
        ResolvedLikelihood::ZeroInflatedNegBinomial {
            mean, mean_grad, dispersion, dispersion_grad, pi, pi_grad, ..
        } => {
            // The mixture's (mu, k, pi) partials chain-rule to each estimated
            // parameter through the emitted gradient maps, exactly as the
            // NegBinomial arm above does for its two.
            let m = eval_resolved(mean, &ctx);
            let k = eval_resolved(dispersion, &ctx);
            let p = eval_resolved(pi, &ctx);
            let (d_mean, d_disp, d_pi) = zi_negbin_logpmf_grad(observed, m, k, p);
            for (i, &model_idx) in estimated_to_model.iter().enumerate() {
                let dm = eval_emitted_grad(mean_grad, model_idx, &ctx);
                let dk = eval_emitted_grad(dispersion_grad, model_idx, &ctx);
                let dp = eval_emitted_grad(pi_grad, model_idx, &ctx);
                grad[i] += d_mean * dm + d_disp * dk + d_pi * dp;
            }
        }
    }
}

/// Evaluate a resolved `∂arg/∂projected` ([`ResolvedProjGrad`]) to a number:
/// `None` → 0 (the argument does not read the projection output), `Grad` → the
/// value evaluator, `Unsupported` → **unreachable on a gated path** (the
/// gradient-method capability gate in `inference::gradient_capability` refuses
/// any nonsmooth-of-projection argument before a gradient is taken), so a
/// `debug_assert` surfaces a regression and release falls back to 0.
#[inline]
fn eval_proj_grad(proj: &ResolvedProjGrad, ctx: &EvalCtx<'_>) -> f64 {
    match proj {
        None => 0.0,
        Some(ResolvedDerivEntry::Grad(e)) => eval_resolved(e, ctx),
        Some(ResolvedDerivEntry::Unsupported { code }) => {
            debug_assert!(
                false,
                "ungated Unsupported proj_grad ({code:?}) reached dlogp_dprojected — the \
                 §1h gate invariant was violated"
            );
            0.0
        }
    }
}

/// `∂ log p(y | ·)/∂projected` — the observation score with respect to the projected
/// value, summed over every distribution argument that depends on `projected`:
/// `Σ_arg (∂logp/∂arg)·(∂arg/∂projected)`. The per-distribution `∂logp/∂arg`
/// partials are the same runtime factors [`eval_likelihood_resolved_grad`] uses
/// (`negbin_logpmf_grad`, …); the chained `∂arg/∂projected` factor is the
/// compiler-emitted `proj_grad` (from the `WrtProjected` autodiff), so a
/// reporting rate `rho·projected` and the He mean-linked variance are
/// supported, not only `arg = projected`.
///
/// This is factor 2 of the ODE gradient (the trajectory chain); factor 1 (θ
/// entering the distribution directly, `projected` held fixed) is
/// `eval_likelihood_resolved_grad`. The two are orthogonal and summed by the
/// caller.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn dlogp_dprojected(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    observed: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    int_float_override: Option<&[f64]>,
) -> f64 {
    dlogp_dprojected_with_flows(
        likelihood, t, projected, None, observed, aux, params, compiled, int_s, real_s,
        int_float_override,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dlogp_dprojected_with_flows(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: Option<&[f64]>,
    observed: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    int_float_override: Option<&[f64]>,
) -> f64 {
    let ctx = EvalCtx {
        model: compiled, int_s, real_s, params, t, dt: 0.0,
        projected: Some(projected), aux: Some(aux), int_float_override, per_eval: None,
        obs_flows, in_observation: true,
    };
    match likelihood {
        ResolvedLikelihood::NegBinomial { mean, dispersion, mean_proj, dispersion_proj, .. } => {
            let m = eval_resolved(mean, &ctx);
            let k = eval_resolved(dispersion, &ctx);
            let (d_mu, d_k) = negbin_logpmf_grad(observed, m, k);
            d_mu * eval_proj_grad(mean_proj, &ctx) + d_k * eval_proj_grad(dispersion_proj, &ctx)
        }
        ResolvedLikelihood::Normal { mean, sd, mean_proj, sd_proj, .. } => {
            let m = eval_resolved(mean, &ctx);
            let s = eval_resolved(sd, &ctx);
            let var = normal_variance(s);
            let (d_mu, d_var) = discretized_normal_logpmf_grad(observed, m, var, DEFAULT_TOL);
            if d_mu == 0.0 && d_var == 0.0 {
                return 0.0;
            }
            let d_sd = d_var * 2.0 * s;
            let term_mu = if d_mu != 0.0 { d_mu * eval_proj_grad(mean_proj, &ctx) } else { 0.0 };
            let term_sd = if d_sd != 0.0 { d_sd * eval_proj_grad(sd_proj, &ctx) } else { 0.0 };
            term_mu + term_sd
        }
        ResolvedLikelihood::Poisson { rate, rate_proj, .. } => {
            let r = eval_resolved(rate, &ctx);
            poisson_logpmf_grad(observed, r) * eval_proj_grad(rate_proj, &ctx)
        }
        ResolvedLikelihood::Binomial { n, p, p_proj, .. } => {
            // `n` is θ- and projection-independent (`inference::gradient_capability`
            // refuses an `n` that reads the projection), so only `p`'s projection
            // derivative contributes to factor 2.
            // Same guard, same reason as the parameter-gradient arm: the caller
            // sums the two factors, so a NaN observation
            // must contribute zero to both or the sum disagrees with the value
            // function that rejected it.
            if observed.is_nan() { return 0.0; }
            let n_val = eval_resolved(n, &ctx);
            let p_val = eval_resolved(p, &ctx);
            if !is_trial_count(n_val) { return 0.0; }
            let n_int = n_val.round().max(0.0) as u64;
            let k_obs = observed.round().max(0.0) as u64;
            if p_val > 0.0 && p_val < 1.0 && k_obs <= n_int {
                let d_p = k_obs as f64 / p_val - (n_int - k_obs) as f64 / (1.0 - p_val);
                d_p * eval_proj_grad(p_proj, &ctx)
            } else {
                0.0
            }
        }
        ResolvedLikelihood::BetaBinomial { n, alpha, beta, alpha_proj, beta_proj, .. } => {
            let n_val = eval_resolved(n, &ctx);
            let alpha_val = eval_resolved(alpha, &ctx);
            let beta_val = eval_resolved(beta, &ctx);
            if !is_trial_count(n_val) { return 0.0; }
            let n_round = n_val.round().max(0.0);
            let (d_alpha, d_beta) =
                beta_binomial_logpmf_grad(observed, n_round, alpha_val, beta_val);
            d_alpha * eval_proj_grad(alpha_proj, &ctx) + d_beta * eval_proj_grad(beta_proj, &ctx)
        }
        ResolvedLikelihood::Beta { mean, concentration, mean_proj, concentration_proj, .. } => {
            let m = eval_resolved(mean, &ctx);
            let c = eval_resolved(concentration, &ctx);
            let (d_mean, d_conc) = beta_logpdf_grad(observed, m, c);
            d_mean * eval_proj_grad(mean_proj, &ctx)
                + d_conc * eval_proj_grad(concentration_proj, &ctx)
        }
        ResolvedLikelihood::Bernoulli { p, p_proj, .. } => {
            let p_val = eval_resolved(p, &ctx);
            // Same guard, same reason as the parameter-gradient arm in
            // `eval_likelihood_resolved_grad`: the caller sums
            // the two factors, so a rejected term must contribute zero to both
            // or the sum disagrees with the value function that rejected it.
            if observed.is_nan() || !is_probability(p_val) { return 0.0; }
            if p_val > 0.0 && p_val < 1.0 {
                let d_log = if observed > 0.5 { 1.0 / p_val } else { -1.0 / (1.0 - p_val) };
                d_log * eval_proj_grad(p_proj, &ctx)
            } else {
                0.0
            }
        }
        ResolvedLikelihood::ZeroInflatedNegBinomial {
            mean, dispersion, pi, mean_proj, dispersion_proj, pi_proj, ..
        } => {
            let m = eval_resolved(mean, &ctx);
            let k = eval_resolved(dispersion, &ctx);
            let p = eval_resolved(pi, &ctx);
            let (d_mean, d_disp, d_pi) = zi_negbin_logpmf_grad(observed, m, k, p);
            d_mean * eval_proj_grad(mean_proj, &ctx)
                + d_disp * eval_proj_grad(dispersion_proj, &ctx)
                + d_pi * eval_proj_grad(pi_proj, &ctx)
        }
    }
}

/// Accumulate `out[slot] += d_arg * ∂arg/∂flow_slot` for every direct
/// `ObsFlowRef` entry in `flow_grad`.
#[inline]
fn accum_flow_grad(
    d_arg: f64,
    flow_grad: &ResolvedFlowGradMap,
    ctx: &EvalCtx<'_>,
    out: &mut [f64],
) {
    if d_arg == 0.0 {
        return;
    }
    for (slot, entry) in &flow_grad.0 {
        out[*slot] += d_arg * eval_deriv_entry(entry, ctx);
    }
}

/// `∂ log p(y | ·) / ∂ obs_flow[slot]` for direct `ObsFlowRef` references in
/// likelihood arguments (un-inlined; `projected`'s dependence on flow bindings
/// enters separately via `dlogp_dprojected * projection_flow_grad` so nothing
/// is double-counted).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlogp_dobs_flow(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: &[f64],
    observed: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    int_float_override: Option<&[f64]>,
) -> Vec<f64> {
    let mut out = vec![0.0; obs_flows.len()];
    let ctx = EvalCtx {
        model: compiled, int_s, real_s, params, t, dt: 0.0,
        projected: Some(projected), aux: Some(aux), int_float_override, per_eval: None,
        obs_flows: Some(obs_flows), in_observation: true,
    };
    match likelihood {
        ResolvedLikelihood::NegBinomial { mean, dispersion, mean_flow, dispersion_flow, .. } => {
            if mean_flow.0.is_empty() && dispersion_flow.0.is_empty() { return out; }
            let m = eval_resolved(mean, &ctx);
            let k = eval_resolved(dispersion, &ctx);
            let (d_mu, d_k) = negbin_logpmf_grad(observed, m, k);
            accum_flow_grad(d_mu, mean_flow, &ctx, &mut out);
            accum_flow_grad(d_k, dispersion_flow, &ctx, &mut out);
        }
        ResolvedLikelihood::Normal { mean, sd, mean_flow, sd_flow, .. } => {
            if mean_flow.0.is_empty() && sd_flow.0.is_empty() { return out; }
            let m = eval_resolved(mean, &ctx);
            let s = eval_resolved(sd, &ctx);
            let var = normal_variance(s);
            let (d_mu, d_var) = discretized_normal_logpmf_grad(observed, m, var, DEFAULT_TOL);
            if d_mu != 0.0 || d_var != 0.0 {
                let d_sd = d_var * 2.0 * s;
                if d_mu != 0.0 {
                    accum_flow_grad(d_mu, mean_flow, &ctx, &mut out);
                }
                if d_sd != 0.0 {
                    accum_flow_grad(d_sd, sd_flow, &ctx, &mut out);
                }
            }
        }
        ResolvedLikelihood::Poisson { rate, rate_flow, .. } => {
            if rate_flow.0.is_empty() { return out; }
            let r = eval_resolved(rate, &ctx);
            accum_flow_grad(poisson_logpmf_grad(observed, r), rate_flow, &ctx, &mut out);
        }
        ResolvedLikelihood::Binomial { n, p, p_flow, .. } => {
            if p_flow.0.is_empty() || observed.is_nan() { return out; }
            let n_val = eval_resolved(n, &ctx);
            let p_val = eval_resolved(p, &ctx);
            if !is_trial_count(n_val) { return out; }
            let n_int = n_val.round().max(0.0) as u64;
            let k_obs = observed.round().max(0.0) as u64;
            if p_val > 0.0 && p_val < 1.0 && k_obs <= n_int {
                let d_p = k_obs as f64 / p_val - (n_int - k_obs) as f64 / (1.0 - p_val);
                accum_flow_grad(d_p, p_flow, &ctx, &mut out);
            }
        }
        ResolvedLikelihood::BetaBinomial { n, alpha, beta, alpha_flow, beta_flow, .. } => {
            if alpha_flow.0.is_empty() && beta_flow.0.is_empty() { return out; }
            let n_val = eval_resolved(n, &ctx);
            let alpha_val = eval_resolved(alpha, &ctx);
            let beta_val = eval_resolved(beta, &ctx);
            if !is_trial_count(n_val) { return out; }
            let n_round = n_val.round().max(0.0);
            let (d_alpha, d_beta) =
                beta_binomial_logpmf_grad(observed, n_round, alpha_val, beta_val);
            accum_flow_grad(d_alpha, alpha_flow, &ctx, &mut out);
            accum_flow_grad(d_beta, beta_flow, &ctx, &mut out);
        }
        ResolvedLikelihood::Beta { mean, concentration, mean_flow, concentration_flow, .. } => {
            if mean_flow.0.is_empty() && concentration_flow.0.is_empty() { return out; }
            let m = eval_resolved(mean, &ctx);
            let c = eval_resolved(concentration, &ctx);
            let (d_mean, d_conc) = beta_logpdf_grad(observed, m, c);
            accum_flow_grad(d_mean, mean_flow, &ctx, &mut out);
            accum_flow_grad(d_conc, concentration_flow, &ctx, &mut out);
        }
        ResolvedLikelihood::Bernoulli { p, p_flow, .. } => {
            if p_flow.0.is_empty() || observed.is_nan() { return out; }
            let p_val = eval_resolved(p, &ctx);
            if !is_probability(p_val) { return out; }
            if p_val > 0.0 && p_val < 1.0 {
                let d_log = if observed > 0.5 { 1.0 / p_val } else { -1.0 / (1.0 - p_val) };
                accum_flow_grad(d_log, p_flow, &ctx, &mut out);
            }
        }
        ResolvedLikelihood::ZeroInflatedNegBinomial {
            mean, dispersion, pi, mean_flow, dispersion_flow, pi_flow, ..
        } => {
            if mean_flow.0.is_empty() && dispersion_flow.0.is_empty() && pi_flow.0.is_empty() {
                return out;
            }
            let m = eval_resolved(mean, &ctx);
            let k = eval_resolved(dispersion, &ctx);
            let p = eval_resolved(pi, &ctx);
            let (d_mean, d_disp, d_pi) = zi_negbin_logpmf_grad(observed, m, k, p);
            accum_flow_grad(d_mean, mean_flow, &ctx, &mut out);
            accum_flow_grad(d_disp, dispersion_flow, &ctx, &mut out);
            accum_flow_grad(d_pi, pi_flow, &ctx, &mut out);
        }
    }
    out
}

// ── rmeasure: observation model sampler ─────────────────────────────────────

/// A compiled observation emitter: `(projected, obs_flows, t, counts, aux, rng) → y`, one
/// draw from `p(y | x_t, θ)`. Named so the sampler and its mean companion below
/// read as a pair.
pub type ObsSampleFn =
    Box<dyn Fn(f64, Option<&[f64]>, f64, &[i64], &[(String, f64)], &mut StatefulRng) -> f64>;

/// Why an observation draw has no defined distribution at one row: a
/// likelihood argument evaluated to `NaN` or outside the family's domain
/// (matching the `-inf` guards of [`eval_likelihood_resolved`]).
#[derive(Debug, Clone, PartialEq)]
pub struct SampleUndefined {
    pub arg: &'static str,
    pub value: f64,
}

impl std::fmt::Display for SampleUndefined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.value.is_nan() {
            write!(f, "likelihood argument `{}` is undefined (NaN)", self.arg)
        } else {
            write!(f, "likelihood argument `{}` = {} is outside its domain", self.arg, self.value)
        }
    }
}

/// The fallible sibling of [`ObsSampleFn`]: returns `Err(SampleUndefined)`
/// whenever the observation kernel has no defined distribution at the row,
/// instead of emitting `0.0` and bumping `eval_stats::obs_sample_nan`.
pub type ObsTrySampleFn =
    Box<dyn Fn(f64, Option<&[f64]>, f64, &[i64], &[(String, f64)], &mut StatefulRng) -> Result<f64, SampleUndefined>>;

/// The mean companion: `(projected, obs_flows, t, counts, aux) → E[y | x_t, θ]`. The same
/// arguments minus the RNG — the type is what proves it draws nothing.
pub type ObsMeanFn = Box<dyn Fn(f64, Option<&[f64]>, f64, &[i64], &[(String, f64)]) -> f64>;

/// Build an rmeasure closure for pfilter (fixed params).
/// Takes (projected, t, counts, aux, rng) → observation draw.
///
/// `t` is the observation time (threaded into likelihood arg
/// expressions so time-varying reporting / observation processes
/// evaluate at the right instant; a frozen 0.0 silently corrupts any
/// time-varying obs model). `counts` must be the integer-compartment
/// state (local-indexed) at the observation time. The sampler
/// evaluates likelihood argument expressions (e.g. `p = projected /
/// PopSum([S, I, R])`) against this state. Passing a zero-filled
/// slice silently corrupts state-dependent likelihoods — see
/// `docs/dev/incidents/2026-04-22-observation-sampler-scratch-state.md`.
///
/// Errors when a likelihood argument cannot be resolved, or reads a real
/// compartment ([`resolve_likelihood_from_model`]).
pub fn compile_obs_sample_pf(
    obs_model: &ObservationModel,
    compiled: Arc<CompiledModel>,
    params: &[f64],
) -> Result<ObsSampleFn, crate::error::SimError> {
    let resolved = resolve_likelihood_from_model(
        &obs_model.likelihood, &obs_model.projection, &compiled, &obs_model.name,
    )?;
    let params = params.to_vec();
    let real_s = RealState::new(compiled.real_local_to_global.len());
    let n_int  = compiled.int_local_to_global.len();

    Ok(Box::new(move |projected: f64, obs_flows: Option<&[f64]>, t: f64, counts: &[i64], aux: &[(String, f64)], rng: &mut StatefulRng| {
        assert_eq!(counts.len(), n_int,
            "compile_obs_sample_pf: counts length {} != expected {}", counts.len(), n_int);
        let int_s = IntState::from_vec(counts.to_vec());
        sample_obs_resolved_with_flows(&resolved, t, projected, obs_flows, aux, &params, &compiled, &int_s, &real_s, rng)
    }))
}

/// Build the fallible sibling of [`compile_obs_sample_pf`]: returns
/// `Err(SampleUndefined)` when a row's observation kernel is undefined (for
/// example `p = NaN` with `n > 0`), rather than substituting `0.0`. Used by
/// `simulate_dataset` so a failed draw stops before any file is written.
pub fn compile_obs_try_sample_pf(
    obs_model: &ObservationModel,
    compiled: Arc<CompiledModel>,
    params: &[f64],
) -> Result<ObsTrySampleFn, crate::error::SimError> {
    let resolved = resolve_likelihood_from_model(
        &obs_model.likelihood, &obs_model.projection, &compiled, &obs_model.name,
    )?;
    let params = params.to_vec();
    let real_s = RealState::new(compiled.real_local_to_global.len());
    let n_int = compiled.int_local_to_global.len();

    Ok(Box::new(move |projected: f64, obs_flows: Option<&[f64]>, t: f64, counts: &[i64], aux: &[(String, f64)], rng: &mut StatefulRng| {
        assert_eq!(counts.len(), n_int,
            "compile_obs_try_sample_pf: counts length {} != expected {}", counts.len(), n_int);
        let int_s = IntState::from_vec(counts.to_vec());
        try_sample_obs_resolved_with_flows(&resolved, t, projected, obs_flows, aux, &params, &compiled, &int_s, &real_s, rng)
    }))
}

/// Build the mean companion of [`compile_obs_sample_pf`] (fixed params).
/// Takes (projected, obs_flows, t, counts, aux) → `E[y | x_t, θ]`, the value the
/// observation distribution is centred on **before** observation noise.
pub fn compile_obs_mean_pf(
    obs_model: &ObservationModel,
    compiled: Arc<CompiledModel>,
    params: &[f64],
) -> Result<ObsMeanFn, crate::error::SimError> {
    let resolved = resolve_likelihood_from_model(
        &obs_model.likelihood, &obs_model.projection, &compiled, &obs_model.name,
    )?;
    let params = params.to_vec();
    let real_s = RealState::new(compiled.real_local_to_global.len());
    let n_int = compiled.int_local_to_global.len();

    Ok(Box::new(move |projected: f64, obs_flows: Option<&[f64]>, t: f64, counts: &[i64], aux: &[(String, f64)]| {
        assert_eq!(counts.len(), n_int,
            "compile_obs_mean_pf: counts length {} != expected {}", counts.len(), n_int);
        let int_s = IntState::from_vec(counts.to_vec());
        eval_obs_mean_resolved_with_flows(
            &resolved, t, projected, obs_flows, aux, &params, &compiled, &int_s, &real_s,
        )
    }))
}

/// The density companion of [`compile_obs_sample_pf`]: `(y, projected, obs_flows, t,
/// counts, aux) → log p(y | x_t, θ)`, the observation model's log density of
/// the value `y`, by the same likelihood the particle filter weights with.
/// Takes no RNG, so it consumes none.
pub type ObsLogLikFn = Box<dyn Fn(f64, f64, Option<&[f64]>, f64, &[i64], &[(String, f64)]) -> f64>;

/// Build the log-density companion of [`compile_obs_sample_pf`] (fixed
/// params), with the same arguments, resolution and state contract. A score
/// reads it at each free-forward draw's state to score an observed value.
pub fn compile_obs_loglik_pf(
    obs_model: &ObservationModel,
    compiled: Arc<CompiledModel>,
    params: &[f64],
) -> Result<ObsLogLikFn, crate::error::SimError> {
    let resolved = resolve_likelihood_from_model(
        &obs_model.likelihood, &obs_model.projection, &compiled, &obs_model.name,
    )?;
    let params = params.to_vec();
    let real_s = RealState::new(compiled.real_local_to_global.len());
    let n_int = compiled.int_local_to_global.len();

    Ok(Box::new(move |y: f64, projected: f64, obs_flows: Option<&[f64]>, t: f64, counts: &[i64], aux: &[(String, f64)]| {
        assert_eq!(counts.len(), n_int,
            "compile_obs_loglik_pf: counts length {} != expected {}", counts.len(), n_int);
        let int_s = IntState::from_vec(counts.to_vec());
        eval_likelihood_resolved_with_override(
            &resolved, t, projected, obs_flows, y, aux, &params, &compiled, &int_s, &real_s, None,
        )
    }))
}

/// True iff `v` is finite and strictly positive (false for `NaN`, `<= 0`, and `±inf`).
#[inline]
fn is_positive_finite(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

/// Draw `NegBinomial(mean, dispersion)` via the Gamma–Poisson mixture:
/// `g ~ Gamma(k, mean/k)`, `y ~ Poisson(g)`. Callers guarantee `mean > 0`,
/// `dispersion > 0`, and both non-NaN before calling.
///
/// When `mean/k` under- or overflows even though both are positive (e.g. the
/// smallest subnormal mean over k = 500, or k = inf), the Gamma mixing density
/// is degenerate and `Gamma::new` rejects the scale. The exact `k → ∞` limit is
/// `Poisson(mean)`, the same fallback `rng::neg_binomial` documents for its
/// degenerate-shape regime, counted the same way.
fn draw_neg_binomial(mean: f64, dispersion: f64, rng: &mut StatefulRng) -> f64 {
    let scale = mean / dispersion;
    if scale <= 0.0 || !scale.is_finite() {
        crate::eval_stats::inc_neg_binomial_pois();
        return rng.poisson(mean) as f64;
    }
    let g = Gamma::new(dispersion, scale)
        .expect("guarded: shape and scale are positive and finite")
        .sample(rng.inner_mut());
    rng.poisson(g) as f64
}

/// Draw one sample from the resolved observation model at observation time `t`,
/// returning `Err(SampleUndefined)` whenever a likelihood argument is `NaN` or
/// outside its domain (matching [`eval_likelihood_resolved`]).
///
/// For `Binomial` and `BetaBinomial`, zero trials (`n == 0`) returns `Ok(0.0)`
/// without reading the probability or shape parameters and without consuming
/// RNG, matching `binom_logpmf` and `beta_binomial_logpmf`.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub(crate) fn try_sample_obs_resolved(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    rng: &mut StatefulRng,
) -> Result<f64, SampleUndefined> {
    try_sample_obs_resolved_with_flows(
        likelihood, t, projected, None, aux, params, compiled, int_s, real_s, rng,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_sample_obs_resolved_with_flows(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: Option<&[f64]>,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    rng: &mut StatefulRng,
) -> Result<f64, SampleUndefined> {
    let ctx = |proj: f64| EvalCtx {
        model: compiled, int_s, real_s, params, t, dt: 0.0, projected: Some(proj),
        aux: Some(aux), int_float_override: None, per_eval: None, obs_flows, in_observation: true,
    };

    match likelihood {
        ResolvedLikelihood::NegBinomial { mean, dispersion, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let k = eval_resolved(dispersion, &ctx(projected));
            if m.is_nan() { return Err(SampleUndefined { arg: "mean", value: m }); }
            if k.is_nan() { return Err(SampleUndefined { arg: "dispersion", value: k }); }
            // In `negbin_logpmf`'s order: a non-positive mean is a point mass at
            // zero (a valid draw of 0) whatever the dispersion; past it, a
            // non-positive dispersion is out of the domain (`-inf`).
            if m <= 0.0 { return Ok(0.0); }
            if k <= 0.0 { return Err(SampleUndefined { arg: "dispersion", value: k }); }
            Ok(draw_neg_binomial(m, k, rng))
        }
        ResolvedLikelihood::Normal { mean, sd, .. } => {
            let m = eval_resolved(mean, &ctx(projected));
            let s = eval_resolved(sd, &ctx(projected));
            if !m.is_finite() { return Err(SampleUndefined { arg: "mean", value: m }); }
            let var = normal_variance(s);
            if !var.is_finite() || var < 0.0 {
                return Err(SampleUndefined { arg: "sd", value: s });
            }
            if var == 0.0 {
                // Degenerate point-mass limit at sd = 0 (#1459): deterministic
                // count max(0, round(mean)) with zero RNG consumed, using the
                // same half-away-from-zero rule as `discretized_normal_logpmf_tol`.
                return Ok(m.round().max(0.0));
            }
            let draw = Normal::new(m, s.max(1e-10)).unwrap().sample(rng.inner_mut());
            Ok(draw.round().max(0.0))
        }
        ResolvedLikelihood::Poisson { rate, .. } => {
            let r = eval_resolved(rate, &ctx(projected));
            if r.is_nan() { return Err(SampleUndefined { arg: "rate", value: r }); }
            Ok(rng.poisson(r) as f64)
        }
        ResolvedLikelihood::Binomial { n, p, .. } => {
            let n_val = eval_resolved(n, &ctx(projected));
            if !is_trial_count(n_val) || !n_val.is_finite() {
                return Err(SampleUndefined { arg: "n", value: n_val });
            }
            let n_int = n_val.round() as u64;
            // Zero trials: one possible outcome (k = 0 with probability 1)
            // whatever `p` is, matching `binom_logpmf`.
            if n_int == 0 { return Ok(0.0); }
            let p_val = eval_resolved(p, &ctx(projected));
            if !is_probability(p_val) {
                return Err(SampleUndefined { arg: "p", value: p_val });
            }
            Ok(rng.binomial(n_int, p_val) as f64)
        }
        ResolvedLikelihood::BetaBinomial { n, alpha, beta, .. } => {
            // Draw BetaBinomial(n, alpha, beta): p ~ Beta(alpha, beta),
            // then k ~ Binomial(n, p). Uses the inner RNG directly for
            // the Beta draw (Gamma(a,1)/(Gamma(a,1)+Gamma(b,1))).
            let n_val = eval_resolved(n, &ctx(projected));
            if !is_trial_count(n_val) || !n_val.is_finite() {
                return Err(SampleUndefined { arg: "n", value: n_val });
            }
            let n_int = n_val.round() as u64;
            // Zero trials: k = 0 with probability 1 whatever the shapes are,
            // matching `beta_binomial_logpmf`, without consuming RNG.
            if n_int == 0 { return Ok(0.0); }
            let alpha_raw = eval_resolved(alpha, &ctx(projected));
            let beta_raw = eval_resolved(beta, &ctx(projected));
            // Exact one-sided boundary point masses (`mean = 0` → k = 0,
            // `mean = 1` → k = n), consuming zero RNG, matching
            // `beta_binomial_logpmf` and `Binomial`.
            if alpha_raw == 0.0 && is_positive_finite(beta_raw) {
                return Ok(0.0);
            }
            if beta_raw == 0.0 && is_positive_finite(alpha_raw) {
                return Ok(n_int as f64);
            }
            if !is_positive_finite(alpha_raw) {
                return Err(SampleUndefined { arg: "alpha", value: alpha_raw });
            }
            if !is_positive_finite(beta_raw) {
                return Err(SampleUndefined { arg: "beta", value: beta_raw });
            }
            let alpha_val = alpha_raw.max(LOG_PROB_FLOOR);
            let beta_val  = beta_raw.max(LOG_PROB_FLOOR);
            use rand_distr::{Gamma, Distribution};
            let inner = rng.inner_mut();
            let a = Gamma::new(alpha_val, 1.0).map(|d| d.sample(inner)).unwrap_or(1.0);
            let b = Gamma::new(beta_val,  1.0).map(|d| d.sample(inner)).unwrap_or(1.0);
            let p = a / (a + b);
            Ok(rng.binomial(n_int, p.clamp(0.0, 1.0)) as f64)
        }
        ResolvedLikelihood::Beta { mean, concentration, .. } => {
            // Draw x ~ Beta(a, b), a = mean·φ, b = (1−mean)·φ, via the
            // Gamma(a,1)/(Gamma(a,1)+Gamma(b,1)) construction.
            let m = eval_resolved(mean, &ctx(projected));
            let c = eval_resolved(concentration, &ctx(projected));
            if m.is_nan() { return Err(SampleUndefined { arg: "mean", value: m }); }
            if !is_positive_finite(c) {
                return Err(SampleUndefined { arg: "concentration", value: c });
            }
            let (a, b) = (m * c, (1.0 - m) * c);
            if !is_positive_finite(a) || !is_positive_finite(b) {
                return Err(SampleUndefined { arg: "mean", value: m });
            }
            let a = a.max(LOG_PROB_FLOOR);
            let b = b.max(LOG_PROB_FLOOR);
            use rand_distr::{Distribution, Gamma};
            let inner = rng.inner_mut();
            let ga = Gamma::new(a, 1.0).map(|d| d.sample(inner)).unwrap_or(1.0);
            let gb = Gamma::new(b, 1.0).map(|d| d.sample(inner)).unwrap_or(1.0);
            Ok(ga / (ga + gb))
        }
        ResolvedLikelihood::Bernoulli { p, .. } => {
            let p_val = eval_resolved(p, &ctx(projected));
            if !is_probability(p_val) {
                return Err(SampleUndefined { arg: "p", value: p_val });
            }
            Ok(if rng.uniform() < p_val { 1.0 } else { 0.0 })
        }
        ResolvedLikelihood::ZeroInflatedNegBinomial { mean, dispersion, pi, .. } => {
            // With prob pi draw a structural zero; otherwise draw from the
            // NegBinomial base (Gamma-Poisson mixture, mirroring the NB arm).
            let pi_val = eval_resolved(pi, &ctx(projected));
            if !is_probability(pi_val) {
                return Err(SampleUndefined { arg: "pi", value: pi_val });
            }
            let m = eval_resolved(mean, &ctx(projected));
            let k = eval_resolved(dispersion, &ctx(projected));
            if m.is_nan() { return Err(SampleUndefined { arg: "mean", value: m }); }
            if k.is_nan() { return Err(SampleUndefined { arg: "dispersion", value: k }); }
            if m > 0.0 && k <= 0.0 {
                return Err(SampleUndefined { arg: "dispersion", value: k });
            }
            if rng.uniform() < pi_val { return Ok(0.0); }
            if m <= 0.0 { return Ok(0.0); }
            Ok(draw_neg_binomial(m, k, rng))
        }
    }
}

/// Draw one sample from the resolved observation model at observation
/// time `t`. Likelihood expressions referencing `time` (e.g. a reporting
/// ramp) are evaluated at `t`; a frozen 0.0 silently corrupts any
/// time-varying observation model.
///
/// When a likelihood argument is `NaN` or outside its domain (typically `0/0`
/// from a collapsed-compartment denominator in a degenerate prior draw), emits
/// `0.0` and increments `eval_stats::obs_sample_nan`. Callers that must stop
/// instead of substituting zero use [`try_sample_obs_resolved`] /
/// [`compile_obs_try_sample_pf`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_obs_resolved_with_flows(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: Option<&[f64]>,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
    rng: &mut StatefulRng,
) -> f64 {
    match try_sample_obs_resolved_with_flows(
        likelihood, t, projected, obs_flows, aux, params, compiled, int_s, real_s, rng,
    ) {
        Ok(v) => v,
        Err(_) => {
            crate::eval_stats::inc_obs_sample_nan();
            0.0
        }
    }
}

/// Compute E[y | projected, params] — the observation model mean, no sampling.
/// `t` is the observation time, threaded for time-varying likelihoods.
#[allow(dead_code)]
pub(crate) fn eval_obs_mean_resolved(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
) -> f64 {
    eval_obs_mean_resolved_with_flows(
        likelihood, t, projected, None, aux, params, compiled, int_s, real_s,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_obs_mean_resolved_with_flows(
    likelihood: &ResolvedLikelihood,
    t: f64,
    projected: f64,
    obs_flows: Option<&[f64]>,
    aux: &[(String, f64)],
    params: &[f64],
    compiled: &CompiledModel,
    int_s: &IntState,
    real_s: &RealState,
) -> f64 {
    let ctx = |proj: f64| EvalCtx {
        model: compiled, int_s, real_s, params, t, dt: 0.0, projected: Some(proj),
        aux: Some(aux), int_float_override: None, per_eval: None, obs_flows, in_observation: true,
    };

    match likelihood {
        ResolvedLikelihood::NegBinomial { mean, .. } => {
            eval_resolved(mean, &ctx(projected))
        }
        ResolvedLikelihood::Normal { mean, .. } => {
            eval_resolved(mean, &ctx(projected))
        }
        ResolvedLikelihood::Poisson { rate, .. } => {
            eval_resolved(rate, &ctx(projected))
        }
        ResolvedLikelihood::Binomial { n, p, .. } => {
            let n_val = eval_resolved(n, &ctx(projected));
            if n_val == 0.0 { return 0.0; }
            let p_val = eval_resolved(p, &ctx(projected));
            n_val * p_val
        }
        ResolvedLikelihood::BetaBinomial { n, alpha, beta, .. } => {
            // E[BetaBinomial(n, α, β)] = n · α / (α + β)
            let n_val = eval_resolved(n, &ctx(projected));
            if n_val == 0.0 { return 0.0; }
            let alpha_val = eval_resolved(alpha, &ctx(projected));
            let beta_val  = eval_resolved(beta,  &ctx(projected));
            let denom = (alpha_val + beta_val).max(LOG_PROB_FLOOR);
            n_val * (alpha_val / denom)
        }
        ResolvedLikelihood::Beta { mean, .. } => {
            // E[Beta(mean·φ, (1−mean)·φ)] = mean.
            eval_resolved(mean, &ctx(projected))
        }
        ResolvedLikelihood::Bernoulli { p, .. } => {
            eval_resolved(p, &ctx(projected))
        }
        ResolvedLikelihood::ZeroInflatedNegBinomial { mean, pi, .. } => {
            // E[Y] = (1 - pi)·E[NB] = (1 - pi)·mean.
            let m = eval_resolved(mean, &ctx(projected));
            let p = eval_resolved(pi, &ctx(projected)).clamp(0.0, 1.0);
            (1.0 - p) * m
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::obs_loglik::bernoulli_logpmf;
    use crate::resolved_expr::{ResolvedExpr, ResolvedDerivEntry};

    /// gh#925: a `p` outside `[0, 1]` is out of the domain and scores `-inf`.
    /// The density used to clamp it, so `p = 1.5` scored exactly as `p = 1`
    /// (log-probability 0, the supremum) and `p = -0.3` as `p = 0` — a
    /// mis-specified projection (a rate where a probability was meant, a
    /// missing `/ N`) fitted on a plausible likelihood. Rejecting it also
    /// keeps the older guarantee the clamp was there for: no out-of-range `p`
    /// can produce a positive log-probability
    /// (`docs/dev/reviews/2026-04-30-correctness.md` C1).
    #[test]
    fn bernoulli_logpmf_rejects_an_out_of_range_p_instead_of_clamping_it() {
        // Both endpoints are in the domain: the outcome each makes certain
        // scores exactly 0.
        assert_eq!(bernoulli_logpmf(1.0, 1.0), 0.0, "p = 1, observed = 1");
        assert_eq!(bernoulli_logpmf(0.0, 0.0), 0.0, "p = 0, observed = 0");
        // The smallest excursions a double can make count too: no tolerance.
        for p in [1.5, 1.0 + f64::EPSILON, -0.3, -f64::MIN_POSITIVE,
                  f64::INFINITY, f64::NEG_INFINITY] {
            for observed in [0.0, 1.0] {
                let log_p = bernoulli_logpmf(observed, p);
                assert_eq!(log_p, f64::NEG_INFINITY,
                    "p = {p}, observed = {observed} must score -inf, got {log_p}");
            }
        }
    }

    #[test]
    fn bernoulli_logpmf_in_range_unchanged() {
        // p=0.7, obs=1 → log(0.7) ≈ -0.357
        let log_p = bernoulli_logpmf(1.0, 0.7);
        assert!((log_p - 0.7_f64.ln()).abs() < 1e-12);
        // p=0.7, obs=0 → log(0.3) ≈ -1.204
        let log_p = bernoulli_logpmf(0.0, 0.7);
        assert!((log_p - 0.3_f64.ln()).abs() < 1e-12);
    }

    /// gh#874: a NaN argument must reject, not score `ln(LOG_PROB_FLOOR)`.
    ///
    /// Both observed values, because the two take different branches and only
    /// the guard is shared: `f64::clamp` propagates the NaN and `f64::max`
    /// then returns the non-NaN operand, so before the guard each branch
    /// returned a finite ≈ −690.8 — a plausible large penalty rather than the
    /// `-inf` every other family returns for a NaN.
    #[test]
    fn bernoulli_logpmf_rejects_a_nan_argument() {
        for &observed in &[0.0_f64, 1.0] {
            let log_p = bernoulli_logpmf(observed, f64::NAN);
            assert_eq!(log_p, f64::NEG_INFINITY,
                "NaN p with observed={} must score -inf, got {}", observed, log_p);
        }
        // A NaN observation is `false` for `> 0.5`, so without the guard it
        // took the `1 - p` branch and scored a perfectly ordinary log(1-p).
        let log_p = bernoulli_logpmf(f64::NAN, 0.7);
        assert_eq!(log_p, f64::NEG_INFINITY,
            "NaN observed must score -inf, got {}", log_p);
    }

    /// Any compiled model — the gradient test below evaluates constant
    /// argument expressions, so nothing is read out of it except the index
    /// map sizes. `seir_observations` is the Bernoulli fixture the
    /// finite-difference suite uses (`tests/gradient_check_obs.rs`).
    fn compiled_bernoulli_fixture() -> CompiledModel {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../ocaml/golden/seir_observations.ir.json");
        let contents = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let mut model: ir::Model =
            ir::from_str(&contents).unwrap_or_else(|e| panic!("parse the fixture: {e}"));
        let preset = model.presets.first().cloned();
        for p in &mut model.parameters {
            if p.value.resolved_value().is_none() {
                let v = preset.as_ref()
                    .and_then(|pr| pr.params.get(&p.name).copied())
                    .unwrap_or(1.0);
                p.value = p.value.with_value(v);
            }
        }
        CompiledModel::new(model).expect("the fixture must compile")
    }

    /// `∂ log L/∂θ` for a hand-built `Bernoulli(p)` with `∂p/∂θ = 1`, so the
    /// accumulated gradient is exactly `d(log L)/dp` and a guard that fires
    /// leaves it at zero.
    fn bernoulli_grad(p_expr: ResolvedExpr, observed: f64) -> f64 {
        let compiled = compiled_bernoulli_fixture();
        let likelihood = ResolvedLikelihood::Bernoulli {
            p: p_expr,
            p_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))],
            p_proj: None,
            p_flow: Default::default(),
        };
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];
        let mut grad = vec![0.0];
        eval_likelihood_resolved_grad(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled,
            &int_s, &real_s, &[0], &mut grad,
        );
        grad[0]
    }

    /// gh#874: the gradient arm must return the zero gradient of the value
    /// arm's `-inf`, as every `*_logpmf_grad` in `obs_loglik.rs` does.
    #[test]
    fn bernoulli_grad_is_zero_for_a_nan_argument() {
        // Non-vacuity control: in-domain, d(log p)/dp = 1/p = 2 at p = 0.5.
        let g = bernoulli_grad(ResolvedExpr::Const(0.5), 1.0);
        assert!((g - 2.0).abs() < 1e-12, "in-domain gradient must be 1/p = 2, got {}", g);

        // A NaN observation took the `-1/(1 - p)` branch and accumulated a
        // finite −2 while the value function scores -inf.
        let g = bernoulli_grad(ResolvedExpr::Const(0.5), f64::NAN);
        assert_eq!(g, 0.0, "NaN observed must accumulate nothing, got {}", g);

        // A NaN `p` already failed the `0 < p < 1` range test; pinned so the
        // two guards cannot drift apart.
        let g = bernoulli_grad(ResolvedExpr::Const(f64::NAN), 1.0);
        assert_eq!(g, 0.0, "NaN p must accumulate nothing, got {}", g);
    }

    // ── gh#651: a non-positive Normal sd is out of domain, not |sd| ──

    /// `(value, ∂/∂θ, ∂/∂projected, −∞ cause)` for `Normal(mean = 10, sd)` at
    /// `observed`, with `∂sd/∂θ = ∂sd/∂projected = 1` and a constant mean, so
    /// both gradient arms are exactly `d(log L)/d(sd)`.
    fn normal_arms(sd: f64, observed: f64) -> (f64, f64, f64, NegInfCause) {
        let compiled = compiled_bernoulli_fixture();
        let likelihood = ResolvedLikelihood::Normal {
            mean: ResolvedExpr::Const(10.0),
            mean_grad: vec![],
            mean_proj: None,
            mean_flow: Default::default(),
            sd: ResolvedExpr::Const(sd),
            sd_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))],
            sd_proj: Some(ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0))),
            sd_flow: Default::default(),
        };
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];
        let value = eval_likelihood_resolved(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s,
        );
        let mut grad = vec![0.0];
        eval_likelihood_resolved_grad(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled,
            &int_s, &real_s, &[0], &mut grad,
        );
        let d_proj = dlogp_dprojected(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s, None,
        );
        let cause = explain_likelihood_neg_inf(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s,
        );
        (value, grad[0], d_proj, cause)
    }

    /// gh#651 / #1459: negative, infinite, and NaN `sd` remain out of domain
    /// (`-inf`, zero gradients on both arms, classifier names `sd`), while
    /// `sd = 0.0` (and `-0.0`) is the in-domain point-mass limit of the
    /// discretized Normal (`0.0` on a hit, `ln(tol)` on a miss, `(0, 0)` grad).
    #[test]
    fn normal_rejects_a_negative_sd_instead_of_squaring_it() {
        // Non-vacuity control: sd = 3 scores a finite density with a nonzero
        // sd-gradient (observed 13 is one sd from the mean).
        let (v, d_theta, d_proj, _) = normal_arms(3.0, 13.0);
        assert!(v.is_finite(), "sd = 3 must score finitely, got {v}");
        assert!(d_theta != 0.0 && d_proj != 0.0,
            "sd = 3 must carry an sd-gradient, got {d_theta}, {d_proj}");

        for sd in [-3.0, f64::INFINITY, f64::NEG_INFINITY] {
            let (v, d_theta, d_proj, cause) = normal_arms(sd, 13.0);
            assert_eq!(v, f64::NEG_INFINITY, "sd = {sd} must score -inf, got {v}");
            assert_eq!((d_theta, d_proj), (0.0, 0.0),
                "sd = {sd} must carry the zero gradient of -inf, got {d_theta}, {d_proj}");
            assert!(matches!(cause, NegInfCause::ArgumentOutOfDomain { ref arg, .. } if arg == "sd"),
                "sd = {sd} must be classified as sd out of domain, got {cause:?}");
        }
        // sd = 0.0 and -0.0: in-domain point mass at mean = 10; y = 13 misses -> ln(tol),
        // y = 10 hits -> 0.0; both carry zero gradients.
        for sd in [0.0, -0.0] {
            let (v_miss, d_theta, d_proj, _) = normal_arms(sd, 13.0);
            assert_eq!(v_miss, DEFAULT_TOL.ln(), "sd = {sd} miss must score ln(tol), got {v_miss}");
            assert_eq!((d_theta, d_proj), (0.0, 0.0), "sd = {sd} must carry zero gradients");
            let (v_hit, d_theta_h, d_proj_h, _) = normal_arms(sd, 10.0);
            assert_eq!(v_hit, 0.0, "sd = {sd} hit must score 0.0, got {v_hit}");
            assert_eq!((d_theta_h, d_proj_h), (0.0, 0.0), "sd = {sd} hit must carry zero gradients");
        }
        let (v, _, _, cause) = normal_arms(f64::NAN, 13.0);
        assert_eq!(v, f64::NEG_INFINITY, "a NaN sd must score -inf, got {v}");
        assert!(matches!(cause, NegInfCause::ArgumentNaN { ref arg } if arg == "sd"), "{cause:?}");
    }

    /// #1459: `normal(mean, sd = 0)` sampling returns `max(0, round(mean))`
    /// with zero RNG consumed (matching `discretized_normal_logpmf_tol` at
    /// every finite mean including half-integers), refuses invalid `sd` and
    /// non-finite `mean`, and all three gradient paths in `obs_model.rs`
    /// return finite `0.0` at `sd = 0` even when `∂sd/∂θ`, `∂sd/∂projected`,
    /// or `∂sd/∂flow` evaluates to `+∞` (e.g. `d/dx sqrt(x)` at `x = 0`).
    #[test]
    fn normal_zero_sd_point_mass_sampling_scoring_and_zero_grad() {
        let compiled = compiled_bernoulli_fixture();
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];

        let mk_normal = |m: f64, s: f64| ResolvedLikelihood::Normal {
            mean: ResolvedExpr::Const(m),
            mean_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))],
            mean_proj: Some(ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0))),
            mean_flow: ResolvedFlowGradMap(vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))]),
            sd: ResolvedExpr::Const(s),
            // Infinite sd-derivatives simulate `d/dx sqrt(x)` at `x = 0`.
            sd_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(f64::INFINITY)))],
            sd_proj: Some(ResolvedDerivEntry::Grad(ResolvedExpr::Const(f64::INFINITY))),
            sd_flow: ResolvedFlowGradMap(vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(f64::INFINITY)))]),
        };

        for &(mean, expected) in &[
            (0.0, 0.0),
            (-3.4, 0.0),
            (0.5, 1.0),
            (2.5, 3.0),
            (5.2, 5.0),
            (5.8, 6.0),
        ] {
            let lik = mk_normal(mean, 0.0);
            let mut rng = StatefulRng::new(123);
            let mut fresh = StatefulRng::new(123);
            let draw = try_sample_obs_resolved(
                &lik, 0.0, 0.0, &[], &params, &compiled, &int_s, &real_s, &mut rng,
            );
            assert_eq!(draw, Ok(expected), "mean={mean}, sd=0 must draw {expected}");
            assert_eq!(rng.uniform(), fresh.uniform(), "mean={mean}, sd=0 must consume no RNG");

            // Scoring agrees with the deterministic draw.
            assert_eq!(
                eval_likelihood_resolved(&lik, 0.0, 0.0, expected, &[], &params, &compiled, &int_s, &real_s),
                0.0,
                "mean={mean}, y={expected} hit must score 0.0"
            );
            assert_eq!(
                eval_likelihood_resolved(&lik, 0.0, 0.0, expected + 1.0, &[], &params, &compiled, &int_s, &real_s),
                DEFAULT_TOL.ln(),
                "mean={mean}, miss must score ln(tol)"
            );

            // All three gradient paths return finite 0.0 (no `0.0 * inf = NaN`).
            let mut grad = vec![0.0];
            eval_likelihood_resolved_grad_with_override(
                &lik, 0.0, 0.0, Some(&[0.0]), expected, &[], &params, &compiled, &int_s, &real_s, None, &[0], &mut grad,
            );
            assert_eq!(grad[0], 0.0, "param grad at sd=0 must be 0.0, not NaN");
            let d_proj = dlogp_dprojected_with_flows(
                &lik, 0.0, 0.0, Some(&[0.0]), expected, &[], &params, &compiled, &int_s, &real_s, None,
            );
            assert_eq!(d_proj, 0.0, "proj grad at sd=0 must be 0.0, not NaN");
            let d_flows = dlogp_dobs_flow(
                &lik, 0.0, 0.0, &[0.0], expected, &[], &params, &compiled, &int_s, &real_s, None,
            );
            assert_eq!(d_flows, vec![0.0], "flow grad at sd=0 must be 0.0, not NaN");
        }

        // Refusals: negative/NaN/inf sd and NaN/inf mean.
        let mut rng = StatefulRng::new(7);
        for bad_sd in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = try_sample_obs_resolved(
                &mk_normal(5.0, bad_sd), 0.0, 0.0, &[], &params, &compiled, &int_s, &real_s, &mut rng,
            ).unwrap_err();
            assert_eq!(err.arg, "sd", "bad_sd={bad_sd}");
        }
        for bad_mean in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = try_sample_obs_resolved(
                &mk_normal(bad_mean, 0.0), 0.0, 0.0, &[], &params, &compiled, &int_s, &real_s, &mut rng,
            ).unwrap_err();
            assert_eq!(err.arg, "mean", "bad_mean={bad_mean}");
        }
    }

    // ── gh#925: a probability outside [0, 1] is out of domain, not clamped ──

    /// `(value, ∂/∂θ, ∂/∂projected, −∞ cause)` for `likelihood` at `observed`,
    /// through the four dispatch functions a fit calls.
    fn likelihood_arms(
        likelihood: &ResolvedLikelihood, observed: f64,
    ) -> (f64, f64, f64, NegInfCause) {
        let compiled = compiled_bernoulli_fixture();
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];
        let value = eval_likelihood_resolved(
            likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s,
        );
        let mut grad = vec![0.0];
        eval_likelihood_resolved_grad(
            likelihood, 0.0, 0.0, observed, &[], &params, &compiled,
            &int_s, &real_s, &[0], &mut grad,
        );
        let d_proj = dlogp_dprojected(
            likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s, None,
        );
        let cause = explain_likelihood_neg_inf(
            likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s,
        );
        (value, grad[0], d_proj, cause)
    }

    /// `Bernoulli(p)` with `∂p/∂θ = ∂p/∂projected = 1`.
    fn bernoulli_likelihood(p: f64) -> ResolvedLikelihood {
        ResolvedLikelihood::Bernoulli {
            p: ResolvedExpr::Const(p),
            p_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))],
            p_proj: Some(ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0))),
            p_flow: Default::default(),
        }
    }

    /// gh#925: all four arms agree that an out-of-range `p` is impossible —
    /// `-inf`, the zero gradient of `-inf` on both gradient arms, and the
    /// classifier names `p` as out of domain (it reported `Unclassified`, the
    /// clamp having left the family no finite-`p` route to `-inf`).
    #[test]
    fn bernoulli_arms_reject_an_out_of_range_p() {
        // Non-vacuity control: p = 0.5 scores ln 0.5 with d/dp = 1/p = 2.
        let (v, d_theta, d_proj, _) = likelihood_arms(&bernoulli_likelihood(0.5), 1.0);
        assert!((v - 0.5_f64.ln()).abs() < 1e-12, "p = 0.5 must score ln 0.5, got {v}");
        assert!((d_theta - 2.0).abs() < 1e-12 && (d_proj - 2.0).abs() < 1e-12,
            "p = 0.5 must carry d/dp = 2, got {d_theta}, {d_proj}");

        for p in [1.3, 1.0 + f64::EPSILON, -0.3, -f64::MIN_POSITIVE] {
            for observed in [0.0, 1.0] {
                let (v, d_theta, d_proj, cause) =
                    likelihood_arms(&bernoulli_likelihood(p), observed);
                assert_eq!(v, f64::NEG_INFINITY,
                    "p = {p}, observed = {observed} must score -inf, got {v}");
                assert_eq!((d_theta, d_proj), (0.0, 0.0),
                    "p = {p}, observed = {observed} must carry the zero gradient, \
                     got {d_theta}, {d_proj}");
                assert!(matches!(cause,
                        NegInfCause::ArgumentOutOfDomain { ref arg, value }
                        if arg == "p" && value == p),
                    "p = {p} must be classified as p out of domain, got {cause:?}");
            }
        }
    }

    /// `ZeroInflatedNegBinomial(mean = 5, r = 2, pi)` with
    /// `∂pi/∂θ = ∂pi/∂projected = 1` and constant `mean`, `r`, so both
    /// gradient arms are exactly `d(log L)/d(pi)`.
    fn zinb_likelihood(pi: f64) -> ResolvedLikelihood {
        ResolvedLikelihood::ZeroInflatedNegBinomial {
            mean: ResolvedExpr::Const(5.0),
            mean_grad: vec![],
            mean_proj: None,
            mean_flow: Default::default(),
            dispersion: ResolvedExpr::Const(2.0),
            dispersion_grad: vec![],
            dispersion_proj: None,
            dispersion_flow: Default::default(),
            pi: ResolvedExpr::Const(pi),
            pi_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))],
            pi_proj: Some(ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0))),
            pi_flow: Default::default(),
        }
    }

    /// gh#925: the zero-inflated NegBinomial clamped `pi` into `[0, 1]`, so
    /// `pi = 1.3` scored an observed zero exactly as `pi = 1` (log-probability
    /// 0) and `pi = -0.3` scored as the plain NegBinomial; the gradient arms
    /// then differentiated at the clamped value, handing a nonzero `d/d(pi)`
    /// to the sampler at a point that is not a distribution. All four arms
    /// must reject it, the classifier naming `pi` whatever the observation.
    #[test]
    fn zinb_arms_reject_an_out_of_range_pi() {
        // Non-vacuity control: pi = 0.3 at an observed zero scores finitely
        // with a nonzero pi-gradient, and both endpoints are in the domain.
        let (v, d_theta, d_proj, _) = likelihood_arms(&zinb_likelihood(0.3), 0.0);
        assert!(v.is_finite() && d_theta != 0.0 && d_proj != 0.0,
            "pi = 0.3 must score finitely with a pi-gradient, got {v}, {d_theta}, {d_proj}");
        assert_eq!(likelihood_arms(&zinb_likelihood(1.0), 0.0).0, 0.0,
            "pi = 1 puts all mass at zero: an observed zero scores exactly 0");
        assert!(likelihood_arms(&zinb_likelihood(0.0), 3.0).0.is_finite(),
            "pi = 0 is the plain NegBinomial");

        for pi in [1.3, 1.0 + f64::EPSILON, -0.3, -f64::MIN_POSITIVE] {
            for observed in [0.0, 3.0] {
                let (v, d_theta, d_proj, cause) =
                    likelihood_arms(&zinb_likelihood(pi), observed);
                assert_eq!(v, f64::NEG_INFINITY,
                    "pi = {pi}, observed = {observed} must score -inf, got {v}");
                assert_eq!((d_theta, d_proj), (0.0, 0.0),
                    "pi = {pi}, observed = {observed} must carry the zero gradient, \
                     got {d_theta}, {d_proj}");
                assert!(matches!(cause,
                        NegInfCause::ArgumentOutOfDomain { ref arg, value }
                        if arg == "pi" && value == pi),
                    "pi = {pi}, observed = {observed} must be classified as pi out of \
                     domain, got {cause:?}");
            }
        }
    }

    /// gh#925 sibling: the Binomial observation family treated `p >= 1` as
    /// `p = 1` and `p <= 0` as `p = 0` (`binom_logpmf`'s endpoint branches),
    /// so `p = 1.3` with `k = n` scored log-probability 0 and `p = -0.3` with
    /// `k = 0` likewise; with any other count it was `-inf` but classified as
    /// the *observation* being outside the support. An out-of-range `p` is
    /// the model's argument out of its domain: `-inf` whatever the count, the
    /// zero gradient, and the classifier names `p`.
    #[test]
    fn binomial_arms_reject_an_out_of_range_p() {
        // Controls: the in-domain endpoints keep their limiting values, and a
        // zero-trials row scores exactly 0 whatever `p` is (gh#812) — the
        // domain check sits after that row, as the NaN check does.
        assert_eq!(likelihood_arms(&binomial_likelihood(10.0, 1.0), 10.0).0, 0.0);
        assert_eq!(likelihood_arms(&binomial_likelihood(10.0, 0.0), 0.0).0, 0.0);
        assert_eq!(likelihood_arms(&binomial_likelihood(0.0, 1.3), 0.0).0, 0.0,
            "n = 0 has one possible outcome and scores exactly 0");

        for p in [1.3, 1.0 + f64::EPSILON, -0.3, -f64::MIN_POSITIVE] {
            for observed in [10.0, 3.0, 0.0] {
                let (v, d_theta, d_proj, cause) =
                    likelihood_arms(&binomial_likelihood(10.0, p), observed);
                assert_eq!(v, f64::NEG_INFINITY,
                    "p = {p}, observed = {observed} must score -inf, got {v}");
                assert_eq!((d_theta, d_proj), (0.0, 0.0),
                    "p = {p}, observed = {observed} must carry the zero gradient, \
                     got {d_theta}, {d_proj}");
                assert!(matches!(cause,
                        NegInfCause::ArgumentOutOfDomain { ref arg, value }
                        if arg == "p" && value == p),
                    "p = {p}, observed = {observed} must be classified as p out of \
                     domain, got {cause:?}");
            }
        }
    }

    // ── gh#877: a NaN observation under a Binomial is not an observed zero ──

    /// A `Binomial(n, p)` with constant arguments and `∂p/∂θ = ∂p/∂projected
    /// = 1`, so the accumulated gradient is exactly `d(log L)/dp` on both
    /// arms and a guard that fires leaves it at zero.
    fn binomial_likelihood(n: f64, p: f64) -> ResolvedLikelihood {
        ResolvedLikelihood::Binomial {
            n: ResolvedExpr::Const(n),
            p: ResolvedExpr::Const(p),
            p_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))],
            p_proj: Some(ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0))),
            p_flow: Default::default(),
        }
    }

    /// `(value, ∂/∂θ, ∂/∂projected)` for that likelihood at one observation —
    /// the three arms gh#877 names, evaluated on the same inputs.
    fn binomial_arms(n: f64, p: f64, observed: f64) -> (f64, f64, f64) {
        let compiled = compiled_bernoulli_fixture();
        let likelihood = binomial_likelihood(n, p);
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];
        let value = eval_likelihood_resolved(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s,
        );
        let mut grad = vec![0.0];
        eval_likelihood_resolved_grad(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled,
            &int_s, &real_s, &[0], &mut grad,
        );
        let d_proj = dlogp_dprojected(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s, None,
        );
        (value, grad[0], d_proj)
    }

    /// gh#877, value arm: `NaN.round()` is NaN, `NaN.max(0.0)` is `0.0` and
    /// `0.0 as u64` is `0`, so a NaN observation was scored as an observed
    /// zero — `log C(10,0) + 10·log(0.5)`, a perfectly ordinary density for a
    /// datum that is not there. "A hole is not a zero" is the distinction the
    /// data spec is explicit about, and every other family in this module
    /// returns `-inf` for the same input.
    #[test]
    fn binomial_rejects_a_nan_observation_instead_of_scoring_it_as_zero() {
        // Non-vacuity control: an observed zero is a real observation and
        // still scores what it always scored.
        let (v, _, _) = binomial_arms(10.0, 0.5, 0.0);
        assert!((v - 10.0 * 0.5_f64.ln()).abs() < 1e-12,
            "an observed zero out of ten must score 10·log(0.5), got {v}");

        let (v, _, _) = binomial_arms(10.0, 0.5, f64::NAN);
        assert_eq!(v, f64::NEG_INFINITY,
            "a NaN observation must score -inf, not the zero-count density: got {v}");
    }

    /// gh#877, both gradient arms: the zero gradient of the value arm's
    /// `-inf`, as every `*_logpmf_grad` in `obs_loglik.rs` returns. Before the
    /// guard the NaN became `k = 0` and each arm accumulated a finite
    /// `-n/(1 - p)`.
    #[test]
    fn binomial_gradients_are_zero_for_a_nan_observation() {
        // Non-vacuity control: at k = 3, n = 10, p = 0.5,
        // d(log L)/dp = k/p - (n-k)/(1-p) = 6 - 14 = -8, on both arms.
        let (_, d_theta, d_proj) = binomial_arms(10.0, 0.5, 3.0);
        assert!((d_theta + 8.0).abs() < 1e-12, "in-domain ∂/∂θ must be -8, got {d_theta}");
        assert!((d_proj + 8.0).abs() < 1e-12, "in-domain ∂/∂projected must be -8, got {d_proj}");

        let (_, d_theta, d_proj) = binomial_arms(10.0, 0.5, f64::NAN);
        assert_eq!(d_theta, 0.0, "NaN observed must accumulate nothing in ∂/∂θ, got {d_theta}");
        assert_eq!(d_proj, 0.0, "NaN observed must contribute nothing to ∂/∂projected, got {d_proj}");
    }

    /// The collapse report already had the arm: `explain_likelihood_neg_inf`
    /// returns `ObservationNotFinite` for a NaN observation before it reaches
    /// any family. It was unreachable for a Binomial because the value
    /// function never returned `-inf` there; this pins that the two now agree.
    #[test]
    fn a_nan_binomial_observation_is_explained_as_a_non_finite_observation() {
        let compiled = compiled_bernoulli_fixture();
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];
        let cause = explain_likelihood_neg_inf(
            &binomial_likelihood(10.0, 0.5), 0.0, 0.0, f64::NAN, &[], &params,
            &compiled, &int_s, &real_s,
        );
        assert!(matches!(cause, NegInfCause::ObservationNotFinite),
            "the report must name the observation, got {cause:?}");
    }

    /// A trial count of `-5` or NaN was read as zero trials: both round and
    /// clamp to `0`, and zero trials against `k = 0` scores exactly 0. A
    /// negative or NaN `n` is outside the family's domain, so it scores `-inf`
    /// on the value arm, contributes nothing on the gradient arms, and is
    /// named as the `n` argument by the collapse report.
    #[test]
    fn binomial_refuses_a_negative_or_nan_trial_count_instead_of_scoring_zero_trials() {
        // Non-vacuity control: zero trials against zero successes is a real
        // observation that scores exactly 0.
        let (v, _, _) = binomial_arms(0.0, 0.5, 0.0);
        assert_eq!(v, 0.0, "zero trials, zero successes scores 0, got {v}");

        for n in [-5.0, -0.25, f64::NAN] {
            let (v, d_theta, d_proj) = binomial_arms(n, 0.5, 0.0);
            assert_eq!(v, f64::NEG_INFINITY, "n = {n} must score -inf, got {v}");
            assert_eq!(d_theta, 0.0, "n = {n}: no ∂/∂θ from a rejected term, got {d_theta}");
            assert_eq!(d_proj, 0.0, "n = {n}: no ∂/∂projected from a rejected term, got {d_proj}");
        }

        let compiled = compiled_bernoulli_fixture();
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];
        let cause = explain_likelihood_neg_inf(
            &binomial_likelihood(-5.0, 0.5), 0.0, 0.0, 0.0, &[], &params,
            &compiled, &int_s, &real_s,
        );
        assert!(
            matches!(&cause, NegInfCause::ArgumentOutOfDomain { arg, .. } if arg == "n"),
            "the report must name the trial count, got {cause:?}"
        );
    }

    /// The count above its trials is `-inf` on the value arm and is named
    /// `CountExceedsTrials` by the report: a trajectory whose `n` is too small
    /// cannot produce the count.
    #[test]
    fn binomial_count_above_a_runtime_trial_count_scores_neg_inf_and_is_named() {
        let (v, _, _) = binomial_arms(10.0, 0.5, 11.0);
        assert_eq!(v, f64::NEG_INFINITY, "k = 11 > n = 10 must score -inf, got {v}");
        let compiled = compiled_bernoulli_fixture();
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];
        let cause = explain_likelihood_neg_inf(
            &binomial_likelihood(10.0, 0.5), 0.0, 0.0, 11.0, &[], &params,
            &compiled, &int_s, &real_s,
        );
        assert!(matches!(cause, NegInfCause::CountExceedsTrials), "got {cause:?}");
    }

    // ── gh#893: the same hole in BetaBinomial's value arm ──

    /// A `BetaBinomial(n, α, β)` with constant arguments and
    /// `∂α/∂θ = ∂β/∂θ = ∂α/∂projected = ∂β/∂projected = 1`, so an unguarded
    /// gradient arm would accumulate `d(log L)/dα + d(log L)/dβ` and a guard
    /// that fires leaves it at zero.
    fn beta_binomial_likelihood(n: f64, alpha: f64, beta: f64) -> ResolvedLikelihood {
        ResolvedLikelihood::BetaBinomial {
            n: ResolvedExpr::Const(n),
            alpha: ResolvedExpr::Const(alpha),
            alpha_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))],
            alpha_proj: Some(ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0))),
            alpha_flow: Default::default(),
            beta: ResolvedExpr::Const(beta),
            beta_grad: vec![(0, ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0)))],
            beta_proj: Some(ResolvedDerivEntry::Grad(ResolvedExpr::Const(1.0))),
            beta_flow: Default::default(),
        }
    }

    /// `(value, ∂/∂θ, ∂/∂projected)` for that likelihood at one observation.
    fn beta_binomial_arms(n: f64, alpha: f64, beta: f64, observed: f64) -> (f64, f64, f64) {
        let compiled = compiled_bernoulli_fixture();
        let likelihood = beta_binomial_likelihood(n, alpha, beta);
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];
        let value = eval_likelihood_resolved(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s,
        );
        let mut grad = vec![0.0];
        eval_likelihood_resolved_grad(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled,
            &int_s, &real_s, &[0], &mut grad,
        );
        let d_proj = dlogp_dprojected(
            &likelihood, 0.0, 0.0, observed, &[], &params, &compiled, &int_s, &real_s, None,
        );
        (value, grad[0], d_proj)
    }

    /// gh#893, the same class as gh#874 (Bernoulli) and gh#877 (Binomial):
    /// `NaN.round()` is NaN, `NaN.max(0.0)` is `0.0` and `0.0 as u64` is `0`,
    /// so a NaN observation was scored as an observed zero — an ordinary
    /// density for a datum that is not there. A hole is not a zero.
    ///
    /// Only the value side was exposed: `beta_binomial_logpmf_grad` already
    /// guards `k.is_nan()`, so the two arms *disagreed* about the same
    /// observation. Both halves are asserted here, so the fix is pinned as an
    /// agreement between them rather than as one arm's behaviour.
    #[test]
    fn beta_binomial_rejects_a_nan_observation_instead_of_scoring_it_as_zero() {
        // Non-vacuity control: an observed zero is a real observation and
        // still scores the finite density it always scored.
        let (v, _, _) = beta_binomial_arms(10.0, 2.0, 3.0, 0.0);
        assert!(v.is_finite() && v < 0.0,
            "an observed zero out of ten must score an ordinary density, got {v}");

        let (v, d_theta, d_proj) = beta_binomial_arms(10.0, 2.0, 3.0, f64::NAN);
        assert_eq!(v, f64::NEG_INFINITY,
            "a NaN observation must score -inf, not the zero-count density: got {v}");
        assert_eq!(d_theta, 0.0,
            "and the gradient arm, which already guarded it, must agree: {d_theta}");
        assert_eq!(d_proj, 0.0,
            "as must the projection arm: {d_proj}");

        // Non-vacuity for the gradients: at an in-domain k they are not zero,
        // so the zeros above are the guard firing and not an inert fixture.
        let (_, d_theta, d_proj) = beta_binomial_arms(10.0, 2.0, 3.0, 3.0);
        assert!(d_theta != 0.0 && d_proj != 0.0,
            "an in-domain observation must move both gradient arms: \
             {d_theta}, {d_proj}");
    }

    // ── Proposal 2026-12-23: zero-trial shortcut, undefined draws, and Test 7 ──

    /// Zero trials (`n == 0`) returns `Ok(0.0)` without reading `p` / `alpha` /
    /// `beta` and without consuming RNG, matching `binom_logpmf` and
    /// `beta_binomial_logpmf`. Negative or NaN `n`, or NaN / out-of-domain `p`
    /// / `alpha` / `beta` when `n > 0`, returns `Err(SampleUndefined)`.
    #[test]
    fn try_sample_zero_trials_skips_probability_and_rejects_undefined_args() {
        let compiled = compiled_bernoulli_fixture();
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];

        // Binomial(n = 0, p = NaN): Ok(0.0), zero RNG consumed.
        let mut rng = StatefulRng::new(42);
        let mut fresh = StatefulRng::new(42);
        let got = try_sample_obs_resolved(
            &binomial_likelihood(0.0, f64::NAN), 0.0, 0.0, &[], &params,
            &compiled, &int_s, &real_s, &mut rng,
        );
        assert_eq!(got, Ok(0.0));
        assert_eq!(rng.uniform(), fresh.uniform(), "n = 0 Binomial consumes no RNG");

        // BetaBinomial(n = 0, alpha = NaN, beta = NaN): Ok(0.0), zero RNG consumed.
        let mut rng = StatefulRng::new(42);
        let mut fresh = StatefulRng::new(42);
        let got = try_sample_obs_resolved(
            &beta_binomial_likelihood(0.0, f64::NAN, f64::NAN), 0.0, 0.0, &[], &params,
            &compiled, &int_s, &real_s, &mut rng,
        );
        assert_eq!(got, Ok(0.0));
        assert_eq!(rng.uniform(), fresh.uniform(), "n = 0 BetaBinomial consumes no RNG");

        // Positive n with NaN / out-of-domain probability or shape: Err.
        let err = try_sample_obs_resolved(
            &binomial_likelihood(10.0, f64::NAN), 0.0, 0.0, &[], &params,
            &compiled, &int_s, &real_s, &mut rng,
        ).unwrap_err();
        assert_eq!(err.arg, "p");
        assert!(err.value.is_nan());

        let err = try_sample_obs_resolved(
            &beta_binomial_likelihood(10.0, f64::NAN, 1.0), 0.0, 0.0, &[], &params,
            &compiled, &int_s, &real_s, &mut rng,
        ).unwrap_err();
        assert_eq!(err.arg, "alpha");

        // One-sided boundary point masses (`mean = 0` → 0, `mean = 1` → n)
        // succeed without consuming RNG (gh#1456).
        let mut rng_b0 = StatefulRng::new(99);
        let mut fresh_b0 = StatefulRng::new(99);
        assert_eq!(
            try_sample_obs_resolved(
                &beta_binomial_likelihood(10.0, 0.0, 3.0), 0.0, 0.0, &[], &params,
                &compiled, &int_s, &real_s, &mut rng_b0,
            ),
            Ok(0.0)
        );
        assert_eq!(rng_b0.uniform(), fresh_b0.uniform(), "alpha = 0, beta > 0 consumes no RNG");

        let mut rng_b1 = StatefulRng::new(99);
        let mut fresh_b1 = StatefulRng::new(99);
        assert_eq!(
            try_sample_obs_resolved(
                &beta_binomial_likelihood(10.0, 3.0, 0.0), 0.0, 1.0, &[], &params,
                &compiled, &int_s, &real_s, &mut rng_b1,
            ),
            Ok(10.0)
        );
        assert_eq!(rng_b1.uniform(), fresh_b1.uniform(), "alpha > 0, beta = 0 consumes no RNG");

        // Both shapes zero (`concentration = 0`), negative, or infinite stay rejected.
        for (a, b, expected_arg) in [
            (0.0, 0.0, "alpha"),
            (-1.0, 3.0, "alpha"),
            (3.0, -1.0, "beta"),
            (f64::INFINITY, 3.0, "alpha"),
            (3.0, f64::INFINITY, "beta"),
        ] {
            let err = try_sample_obs_resolved(
                &beta_binomial_likelihood(10.0, a, b), 0.0, 0.0, &[], &params,
                &compiled, &int_s, &real_s, &mut rng,
            ).unwrap_err();
            assert_eq!(err.arg, expected_arg, "beta_binomial({a}, {b})");
        }

        // `explain_likelihood_neg_inf` classifies impossible boundary counts as
        // `ObservedOutsideSupport` (genuine zero weight), while `(0, 0)` and
        // negative/infinite shapes remain `ArgumentOutOfDomain`.
        assert_eq!(
            explain_likelihood_neg_inf(
                &beta_binomial_likelihood(10.0, 0.0, 3.0), 0.0, 0.0, 1.0, &[], &params,
                &compiled, &int_s, &real_s,
            ),
            NegInfCause::ObservedOutsideSupport { observed: 1.0 }
        );
        assert_eq!(
            explain_likelihood_neg_inf(
                &beta_binomial_likelihood(10.0, 3.0, 0.0), 0.0, 1.0, 9.0, &[], &params,
                &compiled, &int_s, &real_s,
            ),
            NegInfCause::ObservedOutsideSupport { observed: 9.0 }
        );
        assert!(matches!(
            explain_likelihood_neg_inf(
                &beta_binomial_likelihood(10.0, 0.0, 0.0), 0.0, 0.0, 0.0, &[], &params,
                &compiled, &int_s, &real_s,
            ),
            NegInfCause::ArgumentOutOfDomain { ref arg, .. } if arg == "alpha"
        ));
        // `eval_obs_mean_resolved` returns exact 0 / n at boundaries and 0 at n = 0 even with NaN shapes.
        assert_eq!(
            eval_obs_mean_resolved(
                &beta_binomial_likelihood(10.0, 0.0, 3.0), 0.0, 0.0, &[], &params,
                &compiled, &int_s, &real_s,
            ),
            0.0
        );
        assert_eq!(
            eval_obs_mean_resolved(
                &beta_binomial_likelihood(10.0, 3.0, 0.0), 0.0, 1.0, &[], &params,
                &compiled, &int_s, &real_s,
            ),
            10.0
        );
        assert_eq!(
            eval_obs_mean_resolved(
                &beta_binomial_likelihood(0.0, f64::NAN, f64::NAN), 0.0, f64::NAN, &[], &params,
                &compiled, &int_s, &real_s,
            ),
            0.0
        );

        // Negative or NaN n is rejected even if probability is valid.
        for bad_n in [-1.0, f64::NAN] {
            let err = try_sample_obs_resolved(
                &binomial_likelihood(bad_n, 0.5), 0.0, 0.0, &[], &params,
                &compiled, &int_s, &real_s, &mut rng,
            ).unwrap_err();
            assert_eq!(err.arg, "n");
            let err = try_sample_obs_resolved(
                &beta_binomial_likelihood(bad_n, 2.0, 3.0), 0.0, 0.0, &[], &params,
                &compiled, &int_s, &real_s, &mut rng,
            ).unwrap_err();
            assert_eq!(err.arg, "n");
        }
    }

    /// Proposal 2026-12-23, test 7 (part 1): for small fixed `n`, `mean` and
    /// finite `concentration`, the empirical frequency of each count over many
    /// seeds matches the probability the likelihood evaluator assigns to it.
    #[test]
    fn beta_binomial_sampler_frequencies_match_evaluator_probabilities() {
        let compiled = compiled_bernoulli_fixture();
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];

        let n: usize = 6;
        let mean = 0.35_f64;
        let concentration = 5.0_f64;
        let alpha = mean * concentration;
        let beta = (1.0 - mean) * concentration;
        let lik = beta_binomial_likelihood(n as f64, alpha, beta);

        let exact_probs: Vec<f64> = (0..=n)
            .map(|k| {
                eval_likelihood_resolved(
                    &lik, 0.0, mean, k as f64, &[], &params, &compiled, &int_s, &real_s,
                ).exp()
            })
            .collect();
        let prob_sum: f64 = exact_probs.iter().sum();
        assert!((prob_sum - 1.0).abs() < 1e-12, "PMF must sum to 1, got {prob_sum}");

        let n_draws: usize = 50_000;
        let mut counts = vec![0usize; n + 1];
        for seed in 1..=(n_draws as u64) {
            let mut rng = StatefulRng::new(seed);
            let k = try_sample_obs_resolved(
                &lik, 0.0, mean, &[], &params, &compiled, &int_s, &real_s, &mut rng,
            ).expect("valid beta_binomial draw");
            let ki = k as usize;
            assert_eq!(k, ki as f64);
            assert!(ki <= n);
            counts[ki] += 1;
        }

        // Tolerance: 4.5 standard errors of the binomial count proportion
        // (false-failure probability < 7e-6 per bin across 7 bins).
        for k in 0..=n {
            let empirical = counts[k] as f64 / n_draws as f64;
            let expected = exact_probs[k];
            let se = (expected * (1.0 - expected) / n_draws as f64).sqrt();
            let tol = 4.5 * se;
            assert!(
                (empirical - expected).abs() <= tol,
                "k = {k}: empirical {empirical:.5} vs evaluator {expected:.5} \
                 (diff {:.5} > 4.5*SE = {tol:.5})",
                (empirical - expected).abs(),
            );
        }
    }

    /// Proposal 2026-12-23, test 7 (part 2): known closed-form answer.
    /// With `beta_binomial(n = 4, mean = 0.5, concentration = 2)`, the shapes
    /// are `alpha = beta = 1` (`Beta(1, 1) = Uniform(0, 1)`) and the count is
    /// discrete uniform on `{0, 1, 2, 3, 4}`: P(K = k) = 1/5 for every k.
    /// Both the evaluator's five probabilities and the sampler's empirical
    /// frequencies are checked independently against 1/5.
    #[test]
    fn beta_binomial_n4_mean_half_conc_2_is_uniform_one_fifth_in_evaluator_and_sampler() {
        let compiled = compiled_bernoulli_fixture();
        let int_s = IntState::from_vec(vec![0; compiled.int_local_to_global.len()]);
        let real_s = RealState::new(compiled.real_local_to_global.len());
        let params = vec![0.0; compiled.param_index.len()];

        // Build through the IR's mean-and-concentration lowering
        // (alpha = projected * conc, beta = (1 - projected) * conc) with
        // design column `n_stated` supplying `n = 4`.
        let n_col = ir::expr::Expr::obs_column_ref("n_stated");
        let projected = ir::expr::Expr::Projected(ir::expr::ProjectedExpr { projected: () });
        let conc = ir::expr::Expr::const_(2.0);
        let alpha_expr = ir::expr::Expr::bin_op(ir::expr::BinOp::Mul, projected.clone(), conc.clone());
        let beta_expr = ir::expr::Expr::bin_op(
            ir::expr::BinOp::Mul,
            ir::expr::Expr::bin_op(ir::expr::BinOp::Sub, ir::expr::Expr::const_(1.0), projected),
            conc,
        );
        let ir_lik = ir::observation::Likelihood::BetaBinomial(
            ir::observation::BetaBinomialLikelihood {
                n: n_col,
                alpha: ir::Diffable::new(alpha_expr),
                beta: ir::Diffable::new(beta_expr),
            },
        );
        let proj = ir::observation::Projection::CurrentPop("I".to_string());
        let resolved = resolve_likelihood_from_model(&ir_lik, &proj, &compiled, "bb_uniform").unwrap();
        let aux = vec![("n_stated".to_string(), 4.0)];
        let want = 0.2_f64;

        // 1. Evaluator against 1/5.
        for k in 0..=4 {
            let prob = eval_likelihood_resolved(
                &resolved, 0.0, 0.5, k as f64, &aux, &params, &compiled, &int_s, &real_s,
            ).exp();
            assert!(
                (prob - want).abs() < 1e-12,
                "evaluator P(K = {k}) must be 1/5 = 0.2, got {prob}"
            );
        }

        // 2. Sampler frequencies against 1/5.
        let n_draws: usize = 50_000;
        let mut counts = [0usize; 5];
        for seed in 1..=(n_draws as u64) {
            let mut rng = StatefulRng::new(seed);
            let k = try_sample_obs_resolved(
                &resolved, 0.0, 0.5, &aux, &params, &compiled, &int_s, &real_s, &mut rng,
            ).expect("valid draw");
            counts[k as usize] += 1;
        }
        let tol = 4.5 * (want * (1.0 - want) / n_draws as f64).sqrt();
        for (k, &c) in counts.iter().enumerate() {
            let empirical = c as f64 / n_draws as f64;
            assert!(
                (empirical - want).abs() <= tol,
                "sampler frequency at k = {k}: {empirical:.5} vs 0.2 (tol {tol:.5})"
            );
        }
    }

    #[test]
    fn flow_ratio_hint_requires_flow_projection_and_non_finite_value() {
        assert!(!flow_ratio_undefined_hint(true, f64::NAN).is_empty());
        assert!(!flow_ratio_undefined_hint(true, f64::INFINITY).is_empty());
        assert_eq!(flow_ratio_undefined_hint(true, 0.0), "");
        assert_eq!(flow_ratio_undefined_hint(true, -1.0), "");
        assert_eq!(flow_ratio_undefined_hint(false, f64::NAN), "");
        assert_eq!(flow_ratio_undefined_hint(false, 0.0), "");
    }
}
