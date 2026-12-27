//! The post-advance tail of the shared within-substep effect lifecycle.
//!
//! Every backend applies the effects due at one instant in the same order
//! (language spec §13.10):
//!
//! ```text
//! inflow events (from the start-of-step snapshot)
//!     -> advance (chain-binomial's transition draw; none at a Gillespie or ODE boundary)
//!     -> drain-and-`set` events (on the resulting state)
//!     -> interventions (on the post-event state, declaration order)
//!     -> balance (last, chain-binomial only)
//! ```
//!
//! The first three stages are [`crate::effects::apply_event_phases`]. The last
//! two are [`apply_post_advance`] here on the integer backends (chain-binomial,
//! Gillespie and the inference particles); the ODE applies its interventions
//! through `effects::apply_interventions_continuous`. The advance kernel
//! (the transition draws) stays per-backend, because the algorithms differ
//! (Euler-multinomial, RK4, SSA); only the effect bookkeeping is shared.

use crate::{
    compiled_model::{CompiledModel, ResolvedBalance},
    error::SimError,
    intervention::apply_effect_batch,
    propensity::EvalCtx,
    resolved_expr::eval_resolved,
    state::{IntState, RealState},
};

/// Applies the interventions due at `t_end`, then the `balance` block, to the
/// state the advance and the events left, in that fixed order. Both stages
/// live in this one function so no backend can reorder them. Gillespie passes
/// `balance = None`, since it refuses `balance {}` models, so there only the
/// interventions apply.
///
/// The intervention stage applies the `intervention_idx` batch the caller's
/// [`EffectPlan`](crate::effect_plan::EffectPlan) reports due, reading the
/// current state. The balance stage then overwrites the target compartment so
/// the population budget holds, reading the post-intervention state. Any other
/// compartment left negative is an error, `NegativeCount` with cause
/// `NegativeCountCause::InterventionNegative`;
/// the balance target is exempt, and a negative balance count is counted in
/// `eval_stats` and kept. Draws no random numbers.
///
/// `intervention_idx` is the scheduled (`!always_active`) interventions due at
/// the effect instant `t_end` (the end of a substep, a Gillespie boundary, or
/// `t_start` for the origin batch), in declaration order; this function does
/// not re-derive which are due. `dt` is the backend's step, used to evaluate
/// the balance expression and the effect amounts.
#[allow(clippy::too_many_arguments)]
pub fn apply_post_advance(
    model: &CompiledModel,
    intervention_idx: &[usize],
    current: &mut IntState,
    real: &mut RealState,
    params: &[f64],
    t_end: f64,
    dt: f64,
    balance: Option<&ResolvedBalance>,
) -> Result<(), SimError> {

    // Interventions, on the current post-advance state.
    if !intervention_idx.is_empty() {
        apply_effect_batch(
            t_end, model, intervention_idx, dt, current, real, params,
        )?;
    }

    // Balance: overwrite the target compartment so the population budget
    // holds. All other compartments are final at this point.
    if let Some(bal) = balance {
        let ctx = EvalCtx {
            model, int_s: current, real_s: real,
            params, t: t_end, dt, projected: None, aux: None, int_float_override: None, per_eval: None,
        obs_flows: None, in_observation: false };
        let val = eval_resolved(&bal.expr, &ctx);
        let bal_count = val.round() as i64;
        if bal_count < 0 {
            crate::eval_stats::inc_balance_negative();
        }
        current.counts[bal.local_int_idx] = bal_count;
    }

    // The negative-count scan in each kernel covers the transition draws and
    // the fused event deltas, but it runs before this function, so an
    // intervention `set` below zero would pass it. Check here, after both
    // stages. The balance target is exempt: its negativity is counted above
    // (`eval_stats`), not a count error.
    let balance_target = balance.map(|b| b.local_int_idx);
    for (local, &count) in current.counts.iter().enumerate() {
        if count < 0 && Some(local) != balance_target {
            return Err(SimError::NegativeCount {
                compartment: model.int_compartment_name(local),
                attempted_value: count,
                t: t_end,
                cause: crate::error::NegativeCountCause::InterventionNegative,
            });
        }
    }

    Ok(())
}
