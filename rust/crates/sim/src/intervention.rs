use crate::{
    compiled_model::CompiledModel,
    error::SimError,
    propensity::EvalCtx,
    resolved_expr::{eval_resolved, ResolvedExpr},
    state::{IntState, RealState},
};
use crate::boundary_times::ObsTimes;
use crate::effect_plan::{EffectPlan, FireClock, Origin};
use crate::schedule::{Schedule, StepPolicy};
use ir::intervention::{Action, InterventionSchedule};

fn fmt_dst(dst: Option<&str>) -> &str {
    dst.unwrap_or("<derived>")
}

/// `E_s1 -> R, E_s2 -> R`: the first and last pairs of a grouped transfer,
/// which is enough to name the cells it spans.
pub(crate) fn grouped_pairs_label(g: &ir::intervention::GroupedTransfer) -> String {
    match (g.pairs.first(), g.pairs.last()) {
        (Some((s0, d0)), Some((s1, d1))) if g.pairs.len() > 1 => {
            format!("{s0} -> {} .. {s1} -> {}", fmt_dst(d0.as_deref()), fmt_dst(d1.as_deref()))
        }
        (Some((s, d)), _) => format!("{s} -> {}", fmt_dst(d.as_deref())),
        (None, _) => "(no cells)".to_string(),
    }
}

/// Short human label for an action, for diagnostics (`"set V"`,
/// `"transfer S -> I (fraction)"`). Error-path only.
fn action_label(action: &Action) -> String {
    match action {
        Action::Add(a) => format!("add {}", a.compartment),
        Action::Set(a) => format!("set {}", a.compartment),
        Action::FractionTransfer(t) => {
            format!("transfer {} -> {} (fraction)", t.src, fmt_dst(t.dst.as_deref()))
        }
        Action::AbsoluteTransfer(t) => {
            format!("transfer {} -> {} (absolute)", t.src, fmt_dst(t.dst.as_deref()))
        }
        Action::GroupedTransfer(g) => {
            let form = match g.amount {
                ir::intervention::GroupedAmount::Fraction { .. } => "fraction",
                ir::intervention::GroupedAmount::Count { .. } => "absolute",
            };
            format!("transfer {} ({form}, over {} stages)", grouped_pairs_label(g), g.pairs.len())
        }
    }
}

/// Checks that an intervention or event action's resolved value is finite
/// before it is cast to a count. A non-finite value would otherwise cast
/// without an error to a wrong count (`NaN as i64 == 0`,
/// `inf as i64 == i64::MAX`, `-inf as i64 == i64::MIN`). The error is
/// `SimError::Validation`, which is structural, not per-particle recoverable,
/// so forward simulation and inference alike stop and name the action
/// expression.
pub(crate) fn finite_action_value(
    value: f64,
    iv_name: &str,
    action: &Action,
    t: f64,
) -> Result<f64, SimError> {
    if !value.is_finite() {
        return Err(SimError::Validation(format!(
            "intervention '{iv_name}' action ({}) resolved to a non-finite \
             value ({value}) at t={t:.3}; a non-finite effect amount would \
             cast silently to a wrong count (NaN→0, +inf→i64::MAX, \
             -inf→i64::MIN) — check the action expression",
            action_label(action)
        )));
    }
    Ok(value)
}

/// Convert an `InterventionSchedule` to a sorted list of fire times.
///
/// For parametric `at [...]` lists (`AtTimesExpr`) the caller supplies
/// pre-resolved `ResolvedExpr`s for the entries, evaluated here against the
/// current `params` with the rest of `EvalCtx` (state, time, dt) filled with
/// placeholders. Schedule-time expressions are restricted at compile time to
/// parameters and constants (`CompiledModel::new` validation), so the
/// placeholder values are never read.
pub fn intervention_fire_times(
    sched: &InterventionSchedule,
    resolved_at_times: Option<&[ResolvedExpr]>,
    model: &CompiledModel,
    params: &[f64],
) -> Vec<f64> {
    match sched {
        InterventionSchedule::AtTimes(times) => times.clone(),
        InterventionSchedule::AtTimesExpr(_) => {
            let resolved = resolved_at_times
                .expect("AtTimesExpr schedule must be accompanied by resolved exprs");
            let n_int = model.int_local_to_global.len();
            let n_real = model.real_local_to_global.len();
            let scratch_int = IntState::new(n_int);
            let scratch_real = RealState::new(n_real);
            let ctx = EvalCtx {
                model,
                int_s: &scratch_int,
                real_s: &scratch_real,
                params,
                t: 0.0,
                dt: 0.0,
                projected: None,
                aux: None,
                int_float_override: None, per_eval: None,
            obs_flows: None, in_observation: false };
            resolved.iter().map(|e| eval_resolved(e, &ctx)).collect()
        }
        InterventionSchedule::AtUnbound(_) => {
            unreachable!("AtUnbound schedules are refused by CompiledModel::new")
        }
        InterventionSchedule::Recurring(rs) => {
            let mut times = Vec::new();
            if let Some(at_day) = rs.at_day {
                // Fire at at_day + k*period, for smallest k where target >= start
                let k0 = ((rs.start - at_day) / rs.period).ceil().max(0.0) as u64;
                let mut t = at_day + k0 as f64 * rs.period;
                while t <= rs.end + rs.period * 1e-9 {
                    times.push(t);
                    t += rs.period;
                }
            } else {
                let mut t = rs.start;
                while t <= rs.end + rs.period * 1e-9 {
                    times.push(t);
                    t += rs.period;
                }
            }
            times
        }
    }
}

/// Applies a due batch of scheduled interventions at time `t_end`, in
/// declaration order, and returns whether the batch was non-empty. It consumes
/// the `intervention_idx` half of a plan batch
/// ([`EffectPlan`](crate::effect_plan::EffectPlan), split by
/// [`split_due_batch`](crate::effects::split_due_batch)): `intervention_idx`
/// lists exactly the scheduled (`!always_active`) interventions that fire, and
/// this function does not re-check which are due.
///
/// `dt` is `dt_actual`, the realized integrator substep, used to evaluate the
/// effect amounts. It can differ from `model.simulation.dt`, which the compiled
/// model carries only as a default that `SimConfig` overrides. The two step
/// lengths and the due-batch split are described in
/// `docs/dev/proposals/2026-06-07-scheduling-spine-v2.md` §A/§B.
pub fn apply_effect_batch(
    t_end: f64,
    model: &CompiledModel,
    intervention_idx: &[usize],
    dt: f64,
    int_s: &mut IntState,
    real_s: &mut RealState,
    params: &[f64],
) -> Result<bool, SimError> {
    // A non-finite t would reach the amount evaluation.
    if !t_end.is_finite() {
        return Err(SimError::Validation(format!(
            "apply_effect_batch: non-finite t = {}", t_end
        )));
    }
    for &iv_idx in intervention_idx {
        let iv = &model.model.interventions[iv_idx];
        crate::effects::apply_intervention_effects(
            model, iv_idx, iv, int_s, real_s, params, t_end, dt,
        )?;
    }
    Ok(!intervention_idx.is_empty())
}

/// Refuses a scheduled intervention with a parametric `at [<param>]`
/// (`AtTimesExpr`) schedule under `Exact` inference. The cursor-keyed firing
/// registers one shared `effect_times` per filter run, and a parametric
/// schedule resolves to per-particle fire times (IF2 carries per-particle
/// parameters) that a single immutable `Schedule` cannot represent; firing at
/// one shared set of times would fit a different model without a warning.
/// Constant `at [..]`, `Recurring` and `AtTimes` schedules are unaffected, and
/// events are not checked here.
pub fn guard_attimesexpr_exact(
    model: &CompiledModel,
    policy: StepPolicy,
) -> Result<(), SimError> {
    if policy != StepPolicy::Exact {
        return Ok(());
    }
    for iv in &model.model.interventions {
        if iv.kind.is_event() {
            continue;
        }
        if matches!(iv.fire.schedule(), Some(InterventionSchedule::AtTimesExpr(_))) {
            return Err(SimError::Validation(format!(
                "exact obs-alignment does not support a parametric `at [<param>]` \
                 schedule on scheduled intervention '{}': the cursor-keyed effect \
                 firing registers one shared set of fire times per filter run, but a \
                 parametric schedule resolves to per-particle fire times. Write the \
                 fire times as a constant `at [..]` or a `recurring` schedule.",
                iv.name,
            )));
        }
    }
    Ok(())
}

/// Refuses, under IF2, an estimated parameter inside any effect's schedule. IF2 carries a θ per particle, but the effect plan is built once per
/// run from the base parameters, so a fire time that depends on an estimated
/// parameter would stay at its starting value for every particle and every
/// iteration while the swarm's value for it performs a cooled random walk: a
/// flat likelihood and a plausible-looking estimate, with exit status 0.
/// Amounts stay allowed, because `step` evaluates them with the particle's own
/// θ.
///
/// `per_particle` lists the parameter indices that vary per particle (IF2's
/// estimated set); empty for a filter whose θ is shared (PF, PMMH), which
/// rebuilds its plan at each evaluation's θ.
pub fn refuse_per_particle_schedule(
    model: &CompiledModel,
    per_particle: &[usize],
) -> Result<(), SimError> {
    if per_particle.is_empty() {
        return Ok(());
    }
    let wanted = |i: usize| per_particle.contains(&i);
    for (iv_idx, iv) in model.model.interventions.iter().enumerate() {
        let Some(exprs) = model.resolved.intervention_at_time_exprs[iv_idx].as_deref() else {
            continue;
        };
        if let Some(p) = exprs.iter().find_map(|e| model.first_param_read(e, &wanted)) {
            let name = &model.model.parameters[p].name;
            return Err(SimError::Validation(format!(
                "if2: `{name}` is estimated but sets the fire time of {} `{}`, which IF2 \
                 resolves once per run, so the fit cannot move it. Fit with PMMH, or fix \
                 `{name}`.",
                if iv.kind.is_event() { "event" } else { "intervention" },
                iv.name,
            )));
        }
    }
    Ok(())
}

/// A validated inference timeline: the [`Schedule`] the bootstrap particle
/// filter and IF2 step through, and the [`EffectPlan`] whose batches the
/// producer fires at each landing. [`ExactInferenceTimeline::build`] runs the
/// inference refusals before it builds either, so a timeline from `build` has
/// passed them; a guard skipped by a caller would fit a different model
/// without an error. PGAS builds its substep grid separately
/// (`build_substep_grid`) and does not use this type.
pub struct ExactInferenceTimeline {
    pub schedule: Schedule,
    pub plan: EffectPlan,
}

impl ExactInferenceTimeline {
    /// Run the inference refusals, build the effect plan on the process's
    /// `clock` over the model's declared window `[t_start, simulation.t_end]` —
    /// the plan `simulate` builds for the same model, so the data never move an
    /// effect — and build the `Schedule` that lands on each observation and
    /// each firing instant up to the last observation. `model = None`
    /// (a process with no compiled model) means no effects. `per_particle` is
    /// the set of parameter indices that vary per particle (IF2's estimated
    /// set; empty for a shared θ), see [`refuse_per_particle_schedule`].
    pub fn build(
        model: Option<&CompiledModel>,
        params: &[f64],
        t_start: f64,
        dt: f64,
        clock: FireClock,
        obs: ObsTimes,
        per_particle: &[usize],
    ) -> Result<Self, SimError> {
        // `obs` is already validated (constructed via `ObsTimes::new`); reuse it
        // directly rather than unwrap-and-revalidate.
        let t_end = obs.last().unwrap_or(t_start);
        let plan = if let Some(model) = model {
            if let Some(last) = obs.last() {
                crate::effect_plan::refuse_data_past_end(model, last)?;
            }
            guard_attimesexpr_exact(model, StepPolicy::Exact)?;
            refuse_per_particle_schedule(model, per_particle)?;
            let horizon = model.model.simulation.t_end;
            EffectPlan::build(model, params, t_start, horizon, clock, Origin::Init)?
        } else {
            EffectPlan::default()
        };
        let schedule = Schedule::exact_inference(dt, t_end, plan.effect_times(), obs);
        Ok(ExactInferenceTimeline { schedule, plan })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::intervention::SetAction;
    use ir::expr::Expr;

    #[test]
    fn exact_inference_timeline_no_model_has_no_effects_and_carries_obs() {
        // The None-model path (a process without a compiled model): no scheduled
        // effects, and the schedule carries the observation boundaries (no output
        // snapshots). The guards are skipped only because there is no model to
        // guard — with a model they run, and a valid timeline cannot exist without
        // them passing.
        let timeline = ExactInferenceTimeline::build(
            None,
            &[],
            0.0,
            1.0,
            FireClock::Grid { dt: 1.0 },
            ObsTimes::new(vec![1.0, 2.0, 3.0]).unwrap(),
            &[],
        )
        .unwrap();
        assert!(timeline.plan.is_empty(), "no model ⇒ no scheduled effects");
        let cur = crate::schedule::Cursor::default();
        assert_eq!(timeline.schedule.obs_time(&cur), Some(1.0), "obs boundaries carried");
    }

    fn set_v() -> Action {
        Action::Set(SetAction { compartment: "V".into(), value: Expr::const_(0.0), value_grad: Default::default() })
    }

    /// Every non-finite kind must error before the cast. `NaN as i64 == 0`,
    /// `+inf as i64 == i64::MAX`, `-inf as i64 == i64::MIN` — all silent
    /// corruption if they reach the cast. The guard rejects all three.
    #[test]
    fn finite_action_value_rejects_non_finite() {
        let action = set_v();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = finite_action_value(bad, "campaign", &action, 5.0)
                .expect_err(&format!("{bad} must be rejected"));
            let msg = err.to_string();
            assert!(msg.contains("non-finite"), "message should name the cause: {msg}");
            assert!(msg.contains("campaign"), "message should name the intervention: {msg}");
            assert!(msg.contains("set V"), "message should label the action: {msg}");
        }
    }

    /// A finite value passes through unchanged (negative is finite — the
    /// negative-count check is a *separate* guard, applied post-state, not
    /// here).
    #[test]
    fn finite_action_value_passes_finite() {
        let action = set_v();
        for ok in [0.0, 1.0, -3.0, 1e9, f64::MIN_POSITIVE] {
            assert_eq!(
                finite_action_value(ok, "campaign", &action, 0.0).unwrap(),
                ok
            );
        }
    }
}
