//! The PGAS refusal of an estimated parameter its θ-move cannot score.
//!
//! PGAS alternates a conditional SMC draw of the latent path with a move of θ
//! given that path. The θ-move's target is the complete-data density
//! (`pgas::complete_data_loglik`): `log p(x₀ | θ)` from the initial-state laws
//! plus each substep's flows given the recorded pre-state. The effect map
//! between substeps (and between x₀ and `substeps[0].counts_before`) and a
//! deterministic `init {}` entry appear in no term. A parameter that reaches
//! the state only there changes no term when it is proposed, the move accepts
//! on the prior ratio alone, and the reported posterior is the prior, with no
//! warning. Such a parameter is refused before the sampler starts:
//!
//! - an effect action's amount (`add`, `transfer` by `fraction` or `count`,
//!   `set`);
//! - an effect schedule (`at [<param>]`), events included;
//! - a deterministic `init {}` entry (`init { S = s0 * N0 }`), pointing at the
//!   law spelling `S ~ poisson(rate = s0 * N0)`, whose density does score it.
//!
//! PMMH scores all three: its likelihood re-simulates the path at the
//! proposed θ. The check reads the model and the estimated set only, so it
//! lives beside the sampler rather than in it.

use crate::compiled_model::{CompiledModel, InitEntryRead};
use crate::error::SimError;
use crate::inference::types::EstimatedParam;

/// Where an estimated parameter reaches the state outside every term of the
/// complete-data density: the first such place, effects before `init`.
enum UnscoredRead<'a> {
    /// The amount of an effect's action.
    EffectAmount { kind: &'static str, effect: &'a str },
    /// The fire time of an effect.
    EffectSchedule { kind: &'static str, effect: &'a str },
    /// Deterministic `init {}` entries. `hinted` is the entry a law replaces:
    /// the one that is the parameter alone (`I = I0`) when there is one, else
    /// the first that reads it. `others` are the remaining entries that read
    /// it, which a law for `hinted` leaves refused.
    Init { hinted: &'a InitEntryRead, others: Vec<&'a InitEntryRead> },
}

/// Refuse every estimated parameter that reaches the state only through a
/// map the PGAS θ-move cannot score (the module documentation lists them),
/// naming each parameter and where it enters, in one error. `Ok` when there
/// is none.
pub fn refuse_unscored_parameters(
    model: &CompiledModel,
    if2_params: &[EstimatedParam],
) -> Result<(), SimError> {
    let init_reads = model.deterministic_init_reads();
    let refusals: Vec<String> = if2_params
        .iter()
        .filter_map(|p| unscored_read(model, &init_reads, p).map(|read| sentence(&p.name, &read)))
        .collect();
    match refusals.as_slice() {
        [] => Ok(()),
        [one] => Err(SimError::Validation(format!("pgas: {one}"))),
        many => Err(SimError::Validation(format!(
            "pgas: {} estimated parameters enter the model where the PGAS parameter move \
             cannot score them:\n{}",
            many.len(),
            many.iter().map(|s| format!("  - {s}")).collect::<Vec<_>>().join("\n"),
        ))),
    }
}

/// The first place `p` reaches the state outside the complete-data density,
/// or `None` when every read of `p` is scored.
fn unscored_read<'a>(
    model: &'a CompiledModel,
    init_reads: &'a [InitEntryRead],
    p: &EstimatedParam,
) -> Option<UnscoredRead<'a>> {
    let wanted = |i: usize| i == p.index;
    for (iv_idx, iv) in model.model.interventions.iter().enumerate() {
        let kind = if iv.kind.is_event() { "event" } else { "intervention" };
        let effect = iv.name.as_str();
        if model.resolved.intervention_exprs[iv_idx].iter().any(|e| model.first_param_read(e, &wanted).is_some()) {
            return Some(UnscoredRead::EffectAmount { kind, effect });
        }
        if model.resolved.intervention_at_time_exprs[iv_idx]
            .iter()
            .flatten()
            .any(|e| model.first_param_read(e, &wanted).is_some())
        {
            return Some(UnscoredRead::EffectSchedule { kind, effect });
        }
    }
    let mut reading: Vec<&InitEntryRead> = init_reads.iter().filter(|e| e.params.contains(&p.name)).collect();
    if reading.is_empty() {
        return None;
    }
    let at = reading.iter().position(|e| e.bare_param.as_deref() == Some(p.name.as_str())).unwrap_or(0);
    let hinted = reading.remove(at);
    Some(UnscoredRead::Init { hinted, others: reading })
}

/// The refusal for one parameter, without the `pgas:` prefix.
fn sentence(p: &str, read: &UnscoredRead<'_>) -> String {
    let cannot = format!(
        "which the PGAS parameter move cannot score, so the sampler cannot move `{p}` through it."
    );
    match read {
        UnscoredRead::EffectAmount { kind, effect } => format!(
            "`{p}` is estimated and sets the amount of {kind} `{effect}`, {cannot} Fit with PMMH, \
             or fix `{p}`."
        ),
        UnscoredRead::EffectSchedule { kind, effect } => format!(
            "`{p}` is estimated and sets the fire time of {kind} `{effect}`, {cannot} Fit with \
             PMMH, or fix `{p}`."
        ),
        UnscoredRead::Init { hinted, others } => {
            let comp = &hinted.compartment;
            let entry = |e: &InitEntryRead| format!("`init {{ {} = {} }}`", e.compartment, e.expr);
            // The law keeps the entry's own expression as its mean, so the
            // drawn count has the value the entry computed.
            let law = if hinted.expr.contains('…') {
                format!("Declare a law for `{comp}` whose rate is the entry's expression")
            } else {
                format!("Declare a law, `{comp} ~ poisson(rate = {})`", hinted.expr)
            };
            let mut s = format!("`{p}` is estimated and enters {}, {cannot} {law}, or fit with PMMH.", entry(hinted));
            match others.as_slice() {
                [] => {}
                [other] => s.push_str(&format!(
                    " {} also reads `{p}`, so a law for `{comp}` alone does not clear it: write \
                     that entry through `{comp}`, or fit with PMMH.",
                    entry(other)
                )),
                many => s.push_str(&format!(
                    " {} also read `{p}`, so a law for `{comp}` alone does not clear them: write \
                     those entries through `{comp}`, or fit with PMMH.",
                    many.iter().map(|e| entry(e)).collect::<Vec<_>>().join(", ")
                )),
            }
            s
        }
    }
}
