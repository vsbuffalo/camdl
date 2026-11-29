//! What one prediction was made from: the time it is issued from, the rows
//! assimilated into the state before it, and the weights of the parameter
//! draws behind it (`docs/dev/proposals/2026-11-28-prediction-requests.md`,
//! "What each prediction records").
//!
//! Every predicted row carries one [`PredictedFrom`], in a prediction's
//! tables and in a score's rows, whichever request made it. Each engine
//! builds the record in one place: free-forward with
//! [`PredictedFrom::unconditioned`], from the start of the run; one-step per
//! filter stop, from the latest observation boundary before it; a forecast
//! once, from its origin. A row's lead, the end of what it predicts minus the
//! origin, is computed from the record ([`PredictedFrom::lead`]).

use crate::fit::predict::TreatmentKind;
use crate::fit::training_partition::RowPrefix;

/// The weights of the parameter draws at one origin.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum WeightsAt {
    /// Draws from a posterior, each at weight `1/M`: no conditioning row
    /// after the training rows has a value (there is none, or every one is
    /// `NA`), so there was nothing to update the parameters by.
    Equal,
    /// Draws from a posterior at weight `1/M` under `--parameter-update
    /// fixed`, after conditioning rows with values after the training rows:
    /// those rows updated each draw's state and not its weight, so the
    /// parameters were not updated by them.
    Fixed,
    /// One parameter point, repeated once per draw: there is no distribution
    /// over the parameters to weight, and conditioning rows after the
    /// training rows update the state only.
    Point,
    /// Draws from a posterior weighted by the likelihood their filters gave
    /// the conditioning rows after the training rows, Pareto-smoothed
    /// ([`crate::fit::draw_weights`]).
    Reweighted(std::sync::Arc<crate::fit::draw_weights::ImportanceWeights>),
}

impl WeightsAt {
    /// The weights of draws from a parameter source of kind `treatment` at an
    /// origin where some conditioning row after the training rows holds a
    /// value (`updated_after_training`) or none does.
    pub(crate) fn of(treatment: TreatmentKind, updated_after_training: bool) -> Self {
        match (treatment, updated_after_training) {
            (TreatmentKind::Posterior, false) => WeightsAt::Equal,
            (TreatmentKind::Posterior, true) => WeightsAt::Fixed,
            (TreatmentKind::PlugIn, _) => WeightsAt::Point,
        }
    }

    /// What a manifest says of predictions with these weights, when there is
    /// something to say: that the parameters were not updated by rows the
    /// state was conditioned on. `None` except for [`WeightsAt::Fixed`].
    pub(crate) fn statement(&self) -> Option<&'static str> {
        match self {
            WeightsAt::Fixed => Some(crate::fit::draw_weights::PARAMETERS_NOT_UPDATED),
            WeightsAt::Equal | WeightsAt::Point | WeightsAt::Reweighted(_) => None,
        }
    }

    /// The name a manifest gives these weights.
    pub(crate) fn label(&self) -> &'static str {
        match self {
            WeightsAt::Equal => "equal",
            WeightsAt::Fixed => "fixed",
            WeightsAt::Point => "point",
            WeightsAt::Reweighted(_) => "reweighted",
        }
    }

    /// The `weights_reliable` cell: whether importance weights passed their
    /// diagnostics; `None` where the draws carry no importance weights
    /// (`Equal`, `Fixed`, `Point`).
    pub(crate) fn reliable(&self) -> Option<bool> {
        match self {
            WeightsAt::Reweighted(w) => {
                Some(*w.diagnostics().reliability() == crate::fit::draw_weights::Reliability::Reliable)
            }
            WeightsAt::Equal | WeightsAt::Fixed | WeightsAt::Point => None,
        }
    }

    /// The `weights_reliable` cell as a table writes it: `true`, `false`, or
    /// empty.
    pub(crate) fn reliable_cell(&self) -> &'static str {
        match self.reliable() {
            Some(true) => "true",
            Some(false) => "false",
            None => "",
        }
    }

    /// The draw weights of `n` draws, in the order of the draw selection.
    pub(crate) fn sample_weights(&self, n: usize) -> Result<score::weighted::Weights, String> {
        let bad = |e: score::weighted::WeightError| format!("internal error: the draws' weights: {e}");
        match self {
            WeightsAt::Reweighted(w) => {
                if w.weights().len() != n {
                    return Err(format!("internal error: {} draw weights for {n} draws", w.weights().len()));
                }
                score::weighted::Weights::try_from(&**w).map_err(bad)
            }
            WeightsAt::Equal | WeightsAt::Fixed | WeightsAt::Point => score::weighted::Weights::equal(n).map_err(bad),
        }
    }
}

/// What a manifest records of the draw weights of predictions some of which
/// were made after conditioning rows with values after the training rows,
/// with draw weights `weights`: the weights and the statement of what they
/// mean. `None` when none of `weights` has a statement.
pub(crate) fn weights_manifest<'a>(weights: impl IntoIterator<Item = &'a WeightsAt>) -> Option<serde_json::Value> {
    let stated = weights.into_iter().find(|w| w.statement().is_some())?;
    Some(serde_json::json!({ "weights": stated.label(), "statement": stated.statement() }))
}

/// What one prediction was made from.
///
/// The fields are private and named, so an origin and a conditioning end,
/// both times in model time units, cannot be swapped at a call site.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PredictedFrom {
    /// The time the prediction is issued from; leads are measured from it.
    origin: f64,
    /// Each stream's rows assimilated into the state, as row counts and
    /// digests, sorted by stream; empty for a free-forward prediction. A row
    /// whose value is `NA` is counted: it is a row of the prefix that
    /// assimilated nothing.
    conditioning: Vec<RowPrefix>,
    /// The end of the latest conditioning row with a value; `None` when no
    /// row with a value was assimilated.
    conditioning_end: Option<f64>,
    weights: WeightsAt,
}

impl PredictedFrom {
    /// A prediction issued from `origin` after the rows `conditioning`, of
    /// which the latest with a value ends at `conditioning_end`.
    pub(crate) fn new(origin: f64, mut conditioning: Vec<RowPrefix>, conditioning_end: Option<f64>, weights: WeightsAt) -> Self {
        conditioning.sort_by(|a, b| a.stream.cmp(&b.stream));
        PredictedFrom { origin, conditioning, conditioning_end, weights }
    }

    /// A free-forward prediction: issued from `t_start`, the start of the
    /// run, with no row assimilated.
    pub(crate) fn unconditioned(t_start: f64, weights: WeightsAt) -> Self {
        PredictedFrom { origin: t_start, conditioning: Vec::new(), conditioning_end: None, weights }
    }

    pub(crate) fn origin(&self) -> f64 {
        self.origin
    }

    #[cfg_attr(not(test), allow(dead_code))] // no output column holds it; the tests read it
    pub(crate) fn conditioning(&self) -> &[RowPrefix] {
        &self.conditioning
    }

    /// The end of the latest conditioning row with a value: the
    /// `assimilated_through` column.
    pub(crate) fn conditioning_end(&self) -> Option<f64> {
        self.conditioning_end
    }

    pub(crate) fn weights(&self) -> &WeightsAt {
        &self.weights
    }

    /// The lead of a prediction of what ends at `target_end`: the time from
    /// the origin to it, in model time units.
    pub(crate) fn lead(&self, target_end: f64) -> f64 {
        target_end - self.origin
    }
}
