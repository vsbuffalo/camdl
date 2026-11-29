//! What `camdl score` reads off a prediction computed again with its outcomes
//! bound, and the scoring rules it applies to each row
//! (`docs/dev/proposals/2026-11-23-prediction-and-scores.md`, "What a score
//! is" and "What score computes, by mode").
//!
//! The prediction's own computation ([`crate::fit::predict`]) hands back one
//! [`ScoredCell`] per predicted row whose observed value is known: every
//! predictive sample it drew there, and, in the same layout, the observation
//! model's log density of the observed value at the state behind each sample.
//! Under one-step and forecast prediction it also hands back one
//! [`JointCell`] per time, holding each sample's log density of every
//! stream's value observed there together. Nothing here runs a model.
//!
//! A cell's rules are computed from its samples alone, so a score is a pure
//! function of the cells and the [`ScoreRules`] settings:
//!
//! - the log score, the log density of the outcome and of the survival of
//!   the row's particles together under its predictive mixture
//!   ([`crate::fit::mixture::Mixture`]): the log of the mean density, never
//!   the mean of per-draw logs;
//! - from the same mixture conditional on survival, the CRPS, the WIS and
//!   its parts on the forecast hubs' quantile set ([`score::interval`]), the
//!   randomized PIT, the mean and quantiles, and whether the observed value
//!   lies in each central interval.

use std::collections::BTreeMap;

use crate::fit::observed_rows::ObservedRow;
use crate::fit::predict::RowRole;
use crate::fit::predicted_from::PredictedFrom;
use crate::fit::prediction_request::Conditioning;

/// Which of the three modes a scored row was predicted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ScoreMode {
    FreeForward,
    OneStep,
    Forecast,
}

impl ScoreMode {
    /// The name `score.json` gives the prediction's engine.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            ScoreMode::FreeForward => "free_forward",
            ScoreMode::OneStep => "one_step",
            ScoreMode::Forecast => "forecast",
        }
    }
}

/// What a scored row is a prediction of: a row of the data, or a target
/// after a forecast origin. A score holds rows of one kind. Either records
/// what it was predicted from; its lead is the end of what it measures minus
/// the record's origin.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CellKind {
    /// A data row, predicted free-forward (`condition` none, from the start
    /// of the run) or one step ahead (`condition` filter, from the latest
    /// observation boundary before the row's end).
    DataRow { condition: Conditioning, predicted_from: PredictedFrom },
    /// A forecast target, and how many of its stream's periods ahead of the
    /// origin it is, from 1.
    Target { predicted_from: PredictedFrom, periods_ahead: i64 },
}

impl CellKind {
    pub(crate) fn mode(&self) -> ScoreMode {
        match self {
            CellKind::DataRow { condition: Conditioning::None, .. } => ScoreMode::FreeForward,
            CellKind::DataRow { condition: Conditioning::Filter, .. } => ScoreMode::OneStep,
            CellKind::Target { .. } => ScoreMode::Forecast,
        }
    }

    /// What the row was predicted from.
    pub(crate) fn predicted_from(&self) -> &PredictedFrom {
        match self {
            CellKind::DataRow { predicted_from, .. } | CellKind::Target { predicted_from, .. } => predicted_from,
        }
    }
}

/// Which of a forecast's targets a joint log score is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TargetJoint {
    /// The targets ending at the joint's stop, which share their lead.
    EndingTogether,
    /// Every scored target of the forecast; it has no one lead.
    Every,
}

/// What a joint log score is of: every stream's row ending at one stop of a
/// one-step prediction, or a forecast's targets. Either records what the
/// rows were predicted from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum JointKind {
    /// The rows of every stream that end at one stop of the one-step filter,
    /// which share one origin.
    DataRow { predicted_from: PredictedFrom },
    Target { predicted_from: PredictedFrom, targets: TargetJoint },
}

impl JointKind {
    pub(crate) fn mode(&self) -> ScoreMode {
        match self {
            JointKind::DataRow { .. } => ScoreMode::OneStep,
            JointKind::Target { .. } => ScoreMode::Forecast,
        }
    }

    /// What the rows were predicted from.
    pub(crate) fn predicted_from(&self) -> &PredictedFrom {
        match self {
            JointKind::DataRow { predicted_from } | JointKind::Target { predicted_from, .. } => predicted_from,
        }
    }
}

/// The outcomes `camdl score` binds into the prediction's computation, read
/// from the outcome files by the loader the prediction reads its data with.
#[derive(Debug, Clone, Default)]
pub(crate) struct OutcomeBinding {
    /// Per leaf stream: every row of its outcome file, in file order. The
    /// first `conditioning[leaf]` are the stream's stored training rows (a
    /// fixed point's rows through `--holdout-after`), equal to them by row
    /// digest. An engine reads these rows only to evaluate an outcome: the
    /// rows a filter assimilates are the prediction's own.
    pub rows: BTreeMap<String, Vec<ObservedRow>>,
    pub conditioning: BTreeMap<String, usize>,
    /// Per stream source: the outcome file bound for it.
    pub files: BTreeMap<String, String>,
}

impl OutcomeBinding {
    /// The rows of `leaf` after the ones the prediction conditioned on; empty
    /// for a leaf with no outcome file.
    pub(crate) fn after_conditioning(&self, leaf: &str) -> &[ObservedRow] {
        match (self.rows.get(leaf), self.conditioning.get(leaf)) {
            (Some(rows), Some(&n)) => &rows[n.min(rows.len())..],
            _ => &[],
        }
    }
}

/// One predicted row or target with its observed value.
#[derive(Debug, Clone)]
pub(crate) struct ScoredCell {
    pub scenario: String,
    pub sweep: Vec<(String, f64)>,
    /// The observation block, a leaf of `source`.
    pub leaf: String,
    pub source: String,
    pub stratum: Vec<(String, String)>,
    /// What the row measures: a period `[start, stop)`, or an instant with
    /// `start == stop`.
    pub start: f64,
    pub stop: f64,
    pub kind: CellKind,
    pub role: RowRole,
    pub observed: f64,
    /// The predictive samples drawn at the row from the states of its
    /// mixture, in state order. Empty when no draw's state reached the row.
    pub samples: Vec<f64>,
    /// The log density of `observed` at each state of the row's predictive
    /// mixture, in state order: each draw's trajectory, or each live particle
    /// of each draw. A particle the filter killed is no state of the mixture.
    /// Empty when no draw reached the row, and the row is then unscored.
    pub log_liks: Vec<f64>,
    /// The row's predictive mixture: the draws' weights and the particles of
    /// each that survived to the row.
    pub mixture: crate::fit::mixture::Mixture,
}

/// The log density of every stream observed at one time together, or of a
/// forecast's every target together.
#[derive(Debug, Clone)]
pub(crate) struct JointCell {
    pub scenario: String,
    pub sweep: Vec<(String, f64)>,
    pub kind: JointKind,
    pub start: f64,
    pub stop: f64,
    pub role: RowRole,
    /// The leaves whose values the joint density is of.
    pub streams: Vec<String>,
    /// `log_liks[s]`: state `s`'s log density of those values together, the
    /// states of the predictive mixture as in [`ScoredCell::log_liks`].
    pub log_liks: Vec<f64>,
    pub mixture: crate::fit::mixture::Mixture,
}

/// What the recomputed prediction hands the score.
#[derive(Debug, Clone, Default)]
pub(crate) struct Scored {
    pub cells: Vec<ScoredCell>,
    pub joints: Vec<JointCell>,
    /// Rows or streams that were not scored, each with the reason.
    pub notes: Vec<String>,
    /// Whether the prediction ran on the ODE backend, whose free-forward
    /// density along a draw's trajectory is exact.
    pub ode: bool,
    /// Whether the prediction's parameters were one point (a fixed point, or
    /// an optimizer run's winner) rather than a posterior.
    pub plug_in: bool,
}

impl Scored {
    pub(crate) fn extend(&mut self, other: Scored) {
        self.cells.extend(other.cells);
        self.joints.extend(other.joints);
        self.notes.extend(other.notes);
        self.ode |= other.ode;
        self.plug_in |= other.plug_in;
    }
}

/// The settings of the rules: the two central interval levels whose coverage
/// is reported, and the seed of the PIT's uniform draws.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScoreRules {
    pub intervals: (f64, f64),
    pub pit_seed: u64,
}

/// The rules computed for one cell.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowScore {
    /// The joint log score and the log score given survival.
    pub log: crate::fit::mixture::LogScores,
    pub crps: f64,
    pub wis: score::interval::Wis,
    pub pit: f64,
    /// Whether the observed value lies in the first and the second central
    /// interval of [`ScoreRules::intervals`], ends included.
    pub inside: (bool, bool),
    pub mean: f64,
    /// The quantiles at [`crate::quantile::QUANTILE_LEVELS`].
    pub quantiles: [f64; 5],
}

/// The rules of one cell that has samples, with `v` the PIT's uniform draw.
/// The log score is the joint log density of `log_liks` under the cell's
/// mixture; the other rules are of `samples` under the same mixture
/// conditional on survival.
pub(crate) fn score_cell(cell: &ScoredCell, rules: &ScoreRules, v: f64) -> Result<RowScore, String> {
    let at = |e: String| format!("stream '{}' at t = {}: {e}", cell.leaf, cell.stop);
    let y = cell.observed;
    let log = cell.mixture.log_scores(&cell.log_liks).map_err(at)?;
    let p = cell.mixture.sample(&cell.samples).map_err(at)?;
    let wis = p.wis(y).ok_or_else(|| at("internal error: the quantiles are not ordered".into()))?;
    let levels = crate::quantile::QUANTILE_LEVELS;
    let q = |k: usize| p.quantile(levels[k].0);
    Ok(RowScore {
        log,
        crps: p.crps(y),
        wis,
        pit: p.pit(y, v),
        inside: (p.covers(rules.intervals.0, y), p.covers(rules.intervals.1, y)),
        mean: p.mean(),
        quantiles: [q(0), q(1), q(2), q(3), q(4)],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(samples: Vec<f64>, log_liks: Vec<f64>, y: f64) -> ScoredCell {
        ScoredCell {
            scenario: "(none)".into(),
            sweep: Vec::new(),
            leaf: "cases".into(),
            source: "cases".into(),
            stratum: Vec::new(),
            start: 0.0,
            stop: 7.0,
            kind: CellKind::Target {
                predicted_from: PredictedFrom::unconditioned(0.0, crate::fit::predicted_from::WeightsAt::Point),
                periods_ahead: 1,
            },
            role: RowRole::Future,
            observed: y,
            samples,
            mixture: crate::fit::mixture::Mixture::complete(log_liks.len(), 1),
            log_liks,
        }
    }

    const RULES: ScoreRules = ScoreRules { intervals: (0.5, 0.9), pit_seed: 1 };

    /// Two posterior draws whose observation densities of the outcome are
    /// 0.02 and 0.18: the log score is the log of their mean density, 0.1,
    /// and differs from the mean of their logs, which by Jensen's
    /// inequality is smaller.
    #[test]
    fn the_log_score_of_a_mixture_is_the_log_of_the_mean_density() {
        let c = cell(vec![3.0, 5.0], vec![0.02_f64.ln(), 0.18_f64.ln()], 4.0);
        let s = score_cell(&c, &RULES, 0.5).unwrap();
        assert!((s.log.joint - 0.1_f64.ln()).abs() < 1e-14, "{}", s.log.joint);
        let mean_of_logs = (0.02_f64.ln() + 0.18_f64.ln()) / 2.0;
        assert!(s.log.joint > mean_of_logs + 0.5, "log of mean {} vs mean of logs {mean_of_logs}", s.log.joint);
    }

    /// The CRPS, PIT and coverage are the kernels' on the samples, and the
    /// WIS is the hub-set score of the samples' quantiles.
    #[test]
    fn the_sample_rules_are_the_kernels() {
        let samples: Vec<f64> = (0..101).map(f64::from).collect();
        let c = cell(samples.clone(), vec![0.0; 101], 30.0);
        let s = score_cell(&c, &RULES, 0.25).unwrap();
        assert_eq!(s.crps, score::trace::crps_sample_fair(&samples, 30.0));
        assert_eq!(s.pit, score::trace::pit_sample_randomized(&samples, 30.0, 0.25));
        assert_eq!(s.inside, (true, true));
        assert_eq!(s.quantiles, [5.0, 25.0, 50.0, 75.0, 95.0]);
        let out = score_cell(&cell(samples, vec![0.0; 101], 20.0), &RULES, 0.25).unwrap();
        assert_eq!(out.inside, (false, true), "20 is outside [25, 75] and inside [5, 95]");
        assert!(out.wis.overprediction > 0.0 && out.wis.underprediction == 0.0);
    }

    #[test]
    fn a_cell_whose_layouts_disagree_is_an_internal_error() {
        assert!(score_cell(&cell(vec![1.0, 2.0], vec![0.0], 1.0), &RULES, 0.5).is_err());
        assert!(score_cell(&cell(vec![], vec![0.0], 1.0), &RULES, 0.5).is_err());
        assert!(score_cell(&cell(vec![1.0, f64::NAN], vec![0.0, 0.0], 1.0), &RULES, 0.5).is_err());
    }
}
