//! The weights of a filtered prediction's parameter draws at each origin
//! (`docs/dev/proposals/2026-11-28-prediction-requests.md`, "Parameter
//! treatment").
//!
//! A filtered prediction runs one bootstrap particle filter per posterior
//! draw θ_m, from the start of the run, through its conditioning rows. Let T
//! be the training extent, the latest end among every stream's training rows
//! ([`crate::fit::training_partition::TrainingPartition::extent`]). Under
//! [`ParameterUpdate::ImportanceReweight`] the weight of draw m at a
//! prediction made after the filter's first n stops have been assimilated is
//! proportional to the importance ratio
//!
//! r_m = Π_{s < n, t_s > T} exp(ℓ_m(s)),
//!
//! ℓ_m(s) the draw's own filter's log-likelihood increment at stop s (0 at a
//! stop that assimilates nothing). The ratio estimates p(y_C | y_train, θ_m),
//! the likelihood of the conditioning rows after T, so the weighted draws
//! stand in for the posterior given those rows as well. The ratios are
//! Pareto-smoothed and normalised behind one seam, [`smooth`].
//!
//! The weights in force are [`WeightsAt::Equal`] where no stop after T that
//! assimilates a row with a value lies among the first n (no row after the
//! training rows carried information), [`WeightsAt::Point`] for a parameter
//! point under either policy, and [`WeightsAt::Fixed`] under
//! [`ParameterUpdate::Fixed`] where such a stop does lie among them.
//!
//! A draw whose filter gave a row after T zero likelihood (every live
//! particle gave the observed value density zero) has ratio exactly zero at
//! every later origin, whatever its filter did after that stop; the smoothing
//! holds it at weight zero. When every ratio is zero the prediction is
//! refused.

use std::sync::Arc;

use score::convergence::ChainIndex;

use crate::fit::predict::TreatmentKind;
use crate::fit::predicted_from::WeightsAt;
use crate::fit::prediction_request::ParameterUpdate;

pub(crate) use score::importance::{ImportanceWeights, Reliability, WhyUnreliable};
use score::psis::{WeightsError, WhyNoEss};

/// Smooths and normalises one origin's log importance ratios, draw `i` of
/// chain `chain_of_draw[i]`; a ratio of zero, log `−∞`, gets weight zero. The
/// only call into the smoothing.
fn smooth(log_ratios: Vec<f64>, chain_of_draw: &[ChainIndex]) -> Result<ImportanceWeights, WeightsError> {
    ImportanceWeights::from_log_ratios(log_ratios, chain_of_draw)
}

/// One draw's particle filter, as its weights read it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DrawFilter {
    /// The log-likelihood increment at each stop of the filter.
    increments: Vec<f64>,
    /// The first stop at which every live particle gave the observed value
    /// density zero, when it lies after the training extent; the filter's
    /// increments from there on are not read.
    zero_at: Option<usize>,
}

impl DrawFilter {
    /// A filter whose increments at its stops are `increments`, and that gave
    /// a row zero likelihood first at stop `zero_at`.
    pub(crate) fn new(increments: Vec<f64>, zero_at: Option<usize>) -> Self {
        DrawFilter { increments, zero_at }
    }

    pub(crate) fn zero_at(&self) -> Option<usize> {
        self.zero_at
    }
}

/// What the weights at every origin of one filtered prediction are computed
/// from: the policy, the parameter source, the filter's stops and each
/// draw's filter.
#[derive(Debug, Clone)]
pub(crate) struct DrawRatios {
    policy: ParameterUpdate,
    source: TreatmentKind,
    /// The time of each stop.
    stops: Vec<f64>,
    /// Per stop: whether it lies after the training extent.
    after_training: Vec<bool>,
    /// Per stop: whether a row with a value ends there after the training
    /// extent, so that the filter assimilates information after the training
    /// rows there.
    updates: Vec<bool>,
    /// In the order of the draw selection.
    draws: Vec<DrawFilter>,
    chains: Vec<ChainIndex>,
}

impl DrawRatios {
    /// The ratios of `draws`, draw `i` from chain `chains[i]`, filtered over
    /// the stops `stops`, of which those in `updates` assimilate a row with a
    /// value; `training_extent` is T. Refuses lengths that disagree, and a
    /// zero-likelihood stop at or before T.
    pub(crate) fn new(
        policy: ParameterUpdate,
        source: TreatmentKind,
        stops: Vec<f64>,
        training_extent: f64,
        updates: Vec<bool>,
        draws: Vec<DrawFilter>,
        chains: Vec<ChainIndex>,
    ) -> Result<Self, String> {
        let after_training: Vec<bool> =
            stops.iter().map(|&t| t > training_extent + sim::time::TIME_TIE_EPS).collect();
        if updates.len() != stops.len() || chains.len() != draws.len() {
            return Err("internal error: the draws' weights were given inputs of different lengths".into());
        }
        for (m, d) in draws.iter().enumerate() {
            if d.increments.len() != stops.len() {
                return Err(format!("internal error: draw {m}'s filter has {} increments for {} stops", d.increments.len(), stops.len()));
            }
            if let Some(c) = d.zero_at {
                if !after_training[c] {
                    return Err(format!("internal error: draw {m} is held at weight zero from a training stop"));
                }
            }
        }
        if let Some(s) = updates.iter().zip(&after_training).position(|(&u, &a)| u && !a) {
            return Err(format!("internal error: the stop at t = {} updates the weights and is no later than the training rows", stops[s]));
        }
        Ok(DrawRatios { policy, source, stops, after_training, updates, draws, chains })
    }


    /// Each draw's log importance ratio for a prediction made after the
    /// first `n` stops were assimilated: the sum of its increments at those
    /// of them after T, or `−∞` from a zero-likelihood stop among them on.
    pub(crate) fn log_ratios_after(&self, n: usize) -> Vec<f64> {
        self.draws
            .iter()
            .map(|d| match d.zero_at {
                Some(c) if c < n => f64::NEG_INFINITY,
                _ => (0..n).filter(|&s| self.after_training[s]).map(|s| d.increments[s]).sum(),
            })
            .collect()
    }

    /// The weights in force for a prediction made after the first `n` stops
    /// were assimilated. Refused when every draw's ratio is zero, and when
    /// the ratios cannot be smoothed.
    pub(crate) fn weights_after(&self, n: usize) -> Result<WeightsAt, String> {
        if self.source == TreatmentKind::PlugIn {
            return Ok(WeightsAt::Point);
        }
        if !self.updates[..n].iter().any(|&u| u) {
            return Ok(WeightsAt::Equal);
        }
        if self.policy == ParameterUpdate::Fixed {
            return Ok(WeightsAt::Fixed);
        }
        let last = self.stops[n - 1];
        match smooth(self.log_ratios_after(n), &self.chains) {
            Ok(w) => Ok(WeightsAt::Reweighted(Arc::new(w))),
            Err(WeightsError::NoPositiveWeight) => Err(format!(
                "every one of the {} posterior draws' filters gave a row after the training rows zero likelihood by \
                 t = {}, so no draw has weight left to predict the rows after it from. Rerun with more particles \
                 (--particles), or with --parameter-update fixed to predict from equal weights.",
                self.draws.len(),
                crate::quantile::fmt_time(last)
            )),
            Err(WeightsError::UnequalChainLengths { chain, expected, found }) => Err(format!(
                "the draws reweighted by the rows after the training rows are read as chains of equal length, as \
                 loo reads them, and the draw selection took {expected} draws from the first chain and {found} from \
                 chain {chain}. Choose --n-draws so the chains give equal numbers of draws (a multiple of the \
                 number of chains that divides the posterior's draws evenly), or pass --parameter-update fixed."
            )),
            Err(e) => Err(format!("internal error: the draws' weights after t = {}: {e:?}", crate::quantile::fmt_time(last))),
        }
    }

    /// The weights in force at each stop's prediction, which is made after
    /// the stops before it were assimilated. The weights change only after a
    /// stop that updates them (a zero-likelihood stop is one), so they are
    /// computed once per such stop and shared.
    pub(crate) fn per_stop(&self) -> Result<Vec<WeightsAt>, String> {
        let mut out: Vec<WeightsAt> = Vec::with_capacity(self.stops.len());
        for n in 0..self.stops.len() {
            let w = match out.last() {
                Some(prev) if !self.updates[n - 1] => prev.clone(),
                _ => self.weights_after(n)?,
            };
            out.push(w);
        }
        Ok(out)
    }

}

/// What a prediction records of its draws' weights: the policy, whether
/// conditioning rows after the training rows updated (or, under `fixed`,
/// would have updated) the weights at some origin, and each reweighted
/// origin's weights, in origin order.
#[derive(Debug, Clone)]
pub(crate) struct WeightsRecord {
    policy: ParameterUpdate,
    /// Some origin's weights are [`WeightsAt::Fixed`] or
    /// [`WeightsAt::Reweighted`].
    updated: bool,
    origins: Vec<(f64, Arc<ImportanceWeights>)>,
    /// Per draw, in the order of the draw selection: its `chain` and `draw`
    /// cells, its numbers in the fit's `draws.tsv`.
    keys: Vec<(String, String)>,
    /// The fewest draws any chain gives the selection.
    min_chain_draws: usize,
}

impl WeightsRecord {
    /// The record of a prediction under `policy` whose predictions were made
    /// from `origins`, each at the weights beside it; `keys` and `chains`
    /// name each draw.
    pub(crate) fn of<'a>(
        policy: ParameterUpdate,
        origins: impl IntoIterator<Item = (f64, &'a WeightsAt)>,
        keys: Vec<(String, String)>,
        chains: &[ChainIndex],
    ) -> Self {
        let mut record = WeightsRecord { policy, updated: false, origins: Vec::new(), keys, min_chain_draws: 0 };
        let mut per_chain: std::collections::BTreeMap<ChainIndex, usize> = std::collections::BTreeMap::new();
        for c in chains {
            *per_chain.entry(*c).or_default() += 1;
        }
        record.min_chain_draws = per_chain.values().copied().min().unwrap_or(0);
        for (origin, w) in origins {
            match w {
                WeightsAt::Fixed => record.updated = true,
                WeightsAt::Reweighted(iw) => {
                    record.updated = true;
                    let seen = record.origins.iter().any(|(o, _)| (o - origin).abs() <= crate::OBS_SNAP_EPS);
                    if !seen {
                        record.origins.push((origin, Arc::clone(iw)));
                    }
                }
                WeightsAt::Equal | WeightsAt::Point => {}
            }
        }
        record.origins.sort_by(|a, b| a.0.total_cmp(&b.0));
        record
    }

    /// Whether some origin is reweighted, and so `weights.tsv` is written.
    pub(crate) fn has_weights(&self) -> bool {
        !self.origins.is_empty()
    }

    /// The reweighted origins whose weights are marked unreliable.
    pub(crate) fn n_unreliable(&self) -> usize {
        self.origins.iter().filter(|(_, w)| *w.diagnostics().reliability() != Reliability::Reliable).count()
    }

    /// `weights.tsv`: one row per reweighted origin and draw, `origin`,
    /// `chain`, `draw`, `log_ratio` (`-inf` for a zero ratio) and the
    /// smoothed, normalised `weight`, every number written in full so that a
    /// recomputation reproduces the file byte for byte.
    pub(crate) fn tsv(&self) -> String {
        let mut out = String::from("origin\tchain\tdraw\tlog_ratio\tweight\n");
        for (origin, w) in &self.origins {
            let origin = crate::quantile::fmt_time(*origin);
            for ((lr, wt), (chain, draw)) in w.log_ratios().iter().zip(w.weights()).zip(&self.keys) {
                out.push_str(&format!("{origin}\t{chain}\t{draw}\t{lr}\t{wt}\n"));
            }
        }
        out
    }

    /// The manifest's `draw_weights` record: the policy, whether the
    /// parameters were updated, the file of the weights, and each reweighted
    /// origin's diagnostics.
    pub(crate) fn manifest(&self, file: Option<&str>) -> serde_json::Value {
        let mut labels: Vec<&str> = Vec::new();
        if self.updated && self.policy == ParameterUpdate::Fixed {
            labels.push(PARAMETERS_NOT_UPDATED);
        }
        serde_json::json!({
            "parameter_update": self.policy,
            "updated_after_training": self.updated && self.policy == ParameterUpdate::ImportanceReweight,
            "file": file,
            "labels": labels,
            "origins": self.origins.iter().map(|(o, w)| self.origin_record(*o, w)).collect::<Vec<_>>(),
        })
    }

    fn origin_record(&self, origin: f64, w: &ImportanceWeights) -> serde_json::Value {
        let d = w.diagnostics();
        let n_positive = d.n_draws() - d.n_zero_ratio();
        let reasons: Vec<&str> = match d.reliability() {
            Reliability::Reliable => Vec::new(),
            Reliability::Unreliable(why) => why.iter().map(|r| why_name(*r)).collect(),
        };
        let r_eff_reason = d.r_eff_unavailable().map(|why| match why {
            WhyNoEss::ShortSplitChains | WhyNoEss::TooFewIterations => format!(
                "a chain gives {} draws to the selection, fewer than the 12 an autocorrelation of the ratios \
                 needs; pass more draws (--n-draws)",
                self.min_chain_draws
            ),
            WhyNoEss::NotFiniteOrConstant => "the ratios do not vary within the chains".to_string(),
            WhyNoEss::NegativeLagOnePair | WhyNoEss::Capped => {
                "the estimate of the ratios' autocorrelation reached a fixed bound".to_string()
            }
        });
        serde_json::json!({
            "origin": origin,
            "n_draws": d.n_draws(),
            "n_zero_ratio": d.n_zero_ratio(),
            "zero_ratio_fraction": d.n_zero_ratio() as f64 / d.n_draws() as f64,
            "zero_ratio": "the draws whose filter gave a row after the training rows zero likelihood, held at weight \
                           0; reported apart from each row's surviving_mass, which counts particles whose \
                           simulation step failed",
            "n_positive": n_positive,
            "n_smoothed": d.n_smoothed(),
            "tail_len": d.tail_len(),
            "khat": d.khat(),
            "khat_threshold": (n_positive >= 10).then(|| d.threshold()),
            "r_eff": d.r_eff(),
            "r_eff_not_estimable": r_eff_reason,
            "kish_ess": d.kish_ess(),
            "psis_ess": d.psis_ess(),
            "reliability": if reasons.is_empty() { "reliable" } else { "unreliable" },
            "reasons": reasons,
        })
    }
}

/// The label a prediction under `--parameter-update fixed` carries where
/// conditioning rows after the training rows have values.
pub(crate) const PARAMETERS_NOT_UPDATED: &str =
    "the parameters were not updated: under --parameter-update fixed every draw keeps equal weight after the rows \
     after the training rows";

/// The name a manifest gives a reason weights are unreliable.
fn why_name(why: WhyUnreliable) -> &'static str {
    match why {
        WhyUnreliable::KhatAboveThreshold => "khat_above_threshold",
        WhyUnreliable::KhatNotEstimable => "khat_not_estimable",
        WhyUnreliable::FewerThanTenDraws => "fewer_than_ten_draws",
        WhyUnreliable::RelativeEfficiencyNotEstimable => "relative_efficiency_not_estimable",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: f64 = 14.0;
    /// Stops at 7, 14, 21, 28 and 35: two training stops, then three after
    /// the training rows.
    const STOPS: [f64; 5] = [7.0, 14.0, 21.0, 28.0, 35.0];
    const AFTER: [bool; 5] = [false, false, true, true, true];
    use ParameterUpdate::{Fixed, ImportanceReweight as Reweight};
    use TreatmentKind::{PlugIn, Posterior};

    /// `n` draws over [`STOPS`] in two chains of equal length, draw m with
    /// increment `-(m + 1) · 0.1 · (s + 1)` at stop s, and each draw of
    /// `zeros` giving the row at the stop beside it zero likelihood.
    fn ratios(policy: ParameterUpdate, source: TreatmentKind, updates: [bool; 5], n: usize, zeros: &[(usize, usize)]) -> Result<DrawRatios, String> {
        let draws = (0..n)
            .map(|m| {
                let mut inc: Vec<f64> = (0..5).map(|s| -((m + 1) as f64) * 0.1 * (s + 1) as f64).collect();
                let zero = zeros.iter().find(|(d, _)| *d == m).map(|(_, s)| *s);
                if let Some(s) = zero {
                    inc[s] = f64::NEG_INFINITY;
                }
                DrawFilter::new(inc, zero)
            })
            .collect();
        let chains = (0..n).map(|m| ChainIndex(m * 2 / n)).collect();
        DrawRatios::new(policy, source, STOPS.to_vec(), T, updates.to_vec(), draws, chains)
    }

    /// The table "Which predictions it changes": a one-step prediction of a
    /// training row and of the first row after the training rows has equal
    /// weights, and each later row's weights are reweighted under `reweight`
    /// and `Fixed` under `fixed`; a parameter point is `Point` under both.
    /// Free-forward and a forecast from the training end take
    /// [`WeightsAt::of`]: equal, or a point.
    #[test]
    fn each_one_step_row_has_the_weights_of_the_table() {
        for (policy, later) in [(Reweight, "reweighted"), (Fixed, "fixed")] {
            let w = ratios(policy, Posterior, AFTER, 20, &[]).unwrap().per_stop().unwrap();
            assert_eq!(w[0], WeightsAt::Equal, "the first training row");
            assert_eq!(w[1], WeightsAt::Equal, "a training row");
            assert_eq!(w[2], WeightsAt::Equal, "the first row after the training rows");
            for (s, w) in w.iter().enumerate().skip(3) {
                let kind = match w {
                    WeightsAt::Reweighted(_) => "reweighted",
                    WeightsAt::Fixed => "fixed",
                    other => panic!("{policy:?}, stop {s}: {other:?}"),
                };
                assert_eq!(kind, later, "{policy:?}, stop {s}");
            }
            let point = ratios(policy, PlugIn, AFTER, 20, &[]).unwrap().per_stop().unwrap();
            assert!(point.iter().all(|w| *w == WeightsAt::Point), "{policy:?}: {point:?}");
        }
        assert_eq!(WeightsAt::of(Posterior, false), WeightsAt::Equal);
        assert_eq!(WeightsAt::of(PlugIn, false), WeightsAt::Point);
    }

    /// Rows after the training rows that are all `NA` assimilate nothing: no
    /// update occurred, and the weights stay equal under both policies.
    #[test]
    fn rows_after_the_training_rows_that_are_all_na_leave_the_weights_equal() {
        for policy in [Reweight, Fixed] {
            let r = ratios(policy, Posterior, [false; 5], 20, &[]).unwrap();
            let w = r.per_stop().unwrap();
            assert!(w.iter().all(|w| *w == WeightsAt::Equal), "{policy:?}");
            for n in 0..=5 {
                assert_eq!(r.weights_after(n).unwrap(), WeightsAt::Equal, "{policy:?}, after {n} stops");
            }
        }
    }

    /// A draw's log ratio after n stops is the sum of its increments at the
    /// stops after T among them, and the weights are those ratios smoothed.
    #[test]
    fn the_ratio_is_the_sum_of_the_increments_after_the_training_rows() {
        let r = ratios(Reweight, Posterior, AFTER, 20, &[]).unwrap();
        let lr = r.log_ratios_after(4);
        for (m, x) in lr.iter().enumerate() {
            let want = -((m + 1) as f64) * 0.1 * 3.0 + -((m + 1) as f64) * 0.1 * 4.0;
            assert_eq!(x.to_bits(), want.to_bits(), "draw {m}: {x} vs {want}");
        }
        let WeightsAt::Reweighted(w) = r.weights_after(4).unwrap() else { panic!() };
        assert_eq!(w.log_ratios(), lr.as_slice());
        assert!(w.weights().windows(2).all(|p| p[0] >= p[1]), "a higher ratio, no lower a weight: {:?}", w.weights());
    }

    /// A draw whose filter gave a row after T zero likelihood has ratio zero
    /// and weight exactly zero at every later origin, smoothing included; its
    /// weight before that row is positive; the zero-ratio draws are counted.
    #[test]
    fn a_zero_likelihood_holds_the_draw_at_weight_zero_after_it() {
        let r = ratios(Reweight, Posterior, AFTER, 40, &[(3, 2), (30, 3)]).unwrap();
        let w = r.per_stop().unwrap();
        let weight = |s: usize, m: usize| match &w[s] {
            WeightsAt::Reweighted(iw) => iw.weights()[m],
            other => panic!("stop {s}: {other:?}"),
        };
        assert!(weight(3, 30) > 0.0, "before its zero the draw has weight");
        for s in [3, 4] {
            assert_eq!(weight(s, 3).to_bits(), 0.0_f64.to_bits(), "stop {s}");
        }
        assert_eq!(weight(4, 30).to_bits(), 0.0_f64.to_bits());
        let WeightsAt::Reweighted(iw) = &w[4] else { panic!() };
        assert_eq!(iw.diagnostics().n_zero_ratio(), 2);
        assert_eq!(iw.log_ratios()[3], f64::NEG_INFINITY);
        let sum: f64 = iw.weights().iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "{sum}");
    }

    /// Every draw at weight zero is refused, naming the time and the remedy;
    /// nothing reverts to equal weights.
    #[test]
    fn every_draw_at_weight_zero_is_refused() {
        let zeros: Vec<(usize, usize)> = (0..12).map(|m| (m, 2 + m % 2)).collect();
        let r = ratios(Reweight, Posterior, AFTER, 12, &zeros).unwrap();
        assert!(matches!(r.weights_after(3).unwrap(), WeightsAt::Reweighted(_)), "draws are left after the first stop");
        let err = r.weights_after(4).unwrap_err();
        assert!(err.contains("every one of the 12 posterior draws") && err.contains("t = 28"), "{err}");
        assert!(r.per_stop().is_err());
    }

    /// Fewer than ten draws are reweighted and marked unreliable with no k̂,
    /// whether or not their ratios are equal.
    #[test]
    fn fewer_than_ten_draws_are_reweighted_and_unreliable() {
        let WeightsAt::Reweighted(w) = ratios(Reweight, Posterior, AFTER, 6, &[]).unwrap().weights_after(4).unwrap() else {
            panic!("fewer than ten draws are still reweighted")
        };
        assert_eq!(w.diagnostics().khat(), None);
        let Reliability::Unreliable(why) = w.diagnostics().reliability() else { panic!() };
        assert!(why.contains(&WhyUnreliable::FewerThanTenDraws), "{why:?}");
        assert_eq!(WeightsAt::Reweighted(w.clone()).reliable(), Some(false));
    }

    /// Chains that give the selection different numbers of draws are refused
    /// with the counts and the remedies.
    #[test]
    fn chains_of_unequal_length_are_refused() {
        let draws = (0..5).map(|_| DrawFilter::new(vec![-1.0; 5], None)).collect();
        let chains = [0, 0, 0, 1, 1].map(ChainIndex).to_vec();
        let r = DrawRatios::new(Reweight, Posterior, STOPS.to_vec(), T, AFTER.to_vec(), draws, chains).unwrap();
        let err = r.weights_after(4).unwrap_err();
        assert!(err.contains("took 3 draws from the first chain and 2 from chain 1") && err.contains("--n-draws"), "{err}");
    }

    /// A zero likelihood at a training stop is no ratio, and an update at a
    /// training stop is no update: both are internal errors.
    #[test]
    fn a_training_stop_neither_updates_nor_zeroes_the_weights() {
        assert!(ratios(Reweight, Posterior, AFTER, 4, &[(1, 1)]).unwrap_err().contains("training stop"));
        assert!(ratios(Reweight, Posterior, [false, true, true, true, true], 4, &[]).unwrap_err().contains("no later than the training rows"));
    }
}
