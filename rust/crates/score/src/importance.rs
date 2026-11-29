//! Importance weights of posterior draws, Pareto-smoothed, with the
//! diagnostics that say whether they can be relied on.
//!
//! A prediction made after more rows have been observed than the fit was
//! trained on can reweight the fit's draws θ₁, …, θ_S towards the posterior
//! given those rows: draw m gets a weight proportional to the importance
//! ratio p(y_C | y_train, θ_m), the probability it gave the new rows y_C. The
//! raw ratios have a heavy right tail whenever the new rows are informative,
//! so [`ImportanceWeights`] Pareto-smooths them ([`crate::psis`], a port of
//! loo 2.10.1 and posterior 1.8.1) and reports the diagnostics of Vehtari,
//! Simpson, Gelman, Yao and Gabry (2024), "Pareto smoothed importance
//! sampling", _Journal of Machine Learning Research_ 25(72): the shape k̂
//! of the tail, its threshold, and the effective sample size of the weights.
//!
//! The design, and what a caller does with weights marked unreliable, is in
//! `docs/dev/proposals/2026-11-28-prediction-requests.md` ("Parameter
//! treatment").

use crate::convergence::ChainIndex;
use crate::psis::{
    khat_threshold, normalised_weights, psis, relative_eff, tail_length, DrawChains, WeightsError,
};
use crate::weighted::{WeightError, Weights};

/// The importance weights of a set of posterior draws: per draw, the log
/// importance ratio it was given and its Pareto-smoothed weight, normalised
/// to sum to 1, with the diagnostics of the smoothing.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportanceWeights {
    log_ratios: Vec<f64>,
    weights: Vec<f64>,
    diagnostics: WeightDiagnostics,
}

/// How far a set of importance weights can be relied on.
///
/// It reports two effective sample sizes, neither of which is the MCMC
/// effective sample size of a parameter that a fit reports
/// ([`ParamConvergence::ess_bulk`](crate::convergence::ParamConvergence::ess_bulk)):
/// [`kish_ess`](Self::kish_ess) measures how concentrated the weights are,
/// and [`psis_ess`](Self::psis_ess) discounts it further for the dependence
/// between draws of one chain.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightDiagnostics {
    khat: Option<f64>,
    threshold: f64,
    kish_ess: f64,
    r_eff: f64,
    psis_ess: f64,
    reliability: Reliability,
}

/// Whether the weights can be relied on, and if not, why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reliability {
    /// k̂ was estimated and is at or below the threshold. A diagnostic that
    /// could not be computed never gives `Reliable`.
    Reliable,
    /// One reason or more; the list is never empty.
    Unreliable(Vec<WhyUnreliable>),
}

/// A reason importance weights cannot be relied on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhyUnreliable {
    /// k̂ is above [`WeightDiagnostics::threshold`]: the weights' estimates
    /// converge too slowly to be trusted at this number of draws. Above 1
    /// the ratios' distribution may have no mean.
    KhatAboveThreshold,
    /// The tail of the ratios could not be fitted, because it is shorter than
    /// five draws, its values are all equal, or the fit returned no k̂. The
    /// weights are the ratios, normalised, without smoothing.
    KhatNotEstimable,
    /// There are fewer than 10 draws, too few for k̂ to mean anything,
    /// whatever their ratios; k̂ is not reported, and the weights are the
    /// ratios, normalised.
    FewerThanTenDraws,
}

/// The smallest number of draws at which k̂ is reported.
const MIN_DRAWS_FOR_KHAT: usize = 10;

impl ImportanceWeights {
    /// Smooths and normalises the importance weights of draws whose log
    /// importance ratios are `log_ratios`, draw `i` coming from chain
    /// `chain_of_draw[i]`.
    ///
    /// The weights are loo's `psis()` with `r_eff` from `relative_eff()`
    /// ([`crate::psis`]), normalised as loo's `weights()` normalises them;
    /// where the relative efficiency cannot be estimated, `r_eff` is 1, as
    /// loo's `psis()` takes it to be. Within a chain, draws are taken to be in
    /// the order the chain visited them. The diagnostics follow these rules,
    /// in order:
    ///
    /// - fewer than 10 draws: no k̂, `Unreliable(FewerThanTenDraws)`, whatever
    ///   the ratios, one draw included;
    /// - a tail that cannot be fitted: no k̂, `Unreliable(KhatNotEstimable)`;
    /// - k̂ above the threshold: `Unreliable(KhatAboveThreshold)`;
    /// - otherwise, k̂ at or below the threshold: `Reliable`.
    ///
    /// Ratios that happen to be equal take the same path. Equal ratios in a
    /// sample do not show that the ratio function is constant, and from 10
    /// draws on their tail is constant, so k̂ is not estimable: the weights are
    /// equal and the result is `Unreliable(KhatNotEstimable)`.
    ///
    /// A caller that knows no parameter update took place, such as one whose
    /// conditioning rows carry no likelihood information, does not construct
    /// `ImportanceWeights`; it records equal weights by other means.
    ///
    /// Refused: no draws; a log ratio that is not finite, naming the first
    /// such draw (a ratio of zero, log `−∞`, has no weight a prediction can
    /// use); an arrangement of a different number of draws, or with chains of
    /// different lengths; and a weight that comes out not finite.
    pub fn from_log_ratios(
        log_ratios: Vec<f64>,
        chain_of_draw: &[ChainIndex],
    ) -> Result<Self, WeightsError> {
        if log_ratios.is_empty() {
            return Err(WeightsError::NoDraws);
        }
        if chain_of_draw.len() != log_ratios.len() {
            return Err(WeightsError::ChainCountMismatch {
                draws: log_ratios.len(),
                chain_entries: chain_of_draw.len(),
            });
        }
        if let Some((draw, value)) =
            log_ratios.iter().copied().enumerate().find(|(_, x)| !x.is_finite())
        {
            return Err(WeightsError::NonFiniteLogRatio { draw, value });
        }
        let chains = DrawChains::new(chain_of_draw)?;

        let s = log_ratios.len();
        let r_eff = relative_eff(&log_ratios, &chains).unwrap_or(1.0);
        let smoothed = psis(&log_ratios, tail_length(s, r_eff))?;
        let weights = normalised_weights(smoothed.log_weights());
        if let Some(draw) = weights.iter().position(|w| !w.is_finite()) {
            return Err(WeightsError::NonFiniteWeight { draw });
        }
        let kish_ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let threshold = khat_threshold(s);

        let k = smoothed.pareto_k();
        let (khat, reliability) = if s < MIN_DRAWS_FOR_KHAT {
            (None, Reliability::Unreliable(vec![WhyUnreliable::FewerThanTenDraws]))
        } else if !k.is_finite() {
            (None, Reliability::Unreliable(vec![WhyUnreliable::KhatNotEstimable]))
        } else if k > threshold {
            (Some(k), Reliability::Unreliable(vec![WhyUnreliable::KhatAboveThreshold]))
        } else {
            (Some(k), Reliability::Reliable)
        };

        let diagnostics = WeightDiagnostics {
            khat,
            threshold,
            kish_ess,
            r_eff,
            psis_ess: kish_ess * r_eff,
            reliability,
        };
        Ok(Self { log_ratios, weights, diagnostics })
    }

    /// Per draw, in input order: the log importance ratio given to the
    /// constructor.
    pub fn log_ratios(&self) -> &[f64] {
        &self.log_ratios
    }

    /// Per draw, in input order: the Pareto-smoothed weight, normalised to
    /// sum to 1 (up to rounding). Every weight is finite and none exceeds
    /// what the largest raw ratio would give.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The diagnostics of the smoothing.
    pub fn diagnostics(&self) -> &WeightDiagnostics {
        &self.diagnostics
    }
}

/// The draw weights of a weighted prediction, from the smoothed weights:
/// [`Weights::new`] on [`ImportanceWeights::weights`], which checks them and
/// keeps every value as it is.
///
/// The smoothed weights are exponentials divided by their sum, which leaves
/// their sum within (3S/2)·ε of one, inside the tolerance [`Weights::new`]
/// applies ([`WEIGHT_SUM_TOLERANCE_PER_SAMPLE`](crate::weighted::WEIGHT_SUM_TOLERANCE_PER_SAMPLE)
/// derives both), so weights built by
/// [`ImportanceWeights::from_log_ratios`] are accepted. The conversion still
/// returns the check's error rather than assume it.
impl TryFrom<&ImportanceWeights> for Weights {
    type Error = WeightError;

    fn try_from(iw: &ImportanceWeights) -> Result<Self, WeightError> {
        Weights::new(iw.weights.clone())
    }
}

impl WeightDiagnostics {
    /// The estimated shape k̂ of the generalized Pareto distribution fitted
    /// to the largest ratios (Vehtari et al. 2024, section 3). `None` where
    /// there are fewer than 10 draws and where the tail could not be fitted,
    /// equal ratios included; [`reliability`](Self::reliability) says which.
    pub fn khat(&self) -> Option<f64> {
        self.khat
    }

    /// The largest k̂ at which the weights are reliable for this number of
    /// draws S, min(1 − 1/log₁₀ S, 0.7) (loo's `ps_khat_threshold`;
    /// Vehtari et al. 2024, Algorithm 1). It is 0.5 at S = 100, about 0.57
    /// at S = 200 and 0.7 from S = 2000 on.
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// The Kish effective sample size of the normalised weights, 1/Σ w̃²
    /// (Vehtari et al. 2024, Eq. 8): S for equal weights, 1 when one draw
    /// carries all the weight. It measures only how concentrated the weights
    /// are, and takes the draws to be independent.
    pub fn kish_ess(&self) -> f64 {
        self.kish_ess
    }

    /// The relative efficiency of the draws: the effective sample size for
    /// the mean of the reciprocal ratios, over the draws arranged by chain,
    /// divided by S ([`crate::psis::relative_eff`]); 1 where it cannot be
    /// estimated. One value describes every quantity computed from the
    /// weights, which is an approximation, as it is in loo: the dependence
    /// between draws differs from one function of the draws to another.
    pub fn r_eff(&self) -> f64 {
        self.r_eff
    }

    /// The effective sample size of the weights allowing for the dependence
    /// between draws of a chain, [`kish_ess`](Self::kish_ess) ×
    /// [`r_eff`](Self::r_eff), as loo's `psis_n_eff` computes it and with the
    /// approximation `r_eff` carries.
    pub fn psis_ess(&self) -> f64 {
        self.psis_ess
    }

    /// Whether the weights can be relied on.
    pub fn reliability(&self) -> &Reliability {
        &self.reliability
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_chain(n: usize) -> Vec<ChainIndex> {
        vec![ChainIndex(0); n]
    }

    /// A deterministic spread of `n` log ratios with no ties: the normal
    /// quantiles at (i + 0.5)/n.
    fn spread(n: usize) -> Vec<f64> {
        (0..n).map(|i| numerics::normal_quantile((i as f64 + 0.5) / n as f64)).collect()
    }

    /// Equal realised ratios do not show that the ratio function is constant:
    /// from 10 draws on they take the ordinary path, where a constant tail
    /// leaves k̂ not estimable, and the weights are equal and finite.
    #[test]
    fn equal_log_ratios_give_equal_weights_and_no_diagnostic() {
        for n in [10, 15, 20, 21, 25, 26, 50, 400, 1000] {
            for value in [-7.5, 0.0, 812.25, -1.0e4] {
                let iw = ImportanceWeights::from_log_ratios(vec![value; n], &one_chain(n)).unwrap();
                let w0 = iw.weights()[0];
                assert!(w0.is_finite(), "n = {n}, {value}: weight {w0}");
                assert!(iw.weights().iter().all(|w| *w == w0), "n = {n}, {value}: not equal");
                assert_eq!(w0, 1.0 / n as f64, "n = {n}, {value}");
                let d = iw.diagnostics();
                assert_eq!(d.khat(), None, "n = {n}, {value}");
                assert_eq!(
                    d.reliability(),
                    &Reliability::Unreliable(vec![WhyUnreliable::KhatNotEstimable]),
                    "n = {n}, {value}"
                );
            }
        }
    }

    /// Between 10 and 20 draws loo's tail is shorter than five, so no tail
    /// is fitted and the weights are the raw ratios, normalised.
    #[test]
    fn a_tail_too_short_to_fit_leaves_the_ratios_unsmoothed() {
        let lr = spread(15);
        let iw = ImportanceWeights::from_log_ratios(lr.clone(), &one_chain(15)).unwrap();
        let total: f64 = lr.iter().map(|x| x.exp()).sum();
        for (w, x) in iw.weights().iter().zip(&lr) {
            assert!((w - x.exp() / total).abs() < 1e-15, "weight {w} is not the raw ratio");
        }
        let d = iw.diagnostics();
        assert_eq!(d.khat(), None);
        assert_eq!(d.reliability(), &Reliability::Unreliable(vec![WhyUnreliable::KhatNotEstimable]));
    }

    /// A tail of tied values cannot be fitted: loo leaves it unsmoothed.
    #[test]
    fn a_constant_tail_is_not_estimable() {
        let mut lr = spread(70);
        lr.extend([4.0; 30]);
        let iw = ImportanceWeights::from_log_ratios(lr, &one_chain(100)).unwrap();
        let d = iw.diagnostics();
        assert_eq!(d.khat(), None);
        assert_eq!(d.reliability(), &Reliability::Unreliable(vec![WhyUnreliable::KhatNotEstimable]));
    }

    /// Fewer than 10 draws are unreliable whatever their ratios, equal ones
    /// and a single draw included.
    #[test]
    fn fewer_than_ten_draws_are_unreliable_with_no_khat() {
        for n in 1..10 {
            for lr in [spread(n), vec![-3.0; n]] {
                let iw = ImportanceWeights::from_log_ratios(lr.clone(), &one_chain(n)).unwrap();
                let d = iw.diagnostics();
                assert_eq!(d.khat(), None, "n = {n}, {lr:?}");
                assert_eq!(
                    d.reliability(),
                    &Reliability::Unreliable(vec![WhyUnreliable::FewerThanTenDraws]),
                    "n = {n}, {lr:?}"
                );
                let sum: f64 = iw.weights().iter().sum();
                assert!((sum - 1.0).abs() < 1e-14, "n = {n}: weights sum to {sum}");
            }
        }
    }

    /// Ratios whose logarithms are exponential with mean 1.5 are Pareto with
    /// shape k = 1.5, far above the threshold at S = 1000 (0.7).
    #[test]
    fn a_heavy_tail_is_above_the_threshold() {
        let n = 1000;
        let lr: Vec<f64> = (0..n).map(|i| -1.5 * (1.0 - (i as f64 + 0.5) / n as f64).ln()).collect();
        let iw = ImportanceWeights::from_log_ratios(lr, &one_chain(n)).unwrap();
        let d = iw.diagnostics();
        let k = d.khat().expect("k̂ estimated");
        assert!(k > 1.0 && k > d.threshold(), "k̂ = {k}, threshold {}", d.threshold());
        assert_eq!(d.reliability(), &Reliability::Unreliable(vec![WhyUnreliable::KhatAboveThreshold]));
    }

    #[test]
    fn a_light_tail_is_reliable() {
        let n = 1000;
        let lr = spread(n);
        let iw = ImportanceWeights::from_log_ratios(lr, &one_chain(n)).unwrap();
        let d = iw.diagnostics();
        let k = d.khat().expect("k̂ estimated");
        assert!(k <= d.threshold(), "k̂ = {k}");
        assert_eq!(d.reliability(), &Reliability::Reliable);
        assert!((d.psis_ess() - d.kish_ess() * d.r_eff()).abs() <= 1e-12 * d.psis_ess());
    }

    #[test]
    fn a_non_finite_log_ratio_is_refused_by_draw() {
        for bad in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            let mut lr = spread(40);
            lr[17] = bad;
            let err = ImportanceWeights::from_log_ratios(lr, &one_chain(40)).unwrap_err();
            match err {
                WeightsError::NonFiniteLogRatio { draw, value } => {
                    assert_eq!(draw, 17);
                    assert!(value.is_nan() == bad.is_nan() && (bad.is_nan() || value == bad));
                }
                other => panic!("{bad}: refused as {other:?}"),
            }
        }
    }

    /// The smoothed weights become the draw weights of a weighted prediction
    /// unchanged: the conversion checks them and keeps every value bit for
    /// bit, so nothing re-normalises them on the way.
    #[test]
    fn smoothed_weights_convert_to_sample_weights_unchanged() {
        let heavy: Vec<f64> = (0..1000).map(|i| -1.5 * (1.0 - (i as f64 + 0.5) / 1000.0).ln()).collect();
        let mut dominant = spread(200);
        dominant[3] = 600.0;
        let cases = [
            spread(1),
            spread(9),
            spread(200),
            spread(5000).iter().map(|x| 40.0 * x - 800.0).collect(),
            heavy,
            dominant,
            vec![812.25; 200],
        ];
        for lr in cases {
            let n = lr.len();
            let iw = ImportanceWeights::from_log_ratios(lr, &one_chain(n)).unwrap();
            let w = Weights::try_from(&iw).unwrap_or_else(|e| panic!("n = {n}: refused: {e}"));
            let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(w.as_slice()), bits(iw.weights()), "n = {n}: the weights changed");
        }
    }

    #[test]
    fn no_draws_and_mismatched_chains_are_refused() {
        assert_eq!(ImportanceWeights::from_log_ratios(vec![], &[]).unwrap_err(), WeightsError::NoDraws);
        assert_eq!(
            ImportanceWeights::from_log_ratios(spread(4), &one_chain(3)).unwrap_err(),
            WeightsError::ChainCountMismatch { draws: 4, chain_entries: 3 }
        );
        let chains = [ChainIndex(0), ChainIndex(0), ChainIndex(1)];
        assert_eq!(
            ImportanceWeights::from_log_ratios(spread(3), &chains).unwrap_err(),
            WeightsError::UnequalChainLengths { chain: ChainIndex(1), expected: 2, found: 1 }
        );
    }
}
