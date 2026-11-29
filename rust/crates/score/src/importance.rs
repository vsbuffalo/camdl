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
//! A ratio of zero (a log ratio of `−∞`) is an admissible input: a particle
//! filter whose particles all give an observed row density zero estimates
//! the draw's likelihood as zero. Such a draw is held at weight exactly 0
//! outside the smoothing, and loo's smoothing runs on the S₊ draws whose
//! ratio is positive: the tail length, the k̂ threshold and the
//! fewer-than-ten rule all count S₊. The self-normalised estimate with the
//! zeros held at 0 is the estimate over the positive draws alone, so they
//! are the sample whose tail is fitted. This departs from loo's `psis()`,
//! which accepts `−∞` and smooths every draw. Run on all S draws, loo gives
//! a draw of ratio zero positive weight when its tail of M largest ratios
//! reaches into the zeros and the fit still succeeds: for S = 200 and
//! M = 40, from 161 to 169 zeros, where at 169 nine draws of ratio zero
//! carry 8.2% of the weight (loo 2.10.1; the `zeros_s200_n0_*_loo_all` rows
//! of `tests/fixtures/psis_loo_ref.tsv`). With the partition, each smoothing
//! is loo's on the positive ratios, and a draw of ratio zero can never
//! receive weight.
//!
//! The design, and what a caller does with weights marked unreliable, is in
//! `docs/dev/proposals/2026-11-28-prediction-requests.md` ("Parameter
//! treatment").

use crate::convergence::ChainIndex;
use crate::psis::{
    khat_threshold, normalised_weights, psis, relative_eff, tail_length, DrawChains, WeightsError,
    WhyNoEss,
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
    n_draws: usize,
    n_zero_ratio: usize,
    tail_len: usize,
    khat: Option<f64>,
    threshold: f64,
    kish_ess: f64,
    r_eff: Result<f64, WhyNoEss>,
    psis_ess: Option<f64>,
    reliability: Reliability,
}

/// Whether the weights can be relied on, and if not, why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reliability {
    /// k̂ was estimated and is at or below the threshold, and the relative
    /// efficiency was estimated. A diagnostic that could not be computed
    /// never gives `Reliable`.
    Reliable,
    /// Every reason that holds, one or more, in the order of
    /// [`ImportanceWeights::from_log_ratios`]'s rules; the list is never
    /// empty.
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
    /// There are fewer than 10 draws of positive ratio, too few for k̂ to
    /// mean anything, whatever their ratios; k̂ is not reported, and the
    /// weights are the positive ratios, normalised.
    FewerThanTenDraws,
    /// The relative efficiency of the draws could not be estimated
    /// ([`WeightDiagnostics::r_eff`] is `None`, and
    /// [`WeightDiagnostics::r_eff_unavailable`] says why), so the dependence
    /// between draws of a chain is unknown and no PSIS effective sample size
    /// is reported. The tail length is ⌈0.2 S₊⌉
    /// ([`crate::psis::tail_length`]).
    RelativeEfficiencyNotEstimable,
}

/// The smallest number of draws of positive ratio at which k̂ is reported.
const MIN_DRAWS_FOR_KHAT: usize = 10;

impl ImportanceWeights {
    /// Smooths and normalises the importance weights of draws whose log
    /// importance ratios are `log_ratios`, draw `i` coming from chain
    /// `chain_of_draw[i]`.
    ///
    /// A draw whose log ratio is `−∞` gets weight exactly 0 and is not
    /// smoothed (the module doc gives the reason). The S₊ draws of positive
    /// ratio are smoothed by loo's smoothing ([`crate::psis::psis`]) with
    /// the tail length ([`crate::psis::tail_length`]) that S₊ and the
    /// relative efficiency set, and normalised to sum to 1. The relative
    /// efficiency ([`crate::psis::relative_eff`]) is taken over all S
    /// draws, a ratio of zero entering as 0, and where it cannot be estimated
    /// it is reported as `None`, never replaced by 1. Within a chain, draws
    /// are taken to be in the order the chain visited them. Each of the
    /// following that holds adds its reason, in this order:
    ///
    /// 1. fewer than 10 draws of positive ratio: no k̂, `FewerThanTenDraws`,
    ///    whatever the ratios, one draw included;
    /// 2. otherwise, a tail that cannot be fitted: no k̂, `KhatNotEstimable`;
    /// 3. otherwise, k̂ above the threshold for S₊: `KhatAboveThreshold`;
    /// 4. a relative efficiency that cannot be estimated:
    ///    `RelativeEfficiencyNotEstimable`.
    ///
    /// With no reason the weights are `Reliable`. Ratios that happen to be
    /// equal take the same path. Equal ratios in a sample do not show that
    /// the ratio function is constant; from 10 draws on their tail is
    /// constant, so k̂ is not estimable, and when no ratio is zero the values
    /// are constant and have no ESS, so neither is `r_eff`: the weights are
    /// equal and both reasons are given.
    ///
    /// A caller that knows no parameter update took place, such as one whose
    /// conditioning rows carry no likelihood information, does not construct
    /// `ImportanceWeights`; it records equal weights by other means.
    ///
    /// Refused: no draws; a log ratio that is `NaN` or `+∞`, naming the first
    /// such draw; every log ratio `−∞`, so that every weight would be zero
    /// ([`WeightsError::NoPositiveWeight`]); an arrangement of a different
    /// number of draws, or with chains of different lengths; and a weight
    /// that comes out not finite.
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
            log_ratios.iter().copied().enumerate().find(|(_, x)| x.is_nan() || *x == f64::INFINITY)
        {
            return Err(WeightsError::NonFiniteLogRatio { draw, value });
        }
        let chains = DrawChains::new(chain_of_draw)?;

        let s = log_ratios.len();
        let positive: Vec<usize> = (0..s).filter(|&i| log_ratios[i] > f64::NEG_INFINITY).collect();
        if positive.is_empty() {
            return Err(WeightsError::NoPositiveWeight);
        }
        let s_pos = positive.len();
        let r_eff = relative_eff(&log_ratios, &chains);
        let tail_len = tail_length(s_pos, r_eff.ok());
        let positive_ratios: Vec<f64> = positive.iter().map(|&i| log_ratios[i]).collect();
        let smoothed = psis(&positive_ratios, tail_len)?;
        let mut weights = vec![0.0; s];
        for (&i, w) in positive.iter().zip(normalised_weights(smoothed.log_weights())) {
            weights[i] = w;
        }
        if let Some(draw) = weights.iter().position(|w| !w.is_finite()) {
            return Err(WeightsError::NonFiniteWeight { draw });
        }
        let kish_ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let threshold = khat_threshold(s_pos);

        let k = smoothed.pareto_k();
        let mut why = Vec::new();
        let khat = if s_pos < MIN_DRAWS_FOR_KHAT {
            why.push(WhyUnreliable::FewerThanTenDraws);
            None
        } else if !k.is_finite() {
            why.push(WhyUnreliable::KhatNotEstimable);
            None
        } else {
            if k > threshold {
                why.push(WhyUnreliable::KhatAboveThreshold);
            }
            Some(k)
        };
        if r_eff.is_err() {
            why.push(WhyUnreliable::RelativeEfficiencyNotEstimable);
        }
        let reliability =
            if why.is_empty() { Reliability::Reliable } else { Reliability::Unreliable(why) };

        let diagnostics = WeightDiagnostics {
            n_draws: s,
            n_zero_ratio: s - s_pos,
            tail_len,
            khat,
            threshold,
            kish_ess,
            r_eff,
            psis_ess: r_eff.ok().map(|r| kish_ess * r),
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
    /// what the largest raw ratio would give; a draw of ratio zero has
    /// weight exactly 0.0.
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
/// [`ImportanceWeights::from_log_ratios`] are accepted. A draw of ratio zero
/// becomes a sample of weight zero, which [`Weights`] admits. The conversion
/// still returns the check's error rather than assume it.
impl TryFrom<&ImportanceWeights> for Weights {
    type Error = WeightError;

    fn try_from(iw: &ImportanceWeights) -> Result<Self, WeightError> {
        Weights::new(iw.weights.clone())
    }
}

impl WeightDiagnostics {
    /// The number of draws S, zero-ratio draws included.
    pub fn n_draws(&self) -> usize {
        self.n_draws
    }

    /// The number of draws whose ratio is zero (log ratio `−∞`), each held
    /// at weight 0 outside the smoothing.
    pub fn n_zero_ratio(&self) -> usize {
        self.n_zero_ratio
    }

    /// The number S₊ of draws whose ratio is positive, the draws that were
    /// smoothed: [`n_draws`](Self::n_draws) −
    /// [`n_zero_ratio`](Self::n_zero_ratio). Never 0.
    pub fn n_smoothed(&self) -> usize {
        self.n_draws - self.n_zero_ratio
    }

    /// The number M of largest positive ratios offered to the tail fit,
    /// [`crate::psis::tail_length`] of S₊ and [`r_eff`](Self::r_eff). Below
    /// five no tail is fitted.
    pub fn tail_len(&self) -> usize {
        self.tail_len
    }

    /// The estimated shape k̂ of the generalized Pareto distribution fitted
    /// to the largest positive ratios (Vehtari et al. 2024, section 3).
    /// `None` where there are fewer than 10 draws of positive ratio and where
    /// the tail could not be fitted, equal ratios included;
    /// [`reliability`](Self::reliability) says which.
    pub fn khat(&self) -> Option<f64> {
        self.khat
    }

    /// The largest k̂ at which the weights are reliable for S₊ draws of
    /// positive ratio, min(1 − 1/log₁₀ S₊, 0.7) (loo's `ps_khat_threshold`;
    /// Vehtari et al. 2024, Algorithm 1). It is 0.5 at S₊ = 100, about 0.57
    /// at S₊ = 200 and 0.7 from S₊ = 2000 on. Below ten positive draws the
    /// formula's value has no meaning: it is 0 at ten, negative below, and
    /// −∞ at one draw. There no k̂ is estimated and the fewer-than-ten rule
    /// decides reliability ([`WhyUnreliable::FewerThanTenDraws`]).
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// The Kish effective sample size of the normalised weights, 1/Σ w̃²
    /// (Vehtari et al. 2024, Eq. 8): S₊ when every draw of positive ratio
    /// has the same weight, 1 when one draw carries all the weight. It measures only how concentrated the weights
    /// are, and takes the draws to be independent.
    pub fn kish_ess(&self) -> f64 {
        self.kish_ess
    }

    /// The relative efficiency of the draws: the MCMC effective sample size
    /// for the mean of the ratios, over the draws arranged by chain, divided
    /// by S ([`crate::psis::relative_eff`], whose doc says why the ratios
    /// and not their reciprocals). `None` where it cannot be estimated,
    /// which marks the weights `RelativeEfficiencyNotEstimable`.
    ///
    /// One value describes every quantity computed from these weights. loo
    /// keeps one `r_eff` per observation and pairs it with that
    /// observation's own estimate; one value for every summary is a coarser
    /// approximation, because the dependence between draws differs from one
    /// function of the draws to another.
    pub fn r_eff(&self) -> Option<f64> {
        self.r_eff.ok()
    }

    /// Why [`r_eff`](Self::r_eff) is `None`: the path of posterior's ESS
    /// that gave no estimate ([`WhyNoEss`]). `None` where `r_eff` was
    /// estimated. Both accessors read one stored result, so exactly one of
    /// them is `Some`.
    pub fn r_eff_unavailable(&self) -> Option<WhyNoEss> {
        self.r_eff.err()
    }

    /// The effective sample size of the weights allowing for the dependence
    /// between draws of a chain, [`kish_ess`](Self::kish_ess) ×
    /// [`r_eff`](Self::r_eff), as loo's `psis_n_eff` computes it and with the
    /// approximation `r_eff` carries. `None` where `r_eff` is.
    ///
    /// Where some ratios are zero its two factors have different
    /// denominators: the Kish ESS is the concentration of the weights of the
    /// S₊ positive draws, while `r_eff` is the efficiency of the mean of the
    /// ratios over all S draws, the zeros entering as 0. Their product is
    /// camdl's approximation; loo, which smooths every draw, has no such
    /// case.
    pub fn psis_ess(&self) -> Option<f64> {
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
                // Constant ratios have no ESS, so r_eff is not estimable either.
                assert_eq!((d.r_eff(), d.psis_ess()), (None, None), "n = {n}, {value}");
                assert_eq!(
                    d.reliability(),
                    &Reliability::Unreliable(vec![
                        WhyUnreliable::KhatNotEstimable,
                        WhyUnreliable::RelativeEfficiencyNotEstimable
                    ]),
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
    /// and a single draw included. One chain of fewer than 12 draws splits
    /// into halves too short to estimate an autocorrelation, so there
    /// `r_eff` is not estimable as well.
    #[test]
    fn fewer_than_ten_draws_are_unreliable_with_no_khat() {
        for n in 1..10 {
            for lr in [spread(n), vec![-3.0; n]] {
                let iw = ImportanceWeights::from_log_ratios(lr.clone(), &one_chain(n)).unwrap();
                let d = iw.diagnostics();
                assert_eq!(d.khat(), None, "n = {n}, {lr:?}");
                let why = vec![
                    WhyUnreliable::FewerThanTenDraws,
                    WhyUnreliable::RelativeEfficiencyNotEstimable,
                ];
                assert_eq!(d.reliability(), &Reliability::Unreliable(why), "n = {n}, {lr:?}");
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
        let psis_ess = d.psis_ess().expect("r_eff estimated");
        assert!((psis_ess - d.kish_ess() * d.r_eff().unwrap()).abs() <= 1e-12 * psis_ess);
    }

    /// `NaN` and `+∞` are refused, naming the draw; `−∞`, a ratio of zero,
    /// is not (below).
    #[test]
    fn a_nan_or_infinite_log_ratio_is_refused_by_draw() {
        for bad in [f64::INFINITY, f64::NAN] {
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
            with_zeros(spread(200), 150),
            with_zeros(spread(40), 39),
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

    /// `n_chains` chains of `per_chain` draws each, chain after chain.
    fn chains_of(n_chains: usize, per_chain: usize) -> Vec<ChainIndex> {
        (0..n_chains * per_chain).map(|i| ChainIndex(i / per_chain)).collect()
    }

    /// `lr` with its `n0` smallest values set to `−∞`.
    fn with_zeros(mut lr: Vec<f64>, n0: usize) -> Vec<f64> {
        let mut order: Vec<usize> = (0..lr.len()).collect();
        order.sort_by(|&a, &b| lr[a].total_cmp(&lr[b]));
        for &i in &order[..n0] {
            lr[i] = f64::NEG_INFINITY;
        }
        lr
    }

    /// Every log ratio `−∞` leaves no weight to normalise, and is refused.
    #[test]
    fn every_ratio_zero_is_refused() {
        for n in [1, 9, 10, 200] {
            assert_eq!(
                ImportanceWeights::from_log_ratios(vec![f64::NEG_INFINITY; n], &one_chain(n))
                    .unwrap_err(),
                WeightsError::NoPositiveWeight,
                "n = {n}"
            );
        }
    }

    /// With 1 to 30 draws of positive ratio among 40, every zero-ratio draw
    /// has weight exactly 0, the positive weights sum to 1, and the rules
    /// count S₊: fewer than ten below 10, a tail shorter than five up to 20
    /// and a tail of five, which the fit refuses, up to 25.
    #[test]
    fn zero_ratios_get_weight_exactly_zero_and_the_rules_count_the_positive_draws() {
        for s_pos in 1..=30 {
            let lr = with_zeros(spread(40), 40 - s_pos);
            let iw = ImportanceWeights::from_log_ratios(lr.clone(), &chains_of(2, 20)).unwrap();
            for (i, (w, x)) in iw.weights().iter().zip(&lr).enumerate() {
                if *x == f64::NEG_INFINITY {
                    assert_eq!(w.to_bits(), 0.0_f64.to_bits(), "S₊ = {s_pos}: draw {i} has {w:e}");
                } else {
                    assert!(*w > 0.0, "S₊ = {s_pos}: positive draw {i} has weight {w}");
                }
            }
            let sum: f64 = iw.weights().iter().sum();
            assert!((sum - 1.0).abs() < 1e-14, "S₊ = {s_pos}: weights sum to {sum}");
            let d = iw.diagnostics();
            assert_eq!((d.n_draws(), d.n_zero_ratio(), d.n_smoothed()), (40, 40 - s_pos, s_pos));
            assert_eq!(d.threshold(), crate::psis::khat_threshold(s_pos), "S₊ = {s_pos}");
            assert_eq!(d.tail_len(), crate::psis::tail_length(s_pos, d.r_eff()), "S₊ = {s_pos}");
            assert!(d.r_eff().is_some(), "S₊ = {s_pos}: r_eff over all 40 draws");
            let why = match d.reliability() {
                Reliability::Unreliable(why) => why.clone(),
                Reliability::Reliable => vec![],
            };
            if s_pos < 10 {
                assert_eq!(why, vec![WhyUnreliable::FewerThanTenDraws], "S₊ = {s_pos}");
                assert_eq!(d.khat(), None);
            } else if s_pos <= 25 {
                assert_eq!(why, vec![WhyUnreliable::KhatNotEstimable], "S₊ = {s_pos}");
                assert_eq!(d.khat(), None);
            } else {
                assert!(d.khat().is_some(), "S₊ = {s_pos}: a tail of six or more is fitted");
            }
        }
    }

    /// Chains of 6 to 11 draws split into halves of three to five, where
    /// posterior's ESS is S / 2 whatever the values: `r_eff` is not
    /// estimable there, and the tail takes ⌈0.2 S₊⌉. From 12 draws per chain
    /// it is estimated and depends on the values.
    #[test]
    fn chains_too_short_for_an_autocorrelation_have_no_r_eff() {
        for per_chain in 6..=13 {
            let s = 4 * per_chain;
            let mut efficiencies = Vec::new();
            for lr in [spread(s), spread(s).iter().map(|x| x * x).collect()] {
                let iw = ImportanceWeights::from_log_ratios(lr, &chains_of(4, per_chain)).unwrap();
                let d = iw.diagnostics();
                if per_chain < 12 {
                    assert_eq!((d.r_eff(), d.psis_ess()), (None, None), "{per_chain} per chain");
                    assert_eq!(d.r_eff_unavailable(), Some(WhyNoEss::ShortSplitChains));
                    assert!(
                        matches!(d.reliability(), Reliability::Unreliable(w)
                            if w.last() == Some(&WhyUnreliable::RelativeEfficiencyNotEstimable)),
                        "{per_chain} per chain: {:?}",
                        d.reliability()
                    );
                    assert_eq!(d.tail_len(), (0.2 * s as f64).ceil() as usize);
                } else {
                    efficiencies.push(d.r_eff().expect("r_eff from 12 draws per chain"));
                }
            }
            if per_chain >= 12 {
                assert_ne!(efficiencies[0], efficiencies[1], "{per_chain} per chain: r_eff is constant");
            }
        }
    }

    /// A draw of ratio zero is not smoothed: the positive draws' weights are
    /// those of loo's smoothing of the positive ratios alone, and the zeros
    /// do not enter the tail even when there are more of them than the tail
    /// is long.
    #[test]
    fn the_positive_draws_are_smoothed_without_the_zeros() {
        let base = spread(200);
        for n0 in [0, 10, 100, 150, 161, 169, 190] {
            let lr = with_zeros(base.clone(), n0);
            let iw = ImportanceWeights::from_log_ratios(lr.clone(), &chains_of(4, 50)).unwrap();
            let positive: Vec<f64> = lr.iter().copied().filter(|x| *x > f64::NEG_INFINITY).collect();
            let tail = crate::psis::tail_length(positive.len(), iw.diagnostics().r_eff());
            let alone = normalised_weights(psis(&positive, tail).unwrap().log_weights());
            let got: Vec<f64> =
                iw.weights().iter().zip(&lr).filter(|(_, x)| **x > f64::NEG_INFINITY).map(|(w, _)| *w).collect();
            assert_eq!(got, alone, "n0 = {n0}");
        }
    }

    /// Each reason alone, and the relative efficiency with each of the
    /// others. Chains of five draws split into halves of two, too short for
    /// an ESS, so `r_eff` is not estimable there; one long chain of
    /// non-constant ratios has an ESS.
    #[test]
    fn each_reason_is_reported_alone_and_with_the_relative_efficiency() {
        use WhyUnreliable::*;
        let heavy: Vec<f64> = (0..1000).map(|i| -1.5 * (1.0 - (i as f64 + 0.5) / 1000.0).ln()).collect();
        let constant_tail = {
            let mut lr = spread(70);
            lr.extend([4.0; 30]);
            lr
        };
        type Case = (&'static str, Vec<f64>, Vec<ChainIndex>, Vec<WhyUnreliable>);
        let cases: Vec<Case> = vec![
            ("reliable", spread(1000), one_chain(1000), vec![]),
            ("nine positive", with_zeros(spread(40), 31), one_chain(40), vec![FewerThanTenDraws]),
            (
                "nine positive, short chains",
                with_zeros(spread(40), 31),
                chains_of(8, 5),
                vec![FewerThanTenDraws, RelativeEfficiencyNotEstimable],
            ),
            ("tail too short", spread(15), one_chain(15), vec![KhatNotEstimable]),
            ("constant tail", constant_tail.clone(), one_chain(100), vec![KhatNotEstimable]),
            (
                "constant tail, short chains",
                constant_tail,
                chains_of(20, 5),
                vec![KhatNotEstimable, RelativeEfficiencyNotEstimable],
            ),
            ("heavy tail", heavy.clone(), one_chain(1000), vec![KhatAboveThreshold]),
            (
                "heavy tail, short chains",
                heavy,
                chains_of(200, 5),
                vec![KhatAboveThreshold, RelativeEfficiencyNotEstimable],
            ),
            (
                "light tail, short chains",
                spread(1000),
                chains_of(200, 5),
                vec![RelativeEfficiencyNotEstimable],
            ),
        ];
        for (name, lr, chains, why) in cases {
            let iw = ImportanceWeights::from_log_ratios(lr, &chains).unwrap();
            let d = iw.diagnostics();
            let want = if why.is_empty() { Reliability::Reliable } else { Reliability::Unreliable(why) };
            assert_eq!(d.reliability(), &want, "{name}");
            let r_eff_missing = matches!(&want, Reliability::Unreliable(w) if w.contains(&RelativeEfficiencyNotEstimable));
            assert_eq!(d.r_eff().is_none(), r_eff_missing, "{name}: r_eff {:?}", d.r_eff());
            assert_eq!(d.psis_ess().is_none(), r_eff_missing, "{name}: psis_ess {:?}", d.psis_ess());
            if r_eff_missing {
                assert_eq!(d.tail_len(), (0.2 * d.n_smoothed() as f64).ceil() as usize, "{name}");
            }
        }
    }
}
