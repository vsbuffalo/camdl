//! Pareto-smoothed importance sampling (PSIS) of one vector of log importance
//! ratios, and the relative efficiency of draws arranged in Markov chains.
//!
//! The functions here are ports of the R packages loo 2.10.1 and posterior
//! 1.8.1, the implementations maintained by the authors of Vehtari, Simpson,
//! Gelman, Yao and Gabry (2024), "Pareto smoothed importance sampling",
//! _Journal of Machine Learning Research_ 25(72), 1–58:
//!
//! - [`psis`] is loo's `psis()` on one vector (`do_psis_i` in `R/psis.R`)
//!   with everything it calls: the tail length `n_pareto`, posterior's tail
//!   fit `gpdfit(…, sort_x = FALSE)`, and the quantile function
//!   `qgeneralized_pareto`. The fit is the method of Zhang and Stephens
//!   (2009), "A new and efficient estimation method for the generalized
//!   Pareto distribution", _Technometrics_ 51, 316–325, with the weakly
//!   informative prior on k of Vehtari et al. (2024), Appendix G. loo's tail
//!   length differs from the paper's Algorithm 1, ⌊min(0.2 S, 3√S)⌋: it
//!   rounds up and divides S by the relative efficiency (see
//!   [`tail_length`]).
//! - [`normalised_weights`] is loo's `weights(…, log = FALSE)`.
//! - [`ess_mean`] is posterior's `ess_mean()`, and [`relative_eff`] is loo's
//!   `relative_eff()` applied to the ratios, not to the reciprocal ratios
//!   that loo's documentation of `psis()` names; its doc gives the reason.
//!
//! They are checked against those releases on committed vectors
//! (`tests/fixtures/psis_loo_ref.tsv`, written with the reference answers by
//! `scripts/gen_psis_loo_fixture.R`). Where a port departs from the R source,
//! its doc says where and why.
//!
//! The camdl types built on these ports, and the rules that mark weights
//! unreliable, are in [`crate::importance`].

use std::collections::BTreeMap;

use crate::convergence::ChainIndex;

/// The shortest tail loo fits a generalized Pareto distribution to
/// (`enough_tail_samples`); with fewer of the largest ratios the tail is left
/// as it is.
const MIN_TAIL_LEN: usize = 5;

/// A tail whose largest and smallest log ratios differ by less than this is
/// constant and is not fitted (`.Machine$double.eps / 100` in `do_psis_i`).
const CONSTANT_TAIL_TOL: f64 = f64::EPSILON / 100.0;

/// The fewest grid points in the Zhang–Stephens fit; the fit uses this many
/// plus ⌊√M⌋ for a tail of M values (`min_grid_pts` of `gpdfit`).
const MIN_GRID_POINTS: usize = 30;

/// The constant that sets the spread of the Zhang–Stephens grid over θ
/// (`prior <- 3` in `gpdfit`).
const GRID_PRIOR: f64 = 3.0;

/// The centre of the weakly informative Gaussian prior on k.
const WIP_CENTRE: f64 = 0.5;

/// The weight of the prior on k, in observations: `gpdfit` returns
/// (k̂ N + 0.5 × 10) / (N + 10) for a tail of N values.
const WIP_PSEUDO_OBSERVATIONS: f64 = 10.0;

/// The result of smoothing one vector of log importance ratios: loo's
/// `"psis"` object for a single observation.
#[derive(Debug, Clone, PartialEq)]
pub struct Psis {
    log_weights: Vec<f64>,
    pareto_k: f64,
    tail_len: usize,
}

impl Psis {
    /// Per draw, in input order: the smoothed and truncated log weight, not
    /// normalised (loo's `log_weights`). A ratio outside the tail keeps its
    /// value, and no log weight exceeds the largest log ratio.
    pub fn log_weights(&self) -> &[f64] {
        &self.log_weights
    }

    /// The estimated shape k̂ of the generalized Pareto distribution fitted
    /// to the largest ratios, or `f64::INFINITY` where none was fitted: the
    /// tail is shorter than five, its values are all equal, or the fit
    /// returned no estimate.
    pub fn pareto_k(&self) -> f64 {
        self.pareto_k
    }

    /// The number of largest ratios offered to the fit, the `tail_len` given
    /// to [`psis`].
    pub fn tail_len(&self) -> usize {
        self.tail_len
    }
}

/// Why a vector of log ratios, or the chain arrangement of its draws, cannot
/// be weighted.
#[derive(Debug, Clone, PartialEq)]
pub enum WeightsError {
    /// There are no draws.
    NoDraws,
    /// A log ratio of `NaN` or `+∞`, which no weight can be made from. `draw`
    /// counts from 0 in input order. A log ratio of `−∞`, a ratio of zero,
    /// is accepted.
    NonFiniteLogRatio { draw: usize, value: f64 },
    /// Every log ratio is `−∞`: every ratio is zero, so the weights cannot
    /// be normalised.
    NoPositiveWeight,
    /// The chain arrangement names a different number of draws than there
    /// are log ratios.
    ChainCountMismatch { draws: usize, chain_entries: usize },
    /// The chains hold different numbers of draws. loo and posterior read the
    /// draws as an iterations × chains matrix, so every chain must hold as
    /// many as the lowest-numbered one (`expected`).
    UnequalChainLengths { chain: ChainIndex, expected: usize, found: usize },
    /// Smoothing produced a weight that is not finite, which happens only
    /// where the fitted scale of the tail is not positive.
    NonFiniteWeight { draw: usize },
}

/// Draws grouped by the Markov chain they came from, as loo's `chain_id`
/// argument groups them: chains in ascending order of their number, and
/// within a chain the draws in input order, which is taken to be the order
/// in which the chain visited them.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawChains {
    by_chain: Vec<Vec<usize>>,
}

impl DrawChains {
    /// Groups draws by chain: `chain_of_draw[i]` is the chain of draw `i`.
    /// The chain numbers need not be contiguous. Refuses an empty
    /// arrangement and chains of different lengths.
    pub fn new(chain_of_draw: &[ChainIndex]) -> Result<Self, WeightsError> {
        if chain_of_draw.is_empty() {
            return Err(WeightsError::NoDraws);
        }
        let mut grouped: BTreeMap<ChainIndex, Vec<usize>> = BTreeMap::new();
        for (draw, chain) in chain_of_draw.iter().enumerate() {
            grouped.entry(*chain).or_default().push(draw);
        }
        let expected = grouped.values().next().map_or(0, Vec::len);
        if let Some((chain, draws)) = grouped.iter().find(|(_, d)| d.len() != expected) {
            return Err(WeightsError::UnequalChainLengths {
                chain: *chain,
                expected,
                found: draws.len(),
            });
        }
        Ok(Self { by_chain: grouped.into_values().collect() })
    }

    /// The number of draws.
    pub fn n_draws(&self) -> usize {
        self.by_chain.iter().map(Vec::len).sum()
    }
}

/// The number M of largest ratios PSIS fits a tail to, for `s` draws of
/// relative efficiency `r_eff` ([`relative_eff`]):
/// M = ⌈min(0.2 S, 3 √(S / r_eff))⌉, as loo's `n_pareto` computes it. A
/// given `r_eff` must be positive.
///
/// Where the relative efficiency could not be estimated (`None`),
/// M = ⌈0.2 S⌉. loo substitutes `r_eff` = 1, which takes the draws to be
/// independent; camdl takes the longer of the two tails instead of
/// asserting an efficiency it did not estimate. The two agree for S up to
/// 225, where 0.2 S ≤ 3 √S.
pub fn tail_length(s: usize, r_eff: Option<f64>) -> usize {
    let s = s as f64;
    match r_eff {
        Some(r_eff) => (0.2 * s).min(3.0 * (s / r_eff).sqrt()).ceil() as usize,
        None => (0.2 * s).ceil() as usize,
    }
}

/// The largest k̂ at which PSIS with `s` draws is reliable,
/// min(1 − 1/log₁₀ S, 0.7) (loo's `ps_khat_threshold`; Vehtari et al. 2024,
/// Algorithm 1). It is 0 at S = 10, 0.5 at S = 100, about 0.57 at S = 200
/// and 0.7 from S = 2000 on; below 10 draws it is negative.
pub fn khat_threshold(s: usize) -> f64 {
    (1.0 - 1.0 / (s as f64).log10()).min(0.7)
}

/// Pareto-smooths one vector of log importance ratios with a tail of
/// `tail_len` ratios, as loo's `psis()` does for one observation
/// (`do_psis_i`, which takes the tail length; `psis()` passes it
/// [`tail_length`] of the number of draws and the relative efficiency).
///
/// After a shift that makes the largest log ratio 0, the M = `tail_len`
/// largest ratios are replaced by the quantiles at (i − ½)/M of the
/// generalized Pareto distribution fitted to their exceedances over the
/// next-largest ratio, on the ratio scale, when M is at least five and the
/// tail is not constant. Every log weight is then truncated at the largest
/// log ratio, and the shift is undone. Tied ratios are ordered by input
/// position, as R's stable sort orders them.
///
/// Like loo, it accepts `−∞` (a draw of ratio zero) and refuses `NaN` and
/// `+∞`. It also refuses no draws, and a vector of only `−∞`, which loo
/// turns into `NaN` weights.
///
/// # Panics
///
/// If `tail_len` is five or more and not less than the number of draws;
/// [`tail_length`] never returns such a length.
pub fn psis(log_ratios: &[f64], tail_len: usize) -> Result<Psis, WeightsError> {
    if log_ratios.is_empty() {
        return Err(WeightsError::NoDraws);
    }
    if let Some((draw, value)) =
        log_ratios.iter().copied().enumerate().find(|(_, x)| x.is_nan() || *x == f64::INFINITY)
    {
        return Err(WeightsError::NonFiniteLogRatio { draw, value });
    }
    let max = log_ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return Err(WeightsError::NoPositiveWeight);
    }

    let s = log_ratios.len();
    let mut lw: Vec<f64> = log_ratios.iter().map(|x| x - max).collect();
    let mut pareto_k = f64::INFINITY;

    if tail_len >= MIN_TAIL_LEN {
        let mut order: Vec<usize> = (0..s).collect();
        // `sort_by` is stable, as R's radix sort is, and no element is NaN.
        order.sort_by(|&a, &b| lw[a].partial_cmp(&lw[b]).expect("no NaN log weight"));
        let tail_ids = &order[s - tail_len..];
        let tail: Vec<f64> = tail_ids.iter().map(|&i| lw[i]).collect();
        if (tail[tail_len - 1] - tail[0]).abs() >= CONSTANT_TAIL_TOL {
            let cutoff = lw[order[s - tail_len - 1]];
            let (smoothed, k) = smooth_tail(&tail, cutoff);
            pareto_k = k;
            for (&i, v) in tail_ids.iter().zip(smoothed) {
                lw[i] = v;
            }
        }
    }

    for v in &mut lw {
        if *v > 0.0 {
            *v = 0.0;
        }
        *v += max;
    }
    Ok(Psis { log_weights: lw, pareto_k, tail_len })
}

/// The smoothed tail and its k̂ (loo's `psis_smooth_tail`): `tail` holds the
/// largest log weights in ascending order and `cutoff` the next largest.
/// Where the fit gives no finite k̂ the tail is returned unchanged.
fn smooth_tail(tail: &[f64], cutoff: f64) -> (Vec<f64>, f64) {
    let len = tail.len();
    let exp_cutoff = cutoff.exp();
    let exceedances: Vec<f64> = tail.iter().map(|x| x.exp() - exp_cutoff).collect();
    let Some(fit) = gpdfit(&exceedances) else {
        return (tail.to_vec(), f64::INFINITY);
    };
    if !fit.k.is_finite() {
        return (tail.to_vec(), fit.k);
    }
    let smoothed = (1..=len)
        .map(|i| {
            let p = (i as f64 - 0.5) / len as f64;
            (generalized_pareto_quantile(p, fit.sigma, fit.k) + exp_cutoff).ln()
        })
        .collect();
    (smoothed, fit.k)
}

/// A generalized Pareto fit with location 0: shape k and scale σ.
struct GpdFit {
    k: f64,
    sigma: f64,
}

/// Fits a generalized Pareto distribution with location 0 to `x`, sorted in
/// ascending order: posterior's `gpdfit(x, wip = TRUE, min_grid_pts = 30,
/// sort_x = FALSE)`. That is the profile-likelihood grid of Zhang and
/// Stephens (2009), section 4, with k of the opposite sign to theirs,
/// followed by the weakly informative prior on k.
///
/// `None` where the first quartile of `x` is not above its minimum, which
/// posterior reads as a sample far from a generalized Pareto distribution
/// and answers with `NA`. For a tail of five values the quartile is the
/// minimum itself, so a tail of five is never fitted. A fit whose k̂
/// evaluates to `NaN` gives k = `+∞`.
fn gpdfit(x: &[f64]) -> Option<GpdFit> {
    let n = x.len();
    let nf = n as f64;
    let m = MIN_GRID_POINTS + nf.sqrt().floor() as usize;
    let xstar = x[(nf / 4.0 + 0.5).floor() as usize - 1];
    // The exceedances are never NaN, so this is posterior's `!(xstar > x[1])`.
    if xstar <= x[0] {
        return None;
    }
    let theta: Vec<f64> = (1..=m)
        .map(|j| {
            1.0 / x[n - 1] + (1.0 - (m as f64 / (j as f64 - 0.5)).sqrt()) / GRID_PRIOR / xstar
        })
        .collect();
    let profile_loglik: Vec<f64> = theta
        .iter()
        .map(|&t| {
            let k = x.iter().map(|&xi| (-t * xi).ln_1p()).sum::<f64>() / nf;
            nf * ((-t / k).ln() - k - 1.0)
        })
        .collect();
    let log_norm = numerics::log_sum_exp(&profile_loglik);
    let theta_hat: f64 =
        theta.iter().zip(&profile_loglik).map(|(t, l)| t * (l - log_norm).exp()).sum();
    let log1p_terms: Vec<f64> = x.iter().map(|&xi| (-theta_hat * xi).ln_1p()).collect();
    let k_hat = r_mean(&log1p_terms);
    let sigma = -k_hat / theta_hat;
    let k = (k_hat * nf + WIP_CENTRE * WIP_PSEUDO_OBSERVATIONS) / (nf + WIP_PSEUDO_OBSERVATIONS);
    if k.is_nan() {
        return Some(GpdFit { k: f64::INFINITY, sigma: f64::NAN });
    }
    Some(GpdFit { k, sigma })
}

/// The quantile at probability `p` of the generalized Pareto distribution
/// with location 0, scale `sigma` and shape `k` (posterior's
/// `qgeneralized_pareto`); `NaN` where `sigma` is not positive.
fn generalized_pareto_quantile(p: f64, sigma: f64, k: f64) -> f64 {
    if sigma.is_nan() || sigma <= 0.0 {
        return f64::NAN;
    }
    let log_survival = (-p).ln_1p();
    if k == 0.0 {
        -sigma * log_survival
    } else {
        sigma * (-k * log_survival).exp_m1() / k
    }
}

/// Normalises log weights to weights that sum to 1: exp(lw) / Σ exp(lw),
/// the quantity loo's `weights(…, log = FALSE)` returns.
///
/// loo computes it as exp(lw − log Σ exp(lw)), whose subtraction rounds
/// to the precision of the log weights' magnitude: at log weights near 800
/// it moves every weight by about 1e-14 of itself, so equal log weights do
/// not give exactly 1/S. Here the largest log weight is subtracted first and
/// the exponentials are divided by their sum, so equal log weights give
/// exactly 1/S and the result differs from loo's only by that rounding.
pub fn normalised_weights(log_weights: &[f64]) -> Vec<f64> {
    let max = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scaled: Vec<f64> = log_weights.iter().map(|lw| (lw - max).exp()).collect();
    let total: f64 = scaled.iter().sum();
    scaled.iter().map(|x| x / total).collect()
}

/// The effective sample size for estimating the mean of a quantity from
/// draws of several Markov chains: posterior's `ess_mean()`. Each chain is
/// split in half, and the autocorrelations of the split chains are summed
/// with Geyer's initial monotone sequence, as in Gelman et al. (2013),
/// _Bayesian Data Analysis_, 3rd edition, with posterior's changes. It is
/// the ESS of the mean of the values themselves, not of their ranks, so it is
/// not the bulk ESS of
/// [`ParamConvergence::ess_bulk`](crate::convergence::ParamConvergence::ess_bulk).
///
/// `chains[c]` holds chain c's values in iteration order. The result says
/// which path of posterior's `.ess` was taken: [`EssMean::posterior_value`]
/// is what posterior returns, with `NA` as `None`, and only
/// [`EssMean::Estimate`] depends on the values beyond their number.
///
/// It departs from posterior in one case. With two or three iterations per
/// chain and more than one chain, posterior's `.split_chains` receives each
/// half as a vector rather than a one-row matrix and returns the chains as
/// rows, so `.ess` reads the chains as iterations and returns a number. The
/// port splits them into chains of one iteration, which have no ESS
/// ([`WhyNoEss::TooFewIterations`]).
///
/// # Panics
///
/// If there are no chains, or the chains differ in length.
pub fn ess_mean(chains: &[&[f64]]) -> EssMean {
    assert!(!chains.is_empty(), "ess_mean of no chains");
    let n = chains[0].len();
    assert!(chains.iter().all(|c| c.len() == n), "ess_mean of chains of different lengths");
    ess(&split_chains(chains))
}

/// What posterior's `ess_mean` returns for a set of chains, and whether it
/// is an estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EssMean {
    /// An ESS that depends on the values: autocorrelations were summed and
    /// the result was not capped.
    Estimate(f64),
    /// No estimate. `posterior` is the number posterior returns, fixed by
    /// the number of draws alone, for [`WhyNoEss::ShortSplitChains`],
    /// [`WhyNoEss::NegativeLagOnePair`] and [`WhyNoEss::Capped`]; it is
    /// `None`, posterior's `NA`, for the other two reasons.
    NotAnEstimate { why: WhyNoEss, posterior: Option<f64> },
}

impl EssMean {
    /// The value posterior's `ess_mean` returns, `None` for `NA`.
    pub fn posterior_value(&self) -> Option<f64> {
        match *self {
            EssMean::Estimate(ess) => Some(ess),
            EssMean::NotAnEstimate { posterior, .. } => posterior,
        }
    }

    /// The ESS where it is an estimate, and otherwise why there is none.
    pub fn estimate(&self) -> Result<f64, WhyNoEss> {
        match *self {
            EssMean::Estimate(ess) => Ok(ess),
            EssMean::NotAnEstimate { why, .. } => Err(why),
        }
    }
}

/// Why posterior's `.ess` gives no estimate of the effective sample size:
/// it returns `NA`, or a value set by the number of draws whatever the
/// values are. Line numbers are those of `R/convergence.R` in posterior
/// 1.8.1. Where several hold, the first in this order is reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhyNoEss {
    /// Fewer than three iterations per split chain: `NA` (line 748,
    /// `niterations < 3L`).
    TooFewIterations,
    /// A value that is not finite, or every value equal: `NA` (line 748,
    /// `should_return_NA`).
    NotFiniteOrConstant,
    /// Split chains of three to five iterations, chains of 6 to 11 draws.
    /// The loop that sums autocorrelations runs only while
    /// `t < NROW(acov) - 5` (line 766), so it never runs; `rho_hat_t[1:0]`
    /// then selects `rho_hat_t[1]` = 1 (line 795), the autocorrelation time
    /// is 2, and the ESS is half the split-chain draws.
    ShortSplitChains,
    /// The first lag pair, `rho_hat_even + rho_hat_odd` at t = 0 with
    /// `rho_hat_even` = 1, is 0 or below, or `NaN`, so the same loop never
    /// runs (line 767): an estimated lag-one autocorrelation of −1 or below,
    /// as strictly alternating values give. The ESS is again half the
    /// split-chain draws.
    NegativeLagOnePair,
    /// The autocorrelation time came out below 1/log₁₀ N for N split-chain
    /// draws and was set to that bound (lines 798 to 803, `tau_hat <
    /// tau_bound`), so the ESS is N log₁₀ N.
    Capped,
}

/// Each chain's first and second halves, the first halves of every chain
/// before the second halves, with the middle draw of an odd-length chain
/// dropped (posterior's `.split_chains`). Chains of one draw are not split.
fn split_chains(chains: &[&[f64]]) -> Vec<Vec<f64>> {
    let n = chains[0].len();
    if n == 1 {
        return chains.iter().map(|c| c.to_vec()).collect();
    }
    let half = n as f64 / 2.0;
    let first_end = half.floor() as usize;
    let second_start = (half + 1.0).ceil() as usize - 1;
    let firsts = chains.iter().map(|c| c[..first_end].to_vec());
    let seconds = chains.iter().map(|c| c[second_start..].to_vec());
    firsts.chain(seconds).collect()
}

/// posterior's `.ess` on chains of equal length, already split, with the
/// path it took.
fn ess(chains: &[Vec<f64>]) -> EssMean {
    let not_available = |why| EssMean::NotAnEstimate { why, posterior: None };
    let n_chains = chains.len();
    let n = chains[0].len();
    if n < 3 {
        return not_available(WhyNoEss::TooFewIterations);
    }
    if chains.iter().flatten().any(|x| !x.is_finite()) {
        return not_available(WhyNoEss::NotFiniteOrConstant);
    }
    let (lo, hi) = chains
        .iter()
        .flatten()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    let spread = hi - lo;
    if lo == hi || spread <= f64::EPSILON * lo.abs().max(hi.abs()) {
        return not_available(WhyNoEss::NotFiniteOrConstant);
    }

    let nf = n as f64;
    let acov: Vec<Vec<f64>> = chains.iter().map(|c| autocovariance(c)).collect();
    let acov_means: Vec<f64> =
        (0..n).map(|t| acov.iter().map(|a| a[t]).sum::<f64>() / n_chains as f64).collect();
    let mean_var = acov_means[0] * nf / (nf - 1.0);
    let mut var_plus = mean_var * (nf - 1.0) / nf;
    if n_chains > 1 {
        let chain_means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / nf).collect();
        var_plus += r_var(&chain_means);
    }

    // Geyer's initial positive sequence.
    let mut rho = vec![0.0; n];
    let mut t = 0;
    let mut rho_even = 1.0;
    rho[0] = rho_even;
    let mut rho_odd = 1.0 - (mean_var - acov_means[1]) / var_plus;
    rho[1] = rho_odd;
    let short = t + 5 >= n;
    // A NaN pair stops the loop as a non-positive one does.
    let first_pair = rho_even + rho_odd;
    let negative_lag_one = !short && (first_pair.is_nan() || first_pair <= 0.0);
    while t + 5 < n && !(rho_even + rho_odd).is_nan() && rho_even + rho_odd > 0.0 {
        t += 2;
        rho_even = 1.0 - (mean_var - acov_means[t]) / var_plus;
        rho_odd = 1.0 - (mean_var - acov_means[t + 1]) / var_plus;
        if rho_even + rho_odd >= 0.0 {
            rho[t] = rho_even;
            rho[t + 1] = rho_odd;
        }
    }
    let max_t = t;
    if rho_even > 0.0 {
        rho[max_t] = rho_even;
    }

    // Geyer's initial monotone sequence.
    let mut t = 0;
    while t + 4 <= max_t {
        t += 2;
        if rho[t] + rho[t + 1] > rho[t - 2] + rho[t - 1] {
            rho[t] = (rho[t - 2] + rho[t - 1]) / 2.0;
            rho[t + 1] = rho[t];
        }
    }

    let ess = (n_chains * n) as f64;
    // posterior sums `rho_hat_t[1:max_t]`. At max_t = 0 the R sequence 1:0 is
    // c(1, 0), which selects the first element, so the sum is rho[0], not 0.
    let head: f64 = if max_t == 0 { rho[0] } else { rho[..max_t].iter().sum() };
    let tau_hat = -1.0 + 2.0 * head + rho[max_t];
    let tau_bound = 1.0 / ess.log10();
    let capped = tau_hat < tau_bound;
    let value = ess / if capped { tau_bound } else { tau_hat };
    let why = if short {
        WhyNoEss::ShortSplitChains
    } else if negative_lag_one {
        WhyNoEss::NegativeLagOnePair
    } else if capped {
        WhyNoEss::Capped
    } else {
        return EssMean::Estimate(value);
    };
    EssMean::NotAnEstimate { why, posterior: Some(value) }
}

/// The autocovariances of `x` at every lag t, each the sum of the N − t
/// products of centred values at distance t, scaled so that lag 0 is the
/// variance with divisor N (posterior's `autocovariance`).
fn autocovariance(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    let var = r_var(x);
    if var == 0.0 {
        return vec![0.0; n];
    }
    let mean = r_mean(x);
    let centred: Vec<f64> = x.iter().map(|v| v - mean).collect();
    // posterior forms these sums by FFT of the series zero-padded to at least
    // twice its length, which equals the direct sums up to rounding.
    let sums: Vec<f64> = (0..n)
        .map(|t| centred[..n - t].iter().zip(&centred[t..]).map(|(a, b)| a * b).sum())
        .collect();
    let lag0 = sums[0];
    sums.iter().map(|s| s / lag0 * var * (nf - 1.0) / nf).collect()
}

/// The mean as R's `mean()` computes it: the sum over N, corrected by the
/// mean of the residuals.
fn r_mean(x: &[f64]) -> f64 {
    let nf = x.len() as f64;
    let m = x.iter().sum::<f64>() / nf;
    if !m.is_finite() {
        return m;
    }
    m + x.iter().map(|v| v - m).sum::<f64>() / nf
}

/// The sample variance with divisor N − 1 about [`r_mean`], as R's `var()`.
fn r_var(x: &[f64]) -> f64 {
    let m = r_mean(x);
    x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() as f64 - 1.0)
}

/// The relative efficiency `r_eff` of the draws for PSIS: the [`ess_mean`]
/// of the ratios divided by the largest, exp(log_ratios − max log_ratios),
/// over the draws arranged by `chains`, divided by the number of draws S.
/// It is loo's `relative_eff(exp(log_ratios - max(log_ratios)), chain_id)`.
/// A ratio of zero (a log ratio of `−∞`) enters as the value 0. Every value
/// lies in [0, 1], so no draw is dropped and nothing overflows, and the ESS
/// does not change when the values are scaled by the largest ratio.
///
/// It is the efficiency of the ratios, where loo's documentation of
/// `psis()` asks for "the relative effective sample sizes of
/// `1/exp(log_ratios)`". That documentation is written for leave-one-out
/// cross-validation, where a log ratio is minus an observation's
/// log-likelihood and the reciprocal ratio is the likelihood; loo's
/// documentation of `loo()` describes the same `r_eff` as estimates "for
/// the likelihood (`exp(log_lik)`)". The PSIS paper defines the efficiency
/// that sets the tail length on the ratios r(θ) themselves: "the effective
/// sample size S_eff,MCMC for r(θ)" (Vehtari et al. 2024, Appendix H).
/// camdl reweights forward ([`crate::importance`]): a ratio is the
/// likelihood of rows observed after the training rows, so the paper's
/// definition and the reasoning of loo's `loo()` documentation both give
/// the ratios. Where that likelihood falls off in θ faster than the
/// training posterior, the reciprocal ratios are heavy-tailed and their ESS
/// overstates the efficiency of the ratios. On four AR(1) chains of 50
/// draws with true relative efficiencies 0.175, 0.257 and 0.618, the median
/// of this estimate was 0.184, 0.305 and 0.716, and that of the reciprocal
/// form 0.472, 1.087 and 1.091 (`tests/psis_r_eff_calibration.rs`).
///
/// An error, with the reason, wherever [`ess_mean`] is not an estimate
/// ([`WhyNoEss`]). posterior returns `NA` in two of those cases, and in the
/// other three a number fixed by the draw count: half the split-chain draws
/// for split chains of three to five iterations and for a first lag-one
/// pair of −1 or below, so `r_eff` would be exactly 0.5, and N log₁₀ N
/// where the autocorrelation time is capped. A value that does not depend
/// on the draws is not an estimate of their dependence, so camdl reports
/// none. A log ratio of `NaN` or `+∞`, or every log ratio `−∞`, gives
/// [`WhyNoEss::NotFiniteOrConstant`].
///
/// # Panics
///
/// If `chains` does not arrange exactly `log_ratios.len()` draws.
pub fn relative_eff(log_ratios: &[f64], chains: &DrawChains) -> Result<f64, WhyNoEss> {
    assert_eq!(chains.n_draws(), log_ratios.len(), "relative_eff: chains and ratios differ");
    if log_ratios.iter().any(|x| x.is_nan() || *x == f64::INFINITY) {
        return Err(WhyNoEss::NotFiniteOrConstant);
    }
    let max = log_ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return Err(WhyNoEss::NotFiniteOrConstant);
    }
    let columns: Vec<Vec<f64>> = chains
        .by_chain
        .iter()
        .map(|draws| draws.iter().map(|&i| (log_ratios[i] - max).exp()).collect())
        .collect();
    let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    Ok(ess_mean(&refs).estimate()? / log_ratios.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// posterior 1.8.1 splits three iterations of four chains into a 4 × 2
    /// matrix (R drops a one-row selection to a vector, and `cbind` lays the
    /// two halves side by side), and so returns an ESS of 4 computed with the
    /// chains as iterations. The port gives split chains of one iteration,
    /// which have no ESS.
    #[test]
    fn split_chains_of_one_iteration_have_no_ess() {
        let chains: Vec<Vec<f64>> =
            (0..4).map(|c| (0..3).map(|i| (c * 3 + i) as f64 * 0.37 + 1.0).collect()).collect();
        let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
        assert_eq!(ess_mean(&refs).posterior_value(), None);
        assert_eq!(ess_mean(&refs).estimate(), Err(WhyNoEss::TooFewIterations));
    }

    /// Values that alternate within each split chain make the first lag
    /// pair negative, so posterior's loop never runs and its ESS is half the
    /// split-chain draws: not an estimate.
    #[test]
    fn alternating_values_take_the_negative_lag_one_path() {
        let chains: Vec<Vec<f64>> = (0..4)
            .map(|_| (0..24).map(|i| if i % 2 == 0 { 1.0 } else { 0.3 } + 1e-6 * i as f64).collect())
            .collect();
        let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
        let got = ess_mean(&refs);
        assert_eq!(got.estimate(), Err(WhyNoEss::NegativeLagOnePair));
        assert_eq!(got.posterior_value(), Some(48.0));
    }

    /// Equal log weights normalise to exactly 1/S, whatever their magnitude.
    #[test]
    fn equal_log_weights_normalise_to_exactly_one_over_s() {
        for n in [1, 3, 10, 25, 1000] {
            for value in [0.0, -7.5, 812.25, -1.0e4, 3.0e5] {
                let w = normalised_weights(&vec![value; n]);
                assert!(w.iter().all(|x| *x == 1.0 / n as f64), "n = {n}, {value}: {:?}", &w[..1]);
            }
        }
    }

    #[test]
    fn draws_are_grouped_by_chain_in_order_of_appearance() {
        let ids = [ChainIndex(2), ChainIndex(0), ChainIndex(2), ChainIndex(0)];
        let chains = DrawChains::new(&ids).unwrap();
        assert_eq!(chains.by_chain, vec![vec![1, 3], vec![0, 2]]);
        assert_eq!(chains.n_draws(), 4);
    }
}
