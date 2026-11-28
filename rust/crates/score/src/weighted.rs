//! Scoring rules for a predictive distribution given as weighted samples.
//!
//! A weighted prediction is the mixture `Σ_i v_i δ_{x_i}` of samples `x_i`
//! with normalised weights `v_i ≥ 0`, `Σ_i v_i = 1`. Every summary of one
//! prediction (its quantiles, CRPS, randomized PIT, interval score,
//! coverage, mean and log score) is computed from that one mixture.
//!
//! The weights are checked once, by [`Weights::new`], and a value of
//! [`Weights`] or [`WeightedSample`] is the proof that they are finite,
//! non-negative and sum to one within [`WEIGHT_SUM_TOLERANCE_PER_SAMPLE`]. A
//! rule that takes one of these types cannot be handed unnormalised weights.
//! A sample of weight exactly zero (a particle the filter killed) is absent:
//! [`WeightedSample::new`] drops it, value and all, and [`log_score`] skips
//! it, so its value or log density is never read. [`WeightedSample::new`]
//! divides the weights by their computed sum, a correction no larger than
//! the tolerance, so that the cumulative weight of the largest sample is
//! exactly one and a PIT never exceeds one.
//!
//! At equal weights, `v_i = 1/n`, each rule computes the same quantity as
//! its unweighted counterpart in [`crate::trace`], and the two agree to
//! rounding, not bit for bit: a weighted rule sums `n` products `v_i·x_i`
//! where the unweighted one divides one sum by `n`. They differ by at most a
//! few `n·ε` relative to the largest sample.

use std::fmt;

use crate::interval::{self, Wis, HUB_LEVELS};

/// The tolerance on the sum of the weights, per sample, in units of
/// `f64::EPSILON`: weights are accepted when `|Σ v_i − 1| ≤ 2·n·ε`.
///
/// Weights normalised by their sum in `f64` are not exactly normalised.
/// Dividing each of `n` weights by the sum rounds each quotient by at most
/// `ε/2` relative, and summing `n` non-negative terms in order rounds the
/// sum by at most `(n − 1)·ε` relative (Higham 2002, *Accuracy and Stability
/// of Numerical Algorithms*, 2nd ed., §4.2), so a correctly normalised
/// vector sums to one within `(3n/2)·ε`. Two `n·ε` leaves that margin and
/// refuses any weight vector that was not normalised at all.
pub const WEIGHT_SUM_TOLERANCE_PER_SAMPLE: f64 = 2.0;

/// Why a weight vector, or the samples it weights, were refused.
#[derive(Debug, Clone, PartialEq)]
pub enum WeightError {
    /// There are no weights.
    Empty,
    /// The weights and the values or log densities they weight differ in
    /// number.
    LengthMismatch { weights: usize, values: usize },
    /// A weight is `NaN` or infinite.
    NonFiniteWeight { index: usize, weight: f64 },
    /// A weight is negative.
    NegativeWeight { index: usize, weight: f64 },
    /// The weights do not sum to one within `tolerance`. They are refused
    /// rather than normalised here, because weights that were never
    /// normalised are a defect in the code that produced them.
    NotNormalised { sum: f64, tolerance: f64 },
    /// A sample of positive weight is `NaN` or infinite.
    NonFiniteValue { index: usize, value: f64 },
    /// A sample of positive weight has a `NaN` log density.
    NanLogDensity { index: usize },
}

impl fmt::Display for WeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "there are no weighted samples"),
            Self::LengthMismatch { weights, values } => {
                write!(f, "{weights} weights for {values} samples")
            }
            Self::NonFiniteWeight { index, weight } => write!(f, "weight {index} is {weight}"),
            Self::NegativeWeight { index, weight } => write!(f, "weight {index} is negative ({weight})"),
            Self::NotNormalised { sum, tolerance } => {
                write!(f, "the weights sum to {sum}, not to 1 within {tolerance:e}")
            }
            Self::NonFiniteValue { index, value } => {
                write!(f, "sample {index} has positive weight and is not finite ({value})")
            }
            Self::NanLogDensity { index } => {
                write!(f, "sample {index} has positive weight and a NaN log density")
            }
        }
    }
}

impl std::error::Error for WeightError {}

/// Normalised sample weights: finite, non-negative, at least one, and
/// summing to one within [`WEIGHT_SUM_TOLERANCE_PER_SAMPLE`].
#[derive(Debug, Clone, PartialEq)]
pub struct Weights(Vec<f64>);

impl Weights {
    /// Checks `weights` and keeps them as given. Refuses an empty vector, a
    /// non-finite or negative weight, and a vector whose sum differs from one
    /// by more than the tolerance; weights are never normalised here.
    pub fn new(weights: Vec<f64>) -> Result<Self, WeightError> {
        if weights.is_empty() {
            return Err(WeightError::Empty);
        }
        for (index, &weight) in weights.iter().enumerate() {
            if !weight.is_finite() {
                return Err(WeightError::NonFiniteWeight { index, weight });
            }
            if weight < 0.0 {
                return Err(WeightError::NegativeWeight { index, weight });
            }
        }
        let sum: f64 = weights.iter().sum();
        let tolerance = WEIGHT_SUM_TOLERANCE_PER_SAMPLE * weights.len() as f64 * f64::EPSILON;
        if (sum - 1.0).abs() > tolerance {
            return Err(WeightError::NotNormalised { sum, tolerance });
        }
        Ok(Weights(weights))
    }

    /// `n` weights of `1/n` each.
    pub fn equal(n: usize) -> Result<Self, WeightError> {
        Self::new(vec![1.0 / n as f64; n])
    }

    /// The weights, in the order they were given.
    pub fn as_slice(&self) -> &[f64] {
        &self.0
    }

    /// Kish's effective sample size, `(Σ v_i)² / Σ v_i²`: `n` at equal
    /// weights, and 1 when one sample carries all the weight.
    pub fn kish_ess(&self) -> f64 {
        let (sum, sum_sq) = self.0.iter().fold((0.0, 0.0), |(s, q), &v| (s + v, q + v * v));
        sum * sum / sum_sq
    }
}

/// A predictive distribution given as weighted samples: the samples of
/// positive weight in ascending order, each with its weight.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedSample {
    /// The samples of positive weight, ascending. Never empty.
    values: Vec<f64>,
    /// `weights[i]` is the weight of `values[i]`, divided by the computed
    /// sum of the weights.
    weights: Vec<f64>,
    /// `cumulative[i] = Σ_{j ≤ i} weights[j]`, computed as a partial sum of
    /// the given weights divided by their total, so the last entry is
    /// exactly 1.
    cumulative: Vec<f64>,
    /// Kish's effective sample size of the weights, `n*`.
    ess: f64,
}

impl WeightedSample {
    /// Pairs `values[i]` with `weights[i]`, drops every sample of weight
    /// zero, and sorts the rest by value. Refuses a length mismatch, and a
    /// sample of positive weight that is `NaN` or infinite; a sample of zero
    /// weight may hold any value, since it is never read.
    pub fn new(values: &[f64], weights: &Weights) -> Result<Self, WeightError> {
        let v = weights.as_slice();
        if values.len() != v.len() {
            return Err(WeightError::LengthMismatch { weights: v.len(), values: values.len() });
        }
        let mut live: Vec<(f64, f64)> = Vec::with_capacity(values.len());
        for (index, (&value, &weight)) in values.iter().zip(v).enumerate() {
            if weight == 0.0 {
                continue;
            }
            if !value.is_finite() {
                return Err(WeightError::NonFiniteValue { index, value });
            }
            live.push((value, weight));
        }
        // `Weights` sums to one within its tolerance, so at least one weight
        // is positive and `live` is not empty.
        live.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut partial = Vec::with_capacity(live.len());
        let mut running = 0.0;
        for &(_, w) in &live {
            running += w;
            partial.push(running);
        }
        let total = running;
        Ok(WeightedSample {
            values: live.iter().map(|&(x, _)| x).collect(),
            weights: live.iter().map(|&(_, w)| w / total).collect(),
            cumulative: partial.iter().map(|s| s / total).collect(),
            ess: weights.kish_ess(),
        })
    }

    /// The weighted quantile at level `p` (clamped to `[0, 1]`), by the
    /// weighted type-7 estimator of Akinshin (2023, "Weighted quantile
    /// estimators", arXiv:2304.07265v1, §6, with Kish's effective sample
    /// size of §3, Eq. 1).
    ///
    /// With the samples ascending, `t_i` the cumulative weight of the first
    /// `i` of them (`t_0 = 0`, `t_n = 1`), and `n* = 1/Σ v_i²`,
    ///
    /// ```text
    /// h    = (n* − 1)·p + 1
    /// F(t) = clamp(n*·t − h + 1, 0, 1)        the uniform CDF on [(h−1)/n*, h/n*]
    /// Q(p) = Σ_i (F(t_i) − F(t_{i−1}))·x_i
    /// ```
    ///
    /// `Q(p)` is the mean of the weighted empirical quantile function over a
    /// window of probability of width `1/n*`, placed at `p·(1 − 1/n*)`. So it
    /// is non-decreasing in `p`, lies within the range of the samples, and
    /// depends on the samples only through the weight at each distinct
    /// value: neither a sample of zero weight nor the order of tied values
    /// changes it.
    ///
    /// At equal weights it is the type-7 quantile (Hyndman & Fan 1996,
    /// definition 7; R's default). Then `n* = n`, `t_i = i/n`, and the window
    /// is `[(h−1)/n, h/n]`. Writing `h − 1 = (n − 1)p = j + f`, with `j` an
    /// integer and `0 ≤ f < 1`, the window covers `(1 − f)/n` of the cell
    /// `[j/n, (j+1)/n]` of `x_(j+1)` and `f/n` of the cell of `x_(j+2)`, so
    /// `Q(p) = (1 − f)·x_(j+1) + f·x_(j+2)`, the type-7 interpolation. The
    /// paper sets this agreement as its requirement R1 (§2); the derivation
    /// here is ours.
    ///
    /// Away from equal weights the window can span several samples. The
    /// level-0 quantile is then the mean of the lowest `1/n*` of the
    /// probability, and equals the smallest sample only when that sample's
    /// weight is at least `1/n*`; likewise at level 1.
    pub fn quantile(&self, p: f64) -> f64 {
        let n = self.values.len();
        if n == 1 {
            return self.values[0];
        }
        let ess = self.ess;
        let h = (ess - 1.0) * p.clamp(0.0, 1.0) + 1.0;
        let upper = h / ess;
        let lower = (h - 1.0) / ess;
        let f = |t: f64| (ess * t - h + 1.0).clamp(0.0, 1.0);
        // The first sample whose cell ends above the window's start.
        let first = self.cumulative.partition_point(|&t| t <= lower).min(n - 1);
        let base = self.values[first];
        let mut f_prev = f(if first == 0 { 0.0 } else { self.cumulative[first - 1] });
        let mut offset = 0.0;
        for i in first..n {
            let f_i = f(self.cumulative[i]);
            offset += (f_i - f_prev) * (self.values[i] - base);
            f_prev = f_i;
            if self.cumulative[i] >= upper {
                break;
            }
        }
        // Accumulated relative to the window's lowest sample, so a window
        // over one value returns that value exactly, and the arithmetic at
        // equal weights is the type-7 rule's `x_lo + f·(x_hi − x_lo)`.
        base + offset
    }

    /// The weighted mean, `Σ_i v_i x_i`.
    pub fn mean(&self) -> f64 {
        self.values.iter().zip(&self.weights).map(|(x, v)| v * x).sum()
    }

    /// An estimate of the CRPS of the distribution the samples represent,
    /// at the observation `y`:
    ///
    /// ```text
    /// Σ_i v_i |x_i − y|  −  ½ Σ_{i≠j} v_i v_j |x_i − x_j| / Σ_{i≠j} v_i v_j
    /// ```
    ///
    /// where `Σ_{i≠j} v_i v_j = 1 − Σ_i v_i²`. It has two guarantees. At
    /// equal weights it is the fair estimator
    /// [`crate::trace::crps_sample_fair`], since `Σ_{i≠j} v_i v_j` is then
    /// `(n − 1)/n` and the pairwise term `Σ_{i≠j}|x_i − x_j| / (2n(n − 1))`.
    /// And it converges to the CRPS of that distribution as the samples
    /// grow in number and the largest weight goes to zero, because the
    /// normaliser goes to one and both sums converge to their expectations
    /// under the weighted empirical distribution. It is not unbiased:
    /// importance-weighted samples are not draws from the distribution, and
    /// the normaliser counts the samples as if they were independent.
    ///
    /// Computed in O(n) on the sorted samples: with `S_k` the weight of the
    /// `k` smallest samples and `R_k = 1 − S_k` the weight of the others,
    /// `½ Σ_{i≠j} v_i v_j |x_i − x_j| = Σ_k (x_(k+1) − x_(k))·S_k·R_k`, a
    /// sum of non-negative terms, and `Σ_{i≠j} v_i v_j = 2 Σ_k v_(k) R_k`,
    /// which keeps its relative precision when one weight is close to one.
    /// One sample of positive weight has no pairwise term and scores
    /// `|x − y|`.
    pub fn crps(&self, y: f64) -> f64 {
        let n = self.values.len();
        let absolute: f64 = self.values.iter().zip(&self.weights).map(|(x, v)| v * (x - y).abs()).sum();
        if n == 1 {
            return absolute;
        }
        // above[k] = Σ_{j > k} v_j, summed from the top so that a small tail
        // weight is not the difference of two numbers near one.
        let mut above = vec![0.0; n];
        for k in (0..n - 1).rev() {
            above[k] = above[k + 1] + self.weights[k + 1];
        }
        let mut below = 0.0;
        let mut half_pairwise = 0.0;
        let mut pair_mass = 0.0;
        // The n − 1 gaps between neighbours, the weight of the lower one and
        // the weight above it.
        for ((pair, &w), &a) in self.values.windows(2).zip(&self.weights).zip(&above) {
            below += w;
            half_pairwise += (pair[1] - pair[0]) * below * a;
            pair_mass += w * a;
        }
        absolute - half_pairwise / (2.0 * pair_mass)
    }

    /// The randomized probability integral transform of `y`,
    /// `P(X < y) + u·P(X = y)` under the weighted distribution, with `u` the
    /// caller's uniform draw: the weighted form of
    /// [`crate::trace::pit_sample_randomized`], with ties found by exact
    /// equality as there.
    pub fn pit_randomized(&self, y: f64, u: f64) -> f64 {
        let below = self.values.partition_point(|&x| x < y);
        let at_or_below = self.values.partition_point(|&x| x <= y);
        let mass = |k: usize| if k == 0 { 0.0 } else { self.cumulative[k - 1] };
        let lt = mass(below);
        lt + u * (mass(at_or_below) - lt)
    }

    /// Whether `y` lies in the central interval at `level`, between the
    /// quantiles at `(1 − level)/2` and `(1 + level)/2`, ends included.
    pub fn covers(&self, level: f64, y: f64) -> bool {
        let tail = (1.0 - level) / 2.0;
        self.quantile(tail) <= y && y <= self.quantile(1.0 - tail)
    }

    /// The weighted interval score of `y` against the quantiles of this
    /// distribution at the forecast hubs' levels ([`HUB_LEVELS`]), by
    /// [`interval::weighted_interval_score`]. `None` only if rounding left
    /// two of the quantiles out of order.
    pub fn wis(&self, y: f64) -> Option<Wis> {
        let q: Vec<f64> = HUB_LEVELS.iter().map(|&p| self.quantile(p)).collect();
        let (median, intervals) = interval::intervals_of(&HUB_LEVELS, &q)?;
        interval::weighted_interval_score(median, &intervals, y)
    }
}

/// The log score of a weighted prediction, `log Σ_i v_i p_i`, from the log
/// density `log p_i` of the observation at each sample. Computed by
/// log-sum-exp over the samples of positive weight, so it is finite
/// wherever the densities are not all zero, however small they are. A
/// sample of zero weight is skipped, whatever its log density holds; a
/// sample of positive weight and log density −∞ adds nothing. Refuses a
/// length mismatch and a `NaN` log density at positive weight.
///
/// At equal weights it is `log_sum_exp(log p) − log n`, the log of the mean
/// density.
pub fn log_score(log_densities: &[f64], weights: &Weights) -> Result<f64, WeightError> {
    let v = weights.as_slice();
    if log_densities.len() != v.len() {
        return Err(WeightError::LengthMismatch { weights: v.len(), values: log_densities.len() });
    }
    let mut terms = Vec::with_capacity(v.len());
    for (index, (&lp, &w)) in log_densities.iter().zip(v).enumerate() {
        if w == 0.0 {
            continue;
        }
        if lp.is_nan() {
            return Err(WeightError::NanLogDensity { index });
        }
        terms.push(w.ln() + lp);
    }
    Ok(numerics::log_sum_exp(&terms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{crps_sample_fair, pit_sample_randomized, sample_quantile_sorted};

    /// How far a weighted rule at equal weights may differ from its
    /// unweighted counterpart, in units of `n·ε` times the largest absolute
    /// sample (or 1). The two compute one quantity by different sums of `n`
    /// terms, and a recursive sum of `n` terms rounds by at most `(n − 1)·ε`
    /// times the sum of their magnitudes (Higham 2002, §4.2).
    const EQUAL_WEIGHT_ULPS_PER_SAMPLE: f64 = 4.0;

    fn tol(n: usize, scale: f64) -> f64 {
        EQUAL_WEIGHT_ULPS_PER_SAMPLE * n.max(1) as f64 * f64::EPSILON * scale
    }

    fn scale(x: &[f64]) -> f64 {
        x.iter().fold(1.0_f64, |m, v| m.max(v.abs()))
    }

    fn assert_close(a: f64, b: f64, tolerance: f64, what: &str) {
        assert!((a - b).abs() <= tolerance, "{what}: {a} vs {b} (difference {:e}, allowed {tolerance:e})", (a - b).abs());
    }

    /// A deterministic sequence in [0, 1) (Knuth's MMIX linear congruential
    /// generator), so the generated cases are the same on every run.
    fn uniforms(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 11) as f64 / (1u64 << 53) as f64
            })
            .collect()
    }

    /// Samples covering one value, two, ties, all-equal, counts with many
    /// ties, continuous values, and values far from zero.
    fn cases() -> Vec<Vec<f64>> {
        let counts: Vec<f64> = uniforms(1, 500).iter().map(|u| (u * 6.0).floor()).collect();
        let continuous: Vec<f64> = uniforms(2, 1000).iter().map(|u| 40.0 * u - 10.0).collect();
        let offset: Vec<f64> = uniforms(3, 300).iter().map(|u| 1.0e6 + 25.0 * u).collect();
        vec![
            vec![7.0],
            vec![3.0, -1.0],
            vec![2.0, 2.0],
            vec![5.0, 2.0, 2.0, 1.0, 2.0],
            vec![4.0; 9],
            vec![0.0, 0.0, 1.0, 3.0, 3.0, 3.0, 10.0],
            counts,
            continuous,
            offset,
        ]
    }

    fn equal(x: &[f64]) -> WeightedSample {
        WeightedSample::new(x, &Weights::equal(x.len()).unwrap()).unwrap()
    }

    fn sample(x: &[f64], v: &[f64]) -> WeightedSample {
        WeightedSample::new(x, &Weights::new(v.to_vec()).unwrap()).unwrap()
    }

    fn sorted(x: &[f64]) -> Vec<f64> {
        let mut s = x.to_vec();
        s.sort_by(f64::total_cmp);
        s
    }

    /// Random normalised weights, some exactly zero when `zeros` is set.
    fn random_weights(seed: u64, n: usize, zeros: bool) -> Vec<f64> {
        let raw: Vec<f64> = uniforms(seed, n)
            .iter()
            .enumerate()
            .map(|(i, u)| if zeros && i % 5 == 3 { 0.0 } else { 0.05 + u * u * 3.0 })
            .collect();
        let total: f64 = raw.iter().sum();
        raw.iter().map(|w| w / total).collect()
    }

    /// The weighted CRPS by its definition, the O(n²) double sum.
    fn crps_direct(x: &[f64], v: &[f64], y: f64) -> f64 {
        let term1: f64 = x.iter().zip(v).map(|(xi, vi)| vi * (xi - y).abs()).sum();
        let mut pairs = 0.0;
        let mut norm = 0.0;
        for i in 0..x.len() {
            for j in 0..x.len() {
                if i != j {
                    pairs += v[i] * v[j] * (x[i] - x[j]).abs();
                    norm += v[i] * v[j];
                }
            }
        }
        if norm == 0.0 {
            term1
        } else {
            term1 - 0.5 * pairs / norm
        }
    }

    // ── Reduction to the unweighted rules at equal weights ──────────────

    #[test]
    fn the_weighted_quantile_at_equal_weights_is_the_type_7_quantile() {
        let levels: Vec<f64> = [0.0, 1.0, 0.33, 0.5].iter().chain(HUB_LEVELS.iter()).copied().collect();
        for x in cases() {
            let w = equal(&x);
            let s = sorted(&x);
            for &p in &levels {
                assert_close(w.quantile(p), sample_quantile_sorted(&s, p), tol(x.len(), scale(&x)), &format!("n = {}, p = {p}", x.len()));
            }
        }
    }

    #[test]
    fn the_weighted_crps_at_equal_weights_is_the_fair_crps() {
        for x in cases() {
            let w = equal(&x);
            for y in [-20.0, 0.0, 2.0, 3.5, 1.0e6 + 3.0] {
                assert_close(w.crps(y), crps_sample_fair(&x, y), tol(x.len(), scale(&x).max(y.abs())), &format!("n = {}, y = {y}", x.len()));
            }
        }
    }

    #[test]
    fn the_weighted_pit_mean_coverage_and_wis_at_equal_weights_are_the_unweighted_ones() {
        for x in cases() {
            let w = equal(&x);
            let s = sorted(&x);
            let sc = scale(&x);
            let mean = x.iter().sum::<f64>() / x.len() as f64;
            assert_close(w.mean(), mean, tol(x.len(), sc), &format!("mean, n = {}", x.len()));
            for y in [-20.0, 0.0, 2.0, 3.0, 4.0, 1.0e6 + 3.0] {
                for u in [0.0, 0.3, 1.0] {
                    assert_close(w.pit_randomized(y, u), pit_sample_randomized(&x, y, u), tol(x.len(), 1.0), "pit");
                }
                let q = |p: f64| sample_quantile_sorted(&s, p);
                let hub: Vec<f64> = HUB_LEVELS.iter().map(|&p| q(p)).collect();
                let (median, intervals) = interval::intervals_of(&HUB_LEVELS, &hub).unwrap();
                let want = interval::weighted_interval_score(median, &intervals, y).unwrap();
                let got = w.wis(y).unwrap();
                let wsc = tol(x.len(), sc.max(y.abs()));
                assert_close(got.wis, want.wis, wsc, "wis");
                assert_close(got.dispersion, want.dispersion, wsc, "dispersion");
                assert_close(got.overprediction, want.overprediction, wsc, "overprediction");
                assert_close(got.underprediction, want.underprediction, wsc, "underprediction");
                for level in [0.5, 0.9] {
                    let tail = (1.0 - level) / 2.0;
                    // Coverage compares y with two quantiles, so it can differ
                    // only where y is within rounding of an end.
                    let (lo, hi) = (q(tail), q(1.0 - tail));
                    let near_end = (y - lo).abs() <= wsc || (y - hi).abs() <= wsc;
                    if !near_end {
                        assert_eq!(w.covers(level, y), lo <= y && y <= hi, "coverage at {level}, y = {y}, n = {}", x.len());
                    }
                }
            }
        }
    }

    #[test]
    fn the_weighted_log_score_at_equal_weights_is_the_log_mean_density() {
        for n in [1usize, 2, 7, 1000] {
            let ll: Vec<f64> = uniforms(n as u64, n).iter().map(|u| -3.0 - 40.0 * u).collect();
            let want = numerics::log_sum_exp(&ll) - (n as f64).ln();
            let got = log_score(&ll, &Weights::equal(n).unwrap()).unwrap();
            assert_close(got, want, tol(n, want.abs()), &format!("n = {n}"));
        }
    }

    // ── Hand computations on small weighted samples ─────────────────────

    /// Akinshin (2023), Example 13: x = 1..5, w̄ = (3, 1, 0, 1, 4)/9.
    /// n* = 1/Σw̄² = 81/27 = 3, h* = (3 − 1)·0.5 + 1 = 2, so F*(t) =
    /// clamp(3t − 1, 0, 1), the uniform on [1/3, 2/3]. The cumulative
    /// weights are t* = (3, 4, 4, 5, 9)/9, so the cells' weights are
    /// F(4/9) − F(3/9) = 1/3, 0, F(5/9) − F(4/9) = 1/3 and 1 − F(5/9) = 1/3,
    /// and Q = (2 + 4 + 5)/3 = 11/3.
    #[test]
    fn the_weighted_quantile_reproduces_akinshins_example() {
        let w = sample(&[1.0, 2.0, 3.0, 4.0, 5.0], &[3.0 / 9.0, 1.0 / 9.0, 0.0, 1.0 / 9.0, 4.0 / 9.0]);
        assert!((w.quantile(0.5) - 11.0 / 3.0).abs() < 1e-14, "{}", w.quantile(0.5));
    }

    /// x = (0, 10), v = (0.25, 0.75): n* = 1/(0.0625 + 0.5625) = 1.6, and the
    /// cumulative weights are (0.25, 1).
    ///   p = 0.5:  h = 1.3,  F(t) = clamp(1.6t − 0.3):  F(0.25) = 0.1, so
    ///             Q = 0.1·0 + 0.9·10 = 9.
    ///   p = 0.25: h = 1.15, F(t) = clamp(1.6t − 0.15): F(0.25) = 0.25, Q = 7.5.
    ///   p = 0.75: h = 1.45, F(0.25) = clamp(−0.05) = 0, Q = 10.
    ///   p = 0:    h = 1,    F(0.25) = 0.4, Q = 6.
    /// The 50% central interval is [7.5, 10].
    #[test]
    fn the_weighted_quantiles_and_coverage_equal_a_hand_computation() {
        let w = sample(&[10.0, 0.0], &[0.75, 0.25]);
        for (p, q) in [(0.5, 9.0), (0.25, 7.5), (0.75, 10.0), (0.0, 6.0), (1.0, 10.0)] {
            assert!((w.quantile(p) - q).abs() < 1e-14, "p = {p}: {} vs {q}", w.quantile(p));
        }
        assert!(w.covers(0.5, 8.0) && w.covers(0.5, 10.0));
        assert!(!w.covers(0.5, 7.0) && !w.covers(0.5, 10.5));
    }

    /// x = (0, 1, 3), v = (0.5, 0.25, 0.25), y = 2:
    ///   Σ v|x − y|           = 0.5·2 + 0.25·1 + 0.25·1             = 1.5
    ///   Σ_{i<j} v_i v_j |Δx|  = 0.125·1 + 0.125·3 + 0.0625·2        = 0.625
    ///   Σ_{i≠j} v_i v_j       = 1 − (0.25 + 0.0625 + 0.0625)        = 0.625
    ///   CRPS = 1.5 − ½·(2·0.625)/0.625 = 0.5.
    #[test]
    fn the_weighted_crps_equals_a_hand_computation() {
        let w = sample(&[3.0, 0.0, 1.0], &[0.25, 0.5, 0.25]);
        assert!((w.crps(2.0) - 0.5).abs() < 1e-15, "{}", w.crps(2.0));
        // One sample: no pairwise term.
        assert_eq!(sample(&[4.0, 9.0], &[1.0, 0.0]).crps(6.5), 2.5);
    }

    #[test]
    fn the_sorted_crps_equals_the_direct_double_sum() {
        let x: Vec<f64> = uniforms(11, 400).iter().map(|u| (u * 30.0).floor() * 0.5).collect();
        for zeros in [false, true] {
            let v = random_weights(12, x.len(), zeros);
            let w = sample(&x, &v);
            for y in [-3.0, 0.0, 4.5, 7.25, 20.0] {
                let direct = crps_direct(&x, &v, y);
                assert!((w.crps(y) - direct).abs() < 1e-12 * direct.abs().max(1.0), "y = {y}: {} vs {direct}", w.crps(y));
            }
        }
    }

    /// x = (1, 2, 2, 5), v = (0.1, 0.2, 0.3, 0.4):
    ///   y = 2, u = 0.25: P(X < 2) + u·P(X = 2) = 0.1 + 0.25·0.5 = 0.225;
    ///   y = 3: 0.6 whatever u; y = 0: 0; y = 5, u = 0.5: 0.6 + 0.5·0.4 = 0.8.
    /// The mean is 0.1 + 0.4 + 0.6 + 2.0 = 3.1.
    #[test]
    fn the_weighted_pit_and_mean_equal_a_hand_computation() {
        let w = sample(&[2.0, 5.0, 1.0, 2.0], &[0.2, 0.4, 0.1, 0.3]);
        assert!((w.pit_randomized(2.0, 0.25) - 0.225).abs() < 1e-15);
        assert!((w.pit_randomized(3.0, 0.9) - 0.6).abs() < 1e-15);
        assert_eq!(w.pit_randomized(0.0, 0.7), 0.0);
        assert!((w.pit_randomized(5.0, 0.5) - 0.8).abs() < 1e-15);
        assert_eq!(w.pit_randomized(6.0, 0.5), 1.0);
        assert!((w.mean() - 3.1).abs() < 1e-15);
    }

    /// p = (0.2, 0.6), v = (0.25, 0.75): Σ v p = 0.05 + 0.45 = 0.5.
    #[test]
    fn the_weighted_log_score_equals_a_hand_computation() {
        let ll = [0.2_f64.ln(), 0.6_f64.ln()];
        let got = log_score(&ll, &Weights::new(vec![0.25, 0.75]).unwrap()).unwrap();
        assert!((got - 0.5_f64.ln()).abs() < 1e-15, "{got}");
        // Far below the f64 range of exp(): still finite.
        let got = log_score(&[-2000.0, -2001.0], &Weights::new(vec![0.5, 0.5]).unwrap()).unwrap();
        let want = -2000.0 + (0.5 * (1.0 + (-1.0_f64).exp())).ln();
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    }

    // ── Zero weights, refusals and invariances ──────────────────────────

    #[test]
    fn a_sample_of_zero_weight_is_absent_from_every_rule() {
        let live = [1.0, 2.0, 2.0, 5.0, 8.0];
        let v = [0.1, 0.2, 0.3, 0.15, 0.25];
        let with_dead = [100.0, 1.0, f64::NAN, 2.0, 2.0, -50.0, 5.0, f64::INFINITY, 8.0];
        let v_dead = [0.0, 0.1, 0.0, 0.2, 0.3, 0.0, 0.15, 0.0, 0.25];
        let a = sample(&live, &v);
        let b = sample(&with_dead, &v_dead);
        assert_eq!(a, b);
        for p in [0.0, 0.1, 0.5, 0.95, 1.0] {
            assert_eq!(a.quantile(p), b.quantile(p));
        }
        for y in [0.0, 2.0, 6.0, 100.0] {
            assert_eq!(a.crps(y), b.crps(y));
            assert_eq!(a.pit_randomized(y, 0.4), b.pit_randomized(y, 0.4));
            assert_eq!(a.wis(y), b.wis(y));
        }
        assert_eq!(a.mean(), b.mean());

        // Dead particles in the log score: density −∞, or even NaN, at weight 0.
        let ll = [0.2_f64.ln(), f64::NEG_INFINITY, 0.6_f64.ln(), f64::NAN];
        let got = log_score(&ll, &Weights::new(vec![0.25, 0.0, 0.75, 0.0]).unwrap()).unwrap();
        assert!((got - 0.5_f64.ln()).abs() < 1e-15, "{got}");
        // A live particle of density zero is a term of zero, not a NaN.
        let got = log_score(&[f64::NEG_INFINITY, 0.0], &Weights::new(vec![0.5, 0.5]).unwrap()).unwrap();
        assert!((got - 0.5_f64.ln()).abs() < 1e-15, "{got}");
        let got = log_score(&[f64::NEG_INFINITY], &Weights::equal(1).unwrap()).unwrap();
        assert_eq!(got, f64::NEG_INFINITY);
    }

    #[test]
    fn mismatched_or_non_finite_samples_of_positive_weight_are_refused() {
        let v = Weights::new(vec![0.5, 0.5]).unwrap();
        assert_eq!(WeightedSample::new(&[1.0], &v), Err(WeightError::LengthMismatch { weights: 2, values: 1 }));
        assert!(matches!(
            WeightedSample::new(&[1.0, f64::NAN], &v),
            Err(WeightError::NonFiniteValue { index: 1, .. })
        ));
        assert!(matches!(
            WeightedSample::new(&[f64::NEG_INFINITY, 1.0], &v),
            Err(WeightError::NonFiniteValue { index: 0, .. })
        ));
        assert_eq!(log_score(&[0.0], &v), Err(WeightError::LengthMismatch { weights: 2, values: 1 }));
        assert_eq!(log_score(&[0.0, f64::NAN], &v), Err(WeightError::NanLogDensity { index: 1 }));
    }

    /// The order the samples arrive in, including the order of tied values
    /// of unequal weight, does not change any rule.
    #[test]
    fn the_rules_do_not_depend_on_the_order_of_the_samples() {
        let x = [3.0, 1.0, 3.0, 2.0, 3.0, 0.0, 2.0];
        let v = [0.05, 0.1, 0.3, 0.2, 0.1, 0.15, 0.1];
        let a = sample(&x, &v);
        let rx: Vec<f64> = x.iter().rev().copied().collect();
        let rv: Vec<f64> = v.iter().rev().copied().collect();
        let b = sample(&rx, &rv);
        for p in [0.0, 0.05, 0.3, 0.5, 0.71, 0.9, 1.0] {
            assert!((a.quantile(p) - b.quantile(p)).abs() < 1e-14, "p = {p}");
        }
        for y in [0.0, 2.0, 2.5, 3.0] {
            assert!((a.crps(y) - b.crps(y)).abs() < 1e-14);
            assert!((a.pit_randomized(y, 0.5) - b.pit_randomized(y, 0.5)).abs() < 1e-15);
        }
    }

    /// The quantile function is non-decreasing in its level, and stays within
    /// the range of the samples.
    #[test]
    fn the_weighted_quantile_is_monotone_and_within_the_sample_range() {
        let x: Vec<f64> = uniforms(21, 300).iter().map(|u| (u * 12.0).floor()).collect();
        for zeros in [false, true] {
            let w = sample(&x, &random_weights(22, x.len(), zeros));
            let mut last = f64::NEG_INFINITY;
            for k in 0..=1000 {
                let q = w.quantile(k as f64 / 1000.0);
                assert!(q >= last - 1e-12, "level {k}/1000: {q} < {last}");
                assert!((0.0..=11.0).contains(&q));
                last = q;
            }
        }
    }

    #[test]
    fn weights_that_are_not_finite_non_negative_and_normalised_are_refused() {
        assert_eq!(Weights::new(vec![]), Err(WeightError::Empty));
        assert_eq!(Weights::equal(0), Err(WeightError::Empty));
        assert!(matches!(
            Weights::new(vec![0.5, f64::NAN, 0.5]),
            Err(WeightError::NonFiniteWeight { index: 1, .. })
        ));
        assert!(matches!(
            Weights::new(vec![f64::INFINITY, 0.0]),
            Err(WeightError::NonFiniteWeight { index: 0, .. })
        ));
        assert_eq!(
            Weights::new(vec![0.75, 0.5, -0.25]),
            Err(WeightError::NegativeWeight { index: 2, weight: -0.25 })
        );
        // Unnormalised weights are refused, not normalised.
        assert!(matches!(Weights::new(vec![1.0, 1.0]), Err(WeightError::NotNormalised { sum, .. }) if sum == 2.0));
        assert!(matches!(Weights::new(vec![0.5, 0.25]), Err(WeightError::NotNormalised { .. })));
        assert!(matches!(Weights::new(vec![0.0, 0.0]), Err(WeightError::NotNormalised { .. })));
        assert!(matches!(Weights::new(vec![0.5, 0.5 + 1e-9]), Err(WeightError::NotNormalised { .. })));
    }

    #[test]
    fn weights_normalised_in_floating_point_are_accepted() {
        // Ten weights of 0.1 sum to 0.9999999999999999 in f64.
        let tenths = vec![0.1; 10];
        assert_ne!(tenths.iter().sum::<f64>(), 1.0);
        assert!(Weights::new(tenths).is_ok());
        // Unequal weights normalised by their own sum.
        for n in [1usize, 2, 3, 7, 1000, 100_000] {
            let raw: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 7919) % 13) as f64).collect();
            let total: f64 = raw.iter().sum();
            let v: Vec<f64> = raw.iter().map(|w| w / total).collect();
            assert!(Weights::new(v).is_ok(), "n = {n}");
            assert!(Weights::equal(n).is_ok(), "n = {n}");
        }
        // Zero weights are allowed, as long as one is positive.
        assert!(Weights::new(vec![0.0, 1.0, 0.0]).is_ok());
    }

    #[test]
    fn the_kish_effective_size_is_n_at_equal_weights_and_one_at_a_single_weight() {
        assert!((Weights::equal(40).unwrap().kish_ess() - 40.0).abs() < 1e-12);
        assert_eq!(Weights::new(vec![0.0, 1.0, 0.0]).unwrap().kish_ess(), 1.0);
        // (Σv)²/Σv² = 1/(0.25² + 0.75²) = 1/0.625 = 1.6.
        assert!((Weights::new(vec![0.25, 0.75]).unwrap().kish_ess() - 1.6).abs() < 1e-15);
    }

    /// 200 draws of 500 particles, the size of a one-step or forecast row.
    #[test]
    fn the_reduction_holds_at_a_hundred_thousand_samples() {
        let x: Vec<f64> = uniforms(31, 100_000).iter().map(|u| (u * 50.0).floor()).collect();
        let w = equal(&x);
        let s = sorted(&x);
        for &p in HUB_LEVELS.iter() {
            assert_close(w.quantile(p), sample_quantile_sorted(&s, p), tol(x.len(), scale(&x)), &format!("p = {p}"));
        }
        for y in [0.0, 10.5, 25.0, 60.0] {
            assert_close(w.crps(y), crps_sample_fair(&x, y), tol(x.len(), scale(&x)), &format!("y = {y}"));
            assert_close(w.pit_randomized(y, 0.3), pit_sample_randomized(&x, y, 0.3), tol(x.len(), 1.0), "pit");
        }
    }
}
