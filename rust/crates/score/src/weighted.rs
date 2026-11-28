//! Scoring rules for a predictive distribution given as weighted samples.
//!
//! A weighted prediction is the mixture `Σ_i v_i δ_{x_i}` of samples `x_i`
//! with normalised weights `v_i ≥ 0`, `Σ_i v_i = 1`. Every summary of one
//! prediction (its quantiles, CRPS, randomized PIT, interval score,
//! coverage, mean and log score) is computed from that one mixture.
//!
//! The weights are checked once, by [`Weights::new`], and a value of
//! [`Weights`] is the proof that they are finite, non-negative and sum to
//! one within [`WEIGHT_SUM_TOLERANCE_PER_SAMPLE`]. A rule that takes it
//! cannot be handed unnormalised weights.

use std::fmt;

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
