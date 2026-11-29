//! Validated lists of the times at which a run stops, one type per role.
//!
//! The three boundary axes are all `Vec<f64>` but mean different things: output
//! (record a snapshot), effect (fire an intervention or event) and observation
//! (score the likelihood and reset the accumulator). Passing the wrong one to a
//! `Schedule` constructor would compile and produce a plausible but wrong
//! trajectory; a type per axis makes that swap a compile error. Rust has no
//! argument labels, so named constructor parameters would not catch it.
//!
//! Validation differs by axis because order means something different on each:
//!
//! - Output times carry no parallel index data, so they are sorted into
//!   ascending order ([`SortedFiniteTimes`]).
//! - An effect plan's firing instants (`times[i]` belongs to the plan's
//!   `batch(i)`) and observation times (indexed by observation position) must
//!   not be sorted: reordering would fire the wrong batch or misalign the
//!   observation index. Observation times are checked in place, and an input
//!   that is not strictly increasing is rejected. The plan's instants are built
//!   sorted and distinct by [`crate::effect_plan::EffectPlan`].
//!
//! The wrappers exist only at the construction boundary: the mode constructors on
//! [`crate::schedule::Schedule`] unwrap them to `Vec<f64>` immediately, so nothing
//! wrapped reaches the hot loop or the per-particle cursor.

use crate::compiled_model::CompiledModel;
use crate::error::SimError;

fn reject_non_finite(times: &[f64], axis: &str) -> Result<(), SimError> {
    if let Some(bad) = times.iter().copied().find(|t| !t.is_finite()) {
        return Err(SimError::Validation(format!(
            "{axis} time list contains a non-finite value ({bad}); all times must be finite"
        )));
    }
    Ok(())
}

fn reject_non_increasing(times: &[f64], axis: &str) -> Result<(), SimError> {
    for w in times.windows(2) {
        // NaN arm explicit: every comparison against NaN is false, so a bare
        // `w[0] >= w[1]` would read a NaN time as correctly increasing.
        if w[0].is_nan() || w[1].is_nan() || w[0] >= w[1] {
            return Err(SimError::Validation(format!(
                "{axis} times must be strictly increasing; found {} followed by {}",
                w[0], w[1]
            )));
        }
    }
    Ok(())
}

/// A finite, ascending list of times, made by sorting a list that has no parallel
/// index data. Not for an effect plan's instants or observation times, whose
/// order must be kept (see the module header). Duplicates are kept.
#[derive(Clone, Debug)]
pub struct SortedFiniteTimes(Vec<f64>);

impl SortedFiniteTimes {
    pub fn new(mut times: Vec<f64>) -> Result<Self, SimError> {
        reject_non_finite(&times, "boundary")?;
        times.sort_by(f64::total_cmp);
        Ok(SortedFiniteTimes(times))
    }

    pub(crate) fn into_vec(self) -> Vec<f64> {
        self.0
    }
}

/// Trajectory-snapshot times (where a backend records a [`crate::state::Snapshot`]).
/// An independent list — sorted into canonical order.
#[derive(Clone, Debug)]
pub struct OutputTimes(Vec<f64>);

impl OutputTimes {
    /// The output times the model's output schedule enumerates up to
    /// `simulation.t_end`, checked finite and sorted.
    pub fn from_model(model: &CompiledModel) -> Result<Self, SimError> {
        Ok(OutputTimes(
            SortedFiniteTimes::new(crate::output::output_times(
                &model.model.output.times,
                model.model.simulation.t_end,
            ))?
            .into_vec(),
        ))
    }

    pub(crate) fn into_vec(self) -> Vec<f64> {
        self.0
    }

    /// Keeps only output times at or after `min_time`. The ODE backend uses it
    /// under a coarse `burnin_dt` (in the forward run and in
    /// `integrate_obs_sensitivity`) to drop the dense unscored burn-in output
    /// boundaries, so a coarse warm-up step is not clipped back to the fine
    /// output grid. Scoring is unaffected: no observation lies before the
    /// cutoff, and the incidence those boundaries would have split is additive,
    /// so the total at the first observation is the same apart from the coarse
    /// discretization itself. The caller subtracts the observation-coincidence
    /// tolerance (`OBS_COINCIDENCE_EPS`) from `min_time` so an output that falls
    /// just below its coincident observation is kept.
    pub(crate) fn retained_from(self, min_time: f64) -> Self {
        OutputTimes(self.0.into_iter().filter(|&t| t >= min_time).collect())
    }
}

/// Scheduled-effect boundary times.
#[derive(Clone, Debug)]
pub struct EffectTimes(Vec<f64>);

impl EffectTimes {
    /// An [`crate::effect_plan::EffectPlan`]'s firing instants, index-aligned
    /// with its batches. The plan built them from validated fire times, sorted
    /// and distinct, so there is nothing left to check.
    pub(crate) fn from_plan_times(times: Vec<f64>) -> Self {
        debug_assert!(times.windows(2).all(|w| w[0] < w[1]), "plan times not strictly ascending");
        EffectTimes(times)
    }

    pub(crate) fn into_vec(self) -> Vec<f64> {
        self.0
    }
}

/// Observation boundary times, where the inference filters score the likelihood
/// and reset the accumulator. Indexed by observation position, so the order is
/// kept: an input that is not strictly increasing is rejected, not reordered.
/// Sorting would break the alignment with the observation index, and
/// coincident observations are an upstream error the loader already rejects.
#[derive(Clone, Debug)]
pub struct ObsTimes(Vec<f64>);

impl ObsTimes {
    pub fn new(times: Vec<f64>) -> Result<Self, SimError> {
        reject_non_finite(&times, "observation")?;
        reject_non_increasing(&times, "observation")?;
        Ok(ObsTimes(times))
    }

    /// The last (largest) observation time, the natural `t_end` for an
    /// inference window; `None` for an empty list.
    pub(crate) fn last(&self) -> Option<f64> {
        self.0.last().copied()
    }

    pub(crate) fn into_vec(self) -> Vec<f64> {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_finite_rejects_non_finite_and_sorts() {
        assert!(SortedFiniteTimes::new(vec![1.0, f64::NAN, 2.0]).is_err(), "NaN rejected");
        assert!(SortedFiniteTimes::new(vec![1.0, f64::INFINITY]).is_err(), "inf rejected");
        // Sorts (independent list); does not dedup.
        let s = SortedFiniteTimes::new(vec![3.0, 1.0, 2.0, 2.0]).unwrap();
        assert_eq!(s.into_vec(), vec![1.0, 2.0, 2.0, 3.0]);
    }

    #[test]
    fn obs_times_preserve_order_and_reject_non_increasing() {
        // Order preserved (already increasing).
        assert_eq!(ObsTimes::new(vec![1.0, 2.5, 7.3]).unwrap().into_vec(), vec![1.0, 2.5, 7.3]);
        // Out-of-order is rejected, not sorted (that would misalign the obs
        // index).
        assert!(ObsTimes::new(vec![3.0, 1.0, 2.0]).is_err(), "non-increasing rejected, not sorted");
        // Coincident obs rejected (strictly increasing); non-finite rejected.
        assert!(ObsTimes::new(vec![1.0, 1.0]).is_err(), "duplicate obs rejected");
        assert!(ObsTimes::new(vec![f64::NAN]).is_err());
        // Empty / single are fine.
        assert!(ObsTimes::new(vec![]).is_ok());
        assert!(ObsTimes::new(vec![4.0]).is_ok());
    }

    /// The monotonicity guard carries its own NaN arm, behind the
    /// `reject_non_finite` pass that normally catches NaN first. Pinned
    /// directly because it is a second line of defence: any caller that
    /// validates order without validating finiteness relies on it, and a bare
    /// `>=` / `>` is false for NaN, which would read as "ordered".
    #[test]
    fn monotonicity_guards_reject_nan_on_their_own() {
        assert!(reject_non_increasing(&[1.0, f64::NAN], "t").is_err(), "NaN as the later time");
        assert!(reject_non_increasing(&[f64::NAN, 1.0], "t").is_err(), "NaN as the earlier time");
        // Negative control: the guards still accept what they should.
        assert!(reject_non_increasing(&[1.0, 2.0, 3.0], "t").is_ok());
        assert!(reject_non_increasing(&[1.0, 1.0], "t").is_err(), "strict: coincident rejected");
    }
}
