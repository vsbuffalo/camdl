//! Time-axis validation and substep counting.
//!
//! An effect's firing step is not computed here. It is
//! [`crate::effect_plan::fire_step`], on the run's own grid from `t_start` at
//! the run's `dt`, so the step always uses the `dt` the integrator runs at,
//! whatever `model.simulation.dt` says.

use crate::SimError;

/// Two times on the model's time axis closer than this are one instant: the
/// tolerance of every comparison that asks whether two observation times or
/// period boundaries are the same, in the filter's stops and in the command
/// line's training cut, conditioning rows and forecast origins, so both sides
/// draw the same boundaries. A stop is a row's label plus the declared span
/// and the next row's start is the next label; off a whole-unit axis
/// (`covers = day(time)` on a `'weeks` model, span `1/7`) the two arithmetics
/// land a few ulps apart on one boundary, and an exact comparison would read
/// that as a gap or an overlap. A date converted to model time carries the
/// same rounding. Well below any `dt` in use and far above f64 rounding at
/// any plausible time value.
pub const TIME_TIE_EPS: f64 = 1e-9;

/// Checks an integrator step `dt` before it maps times to step indices or
/// drives a substep loop. Returns [`SimError::Validation`] for a non-finite or
/// non-positive `dt`.
///
/// A `dt` of `0`, a negative, or `NaN`/`±∞` would otherwise put the
/// integrator in an infinite loop (`dt <= 0` never advances time) or corrupt
/// every step index (`NaN as i64 == 0`). The `debug_assert!`s in
/// [`interval_steps`] are compiled out of `--release`; this check runs in
/// every build, through `CompiledModel::validate_schedule` at each backend's
/// entry and through `EffectPlan::build` on a grid clock, so the failure is a
/// setup error rather than a stalled worker or a wrong answer.
pub fn validate_dt(dt: f64) -> Result<(), SimError> {
    if !dt.is_finite() {
        return Err(SimError::Validation(format!(
            "integrator step dt must be finite, got {dt}"
        )));
    }
    if dt <= 0.0 {
        return Err(SimError::Validation(format!(
            "integrator step dt must be positive, got {dt}"
        )));
    }
    Ok(())
}

/// Checks a `Regular` output schedule's step before it drives the
/// `output_times` enumeration loop. Returns [`SimError::Validation`] for a
/// non-finite or non-positive step.
///
/// `output_times` enumerates `start, start+step, …` with a
/// `while t <= t_end { t += step }` loop. A `step` of `0`, a negative, or
/// `NaN`/`±∞` never advances `t` past the bound, so the loop would run
/// forever. Called in every build from `CompiledModel::new`, so a bad step is
/// a setup error rather than a hung process.
pub fn validate_output_step(step: f64) -> Result<(), SimError> {
    if !step.is_finite() {
        return Err(SimError::Validation(format!(
            "output schedule step must be finite, got {step}"
        )));
    }
    if step <= 0.0 {
        return Err(SimError::Validation(format!(
            "output schedule step must be positive, got {step}; \
             an every-{step} cadence never advances the output cursor"
        )));
    }
    Ok(())
}

/// Checks a `Recurring` intervention schedule's period before it drives the
/// fire-time enumeration loop. Returns [`SimError::Validation`] for a
/// non-finite or non-positive period.
///
/// `intervention_fire_times` enumerates `start, start+period, …` with a
/// `while t <= end { t += period }` loop. A `period` of `0`, a negative, or
/// `NaN`/`±∞` never advances `t` past `end`, so the loop would run forever,
/// pushing fire times without bound. Called in every build from
/// `CompiledModel::new`, before that enumeration runs.
pub fn validate_recurrence_period(period: f64) -> Result<(), SimError> {
    if !period.is_finite() {
        return Err(SimError::Validation(format!(
            "recurring schedule period must be finite, got {period}"
        )));
    }
    if period <= 0.0 {
        return Err(SimError::Validation(format!(
            "recurring schedule period must be positive, got {period}; \
             a period of {period} never advances to the next fire time"
        )));
    }
    Ok(())
}

/// Checks that every scheduled fire time is finite.
///
/// A non-finite fire time (`NaN`/`±∞`, for example from a parametric
/// `at [...]` expression that divided by zero) would map to a meaningless
/// step index (`NaN as i64 == 0`) and fire an intervention at the wrong step.
/// Returns [`SimError::Validation`] naming the offending entry.
pub fn validate_fire_times(times: &[f64]) -> Result<(), SimError> {
    for (i, &t) in times.iter().enumerate() {
        if !t.is_finite() {
            return Err(SimError::Validation(format!(
                "scheduled fire time #{i} must be finite, got {t}"
            )));
        }
    }
    Ok(())
}

/// Number of `dt`-sized substeps spanning `[t0, t1]`, rounded to the nearest
/// whole count.
///
/// A count relative to `t0`, not an absolute step index; an effect's firing
/// step is [`crate::effect_plan::fire_step`]. Used for substep-loop bounds in
/// PGAS and for the substep offset of an observation from `t_start` in
/// `cli::caltime_load`.
///
/// Requires finite `t0 ≤ t1` and `dt > 0`; only `debug_assert!`s check this,
/// so a caller must validate `dt` with [`validate_dt`] first.
#[inline]
pub fn interval_steps(t0: f64, t1: f64, dt: f64) -> usize {
    debug_assert!(t1.is_finite() && t0.is_finite(),
        "interval_steps: non-finite t (t0={}, t1={})", t0, t1);
    debug_assert!(dt > 0.0, "interval_steps: non-positive dt = {}", dt);
    debug_assert!(t1 >= t0,
        "interval_steps: t1 ({}) < t0 ({})", t1, t0);
    ((t1 - t0) / dt).round() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_steps_basic() {
        assert_eq!(interval_steps(0.0, 7.0, 1.0), 7);
        assert_eq!(interval_steps(0.0, 7.0, 0.5), 14);
        assert_eq!(interval_steps(0.0, 7.0, 0.25), 28);
        // t_start ≠ 0 — relative count, not absolute index.
        assert_eq!(interval_steps(100.0, 107.0, 1.0), 7);
        assert_eq!(interval_steps(100.0, 107.0, 0.5), 14);
    }

    #[test]
    fn interval_steps_at_zero_t0_t1_returns_zero() {
        assert_eq!(interval_steps(5.0, 5.0, 1.0), 0);
    }

    #[test]
    fn interval_steps_rounds_to_nearest() {
        // Rounds to the nearest whole count.
        assert_eq!(interval_steps(0.0, 7.4, 1.0), 7);
        assert_eq!(interval_steps(0.0, 7.6, 1.0), 8);
    }

    #[test]
    fn interval_steps_panics_on_inverted_interval() {
        let result = std::panic::catch_unwind(|| interval_steps(7.0, 0.0, 1.0));
        assert!(result.is_err());
    }

    // ── validate_dt / validate_fire_times (gh#126) ──────────────────
    //
    // These checks must fire in release builds too: a bad dt or schedule is
    // rejected with a named error at construction, not passed because the
    // only guard was a `debug_assert!` compiled out of `--release`. The
    // rejection is asserted unconditionally (no `cfg!(debug_assertions)`
    // gate), so a regression to debug-only fails under `cargo test --release`.

    #[test]
    fn validate_dt_rejects_nonpositive_in_release() {
        // dt = 0 would put the integrator in an infinite loop; dt < 0 is
        // nonsense. Both must be a named Validation error, regardless of
        // build profile.
        let err = validate_dt(0.0).expect_err("dt = 0 must be rejected");
        assert!(matches!(err, crate::SimError::Validation(_)), "expected Validation, got {err:?}");
        assert!(format!("{err}").contains("dt"), "error must name dt: {err}");

        let err = validate_dt(-0.5).expect_err("dt < 0 must be rejected");
        assert!(matches!(err, crate::SimError::Validation(_)), "expected Validation, got {err:?}");
    }

    #[test]
    fn validate_dt_rejects_non_finite_in_release() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_dt(bad).expect_err("non-finite dt must be rejected");
            assert!(matches!(err, crate::SimError::Validation(_)),
                "expected Validation for dt={bad}, got {err:?}");
            assert!(format!("{err}").contains("dt"), "error must name dt: {err}");
        }
    }

    #[test]
    fn validate_dt_accepts_positive_finite() {
        assert!(validate_dt(1.0).is_ok());
        assert!(validate_dt(0.5).is_ok());
        assert!(validate_dt(1e-6).is_ok());
    }

    #[test]
    fn validate_fire_times_rejects_non_finite_in_release() {
        let err = validate_fire_times(&[1.0, f64::NAN, 3.0])
            .expect_err("non-finite fire time must be rejected");
        assert!(matches!(err, crate::SimError::Validation(_)), "expected Validation, got {err:?}");

        let err = validate_fire_times(&[f64::INFINITY])
            .expect_err("infinite fire time must be rejected");
        assert!(matches!(err, crate::SimError::Validation(_)), "expected Validation, got {err:?}");
    }

    #[test]
    fn validate_fire_times_accepts_finite() {
        assert!(validate_fire_times(&[0.0, 1.0, 258.0, 988.5]).is_ok());
    }

    // gh#257: the same infinite-loop hazard as `dt <= 0`, at two other
    // schedule-driving loops: `output_times` (`t += step`) and the
    // `Recurring` fire-time enumeration (`t += period`). A non-positive
    // output step or recurrence period is rejected with a named Validation
    // error at the boundary.

    #[test]
    fn validate_output_step_rejects_nonpositive() {
        let err = validate_output_step(0.0).expect_err("output step = 0 must be rejected");
        assert!(matches!(err, crate::SimError::Validation(_)), "expected Validation, got {err:?}");
        assert!(format!("{err}").contains("step"), "error must name the step: {err}");

        let err = validate_output_step(-1.0).expect_err("output step < 0 must be rejected");
        assert!(matches!(err, crate::SimError::Validation(_)), "expected Validation, got {err:?}");
    }

    #[test]
    fn validate_output_step_rejects_non_finite() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_output_step(bad).expect_err("non-finite output step must be rejected");
            assert!(matches!(err, crate::SimError::Validation(_)),
                "expected Validation for step={bad}, got {err:?}");
        }
    }

    #[test]
    fn validate_output_step_accepts_positive_finite() {
        assert!(validate_output_step(1.0).is_ok());
        assert!(validate_output_step(0.5).is_ok());
        assert!(validate_output_step(1e-6).is_ok());
    }

    #[test]
    fn validate_recurrence_period_rejects_nonpositive() {
        let err = validate_recurrence_period(0.0).expect_err("period = 0 must be rejected");
        assert!(matches!(err, crate::SimError::Validation(_)), "expected Validation, got {err:?}");
        assert!(format!("{err}").contains("period"), "error must name the period: {err}");

        let err = validate_recurrence_period(-7.0).expect_err("period < 0 must be rejected");
        assert!(matches!(err, crate::SimError::Validation(_)), "expected Validation, got {err:?}");
    }

    #[test]
    fn validate_recurrence_period_rejects_non_finite() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_recurrence_period(bad).expect_err("non-finite period must be rejected");
            assert!(matches!(err, crate::SimError::Validation(_)),
                "expected Validation for period={bad}, got {err:?}");
        }
    }

    #[test]
    fn validate_recurrence_period_accepts_positive_finite() {
        assert!(validate_recurrence_period(7.0).is_ok());
        assert!(validate_recurrence_period(1.0).is_ok());
    }

}
