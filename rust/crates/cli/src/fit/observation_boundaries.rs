//! The observation boundaries of a run: the times at which some row of some
//! stream ends, rows whose value is `NA` included, together with the start of
//! the run.
//!
//! An observation boundary is a time the particle filter stops at because a
//! row ends there. At such a stop it records the predictive draws of every
//! row ending there and then assimilates the rows that carry a value; at a
//! stop where every row is `NA` it assimilates nothing, but the stop is still
//! made, so a row's missing value changes what is assimilated and not where
//! the filter stops. The filter also stops where a declared period starts and
//! no row ends, to reset the period's running total. Such a stop is not an
//! observation boundary, so [`ObservationBoundaries`] is built from row ends
//! only and never from period starts: a one-step prediction's origin, and the
//! start of a forecast target before the forecast origin, are judged against
//! row ends, and treating a period start as a boundary would make one
//! stream's leads depend on another stream's period starts.
//!
//! Two times within [`TIME_TIE_EPS`] are one time, the tolerance the joint
//! rows of several streams group by.

use super::observed_rows::ObservedRow;
use super::runner::TIME_TIE_EPS;

/// The row ends of every stream a filter binds, and the start of the run.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ObservationBoundaries {
    /// The start of the run, `simulate { from }` in model time.
    t_start: f64,
    /// Every row end, sorted increasing, no two within [`TIME_TIE_EPS`].
    ends: Vec<f64>,
}

/// A time an origin or a refusal can name: an observation boundary, or the
/// start of the run, which precedes every boundary and is not one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum BoundaryTime {
    /// The start of the run.
    RunStart(f64),
    /// The end of some row of some stream.
    RowEnd(f64),
}

impl BoundaryTime {
    /// The time, in model time units.
    pub(crate) fn time(&self) -> f64 {
        match self {
            BoundaryTime::RunStart(t) | BoundaryTime::RowEnd(t) => *t,
        }
    }
}

impl std::fmt::Display for BoundaryTime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoundaryTime::RunStart(t) => write!(f, "the start of the run, t = {t}"),
            BoundaryTime::RowEnd(t) => write!(f, "t = {t}"),
        }
    }
}

impl ObservationBoundaries {
    /// The boundaries of `rows`, the rows of every stream the filter binds,
    /// for a run starting at `t_start`. Every row counts, whatever its value.
    pub(crate) fn new<'a>(t_start: f64, rows: impl IntoIterator<Item = &'a ObservedRow>) -> Self {
        let mut ends: Vec<f64> = rows.into_iter().map(|r| r.measures.end()).collect();
        ends.sort_by(f64::total_cmp);
        ends.dedup_by(|later, kept| (*later - *kept).abs() <= TIME_TIE_EPS);
        ObservationBoundaries { t_start, ends }
    }

    /// The start of the run.
    pub(crate) fn t_start(&self) -> f64 {
        self.t_start
    }

    /// Whether some row ends at `t`.
    pub(crate) fn is_boundary(&self, t: f64) -> bool {
        self.ends.iter().any(|&e| (e - t).abs() <= TIME_TIE_EPS)
    }

    /// The latest observation boundary strictly before `t`, and the start of
    /// the run when no row ends before `t`. This is the origin of a one-step
    /// prediction of a row ending at `t`: the row is predicted from the last
    /// stop at which some row ended, and the first row from the start of the
    /// run. A row ending within [`TIME_TIE_EPS`] of `t` is not before it, so
    /// rows of several streams ending at one time share one origin.
    pub(crate) fn latest_before(&self, t: f64) -> BoundaryTime {
        match self.ends.iter().rev().find(|&&e| e < t - TIME_TIE_EPS && e > self.t_start + TIME_TIE_EPS) {
            Some(&e) => BoundaryTime::RowEnd(e),
            None => BoundaryTime::RunStart(self.t_start),
        }
    }

    /// The last observation boundary: the last stop at which some row ends,
    /// where a one-step prediction makes its last predictions. `None` when
    /// no row is bound.
    pub(crate) fn last_row_end(&self) -> Option<f64> {
        self.ends.last().copied()
    }

    /// The observation boundary a row ending at `end` stops the filter at:
    /// the boundary of the group its end belongs to, which is at or before
    /// `end`. Ends are grouped as the filter groups its stops, each to the
    /// first time of its group, so a row ending within [`TIME_TIE_EPS`] of a
    /// later boundary can still belong to an earlier one. `None` when `end`
    /// is before every boundary.
    pub(crate) fn stop_of(&self, end: f64) -> Option<f64> {
        self.ends.iter().rev().copied().find(|&e| e <= end)
    }

    /// The earliest observation boundary strictly after `t`, if any.
    pub(crate) fn earliest_after(&self, t: f64) -> Option<f64> {
        self.ends.iter().copied().find(|&e| e > t + TIME_TIE_EPS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caltime_load::TemporalCell;
    use crate::fit::observed_rows::Measures;
    use sim::inference::{ObsCell, Period};

    /// A row covering `[start, end)`, with value `y` (`None` for `NA`).
    fn row(start: f64, end: f64, y: Option<f64>) -> ObservedRow {
        ObservedRow {
            position: 0,
            label: end,
            measures: Measures::Period(Period::new(start, end).unwrap()),
            temporal: vec![TemporalCell::Number(end)],
            cell: y.map(ObsCell::Scalar),
            aux: vec![],
            design: vec![],
        }
    }

    // The proposal's origin examples. The run starts at the start of Sunday
    // 5 January, t = 0, in days; a weekly row labelled with its Saturday ends
    // at the end of that Saturday (11 January is t = 7, 8 February t = 35,
    // 15 February t = 42), and the daily row of 14 February ends at t = 41.

    /// Weekly rows from 11 January to 15 February.
    fn weekly(na_at: Option<f64>) -> Vec<ObservedRow> {
        (1..=6).map(|k| {
            let end = 7.0 * k as f64;
            row(end - 7.0, end, if na_at == Some(end) { None } else { Some(3.0) })
        }).collect()
    }

    /// Daily rows from 5 January to 15 February.
    fn daily() -> Vec<ObservedRow> {
        (1..=42).map(|d| row(d as f64 - 1.0, d as f64, Some(1.0))).collect()
    }

    #[test]
    fn weekly_only_the_row_of_15_february_is_predicted_from_8_february() {
        let b = ObservationBoundaries::new(0.0, &weekly(None));
        assert_eq!(b.latest_before(42.0), BoundaryTime::RowEnd(35.0));
    }

    #[test]
    fn daily_and_weekly_the_row_of_15_february_is_predicted_from_14_february() {
        let (w, d) = (weekly(None), daily());
        let b = ObservationBoundaries::new(0.0, w.iter().chain(&d));
        assert_eq!(b.latest_before(42.0), BoundaryTime::RowEnd(41.0));
    }

    /// The 8 February row is `NA`: it was due and carried no information, so
    /// it moves the conditioning end and not the origin.
    #[test]
    fn an_na_rows_end_is_still_a_boundary() {
        let b = ObservationBoundaries::new(0.0, &weekly(Some(35.0)));
        assert_eq!(b.latest_before(42.0), BoundaryTime::RowEnd(35.0));
        assert!(b.is_boundary(35.0));
        assert_eq!(b.latest_before(42.0).time(), 35.0);
    }

    #[test]
    fn the_first_row_is_predicted_from_the_start_of_the_run() {
        let b = ObservationBoundaries::new(0.0, &weekly(None));
        assert_eq!(b.latest_before(7.0), BoundaryTime::RunStart(0.0));
    }

    /// Ends within the tie tolerance are one boundary: a row ending a few
    /// ulps from `t` is not before `t`, and a time that close to an end is
    /// that boundary.
    #[test]
    fn ends_within_the_tie_tolerance_are_one_boundary() {
        let near = 14.0 + TIME_TIE_EPS / 2.0;
        let b = ObservationBoundaries::new(0.0, &[row(0.0, 7.0, Some(1.0)), row(7.0, 14.0, Some(1.0)), row(10.0, near, None)]);
        assert_eq!(b.ends, vec![7.0, 14.0]);
        assert!(b.is_boundary(14.0 - TIME_TIE_EPS / 2.0));
        assert_eq!(b.latest_before(near), BoundaryTime::RowEnd(7.0));
        assert_eq!(b.earliest_after(7.0 + TIME_TIE_EPS / 2.0), Some(14.0));
        assert!(!b.is_boundary(14.0 + 3.0 * TIME_TIE_EPS));
        assert_eq!(b.latest_before(14.0 + 3.0 * TIME_TIE_EPS), BoundaryTime::RowEnd(14.0));
    }

    /// The boundaries on either side of a time no row ends at.
    #[test]
    fn a_time_between_boundaries_has_one_on_either_side() {
        let b = ObservationBoundaries::new(0.0, &weekly(None));
        assert!(!b.is_boundary(17.0));
        assert_eq!(b.latest_before(17.0), BoundaryTime::RowEnd(14.0));
        assert_eq!(b.earliest_after(17.0), Some(21.0));
        assert_eq!(b.earliest_after(42.0), None);
    }

    /// With no rows the only time is the start of the run, which is not a
    /// boundary.
    #[test]
    fn no_rows_leave_only_the_start_of_the_run() {
        let b = ObservationBoundaries::new(2.0, std::iter::empty());
        assert_eq!(b.t_start(), 2.0);
        assert!(!b.is_boundary(2.0));
        assert_eq!(b.latest_before(10.0), BoundaryTime::RunStart(2.0));
        assert_eq!(b.earliest_after(0.0), None);
        assert_eq!(BoundaryTime::RunStart(2.0).to_string(), "the start of the run, t = 2");
    }

    /// A stream that binds no rows adds no boundary.
    #[test]
    fn an_empty_stream_adds_no_boundary() {
        let (w, none) = (weekly(None), Vec::<ObservedRow>::new());
        assert_eq!(ObservationBoundaries::new(0.0, w.iter().chain(&none)), ObservationBoundaries::new(0.0, &w));
    }
}
