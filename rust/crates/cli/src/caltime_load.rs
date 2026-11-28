//! Reads the time column of a `--data` file into internal `f64` model time.
//! The calendar conversion itself is `ir::caltime`; this module adds what a
//! data file needs on top of it:
//!
//!   * whole-column type detection: a column whose cells are all numbers is
//!     read as numbers and needs no `origin`; a column whose cells are all
//!     ISO dates is converted through the model's `origin` and `time_unit`;
//!     a mixed column is an error naming a row of each kind.
//!   * a `--time-format` override, which replaces detection.
//!   * the distinct-substep check: after conversion, distinct observation
//!     times must map to distinct integrator substeps under the run's `dt`,
//!     and a collision is an error naming both rows.
//!   * an off-grid warning when converted dates do not land on the `dt` grid,
//!     which the integrator snaps to within `dt`. This is the usual case
//!     under `months` and `years`, whose average lengths are not whole
//!     numbers of days.
//!
//! A numeric column is parsed as the numbers it contains, with no calendar
//! involved.

use sim::time::interval_steps;

/// Explicit `--time-format` override for a data file's time column.
/// `Auto` (the default) runs whole-column detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeFormat {
    /// Detect numeric-vs-date over the whole column.
    #[default]
    Auto,
    /// Force `f64` parsing; a date cell is then a parse error.
    Numeric,
    /// Force ISO-date parsing; requires `origin`.
    Date,
}

impl std::str::FromStr for TimeFormat {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(TimeFormat::Auto),
            "numeric" => Ok(TimeFormat::Numeric),
            "date" => Ok(TimeFormat::Date),
            // `internal-days` names the intent of a numeric time column
            // under a model with an `origin`: the values are offsets from
            // the origin in model time units. It parses to `Numeric`, so it
            // behaves as `numeric` does, which includes not raising W326.
            "internal-days" => Ok(TimeFormat::Numeric),
            other => Err(format!(
                "unknown --time-format '{other}' \
                 (expected numeric|date|internal-days|auto)"
            )),
        }
    }
}

/// The calendar context and integrator step needed to interpret a time
/// column: `origin` and `time_unit` from the compiled model, `dt` and
/// `t_start` from the run.
#[derive(Debug, Clone)]
pub struct TimeOpts<'a> {
    /// The date mapped to internal `t = 0`. `None` when the model declares no
    /// origin, in which case a dated column is an error.
    pub origin: Option<&'a str>,
    /// The model's `time_unit` (`days`/`weeks`/`months`/`years`).
    pub time_unit: &'a str,
    /// Integrator step, for the distinct-substep and off-grid checks.
    pub dt: f64,
    /// Integration start time, for the distinct-substep check: distinct
    /// observation times at or after it must have distinct
    /// `interval_steps(t_start, t, dt)`.
    pub t_start: f64,
    /// Explicit format override; `Auto` runs detection.
    pub format: TimeFormat,
}

/// Whether a cell parses as a bare `f64`.
fn is_numeric_cell(cell: &str) -> bool {
    cell.trim().parse::<f64>().is_ok()
}

/// Whether a cell is a calendar instant: an ISO civil date, or one with camdl's
/// fractional-day suffix (`2020-01-01+0.25d`). A cell carrying a timezone
/// offset is not a date cell; `detect_kind` reports it with its own
/// diagnostic.
fn is_date_cell(cell: &str) -> bool {
    ir::caltime::check_instant(cell).is_ok()
}

/// Detected column kind after whole-column scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColKind {
    Numeric,
    Date,
}

/// Whether a temporal column was written as ISO dates — the representation the
/// *file* used, as distinct from the internal `f64` time the loader converts it
/// to. `--time-format numeric` (and `internal-days`) forces the numeric
/// reading, so a column read that way is never dated whatever its cells look
/// like.
///
/// Two callers share this one predicate: the off-grid warning, which only
/// applies to a column the model's `origin` translated, and the
/// design-preserving emitter, which writes a stream's temporal columns back in
/// the representation they came in as. They must agree on what "dated"
/// means, so the test is defined once here.
pub fn cells_are_dated(cells: &[&str], opts: &TimeOpts) -> bool {
    opts.format != TimeFormat::Numeric
        && cells.iter().any(|c| {
            let c = c.trim();
            !c.is_empty() && is_date_cell(c) && !is_numeric_cell(c)
        })
}

/// One temporal cell as the file wrote it: a number, or an ISO date
/// (`YYYY-MM-DD`). Kept beside the model time it converts to, which depends on
/// the model's `origin` and `time_unit`; the cell itself does not.
#[derive(Debug, Clone, PartialEq)]
pub enum TemporalCell {
    Number(f64),
    Date(String),
}

/// The cell as the file wrote it: a number in Rust's shortest form, a date as
/// its text.
impl std::fmt::Display for TemporalCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TemporalCell::Number(x) => write!(f, "{x}"),
            TemporalCell::Date(d) => f.write_str(d),
        }
    }
}

/// The cells of one temporal column, already converted to `times` by
/// [`convert_time_column`], as written. A column [`cells_are_dated`] calls
/// dated gives each cell's trimmed text; a numeric one gives each cell's
/// number, which is its converted time, since a numeric column converts by
/// parsing.
pub fn cells_as_written(cells: &[&str], times: &[f64], opts: &TimeOpts) -> Vec<TemporalCell> {
    if cells_are_dated(cells, opts) {
        cells.iter().map(|c| TemporalCell::Date(c.trim().to_string())).collect()
    } else {
        times.iter().map(|&t| TemporalCell::Number(t)).collect()
    }
}

/// Quote an internal time back to the modeller the way the file states it: as
/// an ISO date when the column was dated and the model carries the `origin` to
/// render through, and as the bare number otherwise.
///
/// An error that names a time is only useful if the modeller can find the row
/// it means. On a dated file every other time is a calendar date, so a bare
/// `-3` is a conversion the reader has to do by hand. Rendering goes
/// through `internal_to_date_hires`, which stays one-to-one with the timepoint,
/// so a quoted sub-day boundary never reads as the whole day it falls in. A
/// time the calendar cannot render falls back to the number rather than
/// swallowing the diagnostic.
pub fn quote_time(t: f64, dated: bool, opts: &TimeOpts) -> String {
    match (dated, opts.origin) {
        (true, Some(origin)) => ir::caltime::internal_to_date_hires(origin, t, opts.time_unit)
            .unwrap_or_else(|_| format!("{t}")),
        _ => format!("{t}"),
    }
}

/// Detects the column kind over all non-empty cells. Numeric cells are tested
/// first, so a cell that passed both predicates would count as numeric.
/// `row_offset` is the TSV line number of `cells[0]` (typically 2: line 1 is
/// the header), used in error messages.
fn detect_kind(cells: &[&str], row_offset: usize) -> Result<ColKind, String> {
    let mut first_numeric: Option<usize> = None;
    let mut first_date: Option<usize> = None;
    for (i, &c) in cells.iter().enumerate() {
        let c = c.trim();
        if c.is_empty() {
            continue;
        }
        if is_numeric_cell(c) {
            first_numeric.get_or_insert(i);
        } else if is_date_cell(c) {
            first_date.get_or_insert(i);
        } else {
            // Neither numeric nor a valid date: surface the date parse
            // error (the more informative of the two) at this row.
            let why = ir::caltime::check_instant(c);
            // A timezone offset is a well-formed date carrying a component
            // camdl does not model, so "neither a number nor an ISO date"
            // would misdescribe it. Its own message already names the cell,
            // the offset and the remedy, so it is passed through with only the
            // line added; detection and the `--time-format date` path (which
            // reaches the same error via `parse_instant`) then read
            // identically. A malformed fractional-day suffix is likewise
            // camdl's own form, and its message names that form.
            if let Err(e @ (ir::caltime::CalError::ZoneUnsupported { .. }
                | ir::caltime::CalError::BadSubDay(_))) = why {
                return Err(format!("line {}: {}", row_offset + i, e));
            }
            let why = why
                .err()
                .map(|e| e.to_string())
                .unwrap_or_else(|| "unparseable".to_string());
            return Err(format!(
                "line {}: time cell '{}' is neither a number nor an ISO date ({})",
                row_offset + i,
                c,
                why
            ));
        }
    }
    match (first_numeric, first_date) {
        (Some(_), None) => Ok(ColKind::Numeric),
        (None, Some(_)) => Ok(ColKind::Date),
        (None, None) => Ok(ColKind::Numeric), // all-empty: harmless, no rows
        (Some(n), Some(d)) => {
            // Mixed column — name both offending rows so the user can find
            // the inconsistency.
            let (num_row, date_row) = (row_offset + n, row_offset + d);
            Err(format!(
                "mixed time column: numeric cell '{}' at line {} and date cell '{}' at line {}. \
                 A time column must be all-numeric or all-dates; use --time-format to force one.",
                cells[n].trim(), num_row, cells[d].trim(), date_row
            ))
        }
    }
}

/// Converts a column of raw time cells to internal `f64` time, by detection
/// or the `--time-format` override, then by parsing or date conversion.
///
/// `row_offset` is the TSV line of `cells[0]` (for error messages).
/// On success returns one `f64` per cell, in order.
pub fn convert_time_column(
    cells: &[&str],
    opts: &TimeOpts,
    row_offset: usize,
) -> Result<Vec<f64>, String> {
    let kind = match opts.format {
        TimeFormat::Numeric => ColKind::Numeric,
        TimeFormat::Date => ColKind::Date,
        TimeFormat::Auto => detect_kind(cells, row_offset)?,
    };
    log::debug!("time column read under --time-format {:?} as {kind:?}", opts.format);

    // W326: a detected numeric time column under a model with an `origin` is
    // read as offsets from the origin in model time units, which is easy to
    // get wrong when the model is otherwise dated. A file whose numbers are
    // meant that way says so with `--time-format internal-days`, which parses
    // to `Numeric` and so skips this branch. The warning does not stop the
    // load.
    if opts.format == TimeFormat::Auto && kind == ColKind::Numeric && opts.origin.is_some()
    {
        // A column with no non-empty cell has no times to misread.
        let any_cell = cells.iter().any(|c| !c.trim().is_empty());
        if any_cell {
            crate::out::detached().say(format_args!(
                "[warn W326] --data time column is numeric and the model \
                 declares `origin = date(\"{}\")` — values are interpreted \
                 as internal-time units from origin. \
                 If that's intentional, pass `--time-format internal-days` \
                 to suppress this warning; if you meant calendar dates, \
                 switch the column to ISO YYYY-MM-DD form.",
                opts.origin.unwrap_or("…"),
            ));
        }
    }

    match kind {
        ColKind::Numeric => {
            let mut out = Vec::with_capacity(cells.len());
            for (i, &c) in cells.iter().enumerate() {
                let v: f64 = c.trim().parse().map_err(|_| {
                    format!(
                        "line {}: cannot parse time '{}' as a number{}",
                        row_offset + i,
                        c.trim(),
                        if opts.format == TimeFormat::Numeric && is_date_cell(c) {
                            " (--time-format numeric forbids date cells)"
                        } else {
                            ""
                        }
                    )
                })?;
                // Rust's f64 parser accepts "NaN", "inf" and "-inf". A
                // non-finite time is not an observation instant, and refusing
                // it here gives the line number, which the later check in
                // `MultiStreamObsModel::bind` cannot.
                if !v.is_finite() {
                    return Err(format!(
                        "line {}: time '{}' is not a finite number — NaN and \
                         infinities are not valid observation times. Fix or \
                         remove the row.",
                        row_offset + i,
                        c.trim(),
                    ));
                }
                out.push(v);
            }
            Ok(out)
        }
        ColKind::Date => {
            let origin = opts.origin.ok_or_else(|| {
                "data has dated time cells but the model declares no `origin`. \
                 Add `origin = date(\"YYYY-MM-DD\")` to the model, or supply numeric times."
                    .to_string()
            })?;
            let axis = ir::caltime::CalendarAxis::parse(opts.time_unit, Some(origin))
                .map_err(|e| e.to_string())?;
            let mut out = Vec::with_capacity(cells.len());
            for (i, &c) in cells.iter().enumerate() {
                let t = axis.parse_instant(c)
                    .map_err(|e| format!("line {}: {}", row_offset + i, e))?;
                out.push(t);
            }
            Ok(out)
        }
    }
}

/// Checks converted times for the distinct-substep invariant and emits the
/// off-grid warnings. `times` is the converted internal-time vector; `rows`
/// the corresponding TSV line numbers, for error messages; `was_dated`
/// whether the column was read as dates.
///
/// Two distinct observation times that fall on the same integrator substep
/// would silently merge two observations, so that is an error under every
/// time unit. Identical times
/// (several streams observed at one point) are allowed.
pub fn check_substeps_and_grid(
    times: &[f64],
    rows: &[usize],
    opts: &TimeOpts,
    was_dated: bool,
) -> Result<(), String> {
    if opts.dt <= 0.0 || !opts.dt.is_finite() {
        return Ok(()); // dt validity is the integrator's contract, not ours.
    }
    // A non-finite `t_start` gives no substep grid to check against.
    if opts.t_start.is_finite() {
        // Only observations at or after `t_start` have a substep index. One
        // before it is the concern of `util::check_obs_before_origin`, not of
        // this check.
        use std::collections::HashMap;
        let mut step_of: HashMap<i64, (usize, f64)> = HashMap::new();
        for (k, &t) in times.iter().enumerate() {
            if t < opts.t_start {
                continue;
            }
            let step = interval_steps(opts.t_start, t, opts.dt) as i64;
            if let Some(&(prev_k, prev_t)) = step_of.get(&step) {
                // A collision is only a problem if the *times* differ.
                if (prev_t - t).abs() > 1e-12 {
                    return Err(format!(
                        "observations at t={} (line {}) and t={} (line {}) collapse onto the \
                         same integrator substep under dt={}. Distinct observation times must \
                         map to distinct substeps; reduce --dt below the observation spacing.",
                        prev_t, rows[prev_k], t, rows[k], opts.dt
                    ));
                }
            } else {
                step_of.insert(step, (k, t));
            }
        }
    }

    // A converted time off the dt grid is snapped within dt by the
    // integrator. Only dated columns are warned about: the numbers in a
    // numeric column are the times the modeller wrote.
    if was_dated {
        let off_grid = times.iter().any(|&t| {
            let r = (t / opts.dt).round() * opts.dt;
            (t - r).abs() > 1e-9
        });
        if off_grid {
            crate::out::detached().say(format_args!(
                "[warn] some converted observation times don't align to dt={} \
                 (snapped within dt). Common under time_unit = '{}'.",
                opts.dt, opts.time_unit
            ));
        }
        if opts.time_unit == "months" || opts.time_unit == "years" {
            crate::out::detached().say(format_args!(
                "[warn] dated data under time_unit = '{}': months/years are *average* \
                 calendar lengths, so monthly/yearly dates land off the integer grid. \
                 The integrator snaps within dt; verify this is intended.",
                opts.time_unit
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts_days(origin: Option<&'static str>) -> TimeOpts<'static> {
        TimeOpts {
            origin,
            time_unit: "days",
            dt: 1.0,
            t_start: 0.0,
            format: TimeFormat::Auto,
        }
    }

    #[test]
    fn all_numeric_takes_numeric_path() {
        let cells = ["0", "1", "2", "7", "14"];
        let o = opts_days(None);
        let t = convert_time_column(&cells, &o, 2).unwrap();
        assert_eq!(t, vec![0.0, 1.0, 2.0, 7.0, 14.0]);
    }

    #[test]
    fn fractional_numeric_unchanged() {
        let cells = ["0.0", "0.5", "1.0"];
        let o = opts_days(None);
        let t = convert_time_column(&cells, &o, 2).unwrap();
        assert_eq!(t, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn non_finite_numeric_time_is_a_located_error() {
        // Rust's f64 parser accepts these as Ok(non-finite); they must be
        // rejected with a located message (not flow downstream to panic the
        // union-axis sort in bind).
        let o = opts_days(None);
        for (cells, tok) in [
            (["0", "NaN", "2"], "NaN"),
            (["0", "inf", "2"], "inf"),
            (["0", "-inf", "2"], "-inf"),
        ] {
            let err = convert_time_column(&cells, &o, 2).unwrap_err();
            assert!(err.contains("finite"), "must name the rule: {err}");
            assert!(err.contains("line 3"), "must locate the row: {err}");
            assert!(err.contains(tok), "must echo the token: {err}");
        }
    }

    #[test]
    fn all_dates_convert_against_origin() {
        let cells = ["2020-03-01", "2020-03-08", "2020-03-15"];
        let o = opts_days(Some("2020-03-01"));
        let t = convert_time_column(&cells, &o, 2).unwrap();
        assert_eq!(t, vec![0.0, 7.0, 14.0]);
    }

    #[test]
    fn dated_without_origin_errors() {
        let cells = ["2020-03-01", "2020-03-08"];
        let o = opts_days(None);
        let err = convert_time_column(&cells, &o, 2).unwrap_err();
        assert!(err.contains("origin"), "{err}");
    }

    #[test]
    fn mixed_column_errors_naming_both_rows() {
        let cells = ["0", "1", "2020-03-15"];
        let o = opts_days(Some("2020-01-01"));
        let err = convert_time_column(&cells, &o, 2).unwrap_err();
        assert!(err.contains("mixed"), "{err}");
        assert!(err.contains("line 2"), "should name numeric row: {err}");
        assert!(err.contains("line 4"), "should name date row: {err}");
    }

    /// gh#846: a timezone offset is refused, and the message names the cell,
    /// the offset and the line. Both entry paths must produce it — detection
    /// (`Auto`, where the cell is neither numeric nor a valid date) and the
    /// explicit `--time-format date` override (which converts directly).
    #[test]
    fn timezone_offset_is_a_located_error_naming_the_offset() {
        for fmt in [TimeFormat::Auto, TimeFormat::Date] {
            for (cells, offset, line) in [
                (["2020-03-01", "2020-03-08+01:00"], "+01:00", "line 3"),
                (["2020-03-01", "2020-03-08-03:00"], "-03:00", "line 3"),
                (["2020-03-01", "2020-03-08+05:45"], "+05:45", "line 3"),
                (["2020-03-01Z", "2020-03-08"], "Z", "line 2"),
            ] {
                let mut o = opts_days(Some("2020-03-01"));
                o.format = fmt;
                let err = convert_time_column(&cells, &o, 2).unwrap_err();
                assert!(err.contains(line), "must locate the row ({fmt:?}): {err}");
                assert!(err.contains(offset), "must name the offset ({fmt:?}): {err}");
                assert!(err.contains("timezone"), "must name the rule ({fmt:?}): {err}");
                let bad = if line == "line 2" { cells[0] } else { cells[1] };
                assert!(err.contains(bad), "must echo the cell ({fmt:?}): {err}");
            }
        }
    }

    /// gh#839: `+0.25d` is camdl's own fractional-day `--dates` suffix, and the
    /// loader reads what the renderer writes. The column is dated, and each
    /// cell lands on the model time `CalendarAxis::date_of` rendered it from.
    #[test]
    fn fractional_day_suffix_loads_as_the_time_it_renders() {
        let cells = ["2020-03-01", "2020-03-08+0.25d", "2020-02-29+0.75d"];
        let o = opts_days(Some("2020-03-01"));
        let t = convert_time_column(&cells, &o, 2).unwrap();
        assert_eq!(t, vec![0.0, 7.25, -0.25]);
        assert!(cells_are_dated(&cells, &o), "a suffixed column is a dated column");
        // An hourly grid, written by the renderer and read back.
        let axis = ir::caltime::CalendarAxis {
            time_unit: ir::caltime::TimeUnit::Days,
            origin: Some(ir::caltime::IsoDate::parse("2020-03-01").unwrap()),
        };
        let times: Vec<f64> = (0..48).map(|k| k as f64 / 24.0).collect();
        let written: Vec<String> =
            times.iter().map(|&t| axis.date_of(t).unwrap().to_string()).collect();
        let cells: Vec<&str> = written.iter().map(String::as_str).collect();
        assert_eq!(convert_time_column(&cells, &o, 2).unwrap(), times);
    }

    /// A malformed suffix is reported as camdl's sub-day form, not as a
    /// time-of-day (gh#839's second defect) and not as a timezone (gh#846).
    #[test]
    fn malformed_fractional_day_suffix_names_the_form() {
        let cells = ["2020-03-01", "2020-03-08+1.25d"];
        let o = opts_days(Some("2020-03-01"));
        let err = convert_time_column(&cells, &o, 2).unwrap_err();
        assert!(err.contains("line 3"), "must locate the row: {err}");
        assert!(err.contains("YYYY-MM-DD+<frac>d"), "must name the form: {err}");
        assert!(!err.contains("time-of-day") && !err.contains("timezone"), "{err}");
    }

    #[test]
    fn time_format_numeric_forbids_dates() {
        let cells = ["0", "2020-03-15"];
        let mut o = opts_days(Some("2020-01-01"));
        o.format = TimeFormat::Numeric;
        let err = convert_time_column(&cells, &o, 2).unwrap_err();
        assert!(err.contains("forbids date"), "{err}");
    }

    #[test]
    fn time_format_date_forces_conversion() {
        // A column that *looks* numeric but is forced to date would fail to
        // parse — verify the override path engages for real dates.
        let cells = ["2020-03-01", "2020-03-02"];
        let mut o = opts_days(Some("2020-03-01"));
        o.format = TimeFormat::Date;
        let t = convert_time_column(&cells, &o, 2).unwrap();
        assert_eq!(t, vec![0.0, 1.0]);
    }

    #[test]
    fn dated_byte_identical_to_hand_converted() {
        // A dated TSV column yields the same internal-time vector as day
        // numbers computed by hand from the origin.
        let origin = "2020-02-28";
        let dates = ["2020-02-28", "2020-03-06", "2020-03-13", "2020-01-21"];
        let o = opts_days(Some(origin));
        let from_dates = convert_time_column(&dates, &o, 2).unwrap();
        // hand-converted day numbers (rata_die delta):
        let hand: Vec<f64> = dates
            .iter()
            .map(|d| {
                let (oy, om, od) = ir::caltime::parse_iso_date(origin).unwrap();
                let (y, m, dd) = ir::caltime::parse_iso_date(d).unwrap();
                (ir::caltime::rata_die(y, m, dd) - ir::caltime::rata_die(oy, om, od)) as f64
            })
            .collect();
        assert_eq!(from_dates, hand);
    }

    #[test]
    fn distinct_substep_collision_errors() {
        // Two distinct times 0.2 apart, dt=1 → both round to step 0.
        let times = [10.0, 10.2];
        let rows = [2, 3];
        let o = TimeOpts {
            origin: None,
            time_unit: "days",
            dt: 1.0,
            t_start: 0.0,
            format: TimeFormat::Auto,
        };
        let err = check_substeps_and_grid(&times, &rows, &o, false).unwrap_err();
        assert!(err.contains("same integrator substep"), "{err}");
        assert!(err.contains("line 2") && err.contains("line 3"), "{err}");
    }

    #[test]
    fn distinct_substep_ok_when_spaced() {
        let times = [0.0, 1.0, 2.0, 7.0];
        let rows = [2, 3, 4, 5];
        let o = opts_days(None);
        assert!(check_substeps_and_grid(&times, &rows, &o, false).is_ok());
    }

    #[test]
    fn identical_times_allowed() {
        // Multi-stream obs at the same point: identical times collide on a
        // substep but are not an error.
        let times = [7.0, 7.0, 14.0];
        let rows = [2, 3, 4];
        let o = opts_days(None);
        assert!(check_substeps_and_grid(&times, &rows, &o, false).is_ok());
    }

    // ── W326 and --time-format internal-days ────────────────────────

    #[test]
    fn time_format_internal_days_is_an_alias_for_numeric() {
        // `--time-format internal-days` parses to `TimeFormat::Numeric`,
        // which is how it suppresses W326.
        let tf: TimeFormat = "internal-days".parse().unwrap();
        assert_eq!(tf, TimeFormat::Numeric);
    }

    #[test]
    fn time_format_internal_days_loads_numeric_column() {
        // With --time-format internal-days, a numeric time column under
        // a model with an origin loads and does not emit W326. The test
        // cannot read stderr, so it checks only that the load succeeds with
        // the expected values.
        let cells = ["0", "1", "7", "14"];
        let mut o = opts_days(Some("2020-01-01"));
        o.format = TimeFormat::Numeric;
        let t = convert_time_column(&cells, &o, 2).unwrap();
        assert_eq!(t, vec![0.0, 1.0, 7.0, 14.0]);
    }

    #[test]
    fn numeric_with_origin_under_auto_still_loads() {
        // W326 is a warning only; the load still succeeds.
        let cells = ["-34", "-33", "0", "5"];
        let o = opts_days(Some("2020-02-28"));
        let t = convert_time_column(&cells, &o, 2).unwrap();
        assert_eq!(t, vec![-34.0, -33.0, 0.0, 5.0]);
    }

    #[test]
    fn time_format_parse_rejects_unknown() {
        let r: Result<TimeFormat, _> = "ymd".parse();
        assert!(r.is_err());
        let e = r.unwrap_err();
        // The message lists internal-days among the alternatives.
        assert!(e.contains("internal-days"), "got: {e}");
    }
}
