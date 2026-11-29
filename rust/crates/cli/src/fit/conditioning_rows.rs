//! The rows bound to a prediction, divided by what its requests do with them.
//!
//! A prediction is bound, per stream, the stream's training rows followed by
//! any rows supplied after them (`camdl predict --data STREAM=FILE`, whose file
//! begins with the training rows). [`split`] divides them, for the requests of
//! one [`ResolvedPredict`], into two parts:
//!
//! - [`ConditioningRows`], the rows assimilated into the latent state before
//!   some prediction is made. They enter the prediction's identity with their
//!   values.
//! - [`TargetRows`], the supplied rows some request predicts and no request
//!   assimilates before a prediction. They enter the identity without their
//!   values, so changing one changes no prediction.
//!
//! Which rows a request assimilates before the predictions it makes:
//!
//! - free-forward, none;
//! - one-step, every row ending before the last time at which some row of
//!   some stream ends. Each row is assimilated after it is predicted, so the
//!   rows ending at that last time condition no prediction;
//! - a forecast from origin o, every row ending at or before o, the rows
//!   ending at o included, since they are assimilated before the targets are
//!   predicted. It reads no row after o, so those rows are in neither part.
//!
//! A request that predicts the data's rows (free-forward, one-step) reads only
//! the streams it predicts, `--stream`'s selection when one is given: the
//! one-step filter binds those streams alone, so its stops are their row ends
//! and it assimilates no row of another stream. A forecast filters every
//! bound stream.
//!
//! A prediction's conditioning rows are the union over its requests: a row
//! assimilated before any one of its predictions changes that prediction.
//! Every stream's conditioning rows begin with all its training rows, whatever
//! the requests: the fit's identity already holds their values, so counting
//! them adds nothing to the prediction's identity, and a filtered request
//! assimilates each of them before a prediction once a row is supplied after
//! them. A row whose value is `NA` is placed by the same rule: a conditioning
//! row with no value, or a target.
//!
//! Two refusals keep the supplied rows within what the prediction can compute.
//! A supplied row of any stream must end after the training extent T, the
//! latest end among every stream's training rows: the draws' weights after T
//! are the filter's likelihood increments after T, which do not account for a
//! row ending at or before it. A row a request reads must end by the end of the
//! run (`simulate { to }`). A third keeps a forecast's origin a time the filter
//! already stops at: an origin after T must be the end of some bound row of
//! some stream, `NA` rows included, and not after the last of them.
//!
//! The values a score evaluates predictions against are [`EvaluationOutcomes`],
//! a separate type that converts into neither part and holds no observation
//! cell or auxiliary column a filter could assimilate.
//!
//! "Before" and "at" a time compare within [`TIME_TIE_EPS`], the tolerance
//! by which the training partition decides whether a row ends at its cutoff.
//! The stops at which rows end are the bound rows' [`ObservationBoundaries`],
//! grouped as the filter groups them.

use std::collections::{BTreeMap, BTreeSet};

use sim::inference::ObsCell;

use super::observation_boundaries::ObservationBoundaries;
use super::observed_rows::{Measures, ObservedRow};
use super::prediction_request::{Engine, OriginSpec, Origins, PredictionRequest, ResolvedPredict};
use super::runner::TIME_TIE_EPS;
use super::training_partition::{row_digest, RowPrefix, TrainingPartition};
use crate::quantile::{fmt_time, fmt_value};

/// Per stream, by name: the stream's rows in file order.
pub(crate) type RowsByStream = BTreeMap<String, Vec<ObservedRow>>;

/// Rows a prediction assimilates into the latent state: per stream, a prefix
/// of the stream's rows that begins with every training row of the stream.
/// Every row after the training rows ends after the training extent.
#[derive(Debug, Clone)]
pub(crate) struct ConditioningRows {
    streams: BTreeMap<String, StreamPrefix>,
}

/// One stream's conditioning rows: its first `training` rows are the rows the
/// fit trained on.
#[derive(Debug, Clone)]
struct StreamPrefix {
    training: usize,
    rows: Vec<ObservedRow>,
}

/// The rows a prediction predicts without assimilating them before any of its
/// predictions: per stream, the supplied rows after the stream's conditioning
/// rows, in file order. A forecast predicts declared periods rather than rows,
/// so a prediction made only of a forecast has none.
#[derive(Debug, Clone, Default)]
pub(crate) struct TargetRows {
    streams: BTreeMap<String, Vec<ObservedRow>>,
}

/// One stream's target rows without their values: per row, its position among
/// the stream's rows, its label, what it measures, and the auxiliary columns
/// its likelihood reads to draw the prediction (`tested` in
/// `binomial(n = tested)`). It is [`store::Content`], so an identity can hold
/// it as a `Hashed<TargetRowRecord>` whose bytes are a result file of the run.
///
/// The columns are read from each row's design, which the loader keeps for a
/// row whose value is `NA`; the row's `aux`, which the row digest hashes, is
/// empty for such a row. A tab-separated table with the header `position`,
/// `label`, `measures` (`instant` or `period`), `start`, `end`, then one
/// `aux.<name>` column per auxiliary column of any row, sorted by name; a cell
/// absent from a row's design, because the file wrote `NA` there, is `NA`.
/// Times are model time, every number in Rust's shortest form. The bytes are
/// a function of the rows alone, so two predictions of the same target rows
/// hold the same digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TargetRowRecord {
    bytes: Vec<u8>,
}

/// The rows bound to one prediction, divided by [`split`].
#[derive(Debug, Clone)]
pub(crate) struct SplitRows {
    pub conditioning: ConditioningRows,
    pub targets: TargetRows,
}

impl SplitRows {
    /// The rows of `stream` a prediction reads, in file order: its
    /// conditioning rows, then its target rows, with how many of them are
    /// conditioning rows.
    pub(crate) fn rows_of(&self, stream: &str) -> (Vec<ObservedRow>, usize) {
        let conditioning = self.conditioning.rows(stream);
        let mut rows = conditioning.to_vec();
        rows.extend_from_slice(self.targets.rows(stream));
        (rows, conditioning.len())
    }
}

/// Values a score evaluates predictions against: per stream, each outcome
/// row's position, what it measures and its value. It holds no observation
/// cell and no auxiliary column, so no filter can assimilate it, and nothing
/// converts it into [`ConditioningRows`].
#[derive(Debug, Clone)]
pub(crate) struct EvaluationOutcomes {
    streams: BTreeMap<String, Vec<Outcome>>,
}

/// One outcome row: its position among its stream's rows, what it measures,
/// and its value, `None` for `NA`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Outcome {
    pub position: usize,
    pub measures: Measures,
    pub value: Option<f64>,
}

/// What one request reads of the bound rows: which it assimilates before the
/// predictions it makes, and whether it predicts them.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Reading {
    /// Free-forward: predicts every row and assimilates none.
    FreeForward,
    /// One-step: predicts every row, assimilating each after predicting it,
    /// so every row ending before the last row end conditions a prediction.
    OneStep,
    /// A forecast from `origin`: assimilates every row ending at or before
    /// it, and predicts no row.
    Forecast { origin: f64 },
}

impl Reading {
    /// What `request` reads; a forecast from the end of the training rows has
    /// its origin at `extent`.
    fn of(request: &PredictionRequest, extent: f64) -> Result<Self, String> {
        match (request.engine(), request.origins()) {
            (Engine::FreeForward, Origins::RunStart) => Ok(Reading::FreeForward),
            (Engine::OneStep, Origins::PreviousObservation) => Ok(Reading::OneStep),
            (Engine::Forecast, Origins::Single(OriginSpec::TrainingEnd)) => Ok(Reading::Forecast { origin: extent }),
            (Engine::Forecast, Origins::Single(OriginSpec::At(origin))) => Ok(Reading::Forecast { origin }),
            (engine, origins) => Err(format!(
                "internal error: a {} request issued from {origins:?} reached the split of its bound rows",
                engine.label()
            )),
        }
    }

    /// Whether the request predicts the data's rows.
    fn predicts_rows(self) -> bool {
        match self {
            Reading::FreeForward | Reading::OneStep => true,
            Reading::Forecast { .. } => false,
        }
    }

    /// How many leading rows of `rows`, the bound rows of `stream`, the
    /// request assimilates before some prediction. `boundaries` are the
    /// observation boundaries of the bound rows of every stream.
    fn assimilated(self, stream: &str, rows: &[ObservedRow], boundaries: &ObservationBoundaries) -> Result<usize, String> {
        match self {
            Reading::FreeForward => Ok(0),
            // A row is assimilated after it is predicted, so the rows ending
            // at the last stop condition no prediction. A row belongs to the
            // stop its end is grouped into, which can lie before the last
            // stop although the row ends within the tie tolerance of it.
            Reading::OneStep => match boundaries.last_row_end() {
                Some(last) => leading(stream, rows, |r| boundaries.stop_of(r.measures.end()).is_some_and(|s| s < last)),
                None => Ok(0),
            },
            // The rows ending at the origin are assimilated before the
            // targets are predicted.
            Reading::Forecast { origin } => leading(stream, rows, |r| ends_at_or_before(r.measures.end(), origin)),
        }
    }
}

/// Whether `end` is before `t`: earlier than it by more than
/// [`TIME_TIE_EPS`].
fn ends_before(end: f64, t: f64) -> bool {
    end < t - TIME_TIE_EPS
}

/// Whether `end` is at or before `t`, within [`TIME_TIE_EPS`].
fn ends_at_or_before(end: f64, t: f64) -> bool {
    end <= t + TIME_TIE_EPS
}

/// The number of leading rows of `stream` for which `keep` holds. Refused as
/// an internal error when a later row holds too, so that they are not a
/// prefix: the loader refuses a stream whose rows do not end in increasing
/// order.
fn leading(stream: &str, rows: &[ObservedRow], keep: impl Fn(&ObservedRow) -> bool) -> Result<usize, String> {
    let n = rows.iter().take_while(|r| keep(r)).count();
    match rows[n..].iter().position(&keep) {
        None => Ok(n),
        Some(k) => Err(format!(
            "internal error: row {} of '{stream}' (time {}) ends before row {}, which precedes it; a stream's rows \
             end in increasing order",
            n + k + 1,
            fmt_time(rows[n + k].label),
            n + 1
        )),
    }
}

/// The value a row carries, `None` for `NA`.
fn value_of(stream: &str, row: &ObservedRow) -> Result<Option<f64>, String> {
    match row.cell {
        None => Ok(None),
        Some(ObsCell::Scalar(v)) => Ok(Some(v)),
        Some(ObsCell::HeldOut(v)) => Err(format!(
            "internal error: a held-out cell ({v}) reached a row of '{stream}'; rows read from a file hold observed \
             values or NA"
        )),
    }
}

/// What differs between `a`, a row as `a_in` holds it, and `b`, the row at the
/// same position as `b_in` holds it: the time cells, the value, or the first
/// auxiliary column by name. The parts are those the row digest hashes.
fn difference(a: &ObservedRow, a_in: &str, b: &ObservedRow, b_in: &str) -> String {
    let cells = |r: &ObservedRow| r.temporal.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
    if a.temporal != b.temporal {
        return format!("is labelled {} in {a_in} and {} in {b_in}", cells(a), cells(b));
    }
    let value = |r: &ObservedRow| match r.cell {
        None => "NA".to_string(),
        Some(ObsCell::Scalar(v) | ObsCell::HeldOut(v)) => fmt_value(v),
    };
    if value(a) != value(b) || a.cell.is_some() != b.cell.is_some() {
        return format!("has value {} in {a_in} and value {} in {b_in}", value(a), value(b));
    }
    let column = |r: &ObservedRow, name: &str| r.aux.iter().find(|(k, _)| k == name).map(|(_, v)| *v);
    let mut names: Vec<&str> = a.aux.iter().chain(&b.aux).map(|(k, _)| k.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    for name in names {
        let (x, y) = (column(a, name), column(b, name));
        if x != y {
            let show = |v: Option<f64>| v.map_or(format!("no {name}"), |v| format!("{name} = {}", fmt_value(v)));
            return format!("has {} in {a_in} and {} in {b_in}", show(x), show(y));
        }
    }
    format!("differs in {a_in} from {b_in} by its row digest")
}

/// Refuse `streams` unless its keys are exactly the streams of `partition`.
fn check_streams<V>(partition: &TrainingPartition, streams: &BTreeMap<String, V>) -> Result<(), String> {
    let trained: Vec<&str> = partition.streams().iter().map(|p| p.stream.as_str()).collect();
    let list = trained.iter().map(|s| format!("'{s}'")).collect::<Vec<_>>().join(", ");
    if let Some(extra) = streams.keys().find(|s| !trained.contains(&s.as_str())) {
        return Err(format!("rows are given for stream '{extra}', which the fit did not train on; it trained on {list}"));
    }
    if let Some(missing) = trained.iter().find(|s| !streams.contains_key(**s)) {
        return Err(format!("no rows are given for stream '{missing}', which the fit trained on"));
    }
    Ok(())
}

/// Refuse `rows`, the rows given for `stream`, unless they begin with the
/// stream's training rows in `partition`, by row digest. `training` holds
/// those rows as read again, to name the first row that differs.
fn check_training_prefix(
    partition: &TrainingPartition,
    training: &RowsByStream,
    stream: &str,
    rows: &[ObservedRow],
) -> Result<(), String> {
    let prefix = partition
        .streams()
        .iter()
        .find(|p| p.stream == stream)
        .ok_or_else(|| format!("internal error: the training partition holds no stream '{stream}'"))?;
    let trained: &[ObservedRow] = training.get(stream).map_or(&[], Vec::as_slice);
    if rows.len() < prefix.rows {
        let time = trained.get(rows.len()).map_or(String::new(), |r| format!(" (time {})", fmt_time(r.label)));
        return Err(format!(
            "the rows given for '{stream}' hold {} row(s), and the fit trained on its first {}: row {} of \
             '{stream}'{time} is missing. The rows given for a stream begin with every row the fit trained on, \
             unchanged, followed by the rows after them.",
            rows.len(),
            prefix.rows,
            rows.len() + 1
        ));
    }
    if row_digest(&rows[..prefix.rows])? == prefix.digest {
        return Ok(());
    }
    for (i, (given, fitted)) in rows.iter().zip(trained).take(prefix.rows).enumerate() {
        if row_digest(std::slice::from_ref(given))? != row_digest(std::slice::from_ref(fitted))? {
            return Err(format!(
                "the rows given for '{stream}' are not the rows the fit trained on: row {} of '{stream}' (time {}) {}. \
                 A prediction conditions on the rows its parameters were fitted to; give the file the fit was given, \
                 extended by the rows after it.",
                i + 1,
                fmt_time(fitted.label),
                difference(given, "the rows given", fitted, "the rows trained on")
            ));
        }
    }
    Err(format!(
        "the first {} row(s) given for '{stream}' are not the rows the fit trained on (their row digest differs); \
         give the file the fit was given, extended by the rows after it.",
        prefix.rows
    ))
}

/// Refuse a row of `bound`, after its stream's training rows in `partition`,
/// that ends at or before the training extent, naming the row, the extent and
/// the streams whose training rows reach the row's end. Each stream's rows
/// must already begin with its training rows.
fn refuse_at_or_before_extent(partition: &TrainingPartition, bound: &RowsByStream) -> Result<(), String> {
    let extent = partition.extent();
    let last_trained = |stream: &str, rows: &[ObservedRow]| {
        rows[..partition.rows(stream).min(rows.len())].last().map(|r| r.measures.end())
    };
    for (stream, rows) in bound {
        for (i, r) in rows.iter().enumerate().skip(partition.rows(stream)) {
            let end = r.measures.end();
            if !ends_at_or_before(end, extent) {
                continue;
            }
            let reaching: Vec<String> = bound
                .iter()
                .filter(|(s, rs)| last_trained(s, rs).is_some_and(|t| !ends_before(t, end)))
                .map(|(s, rs)| format!("'{s}' (training rows to t = {})", fmt_time(last_trained(s, rs).unwrap_or(end))))
                .collect();
            return Err(format!(
                "row {} of '{stream}' (time {}) ends at t = {}, at or before the training extent, t = {}, the latest \
                 end among every stream's training rows; the training rows of {} reach that time. Every row given \
                 after a stream's training rows must end strictly after the training rows of every stream: the \
                 draws' weights given rows after the training rows are the filter's likelihood increments after the \
                 training extent, which leave out a row ending at or before it.\n  Give '{stream}' only rows that end \
                 after t = {}, or refit with this row among the training rows.",
                i + 1,
                fmt_time(r.label),
                fmt_time(end),
                fmt_time(extent),
                reaching.join(", "),
                fmt_time(extent)
            ));
        }
    }
    Ok(())
}

/// Refuse a forecast among `readings` whose origin is after `extent`, the
/// training extent, unless some row of `bound`, of any stream, ends at it:
/// naming the observation boundaries on either side, or the last row's end
/// when the origin is after every row. The forecast filters every bound
/// stream, so these are the boundaries of all of them, and an origin at one
/// is a stop the filter makes whether or not the forecast is made from it.
fn refuse_origin_off_the_rows(bound: &RowsByStream, readings: &[Reading], extent: f64, run_start: f64) -> Result<(), String> {
    let boundaries = ObservationBoundaries::new(run_start, bound.values().flatten());
    for reading in readings {
        let Reading::Forecast { origin } = *reading else { continue };
        if ends_at_or_before(origin, extent) || boundaries.is_boundary(origin) {
            continue;
        }
        return Err(match boundaries.earliest_after(origin) {
            None => format!(
                "--origin t = {} is after the end of the last row of the data the forecast is given, t = {}: a \
                 forecast's state is conditioned on the rows up to its origin, and no row reaches it. Supply the \
                 rows up to the origin with --data STREAM=FILE or --data-held-out STREAM=FILE, or give an origin at \
                 or before t = {}.",
                fmt_time(origin),
                fmt_time(boundaries.last_row_end().unwrap_or(extent)),
                fmt_time(boundaries.last_row_end().unwrap_or(extent))
            ),
            Some(after) => format!(
                "--origin t = {} is not a time at which a row of the data the forecast is given ends; the \
                 observation boundaries on either side are {} and t = {}. A forecast's origin is the end of some \
                 row of some stream, a row whose value is NA included, so that the particle filter already stops \
                 there; give one of those times.",
                fmt_time(origin),
                boundaries.latest_before(origin),
                fmt_time(after)
            ),
        });
    }
    Ok(())
}

/// Refuse a row of `bound` that one of `readings` reads and that ends after
/// `run_end`. A request that predicts the data's rows reads every row of the
/// streams in `predicted`; a forecast reads the rows through its origin.
fn refuse_after_run(
    bound: &RowsByStream,
    readings: &[Reading],
    predicted: &BTreeSet<String>,
    run_end: f64,
) -> Result<(), String> {
    let predicts_rows = readings.iter().any(|r| r.predicts_rows());
    let latest_origin = readings
        .iter()
        .filter_map(|r| match r {
            Reading::Forecast { origin } => Some(*origin),
            Reading::FreeForward | Reading::OneStep => None,
        })
        .reduce(f64::max);
    for (stream, rows) in bound {
        let reads_every_row = predicts_rows && predicted.contains(stream);
        for (i, r) in rows.iter().enumerate() {
            let end = r.measures.end();
            let read = reads_every_row || latest_origin.is_some_and(|o| ends_at_or_before(end, o));
            if read && !ends_at_or_before(end, run_end) {
                return Err(format!(
                    "row {} of '{stream}' (time {}) ends at t = {}, after the end of the run, t = {} (`simulate {{ to \
                     }}`); a prediction reads rows only within the run. Leave the row out, or extend the run.",
                    i + 1,
                    fmt_time(r.label),
                    fmt_time(end),
                    fmt_time(run_end)
                ));
            }
        }
    }
    Ok(())
}

impl ConditioningRows {
    /// `rows`, per stream, as the conditioning rows of a prediction whose
    /// parameters were fitted to `partition`'s training rows. `training` holds
    /// those rows as read again, and names the first row that differs when
    /// one does.
    ///
    /// Refused: a stream the partition does not hold, or a partition stream
    /// missing from `rows`; a stream whose rows do not begin with its
    /// training rows, by row digest, naming the first row that is missing or
    /// differs and what differs in it; and a row after the training rows that
    /// ends at or before the training extent.
    pub(crate) fn new(partition: &TrainingPartition, training: &RowsByStream, rows: RowsByStream) -> Result<Self, String> {
        check_streams(partition, &rows)?;
        for (stream, r) in &rows {
            check_training_prefix(partition, training, stream, r)?;
        }
        refuse_at_or_before_extent(partition, &rows)?;
        let streams = rows
            .into_iter()
            .map(|(stream, rows)| {
                let training = partition.rows(&stream);
                (stream, StreamPrefix { training, rows })
            })
            .collect();
        Ok(ConditioningRows { streams })
    }

    /// The conditioning rows of `stream`, the training rows first; empty for a
    /// stream it does not hold.
    pub(crate) fn rows(&self, stream: &str) -> &[ObservedRow] {
        self.streams.get(stream).map_or(&[], |p| p.rows.as_slice())
    }

    /// The conditioning rows of `stream` after its training rows.
    pub(crate) fn after_training(&self, stream: &str) -> &[ObservedRow] {
        self.streams.get(stream).map_or(&[], |p| &p.rows[p.training..])
    }

    /// Whether some stream's conditioning rows after its training rows hold
    /// a value: a row whose value is `NA` assimilates nothing.
    pub(crate) fn valued_after_training(&self) -> bool {
        self.streams.values().any(|p| p.rows[p.training..].iter().any(|r| matches!(r.cell, Some(ObsCell::Scalar(_)))))
    }

    /// Each stream's conditioning rows as a row count and row digest, sorted
    /// by stream name.
    pub(crate) fn prefixes(&self) -> Result<Vec<RowPrefix>, String> {
        self.streams
            .iter()
            .map(|(stream, p)| Ok(RowPrefix { stream: stream.clone(), rows: p.rows.len(), digest: row_digest(&p.rows)? }))
            .collect()
    }
}

impl TargetRows {
    /// `rows`, per stream, as the target rows of a prediction that
    /// conditions on `conditioning`: each stream's rows follow its
    /// conditioning rows, the first at the position after the last of them,
    /// in order, and each ends after the last conditioning row of the
    /// stream. Refused naming the first row that does not.
    pub(crate) fn following(conditioning: &ConditioningRows, rows: BTreeMap<String, Vec<ObservedRow>>) -> Result<Self, String> {
        for (stream, targets) in &rows {
            let prefix = conditioning.rows(stream);
            let last_end = prefix.last().map(|r| r.measures.end());
            for (i, r) in targets.iter().enumerate() {
                if r.position != prefix.len() + i {
                    return Err(format!(
                        "internal error: target row {} of '{stream}' is at position {}, and follows {} conditioning \
                         row(s)",
                        i + 1,
                        r.position,
                        prefix.len()
                    ));
                }
                if last_end.is_some_and(|e| ends_at_or_before(r.measures.end(), e)) {
                    return Err(format!(
                        "internal error: target row {} of '{stream}' (time {}) ends at or before the last \
                         conditioning row of the stream",
                        i + 1,
                        fmt_time(r.label)
                    ));
                }
            }
        }
        Ok(TargetRows { streams: rows.into_iter().filter(|(_, r)| !r.is_empty()).collect() })
    }

    /// The target rows of `stream`; empty for a stream with none.
    pub(crate) fn rows(&self, stream: &str) -> &[ObservedRow] {
        self.streams.get(stream).map_or(&[], Vec::as_slice)
    }

    /// Each stream's target rows without their values, by stream name; a
    /// stream with no target row has no record.
    pub(crate) fn records(&self) -> BTreeMap<String, TargetRowRecord> {
        self.streams.iter().map(|(stream, rows)| (stream.clone(), TargetRowRecord::of(rows))).collect()
    }
}

impl TargetRowRecord {
    /// The record of `rows`, one stream's target rows.
    fn of(rows: &[ObservedRow]) -> Self {
        let mut columns: Vec<&str> = rows.iter().flat_map(|r| r.design.iter().map(|(k, _)| k.as_str())).collect();
        columns.sort_unstable();
        columns.dedup();
        let mut text = String::from("position\tlabel\tmeasures\tstart\tend");
        for name in &columns {
            text.push_str(&format!("\taux.{name}"));
        }
        text.push('\n');
        for r in rows {
            let kind = match r.measures {
                Measures::Instant(_) => "instant",
                Measures::Period(_) => "period",
            };
            text.push_str(&format!("{}\t{}\t{kind}\t{}\t{}", r.position, r.label, r.measures.start(), r.measures.end()));
            for name in &columns {
                match r.design.iter().find(|(k, _)| k == name) {
                    Some((_, v)) => text.push_str(&format!("\t{v}")),
                    None => text.push_str("\tNA"),
                }
            }
            text.push('\n');
        }
        TargetRowRecord { bytes: text.into_bytes() }
    }
}

impl TargetRowRecord {
    /// The target rows the record describes, without their values: each
    /// row's position, label and what it measures, no observed value, and
    /// its design columns as both its design and its auxiliary columns, so a
    /// filter can draw the row's prediction (`binomial(n = tested)` reads
    /// `tested`) from a row whose value it is not given. The time cells are
    /// the label alone.
    pub(crate) fn rows(&self) -> Result<Vec<ObservedRow>, String> {
        let text = std::str::from_utf8(&self.bytes).map_err(|e| format!("a target-row record is not text: {e}"))?;
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().ok_or("a target-row record has no header")?.split('\t').collect();
        if header.len() < 5 || header[..5] != ["position", "label", "measures", "start", "end"] {
            return Err(format!("a target-row record's header is `{}`", header.join("\t")));
        }
        let columns: Vec<&str> = header[5..]
            .iter()
            .map(|h| h.strip_prefix("aux.").ok_or_else(|| format!("a target-row record has the column `{h}`")))
            .collect::<Result<_, _>>()?;
        let number = |cell: &str| -> Result<f64, String> {
            cell.parse::<f64>().map_err(|e| format!("a target-row record holds `{cell}`, not a number: {e}"))
        };
        let mut rows = Vec::new();
        for line in lines {
            let cells: Vec<&str> = line.split('\t').collect();
            if cells.len() != header.len() {
                return Err(format!("a target-row record's line `{line}` has {} cells, and its header {}", cells.len(), header.len()));
            }
            let (start, end) = (number(cells[3])?, number(cells[4])?);
            let measures = match cells[2] {
                "instant" => Measures::Instant(end),
                "period" => Measures::Period(sim::inference::Period::new(start, end).map_err(|e| format!("{e:?}"))?),
                other => return Err(format!("a target-row record measures `{other}`")),
            };
            let mut design = Vec::new();
            for (name, cell) in columns.iter().zip(&cells[5..]) {
                if *cell != "NA" {
                    design.push((name.to_string(), number(cell)?));
                }
            }
            let label = number(cells[1])?;
            rows.push(ObservedRow {
                position: cells[0].parse().map_err(|e| format!("a target-row record's position `{}`: {e}", cells[0]))?,
                label,
                measures,
                temporal: vec![crate::caltime_load::TemporalCell::Number(label)],
                cell: None,
                aux: design.clone(),
                design,
            });
        }
        Ok(rows)
    }
}

impl store::Content for TargetRowRecord {
    fn to_bytes(&self) -> Vec<u8> {
        self.bytes.clone()
    }

    fn from_bytes(bytes: &[u8]) -> store::Result<Self> {
        Ok(TargetRowRecord { bytes: bytes.to_vec() })
    }
}

/// `bound`, every row bound to the prediction per stream, divided into the
/// conditioning rows and target rows of `predict`'s requests. Every stream of
/// `partition` must be bound, and only those; `training` holds each stream's
/// training rows as read again ([`ConditioningRows::new`]). `predicted` is
/// the streams the requests that predict data rows read: every bound stream,
/// or `--stream`'s selection. `run_start` and `run_end` are `simulate { from
/// }` and `simulate { to }`.
///
/// Refused, in this order: a stream whose rows do not begin with its training
/// rows; a row after the training rows, of any stream, that ends at or before
/// the training extent; a forecast origin after the training extent at which
/// no bound row ends; and a row some request reads that ends after
/// `run_end`.
pub(crate) fn split(
    predict: &ResolvedPredict,
    partition: &TrainingPartition,
    training: &RowsByStream,
    bound: RowsByStream,
    predicted: &BTreeSet<String>,
    run_start: f64,
    run_end: f64,
) -> Result<SplitRows, String> {
    let readings = predict
        .requests()
        .iter()
        .map(|r| Reading::of(r, partition.extent()))
        .collect::<Result<Vec<_>, String>>()?;
    split_readings(&readings, partition, training, bound, predicted, run_start, run_end)
}

/// [`split`] for the readings of a prediction's requests.
fn split_readings(
    readings: &[Reading],
    partition: &TrainingPartition,
    training: &RowsByStream,
    bound: RowsByStream,
    predicted: &BTreeSet<String>,
    run_start: f64,
    run_end: f64,
) -> Result<SplitRows, String> {
    check_streams(partition, &bound)?;
    for (stream, rows) in &bound {
        check_training_prefix(partition, training, stream, rows)?;
    }
    refuse_at_or_before_extent(partition, &bound)?;
    refuse_origin_off_the_rows(&bound, readings, partition.extent(), run_start)?;
    refuse_after_run(&bound, readings, predicted, run_end)?;
    // The one-step filter's stops: the row ends of the streams it binds.
    let boundaries = ObservationBoundaries::new(
        run_start,
        bound.iter().filter(|(s, _)| predicted.contains(*s)).flat_map(|(_, rows)| rows),
    );
    let predicts_rows = readings.iter().any(|r| r.predicts_rows());
    let mut conditioning = RowsByStream::new();
    let mut targets = BTreeMap::new();
    for (stream, mut rows) in bound {
        let read_as_data = predicted.contains(&stream);
        let mut n = partition.rows(&stream);
        for reading in readings.iter().filter(|r| read_as_data || !r.predicts_rows()) {
            n = n.max(reading.assimilated(&stream, &rows, &boundaries)?);
        }
        // A forecast alone predicts no row, so its rows after the origin are
        // read by no request; nor are the rows of a stream no data-row
        // request predicts.
        let rest = rows.split_off(n);
        if predicts_rows && read_as_data && !rest.is_empty() {
            targets.insert(stream.clone(), rest);
        }
        conditioning.insert(stream, rows);
    }
    Ok(SplitRows {
        conditioning: ConditioningRows::new(partition, training, conditioning)?,
        targets: TargetRows { streams: targets },
    })
}

impl EvaluationOutcomes {
    /// The outcome rows `given`, per stream, of a prediction that conditioned
    /// on `conditioning`. Every stream of `given` must be one `conditioning`
    /// holds, and its rows must begin with the stream's conditioning rows,
    /// equal by row digest: the outcome of a conditioning row is its
    /// conditioning value. Refused naming the first row that is missing or
    /// differs, and what differs in it.
    pub(crate) fn new(conditioning: &ConditioningRows, given: RowsByStream) -> Result<Self, String> {
        let mut streams = BTreeMap::new();
        for (stream, rows) in given {
            let Some(prefix) = conditioning.streams.get(&stream) else {
                let list = conditioning.streams.keys().map(|s| format!("'{s}'")).collect::<Vec<_>>().join(", ");
                return Err(format!(
                    "outcome rows are given for stream '{stream}', which the prediction does not bind; it binds {list}"
                ));
            };
            for (i, conditioned) in prefix.rows.iter().enumerate() {
                let Some(outcome) = rows.get(i) else {
                    return Err(format!(
                        "the outcome rows of '{stream}' hold {} row(s), and the prediction conditioned on {}: row {} of \
                         '{stream}' (time {}) is missing. The outcomes of a stream begin with every row the prediction \
                         conditioned on, unchanged, followed by the rows after them.",
                        rows.len(),
                        prefix.rows.len(),
                        i + 1,
                        fmt_time(conditioned.label)
                    ));
                };
                if row_digest(std::slice::from_ref(outcome))? != row_digest(std::slice::from_ref(conditioned))? {
                    return Err(format!(
                        "the outcome rows of '{stream}' differ from the rows the prediction conditioned on: row {} of \
                         '{stream}' (time {}) {}. The outcome of a row the prediction conditioned on is the value it \
                         conditioned on; score with the rows the prediction was given, extended by the rows after them.",
                        i + 1,
                        fmt_time(conditioned.label),
                        difference(outcome, "the outcomes", conditioned, "the conditioning rows")
                    ));
                }
            }
            let outcomes = rows
                .iter()
                .map(|r| Ok(Outcome { position: r.position, measures: r.measures, value: value_of(&stream, r)? }))
                .collect::<Result<Vec<_>, String>>()?;
            streams.insert(stream, outcomes);
        }
        Ok(EvaluationOutcomes { streams })
    }

    /// The outcome rows of `stream`; empty for a stream with none.
    pub(crate) fn outcomes(&self, stream: &str) -> &[Outcome] {
        self.streams.get(stream).map_or(&[], Vec::as_slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caltime_load::TemporalCell;
    use crate::fit::training_partition::WholeFiles;
    use sim::inference::{ObsCell, Period};

    /// A weekly row labelled with the end of week `w` (7·w), measuring the week
    /// before it, at `position` in its stream.
    fn week(position: usize, w: u32, value: Option<f64>) -> ObservedRow {
        let end = 7.0 * f64::from(w);
        row(position, end - 7.0, end, value)
    }

    fn row(position: usize, start: f64, end: f64, value: Option<f64>) -> ObservedRow {
        ObservedRow {
            position,
            label: end,
            measures: Measures::Period(Period::new(start, end).unwrap()),
            temporal: vec![TemporalCell::Number(end)],
            cell: value.map(ObsCell::Scalar),
            aux: vec![],
            design: vec![],
        }
    }

    /// Weeks `from..=to` of one stream, at positions from 0, each valued by
    /// its week number.
    fn weeks(from: u32, to: u32) -> Vec<ObservedRow> {
        (from..=to).enumerate().map(|(i, w)| week(i, w, Some(f64::from(w)))).collect()
    }

    fn by_stream(streams: &[(&str, Vec<ObservedRow>)]) -> RowsByStream {
        streams.iter().map(|(s, r)| (s.to_string(), r.clone())).collect()
    }

    fn partition_of(training: &RowsByStream) -> TrainingPartition {
        TrainingPartition::whole(training, WholeFiles::SeparateHoldoutFiles).unwrap()
    }

    const RUN_START: f64 = 0.0;

    /// Every stream of `training`: no `--stream` selection.
    fn every(training: &RowsByStream) -> BTreeSet<String> {
        training.keys().cloned().collect()
    }
    const RUN_END: f64 = 140.0;

    fn positions(rows: &[ObservedRow]) -> Vec<usize> {
        rows.iter().map(|r| r.position).collect()
    }

    /// Held-out weeks 7 to 10 bound to a one-step prediction: weeks 7, 8 and
    /// 9 are assimilated before the prediction of week 10, and week 10 before
    /// no prediction.
    #[test]
    fn one_step_conditions_on_every_row_before_the_last() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let one_step = ResolvedPredict::new(vec![PredictionRequest::one_step()]).unwrap();
        let s = split(&one_step, &partition, &training, by_stream(&[("cases", weeks(1, 10))]), &every(&training), RUN_START, RUN_END).unwrap();
        assert_eq!(positions(s.conditioning.rows("cases")), (0..9).collect::<Vec<_>>());
        assert_eq!(positions(s.conditioning.after_training("cases")), vec![6, 7, 8], "weeks 7, 8 and 9");
        assert_eq!(positions(s.targets.rows("cases")), vec![9], "week 10");
    }

    /// The default prediction is free-forward and one-step; free-forward
    /// conditions on nothing, so the union is one-step's rows.
    #[test]
    fn the_union_over_free_forward_and_one_step_is_one_steps_rows() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let both = ResolvedPredict::default_filtered();
        let s = split(&both, &partition, &training, by_stream(&[("cases", weeks(1, 10))]), &every(&training), RUN_START, RUN_END).unwrap();
        assert_eq!(positions(s.conditioning.after_training("cases")), vec![6, 7, 8]);
        assert_eq!(positions(s.targets.rows("cases")), vec![9]);
    }

    /// Free-forward assimilates nothing: every supplied row is a target, and
    /// the conditioning rows are the training rows alone.
    #[test]
    fn free_forward_conditions_on_no_supplied_row() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let s = split(&ResolvedPredict::free_forward(), &partition, &training, by_stream(&[("cases", weeks(1, 10))]), &every(&training), RUN_START, RUN_END)
            .unwrap();
        assert_eq!(positions(s.conditioning.rows("cases")), (0..6).collect::<Vec<_>>());
        assert_eq!(positions(s.targets.rows("cases")), vec![6, 7, 8, 9]);
    }

    /// A forecast from the end of week 8 assimilates weeks 7 and 8, the row
    /// ending at the origin included, and reads nothing after it.
    #[test]
    fn a_forecast_conditions_through_its_origin_and_reads_nothing_after() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let s = split_readings(
            &[Reading::Forecast { origin: 56.0 }],
            &partition,
            &training,
            by_stream(&[("cases", weeks(1, 10))]),
            &every(&training),
            RUN_START,
            RUN_END,
        )
        .unwrap();
        assert_eq!(positions(s.conditioning.after_training("cases")), vec![6, 7], "weeks 7 and 8");
        assert!(s.targets.rows("cases").is_empty(), "a forecast predicts no row");
        // A row after the origin is not read, so ending after the run does
        // not refuse it.
        let mut late = weeks(1, 10);
        late.push(week(10, 30, Some(1.0)));
        assert!(split_readings(&[Reading::Forecast { origin: 56.0 }], &partition, &training, by_stream(&[("cases", late)]), &every(&training), RUN_START, RUN_END)
            .is_ok());
    }

    /// A forecast from origin 56, after the training rows, conditions on the
    /// rows through it; an origin at no row end is refused naming the
    /// boundaries on either side, and one after the last row naming its end.
    /// With two streams an origin at the end of either one's row is a
    /// boundary, a row whose value is `NA` included.
    #[test]
    fn a_later_origin_is_a_time_some_bound_row_ends() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let at = |origin: f64| {
            ResolvedPredict::new(vec![PredictionRequest::forecast_from(OriginSpec::At(origin), 14.0)]).unwrap()
        };
        let s = split(&at(56.0), &partition, &training, by_stream(&[("cases", weeks(1, 10))]), &every(&training), RUN_START, RUN_END)
            .unwrap();
        assert_eq!(positions(s.conditioning.after_training("cases")), vec![6, 7], "weeks 7 and 8");

        let err = split(&at(52.5), &partition, &training, by_stream(&[("cases", weeks(1, 10))]), &every(&training), RUN_START, RUN_END)
            .unwrap_err();
        assert_eq!(
            err,
            "--origin t = 52.5 is not a time at which a row of the data the forecast is given ends; the observation \
             boundaries on either side are t = 49 and t = 56. A forecast's origin is the end of some row of some \
             stream, a row whose value is NA included, so that the particle filter already stops there; give one of \
             those times."
        );
        let err = split(&at(77.0), &partition, &training, by_stream(&[("cases", weeks(1, 10))]), &every(&training), RUN_START, RUN_END)
            .unwrap_err();
        assert_eq!(
            err,
            "--origin t = 77 is after the end of the last row of the data the forecast is given, t = 70: a \
             forecast's state is conditioned on the rows up to its origin, and no row reaches it. Supply the rows \
             up to the origin with --data STREAM=FILE or --data-held-out STREAM=FILE, or give an origin at or \
             before t = 70."
        );
        let err = split(&at(56.0), &partition, &training, training.clone(), &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("after the end of the last row of the data the forecast is given, t = 42"), "{err}");

        // A daily stream's row ending at 52 makes 52 a boundary for both;
        // an NA row's end is one too.
        let training = by_stream(&[("cases", weeks(1, 6)), ("daily", vec![row(0, 41.0, 42.0, Some(1.0))])]);
        let partition = partition_of(&training);
        let daily = vec![row(0, 41.0, 42.0, Some(1.0)), row(1, 51.0, 52.0, None)];
        let s = split(&at(52.0), &partition, &training, by_stream(&[("cases", weeks(1, 10)), ("daily", daily)]), &every(&training), RUN_START, RUN_END)
            .unwrap();
        assert_eq!(positions(s.conditioning.after_training("cases")), vec![6], "week 7 ends at 49, before 52");
        assert_eq!(positions(s.conditioning.after_training("daily")), vec![1], "the NA row ending at 52");
    }

    /// A forecast from the end of the training rows has its origin at the
    /// training extent: its conditioning rows are the training rows.
    #[test]
    fn a_forecast_from_the_training_end_conditions_on_the_training_rows() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let forecast = ResolvedPredict::new(vec![PredictionRequest::forecast_from(crate::fit::prediction_request::OriginSpec::TrainingEnd, 28.0)]).unwrap();
        let s = split(&forecast, &partition, &training, by_stream(&[("cases", weeks(1, 10))]), &every(&training), RUN_START, RUN_END).unwrap();
        assert_eq!(positions(s.conditioning.rows("cases")), (0..6).collect::<Vec<_>>());
        assert!(s.targets.rows("cases").is_empty());
    }

    /// Cases trained through week 6 and hospitalisations through week 4:
    /// hospitalisation rows for weeks 5 and 6 end at or before the training
    /// extent, week 6, and are refused, naming the row and the extent.
    #[test]
    fn a_supplied_row_at_or_before_the_training_extent_is_refused() {
        let training = by_stream(&[("cases", weeks(1, 6)), ("hosp", weeks(1, 4))]);
        let partition = partition_of(&training);
        let bound = by_stream(&[("cases", weeks(1, 8)), ("hosp", weeks(1, 6))]);
        let err = split(&ResolvedPredict::default_filtered(), &partition, &training, bound, &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("row 5 of 'hosp' (time 35) ends at t = 35"), "{err}");
        assert!(err.contains("training extent, t = 42"), "{err}");
        assert!(err.contains("'cases'"), "names the stream whose training reaches it: {err}");
        // Every request refuses it, a forecast included.
        let forecast = ResolvedPredict::new(vec![PredictionRequest::forecast_from(crate::fit::prediction_request::OriginSpec::TrainingEnd, 28.0)]).unwrap();
        let bound = by_stream(&[("cases", weeks(1, 8)), ("hosp", weeks(1, 6))]);
        assert!(split(&forecast, &partition, &training, bound, &every(&training), RUN_START, RUN_END).is_err());
        // A row ending a tie's width after the extent is still at it.
        let mut tied = weeks(1, 4);
        tied.push(row(4, 35.0, 42.0 + 1e-10, Some(5.0)));
        let bound = by_stream(&[("cases", weeks(1, 8)), ("hosp", tied)]);
        let err = split(&ResolvedPredict::default_filtered(), &partition, &training, bound, &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("row 5 of 'hosp'"), "{err}");
        // ConditioningRows::new refuses it by itself.
        let err = ConditioningRows::new(&partition, &training, by_stream(&[("cases", weeks(1, 8)), ("hosp", weeks(1, 5))]))
            .unwrap_err();
        assert!(err.contains("row 5 of 'hosp'"), "{err}");
    }

    /// Rows that do not begin with the training rows are refused, naming the
    /// first row that differs and what differs in it, or the first missing.
    #[test]
    fn rows_that_do_not_begin_with_the_training_rows_are_refused() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let one_step = ResolvedPredict::new(vec![PredictionRequest::one_step()]).unwrap();

        let mut edited = weeks(1, 10);
        edited[2].cell = Some(ObsCell::Scalar(30.0));
        let err = split(&one_step, &partition, &training, by_stream(&[("cases", edited)]), &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("row 3 of 'cases' (time 21)"), "{err}");
        assert!(err.contains("value 30") && err.contains("value 3"), "{err}");

        let mut aux = weeks(1, 10);
        aux[1].aux = vec![("tested".into(), 40.0)];
        let err = split(&one_step, &partition, &training, by_stream(&[("cases", aux)]), &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("row 2 of 'cases'") && err.contains("tested"), "{err}");

        let mut na = weeks(1, 10);
        na[0].cell = None;
        let err = split(&one_step, &partition, &training, by_stream(&[("cases", na)]), &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("row 1 of 'cases'") && err.contains("NA"), "{err}");

        let err = split(&one_step, &partition, &training, by_stream(&[("cases", weeks(1, 4))]), &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("row 5 of 'cases' (time 35) is missing"), "{err}");

        let err = split(&one_step, &partition, &training, by_stream(&[("cases", weeks(2, 10))]), &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("row 1 of 'cases'"), "{err}");

        let err = split(&one_step, &partition, &training, by_stream(&[("deaths", weeks(1, 10))]), &every(&training), RUN_START, RUN_END).unwrap_err();
        assert!(err.contains("'deaths'"), "{err}");
    }

    /// A daily and a weekly stream whose last rows end within the tie
    /// tolerance share one stop: both are targets under one-step, and the
    /// rows before them condition.
    #[test]
    fn row_ends_within_the_tie_tolerance_share_a_stop() {
        let daily = |from: u32, to: u32, last_end: f64| -> Vec<ObservedRow> {
            (from..=to)
                .enumerate()
                .map(|(i, d)| {
                    let end = if d == to { last_end } else { f64::from(d) };
                    row(i, end - 1.0, end, Some(1.0))
                })
                .collect()
        };
        let training = by_stream(&[("daily", daily(1, 42, 42.0)), ("weekly", weeks(1, 6))]);
        let partition = partition_of(&training);
        let mut weekly = weeks(1, 7);
        weekly[6] = row(6, 42.0, 49.0 + 3e-10, Some(7.0));
        let bound = by_stream(&[("daily", daily(1, 49, 49.0 - 3e-10)), ("weekly", weekly)]);
        let one_step = ResolvedPredict::new(vec![PredictionRequest::one_step()]).unwrap();
        let s = split(&one_step, &partition, &training, bound, &every(&training), RUN_START, RUN_END).unwrap();
        assert_eq!(positions(s.targets.rows("daily")), vec![48], "the daily row ending at day 49");
        assert_eq!(positions(s.targets.rows("weekly")), vec![6], "the weekly row ending at day 49");
        assert_eq!(s.conditioning.rows("daily").len(), 48);
        assert_eq!(s.conditioning.rows("weekly").len(), 6);
    }

    /// Row ends chained less than two tie widths apart group as the filter
    /// groups its stops, each to the first time of its group: ends at
    /// 70 − 1.5e-9 and 70 − 0.7e-9 are one stop, and 70, more than a tie
    /// width after its first time, is the last stop. The row ending at
    /// 70 − 0.7e-9 is within a tie width of the last stop and is assimilated
    /// before it.
    #[test]
    fn chained_row_ends_belong_to_the_stop_their_group_starts_at() {
        let ending = |end: f64| -> Vec<ObservedRow> {
            let mut rows = weeks(1, 9);
            rows.push(row(9, 63.0, end, Some(10.0)));
            rows
        };
        let training = by_stream(&[("a", weeks(1, 6)), ("b", weeks(1, 6)), ("c", weeks(1, 6))]);
        let partition = partition_of(&training);
        let bound = by_stream(&[("a", ending(70.0 - 1.5e-9)), ("b", ending(70.0 - 0.7e-9)), ("c", ending(70.0))]);
        let one_step = ResolvedPredict::new(vec![PredictionRequest::one_step()]).unwrap();
        let s = split(&one_step, &partition, &training, bound, &every(&training), RUN_START, RUN_END).unwrap();
        assert!(s.targets.rows("a").is_empty() && s.targets.rows("b").is_empty(), "a and b end at the earlier stop");
        assert_eq!(positions(s.targets.rows("c")), vec![9], "c ends at the last stop");
        assert_eq!(s.conditioning.rows("b").len(), 10);
    }

    /// Under `--stream cases` the one-step filter binds cases alone: its last
    /// stop is cases' last row end, and hosp's supplied rows are neither
    /// assimilated nor predicted, though a row of hosp ending after the run
    /// would be refused had hosp been predicted.
    #[test]
    fn a_stream_the_data_row_requests_do_not_predict_contributes_no_row() {
        let training = by_stream(&[("cases", weeks(1, 6)), ("hosp", weeks(1, 6))]);
        let partition = partition_of(&training);
        let bound = || by_stream(&[("cases", weeks(1, 9)), ("hosp", weeks(1, 21))]);
        let cases = BTreeSet::from(["cases".to_string()]);
        let one_step = ResolvedPredict::new(vec![PredictionRequest::one_step()]).unwrap();
        let s = split(&one_step, &partition, &training, bound(), &cases, RUN_START, RUN_END).unwrap();
        assert_eq!(positions(s.targets.rows("cases")), vec![8], "cases week 9 ends at the last stop of cases");
        assert_eq!(positions(s.conditioning.after_training("cases")), vec![6, 7]);
        assert!(s.conditioning.after_training("hosp").is_empty() && s.targets.rows("hosp").is_empty());
        assert!(split(&one_step, &partition, &training, bound(), &every(&training), RUN_START, RUN_END).is_err(),
            "hosp week 21 ends after the run, and is read when hosp is predicted");
        // A forecast filters every bound stream.
        let forecast = split_readings(&[Reading::Forecast { origin: 56.0 }], &partition, &training,
            by_stream(&[("cases", weeks(1, 9)), ("hosp", weeks(1, 9))]), &cases, RUN_START, RUN_END).unwrap();
        assert_eq!(positions(forecast.conditioning.after_training("hosp")), vec![6, 7]);
    }

    /// Two streams whose last rows end at different times: only the rows
    /// ending at the greatest end are targets under one-step.
    #[test]
    fn only_rows_at_the_greatest_end_are_one_step_targets() {
        let training = by_stream(&[("cases", weeks(1, 6)), ("hosp", weeks(1, 6))]);
        let partition = partition_of(&training);
        let bound = by_stream(&[("cases", weeks(1, 10)), ("hosp", weeks(1, 9))]);
        let one_step = ResolvedPredict::new(vec![PredictionRequest::one_step()]).unwrap();
        let s = split(&one_step, &partition, &training, bound, &every(&training), RUN_START, RUN_END).unwrap();
        assert_eq!(positions(s.targets.rows("cases")), vec![9], "cases week 10");
        assert!(s.targets.rows("hosp").is_empty(), "hosp week 9 ends before week 10");
        assert_eq!(positions(s.conditioning.after_training("hosp")), vec![6, 7, 8]);
    }

    /// An `NA` row enters as what it is: a trailing one is a target, and the
    /// rows before it condition; an interior one is a conditioning row with
    /// no value.
    #[test]
    fn na_rows_are_conditioning_rows_or_targets_by_position() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let one_step = ResolvedPredict::new(vec![PredictionRequest::one_step()]).unwrap();
        let mut rows = weeks(1, 11);
        rows[7].cell = None; // week 8, interior
        rows[10].cell = None; // week 11, trailing
        let s = split(&one_step, &partition, &training, by_stream(&[("cases", rows)]), &every(&training), RUN_START, RUN_END).unwrap();
        assert_eq!(positions(s.conditioning.after_training("cases")), vec![6, 7, 8, 9], "weeks 7 to 10");
        assert!(s.conditioning.rows("cases")[7].cell.is_none(), "week 8 conditions with no value");
        assert_eq!(positions(s.targets.rows("cases")), vec![10], "week 11, NA, is predicted");
    }

    /// A row a request reads that ends after the end of the run is refused.
    #[test]
    fn a_row_ending_after_the_run_is_refused() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let err = split(&ResolvedPredict::default_filtered(), &partition, &training, by_stream(&[("cases", weeks(1, 21))]), &every(&training), RUN_START, RUN_END)
            .unwrap_err();
        assert!(err.contains("row 21 of 'cases' (time 147) ends at t = 147") && err.contains("t = 140"), "{err}");
        assert!(split(&ResolvedPredict::default_filtered(), &partition, &training, by_stream(&[("cases", weeks(1, 20))]), &every(&training), RUN_START, RUN_END)
            .is_ok());
    }

    /// The conditioning rows' prefixes are the row counts and digests of the
    /// rows assimilated.
    #[test]
    fn the_prefixes_digest_the_conditioning_rows() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let c = ConditioningRows::new(&partition, &training, by_stream(&[("cases", weeks(1, 9))])).unwrap();
        let p = c.prefixes().unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].stream.as_str(), p[0].rows), ("cases", 9));
        assert_eq!(p[0].digest, row_digest(&weeks(1, 9)).unwrap());
    }

    /// The outcome of a conditioning row must be its conditioning value; the
    /// rows after them are the outcomes alone.
    #[test]
    fn an_outcome_of_a_conditioning_row_is_its_conditioning_value() {
        let training = by_stream(&[("cases", weeks(1, 6))]);
        let partition = partition_of(&training);
        let c = ConditioningRows::new(&partition, &training, by_stream(&[("cases", weeks(1, 9))])).unwrap();
        let o = EvaluationOutcomes::new(&c, by_stream(&[("cases", weeks(1, 10))])).unwrap();
        let last = o.outcomes("cases").last().copied().unwrap();
        assert_eq!((last.position, last.value, last.measures.end()), (9, Some(10.0), 70.0));
        assert_eq!(o.outcomes("cases").len(), 10);

        let mut edited = weeks(1, 10);
        edited[7].cell = Some(ObsCell::Scalar(80.0));
        let err = EvaluationOutcomes::new(&c, by_stream(&[("cases", edited)])).unwrap_err();
        assert!(err.contains("row 8 of 'cases' (time 56)") && err.contains("value 80") && err.contains("value 8"), "{err}");

        let err = EvaluationOutcomes::new(&c, by_stream(&[("cases", weeks(1, 8))])).unwrap_err();
        assert!(err.contains("row 9 of 'cases' (time 63) is missing"), "{err}");

        let err = EvaluationOutcomes::new(&c, by_stream(&[("deaths", weeks(1, 10))])).unwrap_err();
        assert!(err.contains("'deaths'"), "{err}");
    }
    /// The record holds each target row's position, dates and design columns,
    /// sorted by name, and no value: a row whose value is `NA` keeps its
    /// `tested`, a column the file wrote `NA` is `NA`, and the bytes do not
    /// change with a value.
    #[test]
    fn the_target_row_record_is_the_rows_without_their_values() {
        use store::Content;
        let design = |row: &mut ObservedRow, cols: &[(&str, f64)]| {
            row.design = cols.iter().map(|(k, v)| (k.to_string(), *v)).collect();
            if row.cell.is_some() {
                row.aux = row.design.clone();
            }
        };
        let mut rows = vec![week(9, 10, Some(4.0)), week(10, 11, None), week(11, 12, None)];
        design(&mut rows[0], &[("tested", 40.0), ("offset", 0.5)]);
        design(&mut rows[1], &[("tested", 38.0), ("offset", 0.25)]);
        design(&mut rows[2], &[("offset", 1.0)]);
        rows[2].measures = Measures::Instant(84.0);
        let bytes = TargetRowRecord::of(&rows).to_bytes();
        assert_eq!(
            String::from_utf8(bytes.clone()).unwrap(),
            "position\tlabel\tmeasures\tstart\tend\taux.offset\taux.tested\n\
             9\t70\tperiod\t63\t70\t0.5\t40\n\
             10\t77\tperiod\t70\t77\t0.25\t38\n\
             11\t84\tinstant\t84\t84\t1\tNA\n"
        );
        let mut valued = rows.clone();
        valued[0].cell = Some(ObsCell::Scalar(400.0));
        valued[1].cell = Some(ObsCell::Scalar(7.0));
        assert_eq!(TargetRowRecord::of(&valued).to_bytes(), bytes, "a value changes nothing");
        let mut tested = rows.clone();
        tested[1].design[0].1 = 39.0;
        assert_ne!(TargetRowRecord::of(&tested).to_bytes(), bytes, "a design column is recorded");
        assert_eq!(TargetRowRecord::from_bytes(&bytes).unwrap().to_bytes(), bytes);
        // Read back, the rows are the targets without values, their design
        // columns as auxiliary columns, and record the same bytes again.
        let back = TargetRowRecord::from_bytes(&bytes).unwrap().rows().unwrap();
        assert_eq!(back.iter().map(|r| (r.position, r.label, r.measures)).collect::<Vec<_>>(),
            rows.iter().map(|r| (r.position, r.label, r.measures)).collect::<Vec<_>>());
        assert!(back.iter().all(|r| r.cell.is_none()));
        assert_eq!(back[1].aux, vec![("offset".to_string(), 0.25), ("tested".to_string(), 38.0)]);
        assert_eq!(back[2].aux, vec![("offset".to_string(), 1.0)], "a design cell the file wrote NA is absent");
        assert_eq!(TargetRowRecord::of(&back).to_bytes(), bytes);
        let targets = TargetRows { streams: BTreeMap::from([("cases".to_string(), rows)]) };
        assert_eq!(targets.records()["cases"].to_bytes(), bytes);
    }
}
