//! What a simulated observation file carries for one stream: which rows, under
//! which temporal columns, each drawn over which period, and — for a dataset
//! simulated on a fit's own observation design — which rows are holes.
//!
//! The emitter follows the stream's own declaration, so the file it writes is
//! the file the loader reads back. There are two ways a stream's rows are
//! fixed, and they meet in one [`EmitPlan`], one writer and one sampler:
//!
//! - **From the model's declaration** ([`plan_emission`]), for a run with no
//!   data bound. The label is the emit-schedule time; the value is the flow
//!   over whatever period the stream's `covers` assigns to that label — the
//!   same arithmetic the loader applies to a label it reads
//!   (`Covers::period_of`) — and a row whose period does not lie within the run
//!   is not written, because the run never simulated it. A stream declared with
//!   `window_start`/`window_stop` gets contiguous windows closing at the emit
//!   times, written under the declared column names.
//!
//!   One consequence is visible: under `closing_at` with a schedule starting at
//!   `t_start`, the first emit time's period `[t_start − Δ, t_start)` falls
//!   outside the run and is dropped — a row nothing could score, so no
//!   likelihood moves. An accumulating stream whose IR carries no declaration
//!   has no reading to write under and is refused (the compiler never produces
//!   one, E350).
//!
//! - **From a fit's bound data** ([`plan_bound_rows`]), the design-preserving
//!   case. The rows are the ones the loader gave the fit: each
//!   observed label, each row's own period — including per-row
//!   `window_start`/`window_stop` widths the model has no rule to generate —
//!   each `NA` hole (which stays a row carrying its period and no value), and
//!   every design column the stream's likelihood reads (`ObservedRow.design`),
//!   copied verbatim from the bound data. Only the scored column is drawn. A
//!   dataset drawn on this design carries the real data's observation design
//!   (rows, periods, holes, and design values), which is the property the
//!   simulation-based self-consistency test and predictive checks depend on:
//!   simulating on a regular grid would give the synthetic fit more information
//!   than the real fit has.
//!
//! Where no data are bound (`simulate --obs` / `--obs-dir`, the store's `obs/`
//! subtree, `[synthetic]`, and generated quantities over `observations.<stream>`),
//! a stream whose likelihood reads a design column is refused by name
//! ([`refuse_design_columns`]): camdl never generates a design column.
//!
//! [`simulate_dataset`] runs the forward model once and writes the dataset
//! either way.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ir::observation::{ColumnRole, Covers, ObservationModel, TemporalKind};
use sim::compiled_model::CompiledModel;
use score::trace::Coverage;
use sim::inference::{ObsCell, StreamTimes};
use sim::rng::StatefulRng;

/// The temporal column(s) an emitted file carries for a stream — the ones the
/// stream declared in `columns { }`, so the file re-loads under its own model.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TemporalColumns {
    /// One label column, under the stream's `: time` column name.
    Time(String),
    /// A `window_start` / `window_stop` pair, under their declared names.
    Window { start: String, stop: String },
}

/// How an emitted file spells its temporal cells.
///
/// A file bound as a design was published in one of two representations, and
/// the design-preserving writer gives it back in the one it came in as: a
/// stream whose cells were ISO dates is re-emitted as ISO dates
/// through the model's `origin` and `time_unit`, and one whose cells were
/// numbers keeps the numbers. Rows planned from the model's own declaration
/// have no input file to have been written in, and stay numeric.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TemporalFormat {
    /// Internal model time, written as the number it is.
    Numeric,
    /// ISO dates, rendered through the model's calendar anchor.
    Dated { origin: String, time_unit: String },
}

impl TemporalFormat {
    /// One temporal cell, as this format spells it.
    ///
    /// A dated cell must name the same instant it renders from, or the file
    /// would re-load as a different design — so the rendered date is converted
    /// back and compared before it is written. A boundary that is not a whole
    /// day (a `covers` span of half a day, say) has no ISO-date spelling, and
    /// is an error here rather than a cell silently snapped to midnight.
    fn cell(&self, t: f64) -> Result<String, String> {
        match self {
            TemporalFormat::Numeric => Ok(format!("{t}")),
            TemporalFormat::Dated { origin, time_unit } => {
                let date = ir::caltime::internal_to_date(origin, t, time_unit)
                    .map_err(|e| format!(
                        "cannot write t = {t} as a date under origin {origin}: {e:?}"))?;
                let back = ir::caltime::date_to_internal(origin, &date, time_unit)
                    .map_err(|e| format!("{date}: {e:?}"))?;
                if (back - t).abs() > 1e-9 {
                    return Err(format!(
                        "the temporal cell t = {t} falls between calendar days: the nearest \
                         date, {date}, is t = {back} under origin {origin} and time_unit \
                         '{time_unit}'. A dated file cannot state it, so writing one would \
                         re-load as a different design."));
                }
                Ok(date)
            }
        }
    }
}

/// One row the emitter writes: what its temporal column(s) say, what the
/// value is drawn over, whether the row carries a value at all, and any
/// copied design values for a bound design.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EmitRow {
    /// 0-based index of this row among the stream's rows in file order
    /// (`ObservedRow.position` for a bound design; `0..n` for a declared one).
    pub position: usize,
    /// The `: time` column's value — the emit-schedule time, or the bound
    /// row's own label. For a windowed stream this is the window's stop; the
    /// start is in `coverage`.
    pub label: f64,
    /// An instant at `label`, or the flow over `[start, stop)`.
    pub coverage: Coverage,
    /// When the row is scored: the instant it reads, or its period's stop
    /// (`StreamTimes::closes`). The state and the time a likelihood argument
    /// is evaluated at are read here, where the fit scores the row, never at
    /// the label: a `starting_on` row labelled 21 is scored at 28.
    pub at: f64,
    /// `false` for a row the design has as a hole: its period is written and
    /// its value is the loader's `NA` token. Dropping the row instead would
    /// hand the next row a wider window than the fit sees, so a hole is a row.
    /// Every row planned from a declaration is observed — only a bound design
    /// has holes.
    pub observed: bool,
    /// The bound row's design values, by column name; a column whose cell is
    /// `NA` is absent. Empty for a stream with no design column and for a row
    /// of a declared (unbound) design.
    pub design: Vec<(String, f64)>,
}

/// Everything a writer needs to emit one stream's file.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EmitPlan {
    pub columns: TemporalColumns,
    /// How the temporal column(s) are spelled — the representation the bound
    /// file used.
    pub format: TemporalFormat,
    /// The scored column's name: the header the value goes under, and the
    /// column the loader reads the value from. It can differ from the
    /// stream's name.
    pub scored: String,
    /// The design column names the stream's likelihood reads, in order of
    /// first appearance (`aux_refs_in_likelihood`). Empty for a declared
    /// (unbound) design or a stream whose likelihood reads no data column.
    pub design_columns: Vec<String>,
    pub rows: Vec<EmitRow>,
}

impl EmitPlan {
    /// Each row's scoring time and what it covers: what the projection and
    /// the observation sampler read.
    pub fn scored(&self) -> Vec<(f64, Coverage)> {
        self.rows.iter().map(|r| (r.at, r.coverage)).collect()
    }
}

/// Plan the rows for `obs` at the emit-schedule times `emit_times`, within the
/// run `[t_start, t_end]`. `emit_times` are already sorted, on the run's grid,
/// and at most `t_end` (`obs_emit_schedule_times`).
///
/// `override_step` is the `--emit-every` cadence for this stream when the flag
/// names it, in axis units. A uniform `covers` form's span is then
/// re-widened to that cadence: the rows are re-spaced, and a row still covers
/// the whole span back to its neighbour — a daily stream emitted weekly writes
/// weekly totals, not one day in seven. Where the label sits on its window is
/// kept.
pub(crate) fn plan_emission(
    obs: &ObservationModel,
    emit_times: &[f64],
    t_start: f64,
    t_end: f64,
    override_step: Option<f64>,
) -> Result<EmitPlan, String> {
    let columns = temporal_columns(obs)?;
    let scored = obs.scored.clone();
    let eps = crate::OBS_SNAP_EPS;
    let within_run = |start: f64, stop: f64| start >= t_start - eps && stop <= t_end + eps;
    // A label outside the run is a declared emission the run cannot produce
    // (an `at [...]` time before `simulate.from`), which stays the
    // projection's hard error — such a row is kept here so the guard sees it.
    // Only a row whose label the run does reach, but whose period spills past
    // an end of it, is quietly not written.
    let label_in_run = |t: f64| t >= t_start - eps && t <= t_end + eps;

    let covers = emitted_covers(obs, override_step);

    let rows: Vec<EmitRow> = match (obs.projection.temporal_kind(), &covers) {
        // A state read at each instant; a declaration on it does not compile.
        (TemporalKind::Instant, _) => emit_times
            .iter()
            .enumerate()
            .map(|(position, &t)| EmitRow {
                position,
                label: t,
                coverage: Coverage::Instant,
                at: t,
                observed: true,
                design: Vec::new(),
            })
            .collect(),
        // An accumulating stream with no declaration is an IR the compiler
        // cannot have produced (E350); there is no reading to write under.
        (TemporalKind::Interval, None) => return Err(crate::pfilter::missing_covers_error(obs)),
        // A uniform form: the label's period, kept only when the run covers it.
        (TemporalKind::Interval, Some(covers @ (Covers::From { .. } | Covers::Until { .. }))) => {
            let mut rows = Vec::with_capacity(emit_times.len());
            for &t in emit_times {
                let (start, stop) = covers.period_of(t)
                    .expect("a uniform form assigns every label a period");
                // NaN arm explicit: `stop <= start` alone is false for NaN.
                if start.is_nan() || stop.is_nan() || stop <= start {
                    return Err(format!(
                        "observation stream '{}': `covers` gives the row labelled {} the \
                         empty period [{}, {}) — its width must be positive",
                        obs.name, t, start, stop
                    ));
                }
                if !label_in_run(t) || within_run(start, stop) {
                    let position = rows.len();
                    rows.push(EmitRow {
                        position,
                        label: t,
                        coverage: Coverage::Interval { start, stop },
                        at: stop,
                        observed: true,
                        design: Vec::new(),
                    });
                }
            }
            rows
        }
        // Per-row windows: contiguous, closing at each emit time. The first
        // opens at `t_start`; an emit time at `t_start` would be a zero-width
        // window, which is not a period, and is not written.
        (TemporalKind::Interval, Some(Covers::WindowColumns)) => {
            let mut prev = t_start;
            let mut rows = Vec::with_capacity(emit_times.len());
            for &t in emit_times {
                if t > prev + eps || !label_in_run(t) {
                    let position = rows.len();
                    rows.push(EmitRow {
                        position,
                        label: t,
                        coverage: Coverage::Interval { start: prev, stop: t },
                        at: t,
                        observed: true,
                        design: Vec::new(),
                    });
                }
                prev = t;
            }
            rows
        }
    };
    Ok(EmitPlan {
        columns,
        format: TemporalFormat::Numeric,
        scored,
        design_columns: Vec::new(),
        rows,
    })
}

/// A restart (`simulate --init-state`), as the observation emitters need it.
///
/// `model_start` is the model's own `simulate.from`. It has to travel with the
/// origin: the model a restarted cell runs with has its `simulation.t_start`
/// rewritten to the origin (`util::resolve_loaded_run`), so an emitter
/// that read the start off that model would see the restart time and conclude
/// that no period began before it. It is read from the resolved model, after
/// a `from = first_obs` anchor has been substituted
/// (`sim_config::ResolvedCell::resolve`): a raw model load carries no number
/// there until then.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Restart {
    /// The time the restored state sits at; where the restarted run begins.
    pub origin: f64,
    /// Where the model itself starts, before the restart moved the run's start.
    pub model_start: f64,
}

/// The uniform `covers` form a stream's rows are emitted under: the declared
/// one, re-widened to `override_step` when `--emit-every` names the stream.
/// `None` for a stream with no declaration; `WindowColumns` is
/// returned unchanged.
fn emitted_covers(obs: &ObservationModel, override_step: Option<f64>) -> Option<Covers> {
    match (&obs.covers, override_step) {
        (Some(Covers::From { offset, .. }), Some(step)) => Some(Covers::From { offset: *offset, span: step }),
        (Some(Covers::Until { offset, .. }), Some(step)) => Some(Covers::Until { offset: *offset, span: step }),
        (c, _) => c.clone(),
    }
}

/// Refuse a restart (`simulate --init-state`) that begins inside one of
/// `obs`'s reporting periods (`docs/engineering/forecasting.md` §1.6).
///
/// A saved state holds compartment counts and nothing else: not what a stream
/// has counted since its current period began. The row for a period under way
/// at `origin` therefore cannot be written from it. Without this check a
/// uniform `covers` stream would drop that row without a word
/// ([`plan_emission`] keeps a row only when the run covers its whole period),
/// and a `window_start`/`window_stop` stream would write a short first window
/// from the restart to the next emit time.
///
/// The periods examined are the ones a run from `model_start` (the model's
/// `simulate.from`) to `t_end` writes: for a uniform form, each schedule
/// label's period that lies within that run; for window columns, the
/// contiguous windows from `model_start` through the emit times. They include
/// periods labelled before `origin` (a `starting_on` week is labelled with its
/// first day). A period the unrestarted run does not write is not examined:
/// an `ending_on` week labelled at `model_start` begins before the model does,
/// no run writes it, and a restart at `model_start` loses nothing.
///
/// `schedule` is the stream's effective emit schedule, after `--emit-every`,
/// and `override_step` that flag's cadence for this stream, as
/// [`plan_emission`] takes it.
pub(crate) fn refuse_period_under_way(
    obs: &ObservationModel,
    schedule: &ir::observation::ObservationSchedule,
    override_step: Option<f64>,
    restart: Restart,
    t_end: f64,
) -> Result<(), String> {
    let Restart { origin, model_start } = restart;
    // Every comparison below is false against a start that is not a number,
    // which would pass every restart. A start that was never resolved is a
    // defect in the caller; refuse here so it cannot become a missing row.
    if !model_start.is_finite() || !origin.is_finite() {
        return Err(format!(
            "internal error: cannot place observation stream '{}''s reporting periods for an \
             --init-state restart: the model's start is {model_start} and the restart time is \
             {origin}. Please report this; no observations were written.",
            obs.name
        ));
    }
    let eps = crate::OBS_SNAP_EPS;
    let all = crate::obs_schedule_times(schedule, None, t_end);
    let written = |start: f64, stop: f64| start >= model_start - eps && stop <= t_end + eps;
    let straddles = |start: f64, stop: f64| start < origin - eps && stop > origin + eps;
    let under_way: Option<(f64, f64)> =
        match (obs.projection.temporal_kind(), &emitted_covers(obs, override_step)) {
            // A state read at an instant has no period to be inside.
            (TemporalKind::Instant, _) => None,
            // Refused where the rows are planned (`missing_covers_error`).
            (TemporalKind::Interval, None) => None,
            (TemporalKind::Interval, Some(covers @ (Covers::From { .. } | Covers::Until { .. }))) => all
                .iter()
                .filter_map(|&t| covers.period_of(t))
                .find(|&(start, stop)| written(start, stop) && straddles(start, stop)),
            // Contiguous windows closing at each emit time, the first opening
            // at the model's start (as `plan_emission` opens it).
            (TemporalKind::Interval, Some(Covers::WindowColumns)) => {
                let mut prev = model_start;
                let mut found = None;
                for &t in all.iter().filter(|&&t| t > model_start + eps) {
                    if straddles(prev, t) {
                        found = Some((prev, t));
                        break;
                    }
                    prev = t;
                }
                found
            }
        };
    let Some((start, stop)) = under_way else { return Ok(()) };
    Err(format!(
        "--init-state restarts at t = {origin}, inside a reporting period of observation \
         stream '{name}': the period [{start}, {stop}) began before the restart. The saved \
         state holds compartment counts only, not what '{name}' had counted since \
         t = {start}, so this period's row cannot be written from it; it would be missing, \
         or a partial count.\n  \
         Fix: forecast from the fit with `camdl predict <fit> \
         --horizon <duration>`, which predicts the period under way from the filter's own \
         running count; or restart from a state saved where no emitted stream is \
         inside a period (for '{name}', t = {start} or t = {stop}); or run without \
         observation output (`-o` writes the trajectories alone).",
        name = obs.name,
    ))
}

/// Plan the rows a stream's **bound data** occupies: the design-preserving
/// plan.
///
/// `times` is the loader's own [`StreamTimes`] for the stream, `bound_rows`
/// the loaded [`ObservedRow`]s (carrying each row's file position, label, and
/// copied design values), and `cells` the loaded values (`None` for an `NA`
/// hole). All three are parallel, as `resolve_and_load_obs_streams` builds
/// them.
///
/// `format` is how the bound file spelled its temporal cells, so the emitted
/// one spells them the same way.
///
/// Nothing here is re-derived: the periods are the ones the fit will score
/// over, per-row window widths included, a hole stays a row so the file
/// reloads with the same holes it was drawn on, and every design column cell
/// is carried verbatim from the bound row.
pub(crate) fn plan_bound_rows(
    obs: &ObservationModel,
    times: &StreamTimes,
    bound_rows: &[crate::fit::observed_rows::ObservedRow],
    cells: &[Option<ObsCell>],
    format: TemporalFormat,
) -> Result<EmitPlan, String> {
    let columns = temporal_columns(obs)?;
    if times.len() != bound_rows.len() || times.len() != cells.len() {
        return Err(format!(
            "observation stream '{}': the loader bound {} period(s), {} row(s) and \
             {} cell(s) — they must be one per row",
            obs.name, times.len(), bound_rows.len(), cells.len()
        ));
    }
    if times.temporal_kind() != obs.projection.temporal_kind() {
        return Err(format!(
            "observation stream '{}': the bound rows read {:?} but the stream's \
             projection reads {:?}",
            obs.name, times.temporal_kind(), obs.projection.temporal_kind()
        ));
    }
    let design_columns = sim::inference::multi_stream_obs::aux_refs_in_likelihood(&obs.likelihood);
    let closes = times.closes();
    let rows = (0..times.len())
        .map(|k| EmitRow {
            position: bound_rows[k].position,
            label: bound_rows[k].label,
            coverage: times.coverage(k),
            at: closes[k],
            // Whether the row's value is one the fit assimilated: a
            // held-out cell is written as the hole it is to the filter.
            observed: match cells[k] {
                Some(ObsCell::Scalar(_)) => true,
                Some(ObsCell::HeldOut(_)) | None => false,
            },
            design: bound_rows[k].design.clone(),
        })
        .collect();
    Ok(EmitPlan { columns, format, scored: obs.scored.clone(), design_columns, rows })
}

/// One stream's rows in a dataset about to be written, and the identities the
/// writer and the fit config need: the file's stem is the stream's **name**,
/// and the key it binds to in `[data.observations]` is the stream's **source**.
#[derive(Debug, Clone)]
pub(crate) struct StreamPlan {
    pub name: String,
    pub source: String,
    pub plan: EmitPlan,
    /// SHA-256 hex digest of the bound data file when built from bound data
    /// (`design_from_bound_streams`), recorded in `design.json`. `None` for a
    /// declared (unbound) design or projection-only plans.
    pub bound_file_sha256: Option<String>,
}

/// SHA-256 hex digest of a bound data file for `design.json`.
#[expect(clippy::disallowed_methods, reason = "hashes a bound observation data file for `simulate --design-from`'s `design.json` provenance sidecar; `--design-from` stores no result")]
fn hash_bound_file(path: &str) -> Result<String, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("cannot read bound data file '{path}': {e}"))?;
    Ok(crate::hashing::sha256_hex(&bytes))
}

/// The design a fit's bound data fixes: per stream, the rows the loader gives
/// the fit, under the temporal representation that fit's own files used, with
/// every design column value copied from the bound rows and each bound file's
/// SHA-256 recorded for `design.json`.
///
/// The streams are checked first ([`check_bound_streams_round_trip`]), so
/// `--design-from` refuses stratified streams or shared sources before it
/// spends a forward simulation.
pub(crate) fn design_from_bound_streams(
    streams: &[crate::fit::runner::ObsStream],
    files: &indexmap::IndexMap<String, String>,
    time_opts: &crate::caltime_load::TimeOpts<'_>,
) -> Result<Vec<StreamPlan>, String> {
    let irs: Vec<&ObservationModel> = streams.iter().map(|s| &s.obs_model_ir).collect();
    check_bound_streams_round_trip(&irs)?;
    let mut plans = plans_for_bound_streams(streams, files, time_opts)?;
    let mut cache: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for sp in &mut plans {
        if let Some(path) = files.get(&sp.source) {
            let digest = match cache.get(path) {
                Some(d) => d.clone(),
                None => {
                    let d = hash_bound_file(path)?;
                    cache.insert(path.clone(), d.clone());
                    d
                }
            };
            sp.bound_file_sha256 = Some(digest);
        }
    }
    Ok(plans)
}

/// The per-stream row plans of a bound design, without the round-trip checks.
/// [`design_from_bound_streams`] adds those checks for a dataset that is meant
/// to be read back; [`write_projected_dataset`] writes projections, which are
/// never bound back as data, so the refusals (a long-form stream, a shared
/// source) do not apply to it.
pub(crate) fn plans_for_bound_streams(
    streams: &[crate::fit::runner::ObsStream],
    files: &indexmap::IndexMap<String, String>,
    time_opts: &crate::caltime_load::TimeOpts<'_>,
) -> Result<Vec<StreamPlan>, String> {
    streams.iter()
        .map(|s| {
            let obs = &s.obs_model_ir;
            let format = bound_temporal_format(obs, &s.rows, files, time_opts);
            Ok(StreamPlan {
                name: obs.name.clone(),
                source: obs.source.clone(),
                plan: plan_bound_rows(obs, &s.times, &s.rows, &s.cells, format)?,
                bound_file_sha256: None,
            })
        })
        .collect()
}

/// How the file bound to `obs` spelled its temporal cells, read off the rows
/// it loaded ([`crate::fit::observed_rows::rows_were_dated`]), so the
/// boundaries are written back in the representation the modeller published
/// them in. Dated only when the file's cells were dates *and* the
/// model carries the `origin` that renders them — without an anchor there is
/// no date to write, and the loader could not have read one either.
fn bound_temporal_format(
    obs: &ObservationModel,
    rows: &[crate::fit::observed_rows::ObservedRow],
    files: &indexmap::IndexMap<String, String>,
    time_opts: &crate::caltime_load::TimeOpts<'_>,
) -> TemporalFormat {
    let (Some(_), Some(origin)) = (files.get(&obs.source), time_opts.origin) else {
        return TemporalFormat::Numeric;
    };
    match crate::fit::observed_rows::rows_were_dated(rows) {
        true => TemporalFormat::Dated {
            origin: origin.to_string(),
            time_unit: time_opts.time_unit.to_string(),
        },
        false => TemporalFormat::Numeric,
    }
}

/// Refuse, by name, a bound stream this writer cannot produce the loader's own
/// file for. Every simulated dataset is meant to be read back — that round trip
/// is what makes a recovery study a test of the model rather than of a
/// transcription — so a shape that would not re-load is a stop, not an output.
///
/// Two refusals (design columns are allowed on a bound design because the bound
/// rows supply them):
///
/// - a stratified (long-form) stream. Its family's leaves share one `source`
///   and one long-form file with `: dim` columns; one file per leaf, with no
///   dim column, is a shape the loader would not route.
/// - two streams sharing one `source`. The loader binds one file per source, so
///   two files under one key cannot both be bound — one stream's data would go
///   unread.
fn check_bound_streams_round_trip(streams: &[&ObservationModel]) -> Result<(), String> {
    check_round_trip_inner(streams, false)
}

fn check_declared_streams_round_trip(streams: &[&ObservationModel]) -> Result<(), String> {
    check_round_trip_inner(streams, true)
}

fn check_round_trip_inner(
    streams: &[&ObservationModel],
    refuse_design: bool,
) -> Result<(), String> {
    for obs in streams {
        if refuse_design {
            refuse_design_columns(obs)?;
        }
        if crate::pfilter::is_long_form_stream(obs) {
            return Err(format!(
                "observation stream '{}' is stratified: it declares `: dim` column(s), so \
                 its family shares one long-form file per `source` and the loader routes \
                 each row to a stratum leaf by name. This writer emits one file per \
                 stream, which that loader would not read back, so the stream is refused \
                 rather than written in a shape that does not re-load.",
                obs.name,
            ));
        }
    }
    for (i, a) in streams.iter().enumerate() {
        if let Some(b) = streams[..i].iter().find(|b| b.source == a.source) {
            return Err(format!(
                "observation streams '{}' and '{}' both read the source '{}', which the \
                 loader binds to ONE file — so the two files this would write cannot both \
                 be bound, and one stream's data would go unread. Give each stream its own \
                 `from` label, or fit them from a file you supply.",
                b.name, a.name, a.source,
            ));
        }
    }
    Ok(())
}

/// Refuse, by name, a stream whose likelihood reads a design column when no
/// data file is bound (`simulate --obs` / `--obs-dir`, the store's per-leaf
/// `obs/` subtree, `[synthetic]` in a fit config, and generated quantities over
/// `observations.<stream>`).
///
/// Every unbound observation writer calls this before it simulates, so the
/// refusal reads the same wherever it fires: camdl does not generate a design
/// column.
pub(crate) fn refuse_design_columns(obs: &ObservationModel) -> Result<(), String> {
    let aux = sim::inference::multi_stream_obs::aux_refs_in_likelihood(&obs.likelihood);
    if aux.is_empty() {
        return Ok(());
    }
    let cols = aux.iter().map(|c| format!("`{c}`")).collect::<Vec<_>>().join(", ");
    let (noun, pronoun) = if aux.len() == 1 {
        ("data column", "the column")
    } else {
        ("data columns", "the columns")
    };
    Err(format!(
        "observation stream '{}': its likelihood reads the {noun} {cols}, \
         which the model has no term to generate.\n  \
         Fix: pass `--design-from <fit.toml>` to simulate on the rows of a bound data \
         file, which supplies {pronoun}.",
        obs.name,
    ))
}

/// Position of a dataset inside a multi-draw batch (`--draws`), so a failure on
/// draw `k` can name the draw and report which earlier `ds_NN` directories were
/// written. `None` for a single-point dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DrawContext {
    /// 1-based draw index (`1..=total`).
    pub draw: usize,
}

/// Where a simulated dataset's rows come from.
pub(crate) enum ObservationDesign<'a> {
    /// The rows a fit's bound data occupies, from [`design_from_bound_streams`]
    /// — every observed label, each row's own period, every `NA` hole, and
    /// every copied design column value, exactly as the loader bound them.
    Bound(&'a [StreamPlan]),
    /// The rows the model's own `emit_schedule` declares — the design for a run
    /// with no data bound. Planned after the run, because the first window
    /// opens at the run's start. `emit` is the `--emit-every` override.
    Declared { emit: Option<&'a crate::emit_every::EmitEvery> },
}

/// One stream's generated file.
#[derive(Debug, Clone)]
pub(crate) struct StreamFile {
    /// The `source` this file binds to in `[data.observations]` — the key a
    /// fit config uses to bind it back.
    pub source: String,
    /// The file, named after the stream.
    pub path: PathBuf,
}

/// Format the error when an observed row has an undefined observation kernel.
/// Names the draw (when part of a multi-draw batch), stream, 1-based row
/// position and period, design values, projected value (with denominator flow
/// for a `FlowRatio`), and which `ds_NN` directories were written vs skipped.
#[allow(clippy::too_many_arguments)]
fn format_undefined_draw_error(
    draw_ctx: Option<DrawContext>,
    obs: &ObservationModel,
    plan: &EmitPlan,
    row: &EmitRow,
    proj: f64,
    undef: &sim::inference::obs_model::SampleUndefined,
    traj: &sim::Trajectory,
    model: &ir::Model,
) -> String {
    let draw_prefix = match draw_ctx {
        Some(ctx) => {
            let ds = crate::fit::config_v2::format_dataset_dir(ctx.draw);
            format!("draw {} ({ds}), ", ctx.draw)
        }
        None => String::new(),
    };
    let cell_str = |t: f64| plan.format.cell(t).unwrap_or_else(|_| format_design_value(t));
    let period = match row.coverage {
        Coverage::Interval { start, stop } => format!("[{}, {})", cell_str(start), cell_str(stop)),
        Coverage::Instant | Coverage::Unrecorded => format!("at {}", cell_str(row.label)),
    };
    let design_desc = if plan.design_columns.is_empty() {
        String::new()
    } else {
        let parts: Vec<String> = plan.design_columns.iter().map(|col| {
            match row.design.iter().find(|(k, _)| k == col) {
                Some((_, v)) => format!("{col} = {}", format_design_value(*v)),
                None => format!("{col} = NA"),
            }
        }).collect();
        format!(" and the row has {}", parts.join(", "))
    };
    let reason = match (&obs.projection, proj.is_nan()) {
        (ir::observation::Projection::FlowRatio { denominator, .. }, true) => {
            let indices = crate::flow_indices_of(model, denominator);
            let den_str = crate::incidence_over_rows(
                traj, &obs.name, &indices, &[(row.at, row.coverage)],
            )
            .ok()
            .and_then(|v| v.first().copied())
            .map(format_design_value)
            .unwrap_or_else(|| "0".to_string());
            format!("the projected share is undefined (denominator flow {den_str})")
        }
        (ir::observation::Projection::FlowBindings { .. }, _) => {
            format!("the observation kernel is undefined ({undef})")
        }
        (_, true) => format!("the projected value is undefined (NaN; {undef})"),
        _ => format!("{undef} (projected = {proj})"),
    };
    let batch_note = match draw_ctx {
        Some(ctx) => {
            let ds = crate::fit::config_v2::format_dataset_dir(ctx.draw);
            if ctx.draw == 1 {
                format!(" {ds} was not written.")
            } else if ctx.draw == 2 {
                let first = crate::fit::config_v2::format_dataset_dir(1);
                format!(" {first} was written; {ds} was not.")
            } else {
                let first = crate::fit::config_v2::format_dataset_dir(1);
                let prev = crate::fit::config_v2::format_dataset_dir(ctx.draw - 1);
                format!(" {first} to {prev} were written; {ds} was not.")
            }
        }
        None => String::new(),
    };
    format!(
        "{draw_prefix}stream '{}', row {} {period}: {reason}{design_desc}.\n  \
         The fit's likelihood is undefined at this point too.{batch_note}",
        obs.name,
        row.position + 1,
    )
}

#[derive(serde::Serialize)]
struct DesignManifest {
    schema: &'static str,
    conditioning: &'static str,
    streams: indexmap::IndexMap<String, StreamDesignManifest>,
}

#[derive(serde::Serialize)]
struct StreamDesignManifest {
    bound_file_sha256: String,
    copied: Vec<String>,
    drawn: Vec<String>,
    rows: DesignRowCounts,
}

#[derive(serde::Serialize)]
struct DesignRowCounts {
    observed: usize,
    holes: usize,
}

fn write_design_manifest(out_dir: &Path, plans: &[StreamPlan]) -> Result<(), String> {
    let mut streams = indexmap::IndexMap::with_capacity(plans.len());
    for sp in plans {
        let mut copied: Vec<String> = match &sp.plan.columns {
            TemporalColumns::Time(t) => vec![t.clone()],
            TemporalColumns::Window { start, stop } => vec![start.clone(), stop.clone()],
        };
        copied.extend(sp.plan.design_columns.iter().cloned());
        let observed = sp.plan.rows.iter().filter(|r| r.observed).count();
        let holes = sp.plan.rows.len() - observed;
        streams.insert(
            sp.name.clone(),
            StreamDesignManifest {
                bound_file_sha256: sp.bound_file_sha256.clone().unwrap_or_default(),
                copied,
                drawn: vec![sp.plan.scored.clone()],
                rows: DesignRowCounts { observed, holes },
            },
        );
    }
    let manifest = DesignManifest {
        schema: "camdl.simulated_design/v1",
        conditioning: "fixed_design",
        streams,
    };
    let mut json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("cannot serialize design.json: {e}"))?;
    json.push('\n');
    let path = out_dir.join("design.json");
    std::fs::write(&path, json)
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Simulate one dataset and write it as the files the loader reads: one per
/// stream, under the stream's declared column names, into `out_dir`.
///
/// The forward run is `run` — the same [`crate::util::SimRun`] `simulate`
/// builds, so the parameter, scenario, backend and seed precedence is the one
/// path. Observation noise is drawn from `run.seed ^ SEED_MIX_OBS`, the
/// decorrelation constant every emitter shares, so the same nominal seed
/// produces the same observation bytes whichever verb asked for them.
///
/// Every stream is projected and sampled before `out_dir` or any file is
/// created: a projection or undefined observation kernel that fails leaves no
/// partial dataset behind. For a bound design (`--design-from`), `design.json`
/// is written beside the stream files.
pub(crate) fn simulate_dataset(
    run: &crate::util::SimRun,
    design: ObservationDesign<'_>,
    out_dir: &Path,
    draw_ctx: Option<DrawContext>,
) -> Result<Vec<StreamFile>, String> {
    let (traj, model) = crate::util::run_simulation(run)?;
    if model.observations.is_empty() {
        return Err("model has no `observations { }` block — a simulated dataset \
             requires at least one observation stream in the .camdl file".to_string());
    }

    let is_bound = matches!(design, ObservationDesign::Bound(_));
    let plans: Vec<StreamPlan> = match design {
        ObservationDesign::Bound(plans) => plans.to_vec(),
        ObservationDesign::Declared { emit } => {
            // Refuse an override that names no stream, names a fit-only
            // stream, or targets an `at [...]` list — before any data is
            // written, so a mis-typed label never yields a silently unchanged
            // dataset.
            if let Some(e) = emit {
                e.validate(&model.observations)?;
            }
            // An unbound declared design has no file to copy design columns
            // from: check every stream in declaration order for design columns
            // or stratification, then for shared sources.
            check_declared_streams_round_trip(&model.observations.iter().collect::<Vec<_>>())?;
            let run_start = crate::run_start_of(&traj, &model);
            model.observations.iter()
                .map(|obs| {
                    let times = crate::obs_emit_schedule_times(
                        obs, None, model.simulation.t_end, emit)?;
                    let plan = plan_emission(
                        obs, &times, run_start, model.simulation.t_end,
                        emit.and_then(|e| e.resolve_for(&obs.source)),
                    )?;
                    Ok(StreamPlan {
                        name: obs.name.clone(),
                        source: obs.source.clone(),
                        plan,
                        bound_file_sha256: None,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?
        }
    };

    // The stream's declaration as this run resolved it (a scenario can change
    // the model the trajectory came from), matched to the plan by name.
    let declaration = |name: &str| -> Result<&ObservationModel, String> {
        model.observations.iter().find(|o| o.name == name).ok_or_else(|| format!(
            "the observation design names stream '{name}', which the model this run \
             simulated does not declare"))
    };

    // Project every stream before sampling or creating any file.
    let mut projected: Vec<crate::ProjectedStreamRows> = Vec::with_capacity(plans.len());
    for sp in &plans {
        let obs = declaration(&sp.name)?;
        projected.push(crate::project_stream_rows(&traj, obs, &model, &sp.plan.scored(), run.eval)?);
    }

    let compiled = Arc::new(
        CompiledModel::new(model.clone()).map_err(|e| format!("compile error: {:?}", e))?
            .with_eval_settings(run.eval),
    );
    let params = compiled.default_params.clone();
    // One observation RNG, consumed in declaration order across streams — the
    // order every other emitter uses, so a shared seed means shared bytes.
    let mut obs_rng = StatefulRng::new(run.seed ^ crate::util::SEED_MIX_OBS);

    // Sample every stream and render its bytes in memory BEFORE creating
    // `out_dir`, so an undefined draw on any stream leaves no partial directory
    // on disk.
    let mut rendered: Vec<(String, PathBuf, Vec<u8>)> = Vec::with_capacity(plans.len());
    for (sp, proj_rows) in plans.iter().zip(projected) {
        let obs = declaration(&sp.name)?;
        let sampler = sim::inference::obs_model::compile_obs_try_sample_pf(
            obs, compiled.clone(), &params,
        ).map_err(|e| e.to_string())?;
        let mut values: Vec<f64> = Vec::with_capacity(sp.plan.rows.len());
        for (ti, row) in sp.plan.rows.iter().enumerate() {
            if !row.observed {
                values.push(f64::NAN);
                continue;
            }
            let snap = crate::snap_at(&traj, row.at);
            let proj_val = proj_rows.projected_at(ti);
            let obs_flows = proj_rows.obs_flows_at(ti);
            let draw = sampler(
                proj_val, obs_flows, row.at, &snap.int_state.counts, &row.design, &mut obs_rng,
            ).map_err(|undef| {
                format_undefined_draw_error(
                    draw_ctx, obs, &sp.plan, row, proj_val, &undef, &traj, &model,
                )
            })?;
            values.push(draw);
        }
        let path = out_dir.join(format!("{}.tsv", sp.name));
        let bytes = stream_columns_bytes(
            &path, &sp.plan, &sp.plan.scored, &values, RowValues::Observed,
        )?;
        rendered.push((sp.source.clone(), path, bytes));
    }

    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("cannot create {}: {}", out_dir.display(), e))?;

    let mut written = Vec::with_capacity(rendered.len());
    for (source, path, bytes) in rendered {
        std::fs::write(&path, bytes)
            .map_err(|e| format!("cannot write {}: {}", path.display(), e))?;
        written.push(StreamFile { source, path });
    }
    if is_bound {
        write_design_manifest(out_dir, &plans)?;
    }
    Ok(written)
}

/// Write each stream's projected value on `plans`, one file per stream, into
/// `out_dir`: the stream's temporal column(s) and a `projected` column. The
/// projection is the stream's `projected = …` expression over each row's
/// period, the value the likelihood scores before any of its own arguments
/// transform it, computed by the same [`crate::project_coverages`] that
/// [`simulate_dataset`] draws from. No observation noise, no RNG, and no data
/// column is read, so the run is deterministic in `run`'s parameters.
pub(crate) fn write_projected_dataset(
    run: &crate::util::SimRun,
    plans: &[StreamPlan],
    out_dir: &Path,
) -> Result<Vec<PathBuf>, String> {
    let (traj, model) = crate::util::run_simulation(run)?;
    if model.observations.is_empty() {
        return Err("model has no `observations { }` block, so there is no \
             projection to write".to_string());
    }
    // Project every stream before creating any file, as [`simulate_dataset`]
    // does: no partial output beside a failure.
    let mut projected: Vec<crate::ProjectedStreamRows> = Vec::with_capacity(plans.len());
    for sp in plans {
        let obs = model.observations.iter().find(|o| o.name == sp.name).ok_or_else(|| format!(
            "the observation design names stream '{}', which the model this run \
             simulated does not declare", sp.name))?;
        projected.push(crate::project_stream_rows(&traj, obs, &model, &sp.plan.scored(), run.eval)?);
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("cannot create {}: {}", out_dir.display(), e))?;
    let mut written = Vec::with_capacity(plans.len());
    for (sp, proj_rows) in plans.iter().zip(projected) {
        let path = out_dir.join(format!("{}.tsv", sp.name));
        if let Some(values) = proj_rows.projected {
            write_stream_columns(&path, &sp.plan, "projected", &values, RowValues::Projected)?;
        } else if let Some((col_names, per_row)) = proj_rows.flow_bindings {
            write_flow_binding_columns(&path, &sp.plan, &col_names, &per_row)?;
        }
        written.push(path);
    }
    Ok(written)
}

/// Write temporal column(s) plus one column per declared stream-local flow
/// binding (`FlowBindings { projected: None }`, D2(a)) at full `f64` precision.
fn write_flow_binding_columns(
    path: &Path,
    plan: &EmitPlan,
    col_names: &[String],
    per_row: &[Vec<f64>],
) -> Result<(), String> {
    use std::io::Write;
    if per_row.len() != plan.rows.len() {
        return Err(format!(
            "{}: {} planned row(s) but {} value row(s)",
            path.display(), plan.rows.len(), per_row.len()
        ));
    }
    let mut out: Vec<u8> = Vec::new();
    let io = |e: std::io::Error| format!("{}: {}", path.display(), e);
    match &plan.columns {
        TemporalColumns::Time(t) => write!(out, "{t}").map_err(io)?,
        TemporalColumns::Window { start, stop } => write!(out, "{start}\t{stop}").map_err(io)?,
    }
    for name in col_names {
        write!(out, "\t{name}").map_err(io)?;
    }
    writeln!(out).map_err(io)?;
    for (row, vals) in plan.rows.iter().zip(per_row) {
        let cell = |t: f64| plan.format.cell(t).map_err(|e| format!("{}: {e}", path.display()));
        match (&plan.columns, row.coverage) {
            (TemporalColumns::Window { .. }, Coverage::Interval { start, stop }) => {
                write!(out, "{}\t{}", cell(start)?, cell(stop)?).map_err(io)?
            }
            _ => write!(out, "{}", cell(row.label)?).map_err(io)?,
        }
        for &v in vals {
            write!(out, "\t{v}").map_err(io)?;
        }
        writeln!(out).map_err(io)?;
    }
    std::fs::write(path, out).map_err(|e| format!("cannot write {}: {}", path.display(), e))
}

/// How [`write_stream_columns`] writes a row's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowValues {
    /// A drawn observation: [`format_obs_value`], `NA` on a row the plan marks
    /// unobserved, and any design columns copied from each row's `design` (with
    /// `NA` when a column's cell is absent).
    Observed,
    /// A projection: the value on every row (a hole in the data still has a
    /// projection) at full round-trip precision, because a projection is read
    /// as a number, often differenced, never as a count. Design columns are not
    /// written: a projection file carries only the temporal column(s) and
    /// `projected`.
    Projected,
}

/// Write one stream's file with the scored column's header and value format
/// chosen by the caller.
pub(crate) fn write_stream_columns(
    path: &Path,
    plan: &EmitPlan,
    scored: &str,
    values: &[f64],
    mode: RowValues,
) -> Result<(), String> {
    let bytes = stream_columns_bytes(path, plan, scored, values, mode)?;
    std::fs::write(path, bytes).map_err(|e| format!("cannot write {}: {}", path.display(), e))
}

/// The bytes [`write_stream_columns`] writes, without writing them: the file
/// a simulation cell stores for one stream. `path` names the file in errors.
pub(crate) fn stream_columns_bytes(
    path: &Path,
    plan: &EmitPlan,
    scored: &str,
    values: &[f64],
    mode: RowValues,
) -> Result<Vec<u8>, String> {
    use std::io::Write;
    if values.len() != plan.rows.len() {
        return Err(format!(
            "{}: {} planned row(s) but {} value(s)",
            path.display(), plan.rows.len(), values.len()
        ));
    }
    let write_design = mode == RowValues::Observed && !plan.design_columns.is_empty();
    let mut out: Vec<u8> = Vec::new();
    let io = |e: std::io::Error| format!("{}: {}", path.display(), e);
    match &plan.columns {
        TemporalColumns::Time(t) => write!(out, "{t}\t{scored}").map_err(io)?,
        TemporalColumns::Window { start, stop } => {
            write!(out, "{start}\t{stop}\t{scored}").map_err(io)?
        }
    }
    if write_design {
        for name in &plan.design_columns {
            write!(out, "\t{name}").map_err(io)?;
        }
    }
    writeln!(out).map_err(io)?;
    for (row, &value) in plan.rows.iter().zip(values) {
        let cell = |t: f64| plan.format.cell(t)
            .map_err(|e| format!("{}: {e}", path.display()));
        match (&plan.columns, row.coverage) {
            (TemporalColumns::Window { .. }, Coverage::Interval { start, stop }) => {
                write!(out, "{}\t{}", cell(start)?, cell(stop)?).map_err(io)?
            }
            _ => write!(out, "{}", cell(row.label)?).map_err(io)?,
        }
        match (mode, row.observed) {
            (RowValues::Observed, true) => write!(out, "\t{}", format_obs_value(value)).map_err(io)?,
            (RowValues::Observed, false) => write!(out, "\tNA").map_err(io)?,
            (RowValues::Projected, _) => write!(out, "\t{value}").map_err(io)?,
        }
        if write_design {
            for col in &plan.design_columns {
                match row.design.iter().find(|(k, _)| k == col) {
                    Some((_, v)) => write!(out, "\t{}", format_design_value(*v)).map_err(io)?,
                    None => write!(out, "\tNA").map_err(io)?,
                }
            }
        }
        writeln!(out).map_err(io)?;
    }
    Ok(out)
}

/// A copied design value as the file spells it: an integral value as an integer
/// (normalizing `-0.0` to `0`), and any non-integer value at full round-trip
/// `f64` precision so continuous offsets are preserved verbatim.
pub(crate) fn format_design_value(v: f64) -> String {
    if v == v.round() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// A drawn observation as the file spells it: an integral value as an integer,
/// so a count file looks like a count file, and anything else at six decimals.
pub(crate) fn format_obs_value(v: f64) -> String {
    if v == v.round() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{:.6}", v)
    }
}

/// The `(column header, level)` cells a long-form row carries for one stratum
/// leaf: each declared `: dim` column, filled from this leaf's own `stratum`.
/// Empty for an unstratified stream.
///
/// A stratified family shares one `source` and one long-format file, and the
/// loader routes each row to its leaf by these values — so a file written
/// without them cannot be read back at all, whatever else it carries.
pub(crate) fn dim_cells(obs: &ObservationModel) -> Result<Vec<(String, String)>, String> {
    obs.columns.iter()
        .filter_map(|c| match &c.role {
            ColumnRole::Dim(d) => Some((c.name.clone(), d.clone())),
            _ => None,
        })
        .map(|(header, dim)| {
            obs.stratum.iter()
                .find(|k| k.dim == dim)
                .map(|k| (header, k.level.clone()))
                .ok_or_else(|| format!(
                    "observation stream '{}' declares a `: dim` column for dimension \
                     '{dim}' but its own stratum names no level of it, so no long-form \
                     row could say which leaf it belongs to.",
                    obs.name))
        })
        .collect()
}

/// The stream's declared temporal columns: exactly one of a `: time` column or
/// a window pair (the compiler enforces this; the error here guards a malformed
/// IR).
fn temporal_columns(obs: &ObservationModel) -> Result<TemporalColumns, String> {
    let start = crate::pfilter::column_with_role(obs, &ColumnRole::WindowStart);
    let stop = crate::pfilter::column_with_role(obs, &ColumnRole::WindowStop);
    match (start, stop) {
        (Some(start), Some(stop)) => Ok(TemporalColumns::Window {
            start: start.to_string(),
            stop: stop.to_string(),
        }),
        _ => crate::pfilter::obs_time_column(obs).map(|c| TemporalColumns::Time(c.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each planned row's label and what it covers: what the planner assigns.
    fn labelled(plan: &EmitPlan) -> Vec<(f64, Coverage)> {
        plan.rows.iter().map(|r| (r.label, r.coverage)).collect()
    }
    use ir::observation::{Likelihood, ObsColumn, ObservationSchedule, PoissonLikelihood, Projection};

    fn stream(projection: Projection, covers: Option<Covers>, columns: Vec<ObsColumn>) -> ObservationModel {
        ObservationModel {
            name: "cases".into(),
            source: "cases".into(),
            columns,
            scored: "n_cases".into(),
            emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
            stratum: vec![],
            covers,
            projection,
            projection_state_grad: Default::default(),
            projection_flow_grad: Default::default(),
            likelihood: Likelihood::Poisson(PoissonLikelihood {
                rate: ir::Diffable::new(ir::expr::Expr::Projected(ir::expr::ProjectedExpr { projected: () })),
            }),
        }
    }

    fn time_cols() -> Vec<ObsColumn> {
        vec![
            ObsColumn { name: "day".into(), role: ColumnRole::Time },
            ObsColumn { name: "n_cases".into(), role: ColumnRole::Value(ir::parameter::ParamKind::Count) },
        ]
    }

    fn iv(start: f64, stop: f64) -> Coverage {
        Coverage::Interval { start, stop }
    }

    fn incidence() -> Projection {
        Projection::CumulativeFlow("infection".into())
    }

    /// An accumulating stream whose IR says nothing about what its rows cover
    /// has no reading to write under: there is no default period, so the plan
    /// refuses rather than emit rows under a convention the model never stated.
    #[test]
    fn an_interval_stream_with_no_declaration_is_refused() {
        let s = stream(incidence(), None, time_cols());
        let e = plan_emission(&s, &[0.0, 7.0, 14.0], 0.0, 14.0, None).unwrap_err();
        assert!(e.contains("cases") && e.contains("E350"), "names the stream and the rule: {e}");
    }

    #[test]
    fn closing_at_drops_the_leading_row_whose_period_precedes_the_run() {
        // closing_at(day, 7): [t−7, t). The emit time 0 would cover [−7, 0),
        // which the run never simulated; 7 and 14 cover [0,7) and [7,14).
        let s = stream(incidence(), Some(Covers::Until { offset: 0.0, span: 7.0 }), time_cols());
        let plan = plan_emission(&s, &[0.0, 7.0, 14.0], 0.0, 14.0, None).unwrap();
        assert_eq!(plan.columns, TemporalColumns::Time("day".into()));
        assert_eq!(plan.scored, "n_cases", "the value goes under the SCORED column, not the stream name");
        assert_eq!(labelled(&plan), vec![(7.0, iv(0.0, 7.0)), (14.0, iv(7.0, 14.0))]);
    }

    #[test]
    fn day_drops_the_trailing_row_whose_period_runs_past_the_horizon() {
        // day(t): [t, t+1). Labels 3 and 4 fit inside a run ending at 5; the
        // label 5 would cover [5, 6), past the horizon.
        let s = stream(incidence(), Some(Covers::From { offset: 0.0, span: 1.0 }), time_cols());
        let plan = plan_emission(&s, &[3.0, 4.0, 5.0], 0.0, 5.0, None).unwrap();
        assert_eq!(labelled(&plan), vec![(3.0, iv(3.0, 4.0)), (4.0, iv(4.0, 5.0))]);
    }

    #[test]
    fn window_columns_are_contiguous_and_named_as_declared() {
        let cols = vec![
            ObsColumn { name: "from".into(), role: ColumnRole::WindowStart },
            ObsColumn { name: "until".into(), role: ColumnRole::WindowStop },
            ObsColumn { name: "n_cases".into(), role: ColumnRole::Value(ir::parameter::ParamKind::Count) },
        ];
        let s = stream(incidence(), Some(Covers::WindowColumns), cols);
        let plan = plan_emission(&s, &[0.0, 7.0, 14.0], 0.0, 14.0, None).unwrap();
        assert_eq!(plan.columns, TemporalColumns::Window { start: "from".into(), stop: "until".into() });
        assert_eq!(labelled(&plan), vec![(7.0, iv(0.0, 7.0)), (14.0, iv(7.0, 14.0))],
            "the emit time at t_start would be a zero-width window and is not a row");
    }

    /// gh#656 × gh#833: `--emit-every 7` on a stream declared
    /// `closing_at(day, 1 'days)` re-spaces the rows _and_ re-widens each
    /// window to the week it now spans — weekly totals, not one day in seven.
    /// Where the label sits is kept: a `closing_at` row still closes at its
    /// label.
    #[test]
    fn an_emit_every_override_rewidens_a_uniform_window_to_its_cadence() {
        let s = stream(incidence(), Some(Covers::Until { offset: 0.0, span: 1.0 }), time_cols());
        let plan = plan_emission(&s, &[0.0, 7.0, 14.0], 0.0, 14.0, Some(7.0)).unwrap();
        assert_eq!(labelled(&plan), vec![(7.0, iv(0.0, 7.0)), (14.0, iv(7.0, 14.0))]);
        // `day(t)`: a row still opens at its label.
        let s = stream(incidence(), Some(Covers::From { offset: 0.0, span: 1.0 }), time_cols());
        let plan = plan_emission(&s, &[0.0, 7.0], 0.0, 14.0, Some(7.0)).unwrap();
        assert_eq!(labelled(&plan), vec![(0.0, iv(0.0, 7.0)), (7.0, iv(7.0, 14.0))]);
    }

    /// gh#589 × gh#833: an emit time BEFORE the run's start is a declared
    /// emission the run cannot produce, not a zero-width leading row. It stays
    /// in the plan so the projection's guard refuses it by name, rather than
    /// vanishing quietly with the row the run merely does not cover.
    #[test]
    fn a_label_outside_the_run_is_kept_for_the_guard_to_refuse() {
        let s = stream(incidence(), Some(Covers::Until { offset: 0.0, span: 20.0 }), time_cols());
        // The run starts at 10; the list declares 0. The label 20 is inside the
        // run but its period [0, 20) is not, so that row is simply not written.
        let plan = plan_emission(&s, &[0.0, 20.0, 40.0], 10.0, 40.0, None).unwrap();
        assert_eq!(plan.rows.iter().map(|r| r.label).collect::<Vec<_>>(), vec![0.0, 40.0], "the out-of-window label survives");
        // Whereas a label AT the start whose period precedes the run is dropped.
        let plan = plan_emission(&s, &[10.0, 30.0], 10.0, 40.0, None).unwrap();
        assert_eq!(plan.rows.iter().map(|r| r.label).collect::<Vec<_>>(), vec![30.0]);
    }

    #[test]
    fn an_instant_stream_emits_every_time_with_no_span() {
        let s = stream(Projection::CurrentPop("I".into()), None, time_cols());
        let plan = plan_emission(&s, &[0.0, 7.0], 0.0, 7.0, None).unwrap();
        assert_eq!(labelled(&plan), vec![(0.0, Coverage::Instant), (7.0, Coverage::Instant)]);
    }

    // ── The design-preserving simulate (gh#831) ────────────────────────────
    //
    // The fixture is the committed `seed_timing` model with its stream's `:
    // time` column replaced by a `win_start`/`win_stop` pair, so its rows'
    // periods come from the data file rather than from a uniform rule. The
    // data file below is what no `covers` form can state: one-day rows, a
    // three-day row, a two-day row, and an `NA` hole.

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn path(&self) -> &Path { &self.0 }
    }
    impl Drop for TempDir {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    fn tempdir(tag: &str) -> TempDir {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p = std::env::temp_dir()
            .join(format!("camdl_design_{}_{}_{}", tag, std::process::id(), ns));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    fn seed_timing_ir() -> String {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        std::fs::read_to_string(
            Path::new(&manifest).join("../sim/tests/fixtures/seed_timing.ir.json"),
        ).unwrap()
    }

    /// The fixture's one stream re-declared with per-row window columns.
    fn windowed_model(dir: &Path) -> std::path::PathBuf {
        let mut v: serde_json::Value = serde_json::from_str(&seed_timing_ir()).unwrap();
        let obs = v["model"]["observations"][0].as_object_mut().expect("one stream");
        obs.insert("covers".into(), serde_json::json!({ "kind": "window_columns" }));
        let cols = obs["columns"].as_array_mut().expect("columns");
        let t = cols.iter().position(|c| c["role"] == "time").expect("a time column");
        cols.splice(t..=t, [
            serde_json::json!({ "name": "win_start", "role": "window_start" }),
            serde_json::json!({ "name": "win_stop",  "role": "window_stop" }),
        ]);
        let p = dir.join("windowed.ir.json");
        std::fs::write(&p, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        p
    }

    /// The fixture's parameters, as the emitter integration test passes them.
    fn fixture_run(ir: &Path, seed: u64) -> crate::util::SimRun {
        let overrides: std::collections::HashMap<String, f64> = [
            ("beta", 0.6), ("gamma", 0.2), ("lambda", 2.0), ("w", 3.0),
            ("N0", 5000.0), ("rho", 0.5), ("k", 20.0), ("tau", 2.0),
        ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let ir_path = ir.to_string_lossy().into_owned();
        let (model, _) = crate::util::load_ir(&ir_path).expect("the test model");
        let simulator = crate::simulator::Simulator::for_test(
            &model.simulation,
            crate::args::types::ForwardBackend::ChainBinomial,
            1.0,
        );
        crate::util::SimRun { overrides, seed, ..crate::util::SimRun::new(ir_path, simulator) }
    }

    /// The `source -> file` map a fit config's `[data.observations]` resolves
    /// to for these one-stream fixtures.
    fn effective(data_path: &Path) -> indexmap::IndexMap<String, String> {
        [("cases".to_string(), data_path.to_string_lossy().into_owned())]
            .into_iter().collect()
    }

    /// Load the streams a fit would bind for `data_path`, the way `fit run`
    /// binds them.
    fn bind(
        run: &crate::util::SimRun,
        data_path: &Path,
    ) -> Vec<crate::fit::runner::ObsStream> {
        let (compiled, model) = crate::util::resolve_run_model(run).unwrap();
        let opts = crate::caltime_load::TimeOpts {
            origin: model.origin.as_deref(),
            time_unit: &model.time_unit,
            dt: run.simulator.dt().get(),
            t_start: compiled.model.simulation.t_start,
            format: crate::caltime_load::TimeFormat::Auto,
        };
        crate::fit::runner::resolve_and_load_obs_streams(
            &model, &compiled, &effective(data_path), &opts,
        ).unwrap()
    }

    /// The design `simulate --design-from` would preserve for `data_path`,
    /// built through the same seam that command uses.
    fn design_of(
        run: &crate::util::SimRun,
        data_path: &Path,
        bound: &[crate::fit::runner::ObsStream],
    ) -> Result<Vec<StreamPlan>, String> {
        let (compiled, model) = crate::util::resolve_run_model(run).unwrap();
        let opts = crate::caltime_load::TimeOpts {
            origin: model.origin.as_deref(),
            time_unit: &model.time_unit,
            dt: run.simulator.dt().get(),
            t_start: compiled.model.simulation.t_start,
            format: crate::caltime_load::TimeFormat::Auto,
        };
        design_from_bound_streams(bound, &effective(data_path), &opts)
    }

    /// gh#831. A dataset simulated on a fit's bound design re-loads with that
    /// design unchanged: every period the loader built — one-day rows, a
    /// three-day row, a two-day row — and every `NA` hole, which is a row with
    /// a period and no value rather than a row that is absent.
    ///
    /// This is the property the simulation-based self-consistency test rests
    /// on. A synthetic dataset on a regular grid would carry more information
    /// than the real one: the three-day row would become three one-day rows,
    /// and the hole would become an observation.
    #[test]
    fn a_dataset_simulated_on_a_bound_design_reloads_with_that_design() {
        let tmp = tempdir("roundtrip");
        let ir = windowed_model(tmp.path());
        let data = tmp.path().join("cases.tsv");
        std::fs::write(&data, "win_start\twin_stop\tcases\n\
             0\t1\t3\n\
             1\t2\t5\n\
             2\t5\t20\n\
             5\t6\t4\n\
             6\t7\tNA\n\
             7\t9\t11\n\
             9\t10\t6\n").unwrap();

        let run = fixture_run(&ir, 7);
        let bound = bind(&run, &data);
        assert_eq!(bound.len(), 1, "one stream");
        let want_times = bound[0].times.clone();
        let want_holes: Vec<bool> = bound[0].cells.iter().map(|c| c.is_none()).collect();
        // The design under test is irregular and has a hole — assert that,
        // so the round trip below cannot pass on a degenerate input.
        let widths: Vec<f64> = want_times.periods().unwrap().iter()
            .map(|p| p.width()).collect();
        assert_eq!(widths, vec![1.0, 1.0, 3.0, 1.0, 1.0, 2.0, 1.0]);
        assert_eq!(want_holes, vec![false, false, false, false, true, false, false]);

        let out = tmp.path().join("synth");
        let design = design_of(&run, &data, &bound).unwrap();
        let written = simulate_dataset(&run, ObservationDesign::Bound(&design), &out, None).unwrap();
        assert_eq!(written.len(), 1);
        assert_eq!(written[0].source, "cases");

        let text = std::fs::read_to_string(&written[0].path).unwrap();
        assert_eq!(text.lines().next().unwrap(), "win_start\twin_stop\tcases",
            "the declared columns, so the loader reads the file back");
        assert!(text.lines().nth(5).unwrap().ends_with("\tNA"),
            "the hole is written as NA, keeping its period: {text}");

        let reloaded = bind(&run, &written[0].path);
        assert_eq!(reloaded[0].times, want_times,
            "every period the fit was bound over must survive the round trip");
        let got_holes: Vec<bool> = reloaded[0].cells.iter().map(|c| c.is_none()).collect();
        assert_eq!(got_holes, want_holes, "and every hole");
    }

    /// `--projected-out`: each row's value is the stream's projection over that
    /// row's own period, here `incidence(infection)` summed independently from
    /// the trajectory's per-interval flows. The hole row still gets its value;
    /// the column is `projected`, never the stream's observed name, so the file
    /// cannot be bound back as data.
    #[test]
    fn projections_on_a_bound_design_are_the_flow_over_each_rows_period() {
        let tmp = tempdir("projected");
        let ir = windowed_model(tmp.path());
        let data = tmp.path().join("cases.tsv");
        std::fs::write(&data, "win_start\twin_stop\tcases\n\
             0\t1\t3\n\
             1\t2\t5\n\
             2\t5\t20\n\
             5\t6\tNA\n\
             6\t9\t11\n").unwrap();
        let run = fixture_run(&ir, 7);
        let bound = bind(&run, &data);
        let (compiled, model) = crate::util::resolve_run_model(&run).unwrap();
        let opts = crate::caltime_load::TimeOpts {
            origin: model.origin.as_deref(),
            time_unit: &model.time_unit,
            dt: run.simulator.dt().get(),
            t_start: compiled.model.simulation.t_start,
            format: crate::caltime_load::TimeFormat::Auto,
        };
        let plans = plans_for_bound_streams(&bound, &effective(&data), &opts).unwrap();

        let out = tmp.path().join("proj");
        let written = write_projected_dataset(&run, &plans, &out).unwrap();
        assert_eq!(written.len(), 1);
        let text = std::fs::read_to_string(&written[0]).unwrap();
        let mut lines = text.lines();
        assert_eq!(lines.next().unwrap(), "win_start\twin_stop\tprojected");
        let got: Vec<f64> = lines.map(|l| l.rsplit('\t').next().unwrap().parse().unwrap()).collect();

        // Independent arithmetic: the same seed reproduces the same trajectory;
        // a row (a, b] collects the flows of every snapshot with a < t <= b.
        let (traj, model) = crate::util::run_simulation(&run).unwrap();
        let inf = model.transitions.iter().position(|t| t.name == "infection").unwrap();
        let flow_over = |a: f64, b: f64| -> f64 {
            traj.snapshots.iter().filter(|s| s.t > a && s.t <= b).map(|s| s.flows.value(inf)).sum()
        };
        let want: Vec<f64> = [(0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 6.0), (6.0, 9.0)]
            .iter().map(|&(a, b)| flow_over(a, b)).collect();
        assert_eq!(got, want, "projection = infection flow over each row's own period");
        assert!(want.iter().any(|&v| v > 0.0), "a non-degenerate run: some infections happen");
        assert_eq!(got.len(), 5, "the hole row (5, 6] is written with its value, not NA");
    }

    /// Proposal 2026-12-23, test 5: which columns are design columns is a
    /// function of the likelihood alone — the projection has no part in it.
    /// The same likelihood over a `FlowRatio` projection and over a
    /// `CumulativeFlow` projection reports the same design columns, is refused
    /// identically by unbound writers, and is accepted identically by a bound
    /// design (`--design-from`).
    #[test]
    fn design_columns_depend_on_likelihood_alone_not_projection() {
        use ir::expr::{Expr, ProjectedExpr};
        use ir::observation::BinomialLikelihood;
        let ratio = Projection::FlowRatio {
            numerator: vec!["die_comm".into()],
            denominator: vec!["die_comm".into(), "die_fac".into()],
        };
        let projected = Expr::Projected(ProjectedExpr { projected: () });
        let mut cols = time_cols();
        cols.push(ObsColumn {
            name: "n_trials".into(),
            role: ColumnRole::Value(ir::parameter::ParamKind::Count),
        });
        let lik = Likelihood::Binomial(BinomialLikelihood {
            n: Expr::obs_column_ref("n_trials"),
            p: ir::Diffable::new(projected),
        });
        let mut over_ratio = stream(ratio, Some(Covers::Until { offset: 0.0, span: 7.0 }), cols.clone());
        over_ratio.likelihood = lik.clone();
        let mut over_inc = stream(incidence(), Some(Covers::Until { offset: 0.0, span: 7.0 }), cols);
        over_inc.likelihood = lik;

        let cols_ratio = sim::inference::multi_stream_obs::aux_refs_in_likelihood(&over_ratio.likelihood);
        let cols_inc = sim::inference::multi_stream_obs::aux_refs_in_likelihood(&over_inc.likelihood);
        assert_eq!(cols_ratio, vec!["n_trials".to_string()]);
        assert_eq!(cols_ratio, cols_inc);

        // Both are accepted by a bound design (round-trip check).
        assert!(check_bound_streams_round_trip(&[&over_ratio]).is_ok());
        assert!(check_bound_streams_round_trip(&[&over_inc]).is_ok());

        // Both are refused identically when no data are bound.
        let err_ratio = refuse_design_columns(&over_ratio).unwrap_err();
        let err_inc = refuse_design_columns(&over_inc).unwrap_err();
        assert_eq!(err_ratio, err_inc);
        assert!(err_ratio.contains("'cases'") && err_ratio.contains("`n_trials`"), "{err_ratio}");
        assert!(err_ratio.contains("--design-from <fit.toml>"), "{err_ratio}");
    }

    /// Proposal 2026-12-23: under a bound design (`--design-from`), a covariate
    /// stream copies its design column verbatim from the bound data and writes
    /// `design.json`, while an unbound declared design refuses it by name.
    #[test]
    fn a_covariate_stream_copies_design_under_bound_and_is_refused_unbound() {
        let tmp = tempdir("covariate");
        // The fixture's negative-binomial mean `rho * projected` becomes
        // `tested * projected`, reading a declared data column.
        let mut v: serde_json::Value = serde_json::from_str(&seed_timing_ir()).unwrap();
        let obs = v["model"]["observations"][0].as_object_mut().unwrap();
        obs["columns"].as_array_mut().unwrap().push(
            serde_json::json!({ "name": "tested", "role": { "value": "count" } }));
        obs["likelihood"]["neg_binomial"]["mean"]["expr"]["bin_op"]["left"] =
            serde_json::json!({ "obs_column_ref": "tested" });
        let ir = tmp.path().join("covariate.ir.json");
        std::fs::write(&ir, serde_json::to_string_pretty(&v).unwrap()).unwrap();

        let data = tmp.path().join("cases.tsv");
        std::fs::write(&data, "time\tcases\ttested\n1\t3\t100\n2\t5\t120\n").unwrap();

        let run = fixture_run(&ir, 7);
        let bound = bind(&run, &data);
        let design = design_of(&run, &data, &bound).expect("bound design accepts design columns");
        assert_eq!(design[0].plan.design_columns, vec!["tested".to_string()]);

        let out = tmp.path().join("synth");
        let written = simulate_dataset(&run, ObservationDesign::Bound(&design), &out, None).unwrap();
        let text = std::fs::read_to_string(&written[0].path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "time\tcases\ttested");
        assert!(lines[1].ends_with("\t100"), "row 1 tested copied: {}", lines[1]);
        assert!(lines[2].ends_with("\t120"), "row 2 tested copied: {}", lines[2]);

        // Unbound declared design refuses the stream by name.
        let err = simulate_dataset(
            &run, ObservationDesign::Declared { emit: None }, &tmp.path().join("decl"), None,
        ).unwrap_err();
        assert!(err.contains("'cases'") && err.contains("`tested`"), "{err}");
        assert!(err.contains("--design-from <fit.toml>"), "{err}");
    }

    // ── The window fraction against the instant ratio (proposal 2026-09-09) ──

    /// The golden `death_fraction_window` carries both spellings of the
    /// community-death fraction: `comm_frac`, the ratio of the two death flows
    /// accumulated over each week (a `FlowRatio`), and `comm_frac_instant`, the
    /// ratio of the two transitions' rates read at the week's closing label
    /// (`prevalence(of = ..., among = ...)`, the only spelling the compiler admits
    /// for it). On
    /// the deterministic backend the window stream must equal, to floating
    /// point, the ratio of the run's own `flow_die_comm` and `flow_die_fac`
    /// sums over each window; the instant stream is a different quantity, and
    /// sits below it because within each week the hospitalised pool is still
    /// rising relative to the infectious one. This is the proposal's table,
    /// asserted.
    #[test]
    fn the_window_fraction_is_the_runs_flow_ratio_and_the_instant_ratio_is_not() {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let ir = Path::new(&manifest).join("../../../ocaml/golden/death_fraction_window.ir.json");
        let overrides: std::collections::HashMap<String, f64> = [
            ("beta", 0.5), ("gamma", 0.1), ("eta", 0.15), ("delta", 0.1),
            ("mu_c", 0.05), ("mu_f", 0.1), ("phi", 200.0), ("N0", 100000.0), ("I0", 10.0),
        ].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let ir_path = ir.to_string_lossy().into_owned();
        let (model, _) = crate::util::load_ir(&ir_path).expect("the test model");
        let simulator =
            crate::simulator::Simulator::for_test(&model.simulation, crate::args::types::ForwardBackend::Ode, 0.25);
        let run = crate::util::SimRun { overrides, ..crate::util::SimRun::new(ir_path, simulator) };
        let (traj, model) = crate::util::run_simulation(&run).unwrap();
        let stream = |name: &str| model.observations.iter().find(|o| o.name == name).unwrap();

        let labels: Vec<f64> = (1..=12).map(|w| 7.0 * w as f64).collect();
        let windows: Vec<(f64, Coverage)> = labels.iter()
            .map(|&t| (t, Coverage::Interval { start: t - 7.0, stop: t })).collect();
        let instants: Vec<(f64, Coverage)> = labels.iter().map(|&t| (t, Coverage::Instant)).collect();
        let window = crate::project_coverages(&traj, stream("comm_frac"), &model, &windows, sim::EvalSettings::default()).unwrap();
        let instant = crate::project_coverages(&traj, stream("comm_frac_instant"), &model, &instants, sim::EvalSettings::default()).unwrap();

        // The reference, from the run's own per-snapshot flow columns: a
        // snapshot's flows are the events since the previous snapshot, so a
        // window's total is the sum over the snapshots in (start, stop].
        let tr = |n: &str| model.transitions.iter().position(|t| t.name == n).unwrap();
        let (die_comm, die_fac) = (tr("die_comm"), tr("die_fac"));
        let flow_over = |fi: usize, start: f64, stop: f64| -> f64 {
            traj.snapshots.iter()
                .filter(|s| s.t > start + 1e-9 && s.t <= stop + 1e-9)
                .map(|s| s.flows.value(fi))
                .sum()
        };
        let comp = |n: &str| model.compartments.iter().position(|c| c.name == n).unwrap();
        let (i_ix, h_ix) = (comp("I"), comp("H"));

        let mut table = String::from(
            "\n   t    Σ comm     Σ fac   window   instant@close   instant/window − 1\n");
        let mut gaps: Vec<f64> = Vec::new();
        for (k, &t) in labels.iter().enumerate() {
            let (c, f) = (flow_over(die_comm, t - 7.0, t), flow_over(die_fac, t - 7.0, t));
            let want = c / (c + f);
            assert!(
                (window[k] - want).abs() <= 1e-12,
                "week closing at {t}: the window stream must be Σ comm / (Σ comm + Σ fac) = \
                 {want} off the run's own flows, got {}", window[k]
            );
            // The instant stream reads the state at the label, off the same
            // snapshot the emitter reads (the rounded state on this backend).
            let snap = crate::snap_at(&traj, t);
            let (i, h) = (snap.int_state.counts[i_ix] as f64, snap.int_state.counts[h_ix] as f64);
            let want_instant = 0.05 * i / (0.05 * i + 0.1 * h);
            assert!(
                (instant[k] - want_instant).abs() <= 1e-12,
                "week closing at {t}: the instant stream is the rate ratio at the label, \
                 {want_instant}, got {}", instant[k]
            );
            let gap = instant[k] / want - 1.0;
            table.push_str(&format!(
                "{t:>4} {c:>9.2} {f:>9.2}   {want:.4}   {:.4}          {:+.3}\n", instant[k], gap
            ));
            gaps.push(gap);
        }
        crate::out::detached().say(format_args!("window fraction vs instant ratio, weekly windows on the ODE backend:{table}"));

        // The divergence. Every week's instant ratio sits below the window
        // fraction, and at the worst week by more than a tenth: a modeller
        // fitting a community share against the instant spelling is pulled
        // low, most where the flows move fastest.
        assert!(gaps.iter().all(|&g| g < 0.0),
            "the instant ratio sits below the window fraction every week: {gaps:?}");
        let worst = gaps.iter().cloned().fold(0.0_f64, f64::min);
        assert!(worst < -0.10, "the worst week's gap exceeds a tenth: {worst:.3} ({gaps:?})");
    }
}
