//! `camdl score PREDICTION --data STREAM=FILE ...`: a stored prediction scored
//! against the observed outcomes of the rows it predicted, stored inside the
//! prediction at `scores/score-<id>/`
//! (`docs/dev/proposals/2026-11-23-prediction-and-scores.md`, "`camdl
//! score`"; the identity is [`crate::fit_store::ScoreIdentity`]).
//!
//! The command takes the prediction's handle and the outcome files, and
//! nothing else: everything about the prediction is in its identity, from
//! which [`crate::fit::predict::repose`] poses it again. Before anything is
//! computed, each outcome file is read by the loader the prediction read its
//! data with, and every row the prediction conditioned on must be present in
//! it and equal by row digest; the first row that differs is refused. The
//! rows after them are the outcomes the score's identity holds.
//!
//! The score then computes the prediction again with the outcomes bound
//! ([`crate::fit::predict::recompute`]). Binding an outcome changes no
//! weight and draws no random number, so the prediction computed must be the
//! stored one: its run id equal, and every file it writes equal byte for byte.
//! A difference is refused as an internal error before any score is written.
//! The scored rows are then reduced by the rules of [`crate::fit::scoring`]
//! into the files of one of two layouts, which share their first columns:
//! for a free-forward or one-step prediction, which predicts the data's own
//! rows, `scored_rows.tsv`, `summary_rows.tsv`, `joint_rows.tsv` and
//! `joint_summary_rows.tsv`; for a forecast, which predicts targets after its
//! origin, `scored_targets.tsv`, `summary_targets.tsv`, `joint_targets.tsv`
//! and `joint_summary_targets.tsv`. Either is written with `score.json`
//! ([`ScoreFile`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::fit::observed_rows::ObservedRow;
use crate::fit::predict::RowRole;
use crate::fit::predicted_from::PredictedFrom;
use crate::fit::prediction_request::Conditioning;
use crate::fit::mixture::{LogScores, Survival};
use crate::fit::scoring::{CellKind, JointKind, OutcomeBinding, RowScore, ScoreMode, ScoreRules, Scored, TargetJoint};
use crate::result_files::fit::ScoreFile;
use crate::result_files::ResultFile;
use crate::stream_file_arg::{bound_source, StreamFileArg};
use crate::quantile::{fmt_time, fmt_value};

/// The central interval levels a score reports the coverage of.
const INTERVALS: (f64, f64) = (0.5, 0.9);

/// The `schema` tag of `score.json`.
pub(crate) const SCORE_SCHEMA: &str = "camdl.score/v9";

/// `camdl score PREDICTION`.
pub(crate) fn cmd_score(inv: crate::args::ScoreInvocation) {
    let out = crate::out::Out::new(false);
    // `--from-manifest` is read before `--manifest` is claimed, since the two
    // can name one file.
    let from_manifest = inv.args.from_manifest.as_deref().map(crate::resolve_file::FromManifest::read);
    let (declared, execution, exports, request, given) = store::Inputs::split(inv).into_parts();
    let (args,) = declared.into_parts();
    let (prediction, _from_manifest, data, held_out) = args.into_parts();
    let (exports,) = exports.into_parts();
    let (output, manifest, link_root) = exports.into_parts();
    let (request,) = request.into_parts();
    let (force, label, root_flag) = request.into_parts();
    let link_label = label.clone();
    let request = crate::camdl_store::store_request(label, force, root_flag).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    if let Some(dir) = &output {
        if let Err(e) = crate::util::refuse_missing_export_dir("-o", dir) {
            out.fail(format!("error: {e}"));
        }
    }
    let link_root = crate::link_tree::link_root(link_root.as_deref());
    let bindings = crate::bindings::claim(&out, manifest.as_deref(), link_root, link_label.as_deref());
    let root_default = crate::camdl_store::root_of(&request);
    let is_from_manifest = from_manifest.is_some();
    let predictions: Vec<String> = match &from_manifest {
        Some(m) => m.predictions(&root_default).unwrap_or_else(|e| out.fail(format!("error: {e}"))),
        None => vec![prediction.unwrap_or_else(|| out.fail("error: a stored prediction or --from-manifest PATH is required"))],
    };
    if predictions.len() > 1 && link_label.is_some() {
        out.fail(format!(
            "error: --label names one stored score, and --from-manifest lists {} predictions; \
             omit --label and use --manifest PATH to record all of them",
            predictions.len()
        ));
    }
    // A prediction named by its folder is in the store holding the folder.
    let root = if is_from_manifest {
        root_default
    } else {
        crate::fit_store::store_holding(Path::new(&predictions[0])).unwrap_or(root_default)
    };
    crate::fit_store::set_reader_root(root.clone());
    let store = crate::camdl_store::open_existing(&root)
        .unwrap_or_else(|| out.fail(format!("error: {} names a stored prediction, and there is no run store at {}", predictions[0], root.display())));
    let info = store::RunInfo::new(&given, &execution, &request).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    let mut scored: Vec<(store::Stored<crate::fit_store::Prediction>, store::Stored<crate::fit_store::Score>)> =
        Vec::with_capacity(predictions.len());
    for handle in &predictions {
        match score(&out, &store, handle, &data, &held_out, &info, &request) {
            Ok(pair) => scored.push(pair),
            Err(e) => out.fail(format!("error: {e}")),
        }
    }
    let invocation = info.finish(&store).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    if let Some(dir) = &output {
        if is_from_manifest {
            export_manifest_scores(&out, &scored, dir);
        } else {
            export(&out, &scored[0].1, dir);
        }
    }
    crate::bindings::write(&out, &bindings, &store, &invocation);
}

/// The score of the prediction `handle` names against the outcome files
/// `data` (`STREAM=FILE`), stored in `store`: reused when stored, computed
/// otherwise.
#[allow(clippy::result_large_err)] // the store's error carries the paths a person acts on, returned once
fn score(
    out: &crate::out::Out,
    store: &store::Store,
    handle: &str,
    data: &[String],
    held_out: &[String],
    info: &store::RunInfo,
    request: &store::StoreRequest,
) -> Result<(store::Stored<crate::fit_store::Prediction>, store::Stored<crate::fit_store::Score>), String> {
    let parsed: store::Handle = handle.parse().map_err(|e: store::Error| e.to_string())?;
    let prediction: store::Stored<crate::fit_store::Prediction> =
        store.resolve(&store::RunRef::new(parsed)).map_err(|e| format!("{handle}: {e}"))?;
    let outcomes = Outcomes::Files { specs: data, held_out, skip_unbound: false, shown: &BTreeMap::new() };
    let stored = score_prediction(out, store, &prediction, outcomes, info, request)?;
    Ok((prediction, stored))
}

/// Where a score's outcomes come from.
#[derive(Clone, Copy)]
pub(crate) enum Outcomes<'a> {
    /// Outcome files, `STREAM=FILE`: `specs` whole files, beginning with the
    /// rows the prediction conditioned on (`--data`), and `held_out` files of
    /// the rows after them alone (`--data-held-out`). With `skip_unbound`, a
    /// file of a stream the prediction does not bind is left out rather than
    /// refused, for a set of files given once for several predictions.
    /// `shown` maps a file's path to the path the outcome table's labels
    /// record for it, where that is not the path itself.
    Files { specs: &'a [String], held_out: &'a [String], skip_unbound: bool, shown: &'a BTreeMap<String, String> },
    /// The rows the prediction conditioned on and no other: a score of the
    /// conditioning rows alone, which reads no file.
    Conditioned,
}

/// The score of `prediction`, stored in `store`, against `outcomes`: reused
/// when stored, computed otherwise. `info` records the invocation and
/// `request` is the store request a fixed point's inputs are stored under.
#[allow(clippy::result_large_err)] // the store's error carries the paths a person acts on, returned once
pub(crate) fn score_prediction(
    out: &crate::out::Out,
    store: &store::Store,
    prediction: &store::Stored<crate::fit_store::Prediction>,
    outcomes: Outcomes,
    info: &store::RunInfo,
    request: &store::StoreRequest,
) -> Result<store::Stored<crate::fit_store::Score>, String> {
    use crate::fit_store::{Score, ScoreIdentity, ScoreSettings};
    let no_labels = BTreeMap::new();
    let (whole, held_out, skip_unbound, shown): (&[String], &[String], bool, &BTreeMap<String, String>) = match outcomes {
        Outcomes::Files { specs, held_out, skip_unbound, shown } => (specs, held_out, skip_unbound, shown),
        Outcomes::Conditioned => (&[], &[], false, &no_labels),
    };
    // A held-out file is read as the whole file it completes: the stored rows
    // the prediction conditioned on, then its rows. The two spellings of one
    // outcome so give one file, and one score.
    let merged_dir = tempfile::Builder::new()
        .prefix("camdl-score-held-out-")
        .tempdir()
        .map_err(|e| format!("cannot make a scratch directory: {e}"))?;
    let mut completed: Vec<String> = whole.to_vec();
    // The path each outcome table's labels record: the file the user named,
    // never the scratch file a held-out file is completed into.
    let mut recorded: BTreeMap<String, String> = shown.clone();
    if !held_out.is_empty() {
        let posed = crate::fit::predict::repose(out, store, prediction, info, request, &|_, _, _| Ok(()))?;
        let (model_ir, _) = posed.model_and_problem();
        for (spec, given) in crate::stream_file_arg::complete_held_out(
            model_ir,
            posed.config_dt,
            &posed.conditioned,
            whole,
            held_out,
            skip_unbound,
            merged_dir.path(),
        )? {
            let path = StreamFileArg::split(&spec).map(|a| a.path.to_string()).unwrap_or_default();
            recorded.insert(path, shown.get(&given).cloned().unwrap_or(given));
            completed.push(spec);
        }
    }
    let given: &[String] = &completed;
    let mut names = std::collections::BTreeSet::new();
    for spec in given {
        let StreamFileArg { name, .. } = StreamFileArg::parse("--data", spec)?;
        if !names.insert(name.to_string()) {
            return Err(format!("--data names stream `{name}` twice"));
        }
    }
    // The outcome files are checked against the stored conditioned lines
    // while the prediction is posed again, before a fixed point's inputs are
    // stored again or anything is computed.
    let check = |model: &Path, dt: f64, conditioned: &BTreeMap<String, String>| {
        let data = bound_specs(model, conditioned, given, skip_unbound)?;
        bind_outcomes(model, dt, conditioned, &data, None, &recorded).map(|_| ())
    };
    let reposed = crate::fit::predict::repose(out, store, prediction, info, request, &check)?;
    let model_ir = reposed.model_and_problem().0;
    let data: Vec<String> = match outcomes {
        Outcomes::Files { .. } => bound_specs(model_ir, &reposed.conditioned, given, skip_unbound)?,
        Outcomes::Conditioned => reposed.conditioned.iter().map(|(source, path)| format!("{source}={path}")).collect(),
    };
    let (binding, outcomes) =
        bind_outcomes(model_ir, reposed.config_dt, &reposed.conditioned, &data, Some((store, info)), &recorded)?;
    let settings: serde_json::Value = serde_json::from_str(&prediction.identity().options.settings).map_err(|e| e.to_string())?;
    let pit_seed = settings["seed"].as_u64().ok_or("internal error: the prediction's options hold no seed")?;
    let finite = |x: f64| store::Finite::new(x).map_err(|e| e.to_string());
    let identity = ScoreIdentity {
        prediction: prediction.dep_all(),
        outcomes,
        settings: ScoreSettings { intervals: (finite(INTERVALS.0)?, finite(INTERVALS.1)?), pit_seed },
    };
    let files = if is_forecast(&settings)? { ScoreFile::TARGETS } else { ScoreFile::DATA_ROWS };
    let run = match crate::camdl_store::begin::<Score>(store, &identity, &(), info, request.reuse(), files).map_err(|e| e.to_string())? {
        store::Begin::Reused(stored) => {
            out.say(format_args!("score: reused the stored score {}", stored.folder().display()));
            survival_warning(out, &stored_failures(&stored)?);
            return Ok(stored);
        }
        store::Begin::Busy(owner) => return Err(store::Error::InProgress(owner).to_string()),
        store::Begin::Claimed(run) => run,
    };
    let partition = training_partition(prediction)?;
    let mut recomputed = crate::fit::predict::recompute(out, &reposed, info, &binding)?;
    check_recomputed(prediction, &recomputed)?;
    // A stream the prediction failed to compute has no row to score; its
    // report names it, and so does the score.
    for (name, bytes) in &recomputed.files {
        if !name.contains('/') && name.starts_with("report") && name.ends_with(".json") {
            let (failures, _) = crate::fit::failures::read_report(bytes)?;
            for f in failures {
                recomputed.scored.notes.push(format!("the prediction did not compute every object, so this is not scored: {}", f.describe()));
            }
        }
    }
    let (model, _) = crate::util::load_ir(&reposed.model_and_problem().0.to_string_lossy())?;
    let calendar = ir::caltime::CalendarAxis::from_model(&model).map_err(|e| e.to_string())?;
    let rules = ScoreRules { intervals: INTERVALS, pit_seed };
    let last_scored_end = recomputed.scored.cells.iter().map(|c| c.stop).fold(f64::NEG_INFINITY, f64::max);
    let labels = Labels::of(prediction, &settings, partition, last_scored_end, recomputed.scored.plug_in);
    let rendered = render(&recomputed.scored, &rules, &labels, &calendar, &recomputed.forcings_held)?;
    for (file, text) in rendered.files {
        let name = file.stored();
        run.result_file(&name).and_then(|h| h.write_all(text.as_bytes())).map_err(|e| format!("{name}: {e}"))?;
    }
    let stored = run.finish().map_err(|e| e.to_string())?;
    out.say(format_args!("score: {} row(s) scored, stored at {}", rendered.n_rows, stored.folder().display()));
    survival_warning(out, &stored_failures(&stored)?);
    for note in &recomputed.scored.notes {
        out.say(format_args!("score: {note}"));
    }
    for w in &recomputed.forcings_held {
        if let score::trace::PrequentialWarning::ForcingHeld { forcing, held_value_at, .. } = w {
            out.say(format_args!(
                "score: forcing `{forcing}` was held outside its range, at its value at t = {held_value_at} \
                 (allow_forcing_extrapolation)"
            ));
        }
    }
    Ok(stored)
}

/// Refuse a recomputed prediction that is not the stored one: a run id or
/// a file that differs means the score would describe another prediction.
fn check_recomputed(
    stored: &store::Stored<crate::fit_store::Prediction>,
    recomputed: &crate::fit::predict::Recomputed,
) -> Result<(), String> {
    if recomputed.id != stored.id().key() {
        let record = serde_json::to_value(stored.identity()).map_err(|e| e.to_string())?;
        return Err(format!(
            "internal error: the prediction computed again from its stored identity has run id {}, not the \
             stored prediction's {} (they first differ at `{}`); no score was written. Please report this.",
            recomputed.id.short12(),
            stored.id().key().short12(),
            first_difference(&record, &recomputed.record, String::new()).unwrap_or_default()
        ));
    }
    let mut files = BTreeMap::new();
    for name in stored.result_files() {
        files.insert(name.to_string(), crate::camdl_store::read_stored(stored, name)?);
    }
    same_files(&files, &recomputed.files)
}

/// Refuse recomputed files `recomputed` that are not the stored files
/// `stored` byte for byte, naming the first that differs, is missing or is
/// extra.
fn same_files(stored: &BTreeMap<String, Vec<u8>>, recomputed: &BTreeMap<String, Vec<u8>>) -> Result<(), String> {
    for (name, bytes) in stored {
        match recomputed.get(name) {
            Some(b) if b == bytes => {}
            Some(_) => {
                return Err(format!(
                    "internal error: the prediction computed again with its outcomes bound writes `{name}` \
                     differently from the stored prediction; binding an outcome must change no prediction. \
                     No score was written. Please report this."
                ))
            }
            None => return Err(format!("internal error: the prediction computed again writes no `{name}`")),
        }
    }
    if let Some(extra) = recomputed.keys().find(|f| !stored.contains_key(*f)) {
        return Err(format!("internal error: the prediction computed again writes `{extra}`, which the stored one does not hold"));
    }
    Ok(())
}

/// The path of the first value at which two JSON documents differ.
fn first_difference(a: &serde_json::Value, b: &serde_json::Value, at: String) -> Option<String> {
    use serde_json::Value;
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            // A dependency's build is recorded and not hashed.
            let keys: std::collections::BTreeSet<&String> = x.keys().chain(y.keys()).filter(|k| *k != "build").collect();
            keys.into_iter().find_map(|k| match (x.get(k), y.get(k)) {
                (Some(p), Some(q)) => first_difference(p, q, format!("{at}.{k}")),
                _ => Some(format!("{at}.{k}")),
            })
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            x.iter().zip(y).enumerate().find_map(|(i, (p, q))| first_difference(p, q, format!("{at}[{i}]")))
        }
        _ => (a != b).then(|| format!("{at}: {a} vs {b}")),
    }
}

/// The outcome files `given` (`STREAM=FILE`) the prediction binds: with
/// `skip_unbound`, the files of the streams the model at `model_ir` does not
/// read from a source of `conditioned` are left out; without it every file is
/// kept, and [`bind_outcomes`] refuses one it cannot bind.
fn bound_specs(
    model_ir: &Path,
    conditioned: &BTreeMap<String, String>,
    given: &[String],
    skip_unbound: bool,
) -> Result<Vec<String>, String> {
    if !skip_unbound {
        return Ok(given.to_vec());
    }
    let (model, _) = crate::util::load_ir(&model_ir.to_string_lossy())?;
    Ok(given
        .iter()
        .filter(|spec| {
            let name = StreamFileArg::split(spec).map_or(spec.as_str(), |a| a.name);
            bound_source(&model, conditioned, name).is_some()
        })
        .cloned()
        .collect())
}

/// Read each outcome file for the stream source it names, and check that it
/// holds every row the prediction conditioned on (`conditioned`, the stored
/// conditioned lines by source, read under the model at `model_ir` and the
/// written step `config_dt`). With a store, also store the lines after them
/// as the score's outcome tables, each labelled with the path `recorded`
/// gives for its file, or the file's own.
#[expect(clippy::disallowed_methods, reason = "reads each `--data` outcome file, declared `#[input(identity)]` on `ScoreArgs`, whose lines after the conditioning rows are stored as the `DataTable` the score's identity holds")]
#[allow(clippy::type_complexity, clippy::result_large_err)]
fn bind_outcomes(
    model_ir: &Path,
    config_dt: f64,
    conditioned: &BTreeMap<String, String>,
    data: &[String],
    store: Option<(&store::Store, &store::RunInfo)>,
    recorded: &BTreeMap<String, String>,
) -> Result<(OutcomeBinding, BTreeMap<String, store::Dep<crate::camdl_store::DataTable>>), String> {
    let (model, _) = crate::util::load_ir(&model_ir.to_string_lossy())?;
    let dt = crate::dt_rule::resolved_dt(model.simulation.dt, config_dt);
    let opts = crate::caltime_load::TimeOpts {
        origin: model.origin.as_deref(),
        time_unit: &model.time_unit,
        dt,
        t_start: model.simulation.t_start,
        format: crate::caltime_load::TimeFormat::Auto,
    };
    let load = |path: &str, leaf: &str| -> Result<Vec<ObservedRow>, String> {
        let obs = model.observations.iter().find(|o| o.name == leaf).ok_or_else(|| format!("internal error: no stream `{leaf}`"))?;
        let siblings: Vec<&ir::observation::ObservationModel> = model.observations.iter().filter(|o| o.source == obs.source).collect();
        crate::fit::runner::load_observations(path, obs, &siblings, &opts)
    };
    let sources: Vec<&String> = conditioned.keys().collect();
    let mut binding = OutcomeBinding::default();
    let mut tables = BTreeMap::new();
    for spec in data {
        let StreamFileArg { name, path } = StreamFileArg::parse("--data", spec)?;
        let source = match bound_source(&model, conditioned, name) {
            Some(s) => s.clone(),
            None => {
                return Err(format!(
                    "--data {name}=…: the prediction binds no stream source `{name}`; it binds {}",
                    sources.iter().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", ")
                ))
            }
        };
        if binding.files.contains_key(&source) {
            return Err(format!("--data names stream `{source}` twice"));
        }
        if !Path::new(path).is_file() {
            return Err(format!("--data {spec}: cannot read {path}: it does not exist"));
        }
        let conditioned_path = &conditioned[&source];
        let leaves: Vec<&str> = model.observations.iter().filter(|o| o.source == source).map(|o| o.name.as_str()).collect();
        let mut counts = BTreeMap::new();
        for leaf in &leaves {
            let conditioned = load(conditioned_path, leaf)?;
            let all = load(path, leaf).map_err(|e| format!("--data {spec}: {e}"))?;
            check_agreement(&source, leaf, &conditioned, &all, path)?;
            counts.insert(leaf.to_string(), conditioned.len());
            binding.conditioning.insert(leaf.to_string(), conditioned.len());
            binding.rows.insert(leaf.to_string(), all);
        }
        binding.files.insert(source.clone(), path.to_string());
        let Some((store, info)) = store else { continue };
        let bytes = std::fs::read(path).map_err(|e| format!("--data {spec}: cannot read {path}: {e}"))?;
        let ext = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("tsv").to_string();
        let after = crate::fit_store::lines_after_conditioning(&bytes, &ext, &source, &leaves, &counts, &load)?;
        let table = store::Hashed::new(<crate::camdl_store::Table as store::Content>::from_bytes(&after).map_err(|e| e.to_string())?);
        let shown = recorded.get(path).map_or(path, String::as_str);
        let attributes = crate::camdl_store::TableAttributes { stream: source.clone(), path: shown.to_string() };
        let dep = store
            .put::<crate::camdl_store::DataTable>(table, &attributes, &store::Provenance::none(), info)
            .and_then(|s| s.dep(<crate::camdl_store::DataTable as store::ContentArtifact>::FILE))
            .map_err(|e| format!("storing the outcomes of `{source}`: {e}"))?;
        tables.insert(source.clone(), dep);
    }
    Ok((binding, tables))
}

/// Refuse an outcome file of `leaf` whose rows do not begin with the rows the
/// prediction conditioned on, naming the first row that differs. A file
/// whose rows all come after the conditioning rows holds the held-out rows
/// alone, which `--data-held-out` (of the stream bound to `source`) takes.
fn check_agreement(
    source: &str,
    leaf: &str,
    conditioned: &[ObservedRow],
    all: &[ObservedRow],
    path: &str,
) -> Result<(), String> {
    use crate::fit::training_partition::row_digest;
    if let (Some(first), Some(last)) = (all.first(), conditioned.last()) {
        if first.label > last.label + sim::time::TIME_TIE_EPS {
            return Err(format!(
                "the outcome file {path} holds none of the {} row(s) of '{leaf}' the prediction conditioned on \
                 (through time {}): its first row is at time {}. A file given with --data holds the conditioning \
                 rows and the rows after them; a file of the rows after them alone is given with \
                 --data-held-out {source}={path}.",
                conditioned.len(),
                fmt_time(last.label),
                fmt_time(first.label)
            ));
        }
    }
    for (i, row) in conditioned.iter().enumerate() {
        let Some(given) = all.get(i) else {
            return Err(format!(
                "the outcome file {path} holds {} row(s) of '{leaf}', and the prediction conditioned on {}: \
                 row {} (time {}) is missing. An outcome file holds every row the prediction conditioned \
                 on, unchanged, and the rows after them.",
                all.len(),
                conditioned.len(),
                i + 1,
                fmt_time(row.label)
            ));
        };
        if row_digest(std::slice::from_ref(row))? != row_digest(std::slice::from_ref(given))? {
            return Err(format!(
                "the outcome file {path} differs from the rows the prediction conditioned on: row {} of '{leaf}' \
                 (time {}) is {} in it and {} in the prediction's data. Its held-out rows would belong to another \
                 series than the one the prediction conditioned on; score with the file the prediction was given, \
                 extended by the rows after it.",
                i + 1,
                fmt_time(row.label),
                describe_cell(given),
                describe_cell(row)
            ));
        }
    }
    Ok(())
}

fn describe_cell(row: &ObservedRow) -> String {
    match row.cell {
        None => "NA".to_string(),
        Some(sim::inference::ObsCell::Scalar(v) | sim::inference::ObsCell::HeldOut(v)) => {
            format!("{} at {}", fmt_value(v), fmt_time(row.label))
        }
    }
}

/// `-o DIR`: a copy of each of the score's result files.
fn export(out: &crate::out::Out, stored: &store::Stored<crate::fit_store::Score>, dir: &Path) {
    let fail = |e: String| -> ! { out.fail(format!("error: -o {}: {e}", dir.display())) };
    std::fs::create_dir_all(dir).unwrap_or_else(|e| fail(format!("cannot create {}: {e}", dir.display())));
    for name in stored.result_files() {
        let bytes = crate::camdl_store::read_stored(stored, name).unwrap_or_else(|e| fail(e));
        let path: PathBuf = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap_or_else(|e| fail(format!("cannot create {}: {e}", parent.display())));
        }
        std::fs::write(&path, bytes).unwrap_or_else(|e| fail(format!("cannot write {}: {e}", path.display())));
    }
    out.say(format_args!("score: exported the score's files to {}", dir.display()));
}

/// `-o DIR` for `camdl score --from-manifest PATH`: combined stacked TSV tables
/// (prepending a `prediction` column to every TSV table so the output columns
/// depend on the `--from-manifest` command form rather than on whether the
/// manifest lists 1 or N predictions) plus a `scores.tsv` index.
fn export_manifest_scores(
    out: &crate::out::Out,
    scored: &[(store::Stored<crate::fit_store::Prediction>, store::Stored<crate::fit_store::Score>)],
    dir: &Path,
) {
    let fail = |e: String| -> ! { out.fail(format!("error: -o {}: {e}", dir.display())) };
    std::fs::create_dir_all(dir).unwrap_or_else(|e| fail(format!("cannot create {}: {e}", dir.display())));
    let first_files = scored[0].1.result_files();
    let is_targets = first_files.contains(&"scored_targets.tsv");
    let tsv_names: [&str; 4] = if is_targets {
        ["scored_targets.tsv", "summary_targets.tsv", "joint_targets.tsv", "joint_summary_targets.tsv"]
    } else {
        ["scored_rows.tsv", "summary_rows.tsv", "joint_rows.tsv", "joint_summary_rows.tsv"]
    };
    for (_, sc) in scored.iter().skip(1) {
        let sc_is_targets = sc.result_files().contains(&"scored_targets.tsv");
        if sc_is_targets != is_targets {
            fail(
                "the manifest mixes forecast-target predictions and data-row predictions, \
                 which have different table layouts; score each kind separately"
                    .to_string(),
            );
        }
    }

    for &name in &tsv_names {
        let mut combined = String::new();
        let mut expected_header: Option<String> = None;
        for (pred, sc) in scored {
            let pred_hex = pred.id().key().to_hex();
            let bytes = crate::camdl_store::read_stored(sc, name).unwrap_or_else(|e| fail(e));
            let text = std::str::from_utf8(&bytes)
                .unwrap_or_else(|e| fail(format!("{name} is not UTF-8: {e}")));
            let mut lines = text.lines();
            let Some(hdr) = lines.next() else {
                fail(format!("{name} has no header line"));
            };
            match &expected_header {
                None => {
                    expected_header = Some(hdr.to_string());
                    combined.push_str("prediction\t");
                    combined.push_str(hdr);
                    combined.push('\n');
                }
                Some(prev) if prev != hdr => {
                    fail(format!(
                        "{name} has inconsistent headers across predictions in the manifest: \
                         `{prev}` vs `{hdr}`"
                    ));
                }
                Some(_) => {}
            }
            for line in lines {
                if line.is_empty() {
                    continue;
                }
                combined.push_str(&pred_hex);
                combined.push('\t');
                combined.push_str(line);
                combined.push('\n');
            }
        }
        let path = dir.join(name);
        std::fs::write(&path, combined)
            .unwrap_or_else(|e| fail(format!("cannot write {}: {e}", path.display())));
    }

    // `scores.tsv` index mirroring `origins.tsv` from `predict --origins`.
    let mut index = String::from("origin\torigin_date\tprediction_id\tscore_id\tfolder\n");
    for (pred, sc) in scored {
        let (origin, origin_date) = prediction_origin_cells(pred, is_targets).unwrap_or_else(|e| fail(e));
        let pred_id = pred.id().key().to_hex();
        let score_id = sc.id().key().to_hex();
        let folder = sc.folder().to_string_lossy();
        index.push_str(&format!("{origin}\t{origin_date}\t{pred_id}\t{score_id}\t{folder}\n"));
    }
    let index_path = dir.join("scores.tsv");
    std::fs::write(&index_path, index)
        .unwrap_or_else(|e| fail(format!("cannot write {}: {e}", index_path.display())));
    out.say(format_args!(
        "score: exported {} combined score(s) and scores.tsv to {}",
        scored.len(),
        dir.display()
    ));
}

/// Extract `(origin, origin_date)` from a stored prediction's `forecast.json`.
/// Non-forecast predictions have no `forecast.json` by design and return empty
/// cells; forecast predictions require a valid `forecast.json` with a finite
/// `origin.t` and error if it is missing or unparseable.
fn prediction_origin_cells(
    pred: &store::Stored<crate::fit_store::Prediction>,
    is_forecast_prediction: bool,
) -> Result<(String, String), String> {
    if !is_forecast_prediction {
        return Ok((String::new(), String::new()));
    }
    let name = pred
        .result_files()
        .into_iter()
        .find(|n| !n.contains('/') && n.starts_with("forecast") && n.ends_with(".json"))
        .ok_or_else(|| {
            format!(
                "forecast prediction {} stores no forecast.json",
                pred.id().key().short12()
            )
        })?;
    let bytes = crate::camdl_store::read_stored(pred, name)?;
    parse_forecast_origin_json(&bytes)
        .map_err(|e| format!("forecast prediction {} ({name}): {e}", pred.id().key().short12()))
}

fn parse_forecast_origin_json(bytes: &[u8]) -> Result<(String, String), String> {
    let val = serde_json::from_slice::<serde_json::Value>(bytes)
        .map_err(|e| format!("cannot parse forecast manifest as JSON: {e}"))?;
    let origin_t = val
        .get("origin")
        .and_then(|o| o.get("t"))
        .and_then(|t| t.as_f64())
        .filter(|t| t.is_finite())
        .ok_or_else(|| "forecast manifest holds no finite `origin.t`".to_string())?;
    let origin_date = val
        .get("origin")
        .and_then(|o| o.get("date"))
        .and_then(|d| d.as_str())
        .unwrap_or_default()
        .to_string();
    Ok((fmt_time(origin_t), origin_date))
}

/// What every row of a score is labelled with, read off the prediction.
struct Labels {
    prediction: String,
    /// `posterior`, `winner` (an optimizer run's winning point, with
    /// verified conditioning) or `fixed_point` (a point given by a file).
    parameters: &'static str,
    conditioning: score::trace::Conditioning,
    /// How the extent of the rows the parameters were fitted to is known.
    training_extent: crate::fit_store::TrainingExtent,
    /// The statements of the table forcings a forecast read after its origin.
    covariates: BTreeMap<String, String>,
    settings: serde_json::Value,
}

impl Labels {
    fn of(
        prediction: &store::Stored<crate::fit_store::Prediction>,
        settings: &serde_json::Value,
        partition: Option<TrainingPartition>,
        last_scored_end: f64,
        plug_in: bool,
    ) -> Labels {
        use crate::fit_store::ParameterSourceRecord;
        let id = prediction.identity();
        let (parameters, conditioning) = match &id.source {
            // A fit that held nothing out still scores held out the outcome
            // rows past its data: the parameters saw none of them.
            // An optimizer run's winner is one point, `winner`; its training
            // rows are the run's, so its conditioning is verified as a
            // sampler's is.
            ParameterSourceRecord::Posterior { draws, .. } => (
                if plug_in { "winner" } else { "posterior" },
                match partition {
                    Some(TrainingPartition { held_out: held, train_end })
                        if held || last_scored_end > train_end + sim::time::TIME_TIE_EPS =>
                    {
                        score::trace::Conditioning::HoldOutTail { train_end, theta_source: draws.id().key().to_hex() }
                    }
                    _ => score::trace::Conditioning::InSample,
                },
            ),
            ParameterSourceRecord::FixedPoint { trained_through, .. } => (
                "fixed_point",
                match trained_through {
                    Some(t) => score::trace::Conditioning::HoldOutDeclared { trained_through: t.get() },
                    None => score::trace::Conditioning::Unknown,
                },
            ),
        };
        let covariates = settings["forecast"]["covariates"]
            .as_object()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string())).collect())
            .unwrap_or_default();
        Labels {
            prediction: prediction.id().key().to_hex(),
            parameters,
            conditioning,
            training_extent: crate::fit_store::TrainingExtent::of(&id.source),
            covariates,
            settings: settings.clone(),
        }
    }

    /// The labels of the stored forecast, which every score of it carries:
    /// one per kind of input it read stated `realised`.
    fn forecast_labels(&self) -> Vec<&'static str> {
        crate::fit::input_labels::of_forecast(&self.settings["forecast"])
    }
}

/// The training partition a prediction's manifest records: whether the fit
/// held rows out, and the end of its last training row.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TrainingPartition {
    held_out: bool,
    train_end: f64,
}

/// The training partition the stored prediction's manifests record, read
/// from its first `predictive*.json` or `forecast*.json` in name order, or
/// `None` when it stores neither: a prediction that emitted no predictive
/// or forecast table writes no such manifest, and has no row to score.
///
/// Every such manifest must be one this build writes. One that is not JSON,
/// carries another `schema` tag, or records no `training_rows` with a rule
/// and an extent is refused, naming the file: a posterior prediction's rows
/// are labelled held out or in sample from those rows, and without them
/// every row would be labelled in sample.
fn training_partition(prediction: &store::Stored<crate::fit_store::Prediction>) -> Result<Option<TrainingPartition>, String> {
    use crate::result_files::fit::{PredictionFile, PredictionPart};
    let mut found = None;
    for name in prediction.result_files() {
        let expected = match PredictionFile::parse(name) {
            Some(PredictionFile::Manifest { part: PredictionPart::Predictive, .. }) => crate::fit::predict::PREDICTIVE_SCHEMA,
            Some(PredictionFile::Manifest { part: PredictionPart::Forecast, .. }) => crate::fit::forecast_output::FORECAST_SCHEMA,
            _ => continue,
        };
        let bytes = crate::camdl_store::read_stored(prediction, name)?;
        let partition = partition_of(&bytes, expected).map_err(|why| {
            format!(
                "the stored prediction {}'s `{name}` {why}, so the rows its parameters were trained on are not known; \
                 make the prediction again with `camdl predict` and score that",
                prediction.id().key().short12()
            )
        })?;
        found.get_or_insert(partition);
    }
    Ok(found)
}

/// The training partition one manifest's `bytes` record, refused with the
/// reason when they are not a manifest tagged `expected` that records its
/// `training_rows`.
fn partition_of(bytes: &[u8], expected: &str) -> Result<TrainingPartition, String> {
    let doc: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| format!("cannot be read as JSON ({e})"))?;
    match doc["schema"].as_str() {
        Some(tag) if tag == expected => {}
        Some(tag) => return Err(format!("is tagged `{tag}`, where this build reads `{expected}`")),
        None => return Err(format!("carries no `schema` tag, where this build reads `{expected}`")),
    }
    let rows = doc.get("training_rows").ok_or("records no `training_rows`")?;
    let kind = rows["rule"]["kind"].as_str().ok_or("records `training_rows` with no `rule.kind`")?;
    let train_end = rows["extent"]["t"].as_f64().ok_or("records `training_rows` with no `extent.t`")?;
    Ok(TrainingPartition { held_out: kind != "all", train_end })
}

/// A score's files, rendered, each with its contents.
struct Rendered {
    files: Vec<(ScoreFile, String)>,
    n_rows: usize,
}

/// The columns every scored row has.
struct CoreLine<'a> {
    scenario: &'a str,
    sweep: &'a [(String, f64)],
    /// The observation block the row is of.
    stream: String,
    /// The data source the block reads.
    source: String,
    stratum: &'a [(String, String)],
    start: f64,
    stop: f64,
    role: RowRole,
    observed: Option<f64>,
    /// The joint log score, of the outcome and of no failure together.
    log_score: f64,
    /// The log score given that the row's particles survived.
    log_score_given_survival: f64,
    survival: Survival,
    /// Whether the row's draw weights passed their diagnostics; `None` where
    /// the draws carry no importance weights.
    weights_reliable: Option<bool>,
    /// The sample rules, when some draw's state reached the row alive.
    rules: Option<RowScore>,
    /// No draw reached the row: it is counted in its summary's `n_unscored`
    /// and written to no other file.
    unscored: bool,
}

/// One stored score's rows: a score holds one kind.
enum ScoredLines<'a> {
    DataRows(Vec<DataRowLine<'a>>),
    Targets(Vec<TargetLine<'a>>),
}

/// A scored row of the data, predicted free-forward or one step ahead.
struct DataRowLine<'a> {
    core: CoreLine<'a>,
    condition: Conditioning,
    predicted_from: &'a PredictedFrom,
}

/// A scored forecast target.
struct TargetLine<'a> {
    core: CoreLine<'a>,
    predicted_from: &'a PredictedFrom,
    periods_ahead: i64,
}

/// One joint row: the log score of several streams' rows or targets
/// together.
struct JointLine<'a> {
    scenario: &'a str,
    sweep: &'a [(String, f64)],
    start: f64,
    stop: f64,
    role: RowRole,
    /// The streams scored together, in the order the prediction lists them.
    streams: &'a [String],
    kind: &'a JointKind,
    log_score: f64,
    log_score_given_survival: f64,
    survival: Survival,
    weights_reliable: Option<bool>,
    unscored: bool,
}

/// What a score's rows are predictions of, read off the prediction's
/// requests: forecast targets for a forecast, data rows otherwise.
fn is_forecast(settings: &serde_json::Value) -> Result<bool, String> {
    let requests = crate::fit::prediction_request::ResolvedPredict::from_settings(settings)?;
    Ok(requests.has(crate::fit::prediction_request::Engine::Forecast))
}

#[derive(Default)]
struct Sums {
    n: usize,
    n_unscored: usize,
    /// Rows among `n` with the sample rules.
    n_rules: usize,
    log_score: f64,
    crps: f64,
    wis: f64,
    inside: (usize, usize),
    /// Rows among `n` at which some particle failed, and the smallest
    /// surviving mass of any row among `n`.
    n_with_failure: usize,
    min_surviving_mass: Option<f64>,
    /// Rows among `n` whose draw weights are marked unreliable.
    n_unreliable: usize,
}

impl Sums {
    fn add(&mut self, log_score: f64, survival: &Survival, weights_reliable: Option<bool>, rules: Option<&RowScore>, unscored: bool) {
        if unscored {
            self.n_unscored += 1;
            return;
        }
        self.n += 1;
        self.n_unreliable += usize::from(weights_reliable == Some(false));
        self.log_score += log_score;
        self.n_with_failure += usize::from(survival.failed());
        let s = survival.surviving_mass;
        self.min_surviving_mass = Some(self.min_surviving_mass.map_or(s, |m| m.min(s)));
        if let Some(r) = rules {
            self.n_rules += 1;
            self.crps += r.crps;
            self.wis += r.wis.wis;
            self.inside.0 += usize::from(r.inside.0);
            self.inside.1 += usize::from(r.inside.1);
        }
    }

    /// `n`, `n_unscored`, `log_score_sum` and `log_score_mean`.
    fn log_score_cells(&self) -> [String; 4] {
        let some = |x: f64| if self.n > 0 { num(x) } else { String::new() };
        [self.n.to_string(), self.n_unscored.to_string(), some(self.log_score), some(self.log_score / self.n as f64)]
    }

    /// `n_rows_with_failure`, `min_surviving_mass` and `n_unreliable`.
    fn survival_cells(&self) -> [String; 3] {
        [self.n_with_failure.to_string(), self.min_surviving_mass.map(num).unwrap_or_default(), self.n_unreliable.to_string()]
    }

    /// `crps_mean`, `wis_mean`, `coverage_50` and `coverage_90`.
    fn rule_cells(&self) -> [String; 4] {
        if self.n_rules == 0 {
            return Default::default();
        }
        let k = self.n_rules as f64;
        [num(self.crps / k), num(self.wis / k), num(self.inside.0 as f64 / k), num(self.inside.1 as f64 / k)]
    }
}

/// Summary sums by key, in the order each key first appears.
#[derive(Default)]
struct Grouped {
    order: Vec<Vec<String>>,
    sums: BTreeMap<Vec<String>, Sums>,
}

impl Grouped {
    fn entry(&mut self, key: Vec<String>) -> &mut Sums {
        if !self.sums.contains_key(&key) {
            self.order.push(key.clone());
        }
        self.sums.entry(key).or_default()
    }
}

/// A number as a score file writes it: empty when it is NaN or +∞.
fn num(x: f64) -> String {
    if x.is_finite() || x == f64::NEG_INFINITY { format!("{x}") } else { String::new() }
}

/// What the rows of one score share in how they are written: the sweep
/// parameters and stratum dimensions any row has, and the calendar.
struct Columns<'a> {
    sweep_names: Vec<String>,
    dims: Vec<String>,
    calendar: &'a ir::caltime::CalendarAxis,
}

impl Columns<'_> {
    fn dated(&self) -> bool {
        self.calendar.origin.is_some()
    }

    fn date(&self, t: f64) -> String {
        self.calendar.date_of(t).map(ir::caltime::RenderedInstant::into_string).unwrap_or_default()
    }

    /// `scenario` and the `sweep:<p>` columns.
    fn arm_header(&self) -> Vec<String> {
        std::iter::once("scenario".to_string()).chain(self.sweep_names.iter().map(|p| format!("sweep:{p}"))).collect()
    }

    fn arm_cells(&self, scenario: &str, sweep: &[(String, f64)]) -> Vec<String> {
        std::iter::once(scenario.to_string())
            .chain(
                self.sweep_names
                    .iter()
                    .map(|p| sweep.iter().find(|(q, _)| q == p).map(|(_, v)| fmt_value(*v)).unwrap_or_default()),
            )
            .collect()
    }

    /// The arm, then `stream`, `source` and the dimensions: the part of a
    /// row's summary key every kind shares.
    fn stream_header(&self) -> Vec<String> {
        let mut h = self.arm_header();
        h.extend(["stream", "source"].map(String::from));
        h.extend(self.dims.iter().cloned());
        h
    }

    fn stream_cells(&self, l: &CoreLine) -> Vec<String> {
        let mut row = self.arm_cells(l.scenario, l.sweep);
        row.extend([l.stream.clone(), l.source.clone()]);
        row.extend(
            self.dims.iter().map(|d| l.stratum.iter().find(|(e, _)| e == d).map(|(_, v)| v.clone()).unwrap_or_default()),
        );
        row
    }

    /// What a data row was predicted from: `origin`, `lead`,
    /// `assimilated_through` (the conditioning end) and, in a dated model,
    /// `date_assimilated_through`.
    fn predicted_from_header(&self) -> Vec<String> {
        let mut h: Vec<String> = ["origin", "lead", "assimilated_through"].map(String::from).to_vec();
        if self.dated() {
            h.push("date_assimilated_through".into());
        }
        h
    }

    /// The cells of [`Self::predicted_from_header`] for a row ending at `stop`.
    fn predicted_from_cells(&self, from: &PredictedFrom, stop: f64) -> Vec<String> {
        let through = from.conditioning_end();
        let mut row = vec![fmt_time(from.origin()), fmt_time(from.lead(stop)), through.map(fmt_time).unwrap_or_default()];
        if self.dated() {
            row.push(through.map(|t| self.date(t)).unwrap_or_default());
        }
        row
    }

    /// `t_start`, `t_stop` and, in a dated model, `date_start` and
    /// `date_stop`.
    fn period_header(&self) -> Vec<String> {
        let mut h: Vec<String> = ["t_start", "t_stop"].map(String::from).to_vec();
        if self.dated() {
            h.extend(["date_start", "date_stop"].map(String::from));
        }
        h
    }

    fn period_cells(&self, start: f64, stop: f64) -> Vec<String> {
        let mut row = vec![fmt_time(start), fmt_time(stop)];
        if self.dated() {
            row.extend([self.date(start), self.date(stop)]);
        }
        row
    }

    /// The shared core of `scored_rows.tsv` and `scored_targets.tsv`.
    fn core_header(&self) -> Vec<String> {
        let mut h = self.stream_header();
        h.extend(self.period_header());
        h.extend(
            [
                "role", "parameters", "quantity", "mean", "q05", "q25", "q50", "q75", "q95", "observed", "log_score",
                "log_score_given_survival", "crps", "wis", "wis_dispersion", "wis_over", "wis_under", "pit", "in_50", "in_90",
                "surviving_mass", "n_particles", "n_live", "weights_reliable",
            ]
            .map(String::from),
        );
        h
    }

    fn core_cells(&self, l: &CoreLine, parameters: &str) -> Vec<String> {
        let mut row = self.stream_cells(l);
        row.extend(self.period_cells(l.start, l.stop));
        row.push(l.role.as_str().into());
        row.push(parameters.into());
        match &l.rules {
            Some(s) => {
                row.push(crate::quantile::Quantity::Observation.as_str().into());
                row.push(fmt_value(s.mean));
                row.extend(s.quantiles.iter().map(|q| fmt_value(*q)));
                row.push(fmt_value(l.observed.unwrap_or(f64::NAN)));
                row.push(num(l.log_score));
                row.push(num(l.log_score_given_survival));
                row.push(num(s.crps));
                row.push(num(s.wis.wis));
                row.push(num(s.wis.dispersion));
                row.push(num(s.wis.overprediction));
                row.push(num(s.wis.underprediction));
                row.push(num(s.pit));
                row.push(u8::from(s.inside.0).to_string());
                row.push(u8::from(s.inside.1).to_string());
            }
            None => {
                row.extend(vec![String::new(); 7]);
                row.push(l.observed.map(fmt_value).unwrap_or_default());
                row.push(num(l.log_score));
                row.push(num(l.log_score_given_survival));
                row.extend(vec![String::new(); 8]);
            }
        }
        row.extend(survival_cells(&l.survival));
        row.push(reliable_cell(l.weights_reliable).into());
        row
    }
}

/// The `weights_reliable` cell: `true`, `false`, or empty where the draws
/// carry no importance weights.
fn reliable_cell(r: Option<bool>) -> &'static str {
    match r {
        Some(true) => "true",
        Some(false) => "false",
        None => "",
    }
}

/// `surviving_mass`, `n_particles` and `n_live` of a row.
fn survival_cells(s: &Survival) -> [String; 3] {
    [num(s.surviving_mass), s.n_particles.to_string(), s.n_live.to_string()]
}

fn tsv(header: &[String], rows: &[Vec<String>]) -> String {
    let mut out = header.join("\t") + "\n";
    for r in rows {
        out += &(r.join("\t") + "\n");
    }
    out
}

/// The rows of `scored` as the lines of a score of one kind, `forecast`
/// choosing which, and its joint lines. A row or joint of the other kind is
/// an internal error.
fn lines_of<'a>(scored: &'a Scored, rules: &ScoreRules, forecast: bool) -> Result<(ScoredLines<'a>, Vec<JointLine<'a>>), String> {
    use sim::inference::prequential::PIT_RNG_STREAM;
    let mut pit_rng = sim::rng::StatefulRng::new_stream(rules.pit_seed, PIT_RNG_STREAM);
    let mut lines = if forecast { ScoredLines::Targets(Vec::new()) } else { ScoredLines::DataRows(Vec::new()) };
    for c in &scored.cells {
        // One uniform per row, scored or not, so a row's PIT draw does not
        // depend on whether another row was reached.
        let v = pit_rng.uniform();
        let (log, s) = match (c.log_liks.is_empty(), c.samples.is_empty()) {
            (true, _) => (LogScores { joint: f64::NAN, given_survival: f64::NAN }, None),
            (false, true) => (c.mixture.log_scores(&c.log_liks)?, None),
            (false, false) => {
                let s = crate::fit::scoring::score_cell(c, rules, v)?;
                (s.log, Some(s))
            }
        };
        let core = CoreLine {
            scenario: &c.scenario,
            sweep: &c.sweep,
            stream: c.leaf.clone(),
            source: c.source.clone(),
            stratum: &c.stratum,
            start: c.start,
            stop: c.stop,
            role: c.role,
            observed: Some(c.observed),
            log_score: log.joint,
            log_score_given_survival: log.given_survival,
            survival: c.mixture.survival(),
            weights_reliable: c.kind.predicted_from().weights().reliable(),
            rules: s,
            unscored: c.log_liks.is_empty(),
        };
        match (&mut lines, &c.kind) {
            (ScoredLines::DataRows(v), CellKind::DataRow { condition, predicted_from }) => {
                v.push(DataRowLine { core, condition: *condition, predicted_from })
            }
            (ScoredLines::Targets(v), CellKind::Target { predicted_from, periods_ahead }) => {
                v.push(TargetLine { core, predicted_from, periods_ahead: *periods_ahead })
            }
            (_, kind) => {
                return Err(format!(
                    "internal error: a {} row of '{}' in the score of a {} prediction",
                    kind.mode().as_str(),
                    c.leaf,
                    if forecast { "forecast" } else { "free-forward or one-step" }
                ))
            }
        }
    }
    let mut joints = Vec::with_capacity(scored.joints.len());
    for j in &scored.joints {
        if matches!(j.kind, JointKind::Target { .. }) != forecast {
            return Err(format!("internal error: a {} joint row in the score of another kind", j.kind.mode().as_str()));
        }
        let log = match j.log_liks.is_empty() {
            true => LogScores { joint: f64::NAN, given_survival: f64::NAN },
            false => j
                .mixture
                .log_scores(&j.log_liks)
                .map_err(|e| format!("the joint log score at t = {}: {e}", fmt_time(j.stop)))?,
        };
        joints.push(JointLine {
            scenario: &j.scenario,
            sweep: &j.sweep,
            start: j.start,
            stop: j.stop,
            role: j.role,
            streams: &j.streams,
            kind: &j.kind,
            log_score: log.joint,
            log_score_given_survival: log.given_survival,
            survival: j.mixture.survival(),
            weights_reliable: j.kind.predicted_from().weights().reliable(),
            unscored: j.log_liks.is_empty(),
        });
    }
    Ok((lines, joints))
}

/// The cells a joint row ends with: its two log scores and its survival.
fn joint_score_cells(j: &JointLine) -> Vec<String> {
    let mut row = vec![num(j.log_score), num(j.log_score_given_survival)];
    row.extend(survival_cells(&j.survival));
    row.push(reliable_cell(j.weights_reliable).into());
    row
}

fn render(
    scored: &Scored,
    rules: &ScoreRules,
    labels: &Labels,
    calendar: &ir::caltime::CalendarAxis,
    forcings_held: &[score::trace::PrequentialWarning],
) -> Result<Rendered, String> {
    let forecast = is_forecast(&labels.settings)?;
    let (lines, joints) = lines_of(scored, rules, forecast)?;
    let cores: Vec<&CoreLine> = match &lines {
        ScoredLines::DataRows(v) => v.iter().map(|l| &l.core).collect(),
        ScoredLines::Targets(v) => v.iter().map(|l| &l.core).collect(),
    };
    // Every dimension any row is stratified by, and every swept parameter, in
    // order of first appearance.
    let mut dims: Vec<String> = Vec::new();
    let mut sweep_names: Vec<String> = Vec::new();
    for l in &cores {
        for (d, _) in l.stratum {
            if !dims.contains(d) {
                dims.push(d.clone());
            }
        }
    }
    for sweep in cores.iter().map(|l| l.sweep).chain(joints.iter().map(|j| j.sweep)) {
        for (p, _) in sweep {
            if !sweep_names.contains(p) {
                sweep_names.push(p.clone());
            }
        }
    }
    let cols = Columns { sweep_names, dims, calendar };
    let score_header = [
        "n", "n_unscored", "log_score_sum", "log_score_mean", "crps_mean", "wis_mean", "coverage_50", "coverage_90",
        "n_rows_with_failure", "min_surviving_mass", "n_unreliable",
    ];
    let joint_score_header =
        ["n", "n_unscored", "log_score_sum", "log_score_mean", "n_rows_with_failure", "min_surviving_mass", "n_unreliable"];
    let mut scored_rows: Vec<Vec<String>> = Vec::new();
    let mut groups = Grouped::default();
    let mut joint_rows: Vec<Vec<String>> = Vec::new();
    let mut joint_groups = Grouped::default();
    let (files, summary_key): ([ScoreFile; 4], [&str; 2]) = match &lines {
        ScoredLines::DataRows(v) => {
            for l in v {
                let mut key = cols.stream_cells(&l.core);
                key.extend([l.condition.as_str().to_string(), l.core.role.as_str().to_string()]);
                groups.entry(key).add(l.core.log_score, &l.core.survival, l.core.weights_reliable, l.core.rules.as_ref(), l.core.unscored);
                if l.core.unscored {
                    continue;
                }
                let mut row = cols.core_cells(&l.core, labels.parameters);
                row.push(l.condition.as_str().into());
                row.extend(cols.predicted_from_cells(l.predicted_from, l.core.stop));
                scored_rows.push(row);
            }
            for j in &joints {
                let JointKind::DataRow { predicted_from } = j.kind else { unreachable!("checked by lines_of") };
                let mut key = cols.arm_cells(j.scenario, j.sweep);
                key.push(j.role.as_str().into());
                joint_groups.entry(key).add(j.log_score, &j.survival, j.weights_reliable, None, j.unscored);
                if j.unscored {
                    continue;
                }
                let mut row = cols.arm_cells(j.scenario, j.sweep);
                row.extend(cols.period_cells(j.start, j.stop));
                row.extend([j.role.as_str().to_string(), j.streams.join(",")]);
                row.extend(cols.predicted_from_cells(predicted_from, j.stop));
                row.extend(joint_score_cells(j));
                joint_rows.push(row);
            }
            (
                [ScoreFile::ScoredRows, ScoreFile::SummaryRows, ScoreFile::JointRows, ScoreFile::JointSummaryRows],
                ["condition", "role"],
            )
        }
        ScoredLines::Targets(v) => {
            for l in v {
                let lead = fmt_time(l.predicted_from.lead(l.core.stop));
                let mut key = cols.stream_cells(&l.core);
                key.extend([l.core.role.as_str().to_string(), lead.clone()]);
                groups.entry(key).add(l.core.log_score, &l.core.survival, l.core.weights_reliable, l.core.rules.as_ref(), l.core.unscored);
                if l.core.unscored {
                    continue;
                }
                let mut row = cols.core_cells(&l.core, labels.parameters);
                row.extend([fmt_time(l.predicted_from.origin()), l.periods_ahead.to_string(), lead]);
                scored_rows.push(row);
            }
            for j in &joints {
                let JointKind::Target { predicted_from, targets } = j.kind else { unreachable!("checked by lines_of") };
                let origin = predicted_from.origin();
                let lead = match targets {
                    TargetJoint::EndingTogether => fmt_time(predicted_from.lead(j.stop)),
                    TargetJoint::Every => String::new(),
                };
                let mut key = cols.arm_cells(j.scenario, j.sweep);
                key.extend([j.role.as_str().to_string(), lead.clone()]);
                joint_groups.entry(key).add(j.log_score, &j.survival, j.weights_reliable, None, j.unscored);
                if j.unscored {
                    continue;
                }
                let mut row = cols.arm_cells(j.scenario, j.sweep);
                row.extend(cols.period_cells(j.start, j.stop));
                row.extend([j.role.as_str().to_string(), j.streams.join(","), fmt_time(origin), lead]);
                row.extend(joint_score_cells(j));
                joint_rows.push(row);
            }
            (
                [ScoreFile::ScoredTargets, ScoreFile::SummaryTargets, ScoreFile::JointTargets, ScoreFile::JointSummaryTargets],
                ["role", "lead"],
            )
        }
    };
    let mut scored_header = cols.core_header();
    let mut joint_header = cols.arm_header();
    joint_header.extend(cols.period_header());
    joint_header.extend(["role", "streams"].map(String::from));
    match &lines {
        ScoredLines::DataRows(_) => {
            scored_header.push("condition".into());
            scored_header.extend(cols.predicted_from_header());
            joint_header.extend(cols.predicted_from_header());
        }
        ScoredLines::Targets(_) => {
            scored_header.extend(["origin", "periods_ahead", "lead"].map(String::from));
            joint_header.extend(["origin", "lead"].map(String::from));
        }
    }
    joint_header.extend(
        ["log_score", "log_score_given_survival", "surviving_mass", "n_particles", "n_live", "weights_reliable"].map(String::from),
    );
    let mut summary_header = cols.stream_header();
    summary_header.extend(summary_key.map(String::from));
    summary_header.extend(score_header.map(String::from));
    let summary_rows: Vec<Vec<String>> = groups
        .order
        .iter()
        .map(|key| {
            let s = &groups.sums[key];
            key.iter().cloned().chain(s.log_score_cells()).chain(s.rule_cells()).chain(s.survival_cells()).collect()
        })
        .collect();
    let mut joint_summary_header = cols.arm_header();
    joint_summary_header.push("role".into());
    if forecast {
        joint_summary_header.push("lead".into());
    }
    joint_summary_header.extend(joint_score_header.map(String::from));
    let joint_summary_rows: Vec<Vec<String>> = joint_groups
        .order
        .iter()
        .map(|key| {
            let s = &joint_groups.sums[key];
            key.iter().cloned().chain(s.log_score_cells()).chain(s.survival_cells()).collect()
        })
        .collect();

    let held_out = cores.iter().any(|l| l.role == RowRole::HeldOut);
    let manifest = manifest(scored, labels, rules, held_out, forcings_held)?;
    Ok(Rendered {
        files: vec![
            (files[0], tsv(&scored_header, &scored_rows)),
            (files[1], tsv(&summary_header, &summary_rows)),
            (files[2], tsv(&joint_header, &joint_rows)),
            (files[3], tsv(&joint_summary_header, &joint_summary_rows)),
            (ScoreFile::Score, manifest),
        ],
        n_rows: scored.cells.len(),
    })
}

/// `score.json`: the parameter source, each mode's basis, the conditioning,
/// the reach and particle count, the rules' settings, each stream's scored
/// rows and their digest, and the notes.
fn manifest(
    scored: &Scored,
    labels: &Labels,
    rules: &ScoreRules,
    held_out: bool,
    forcings_held: &[score::trace::PrequentialWarning],
) -> Result<String, String> {
    let s = &labels.settings;
    let reach = crate::fit::prediction_request::ResolvedPredict::from_settings(s)?.forecast_reach();
    let particles = s["particles"].as_u64().map(|n| n as usize);
    // A forecast's state source, as its prediction resolved it: from the
    // fit's stored states, each draw's samples are its forward replicates
    // and no filter ran; from a filter, they are its particles.
    let state_source: Option<crate::fit::prediction_request::StateSource> =
        serde_json::from_value(s["state_source"].clone()).map_err(|e| format!("the prediction's state_source: {e}"))?;
    let fit_replicates = match state_source {
        Some(crate::fit::prediction_request::StateSource::Fit) => Some(
            s["replicates"].as_u64().map(|n| n as usize)
                .ok_or("internal error: a forecast from the fit's stored states records no replicates")?),
        _ => None,
    };
    let posterior = labels.parameters == "posterior";
    let mut modes: BTreeMap<&'static str, serde_json::Value> = BTreeMap::new();
    for c in &scored.cells {
        let mode = c.kind.mode();
        if modes.contains_key(mode.as_str()) {
            continue;
        }
        let per_draw = match (mode, fit_replicates) {
            (ScoreMode::FreeForward, _) => 1,
            (ScoreMode::Forecast, Some(r)) => r,
            (ScoreMode::OneStep | ScoreMode::Forecast, _) => particles.unwrap_or(1).max(1),
        };
        let n_draws = c.samples.len() / per_draw;
        let provenance = if posterior { score::trace::Provenance::Posterior { n_draws } } else { score::trace::Provenance::PlugIn };
        let basis = match (mode, fit_replicates) {
            (ScoreMode::Forecast, Some(r)) => score::trace::PredictiveBasis::FitStates { replicates_per_draw: r },
            (ScoreMode::OneStep | ScoreMode::Forecast, _) => score::trace::PredictiveBasis::Filtered,
            (ScoreMode::FreeForward, _) if scored.ode => {
                score::trace::PredictiveBasis::OdeFreeForward { samples_per_draw: 1 }
            }
            (ScoreMode::FreeForward, _) => score::trace::PredictiveBasis::SimulatedFreeForward,
        };
        modes.insert(mode.as_str(), serde_json::json!({
            "provenance": provenance,
            "basis": basis,
            "n_draws": n_draws,
            "samples_per_draw": per_draw,
        }));
    }
    // Per (stream, mode): the scored rows and a digest of what was scored,
    // each row's stream, period and observed value.
    let mut digests: BTreeMap<(String, &'static str), (usize, String)> = BTreeMap::new();
    for c in &scored.cells {
        let e = digests.entry((c.leaf.clone(), c.kind.mode().as_str())).or_insert((0, String::new()));
        e.0 += 1;
        e.1 += &format!("{}\t{:016x}\t{:016x}\t{:016x}\t{}\n", c.leaf, c.start.to_bits(), c.stop.to_bits(), c.observed.to_bits(), c.scenario);
    }
    let mut notes = scored.notes.clone();
    let single: Vec<&str> = {
        let mut v: Vec<&str> = scored.cells.iter().filter(|c| c.samples.len() == 1).map(|c| c.leaf.as_str()).collect();
        v.sort();
        v.dedup();
        v
    };
    if !single.is_empty() {
        notes.push(format!(
            "the rows of {} have one predictive sample each, so their CRPS, WIS, PIT and coverage come from a \
             single sample",
            single.iter().map(|s| format!("'{s}'")).collect::<Vec<_>>().join(", ")
        ));
    }
    // Per mode, each set of streams a joint row's density is of.
    let mut joint_streams: BTreeMap<&'static str, std::collections::BTreeSet<Vec<String>>> = BTreeMap::new();
    for j in &scored.joints {
        let mut set = j.streams.clone();
        set.sort();
        set.dedup();
        joint_streams.entry(j.kind.mode().as_str()).or_default().insert(set);
    }
    let mut labels_out: Vec<&str> = Vec::new();
    labels_out.extend(labels.forecast_labels());
    // A held-out row's role is as sure as the extent it was read against.
    if labels.training_extent == crate::fit_store::TrainingExtent::Declared && held_out {
        labels_out.push("held out as declared, not verified");
    }
    let fixed = scored.cells.iter().any(|c| *c.kind.predicted_from().weights() == crate::fit::predicted_from::WeightsAt::Fixed);
    if fixed {
        labels_out.push(crate::fit::draw_weights::PARAMETERS_NOT_UPDATED);
        let held_out_one_step = scored.cells.iter().any(|c| c.kind.mode() == ScoreMode::OneStep && c.role == RowRole::HeldOut);
        if held_out_one_step {
            labels_out.push(NOT_PREQUENTIAL);
        }
    }
    let n_unreliable = scored
        .cells
        .iter()
        .filter(|c| !c.log_liks.is_empty() && c.kind.predicted_from().weights().reliable() == Some(false))
        .count();
    let mut doc = serde_json::json!({
        "schema": SCORE_SCHEMA,
        "prediction": labels.prediction,
        "parameters": labels.parameters,
        "conditioning": labels.conditioning,
        "training_extent": labels.training_extent,
        "requests": modes,
        "reach": reach,
        "particles": particles,
        "seed": s["seed"],
        "rules": {
            "log_score": "the log of the predictive mixture's density of the outcome, each live particle of draw m at \
                          weight w_m/N_m and a failed particle at 0: the density of the outcome and of no \
                          computational failure together",
            "log_score_given_survival": "log_score - ln(surviving_mass): the log density of the outcome given that \
                                         the computation survived",
            "crps": "fair sample estimator (Ferro 2014)",
            "wis_levels": score::interval::HUB_LEVELS,
            "intervals": [rules.intervals.0, rules.intervals.1],
            "pit": "randomized within the jump of a count",
            "pit_seed": rules.pit_seed,
        },
        "covariates": labels.covariates,
        "design": s["forecast"]["design"].as_object().cloned().unwrap_or_default(),
        "parameter_update": crate::fit::prediction_request::ResolvedPredict::from_settings(s)?.parameter_update(),
        "rows_with_unreliable_weights": n_unreliable,
        "labels": labels_out,
        "survival": survival_record(scored),
        "scored": digests.iter().map(|((stream, mode), (n, text))| serde_json::json!({
            "stream": stream, "request": mode, "rows": n, "digest": crate::hashing::sha256_hex(text.as_bytes()),
        })).collect::<Vec<_>>(),
        "joint_streams": joint_streams,
        "notes": notes,
        // Each forcing held outside its range while the prediction was
        // computed again (`allow_forcing_extrapolation`).
        "forcings_held": forcings_held,
    });
    crate::fit::predict::stamp_engine(&mut doc);
    serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
}

/// The label of a held-out one-step score under `--parameter-update fixed`.
pub(crate) const NOT_PREQUENTIAL: &str =
    "not the prequential score: under --parameter-update fixed each held-out row is predicted at equal draw \
     weights, so the per-row log scores do not sum to log p(held-out | training)";

/// `score.json`'s `survival` record: which summaries are the joint score
/// and which are conditional on the survival of the particles, and how many
/// scored rows had a failure.
fn survival_record(scored: &Scored) -> serde_json::Value {
    let mut failures = crate::fit::mixture::Failures::default();
    for c in scored.cells.iter().filter(|c| !c.log_liks.is_empty()) {
        failures.add(&c.mixture.survival());
    }
    let mut doc = serde_json::json!({
        "joint": ["log_score"],
        "given_survival": [
            "mean", "q05", "q25", "q50", "q75", "q95", "crps", "wis", "wis_dispersion", "wis_over", "wis_under", "pit",
            "in_50", "in_90", "log_score_given_survival",
        ],
        "about": "log_score is the density of the outcome and of no computational failure together, the quantity \
                  the filter's likelihood estimates and the one summaries and camdl compare use; every other \
                  summary of a row is of its predictive distribution given that the computation survived. On a \
                  row with surviving_mass 1 the two coincide. A failure is computational and not necessarily an \
                  event of the scientific model",
    });
    for (k, v) in failures.json_fields() {
        doc[k] = v;
    }
    doc
}

/// The warning `camdl score` prints when some scored row had a particle
/// fail.
fn survival_warning(out: &crate::out::Out, failures: &crate::fit::mixture::Failures) {
    if let Some(clause) = failures.clause("scored row(s)") {
        out.say(format_args!(
            "{} score: {clause}. Their log_score is the density of the outcome and of no failure together; their \
             mean, quantiles, CRPS, WIS, PIT, coverage and log_score_given_survival are conditional on survival.",
            crate::out::paint::warning_tag()
        ));
    }
}

/// The failures `stored`'s `score.json` records.
fn stored_failures(stored: &store::Stored<crate::fit_store::Score>) -> Result<crate::fit::mixture::Failures, String> {
    let bytes = crate::camdl_store::read_stored(stored, &ScoreFile::Score.stored())?;
    let doc: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| format!("score.json: {e}"))?;
    crate::fit::mixture::Failures::of_manifest(&doc).map_err(|e| format!("score.json: {e}"))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    /// The recomputed prediction is refused unless it writes the stored
    /// files byte for byte: a file with other bytes, a file missing and a
    /// file more are each named.
    #[test]
    fn a_recomputed_prediction_must_write_the_stored_files() {
        let files = |pairs: &[(&str, &str)]| -> BTreeMap<String, Vec<u8>> {
            pairs.iter().map(|(n, b)| (n.to_string(), b.as_bytes().to_vec())).collect()
        };
        let stored = files(&[("forecast/cases.tsv", "a\n1\n"), ("forecast.json", "{}")]);
        assert!(super::same_files(&stored, &stored.clone()).is_ok());
        let other = files(&[("forecast/cases.tsv", "a\n2\n"), ("forecast.json", "{}")]);
        let e = super::same_files(&stored, &other).unwrap_err();
        assert!(e.contains("writes `forecast/cases.tsv` differently"), "{e}");
        let missing = files(&[("forecast.json", "{}")]);
        assert!(super::same_files(&stored, &missing).unwrap_err().contains("writes no `forecast/cases.tsv`"));
        let extra = files(&[("forecast/cases.tsv", "a\n1\n"), ("forecast.json", "{}"), ("more.tsv", "")]);
        assert!(super::same_files(&stored, &extra).unwrap_err().contains("writes `more.tsv`"));
    }

    /// A manifest's training partition is read only from a manifest this
    /// build writes: one that is not JSON, carries another tag, or records no
    /// `training_rows` is refused with the reason.
    #[test]
    fn a_training_partition_is_read_only_from_a_current_manifest() {
        use super::{partition_of, TrainingPartition};
        let tag = crate::fit::forecast_output::FORECAST_SCHEMA;
        let held = serde_json::json!({
            "schema": tag,
            "training_rows": { "rule": { "kind": "holdout_after" }, "extent": { "t": 24.0 } },
        });
        let bytes = |v: &serde_json::Value| serde_json::to_vec(v).unwrap();
        assert_eq!(partition_of(&bytes(&held), tag), Ok(TrainingPartition { held_out: true, train_end: 24.0 }));
        let mut all = held.clone();
        all["training_rows"]["rule"]["kind"] = "all".into();
        assert_eq!(partition_of(&bytes(&all), tag), Ok(TrainingPartition { held_out: false, train_end: 24.0 }));

        assert!(partition_of(b"{ not json", tag).unwrap_err().contains("cannot be read as JSON"));
        let mut old = held.clone();
        old["schema"] = "camdl.forecast/v5".into();
        assert!(partition_of(&bytes(&old), tag).unwrap_err().contains("is tagged `camdl.forecast/v5`"));
        let mut untagged = held.clone();
        untagged.as_object_mut().unwrap().remove("schema");
        assert!(partition_of(&bytes(&untagged), tag).unwrap_err().contains("no `schema` tag"));
        let mut renamed = held.clone();
        let rows = renamed.as_object_mut().unwrap().remove("training_rows").unwrap();
        renamed["parameter_set"] = rows;
        assert_eq!(partition_of(&bytes(&renamed), tag).unwrap_err(), "records no `training_rows`");
        let mut no_extent = held;
        no_extent["training_rows"].as_object_mut().unwrap().remove("extent");
        assert!(partition_of(&bytes(&no_extent), tag).unwrap_err().contains("no `extent.t`"));
    }

    #[test]
    fn forecast_origin_parser_rejects_corrupt_or_missing_origin() {
        use super::parse_forecast_origin_json;
        let ok = parse_forecast_origin_json(br#"{"origin":{"t":28.0,"date":"1950-01-29"}}"#).unwrap();
        assert_eq!(ok, ("28".to_string(), "1950-01-29".to_string()));
        let no_date = parse_forecast_origin_json(br#"{"origin":{"t":14.0}}"#).unwrap();
        assert_eq!(no_date, ("14".to_string(), String::new()));
        assert!(parse_forecast_origin_json(b"{ not json").unwrap_err().contains("JSON"));
        assert!(parse_forecast_origin_json(br#"{"origin":{}}"#).unwrap_err().contains("origin.t"));
        assert!(parse_forecast_origin_json(br#"{}"#).unwrap_err().contains("origin.t"));
    }
}
