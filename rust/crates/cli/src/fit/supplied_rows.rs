//! The rows `camdl predict --data STREAM=FILE` and `--data-held-out
//! STREAM=FILE` supply to a prediction from a stored fit, in the form the
//! prediction's identity holds them.
//!
//! [`bind`] reads each supplied file under the fit's model, as the fit read
//! its own data, completes a held-out file into the whole file it continues
//! ([`crate::stream_file_arg::complete_held_out`]), and divides every bound
//! row by [`super::conditioning_rows::split`] for the prediction's requests.
//! Every refusal `split` makes is returned with its message. The result is a
//! [`SuppliedRows`]: per stream source, the lines of the supplied file that
//! hold its conditioning rows, and per stream, the record of its target rows
//! without their values. A stream whose conditioning rows are its training
//! rows alone contributes no table, since the fit's identity already holds
//! those rows, so a prediction given a file it reads only through its
//! training rows has the identity it has without the file.
//!
//! [`SuppliedRows::stored`] reads the same value back from a stored
//! prediction, so a prediction posed again from its identity holds the rows
//! it was given.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use store::{Content, ContentArtifact, Dep, Hashed};

use super::conditioning_rows::{ConditioningRows, RowsByStream, SplitRows, TargetRowRecord, TargetRows};
use super::observed_rows::ObservedRow;
use super::prediction_request::ResolvedPredict;
use super::training_partition::TrainingPartition;
use crate::camdl_store::{DataTable, Table, TableAttributes};
use crate::stream_file_arg::{bound_source, StreamFileArg};

/// The supplied rows a prediction's identity holds; empty when none is
/// supplied, or when the prediction neither assimilates nor predicts any.
#[derive(Debug, Clone, Default)]
pub(crate) struct SuppliedRows {
    /// Per stream source, the lines holding its conditioning rows, and the
    /// path the table is recorded under.
    conditioning: BTreeMap<String, (Hashed<Table>, String)>,
    /// Per stream, its target rows without their values.
    targets: BTreeMap<String, Hashed<TargetRowRecord>>,
}

/// What [`bind`] reads besides the supplied files: the fit's model, its step,
/// the stored training files by stream source, and its training rows.
pub(crate) struct FitRows<'a> {
    /// The model the prediction runs, with its start and end resolved.
    pub model: &'a ir::Model,
    /// The same model as an IR file.
    pub model_ir: &'a Path,
    /// The step the fit's `[config] dt` writes, which the dt rule resolves
    /// against the model's own.
    pub config_dt: f64,
    /// The fit's stored training file of each stream source.
    pub training_files: &'a BTreeMap<String, String>,
    pub partition: &'a TrainingPartition,
    /// Each stream's training rows, as read from `training_files`.
    pub training: &'a RowsByStream,
    /// The streams the requests that predict data rows read: every bound
    /// stream, or `--stream`'s selection.
    pub predicted: &'a std::collections::BTreeSet<String>,
}

impl FitRows<'_> {
    /// The rows of the leaf stream `leaf` in the data file at `path`, read
    /// under the fit's model and step as the fit read its data.
    fn load(&self, path: &str, leaf: &str) -> Result<Vec<ObservedRow>, String> {
        let model = self.model;
        let opts = crate::caltime_load::TimeOpts {
            origin: model.origin.as_deref(),
            time_unit: &model.time_unit,
            dt: crate::dt_rule::resolved_dt(model.simulation.dt, self.config_dt),
            t_start: model.simulation.t_start,
            format: crate::caltime_load::TimeFormat::Auto,
        };
        let obs = model.observations.iter().find(|o| o.name == leaf).ok_or_else(|| format!("internal error: no stream `{leaf}`"))?;
        let siblings: Vec<&ir::observation::ObservationModel> = model.observations.iter().filter(|o| o.source == obs.source).collect();
        crate::fit::runner::load_observations(path, obs, &siblings, &opts)
    }

    /// The leaf streams that read the stream source `source`.
    fn leaves_of(&self, source: &str) -> Vec<String> {
        self.model.observations.iter().filter(|o| o.source == source).map(|o| o.name.clone()).collect()
    }
}

impl SuppliedRows {
    /// The rows the prediction reads, from what its identity holds alone:
    /// each stream's conditioning rows, read from its source's conditioning
    /// table under the fit's model, or its training rows when the source has
    /// no table, and its target rows from their records, without values. A
    /// prediction being made and the same prediction posed again from its
    /// identity read their rows here, so the rows a filter is handed are the
    /// rows the identity holds.
    ///
    /// Refused as [`ConditioningRows::new`] refuses rows, and when a target
    /// row does not follow its stream's conditioning rows
    /// ([`TargetRows::following`]).
    pub(crate) fn split(&self, fit: &FitRows) -> Result<SplitRows, String> {
        let scratch = tempfile::Builder::new()
            .prefix("camdl-predict-conditioning-")
            .tempdir()
            .map_err(|e| format!("cannot make a scratch directory: {e}"))?;
        let mut conditioning: RowsByStream = fit.training.clone();
        for (source, (table, _)) in &self.conditioning {
            // The table holds lines of the source's data file, which the
            // loader reads by the extension the fit stored that file under.
            let ext = fit
                .training_files
                .get(source)
                .and_then(|p| Path::new(p).extension().and_then(|e| e.to_str()))
                .unwrap_or("tsv");
            let path = scratch.path().join(format!("{source}.{ext}"));
            std::fs::write(&path, table.get().to_bytes()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            let path = path.to_string_lossy().into_owned();
            for leaf in fit.leaves_of(source) {
                let rows = fit.load(&path, &leaf).map_err(|e| format!("the conditioning rows of `{source}`: {e}"))?;
                conditioning.insert(leaf, rows);
            }
        }
        let conditioning = ConditioningRows::new(fit.partition, fit.training, conditioning)?;
        let targets = self
            .targets
            .iter()
            .map(|(stream, record)| Ok((stream.clone(), record.get().rows()?)))
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        let targets = TargetRows::following(&conditioning, targets)?;
        Ok(SplitRows { conditioning, targets })
    }

    /// Whether the prediction holds no supplied row.
    pub(crate) fn is_empty(&self) -> bool {
        self.conditioning.is_empty() && self.targets.is_empty()
    }

    /// Each stream's target-row record.
    pub(crate) fn targets(&self) -> &BTreeMap<String, Hashed<TargetRowRecord>> {
        &self.targets
    }

    /// The SHA-256 of every conditioning table's and target-row record's
    /// digest, by name, which the address key of a prediction folds; `None`
    /// when empty, so a prediction with no supplied row keeps its key.
    pub(crate) fn address(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let mut text = String::new();
        for (source, (table, _)) in &self.conditioning {
            text.push_str(&format!("conditioning\t{source}\t{}\n", table.digest().to_hex()));
        }
        for (stream, record) in &self.targets {
            text.push_str(&format!("target_rows\t{stream}\t{}\n", record.digest().to_hex()));
        }
        Some(crate::hashing::sha256_hex(text.as_bytes()))
    }

    /// Each conditioning table, stored in `store` under `info`, as the
    /// dependency the prediction's identity holds, by stream source.
    #[allow(clippy::result_large_err)] // the store's error carries the paths a person acts on, returned once
    pub(crate) fn deps(&self, store: &store::Store, info: &store::RunInfo) -> Result<BTreeMap<String, Dep<DataTable>>, String> {
        let mut deps = BTreeMap::new();
        for (source, (table, path)) in &self.conditioning {
            let attributes = TableAttributes { stream: source.clone(), path: path.clone() };
            let dep = store
                .put::<DataTable>(table.clone(), &attributes, &store::Provenance::none(), info)
                .and_then(|s| s.dep(DataTable::FILE))
                .map_err(|e| format!("storing the conditioning rows of `{source}`: {e}"))?;
            deps.insert(source.clone(), dep);
        }
        Ok(deps)
    }

    /// The supplied rows the stored prediction `stored` holds: its
    /// conditioning tables, read from `store`, and its target-row records,
    /// read from its `target_rows/` files, each checked against the digest
    /// its identity records.
    pub(crate) fn stored(store: &store::Store, stored: &store::Stored<crate::fit_store::Prediction>) -> Result<Self, String> {
        let id = stored.identity();
        let mut conditioning = BTreeMap::new();
        for (source, dep) in &id.conditioning {
            let t: store::Stored<DataTable> = store.get(dep.id()).map_err(|e| e.to_string())?.ok_or_else(|| {
                format!("the conditioning rows of `{source}` the prediction names ({}) are not stored", dep.id().key().short12())
            })?;
            let bytes = crate::camdl_store::read_stored(&t, DataTable::FILE)?;
            let table = Hashed::new(Table::from_bytes(&bytes).map_err(|e| e.to_string())?);
            conditioning.insert(source.clone(), (table, t.folder().join(DataTable::FILE).to_string_lossy().into_owned()));
        }
        Ok(SuppliedRows { conditioning, targets: stored_target_records(stored)? })
    }
}

/// Write each stream's target-row record of `records` into `dir` at
/// `target_rows/<stream>.tsv`, returning the paths written.
pub(crate) fn write_target_records(records: &BTreeMap<String, Hashed<TargetRowRecord>>, dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut written = Vec::new();
    for (stream, record) in records {
        let path = dir.join(crate::fit_store::target_rows_file(stream));
        std::fs::create_dir_all(path.parent().expect("a file in a folder")).map_err(|e| e.to_string())?;
        std::fs::write(&path, record.get().to_bytes()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        written.push(path);
    }
    Ok(written)
}

/// The target-row records the stored prediction `stored` holds, read from
/// its `target_rows/` files, each checked against the digest its identity
/// records.
pub(crate) fn stored_target_records(
    stored: &store::Stored<crate::fit_store::Prediction>,
) -> Result<BTreeMap<String, Hashed<TargetRowRecord>>, String> {
    let mut targets = BTreeMap::new();
    for (stream, digest) in &stored.identity().target_rows {
        let bytes = crate::camdl_store::read_stored(stored, &crate::fit_store::target_rows_file(stream))?;
        let record = Hashed::new(TargetRowRecord::from_bytes(&bytes).map_err(|e| e.to_string())?);
        if record.digest() != *digest {
            return Err(format!(
                "internal error: the stored target rows of `{stream}` do not have the digest the prediction's \
                 identity records"
            ));
        }
        targets.insert(stream.clone(), record);
    }
    Ok(targets)
}

/// The supplied rows of the prediction `predict` resolves to, from the
/// `--data` files `data` and the `--data-held-out` files `held_out`
/// (`STREAM=FILE` each), bound against the stored fit `fit` describes.
///
/// Refused: a `--data PATH` without a stream name; a name that is neither a
/// stream source the fit binds nor an observation block reading one; one
/// stream given twice, or by both flags; a held-out file whose header is not
/// the stream's data file's, or with a row at or before the stream's last
/// training row; and every refusal of [`super::conditioning_rows::split`],
/// with `simulate { from }` and `simulate { to }` as the run.
#[expect(clippy::disallowed_methods, reason = "reads each `--data` file, declared `#[input(identity)]` on `PredictArgs`, and each file a `--data-held-out` file is completed into, to store the lines that hold its conditioning rows as the `DataTable` the prediction's identity holds")]
pub(crate) fn bind(
    fit: &FitRows,
    data: &[crate::args::types::DataSpec],
    held_out: &[String],
    predict: &ResolvedPredict,
) -> Result<SuppliedRows, String> {
    use crate::args::types::DataSpec;
    let mut whole: Vec<String> = Vec::new();
    for d in data {
        match d {
            DataSpec::Named { name, path } => whole.push(format!("{name}={}", path.display())),
            DataSpec::Single(path) => {
                return Err(format!(
                    "--data {}: a prediction from a stored fit takes --data STREAM=FILE, naming the stream source \
                     the file continues",
                    path.display()
                ))
            }
        }
    }
    let scratch = tempfile::Builder::new()
        .prefix("camdl-predict-held-out-")
        .tempdir()
        .map_err(|e| format!("cannot make a scratch directory: {e}"))?;
    let completed = crate::stream_file_arg::complete_held_out(
        fit.model_ir,
        fit.config_dt,
        fit.training_files,
        &whole,
        held_out,
        false,
        scratch.path(),
    )?;
    // The path a table is recorded under: the file the user named, never the
    // scratch file a held-out file is completed into.
    let mut specs: Vec<(String, String)> = whole.iter().map(|s| (s.clone(), String::new())).collect();
    specs.extend(completed);

    let model = fit.model;
    let load = |path: &str, leaf: &str| fit.load(path, leaf);
    let leaves_of = |source: &str| fit.leaves_of(source);

    let mut bound: RowsByStream = fit.training.clone();
    let mut files: BTreeMap<String, (String, String)> = BTreeMap::new();
    for (spec, given) in &specs {
        let StreamFileArg { name, path } = StreamFileArg::parse("--data", spec)?;
        let source = bound_source(model, fit.training_files, name).cloned().ok_or_else(|| {
            format!(
                "--data {name}=…: the fit binds no stream source `{name}`; it binds {}",
                fit.training_files.keys().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", ")
            )
        })?;
        if files.contains_key(&source) {
            return Err(format!("--data names stream `{source}` twice"));
        }
        if !Path::new(path).is_file() {
            return Err(format!("--data {spec}: cannot read {path}: it does not exist"));
        }
        for leaf in leaves_of(&source) {
            let rows = load(path, &leaf).map_err(|e| format!("--data {spec}: {e}"))?;
            bound.insert(leaf, rows);
        }
        let shown = if given.is_empty() { path.to_string() } else { given.clone() };
        files.insert(source, (path.to_string(), shown));
    }

    let split = super::conditioning_rows::split(
        predict,
        fit.partition,
        fit.training,
        bound,
        fit.predicted,
        model.simulation.t_start,
        model.simulation.t_end,
    )?;

    let mut conditioning = BTreeMap::new();
    for (source, (path, shown)) in &files {
        let leaves = leaves_of(source);
        if leaves.iter().all(|l| split.conditioning.after_training(l).is_empty()) {
            continue;
        }
        let rows: BTreeMap<String, Vec<ObservedRow>> =
            leaves.iter().map(|l| (l.clone(), split.conditioning.rows(l).to_vec())).collect();
        let bytes = std::fs::read(path).map_err(|e| format!("--data {source}={path}: cannot read {path}: {e}"))?;
        let ext = Path::new(path).extension().and_then(|e| e.to_str()).unwrap_or("tsv");
        let names: Vec<&str> = leaves.iter().map(String::as_str).collect();
        let cut = crate::fit_store::lines_through_conditioning(&bytes, ext, source, &names, &rows, &load)?;
        let table = Hashed::new(Table::from_bytes(&cut).map_err(|e| e.to_string())?);
        conditioning.insert(source.clone(), (table, shown.clone()));
    }
    let targets = split.targets.records().into_iter().map(|(stream, r)| (stream, Hashed::new(r))).collect();
    Ok(SuppliedRows { conditioning, targets })
}
