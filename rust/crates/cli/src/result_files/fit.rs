//! The files of a fit problem, a prediction and a score. A fit run's files
//! are [`super::fit_run`]'s.

use super::{find, Files, Format, ParseFile, ResultFile, Role};
use crate::fit_store::{FitProblem, Prediction, Score};

/// The files of a fit problem (`fit`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProblemFile {
    /// `problem.toml`, the problem as the fit file reads it.
    Problem,
    /// `partition.json`, which rows train.
    Partition,
    /// `inputs/<source>.<ext>`, one stream source's training lines as read.
    Training { source: String, ext: String },
    /// `inputs/tables/<name>.<ext>`, one external table as read.
    Table { name: String, ext: String },
    /// `held_out/<stream>.tsv`, one stream's held-out rows without their values.
    HeldOut { stream: String },
    /// `synthetic/truth.toml`, the parameters a generated dataset was drawn at.
    SyntheticTruth,
    /// `synthetic/truth.toml` of a real-data fit's `[synthetic]` table, the
    /// truth `fit recovery` compares with (provenance).
    RecoveryTruth,
    /// `synthetic.toml`, that `[synthetic]` table (provenance).
    RecoveryTable,
    /// `model.camdl` or `model.ir.json`, the model file (provenance).
    ModelSource { camdl: bool },
}

impl ResultFile for ProblemFile {
    fn logical(&self) -> String {
        match self {
            ProblemFile::Problem => "problem".into(),
            ProblemFile::Partition => "partition".into(),
            ProblemFile::Training { source, .. } => format!("inputs/{source}"),
            ProblemFile::Table { name, .. } => format!("inputs/tables/{name}"),
            ProblemFile::HeldOut { stream } => format!("held_out/{stream}"),
            ProblemFile::SyntheticTruth | ProblemFile::RecoveryTruth => "synthetic/truth".into(),
            ProblemFile::RecoveryTable => "synthetic".into(),
            ProblemFile::ModelSource { .. } => "model".into(),
        }
    }
    fn stored(&self) -> String {
        use crate::fit_store as fs;
        match self {
            ProblemFile::Problem => fs::PROBLEM_FILE.into(),
            ProblemFile::Partition => fs::PARTITION_FILE.into(),
            ProblemFile::Training { source, ext } => fs::training_file(source, ext),
            ProblemFile::Table { name, ext } => fs::table_file(name, ext),
            ProblemFile::HeldOut { stream } => fs::held_out_file(stream),
            ProblemFile::SyntheticTruth | ProblemFile::RecoveryTruth => fs::SYNTHETIC_TRUTH_FILE.into(),
            ProblemFile::RecoveryTable => fs::RECOVERY_TABLE_FILE.into(),
            ProblemFile::ModelSource { camdl: true } => "model.camdl".into(),
            ProblemFile::ModelSource { camdl: false } => "model.ir.json".into(),
        }
    }
    fn role(&self) -> Role {
        match self {
            ProblemFile::RecoveryTruth | ProblemFile::RecoveryTable | ProblemFile::ModelSource { .. } => Role::Provenance,
            _ => Role::Result,
        }
    }
    fn format(&self) -> Format {
        match self {
            ProblemFile::Problem | ProblemFile::SyntheticTruth | ProblemFile::RecoveryTruth | ProblemFile::RecoveryTable => Format::Toml,
            ProblemFile::Partition | ProblemFile::ModelSource { camdl: false } => Format::Json,
            ProblemFile::Training { ext, .. } | ProblemFile::Table { ext, .. } if ext == "json" => Format::Json,
            ProblemFile::Training { .. } | ProblemFile::Table { .. } | ProblemFile::HeldOut { .. } => Format::Tsv,
            ProblemFile::ModelSource { camdl: true } => Format::Camdl,
        }
    }
    fn about(&self) -> &'static str {
        match self {
            ProblemFile::Problem => "The problem in fit-file syntax: the model, the data, the estimated and fixed parameters.",
            ProblemFile::Partition => "Which rows of each stream train, and where training ends.",
            ProblemFile::Training { .. } => "One stream source's training lines, as read.",
            ProblemFile::Table { .. } => "One external table, as read.",
            ProblemFile::HeldOut { .. } => "One stream's held-out rows, without their values.",
            ProblemFile::SyntheticTruth => "The true parameters the dataset was generated at.",
            ProblemFile::RecoveryTruth => "The true parameters `fit recovery` compares estimates with.",
            ProblemFile::RecoveryTable => "The fit file's `[synthetic]` table.",
            ProblemFile::ModelSource { .. } => "A model file that compiles to the problem's model: the one the command that first stored the problem was given. Each invocation's own model file is its model source's `source`.",
        }
    }
}

impl Files for FitProblem {
    type File = ProblemFile;
    const CONTRACT: u16 = 1;
}

impl ParseFile for ProblemFile {
    fn of_stored(stored: &str) -> Option<Self> {
        let fixed = [
            ProblemFile::Problem,
            ProblemFile::Partition,
            ProblemFile::SyntheticTruth,
            ProblemFile::RecoveryTable,
            ProblemFile::ModelSource { camdl: true },
            ProblemFile::ModelSource { camdl: false },
        ];
        if let Some(f) = find(fixed, stored) {
            return Some(f);
        }
        let named = |rest: &str| rest.rsplit_once('.').filter(|(n, e)| !n.is_empty() && !e.is_empty()).map(|(n, e)| (n.to_string(), e.to_string()));
        if let Some((name, ext)) = stored.strip_prefix("inputs/tables/").and_then(named) {
            return Some(ProblemFile::Table { name, ext });
        }
        if let Some((source, ext)) = stored.strip_prefix("inputs/").filter(|r| !r.contains('/')).and_then(named) {
            return Some(ProblemFile::Training { source, ext });
        }
        let stream = stored.strip_prefix("held_out/")?.strip_suffix(".tsv").filter(|s| !s.is_empty() && !s.contains('/'))?;
        Some(ProblemFile::HeldOut { stream: stream.into() })
    }
}

/// Which part of a prediction a file belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PredictionPart {
    Predictive,
    Observed,
    Forecast,
    Quantities,
    Contrasts,
    Report,
}

impl PredictionPart {
    const ALL: [PredictionPart; 6] = [
        PredictionPart::Predictive,
        PredictionPart::Observed,
        PredictionPart::Forecast,
        PredictionPart::Quantities,
        PredictionPart::Contrasts,
        PredictionPart::Report,
    ];

    fn name(self) -> &'static str {
        match self {
            PredictionPart::Predictive => "predictive",
            PredictionPart::Observed => "observed",
            PredictionPart::Forecast => "forecast",
            PredictionPart::Quantities => "quantities",
            PredictionPart::Contrasts => "contrasts",
            PredictionPart::Report => "report",
        }
    }

    /// The part a stored stem names: the part's name, alone or followed by
    /// `-` and a suffix (a chain exclusion).
    fn of_stem(stem: &str) -> Option<PredictionPart> {
        PredictionPart::ALL.into_iter().find(|p| stem == p.name() || stem.strip_prefix(p.name()).is_some_and(|r| r.starts_with('-')))
    }
}

/// The files of a prediction (`prediction`). Its manifests and tables are
/// named by part, with a suffix when the prediction excluded chains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PredictionFile {
    /// `<stem>.json`: a part's manifest, or the report of what failed and
    /// which streams were skipped.
    Manifest { part: PredictionPart, stem: String },
    /// `<dir>/<stream>.tsv`: one stream's (or one quantity's) table of a part.
    Table { part: PredictionPart, dir: String, stream: String },
    /// `forecast-samples.tsv`, one row per forecast sample.
    ForecastSamples,
    /// `forecast-contrasts.tsv`, when the forecast has contrasts.
    ForecastContrasts,
    /// `target_rows/<stream>.tsv`: one stream's target rows, without their
    /// values (`PredictIdentity::target_rows`).
    TargetRows { stream: String },
    /// `<stem>.tsv`, `weights` with the chain selection's suffix: each
    /// reweighted origin's draws, their log importance ratios and their
    /// smoothed weights.
    Weights { stem: String },
}

impl PredictionFile {
    /// The part of the prediction the file belongs to.
    fn part(&self) -> Option<PredictionPart> {
        match self {
            PredictionFile::Manifest { part, .. } | PredictionFile::Table { part, .. } => Some(*part),
            _ => None,
        }
    }

    /// The file `stored` names, or `None` for a name no prediction stores.
    pub(crate) fn parse(stored: &str) -> Option<PredictionFile> {
        use crate::fit::forecast_output::{FORECAST_CONTRASTS_FILE, FORECAST_SAMPLES_FILE};
        if stored == FORECAST_SAMPLES_FILE {
            return Some(PredictionFile::ForecastSamples);
        }
        if stored == FORECAST_CONTRASTS_FILE {
            return Some(PredictionFile::ForecastContrasts);
        }
        if let Some(stem) = stored
            .strip_suffix(".tsv")
            .filter(|s| *s == WEIGHTS_STEM || s.strip_prefix(WEIGHTS_STEM).is_some_and(|r| r.starts_with('-') && !r.contains('/')))
        {
            return Some(PredictionFile::Weights { stem: stem.into() });
        }
        if let Some(stream) = stored
            .strip_prefix(crate::fit_store::TARGET_ROWS_DIR)
            .and_then(|rest| rest.strip_prefix('/'))
            .and_then(|file| file.strip_suffix(".tsv"))
            .filter(|s| !s.is_empty() && !s.contains('/'))
        {
            return Some(PredictionFile::TargetRows { stream: stream.into() });
        }
        match stored.split_once('/') {
            None => {
                let stem = stored.strip_suffix(".json")?;
                let part = PredictionPart::of_stem(stem)?;
                Some(PredictionFile::Manifest { part, stem: stem.into() })
            }
            Some((dir, file)) => {
                let stream = file.strip_suffix(".tsv").filter(|s| !s.is_empty() && !s.contains('/'))?;
                let part = PredictionPart::of_stem(dir).filter(|p| *p != PredictionPart::Report)?;
                Some(PredictionFile::Table { part, dir: dir.into(), stream: stream.into() })
            }
        }
    }
}

impl PredictionFile {
    /// The files a prediction holds, from what `camdl predict` wrote in
    /// `dir`, its scratch directory: every manifest there, and the tables
    /// the manifests list. The predictive and observed manifests list each
    /// stream's table (`streams[].file`), and a stream they skip has none;
    /// the forecast manifest lists its samples and contrasts files and
    /// names the streams it produced, each with its table under `forecast/`;
    /// the quantities manifest names each quantity, whose table is
    /// `<name>.tsv`; the contrasts manifest lists each contrast's table
    /// (`contrasts[].file`). A table that no manifest lists is left out, so
    /// the store refuses it, and a listed table never written is in the set,
    /// so the store refuses the run as missing it. A file no prediction
    /// stores is refused by name.
    #[expect(clippy::disallowed_methods, reason = "reads the manifests `camdl predict` wrote in its scratch directory, before they are written into the run, to declare the tables they list")]
    pub(crate) fn of_dir(dir: &std::path::Path) -> Result<Vec<PredictionFile>, String> {
        let mut names = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).map_err(|e| format!("cannot read {}: {e}", d.display()))? {
                let path = e.map_err(|e| e.to_string())?.path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    names.push(path.strip_prefix(dir).expect("under the scratch directory").to_string_lossy().into_owned());
                }
            }
        }
        names.sort();
        let found: Vec<PredictionFile> = names
            .iter()
            .map(|n| PredictionFile::parse(n).ok_or_else(|| format!("internal error: the prediction wrote `{n}`, which is not a file a prediction stores")))
            .collect::<Result<_, _>>()?;
        let mut declared: Vec<PredictionFile> = Vec::new();
        // The parts whose manifest lists every table it holds.
        let mut listing: Vec<PredictionPart> = Vec::new();
        for file in &found {
            let PredictionFile::Manifest { part, stem } = file else { continue };
            declared.push(file.clone());
            if *part == PredictionPart::Report {
                continue;
            }
            listing.push(*part);
            let path = dir.join(file.stored());
            let text = std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let manifest: serde_json::Value =
                serde_json::from_slice(&text).map_err(|e| format!("internal error: the prediction's {}: {e}", file.stored()))?;
            let mut listed = Vec::new();
            if *part == PredictionPart::Quantities {
                // Each entry names one quantity, whose table is `<name>.tsv`;
                // a quantity evaluated in several design cells has an entry
                // per cell and one table. The manifest is `QUANTITIES_DIR` and
                // the tables are under `STORED_QUANTITIES_DIR`, each followed
                // by the chain selection's suffix (`artifact_name`).
                let suffix = stem.strip_prefix(crate::quantity_output::QUANTITIES_DIR).ok_or_else(|| {
                    format!("internal error: the prediction's quantities manifest `{stem}.json` is not named for the model's block")
                })?;
                let table_dir = format!("{}{suffix}", crate::quantity_output::STORED_QUANTITIES_DIR);
                for name in manifest["quantities"].as_array().into_iter().flatten().filter_map(|q| q["name"].as_str()) {
                    listed.push(PredictionFile::Table { part: PredictionPart::Quantities, dir: table_dir.clone(), stream: name.into() });
                }
                declared.extend(listed);
                continue;
            }
            listed_files(&manifest, &mut listed);
            if *part == PredictionPart::Forecast {
                for s in manifest["produced"].as_array().into_iter().flatten().filter_map(|s| s.as_str()) {
                    listed.push(PredictionFile::Table {
                        part: PredictionPart::Forecast,
                        dir: crate::fit::forecast_output::FORECAST_TABLES_DIR.into(),
                        stream: s.into(),
                    });
                }
            }
            declared.extend(listed);
        }
        for file in found {
            let unlisted_part = match &file {
                // A quantity or contrast table is written only with its
                // part's manifest, which lists it; without one it is refused
                // here rather than declared as written.
                PredictionFile::Table { part: part @ (PredictionPart::Quantities | PredictionPart::Contrasts), .. }
                    if !listing.contains(part) =>
                {
                    return Err(format!(
                        "internal error: the prediction wrote `{}` and no {} manifest lists it",
                        file.stored(),
                        part.name()
                    ));
                }
                PredictionFile::Table { part, .. } => !listing.contains(part),
                PredictionFile::ForecastSamples | PredictionFile::ForecastContrasts => !listing.contains(&PredictionPart::Forecast),
                PredictionFile::Weights { .. } => !listing.contains(&PredictionPart::Predictive),
                PredictionFile::TargetRows { .. } => true,
                PredictionFile::Manifest { .. } => false,
            };
            if unlisted_part {
                declared.push(file);
            }
        }
        declared.sort_by_key(ResultFile::stored);
        declared.dedup();
        Ok(declared)
    }
}

/// Every string in `v` that names a table of a prediction, at any depth.
fn listed_files(v: &serde_json::Value, out: &mut Vec<PredictionFile>) {
    match v {
        serde_json::Value::String(s) => {
            if let Some(f) = PredictionFile::parse(s).filter(|f| !matches!(f, PredictionFile::Manifest { .. })) {
                out.push(f);
            }
        }
        serde_json::Value::Array(a) => a.iter().for_each(|x| listed_files(x, out)),
        serde_json::Value::Object(o) => o.values().for_each(|x| listed_files(x, out)),
        _ => {}
    }
}

impl ResultFile for PredictionFile {
    fn logical(&self) -> String {
        match self {
            PredictionFile::Manifest { stem, .. } => stem.clone(),
            PredictionFile::Table { dir, stream, .. } => format!("{dir}/{stream}"),
            PredictionFile::ForecastSamples => "forecast_samples".into(),
            PredictionFile::ForecastContrasts => "forecast_contrasts".into(),
            PredictionFile::TargetRows { stream } => format!("{}/{stream}", crate::fit_store::TARGET_ROWS_DIR),
            PredictionFile::Weights { stem } => stem.clone(),
        }
    }
    fn stored(&self) -> String {
        use crate::fit::forecast_output::{FORECAST_CONTRASTS_FILE, FORECAST_SAMPLES_FILE};
        match self {
            PredictionFile::Manifest { stem, .. } => format!("{stem}.json"),
            PredictionFile::Table { dir, stream, .. } => format!("{dir}/{stream}.tsv"),
            PredictionFile::ForecastSamples => FORECAST_SAMPLES_FILE.into(),
            PredictionFile::ForecastContrasts => FORECAST_CONTRASTS_FILE.into(),
            PredictionFile::TargetRows { stream } => crate::fit_store::target_rows_file(stream),
            PredictionFile::Weights { stem } => format!("{stem}.tsv"),
        }
    }
    fn format(&self) -> Format {
        match self {
            PredictionFile::Manifest { .. } => Format::Json,
            _ => Format::Tsv,
        }
    }
    fn about(&self) -> &'static str {
        match (self, self.part()) {
            (PredictionFile::Manifest { .. }, Some(PredictionPart::Report)) => "What failed while the prediction was made, and which streams were skipped.",
            (PredictionFile::Manifest { .. }, _) => "A part's manifest: its schema, its tables and how they were made.",
            (PredictionFile::Table { .. }, Some(PredictionPart::Contrasts)) => "One contrast's bands, per time.",
            (PredictionFile::Table { .. }, Some(PredictionPart::Quantities)) => "One quantity's bands, per time.",
            (PredictionFile::Table { .. }, Some(PredictionPart::Observed)) => "One stream's observed values: `time`, a column per dimension of the stream, and `value`.",
            (PredictionFile::Table { .. }, _) => "One stream's predictive or forecast bands, per time, mode and quantity.",
            (PredictionFile::ForecastSamples, _) => "One row per forecast sample and target: its draw, particle, weight, stream, time and value; the weights of an arm's samples sum to one.",
            (PredictionFile::ForecastContrasts, _) => "Each forecast contrast's samples.",
            (PredictionFile::TargetRows { .. }, _) => "One stream's target rows, without their values: `position`, `label`, `measures`, `start`, `end`, and an `aux.<name>` column per design column.",
            (PredictionFile::Weights { .. }, _) => "One row per origin whose draws are reweighted and per draw: `origin`, `chain`, `draw`, `log_ratio` and the Pareto-smoothed `weight`.",
        }
    }
}

impl Files for Prediction {
    type File = PredictionFile;
    const CONTRACT: u16 = 4;
}

/// The stem of a prediction's draw-weights file, before the chain
/// selection's suffix.
pub(crate) const WEIGHTS_STEM: &str = "weights";

impl ParseFile for PredictionFile {

    fn of_stored(stored: &str) -> Option<Self> {
        PredictionFile::parse(stored)
    }
}

/// The files of a score (`score`). A score of a free-forward or one-step
/// prediction holds the data-row files and `score.json`; a score of a
/// forecast holds the target files and `score.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScoreFile {
    /// `scored_rows.tsv`, one row per scored data row.
    ScoredRows,
    /// `summary_rows.tsv`, one row per stream, mode and role.
    SummaryRows,
    /// `joint_rows.tsv`, one row per stop of a one-step prediction: every
    /// stream's row ending there, scored together.
    JointRows,
    /// `joint_summary_rows.tsv`, one row per role of `joint_rows.tsv`.
    JointSummaryRows,
    /// `scored_targets.tsv`, one row per scored forecast target.
    ScoredTargets,
    /// `summary_targets.tsv`, one row per stream, role and lead.
    SummaryTargets,
    /// `joint_targets.tsv`, one row per target end time, and one for every
    /// target of the forecast together.
    JointTargets,
    /// `joint_summary_targets.tsv`, one row per role and lead of
    /// `joint_targets.tsv`.
    JointSummaryTargets,
    /// `score.json`: the parameter source, the basis, the conditioning and
    /// the notes.
    Score,
}

impl ScoreFile {
    pub(crate) const ALL: [ScoreFile; 9] = [
        ScoreFile::ScoredRows,
        ScoreFile::SummaryRows,
        ScoreFile::JointRows,
        ScoreFile::JointSummaryRows,
        ScoreFile::ScoredTargets,
        ScoreFile::SummaryTargets,
        ScoreFile::JointTargets,
        ScoreFile::JointSummaryTargets,
        ScoreFile::Score,
    ];
    /// The files of a score of a free-forward or one-step prediction.
    pub(crate) const DATA_ROWS: [ScoreFile; 5] =
        [ScoreFile::ScoredRows, ScoreFile::SummaryRows, ScoreFile::JointRows, ScoreFile::JointSummaryRows, ScoreFile::Score];
    /// The files of a score of a forecast.
    pub(crate) const TARGETS: [ScoreFile; 5] = [
        ScoreFile::ScoredTargets,
        ScoreFile::SummaryTargets,
        ScoreFile::JointTargets,
        ScoreFile::JointSummaryTargets,
        ScoreFile::Score,
    ];
}

impl ResultFile for ScoreFile {
    fn logical(&self) -> String {
        match self {
            ScoreFile::ScoredRows => "scored_rows",
            ScoreFile::SummaryRows => "summary_rows",
            ScoreFile::JointRows => "joint_rows",
            ScoreFile::JointSummaryRows => "joint_summary_rows",
            ScoreFile::ScoredTargets => "scored_targets",
            ScoreFile::SummaryTargets => "summary_targets",
            ScoreFile::JointTargets => "joint_targets",
            ScoreFile::JointSummaryTargets => "joint_summary_targets",
            ScoreFile::Score => "score",
        }
        .into()
    }
    fn stored(&self) -> String {
        match self {
            ScoreFile::Score => "score.json".into(),
            other => format!("{}.tsv", other.logical()),
        }
    }
    fn format(&self) -> Format {
        match self {
            ScoreFile::Score => Format::Json,
            _ => Format::Tsv,
        }
    }
    fn about(&self) -> &'static str {
        match self {
            ScoreFile::ScoredRows => "One row per scored data row.",
            ScoreFile::SummaryRows => "One row per stream, mode and role.",
            ScoreFile::JointRows => "One row per stop of a one-step prediction: every stream's row ending there, scored together.",
            ScoreFile::JointSummaryRows => "One row per role of the joint rows.",
            ScoreFile::ScoredTargets => "One row per scored forecast target.",
            ScoreFile::SummaryTargets => "One row per stream, role and lead.",
            ScoreFile::JointTargets => "One row per target end time, every stream's target ending then scored together, and one row for every target together.",
            ScoreFile::JointSummaryTargets => "One row per role and lead of the joint targets.",
            ScoreFile::Score => "The parameter source, the basis, the conditioning and the notes.",
        }
    }
}

impl Files for Score {
    type File = ScoreFile;
    const CONTRACT: u16 = 2;
}

impl ParseFile for ScoreFile {
    fn of_stored(stored: &str) -> Option<Self> {
        find(ScoreFile::ALL, stored)
    }
}
