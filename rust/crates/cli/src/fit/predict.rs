//! `camdl predict` — the free-forward posterior predictive verb, plus the
//! type system that makes a misread predictive object unrepresentable.
//!
//! A predictive varies on two independent axes the dangerous bugs leave
//! implicit: the **horizon** (what is predicted) and the **parameter
//! treatment** (how parameter uncertainty is handled). The second is the one
//! that bites — a free-forward band run at one plug-in parameter is
//! artificially narrow, and if it is read as a posterior band the gap is
//! mistaken for science. So both axes are typed and travel with every band:
//! the cloud a band is drawn from is built either from a fit run's draws
//! ([`PosteriorDraws::new`], treatment `posterior`) or from copies of one point
//! given with a model file ([`PosteriorDraws::plug_in`], treatment `plug_in`),
//! and the label is read off the cloud.
//!
//! Where the parameters come from is a [`PredictSource`]; everything else is
//! one predictor. A fit run of an optimizer (IF2 / NLopt), which produces no
//! draws cloud, is refused with the command that predicts at its estimate.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;

use crate::quantile::{band, fmt_time, fmt_value, Quantity, QUANTILE_LEVELS};

use score::convergence::ChainIndex;
use crate::chain_selection::{warn_active_selection, ChainSelection, SubsetInfo};
use crate::fit::failures::{DeterministicFailure, Site, SkippedStream};
use crate::fit::predict_streams::{select_streams, StreamSelection};
use crate::posterior_draws;
use crate::fit::method_result::PosteriorDiagnostics;
use score::convergence::MaxRhat;
use crate::run_meta::{FitAlgorithm, ObsSchema};

use crate::fit::observation_boundaries::ObservationBoundaries;
use crate::fit::predicted_from::{PredictedFrom, WeightsAt};
use crate::fit::prediction_request::Conditioning;

// ── The two axes, as types ─────────────────────────────────────────────────

/// The part a predictive row played in the fit — the `role` artifact column
/// (`docs/camdl-run-spec.md` §2.2.2). A one-step band covers every
/// data row, and the parameters behind it were fitted to the `Trained` ones
/// alone, so a `HeldOut` row's band is out of sample in its parameters while
/// its state has been filtered through every earlier row (gh#1079). The
/// spec's third role, `target`, belongs to a forecast's targets (each with a
/// `periods_ahead` and a lead) and is not written here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowRole {
    /// A row of the fit's training prefix of its stream (an `NA` row
    /// included: it holds its position in the prefix).
    Trained,
    /// A row of the bound file after that prefix: the fit held it out.
    HeldOut,
    /// This prediction read no data row for this period: a free-forward row
    /// past the last row of the stream's bound file. Under `[data.holdout]`
    /// that includes the periods the holdout file covers, which is not read.
    Future,
    /// A data row of a fixed-point prediction given no `--holdout-after`:
    /// nothing records which rows the point was fitted to, so the row may
    /// have trained it or not.
    Unknown,
}

impl RowRole {
    /// The legible value written into the `role` artifact column.
    pub fn as_str(&self) -> &'static str {
        match self {
            RowRole::Trained => "trained",
            RowRole::HeldOut => "held_out",
            RowRole::Future => "future",
            RowRole::Unknown => "unknown",
        }
    }

    /// The role of the data row at `position` in a stream whose first
    /// `trained` rows are the fit's training prefix. Membership is the row's
    /// position, as the partition records it; no time is compared with a
    /// cutoff here.
    pub fn of_data_row(position: usize, trained: usize) -> Self {
        if position < trained { RowRole::Trained } else { RowRole::HeldOut }
    }
}

/// The fit's training rows as `camdl predict` reads them: the training
/// partition the fit recorded, verified against the bound files as they are
/// now.
struct TrainingRows {
    /// The record as the fit wrote it; `predictive.json` carries it as
    /// `forecast.json` does.
    record: crate::run_meta::TrainingPartitionRecord,
    partition: crate::fit::training_partition::TrainingPartition,
    /// The sources with a `[data.holdout]` file, sorted. Those files are not
    /// read here, so none of their rows is predicted.
    holdout_sources: Vec<String>,
    /// Each stream's rows past the training prefix of its training file, from
    /// the stored problem's `held_out/`: their positions, labels and what
    /// they measure, without values or design columns, which a stored
    /// problem does not keep. The free-forward prediction predicts them as
    /// rows of their streams. Empty for a fixed point, whose rows after
    /// `--holdout-after` are its target rows.
    held_out: BTreeMap<String, Vec<crate::fit::observed_rows::ObservedRow>>,
    /// `true` for a fixed point given no `--holdout-after`, whose partition
    /// marks every row trained only because nothing says otherwise: its data
    /// rows are then [`RowRole::Unknown`]. A stored fit's partition, and a
    /// fixed point's `--holdout-after`, say which rows trained.
    training_unknown: bool,
    /// Every row of each stream's bound training file, by stream.
    rows: crate::fit::conditioning_rows::RowsByStream,
}

impl TrainingRows {
    /// Read the partition `recorded` names and check it against
    /// the rows of every stream the fit bound (not only the streams this
    /// predict covers: the recorded training extent spans them all).
    /// `held_out` is a stored problem's `held_out/` files, empty for a fixed
    /// point.
    fn read(
        model: &ir::Model,
        compiled: &sim::CompiledModel,
        config: &crate::fit::config_v2::Problem,
        dt: f64,
        recorded: &crate::fit::training_partition::RecordedPartition,
        held_out: &BTreeMap<String, Vec<u8>>,
    ) -> Result<Self, String> {
        let data = config.data_spec().map_err(|e| {
            format!("this fit has no [data] block to read its training rows from: {e}")
        })?;
        let bindings = crate::fit::stream_bindings::StreamBindings::resolve(model, data)
            .map_err(|e| format!("resolving [data]: {e}"))?;
        let time_opts = crate::caltime_load::TimeOpts {
            origin: model.origin.as_deref(),
            time_unit: &model.time_unit,
            dt,
            t_start: model.simulation.t_start,
            format: crate::caltime_load::TimeFormat::Auto,
        };
        let rows: BTreeMap<String, Vec<crate::fit::observed_rows::ObservedRow>> =
            crate::fit::runner::resolve_and_load_obs_streams(
                model, compiled, bindings.training_by_source(), &time_opts)?
            .into_iter()
            .map(|s| (s.name, s.rows))
            .collect();
        let (record, partition) =
            crate::fit::training_partition::TrainingPartition::read(recorded, &rows)?;
        let mut holdout_sources: Vec<String> = bindings.holdout_by_source().keys().cloned().collect();
        let mut held_out_rows: BTreeMap<String, Vec<crate::fit::observed_rows::ObservedRow>> = BTreeMap::new();
        for (stream, bytes) in held_out {
            for h in crate::fit::forecast_output::held_out_rows(bytes)? {
                if h.file == crate::fit::forecast_plan::RowFile::Holdout {
                    if let Some(o) = model.observations.iter().find(|o| &o.name == stream) {
                        holdout_sources.push(o.source.clone());
                    }
                }
                // A `[data.holdout]` file is not read here, so a row in a
                // period it covers stays `future`; a row past the training
                // prefix of the training file is held out.
                if h.file == crate::fit::forecast_plan::RowFile::Training {
                    let mut row = h.row;
                    row.temporal = vec![crate::caltime_load::TemporalCell::Number(row.label)];
                    held_out_rows.entry(stream.clone()).or_default().push(row);
                }
            }
        }
        holdout_sources.sort();
        holdout_sources.dedup();
        let training_unknown = matches!(
            recorded,
            crate::fit::training_partition::RecordedPartition::Given(r)
                if r.rule == crate::run_meta::PartitionRuleRecord::All
        );
        for (stream, rows) in &held_out_rows {
            let first = partition.rows(stream);
            if let Some((i, r)) = rows.iter().enumerate().find(|(i, r)| r.position != first + i) {
                return Err(format!(
                    "internal error: held-out row {} of '{stream}' is at position {}, and follows {first} training row(s)",
                    i + 1,
                    r.position
                ));
            }
        }
        Ok(TrainingRows { record, partition, holdout_sources, held_out: held_out_rows, training_unknown, rows })
    }

    /// The role of the free-forward row `index` of the leaf stream `stream`,
    /// whose first `data_rows` rows are the rows it is bound: a data row's
    /// role, or `future` for a row past them. Every held-out row is a row
    /// of its stream, so no row past them is held out. The prediction and
    /// its score both read a row's role here, so a row has one role in both.
    fn free_forward_role(&self, stream: &str, index: usize, data_rows: usize) -> RowRole {
        if index < data_rows {
            self.role(stream, index)
        } else {
            RowRole::Future
        }
    }

    /// The role of the data row at `position` of the leaf stream `stream`.
    fn role(&self, stream: &str, position: usize) -> RowRole {
        if self.training_unknown {
            return RowRole::Unknown;
        }
        RowRole::of_data_row(position, self.partition.rows(stream))
    }
}

/// One stream's part of the one-step conditioning rows: the rows the filter walked,
/// and how many of them the fit held out.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
struct FilteredStream {
    stream: String,
    /// Every row of the stream's bound file; an `NA` row is a row.
    rows: usize,
    /// The rows after the fit's training prefix.
    held_out_rows: usize,
    /// The row digest of `rows`, as a partition records a prefix's.
    digest: String,
}

/// What a stored fit run gives a band: its posterior cloud, or, for an
/// optimizer's run, nothing to band, which is refused. A fixed point given
/// with a model file is not a fit run and does not pass through here: its
/// cloud is [`PosteriorDraws::plug_in`], labelled `plug_in`.
///
/// This IS the sealed-fit proposal's Phase 4 "can't-drop-uncertainty"
/// invariant, enforced here by illegal-states-unrepresentable typing rather
/// than a runtime check. [`PosteriorDraws`] is that proposal's `Ensemble` minus
/// two additive fields — per-parameter provenance and the latent trajectory —
/// which the keyed-joint `(θ, X)` output supplies (see
/// `docs/dev/proposals/2026-06-28-keyed-joint-param-trajectory-output.md`).
#[derive(Debug, Clone)]
pub enum ParamTreatment {
    /// Average over the whole posterior cloud — the band carries full
    /// parameter uncertainty.
    Posterior(PosteriorDraws),
    /// An optimizer run's winning point (IF2, NLopt): predicted once, as a
    /// fixed point is, labelled `plug_in`. Its training rows are the run's
    /// problem's, so its held-out rows are as verified as a sampler's.
    Winner {
        method: FitAlgorithm,
        name: String,
        backend: crate::args::types::ForwardBackend,
    },
    /// A fit run with no draws cloud that is not an optimizer's (a sampler
    /// whose draws are not written yet); the variant carries the method and
    /// the name the refusal gives.
    PlugIn {
        method: Option<FitAlgorithm>,
        name: String,
    },
}

/// The treatment axis as a payload-free label — the value the artifact carries
/// and renders. Kept separate from [`ParamTreatment`] (which carries the cloud
/// during dispatch) so a built [`Predictive`] never holds the draw payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreatmentKind {
    Posterior,
    PlugIn,
}

impl TreatmentKind {
    /// The legible value written into the `treatment` artifact column.
    pub fn label(&self) -> &'static str {
        match self {
            TreatmentKind::Posterior => "posterior",
            TreatmentKind::PlugIn => "plug_in",
        }
    }
}

/// Which chains a band was drawn from — the `chain` column `--by-chain` adds
/// (gh#794).
///
/// The pooled band is the default and stays first-class; a per-chain band is an
/// addition beside it, tagged rather than filed separately, the same way
/// `--scenario` tags its arms with a leading `scenario` column and `--sweep`
/// with `sweep:<param>`. So a run with `--by-chain` is more rows in the same
/// file, never a second file tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainLabel {
    /// Every retained chain, pooled — what the file carries with no
    /// `--by-chain`, and what a reader who does nothing gets.
    All,
    /// One chain's draws alone, by the number its `chain_N/` directory, the
    /// `fit summary` per-chain table, `--exclude-chains` and `draws.tsv`'s
    /// `chain` column all carry (gh#990).
    One(ChainIndex),
}

impl ChainLabel {
    /// The value written into the `chain` column.
    pub fn as_cell(&self) -> String {
        match self {
            ChainLabel::All => "all".to_string(),
            ChainLabel::One(c) => c.to_string(),
        }
    }
}

/// The producing method's own convergence numbers, copied from its summary, so
/// a band is never silent about whether the fit behind it settled. It records
/// the number; it does not reject a band on it (the refusal policy is the
/// deferred guardrail).
///
/// This is **provenance about the fit**, not a statement about any row: it is
/// the worst parameter's R̂ over the whole method, repeated identically on every
/// row of every stream. That is why the columns it writes are named
/// `fit_rhat_max` / `fit_ess_min` (gh#794) — under their former names
/// `rhat_max` / `ess_min` they read as the R̂ of the predicted value beside
/// them, which they are not. The columns that do describe the row are
/// [`BandRow::mean_conv`] and [`BandRow::pred_conv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConvergenceStatus {
    /// The method reported a Gelman–Rubin R̂ / ESS summary.
    Reported { rhat_max: f64, ess_min: f64 },
    /// No per-method R̂ available (e.g. a single-chain method).
    NotAssessed,
}

impl ConvergenceStatus {
    /// The value written into the `fit_rhat_max` column — the empty string when
    /// not assessed, so a consumer can tell "converged at 1.01" from "unknown".
    pub fn fit_rhat_max_cell(&self) -> String {
        match self {
            ConvergenceStatus::Reported { rhat_max, .. } => format!("{rhat_max:.4}"),
            ConvergenceStatus::NotAssessed => String::new(),
        }
    }

    /// The value written into the `fit_ess_min` column — empty when not
    /// assessed or when no finite ESS was reported (a single-chain / ESS-less
    /// summary).
    pub fn fit_ess_min_cell(&self) -> String {
        match self {
            ConvergenceStatus::Reported { ess_min, .. } if ess_min.is_finite() => {
                // ESS is an effective count; render it cleanly.
                if ess_min.fract() == 0.0 { format!("{}", *ess_min as i64) } else { format!("{ess_min:.1}") }
            }
            _ => String::new(),
        }
    }
}

// ── What a fit produced, resolved by artifact ──────────────────────────────

/// The cloud a band is drawn from, plus the provenance a band needs to label
/// itself honestly: a fit run's posterior draws, or the copies of one fixed
/// point ([`Self::plug_in`]), told apart by [`Self::treatment`]. The cloud is
/// non-empty **by construction**: each constructor rejects an empty draw set — so a
/// `ParamTreatment::Posterior` / `FitResult::Posterior` can never carry a
/// zero-draw cloud that would quantile to `NaN`.
#[derive(Debug, Clone)]
pub struct PosteriorDraws {
    /// One complete parameter vector per draw (estimated + fixed columns).
    /// Private: the non-empty invariant lives in [`PosteriorDraws::new`].
    draws: Vec<IndexMap<String, f64>>,
    /// Bare method name the cloud came from.
    pub name: String,
    /// The inference algorithm, when recoverable.
    pub method: Option<FitAlgorithm>,
    /// The forward simulator the producing method ran on — the predictive
    /// replays on the SAME backend the fit used, not a hardcoded default.
    pub backend: crate::args::types::ForwardBackend,
    /// The method's convergence summary.
    pub convergence: ConvergenceStatus,
    /// The read-side chain selection that produced this cloud, when one was
    /// active (`--exclude-chains`). `None` for a full-cloud posterior. Carried
    /// so the predictive artifact can stamp its provenance (`predictive.json`
    /// `chain_selection`) — a chain-subset band is never mistakable for a
    /// full-cloud one.
    pub selection: Option<SubsetInfo>,
    /// Each draw's posterior key + the method it came from — `None` when the
    /// cloud was built without them (the test constructors). See [`DrawKeys`].
    keys: Option<DrawKeys>,
    /// `Posterior` for a fit's cloud; `PlugIn` for the copies of one point
    /// ([`Self::plug_in`]). Every band drawn from the cloud carries it.
    treatment: TreatmentKind,
}

/// Each posterior draw's `(chain, draw)` key and the method directory its saved
/// smoothing path would live in (gh#722).
///
/// The key travels WITH the cloud rather than being re-read beside it, because
/// a `value_at(..., last_obs)` has to read the path belonging to the draw it is
/// reported for: a shuffled or offset pairing still bands plausibly, and the
/// band is the thing a situation report quotes.
#[derive(Debug, Clone)]
pub struct DrawKeys {
    /// The method directory holding `chain_<N+1>/trajectories.tsv`.
    pub method_dir: PathBuf,
    /// Per draw, in cloud order: its `(chain, draw)` key, or `None` for a
    /// param-only `draws.tsv` with no key columns.
    pub per_draw: Vec<Option<(usize, usize)>>,
    /// Per draw, in cloud order: its row of `draws.tsv` (0-based, the header
    /// not counted). Under a chain selection this is not the draw's place in
    /// the cloud, which holds only the retained rows; an artifact that names
    /// a draw by row reads it here.
    pub rows: Vec<usize>,
}

/// Which draws actually have a smoothing path ON DISK — [`DrawKeys`] narrowed
/// to the forkable subset, with its size, so the count reported and the paths
/// openable are the same fact.
#[derive(Debug, Clone)]
pub struct SavedPaths {
    pub method_dir: PathBuf,
    /// Per draw, in cloud order: the key of its saved path, `None` when that
    /// draw has none. The trajectory save stride and `thin` need not agree, so
    /// this is a genuine subset (gh#727).
    pub per_draw: Vec<Option<(usize, usize)>>,
    /// Draws with a saved path, over `per_draw.len()`.
    pub n_saved: usize,
}

impl DrawKeys {
    /// Intersect the cloud's keys with the keys that actually have a saved
    /// path. One `read_to_string` pass per `chain_*/trajectories.tsv`, so this
    /// runs only when a quantity needs a conditioned read — a `camdl predict`
    /// with no in-window `value_at` pays nothing.
    pub fn resolve_saved(&self) -> SavedPaths {
        let on_disk = crate::fit::joint::trajectory_keys(&self.method_dir);
        let per_draw: Vec<Option<(usize, usize)>> = self
            .per_draw
            .iter()
            .map(|k| k.filter(|key| on_disk.contains(key)))
            .collect();
        let n_saved = per_draw.iter().filter(|k| k.is_some()).count();
        SavedPaths { method_dir: self.method_dir.clone(), per_draw, n_saved }
    }
}

impl PosteriorDraws {
    /// Build a posterior cloud, rejecting an empty draw set. This is the only
    /// constructor, so an empty "posterior" band is unrepresentable.
    pub fn new(
        draws: Vec<IndexMap<String, f64>>,
        name: String,
        method: Option<FitAlgorithm>,
        backend: crate::args::types::ForwardBackend,
        convergence: ConvergenceStatus,
    ) -> Result<Self, String> {
        if draws.is_empty() {
            return Err(format!(
                "posterior method '{name}' has zero draws — cannot build a posterior \
                 predictive band (check that the method's draws.tsv is non-empty and \
                 that burn-in did not discard every sweep)"
            ));
        }
        Ok(PosteriorDraws {
            draws,
            name,
            method,
            backend,
            convergence,
            selection: None,
            keys: None,
            treatment: TreatmentKind::Posterior,
        })
    }

    /// `copies` copies of one point, labelled [`TreatmentKind::PlugIn`]: what
    /// a fixed-point prediction pools over in place of a posterior. Each copy
    /// runs under its own seed, derived from its place as a posterior draw's
    /// is, so the bands carry process and observation noise and no parameter
    /// uncertainty. The cloud carries no chain keys, so the columns that
    /// compare chains or count effective draws are empty. `copies` must be at
    /// least one.
    pub fn plug_in(
        point: IndexMap<String, f64>,
        copies: usize,
        backend: crate::args::types::ForwardBackend,
    ) -> Result<Self, String> {
        if copies == 0 {
            return Err("--n-draws must be at least 1: it is the number of copies of the point the bands pool over".into());
        }
        Ok(PosteriorDraws {
            draws: vec![point; copies],
            name: "fixed point".to_string(),
            method: None,
            backend,
            convergence: ConvergenceStatus::NotAssessed,
            selection: None,
            keys: None,
            treatment: TreatmentKind::PlugIn,
        })
    }

    /// How the cloud treats the parameters: a posterior, or one point.
    pub fn treatment(&self) -> TreatmentKind {
        self.treatment
    }

    /// Attach the chain-selection provenance (`--exclude-chains`) to the cloud.
    pub fn with_selection_info(mut self, info: Option<SubsetInfo>) -> Self {
        self.selection = info;
        self
    }

    /// Attach the per-draw posterior keys. Rejects a list that is not 1:1 with
    /// the cloud — an off-by-one here pairs draw *i*'s parameters with draw
    /// *i+1*'s inferred state and still produces a plausible band.
    pub fn with_keys(mut self, keys: DrawKeys) -> Result<Self, String> {
        if keys.per_draw.len() != self.draws.len() || keys.rows.len() != self.draws.len() {
            return Err(format!(
                "internal: {} posterior keys and {} draws.tsv rows for {} draws — the key \
                 lists must be 1:1 with the cloud",
                keys.per_draw.len(),
                keys.rows.len(),
                self.draws.len()
            ));
        }
        self.keys = Some(keys);
        Ok(self)
    }

    /// Each draw's `(chain, draw)` key + its method dir, when the cloud carries
    /// them.
    pub fn keys(&self) -> Option<&DrawKeys> {
        self.keys.as_ref()
    }

    /// The chain-selection provenance, when a selection was active.
    pub fn selection(&self) -> Option<&SubsetInfo> {
        self.selection.as_ref()
    }

    /// The draw cloud (read-only).
    pub fn draws(&self) -> &[IndexMap<String, f64>] {
        &self.draws
    }

    /// The draws a prediction replays, at most `cap` of them, as indices into
    /// the cloud in cloud order: [`subsample_by_chain`] over each draw's
    /// chain, or [`subsample_indices`] over the whole cloud when some draw
    /// carries no chain. Every engine picks its draws here, so the draws, their
    /// keys and their chains are picked by the same indices.
    pub(crate) fn subsample(&self, cap: usize) -> Vec<usize> {
        let chains: Option<Vec<usize>> =
            self.keys.as_ref().and_then(|k| k.per_draw.iter().map(|key| key.map(|(c, _)| c)).collect());
        match chains {
            Some(chains) => subsample_by_chain(&chains, cap),
            None => subsample_indices(self.draws.len(), cap),
        }
    }

    /// Number of draws — always ≥ 1.
    pub fn n_draws(&self) -> usize {
        self.draws.len()
    }
}

// ── The filterable-fit witness (the one-step horizon's type gate) ───────────

/// Proof that a fit's draws can drive a particle filter — the only constructor
/// is [`FilterableFit::from_posterior`], which gates on the backend. The
/// one-step producer takes this BY VALUE/reference, so it is unreachable for a
/// non-filterable (ODE / Gillespie) fit: the gate is in the type, not a runtime
/// `if` the caller can forget. Free-forward takes a plain [`PosteriorDraws`] and
/// runs on any backend; one-step requires this witness.
pub struct FilterableFit {
    /// Private — the only way in is `from_posterior`, which proves the backend
    /// is filterable. [`FilterableFit::draws`] reads it back out.
    draws: PosteriorDraws,
}

/// Why a fit's posterior draws cannot drive a particle filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotFilterable {
    /// ODE: deterministic given θ, so `p(x_t | y_{1:t-1}, θ) = δ(x_t(θ))` and
    /// the one-step predictive reduces to the observation model at the
    /// deterministic state — identical to free-forward. A separate one-step band
    /// would be a relabelled duplicate.
    Deterministic,
    /// Gillespie: not an inference backend, so a fit never has Gillespie draws.
    /// Handled for exhaustiveness only.
    NotAnInferenceBackend,
}

impl FilterableFit {
    /// Construct the witness iff the fit ran on a filterable (chain-binomial)
    /// backend. ODE / Gillespie are typed out via [`NotFilterable`].
    pub fn from_posterior(d: PosteriorDraws) -> Result<Self, NotFilterable> {
        use crate::args::types::ForwardBackend;
        match d.backend {
            ForwardBackend::ChainBinomial => Ok(FilterableFit { draws: d }),
            ForwardBackend::Ode => Err(NotFilterable::Deterministic),
            ForwardBackend::Gillespie => Err(NotFilterable::NotAnInferenceBackend),
        }
    }

    /// The posterior cloud this witness proves is filterable.
    pub fn draws(&self) -> &PosteriorDraws {
        &self.draws
    }
}

/// What a fit actually produced — resolved once, at the boundary, **by
/// artifact** (does the chosen method have a draws cloud?), not by method name.
#[derive(Debug, Clone)]
pub enum FitResult {
    /// A Bayesian method wrote a posterior draws cloud.
    Posterior(PosteriorDraws),
    /// No posterior draws cloud resolved for the chosen method — so there is no
    /// band to draw. Either a genuine optimizer method (IF2 / NLopt: one best
    /// point, no cloud) or a Bayesian sampler whose `draws.tsv` is not yet
    /// present (incomplete / still running). The method (when known) tells the
    /// two apart, so the refusal never mislabels a sampler an optimizer (gh#343).
    PointEstimate {
        method: Option<FitAlgorithm>,
        name: String,
        /// The backend the run's method ran on, when its view records it.
        backend: Option<crate::args::types::ForwardBackend>,
    },
}

impl FitResult {
    /// Map a fit to how a predictive would treat its parameters. The total
    /// match is where the safety property falls out: a `Posterior` fit's draws
    /// flow into `Posterior` treatment; a `PointEstimate` can only ever be
    /// `PlugIn`.
    pub fn into_treatment(self) -> ParamTreatment {
        match self {
            FitResult::Posterior(pd) => ParamTreatment::Posterior(pd),
            FitResult::PointEstimate { method: Some(m), name, backend } if m.is_optimizer() => ParamTreatment::Winner {
                method: m,
                name,
                backend: backend.unwrap_or(crate::args::types::ForwardBackend::ChainBinomial),
            },
            FitResult::PointEstimate { method, name, .. } => ParamTreatment::PlugIn { method, name },
        }
    }
}

// ── The output object ──────────────────────────────────────────────────────

/// The quantile bands for one logical stream, faceted by its index dimensions.
#[derive(Debug, Clone)]
pub struct StreamBands {
    /// Logical stream name (the data-source key).
    pub source: String,
    /// The dimensions this stream is stratified over, the artifact's key
    /// columns (`[]` for a national series).
    pub index_dims: Vec<String>,
    /// One row per `(time, stratum)`, pooled over every retained chain — the
    /// default band, and the only one without `--by-chain`.
    pub rows: Vec<BandRow>,
    /// `--by-chain` only: the same rows banded from ONE chain's draws, keyed by
    /// 0-based chain id and ordered by it. EMPTY without the flag, so the
    /// rendered file is byte-identical to the pooled-only path (gh#794).
    ///
    /// A per-chain band carries no `rhat_*` / `ess_*` cell: those compare
    /// chains, and one chain has nothing to compare against. The pooled row is
    /// where the comparison lives.
    pub per_chain: Vec<(usize, Vec<BandRow>)>,
}

/// One free-forward design cell: a sweep coordinate × scenario, with the banded
/// streams that cell produced. The sweep axis lives here (in `run_predict`'s
/// loop), NOT in the scenario-keyed [`PredictiveSink`] — a fresh sink runs per
/// sweep-point, and each `(scenario, accumulator)` it yields becomes one cell.
struct FreeForwardCell {
    /// This cell's sweep coordinate: `(param, value)` per swept parameter, in
    /// sorted-name order. EMPTY when no `--sweep`.
    sweep: Vec<(String, f64)>,
    /// The scenario name this cell ran under (`fitted` for the no-overlay row).
    scenario: String,
    /// The banded predictive streams for this cell.
    bands: Vec<StreamBands>,
}

/// One predictive cell: a time, its stratum (dim → level), and the quantiles
/// of `y_rep` across draws at that cell.
#[derive(Debug, Clone)]
pub struct BandRow {
    /// The time the row is labelled with, as the stream's data file labels
    /// it (the `time` column).
    pub time: f64,
    /// The end of what the row measures: the stop of its period, or its
    /// instant. Its lead is measured to this time.
    pub end: f64,
    /// What the row was predicted from.
    pub predicted_from: PredictedFrom,
    /// The part this row played in the fit (the `role` column).
    pub role: RowRole,
    /// `(dim, level)` pairs, aligned to the stream's `index_dims`.
    pub stratum: Vec<(String, String)>,
    /// Quantile values, aligned to [`QUANTILE_LEVELS`], of the row's
    /// predictive mixture conditional on survival.
    pub quantiles: Vec<f64>,
    /// How much of the row's mixture survived to it: the surviving mass and
    /// the particles (or trajectories) behind it.
    pub survival: crate::fit::mixture::Survival,
    /// R̂ / bulk-ESS of *this cell's* **latent expected value** across chains —
    /// "do the chains agree about the expected trajectory here?" (gh#794). The
    /// diagnostic to act on: it is the one an overdispersed observation model
    /// cannot dilute. `None` when the reduction was refused (see
    /// [`crate::fit::row_convergence::row_convergence`]).
    pub mean_conv: Option<crate::fit::row_convergence::RowConvergence>,
    /// R̂ / bulk-ESS of *this cell's* **predictive draws** across chains — "do the
    /// chains give the same predictive distribution?". Legitimate when the
    /// reported interval is genuinely dominated by irreducible observation
    /// noise, and the weaker of the two: the noise lands in the within-chain
    /// variance and pulls it toward 1.
    pub pred_conv: Option<crate::fit::row_convergence::RowConvergence>,
}

/// One observed series cell: a time, its stratum, the recorded value (`None`
/// for a hole — a scheduled-but-missing observation).
#[derive(Debug, Clone)]
pub struct ObservedRow {
    pub time: f64,
    pub stratum: Vec<(String, String)>,
    pub value: Option<f64>,
}


// ── Rendering the tidy artifact ────────────────────────────────────────────

/// One (scenario, condition) contribution to a `predictive/<stream>.tsv`: its
/// rows, plus the labels they carry (the scenario overlay axis, the request's
/// conditioning, the treatment, the quantity, the convergence, the draw
/// count). Stacking several of these under one header is how `camdl predict`
/// writes every scenario's free-forward rows plus the one-step rows into the
/// same file; the `scenario` and `condition` columns distinguish them.
pub struct PredictiveSection<'a> {
    /// Which chains this section's band was drawn from (gh#794). The `chain`
    /// column is emitted only when some section carries a
    /// [`ChainLabel::One`] — so a run without `--by-chain` has no such column
    /// and renders byte-identically, exactly as `sweep:<param>` appears only
    /// under `--sweep`.
    pub chain: ChainLabel,
    /// The overlay axis value: a scenario name, or `fitted` for the no-overlay
    /// (fitted-model) rows. ALWAYS present (the leading column), the way
    /// `condition`/`treatment` are.
    pub scenario: String,
    /// This cell's sweep coordinate: one `(param, value)` per swept parameter,
    /// in sorted-name order. EMPTY when no `--sweep` (and on the sweep-agnostic
    /// one-step section), so no `sweep:<param>` column is emitted and the header
    /// stays byte-identical to the no-sweep path.
    pub sweep: Vec<(String, f64)>,
    /// Whether the request that made the rows assimilated observations:
    /// `none` for free-forward rows, `filter` for one-step rows.
    pub condition: Conditioning,
    pub treatment: TreatmentKind,
    /// What the band is of.
    pub quantity: Quantity,
    pub convergence: ConvergenceStatus,
    pub n_draws: usize,
    pub rows: &'a [BandRow],
}

/// Render `predictive/<stream>.tsv`: `scenario | time | <dims…> | condition |
/// origin | lead | treatment | role | quantity | fit_rhat_max | fit_ess_min |
/// rhat_mean | ess_mean | rhat_pred | ess_pred | n_draws | q05 … q95`. Tidy,
/// plot-ready; the axes and the convergence channels are columns so a new
/// predictive cell — a new scenario, a new request, a new treatment — is more
/// rows, never new consumer code. Several [`PredictiveSection`]s (one per
/// (scenario, condition)) stack under the single header. `origin` and `lead`
/// are read off each row's [`PredictedFrom`]: the time it was predicted from,
/// and the end of what it measures minus that time.
///
/// Two convergence channels sit side by side and must not be confused (gh#794).
/// `fit_rhat_max`/`fit_ess_min` are the *producing method's* worst-parameter numbers,
/// constant down the file — provenance. `rhat_mean`/`ess_mean` and
/// `rhat_pred`/`ess_pred` describe *this row*: the first over the latent expected
/// value, the second over the predictive draws.
pub fn render_predictive_tsv_sections(
    index_dims: &[String],
    sections: &[PredictiveSection],
) -> String {
    // The swept parameter names for the `sweep:<param>` columns: taken from the
    // first section that declares any (all free-forward sections share them; the
    // sweep-agnostic one-step section has none). EMPTY when no `--sweep` → no
    // sweep columns → byte-identical header.
    let sweep_names: Vec<String> = sections
        .iter()
        .find(|s| !s.sweep.is_empty())
        .map(|s| s.sweep.iter().map(|(n, _)| n.clone()).collect())
        .unwrap_or_default();

    // The `chain` column exists only when a per-chain band is present
    // (`--by-chain`). Data-driven, like `sweep_names` above: no flag plumbed
    // into the renderer, and no column when there is nothing to put in it.
    let by_chain = sections.iter().any(|s| s.chain != ChainLabel::All);

    let mut out = String::new();
    // Header — `chain` leads when present (the outermost partition of the
    // draws: every other coordinate is nested inside it), then `scenario` (the
    // overlay axis), then the `sweep:<param>` columns, then everything else.
    if by_chain {
        out.push_str("chain\t");
    }
    out.push_str("scenario");
    for n in &sweep_names {
        out.push_str("\tsweep:");
        out.push_str(n);
    }
    out.push_str("\ttime");
    for d in index_dims {
        out.push('\t');
        out.push_str(d);
    }
    out.push_str(
        "\tcondition\torigin\tlead\ttreatment\trole\tquantity\tfit_rhat_max\tfit_ess_min\
         \trhat_mean\tess_mean\trhat_pred\tess_pred\tn_draws\tsurviving_mass\tn_particles\tn_live\tweights_reliable",
    );
    for (_, label) in QUANTILE_LEVELS {
        out.push('\t');
        out.push_str(label);
    }
    out.push('\n');

    for section in sections {
        let rhat = section.convergence.fit_rhat_max_cell();
        let ess = section.convergence.fit_ess_min_cell();
        let n = section.n_draws.to_string();
        let chain_cell = section.chain.as_cell();
        for row in section.rows {
            if by_chain {
                out.push_str(&chain_cell);
                out.push('\t');
            }
            out.push_str(&section.scenario);
            // This section's swept values, aligned to `sweep_names`. A section
            // with no sweep coordinate (the one-step rows) leaves each cell empty.
            for name in &sweep_names {
                out.push('\t');
                if let Some((_, v)) = section.sweep.iter().find(|(n, _)| n == name) {
                    out.push_str(&fmt_value(*v));
                }
            }
            out.push('\t');
            out.push_str(&fmt_time(row.time));
            for dim in index_dims {
                out.push('\t');
                out.push_str(level_for(&row.stratum, dim));
            }
            out.push('\t');
            out.push_str(section.condition.as_str());
            out.push('\t');
            out.push_str(&fmt_time(row.predicted_from.origin()));
            out.push('\t');
            out.push_str(&fmt_time(row.predicted_from.lead(row.end)));
            out.push('\t');
            out.push_str(section.treatment.label());
            out.push('\t');
            out.push_str(row.role.as_str());
            out.push('\t');
            out.push_str(section.quantity.as_str());
            out.push('\t');
            out.push_str(&rhat);
            out.push('\t');
            out.push_str(&ess);
            // The per-row channels (gh#794): the mean one first, because it is
            // the one to act on.
            use crate::fit::row_convergence::RowConvergence;
            out.push('\t');
            out.push_str(&RowConvergence::rhat_cell(row.mean_conv.as_ref()));
            out.push('\t');
            out.push_str(&RowConvergence::ess_cell(row.mean_conv.as_ref()));
            out.push('\t');
            out.push_str(&RowConvergence::rhat_cell(row.pred_conv.as_ref()));
            out.push('\t');
            out.push_str(&RowConvergence::ess_cell(row.pred_conv.as_ref()));
            out.push('\t');
            out.push_str(&n);
            out.push('\t');
            out.push_str(&fmt_value(row.survival.surviving_mass));
            out.push('\t');
            out.push_str(&row.survival.n_particles.to_string());
            out.push('\t');
            out.push_str(&row.survival.n_live.to_string());
            out.push('\t');
            out.push_str(row.predicted_from.weights().reliable_cell());
            for q in &row.quantiles {
                out.push('\t');
                out.push_str(&fmt_value(*q));
            }
            out.push('\n');
        }
    }
    out
}


/// Render `observed/<stream>.tsv`: `time | <dims…> | value`. The observed half
/// of the panel — a derived series in the same tidy keys as `predictive`, so a
/// panel renders from a join on `(time, <dims>)`. Holes render as an empty
/// `value` cell (scheduled but not observed), distinct from an observed zero.
pub fn render_observed_tsv(index_dims: &[String], rows: &[ObservedRow]) -> String {
    let mut out = String::new();
    out.push_str("time");
    for d in index_dims {
        out.push('\t');
        out.push_str(d);
    }
    out.push_str("\tvalue\n");
    for row in rows {
        out.push_str(&fmt_time(row.time));
        for dim in index_dims {
            out.push('\t');
            out.push_str(level_for(&row.stratum, dim));
        }
        out.push('\t');
        // A `None` leaves the cell empty — that is how a hole is written.
        if let Some(v) = row.value {
            out.push_str(&fmt_value(v));
        }
        out.push('\n');
    }
    out
}

fn level_for<'a>(stratum: &'a [(String, String)], dim: &str) -> &'a str {
    stratum
        .iter()
        .find(|(d, _)| d == dim)
        .map(|(_, l)| l.as_str())
        .unwrap_or("")
}

/// Write a tidy file, creating parent directories. Returns the path written.
pub fn write_tsv(dir: &Path, sub: &str, stream: &str, content: &str) -> Result<PathBuf, String> {
    let d = dir.join(sub);
    std::fs::create_dir_all(&d).map_err(|e| format!("cannot create {}: {e}", d.display()))?;
    let path = d.join(format!("{stream}.tsv"));
    let mut f = std::fs::File::create(&path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    f.write_all(content.as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(path)
}

// ── Schema lookup: leaf → (logical stream, index dims) ─────────────────────

/// Look up a logical stream's index dimensions from the run schema, falling
/// back to the dims present on the leaf strata if the schema is absent.
pub fn index_dims_for(schema: Option<&ObsSchema>, source: &str, leaf_dims: &[String]) -> Vec<String> {
    schema
        .and_then(|s| s.streams.iter().find(|d| d.name == source))
        .map(|d| d.index_dims.clone())
        .unwrap_or_else(|| leaf_dims.to_vec())
}

// ── Resolving a fit into a FitResult, by artifact ──────────────────────────

impl FitResult {
    /// Resolve a fit results directory into a [`FitResult`] — by artifact.
    /// A method that wrote a `draws.tsv` → [`FitResult::Posterior`]; an
    /// optimizer-only fit (no cloud) → [`FitResult::PointEstimate`]; nothing
    /// resolvable → the resolver's actionable error.
    ///
    /// `selection` (`--exclude-chains`) is applied to the cloud through the
    /// draws authority ([`PosteriorDrawsRef::load_params_with_info`]) — the one
    /// place a chain filter meets a cloud — and its provenance is carried onto
    /// the returned [`PosteriorDraws`].
    ///
    /// `run_dir` is where the run is read from — a named leaf, or `segment`
    /// itself — and `segment` is the problem folder whose sidecar names the
    /// estimated parameters.
    pub fn resolve(
        out: &crate::out::Out,
        segment: &Path,
        run_dir: &Path,
        selection: Option<ChainSelection>,
    ) -> Result<FitResult, String> {
        let seg_str = run_dir.to_str().ok_or("fit path is not valid UTF-8")?;
        match posterior_draws::resolve_posterior_draws(seg_str, None) {
            Ok(pref) => {
                let pref = pref.with_selection(selection);
                // Keyed, not param-only: the `(chain, draw)` key locates the
                // draw's saved smoothing path, and building both out of ONE
                // pass over the same rows is what keeps them paired (gh#722).
                let (rows, sel_info) = pref.load_keyed_with_info()?;
                let mut draws: Vec<IndexMap<String, f64>> = Vec::with_capacity(rows.len());
                let mut keys: Vec<Option<(usize, usize)>> = Vec::with_capacity(rows.len());
                let mut cloud_rows: Vec<usize> = Vec::with_capacity(rows.len());
                for r in rows {
                    cloud_rows.push(r.row);
                    keys.push(match (r.chain, r.draw) {
                        (Some(c), Some(d)) => Some((c, d)),
                        _ => None,
                    });
                    draws.push(r.params.into_iter().collect());
                }
                let method_dir = pref
                    .draws_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| run_dir.to_path_buf());
                // Convergence for the band. With NO chain selection this is the
                // method's stored full-cloud summary. With `--exclude-chains`
                // active the stored summary describes the WHOLE cloud (including
                // the dropped chains), so it must not label a subset band — a
                // band drawn from the clean chains would carry a "did not
                // converge" verdict about a subset that did. Recompute R̂ / ESS
                // over the RETAINED chains through the same seam `fit summary`
                // uses, so the two agree on the same fit + selection (gh#409).
                let convergence = match &pref.chain_selection {
                    Some(sel) => subset_convergence(segment, &pref.draws_path, sel)?,
                    None => read_convergence(out, &method_dir, pref.method),
                };
                // Replay on the SAME backend the method ran on; default only when
                // a bare method dir was passed (no fit view to read it from).
                let backend = pref
                    .backend
                    .map(crate::args::types::ForwardBackend::from)
                    .unwrap_or(crate::args::types::ForwardBackend::ChainBinomial);
                Ok(FitResult::Posterior(
                    PosteriorDraws::new(
                        draws,
                        pref.name,
                        pref.method,
                        backend,
                        convergence,
                    )?
                    .with_selection_info(sel_info)
                    .with_keys(DrawKeys { method_dir, per_draw: keys, rows: cloud_rows })?,
                ))
            }
            // No cloud: classify as a point-estimate fit, naming the method
            // the refusal is about. Only `NoPosterior` means that; any other
            // failure — a leaf refused for counting its chains from 1
            // (gh#990) among them — is the answer, not a reason to reclassify.
            Err(posterior_draws::PosteriorDrawsError::Other(e)) => Err(e),
            Err(posterior_draws::PosteriorDrawsError::NoPosterior(e)) => {
                // `run_dir` is one run (`resolve_fit_run`), so the view holds
                // one leaf; more than one is never resolved by picking.
                if let Some(view) = crate::fit::fit_view::FitView::read(run_dir) {
                    match view.methods.as_slice() {
                        [s] => {
                            return Ok(FitResult::PointEstimate {
                                method: Some(s.method),
                                name: s.method.as_str().to_string(),
                                backend: Some(crate::args::types::ForwardBackend::from(s.backend)),
                            })
                        }
                        [] => {}
                        several => {
                            let list: Vec<String> = several.iter()
                                .map(|s| format!("  {} {}", s.method.as_str(), s.method_dir.display()))
                                .collect();
                            return Err(format!(
                                "{} holds {} runs and this reads one; pass the run's directory:\n{}",
                                run_dir.display(), several.len(), list.join("\n")));
                        }
                    }
                }
                Err(e)
            }
        }
    }
}

/// Read a Bayesian method's convergence summary (`<algorithm>_summary.json`):
/// `max` over its R̂ map, and the min-parameter ESS **through the shared
/// classification** ([`min_ess_over`]) rather than a bare fold. Returns
/// [`ConvergenceStatus::NotAssessed`] when no summary or no R̂ is present (a
/// single-chain method), so a band is never silently "converged".
#[expect(clippy::disallowed_methods, reason = "reads a method's summary JSON from the `fit_store::RunFiles` copy of the stored run the prediction is made from")]
fn read_convergence(out: &crate::out::Out, method_dir: &Path, method: Option<FitAlgorithm>) -> ConvergenceStatus {
    // Chains that began at one point agree by construction; the leaf's R̂
    // is not a verdict (proposal 2026-09-08, §3.4), so the band carries no
    // number — the same demotion `fit summary` applies.
    // An unreadable fit_state.toml is not assessed either: never "converged".
    if !matches!(crate::fit::method_result::point_start(method_dir), Ok(None)) {
        return ConvergenceStatus::NotAssessed;
    }
    let try_read = |name: &str| -> Option<ConvergenceStatus> {
        let bytes = std::fs::read(method_dir.join(name)).ok()?;
        let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        // gh#728: a summary of another vintage holds `rhat` and `ess` keys
        // that are different estimators under the same names, so labelling a
        // band with them would be labelling something else. Say so once and
        // report the band as not assessed rather than carrying the number.
        if let Err(why) = crate::run_meta::check_fit_summary_schema(&v, name) {
            out.say(format_args!("warning: {why}"));
            return None;
        }
        // Reduce through the SAME classification `fit summary` uses, over the
        // same per-parameter type, read by the same reader, so a band and the
        // summary cannot disagree about one fit (gh#409). A stored summary is
        // just another producer of that map.
        let maps = crate::fit::method_result::ConvergenceMaps::read(&v);
        let diag = PosteriorDiagnostics {
            per_param: maps.per_param(),
            n_samples: 0,
            thin: 1,
            wall_time_secs: None,
            n_chains: 0,
            frozen_chains: maps.frozen_chains(),
            chain_logliks: None,
        };
        match diag.max_rhat_status() {
            MaxRhat::Reported(rhat_max) => Some(ConvergenceStatus::Reported {
                rhat_max,
                ess_min: diag.min_ess().unwrap_or(f64::NAN),
            }),
            _ => None,
        }
    };
    // Each method reads its OWN `<algorithm>_summary.json` via the naming seam —
    // no cross-name fallback. A missing summary (an unnamed method dir, or a
    // pre-rename mh fit that stored `pmmh_summary.json`) is NotAssessed, never
    // read under a sibling's name. The mh-summary rename is a clean break: a fit
    // produced before it must be re-run to be assessed here.
    method
        .map(|m| m.summary_filename())
        .as_deref()
        .and_then(try_read)
        .unwrap_or(ConvergenceStatus::NotAssessed)
}

/// Recompute a band's convergence over the RETAINED chains of a
/// `--exclude-chains` selection, so a chain-subset predictive band is labelled
/// with the R̂ / ESS of the subset it was drawn from — never the stored
/// full-cloud summary (which includes the dropped chains). Uses the ONE shared
/// recompute seam ([`crate::chain_selection::recompute_subset_diagnostics`] →
/// `runner::compute_rhat_ess` over the same `apply_keyed` filter) that
/// `fit summary --exclude-chains` uses, so the two agree on the same fit +
/// selection (gh#409).
///
/// Scores every param column (`None`); fixed columns yield a non-finite R̂ / ESS
/// that the `max` / `min` skip. Reduces to max R̂ / min ESS the same way
/// [`crate::fit::method_result::PosteriorDiagnostics::max_rhat`] /
/// [`min_ess`](crate::fit::method_result::PosteriorDiagnostics::min_ess) do —
/// [`ConvergenceStatus::NotAssessed`] when no param has a finite R̂ (e.g. a
/// single retained chain), rather than a falsely-converged band.
fn subset_convergence(
    segment: &Path,
    draws_path: &Path,
    selection: &ChainSelection,
) -> Result<ConvergenceStatus, String> {
    // The ESTIMATED parameter names, from the fit's own sidecar. `draws.tsv`
    // also carries the model's pinned parameters, constant by construction, and
    // scoring those and dropping the non-finite results is what hid a FROZEN
    // estimated parameter behind the same filter that legitimately hides a
    // pinned one. Without the sidecar the two cannot be told apart, so the band
    // says "not assessed" rather than inventing a verdict.
    let Some(estimated) = crate::run_meta::read_fit_sidecar(segment)?.map(|s| s.estimated) else {
        return Ok(ConvergenceStatus::NotAssessed);
    };
    // A subset of chains that began at one point still began at one point.
    if let Some(leaf) = draws_path.parent() {
        // An unreadable fit_state.toml is not assessed either.
        if !matches!(crate::fit::method_result::point_start(leaf), Ok(None)) {
            return Ok(ConvergenceStatus::NotAssessed);
        }
    }
    let sub =
        crate::chain_selection::recompute_subset_diagnostics(draws_path, selection, &estimated)?;

    // Reduce through the SAME classification `fit summary` uses, so the two
    // cannot disagree about one fit + selection (gh#409). A band whose R̂ is
    // unassessable — a sampler failure, not a missing number — carries no
    // number rather than the max over the parameters that happened to work.
    let diag = crate::fit::method_result::PosteriorDiagnostics {
        per_param: sub.per_param.clone(),
        n_samples: sub.n_samples,
        thin: 1,
        wall_time_secs: None,
        n_chains: sub.n_chains,
        frozen_chains: Some(sub.frozen_chains.clone()),
        chain_logliks: None,
    };
    match diag.max_rhat_status() {
        score::convergence::MaxRhat::Reported(rhat_max) => {
            Ok(ConvergenceStatus::Reported {
                rhat_max,
                ess_min: diag.min_ess().unwrap_or(f64::NAN),
            })
        }
        _ => Ok(ConvergenceStatus::NotAssessed),
    }
}

// ── The engine sink: sample y_rep per draw on the emission grid ────────────

/// One scenario's accumulated free-forward output: the per-`(leaf, time)`
/// `y_rep` samples across that scenario's draws, plus the per-draw quantity
/// values and the trajectory snapshot grid. The engine runs every draw of one
/// scenario before the next (scenario is the outermost loop), so a cell merges
/// into its scenario's accumulator keyed by [`crate::engine::CellSpec::scenario`].
struct ScenarioAccum {
    /// `samples[leaf][time_idx]` = the `y_rep` values across this scenario's draws.
    samples: Vec<Vec<Vec<f64>>>,
    /// `means[leaf][time_idx]` = `E[y | x_t, θ]` for the *same* draws, in the same
    /// order — the latent expected value the observation distribution is centred
    /// on, before observation noise. The operand of `rhat_mean` (gh#794): an R̂
    /// over `samples` buries the chains' disagreement in the observation noise.
    means: Vec<Vec<Vec<f64>>>,
    /// The chain each accumulated draw came from, pushed once per merged cell so
    /// it is positionally aligned with `samples`/`means`/`quant_draws` by
    /// construction rather than by re-deriving the subsample stride (gh#794).
    draw_chain: crate::fit::row_convergence::ChainOfDraw,
    /// One inner `Vec` per draw: each quantity leaf's value, in
    /// `model.quantities` order. Empty when the model declares no quantities.
    quant_draws: Vec<Vec<sim::quantity::QuantityResult>>,
    /// The trajectory snapshot times, captured once per scenario (every draw
    /// shares the output cadence) — the time axis a series quantity bands against.
    quant_times: Vec<f64>,
    /// Draws in this scenario whose saved smoothing path was opened — the
    /// denominator an in-window `value_at` band is actually over (gh#722). The
    /// forkable subset is REPORTED, never silently substituted.
    n_conditioned: usize,
    /// `log_liks[leaf][time_idx]`: under a score, each draw's observation log
    /// density of the row's observed value at the state its `y_rep` was drawn
    /// from, aligned with `samples`; empty where no value is scored.
    log_liks: Vec<Vec<Vec<f64>>>,
}

/// What a score binds into the free-forward sink: per leaf (in
/// `model.observations` order), per emitted time, the observed value scored
/// there and the auxiliary columns its density reads; `None` where no
/// outcome is known.
#[derive(Clone)]
struct FreeForwardOutcomes {
    observed: Vec<Vec<Option<(f64, Vec<(String, f64)>)>>>,
}

/// Does this design cell read its in-window `value_at` quantities off the
/// smoothing path (gh#722)? The ONE rule — the sink construction and the
/// manifest tag both fold through it, so the artifact cannot claim one object
/// while the number came from another.
///
/// Three conditions: the fit carries per-draw path locators at all; the cell is
/// the arm the smoothing path belongs to (the no-overlay `fitted` arm — see
/// [`ConditionedSource::scenario`]); and no sweep value overrides a parameter,
/// which would make the cell replay a different model too.
///
/// Deliberately NOT conditioned on `n_saved > 0`: a fit that saved no path
/// still routes, and every draw then censors. That is the loud, empty band the
/// caller has already announced — not a quiet fall back to the replay.
fn conditioned_here(
    saved: &Option<SavedPaths>,
    conditioned_scenario: &Option<String>,
    sweep_pt: &[(String, f64)],
    scenario: &str,
) -> bool {
    saved.is_some()
        && conditioned_scenario.as_deref() == Some(scenario)
        && sweep_pt.is_empty()
}

/// What the free-forward sink reads a [`sim::quantity::QuantityPath::Smoothed`]
/// quantity off (gh#722). `None` on the sink ⇒ no conditioned read is in play
/// for this design cell and every quantity folds the replay, unchanged.
struct ConditionedSource {
    /// The scenario whose cells read conditioned. Only the no-overlay `fitted`
    /// arm qualifies: a scenario or a sweep point replays a DIFFERENT model,
    /// and the smoothing path was inferred under the fitted one — there is no
    /// conditioned path for a counterfactual, and reusing the fitted one would
    /// print the same number under every arm.
    scenario: String,
    /// Per free-forward draw index (`CellSpec::point_idx`, which indexes the
    /// subsample the engine was handed): the `(chain, draw)` key of its saved
    /// path, `None` when that draw is outside the forkable subset.
    per_draw: Vec<Option<(usize, usize)>>,
    /// Every path `per_draw` names, keyed by `(chain, draw)`, read up front —
    /// ONE pass per `chain_<N+1>/trajectories.tsv`, not one per draw (see
    /// [`ConditionedSource::load`]).
    paths: std::collections::HashMap<(usize, usize), sim::Trajectory>,
}

impl ConditionedSource {
    /// Read every saved path this design cell will need, one pass per chain
    /// file.
    ///
    /// The reporting configuration is hundreds of posterior draws over a
    /// handful of chains, and a `trajectories.tsv` at substep resolution is
    /// large. Reading it per draw is `n_draws × file_size`: 300 draws over a
    /// 190 MB fixture took 35 s of pure re-scanning. Grouping the keys by the
    /// file that holds them makes it `n_chains × file_size`.
    ///
    /// The cost is peak memory: the forkable subset's paths are resident at
    /// once rather than one at a time. That is the same shape as what the
    /// engine already does — `run_job` collects every cell's forward trajectory
    /// before the merge phase — but not the same size, because a saved
    /// smoothing path is at SUBSTEP resolution while a forward trajectory is at
    /// the output cadence. Order of magnitude: the parsed paths run about
    /// twice the on-disk size of the `trajectories.tsv` files they came from.
    /// If that ever binds, the fix is to stream chain by chain (the merge phase
    /// is in canonical `point_idx` order, and a PGAS cloud is chain-major), not
    /// to go back to reading the file once per draw.
    fn load(
        scenario: String,
        per_draw: Vec<Option<(usize, usize)>>,
        method_dir: &Path,
        model: &ir::Model,
    ) -> Result<Self, String> {
        // No incidence columns: only STATE quantities route to the smoothing
        // path, and requiring `inc_<stream>` here would refuse a file that has
        // none.
        let columns = io::trajectories::TrajColumnSpec::from_model(model, &[]);
        // Group the keys by the file that holds them: the in-file `chain` key
        // is the number of the `chain_N/` directory (gh#990).
        let mut by_chain: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for key in per_draw.iter().flatten() {
            by_chain.entry(key.0).or_default().push(*key);
        }
        let mut paths = std::collections::HashMap::new();
        for (chain, keys) in by_chain {
            let traj_path = ChainIndex(chain).dir_in(method_dir).join("trajectories.tsv");
            let read = io::trajectories::read_trajectories(&traj_path, &columns, &keys)
                .map_err(|e| {
                    format!(
                        "reading the smoothing paths of chain {chain} to evaluate a \
                         quantity anchored inside the observed record: {e}"
                    )
                })?;
            // The `inc_<stream>` sidecar is empty by construction here (no
            // incidence columns requested); the state path is the operand.
            paths.extend(read.into_iter().map(|(k, (traj, _inc))| (k, traj)));
        }
        Ok(ConditionedSource { scenario, per_draw, paths })
    }
}

/// A [`RunSink`] that samples `y_rep` for every fit leaf on its emission grid,
/// for each draw (= cell), accumulating per `(scenario, leaf, time)` across
/// draws. The quantile reduction runs per scenario after all cells merge.
struct PredictiveSink {
    compiled: std::sync::Arc<sim::CompiledModel>,
    /// The horizon the model *declares* (`simulate { to }`, resolved). The
    /// emission grid may run past it — a forecast row whose declared period
    /// closes beyond the horizon has a snapshot recorded at that close
    /// (`required_output_times` on the job) — but `quantities {}` is reported
    /// over the declared window, so the evaluator reads a trajectory cut back
    /// to this time. Equal to the trajectory's own end whenever nothing was
    /// extended, and then the cut is not taken at all.
    quantity_t_end: f64,
    /// Snapshots predict asked for that the model's declared output schedule
    /// does not record (`required_output_times` on the job). They exist so the
    /// observation projection can read a row's boundaries; `quantities {}` is
    /// reported on the declared output grid, so the evaluator reads the replay
    /// with these removed (their interval flows folded into the next recorded
    /// snapshot, which keeps every cumulative flow it reads unchanged). Empty
    /// when nothing was added, and then no copy is taken.
    extra_snapshot_times: Vec<f64>,
    /// Per leaf (in `model.observations` order): the times to emit at — the
    /// leaf's observation times, then (gh#696) the forecast times continuing
    /// its cadence to the model horizon. NOT the observed-data axis: `last_obs`
    /// anchors are resolved off the observation times alone.
    leaf_times: Vec<Vec<f64>>,
    /// Per leaf, per time (aligned with the OBSERVED prefix of `leaf_times`,
    /// which is why the forecast tail is only ever built for a leaf whose
    /// likelihood reads no data column): the observed auxiliary
    /// columns carried forward into the predictive draw (a data-supplied
    /// binomial denominator `n = n_examined`). Empty inner vec = no aux at that
    /// obs time (the likelihood's denominator then resolves data-free).
    leaf_aux: Vec<Vec<Vec<(String, f64)>>>,
    /// Per leaf, per emitted time (aligned 1:1 with `leaf_times`): what the
    /// row covers — the observed rows per the stream's bound declaration, the
    /// forecast tail per the same declaration continued. The likelihood scored
    /// exactly these periods, so the predictive's first bin opens where the
    /// likelihood's did (gh#702) and never reads the warm-up (gh#833).
    leaf_coverages: Vec<Vec<(f64, score::trace::Coverage)>>,
    /// The generated-quantities evaluator, `Some` iff the model declares a
    /// `quantities {}` block. Composed alongside the obs-sample accumulator (same
    /// draw, same params) — not a second [`RunSink`]. Held behind an `Arc` so a
    /// fresh sink per sweep-point shares the one evaluator without rebuilding it.
    quant_eval: Option<std::sync::Arc<sim::quantity::QuantityEvaluator>>,
    /// The run's resolved observation window — the two ends of `leaf_times`,
    /// folded once by the caller so every consumer in this command (here and the
    /// contrast reducer) anchors `value_at` to the same pair.
    obs_anchors: Option<sim::quantity::ObsAnchorTimes>,
    /// Where an in-window `value_at` is read from (gh#722). `Some` only when
    /// the model declares one AND this sink's design cell is the no-overlay
    /// fitted arm.
    conditioned: Option<ConditionedSource>,
    /// Per free-forward draw index (`CellSpec::point_idx`, which indexes the
    /// subsample the engine was handed): the chain that draw came from, `None`
    /// when the cloud's `draws.tsv` carries no chain column. The partition every
    /// per-row R̂ reduces over (gh#794).
    chain_of_point: Vec<Option<usize>>,
    /// The binomial sampler the fit ran (D78): `y_rep`'s binomial draws use it,
    /// as the replay's transitions do.
    binomial: sim::rng::BinomialAlgorithm,
    /// Scenario name → its accumulator. Insertion order (= the engine's canonical
    /// `scenario → point → rep` order, scenario outermost) is preserved so the
    /// rendered files list scenarios in CLI order.
    by_scenario: IndexMap<String, ScenarioAccum>,
    /// A score's outcomes; `None` for `camdl predict`. Reading them draws no
    /// random number, so the `y_rep` draws are the same with or without.
    outcomes: Option<FreeForwardOutcomes>,
}

impl PredictiveSink {
    /// Get (or lazily create) the accumulator for `scenario`, sized to the leaf
    /// cadence.
    fn accum_for(&mut self, scenario: &str) -> &mut ScenarioAccum {
        let leaf_times = &self.leaf_times;
        self.by_scenario.entry(scenario.to_string()).or_insert_with(|| ScenarioAccum {
            samples: leaf_times.iter().map(|ts| vec![Vec::new(); ts.len()]).collect(),
            means: leaf_times.iter().map(|ts| vec![Vec::new(); ts.len()]).collect(),
            draw_chain: crate::fit::row_convergence::ChainOfDraw::default(),
            quant_draws: Vec::new(),
            quant_times: Vec::new(),
            n_conditioned: 0,
            log_liks: leaf_times.iter().map(|ts| vec![Vec::new(); ts.len()]).collect(),
        })
    }
}

impl crate::engine::RunSink for PredictiveSink {
    fn merge_cell(&mut self, cell: &crate::engine::CellResult) -> Result<(), String> {
        let model = cell.model();
        // The cell's parameter vector for the observation sampler. Load-bearing on
        // TWO axes: (1) it must read the DRAW's parameters (e.g. an estimated
        // reporting rate), so the posterior predictive carries observation-
        // parameter uncertainty; (2) it must read the SCENARIO's overlay (e.g.
        // `set = { rho = 0.3 }`), so a counterfactual that changes an
        // observation-only parameter actually shifts the predictive bands. The
        // engine resolved BOTH into `cell.model().parameters` (the scenario via
        // `apply_scenario_filter`/`params_resolver`, the draw via the cell's
        // point_overrides), so we read the resolved values from there — the single
        // source of truth — rather than re-deriving from default_params + the draw
        // (which would silently drop the scenario overlay, identical bands across
        // scenarios for an obs-only parameter).
        let mut params = self.compiled.default_params.clone();
        for p in &model.parameters {
            if let (Some(&idx), Some(v)) =
                (self.compiled.param_index.get(p.name.as_str()), p.value.resolved_value())
            {
                params[idx] = v;
            }
        }
        // Capture the per-draw y_sim per stream for `observations.<stream>`
        // quantities — the SAME draws the predictive output uses, no redraw.
        // Skip the capture entirely when only state quantities are present.
        let want_obs = self
            .quant_eval
            .as_ref()
            .is_some_and(|e| e.references_observations());
        let mut obs_set =
            sim::quantity::ObsSeriesSet { streams: std::collections::HashMap::new() };
        let mut obs_rng = sim::rng::StatefulRng::new(cell.spec.obs_seed).with_binomial(self.binomial);
        // Sample y_rep into a per-leaf scratch first, then commit into this
        // cell's scenario accumulator (so the borrow of `self.compiled` /
        // `self.quant_eval` does not overlap the `&mut self` accumulator borrow).
        let scenario_name = cell.spec.scenario.name().to_string();
        let mut leaf_y: Vec<Vec<f64>> = vec![Vec::new(); model.observations.len()];
        // The *same* draws' latent expected values, `E[y | x_t, θ]` before
        // observation noise (gh#794). Accumulated beside `leaf_y` so the two are
        // the same draw at the same time with the same resolved parameters.
        let mut leaf_mean: Vec<Vec<f64>> = vec![Vec::new(); model.observations.len()];
        // Under a score: `(time index, log density)` of each scored row.
        let mut leaf_ll: Vec<Vec<(usize, f64)>> = vec![Vec::new(); model.observations.len()];
        for (si, obs_ir) in model.observations.iter().enumerate() {
            let times = &self.leaf_times[si];
            if times.is_empty() {
                continue;
            }
            let sampler = sim::inference::obs_model::compile_obs_try_sample_pf(
                obs_ir,
                self.compiled.clone(),
                &params,
            ).map_err(|e| e.to_string())?;
            // Consumes no RNG, so it cannot perturb the paired-seed replay the
            // sampler above drives.
            let meaner = sim::inference::obs_model::compile_obs_mean_pf(
                obs_ir,
                self.compiled.clone(),
                &params,
            ).map_err(|e| e.to_string())?;
            // Each row is projected over the period the LIKELIHOOD scored it
            // over — the stream's declared coverage — so the first bin opens
            // where the likelihood's did, not at the model origin (gh#702).
            let proj_rows = crate::project_stream_rows(
                &cell.traj, obs_ir, model, &self.leaf_coverages[si], self.compiled.eval,
            )?;
            let leaf_aux = &self.leaf_aux[si];
            let scored_at: Vec<f64> = self.leaf_coverages[si].iter()
                .map(|&(t, cov)| match cov {
                    score::trace::Coverage::Interval { stop, .. } => stop,
                    score::trace::Coverage::Instant
                    | score::trace::Coverage::Unrecorded => t,
                })
                .collect();
            let density = match &self.outcomes {
                Some(o) if o.observed[si].iter().any(Option::is_some) => Some(
                    sim::inference::obs_model::compile_obs_loglik_pf(obs_ir, self.compiled.clone(), &params)
                        .map_err(|e| e.to_string())?,
                ),
                _ => None,
            };
            let mut stream_vals: Vec<f64> = Vec::with_capacity(times.len());
            let mut stream_means: Vec<f64> = Vec::with_capacity(times.len());
            for (ti, &at) in scored_at.iter().enumerate() {
                let snap = crate::snap_at(&cell.traj, at);
                let aux: &[(String, f64)] = leaf_aux.get(ti).map(|v| v.as_slice()).unwrap_or(&[]);
                let proj_val = proj_rows.projected_at(ti);
                let obs_flows = proj_rows.obs_flows_at(ti);
                let y = sampler(proj_val, obs_flows, at, &snap.int_state.counts, aux, &mut obs_rng)
                    .map_err(|undef| {
                        let is_flow = matches!(
                            obs_ir.projection,
                            ir::observation::Projection::FlowRatio { .. }
                                | ir::observation::Projection::FlowBindings { .. }
                        );
                        let hint = sim::inference::obs_model::flow_ratio_undefined_hint(is_flow, undef.value);
                        format!(
                            "free-forward predictive draw for stream '{}' at t = {} is undefined ({undef}){hint}",
                            obs_ir.name, times[ti]
                        )
                    })?;
                stream_vals.push(y);
                stream_means.push(meaner(proj_val, obs_flows, at, &snap.int_state.counts, aux));
                if let (Some(density), Some(o)) = (&density, &self.outcomes) {
                    if let Some((y_obs, y_aux)) = &o.observed[si][ti] {
                        leaf_ll[si].push((ti, density(*y_obs, proj_val, obs_flows, at, &snap.int_state.counts, y_aux)));
                    }
                }
            }
            if want_obs {
                // Key by the stream's declared `name` — what `observations.<name>`
                // in the DSL references (v1.1 is unstratified, so name == base).
                // Each draw is named by its row's label, as the predictive
                // table names it (which time names a row: D69).
                obs_set.streams.insert(obs_ir.name.clone(), (times.clone(), stream_vals.clone()));
            }
            leaf_y[si] = stream_vals;
            leaf_mean[si] = stream_means;
        }

        // gh#722: a quantity anchored at or before `last_obs` is read off this
        // draw's CONDITIONED smoothing path, not off the replay above. Only the
        // no-overlay fitted arm has one (see [`ConditionedSource::scenario`]),
        // and only the forkable subset of draws — a draw outside it censors
        // rather than silently borrowing the replay's answer. The paths were
        // all read up front (`ConditionedSource::load`), so this is a lookup,
        // not a scan of the chain's `trajectories.tsv`.
        let conditioned_path: Option<&sim::Trajectory> = match &self.conditioned {
            Some(src) if src.scenario == scenario_name => {
                match src.per_draw.get(cell.spec.point_idx).copied().flatten() {
                    Some((chain, draw)) => Some(src.paths.get(&(chain, draw)).ok_or_else(
                        || {
                            format!(
                                "internal: the smoothing path for (chain {chain}, draw \
                                 {draw}) was not among the paths read for this run — the \
                                 preloaded set must cover every keyed draw"
                            )
                        },
                    )?),
                    None => None,
                }
            }
            _ => None,
        };
        let conditioned = match (&self.conditioned, &conditioned_path) {
            (Some(src), _) if src.scenario != scenario_name => {
                sim::quantity::ConditionedRead::Off
            }
            (Some(_), Some(p)) => sim::quantity::ConditionedRead::Saved(p),
            (Some(_), None) => sim::quantity::ConditionedRead::NotSaved,
            (None, _) => sim::quantity::ConditionedRead::Off,
        };
        let read_conditioned = matches!(conditioned, sim::quantity::ConditionedRead::Saved(_));

        // Generated quantities: fold this draw's trajectory + the just-drawn y_sim
        // into its per-quantity values, using the SAME resolved params + draws as
        // the predictive output above. The `value_at` anchors are the two ends of
        // the OBSERVED data axis — the min and max over the leaves' observation
        // times, which predict carries for the predicted-vs-observed join.
        //
        // The emission grid may have been widened past the *declared* horizon so
        // that a forecast row's closing boundary is a recorded snapshot. That
        // widening is bookkeeping for the observation projection alone: a
        // quantity is reported over the window `simulate { to }` declares, so a
        // series must not gain a row past it and a reduction (a `max`, a first
        // crossing) must not see a day the model does not declare. Cut the
        // replay back before the evaluator reads it — a clone taken only when
        // the grid actually ran past the horizon and the model declares
        // quantities at all, so the ordinary predict pays nothing.
        let quant_traj: Option<sim::Trajectory> = match self.quant_eval {
            Some(_) => {
                let keep = cell
                    .traj
                    .snapshots
                    .iter()
                    .take_while(|s| s.t <= self.quantity_t_end + crate::OBS_SNAP_EPS)
                    .count();
                let has_extra = cell.traj.snapshots[..keep].iter().any(|s| {
                    self.extra_snapshot_times
                        .iter()
                        .any(|e| (e - s.t).abs() <= crate::OBS_SNAP_EPS)
                });
                if has_extra {
                    Some(declared_grid_replay(&cell.traj, keep, &self.extra_snapshot_times))
                } else {
                    (keep < cell.traj.snapshots.len()).then(|| {
                        let mut cut = cell.traj.clone();
                        cut.snapshots.truncate(keep);
                        cut
                    })
                }
            }
            None => None,
        };
        let quant_traj: &sim::Trajectory = quant_traj.as_ref().unwrap_or(&cell.traj);
        let quant_results = self.quant_eval.as_ref().map(|eval| {
            eval.eval_draw(
                &params,
                quant_traj,
                conditioned,
                &self.compiled,
                Some(&obs_set),
                self.obs_anchors,
            )
        });
        let snapshot_times: Vec<f64> = if quant_results.is_some() {
            quant_traj.snapshots.iter().map(|s| s.t).collect()
        } else {
            Vec::new()
        };

        // Commit into the cell's scenario accumulator.
        let chain_of_this_draw =
            self.chain_of_point.get(cell.spec.point_idx).copied().flatten();
        let acc = self.accum_for(&scenario_name);
        acc.draw_chain.0.push(chain_of_this_draw);
        for (si, ys) in leaf_y.into_iter().enumerate() {
            for (ti, y) in ys.into_iter().enumerate() {
                acc.samples[si][ti].push(y);
            }
        }
        for (si, ms) in leaf_mean.into_iter().enumerate() {
            for (ti, m) in ms.into_iter().enumerate() {
                acc.means[si][ti].push(m);
            }
        }
        for (si, lls) in leaf_ll.into_iter().enumerate() {
            for (ti, l) in lls {
                acc.log_liks[si][ti].push(l);
            }
        }
        if let Some(results) = quant_results {
            if acc.quant_times.is_empty() {
                acc.quant_times = snapshot_times;
            }
            acc.quant_draws.push(results);
            if read_conditioned {
                acc.n_conditioned += 1;
            }
        }
        Ok(())
    }
}

/// The first `keep` snapshots of `traj` with the snapshots at `extra` times
/// removed, each removed snapshot's interval flows folded into the next
/// retained snapshot. A snapshot carries the flow since the previous one, so
/// this leaves every cumulative flow at a retained time exactly as it was; the
/// state at a retained time is its own. A removed snapshot after the last
/// retained one has no snapshot to fold into and is dropped (the run then ends
/// at its last declared output time, as it would have without the extras).
fn declared_grid_replay(
    traj: &sim::Trajectory,
    keep: usize,
    extra: &[f64],
) -> sim::Trajectory {
    use sim::state::Flows;
    let is_extra = |t: f64| extra.iter().any(|e| (e - t).abs() <= crate::OBS_SNAP_EPS);
    let mut snapshots: Vec<sim::state::Snapshot> = Vec::new();
    let mut pending: Option<Flows> = None;
    for s in &traj.snapshots[..keep] {
        let mut flows = s.flows.clone();
        if let Some(p) = pending.take() {
            match (&mut flows, &p) {
                (Flows::Int(a), Flows::Int(b)) => {
                    a.iter_mut().zip(b).for_each(|(x, y)| *x += *y)
                }
                (Flows::Real(a), Flows::Real(b)) => {
                    a.iter_mut().zip(b).for_each(|(x, y)| *x += *y)
                }
                _ => unreachable!("one trajectory carries one flow kind"),
            }
        }
        if is_extra(s.t) {
            pending = Some(flows);
        } else {
            let mut kept = s.clone();
            kept.flows = flows;
            snapshots.push(kept);
        }
    }
    let mut out = traj.clone();
    out.snapshots = snapshots;
    out
}

// ── The verb ───────────────────────────────────────────────────────────────

/// What one `camdl predict` produced: the files it wrote, and what refused while
/// it did.
///
/// The two are independent. A run can write a complete one-step artifact and
/// still have a non-empty `failures` list, which is the whole point: the exit
/// status fails closed on the failure while the object that computed is kept
/// (proposal 2026-09-08 §3.5, §8 item 15).
struct PredictOutcome {
    written: Vec<PathBuf>,
    failures: Vec<DeterministicFailure>,
    /// Streams left out without failing the run (D76): named on stderr and in
    /// `report.json`, and no effect on the exit status.
    skipped: Vec<SkippedStream>,
    /// Where the files were written, to be stored as the prediction.
    stored: ToStore,
    /// The rows whose outcomes `camdl score` bound, as the computation saw
    /// them; empty for `camdl predict`, which binds none.
    scored: crate::fit::scoring::Scored,
}

/// Where `camdl predict` takes a prediction's parameters from: the
/// positional argument, resolved.
#[derive(Clone)]
pub(crate) enum PredictSource {
    /// A stored fit run's posterior draws; the prediction is stored inside
    /// the run.
    Posterior(std::sync::Arc<crate::fit_store::OpenedFit>),
    /// One point given on the command line, with its model, data and
    /// numerics stored; the prediction is stored under `prediction/`.
    FixedPoint(std::sync::Arc<crate::fit::fixed_point::FixedPoint>),
}

impl PredictSource {
    /// The name of the scenario arm with no overlay: `fitted` for a
    /// posterior, and `(none)`, as in `simulate`, for a fixed point, which
    /// was not fitted here.
    fn no_overlay(&self) -> &'static str {
        match self {
            PredictSource::Posterior(_) => crate::args::FITTED,
            PredictSource::FixedPoint(_) => crate::sim_job::IMPLICIT_ARM_LABEL,
        }
    }

    /// The store the prediction is stored in: the one holding the run, which
    /// a folder handle names whatever `CAMDL_STORE` is; or the one a fixed
    /// point's model and data were stored in.
    /// It is the opening the fit was read through, or the fixed point
    /// stored in, so the command reads the invocation records once.
    fn store(&self) -> Result<store::Store, String> {
        Ok(match self {
            PredictSource::Posterior(fit) => fit.store.clone(),
            PredictSource::FixedPoint(p) => p.store.clone(),
        })
    }

    /// Records in `info` the model source of the model a prediction from a
    /// stored fit run was made with: the file `--model` gave, else the one
    /// the invocation answering for the run recorded. A fixed point compiled
    /// its model file in this command, which recorded it then.
    fn record_source(&self, store: &store::Store, info: &store::RunInfo) -> Result<(), String> {
        match self {
            PredictSource::Posterior(fit) => fit.record_source(store, info),
            PredictSource::FixedPoint(_) => Ok(()),
        }
    }

    /// The identity and attributes of the prediction from this source under
    /// `options`, with the `--design` tables `design` and the supplied rows
    /// `supplied`, whose conditioning tables are stored in this source's
    /// store under `info`.
    #[allow(clippy::result_large_err)] // the store's error carries the paths a person acts on, returned once
    fn identity(
        &self,
        options: &PredictOptions,
        design: BTreeMap<String, store::Dep<crate::camdl_store::DataTable>>,
        supplied: &crate::fit::supplied_rows::SuppliedRows,
        info: &store::RunInfo,
    ) -> Result<(crate::fit_store::PredictIdentity, crate::fit_store::PredictionAttributes), String> {
        let conditioning = supplied.deps(&self.store()?, info)?;
        let target_rows = self.target_rows(supplied)?;
        match self {
            PredictSource::Posterior(fit) => prediction_identity(fit, options, design, conditioning, target_rows),
            PredictSource::FixedPoint(p) => {
                let source = crate::fit_store::ParameterSource::FixedPoint {
                    model: p.model.clone(),
                    params: p.params.clone(),
                    numerics: p.numerics.clone(),
                    trained_through: p.trained_through,
                };
                identity_from(
                    source,
                    p.data.clone(),
                    Some(p.quantities.clone()),
                    options,
                    design,
                    (conditioning, target_rows),
                    p.model_name.clone(),
                )
            }
        }
    }

    /// How the extent of the rows this source's parameters were fitted to
    /// is known.
    /// [`crate::fit_store::TrainingExtent::of`] reads the same off a stored
    /// prediction's identity.
    fn training_extent(&self) -> crate::fit_store::TrainingExtent {
        use crate::fit_store::TrainingExtent;
        match self {
            PredictSource::Posterior(_) => TrainingExtent::Verified,
            PredictSource::FixedPoint(p) if p.trained_through.is_some() => TrainingExtent::Declared,
            PredictSource::FixedPoint(_) => TrainingExtent::Unknown,
        }
    }

    /// The target rows the prediction's identity holds and its
    /// `target_rows/` files record: for a stored fit, the supplied rows'
    /// (`supplied`); for a fixed point, its rows after `--holdout-after`,
    /// since a fixed point is supplied no rows.
    fn target_rows(
        &self,
        supplied: &crate::fit::supplied_rows::SuppliedRows,
    ) -> Result<BTreeMap<String, store::Hashed<crate::fit::conditioning_rows::TargetRowRecord>>, String> {
        match self {
            PredictSource::Posterior(_) => Ok(supplied.targets().clone()),
            PredictSource::FixedPoint(_) if !supplied.is_empty() => Ok(supplied.targets().clone()),
            PredictSource::FixedPoint(p) => Ok(p.targets.clone()),
        }
    }

    /// The prediction from this source under `options`, given the supplied
    /// rows `supplied`, when it is stored and completed, reused under `info`;
    /// `None` when it is not. Only a mode other than a forecast is looked
    /// up: its options are known before anything is computed, and it reads
    /// no design file.
    fn reuse(
        &self,
        options: &PredictOptions,
        supplied: &crate::fit::supplied_rows::SuppliedRows,
        info: &store::RunInfo,
    ) -> Result<Option<store::Stored<crate::fit_store::Prediction>>, String> {
        use crate::fit_store::Prediction;
        let store = self.store()?;
        let (identity, attributes) = self.identity(options, BTreeMap::new(), supplied, info)?;
        let planned = store.plan::<Prediction>(&[(identity.clone(), attributes.clone())]).map_err(|e| e.to_string())?;
        let completed = match planned.first() {
            Some(p) => store.get(&p.id).map_err(|e| e.to_string())?.is_some(),
            None => false,
        };
        if !completed {
            return Ok(None);
        }
        match store.begin::<Prediction>(&identity, &attributes, info, store::Reuse::IfCompleted).map_err(|e| e.to_string())? {
            store::Begin::Reused(stored) => Ok(Some(stored)),
            store::Begin::Busy(owner) => Err(store::Error::InProgress(owner).to_string()),
            // Completed a moment ago and gone now: compute it.
            store::Begin::Claimed(run) => {
                drop(run);
                Ok(None)
            }
        }
    }
}

/// What `camdl predict` stores its files as: a prediction inside the run whose
/// draws it used, or under `prediction/` for a fixed point.
struct ToStore {
    source: PredictSource,
    /// The scratch directory the files were written into.
    dir: tempfile::TempDir,
    /// The options that change what is written, as keyed.
    options: PredictOptions,
    /// The `--design SOURCE=FILE` arguments, as given.
    design: Vec<String>,
    /// The rows `--data` and `--data-held-out` supplied, as the identity
    /// holds them.
    supplied: crate::fit::supplied_rows::SuppliedRows,
}

/// `camdl predict RUN|MODEL`: the prediction from the stored fit run `args`
/// names, stored inside that run, or from the fixed point `args` gives with
/// a model file, stored under `prediction/`; `info` records the invocation.
/// Each file written is named on stderr; a skipped stream is named and does
/// not fail the command; a deterministic failure fails it after every object
/// that computed is stored. A prediction already stored is reused without
/// computing it again, except a forecast, whose identity holds its targets.
pub(crate) fn predict(
    args: &crate::args::PredictArgs,
    compile: crate::util::CompileSettings,
    info: store::RunInfo,
    request: &store::StoreRequest,
    output: Option<&Path>,
    bindings: &crate::bindings::Bindings,
) {
    // The forcing-extrapolation policy this command's evaluations run under,
    // installed for the rest of the command.
    let forcing =
        crate::forcing_extrapolation::ForcingPolicy::new(args.flags.forcing_extrapolation.allow_forcing_extrapolation);
    let _forcing_route = forcing.install();
    // predict has no `--no-color`: its painters follow the environment
    // and whether each stream is a terminal.
    let out = crate::out::Out::new(false);
    if args.flags.origins.is_some() {
        predict_rolling(&out, args, compile, info, request, output, bindings);
        return;
    }
    let source = resolve_source(&out, args, compile, &info, request).unwrap_or_else(|e| out.fail(format!("error: {e}")));
    match run_predict(&out, args, compile, source, &info, request.reuse(), None, None) {
        Ok(Outcome::Reused { stored, source }) => {
            let store = source.store().unwrap_or_else(|e| out.fail(format!("error: {e}")));
            source.record_source(&store, &info).unwrap_or_else(|e| out.fail(format!("error: {e}")));
            let invocation = info.finish(&store).unwrap_or_else(|e| out.fail(format!("error: {e}")));
            out.say(format_args!("predict: reused the stored prediction {}", stored.folder().display()));
            survival_warning(&out, &stored);
            export(&out, &stored, output);
            // A stored prediction is as complete as when it was computed: the
            // failures its report records fail this command as they failed
            // that one.
            let (failures, skipped) = stored_report(&stored).unwrap_or_else(|e| out.fail(format!("error: {e}")));
            for s in &skipped {
                out.say(format_args!("predict: {}", s.describe()));
            }
            if !failures.is_empty() {
                out.say(format_args!(
                    "predict: {} deterministic failure(s); this stored predictive is incomplete:",
                    failures.len()
                ));
                for f in &failures {
                    out.say(format_args!("  ✗ {}", f.describe()));
                }
                out.fail(format!(
                    "predict: the stored prediction holds {} file(s) — every object that computed — \
                     and `report.json` lists what did not. Exit status 1.",
                    stored.result_files().len()
                ));
            }
            crate::bindings::write(&out, bindings, &store, &invocation);
        }
        Ok(Outcome::Computed(outcome)) => {
            let stored = store_prediction(&outcome.stored, &info, request.reuse())
                .unwrap_or_else(|e| out.fail(format!("error: {e}")));
            let store = outcome.stored.source.store().unwrap_or_else(|e| out.fail(format!("error: {e}")));
            outcome.stored.source.record_source(&store, &info).unwrap_or_else(|e| out.fail(format!("error: {e}")));
            let invocation = info.finish(&store).unwrap_or_else(|e| out.fail(format!("error: {e}")));
            let folder = stored.folder().to_path_buf();
            survival_warning(&out, &stored);
            export(&out, &stored, output);
            // What it wrote is the command's account of itself, not data:
            // stderr, like every other command's `wrote` lines.
            for p in &outcome.written {
                let name = p.strip_prefix(outcome.stored.dir.path()).unwrap_or(p);
                out.say(format_args!("wrote {}", folder.join(name).display()));
            }
            // A skipped stream (one with no bound data, or one a forecast
            // refused and `--stream` did not ask for) is named so the reader
            // knows the artifact leaves it out, and it does not fail the run.
            for s in &outcome.skipped {
                out.say(format_args!("predict: {}", s.describe()));
            }
            if !outcome.failures.is_empty() {
                // What failed, then what was written — in that order, because
                // the first is why the exit status is 1 and the second is what
                // the reader still has.
                out.say(format_args!(
                    "predict: {} deterministic failure(s); this predictive is incomplete:",
                    outcome.failures.len()
                ));
                for f in &outcome.failures {
                    out.say(format_args!("  ✗ {}", f.describe()));
                }
                out.fail(format!(
                    "predict: wrote {} file(s) anyway — every object that computed is on \
                     disk, and `report.json` lists what did not. Exit status 1.",
                    outcome.written.len()
                ));
            }
            crate::bindings::write(&out, bindings, &store, &invocation);
        }
        Err(e) => {
            out.fail(format!("error: {e}"));
        }
    }
}

/// Parse `--origins SPEC` into strictly ascending `(time, origin_arg_string)`
/// pairs.
///
/// Accepts:
/// - Comma-separated list of origins: `"30,37,44"` or `"1961-01-01,1961-01-29"`.
/// - Step range: `"START..END:STEP"` or `"START..=END:STEP"`, where `START`
///   and `END` are model times or calendar dates and `STEP` is a positive
///   duration (e.g. `"28"`, `"28 days"`, `"4 weeks"`).
pub(crate) fn parse_origins_spec(
    spec: &str,
    times: &crate::fit::forecast_plan::ModelTimes,
    calendar: &ir::caltime::CalendarAxis,
) -> Result<Vec<(f64, String)>, String> {
    use crate::fit::prediction_request::ForecastTimes;
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("--origins cannot be empty".to_string());
    }
    let format_origin = |t: f64| -> String {
        match calendar.date_of(t) {
            Some(d) => d.into_string(),
            None => crate::quantile::fmt_time(t),
        }
    };
    let mut parsed: Vec<(f64, String)> = Vec::new();
    if let Some((range_part, step_raw)) = trimmed.split_once(':') {
        let (start_raw, end_raw) = range_part
            .split_once("..=")
            .or_else(|| range_part.split_once(".."))
            .ok_or_else(|| {
                format!(
                    "--origins {spec:?}: expected START..END:STEP (or comma-separated list)"
                )
            })?;
        let start = times.origin(start_raw.trim())?;
        let end = times.origin(end_raw.trim())?;
        let step = times.reach(step_raw.trim())?;
        if !step.is_finite() || step <= 0.0 {
            return Err(format!("--origins {spec:?}: step must be positive, got {step}"));
        }
        if start > end + sim::time::TIME_TIE_EPS {
            return Err(format!(
                "--origins {spec:?}: start ({start}) is after end ({end})"
            ));
        }
        let mut k = 0usize;
        loop {
            let t = start + (k as f64) * step;
            if t > end + sim::time::TIME_TIE_EPS {
                break;
            }
            parsed.push((t, format_origin(t)));
            k += 1;
            if k > 100_000 {
                return Err(format!("--origins {spec:?}: range generates too many origins (> 100000)"));
            }
        }
    } else {
        for part in trimmed.split(',') {
            let p = part.trim();
            if p.is_empty() {
                return Err(format!("--origins {spec:?}: empty entry in origin list"));
            }
            let t = times.origin(p)?;
            parsed.push((t, format_origin(t)));
        }
        parsed.sort_by(|a, b| a.0.total_cmp(&b.0));
        for w in parsed.windows(2) {
            if (w[1].0 - w[0].0).abs() <= sim::time::TIME_TIE_EPS {
                return Err(format!(
                    "--origins {spec:?}: duplicate origin at t = {}",
                    crate::quantile::fmt_time(w[0].0)
                ));
            }
        }
    }
    if parsed.is_empty() {
        return Err(format!("--origins {spec:?}: produced no origins"));
    }
    Ok(parsed)
}

/// Multi-origin rolling forecast (`camdl predict ... --origins SPEC --horizon DURATION`):
/// runs a single checkpointed particle-filter pass per unique parameter draw
/// through the latest requested origin and simulates `--horizon` forward from
/// each checkpoint without restarting from `t_start`.
fn predict_rolling(
    out: &crate::out::Out,
    args: &crate::args::PredictArgs,
    compile: crate::util::CompileSettings,
    info: store::RunInfo,
    request: &store::StoreRequest,
    output: Option<&Path>,
    bindings: &crate::bindings::Bindings,
) {
    if let Err(e) = predict_rolling_inner(out, args, compile, info, request, output, bindings) {
        out.fail(format!("error: {e}"));
    }
}

fn predict_rolling_inner(
    out: &crate::out::Out,
    args: &crate::args::PredictArgs,
    compile: crate::util::CompileSettings,
    info: store::RunInfo,
    request: &store::StoreRequest,
    output: Option<&Path>,
    bindings: &crate::bindings::Bindings,
) -> Result<(), String> {
    if args.flags.origin.is_some() {
        return Err("--origin and --origins cannot be used together".into());
    }
    if args.flags.horizon.is_none() {
        return Err("--origins requires --horizon DURATION".into());
    }
    if request.label().is_some() {
        return Err(
            "--label names one stored prediction, and --origins produces one prediction per origin; \
             use --manifest or -o DIR"
                .into(),
        );
    }
    if args.flags.state_source == Some(crate::fit::prediction_request::StateSource::Fit) {
        return Err("--state-source fit is only available at the end of the training rows, not with --origins".into());
    }
    args.flags.request_flags().check()?;

    let spec = args.flags.origins.as_deref().expect("checked is_some").to_string();
    let text = args.source.as_deref().ok_or_else(|| {
        "a stored fit run or a model file is required: a run's @label, a run-id prefix or its folder, or a \
         .camdl or .ir.json model"
            .to_string()
    })?;
    let is_fixed_point = crate::fit::fixed_point::names_a_model(text);
    if is_fixed_point {
        refuse_fixed_point_flags(args)?;
    }

    // 1. Load model metadata once to parse `--origins SPEC` into strictly
    //    ascending `(t, origin_str)` pairs before storing anything.
    let (probe_model, _probe_ir_tmp): (ir::Model, Option<PathBuf>) = if is_fixed_point {
        let (ir_path, tmp) = crate::util::resolve_ir_path(text, false, compile)?;
        let (m, _) = crate::util::load_ir(&ir_path)?;
        (m, tmp)
    } else {
        let opened_src = resolve_source(out, args, compile, &info, request)?;
        let reads = SourceReads::of(out, args, compile, &opened_src)?;
        let (m, _) = crate::util::load_ir(&reads.compiled_ir)?;
        (m, None)
    };
    let calendar = ir::caltime::CalendarAxis::from_model(&probe_model).map_err(|e| e.to_string())?;
    let model_times = crate::fit::forecast_plan::ModelTimes::of(&probe_model);
    let origins = parse_origins_spec(&spec, &model_times, &calendar)?;
    let origin_times: Vec<f64> = origins.iter().map(|(t, _)| *t).collect();
    let (max_origin_t, max_origin_str) = origins.last().expect("non-empty origins").clone();

    // 2. Resolve the source at the latest origin (`max_origin_str`), which
    //    gives us the full conditioning series through `max_origin_t`, the
    //    parameter draw(s), `dt`, `particles`, `binomial`, and `seed`.
    let mut last_args = args.clone();
    last_args.flags.origin = Some(max_origin_str.clone());
    last_args.flags.origins = None;
    let last_source = resolve_source(out, &last_args, compile, &info, request)?;
    let last_reads = SourceReads::of(out, &last_args, compile, &last_source)?;
    let particles = PredictParticles::resolve(last_args.flags.particles, last_reads.fit_particles)?;
    let (mut last_model, _) = crate::util::load_ir(&last_reads.compiled_ir)?;
    if crate::obs_anchor::fit_resolves(&last_model, &last_reads.config) {
        crate::obs_anchor::resolve_for_fit(&mut last_model, &last_reads.config).map_err(|e| {
            format!("resolving this model's start and observation anchors from the fit's data: {e}")
        })?;
    }
    let dt = last_reads.config.config.dt;
    let eval = sim::compiled_model::EvalSettings {
        allow_degenerate_rates: last_reads.config.config.allow_degenerate_rates,
        ..Default::default()
    };
    let fit_base = crate::util::FitBase::of(&last_reads.config)?;

    // Seed parameter values on a copy of the model for compilation + rolling filter.
    if let Some(first) = last_reads.posterior.draws().first() {
        for p in &mut last_model.parameters {
            if let Some(&v) = first.get(&p.name) {
                p.value = p.value.with_value(v);
            }
        }
    }
    let mut fitted_rolling = last_model.clone();
    fit_base.filter(&mut fitted_rolling)?;
    if max_origin_t > fitted_rolling.simulation.t_end {
        fitted_rolling.simulation.t_end = max_origin_t;
    }
    let compiled_rolling = std::sync::Arc::new(
        sim::CompiledModel::new(fitted_rolling)
            .map_err(|e| format!("compiling model for rolling forecast: {e:?}"))?
            .with_eval_settings(eval),
    );

    // Build full conditioning streams up through `max_origin_t`, matching the
    // exact streams each per-origin forecast will bind.
    let data_spec = last_reads
        .config
        .data_spec()
        .map_err(|e| format!("this prediction binds no [data] block: {e}"))?;
    let stream_bindings = crate::fit::stream_bindings::StreamBindings::resolve(&last_model, data_spec)
        .map_err(|e| format!("resolving [data]: {e}"))?;
    let time_opts = crate::caltime_load::TimeOpts {
        origin: last_model.origin.as_deref(),
        time_unit: &last_model.time_unit,
        dt,
        t_start: last_model.simulation.t_start,
        format: crate::caltime_load::TimeFormat::Auto,
    };
    let mut full_streams = crate::fit::runner::resolve_and_load_obs_streams(
        &last_model,
        &compiled_rolling,
        stream_bindings.training_by_source(),
        &time_opts,
    )?;
    // Replace rows with full supplied rows through `max_origin_t` when extra
    // rows past the training partition are supplied (posterior fits with
    // `--data`/`--data-held-out`, or fixed-point with `--holdout-after`).
    let training_rows = TrainingRows::read(
        &last_model,
        &compiled_rolling,
        &last_reads.config,
        dt,
        &last_reads.partition,
        &last_reads.held_out,
    )?;
    let req_last = crate::fit::prediction_request::ResolvedPredict::from_command(
        last_args.flags.request_flags(),
        &crate::fit::prediction_request::FitKind::of(&last_reads.posterior),
        &model_times,
    )?
    .at_training_end(training_rows.partition.extent(), |t| match calendar.date_of(t) {
        Some(d) => format!("t = {} ({})", crate::quantile::fmt_time(t), d.into_string()),
        None => format!("t = {}", crate::quantile::fmt_time(t)),
    })?;
    let training_files: BTreeMap<String, String> = stream_bindings
        .training_by_source()
        .iter()
        .map(|(s, p)| (s.clone(), p.clone()))
        .collect();
    let streams_in = select_streams(
        &last_model.observations,
        |o| training_files.contains_key(&o.source),
        &last_args.flags.stream,
    )?;
    let predicted_streams: std::collections::BTreeSet<String> = training_rows
        .rows
        .keys()
        .filter(|s| streams_in.includes(s))
        .cloned()
        .collect();
    let fit_rows = crate::fit::supplied_rows::FitRows {
        model: &last_model,
        model_ir: Path::new(&last_reads.compiled_ir),
        config_dt: last_reads.config.config.dt,
        training_files: &training_files,
        partition: &training_rows.partition,
        training: &training_rows.rows,
        predicted: &predicted_streams,
    };
    let supplied_last = match &last_source {
        PredictSource::Posterior(_)
            if !last_args.data.is_empty()
                || !last_args.posterior.data_held_out.is_empty()
                || req_last.later_origin().is_some() =>
        {
            crate::fit::supplied_rows::bind(
                &fit_rows,
                &last_args.data,
                &last_args.posterior.data_held_out,
                &req_last,
            )?
        }
        PredictSource::FixedPoint(p) if req_last.later_origin().is_some() => {
            let named: Vec<crate::args::types::DataSpec> = p
                .given_observations
                .iter()
                .map(|(name, path)| crate::args::types::DataSpec::Named {
                    name: name.clone(),
                    path: PathBuf::from(path),
                })
                .collect();
            crate::fit::supplied_rows::bind(&fit_rows, &named, &[], &req_last)?
        }
        _ => crate::fit::supplied_rows::SuppliedRows::default(),
    };
    for s in &mut full_streams {
        s.truncate_rows(training_rows.partition.rows(&s.name));
    }
    if !supplied_last.is_empty() {
        let sp = supplied_last.split(&fit_rows)?;
        for s in &mut full_streams {
            let rows = sp.conditioning.rows(&s.name);
            if rows.len() != s.rows.len() {
                let path = training_files.get(&s.obs_model_ir.source).cloned().unwrap_or_default();
                s.replace_rows(rows.to_vec(), &path, &time_opts)?;
            }
        }
    }

    // 3. Determine unique parameter vectors for the single-pass rolling filter:
    //    1 vector for `PlugIn` (regardless of `--n-draws`), or `D` subsampled
    //    vectors for `Posterior`.
    let cap = last_args.flags.n_draws.unwrap_or(match last_reads.posterior.treatment() {
        TreatmentKind::PlugIn => 1,
        TreatmentKind::Posterior => DEFAULT_PREDICT_DRAWS,
    });
    let idx = last_reads.posterior.subsample(cap);
    let build_param_vec = |draw_idx: usize| -> Vec<f64> {
        let mut p = compiled_rolling.default_params.clone();
        for (name, &v) in &last_reads.posterior.draws()[draw_idx] {
            if let Some(&k) = compiled_rolling.param_index.get(name.as_str()) {
                p[k] = v;
            }
        }
        p
    };
    let unique_param_sets: Vec<Vec<f64>> = match last_reads.posterior.treatment() {
        TreatmentKind::PlugIn => vec![build_param_vec(idx[0])],
        TreatmentKind::Posterior => idx.iter().map(|&i| build_param_vec(i)).collect(),
    };
    let n_passes = unique_param_sets.len();

    // Validate every requested origin falls on an observation boundary before
    // running the filter.
    let boundaries = crate::fit::observation_boundaries::ObservationBoundaries::new(
        last_model.simulation.t_start,
        full_streams.iter().flat_map(|s| &s.rows),
    );
    for &(orig_t, ref orig_str) in &origins {
        if !boundaries.is_boundary(orig_t) {
            return Err(format!(
                "--origins: origin {orig_str} (t = {}) does not fall on the end of any bound observation row",
                crate::quantile::fmt_time(orig_t)
            ));
        }
    }

    // Resolve `--covariate` statements across all requested origins before
    // running the rolling filter pass. A `--covariate F=STMT` is accepted
    // whenever at least one origin depends on rows of `F` after that origin,
    // applied to the origins that need it and omitted from origins that read
    // no row after their origin so each stored prediction matches a standalone
    // `--origin` run.
    let horizon = req_last
        .forecast_reach()
        .ok_or_else(|| "internal error: --origins has no forecast horizon".to_string())?;
    let rolling_draw_lags = crate::fit::forecast_covariates::draw_lags(&compiled_rolling, &unique_param_sets)?;
    let fixed_point_without_holdout = is_fixed_point && args.fixed_point.holdout_after.is_none();
    let origin_readings: Vec<crate::fit::forecast_covariates::OriginReadings<'_>> = origins
        .iter()
        .map(|(orig_t, orig_str)| {
            let extent = if fixed_point_without_holdout {
                *orig_t
            } else {
                training_rows.partition.extent()
            };
            let span = crate::fit::forecast_covariates::ForecastSpan {
                t_start: last_model.simulation.t_start,
                extent,
                origin: *orig_t,
                reach_end: *orig_t + horizon,
            };
            crate::fit::forecast_covariates::OriginReadings {
                label: orig_str.as_str(),
                readings: crate::fit::forecast_covariates::classify(
                    &last_model,
                    &compiled_rolling,
                    span,
                    &rolling_draw_lags,
                ),
                ctx: crate::fit::forecast_covariates::ReachContext {
                    origin: *orig_t,
                    reach_end: *orig_t + horizon,
                    calendar: &calendar,
                },
            }
        })
        .collect();
    let resolved_covariates = crate::fit::forecast_covariates::Covariates::resolve_origins(
        &origin_readings,
        &args.flags.covariate,
    )?;
    for note in &resolved_covariates.notes {
        out.say(format_args!("predict: {note}"));
    }

    // Run ONE checkpointed filter pass per unique parameter draw when there are
    // no multi-arm scenario/sweep comparisons (multi-arm falls back cleanly to
    // per-origin filtering with FilterSharedPoint).
    let seed = last_args.flags.seed.unwrap_or(1);
    let multi_arm = !last_args.flags.scenarios.is_empty() || !last_args.flags.sweep.is_empty();
    let per_origin_checkpoints = if !multi_arm {
        crate::fit::forecast_driver::run_rolling_checkpoints(
            compiled_rolling.clone(),
            &full_streams,
            &origin_times,
            &unique_param_sets,
            particles.n,
            dt,
            seed,
            last_reads.binomial,
        )?
    } else {
        vec![None; origins.len()]
    };

    // 4. For each origin, run the forward horizon from its precomputed
    //    checkpoint, store/reuse the standard `Prediction` artifact, and
    //    optionally export under `-o DIR/origin_<label>/`.
    let mut index_rows: Vec<(String, String, String, String)> = Vec::with_capacity(origins.len());
    let mut last_store: Option<store::Store> = None;
    let last_idx = origins.len() - 1;
    let mut last_source_opt = Some(last_source);

    for (j, (orig_t, orig_str)) in origins.iter().enumerate() {
        let mut args_j = args.clone();
        args_j.flags.origin = Some(orig_str.clone());
        args_j.flags.origins = None;
        args_j.flags.covariate = resolved_covariates.per_origin[j].clone();
        let source_j = if j == last_idx {
            last_source_opt.take().expect("last_source consumed once")
        } else if !is_fixed_point {
            last_source_opt.as_ref().expect("posterior source kept until last").clone()
        } else {
            resolve_source(out, &args_j, compile, &info, request)?
        };
        let cps = per_origin_checkpoints[j].as_deref();
        let stored = match run_predict_with_checkpoints(
            out,
            &args_j,
            compile,
            source_j,
            &info,
            request.reuse(),
            None,
            None,
            cps,
        ) {
            Ok(Outcome::Reused { stored, source }) => {
                let st = source.store()?;
                source.record_source(&st, &info)?;
                last_store = Some(st);
                out.say(format_args!(
                    "predict: origin {orig_str}: reused stored prediction {}",
                    stored.folder().display()
                ));
                stored
            }
            Ok(Outcome::Computed(outcome)) => {
                let stored = store_prediction(&outcome.stored, &info, request.reuse())?;
                let st = outcome.stored.source.store()?;
                outcome.stored.source.record_source(&st, &info)?;
                last_store = Some(st);
                stored
            }
            Err(e) => return Err(format!("origin {orig_str}: {e}")),
        };
        if let Some(dir) = output {
            let sub = dir.join(format!("origin_{orig_str}"));
            export(out, &stored, Some(&sub));
        }
        let date_str = calendar
            .date_of(*orig_t)
            .map(ir::caltime::RenderedInstant::into_string)
            .unwrap_or_default();
        index_rows.push((
            crate::quantile::fmt_time(*orig_t),
            date_str,
            stored.id().key().to_hex(),
            stored.folder().to_string_lossy().into_owned(),
        ));
    }

    if let Some(dir) = output {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let mut tsv = String::from("origin\torigin_date\tprediction_id\tfolder\n");
        for (t_s, d_s, id, folder) in &index_rows {
            tsv.push_str(&format!("{t_s}\t{d_s}\t{id}\t{folder}\n"));
        }
        let index_path = dir.join("origins.tsv");
        std::fs::write(&index_path, tsv)
            .map_err(|e| format!("cannot write {}: {e}", index_path.display()))?;
        out.say(format_args!("wrote {}", index_path.display()));
    }

    if let Some(store) = last_store {
        let invocation = info.finish(&store).map_err(|e| e.to_string())?;
        crate::bindings::write(out, bindings, &store, &invocation);
    }
    out.say(format_args!(
        "predict: rolling forecast completed for {} origins ({}..{}) from {} filter pass(es)",
        origins.len(),
        origins.first().unwrap().1,
        origins.last().unwrap().1,
        n_passes
    ));
    Ok(())
}

/// The refusals of a fixed-point prediction that its flags alone decide, made
/// before anything is compiled or stored: `--origin`, a request the backend
/// cannot run, `--particles` where no filter runs and `--design` outside a
/// forecast. The
/// predictor makes the same checks again once the request is resolved, for
/// both sources. `--binomial` and `--integrator` on a backend that has no use
/// for them are refused by the simulator's resolution (`crate::simulator`).
fn refuse_fixed_point_flags(args: &crate::args::PredictArgs) -> Result<(), String> {
    use crate::args::types::ForwardBackend;
    use crate::fit::prediction_request::{Engine, FitKind};
    let backend = args.fixed_point.backend.unwrap_or(ForwardBackend::ChainBinomial);
    let engines = args.flags.request_flags().engines(&FitKind::fixed_point(backend))?;
    let forecast = engines.contains(&Engine::Forecast);
    let runs_filter = engines.iter().any(|e| matches!(e, Engine::OneStep | Engine::Forecast));
    if args.flags.particles.is_some() && !runs_filter {
        return Err(particles_without_filter(backend, &format!("the {backend} backend has no one-step band")));
    }
    if !args.flags.design.is_empty() && !forecast {
        return Err("--design supplies the design values of a forecast's targets, and this predict is not a \
                    forecast; pass --horizon DURATION."
            .to_string());
    }
    refuse_covariate_outside_forecast(args, forecast)
}

/// The refusal of `--particles` on a prediction that runs no filter. On the
/// chain-binomial backend that is a prediction asked for with `--condition
/// none`; on another backend, `backend_reason` says why no filter runs.
fn particles_without_filter(backend: crate::args::types::ForwardBackend, backend_reason: &str) -> String {
    format!(
        "--particles sets the particle count of the one-step band's and the forecast's \
         filters, and this predict runs neither ({}).",
        match backend {
            crate::args::types::ForwardBackend::ChainBinomial => "--condition none",
            _ => backend_reason,
        }
    )
}

/// Refuse `--covariate` on a prediction that is not a forecast: only a
/// forecast has an origin after which a forcing's values can be stated.
fn refuse_covariate_outside_forecast(args: &crate::args::PredictArgs, forecast: bool) -> Result<(), String> {
    if let Some(d) = args.flags.design_provenance.first().filter(|_| !forecast) {
        return Err(format!(
            "--design-provenance {}={} states when a forecast's design values were known, and this predict \
             is not a forecast; pass --horizon DURATION.",
            d.source,
            d.availability.as_str()
        ));
    }
    match args.flags.covariate.first() {
        Some(c) if !forecast => Err(format!(
            "--covariate {}={} states what a forcing's values after a forecast's origin are, and this \
             predict is not a forecast; pass --horizon DURATION.",
            c.forcing,
            c.statement.as_str()
        )),
        _ => Ok(()),
    }
}

/// The failures and skipped streams the stored prediction's report records:
/// its top-level `report*.json` (`report.json`, or the report of a chain
/// selection, `report-excl<ids>.json`).
fn stored_report(
    stored: &store::Stored<crate::fit_store::Prediction>,
) -> Result<(Vec<DeterministicFailure>, Vec<SkippedStream>), String> {
    let name = stored
        .result_files()
        .into_iter()
        .find(|f| !f.contains('/') && f.starts_with("report") && f.ends_with(".json"))
        .ok_or_else(|| format!("the stored prediction {} holds no report", stored.folder().display()))?;
    crate::fit::failures::read_report(&crate::camdl_store::read_stored(stored, name)?)
}

/// `predictive.json`'s `survival` record: which columns are conditional on
/// the survival of the particles, and how many band rows had a failure.
/// The rows counted are the one-step pooled bands of every stream; a
/// free-forward row has no failure, since a failure refuses the tail.
fn predictive_survival(one_step_streams: &[StreamBands]) -> serde_json::Value {
    let mut failures = crate::fit::mixture::Failures::default();
    for row in one_step_streams.iter().flat_map(|s| &s.rows) {
        failures.add(&row.survival);
    }
    let mut doc = serde_json::json!({
        "given_survival": QUANTILE_LEVELS.iter().map(|(_, l)| *l).collect::<Vec<_>>(),
        "about": "each band is the predictive distribution of its row given that the computation survived: the \
                  live particles, at weights summing to one. surviving_mass is the share of the row's predictive \
                  mass whose simulation did not fail, 1 when none failed; a failure is computational and not \
                  necessarily an event of the scientific model",
    });
    for (k, v) in failures.json_fields() {
        doc[k] = v;
    }
    doc
}

/// The warning `camdl predict` prints when some band row of `stored` had a
/// particle fail, read off its predictive manifest's `survival` record.
fn survival_warning(out: &crate::out::Out, stored: &store::Stored<crate::fit_store::Prediction>) {
    use crate::result_files::fit::{PredictionFile, PredictionPart};
    let mut failures = crate::fit::mixture::Failures::default();
    for name in stored.result_files() {
        if !matches!(PredictionFile::parse(name), Some(PredictionFile::Manifest { part: PredictionPart::Predictive, .. })) {
            continue;
        }
        let read = crate::camdl_store::read_stored(stored, name).and_then(|bytes| {
            let doc: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            crate::fit::mixture::Failures::of_manifest(&doc)
        });
        match read {
            Ok(f) => failures = f,
            Err(e) => out.fail(format!("error: {name}: {e}")),
        }
    }
    if let Some(clause) = failures.clause("one-step row(s)") {
        out.say(format_args!(
            "{} predict: {clause}. Their bands are conditional on the particles that survived; each row's \
             surviving_mass says how much of its predictive mass that is.",
            crate::out::paint::warning_tag()
        ));
    }
}

/// `-o DIR`: a copy of each of the stored prediction's result files at
/// `DIR/<its path in the folder>`. `DIR` is made when its parent exists.
fn export(out: &crate::out::Out, stored: &store::Stored<crate::fit_store::Prediction>, dir: Option<&Path>) {
    let Some(dir) = dir else { return };
    let fail = |e: String| -> ! { out.fail(format!("error: -o {}: {e}", dir.display())) };
    for name in stored.result_files() {
        let bytes = crate::camdl_store::read_stored(stored, name).unwrap_or_else(|e| fail(e));
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap_or_else(|e| fail(format!("cannot create {}: {e}", parent.display())));
        }
        std::fs::write(&path, bytes).unwrap_or_else(|e| fail(format!("cannot write {}: {e}", path.display())));
    }
    out.say(format_args!("predict: exported the prediction's files to {}", dir.display()));
}

/// The source the positional argument names: a model file is a fixed point,
/// resolved and its inputs stored under `info`; anything else is a handle of
/// a stored fit run.
fn resolve_source(
    out: &crate::out::Out,
    args: &crate::args::PredictArgs,
    compile: crate::util::CompileSettings,
    info: &store::RunInfo,
    request: &store::StoreRequest,
) -> Result<PredictSource, String> {
    args.flags.request_flags().check()?;
    let text = args.source.as_deref().ok_or(
        "a stored fit run or a model file is required: a run's @label, a run-id prefix or its folder, or a \
         .camdl or .ir.json model",
    )?;
    if crate::fit::fixed_point::names_a_model(text) {
        refuse_fixed_point_flags(args)?;
        let point = crate::fit::fixed_point::resolve(
            out,
            text,
            &args.data,
            crate::fit::fixed_point::PointRows::Given,
            &args.fixed_point,
            args.flags.origin.as_deref(),
            args.flags.forcing_extrapolation.allow_forcing_extrapolation,
            compile,
            info,
            request,
            None,
        )?;
        return Ok(PredictSource::FixedPoint(std::sync::Arc::new(point)));
    }
    match &args.posterior.model {
        None => {
            let fit = crate::fit_store::opened_run(text)?;
            fit.prediction_quantities()?;
            Ok(PredictSource::Posterior(fit))
        }
        Some(model) => reported_through(out, text, model, compile, info).map(|fit| PredictSource::Posterior(std::sync::Arc::new(fit))),
    }
}

/// The stored fit run `text` names, reported through the model file `model`
/// (`predict @run --model FILE`). `model` is compiled under `compile` and
/// checked against the model the fit ran on ([`check_stored_fit`]): a file
/// whose dynamics, observations, parameters or simulation settings differ is
/// refused, and one that differs only in its quantities or contrasts is said
/// on stderr. Its quantities and its model source are stored under `info`, as
/// any compile stores them, and replace the recorded ones in the opened fit,
/// so the prediction evaluates `model`'s quantities and this invocation
/// records `model` as the file the fit's compiled model was run from. The fit
/// is not computed again.
///
/// [`check_stored_fit`]: crate::fit::fitted_model::check_stored_fit
#[expect(clippy::disallowed_methods, reason = "reads the model file `--model` names, declared `#[input(identity)]` on `PosteriorFlags`, to store its model source")]
fn reported_through(
    out: &crate::out::Out,
    text: &str,
    model: &Path,
    compile: crate::util::CompileSettings,
    info: &store::RunInfo,
) -> Result<crate::fit_store::OpenedFit, String> {
    use crate::camdl_store::QuantitiesContent;
    use store::Content;
    let fit = crate::fit_store::open_run_unshared(text)?;
    let path = model.to_string_lossy().into_owned();
    let envelope = crate::util::load_model_envelope(&path, compile)?;
    if let Some(notice) =
        crate::fit::fitted_model::check_stored_fit(crate::fit::fitted_model::FitNamed::Positional(text), &fit, &fit.config.problem, &envelope.model, &path)?
    {
        out.say(format_args!("{notice}"));
    }
    let bytes = std::fs::read(model).map_err(|e| format!("--model: cannot read {path}: {e}"))?;
    let stem = crate::hashing::path_stem_slug(&path).unwrap_or_else(|| "model".to_string());
    let parts = crate::camdl_store::CompiledParts::split(envelope, stem, crate::camdl_store::SourceText::read(&bytes, model))?;
    let content = QuantitiesContent::from_bytes(&parts.quantities.get().to_bytes()).map_err(|e| e.to_string())?;
    // The store holding the run, where the prediction is stored too.
    let store = fit.store.clone();
    let source = parts
        .source
        .put(&store, &parts.attributes, info)
        .map_err(|e| format!("--model: storing the model source of {path}: {e}"))?;
    fit.reported_through(source, &content)
}

/// Store the prediction `p` describes: its files are the result files, and
/// its identity is where its parameters came from and the options. A
/// prediction already stored is reused, and the files just written are
/// dropped. `reuse` is the store request's: `--force` computes it again.
#[allow(clippy::result_large_err)] // the store's error carries the paths a person acts on, returned once
#[expect(clippy::disallowed_methods, reason = "reads each `--design` file, declared `#[input(identity)]` on `PredictFlags`, to store it as a `DataTable` the prediction's identity depends on, and the files this process wrote in its scratch directory, to store them as the prediction's result files")]
fn store_prediction(
    p: &ToStore,
    info: &store::RunInfo,
    reuse: store::Reuse,
) -> Result<store::Stored<crate::fit_store::Prediction>, String> {
    use crate::fit_store::Prediction;
    let store = p.source.store()?;
    let design = design_deps(&store, &p.design, info)?;
    let (identity, attributes) = p.source.identity(&p.options, design, &p.supplied, info)?;
    let declared = crate::result_files::fit::PredictionFile::of_dir(p.dir.path())?;
    let stored = match crate::camdl_store::begin::<Prediction>(&store, &identity, &attributes, info, reuse, declared)
        .map_err(|e| e.to_string())?
    {
        store::Begin::Reused(stored) => stored,
        store::Begin::Busy(owner) => return Err(store::Error::InProgress(owner).to_string()),
        store::Begin::Claimed(run) => {
            let mut files: Vec<PathBuf> = Vec::new();
            let mut stack = vec![p.dir.path().to_path_buf()];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(&d).map_err(|e| format!("cannot read {}: {e}", d.display()))? {
                    let path = e.map_err(|e| e.to_string())?.path();
                    if path.is_dir() { stack.push(path) } else { files.push(path) }
                }
            }
            files.sort();
            for f in files {
                let name = f.strip_prefix(p.dir.path()).expect("under the scratch directory").to_string_lossy().into_owned();
                let bytes = std::fs::read(&f).map_err(|e| format!("cannot read {}: {e}", f.display()))?;
                run.result_file(&name).and_then(|h| h.write_all(&bytes)).map_err(|e| format!("{name}: {e}"))?;
            }
            run.finish().map_err(|e| e.to_string())?
        }
    };
    Ok(stored)
}

/// The prediction `args` asks for from the stored fit run `fit`, reused when
/// stored and computed and stored otherwise, under `info`, which the caller
/// finishes. A prediction that computed with a deterministic failure is
/// stored, as `camdl predict` stores it, and refused here, naming what
/// failed: a score of it would leave those objects out.
pub(crate) fn prediction_of_run(
    out: &crate::out::Out,
    args: &crate::args::PredictArgs,
    fit: std::sync::Arc<crate::fit_store::OpenedFit>,
    compile: crate::util::CompileSettings,
    info: &store::RunInfo,
) -> Result<store::Stored<crate::fit_store::Prediction>, String> {
    prediction_of(out, args, PredictSource::Posterior(fit), None, compile, info)
}

/// The prediction `args` asks for from `source`, a fit run or a fixed point,
/// as [`prediction_of_run`] makes it of a fit run. `restored` is the
/// supplied rows of a stored prediction posed again ([`Reposed::supplied`]);
/// `None` binds the rows `args` supplies.
pub(crate) fn prediction_of(
    out: &crate::out::Out,
    args: &crate::args::PredictArgs,
    source: PredictSource,
    restored: Option<&crate::fit::supplied_rows::SuppliedRows>,
    compile: crate::util::CompileSettings,
    info: &store::RunInfo,
) -> Result<store::Stored<crate::fit_store::Prediction>, String> {
    // What a forcing held is reported by the score of the prediction, which
    // computes it again.
    let forcing = crate::forcing_extrapolation::ForcingPolicy::recording(
        args.flags.forcing_extrapolation.allow_forcing_extrapolation,
    );
    let _forcing_route = forcing.install();
    // The prediction records the model source it was made through, as
    // `camdl predict` records it, so a reader of it by run id finds it.
    let stored = match run_predict(out, args, compile, source, info, store::Reuse::IfCompleted, None, restored)? {
        Outcome::Reused { stored, source } => {
            source.record_source(&source.store()?, info)?;
            stored
        }
        Outcome::Computed(o) => {
            let stored = store_prediction(&o.stored, info, store::Reuse::IfCompleted)?;
            o.stored.source.record_source(&o.stored.source.store()?, info)?;
            stored
        }
    };
    let (failures, _) = stored_report(&stored)?;
    if let Some(f) = failures.first() {
        return Err(format!(
            "the prediction {} did not compute every object ({} failure(s); the first: {}), so its score \
             would leave them out",
            stored.folder().display(),
            failures.len(),
            f.describe()
        ));
    }
    Ok(stored)
}

/// Each `--design SOURCE=FILE` file, stored in `store` under `info` as a data
/// table the prediction's identity depends on, by stream source.
#[expect(clippy::disallowed_methods, reason = "reads each `--design` file, declared `#[input(identity)]` on `PredictFlags`, to store it as a `DataTable` the prediction's identity depends on")]
#[allow(clippy::result_large_err)] // the store's error carries the paths a person acts on, returned once
fn design_deps(
    store: &store::Store,
    specs: &[String],
    info: &store::RunInfo,
) -> Result<BTreeMap<String, store::Dep<crate::camdl_store::DataTable>>, String> {
    let mut design = BTreeMap::new();
    for spec in specs {
        let (source, path) = spec.split_once('=').ok_or_else(|| format!("--design {spec:?}: expected SOURCE=FILE"))?;
        let bytes = std::fs::read(path).map_err(|e| format!("--design {spec:?}: cannot read {path}: {e}"))?;
        let table = store::Hashed::new(
            <crate::camdl_store::Table as store::Content>::from_bytes(&bytes).map_err(|e| e.to_string())?,
        );
        let attributes = crate::camdl_store::TableAttributes { stream: source.to_string(), path: path.to_string() };
        let dep = store
            .put::<crate::camdl_store::DataTable>(table, &attributes, &store::Provenance::none(), info)
            .and_then(|s| s.dep(<crate::camdl_store::DataTable as store::ContentArtifact>::FILE))
            .map_err(|e| format!("storing the design file of `{source}`: {e}"))?;
        design.insert(source.to_string(), dep);
    }
    Ok(design)
}

/// A stored prediction posed again from its identity alone: the arguments
/// and the parameter source that compute it. The files the arguments name
/// (a fixed point's model, point and data, and any design file) are copies
/// of the stored ones, in `scratch`.
pub(crate) struct Reposed {
    pub args: crate::args::PredictArgs,
    pub source: PredictSource,
    /// Per stream source, a copy of the stored lines the prediction
    /// conditions on: a stored fit problem's training lines, or a fixed
    /// point's stored data table.
    pub conditioned: BTreeMap<String, String>,
    /// The step the problem writes (`[config] dt`, a fixed point's `--dt`),
    /// which the dt rule resolves against the model's own.
    pub config_dt: f64,
    /// The rows `--data` and `--data-held-out` supplied to the prediction, as
    /// its identity holds them.
    pub supplied: crate::fit::supplied_rows::SuppliedRows,
    _scratch: tempfile::TempDir,
}

impl Reposed {
    /// The compiled model the prediction runs, as an IR file, and the
    /// problem whose `[data]` binds its streams.
    pub(crate) fn model_and_problem(&self) -> (&Path, &crate::fit::config_v2::Problem) {
        match &self.source {
            PredictSource::Posterior(fit) => (fit.model_ir.as_path(), &fit.config.problem),
            PredictSource::FixedPoint(p) => (p.model_ir.as_path(), &p.problem),
        }
    }
}

/// Pose the prediction `stored` again from its identity, its options and its
/// stored inputs, for `camdl score`. Its run store is `store`; a fixed
/// point's inputs are stored again under `info` in the store `request`
/// names, where they are already stored. A fixed point is posed on its
/// stored conditioned lines under the cut its identity records
/// ([`crate::fit::fixed_point::PointRows::Stored`]), so no file but the
/// stored ones is read. `check` is called with the model, the step and the
/// stored conditioned lines by source before anything is computed.
pub(crate) fn repose(
    out: &crate::out::Out,
    store: &store::Store,
    stored: &store::Stored<crate::fit_store::Prediction>,
    info: &store::RunInfo,
    request: &store::StoreRequest,
    check: &dyn Fn(&Path, f64, &BTreeMap<String, String>) -> Result<(), String>,
) -> Result<Reposed, String> {
    use crate::args::types::{CovariateSpec, ForwardBackend, Grid, SweepSpec};
    let mut conditioned: BTreeMap<String, String> = BTreeMap::new();
    let id = stored.identity();
    let settings: serde_json::Value =
        serde_json::from_str(&id.options.settings).map_err(|e| format!("the prediction's options: {e}"))?;
    let bad = |what: &str| format!("internal error: the prediction's options hold no valid `{what}`");
    let strings = |v: &serde_json::Value| -> Vec<String> {
        match v {
            serde_json::Value::String(s) => vec![s.clone()],
            serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
            _ => Vec::new(),
        }
    };
    let scratch = tempfile::Builder::new()
        .prefix("camdl-score-")
        .tempdir()
        .map_err(|e| format!("cannot make a scratch directory: {e}"))?;
    let write = |rel: &str, bytes: &[u8]| -> Result<String, String> {
        let path = scratch.path().join(rel);
        std::fs::create_dir_all(path.parent().expect("a file in the scratch directory")).map_err(|e| e.to_string())?;
        std::fs::write(&path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        Ok(path.to_string_lossy().into_owned())
    };
    let table_bytes = |dep: &store::Dep<crate::camdl_store::DataTable>| -> Result<Vec<u8>, String> {
        let t: store::Stored<crate::camdl_store::DataTable> = store
            .get(dep.id())
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("the data table {} the prediction names is not stored", dep.id().key().short12()))?;
        crate::camdl_store::read_stored(&t, <crate::camdl_store::DataTable as store::ContentArtifact>::FILE)
    };

    // The requests the prediction recorded, as the options that ask for them
    // again of the same fit; the recomputation's run id checks that they did.
    let asked = crate::fit::prediction_request::ResolvedPredict::from_settings(&settings)?.flags();
    let mut flags = crate::args::PredictFlags {
        condition: asked.condition,
        horizon: asked.horizon,
        origin: asked.origin,
        parameter_update: Some(asked.parameter_update),
        n_draws: Some(settings["n_draws"].as_u64().ok_or_else(|| bad("n_draws"))? as usize),
        seed: Some(settings["seed"].as_u64().ok_or_else(|| bad("seed"))?),
        stream: strings(&settings["stream"]),
        scenarios: strings(&settings["scenarios"]),
        enable: strings(&settings["enable"]),
        disable: strings(&settings["disable"]),
        particles: settings["particles"].as_u64().map(|n| n as usize),
        state_source: match &settings["state_source"] {
            serde_json::Value::Null => None,
            v => Some(serde_json::from_value(v.clone()).map_err(|_| bad("state_source"))?),
        },
        replicates: settings["replicates"].as_u64().map(|n| n as usize),
        ..Default::default()
    };
    flags.forcing_extrapolation.allow_forcing_extrapolation =
        settings["allow_forcing_extrapolation"].as_bool().ok_or_else(|| bad("allow_forcing_extrapolation"))?;
    for s in settings["sweep"].as_array().ok_or_else(|| bad("sweep"))? {
        let name = s[0].as_str().ok_or_else(|| bad("sweep"))?.to_string();
        let values: Vec<f64> = s[1].as_array().ok_or_else(|| bad("sweep"))?.iter().filter_map(|v| v.as_f64()).collect();
        flags.sweep.push(SweepSpec { name, grid: Grid::List(values) });
    }
    if let Some(cov) = settings["forecast"]["covariates"].as_object() {
        for (forcing, statement) in cov {
            let statement = statement.as_str().ok_or_else(|| bad("forecast.covariates"))?;
            flags.covariate.push(format!("{forcing}={statement}").parse::<CovariateSpec>()?);
        }
    }
    if let Some(design) = settings["forecast"]["design"].as_object() {
        for (source, provenance) in design {
            let provenance = provenance.as_str().ok_or_else(|| bad("forecast.design"))?;
            flags.design_provenance.push(format!("{source}={provenance}").parse::<crate::args::types::DesignProvenanceSpec>()?);
        }
    }
    for (source, dep) in &id.options.design {
        let path = write(&format!("design/{source}.tsv"), &table_bytes(dep)?)?;
        flags.design.push(format!("{source}={path}"));
    }
    let posterior = crate::args::PosteriorFlags {
        by_chain: settings["by_chain"].as_bool().unwrap_or(false),
        exclude_chains: settings["excluded_chains"].as_array().map(|ids| {
            ids.iter().filter_map(|c| c.as_u64().map(|c| c.to_string())).collect::<Vec<_>>().join(",")
        }),
        chains: None,
        data_held_out: Vec::new(),
        model: None,
    };

    let (text, source, fixed_point, data) = match &id.source {
        crate::fit_store::ParameterSourceRecord::Posterior { draws, .. } => {
            let run: store::Stored<crate::fit_store::FitRun> = store
                .get(draws.id())
                .map_err(|e| e.to_string())?
                .ok_or_else(|| format!("the fit run {} the prediction's draws came from is not stored", draws.id().key().short12()))?;
            let text = run.folder().to_string_lossy().into_owned();
            let opened = crate::fit_store::open_fit(store, &text)?;
            // The model file is the one the prediction's invocation recorded,
            // not the run's latest: another file may have been fitted to the
            // same run since. The quantities are the prediction's own, which
            // its identity holds: those of the file that invocation compiled
            // or `--model` gave.
            let handle = store::Handle::IdPrefix(stored.id().key().to_hex());
            let shown = crate::camdl_store::shown_for(store, &handle, opened.fit.model.id().key())?;
            let quantities = match &id.quantities {
                Some(q) => Some((q.clone(), crate::fit_store::read_quantities(store, q)?)),
                None => None,
            };
            let opened = opened.reposed(shown, quantities)?;
            let fit = std::sync::Arc::new(opened);
            fit.record_source(store, info)?;
            let spec = fit.config.problem.data_spec().map_err(|e| format!("the fit binds no data: {e}"))?;
            let (model, _) = crate::util::load_ir(&fit.model_ir.to_string_lossy())?;
            conditioned = crate::fit::stream_bindings::StreamBindings::resolve(&model, spec)?
                .training_by_source()
                .iter()
                .map(|(s, p)| (s.clone(), p.clone()))
                .collect();
            check(&fit.model_ir, fit.config.problem.config.dt, &conditioned)?;
            (text, PredictSource::Posterior(fit), crate::args::FixedPointFlags::default(), Vec::new())
        }
        crate::fit_store::ParameterSourceRecord::FixedPoint { model, trained_through, .. } => {
            let record = serde_json::to_value(&id.source).map_err(|e| e.to_string())?;
            let point = &record["FixedPoint"];
            let name = store
                .listings(&store::Handle::IdPrefix(stored.id().key().to_hex()))
                .ok()
                .and_then(|l| l.answering()?.attributes::<crate::fit_store::Prediction>())
                .map(|a| a.model)
                .unwrap_or_else(|| "model".to_string());
            let mut envelope = crate::fit_store::stored_envelope(store, model, &name)?;
            let handle = store::Handle::IdPrefix(stored.id().key().to_hex());
            let shown = crate::camdl_store::shown_for(store, &handle, model.id().key())?;
            shown.restore(&handle, &mut envelope);
            let reposed = shown.source_of();
            if let Some(q) = &id.quantities {
                let qs: store::Stored<crate::camdl_store::Quantities> = store
                    .get(q.id())
                    .map_err(|e| e.to_string())?
                    .ok_or("the prediction's quantities are not stored")?;
                let bytes = crate::camdl_store::read_stored(&qs, <crate::camdl_store::Quantities as store::ContentArtifact>::FILE)?;
                let content = <crate::camdl_store::QuantitiesContent as store::Content>::from_bytes(&bytes).map_err(|e| e.to_string())?;
                envelope.model.quantities = content.quantities()?;
                envelope.model.contrasts = content.contrasts()?;
            }
            let model_path = write(
                &format!("{name}.ir.json"),
                serde_json::to_string(&envelope).map_err(|e| e.to_string())?.as_bytes(),
            )?;
            let mut values = toml::Table::new();
            for (p, v) in point["params"]["values"].as_object().ok_or_else(|| bad("params"))? {
                values.insert(p.clone(), toml::Value::Float(v.as_f64().ok_or_else(|| bad("params"))?));
            }
            let params = write("point.toml", toml::to_string(&values).map_err(|e| e.to_string())?.as_bytes())?;
            let numerics = &point["numerics"];
            let backend = match numerics["backend"].as_str() {
                Some("ChainBinomial") => ForwardBackend::ChainBinomial,
                Some("Gillespie") => ForwardBackend::Gillespie,
                Some("Ode") => ForwardBackend::Ode,
                _ => return Err(bad("numerics.backend")),
            };
            let binomial = match numerics["binomial"].as_str() {
                Some("Btpe") => sim::rng::BinomialAlgorithm::Btpe,
                Some("Btrs") => sim::rng::BinomialAlgorithm::Btrs,
                _ => return Err(bad("numerics.binomial")),
            };
            let mut data = Vec::new();
            for (source, dep) in &id.data {
                let path = write(&format!("data/{source}.tsv"), &table_bytes(dep)?)?;
                conditioned.insert(source.clone(), path.clone());
                // `--data` binds leaves: every block reading the source, to
                // its one file, as the prediction's own `--data` did.
                for o in envelope.model.observations.iter().filter(|o| &o.source == source) {
                    data.push(crate::args::types::DataSpec::Named { name: o.name.clone(), path: PathBuf::from(&path) });
                }
            }
            check(Path::new(&model_path), numerics["dt"].as_f64().ok_or_else(|| bad("numerics.dt"))?, &conditioned)?;
            let fixed_point = crate::args::FixedPointFlags {
                params: vec![PathBuf::from(params)],
                backend: Some(backend),
                dt: Some(numerics["dt"].as_f64().ok_or_else(|| bad("numerics.dt"))?),
                binomial: (backend == ForwardBackend::ChainBinomial).then_some(binomial),
                allow_degenerate_rates: numerics["allow_degenerate_rates"].as_bool().ok_or_else(|| bad("numerics"))?,
                ..Default::default()
            };
            let point = crate::fit::fixed_point::resolve(
                out,
                &model_path,
                &data,
                crate::fit::fixed_point::PointRows::Stored {
                    trained_through: *trained_through,
                    targets: if stored.identity().conditioning.is_empty() {
                        crate::fit::supplied_rows::stored_target_records(stored)?
                    } else {
                        BTreeMap::new()
                    },
                },
                &fixed_point,
                None,
                flags.forcing_extrapolation.allow_forcing_extrapolation,
                crate::util::CompileSettings::resolve(false, false),
                info,
                request,
                Some(reposed),
            )?;
            (model_path, PredictSource::FixedPoint(std::sync::Arc::new(point)), fixed_point, data)
        }
    };
    let args = crate::args::PredictArgs { source: Some(text), from_manifest: None, data, flags, posterior, fixed_point };
    let config_dt = match &source {
        PredictSource::Posterior(fit) => fit.config.problem.config.dt,
        PredictSource::FixedPoint(p) => p.problem.config.dt,
    };
    // A fixed point carries supplied rows only when its identity holds
    // conditioning rows past `--holdout-after` (a later `--origin`).
    let supplied = match &source {
        PredictSource::Posterior(_) => crate::fit::supplied_rows::SuppliedRows::stored(store, stored)?,
        PredictSource::FixedPoint(_) if !stored.identity().conditioning.is_empty() => {
            crate::fit::supplied_rows::SuppliedRows::stored(store, stored)?
        }
        PredictSource::FixedPoint(_) => crate::fit::supplied_rows::SuppliedRows::default(),
    };
    Ok(Reposed { args, source, conditioned, config_dt, supplied, _scratch: scratch })
}

/// A stored prediction computed again with outcomes bound.
pub(crate) struct Recomputed {
    /// The run id of the prediction computed: the stored one's, when it was
    /// posed again faithfully.
    pub id: store::Key,
    /// Its identity's record form, to name where it departs from the stored
    /// prediction's.
    pub record: serde_json::Value,
    /// Every file it wrote, by its path in the prediction's folder.
    pub files: BTreeMap<String, Vec<u8>>,
    pub scored: crate::fit::scoring::Scored,
    /// Each forcing the computation held outside its range, under
    /// `--allow-forcing-extrapolation`.
    pub forcings_held: Vec<score::trace::PrequentialWarning>,
}

/// Compute the prediction `reposed` poses again with `binding` bound, into a
/// scratch directory, under `info`.
#[expect(clippy::disallowed_methods, reason = "reads back the files this process wrote in its scratch directory, which `camdl score` compares with the stored prediction's")]
pub(crate) fn recompute(
    out: &crate::out::Out,
    reposed: &Reposed,
    info: &store::RunInfo,
    binding: &crate::fit::scoring::OutcomeBinding,
) -> Result<Recomputed, String> {
    // A forcing held is recorded in the score, not said as it is met.
    let forcing = crate::forcing_extrapolation::ForcingPolicy::recording(
        reposed.args.flags.forcing_extrapolation.allow_forcing_extrapolation,
    );
    let _forcing_route = forcing.install();
    let compile = crate::util::CompileSettings::resolve(false, false);
    let outcome = run_predict(
        out,
        &reposed.args,
        compile,
        reposed.source.clone(),
        info,
        store::Reuse::Force,
        Some(binding),
        Some(&reposed.supplied),
    )?;
    let Outcome::Computed(o) = outcome else {
        return Err("internal error: a score's prediction was reused rather than computed".into());
    };
    let store = o.stored.source.store()?;
    let design = design_deps(&store, &o.stored.design, info)?;
    let (identity, attributes) = o.stored.source.identity(&o.stored.options, design, &o.stored.supplied, info)?;
    let planned = store
        .plan::<crate::fit_store::Prediction>(&[(identity.clone(), attributes)])
        .map_err(|e| e.to_string())?;
    let id = planned.first().ok_or("internal error: the store planned no prediction")?.id.key();
    let mut files = BTreeMap::new();
    let mut stack = vec![o.stored.dir.path().to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).map_err(|e| format!("cannot read {}: {e}", d.display()))? {
            let path = e.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let name = path.strip_prefix(o.stored.dir.path()).expect("under the scratch directory").to_string_lossy().into_owned();
                files.insert(name, std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?);
            }
        }
    }
    Ok(Recomputed {
        id,
        record: serde_json::to_value(store::Identity::record(&identity)).map_err(|e| e.to_string())?,
        files,
        scored: o.scored,
        forcings_held: forcing.trace_warnings(),
    })
}

/// The identity and attributes of the prediction of the run `fit` names under
/// `options`: the run's draws and its problem, every option that changes
/// what is written, and the supplied rows' conditioning tables and target
/// rows.
pub(crate) fn prediction_identity(
    fit: &crate::fit_store::OpenedFit,
    options: &PredictOptions,
    design: std::collections::BTreeMap<String, store::Dep<crate::camdl_store::DataTable>>,
    conditioning: std::collections::BTreeMap<String, store::Dep<crate::camdl_store::DataTable>>,
    target_rows: std::collections::BTreeMap<String, store::Hashed<crate::fit::conditioning_rows::TargetRowRecord>>,
) -> Result<(crate::fit_store::PredictIdentity, crate::fit_store::PredictionAttributes), String> {
    let run = fit.fit.run.as_ref().ok_or("a prediction is made from a run, and the handle names a problem")?;
    identity_from(
        crate::fit_store::ParameterSource::Posterior { draws: run.dep_all(), problem: fit.fit.problem.dep_all() },
        std::collections::BTreeMap::new(),
        fit.prediction_quantities()?,
        options,
        design,
        (conditioning, target_rows),
        fit.model_name(),
    )
}

/// The identity and attributes of a prediction whose parameters come from
/// `source`, conditioned on `data`, evaluating `quantities`, under `options`
/// with the `--design` tables `design` and the supplied rows `supplied` (the
/// conditioning tables and the target-row records); `model` is the model
/// file's stem.
fn identity_from(
    source: crate::fit_store::ParameterSource,
    data: std::collections::BTreeMap<String, store::Dep<crate::camdl_store::DataTable>>,
    quantities: Option<store::Dep<crate::camdl_store::Quantities>>,
    options: &PredictOptions,
    design: std::collections::BTreeMap<String, store::Dep<crate::camdl_store::DataTable>>,
    supplied: (std::collections::BTreeMap<String, store::Dep<crate::camdl_store::DataTable>>, std::collections::BTreeMap<String, store::Hashed<crate::fit::conditioning_rows::TargetRowRecord>>),
    model: String,
) -> Result<(crate::fit_store::PredictIdentity, crate::fit_store::PredictionAttributes), String> {
    use crate::fit_store::{PredictIdentity, PredictionAttributes};
    let kinds = options.requests.kinds();
    let (conditioning, target_rows) = supplied;
    let identity = PredictIdentity {
        source,
        data,
        conditioning,
        target_rows,
        quantities,
        options: crate::fit_store::PredictOptions {
            requests: kinds,
            settings: settings_text(options)?,
            design,
        },
    };
    let attributes = PredictionAttributes { requests: kinds.label().to_string(), scenarios: options.scenarios.clone(), model };
    Ok((identity, attributes))
}

/// `options` as a prediction's identity holds them: the canonical JSON of
/// their encoding, refused when a value is not finite.
pub(crate) fn settings_text(options: &PredictOptions) -> Result<String, String> {
    crate::canonical_json::ensure_finite(options)?;
    let settings = serde_json::to_value(options).map_err(|e| e.to_string())?;
    serde_json::to_string(&crate::canonical_json::canonical(&settings)).map_err(|e| e.to_string())
}

/// The stored prediction of the run `fit` names under `options`, if one is
/// stored in `store`.
pub(crate) fn stored_prediction(
    store: &store::Store,
    fit: &crate::fit_store::OpenedFit,
    options: &PredictOptions,
) -> Result<Option<store::Stored<crate::fit_store::Prediction>>, String> {
    // A table's derived prediction reads no design file and is given no rows.
    let (identity, attributes) = prediction_identity(
        fit,
        options,
        std::collections::BTreeMap::new(),
        std::collections::BTreeMap::new(),
        std::collections::BTreeMap::new(),
    )?;
    let planned = store.plan::<crate::fit_store::Prediction>(&[(identity, attributes)]).map_err(|e| e.to_string())?;
    match planned.first() {
        Some(p) => store.get(&p.id).map_err(|e| e.to_string()),
        None => Ok(None),
    }
}

/// One fit leaf's loaded observed series: its logical stream, stratum, times,
/// observed cells (`None` = a hole), and per-observation auxiliary columns
/// (e.g. a survey denominator `n = n_examined`) aligned 1:1 with `times`.
struct LeafObs {
    source: String,
    stratum: Vec<(String, String)>,
    times: Vec<f64>,
    /// What each observed row covers, per the stream's declaration — the same
    /// schedule the fit's likelihood scored, so the predictive's first bin
    /// opens where the likelihood's did (gh#702, gh#833).
    stream_times: sim::inference::StreamTimes,
    observed: Vec<Option<f64>>,
    /// `aux[i]` = the design `(column, value)` pairs of the row at `times[i]`,
    /// whether or not the row has a value. Carried into the free-forward
    /// predictive so a data-supplied denominator (`binomial(n = n_examined,
    /// …)`) draws `y_rep ~ binomial(n_examined, p̂)` rather than
    /// `binomial(0, …) = 0`, at a row whose value is `NA` too (gh#1430). A
    /// row's own `aux` is empty when it has no value, because the filter
    /// assimilates nothing there.
    aux: Vec<Vec<(String, f64)>>,
    /// The leaf's rows as read, with what each measures; the free-forward
    /// rows past the data continue from the last of them. The first
    /// `n_conditioning` are conditioning rows; the rest are target rows
    /// supplied to the prediction, which carry no value.
    rows: Vec<crate::fit::observed_rows::ObservedRow>,
    n_conditioning: usize,
}

/// What `camdl predict` did: computed a prediction whose files wait to be
/// stored, or found it already stored.
enum Outcome {
    Computed(PredictOutcome),
    Reused { stored: store::Stored<crate::fit_store::Prediction>, source: PredictSource },
}

/// What a prediction reads from where its parameters come from, besides the
/// parameters: the problem the parameters were fitted on (its model, its
/// data, its settings), the sampler, the rows that trained, and the IR the
/// engine runs.
struct SourceReads {
    /// The problem half a replay reads: model, data, fixed, estimate.
    config: crate::fit::config_v2::Problem,
    /// The binomial sampler every simulation of the prediction draws with:
    /// the fit run's, or a fixed point's `--binomial`.
    binomial: sim::rng::BinomialAlgorithm,
    /// What the manifests name as the source the bands replay: the fit run's
    /// id, or a fixed point's key.
    run_id: String,
    /// The particle count the fit gives its predictions' filters
    /// ([`FitParticles::of`]); [`FitParticles::DEFAULT`] for a fixed point.
    fit_particles: FitParticles,
    selection: Option<ChainSelection>,
    /// The posterior cloud, or the point's copies.
    posterior: PosteriorDraws,
    /// The compiled IR every cell of the engine loads.
    compiled_ir: String,
    /// The digest of the stored compiled model the prediction's identity
    /// names: the fit problem's, or the fixed point's.
    stored_model: store::Key,
    _ir_tmp: Option<PathBuf>,
    /// The copy of the run's files, which the contrasts fork from; `None`
    /// for a fixed point.
    run_dir: Option<PathBuf>,
    partition: crate::fit::training_partition::RecordedPartition,
    /// Each stream's held-out rows without their values; empty for a fixed
    /// point, which keeps none.
    held_out: BTreeMap<String, Vec<u8>>,
    schema: Option<ObsSchema>,
}

impl SourceReads {
    /// Read the fit run `fit` holds, or the fixed point `p`.
    fn of(
        out: &crate::out::Out,
        args: &crate::args::PredictArgs,
        compile: crate::util::CompileSettings,
        source: &PredictSource,
    ) -> Result<SourceReads, String> {
        let fit = match source {
            PredictSource::Posterior(fit) => fit,
            PredictSource::FixedPoint(p) => {
                let point = PosteriorDraws::plug_in(
                    p.point.clone(),
                    args.flags.n_draws.unwrap_or(DEFAULT_PREDICT_DRAWS),
                    p.simulator.backend(),
                )?;
                let (identity, _) = identity_from(
                    crate::fit_store::ParameterSource::FixedPoint {
                        model: p.model.clone(),
                        params: p.params.clone(),
                        numerics: p.numerics.clone(),
                        trained_through: p.trained_through,
                    },
                    p.data.clone(),
                    Some(p.quantities.clone()),
                    &PredictOptions::defaults(),
                    BTreeMap::new(),
                    (BTreeMap::new(), p.targets.clone()),
                    p.model_name.clone(),
                )?;
                return Ok(SourceReads {
                    config: p.problem.clone(),
                    binomial: p.simulator.binomial(),
                    // The point, its model, its numerics, its data and its
                    // rows after the cut: the prediction's identity without
                    // its options.
                    run_id: store::Identity::key(&(identity.source, (identity.data, identity.target_rows))).to_hex(),
                    fit_particles: FitParticles::DEFAULT,
                    selection: None,
                    posterior: point,
                    compiled_ir: p.model_ir.to_string_lossy().into_owned(),
                    stored_model: p.model.digest(),
                    _ir_tmp: None,
                    run_dir: None,
                    partition: crate::fit::training_partition::RecordedPartition::Given(p.partition.clone()),
                    held_out: BTreeMap::new(),
                    schema: Some(ObsSchema::from_model(&crate::util::load_ir(&p.model_ir.to_string_lossy())?.0)),
                });
            }
        };
        // 1. The run the handle names (`@label`, a run-id prefix, its folder),
        //    read through the store into a copy of its files.
        let run_dir = fit.run_dir().expect("a run handle has its files").to_path_buf();
        let segment = fit.segment.clone();
        let config = fit.config.clone();
        // The sampler the fit's method ran, as written in fit.toml; the leaf's own
        // record, read in forecast mode, takes precedence (gh#747).
        let configured_binomial = config.method().ok().map(|m| m.algorithm.binomial());
        // D78: every simulation this command runs — the forecast's filters, the
        // one-step filters, the free-forward replay and its `y_rep` draws, the
        // contrast forks — draws with the binomial sampler the fit ran, read from
        // its leaf. The guarantee is the same sampler and recorded configuration,
        // not the fit's realised random numbers.
        let binomial = crate::fit::forecast_output::fit_binomial(&run_dir, configured_binomial)?;
        // gh#896: everything predict writes goes under a directory keyed by the
        // run it read, so a second run's predict cannot overwrite this one's and
        // every file is attributable to one run.
        let run_id: String = fit.fit.run.as_ref().expect("a run handle names a run").id().key().to_hex();
        // The filters' particle count when no flag sets it.
        let fit_particles = FitParticles::of(&config);
        // The problem half is all a replay reads: model, data, fixed, estimate.
        let config = config.problem;

        // 2. Resolve the posterior — by artifact. A point-estimate fit is refused.
        //    `--exclude-chains` is parsed at the boundary into a typed selection and
        //    applied to the cloud through the draws authority (one filter, once).
        let selection =
            ChainSelection::from_flags(args.posterior.chains.as_deref(), args.posterior.exclude_chains.as_deref())?;
        let fit_result = FitResult::resolve(out, &segment, &run_dir, selection.clone())?;
        let posterior = match fit_result.into_treatment() {
            ParamTreatment::Posterior(pd) => pd,
            ParamTreatment::Winner { method, name, backend } => winner_point(args, &run_dir, method, name, backend)?,
            ParamTreatment::PlugIn { method, name } => {
                return Err(plugin_refusal(method, &name, args.source.as_deref().unwrap_or("<run>")))
            }
        };

        // A chain selection actually dropped chains — warn loudly (non-quietable),
        // naming the dropped chains and the bias direction, before any output.
        if let (Some(info), Some(sel)) = (posterior.selection(), selection.as_ref()) {
            warn_active_selection(out, sel.polarity(), info, crate::out::paint::stderr());
        }

        // 3. Resolve the model IR. Prefer the IR archived in the fit leaf at
        //    `fit run` time (gh#322 — a self-contained, portable run); fall back to
        //    recompiling the loose `.camdl` recorded in the config only when the
        //    archive is absent (a run produced before IR archival landed). The
        //    archived IR is itself a compiled-IR path, so the engine's per-cell
        //    recompile (`job.model`, below) loads it directly.
        let archived_ir = segment.join("model.ir.json");
        let (compiled_ir, _ir_tmp): (String, Option<std::path::PathBuf>) = if archived_ir.is_file() {
            (archived_ir.to_string_lossy().into_owned(), None)
        } else {
            // `camdl predict` replays forward trajectories from stored draws — it never
            // recomputes an ODE gradient, so compile lean (`needs_state_grad = false`,
            // gh#439 A2).
            crate::util::resolve_ir_path(&config.model.camdl, false, compile)?
        };
        let schema = crate::run_meta::read_fit_sidecar(&segment)?.and_then(|s| s.schema);
        Ok(SourceReads {
            config,
            binomial,
            run_id,
            fit_particles,
            selection,
            posterior,
            compiled_ir,
            stored_model: fit.fit.model.digest(),
            _ir_tmp,
            run_dir: Some(run_dir),
            partition: crate::fit::training_partition::RecordedPartition::FitSegment(segment),
            held_out: fit.fit.held_out.clone(),
            schema,
        })
    }
}

/// The one point an optimizer run (`method`, on `backend`) predicts from: its
/// winner, read as `fit summary --params-only` prints it, as `--n-draws`
/// copies (default [`DEFAULT_PREDICT_DRAWS`]) labelled `plug_in`, as a point
/// given in a file is ([`PosteriorDraws::plug_in`]). Each copy runs under its
/// own seed, so a free-forward band pools that many trajectories.
fn winner_point(
    args: &crate::args::PredictArgs,
    run_dir: &Path,
    method: FitAlgorithm,
    name: String,
    backend: crate::args::types::ForwardBackend,
) -> Result<PosteriorDraws, String> {
    let text = crate::fit::fit_summary::winner_params_toml(run_dir)?;
    let table: toml::Table = text.parse().map_err(|e| format!("the winning point of the '{name}' run: {e}"))?;
    let mut point = IndexMap::new();
    for (k, v) in &table {
        let x = match v {
            toml::Value::Float(f) => *f,
            toml::Value::Integer(i) => *i as f64,
            other => return Err(format!("the winning point of the '{name}' run: '{k}' is not a number: {other}")),
        };
        point.insert(k.clone(), x);
    }
    let mut pd = PosteriorDraws::plug_in(point, args.flags.n_draws.unwrap_or(DEFAULT_PREDICT_DRAWS), backend)?;
    pd.name = name;
    pd.method = Some(method);
    Ok(pd)
}

/// The prediction `args` pose from `source`, computed into a scratch
/// directory, or found stored under `info` when `reuse` allows it.
///
/// `binding` is `camdl score`'s: the outcomes of the rows the prediction
/// predicts. Bound, they change no weight and draw no random number, so the
/// files written are the prediction's own; the rows they score come back in
/// [`PredictOutcome::scored`]. Every engine reads the prediction's own rows:
/// an outcome is only evaluated, as a held-out cell of a target row or
/// against a free-forward or forecast row, and an outcome row after the rows
/// a one-step prediction predicts is refused.
///
/// `restored` is the supplied rows of a stored prediction posed again from
/// its identity; `None` binds the rows `args.data` and
/// `args.posterior.data_held_out` supply to a prediction from a stored fit.
#[allow(clippy::too_many_arguments)]
fn run_predict(
    out: &crate::out::Out,
    args: &crate::args::PredictArgs,
    compile: crate::util::CompileSettings,
    source: PredictSource,
    info: &store::RunInfo,
    reuse: store::Reuse,
    binding: Option<&crate::fit::scoring::OutcomeBinding>,
    restored: Option<&crate::fit::supplied_rows::SuppliedRows>,
) -> Result<Outcome, String> {
    run_predict_with_checkpoints(out, args, compile, source, info, reuse, binding, restored, None)
}

#[allow(clippy::too_many_arguments)]
fn run_predict_with_checkpoints(
    out: &crate::out::Out,
    args: &crate::args::PredictArgs,
    compile: crate::util::CompileSettings,
    source: PredictSource,
    info: &store::RunInfo,
    reuse: store::Reuse,
    binding: Option<&crate::fit::scoring::OutcomeBinding>,
    restored: Option<&crate::fit::supplied_rows::SuppliedRows>,
    precomputed_checkpoints: Option<&[crate::fit::forecast_driver::OriginCheckpoint]>,
) -> Result<Outcome, String> {
    let SourceReads {
        config,
        binomial,
        run_id,
        fit_particles,
        selection,
        posterior,
        compiled_ir,
        stored_model,
        _ir_tmp,
        run_dir,
        partition,
        held_out,
        schema,
    } = SourceReads::of(out, args, compile, &source)?;
    let no_overlay = source.no_overlay();
    // Every file is written into a scratch directory, then stored as one
    // prediction.
    let scratch = tempfile::Builder::new().prefix("camdl-predict-").tempdir()
        .map_err(|e| format!("cannot make a scratch directory: {e}"))?;
    let particles = PredictParticles::resolve(args.flags.particles, fit_particles)?;
    // The label the artifact carries, read off the cloud: `posterior` for a
    // fit's draws, `plug_in` for a fixed point's copies.
    let treatment_kind = posterior.treatment();

    let (mut model, _) = crate::util::load_ir(&compiled_ir)?;
    // Every engine below runs the model at `compiled_ir`, so it must be the
    // stored compile the prediction's identity names.
    crate::camdl_store::require_stored_model(&model, stored_model, "prediction", &compiled_ir)?;

    // 2b. The requests this predict computes, resolved once against the fit:
    // nothing below reads `--condition` or `--horizon`. The one-step engine is
    // gated by a backend witness ([`FilterableFit`]), which resolution has
    // already checked: `one_step_fit` is `Some` exactly when it runs.
    use crate::fit::prediction_request::{Engine, FitKind, ResolvedPredict};
    let requests = ResolvedPredict::from_command(
        args.flags.request_flags(),
        &FitKind::of(&posterior),
        &crate::fit::forecast_plan::ModelTimes::of(&model),
    )?;
    let want_free_forward = requests.has(Engine::FreeForward);
    let forecast_reach = requests.forecast_reach();
    let one_step_fit: Option<FilterableFit> = requests
        .has(Engine::OneStep)
        .then(|| {
            FilterableFit::from_posterior(posterior.clone()).map_err(|why| match treatment_kind {
                TreatmentKind::Posterior => one_step_refusal(why, posterior.method, &posterior.name),
                TreatmentKind::PlugIn => fixed_point_one_step_refusal(why),
            })
        })
        .transpose()?;
    if forecast_reach.is_some() {
        crate::fit::forecast_output::refuse_unsupported(args)?;
    }
    // D85: a filter runs for the one-step band and for the forecast. Its
    // particle count is in the address whenever one runs; where none runs,
    // `--particles` would be silently ignored, so it is refused.
    let runs_filter = requests.runs_filter();
    let parameter_update = requests.parameter_update();
    if args.flags.particles.is_some() && !runs_filter {
        return Err(particles_without_filter(posterior.backend, &match treatment_kind {
            TreatmentKind::PlugIn => format!("the {} backend has no one-step band", posterior.backend),
            TreatmentKind::Posterior => format!("the '{}' leaf ran on a backend with no one-step band", posterior.name),
        }));
    }

    // The options that key the output directory. A forecast's gain its design
    // inputs (D81) once its plan is built, so the forecast addresses its own
    // directory (`run_forecast`); every other request's is addressed below,
    // after the forecast branch.
    let options = PredictOptions {
        particles: runs_filter.then_some(particles.n),
        ..PredictOptions::of(args, requests, posterior.selection())
    };
    if !args.flags.design.is_empty() && forecast_reach.is_none() {
        return Err("--design supplies the design values of a forecast's targets, and this predict is \
                    not a forecast; pass --horizon DURATION."
            .to_string());
    }
    refuse_covariate_outside_forecast(args, forecast_reach.is_some())?;
    if forecast_reach.is_none() {
        let asked: Vec<&str> = [(args.flags.state_source.is_some(), "--state-source"), (args.flags.replicates.is_some(), "--replicates")]
            .into_iter().filter_map(|(set, f)| set.then_some(f)).collect();
        if !asked.is_empty() {
            return Err(format!(
                "{} sets how a forecast's latent states at its origin are computed, and this predict is not a \
                 forecast; pass --horizon DURATION.", asked.join(" and ")));
        }
    }
    // gh#616: `camdl predict` HAS the fit's data, so it resolves the model's
    // observation anchors rather than refusing them — and it must do so HERE,
    // before the horizon guard below and before any compile. Inheriting an
    // unresolved horizon would emit a single-snapshot "forecast" that reads as a
    // plausible plateau at exit 0.
    //
    // Resolving before `refuse_scenario_horizon` is also what makes that guard
    // meaningful: with a model horizon of `last_obs + 4 'weeks` and a scenario's
    // of `last_obs + 8 'weeks`, the comparison is between two REAL numbers that
    // differ, so the scenario's window is refused rather than silently dropped.
    // Two anchors that resolve to the SAME time still compare equal and are
    // allowed, which is the existing no-op precedent.
    let resolved_obs_anchors: Option<ir::anchor::ObsAnchorTimes> =
        if crate::obs_anchor::model_is_anchored(&model) {
            // The window the fit itself resolved, read the same way.
            Some(crate::obs_anchor::fit_window(&model, &config).map_err(|e| {
                format!("resolving this model's observation anchors from the fit's data: {e}")
            })?)
        } else {
            None
        };
    // The fit's `[simulate] from` and the anchors, through the one resolution
    // `fit run` used. A stored fit's archived model is already resolved (its
    // start a number), so this is a no-op there and the fit's start replays.
    if crate::obs_anchor::fit_resolves(&model, &config) {
        let moved = crate::obs_anchor::resolve_for_fit(&mut model, &config).map_err(|e| {
            format!("resolving this model's start and observation anchors from the fit's data: {e}")
        })?;
        crate::obs_anchor::report(out, &moved, &model);
    }
    // The start the fit ran from, which every cell's re-load of the IR is
    // moved to (`util::load_run_model`): a no-op on an archived model, whose
    // start is already this number.
    let fitted_t_start = model.simulation.t_start;
    let model = model;
    // A fit made under `allow_forcing_extrapolation` is predicted under it:
    // the predictive replays the fit's own model over its own horizon.
    // The fit's policy replaces the command's own for the rest of the
    // predict. A forcing the command's policy refused before this point has
    // already ended the command, so only what is evaluated from here on
    // differs.
    let _fit_forcing_route = (config.config.allow_forcing_extrapolation
        && !args.flags.forcing_extrapolation.allow_forcing_extrapolation)
        .then(|| {
            crate::forcing_extrapolation::ForcingPolicy::installed()
                .map(|p| p.allowing())
                .unwrap_or_else(|| crate::forcing_extrapolation::ForcingPolicy::new(true))
                .install()
        });
    // …and under its `allow_degenerate_rates`: a rate that collapsed to 0 in
    // the fit collapses to 0 in every replay of it (the one-step filters, the
    // free-forward replay, the forecast, the contrast forks), rather than
    // failing the replay of a model the fit ran. Carried on every model this
    // command compiles: `compiled` below and the models derived from it, and
    // the free-forward job's cells (`SimulateJob::eval`).
    let eval = crate::env::eval_settings(config.config.allow_degenerate_rates);
    // One calendar block for every sidecar manifest this run writes
    // (predictive / observed / quantities), read once off the model.
    let calendar = ir::caltime::CalendarAxis::from_model(&model).map_err(|e| e.to_string())?;
    // The simulator every run of this command integrates with: a fixed
    // point's, resolved from its flags under the fitting rule, or the fit's
    // own — its recorded backend and sampler, the step it ran at (the model's
    // declared dt, else the fit's `[config] dt`) and its model's integrator —
    // replayed with no flag over it. The one-step band re-filters the
    // observed series through the fitted model and the free-forward replay
    // runs it forward, both on this step: another step would be a different
    // process than the posterior describes (gh#708).
    let simulator = match &source {
        PredictSource::FixedPoint(p) => p.simulator.clone(),
        PredictSource::Posterior(_) => {
            let fitted = crate::simulator::StoredSimulator {
                name: run_id.clone(),
                backend: Some(posterior.backend),
                dt: crate::dt_rule::resolved_dt(model.simulation.dt, config.config.dt),
                integrator: model.simulation.integrator.clone(),
                binomial: Some(binomial),
                settings: None,
            };
            crate::simulator::Simulator::resolve(
                crate::simulator::ModelSimulate::of(&model.simulation),
                crate::simulator::WrittenSimulator::default(),
                crate::simulator::Basis::Replay(&fitted),
            )?
            .0
        }
    };
    let dt = simulator.dt().get();
    let binomial = simulator.binomial();

    // 3b. Parse the prospective scenario overlay (reusing simulate's ScenarioRef
    // surface). No `--scenario` → a single `fitted` row (the fitted model, no
    // overlay). Validate each ref against the model's presets up front so an
    // unknown `--scenario NAME` errors with the available presets, BEFORE any
    // simulation runs (the resolver's actionable message).
    let scenario_refs = args.flags.scenario_refs_named(no_overlay)?;
    let preset_names: Vec<String> =
        model.presets.iter().map(|p| p.name.clone()).collect();
    for sref in &scenario_refs {
        crate::sim_job::resolve_scenario_ref(sref, &preset_names)?;
    }
    // gh#561: every cell this command runs is handed `t_end_override: None`, so
    // it replays at the MODEL's horizon; a scenario's own `simulate { to }`
    // cannot move this command's window. Honouring it here would be a no-op, and
    // silently ignoring a declared horizon is the exact bug gh#561 is about.
    // Refuse, and name the two things that do work.
    //
    // gh#696 extended the free-forward band OUT TO that model horizon; it did
    // not make a per-scenario horizon reachable, so this refusal stands
    // unchanged and must keep firing.
    //
    // Only a genuine difference from the model horizon is refused: a preset
    // restating the run horizon is a no-op and keeps working.
    //
    // WHERE the refusal lands depends on what this run was asked for, because
    // the scenario overlay is a free-forward thing only — the one-step band
    // filters the OBSERVED data through the fitted model and carries no overlay
    // at all. When the tail is being built, this is a deterministic failure of
    // the tail, recorded below and reported in `report.json`; when it is not
    // (`--condition filter`), the scenario could never have been honoured by
    // anything this run produces, so it is a plain usage error with no artifact
    // to salvage.
    let scenario_horizon_refusal: Option<String> = scenario_refs.iter().find_map(|sref| {
        crate::util::refuse_scenario_horizon(
            &model, Some(sref.name()), "predict",
            "the predictive replays every scenario at the model's own horizon, \
             which is one window for the whole run",
        )
        .err()
    });
    if let Some(reason) = &scenario_horizon_refusal {
        if !want_free_forward {
            return Err(reason.clone());
        }
    }
    // The fitted model is the model the fit ran: its own `scenario` /
    // `enable` / `disable` (from the archived config) is the base of every
    // arm — the `fitted` row replays exactly it, a `--scenario` /
    // `--enable` / `--disable` arm applies its own changes on top, and the
    // one-step filter runs it. Said once, so a reader of the bands knows
    // which interventions the `fitted` row carries.
    let fit_base = crate::util::FitBase::of(&config)?;
    if !fit_base.is_empty() {
        out.say(format_args!(
            "predict: the fitted model runs the fit's own {}; every scenario \
             arm applies its changes on top of it",
            fit_base.describe()
        ));
    }
    // Layer 1 supports param-overlay scenarios cleanly; an intervention-toggling
    // scenario (enable/disable) replays correctly through the engine — the engine
    // recompiles the model per cell with the scenario's intervention set applied
    // (`apply_scenario_filter`) and simulates from t_start, so the schedule is
    // re-seated by construction (NOT a resume-from-saved-state path, so the gh#216
    // inference hazard does not apply to a forward replay). Should a future change
    // make a toggle unsupported, route it through the capability/validation path
    // (a loud error), never a silent baseline replay — see Guard 2.

    // 3c. Expand the parameter sweep into Cartesian grid cells, each a sorted
    // `(param, value)` list — the one expansion `simulate --sweep` uses too
    // (`crate::sweep`), so both verbs give the same `point_id` to the same
    // flags. No `--sweep` → a single empty cell, so the free-forward production
    // runs exactly once, byte-identical to the no-sweep path. A swept value
    // rides in the SAME draw/sweep tier as a draw (it OVERRIDES the swept
    // parameter in each draw row), so the resolver applies it below the
    // scenario tier. A scenario touching a swept parameter is refused (3d); on
    // the parameters it does touch, the scenario's tier applies.
    let sweep_points: Vec<Vec<(String, f64)>> = crate::sweep::expand_sweep_specs(&args.flags.sweep);
    let swept_params: std::collections::BTreeSet<String> =
        args.flags.sweep.iter().map(|s| s.name.clone()).collect();

    // Each swept parameter must be a real model parameter, named at most once —
    // a sweep over an undeclared (or duplicated) name would vary a `sweep:<param>`
    // column while the dynamics never move (a silent no-op).
    crate::sweep::check_swept_names(&args.flags.sweep, &model)?;

    // 3d. A scenario and a sweep on the SAME parameter is a hard error: the
    // scenario's `set` would override (its `scale` rescale) every sweep value,
    // so the grid would not vary that parameter (gh#572). Worded by the same
    // formatter as the engine's guard, over the same footprint
    // (`scenario_param_footprint`), so the commands cannot disagree. Checked
    // here rather than by the engine because predict folds the sweep into the
    // draw rows, which the engine sees as generated draws. Runs BEFORE any
    // simulation.
    if !swept_params.is_empty() {
        let varied = crate::params_resolver::coordinate_values(
            sweep_points.iter().flat_map(|cell| cell.iter().map(|(k, v)| (k.as_str(), *v))),
        );
        let mut refusals: Vec<String> = Vec::new();
        for sref in &scenario_refs {
            if let Some(msg) = crate::params_resolver::scenario_coordinate_collision(
                &model,
                sref,
                crate::params_resolver::UserCoordinate::Sweep,
                &varied,
            )? {
                refusals.push(msg);
            }
        }
        if !refusals.is_empty() {
            return Err(refusals.join("\n\nerror: "));
        }
    }

    // 4. Validate the draw schema BEFORE simulating: every draw column must be a
    // real model parameter (an unknown name is a stale/mis-keyed draw, never
    // silently dropped), and every model parameter must be covered (so none is
    // silently defaulted). The cloud is non-empty by construction, so [0] is safe.
    {
        use std::collections::HashSet;
        let model_params: HashSet<&str> =
            model.parameters.iter().map(|p| p.name.as_str()).collect();
        let draw_keys: HashSet<&str> =
            posterior.draws()[0].keys().map(|s| s.as_str()).collect();
        let mut unknown: Vec<&str> =
            draw_keys.iter().filter(|k| !model_params.contains(*k)).copied().collect();
        let mut missing: Vec<&str> =
            model_params.iter().filter(|p| !draw_keys.contains(*p)).copied().collect();
        unknown.sort();
        missing.sort();
        if !unknown.is_empty() {
            return Err(format!(
                "posterior draws contain parameter(s) the model does not declare: {} \
                 (the draws were produced against a different model)",
                unknown.join(", ")
            ));
        }
        if !missing.is_empty() {
            return Err(format!(
                "posterior draws do not cover model parameter(s): {} \
                 (every parameter must be present so none is silently defaulted)",
                missing.join(", ")
            ));
        }
    }

    // The standalone CompiledModel (used by the free-forward sink's observation
    // sampler AND the one-step filter) needs concrete parameter values to compile
    // — an estimated parameter has only a prior in the model. Seed it with the
    // first draw (which carries every parameter); each producer overrides per
    // draw, so these values only satisfy compilation.
    let mut model_for_obs = model.clone();
    if let Some(first) = posterior.draws().first() {
        for p in &mut model_for_obs.parameters {
            if let Some(&v) = first.get(&p.name) {
                p.value = p.value.with_value(v);
            }
        }
    }
    let model_for_one_step = model_for_obs.clone();
    let compiled = std::sync::Arc::new(
        sim::CompiledModel::new(model_for_obs)
            .map_err(|e| format!("compiling model for prediction: {e:?}"))?
            .with_eval_settings(eval),
    );

    // D76: the streams this predict covers. A stream the fit bound data to is
    // eligible; one with no data is skipped and named unless `--stream` asked
    // for it, in which case the request is refused. One rule for every mode.
    let mut streams_in: StreamSelection = {
        let data = config.data_spec()
            .map_err(|e| format!("this fit has no [data] block to read the observed series from: {e}"))?;
        let bindings = crate::fit::stream_bindings::StreamBindings::resolve(&model, data)
            .map_err(|e| format!("resolving [data]: {e}"))?;
        let bound = bindings.training_by_source();
        select_streams(&model.observations, |o| bound.contains_key(&o.source), &args.flags.stream)?
    };

    // The training rows: which rows the fit's parameters were fitted to,
    // read from the fit's record and checked against the files. Every
    // predictive row's `role` is read off it, and a fit that recorded none is
    // refused here, before anything is computed.
    let training_rows = TrainingRows::read(&model, &compiled, &config, dt, &partition, &held_out)?;

    // A fixed point's rows after `--holdout-after`, which its free-forward
    // prediction predicts as rows of their streams (`free_forward_rows`,
    // below).
    let fixed_point_targets: BTreeMap<String, Vec<crate::fit::observed_rows::ObservedRow>> = match &source {
        PredictSource::FixedPoint(p) if want_free_forward => p
            .targets
            .iter()
            .map(|(stream, record)| Ok((stream.clone(), record.get().rows()?)))
            .collect::<Result<_, String>>()?,
        _ => BTreeMap::new(),
    };
    // A forecast's origin judged against the end of the training rows:
    // `--origin` at the training end is the forecast from it, with its
    // identity, and an origin before it is refused.
    let options = PredictOptions {
        requests: options.requests.clone().at_training_end(training_rows.partition.extent(), |t| {
            match calendar.date_of(t) {
                Some(d) => format!("t = {} ({})", crate::quantile::fmt_time(t), d.into_string()),
                None => format!("t = {}", crate::quantile::fmt_time(t)),
            }
        })?,
        ..options
    };
    let later_origin = options.requests.later_origin();
    let training_files: BTreeMap<String, String> = {
        let data = config
            .data_spec()
            .map_err(|e| format!("this fit has no [data] block to read its training rows from: {e}"))?;
        crate::fit::stream_bindings::StreamBindings::resolve(&model, data)
            .map_err(|e| format!("resolving [data]: {e}"))?
            .training_by_source()
            .iter()
            .map(|(s, p)| (s.clone(), p.clone()))
            .collect()
    };
    let predicted_streams: std::collections::BTreeSet<String> =
        training_rows.rows.keys().filter(|s| streams_in.includes(s)).cloned().collect();
    let fit_rows = crate::fit::supplied_rows::FitRows {
        model: &model,
        model_ir: Path::new(&compiled_ir),
        config_dt: config.config.dt,
        training_files: &training_files,
        partition: &training_rows.partition,
        training: &training_rows.rows,
        predicted: &predicted_streams,
    };
    // The rows `--data` and `--data-held-out` supply, divided by the
    // requests into the rows they assimilate and the rows they only predict,
    // as the identity holds them. A forecast from a later origin is bound
    // even with no file, so that its origin is judged against the rows.
    let supplied = match (restored, &source) {
        (Some(rows), _) => rows.clone(),
        (None, PredictSource::Posterior(_))
            if !args.data.is_empty() || !args.posterior.data_held_out.is_empty() || later_origin.is_some() =>
        {
            crate::fit::supplied_rows::bind(&fit_rows, &args.data, &args.posterior.data_held_out, &options.requests)?
        }
        (None, PredictSource::FixedPoint(p)) if later_origin.is_some() => {
            let named: Vec<crate::args::types::DataSpec> = p
                .given_observations
                .iter()
                .map(|(name, path)| crate::args::types::DataSpec::Named {
                    name: name.clone(),
                    path: PathBuf::from(path),
                })
                .collect();
            crate::fit::supplied_rows::bind(&fit_rows, &named, &[], &options.requests)?
        }
        _ => crate::fit::supplied_rows::SuppliedRows::default(),
    };
    let options = PredictOptions { supplied_rows: supplied.address(), ..options };
    let target_row_files = crate::fit::supplied_rows::write_target_records(&source.target_rows(&supplied)?, scratch.path())?;
    // Every engine reads the rows it predicts from here, per leaf stream:
    // the conditioning rows the identity holds, then the target rows without
    // their values, with how many are conditioning rows. A prediction given
    // no rows reads each stream's training rows.
    let split = if supplied.is_empty() { None } else { Some(supplied.split(&fit_rows)?) };
    // Under a score, the outcomes it evaluates: each outcome file's rows,
    // which begin with the prediction's conditioning rows, row by row. No
    // engine assimilates them; the one-step filter and the free-forward rows
    // evaluate the target rows' outcomes.
    let evaluation = match binding {
        Some(b) => {
            let conditioning = match &split {
                Some(s) => s.conditioning.clone(),
                None => crate::fit::conditioning_rows::ConditioningRows::new(
                    &training_rows.partition,
                    &training_rows.rows,
                    training_rows.rows.clone(),
                )?,
            };
            Some(crate::fit::conditioning_rows::EvaluationOutcomes::new(&conditioning, b.rows.clone())?)
        }
        None => None,
    };
    let prediction_rows: BTreeMap<String, (Vec<crate::fit::observed_rows::ObservedRow>, usize)> = training_rows
        .rows
        .iter()
        .map(|(s, rows)| (s.clone(), match &split {
            Some(sp) => sp.rows_of(s),
            None => (rows.clone(), rows.len()),
        }))
        .collect();

    // The forecast request: the fixed-origin forecast and nothing else.
    if let Some(reach) = forecast_reach {
        // On a fixed point with `--holdout-after` (or `--origin` cutting the
        // data), `source.target_rows(&supplied)` already records each stream's
        // post-cut rows without outcome values. Pass their dates/windows as
        // `held_out` so window-column streams with no `emit_schedule` (and no
        // design column) can forecast those post-cut windows just as a stored
        // fit with `holdout_after` does.
        let fixed_point_held_out: BTreeMap<String, Vec<u8>> =
            if matches!(source, PredictSource::FixedPoint(_)) && held_out.is_empty() {
                let mut out_map = BTreeMap::new();
                for (stream, record) in source.target_rows(&supplied)? {
                    let rows = record.get().rows()?;
                    if rows.is_empty() {
                        continue;
                    }
                    let mut tsv = String::from("file\tposition\tlabel\tmeasures\tstart\tend\n");
                    for r in rows {
                        let (kind, start, end) = match r.measures {
                            crate::fit::observed_rows::Measures::Instant(t) => ("instant", t, t),
                            crate::fit::observed_rows::Measures::Period(p) => ("period", p.start(), p.stop()),
                        };
                        tsv.push_str(&format!(
                            "training\t{}\t{}\t{kind}\t{}\t{}\n",
                            r.position, r.label, start, end
                        ));
                    }
                    out_map.insert(stream, tsv.into_bytes());
                }
                out_map
            } else {
                BTreeMap::new()
            };
        let forecast_held_out = if held_out.is_empty() { &fixed_point_held_out } else { &held_out };
        let crate::fit::forecast_output::ForecastRun {
            out_dir, mut written, skipped, options: forecast_options, scored,
        } = crate::fit::forecast_output::run_forecast(
            out,
            crate::fit::forecast_output::ForecastJob {
                args,
                model: &model,
                seeded: &model_for_one_step,
                compiled: &compiled,
                config: &config,
                fit_base: &fit_base,
                posterior: &posterior,
                partition: &partition,
                out_dir: scratch.path(),
                held_out: forecast_held_out,
                run_id: &run_id,
                options: &options,
                reach,
                calendar: &calendar,
                schema: schema.as_ref(),
                dt,
                seed: args.flags.seed.unwrap_or(1),
                binomial,
                selection: &streams_in,
                scenarios: &scenario_refs,
                sweep_points: if args.flags.sweep.is_empty() { &[] } else { &sweep_points },
                particles,
                baseline: no_overlay,
                binding,
                conditioning: split.as_ref().map(|s| &s.conditioning),
                origin: later_origin,
                training_extent: source.training_extent(),
                precomputed_checkpoints,
            },
        )?;
        written.extend(target_row_files);
        written.push(crate::fit::failures::write_report(
            &out_dir,
            // D86: the directory is keyed by the chain selection; the name
            // carries none.
            "report",
            &[],
            &skipped,
            &[],
        )?);
        return Ok(Outcome::Computed(PredictOutcome {
            written, failures: Vec::new(), skipped,
            stored: ToStore {
                source: source.clone(),
                dir: scratch,
                options: forecast_options,
                design: args.flags.design.clone(),
                supplied,
            },
            scored: crate::fit::scoring::Scored { plug_in: treatment_kind == TreatmentKind::PlugIn, ..scored },
        }));
    }

    // The held-out rows the free-forward prediction predicts as rows of
    // their streams, after the rows the prediction is bound, each over what
    // it measures and at the design columns it holds. The one-step filter is
    // handed `prediction_rows` alone: a one-step prediction past the
    // training rows needs their values.
    //
    // - A fixed point's rows after `--holdout-after`. A stream with one that
    //   cannot be predicted is refused before anything is computed, and is
    //   left out, or refuses the request, by the rule every stream-level
    //   refusal follows.
    // - A stored fit's held-out rows of its training file after the rows
    //   `--data` supplies a stream, if any. The rows from the first one that
    //   cannot be predicted on are left out of the free-forward prediction
    //   alone, with a warning and an entry in `report.json`; the stream's
    //   other rows and its one-step band stay. The stored problem keeps no
    //   design column of its held-out rows, so every held-out row of a
    //   design-reading stream is left out this way unless `--data` gives it.
    let mut omitted_rows: Vec<crate::fit::failures::OmittedRows> = Vec::new();
    let free_forward_targets: BTreeMap<String, Vec<crate::fit::observed_rows::ObservedRow>> = match &source {
        PredictSource::FixedPoint(_) => {
            let mut targets = BTreeMap::new();
            let mut refused = Vec::new();
            for (stream, rows) in fixed_point_targets {
                let Some(obs) = model.observations.iter().find(|o| o.name == stream) else {
                    return Err(format!("internal error: held-out rows of `{stream}`, which the model does not declare"));
                };
                if !streams_in.includes(&stream) {
                    continue;
                }
                match crate::fit::predict_streams::held_out_refusal(obs, &rows, model.simulation.t_end) {
                    Some(why) => refused.push((stream, why)),
                    None => {
                        targets.insert(stream, rows);
                    }
                }
            }
            for (stream, why) in streams_in.refuse(refused)? {
                out.say(format_args!("predict: stream `{stream}` is left out of this prediction: {why}"));
            }
            targets
        }
        PredictSource::Posterior(_) if want_free_forward => {
            let mut targets = BTreeMap::new();
            for (stream, stored) in &training_rows.held_out {
                let (Some(obs), Some((bound, _))) =
                    (model.observations.iter().find(|o| &o.name == stream), prediction_rows.get(stream))
                else {
                    continue;
                };
                if !streams_in.includes(stream) {
                    continue;
                }
                let rows: Vec<_> = stored.iter().filter(|r| r.position >= bound.len()).cloned().collect();
                let (kept, omitted) = crate::fit::predict_streams::predictable_prefix(
                    obs,
                    bound.last(),
                    rows,
                    model.simulation.t_end,
                );
                if let Some((o, remedy)) = omitted {
                    out.say(format_args!(
                        "warning: predict: the free-forward prediction leaves out {} held-out row(s) of stream \
                         `{stream}`, at {}: {}{}; the stream's other rows and its one-step band are written.",
                        o.times.len(),
                        o.times.iter().map(|t| format!("t = {}", crate::quantile::fmt_time(*t))).collect::<Vec<_>>().join(", "),
                        o.reason,
                        remedy.sentence(&obs.source).map(|s| format!(". {s}")).unwrap_or_default()
                    ));
                    omitted_rows.push(o);
                }
                if !kept.is_empty() {
                    targets.insert(stream.clone(), kept);
                }
            }
            targets
        }
        PredictSource::Posterior(_) => BTreeMap::new(),
    };

    // A prediction already stored is reused, before anything is computed:
    // every option that keys it is resolved here. A score computes the
    // prediction again whether or not it is stored.
    if reuse == store::Reuse::IfCompleted && binding.is_none() {
        if let Some(stored) = source.reuse(&options, &supplied, info)? {
            return Ok(Outcome::Reused { stored, source });
        }
    }

    // The output directory, keyed by every input that changes what is written
    // there: the run, the engine, and the options as resolved (the chain
    // selection against this fit's chains). Two
    // predictions from different inputs never share it.
    let address_key = options.address_key(&run_id);
    let out_dir = scratch.path().to_path_buf();

    // 5. Load the observed data per leaf (the cadence, the observed half, and
    // what each row covers — resolved against the compiled model's projections).
    // Every eligible leaf is bound, so none is empty here. The leaves carry
    // `free_forward_targets` after the rows the prediction is bound.
    let free_forward_rows: BTreeMap<String, (Vec<crate::fit::observed_rows::ObservedRow>, usize)> = prediction_rows
        .iter()
        .map(|(s, (rows, n))| {
            let mut rows = rows.clone();
            rows.extend(free_forward_targets.get(s).into_iter().flatten().cloned());
            (s.clone(), (rows, *n))
        })
        .collect();
    let leaves = load_leaf_obs(&model, &compiled, &config, dt, &streams_in, &free_forward_rows)?;
    let seed = args.flags.seed.unwrap_or(1);

    // Build the generated-quantities evaluator once (the IR is fixed across draws);
    // `None` when the model declares no `quantities {}` block. The evaluator drives
    // the free-forward sink — the always-fresh path that has a trajectory in hand.
    // Held behind an `Arc` so each sweep-point's fresh sink shares the one
    // evaluator without rebuilding it.
    let quant_eval: Option<std::sync::Arc<sim::quantity::QuantityEvaluator>> =
        if !model.quantities.is_empty() {
            Some(std::sync::Arc::new(
                sim::quantity::QuantityEvaluator::new(&model.quantities, compiled.as_ref())
                    .map_err(|e| format!("building quantity evaluator: {e}"))?,
            ))
        } else {
            None
        };

    // The observed-data axis, per leaf in `model.observations` order — the
    // cadence the predictive is emitted at, and the axis a
    // `value_at(..., last_obs)` quantity anchors to. Read once here, above the
    // horizon blocks, because BOTH the free-forward sink and the contrast
    // reducer need it and the contrast reducer runs whichever horizon was asked
    // for.
    let leaf_times: Vec<Vec<f64>> = model
        .observations
        .iter()
        .map(|o| {
            leaves.iter().find(|l| leaf_matches(o, l)).map(|l| l.times.clone()).unwrap_or_default()
        })
        .collect();
    // The run's resolved observation window (gh#694). ONE window for the whole
    // command: the ordinary `quantities/` sidecar and the contrast arms both
    // fold through it, so they cannot disagree about what `last_obs` meant for
    // this fit. It is the fit's own window, read by the reader the model's
    // anchors use (`obs_anchor::fit_window`): the observed window of the
    // training rows (D40), so held-out rows appended to the file move no
    // `value_at(..., last_obs)`. `None` iff no leaf carries an observation
    // time — the callers below then have nothing to anchor to and say so.
    let quantity_obs_anchors: Option<sim::quantity::ObsAnchorTimes> =
        match leaf_times.iter().all(Vec::is_empty) {
            true => None,
            false => Some(crate::obs_anchor::fit_window(&model, &config).map_err(|e| format!(
                "resolving the observed window `last_obs` / `first_obs` refer to: {e}"))?),
        };

    // What refused. Non-empty ⇒ the artifact this run writes is incomplete, the
    // failures are named in `report.json`, and the exit status is 1 — but every
    // object that DID compute is still written (proposal §3.5, §8 item 15).
    let mut failures: Vec<DeterministicFailure> = Vec::new();

    // The rendered quantity sidecars (per logical quantity, all design cells
    // stacked) + the merged manifest, filled after the free-forward pass.
    let mut quantity_outputs: Vec<(String, String)> = Vec::new();
    let mut quantity_manifest: Option<String> = None;
    // The free-forward bands, one [`FreeForwardCell`] per (sweep-point × scenario)
    // in engine canonical order. `None` when the free-forward horizon was not
    // requested.
    let mut free_forward: Option<Vec<FreeForwardCell>> = None;
    // Count of posterior draws the free-forward horizon actually replayed (the
    // `--n-draws` subsample, or the full cloud when it is ≤ the cap). Carried
    // onto each free-forward band section's `n_draws` diagnostic. Stays 0 when
    // the horizon was not requested (that band section then never runs).
    let mut ff_n_draws: usize = 0;
    // The same count split by chain — the denominator a `--by-chain` section
    // reports, since a per-chain band is over that chain's draws alone (gh#794).
    // Empty when the horizon was not requested or the cloud carries no chain
    // keys.
    let mut ff_draws_per_chain: BTreeMap<usize, usize> = BTreeMap::new();
    // Under a score, the free-forward rows whose outcome is known.
    let mut ff_scored = crate::fit::scoring::Scored::default();

    // ── Free-forward horizon: replay the posterior forward under each scenario.
    //
    // The scenario is the OVERLAY on the fitted parameters: its `set`/`scale` must
    // WIN over the draw (a counterfactual `set = { rho = 0.3 }` has to override the
    // fitted rho), and its `enable`/`disable` must re-seat the intervention set.
    // The resolver now enforces exactly this precedence (spec §1.3): a posterior
    // draw routes through the DRAW/SWEEP tier (below scenario), so a scenario
    // `set`/`scale` wins over the draw automatically. We therefore hand the engine
    // the UNMODIFIED draw rows plus the original scenario reference — a `Named`
    // preset replays the preset's `set`/`scale`/`enable`/`disable` from the model
    // (the resolver's preset path), and an ad-hoc `Inline` ref applies its inline
    // `set` + intervention toggle. No hand-folding of `set`/`scale` into draws (a
    // `scale` folded per draw AND re-applied by the resolver would double-apply,
    // e.g. ×1.5 → ×2.25); the resolver is the single precedence authority.
    //
    // Paired-seed CRN holds across scenarios: each per-scenario job has the same
    // `total_runs` and the same seed, so `process_seed_for` derives identical
    // per-draw seeds — the scenarios' pre-divergence trajectories are coupled.
    if want_free_forward {
        // The whole free-forward tail is produced as ONE recoverable unit
        // (proposal §3.5, §8 item 15). Every refusal inside it — a scenario
        // window this verb cannot honour, an unresolvable observation anchor, a
        // replay that errored — is a fact about the tail, and the one-step band
        // below is a different object: data-conditioned, never reaching the
        // horizon, and already complete by the time any of this runs. So the
        // error is caught, recorded against `Site::FreeForward`, and the run
        // carries on to write what it has; the exit status is still 1.
        //
        // The closure exists only to give the `?`s inside a place to land. It
        // is called immediately, so every mutable capture is released on this
        // statement and the error branch below can reset them.
        let outcome = (|| -> Result<(), String> {
            // gh#561: the scenario horizon this command cannot honour, resolved
            // above. It blocks the tail and nothing else.
            if let Some(reason) = &scenario_horizon_refusal {
                return Err(reason.clone());
            }
            // A `value_at(..., last_obs)` quantity anchors to the observed-data
            // axis; if no leaf carries any observation time the anchor is
            // unresolvable — refuse loudly rather than silently censoring every
            // draw (proposal 2026-08-17).
            if let Some(eval) = quant_eval.as_deref() {
                if eval.references_obs_anchor() && quantity_obs_anchors.is_none() {
                    return Err(format!(
                        "quantity `{}` reads `value_at` at an observation anchor \
                         (`last_obs` / `first_obs`, with or without an offset), but \
                         this fit binds no observation times to anchor to.",
                        eval.obs_anchor_quantity_names().join("`, `"),
                    ));
                }
            }
            // Observed aux per leaf, in the SAME model.observations order + the same
            // per-leaf time alignment as `leaf_times` (both cloned from the matched
            // `LeafObs`), so `leaf_aux[si][ti]` is the survey denominator at
            // `leaf_times[si][ti]`.
            let leaf_aux: Vec<Vec<Vec<(String, f64)>>> = model
                .observations
                .iter()
                .map(|o| {
                    leaves
                        .iter()
                        .find(|l| leaf_matches(o, l))
                        .map(|l| l.aux.clone())
                        .unwrap_or_default()
                })
                .collect();

            // ── The free-forward rows past the data ───────────────────────────
            //
            // The trajectory is integrated to `simulate { to }`, and `quantities/`
            // is written on the output grid out there. Past a stream's last row,
            // its emitted rows are the periods (or instants) the stream declares,
            // from its uniform `covers` form or its `emit_schedule`, that end by
            // `simulate { to }` (`forecast_plan::declared_periods`, the targets a
            // forecast takes). A stream that declares no rhythm has no rows
            // there, and the run says so.
            //
            // The one-step band is `p(y_t | y_{1:t-1})`, conditioned on data, so
            // it has no rows past the data and keeps its own observed-time axis
            // (`one_step_bands`, below).
            //
            // `leaf_times` itself is not extended: it is also the observed-data
            // axis that `value_at(..., last_obs)` anchors to (`quantity_obs_anchors`,
            // read above) and that the contrast reducer folds through. `last_obs`
            // means the last observation, not the last emitted row.
            let horizon_output_times: Vec<f64> =
                sim::output::output_times(&model.output.times, model.simulation.t_end);
            let mut ff_emit_times: Vec<Vec<f64>> = leaf_times.clone();
            let mut ff_tails: Vec<Vec<(f64, score::trace::Coverage)>> =
                vec![Vec::new(); model.observations.len()];
            // One note per logical stream, not per stratum leaf.
            let mut noted: std::collections::HashSet<String> = std::collections::HashSet::new();
            for (si, obs_ir) in model.observations.iter().enumerate() {
                let Some(leaf) = leaves.iter().find(|l| leaf_matches(obs_ir, l)) else {
                    continue; // stream not bound to data (or filtered out)
                };
                let last_end = leaf.rows.iter().map(|r| r.measures.end()).fold(f64::NEG_INFINITY, f64::max);
                // NaN arm explicit: an unresolved horizon arrives as NaN and
                // must fall through to "no rows past the data", never to
                // "extend", and `t_end <= last_end` alone is false for NaN.
                let t_end = model.simulation.t_end;
                if t_end.is_nan() || !last_end.is_finite() || t_end <= last_end {
                    continue;
                }
                // A likelihood whose arguments read an observation data column
                // (`binomial(n = tested)`, a person-time offset) has no value for
                // that column past the data: `compile_obs_sample_pf` resolves an
                // unavailable aux to 0, so a binomial denominator becomes 0 and
                // every draw is 0. An identically-zero band presented as a
                // projection is the worst outcome available here, so the stream
                // has no rows past the data and the omission is announced.
                let aux_cols = sim::inference::multi_stream_obs::aux_refs_in_likelihood(&obs_ir.likelihood);
                if !aux_cols.is_empty() {
                    if noted.insert(obs_ir.source.clone()) {
                        out.say(format_args!(
                            "predict: stream '{}' stops at its last row \
                             (t = {last_end}) even though the model horizon is {t_end}: its \
                             likelihood reads the observed data column(s) [{}], which \
                             have no value past the data. Projecting it would draw \
                             against a zero denominator and report an identically-zero \
                             band as a forecast.\n  \
                             Fix: to project this stream past the data, express the \
                             denominator in the model (a parameter or a compartment \
                             sum) rather than reading it from the data file.",
                            obs_ir.source,
                            aux_cols.join(", "),
                        ));
                    }
                    continue;
                }
                match crate::fit::forecast_plan::declared_periods(obs_ir, &leaf.rows, last_end, t_end) {
                    Ok(periods) => {
                        let tail: Vec<(f64, score::trace::Coverage)> =
                            periods.iter().map(|m| emitted_row(obs_ir, m)).collect();
                        ff_emit_times[si].extend(tail.iter().map(|(label, _)| *label));
                        ff_tails[si] = tail;
                    }
                    Err(refusal) => {
                        if noted.insert(obs_ir.source.clone()) {
                            let why = match &refusal {
                                crate::fit::forecast_plan::StreamRefusal::NoRhythm { .. } => {
                                    "it declares no rhythm (no uniform `covers` form and no \
                                     `emit_schedule`), and the spacing of its past rows is not a \
                                     declaration.\n  \
                                     Fix: add an `emit_schedule` to the stream (e.g. \
                                     `emit_schedule = every 7 'days`) to predict its periods past \
                                     the data"
                                        .to_string()
                                }
                                other => other.to_string(),
                            };
                            out.say(format_args!(
                                "predict: stream '{}' has no free-forward rows past its data \
                                 (its last row ends at t = {last_end}; the model runs to t = \
                                 {t_end}): {}.",
                                obs_ir.source,
                                why.trim_end_matches('.'),
                            ));
                        }
                    }
                }
            }

            // What each emitted row covers: each data row the period
            // the likelihood scored, then the declared periods past the data.
            let leaf_coverages: Vec<Vec<(f64, score::trace::Coverage)>> = model
                .observations
                .iter()
                .enumerate()
                .map(|(si, o)| {
                    let observed = leaves.iter().find(|l| leaf_matches(o, l));
                    leaf_row_coverages(observed.map(|l| &l.stream_times), &leaf_times[si], &ff_tails[si])
                })
                .collect();

            // ── The snapshots the projection reads ─────────────────────────────
            //
            // A row's value is read off the recorded trajectory, not off
            // integrator state: a stock at the row's label, or, for a flow, the
            // difference of the recorded cumulative flow at the row's two
            // boundaries (`project_coverages`). Each of those times must
            // therefore be a recorded output time. The fit does not need that —
            // the particle filter scores each row from integrator state at its
            // data time — so a data time between output points (data every 2.5
            // days against the default 1-day output) fits fine and would then
            // fail here. Predict integrates its own trajectories per draw, so it
            // decides what they record: it asks for a snapshot at every time its
            // projection reads (`required_output_times` on the job), changing no
            // stored fit and no run identity. Those extra snapshots are internal
            // to the projection — `quantities/` is read off the trajectory cut
            // back to the declared output grid (`PredictiveSink::extra_snapshot_times`).
            //
            // Such a time is every label and every interval boundary of every
            // row, observed or past the data, that is not already on the
            // declared grid and lies inside the declared window. Observed rows
            // past the declared horizon are left to
            // `check_obs_times_on_snapshot_grid`, which refuses them rather than
            // silently extending the run; a row past the data ends by
            // `simulate { to }`.
            let mut required_output_times: Vec<f64> = Vec::new();
            let t_start_decl = model.simulation.t_start;
            let t_end_decl = model.simulation.t_end;
            let mut n_between_grid = 0_usize;
            for rows in &leaf_coverages {
                for &(label, cov) in rows {
                    let reads: [Option<f64>; 2] = match cov {
                        // `Unrecorded` is a prequential-trace artefact; a row built
                        // here never carries it, and its label is the one time known.
                        score::trace::Coverage::Instant
                        | score::trace::Coverage::Unrecorded => [Some(label), None],
                        score::trace::Coverage::Interval { start, stop } => {
                            [Some(start), Some(stop)]
                        }
                    };
                    for t in reads.into_iter().flatten() {
                        let inside = t.is_finite()
                            && t > t_start_decl + crate::OBS_SNAP_EPS
                            && t <= t_end_decl + crate::OBS_SNAP_EPS;
                        let on_grid = horizon_output_times
                            .iter()
                            .any(|o| (o - t).abs() <= crate::OBS_SNAP_EPS);
                        if inside && !on_grid {
                            required_output_times.push(t);
                            n_between_grid += 1;
                        }
                    }
                }
            }
            if n_between_grid > 0 {
                out.say("predict: recording extra trajectory snapshots at the \
                     observation and row-boundary times that fall between the \
                     model's output times, so each row can be projected off the \
                     trajectory the fit scored from integrator state. They are \
                     internal to the projection: `quantities/` stays on the \
                     declared output grid, and the fit is unchanged.");
            }
            required_output_times.sort_by(f64::total_cmp);
            required_output_times.dedup_by(|a, b| (*a - *b).abs() <= crate::OBS_SNAP_EPS);
            // What a quantity must not see: every snapshot the declared grid
            // did not record. (The closing boundary past the horizon is also
            // cut by `quantity_t_end`.)
            let extra_snapshot_times: Vec<f64> = required_output_times.clone();

            // A score's outcomes at the emitted rows: a data row's own value,
            // and the outcome row past the data that measures a tail row's
            // period or instant. An outcome row the grid emits no row for is
            // not scored, and is named.
            let ff_outcomes: Option<FreeForwardOutcomes> = match binding {
                None => None,
                Some(b) => {
                    let mut observed: Vec<Vec<Option<(f64, Vec<(String, f64)>)>>> = Vec::new();
                    for (si, o) in model.observations.iter().enumerate() {
                        let n_obs = leaf_times[si].len();
                        let leaf = leaves.iter().find(|l| leaf_matches(o, l));
                        // A target row's outcome is the outcome row at its
                        // position, evaluated at the row's own design.
                        let outcome_at = |ti: usize| -> Option<f64> {
                            evaluation.as_ref()?.outcomes(&o.name).get(ti)?.value
                        };
                        let mut cells: Vec<Option<(f64, Vec<(String, f64)>)>> = (0..ff_emit_times[si].len())
                            .map(|ti| match (ti < n_obs, leaf) {
                                (true, Some(l)) if ti < l.n_conditioning => {
                                    l.observed[ti].map(|y| (y, leaf_aux[si].get(ti).cloned().unwrap_or_default()))
                                }
                                (true, Some(_)) => outcome_at(ti).map(|y| (y, leaf_aux[si].get(ti).cloned().unwrap_or_default())),
                                _ => None,
                            })
                            .collect();
                        let mut unmatched = 0usize;
                        for r in b.after_conditioning(&o.name).iter().filter(|r| r.position >= n_obs) {
                            let Some(sim::inference::ObsCell::Scalar(y)) = r.cell else { continue };
                            let hit = (n_obs..ff_emit_times[si].len()).find(|&ti| match (leaf_coverages[si][ti].1, r.measures) {
                                (score::trace::Coverage::Interval { start, stop }, crate::fit::observed_rows::Measures::Period(p)) => {
                                    (start - p.start()).abs() <= crate::OBS_SNAP_EPS && (stop - p.stop()).abs() <= crate::OBS_SNAP_EPS
                                }
                                (score::trace::Coverage::Instant, crate::fit::observed_rows::Measures::Instant(t)) => {
                                    (ff_emit_times[si][ti] - t).abs() <= crate::OBS_SNAP_EPS
                                }
                                _ => false,
                            });
                            match hit {
                                Some(ti) => cells[ti] = Some((y, r.aux.clone())),
                                None => unmatched += 1,
                            }
                        }
                        if unmatched > 0 {
                            ff_scored.notes.push(format!(
                                "{unmatched} outcome row(s) of '{}' past the prediction's data are not scored in \
                                 the free-forward prediction: it emitted no row measuring their period",
                                o.name
                            ));
                        }
                        observed.push(cells);
                    }
                    Some(FreeForwardOutcomes { observed })
                }
            };

            // The free-forward cells (one per sweep-point × scenario, engine canonical
            // order), plus the stacked quantity files — accumulated across the whole
            // sweep grid, since one design cell is a (sweep point, scenario) pair and
            // the sink is rebuilt per sweep point.
            let mut ff_cells: Vec<FreeForwardCell> = Vec::new();
            let mut stacked = crate::quantity_output::StackedQuantities::new(
                crate::quantity_output::Mode::Banded,
            );

            // ── Honor --n-draws on free-forward: an even, deterministic subsample of
            // the whole posterior cloud (gh#387). Without it the free-forward path
            // replays EVERY draw single-threaded, so a long-burn-in ODE fit
            // (thousands of ~seconds-each solves) never finishes and no artifact is
            // written. Same knob + default + strided pick the one-step horizon uses,
            // so both horizons subsample identically. Computed ONCE — the subsample
            // is scenario/sweep-independent.
            let ff_cap = args.flags.n_draws.unwrap_or(DEFAULT_PREDICT_DRAWS);
            let ff_idx = posterior.subsample(ff_cap);
            let ff_draws: Vec<&IndexMap<String, f64>> =
                ff_idx.iter().map(|&i| &posterior.draws()[i]).collect();
            ff_n_draws = ff_draws.len();
            // The chain behind each replayed draw, picked by the *same* indices as the
            // draws themselves — the partition the per-row R̂ reduces over (gh#794).
            // Every entry is `None` when the cloud's `draws.tsv` has no chain column,
            // and the per-row columns are then empty rather than invented.
            let ff_chain_of_point: Vec<Option<usize>> = match posterior.keys() {
                Some(k) => ff_idx.iter().map(|&i| k.per_draw[i].map(|(c, _)| c)).collect(),
                None => vec![None; ff_idx.len()],
            };
            for c in ff_chain_of_point.iter().flatten() {
                *ff_draws_per_chain.entry(*c).or_insert(0) += 1;
            }
            if treatment_kind == TreatmentKind::Posterior && ff_chain_of_point.iter().all(Option::is_none) {
                out.say("predict: this fit's draws.tsv carries no chain column, so the \
                     per-row convergence columns (rhat_mean / ess_mean / rhat_pred / \
                     ess_pred) are left empty — a between-chain statistic needs to know \
                     which chain each draw came from.");
                if args.posterior.by_chain {
                    out.say("predict: --by-chain has nothing to split on for the same \
                         reason, so no `chain` column is written and the file carries \
                         the pooled band only.");
                }
            }
            if ff_n_draws < posterior.n_draws() {
                out.say(format_args!(
                    "predict: free_forward — subsampling {ff_n_draws} of {} \
                     posterior draws (raise with --n-draws)",
                    posterior.n_draws()
                ));
            }

            // ── The conditioned read for in-window quantities (gh#722) ─────────
            //
            // A `value_at` anchored at or before `last_obs` is a retrospective
            // estimand: the observations covering it are what answers it, so it is
            // folded over the draw's saved smoothing path `p(x | y, θ)` rather than
            // over a fresh unconditioned replay from `init {}`. Classified per
            // QUANTITY, once, so a band is never a mixture of two objects.
            let quant_paths: Vec<sim::quantity::QuantityPath> = quant_eval
                .as_deref()
                .map(|e| e.eval_paths(quantity_obs_anchors))
                .unwrap_or_default();
            let any_smoothed =
                quant_paths.contains(&sim::quantity::QuantityPath::Smoothed);
            // Named, not silent: an `observations.<stream>` reduction anchored
            // inside the record has the same defect, and no saved path carries a
            // y_sim draw to fix it with.
            if let Some(eval) = quant_eval.as_deref() {
                let unconditioned = eval.quantity_names_on(
                    sim::quantity::QuantityPath::ReplayUnconditioned,
                    quantity_obs_anchors,
                );
                if !unconditioned.is_empty() {
                    out.say(format_args!(
                        "predict: quantity `{}` reduces `observations.<stream>` at an \
                         anchor inside the observed record, and is reported on the \
                         free-forward replay. The saved smoothing path carries the \
                         conditioned projection (`inc_<stream>`, a mean), not a draw from \
                         it, so there is nothing conditioned to sample the observation \
                         from.\n  \
                         Fix: express the quantity over latent state \
                         (`value_at(<state expr>, last_obs)`), which IS read on the \
                         smoothing path.",
                        unconditioned.join("`, `"),
                    ));
                }
            }
            // The saved subset is resolved only when a quantity needs it — the scan
            // reads every `chain_*/trajectories.tsv`, and a predict with no
            // in-window `value_at` must not pay for it.
            let ff_saved: Option<SavedPaths> = if any_smoothed {
                posterior.keys().map(|k| {
                    let saved = k.resolve_saved();
                    SavedPaths {
                        method_dir: saved.method_dir,
                        per_draw: ff_idx.iter().map(|&i| saved.per_draw[i]).collect(),
                        n_saved: ff_idx.iter().filter(|&&i| saved.per_draw[i].is_some()).count(),
                    }
                })
            } else {
                None
            };
            // The scenario whose cells read conditioned: the no-overlay `fitted`
            // arm only, and only when no `--enable`/`--disable` rides on it (that
            // makes it a counterfactual too).
            let conditioned_scenario: Option<String> =
                if args.flags.enable.is_empty() && args.flags.disable.is_empty() {
                    Some(no_overlay.to_string())
                } else {
                    None
                };
            if any_smoothed {
                let names = quant_eval
                    .as_deref()
                    .map(|e| {
                        e.quantity_names_on(
                            sim::quantity::QuantityPath::Smoothed,
                            quantity_obs_anchors,
                        )
                        .join("`, `")
                    })
                    .unwrap_or_default();
                match (&ff_saved, &conditioned_scenario) {
                    (Some(s), Some(_)) if s.n_saved > 0 => {
                        out.say(format_args!(
                            "predict: quantity `{names}` is anchored at or before \
                             last_obs — reported on the conditioned smoothing path \
                             p(x|y), not on the free-forward replay. \
                             {}/{} replayed draws have a saved path; the other {} are \
                             censored for these quantities, never substituted from the \
                             replay.",
                            s.n_saved,
                            ff_n_draws,
                            ff_n_draws - s.n_saved,
                        ));
                    }
                    (_, None) => {
                        out.say(format_args!(
                            "predict: quantity `{names}` is anchored at or before \
                             last_obs, but `--enable`/`--disable` makes every arm of this \
                             run a counterfactual, for which no conditioned path exists. \
                             They are reported on the free-forward replay, which ignores \
                             the observations they are anchored inside."
                        ));
                    }
                    _ if treatment_kind == TreatmentKind::PlugIn => {
                        out.say(format_args!(
                            "predict: quantity `{names}` is anchored at or before \
                             last_obs, and a fixed-point prediction has no smoothing path \
                             to read it on. It is reported as fully censored rather than \
                             taken from the free-forward replay, which ignores every \
                             observation it is anchored inside."
                        ));
                    }
                    _ => {
                        out.say(format_args!(
                            "predict: quantity `{names}` is anchored at or before \
                             last_obs, but this fit saved no latent path for any replayed \
                             draw — there is nothing conditioned to read them on. They are \
                             reported as fully censored rather than taken from the \
                             free-forward replay, which ignores every observation they are \
                             anchored inside.\n  \
                             Fix: re-fit with a PGAS method and `n_trajectories` > 0 \
                             (only PGAS saves the smoothing paths; PMMH and \
                             particle-filter methods write none), then re-run \
                             `camdl predict`."
                        ));
                    }
                }
            }
            // A counterfactual arm keeps the replay, and says so once — its rows sit
            // in the same file as the fitted arm's, under a `scenario` column, so a
            // reader comparing them must know they are two different objects.
            if any_smoothed && scenario_refs.iter().any(|s| s.name() != no_overlay) {
                out.say("predict: the scenario arms report their anchored quantities on \
                     their OWN free-forward replay — the smoothing path was inferred under \
                     the fitted model, and the data a counterfactual would have generated \
                     do not exist. `quantities.json` tags each entry with `evaluated_on`.");
            }
            // Fan the (draws × scenarios) replay grid across Rayon. The engine seeds
            // each cell by its planned `point_idx`/`rep` (`process_seed_for`),
            // independent of execution order, so parallelism never perturbs a
            // trajectory (engine.rs) — the bands are byte-identical to a sequential
            // replay of the same subsample. `camdl predict` has no thread-budget flag,
            // so default to the machine width; `RAYON_NUM_THREADS` still caps the
            // global pool.
            let ff_parallel = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);

            // A swept value is written into each draw row (below), so the
            // resolver sees one draw/sweep-tier value and records no override:
            // the replacement of the draws' values is reported here instead,
            // once per swept parameter over every replayed draw.
            out.notices(&crate::params_resolver::sweep_over_draws_notices(
                ff_draws.iter().copied(), &sweep_points,
            ));

            for sweep_pt in &sweep_points {
                // A FRESH sink per sweep-point keeps the sink scenario-keyed (no sink
                // rewrite); the sweep axis lives in this loop, not the sink. The
                // evaluator is shared via the `Arc` clone.
                //
                // A sweep point OVERRIDES a parameter, so its cells replay a
                // different model than the one the smoothing path was inferred
                // under: only the un-swept design cell reads conditioned (gh#722).
                let conditioned = match (&ff_saved, &conditioned_scenario) {
                    (Some(saved), Some(scenario))
                        if conditioned_here(&ff_saved, &conditioned_scenario, sweep_pt, scenario) =>
                    {
                        Some(ConditionedSource::load(
                            scenario.clone(),
                            saved.per_draw.clone(),
                            &saved.method_dir,
                            &model,
                        )?)
                    }
                    _ => None,
                };
                let mut sink = PredictiveSink {
                    compiled: compiled.clone(),
                    quantity_t_end: model.simulation.t_end,
                    extra_snapshot_times: extra_snapshot_times.clone(),
                    leaf_times: ff_emit_times.clone(),
                    leaf_aux: leaf_aux.clone(),
                    leaf_coverages: leaf_coverages.clone(),
                    quant_eval: quant_eval.clone(),
                    obs_anchors: quantity_obs_anchors,
                    conditioned,
                    chain_of_point: ff_chain_of_point.clone(),
                    binomial,
                    by_scenario: IndexMap::new(),
                    outcomes: ff_outcomes.clone(),
                };

                for sref in &scenario_refs {
                    // Draw rows for this sweep cell: each posterior draw with the swept
                    // parameters OVERWRITTEN to this cell's grid values (the draw
                    // supplies every other parameter). The swept value lands in the
                    // SAME draw/sweep tier as the draw (`point_overrides`), so the
                    // resolver applies the scenario's `set`/`scale`/`enable`/`disable`
                    // ON TOP — exactly once. 3d refused any scenario touching a swept
                    // parameter, so the two never meet on one parameter.
                    // No per-draw folding of `set`/`scale` (that would double-apply).
                    let rows: Vec<IndexMap<String, f64>> = ff_draws
                        .iter()
                        .map(|d| {
                            let mut r = (*d).clone();
                            for (name, val) in sweep_pt {
                                r.insert(name.clone(), *val);
                            }
                            r
                        })
                        .collect();
                    let job = crate::sim_job::SimulateJob {
                        model: compiled_ir.clone(),
                        params_files: vec![],
                        // Replay on the SAME forward simulator the fit used
                        // (chain_binomial / ode), resolved from the method — never a
                        // hardcoded default; the sampler the fit ran (D78).
                        simulator: simulator.clone(),
                        eval,
                        // Generated posterior draws (not a user-authored file), so
                        // the engine's collision guard does not check them: a scenario
                        // over posterior draws is the counterfactual predict runs. The
                        // swept columns folded into these rows were checked by 3d.
                        source: crate::sim_job::ParamSource::Draws {
                            rows,
                            replicates: 1,
                            explicit_file: None,
                        },
                        // The original scenario reference drives the engine's scenario
                        // tier; the scenario NAME is carried for the sink's per-scenario
                        // partition (`cell.spec.scenario.name()`).
                        scenarios: vec![sref.clone()],
                        // gh#626: the predictive window comes from the data.
                        t_end_override: None,
                        t_start_override: Some(fitted_t_start),
                        // The forecast rows' closing boundaries, so the
                        // projection finds a recorded snapshot at each. Empty
                        // unless a declared period closes off the recorded grid,
                        // and an empty list leaves the run untouched.
                        required_output_times: required_output_times.clone(),
                        // gh#641: the predictive replays from the model's init {} at
                        // each posterior draw; a filtered-state restart is a
                        // `simulate --init-state` surface, not a `camdl predict` one.
                        init_state: None,
                        // gh#616: the engine re-loads the model from the ARCHIVED IR
                        // path per cell, which still carries the unresolved anchors —
                        // so the resolved window has to travel with the job, not just
                        // live in the copy predict substituted above. Same window,
                        // so the per-cell model matches the one this command
                        // validated.
                        obs_anchors: resolved_obs_anchors,
                        seeds: crate::sim_job::Seeds::Single(seed),
                        cli_overrides: vec![],
                        // The posterior rows carry the fit's [fixed] columns
                        // themselves; no separate tier-2 block.
                        fit_fixed: indexmap::IndexMap::new(),
                        // Every arm runs on the fit's own intervention selection.
                        fit_base: fit_base.clone(),
                        set_vec_entries: vec![],
                        table_files: vec![],
                        parallel: ff_parallel,
                    };
                    crate::engine::run_job(&job, &mut sink)?;
                }

                // Per (this sweep-point × scenario): band the predictive samples +
                // (if present) the quantity draws, stacking quantity rows for every
                // design cell under one header per logical quantity and merging the
                // manifests. Scenario order = the sink's insertion order (engine
                // canonical order, scenario outermost).
                for (scenario_name, accum) in &sink.by_scenario {
                    let coords = crate::quantity_output::DesignCoords {
                        scenario: Some(scenario_name),
                        sweep: sweep_pt,
                    };
                    if !model.quantities.is_empty() {
                        // One design cell = this (sweep point, scenario). The shared
                        // stacker owns the header-drop and the manifest merge.
                        // gh#722: a scenario cell folded the replay for EVERY
                        // quantity, so its manifest entries must say `replay` —
                        // the routing tag is per design cell, not per model.
                        let cell_paths: Vec<sim::quantity::QuantityPath> =
                            if conditioned_here(&ff_saved, &conditioned_scenario, sweep_pt, scenario_name)
                            {
                                quant_paths.clone()
                            } else {
                                quant_paths
                                    .iter()
                                    .map(|p| match p {
                                        sim::quantity::QuantityPath::Smoothed => {
                                            sim::quantity::QuantityPath::Replay
                                        }
                                        other => *other,
                                    })
                                    .collect()
                            };
                        stacked.push_group(
                            &model.quantities,
                            coords,
                            &accum.quant_draws,
                            &accum.quant_times,
                            Some(crate::quantity_output::EvaluatedOn {
                                paths: &cell_paths,
                                n_conditioned: accum.n_conditioned,
                            }),
                            // The same chain partition the predictive rows reduce
                            // over, so a `quantities/` row and a `predictive/` row
                            // from one fit describe the same chains (gh#794).
                            Some(&accum.draw_chain),
                            &calendar,
                        )?;
                    }
                    // Every free-forward row, past the data included, is
                    // predicted from the start of the run with no row
                    // assimilated.
                    let ff_from = PredictedFrom::unconditioned(model.simulation.t_start, WeightsAt::of(treatment_kind));
                    ff_cells.push(FreeForwardCell {
                        sweep: sweep_pt.clone(),
                        scenario: scenario_name.clone(),
                        bands: assemble_predictive(
                            &model, accum, &ff_emit_times, &leaf_coverages, &leaves, &training_rows,
                            &ff_from, schema.as_ref(), args.posterior.by_chain,
                        )?,
                    });
                    if let Some(o) = &ff_outcomes {
                        ff_scored.cells.extend(free_forward_scored(
                            &model, accum, o, &ff_emit_times, &leaf_coverages, &leaf_times, &training_rows,
                            &ff_from, scenario_name, sweep_pt,
                        ));
                    }
                }
            }

            if !stacked.is_empty() {
                let rendered = stacked.finish(&calendar)?;
                // gh#715: one reporting expression that produced a NaN/±∞ is a
                // failure of THAT entry. It drops out of the table and is named
                // with the draw that produced it; every other quantity, and
                // every stream artifact below, is still written.
                for f in &rendered.failures {
                    // The fact here; the reason travels with the failure and is
                    // printed once, at the end, beside the exit status.
                    out.say(format_args!(
                        "predict: quantity `{}` refused and is dropped from the \
                         table — the reason is below and in report.json.",
                        f.name
                    ));
                    failures.push(DeterministicFailure::NonFinite {
                        at: Site::Quantity(f.name.clone()),
                        draw: f.draw,
                        reason: f.reason(),
                    });
                }
                quantity_outputs = rendered.files;
                quantity_manifest = Some(rendered.manifest);
            }
            free_forward = Some(ff_cells);
            Ok(())
        })();
        if let Err(reason) = outcome {
            // Only the fact, here: the reason travels with the failure and is
            // printed once, at the end, beside the exit status it explains.
            out.say("predict: the free-forward tail refused — continuing with what is \
                 computable; the reason is below and in report.json.");
            failures.push(DeterministicFailure::EvaluationFailed {
                at: Site::FreeForward,
                reason,
            });
            // Half a tail is worse than none: the cells that did complete were
            // banded against a design the failing cell was part of, and a
            // quantities table missing one scenario reads as a table over the
            // scenarios it has. Drop everything this horizon produced, keep
            // everything the one-step half is about to.
            free_forward = None;
            quantity_outputs.clear();
            quantity_manifest = None;
            ff_n_draws = 0;
            ff_draws_per_chain.clear();
            ff_scored = crate::fit::scoring::Scored::default();
            if binding.is_some() {
                ff_scored.notes.push("the free-forward tail refused, so no free_forward row is scored".into());
            }
        }
    }

    // ── One-step horizon: per-draw bootstrap filter over the data, pooled. Runs
    // only when the witness was built (a filterable fit and the horizon wanted).
    let n_draws_cap = args.flags.n_draws.unwrap_or(DEFAULT_PREDICT_DRAWS);
    let one_step: Option<OneStepBands> = match &one_step_fit {
        Some(fit) => Some(one_step_bands(
            out,
            // The fitted model — the fit's intervention selection applied —
            // not `compiled`, which carries every declared intervention so
            // the free-forward sink can read any arm's trajectory.
            fitted_compiled(&model_for_one_step, &fit_base, eval)?,
            &model,
            &config,
            // gh#708: the step the fit's likelihood walked (the one dt rule).
            // The one-step band re-filters the observed series through the
            // fitted model; under `chain_binomial` the step sets the transition
            // probability `1 - exp(-rate·dt)`, so another dt would be a
            // different process plotted against the data.
            dt,
            &streams_in,
            binomial,
            fit,
            n_draws_cap,
            particles.n,
            seed,
            schema.as_ref(),
            args.posterior.by_chain,
            &training_rows,
            &prediction_rows,
            evaluation.as_ref(),
            matches!(source, PredictSource::FixedPoint(_)),
            parameter_update,
        )?),


        None => None,
    };
    let mut scored = ff_scored;
    if let Some(o) = &one_step {
        let mut s = o.scored.clone();
        for c in &mut s.cells {
            c.scenario = no_overlay.to_string();
        }
        for j in &mut s.joints {
            j.scenario = no_overlay.to_string();
        }
        scored.extend(s);
    }

    // 6. Write the predictive artifact — every scenario's free-forward rows plus
    // the one-step rows stacked into one file per logical stream (the leading
    // `scenario` column and the typed `mode` column distinguish the rows). The
    // observed half follows.
    //
    // The one-step horizon is scenario-AGNOSTIC: it filters the OBSERVED data
    // through the fitted model, so it carries no overlay — applying a counter-
    // factual scenario to a filter over the actual data is ill-defined (you would
    // condition the modified model on data the unmodified model generated). It is
    // emitted once, tagged `fitted`, alongside every scenario's free-forward
    // rows. The `scenario`/`mode` columns keep the file tidy.
    let mut written = target_row_files;
    let one_step_streams: &[StreamBands] =
        one_step.as_ref().map(|o| o.streams.as_slice()).unwrap_or(&[]);
    let one_step_n = one_step.as_ref().map(|o| o.n_pooled).unwrap_or(0);
    let one_step_n_by_chain: &BTreeMap<usize, usize> =
        one_step.as_ref().map(|o| &o.n_pooled_by_chain).unwrap_or(&EMPTY_CHAIN_COUNTS);

    // Union of source names across all (sweep × scenario) free-forward streams +
    // the one-step streams, preserving free-forward order first.
    let mut sources: Vec<String> = Vec::new();
    if let Some(ff) = &free_forward {
        for cell in ff {
            for s in &cell.bands {
                if !sources.contains(&s.source) {
                    sources.push(s.source.clone());
                }
            }
        }
    }
    for s in one_step_streams {
        if !sources.contains(&s.source) {
            sources.push(s.source.clone());
        }
    }

    // The `sweep:<param>` coordinate columns, in the same sorted-name order the
    // predictive header uses (empty without `--sweep`). Computed once — uniform
    // across streams.
    let sweep_col_names: Vec<String> = {
        let mut names: Vec<String> = args.flags.sweep.iter().map(|s| s.name.clone()).collect();
        names.sort();
        names
    };
    // `predictive.json`: the per-stream join contract — which columns are
    // coordinates (group-by keys) vs the band, plus the value kind and the band
    // quantiles — so a downstream reader joins without reverse-engineering
    // headers. Net-new sibling of `quantities.json`.
    let mut predictive_manifest_entries: Vec<serde_json::Value> = Vec::new();

    // WHERE the predictive lands is keyed by the chain selection it was banded
    // over (gh#795): the full cloud keeps `predictive/` + `predictive.json`,
    // a `--exclude-chains 3,5` subset writes `predictive-excl3_5/` +
    // `predictive-excl3_5.json`. A subset is a different posterior — its own
    // warning says so — and writing it at the pooled address REPLACED the run's
    // canonical predictive with a cherry-picked one, silently, with only a
    // `chain_selection` stamp inside the file it had already overwritten.
    let predictive_sub =
        crate::chain_selection::artifact_name("predictive", posterior.selection());

    for source in &sources {
        // Each free-forward design cell's StreamBands for this source (in
        // sweep × scenario order), plus the one-step StreamBands (sweep- and
        // scenario-agnostic).
        let ff_for_source: Vec<(&FreeForwardCell, &StreamBands)> = free_forward
            .as_ref()
            .map(|ff| {
                ff.iter()
                    .filter_map(|cell| {
                        cell.bands
                            .iter()
                            .find(|s| &s.source == source)
                            .map(|s| (cell, s))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let os_stream = one_step_streams.iter().find(|s| &s.source == source);
        // index_dims is the same across design cells/horizons (same schema/leaf);
        // take it from whichever section is present.
        let index_dims = ff_for_source
            .first()
            .map(|(_, s)| s.index_dims.clone())
            .or_else(|| os_stream.map(|s| s.index_dims.clone()))
            .unwrap_or_default();

        let mut sections: Vec<PredictiveSection> = Vec::new();
        for (cell, s) in &ff_for_source {
            // The pooled band first — the default object, and the one a reader
            // who ignores the `chain` column gets.
            sections.push(PredictiveSection {
                chain: ChainLabel::All,
                scenario: cell.scenario.clone(),
                sweep: cell.sweep.clone(),
                condition: Conditioning::None,
                quantity: Quantity::Observation,
                treatment: treatment_kind,
                convergence: posterior.convergence,
                n_draws: ff_n_draws,
                rows: &s.rows,
            });
            // Then one section per chain (`--by-chain`; empty otherwise). Each
            // reports its OWN draw count: a per-chain band is over that chain's
            // draws, and carrying the pooled `n_draws` there would overstate the
            // denominator by the number of chains.
            for (chain, chain_rows) in &s.per_chain {
                sections.push(PredictiveSection {
                    chain: ChainLabel::One(ChainIndex(*chain)),
                    scenario: cell.scenario.clone(),
                    sweep: cell.sweep.clone(),
                    condition: Conditioning::None,
                    quantity: Quantity::Observation,
                    treatment: treatment_kind,
                    convergence: posterior.convergence,
                    n_draws: ff_draws_per_chain.get(chain).copied().unwrap_or(0),
                    rows: chain_rows,
                });
            }
        }
        if let Some(s) = os_stream {
            sections.push(PredictiveSection {
                chain: ChainLabel::All,
                scenario: no_overlay.to_string(),
                // The one-step horizon is sweep-agnostic (it filters the OBSERVED
                // data through the fitted model, so a swept-parameter overlay is
                // ill-defined) — empty sweep ⇒ empty `sweep:<param>` cells.
                sweep: Vec::new(),
                condition: Conditioning::Filter,
                quantity: Quantity::Observation,
                treatment: treatment_kind,
                convergence: posterior.convergence,
                n_draws: one_step_n,
                rows: &s.rows,
            });
            // Then one section per chain (`--by-chain`; empty otherwise), each
            // reporting the draws it pooled.
            for (chain, chain_rows) in &s.per_chain {
                sections.push(PredictiveSection {
                    chain: ChainLabel::One(ChainIndex(*chain)),
                    scenario: no_overlay.to_string(),
                    sweep: Vec::new(),
                    condition: Conditioning::Filter,
                    quantity: Quantity::Observation,
                    treatment: treatment_kind,
                    convergence: posterior.convergence,
                    n_draws: one_step_n_by_chain.get(chain).copied().unwrap_or(0),
                    rows: chain_rows,
                });
            }
        }
        // Record this stream's join contract for `predictive.json`. Coordinate
        // columns (the group-by keys) in header order: the `chain` column when
        // `--by-chain` wrote one, `scenario`, the `sweep:<param>` columns,
        // `time`, the stratum dims, `condition`, `treatment`, `role`,
        // `quantity`. The band columns are
        // the quantile labels; the diagnostics
        // are the method-provenance pair (`fit_rhat_max` / `fit_ess_min`, constant down
        // the file), the per-row pairs (`rhat_mean` / `ess_mean` over the latent
        // expected value, `rhat_pred` / `ess_pred` over the predictive draws —
        // gh#794), and `n_draws`. `value_kind` is the observation's likelihood
        // family (the nature of the banded value).
        let mut coordinates: Vec<String> = Vec::new();
        if sections.iter().any(|s| s.chain != ChainLabel::All) {
            coordinates.push("chain".to_string());
        }
        coordinates.push("scenario".to_string());
        coordinates.extend(sweep_col_names.iter().map(|n| format!("sweep:{n}")));
        coordinates.push("time".to_string());
        coordinates.extend(index_dims.iter().cloned());
        coordinates.push("condition".to_string());
        coordinates.push("treatment".to_string());
        coordinates.push("role".to_string());
        coordinates.push("quantity".to_string());
        let value_kind = model
            .observations
            .iter()
            .find(|o| &o.name == source || &o.source == source)
            .map(|o| o.likelihood.name())
            .unwrap_or("count");
        predictive_manifest_entries.push(serde_json::json!({
            "name": source,
            // The manifest's declared location is the keyed one, or a consumer
            // that follows it lands back on the pooled artifact.
            "file": format!("{predictive_sub}/{source}.tsv"),
            "value_kind": value_kind,
            "coordinates": coordinates,
            "diagnostics": [
                "fit_rhat_max", "fit_ess_min",
                "rhat_mean", "ess_mean", "rhat_pred", "ess_pred",
                "n_draws", "surviving_mass", "n_particles", "n_live", "weights_reliable",
            ],
            // What each row was predicted from: columns that follow from the
            // coordinates and are no key of their own.
            "predicted_from": ["origin", "lead"],
            "band": QUANTILE_LEVELS.iter().map(|(_, l)| *l).collect::<Vec<_>>(),
            "quantiles": QUANTILE_LEVELS.iter().map(|(q, _)| *q).collect::<Vec<_>>(),
        }));

        let pred_tsv = render_predictive_tsv_sections(&index_dims, &sections);
        written.push(write_tsv(&out_dir, &predictive_sub, source, &pred_tsv)?);
    }
    // `predictive.json`: the per-stream join contract beside the predictive
    // TSVs — a sibling of `quantities.json`, NOT in the run_id-keyed CAS leaf
    // (regenerated, overwritten in place). Written whenever any predictive
    // stream was emitted.
    if !predictive_manifest_entries.is_empty() {
        let mut conditioning_rows = serde_json::Map::new();
        if free_forward.is_some() {
            // A free-forward band runs the fitted model from its start and is
            // never conditioned on a row.
            conditioning_rows.insert(
                Conditioning::None.as_str().to_string(),
                serde_json::json!({ "conditioning": "none", "streams": [] }),
            );
        }
        if let Some(o) = &one_step {
            // A one-step band at a row is drawn from a state filtered through
            // every earlier row of every stream in `streams` (the streams
            // this predict covers): per stream, `rows` walked, of which
            // `held_out_rows` lie after the fit's training prefix. The counts
            // say whether held-out rows were filtered through; no prose
            // restates them.
            // The draws' weights at the one-step origins, with `weights.tsv`
            // (named with the chain selection's suffix) when some origin is
            // reweighted.
            let stem = crate::chain_selection::artifact_name(crate::result_files::fit::WEIGHTS_STEM, posterior.selection());
            let file = o.weights.has_weights().then(|| format!("{stem}.tsv"));
            if let Some(f) = &file {
                let path = out_dir.join(f);
                std::fs::write(&path, o.weights.tsv()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
                written.push(path);
            }
            let entry = serde_json::json!({
                "conditioning": "filtered",
                "streams": &o.filtered,
                "draw_weights": o.weights.manifest(file.as_deref()),
            });
            conditioning_rows.insert(Conditioning::Filter.as_str().to_string(), entry);
        }
        let mut manifest = serde_json::json!({
            // The tag names the column contract the file was written under;
            // every change to the column set bumps it. The versions are
            // listed in docs/camdl-run-spec.md §2.2.2.
            "schema": PREDICTIVE_SCHEMA,
            // gh#896: the run whose draws these bands replay, and the options
            // that shaped them (they also key this directory's address).
            "run_id": run_id,
            "address_key": address_key,
            "options": options,
            "calendar": calendar.to_json(),
            // D78: the binomial sampler every simulation of this predict drew
            // with — the fit's.
            "binomial": binomial,
            // The one-step band's particle count per draw and where it came
            // from, as `{"n": N, "source": …}`; absent when no filter ran.
            "particles": one_step_fit.is_some().then_some(particles),
            // The two information sets (`docs/engineering/forecasting.md`
            // §1.3). The training rows are the fit's recorded training
            // partition, as `forecast.json` carries it: the rule, the training
            // extent and each stream's training rows. A row's `role` is its
            // position against that stream's `rows`.
            "training_rows": &training_rows.record,
            // Whether `training_rows` was checked against a fit's record or
            // declared with `--holdout-after`.
            "training_extent": source.training_extent(),
            // The conditioning rows of each section written, keyed by its
            // `condition` value: the rows the latent state behind a band was
            // conditioned on.
            "conditioning_rows": conditioning_rows,
            // A fit's `[data.holdout]` files are not read by the free-forward
            // or the one-step prediction: their rows are neither filtered
            // through nor predicted as data rows unless `--data-held-out`
            // supplies them, so a free-forward row in a period they cover is
            // `future`. `holdout_after` and `[data.holdout]`
            // describing one split therefore do not yet give one record
            // (gh#1309). `null` without `[data.holdout]`.
            "holdout_files": (!training_rows.holdout_sources.is_empty()).then(|| serde_json::json!({
                "read": false, "sources": &training_rows.holdout_sources,
            })),
            "streams": predictive_manifest_entries,
            // Which summaries are conditional on the survival of the
            // particles, and how many band rows had a failure: a one-step
            // row's pooled band, over every stream. A free-forward row has
            // none, since a failure refuses the tail.
            "survival": predictive_survival(one_step_streams),
            // D76: which declared streams (leaves) this artifact holds and
            // which it left out and why, so a reader need not infer
            // completeness from the exit status.
            "produced": model.observations.iter()
                .filter(|o| streams_in.includes(&o.name) && sources.contains(&o.source))
                .map(|o| o.name.as_str())
                .collect::<Vec<_>>(),
            "skipped": &streams_in.skipped,
        });
        // Provenance: a chain-subset predictive records the selection alongside
        // the streams, so a chain-subset artifact is never mistakable for a
        // full-cloud one. Absent (no key) when the full cloud was used. The
        // ADDRESS (`predictive_sub`, above) is what keeps the two artifacts from
        // colliding; this stamp is what names the selection once you have one.
        if let Some(info) = posterior.selection() {
            manifest["chain_selection"] = info.to_json();
        }
        if let Some(o) = &one_step {
            let unreliable = o.weights.n_unreliable();
            if unreliable > 0 {
                out.say(format_args!(
                    "{} predict: the draws' weights at {unreliable} one-step origin(s) are unreliable \
                     (weights_reliable = false; the reasons are in {predictive_sub}.json under \
                     conditioning_rows.filter.draw_weights). The \
                     predictions are kept; --parameter-update fixed gives the predictions at equal weights to \
                     compare with.",
                    crate::out::paint::warning_tag()
                ));
            }
        }
        stamp_engine(&mut manifest);
        let path = out_dir.join(format!("{predictive_sub}.json"));
        let text = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("serializing predictive manifest: {e}"))?;
        std::fs::write(&path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        written.push(path);
    }

    // The observed half, grouped by logical stream, plus an `observed.json`
    // manifest carrying the calendar semantics for the `time` column — a sibling
    // of `predictive.json`, NOT in the run_id-keyed CAS leaf (regenerated,
    // overwritten in place).
    let mut observed_manifest_entries: Vec<serde_json::Value> = Vec::new();
    for (source, index_dims, rows) in observed_by_stream(&leaves, schema.as_ref()) {
        let obs_tsv = render_observed_tsv(&index_dims, &rows);
        written.push(write_tsv(&out_dir, "observed", &source, &obs_tsv)?);
        let file = format!("observed/{source}.tsv");
        let mut coordinates: Vec<String> = vec!["time".to_string()];
        coordinates.extend(index_dims.iter().cloned());
        observed_manifest_entries.push(serde_json::json!({
            "name": source,
            "file": file,
            "coordinates": coordinates,
            "value_column": "value",
        }));
    }
    if !observed_manifest_entries.is_empty() {
        let mut manifest = serde_json::json!({
            "schema": "camdl.observed/v1",
            "run_id": run_id,
            "address_key": address_key,
            "options": options,
            "calendar": calendar.to_json(),
            "streams": observed_manifest_entries,
        });
        stamp_engine(&mut manifest);
        let path = out_dir.join("observed.json");
        let text = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("serializing observed manifest: {e}"))?;
        std::fs::write(&path, text)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        written.push(path);
    }
    // Generated quantities: one sidecar TSV per logical quantity + a manifest.
    // These are NOT in the run_id-keyed CAS leaf — a regenerated sidecar beside
    // `predictive/`/`observed/`, overwritten in place.
    //
    // A quantity is read off the posterior cloud, so the chain selection keys
    // its table (gh#795): a chain-subset table is a different table,
    // `quantities-model-excl3_5/`.
    let quantities_sub = crate::chain_selection::artifact_name(
        crate::quantity_output::STORED_QUANTITIES_DIR,
        posterior.selection(),
    );
    for (name, content) in &quantity_outputs {
        written.push(write_tsv(&out_dir, &quantities_sub, name, content)?);
    }
    if let Some(manifest) = &quantity_manifest {
        let mut manifest: serde_json::Value = serde_json::from_str(manifest)
            .map_err(|e| format!("parsing the quantities manifest: {e}"))?;
        stamp_engine(&mut manifest);
        let manifest = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("serializing the quantities manifest: {e}"))?;
        // The manifest is named `quantities.json`, a file the store allows at
        // the top level.
        let manifest_name = crate::chain_selection::artifact_name(
            crate::quantity_output::QUANTITIES_DIR,
            posterior.selection(),
        );
        let path = out_dir.join(format!("{manifest_name}.json"));
        std::fs::write(&path, &manifest)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        written.push(path);
    }
    // Counterfactual contrasts: auto-emitted when the model declares any
    // `contrasts {}`. The two-arm replay reducer forks each forkable posterior
    // draw from its smoothed X(T*) and bands the difference into
    // `contrasts/<name>.tsv`. A model with no `contrasts {}` is byte-identical
    // (this is a no-op). A non-forkable / ODE fit emits no file and a located note.
    //
    // The SAME `--exclude-chains` selection the free-forward cloud was resolved
    // under is passed here: a contrast bands over the cloud this run's manifest
    // describes, never over a chain the manifest says was dropped (gh#695).
    if let (false, None) = (model.contrasts.is_empty(), &run_dir) {
        out.say(format_args!(
            "predict: skipping {} contrast(s): a contrast forks each posterior draw from its \
             saved smoothing path, and a fixed-point prediction has none.",
            model.contrasts.len()
        ));
    }
    if let (false, Some(run_dir)) = (model.contrasts.is_empty(), &run_dir) {
        let paths = crate::fit::contrasts::emit_contrasts(
            out,
            &out_dir,
            run_dir,
            None,
            selection.as_ref(),
            &model,
            &fit_base,
            &simulator,
            seed,
            quantity_obs_anchors,
            eval,
        )?;
        // The manifest of the contrast tables written, which the store's
        // file set for the prediction is declared from: one entry per
        // contrast that forked, none for one skipped with a note.
        let entries: Vec<serde_json::Value> = paths
            .iter()
            .map(|p| {
                let name = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                let file = p.strip_prefix(&out_dir).unwrap_or(p).to_string_lossy().into_owned();
                serde_json::json!({ "name": name, "file": file })
            })
            .collect();
        let manifest = serde_json::json!({ "schema": "camdl.contrasts/v1", "contrasts": entries });
        let manifest_name = crate::chain_selection::artifact_name("contrasts", posterior.selection());
        let path = out_dir.join(format!("{manifest_name}.json"));
        std::fs::write(&path, serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        written.extend(paths);
        written.push(path);
    }
    // `report.json`: what this run computed and what refused, beside the
    // predictive it describes. Keyed by the chain selection for the same reason
    // the predictive is (gh#795) — a subset predictive is a different object,
    // and so is the record of what failed while producing it.
    written.push(crate::fit::failures::write_report(
        &out_dir,
        &crate::chain_selection::artifact_name("report", posterior.selection()),
        &failures,
        &streams_in.skipped,
        &omitted_rows,
    )?);

    // gh#1079: a one-step band at a held-out row is not a forecast of it.
    // The counts are of the band's rows, the rows predicted: the conditioning
    // rows the filter walked (`filtered`) and the target row after them.
    if let Some(o) = &one_step {
        let held: Vec<String> = o.streams.iter()
            .map(|s| (s, s.rows.iter().filter(|r| r.role == RowRole::HeldOut).count()))
            .filter(|(_, held)| *held > 0)
            .map(|(s, held)| format!("{held} of {} rows in '{}'", s.rows.len(), s.source))
            .collect();
        if !held.is_empty() {
            // The streams the filter walked: under `--stream`, not every
            // stream the fit bound.
            let walked: Vec<String> = o.filtered.iter().map(|f| format!("'{}'", f.stream)).collect();
            out.say(format_args!(
                "predict: the one_step rows include held-out rows ({}): their bands use \
                 parameters fitted without them and a state filtered through every earlier \
                 row of {}, held-out rows included (the `role` column marks them).",
                held.join(", "), walked.join(", ")));
        }
    }

    let method_label = posterior.method.map(|m| m.as_str()).unwrap_or("posterior");
    let mut horizons: Vec<String> = Vec::new();
    if free_forward.is_some() {
        horizons.push("free_forward".to_string());
    }
    if one_step.is_some() {
        horizons.push(format!("one_step({one_step_n} draws)"));
    }
    let scenario_labels: Vec<&str> = scenario_refs.iter().map(|s| s.name()).collect();
    out.say(format_args!(
        "predict: requests={} treatment={}, {} scenario(s) [{}], {} stream(s), \
         {} draws from {} method '{}'",
        horizons.join("+"),
        treatment_kind.label(),
        scenario_labels.len(),
        scenario_labels.join(", "),
        sources.len(),
        posterior.n_draws(),
        method_label,
        posterior.name,
    ));
    Ok(Outcome::Computed(PredictOutcome {
        written, failures, skipped: streams_in.skipped,
        stored: ToStore { source, dir: scratch, options, design: args.flags.design.clone(), supplied },
        scored: crate::fit::scoring::Scored {
            ode: simulator.backend() == crate::args::types::ForwardBackend::Ode,
            plug_in: treatment_kind == TreatmentKind::PlugIn,
            ..scored
        },
    }))
}

/// One free-forward design cell's rows whose outcome is known, as scored
/// cells: each draw's `y_rep` there and its log density of the outcome at
/// the same state. Each row takes the role the prediction gives it
/// ([`TrainingRows::free_forward_role`]).
#[allow(clippy::too_many_arguments)]
fn free_forward_scored(
    model: &ir::Model,
    accum: &ScenarioAccum,
    outcomes: &FreeForwardOutcomes,
    emit_times: &[Vec<f64>],
    coverages: &[Vec<(f64, score::trace::Coverage)>],
    leaf_times: &[Vec<f64>],
    training_rows: &TrainingRows,
    predicted_from: &PredictedFrom,
    scenario: &str,
    sweep: &[(String, f64)],
) -> Vec<crate::fit::scoring::ScoredCell> {
    use crate::fit::scoring::{CellKind, ScoredCell};
    let mut cells = Vec::new();
    for (si, o) in model.observations.iter().enumerate() {
        for (ti, cell) in outcomes.observed[si].iter().enumerate() {
            let Some((y, _)) = cell else { continue };
            let (start, stop) = emitted_extent(emit_times[si][ti], coverages[si][ti].1);
            let role = training_rows.free_forward_role(&o.name, ti, leaf_times[si].len());
            cells.push(ScoredCell {
                scenario: scenario.to_string(),
                sweep: sweep.to_vec(),
                leaf: o.name.clone(),
                source: o.source.clone(),
                stratum: o.stratum.iter().map(|k| (k.dim.clone(), k.level.clone())).collect(),
                start,
                stop,
                kind: CellKind::DataRow { condition: Conditioning::None, predicted_from: predicted_from.clone() },
                role,
                observed: *y,
                samples: accum.samples[si][ti].clone(),
                log_liks: accum.log_liks[si][ti].clone(),
                // One trajectory per draw, at equal weight; a failure of a
                // draw's simulation refuses the free-forward tail.
                mixture: crate::fit::mixture::Mixture::complete(accum.log_liks[si][ti].len(), 1),
            });
        }
    }
    cells
}

/// What a free-forward row emitted at `t` with `coverage` measures, as
/// `(start, end)`: its period, or the instant `t` twice.
fn emitted_extent(t: f64, coverage: score::trace::Coverage) -> (f64, f64) {
    match coverage {
        score::trace::Coverage::Interval { start, stop } => (start, stop),
        score::trace::Coverage::Instant | score::trace::Coverage::Unrecorded => (t, t),
    }
}

/// Whether a model observation leaf corresponds to a loaded `LeafObs` (matched
/// by logical source + stratum).
fn leaf_matches(o: &ir::observation::ObservationModel, l: &LeafObs) -> bool {
    o.source == l.source
        && o.stratum.len() == l.stratum.len()
        && o.stratum.iter().all(|sk| {
            l.stratum.iter().any(|(d, lvl)| *d == sk.dim && *lvl == sk.level)
        })
}

/// Load the observed series of each leaf `selection` makes eligible.
fn load_leaf_obs(
    model: &ir::Model,
    compiled: &sim::CompiledModel,
    config: &crate::fit::config_v2::Problem,
    dt: f64,
    selection: &StreamSelection,
    prediction_rows: &BTreeMap<String, (Vec<crate::fit::observed_rows::ObservedRow>, usize)>,
) -> Result<Vec<LeafObs>, String> {
    let data = config
        .data_spec()
        .map_err(|e| format!("this fit has no [data] block to read the observed series from: {e}"))?;
    let bindings = crate::fit::stream_bindings::StreamBindings::resolve(model, data)
        .map_err(|e| format!("resolving [data]: {e}"))?;
    let effective = bindings.training_by_source();
    let time_opts = crate::caltime_load::TimeOpts {
        origin: model.origin.as_deref(),
        time_unit: &model.time_unit,
        dt,
        t_start: model.simulation.t_start,
        format: crate::caltime_load::TimeFormat::Auto,
    };

    let mut out = Vec::new();
    for obs_model in &model.observations {
        if !selection.includes(&obs_model.name) {
            continue; // not eligible: skipped or failed, and named by the caller (D76)
        }
        let data_path = bound_path(effective, obs_model)?;
        let (rows, n_conditioning) = prediction_rows
            .get(&obs_model.name)
            .cloned()
            .ok_or_else(|| format!("internal error: no rows of the bound stream '{}'", obs_model.name))?;
        // Resolved only to refuse a projection the compiled model cannot
        // resolve; the rows already carry what they measure.
        sim::inference::multi_stream_obs::StreamProjection::from_ir(
            &obs_model.projection, compiled, &obs_model.name,
        )?;
        let stream_times =
            crate::pfilter::stream_times_of_rows(obs_model, &rows, data_path, &time_opts)?;
        let (obs, cells, _) = crate::fit::runner::observation_columns(&rows);
        let aux: Vec<Vec<(String, f64)>> = rows.iter().map(|r| r.design.clone()).collect();
        let times: Vec<f64> = obs.iter().map(|o| o.time).collect();
        let observed: Vec<Option<f64>> = cells
            .iter()
            .map(|c| c.as_ref().map(|cell| match cell {
                // The observed series as the file wrote it; a row read from a file
                // holds no held-out cell, and its value is what it is either way.
                sim::inference::ObsCell::Scalar(v) | sim::inference::ObsCell::HeldOut(v) => *v,
            }))
            .collect();
        let stratum: Vec<(String, String)> =
            obs_model.stratum.iter().map(|k| (k.dim.clone(), k.level.clone())).collect();
        out.push(LeafObs {
            source: obs_model.source.clone(), stratum, times, stream_times, observed, aux, rows, n_conditioning,
        });
    }
    Ok(out)
}

/// What each emitted row of a leaf covers, aligned 1:1 with the leaf's emitted
/// times: the observed rows read off the stream's bound schedule —
/// the periods the fit's likelihood scored, so the predictive's first bin
/// opens exactly where the likelihood's did rather than at the model
/// origin — then `past_data`, the rows past the data. A leaf with no bound
/// data has no observed rows.
fn leaf_row_coverages(
    observed: Option<&sim::inference::StreamTimes>,
    observed_times: &[f64],
    past_data: &[(f64, score::trace::Coverage)],
) -> Vec<(f64, score::trace::Coverage)> {
    let mut rows: Vec<(f64, score::trace::Coverage)> = match observed {
        Some(st) => observed_times.iter().enumerate()
            .map(|(k, &t)| (t, st.coverage(k)))
            .collect(),
        None => Vec::new(),
    };
    rows.extend_from_slice(past_data);
    rows
}

/// The emitted row for a declared period or instant `m` of the stream
/// `obs_ir`: the time it is labelled with in `camdl predict`'s tables, as the
/// stream's data file would label it, and what it covers. A uniform `covers`
/// form labels a period by its arithmetic ([`ir::observation::Covers`]); a
/// period with no such form (window columns under an `emit_schedule`) is
/// labelled by its end, as `window_stop` labels a data row.
fn emitted_row(
    obs_ir: &ir::observation::ObservationModel,
    m: &crate::fit::observed_rows::Measures,
) -> (f64, score::trace::Coverage) {
    use crate::fit::observed_rows::Measures;
    use ir::observation::Covers;
    use score::trace::Coverage;
    match m {
        Measures::Instant(t) => (*t, Coverage::Instant),
        Measures::Period(p) => {
            let label = match obs_ir.covers {
                Some(Covers::From { offset, .. }) => p.start() - offset,
                Some(Covers::Until { offset, .. }) => p.stop() - offset,
                Some(Covers::WindowColumns) | None => p.stop(),
            };
            (label, Coverage::Interval { start: p.start(), stop: p.stop() })
        }
    }
}

/// The data file bound to an eligible leaf's source. An eligible leaf is bound
/// by construction ([`select_streams`]), so a miss is an internal error.
fn bound_path<'a>(
    bound: &'a IndexMap<String, String>,
    o: &ir::observation::ObservationModel,
) -> Result<&'a String, String> {
    bound.get(&o.source).ok_or_else(|| format!(
        "internal error: stream '{}' was selected as eligible but its source '{}' is bound \
         to no data", o.name, o.source))
}

/// Quantile-reduce ONE scenario's accumulated free-forward samples into per-stream
/// bands, grouping leaves by logical stream. The scenario/horizon/treatment/
/// convergence/n_draws labels are applied at render time (each
/// [`PredictiveSection`] carries them), so this returns only the bands.
///
/// `by_chain` additionally bands each chain's own draws into
/// [`StreamBands::per_chain`] (gh#794). The pooled band is computed and
/// returned identically either way — a per-chain band is an addition beside it,
/// never a replacement.
#[allow(clippy::too_many_arguments)]
fn assemble_predictive(
    model: &ir::Model,
    accum: &ScenarioAccum,
    emit_times: &[Vec<f64>],
    coverages: &[Vec<(f64, score::trace::Coverage)>],
    leaves: &[LeafObs],
    training_rows: &TrainingRows,
    predicted_from: &PredictedFrom,
    schema: Option<&ObsSchema>,
    by_chain: bool,
) -> Result<Vec<StreamBands>, String> {
    // Group leaf indices by logical source, preserving first-appearance order.
    let mut order: Vec<String> = Vec::new();
    let mut by_source: IndexMap<String, Vec<usize>> = IndexMap::new();
    for (si, obs_ir) in model.observations.iter().enumerate() {
        // Only streams we actually loaded (filtered + bound).
        if !leaves.iter().any(|l| leaf_matches(obs_ir, l)) {
            continue;
        }
        by_source.entry(obs_ir.source.clone()).or_insert_with(|| {
            order.push(obs_ir.source.clone());
            Vec::new()
        }).push(si);
    }

    let mut streams = Vec::new();
    for source in &order {
        let leaf_idxs = &by_source[source];
        let leaf_dims: Vec<String> = model.observations[leaf_idxs[0]]
            .stratum.iter().map(|k| k.dim.clone()).collect();
        let index_dims = index_dims_for(schema, source, &leaf_dims);
        let mut rows = Vec::new();
        // chain id → its rows, in the same (leaf, time) order as `rows`.
        let mut per_chain: BTreeMap<usize, Vec<BandRow>> = BTreeMap::new();
        for &si in leaf_idxs {
            let stratum: Vec<(String, String)> = model.observations[si]
                .stratum.iter().map(|k| (k.dim.clone(), k.level.clone())).collect();
            // A leaf's emitted times are its data rows, in file order, then
            // the forecast tail (`run_predict`'s `ff_emit_times`): a row's
            // index among them is its position in the stream until the data
            // runs out.
            let leaf_name = &model.observations[si].name;
            let n_data_rows = leaves
                .iter()
                .find(|l| leaf_matches(&model.observations[si], l))
                .map_or(0, |l| l.times.len());
            for (ti, draws_at_t) in accum.samples[si].iter().enumerate() {
                let t = emit_times[si][ti];
                let (_, end) = emitted_extent(t, coverages[si][ti].1);
                let role = training_rows.free_forward_role(leaf_name, ti, n_data_rows);
                rows.push(
                    band_row(
                        t,
                        end,
                        predicted_from,
                        role,
                        stratum.clone(),
                        CellDraws {
                            predictive: draws_at_t,
                            mean: &accum.means[si][ti],
                        },
                        &accum.draw_chain,
                    )
                    .map_err(|e| format!("stream '{source}' at t={t}: {e}"))?,
                );
                if !by_chain {
                    continue;
                }
                // One band per chain, over that chain's draws ALONE — no
                // truncation to a common length (that is an R̂ precondition,
                // not a banding one), and no convergence cells (a between-chain
                // statistic has nothing to compare a single chain against).
                let Some(split) =
                    crate::fit::row_convergence::group_by_chain(draws_at_t, &accum.draw_chain)
                else {
                    continue;
                };
                for (chain, chain_draws) in split {
                    per_chain.entry(chain).or_default().push(BandRow {
                        time: t,
                        end,
                        predicted_from: predicted_from.clone(),
                        role,
                        stratum: stratum.clone(),
                        quantiles: band(&chain_draws).map_err(|e| {
                            format!("stream '{source}' at t={t}, chain {}: {e}", ChainIndex(chain))
                        })?,
                        survival: crate::fit::mixture::Mixture::complete(chain_draws.len(), 1).survival(),
                        mean_conv: None,
                        pred_conv: None,
                    });
                }
            }
        }
        streams.push(StreamBands {
            source: source.clone(),
            index_dims,
            rows,
            per_chain: per_chain.into_iter().collect(),
        });
    }

    Ok(streams)
}

/// The two per-draw series one free-forward predictive cell carries, named so
/// the operand each convergence channel reduces is explicit at the call site
/// (gh#794).
struct CellDraws<'a> {
    /// `y_rep` at this cell, one per draw — the posterior predictive draw, with
    /// observation noise.
    predictive: &'a [f64],
    /// `E[y | x_t, θ]` for the *same* draws in the same order — the latent
    /// expected value, before observation noise.
    mean: &'a [f64],
}

/// Band one predictive cell and attach its two per-row convergence channels.
///
/// The quantiles pool over every draw; the convergence numbers run the *same*
/// draws through the chain-grouped reduction. The channel split is the whole
/// point of gh#794 and it lives here, in one place: `rhat_mean` reduces
/// [`CellDraws::mean`] and `rhat_pred` reduces [`CellDraws::predictive`].
/// Reducing the predictive draws where the mean belongs is not a near-miss —
/// observation noise inflates the within-chain variance and drags R̂ toward 1,
/// so the diagnostic reports a forecast the chains disagree fourfold about as
/// sound.
fn band_row(
    time: f64,
    end: f64,
    predicted_from: &PredictedFrom,
    role: RowRole,
    stratum: Vec<(String, String)>,
    draws: CellDraws<'_>,
    chains: &crate::fit::row_convergence::ChainOfDraw,
) -> Result<BandRow, String> {
    use crate::fit::row_convergence::row_convergence;
    let quantiles = band(draws.predictive)?;
    Ok(BandRow {
        time,
        end,
        predicted_from: predicted_from.clone(),
        role,
        stratum,
        quantiles,
        // One trajectory per draw: a failure of a draw's simulation refuses
        // the free-forward tail, so none is missing here.
        survival: crate::fit::mixture::Mixture::complete(draws.predictive.len(), 1).survival(),
        mean_conv: row_convergence(draws.mean, chains),
        pred_conv: row_convergence(draws.predictive, chains),
    })
}

// ── Posterior-cloud subsampling (shared by both horizons) ───────────────────

/// Default posterior-cloud subsample cap for `camdl predict`, shared by both
/// horizons. Neither needs the full fit-grade cloud: the one-step band pools
/// `draws × n_particles` per cell and the free-forward band pools one forward
/// replay per draw, so a few hundred draws saturate q05…q95. The full cloud is
/// never replayed silently — a full free-forward replay of a long-burn-in ODE
/// fit is thousands of ~seconds-each solves (gh#387).
pub(crate) const DEFAULT_PREDICT_DRAWS: usize = 200;

/// Default forward replicates per draw of a forecast from a PGAS fit's
/// stored states (`--replicates`), and its default posterior draws
/// (`--n-draws`): the allocation the state-source measurement selected, the
/// cheapest whose error is within 10% of the least measured at a budget of
/// 100 000 trajectories (`docs/dev/notes/2026-11-29-pgas-state-source-measurement.md`).
/// A cloud of fewer draws runs all of them.
pub(crate) const DEFAULT_PREDICT_REPLICATES: usize = 25;
pub(crate) const DEFAULT_FIT_STATE_DRAWS: usize = 4000;

/// The `schema` tag of `predictive.json`.
pub(crate) const PREDICTIVE_SCHEMA: &str = "camdl.predictive/v13";

/// Every input that changes what `camdl predict` writes, beyond the run it
/// reads, resolved to the values the predict used. Together with the run and
/// the engine they key the output directory ([`Self::address_key`]), and they
/// are recorded in its manifests, so two predictions computed from different
/// inputs never share a directory and a reader can tell which one it holds.
///
/// The `PredictArgs` flags, and where each one goes:
///
/// - the run handle (`RUN`): the run it resolves to, keyed by its
///   full run id in [`Self::address_key`] (the spelling of the handle is not).
/// - `--condition` and `--horizon`: `requests`, the requests they resolve to
///   against the fit, a forecast's reach in model time units, so two
///   spellings of one reach are one key.
/// - `--n-draws`, `--seed`, `--stream`, `--scenario`, `--enable`,
///   `--disable`, `--sweep`, `--by-chain`: fields.
/// - `--exclude-chains` / `--chains`: `excluded_chains`, the chains dropped
///   from the fit's cloud, so the two spellings of one selection are one key.
/// - `--allow-forcing-extrapolation`: `allow_forcing_extrapolation`, as given;
///   the fit's own `[config]` setting is part of the run.
///
/// The fit's other settings (its config, its sampler, its
/// `allow_degenerate_rates`) are read from the run, so its run id covers them.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct PredictOptions {
    pub requests: crate::fit::prediction_request::ResolvedPredict,
    pub n_draws: usize,
    pub seed: u64,
    /// `--stream`, as a set: `null` when absent, the bare name when there is
    /// one, a list when there are several.
    #[serde(serialize_with = "serialize_streams")]
    pub stream: Vec<String>,
    pub scenarios: Vec<String>,
    pub enable: Vec<String>,
    pub disable: Vec<String>,
    pub sweep: Vec<(String, Vec<f64>)>,
    pub by_chain: bool,
    /// The chains `--exclude-chains` / `--chains` dropped, sorted; absent when
    /// the whole cloud was used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub excluded_chains: Option<Vec<usize>>,
    /// `--allow-forcing-extrapolation` as given on the command line.
    pub allow_forcing_extrapolation: bool,
    /// The filters' particle count (D85), present whenever a filter runs
    /// (the one-step band or the forecast). Where it came from is recorded
    /// in the manifest, not here, so `--particles` equal to the default
    /// addresses the same output as no flag.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub particles: Option<usize>,
    /// A forecast's state source, as resolved: absent outside a forecast. How
    /// it was asked for (the flag or the default) is not recorded, so the two
    /// address one output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_source: Option<crate::fit::prediction_request::StateSource>,
    /// Under the fit source, the forward replicates per draw; `particles` is
    /// then absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replicates: Option<usize>,
    /// Under the fit source, the digest of the selected draws' keys,
    /// parameter values and stored restart states
    /// ([`crate::fit::origin_ensemble::OriginEnsemble::digest`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_ensemble: Option<String>,
    /// What a forecast's plan contributes to its predictions' inputs: the
    /// target set (with each target's design values), the design provenance
    /// and the covariate statements. Absent outside a forecast. Held-out
    /// outcomes never enter it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub forecast: Option<ForecastKey>,
    /// [`crate::fit::supplied_rows::SuppliedRows::address`]: a digest of the
    /// rows `--data` and `--data-held-out` supplied, as the identity holds
    /// them; `None` when it holds none. Left out of the options' encoding,
    /// and so of the identity's `settings`, which holds the rows themselves
    /// as `conditioning` and `target_rows`; [`Self::address_key`] folds it.
    #[serde(skip)]
    pub supplied_rows: Option<String>,
}

/// The plan's half of a forecast's address (D80, D81).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct ForecastKey {
    /// [`crate::fit::forecast_plan::ForecastPlan::targets_digest`]: every
    /// target's stream, period or instant, and design values.
    pub targets: String,
    /// By `--design` source, when its design values were known
    /// (`--design-provenance`). Empty, and absent from the encoding, when no
    /// target reads a design value.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub design: BTreeMap<String, crate::args::types::Availability>,
    /// What each data-table forcing the forecast reads after its origin is
    /// stated to be there (`--covariate`), by forcing. Empty, and absent from
    /// the encoding, when the forecast reads no table forcing after its
    /// origin.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub covariates: BTreeMap<String, crate::args::types::CovariateStatement>,
}

/// What [`PredictOptions::address_key`] hashes: the run, the engine that
/// computes the prediction, and the options.
#[derive(serde::Serialize)]
struct PredictAddress<'a> {
    run_id: &'a str,
    engine: &'a str,
    options: &'a PredictOptions,
    #[serde(skip_serializing_if = "Option::is_none")]
    supplied_rows: Option<&'a str>,
}

/// Hex digits of the address key: 128 bits.
pub(crate) const PREDICT_KEY_HEX: usize = 32;

impl PredictOptions {
    /// What `camdl predict <run>` with no options uses on a chain-binomial
    /// fit.
    pub(crate) fn defaults() -> Self {
        PredictOptions {
            requests: crate::fit::prediction_request::ResolvedPredict::default_filtered(),
            n_draws: DEFAULT_PREDICT_DRAWS,
            seed: 1,
            stream: Vec::new(),
            scenarios: Vec::new(),
            enable: Vec::new(),
            disable: Vec::new(),
            sweep: Vec::new(),
            by_chain: false,
            excluded_chains: None,
            allow_forcing_extrapolation: false,
            particles: None,
            state_source: None,
            replicates: None,
            origin_ensemble: None,
            forecast: None,
            supplied_rows: None,
        }
    }

    /// The free-forward horizon alone over the cloud `excluded` leaves, every
    /// other option at its default — what `fit table --quantity` derives with.
    pub(crate) fn free_forward(excluded: Option<&crate::chain_selection::SubsetInfo>) -> Self {
        PredictOptions {
            requests: crate::fit::prediction_request::ResolvedPredict::free_forward(),
            excluded_chains: excluded_chain_ids(excluded),
            ..Self::defaults()
        }
    }

    /// The options of `args`, with the requests and the chain selection as
    /// resolved against the fit (`requests`, `excluded`).
    pub(crate) fn of(
        args: &crate::args::PredictArgs,
        requests: crate::fit::prediction_request::ResolvedPredict,
        excluded: Option<&crate::chain_selection::SubsetInfo>,
    ) -> Self {
        PredictOptions {
            requests,
            n_draws: args.flags.n_draws.unwrap_or(DEFAULT_PREDICT_DRAWS),
            seed: args.flags.seed.unwrap_or(1),
            stream: args.flags.stream.clone(),
            scenarios: args.flags.scenarios.clone(),
            enable: args.flags.enable.clone(),
            disable: args.flags.disable.clone(),
            sweep: args.flags.sweep.iter().map(|s| (s.name.clone(), s.grid.expand())).collect(),
            by_chain: args.posterior.by_chain,
            excluded_chains: excluded_chain_ids(excluded),
            allow_forcing_extrapolation: args.flags.forcing_extrapolation.allow_forcing_extrapolation,
            particles: None,
            state_source: None,
            replicates: None,
            origin_ensemble: None,
            forecast: None,
            supplied_rows: None,
        }
        .normalised()
    }

    /// The options in their canonical form: the stream, scenario, enable and
    /// disable lists as sets (sorted), so the order they were spelled in does
    /// not key a different address.
    pub(crate) fn normalised(mut self) -> Self {
        self.stream.sort();
        self.stream.dedup();
        self.scenarios.sort();
        self.enable.sort();
        self.disable.sort();
        self
    }

    /// The address key of a prediction of `run_id` with these options by this
    /// engine: the first [`PREDICT_KEY_HEX`] hex digits (128 bits) of the
    /// SHA-256 of [`PredictAddress`]'s JSON. The engine is the key of the
    /// ambient identity every result on the store is grouped by
    /// ([`crate::camdl_store::ambient`]): the build fingerprint
    /// [`crate::version::ENGINE_ID`] and the environment switches that can
    /// change a result. So a build with uncommitted changes never reads or
    /// overwrites another build's prediction, and neither does a prediction
    /// made under a switch (`CAMDL_EVAL_UNRESOLVED`, …) one made without it.
    pub(crate) fn address_key(&self, run_id: &str) -> String {
        self.address_key_by(run_id, &prediction_engine_key())
    }

    fn address_key_by(&self, run_id: &str, engine: &str) -> String {
        let json = serde_json::to_string(&PredictAddress {
            run_id,
            engine,
            options: self,
            supplied_rows: self.supplied_rows.as_deref(),
        })
            .expect("PredictOptions serializes");
        crate::hashing::sha256_hex(json.as_bytes())[..PREDICT_KEY_HEX].to_string()
    }
}

/// The key of the engine a prediction is made by: this build and the
/// environment switches that can change a result, as the store keys them
/// ([`crate::camdl_store::ambient`]).
fn prediction_engine_key() -> String {
    match crate::camdl_store::ambient() {
        store::Build::Known(e) | store::Build::Incomplete(e) => store::Identity::key(&e).to_hex(),
    }
}

/// Record on a prediction's manifest `doc` the engine that made it, spelled as
/// `run.json` spells it: `engine_version`, the build fingerprint, and
/// `engine_switches`, the switches that were on (absent when none was). The
/// address key folds the same identity, so two predictions that differ only in
/// the engine are told apart inside their files as well as by their
/// directories.
pub(crate) fn stamp_engine(doc: &mut serde_json::Value) {
    doc["engine_version"] = serde_json::Value::String(crate::version::ENGINE_ID.to_string());
    let switches = crate::env::get().engine_switches();
    if !switches.is_empty() {
        doc["engine_switches"] = serde_json::to_value(&switches).expect("an engine switch serializes");
    }
}

/// The chain ids a resolved selection dropped, in order.
fn excluded_chain_ids(excluded: Option<&crate::chain_selection::SubsetInfo>) -> Option<Vec<usize>> {
    excluded.map(|i| i.excluded.iter().map(|c| c.0).collect())
}

/// [`PredictOptions::stream`]: `null`, a bare name, or a list of several.
fn serialize_streams<S: serde::Serializer>(streams: &[String], s: S) -> Result<S::Ok, S::Error> {
    use serde::Serialize;
    match streams {
        [] => s.serialize_none(),
        [one] => one.serialize(s),
        many => many.serialize(s),
    }
}

/// Evenly-spaced, deterministic subsample of a posterior cloud down to `cap`
/// draws (the whole cloud when `cap >= len`, always at least one). Both horizons
/// cap the cloud through this one seam, so a fit-grade cloud is never silently
/// replayed at full size. The pick is STRIDED across the whole cloud
/// (`idx = i * total / n_used`), never `take(cap)` of the front — a front-take
/// would bias the band toward early sweeps / a single chain. Chosen draws are
/// returned in cloud order.
pub(crate) fn subsample_draws<T>(draws: &[T], cap: usize) -> Vec<&T> {
    subsample_indices(draws.len(), cap).into_iter().map(|i| &draws[i]).collect()
}

/// The subsample as INDICES into the cloud. Everything a draw carries that is
/// not in its parameter row — its `(chain, draw)` key, and so the saved
/// smoothing path a `value_at(..., last_obs)` reads (gh#722) — has to be picked
/// by the SAME indices, and re-deriving the stride at the second call site is
/// how the two silently drift apart.
pub(crate) fn subsample_indices(total: usize, cap: usize) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let n_used = cap.min(total).max(1);
    if n_used >= total {
        (0..total).collect()
    } else {
        (0..n_used).map(|i| (i * total) / n_used).collect()
    }
}

/// The subsample of a cloud whose draw `i` came from chain `chain_of[i]`, as
/// indices in cloud order: every chain present gives the same number of
/// draws, so the reweighting's smoothing, which reads the draws as chains of
/// equal length as loo does, accepts every selection.
///
/// With K chains, the fewest draws of any chain n_min and q = min(⌊cap / K⌋,
/// n_min), each chain gives q draws, strided within it as
/// [`subsample_indices`] strides a cloud: the i-th of chain k's n_k draws in
/// cloud order is taken for i = ⌊j · n_k / q⌋, j = 0, …, q − 1. The cap − q·K
/// draws left over are not taken, so `--n-draws 200` over three chains of
/// 1000 draws replays 198. When q·K is the whole cloud every draw is taken.
/// With cap below K, each of `cap` chains spread over the chain order (the
/// ⌊j · K / cap⌋-th, j = 0, …, cap − 1) gives its first draw.
pub(crate) fn subsample_by_chain(chain_of: &[usize], cap: usize) -> Vec<usize> {
    let mut by_chain: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &c) in chain_of.iter().enumerate() {
        by_chain.entry(c).or_default().push(i);
    }
    let k = by_chain.len();
    if k == 0 {
        return Vec::new();
    }
    let cap = cap.max(1);
    let mut idx: Vec<usize> = if cap < k {
        let chains: Vec<&Vec<usize>> = by_chain.values().collect();
        (0..cap).map(|j| chains[j * k / cap][0]).collect()
    } else {
        let n_min = by_chain.values().map(Vec::len).min().unwrap_or(0);
        let q = (cap / k).min(n_min);
        by_chain.values().flat_map(|rows| subsample_indices(rows.len(), q).into_iter().map(move |j| rows[j])).collect()
    };
    idx.sort_unstable();
    idx
}

/// The `n_draws`-by-chain map when no one-step horizon ran — a borrowable
/// empty, so the render path has one type rather than an `Option` per lookup.
static EMPTY_CHAIN_COUNTS: BTreeMap<usize, usize> = BTreeMap::new();

// ── The one-step-ahead posterior predictive producer ───────────────────────

/// The particle count of a prediction's filters when neither `--particles`,
/// the fit's `[predict] particles` nor a filter of the fit's own gives one:
/// a PGAS fit (its conditional SMC count is not a bootstrap-filter count),
/// any method but PMMH and IF2, and a fixed point.
pub(crate) const DEFAULT_PREDICT_PARTICLES: usize = 500;

/// Where the particle count of a prediction's filters came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ParticleSource {
    /// `--particles`, at a count other than the fit's default.
    Flag,
    /// The fit file's `[predict] particles`.
    FitConfig,
    /// A filter the fit itself ran: a PMMH fit's filter, or the likelihood
    /// re-score that ends an IF2 fit (`[method.loglik_eval] n_particles`).
    FitFilter,
    /// [`DEFAULT_PREDICT_PARTICLES`].
    Default,
}

/// The particle count a fit gives its predictions' filters when no flag does,
/// and where that count comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FitParticles {
    pub n: usize,
    pub source: ParticleSource,
}

impl FitParticles {
    /// A source with no fit (a fixed point), or a fit with no filtering count.
    pub(crate) const DEFAULT: FitParticles =
        FitParticles { n: DEFAULT_PREDICT_PARTICLES, source: ParticleSource::Default };

    /// The fit's `[predict] particles`, else the count of a filter the fit ran
    /// (PMMH's, or IF2's final likelihood re-score), else
    /// [`DEFAULT_PREDICT_PARTICLES`]. `config` is a stored fit's, as
    /// `fit_store::read_fit` reads it back.
    pub(crate) fn of(config: &crate::fit::config_v2::FitConfig) -> FitParticles {
        use crate::fit::config_v2::Algorithm;
        if let Some(n) = config.inference.predict.particles {
            return FitParticles { n: n.get(), source: ParticleSource::FitConfig };
        }
        match config.inference.method.as_ref().map(|m| &m.algorithm) {
            Some(Algorithm::PMMH { particles, .. }) => {
                FitParticles { n: *particles, source: ParticleSource::FitFilter }
            }
            Some(Algorithm::IF2 { loglik_eval, .. }) => {
                FitParticles { n: loglik_eval.n_particles, source: ParticleSource::FitFilter }
            }
            _ => FitParticles::DEFAULT,
        }
    }
}

impl ParticleSource {
    /// The source as a message names it.
    pub(crate) fn describe(self) -> &'static str {
        match self {
            ParticleSource::Flag => "--particles",
            ParticleSource::FitConfig => "its fit's [predict] particles",
            ParticleSource::FitFilter => "the count of its fit's own filter",
            ParticleSource::Default => "the default",
        }
    }
}

/// The particle count every filter a prediction runs per posterior draw uses
/// (the one-step band's and the forecast's), as resolved, and where it came
/// from. Only `n` is in the prediction's identity. `source` is a function of
/// `n` and the fit the identity names: `--particles` equal to the fit's
/// default is the same computation as no flag and is recorded as the
/// default's source, so the stored bytes do not depend on which invocation
/// computed them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PredictParticles {
    pub n: usize,
    pub source: ParticleSource,
}

impl PredictParticles {
    /// `--particles` when given, else the fit's default
    /// ([`FitParticles::of`]): the one resolution `camdl predict`,
    /// `camdl score` and `camdl compare` share.
    pub(crate) fn resolve(flag: Option<usize>, fit: FitParticles) -> Result<Self, String> {
        match flag {
            Some(0) => Err("--particles must be at least 1".into()),
            Some(n) if n != fit.n => Ok(PredictParticles { n, source: ParticleSource::Flag }),
            _ => Ok(PredictParticles { n: fit.n, source: fit.source }),
        }
    }
}

/// One chain's share of the one-step pool, and the number of draws behind it.
#[cfg_attr(test, derive(Debug))]
struct ChainPool {
    /// `pooled[stream_idx][obs_idx]` = ỹ over (live particles × this chain's
    /// draws), draw by draw.
    pooled: Vec<Vec<Vec<f64>>>,
    /// `dead[draw][obs_idx][particle]`: for each of this chain's draws in
    /// order, the particles the filter held dead at each stop.
    dead: Vec<Vec<Vec<bool>>>,
    /// Draws of this chain in the subsample, every one of which contributed a
    /// filter pass.
    n_pooled: usize,
    /// This chain's draws, by their place in the draw selection, in the order
    /// `dead` and `pooled` hold them.
    draws: Vec<usize>,
}

/// The one-step predictive: per-(stream-leaf, obs-time) particle samples,
/// partitioned by the chain each draw came from, plus how many draws
/// contributed.
///
/// The partition is always built, not only under `--by-chain`, so there is one
/// accumulation path rather than two that could drift. The pooled band is
/// [`PooledOneStep::cell`], the concatenation of every chain's samples at that
/// cell — the same multiset a single flat pool would hold. `quantile` sorts a
/// copy of its input ([`crate::quantile::quantile`]), so the concatenation
/// order cannot change the band; the pooled rows are byte-identical to the
/// pre-partition ones either way.
#[cfg_attr(test, derive(Debug))]
struct PooledOneStep {
    /// Leaf stream names, from the first successful filter result (identical
    /// across draws — same obs model).
    stream_names: Vec<String>,
    /// Union observation-time axis, same provenance.
    obs_times: Vec<f64>,
    /// Chain id → its pool. `None` is the whole cloud, used when `draws.tsv`
    /// carries no chain column and no chain can be named; a keyed cloud never
    /// mixes the two.
    by_chain: BTreeMap<Option<usize>, ChainPool>,
    /// Draws pooled: every draw of the subsample.
    n_pooled: usize,
    /// Each draw's filter as its weights read it, in the order of the draw
    /// selection.
    filters: Vec<crate::fit::draw_weights::DrawFilter>,
}

impl PooledOneStep {
    /// The predictive mixture behind [`Self::cell`] at stop `ti`: every draw
    /// at its weight in `weights`, with its particles' death mask there, in
    /// the order the cell concatenates their samples.
    fn mixture(&self, ti: usize, weights: &WeightsAt) -> Result<crate::fit::mixture::Mixture, String> {
        mixture_of(self.by_chain.values(), ti, weights, false)?
            .ok_or_else(|| "internal error: the draws' weights at a stop have no positive weight".to_string())
    }

    /// The predictive mixture of chain `chain`'s own band at stop `ti`: its
    /// draws at their weights in `weights`, renormalised over the chain.
    /// `None` when every draw of the chain has weight zero.
    fn chain_mixture(&self, chain: usize, ti: usize, weights: &WeightsAt) -> Result<Option<crate::fit::mixture::Mixture>, String> {
        mixture_of(std::iter::once(&self.by_chain[&Some(chain)]), ti, weights, true)
    }

    /// Every chain's ỹ at one `(stream, obs)` cell, concatenated — the operand
    /// of the pooled band. A stream with no row at the stop has no entry.
    fn cell(&self, si: usize, ti: usize) -> Vec<f64> {
        let n: usize = self.by_chain.values().map(|c| c.pooled[si][ti].len()).sum();
        let mut out = Vec::with_capacity(n);
        for c in self.by_chain.values() {
            out.extend_from_slice(&c.pooled[si][ti]);
        }
        out
    }

    /// The chains that can be banded on their own: every chain of a keyed
    /// cloud, and none of an unkeyed one.
    fn bandable_chains(&self) -> Vec<usize> {
        self.by_chain.keys().filter_map(|k| *k).collect()
    }
}

/// The mixture of the draws of `pools` at stop `ti`. Draws without
/// importance weights are at equal weight; reweighted draws take their
/// weights in `weights`, renormalised over `pools` when `renormalise` is set
/// (a chain's own band). `None` when the draws of `pools` have no positive
/// weight.
fn mixture_of<'a>(
    pools: impl Iterator<Item = &'a ChainPool>,
    ti: usize,
    weights: &WeightsAt,
    renormalise: bool,
) -> Result<Option<crate::fit::mixture::Mixture>, String> {
    let pools: Vec<&ChainPool> = pools.collect();
    let masks: Vec<&[bool]> = pools.iter().flat_map(|c| c.dead.iter().map(|d| d[ti].as_slice())).collect();
    let bad = |e: score::weighted::WeightError| format!("internal error: the draws' weights: {e}");
    let w = match weights {
        WeightsAt::Reweighted(iw) => {
            let v: Vec<f64> = pools.iter().flat_map(|c| c.draws.iter().map(|&d| iw.weights()[d])).collect();
            let total: f64 = v.iter().sum();
            if total == 0.0 {
                return Ok(None);
            }
            let v = if renormalise { v.iter().map(|x| x / total).collect() } else { v };
            score::weighted::Weights::new(v).map_err(bad)?
        }
        WeightsAt::Equal | WeightsAt::Fixed | WeightsAt::Point => score::weighted::Weights::equal(masks.len()).map_err(bad)?,
    };
    crate::fit::mixture::Mixture::new(&w, &masks).map(Some)
}

/// What the one-step producer yields: the banded streams plus the draw
/// accounting the artifact reports.
struct OneStepBands {
    /// One entry per logical stream, each carrying the pooled rows and (under
    /// `--by-chain`) that stream's per-chain rows.
    streams: Vec<StreamBands>,
    /// Draws behind the pooled `all` rows.
    n_pooled: usize,
    /// Chain id -> draws behind that chain's own rows. Empty without
    /// `--by-chain`.
    n_pooled_by_chain: BTreeMap<usize, usize>,
    /// The conditioning rows: per leaf stream, sorted by name, the rows every band's
    /// filter walked and how many of them the fit held out.
    filtered: Vec<FilteredStream>,
    /// With outcomes bound, every row the pass predicted whose outcome is
    /// known, the rows after the conditioning ones included; empty otherwise.
    scored: crate::fit::scoring::Scored,
    /// The draws' weights at the pass's origins.
    weights: crate::fit::draw_weights::WeightsRecord,
}

/// One draw's one-step record that a score reads, `[stop][stream][particle]`:
/// the predictive draws, and the per-stream and joint log densities of the
/// observed values at the particles they were drawn from; and `[stop][particle]`
/// the particles the filter held dead there. `joint` is the filter's log
/// weight, which counts the assimilated values alone; `held_out` is each
/// held-out value's log density, empty at a stop that holds none.
struct DrawRecord {
    samples: Vec<Vec<Vec<f64>>>,
    log_liks: Vec<Vec<Vec<f64>>>,
    joint: Vec<Vec<f64>>,
    dead: Vec<Vec<bool>>,
    held_out: Vec<Vec<Vec<f64>>>,
}

/// A draw the one-step pool filters: the chain its rows are banded under
/// (`--by-chain`; `None` when the cloud names no chain), and how a refusal
/// names it.
struct PoolDraw {
    chain: Option<usize>,
    name: String,
}

/// The pool's draws `idx` of the cloud, named by their `(chain, draw)` key
/// and row of `draws.tsv` where the cloud carries them, and otherwise by
/// their place in the cloud.
fn pool_draws(keys: Option<&DrawKeys>, treatment: TreatmentKind, idx: &[usize]) -> Vec<PoolDraw> {
    idx.iter()
        .map(|&i| match keys {
            Some(k) => PoolDraw {
                chain: k.per_draw[i].map(|(c, _)| c),
                name: crate::fit::forecast_output::DrawRef { cloud_row: k.rows[i], key: k.per_draw[i] }.describe(),
            },
            None => PoolDraw {
                chain: None,
                name: match treatment {
                    TreatmentKind::PlugIn => format!("copy {i} of the fixed point"),
                    TreatmentKind::Posterior => {
                        format!("posterior draw {i} of the cloud (its draws.tsv names no chain or draw)")
                    }
                },
            },
        })
        .collect()
}

/// A stop of the one-step filter as a refusal names it: its time on the
/// model axis, and the streams whose observed values it assimilates.
struct FilterStop {
    time: f64,
    streams: Vec<String>,
}

impl FilterStop {
    /// The stops of `obs_model`'s union axis, in order.
    fn of(obs_model: &sim::inference::MultiStreamObsModel) -> Vec<FilterStop> {
        let names = obs_model.stream_names();
        obs_model
            .obs_times()
            .iter()
            .enumerate()
            .map(|(i, &time)| FilterStop {
                time,
                streams: (0..names.len())
                    .filter(|&s| {
                        matches!(
                            obs_model.cell_state(s, i),
                            sim::inference::obs_attempt::ObsCellState::Scored { .. }
                        )
                    })
                    .map(|s| names[s].clone())
                    .collect(),
            })
            .collect()
    }

    /// "the stop at t = 7 (stream 'cases')", or the stop's index when the
    /// axis holds no such stop.
    fn describe(stops: &[FilterStop], i: usize) -> String {
        let Some(s) = stops.get(i) else {
            return format!("stop {i} of the filter's {} stops", stops.len());
        };
        let streams = match s.streams.as_slice() {
            [] => "assimilating no value".to_string(),
            [one] => format!("stream '{one}'"),
            many => format!("streams {}", many.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", ")),
        };
        format!("the stop at t = {} ({streams})", crate::quantile::fmt_time(s.time))
    }
}

/// What the one-step pool does with a draw whose filter gives a row zero
/// likelihood: every live particle gives the observed value density zero, so
/// the filter's likelihood estimate is zero. On a training row the prediction
/// fails under every rule, because the filter could not reconstruct the state
/// the training rows condition; the rules differ after the training rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ZeroLikelihood {
    /// The training extent T: a row ending at or before it is a training row.
    pub training_extent: f64,
    pub after_training: AfterTraining,
}

/// What a zero likelihood of a row after the training rows does to the draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AfterTraining {
    /// The draw's importance ratio is zero from that row on, so it has weight
    /// zero at every later origin and needs no particles there; its
    /// predictions of the row itself, recorded before the row was
    /// assimilated, stay in that row's mixture. The draws are reweighted.
    WeightZero,
    /// The prediction fails: the draws keep their equal weights
    /// (`--parameter-update fixed`), so the draw's particles, resampled from
    /// states that cannot produce the data, would stand in every later row's
    /// mixture.
    FailFixed,
    /// The prediction fails: the copies of one parameter point are not
    /// reweighted, for the same reason.
    FailPoint,
}

/// Filter every posterior draw and pool the per-(stream, time) one-step
/// predictive samples. The filter call is injected (`run_filter(draw_idx,
/// params, seed, withheld)`) so the policy below is unit-testable without a
/// fit on disk; production passes `bootstrap_filter`. With `withheld =
/// Some(b)` the filter is given no value to assimilate at stop `b` or after,
/// and its stops are the same.
///
/// A draw whose filter loses its particles (`SimError::PFDegenerate`: every
/// particle dead, or the effective sample size below its floor), so that the
/// filter stopped, fails the prediction, as it fails a forecast. The draws a
/// filter loses are those under which the data were least probable, so
/// pooling the rest would narrow the bands and raise the score. Every draw
/// is still run, so the error says how many failed and names the first: its
/// draw, the stop and why. Such a failure can mean the filter has too few
/// particles for that draw, which `--particles` changes without changing what
/// is reported. Any other filter error fails on its first occurrence,
/// because it trips the same way for every draw.
///
/// A filter that gives a row zero likelihood (every live particle gives the
/// observed values density zero) returns its record, with the first such
/// stop in `PFilterResult::collapse` and an increment of `−∞` there, and is
/// treated by `zero` ([`ZeroLikelihood`]). On a training row, and after the
/// training rows wherever the draws keep their weights, it fails the
/// prediction: the particles the draw carries past that stop were resampled
/// from states that cannot produce the data, and at an unchanged weight they
/// would stand in every later row's mixture. Where the draws are reweighted
/// the draw has weight zero from that stop on and contributes no state after
/// it: its death mask there marks every particle. After such a zero the
/// degeneracy check often stops the filter a few stops later, with no
/// record; under that rule the draw is run again with every value from the
/// stop it stopped at withheld, and a zero likelihood after the training rows
/// before that stop is read from the record the second run returns (its
/// computation before the stop is the same). A draw that stopped with no such
/// zero before it fails as a loss of the particles.
fn pool_one_step_draws(
    param_sets: &[Vec<f64>],
    draws: &[PoolDraw],
    stops: &[FilterStop],
    flow_streams: &[bool],
    base_seed: u64,
    zero: ZeroLikelihood,
    mut run_filter: impl FnMut(
        usize,
        &[f64],
        u64,
        Option<usize>,
    ) -> Result<sim::inference::particle_filter::PFilterResult, sim::SimError>,
) -> Result<PooledOneStep, String> {
    let mut by_chain: BTreeMap<Option<usize>, ChainPool> = BTreeMap::new();
    let mut filters: Vec<crate::fit::draw_weights::DrawFilter> = Vec::with_capacity(param_sets.len());
    let mut stream_names: Vec<String> = Vec::new();
    let mut obs_times: Vec<f64> = Vec::new();
    // Draws whose filter stopped having lost its particles: the draw, the
    // stop and why.
    let mut lost: Vec<(usize, usize, sim::error::PFDegenerateKind)> = Vec::new();
    // Draws whose filter gave a stop zero likelihood where the rule fails the
    // prediction: the draw, the filter's record of the stop, and whether the
    // stop is a training row's.
    let mut refused_zero: Vec<(usize, sim::inference::particle_filter::FilterCollapse, bool)> = Vec::new();
    let after_t = |t: f64| t > zero.training_extent + sim::time::TIME_TIE_EPS;

    for (draw_idx, params) in param_sets.iter().enumerate() {
        // Distinct, reproducible per-draw seed: mix the draw index into the
        // base seed so each filter pass has its own RNG stream and the whole
        // run is deterministic given `base_seed`.
        let seed = crate::fit::forecast_driver::draw_seed(base_seed, draw_idx);
        let result = match run_filter(draw_idx, params, seed, None) {
            Ok(r) => r,
            Err(sim::SimError::PFDegenerate { kind, obs_window: b, .. }) => {
                let again = match zero.after_training {
                    AfterTraining::WeightZero => match run_filter(draw_idx, params, seed, Some(b)) {
                        Ok(r) => {
                            let at = r.collapse.as_ref().map(|c| c.obs_index);
                            let times = r.prequential.as_ref().map(|p| p.obs_times.as_slice()).unwrap_or(&[]);
                            match at {
                                Some(c) if c < b && times.get(c).is_some_and(|&t| after_t(t)) => Some(r),
                                _ => None,
                            }
                        }
                        Err(_) => None,
                    },
                    AfterTraining::FailFixed | AfterTraining::FailPoint => None,
                };
                match again {
                    Some(r) => r,
                    None => {
                        lost.push((draw_idx, b, kind));
                        continue;
                    }
                }
            }
            Err(e) => {
                return Err(format!("one-step filter failed on {}: {e:?}", draws[draw_idx].name));
            }
        };
        let mut preq = result.prequential.ok_or_else(|| {
            "one-step filter did not record prequential samples (record_prequential was \
             requested but the result is empty — internal error)"
                .to_string()
        })?;
        let zero_at = match result.collapse {
            None => None,
            Some(c) => {
                let training = !after_t(preq.obs_times[c.obs_index]);
                match (training, zero.after_training) {
                    (false, AfterTraining::WeightZero) => Some(c.obs_index),
                    _ => {
                        refused_zero.push((draw_idx, c, training));
                        continue;
                    }
                }
            }
        };
        if let Some(c) = zero_at {
            // Weight zero after the row: no particle of the draw is a state
            // of a later row's mixture.
            for mask in preq.dead.iter_mut().skip(c + 1) {
                mask.iter_mut().for_each(|d| *d = true);
            }
        }

        if stream_names.is_empty() {
            stream_names = preq.stream_names.clone();
            obs_times = preq.obs_times.clone();
        }

        // This draw's chain gets its own accumulator, created on first use and
        // sized to the axes the first successful filter established.
        let chain = draws[draw_idx].chain;
        let pool = by_chain.entry(chain).or_insert_with(|| ChainPool {
            pooled: vec![vec![Vec::new(); obs_times.len()]; stream_names.len()],
            dead: Vec::new(),
            n_pooled: 0,
            draws: Vec::new(),
        });
        pool.n_pooled += 1;
        pool.draws.push(draw_idx);
        filters.push(crate::fit::draw_weights::DrawFilter::new(result.ll_increments, zero_at));

        // `per_stream_samples[obs_idx][stream_idx][particle]`. A particle the
        // filter killed holds a draw from its dead state, which is no sample
        // of the predictive: the pool keeps the live particles' draws, the
        // states of the row's mixture, which a score reads too
        // ([`draw_contribution`]), and the mask that says which they are. A
        // stream with no row at a stop has no finite draw at any particle.
        for (obs_idx, per_stream) in preq.per_stream_samples.iter().enumerate() {
            let dead = &preq.dead[obs_idx];
            for (stream_idx, particles) in per_stream.iter().enumerate() {
                let live: Vec<f64> = particles.iter().zip(dead).filter(|(_, &d)| !d).map(|(&y, _)| y).collect();
                // Skip only when this stream is genuinely unscheduled at this
                // stop (`SAMPLE_NOT_SCHEDULED` = NaN, not `SAMPLE_UNDEFINED` =
                // -inf) and not scored here. A scheduled row — whether
                // assimilated, held-out, or missing (`NA`) — whose observation
                // kernel is undefined returns `SAMPLE_UNDEFINED` and must fail
                // loudly rather than being silently skipped.
                let is_scored = stops.get(obs_idx)
                    .is_some_and(|st| st.streams.iter().any(|n| n == &stream_names[stream_idx]));
                if !is_scored && live.iter().all(|y| y.is_nan()) {
                    continue;
                }
                if let Some(&y) = live.iter().find(|y| !y.is_finite()) {
                    let hint = sim::inference::obs_model::flow_ratio_undefined_hint(
                        flow_streams.get(stream_idx).copied().unwrap_or(false),
                        y,
                    );
                    return Err(format!(
                        "the one-step predictive draw of stream '{}' at t = {} is not finite ({y}) at a live particle \
                         of {} — the observation kernel is undefined here{hint}",
                        stream_names[stream_idx], obs_times[obs_idx], draws[draw_idx].name
                    ));
                }
                pool.pooled[stream_idx][obs_idx].extend(live);
            }
        }
        pool.dead.push(preq.dead);
    }

    let n_total = param_sets.len();
    if let Some((d, c, training)) = refused_zero.first() {
        // The streams the stop scored `−∞` at, with what the swarm held there.
        let attempts: Vec<String> = c.attempts.iter().filter(|a| a.n_neg_inf > 0).map(|a| a.to_string()).collect();
        let detail = if attempts.is_empty() { String::new() } else { format!(" ({})", attempts.join("; ")) };
        let why = match (training, zero.after_training) {
            (true, _) => "The row is a training row: the filter could not reconstruct the state the training rows \
                          condition, and the prediction is refused. Rerun with more particles (--particles), or \
                          check the fit and the rows given."
                .to_string(),
            (false, AfterTraining::FailFixed) => "Under --parameter-update fixed the draws of a one-step prediction \
                 are held at equal weights, so such a draw would stand in every later row's predictive mixture with \
                 particles that cannot have produced the observed values, and the prediction is refused. Rerun with \
                 more particles (--particles), or with --parameter-update reweight, under which such a draw has \
                 weight zero from that row on."
                .to_string(),
            (false, _) => "The copies of a fixed point are held at equal weights, so such a copy would stand in every \
                 later row's predictive mixture with particles that cannot have produced the observed values, and \
                 the prediction is refused. Rerun with more particles (--particles), or check the fit and the rows \
                 given."
                .to_string(),
        };
        return Err(format!(
            "the one-step filter of {} of {n_total} posterior draws gave a row zero likelihood (first: {}, at {}: \
             every live particle gave the observed values density zero{detail}). {why}",
            refused_zero.len(),
            draws[*d].name,
            FilterStop::describe(stops, c.obs_index),
        ));
    }
    if let Some((d, stop, kind)) = lost.first() {
        use sim::error::PFDegenerateKind;
        let why = match kind {
            PFDegenerateKind::AllParticlesDead => {
                "every particle was lost to a numerical failure of the step, such as a negative count".to_string()
            }
            PFDegenerateKind::EssCollapsed { last_ess } => format!(
                "the effective sample size stayed at or below its floor for {} consecutive stops ({last_ess:?})",
                last_ess.len()
            ),
            other => format!("the filter stopped ({other:?})"),
        };
        return Err(format!(
            "the one-step filter of {} of {n_total} posterior draws lost its particles (first: {}, at {}: {why}). \
             A one-step prediction reports all draws or none: rerun with more particles (--particles), or check \
             the fit.",
            lost.len(),
            draws[*d].name,
            FilterStop::describe(stops, *stop),
        ));
    }
    Ok(PooledOneStep {
        stream_names,
        obs_times,
        by_chain,
        n_pooled: n_total,
        filters,
    })
}

/// Build the one-step-ahead posterior predictive bands: for each (subsampled)
/// posterior draw θ, run a bootstrap filter over the data with
/// `record_prequential = true`, capturing the per-particle one-step predictive
/// samples `ỹ ∼ p(y | x_t, θ)` at each observation time (the particles are
/// distributed as `p(x_t | y_{1:t-1}, θ)` at that point). Pool over
/// (particles × draws) per `(stream-leaf, time)`, quantile, and group by logical
/// source + stratum exactly like the free-forward path. Mode = one_step.
///
/// [`OneStepBands::n_pooled`] is the number of draws pooled, for the `n_draws`
/// artifact column.
///
/// `by_chain` additionally bands each chain's own draws into
/// [`StreamBands::per_chain`]. That is a *grouping* of the same reduction, not a
/// decomposition of the particle contribution: each chain's band pools its own
/// draws x particles exactly as the pooled band pools all of them, so the
/// particle pooling affects a per-chain band's width the same way it already
/// affects the pooled one. (What is deferred to gh#798 is R-hat/ESS on one-step
/// rows, which would need the particle contribution separated; the per-chain
/// rows carry no convergence cells for the same reason the free-forward ones do
/// not -- a between-chain statistic has nothing to compare one chain against.)
#[allow(clippy::too_many_arguments)]
/// The fitted model compiled for the one-step filter: `model` (parameters
/// already seeded) with the fit's intervention selection applied. The filter
/// re-scores the observed series, so it must run the interventions the fit's
/// likelihood ran — no more (every declared toggleable intervention, which an
/// unfiltered compile would keep) and no fewer.
fn fitted_compiled(
    model: &ir::Model,
    fit_base: &crate::util::FitBase,
    eval: sim::EvalSettings,
) -> Result<std::sync::Arc<sim::CompiledModel>, String> {
    let mut fitted = model.clone();
    fit_base.filter(&mut fitted)?;
    Ok(std::sync::Arc::new(
        sim::CompiledModel::new(fitted)
            .map_err(|e| format!("compiling the fitted model for the one-step filter: {e:?}"))?
            .with_eval_settings(eval),
    ))
}

fn one_step_bands(
    out: &crate::out::Out,
    compiled: std::sync::Arc<sim::CompiledModel>,
    model: &ir::Model,
    config: &crate::fit::config_v2::Problem,
    dt: f64,
    selection: &StreamSelection,
    binomial: sim::rng::BinomialAlgorithm,
    fit: &FilterableFit,
    n_draws_cap: usize,
    n_particles: usize,
    base_seed: u64,
    schema: Option<&ObsSchema>,
    by_chain: bool,
    training_rows: &TrainingRows,
    prediction_rows: &BTreeMap<String, (Vec<crate::fit::observed_rows::ObservedRow>, usize)>,
    evaluation: Option<&crate::fit::conditioning_rows::EvaluationOutcomes>,
    fixed_point: bool,
    policy: crate::fit::prediction_request::ParameterUpdate,
) -> Result<OneStepBands, String> {
    use sim::inference::{
        bootstrap_filter, multi_stream_obs::StreamProjection,
        traits::SMCConfig, BoundObs, ChainBinomialProcess, MultiStreamObsModel,
    };
    use crate::fit::runner::ObsStream;

    // ── Build the filter obs model ONCE. Resolution here is predict-specific
    // (reads only the leaves `selection` makes eligible — D76; iterates in `model.observations` order so `stream_idx`
    // maps back to its IR leaf via `bound_leaves`), so it does NOT route through
    // `resolve_and_load_obs_streams`. But the `ObsStream -> StreamSpec` assembly
    // (the bug-prone shared part) IS routed through the single shared builder
    // `stream_specs_from_obs_streams`, the same one `fit run` and `pfilter` use.
    // Each bound leaf reuses `runner::load_observations` for its cells + cadence.
    let data = config.data_spec().map_err(|e| {
        format!("this fit has no [data] block to read the observed series from: {e}")
    })?;
    let bindings = crate::fit::stream_bindings::StreamBindings::resolve(model, data)
        .map_err(|e| format!("resolving [data]: {e}"))?;
    let effective = bindings.training_by_source();
    let time_opts = crate::caltime_load::TimeOpts {
        origin: model.origin.as_deref(),
        time_unit: &model.time_unit,
        dt,
        t_start: model.simulation.t_start,
        format: crate::caltime_load::TimeFormat::Auto,
    };

    // Bound leaves, in `model.observations` order, so `stream_idx` (the index
    // into the obs model's `stream_names()`) maps back to its IR leaf here.
    let mut bound_leaves: Vec<&ir::observation::ObservationModel> = Vec::new();
    let mut obs_streams: Vec<ObsStream> = Vec::new();
    // Per leaf, how many of its rows the prediction conditions on: its
    // conditioning rows come first, then the target rows supplied after
    // them. Every row it predicts is written as a band. The filter is
    // handed the conditioning rows to assimilate and the target rows as rows
    // it only predicts, under a score as under `camdl predict`.
    let mut n_conditioning: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for obs_model in &model.observations {
        if !selection.includes(&obs_model.name) {
            continue; // not eligible: skipped or failed, and named by the caller (D76)
        }
        let data_path = bound_path(effective, obs_model)?;
        let (mut rows, n_cond) = prediction_rows
            .get(&obs_model.name)
            .cloned()
            .ok_or_else(|| format!("internal error: no rows of the bound stream '{}'", obs_model.name))?;
        let n_rows = rows.len();
        n_conditioning.insert(obs_model.name.clone(), n_cond);
        if let Some(e) = evaluation {
            let outcomes = e.outcomes(&obs_model.name);
            // A target row's outcome is bound as a held-out cell: the
            // filter's scoring likelihood evaluates it and nothing the
            // filter does reads it, so the predictions do not change.
            for (target, outcome) in rows[n_cond..].iter_mut().zip(outcomes.get(n_cond..).unwrap_or(&[])) {
                if target.measures != outcome.measures {
                    return Err(format!(
                        "row {} of the outcome rows of '{}' measures {:?}, and the prediction predicted {:?} there",
                        target.position + 1,
                        obs_model.name,
                        outcome.measures,
                        target.measures
                    ));
                }
                if let Some(v) = outcome.value {
                    target.cell = Some(sim::inference::ObsCell::HeldOut(v));
                }
            }
            if let Some(after) = outcomes.get(n_rows) {
                return Err(held_out_one_step_refusal(
                    &obs_model.name,
                    &obs_model.source,
                    rows.last().map(|r| r.measures.end()),
                    after.measures.end(),
                    model.simulation.t_end,
                    fixed_point,
                ));
            }
        }
        let projection = StreamProjection::from_ir(&obs_model.projection, &compiled, &obs_model.name)?;
        let times = crate::pfilter::stream_times_of_rows(obs_model, &rows, data_path, &time_opts)?;
        let (obs, cells, aux) = crate::fit::runner::observation_columns(&rows);
        obs_streams.push(ObsStream {
            name: obs_model.name.clone(),
            projection,
            obs_model_ir: obs_model.clone(),
            data: obs,
            cells,
            aux,
            times,
            rows,
        });
        bound_leaves.push(obs_model);
    }
    if obs_streams.is_empty() {
        return Err("no observation streams to predict — check that the model's \
                    observation sources are bound to data in the fit config, and that \
                    --stream (if given) names a real stream"
            .into());
    }

    // The conditioning rows: the filter below walks every row of every
    // stream here, the held-out ones included, so that is what each band's
    // state was conditioned on. And where each row's value is assimilated
    // (the end of what it measures), to find a filter stop's row again.
    // A band is written for the conditioning rows alone, so the rows
    // recorded are theirs whether or not a score continued the pass past
    // them.
    let mut filtered: Vec<FilteredStream> = obs_streams
        .iter()
        .map(|s| {
            let rows = &s.rows[..n_conditioning[&s.name]];
            Ok(FilteredStream {
                stream: s.name.clone(),
                rows: rows.len(),
                held_out_rows: rows.len().saturating_sub(training_rows.partition.rows(&s.name)),
                digest: crate::fit::training_partition::row_digest(rows)?.to_hex(),
            })
        })
        .collect::<Result<_, String>>()?;
    filtered.sort_by(|a, b| a.stream.cmp(&b.stream));
    let row_ends: std::collections::HashMap<&str, Vec<f64>> = obs_streams
        .iter()
        .map(|s| (s.name.as_str(), s.rows.iter().map(|r| r.measures.end()).collect()))
        .collect();

    // The one-step band is `p(y_t | y_{1:t-1})`, drawn from the filter's own
    // accumulator. Each stream's `times` carries its declared periods, so the
    // filter resets every bin exactly where the fit's likelihood did — the
    // first one at its declared start, never accumulating from `t_start`
    // (gh#702, gh#833). Nothing to hand the filter beyond the streams.
    let specs = crate::fit::runner::stream_specs_from_obs_streams(&obs_streams);
    let (bound, _report) = BoundObs::bind(compiled.model.simulation.t_start, specs)
        .map_err(|report| format!("observation data invalid:\n{}", report.render()))?;
    let obs_model = MultiStreamObsModel::new(bound, compiled.clone())
        .map_err(|e| format!("observation model construction failed: {e:?}"))?;

    // gh#191 review (defense-in-depth): one_step runs the chain_binomial particle
    // filter, which does not advance real-valued compartments. A chain_binomial
    // posterior can only exist for a model that already passed
    // check_model_capabilities at fit time (withholding REAL_COMPARTMENTS +
    // rejecting multi-source, gh#121), so this makes the invariant explicit rather
    // than relying purely on the FilterableFit type witness.
    crate::fit::methods::check_model_capabilities(
        crate::run_meta::InferenceBackend::ChainBinomial, &compiled)?;

    // ── Build the process ONCE.
    let process = ChainBinomialProcess::new(compiled.clone());

    // ── Subsample the posterior cloud (never silently run the full cloud).
    //
    // By index, not by value: the chain each draw came from lives beside the
    // cloud (`PosteriorDraws::keys`) and has to be picked by the *same* indices,
    // which `PosteriorDraws::subsample` returns.
    let draws = fit.draws().draws();
    let total = draws.len();
    let idx = fit.draws().subsample(n_draws_cap);
    let chosen: Vec<&IndexMap<String, f64>> = idx.iter().map(|&i| &draws[i]).collect();
    let n_used = chosen.len();
    if n_used < total {
        out.say(format_args!(
            "predict: one_step — subsampling {n_used} of {total} posterior \
             draws (raise with --n-draws)"
        ));
    }
    // The chain behind each replayed draw, and its name. Every chain is
    // `None` when the cloud's `draws.tsv` carries no chain column; the pool
    // then has a single unkeyed bucket and `--by-chain` writes no per-chain
    // rows.
    let pooled_draws = pool_draws(fit.draws().keys(), fit.draws().treatment(), &idx);
    let stops = FilterStop::of(&obs_model);
    let chain_of_draw: Vec<Option<usize>> = pooled_draws.iter().map(|d| d.chain).collect();

    let smc_config = SMCConfig {
        n_particles,
        dt,
        t_start: compiled.model.simulation.t_start,
        skip_first_obs_from_loglik: false,
        record_ancestry: false, path_recording: Default::default(),
        record_prequential: true,
        record_predictions: false, // gh#520: one-step-ahead draws come from `.prequential`, not `.predictions`
        record_stream_means: false,
        max_substeps: sim::inference::degeneracy::ITER_BUDGET,
        // D78: the sampler the fit ran, as the forecast does. Both samplers
        // draw exactly Binomial(n, p), but from different random numbers, so a
        // replay of the fit's filter on another sampler is a different
        // computation from the one the fit's record describes.
        binomial,
    };

    // Each draw's parameter vector — base defaults overlaid by name. The cloud is schema-validated upstream, so
    // every model parameter is present.
    let param_sets: Vec<Vec<f64>> = chosen
        .iter()
        .map(|draw| {
            let mut params = compiled.default_params.clone();
            for (name, &value) in draw.iter() {
                if let Some(&idx) = compiled.param_index.get(name.as_str()) {
                    params[idx] = value;
                }
            }
            params
        })
        .collect();

    // Each draw's record, kept for a score.
    let mut records: Vec<Option<DrawRecord>> = (0..param_sets.len()).map(|_| None).collect();
    let zero = ZeroLikelihood {
        training_extent: training_rows.partition.extent(),
        after_training: match (fit.draws().treatment(), policy) {
            (TreatmentKind::PlugIn, _) => AfterTraining::FailPoint,
            (TreatmentKind::Posterior, crate::fit::prediction_request::ParameterUpdate::Fixed) => AfterTraining::FailFixed,
            (TreatmentKind::Posterior, crate::fit::prediction_request::ParameterUpdate::ImportanceReweight) => {
                AfterTraining::WeightZero
            }
        },
    };
    let flow_streams: Vec<bool> = (0..obs_model.n_streams())
        .map(|si| obs_model.stream_uses_flow_projection(si))
        .collect();
    let pool = pool_one_step_draws(&param_sets, &pooled_draws, &stops, &flow_streams, base_seed, zero, |d, params, seed, withheld| {
        let result = match withheld {
            None => bootstrap_filter(&process, &obs_model, params, &smc_config, seed),
            Some(b) => {
                let from = sim::inference::traits::ObservationModel::obs_time(&obs_model, b);
                let withheld_model = withholding_from(&obs_streams, from, &compiled).map_err(sim::SimError::Validation)?;
                bootstrap_filter(&process, &withheld_model, params, &smc_config, seed)
            }
        };
        if evaluation.is_none() {
            return result;
        }
        // The pool reads the same record, so the record is copied rather
        // than taken.
        if let Ok(r) = &result {
            if let Some(p) = r.prequential.as_ref() {
                records[d] = Some(DrawRecord {
                    samples: p.per_stream_samples.clone(),
                    log_liks: p.per_stream_log_liks.clone(),
                    joint: p.log_liks.clone(),
                    dead: p.dead.clone(),
                    held_out: p.per_stream_held_out_log_liks.clone(),
                });
            }
        }
        result
    })?;
    // A draw with weight zero after a row holds no state of a later row's
    // mixture, in its record as in the pool.
    for (record, filter) in records.iter_mut().zip(&pool.filters) {
        if let (Some(r), Some(c)) = (record.as_mut(), filter.zero_at()) {
            for mask in r.dead.iter_mut().skip(c + 1) {
                mask.iter_mut().for_each(|d| *d = true);
            }
        }
    }
    let PooledOneStep { stream_names, obs_times, n_pooled, .. } = &pool;
    let (stream_names, obs_times, n_pooled) = (stream_names.clone(), obs_times.clone(), *n_pooled);
    let ratios = one_step_ratios(
        &obs_streams,
        &obs_times,
        training_rows.partition.extent(),
        fit.draws().treatment(),
        policy,
        pool.filters.clone(),
        &chain_of_draw,
    )?;
    let weights = ratios.per_stop()?;
    let from_stop = one_step_predicted_from(
        &obs_streams.iter().map(|s| (s.name.as_str(), s.rows.as_slice())).collect::<Vec<_>>(),
        &obs_times,
        compiled.model.simulation.t_start,
        &weights,
    )?;
    // The chains that can be banded on their own, and the draw count each will
    // report. Empty without `--by-chain`, and empty on an unkeyed cloud.
    let chain_ids: Vec<usize> = if by_chain { pool.bandable_chains() } else { Vec::new() };
    if by_chain && chain_ids.is_empty() {
        out.say("predict: one_step — --by-chain wrote no per-chain rows: this \
             fit's draws.tsv carries no chain column, so no chain can be named.");
    }
    let n_pooled_by_chain: BTreeMap<usize, usize> = chain_ids
        .iter()
        .map(|c| (*c, pool.by_chain[&Some(*c)].n_pooled))
        .collect();

    // ── Group leaves by logical source (first-appearance order), exactly like
    // `assemble_predictive`, and build one_step BandRows. `stream_names[si]` is
    // the leaf `obs.name`; map it back to the bound leaf for its source/stratum.
    let leaf_of_name: std::collections::HashMap<&str, &ir::observation::ObservationModel> =
        bound_leaves.iter().map(|o| (o.name.as_str(), *o)).collect();

    let mut order: Vec<String> = Vec::new();
    let mut by_source: IndexMap<String, Vec<usize>> = IndexMap::new();
    for (si, name) in stream_names.iter().enumerate() {
        let leaf = leaf_of_name.get(name.as_str()).ok_or_else(|| {
            format!("one-step: filter stream '{name}' has no matching bound leaf (internal error)")
        })?;
        by_source.entry(leaf.source.clone()).or_insert_with(|| {
            order.push(leaf.source.clone());
            Vec::new()
        }).push(si);
    }

    let mut streams = Vec::new();
    for source in &order {
        let leaf_idxs = &by_source[source];
        let first_leaf = leaf_of_name[stream_names[leaf_idxs[0]].as_str()];
        let leaf_dims: Vec<String> = first_leaf.stratum.iter().map(|k| k.dim.clone()).collect();
        let index_dims = index_dims_for(schema, source, &leaf_dims);
        let mut rows = Vec::new();
        // chain id -> its rows, in the same (leaf, time) order as `rows`.
        let mut per_chain: BTreeMap<usize, Vec<BandRow>> = BTreeMap::new();
        for &si in leaf_idxs {
            let leaf = leaf_of_name[stream_names[si].as_str()];
            let stratum: Vec<(String, String)> =
                leaf.stratum.iter().map(|k| (k.dim.clone(), k.level.clone())).collect();
            for (ti, &t) in obs_times.iter().enumerate() {
                let cell = pool.cell(si, ti);
                if cell.is_empty() {
                    // This stream is not scheduled at this union time (all NaN,
                    // dropped) — emit no row for it (multi-cadence). A declared
                    // period's opening boundary is such a time: the filter
                    // stops there to reset the bin, nothing is observed, and
                    // there is no row to plot against (gh#702, gh#833).
                    continue;
                }
                // The row this stop assimilates, by its position in the
                // stream: the filter stops for a row at the end of what the
                // row measures, and a stream's ends strictly increase.
                let position = row_ends[stream_names[si].as_str()]
                    .iter()
                    .position(|end| (end - t).abs() <= crate::OBS_SNAP_EPS)
                    .ok_or_else(|| format!(
                        "internal error: the one-step filter predicted stream '{}' at t = {t}, \
                         where none of its {} rows ends, so the row's role cannot be read; \
                         please report this with the stream name and the time",
                        stream_names[si], row_ends[stream_names[si].as_str()].len()))?;
                let mixture =
                    pool.mixture(ti, &weights[ti]).map_err(|e| format!("stream '{source}' (one_step) at t={t}: {e}"))?;
                let quantiles = mixture
                    .sample(&cell)
                    .and_then(|p| p.band())
                    .map_err(|e| format!("stream '{source}' (one_step) at t={t}: {e}"))?;
                let role = training_rows.role(&stream_names[si], position);
                // No per-row R̂ on the one-step horizon (gh#794). Its cell is a
                // pool over (posterior draws × filter particles), so the
                // sequence a chain contributes is not the posterior chain and an
                // ESS computed from its autocorrelation would be inflated by the
                // particles. Deferred rather than approximated: *both* channels
                // stay empty, so a reader cannot pick up the diluted one by
                // accident. Follow-up: gh#798.
                rows.push(BandRow {
                    time: t,
                    end: t,
                    predicted_from: from_stop[ti].clone(),
                    role,
                    stratum: stratum.clone(),
                    quantiles,
                    survival: mixture.survival(),
                    mean_conv: None,
                    pred_conv: None,
                });
                // One band per chain over that chain's own draws x particles
                // (`--by-chain`). This is the in-sample half of the question:
                // does each chain explain the observed record, as against the
                // free-forward rows' does each chain project the same future.
                // A chain not scheduled at this union time contributes nothing
                // and is skipped, the same way the pooled cell is.
                for &c in &chain_ids {
                    let cc = &pool.by_chain[&Some(c)].pooled[si][ti];
                    if cc.is_empty() {
                        continue;
                    }
                    let at = |e: String| format!("stream '{source}' (one_step) at t={t}, chain {}: {e}", ChainIndex(c));
                    // A chain all of whose draws have weight zero here has no
                    // band of its own.
                    let Some(mixture) = pool.chain_mixture(c, ti, &weights[ti]).map_err(at)? else { continue };
                    per_chain.entry(c).or_default().push(BandRow {
                        time: t,
                        end: t,
                        predicted_from: from_stop[ti].clone(),
                        role,
                        stratum: stratum.clone(),
                        quantiles: mixture.sample(cc).and_then(|p| p.band()).map_err(at)?,
                        survival: mixture.survival(),
                        mean_conv: None,
                        pred_conv: None,
                    });
                }
            }
        }
        streams.push(StreamBands {
            source: source.clone(),
            index_dims,
            rows,
            per_chain: per_chain.into_iter().collect(),
        });
    }

    let scored = match evaluation {
        Some(_) => one_step_scored(&obs_streams, &leaf_of_name, &stream_names, &obs_times, &from_stop, &records, training_rows)?,
        None => crate::fit::scoring::Scored::default(),
    };
    let keys: Vec<(String, String)> = match fit.draws().keys() {
        Some(k) => idx
            .iter()
            .map(|&i| match k.per_draw[i] {
                Some((c, d)) => (c.to_string(), d.to_string()),
                None => (String::new(), k.rows[i].to_string()),
            })
            .collect(),
        None => idx.iter().map(|i| (String::new(), i.to_string())).collect(),
    };
    let chains: Vec<ChainIndex> = chain_of_draw.iter().map(|c| ChainIndex(c.unwrap_or(0))).collect();
    let weights = crate::fit::draw_weights::WeightsRecord::of(
        policy,
        from_stop.iter().map(|f| (f.origin(), f.weights())),
        keys,
        &chains,
    );
    Ok(OneStepBands { streams, n_pooled, n_pooled_by_chain, filtered, scored, weights })
}

/// The refusal of an outcome row of `leaf` (of stream source `source`) that
/// ends at `after`, past the last row a one-step prediction predicts (ending
/// at `last`). A one-step prediction of a row conditions on every row before
/// it, and a score gives the filter no row to assimilate, so the prediction
/// of that row is not the stored prediction's to score.
fn held_out_one_step_refusal(
    leaf: &str,
    source: &str,
    last: Option<f64>,
    after: f64,
    run_end: f64,
    fixed_point: bool,
) -> String {
    use crate::quantile::fmt_time;
    let held = match last {
        Some(t) => format!("the outcome rows of '{leaf}' go on past the last row the prediction predicts one step ahead (ending at t = {}) to a row ending at t = {}", fmt_time(t), fmt_time(after)),
        None => format!("the outcome rows of '{leaf}' hold a row ending at t = {}, and the prediction predicts none of '{leaf}' one step ahead", fmt_time(after)),
    };
    // A row after the end of the run is predicted by no prediction, so no
    // file given to `predict` makes it scorable.
    if after > run_end + sim::time::TIME_TIE_EPS {
        return format!(
            "{held}, after the end of the run, t = {} (`simulate {{ to }}`), which no prediction reads. Extend \
             `simulate {{ to }}` past the row, or drop it from the outcome file.",
            fmt_time(run_end)
        );
    }
    match fixed_point {
        false => format!(
            "{held}. A one-step prediction of a row conditions on the rows before it, and a score assimilates no \
             row, so the prediction scored must hold the row: predict it first, `camdl predict RUN --condition \
             filter --data {source}=FILE`, and score that prediction."
        ),
        true => format!(
            "{held}, which lie past the rows the point was fitted to. One-step predictions past the training rows \
             need a stored fit, whose predictions take the rows after its training rows with `--data`; at a fixed \
             point, score the free-forward or forecast prediction of those rows."
        ),
    }
}

/// Every row the one-step pass predicted whose value is observed, as a scored
/// cell over the live particles of the draws the pool kept, and per stop the
/// joint log density of every stream observed there at each live particle.
/// Each draw has equal parameter weight in the row's predictive mixture
/// ([`crate::fit::mixture::Mixture`]), and its live particles are its states.
fn one_step_scored(
    obs_streams: &[crate::fit::runner::ObsStream],
    leaf_of_name: &std::collections::HashMap<&str, &ir::observation::ObservationModel>,
    stream_names: &[String],
    obs_times: &[f64],
    from_stop: &[PredictedFrom],
    records: &[Option<DrawRecord>],
    training_rows: &TrainingRows,
) -> Result<crate::fit::scoring::Scored, String> {
    use crate::fit::mixture::Mixture;
    use crate::fit::scoring::{CellKind, JointCell, JointKind, ScoredCell, Scored};
    let kept: Vec<&DrawRecord> = records.iter().flatten().collect();
    if kept.len() != records.len() {
        return Err("internal error: a draw of the one-step pass kept no record to score".into());
    }
    let mixture_at = |ti: usize| -> Result<Mixture, String> {
        let masks: Vec<&[bool]> = kept.iter().map(|r| r.dead[ti].as_slice()).collect();
        Mixture::new(&from_stop[ti].weights().sample_weights(kept.len())?, &masks)
    };
    let mut scored = Scored::default();
    let contribution = draw_contribution;
    // Per stop: the cells scored there, by index into `scored.cells`.
    let mut at_stop: Vec<Vec<usize>> = vec![Vec::new(); obs_times.len()];
    for (si, name) in stream_names.iter().enumerate() {
        let leaf = leaf_of_name[name.as_str()];
        let rows = &obs_streams.iter().find(|s| &s.name == name).expect("a filter stream is a bound stream").rows;
        let mut holes = 0usize;
        let mut fewer_rows = 0usize;
        for (position, row) in rows.iter().enumerate() {
            let end = row.measures.end();
            let Some(ti) = obs_times.iter().position(|t| (t - end).abs() <= crate::OBS_SNAP_EPS) else {
                return Err(format!("internal error: no stop of the one-step filter at the end of row {} of '{name}'", position + 1));
            };
            let (y, density) = match row.cell {
                Some(sim::inference::ObsCell::Scalar(v)) => (v, Density::Assimilated),
                Some(sim::inference::ObsCell::HeldOut(v)) => (v, Density::Evaluated),
                None => {
                    holes += 1;
                    continue;
                }
            };
            let mut samples = Vec::new();
            let mut log_liks = Vec::new();
            for r in &kept {
                let (ll, ys) = contribution(r, ti, Some((si, density)));
                log_liks.extend(ll);
                samples.extend(ys);
            }
            let mixture = mixture_at(ti)?;
            if mixture.survival().failed() {
                fewer_rows += 1;
            }
            at_stop[ti].push(scored.cells.len());
            scored.cells.push(ScoredCell {
                scenario: String::new(),
                sweep: Vec::new(),
                leaf: name.clone(),
                source: leaf.source.clone(),
                stratum: leaf.stratum.iter().map(|k| (k.dim.clone(), k.level.clone())).collect(),
                start: row.measures.start(),
                stop: end,
                kind: CellKind::DataRow { condition: Conditioning::Filter, predicted_from: from_stop[ti].clone() },
                role: training_rows.role(name, position),
                observed: y,
                samples,
                log_liks,
                mixture,
            });
        }
        if holes > 0 {
            scored.notes.push(format!("{holes} row(s) of '{name}' hold no observed value (NA) and are not scored by the one-step prediction"));
        }
        if fewer_rows > 0 {
            scored.notes.push(format!(
                "{fewer_rows} one_step row(s) of '{name}' had particles whose simulation step failed: their \
                 log_score is the density of the outcome and of no failure together, and their other rules are \
                 conditional on survival"
            ));
        }
    }
    for (ti, cells) in at_stop.iter().enumerate() {
        let Some(&first) = cells.first() else { continue };
        let role = scored.cells[first].role;
        if cells.iter().any(|&c| scored.cells[c].role != role) {
            scored.notes.push(format!(
                "no joint one-step log score at t = {}: the streams observed there have different roles",
                crate::quantile::fmt_time(obs_times[ti])
            ));
            continue;
        }
        let joint: Vec<f64> = kept.iter().flat_map(|r| contribution(r, ti, None).0).collect();
        scored.joints.push(JointCell {
            scenario: String::new(),
            sweep: Vec::new(),
            kind: JointKind::DataRow { predicted_from: from_stop[ti].clone() },
            start: cells.iter().map(|&c| scored.cells[c].start).fold(f64::INFINITY, f64::min),
            stop: obs_times[ti],
            role,
            streams: cells.iter().map(|&c| scored.cells[c].leaf.clone()).collect(),
            log_liks: joint,
            mixture: mixture_at(ti)?,
        });
    }
    Ok(scored)
}

/// What the one-step predictions at each stop `obs_times[ti]` of the filter
/// over `streams`, each a stream's name and its rows in file order, were
/// made from; the one-step engine builds its [`PredictedFrom`] here alone.
///
/// At each stop the filter records the predictive draws of every row ending
/// there before it assimilates any of them, so the rows of several streams
/// ending at one stop share one record. The origin is the latest observation
/// boundary before the stop, or the start of the run
/// ([`ObservationBoundaries::latest_before`] over every row of `streams`).
/// The conditioning rows are, per stream, the rows
/// ending before the stop, `NA` rows included: every row ending at an earlier
/// stop has been through the filter, and a row with value `NA` was a stop at
/// which nothing was assimilated. The conditioning end is the end of the
/// latest of them with a value. The draws' weights at stop `ti` are
/// `weights[ti]` ([`crate::fit::draw_weights::DrawRatios::per_stop`]).
fn one_step_predicted_from(
    streams: &[(&str, &[crate::fit::observed_rows::ObservedRow])],
    obs_times: &[f64],
    t_start: f64,
    weights: &[WeightsAt],
) -> Result<Vec<PredictedFrom>, String> {
    use sim::time::TIME_TIE_EPS;
    use crate::fit::training_partition::{row_digest, RowDigest, RowPrefix};
    let boundaries = ObservationBoundaries::new(t_start, streams.iter().flat_map(|(_, rows)| rows.iter()));
    // Per stream, the digest of each prefix length met, so a weekly stream's
    // prefix is hashed once across the daily stops that share it.
    let mut digests: Vec<BTreeMap<usize, RowDigest>> = vec![BTreeMap::new(); streams.len()];
    if weights.len() != obs_times.len() {
        return Err(format!("internal error: {} stops' weights for {} stops", weights.len(), obs_times.len()));
    }
    obs_times
        .iter()
        .zip(weights)
        .map(|(&t, weights)| {
            let mut conditioning = Vec::with_capacity(streams.len());
            let mut conditioning_end: Option<f64> = None;
            for (k, (name, rows)) in streams.iter().enumerate() {
                let n = rows.iter().take_while(|r| r.measures.end() < t - TIME_TIE_EPS).count();
                let digest = match digests[k].get(&n) {
                    Some(d) => *d,
                    None => {
                        let d = row_digest(&rows[..n])?;
                        digests[k].insert(n, d);
                        d
                    }
                };
                conditioning.push(RowPrefix { stream: name.to_string(), rows: n, digest });
                let valued = |r: &&crate::fit::observed_rows::ObservedRow| matches!(r.cell, Some(sim::inference::ObsCell::Scalar(_)));
                for r in rows[..n].iter().filter(valued) {
                    conditioning_end = Some(conditioning_end.map_or(r.measures.end(), |e| e.max(r.measures.end())));
                }
            }
            Ok(PredictedFrom::new(boundaries.latest_before(t).time(), conditioning, conditioning_end, weights.clone()))
        })
        .collect()
}

/// The observation model of `streams` with no value to assimilate in any row
/// ending at or after `from` ([`crate::fit::runner::ObsStream::withholding_from`]).
fn withholding_from(
    streams: &[crate::fit::runner::ObsStream],
    from: f64,
    compiled: &std::sync::Arc<sim::CompiledModel>,
) -> Result<sim::inference::MultiStreamObsModel, String> {
    let streams: Vec<crate::fit::runner::ObsStream> = streams.iter().map(|s| s.withholding_from(from)).collect();
    let specs = crate::fit::runner::stream_specs_from_obs_streams(&streams);
    let (bound, _report) = sim::inference::BoundObs::bind(compiled.model.simulation.t_start, specs)
        .map_err(|report| format!("observation data invalid:\n{}", report.render()))?;
    sim::inference::MultiStreamObsModel::new(bound, compiled.clone())
        .map_err(|e| format!("observation model construction failed: {e:?}"))
}

/// What the weights of the one-step pass over `streams`, stopping at
/// `obs_times`, are computed from: a stop updates them when a row with a
/// value the filter assimilates ends there after the training extent
/// `training_extent`. Draw `m` of `filters` came from chain
/// `chain_of_draw[m]`; a cloud with no chain column is one chain.
fn one_step_ratios(
    streams: &[crate::fit::runner::ObsStream],
    obs_times: &[f64],
    training_extent: f64,
    treatment: TreatmentKind,
    policy: crate::fit::prediction_request::ParameterUpdate,
    filters: Vec<crate::fit::draw_weights::DrawFilter>,
    chain_of_draw: &[Option<usize>],
) -> Result<crate::fit::draw_weights::DrawRatios, String> {
    let mut updates = vec![false; obs_times.len()];
    for row in streams.iter().flat_map(|s| s.rows.iter()) {
        let end = row.measures.end();
        if !matches!(row.cell, Some(sim::inference::ObsCell::Scalar(_)))
            || end <= training_extent + sim::time::TIME_TIE_EPS
        {
            continue;
        }
        let ti = obs_times
            .iter()
            .position(|t| (t - end).abs() <= crate::OBS_SNAP_EPS)
            .ok_or_else(|| format!("internal error: no stop of the one-step filter at a row ending at t = {end}"))?;
        updates[ti] = true;
    }
    let chains = chain_of_draw.iter().map(|c| ChainIndex(c.unwrap_or(0))).collect();
    crate::fit::draw_weights::DrawRatios::new(policy, treatment, obs_times.to_vec(), training_extent, updates, filters, chains)
}

/// Where a row's log density at each particle is recorded: the filter's
/// assimilating likelihood for a value it assimilated, its scoring
/// likelihood for a held-out value it only evaluated. Both evaluate the
/// row's likelihood at the same particle state.
#[derive(Clone, Copy)]
enum Density {
    Assimilated,
    Evaluated,
}

/// What one draw's one-step record contributes at stop `ti` to the row of
/// stream `si` (`Some`, with where its density is recorded) or to the joint
/// (`None`): the log density of the outcome at each live particle, and the
/// live particles' predictive samples. A particle the filter killed is no
/// state of the draw's predictive mixture, which is over its live particles
/// alone. The joint density at a particle is its log weight, the sum of the
/// assimilated values' densities, plus the density of every held-out value at
/// the stop.
fn draw_contribution(r: &DrawRecord, ti: usize, si: Option<(usize, Density)>) -> (Vec<f64>, Vec<f64>) {
    let dead = &r.dead[ti];
    let held = r.held_out.get(ti).map_or(&[][..], Vec::as_slice);
    let ll: Vec<f64> = match si {
        Some((si, Density::Assimilated)) => r.log_liks[ti][si].clone(),
        Some((si, Density::Evaluated)) => held[si].clone(),
        None => r.joint[ti]
            .iter()
            .enumerate()
            .map(|(p, &w)| w + held.iter().map(|s| s[p]).filter(|v| !v.is_nan()).sum::<f64>())
            .collect(),
    };
    let ll = ll.iter().zip(dead).filter(|(_, &x)| !x).map(|(&l, _)| l).collect();
    let samples = match si {
        Some((si, _)) => r.samples[ti][si].iter().zip(dead).filter(|(_, &x)| !x).map(|(&y, _)| y).collect(),
        None => Vec::new(),
    };
    (ll, samples)
}

/// Group the observed leaves into `(source, index_dims, rows)` for the observed
/// artifact, mirroring the predictive grouping.
fn observed_by_stream(
    leaves: &[LeafObs],
    schema: Option<&ObsSchema>,
) -> Vec<(String, Vec<String>, Vec<ObservedRow>)> {
    let mut order: Vec<String> = Vec::new();
    let mut by_source: IndexMap<String, Vec<ObservedRow>> = IndexMap::new();
    let mut dims_of: IndexMap<String, Vec<String>> = IndexMap::new();
    for leaf in leaves {
        let leaf_dims: Vec<String> = leaf.stratum.iter().map(|(d, _)| d.clone()).collect();
        let entry = by_source.entry(leaf.source.clone()).or_insert_with(|| {
            order.push(leaf.source.clone());
            dims_of.insert(leaf.source.clone(), index_dims_for(schema, &leaf.source, &leaf_dims));
            Vec::new()
        });
        // A target row's value is not the prediction's to show.
        for (ti, &time) in leaf.times.iter().enumerate().take(leaf.n_conditioning) {
            entry.push(ObservedRow {
                time,
                stratum: leaf.stratum.clone(),
                value: leaf.observed[ti],
            });
        }
    }
    order
        .into_iter()
        .map(|s| {
            let dims = dims_of.get(&s).cloned().unwrap_or_default();
            let rows = by_source.get(&s).cloned().unwrap_or_default();
            (s, dims, rows)
        })
        .collect()
}

/// How a refusal names the leaf it is about: the leaf's own label, which after
/// the `[stages]` → `[method]` split is the method's name. Falls back to the
/// typed method, then to a neutral word, so a directory passed with no
/// `run.json` produces "the posterior method leaf" rather than "the '' …".
fn leaf_name(leaf: &str, method: Option<FitAlgorithm>) -> String {
    if !leaf.is_empty() {
        return leaf.to_string();
    }
    method.map(|m| m.as_str()).unwrap_or("posterior").to_string()
}

/// The actionable refusal for an explicit `--condition filter` on a fit whose
/// backend cannot drive a particle filter. ODE's one-step predictive is
/// identical to free-forward (deterministic given θ), so the redirect points the
/// user there rather than emit a relabelled-identical band.
pub(crate) fn one_step_refusal(why: NotFilterable, method: Option<FitAlgorithm>, leaf: &str) -> String {
    // A leaf's label IS its method's name, so naming both would read
    // `'pgas' (pgas)`. Name it once, falling back to the typed method when a
    // directory was passed whose `run.json` did not say.
    let leaf = leaf_name(leaf, method);
    match why {
        NotFilterable::Deterministic => format!(
            "the '{leaf}' method leaf ran on the ODE backend, which is deterministic \
             given the parameters — its one-step-ahead predictive p(y_t | y_{{1:t-1}}) \
             reduces to the observation model at the deterministic state, identical to \
             the free-forward band. There is no separate one-step object to emit.\n  \
             Use the free-forward horizon instead:\n    \
             camdl predict <run> --condition none"
        ),
        NotFilterable::NotAnInferenceBackend => format!(
            "the '{leaf}' method leaf ran on the Gillespie backend, which is not an \
             inference backend — a fit never produces Gillespie posterior draws, so a \
             one-step-ahead predictive is not defined. This should not occur; please \
             report it."
        ),
    }
}

/// The refusal of `--condition filter` from a fixed point on a backend that runs
/// no particle filter, for the reason [`one_step_refusal`] gives a fit.
pub(crate) fn fixed_point_one_step_refusal(why: NotFilterable) -> String {
    match why {
        NotFilterable::Deterministic => "the ODE backend is deterministic given the parameters, so its \
             one-step-ahead predictive p(y_t | y_{1:t-1}) reduces to the observation model at the \
             deterministic state, identical to the free-forward band. There is no separate one-step \
             object to emit; use --condition none."
            .to_string(),
        NotFilterable::NotAnInferenceBackend => "the Gillespie backend runs no particle filter, so a \
             one-step-ahead predictive is not computed on it; use --backend chain-binomial, or \
             --condition none."
            .to_string(),
    }
}

/// The actionable refusal when a fit reaches `predict` with no posterior band to
/// draw. Two genuinely different causes, told apart by the leaf's method
/// (gh#343): a Bayesian sampler (PGAS / PMMH / MH) that simply has not written
/// its `draws.tsv` yet — incomplete or still running — versus a real optimizer
/// (IF2 / NLopt) that returns a single point and never has a band. Framing a
/// sampler as an "optimizer fit" misdirected the user of the *default* Bayesian
/// method to the plug-in workflow, discarding the posterior it does have.
fn plugin_refusal(method: Option<FitAlgorithm>, leaf: &str, handle: &str) -> String {
    let leaf = leaf_name(leaf, method);
    if let Some(m) = method.filter(|m| m.is_posterior_sampler()) {
        return format!(
            "the '{leaf}' method leaf is a Bayesian posterior sampler, but it has not \
             written its posterior draws (draws.tsv) — that file is written when the \
             method finishes, so the fit is likely incomplete or still running.\n  \
             Let the fit finish (or re-run it); a completed {m} leaf has a full \
             posterior cloud, and `camdl predict` will draw the band with no \
             extra flags."
        );
    }
    if let Some(m) = method.filter(|m| m.is_optimizer()) {
        return format!(
            "the '{leaf}' method leaf is an optimizer fit ({m}) — it returns a single \
             best-fit parameter set, not a distribution, so there is no posterior band \
             to draw.\n  \
             Write its estimate as a parameters file, and give that file to a command \
             that takes --params:\n    \
             camdl fit summary {handle} --params-only > params.toml\n    \
             camdl simulate <model> --params params.toml --obs-only-dir out/\n    \
             camdl predict <model> --params params.toml --data <stream>=<file>   \
             (bands at that point, treatment plug_in)"
        );
    }
    // Neither a posterior sampler nor an optimizer (a likelihood-eval method
    // such as pfilter, or an unrecognized one): this kind yields no posterior
    // distribution, so there is nothing to band — but it is NOT an optimizer fit.
    format!(
        "the '{leaf}' method leaf produced no posterior draws and is not a posterior \
         sampler, so there is no band to draw for it."
    )
}

#[cfg(test)]
pub(crate) mod reweighting_harness;

#[cfg(test)]
mod tests {
    /// A run id and engine for the pinned keys, so they do not move with the
    /// build's version.
    const RUN: &str = "1fde5903ef4cf3f8ce25eb0661a8c042e9b6baaaa126997b2ab721793e515481";
    const OTHER_RUN: &str = "2fde5903ef4cf3f8ce25eb0661a8c042e9b6baaaa126997b2ab721793e515481";
    const ENGINE: &str = "0.0.0+test";
    const DEFAULTS_KEY: &str = "2e7ad624406d6544d2da27580ae2e7d6";
    const FREE_FORWARD_KEY: &str = "5da9159dfc9f5d9bcebe19767ba5701c";
    const SCENARIOS_AB_KEY: &str = "2fb5f5cf7ca5cf70361eb82a197172fb";
    const STREAM_ONSET_KEY: &str = "22d6ff12217cfd8a4df0e633f3620f9e";

    /// The particle count a prediction's filters default to: the fit file's
    /// `[predict] particles`, else a PMMH fit's filter count or an IF2 fit's
    /// final likelihood re-score count, else 500 (PGAS, MH, a fixed point).
    /// `--particles` overrides each, and is recorded as the default's source
    /// when it equals the default.
    #[test]
    fn a_predictions_particle_count_is_the_flag_the_fit_config_the_fits_filter_or_500() {
        use super::{FitParticles, ParticleSource as S, PredictParticles};
        let cfg = |method: &str, predict: &str| {
            crate::fit::config_v2::FitConfig::from_toml_str(&format!(
                "[model]\ncamdl = \"m.camdl\"\n[data.observations]\ncases = \"c.tsv\"\n\
                 [estimate]\nbeta = {{ bounds = [0.01, 2.0] }}\n[fixed]\nN0 = 1000\n\
                 [method]\nbackend = \"chain_binomial\"\nchains = 2\n{method}\n{predict}"
            ))
            .unwrap()
        };
        let if2 = "algorithm = \"if2\"\nparticles = 100\niterations = 5\ncooling = 0.7";
        let pmmh = "algorithm = \"pmmh\"\nparticles = 70\niterations = 5";
        let pgas = "algorithm = \"pgas\"\nparticles = 20\nsweeps = 5";
        let of = |m: &str, p: &str| FitParticles::of(&cfg(m, p));
        assert_eq!(of(if2, ""), FitParticles { n: 4000, source: S::FitFilter }, "IF2's re-score, not its 100");
        assert_eq!(
            of(&format!("{if2}\n[method.loglik_eval]\nn_particles = 3000"), ""),
            FitParticles { n: 3000, source: S::FitFilter }
        );
        assert_eq!(of(pmmh, ""), FitParticles { n: 70, source: S::FitFilter });
        assert_eq!(of(pgas, ""), FitParticles { n: 500, source: S::Default }, "PGAS's 20 is not a filtering count");
        for m in [if2, pmmh, pgas] {
            assert_eq!(of(m, "[predict]\nparticles = 2000"), FitParticles { n: 2000, source: S::FitConfig });
        }
        let fit = of(pgas, "[predict]\nparticles = 2000");
        assert_eq!(PredictParticles::resolve(None, fit).unwrap(), PredictParticles { n: 2000, source: S::FitConfig });
        assert_eq!(PredictParticles::resolve(Some(30), fit).unwrap(), PredictParticles { n: 30, source: S::Flag });
        assert_eq!(PredictParticles::resolve(Some(2000), fit).unwrap(), PredictParticles { n: 2000, source: S::FitConfig });
        assert!(PredictParticles::resolve(Some(0), fit).is_err());
        assert_eq!(
            PredictParticles::resolve(None, FitParticles::DEFAULT).unwrap(),
            PredictParticles { n: 500, source: S::Default }
        );
    }

    /// A prediction from a stored fit stores in, and records through, the
    /// store the fit was opened in, so the command reads the invocation
    /// records once.
    #[test]
    fn a_prediction_uses_the_store_its_fit_was_opened_in() {
        let (tmp, _) = crate::camdl_store::model_source::store_of_four();
        let store = crate::camdl_store::open_existing(&tmp.path().join("st")).expect("the store");
        let fit = crate::fit_store::open_fit(&store, "@a").unwrap();
        let source = super::PredictSource::Posterior(std::sync::Arc::new(fit));
        assert!(source.store().unwrap().same_opening(&store));
        assert!(source.store().unwrap().same_opening(&source.store().unwrap()));
        assert_eq!(store.directory_reads(), 1, "opening the fit read the records once");
    }

    /// One draw's record of one stream over two stops: three particles, the
    /// second killed by the filter at stop 0 (joint weight −∞, its
    /// per-stream term read off its dead state).
    fn record() -> super::DrawRecord {
        super::DrawRecord {
            samples: vec![vec![vec![3.0, 100.0, 4.0]], vec![vec![5.0, 6.0, 7.0]]],
            log_liks: vec![vec![vec![-1.0, -0.5, -2.0]], vec![vec![-1.5, -1.5, -1.5]]],
            joint: vec![vec![-1.0, f64::NEG_INFINITY, -2.0], vec![-1.5, -1.5, -1.5]],
            dead: vec![vec![false, true, false], vec![false; 3]],
            held_out: vec![Vec::new(), Vec::new()],
        }
    }

    /// One stream's rows, each a period `[end − span, end)` with value
    /// `values[k]` (`None` for `NA`).
    fn rows_ending(ends: &[f64], span: f64, values: &[Option<f64>]) -> Vec<crate::fit::observed_rows::ObservedRow> {
        ends.iter()
            .zip(values)
            .enumerate()
            .map(|(position, (&end, &value))| crate::fit::observed_rows::ObservedRow {
                position,
                label: end,
                measures: crate::fit::observed_rows::Measures::Period(sim::inference::Period::new(end - span, end).unwrap()),
                temporal: vec![crate::caltime_load::TemporalCell::Number(end)],
                cell: value.map(sim::inference::ObsCell::Scalar),
                aux: Vec::new(),
                design: Vec::new(),
            })
            .collect()
    }

    /// The four rows of the origin example table of the prediction-requests
    /// proposal: the run starts at the start of Sunday 5 January (t = 0),
    /// weekly rows end on Saturdays (11 January at t = 7, 1, 8 and 15
    /// February at t = 28, 35 and 42) and daily rows at the end of each day
    /// (14 February at t = 41). The one-step stops are the row ends.
    #[test]
    fn the_one_step_origins_of_the_example_table() {
        let weeks: Vec<f64> = (1..=6).map(|w| 7.0 * f64::from(w)).collect();
        let days: Vec<f64> = (1..=42).map(f64::from).collect();
        let at = |from: &[PredictedFrom], times: &[f64], t: f64| from[times.iter().position(|&s| s == t).unwrap()].clone();

        let weekly = rows_ending(&weeks, 7.0, &[Some(3.0); 6]);
        let from = one_step_predicted_from(&[("weekly", &weekly)], &weeks, 0.0, &vec![WeightsAt::Equal; weeks.len()]).unwrap();
        let feb15 = at(&from, &weeks, 42.0);
        assert_eq!((feb15.origin(), feb15.conditioning_end(), feb15.lead(42.0)), (35.0, Some(35.0), 7.0), "weekly only");
        assert_eq!(feb15.conditioning()[0].rows, 5, "the five weeks before 15 February");
        let jan11 = at(&from, &weeks, 7.0);
        assert_eq!((jan11.origin(), jan11.conditioning_end(), jan11.lead(7.0)), (0.0, None, 7.0), "the first row");
        assert_eq!(jan11.conditioning()[0].rows, 0);

        let daily = rows_ending(&days, 1.0, &[Some(1.0); 42]);
        let both = one_step_predicted_from(&[("daily", &daily), ("weekly", &weekly)], &days, 0.0, &vec![WeightsAt::Equal; days.len()]).unwrap();
        let feb15 = at(&both, &days, 42.0);
        assert_eq!((feb15.origin(), feb15.conditioning_end(), feb15.lead(42.0)), (41.0, Some(41.0), 1.0), "daily and weekly");
        let rows: Vec<(&str, usize)> = feb15.conditioning().iter().map(|p| (p.stream.as_str(), p.rows)).collect();
        assert_eq!(rows, [("daily", 41), ("weekly", 5)], "both streams' rows before 15 February, sorted by stream");

        let mut with_na = vec![Some(3.0); 6];
        with_na[4] = None;
        let weekly_na = rows_ending(&weeks, 7.0, &with_na);
        let from = one_step_predicted_from(&[("weekly", &weekly_na)], &weeks, 0.0, &vec![WeightsAt::Equal; weeks.len()]).unwrap();
        let feb15 = at(&from, &weeks, 42.0);
        assert_eq!(
            (feb15.origin(), feb15.conditioning_end(), feb15.lead(42.0)),
            (35.0, Some(28.0), 7.0),
            "the NA row of 8 February moves the conditioning end and not the origin"
        );
        assert_eq!(feb15.conditioning()[0].rows, 5, "an NA row is a conditioning row");
        let digest = crate::fit::training_partition::row_digest(&weekly_na[..5]).unwrap();
        assert_eq!(feb15.conditioning()[0].digest, digest);
        assert_eq!(*feb15.weights(), WeightsAt::Equal);
    }

    /// A stop at which a declared period only starts is no observation
    /// boundary: a weekly stream whose first period opens at t = 3 makes the
    /// filter stop there, and the daily row ending at t = 5 is still
    /// predicted from the daily row ending at t = 4, and the weekly row ending
    /// at t = 10 from the daily row ending at t = 9. With the daily stream
    /// starting later, the first weekly row is predicted from the start of
    /// the run.
    #[test]
    fn a_period_start_is_no_one_step_origin() {
        let weekly = rows_ending(&[10.0], 7.0, &[Some(3.0)]);
        let daily = rows_ending(&[4.0, 5.0, 9.0], 1.0, &[Some(1.0); 3]);
        let stops = [3.0, 4.0, 5.0, 9.0, 10.0];
        let from = one_step_predicted_from(&[("daily", &daily), ("weekly", &weekly)], &stops, 0.0, &vec![WeightsAt::Point; stops.len()]).unwrap();
        let origins: Vec<f64> = from.iter().map(PredictedFrom::origin).collect();
        assert_eq!(origins, [0.0, 0.0, 4.0, 5.0, 9.0], "the period start at 3 is the origin of nothing");
        let alone = one_step_predicted_from(&[("weekly", &weekly)], &[3.0, 10.0], 0.0, &vec![WeightsAt::Point; [3.0, 10.0].len()]).unwrap();
        assert_eq!(alone[1].origin(), 0.0);
        assert_eq!(*alone[1].weights(), WeightsAt::Point);
        let tied = one_step_predicted_from(&[("daily", &daily)], &[5.0 + 1e-12], 0.0, &vec![WeightsAt::Point; [5.0 + 1e-12].len()]).unwrap();
        assert_eq!(tied[0].origin(), 4.0, "a row ending within the tie tolerance ends at the stop");
    }

    /// A particle the filter killed is no state of the draw's predictive
    /// mixture: it contributes neither a density nor a sample, in its stream
    /// or in the joint, so with one stream the stream's log score is the
    /// joint one. The draw's mixture is over its two live particles.
    #[test]
    fn a_dead_particle_is_left_out_of_its_draws_mixture() {
        let r = record();
        let (stream, samples) = super::draw_contribution(&r, 0, Some((0, super::Density::Assimilated)));
        let (joint, _) = super::draw_contribution(&r, 0, None);
        assert_eq!(stream, vec![-1.0, -2.0]);
        assert_eq!(stream, joint);
        assert_eq!(samples, vec![3.0, 4.0]);
        let (all_live, _) = super::draw_contribution(&r, 1, Some((0, super::Density::Assimilated)));
        assert_eq!(all_live, vec![-1.5, -1.5, -1.5]);
    }

    /// gh#896: a predict's address key is pinned. It names stored outputs, so a
    /// change to it — a reordered or renamed field of `PredictOptions`, a new
    /// default — orphans every keyed predict and must be a deliberate edit of
    /// these values, not a side effect.
    #[test]
    fn the_predict_address_key_is_pinned() {
        let key = |o: &PredictOptions| o.address_key_by(RUN, ENGINE);
        assert_eq!(key(&PredictOptions::defaults()), DEFAULTS_KEY);
        assert_eq!(key(&PredictOptions::free_forward(None)), FREE_FORWARD_KEY);
        assert_eq!(FREE_FORWARD_KEY.len(), PREDICT_KEY_HEX, "128 bits of hex");
        let scen = |names: &[&str]| PredictOptions {
            scenarios: names.iter().map(|n| n.to_string()).collect(),
            ..PredictOptions::defaults()
        }
        .normalised();
        assert_eq!(key(&scen(&["b", "a"])), key(&scen(&["a", "b"])),
            "the scenario set, not its spelling order, keys the address");
        assert_eq!(key(&scen(&["b", "a"])), SCENARIOS_AB_KEY);
        let streams = |names: &[&str]| PredictOptions {
            stream: names.iter().map(|n| n.to_string()).collect(),
            ..PredictOptions::defaults()
        }
        .normalised();
        assert!(serde_json::to_string(&streams(&["onset"])).unwrap().contains(r#""stream":"onset""#));
        assert!(serde_json::to_string(&streams(&[])).unwrap().contains(r#""stream":null"#));
        assert_eq!(key(&streams(&["onset"])), STREAM_ONSET_KEY);
        assert_eq!(key(&streams(&["b", "a"])), key(&streams(&["a", "b", "a"])),
            "the stream set, not its spelling, keys the address");
    }

    /// Every input that changes the output moves the key: the run, the engine,
    /// and each option `PredictOptions` carries for it — among them the chain
    /// selection and `--allow-forcing-extrapolation`.
    #[test]
    fn every_output_changing_input_moves_the_predict_address_key() {
        let base = PredictOptions::free_forward(None);
        let k = base.address_key_by(RUN, ENGINE);
        assert_ne!(base.address_key_by(OTHER_RUN, ENGINE), k, "the run");
        assert_ne!(base.address_key_by(RUN, "0.0.1+test"), k, "the engine");
        use crate::fit::prediction_request::{ParameterUpdate, PredictionRequest, ResolvedPredict};
        let requests = |r: PredictionRequest| ResolvedPredict::new(vec![r]).unwrap();
        let varied = [
            ("requests", PredictOptions { requests: requests(PredictionRequest::one_step()), ..base.clone() }),
            ("requests", PredictOptions { requests: ResolvedPredict::default_filtered(), ..base.clone() }),
            ("reach", PredictOptions { requests: requests(PredictionRequest::forecast_from(crate::fit::prediction_request::OriginSpec::TrainingEnd, 14.0)), ..base.clone() }),
            ("parameter_update", PredictOptions {
                requests: requests(PredictionRequest::free_forward().with_parameters(ParameterUpdate::Fixed)),
                ..base.clone()
            }),
            ("n_draws", PredictOptions { n_draws: 7, ..base.clone() }),
            ("seed", PredictOptions { seed: 2, ..base.clone() }),
            ("stream", PredictOptions { stream: vec!["a".into()], ..base.clone() }),
            ("scenarios", PredictOptions { scenarios: vec!["a".into()], ..base.clone() }),
            ("enable", PredictOptions { enable: vec!["a".into()], ..base.clone() }),
            ("disable", PredictOptions { disable: vec!["a".into()], ..base.clone() }),
            ("sweep", PredictOptions { sweep: vec![("q".into(), vec![1.0])], ..base.clone() }),
            ("by_chain", PredictOptions { by_chain: true, ..base.clone() }),
            ("excluded_chains", PredictOptions { excluded_chains: Some(vec![1]), ..base.clone() }),
            ("allow_forcing_extrapolation",
             PredictOptions { allow_forcing_extrapolation: true, ..base.clone() }),
            ("forecast", PredictOptions {
                forecast: Some(ForecastKey { targets: "cd".repeat(32), design: BTreeMap::new(), covariates: BTreeMap::new() }),
                ..base.clone()
            }),
            ("supplied_rows", PredictOptions { supplied_rows: Some("ab".repeat(32)), ..base.clone() }),
        ];
        assert_ne!(
            PredictOptions { supplied_rows: Some("ab".repeat(32)), ..base.clone() }.address_key_by(RUN, ENGINE),
            PredictOptions { supplied_rows: Some("ac".repeat(32)), ..base.clone() }.address_key_by(RUN, ENGINE),
            "two sets of supplied rows key two addresses"
        );
        assert!(
            !serde_json::to_string(&PredictOptions { supplied_rows: Some("ab".repeat(32)), ..base.clone() })
                .unwrap()
                .contains("supplied_rows"),
            "the supplied rows' digest is left out of the options' encoding, the identity's `settings`"
        );
        use crate::args::types::{Availability, CovariateStatement};
        let forecast_with = |design: &[(&str, Availability)], targets: &str, covariates: &[(&str, CovariateStatement)]| {
            PredictOptions {
                forecast: Some(ForecastKey {
                    targets: targets.to_string(),
                    design: design.iter().map(|(s, a)| (s.to_string(), *a)).collect(),
                    covariates: covariates.iter().map(|(f, s)| (f.to_string(), *s)).collect(),
                }),
                ..base.clone()
            }
            .address_key_by(RUN, ENGINE)
        };
        let forecast = |design: &[(&str, Availability)], targets: &str| forecast_with(design, targets, &[]);
        // prospective_and_realised_designs_key_two_forecasts
        let designs = [
            forecast(&[], "ab"),
            forecast(&[("survey", Availability::Prospective)], "ab"),
            forecast(&[("survey", Availability::Realised)], "ab"),
            forecast(&[("survey2", Availability::Prospective)], "ab"),
        ];
        let distinct: std::collections::BTreeSet<&String> = designs.iter().collect();
        assert_eq!(distinct.len(), designs.len(), "each design provenance, and the source it is for, keys the address");
        assert_ne!(forecast(&[], "ab"), forecast(&[], "ac"), "and the target set");
        {
            let keys = [
                forecast(&[], "ab"),
                forecast_with(&[], "ab", &[("pop", CovariateStatement::Known(Availability::Prospective))]),
                forecast_with(&[], "ab", &[("pop", CovariateStatement::Known(Availability::Realised))]),
                forecast_with(&[], "ab", &[("pop", CovariateStatement::Hold)]),
                forecast_with(&[], "ab", &[("births", CovariateStatement::Hold)]),
            ];
            let distinct: std::collections::BTreeSet<&String> = keys.iter().collect();
            assert_eq!(distinct.len(), keys.len(), "each statement, and the forcing it is for, keys the address");
            // A forecast that reads no design and no table forcing after its
            // origin states nothing, and its key's encoding has no field for
            // either.
            let none = ForecastKey { targets: "ab".into(), design: BTreeMap::new(), covariates: BTreeMap::new() };
            assert_eq!(serde_json::to_string(&none).unwrap(), r#"{"targets":"ab"}"#);
            let stated = ForecastKey {
                targets: "ab".into(),
                design: BTreeMap::from([("survey".to_string(), Availability::Realised)]),
                covariates: BTreeMap::from([("pop".to_string(), CovariateStatement::Hold)]),
            };
            assert_eq!(
                serde_json::to_string(&stated).unwrap(),
                r#"{"targets":"ab","design":{"survey":"realised"},"covariates":{"pop":"hold"}}"#
            );
        }
        for (what, o) in &varied {
            assert_ne!(o.address_key_by(RUN, ENGINE), k, "{what} must move the key");
        }
        assert_ne!(
            PredictOptions { excluded_chains: Some(vec![1]), ..base.clone() }.address_key_by(RUN, ENGINE),
            PredictOptions { excluded_chains: Some(vec![0]), ..base.clone() }.address_key_by(RUN, ENGINE),
            "two selections are two keys");
    }

    use super::*;

    /// `camdl predict` reads the observed series of every leaf a fit binds. Under
    /// the one-file shorthand on a model whose `cases[p in patch]` block
    /// expands to `cases_urban`/`cases_rural` (both of source `cases`), it
    /// looked each leaf's file up by source in a map keyed by leaf, found
    /// nothing, and skipped both leaves as unbound: the predictive was drawn
    /// with no observed series beside it, and nothing said so.
    #[test]
    fn observed_leaves_are_read_under_the_shorthand_on_an_indexed_block() {
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("cases_long.tsv");
        std::fs::write(&data, "time\tpatch\tcases\n7\turban\t12\n7\trural\t3\n\
                               14\turban\t18\n14\trural\t6\n").unwrap();
        let path = format!("{}/../../../ocaml/golden/sir_two_patch_long_obs.ir.json",
            env!("CARGO_MANIFEST_DIR"));
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut model: ir::Model = serde_json::from_value(v["model"].clone()).unwrap();
        for p in &mut model.parameters {
            p.value = p.value.with_value(0.1);
        }
        let compiled = sim::CompiledModel::new(model.clone()).unwrap();
        let config = crate::fit::config_v2::FitConfig::from_toml_str(&format!(
            "[model]\ncamdl = \"m.ir.json\"\n[data]\nfile = \"{}\"\n\
             [estimate]\nbeta = {{ bounds = [0.01, 0.5] }}\n[fixed]\nrho = 0.5\n\
             [method]\nalgorithm = \"if2\"\nbackend = \"chain_binomial\"\n\
             chains = 1\nparticles = 10\niterations = 1\ncooling = 0.7\n",
            data.display())).unwrap().problem;
        // The selection the verb builds: both leaves must count as bound.
        let bindings = crate::fit::stream_bindings::StreamBindings::resolve(
            &model, config.data_spec().unwrap()).unwrap();
        let bound = bindings.training_by_source();
        let streams = select_streams(
            &model.observations, |o| bound.contains_key(&o.source), &[]).unwrap();
        assert!(streams.skipped.is_empty(), "{:?}", streams.skipped);
        let time_opts = crate::caltime_load::TimeOpts {
            origin: model.origin.as_deref(),
            time_unit: &model.time_unit,
            dt: 1.0,
            t_start: model.simulation.t_start,
            format: crate::caltime_load::TimeFormat::Auto,
        };
        let rows: BTreeMap<String, (Vec<crate::fit::observed_rows::ObservedRow>, usize)> =
            crate::fit::runner::resolve_and_load_obs_streams(&model, &compiled, bound, &time_opts)
                .unwrap()
                .into_iter()
                .map(|s| {
                    let n = s.rows.len();
                    (s.name, (s.rows, n))
                })
                .collect();
        let leaves = load_leaf_obs(&model, &compiled, &config, 1.0, &streams, &rows).unwrap();
        let read: Vec<(String, Vec<f64>)> = leaves.iter()
            .map(|l| (l.stratum[0].1.clone(), l.times.clone())).collect();
        assert_eq!(read, vec![("urban".to_string(), vec![7.0, 14.0]),
                              ("rural".to_string(), vec![7.0, 14.0])],
            "both leaves' observed series are read");
    }

    use crate::fit::row_convergence::ChainOfDraw;

    #[test]
    fn read_convergence_finds_mh_summary_for_mh_method() {
        // An mh(-ODE) method writes `mh_summary.json` (NOT `pmmh_summary.json`),
        // so read_convergence must resolve it via the algorithm's own name. On
        // the pre-fix code — which searched only pgas/pmmh — this returned
        // NotAssessed, silently dropping the mh method's convergence.
        let dir = std::env::temp_dir().join("camdl_read_convergence_mh_summary_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("mh_summary.json"),
            r#"{"schema": "camdl.fit-summary/v2", "rhat": {"beta": 1.03}, "ess": {"beta": 250.0}}"#,
        )
        .unwrap();

        match read_convergence(&crate::out::Out::new(true), &dir, Some(FitAlgorithm::Mh)) {
            ConvergenceStatus::Reported { rhat_max, ess_min } => {
                assert!((rhat_max - 1.03).abs() < 1e-9, "rhat_max from mh_summary.json");
                assert!((ess_min - 250.0).abs() < 1e-9, "ess_min from mh_summary.json");
            }
            _ => panic!("mh method must resolve its own mh_summary.json, not NotAssessed"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// gh#691 / gh#687. A predictive band's `ess_min` must not be a minimum
    /// over the parameters that happened to report one. A parameter with no
    /// bulk ESS serializes as JSON `null` and drops out of the map, so a `min`
    /// that skips it is a minimum over the REPORTING SUBSET, and it RISES as
    /// the fit gets worse: the
    /// badly-mixing parameters leave the map and the well-mixing survivors set
    /// the value. Measured on the summary headline as a 13x inversion between
    /// two runs of one model differing only in particle count (gh#687); this is
    /// the same reduce, on the band label.
    /// A method whose R̂ was REFUSED must not have its predictive band labelled
    /// with a reported convergence status. The refusals live in the summary's
    /// `rhat_not_reported`, and reading only the numeric maps dropped them —
    /// silently promoting "we could not assess this parameter" to "assessed,
    /// and here is the max over the ones that were".
    /// Proposal 2026-09-08 §3.4: a band drawn from a fit whose chains all
    /// began at one point carries no convergence stamp — the same demotion
    /// `fit summary` applies, so the two cannot disagree about one fit.
    #[test]
    fn read_convergence_is_not_assessed_for_a_point_start() {
        let dir = std::env::temp_dir().join("camdl_read_convergence_point_start_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("pgas_summary.json"),
            r#"{"schema": "camdl.fit-summary/v2", "rhat": {"beta": 1.001}, "ess": {"beta": 900.0}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("fit_state.toml"),
            "schema = \"camdl.fit-state/2\"\nmethod = \"pgas\"\nseed = 1\ntimestamp = \"2026-01-01T00:00:00Z\"\n\
             best_loglik = -10.0\ninitial_loglik = -20.0\nbest_chain = 1\nn_chains = 4\n\
             chain_init_source = \"from_mle @mle\"\nchain_starts_kind = \"point\"\n\n\
             [start_values]\n\n[rw_sd]\n",
        )
        .unwrap();
        assert!(matches!(
            read_convergence(&crate::out::Out::new(true), &dir, Some(FitAlgorithm::Pgas)),
            ConvergenceStatus::NotAssessed
        ), "chains that began together agree by construction; the band must not be stamped");
        // The spread counterpart of the same leaf reports its R̂.
        let state = std::fs::read_to_string(dir.join("fit_state.toml")).unwrap()
            .replace("chain_starts_kind = \"point\"", "chain_starts_kind = \"spread\"");
        std::fs::write(dir.join("fit_state.toml"), state).unwrap();
        assert!(matches!(
            read_convergence(&crate::out::Out::new(true), &dir, Some(FitAlgorithm::Pgas)),
            ConvergenceStatus::Reported { .. }
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_convergence_is_not_reported_when_the_summary_carries_a_refusal() {
        let dir = std::env::temp_dir().join("camdl_read_convergence_refusal_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // `tau` never moved — a sampler pathology, not a missing number.
        std::fs::write(
            dir.join("pgas_summary.json"),
            r#"{"schema": "camdl.fit-summary/v2", "rhat": {"a2": 1.01},
                "ess":  {"a2": 145.0},
                "rhat_not_reported": {"tau": "constant_draws"}}"#,
        )
        .unwrap();
        if let ConvergenceStatus::Reported { rhat_max, .. } =
            read_convergence(&crate::out::Out::new(true), &dir, Some(FitAlgorithm::Pgas))
        {
            panic!(
                "a fit with a refused parameter must not report a band off the \
                 parameters that survived; got max R̂ = {rhat_max}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_convergence_withholds_ess_min_when_a_param_reports_none() {
        let dir = std::env::temp_dir().join("camdl_read_convergence_partial_ess_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // `tau` is assessed across chains (finite R̂) and carries no ESS.
        // `a2` mixed and carries 145.
        std::fs::write(
            dir.join("pgas_summary.json"),
            r#"{"schema": "camdl.fit-summary/v2", "rhat": {"a2": 1.01, "tau": 2.639},
                "ess":  {"a2": 145.0, "tau": null}}"#,
        )
        .unwrap();
        match read_convergence(&crate::out::Out::new(true), &dir, Some(FitAlgorithm::Pgas)) {
            ConvergenceStatus::Reported { rhat_max, ess_min } => {
                assert!((rhat_max - 2.639).abs() < 1e-9,
                    "the worst R̂ is still reported: {rhat_max}");
                assert!(!ess_min.is_finite(),
                    "ess_min must be withheld while `tau` reports none — 145 is \
                     the minimum over the converged subset, not over the fit: \
                     got {ess_min}");
            }
            other => panic!("R̂ is assessable here, so the band is Reported: {other:?}"),
        }
        // Control: with every assessed parameter reporting, the minimum is real.
        std::fs::write(
            dir.join("pgas_summary.json"),
            r#"{"schema": "camdl.fit-summary/v2", "rhat": {"a2": 1.01, "tau": 2.639},
                "ess":  {"a2": 145.0, "tau": 9.0}}"#,
        )
        .unwrap();
        match read_convergence(&crate::out::Out::new(true), &dir, Some(FitAlgorithm::Pgas)) {
            ConvergenceStatus::Reported { ess_min, .. } => assert!((ess_min - 9.0).abs() < 1e-9,
                "a complete map reports the slowest parameter: {ess_min}"),
            other => panic!("expected Reported, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_convergence_clean_break_no_pmmh_fallback() {
        // Clean break: a pre-rename mh fit (only `pmmh_summary.json` on disk) is
        // NOT silently read under the old name — it is NotAssessed, so the fit
        // must be re-run. Asserts the cross-name fallback was removed.
        let dir = std::env::temp_dir().join("camdl_read_convergence_clean_break_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("pmmh_summary.json"),
            r#"{"schema": "camdl.fit-summary/v2", "rhat": {"beta": 1.03}, "ess": {"beta": 250.0}}"#,
        )
        .unwrap();
        assert!(
            matches!(
                read_convergence(&crate::out::Out::new(true), &dir, Some(FitAlgorithm::Mh)),
                ConvergenceStatus::NotAssessed
            ),
            "an mh fit must not fall back to pmmh_summary.json (clean break)"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A cloud of `n` draws tagged by a single `id` column = its cloud index, so
    /// the subsample's chosen indices are recoverable from the returned draws.
    fn cloud(n: usize) -> Vec<IndexMap<String, f64>> {
        (0..n).map(|i| IndexMap::from([("id".to_string(), i as f64)])).collect()
    }

    #[test]
    fn subsample_draws_is_strided_not_front_biased() {
        // 80 draws capped to 10: the pick must SPAN the whole cloud (stride 8),
        // not `take(10)` of the front (which would return ids 0..10 — the bias
        // this guards against: early sweeps / a single chain).
        let c = cloud(80);
        let chosen: Vec<usize> =
            subsample_draws(&c, 10).iter().map(|d| d["id"] as usize).collect();
        assert_eq!(chosen, vec![0, 8, 16, 24, 32, 40, 48, 56, 64, 72]);
        assert_ne!(chosen, (0..10).collect::<Vec<_>>(), "must not be a front-take");
        // The span reaches the tail third of the cloud (front-take never would).
        assert!(*chosen.last().unwrap() >= 2 * 80 / 3, "subsample must reach the cloud tail");
    }

    #[test]
    fn subsample_draws_caps_and_floors() {
        // cap ≥ len → the whole cloud, in order.
        let c = cloud(5);
        assert_eq!(subsample_draws(&c, 200).len(), 5);
        assert_eq!(subsample_draws(&c, 5).len(), 5);
        // cap < len → exactly cap draws.
        assert_eq!(subsample_draws(&c, 3).len(), 3);
        // cap 0 floors to one draw (an empty band is unrepresentable).
        assert_eq!(subsample_draws(&c, 0).len(), 1);
    }

    /// Every chain gives the selection the same number of draws: three chains
    /// of 100 at `--n-draws 200` give 66 each, 198 in all, where a stride over
    /// the cloud gave 67, 67 and 66; the chains' rows need not be contiguous.
    /// The fewest draws of any chain bounds the count; below one draw per
    /// chain, `cap` chains give one each. Two chains of 400 at 200 pick what
    /// the stride over the cloud picked.
    #[test]
    fn the_draw_selection_gives_every_chain_the_same_number_of_draws() {
        let per_chain = |chain_of: &[usize], idx: &[usize]| -> BTreeMap<usize, usize> {
            let mut n = BTreeMap::new();
            for &i in idx {
                *n.entry(chain_of[i]).or_insert(0) += 1;
            }
            n
        };
        let chain_major: Vec<usize> = (0..300).map(|i| i / 100).collect();
        let idx = subsample_by_chain(&chain_major, 200);
        assert_eq!(per_chain(&chain_major, &idx), BTreeMap::from([(0, 66), (1, 66), (2, 66)]));
        assert!(idx.windows(2).all(|w| w[0] < w[1]), "in cloud order");
        assert_eq!(&idx[..3], &[0, 1, 3], "strided within chain 0: ⌊j · 100 / 66⌋");
        let stride = per_chain(&chain_major, &subsample_indices(300, 200));
        assert_eq!(stride, BTreeMap::from([(0, 67), (1, 67), (2, 66)]), "the stride over the cloud");

        let interleaved: Vec<usize> = (0..300).map(|i| i % 3).collect();
        let idx = subsample_by_chain(&interleaved, 200);
        assert_eq!(per_chain(&interleaved, &idx), BTreeMap::from([(0, 66), (1, 66), (2, 66)]));

        let short: Vec<usize> = (0..250).map(|i| if i < 200 { i / 100 } else { 2 }).collect();
        assert_eq!(per_chain(&short, &subsample_by_chain(&short, 200)), BTreeMap::from([(0, 50), (1, 50), (2, 50)]));
        assert_eq!(subsample_by_chain(&short, 1000).len(), 150, "the shortest chain bounds every chain");

        let four: Vec<usize> = (0..40).map(|i| i / 10).collect();
        assert_eq!(subsample_by_chain(&four, 2), vec![0, 20], "one draw from each of chains 0 and 2");
        assert_eq!(subsample_by_chain(&four, 0), vec![0]);
        assert_eq!(subsample_by_chain(&four, 40), (0..40).collect::<Vec<_>>(), "the whole cloud");

        let two: Vec<usize> = (0..800).map(|i| i / 400).collect();
        assert_eq!(subsample_by_chain(&two, 200), subsample_indices(800, 200));

        // The cloud picks by its draws' chains, and strides a cloud without them.
        let posterior = |keys: Option<Vec<Option<(usize, usize)>>>| {
            let p = PosteriorDraws::new(cloud(300), "pmmh".into(), None, crate::args::types::ForwardBackend::ChainBinomial, ConvergenceStatus::NotAssessed)
                .unwrap();
            match keys {
                Some(per_draw) => p.with_keys(DrawKeys { method_dir: PathBuf::new(), per_draw, rows: (0..300).collect() }).unwrap(),
                None => p,
            }
        };
        let keyed: Vec<Option<(usize, usize)>> = (0..300).map(|i| Some((i / 100, i % 100))).collect();
        assert_eq!(posterior(Some(keyed)).subsample(200), subsample_by_chain(&chain_major, 200));
        assert_eq!(posterior(None).subsample(200), subsample_indices(300, 200));
        assert_eq!(posterior(Some(vec![None; 300])).subsample(200), subsample_indices(300, 200));
    }

    #[test]
    fn default_predict_draws_is_200() {
        // Both horizons default to this cap; pin it so a silent drift is a test
        // failure, not a surprise 9-hour predict.
        assert_eq!(DEFAULT_PREDICT_DRAWS, 200);
    }

    // ── pool_one_step_draws: pooling and the collapse policy ────────────────

    use sim::error::PFDegenerateKind;
    use sim::inference::particle_filter::{PFilterResult, PrequentialRecorded};

    /// A minimal successful filter result: one stream, two obs times, two
    /// particles per (time, stream), samples = `base` and `base + 1`.
    fn fake_pf_result(base: f64) -> PFilterResult {
        let per_time = |b: f64| vec![vec![b, b + 1.0]]; // [stream][particle]
        PFilterResult {
            log_likelihood: -10.0,
            ess_trace: vec![100.0, 100.0],
            logw_var_trace: vec![0.1, 0.1],
            ll_increments: vec![-5.0, -5.0],
            predictions: None,
            final_states: None,
            ancestry: None,
            stream_means: None,
            prequential: Some(PrequentialRecorded {
                obs_times: vec![7.0, 14.0],
                log_liks: vec![vec![-5.0, -5.0], vec![-5.0, -5.0]],
                stream_names: vec!["cases".into()],
                per_stream_held_out_log_liks: Vec::new(),
                per_stream_log_liks: vec![vec![vec![-5.0, -5.0]], vec![vec![-5.0, -5.0]]],
                per_stream_samples: vec![per_time(base), per_time(base)],
                dead: vec![vec![false; 2]; 2],
            }),
            collapse: None,
        }
    }

    /// The rule of a reweighted posterior whose training rows end at t = 7.
    const REWEIGHT: ZeroLikelihood = ZeroLikelihood { training_extent: 7.0, after_training: AfterTraining::WeightZero };

    fn degenerate() -> sim::SimError {
        sim::SimError::PFDegenerate {
            kind: PFDegenerateKind::EssCollapsed { last_ess: vec![1.0, 1.0, 1.0] },
            obs_window: 1,
            elapsed_s: 0.5,
        }
    }

    /// The two stops of [`fake_pf_result`]: `cases` observed at 7 and 14.
    fn two_stops() -> Vec<FilterStop> {
        [7.0, 14.0].iter().map(|&time| FilterStop { time, streams: vec!["cases".into()] }).collect()
    }

    /// A draw whose filter collapses fails the whole one-step prediction, as it
    /// fails a forecast: dropping it would remove the draws under which the
    /// data were least probable, narrowing the bands and raising the score.
    /// Every draw is still run, so the error counts the collapsed ones.
    #[test]
    fn one_step_pool_fails_when_any_draw_collapses() {
        let param_sets = vec![vec![0.0]; 3];
        let err = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &two_stops(), &[], 42, REWEIGHT, |draw_idx, _params, _seed, _| {
            if draw_idx == 1 { Err(degenerate()) } else { Ok(fake_pf_result(10.0)) }
        })
        .expect_err("one collapsed draw of three must fail the prediction");
        assert!(err.contains("1 of 3"), "must count the collapsed draws: {err}");
        assert!(err.contains("draw 1"), "must name the first collapsed draw: {err}");
        assert!(err.contains("--particles"), "must name the remedy: {err}");
        assert!(err.contains("effective sample size stayed at or below its floor"), "must say why: {err}");
    }

    /// A draw whose filter loses every particle fails the prediction, and the
    /// refusal names the draw by its chain and draw, the stop where the
    /// filter stopped, and the loss as the reason.
    #[test]
    fn one_step_pool_fails_when_a_draw_loses_every_particle() {
        let param_sets = vec![vec![0.0]; 3];
        let err = pool_one_step_draws(&param_sets, &keyed(&[0, 0, 1]), &two_stops(), &[], 42, FIXED, |draw_idx, _params, _seed, _| {
            match draw_idx {
                2 => Err(sim::SimError::PFDegenerate {
                    kind: PFDegenerateKind::AllParticlesDead,
                    obs_window: 1,
                    elapsed_s: 0.0,
                }),
                _ => Ok(fake_pf_result(10.0)),
            }
        })
        .expect_err("a draw that lost every particle must fail the prediction");
        assert!(err.contains("1 of 3 posterior draws lost its particles"), "{err}");
        assert!(err.contains("posterior draw (chain 1, draw 2), row 2 of draws.tsv"), "must name the draw: {err}");
        assert!(err.contains("at the stop at t = 14 (stream 'cases')"), "must name the stop: {err}");
        assert!(err.contains("every particle was lost"), "must say why: {err}");
    }

    /// A filter that gave the row at stop `zero` zero likelihood and returned:
    /// every particle scored `−∞` there, its increment is `−∞`, and the
    /// filter records the stop as its collapse.
    fn zero_likelihood_at(zero: usize) -> PFilterResult {
        let mut r = fake_pf_result(10.0);
        r.ll_increments[zero] = f64::NEG_INFINITY;
        r.log_likelihood = f64::NEG_INFINITY;
        let p = r.prequential.as_mut().unwrap();
        p.log_liks[zero] = vec![f64::NEG_INFINITY; 2];
        p.per_stream_log_liks[zero] = vec![vec![f64::NEG_INFINITY; 2]];
        r.collapse = Some(sim::inference::particle_filter::FilterCollapse { obs_index: zero, attempts: Vec::new() });
        r
    }

    /// A draw whose filter gave a row zero likelihood, and returned, fails the
    /// prediction: held at equal weight, its particles would stand in the
    /// later rows' mixtures although the data have probability zero under it.
    /// The refusal names the draw, the stop and the zero likelihood, and tells
    /// it from a loss of the particles.
    #[test]
    fn one_step_pool_fails_when_a_draw_gives_a_row_zero_likelihood() {
        let param_sets = vec![vec![0.0]; 3];
        for zero in [0, 1] {
            let err = pool_one_step_draws(&param_sets, &keyed(&[0, 0, 1]), &two_stops(), &[], 42, FIXED, |draw_idx, _params, _seed, _| {
                Ok(if draw_idx == 1 { zero_likelihood_at(zero) } else { fake_pf_result(10.0) })
            })
            .expect_err("a draw of zero likelihood must not be pooled");
            assert!(err.contains("1 of 3 posterior draws gave a row zero likelihood"), "{err}");
            assert!(err.contains("posterior draw (chain 0, draw 1), row 1 of draws.tsv"), "must name the draw: {err}");
            let t = [7, 14][zero];
            assert!(err.contains(&format!("at the stop at t = {t} (stream 'cases')")), "must name the stop: {err}");
            assert!(err.contains("density zero") && err.contains("--particles"), "{err}");
        }
    }

    /// Every draw of a cloud that carries no chain column — what the pooling
    /// path sees when `draws.tsv` predates keyed draws.
    fn unkeyed(param_sets: &[Vec<f64>]) -> Vec<PoolDraw> {
        let idx: Vec<usize> = (0..param_sets.len()).collect();
        pool_draws(None, TreatmentKind::Posterior, &idx)
    }

    /// `chains[i]` = chain of draw `i`, 0-based; its draw and its row of
    /// `draws.tsv` are `i`.
    fn keyed(chains: &[usize]) -> Vec<PoolDraw> {
        let keys = DrawKeys {
            method_dir: PathBuf::new(),
            per_draw: chains.iter().enumerate().map(|(i, &c)| Some((c, i))).collect(),
            rows: (0..chains.len()).collect(),
        };
        let idx: Vec<usize> = (0..chains.len()).collect();
        pool_draws(Some(&keys), TreatmentKind::Posterior, &idx)
    }

    /// gh#794 one-step: the pool is partitioned by chain, and the pooled band's
    /// operand is the same multiset it was before the partition.
    #[test]
    fn one_step_pool_partitions_by_chain_and_the_pooled_cell_is_unchanged() {
        // Six draws, three per chain, two particles each.
        let param_sets = vec![vec![0.0]; 6];
        let chains = keyed(&[0, 0, 0, 1, 1, 1]);
        let out = pool_one_step_draws(&param_sets, &chains, &two_stops(), &[], 42, REWEIGHT, |_, _, _, _| Ok(fake_pf_result(10.0)))
            .expect("nothing degenerates here");

        assert_eq!(out.bandable_chains(), vec![0, 1]);
        assert_eq!(out.n_pooled, 6);
        // Each chain holds its own three draws × two particles.
        for c in [0usize, 1] {
            assert_eq!(out.by_chain[&Some(c)].pooled[0][0].len(), 6);
            assert_eq!(out.by_chain[&Some(c)].n_pooled, 3);
        }
        // And the pooled cell is exactly their union — the same multiset a flat
        // pool held, which is what keeps the `all` rows byte-identical (the band
        // sorts a copy, so order cannot matter).
        let mut pooled = out.cell(0, 0);
        let mut union: Vec<f64> = out.by_chain[&Some(0)].pooled[0][0].clone();
        union.extend_from_slice(&out.by_chain[&Some(1)].pooled[0][0]);
        pooled.sort_by(|a, b| a.partial_cmp(b).unwrap());
        union.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(pooled, union);
        assert_eq!(pooled.len(), 12);
    }

    /// A particle the filter killed, as its record marks it, has no sample of
    /// the one-step predictive, whatever the per-stream term read off its dead
    /// state: here −∞, as a live particle's can be. The band pool holds the
    /// live particles' draws only, the sample set the score reads
    /// (`draw_contribution`).
    #[test]
    fn the_one_step_pool_leaves_out_a_dead_particles_draw() {
        let with_dead = || {
            let mut r = fake_pf_result(10.0);
            let p = r.prequential.as_mut().unwrap();
            p.per_stream_samples[0][0] = vec![10.0, 1000.0, 11.0];
            p.per_stream_log_liks[0] = vec![vec![-5.0, f64::NEG_INFINITY, -5.0]];
            p.log_liks[0] = vec![-5.0, f64::NEG_INFINITY, -5.0];
            p.dead[0] = vec![false, true, false];
            p.per_stream_samples[1][0] = vec![10.0, 12.0, 11.0];
            p.per_stream_log_liks[1] = vec![vec![-5.0, -5.0, -5.0]];
            p.log_liks[1] = vec![-5.0, -5.0, -5.0];
            p.dead[1] = vec![false; 3];
            r
        };
        let param_sets = vec![vec![0.0]];
        let out = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &two_stops(), &[], 42, REWEIGHT, |_, _, _, _| Ok(with_dead()))
            .expect("one dead particle is no collapse");
        assert_eq!(out.cell(0, 0), vec![10.0, 11.0], "the dead particle's draw 1000 is no sample");
        assert_eq!(out.cell(0, 1), vec![10.0, 12.0, 11.0], "every particle is live at the second stop");
        let at_death = out.mixture(0, &WeightsAt::Equal).unwrap().survival();
        assert_eq!((at_death.n_particles, at_death.n_live), (3, 2));
        assert!((at_death.surviving_mass - 2.0 / 3.0).abs() < 1e-15, "{at_death:?}");
        assert_eq!(out.mixture(1, &WeightsAt::Equal).unwrap().survival().surviving_mass, 1.0);
    }

    /// A live particle whose one-step predictive draw is not finite, where
    /// the other particles' draws are, is refused: dropping it would
    /// condition the band on the particles whose draw could be computed.
    #[test]
    fn the_one_step_pool_refuses_a_live_particles_draw_that_is_not_finite() {
        let param_sets = vec![vec![0.0]];
        let err = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &two_stops(), &[], 42, REWEIGHT, |_, _, _, _| {
            let mut r = fake_pf_result(10.0);
            r.prequential.as_mut().unwrap().per_stream_samples[1][0] = vec![10.0, f64::NAN];
            Ok(r)
        })
        .unwrap_err();
        assert!(err.contains("stream 'cases' at t = 14 is not finite (NaN) at a live particle"), "{err}");
    }

    /// When EVERY live particle at a scored stop returns `NaN` from an
    /// undefined observation kernel, the pool must fail loudly rather than
    /// misclassifying the stop as unscheduled and silently skipping it.
    #[test]
    fn the_one_step_pool_refuses_all_particles_undefined_at_scored_stop() {
        let param_sets = vec![vec![0.0]];
        let err = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &two_stops(), &[], 42, REWEIGHT, |_, _, _, _| {
            let mut r = fake_pf_result(10.0);
            r.prequential.as_mut().unwrap().per_stream_samples[1][0] = vec![f64::NAN, f64::NAN];
            Ok(r)
        })
        .unwrap_err();
        assert!(err.contains("stream 'cases' at t = 14 is not finite (NaN) at a live particle"), "{err}");
    }

    /// At a held-out or missing (`NA`) stop (not listed in assimilated `stops`),
    /// `sample_streams` returns `SAMPLE_UNDEFINED` (`-inf`) when the kernel is
    /// undefined and `SAMPLE_NOT_SCHEDULED` (`NaN`) when the stream is not
    /// scheduled. The pool must skip unscheduled rows and refuse all-undefined
    /// held-out/missing rows.
    #[test]
    fn the_one_step_pool_refuses_all_particles_undefined_at_held_out_or_missing_stop() {
        use sim::inference::multi_stream_obs::{SAMPLE_NOT_SCHEDULED, SAMPLE_UNDEFINED};
        let param_sets = vec![vec![0.0]];
        // Stop 1 (t = 14) has no assimilated stream (simulating a held-out or NA row).
        let stops = vec![
            FilterStop { time: 7.0, streams: vec!["cases".into()] },
            FilterStop { time: 14.0, streams: vec![] },
        ];
        // Genuine not-scheduled cell (NaN) at unassimilated stop 1 is skipped.
        let skipped = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &stops, &[true], 42, REWEIGHT, |_, _, _, _| {
            let mut r = fake_pf_result(10.0);
            r.prequential.as_mut().unwrap().per_stream_samples[1][0] =
                vec![SAMPLE_NOT_SCHEDULED, SAMPLE_NOT_SCHEDULED];
            Ok(r)
        })
        .expect("unscheduled cell must be skipped");
        assert!(skipped.cell(0, 1).is_empty());

        // All-undefined kernel (`SAMPLE_UNDEFINED` = -inf) at held-out/missing
        // stop 1 must fail loudly with the flow-ratio hint.
        let err = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &stops, &[true], 42, REWEIGHT, |_, _, _, _| {
            let mut r = fake_pf_result(10.0);
            r.prequential.as_mut().unwrap().per_stream_samples[1][0] =
                vec![SAMPLE_UNDEFINED, SAMPLE_UNDEFINED];
            Ok(r)
        })
        .unwrap_err();
        assert!(err.contains("stream 'cases' at t = 14 is not finite"), "{err}");
        assert!(err.contains("flow bindings"), "{err}");
    }

    #[test]
    fn one_step_pool_aborts_on_structural_error() {
        // A non-degeneracy error (here a numerical collapse) trips identically
        // for every draw — it must abort on first occurrence, naming the draw,
        // not be skipped 200 times.
        let param_sets = vec![vec![0.0]; 3];
        let err = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &two_stops(), &[], 42, REWEIGHT, |draw_idx, _params, _seed, _| {
            if draw_idx == 1 {
                Err(sim::SimError::NumericalCollapse { kind: sim::CollapseKind::UnOpNan, t: 3.0 })
            } else {
                Ok(fake_pf_result(10.0))
            }
        })
        .expect_err("structural errors must stay fatal");
        assert!(err.contains("draw 1"), "fatal error must name the draw: {err}");
    }

    #[test]
    fn one_step_pool_seeds_keyed_on_draw_index() {
        // A collapsed draw must not shift later draws' seeds — reproducibility
        // of the pooled band is keyed on (base_seed, draw index) alone.
        use std::cell::RefCell;
        let param_sets = vec![vec![0.0]; 3];
        let seeds_with_skip = RefCell::new(Vec::new());
        let _ = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &two_stops(), &[], 42, FIXED, |draw_idx, _params, seed, _| {
            seeds_with_skip.borrow_mut().push((draw_idx, seed));
            if draw_idx == 0 { Err(degenerate()) } else { Ok(fake_pf_result(10.0)) }
        });
        let seeds_no_skip = RefCell::new(Vec::new());
        let _ = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &two_stops(), &[], 42, FIXED, |draw_idx, _params, seed, _| {
            seeds_no_skip.borrow_mut().push((draw_idx, seed));
            Ok(fake_pf_result(10.0))
        });
        assert_eq!(*seeds_with_skip.borrow(), *seeds_no_skip.borrow());
    }

    /// The rule of `--parameter-update fixed` on the training rows of
    /// [`REWEIGHT`].
    const FIXED: ZeroLikelihood = ZeroLikelihood { training_extent: 7.0, after_training: AfterTraining::FailFixed };

    /// The stops of [`four_stops`]: `cases` observed at 7, 14, 21 and 28.
    fn four_stop_axis() -> Vec<FilterStop> {
        [7.0, 14.0, 21.0, 28.0].iter().map(|&time| FilterStop { time, streams: vec!["cases".into()] }).collect()
    }

    /// A filter over four stops, at 7, 14, 21 and 28 (the training rows end
    /// at 7), that gives the row at stop `zero` zero likelihood when it is
    /// `Some`: every particle's log weight there is −∞ and so is the stop's
    /// increment, and the filter records the stop as its collapse. Its
    /// samples are `base`, and `f64::NAN` at a particle the filter resampled
    /// from states that cannot produce the observation.
    fn four_stops(base: f64, zero: Option<usize>) -> PFilterResult {
        let mut inc = vec![-1.0, -2.0, -3.0, -4.0];
        let mut log_liks = vec![vec![-1.0; 2], vec![-1.0; 2], vec![-1.5; 2], vec![-2.0; 2]];
        let mut samples = vec![vec![vec![base, base + 1.0]]; 4];
        if let Some(c) = zero {
            inc[c] = f64::NEG_INFINITY;
            log_liks[c] = vec![f64::NEG_INFINITY; 2];
            for s in samples.iter_mut().skip(c + 1) {
                s[0] = vec![f64::NAN; 2];
            }
        }
        PFilterResult {
            log_likelihood: inc.iter().sum(),
            ess_trace: vec![2.0; 4],
            logw_var_trace: vec![0.0; 4],
            ll_increments: inc,
            predictions: None,
            final_states: None,
            ancestry: None,
            stream_means: None,
            prequential: Some(PrequentialRecorded {
                obs_times: vec![7.0, 14.0, 21.0, 28.0],
                log_liks: log_liks.clone(),
                stream_names: vec!["cases".into()],
                per_stream_held_out_log_liks: Vec::new(),
                per_stream_log_liks: log_liks.into_iter().map(|l| vec![l]).collect(),
                per_stream_samples: samples,
                dead: vec![vec![false; 2]; 4],
            }),
            collapse: zero.map(|c| sim::inference::particle_filter::FilterCollapse { obs_index: c, attempts: Vec::new() }),
        }
    }

    /// Under reweighting, a draw whose filter gives a row after the training
    /// rows zero likelihood is kept: its record of that row, taken before the
    /// row was assimilated, stays in the row's pool and mixture, and from the
    /// next stop on its every particle is marked dead, so its samples there,
    /// drawn from states that cannot produce the observation, are no state of
    /// any later row's mixture.
    #[test]
    fn a_zero_likelihood_after_the_training_rows_keeps_the_row_and_drops_the_draw_after_it() {
        let param_sets = vec![vec![0.0]; 2];
        let out = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &four_stop_axis(), &[], 42, REWEIGHT, |d, _, _, withheld| {
            assert_eq!(withheld, None, "a filter that returned its record is run once");
            Ok(four_stops(10.0 * (d + 1) as f64, (d == 1).then_some(2)))
        })
        .expect("a zero likelihood after the training rows is a weight of zero");
        assert_eq!(out.filters[0].zero_at(), None);
        assert_eq!(out.filters[1].zero_at(), Some(2));
        assert_eq!(out.cell(0, 2), vec![10.0, 11.0, 20.0, 21.0], "the collapsing row keeps the draw's samples");
        assert_eq!(out.cell(0, 3), vec![10.0, 11.0], "the draw holds no state after the row");
        let pool = &out.by_chain[&None];
        assert_eq!(pool.dead[1][2], vec![false; 2], "the collapsing row's mask is the filter's");
        assert_eq!(pool.dead[1][3], vec![true; 2]);
    }

    /// A zero likelihood fails the prediction on a training row under every
    /// rule, and after the training rows under `--parameter-update fixed` and
    /// at a parameter point, each naming the draw, the row and the remedy.
    #[test]
    fn a_zero_likelihood_fails_on_a_training_row_and_without_reweighting() {
        let param_sets = vec![vec![0.0]; 3];
        let point = ZeroLikelihood { after_training: AfterTraining::FailPoint, ..FIXED };
        for rule in [REWEIGHT, FIXED, point] {
            let err = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &four_stop_axis(), &[], 42, rule, |d, _, _, _| {
                Ok(four_stops(1.0, (d == 1).then_some(0)))
            })
            .unwrap_err();
            assert!(err.contains("1 of 3 posterior draws gave a row zero likelihood (first: posterior draw 1 of the cloud"), "{err}");
            assert!(err.contains("at the stop at t = 7 (stream 'cases')") && err.contains("The row is a training row"), "{rule:?}: {err}");
        }
        let after = |rule| {
            pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &four_stop_axis(), &[], 42, rule, |d, _, _, _| {
                Ok(four_stops(1.0, (d == 2).then_some(1)))
            })
            .unwrap_err()
        };
        let fixed = after(FIXED);
        assert!(fixed.contains("posterior draw 2 of the cloud") && fixed.contains("at the stop at t = 14"), "{fixed}");
        assert!(fixed.contains("Under --parameter-update fixed the draws of a one-step prediction are held at equal weights"), "{fixed}");
        assert!(after(point).contains("The copies of a fixed point are held at equal weights"));
    }

    /// A filter that gives a row after the training rows zero likelihood and
    /// then stops on its degeneracy check returns no record. Under
    /// reweighting the draw is run again with every value from the stop it
    /// stopped at withheld, and the zero likelihood before that stop is found
    /// in the second run's record; a second run with none fails the
    /// prediction, and so does a stop under `fixed`, which runs nothing
    /// again.
    #[test]
    fn a_filter_stopped_after_a_zero_likelihood_is_read_again_up_to_its_stop() {
        let param_sets = vec![vec![0.0]; 2];
        let stopped = || sim::SimError::PFDegenerate {
            kind: PFDegenerateKind::EssCollapsed { last_ess: vec![0.0, 1.0, 1.0] },
            obs_window: 3,
            elapsed_s: 0.0,
        };
        let calls = std::cell::RefCell::new(Vec::new());
        let out = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &four_stop_axis(), &[], 42, REWEIGHT, |d, _, seed, withheld| {
            calls.borrow_mut().push((d, seed, withheld));
            match (d, withheld) {
                (1, None) => Err(stopped()),
                (1, Some(3)) => Ok(four_stops(5.0, Some(2))),
                _ => Ok(four_stops(1.0, None)),
            }
        })
        .unwrap();
        let seed1 = crate::fit::forecast_driver::draw_seed(42, 1);
        assert_eq!(calls.borrow()[1..], [(1, seed1, None), (1, seed1, Some(3))], "the same draw at the same seed");
        assert_eq!(out.filters[1].zero_at(), Some(2));
        let none_before = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &four_stop_axis(), &[], 42, REWEIGHT, |d, _, _, withheld| {
            if d == 1 && withheld.is_none() { Err(stopped()) } else { Ok(four_stops(1.0, None)) }
        })
        .unwrap_err();
        assert!(none_before.contains("1 of 2 posterior draws lost its particles"), "{none_before}");
        let fixed = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &four_stop_axis(), &[], 42, FIXED, |d, _, _, withheld| {
            assert_eq!(withheld, None, "fixed runs no draw again");
            if d == 1 { Err(stopped()) } else { Ok(four_stops(1.0, None)) }
        })
        .unwrap_err();
        assert!(fixed.contains("1 of 2 posterior draws lost its particles"), "{fixed}");
    }

    /// A draw that loses every particle to computational errors fails the
    /// prediction under reweighting too: no zero likelihood precedes the
    /// stop, so the second run finds none.
    #[test]
    fn a_draw_that_loses_every_particle_fails_under_reweighting() {
        let param_sets = vec![vec![0.0]; 2];
        let err = pool_one_step_draws(&param_sets, &unkeyed(&param_sets), &four_stop_axis(), &[], 42, REWEIGHT, |d, _, _, withheld| match (d, withheld) {
            (0, _) => Err(sim::SimError::PFDegenerate { kind: PFDegenerateKind::AllParticlesDead, obs_window: 2, elapsed_s: 0.0 }),
            _ => Ok(four_stops(1.0, None)),
        })
        .unwrap_err();
        assert!(err.contains("1 of 2 posterior draws lost its particles (first: posterior draw 0 of the cloud"), "{err}");
        assert!(err.contains("at the stop at t = 21") && err.contains("every particle was lost"), "{err}");
    }

    fn cb() -> crate::args::types::ForwardBackend {
        crate::args::types::ForwardBackend::ChainBinomial
    }

    fn stratum(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(d, l)| (d.to_string(), l.to_string())).collect()
    }

    /// A band row with no per-row convergence — the layout tests assert the
    /// column POSITIONS, and an unassessed row renders those four cells empty.
    fn bare_row(time: f64, stratum: Vec<(String, String)>, quantiles: Vec<f64>) -> BandRow {
        let survival = crate::fit::mixture::Mixture::complete(40, 1).survival();
        BandRow { time, end: time, predicted_from: from_day_0(), role: RowRole::Trained, stratum, quantiles, survival, mean_conv: None, pred_conv: None }
    }

    /// A free-forward row's record: issued from day 0 by a posterior.
    fn from_day_0() -> PredictedFrom {
        PredictedFrom::unconditioned(0.0, WeightsAt::Equal)
    }

    /// A one-draw posterior cloud on the given backend, for the witness tests.
    fn posterior_on(backend: crate::args::types::ForwardBackend) -> PosteriorDraws {
        PosteriorDraws::new(
            vec![IndexMap::from([("beta".to_string(), 0.5)])],
            "pgas".into(),
            Some(FitAlgorithm::Pgas),
            backend,
            ConvergenceStatus::NotAssessed,
        )
        .unwrap()
    }

    #[test]
    fn the_condition_labels_are_legible() {
        assert_eq!(Conditioning::Filter.as_str(), "filter");
        assert_eq!(Conditioning::None.as_str(), "none");
    }

    /// gh#1079: a data row's role is its position against the stream's
    /// training prefix, and the three roles are written as the spec names them.
    #[test]
    fn a_data_rows_role_is_its_position_against_the_training_prefix() {
        assert_eq!(RowRole::of_data_row(0, 3), RowRole::Trained);
        assert_eq!(RowRole::of_data_row(2, 3), RowRole::Trained);
        assert_eq!(RowRole::of_data_row(3, 3), RowRole::HeldOut);
        assert_eq!(RowRole::of_data_row(0, 0), RowRole::HeldOut);
        assert_eq!(
            [RowRole::Trained, RowRole::HeldOut, RowRole::Future].map(|r| r.as_str()),
            ["trained", "held_out", "future"],
        );
    }

    #[test]
    fn filterable_fit_gates_on_backend() {
        use crate::args::types::ForwardBackend;

        // chain_binomial → the witness constructs (one-step runs).
        let cb_fit = FilterableFit::from_posterior(posterior_on(ForwardBackend::ChainBinomial));
        assert!(cb_fit.is_ok(), "a chain-binomial fit is filterable");
        // The witness carries the cloud back out.
        assert_eq!(cb_fit.unwrap().draws().n_draws(), 1);

        // ODE → Deterministic (one-step ≡ free-forward; redirect, not a band).
        assert_eq!(
            FilterableFit::from_posterior(posterior_on(ForwardBackend::Ode)).err(),
            Some(NotFilterable::Deterministic),
            "an ODE fit is not filterable: its one-step is the free-forward band"
        );

        // Gillespie → NotAnInferenceBackend (exhaustiveness).
        assert_eq!(
            FilterableFit::from_posterior(posterior_on(ForwardBackend::Gillespie)).err(),
            Some(NotFilterable::NotAnInferenceBackend),
            "Gillespie is not an inference backend"
        );
    }

    #[test]
    fn one_step_refusal_for_ode_redirects_to_free_forward() {
        let msg = one_step_refusal(NotFilterable::Deterministic, Some(FitAlgorithm::Mh), "posterior");
        assert!(msg.contains("ODE"), "names the backend: {msg}");
        assert!(msg.contains("--condition none"), "redirects to free-forward: {msg}");
    }

    #[test]
    fn refusal_for_a_posterior_sampler_is_not_an_optimizer_message() {
        // gh#343: a Bayesian sampler method (PGAS / PMMH / MH) that reaches the
        // refusal — its draws.tsv is absent (incomplete / still running) — must
        // NOT be called an "optimizer fit". PGAS is the *default* Bayesian path;
        // the misclassification made the blessed posterior-predictive verb
        // unusable for it. The refusal must name the missing draws, never the
        // plug-in-simulate optimizer workflow (which discards the posterior).
        for m in [FitAlgorithm::Pgas, FitAlgorithm::Pmmh, FitAlgorithm::Mh] {
            let msg = plugin_refusal(Some(m), "posterior", "@post");
            assert!(
                !msg.contains("optimizer"),
                "a {m} leaf must not be described as an optimizer fit; got: {msg}"
            );
            assert!(
                msg.contains("draws.tsv"),
                "the refusal should name the missing posterior draws (draws.tsv); got: {msg}"
            );
            assert!(
                !msg.contains("--params-only"),
                "a sampler is not redirected to the plug-in point-estimate workflow; got: {msg}"
            );
        }
    }

    #[test]
    fn refusal_for_an_optimizer_still_names_the_plug_in_workflow() {
        // The optimizer refusal is preserved: IF2 / NLopt genuinely have no band,
        // so the plug-in-simulate workflow is the right redirect (no over-correction).
        for m in [FitAlgorithm::If2, FitAlgorithm::NlSbplx, FitAlgorithm::NlBobyqa] {
            let msg = plugin_refusal(Some(m), "scout", "@scout");
            assert!(msg.contains("optimizer fit"), "a {m} leaf is an optimizer fit; got: {msg}");
            assert!(
                msg.contains("camdl fit summary @scout --params-only") && msg.contains("--params params.toml"),
                "the optimizer refusal points at the plug-in workflow; got: {msg}"
            );
        }
    }

    // ── gh#794: the per-row convergence channels ───────────────────────────
    //
    // The fixture below is the reason the feature has two columns instead of
    // one. It reproduces the five-chain Ebola forecast the issue measured: the
    // chains disagree FOURFOLD about the expected trajectory at +56 days (chain
    // medians 93 … 372 cases/day), while each chain's own negative-binomial
    // predictive band is two to three times wider than that disagreement. An R̂
    // over the predictive draws sits near 1 and calls the forecast sound; an R̂
    // over the latent mean does not.

    /// Sixteen fixed standardized offsets (mean 0, unit scale), so the fixture
    /// is deterministic and the two channels differ only in the *scale* the
    /// offsets are applied at — never in the draw pattern.
    ///
    /// Sign-alternating rather than sorted, and balanced within each half, so
    /// neither half of a chain drifts from the other. A sorted sequence would
    /// hand split-R̂ a within-chain trend and inflate *both* channels — an
    /// artifact of the fixture, not of the observation noise this test is about.
    const OFFSETS: [f64; 16] = [
        -1.53, 1.53, -0.89, 0.89, -0.49, 0.49, -0.16, 0.16,
        1.15, -1.15, 0.67, -0.67, 0.32, -0.32, 0.0, 0.0,
    ];

    /// The measured chain medians of the eight-week forecast (issue gh#794).
    const CHAIN_LEVELS: [f64; 5] = [93.0, 125.0, 140.0, 155.0, 372.0];

    /// The fixture: per-draw latent means and predictive draws for one cell,
    /// plus the chain each draw came from.
    ///
    /// `mean_sd` is the within-chain spread of the expected trajectory (the
    /// parameter uncertainty inside one chain); `obs_sd` is the extra spread the
    /// observation model adds on top of it. The predictive draw is the mean plus
    /// its own noise, so the two series are the same object before and after the
    /// observation model — exactly what the production path accumulates.
    fn diluted_forecast_cell(mean_sd: f64, obs_sd: f64) -> (Vec<f64>, Vec<f64>, ChainOfDraw) {
        let mut means = Vec::new();
        let mut preds = Vec::new();
        let mut chains = Vec::new();
        for (c, level) in CHAIN_LEVELS.iter().enumerate() {
            for (i, z) in OFFSETS.iter().enumerate() {
                let m = level + mean_sd * z;
                means.push(m);
                // A *different* fixed offset for the observation noise (rotated by
                // the chain and the draw), so the noise is not a rescaling of
                // the parameter spread.
                let w = OFFSETS[(i + 5 * c + 3) % OFFSETS.len()];
                preds.push((m + obs_sd * w).max(0.0));
                chains.push(Some(c));
            }
        }
        (means, preds, ChainOfDraw(chains))
    }

    /// *The* test for gh#794: on chains that genuinely disagree about the
    /// trajectory, under an observation model dispersed enough to hide it,
    /// `rhat_mean` is large and `rhat_pred` is near 1.
    ///
    /// If this ever passes with the two agreeing, the fixture has stopped
    /// exercising the point of the feature.
    #[test]
    fn rhat_mean_catches_a_disagreement_that_rhat_pred_is_diluted_past() {
        // Within-chain parameter spread 12; observation noise 230 on top, giving
        // a within-chain predictive spread of ~230 against a between-chain
        // spread of ~100 — the issue's measured 0.37 ratio.
        let (means, preds, chains) = diluted_forecast_cell(12.0, 230.0);
        let row = band_row(
            56.0,
            56.0,
            &from_day_0(),
            RowRole::Trained,
            vec![],
            CellDraws { predictive: &preds, mean: &means },
            &chains,
        )
        .expect("the cell bands");

        let mean_conv = row.mean_conv.expect("5 chains x 16 draws is assessable");
        let pred_conv = row.pred_conv.expect("5 chains x 16 draws is assessable");
        let (rhat_mean, rhat_pred) = (mean_conv.rhat, pred_conv.rhat);

        // Measured on this fixture: rhat_mean 2.7445, rhat_pred 1.0825.
        assert!(
            rhat_mean > 2.5,
            "the chains disagree fourfold about the expected trajectory, so \
             rhat_mean must flag it; got {rhat_mean:.4}"
        );
        assert!(
            rhat_pred < 1.15,
            "the observation noise hides that disagreement from a draw-based \
             R̂, which is why rhat_pred is the weaker column; got {rhat_pred:.4}"
        );
        // The gap is the finding, not either number alone. A change that made
        // both columns read the same operand would collapse it.
        assert!(
            rhat_mean - rhat_pred > 1.0,
            "rhat_mean {rhat_mean:.4} and rhat_pred {rhat_pred:.4} must come \
             apart on this fixture — if they agree, neither column is telling \
             the user anything the other does not"
        );
        // The dilution inflates the effective sample size the same way: 11.5
        // against 62.8 here. A user reading `ess_pred` alone would believe the
        // forecast rests on five times the information it does.
        assert!(
            pred_conv.ess > 4.0 * mean_conv.ess,
            "ess_pred {:.1} must be far larger than ess_mean {:.1} — the noise \
             that hides the disagreement also reads as independent information",
            pred_conv.ess,
            mean_conv.ess
        );
    }

    /// The other direction: when the observation model adds nothing, the two
    /// channels agree. This is what makes the test above a statement about
    /// DILUTION rather than about the fixture's arithmetic.
    #[test]
    fn the_two_channels_agree_when_the_observation_model_adds_no_noise() {
        let (means, preds, chains) = diluted_forecast_cell(12.0, 0.0);
        let row = band_row(56.0, 56.0, &from_day_0(), RowRole::Trained, vec![], CellDraws { predictive: &preds, mean: &means }, &chains)
            .expect("the cell bands");
        let rhat_mean = row.mean_conv.expect("assessable").rhat;
        let rhat_pred = row.pred_conv.expect("assessable").rhat;
        assert!(
            rhat_mean > 2.0 && rhat_pred > 2.0,
            "with no observation noise both channels see the same disagreement: \
             mean {rhat_mean:.4}, pred {rhat_pred:.4}"
        );
    }

    /// The columns land in the header positions the manifest advertises, and an
    /// assessed row renders real numbers there.
    #[test]
    fn per_row_convergence_columns_render_between_the_method_stamp_and_n_draws() {
        let (means, preds, chains) = diluted_forecast_cell(12.0, 230.0);
        let row = band_row(56.0, 56.0, &from_day_0(), RowRole::Trained, vec![], CellDraws { predictive: &preds, mean: &means }, &chains)
            .expect("the cell bands");
        let rows = vec![row];
        let tsv = render_predictive_tsv_sections(
            &[],
            &[PredictiveSection {
                chain: ChainLabel::All,
                scenario: "fitted".to_string(),
                sweep: Vec::new(),
                condition: Conditioning::None,
                quantity: Quantity::Observation,
                treatment: TreatmentKind::Posterior,
                convergence: ConvergenceStatus::Reported { rhat_max: 2.7863, ess_min: 5.8 },
                n_draws: 80,
                rows: &rows,
            }],
        );
        let lines: Vec<&str> = tsv.trim_end().lines().collect();
        let header: Vec<&str> = lines[0].split('\t').collect();
        let cells: Vec<&str> = lines[1].split('\t').collect();
        let at = |name: &str| header.iter().position(|h| *h == name)
            .unwrap_or_else(|| panic!("no `{name}` column in {header:?}"));
        // Provenance pair, then the two per-row pairs, then n_draws.
        assert!(at("fit_rhat_max") < at("rhat_mean"));
        assert!(at("ess_mean") < at("rhat_pred"));
        assert!(at("ess_pred") < at("n_draws"));
        // The method stamp is the fit's worst parameter; the per-row numbers are
        // this row's. They are different numbers, which is the whole point.
        assert_eq!(cells[at("fit_rhat_max")], "2.7863");
        assert_ne!(cells[at("rhat_mean")], "", "an assessed row reports rhat_mean");
        assert_ne!(cells[at("rhat_pred")], "", "an assessed row reports rhat_pred");
        assert_ne!(
            cells[at("rhat_mean")], cells[at("fit_rhat_max")],
            "the per-row R̂ must not be the method's provenance stamp"
        );
    }

    #[test]
    fn a_cloud_with_no_chain_keys_leaves_the_per_row_columns_empty() {
        let (means, preds, _) = diluted_forecast_cell(12.0, 230.0);
        let unkeyed = ChainOfDraw(vec![None; means.len()]);
        let row = band_row(56.0, 56.0, &from_day_0(), RowRole::Trained, vec![], CellDraws { predictive: &preds, mean: &means }, &unkeyed)
            .expect("the cell still bands");
        assert!(row.mean_conv.is_none(), "no chain column ⇒ no between-chain statistic");
        assert!(row.pred_conv.is_none());
        // The band itself is unaffected: the quantiles still pool every draw.
        assert_eq!(row.quantiles.len(), QUANTILE_LEVELS.len());
    }

    // ── gh#794: `--by-chain` ────────────────────────────────────────────────

    /// The `chain` column appears only when a per-chain section is present, and
    /// then it leads. Without one the rendered bytes are unchanged — the
    /// property `--by-chain` has to keep, since every existing consumer reads
    /// the no-flag file.
    #[test]
    fn the_chain_column_is_absent_until_a_per_chain_section_exists() {
        let rows = vec![bare_row(7.0, vec![], vec![1.0, 2.0, 3.0, 4.0, 5.0])];
        let conv = ConvergenceStatus::Reported { rhat_max: 1.0, ess_min: 100.0 };
        let pooled = PredictiveSection {
            chain: ChainLabel::All,
            scenario: "fitted".to_string(),
            sweep: Vec::new(),
            condition: Conditioning::None,
            quantity: Quantity::Observation,
            treatment: TreatmentKind::Posterior,
            convergence: conv,
            n_draws: 40,
            rows: &rows,
        };
        let without = render_predictive_tsv_sections(&[], std::slice::from_ref(&pooled));
        assert!(
            !without.lines().next().unwrap().starts_with("chain\t"),
            "no per-chain section ⇒ no `chain` column: {}",
            without.lines().next().unwrap()
        );

        let per_chain =
            PredictiveSection { chain: ChainLabel::One(ChainIndex(2)), n_draws: 20, ..pooled };
        // Rebuild the pooled section (it was consumed by the struct update).
        let pooled = PredictiveSection {
            chain: ChainLabel::All,
            scenario: "fitted".to_string(),
            sweep: Vec::new(),
            condition: Conditioning::None,
            quantity: Quantity::Observation,
            treatment: TreatmentKind::Posterior,
            convergence: conv,
            n_draws: 40,
            rows: &rows,
        };
        let with = render_predictive_tsv_sections(&[], &[pooled, per_chain]);
        let lines: Vec<&str> = with.trim_end().lines().collect();
        assert!(lines[0].starts_with("chain\tscenario\t"), "chain leads: {}", lines[0]);
        assert!(lines[1].starts_with("all\tfitted\t"), "the pooled row is `all`: {}", lines[1]);
        // The chain's number, as `chain_N/` and `--exclude-chains` carry it.
        assert!(lines[2].starts_with("2\tfitted\t"), "chain 2 renders as 2: {}", lines[2]);
        // A per-chain section reports its own denominator, not the pooled one.
        let hdr: Vec<&str> = lines[0].split('\t').collect();
        let n = hdr.iter().position(|h| *h == "n_draws").unwrap();
        assert_eq!(lines[1].split('\t').nth(n), Some("40"));
        assert_eq!(lines[2].split('\t').nth(n), Some("20"));
    }

    /// Everything except the leading `chain` cell is unchanged by the flag, so a
    /// consumer that drops the column recovers the pooled file exactly.
    #[test]
    fn by_chain_only_prepends_a_cell_to_the_rows_that_were_already_there() {
        let rows = vec![
            bare_row(7.0, vec![], vec![1.0, 2.0, 3.0, 4.0, 5.0]),
            bare_row(14.0, vec![], vec![2.0, 3.0, 4.0, 5.0, 6.0]),
        ];
        let conv = ConvergenceStatus::NotAssessed;
        let mk = |chain| PredictiveSection {
            chain,
            scenario: "fitted".to_string(),
            sweep: Vec::new(),
            condition: Conditioning::None,
            quantity: Quantity::Observation,
            treatment: TreatmentKind::Posterior,
            convergence: conv,
            n_draws: 40,
            rows: &rows,
        };
        let pooled_only = render_predictive_tsv_sections(&[], &[mk(ChainLabel::All)]);
        let with_chain =
            render_predictive_tsv_sections(&[], &[mk(ChainLabel::All), mk(ChainLabel::One(ChainIndex(0)))]);
        let stripped: String = with_chain
            .lines()
            .filter(|l| !l.starts_with("0\t")) // drop the per-chain rows
            .map(|l| l.split_once('\t').unwrap().1) // drop the `chain` cell
            .map(|l| format!("{l}\n"))
            .collect();
        assert_eq!(
            stripped, pooled_only,
            "dropping the `chain` column and its per-chain rows must reproduce \
             the pooled file byte for byte"
        );
    }

    /// A per-chain band carries no convergence cells: R̂ compares chains, and a
    /// single chain has nothing to compare against. Publishing a number there
    /// would be the same category error the whole issue is about.
    #[test]
    fn a_per_chain_row_reports_no_between_chain_statistic() {
        let (means, preds, chains) = diluted_forecast_cell(12.0, 230.0);
        let pooled =
            band_row(56.0, 56.0, &from_day_0(), RowRole::Trained, vec![], CellDraws { predictive: &preds, mean: &means }, &chains)
                .expect("the pooled cell bands");
        assert!(pooled.mean_conv.is_some(), "the pooled row does carry one");

        // What `assemble_predictive` builds for a per-chain row.
        let one_chain = BandRow {
            time: 56.0,
            end: 56.0,
            predicted_from: from_day_0(),
            role: RowRole::Trained,
            stratum: vec![],
            quantiles: pooled.quantiles.clone(),
            survival: pooled.survival,
            mean_conv: None,
            pred_conv: None,
        };
        let rows = vec![one_chain];
        let tsv = render_predictive_tsv_sections(
            &[],
            &[PredictiveSection {
                chain: ChainLabel::One(ChainIndex(0)),
                scenario: "fitted".to_string(),
                sweep: Vec::new(),
                condition: Conditioning::None,
                quantity: Quantity::Observation,
                treatment: TreatmentKind::Posterior,
                convergence: ConvergenceStatus::NotAssessed,
                n_draws: 16,
                rows: &rows,
            }],
        );
        let lines: Vec<&str> = tsv.trim_end().lines().collect();
        let hdr: Vec<&str> = lines[0].split('\t').collect();
        let cells: Vec<&str> = lines[1].split('\t').collect();
        for name in ["rhat_mean", "ess_mean", "rhat_pred", "ess_pred"] {
            let i = hdr.iter().position(|h| *h == name).unwrap();
            assert_eq!(cells[i], "", "`{name}` must be empty on a single-chain band");
        }
    }

    #[test]
    fn chain_label_renders_the_chain_number_and_pooled_as_all() {
        assert_eq!(ChainLabel::All.as_cell(), "all");
        assert_eq!(ChainLabel::One(ChainIndex(0)).as_cell(), "0");
        assert_eq!(ChainLabel::One(ChainIndex(7)).as_cell(), "7");
    }

    #[test]
    fn predictive_tsv_has_typed_axis_columns_and_one_row_per_cell() {
        let stream = StreamBands {
            source: "onset".into(),
            index_dims: vec!["patch".into()],
            per_chain: Vec::new(),
            rows: vec![
                bare_row(7.0, stratum(&[("patch", "Bo")]), vec![0.0, 1.0, 3.0, 6.0, 12.0]),
                bare_row(7.0, stratum(&[("patch", "Bombali")]), vec![0.0, 0.0, 1.0, 3.0, 7.0]),
            ],
        };
        let tsv = render_predictive_tsv_sections(
            &stream.index_dims,
            &[PredictiveSection {
                chain: ChainLabel::All,
                scenario: "fitted".to_string(),
                sweep: Vec::new(),
                condition: Conditioning::None,
                quantity: Quantity::Observation,
                treatment: TreatmentKind::Posterior,
                convergence: ConvergenceStatus::Reported { rhat_max: 1.01, ess_min: 420.0 },
                n_draws: 40,
                rows: &stream.rows,
            }],
        );
        let lines: Vec<&str> = tsv.trim_end().lines().collect();
        assert_eq!(lines[0],
            "scenario\ttime\tpatch\tcondition\torigin\tlead\ttreatment\trole\tquantity\tfit_rhat_max\tfit_ess_min\
             \trhat_mean\tess_mean\trhat_pred\tess_pred\tn_draws\tsurviving_mass\tn_particles\tn_live\tweights_reliable\tq05\tq25\tq50\tq75\tq95");
        assert_eq!(lines[1],
            "fitted\t7\tBo\tnone\t0\t7\tposterior\ttrained\tobservation\t1.0100\t420\t\t\t\t\t40\t1\t40\t40\t\t0\t1\t3\t6\t12");
        assert_eq!(lines[2],
            "fitted\t7\tBombali\tnone\t0\t7\tposterior\ttrained\tobservation\t1.0100\t420\t\t\t\t\t40\t1\t40\t40\t\t0\t0\t1\t3\t7");
        assert_eq!(lines.len(), 3, "header + one row per (time, stratum)");
    }

    #[test]
    fn predictive_tsv_national_series_unassessed_convergence_is_empty() {
        let stream = StreamBands {
            source: "cases".into(),
            index_dims: vec![],
            per_chain: Vec::new(),
            rows: vec![bare_row(1.0, vec![], vec![1.0, 2.0, 3.0, 4.0, 5.0])],
        };
        let tsv = render_predictive_tsv_sections(
            &stream.index_dims,
            &[PredictiveSection {
                chain: ChainLabel::All,
                scenario: "fitted".to_string(),
                sweep: Vec::new(),
                condition: Conditioning::None,
                quantity: Quantity::Observation,
                treatment: TreatmentKind::Posterior,
                convergence: ConvergenceStatus::NotAssessed,
                n_draws: 12,
                rows: &stream.rows,
            }],
        );
        let lines: Vec<&str> = tsv.trim_end().lines().collect();
        // No dim column; not-assessed rhat/ess are empty cells, not fabricated
        // values; n_draws is still carried. Scenario leads.
        assert_eq!(lines[0],
            "scenario\ttime\tcondition\torigin\tlead\ttreatment\trole\tquantity\tfit_rhat_max\tfit_ess_min\
             \trhat_mean\tess_mean\trhat_pred\tess_pred\tn_draws\tsurviving_mass\tn_particles\tn_live\tweights_reliable\tq05\tq25\tq50\tq75\tq95");
        assert_eq!(lines[1], "fitted\t1\tnone\t0\t1\tposterior\ttrained\tobservation\t\t\t\t\t\t\t12\t1\t40\t40\t\t1\t2\t3\t4\t5");
    }

    #[test]
    fn predictive_tsv_sweep_columns_lead_after_scenario_and_one_step_is_blank() {
        // Two free-forward sweep cells (k=8, k=12) plus a sweep-agnostic one-step
        // section: the `sweep:k` column follows `scenario`, free-forward rows carry
        // the cell's swept value, and the one-step rows leave it blank.
        let conv = ConvergenceStatus::Reported { rhat_max: 1.0, ess_min: 100.0 };
        let rows = vec![bare_row(7.0, vec![], vec![1.0, 2.0, 3.0, 4.0, 5.0])];
        let tsv = render_predictive_tsv_sections(
            &[],
            &[
                PredictiveSection {
                    chain: ChainLabel::All,
                    scenario: "fitted".to_string(),
                    sweep: vec![("k".to_string(), 8.0)],
                    condition: Conditioning::None,
                    quantity: Quantity::Observation,
                    treatment: TreatmentKind::Posterior,
                    convergence: conv,
                    n_draws: 10,
                    rows: &rows,
                },
                PredictiveSection {
                    chain: ChainLabel::All,
                    scenario: "fitted".to_string(),
                    sweep: vec![("k".to_string(), 12.0)],
                    condition: Conditioning::None,
                    quantity: Quantity::Observation,
                    treatment: TreatmentKind::Posterior,
                    convergence: conv,
                    n_draws: 10,
                    rows: &rows,
                },
                PredictiveSection {
                    chain: ChainLabel::All,
                    scenario: "fitted".to_string(),
                    sweep: Vec::new(), // one-step is sweep-agnostic
                    condition: Conditioning::Filter,
                    quantity: Quantity::Observation,
                    treatment: TreatmentKind::Posterior,
                    convergence: conv,
                    n_draws: 10,
                    rows: &rows,
                },
            ],
        );
        let lines: Vec<&str> = tsv.trim_end().lines().collect();
        assert_eq!(
            lines[0],
            "scenario\tsweep:k\ttime\tcondition\torigin\tlead\ttreatment\trole\tquantity\tfit_rhat_max\tfit_ess_min\
             \trhat_mean\tess_mean\trhat_pred\tess_pred\tn_draws\tsurviving_mass\tn_particles\tn_live\tweights_reliable\tq05\tq25\tq50\tq75\tq95",
            "sweep:k column follows scenario"
        );
        assert_eq!(lines[1],
            "fitted\t8\t7\tnone\t0\t7\tposterior\ttrained\tobservation\t1.0000\t100\t\t\t\t\t10\t1\t40\t40\t\t1\t2\t3\t4\t5");
        assert_eq!(lines[2],
            "fitted\t12\t7\tnone\t0\t7\tposterior\ttrained\tobservation\t1.0000\t100\t\t\t\t\t10\t1\t40\t40\t\t1\t2\t3\t4\t5");
        // One-step row: the sweep:k cell is blank (empty), not a fabricated value.
        assert_eq!(lines[3],
            "fitted\t\t7\tfilter\t0\t7\tposterior\ttrained\tobservation\t1.0000\t100\t\t\t\t\t10\t1\t40\t40\t\t1\t2\t3\t4\t5");
    }

    #[test]
    fn observed_tsv_renders_holes_as_empty_cells() {
        let rows = vec![
            ObservedRow { time: 1.0, stratum: stratum(&[("patch", "Bo")]), value: Some(3.0) },
            ObservedRow { time: 2.0, stratum: stratum(&[("patch", "Bo")]), value: None },
            ObservedRow { time: 1.0, stratum: stratum(&[("patch", "Bombali")]), value: Some(0.0) },
        ];
        let tsv = render_observed_tsv(&["patch".to_string()], &rows);
        let lines: Vec<&str> = tsv.trim_end().lines().collect();
        assert_eq!(lines[0], "time\tpatch\tvalue");
        assert_eq!(lines[1], "1\tBo\t3");
        assert_eq!(lines[2], "2\tBo\t", "a hole is an empty value cell, not 0");
        assert_eq!(lines[3], "1\tBombali\t0", "an observed zero is a 0, distinct from a hole");
    }

    #[test]
    fn treatment_and_condition_labels_are_legible() {
        assert_eq!(Conditioning::None.as_str(), "none");
        assert_eq!(TreatmentKind::Posterior.label(), "posterior");
        assert_eq!(TreatmentKind::PlugIn.label(), "plug_in");
        let point: IndexMap<String, f64> = [("beta".to_string(), 0.5)].into_iter().collect();
        let plug = PosteriorDraws::plug_in(point, 3, cb()).unwrap();
        assert_eq!(plug.treatment(), TreatmentKind::PlugIn);
        assert_eq!(plug.n_draws(), 3);
        assert_eq!(plug.convergence, ConvergenceStatus::NotAssessed);
        assert!(plug.keys().is_none(), "a point's copies carry no chain keys");
        assert!(PosteriorDraws::plug_in(IndexMap::new(), 0, cb()).is_err(), "no copies is refused");
    }

    #[test]
    fn posterior_draws_new_rejects_empty_cloud() {
        // #2/#3: an empty posterior cloud is unrepresentable — the only
        // constructor refuses it, so no NaN band can be built.
        let r = PosteriorDraws::new(
            vec![], "pgas".into(), Some(FitAlgorithm::Pgas), cb(),
            ConvergenceStatus::NotAssessed,
        );
        assert!(r.is_err(), "empty cloud must be rejected at construction");
        assert!(r.unwrap_err().contains("zero draws"));
    }

    #[test]
    fn point_estimate_fit_maps_to_plugin_treatment() {
        // The safety property, behaviourally: an optimizer fit can only ever
        // become a PlugIn treatment — never Posterior.
        let fit = FitResult::PointEstimate { method: Some(FitAlgorithm::If2), name: "scout".into(), backend: None };
        match fit.into_treatment() {
            ParamTreatment::Winner { method, name, .. } => {
                assert_eq!(method, FitAlgorithm::If2);
                assert_eq!(name, "scout");
            }
            other => panic!("an optimizer's point must become its winner, not {other:?}"),
        }
        // A sampler with no draws yet stays refused.
        let fit = FitResult::PointEstimate { method: Some(FitAlgorithm::Pgas), name: "pgas".into(), backend: None };
        assert!(matches!(fit.into_treatment(), ParamTreatment::PlugIn { .. }));
    }

    #[test]
    fn posterior_fit_maps_to_posterior_treatment() {
        let pd = PosteriorDraws::new(
            vec![IndexMap::from([("beta".to_string(), 0.5)])],
            "pgas".into(), Some(FitAlgorithm::Pgas), cb(),
            ConvergenceStatus::Reported { rhat_max: 1.02, ess_min: 300.0 },
        ).unwrap();
        match FitResult::Posterior(pd).into_treatment() {
            ParamTreatment::Posterior(d) => assert_eq!(d.n_draws(), 1),
            ParamTreatment::PlugIn { .. } | ParamTreatment::Winner { .. } => panic!("a posterior fit must keep its cloud"),
        }
    }

    #[test]
    fn index_dims_prefers_schema_then_leaf() {
        let schema = ObsSchema {
            dimensions: std::collections::BTreeMap::new(),
            streams: vec![crate::run_meta::StreamDescriptor {
                name: "onset".into(),
                index_dims: vec!["patch".into()],
                value_column: "onset".into(),
                value_kind: Some("count".into()),
                likelihood: "poisson".into(),
            }],
        };
        assert_eq!(index_dims_for(Some(&schema), "onset", &[]), vec!["patch".to_string()]);
        // Unknown stream falls back to the leaf dims.
        assert_eq!(index_dims_for(Some(&schema), "other", &["age".to_string()]), vec!["age".to_string()]);
        assert_eq!(index_dims_for(None, "onset", &["patch".to_string()]), vec!["patch".to_string()]);
    }

    /// gh#589: removing the snapshots predict added for the projection leaves
    /// every retained snapshot's state as it was and folds the removed
    /// intervals' flows forward, so the cumulative flow at a retained time is
    /// the same with or without the extras.
    #[test]
    fn dropping_extra_snapshots_folds_their_flows_into_the_next_one() {
        use sim::state::{Flows, FlowVec, IntState, RealState, Snapshot};
        let snap = |t: f64, s: i64, f: u64| Snapshot {
            t,
            int_state: IntState::from_vec(vec![s]),
            real_state: RealState::new(0),
            flows: Flows::Int(FlowVec::from_vec(vec![f]).counts),
        };
        let mut traj = sim::Trajectory::new();
        traj.snapshots = vec![
            snap(0.0, 10, 0),
            snap(1.0, 9, 1),
            snap(2.0, 7, 2), // extra
            snap(2.5, 6, 1), // extra
            snap(3.0, 5, 1),
            snap(4.0, 4, 1), // extra, after the last retained one within `keep`
        ];
        let out = declared_grid_replay(&traj, 6, &[2.0, 2.5, 4.0]);
        let got: Vec<(f64, i64, u64)> = out
            .snapshots
            .iter()
            .map(|s| (s.t, s.int_state.counts[0], s.flows.as_int()[0]))
            .collect();
        assert_eq!(got, vec![(0.0, 10, 0), (1.0, 9, 1), (3.0, 5, 4)]);
        let cum = |tr: &sim::Trajectory, t: f64| -> u64 {
            tr.snapshots.iter().take_while(|s| s.t <= t).map(|s| s.flows.as_int()[0]).sum()
        };
        for t in [0.0, 1.0, 3.0] {
            assert_eq!(cum(&out, t), cum(&traj, t), "cumulative flow at t = {t}");
        }
    }

    #[test]
    fn parse_origins_spec_handles_lists_ranges_dates_and_rejections() {
        let model_num = ir::Model {
            name: "num".into(),
            version: "0.3".into(),
            time_unit: "days".into(),
            description: None,
            origin: None,
            origin_rata_die: None,
            compartments: vec![],
            derived_compartments: vec![],
            transitions: vec![],
            noise_processes: vec![],
            ode_equations: vec![],
            time_functions: vec![],
            tables: vec![],
            interventions: vec![],
            observations: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: vec![],
            constants: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            initial_conditions: ir::model::InitialConditions::constants(std::iter::empty()),
            output: ir::model::OutputConfig {
                times: ir::model::OutputSchedule::AtTimes(vec![0.0]),
                trajectory: true,
                observations: false,
            },
            simulation: ir::model::SimulationConfig {
                t_start: 0.0,
                t_end: 100.0,
                dt: Some(1.0),
                rng_seed: None,
                integrator: Default::default(),
                t_start_anchor: None,
                t_end_anchor: None,
            },
            presets: vec![],
            model_structure: None,
            balance: None,
            identity_tracked_compartments: vec![],
            quantities: vec![],
            contrasts: vec![],
            lets: vec![],
        };
        let cal_num = ir::caltime::CalendarAxis::from_model(&model_num).unwrap();
        let times_num = crate::fit::forecast_plan::ModelTimes::of(&model_num);

        // Unsorted list sorts strictly ascending.
        let list = parse_origins_spec("44, 30, 37", &times_num, &cal_num).unwrap();
        assert_eq!(list, vec![(30.0, "30".into()), (37.0, "37".into()), (44.0, "44".into())]);

        // Range with bare step and duration step.
        let r1 = parse_origins_spec("21..35:7", &times_num, &cal_num).unwrap();
        let r2 = parse_origins_spec("21..=35:1 weeks", &times_num, &cal_num).unwrap();
        assert_eq!(r1, vec![(21.0, "21".into()), (28.0, "28".into()), (35.0, "35".into())]);
        assert_eq!(r1, r2);

        // Calendar-anchored date range.
        let mut model_cal = model_num.clone();
        model_cal.origin = Some("2020-01-01".into());
        let cal = ir::caltime::CalendarAxis::from_model(&model_cal).unwrap();
        let times_cal = crate::fit::forecast_plan::ModelTimes::of(&model_cal);
        let d_range = parse_origins_spec("2020-01-08..2020-01-22:7 days", &times_cal, &cal).unwrap();
        assert_eq!(
            d_range,
            vec![
                (7.0, "2020-01-08".into()),
                (14.0, "2020-01-15".into()),
                (21.0, "2020-01-22".into()),
            ]
        );

        // Error rejections.
        assert!(parse_origins_spec("", &times_num, &cal_num).is_err());
        assert!(parse_origins_spec("30,30", &times_num, &cal_num).is_err());
        assert!(parse_origins_spec("40..20:7", &times_num, &cal_num).is_err());
        assert!(parse_origins_spec("20..40:0", &times_num, &cal_num).is_err());
    }
}
