//! Drawing each chain's starting parameter vector under a starts rule.
//!
//! [`draw_chain_starts`] dispatches on a [`ChainStarts`] rule: the bare
//! spread rules go to the transform-aware builders in [`crate::fit::init`],
//! the sourced rules read their file, and every rule returns the same
//! [`DrawnStarts`] shape — one [`ChainStart`] per chain, each carrying an
//! [`InitSource`] tag saying which draw produced it. A sourced rule's handle
//! is resolved once, before the run's identity is taken, by
//! [`resolve_starts`], which also folds the source's *content* into the
//! run's lineage so rewriting a file in place re-keys the run.
//!
//! The seam between parameter resolution and chain initialization is the
//! [`ChainStart::values`] map: it only contains parameters in
//! `resolved.estimate_set`. Every loader builds the map by iterating that
//! set — there is no way to ask "what's the starting value for `gamma`?"
//! when `gamma` is fixed, so the starts rule does not override a fixed value.
//!
//! The starts themselves are recorded by [`write_chain_starts_tsv`], the one
//! writer of `chain_starts.tsv`; every multi-chain sampler calls it.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use sim::inference::prior::{Density, Prior};
use sim::inference::types::EstimatedParam;

use score::convergence::ChainIndex;
use sim::rng::StatefulRng;

use crate::util::derive_chain_seed;

use super::layout::{ChainVector, EstimatedSpec, GridPoint, ParameterLayout};
use super::starts::{ChainStarts, Point, Spread, StartAncestry};

/// Provenance carried from a `from_fit` source run into the new run's starts.
#[derive(Debug, Clone)]
pub struct FromFitSourceMeta {
    /// Handle as written by the user (`@scout`, run-id prefix, etc.).
    pub handle: String,
    /// Root stage-1 fit's `run_id` hex string (propagated from source's
    /// `fit_state.toml` `root_fit_id`, or immediate source `run_id` when source
    /// is stage 1).
    pub root_fit_id: String,
    /// Effective start-independence ancestry inherited from the source fit.
    pub ancestry: StartAncestry,
    /// Source method name (`"if2"`, `"nl-sbplx"`, `"nl-bobyqa"`, `"nl-lbfgs"`).
    pub source_method: String,
    /// Concise informational summary of the source fit's stored convergence
    /// verdict (D3(a): `from_fit` validates structurally only).
    pub source_convergence_summary: String,
}

/// Summary of `from_fit` candidate ranking and selection for startup notes and
/// `fit_state.toml` provenance (Revisions #4 & #7).
#[derive(Debug, Clone)]
pub struct FromFitSelectionInfo {
    pub handle: String,
    pub source_method: String,
    pub source_convergence_summary: String,
    pub total_rows: usize,
    pub dropped_non_finite: usize,
    pub eligible_before_dedup: usize,
    pub eligible_after_dedup: usize,
    pub distinct_origins: bool,
    pub requested_top: Option<usize>,
    pub effective_k: usize,
    pub n_chains: usize,
    pub n_exact: usize,
    pub n_jittered: usize,
    pub jitter_sd: f64,
    /// Selected candidates' log-likelihoods in ranked `0..effective_k` order.
    pub selected_logliks: Vec<f64>,
    /// Selected candidates' clean-eval standard errors (IF2 sources only; empty
    /// for deterministic `nl-*` sources).
    pub selected_ses: Vec<f64>,
}

/// Per-chain provenance tag. Stored on each [`ChainStart`] and rendered
/// into `run.json`'s `init_provenance.chains[i][param].source` by the
/// profile runner.
///
/// Each variant carries enough information to identify the specific
/// draw: the seed for stochastic samplers, the row index + path for
/// file-based draws.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InitSource {
    /// Every chain at the starts `[estimate]` writes (`starts = "single"`).
    WrittenStart,
    /// Per-chain uniform random draw within parameter bounds
    /// (`starts = "uniform"`).
    UniformDraw { seed: u64 },
    /// Per-chain Stan-style draw: i.i.d. `Uniform(-2, 2)` on the
    /// unconstrained scale, squashed and mapped into bounds
    /// (`starts = "uniform_unconstrained"`).
    UnconstrainedDraw { seed: u64 },
    /// One stratum of an LHS layout.
    LhsCell { row: usize },
    /// Per-chain draw from a parameter's prior (or bounds-uniform fall-back
    /// when it has none).
    PriorDraw { seed: u64 },
    /// One row of a posterior draws TSV.
    PosteriorRow { row: usize, path: PathBuf },
    /// Chain end point inherited from a stored optimizer or IF2 fit (`from_fit`).
    FitChain {
        source_chain: usize,
        origin: String,
        jittered: bool,
        path: PathBuf,
    },
    /// Per-cell end point inherited from a stored profile invocation (`from_profile`).
    ProfilePoint {
        source_run_id: String,
        source_start: u32,
        origin: String,
        jittered: bool,
    },
    /// Row `row` (0-based) of an analyst-supplied start-points TSV.
    TableRow { row: usize, path: PathBuf },
    /// All chains at the point estimate a stored fit's `fit_state.toml`
    /// records.
    MlePoint { path: PathBuf },
    /// All chains at a hand-written flat params TOML.
    ParamsPoint { path: PathBuf },
}

impl InitSource {
    /// Stable string tag for one-line / column-oriented provenance.
    pub fn tag(&self) -> &'static str {
        match self {
            InitSource::WrittenStart    => "written_start",
            InitSource::UniformDraw{..} => "uniform_draw",
            InitSource::UnconstrainedDraw{..} => "unconstrained_draw",
            InitSource::LhsCell{..}     => "lhs_cell",
            InitSource::PriorDraw{..}   => "prior_draw",
            InitSource::PosteriorRow{..}=> "posterior_row",
            InitSource::FitChain{..}    => "fit_chain",
            InitSource::ProfilePoint{..}=> "profile_point",
            InitSource::TableRow{..}    => "table_row",
            InitSource::MlePoint{..}    => "mle_point",
            InitSource::ParamsPoint{..} => "params_point",
        }
    }
}

/// One chain's starting point. Domain is restricted to
/// `resolved.estimate_set` — fixed parameters are not in this map.
#[derive(Debug, Clone)]
pub struct ChainStart {
    pub chain_id: usize,
    /// Plain zero-based integer stage-1 origin id (`"0"`, `"1"`, …). `"0"` for
    /// point-start fits and `from_fit` runs descending from a point-start fit;
    /// passed through unchanged across chained `from_fit` stages.
    pub origin: String,
    /// Immediate parent chain id in the source fit for `from_fit` runs;
    /// `None` for non-`from_fit` runs.
    pub parent_chain: Option<usize>,
    /// Parameter name → starting value. Keys = `resolved.estimate_set`
    /// exactly (loaders guarantee this).
    pub values:   HashMap<String, f64>,
    pub source:   InitSource,
}

/// How many starts a chain is drawn before it is refused. One draw under a
/// spread rule can be unlucky; refusing only after this many independent
/// draws have all failed makes it much less likely that a refusal reflects
/// one unlucky draw. A point rule has nothing to redraw and gets one.
pub const MAX_START_ATTEMPTS: usize = 10;

/// What to say when no chain could be started: the reason and the remedies.
/// The aggregate errors of PGAS, PMMH and IF2 for this one failure all
/// append it, so the three give the same explanation.
///
/// A start whose projected mean sits several standard deviations from the
/// observed counts leaves no particle with appreciable weight, and that
/// standardised distance grows with the square root of the population: a
/// relative error that is harmless at ten thousand people is fatal at a
/// million. The remedies follow from it: start somewhere the filter can
/// score, or give the filter more particles. Widening the bounds is named as
/// the thing that does not help, because the
/// drawing rules map their draws through the bounds, so a wider range makes an
/// unscoreable start more likely, not less.
pub const UNSCOREABLE_START_ADVICE: &str =
    "A start whose projected mean sits several standard deviations from the \
     observed counts leaves no particle with appreciable weight, and that \
     standardised distance grows with the square root of the population — so a \
     relative error that is harmless at ten thousand people is fatal at a \
     million. Start every chain at the declared values (`starts = \"single\"`), \
     draw the starts from the priors (`starts = \"from_prior\"`), or raise \
     `particles`. Note that widening the parameter bounds widens the range the \
     starts are drawn from, so it makes this refusal more likely, not less.";

/// A start the filter could not score, kept so `chain_starts.tsv` says how
/// many starts were tried and why each was dropped.
#[derive(Debug, Clone)]
pub struct RejectedStart {
    pub chain_id: usize,
    /// 0-based attempt index; the accepted start's attempt is one past the
    /// last rejection.
    pub attempt: usize,
    pub values: HashMap<String, f64>,
    /// Why the filter (or the sampler's first sweep) refused it.
    pub reason: String,
    /// The ESS the filter reached before refusing, when it measured one.
    pub ess: Option<f64>,
}

/// The full set of chain starts produced by [`draw_chain_starts`], plus the
/// attempts a retry rejected on the way to them.
#[derive(Debug, Clone)]
pub struct DrawnStarts {
    /// Length = `n_chains` requested: the start each chain ran from (or was
    /// refused at, when every attempt failed).
    pub starts: Vec<ChainStart>,
    /// The rule that produced these starts.
    pub rule: ChainStarts,
    /// Effective start-independence ancestry (`Independent`, `PointShared`,
    /// `UnknownExternal`), propagated from the source fit under `from_fit`.
    pub ancestry: StartAncestry,
    /// Root stage-1 fit run id inherited via `from_fit` (`None` for stage-1 runs).
    pub root_fit_id: Option<String>,
    /// Candidate selection summary and IF2 source `loglik`/`se` metadata for
    /// `from_fit` runs.
    pub from_fit_info: Option<FromFitSelectionInfo>,
    /// Every start a retry rejected, in (chain, attempt) order.
    pub rejected: Vec<RejectedStart>,
    /// Chains whose last attempt was refused too — they did not run.
    pub refused: Vec<usize>,
    /// `(chain, reason)` for chains that started from their accepted start
    /// and were skipped before the end (IF2's particle-filter degeneracy
    /// watchdog), so the fit's results do not include them. Empty until the
    /// run reports them ([`DrawnStarts::with_skipped`]).
    pub skipped: Vec<(usize, String)>,
}

/// Does a rule admit a fresh draw for one chain? Point rules, analyst-ordered
/// `from_table`, and zero-jitter `from_fit` do not; every drawing spread rule
/// (and positive-jitter `from_fit` for its jittered offspring) does.
pub fn can_redraw(rule: &ChainStarts) -> bool {
    match rule {
        ChainStarts::Point(_) | ChainStarts::Spread(Spread::FromTable { .. }) => false,
        ChainStarts::Spread(
            Spread::FromFit { jitter, .. } | Spread::FromProfile { jitter, .. },
        ) => jitter.is_some_and(|j| !j.is_zero()),
        ChainStarts::Spread(Spread::Uniform)
        | ChainStarts::Spread(Spread::Lhs)
        | ChainStarts::Spread(Spread::UniformUnconstrained)
        | ChainStarts::Spread(Spread::FromPrior)
        | ChainStarts::Spread(Spread::FromPosterior { .. }) => true,
    }
}

/// Does a rule key each parameter and chain independently via
/// [`super::init::start_rng`]?
pub(crate) fn is_keyed_rule(rule: &ChainStarts) -> bool {
    matches!(
        rule,
        ChainStarts::Spread(
            Spread::Uniform | Spread::UniformUnconstrained | Spread::FromPrior
        )
    )
}

/// The outcome of redrawing a single chain after a filter or trajectory
/// refusal: the new accepted start plus any intermediate draws refused by
/// `CompiledModel::check_params` during that redraw (recorded in
/// `chain_starts.tsv`).
#[derive(Debug, Clone)]
pub struct RedrawnStart {
    pub start: ChainStart,
    pub rejected: Vec<RejectedStart>,
}

/// A fresh, independent start for `chain_id` under the same rule: attempt
/// `attempt` (1-based; 0 is the original draw) of the bounded retry.
///
/// For keyed rules (`uniform`, `uniform_unconstrained`, `from_prior`), only
/// `chain_id` is drawn at `(filter_attempt = attempt, check_attempt, off_end_attempt)`,
/// so retrying one chain never touches or alters any other chain. For `lhs`
/// and `from_posterior`, the rule is re-run at a seed derived from
/// `(seed, attempt)` and this chain's slot is taken. Any intermediate draws
/// refused by `CompiledModel::check_params` are returned in
/// [`RedrawnStart::rejected`] so callers record them in `chain_starts.tsv`.
pub fn redraw_chain_start(
    ctx: &StartContext<'_>,
    starts: &ResolvedStarts,
    n_chains: usize,
    chain_id: usize,
    seed: u64,
    attempt: usize,
) -> Result<RedrawnStart, InitError> {
    if is_keyed_rule(&starts.rule) {
        return redraw_keyed_chain_start(ctx, &starts.rule, chain_id, seed, attempt);
    }
    if let ChainStarts::Spread(Spread::FromFit { top, jitter, distinct_origins, .. }) = &starts.rule {
        let source = starts.source.as_ref().ok_or_else(|| InitError::Unresolved {
            rule: starts.rule.spelled(),
        })?;
        let jitter_sd = jitter.map(|j| j.value()).unwrap_or(0.0);
        let (all, _, _, _) = draw_from_fit(
            ctx.layout.estimated(),
            source,
            *top,
            jitter_sd,
            *distinct_origins,
            n_chains,
            seed,
            attempt,
            0,
        )?;
        let mut cs = all.into_iter().nth(chain_id).ok_or_else(|| InitError::Unresolved {
            rule: starts.rule.spelled(),
        })?;
        cs.chain_id = chain_id;
        return Ok(RedrawnStart { start: cs, rejected: Vec::new() });
    }
    let seed_k = seed ^ (attempt as u64).wrapping_mul(0xa24b_aed4_963e_e407);
    let fresh = draw_chain_starts(ctx, starts, n_chains, seed_k)?;
    let rejected: Vec<RejectedStart> = fresh
        .rejected
        .into_iter()
        .filter(|r| r.chain_id == chain_id)
        .collect();
    let mut cs = fresh.starts.into_iter().nth(chain_id).ok_or(InitError::Unresolved {
        rule: starts.rule.spelled(),
    })?;
    cs.chain_id = chain_id;
    Ok(RedrawnStart { start: cs, rejected })
}

impl DrawnStarts {
    /// The starts as first drawn, with no retry yet.
    pub fn fresh(starts: Vec<ChainStart>, rule: ChainStarts) -> Self {
        let ancestry = StartAncestry::of_rule(&rule);
        DrawnStarts {
            starts,
            rule,
            ancestry,
            root_fit_id: None,
            from_fit_info: None,
            rejected: Vec::new(),
            refused: Vec::new(),
            skipped: Vec::new(),
        }
    }

    /// Per-chain `origin` strings in `0..starts.len()` order.
    pub fn origins(&self) -> Vec<String> {
        self.starts.iter().map(|s| s.origin.clone()).collect()
    }

    /// Per-chain immediate `parent_chain` strings (`""` when not inherited) in
    /// `0..starts.len()` order; empty when no chain has a parent.
    pub fn parent_chains(&self) -> Vec<String> {
        if self.starts.iter().all(|s| s.parent_chain.is_none()) {
            return Vec::new();
        }
        self.starts
            .iter()
            .map(|s| s.parent_chain.map(|p| p.to_string()).unwrap_or_default())
            .collect()
    }

    /// Record the chains the run skipped after they started, so
    /// `chain_starts.tsv` marks each `skipped` instead of `accepted`.
    pub fn with_skipped(mut self, skipped: Vec<(usize, String)>) -> Self {
        self.skipped = skipped;
        self
    }

    /// Fold a retry's outcome in: `accepted[c]` replaces chain `c`'s start
    /// when a redraw was taken, `rejected` appends every filter-rejected
    /// attempt (shifting attempt numbers after any `check_params`-rejected
    /// attempts already recorded), and `refused` names the chains whose last
    /// attempt failed too.
    pub fn with_retry_outcome(
        mut self,
        accepted: Vec<Option<ChainStart>>,
        rejected: Vec<RejectedStart>,
        refused: Vec<usize>,
    ) -> Self {
        let mut prior_counts: HashMap<usize, usize> = HashMap::new();
        for r in &self.rejected {
            *prior_counts.entry(r.chain_id).or_insert(0) += 1;
        }
        for (chain_id, cs) in accepted.into_iter().enumerate() {
            if let Some(cs) = cs {
                if let Some(slot) = self.starts.get_mut(chain_id) {
                    *slot = cs;
                }
            }
        }
        for mut r in rejected {
            let slot = prior_counts.entry(r.chain_id).or_insert(0);
            r.attempt = *slot;
            *slot += 1;
            self.rejected.push(r);
        }
        self.rejected.sort_by_key(|r| (r.chain_id, r.attempt));
        self.refused = refused;
        self
    }

    /// How many attempts chain `chain_id` took before its start was accepted
    /// (or refused): the rejected count for that chain.
    pub fn attempts_before(&self, chain_id: usize) -> usize {
        self.rejected.iter().filter(|r| r.chain_id == chain_id).count()
    }

    /// Per-chain `EstimatedParam` lists via `layout`.
    pub fn to_estimated_params(&self, layout: &ParameterLayout) -> Result<Vec<Vec<EstimatedParam>>, String> {
        self.starts
            .iter()
            .map(|cs| layout.estimated_params_for(cs).map_err(|e| e.to_string()))
            .collect()
    }

    /// Per-chain complete [`ChainVector`]s via `layout` at `point`.
    pub fn instantiate_all(
        &self,
        layout: &ParameterLayout,
        point: &GridPoint,
    ) -> Result<Vec<ChainVector>, String> {
        self.starts
            .iter()
            .map(|cs| layout.instantiate(cs, point).map_err(|e| e.to_string()))
            .collect()
    }
}

/// Errors specific to chain-start drawing. Returned by
/// [`draw_chain_starts`] and the per-variant loaders.
///
/// A parameter missing from a `from_mle` or `from_params` source, or with no
/// sampleable prior under `from_prior`, is drawn uniformly within its bounds
/// by those loaders, with a warning, and is not an error. `from_posterior` is
/// the exception: a draws source that cannot bind an estimated parameter
/// (missing column or unparseable cell) is an [`InitError::SchemaMismatch`].
#[derive(Debug)]
pub enum InitError {
    /// A path argument doesn't point at a readable file or directory.
    UnknownSource { path: PathBuf },
    /// A loader rejected its source because the file shape didn't
    /// match the variant's expected schema. The `expected` slice
    /// names the schema (e.g. `"flat params toml"`); `msg` is the
    /// loader's diagnostic.
    SchemaMismatch {
        path:     PathBuf,
        expected: &'static str,
        msg:      String,
    },
    /// `from_prior` was requested but at least one parameter had no
    /// sampleable prior and no bounds for the uniform fall-back. Lists
    /// the offending parameter names.
    NoPriorAndNoBounds { params: Vec<String> },
    /// `uniform`, `lhs` or `uniform_unconstrained` was asked to spread chains
    /// over a parameter whose search box has an infinite end: there is no
    /// interval to draw within. Lists `name [lo, hi]` per parameter.
    NoFiniteBox { params: Vec<String> },
    /// A rule that requires written `[estimate.<p>] start = X` values
    /// (`single`, or `from_mle` / `from_params` when the source omits a
    /// parameter) found one or more parameters without one.
    MissingWrittenStart { rule: String, params: Vec<String> },
    /// An inherited `from_fit` source endpoint lies outside the target
    /// parameter's resolved bounds. Exact copies are refused rather than
    /// silently clipped.
    IncompatibleBounds {
        param: String,
        source_chain: usize,
        value: f64,
        lo: f64,
        hi: f64,
    },
    /// A chain's realised parameter vector failed `CompiledModel::check_params`
    /// (e.g. a non-positive Fourier period) under a non-redrawable rule or
    /// after exhausting `MAX_START_ATTEMPTS` redraws.
    InvalidParams { chain_id: usize, msg: String },
    /// A sourced rule reached the draw without its source resolved — a
    /// wiring bug ([`resolve_starts`] must run first), never user input.
    Unresolved { rule: String },
    /// I/O error reading a source file.
    Io { path: PathBuf, msg: String },
}

impl std::fmt::Display for InitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InitError::UnknownSource { path } => write!(
                f, "starts source `{}` does not exist", path.display()),
            InitError::SchemaMismatch { path, expected, msg } => write!(
                f, "starts source `{}` does not look like a {}: {}",
                path.display(), expected, msg),
            InitError::NoPriorAndNoBounds { params } => write!(
                f,
                "starts = \"from_prior\" requires either a prior or finite bounds on \
                 every estimated parameter; the following have neither: {}",
                params.join(", ")),
            InitError::NoFiniteBox { params } => write!(
                f,
                "this rule draws each chain's start within a finite box, \
                 and these parameters have no finite one: {}. Give them a start box \
                 (`starts = [lo, hi]` in [estimate], which does not wall the search) or \
                 bounds (`bounds = [lo, hi]` in [estimate] or `in [lo, hi]` in the model), \
                 or choose a different --starts rule: `from_prior` draws from each parameter's prior, \
                 `from_table` reads a start-points TSV, `single` starts every chain at the written starts.",
                params.join(", ")),
            InitError::MissingWrittenStart { rule, params } => {
                let first = params.first().map(String::as_str).unwrap_or("p");
                if rule == "single" {
                    write!(
                        f,
                        "starts = \"single\" begins every chain at the written starts, and these \
                         parameters have none: {}.\n  Write `start = X` in [estimate.{first}], or \
                         use a rule that draws each start: `starts = \"uniform_unconstrained\"` or \
                         `starts = \"from_prior\"`.",
                        params.join(", ")
                    )
                } else {
                    write!(
                        f,
                        "starts = {rule} omits parameter(s) with no written start: {}.\n  \
                         Write `start = X` in [estimate.{first}], or add them to the source.",
                        params.join(", ")
                    )
                }
            }
            InitError::IncompatibleBounds { param, source_chain, value, lo, hi } => write!(
                f,
                "from_fit source chain {source_chain} has `{param}` = {value}, outside the \
                 target fit's resolved bounds [{lo}, {hi}]. Exact inherited endpoints are \
                 refused rather than silently clipped; widen the target bounds or choose \
                 a compatible source fit."
            ),
            InitError::InvalidParams { chain_id, msg } => write!(
                f, "chain {chain_id}: invalid parameter values at start: {msg}"),
            InitError::Unresolved { rule } => write!(
                f, "internal: starts rule `{rule}` reached the draw with its source \
                    unresolved (resolve_starts must run first)"),
            InitError::Io { path, msg } => write!(
                f, "cannot read `{}`: {}", path.display(), msg),
        }
    }
}

impl std::error::Error for InitError {}

// ─── Source resolution ───────────────────────────────────────────────────────

/// A sourced rule's handle, resolved to the file it reads and what the run's
/// identity holds of it.
#[derive(Clone)]
pub struct ResolvedSource {
    /// The file the draw reads: `fit_state.toml` (`from_mle`), `draws.tsv`
    /// (`from_posterior`), `chain_evaluations.tsv`/`chain_results.tsv`
    /// (`from_fit`), or the params TOML (`from_params`). For a stored
    /// run, the copy of its file read through the store.
    pub file: PathBuf,
    /// The copies of the stored run's files `file` is among, kept for as long
    /// as the source is; `None` for a loose file.
    pub _copies: Option<std::sync::Arc<crate::fit_store::RunFiles>>,
    /// What the run's identity holds of the source: the part of the stored
    /// run's file the starts are read from, or a loose file's bytes.
    pub input: crate::fit_store::StartInput,
    /// Source run provenance for `from_fit` (`root_fit_id`, `ancestry`,
    /// informational convergence status). `None` for all other rules.
    pub from_fit_meta: Option<FromFitSourceMeta>,
}

impl std::fmt::Debug for ResolvedSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedSource").field("file", &self.file).finish_non_exhaustive()
    }
}

impl ResolvedSource {
    /// The stored run the source was read from: its run id, when the handle
    /// named one.
    pub fn run_id(&self) -> Option<String> {
        match &self.input {
            crate::fit_store::StartInput::Run { source } => Some(source.id().key().to_hex()),
            _ => None,
        }
    }

    /// The text the starts are read from. For a loose file, the bytes the
    /// run's identity holds, so a file rewritten after it was keyed does not
    /// change the starts; for a stored run, the copy of its file in `file`.
    #[expect(clippy::disallowed_methods, reason = "reads `draws.tsv` in a `fit_store::RunFiles` copy of the source run, which the identity names as a `Dep`")]
    fn text(&self) -> Result<String, InitError> {
        let bytes = match &self.input {
            crate::fit_store::StartInput::File { file } => file.bytes(),
            _ => {
                if !self.file.is_file() {
                    return Err(InitError::UnknownSource { path: self.file.clone() });
                }
                std::fs::read(&self.file)
                    .map_err(|e| InitError::Io { path: self.file.clone(), msg: e.to_string() })?
            }
        };
        String::from_utf8(bytes)
            .map_err(|e| InitError::Io { path: self.file.clone(), msg: e.to_string() })
    }
}

/// A starts rule with its source, if any, resolved.
#[derive(Debug, Clone)]
pub struct ResolvedStarts {
    pub rule: ChainStarts,
    pub source: Option<ResolvedSource>,
}

impl ResolvedStarts {
    /// A bare rule, which has nothing to resolve.
    pub fn bare(rule: ChainStarts) -> Self {
        ResolvedStarts { rule, source: None }
    }

    /// A sourced rule bound directly to a loose file — the test seam, and the
    /// shape [`resolve_starts`] produces for a file-shaped handle. The file's
    /// bytes are what the run's identity holds of it.
    #[expect(clippy::disallowed_methods, reason = "reads the start file a `from_params` or `from_posterior` rule names, whose bytes the run's identity then holds as `StartInput::File`")]
    pub fn from_file(rule: ChainStarts, file: PathBuf) -> Result<Self, String> {
        let bytes = std::fs::read(&file)
            .map_err(|e| format!("starts = {}: cannot read `{}`: {e}", rule.spelled(), file.display()))?;
        let ext = file.extension().and_then(|e| e.to_str()).unwrap_or("tsv").to_string();
        let content = store::Hashed::new(
            <crate::camdl_store::Table as store::Content>::from_bytes(&bytes).map_err(|e| e.to_string())?,
        );
        let input = crate::fit_store::StartInput::File { file: crate::fit_store::InputFile { ext, content } };
        Ok(ResolvedStarts {
            rule,
            source: Some(ResolvedSource { file, _copies: None, input, from_fit_meta: None }),
        })
    }
}

/// The part of a fit's `fit_state.toml` a `from_mle` start reads: its
/// `start_values` table, as canonical JSON, so a summary field written beside
/// it does not change what the starts depend on.
pub fn start_values_part(fit_state: &[u8]) -> Result<Vec<u8>, String> {
    let text = std::str::from_utf8(fit_state).map_err(|e| format!("fit_state.toml: {e}"))?;
    let doc: toml::Table = text.parse().map_err(|e| format!("fit_state.toml: {e}"))?;
    let values = doc.get("start_values").cloned().unwrap_or(toml::Value::Table(toml::Table::new()));
    let json = serde_json::to_value(&values).map_err(|e| e.to_string())?;
    serde_json::to_vec(&crate::canonical_json::canonical(&json)).map_err(|e| e.to_string())
}

/// `--allow-nonconverged-source` lifts the refusal of a `from_mle` or
/// `from_posterior` source whose verdict is not converged; on any other rule
/// it would change nothing, so it is refused. `run` names what starts from
/// `rule` (`"fit"`, `"profile"`).
pub fn refuse_inert_allow_nonconverged(rule: &ChainStarts, run: &str) -> Result<(), String> {
    if matches!(rule, ChainStarts::Point(Point::FromMle { .. })
                    | ChainStarts::Spread(Spread::FromPosterior { .. })) {
        return Ok(());
    }
    if matches!(rule, ChainStarts::Spread(Spread::FromFit { .. } | Spread::FromProfile { .. })) {
        let tag = rule.tag();
        return Err(format!(
            "--allow-nonconverged-source lifts the convergence refusal on `from_mle` or \
             `from_posterior`, and this {run} starts from `{tag}`, which performs \
             structural validation only (unconverged stage-1 scouts are accepted by \
             default), so the flag would change nothing. Drop the flag."
        ));
    }
    Err(format!(
        "--allow-nonconverged-source lifts the refusal of a `from_mle` or `from_posterior` \
         source whose stored verdict is not converged, and this {run} starts from `{}`, which \
         has no such verdict, so the flag would change nothing. Drop the flag.",
        rule.tag()))
}

/// Resolve a rule's handle: `from_params` names a flat
/// params TOML directly; `from_posterior` names a draws TSV directly or a
/// stored fit run that wrote one; `from_mle` names a stored fit run and reads
/// the point estimate its `fit_state.toml` records. A fit handle (`@label`, a
/// run-id prefix or a run's folder) is resolved in `store`, which is the
/// command's one root; a `fit.toml` never names a run, and is refused with
/// the runs it has produced listed. `store` is `None` when the command has no
/// run store, and a fit handle is then refused.
///
/// A fit source whose stored verdict is not converged is refused unless
/// `allow_nonconverged`.
#[allow(clippy::result_large_err)] // the store's error carries the paths a person acts on, returned once
pub fn resolve_starts(
    rule: &ChainStarts,
    allow_nonconverged: bool,
    store: Option<&store::Store>,
) -> Result<ResolvedStarts, String> {
    let handle = match rule {
        ChainStarts::Point(Point::FromParams { path })
        | ChainStarts::Spread(Spread::FromTable { path }) => {
            return ResolvedStarts::from_file(rule.clone(), path.clone());
        }
        ChainStarts::Spread(Spread::FromProfile { .. }) => {
            return Err(
                "`from_profile` matches per-cell focal values of a stored `camdl profile` \
                 invocation and applies to `camdl profile` only; for `camdl fit run`, use \
                 `from_fit`"
                    .to_string(),
            );
        }
        ChainStarts::Spread(Spread::FromPosterior { source, .. })
        | ChainStarts::Spread(Spread::FromFit { source, .. })
        | ChainStarts::Point(Point::FromMle { source }) => source.0.clone(),
        _ => return Ok(ResolvedStarts::bare(rule.clone())),
    };
    // A draws TSV named directly. With a chain subset it is judged by the
    // selected chains' own R̂; a whole file carries no verdict.
    if matches!(rule, ChainStarts::Spread(Spread::FromPosterior { .. }))
        && handle.ends_with(".tsv")
    {
        if let Some(subset) = rule.chains() {
            super::gating::check_subset_converged(Path::new(&handle), subset, &handle, allow_nonconverged)?;
        }
        return ResolvedStarts::from_file(rule.clone(), PathBuf::from(&handle));
    }
    let spelled = rule.spelled();
    let store = store.ok_or_else(|| {
        format!("starts = {spelled}: `{handle}` names a stored fit, and this command reads no run store")
    })?;
    let run = crate::fit_store::resolve_run(store, &handle).map_err(|e| format!("starts = {spelled}: {e}"))?;
    let files = std::sync::Arc::new(
        crate::fit_store::RunFiles::of(&run).map_err(|e| format!("starts = {spelled}: {e}"))?,
    );
    let leaf = files.path().to_path_buf();
    if matches!(rule, ChainStarts::Spread(Spread::FromFit { .. })) {
        use crate::run_meta::FitAlgorithm;
        let state = super::state::FitState::load_input(&leaf.to_string_lossy())
            .map_err(|e| format!("starts = {spelled}: cannot read its fit_state.toml: {e}"))?;
        let artifact = match super::methods::parse_algorithm(&state.method) {
            Some(FitAlgorithm::If2) => "chain_evaluations.tsv",
            Some(FitAlgorithm::NlSbplx | FitAlgorithm::NlBobyqa | FitAlgorithm::NlLbfgs) => {
                "chain_results.tsv"
            }
            Some(FitAlgorithm::Pgas | FitAlgorithm::Pmmh | FitAlgorithm::Mh) => {
                return Err(format!(
                    "from_fit = \"{handle}\" names a `{}` fit, a posterior sampler. \
                     Start from its posterior cloud with `starts = {{ from_posterior = \"{handle}\" }}` \
                     (`--starts from_posterior={handle}`), or point `from_fit` at an optimizer/IF2 fit \
                     (if2, nl-sbplx, nl-bobyqa, nl-lbfgs).",
                    state.method
                ));
            }
            None => {
                return Err(format!(
                    "from_fit = \"{handle}\" names a `{}` fit, which is not a supported optimizer/IF2 \
                     method (expected if2, nl-sbplx, nl-bobyqa, or nl-lbfgs).",
                    state.method
                ));
            }
        };
        let file = leaf.join(artifact);
        if !file.is_file() {
            return Err(format!(
                "starts = {spelled}: {handle} holds no {artifact}; cannot rank source chains"
            ));
        }
        // D3(a): structural validation only; record source convergence status
        // purely for the informational startup note.
        let source_convergence_summary = match super::gating::source_verdict(&leaf, &handle) {
            Ok(None) => "passed its convergence gate (or not assessed)".to_string(),
            Ok(Some(_)) => "did not pass its convergence gate (normal for a stage-1 scout)".to_string(),
            Err(_) => "convergence status unavailable".to_string(),
        };
        let source_run_id = run.id().key().to_hex();
        let root_fit_id = state
            .root_fit_id
            .clone()
            .unwrap_or_else(|| source_run_id.clone());
        let ancestry = state.effective_ancestry();
        let dep = run
            .dep(artifact)
            .map_err(|e| format!("starts = {spelled}: {e}"))?;
        return Ok(ResolvedStarts {
            rule: rule.clone(),
            source: Some(ResolvedSource {
                file,
                _copies: Some(files),
                input: crate::fit_store::StartInput::Run { source: dep },
                from_fit_meta: Some(FromFitSourceMeta {
                    handle,
                    root_fit_id,
                    ancestry,
                    source_method: state.method,
                    source_convergence_summary,
                }),
            }),
        });
    }
    if matches!(rule, ChainStarts::Point(Point::FromMle { .. })) {
        let method = super::state::FitState::load_input(&leaf.to_string_lossy())
            .map(|s| s.method)
            .map_err(|e| format!("starts = {spelled}: cannot read its fit_state.toml: {e}"))?;
        refuse_sampler_as_mle_source(&method, &handle)?;
    }
    // A chain subset is judged by its own R̂, in place of the whole run's
    // stored verdict (which a multimodal source fails by construction).
    match rule.chains() {
        Some(subset) => super::gating::check_subset_converged(
            &leaf.join("draws.tsv"), subset, &handle, allow_nonconverged)?,
        None => super::gating::check_source_converged(&leaf, &handle, allow_nonconverged)?,
    }
    let (file, artifact) = match rule {
        ChainStarts::Spread(Spread::FromPosterior { .. }) => (leaf.join("draws.tsv"), "draws.tsv"),
        _ => (leaf.join("fit_state.toml"), "fit_state.toml"),
    };
    if !file.is_file() {
        return Err(format!(
            "starts = {spelled}: {handle} holds no {artifact} — an optimizer-only method writes no \
             posterior cloud; use `from_mle` for its point estimate"
        ));
    }
    let dep = match rule {
        ChainStarts::Point(Point::FromMle { .. }) => run.dep_part("fit_state.toml", "start_values", |b| {
            start_values_part(b).map_err(|why| store::Error::Parse { what: "fit_state.toml".into(), why })
        }),
        _ => run.dep(artifact),
    }
    .map_err(|e| format!("starts = {spelled}: {e}"))?;
    Ok(ResolvedStarts {
        rule: rule.clone(),
        source: Some(ResolvedSource {
            file,
            _copies: Some(files),
            input: crate::fit_store::StartInput::Run { source: dep },
            from_fit_meta: None,
        }),
    })
}

/// `from_mle` starts from a fit's point estimate, and a posterior sampler
/// (pgas, pmmh, mh) writes none: its `fit_state.toml` `start_values` is one
/// visited state — for PGAS the sweep with the highest complete-data
/// log-likelihood, for PMMH/MH the draw maximising log-likelihood plus the
/// natural-scale log prior — not a maximum-likelihood estimate. Refused with
/// the rule that does read a sampler, `from_posterior`. Shared by `fit run`
/// and `camdl profile`.
pub fn refuse_sampler_as_mle_source(method: &str, handle: &str) -> Result<(), String> {
    use crate::run_meta::FitAlgorithm;
    match super::methods::parse_algorithm(method) {
        Some(FitAlgorithm::Pgas | FitAlgorithm::Pmmh | FitAlgorithm::Mh) => Err(format!(
            "from_mle = \"{handle}\" names a `{method}` fit, a posterior sampler, which \
             writes no maximum-likelihood estimate: the point it stores is one visited \
             state. Start from its posterior with `starts = {{ from_posterior = \"{handle}\" }}` \
             (`--starts from_posterior={handle}`), or from_mle an optimizer fit (if2, nl-*)."
        )),
        _ => Ok(()),
    }
}

// ─── Context and entry point ─────────────────────────────────────────────────

/// What the draw needs beyond the rule: the parameter layout (fixed,
/// estimated, and swept sets), the start-box drawing specs, the resolved
/// priors (fit-toml over model), and optionally the compiled model for
/// `check_params` validation when `layout.swept()` is empty (`fit run`,
/// `fit starts`).
pub struct StartContext<'a> {
    pub layout: &'a ParameterLayout,
    /// Start-drawing specs: each parameter's effective draw box (`starts` if
    /// written, else resolved `bounds`) and effective [`StartScale`]. Used by
    /// box-spreading rules (`lhs`, `uniform`, `uniform_unconstrained`) and
    /// `from_prior`'s uniform fallback for parameters without a prior.
    pub draw_specs: &'a [super::init::StartDrawSpec],
    pub priors: &'a [(String, Prior)],
    /// When `Some(compiled)` (and `layout.swept().is_empty()`), each chain's
    /// instantiated [`ChainVector`] is checked via `CompiledModel::check_params`
    /// inside [`draw_chain_starts`]. Redrawable rules redraw up to
    /// [`MAX_START_ATTEMPTS`] times and record rejected attempts; non-redrawable
    /// rules refuse immediately.
    pub check_model: Option<&'a sim::CompiledModel>,
}

/// Whether the rule drew this chain's start rather than reading a user-given
/// value.
fn is_drawn(cs: &ChainStart) -> bool {
    match cs.source {
        InitSource::UniformDraw { .. }
        | InitSource::UnconstrainedDraw { .. }
        | InitSource::LhsCell { .. }
        | InitSource::PriorDraw { .. } => true,
        InitSource::FitChain { jittered, .. }
        | InitSource::ProfilePoint { jittered, .. } => jittered,
        InitSource::WrittenStart
        | InitSource::PosteriorRow { .. }
        | InitSource::TableRow { .. }
        | InitSource::MlePoint { .. }
        | InitSource::ParamsPoint { .. } => false,
    }
}

/// Whether any estimated value of `cs` is within rounding of an end of its
/// domain ([`sim::inference::types::Transform::within_rounding_of_an_end`]).
fn within_rounding_of_an_end(base_specs: &[EstimatedSpec], cs: &ChainStart) -> bool {
    base_specs.iter().any(|spec| {
        cs.values.get(&spec.name).is_some_and(|&v| spec.transform.within_rounding_of_an_end(v))
    })
}

/// Draw one parameter value and, if it lands `within_rounding_of_an_end` of
/// its search transform, redraw that single parameter up to
/// [`MAX_START_ATTEMPTS`] times with `off_end_attempt = 1..=MAX_START_ATTEMPTS`.
///
/// Parameterized by `draw_at_attempt: impl FnMut(usize) -> f64` so retry tests
/// can inject boundary draws (`u == 0.0`) directly without searching over seeds.
pub(crate) fn draw_param_off_ends(
    search_transform: &sim::inference::types::Transform,
    mut draw_at_attempt: impl FnMut(usize) -> f64,
) -> f64 {
    let mut val = draw_at_attempt(0);
    for off_end_attempt in 1..=MAX_START_ATTEMPTS {
        if !search_transform.within_rounding_of_an_end(val) {
            break;
        }
        val = draw_at_attempt(off_end_attempt);
    }
    val
}

/// Seed salt for the redraw of an unkeyed (`lhs`) drawn start that landed on a
/// bound, distinct from [`redraw_chain_start`]'s so the two retries never
/// share a draw.
const OFF_THE_ENDS_SALT: u64 = 0x5851_f42d_4c95_7f2d;

/// Seed salt for the redraw of an unkeyed (`lhs`, `from_posterior`) chain whose
/// start failed `CompiledModel::check_params`, distinct from both
/// [`OFF_THE_ENDS_SALT`] and [`redraw_chain_start`]'s salt.
const CHECK_PARAMS_SALT: u64 = 0x9e37_79b9_7f4a_7c15;

/// Validated prior/box lookup for `from_prior`, built once per draw call.
struct PreparedFromPrior<'a> {
    priors_by_name: HashMap<&'a str, &'a Prior>,
    no_prior_names: Vec<String>,
}

fn prepare_from_prior<'a>(
    base_specs: &'a [EstimatedSpec],
    draw_specs: &'a [super::init::StartDrawSpec],
    priors: &'a [(String, Prior)],
) -> Result<PreparedFromPrior<'a>, InitError> {
    let draw_by_name: HashMap<&str, &super::init::StartDrawSpec> =
        draw_specs.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut no_prior_names = Vec::new();
    let mut no_prior_no_bounds = Vec::new();
    let mut priors_by_name: HashMap<&'a str, &'a Prior> = HashMap::new();
    for spec in base_specs {
        let name = spec.name.as_str();
        let sampleable = priors
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p)
            .filter(|p| !matches!(p, Prior::Fixed(Density::Flat)) && !p.is_hierarchical());
        match sampleable {
            Some(p) => {
                priors_by_name.insert(name, p);
            }
            None => {
                no_prior_names.push(spec.name.clone());
                let draw_box = draw_by_name
                    .get(name)
                    .map(|s| s.draw_bounds)
                    .unwrap_or_else(|| spec.bounds());
                if !draw_box.0.is_finite() || !draw_box.1.is_finite() {
                    no_prior_no_bounds.push(spec.name.clone());
                }
            }
        }
    }
    if !no_prior_no_bounds.is_empty() {
        return Err(InitError::NoPriorAndNoBounds {
            params: no_prior_no_bounds,
        });
    }
    Ok(PreparedFromPrior { priors_by_name, no_prior_names })
}

/// Draw one parameter for `from_prior` at `(seed, chain_id, filter_attempt,
/// check_attempt, off_end_attempt)`.
#[allow(clippy::too_many_arguments)]
fn draw_from_prior_one_param(
    base_spec: &EstimatedSpec,
    draw_spec: Option<&super::init::StartDrawSpec>,
    prior: Option<&Prior>,
    seed: u64,
    chain_id: usize,
    filter_attempt: usize,
    check_attempt: usize,
    off_end_attempt: usize,
    box_fallbacks: &mut Vec<String>,
) -> f64 {
    let name = base_spec.name.as_str();
    let mut rng = super::init::start_rng(
        "from_prior",
        seed,
        name,
        chain_id,
        filter_attempt,
        check_attempt,
        off_end_attempt,
    );
    if let Some(prior) = prior {
        let (lo, hi) = base_spec.bounds();
        let drawn = (0..MAX_PRIOR_BOX_REDRAWS)
            .map(|_| sample_prior_natural(prior, &mut rng, None))
            .find(|x| (lo..=hi).contains(x));
        match drawn {
            Some(x) => x,
            None => {
                if !box_fallbacks.contains(&base_spec.name) {
                    box_fallbacks.push(base_spec.name.clone());
                }
                // Exhausted prior rejection falls back inside the parameter's
                // search box without consulting `starts` / `start_scale`
                // (those are ignored for parameters with a sampleable prior).
                lo + rng.uniform() * (hi - lo)
            }
        }
    } else if let Some(ds) = draw_spec {
        let (lo, hi) = ds.draw_bounds;
        super::init::map_unit_to_box(lo, hi, ds.scale, rng.uniform())
    } else {
        let (lo, hi) = base_spec.bounds();
        lo + rng.uniform() * (hi - lo)
    }
}

/// Draw one chain for a keyed rule (`uniform`, `uniform_unconstrained`, or
/// `from_prior`) at `(filter_attempt, check_attempt)`, applying per-parameter
/// off-end redraws when `apply_off_end_redraw` is true.
#[allow(clippy::too_many_arguments)]
fn draw_keyed_chain(
    ctx: &StartContext<'_>,
    rule: &ChainStarts,
    prepared_prior: Option<&PreparedFromPrior<'_>>,
    chain_id: usize,
    seed: u64,
    filter_attempt: usize,
    check_attempt: usize,
    apply_off_end_redraw: bool,
    box_fallbacks: &mut Vec<String>,
) -> Result<ChainStart, InitError> {
    let base_specs = ctx.layout.estimated();
    let draw_by_name: HashMap<&str, &super::init::StartDrawSpec> =
        ctx.draw_specs.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut values = HashMap::with_capacity(base_specs.len());
    let source = match rule {
        ChainStarts::Spread(Spread::Uniform) => {
            for base in base_specs {
                let ds = draw_by_name.get(base.name.as_str()).copied().ok_or_else(|| {
                    InitError::Unresolved { rule: rule.spelled() }
                })?;
                let val = if apply_off_end_redraw {
                    draw_param_off_ends(&base.transform, |e| {
                        super::init::draw_param_uniform(
                            ds, seed, chain_id, filter_attempt, check_attempt, e,
                        )
                    })
                } else {
                    super::init::draw_param_uniform(
                        ds, seed, chain_id, filter_attempt, check_attempt, 0,
                    )
                };
                values.insert(base.name.clone(), val);
            }
            InitSource::UniformDraw { seed: derive_chain_seed(seed, chain_id) }
        }
        ChainStarts::Spread(Spread::UniformUnconstrained) => {
            for base in base_specs {
                let ds = draw_by_name.get(base.name.as_str()).copied().ok_or_else(|| {
                    InitError::Unresolved { rule: rule.spelled() }
                })?;
                let val = if apply_off_end_redraw {
                    draw_param_off_ends(&base.transform, |e| {
                        super::init::draw_param_uniform_unconstrained(
                            ds, seed, chain_id, filter_attempt, check_attempt, e,
                        )
                    })
                } else {
                    super::init::draw_param_uniform_unconstrained(
                        ds, seed, chain_id, filter_attempt, check_attempt, 0,
                    )
                };
                values.insert(base.name.clone(), val);
            }
            InitSource::UnconstrainedDraw { seed: derive_chain_seed(seed, chain_id) }
        }
        ChainStarts::Spread(Spread::FromPrior) => {
            let prep = prepared_prior.expect("prepared_prior built for from_prior");
            for base in base_specs {
                let ds = draw_by_name.get(base.name.as_str()).copied();
                let prior = prep.priors_by_name.get(base.name.as_str()).copied();
                let val = if apply_off_end_redraw {
                    draw_param_off_ends(&base.transform, |e| {
                        draw_from_prior_one_param(
                            base,
                            ds,
                            prior,
                            seed,
                            chain_id,
                            filter_attempt,
                            check_attempt,
                            e,
                            box_fallbacks,
                        )
                    })
                } else {
                    draw_from_prior_one_param(
                        base,
                        ds,
                        prior,
                        seed,
                        chain_id,
                        filter_attempt,
                        check_attempt,
                        0,
                        box_fallbacks,
                    )
                };
                values.insert(base.name.clone(), val);
            }
            InitSource::PriorDraw { seed: derive_chain_seed(seed, chain_id) }
        }
        _ => unreachable!("draw_keyed_chain called only for keyed rules"),
    };
    Ok(ChainStart {
        chain_id,
        origin: chain_id.to_string(),
        parent_chain: None,
        values,
        source,
    })
}

/// Draw one chain under a keyed rule at `filter_attempt`, applying
/// per-parameter off-end redraws and retrying the chain on
/// `CompiledModel::check_params` failure up to [`MAX_START_ATTEMPTS`] times.
/// Returns the accepted start and every `check_params`-refused attempt so both
/// initial draws and filter-failure redraws record them in `chain_starts.tsv`.
#[allow(clippy::too_many_arguments)]
fn draw_keyed_chain_checked(
    ctx: &StartContext<'_>,
    rule: &ChainStarts,
    prepared_prior: Option<&PreparedFromPrior<'_>>,
    chain_id: usize,
    seed: u64,
    filter_attempt: usize,
    box_fallbacks: &mut Vec<String>,
) -> Result<RedrawnStart, InitError> {
    let check_model = ctx.check_model.filter(|_| ctx.layout.swept().is_empty());
    let empty_grid = GridPoint::empty();
    let mut rejected = Vec::new();
    let mut check_attempt = 0usize;
    loop {
        let cs = draw_keyed_chain(
            ctx,
            rule,
            prepared_prior,
            chain_id,
            seed,
            filter_attempt,
            check_attempt,
            true,
            box_fallbacks,
        )?;
        let Some(compiled) = check_model else {
            return Ok(RedrawnStart { start: cs, rejected });
        };
        let vec = ctx
            .layout
            .instantiate(&cs, &empty_grid)
            .map_err(|e| InitError::InvalidParams { chain_id, msg: e.to_string() })?;
        match compiled.check_params(vec.as_slice()) {
            Ok(()) => return Ok(RedrawnStart { start: cs, rejected }),
            Err(err) => {
                let reason = err.to_string();
                if check_attempt + 1 >= MAX_START_ATTEMPTS {
                    return Err(InitError::InvalidParams { chain_id, msg: reason });
                }
                rejected.push(RejectedStart {
                    chain_id,
                    attempt: check_attempt,
                    values: cs.values,
                    reason,
                    ess: None,
                });
                check_attempt += 1;
            }
        }
    }
}

/// Redraw a single chain under a keyed rule at `filter_attempt >= 1`, including
/// per-parameter off-end redraws and `check_params` validation.
fn redraw_keyed_chain_start(
    ctx: &StartContext<'_>,
    rule: &ChainStarts,
    chain_id: usize,
    seed: u64,
    filter_attempt: usize,
) -> Result<RedrawnStart, InitError> {
    if matches!(rule, ChainStarts::Spread(Spread::Uniform | Spread::UniformUnconstrained)) {
        refuse_spread_without_finite_box(ctx.draw_specs)?;
    }
    let prepared_prior = if matches!(rule, ChainStarts::Spread(Spread::FromPrior)) {
        Some(prepare_from_prior(ctx.layout.estimated(), ctx.draw_specs, ctx.priors)?)
    } else {
        None
    };
    let mut box_fallbacks = Vec::new();
    draw_keyed_chain_checked(
        ctx,
        rule,
        prepared_prior.as_ref(),
        chain_id,
        seed,
        filter_attempt,
        &mut box_fallbacks,
    )
}

/// Draw `n_chains` starts under `starts`.
///
/// Every rule operates uniformly at any `n_chains >= 1` (no 1-chain base-point
/// fallback). For keyed rules (`uniform_unconstrained`, `uniform`, `from_prior`),
/// each parameter of each chain draws from its own keyed stream and any
/// off-end redraw moves only that single parameter; `check_params` retries
/// redraw only the failing chain at `check_attempt = 1..MAX_START_ATTEMPTS`.
/// For unkeyed rules (`lhs`, `from_posterior`), off-end and `check_params`
/// retries use the derived-seed whole-design path. Non-redrawable rules
/// (`single`, `from_table`, `from_mle`, `from_params`) never redraw off ends
/// and refuse `check_params` failures immediately.
pub fn draw_chain_starts(
    ctx: &StartContext<'_>,
    starts: &ResolvedStarts,
    n_chains: usize,
    seed: u64,
) -> Result<DrawnStarts, InitError> {
    if is_keyed_rule(&starts.rule) {
        return draw_keyed_chain_starts(ctx, &starts.rule, n_chains, seed);
    }

    let mut drawn = draw_chain_starts_once(ctx, starts, n_chains, seed)?;
    let base_specs = ctx.layout.estimated();

    let redraw_off_ends = |chain_id: usize, initial: ChainStart, base_seed: u64| -> Result<ChainStart, InitError> {
        let mut cs = initial;
        for attempt in 1..=MAX_START_ATTEMPTS {
            if !(is_drawn(&cs) && within_rounding_of_an_end(base_specs, &cs)) {
                break;
            }
            let seed_k = base_seed ^ (attempt as u64).wrapping_mul(OFF_THE_ENDS_SALT);
            let fresh = draw_chain_starts_once(ctx, starts, n_chains, seed_k)?;
            if let Some(next_cs) = fresh.starts.into_iter().nth(chain_id) {
                cs = ChainStart { chain_id, ..next_cs };
            }
        }
        Ok(cs)
    };

    for chain_id in 0..drawn.starts.len() {
        let initial = drawn.starts[chain_id].clone();
        drawn.starts[chain_id] = redraw_off_ends(chain_id, initial, seed)?;
    }

    if let Some(compiled) = ctx.check_model.filter(|_| ctx.layout.swept().is_empty()) {
        let redrawable = can_redraw(&starts.rule);
        let empty_grid = GridPoint::empty();
        for chain_id in 0..drawn.starts.len() {
            let mut attempt = 0usize;
            loop {
                let cs = &drawn.starts[chain_id];
                let vec = ctx
                    .layout
                    .instantiate(cs, &empty_grid)
                    .map_err(|e| InitError::InvalidParams { chain_id, msg: e.to_string() })?;
                match compiled.check_params(vec.as_slice()) {
                    Ok(()) => break,
                    Err(err) => {
                        let reason = err.to_string();
                        if !redrawable || attempt + 1 >= MAX_START_ATTEMPTS {
                            return Err(InitError::InvalidParams { chain_id, msg: reason });
                        }
                        drawn.rejected.push(RejectedStart {
                            chain_id,
                            attempt,
                            values: cs.values.clone(),
                            reason,
                            ess: None,
                        });
                        attempt += 1;
                        let seed_k = seed ^ (attempt as u64).wrapping_mul(CHECK_PARAMS_SALT);
                        let fresh = draw_chain_starts_once(ctx, starts, n_chains, seed_k)?;
                        let next_cs = fresh
                            .starts
                            .into_iter()
                            .nth(chain_id)
                            .ok_or_else(|| InitError::Unresolved { rule: starts.rule.spelled() })?;
                        drawn.starts[chain_id] = redraw_off_ends(
                            chain_id,
                            ChainStart { chain_id, ..next_cs },
                            seed_k,
                        )?;
                    }
                }
            }
        }
        drawn.rejected.sort_by_key(|r| (r.chain_id, r.attempt));
    }

    Ok(drawn)
}

/// Draw `n_chains` starts for a keyed rule (`uniform`, `uniform_unconstrained`,
/// `from_prior`) with per-parameter off-end redraws and single-chain
/// `check_params` retries.
fn draw_keyed_chain_starts(
    ctx: &StartContext<'_>,
    rule: &ChainStarts,
    n_chains: usize,
    seed: u64,
) -> Result<DrawnStarts, InitError> {
    if n_chains == 0 {
        return Ok(DrawnStarts::fresh(Vec::new(), rule.clone()));
    }
    if matches!(rule, ChainStarts::Spread(Spread::Uniform | Spread::UniformUnconstrained)) {
        refuse_spread_without_finite_box(ctx.draw_specs)?;
    }
    let prepared_prior = if matches!(rule, ChainStarts::Spread(Spread::FromPrior)) {
        let prep = prepare_from_prior(ctx.layout.estimated(), ctx.draw_specs, ctx.priors)?;
        if !prep.no_prior_names.is_empty() {
            crate::out::detached().say(format_args!(
                "{w} starts = \"from_prior\": no sampleable prior for \
                 {}; drawing those parameter(s) uniformly within their bounds instead. \
                 Declare a `~ <dist>` prior in the model or a `prior = {{ ... }}` in \
                 [estimate] to draw them from one.",
                prep.no_prior_names.join(", "),
                w = crate::out::paint::warning_tag(),
            ));
        }
        Some(prep)
    } else {
        None
    };

    let mut box_fallbacks: Vec<String> = Vec::new();
    let mut chain_starts: Vec<ChainStart> = Vec::with_capacity(n_chains);
    let mut rejected: Vec<RejectedStart> = Vec::new();

    for chain_id in 0..n_chains {
        let drawn = draw_keyed_chain_checked(
            ctx,
            rule,
            prepared_prior.as_ref(),
            chain_id,
            seed,
            0,
            &mut box_fallbacks,
        )?;
        chain_starts.push(drawn.start);
        rejected.extend(drawn.rejected);
    }

    if !box_fallbacks.is_empty() {
        crate::out::detached().say(format_args!(
            "{w} starts = \"from_prior\": {} draws from the prior \
             of {} all fell outside the search bounds; drew uniformly within the bounds \
             instead. The prior puts almost no mass inside the bounds — check that they \
             agree.",
            MAX_PRIOR_BOX_REDRAWS,
            box_fallbacks.join(", "),
            w = crate::out::paint::warning_tag(),
        ));
    }

    rejected.sort_by_key(|r| (r.chain_id, r.attempt));
    Ok(DrawnStarts {
        starts: chain_starts,
        rule: rule.clone(),
        ancestry: StartAncestry::of_rule(rule),
        root_fit_id: None,
        from_fit_info: None,
        rejected,
        refused: Vec::new(),
        skipped: Vec::new(),
    })
}

/// One draw of `n_chains` starts under `starts`, without off-end or
/// `check_params` redraws (attempt `(0, 0, 0)` for keyed rules).
fn draw_chain_starts_once(
    ctx: &StartContext<'_>,
    starts: &ResolvedStarts,
    n_chains: usize,
    seed: u64,
) -> Result<DrawnStarts, InitError> {
    let rule = starts.rule.clone();
    if n_chains == 0 {
        return Ok(DrawnStarts::fresh(Vec::new(), rule));
    }
    let source = || -> Result<&ResolvedSource, InitError> {
        starts
            .source
            .as_ref()
            .ok_or_else(|| InitError::Unresolved { rule: rule.spelled() })
    };
    if matches!(
        rule,
        ChainStarts::Spread(Spread::Uniform | Spread::Lhs | Spread::UniformUnconstrained)
    ) {
        refuse_spread_without_finite_box(ctx.draw_specs)?;
    }
    let base_specs = ctx.layout.estimated();
    let drawn = match &rule {
        ChainStarts::Point(Point::Declared) => {
            draw_single(base_specs, n_chains)?
        }
        ChainStarts::Spread(Spread::Uniform) | ChainStarts::Spread(Spread::UniformUnconstrained) => {
            let mut box_fallbacks = Vec::new();
            let mut starts = Vec::with_capacity(n_chains);
            for chain_id in 0..n_chains {
                starts.push(draw_keyed_chain(
                    ctx,
                    &rule,
                    None,
                    chain_id,
                    seed,
                    0,
                    0,
                    false,
                    &mut box_fallbacks,
                )?);
            }
            starts
        }
        ChainStarts::Spread(Spread::Lhs) => {
            from_maps(
                super::init::build_lhs_chain_starts(ctx.draw_specs, n_chains, seed),
                |chain_id| InitSource::LhsCell { row: chain_id },
            )
        }
        ChainStarts::Spread(Spread::FromPrior) => {
            let prep = prepare_from_prior(base_specs, ctx.draw_specs, ctx.priors)?;
            let mut box_fallbacks = Vec::new();
            let mut starts = Vec::with_capacity(n_chains);
            for chain_id in 0..n_chains {
                starts.push(draw_keyed_chain(
                    ctx,
                    &rule,
                    Some(&prep),
                    chain_id,
                    seed,
                    0,
                    0,
                    false,
                    &mut box_fallbacks,
                )?);
            }
            starts
        }
        ChainStarts::Spread(Spread::FromPosterior { chains, .. }) => {
            let source = source()?;
            draw_from_posterior(base_specs, &source.file, &source.text()?, chains.as_ref(), n_chains, seed)?
        }
        ChainStarts::Spread(Spread::FromFit { top, jitter, distinct_origins, .. }) => {
            let source = source()?;
            let (starts, ancestry, root_fit_id, info) = draw_from_fit(
                base_specs,
                source,
                *top,
                jitter.map(|j| j.value()).unwrap_or(0.0),
                *distinct_origins,
                n_chains,
                seed,
                0,
                0,
            )?;
            let mut out = DrawnStarts::fresh(starts, rule);
            out.ancestry = ancestry;
            out.root_fit_id = root_fit_id;
            out.from_fit_info = Some(info);
            return Ok(out);
        }
        ChainStarts::Spread(Spread::FromProfile { .. }) => {
            return Err(InitError::Unresolved { rule: rule.spelled() });
        }
        ChainStarts::Spread(Spread::FromTable { .. }) => {
            let source = source()?;
            draw_from_table(base_specs, &source.file, &source.text()?, n_chains)?
        }
        ChainStarts::Point(Point::FromMle { .. }) => {
            draw_from_mle(base_specs, &source()?.file, n_chains)?
        }
        ChainStarts::Point(Point::FromParams { .. }) => {
            let source = source()?;
            draw_from_params(base_specs, &source.file, &source.text()?, n_chains)?
        }
    };
    Ok(DrawnStarts::fresh(drawn, rule))
}

/// Refuse a box-spreading rule over a parameter with no box to spread in: a
/// search box with an infinite end, whatever its transform (an unbounded
/// `real` or `instant` on `(−∞, ∞)`, or a positive kind on `[0, ∞)`).
fn refuse_spread_without_finite_box(
    draw_specs: &[super::init::StartDrawSpec],
) -> Result<(), InitError> {
    let params: Vec<String> = draw_specs
        .iter()
        .filter(|s| !(s.draw_bounds.0.is_finite() && s.draw_bounds.1.is_finite()))
        .map(|s| format!("`{}` [{}, {}]", s.name, s.draw_bounds.0, s.draw_bounds.1))
        .collect();
    if params.is_empty() {
        Ok(())
    } else {
        Err(InitError::NoFiniteBox { params })
    }
}

/// Lift per-chain value maps into `ChainStart`s.
fn from_maps(
    per_chain: Vec<HashMap<String, f64>>,
    source: impl Fn(usize) -> InitSource,
) -> Vec<ChainStart> {
    per_chain
        .into_iter()
        .enumerate()
        .map(|(chain_id, values)| ChainStart {
            chain_id,
            origin: chain_id.to_string(),
            parent_chain: None,
            values,
            source: source(chain_id),
        })
        .collect()
}

fn draw_single(base_specs: &[EstimatedSpec], n_chains: usize) -> Result<Vec<ChainStart>, InitError> {
    let missing: Vec<String> = base_specs
        .iter()
        .filter(|s| s.written_start.is_none())
        .map(|s| s.name.clone())
        .collect();
    if !missing.is_empty() {
        return Err(InitError::MissingWrittenStart {
            rule: "single".to_string(),
            params: missing,
        });
    }
    let base: HashMap<String, f64> = base_specs
        .iter()
        .map(|s| (s.name.clone(), s.written_start.expect("checked above")))
        .collect();
    Ok((0..n_chains)
        .map(|chain_id| ChainStart {
            chain_id,
            origin: "0".to_string(),
            parent_chain: None,
            values: base.clone(),
            source: InitSource::WrittenStart,
        })
        .collect())
}

// ─── Sourced rules ───────────────────────────────────────────────────────────

/// How many prior draws `from_prior` tries for one parameter before falling
/// back to a uniform draw within the search box.
const MAX_PRIOR_BOX_REDRAWS: usize = 10_000;

/// One natural-scale draw from `prior`, built from [`StatefulRng`]'s uniform
/// and normal draws ([`sample_gamma_shape_rate`] for the gamma and beta
/// densities).
///
/// `base` is the resolver-set base value, returned for the two priors that
/// cannot be drawn from: a flat prior and a hierarchical one.
pub(crate) fn sample_prior_natural(prior: &Prior, rng: &mut StatefulRng, base: Option<f64>) -> f64 {
    match prior {
        Prior::Fixed(Density::Flat) => base.unwrap_or(0.0),
        Prior::Fixed(Density::Uniform { lower, upper }) => {
            lower + rng.uniform() * (upper - lower)
        }
        Prior::Fixed(Density::Normal { mean, sd }) => {
            mean + sd * rng.normal()
        }
        Prior::Fixed(Density::TransformedNormal { mean, sd }) => {
            // Log-normal: Normal(mu, sigma) on the log scale.
            let z = mean + sd * rng.normal();
            z.exp()
        }
        Prior::Fixed(Density::HalfNormal { sigma }) => {
            // |Normal(0, sigma)|.
            (sigma * rng.normal()).abs()
        }
        Prior::Fixed(Density::Beta { alpha, beta }) => {
            // Beta(α, β) = X / (X + Y), X ~ Gamma(α, 1), Y ~ Gamma(β, 1).
            let x = sample_gamma_shape_rate(rng, *alpha, 1.0);
            let y = sample_gamma_shape_rate(rng, *beta,  1.0);
            x / (x + y)
        }
        Prior::Fixed(Density::Gamma { shape, rate }) => {
            sample_gamma_shape_rate(rng, *shape, *rate)
        }
        Prior::Fixed(Density::Exponential { rate }) => {
            // Inverse-CDF: -ln(U) / rate.
            -(1.0 - rng.uniform()).ln() / rate
        }
        Prior::Fixed(Density::LogUniform { lower, upper }) => {
            // Uniform on the log scale, exponentiated.
            let (ll, lu) = (lower.ln(), upper.ln());
            (ll + rng.uniform() * (lu - ll)).exp()
        }
        Prior::Fixed(Density::TruncatedNormal { mean, sd, lower, upper }) => {
            // Exact inverse-CDF draw inside [lower, upper] — no rejection.
            use sim::inference::{normal_cdf, normal_quantile};
            let a = normal_cdf((lower - mean) / sd);
            let b = normal_cdf((upper - mean) / sd);
            let q = a + rng.uniform() * (b - a);
            (mean + sd * normal_quantile(q)).clamp(*lower, *upper)
        }
        // `draw_from_prior` routes hierarchical priors to the bounds
        // fall-back before reaching here.
        Prior::Hierarchical(_) => base.unwrap_or(1.0),
    }
}

/// Marsaglia & Tsang's Gamma sampler (G. Marsaglia and W. W. Tsang, "A simple
/// method for generating gamma variables", ACM Transactions on Mathematical
/// Software 26(3):363–372, 2000, doi:10.1145/358407.358414): a
/// squeeze-and-rejection loop on a cubed scaled normal draw for shape ≥ 1, and
/// `Gamma(s) = U^(1/s) · Gamma(s+1)` for shape < 1. The result is divided by
/// `rate`.
fn sample_gamma_shape_rate(rng: &mut StatefulRng, shape: f64, rate: f64) -> f64 {
    if shape < 1.0 {
        // Recursive boost: Gamma(α, r) = U^(1/α) · Gamma(α+1, r).
        let u: f64 = {
            let x = rng.uniform();
            if x <= 0.0 { f64::MIN_POSITIVE } else { x }
        };
        return u.powf(1.0 / shape) * sample_gamma_shape_rate(rng, shape + 1.0, rate);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = rng.normal();
        let v = 1.0 + c * x;
        if v <= 0.0 { continue; }
        let v3 = v * v * v;
        let u = rng.uniform();
        if u < 1.0 - 0.0331 * x.powi(4)
            || u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln())
        {
            return d * v3 / rate;
        }
    }
}

/// Parse and validate every estimated parameter's column from an already-split
/// TSV table. Refuses missing columns and unparseable or non-finite cells up
/// front so an error in any row is surfaced regardless of which rows are used.
fn parse_estimate_tsv_rows<'a>(
    base_specs: &'a [EstimatedSpec],
    path: &Path,
    header: &[String],
    rows: &[Vec<String>],
    expected_label: &'static str,
) -> Result<(Vec<&'a String>, Vec<Vec<f64>>), InitError> {
    let col_for: HashMap<&str, usize> = header
        .iter()
        .enumerate()
        .map(|(i, h)| (h.as_str(), i))
        .collect();
    let missing: Vec<String> = base_specs
        .iter()
        .map(|s| &s.name)
        .filter(|n| !col_for.contains_key(n.as_str()))
        .cloned()
        .collect();
    if !missing.is_empty() {
        let expected_cols: Vec<&str> = base_specs.iter().map(|s| s.name.as_str()).collect();
        return Err(InitError::SchemaMismatch {
            path: path.to_path_buf(),
            expected: expected_label,
            msg: format!(
                "missing column(s): {} — the {} must have one column per estimated parameter ({}). \
                 Present columns: {}.",
                missing.join(", "),
                expected_label,
                expected_cols.join(", "),
                header.join(", "),
            ),
        });
    }
    let names: Vec<&String> = base_specs.iter().map(|s| &s.name).collect();
    let mut parsed: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
    for (r, row) in rows.iter().enumerate() {
        let mut vals = Vec::with_capacity(names.len());
        for name in &names {
            let col = col_for[name.as_str()];
            let cell = row.get(col).map(String::as_str).unwrap_or("");
            let v = cell.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| {
                InitError::SchemaMismatch {
                    path: path.to_path_buf(),
                    expected: expected_label,
                    msg: format!(
                        "column `{}` row {} has value `{}` that does not parse as a finite number",
                        name,
                        r + 1,
                        cell,
                    ),
                }
            })?;
            vals.push(v);
        }
        parsed.push(vals);
    }
    Ok((names, parsed))
}

/// `from_table`: one row per chain from an analyst-supplied TSV of start
/// points, with the identity map — chain `i` starts at row `i` (0-based, no
/// shuffle and no silent replacement). Refuses tables with fewer rows than
/// chains, missing columns, non-numeric cells, or values outside a parameter's
/// resolved bounds.
fn draw_from_table(
    base_specs: &[EstimatedSpec],
    path: &Path,
    text: &str,
    n_chains: usize,
) -> Result<Vec<ChainStart>, InitError> {
    let path = path.to_path_buf();
    let (header, rows) = parse_tsv(&path, text)?;
    if rows.is_empty() {
        return Err(InitError::SchemaMismatch {
            path: path.clone(),
            expected: "start-points TSV with at least one row",
            msg: "file has a header but no data rows".into(),
        });
    }
    let (names, parsed) =
        parse_estimate_tsv_rows(base_specs, &path, &header, &rows, "start-points TSV")?;
    if parsed.len() < n_chains {
        return Err(InitError::SchemaMismatch {
            path: path.clone(),
            expected: "start-points TSV with at least one row per chain",
            msg: format!(
                "fit requests {} chain(s) but `{}` has only {} data row(s) — `from_table` assigns \
                 row i to chain i and does not reuse rows; add at least {} row(s) or reduce `chains`",
                n_chains,
                path.display(),
                parsed.len(),
                n_chains - parsed.len(),
            ),
        });
    }
    let bounds_by_name: HashMap<&str, (f64, f64)> =
        base_specs.iter().map(|s| (s.name.as_str(), s.bounds())).collect();
    let mut starts = Vec::with_capacity(n_chains);
    for (chain_id, row_vals) in parsed.iter().take(n_chains).enumerate() {
        let mut values = HashMap::with_capacity(names.len());
        for (k, name) in names.iter().enumerate() {
            let v = row_vals[k];
            if let Some(&(lo, hi)) = bounds_by_name.get(name.as_str()) {
                if v < lo || v > hi {
                    return Err(InitError::SchemaMismatch {
                        path: path.clone(),
                        expected: "start-points TSV with values inside resolved bounds",
                        msg: format!(
                            "row {} (chain {}) has `{}` = {}, outside resolved bounds [{}, {}]",
                            chain_id, chain_id, name, v, lo, hi,
                        ),
                    });
                }
            }
            values.insert((*name).clone(), v);
        }
        starts.push(ChainStart {
            chain_id,
            origin: chain_id.to_string(),
            parent_chain: None,
            values,
            source: InitSource::TableRow { row: chain_id, path: path.clone() },
        });
    }
    Ok(starts)
}

/// `from_posterior`: one row per chain from a draws TSV, drawn without
/// replacement. The eligible rows (the whole file, or a chain subset's) are put
/// in a seeded random order and chain `i` takes the `i`-th, so when there are
/// at least as many rows as chains every chain starts from a distinct row.
/// With fewer rows than chains each row is used before any is reused (chain
/// `i` takes the `i mod n`-th), and a warning says how many chains share a
/// start: chains that start together are not independent starts, which is
/// what a between-chain diagnostic such as R̂ assumes.
///
/// An explicit source that cannot bind every estimated parameter — a missing
/// column or an unparseable cell — is an error, not a silent bounds-uniform
/// fallback.
fn draw_from_posterior(
    base_specs: &[EstimatedSpec],
    path: &Path,
    text: &str,
    chains: Option<&crate::chain_selection::ChainSelection>,
    n_chains: usize,
    seed: u64,
) -> Result<Vec<ChainStart>, InitError> {
    let path = path.to_path_buf();
    let (header, rows) = parse_tsv(&path, text)?;
    if rows.is_empty() {
        return Err(InitError::SchemaMismatch {
            path: path.clone(),
            expected: "posterior draws TSV with at least one row",
            msg: "file has a header but no data rows".into(),
        });
    }
    // The rows a chain subset keeps, by their index in the file (so
    // a start's provenance still names the row it read). The whole cloud
    // when no subset is named.
    let eligible: Vec<usize> = match chains {
        None => (0..rows.len()).collect(),
        Some(subset) => select_chain_rows(&path, &header, &rows, subset)?,
    };
    let (names, parsed) =
        parse_estimate_tsv_rows(base_specs, &path, &header, &rows, "posterior draws TSV")?;
    // The literal is grouped to spell its mnemonic, not in equal-width groups.
    #[allow(clippy::unusual_byte_groupings)]
    let mut rng = StatefulRng::new(seed ^ 0xb05_e_05u64);
    // A seeded Fisher–Yates shuffle of the eligible rows; chain `i` takes the
    // `i`-th (cycling when there are fewer rows than chains).
    let mut order = eligible.clone();
    for i in (1..order.len()).rev() {
        let j = ((rng.uniform() * (i + 1) as f64).floor() as usize).min(i);
        order.swap(i, j);
    }
    if order.len() < n_chains {
        crate::out::detached().say(format_args!(
            "{w} starts = {{ from_posterior = .. }}: {} chains but only {} eligible row(s) in `{}`, \
             so {} chain(s) reuse a row another chain starts from. Chains that share a start \
             are not independent starts; use a source with at least {} rows, or fewer chains.",
            n_chains, order.len(), path.display(), n_chains - order.len(), n_chains,
            w = crate::out::paint::warning_tag(),
        ));
    }
    let starts: Vec<ChainStart> = (0..n_chains).map(|chain_id| {
        let row_idx = order[chain_id % order.len()];
        let mut values = HashMap::with_capacity(names.len());
        for (k, name) in names.iter().enumerate() {
            values.insert((*name).clone(), parsed[row_idx][k]);
        }
        ChainStart {
            chain_id,
            origin: chain_id.to_string(),
            parent_chain: None,
            values,
            source: InitSource::PosteriorRow { row: row_idx, path: path.clone() },
        }
    }).collect();
    Ok(starts)
}

/// The indices of the rows a chain subset keeps, by the draws TSV's
/// `chain` column. Refuses a file with no `chain` column, an unparseable
/// chain cell, and a named chain the file holds no rows for — each would
/// otherwise draw starts from rows the user did not choose.
pub(crate) fn select_chain_rows(
    path: &Path,
    header: &[String],
    rows: &[Vec<String>],
    subset: &crate::chain_selection::ChainSelection,
) -> Result<Vec<usize>, InitError> {
    let col = header.iter().position(|h| h == "chain").ok_or_else(|| InitError::SchemaMismatch {
        path: path.to_path_buf(),
        expected: "posterior draws TSV with a `chain` column",
        msg: format!(
            "chains {} were named, but the file has no `chain` column to select them by. \
             Present columns: {}.",
            subset.ids_csv(), header.join(", ")),
    })?;
    let mut present = std::collections::BTreeSet::new();
    let mut keep = Vec::new();
    for (r, row) in rows.iter().enumerate() {
        let cell = row.get(col).map(String::as_str).unwrap_or("");
        let chain: usize = cell.parse().map_err(|_| InitError::SchemaMismatch {
            path: path.to_path_buf(),
            expected: "posterior draws TSV",
            msg: format!("column `chain` row {} has value `{cell}`, which is not a chain id", r + 1),
        })?;
        present.insert(chain);
        if subset.uses(score::convergence::ChainIndex(chain)) {
            keep.push(r);
        }
    }
    let missing: Vec<String> = subset.ids().iter()
        .filter(|c| !present.contains(&c.0))
        .map(|c| c.to_string())
        .collect();
    if !missing.is_empty() {
        return Err(InitError::SchemaMismatch {
            path: path.to_path_buf(),
            expected: "posterior draws TSV",
            msg: format!(
                "chain(s) {} were named, but the file holds no rows for them. Chains present: {}.",
                missing.join(", "),
                present.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(", ")),
        });
    }
    Ok(keep)
}

/// `from_mle`: every chain at the point estimate a stored fit's
/// `fit_state.toml` records in `start_values`. Parameters omitted by the
/// source must carry a written `[estimate.<p>] start = X`.
fn draw_from_mle(
    base_specs: &[EstimatedSpec],
    path: &Path,
    n_chains: usize,
) -> Result<Vec<ChainStart>, InitError> {
    let path_buf: PathBuf = path.to_path_buf();
    if !path_buf.is_file() {
        return Err(InitError::UnknownSource { path: path_buf });
    }
    let dir = path_buf.parent().map(Path::to_path_buf).unwrap_or_default();
    let state = super::state::FitState::load_input(&dir.to_string_lossy()).map_err(|e| {
        InitError::SchemaMismatch {
            path: path_buf.clone(),
            expected: "fit_state.toml of a completed method leaf",
            msg: e,
        }
    })?;
    let values_in_file: HashMap<String, f64> = state.start_values.into_iter().collect();
    apply_point_to_all_chains(
        base_specs,
        &path_buf,
        "from_mle",
        &values_in_file,
        n_chains,
        |path| InitSource::MlePoint { path },
    )
}

/// `from_params`: all chains at a hand-written flat params TOML, whose text
/// is `text`, read from `path`. Parameters omitted by the file must carry a
/// written `[estimate.<p>] start = X`.
fn draw_from_params(
    base_specs: &[EstimatedSpec],
    path: &Path,
    text: &str,
    n_chains: usize,
) -> Result<Vec<ChainStart>, InitError> {
    let path_buf: PathBuf = path.to_path_buf();
    let table: toml::Table = text.parse().map_err(|e: toml::de::Error| {
        InitError::SchemaMismatch {
            path: path_buf.clone(),
            expected: "flat params TOML (top-level keys = parameter names)",
            msg: e.to_string(),
        }
    })?;
    if table.contains_key("focal") || table.contains_key("mle")
        || table.contains_key("final_loglik")
    {
        return Err(InitError::SchemaMismatch {
            path: path_buf.clone(),
            expected: "flat params TOML (top-level keys = parameter names)",
            msg: "the file looks like mle.toml / fit output (it has a `[focal]` / \
                  `[mle]` section or a `final_loglik` scalar). To start every chain \
                  at a stored fit's estimate write `starts = { from_mle = \"@handle\" }`."
                .into(),
        });
    }
    let values_in_file = crate::util::parse_params_text(&path.to_string_lossy(), text)
        .map_err(|msg| InitError::SchemaMismatch {
            path: path_buf.clone(),
            expected: "flat params TOML (top-level keys = parameter names)",
            msg,
        })?;
    apply_point_to_all_chains(
        base_specs,
        &path_buf,
        "from_params",
        &values_in_file,
        n_chains,
        |path| InitSource::ParamsPoint { path },
    )
}

fn apply_point_to_all_chains<F>(
    base_specs: &[EstimatedSpec],
    path: &Path,
    rule_label: &str,
    values_in_file: &HashMap<String, f64>,
    n_chains: usize,
    make_source: F,
) -> Result<Vec<ChainStart>, InitError>
where
    F: Fn(PathBuf) -> InitSource,
{
    let mut missing: Vec<String> = Vec::new();
    let mut point = HashMap::with_capacity(base_specs.len());
    for spec in base_specs {
        if let Some(&v) = values_in_file.get(&spec.name) {
            point.insert(spec.name.clone(), v);
        } else if let Some(v) = spec.written_start {
            point.insert(spec.name.clone(), v);
        } else {
            missing.push(spec.name.clone());
        }
    }
    if !missing.is_empty() {
        return Err(InitError::MissingWrittenStart {
            rule: format!("{rule_label} ({})", path.display()),
            params: missing,
        });
    }
    let path_buf = path.to_path_buf();
    Ok((0..n_chains)
        .map(|chain_id| ChainStart {
            chain_id,
            origin: "0".to_string(),
            parent_chain: None,
            values: point.clone(),
            source: make_source(path_buf.clone()),
        })
        .collect())
}

/// Perturb `theta` by Gaussian offset `eps` on the canonical unconstrained
/// coordinate of [`sim::inference::types::Transform`], reusing `forward` and
/// `inverse` directly (never duplicating transform math — including
/// `LogInterval`, which is logit-on-log-scale). Clamps `z'` inside the finite
/// interior so `inverse(z')` is strictly finite and strictly inside `(lo, hi)`.
pub(crate) fn jitter_in_transform(
    transform: sim::inference::types::Transform,
    theta: f64,
    eps: f64,
) -> f64 {
    use sim::inference::types::{Transform, EDGE_START_EPS};
    let z_edge = (1.0 / EDGE_START_EPS - 1.0).ln();
    let z = transform.forward(theta);
    let z_next = match transform {
        Transform::Identity => z + eps,
        Transform::LowerBounded { .. } | Transform::UpperBounded { .. } => {
            (z + eps).clamp(EDGE_START_EPS.ln(), 700.0)
        }
        Transform::Interval { .. } | Transform::LogInterval { .. } => {
            (z + eps).clamp(-z_edge, z_edge)
        }
    };
    transform.inverse(z_next)
}

/// Draw a standard normal variate from `rng` using Box–Muller on two uniform
/// draws (clamping `u1` away from 0 so `ln(u1)` is always finite).
pub(crate) fn std_normal_from_rng(rng: &mut StatefulRng) -> f64 {
    let u1 = rng.uniform().max(f64::MIN_POSITIVE);
    let u2 = rng.uniform();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// One candidate chain row parsed from a `from_fit` source TSV
/// (`chain_evaluations.tsv` for IF2 or `chain_results.tsv` for `nl-*`).
struct FitCandidateRow {
    chain: usize,
    origin: String,
    loglik: f64,
    se: Option<f64>,
    params: HashMap<String, f64>,
}

/// `from_fit`: rank a stored optimizer or IF2 fit's chains by final finite
/// log-likelihood, optionally deduplicate by distinct `origin`, keep the top
/// `k = min(requested_top_or_all, eligible_after_dedup, n_chains)`, assign
/// chains `0..k` as bit-exact copies, and jitter chains `k..n_chains` on each
/// parameter's canonical [`Transform`] coordinate.
#[allow(clippy::too_many_arguments)]
fn draw_from_fit(
    base_specs: &[EstimatedSpec],
    source: &ResolvedSource,
    requested_top: Option<usize>,
    jitter_sd: f64,
    distinct_origins: bool,
    n_chains: usize,
    seed: u64,
    filter_attempt: usize,
    check_attempt: usize,
) -> Result<(Vec<ChainStart>, StartAncestry, Option<String>, FromFitSelectionInfo), InitError> {
    let path = source.file.clone();
    let text = source.text()?;
    let (header, rows) = parse_tsv(&path, &text)?;
    if rows.is_empty() {
        return Err(InitError::SchemaMismatch {
            path: path.clone(),
            expected: "chain results/evaluations TSV with at least one row",
            msg: "file has a header but no data rows".into(),
        });
    }

    let col_idx = |name: &str| -> Option<usize> { header.iter().position(|h| h == name) };
    let chain_col = col_idx("chain").ok_or_else(|| InitError::SchemaMismatch {
        path: path.clone(),
        expected: "chain results/evaluations TSV with a `chain` column",
        msg: format!("missing `chain` column in header [{}]", header.join(", ")),
    })?;
    let loglik_col = col_idx("loglik").ok_or_else(|| InitError::SchemaMismatch {
        path: path.clone(),
        expected: "chain results/evaluations TSV with a `loglik` column",
        msg: format!("missing `loglik` column in header [{}]", header.join(", ")),
    })?;
    let origin_col = col_idx("origin");
    let se_col = col_idx("se");

    let meta = source.from_fit_meta.as_ref();
    let ancestry = meta.map(|m| m.ancestry).unwrap_or(StartAncestry::Independent);
    let root_fit_id = meta.map(|m| m.root_fit_id.clone());

    // Match each target estimated parameter against header columns; parameters
    // absent from the source require an explicit written `start = X`
    // (aligned with d_yli7o3csm5).
    let mut param_cols: Vec<(&EstimatedSpec, Option<usize>)> = Vec::with_capacity(base_specs.len());
    let mut missing_written = Vec::new();
    for spec in base_specs {
        let idx = col_idx(&spec.name);
        if idx.is_none() && spec.written_start.is_none() {
            missing_written.push(spec.name.clone());
        }
        param_cols.push((spec, idx));
    }
    if !missing_written.is_empty() {
        return Err(InitError::MissingWrittenStart {
            rule: format!("from_fit ({})", path.display()),
            params: missing_written,
        });
    }

    let total_rows = rows.len();
    let mut dropped_non_finite = 0usize;
    let mut eligible: Vec<FitCandidateRow> = Vec::with_capacity(total_rows);
    for (row_idx, row) in rows.iter().enumerate() {
        let chain_raw = row.get(chain_col).map(String::as_str).unwrap_or("").trim();
        let chain: usize = chain_raw.parse().map_err(|_| InitError::SchemaMismatch {
            path: path.clone(),
            expected: "chain results/evaluations TSV with integer `chain` ids",
            msg: format!("row {row_idx}: invalid `chain` id `{chain_raw}`"),
        })?;
        let ll_raw = row.get(loglik_col).map(String::as_str).unwrap_or("").trim();
        let loglik: f64 = ll_raw.parse().unwrap_or(f64::NAN);
        if !loglik.is_finite() {
            dropped_non_finite += 1;
            continue;
        }
        let se = se_col.and_then(|c| row.get(c)).and_then(|s| s.trim().parse::<f64>().ok());
        let origin = if ancestry == StartAncestry::PointShared {
            "0".to_string()
        } else {
            origin_col
                .and_then(|c| row.get(c))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| chain.to_string())
        };
        let mut params = HashMap::with_capacity(base_specs.len());
        let mut row_finite = true;
        for &(spec, idx) in &param_cols {
            let val = match idx {
                Some(c) => {
                    let raw = row.get(c).map(String::as_str).unwrap_or("").trim();
                    match raw.parse::<f64>() {
                        Ok(v) if v.is_finite() => v,
                        _ => {
                            row_finite = false;
                            break;
                        }
                    }
                }
                None => spec.written_start.expect("checked above"),
            };
            params.insert(spec.name.clone(), val);
        }
        if !row_finite {
            dropped_non_finite += 1;
            continue;
        }
        eligible.push(FitCandidateRow { chain, origin, loglik, se, params });
    }

    if eligible.is_empty() {
        return Err(InitError::SchemaMismatch {
            path: path.clone(),
            expected: "chain results/evaluations TSV with at least one finite chain",
            msg: format!(
                "source has {total_rows} row(s), but 0 have a finite log-likelihood and finite \
                 estimated parameters ({dropped_non_finite} dropped)"
            ),
        });
    }

    // Rank by loglik descending, breaking exact ties by source chain id ascending.
    eligible.sort_by(|a, b| b.loglik.total_cmp(&a.loglik).then_with(|| a.chain.cmp(&b.chain)));
    let eligible_before_dedup = eligible.len();

    // Revision #1: optional `distinct_origins = true` retains the single best
    // eligible endpoint per origin before applying `top`.
    let ranked: Vec<FitCandidateRow> = if distinct_origins {
        let mut seen = HashSet::new();
        eligible
            .into_iter()
            .filter(|r| seen.insert(r.origin.clone()))
            .collect()
    } else {
        eligible
    };
    let eligible_after_dedup = ranked.len();

    // Revision #4: effective k = min(requested_top_or_all, eligible_after_dedup, n_chains).
    let effective_k = requested_top
        .unwrap_or(eligible_after_dedup)
        .min(eligible_after_dedup)
        .min(n_chains);
    let selected = &ranked[..effective_k];

    // Revision #3: strict bounds validation on every selected parent (never
    // silently clip exact copies or incompatible parents).
    for slot in selected {
        for spec in base_specs {
            let val = slot.params[&spec.name];
            let (lo, hi) = spec.bounds();
            if !val.is_finite() || val < lo || val > hi {
                return Err(InitError::IncompatibleBounds {
                    param: spec.name.clone(),
                    source_chain: slot.chain,
                    value: val,
                    lo,
                    hi,
                });
            }
        }
    }

    let mut starts = Vec::with_capacity(n_chains);
    let mut n_exact = 0usize;
    let mut n_jittered = 0usize;
    for chain_id in 0..n_chains {
        let slot = &selected[chain_id % effective_k];
        let jittered = chain_id >= effective_k && jitter_sd > 0.0;
        let mut values = HashMap::with_capacity(base_specs.len());
        if jittered {
            n_jittered += 1;
            for spec in base_specs {
                let parent_val = slot.params[&spec.name];
                let mut rng = super::init::start_rng(
                    "from_fit_jitter",
                    seed,
                    &spec.name,
                    chain_id,
                    filter_attempt,
                    check_attempt,
                    0,
                );
                let eps = jitter_sd * std_normal_from_rng(&mut rng);
                let val = jitter_in_transform(spec.transform, parent_val, eps);
                values.insert(spec.name.clone(), val);
            }
        } else {
            n_exact += 1;
            for spec in base_specs {
                values.insert(spec.name.clone(), slot.params[&spec.name]);
            }
        }
        let origin = if ancestry == StartAncestry::PointShared {
            "0".to_string()
        } else {
            slot.origin.clone()
        };
        starts.push(ChainStart {
            chain_id,
            origin: origin.clone(),
            parent_chain: Some(slot.chain),
            values,
            source: InitSource::FitChain {
                source_chain: slot.chain,
                origin,
                jittered,
                path: path.clone(),
            },
        });
    }

    let selected_logliks: Vec<f64> = selected.iter().map(|s| s.loglik).collect();
    let selected_ses: Vec<f64> = if selected.iter().all(|s| s.se.is_some()) {
        selected.iter().filter_map(|s| s.se).collect()
    } else {
        Vec::new()
    };

    let info = FromFitSelectionInfo {
        handle: meta.map(|m| m.handle.clone()).unwrap_or_else(|| path.display().to_string()),
        source_method: meta.map(|m| m.source_method.clone()).unwrap_or_default(),
        source_convergence_summary: meta
            .map(|m| m.source_convergence_summary.clone())
            .unwrap_or_default(),
        total_rows,
        dropped_non_finite,
        eligible_before_dedup,
        eligible_after_dedup,
        distinct_origins,
        requested_top,
        effective_k,
        n_chains,
        n_exact,
        n_jittered,
        jitter_sd,
        selected_logliks,
        selected_ses,
    };

    Ok((starts, ancestry, root_fit_id, info))
}

/// Concise startup notes for a `from_fit` run: source convergence status
/// (D3(a)), candidate counts and effective `k` (Revisions #1 & #4), and IF2
/// selected likelihood/SE selection-bias note (Revision #7).
pub fn from_fit_selection_notes(drawn: &DrawnStarts) -> Vec<String> {
    let Some(info) = &drawn.from_fit_info else {
        return Vec::new();
    };
    let mut notes = Vec::new();
    let method_tag = if info.source_method.is_empty() {
        String::new()
    } else {
        format!(" ({})", info.source_method)
    };
    let mut line = format!(
        "from_fit {}{}: {} finite chain(s) ranked ({} total, {} non-finite dropped)",
        info.handle, method_tag, info.eligible_before_dedup, info.total_rows, info.dropped_non_finite,
    );
    if info.distinct_origins {
        line.push_str(&format!(
            ", deduplicated to {} distinct origin(s)",
            info.eligible_after_dedup,
        ));
    }
    line.push_str(&format!(
        "; selected top {} of {} for {} chain(s) ({} exact, {} jittered)",
        info.effective_k, info.eligible_after_dedup, info.n_chains, info.n_exact, info.n_jittered,
    ));
    if !info.source_convergence_summary.is_empty() {
        line.push_str(&format!(" — source {}.", info.source_convergence_summary));
    } else {
        line.push('.');
    }
    notes.push(line);

    if let Some(req_top) = info.requested_top {
        if req_top > info.n_chains {
            notes.push(format!(
                "from_fit: requested top={req_top} exceeds chains={}, so effective k={} \
                 (n_chains <= top produces exact copies with no jittered offspring).",
                info.n_chains, info.effective_k,
            ));
        } else if info.jitter_sd > 0.0 && info.n_jittered == 0 {
            notes.push(format!(
                "from_fit: jitter={} was set, but chains={} <= effective k={}, so all \
                 chains are exact copies with no jittered offspring.",
                info.jitter_sd, info.n_chains, info.effective_k,
            ));
        }
    }

    if !info.selected_ses.is_empty() && !info.selected_logliks.is_empty() {
        let ll_max = info.selected_logliks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ll_min = info.selected_logliks.iter().copied().fold(f64::INFINITY, f64::min);
        let se_max = info.selected_ses.iter().copied().fold(0.0_f64, f64::max);
        notes.push(format!(
            "from_fit IF2 source: selected loglik in [{ll_min:.2}, {ll_max:.2}] (max clean-eval SE = {se_max:.2} nats); \
             ranking noisy Monte Carlo likelihoods can introduce upward selection bias."
        ));
    }

    if drawn.ancestry == StartAncestry::PointShared {
        notes.push(
            "from_fit: source fit has shared point-start ancestry; inherited chains keep origin 0 \
             and cannot establish independent multi-start agreement."
                .to_string(),
        );
    }

    notes
}

/// Which `[estimate.<p>] start` entries are unused by `starts`:
/// - `single`: none (all written starts are read).
/// - every `Spread` rule (`uniform`, `lhs`, `uniform_unconstrained`,
///   `from_prior`, `from_table`, `from_posterior`): every parameter with a
///   written `start`.
/// - `from_mle` / `from_params`: every parameter with a written `start` that
///   the source file already supplies (parameters omitted from the source use
///   their written `start` and are not listed).
pub fn unused_written_starts(
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    starts: &ResolvedStarts,
) -> Vec<String> {
    let written: Vec<String> = estimate
        .iter()
        .filter(|(_, s)| s.start.is_some())
        .map(|(n, _)| n.clone())
        .collect();
    if written.is_empty() {
        return Vec::new();
    }
    match &starts.rule {
        ChainStarts::Point(Point::Declared) => Vec::new(),
        ChainStarts::Spread(Spread::FromFit { .. }) => {
            let Some(src) = &starts.source else { return Vec::new(); };
            let Ok(text) = src.text() else { return Vec::new(); };
            let Ok((header, _)) = parse_tsv(&src.file, &text) else { return Vec::new(); };
            let present: HashSet<&str> = header.iter().map(String::as_str).collect();
            written.into_iter().filter(|n| present.contains(n.as_str())).collect()
        }
        ChainStarts::Spread(_) => written,
        ChainStarts::Point(Point::FromMle { .. }) => {
            let Some(src) = &starts.source else { return Vec::new(); };
            let dir = src.file.parent().map(Path::to_path_buf).unwrap_or_default();
            let Ok(state) = super::state::FitState::load_input(&dir.to_string_lossy()) else {
                return Vec::new();
            };
            let present: HashSet<&str> = state.start_values.keys().map(String::as_str).collect();
            written.into_iter().filter(|n| present.contains(n.as_str())).collect()
        }
        ChainStarts::Point(Point::FromParams { .. }) => {
            let Some(src) = &starts.source else { return Vec::new(); };
            let Ok(text) = src.text() else { return Vec::new(); };
            let Ok(vals) = crate::util::parse_params_text(&src.file.to_string_lossy(), &text) else {
                return Vec::new();
            };
            written.into_iter().filter(|n| vals.contains_key(n)).collect()
        }
    }
}

/// A parameter whose `[estimate.<p>] starts` and/or `start_scale` is ignored
/// by the active starts rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnusedStartBox {
    pub name: String,
    pub has_starts: bool,
    pub has_start_scale: bool,
}

/// Which `[estimate.<p>]` entries declare `starts` or `start_scale` that
/// `starts.rule` ignores:
/// - `uniform_unconstrained`, `uniform`, `lhs`: none (every parameter draws
///   from its box).
/// - `from_prior`: every parameter with a sampleable prior that wrote `starts`
///   or `start_scale` (parameters without a sampleable prior fall back to the
///   box and read both).
/// - `single`, `from_mle`, `from_params`, `from_table`, `from_posterior`:
///   every parameter that wrote `starts` or `start_scale`.
pub fn unused_start_boxes_and_scales(
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    starts: &ResolvedStarts,
    priors: &[(String, Prior)],
) -> Vec<UnusedStartBox> {
    let mut out = Vec::new();
    match &starts.rule {
        ChainStarts::Spread(Spread::Uniform | Spread::UniformUnconstrained | Spread::Lhs) => {}
        ChainStarts::Spread(Spread::FromPrior) => {
            for (name, spec) in estimate {
                if spec.starts.is_none() && spec.start_scale.is_none() {
                    continue;
                }
                let has_sampleable_prior = priors
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, p)| !matches!(p, Prior::Fixed(Density::Flat)) && !p.is_hierarchical())
                    .unwrap_or(false);
                if has_sampleable_prior {
                    out.push(UnusedStartBox {
                        name: name.clone(),
                        has_starts: spec.starts.is_some(),
                        has_start_scale: spec.start_scale.is_some(),
                    });
                }
            }
        }
        ChainStarts::Point(Point::Declared | Point::FromMle { .. } | Point::FromParams { .. })
        | ChainStarts::Spread(
            Spread::FromTable { .. }
            | Spread::FromPosterior { .. }
            | Spread::FromFit { .. }
            | Spread::FromProfile { .. },
        ) => {
            for (name, spec) in estimate {
                if spec.starts.is_none() && spec.start_scale.is_none() {
                    continue;
                }
                out.push(UnusedStartBox {
                    name: name.clone(),
                    has_starts: spec.starts.is_some(),
                    has_start_scale: spec.start_scale.is_some(),
                });
            }
        }
    }
    out
}

/// Format the startup note when `starts` and/or `start_scale` is ignored by
/// the active starts rule.
pub fn format_unused_start_boxes_note(rule: &ChainStarts, unused: &[UnusedStartBox]) -> String {
    let items: Vec<String> = unused
        .iter()
        .map(|u| match (u.has_starts, u.has_start_scale) {
            (true, true) => format!("{} (`starts`, `start_scale`)", u.name),
            (true, false) => format!("{} (`starts`)", u.name),
            (false, true) => format!("{} (`start_scale`)", u.name),
            (false, false) => u.name.clone(),
        })
        .collect();
    if matches!(rule, ChainStarts::Spread(Spread::FromPrior)) {
        format!(
            "starts = {}: ignores `starts`/`start_scale` on parameter(s) with a sampleable prior: {}.",
            rule.spelled(),
            items.join(", "),
        )
    } else {
        format!(
            "starts = {}: does not draw from a box, so `starts`/`start_scale` is ignored for: {}.",
            rule.spelled(),
            items.join(", "),
        )
    }
}

/// Notes naming every chain/row whose first draw `check_params` refused and
/// that was redrawn whole (`label` is `"row"` in `camdl fit starts` and
/// `"chain"` in `camdl fit run`).
pub fn check_params_redraw_notes(drawn: &DrawnStarts, label: &str) -> Vec<String> {
    let mut seen: HashSet<usize> = HashSet::new();
    let mut notes = Vec::new();
    for r in &drawn.rejected {
        // Only the initial (attempt == 0) check_params rejection before filter retries.
        if r.attempt != 0 || r.ess.is_some() || !seen.insert(r.chain_id) {
            continue;
        }
        let mut pairs: Vec<(&String, &f64)> = r.values.iter().collect();
        pairs.sort_by(|(a, _), (b, _)| a.cmp(b));
        let vals = pairs
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(", ");
        notes.push(format!(
            "{label} {} was redrawn whole: check_params refused its first draw [{vals}] ({}); \
             its values do not align with a table drawn for another config",
            r.chain_id, r.reason,
        ));
    }
    notes
}

// ─── Helpers ────────────────────────────────────────────────────────────────

/// A posterior draws TSV's header and rows, for the chain-subset gate
/// ([`super::gating::check_subset_converged`]) — the same reader the starts
/// draw from, so the gate and the draw see one file the same way.
pub(crate) fn read_draws_tsv(path: &Path) -> Result<(Vec<String>, Vec<Vec<String>>), String> {
    read_tsv(path).map_err(|e| e.to_string())
}

#[expect(clippy::disallowed_methods, reason = "reads a `from_posterior` draws file for the chain-subset convergence check: a loose file the run's identity holds as `StartInput::File`, or `draws.tsv` in a `fit_store::RunFiles` copy of the source run, which the identity names as a `Dep`")]
fn read_tsv(path: &Path) -> Result<(Vec<String>, Vec<Vec<String>>), InitError> {
    let raw = std::fs::read_to_string(path).map_err(|e| InitError::Io {
        path: path.to_path_buf(), msg: e.to_string(),
    })?;
    parse_tsv(path, &raw)
}

/// A TSV's header and data rows, from its text; `path` names it in errors.
/// Empty lines and lines starting with `#` are skipped.
fn parse_tsv(path: &Path, raw: &str) -> Result<(Vec<String>, Vec<Vec<String>>), InitError> {
    let path_buf: PathBuf = path.to_path_buf();
    let mut lines = raw.lines().filter(|l| !l.trim_start().starts_with('#'));
    let header_line = lines.next().ok_or_else(|| InitError::SchemaMismatch {
        path: path_buf.clone(),
        expected: "TSV with header + at least one data row",
        msg: "file is empty or has only comments".into(),
    })?;
    let header: Vec<String> = header_line.split('\t').map(|s| s.to_string()).collect();
    let mut rows: Vec<Vec<String>> = Vec::new();
    for line in lines {
        if line.is_empty() { continue; }
        let cells: Vec<String> = line.split('\t').map(|s| s.to_string()).collect();
        rows.push(cells);
    }
    Ok((header, rows))
}

// ─── The record ─────────────────────────────────────────────────────────────

/// One row of `chain_starts.tsv`.
#[derive(Debug, Clone)]
pub struct ChainStartRecord {
    /// The chain's number, as the file's `chain_id` column holds it.
    pub chain_id: ChainIndex,
    /// 0-based attempt index within the chain's bounded retry.
    pub attempt: usize,
    /// `accepted` (the start the chain ran from), `rejected` (a draw the
    /// filter could not score; a redraw followed), `refused` (the last
    /// attempt, also unscoreable; the chain did not run), or `skipped` (the
    /// chain ran from this start and was dropped before the end, so the fit's
    /// results do not include it).
    pub status: &'static str,
    /// The `source` column: the rule's tag, with `:chain-<id>` appended only
    /// when that chain got a point of its own.
    pub source: String,
    /// Plain zero-based integer stage-1 origin id (`"0"`, `"1"`, …).
    pub origin: String,
    /// Immediate parent chain id in the source fit for `from_fit` runs; `None`
    /// (empty TSV cell) for non-`from_fit` runs.
    pub parent_chain: Option<usize>,
    /// Values in `base_specs` order.
    pub values: Vec<f64>,
    /// The ESS the filter reached before refusing, when it measured one.
    pub ess: Option<f64>,
    /// Why a rejected or refused start was dropped; empty for an accepted one.
    pub reason: String,
}

impl DrawnStarts {
    /// The rows the writer records, in (chain, attempt) order and
    /// `base_specs` order within a row: every rejected attempt, then the
    /// chain's final start as `accepted`, `refused` or `skipped`.
    pub fn records(&self, base_specs: &[EstimatedSpec]) -> Vec<ChainStartRecord> {
        let mut rows = Vec::new();
        for (chain_id, cs) in self.starts.iter().enumerate() {
            for r in self.rejected.iter().filter(|r| r.chain_id == chain_id) {
                rows.push(ChainStartRecord {
                    chain_id: ChainIndex(chain_id),
                    attempt: r.attempt,
                    status: "rejected",
                    source: source_label(&self.rule, ChainIndex(chain_id)),
                    origin: cs.origin.clone(),
                    parent_chain: cs.parent_chain,
                    values: base_specs
                        .iter()
                        .map(|s| r.values.get(&s.name).copied().unwrap_or(f64::NAN))
                        .collect(),
                    ess: r.ess,
                    reason: r.reason.clone(),
                });
            }
            let refused = self.refused.contains(&chain_id);
            let skipped = self.skipped.iter().find(|(c, _)| *c == chain_id);
            let (status, reason) = match (refused, skipped) {
                (true, _) => ("refused", String::new()),
                (false, Some((_, why))) => ("skipped", why.clone()),
                (false, None) => ("accepted", String::new()),
            };
            rows.push(ChainStartRecord {
                chain_id: ChainIndex(chain_id),
                attempt: self.attempts_before(chain_id),
                status,
                source: source_label(&self.rule, ChainIndex(chain_id)),
                origin: cs.origin.clone(),
                parent_chain: cs.parent_chain,
                values: base_specs
                    .iter()
                    .map(|s| cs.values.get(&s.name).copied().unwrap_or(f64::NAN))
                    .collect(),
                ess: None,
                reason,
            });
        }
        rows
    }
}

/// The `source` column for one chain: a rule that drew each chain its own
/// point earns `:chain-<id>`; a rule that put every chain at one point does
/// not, because that suffix reads as independent draws that happen to
/// coincide.
///
/// The suffix is the chain's number — the `chain_id` column, the `chain_N/`
/// directory and every stderr line use the same one — so the two columns of
/// one row agree.
pub fn source_label(rule: &ChainStarts, chain: ChainIndex) -> String {
    if rule.is_point() {
        rule.tag().to_string()
    } else {
        format!("{}:chain-{}", rule.tag(), chain)
    }
}

/// Write `chain_starts.tsv` — the sidecar recording every chain's starting
/// parameter vector and its provenance. Lives at the method leaf's root.
/// The one writer, called by every multi-chain sampler (IF2, PGAS, PMMH,
/// MH, NUTS); the optimizer-only methods write none.
///
/// The values are captured before the sampler runs, which is what makes the
/// file worth having: it answers "did the starts span the declared bounds?"
/// and "did the chains collapse into one basin immediately?", and the
/// per-chain trace cannot. An IF2 run perturbs its parameter swarm before
/// the first filter pass (`sim::inference::if2`, the `t=0` perturbation), so
/// iteration 0 of `chain_<chain_id>/parameter_traces.tsv` already shows
/// moved values. The file header says so, because a reader who has only the
/// TSV would otherwise pair the two row-by-row.
///
/// The `chain_id` column is the chain's number, counted from 0 — the number
/// the `chain_N/` directories, the stderr refusals and `diagnostics.json` all
/// use — so a refusal naming "chain 4" leads to the row describing chain 4's
/// start with no arithmetic.
#[cfg(test)]
pub fn write_chain_starts_tsv(
    files: &dyn crate::fit::output::RunWriter,
    base: &[EstimatedSpec],
    rule: &ChainStarts,
    records: &[ChainStartRecord],
) -> Result<(), String> {
    write_chain_starts_tsv_with_provenance(
        files,
        base,
        rule,
        records,
        StartAncestry::of_rule(rule),
        None,
    )
}

/// Write `chain_starts.tsv` including explicit `ancestry` and inherited
/// `root_fit_id` provenance in the comment header.
pub fn write_chain_starts_tsv_with_provenance(
    files: &dyn crate::fit::output::RunWriter,
    base: &[EstimatedSpec],
    rule: &ChainStarts,
    records: &[ChainStartRecord],
    ancestry: StartAncestry,
    root_fit_id: Option<&str>,
) -> Result<(), String> {
    use std::io::Write as _;
    let mut f: Vec<u8> = Vec::new();
    (|| -> std::io::Result<()> {
        let n_chains = records.iter().map(|r| r.chain_id.0 + 1).max().unwrap_or(0);
        let n_retried = records.iter().filter(|r| r.status == "rejected").count();
        // Comment header — stable, machine-parseable.
        writeln!(f, "# camdl chain_starts; starts={}; chains={}; kind={}; retried={}",
            rule.spelled(), n_chains, rule.kind().as_str(), n_retried)?;
        match root_fit_id {
            Some(root) => writeln!(f, "# ancestry={}; root_fit={root}", ancestry.as_str())?,
            None => writeln!(f, "# ancestry={}", ancestry.as_str())?,
        }
        // What the numbers are, for a reader holding only this file.
        writeln!(f, "# each chain's starting point, captured before the \
            sampler ran; an IF2 run")?;
        writeln!(f, "# perturbs its swarm before the first filter pass, so \
            a per-chain trace opens on")?;
        writeln!(f, "# values that have already moved.")?;
        writeln!(f, "# chain_id counts from 0: that chain's outputs are under \
            chain_<chain_id>/, and it is")?;
        writeln!(f, "# the number every stderr refusal, diagnostic and \
            draws.tsv row uses.")?;
        writeln!(f, "# status: accepted = the start the chain ran from; \
            rejected = a draw the filter")?;
        writeln!(f, "# could not score, so a fresh one was drawn (gh#887); \
            refused = the last attempt,")?;
        writeln!(f, "# also unscoreable, so the chain did not run; skipped = \
            the chain ran from this start")?;
        writeln!(f, "# and was dropped before the end (its filter \
            degenerated), so the fit's results")?;
        writeln!(f, "# do not include it. ess is the filter's ESS at \
            refusal.")?;
        // Header row.
        let mut cols = vec![
            "chain_id".to_string(), "attempt".to_string(), "status".to_string(),
            "source".to_string(), "origin".to_string(), "parent_chain".to_string(),
        ];
        for spec in base { cols.push(spec.name.clone()); }
        cols.push("ess".to_string());
        cols.push("reason".to_string());
        writeln!(f, "{}", cols.join("\t"))?;
        for rec in records {
            let mut fields = vec![
                rec.chain_id.to_string(),
                rec.attempt.to_string(),
                rec.status.to_string(),
                rec.source.clone(),
                rec.origin.clone(),
                rec.parent_chain.map(|p| p.to_string()).unwrap_or_default(),
            ];
            for v in &rec.values {
                fields.push(format_float_for_tsv(*v));
            }
            fields.push(rec.ess.map(|e| format!("{e:.3}")).unwrap_or_default());
            fields.push(rec.reason.replace(['\t', '\n'], " "));
            writeln!(f, "{}", fields.join("\t"))?;
        }
        Ok(())
    })()
    .map_err(|e| e.to_string())?;
    files.put(CHAIN_STARTS_FILE, &f)
}

/// The record of each chain's start.
pub(crate) const CHAIN_STARTS_FILE: &str = "chain_starts.tsv";

fn format_float_for_tsv(v: f64) -> String {
    if v.is_nan() { "NaN".into() }
    else if v == f64::INFINITY  { "Inf".into() }
    else if v == f64::NEG_INFINITY { "-Inf".into() }
    else { format!("{}", v) }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use sim::inference::types::Transform;

    fn mk_param(name: &str, value: f64, prior: Option<ir::parameter::PriorDist>,
                bounds: Option<(f64, f64)>) -> ir::parameter::Parameter {
        // A concrete `value` plus optional inference config: carry the value as
        // the estimated `init` when bounds/prior are present (can't be both a
        // Fixed constant and carry bounds), else a plain Fixed.
        let pv = if bounds.is_some() || prior.is_some() {
            ir::parameter::ParamValue::Estimated {
                init: Some(value),
                bounds,
                prior: match prior {
                    Some(pd) => ir::parameter::PriorSpec::Dist(pd),
                    None => ir::parameter::PriorSpec::Flat,
                },
            }
        } else {
            ir::parameter::ParamValue::Fixed { value }
        };
        ir::parameter::Parameter {
            name: name.into(),
            value: pv,
            param_kind: None,
            param_dim: None,
        }
    }

    struct TestFixture {
        layout: ParameterLayout,
        priors: Vec<(String, Prior)>,
    }

    /// A layout over `parameters` with `estimate` estimated. Each estimated
    /// parameter's value in `parameters` is taken as its written start.
    fn mk_resolved(
        parameters: Vec<ir::parameter::Parameter>,
        estimate: &[&str],
    ) -> TestFixture {
        let estimate_set: HashSet<&str> = estimate.iter().copied().collect();
        let param_names: Vec<String> = parameters.iter().map(|p| p.name.clone()).collect();
        let mut fixed = Vec::new();
        let mut est_specs = Vec::new();
        let mut priors = Vec::new();
        for (i, p) in parameters.iter().enumerate() {
            if estimate_set.contains(p.name.as_str()) {
                let (lower, upper) = crate::params_resolver::resolved_bounds(p)
                    .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
                let transform = Transform::for_domain(lower, upper, false).expect("domain");
                est_specs.push(EstimatedSpec {
                    name: p.name.clone(),
                    index: i,
                    transform,
                    written_start: p.value.resolved_value(),
                });
                let prior = match p.prior_dist() {
                    Some(pd) => Prior::from_ir(pd),
                    None => Prior::Fixed(Density::Flat),
                };
                priors.push((p.name.clone(), prior));
            } else {
                fixed.push((i, p.value.resolved_value().unwrap_or(0.0)));
            }
        }
        let layout = ParameterLayout::new(param_names, fixed, est_specs, Vec::new()).unwrap();
        TestFixture { layout, priors }
    }

    fn draw_specs_of(specs: &[EstimatedSpec]) -> Vec<super::super::init::StartDrawSpec> {
        specs
            .iter()
            .map(super::super::init::StartDrawSpec::from_estimated)
            .collect()
    }

    fn draw(
        fx: &TestFixture,
        starts: &ResolvedStarts,
        n_chains: usize,
        seed: u64,
    ) -> Result<DrawnStarts, InitError> {
        let ds = draw_specs_of(fx.layout.estimated());
        let ctx = StartContext {
            layout: &fx.layout,
            draw_specs: &ds,
            priors: &fx.priors,
            check_model: None,
        };
        draw_chain_starts(&ctx, starts, n_chains, seed)
    }

    fn from_params(path: &Path) -> ResolvedStarts {
        ResolvedStarts::from_file(
            ChainStarts::Point(Point::FromParams { path: path.to_path_buf() }),
            path.to_path_buf(),
        ).unwrap()
    }

    fn from_posterior(path: &Path) -> ResolvedStarts {
        ResolvedStarts::from_file(
            ChainStarts::Spread(Spread::FromPosterior {
                source: super::super::starts::Handle(path.display().to_string()),
                chains: None,
            }),
            path.to_path_buf(),
        ).unwrap()
    }

    fn from_posterior_chains(path: &Path, ids: Vec<usize>) -> ResolvedStarts {
        ResolvedStarts::from_file(
            ChainStarts::Spread(Spread::FromPosterior {
                source: super::super::starts::Handle(path.display().to_string()),
                chains: Some(crate::chain_selection::ChainSelection::from_ids(
                    ids, crate::chain_selection::Polarity::Keep, "`chains`").unwrap()),
            }),
            path.to_path_buf(),
        ).unwrap()
    }

    fn from_mle(fit_state: &Path) -> ResolvedStarts {
        ResolvedStarts::from_file(
            ChainStarts::Point(Point::FromMle {
                source: super::super::starts::Handle(fit_state.display().to_string()),
            }),
            fit_state.to_path_buf(),
        ).unwrap()
    }

    fn write_tmp(name: &str, contents: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "camdl_init_{}_{}_{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::write(&p, contents).unwrap();
        p
    }

    /// `from_mle` of a posterior sampler is refused, naming `from_posterior`:
    /// a sampler's stored point is one visited state, not an MLE.
    #[test]
    fn from_mle_refuses_a_sampler_leaf() {
        for method in ["pgas", "pmmh", "mh"] {
            let err = refuse_sampler_as_mle_source(method, "@scout")
                .err().unwrap_or_else(|| panic!("from_mle of a {method} run must be refused"));
            assert!(err.contains("from_posterior") && err.contains(method), "{err}");
        }
        refuse_sampler_as_mle_source("if2", "@scout").expect("an optimizer's estimate is a start");
    }

    /// A loose start file is read once: the starts come from the bytes the
    /// run's identity holds, so a file rewritten after it was keyed cannot
    /// start chains from values the run id does not describe.
    #[test]
    fn a_loose_start_file_rewritten_after_keying_starts_from_the_keyed_bytes() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let params = write_tmp("keyed_params", "beta = 0.42\n");
        let params_starts = from_params(&params);
        std::fs::write(&params, "beta = 0.77\n").unwrap();
        let drawn = draw(&resolved, &params_starts, 2, 1).unwrap();
        for cs in &drawn.starts {
            assert_eq!(cs.values["beta"], 0.42, "from_params must read the keyed bytes");
        }
        std::fs::remove_file(&params).ok();

        let draws = write_tmp("keyed_draws", "beta\n0.10\n0.20\n");
        let post_starts = from_posterior(&draws);
        std::fs::write(&draws, "beta\n0.90\n0.95\n").unwrap();
        let drawn = draw(&resolved, &post_starts, 2, 1).unwrap();
        let mut got: Vec<f64> = drawn.starts.iter().map(|cs| cs.values["beta"]).collect();
        got.sort_by(f64::total_cmp);
        assert_eq!(got, vec![0.10, 0.20], "from_posterior must read the keyed bytes");
        std::fs::remove_file(&draws).ok();
    }

    // ─── `from_params` ────────────────────────────────────────────────

    #[test]
    fn from_params_loads_flat_toml_and_assigns_to_estimate_set_only() {
        // Resolver: beta + gamma estimated; N0 fixed. The TOML has all
        // three names. Only the two estimated names should appear in
        // ChainStart.values.
        let resolved = mk_resolved(
            vec![
                mk_param("beta",  0.3, None, Some((0.0, 1.0))),
                mk_param("gamma", 0.1, None, Some((0.0, 1.0))),
                mk_param("N0", 1000.0, None, None),
            ],
            &["beta", "gamma"],
        );
        let path = write_tmp("from_params_flat",
            "beta = 0.42\ngamma = 0.12\nN0 = 999\n");
        let starts = draw(&resolved, &from_params(&path), 3, 42).unwrap();
        assert_eq!(starts.starts.len(), 3);
        for cs in &starts.starts {
            // domain restricted to estimate_set.
            let keys: HashSet<&str> = cs.values.keys().map(String::as_str).collect();
            assert_eq!(keys, ["beta", "gamma"].iter().copied().collect::<HashSet<_>>(),
                "ChainStart.values must equal estimate_set, got {:?}", keys);
            // file's beta/gamma applied.
            assert!((cs.values["beta"]  - 0.42).abs() < 1e-12);
            assert!((cs.values["gamma"] - 0.12).abs() < 1e-12);
            // source carries the path.
            match &cs.source {
                InitSource::ParamsPoint { path: p } => assert_eq!(p, &path),
                other => panic!("unexpected InitSource: {:?}", other),
            }
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_params_errors_on_mle_toml_shape_with_actionable_hint() {
        // A file with `[focal]` or `[mle]` section is mle.toml-shaped
        // — `from_params` must refuse and point at `from_mle`.
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let path = write_tmp("from_params_mle_shape",
            "[focal]\nname = \"beta\"\n\n[mle]\nbeta = 0.42\n");
        let err = draw(&resolved, &from_params(&path), 1, 42).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("from_mle"),
            "error must hint at from_mle: {}", msg);
        assert!(msg.contains("mle.toml"),
            "error must explain the file looks like mle.toml: {}", msg);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_params_skips_the_provenance_table_of_mle_params_toml() {
        // `mle_params.toml` as a fit writes it: the parameters, then a
        // `[provenance]` table of fit metadata. Read as a params file, the
        // table is skipped, as every `--params` consumer skips it.
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let path = write_tmp("from_params_mle_params",
            "beta = 0.42\n\n[provenance]\nmethod = \"if2\"\nbackend = \"chain_binomial\"\n\
             dt = 1.0\n\n[provenance.data.cases]\nhash = \"ab\"\n");
        let starts = draw(&resolved, &from_params(&path), 2, 42).unwrap();
        for cs in &starts.starts {
            assert!((cs.values["beta"] - 0.42).abs() < 1e-12);
        }
        std::fs::remove_file(&path).ok();
    }

    // ─── `from_mle` ───────────────────────────────────────────────────

    /// A `fit_state.toml` the way a completed method leaf writes it, with
    /// only the fields `from_mle` reads populated.
    fn write_fit_state(dir: &Path, values: &[(&str, f64)]) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let mut body = String::from(
            "schema = \"camdl.fit-state/2\"\nmethod = \"if2\"\nseed = 1\ntimestamp = \"2026-01-01T00:00:00Z\"\n\
             best_loglik = -10.0\ninitial_loglik = -20.0\nbest_chain = 1\nn_chains = 2\n\n\
             [start_values]\n");
        for (k, v) in values {
            body.push_str(&format!("{k} = {v}\n"));
        }
        body.push_str("\n[rw_sd]\n");
        let path = dir.join("fit_state.toml");
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn from_mle_reads_the_stored_point_estimate() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta",  0.3, None, Some((0.0, 1.0))),
                mk_param("gamma", 0.1, None, Some((0.0, 1.0))),
            ],
            &["beta", "gamma"],
        );
        let dir = std::env::temp_dir().join(format!(
            "camdl_from_mle_leaf_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let state = write_fit_state(&dir, &[("beta", 0.55), ("gamma", 0.22)]);
        let starts = draw(&resolved, &from_mle(&state), 2, 0).unwrap();
        for cs in &starts.starts {
            assert!((cs.values["beta"]  - 0.55).abs() < 1e-12);
            assert!((cs.values["gamma"] - 0.22).abs() < 1e-12);
            match &cs.source {
                InitSource::MlePoint { path } => assert_eq!(path, &state),
                other => panic!("unexpected: {:?}", other),
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    // ─── `from_posterior` ──────────────────────────────────────────────

    // ─── The bounded retry ───────────────────────────────────────────────

    /// A point rule or `from_table` never redraws; every drawing spread rule
    /// admits a fresh draw at any chain count.
    #[test]
    fn can_redraw_is_a_property_of_the_rule() {
        assert!(!can_redraw(&ChainStarts::Point(Point::Declared)));
        assert!(!can_redraw(&ChainStarts::Point(Point::FromMle { source: super::super::starts::Handle("@a".into()) })));
        assert!(!can_redraw(&ChainStarts::Spread(Spread::FromTable { path: "s.tsv".into() })));
        assert!(can_redraw(&ChainStarts::Spread(Spread::Uniform)));
        assert!(can_redraw(&ChainStarts::Spread(Spread::Lhs)));
        assert!(can_redraw(&ChainStarts::Spread(Spread::UniformUnconstrained)));
        assert!(can_redraw(&ChainStarts::Spread(Spread::FromPrior)));
        assert!(can_redraw(&ChainStarts::Spread(Spread::FromPosterior { source: super::super::starts::Handle("d.tsv".into()), chains: None })));
    }

    /// A redraw is a fresh draw under the same rule — a different point,
    /// reproducible from `(seed, attempt)`, and a different one per attempt.
    #[test]
    fn redraw_gives_a_fresh_reproducible_point_under_the_same_rule() {
        let fx = mk_resolved(
            vec![
                mk_param("beta", 0.3, Some(ir::parameter::PriorDist::LogNormal(
                    ir::parameter::LogNormalPrior { mu: -1.0, sigma: 0.5 })), Some((0.01, 5.0))),
                mk_param("gamma", 0.1, Some(ir::parameter::PriorDist::LogNormal(
                    ir::parameter::LogNormalPrior { mu: -2.0, sigma: 0.5 })), Some((0.01, 1.0))),
            ],
            &["beta", "gamma"],
        );
        let ds = draw_specs_of(fx.layout.estimated());
        let ctx = StartContext {
            layout: &fx.layout,
            draw_specs: &ds,
            priors: &fx.priors,
            check_model: None,
        };
        for rule in [
            ChainStarts::Spread(Spread::FromPrior),
            ChainStarts::Spread(Spread::UniformUnconstrained),
            ChainStarts::Spread(Spread::Lhs),
            ChainStarts::Spread(Spread::Uniform),
        ] {
            let starts = ResolvedStarts::bare(rule.clone());
            let first = draw_chain_starts(&ctx, &starts, 3, 7).unwrap();
            for chain_id in 0..3 {
                let a1 = redraw_chain_start(&ctx, &starts, 3, chain_id, 7, 1).unwrap().start;
                let a1_again = redraw_chain_start(&ctx, &starts, 3, chain_id, 7, 1).unwrap().start;
                let a2 = redraw_chain_start(&ctx, &starts, 3, chain_id, 7, 2).unwrap().start;
                assert_eq!(a1.chain_id, chain_id);
                assert_eq!(a1.values, a1_again.values, "{rule}: a redraw is reproducible");
                assert_ne!(a1.values["beta"], first.starts[chain_id].values["beta"],
                    "{rule} chain {chain_id}: a redraw is a different point");
                assert_ne!(a1.values["beta"], a2.values["beta"],
                    "{rule} chain {chain_id}: each attempt is its own draw");
                // In bounds, like any draw under the rule.
                assert!(a1.values["beta"] > 0.01 && a1.values["beta"] < 5.0);
            }
        }
    }

    /// The record carries every attempt: rejected rows first, then the
    /// chain's final start as `accepted` or `refused`, in (chain, attempt)
    /// order, and the writer spells the columns a reader joins on.
    #[test]
    fn records_and_the_writer_carry_every_attempt() {
        let fx = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let base_specs = fx.layout.estimated();
        let mut drawn = draw(&fx, &ResolvedStarts::bare(ChainStarts::Spread(Spread::Lhs)), 2, 1)
            .unwrap();
        let redrawn = ChainStart {
            chain_id: 1,
            origin: "1".to_string(),
            parent_chain: None,
            values: HashMap::from([("beta".to_string(), 0.42)]),
            source: InitSource::LhsCell { row: 1 },
        };
        drawn = drawn.with_retry_outcome(
            vec![None, Some(redrawn)],
            vec![RejectedStart {
                chain_id: 1, attempt: 0,
                values: HashMap::from([("beta".to_string(), 0.99)]),
                reason: "EssCollapsed at obs_window=3".into(), ess: Some(1.02),
            }],
            vec![],
        );
        let rows = drawn.records(base_specs);
        let shape: Vec<(ChainIndex, usize, &str)> = rows.iter().map(|r| (r.chain_id, r.attempt, r.status)).collect();
        assert_eq!(shape, vec![
            (ChainIndex(0), 0, "accepted"), (ChainIndex(1), 0, "rejected"), (ChainIndex(1), 1, "accepted"),
        ]);
        assert_eq!(rows[1].values, vec![0.99]);
        assert_eq!(rows[1].ess, Some(1.02));
        assert_eq!(rows[2].values, vec![0.42], "the accepted row is the redraw");
        assert_eq!(drawn.starts[1].values["beta"], 0.42, "the chain runs from the redraw");

        let dir = std::env::temp_dir().join(format!(
            "camdl_chain_starts_retry_{}_{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        write_chain_starts_tsv(&crate::fit::output::DirWriter::new(&dir), base_specs, &drawn.rule, &rows).unwrap();
        let text = std::fs::read_to_string(dir.join("chain_starts.tsv")).unwrap();
        assert!(text.starts_with("# camdl chain_starts; starts=lhs; chains=2; kind=spread; retried=1\n"), "{text}");
        let header = text.lines().find(|l| !l.starts_with('#')).unwrap();
        assert_eq!(header, "chain_id\tattempt\tstatus\tsource\torigin\tparent_chain\tbeta\tess\treason");
        assert!(text.contains("1\t0\trejected\tlhs:chain-1\t1\t\t0.99\t1.020\tEssCollapsed at obs_window=3"), "{text}");
        assert!(text.contains("1\t1\taccepted\tlhs:chain-1\t1\t\t0.42\t\t\n"), "{text}");
        std::fs::remove_dir_all(&dir).ok();

        // A chain whose last attempt failed too is `refused`, preserving any
        // earlier rejected attempts on that chain.
        let refused = drawn.clone().with_retry_outcome(vec![None, None], vec![], vec![1]);
        let rows = refused.records(base_specs);
        assert_eq!(rows.iter().rev().find(|r| r.chain_id == ChainIndex(1)).unwrap().status, "refused");

        // A chain the run dropped after it started is `skipped`, with the
        // reason; the rejected attempts before it are unchanged.
        let skipped = drawn.clone().with_skipped(vec![(1, "PF degenerate: EssCollapsed".into())]);
        let rows = skipped.records(base_specs);
        let shape: Vec<(ChainIndex, usize, &str)> = rows.iter().map(|r| (r.chain_id, r.attempt, r.status)).collect();
        assert_eq!(shape, vec![
            (ChainIndex(0), 0, "accepted"), (ChainIndex(1), 0, "rejected"), (ChainIndex(1), 1, "skipped"),
        ]);
        assert_eq!(rows[2].reason, "PF degenerate: EssCollapsed");
    }

    fn posterior_rows(starts: &DrawnStarts) -> Vec<usize> {
        starts.starts.iter().map(|cs| match &cs.source {
            InitSource::PosteriorRow { row, .. } => *row,
            other => panic!("unexpected source {other:?}"),
        }).collect()
    }

    /// A file with exactly as many rows as chains: every row is used once.
    /// Drawn with replacement, 8 chains over 8 rows would reuse some rows and
    /// skip others.
    #[test]
    fn from_posterior_assigns_distinct_rows_when_the_file_has_enough() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let path = write_tmp("from_post_exact",
            "beta\n0.10\n0.20\n0.30\n0.40\n0.50\n0.60\n0.70\n0.80\n");
        for seed in [1, 42, 7, 2026] {
            let rows = posterior_rows(&draw(&resolved, &from_posterior(&path), 8, seed).unwrap());
            let mut sorted = rows.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..8).collect::<Vec<_>>(),
                "seed {seed}: 8 chains over 8 rows must use each row once, got {rows:?}");
            // Deterministic by seed.
            assert_eq!(rows, posterior_rows(&draw(&resolved, &from_posterior(&path), 8, seed).unwrap()));
        }
        // More rows than chains: still distinct, and a different seed gives a
        // different assignment.
        let rows_a = posterior_rows(&draw(&resolved, &from_posterior(&path), 4, 1).unwrap());
        let rows_b = posterior_rows(&draw(&resolved, &from_posterior(&path), 4, 2).unwrap());
        assert_eq!(rows_a.iter().collect::<HashSet<_>>().len(), 4, "{rows_a:?}");
        assert_ne!(rows_a, rows_b, "the assignment must depend on the seed");
        std::fs::remove_file(&path).ok();
    }

    /// Fewer rows than chains: every row is used before any is reused, so the
    /// reuse is spread evenly (each row by 50 / 4 = 12 or 13 chains).
    #[test]
    fn from_posterior_with_fewer_rows_than_chains_uses_every_row_evenly() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let path = write_tmp("from_post_sampling",
            "beta\n0.10\n0.20\n0.30\n0.40\n");
        let rows = posterior_rows(&draw(&resolved, &from_posterior(&path), 50, 42).unwrap());
        let mut counts = [0usize; 4];
        for r in &rows { counts[*r] += 1; }
        assert!(counts.iter().all(|&c| c == 12 || c == 13), "uneven reuse: {counts:?}");
        let first_four: HashSet<usize> = rows[..4].iter().copied().collect();
        assert_eq!(first_four.len(), 4, "the first four chains must take the four rows: {rows:?}");
        std::fs::remove_file(&path).ok();
    }

    /// gh#1056: a chain subset draws only that subset's rows, and a start's
    /// provenance still names the row's index in the whole file.
    #[test]
    fn from_posterior_with_chains_draws_only_those_chains_rows() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        // Chain 1 sits in another mode (0.9); chains 0 and 2 near 0.1-0.3.
        let path = write_tmp("from_post_chains",
            "chain\tdraw\tbeta\n0\t0\t0.10\n0\t1\t0.11\n1\t0\t0.90\n1\t1\t0.91\n2\t0\t0.30\n2\t1\t0.31\n");
        let starts = draw(&resolved, &from_posterior_chains(&path, vec![0, 2]), 60, 7).unwrap();
        for cs in &starts.starts {
            let b = cs.values["beta"];
            assert!(b < 0.5, "chain 1's row ({b}) drawn though only chains 0 and 2 were named");
            match &cs.source {
                InitSource::PosteriorRow { row, .. } => assert!(![2, 3].contains(row), "row {row}"),
                other => panic!("unexpected source {other:?}"),
            }
        }
        let used: HashSet<i64> = starts.starts.iter()
            .map(|cs| (cs.values["beta"] * 100.0).round() as i64).collect();
        assert!(used.len() >= 3, "expected the four eligible rows to be used, got {used:?}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_posterior_with_chains_refuses_absent_chains_and_an_unkeyed_file() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let keyed = write_tmp("from_post_chains_absent", "chain\tbeta\n0\t0.1\n1\t0.2\n");
        let err = draw(&resolved, &from_posterior_chains(&keyed, vec![1, 5]), 2, 1).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("chain(s) 5") && msg.contains("Chains present: 0, 1"), "{msg}");
        let unkeyed = write_tmp("from_post_chains_unkeyed", "beta\n0.1\n0.2\n");
        let msg = draw(&resolved, &from_posterior_chains(&unkeyed, vec![0]), 2, 1).unwrap_err().to_string();
        assert!(msg.contains("no `chain` column"), "{msg}");
        std::fs::remove_file(&keyed).ok();
        std::fs::remove_file(&unkeyed).ok();
    }

    #[test]
    fn from_posterior_missing_column_is_hard_error() {
        // gh#274: an explicitly-requested from_posterior source whose
        // draws TSV lacks a column for an estimated parameter must be a
        // hard error — never a silent bounds-uniform fallback (which on a
        // stiff model starts the chains at extreme uniform draws and
        // crashes at the first emit). `gamma` is estimated but absent
        // from the file.
        let resolved = mk_resolved(
            vec![
                mk_param("beta",  0.3, None, Some((0.0, 1.0))),
                mk_param("gamma", 0.1, None, Some((0.0, 1.0))),
            ],
            &["beta", "gamma"],
        );
        let path = write_tmp("from_post_missing_col",
            "beta\n0.10\n0.20\n0.30\n");
        let err = draw(&resolved, &from_posterior(&path), 4, 42).unwrap_err();
        let msg = err.to_string();
        // names the file, the missing column, and hints the fix.
        assert!(msg.contains(&path.display().to_string()),
            "error must name the file: {}", msg);
        assert!(msg.contains("gamma"),
            "error must name the missing column: {}", msg);
        assert!(msg.contains("column"),
            "error must hint the one-column-per-parameter fix: {}", msg);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_posterior_unparseable_cell_is_hard_error() {
        // gh#274: a matched column whose value won't parse as f64 is a
        // hard error for an explicit source, not a silent base-value
        // substitution. The check is deterministic (all rows validated
        // up front), so it fires regardless of which rows get sampled.
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let path = write_tmp("from_post_bad_cell",
            "beta\n0.10\nnotanumber\n0.30\n");
        let err = draw(&resolved, &from_posterior(&path), 4, 42).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&path.display().to_string()),
            "error must name the file: {}", msg);
        assert!(msg.contains("beta"),
            "error must name the offending column: {}", msg);
        assert!(msg.contains("notanumber"),
            "error must name the offending value: {}", msg);
        std::fs::remove_file(&path).ok();
    }

    // ─── `from_prior` ──────────────────────────────────────────────────

    #[test]
    fn from_prior_falls_back_to_bounds_uniform_with_warning_for_no_prior_params() {
        // beta has a prior, gamma does not. Both are bounded — the
        // fallback uniform-on-bounds path must engage for gamma.
        let resolved = mk_resolved(
            vec![
                mk_param("beta", 0.3,
                    Some(ir::parameter::PriorDist::Uniform(
                        ir::parameter::UniformPrior { lower: 0.0, upper: 1.0 })),
                    Some((0.0, 1.0))),
                mk_param("gamma", 0.1, None, Some((0.0, 1.0))),
            ],
            &["beta", "gamma"],
        );
        let starts = draw(&resolved, &ResolvedStarts::bare(ChainStarts::from_prior()), 4, 42)
            .unwrap();
        for cs in &starts.starts {
            assert!(cs.values.contains_key("beta"));
            assert!(cs.values.contains_key("gamma"));
            let b = cs.values["beta"];
            let g = cs.values["gamma"];
            assert!((0.0..=1.0).contains(&b));
            assert!((0.0..=1.0).contains(&g));
            match &cs.source {
                InitSource::PriorDraw { .. } => {}
                other => panic!("unexpected source: {:?}", other),
            }
        }
    }

    #[test]
    fn from_prior_uses_the_resolved_prior_not_just_the_model_declaration() {
        // The model declares nothing; the resolved prior (as a fit.toml
        // `prior = { uniform = ... }` would supply through the precedence
        // resolver) is Uniform(0.4, 0.5). Every draw must land in it: the
        // draw reads the prior the sampler scores against, not the model
        // alone.
        let fx = mk_resolved(
            vec![mk_param("beta", 0.42, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let priors = vec![(
            "beta".to_string(),
            Prior::Fixed(Density::Uniform { lower: 0.4, upper: 0.5 }),
        )];
        let ds = draw_specs_of(fx.layout.estimated());
        let ctx = StartContext {
            layout: &fx.layout,
            draw_specs: &ds,
            priors: &priors,
            check_model: None,
        };
        let starts = draw_chain_starts(
            &ctx, &ResolvedStarts::bare(ChainStarts::from_prior()), 32, 7,
        ).unwrap();
        for cs in &starts.starts {
            let v = cs.values["beta"];
            assert!((0.4 - 1e-9..=0.5 + 1e-9).contains(&v),
                "draw {} outside the resolved prior [0.4, 0.5]", v);
        }
    }

    /// A drawn start within rounding of a bound is redrawn.
    /// beta(0.05, 1) on [0, 1] puts (1e-10)^0.05 ≈ 32% of its draws below
    /// 1e-10, within rounding of 0 on the interval map; after the redraws
    /// none of 32 chains is left there (each has 0.32^11 ≈ 4e-6 of staying).
    #[test]
    fn from_prior_redraws_a_start_within_rounding_of_a_bound() {
        let fx = mk_resolved(
            vec![mk_param("beta", 0.42, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let base_specs = fx.layout.estimated();
        let ds = draw_specs_of(base_specs);
        let priors = vec![(
            "beta".to_string(),
            Prior::Fixed(Density::Beta { alpha: 0.05, beta: 1.0 }),
        )];
        let ctx = StartContext {
            layout: &fx.layout,
            draw_specs: &ds,
            priors: &priors,
            check_model: None,
        };
        let rule = ResolvedStarts::bare(ChainStarts::from_prior());
        let once = draw_chain_starts_once(&ctx, &rule, 32, 7).unwrap();
        let on_end = |d: &DrawnStarts| d.starts.iter()
            .filter(|cs| base_specs[0].transform.within_rounding_of_an_end(cs.values["beta"]))
            .count();
        assert!(on_end(&once) >= 4, "precondition: the prior draws within rounding of 0");
        let drawn = draw_chain_starts(&ctx, &rule, 32, 7).unwrap();
        assert_eq!(on_end(&drawn), 0, "a drawn start within rounding of a bound is redrawn");
        let ids: Vec<usize> = drawn.starts.iter().map(|cs| cs.chain_id).collect();
        assert_eq!(ids, (0..32).collect::<Vec<_>>());
        for (a, b) in once.starts.iter().zip(&drawn.starts) {
            if !base_specs[0].transform.within_rounding_of_an_end(a.values["beta"]) {
                assert_eq!(a.values["beta"], b.values["beta"], "a start off the bounds is kept");
            }
        }
    }

    /// A start the user gave (`single`) is not redrawn when on a bound — it is
    /// left for the refusal. `uniform` draws chain 0 too, so it does not use
    /// the written start on the bound.
    #[test]
    fn a_given_start_on_a_bound_is_not_redrawn() {
        let fx = mk_resolved(
            vec![mk_param("beta", 0.0, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let ds = draw_specs_of(fx.layout.estimated());
        let ctx = StartContext {
            layout: &fx.layout,
            draw_specs: &ds,
            priors: &fx.priors,
            check_model: None,
        };
        let drawn = draw_chain_starts(&ctx, &ResolvedStarts::bare(ChainStarts::Point(Point::Declared)), 4, 3).unwrap();
        assert_eq!(drawn.starts[0].values["beta"], 0.0);
    }

    /// An estimated `real` parameter `shift` declaring no range, with
    /// `prior ~ normal(-1, 1)`, and the spec the runner builds for it: the
    /// runner's own search box and transform, not a test-local choice.
    fn unbounded_real() -> TestFixture {
        unbounded(ir::parameter::ParamKind::Real)
    }

    /// As [`unbounded_real`], for a parameter of `kind`.
    fn unbounded(kind: ir::parameter::ParamKind) -> TestFixture {
        let mut p = mk_param("shift", 0.5,
            Some(ir::parameter::PriorDist::Normal(
                ir::parameter::NormalPrior { mean: -1.0, sd: 1.0 })),
            None);
        p.param_kind = Some(kind);
        let (lower, upper) = crate::fit::runner::resolve_search_box("shift", None, &p).unwrap();
        let transform = crate::fit::runner::derive_transform_with_bounds(kind, (lower, upper)).unwrap();
        let spec = EstimatedSpec {
            name: "shift".into(), index: 0, transform, written_start: Some(0.5),
        };
        let layout = ParameterLayout::new(vec!["shift".into()], vec![], vec![spec], vec![]).unwrap();
        let priors = vec![(
            "shift".into(),
            Prior::Fixed(Density::Normal { mean: -1.0, sd: 1.0 }),
        )];
        TestFixture { layout, priors }
    }

    #[test]
    fn a_box_spreading_rule_refuses_an_unbounded_real_parameter() {
        let fx = unbounded_real();
        let ds = draw_specs_of(fx.layout.estimated());
        let ctx = StartContext {
            layout: &fx.layout,
            draw_specs: &ds,
            priors: &fx.priors,
            check_model: None,
        };
        for rule in [Spread::Uniform, Spread::Lhs, Spread::UniformUnconstrained] {
            let rule = ChainStarts::Spread(rule);
            for n_chains in [1, 4] {
                let err = draw_chain_starts(&ctx, &ResolvedStarts::bare(rule.clone()), n_chains, 1)
                    .expect_err("no box to draw within")
                    .to_string();
                assert!(err.contains("these parameters have no finite one: `shift` [-inf, inf]."),
                    "{} (n={n_chains}): {err}", rule.spelled());
                assert!(err.contains("`from_prior`") && err.contains("bounds = [lo, hi]"),
                    "{} (n={n_chains}): {err}", rule.spelled());
            }
        }
    }

    #[test]
    fn a_box_spreading_rule_refuses_an_unbounded_rate_parameter() {
        let fx = unbounded(ir::parameter::ParamKind::Rate);
        assert!(matches!(fx.layout.estimated()[0].transform, Transform::LowerBounded { .. }));
        let ds = draw_specs_of(fx.layout.estimated());
        let ctx = StartContext {
            layout: &fx.layout,
            draw_specs: &ds,
            priors: &fx.priors,
            check_model: None,
        };
        for rule in [Spread::Uniform, Spread::Lhs, Spread::UniformUnconstrained] {
            let rule = ChainStarts::Spread(rule);
            let err = draw_chain_starts(&ctx, &ResolvedStarts::bare(rule.clone()), 4, 1)
                .expect_err("[0, inf) has no box to draw within")
                .to_string();
            assert!(err.contains("these parameters have no finite one: `shift` [0, inf]."),
                "{}: {err}", rule.spelled());
        }
    }

    #[test]
    fn from_prior_starts_an_unbounded_real_parameter_below_zero() {
        let fx = unbounded_real();
        let ds = draw_specs_of(fx.layout.estimated());
        let ctx = StartContext {
            layout: &fx.layout,
            draw_specs: &ds,
            priors: &fx.priors,
            check_model: None,
        };
        let starts = draw_chain_starts(
            &ctx, &ResolvedStarts::bare(ChainStarts::from_prior()), 32, 7,
        ).unwrap();
        let negative = starts.starts.iter().filter(|cs| cs.values["shift"] < 0.0).count();
        // normal(-1, 1) puts 84% of its mass below zero.
        assert!(negative >= 16, "{negative} of 32 starts below zero");
    }

    #[test]
    fn from_prior_refuses_a_flat_prior_with_no_bounds() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, None)],
            &["beta"],
        );
        let err = draw(&resolved, &ResolvedStarts::bare(ChainStarts::from_prior()), 2, 1)
            .unwrap_err();
        assert!(matches!(err, InitError::NoPriorAndNoBounds { .. }), "{err}");
    }

    // ─── Estimate-set domain invariant (per-variant) ──────────────────

    #[test]
    fn from_params_chainstart_values_restricted_to_estimate_set() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta",  0.3, None, Some((0.0, 1.0))),
                mk_param("gamma", 0.1, None, Some((0.0, 1.0))),
                mk_param("N0", 1000.0, None, None),
            ],
            &["beta"],
        );
        let path = write_tmp("from_params_extra",
            "beta = 0.42\ngamma = 0.12\nN0 = 999\nextra_param = 1.0\n");
        let starts = draw(&resolved, &from_params(&path), 1, 0).unwrap();
        let keys: HashSet<&str> = starts.starts[0].values.keys()
            .map(String::as_str).collect();
        assert_eq!(keys, HashSet::from(["beta"]));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_mle_chainstart_values_restricted_to_estimate_set() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta",  0.3, None, Some((0.0, 1.0))),
                mk_param("rho",   0.1, None, Some((0.0, 1.0))),
            ],
            &["beta"],
        );
        let dir = std::env::temp_dir().join(format!(
            "camdl_from_mle_restricted_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let state = write_fit_state(&dir, &[("beta", 0.66), ("rho", 0.05)]);
        let starts = draw(&resolved, &from_mle(&state), 1, 0).unwrap();
        let keys: HashSet<&str> = starts.starts[0].values.keys()
            .map(String::as_str).collect();
        assert_eq!(keys, HashSet::from(["beta"]));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn from_posterior_chainstart_values_restricted_to_estimate_set() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta",  0.3, None, Some((0.0, 1.0))),
                mk_param("rho",   0.1, None, Some((0.0, 1.0))),
            ],
            &["beta"],
        );
        let path = write_tmp("from_post_restricted",
            "beta\trho\n0.42\t0.05\n");
        let starts = draw(&resolved, &from_posterior(&path), 1, 0).unwrap();
        let keys: HashSet<&str> = starts.starts[0].values.keys()
            .map(String::as_str).collect();
        assert_eq!(keys, HashSet::from(["beta"]));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_prior_chainstart_values_restricted_to_estimate_set() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta",  0.3,
                    Some(ir::parameter::PriorDist::Uniform(
                        ir::parameter::UniformPrior { lower: 0.0, upper: 1.0 })),
                    Some((0.0, 1.0))),
                mk_param("rho",   0.1, None, Some((0.0, 1.0))),
            ],
            &["beta"],
        );
        let starts = draw(&resolved, &ResolvedStarts::bare(ChainStarts::from_prior()), 1, 0)
            .unwrap();
        let keys: HashSet<&str> = starts.starts[0].values.keys()
            .map(String::as_str).collect();
        assert_eq!(keys, HashSet::from(["beta"]));
    }

    /// gh#885: the one explanation the three all-chains-refused errors share
    /// says both halves — why an unscoreable start happens, and what to do.
    ///
    /// The halves are asserted separately because each was missing somewhere
    /// before: `runner.rs`'s IF2 bail and `pgas.rs`'s start refusal gave
    /// advice without the reason, and the IF2 one recommended tightening the
    /// bounds without saying which direction helps or why.
    #[test]
    fn the_shared_refusal_advice_carries_the_reason_and_the_remedies() {
        let a = UNSCOREABLE_START_ADVICE;
        // The reason (gh#876): the standardised distance, and that it scales.
        assert!(a.contains("standard deviations"), "{a}");
        assert!(a.contains("square root of the population"), "{a}");
        // The remedies, all three.
        assert!(a.contains("`starts = \"single\"`"), "{a}");
        assert!(a.contains("`starts = \"from_prior\"`"), "{a}");
        assert!(a.contains("`particles`"), "{a}");
        // And the anti-remedy, which two of the three messages used to imply.
        assert!(a.contains("widening the parameter bounds"), "{a}");
        assert!(a.contains("more likely, not less"), "{a}");
    }

    /// gh#899: no message this crate emits may *recommend* `--init`. The flag
    /// was removed from `fit run` with the `[stages]` → `[method]` split and
    /// from `camdl profile` by gh#889; chain starts are a `--starts` rule.
    /// Three no-finite-anchor refusals (PGAS, PMMH, IF2) kept telling the user
    /// to "try `--init lhs`", which `fit run` answers by refusing to parse.
    ///
    /// Scan every `.rs` under the cli crate's `src/` and flag any production
    /// line naming `--init ` (the trailing space excludes the live
    /// `simulate --init-state`). One shape is allowed: the removed-flag
    /// corrector's `--init <mode>: write `<replacement>`.` line, which names
    /// the removed flag only to say what replaced it. Comment lines and test
    /// code are skipped, so a comment recording the history stays legal.
    #[test]
    fn no_emitted_message_recommends_the_removed_init_flag() {
        let src_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut offenders: Vec<String> = Vec::new();
        let mut stack = vec![src_root.clone()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let rel = path.strip_prefix(&src_root).unwrap()
                    .to_string_lossy().replace('\\', "/");
                let text = std::fs::read_to_string(&path).unwrap();
                let mut in_test = false;
                for line in text.lines() {
                    let trimmed = line.trim_start();
                    if trimmed.starts_with("#[cfg(test)]")
                        || trimmed.starts_with("#[test]")
                        || trimmed.starts_with("mod tests")
                    {
                        in_test = true;
                    }
                    if in_test || trimmed.starts_with("//") {
                        continue;
                    }
                    if !line.contains("--init ") || line.contains("--init-state") {
                        continue;
                    }
                    // The removed-flag corrector: names the flag, then says
                    // what to write instead.
                    if line.contains(": write ") {
                        continue;
                    }
                    offenders.push(format!("{}: {}", rel, line.trim()));
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "`--init` was removed — these emitted messages recommend a flag \
             `camdl fit run` refuses to parse; say `--starts` instead \
             (gh#899):\n{}",
            offenders.join("\n")
        );
    }

    // ─── Per-variant provenance tag check ─────────────────────────────

    #[test]
    fn every_rule_records_its_provenance_tag() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3,
                Some(ir::parameter::PriorDist::Uniform(
                    ir::parameter::UniformPrior { lower: 0.0, upper: 1.0 })),
                Some((0.0, 1.0)))],
            &["beta"],
        );
        let params = write_tmp("tag_params", "beta = 0.42\n");
        let post = write_tmp("tag_post", "beta\n0.42\n");
        let dir = std::env::temp_dir().join(format!(
            "camdl_tag_mle_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let state = write_fit_state(&dir, &[("beta", 0.42)]);
        let cases: Vec<(ResolvedStarts, &str)> = vec![
            (from_params(&params), "params_point"),
            (from_mle(&state), "mle_point"),
            (from_posterior(&post), "posterior_row"),
            (ResolvedStarts::bare(ChainStarts::from_prior()), "prior_draw"),
            (ResolvedStarts::bare(ChainStarts::Point(Point::Declared)), "written_start"),
            (ResolvedStarts::bare(ChainStarts::Spread(Spread::Lhs)), "lhs_cell"),
            (ResolvedStarts::bare(ChainStarts::Spread(Spread::Uniform)), "uniform_draw"),
            (ResolvedStarts::bare(ChainStarts::uniform_unconstrained()), "unconstrained_draw"),
        ];
        for (starts, tag) in cases {
            let drawn = draw(&resolved, &starts, 2, 42).unwrap();
            assert_eq!(drawn.starts[1].source.tag(), tag, "{}", starts.rule.spelled());
        }
        std::fs::remove_file(&params).ok();
        std::fs::remove_file(&post).ok();
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn single_puts_every_chain_at_the_written_starts() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let starts = draw(
            &resolved, &ResolvedStarts::bare(ChainStarts::Point(Point::Declared)), 3, 0,
        ).unwrap();
        for cs in &starts.starts {
            assert!((cs.values["beta"] - 0.3).abs() < 1e-12);
            assert!(matches!(cs.source, InitSource::WrittenStart));
        }
    }

    #[test]
    fn spread_rules_draw_at_one_chain() {
        let fx = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let specs = draw_specs_of(fx.layout.estimated());
        // Each drawing spread rule at n_chains = 1 calls its sampler directly
        // rather than collapsing to one point.
        let uniform = draw(&fx, &ResolvedStarts::bare(ChainStarts::Spread(Spread::Uniform)), 1, 7).unwrap();
        assert_eq!(uniform.starts.len(), 1);
        assert!(matches!(uniform.starts[0].source, InitSource::UniformDraw { .. }));
        assert_eq!(
            uniform.starts[0].values["beta"],
            super::super::init::draw_param_uniform(&specs[0], 7, 0, 0, 0, 0),
        );

        let lhs = draw(&fx, &ResolvedStarts::bare(ChainStarts::Spread(Spread::Lhs)), 1, 7).unwrap();
        assert_eq!(lhs.starts.len(), 1);
        assert!(matches!(lhs.starts[0].source, InitSource::LhsCell { .. }));
        assert_eq!(
            lhs.starts[0].values["beta"],
            super::super::init::build_lhs_chain_starts(&specs, 1, 7)[0]["beta"],
        );

        let uu = draw(&fx, &ResolvedStarts::bare(ChainStarts::uniform_unconstrained()), 1, 7).unwrap();
        assert_eq!(uu.starts.len(), 1);
        assert!(matches!(uu.starts[0].source, InitSource::UnconstrainedDraw { .. }));
        assert_eq!(
            uu.starts[0].values["beta"],
            super::super::init::draw_param_uniform_unconstrained(&specs[0], 7, 0, 0, 0, 0),
        );
    }

    #[test]
    fn a_sourced_rule_without_its_source_is_a_wiring_error() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let starts = ResolvedStarts::bare(ChainStarts::Point(Point::FromMle {
            source: super::super::starts::Handle("@x".into()),
        }));
        let err = draw(&resolved, &starts, 2, 0).unwrap_err();
        assert!(matches!(err, InitError::Unresolved { .. }), "{err}");
    }

    // ─── Reproducible chain starts: invariants 2a–2e, retries, unused notes ───

    #[test]
    fn keyed_rules_satisfy_2a_parameter_set_and_order_invariance() {
        use super::super::config_v2::StartScale;
        use super::super::init::StartDrawSpec;

        let mk_ctx = |names: &[&str]| {
            let mut params = Vec::new();
            for &n in names {
                let prior = if n == "alpha" {
                    Some(ir::parameter::PriorDist::Uniform(ir::parameter::UniformPrior {
                        lower: 0.1,
                        upper: 0.9,
                    }))
                } else {
                    None
                };
                params.push(mk_param(n, 0.5, prior, Some((0.05, 5.0))));
            }
            mk_resolved(params, names)
        };
        let ds_for = |names: &[&str]| -> Vec<StartDrawSpec> {
            names
                .iter()
                .map(|&n| StartDrawSpec {
                    name: n.into(),
                    draw_bounds: if n == "alpha" { (0.1, 0.9) } else { (0.1, 2.0) },
                    scale: if n == "alpha" { StartScale::Linear } else { StartScale::Log },
                })
                .collect()
        };

        let fx1 = mk_ctx(&["alpha", "beta", "gamma"]);
        let fx2 = mk_ctx(&["gamma", "alpha"]);
        let fx3 = mk_ctx(&["delta", "alpha", "gamma", "beta"]);
        let ds1 = ds_for(&["alpha", "beta", "gamma"]);
        let ds2 = ds_for(&["gamma", "alpha"]);
        let ds3 = ds_for(&["delta", "alpha", "gamma", "beta"]);

        for rule in [
            ChainStarts::uniform_unconstrained(),
            ChainStarts::Spread(Spread::Uniform),
            ChainStarts::from_prior(),
        ] {
            let rs = ResolvedStarts::bare(rule.clone());
            let d1 = draw_chain_starts(
                &StartContext { layout: &fx1.layout, draw_specs: &ds1, priors: &fx1.priors, check_model: None },
                &rs, 4, 7,
            ).unwrap();
            let d2 = draw_chain_starts(
                &StartContext { layout: &fx2.layout, draw_specs: &ds2, priors: &fx2.priors, check_model: None },
                &rs, 4, 7,
            ).unwrap();
            let d3 = draw_chain_starts(
                &StartContext { layout: &fx3.layout, draw_specs: &ds3, priors: &fx3.priors, check_model: None },
                &rs, 4, 7,
            ).unwrap();
            for c in 0..4 {
                assert_eq!(d1.starts[c].values["alpha"].to_bits(), d2.starts[c].values["alpha"].to_bits(), "{rule} alpha c={c}");
                assert_eq!(d1.starts[c].values["gamma"].to_bits(), d2.starts[c].values["gamma"].to_bits(), "{rule} gamma c={c}");
                assert_eq!(d1.starts[c].values["alpha"].to_bits(), d3.starts[c].values["alpha"].to_bits(), "{rule} alpha c={c}");
                assert_eq!(d1.starts[c].values["gamma"].to_bits(), d3.starts[c].values["gamma"].to_bits(), "{rule} gamma c={c}");
            }
        }
    }

    #[test]
    fn keyed_rules_satisfy_2b_bounds_invariance_with_fixed_starts() {
        use super::super::config_v2::StartScale;
        use super::super::init::StartDrawSpec;

        let mk_fx = |r0_bounds: (f64, f64)| {
            let p_r0 = mk_param("R0_term", 20.0, None, Some(r0_bounds));
            // Sibling with beta(0.05, 1) that triggers per-parameter off-end redraws under from_prior.
            let p_sib = mk_param(
                "sib",
                0.5,
                Some(ir::parameter::PriorDist::Beta(ir::parameter::BetaPrior { alpha: 0.05, beta: 1.0 })),
                Some((0.0, 1.0)),
            );
            mk_resolved(vec![p_r0, p_sib], &["R0_term", "sib"])
        };
        let fx_wide = mk_fx((1.0, 500.0));
        let fx_narrow = mk_fx((5.0, 200.0));
        let ds = vec![
            StartDrawSpec { name: "R0_term".into(), draw_bounds: (7.1, 82.0), scale: StartScale::Log },
            StartDrawSpec { name: "sib".into(), draw_bounds: (0.05, 0.95), scale: StartScale::Linear },
        ];

        for rule in [
            ChainStarts::uniform_unconstrained(),
            ChainStarts::Spread(Spread::Uniform),
            ChainStarts::from_prior(),
        ] {
            let rs = ResolvedStarts::bare(rule.clone());
            let d1 = draw_chain_starts(
                &StartContext { layout: &fx_wide.layout, draw_specs: &ds, priors: &fx_wide.priors, check_model: None },
                &rs, 16, 7,
            ).unwrap();
            let d2 = draw_chain_starts(
                &StartContext { layout: &fx_narrow.layout, draw_specs: &ds, priors: &fx_narrow.priors, check_model: None },
                &rs, 16, 7,
            ).unwrap();
            for c in 0..16 {
                assert_eq!(
                    d1.starts[c].values["R0_term"].to_bits(),
                    d2.starts[c].values["R0_term"].to_bits(),
                    "{rule} chain {c}: changing bounds moved R0_term despite fixed starts",
                );
            }
        }
    }

    #[test]
    fn keyed_rules_satisfy_2d_chain_count_and_2e_kind_and_model_position() {
        use super::super::config_v2::{EstimateSpecV2, StartScale};
        use ir::parameter::{ParamKind, ParamValue, Parameter, PriorSpec};

        let make_model = |params: Vec<Parameter>| ir::Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "t".into(),
            version: "0.3".into(),
            time_unit: "days".into(),
            description: None,
            origin: None,
            origin_rata_die: None,
            compartments: vec![],
            transitions: vec![],
            noise_processes: vec![],
            ode_equations: vec![],
            time_functions: vec![],
            tables: vec![],
            interventions: vec![],
            observations: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: params,
            initial_conditions: ir::model::InitialConditions::default(),
            output: ir::model::OutputConfig {
                times: ir::model::OutputSchedule::AtTimes(vec![]),
                trajectory: true,
                observations: false,
            },
            simulation: ir::model::SimulationConfig {
                t_start: 0.0,
                t_end: 1.0,
                dt: None,
                rng_seed: None,
                integrator: Default::default(),
                t_end_anchor: None,
                t_start_anchor: None,
            },
            presets: vec![],
            model_structure: None,
            balance: None,
            identity_tracked_compartments: vec![],
            quantities: vec![],
            contrasts: vec![],
            lets: Vec::new(),
        };

        // Model A: `p` is `probability` at position 0.
        let model_a = make_model(vec![Parameter {
            name: "p".into(),
            value: ParamValue::Estimated { init: None, bounds: Some((0.01, 0.99)), prior: PriorSpec::Flat },
            param_kind: Some(ParamKind::Probability),
            param_dim: None,
        }]);
        // Model B: `p` is `rate in [0.001, 10]` at position 2 (after two fixed params).
        let model_b = make_model(vec![
            Parameter {
                name: "x1".into(),
                value: ParamValue::Fixed { value: 1.0 },
                param_kind: Some(ParamKind::Positive),
                param_dim: None,
            },
            Parameter {
                name: "x2".into(),
                value: ParamValue::Fixed { value: 2.0 },
                param_kind: Some(ParamKind::Positive),
                param_dim: None,
            },
            Parameter {
                name: "p".into(),
                value: ParamValue::Estimated { init: None, bounds: Some((0.001, 10.0)), prior: PriorSpec::Flat },
                param_kind: Some(ParamKind::Rate),
                param_dim: None,
            },
        ]);

        for scale in [StartScale::Linear, StartScale::Log] {
            let mut est = indexmap::IndexMap::new();
            est.insert(
                "p".into(),
                EstimateSpecV2 {
                    bounds: None,
                    prior: None,
                    start: None,
                    starts: Some((0.1, 0.5)),
                    start_scale: Some(scale),
                },
            );
            let spec_a = EstimatedSpec {
                name: "p".into(),
                index: 0,
                transform: Transform::Interval { lo: 0.01, hi: 0.99 },
                written_start: None,
            };
            let spec_b = EstimatedSpec {
                name: "p".into(),
                index: 2,
                transform: Transform::LogInterval { lo: 0.001, hi: 10.0 },
                written_start: None,
            };
            let layout_a = ParameterLayout::new(vec!["p".into()], vec![], vec![spec_a], vec![]).unwrap();
            let layout_b = ParameterLayout::new(
                vec!["x1".into(), "x2".into(), "p".into()],
                vec![(0, 1.0), (1, 2.0)],
                vec![spec_b],
                vec![],
            )
            .unwrap();
            for rule in [ChainStarts::uniform_unconstrained(), ChainStarts::Spread(Spread::Uniform)] {
                let ds_a = crate::fit::runner::build_start_draw_specs(layout_a.estimated(), &est, &model_a, &rule).unwrap();
                let ds_b = crate::fit::runner::build_start_draw_specs(layout_b.estimated(), &est, &model_b, &rule).unwrap();
                let rs = ResolvedStarts::bare(rule.clone());
                let da_12 = draw_chain_starts(
                    &StartContext { layout: &layout_a, draw_specs: &ds_a, priors: &[], check_model: None },
                    &rs, 12, 7,
                ).unwrap();
                let db_4 = draw_chain_starts(
                    &StartContext { layout: &layout_b, draw_specs: &ds_b, priors: &[], check_model: None },
                    &rs, 4, 7,
                ).unwrap();
                let da_1 = draw_chain_starts(
                    &StartContext { layout: &layout_a, draw_specs: &ds_a, priors: &[], check_model: None },
                    &rs, 1, 7,
                ).unwrap();
                assert_eq!(da_1.starts[0].values["p"].to_bits(), da_12.starts[0].values["p"].to_bits());
                for c in 0..4 {
                    assert_eq!(
                        da_12.starts[c].values["p"].to_bits(),
                        db_4.starts[c].values["p"].to_bits(),
                        "2e + position + 2d failed for {rule} scale={scale:?} chain={c}",
                    );
                }
            }
        }
        // Also check 2d chain-count invariance under `from_prior` (both sampled prior
        // and flat-prior box fallback).
        let fp_fx = mk_resolved(
            vec![
                mk_param(
                    "alpha",
                    0.5,
                    Some(ir::parameter::PriorDist::Beta(ir::parameter::BetaPrior { alpha: 2.0, beta: 2.0 })),
                    Some((0.01, 0.99)),
                ),
                mk_param("beta", 0.5, None, Some((0.05, 5.0))),
            ],
            &["alpha", "beta"],
        );
        let fp_ds = vec![
            super::super::init::StartDrawSpec { name: "alpha".into(), draw_bounds: (0.01, 0.99), scale: StartScale::Linear },
            super::super::init::StartDrawSpec { name: "beta".into(), draw_bounds: (0.1, 2.0), scale: StartScale::Log },
        ];
        let fp_rs = ResolvedStarts::bare(ChainStarts::from_prior());
        let fp_1 = draw_chain_starts(&StartContext { layout: &fp_fx.layout, draw_specs: &fp_ds, priors: &fp_fx.priors, check_model: None }, &fp_rs, 1, 7).unwrap();
        let fp_4 = draw_chain_starts(&StartContext { layout: &fp_fx.layout, draw_specs: &fp_ds, priors: &fp_fx.priors, check_model: None }, &fp_rs, 4, 7).unwrap();
        let fp_12 = draw_chain_starts(&StartContext { layout: &fp_fx.layout, draw_specs: &fp_ds, priors: &fp_fx.priors, check_model: None }, &fp_rs, 12, 7).unwrap();
        for name in ["alpha", "beta"] {
            assert_eq!(fp_1.starts[0].values[name].to_bits(), fp_12.starts[0].values[name].to_bits(), "from_prior 2d c=0 {name}");
            for c in 0..4 {
                assert_eq!(fp_4.starts[c].values[name].to_bits(), fp_12.starts[c].values[name].to_bits(), "from_prior 2d c={c} {name}");
            }
        }
    }

    #[test]
    fn keyed_rules_satisfy_2c_range_change_keeps_sibling_and_unit_position() {
        use super::super::config_v2::StartScale;
        use super::super::init::StartDrawSpec;

        let fx = mk_resolved(
            vec![
                mk_param("alpha", 0.5, None, Some((0.01, 0.99))),
                mk_param("beta", 5.0, None, Some((0.5, 2000.0))),
            ],
            &["alpha", "beta"],
        );
        let a = StartDrawSpec { name: "alpha".into(), draw_bounds: (0.1, 0.9), scale: StartScale::Linear };
        let b_lin_1 = StartDrawSpec { name: "beta".into(), draw_bounds: (1.0, 10.0), scale: StartScale::Linear };
        let b_lin_2 = StartDrawSpec { name: "beta".into(), draw_bounds: (2.0, 20.0), scale: StartScale::Linear };
        let b_log_1 = StartDrawSpec { name: "beta".into(), draw_bounds: (1.0, 100.0), scale: StartScale::Log };
        let b_log_2 = StartDrawSpec { name: "beta".into(), draw_bounds: (10.0, 1000.0), scale: StartScale::Log };

        for rule in [ChainStarts::uniform_unconstrained(), ChainStarts::Spread(Spread::Uniform)] {
            let rs = ResolvedStarts::bare(rule.clone());
            let draw_with = |ds: &[StartDrawSpec]| {
                draw_chain_starts(
                    &StartContext { layout: &fx.layout, draw_specs: ds, priors: &fx.priors, check_model: None },
                    &rs, 6, 7,
                ).unwrap()
            };
            let s1 = draw_with(&[a.clone(), b_lin_1.clone()]);
            let s2 = draw_with(&[a.clone(), b_lin_2.clone()]);
            let sl1 = draw_with(&[a.clone(), b_log_1.clone()]);
            let sl2 = draw_with(&[a.clone(), b_log_2.clone()]);
            for c in 0..6 {
                assert_eq!(s1.starts[c].values["alpha"].to_bits(), s2.starts[c].values["alpha"].to_bits());
                assert_eq!(sl1.starts[c].values["alpha"].to_bits(), sl2.starts[c].values["alpha"].to_bits());
                // Linear normalized position preserved across [1, 10] -> [2, 20].
                let p1 = (s1.starts[c].values["beta"] - 1.0) / 9.0;
                let p2 = (s2.starts[c].values["beta"] - 2.0) / 18.0;
                assert!((p1 - p2).abs() < 1e-14, "{rule} chain {c} linear norm pos {p1} vs {p2}");
                // Log normalized position preserved across [1, 100] -> [10, 1000].
                let lp1 = (sl1.starts[c].values["beta"] / 1.0).ln() / (100.0_f64 / 1.0).ln();
                let lp2 = (sl2.starts[c].values["beta"] / 10.0).ln() / (1000.0_f64 / 10.0).ln();
                assert!((lp1 - lp2).abs() < 1e-14, "{rule} chain {c} log norm pos {lp1} vs {lp2}");
            }
        }
    }

    /// Issue 1: exercise the shipped `draw_chain_starts` -> `draw_keyed_chain`
    /// path when one parameter (`edge`) lands within rounding of a search bound
    /// at `off_end_attempt = 0` and must redraw, while sibling `sib` must keep
    /// the exact bit pattern it draws when `edge` never triggers a redraw.
    #[test]
    fn off_end_redraw_moves_only_the_boundary_parameter_through_draw_chain_starts() {
        use super::super::config_v2::StartScale;
        use super::super::init::StartDrawSpec;

        // Helper: baseline draw for `sib` alone (no `edge`, so never off-end).
        let sib_only_fx = mk_resolved(
            vec![mk_param(
                "sib",
                0.5,
                Some(ir::parameter::PriorDist::Uniform(ir::parameter::UniformPrior { lower: 0.1, upper: 0.9 })),
                Some((0.0, 1.0)),
            )],
            &["sib"],
        );
        let sib_only_ds = vec![StartDrawSpec {
            name: "sib".into(),
            draw_bounds: (0.1, 0.9),
            scale: StartScale::Linear,
        }];

        // (a) `from_prior`: `edge ~ Beta(0.05, 1)` on `[0, 1]` lands within rounding
        //     of 0 on ~32% of chains at `off_end_attempt = 0`.
        let fp_fx = mk_resolved(
            vec![
                mk_param(
                    "edge",
                    0.5,
                    Some(ir::parameter::PriorDist::Beta(ir::parameter::BetaPrior { alpha: 0.05, beta: 1.0 })),
                    Some((0.0, 1.0)),
                ),
                mk_param(
                    "sib",
                    0.5,
                    Some(ir::parameter::PriorDist::Uniform(ir::parameter::UniformPrior { lower: 0.1, upper: 0.9 })),
                    Some((0.0, 1.0)),
                ),
            ],
            &["edge", "sib"],
        );
        let fp_ds = vec![
            StartDrawSpec { name: "edge".into(), draw_bounds: (0.0, 1.0), scale: StartScale::Linear },
            sib_only_ds[0].clone(),
        ];

        // (b) `uniform` and `uniform_unconstrained`: search bounds `[0, 1]` have
        //     `within_rounding_of_an_end(v) == true` for `v <= 1e-10`.
        //     Give `edge` a draw box `(0.0, 2e-10)` inside `[0, 1]` so ~50% of chains
        //     land within rounding of 0 at attempt 0 and redraw to `> 1e-10`.
        let box_fx = mk_resolved(
            vec![
                mk_param("edge", 0.5, None, Some((0.0, 1.0))),
                mk_param("sib", 0.5, None, Some((0.0, 1.0))),
            ],
            &["edge", "sib"],
        );
        let box_ds = vec![
            StartDrawSpec { name: "edge".into(), draw_bounds: (0.0, 2e-10), scale: StartScale::Linear },
            sib_only_ds[0].clone(),
        ];

        let cases: Vec<(&str, ChainStarts, &TestFixture, &[StartDrawSpec])> = vec![
            ("from_prior", ChainStarts::from_prior(), &fp_fx, &fp_ds),
            ("uniform", ChainStarts::Spread(Spread::Uniform), &box_fx, &box_ds),
            ("uniform_unconstrained", ChainStarts::uniform_unconstrained(), &box_fx, &box_ds),
        ];

        for (label, rule, fx, ds) in cases {
            let rs = ResolvedStarts::bare(rule);
            let ctx = StartContext { layout: &fx.layout, draw_specs: ds, priors: &fx.priors, check_model: None };
            let once = draw_chain_starts_once(&ctx, &rs, 32, 7).unwrap();
            let drawn = draw_chain_starts(&ctx, &rs, 32, 7).unwrap();
            let sib_base = draw_chain_starts(
                &StartContext { layout: &sib_only_fx.layout, draw_specs: &sib_only_ds, priors: &sib_only_fx.priors, check_model: None },
                &rs, 32, 7,
            ).unwrap();

            let edge_transform = &fx.layout.estimated()[0].transform;
            let mut hit_count = 0usize;
            for c in 0..32 {
                let first_edge = once.starts[c].values["edge"];
                let final_edge = drawn.starts[c].values["edge"];
                if edge_transform.within_rounding_of_an_end(first_edge) {
                    hit_count += 1;
                    assert!(
                        !edge_transform.within_rounding_of_an_end(final_edge),
                        "{label} chain {c}: edge was not redrawn off the bound (still {final_edge})",
                    );
                    assert_ne!(
                        first_edge.to_bits(),
                        final_edge.to_bits(),
                        "{label} chain {c}: edge must move on off-end redraw",
                    );
                } else {
                    assert_eq!(
                        first_edge.to_bits(),
                        final_edge.to_bits(),
                        "{label} chain {c}: interior edge must not move",
                    );
                }
                // Critical check: sibling `sib` must keep its attempt-0 bit pattern
                // even on the exact chains where `edge` redrew off an end.
                assert_eq!(
                    drawn.starts[c].values["sib"].to_bits(),
                    sib_base.starts[c].values["sib"].to_bits(),
                    "{label} chain {c}: off-end redraw of `edge` moved sibling `sib`!",
                );
            }
            assert!(hit_count >= 4, "{label}: precondition failed — only {hit_count} chains hit the bound at attempt 0");
        }

        // Max-attempts termination through `draw_chain_starts`: when every draw of `edge`
        // stays within rounding of 0 (`draw_bounds = (0.0, 1e-12)` inside `[0, 1]`),
        // `draw_chain_starts` terminates after `MAX_START_ATTEMPTS` and leaves `sib` untouched.
        let stuck_ds = vec![
            StartDrawSpec { name: "edge".into(), draw_bounds: (0.0, 1e-12), scale: StartScale::Linear },
            sib_only_ds[0].clone(),
        ];
        let rs_u = ResolvedStarts::bare(ChainStarts::Spread(Spread::Uniform));
        let stuck_drawn = draw_chain_starts(
            &StartContext { layout: &box_fx.layout, draw_specs: &stuck_ds, priors: &box_fx.priors, check_model: None },
            &rs_u, 4, 7,
        ).unwrap();
        let sib_u = draw_chain_starts(
            &StartContext { layout: &sib_only_fx.layout, draw_specs: &sib_only_ds, priors: &sib_only_fx.priors, check_model: None },
            &rs_u, 4, 7,
        ).unwrap();
        for c in 0..4 {
            assert_eq!(stuck_drawn.starts[c].values["sib"].to_bits(), sib_u.starts[c].values["sib"].to_bits());
        }
        let mut calls = 0usize;
        let stuck = draw_param_off_ends(&box_fx.layout.estimated()[0].transform, |_| {
            calls += 1;
            0.0
        });
        assert_eq!(stuck, 0.0);
        assert_eq!(calls, MAX_START_ATTEMPTS + 1, "attempt 0 plus MAX_START_ATTEMPTS retries");
    }

    /// Issue 6 & 8: filter-failure retry of one chain (`redraw_chain_start`)
    /// leaves every other chain's start bit-identical, and returns any
    /// `check_params`-refused intermediate attempts so `with_retry_outcome`
    /// records them in `chain_starts.tsv`.
    #[test]
    fn filter_retry_of_one_chain_leaves_other_chains_unchanged_and_records_check_rejections() {
        let fx = mk_resolved(
            vec![
                mk_param("beta", 0.5, Some(ir::parameter::PriorDist::Uniform(ir::parameter::UniformPrior { lower: 0.1, upper: 2.0 })), Some((0.05, 5.0))),
                mk_param("gamma", 0.2, Some(ir::parameter::PriorDist::Uniform(ir::parameter::UniformPrior { lower: 0.05, upper: 1.0 })), Some((0.01, 2.0))),
            ],
            &["beta", "gamma"],
        );
        let ds = draw_specs_of(fx.layout.estimated());
        let ctx = StartContext { layout: &fx.layout, draw_specs: &ds, priors: &fx.priors, check_model: None };

        for rule in [
            ChainStarts::uniform_unconstrained(),
            ChainStarts::Spread(Spread::Uniform),
            ChainStarts::from_prior(),
        ] {
            let rs = ResolvedStarts::bare(rule.clone());
            let initial = draw_chain_starts(&ctx, &rs, 4, 7).unwrap();
            let redrawn = redraw_chain_start(&ctx, &rs, 4, 1, 7, 1).unwrap();
            assert!(redrawn.rejected.is_empty());
            assert_ne!(
                redrawn.start.values["beta"].to_bits(),
                initial.starts[1].values["beta"].to_bits(),
                "{rule}: chain 1 filter retry must draw a fresh start",
            );
            let mut accepted = vec![None; 4];
            accepted[1] = Some(redrawn.start.clone());
            let filter_rej = vec![RejectedStart {
                chain_id: 1,
                attempt: 0,
                values: initial.starts[1].values.clone(),
                reason: "synthetic filter refusal".into(),
                ess: Some(1.0),
            }];
            let folded = initial.clone().with_retry_outcome(accepted, filter_rej, vec![]);
            for other in [0usize, 2, 3] {
                for name in ["beta", "gamma"] {
                    assert_eq!(
                        folded.starts[other].values[name].to_bits(),
                        initial.starts[other].values[name].to_bits(),
                        "{rule}: filter retry of chain 1 must not move chain {other} {name}",
                    );
                }
            }
            assert_eq!(folded.starts[1].values["beta"].to_bits(), redrawn.start.values["beta"].to_bits());
            assert_eq!(folded.attempts_before(1), 1);
            assert_eq!(folded.attempts_before(0), 0);
        }

        // Verify `redraw_chain_start` returns `check_params`-refused draws when a model
        // rejects some draws during a filter redraw (Fourier model with period spanning `[-8, 8]`).
        let fourier_src = r#"
time_unit = 'days
compartments { S, I }
parameters {
    beta : rate in [0.05, 5.0]
    P    : real dim T in [-10 'days, 10 'days]
    N0   : count in [100, 100000]
}
forcing {
    seas : fourier 'ratio {
        period    = P
        harmonics = [[0.1, 0.0]]
    }
}
init {
    S = N0 - 1
    I = 1
}
transitions {
    inf : S --> I @ beta * (1 + seas(t)) * S * I / N0
}
simulate {
    from = 0 'days
    to   = 10 'days
    dt   = 1 'days
}
"#;
        let camdlc = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../ocaml/_build/default/bin/camdlc.exe");
        let tmp = tempfile::tempdir().unwrap();
        let src_path = tmp.path().join("fourier.camdl");
        std::fs::write(&src_path, fourier_src).unwrap();
        let out = std::process::Command::new(&camdlc).arg(&src_path).output().unwrap();
        assert!(out.status.success(), "camdlc: {}", String::from_utf8_lossy(&out.stderr));
        let ir_path = tmp.path().join("fourier.ir.json");
        std::fs::write(&ir_path, &out.stdout).unwrap();
        let (mut ir_model, _) = crate::util::load_ir(ir_path.to_str().unwrap()).unwrap();
        let beta_idx = ir_model.parameters.iter().position(|p| p.name == "beta").unwrap();
        let p_idx = ir_model.parameters.iter().position(|p| p.name == "P").unwrap();
        let fixed_idx = ir_model.parameters.iter().position(|p| p.name == "N0").unwrap();
        ir_model.parameters[fixed_idx].value = ir::parameter::ParamValue::Fixed { value: 1000.0 };
        let names: Vec<String> = ir_model.parameters.iter().map(|p| p.name.clone()).collect();
        let compiled = sim::CompiledModel::with_unbound(ir_model, &[beta_idx, p_idx]).unwrap();

        let base_specs = vec![
            EstimatedSpec {
                name: "beta".into(),
                index: beta_idx,
                transform: Transform::LogInterval { lo: 0.05, hi: 5.0 },
                written_start: None,
            },
            EstimatedSpec {
                name: "P".into(),
                index: p_idx,
                transform: Transform::Interval { lo: -10.0, hi: 10.0 },
                written_start: None,
            },
        ];
        let layout = ParameterLayout::new(names, vec![(fixed_idx, 1000.0)], base_specs, vec![]).unwrap();
        let f_ds = vec![
            super::super::init::StartDrawSpec {
                name: "beta".into(),
                draw_bounds: (0.2, 0.8),
                scale: super::super::config_v2::StartScale::Log,
            },
            super::super::init::StartDrawSpec {
                name: "P".into(),
                draw_bounds: (-8.0, 8.0),
                scale: super::super::config_v2::StartScale::Linear,
            },
        ];
        let f_ctx = StartContext {
            layout: &layout,
            draw_specs: &f_ds,
            priors: &[],
            check_model: Some(&compiled),
        };
        let rs = ResolvedStarts::bare(ChainStarts::uniform_unconstrained());
        let mut saw_check_rejection_on_redraw = false;
        for cid in 0..8 {
            let redrawn = redraw_chain_start(&f_ctx, &rs, 8, cid, 7, 1).unwrap();
            assert!(redrawn.start.values["P"] > 0.0);
            if !redrawn.rejected.is_empty() {
                saw_check_rejection_on_redraw = true;
                assert!(redrawn.rejected.iter().all(|r| r.chain_id == cid && r.reason.contains("fourier forcing period")));
            }
        }
        assert!(
            saw_check_rejection_on_redraw,
            "expected at least one filter-redraw attempt to hit and record a check_params rejection",
        );
    }

    #[test]
    fn unused_start_boxes_and_scales_covers_from_prior_and_non_box_rules() {
        use super::super::config_v2::{EstimateSpecV2, StartScale};
        let mut est = indexmap::IndexMap::new();
        est.insert(
            "with_prior".into(),
            EstimateSpecV2 {
                bounds: Some((0.01, 1.0)),
                prior: None,
                start: None,
                starts: Some((0.1, 0.5)),
                start_scale: Some(StartScale::Linear),
            },
        );
        est.insert(
            "no_prior".into(),
            EstimateSpecV2 {
                bounds: Some((0.01, 1.0)),
                prior: None,
                start: None,
                starts: Some((0.1, 0.5)),
                start_scale: Some(StartScale::Log),
            },
        );
        let priors = vec![
            (
                "with_prior".into(),
                Prior::Fixed(Density::Uniform { lower: 0.01, upper: 1.0 }),
            ),
            ("no_prior".into(), Prior::Fixed(Density::Flat)),
        ];

        // Box rules use both -> none unused.
        for rule in [
            ChainStarts::uniform_unconstrained(),
            ChainStarts::Spread(Spread::Uniform),
            ChainStarts::Spread(Spread::Lhs),
        ] {
            let rs = ResolvedStarts::bare(rule);
            assert!(unused_start_boxes_and_scales(&est, &rs, &priors).is_empty());
        }

        // from_prior ignores `with_prior` and uses `no_prior`.
        let fp = ResolvedStarts::bare(ChainStarts::from_prior());
        let unused_fp = unused_start_boxes_and_scales(&est, &fp, &priors);
        assert_eq!(unused_fp.len(), 1);
        assert_eq!(unused_fp[0].name, "with_prior");

        // Point rules and from_table / from_posterior ignore both.
        for rule in [
            ChainStarts::Point(Point::Declared),
            ChainStarts::Point(Point::FromMle { source: super::super::starts::Handle("@m".into()) }),
            ChainStarts::Point(Point::FromParams { path: PathBuf::from("p.toml") }),
            ChainStarts::Spread(Spread::FromTable { path: PathBuf::from("t.tsv") }),
            ChainStarts::Spread(Spread::FromPosterior {
                source: super::super::starts::Handle("@p".into()),
                chains: None,
            }),
        ] {
            let rs = ResolvedStarts::bare(rule);
            let unused = unused_start_boxes_and_scales(&est, &rs, &priors);
            assert_eq!(unused.len(), 2);
        }
    }

    // ─── chain_starts.tsv source labels (gh#871) ─────────────────────

    /// A rule that drew each chain its own point earns `:chain-<id>`; a rule
    /// that put every chain at one point does not, because that suffix reads
    /// as independent draws that happen to coincide. gh#871.
    #[test]
    fn chain_starts_source_marks_per_chain_draws_only() {
        for rule in [
            ChainStarts::Spread(Spread::Uniform),
            ChainStarts::Spread(Spread::Lhs),
            ChainStarts::uniform_unconstrained(),
            ChainStarts::from_prior(),
        ] {
            let got: Vec<String> = ChainIndex::all(3).map(|i| source_label(&rule, i)).collect();
            assert_eq!(got, vec![format!("{rule}:chain-0"),
                                 format!("{rule}:chain-1"),
                                 format!("{rule}:chain-2")],
                "{rule} draws each chain its own point, so each row names its \
                 chain — by the same number the `chain_id` column of the same \
                 row carries (gh#781, gh#990)");
        }
        for rule in [
            ChainStarts::Point(Point::Declared),
            ChainStarts::Point(Point::FromMle { source: super::super::starts::Handle("@up".into()) }),
            ChainStarts::Point(Point::FromParams { path: "p.toml".into() }),
        ] {
            let got: Vec<String> = ChainIndex::all(3).map(|i| source_label(&rule, i)).collect();
            assert_eq!(got, vec![rule.to_string(); 3],
                "{rule} puts every chain at one point, so no row may claim \
                 a draw of its own");
        }
    }

    #[test]
    fn the_writer_records_one_row_per_chain_in_spec_order() {
        let dir = tempfile::tempdir().unwrap();
        let base = vec![
            EstimatedSpec {
                name: "beta".into(), index: 0,
                transform: Transform::Identity,
                written_start: Some(0.3),
            },
        ];
        let rule = ChainStarts::Point(Point::FromMle {
            source: super::super::starts::Handle("@up".into()),
        });
        let accepted = |chain_id: ChainIndex| ChainStartRecord {
            chain_id, attempt: 0, status: "accepted",
            source: source_label(&rule, chain_id),
            origin: "0".to_string(),
            parent_chain: None,
            values: vec![0.25],
            ess: None, reason: String::new(),
        };
        let records = vec![accepted(ChainIndex(0)), accepted(ChainIndex(1))];
        write_chain_starts_tsv(&crate::fit::output::DirWriter::new(dir.path()), &base, &rule, &records).unwrap();
        let txt = std::fs::read_to_string(dir.path().join("chain_starts.tsv")).unwrap();
        let header = txt.lines().next().unwrap();
        assert!(header.contains("starts=from_mle @up"), "{header}");
        assert!(header.contains("kind=point"), "{header}");
        let body: Vec<&str> = txt.lines().filter(|l| !l.starts_with('#')).collect();
        assert!(header.ends_with("retried=0"), "{header}");
        assert_eq!(body[0], "chain_id\tattempt\tstatus\tsource\torigin\tparent_chain\tbeta\tess\treason");
        assert_eq!(body[1], "0\t0\taccepted\tfrom_mle\t0\t\t0.25\t\t");
        assert_eq!(body[2], "1\t0\taccepted\tfrom_mle\t0\t\t0.25\t\t");
    }

    /// gh#781: the file's `chain_id` is the number the reader already has —
    /// the `chain_N/` directory, the stderr refusal, the `bad_init` record —
    /// so a refusal naming "chain 2" leads to chain 2's row with no
    /// arithmetic. The producer's 0-based index stays inside the producer.
    ///
    /// The two columns of one row are asserted together: `chain_id` and the
    /// `:chain-<id>` suffix of `source` used to carry different conventions
    /// side by side, which is the form the off-by-one took in the file that
    /// exists to be read while debugging.
    #[test]
    fn the_file_numbers_chains_the_way_every_other_artifact_does() {
        let dir = tempfile::tempdir().unwrap();
        let base = vec![
            EstimatedSpec {
                name: "beta".into(), index: 0,
                transform: Transform::Identity,
                written_start: Some(0.3),
            },
        ];
        let rule = ChainStarts::uniform_unconstrained();
        let records: Vec<ChainStartRecord> = ChainIndex::all(3).map(|chain_id| ChainStartRecord {
            chain_id, attempt: 0, status: "accepted",
            source: source_label(&rule, chain_id),
            origin: chain_id.0.to_string(),
            parent_chain: None,
            values: vec![0.1 * (chain_id.0 as f64 + 1.0)],
            ess: None, reason: String::new(),
        }).collect();
        write_chain_starts_tsv(&crate::fit::output::DirWriter::new(dir.path()), &base, &rule, &records).unwrap();
        let txt = std::fs::read_to_string(dir.path().join("chain_starts.tsv")).unwrap();

        let rows: Vec<Vec<&str>> = txt.lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .skip(1)
            .map(|l| l.split('\t').collect())
            .collect();
        let ids: Vec<&str> = rows.iter().map(|r| r[0]).collect();
        assert_eq!(ids, ["0", "1", "2"],
            "chain_id must name the chain_N/ directory the reader opens:\n{txt}");
        for row in &rows {
            assert_eq!(row[3], format!("uniform_unconstrained:chain-{}", row[0]),
                "the `source` suffix and the `chain_id` column of one row must \
                 name the same chain:\n{txt}");
        }
        assert!(txt.contains("# chain_id counts from 0"),
            "the header states the file's own convention:\n{txt}");
    }

    #[test]
    fn from_table_assigns_row_i_to_chain_i_independent_of_seed() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta", 0.3, None, Some((0.0, 2.0))),
                mk_param("gamma", 0.1, None, Some((0.0, 1.0))),
                mk_param("rho", 0.5, None, Some((0.0, 1.0))),
            ],
            &["beta", "gamma"],
        );
        let path = write_tmp(
            "from_table_identity",
            "point_id\tbeta\tgamma\trho\n\
             p0\t0.15\t0.05\t0.9\n\
             p1\t0.45\t0.25\t0.8\n\
             p2\t0.85\t0.55\t0.7\n\
             p3\t1.25\t0.75\t0.6\n",
        );
        let rule = ChainStarts::Spread(Spread::FromTable { path: path.clone() });
        assert!(!can_redraw(&rule), "from_table never silently replaces a chain's row");
        let rs = resolve_starts(&rule, false, None).unwrap();
        let a = draw(&resolved, &rs, 3, 1).unwrap();
        let b = draw(&resolved, &rs, 3, 99999).unwrap();
        assert_eq!(a.starts.len(), 3);
        let expected = [(0.15, 0.05), (0.45, 0.25), (0.85, 0.55)];
        for (i, (eb, eg)) in expected.iter().enumerate() {
            assert_eq!(a.starts[i].chain_id, i);
            assert_eq!(a.starts[i].values.len(), 2, "fixed param `rho` must not enter estimate_set");
            assert_eq!(a.starts[i].values["beta"], *eb);
            assert_eq!(a.starts[i].values["gamma"], *eg);
            assert_eq!(a.starts[i].values, b.starts[i].values, "row-to-chain map is independent of seed");
            assert_eq!(a.starts[i].source, InitSource::TableRow { row: i, path: path.clone() });
            assert_eq!(a.starts[i].source.tag(), "table_row");
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_table_refuses_fewer_rows_than_chains_missing_cols_and_out_of_bounds() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta", 0.3, None, Some((0.0, 1.0))),
                mk_param("gamma", 0.1, None, Some((0.0, 1.0))),
            ],
            &["beta", "gamma"],
        );
        // Fewer rows than chains is refused (no silent reuse).
        let short = write_tmp("from_table_short", "beta\tgamma\n0.2\t0.1\n0.4\t0.2\n");
        let rs = resolve_starts(&ChainStarts::Spread(Spread::FromTable { path: short.clone() }), false, None).unwrap();
        let err = draw(&resolved, &rs, 3, 1).unwrap_err().to_string();
        assert!(err.contains("only 2 data row") && err.contains("3 chain"), "{err}");
        std::fs::remove_file(&short).ok();

        // Missing column is refused.
        let missing = write_tmp("from_table_missing", "beta\n0.2\n0.4\n");
        let rs = resolve_starts(&ChainStarts::Spread(Spread::FromTable { path: missing.clone() }), false, None).unwrap();
        let err = draw(&resolved, &rs, 2, 1).unwrap_err().to_string();
        assert!(err.contains("missing column") && err.contains("gamma"), "{err}");
        std::fs::remove_file(&missing).ok();

        // Out-of-bounds value names the 0-based row and bounds.
        let oob = write_tmp("from_table_oob", "beta\tgamma\n0.2\t0.1\n1.5\t0.2\n");
        let rs = resolve_starts(&ChainStarts::Spread(Spread::FromTable { path: oob.clone() }), false, None).unwrap();
        let err = draw(&resolved, &rs, 2, 1).unwrap_err().to_string();
        assert!(err.contains("row 1") && err.contains("beta") && err.contains("1.5"), "{err}");
        std::fs::remove_file(&oob).ok();

        // Non-finite cell is refused.
        let nan = write_tmp("from_table_nan", "beta\tgamma\nNaN\t0.1\n");
        let rs = resolve_starts(&ChainStarts::Spread(Spread::FromTable { path: nan.clone() }), false, None).unwrap();
        let err = draw(&resolved, &rs, 1, 1).unwrap_err().to_string();
        assert!(err.contains("finite number"), "{err}");
        std::fs::remove_file(&nan).ok();
    }

    /// Revision #5: `jitter_in_transform` reuses canonical `Transform::forward`
    /// and `Transform::inverse` across every variant (especially `LogInterval`,
    /// which is logit-on-log-scale) and keeps jittered offspring strictly inside
    /// bounds even when the parent sits directly on a finite bound.
    #[test]
    fn from_fit_jitter_reuses_canonical_transforms_and_stays_in_bounds() {
        use sim::inference::types::Transform;
        let cases: &[(Transform, f64, f64)] = &[
            (Transform::Identity, -3.5, 0.25),
            (Transform::LowerBounded { lo: 0.0 }, 0.0, -5.0),
            (Transform::LowerBounded { lo: 2.0 }, 2.5, 0.3),
            (Transform::UpperBounded { hi: 10.0 }, 10.0, 4.0),
            (Transform::Interval { lo: 0.0, hi: 1.0 }, 0.0, -2.0),
            (Transform::Interval { lo: 0.0, hi: 1.0 }, 1.0, 2.0),
            (Transform::Interval { lo: 0.0, hi: 1.0 }, 0.3, 0.15),
            (Transform::LogInterval { lo: 0.05, hi: 5.0 }, 0.05, -2.0),
            (Transform::LogInterval { lo: 0.05, hi: 5.0 }, 5.0, 2.0),
            (Transform::LogInterval { lo: 0.05, hi: 5.0 }, 0.4, 0.2),
        ];
        for &(tr, theta, eps) in cases {
            let moved = jitter_in_transform(tr, theta, eps);
            assert!(moved.is_finite(), "{tr:?} at {theta} + {eps} gave {moved}");
            let (lo, hi) = tr.bounds();
            if lo.is_finite() {
                assert!(moved > lo, "{tr:?}: {moved} must be strictly > {lo}");
            }
            if hi.is_finite() {
                assert!(moved < hi, "{tr:?}: {moved} must be strictly < {hi}");
            }
            // Interior points must match `tr.inverse(tr.forward(theta) + eps)` exactly.
            if !tr.on_an_end(theta) && eps.abs() < 1.0 {
                let want = tr.inverse(tr.forward(theta) + eps);
                assert_eq!(moved.to_bits(), want.to_bits(), "{tr:?} must match canonical forward/inverse");
            }
        }
    }

    fn from_fit_source(path: PathBuf, ancestry: StartAncestry, root_fit_id: &str) -> ResolvedSource {
        let bytes = std::fs::read(&path).unwrap();
        let content = store::Hashed::new(
            <crate::camdl_store::Table as store::Content>::from_bytes(&bytes).unwrap(),
        );
        ResolvedSource {
            file: path,
            _copies: None,
            input: crate::fit_store::StartInput::File {
                file: crate::fit_store::InputFile { ext: "tsv".into(), content },
            },
            from_fit_meta: Some(FromFitSourceMeta {
                handle: "@scout".into(),
                root_fit_id: root_fit_id.into(),
                ancestry,
                source_method: "if2".into(),
                source_convergence_summary: "did not pass its convergence gate".into(),
            }),
        }
    }

    /// Covers ranking (drop non-finite, deterministic chain-id tie-break),
    /// `distinct_origins`, `top > n_chains`, strict bounds refusal on exact
    /// copies, point-start ancestry propagation, and legacy v2 TSV (no `origin`
    /// column) fallback.
    #[test]
    fn from_fit_ranking_distinct_origins_bounds_refusal_and_legacy_v2() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta", 0.3, None, Some((0.05, 1.5))),
                mk_param("gamma", 0.1, None, Some((0.05, 0.5))),
            ],
            &["beta", "gamma"],
        );
        // 4 finite rows + 1 -inf row; chains 2 and 0 share origin "0" at top,
        // chain 3 has origin "2", chain 1 ties chain 3 in loglik with lower chain id.
        let tsv = write_tmp(
            "from_fit_ranked",
            "# 0.1.0+test\n\
             chain\torigin\tparent_chain\tloglik\tse\tbeta\tgamma\n\
             0\t0\t\t-100.5\t0.4\t0.25\t0.15\n\
             1\t1\t\t-102.0\t0.5\t0.35\t0.20\n\
             2\t0\t\t-100.0\t0.3\t0.20\t0.12\n\
             3\t2\t\t-102.0\t0.6\t0.40\t0.22\n\
             4\t3\t\t-inf\t0.0\t0.50\t0.25\n",
        );

        // 1. Default (`distinct_origins = false`, `top = 2`, `jitter = 0.05`, 4 chains):
        // top 2 are chain 2 (ll=-100.0, origin="0") and chain 0 (ll=-100.5, origin="0").
        let rule = ChainStarts::Spread(Spread::FromFit {
            source: super::super::starts::Handle("@scout".into()),
            top: Some(2),
            jitter: Some(super::super::starts::NonNegFinite::new(0.05).unwrap()),
            distinct_origins: false,
        });
        let rs = ResolvedStarts {
            rule: rule.clone(),
            source: Some(from_fit_source(tsv.clone(), StartAncestry::Independent, "aabbccddeeff")),
        };
        let drawn = draw(&resolved, &rs, 4, 7).unwrap();
        assert_eq!(drawn.ancestry, StartAncestry::Independent);
        assert_eq!(drawn.root_fit_id.as_deref(), Some("aabbccddeeff"));
        // Exact copies (chains 0, 1) are bit-equal to chains 2 and 0 of source.
        assert_eq!(drawn.starts[0].parent_chain, Some(2));
        assert_eq!(drawn.starts[0].origin, "0");
        assert_eq!(drawn.starts[0].values["beta"].to_bits(), 0.20_f64.to_bits());
        assert_eq!(drawn.starts[0].values["gamma"].to_bits(), 0.12_f64.to_bits());
        assert_eq!(drawn.starts[1].parent_chain, Some(0));
        assert_eq!(drawn.starts[1].origin, "0");
        assert_eq!(drawn.starts[1].values["beta"].to_bits(), 0.25_f64.to_bits());
        // Jittered offspring (chains 2, 3) inherit parents (2, 0) and origins ("0", "0"),
        // differ from exact copies, and stay strictly inside bounds.
        assert_eq!(drawn.starts[2].parent_chain, Some(2));
        assert_eq!(drawn.starts[3].parent_chain, Some(0));
        assert_ne!(drawn.starts[2].values["beta"].to_bits(), 0.20_f64.to_bits());
        for i in 2..4 {
            let b = drawn.starts[i].values["beta"];
            let g = drawn.starts[i].values["gamma"];
            assert!(b > 0.05 && b < 1.5, "beta OOB: {b}");
            assert!(g > 0.05 && g < 0.5, "gamma OOB: {g}");
        }
        let info = drawn.from_fit_info.as_ref().unwrap();
        assert_eq!(info.selected_logliks, vec![-100.0, -100.5]);
        assert_eq!(info.selected_ses, vec![0.3, 0.4]);

        // 2. `distinct_origins = true`, `top = 2`: drops chain 0 (duplicate origin "0"),
        // keeps chain 2 (origin "0", ll=-100.0) and chain 1 (origin "1", ll=-102.0,
        // beats tied chain 3 by chain id ascending).
        let rule_dist = ChainStarts::Spread(Spread::FromFit {
            source: super::super::starts::Handle("@scout".into()),
            top: Some(2),
            jitter: Some(super::super::starts::NonNegFinite::new(0.05).unwrap()),
            distinct_origins: true,
        });
        let rs_dist = ResolvedStarts {
            rule: rule_dist,
            source: Some(from_fit_source(tsv.clone(), StartAncestry::Independent, "aabbccddeeff")),
        };
        let d_dist = draw(&resolved, &rs_dist, 4, 7).unwrap();
        assert_eq!(d_dist.starts[0].parent_chain, Some(2));
        assert_eq!(d_dist.starts[0].origin, "0");
        assert_eq!(d_dist.starts[1].parent_chain, Some(1));
        assert_eq!(d_dist.starts[1].origin, "1");
        assert_eq!(d_dist.starts[2].origin, "0");
        assert_eq!(d_dist.starts[3].origin, "1");

        // 3. `top > n_chains` (top = 8, n_chains = 2, jitter = 0.05): effective k = 2,
        // both chains are exact copies (0 jittered offspring).
        let rule_big_top = ChainStarts::Spread(Spread::FromFit {
            source: super::super::starts::Handle("@scout".into()),
            top: Some(8),
            jitter: Some(super::super::starts::NonNegFinite::new(0.05).unwrap()),
            distinct_origins: false,
        });
        let rs_big = ResolvedStarts {
            rule: rule_big_top,
            source: Some(from_fit_source(tsv.clone(), StartAncestry::Independent, "aabbccddeeff")),
        };
        let d_big = draw(&resolved, &rs_big, 2, 7).unwrap();
        let big_info = d_big.from_fit_info.as_ref().unwrap();
        assert_eq!(big_info.effective_k, 2);
        assert_eq!(big_info.n_exact, 2);
        assert_eq!(big_info.n_jittered, 0);
        assert_eq!(d_big.starts[0].values["beta"].to_bits(), 0.20_f64.to_bits());
        assert_eq!(d_big.starts[1].values["beta"].to_bits(), 0.25_f64.to_bits());
        let notes = from_fit_selection_notes(&d_big).join("\n");
        assert!(notes.contains("no jittered offspring"), "{notes}");

        // 4. Strict bounds refusal when target bounds exclude inherited endpoint.
        let narrow = mk_resolved(
            vec![
                mk_param("beta", 0.5, None, Some((0.30, 1.5))),
                mk_param("gamma", 0.2, None, Some((0.05, 0.5))),
            ],
            &["beta", "gamma"],
        );
        let err = draw(&narrow, &rs, 4, 7).unwrap_err().to_string();
        assert!(
            err.contains("beta") && err.contains("chain 2") && err.contains("0.2") && err.contains("[0.3, 1.5]"),
            "expected IncompatibleBounds naming param/chain/value/bounds, got: {err}"
        );

        // 5. Point-start ancestry forces origin "0" for every inherited chain.
        let rs_point = ResolvedStarts {
            rule: rule.clone(),
            source: Some(from_fit_source(tsv.clone(), StartAncestry::PointShared, "aabbccddeeff")),
        };
        let d_point = draw(&resolved, &rs_point, 4, 7).unwrap();
        assert_eq!(d_point.ancestry, StartAncestry::PointShared);
        assert!(d_point.starts.iter().all(|s| s.origin == "0"));

        // 6. Legacy v2 TSV (no `origin` / `parent_chain` columns) synthesizes origins from `chain`.
        let legacy = write_tmp(
            "from_fit_legacy_v2",
            "chain\tloglik\tstatus\tn_evals\tbeta\tgamma\n\
             0\t-110.0\tconverged\t50\t0.20\t0.15\n\
             3\t-101.0\tconverged\t50\t0.30\t0.18\n",
        );
        let rs_legacy = ResolvedStarts {
            rule,
            source: Some(from_fit_source(legacy.clone(), StartAncestry::Independent, "112233445566")),
        };
        let d_legacy = draw(&resolved, &rs_legacy, 3, 7).unwrap();
        assert_eq!(d_legacy.starts[0].origin, "3");
        assert_eq!(d_legacy.starts[0].parent_chain, Some(3));
        assert_eq!(d_legacy.starts[1].origin, "0");
        assert_eq!(d_legacy.starts[1].parent_chain, Some(0));

        std::fs::remove_file(&tsv).ok();
        std::fs::remove_file(&legacy).ok();
    }
}
