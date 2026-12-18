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

use crate::params_resolver::ResolvedParameters;
use crate::util::derive_chain_seed;

use super::starts::{ChainStarts, Point, Spread};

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
    /// All chains at the seeded base param values (`starts = "single"`, or
    /// a spread rule degraded to the base point at one chain).
    SeededBase,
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
            InitSource::SeededBase      => "seeded_base",
            InitSource::UniformDraw{..} => "uniform_draw",
            InitSource::UnconstrainedDraw{..} => "unconstrained_draw",
            InitSource::LhsCell{..}     => "lhs_cell",
            InitSource::PriorDraw{..}   => "prior_draw",
            InitSource::PosteriorRow{..}=> "posterior_row",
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

/// Does a rule admit a fresh draw for one chain? A point rule does not (the
/// point is the point); the three bounds-based spread rules fall back to the
/// base point at one chain, so there is nothing new to draw there either.
pub fn can_redraw(rule: &ChainStarts, n_chains: usize) -> bool {
    match rule {
        ChainStarts::Point(_) | ChainStarts::Spread(Spread::FromTable { .. }) => false,
        ChainStarts::Spread(Spread::Uniform)
        | ChainStarts::Spread(Spread::Lhs)
        | ChainStarts::Spread(Spread::UniformUnconstrained) => n_chains >= 2,
        ChainStarts::Spread(Spread::FromPrior) | ChainStarts::Spread(Spread::FromPosterior { .. }) => true,
    }
}

/// A fresh, independent start for `chain_id` under the same rule: attempt
/// `attempt` (1-based; 0 is the original draw) of the bounded retry. The
/// rule is re-run at a seed derived from `(seed, attempt)` and this chain's
/// slot is taken, so a redraw is a draw the rule could have made in the
/// first place — an LHS redraw is a cell of a fresh design, a prior redraw
/// is another prior draw. Under `uniform` chain 0 is the base point by
/// definition, so its redraw takes slot 1's draw.
pub fn redraw_chain_start(
    ctx: &StartContext<'_>,
    starts: &ResolvedStarts,
    n_chains: usize,
    chain_id: usize,
    seed: u64,
    attempt: usize,
) -> Result<ChainStart, InitError> {
    let seed_k = seed ^ (attempt as u64).wrapping_mul(0xa24b_aed4_963e_e407);
    let fresh = draw_chain_starts(ctx, starts, n_chains, seed_k)?;
    let slot = match starts.rule {
        ChainStarts::Spread(Spread::Uniform) if chain_id == 0 => 1,
        _ => chain_id,
    };
    let mut cs = fresh.starts.into_iter().nth(slot).ok_or(InitError::Unresolved {
        rule: starts.rule.spelled(),
    })?;
    cs.chain_id = chain_id;
    Ok(cs)
}

impl ChainStart {
    /// This chain's full parameter vector: `base_params` with each estimated
    /// slot overwritten by the start.
    pub fn to_param_vec(&self, base_specs: &[EstimatedParam], base_params: &[f64]) -> Vec<f64> {
        let mut params = base_params.to_vec();
        for spec in base_specs {
            if let Some(v) = self.values.get(&spec.name) {
                params[spec.index] = *v;
            }
        }
        params
    }
}

impl DrawnStarts {
    /// The starts as first drawn, with no retry yet.
    pub fn fresh(starts: Vec<ChainStart>, rule: ChainStarts) -> Self {
        DrawnStarts { starts, rule, rejected: Vec::new(), refused: Vec::new(), skipped: Vec::new() }
    }

    /// Record the chains the run skipped after they started, so
    /// `chain_starts.tsv` marks each `skipped` instead of `accepted`.
    pub fn with_skipped(mut self, skipped: Vec<(usize, String)>) -> Self {
        self.skipped = skipped;
        self
    }

    /// Fold a retry's outcome in: `accepted[c]` replaces chain `c`'s start
    /// when a redraw was taken, `rejected` lists every attempt dropped on the
    /// way, and `refused` names the chains whose last attempt failed too.
    pub fn with_retry_outcome(
        mut self,
        accepted: Vec<Option<ChainStart>>,
        mut rejected: Vec<RejectedStart>,
        refused: Vec<usize>,
    ) -> Self {
        for (chain_id, cs) in accepted.into_iter().enumerate() {
            if let Some(cs) = cs {
                if let Some(slot) = self.starts.get_mut(chain_id) {
                    *slot = cs;
                }
            }
        }
        rejected.sort_by_key(|r| (r.chain_id, r.attempt));
        self.rejected = rejected;
        self.refused = refused;
        self
    }

    /// How many attempts chain `chain_id` took before its start was accepted
    /// (or refused): the rejected count for that chain.
    pub fn attempts_before(&self, chain_id: usize) -> usize {
        self.rejected.iter().filter(|r| r.chain_id == chain_id).count()
    }
    /// The starts as per-chain `EstimatedParam` lists, the shape
    /// `runner::run_chains_with_per_chain_params` and `profile` consume
    /// ([`Self::to_param_vecs`] flattens it for the other methods). Each
    /// chain's `EstimatedParam`s start from `base_specs` and have `.initial`
    /// overwritten from `ChainStart.values` for any name present in the map;
    /// a name the map lacks keeps `base_specs[i].initial`.
    pub fn to_estimated_params(&self, base_specs: &[EstimatedParam]) -> Vec<Vec<EstimatedParam>> {
        self.starts.iter().map(|cs| {
            base_specs.iter().map(|spec| {
                let initial = cs.values.get(&spec.name)
                    .copied()
                    .unwrap_or(spec.initial);
                EstimatedParam { initial, ..spec.clone() }
            }).collect()
        }).collect()
    }

    /// Per-chain full parameter vectors: `base_params` with each estimated
    /// slot overwritten by that chain's start.
    pub fn to_param_vecs(&self, base_specs: &[EstimatedParam], base_params: &[f64]) -> Vec<Vec<f64>> {
        super::init::chain_starts_to_param_vecs(&self.to_estimated_params(base_specs), base_params)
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
    /// A rule that puts a chain at the base point (`single`, 1-chain spread,
    /// or a point source missing a parameter with no finite box) encountered
    /// unbounded parameter(s) that have no declared `start`, no finite
    /// `starts`/`bounds`, and no sampleable prior. Lists `name [lo, hi]`.
    NoBaseStart { params: Vec<String> },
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
                 `from_table` reads a start-points TSV, `single` starts every chain at the declared starts.",
                params.join(", ")),
            InitError::NoBaseStart { params } => write!(
                f,
                "this rule puts a chain at the base point, and these unbounded parameters have \
                 no base start: {}. Give them a declared `start = X` or a finite start box \
                 (`starts = [lo, hi]` in [estimate], which does not wall the search), or use a \
                 sourced start rule such as `starts = {{ from_table = \"starts.tsv\" }}` or \
                 `starts = {{ from_posterior = \"@handle\" }}`.",
                params.join(", ")),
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
    /// (`from_posterior`), or the params TOML (`from_params`). For a stored
    /// run, the copy of its file read through the store.
    pub file: PathBuf,
    /// The copies of the stored run's files `file` is among, kept for as long
    /// as the source is; `None` for a loose file.
    pub _copies: Option<std::sync::Arc<crate::fit_store::RunFiles>>,
    /// What the run's identity holds of the source: the part of the stored
    /// run's file the starts are read from, or a loose file's bytes.
    pub input: crate::fit_store::StartInput,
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
        Ok(ResolvedStarts { rule, source: Some(ResolvedSource { file, _copies: None, input }) })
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
        ChainStarts::Spread(Spread::FromPosterior { source, .. })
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

/// What the draw needs beyond the rule: the resolved parameters (names,
/// bounds, base values, the model), the `EstimatedParam` specs the
/// transform-aware builders read, and the prior each estimated parameter
/// resolved to — fit-toml over model, through the same precedence the
/// sampler scores against — which is the distribution `from_prior` draws.
pub struct StartContext<'a> {
    pub resolved: &'a ResolvedParameters,
    /// Search-domain specs (derived from resolved `bounds`). Used for
    /// `within_rounding_of_an_end` and `from_prior` box truncation.
    pub base_specs: &'a [EstimatedParam],
    /// Start-drawing specs: identical to `base_specs` except any parameter with
    /// `[estimate.<p>] starts = [lo, hi]` carries its start-box transform. Used
    /// by box-spreading rules (`lhs`, `uniform`, `uniform_unconstrained`) and
    /// `from_prior`'s uniform fallback for parameters without a prior.
    pub draw_specs: &'a [EstimatedParam],
    pub priors: &'a [(String, Prior)],
}

/// Build a minimal `ResolvedParameters` view from a fit-runner-style
/// triple of (model, base_params, estimated_specs), so the runners can draw
/// through [`draw_chain_starts`] without a full `ParameterInputs`
/// reconstruction. Provenance from the original resolve is not carried
/// (every value is tagged `ModelDefault`); only the fields the draw reads —
/// `model`, `estimate_set`, and per-name `params[i].value` — are populated.
pub fn build_resolved_view_for_init(
    model: &ir::Model,
    base_params: &[f64],
    estimated_specs: &[EstimatedParam],
) -> ResolvedParameters {
    use crate::params_resolver::{
        FixReason, ParameterRole, ResolvedParameter, ValueSource,
    };
    use indexmap::IndexSet;
    let estimate_set: IndexSet<String> = estimated_specs.iter()
        .map(|s| s.name.clone()).collect();
    let mut params: Vec<ResolvedParameter> = Vec::with_capacity(model.parameters.len());
    for p in &model.parameters {
        // `base_params` is indexed by compiled-model param index; look
        // up by name to find the value. A name found in neither falls back
        // to p.value (the model default).
        let value = estimated_specs.iter()
            .find(|s| s.name == p.name)
            .map(|s| base_params[s.index])
            .or_else(|| {
                model.parameters.iter().position(|q| q.name == p.name)
                    .and_then(|idx| base_params.get(idx).copied())
            })
            .or(p.value.resolved_value())
            .unwrap_or(f64::NAN);
        let role = if estimate_set.contains(&p.name) {
            ParameterRole::Estimated
        } else {
            ParameterRole::Fixed { reason: FixReason::NotInEstimate }
        };
        params.push(ResolvedParameter {
            name: p.name.clone(),
            value,
            source: ValueSource::ModelDefault,
            role,
            overrides: Vec::new(),
        });
    }
    ResolvedParameters {
        params,
        estimate_set,
        model: model.clone(),
        pinned_over_estimate: Vec::new(),
        context: Default::default(),
    }
}

/// Whether the rule drew this chain's start, rather than taking one the user
/// gave: `uniform`'s chain 0 is the declared start, and the sourced rules
/// and `single` read theirs.
fn is_drawn(cs: &ChainStart) -> bool {
    match cs.source {
        InitSource::UniformDraw { .. } => cs.chain_id != 0,
        InitSource::UnconstrainedDraw { .. } | InitSource::LhsCell { .. } | InitSource::PriorDraw { .. } => true,
        InitSource::SeededBase | InitSource::PosteriorRow { .. } | InitSource::TableRow { .. }
        | InitSource::MlePoint { .. } | InitSource::ParamsPoint { .. } => false,
    }
}

/// Whether any estimated value of `cs` is within rounding of an end of its
/// domain ([`sim::inference::types::Transform::within_rounding_of_an_end`]).
fn within_rounding_of_an_end(base_specs: &[EstimatedParam], cs: &ChainStart) -> bool {
    base_specs.iter().any(|spec| {
        cs.values.get(&spec.name).is_some_and(|&v| spec.transform.within_rounding_of_an_end(v))
    })
}

/// Seed salt for the redraw of a drawn start that landed on a bound, distinct
/// from [`redraw_chain_start`]'s so the two retries never share a draw.
const OFF_THE_ENDS_SALT: u64 = 0x5851_f42d_4c95_7f2d;

/// Draw `n_chains` starts under `starts`.
///
/// The bare spread rules fall back to the base point at one chain (there is
/// nothing to spread); the sourced rules read every chain from their source
/// at any chain count. Every rule yields the same shape, so one writer
/// records the result and one provenance serializer reads it.
///
/// A start the rule drew that lands within rounding of a bound, which has no
/// finite transformed coordinate, is redrawn, up to [`MAX_START_ATTEMPTS`]
/// times: the chain takes its slot of the rule re-run at a
/// derived seed. A start the user gave is left as given; the methods that
/// move in the transformed coordinate refuse it if it is on a bound.
pub fn draw_chain_starts(
    ctx: &StartContext<'_>,
    starts: &ResolvedStarts,
    n_chains: usize,
    seed: u64,
) -> Result<DrawnStarts, InitError> {
    let mut drawn = draw_chain_starts_once(ctx, starts, n_chains, seed)?;
    for chain_id in 0..drawn.starts.len() {
        for attempt in 1..=MAX_START_ATTEMPTS {
            let cs = &drawn.starts[chain_id];
            if !(is_drawn(cs) && within_rounding_of_an_end(ctx.base_specs, cs)) {
                break;
            }
            let seed_k = seed ^ (attempt as u64).wrapping_mul(OFF_THE_ENDS_SALT);
            let fresh = draw_chain_starts_once(ctx, starts, n_chains, seed_k)?;
            if let Some(cs) = fresh.starts.into_iter().nth(chain_id) {
                drawn.starts[chain_id] = ChainStart { chain_id, ..cs };
            }
        }
    }
    Ok(drawn)
}

/// One draw of `n_chains` starts under `starts`, as the rule gives them.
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
    if n_chains >= 2
        && matches!(
            rule,
            ChainStarts::Spread(Spread::Uniform | Spread::Lhs | Spread::UniformUnconstrained)
        )
    {
        refuse_spread_without_finite_box(ctx.draw_specs)?;
    }
    let drawn = match &rule {
        ChainStarts::Point(Point::Declared) => {
            refuse_unseeded_base(ctx.resolved, ctx.base_specs, None)?;
            draw_single(ctx.resolved, n_chains)
        }
        ChainStarts::Spread(Spread::Uniform) => {
            refuse_unseeded_base(ctx.resolved, ctx.base_specs, None)?;
            if n_chains < 2 {
                draw_single(ctx.resolved, n_chains)
            } else {
                from_specs(
                    super::init::build_uniform_chain_starts(ctx.draw_specs, n_chains, seed),
                    |chain_id| InitSource::UniformDraw { seed: derive_chain_seed(seed, chain_id) },
                )
            }
        }
        ChainStarts::Spread(Spread::Lhs) => {
            if n_chains < 2 {
                refuse_unseeded_base(ctx.resolved, ctx.base_specs, None)?;
                draw_single(ctx.resolved, n_chains)
            } else {
                from_specs(
                    super::init::build_lhs_chain_starts(ctx.draw_specs, n_chains, seed),
                    |chain_id| InitSource::LhsCell { row: chain_id },
                )
            }
        }
        ChainStarts::Spread(Spread::UniformUnconstrained) => {
            if n_chains < 2 {
                refuse_unseeded_base(ctx.resolved, ctx.base_specs, None)?;
                draw_single(ctx.resolved, n_chains)
            } else {
                from_specs(
                    super::init::build_uniform_unconstrained_chain_starts(
                        ctx.draw_specs, n_chains, seed,
                    ),
                    |chain_id| InitSource::UnconstrainedDraw {
                        seed: derive_chain_seed(seed, chain_id),
                    },
                )
            }
        }
        ChainStarts::Spread(Spread::FromPrior) => {
            draw_from_prior(ctx.resolved, ctx.base_specs, ctx.draw_specs, ctx.priors, n_chains, seed)?
        }
        ChainStarts::Spread(Spread::FromPosterior { chains, .. }) => {
            let source = source()?;
            draw_from_posterior(ctx.resolved, &source.file, &source.text()?, chains.as_ref(), n_chains, seed)?
        }
        ChainStarts::Spread(Spread::FromTable { .. }) => {
            let source = source()?;
            draw_from_table(ctx.resolved, ctx.base_specs, &source.file, &source.text()?, n_chains)?
        }
        ChainStarts::Point(Point::FromMle { .. }) => {
            draw_from_mle(ctx.resolved, ctx.base_specs, &source()?.file, n_chains)?
        }
        ChainStarts::Point(Point::FromParams { .. }) => {
            let source = source()?;
            draw_from_params(ctx.resolved, ctx.base_specs, &source.file, &source.text()?, n_chains)?
        }
    };
    Ok(DrawnStarts::fresh(drawn, rule))
}

/// Refuse a box-spreading rule over a parameter with no box to spread in: a
/// search box with an infinite end, whatever its transform (an unbounded
/// `real` or `instant` on `(−∞, ∞)`, or a positive kind on `[0, ∞)`). The
/// rule draws within the box, and there is none to draw within; the builders
/// would otherwise substitute the declared start scaled by `0.5 + u`, a rule
/// the user did not ask for.
fn refuse_spread_without_finite_box(
    base_specs: &[EstimatedParam],
) -> Result<(), InitError> {
    let params: Vec<String> = base_specs
        .iter()
        .filter(|s| !(s.bounds().0.is_finite() && s.bounds().1.is_finite()))
        .map(|s| format!("`{}` [{}, {}]", s.name, s.bounds().0, s.bounds().1))
        .collect();
    if params.is_empty() {
        Ok(())
    } else {
        Err(InitError::NoFiniteBox { params })
    }
}

/// Refuse any estimated parameter whose base value is only a structural
/// placeholder (`ValueSource::EstimatePlaceholder`) — i.e., an unbounded
/// parameter with no `start`, no finite `starts`/`bounds`, and no sampleable
/// prior — whenever a rule would read that base value as a chain start.
/// When `only_names` is `Some(set)`, restricts the check to those names (used
/// by `from_mle` / `from_params` when a parameter is absent from the file).
fn refuse_unseeded_base(
    resolved: &ResolvedParameters,
    base_specs: &[EstimatedParam],
    only_names: Option<&HashSet<&str>>,
) -> Result<(), InitError> {
    use crate::params_resolver::ValueSource;
    let spec_bounds: HashMap<&str, (f64, f64)> =
        base_specs.iter().map(|s| (s.name.as_str(), s.bounds())).collect();
    let params: Vec<String> = resolved
        .params
        .iter()
        .filter(|rp| {
            resolved.estimate_set.contains(&rp.name)
                && matches!(rp.source, ValueSource::EstimatePlaceholder)
                && only_names.is_none_or(|set| set.contains(rp.name.as_str()))
        })
        .map(|rp| match spec_bounds.get(rp.name.as_str()) {
            Some(&(lo, hi)) => format!("`{}` [{}, {}]", rp.name, lo, hi),
            None => format!("`{}`", rp.name),
        })
        .collect();
    if params.is_empty() {
        Ok(())
    } else {
        Err(InitError::NoBaseStart { params })
    }
}

/// Lift the builders' `Vec<Vec<EstimatedParam>>` into `ChainStart`s.
fn from_specs(
    per_chain: Vec<Vec<EstimatedParam>>,
    source: impl Fn(usize) -> InitSource,
) -> Vec<ChainStart> {
    per_chain
        .into_iter()
        .enumerate()
        .map(|(chain_id, specs)| ChainStart {
            chain_id,
            values: specs.iter().map(|s| (s.name.clone(), s.initial)).collect(),
            source: source(chain_id),
        })
        .collect()
}

fn draw_single(resolved: &ResolvedParameters, n_chains: usize) -> Vec<ChainStart> {
    // Every chain starts at the resolved base values. The values map
    // is restricted to `estimate_set`.
    let base = estimate_values_from_resolved(resolved);
    (0..n_chains).map(|chain_id| ChainStart {
        chain_id,
        values: base.clone(),
        source: InitSource::SeededBase,
    }).collect()
}

// ─── Sourced rules ───────────────────────────────────────────────────────────

/// `from_prior`: per-chain draw from each parameter's resolved prior,
/// restricted to the search box the parameter's transform keeps it in.
/// Parameters whose prior cannot be drawn from — flat, or hierarchical
/// (its hyperparameters have no values at chain-init time) — fall back to a
/// bounds-uniform draw with a startup warning, and are refused when they
/// have no finite bounds either.
///
/// The sampler's target is the prior truncated to that box, so a start drawn
/// outside it is not a draw from the target: under the scaled logit it is
/// clamped to the edge of the box, where the chain starts stuck. A draw that
/// lands outside is redrawn (up to [`MAX_PRIOR_BOX_REDRAWS`] times; a draw
/// that lands inside first time consumes one draw from the stream), and a
/// prior with almost no mass in the box falls back to a uniform draw within
/// it, with a warning.
fn draw_from_prior(
    resolved: &ResolvedParameters,
    base_specs: &[EstimatedParam],
    draw_specs: &[EstimatedParam],
    priors: &[(String, Prior)],
    n_chains: usize,
    seed: u64,
) -> Result<Vec<ChainStart>, InitError> {
    let model_bounds = bounds_map_for_estimate(resolved);
    let kept = kept_boxes(base_specs);
    let fallback_boxes = kept_boxes(draw_specs);
    // The box a fall-back uniform draw uses: the parameter's start box
    // (`[estimate.<p>] starts`) if set, else its search box, else the model's
    // declared range.
    let box_for = |name: &str| -> Option<(f64, f64)> {
        fallback_boxes
            .get(name)
            .or_else(|| kept.get(name))
            .or_else(|| model_bounds.get(name))
            .copied()
    };
    let mut no_prior_names: Vec<String> = Vec::new();
    let mut no_prior_no_bounds: Vec<String> = Vec::new();
    let mut priors_by_name: HashMap<String, Prior> = HashMap::new();
    for name in &resolved.estimate_set {
        let sampleable = priors
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p)
            .filter(|p| !matches!(p, Prior::Fixed(Density::Flat)) && !p.is_hierarchical());
        match sampleable {
            Some(p) => {
                priors_by_name.insert(name.clone(), p.clone());
            }
            None => {
                no_prior_names.push(name.clone());
                if box_for(name)
                    .map(|(lo, hi)| !lo.is_finite() || !hi.is_finite())
                    .unwrap_or(true)
                {
                    no_prior_no_bounds.push(name.clone());
                }
            }
        }
    }
    if !no_prior_no_bounds.is_empty() {
        return Err(InitError::NoPriorAndNoBounds {
            params: no_prior_no_bounds,
        });
    }
    if !no_prior_names.is_empty() {
        crate::out::detached().say(format_args!(
            "{w} starts = \"from_prior\": no sampleable prior for \
             {}; drawing those parameter(s) uniformly within their bounds instead. \
             Declare a `~ <dist>` prior in the model or a `prior = {{ ... }}` in \
             [estimate] to draw them from one.",
            no_prior_names.join(", "),
            w = crate::out::paint::warning_tag(),
        ));
    }
    let base = estimate_values_from_resolved(resolved);
    let mut box_fallbacks: Vec<String> = Vec::new();
    let mut starts: Vec<ChainStart> = Vec::with_capacity(n_chains);
    for chain_id in 0..n_chains {
        let chain_seed = derive_chain_seed(seed, chain_id);
        let mut rng = StatefulRng::new(chain_seed);
        let mut values = HashMap::with_capacity(resolved.estimate_set.len());
        for name in &resolved.estimate_set {
            let val = if let Some(prior) = priors_by_name.get(name) {
                let b = base.get(name).copied();
                match kept.get(name.as_str()) {
                    None => sample_prior_natural(prior, &mut rng, b),
                    Some(&(lo, hi)) => {
                        let drawn = (0..MAX_PRIOR_BOX_REDRAWS)
                            .map(|_| sample_prior_natural(prior, &mut rng, b))
                            .find(|x| (lo..=hi).contains(x));
                        match drawn {
                            Some(x) => x,
                            None => {
                                if !box_fallbacks.contains(name) {
                                    box_fallbacks.push(name.clone());
                                }
                                lo + rng.uniform() * (hi - lo)
                            }
                        }
                    }
                }
            } else if let Some((lo, hi)) = box_for(name) {
                lo + rng.uniform() * (hi - lo)
            } else {
                // Unreachable: NoPriorAndNoBounds would have caught
                // this above. Keep a defensive base-value fall-back.
                base.get(name).copied().unwrap_or(0.0)
            };
            values.insert(name.clone(), val);
        }
        starts.push(ChainStart {
            chain_id,
            values,
            source: InitSource::PriorDraw { seed: chain_seed },
        });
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
    Ok(starts)
}

/// How many prior draws `from_prior` tries for one parameter before falling
/// back to a uniform draw within the search box.
const MAX_PRIOR_BOX_REDRAWS: usize = 10_000;

/// The domain each estimated parameter's transform keeps it in. Every
/// domain is kept, so every parameter is present; an unbounded `real` has
/// the whole line.
fn kept_boxes(base_specs: &[EstimatedParam]) -> HashMap<&str, (f64, f64)> {
    base_specs.iter().map(|s| (s.name.as_str(), s.bounds())).collect()
}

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
    resolved: &'a ResolvedParameters,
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
    let missing: Vec<String> = resolved
        .estimate_set
        .iter()
        .filter(|n| !col_for.contains_key(n.as_str()))
        .cloned()
        .collect();
    if !missing.is_empty() {
        let expected_cols: Vec<&str> = resolved.estimate_set.iter().map(String::as_str).collect();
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
    let names: Vec<&String> = resolved.estimate_set.iter().collect();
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
    resolved: &ResolvedParameters,
    base_specs: &[EstimatedParam],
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
        parse_estimate_tsv_rows(resolved, &path, &header, &rows, "start-points TSV")?;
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
    resolved: &ResolvedParameters,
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
        parse_estimate_tsv_rows(resolved, &path, &header, &rows, "posterior draws TSV")?;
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
/// `fit_state.toml` records in `start_values`. A sampler's leaf is refused
/// before this runs ([`refuse_sampler_as_mle_source`]).
fn draw_from_mle(
    resolved: &ResolvedParameters,
    base_specs: &[EstimatedParam],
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
    apply_point_to_all_chains(resolved, base_specs, &path_buf, &values_in_file, n_chains,
        |path| InitSource::MlePoint { path })
}

/// `from_params`: all chains at a hand-written flat params TOML, whose text
/// is `text`, read from `path`.
fn draw_from_params(
    resolved: &ResolvedParameters,
    base_specs: &[EstimatedParam],
    path: &Path,
    text: &str,
    n_chains: usize,
) -> Result<Vec<ChainStart>, InitError> {
    // Reject files that look like fit-output (have `[focal]` or
    // `[mle]` sections, or a `final_loglik` scalar) — the actionable
    // hint redirects the user to `from_mle`.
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
    // The values come from the params-TOML reader every `--params` consumer
    // uses, so a fit's own `mle_params.toml` reads here as it does there: its
    // `[provenance]` table is fit metadata, not parameters, and is skipped.
    let values_in_file = crate::util::parse_params_text(&path.to_string_lossy(), text)
        .map_err(|msg| InitError::SchemaMismatch {
            path: path_buf.clone(),
            expected: "flat params TOML (top-level keys = parameter names)",
            msg,
        })?;
    apply_point_to_all_chains(resolved, base_specs, &path_buf, &values_in_file, n_chains,
        |path| InitSource::ParamsPoint { path })
}

fn apply_point_to_all_chains<F>(
    resolved: &ResolvedParameters,
    base_specs: &[EstimatedParam],
    path: &Path,
    values_in_file: &HashMap<String, f64>,
    n_chains: usize,
    make_source: F,
) -> Result<Vec<ChainStart>, InitError>
where F: Fn(PathBuf) -> InitSource,
{
    let bounds_map = bounds_map_for_estimate(resolved);
    let base = estimate_values_from_resolved(resolved);
    let needed: HashSet<&str> = resolved.estimate_set.iter()
        .map(|s| s.as_str()).collect();
    let missing: Vec<String> = needed.iter()
        .filter(|n| !values_in_file.contains_key(**n))
        .map(|s| (*s).to_string())
        .collect();
    let missing_unbounded: HashSet<&str> = missing
        .iter()
        .filter(|n| {
            !bounds_map
                .get(n.as_str())
                .is_some_and(|&(lo, hi)| lo.is_finite() && hi.is_finite())
        })
        .map(|s| s.as_str())
        .collect();
    if !missing_unbounded.is_empty() {
        refuse_unseeded_base(resolved, base_specs, Some(&missing_unbounded))?;
    }
    if !missing.is_empty() {
        crate::out::detached().say(format_args!(
            "{w} starts source `{}` is missing \
             parameter(s): {}. Falling back to bounds-uniform for \
             those parameter(s).",
            path.display(), missing.join(", "), w = crate::out::paint::warning_tag()));
    }
    let path_buf: PathBuf = path.to_path_buf();
    // Build the per-chain values once — all chains share the point;
    // the per-chain RNG only fires for the bounds-uniform fall-back
    // on missing names, and we want that draw to vary across chains.
    let starts: Vec<ChainStart> = (0..n_chains).map(|chain_id| {
        let mut values = HashMap::with_capacity(resolved.estimate_set.len());
        let mut rng = StatefulRng::new(
            derive_chain_seed(0xfa11_bac0u64, chain_id));
        for name in &resolved.estimate_set {
            let val = match values_in_file.get(name) {
                Some(&v) => v,
                None => match bounds_map.get(name) {
                    Some(&(lo, hi)) if lo.is_finite() && hi.is_finite() =>
                        lo + rng.uniform() * (hi - lo),
                    _ => base.get(name).copied().unwrap_or(0.0),
                },
            };
            values.insert(name.clone(), val);
        }
        ChainStart {
            chain_id,
            values,
            source: make_source(path_buf.clone()),
        }
    }).collect();
    Ok(starts)
}

// ─── Helpers ────────────────────────────────────────────────────────────────

/// Bounds map restricted to `estimate_set`. Missing bounds → omitted.
///
/// Reads the same search box the transform clamps to
/// (`params_resolver::resolved_bounds`), so a `probability` that declared no
/// `in [lo, hi]` has `[0, 1]` here and is not omitted.
fn bounds_map_for_estimate(resolved: &ResolvedParameters) -> HashMap<String, (f64, f64)> {
    resolved.model.parameters.iter()
        .filter(|p| resolved.estimate_set.contains(&p.name))
        .filter_map(|p| crate::params_resolver::resolved_bounds(p).map(|b| (p.name.clone(), b)))
        .collect()
}

/// Resolved base-value map restricted to `estimate_set`. Built from
/// `resolved.params` so the per-parameter `value` is always present.
fn estimate_values_from_resolved(resolved: &ResolvedParameters) -> HashMap<String, f64> {
    resolved.params.iter()
        .filter(|p| resolved.estimate_set.contains(&p.name))
        .map(|p| (p.name.clone(), p.value))
        .collect()
}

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
    pub fn records(&self, base_specs: &[EstimatedParam]) -> Vec<ChainStartRecord> {
        let per_chain = self.to_estimated_params(base_specs);
        let mut rows = Vec::new();
        for (chain_id, specs) in per_chain.iter().enumerate() {
            for r in self.rejected.iter().filter(|r| r.chain_id == chain_id) {
                rows.push(ChainStartRecord {
                    chain_id: ChainIndex(chain_id),
                    attempt: r.attempt,
                    status: "rejected",
                    source: source_label(&self.rule, ChainIndex(chain_id)),
                    values: base_specs
                        .iter()
                        .map(|s| r.values.get(&s.name).copied().unwrap_or(s.initial))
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
                values: specs.iter().map(|s| s.initial).collect(),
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
pub fn write_chain_starts_tsv(
    files: &dyn crate::fit::output::RunWriter,
    base: &[EstimatedParam],
    rule: &ChainStarts,
    records: &[ChainStartRecord],
) -> Result<(), String> {
    use std::io::Write as _;
    let mut f: Vec<u8> = Vec::new();
    (|| -> std::io::Result<()> {
        let n_chains = records.iter().map(|r| r.chain_id.0 + 1).max().unwrap_or(0);
        let n_retried = records.iter().filter(|r| r.status == "rejected").count();
        // Comment header — stable, machine-parseable.
        writeln!(f, "# camdl chain_starts; starts={}; chains={}; kind={}; retried={}",
            rule.spelled(), n_chains, rule.kind().as_str(), n_retried)?;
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
            "source".to_string(),
        ];
        for spec in base { cols.push(spec.name.clone()); }
        cols.push("ess".to_string());
        cols.push("reason".to_string());
        writeln!(f, "{}", cols.join("\t"))?;
        for rec in records {
            let mut fields = vec![
                rec.chain_id.to_string(), rec.attempt.to_string(),
                rec.status.to_string(), rec.source.clone(),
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
    use crate::params_resolver::{ParameterRole, ResolvedParameter, ValueSource};
    use sim::inference::types::Transform;

    use indexmap::IndexSet;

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

    fn mk_resolved(parameters: Vec<ir::parameter::Parameter>,
                   estimate: &[&str]) -> ResolvedParameters {
        let estimate_set: IndexSet<String> = estimate.iter()
            .map(|s| s.to_string()).collect();
        let params: Vec<ResolvedParameter> = parameters.iter().map(|p| {
            ResolvedParameter {
                name: p.name.clone(),
                value: p.value.resolved_value().unwrap(),
                source: ValueSource::ModelDefault,
                role: if estimate_set.contains(&p.name) {
                    ParameterRole::Estimated
                } else {
                    ParameterRole::Fixed {
                        reason: crate::params_resolver::FixReason::NotInEstimate,
                    }
                },
                overrides: Vec::new(),
            }
        }).collect();
        let model = ir::Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "test".into(),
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
            parameters,
            initial_conditions: ir::model::InitialConditions::default(),
            output: ir::model::OutputConfig {
                times: ir::model::OutputSchedule::AtTimes(vec![]),
                trajectory: true,
                observations: false,
            },
            simulation: ir::model::SimulationConfig {
                t_start: 0.0, t_end: 1.0,
                dt: None, rng_seed: None,
                integrator: Default::default(),
                t_end_anchor: None, t_start_anchor: None,
            },
            presets: vec![],
            model_structure: None,
            balance: None,
            identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        };
        ResolvedParameters {
            params, estimate_set, model, pinned_over_estimate: vec![], context: Default::default(),
        }
    }

    /// `EstimatedParam` specs for the resolved view's estimate set, with the
    /// bounds the model declares, as the (non-log) map onto them.
    fn specs_for(resolved: &ResolvedParameters) -> Vec<EstimatedParam> {
        resolved.estimate_set.iter().enumerate().map(|(i, name)| {
            let p = resolved.model.parameters.iter().find(|p| &p.name == name).unwrap();
            let (lower, upper) = crate::params_resolver::resolved_bounds(p)
                .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            EstimatedParam {
                name: name.clone(),
                index: i,
                initial: p.value.resolved_value().unwrap(),
                transform: Transform::for_domain(lower, upper, false).expect("domain"),
            }
        }).collect()
    }

    /// The priors the model declares, resolved the way the runner does.
    fn priors_for(resolved: &ResolvedParameters) -> Vec<(String, Prior)> {
        resolved.estimate_set.iter().map(|name| {
            let p = resolved.model.parameters.iter().find(|p| &p.name == name).unwrap();
            let prior = match p.prior_dist() {
                Some(pd) => Prior::from_ir(pd),
                None => Prior::Fixed(Density::Flat),
            };
            (name.clone(), prior)
        }).collect()
    }

    fn draw(
        resolved: &ResolvedParameters,
        starts: &ResolvedStarts,
        n_chains: usize,
        seed: u64,
    ) -> Result<DrawnStarts, InitError> {
        let base_specs = specs_for(resolved);
        let priors = priors_for(resolved);
        let ctx = StartContext { resolved, base_specs: &base_specs, draw_specs: &base_specs, priors: &priors };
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

    /// A point rule has nothing to redraw; the bounds-based spread rules fall
    /// back to the base point at one chain, so there is nothing new there
    /// either; every other spread rule admits a fresh draw.
    #[test]
    fn can_redraw_is_a_property_of_the_rule_and_the_chain_count() {
        assert!(!can_redraw(&ChainStarts::Point(Point::Declared), 4));
        assert!(!can_redraw(&ChainStarts::Point(Point::FromMle { source: super::super::starts::Handle("@a".into()) }), 4));
        assert!(!can_redraw(&ChainStarts::Spread(Spread::Lhs), 1));
        assert!(!can_redraw(&ChainStarts::Spread(Spread::UniformUnconstrained), 1));
        assert!(can_redraw(&ChainStarts::Spread(Spread::UniformUnconstrained), 2));
        assert!(can_redraw(&ChainStarts::Spread(Spread::Lhs), 2));
        assert!(can_redraw(&ChainStarts::Spread(Spread::FromPrior), 1));
        assert!(can_redraw(&ChainStarts::Spread(Spread::FromPosterior { source: super::super::starts::Handle("d.tsv".into()), chains: None }), 1));
    }

    /// A redraw is a fresh draw under the same rule — a different point,
    /// reproducible from `(seed, attempt)`, and a different one per attempt.
    #[test]
    fn redraw_gives_a_fresh_reproducible_point_under_the_same_rule() {
        let resolved = mk_resolved(
            vec![
                mk_param("beta", 0.3, Some(ir::parameter::PriorDist::LogNormal(
                    ir::parameter::LogNormalPrior { mu: -1.0, sigma: 0.5 })), Some((0.01, 5.0))),
                mk_param("gamma", 0.1, Some(ir::parameter::PriorDist::LogNormal(
                    ir::parameter::LogNormalPrior { mu: -2.0, sigma: 0.5 })), Some((0.01, 1.0))),
            ],
            &["beta", "gamma"],
        );
        let base_specs = specs_for(&resolved);
        let priors = priors_for(&resolved);
        let ctx = StartContext { resolved: &resolved, base_specs: &base_specs, draw_specs: &base_specs, priors: &priors };
        for rule in [
            ChainStarts::Spread(Spread::FromPrior),
            ChainStarts::Spread(Spread::UniformUnconstrained),
            ChainStarts::Spread(Spread::Lhs),
            ChainStarts::Spread(Spread::Uniform),
        ] {
            let starts = ResolvedStarts::bare(rule.clone());
            let first = draw_chain_starts(&ctx, &starts, 3, 7).unwrap();
            for chain_id in 0..3 {
                let a1 = redraw_chain_start(&ctx, &starts, 3, chain_id, 7, 1).unwrap();
                let a1_again = redraw_chain_start(&ctx, &starts, 3, chain_id, 7, 1).unwrap();
                let a2 = redraw_chain_start(&ctx, &starts, 3, chain_id, 7, 2).unwrap();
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
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let base_specs = specs_for(&resolved);
        let mut drawn = draw(&resolved, &ResolvedStarts::bare(ChainStarts::Spread(Spread::Lhs)), 2, 1)
            .unwrap();
        let redrawn = ChainStart {
            chain_id: 1,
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
        let rows = drawn.records(&base_specs);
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
        write_chain_starts_tsv(&crate::fit::output::DirWriter::new(&dir), &base_specs, &drawn.rule, &rows).unwrap();
        let text = std::fs::read_to_string(dir.join("chain_starts.tsv")).unwrap();
        assert!(text.starts_with("# camdl chain_starts; starts=lhs; chains=2; kind=spread; retried=1\n"), "{text}");
        let header = text.lines().find(|l| !l.starts_with('#')).unwrap();
        assert_eq!(header, "chain_id\tattempt\tstatus\tsource\tbeta\tess\treason");
        assert!(text.contains("1\t0\trejected\tlhs:chain-1\t0.99\t1.020\tEssCollapsed at obs_window=3"), "{text}");
        assert!(text.contains("1\t1\taccepted\tlhs:chain-1\t0.42\t\t\n"), "{text}");
        std::fs::remove_dir_all(&dir).ok();

        // A chain whose last attempt failed too is `refused`.
        let refused = drawn.clone().with_retry_outcome(vec![None, None], vec![], vec![1]);
        let rows = refused.records(&base_specs);
        assert_eq!(rows.iter().find(|r| r.chain_id == ChainIndex(1)).unwrap().status, "refused");

        // A chain the run dropped after it started is `skipped`, with the
        // reason; the rejected attempts before it are unchanged.
        let skipped = drawn.clone().with_skipped(vec![(1, "PF degenerate: EssCollapsed".into())]);
        let rows = skipped.records(&base_specs);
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
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.42, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let base_specs = specs_for(&resolved);
        let priors = vec![(
            "beta".to_string(),
            Prior::Fixed(Density::Uniform { lower: 0.4, upper: 0.5 }),
        )];
        let ctx = StartContext { resolved: &resolved, base_specs: &base_specs, draw_specs: &base_specs, priors: &priors };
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
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.42, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let base_specs = specs_for(&resolved);
        let priors = vec![(
            "beta".to_string(),
            Prior::Fixed(Density::Beta { alpha: 0.05, beta: 1.0 }),
        )];
        let ctx = StartContext { resolved: &resolved, base_specs: &base_specs, draw_specs: &base_specs, priors: &priors };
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

    /// A start the user gave is not redrawn: `uniform`'s chain 0 is the
    /// declared start, here on the bound, and is left for the refusal.
    #[test]
    fn a_given_start_on_a_bound_is_not_redrawn() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.0, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let base_specs = specs_for(&resolved);
        let priors = priors_for(&resolved);
        let ctx = StartContext { resolved: &resolved, base_specs: &base_specs, draw_specs: &base_specs, priors: &priors };
        for rule in [ChainStarts::Spread(Spread::Uniform), ChainStarts::Point(Point::Declared)] {
            let drawn = draw_chain_starts(&ctx, &ResolvedStarts::bare(rule), 4, 3).unwrap();
            assert_eq!(drawn.starts[0].values["beta"], 0.0);
        }
    }

    /// An estimated `real` parameter `shift` declaring no range, with
    /// `prior ~ normal(-1, 1)`, and the spec the runner builds for it: the
    /// runner's own search box and transform, not a test-local choice.
    fn unbounded_real() -> (ResolvedParameters, Vec<EstimatedParam>) {
        unbounded(ir::parameter::ParamKind::Real)
    }

    /// As [`unbounded_real`], for a parameter of `kind`.
    fn unbounded(kind: ir::parameter::ParamKind) -> (ResolvedParameters, Vec<EstimatedParam>) {
        let mut p = mk_param("shift", 0.5,
            Some(ir::parameter::PriorDist::Normal(
                ir::parameter::NormalPrior { mean: -1.0, sd: 1.0 })),
            None);
        p.param_kind = Some(kind);
        let (lower, upper) = crate::fit::runner::resolve_search_box("shift", None, &p).unwrap();
        let transform = crate::fit::runner::derive_transform_with_bounds(kind, (lower, upper)).unwrap();
        let resolved = mk_resolved(vec![p], &["shift"]);
        let spec = EstimatedParam {
            name: "shift".into(), index: 0, initial: 0.5, transform,
        };
        (resolved, vec![spec])
    }

    #[test]
    fn a_box_spreading_rule_refuses_an_unbounded_real_parameter() {
        let (resolved, base_specs) = unbounded_real();
        let priors = priors_for(&resolved);
        let ctx = StartContext { resolved: &resolved, base_specs: &base_specs, draw_specs: &base_specs, priors: &priors };
        for rule in [Spread::Uniform, Spread::Lhs, Spread::UniformUnconstrained] {
            let rule = ChainStarts::Spread(rule);
            let err = draw_chain_starts(&ctx, &ResolvedStarts::bare(rule.clone()), 4, 1)
                .expect_err("no box to draw within")
                .to_string();
            assert!(err.contains("these parameters have no finite one: `shift` [-inf, inf]."),
                "{}: {err}", rule.spelled());
            assert!(err.contains("`from_prior`") && err.contains("bounds = [lo, hi]"),
                "{}: {err}", rule.spelled());
            // One chain draws nothing, so there is nothing to refuse.
            assert!(draw_chain_starts(&ctx, &ResolvedStarts::bare(rule), 1, 1).is_ok());
        }
    }

    #[test]
    fn a_box_spreading_rule_refuses_an_unbounded_rate_parameter() {
        let (resolved, base_specs) = unbounded(ir::parameter::ParamKind::Rate);
        assert!(matches!(base_specs[0].transform, Transform::LowerBounded { .. }));
        let priors = priors_for(&resolved);
        let ctx = StartContext { resolved: &resolved, base_specs: &base_specs, draw_specs: &base_specs, priors: &priors };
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
        let (resolved, base_specs) = unbounded_real();
        let priors = priors_for(&resolved);
        let ctx = StartContext { resolved: &resolved, base_specs: &base_specs, draw_specs: &base_specs, priors: &priors };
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
            (ResolvedStarts::bare(ChainStarts::Point(Point::Declared)), "seeded_base"),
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
    fn single_puts_every_chain_at_the_seeded_base() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        let starts = draw(
            &resolved, &ResolvedStarts::bare(ChainStarts::Point(Point::Declared)), 3, 0,
        ).unwrap();
        for cs in &starts.starts {
            assert!((cs.values["beta"] - 0.3).abs() < 1e-12);
            assert!(matches!(cs.source, InitSource::SeededBase));
        }
    }

    #[test]
    fn spread_rules_degrade_to_the_base_point_at_one_chain() {
        let resolved = mk_resolved(
            vec![mk_param("beta", 0.3, None, Some((0.0, 1.0)))],
            &["beta"],
        );
        for rule in [
            ChainStarts::Spread(Spread::Lhs),
            ChainStarts::Spread(Spread::Uniform),
            ChainStarts::uniform_unconstrained(),
        ] {
            let starts = draw(&resolved, &ResolvedStarts::bare(rule.clone()), 1, 7).unwrap();
            assert_eq!(starts.starts.len(), 1);
            assert!((starts.starts[0].values["beta"] - 0.3).abs() < 1e-12, "{}", rule.tag());
            assert!(matches!(starts.starts[0].source, InitSource::SeededBase));
        }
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
            EstimatedParam {
                name: "beta".into(), index: 0, initial: 0.3,
                transform: Transform::Identity,
            },
        ];
        let rule = ChainStarts::Point(Point::FromMle {
            source: super::super::starts::Handle("@up".into()),
        });
        let accepted = |chain_id: ChainIndex| ChainStartRecord {
            chain_id, attempt: 0, status: "accepted",
            source: source_label(&rule, chain_id), values: vec![0.25],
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
        assert_eq!(body[0], "chain_id\tattempt\tstatus\tsource\tbeta\tess\treason");
        assert_eq!(body[1], "0\t0\taccepted\tfrom_mle\t0.25\t\t");
        assert_eq!(body[2], "1\t0\taccepted\tfrom_mle\t0.25\t\t");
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
            EstimatedParam {
                name: "beta".into(), index: 0, initial: 0.3,
                transform: Transform::Identity,
            },
        ];
        let rule = ChainStarts::uniform_unconstrained();
        let records: Vec<ChainStartRecord> = ChainIndex::all(3).map(|chain_id| ChainStartRecord {
            chain_id, attempt: 0, status: "accepted",
            source: source_label(&rule, chain_id),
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
        assert!(!can_redraw(&rule, 3), "from_table never silently replaces a chain's row");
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
}
