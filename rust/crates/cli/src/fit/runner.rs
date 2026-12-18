//! Shared chain-running logic for all fit methods.
//!
//! Handles: model loading and parameter resolution ([`FitRunConfig::build`]),
//! the estimated parameters' search boxes and transforms, observation-stream
//! loading and the holdout partition, chain starts and their pre-flight
//! scoring, IF2 chain execution with clean re-evaluation of each chain's
//! estimate, chain agreement (Â) and the samplers' R̂ / ESS diagnostics
//! ([`MethodConvergence`]), and prior resolution and validation.

use sim::time::TIME_TIE_EPS;
use crate::out::paint::Style;
use score::convergence::ChainIndex;
use crate::fit::loglik_eval;
use crate::params_resolver::resolved_bounds;
use sim::{
    compiled_model::CompiledModel,
    inference::{
        if2::{run_if2_with_plan, IF2Config, EstimatedParam, IF2Result, If2Step, PerturbAt, Transform, ZSd},
    parameter_plan::ParameterPlan,
        particle_filter::Observation,
        pmmh::Prior,
        prior::Density,
        diagnostic::{DiagnosticCollector, DiagnosticKind},
    },
    rng::StatefulRng,
};
use std::collections::{BTreeMap, HashMap};

use super::observed_rows::ObservedRow;
use super::training_partition::{observed_window, PartitionError, PartitionRule, TrainingPartition};
use crate::caltime_load::TemporalCell;
use std::sync::Arc;

/// One observation data stream with its projection and likelihood.
#[derive(Clone)]
pub struct ObsStream {
    pub name: String,
    /// Resolved projection (incidence / prevalence / snapshot expression)
    /// built from the IR observation block.
    pub projection: sim::inference::multi_stream_obs::StreamProjection,
    pub obs_model_ir: ir::observation::ObservationModel,
    /// Dense placeholder view (a hole shows as value 0) used only by the
    /// startup diagnostics and the canonical-times path. Scoring does not
    /// read its values; the per-time cells, with their holes, are in
    /// `cells`. The times are correct whether or not a row is a hole.
    pub data: Vec<Observation>,
    /// The per-time observation cells the likelihood scores, parallel to
    /// `data`. `None` is a hole (the `NA` token): its time stays in the
    /// grid (so the incidence accumulator still resets at its index) but it
    /// carries no value and contributes no likelihood term.
    /// `Some(ObsCell::Scalar(v))` is the observed value `v`. The observation
    /// model (`MultiStreamObsModel`) skips holes when scoring.
    pub cells: Vec<Option<sim::inference::ObsCell>>,
    /// Per-observation auxiliary data (binomial `n = tested`, person-time
    /// offset), parallel to `cells`; each row a name→value list the likelihood
    /// reads by `Expr::ObsColumnRef`. Empty inner vec when the likelihood
    /// references no aux column or the cell is a hole. (§3, §6.1.)
    pub aux: Vec<Vec<(String, f64)>>,
    /// What this stream's rows cover: the periods the model's declaration
    /// assigns them, or the instants a state read is taken at.
    /// Built once by the loader, from the same file read that produced `data`,
    /// so a row's window and its scoring boundary cannot come from two
    /// different places.
    pub times: sim::inference::StreamTimes,
    /// The rows themselves, as the one row reader read them and the loader
    /// filtered them; `data`, `cells`, `aux` and `times` are their columns.
    /// The training partition is built from these.
    pub rows: Vec<super::observed_rows::ObservedRow>,
}

impl ObsStream {
    /// Keep the first `n` rows, across every per-row vector at once: the
    /// training prefix a [`super::training_partition::TrainingPartition`]
    /// records.
    ///
    /// A stream carries five vectors indexed by the same row (`rows`,
    /// `data`, `cells`, `aux` and `times`), and `bind` rejects any
    /// disagreement in their lengths. Truncating all five here, in one
    /// method, keeps a caller from cutting some of them and not the others.
    pub(crate) fn truncate_rows(&mut self, n: usize) {
        self.rows.truncate(n);
        self.data.truncate(n);
        self.cells.truncate(n);
        self.aux.truncate(n);
        self.times = truncate_stream_times(&self.times, n);
    }

    /// The stream with no value to assimilate in any row ending at or after
    /// `from`: the same rows, so a filter over it stops where a filter over
    /// the stream stops, and computes what that filter computes up to its
    /// first stop at `from`, where it assimilates nothing.
    pub(crate) fn withholding_from(&self, from: f64) -> ObsStream {
        let mut s = self.clone();
        for row in &mut s.rows {
            if row.measures.end() >= from - crate::OBS_SNAP_EPS && matches!(row.cell, Some(sim::inference::ObsCell::Scalar(_))) {
                row.cell = None;
            }
        }
        (s.data, s.cells, s.aux) = observation_columns(&s.rows);
        s
    }

    /// Replace the stream's rows by `rows`, rows of the same stream read from
    /// the file at `path` under `opts`, setting every column from them as
    /// the loader sets them, so that all five stay parallel.
    pub(crate) fn replace_rows(
        &mut self,
        rows: Vec<super::observed_rows::ObservedRow>,
        path: &str,
        opts: &crate::caltime_load::TimeOpts,
    ) -> Result<(), String> {
        self.times = crate::pfilter::stream_times_of_rows(&self.obs_model_ir, &rows, path, opts)?;
        let (data, cells, aux) = observation_columns(&rows);
        self.data = data;
        self.cells = cells;
        self.aux = aux;
        self.rows = rows;
        Ok(())
    }
}

/// The first `n` of a stream's per-row times: what a training prefix keeps of
/// the windows (or instants) the rows cover.
pub(crate) fn truncate_stream_times(
    times: &sim::inference::StreamTimes,
    n: usize,
) -> sim::inference::StreamTimes {
    match times {
        sim::inference::StreamTimes::Intervals(ps) =>
            sim::inference::StreamTimes::Intervals(ps[..n.min(ps.len())].to_vec()),
        sim::inference::StreamTimes::Instants(ts) =>
            sim::inference::StreamTimes::Instants(ts[..n.min(ts.len())].to_vec()),
    }
}

/// Everything a fit method needs to run on one problem: the compiled model,
/// the parameter values and estimated parameters, the observation streams
/// cut to their training rows, and the filter settings.
pub struct FitRunConfig {
    pub compiled: Arc<CompiledModel>,
    pub model: ir::Model,
    /// Pre-filter snapshot — every intervention and event declared in the
    /// model file, whether or not the active scenario enabled it. Used by
    /// `print_scheduled_actions_summary` to show a "N active of M declared"
    /// block on startup.
    pub model_declared: ir::Model,
    pub model_ir_json: String,
    pub base_params: Vec<f64>,
    /// Estimated parameter names whose `base_params` slot holds only a
    /// structural placeholder (unbounded parameter with no `start`, no finite
    /// `starts`/`bounds`, and no sampleable prior). Sourced rules like
    /// `from_table` / `from_posterior` overwrite these slots; base-reading
    /// rules (`single`, 1-chain spreads) refuse them rather than running at
    /// the placeholder.
    pub unseeded_base_params: std::collections::HashSet<String>,
    /// Names of all parameters, parallel to `base_params`. Built from
    /// `model.parameters` at setup time. Used by the PMMH / PGAS
    /// hierarchical-prior env to resolve `Expr::Param(name)` references
    /// against current values.
    pub param_names: Vec<String>,
    pub estimated_params: Vec<EstimatedParam>,
    /// Parameter plan mapping active sampler/optimizer coordinates to canonical
    /// model parameters (scalar-only when no reparameterizations are selected).
    pub parameter_plan: ParameterPlan,
    /// The method's resolved step for each estimated parameter, by name.
    /// IF2's are also in `if2_config.steps`; PMMH and MH start their
    /// proposals from these.
    pub steps: super::steps::ResolvedSteps,
    /// Each estimated parameter's map and the start θ₀ its step's
    /// natural-scale equivalent is taken at (`steps::conversion_points`), by
    /// name. One point for every chain, whatever the starts rule.
    pub step_points: indexmap::IndexMap<String, (Transform, Option<super::steps::Theta0>)>,
    /// Canonical observation times (shared across all streams).
    pub observations: Vec<Observation>,
    /// Per-stream data. For single-stream models, len() == 1.
    pub streams: Vec<ObsStream>,
    pub if2_config: IF2Config,
    pub n_chains: usize,
    pub seed: u64,
    /// IC-free inference flag. When true, the PF/IF2/PGAS log-likelihood
    /// accumulation skips the first observation (y₁ is still used to
    /// weight and resample — that's how the initial state gets pinned).
    /// Set from the problem's likelihood objective
    /// (`skips_first_observation`), and passed to the filter as
    /// `SMCConfig.skip_first_obs_from_loglik`. See
    /// docs/dev/proposals/archive/pre-alpha/2026-04-18-ic-free-inference.md.
    pub ic_free: bool,
    /// How each IF2 chain's final estimate is re-scored by high-particle
    /// filter replicates before the winner is chosen. `build` leaves the
    /// `Default` (`LoglikEvalConfig::default()`); the `camdl fit run`
    /// dispatch (`fit/mod.rs`) overwrites it with the method's resolved
    /// setting.
    pub loglik_eval: super::config_v2::LoglikEvalConfig,
    /// The compound convergence gate's thresholds, set the same way as
    /// `loglik_eval`.
    pub gate: super::config_v2::GateConfig,
    /// Which rows the streams above were cut to: decided by `build` from the
    /// fit's holdout declaration (every row, without one). Recorded into
    /// `fit.meta.json` as the record that no held-out row trained the fit
    /// (docs/dev/proposals/2026-08-29-honest-predictive-evaluation.md
    /// §3.7.3(b)).
    pub training_partition: TrainingPartition,
    /// The startup lines saying which rows trained, decided with the
    /// partition. `build` does not print them: a fit builds its config more
    /// than once (to record the partition, then in the method's runner), and
    /// `fit run` says them once, where it records the partition.
    pub partition_lines: PartitionLines,
}

/// Result of running multiple IF2 chains.
///
/// `best_chain` / `best_loglik` are the clean-evaluation winner: each
/// chain's IF2 final-iteration mean re-scored with M high-particle
/// filter replicates, combined as `loglik_eval` says (logmeanexp on the
/// likelihood scale by default; pomp's `coef(mif2_out)` + `pfilter`
/// workflow, Ionides et al. 2015 PNAS). The in-run
/// `IF2Result::final_loglik` is not used to choose: the maximum over
/// noisy in-run filter estimates is biased upward. The full per-chain
/// table is `loglik_eval.per_chain`; the winner's θ̂ and SE are
/// `loglik_eval.per_chain[overall_winner_idx]`.
pub struct ChainResults {
    /// `(chain index, result)` for every chain that ran, in chain order.
    pub results: Vec<(usize, IF2Result)>,
    /// `(chain index, reason)` for every chain that started and was skipped
    /// before the end because its particle filter degenerated. Together with
    /// `results` it covers every chain the run started.
    pub skipped: Vec<(usize, String)>,
    /// The winner: the same number `fit_state.toml`, `run.json`, the
    /// `chain_N/` directory and the stderr lines carry.
    pub best_chain: ChainIndex,
    pub best_loglik: f64,
    pub chain_agreement: HashMap<String, f64>,
    pub loglik_eval: super::loglik_eval::LoglikEvalOutcome,
}

/// A fit's model and the parameter values it runs on, before anything
/// compiles: what [`FitRunConfig::build`] resolves, and what `fit run`
/// records into `fit.meta.json`'s `parameters_provenance` and reports as
/// notices, once per fit segment.
pub(crate) struct FitParameters {
    /// The loaded model before the scenario's intervention filter, for the
    /// startup diagnostic (declared vs active).
    pub model_declared: ir::Model,
    pub model_ir_json: String,
    pub resolved: crate::params_resolver::ResolvedParameters,
}

/// Give every `[estimate]` parameter that has no value yet one, so the
/// resolver does not refuse it as unset: its `start`, else a draw within its
/// bounds, else (no finite box) a draw from its proper prior. One function
/// for every command that reads a fit config's `[estimate]` (`fit run`,
/// `profile --fit`), so a bare `beta = {}` entry means the
/// same everywhere (run-spec §1.4). The draw is keyed by `(seed, name)`.
///
/// `no_prior_draw` names parameters that must not fall back to a prior draw
/// (a profile's swept parameters: the caller seeds those from the sweep).
/// Returns where each seeded value came from, for
/// [`crate::params_resolver::ResolvedParameters::attribute_seeded_starts`].
pub(crate) fn seed_estimate_starts(
    model: &mut ir::Model,
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    seed: u64,
    no_prior_draw: &std::collections::HashSet<String>,
) -> HashMap<String, crate::params_resolver::ValueSource> {
    let mut seeded: HashMap<String, crate::params_resolver::ValueSource> = HashMap::new();
    let start_priors: HashMap<String, Prior> = estimate.keys()
        .map(|n| (n.clone(), resolve_prior(n, estimate, model).0))
        .collect();
    for (name, spec) in estimate {
        if let Some(p) = model.parameters.iter_mut().find(|p| p.name == *name) {
            if p.value.resolved_value().is_none() {
                let bounds = spec.starts.or(spec.bounds).or_else(|| resolved_bounds(p));
                // A parameter with no kind gets no seeded start; resolution
                // refuses it below ([`estimated_kind`]).
                let kind = p.param_kind;
                let value = spec.start.or_else(|| bounds.zip(kind).map(|((lo, hi), kind)| {
                    let log_scale = derive_transform_with_bounds(kind, (lo, hi))
                        .is_ok_and(|t| t.log_spaced());
                    super::init::draw_start_in_bounds(lo, hi, log_scale, seed, name)
                })).or_else(|| {
                    // No start and no finite box (an unbounded `real` or
                    // `instant`, searched over (−∞, ∞)): a draw from the
                    // parameter's proper prior, keyed by (seed, name) as the
                    // box draw is. With no proper prior either, the resolver
                    // below refuses the parameter as having no value.
                    if no_prior_draw.contains(name) { return None; }
                    let prior = &start_priors[name];
                    if matches!(prior, Prior::Fixed(Density::Flat) | Prior::Hierarchical(_)) {
                        return None;
                    }
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    seed.hash(&mut h);
                    name.hash(&mut h);
                    let mut rng = sim::rng::StatefulRng::new(h.finish());
                    Some(super::chain_starts::sample_prior_natural(prior, &mut rng, None))
                });
                if let Some(v) = value {
                    // Fill the optimiser start without collapsing to a Fixed
                    // constant: the parameter stays estimated (bounds and
                    // prior intact), the resolver accepts it as set, and
                    // `default_params` gets the start.
                    p.value = p.value.with_value(v);
                    seeded.insert(name.clone(), crate::params_resolver::ValueSource::EstimateStart {
                        drawn: spec.start.is_none(),
                    });
                } else if kind.is_some() {
                    // Unbounded parameter with no declared `start`, no finite
                    // `starts`/`bounds` box, and no sampleable prior (e.g.
                    // `beta : rate` with `beta = {}` in fit.toml). Seed a
                    // strictly-interior placeholder so parameter resolution and
                    // model compilation succeed; `draw_chain_starts` then either
                    // overwrites it from a sourced rule (`from_table`,
                    // `from_posterior`, `from_mle`, `from_params`) or refuses
                    // rules that need a box / base point with the exact
                    // start-rule diagnostic instead of "has no value".
                    if let Ok((lo, hi)) = resolve_search_box(name, spec.bounds, p) {
                        let placeholder = match (lo.is_finite(), hi.is_finite()) {
                            (true, false)  => lo + 1.0,
                            (false, true)  => hi - 1.0,
                            (false, false) => 0.0,
                            (true, true)   => 0.5 * (lo + hi),
                        };
                        p.value = p.value.with_value(placeholder);
                        seeded.insert(
                            name.clone(),
                            crate::params_resolver::ValueSource::EstimatePlaceholder,
                        );
                    }
                }
            }
        }
    }
    seeded
}

/// Load `fit`'s model and resolve its parameter values ([`FitParameters`]).
/// Pure of reporting: the caller emits the resolution's notices.
///
/// `seed` draws the start of an estimated parameter that has neither a value
/// nor an `[estimate].start`.
pub(crate) fn resolve_fit_parameters(
    fit: &super::config_v2::Problem,
    seed: u64,
) -> Result<FitParameters, String> {
    // Load the model: the IR `cmd_fit_run_v2` compiled once up front, under
    // its compile settings (`Problem::compiled_model`), so a swept or
    // replicated fit doesn't re-invoke camdlc per (cell × sweep point). The
    // identity path is always `model.camdl`, not this.
    let model_path = fit.compiled_model()?;
    let (mut model_pre, model_ir_json) = crate::util::load_ir(model_path)?;
    // Resolve the model's observation anchors from this fit's bound data,
    // before anything compiles. Not optional: `ode_grad.rs` takes the
    // integration window from `simulation.t_end`, so an unresolved horizon
    // would integrate nothing.
    //
    // `run_fit` normally resolves once up front and repoints `compiled_ir`
    // at the substituted IR, so this is a no-op there. It is needed because a
    // `FitRunConfig` can also be built by entry points that do not go
    // through `run_fit`. The same function on the same window gives the same
    // result, so resolving again is idempotent.
    if crate::obs_anchor::fit_resolves(&model_pre, fit) {
        let moved = crate::obs_anchor::resolve_for_fit(&mut model_pre, fit).map_err(|e| {
            format!("resolving this model's start and observation anchors from [data]: {e}")
        })?;
        crate::obs_anchor::report(&crate::out::detached(), &moved, &model_pre);
    }
    if let Some(expected) = fit.compiled_digest {
        crate::camdl_store::require_stored_model(&model_pre, expected, "fit", model_path)?;
    }
    // Keep a copy of the unfiltered model so the startup diagnostic
    // can show what was declared vs what's active. Cheap clone — the
    // intervention list is small.
    let model_declared = model_pre.clone();

    // Toggleable interventions default off; events (always_active) stay on
    // unless explicitly disabled. If neither a scenario nor enable/disable is
    // set in fit.toml, interventions are cleared. The parameter resolver
    // below applies this.
    if fit.scenario.is_some()
        && (!fit.enable.is_empty() || !fit.disable.is_empty())
    {
        return Err("fit.toml: `scenario` is mutually exclusive \
            with `enable`/`disable`. Use one approach.".into());
    }

    // Resolve [fixed] up front (file load + inline overlay, or a scenario
    // lookup via `from_scenario`), producing the map the resolver takes as
    // `fit_toml_fixed`.
    let mut fixed_cfg = fit.fixed.clone();
    fixed_cfg.expand_from_scenario(&model_pre, &fit.estimate)?;
    let fixed_resolved: indexmap::IndexMap<String, f64> =
        fixed_cfg.resolve_with_model(&model_pre)?;

    // Seed starts before the resolver, so that a parameter with no model
    // value but an [estimate] entry carries a starting value past the
    // resolver's `UnsetRequired` check. The values are seeded into
    // `model_pre`; the resolver still merges every source.
    // `seed_estimate_starts` gives the order of fall-backs.
    let seeded = seed_estimate_starts(
        &mut model_pre, &fit.estimate, seed, &std::collections::HashSet::new());

    // A fit has no CLI-level --fixed: the [fixed] block becomes
    // `fit_toml_fixed` and the [estimate] keys become `fit_toml_estimate`.
    // The resolver applies the source order, the intervention filter,
    // bounds and finite-value checks.
    let fit_toml_estimate: indexmap::IndexSet<String> =
        fit.estimate.keys().cloned().collect();
    let no_external = crate::external_inputs::ExternalBindings::none();
    // A fit's window is the observation times, so a scenario's own
    // `simulate { to }` is refused here rather than dropped silently.
    // Honouring it would be wrong on this path: the ODE gradient config
    // reads `simulation.t_end`
    // (`sim/src/inference/ode_grad.rs`), so a shortened scenario horizon
    // would truncate integration before the last scored observation.
    crate::util::refuse_scenario_horizon(
        &model_pre, fit.scenario.as_deref(), "fit run",
        "a fit scores at the observation times, so its window comes from \
         the data, not the model horizon",
    )?;
    let resolved = crate::params_resolver::resolve_parameters(
        crate::params_resolver::ParameterInputs {
            model: &model_pre,
            scenario: fit.scenario.as_deref(),
            adhoc_enable: &fit.enable,
            adhoc_disable: &fit.disable,
            scenario_inline_name: None,
            scenario_inline_set: &[],
            scenario_inline_scale: &[],
            point_overrides: &[],
            fixed_cli: &[],
            fixed_files: &[],
            swept: &[],
            fit_toml_fixed: &fixed_resolved,
            fit_toml_estimate: &fit_toml_estimate,
            external: &no_external,
        },
    ).map_err(|e| e.to_string())?;
    let mut resolved = resolved;
    resolved.attribute_seeded_starts(&seeded);
    Ok(FitParameters { model_declared, model_ir_json, resolved })
}

impl FitRunConfig {
    /// Build from a problem. `algorithm` is the method that will run on it,
    /// for the checks that depend on it (a grid-only method refuses a period
    /// boundary off its grid) — `None` skips them, for callers that build a
    /// config with no method in hand.
    ///
    /// `cooling_target_iters` is IF2-specific; a non-IF2 method (PGAS,
    /// PMMH, pfilter) may pass `n_iterations`. The IF2 dispatch site reads
    /// it from `Algorithm::IF2.cooling_target_iters` (default
    /// `CoolingSchedule::POMP_TARGET_ITERS`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        fit: &super::config_v2::Problem,
        algorithm: Option<&super::config_v2::Algorithm>,
        steps: &super::steps::ResolvedSteps,
        n_chains: usize,
        n_particles: usize,
        n_iterations: usize,
        cooling: f64,
        cooling_target_iters: usize,
        seed: u64,
        random_starts: bool,
    ) -> Result<Self, String> {
        Self::build_with_reparams(
            fit,
            algorithm,
            steps,
            &[],
            sim::inference::parameter_plan::PlanCapabilities::LIKELIHOOD_ONLY,
            n_chains,
            n_particles,
            n_iterations,
            cooling,
            cooling_target_iters,
            seed,
            random_starts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with_reparams(
        fit: &super::config_v2::Problem,
        algorithm: Option<&super::config_v2::Algorithm>,
        steps: &super::steps::ResolvedSteps,
        reparameterizations: &[String],
        caps: sim::inference::parameter_plan::PlanCapabilities,
        n_chains: usize,
        n_particles: usize,
        n_iterations: usize,
        cooling: f64,
        cooling_target_iters: usize,
        seed: u64,
        random_starts: bool,
    ) -> Result<Self, String> {
        // The model and its parameter values, through the one seam
        // `fit run`'s sidecar also reads ([`resolve_fit_parameters`]). The
        // notices are reported there, once per fit segment, not here — `build`
        // runs once per cell, and a cell's resolution is the segment's.
        let FitParameters { model_declared, model_ir_json, resolved } =
            resolve_fit_parameters(fit, seed)?;
        let model = resolved.model.clone();

        let compiled = CompiledModel::new(model.clone())
            .map_err(|e| format!("compile error: {:?}", e))?
            .with_eval_settings(fit.config.eval_settings());
        let mut base_params = compiled.default_params.clone();

        // `base_params` is the base point every chain-starts rule is drawn
        // around (`chain_starts::draw_chain_starts`); a sourced rule such as
        // `from_mle` overwrites the estimated slots per chain, never this.
        // Every non-estimated slot is the resolver's value, untouched: the
        // resolver is the one writer of the values a fit runs at, and a
        // scenario that disagrees with [fixed] was refused before this
        // (`params_resolver::scenario_fixed_collision`).
        //
        // An estimated parameter's slot is its optimiser start, not a value
        // the fit runs at: `[estimate].start` when given.
        for (name, spec) in &fit.estimate {
            if let Some(start) = spec.start {
                if let Some(&idx) = compiled.param_index.get(name.as_str()) {
                    base_params[idx] = start;
                }
            }
        }
        // Build EstimatedParam specs
        let if2_params: Vec<EstimatedParam> = build_if2_params(
            &fit.estimate, &model, &compiled, &base_params, random_starts, seed,
        )?;

        // Load data — one or more observation streams (real-data only;
        // synthetic-data fits route through a generator before this path).
        // The one dt rule (`crate::dt_rule`): the model's declared step, else
        // the config's. `fit run` has already refused a written `[config] dt`
        // that disagrees; a reader of a stored fit gets the step it ran at.
        let dt = crate::dt_rule::resolved_dt(model.simulation.dt, fit.config.dt);
        let bindings = super::stream_bindings::StreamBindings::resolve(&model, fit.data_spec()?)?;
        let effective = bindings.training_by_source();
        if effective.is_empty() {
            return Err(
                "fit.toml [data] resolves to zero observation streams. Either \
                 set `[data] file = \"<path>\"` (one wide TSV) or fill \
                 [data.observations] (per-source paths).".into());
        }

        let time_opts = crate::caltime_load::TimeOpts {
            origin: model.origin.as_deref(),
            time_unit: &model.time_unit,
            dt,
            t_start: compiled.model.simulation.t_start,
            format: crate::caltime_load::TimeFormat::Auto,
        };

        // Resolve the bound observation streams (by source) and load each one's
        // per-observation values + aux, through the loader that pfilter
        // and profile also route through (multi-cadence: each stream keeps its
        // own times + cells; `bind` merges to the union below).
        let mut streams =
            resolve_and_load_obs_streams(&model, &compiled, effective, &time_opts)?;

        // Once the method is known: a method that steps only on its grid
        // refuses a period boundary off it, rather than scoring the row on a
        // different period. Every row is checked, held-out ones too.
        if let Some(algorithm) = algorithm {
            refuse_periods_off_the_grid(
                algorithm.method_kind(), &streams, compiled.model.simulation.t_start, dt)?;
        }

        // The declared holdout, applied. Training truncation happens at the
        // call site (here, and in `profile --fit`) and not inside
        // `resolve_and_load_obs_streams`, whose other callers (pfilter,
        // compare's holdout scoring) must see the full series.
        let (training_partition, partition_lines) = apply_holdout_declaration(
            &mut streams,
            fit.data.as_ref().and_then(|d| d.holdout_after.as_ref()),
            bindings.holdout_by_source(),
            &model,
            &time_opts,
        )?;

        // Canonical observations: the union axis the bound observation model
        // scores along, which is every stream's scoring boundaries plus every
        // declared period's opening boundary inside the run. This feeds the
        // filter's substep grid, `n_observations` and the single-stream output
        // labels, and the PGAS / ODE / NUTS drivers index the obs model by
        // position along it. So it is taken from `bind`, which builds the
        // axis, and not rebuilt from the rows' labels: a label list agrees
        // with the boundaries only when every period closes at its label
        // (`closing_at`), and under `day(time)` it is one entry short. The
        // per-stream scored values are in each `ObsStream.cells`; the
        // canonical's `value` is a placeholder (0.0) that nothing scores. The
        // drivers check the two agree (`MultiStreamObsModel::check_axis`).
        let observations: Vec<Observation> = {
            let specs = stream_specs_from_obs_streams(&streams);
            let (bound, _report) = sim::inference::BoundObs::bind(
                compiled.model.simulation.t_start, specs,
            ).map_err(|report| format!("observation data invalid:\n{}", report.render()))?;
            bound.times().iter().map(|&time| Observation { time, value: 0.0 }).collect()
        };

        if streams.len() > 1 {
            crate::out::detached().say(format_args!("  {} observation streams: {}",
                streams.len(),
                streams.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ")));
        }

        let ic_free = fit.likelihood_objective().skips_first_observation();

        let parameter_plan = if reparameterizations.is_empty() {
            ParameterPlan::scalar(&if2_params)
        } else {
            ParameterPlan::build(
                &if2_params,
                &model,
                reparameterizations,
                caps,
            )?
        };
        let active_names = parameter_plan.active_names();

        // Only an IF2 run perturbs, and only IF2 keeps the simplex groups
        // (jointly, on their log-ratio coordinate); another method's config
        // carries neither, and treats a group's members as independent
        // parameters (validation warns that it does).
        let (resolved_simplex_groups, if2_steps) =
            match (steps.if2_steps_names(&active_names), steps.simplex_sds()) {
                (Some(if2_steps), Some(sds)) => {
                    (resolve_simplex_groups(&fit.simplex_groups, &compiled.param_index, &sds)?, if2_steps?)
                }
                _ if matches!(algorithm, Some(super::config_v2::Algorithm::IF2 { .. })) => {
                    return Err("internal error: an IF2 run without its resolved steps".into());
                }
                _ => (Vec::new(), Vec::new()),
            };

        let config = IF2Config {
            n_particles,
            n_iterations,
            cooling: sim::inference::if2::CoolingSchedule {
                fraction: cooling,
                target_iters: cooling_target_iters,
            },
            simplex_groups: resolved_simplex_groups,
            steps: if2_steps,
            dt,
            t_start: compiled.model.simulation.t_start,
            skip_first_obs_from_loglik: ic_free,
            // A compute budget counted in particle-substeps, not wall-clock
            // time, so θ̂ is a function of the inputs alone and a
            // content-addressed fit gives the same result on any machine.
            max_substeps: sim::inference::degeneracy::ITER_BUDGET,
            // The method's binomial sampler, which its identity records. A
            // build with no method in hand runs no method's filter.
            binomial: algorithm.map_or(sim::rng::BinomialAlgorithm::Btpe, |m| m.binomial()),
        };
        // IC-free precondition (data): y₁ must actually be observed. ic_free
        // conditions the initial state on the first observation (it still
        // reweights/resamples at obs_idx 0, dropping only that term from the
        // accumulated loglik). If y₁ is missing — a hole (`NA`) in every stream
        // at the first observation index — there is nothing to condition on, so
        // ic_free would silently degenerate to *no* initial-state conditioning
        // (a weaker estimand than requested). Checked before the
        // initial_state precondition: a missing y₁ makes ic_free
        // impossible regardless of the parameter flags.
        if ic_free
            && !streams.is_empty()
            && streams.iter().all(|s| s.cells.first().is_some_and(|c| match c {
                Some(sim::inference::ObsCell::Scalar(_)) => false,
                Some(sim::inference::ObsCell::HeldOut(_)) | None => true,
            }))
        {
            return Err(
                "ic_free = true conditions the initial state on the first \
                 observation y₁, but y₁ is missing (`NA` / a hole) in every data \
                 stream — there is nothing to condition on. Provide the first \
                 observation, or disable ic_free.".into());
        }
        // IC-free precondition (config): the swarm must have some source of
        // per-particle variation at t=0, or the first reweight cannot
        // discriminate between particles and ic-free degenerates to silently
        // dropping y₁. There are exactly two sources, and either suffices:
        //
        //   * a declared `init { }` law — every filter draws x₀ per particle
        //     from that particle's own stream, so the draws differ;
        //   * a parameter `[method.perturbation]` declares `initial_state` — under IF2
        //     the t=0 perturbation moves each particle's θ and each particle
        //     then draws its own x₀ from that θ. This one is IF2-only:
        //     under `pfilter`/`pmmh` θ is global to the swarm. That asymmetry
        //     is already handled — `methods::validate_ic_free` admits those two
        //     algorithms only for a model that declares a law — so the
        //     disjunction here is not more permissive than it reads.
        //
        // Error at config build so the mistake surfaces before any PF time is
        // spent.
        if ic_free
            && !compiled.has_init_law
            && steps.initial_state_params().is_empty()
        {
            return Err(
                "ic_free = true requires per-particle variation at t=0, and \
                 this fit has none: the model's `init { }` computes every \
                 compartment from an expression, and no [method.perturbation] \
                 entry is declared initial_state. Without that variation the first \
                 observation cannot discriminate between particles and ic_free \
                 degenerates to dropping the first data point.\n\n\
                 Either declare the initial state as a law in the model:\
                 \n\n    init { I ~ poisson(rate = I0) }\n\n\
                 or, for an `if2` method, declare your initial-state parameter \
                 initial_state:\
                 \n\n    [method.perturbation]\n    \
                 I0 = { initial_state = true }".into());
        }

        let param_names: Vec<String> =
            model.parameters.iter().map(|p| p.name.clone()).collect();
        let unseeded_base_params: std::collections::HashSet<String> = resolved
            .params
            .iter()
            .filter(|p| matches!(p.source, crate::params_resolver::ValueSource::EstimatePlaceholder))
            .map(|p| p.name.clone())
            .collect();
        let step_points = super::steps::conversion_points(&fit.estimate, &model_declared)?;
        let config = FitRunConfig {
            compiled: Arc::new(compiled),
            model,
            model_declared,
            model_ir_json,
            base_params,
            unseeded_base_params,
            param_names,
            estimated_params: if2_params,
            parameter_plan,
            steps: steps.clone(),
            step_points,
            observations,
            streams,
            if2_config: config,
            n_chains,
            seed,
            ic_free,
            loglik_eval: super::config_v2::LoglikEvalConfig::default(),
            gate: super::config_v2::GateConfig::default(),
            training_partition,
            partition_lines,
        };
        // The one place bound observation data can be refused. Every later
        // `build_obs_model` (per chain, per filter call) binds the same
        // streams to the same model, so a config that binds here binds there.
        // The refusal returns to the caller, which abandons the method with
        // its record; the later builds have no error path to take.
        config.try_build_obs_model()?;
        Ok(config)
    }

    /// Build the inference process. The integrator `dt` is supplied per call to
    /// `step`/`density` (and per rung by the Richardson dt-convergence check,
    /// `fit::dt_check`, through the SMCConfig), so the process itself is
    /// dt-agnostic: each filter run builds its effect plan at its own dt
    /// (`ProcessModel::fire_clock`).
    pub fn build_process(&self) -> sim::inference::ChainBinomialProcess {
        sim::inference::ChainBinomialProcess::new(self.compiled.clone())
    }
    /// The observation model and the text of a non-fatal bind report (empty
    /// when it found nothing), or the refusal as the message the command
    /// prints.
    fn try_build_obs_model(&self) -> Result<(sim::inference::MultiStreamObsModel, String), String> {
        let specs = stream_specs_from_obs_streams(&self.streams);
        let (bound, report) = sim::inference::BoundObs::bind(
            self.compiled.model.simulation.t_start, specs,
        ).map_err(|report| format!("error: observation data invalid:\n{}", report.render()))?;

        let warning = if report.findings().is_empty() { String::new() } else { report.render() };
        sim::inference::MultiStreamObsModel::new(bound, self.compiled.clone())
            .map(|m| (m, warning))
            .map_err(|e| format!("error: observation model construction failed: {:?}", e))
    }
    /// The observation model of a built config. [`FitRunConfig::build`] has
    /// already bound these streams once, so the refusal is not reachable here.
    pub fn build_obs_model(&self) -> sim::inference::MultiStreamObsModel {
        let (model, warning) = self.try_build_obs_model().unwrap_or_else(|e| {
            unreachable!("a built FitRunConfig's observation data bind: {e}")
        });
        // A non-fatal bind report is printed: a zero denominator scores as
        // zero, and the user is told which rows and why.
        if !warning.is_empty() {
            crate::out::detached().say(format_args!("{warning}"));
        }
        model
    }
    pub fn smc_config(&self) -> sim::inference::traits::SMCConfig {
        sim::inference::traits::SMCConfig {
            n_particles: self.if2_config.n_particles,
            dt: self.if2_config.dt,
            t_start: self.compiled.model.simulation.t_start,
            skip_first_obs_from_loglik: self.ic_free,
            record_ancestry: false, path_recording: Default::default(),
            record_prequential: false,
            // Nothing downstream of this shared default reads `.predictions`:
            // `run_quick_pfilter_with_dt` below keeps only `.log_likelihood`,
            // and every other caller of `..config.smc_config()` is likewise a
            // likelihood-only or prequential-only evaluation.
            record_predictions: false,
            record_stream_means: false,
            // The particle-substep compute budget, as in the IF2Config
            // `build` makes.
            max_substeps: sim::inference::degeneracy::ITER_BUDGET,
            binomial: self.if2_config.binomial,
        }
    }
}


/// The `[[simplex_groups]]` entries as IF2 takes them
/// (`sim::inference::if2::SimplexGroup`): each member's index into the model's
/// parameter vector, and its SD on the group's log-ratio coordinate from
/// `sds`, one list per group with its members in declaration order (the
/// pomp `parameter_trans(barycentric = …)` and `rw.sd` reading). A member the
/// model does not have, or a list whose length is not the group's, is
/// refused.
pub(crate) fn resolve_simplex_groups(
    cli_groups: &[super::config_v2::SimplexGroup],
    param_index: &HashMap<String, usize>,
    sds: &[Vec<ZSd>],
) -> Result<Vec<sim::inference::if2::SimplexGroup>, String> {
    if sds.len() != cli_groups.len() || cli_groups.iter().zip(sds).any(|(g, s)| g.params.len() != s.len()) {
        return Err("internal error: the resolved simplex steps do not match the simplex groups".into());
    }
    cli_groups.iter().zip(sds).enumerate().map(|(group_idx, (group, sds))| {
        let indices = group.params.iter().map(|name| param_index.get(name).copied().ok_or_else(|| format!(
            "simplex_groups[{group_idx}]: member '{name}' has no model param index"))).collect::<Result<Vec<_>, String>>()?;
        Ok(sim::inference::if2::SimplexGroup { indices, sds: sds.clone() })
    }).collect()
}

/// Build EstimatedParam specs from v2 [estimate]. Uses the shared
/// build_if2_params_from_specs for core logic, then applies the fit-specific
/// start values and random starts.
fn build_if2_params(
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    model: &ir::Model,
    compiled: &CompiledModel,
    base_params: &[f64],
    random_starts: bool,
    seed: u64,
) -> Result<Vec<EstimatedParam>, String> {
    // Build ParamSpecs from v2 [estimate]
    let specs: Vec<ParamSpec> = estimate.iter().map(|(name, est)| {
        ParamSpec {
            name: name.clone(),
            // Passed through as-is: `None` means fit.toml gives no bounds,
            // and `build_if2_params_from_specs` resolves the box
            // (`resolve_search_box`).
            bounds: est.bounds,
        }
    }).collect();

    let mut params = build_if2_params_from_specs(model, compiled, base_params, &specs)?;

    // Sort by name for deterministic ordering. IndexMap preserves
    // insertion order, but to keep param order stable across configs
    // that list the same params in different orders (and so resume's
    // z-value mapping survives) we sort by name.
    params.sort_by(|a, b| a.name.cmp(&b.name));

    // Fit-specific: apply start values and random starts
    let mut rng = StatefulRng::new(seed ^ 0xdeadbeef_u64);
    for p in &mut params {
        if random_starts {
            let (lower, upper) = p.bounds();
            if lower.is_finite() && upper.is_finite() {
                p.initial = lower + rng.uniform() * (upper - lower);
            } else {
                p.initial *= 1.0 + 0.2 * (rng.uniform() - 0.5);
            }
        } else if let Some(est) = estimate.get(&p.name) {
            if let Some(start) = est.start {
                p.initial = start;
            }
        }
    }

    Ok(params)
}

/// Draw a method's chain starts for a built config: the one step every
/// runner takes, so the rule, the prior each parameter is drawn from
/// (fit-toml over model, through `resolve_prior` — the same precedence the
/// sampler scores against), and the transform-aware builders are wired once.
pub fn draw_chain_starts_for(
    config: &FitRunConfig,
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    starts: &super::chain_starts::ResolvedStarts,
    n_chains: usize,
    seed: u64,
) -> Result<super::chain_starts::DrawnStarts, String> {
    let mut resolved = super::chain_starts::build_resolved_view_for_init(
        &config.model, &config.base_params, &config.estimated_params,
    );
    for rp in &mut resolved.params {
        if config.unseeded_base_params.contains(&rp.name) {
            rp.source = crate::params_resolver::ValueSource::EstimatePlaceholder;
        }
    }
    let priors: Vec<(String, Prior)> = config
        .estimated_params
        .iter()
        .map(|s| (s.name.clone(), resolve_prior(&s.name, estimate, &config.model).0))
        .collect();
    let draw_specs = build_start_draw_specs(&config.estimated_params, estimate, &config.model)?;
    let ctx = super::chain_starts::StartContext {
        resolved: &resolved,
        base_specs: &config.estimated_params,
        draw_specs: &draw_specs,
        priors: &priors,
    };
    super::chain_starts::draw_chain_starts(&ctx, starts, n_chains, seed)
        .map_err(|e| format!("starts = {}: {}", starts.rule.spelled(), e))
}

/// Refuse every chain start exactly on a finite end of its domain, for the
/// methods that move in the transformed coordinate (IF2, PMMH, MH, PGAS and
/// its NUTS block); the optimisers and `pfilter` use the start as given and
/// do not call this. See [`starts_on_an_end`].
pub fn refuse_starts_on_an_end(
    config: &FitRunConfig,
    drawn: &super::chain_starts::DrawnStarts,
) -> Result<(), String> {
    match starts_on_an_end(&config.estimated_params, &drawn.starts) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// The refusal of starts exactly on a finite end of their domain, or `None`
/// when there are none.
///
/// A value on an end has no finite transformed coordinate (z = ±∞), so a
/// chain started there would begin far out in the map's tail. A start the
/// rule draws is redrawn off the ends before it gets here
/// ([`super::chain_starts::draw_chain_starts`]); what remains is a start
/// the user gave — the declared start, a `from_mle` / `from_params` point or
/// a posterior row. The message names each parameter, its bound, the chains
/// and an interior value to start from instead, and the methods that can
/// place an estimate on a bound.
pub fn starts_on_an_end(
    specs: &[EstimatedParam],
    starts: &[super::chain_starts::ChainStart],
) -> Option<String> {
    let mut lines = Vec::new();
    for spec in specs {
        let on_end: Vec<&super::chain_starts::ChainStart> = starts.iter()
            .filter(|c| c.values.get(&spec.name).is_some_and(|&v| spec.transform.on_an_end(v)))
            .collect();
        let Some(first) = on_end.first() else { continue };
        let v = first.values[&spec.name];
        let (lo, hi) = spec.bounds();
        let lower = lo.is_finite() && v <= lo;
        let (which, bound) = if lower { ("lower", lo) } else { ("upper", hi) };
        let chains: Vec<String> = on_end.iter().map(|c| ChainIndex(c.chain_id).to_string()).collect();
        lines.push(format!(
            "  `{}` starts on its {which} bound {bound} (chain {}, {}); start it inside, e.g. at {}",
            spec.name, chains.join(", "), start_origin(&first.source),
            interior_start(lo, hi, lower)));
    }
    if lines.is_empty() {
        return None;
    }
    Some(format!(
        "a start exactly on a bound has no finite transformed coordinate, which IF2 and the \
         samplers move in, so it is refused:\n{}\n  If the maximum on the bound is the point, \
         profile the parameter, or refit with nl-sbplx (ODE backend only), which can place an \
         estimate on a bound.",
        lines.join("\n")))
}

/// Where a refused start came from, in the user's terms.
fn start_origin(source: &super::chain_starts::InitSource) -> String {
    use super::chain_starts::InitSource;
    match source {
        InitSource::SeededBase | InitSource::UniformDraw { .. } =>
            "the declared start: `start` in [estimate], or the model's value".into(),
        InitSource::MlePoint { path } | InitSource::ParamsPoint { path } =>
            format!("from {}", path.display()),
        InitSource::PosteriorRow { row, path } | InitSource::TableRow { row, path } => {
            format!("row {row} of {}", path.display())
        }
        other => format!("drawn by `{}`", other.tag()),
    }
}

/// A start 1% of the way in from the refused end: 1% of the width for a box
/// finite at both ends, else 0.01·max(1, |bound|). Printed to five
/// significant figures, unless rounding would put it back on the bound.
fn interior_start(lo: f64, hi: f64, lower: bool) -> String {
    let (bound, sign) = if lower { (lo, 1.0) } else { (hi, -1.0) };
    let by = if lo.is_finite() && hi.is_finite() {
        0.01 * (hi - lo)
    } else {
        0.01 * bound.abs().max(1.0)
    };
    let v = bound + sign * by;
    let rounded: f64 = format!("{v:.4e}").parse().unwrap_or(v);
    let inside = if lower { rounded > lo } else { rounded < hi };
    format!("{}", if inside { rounded } else { v })
}

/// A fresh start for one chain under the resolved rule (attempt `attempt`
/// of a bounded retry, [`super::chain_starts::MAX_START_ATTEMPTS`] at most),
/// through the same context [`draw_chain_starts_for`] draws with. IF2's
/// pre-flight ([`preflight_spread_starts`]), PMMH and PGAS each retry
/// through it.
pub fn redraw_chain_start_for(
    config: &FitRunConfig,
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    starts: &super::chain_starts::ResolvedStarts,
    n_chains: usize,
    chain_id: usize,
    seed: u64,
    attempt: usize,
) -> Result<super::chain_starts::ChainStart, String> {
    let mut resolved = super::chain_starts::build_resolved_view_for_init(
        &config.model, &config.base_params, &config.estimated_params,
    );
    for rp in &mut resolved.params {
        if config.unseeded_base_params.contains(&rp.name) {
            rp.source = crate::params_resolver::ValueSource::EstimatePlaceholder;
        }
    }
    let priors: Vec<(String, Prior)> = config
        .estimated_params
        .iter()
        .map(|s| (s.name.clone(), resolve_prior(&s.name, estimate, &config.model).0))
        .collect();
    let draw_specs = build_start_draw_specs(&config.estimated_params, estimate, &config.model)?;
    let ctx = super::chain_starts::StartContext {
        resolved: &resolved,
        base_specs: &config.estimated_params,
        draw_specs: &draw_specs,
        priors: &priors,
    };
    super::chain_starts::redraw_chain_start(&ctx, starts, n_chains, chain_id, seed, attempt)
        .map_err(|e| format!("starts = {}: redraw for chain {}: {}", starts.rule.spelled(), ChainIndex(chain_id), e))
}

/// The ESS a refused particle filter reached, when its refusal carries one.
pub fn ess_at_refusal(e: &sim::error::SimError) -> Option<f64> {
    match e {
        sim::error::SimError::PFDegenerate {
            kind: sim::error::PFDegenerateKind::EssCollapsed { last_ess }, ..
        } => last_ess.last().copied(),
        _ => None,
    }
}

/// Score every chain's start with one filter pass before IF2 runs, and
/// redraw a start whose filter run degenerates (`SimError::PFDegenerate`).
/// Under a spread rule one draw can land where the filter degenerates and
/// another need not; up to [`MAX_START_ATTEMPTS`] independent draws are
/// tried, every rejected one is recorded with its ESS, and a chain is refused
/// only when all of them fail. A point rule has nothing to redraw and is
/// scored once, by the chain itself (`run_one_chain`). Runs the chains'
/// pre-flight in parallel. Any error other than a filter refusal aborts the
/// fit: a structural one (`SimError::is_structural`) is reported as
/// structural, and any other with the start it was raised at.
pub fn preflight_spread_starts(
    out: &crate::out::Out,
    config: &FitRunConfig,
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    starts: &super::chain_starts::ResolvedStarts,
    drawn: super::chain_starts::DrawnStarts,
    seed: u64,
) -> Result<super::chain_starts::DrawnStarts, String> {
    use super::chain_starts::{can_redraw, RejectedStart, MAX_START_ATTEMPTS};
    let n_chains = drawn.starts.len();
    if !can_redraw(&starts.rule, n_chains) {
        return Ok(drawn);
    }
    let n_particles = config.if2_config.n_particles;
    // One chain's pre-flight per worker at a time (`chain_fanout`).
    let outcomes: Vec<Result<(Option<super::chain_starts::ChainStart>, Vec<RejectedStart>, bool), String>> =
        super::chain_fanout::run_chains(n_chains, |chain_id| {
                let mut current = drawn.starts[chain_id].clone();
                let mut rejected = Vec::new();
                let mut attempt = 0usize;
                loop {
                    let params = current.to_param_vec(&config.estimated_params, &config.base_params);
                    let score_seed = crate::util::derive_chain_seed(seed ^ 0x5ca1_ab1e, chain_id)
                        .wrapping_add(attempt as u64);
                    match run_quick_pfilter_with_dt(config, &params, n_particles, None, score_seed) {
                        Ok(_) => {
                            let accepted = if attempt > 0 { Some(current) } else { None };
                            return Ok((accepted, rejected, false));
                        }
                        Err(e @ sim::error::SimError::PFDegenerate { .. }) => {
                            let reason = match &e {
                                // Not its `elapsed_s`: the reason lands in `chain_starts.tsv` and
                                // `diagnostics.json`, whose bytes are the result, not the execution.
                                sim::error::SimError::PFDegenerate { kind, obs_window, .. } =>
                                    format!("{:?} at obs_window={}", kind, obs_window),
                                _ => unreachable!(),
                            };
                            let ess = ess_at_refusal(&e);
                            rejected.push(RejectedStart {
                                chain_id, attempt,
                                values: current.values.clone(),
                                reason: reason.clone(), ess,
                            });
                            if attempt + 1 >= MAX_START_ATTEMPTS {
                                out.say(format_args!(
                                    "  chain {}: {} — none of {} starts drawn \
                                     under `starts = {}` could be scored by the filter (last: {}); \
                                     see chain_starts.tsv for every attempt",
                                    ChainIndex(chain_id), crate::out::paint::stderr().paint("✗ refused", Style::Err),
                                    MAX_START_ATTEMPTS, starts.rule.spelled(), reason));
                                return Ok((Some(current), rejected, true));
                            }
                            out.say(format_args!(
                                "  chain {}: start {} of {} refused by the filter ({}); drawing another",
                                ChainIndex(chain_id), attempt + 1, MAX_START_ATTEMPTS, reason));
                            attempt += 1;
                            current = redraw_chain_start_for(
                                config, estimate, starts, n_chains, chain_id, seed, attempt,
                            )?;
                        }
                        // The model or its configuration cannot run (`SimError::is_structural`).
                        Err(other) if other.is_structural() => {
                            return Err(format!(
                                "chain {} start pre-flight failed with structural error: {}",
                                ChainIndex(chain_id), other));
                        }
                        // Any other error was raised at this start's values.
                        Err(other) => {
                            let values: Vec<String> = config.estimated_params.iter()
                                .filter_map(|p| current.values.get(&p.name).map(|v| format!("{}={}", p.name, v)))
                                .collect();
                            return Err(format!(
                                "chain {} start pre-flight failed at its drawn start ({}): {}",
                                ChainIndex(chain_id), values.join(", "), other));
                        }
                    }
                }
            });
    let mut accepted = Vec::with_capacity(n_chains);
    let mut rejected = Vec::new();
    let mut refused = Vec::new();
    for (chain_id, o) in outcomes.into_iter().enumerate() {
        let (acc, rej, was_refused) = o?;
        accepted.push(acc);
        rejected.extend(rej);
        if was_refused {
            refused.push(chain_id);
        }
    }
    Ok(drawn.with_retry_outcome(accepted, rejected, refused))
}

/// Write `chain_starts.tsv` for a drawn set — the one sidecar writer every
/// multi-chain sampler calls. Best-effort: a failure is reported, never
/// fatal, since the file is an audit artifact and not an input.
pub fn record_chain_starts(
    out: &crate::out::Out,
    files: &dyn super::output::RunWriter,
    config: &FitRunConfig,
    drawn: &super::chain_starts::DrawnStarts,
) {
    let records = drawn.records(&config.estimated_params);
    if let Err(e) = super::chain_starts::write_chain_starts_tsv(
        files, &config.estimated_params, &drawn.rule, &records,
    ) {
        out.say(format_args!("warning: could not write chain_starts.tsv: {}", e));
    }
}

/// Map a raw particle-filter evaluation at one θ to what its caller does
/// with it. An error `SimError::is_structural` classes as stopping the run
/// (an error in the model or its configuration, a broken simulator
/// guarantee, the compute budget) is returned unchanged. Every other
/// failure, a per-θ excursion or a degenerate filter, is scored `-∞` with
/// `FilterStats::failed()`, so a Metropolis–Hastings step rejects the θ.
/// The `-∞` is the policy for a failed evaluation; it does not establish
/// that the likelihood at θ is zero.
///
/// `run_quick_pfilter`, the clean-evaluation replicates (`loglik_eval`)
/// and the dt-convergence check (`dt_check`) classify through this
/// function. Scoring a structural error as `-∞` instead would reject every
/// proposal one at a time and end in a degenerate posterior with exit
/// status 0.
pub fn ruled_out_or_surface(
    r: Result<(f64, super::loglik_eval::FilterStats), sim::error::SimError>,
) -> Result<(f64, super::loglik_eval::FilterStats), sim::error::SimError> {
    match r {
        Ok(v) => Ok(v),
        Err(e) if e.is_structural() => Err(e),
        Err(_) => Ok((f64::NEG_INFINITY, super::loglik_eval::FilterStats::failed())),
    }
}

/// Run a bootstrap particle filter at `params` and return its
/// log-likelihood estimate as `ruled_out_or_surface` classifies it:
/// `Ok(-∞)` for a failed evaluation the caller rejects, `Err` for a
/// structural error.
pub fn run_quick_pfilter(
    config: &FitRunConfig, params: &[f64], n_particles: usize, seed: u64,
) -> Result<f64, sim::error::SimError> {
    ruled_out_or_surface(run_quick_pfilter_full(config, params, n_particles, seed))
        .map(|(ll, _)| ll)
}

/// Variant of `run_quick_pfilter` that also returns filter-health
/// statistics (mean / min ESS, the observation step where ESS is
/// worst, and a count of −∞ log-likelihood increments), computed from the
/// filter result's `ess_trace` and `ll_increments`.
///
/// Returns the **raw** filter outcome: `Err` carries the underlying
/// `SimError` so the caller can distinguish structural from recoverable
/// (apply `ruled_out_or_surface` for the inference convention).
pub fn run_quick_pfilter_full(
    config: &FitRunConfig,
    params: &[f64],
    n_particles: usize,
    seed: u64,
) -> Result<(f64, super::loglik_eval::FilterStats), sim::error::SimError> {
    run_quick_pfilter_with_dt(config, params, n_particles, None, seed)
}

/// As `run_quick_pfilter_full` but lets the caller override the
/// integrator step `dt`. `dt_override = None` keeps the fit's
/// `if2_config.dt`. The Richardson dt-convergence check at θ̂
/// (`fit::dt_check`) uses it to evaluate `loglik(θ̂; dt)` on a halving
/// ladder without rebuilding the run config. Returns the **raw** filter
/// outcome (see `run_quick_pfilter_full`): the chain-start checks match on
/// the raw `Err` to tell a `PFDegenerate` (redraw the start, or skip the
/// chain) from any other error.
pub fn run_quick_pfilter_with_dt(
    config: &FitRunConfig,
    params: &[f64],
    n_particles: usize,
    dt_override: Option<f64>,
    seed: u64,
) -> Result<(f64, super::loglik_eval::FilterStats), sim::error::SimError> {
    let dt = dt_override.unwrap_or(config.if2_config.dt);
    // The process is dt-agnostic; the filter builds its effect plan at the
    // SMCConfig's dt, the override included.
    let process = config.build_process();
    let obs_model = config.build_obs_model();
    let smc_config = sim::inference::traits::SMCConfig {
        n_particles,
        dt,
        ..config.smc_config()
    };

    let result = sim::inference::bootstrap_filter(&process, &obs_model, params, &smc_config, seed)?;
    let stats = super::loglik_eval::FilterStats::from_pfilter_result(
        &result.ess_trace, &result.ll_increments);
    Ok((result.log_likelihood, stats))
}

/// Run a bootstrap particle filter at `params` and classify its outcome into
/// `ReplicateOutcome::{Ok, Collapsed, Failed}`:
/// - `Ok(result)` with finite log-likelihood → `ReplicateOutcome::Ok(ll)`
/// - `Ok(result)` with genuine zero observation weight → `ReplicateOutcome::Collapsed`
/// - `Ok(result)` with non-genuine `-inf`/`NaN` or non-structural `Err(_)` (such
///   as `PFDegenerate` heuristic abort or runtime error) → `ReplicateOutcome::Failed`
/// - Structural `Err(e)` propagates as `Err(e)`.
pub fn run_quick_pfilter_outcome_with_dt(
    config: &FitRunConfig,
    params: &[f64],
    n_particles: usize,
    dt_override: Option<f64>,
    seed: u64,
) -> Result<(numerics::ReplicateOutcome, super::loglik_eval::FilterStats), sim::error::SimError> {
    let dt = dt_override.unwrap_or(config.if2_config.dt);
    let process = config.build_process();
    let obs_model = config.build_obs_model();
    let smc_config = sim::inference::traits::SMCConfig {
        n_particles,
        dt,
        ..config.smc_config()
    };

    match sim::inference::bootstrap_filter(&process, &obs_model, params, &smc_config, seed) {
        Ok(result) => {
            let outcome = result.replicate_outcome();
            let stats = super::loglik_eval::FilterStats::from_pfilter_result(
                &result.ess_trace, &result.ll_increments);
            Ok((outcome, stats))
        }
        Err(e) if e.is_structural() => Err(e),
        Err(_) => Ok((numerics::ReplicateOutcome::Failed, super::loglik_eval::FilterStats::failed())),
    }
}

/// Which `EstimatedParam` set the preflight table should report, and whether
/// the chains start at different points.
///
/// The table shows where the chains actually start: the per-chain override
/// when there is one, and not `config.estimated_params`, which no chain runs
/// from in that case. Most users read this table, and nothing else, to
/// confirm a method begins where they asked, so a value that is merely
/// plausible is worse than none.
///
/// Reports chain 1. With more than one chain the table cannot show them all
/// without becoming unreadable, so it names which chain it is showing and
/// points at `chain_starts.tsv`, which carries the full per-chain truth.
///
/// Split out from the printing so it is testable without capturing stderr.
fn preflight_specs<'a>(
    base: &'a [EstimatedParam],
    per_chain: Option<&'a [Vec<EstimatedParam>]>,
) -> (&'a [EstimatedParam], bool) {
    let Some(chains) = per_chain.filter(|c| !c.is_empty()) else {
        // No per-chain override: every chain runs from `base`, which is then
        // exactly what the table should show.
        return (base, false);
    };
    let shown = &chains[0][..];
    // "Differ" means some chain starts somewhere else — compare against chain
    // 1 rather than against `base`, since `base` is not what any chain ran.
    let differ = chains[1..].iter().any(|c| {
        c.len() != shown.len()
            || c.iter().zip(shown).any(|(a, b)| a.initial != b.initial)
    });
    (shown, differ)
}

/// Format the transform and starting-position columns of one `print_preflight`
/// row, pushing `CompressedLogitPosition` when a non-simplex interval/log-interval
/// parameter starts at `|z| > 2`. Simplex group members move jointly in additive
/// log-ratio space (`SimplexGroup::perturb`), never through `spec.transform`'s
/// scalar interval map, so the interval compression warning does not apply to them.
fn preflight_transform_row(
    spec: &EstimatedParam,
    is_simplex: bool,
    collector: &DiagnosticCollector,
) -> (String, String) {
    let (lo, hi) = spec.bounds();
    if is_simplex {
        return (
            format!("{:13} [{}, {}]", "simplex", lo, hi),
            format!("start={:.4} (log-ratio)", spec.initial),
        );
    }
    // Each map's position is its own z (`to_transformed`). A start far
    // from an interval map's midpoint (|z| > 2) sits where the map is
    // compressed: a step in z moves θ little there.
    let z = spec.to_transformed(spec.initial);
    let tname = format!("{:13} [{}, {}]", spec.transform.tag(), lo, hi);
    let compressed = matches!(spec.transform,
        Transform::Interval { .. } | Transform::LogInterval { .. }) && z.abs() > 2.0;
    if compressed {
        collector.push(DiagnosticKind::CompressedLogitPosition {
            param: spec.name.clone(), z,
        });
    }
    let mark = if compressed {
        format!(" {}", crate::out::paint::stderr().paint("⚠ compressed", Style::Warn))
    } else {
        String::new()
    };
    (tname, format!("start={:.4} z={:.2}{}", spec.initial, z, mark))
}

/// Print preflight transform report to stderr, pushing diagnostics to collector.
///
/// `per_chain_params` is the per-chain start override the chains will actually
/// run from (`None` when every chain uses `config.estimated_params`). It is
/// reported in place of the config ([`preflight_specs`]).
pub fn print_preflight(
    out: &crate::out::Out,
    config: &FitRunConfig,
    per_chain_params: Option<&[Vec<EstimatedParam>]>,
    collector: &DiagnosticCollector,
) {
    let (specs, starts_differ) =
        preflight_specs(&config.estimated_params, per_chain_params);
    let rows = config.steps.launch_rows();
    let n_auto = rows.values()
        .filter(|(_, from, _)| *from == super::steps::StepFrom::Default)
        .count();

    if starts_differ {
        out.say(format_args!("\ntransforms {}:", crate::out::paint::stderr().paint(&format!(
            "(chain 1 of {}; chains start at different points — see chain_starts.tsv)",
            config.n_chains), Style::Dim)));
    } else {
        out.say("\ntransforms:");
    }
    for spec in specs.iter() {
        let is_simplex = config.if2_config.simplex_groups
            .iter()
            .any(|g| g.indices.contains(&spec.index));
        let (tname, pos) = preflight_transform_row(spec, is_simplex, collector);
        // The step in z, the same for every chain and particle, and the
        // natural-scale step it is at θ₀, the one start it is converted at
        // whichever chain is shown. A method with no step shows none.
        let Some(&(z_sd, from, at)) = rows.get(&spec.name) else {
            out.say(format_args!("  {:12} {}  {}", spec.name, tname, pos));
            continue;
        };
        let source = match from {
            super::steps::StepFrom::Default => crate::out::paint::stderr().paint("default", Style::Warn),
            super::steps::StepFrom::Written => "written".to_string(),
        };
        let t0 = if at == Some(PerturbAt::TimeZeroOnly) { "  t0 only" } else { "" };
        let natural = super::steps::natural_at_start(&spec.transform, z_sd,
            config.step_points.get(&spec.name).and_then(|(_, t)| *t));
        out.say(format_args!("  {:12} {}  {}  step(z)={:.3} {natural} ({}){t0}",
            spec.name, tname, pos, z_sd, source));

        if from == super::steps::StepFrom::Default {
            collector.push(DiagnosticKind::AutoRwSd {
                param: spec.name.clone(), rw_sd: z_sd,
            });
        }
    }

    if config.parameter_plan.has_joint_blocks() {
        out.say("\nactive variables (reparameterized):");
        for (name, &(z_sd, from, at)) in &rows {
            let source = match from {
                super::steps::StepFrom::Default => crate::out::paint::stderr().paint("default", Style::Warn),
                super::steps::StepFrom::Written => "written".to_string(),
            };
            let t0 = if at == Some(PerturbAt::TimeZeroOnly) { "  t0 only" } else { "" };
            out.say(format_args!("  {:28} step(z)={:.3} ({}){t0}", name, z_sd, source));
        }
    }
    if !config.steps.unused_entries().is_empty() {
        out.say(format_args!(
            "  unused perturbation scales (left unread under this selection): [{}]",
            config.steps.unused_entries().join(", ")
        ));
    }

    if n_auto > 0 {
        out.say(format_args!("\n  {}", crate::out::paint::stderr().paint(&format!(
            "⚠ {}/{} parameters use the default step. Check traces, and write a step in the method's table where it does not move.",
            n_auto, specs.len()), Style::Warn)));
    }

    // Cooling schedule preview: it calls the per-iteration multiplier the run
    // applies (`CoolingSchedule::multiplier_at_iter`), so the preview and the
    // run agree.
    let schedule = config.if2_config.cooling;
    let (frac, target_iters) = (schedule.fraction, schedule.target_iters);
    let iters = config.if2_config.n_iterations;
    // IF2 perturbs and cools once per assimilation event — a union index where
    // some stream holds a value — not once per stop of the union axis,
    // which also holds `NA` rows and declared period starts. Count them the
    // way the run does, from the same bind. A bind that fails here already
    // failed when `config.observations` was built, so it cannot be reached;
    // fall back to the stop count rather than panicking in a print.
    let n_obs = sim::inference::BoundObs::bind(
        config.compiled.model.simulation.t_start,
        stream_specs_from_obs_streams(&config.streams),
    )
    .map(|(bound, _)| bound.n_assimilation_events())
    .unwrap_or(config.observations.len());

    let rw_at = |iter: usize| schedule.multiplier_at_iter(n_obs, iter);

    out.say(format_args!(
        "\ncooling: cf50={:.2}, reached at iter {} (target), over a {}-iteration run × {} observed times",
        frac, target_iters, iters, n_obs
    ));
    out.say(format_args!("  iter {:3}: step at {:.1}%", 1, rw_at(1) * 100.0));
    out.say(format_args!("  iter {:3}: step at {:.1}% (cf50 reached)", target_iters, rw_at(target_iters) * 100.0));
    out.say(format_args!("  iter {:3}: step at {:.1}% (run end)", iters, rw_at(iters) * 100.0));

    // Warn if cooling exhausts well before the run ends
    let two_thirds = (iters * 2 / 3).max(1);
    let rw_at_two_thirds = rw_at(two_thirds);
    if rw_at_two_thirds < 0.01 {
        collector.push(DiagnosticKind::CoolingExhausted {
            exhausted_at_iter: two_thirds,
            total_iters: iters,
            rw_fraction_at_exhaustion: rw_at_two_thirds,
        });
    }
    out.say("");
}

/// The kind of an estimated parameter, or a refusal naming it.
///
/// The compiler always records a kind (`ast.ml` makes it mandatory), so only
/// hand-built IR, or IR written before the field existed, has none. Its
/// support is then unknown, and a guess (`[0, ∞)` or `(−∞, ∞)`) would choose
/// a search box and transform the model never declared, so the parameter is
/// refused.
pub fn estimated_kind(ir_param: &ir::parameter::Parameter) -> Result<ir::parameter::ParamKind, String> {
    ir_param.param_kind.ok_or_else(|| format!(
        "estimate.{name}: the model IR records no kind for `{name}` (rate, probability, \
         positive, count, duration, real or instant), so its support is unknown and no \
         search box or transform can be chosen for it. Recompile the model with the \
         current camdlc, which always records one.", name = ir_param.name))
}

/// The box a parameter has when no fit config bounds it: its declared or
/// kind range ([`resolved_bounds`]), else the support its kind implies —
/// `(−∞, ∞)` for `real` and `instant`, `[0, ∞)` for `rate`, `positive`,
/// `count` and `duration`.
///
/// `real` and `instant` take the whole line because nothing would enforce a
/// `[0, ∞)` box on them: an infinite end gives them the identity transform,
/// which clamps nothing, so a `[0, ∞)` box would be recorded but not kept.
/// The other kinds' `[0, ∞)` is kept by `Transform::LowerBounded`.
pub fn default_search_box(
    ir_param: &ir::parameter::Parameter,
    kind: ir::parameter::ParamKind,
) -> (f64, f64) {
    use ir::parameter::ParamKind::*;
    resolved_bounds(ir_param).unwrap_or(match kind {
        // Exhaustive over ParamKind (no `_`): a new kind must choose its box.
        Real | Instant => (f64::NEG_INFINITY, f64::INFINITY),
        Probability | Rate | Positive | Count | Duration => (0.0, f64::INFINITY),
    })
}

/// The transform for an estimated parameter: the map onto its effective
/// domain `(lower, upper)` — the search box [`resolve_search_box`] gives,
/// which lies within the support — chosen by which ends are finite
/// ([`Transform::for_domain`]):
///
/// | ends             | kind                                  | map            |
/// | ---------------- | ------------------------------------- | -------------- |
/// | (−∞, ∞)          | any                                   | `Identity`     |
/// | [lo, ∞)          | any                                   | `LowerBounded` |
/// | (−∞, hi]         | any                                   | `UpperBounded` |
/// | [lo > 0, hi]     | rate, positive, count, duration       | `LogInterval`  |
/// | [lo, hi] (other) | any                                   | `Interval`     |
///
/// No map clamps: every finite end is z = ±∞, so the parameter stays inside
/// its box under IF2 and the samplers, and no target has a wall.
pub fn derive_transform_with_bounds(
    kind: ir::parameter::ParamKind,
    (lower, upper): (f64, f64),
) -> Result<Transform, String> {
    use ir::parameter::ParamKind::*;
    // Exhaustive over ParamKind (no `_`): a new kind must say whether it is
    // a positive quantity, the one thing the selection reads from the kind.
    let positive_kind = match kind {
        Rate | Positive | Count | Duration => true,
        Probability | Real | Instant => false,
    };
    Transform::for_domain(lower, upper, positive_kind).map_err(|e| e.to_string())
}

/// The range a parameter's kind admits, with its printed form: `[0, 1]` for
/// `probability`, `[0, ∞)` for `rate`, `positive`, `count` and `duration`.
/// `None` for `real` and `instant`, whose kind admits the whole line.
pub fn kind_support(kind: ir::parameter::ParamKind) -> Option<((f64, f64), &'static str)> {
    use ir::parameter::ParamKind::*;
    match kind {
        // Exhaustive over ParamKind (no `_`): a new kind must state its support.
        Probability => Some(((0.0, 1.0), "[0, 1]")),
        Rate | Positive | Count | Duration => Some(((0.0, f64::INFINITY), "[0, ∞)")),
        Real | Instant => None,
    }
}

/// The search box a fit uses for one estimated parameter: the fit.toml
/// `[estimate].bounds` when given (refused if it loosens the model's declared
/// range), else the model's declared `in [lo, hi]`, else the kind's own
/// range ([`default_search_box`]: `[0, 1]` for `probability`,
/// `(−∞, ∞)` for `real` and `instant`, else `[0, ∞)`).
///
/// The one resolution [`build_if2_params_from_specs`] and the config-time
/// checks share, so a check never reasons about a different box than the
/// engine searches.
pub fn resolve_search_box(
    name: &str,
    fit_bounds: Option<(f64, f64)>,
    ir_param: &ir::parameter::Parameter,
) -> Result<(f64, f64), String> {
    // The match keys on the *declared* `ir_param.bounds()`, not
    // `resolved_bounds`: the loosen check is about the range a model
    // author wrote down ("widen the model bounds" is its remedy), so a
    // kind's implicit range must not silently constrain an explicit
    // fit.toml box. The kind's support bounds a fit.toml box only where the
    // model declares nothing, and is the box only where nothing is declared
    // anywhere. A parameter with no kind is refused first.
    let kind = estimated_kind(ir_param)?;
    match (fit_bounds, ir_param.bounds()) {
        (Some((flo, fhi)), Some((mlo, mhi))) => {
            if flo < mlo || fhi > mhi {
                return Err(format!(
                    "estimate.{}: fit.toml bounds [{}, {}] lie outside \
                     model bounds [{}, {}]. A fit can tighten bounds but \
                     not loosen them — model bounds may reflect physical \
                     constraints. Either widen the model bounds or \
                     tighten the fit bounds.",
                    name, flo, fhi, mlo, mhi));
            }
            Ok((flo, fhi))
        }
        // Nothing declared: the fit box may narrow the kind's support but not
        // leave it. A box past it is not kept by the kind's transform, and a
        // prior on that support is then read on another coordinate: a
        // log_normal `rate` boxed to [-1, 1] would get the scaled logit, whose
        // z the prior would read as ln θ, so the posterior would not be the
        // truncated prior's.
        (Some((flo, fhi)), None) => {
            if let Some(((slo, shi), shown)) = kind_support(kind) {
                if flo < slo || fhi > shi {
                    let kind = kind.as_str();
                    return Err(format!(
                        "estimate.{name}: fit.toml bounds [{flo}, {fhi}] lie outside the \
                         support of `{kind}`, {shown}. A fit can narrow a parameter's \
                         support but not leave it. Tighten the fit bounds, or, if {name} \
                         takes values outside {shown}, declare `in [lo, hi]` in the model."));
                }
            }
            Ok((flo, fhi))
        }
        (None, Some(b)) => Ok(b),
        // Nothing declared anywhere: the kind's own box
        // ([`default_search_box`]).
        (None, None) => Ok(default_search_box(ir_param, kind)),
    }
}

// ── Shared IF2 parameter construction ────────────────────────────────────────

/// What the caller wants to estimate for one parameter.
///
/// Each command (profile, fit, design) builds a Vec<ParamSpec> from its own
/// flags or config. The shared `build_if2_params_from_specs` turns
/// these into Vec<EstimatedParam> — the format the engines consume.
///
/// The caller decides what to estimate (the partition); the shared function
/// decides how (the box and the map onto it). The step is the method's
/// (`fit::steps`), not the parameter's.
pub struct ParamSpec {
    pub name: String,
    /// Caller-supplied bounds (typically fit.toml's `[estimate].bounds`).
    /// When `Some`, they replace the model-declared `ir_param.bounds` as the
    /// domain the parameter's transform maps onto, so IF2 and the start
    /// samplers stay within the user's tightening. They must lie within
    /// `ir_param.bounds` when those are present (a fit cannot loosen the
    /// model's bounds). `None` uses the model's box
    /// ([`resolve_search_box`]).
    pub bounds: Option<(f64, f64)>,
}

/// Whether IF2's estimate `v` of `spec` is near an end of its domain, and
/// which: within [`NEAR_BOUND_FRACTION`] of the width from either end of a
/// box finite at both ends. A domain with an infinite end has
/// no width and gets no report: telling a maximum at its bound from a small
/// interior one needs the likelihood near the bound, a separate design.
pub fn near_a_bound(spec: &EstimatedParam, v: f64) -> Option<(f64, &'static str)> {
    let (lo, hi) = spec.bounds();
    let span = hi - lo;
    if !(lo.is_finite() && hi.is_finite()) || span <= 0.0 {
        return None;
    }
    if (v - lo) / span < NEAR_BOUND_FRACTION { return Some((lo, "lower")); }
    if (hi - v) / span < NEAR_BOUND_FRACTION { return Some((hi, "upper")); }
    None
}

/// The best log-likelihood of the chains' starts, by one particle-filter pass
/// each at the clean-evaluation particle count (−∞ when the filter refuses
/// every start). Used only after every chain's final estimate scored −∞, to
/// tell a fit whose starts can be evaluated from one whose starts cannot.
///
/// `Err` carries the chain whose start the filter could not run at, and why.
/// [`run_quick_pfilter`] returns an error only when it is structural
/// (`SimError::is_structural`), so the start was not scored and the error says
/// nothing about the data; the caller reports it as itself.
fn best_start_loglik(
    config: &FitRunConfig, per_chain: Option<&[Vec<EstimatedParam>]>,
) -> Result<f64, (usize, sim::error::SimError)> {
    let starts: Vec<&[EstimatedParam]> = match per_chain {
        Some(pc) if !pc.is_empty() => pc.iter().map(|c| c.as_slice()).collect(),
        _ => vec![config.estimated_params.as_slice()],
    };
    let mut best = f64::NEG_INFINITY;
    for (k, specs) in starts.iter().enumerate() {
        let mut params = config.base_params.clone();
        for p in specs.iter() {
            params[p.index] = p.initial;
        }
        let ll = run_quick_pfilter(
            config, &params, config.loglik_eval.n_particles, config.seed ^ k as u64,
        ).map_err(|e| (k, e))?;
        best = best.max(ll);
    }
    Ok(best)
}

/// The fraction of a finite box's width from either end within which IF2's
/// estimate is reported as near the bound.
const NEAR_BOUND_FRACTION: f64 = 0.01;

/// One estimated parameter's IF2 step as `profile` takes it, from `--rw-sd`
/// or the `--fit` config's `[method.perturbation]`, converted to z. The same
/// for every chain and particle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WrittenStep {
    /// The step in z: IF2's perturbation SD before cooling (the IF2 schedule,
    /// `if2::CoolingSchedule`, leaves `fraction` of it after `target_iters`
    /// iterations). A natural-scale `--rw-sd` is converted to it once at the
    /// parameter's base value ([`Transform::step_from_natural`]); a
    /// `[method.perturbation]` SD is already in z;
    /// otherwise it is the map's [`Transform::default_if2_step`], or NaN for
    /// `Identity`, which IF2 refuses before it runs
    /// ([`refuse_degenerate_auto_rw_sd`]).
    pub z_sd: f64,
    /// Whether no step was written, so `z_sd` is the map's default.
    pub auto: bool,
    /// IF2's timing, from `initial_state`.
    pub at: PerturbAt,
}

/// A step as `profile` is given it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WrittenSd {
    /// None written: the map's default IF2 step.
    Default,
    /// `--rw-sd NAME=SD`: a natural-scale SD.
    Natural(f64),
    /// `[method.perturbation]`: an SD in z.
    Z(f64),
}

impl WrittenStep {
    /// The step of `p` from `sd`, perturbed at `at`.
    pub fn of(p: &EstimatedParam, sd: WrittenSd, at: PerturbAt) -> WrittenStep {
        let z_sd = match sd {
            WrittenSd::Default => p.transform.default_if2_step().unwrap_or(f64::NAN),
            WrittenSd::Natural(natural) => p.transform.step_from_natural(natural, p.initial),
            WrittenSd::Z(z) => z,
        };
        WrittenStep { z_sd, auto: sd == WrittenSd::Default, at }
    }
}

/// IF2's step for each of `params`, from its written step: a member of one of
/// `groups` is a [`If2Step::SimplexMember`], whose group carries its SD;
/// every other parameter is perturbed by its own `z_sd` at its `at`. A
/// `z_sd` that is not a step (NaN, infinite or ≤ 0) is refused.
pub fn if2_steps(
    params: &[EstimatedParam],
    steps: &[WrittenStep],
    groups: &[sim::inference::if2::SimplexGroup],
) -> Result<Vec<If2Step>, String> {
    params.iter().zip(steps).map(|(p, s)| {
        if groups.iter().any(|g| g.indices.contains(&p.index)) {
            return Ok(If2Step::SimplexMember);
        }
        let sd = ZSd::new(s.z_sd).map_err(|e| format!(
            "`{}`: its IF2 random-walk step in the transformed coordinate is {e}. Give a \
             positive `sd` in [method.perturbation].", p.name))?;
        Ok(If2Step::Single(sim::inference::if2::Perturbation { sd, at: s.at }))
    }).collect()
}

/// Build EstimatedParam specs from caller-provided ParamSpecs. Pure
/// mechanical work: look up indices, resolve the box, derive the map onto it.
pub fn build_if2_params_from_specs(
    model: &ir::Model,
    compiled: &CompiledModel,
    base_params: &[f64],
    specs: &[ParamSpec],
) -> Result<Vec<EstimatedParam>, String> {
    let mut params = Vec::with_capacity(specs.len());

    for spec in specs {
        let ir_param = model.parameters.iter()
            .find(|p| p.name == spec.name)
            .ok_or_else(|| format!("parameter '{}' not in model{}", spec.name,
                crate::util::constant_hints(model, [spec.name.as_str()])))?;
        let idx = *compiled.param_index.get(spec.name.as_str())
            .ok_or_else(|| format!("parameter '{}' not in compiled model", spec.name))?;

        // Resolve bounds: caller-supplied (fit.toml [estimate].bounds)
        // wins over model-declared ir_param.bounds, and a fit may not
        // loosen the model's range.
        let (lo, hi) = resolve_search_box(&spec.name, spec.bounds, ir_param)?;

        // The transform maps onto the resolved (lo, hi), so
        // `EstimatedParam::bounds()`, which the start samplers read, and the
        // domain IF2 keeps particles inside are the search box.
        let transform = derive_transform_with_bounds(estimated_kind(ir_param)?, (lo, hi))
            .map_err(|e| format!("estimate.{}: {e}", spec.name))?;

        params.push(EstimatedParam {
            name: spec.name.clone(),
            index: idx,
            initial: base_params[idx],
            transform,
        });
    }

    Ok(params)
}

/// Refuse a parameter with no step: no explicit `rw_sd` on the identity map,
/// an unbounded `real` or `instant`, which has no scale to take a default
/// step from. Every map with a finite end has a default step in z
/// ([`sim::inference::types::Transform::default_if2_step`]), so this is the
/// one case; the non-finite check is a backstop.
///
/// No scale is invented here; the user names one. `how` is the caller's
/// spelling of an explicit step.
pub fn refuse_degenerate_auto_rw_sd(
    params: &[EstimatedParam],
    steps: &[WrittenStep],
    how: &str,
) -> Result<(), String> {
    for (p, s) in params.iter().zip(steps).filter(|(_, s)| s.auto) {
        let (lo, hi) = p.bounds();
        let name = &p.name;
        if !s.z_sd.is_finite() || s.z_sd <= 0.0 {
            return Err(format!(
                "`{name}` has search box [{lo}, {hi}], unbounded at both ends, so it has no \
                 scale to take a default random-walk step (rw_sd) from. Give an explicit \
                 rw_sd ({how}), or bounds (`in [lo, hi]` in the model, or \
                 `bounds = [lo, hi]` in [estimate])."));
        }
    }
    Ok(())
}

/// Load one leaf's observation rows from TSV.
///
/// The rows are [`observed_rows`]'s: each with what it measures, its value (a
/// hole, `None`, for the missing-value token `NA`, whose time stays in the
/// grid so the incidence accumulator still resets at its index) and its
/// auxiliary values. The run-dependent filtering is applied here: a hole whose
/// period opens before the run is dropped. Nothing here judges a row against
/// the integration step: whether a method can place a period's boundaries off
/// its grid is the method's to say, once it is known
/// ([`refuse_periods_off_the_grid`]). [`observation_columns`] gives the dense
/// placeholder view the diagnostics and time-axis callers read, and
/// [`crate::pfilter::stream_times_of_rows`] the stream's periods.
///
/// [`observed_rows`]: super::observed_rows::observed_rows
pub(crate) fn load_observations(
    path: &str,
    obs_model: &ir::observation::ObservationModel,
    siblings: &[&ir::observation::ObservationModel],
    opts: &crate::caltime_load::TimeOpts,
) -> Result<Vec<super::observed_rows::ObservedRow>, String> {
    let mut rows = super::observed_rows::observed_rows(path, obs_model, siblings, opts)?;
    // A hole whose declared period opens before the run carries nothing the
    // run could have said anything about — no value to score, and a reset at
    // a time the run never reaches — so it is dropped rather than refused.
    // The shape arises naturally: a wide synthetic file carries an
    // `NA` for an incidence stream at the run's start, where its instant
    // siblings have a row. A row with a value there stays, for
    // `stream_times_of_rows` to refuse: that is data the run cannot score.
    // Only a uniform form is judged here; a row with a per-row window is
    // judged with the stream's other periods.
    if let (Some(covers), true) = (&obs_model.covers, opts.t_start.is_finite()) {
        if !matches!(covers, ir::observation::Covers::WindowColumns) {
            rows.retain(|r| {
                let assimilated = match r.cell {
                    Some(sim::inference::ObsCell::Scalar(_)) => true,
                    Some(sim::inference::ObsCell::HeldOut(_)) | None => false,
                };
                assimilated || r.measures.start() >= opts.t_start - 1e-9
            });
        }
    }
    Ok(rows)
}

/// The columns an [`ObsStream`] holds, from [`load_observations`]'s rows: a
/// dense placeholder view of `Observation`s at each row's label (a hole shows
/// as value 0) for the diagnostics and time-axis callers, which do not read a
/// hole's value; the cells the observation model scores (`None` a hole, which
/// it skips); and the auxiliary values. The placeholder view is never
/// scored.
pub(crate) fn observation_columns(
    rows: &[super::observed_rows::ObservedRow],
) -> (Vec<Observation>, Vec<Option<sim::inference::ObsCell>>, Vec<Vec<(String, f64)>>) {
    let observations = rows.iter()
        .map(|r| Observation {
            time: r.label,
            value: match r.cell {
                Some(sim::inference::ObsCell::Scalar(v)) => v,
                // A placeholder view, never scored: a held-out value shows as
                // the hole it is to the filter.
                Some(sim::inference::ObsCell::HeldOut(_)) | None => 0.0,
            },
        })
        .collect();
    let (cells, aux) = rows.iter().map(|r| (r.cell, r.aux.clone())).unzip();
    (observations, cells, aux)
}

/// Convert a resolved data-binding list (`resolve_data_specs` for the CLI
/// `--data NAME=PATH` form, or `load_data_observations_from_fit_toml` for the
/// fit-toml `[data.observations]` form) into the by-source `effective` map that
/// [`resolve_and_load_obs_streams`] consumes.
///
/// Each binding key is resolved to a stream `source`: a key equal to a stream's
/// `source` (the fit-toml family-root / `[data.observations]` form) is used
/// directly; a key equal to a leaf name (the CLI form, where `resolve_data_specs`
/// has already expanded a family root to its leaf names) resolves to that leaf's
/// source. Because a stratified family's leaves share one source, several leaf
/// bindings to the same file dedup to one `(source → path)` entry, so the loader
/// binds every leaf of the source from that one long-form file.
///
/// Errors:
/// - a key matching neither a source nor a leaf name (a typo, not a silent
///   no-op);
/// - the same source bound to two different files (the loader reads one file per
///   source — a stratified family shares one long-form file; split files across
///   one source cannot be honoured).
pub(crate) fn data_bindings_to_effective(
    model: &ir::Model,
    bindings: &[(String, std::path::PathBuf)],
) -> Result<indexmap::IndexMap<String, String>, String> {
    let mut effective: indexmap::IndexMap<String, String> = indexmap::IndexMap::new();
    for (key, path) in bindings {
        let path_str = path.to_string_lossy().into_owned();
        // Match by source first, then by leaf name. Both realistic forms (a
        // source family root, a CLI-expanded leaf name) resolve to the same
        // source whichever is tried first.
        let source = model.observations.iter()
            .find(|o| &o.source == key)
            .or_else(|| model.observations.iter().find(|o| &o.name == key))
            .map(|o| o.source.clone());
        let source = match source {
            Some(s) => s,
            None => {
                let mut avail: Vec<&str> = model.observations.iter()
                    .map(|o| o.source.as_str()).collect();
                avail.sort_unstable();
                avail.dedup();
                return Err(format!(
                    "data binding '{}' matches no observation stream (by source \
                     or name). Available sources: {}", key, avail.join(", ")));
            }
        };
        if let Some(existing) = effective.get(&source) {
            if existing != &path_str {
                return Err(format!(
                    "observation source '{}' is bound to two different files \
                     ('{}' and '{}'). A stratified family shares one long-form \
                     file; split files across one source are not supported.",
                    source, existing, path_str));
            }
        }
        effective.insert(source, path_str);
    }
    Ok(effective)
}

/// Resolve the data-bound observation streams (by source) and load each one's
/// per-observation values + aux, returning one [`ObsStream`] per bound leaf.
///
/// `effective` maps observation source → data-file path — the `[data]`
/// resolution the caller has already done
/// ([`super::stream_bindings::StreamBindings::training_by_source`] for a fit
/// config, or `data_bindings_to_effective` for the CLI `--data` form). This function:
///
/// - filters `model.observations` to the blocks whose `source` is bound (sorted
///   by name for deterministic ordering — two fits with the same observations
///   but different toml ordering hash identically downstream),
/// - hard-errors on a bound source that names no real stream (a typo, not a
///   silent no-op),
/// - for each bound leaf, dispatches [`load_observations`] (long-form vs wide,
///   holes + aux), resolves its projection, and runs the per-stream
///   origin / first-window guards.
///
/// `fit run`, `pfilter`, `profile` and `fit predict` all load their streams
/// through this function, so the resolve, slice and aux behaviour is the same
/// in each. The holdout declaration is not applied here: it is fit-specific
/// and applied by the callers that fit ([`apply_holdout_declaration`]).
pub(crate) fn resolve_and_load_obs_streams(
    model: &ir::Model,
    compiled: &CompiledModel,
    effective: &indexmap::IndexMap<String, String>,
    time_opts: &crate::caltime_load::TimeOpts,
) -> Result<Vec<ObsStream>, String> {
    let mut obs_blocks: Vec<&ir::observation::ObservationModel> =
        model.observations.iter()
            .filter(|o| effective.contains_key(&o.source))
            .collect();
    obs_blocks.sort_by(|a, b| a.name.cmp(&b.name));

    super::stream_bindings::check_bound_sources(model, "[data.observations] / --data", effective)?;
    if obs_blocks.is_empty() {
        return Err(
            "no observation stream is bound to a data file — check that \
             [data.observations] / --data names match the model's stream \
             sources.".into());
    }

    let mut streams = Vec::new();
    for obs_model in &obs_blocks {
        let stream_name = obs_model.name.clone();
        let data_path = effective.get(&obs_model.source)
            .expect("filtered to bound sources above");
        let siblings: Vec<&ir::observation::ObservationModel> = model.observations.iter()
            .filter(|o| o.source == obs_model.source)
            .collect();
        let rows = load_observations(data_path, obs_model, &siblings, time_opts)?;
        let obs_model: ir::observation::ObservationModel = (*obs_model).clone();
        let projection = sim::inference::multi_stream_obs::StreamProjection::from_ir(
            &obs_model.projection, compiled, &stream_name,
        )?;

        // Reject an observation strictly before the model origin. The
        // integrator never propagates a particle to a time it has already
        // passed, so the window yields zero substeps yet the obs is still
        // scored — a silent wrong answer. Hard error at load.
        // The decision reads what each row measures: an instant here, and a
        // period's start in `stream_times_of_rows`, which refuses a period
        // opening before the run in those terms. A row AT the origin is a
        // reading of the initial state.
        {
            let instants: Vec<f64> = rows.iter()
                .filter_map(|r| match r.measures {
                    super::observed_rows::Measures::Instant(t) => Some(t),
                    super::observed_rows::Measures::Period(_) => None,
                })
                .collect();
            crate::util::check_obs_before_origin(
                &stream_name,
                compiled.model.simulation.t_start,
                &instants,
                super::observed_rows::rows_were_dated(&rows),
                time_opts,
            )?;
        }

        let times =
            crate::pfilter::stream_times_of_rows(&obs_model, &rows, data_path, time_opts)?;
        let (obs, cells, aux) = observation_columns(&rows);
        streams.push(ObsStream {
            name: stream_name,
            projection,
            obs_model_ir: obs_model,
            data: obs,
            cells,
            aux,
            times,
            rows,
        });
    }
    Ok(streams)
}

/// Refuse a run whose method steps only on the grid `t_start + k·dt`
/// ([`PeriodBoundaries::OnGrid`], PGAS) when any row's period starts or ends
/// off that grid, or any instant read lies off it — holes included, since a
/// hole's period still resets its stream's running total. The first such row
/// is named with the two grid times either side of its boundary. A method
/// that steps exactly to any boundary is not checked: its schedule lands on
/// every one (`docs/camdl-run-spec.md` §6.5).
///
/// [`PeriodBoundaries::OnGrid`]: crate::fit::methods::PeriodBoundaries::OnGrid
pub(crate) fn refuse_periods_off_the_grid(
    algorithm: crate::run_meta::FitAlgorithm,
    streams: &[ObsStream],
    t_start: f64,
    dt: f64,
) -> Result<(), String> {
    use crate::fit::methods::{off_grid_neighbours, period_boundaries, PeriodBoundaries};
    if period_boundaries(algorithm) != PeriodBoundaries::OnGrid {
        return Ok(());
    }
    for s in streams {
        for (i, row) in s.rows.iter().enumerate() {
            // The row is named by its time cell as the file wrote it.
            let label = row.temporal.last().map(ToString::to_string).unwrap_or_default();
            let (what, boundaries) = match &s.times {
                sim::inference::StreamTimes::Intervals(ps) => {
                    let p = ps[i];
                    (format!("covers [{}, {})", p.start(), p.stop()),
                     vec![("start", p.start()), ("end", p.stop())])
                }
                sim::inference::StreamTimes::Instants(ts) =>
                    (format!("is read at {}", ts[i]), vec![("time", ts[i])]),
            };
            for (name, t) in boundaries {
                if let Some((below, above)) = off_grid_neighbours(t, t_start, dt) {
                    return Err(format!(
                        "{algorithm} steps only on its grid t_start + k·dt (t_start = {t_start}, \
                         dt = {dt}), and stream `{stream}` row {row} (time = {label}) {what}: \
                         its {name}, {t}, lies between grid times {below} and {above}, so it \
                         would score the row on a different period.\n  \
                         Choose a dt for which every period's start and end is t_start plus a \
                         whole number of steps, or fit with if2 or pmmh, which step exactly to \
                         any period boundary.",
                        stream = s.name, row = i + 1,
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Map loaded [`ObsStream`]s to the [`StreamSpec`]s that
/// [`sim::inference::BoundObs::bind`] consumes. `fit run`'s
/// `build_obs_model`, `pfilter`, `profile` and the forecast and predict
/// paths all build their specs here.
///
/// Each stream is given its own schedule (`s.times`), not the union; `bind`
/// merges the streams onto the union axis and records each stream's
/// `at_union` membership. `s.cells` holds this stream's own cells, one per
/// row.
pub(crate) fn stream_specs_from_obs_streams(
    streams: &[ObsStream],
) -> Vec<sim::inference::multi_stream_obs::StreamSpec> {
    streams.iter()
        .map(|s| sim::inference::multi_stream_obs::StreamSpec {
            // What this stream's rows cover, as the loader built it from the
            // model's declaration. Deriving periods from the spacing of
            // `s.data`'s times would guess at what the declaration states.
            times: s.times.clone(),
            projection: s.projection.clone(),
            ir_model: s.obs_model_ir.clone(),
            // The per-row cells the likelihood scores (holes = `None`). A hole
            // contributes no likelihood term but its obs time stays in the grid,
            // so the per-obs-index incidence reset still fires at it.
            observations: s.cells.clone(),
            aux: s.aux.clone(),
        })
        .collect()
}

/// Decide the fit's training partition from its holdout declaration, apply it
/// to the loaded training streams, and say what it decided
/// (`docs/engineering/forecasting.md` §3.3).
///
/// - `holdout_after = τ` (bare model time, a date, or `first_obs`/`last_obs`
///   ± N unit through the shared time grammar, [`parse_time_spec`]; the anchors resolve over the
///   full files, [`resolve_holdout_cutoff`]): a row trains if the end of what
///   it measures is at or before τ. Every stream must keep a training row and
///   some row must be held out; both are hard errors otherwise.
/// - `[data.holdout]` files: every row of the training files trains, and
///   every row of each holdout file must end strictly after the training
///   extent, the latest end among the training rows of every bound stream
///   ([`check_holdout_files`]); otherwise the fit is refused.
/// - Neither: every row trains.
///
/// Each stream keeps its training prefix. Returns the partition and the
/// startup lines that describe it ([`partition_lines`]), which the caller
/// says once. Called by the commands that fit a
/// config's training data (`FitRunConfig::build`, `profile --fit` on its
/// bound data) — never from the shared loading seam, which `pfilter` and
/// compare's holdout scoring also use and which must see the full series.
pub(crate) fn apply_holdout_declaration(
    streams: &mut [ObsStream],
    holdout_after: Option<&super::config_v2::TimeSpecToml>,
    holdout_files: &indexmap::IndexMap<String, String>,
    model: &ir::Model,
    time_opts: &crate::caltime_load::TimeOpts,
) -> Result<(TrainingPartition, PartitionLines), String> {
    use super::training_partition::WholeFiles;
    let rows: BTreeMap<String, Vec<ObservedRow>> =
        streams.iter().map(|s| (s.name.clone(), s.rows.clone())).collect();
    let mut held_out_file_rows = 0usize;
    let partition = match holdout_after {
        Some(spec) => cutoff_partition(spec, &rows, model)?,
        None if !holdout_files.is_empty() => {
            let p = whole_partition(&rows, WholeFiles::SeparateHoldoutFiles)?;
            let obs: Vec<&ir::observation::ObservationModel> =
                streams.iter().map(|s| &s.obs_model_ir).collect();
            held_out_file_rows =
                check_holdout_files(&p, &rows, &obs, holdout_files, model, time_opts)?;
            p
        }
        None => whole_partition(&rows, WholeFiles::NoHoldout)?,
    };
    let lines = partition_lines(&partition, &rows, held_out_file_rows, time_opts);
    for s in streams.iter_mut() {
        s.truncate_rows(partition.rows(&s.name));
    }
    Ok((partition, lines))
}

/// The partition `holdout_after = spec` makes of `rows`: the cutoff resolved
/// by [`resolve_holdout_cutoff`], each stream's rows ending at or before it.
/// The one place a `holdout_after` declaration becomes training rows: `fit
/// run`, `profile --fit` and the model's observation anchors all cut through
/// it.
pub(crate) fn cutoff_partition(
    spec: &super::config_v2::TimeSpecToml,
    rows: &BTreeMap<String, Vec<ObservedRow>>,
    model: &ir::Model,
) -> Result<TrainingPartition, String> {
    let at = resolve_holdout_cutoff(spec, rows, model)?;
    TrainingPartition::from_cutoff(rows, at)
        .map_err(|e| partition_error(e, Some((&spec.raw(), at))))
}

/// The partition in which every row of `rows` trains (no holdout, or
/// `[data.holdout]` files), with its refusal worded for the user.
pub(crate) fn whole_partition(
    rows: &BTreeMap<String, Vec<ObservedRow>>,
    files: super::training_partition::WholeFiles,
) -> Result<TrainingPartition, String> {
    TrainingPartition::whole(rows, files).map_err(|e| partition_error(e, None))
}

/// The refusal for a partition that cannot be built; `cutoff` is the
/// `holdout_after` value as written and the time it resolved to.
pub(crate) fn partition_error(e: PartitionError, cutoff: Option<(&str, f64)>) -> String {
    let declared = |raw: &str, at: f64| format!("holdout_after = \"{raw}\" resolves to t = {at}");
    match (e, cutoff) {
        (PartitionError::NoTrainingRows { stream }, Some((raw, at))) => format!(
            "{}, but no row of stream '{stream}' with an observed value ends at or before \
             it — no training data would remain for that stream. A row trains when the end \
             of what it measures is at or before the cutoff, and every bound stream must keep \
             a training row that is not NA.",
            declared(raw, at)),
        (PartitionError::NothingHeldOut, Some((raw, at))) => format!(
            "{}, at or after the end of every observation row with a value — nothing would \
             be withheld and the declaration would be inert. Some row that is not NA must \
             end after the cutoff.",
            declared(raw, at)),
        (PartitionError::NotAPrefix { stream, position }, _) => format!(
            "internal error: the training rows of stream '{stream}' are not a prefix \
             (row {position} trains after a row that does not)."),
        (PartitionError::NoRows, _) => "the bound observation streams contain no rows, \
             so there is nothing to train on.".to_string(),
        (PartitionError::Digest(e), _) => e,
        (PartitionError::NoTrainingRows { stream }, None) => format!(
            "internal error: stream '{stream}' has no training row without a cutoff"),
        (PartitionError::NothingHeldOut, None) =>
            "internal error: nothing held out without a cutoff".to_string(),
    }
}

/// Check the `[data.holdout]` files against the training rows: each holdout
/// file is loaded (same loader, same checks) and every row of it must end
/// strictly after the training extent, the latest end among the training rows
/// of *every* bound stream, whether or not it has a holdout file — otherwise
/// a stream with no holdout file that trained past another stream's held-out
/// rows would have those rows scored as held out. Only a held-out tail is
/// accepted. Returns the number of held-out rows the files hold.
pub(crate) fn check_holdout_files(
    partition: &TrainingPartition,
    rows: &BTreeMap<String, Vec<ObservedRow>>,
    streams: &[&ir::observation::ObservationModel],
    holdout_files: &indexmap::IndexMap<String, String>,
    model: &ir::Model,
    time_opts: &crate::caltime_load::TimeOpts,
) -> Result<usize, String> {
    let extent = partition.extent();
    let sources: Vec<&str> = streams.iter().map(|s| s.source.as_str()).collect();
    let mut n_holdout = 0usize;
    for (source, path) in holdout_files {
        let Some(obs) = streams.iter().find(|s| s.source == *source) else {
            return Err(format!(
                "[data.holdout] names stream '{source}', which is not a \
                 bound observation stream (bound: {}).",
                sources.join(", ")));
        };
        let siblings: Vec<&ir::observation::ObservationModel> =
            model.observations.iter().filter(|o| o.source == *source).collect();
        let hold_rows = load_observations(path, obs, &siblings, time_opts)?;
        let first_hold = hold_rows.iter()
            .map(|r| r.measures.end()).fold(f64::INFINITY, f64::min);
        if first_hold <= extent + TIME_TIE_EPS {
            // The streams whose training reaches the first held-out row.
            let mut late: Vec<String> = Vec::new();
            for s in streams {
                let last = rows.get(&s.name)
                    .and_then(|r| r[..partition.rows(&s.name)].last())
                    .map_or(f64::NEG_INFINITY, |r| r.measures.end());
                let entry = format!("'{}' (training runs to t = {last})", s.source);
                if last + TIME_TIE_EPS >= first_hold && !late.contains(&entry) {
                    late.push(entry);
                }
            }
            return Err(format!(
                "[data.holdout] for stream '{source}': its held-out rows \
                 end from t = {first_hold}, but the training data of \
                 stream {} reaches that time. Every held-out row must end \
                 strictly after the latest training row of every bound \
                 stream (here t = {extent}); otherwise the fit trains \
                 on observations that `camdl compare` would score as held \
                 out.\n  Either give every stream a [data.holdout] file \
                 whose rows end after all training data, or declare one \
                 cutoff for all streams with `holdout_after`. v1 supports \
                 tail-only holdouts (decision 6 of the 2026-08-29 \
                 proposal); an interior/interleaved holdout is the \
                 h-block follow-up (§3.9.2).",
                late.join(", ")));
        }
        n_holdout += hold_rows.len();
    }
    Ok(n_holdout)
}

/// The `holdout_after` cutoff: the model time `spec` names, with the anchors
/// `first_obs` and `last_obs` resolved over `rows`, the full files: the
/// earliest start and the latest end of an observed row across every bound
/// stream, rows whose value is `NA` counting toward neither. Whether the
/// cutoff leaves a training row in every stream and some row held out is the
/// partition's check ([`TrainingPartition::from_cutoff`]).
pub(crate) fn resolve_holdout_cutoff(
    spec: &super::config_v2::TimeSpecToml,
    rows: &BTreeMap<String, Vec<ObservedRow>>,
    model: &ir::Model,
) -> Result<f64, String> {
    let raw = spec.raw();
    match parse_time_spec("holdout_after", &raw, model.origin.as_deref(), &model.time_unit)? {
        TimeSpec::Absolute(v) => Ok(v),
        TimeSpec::Anchored(a) => {
            let (first_obs, last_obs) = observed_window(rows.values().flatten())
                .ok_or_else(|| format!(
                    "holdout_after = \"{raw}\" is anchored to the observed data, but no \
                     bound row carries an observed value."))?;
            Ok(a.resolve(match a.anchor {
                ObsAnchor::First => first_obs,
                ObsAnchor::Last => last_obs,
            }))
        }
    }
}

/// The startup lines saying which rows trained: the count and the extent,
/// what was withheld, the first held-out row of each stream as the file
/// writes it (a date cutoff on a `day(time)` stream holds out that day's row,
/// which the key's name alone could hide), and a note naming any stream whose
/// last observation is more than one of its own periods before `last_obs`.
/// `held_out_file_rows` is the number of `[data.holdout]` rows, for that rule.
pub(crate) fn partition_lines(
    partition: &TrainingPartition,
    rows: &BTreeMap<String, Vec<ObservedRow>>,
    held_out_file_rows: usize,
    time_opts: &crate::caltime_load::TimeOpts,
) -> PartitionLines {
    let mut lines = Vec::new();
    let h = crate::out::paint::stderr().paint("holdout:", Style::Info);
    let trained: usize = partition.streams().iter().map(|p| p.rows).sum();
    let total: usize = rows.values().map(Vec::len).sum();
    let dated = rows.values().flatten()
        .any(|r| r.temporal.iter().any(|c| matches!(c, TemporalCell::Date(_))));
    let q = |t: f64| match dated {
        true => crate::caltime_load::quote_time(t, true, time_opts),
        false => format!("t = {t}"),
    };
    match partition.rule() {
        PartitionRule::All => {}
        PartitionRule::Cutoff { at } => {
            lines.push(format!(
                "  {h} trained on {trained} row(s) through {}; {} observation row(s) \
                 ending after {} withheld from training (their dates are stored, \
                 not their values; to score them, run `camdl predict --data \
                 STREAM=FILE` with those rows, then `camdl score`)",
                q(partition.extent()), total - trained, q(at)));
            for (stream, rs) in rows {
                if let Some(r) = rs.get(partition.rows(stream)) {
                    let written: Vec<String> = r.temporal.iter().map(ToString::to_string).collect();
                    let measures = match r.measures {
                        super::observed_rows::Measures::Instant(t) => format!("read at {}", q(t)),
                        super::observed_rows::Measures::Period(p) =>
                            format!("measures {} to {}", q(p.start()), q(p.stop())),
                    };
                    lines.push(format!(
                        "  {h} first held-out row of '{stream}': {} ({measures})",
                        written.join(" to ")));
                }
            }
        }
        PartitionRule::SeparateFiles => {
            lines.push(format!(
                "  {h} trained on {trained} row(s) through {}; {held_out_file_rows} \
                 held-out observation row(s) bound as the tail (their dates are \
                 stored, not their values; to score them, run `camdl predict --data \
                 STREAM=FILE` with those rows, then `camdl score`)",
                q(partition.extent())));
        }
    }

    // A stream that stopped reporting well before the others.
    let training = |s: &str| &rows[s][..partition.rows(s)];
    let Some((_, last_obs)) = observed_window(rows.keys().flat_map(|s| training(s))) else {
        return PartitionLines(lines);
    };
    for stream in rows.keys() {
        let observed: Vec<&ObservedRow> =
            training(stream).iter().filter(|r| match r.cell {
                Some(sim::inference::ObsCell::Scalar(_)) => true,
                Some(sim::inference::ObsCell::HeldOut(_)) | None => false,
            }).collect();
        let Some(last) = observed.last() else { continue };
        let period = match last.measures {
            super::observed_rows::Measures::Period(p) => p.stop() - p.start(),
            super::observed_rows::Measures::Instant(t) => match observed.len() {
                n if n >= 2 => t - observed[n - 2].measures.end(),
                _ => continue,
            },
        };
        if last_obs - last.measures.end() > period + TIME_TIE_EPS {
            lines.push(format!(
                "  note: stream '{stream}' has its last observation at {}, more than one of \
                 its periods before the latest observation of the fit ({})",
                q(last.measures.end()), q(last_obs)));
        }
    }
    PartitionLines(lines)
}

/// The startup lines of a training partition ([`partition_lines`]): rendered
/// when the partition is decided, said once by the caller that owns the
/// command's startup output.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PartitionLines(Vec<String>);

impl PartitionLines {
    /// Print each line to stderr.
    pub(crate) fn say(&self) {
        let out = crate::out::detached();
        for line in &self.0 {
            out.say(format_args!("{line}"));
        }
    }
}

/// The index of the first observation a trace scored past `score_from` scores:
/// the number of `obs_times` at or before it, observation-time ties resolved by
/// [`TIME_TIE_EPS`]. Both `camdl pfilter --score-from` and the ODE trace
/// `compare` derives use this rule, so the two windows agree.
pub(crate) fn first_scored_index(obs_times: &[f64], score_from: f64) -> usize {
    obs_times.iter().filter(|&&t| t <= score_from + TIME_TIE_EPS).count()
}

/// An observation anchor in a time spec: `first_obs` / `last_obs`.
/// Which observation(s) it folds over is the caller's choice: the union
/// of all bound streams for `simulate --to` and `holdout_after`.
///
/// This is the IR's anchor type, not a CLI-local copy: the DSL spells the
/// same two anchors in `simulate { to }` / `breakpoints` / `value_at`, and
/// one type keeps the two spellings from diverging.
pub(crate) use ir::anchor::ObsAnchor;

/// A parsed, data-free time spec: either an absolute model time
/// (number or date, resolved at parse) or an observation anchor plus a signed
/// offset already converted to model time units. Parsing needs no data, so a
/// caller can decide whether to load observations before resolving.
///
/// The anchored arm carries the IR's [`ir::anchor::AnchoredTime`], so a CLI
/// `--to "last_obs + 8 weeks"` and a model's `to = last_obs + 8 'weeks` are the
/// same value once parsed, and resolve through the same `AnchoredTime::resolve`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum TimeSpec {
    Absolute(f64),
    Anchored(ir::anchor::AnchoredTime),
}

/// Parse the shared obs-anchored time grammar:
///
/// ```text
/// SPEC   := NUMBER | date("YYYY-MM-DD") | YYYY-MM-DD
///         | ANCHOR | ANCHOR (+|-) N UNIT
/// ANCHOR := first_obs | last_obs
/// UNIT   := day(s)|d | week(s)|w | month(s)|mo | year(s)|yr|y
/// ```
///
/// `what` names the surface in every message (`"--to"` / `"holdout_after"`).
/// Without an origin, months and years are fixed spans (`days_per_unit`);
/// under a calendar origin a month or year offset is refused, as the DSL
/// refuses `last_obs + 6 'months` (a calendar step from a date known only
/// when the model runs). Deliberate rejections, each with a hint: the commuted
/// `8 weeks + last_obs` order and the DSL tick spelling (`8 'weeks`) — the
/// canonical form is `ANCHOR ± N UNIT` with a plain unit word.
pub(crate) fn parse_time_spec(
    what: &str,
    raw: &str,
    origin: Option<&str>,
    time_unit: &str,
) -> Result<TimeSpec, String> {
    let s = raw.trim();

    // Bare model-time number.
    if let Ok(v) = s.parse::<f64>() {
        return Ok(TimeSpec::Absolute(v));
    }

    // Anchored form: ANCHOR, or ANCHOR (+|-) N UNIT. The accepted spellings come
    // from the IR's anchor type, so the CLI and the DSL cannot diverge.
    let head = s.split(['+', '-']).next().unwrap_or("").trim();
    if let Ok(anchor) = head.parse::<ObsAnchor>() {
        let rest = s[head.len()..].trim_start();
        if rest.is_empty() {
            return Ok(TimeSpec::Anchored(ir::anchor::AnchoredTime::bare(anchor)));
        }
        let (sign, after) = match rest.split_at(1) {
            ("+", a) => (1.0, a.trim()),
            ("-", a) => (-1.0, a.trim()),
            _ => {
                return Err(format!(
                    "{what} = \"{raw}\": expected \"{head} + <N> <unit>\" or \
                     \"{head} - <N> <unit>\"."));
            }
        };
        let mut it = after.split_whitespace();
        let n_tok = it.next().ok_or_else(|| format!(
            "{what} = \"{raw}\": expected \"{head} {} <N> <unit>\", e.g. \
             \"last_obs + 8 weeks\".",
            if sign > 0.0 { "+" } else { "-" }))?;
        let unit_tok = it.next().ok_or_else(|| format!(
            "{what} = \"{raw}\": missing unit; expected \
             \"{head} {} <N> <unit>\", e.g. \"last_obs + 8 weeks\".",
            if sign > 0.0 { "+" } else { "-" }))?;
        if it.next().is_some() {
            return Err(format!(
                "{what} = \"{raw}\": trailing tokens after the unit; \
                 expected exactly \"{head} ± <N> <unit>\"."));
        }
        let n: f64 = n_tok.parse().map_err(|_| format!(
            "{what} = \"{raw}\": '{n_tok}' is not a number."))?;
        if n < 0.0 {
            return Err(format!(
                "{what} = \"{raw}\": N must be non-negative (the sign is \
                 the ± before it); got {n}."));
        }
        if let Some(stripped) = unit_tok.strip_prefix('\'') {
            return Err(format!(
                "{what} = \"{raw}\": the DSL tick spelling ('{stripped}) is \
                 not accepted here — write the unit as a plain word: \
                 \"{head} {} {n_tok} {stripped}\".",
                if sign > 0.0 { "+" } else { "-" }));
        }
        let unit = canonical_duration_unit(unit_tok);
        let span_days = n * ir::caltime::days_per_unit(&unit)
            .map_err(|_| format!(
                "{what} = \"{raw}\": unknown unit '{unit_tok}'. \
                 Use days / weeks / months / years."))?;
        // Under a calendar origin a month or year from an anchor is a calendar
        // step from a date known only when the model runs, which the DSL
        // refuses (E321, the one-step calendar rule); the same spelling must
        // not mean the average span here
        // (docs/dev/proposals/2026-11-16-calendar-durations-by-position.md).
        if origin.is_some() && is_calendar_unit(&unit) {
            let sign_str = if sign > 0.0 { "+" } else { "-" };
            return Err(calendar_offset_refusal(
                &format!("{what} = \"{raw}\""), &format!("{n_tok} {unit_tok}"),
                &format!("`{head}`, an observation anchor"), span_days,
                |days| format!("{head} {sign_str} {days} days")));
        }
        let model_unit_days = ir::caltime::days_per_unit(time_unit)
            .map_err(|e| format!("{what}: model time_unit: {e}"))?;
        return Ok(TimeSpec::Anchored(ir::anchor::AnchoredTime {
            anchor,
            offset: sign * span_days / model_unit_days,
        }));
    }

    // Commuted anchored form ("8 weeks + last_obs"): reject with the
    // canonical spelling rather than silently not-a-date.
    if s.contains("first_obs") || s.contains("last_obs") {
        let a = if s.contains("last_obs") { "last_obs" } else { "first_obs" };
        return Err(format!(
            "{what} = \"{raw}\": write the anchor first — e.g. \
             \"{a} + 8 weeks\"."));
    }

    // Absolute date form: date("YYYY-MM-DD") or bare YYYY-MM-DD.
    let date_str = if let Some(inner) = s.strip_prefix("date(") {
        inner.strip_suffix(')')
            .map(|x| x.trim().trim_matches('"').to_string())
            .ok_or_else(|| format!(
                "{what} = \"{raw}\": malformed date(...) — expected \
                 date(\"YYYY-MM-DD\")."))?
    } else {
        s.to_string()
    };
    let origin = origin.ok_or_else(|| format!(
        "{what} = \"{raw}\" is a calendar date, but the model declares no \
         `origin = date(\"…\")`. Either add an origin to the model or use a \
         numeric model-time value for {what}."))?;
    ir::caltime::date_to_internal(origin, &date_str, time_unit)
        .map(TimeSpec::Absolute)
        .map_err(|e| format!(
            "{what} = \"{raw}\": cannot resolve date '{date_str}' against \
             origin '{origin}' (time_unit = {time_unit}): {e:?}"))
}

/// A month or year: a calendar unit, whose length depends on the date it is
/// counted from.
pub(crate) fn is_calendar_unit(canonical: &str) -> bool {
    canonical == "months" || canonical == "years"
}

/// The refusal of a month or year counted from a date known only when the
/// model runs, under a calendar origin
/// (docs/dev/proposals/2026-11-16-calendar-durations-by-position.md). The DSL
/// refuses `last_obs + 6 'months` (E321, the one-step calendar rule) with the
/// same hint, so one spelling cannot mean the average span on the command line
/// and a refusal in the model. [subject] opens the message (`--to =
/// "last_obs + 6 months"`), [shown] is the duration as written, [moved] names
/// the date it would move, and [spelling] writes the replacement for a whole
/// number of days.
pub(crate) fn calendar_offset_refusal(
    subject: &str,
    shown: &str,
    moved: &str,
    span_days: f64,
    spelling: impl Fn(f64) -> String,
) -> String {
    let days = span_days.round();
    let fix = if days >= 1.0 {
        format!("in days: \"{}\" (≈ {shown})", spelling(days))
    } else {
        "in days or weeks, which are fixed spans".to_string()
    };
    format!(
        "{subject}: calendar duration `{shown}` cannot move {moved}, whose date is \
         known only when the model runs. A calendar month from a date depends on which \
         date it is, and the one-step calendar rule resolves a step only from a date \
         known when the model compiles. State the offset {fix}.")
}

/// Normalize a user-written duration unit token to the canonical
/// [`ir::caltime::days_per_unit`] spelling, accepting common singular/plural
/// abbreviations so `"1 week"` and `"7 days"` both work.
pub(crate) fn canonical_duration_unit(tok: &str) -> String {
    match tok.trim().to_lowercase().as_str() {
        "day" | "days" | "d" => "days",
        "week" | "weeks" | "w" => "weeks",
        "month" | "months" | "mo" => "months",
        "year" | "years" | "yr" | "y" => "years",
        other => other,
    }
    .to_string()
}

/// Open `chain_N/parameter_traces.tsv` and write its header line. Called for
/// every chain (including one refused at pre-flight, which keeps a header-only
/// trace with no rows — matching PMMH and PGAS in `result_files/fit_run.rs`).
fn open_parameter_traces_writer(
    files: Option<&dyn super::output::RunWriter>,
    chain_id: usize,
    if2_params: &[EstimatedParam],
) -> Option<std::cell::RefCell<std::io::BufWriter<super::output::OutFile>>> {
    files.and_then(|files| {
        files.create(&parameter_traces_file(ChainIndex(chain_id))).ok().map(|f| {
            use std::io::Write;
            let mut w = std::io::BufWriter::new(f);
            let _ = writeln!(w, "# {}", crate::version::VERSION_SHORT);
            let _ = write!(w, "iteration\tloglik\tif2_perturbed_loglik");
            for spec in if2_params {
                let _ = write!(w, "\t{}", spec.name);
            }
            let _ = writeln!(w);
            let _ = w.flush();
            std::cell::RefCell::new(w)
        })
    })
}

/// Run one IF2 chain, on one worker of the chain fan-out
/// ([`run_chains_with_per_chain_params`]).
fn run_one_chain(
    chain_id: usize,
    config: &FitRunConfig,
    per_chain_params: Option<&[EstimatedParam]>,
    task: Option<&crate::out::progress::Task>,
    files: Option<&dyn super::output::RunWriter>,
    // The method's liveness/progress heartbeat, owned by the runner
    // (`fit::method_heartbeat`). Its step is one IF2 cooling iteration.
    heartbeat: &io::HeartbeatGuard,
) -> Result<IF2Result, sim::error::SimError> {
    let chain_seed = crate::util::derive_chain_seed(config.seed, chain_id);
    let if2_params = per_chain_params.unwrap_or(&config.estimated_params);

    let process = config.build_process();
    let obs_model = config.build_obs_model();

    let n_iter = config.if2_config.n_iterations;

    // Streaming trace writer (opt-in via `files`). Each chain writes
    // its own `chain_N/parameter_traces.tsv` from inside the IF2
    // progress callback, one row per iteration, so a user can `tail -f` it
    // during a long run to watch parameters move.
    // The post-hoc `write_chain_outputs` overwrites this file with the
    // same column schema after the clean-PF re-eval populates
    // `IF2IterResult.loglik`; until then the `loglik` column is `NA`
    // (the in-run perturbed loglik lives in `if2_perturbed_loglik`).
    //
    // Per-chain, single-writer-per-thread: no Mutex needed. RefCell
    // lets the `Fn` closure mutate the BufWriter.
    let trace_writer = open_parameter_traces_writer(files, chain_id, if2_params);

    let progress_cb = |iter: usize, loglik: f64, param_means: &[f64]| {
        // Passive bar tick. The callback fires once per iteration in order,
        // so `inc(1)` tracks position = iter+1 exactly. `Task` handles
        // Pretty (redraw) / Plain (throttled log line) / None (no-op) — no
        // mode branching here.
        if let Some(t) = task {
            t.set(crate::out::progress::ll_kind(loglik, crate::fit::loglik::LoglikType::If2));
            t.inc(1);
        }
        // And to the run's heartbeat, whose step is one cooling iteration.
        // A relaxed `fetch_max` on a shared atomic: no I/O on the iteration
        // path, monotonic across the parallel chains, and it consumes no
        // RNG, so it cannot change a fit's numbers.
        heartbeat.bump(iter as u64);
        // Stream one row per iteration. `loglik` column is `NA` until
        // the post-hoc clean-PF re-eval; `if2_perturbed_loglik` is the
        // in-run value the callback already has. Flush every 10 rows
        // so `tail -f` sees output without waiting on the BufWriter.
        if let Some(cell) = &trace_writer {
            use std::io::Write;
            if let Ok(mut w) = cell.try_borrow_mut() {
                let _ = write!(w, "{}\tNA\t{:.2}", iter, loglik);
                for spec in if2_params {
                    let v = param_means.get(spec.index).copied().unwrap_or(f64::NAN);
                    let _ = write!(w, "\t{}", v); // `{}` round-trips the f64
                }
                let _ = writeln!(w);
                if iter.is_multiple_of(10) || iter + 1 == n_iter { let _ = w.flush(); }
            }
        }
    };

    // The chain runner (`run_chains_with_per_chain_params`) decides what a
    // failure means: a PFDegenerate is skip-and-continue (one bad chain
    // shouldn't kill a multi-chain fit), other errors are fatal. So we
    // propagate the error rather than `process::exit`-ing here. Flush the
    // streaming trace first so a bailed chain doesn't leave a truncated
    // partial file.
    let result = match run_if2_with_plan(
        &process, &obs_model, &config.base_params, if2_params,
        &config.parameter_plan,
        &config.if2_config, chain_seed,
        Some(&progress_cb),
    ) {
        Ok(r) => r,
        Err(e) => {
            if let Some(cell) = &trace_writer {
                use std::io::Write;
                if let Ok(mut w) = cell.try_borrow_mut() { let _ = w.flush(); }
            }
            return Err(e);
        }
    };

    // Final flush so partial buffers don't leave the file truncated
    // if the post-hoc rewrite is delayed.
    if let Some(cell) = &trace_writer {
        use std::io::Write;
        if let Ok(mut w) = cell.try_borrow_mut() { let _ = w.flush(); }
    }

    // Final metric on the bar; the driver clears it after the fan-out
    // (`Task::finish` consumes, so it can't be called on the borrowed Task
    // here). The post-loop `out.say("best chain: …")` carries the summary.
    if let Some(t) = task {
        t.set(crate::out::progress::ll_kind(result.final_loglik, crate::fit::loglik::LoglikType::If2));
    }

    Ok(result)
}

/// Run the IF2 chains, each from its own start when `per_chain_params` gives
/// one, then re-score each chain's final estimate and choose the winner.
///
/// `preflight_refused` names chains whose spread-start pre-flight exhausted
/// `MAX_START_ATTEMPTS` without finding a scoreable start `(chain_id, reason)`.
/// Those chains are recorded as `BadInit` and omitted from IF2 rather than
/// running a start pre-flight already marked `✗ refused`.
pub fn run_chains_with_per_chain_params(
    out: &crate::out::Out,
    config: &FitRunConfig,
    per_chain_params: Option<&[Vec<EstimatedParam>]>,
    preflight_refused: &[(usize, String)],
    collector: &DiagnosticCollector,
    files: Option<&dyn super::output::RunWriter>,
    heartbeat: &io::HeartbeatGuard,
) -> Result<ChainResults, String> {
    out.say(format_args!("running {} chains × {} particles × {} iterations, cooling={}, dt={}",
        config.n_chains, config.if2_config.n_particles, config.if2_config.n_iterations,
        config.if2_config.cooling.fraction, config.if2_config.dt));

    // One `Reporter` hands out a per-chain `Task` rendered as a
    // coordinated stack. The Reporter honors --progress (Pretty=bars,
    // Plain=throttled `chain N pos/len ll=…` log lines, None=silent), so the
    // callback does not branch on mode.
    let reporter = crate::out::progress::Reporter::new();
    let bars: Vec<crate::out::progress::Task> = (0..config.n_chains)
        .map(|chain_id| reporter.task(
            config.if2_config.n_iterations as u64,
            format!("chain {}", ChainIndex(chain_id)), "it")
            .recording(out.events(), chain_id))
        .collect();

    // Preflight transform report
    print_preflight(out, config, per_chain_params, collector);

    // At most one chain per worker, so a started chain is never displaced by
    // another (`chain_fanout`).
    let outcomes: Vec<Result<(usize, IF2Result), (usize, String)>> =
        super::chain_fanout::run_chains(config.n_chains, |chain_id| {
            let per_chain = per_chain_params.map(|pcp| &pcp[chain_id][..]);
            if let Some((_, reason)) = preflight_refused.iter().find(|(c, _)| *c == chain_id) {
                let init_specs = per_chain.unwrap_or(&config.estimated_params);
                // Write the header-only trace file (no rows) so the leaf's
                // declared file set matches PMMH/PGAS and `If2::outcome_files`.
                let _ = open_parameter_traces_writer(files, chain_id, init_specs);
                let params: std::collections::BTreeMap<String, f64> =
                    init_specs.iter()
                        .map(|spec| (spec.name.clone(), spec.initial))
                        .collect();
                collector.push(DiagnosticKind::BadInit {
                    chain_id,
                    params,
                    reason: reason.clone(),
                    attempts: Vec::new(),
                });
                return Err((chain_id, format!("PF degenerate: {reason}")));
            }
            match run_one_chain(
                chain_id, config, per_chain, Some(&bars[chain_id]), files, heartbeat,
            ) {
                Ok(result) => Ok((chain_id, result)),
                // A chain whose filter degenerated during the IF2 search is
                // skipped with a BadInit diagnostic and omitted from the
                // agreement and winner computations; the other chains
                // continue, as PMMH's do (`pmmh.rs`), so one chain's
                // degeneracy does not end a multi-chain fit. The diagnostic
                // goes to the collector and to stderr.
                Err(e @ sim::error::SimError::PFDegenerate { .. }) => {
                    // ESS collapse or every particle dead. The compute-budget
                    // error, PFIterationBudget, is not caught here: it falls
                    // through to the `Err(other)` arm below and ends the fit,
                    // since the same count trips it for every chain.
                    let (reason, label) = match &e {
                        // Not its `elapsed_s`: the reason lands in `chain_starts.tsv` and
                        // `diagnostics.json`, whose bytes are the result, not the execution.
                        sim::error::SimError::PFDegenerate { kind, obs_window, .. } =>
                            (format!("{:?} at obs_window={}", kind, obs_window),
                             "PF degenerate"),
                        _ => unreachable!(),
                    };
                    // Report the start this chain ran from, not the configured
                    // one. `per_chain` is the same slice `run_one_chain`
                    // resolved with above, and `.initial` is what `if2.rs`
                    // seeds each estimated slot from. Under a dispersing starts
                    // rule `config.base_params` holds a value no chain used,
                    // and would disagree with `chain_starts.tsv`.
                    let init_specs = per_chain.unwrap_or(&config.estimated_params);
                    let params: std::collections::BTreeMap<String, f64> =
                        init_specs.iter()
                            .map(|spec| (spec.name.clone(), spec.initial))
                            .collect();
                    // No observation was scored on this path — the chain is
                    // skipped for a PF degeneracy, not for a swarm that lost
                    // support at a named measurement — so there is no
                    // `StreamAttempt` to carry.
                    collector.push(DiagnosticKind::BadInit {
                        // The chain's number, as the stderr line below and
                        // every other artifact name it.
                        chain_id, params, reason: reason.clone(),
                        attempts: Vec::new(),
                    });
                    out.say(format_args!("  chain {}: {} — {} ({})",
                        ChainIndex(chain_id), crate::out::paint::stderr().paint("✗ skipped", Style::Err),
                        label, reason));
                    // The bar is cleared in the post-loop finish; the skip
                    // is already loud on stderr above. The chain and its
                    // reason are kept, so the fit's record can say which
                    // started chains it lost.
                    Err((chain_id, format!("{label}: {reason}")))
                }
                // Any non-degeneracy error is structural (config bug,
                // unknown compartment, …) — every chain would hit it, so
                // there is no survivor to fall back to. Fail loudly.
                Err(other) => super::abandon_method(
                    out,
                    format!("chain {} error: {:?}", ChainIndex(chain_id), other),
                ),
            }
        });
    let (results, skipped): (Vec<_>, Vec<_>) = outcomes.into_iter().partition(Result::is_ok);
    let results: Vec<(usize, IF2Result)> = results.into_iter().flatten().collect();
    let skipped: Vec<(usize, String)> = skipped.into_iter().filter_map(Result::err).collect();

    // Clear all chain bars now that the parallel phase is done (`Task::finish`
    // consumes, so it can't run on the per-chain borrow inside the loop). The
    // per-chain summary is the `best chain: …` report below.
    for t in bars { t.finish(); }

    // If every chain degenerated there is no inference to report. Fail with
    // an actionable message rather than letting a later reader trip over an
    // empty result set.
    if results.is_empty() {
        // The reason and the remedies are `UNSCOREABLE_START_ADVICE`, which
        // PGAS's and PMMH's all-chains-refused errors also carry. It names the
        // cause, a start the filter cannot score, and says that widening the
        // bounds makes the refusal more likely.
        super::abandon_method(
            out,
            format!(
                "error: all {} IF2 chain(s) bailed via the PF degeneracy watchdog — no usable \
                 chain. This is sustained ESS collapse: the swarm lost support and did not \
                 recover (see the per-chain errors above). {}",
                config.n_chains,
                crate::fit::chain_starts::UNSCOREABLE_START_ADVICE),
        );
    }

    // Surface any IF2 filtering-failure windows (ESS = 0, every live particle
    // scored −∞) in diagnostics so they are never silent. IF2 continued through
    // them (matching `pomp::mif2`) and post-hoc `loglik_eval` scores every
    // chain's final estimate independently.
    for (chain_id, res) in &results {
        let n_failures: usize = res.iterations.iter().map(|it| it.n_filtering_failures).sum();
        if n_failures > 0 {
            let n_low_ess: usize = res.iterations.iter().map(|it| it.n_low_ess_windows).sum();
            let n_iters_affected = res.iterations.iter().filter(|it| it.n_filtering_failures > 0).count();
            let min_ess = res.iterations.iter()
                .map(|it| it.min_ess)
                .filter(|e| e.is_finite())
                .fold(f64::INFINITY, f64::min);
            collector.push(DiagnosticKind::If2FilteringFailure {
                chain_id: *chain_id,
                n_failures,
                n_low_ess,
                n_iters_affected,
                n_iters_total: res.iterations.len(),
                min_ess: if min_ess.is_finite() { min_ess } else { 0.0 },
            });
        }
    }

    // Evaluate the unperturbed loglik at selected iterations of every chain:
    // every `eval_interval` iterations and the last, a filter run at the
    // iteration's parameter means.
    let eval_interval = 10;
    let mut results = results;
    {
        let n_eval_particles = config.if2_config.n_particles.min(500); // cap at 500 for speed
        out.say(format_args!("\nevaluating loglik (every {} iterations, all {} chains)...",
            eval_interval, results.len()));

        for (chain_id, result) in results.iter_mut() {
            for it in &mut result.iterations {
                if it.iteration % eval_interval == 0 || it.iteration == config.if2_config.n_iterations - 1 {
                    // A failed evaluation scores −∞ (`ruled_out_or_surface`);
                    // a structural error ends the method rather than being
                    // reported as a −∞ log-likelihood.
                    it.loglik = run_quick_pfilter(
                        config, &it.param_means,
                        n_eval_particles,
                        config.seed + *chain_id as u64 * 1000 + it.iteration as u64,
                    ).map_err(|e| format!(
                        "if2 clean-eval: structural error at chain {} iteration {}: {}",
                        ChainIndex(*chain_id), it.iteration, e))?;
                }
            }
            // Overwrite final_loglik with the true loglik
            let true_ll = result.iterations.last()
                .map(|it| it.loglik).unwrap_or(f64::NEG_INFINITY);
            result.final_loglik = true_ll;
            out.say_raw(format_args!("\r  chain {}: ll={:.1}    ", ChainIndex(*chain_id), true_ll));
        }
        out.say("");
    }

    // Compute chain agreement (Â) on the per-iteration param-mean
    // trajectories — independent of clean-eval scoring.
    let chain_agreement = compute_chain_agreement(&results, &config.estimated_params, config.if2_config.n_iterations);

    // Clean-evaluation re-scoring at a high particle count and M
    // replicates. The winner is the argmax over the combined logliks of the
    // chains' IF2 final-iteration means, matching pomp's coef(mif2_out) +
    // pfilter convention. Choosing by `result.final_loglik` would take the
    // maximum over low-particle filter estimates, whose noise biases the
    // maximum upward. The in-run trace above is kept for diagnostics.
    out.say(format_args!("\nloglik-eval: re-scoring final-iter θ̂ ({} chains × {} replicates @ {} particles)...",
        results.len(), config.loglik_eval.n_replicates, config.loglik_eval.n_particles));
    let loglik_eval_outcome = match loglik_eval::run_loglik_eval(
        config, &results, &config.loglik_eval, config.seed,
    ) {
        Ok(outcome) => Some(outcome),
        // Every chain failed non-structurally (e.g. `PFDegenerate` at θ̂):
        // let the whole-fit backstop below score the starts to tell an
        // infeasible start, an over-large perturbation, and a structural
        // start error apart.
        Err(loglik_eval::LoglikEvalError::AllChainsUnscored) => None,
        Err(loglik_eval::LoglikEvalError::Fatal(e)) => {
            super::abandon_method(out, format!("error: loglik-eval failed: {e}"))
        }
    };

    let (best_chain, best_loglik, best_se) = match &loglik_eval_outcome {
        Some(outcome) => select_winner_summary(outcome),
        None => (ChainIndex(0), f64::NAN, f64::NAN),
    };

    // Whole-fit backstop: the clean-evaluation winner across every surviving
    // chain has no finite log-likelihood, so every chain's final estimate
    // either scored −∞ or failed to evaluate. IF2 has no MH acceptance, so
    // `best_loglik` is the only signal of this. Without the check, the run
    // selects a `-inf` "winner", writes a degenerate fit_state, and exits 0.
    // It fires only when no chain is finite (a single finite chain makes the
    // winner finite); the is_empty guard above handles the case where every
    // chain degenerated.
    if sim::inference::no_finite_anchor(best_loglik) {
        // The check above ran on each chain's final estimate, after IF2's
        // perturbations. Score the starts too: a finite start means the
        // starts can be evaluated and the perturbed swarm's estimates could
        // not.
        let start_loglik = best_start_loglik(config, per_chain_params).map_err(|(k, e)| format!(
            "if2: every chain's final estimate has no finite log-likelihood (best = {best_loglik}), \
             and the particle filter could not run at chain {}'s start with the {} particles of \
             the clean evaluation: {e}. The filter did not score that start, so this says \
             nothing about whether the data rule it out.",
            ChainIndex(k), config.loglik_eval.n_particles))?;
        if start_loglik.is_finite() {
            // The step in z each active variable took at its start.
            let rows = config.steps.launch_rows();
            let steps: Vec<String> = rows
                .iter()
                .map(|(name, (z, _, _))| format!("{name}={z:.3}"))
                .collect();
            collector.push(DiagnosticKind::PerturbedSwarmInfeasible {
                start_loglik, steps: steps.clone(),
            });
            return Err(format!(
                "if2: every chain's final estimate has no finite log-likelihood (best = {best_loglik}), \
                 but a chain's start scores {start_loglik:.1}: the start is feasible and the \
                 perturbed swarm is not, so the perturbation is too large. The steps at the \
                 start, in each parameter's transformed coordinate, were {}. Write a smaller step in z \
                 (`NAME = …` in [method.perturbation]).", steps.join(", ")));
        }
        collector.push(DiagnosticKind::InitialLoglikInfinite);
        return Err(format!(
            "if2: all {} surviving chain(s) reached no finite log-likelihood \
             (best = {}). The likelihood surface is `-inf` at every evaluated \
             θ. Most often the starting values sit in an impossible region — \
             check those first (try `--starts lhs`, or `starts = \"lhs\"` \
             under `[method]`, or a different start); less often the data are \
             impossible under this model, or a recoverable \
             error fires at every θ. Also check the observation model \
             and parameter bounds.",
            config.n_chains, best_loglik));
    }
    let loglik_eval_outcome = loglik_eval_outcome
        .expect("finite best_loglik implies Some(loglik_eval_outcome)");

    // Report. `best_se` is derived locally; we log it here but don't
    // store it on `ChainResults` — readers that need it go to
    // `loglik_eval.per_chain[overall_winner_idx]`.
    out.say(format_args!("\nbest chain: {} (loglik={:.2} ± {:.2})",
        best_chain, best_loglik, best_se));
    if config.n_chains > 1 {
        let logliks: Vec<f64> = loglik_eval_outcome.per_chain.iter()
            .map(|s| s.loglik).collect();
        out.say(format_args!("chain clean logliks: [{}]",
            logliks.iter().map(|l| format!("{:.1}", l)).collect::<Vec<_>>().join(", ")));
    }

    // Report Â (chain agreement) with diagnostic warnings.
    //
    // Filter NaN entries: these come from degenerate-W param
    // chains (typically refine under cold cooling, where the
    // perturbation has cooled out and per-iteration filter means stop
    // moving). For those params the G-R formula has no diagnostic
    // meaning; the compound gate's Δ_dB leg carries the verdict.
    if config.n_chains > 1 {
        let finite_agreements: Vec<(String, f64)> = chain_agreement.iter()
            .filter(|(_, &r)| r.is_finite())
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        let n_total = chain_agreement.len();
        let n_finite = finite_agreements.len();
        let logliks: Vec<f64> = results.iter().map(|(_, r)| r.final_loglik).collect();
        let ll_spread = logliks.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - logliks.iter().cloned().fold(f64::INFINITY, f64::min);

        // Â = chain agreement: not a posterior mixing statistic, but the
        // agreement of IF2 optimizer chains. Suppress the leg entirely when every param's W
        // collapsed; print per-param "unavailable" alongside finite
        // entries when only some collapsed. An unavailable Â is never a pass
        // (`gating::assess_if2`): the verdict is incomplete.
        if n_finite == 0 {
            out.say("\nÂ: unavailable — within-chain variance below numerical \
                       threshold for every estimated parameter, so the \
                       convergence verdict is incomplete (not a pass).");
        } else {
            // Name the statistic and the threshold. Â is IF2 chain agreement,
            // not a posterior R̂, and the band comes from the gate that will
            // judge this method (`config.gate`), so the mark printed here
            // agrees with `fit summary`'s gate block.
            out.say(format_args!("\nÂ (IF2 chain agreement), threshold {:.2}:",
                config.gate.a_thresh));
            for spec in &config.estimated_params {
                match chain_agreement.get(&spec.name) {
                    Some(&r) if r.is_finite() => {
                        let status = match config.gate.a_band(r) {
                            super::gating::AgreementBand::Pass => crate::out::paint::stderr().paint("✓", Style::Ok),
                            super::gating::AgreementBand::SoftWarn => crate::out::paint::stderr().paint("~", Style::Warn),
                            super::gating::AgreementBand::Fail => crate::out::paint::stderr().paint("✗", Style::Err),
                            // Unreachable: `r.is_finite()` is the match guard.
                            super::gating::AgreementBand::NotAssessed => "n/a".to_string(),
                        };
                        out.say(format_args!("  {:12} Â={:.3} {}", spec.name, r, status));
                    }
                    Some(_) => {
                        out.say(format_args!("  {:12} Â unavailable (W ≈ 0) — verdict incomplete", spec.name));
                    }
                    None => {}
                }
            }
        }

        // Diagnostics fire only when at least one finite Â value
        // exists and it crosses the threshold. NaN entries can't
        // contribute (the compound gate's Δ_dB leg already covers
        // the all-suppressed case).
        if n_finite > 0 {
            let max_chain_agreement = finite_agreements.iter()
                .map(|(_, r)| *r)
                .fold(0.0_f64, f64::max);
            if max_chain_agreement > 1.5 && ll_spread > 50.0 {
                collector.push(DiagnosticKind::MultimodalLikelihood {
                    ll_spread, max_chain_agreement,
                });
            } else if max_chain_agreement > 1.1 {
                let n_unconverged = finite_agreements.iter()
                    .filter(|(_, r)| *r > 1.1).count();
                collector.push(DiagnosticKind::ConvergenceIncomplete {
                    max_chain_agreement, n_unconverged, n_total,
                });
            }
        }
    }

    // LowESSAtMLE, from the clean-eval FilterStats already aggregated per
    // chain. Threshold: ess_min < 5% of n_particles at the MLE θ̂. The MLE
    // is the regime where ESS should be highest; if it isn't, the filter is
    // struggling at the point estimate and the loglik estimate has wide
    // variance. ParamNearBound: any chain's clean-eval θ̂ near an end of a
    // box finite at both ends ([`near_a_bound`]).
    let n_eval_particles = config.loglik_eval.n_particles;
    let ess_threshold = 0.05 * n_eval_particles as f64;
    for chain in &loglik_eval_outcome.per_chain {
        let fs = &chain.filter_stats;
        if fs.ess_min.is_finite() && fs.ess_min < ess_threshold {
            collector.push(DiagnosticKind::LowESSAtMLE {
                ess_mean:    fs.ess_mean,
                ess_min:     fs.ess_min,
                n_particles: n_eval_particles,
            });
        }
        for spec in config.estimated_params.iter() {
            let v = chain.theta[spec.index];
            if let Some((bound, bound_type)) = near_a_bound(spec, v) {
                collector.push(DiagnosticKind::ParamNearBound {
                    param: spec.name.clone(), value: v, bound,
                    bound_type: bound_type.to_string(),
                });
            }
        }
    }

    Ok(ChainResults {
        results,
        skipped,
        best_chain,
        best_loglik,
        chain_agreement,
        loglik_eval: loglik_eval_outcome,
    })
}

impl ChainResults {
    /// Per-chain clean-eval log-likelihoods in chain-id order. `fit/mod.rs`
    /// writes them to `FitState.chain_eval_logliks` for the compound
    /// convergence gate.
    pub fn chain_eval_logliks(&self) -> Vec<f64> {
        let mut v: Vec<(ChainIndex, f64)> = self.loglik_eval.per_chain.iter()
            .map(|s| (s.chain_id, s.loglik)).collect();
        v.sort_by_key(|(id, _)| *id);
        v.into_iter().map(|(_, ll)| ll).collect()
    }

    /// The chain numbers of [`Self::chain_eval_logliks`], in the same order.
    /// Reported rather than reconstructed from the position: IF2 drops
    /// PF-degenerate chains, so `per_chain` is a subset and its index is not
    /// a chain number. Written to `fit_state.toml` and printed by
    /// `fit summary`, where each names a `chain_N/` directory.
    pub fn chain_eval_ids(&self) -> Vec<ChainIndex> {
        let mut v: Vec<ChainIndex> = self.loglik_eval.per_chain.iter()
            .map(|s| s.chain_id).collect();
        v.sort_unstable();
        v
    }

    /// Per-chain clean-eval standard errors in chain-id order, parallel
    /// to `chain_eval_logliks`.
    pub fn chain_eval_ses(&self) -> Vec<f64> {
        let mut v: Vec<(ChainIndex, f64)> = self.loglik_eval.per_chain.iter()
            .map(|s| (s.chain_id, s.se)).collect();
        v.sort_by_key(|(id, _)| *id);
        v.into_iter().map(|(_, se)| se).collect()
    }

    /// Estimated-param θ̂ of the overall clean-eval winner. Indexed by
    /// `EstimatedParam::index`, parallel to `IF2Result.mle`.
    ///
    /// Use this anywhere the user-facing "MLE" parameters are needed (e.g.
    /// building `start_values` a later fit starts from, writing
    /// `mle_params.toml`, status / summary tables). The clean-eval θ̂ is
    /// the chain's IF2 final-iteration mean (Ionides et al. 2015's
    /// estimator), unchanged by clean re-evaluation; what the clean
    /// re-evaluation decides is the *loglik* attached to that θ̂, and so
    /// which chain's θ̂ is reported.
    pub fn winner_theta(&self) -> &[f64] {
        &self.loglik_eval.per_chain[self.loglik_eval.overall_winner_idx].theta
    }

}

/// The winner's `(chain_id, ll, se)` from a `LoglikEvalOutcome`. A separate
/// function so the selection is testable without a real IF2 + PF run
/// (`tests::winner_summary_*`).
fn select_winner_summary(
    outcome: &loglik_eval::LoglikEvalOutcome,
) -> (ChainIndex, f64, f64) {
    let s = &outcome.per_chain[outcome.overall_winner_idx];
    (s.chain_id, s.loglik, s.se)
}

/// Compute chain agreement (Â) across IF2 chains (last half of
/// iterations). The formula is Gelman and Rubin's (1992) R̂; it is
/// labelled Â because it is applied to IF2 optimizer chains, not
/// posterior samples. See
/// docs/dev/proposals/archive/pre-alpha/2026-04-24-if2-scout-findings-remediation.md.
pub fn compute_chain_agreement(
    results: &[(usize, IF2Result)],
    if2_params: &[EstimatedParam],
    n_iterations: usize,
) -> HashMap<String, f64> {
    let n_chains = results.len();
    if n_chains < 2 { return HashMap::new(); }

    // Each chain's tail is taken from the end of its own trace. A resumed
    // chain has `iterations.len() > n_iterations`, so a window placed by
    // `n_iterations` alone would not be the last part of its trace.
    let mut agreement_map = HashMap::new();

    let chain_tail = |r: &IF2Result, spec: &EstimatedParam| -> Vec<f64> {
        let len = r.iterations.len().max(n_iterations);
        let n_tail = (len / 2).max(1);
        r.iterations.iter()
            .skip(r.iterations.len().saturating_sub(n_tail))
            .map(|it| it.param_means[spec.index])
            .collect()
    };

    for spec in if2_params {
        let chain_means: Vec<f64> = results.iter().map(|(_, r)| {
            let tail = chain_tail(r, spec);
            tail.iter().sum::<f64>() / tail.len() as f64
        }).collect();

        let chain_vars: Vec<f64> = results.iter().map(|(_, r)| {
            let tail = chain_tail(r, spec);
            let m = tail.iter().sum::<f64>() / tail.len() as f64;
            tail.iter().map(|&x| (x - m).powi(2)).sum::<f64>() / (tail.len() - 1).max(1) as f64
        }).collect();

        // For the G-R between/within formula, use the tail length of
        // the shortest chain — the formula uses a single N per chain
        // and conservatism argues for the min when lengths differ.
        let min_tail = results.iter()
            .map(|(_, r)| chain_tail(r, spec).len())
            .min().unwrap_or(0).max(1) as f64;
        let grand_mean = chain_means.iter().sum::<f64>() / n_chains as f64;
        let between = chain_means.iter().map(|&m| (m - grand_mean).powi(2)).sum::<f64>()
            * min_tail / (n_chains - 1).max(1) as f64;
        let within = chain_vars.iter().sum::<f64>() / n_chains as f64;

        // Under cold cooling the
        // within-chain variance W collapses to ~0 by mid-tail —
        // perturbations are cooled out and per-iteration filter
        // means stop moving. The G-R formula Â = √(V̂/W) then blows
        // up regardless of actual between-chain agreement, emitting
        // misleading ✗ verdicts on fits the compound gate's Δ_dB
        // leg correctly identifies as converged.
        //
        // Detect numerically-degenerate W relative to the parameter
        // scale and return NaN; the printing/diagnostic layer
        // recognises NaN and suppresses the chain_agreement leg
        // for that param (or the whole leg if all params suppress).
        // Threshold: within-chain SD < 1e-6 of grand_mean (i.e.
        // chain has flatlined to within parts-per-million of its
        // tail mean). Parameters near zero use an absolute floor
        // to avoid division-by-zero pathology.
        let scale = grand_mean.abs().max(1e-15);
        let degenerate_w_threshold = (1e-6 * scale).powi(2);
        let agreement = if within > degenerate_w_threshold {
            (((min_tail - 1.0) / min_tail * within + between / min_tail) / within).sqrt()
        } else {
            // W is numerically zero relative to the parameter scale;
            // Â would diverge with no diagnostic meaning.
            f64::NAN
        };

        agreement_map.insert(spec.name.clone(), agreement);
    }

    agreement_map
}

/// R-hat and ESS diagnostics for a single parameter: everything the chains
/// yielded, or the named precondition that refused them all.
///
/// The rank-normalized statistics of Vehtari, Gelman, Simpson, Carpenter &
/// Bürkner (2021), _Bayesian Analysis_ 16(2):667-718, are carried whole, as
/// the [`RankConvergence`] `rank_convergence` returned, so every field reaches
/// the surfaces a user reads. Among them are `rhat_bulk` and `rhat_folded`,
/// the two halves whose split answers "*why* is R̂ high".
///
/// `rhat_classic` is the classic Gelman & Rubin (1992) statistic, kept because
/// the healthy band published in `docs/workflow.md` was calibrated against it,
/// because a reader comparing an old fit to a new one needs both numbers to be
/// legible, and because the rank-normalized statistic is bounded (ceiling ~1.85
/// for two chains, ~4.5 for eight) and so cannot express severity while this one
/// can — see `docs/dev/proposals/2026-08-22-reporting-two-rhat-estimators.md`.
///
/// `ess_bulk` needs no R-hat gate: it uses the *between-chain* variance, so it
/// does not overstate the effective N when chains sit in different modes, and
/// it reports a number when the chains disagree, where a fit most needs one.
///
/// `ess_per_chain` holds the Geyer initial-positive-sequence ESS for each chain
/// — interpretable as that chain's effective N for whatever distribution it is
/// sampling, *regardless* of cross-chain agreement. It answers a different
/// question from `ess_bulk`: whether chains stuck in different modes are each
/// mixing well within their own mode (large per-chain ESS) or are both stuck and
/// non-stationary.
#[derive(Debug, Clone, PartialEq)]
pub enum RhatEss {
    /// The estimator ran. Individual statistics may still be `NaN` or `±inf`;
    /// each says so for itself.
    Scored {
        /// Every rank-normalized statistic, as computed.
        rank: RankConvergence,
        /// Gelman & Rubin (1992) R-hat: unsplit chains, raw scale.
        rhat_classic: f64,
        /// Per-chain Geyer ESS, one entry per chain.
        ess_per_chain: Vec<f64>,
    },
    /// `rank_convergence` refused the input, naming which precondition failed
    /// and with what numbers. Rendered by name rather than left as a bare
    /// `NaN`, which reads as a numerical failure and hides which precondition
    /// was missed.
    NotScored(ConvergenceError),
}

impl RhatEss {
    /// The rank-normalized statistics, or `None` when the input was refused.
    /// Every rank-normalized statistic this module reports is read through
    /// this accessor; none of its fields is copied elsewhere.
    pub fn rank(&self) -> Option<&RankConvergence> {
        match self {
            Self::Scored { rank, .. } => Some(rank),
            Self::NotScored(_) => None,
        }
    }

    /// Why there are no rank-normalized statistics, when there are none.
    pub fn refusal(&self) -> Option<&ConvergenceError> {
        match self {
            Self::Scored { .. } => None,
            Self::NotScored(e) => Some(e),
        }
    }

    /// Classic Gelman & Rubin (1992) R-hat; `NaN` when the input was refused.
    pub fn rhat_classic(&self) -> f64 {
        match self {
            Self::Scored { rhat_classic, .. } => *rhat_classic,
            Self::NotScored(_) => f64::NAN,
        }
    }

    /// Per-chain Geyer ESS; empty when the input was refused.
    pub fn ess_per_chain(&self) -> &[f64] {
        match self {
            Self::Scored { ess_per_chain, .. } => ess_per_chain,
            Self::NotScored(_) => &[],
        }
    }
}

/// Compute R-hat and ESS diagnostics from per-chain parameter traces.
/// `chains[chain_id]` is a Vec of param values (one per sample).
///
/// Structural preconditions — ≥ 2 chains with ≥ 4 samples each, all chains
/// equal length — are enforced by
/// [`rank_convergence`](sim::inference::convergence::rank_convergence), which
/// names the one that failed. Below them the result is [`RhatEss::NotScored`]
/// carrying that name and its numbers.
pub fn compute_rhat_ess(chains: &[Vec<f64>]) -> RhatEss {
    use sim::inference::convergence::rank_convergence;
    use sim::inference::pmmh::mcmc_ess;

    let rank = match rank_convergence(chains) {
        Ok(r) => r,
        Err(e) => return RhatEss::NotScored(e),
    };

    // Classic Gelman & Rubin (1992): between-chain variance of the chain
    // means over unsplit chains on the raw scale. Reported alongside the
    // rank-normalized statistic, never as the headline: without splitting,
    // it does not detect chains that drift within their own runs, and can
    // read inside the healthy band where the rank-normalized statistic
    // does not.
    let n_chains = chains.len();
    let n_samples = chains[0].len() as f64;
    let chain_means: Vec<f64> = chains.iter()
        .map(|c| c.iter().sum::<f64>() / c.len() as f64)
        .collect();
    let chain_vars: Vec<f64> = chains.iter().zip(&chain_means)
        .map(|(c, &m)| c.iter().map(|&x| (x - m).powi(2)).sum::<f64>()
            / (c.len() - 1).max(1) as f64)
        .collect();
    let grand_mean = chain_means.iter().sum::<f64>() / n_chains as f64;
    let between = chain_means.iter().map(|&m| (m - grand_mean).powi(2)).sum::<f64>()
        * n_samples / (n_chains - 1).max(1) as f64;
    let within = chain_vars.iter().sum::<f64>() / n_chains as f64;
    let rhat_classic = if within > 0.0 {
        (((n_samples - 1.0) / n_samples * within + between / n_samples) / within).sqrt()
    } else { f64::NAN };

    RhatEss::Scored {
        rank,
        rhat_classic,
        ess_per_chain: chains.iter().map(|c| mcmc_ess(c)).collect(),
    }
}

/// Per-parameter convergence diagnostics for one Bayesian method — the single
/// shape every sampler fills and every renderer and serializer reads.
///
/// PGAS, PMMH and NUTS differ only in how they extract a parameter's
/// per-chain trace from their own result type, so a statistic is reported
/// by all of them or by none.
///
/// It also carries the chains that took no step after burn-in
/// ([`crate::fit::chain_diagnostics::chain_is_frozen`]): the same
/// per-chain draws the statistics are computed from decide it, and it is
/// written beside them, so the verdict every reader takes from the summary
/// (`PosteriorDiagnostics::max_rhat_status`) knows of a frozen chain whatever
/// its R̂ came out as.
pub struct MethodConvergence {
    params: Vec<(String, RhatEss)>,
    frozen: Vec<ChainIndex>,
}

use sim::inference::convergence::RankConvergence;
use score::convergence::{ConvergenceError, RhatRefusal};

/// The `*_summary.json` key holding the chains that took no step after
/// burn-in, written by [`MethodConvergence::summary_fields`] and read by
/// `method_result::ConvergenceMaps`.
pub const FROZEN_CHAINS_KEY: &str = "frozen_chains";

/// The `*_summary.json` key holding each parameter's R̂ band
/// (`converged`, `not_converged`, `severe` or `not_assessed`), written by
/// [`MethodConvergence::summary_fields`] for readers outside camdl. camdl's
/// own readers derive the band from the numbers and do not read this key.
pub const RHAT_BAND_KEY: &str = "rhat_band";

impl MethodConvergence {
    /// Score each `(param name, chains[chain][draw])` pair. Order is preserved
    /// — callers pass their estimated params in declaration order and the
    /// report follows it. `chain_ids` names the chains, in the order every
    /// entry's `chains` holds them.
    pub fn compute(
        chain_ids: &[ChainIndex],
        entries: impl IntoIterator<Item = (String, Vec<Vec<f64>>)>,
    ) -> Self {
        let params: Vec<(String, Vec<Vec<f64>>)> = entries.into_iter().collect();
        for (name, chains) in &params {
            assert_eq!(chains.len(), chain_ids.len(),
                "`{name}` holds {} chains where {} are named", chains.len(), chain_ids.len());
        }
        let frozen = chain_ids.iter().enumerate()
            .filter(|(c, _)| crate::fit::chain_diagnostics::chain_is_frozen(
                params.iter().map(|(_, chains)| chains[*c].as_slice())))
            .map(|(_, id)| *id)
            .collect();
        MethodConvergence {
            params: params.into_iter()
                .map(|(name, chains)| {
                    let d = compute_rhat_ess(&chains);
                    (name, d)
                })
                .collect(),
            frozen,
        }
    }

    /// Whether `chain` took no step after burn-in.
    pub fn is_frozen(&self, chain: usize) -> bool {
        self.frozen.contains(&ChainIndex(chain))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &RhatEss)> {
        self.params.iter().map(|(n, d)| (n.as_str(), d))
    }

    /// Rank-normalized R̂ per param — **finite entries only**, so a `max` over
    /// the map is the max over the params that were assessable at all.
    pub fn rhat(&self) -> BTreeMap<String, f64> {
        self.finite_rank(|r| r.rhat)
    }

    /// The **location** half of the headline: rank-normalized split-R̂ without
    /// the fold. Finite entries only, same convention as [`Self::rhat`].
    pub fn rhat_bulk(&self) -> BTreeMap<String, f64> {
        self.finite_rank(|r| r.rhat_bulk)
    }

    /// The **spread** half: the same statistic on `|x − median(x)|`. Its gap
    /// from [`Self::rhat_bulk`] is what says whether chains disagree about
    /// where the posterior sits or about how wide it is.
    pub fn rhat_folded(&self) -> BTreeMap<String, f64> {
        self.finite_rank(|r| r.rhat_folded)
    }

    /// Why each param absent from [`Self::rhat`] is absent.
    ///
    /// Without this, "assessed and fine" and "could not be assessed" are
    /// indistinguishable downstream, and a fit with no computable R̂ could
    /// report `converged: true`. Two sources:
    /// a refusal `rank_convergence` named, and an R̂ that evaluated non-finite
    /// (every chain internally constant at its own value — the 0%-acceptance
    /// deadlock — which is not an `Err` but is just as fatal).
    pub fn rhat_not_reported(&self) -> BTreeMap<String, RhatRefusal> {
        self.params.iter()
            .filter_map(|(n, d)| match d {
                RhatEss::NotScored(e) => Some((n.clone(), e.refusal())),
                RhatEss::Scored { rank, .. } if !rank.rhat.is_finite() => {
                    Some((n.clone(), RhatRefusal::NonFiniteRhat))
                }
                RhatEss::Scored { .. } => None,
            })
            .collect()
    }

    /// The refusal behind each entry of [`Self::rhat_not_reported`], **with its
    /// numbers** — "R̂ needs at least 2 chains; got 1" rather than "fewer than 2
    /// chains". Only params `rank_convergence` refused appear: a non-finite R̂
    /// is not a refusal of the input, so it has no detail to carry.
    pub fn rhat_refusal_detail(&self) -> BTreeMap<String, ConvergenceError> {
        self.params.iter()
            .filter_map(|(n, d)| d.refusal().map(|e| (n.clone(), e.clone())))
            .collect()
    }

    /// Classic Gelman & Rubin (1992) R̂ per param, finite entries only.
    pub fn rhat_classic(&self) -> BTreeMap<String, f64> {
        self.finite(|d| d.rhat_classic())
    }

    /// Bulk-ESS per param. Every param gets an entry, non-finite included: a
    /// NaN serializes to JSON `null` and the loader reads it as absent, which
    /// is the encoding `PosteriorDiagnostics::min_ess_status` expects.
    pub fn ess_bulk(&self) -> BTreeMap<String, f64> {
        self.per_param_rank(|r| r.ess_bulk)
    }

    /// Tail-ESS per param, same key set as [`Self::ess_bulk`].
    pub fn ess_tail(&self) -> BTreeMap<String, f64> {
        self.per_param_rank(|r| r.ess_tail)
    }

    /// Per-chain Geyer ESS per param, omitting params with no per-chain values.
    pub fn ess_per_chain(&self) -> BTreeMap<String, Vec<f64>> {
        self.params.iter()
            .filter(|(_, d)| !d.ess_per_chain().is_empty())
            .map(|(n, d)| (n.clone(), d.ess_per_chain().to_vec()))
            .collect()
    }

    /// The convergence half of a `*_summary.json`, as one object.
    ///
    /// Every Bayesian sampler merges this into its own method-specific fields,
    /// so a statistic cannot be in one sampler's summary and silently
    /// absent from another's.
    /// [`crate::fit::method_result::ConvergenceMaps`] is the matching reader.
    ///
    /// `withheld` is the refusal the run's R̂ is withheld for (a point
    /// start), or `None`. It changes only `rhat_band`: the R̂ numbers are kept
    /// for anyone who wants them, and a reader withholds them again on read.
    pub fn summary_fields(
        &self,
        withheld: Option<&ConvergenceError>,
    ) -> serde_json::Map<String, serde_json::Value> {
        let mut m = serde_json::Map::new();
        let mut put = |k: &str, v: serde_json::Value| {
            m.insert(k.to_string(), v);
        };
        put("rhat", serde_json::json!(self.rhat()));
        put("rhat_bulk", serde_json::json!(self.rhat_bulk()));
        put("rhat_folded", serde_json::json!(self.rhat_folded()));
        put("rhat_classic", serde_json::json!(self.rhat_classic()));
        put("rhat_not_reported", serde_json::json!(self.rhat_not_reported()));
        put("rhat_refusal_detail", serde_json::json!(self.rhat_refusal_detail()));
        put("ess", serde_json::json!(self.ess_bulk()));
        put("ess_tail", serde_json::json!(self.ess_tail()));
        put("ess_per_chain", serde_json::json!(self.ess_per_chain()));
        put(FROZEN_CHAINS_KEY, serde_json::json!(self.frozen));
        // camdl's verdict on each parameter's R̂, by name. Read back
        // from the keys above the way every reader of the summary reads them
        // (`ConvergenceMaps`), so the band is the one the method report and
        // the end-of-run table give for the same leaf.
        let mut per_param =
            crate::fit::method_result::ConvergenceMaps::read(&serde_json::Value::Object(m.clone()))
                .per_param();
        if let Some(why) = withheld {
            for p in per_param.values_mut() {
                p.withhold_rhat(why.clone());
            }
        }
        let bands: BTreeMap<String, score::convergence::RhatBand> =
            per_param.iter().map(|(n, p)| (n.clone(), p.rhat_band())).collect();
        m.insert(RHAT_BAND_KEY.to_string(), serde_json::json!(bands));
        m
    }

    fn finite(&self, f: impl Fn(&RhatEss) -> f64) -> BTreeMap<String, f64> {
        self.params.iter()
            .filter_map(|(n, d)| {
                let v = f(d);
                v.is_finite().then(|| (n.clone(), v))
            })
            .collect()
    }

    /// One rank-normalized statistic per param, finite entries only.
    fn finite_rank(&self, f: impl Fn(&RankConvergence) -> f64) -> BTreeMap<String, f64> {
        self.finite(|d| d.rank().map_or(f64::NAN, &f))
    }

    /// One rank-normalized statistic per param, every param present — the
    /// encoding the ESS maps need (a NaN becomes JSON `null`, read back as
    /// absent).
    fn per_param_rank(&self, f: impl Fn(&RankConvergence) -> f64) -> BTreeMap<String, f64> {
        self.params.iter()
            .map(|(n, d)| (n.clone(), d.rank().map_or(f64::NAN, &f)))
            .collect()
    }

    /// The `RhatHigh` findings the run draws: one per parameter whose R̂ is
    /// above `rhat_threshold`, in parameter order, and none when the R̂ is
    /// `withheld` (a point start). The run's R̂ table
    /// (`report::render::rhat_run_table`) glyphs no greener than the same
    /// bar, so the table and the findings agree.
    pub fn rhat_findings(
        &self,
        rhat_threshold: f64,
        withheld: Option<&score::convergence::ConvergenceError>,
    ) -> Vec<sim::inference::diagnostic::DiagnosticKind> {
        if withheld.is_some() {
            return Vec::new();
        }
        self.iter()
            .filter_map(|(name, d)| d.rank().map(|r| (name, r.rhat)))
            .filter(|(_, rhat)| *rhat > rhat_threshold)
            .map(|(name, rhat)| sim::inference::diagnostic::DiagnosticKind::RhatHigh {
                param: name.to_string(), rhat, threshold: rhat_threshold,
            })
            .collect()
    }
}

/// Write per-chain output files: `parameter_traces.tsv` and
/// `final_params.toml` under `<dir>/chain_<N>/`.
///
/// When `loglik_eval` is `Some`, each chain's `final_params.toml` also
/// records that chain's clean-eval log-likelihood and SE in a
/// `[provenance]` table, and its estimated values are the chain's
/// clean-eval θ̂ (`ChainScore::theta`, the IF2 final-iteration mean).
/// Callers that do not run clean-eval pass `None`, and the values are
/// `result.mle`.
pub fn write_chain_outputs(
    files: &dyn super::output::RunWriter,
    results: &[(usize, IF2Result)],
    if2_params: &[EstimatedParam],
    all_param_names: &[String],
    base_params: &[f64],
    compiled: &CompiledModel,
    loglik_eval: Option<&loglik_eval::LoglikEvalOutcome>,
) -> Result<(), String> {
    use std::io::Write;

    for (chain_id, result) in results {
        let chain = ChainIndex(*chain_id);

        // Parameter traces: the post-hoc write is a fallback. The
        // streaming writer in `run_one_chain` writes this file
        // incrementally during IF2 (so users can `tail -f` a long run).
        // When it ran, the file exists and is kept as written; the
        // post-hoc write is skipped so as not to overwrite it. When it
        // did not run (a caller of `run_chains_with_per_chain_params`
        // with no files, such as an embedded test), the post-hoc write
        // produces the file.
        //
        // Trade-off: the streaming version writes `NA` in the
        // `loglik` column (clean-PF re-eval is post-hoc). The
        // post-hoc fallback populates `loglik` from
        // `IF2IterResult.loglik`, at the iterations
        // `run_chains_with_per_chain_params` evaluated (every
        // `eval_interval`-th and the last).
        let trace_name = parameter_traces_file(chain);
        if !files.opened(&trace_name) {
            let mut f: Vec<u8> = Vec::new();
            writeln!(f, "# {}", crate::version::VERSION_SHORT).unwrap();
            write!(f, "iteration\tloglik\tif2_perturbed_loglik").unwrap();
            for spec in if2_params { write!(f, "\t{}", spec.name).unwrap(); }
            writeln!(f).unwrap();
            for it in &result.iterations {
                let loglik_str = if it.loglik.is_finite() { format!("{:.2}", it.loglik) } else { "NA".into() };
                write!(f, "{}\t{}\t{:.2}", it.iteration, loglik_str, it.if2_perturbed_loglik).unwrap();
                for spec in if2_params { write!(f, "\t{}", it.param_means[spec.index]).unwrap(); } // `{}` round-trips the f64
                writeln!(f).unwrap();
            }
            files.put(&trace_name, &f)?;
        }

        // Resolve this chain's clean-eval score (if any), falling back to
        // `result.mle` when no loglik_eval was run. What clean-eval adds is
        // the *loglik* attached to the chain's θ̂.
        let chain_score = loglik_eval.and_then(|ce|
            ce.per_chain.iter().find(|s| s.chain_id == chain));

        // Final params TOML (all params, not just estimated).
        let mut f: Vec<u8> = Vec::new();
        writeln!(f, "# {}", crate::version::VERSION_SHORT).unwrap();
        writeln!(f, "# Chain {} final parameters", chain).unwrap();
        let header_ll = chain_score.map(|s| s.loglik).unwrap_or(result.final_loglik);
        if let Some(s) = chain_score {
            writeln!(f, "# loglik = {:.2} ± {:.2} (clean-eval re-score of IF2 final-iter mean)",
                header_ll, s.se).unwrap();
        } else {
            writeln!(f, "# loglik = {:.2}", header_ll).unwrap();
        }
        writeln!(f).unwrap();
        // Param key/value pairs at the top level so the file is loadable
        // via the standard params loader (`camdl pfilter --params …`,
        // `simulate --params`). Clean-eval metadata lives in a
        // `[provenance]` table at the bottom — keeping it within the
        // file but out of the flat-key namespace (the params loader
        // rejects non-numeric top-level keys).
        for name in all_param_names {
            let value = if let Some(spec) = if2_params.iter().find(|p| p.name == *name) {
                // The clean-eval score's θ for estimated params, as the
                // run-root final_params.toml writes.
                chain_score
                    .map(|s| s.theta[spec.index])
                    .unwrap_or_else(|| result.mle[spec.index])
            } else if let Some(&idx) = compiled.param_index.get(name.as_str()) {
                base_params[idx]
            } else {
                0.0
            };
            writeln!(f, "{} = {}", name, format_param_value(value)).unwrap();
        }
        if let Some(s) = chain_score {
            writeln!(f).unwrap();
            writeln!(f, "[provenance]").unwrap();
            writeln!(f, "loglik = {:.6}", s.loglik).unwrap();
            writeln!(f, "se = {:.6}", s.se).unwrap();
            writeln!(f, "chain = {}", chain).unwrap();
        }
        files.put(&format!("{}/final_params.toml", chain.dir_name()), &f)?;
    }
    Ok(())
}

/// The name of chain `chain`'s streamed IF2 parameter trace.
fn parameter_traces_file(chain: ChainIndex) -> String {
    format!("{}/parameter_traces.tsv", chain.dir_name())
}

/// Write the run's `chain_evaluations.tsv` — the per-chain clean-eval
/// score table. Schema:
/// `chain\tloglik\tse\treplicate_ess\tn_collapsed\tn_failed\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\t<param_1>\t<param_2>\t…`
/// with one header line + N data rows (one per chain) in chain-id
/// order. Each row reports the chain's IF2 final-iteration θ̂
/// re-scored with M high-particle PF replicates and combined via the
/// configured `combine` mode (logmeanexp by default).
///
/// `ess_min_step` is `-1` when no observations were scored (filter
/// failed); `n_neg_inf_incr` counts observation steps whose
/// log-likelihood increment was −∞.
pub fn write_clean_eval_tsv(
    files: &dyn super::output::RunWriter,
    outcome: &loglik_eval::LoglikEvalOutcome,
    if2_params: &[EstimatedParam],
) -> Result<(), String> {
    use std::io::Write;
    let mut f: Vec<u8> = Vec::new();
    writeln!(f, "# {}", crate::version::VERSION_SHORT).unwrap();
    write!(f, "chain\tloglik\tse\treplicate_ess\tn_collapsed\tn_failed\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr").unwrap();
    for spec in if2_params { write!(f, "\t{}", spec.name).unwrap(); }
    writeln!(f).unwrap();
    for s in &outcome.per_chain {
        let ess_min_step_str = s.filter_stats.ess_min_step
            .map(|i| i.to_string()).unwrap_or_else(|| "-1".into());
        let rep_ess_str = s.replicate_ess
            .map(|e| format!("{e:.2}")).unwrap_or_default();
        write!(f, "{}\t{:.6}\t{:.6}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{}\t{}",
            s.chain_id, s.loglik, s.se,
            rep_ess_str, s.n_collapsed, s.n_failed,
            s.filter_stats.ess_mean, s.filter_stats.ess_min,
            ess_min_step_str, s.filter_stats.n_neg_inf_increments).unwrap();
        for spec in if2_params {
            write!(f, "\t{}", s.theta[spec.index]).unwrap(); // `{}` round-trips the f64
        }
        writeln!(f).unwrap();
    }
    files.put("chain_evaluations.tsv", &f)
}

/// Write the run's `final_params.toml` at the method root, capturing the
/// overall clean-eval winner across all chains. Mirrors the per-chain
/// TOML schema but identifies which chain produced it.
pub fn write_run_root_final_params(
    files: &dyn super::output::RunWriter,
    outcome: &loglik_eval::LoglikEvalOutcome,
    if2_params: &[EstimatedParam],
    all_param_names: &[String],
    base_params: &[f64],
    compiled: &CompiledModel,
) -> Result<(), String> {
    use std::io::Write;
    let s = &outcome.per_chain[outcome.overall_winner_idx];
    let mut f: Vec<u8> = Vec::new();
    writeln!(f, "# {}", crate::version::VERSION_SHORT).unwrap();
    writeln!(f, "# winner: chain={}", s.chain_id).unwrap();
    writeln!(f, "# loglik = {:.2} ± {:.2} (clean-eval re-score of IF2 final-iter mean)",
        s.loglik, s.se).unwrap();
    writeln!(f).unwrap();
    // Top-level keys are parameters only — keeps the file loadable via
    // the standard params loader. Clean-eval metadata lives in the
    // `[provenance]` table at the bottom.
    for name in all_param_names {
        let value = if let Some(spec) = if2_params.iter().find(|p| p.name == *name) {
            s.theta[spec.index]
        } else if let Some(&idx) = compiled.param_index.get(name.as_str()) {
            base_params[idx]
        } else {
            0.0
        };
        writeln!(f, "{} = {}", name, format_param_value(value)).unwrap();
    }
    writeln!(f).unwrap();
    writeln!(f, "[provenance]").unwrap();
    writeln!(f, "loglik = {:.6}", s.loglik).unwrap();
    writeln!(f, "se = {:.6}", s.se).unwrap();
    writeln!(f, "chain = {}", s.chain_id).unwrap();
    files.put("final_params.toml", &f)
}

/// Format a parameter value with appropriate precision.
/// Shared by chain output and provenance output.
pub fn format_param_value(v: f64) -> String {
    if v.abs() < 1e-6 && v != 0.0 {
        format!("{:.8e}", v)
    } else if v == v.floor() && v.abs() < 1e15 {
        format!("{:.1}", v)
    } else {
        let s = format!("{:.10}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Write diagnostics.tsv: per-iteration loglik for all chains. Not the
/// method's findings, which are `fit::write_diagnostics`'s `diagnostics.json`.
pub fn write_iteration_trace(files: &dyn super::output::RunWriter, results: &[(usize, IF2Result)]) -> Result<(), String> {
    use std::io::Write;
    let mut f: Vec<u8> = Vec::new();
    writeln!(f, "# {}", crate::version::VERSION_SHORT).unwrap();
    writeln!(f, "chain\titeration\tloglik\tif2_perturbed_loglik").unwrap();
    for (chain_id, result) in results {
        for it in &result.iterations {
            let loglik_str = if it.loglik.is_finite() { format!("{:.2}", it.loglik) } else { "NA".into() };
            writeln!(f, "{}\t{}\t{}\t{:.2}", ChainIndex(*chain_id), it.iteration, loglik_str, it.if2_perturbed_loglik).unwrap();
        }
    }
    files.put("diagnostics.tsv", &f)
}

/// Collect every parameter value (estimated + fixed) for MLE output.
pub fn collect_all_params(
    mle: &[f64],
    if2_params: &[EstimatedParam],
    model: &ir::Model,
    base_params: &[f64],
    compiled: &CompiledModel,
) -> std::collections::BTreeMap<String, f64> {
    // BTreeMap, not HashMap: this map is serialized into
    // `fit_state.toml` and the params TOMLs, whose byte layout must be a
    // function of their contents alone.
    let mut params = std::collections::BTreeMap::new();
    for p in &model.parameters {
        let idx = compiled.param_index.get(p.name.as_str()).copied().unwrap();
        let value = if let Some(spec) = if2_params.iter().find(|s| s.name == p.name) {
            mle[spec.index]
        } else {
            base_params[idx]
        };
        params.insert(p.name.clone(), value);
    }
    params
}

/// Resolve the prior for a parameter using the precedence chain:
///
///   1. fit.toml `[estimate.<name>.prior]` (typed `ir::PriorDist`;
///      override for sensitivity analysis)
///   2. model IR parameter.prior (from `~` syntax in .camdl)
///   3. `Prior::Fixed(Density::Flat)` (improper uniform, the fallback)
///
/// Returns the prior and a string describing the source (for logging).
pub fn resolve_prior(
    name: &str,
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    model: &ir::Model,
) -> (Prior, &'static str) {
    use super::config_v2::EstimatePriorSpec;
    // 1. fit.toml override, in three shapes: a distribution
    //    (`Prior::from_ir(pd)`), uniform over the bounds, and an explicit
    //    flat opt-in (source "flat (explicit)"). The explicit flat and the
    //    tier-3 fallback below are distinguished in provenance so reviewers
    //    can audit the user's intent: an explicit flat prior was chosen, a
    //    fallback flat prior is a warning.
    if let Some(est) = estimate.get(name) {
        if let Some(ref spec) = est.prior {
            match spec {
                EstimatePriorSpec::Dist(pd) => {
                    return (Prior::from_ir(pd), "fit.toml");
                }
                EstimatePriorSpec::UniformOverBounds { .. } => {
                    // Uniform over the parameter's bounds (fit.toml `bounds`,
                    // else the model's `in [lo, hi]`). If neither supplies
                    // bounds, fall through to the default — the fit-path
                    // validator (validate_prior_transform_compat) reports the
                    // missing bounds precisely.
                    let resolved = est.bounds.or_else(|| model.parameters.iter()
                        .find(|p| p.name == name).and_then(resolved_bounds));
                    if let Some((lower, upper)) = resolved {
                        return (Prior::Fixed(Density::Uniform { lower, upper }), "fit.toml");
                    }
                }
                EstimatePriorSpec::Flat { .. } => {
                    return (Prior::Fixed(Density::Flat), "flat (explicit)");
                }
            }
        }
    }
    // 2. model IR
    if let Some(ir_param) = model.parameters.iter().find(|p| p.name == name) {
        if let Some(pd) = ir_param.prior_dist() {
            return (Prior::from_ir(pd), "model");
        }
        // Hierarchical priors carry expression-valued args; wrap them
        // verbatim — evaluation at each MCMC step resolves references
        // against current hyperparameter values.
        if let Some(hp) = ir_param.hierarchical() {
            return (Prior::from_hierarchical_ir(hp), "model (hierarchical)");
        }
    }
    // 3. fallback. Reached only on the profile path; `camdl fit run`'s
    //    `validate_priors_present` rejects before we get here.
    (Prior::Fixed(Density::Flat), "flat (default)")
}

/// Validate each estimated parameter's resolved prior against its
/// effective domain: the domain must
/// lie within the prior family's support, or the prior is zero on part of
/// the domain — a wall by another route.
///
///   log_normal, gamma, exponential, half_normal — domain ⊆ [0, ∞)
///   beta                                        — domain ⊆ [0, 1]
///   log_uniform(L, U), uniform(L, U)            — domain ⊆ [L, U]
///   normal, flat                                — any domain
///   truncated_normal                            — its truncation equals the box
///
/// Every density reads the logarithms of θ it needs from the transform's
/// coordinate, so any map is exact inside the support.
///
/// `fit run` calls this for each problem before any method runs, so the
/// user sees an error and not a miscalibrated posterior.
pub fn validate_prior_transform_compat(
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    model: &ir::Model,
) -> Result<(), String> {
    for name in estimate.keys() {
        // Build the same Transform the engine will use.
        let ir_param = match model.parameters.iter().find(|p| p.name == *name) {
            Some(p) => p,
            None => continue,
        };
        // `prior = { uniform = {} }` is uniform over the parameter's bounds;
        // it needs bounds from *some* source. Catch the missing-bounds case
        // here (resolve_prior can only fall back to flat — it has no Result).
        if matches!(estimate.get(name).and_then(|e| e.prior.as_ref()),
                    Some(super::config_v2::EstimatePriorSpec::UniformOverBounds { .. }))
            && estimate.get(name).and_then(|e| e.bounds).is_none()
            && resolved_bounds(ir_param).is_none()
        {
            return Err(format!(
                "parameter '{}': prior = {{ uniform = {{}} }} is uniform over the \
                 parameter's bounds, but none are declared — add `in [lo, hi]` in the \
                 model or `bounds = [lo, hi]` to `[estimate.{}]`.", name, name));
        }

        // The support rule: the
        // effective domain must lie within the prior family's support. A
        // prior that is zero on part of the domain is a wall by another
        // route. The domain is the one the engine maps onto, built from the
        // fit box ([`build_if2_params_from_specs`]).
        let fit_bounds = estimate.get(name).and_then(|e| e.bounds);
        let search_box = resolve_search_box(name, fit_bounds, ir_param)?;
        let transform = derive_transform_with_bounds(estimated_kind(ir_param)?, search_box)
            .map_err(|e| format!("estimate.{name}: {e}"))?;
        let (prior, source) = resolve_prior(name, estimate, model);
        let (lo, hi) = transform.bounds();
        let (slo, shi) = prior.support();
        let is_truncated_normal = matches!(&prior, Prior::Fixed(Density::TruncatedNormal { .. }));
        if !is_truncated_normal && (lo < slo || hi > shi) {
            let show = |x: f64| if x.is_infinite() {
                if x > 0.0 { "∞".to_string() } else { "−∞".to_string() }
            } else { format!("{x}") };
            return Err(format!(
                "parameter '{name}': the {} prior puts its mass on [{}, {}], but {name} is \
                 searched over [{}, {}], which reaches outside it, so the prior density is \
                 zero on part of the search region. Narrow the bounds to lie within [{}, {}], \
                 or choose a prior whose support covers them.\n  (prior source: {source})",
                prior.kind_str(), show(slo), show(shi), show(lo), show(hi), show(slo), show(shi)));
        }
        // truncated_normal is a natural-scale Gaussian truncated to the
        // parameter's bounds. Invariant: the truncation support must equal the
        // parameter's resolved inference bounds, else the prior truncates to one
        // interval while the search box and transform use another (a silent
        // disagreement). Only fixed priors can be truncated_normal
        // (HierarchicalKind has no truncated_normal variant). The DSL bakes the
        // bounds equal from `in [lo,hi]`; this guards the fit.toml path (explicit
        // 4-field) and the case where fit.toml overrides `bounds` away from a
        // model-declared truncated_normal's support.
        if let Prior::Fixed(Density::TruncatedNormal { lower, upper, .. }) = &prior {
            let resolved = estimate.get(name)
                .and_then(|e| e.bounds)
                .or_else(|| resolved_bounds(ir_param));
            match resolved {
                None => return Err(format!(
                    "parameter '{}': truncated_normal prior requires bounds, but none \
                     are declared (model `in [lo, hi]` or fit.toml `bounds`).", name)),
                Some((lo, hi)) => {
                    if (lower - lo).abs() > 1e-9 || (upper - hi).abs() > 1e-9 {
                        return Err(format!(
                            "parameter '{}': truncated_normal truncation [{}, {}] must \
                             equal the parameter's inference bounds [{}, {}] — the \
                             prior's support and the search box must be the same \
                             interval. The model `~ truncated_normal(mean, sd)` form \
                             reads the bounds from `in [lo, hi]` automatically; in \
                             fit.toml set the prior's lower/upper to match `bounds`.",
                            name, lower, upper, lo, hi));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Validate optional per-parameter start boxes (`[estimate.<p>] starts = [lo, hi]`):
/// each box must be finite with `lo < hi` and lie inside the parameter's
/// resolved search bounds (gh#1452).
pub fn validate_start_boxes(
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    model: &ir::Model,
) -> Result<(), String> {
    let show = |x: f64| {
        if x.is_infinite() {
            if x > 0.0 { "∞".to_string() } else { "−∞".to_string() }
        } else {
            format!("{x}")
        }
    };
    for (name, spec) in estimate {
        let Some((s_lo, s_hi)) = spec.starts else { continue };
        if !s_lo.is_finite() || !s_hi.is_finite() || s_lo >= s_hi {
            return Err(format!(
                "parameter '{name}': [estimate.{name}] starts = [{s_lo}, {s_hi}] must be a finite \
                 interval with lower < upper."
            ));
        }
        let Some(ir_param) = model.parameters.iter().find(|p| p.name == *name) else {
            continue;
        };
        let (b_lo, b_hi) = resolve_search_box(name, spec.bounds, ir_param)?;
        if s_lo < b_lo || s_hi > b_hi {
            return Err(format!(
                "parameter '{name}': [estimate.{name}] starts = [{s_lo}, {s_hi}] reaches outside \
                 resolved bounds [{}, {}]. Narrow `starts` to lie within [{}, {}], or widen \
                 the bounds.",
                show(b_lo),
                show(b_hi),
                show(b_lo),
                show(b_hi),
            ));
        }
    }
    Ok(())
}

/// Build start-drawing [`EstimatedParam`] specs from the search-domain
/// `base_specs` and `[estimate.<p>] starts = [lo, hi]` overrides. Parameters
/// without `starts` keep their search-domain transform; parameters with
/// `starts` receive a transform derived from their start box and declared kind
/// (so positive parameters with `lo > 0` draw on the log scale under `lhs` and
/// `uniform_unconstrained`), while the search itself keeps `base_specs`.
pub fn build_start_draw_specs(
    base_specs: &[EstimatedParam],
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    model: &ir::Model,
) -> Result<Vec<EstimatedParam>, String> {
    validate_start_boxes(estimate, model)?;
    let mut out = Vec::with_capacity(base_specs.len());
    for spec in base_specs {
        if let Some((s_lo, s_hi)) = estimate.get(&spec.name).and_then(|e| e.starts) {
            let ir_param = model
                .parameters
                .iter()
                .find(|p| p.name == spec.name)
                .ok_or_else(|| format!("parameter '{}' not in model", spec.name))?;
            let transform = derive_transform_with_bounds(estimated_kind(ir_param)?, (s_lo, s_hi))
                .map_err(|e| format!("estimate.{}.starts: {e}", spec.name))?;
            out.push(EstimatedParam { transform, ..spec.clone() });
        } else {
            out.push(spec.clone());
        }
    }
    Ok(out)
}

/// Fraction of a fixed prior's probability mass cut off by resolved bounds
/// above which `fit run` warns at startup (gh#1452).
pub const PRIOR_TRUNCATION_WARN_THRESHOLD: f64 = 0.05;

/// Startup warnings when a parameter's resolved inference bounds truncate more
/// than [`PRIOR_TRUNCATION_WARN_THRESHOLD`] (5%) of a fixed prior's mass.
///
/// Only meaningful when the fit actually reads priors (Bayesian samplers or
/// `starts = "from_prior"`). Each warning names the parameter, the prior
/// family, the resolved bounds, and the percentage cut off below `lo` and above
/// `hi` so a user who put a search box into `bounds` or the model's `in [lo, hi]`
/// notices the unintended prior truncation before sampling begins.
pub fn prior_truncation_warnings(
    estimate: &indexmap::IndexMap<String, super::config_v2::EstimateSpecV2>,
    model: &ir::Model,
) -> Vec<String> {
    let show = |x: f64| {
        if x.is_infinite() {
            if x > 0.0 { "∞".to_string() } else { "−∞".to_string() }
        } else {
            format!("{x}")
        }
    };
    let mut warnings = Vec::new();
    for name in estimate.keys() {
        let Some(ir_param) = model.parameters.iter().find(|p| p.name == *name) else {
            continue;
        };
        let fit_bounds = estimate.get(name).and_then(|e| e.bounds);
        let Ok(search_box) = resolve_search_box(name, fit_bounds, ir_param) else {
            continue;
        };
        let Ok(kind) = estimated_kind(ir_param) else {
            continue;
        };
        let Ok(transform) = derive_transform_with_bounds(kind, search_box) else {
            continue;
        };
        let (lo, hi) = transform.bounds();
        let (prior, source) = resolve_prior(name, estimate, model);
        // `truncated_normal` explicitly declares truncation to the bounds.
        if matches!(&prior, Prior::Fixed(Density::TruncatedNormal { .. })) {
            continue;
        }
        let Some((below, above)) = prior.truncated_mass(lo, hi) else {
            continue;
        };
        let total = (below + above).min(1.0);
        if total > PRIOR_TRUNCATION_WARN_THRESHOLD {
            warnings.push(format!(
                "parameter '{name}': bounds [{}, {}] cut off {:.1}% of the {} prior's mass \
                 ({:.1}% below {}, {:.1}% above {}; prior source: {source}). \
                 A model `in [lo, hi]` or fit.toml `bounds` truncates the prior; \
                 widen the bounds (or use `[estimate.{name}] starts = [lo, hi]` for a start box \
                 without a search wall).",
                show(lo),
                show(hi),
                total * 100.0,
                prior.kind_str(),
                below * 100.0,
                show(lo),
                above * 100.0,
                show(hi),
            ));
        }
    }
    warnings
}

#[cfg(test)]
mod tests {
    use super::*;
    use score::convergence::RHAT_REPORT_THRESHOLD;

    // ── gh#513: the preflight table must report the realised starts ─────

    fn spec_at(name: &str, initial: f64) -> EstimatedParam {
        EstimatedParam {
            name: name.to_string(), index: 0, initial,
            transform: sim::inference::types::Transform::Identity,
        }
    }

    /// With no per-chain override every chain runs from the config, so that is
    /// what the table should show — and nothing "differs".
    #[test]
    fn preflight_reports_the_config_when_there_is_no_per_chain_override() {
        let base = vec![spec_at("beta", 0.3)];
        let (shown, differ) = preflight_specs(&base, None);
        assert_eq!(shown[0].initial, 0.3);
        assert!(!differ);
        // An empty per-chain vector is the same case, not a panic.
        let empty: Vec<Vec<EstimatedParam>> = Vec::new();
        let (shown, differ) = preflight_specs(&base, Some(&empty));
        assert_eq!(shown[0].initial, 0.3);
        assert!(!differ);
    }

    /// The bug: the config said one thing and the chains did another. The
    /// table must follow the chains.
    #[test]
    fn preflight_reports_the_chain_start_not_the_config() {
        let base = vec![spec_at("beta", 0.3)];          // never run
        let chains = vec![vec![spec_at("beta", 0.9)]];  // what chain 1 uses
        let (shown, differ) = preflight_specs(&base, Some(&chains));
        assert_eq!(shown[0].initial, 0.9,
            "the table must report the realised chain start, not config \
             .estimated_params — reporting 0.3 here is gh#513");
        assert!(!differ, "one chain cannot differ from itself");
    }

    /// Multi-chain: report chain 1, and say so when the others start elsewhere
    /// (the caller renders that as a header note pointing at chain_starts.tsv).
    #[test]
    fn preflight_flags_when_chains_start_at_different_points() {
        let base = vec![spec_at("beta", 0.3)];
        let spread = vec![
            vec![spec_at("beta", 0.3)],
            vec![spec_at("beta", 0.7)],
        ];
        let (shown, differ) = preflight_specs(&base, Some(&spread));
        assert_eq!(shown[0].initial, 0.3, "chain 1 is the one reported");
        assert!(differ, "chain 2 starts elsewhere — the header must say so");

        // All chains identical (init = single with an override present):
        // no note, because there is nothing the single row hides.
        let same = vec![
            vec![spec_at("beta", 0.3)],
            vec![spec_at("beta", 0.3)],
        ];
        let (_, differ) = preflight_specs(&base, Some(&same));
        assert!(!differ);
    }

    /// When in-run `IF2Result::final_loglik` disagrees with the clean-eval
    /// winner, `select_winner_summary` must follow clean-eval: a synthetic
    /// 2-chain run picks the higher-clean-ll chain even when the other has
    /// the higher in-run final_loglik. Since
    /// `run_chains_with_per_chain_params` requires a real PF, this tests the
    /// post-IF2 selection helper on a `LoglikEvalOutcome` constructed via
    /// `run_loglik_eval_with_scorer`. The synthetic IF2Results carry
    /// deliberately misleading `final_loglik` values; the helper must
    /// ignore them.
    #[test]
    fn winner_summary_follows_clean_eval_not_in_run_loglik() {
        use crate::fit::loglik_eval::run_loglik_eval_with_scorer;
        use crate::fit::config_v2::{LoglikEvalConfig, CombineMode};
        use sim::inference::if2::{IF2IterResult, IF2Result};

        // Two chains. Chain 0 has *higher* in-run final_loglik (the
        // misleading number); chain 1 has thetas the deterministic
        // scorer prefers. Clean-eval should pick chain 1.
        let mk_chain = |theta: f64, in_run_ll: f64| IF2Result {
            iterations: vec![IF2IterResult {
                iteration: 0,
                loglik: in_run_ll,
                if2_perturbed_loglik: in_run_ll,
                param_means: vec![theta],
                param_diag: vec![],
                n_dead_particles: 0,
                n_invalid_noise_particles: 0,
                n_low_ess_windows: 0,
                n_filtering_failures: 0,
                min_ess: f64::NAN,
            }],
            mle: vec![theta],
            final_loglik: in_run_ll,
            last_loglik: in_run_ll,
        };
        let results = vec![
            (0usize, mk_chain(0.5,  -10.0)), // misleading: best in-run
            (1usize, mk_chain(50.0, -200.0)),
        ];

        let scorer = |theta: &[f64], _: usize, _: u64| {
            // Clean PF prefers theta around 50.
            let ll = if theta[0] < 10.0 { -100.0 } else { -50.0 };
            Ok((ll, crate::fit::loglik_eval::FilterStats::failed()))
        };
        let cfg = LoglikEvalConfig {
            n_particles: 1, n_replicates: 4, combine: CombineMode::LogMeanExp,
        };
        let outcome = run_loglik_eval_with_scorer(&results, &cfg, 0, scorer).unwrap();

        let (best_chain, best_ll, best_se) = select_winner_summary(&outcome);
        assert_eq!(best_chain, ChainIndex(1),
            "clean-eval must pick chain 1 despite chain 0's higher in-run loglik");
        assert!((best_ll - (-50.0)).abs() < 1e-12);
        assert!(best_se.abs() < 1e-12, "deterministic scorer → SE = 0");
    }

    /// Verify that write_chain_outputs writes correct values for both
    /// estimated and fixed parameters. Regression test for bug where
    /// fixed params all got base_params[0] instead of their actual value.
    #[test]
    fn chain_output_fixed_params_correct() {
        use ir::{
            expr::{BinOpExpr, BinOpWrap, BinOp, Expr, ParamExpr, PopExpr},
            model::{Compartment, CompartmentKind, InitialConditions, OutputConfig, OutputSchedule, SimulationConfig},
            parameter::Parameter,
            transition::{Transition, StoichiometryEntry},
            Model,
        };

        // SIR model: beta (estimated), gamma (fixed), N0 (fixed)
        let model = Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "test".into(),
            version: "0.3".into(),
            time_unit: "days".into(),
            description: None, origin: None, origin_rata_die: None,
            compartments: vec![
                Compartment { name: "S".into(), kind: CompartmentKind::Integer },
                Compartment { name: "I".into(), kind: CompartmentKind::Integer },
                Compartment { name: "R".into(), kind: CompartmentKind::Integer },
            ],
            transitions: vec![
                Transition {
                    rate_state_grad: Default::default(),
                    name: "infection".into(),
                    stoichiometry: vec![StoichiometryEntry("S".into(), -1), StoichiometryEntry("I".into(), 1)],
                    rate: Expr::BinOp(BinOpWrap { bin_op: BinOpExpr {
                        op: BinOp::Mul,
                        left: Box::new(Expr::Param(ParamExpr { param: "beta".into() })),
                        right: Box::new(Expr::Pop(PopExpr { pop: "I".into() })),
                    }}),
                    metadata: None, draw_method: ir::transition::DrawMethod::Poisson,
                    rate_grad: Default::default(), lineage: None,
                },
                Transition {
                    rate_state_grad: Default::default(),
                    name: "recovery".into(),
                    stoichiometry: vec![StoichiometryEntry("I".into(), -1), StoichiometryEntry("R".into(), 1)],
                    rate: Expr::BinOp(BinOpWrap { bin_op: BinOpExpr {
                        op: BinOp::Mul,
                        left: Box::new(Expr::Param(ParamExpr { param: "gamma".into() })),
                        right: Box::new(Expr::Pop(PopExpr { pop: "I".into() })),
                    }}),
                    metadata: None, draw_method: ir::transition::DrawMethod::Poisson,
                    rate_grad: Default::default(), lineage: None,
                },
            ],
            noise_processes: vec![],
            ode_equations: vec![], time_functions: vec![], tables: vec![],
            interventions: vec![], observations: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: vec![
                Parameter { name: "beta".into(), value: ir::parameter::ParamValue::Estimated { init: Some(0.3), bounds: Some((0.01, 2.0)), prior: ir::parameter::PriorSpec::Flat }, param_kind: None, param_dim: None },
                Parameter { name: "gamma".into(), value: ir::parameter::ParamValue::Estimated { init: Some(0.1), bounds: Some((0.01, 1.0)), prior: ir::parameter::PriorSpec::Flat }, param_kind: None, param_dim: None },
                Parameter { name: "N0".into(), value: ir::parameter::ParamValue::Estimated { init: Some(1000.0), bounds: Some((100.0, 100000.0)), prior: ir::parameter::PriorSpec::Flat }, param_kind: None, param_dim: None },
            ],
            initial_conditions: InitialConditions::constants({
                let mut m = HashMap::new();
                m.insert("S".into(), 990.0);
                m.insert("I".into(), 10.0);
                m
            }),
            output: OutputConfig { times: OutputSchedule::AtTimes(vec![0.0, 80.0]), trajectory: true, observations: false },
            simulation: SimulationConfig { t_start: 0.0, t_end: 80.0, dt: Some(1.0), rng_seed: Some(42), integrator: Default::default() , t_end_anchor: None, t_start_anchor: None },
            presets: vec![], model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        };

        let compiled = CompiledModel::new(model).unwrap();
        let base_params = compiled.default_params.clone();

        // beta is estimated, gamma and N0 are fixed
        let if2_params = vec![EstimatedParam {
            name: "beta".into(),
            index: compiled.param_index["beta"],
            initial: 0.3,
            transform: Transform::for_domain(0.01, 2.0, true).expect("domain"),
        }];

        // Fake chain result: MLE has beta=0.5
        let mut mle = base_params.clone();
        mle[compiled.param_index["beta"]] = 0.5;

        let results = vec![(0_usize, IF2Result {
            iterations: vec![],
            mle,
            final_loglik: -100.0,
            last_loglik: -100.0,
        })];

        let dir = std::env::temp_dir().join("camdl_test_chain_output");
        let _ = std::fs::remove_dir_all(&dir);

        let param_names: Vec<String> = vec!["beta".into(), "gamma".into(), "N0".into()];
        write_chain_outputs(
            &crate::fit::output::DirWriter::new(&dir), &results, &if2_params,
            &param_names, &base_params, &compiled, None,
        ).unwrap();

        // Read back and verify
        let content = std::fs::read_to_string(dir.join("chain_0/final_params.toml")).unwrap();
        let parsed: HashMap<String, f64> = content.lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .filter_map(|l| {
                let mut parts = l.splitn(2, '=');
                let k = parts.next()?.trim().to_string();
                let v: f64 = parts.next()?.trim().parse().ok()?;
                Some((k, v))
            })
            .collect();

        assert_eq!(parsed["beta"], 0.5, "estimated param should be MLE value");
        assert_eq!(parsed["gamma"], 0.1, "fixed param gamma should be 0.1, not base_params[0]");
        assert_eq!(parsed["N0"], 1000.0, "fixed param N0 should be 1000.0, not base_params[0]");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Clean-eval TSV emission. Schema is
    /// `chain\tloglik\tse\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\t<param...>`
    /// with one header line + N data rows (one per chain), in chain-id
    /// order. Verified for N=2. ESS columns reflect synthetic
    /// `FilterStats::failed()` (NaN ess_mean/min, -1 step).
    #[test]
    fn clean_eval_tsv_schema_and_rows() {
        use crate::fit::loglik_eval::{ChainScore, LoglikEvalOutcome, FilterStats};

        let outcome = LoglikEvalOutcome {
            per_chain: vec![
                ChainScore {
                    chain_id: ChainIndex(0),
                    theta: vec![0.10, 0.20],
                    loglik: -100.0, se: 0.5,
                    replicate_ess: Some(3.5), n_collapsed: 0, n_failed: 0,
                    filter_stats: FilterStats::failed(),
                },
                ChainScore {
                    chain_id: ChainIndex(1),
                    theta: vec![0.30, 0.40],
                    loglik: -50.0, se: 0.4,
                    replicate_ess: Some(3.8), n_collapsed: 0, n_failed: 0,
                    filter_stats: FilterStats::failed(),
                },
            ],
            overall_winner_idx: 1,
        };

        let mk_param = |name: &str, idx: usize| EstimatedParam {
            name: name.into(), index: idx, initial: 0.0,
            transform: Transform::Identity,
        };
        let if2_params = vec![mk_param("beta", 0), mk_param("gamma", 1)];

        let dir = std::env::temp_dir().join("camdl_test_clean_eval_tsv");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        write_clean_eval_tsv(&crate::fit::output::DirWriter::new(&dir), &outcome, &if2_params).unwrap();

        let content = std::fs::read_to_string(dir.join("chain_evaluations.tsv")).unwrap();
        let lines: Vec<&str> = content.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(lines.len(), 1 + 2, "1 header + 2 chain rows");
        assert_eq!(lines[0],
            "chain\tloglik\tse\treplicate_ess\tn_collapsed\tn_failed\tess_mean\tess_min\tess_min_step\tn_neg_inf_incr\tbeta\tgamma");
        assert!(lines[1].starts_with("0\t-100.000000\t0.500000"),
            "chain 0 prefix: {}", lines[1]);
        // Params use shortest round-trippable Display (gh#266), not fixed
        // `{:.6}` — so a small-magnitude param can't be truncated to 0.
        assert!(lines[1].ends_with("\t0.1\t0.2"),
            "chain 0 param suffix: {}", lines[1]);
        assert!(lines[2].starts_with("1\t-50.000000\t0.400000"),
            "chain 2 prefix: {}", lines[2]);
        assert!(lines[2].ends_with("\t0.3\t0.4"),
            "chain 2 param suffix: {}", lines[2]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The run-root `final_params.toml` names the overall winner chain and
    /// writes the winner's θ̂ for estimated params (here chain 1's theta,
    /// not chain 0's).
    #[test]
    fn run_root_final_params_uses_overall_winner() {
        use crate::fit::loglik_eval::{ChainScore, LoglikEvalOutcome, FilterStats};

        let outcome = LoglikEvalOutcome {
            per_chain: vec![
                ChainScore { chain_id: ChainIndex(0), theta: vec![0.10], loglik: -100.0, se: 0.3,
                    replicate_ess: None, n_collapsed: 0, n_failed: 0,
                    filter_stats: FilterStats::failed() },
                ChainScore { chain_id: ChainIndex(1), theta: vec![0.42], loglik: -50.0, se: 0.2,
                    replicate_ess: None, n_collapsed: 0, n_failed: 0,
                    filter_stats: FilterStats::failed() },
            ],
            overall_winner_idx: 1,
        };

        use ir::{
            model::{Compartment, CompartmentKind, InitialConditions, OutputConfig,
                    OutputSchedule, SimulationConfig},
            parameter::Parameter,
        };

        let if2_params = vec![EstimatedParam {
            name: "beta".into(), index: 0, initial: 0.0,
            transform: Transform::Identity,
        }];

        // Minimal compiled stand-in. The writer only reads
        // `compiled.param_index` for *fixed* params; here every name in
        // `param_names` is in `if2_params`, so the lookup never fires.
        // Compartments are required because CompiledModel::new validates
        // them, but the simulation isn't run.
        let model = ir::Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "t".into(), version: "0.3".into(), time_unit: "days".into(),
            description: None, origin: None, origin_rata_die: None,
            compartments: vec![
                Compartment { name: "S".into(), kind: CompartmentKind::Integer },
            ],
            transitions: vec![], noise_processes: vec![], ode_equations: vec![],
            time_functions: vec![], tables: vec![], interventions: vec![],
            observations: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: vec![Parameter { name: "beta".into(), value: ir::parameter::ParamValue::Estimated { init: Some(0.0), bounds: Some((0.0, 10.0)), prior: ir::parameter::PriorSpec::Flat }, param_kind: None, param_dim: None }],
            initial_conditions: InitialConditions::constants({
                let mut m = HashMap::new(); m.insert("S".into(), 100.0); m
            }),
            output: OutputConfig {
                times: OutputSchedule::AtTimes(vec![0.0, 1.0]),
                trajectory: true, observations: false,
            },
            simulation: SimulationConfig {
                t_start: 0.0, t_end: 1.0,
                dt: Some(1.0), rng_seed: Some(42),
                integrator: Default::default(),
                t_end_anchor: None, t_start_anchor: None,
            },
            presets: vec![], model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        };
        let compiled = CompiledModel::new(model).unwrap();

        let dir = std::env::temp_dir().join("camdl_test_run_root_final");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let param_names = vec!["beta".to_string()];
        write_run_root_final_params(
            &crate::fit::output::DirWriter::new(&dir), &outcome, &if2_params,
            &param_names, &[0.0], &compiled,
        ).unwrap();

        let content = std::fs::read_to_string(dir.join("final_params.toml")).unwrap();
        // Header records overall winner chain.
        assert!(content.contains("# winner: chain=1"),
            "header missing or wrong: {}", content);
        // Provenance is under the [provenance] table: top-level keys
        // are parameters only so the file is loadable via the standard
        // params loader (GH #17).
        assert!(content.contains("[provenance]"),
            "expected [provenance] table; got: {}", content);
        assert!(content.contains("chain = 1"));
        // The estimated-param value is the overall winner's θ (0.42),
        // not chain 0's 0.10.
        assert!(content.contains("beta = 0.42"),
            "expected beta = 0.42 (winner's θ); got: {}", content);

        // Schema invariant: top-level keys are parameters (numeric)
        // only — provenance metadata lives under [provenance] so the
        // standard params loader doesn't reject the file (GH #17).
        let parsed: toml::Value = toml::from_str(&content)
            .expect("final_params.toml must parse as TOML");
        let top = parsed.as_table().unwrap();
        for (k, v) in top {
            if k == "provenance" { continue; }
            assert!(v.as_float().is_some() || v.as_integer().is_some(),
                "top-level key `{}` is `{:?}`, must be numeric (param) — \
                 metadata belongs under [provenance]", k, v);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression for GH #17: `final_params.toml` (run-root) must be
    /// loadable by the standard params loader. A string-typed metadata key
    /// at the top level is rejected by `load_params_toml` with `expected a
    /// number or table section, got String("…")`; the writer keeps all
    /// metadata under a `[provenance]` table, which the loader skips. This
    /// asserts loadability and correct parameter values, both of which
    /// "rerun pfilter at the reported MLE" workflows require.
    #[test]
    fn final_params_toml_is_loadable_by_params_loader() {
        use crate::fit::loglik_eval::{ChainScore, LoglikEvalOutcome, FilterStats};
        use ir::{
            model::{Compartment, CompartmentKind, InitialConditions, OutputConfig,
                    OutputSchedule, SimulationConfig},
            parameter::Parameter,
        };

        let outcome = LoglikEvalOutcome {
            per_chain: vec![
                ChainScore { chain_id: ChainIndex(5), theta: vec![87.668938],
                    loglik: -6235.11, se: 2.19,
                    replicate_ess: None, n_collapsed: 0, n_failed: 0,
                    filter_stats: FilterStats::failed() },
            ],
            overall_winner_idx: 0,
        };
        let if2_params = vec![EstimatedParam {
            name: "R0".into(), index: 0, initial: 0.0,
            transform: Transform::Identity,
        }];
        let model = ir::Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "t".into(), version: "0.3".into(), time_unit: "days".into(),
            description: None, origin: None, origin_rata_die: None,
            compartments: vec![
                Compartment { name: "S".into(), kind: CompartmentKind::Integer },
            ],
            transitions: vec![], noise_processes: vec![], ode_equations: vec![],
            time_functions: vec![], tables: vec![], interventions: vec![],
            observations: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: vec![Parameter { name: "R0".into(), value: ir::parameter::ParamValue::Estimated { init: Some(0.0), bounds: Some((1.0, 200.0)), prior: ir::parameter::PriorSpec::Flat }, param_kind: None, param_dim: None }],
            initial_conditions: InitialConditions::constants({
                let mut m = HashMap::new(); m.insert("S".into(), 100.0); m
            }),
            output: OutputConfig {
                times: OutputSchedule::AtTimes(vec![0.0, 1.0]),
                trajectory: true, observations: false,
            },
            simulation: SimulationConfig {
                t_start: 0.0, t_end: 1.0,
                dt: Some(1.0), rng_seed: Some(42),
                integrator: Default::default(),
                t_end_anchor: None, t_start_anchor: None,
            },
            presets: vec![], model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        };
        let compiled = CompiledModel::new(model).unwrap();

        let dir = std::env::temp_dir().join("camdl_test_final_params_loadable");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("final_params.toml");

        write_run_root_final_params(
            &crate::fit::output::DirWriter::new(&dir), &outcome, &if2_params,
            &["R0".to_string()], &[0.0], &compiled,
        ).unwrap();

        // The actual contract: load_params_toml must return Ok and
        // surface R0 as the clean-eval winner's value.
        let loaded = crate::util::load_params_toml(path.to_str().unwrap())
            .expect("final_params.toml must be loadable via load_params_toml \
                     (GH #17). If this errored with `expected a number or \
                     table section, got String(...)`, a top-level string \
                     metadata key has leaked back into the writer.");
        let r0 = loaded.get("R0").copied()
            .expect("R0 must be present after load");
        assert!((r0 - 87.668938).abs() < 1e-6,
            "loaded R0 must equal clean-eval winner θ̂; got {}", r0);

        // Provenance keys are not in the parameter map
        // (the loader skips the [provenance] section).
        assert!(!loaded.contains_key("winning_candidate_label"));
        assert!(!loaded.contains_key("loglik"));
        assert!(!loaded.contains_key("se"));
        assert!(!loaded.contains_key("chain"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression for GH #16 (silent-wrong-answer): `winner_theta`
    /// returns the clean-eval θ̂ of the winning chain, read from
    /// `loglik_eval`, and not the `IF2Result.mle` of `best_chain`. When the
    /// two were read from different places, `mle_params.toml` and
    /// `final_params.toml` silently disagreed. The fixture gives `.mle` a
    /// value different from the clean-eval θ̂ so the test can tell which
    /// one `winner_theta` read.
    #[test]
    fn winner_theta_picks_clean_eval_winner_not_if2_argmax() {
        use crate::fit::loglik_eval::{ChainScore, LoglikEvalOutcome, FilterStats};

        // IF2 results whose `.mle` differs from the clean-eval θ̂ below.
        let if2_chain0 = sim::inference::if2::IF2Result {
            mle: vec![0.10, 0.20],
            final_loglik: -100.0,
            last_loglik: -100.0,
            iterations: vec![],
        };
        let if2_chain1 = sim::inference::if2::IF2Result {
            mle: vec![0.30, 0.40],   // what reading `best_chain`'s `.mle` returns
            final_loglik: -50.0,
            last_loglik: -50.0,
            iterations: vec![],
        };

        // Chain 1's clean-eval θ̂ ([0.31, 0.41]) differs from its IF2 .mle
        // ([0.30, 0.40]); that difference is what the test discriminates.
        let loglik_eval = LoglikEvalOutcome {
            per_chain: vec![
                ChainScore { chain_id: ChainIndex(0), theta: vec![0.10, 0.20],
                    loglik: -110.0, se: 0.5, replicate_ess: None, n_collapsed: 0, n_failed: 0,
                    filter_stats: FilterStats::failed() },
                ChainScore { chain_id: ChainIndex(1), theta: vec![0.31, 0.41],
                    loglik: -49.0,  se: 0.4, replicate_ess: None, n_collapsed: 0, n_failed: 0,
                    filter_stats: FilterStats::failed() },
            ],
            overall_winner_idx: 1,
        };

        let mut chain_agreement = HashMap::new();
        chain_agreement.insert("beta".to_string(),  1.05);
        chain_agreement.insert("gamma".to_string(), 1.06);
        let cr = ChainResults {
            results: vec![(0, if2_chain0), (1, if2_chain1)],
            skipped: Vec::new(),
            best_chain: ChainIndex(1),
            best_loglik: -49.0,
            chain_agreement,
            loglik_eval,
        };

        let theta = cr.winner_theta();
        assert_eq!(theta, &[0.31, 0.41],
            "winner_theta must return clean-eval winner θ̂ \
             (= chain 1's final-iter mean [0.31, 0.41]), NOT chain 1's \
             IF2Result.mle ([0.30, 0.40]). If this fails, \
             mle_params.toml will diverge from final_params.toml — \
             the GH #16 silent-wrong-answer is back.");

        // For reference: what `&best.mle` of best_chain returns.
        let best = &cr.results.iter().find(|(id, _)| ChainIndex(*id) == cr.best_chain).unwrap().1;
        assert_eq!(&best.mle, &vec![0.30, 0.40],
            "sanity: chain 1's IF2 mle is [0.30, 0.40] (different \
             from clean-eval winner [0.31, 0.41]) — this is what \
             makes the test discriminate.");
        assert_ne!(theta, best.mle.as_slice(),
            "winner_theta and best.mle must differ in this fixture, \
             else the test isn't catching the bug class");
    }

    /// gh#972: `chain_eval_ids` is written to `fit_state.toml` and printed
    /// by `fit summary` as the chain column of the per-chain loglik-eval
    /// table, so it must be the chain number that names `chain_N/` and the
    /// `best ll=… (chain N)` line, not the row's position. Chain 1 was dropped, so the ids are not a contiguous run
    /// and the per_chain order is scrambled — position-based labels and a
    /// missing sort would both fail too.
    #[test]
    fn chain_eval_ids_are_the_chain_numbers_every_artifact_uses() {
        use crate::fit::loglik_eval::{ChainScore, LoglikEvalOutcome, FilterStats};
        let score = |chain_id: usize, loglik: f64| ChainScore {
            chain_id: ChainIndex(chain_id), theta: vec![0.1], loglik, se: 0.1,
            replicate_ess: None, n_collapsed: 0, n_failed: 0,
            filter_stats: FilterStats::failed(),
        };
        let cr = ChainResults {
            results: vec![],
            skipped: vec![(1, "PF degenerate".into())],
            best_chain: ChainIndex(2),
            best_loglik: -40.0,
            chain_agreement: HashMap::new(),
            loglik_eval: LoglikEvalOutcome {
                per_chain: vec![score(2, -40.0), score(0, -45.0)],
                overall_winner_idx: 0,
            },
        };
        assert_eq!(cr.chain_eval_ids(), vec![ChainIndex(0), ChainIndex(2)],
            "chains 0 and 2 ran; chain 1 was dropped, and the ids say so (gh#990)");
        assert_eq!(cr.chain_eval_logliks(), vec![-45.0, -40.0],
            "logliks stay parallel to the ids");
    }

    /// resolve_prior precedence chain: fit.toml override → model IR → Flat.
    #[test]
    fn resolve_prior_precedence_chain() {
        use ir::parameter::{Parameter, PriorDist, LogNormalPrior, NormalPrior};
        use crate::fit::config_v2::EstimateSpecV2;
        use indexmap::IndexMap;

        let beta_with_ir_prior = Parameter { name: "beta".into(), value: ir::parameter::ParamValue::Estimated { init: None, bounds: Some((0.01, 2.0)), prior: ir::parameter::PriorSpec::Dist(PriorDist::LogNormal(LogNormalPrior { mu: -1.0, sigma: 0.5 })) }, param_kind: None, param_dim: None };
        let gamma_no_prior = Parameter { name: "gamma".into(), value: ir::parameter::ParamValue::Estimated { init: None, bounds: Some((0.05, 1.0)), prior: ir::parameter::PriorSpec::Flat }, param_kind: None, param_dim: None };
        let model = ir::Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "t".into(), version: "0.3".into(), time_unit: "days".into(),
            description: None, origin: None, origin_rata_die: None,
            compartments: vec![], transitions: vec![], noise_processes: vec![], ode_equations: vec![],
            time_functions: vec![], tables: vec![], interventions: vec![], observations: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: vec![beta_with_ir_prior, gamma_no_prior],
            initial_conditions: ir::model::InitialConditions::default(),
            output: ir::model::OutputConfig {
                times: ir::model::OutputSchedule::AtTimes(vec![]),
                trajectory: true, observations: false,
            },
            simulation: ir::model::SimulationConfig {
                t_start: 0.0, t_end: 1.0,
                dt: None, rng_seed: None,
                integrator: Default::default(),
                t_end_anchor: None, t_start_anchor: None,
            },
            presets: vec![], model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        };

        let est_with_normal = |name: &str, mean: f64, sd: f64| {
            let mut m: IndexMap<String, EstimateSpecV2> = IndexMap::new();
            m.insert(name.to_string(), EstimateSpecV2 {
                bounds: Some((0.01, 2.0)), 
                prior: Some(crate::fit::config_v2::EstimatePriorSpec::Dist(
                    PriorDist::Normal(NormalPrior { mean, sd }))),
                start: None,
                starts: None,
            });
            m
        };

        // (1) fit.toml override beats IR prior
        let estimate_override = est_with_normal("beta", 0.3, 0.1);
        let (p, src) = resolve_prior("beta", &estimate_override, &model);
        assert_eq!(src, "fit.toml", "fit.toml override should take precedence");
        match p {
            Prior::Fixed(Density::Normal { mean, sd }) => {
                assert!((mean - 0.3).abs() < 1e-9);
                assert!((sd - 0.1).abs() < 1e-9);
            }
            other => panic!("expected Normal from fit.toml, got {:?}", other),
        }

        // (2) IR prior used when fit.toml has no override
        let estimate_empty: IndexMap<String, EstimateSpecV2> = IndexMap::new();
        let (p, src) = resolve_prior("beta", &estimate_empty, &model);
        assert_eq!(src, "model", "model IR prior should apply when fit.toml is silent");
        match p {
            Prior::Fixed(Density::TransformedNormal { mean, sd }) => {
                // LogNormal(mu=-1.0, sigma=0.5) in IR → TransformedNormal on log scale
                assert!((mean - (-1.0)).abs() < 1e-9);
                assert!((sd - 0.5).abs() < 1e-9);
            }
            other => panic!("expected TransformedNormal from IR LogNormal, got {:?}", other),
        }

        // (3) Flat fallback when neither fit.toml nor IR provide a prior
        let (p, src) = resolve_prior("gamma", &estimate_empty, &model);
        assert_eq!(src, "flat (default)");
        assert!(matches!(p, Prior::Fixed(Density::Flat)));
    }

    /// Minimal single-parameter model for transform-compat tests.
    #[cfg(test)]
    fn model_with_param(p: ir::parameter::Parameter) -> ir::Model {
        ir::Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "t".into(), version: "0.3".into(), time_unit: "days".into(),
            description: None, origin: None, origin_rata_die: None,
            compartments: vec![], transitions: vec![], noise_processes: vec![], ode_equations: vec![],
            time_functions: vec![], tables: vec![], interventions: vec![], observations: vec![],
            bindings: vec![], per_eval_bindings: vec![], parameters: vec![p],
            initial_conditions: ir::model::InitialConditions::default(),
            output: ir::model::OutputConfig {
                times: ir::model::OutputSchedule::AtTimes(vec![]),
                trajectory: true, observations: false,
            },
            simulation: ir::model::SimulationConfig {
                t_start: 0.0, t_end: 1.0,
                dt: None, rng_seed: None, integrator: Default::default(),
                t_end_anchor: None, t_start_anchor: None,
            },
            presets: vec![], model_structure: None, balance: None,
            identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        }
    }

    /// gh#155: `prior = { uniform = {} }` resolves to a concrete
    /// Uniform over the parameter's bounds (fit.toml `bounds`, else model
    /// `in [lo,hi]`), tagged as a fit.toml source; with no bounds anywhere
    /// the compat validator reports it precisely.
    #[test]
    fn uniform_over_bounds_resolves_to_uniform() {
        use ir::parameter::{Parameter, ParamValue, PriorSpec, ParamKind};
        use crate::fit::config_v2::{EstimateSpecV2, EstimatePriorSpec, UniformOverBoundsMarker};
        use indexmap::IndexMap;

        // Param with no model bounds — bounds come from fit.toml.
        let p = Parameter {
            name: "beta".into(),
            value: ParamValue::Estimated {
                init: None, bounds: None, prior: PriorSpec::Flat },
            param_kind: Some(ParamKind::Rate), param_dim: None,
        };
        let model = model_with_param(p);
        let mut est: IndexMap<String, EstimateSpecV2> = IndexMap::new();
        est.insert("beta".into(), EstimateSpecV2 {
            bounds: Some((0.05, 1.0)), 
            prior: Some(EstimatePriorSpec::UniformOverBounds {
                uniform: UniformOverBoundsMarker {} }),
            start: None,
            starts: None });

        let (prior, src) = resolve_prior("beta", &est, &model);
        match prior {
            Prior::Fixed(Density::Uniform { lower, upper }) => {
                assert_eq!(lower, 0.05);
                assert_eq!(upper, 1.0);
            }
            other => panic!("uniform = {{}} should resolve to Uniform over bounds, got {:?}", other),
        }
        assert_eq!(src, "fit.toml", "uniform-over-bounds is a fit.toml-sourced prior");
        // With bounds present the compat check passes.
        assert!(validate_prior_transform_compat(&est, &model).is_ok());

        // Strip the bounds → the validator must reject (nothing to be uniform over).
        est.get_mut("beta").unwrap().bounds = None;
        let err = validate_prior_transform_compat(&est, &model).unwrap_err();
        assert!(err.contains("uniform") && err.contains("bounds"),
            "missing-bounds uniform = {{}} must be rejected with a bounds hint: {}", err);
    }

    /// The support rule for log_uniform(L, U): the effective domain must lie
    /// within [L, U]. Inside it any map is exact, because the density reads
    /// ln θ from the transform's coordinate (gh#155), so the check is on the
    /// support and not on the transform.
    #[test]
    fn log_uniform_requires_its_support() {
        use ir::parameter::{Parameter, ParamValue, PriorSpec, PriorDist, LogUniformPrior,
            ParamKind};
        use crate::fit::config_v2::EstimateSpecV2;
        use indexmap::IndexMap;

        let p = Parameter {
            name: "kappa".into(),
            value: ParamValue::Estimated {
                init: None, bounds: Some((1e-5, 1e-2)),
                prior: PriorSpec::Dist(PriorDist::LogUniform(
                    LogUniformPrior { lower: 1e-5, upper: 1e-2 })),
            },
            param_kind: Some(ParamKind::Rate), param_dim: None,
        };
        let model = model_with_param(p);
        let mut est: IndexMap<String, EstimateSpecV2> = IndexMap::new();
        est.insert("kappa".into(), EstimateSpecV2 {
            bounds: Some((1e-5, 1e-2)), prior: None,
            start: None, starts: None });

        // A rate (→ LogInterval) and a real (→ Interval) on the prior's own
        // box are both within its support.
        assert!(validate_prior_transform_compat(&est, &model).is_ok(),
            "log_uniform on a rate boxed to its support must validate");
        let mut real = model.clone();
        real.parameters[0].param_kind = Some(ParamKind::Real);
        validate_prior_transform_compat(&est, &real)
            .expect("log_uniform on a real boxed to its support must validate");

        // A box reaching outside [L, U] is refused, naming the support.
        let mut wide = model.clone();
        wide.parameters[0].value = ParamValue::Estimated {
            init: None, bounds: Some((1e-6, 1e-2)),
            prior: PriorSpec::Dist(PriorDist::LogUniform(
                LogUniformPrior { lower: 1e-5, upper: 1e-2 })),
        };
        est.get_mut("kappa").unwrap().bounds = Some((1e-6, 1e-2));
        let err = validate_prior_transform_compat(&est, &wide).unwrap_err();
        assert!(err.contains("log_uniform") && err.contains("[0.00001, 0.01]"),
            "error must name log_uniform and its support: {}", err);
    }

    /// truncated_normal's truncation support must equal the parameter's
    /// inference bounds (the prior support and the search box are the same
    /// interval). The fit.toml 4-field form can disagree; the guard catches it.
    #[test]
    fn truncated_normal_bounds_must_match_inference_bounds() {
        use ir::parameter::{Parameter, ParamValue, PriorSpec, ParamKind};
        use crate::fit::config_v2::{EstimateSpecV2, EstimatePriorSpec};
        use ir::parameter::{PriorDist, TruncatedNormalPrior};
        use indexmap::IndexMap;

        let p = Parameter {
            name: "take".into(),
            value: ParamValue::Estimated {
                init: None, bounds: Some((0.3, 1.0)),
                prior: PriorSpec::Flat },
            param_kind: Some(ParamKind::Probability), param_dim: None,
        };
        let model = model_with_param(p);
        let est_tn = |lo: f64, hi: f64, blo: f64, bhi: f64| {
            let mut m: IndexMap<String, EstimateSpecV2> = IndexMap::new();
            m.insert("take".into(), EstimateSpecV2 {
                bounds: Some((blo, bhi)), 
                prior: Some(EstimatePriorSpec::Dist(PriorDist::TruncatedNormal(
                    TruncatedNormalPrior { mean: 0.7, sd: 0.2, lower: lo, upper: hi }))),
                start: None, starts: None });
            m
        };

        // Truncation == bounds → ok.
        assert!(validate_prior_transform_compat(&est_tn(0.3, 1.0, 0.3, 1.0), &model).is_ok(),
            "matching truncation and bounds must validate");
        // Truncation ≠ bounds → rejected.
        let err = validate_prior_transform_compat(&est_tn(0.3, 0.9, 0.3, 1.0), &model).unwrap_err();
        assert!(err.contains("truncated_normal") && err.contains("must equal"),
            "error must explain the truncation/bounds disagreement: {}", err);
    }

    // ── IC-free inference: config validation ────────────────────────────

    /// A minimal v2 `fit.toml` over the `seir_observations` golden IR, with
    /// `ic_free` and I0's `initial_state` perturbation entry set
    /// independently so the tests below can build all four combinations.
    /// The tests' `perturb_only_at_t0` names refer to that entry.
    fn ic_free_fixture(dir: &std::path::Path, ic_free: bool, perturb_t0: bool)
        -> super::super::config_v2::Problem
    {
        ic_free_fit(dir, ic_free, perturb_t0).0
    }

    /// An IF2 config over `fit`: its resolved steps, and the build.
    fn build_if2(
        fit: &super::super::config_v2::Problem,
        if2: &super::super::config_v2::Algorithm,
    ) -> Result<FitRunConfig, String> {
        let (model, _) = crate::util::load_ir(fit.compiled_model().unwrap()).unwrap();
        let method = super::super::config_v2::Method {
            algorithm: if2.clone(),
            starts: None,
            reparameterizations: Vec::new(),
        };
        let steps = crate::fit::steps::resolve_for(&method, fit, &model)?;
        FitRunConfig::build(fit, Some(if2), &steps, 1, 100, 1, 0.5, 50, 1, false)
    }

    /// [`ic_free_fixture`]'s problem and its IF2 method, whose
    /// `[method.perturbation]` declares I0 `initial_state` when `perturb_t0`.
    fn ic_free_fit(dir: &std::path::Path, ic_free: bool, perturb_t0: bool)
        -> (super::super::config_v2::Problem, super::super::config_v2::Algorithm)
    {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let ir_path = format!(
            "{}/../../../ocaml/golden/seir_observations.ir.json", manifest);
        let data_path = dir.join("obs.tsv");
        std::fs::write(&data_path,
            "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();
        let perturb_t0_line =
            if perturb_t0 { "[method.perturbation]\nI0 = { initial_state = true }\n" } else { "" };
        let fit_toml_path = dir.join("fit.toml");
        let toml_src = format!(r#"
store = "{}"
ic_free = {}

[model]
camdl = "{}"

[data.observations]
weekly_cases = "{}"

[estimate.I0]
bounds = [1, 1000]
start  = 5

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
beta     = 0.1

[method]
algorithm     = "if2"
backend     = "chain_binomial"
chains     = 1
particles  = 100
iterations = 1
cooling    = 0.5
{}
[config]
dt = 1.0
"#, dir.display(), ic_free, ir_path, data_path.display(), perturb_t0_line);
        std::fs::write(&fit_toml_path, toml_src).unwrap();
        let config = super::super::config_v2::FitConfig::load(&fit_toml_path.to_string_lossy())
            .expect("v2 fit.toml parse");
        let algorithm = config.inference.method.expect("the fixture's method").algorithm;
        (config.problem, algorithm)
    }

    /// The one dt rule (`crate::dt_rule`): a model that declares
    /// `simulate { dt = … }` is integrated at that step by every method built
    /// on `FitRunConfig` — IF2, PGAS, PMMH and pfilter all read
    /// `if2_config.dt` / `smc_config().dt` — whatever the config's (defaulted
    /// or agreeing) `[config] dt` says. A model with no declared step keeps
    /// the config's.
    #[test]
    fn a_models_declared_dt_is_the_step_every_method_runs_at() {
        let dir = ic_free_test_dir("model_dt");
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let golden = format!("{manifest}/../../../ocaml/golden/seir_observations.ir.json");
        let mut ir: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&golden).unwrap()).unwrap();
        ir["model"]["simulation"]["dt"] = serde_json::json!(7.0);
        let ir_path = dir.join("seir_dt7.ir.json");
        std::fs::write(&ir_path, ir.to_string()).unwrap();
        let fit = ic_free_fixture(&dir, false, false);
        let mut with_dt = fit.clone();
        with_dt.model.camdl = ir_path.to_string_lossy().into_owned();
        let config = FitRunConfig::build(&with_dt, None, &crate::fit::steps::ResolvedSteps::None, 1, 100, 1, 0.5, 50, 1, false)
            .expect("builds");
        assert_eq!(config.if2_config.dt, 7.0, "the model's declared step");
        assert_eq!(config.smc_config().dt, 7.0);
        let config = FitRunConfig::build(&fit, None, &crate::fit::steps::ResolvedSteps::None, 1, 100, 1, 0.5, 50, 1, false).unwrap();
        assert_eq!(config.if2_config.dt, 1.0, "no declared step: the config's");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A method runs the model its problem's identity names: with the
    /// stored compile's digest set, the model `compiled_ir` loads is refused
    /// unless it has that digest, and accepted when it does.
    #[test]
    fn a_fit_runs_only_the_stored_compile_its_problem_names() {
        let dir = ic_free_test_dir("stored_compile");
        let mut fit = ic_free_fixture(&dir, false, false);
        let (model, _) = crate::util::load_ir(fit.compiled_model().unwrap()).unwrap();
        fit.compiled_digest = Some(crate::camdl_store::model_part_digest(&model));
        assert!(resolve_fit_parameters(&fit, 1).is_ok(), "the stored compile itself runs");
        let mut other = model.clone();
        other.simulation.dt = Some(other.simulation.dt.unwrap_or(1.0) * 2.0);
        fit.compiled_digest = Some(crate::camdl_store::model_part_digest(&other));
        let err = match resolve_fit_parameters(&fit, 1) {
            Ok(_) => panic!("a model other than the stored compile must be refused"),
            Err(e) => e,
        };
        assert!(err.contains("is not the stored compiled model"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn ic_free_test_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "camdl_icfree_{}_{}_{}", tag, std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// ic_free=true with no `initial_state` entry and no `init {}` law → build
    /// errors with a message naming the fix.
    #[test]
    fn ic_free_true_requires_perturb_only_at_t0() {
        let dir = ic_free_test_dir("requires_ivp");
        let fit = ic_free_fixture(&dir, true, false);
        let err = match FitRunConfig::build(&fit, None, &crate::fit::steps::ResolvedSteps::None, 1, 100, 1, 0.5, 50, 1, false) {
            Ok(_)  => panic!("ic_free=true + no perturb_only_at_t0 must error"),
            Err(e) => e,
        };
        assert!(err.contains("ic_free") && err.contains("initial_state"),
            "error must name both ic_free and initial_state: {}", err);
        assert!(err.contains("I0 = { initial_state = true }"),
            "error should include a copy-pasteable example: {}", err);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// ic_free=true with an `initial_state` entry → build succeeds and
    /// config.ic_free is propagated.
    #[test]
    fn ic_free_true_with_perturb_only_at_t0_succeeds() {
        let dir = ic_free_test_dir("with_ivp");
        let (fit, if2) = ic_free_fit(&dir, true, true);
        let config = build_if2(&fit, &if2)
            .expect("ic_free=true + perturb_only_at_t0 must build");
        assert!(config.ic_free, "FitRunConfig.ic_free must be true");
        // The SMCConfig view also carries the flag — that's what reaches
        // the PF / IF2 loop.
        assert!(config.smc_config().skip_first_obs_from_loglik,
            "smc_config() must thread ic_free into skip_first_obs_from_loglik");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// gh#747: the method's `binomial` reaches the filter config every PMMH,
    /// IF2 and PFilter evaluation is built from (`smc_config()`, and IF2's own
    /// `if2_config`). A build with no method in hand runs no method's filter
    /// and stays BTPE.
    #[test]
    fn the_methods_binomial_sampler_reaches_the_filter_config() {
        use sim::rng::BinomialAlgorithm::{Btpe, Btrs};
        let dir = ic_free_test_dir("binomial");
        let fit = ic_free_fixture(&dir, false, false);
        let pmmh: super::super::config_v2::Algorithm = toml::from_str(
            "algorithm = \"pmmh\"\nbackend = \"chain_binomial\"\nchains = 1\n\
             particles = 10\niterations = 1\nbinomial = \"btrs\"\n").unwrap();
        let (model, _) = crate::util::load_ir(fit.compiled_model().unwrap()).unwrap();
        let method = super::super::config_v2::Method {
            algorithm: pmmh.clone(),
            starts: None,
            reparameterizations: Vec::new(),
        };
        let steps = crate::fit::steps::resolve_for(&method, &fit, &model).expect("resolves");
        let config = FitRunConfig::build(&fit, Some(&pmmh), &steps, 1, 10, 1, 0.5, 50, 1, false)
            .expect("builds");
        assert_eq!(config.smc_config().binomial, Btrs, "smc_config() must carry the method's sampler");
        assert_eq!(config.if2_config.binomial, Btrs, "if2_config must carry the method's sampler");
        let none = FitRunConfig::build(&fit, None, &crate::fit::steps::ResolvedSteps::None, 1, 10, 1, 0.5, 50, 1, false).expect("builds");
        assert_eq!(none.smc_config().binomial, Btpe);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// ic_free=true with an `initial_state` entry but the first observation a
    /// hole (`NA`) → build errors: there is no y₁ to condition on, so ic_free
    /// would silently degenerate to no initial-state conditioning. The
    /// per-particle-variation precondition is satisfied here, so only the
    /// missing-y₁ guard can fire.
    #[test]
    fn ic_free_with_missing_first_obs_is_rejected() {
        let dir = ic_free_test_dir("first_na");
        let fit = ic_free_fixture(&dir, true, true); // passes the per-particle-variation check
        // Overwrite the data so the first observation (t=7) is a hole. build()
        // loads the data fresh, so it sees this holed series.
        std::fs::write(dir.join("obs.tsv"),
            "time\tweekly_cases\n7\tNA\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();
        let err = match FitRunConfig::build(&fit, None, &crate::fit::steps::ResolvedSteps::None, 1, 100, 1, 0.5, 50, 1, false) {
            Ok(_) => panic!("ic_free=true + a missing first observation must error"),
            Err(e) => e,
        };
        assert!(err.contains("nothing to condition on"),
            "error must name the missing-y₁ cause, not the perturb_only_at_t0 precondition: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// ic_free absent (default false) → build succeeds with no
    /// `initial_state` entry, and the SMCConfig view reports ic_free=false.
    /// The flag defaults to off, so a fit.toml that does not set it does not
    /// drop y₁.
    #[test]
    fn ic_free_default_off_does_not_require_perturb_only_at_t0() {
        let dir = ic_free_test_dir("default_off");
        let fit = ic_free_fixture(&dir, false, false);
        let config = FitRunConfig::build(&fit, None, &crate::fit::steps::ResolvedSteps::None, 1, 100, 1, 0.5, 50, 1, false)
            .expect("ic_free=false + no perturb_only_at_t0 must build");
        assert!(!config.ic_free);
        assert!(!config.smc_config().skip_first_obs_from_loglik);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A `[method.perturbation]` SD is in z, the coordinate IF2 perturbs in:
    /// the step an IF2 run's engine receives (`IF2Config::steps`) is the
    /// written value itself, with the timing `initial_state` names.
    #[test]
    fn an_if2_run_receives_its_written_perturbation_as_written() {
        let dir = ic_free_test_dir("written_z");
        let (fit, if2) = ic_free_fit(&dir, false, true);
        let written = sim::inference::types::ZSd::new(0.174).unwrap();
        let if2 = match if2 {
            super::super::config_v2::Algorithm::IF2 { mut perturbation, backend, chains, particles, iterations,
                cooling, cooling_target_iters, loglik_eval, gate, dt_check, binomial } => {
                perturbation.get_mut("I0").expect("I0's entry").as_scalar_mut().expect("scalar").sd = Some(written);
                super::super::config_v2::Algorithm::IF2 { perturbation, backend, chains, particles, iterations,
                    cooling, cooling_target_iters, loglik_eval, gate, dt_check, binomial }
            }
            other => panic!("the fixture is IF2: {other:?}"),
        };
        let config = build_if2(&fit, &if2).expect("builds");
        let i0 = config.estimated_params.iter().position(|p| p.name == "I0").expect("I0");
        let If2Step::Single(perturbation) = config.if2_config.steps[i0] else {
            panic!("I0 is in no simplex group: {:?}", config.if2_config.steps[i0])
        };
        assert_eq!(perturbation.sd.get().to_bits(), written.get().to_bits(),
            "the engine's step for I0 is {}, not the written {}", perturbation.sd.get(), written.get());
        assert_eq!(perturbation.at, PerturbAt::TimeZeroOnly);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The `initial_state` key must reach the step's timing — what
    /// IF2 reads to decide which parameters it skips at every
    /// observation (`if2.rs`, the inner perturbation loop). If the key stopped
    /// deserializing, or stopped being copied through `ParamSpec`, IF2 would
    /// silently perturb an initial-state parameter at every observation and
    /// the flag would be inert with no diagnostic.
    #[test]
    fn perturb_only_at_t0_key_reaches_the_estimated_param() {
        let dir = ic_free_test_dir("flag_reaches_param");
        let (fit, if2) = ic_free_fit(&dir, false, true);
        let config = build_if2(&fit, &if2).expect("fixture must build");
        let i0 = config.estimated_params.iter().position(|p| p.name == "I0")
            .expect("I0 is the fixture's only estimated parameter");
        assert!(matches!(config.if2_config.steps[i0], If2Step::Single(p) if p.at == PerturbAt::TimeZeroOnly),
            "`I0 = {{ initial_state = true }}` in [method.perturbation] must set the timing \
             of the step IF2 reads");

        // Negative control on the same builder: without the key the flag is
        // false, so the assertion above cannot pass by the field defaulting to
        // true or by every parameter being flagged.
        let dir2 = ic_free_test_dir("flag_absent");
        let (fit2, if2) = ic_free_fit(&dir2, false, false);
        let config2 = build_if2(&fit2, &if2).expect("fixture must build");
        assert!(config2.steps.initial_state_params().is_empty(),
            "no [method.perturbation] entry declares the key, so no param may carry it");
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&dir2).ok();
    }

    /// End-to-end pin: a parameter declared `initial_state` in fit.toml's
    /// `[method.perturbation]` lands in `FitState::initial_state_params`, and is gated by the Â
    /// check like any other estimate — an Â far above `a_thresh` fails it.
    ///
    /// The unit test in `gating.rs` starts from a hand-written FitState, so it
    /// cannot see a break in the TOML → `EstimatedParam` → FitState chain.
    /// This one spans that chain: it derives the name list with the same
    /// expression `fit/mod.rs` uses when it writes the scout's fit_state.
    #[test]
    fn perturb_only_at_t0_param_is_recorded_and_gated_by_the_a_check() {
        use crate::fit::gating::{check_scout_convergence, ScoutGateVerdict};
        use crate::fit::state::FitState;

        let dir = ic_free_test_dir("scout_exempt");
        let (fit, if2) = ic_free_fit(&dir, false, true);
        let config = build_if2(&fit, &if2).expect("fixture must build");

        let names: Vec<String> = config.steps.initial_state_params();
        assert_eq!(names, vec!["I0".to_string()],
            "the scout's fit_state must record I0 as perturb_only_at_t0");

        let mk_state = |t0_params: Vec<String>| FitState {
            method: "scout".into(),
            seed: 1,
            input_hash: None,
            camdl_version: None,
            best_loglik: -60.2,
            initial_loglik: f64::NEG_INFINITY,
            best_chain: ChainIndex(1),
            n_chains: 2,
            n_good_chains: None,
            start_values: Default::default(),
            loglik_type: Some(crate::fit::loglik::LoglikType::If2),
            acceptance_rate: None,
            // I0's Â is wildly above any threshold; beta's is fine.
            tail_chain_agreement: [("beta".to_string(), 1.00),
                                   ("I0".to_string(), 16.5)]
                .into_iter().collect(),
            initial_state_params: t0_params,
            chain_logliks: vec![-60.2, -60.5],
            chain_eval_logliks: vec![],
            chain_eval_ids: Vec::new(),
            chain_eval_ses: vec![],
            resolved_gate: None,
            resolved_loglik_eval: None,
            chain_init_source: None,
            chain_starts_kind: None,
            dt_check: None,
            pf_noise: None,
            optimizer_convergence: None,
            chain_loglik_agreement: None,
        };
        let gate = super::super::config_v2::GateConfig::default();
        for t0 in [names.clone(), vec![]] {
            assert!(matches!(check_scout_convergence(&mk_state(t0.clone()), &gate),
                             ScoutGateVerdict::Hard { .. }),
                "Â = 16.5 on I0 fails the check (declared t0: {t0:?})");
        }

        std::fs::remove_dir_all(&dir).ok();
    }
    /// pipeline that pgas.rs / pmmh.rs use to build the Prior vector.
    ///
    /// This is the integration counterpart to resolve_prior_precedence_chain
    /// (which uses a hand-constructed ir::Model). Regression guard for any
    /// serde field rename or IR<->compiler drift.
    #[test]
    fn resolve_prior_end_to_end_from_golden_ir() {
        // sir_priors golden has: beta~LogNormal, gamma~HalfNormal,
        // rho~Beta, N0~LogNormal, I0~Exponential.
        use crate::fit::config_v2::EstimateSpecV2;
        use indexmap::IndexMap;
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let ir_path = format!("{}/../../../ocaml/golden/sir_priors.ir.json", manifest);
        let (model, _) = crate::util::load_ir(&ir_path).expect("load golden");

        let empty: IndexMap<String, EstimateSpecV2> = IndexMap::new();

        // beta: LogNormal in IR → TransformedNormal at the Prior layer.
        let (p, src) = resolve_prior("beta", &empty, &model);
        assert_eq!(src, "model", "beta's IR prior should be picked up");
        match p {
            Prior::Fixed(Density::TransformedNormal { mean, sd }) => {
                assert!((mean - (-1.0)).abs() < 1e-9, "mean {}", mean);
                assert!((sd - 0.5).abs() < 1e-9, "sd {}", sd);
            }
            other => panic!("beta expected TransformedNormal, got {:?}", other),
        }

        // gamma: HalfNormal round-trip
        let (p, src) = resolve_prior("gamma", &empty, &model);
        assert_eq!(src, "model");
        assert!(matches!(p, Prior::Fixed(Density::HalfNormal { .. })), "gamma: {:?}", p);

        // rho: Beta round-trip
        let (p, src) = resolve_prior("rho", &empty, &model);
        assert_eq!(src, "model");
        match p {
            Prior::Fixed(Density::Beta { alpha, beta }) => {
                assert!((alpha - 2.0).abs() < 1e-9);
                assert!((beta - 5.0).abs() < 1e-9);
            }
            other => panic!("rho expected Beta, got {:?}", other),
        }

        // I0: Exponential round-trip
        let (p, src) = resolve_prior("I0", &empty, &model);
        assert_eq!(src, "model");
        assert!(matches!(p, Prior::Fixed(Density::Exponential { .. })), "I0: {:?}", p);
    }

    /// End-to-end: fit.toml [estimate] prior overrides the model IR prior.
    /// Same golden model, but fit.toml specifies a different distribution
    /// for beta — the override must win over what's in the .camdl.
    #[test]
    fn fit_toml_override_beats_golden_ir_prior() {
        use crate::fit::config_v2::EstimateSpecV2;
        use ir::parameter::{PriorDist, NormalPrior};
        use indexmap::IndexMap;
        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let ir_path = format!("{}/../../../ocaml/golden/sir_priors.ir.json", manifest);
        let (model, _) = crate::util::load_ir(&ir_path).expect("load golden");

        // Override beta with a much narrower normal prior; leave gamma alone.
        let mut estimate: IndexMap<String, EstimateSpecV2> = IndexMap::new();
        estimate.insert("beta".to_string(), EstimateSpecV2 {
            bounds: Some((0.01, 5.0)), 
            prior: Some(crate::fit::config_v2::EstimatePriorSpec::Dist(
                PriorDist::Normal(NormalPrior { mean: 0.25, sd: 0.05 }))),
            start: None,
            starts: None,
        });

        let (p, src) = resolve_prior("beta", &estimate, &model);
        assert_eq!(src, "fit.toml", "override should take precedence");
        match p {
            Prior::Fixed(Density::Normal { mean, sd }) => {
                assert_eq!(mean, 0.25); assert_eq!(sd, 0.05);
            }
            other => panic!("override should be Normal(0.25, 0.05), got {:?}", other),
        }

        // gamma is not overridden → still uses the IR's HalfNormal.
        let (p, src) = resolve_prior("gamma", &estimate, &model);
        assert_eq!(src, "model");
        assert!(matches!(p, Prior::Fixed(Density::HalfNormal { .. })));
    }

    /// fit.toml carries `prior` as `ir::PriorDist`; each variant must map
    /// onto the correct runtime `Prior` via `Prior::from_ir`.
    #[test]
    fn prior_dist_to_prior_maps_each_variant() {
        use ir::parameter::{
            PriorDist, LogNormalPrior, NormalPrior, BetaPrior, UniformPrior,
            HalfNormalPrior, GammaPrior, ExponentialPrior,
        };
        match Prior::from_ir(&PriorDist::LogNormal(LogNormalPrior { mu: 1.5, sigma: 0.4 })) {
            Prior::Fixed(Density::TransformedNormal { mean, sd }) => {
                assert_eq!(mean, 1.5); assert_eq!(sd, 0.4);
            }
            other => panic!("LogNormal: {:?}", other),
        }
        match Prior::from_ir(&PriorDist::Normal(NormalPrior { mean: 0.3, sd: 0.1 })) {
            Prior::Fixed(Density::Normal { mean, sd }) => {
                assert_eq!(mean, 0.3); assert_eq!(sd, 0.1);
            }
            other => panic!("Normal: {:?}", other),
        }
        match Prior::from_ir(&PriorDist::Beta(BetaPrior { alpha: 2.0, beta: 5.0 })) {
            Prior::Fixed(Density::Beta { alpha, beta }) => {
                assert_eq!(alpha, 2.0); assert_eq!(beta, 5.0);
            }
            other => panic!("Beta: {:?}", other),
        }
        // Uniform carries explicit bounds; it is never reduced to Flat.
        match Prior::from_ir(&PriorDist::Uniform(UniformPrior { lower: -1.0, upper: 2.0 })) {
            Prior::Fixed(Density::Uniform { lower, upper }) => {
                assert_eq!(lower, -1.0); assert_eq!(upper, 2.0);
            }
            other => panic!("Uniform: {:?}", other),
        }
        match Prior::from_ir(&PriorDist::HalfNormal(HalfNormalPrior { sigma: 0.3 })) {
            Prior::Fixed(Density::HalfNormal { sigma }) => assert_eq!(sigma, 0.3),
            other => panic!("HalfNormal: {:?}", other),
        }
        match Prior::from_ir(&PriorDist::Gamma(GammaPrior { shape: 3.0, rate: 0.5 })) {
            Prior::Fixed(Density::Gamma { shape, rate }) => {
                assert_eq!(shape, 3.0); assert_eq!(rate, 0.5);
            }
            other => panic!("Gamma: {:?}", other),
        }
        match Prior::from_ir(&PriorDist::Exponential(ExponentialPrior { rate: 2.5 })) {
            Prior::Fixed(Density::Exponential { rate }) => assert_eq!(rate, 2.5),
            other => panic!("Exponential: {:?}", other),
        }
    }

    /// gh#34: when [estimate] entry omits `start =`, the run-config
    /// builder fills in a value automatically: a transform-aware uniform
    /// draw within bounds (log-uniform when the map is log-spaced, linear
    /// otherwise), seeded by (run-seed, param-name). Verifies (i) build
    /// succeeds with no explicit start, where it would otherwise fail with
    /// "parameter 'foo' has no value", and (ii) the assigned value is inside
    /// `[estimate].bounds`.
    #[test]
    fn estimate_without_start_falls_back_within_bounds() {
        use crate::fit::config_v2::Problem;

        let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
        let ir_path = format!("{}/../../../ocaml/golden/seir_observations.ir.json", manifest);
        let data_dir = std::env::temp_dir().join(format!(
            "camdl_gh34_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&data_dir).unwrap();
        let data_path = data_dir.join("obs.tsv");
        std::fs::write(&data_path,
            "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();

        // beta has bounds [0.01, 0.5] and no `start =`. The fallback
        // is a log-uniform draw within (0.01, 0.5): beta is param_kind
        // = "rate" in the seir model, so derive_transform_with_bounds yields
        // `Transform::LogInterval` and the helper picks the log branch.
        let fit_toml_path = data_dir.join("fit.toml");
        let toml = format!(r#"
store = "{}"

[model]
camdl = "{}"

[data.observations]
weekly_cases = "{}"

[estimate.beta]
bounds = [0.01, 0.5]

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
I0       = 1

[method]
algorithm     = "if2"
backend     = "chain_binomial"
chains     = 1
particles  = 100
iterations = 1
cooling    = 0.5

[config]
dt = 1.0
"#, data_dir.display(), ir_path, data_path.display());
        std::fs::write(&fit_toml_path, &toml).unwrap();
        let fit = Problem::load(&fit_toml_path.to_string_lossy())
            .expect("v2 fit.toml parse");

        let config = FitRunConfig::build(
            &fit, None, &crate::fit::steps::ResolvedSteps::None,
            1, 100, 1, 0.5, 50, 1, false,
        ).expect("build must succeed without explicit start (gh#34)");

        let beta_idx = config.compiled.param_index.get("beta").copied()
            .expect("beta present");
        let beta = config.base_params[beta_idx];
        assert!(beta > 0.01 && beta < 0.5,
            "missing-start fallback should draw within bounds (0.01, 0.5) \
             — got {}", beta);

        // Determinism: rebuilding at the same seed must give the same
        // base_params[beta] (Transform-aware uniform draw is hashed
        // from (seed, param_name) — re-runs are reproducible).
        let config2 = FitRunConfig::build(
            &fit, None, &crate::fit::steps::ResolvedSteps::None,
            1, 100, 1, 0.5, 50, 1, false,
        ).expect("rebuild");
        assert_eq!(config2.base_params[beta_idx], beta,
            "fallback draw must be deterministic per (seed, name)");

        std::fs::remove_dir_all(&data_dir).ok();
    }

    // ── Fit-bounds plumbing (gh#42) ──────────────────────────────────
    //
    // `[estimate].bounds` in fit.toml must become the domain of the
    // parameter's transform: `EstimatedParam::bounds()`, read by the start
    // samplers, and the map IF2 keeps particles inside. Otherwise fit.toml
    // bounds would be advisory only, and the search would proceed over the
    // model-declared bounds even when the user tightened them.

    fn make_one_param_model(name: &str, lo: f64, hi: f64, kind: Option<ir::parameter::ParamKind>)
        -> (ir::Model, sim::CompiledModel)
    {
        use ir::{
            model::{Compartment, CompartmentKind, InitialConditions, OutputConfig,
                    OutputSchedule, SimulationConfig},
            parameter::Parameter,
        };
        let model = ir::Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "t".into(), version: "0.3".into(), time_unit: "days".into(),
            description: None, origin: None, origin_rata_die: None,
            compartments: vec![Compartment { name: "S".into(), kind: CompartmentKind::Integer }],
            transitions: vec![], noise_processes: vec![], ode_equations: vec![],
            time_functions: vec![], tables: vec![], interventions: vec![],
            observations: vec![],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: vec![Parameter { name: name.into(), value: ir::parameter::ParamValue::Estimated { init: Some((lo + hi) * 0.5), bounds: Some((lo, hi)), prior: ir::parameter::PriorSpec::Flat }, param_kind: kind, param_dim: None }],
            initial_conditions: InitialConditions::constants({
                let mut m = HashMap::new(); m.insert("S".into(), 1.0); m
            }),
            output: OutputConfig {
                times: OutputSchedule::AtTimes(vec![0.0, 1.0]),
                trajectory: true, observations: false,
            },
            simulation: SimulationConfig {
                t_start: 0.0, t_end: 1.0,
                dt: Some(1.0), rng_seed: Some(42),
                integrator: Default::default(),
                t_end_anchor: None, t_start_anchor: None,
            },
            presets: vec![], model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        };
        let compiled = sim::CompiledModel::new(model.clone()).expect("compile");
        (model, compiled)
    }

    #[test]
    fn fit_bounds_tighten_estimated_param_lower_upper() {
        let (model, compiled) = make_one_param_model("beta", 0.0, 1.0, Some(ir::parameter::ParamKind::Rate));
        let base_params = compiled.default_params.clone();
        let specs = vec![ParamSpec {
            name: "beta".into(),
            bounds: Some((0.1, 0.5)),  // tightened
        }];
        let result = build_if2_params_from_specs(&model, &compiled, &base_params, &specs)
            .expect("tightened bounds within model bounds is valid");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].bounds().0, 0.1, "EstimatedParam.lower must reflect fit bounds");
        assert_eq!(result[0].bounds().1, 0.5, "EstimatedParam.upper must reflect fit bounds");
    }

    #[test]
    fn fit_bounds_propagate_to_log_transform_clamp() {
        // The transform's domain is where IF2 keeps particles. If it
        // didn't track fit bounds, the inference would walk particles out
        // to model bounds even when the user tightened.
        let (model, compiled) = make_one_param_model("beta", 1e-5, 1.0, Some(ir::parameter::ParamKind::Rate));
        let base_params = compiled.default_params.clone();
        let specs = vec![ParamSpec {
            name: "beta".into(),
            bounds: Some((1e-3, 0.5)),
        }];
        let result = build_if2_params_from_specs(&model, &compiled, &base_params, &specs)
            .expect("ok");
        match &result[0].transform {
            Transform::LogInterval { lo, hi } => {
                assert_eq!(*lo, 1e-3, "the log-interval's lo must reflect fit bounds");
                assert_eq!(*hi, 0.5,  "the log-interval's hi must reflect fit bounds");
            }
            other => panic!("expected LogInterval on a rate-typed param, got {:?}", other),
        }
    }

    #[test]
    fn fit_bounds_outside_model_bounds_rejected() {
        // A fit must not loosen physical bounds the model declared.
        let (model, compiled) = make_one_param_model("beta", 0.0, 1.0, Some(ir::parameter::ParamKind::Rate));
        let base_params = compiled.default_params.clone();
        let specs = vec![ParamSpec {
            name: "beta".into(),
            bounds: Some((-0.5, 2.0)),  // wider than model — must reject
        }];
        let err = build_if2_params_from_specs(&model, &compiled, &base_params, &specs)
            .expect_err("fit bounds outside model bounds must error");
        assert!(err.contains("outside model bounds"),
            "error must mention the bounds violation, got: {}", err);
    }

    #[test]
    fn fit_bounds_none_falls_back_to_model_bounds() {
        // Profile / pfilter pass bounds: None — they should keep using
        // the model-declared bounds verbatim.
        let (model, compiled) = make_one_param_model("beta", 0.01, 2.0, Some(ir::parameter::ParamKind::Rate));
        let base_params = compiled.default_params.clone();
        let specs = vec![ParamSpec {
            name: "beta".into(),
            bounds: None,
        }];
        let result = build_if2_params_from_specs(&model, &compiled, &base_params, &specs)
            .expect("ok");
        assert_eq!(result[0].bounds().0, 0.01);
        assert_eq!(result[0].bounds().1, 2.0);
    }

    #[test]
    fn fit_bounds_propagate_to_rw_sd_auto_log_scale() {
        // The automatic step is the same in z for every log-interval box;
        // its natural-scale size at the start is what an explicit rw_sd is
        // compared against. What the test checks is that the *log-scale*
        // perturbation magnitude shrinks with tighter bounds — IF2 perturbs in
        // transformed space, so that's what governs how many steps it
        // takes to traverse the search box. (Natural-scale rw_sd isn't
        // directly comparable across bound widths because the midpoint
        // changes with the bounds.)
        let (model, compiled) = make_one_param_model("beta", 1e-6, 1.0, Some(ir::parameter::ParamKind::Rate));
        let base_params = compiled.default_params.clone();
        let wide = vec![ParamSpec {
            name: "beta".into(), bounds: None,  // model bounds [1e-6, 1.0]
        }];
        let tight = vec![ParamSpec {
            name: "beta".into(), bounds: Some((0.1, 0.5)),
        }];
        let r_wide  = build_if2_params_from_specs(&model, &compiled, &base_params, &wide).unwrap();
        let r_tight = build_if2_params_from_specs(&model, &compiled, &base_params, &tight).unwrap();
        // Convert each rw_sd back to log-scale by dividing by midpoint.
        let mid_wide  = (1e-6_f64 * 1.0).sqrt();
        let mid_tight = (0.1_f64 * 0.5).sqrt();
        let log_sd_wide  = r_wide[0].transform.natural_from_step(r_wide[0].transform.default_if2_step().unwrap(), mid_wide) / mid_wide;
        let log_sd_tight = r_tight[0].transform.natural_from_step(r_tight[0].transform.default_if2_step().unwrap(), mid_tight) / mid_tight;
        assert!(log_sd_tight < log_sd_wide,
            "tighter bounds must yield smaller log-scale rw_sd \
             (wide_log_sd={}, tight_log_sd={})", log_sd_wide, log_sd_tight);
    }

    // ── Bounded real/instant params honour fit bounds (gh#66) ────────
    //
    // `Transform::Identity` keeps nothing inside a box, so a bounded
    // real/instant param given it could random-walk arbitrarily far
    // outside its declared search bounds during IF2. When finite bounds
    // are present, the scaled logit (`Transform::Interval`) must be used
    // so IF2 perturbations stay in `[lo, hi]`, as for the other bounded
    // kinds. With no finite bounds, `Transform::Identity` is correct.

    #[test]
    fn real_param_with_bounds_gets_bounded_transform_not_none() {
        // A `real` param with finite fit bounds must not get
        // Transform::Identity (which lets IF2 escape the box). It must get
        // the scaled logit, which keeps it inside the search bounds.
        let (model, compiled) = make_one_param_model("tau", 0.0, 55.0, Some(ir::parameter::ParamKind::Real));
        let base_params = compiled.default_params.clone();
        let specs = vec![ParamSpec {
            name: "tau".into(),
            bounds: Some((0.0, 55.0)),
        }];
        let result = build_if2_params_from_specs(&model, &compiled, &base_params, &specs)
            .expect("ok");
        match &result[0].transform {
            Transform::Interval { lo, hi } => {
                assert_eq!(*lo, 0.0, "scaled-logit lo must track fit bounds");
                assert_eq!(*hi, 55.0, "scaled-logit hi must track fit bounds");
            }
            other => panic!(
                "bounded `real` must get a bounded (scaled-logit) transform, \
                 not {:?} — Transform::Identity lets IF2 escape the search box (gh#66)",
                other),
        }
    }

    #[test]
    fn instant_param_with_negative_bounds_gets_bounded_transform_not_none() {
        // `instant` is origin-relative and may be negative (a seed
        // before the anchor). The scaled-logit handles a negative lower
        // bound fine — it maps the whole [lo, hi] interval regardless of
        // sign — so a bounded `instant` must stay inside, not escape.
        let (model, compiled) = make_one_param_model("tau", -30.0, 30.0, Some(ir::parameter::ParamKind::Instant));
        let base_params = compiled.default_params.clone();
        let specs = vec![ParamSpec {
            name: "tau".into(),
            bounds: Some((-30.0, 30.0)),
        }];
        let result = build_if2_params_from_specs(&model, &compiled, &base_params, &specs)
            .expect("ok");
        match &result[0].transform {
            Transform::Interval { lo, hi } => {
                assert_eq!(*lo, -30.0, "scaled-logit lo must track fit bounds (negative ok)");
                assert_eq!(*hi, 30.0, "scaled-logit hi must track fit bounds");
            }
            other => panic!(
                "bounded `instant` must get a bounded transform, not {:?} (gh#66)",
                other),
        }
    }

    #[test]
    fn unbounded_real_param_stays_none() {
        // No finite bounds → there is no box to keep, so an
        // unconstrained real remains Transform::Identity.
        use ir::parameter::Parameter;
        let real_param = Parameter { name: "tau".into(), value: ir::parameter::ParamValue::Fixed { value: 0.0 }, param_kind: Some(ir::parameter::ParamKind::Real), param_dim: None };
        let instant_param = Parameter {
            param_kind: Some(ir::parameter::ParamKind::Instant), ..real_param.clone()
        };
        // (−∞, ∞) is the resolved box of a `real` or `instant` with no
        // bounds ([`default_search_box`]).
        let line = (f64::NEG_INFINITY, f64::INFINITY);
        let t_real = derive_transform_with_bounds(real_param.param_kind.unwrap(), line);
        let t_instant = derive_transform_with_bounds(instant_param.param_kind.unwrap(), line);
        assert!(matches!(t_real, Ok(Transform::Identity)),
            "unbounded real must stay None, got {:?}", t_real);
        assert!(matches!(t_instant, Ok(Transform::Identity)),
            "unbounded instant must stay None, got {:?}", t_instant);
    }

    // ── Every finite search box gets a transform that keeps it ───────
    //
    // `Transform::Identity` keeps nothing inside a box and a log map cannot
    // represent a negative value, so either one on a box that is finite at
    // both ends lets a sampler or IF2 put the parameter outside the box (or
    // never reach its negative part). The scaled logit maps `[lo, hi]`
    // whatever the sign of `lo`, so it is the transform for every such box.

    fn spec_for(name: &str, lo: f64, hi: f64) -> ParamSpec {
        ParamSpec {
            name: name.into(),  bounds: Some((lo, hi)),
        }
    }

    /// gh#967: a `duration` (a seasonal phase, say) whose box straddles zero
    /// must get the scaled logit; a log map would send a start of −20 to
    /// log(1e-300) = −690.
    #[test]
    fn duration_with_negative_lower_bound_gets_scaled_logit_not_log() {
        let (model, compiled) = make_one_param_model(
            "phi", -120.0, 120.0, Some(ir::parameter::ParamKind::Duration));
        let base = compiled.default_params.clone();
        let r = build_if2_params_from_specs(
            &model, &compiled, &base, &[spec_for("phi", -120.0, 120.0)]).expect("ok");
        assert!(matches!(r[0].transform, Transform::Interval { lo, hi } if lo == -120.0 && hi == 120.0),
            "a duration boxed to [-120, 120] must get the scaled logit, got {:?}", r[0].transform);
    }

    /// A `duration` box with 0 < lo keeps log geometry: the log-interval map.
    #[test]
    fn duration_with_nonnegative_box_keeps_log() {
        let (model, compiled) = make_one_param_model(
            "d", 1.0, 30.0, Some(ir::parameter::ParamKind::Duration));
        let base = compiled.default_params.clone();
        let r = build_if2_params_from_specs(
            &model, &compiled, &base, &[spec_for("d", 1.0, 30.0)]).expect("ok");
        assert_eq!(r[0].transform, Transform::LogInterval { lo: 1.0, hi: 30.0 });
    }

    /// A parameter whose IR records no kind has no known support, so
    /// estimating it is refused, naming the parameter, whatever its box.
    #[test]
    fn an_estimated_parameter_without_a_kind_is_refused() {
        let (model, compiled) = make_one_param_model("c", -1.0, 1.0, None);
        let base = compiled.default_params.clone();
        for spec in [spec_for("c", -1.0, 1.0), spec_for("c", 0.0, 1.0)] {
            let err = build_if2_params_from_specs(&model, &compiled, &base, &[spec])
                .expect_err("a kindless parameter must be refused");
            assert!(err.contains("`c`") && err.contains("no kind"), "{err}");
        }
        let err = resolve_search_box("c", None, &model.parameters[0])
            .expect_err("resolve_search_box refuses it too");
        assert!(err.contains("no kind"), "{err}");
    }

    // ── `probability` carries [0, 1] with no `in [...]` (gh#763) ─────
    //
    // `docs/camdl-language-spec.md` §4.1 states `probability : ∈ [0, 1]`.
    // An undeclared `probability` must resolve to that box: resolved to
    // `[0, ∞)`, it would get a degenerate map with no finite default step,
    // and a beta prior on it would be refused.

    /// The one-parameter model with the `in [lo, hi]` clause removed: the
    /// parameter keeps its kind and a start value but declares no bounds,
    /// which is the gh#763 shape.
    fn make_unbounded_param_model(name: &str, init: f64, kind: ir::parameter::ParamKind)
        -> (ir::Model, sim::CompiledModel)
    {
        let (mut model, _) = make_one_param_model(name, 0.0, 1.0, Some(kind));
        model.parameters[0].value = ir::parameter::ParamValue::Estimated {
            init: Some(init),
            bounds: None,
            prior: ir::parameter::PriorSpec::Flat,
        };
        let compiled = sim::CompiledModel::new(model.clone()).expect("compile");
        (model, compiled)
    }

    fn unbounded_spec(name: &str, bounds: Option<(f64, f64)>) -> ParamSpec {
        ParamSpec {
            name: name.into(),  bounds,
        }
    }

    /// Consumer 1 — the transform. This is what
    /// `validate_prior_transform_compat` reads to decide whether a beta
    /// prior is admissible, so `hi` reaching it as `∞` would refuse the
    /// prior.
    #[test]
    fn undeclared_probability_gets_a_logit_over_the_unit_interval() {
        let (model, _) = make_unbounded_param_model(
            "rho", 0.5, ir::parameter::ParamKind::Probability);
        let p = &model.parameters[0];
        match derive_transform_with_bounds(
            p.param_kind.unwrap(), default_search_box(p, p.param_kind.unwrap())).unwrap() {
            Transform::Interval { lo, hi } => {
                assert_eq!((lo, hi), (0.0, 1.0),
                    "an undeclared `probability` must be a logit over [0, 1]");
            }
            other => panic!("expected Logit, got {other:?}"),
        }
    }

    /// Consumer 2 — the IF2 search box, and the default step taken from its
    /// map, which must be finite.
    #[test]
    fn undeclared_probability_if2_box_is_finite_and_so_is_its_rw_sd() {
        let (model, compiled) = make_unbounded_param_model(
            "rho", 0.5, ir::parameter::ParamKind::Probability);
        let base = compiled.default_params.clone();
        let out = build_if2_params_from_specs(
            &model, &compiled, &base, &[unbounded_spec("rho", None)]).expect("ok");
        assert_eq!(out[0].bounds(), (0.0, 1.0),
            "the IF2 search box must be the unit interval");
        assert!(matches!(out[0].transform, Transform::Interval { lo, hi } if lo == 0.0 && hi == 1.0),
            "search box and transform clamp must agree, got {:?}", out[0].transform);
        assert_eq!(out[0].transform.default_if2_step(), Some(sim::inference::types::IF2_INTERVAL_STEP),
            "the default step is the interval map's, finite, in z");
    }

    /// Consumer 3 — the fit.toml `[estimate].bounds` override path. A
    /// fit-toml box inside the kind's support is the box; the support is the
    /// box only where nothing is declared anywhere (a fit box outside it is
    /// refused, `fit_box_outside_the_kinds_support_is_refused`).
    #[test]
    fn fit_toml_bounds_still_win_over_the_kind_support() {
        let (model, compiled) = make_unbounded_param_model(
            "rho", 0.2, ir::parameter::ParamKind::Probability);
        let base = compiled.default_params.clone();
        let out = build_if2_params_from_specs(
            &model, &compiled, &base, &[unbounded_spec("rho", Some((0.1, 0.4)))]).expect("ok");
        assert_eq!(out[0].bounds(), (0.1, 0.4),
            "fit.toml bounds must win over the type's [0, 1]");
        assert!(matches!(out[0].transform, Transform::Interval { lo, hi } if lo == 0.1 && hi == 0.4),
            "the transform must clamp to the fit.toml box, got {:?}", out[0].transform);
    }

    /// No other kind gains a support it did not have. A `rate` with no
    /// `in [...]` keeps `LowerBounded` over `[0, ∞)`; `real` and `instant`
    /// keep `Transform::Identity`.
    #[test]
    fn other_kinds_keep_their_existing_unbounded_fallback() {
        use ir::parameter::ParamKind::*;
        for kind in [Rate, Positive, Count, Duration] {
            let (model, compiled) = make_unbounded_param_model("p", 0.5, kind);
            let base = compiled.default_params.clone();
            let out = build_if2_params_from_specs(
                &model, &compiled, &base, &[unbounded_spec("p", None)]).expect("ok");
            assert_eq!(out[0].bounds(), (0.0, f64::INFINITY),
                "{kind} must keep the [0, ∞) fallback");
            assert_eq!(out[0].transform, Transform::LowerBounded { lo: 0.0 },
                "{kind} on [0, ∞) takes θ = eᶻ");
            assert_eq!(out[0].transform.default_if2_step(), Some(sim::inference::types::IF2_HALF_BOUNDED_STEP),
                "{kind} on [0, ∞) takes the half-bounded default step in z");
        }
        for kind in [Real, Instant] {
            let (model, compiled) = make_unbounded_param_model("p", 0.5, kind);
            let base = compiled.default_params.clone();
            let out = build_if2_params_from_specs(
                &model, &compiled, &base, &[unbounded_spec("p", None)]).expect("ok");
            assert!(matches!(out[0].transform, Transform::Identity),
                "{kind} with no finite box must stay None, got {:?}", out[0].transform);
        }
    }

    /// Consumer 4 — the prior-compatibility check. It must admit a beta
    /// prior on an undeclared `probability`, and still refuse one on a kind
    /// that is not on `[0, 1]`, so the test is not vacuous.
    #[test]
    fn beta_prior_is_admitted_on_an_undeclared_probability_but_not_on_a_rate() {
        use super::super::config_v2::{EstimatePriorSpec, EstimateSpecV2};
        let beta_spec = || EstimateSpecV2 {
            bounds: None, 
            prior: Some(EstimatePriorSpec::Dist(ir::parameter::PriorDist::Beta(
                ir::parameter::BetaPrior { alpha: 2.0, beta: 5.0 }))),
            start: Some(0.5),
            starts: None,
        };
        let mut estimate = indexmap::IndexMap::new();
        estimate.insert("rho".to_string(), beta_spec());

        let (prob_model, _) = make_unbounded_param_model(
            "rho", 0.5, ir::parameter::ParamKind::Probability);
        validate_prior_transform_compat(&estimate, &prob_model).expect(
            "a beta prior on an undeclared `probability` must be admitted — the \
             type carries the [0, 1] the prior needs (gh#763)");

        let (rate_model, _) = make_unbounded_param_model(
            "rho", 0.5, ir::parameter::ParamKind::Rate);
        let err = validate_prior_transform_compat(&estimate, &rate_model).expect_err(
            "a beta prior on a `rate` must still be refused");
        assert!(err.contains("beta"), "the refusal must name the prior: {err}");
    }

    // ── A fit box stays inside the kind's support; the prior check reads
    //    the transform the engine builds; an override keeps the support ──

    /// A one-parameter model whose parameter declares no range (`bounds`
    /// optional) and carries `prior`.
    fn model_with_prior(
        name: &str,
        kind: Option<ir::parameter::ParamKind>,
        bounds: Option<(f64, f64)>,
        prior: ir::parameter::PriorDist,
    ) -> ir::Model {
        model_with_param(ir::parameter::Parameter {
            name: name.into(),
            value: ir::parameter::ParamValue::Estimated {
                init: Some(0.5), bounds,
                prior: ir::parameter::PriorSpec::Dist(prior) },
            param_kind: kind, param_dim: None,
        })
    }

    fn est_with(name: &str, bounds: Option<(f64, f64)>)
        -> indexmap::IndexMap<String, super::super::config_v2::EstimateSpecV2>
    {
        let mut m = indexmap::IndexMap::new();
        m.insert(name.to_string(), super::super::config_v2::EstimateSpecV2 {
            bounds, prior: None,
            start: Some(0.4), starts: None });
        m
    }

    fn log_normal(mu: f64, sigma: f64) -> ir::parameter::PriorDist {
        ir::parameter::PriorDist::LogNormal(ir::parameter::LogNormalPrior { mu, sigma })
    }

    fn beta_25() -> ir::parameter::PriorDist {
        ir::parameter::PriorDist::Beta(ir::parameter::BetaPrior { alpha: 2.0, beta: 5.0 })
    }

    /// `phi : rate ~ log_normal(-1, 0.5)` with no declared range and a fit
    /// box [-1, 1]. The engine would give the box the scaled logit and the
    /// prior would read z as ln θ, so the posterior would not be the
    /// truncated law. The fit must be refused.
    #[test]
    fn log_normal_rate_with_a_fit_box_below_zero_is_refused() {
        use ir::parameter::ParamKind::Rate;
        let model = model_with_prior("phi", Some(Rate), None, log_normal(-1.0, 0.5));
        let err = validate_prior_transform_compat(&est_with("phi", Some((-1.0, 1.0))), &model)
            .expect_err("a rate boxed to [-1, 1] must be refused");
        assert!(err.contains("phi") && err.contains("[-1, 1]") && err.contains("[0, ∞)"),
            "the refusal must name the parameter, the box and the support: {err}");
    }

    /// A fit box on a parameter that declares no range may not leave its
    /// kind's support. A declared range is the support, and a fit box inside
    /// it is accepted whatever its sign (the gh#967 signed phase).
    #[test]
    fn fit_box_outside_the_kinds_support_is_refused() {
        use ir::parameter::ParamKind::*;
        let undeclared = |kind| ir::parameter::Parameter {
            name: "p".into(),
            value: ir::parameter::ParamValue::Estimated {
                init: Some(0.5), bounds: None, prior: ir::parameter::PriorSpec::Flat },
            param_kind: Some(kind), param_dim: None,
        };
        for kind in [Rate, Positive, Count, Duration] {
            let err = resolve_search_box("p", Some((-1.0, 1.0)), &undeclared(kind))
                .expect_err("a box below zero must be refused");
            assert!(err.contains("[0, ∞)") && err.contains(kind.as_str()), "{kind}: {err}");
            assert_eq!(resolve_search_box("p", Some((0.0, 1.0)), &undeclared(kind)), Ok((0.0, 1.0)));
        }
        for bx in [(-0.1, 0.5), (0.1, 1.5)] {
            let err = resolve_search_box("p", Some(bx), &undeclared(Probability))
                .expect_err("a probability box outside [0, 1] must be refused");
            assert!(err.contains("[0, 1]"), "{err}");
        }
        assert_eq!(resolve_search_box("p", Some((0.1, 0.9)), &undeclared(Probability)), Ok((0.1, 0.9)));
        for kind in [Real, Instant] {
            assert_eq!(resolve_search_box("p", Some((-1.0, 1.0)), &undeclared(kind)), Ok((-1.0, 1.0)));
        }
        let (model, _) = make_one_param_model("phi", -180.0, 180.0, Some(Duration));
        assert_eq!(resolve_search_box("phi", Some((-120.0, 120.0)), &model.parameters[0]),
            Ok((-120.0, 120.0)), "a box inside a declared signed range is accepted");
    }

    /// The prior check must read the transform built from the fit box. A
    /// `real` has no support for the kind check to enforce, and the fit box [-1, 1] gives
    /// it the scaled logit, on which a log_normal reads the wrong coordinate.
    #[test]
    fn prior_check_reads_the_transform_of_the_fit_box() {
        let model = model_with_prior(
            "phi", Some(ir::parameter::ParamKind::Real), None, log_normal(-1.0, 0.5));
        let err = validate_prior_transform_compat(&est_with("phi", Some((-1.0, 1.0))), &model)
            .expect_err("log_normal on a box reaching below zero must be refused");
        assert!(err.contains("log_normal") && err.contains("[-1, 1]") && err.contains("[0, ∞]"),
            "{err}");

        // The converse: a declared signed range would put the prior's zero
        // inside the domain, but a fit box inside [1, 100] lies in its
        // support, which is right.
        let model = model_with_prior("d", Some(ir::parameter::ParamKind::Duration),
            Some((-180.0, 180.0)), log_normal(1.0, 1.0));
        validate_prior_transform_compat(&est_with("d", Some((1.0, 100.0))), &model)
            .expect("log_normal on a fit box the engine log-transforms is admitted");
    }

    /// A beta prior is a natural-scale density; the samplers add the
    /// log-Jacobian of the transform they use, so on a scaled logit over
    /// [0.1, 0.9] the target is the beta truncated to the box. That holds
    /// whether the box is declared in the model or in the fit config.
    #[test]
    fn beta_prior_on_a_narrowed_probability_box_is_admitted_either_way() {
        use ir::parameter::ParamKind::Probability;
        let fit_box = model_with_prior("rho", Some(Probability), None, beta_25());
        validate_prior_transform_compat(&est_with("rho", Some((0.1, 0.9))), &fit_box)
            .expect("beta with a fit-config box [0.1, 0.9]");
        let declared = model_with_prior("rho", Some(Probability), Some((0.1, 0.9)), beta_25());
        validate_prior_transform_compat(&est_with("rho", None), &declared)
            .expect("beta with a declared range [0.1, 0.9]");
    }

    /// The automatic step is the map's IF2 default in z, the same at every
    /// scale of box, and every map with a finite end has one; only the
    /// identity map (an unbounded `real`) is refused. A rate on [0, 2] gets
    /// the interval map's step, `IF2_INTERVAL_STEP` in z.
    #[test]
    fn the_auto_step_is_the_maps_default_in_z() {
        use ir::parameter::ParamKind::{Rate, Real};
        use sim::inference::types::{IF2_INTERVAL_STEP, IF2_LOG_INTERVAL_STEP};
        let auto = |lo: f64, hi: f64| -> (Vec<EstimatedParam>, Vec<WrittenStep>) {
            let (model, compiled) = make_one_param_model("z", lo, hi, Some(Rate));
            let base = compiled.default_params.clone();
            let p = build_if2_params_from_specs(&model, &compiled, &base, &[spec_for("z", lo, hi)])
                .expect("params");
            let s = p.iter().map(|p| WrittenStep::of(p, WrittenSd::Default, PerturbAt::EveryObservation)).collect();
            (p, s)
        };
        let (zero_lo, zero_lo_steps) = auto(0.0, 2.0);
        assert_eq!(zero_lo[0].transform, Transform::Interval { lo: 0.0, hi: 2.0 });
        assert!(zero_lo_steps[0].z_sd > 1e-3, "rate on [0, 2]: step {} in z", zero_lo_steps[0].z_sd);
        assert_eq!(zero_lo_steps[0].z_sd, IF2_INTERVAL_STEP);
        refuse_degenerate_auto_rw_sd(&zero_lo, &zero_lo_steps, "rw_sd").expect("a rate on [0, 2] has an auto step");
        for (lo, hi) in [(1e-30, 1.0), (1e-6, 10.0), (0.05, 1.0)] {
            let (p, steps) = auto(lo, hi);
            assert_eq!(steps[0].z_sd, IF2_LOG_INTERVAL_STEP, "[{lo}, {hi}]: the log-interval default");
            refuse_degenerate_auto_rw_sd(&p, &steps, "rw_sd").expect("a log-interval box has an auto step");
        }
        let (model, compiled) = make_unbounded_param_model("r", 0.5, Real);
        let base = compiled.default_params.clone();
        let real = build_if2_params_from_specs(&model, &compiled, &base, &[unbounded_spec("r", None)])
            .expect("params");
        let real_steps: Vec<WrittenStep> =
            real.iter().map(|p| WrittenStep::of(p, WrittenSd::Default, PerturbAt::EveryObservation)).collect();
        assert!(real_steps[0].z_sd.is_nan(), "an unbounded real has no default step");
        let err = refuse_degenerate_auto_rw_sd(&real, &real_steps, "rw_sd").unwrap_err();
        assert!(err.contains("`r`") && err.contains("explicit rw_sd"), "{err}");
    }

    /// `profile --rw-sd`'s natural-scale step is converted once at the
    /// parameter's start θ₀, here the model's value (lo + hi)/2, and is then
    /// the same step for every chain. On the interval map dθ/dz there is
    /// (θ₀ − lo)(hi − θ₀)/(hi − lo), (hi − lo)/4 for [0, 2]; on the
    /// log-interval map of [0.05, 1] it is θ₀·ln(θ₀/lo)·ln(hi/θ₀)/ln(hi/lo)
    /// at 0.525, not the geometric middle √0.05.
    #[test]
    fn a_natural_rw_sd_is_converted_once_at_the_start() {
        use ir::parameter::ParamKind::Rate;
        let built = |lo: f64, hi: f64, rw: f64| {
            let (model, compiled) = make_one_param_model("z", lo, hi, Some(Rate));
            let base = compiled.default_params.clone();
            let p = build_if2_params_from_specs(&model, &compiled, &base, &[spec_for("z", lo, hi)]).expect("params");
            let s = WrittenStep::of(&p[0], WrittenSd::Natural(rw), PerturbAt::EveryObservation);
            (p, s)
        };
        let (_, step) = built(0.0, 2.0, 0.1);
        assert!((step.z_sd - 0.1 / (2.0 / 4.0)).abs() < 1e-12, "interval: {}", step.z_sd);
        let (p, step) = built(0.05, 1.0, 0.02);
        let t0 = 0.525_f64;
        let want = 0.02 / (t0 * (t0 / 0.05).ln() * (1.0 / t0).ln() / (1.0_f64 / 0.05).ln());
        assert!((step.z_sd - want).abs() < 1e-12, "log-interval: {} vs {want}", step.z_sd);
        assert!((p[0].transform.natural_from_step(step.z_sd, p[0].initial) - 0.02).abs() < 1e-15,
            "the natural step round-trips");
        assert!(!step.auto);
    }

    // ── Cold-cooling Â suppression (gh#45) ───────────────────────────

    /// Build a synthetic IF2Result with `n_iters` iterations, where
    /// each iteration's `param_means[idx]` is `start + drift_per_iter ×
    /// iter` (deterministic chain trajectory). Used to construct
    /// degenerate-W (drift_per_iter ≈ 0) and non-degenerate-W
    /// (drift_per_iter > 0) test fixtures for `compute_chain_agreement`.
    fn synthetic_if2_result(
        n_params: usize,
        n_iters: usize,
        starts: &[f64],
        drifts: &[f64],
    ) -> sim::inference::if2::IF2Result {
        use sim::inference::if2::{IF2IterResult, IF2Result};
        assert_eq!(starts.len(), n_params);
        assert_eq!(drifts.len(), n_params);
        let iterations = (0..n_iters).map(|it| IF2IterResult {
            iteration: it,
            loglik: 0.0,
            if2_perturbed_loglik: 0.0,
            param_means: (0..n_params).map(|p|
                starts[p] + drifts[p] * (it as f64)).collect(),
            param_diag: vec![],
            n_dead_particles: 0,
            n_invalid_noise_particles: 0,
            n_low_ess_windows: 0,
            n_filtering_failures: 0,
            min_ess: f64::NAN,
        }).collect();
        IF2Result {
            iterations,
            mle: starts.to_vec(),
            final_loglik: 0.0,
            last_loglik: 0.0,
        }
    }

    fn ep_simple(name: &str, idx: usize) -> EstimatedParam {
        EstimatedParam {
            name: name.into(), index: idx, initial: 1.0,
            transform: Transform::Identity,
        }
    }

    #[test]
    fn chain_agreement_returns_finite_under_normal_within_chain_variance() {
        // Two chains with non-trivial drift across iterations → W is
        // meaningful → Â computed normally.
        let if2_params = vec![ep_simple("a", 0)];
        let chain_a = synthetic_if2_result(1, 50, &[1.00], &[0.01]);
        let chain_b = synthetic_if2_result(1, 50, &[1.05], &[0.01]);
        let results = vec![(0, chain_a), (1, chain_b)];
        let agreement = compute_chain_agreement(&results, &if2_params, 50);
        let r = agreement.get("a").copied().expect("entry present");
        assert!(r.is_finite(),
            "Â must be finite when within-chain variance is non-trivial; got {}", r);
    }

    #[test]
    fn chain_agreement_suppressed_under_cold_cooling_degenerate_w() {
        // Two chains that flatlined to constant tail values (zero
        // drift) → within-chain variance is exactly 0 → Â would
        // blow up → must return NaN.
        let if2_params = vec![ep_simple("a", 0)];
        let chain_a = synthetic_if2_result(1, 50, &[1.00], &[0.0]);
        let chain_b = synthetic_if2_result(1, 50, &[1.05], &[0.0]);
        let results = vec![(0, chain_a), (1, chain_b)];
        let agreement = compute_chain_agreement(&results, &if2_params, 50);
        let r = agreement.get("a").copied().expect("entry present");
        assert!(r.is_nan(),
            "Â must be NaN (suppressed) when within-chain variance ≈ 0; got {}", r);
    }

    #[test]
    fn chain_agreement_suppressed_below_relative_scale_threshold() {
        // Within-chain SD = 1e-9 of grand_mean — well below the
        // 1e-6 relative threshold → suppress. This is the He-measles-
        // refine regime where cooling has shrunk perturbations to
        // essentially numerical zero relative to parameter scale.
        let if2_params = vec![ep_simple("a", 0)];
        // grand_mean ≈ 1.025; within-chain SD ≈ 1e-9 (drift × √(n/12) ≈
        // 2e-11 × √(50/12) ≈ 4e-11 well below threshold).
        let chain_a = synthetic_if2_result(1, 50, &[1.000], &[2e-11]);
        let chain_b = synthetic_if2_result(1, 50, &[1.050], &[2e-11]);
        let results = vec![(0, chain_a), (1, chain_b)];
        let agreement = compute_chain_agreement(&results, &if2_params, 50);
        let r = agreement.get("a").copied().expect("entry present");
        assert!(r.is_nan(),
            "Â must be NaN when within-chain variance is below the 1e-6 \
             relative-scale threshold; got {}", r);
    }

    #[test]
    fn chain_agreement_per_param_independence_some_degenerate_some_not() {
        // Real-world case: some params flatlined under cooling, others
        // didn't. The non-degenerate ones still get a finite Â; the
        // degenerate ones return NaN.
        let if2_params = vec![ep_simple("flat", 0), ep_simple("active", 1)];
        // chain_a/b: param 0 flatlined (zero drift), param 1 still moving
        let chain_a = synthetic_if2_result(2, 50, &[1.0, 1.0], &[0.0, 0.01]);
        let chain_b = synthetic_if2_result(2, 50, &[1.05, 1.1], &[0.0, 0.01]);
        let results = vec![(0, chain_a), (1, chain_b)];
        let agreement = compute_chain_agreement(&results, &if2_params, 50);
        let r_flat   = agreement.get("flat").copied().expect("entry present");
        let r_active = agreement.get("active").copied().expect("entry present");
        assert!(r_flat.is_nan(),
            "flatlined-W param must yield NaN Â; got {}", r_flat);
        assert!(r_active.is_finite(),
            "moving-param Â must be finite; got {}", r_active);
    }

    /// gh#299 item 2: a parameter whose chains have not mixed must still
    /// report a finite ESS. `ESS = NaN` is uninformative for triage — a small
    /// finite number tells you *how* bad and sorts against the other
    /// parameters. Bulk-ESS is finite by construction here because it uses the
    /// between-chain variance rather than summing per-chain estimates, so
    /// there is nothing to suppress and no R-hat gate to fail.
    #[test]
    fn ess_bulk_is_finite_for_a_parameter_whose_chains_disagree() {
        // Two chains targeting very different modes (means 1.0 vs 5.0)
        // with small within-chain wobble. Between-chain separation
        // dwarfs within-chain variance → R-hat huge.
        let chain_a: Vec<f64> = (0..200)
            .map(|i| 1.0 + 0.05 * ((i as f64 * 0.7).sin()))
            .collect();
        let chain_b: Vec<f64> = (0..200)
            .map(|i| 5.0 + 0.05 * ((i as f64 * 0.7).sin()))
            .collect();
        let d = compute_rhat_ess(&[chain_a, chain_b]);
        let r = d.rank().expect("scored");
        assert!(r.rhat.is_finite() && r.rhat > 1.1,
            "fixture should produce R-hat > 1.1; got {}", r.rhat);
        assert!(r.ess_bulk.is_finite() && r.ess_bulk > 0.0,
            "a non-converged parameter must still report a finite bulk ESS; got {}",
            r.ess_bulk);
        assert!(r.ess_bulk < 20.0,
            "two chains stuck in separate modes are worth very few effective \
             draws; got {}", r.ess_bulk);
        assert!(r.ess_bulk_ratio() < 0.05,
            "ESS/N must expose how little of the run is usable; got {}",
            r.ess_bulk_ratio());
        assert_eq!(d.ess_per_chain().len(), 2,
            "ess_per_chain must be populated for each chain regardless of R-hat");
        assert!(d.ess_per_chain().iter().all(|&e| e.is_finite() && e > 0.0),
            "per-chain ESS values must be finite; got {:?}", d.ess_per_chain());
    }

    /// Well-mixed regression: chains drawn from the same distribution
    /// should have R-hat ~ 1 AND finite bulk / tail ESS AND finite
    /// per-chain values.
    #[test]
    fn rhat_ess_all_finite_for_well_mixed_chains() {
        // Linear congruential pseudo-random in [0,1) — deterministic
        // and uncorrelated enough that R-hat lands near 1.
        let lcg = |seed: u64, n: usize| -> Vec<f64> {
            let mut s = seed;
            (0..n).map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f64) / (u32::MAX as f64)
            }).collect()
        };
        let chain_a = lcg(1, 500);
        let chain_b = lcg(2, 500);
        let d = compute_rhat_ess(&[chain_a, chain_b]);
        let r = d.rank().expect("scored");
        assert!(r.rhat.is_finite() && r.rhat < 1.1,
            "well-mixed pseudo-iid chains should give R-hat < 1.1; got {}", r.rhat);
        assert!(r.ess_bulk.is_finite() && r.ess_bulk > 0.0,
            "bulk ESS must be finite for well-mixed chains; got {}", r.ess_bulk);
        assert!(r.ess_tail.is_finite() && r.ess_tail > 0.0,
            "tail ESS must be finite for well-mixed chains; got {}", r.ess_tail);
        assert!(r.ess_bulk_ratio() > 0.5,
            "near-independent draws should be worth most of their count; got {}",
            r.ess_bulk_ratio());
        assert!(d.refusal().is_none());
        assert_eq!(d.ess_per_chain().len(), 2);
        assert!(d.ess_per_chain().iter().all(|&e| e.is_finite() && e > 0.0));
    }

    /// Structural preconditions: >= 2 chains, equal length, >= 4 samples
    /// each. Below this there are NO statistics at all — the result is
    /// `NotScored` carrying the precondition that failed, so a caller cannot
    /// read a NaN as a measurement and the reader does not have to guess which
    /// precondition it was.
    #[test]
    fn rhat_ess_refuses_by_name_when_too_few_samples() {
        use score::convergence::ConvergenceError;
        let chain_a: Vec<f64> = vec![1.0, 1.1, 1.05];
        let chain_b: Vec<f64> = vec![1.0, 1.2, 1.10];
        let d = compute_rhat_ess(&[chain_a, chain_b]);
        assert!(d.rank().is_none(), "< 4 samples per chain → no statistics at all");
        assert!(d.ess_per_chain().is_empty(),
            "< 4 samples per chain → ess_per_chain empty; got {:?}", d.ess_per_chain());
        assert_eq!(d.refusal(), Some(&ConvergenceError::TooFewDraws { n_draws: 3 }));
    }

    #[test]
    fn rhat_ess_refuses_by_name_for_a_single_chain() {
        use score::convergence::ConvergenceError;
        // R-hat needs >= 2 chains.
        let chain: Vec<f64> = (0..200).map(|i| 1.0 + 0.01 * i as f64).collect();
        let d = compute_rhat_ess(&[chain]);
        assert!(d.rank().is_none() && d.ess_per_chain().is_empty(),
            "single chain → nothing scored");
        assert!(d.rhat_classic().is_nan(),
            "and the classic statistic is refused by the same input; got {}",
            d.rhat_classic());
        assert_eq!(d.refusal(), Some(&ConvergenceError::TooFewChains { n_chains: 1 }));
    }

    /// The ✓/~/✗ glyph in the end-of-run block and the `RhatHigh` finding in
    /// `diagnostics.json` must agree about where the band is. A glyph drawn
    /// from a literal threshold would agree with the caller's
    /// `rhat_threshold` only while the two numbers happened to be equal; at
    /// a finding bar of Vehtari et al.'s 1.01 (gh#84), a parameter at 1.05
    /// would print green while drawing an error.
    #[test]
    fn the_report_glyph_and_the_finding_use_the_same_threshold() {
        use sim::inference::diagnostic::DiagnosticKind;
        let chains = load_convergence_chains();
        // R̂ ≈ 1.027 — under the 1.1 bar, over a 1.01 one.
        let conv = MethodConvergence::compute(&chain_ids(&chains["ar1_mixed"]),
            [("ar1_mixed".to_string(), chains["ar1_mixed"].clone())]);

        let table = run_table(&conv, None);
        let findings = conv.rhat_findings(RHAT_REPORT_THRESHOLD, None);
        assert!(table.contains("✓"), "1.027 is inside both bands: {table}");
        assert!(!findings.iter().any(|d|
            matches!(d, DiagnosticKind::RhatHigh { .. })),
            "and draws no finding there");

        // A finding bar below the certification bar is the case where the
        // two could disagree: the glyph must then follow the finding.
        assert_eq!(
            score::convergence::RhatBand::Converged.with_finding(true),
            score::convergence::RhatBand::NotConverged,
            "a parameter that draws a finding must not print green");
    }

    /// Four pseudo-iid chains, two of them offset by `offset`. R̂ rises
    /// smoothly with the offset; 0.09 lands at 1.0675, inside the disputed
    /// `[RHAT_CONVERGED_THRESHOLD, RHAT_REPORT_THRESHOLD)` gap.
    fn offset_chains(offset: f64) -> Vec<Vec<f64>> {
        let lcg = |seed: u64, n: usize, off: f64| -> Vec<f64> {
            let mut st = seed;
            (0..n)
                .map(|_| {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    off + ((st >> 33) as f64) / (u32::MAX as f64)
                })
                .collect()
        };
        vec![
            lcg(1, 200, 0.0),
            lcg(2, 200, offset),
            lcg(3, 200, 0.0),
            lcg(4, 200, offset),
        ]
    }

    /// The chains of `chains`, numbered from 0.
    fn chain_ids(chains: &[Vec<f64>]) -> Vec<ChainIndex> {
        ChainIndex::all(chains.len()).collect()
    }

    /// The R̂ table `fit run` draws for `conv`: the convergence half of the
    /// summary the run writes (`summary_fields`), read back the way the report
    /// reads it (`ConvergenceMaps`), drawn by `report::render::rhat_run_table`.
    /// `withheld` is read the way a point-started leaf is
    /// (`PosteriorDiagnostics::demote_point_start`).
    fn run_table(conv: &MethodConvergence, withheld: Option<&ConvergenceError>) -> String {
        use crate::fit::method_result::{ConvergenceMaps, PosteriorDiagnostics};
        let summary = serde_json::Value::Object(conv.summary_fields(None));
        let n_samples = conv.iter().find_map(|(_, d)| d.rank().map(|r| r.n_draws_total)).unwrap_or(0);
        let maps = ConvergenceMaps::read(&summary);
        let mut diag = PosteriorDiagnostics {
            per_param: maps.per_param(),
            n_samples, thin: 1, wall_time_secs: None, n_chains: 4,
            frozen_chains: maps.frozen_chains(),
            chain_logliks: None,
        };
        if let Some(ConvergenceError::PointStart { n_chains, starts }) = withheld {
            diag.demote_point_start(*n_chains, starts);
        }
        crate::fit::report::render::rhat_run_table(&diag).iter()
            .map(|l| l.text()).collect::<Vec<_>>().join("\n")
    }

    /// R̂ = `+∞` — every chain frozen at its own value, the 0%-acceptance
    /// deadlock — is a real answer and the worst one camdl can report. It must
    /// glyph as loudly as any other failure. A band that treated every
    /// non-finite R̂ as "no band" would render the most broken fit with the
    /// same neutral dash it uses for "not applicable", which is the softening
    /// direction and therefore the dangerous one.
    ///
    /// Three chains, each constant at its own value: `posterior` 1.7.0 returns
    /// `Inf` for this shape (the folded half is only constant at two chains).
    #[test]
    fn a_frozen_parameter_glyphs_as_the_worst_band_not_as_a_blank() {
        use score::convergence::RhatBand;

        let frozen: Vec<Vec<f64>> = vec![
            vec![0.239349270; 30],
            vec![0.438170322; 30],
            vec![0.717000001; 30],
        ];
        let d = compute_rhat_ess(&frozen);
        let r = d.rank().expect("frozen chains are still scored");
        assert!(
            r.all_chains_frozen && r.rhat.is_infinite(),
            "fixture premise: R̂ must be +inf with the cause recorded; got {} (frozen={})",
            r.rhat, r.all_chains_frozen
        );
        assert_eq!(
            RhatBand::of(r.rhat),
            RhatBand::Severe,
            "an infinite R̂ is the worst band, not an absent one"
        );

        let conv = MethodConvergence::compute(&chain_ids(&frozen), [("beta".to_string(), frozen)]);
        // The table `fit run` draws reads the R̂ back from the summary, which
        // records a non-finite R̂ as a refusal, not as a number; the glyph
        // must still be the worst one.
        let table = run_table(&conv, None);
        let row = table.lines().find(|l| l.contains("beta")).expect("a row for beta");
        assert!(row.contains('✗'), "the run's table must say so loudly too:\n{table}");
    }

    /// Eight distinct pseudo-iid chains: the four of [`offset_chains`] at no
    /// offset, and each of them reversed.
    fn eight_moving_chains() -> Vec<Vec<f64>> {
        offset_chains(0.0).into_iter()
            .chain(offset_chains(0.0).into_iter().map(|c| c.into_iter().rev().collect()))
            .collect()
    }

    /// gh#1032. One chain frozen where the other chains' cloud is dense can
    /// leave R̂ below the bar camdl certifies at: eight moving chains and a
    /// ninth that never moved from the cloud's lower quartile. The run
    /// records the frozen chain beside the statistics, by its number, and the
    /// verdict read back from the summary is not converged, whatever the R̂.
    #[test]
    fn a_frozen_chain_is_not_converged_even_when_its_rhat_passes() {
        use crate::fit::method_result::{ConvergenceMaps, PosteriorDiagnostics};
        use score::convergence::{MaxRhat, RHAT_CONVERGED_THRESHOLD};
        let mut chains = eight_moving_chains();
        let mut pooled: Vec<f64> = chains.iter().flatten().copied().collect();
        pooled.sort_by(f64::total_cmp);
        let quartile = pooled[pooled.len() / 4];
        chains.push(vec![quartile; 200]);
        // Numbered as a run with a refused chain numbers its chains: by their
        // directories, not their positions.
        let ids: Vec<ChainIndex> = (1..=9).map(ChainIndex).collect();

        let conv = MethodConvergence::compute(&ids, [("beta".to_string(), chains)]);
        let rhat = conv.rhat()["beta"];
        assert!(rhat < RHAT_CONVERGED_THRESHOLD,
            "fixture premise: R̂ alone would certify this fit; got {rhat}");
        assert!(conv.is_frozen(9) && (1..=8).all(|c| !conv.is_frozen(c)),
            "the frozen chain is named by its own number, and only it");

        let summary = serde_json::Value::Object(conv.summary_fields(None));
        assert_eq!(summary["frozen_chains"], serde_json::json!([9]), "{summary}");
        let maps = ConvergenceMaps::read(&summary);
        let diag = PosteriorDiagnostics {
            per_param: maps.per_param(), n_samples: 1800, thin: 1, wall_time_secs: None,
            n_chains: 9, frozen_chains: maps.frozen_chains(), chain_logliks: None,
        };
        assert_eq!(diag.max_rhat_status(), MaxRhat::ChainsFrozen { chains: vec![ChainIndex(9)] });
        assert!(!diag.converged_at(RHAT_CONVERGED_THRESHOLD));

        // Negative control: the eight moving chains alone record no frozen
        // chain, which is not the same as recording nothing.
        let moving = eight_moving_chains();
        let conv = MethodConvergence::compute(&chain_ids(&moving), [("beta".to_string(), moving)]);
        let summary = serde_json::Value::Object(conv.summary_fields(None));
        assert_eq!(summary["frozen_chains"], serde_json::json!([]), "{summary}");
        assert_eq!(ConvergenceMaps::read(&summary).frozen_chains(), Some(Vec::new()));
        // A summary written before the key existed records nothing.
        let mut old = summary.clone();
        old.as_object_mut().unwrap().remove("frozen_chains");
        assert_eq!(ConvergenceMaps::read(&old).frozen_chains(), None);
    }

    /// One R̂, two commands, two glyphs.
    ///
    /// `fit summary` glyphs against `RHAT_CONVERGED_THRESHOLD`, the bar
    /// `converged_at` and the machine-readable `converged` column key on;
    /// `RHAT_REPORT_THRESHOLD`, the higher bar, draws a `RhatHigh` finding.
    /// An end-of-run block that glyphed against the finding bar would print
    /// ✓ for a parameter between the two bars when the fit finished, and ✗
    /// when the user ran `fit summary` on the same directory. Certification
    /// is one question; both surfaces must give it one answer.
    #[test]
    fn the_method_report_glyphs_rhat_against_the_bar_camdl_certifies_against() {
        use score::convergence::{RhatBand, RHAT_CONVERGED_THRESHOLD};

        let chains = offset_chains(0.09);
        let d = compute_rhat_ess(&chains);
        let rhat = d.rank().expect("scored").rhat;
        assert!(
            rhat > RHAT_CONVERGED_THRESHOLD && rhat < RHAT_REPORT_THRESHOLD,
            "fixture premise: R̂ must land in the disputed gap; got {rhat}"
        );

        let conv = MethodConvergence::compute(&chain_ids(&chains), [("beta".to_string(), chains)]);
        let out = run_table(&conv, None);
        let findings = conv.rhat_findings(RHAT_REPORT_THRESHOLD, None);

        assert!(
            !out.contains('✓'),
            "R̂ = {rhat:.4} is above the bar `fit summary` certifies against, \
             so the method block must not print it green:\n{out}"
        );
        assert_eq!(
            RhatBand::of(rhat),
            RhatBand::NotConverged,
            "and the shared band agrees"
        );

        // The finding is a separate band and must not have moved: nothing is
        // drawn below `RHAT_REPORT_THRESHOLD`.
        assert!(
            !findings.iter().any(|f| matches!(
                f,
                sim::inference::diagnostic::DiagnosticKind::RhatHigh { .. }
            )),
            "the finding bar is 1.1 and this R̂ is below it — no finding"
        );

        // And the line must name the statistic and the threshold it applied,
        // so a reader is never left to infer which bar a glyph used.
        assert!(
            out.contains("1.05"),
            "the block must name the threshold it glyphed against:\n{out}"
        );
        assert!(
            out.contains("rank-normalized"),
            "and which statistic that is:\n{out}"
        );
    }

    /// gh#1199: the summary saves each parameter's band by name, the one the
    /// end-of-run table glyphs from the same summary. A point start withholds
    /// it there too, though the R̂ numbers stay in the file.
    #[test]
    fn the_summary_saves_each_parameters_rhat_band() {
        let converged = offset_chains(0.0);
        let gap = offset_chains(0.09);
        let conv = MethodConvergence::compute(&chain_ids(&gap), [
            ("alpha".to_string(), converged),
            ("beta".to_string(), gap),
        ]);
        let summary = serde_json::Value::Object(conv.summary_fields(None));
        assert_eq!(summary[RHAT_BAND_KEY],
            serde_json::json!({"alpha": "converged", "beta": "not_converged"}), "{summary}");
        let table = run_table(&conv, None);
        assert!(table.lines().any(|l| l.contains("alpha") && l.contains('✓')), "{table}");
        assert!(table.lines().any(|l| l.contains("beta") && l.contains('~')), "{table}");

        let withheld = ConvergenceError::PointStart { n_chains: 4, starts: "from_mle @scout".into() };
        let point = serde_json::Value::Object(conv.summary_fields(Some(&withheld)));
        assert_eq!(point[RHAT_BAND_KEY],
            serde_json::json!({"alpha": "not_assessed", "beta": "not_assessed"}), "{point}");
        assert_eq!(point["rhat"], summary["rhat"], "the numbers are kept");
    }

    /// gh#890: one run, one answer about R̂.
    ///
    /// A run whose chains all began at one point has its R̂ reported as **not
    /// assessed** by `fit summary` (proposal 2026-09-08 §3.4) — chains that
    /// began together agree by construction, so the between-chain statistic
    /// says nothing about whether the posterior was explored. The method block
    /// printed at the end of that same run must say the same, or the two
    /// surfaces disagree about the same numbers on the same directory, and
    /// the one printed first is the one a user sees.
    ///
    /// The ESS is a within-cloud measurement, unaffected by how the chains
    /// were started, and is still reported — the assertion below states that
    /// so the fix cannot be read as "print less".
    #[test]
    fn a_point_started_run_reports_rhat_as_not_assessed_and_keeps_the_ess() {
        use score::convergence::ConvergenceError;

        let chains = offset_chains(0.09);
        let conv = MethodConvergence::compute(&chain_ids(&chains), [("beta".to_string(), chains)]);

        // Premise: with no refusal this block prints a number, a glyph and
        // (above the certification bar) a decomposition. Without this the
        // assertions below could pass on a fixture that never had an R̂.
        let assessed = run_table(&conv, None);
        assert!(assessed.contains("Rhat="), "fixture premise:\n{assessed}");

        let withheld = ConvergenceError::PointStart {
            n_chains: 4,
            starts: "from_mle @scout".to_string(),
        };
        let out = run_table(&conv, Some(&withheld));
        let findings = conv.rhat_findings(RHAT_REPORT_THRESHOLD, Some(&withheld));

        assert!(
            out.contains("R̂ — not assessed: all 4 chains started at one point \
                          (starts = from_mle @scout)"),
            "the block must say what `fit summary` says, and why:\n{out}"
        );
        assert!(!out.contains("Rhat="),
            "no R̂ number may be printed as a verdict for a point start:\n{out}");
        assert!(!out.contains('✗') && !out.contains('✓'),
            "and no glyph, which is the same verdict in one character:\n{out}");
        assert!(out.contains("ESS bulk="),
            "the ESS does not depend on how the chains were started and is \
             still reported:\n{out}");
        assert!(
            !findings.iter().any(|f| matches!(
                f,
                sim::inference::diagnostic::DiagnosticKind::RhatHigh { .. }
            )),
            "a `RhatHigh` finding is a reading of the withheld number, so the \
             method must not record one either"
        );
    }

    /// Two numbers camdl computes on every fit and writes to
    /// `*_summary.json` must also be shown in the end-of-run report.
    ///
    /// The classic Gelman & Rubin R̂ is the only one of the two estimators that
    /// carries scale: the rank-normalized one is bounded — ceiling ≈1.85 at two
    /// chains — and reads between 1.81 and 1.90 across thirteen orders of
    /// magnitude of within-chain movement, from chains frozen at
    /// floating-point resolution to chains that genuinely explore. It cannot
    /// distinguish "the sampler is dead" from "the sampler mixes badly"; the
    /// classic one separates those by fourteen orders of magnitude.
    ///
    /// The per-chain Geyer ESS answers the follow-up question no cross-chain
    /// statistic can: are the chains each mixing well *inside their own mode*,
    /// or is one stuck? Those have different fixes.
    ///
    /// `within_chain_drift` makes the first point on its own — `posterior`
    /// 1.7.0 gives classic 1.0008 where the headline is 1.4280, so the classic
    /// number reads inside every published healthy band on a fit that has not
    /// converged. Printing both is the whole reason to keep both.
    #[test]
    fn a_non_converged_parameter_shows_the_classic_rhat_and_the_per_chain_ess() {
        let chains = load_convergence_chains();
        let conv = MethodConvergence::compute(&chain_ids(&chains["within_chain_drift"]), [(
            "within_chain_drift".to_string(),
            chains["within_chain_drift"].clone(),
        )]);
        let out = run_table(&conv, None);

        assert!(
            out.contains("classic 1.001"),
            "the estimator that carries scale must be shown beside the bounded \
             one, not only written to disk:\n{out}"
        );
        assert!(
            out.contains("per-chain ESS ["),
            "and whether each chain mixes inside its own mode:\n{out}"
        );
        // Four chains in this fixture, so four cells.
        let line = out.lines().find(|l| l.contains("per-chain ESS")).expect("the line");
        assert_eq!(
            line.matches(',').count(),
            3,
            "one cell per chain, four chains: {line}"
        );
    }

    /// A high R̂ has two structurally different causes and the end-of-run
    /// report must say which: chains disagreeing about **location**
    /// (`rhat_bulk`) or about **spread** (`rhat_folded`). Both halves are
    /// computed by `rank_convergence`; their `max` alone would leave the
    /// reader a number with no action attached to it.
    ///
    /// `scale_disagree` is the spread case — four chains centred on the same
    /// value with different widths. `posterior` 1.7.0 on this fixture:
    /// `rhat` 1.3130, `rhat_split` 0.9984 (the raw-scale unfolded rung), so
    /// the folded half is what the headline is made of.

    #[test]
    fn the_report_names_which_half_drove_a_high_rhat() {
        let chains = load_convergence_chains();
        let conv = MethodConvergence::compute(&chain_ids(&chains["scale_disagree"]), [(
            "scale_disagree".to_string(),
            chains["scale_disagree"].clone(),
        )]);
        let out = run_table(&conv, None);

        assert!(
            out.contains("folded"),
            "the report must name the folded half — it is the whole reason the \
             headline is above the band here:\n{out}"
        );
        assert!(
            out.contains("bulk 0.99") || out.contains("bulk 1.00"),
            "and must print the location half beside it, so the reader can see \
             the two are far apart:\n{out}"
        );
        assert!(
            out.contains("spread"),
            "and must say what that split MEANS, not only that it exists:\n{out}"
        );
    }

    /// The mirror case: `within_chain_drift` is driven by the location half
    /// (each chain drifts across its own run), so the same line must name the
    /// other cause. Without this a report that hard-coded "spread" would pass
    /// the test above.
    #[test]
    fn the_report_names_the_location_half_when_that_is_the_driver() {
        let chains = load_convergence_chains();
        let conv = MethodConvergence::compute(&chain_ids(&chains["within_chain_drift"]), [(
            "within_chain_drift".to_string(),
            chains["within_chain_drift"].clone(),
        )]);
        let out = run_table(&conv, None);
        assert!(
            out.contains("where the posterior sits"),
            "drifting chains disagree about WHERE the posterior sits:\n{out}"
        );
        assert!(
            out.contains("bulk half is larger"),
            "and it is the unfolded half that says so:\n{out}"
        );
        assert!(
            !out.contains("disagree on spread"),
            "and that is not a spread disagreement:\n{out}"
        );
    }

    /// The classic Gelman & Rubin statistic is computed and available, and
    /// is not the headline. On the drifting-chain
    /// fixture the two differ by more than a third, in the direction that
    /// certifies a bad fit as good.
    #[test]
    fn classic_rhat_is_reported_alongside_but_is_not_the_headline() {
        let chains = load_convergence_chains();
        let reference = load_convergence_reference();
        let d = compute_rhat_ess(&chains["within_chain_drift"]);
        let want_classic = reference[&("within_chain_drift".into(), "rhat_classic".into())]
            .expect("fixture carries a classic R-hat");
        let classic = d.rhat_classic();
        assert!((classic - want_classic).abs() / want_classic < 1e-9,
            "classic R-hat = {}, posterior 1.7.0 rhat_basic(split = FALSE) = {}",
            classic, want_classic);
        assert!(classic < 1.05,
            "fixture premise: classic R-hat reads healthy here ({})", classic);
        assert!(d.rank().expect("scored").rhat > 1.4,
            "the headline must be the rank-normalized statistic ({})",
            d.rank().expect("scored").rhat);
    }

    // ── The external oracle for the rank-normalized statistics (gh#84) ──────
    //
    // Reference values come from the R package `posterior` 1.7.0 — the
    // implementation maintained by the authors of Vehtari, Gelman, Simpson,
    // Carpenter & Bürkner (2021), _Bayesian Analysis_ 16(2):667-718, and the
    // same algorithm Stan reports. Both the draws and the statistics are
    // committed under `rust/crates/sim/tests/fixtures/`, regenerated by
    // `scripts/gen_convergence_posterior_fixture.R`.
    //
    // The oracle has to be external. A camdl-side reimplementation compared
    // against camdl would agree with itself about any convention it got wrong
    // — the rank offset is `(r − 3/8) / (S − 2·3/8 + 1)`, and the `+ 1` is the
    // sort of detail that a same-author second implementation reproduces
    // faithfully and wrongly.

    /// Both fixture halves live beside the sim crate's other oracle TSVs.
    fn convergence_fixture(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../sim/tests/fixtures")
            .join(name)
    }

    /// `case → chains[chain][draw]`, from the committed draw fixture.
    fn load_convergence_chains() -> std::collections::BTreeMap<String, Vec<Vec<f64>>> {
        let path = convergence_fixture("convergence_chains.tsv");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {}", path.display(), e));
        let mut out: std::collections::BTreeMap<String, Vec<Vec<f64>>> = Default::default();
        for line in text.lines() {
            if line.starts_with('#') || line.starts_with("case\t") || line.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), 4, "expected 4 columns, got {:?}", f);
            let chain: usize = f[1].parse().unwrap();
            let draw: usize = f[2].parse().unwrap();
            let value: f64 = f[3].parse().unwrap();
            let case = out.entry(f[0].to_string()).or_default();
            if case.len() <= chain {
                case.resize(chain + 1, Vec::new());
            }
            assert_eq!(case[chain].len(), draw, "draws must arrive in order");
            case[chain].push(value);
        }
        out
    }

    /// `(case, statistic) → value`, `None` where posterior reports `NA`.
    fn load_convergence_reference()
        -> std::collections::BTreeMap<(String, String), Option<f64>> {
        let path = convergence_fixture("convergence_posterior_ref.tsv");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {}", path.display(), e));
        let mut out = std::collections::BTreeMap::new();
        for line in text.lines() {
            if line.starts_with('#') || line.starts_with("case\t") || line.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), 3, "expected 3 columns, got {:?}", f);
            let v = if f[2] == "NA" { None } else { Some(f[2].parse::<f64>().unwrap()) };
            out.insert((f[0].to_string(), f[1].to_string()), v);
        }
        out
    }

    /// The headline `rhat` this fit reports must be the rank-normalized
    /// split-R̂ of Vehtari et al. (2021), taken as
    /// `max(rank-normalized split-R̂, folded rank-normalized split-R̂)` — not
    /// the classic Gelman-Rubin (1992) statistic.
    ///
    /// The two disagree in the direction that matters. On the
    /// `within_chain_drift` case — chains whose means agree while each drifts
    /// across its own run (gh#84) — classic R̂ reads 1.0008 (inside any published healthy band)
    /// and the rank-normalized statistic reads 1.4280. Certifying that fit as
    /// converged is the silent-wrong-answer surface this test closes.
    #[test]
    fn rhat_matches_posterior_rank_normalized_reference() {
        let chains = load_convergence_chains();
        let reference = load_convergence_reference();
        assert!(!chains.is_empty(), "fixture must carry cases");
        let mut checked = 0;
        for (case, cs) in &chains {
            let want = reference
                .get(&(case.clone(), "rhat".to_string()))
                .unwrap_or_else(|| panic!("no reference rhat for case {case}"));
            let got = compute_rhat_ess(cs)
                .rank()
                .map_or(f64::NAN, |r| r.rhat);
            match want {
                // posterior declines to report (a constant draw set); camdl
                // must not invent a number either.
                None => assert!(!got.is_finite(),
                    "{case}: posterior reports NA, camdl must not report {got}"),
                Some(w) => {
                    assert!(got.is_finite(), "{case}: expected finite R̂ ≈ {w}, got {got}");
                    let rel = (got - w).abs() / w.abs();
                    assert!(rel < 1e-6,
                        "{case}: R̂ = {got}, posterior 1.7.0 = {w} (rel {rel:.3e})");
                    checked += 1;
                }
            }
        }
        assert!(checked >= 10, "expected ≥10 comparable cases, checked {checked}");
    }

    // ── ODE incidence across a hole: the bin reset must still fire ──────────
    //
    // `compute_ode_loglik` walks ODE snapshots, accumulates `cum_flows`, and
    // resets at each obs time. A hole keeps its time in the grid, so the reset
    // should fire across it (fixed-bin / pomp `accumvars` semantics): a missing
    // week still closes its weekly incidence bin — it must not merge two weeks
    // of incidence into the next observed bin. This mirrors the stochastic
    // `sparse_holes_reset.rs` test for the ODE-MLE loglik path.
    //
    // Probe: a deterministic inflow `--> R @ K`, observed as `incidence` with a
    // Normal likelihood `mean = projected`, on a weekly grid 7/14/21/28 with a
    // hole at t=14. With K=10/day the per-week tally is 70. We probe the t=21
    // bin (the week after the hole) by sweeping its datum and locating the
    // likelihood peak (the data value the model's projection most prefers):
    //   * reset fired at the hole  → projected@21 = 70  (one week)  → peak at 70
    //   * reset skipped (merge)     → projected@21 = 140 (two weeks) → peak at 140
    // The Normal observation likelihood is the He-et-al-2010 *discretized* PMF
    // (a ±0.5 continuity correction, not the continuous PDF), so we assert the
    // peak location (70, not 140) rather than a closed-form gap. ll(70) beating
    // both ll(71) and ll(140) pins projected@21 = one week ⇒ the reset fired.
    #[test]
    fn ode_incidence_reset_fires_across_hole() {
        use ir::{
            expr::{ConstExpr, Expr, ProjectedExpr},
            model::{
                Compartment, CompartmentKind, InitialConditions, OutputConfig,
                OutputSchedule, RegularOutputSchedule, SimulationConfig,
            },
            observation::{
                Likelihood, ObservationModel as IrObs, ObservationSchedule,
                NormalLikelihood, Projection,
            },
            parameter::{ParamValue, Parameter},
            transition::{DrawMethod, StoichiometryEntry, Transition},
            Model,
        };
        use sim::inference::{
            BoundObs, MultiStreamObsModel, ObsCell,
            multi_stream_obs::{StreamProjection, StreamSpec},
        };

        let k = 10.0; // deterministic inflow per day → 70/week at the weekly grid
        let weekly = 7.0 * k; // 70
        let sd = 5.0; // tight: a 70-unit residual (the merge error) is 14 sd → huge

        // Daily output schedule so a snapshot lands on every obs time
        // (compute_ode_loglik requires a snapshot at each obs time).
        let m = Model {
            constants: vec![],
            derived_compartments: vec![],
            reparameterizations: vec![],
            ic_grad: Default::default(),
            name: "ode_hole_reset".into(),
            version: "0.3".into(),
            time_unit: "days".into(),
            description: None,
            origin: None, origin_rata_die: None,
            compartments: vec![
                Compartment { name: "R".into(), kind: CompartmentKind::Integer },
            ],
            transitions: vec![
                Transition {
                    rate_state_grad: Default::default(),
                    name: "inflow".into(),
                    stoichiometry: vec![StoichiometryEntry("R".into(), 1)],
                    rate: Expr::Const(ConstExpr { value: k }),
                    metadata: None,
                    draw_method: DrawMethod::Deterministic,
                    rate_grad: Default::default(),
                    lineage: None,
                },
            ],
            noise_processes: vec![],
            ode_equations: vec![],
            time_functions: vec![],
            tables: vec![],
            interventions: vec![],
            observations: vec![
                IrObs {
                    name: "cases".into(),
                    source: "cases".into(),
                    columns: vec![
                        ir::observation::ObsColumn { name: "time".into(), role: ir::observation::ColumnRole::Time },
                        ir::observation::ObsColumn { name: "cases".into(), role: ir::observation::ColumnRole::Value(ir::parameter::ParamKind::Count) },
                    ],
                    scored: "cases".into(),
                    emit_schedule: Some(ObservationSchedule::AtTimes(vec![])),
                    stratum: vec![],
                    covers: None,
                    projection: Projection::CumulativeFlow("inflow".into()),
                    projection_state_grad: Default::default(),
                    likelihood: Likelihood::Normal(NormalLikelihood {
                        mean: ir::Diffable::new(Expr::Projected(ProjectedExpr { projected: () })),
                        sd: ir::Diffable::new(Expr::Const(ConstExpr { value: sd })),
                    }),
                },
            ],
            bindings: vec![],
            per_eval_bindings: vec![],
            parameters: vec![
                Parameter { name: "dummy".into(), value: ParamValue::Fixed { value: 0.0 }, param_kind: None, param_dim: None },
            ],
            initial_conditions: InitialConditions::constants({
                let mut h = HashMap::new();
                h.insert("R".into(), 0.0); h
            }),
            output: OutputConfig {
                // Daily snapshots 0..=28 so 7/14/21/28 each get one.
                times: OutputSchedule::Regular(RegularOutputSchedule {
                    start: 0.0, step: 1.0,
                }),
                trajectory: true, observations: false,
            },
            simulation: SimulationConfig {
                t_start: 0.0, t_end: 28.0,
                dt: Some(1.0), rng_seed: Some(1),
                integrator: Default::default(),
                t_end_anchor: None, t_start_anchor: None,
            },
            presets: vec![],
            model_structure: None, balance: None, identity_tracked_compartments: vec![], quantities: vec![], contrasts: vec![],
            lets: Vec::new(),
        };
        let compiled = Arc::new(CompiledModel::new(m).unwrap());
        let params = compiled.default_params.clone();
        let dt = 1.0;

        let times = vec![7.0, 14.0, 21.0, 28.0];
        let inflow_idx = compiled.model.transitions.iter()
            .position(|t| t.name == "inflow").unwrap();

        // Build an obs model with a hole at t=14 and the t=21 datum set to
        // `data21`. Returns the ODE loglik.
        let score = |data21: f64| -> f64 {
            let cells = vec![
                Some(ObsCell::Scalar(weekly)), // t=7
                None,                          // t=14 hole
                Some(ObsCell::Scalar(data21)), // t=21 (the probe)
                Some(ObsCell::Scalar(weekly)), // t=28
            ];
            let spec = StreamSpec::dense(
                compiled.model.simulation.t_start,
                StreamProjection::FlowSum(vec![inflow_idx]),
                compiled.model.observations[0].clone(),
                cells,
                times.clone(),
            );
            let obs_model = MultiStreamObsModel::new(
                BoundObs::bind(compiled.model.simulation.t_start, vec![spec]).unwrap().0,
                compiled.clone()).unwrap();
            sim::inference::compute_ode_loglik(&compiled, &obs_model, &times, dt, &params, dt).unwrap()
        };

        let ll_one_week  = score(weekly);        // data@21 = 70  (reset fired)
        let ll_near_one  = score(weekly + 1.0);  // data@21 = 71  (just off peak)
        let ll_two_weeks = score(2.0 * weekly);  // data@21 = 140 (merge)

        assert!(ll_one_week.is_finite() && ll_two_weeks.is_finite()
                && ll_near_one.is_finite(),
            "ODE loglik across a hole must be finite: one_week={ll_one_week}, \
             near={ll_near_one}, two_weeks={ll_two_weeks}");

        // Peak location: the t=21 datum the projection most prefers is the
        // projected value itself. If the reset fired at the hole, projected = 70
        // (one week) — so ll(70) is the maximum and beats both a neighbour (71)
        // and the merge value (140). If the reset had been (wrongly) skipped,
        // projected = 140 and ll(140) would be the maximum instead.
        assert!(ll_one_week > ll_near_one,
            "ll(70) must beat ll(71): the t=21 likelihood peak sits at the \
             projected value; projected = one week = {weekly}. Got ll(70)={ll_one_week} \
             vs ll(71)={ll_near_one}.");
        assert!(ll_one_week > ll_two_weeks,
            "post-hole bin must tally ONE week of incidence ({weekly}), not two \
             ({}). ll(70) must beat ll(140) — got ll(70)={ll_one_week} vs \
             ll(140)={ll_two_weeks}. ll(140) ≥ ll(70) would mean the hole \
             suppressed the incidence-bin reset (merged two weeks into one bin).",
            2.0 * weekly);
        // The merge value is far in the tail of the one-week-centred density:
        // the gap must be large (not a numerical wobble). With `sd` = 5 the
        // residual at 140 is 70 = 14·sd — many nats below the peak.
        assert!(ll_one_week - ll_two_weeks > 10.0,
            "the merge datum (140) must score MUCH worse than one week (70) — a \
             large gap is only possible if projected ≈ 70. Got gap = {}",
            ll_one_week - ll_two_weeks);
    }

    /// gh#585: the declared holdout is applied at fit load —
    /// `holdout_after` truncates training, `[data.holdout]` files are
    /// tail-only validated, and the applied window rides on the run config
    /// for the fit.meta.json record.
    mod holdout_build {
        use crate::fit::config_v2::Problem;
        use crate::fit::runner::FitRunConfig;
        use crate::fit::training_partition::PartitionRule;

        /// Minimal v2 fit.toml against the seir_observations golden IR:
        /// weekly_cases at t = 7, 14, 21, 28, 35; dt = 1; optional
        /// `holdout_after` value (verbatim TOML) and optional
        /// `[data.holdout]` file for the stream.
        fn fixture(
            dir: &std::path::Path,
            holdout_after: Option<&str>,
            holdout_tsv: Option<&str>,
        ) -> Problem {
            let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap();
            let ir_path = format!(
                "{}/../../../ocaml/golden/seir_observations.ir.json", manifest);
            let data_path = dir.join("obs.tsv");
            std::fs::write(&data_path,
                "time\tweekly_cases\n7\t1\n14\t2\n21\t3\n28\t4\n35\t5\n").unwrap();
            let holdout_after_line = holdout_after
                .map(|h| format!("holdout_after = {h}\n"))
                .unwrap_or_default();
            let holdout_table = match holdout_tsv {
                Some(tsv) => {
                    let hp = dir.join("holdout.tsv");
                    std::fs::write(&hp, tsv).unwrap();
                    format!("[data.holdout]\nweekly_cases = \"{}\"\n", hp.display())
                }
                None => String::new(),
            };
            let fit_toml_path = dir.join("fit.toml");
            let toml_src = format!(r#"
store = "{}"

[model]
camdl = "{ir_path}"

[data]
{holdout_after_line}
[data.observations]
weekly_cases = "{}"

{holdout_table}
[estimate.I0]
bounds = [1, 1000]
start  = 5

[fixed]
sigma    = 0.25
gamma    = 0.3
rho      = 0.5
k        = 10.0
p_detect = 0.5
N0       = 1000
beta     = 0.1

[method]
algorithm  = "if2"
backend    = "chain_binomial"
chains     = 1
particles  = 100
iterations = 1
cooling    = 0.5

[config]
dt = 1.0
"#, dir.display(), data_path.display());
            std::fs::write(&fit_toml_path, toml_src).unwrap();
            Problem::load(&fit_toml_path.to_string_lossy()).expect("fit.toml parse")
        }

        fn test_dir(tag: &str) -> std::path::PathBuf {
            let d = std::env::temp_dir().join(format!(
                "camdl_holdout_{}_{}_{}", tag, std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
            std::fs::create_dir_all(&d).unwrap();
            d
        }

        fn build(fit: &Problem) -> Result<FitRunConfig, String> {
            FitRunConfig::build(fit, None, &crate::fit::steps::ResolvedSteps::None, 1, 100, 1, 0.5, 50, 1, false)
        }

        #[test]
        fn holdout_after_truncates_training() {
            let dir = test_dir("truncate");
            let fit = fixture(&dir, Some("21.0"), None);
            let config = build(&fit).expect("holdout_after must build");
            // Training excludes t > 21: union grid and every stream cut.
            let max_t = config.observations.iter()
                .map(|o| o.time).fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(max_t, 21.0, "union grid must end at the training window");
            for s in &config.streams {
                assert!(s.data.iter().all(|o| o.time <= 21.0),
                    "stream '{}' retains a withheld observation", s.name);
                assert_eq!(s.data.len(), 3, "t = 7, 14, 21 remain");
                assert_eq!(s.cells.len(), 3, "cells stay parallel to data");
                assert_eq!(s.aux.len(), 3, "aux stays parallel to data");
            }
            let p = &config.training_partition;
            assert_eq!(p.rule(), PartitionRule::Cutoff { at: 21.0 });
            assert_eq!(p.extent(), 21.0, "the partition must ride on the run config");
            assert_eq!(p.rows("weekly_cases"), 3);
        }

        #[test]
        fn no_declaration_trains_every_row() {
            let dir = test_dir("none");
            let fit = fixture(&dir, None, None);
            let config = build(&fit).expect("plain fit must build");
            assert_eq!(config.training_partition.rule(), PartitionRule::All);
            assert_eq!(config.training_partition.rows("weekly_cases"), 5);
            assert_eq!(config.training_partition.extent(), 35.0);
            assert_eq!(config.observations.len(), 5, "nothing truncated");
        }

        #[test]
        fn holdout_after_outside_observed_range_errors() {
            // At/after the last observation: nothing withheld — the inert
            // declaration gh#585 exists to kill. Hard error.
            let dir = test_dir("late");
            let fit = fixture(&dir, Some("35.0"), None);
            let err = match build(&fit) { Err(e) => e, Ok(_) => panic!("inert holdout_after must error") };
            assert!(err.contains("inert") || err.contains("withheld"),
                "must say nothing would be withheld: {err}");
            // Before the end of the first row (days 0–6, ending at 7): no
            // training data. A cutoff at 7 trains that row.
            let dir = test_dir("early");
            let fit = fixture(&dir, Some("6.0"), None);
            let err = match build(&fit) { Err(e) => e, Ok(_) => panic!("empty-training holdout_after must error") };
            assert!(err.contains("no training data"),
                "must say no training data would remain: {err}");
        }

        #[test]
        fn holdout_after_accepts_anchored_spec() {
            // The shared gh#626 grammar: `last_obs - 1 week` = 35 − 7 = 28.
            let dir = test_dir("anchored");
            let fit = fixture(&dir, Some("\"last_obs - 1 week\""), None);
            let config = build(&fit).expect("anchored holdout_after must build");
            assert_eq!(config.training_partition.rule(), PartitionRule::Cutoff { at: 28.0 });
            assert_eq!(config.training_partition.extent(), 28.0);
            assert_eq!(config.observations.len(), 4, "t = 7..28 remain");
        }

        #[test]
        fn explicit_holdout_must_be_tail_only() {
            // A holdout file strictly after the training tail binds; the
            // partition's extent is the end of the last training row.
            let dir = test_dir("tail");
            let fit = fixture(&dir, None,
                Some("time\tweekly_cases\n42\t6\n49\t7\n"));
            let config = build(&fit).expect("tail holdout files must build");
            assert_eq!(config.training_partition.rule(), PartitionRule::SeparateFiles);
            assert_eq!(config.training_partition.extent(), 35.0);
            assert_eq!(config.observations.len(), 5,
                "training streams are left whole");

            // An interleaved holdout is refused; the message names h-block
            // validation.
            let dir = test_dir("interleaved");
            let fit = fixture(&dir, None,
                Some("time\tweekly_cases\n21\t9\n42\t6\n"));
            let err = match build(&fit) { Err(e) => e, Ok(_) => panic!("interleaved holdout must error") };
            assert!(err.contains("h-block"),
                "must name the h-block follow-up: {err}");
        }

        #[test]
        fn unknown_holdout_stream_errors() {
            let dir = test_dir("unknown");
            let mut fit = fixture(&dir, None,
                Some("time\tweekly_cases\n42\t6\n"));
            let data = fit.data.as_mut().unwrap();
            let map = data.holdout.as_mut().unwrap();
            let path = map.shift_remove("weekly_cases").unwrap();
            map.insert("no_such_stream".into(), path);
            let err = match build(&fit) { Err(e) => e, Ok(_) => panic!("unknown holdout stream must error") };
            // The refusal `fit run` gives before any build (the key names no
            // source), naming the sources to choose from.
            assert!(err.contains("no_such_stream")
                    && err.contains("Available sources: detection, weekly_cases"),
                "must name the unknown stream and the sources it could name: {err}");
        }
    }

    // ── parse_time_spec (gh#626) ────────────────────────────────────────────

    #[test]
    fn time_spec_absolute_forms() {
        assert_eq!(parse_time_spec("--to", "120", None, "days").unwrap(),
                   TimeSpec::Absolute(120.0));
        // Dates need an origin; resolved via caltime.
        let got = parse_time_spec("--to", "date(\"2020-01-11\")",
                                  Some("2020-01-01"), "days").unwrap();
        assert_eq!(got, TimeSpec::Absolute(10.0));
        let bare = parse_time_spec("--to", "2020-01-11",
                                   Some("2020-01-01"), "days").unwrap();
        assert_eq!(bare, TimeSpec::Absolute(10.0));
        let err = parse_time_spec("--to", "2020-01-11", None, "days").unwrap_err();
        assert!(err.contains("origin"), "dates without origin must say so: {err}");
    }

    #[test]
    fn time_spec_anchored_forms() {
        assert_eq!(parse_time_spec("--to", "last_obs", None, "days").unwrap(),
                   TimeSpec::Anchored(ir::anchor::AnchoredTime { anchor: ObsAnchor::Last, offset: 0.0 }));
        assert_eq!(parse_time_spec("--to", "last_obs + 8 weeks", None, "days").unwrap(),
                   TimeSpec::Anchored(ir::anchor::AnchoredTime { anchor: ObsAnchor::Last, offset: 56.0 }));
        assert_eq!(parse_time_spec("--to", "first_obs - 1 week", None, "days").unwrap(),
                   TimeSpec::Anchored(ir::anchor::AnchoredTime { anchor: ObsAnchor::First, offset: -7.0 }));
        // Unit conversion into model units: weeks over a weekly model.
        assert_eq!(parse_time_spec("--to", "last_obs + 2 weeks", None, "weeks").unwrap(),
                   TimeSpec::Anchored(ir::anchor::AnchoredTime { anchor: ObsAnchor::Last, offset: 2.0 }));
    }

    #[test]
    fn time_spec_rejections_carry_hints() {
        // Commuted order: rejected, hint names the canonical spelling.
        let err = parse_time_spec("--to", "8 weeks + last_obs", None, "days").unwrap_err();
        assert!(err.contains("anchor first") && err.contains("last_obs + 8 weeks"),
            "commuted form must hint the canonical order: {err}");
        // DSL tick spelling: rejected, hint strips the tick.
        let err = parse_time_spec("--to", "last_obs + 8 'weeks", None, "days").unwrap_err();
        assert!(err.contains("tick") && err.contains("plain word"),
            "tick unit must hint the plain spelling: {err}");
        // Unknown unit, trailing tokens, negative N.
        assert!(parse_time_spec("--to", "last_obs + 8 fortnights", None, "days").is_err());
        assert!(parse_time_spec("--to", "last_obs + 8 weeks extra", None, "days").is_err());
        assert!(parse_time_spec("--to", "last_obs + -8 weeks", None, "days").is_err());
    }

    // docs/dev/proposals/2026-11-16-calendar-durations-by-position.md: under
    // a calendar origin a month or year offset from an observation anchor is
    // refused with the DSL's hint, since the DSL refuses
    // `to = last_obs + 6 'months` (E321); without an origin it stays the
    // average span, as in the DSL.
    #[test]
    fn time_spec_calendar_offset_from_an_anchor_is_refused_under_an_origin() {
        let err = parse_time_spec("--to", "last_obs + 6 months", Some("2020-01-01"), "days")
            .unwrap_err();
        assert_eq!(err,
            "--to = \"last_obs + 6 months\": calendar duration `6 months` cannot move \
             `last_obs`, an observation anchor, whose date is known only when the model \
             runs. A calendar month from a date depends on which date it is, and the \
             one-step calendar rule resolves a step only from a date known when the \
             model compiles. State the offset in days: \"last_obs + 183 days\" \
             (≈ 6 months).");
        let err = parse_time_spec("holdout_after", "first_obs - 1 year", Some("2020-01-01"), "days")
            .unwrap_err();
        assert!(err.contains("\"first_obs - 365 days\" (≈ 1 year)"), "{err}");
        // `pfilter --score-from` reads the same grammar (pfilter.rs, the
        // `--score-from` window) and is refused the same way.
        let err = parse_time_spec("--score-from", "last_obs - 1 months", Some("2020-01-01"), "days")
            .unwrap_err();
        assert!(err.starts_with("--score-from = \"last_obs - 1 months\": calendar duration \
                                 `1 months` cannot move `last_obs`")
                && err.contains("\"last_obs - 30 days\" (≈ 1 months)"), "{err}");
        assert_eq!(parse_time_spec("--to", "last_obs + 1 months", None, "days").unwrap(),
                   TimeSpec::Anchored(ir::anchor::AnchoredTime {
                       anchor: ObsAnchor::Last, offset: 365.2425 / 12.0 }));
    }

    // ── Support-keyed transforms: the near-bound report and the refusal
    //    of a start on an end ────────────────────────────────────────────

    fn domain_param(name: &str, transform: Transform, initial: f64) -> EstimatedParam {
        EstimatedParam {
            name: name.into(), index: 0, initial, transform,
        }
    }

    /// A simplex member's log-ratio step is its own
    /// `[method.perturbation]` SD, else the simplex default of its box —
    /// (hi − lo)/6 on the interval map — and not the member's step in its
    /// own z.
    #[test]
    fn a_simplex_member_keeps_its_log_ratio_default_step() {
        use super::super::config_v2::SimplexGroup;
        let if2: super::super::config_v2::Algorithm = toml::from_str(
            "algorithm = \"if2\"\nbackend = \"chain_binomial\"\nchains = 1\nparticles = 10\n\
             iterations = 1\ncooling = 0.5\n[perturbation]\np2 = 0.3\n").unwrap();
        let domains: indexmap::IndexMap<String, Transform> = [
            ("p1".to_string(), Transform::Interval { lo: 0.0, hi: 1.0 }),
            ("p2".to_string(), Transform::Interval { lo: 0.0, hi: 1.0 }),
        ].into_iter().collect();
        let group = [SimplexGroup { params: vec!["p1".into(), "p2".into()] }];
        let steps = crate::fit::steps::resolve_steps(&if2, &domains, &group).expect("resolves");
        let index: HashMap<String, usize> = [("p1".to_string(), 0), ("p2".to_string(), 1)].into_iter().collect();
        let groups = resolve_simplex_groups(&group, &index, &steps.simplex_sds().expect("IF2"))
            .expect("groups");
        assert_eq!(groups[0].sds.iter().map(|sd| sd.get()).collect::<Vec<_>>(), vec![1.0 / 6.0, 0.3]);
    }

    /// A box finite at both ends reports an estimate within
    /// `NEAR_BOUND_FRACTION` of its width of either end; a half-infinite
    /// domain reports none.
    #[test]
    fn near_a_bound_is_for_boxes_finite_at_both_ends() {
        let boxed = domain_param("b", Transform::Interval { lo: 0.0, hi: 2.0 }, 1.0);
        assert_eq!(near_a_bound(&boxed, 0.01), Some((0.0, "lower")));
        assert_eq!(near_a_bound(&boxed, 0.03), None);
        assert_eq!(near_a_bound(&boxed, 1.995), Some((2.0, "upper")));
        assert_eq!(near_a_bound(&boxed, 1.0), None);
        let log = domain_param("g", Transform::LogInterval { lo: 0.01, hi: 0.26 }, 0.1);
        assert_eq!(near_a_bound(&log, 0.0119), Some((0.01, "lower")));
        assert_eq!(near_a_bound(&log, 0.258), Some((0.26, "upper")));
        let half = domain_param("k", Transform::LowerBounded { lo: 0.0 }, 0.5);
        assert_eq!(near_a_bound(&half, 1e-9), None, "[0, ∞) has no width to take 1% of");
        let line = domain_param("r", Transform::Identity, 0.0);
        assert_eq!(near_a_bound(&line, -1e9), None);
    }

    /// A start exactly on a bound is refused, once per
    /// parameter, naming the bound, the chains, where the start came from
    /// and an interior value to start from instead.
    #[test]
    fn a_start_on_an_end_is_refused_with_an_interior_value_to_use() {
        use super::super::chain_starts::{ChainStart, InitSource};
        let specs = vec![
            domain_param("rho", Transform::Interval { lo: 0.0, hi: 1.0 }, 0.5),
            domain_param("kappa", Transform::LowerBounded { lo: 0.0 }, 0.5),
            domain_param("beta", Transform::LogInterval { lo: 0.05, hi: 0.26 }, 0.1),
        ];
        let start = |chain_id: usize, rho: f64, kappa: f64, beta: f64| ChainStart {
            chain_id,
            values: [("rho".to_string(), rho), ("kappa".to_string(), kappa),
                     ("beta".to_string(), beta)].into_iter().collect(),
            source: InitSource::SeededBase,
        };
        let err = starts_on_an_end(&specs, &[start(0, 1.0, 0.0, 0.26), start(1, 1.0, 0.3, 0.1)])
            .expect("starts on a bound are refused");
        assert_eq!(err.matches("starts on its").count(), 3, "one line per parameter: {err}");
        assert!(err.contains("`rho` starts on its upper bound 1 (chain 0, 1"), "{err}");
        assert!(err.contains("e.g. at 0.99"), "{err}");
        assert!(err.contains("`kappa` starts on its lower bound 0 (chain 0,"), "{err}");
        assert!(err.contains("e.g. at 0.01"), "{err}");
        assert!(err.contains("`beta` starts on its upper bound 0.26") && err.contains("e.g. at 0.2579"),
            "{err}");
        assert!(err.contains("`start` in [estimate]"), "{err}");
        assert!(err.contains("nl-sbplx (ODE backend only)") && err.contains("profile"), "{err}");
        assert!(starts_on_an_end(&specs, &[start(0, 0.5, 0.3, 0.1)]).is_none());
    }

    /// Proposal 2026-12-10: simplex group members move in log-ratio space
    /// (`SimplexGroup::perturb`), never through `Transform::Interval`, so
    /// `preflight_transform_row` must NOT emit `CompressedLogitPosition` for a
    /// small simplex fraction like `E_0 = 2e-5` (`|logit(2e-5)| ≈ 10.8 > 2`),
    /// while still emitting it for a non-simplex interval parameter near its bound.
    #[test]
    fn preflight_skips_compressed_logit_warning_for_simplex_members() {
        let unit = Transform::Interval { lo: 0.0, hi: 1.0 };
        let specs = [
            (EstimatedParam { index: 0, name: "S_0".into(), initial: 0.03, transform: unit }, true),
            (EstimatedParam { index: 1, name: "E_0".into(), initial: 2e-5, transform: unit }, true),
            (EstimatedParam { index: 2, name: "R_0".into(), initial: 0.96998, transform: unit }, true),
            (EstimatedParam { index: 3, name: "rho".into(), initial: 0.001, transform: unit }, false),
        ];
        let collector = DiagnosticCollector::new("if2");
        for (spec, is_simplex) in &specs {
            let (tname, pos) = preflight_transform_row(spec, *is_simplex, &collector);
            if *is_simplex {
                assert!(tname.starts_with("simplex"), "expected simplex transform label: {tname}");
                assert!(pos.contains("(log-ratio)"), "expected log-ratio label: {pos}");
            }
        }
        let compressed_params: Vec<String> = collector.snapshot().iter().filter_map(|d| match &d.kind {
            DiagnosticKind::CompressedLogitPosition { param, .. } => Some(param.clone()),
            _ => None,
        }).collect();
        assert_eq!(
            compressed_params,
            vec!["rho".to_string()],
            "CompressedLogitPosition must fire for non-simplex `rho` only, never for simplex members"
        );
    }

    #[test]
    fn prior_truncation_warnings_flag_cut_mass_and_skip_untruncated() {
        use super::super::config_v2::{EstimatePriorSpec, EstimateSpecV2};
        use ir::parameter::{BetaPrior, ExponentialPrior, ParamKind, ParamValue, Parameter, PriorDist, PriorSpec};

        let sigma_se = Parameter {
            name: "sigmaSE".into(),
            value: ParamValue::Estimated {
                init: Some(0.1),
                bounds: None,
                prior: PriorSpec::Dist(PriorDist::Exponential(ExponentialPrior { rate: 20.8 })),
            },
            param_kind: Some(ParamKind::Positive),
            param_dim: None,
        };
        let rho = Parameter {
            name: "rho".into(),
            value: ParamValue::Estimated {
                init: Some(0.5),
                bounds: None,
                prior: PriorSpec::Dist(PriorDist::Beta(BetaPrior { alpha: 12.0, beta: 8.0 })),
            },
            param_kind: Some(ParamKind::Probability),
            param_dim: None,
        };
        let mut model = model_with_param(sigma_se);
        model.parameters.push(rho);

        // Full domains [0, inf) and [0, 1]: zero mass cut off -> no warnings.
        let mut wide = indexmap::IndexMap::new();
        wide.insert("sigmaSE".into(), EstimateSpecV2 { bounds: None, prior: None, start: None, starts: None });
        wide.insert("rho".into(), EstimateSpecV2 { bounds: None, prior: None, start: None, starts: None });
        assert!(prior_truncation_warnings(&wide, &model).is_empty());

        // Narrowed bounds cutting ~60% of sigmaSE below 0.044 and ~30% of rho above 0.66.
        let mut narrow = indexmap::IndexMap::new();
        narrow.insert(
            "sigmaSE".into(),
            EstimateSpecV2 { bounds: Some((0.044, 0.18)), prior: None, start: None, starts: None },
        );
        narrow.insert(
            "rho".into(),
            EstimateSpecV2 {
                bounds: Some((0.0, 0.66)),
                prior: Some(EstimatePriorSpec::Dist(PriorDist::Beta(BetaPrior { alpha: 12.0, beta: 8.0 }))),
                start: None,
                starts: None,
            },
        );
        let warns = prior_truncation_warnings(&narrow, &model);
        assert_eq!(warns.len(), 2, "expected 2 truncation warnings, got: {warns:?}");
        assert!(warns[0].contains("sigmaSE") && warns[0].contains("below 0.044"), "{}", warns[0]);
        assert!(warns[1].contains("rho") && warns[1].contains("above 0.66"), "{}", warns[1]);
    }

    #[test]
    fn start_box_allows_unwalled_search_and_rejects_out_of_bounds_starts() {
        use super::super::config_v2::EstimateSpecV2;
        use ir::parameter::{ParamKind, ParamValue, Parameter, PriorSpec};

        let r0 = Parameter {
            name: "R0".into(),
            value: ParamValue::Estimated { init: Some(25.0), bounds: None, prior: PriorSpec::Flat },
            param_kind: Some(ParamKind::Positive),
            param_dim: None,
        };
        let sigma = Parameter {
            name: "sigma".into(),
            value: ParamValue::Estimated {
                init: Some(40.0),
                bounds: Some((5.0, 2000.0)),
                prior: PriorSpec::Flat,
            },
            param_kind: Some(ParamKind::Rate),
            param_dim: None,
        };
        let mut model = model_with_param(r0);
        model.parameters.push(sigma);

        // R0 has NO search wall ([0, inf)), only a finite start box [10, 189].
        let mut est = indexmap::IndexMap::new();
        est.insert("R0".into(), EstimateSpecV2 { bounds: None, prior: None, start: None, starts: Some((10.0, 189.0)) });
        est.insert(
            "sigma".into(),
            EstimateSpecV2 { bounds: Some((5.0, 2000.0)), prior: None, start: None, starts: Some((14.45, 205.0)) },
        );
        validate_start_boxes(&est, &model).expect("valid start boxes pass");

        let base_specs = vec![
            EstimatedParam {
                name: "R0".into(),
                index: 0,
                initial: 25.0,
                transform: Transform::LowerBounded { lo: 0.0 },
            },
            EstimatedParam {
                name: "sigma".into(),
                index: 1,
                initial: 40.0,
                transform: Transform::LogInterval { lo: 5.0, hi: 2000.0 },
            },
        ];
        let draw_specs = build_start_draw_specs(&base_specs, &est, &model).expect("draw specs build");
        assert_eq!(base_specs[0].bounds(), (0.0, f64::INFINITY), "search transform stays unwalled");
        assert_eq!(draw_specs[0].bounds(), (10.0, 189.0), "start-draw box uses [10, 189]");
        assert!(draw_specs[0].transform.log_spaced(), "positive start box with lo > 0 is log-spaced");
        assert_eq!(draw_specs[1].bounds(), (14.45, 205.0));

        // Drawing 8 LHS starts succeeds even though R0 has infinite search bounds,
        // and every R0 start lands inside [10, 189].
        let resolved = super::super::chain_starts::build_resolved_view_for_init(&model, &[25.0, 40.0], &base_specs);
        let priors = vec![];
        let ctx = super::super::chain_starts::StartContext {
            resolved: &resolved,
            base_specs: &base_specs,
            draw_specs: &draw_specs,
            priors: &priors,
        };
        let rs = super::super::chain_starts::ResolvedStarts {
            rule: super::super::starts::ChainStarts::Spread(super::super::starts::Spread::Lhs),
            source: None,
        };
        let drawn = super::super::chain_starts::draw_chain_starts(&ctx, &rs, 8, 42).expect("LHS draws inside starts box");
        assert_eq!(drawn.starts.len(), 8);
        for cs in &drawn.starts {
            let r0 = cs.values["R0"];
            let sig = cs.values["sigma"];
            assert!(r0 > 10.0 && r0 < 189.0, "R0 start {r0} outside [10, 189]");
            assert!(sig > 14.45 && sig < 205.0, "sigma start {sig} outside [14.45, 205]");
        }

        // Starts box reaching outside resolved bounds is refused.
        let mut bad = est.clone();
        bad.get_mut("sigma").unwrap().starts = Some((1.0, 205.0));
        let err = validate_start_boxes(&bad, &model).unwrap_err();
        assert!(err.contains("reaches outside resolved bounds"), "{err}");

        // Inverted starts box is refused.
        let mut inv = est.clone();
        inv.get_mut("R0").unwrap().starts = Some((50.0, 10.0));
        let err = validate_start_boxes(&inv, &model).unwrap_err();
        assert!(err.contains("lower < upper"), "{err}");
    }
}
