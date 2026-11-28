//! Core inference traits: ProcessModel, DensityProcess, ObservationModel.
//!
//! These traits define the interface between inference algorithms and
//! model implementations. All algorithms (PF, IF2, PMMH, PGAS) program
//! against these traits rather than concrete closure types.
//!
//! Design rationale:
//! - `ProcessModel`: any stochastic process that can simulate forward.
//!   PF, IF2, PMMH all need this.
//! - `DensityProcess`: extends ProcessModel with transition density
//!   evaluation. Only chain-binomial implements this. PGAS requires it
//!   (compile-time enforcement via trait bound).
//! - `ObservationModel`: maps latent state to data likelihood. Always
//!   takes `params` — IF2 needs per-particle params, PGAS/PMMH need
//!   updated params each sweep/step for obs-level parameter estimation.
//! - `Resettable`: state lifecycle — reset flow accumulators between
//!   observation intervals. On the state type, not the obs model.

use crate::error::SimError;
use crate::rng::StatefulRng;

/// Trait bound for particle state types that support observation-interval resets.
///
/// After each observation time, the inference algorithm resets accumulators
/// (e.g., flow counters for incidence projection). The accumulators belong to
/// the state, so the reset is a method of the state type.
pub trait Resettable {
    /// Reset observation-interval accumulators to zero.
    fn reset_accumulators(&mut self);
}

/// A stochastic process model that can simulate forward in time.
///
/// Owns the model structure (compartments, transitions, stoichiometry)
/// and provides methods to initialize state, advance by one timestep,
/// and allocate reusable scratch buffers.
///
/// Generic over State and Scratch to support different backends
/// (chain-binomial, Gillespie) without boxing.
pub trait ProcessModel: Send + Sync {
    /// Particle state type.
    /// - `Clone`: resampling copies particles.
    /// - `Send`: rayon propagates particles across threads.
    /// - `Resettable`: algorithms reset flow accumulators between observations.
    type State: Clone + Send + Resettable;

    /// Pre-allocated scratch buffers, one per particle.
    /// Avoids heap allocation in the inner loop.
    type Scratch: Send;

    /// Number of integer compartments (for sizing).
    fn n_compartments(&self) -> usize;

    /// Number of transitions (for sizing flow accumulators).
    fn n_transitions(&self) -> usize;

    /// Draw one initial state, `x₀ ~ p(· | params)`.
    ///
    /// The `ProcessModel`-level face of
    /// [`CompiledModel::initial_state_draw`](crate::compiled_model::CompiledModel::initial_state_draw).
    /// Every caller of this trait is a stochastic filter, so every caller wants
    /// a draw; the mean, the density and its gradient are asked of the
    /// `CompiledModel` directly.
    ///
    /// `rng` is the stream the returned state is drawn from, and for a model
    /// whose `init {}` declares a law it is consumed, so pass the stream whose
    /// spread you want (per-particle, not shared). For a deterministic
    /// `init {}` nothing is consumed and the returned state is the `init {}`
    /// evaluation.
    fn initial_state_draw(
        &self,
        params: &[f64],
        rng: &mut StatefulRng,
    ) -> Result<Self::State, SimError>;

    /// Advance state by one timestep.
    ///
    /// This is the hot path — called n_particles × n_substeps × n_obs times.
    /// Must not allocate. Uses scratch buffers for temporaries.
    ///
    /// `due_effects` lists every effect (always-active events and scheduled
    /// interventions) that fires at the end of this substep (`t + dt`): the
    /// batch of the run's [`crate::effect_plan::EffectPlan`] at the firing
    /// instant the driver's schedule landed on. It is empty on every
    /// off-boundary substep. The process splits it by kind via
    /// [`crate::effects::split_due_batch`]: events at the propose stage (fused
    /// with the kernel draw), interventions at the intervene stage (after the
    /// advance). The instant comes from the plan, not from the substep, so an
    /// off-grid observation time cannot shift it.
    fn step(
        &self,
        state: &mut Self::State,
        params: &[f64],
        t: f64,
        dt: f64,
        // The per-eval prologue (the rate bindings that depend only on
        // parameters and tables), staged once at this filter's θ-stable boundary (the whole filter for
        // PF/PMMH; per particle for IF2; per sweep for PGAS) and lent into the
        // rate eval. `None` ⇒ evaluated on demand, with identical results. The
        // implementation must not stage it here: that would re-stage it every
        // substep, defeating the hoist.
        per_eval: Option<&[f64]>,
        rng: &mut StatefulRng,
        scratch: &mut Self::Scratch,
        due_effects: &[usize],
    ) -> Result<(), SimError>;

    /// Allocate a fresh scratch buffer sized for this model.
    fn new_scratch(&self) -> Self::Scratch;

    /// The underlying `CompiledModel`, when this process wraps one.
    ///
    /// Default `None` so test processes with no model (e.g. `CountingProcess`
    /// in `tests/pf_watchdog.rs`) need not synthesize one; such a process has
    /// no effects and no per-eval prologue. `ChainBinomialProcess` returns
    /// `Some`, which lets the generic PF/IF2 drivers reach the model to stage
    /// the per-eval prologue and to build the effect timeline, whose
    /// construction runs the inference refusals. Named distinctly from
    /// `DensityProcess::compiled_model` (PGAS-only, infallible `&CompiledModel`)
    /// to avoid a two-trait method-name collision.
    fn try_compiled_model(&self) -> Option<&crate::compiled_model::CompiledModel> {
        None
    }

    /// The clock this process's dynamics fire effects on, for a filter stepping
    /// it at `dt`. The step arrives per call, as it does
    /// for `step`, because a process stores none. Every process the particle
    /// filters drive is a fixed-step discrete-time process, hence the default.
    fn fire_clock(&self, dt: f64) -> crate::effect_plan::FireClock {
        crate::effect_plan::FireClock::Grid { dt }
    }

    /// Apply `plan`'s origin batch — the effects at `t_start` — to one
    /// particle's starting state, after `initial_state_draw` and before the
    /// first step or any observation at `t_start` is scored. `params` is
    /// this particle's θ (IF2: its own perturbed θ); `dt` the filter's step, for
    /// amount evaluation. A no-op when the batch is empty. The default refuses a
    /// non-empty batch: a process that cannot apply effects must not drop one.
    fn apply_origin(
        &self,
        state: &mut Self::State,
        plan: &crate::effect_plan::EffectPlan,
        params: &[f64],
        t_start: f64,
        dt: f64,
    ) -> Result<(), SimError> {
        let _ = (state, params, t_start, dt);
        if plan.at_origin().is_empty() {
            Ok(())
        } else {
            Err(SimError::Validation(
                "this process model cannot apply effects at t_start".to_string(),
            ))
        }
    }
}

/// Observation model: maps latent state to data likelihood.
///
/// Encapsulates projection (state → observable quantity), likelihood
/// evaluation, sampling, and mean computation. Handles multi-stream
/// observations internally.
///
/// The `obs_idx` parameter indexes into the observation time series.
/// `params` is always passed — IF2 uses per-particle params, PGAS/PMMH
/// pass updated params each sweep/step, because the observation likelihood
/// is in general a function of params (e.g., sigma_se for overdispersion).
pub trait ObservationModel<S>: Send + Sync {
    /// Joint log p(y_{obs_idx} | state, params) across all streams.
    ///
    /// The one scoring method inference requires: every algorithm
    /// (PF, IF2, PMMH, PGAS) calls it for particle weighting.
    fn log_likelihood(&self, state: &S, obs_idx: usize, params: &[f64]) -> f64;

    /// Per-stream breakdown of [`log_likelihood`]: one log-likelihood
    /// contribution per stream, whose sum equals the joint `log_likelihood`.
    /// A stream not scheduled at this index or a hole contributes
    /// `0.0`. Default is empty (impls with no stream breakdown — e.g.
    /// `NullObsModel` — need not override). Uses no RNG.
    fn log_likelihood_per_stream(
        &self, _state: &S, _obs_idx: usize, _params: &[f64],
    ) -> Vec<f64> {
        Vec::new()
    }

    /// The scoring likelihood: per stream, the log-likelihood of the
    /// held-out value at `obs_idx` under `state`, NaN for a stream holding no
    /// held-out value there. It never enters the weights. Default is empty (an
    /// impl with no held-out values). Uses no RNG.
    fn held_out_log_likelihood_per_stream(
        &self, _state: &S, _obs_idx: usize, _params: &[f64],
    ) -> Vec<f64> {
        Vec::new()
    }

    /// Whether some stream holds a held-out value at `obs_idx`. Default
    /// `false`: an observation model with no held-out values.
    fn holds_held_out_at(&self, _obs_idx: usize) -> bool {
        false
    }

    /// What the live particles managed at observation `obs_idx`, one record
    /// per declared stream, for a filter whose every weight there was `-inf`:
    /// the projection range, how many particles scored `-inf`, and which guard
    /// produced it ([`StreamAttempt`](crate::inference::obs_attempt::StreamAttempt)).
    /// Failure path only: it re-scores the live particles. `live` holds only
    /// particles the process model did not already kill, and `n_dead` counts
    /// the others. Uses no RNG. Default is empty (an impl with no stream
    /// breakdown has nothing to say).
    fn collapse_attempts(
        &self, _obs_idx: usize, _live: &[&S], _n_dead: usize, _params: &[f64],
    ) -> Vec<crate::inference::obs_attempt::StreamAttempt> {
        Vec::new()
    }

    /// Number of observation times.
    fn n_observations(&self) -> usize;

    /// Observation time at index `obs_idx`.
    fn obs_time(&self, obs_idx: usize) -> f64;

    /// The first index at which some stream actually observes something —
    /// the step IC-free inference pins `x₀` on and leaves out of the
    /// log-likelihood (`SMCConfig::skip_first_obs_from_loglik`). It is index
    /// 0 only when index 0 carries an observation: a reset-only boundary (a
    /// declared period opening after the run's start) or a leading hole
    /// carries none, and skipping that step would drop a zero and count the
    /// real first observation. `None` when nothing is observed.
    fn first_observation_idx(&self) -> Option<usize> {
        (0..self.n_observations()).find(|&obs_idx| self.assimilates_at(obs_idx))
    }

    /// Whether the filter assimilates at union index `obs_idx`: some stream
    /// scheduled there holds an observed value. Every stream observed
    /// at that index is then scored in the one joint update. A stop where
    /// nothing is observed (every scheduled stream's row `NA`, or only a
    /// declared period opening) exists so the accumulators fold and reset
    /// there; a filter stopping at it adds no likelihood term, opens no
    /// collapse-check window and does not resample. Default `true`: an
    /// observation model with no notion of a missing value observes at every
    /// index it has.
    fn assimilates_at(&self, _obs_idx: usize) -> bool {
        true
    }

    /// Number of observation streams.
    fn n_streams(&self) -> usize { 1 }

    /// Sample y ~ p(y | state, params) for prediction diagnostics.
    /// Returns one draw per stream.
    fn sample(
        &self, _state: &S, _obs_idx: usize,
        _params: &[f64], _rng: &mut StatefulRng,
    ) -> Vec<f64> {
        vec![]
    }

    /// E[y | state, params] for prediction diagnostics.
    /// Returns one value per stream.
    fn mean(&self, _state: &S, _obs_idx: usize, _params: &[f64]) -> Vec<f64> {
        vec![]
    }

    /// Per-stream names for output schemas (paths.tsv columns,
    /// posterior-predictive labels). Returns one name per stream;
    /// length must equal `n_streams()`. Default is generic
    /// `["stream_0", ...]` for impls that don't carry IR-level
    /// observation names.
    fn stream_names(&self) -> Vec<String> {
        (0..self.n_streams()).map(|i| format!("stream_{}", i)).collect()
    }

    // ── Per-stream incidence bins for streams on different cadences ─────────
    //
    // An `Interval` (incidence) stream is scored against the flow accumulated
    // since its own last observation. With streams on different cadences the
    // single global per-transition accumulator cannot be blanket-reset at every
    // observation (a union time at which only a weekly stream is observed would
    // wrongly zero a monthly stream's bin). So each Interval stream carries its
    // own persistent bin in `ParticleState.acc`, folded once per interval and
    // reset per stream.
    //
    // Default impls keep `NullObsModel` and non-incidence mocks no-ops:
    // `n_interval_streams() == 0` ⇒ `acc` is empty ⇒ fold/reset are vacuous.

    /// The length each particle's `acc` bin vector must have: one bin per
    /// `Interval` (incidence) stream and two per flow-ratio stream, so it is
    /// the number of bins, not of streams, despite the name. `0` for models
    /// with no incidence stream.
    fn n_interval_streams(&self) -> usize { 0 }

    /// Fold this interval's per-transition `flow_accumulators` into the
    /// per-stream `acc`: for each Interval stream `k`,
    /// `acc[k] += Σ_{i ∈ flow_indices(k)} flow_accumulators[i]`. Called once per
    /// observation interval, after the substeps and before scoring. Does not
    /// zero `flow_accumulators`.
    fn fold_into_acc(&self, _flow_accumulators: &[u64], _acc: &mut [u64]) {}

    /// Reset (zero) the per-stream `acc` bins for exactly the Interval streams
    /// scheduled at union index `union_idx` (`at_union[union_idx].is_some()`).
    /// A stream not scheduled here (a sibling's cadence) keeps accumulating
    /// toward its own next observation. Called after scoring + resampling, in
    /// lockstep with the blanket `reset_flows()` of `flow_accumulators`.
    fn reset_due_acc(&self, _union_idx: usize, _acc: &mut [u64]) {}
}

/// Extension of ProcessModel for algorithms that need transition density
/// evaluation (PGAS, CSMC-AS).
///
/// Only chain-binomial processes implement this. If you try to use PGAS
/// with a process model that doesn't implement `DensityProcess`, you get
/// a compile-time error — not a runtime panic or silent wrong answer.
///
/// The `compiled_model()` escape hatch exposes the concrete `CompiledModel`.
/// PGAS is coupled to chain-binomial by design (source groups, stoichiometry,
/// balance constraints). Adding 10 accessor methods with one implementor
/// each would be abstraction theater.
pub trait DensityProcess: ProcessModel {
    /// Log transition density for one substep.
    ///
    /// Evaluates log p(flows | state_before, params, gammas, t, dt).
    /// Returns -inf for impossible transitions (flow > source count).
    fn log_transition_density(
        &self,
        counts_before: &[i64],
        flows: &[u64],
        gammas: &[f64],
        params: &[f64],
        t: f64,
        dt: f64,
        // Per-eval prologue staged once at the PGAS sweep boundary (θ is
        // fixed across the conditional filter) and lent into the rate eval.
        // `None` ⇒ evaluated on demand, with identical results.
        per_eval: Option<&[f64]>,
    ) -> Result<f64, crate::error::SimError>;

    /// Access to the underlying compiled model for PGAS internals.
    fn compiled_model(&self) -> &crate::compiled_model::CompiledModel;
}

/// Configuration shared by all SMC-based algorithms.
///
/// It holds no seed: the seed is per chain and passed to the algorithm
/// call.
#[derive(Clone, Debug)]
pub struct SMCConfig {
    pub n_particles: usize,
    pub dt: f64,
    /// Simulation start time (before first observation).
    pub t_start: f64,
    /// IC-free inference: weight and resample at the first observation
    /// (so y₁ pins the initial state via Bayesian update on the particle
    /// cloud) but do not accumulate that step's log-sum-exp into the
    /// returned log-likelihood. Log-likelihood accumulation starts from
    /// the second observation.
    ///
    /// The caller is responsible for ensuring particle spread at t=0. Two
    /// things provide it: a model whose `init {}` declares a law, which every
    /// filter draws per particle, or, under IF2 only, a
    /// `perturb_only_at_t0 = true` estimated parameter, which moves each
    /// particle's θ before it draws. Without spread, the first reweight is a
    /// no-op and ic-free degenerates to silently dropping the first
    /// observation. Validation is at the fit-config layer. See
    /// docs/dev/proposals/archive/pre-alpha/2026-04-18-ic-free-inference.md.
    pub skip_first_obs_from_loglik: bool,

    /// Record per-step pre-resample particle states + log-weights and
    /// per-step ancestor indices so the caller can reconstruct
    /// filtering marginals or sample smoothing paths via ancestor
    /// tracing. Off by default (extra memory + copy cost). See
    /// `sim::inference::ancestor_trace` for the consumer side and
    /// `docs/dev/proposals/archive/pre-alpha/2026-04-19-pf-latent-trajectories.md`
    /// for why this is gated.
    #[doc(alias = "save_trajectories")]
    pub record_ancestry: bool,
    /// The transitions whose per-interval flows and rate noise the ancestry
    /// records beside the states, for `--save-paths`. Read only when
    /// `record_ancestry` is set; it draws nothing and changes no weight.
    pub path_recording: super::ancestor_trace::PathRecording,
    /// Record the per-step per-particle predictive samples and
    /// log-likelihoods needed to build a `PrequentialTrace` (log
    /// score, CRPS, PIT). Roughly N × T f64 per step; cheap
    /// relative to the filter itself. See
    /// `docs/dev/proposals/archive/pre-alpha/2026-04-20-prequential-evaluation.md`.
    pub record_prequential: bool,

    /// Compute the one-step-ahead `PredictionDiag` block (per-particle
    /// `obs_model.mean()` + `obs_model.sample()` draw + two weighted-quantile
    /// sorts, at every observation). Only `camdl pfilter --trace <path>`
    /// (single run, not `--replicates`) sets it; every other filter call
    /// would pay that per-particle cost and discard the result. Requesting this with an observation model that has no streams, or
    /// whose `mean()`/`sample()` are unimplemented (return `vec![]`), is not
    /// an error: `PFilterResult.predictions` is then `None`.
    pub record_predictions: bool,

    /// Summarise, at every stop of the observation axis and for every stream
    /// scheduled there, the weighted distribution over the swarm of that
    /// stream's conditional mean `E[y_t | x_t, θ]` (`obs_model.mean()`), twice:
    /// under the weights before `y_t` is scored and under the weights after
    /// (`PFilterResult.stream_means`). Only `camdl pfilter
    /// --save-filtered-streams` reads it. It draws nothing and changes no
    /// weight, so the filter's likelihood, resampling and random streams are
    /// the same with it on or off.
    pub record_stream_means: bool,

    /// The deterministic per-call compute budget: the maximum
    /// cumulative particle-substep count one filter evaluation may execute
    /// before bailing with `PFIterationBudget`. Default
    /// [`degeneracy::ITER_BUDGET`](crate::inference::degeneracy::ITER_BUDGET);
    /// set by `--pf-max-substeps`. The count does not depend on machine speed
    /// or thread count, so a budget trips identically everywhere. Bigger ⇒
    /// more headroom before a misconfiguration aborts; it never changes a
    /// completing filter's result. Whether it enters a run's identity is the
    /// command's decision: a `pfilter` run that trips it stores nothing, while
    /// a `profile` point that trips it stores a log-likelihood of -inf.
    pub max_substeps: u64,

    /// The binomial sampler every particle's propagation draws use:
    /// BTPE or BTRS. Required, not defaulted: the two are not bit-compatible,
    /// so each construction site names the one its run's identity records
    /// (the method's `binomial` field) rather than inheriting a silent BTPE.
    pub binomial: crate::rng::BinomialAlgorithm,
}

/// Shared interface for algorithm config structs that drive a particle filter.
///
/// IF2, PGAS and PMMH configs all carry `n_particles` and `dt` with identical
/// types and semantics; this trait exposes them to code generic over the
/// algorithm.
pub trait InferenceConfig {
    fn n_particles(&self) -> usize;
    fn dt(&self) -> f64;
}
