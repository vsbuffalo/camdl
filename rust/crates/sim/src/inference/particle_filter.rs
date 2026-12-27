//! Bootstrap particle filter (Gordon, Salmond & Smith 1993).
//!
//! Estimates log p(y_{1:T} | θ) via sequential importance sampling
//! with systematic resampling at each assimilation event — a stop where some
//! stream holds an observed value (D72) — unless the weights there are all
//! exactly equal (D77), when the swarm is already uniformly weighted. The
//! filter also stops where nothing is observed (an all-`NA` row, a declared
//! period's start) so the accumulators fold and reset there; it does not
//! weight or resample there.
//! Uses the ProcessModel trait to advance particles — any simulation backend
//! works (chain-binomial, ODE, etc.).

use std::time::Instant;

use rayon::prelude::*;

use crate::rng::StatefulRng;
use crate::error::SimError;
use crate::schedule::Cursor;
use super::degeneracy::{check_pf_degeneracy, check_iteration_budget, window_substep_cost, pf_bail_error, DeathMask};
use super::traits::{ProcessModel, ObservationModel, SMCConfig};
use super::types::{ParticleState, ParticleSwarm, logw_variance, normalize_log_weights, RESAMPLE_RNG_STREAM, PREDICTION_RNG_STREAM, PREQUENTIAL_RNG_STREAM, init_particle_rngs};
use numerics::log_sum_exp;
use super::resampling::{log_weights_all_equal, systematic_resample};
/// Observation: one data point at a specific time.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub time: f64,
    pub value: f64,
}

/// One-step-ahead prediction diagnostics at a single observation time.
#[derive(Clone, Debug)]
pub struct PredictionDiag {
    /// Observation-space: E[y | projected] averaged across particles.
    pub obs_mean: f64,
    /// Observation-space quantiles (process + observation noise).
    pub obs_q05: f64,
    pub obs_q50: f64,
    pub obs_q95: f64,
    /// Latent state quantiles (process uncertainty only).
    pub state_mean: f64,
    pub state_q05: f64,
    pub state_q50: f64,
    pub state_q95: f64,
}

/// The weighted mean and quantiles of one stream's conditional mean
/// `E[y_t | x_t, θ]` over the swarm at one stop, under one set of weights.
/// Every field is NaN when no particle carries weight there, or when a
/// particle that does has a non-finite mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamMeanSummary {
    pub mean: f64,
    pub q05: f64,
    pub q25: f64,
    pub q50: f64,
    pub q75: f64,
    pub q95: f64,
}

/// One stream at one stop of the observation axis where it is scheduled: its
/// conditional mean `E[y_t | x_t, θ]` summarised over the swarm before and
/// after the stop's observations are scored.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamMeanStep {
    /// The stop's index on the observation axis (`obs_model.obs_time`).
    pub obs_idx: usize,
    /// The stream's index in `obs_model.stream_names()`.
    pub stream: usize,
    /// Equal weight on every particle alive at the stop, before anything at
    /// the stop is scored: the one-step predictive `p(μ_t | y_{1..t-1})`.
    pub predictive: StreamMeanSummary,
    /// The stop's weights `log p(y_t | x_t, θ)`, every stream observed there
    /// scored jointly: the filtering distribution `p(μ_t | y_{1..t})`. At a
    /// stop that does not assimilate (D72) it equals `predictive`.
    pub filtered: StreamMeanSummary,
}

/// Result of a particle filter run.
pub struct PFilterResult {
    /// Estimated log p(y_{1:T} | θ).
    pub log_likelihood: f64,
    /// ESS at each stop of the observation axis. At a stop that does not
    /// assimilate (D72) it is the ESS of the weights the swarm carries there:
    /// equal, except for particles that died since the last resample.
    pub ess_trace: Vec<f64>,
    /// Snyder τ² — variance of the per-particle incremental log-weights at
    /// each observation time. The high-dimensional degeneracy predictor: the
    /// particle count needed to avoid collapse scales as `exp(τ²/2)`.
    pub logw_var_trace: Vec<f64>,
    /// Log-likelihood increment at each stop of the observation axis; exactly
    /// `0.0` at a stop that does not assimilate (D72), whose window's lost
    /// weight is counted at the next assimilation event.
    pub ll_increments: Vec<f64>,
    /// One-step-ahead prediction diagnostics at each observation time.
    /// Only populated when obs model supports sample/mean.
    pub predictions: Option<Vec<PredictionDiag>>,
    /// Final particle states after the last observation (post-resampling).
    /// Only populated when `save_final_state` is true.
    pub final_states: Option<Vec<ParticleState>>,
    /// Per-step pre-resample particle states + ancestry, populated
    /// when `SMCConfig.record_ancestry = true`. Feed this to
    /// `ancestor_trace::sample_paths` for smoothing draws.
    pub ancestry: Option<super::ancestor_trace::AncestorTrace>,
    /// Per-step per-particle predictive samples and log-likelihoods,
    /// populated when `SMCConfig.record_prequential = true`. Feed to
    /// `prequential::build_trace` with the observation series to build
    /// a `PrequentialTrace`.
    pub prequential: Option<PrequentialRecorded>,
    /// One entry per stop and scheduled stream, in stop order and then stream
    /// order, populated when `SMCConfig.record_stream_means = true`.
    pub stream_means: Option<Vec<StreamMeanStep>>,
    /// Why the log-likelihood is `-inf`, when it is because every particle
    /// scored `-inf` at some observation: the first such observation that
    /// counts toward the log-likelihood. `None` for a filter that never lost
    /// all its weight there (a finite log-likelihood, or one lost to a
    /// non-finite weight that is not `-inf`).
    pub collapse: Option<FilterCollapse>,
}

/// The first observation at which every particle that was alive scored `-inf`,
/// with what the swarm managed at each stream there. The same
/// [`StreamAttempt`] record PGAS's initialization reports for its own swarm
/// collapse, so a modeller reads one vocabulary: the stream, the time, the
/// observed value, the projections, and the guard that produced `-inf`
/// (`CountExceedsTrials`, an out-of-domain `n`, ...).
#[derive(Debug, Clone, PartialEq)]
pub struct FilterCollapse {
    /// Union-axis index of the observation (the runtime's bookkeeping; the
    /// attempts name streams and times, which are stable).
    pub obs_index: usize,
    pub attempts: Vec<super::obs_attempt::StreamAttempt>,
}

impl FilterCollapse {
    /// Whether every stream collapse at this observation was a genuine zero
    /// observation probability (`p(y | x, θ) = 0`) on live particles, rather
    /// than dead particles, NaN projections, out-of-domain arguments, or
    /// unclassified underflow.
    pub fn is_genuine_zero_likelihood(&self) -> bool {
        let mut saw_zero_weight = false;
        for attempt in &self.attempts {
            if attempt.n_live == 0 {
                return false;
            }
            if attempt.n_neg_inf > 0 {
                if attempt.n_projected_nan > 0 || attempt.neg_inf_causes.is_empty() {
                    return false;
                }
                for (cause, _) in &attempt.neg_inf_causes {
                    if !cause.is_genuine_zero_weight() {
                        return false;
                    }
                    saw_zero_weight = true;
                }
            }
        }
        saw_zero_weight
    }
}

impl PFilterResult {
    /// Classify this completed filter pass as a replicate outcome: finite
    /// `Ok(ll)`, genuine zero-likelihood `Collapsed` (`L̂ = 0`), or
    /// computational `Failed` (non-finite / NaN / underflow / domain violation).
    pub fn replicate_outcome(&self) -> numerics::ReplicateOutcome {
        if self.log_likelihood.is_finite() {
            numerics::ReplicateOutcome::Ok(self.log_likelihood)
        } else if self.log_likelihood == f64::NEG_INFINITY
            && self.collapse.as_ref().is_some_and(FilterCollapse::is_genuine_zero_likelihood)
        {
            numerics::ReplicateOutcome::Collapsed
        } else {
            numerics::ReplicateOutcome::Failed
        }
    }
}

impl std::fmt::Display for FilterCollapse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "every live particle scored -inf at observation {}", self.obs_index)?;
        super::obs_attempt::write_attempts(f, &self.attempts)
    }
}

/// Raw per-step ingredients for prequential trace construction.
///
/// Taken at each stop after the stop's log-likelihoods are computed and
/// before the swarm is resampled there, so the particles are those propagated
/// from the last resample and are distributed as the one-step-ahead predictive
/// p(x_t | y_{1:t-1}). `log_liks` holds each particle's log-likelihood at the
/// stop (−∞ for a dead particle), so the caller computes the log-score as
/// logsumexp(log_liks) − log N.
///
/// Under [`PrequentialStops::only`], `log_liks[i]`, `per_stream_log_liks[i]`,
/// `per_stream_samples[i]` and `dead[i]` are empty at an unselected stop `i`
/// (length 0, not `n_streams` empty vectors), so indexing a stream there
/// panics; `obs_times` keeps every stop.
pub struct PrequentialRecorded {
    /// Observation time for each recorded step, length = n_obs.
    pub obs_times: Vec<f64>,
    /// `[obs_idx][particle]` = log p(y_t | x_t^(p), θ).
    pub log_liks: Vec<Vec<f64>>,
    /// Stream (district) names, one per stream; length = n_streams.
    /// `obs_model.stream_names()` (gh#269).
    pub stream_names: Vec<String>,
    /// `[obs_idx][stream][particle]` = per-stream log-likelihood
    /// contribution log p(y^stream_t | x_t^(p), θ). Sums (over streams) to
    /// `log_liks[obs_idx][particle]` (gh#269 invariant). Empty per-particle
    /// vector when `record_prequential` is off.
    pub per_stream_log_liks: Vec<Vec<Vec<f64>>>,
    /// `[obs_idx][stream][particle]` = per-stream predictive draw ỹ^stream,
    /// from one `obs_model.sample(...)` call per particle per step (gh#269).
    /// There is no cross-stream sum: accuracy and calibration are scored per
    /// stream only.
    pub per_stream_samples: Vec<Vec<Vec<f64>>>,
    /// `[obs_idx][stream][particle]` = the scoring likelihood of a held-out
    /// value (D79), log p(y^stream_held_out | x_t^(p), θ), from
    /// [`ObservationModel::held_out_log_likelihood_per_stream`]; NaN for a
    /// stream holding no held-out value there. Evaluated on the same
    /// particles as `per_stream_log_liks`, before anything is assimilated at
    /// the stop; it enters no weight. Empty (length 0) at a stop that holds no
    /// held-out value or whose record is not kept.
    pub per_stream_held_out_log_liks: Vec<Vec<Vec<f64>>>,
    /// `[obs_idx][particle]` = whether the filter held the particle dead when
    /// the stop's record was taken, after the stop's weights were set and
    /// before it resampled: a step of the particle failed with a recoverable
    /// error since the last resample, so its log weight is −∞, and its state,
    /// draws and per-stream log-likelihoods are read off a state the process
    /// did not reach and are no part of the predictive. Empty at a stop whose
    /// record is not kept.
    pub dead: Vec<Vec<bool>>,
}

/// The stops of the observation axis at which the bootstrap filter keeps its
/// prequential record (D84): every stop, or only the listed union indices.
///
/// A record holds `(2·n_streams + 1)·n_particles` values per stop, so a long
/// run whose caller reads a few stops (a forecast reads its targets) keeps
/// most of its memory for nothing. Selecting stops changes what is kept and
/// nothing else: the predictive draw that fills a record is still made at
/// every stop, from the same diagnostic stream, so the records kept are
/// bit-identical to a full recording's at those stops and every later draw is
/// where it would be. The per-stream log-likelihoods, which draw nothing and
/// change no state, are computed only where they are kept.
///
/// The record stays aligned with the observation axis: `obs_times` has every
/// stop, and at a stop that is not kept `log_liks`, `per_stream_log_liks` and
/// `per_stream_samples` hold an empty vector.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrequentialStops {
    /// `None`: every stop. `Some`: these union indices, ascending and distinct.
    only: Option<Vec<usize>>,
}

impl PrequentialStops {
    /// Keep the record at every stop (what [`bootstrap_filter`] does).
    pub fn every() -> Self {
        PrequentialStops { only: None }
    }

    /// Keep the record only at these union indices (in any order; repeats
    /// are kept once).
    pub fn only(stops: impl IntoIterator<Item = usize>) -> Self {
        let mut v: Vec<usize> = stops.into_iter().collect();
        v.sort_unstable();
        v.dedup();
        PrequentialStops { only: Some(v) }
    }

    /// Whether the record at union index `obs_idx` is kept.
    pub fn keeps(&self, obs_idx: usize) -> bool {
        match &self.only {
            None => true,
            Some(v) => v.binary_search(&obs_idx).is_ok(),
        }
    }

    /// The last listed stop when it is at or past `n_obs`, the axis length.
    fn past_end(&self, n_obs: usize) -> Option<usize> {
        self.only.as_ref().and_then(|v| v.last().copied()).filter(|&i| i >= n_obs)
    }
}

/// Run the bootstrap particle filter.
///
/// # Arguments
/// * `process` — process model (advance state by dt)
/// * `obs_model` — observation model (log-likelihood, sample, mean)
/// * `params` — parameter values
/// * `config` — SMC config (n_particles, dt)
/// * `seed` — RNG seed
pub fn bootstrap_filter<P: ProcessModel<State = ParticleState>>(
    process: &P,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    params: &[f64],
    config: &SMCConfig,
    seed: u64,
) -> Result<PFilterResult, SimError> {
    bootstrap_filter_recording_at(process, obs_model, params, config, seed, &PrequentialStops::every())
}

/// [`bootstrap_filter`], keeping the prequential record (when
/// `config.record_prequential` asks for one) only at the stops `record_at`
/// lists (D84). Every other output, and the records kept, are bit-identical to
/// [`bootstrap_filter`]'s with the same arguments; see [`PrequentialStops`].
/// A listed stop past the end of the observation axis is a caller error.
pub fn bootstrap_filter_recording_at<P: ProcessModel<State = ParticleState>>(
    process: &P,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    params: &[f64],
    config: &SMCConfig,
    seed: u64,
    record_at: &PrequentialStops,
) -> Result<PFilterResult, SimError> {
    bootstrap_filter_from(process, obs_model, params, config, seed, record_at, SwarmStart::InitialLaw, None)
        .map(|(result, _)| result)
}

/// Where a bootstrap filter's swarm starts.
pub enum SwarmStart<'a> {
    /// Every particle drawn from the initial-state law at `config.t_start`,
    /// after the effects at `t_start`.
    InitialLaw,
    /// The swarm continues after stop `stop` of the observation axis from
    /// `checkpoint`, as if the filter had run there itself.
    At { stop: usize, checkpoint: &'a SwarmCheckpoint },
}

/// Every random stream a bootstrap filter holds between stops: the
/// per-particle process streams, the resampling stream, and the per-particle
/// streams of the prequential record (empty when the filter that produced
/// them kept none).
#[derive(Clone)]
pub struct FilterStreams {
    process: Vec<StatefulRng>,
    resample: StatefulRng,
    prequential: Vec<StatefulRng>,
}

impl FilterStreams {
    /// The streams a filter started from the initial-state law at `seed`
    /// holds before it draws anything.
    fn fresh(seed: u64, n: usize, binomial: crate::rng::BinomialAlgorithm) -> Self {
        FilterStreams {
            process: init_particle_rngs(seed, n, 0, binomial),
            resample: StatefulRng::new_stream(seed, RESAMPLE_RNG_STREAM),
            prequential: init_particle_rngs(seed, n, PREQUENTIAL_RNG_STREAM, binomial),
        }
    }
}

/// A live swarm between two stops: its clock, every particle's state and
/// every random stream the filter holds there.
///
/// The swarm it describes is equally weighted and holds no dead particle. A
/// bootstrap filter sets every log-weight to 0 at the end of every stop, so
/// no weight crosses a stop. A death flag crosses a stop only when the stop
/// does not resample; [`bootstrap_filter_from`] refuses to capture a swarm
/// holding a dead particle, and [`SwarmCheckpoint::replicate`] copies a state
/// a sampled path reached, so a checkpoint never carries one. A filter
/// started from a checkpoint begins its degeneracy watchdog's history of
/// assimilation ESS and its substep budget empty; they decide whether a
/// filter stops and change no value it computes.
#[derive(Clone)]
pub struct SwarmCheckpoint {
    t: f64,
    states: Vec<ParticleState>,
    streams: FilterStreams,
}

impl SwarmCheckpoint {
    /// `n` copies of `restart`, with the random streams a filter started from
    /// the initial-state law at `seed` holds before it draws anything.
    /// `slots` names the observation model's interval slots in its `acc`
    /// order (`MultiStreamObsModel::incidence_streams`); `restart` must name
    /// exactly these. `n_transitions` sizes each particle's flow tallies,
    /// which start at zero.
    pub fn replicate(
        restart: &super::restart::RestartState,
        n: usize,
        slots: &[String],
        n_transitions: usize,
        seed: u64,
        binomial: crate::rng::BinomialAlgorithm,
    ) -> Result<SwarmCheckpoint, SimError> {
        let acc = restart.acc_for(slots).map_err(SimError::Validation)?;
        let mut state = ParticleState::new(restart.counts.len(), n_transitions, slots.len());
        state.counts.copy_from_slice(&restart.counts);
        state.acc.copy_from_slice(&acc);
        Ok(SwarmCheckpoint { t: restart.t, states: vec![state; n], streams: FilterStreams::fresh(seed, n, binomial) })
    }

    /// The time of the stop the swarm is at.
    pub fn t(&self) -> f64 {
        self.t
    }

    /// Every particle's state.
    pub fn states(&self) -> &[ParticleState] {
        &self.states
    }

    /// Clone this checkpoint with fresh per-particle RNG streams derived from
    /// `seed`, so multiple independent forward continuations can fan out from
    /// one filtered swarm without re-running the pre-origin filter.
    pub fn with_seed(&self, seed: u64, binomial: crate::rng::BinomialAlgorithm) -> Self {
        SwarmCheckpoint {
            t: self.t,
            states: self.states.clone(),
            streams: FilterStreams::fresh(seed, self.states.len(), binomial),
        }
    }

    /// Apply `obs_model.reset_due_acc(stop, &mut state.acc)` to every particle
    /// in this checkpoint. Needed when resuming a checkpoint captured at the
    /// end of a conditioning series onto an observation model that appends
    /// target periods opening at `stop` (so slots whose target period opens at
    /// `stop` start at zero, while slots whose period spans `stop` keep their
    /// running accumulation).
    pub fn apply_resets_at(&mut self, obs_model: &dyn ObservationModel<ParticleState>, stop: usize) {
        for state in &mut self.states {
            obs_model.reset_due_acc(stop, &mut state.acc);
        }
    }
}

/// [`bootstrap_filter_recording_at`], with its swarm started at `start`, and
/// the swarm after stop `capture_after` when one is asked for (after the
/// stop's resampling and the reset of its flows and weights).
///
/// Under [`SwarmStart::At`] the stops at or before `stop` are not visited:
/// their `ll_increments` are 0, their `ess_trace` and `logw_var_trace`
/// entries NaN and their prequential records empty, and no effect at
/// `t_start` is applied and no initial state drawn. A record asked for at one
/// of them, ancestry, one-step predictions, a stop whose time is not the
/// checkpoint's within `TIME_TIE_EPS`, and a checkpoint whose swarm does not
/// match the filter's are refused. Capturing a swarm that holds a dead
/// particle is refused.
#[allow(clippy::too_many_arguments)]
pub fn bootstrap_filter_from<P: ProcessModel<State = ParticleState>>(
    process: &P,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    params: &[f64],
    config: &SMCConfig,
    seed: u64,
    record_at: &PrequentialStops,
    start: SwarmStart<'_>,
    capture_after: Option<usize>,
) -> Result<(PFilterResult, Option<SwarmCheckpoint>), SimError> {
    let stops: Vec<usize> = capture_after.into_iter().collect();
    let (res, mut cps) = bootstrap_filter_capturing(
        process, obs_model, params, config, seed, record_at, start, &stops,
    )?;
    Ok((res, cps.pop().map(|(_, cp)| cp)))
}

/// [`bootstrap_filter_from`], capturing a [`SwarmCheckpoint`] after every stop
/// in `capture_stops` (which must be strictly ascending and within bounds) in a
/// single forward filter pass. Used by multi-origin rolling forecasts so one
/// pass through the conditioning series produces every origin's checkpoint
/// without restarting from `t_start`.
#[allow(clippy::too_many_arguments)]
pub fn bootstrap_filter_capturing<P: ProcessModel<State = ParticleState>>(
    process: &P,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    params: &[f64],
    config: &SMCConfig,
    seed: u64,
    record_at: &PrequentialStops,
    start: SwarmStart<'_>,
    capture_stops: &[usize],
) -> Result<(PFilterResult, Vec<(usize, SwarmCheckpoint)>), SimError> {
    let n_particles = config.n_particles;
    let dt = config.dt;
    let n_obs = obs_model.n_observations();
    if let Some(i) = record_at.past_end(n_obs) {
        return Err(SimError::Validation(format!(
            "a prequential record was asked for at stop {i}, but the observation axis has {n_obs} stops")));
    }
    let n_int = process.n_compartments();
    let n_tr = process.n_transitions();
    // Per-Interval-stream `acc` bins (multi-cadence Phase 2a): one `u64` per
    // incidence stream, sized from the OBS model (the process does not know it).
    let n_acc = obs_model.n_interval_streams();

    // The stop a started swarm continues after, and its checkpoint.
    let resumed: Option<(usize, &SwarmCheckpoint)> = match start {
        SwarmStart::InitialLaw => None,
        SwarmStart::At { stop, checkpoint } => {
            check_checkpoint(stop, checkpoint, obs_model, config, record_at, (n_obs, n_int, n_tr, n_acc))?;
            Some((stop, checkpoint))
        }
    };
    for (k, &c) in capture_stops.iter().enumerate() {
        if c >= n_obs {
            return Err(SimError::Validation(format!(
                "a checkpoint was asked for after stop {c}, but the observation axis has {n_obs} stops")));
        }
        if k > 0 && c <= capture_stops[k - 1] {
            return Err(SimError::Validation(format!(
                "checkpoint stops must be strictly ascending: stop {} followed stop {}",
                c, capture_stops[k - 1])));
        }
    }

    // Per-particle RNG streams (deterministic, derived from seed).
    // stream_offset = 0: particles use stream indices [0, n_particles).
    // Built before the initial state because drawing x₀ is a draw from a
    // particle's own stream; `init_particle_rngs` consumes nothing, so the
    // streams the propagation loop sees below are unchanged.
    let mut rngs = match resumed {
        None => init_particle_rngs(seed, n_particles, 0, config.binomial),
        Some((_, c)) => c.streams.process.clone(),
    };

    // x₀ is drawn PER PARTICLE — particle j from its OWN stream `rngs[j]`
    // (gh#732). For a model whose `init {}` declares a law, that spread is what
    // makes the swarm integrate over p(x₀ | θ); one draw copied across would
    // condition every particle on a single realization of x₀, which is a wrong
    // likelihood rather than a noisy one. No density term accompanies it: in a
    // bootstrap filter the initial-state law is both the proposal and the prior
    // (Gordon, Salmond & Smith 1993), so the two cancel in the weight.
    //
    // For a deterministic `init {}` — every model in the corpus today — this is
    // byte-identical to the single draw it replaces: `initial_state_draw`
    // short-circuits to `initial_state_mean` and consumes nothing, so each
    // particle's stream is where `init_particle_rngs` left it and every
    // particle gets the same state. That property is pinned directly, on the
    // producer, by `sim/tests/initial_state_seam.rs`
    // (`the_draw_equals_the_mean_and_leaves_the_stream_untouched`).
    //
    // The process sizes each draw's `acc` to 0 (it does not know
    // `n_interval_streams`); only `counts` crosses over, and `ParticleSwarm`
    // has already sized every swarm state's `acc` to `n_acc`. With
    // `n_particles == 0` — a degenerate swarm the degeneracy layer deliberately
    // tolerates (`check_pf_degeneracy`'s `n_particles > 0` guard) — the zip is
    // empty and no stream is indexed.
    let mut swarm = ParticleSwarm::new(n_particles, n_int, n_tr, n_acc);
    match resumed {
        None => {
            for (p, rng) in swarm.states.iter_mut().zip(rngs.iter_mut()) {
                let x0 = process.initial_state_draw(params, rng)?;
                p.counts.copy_from_slice(&x0.counts);
            }
        }
        Some((_, c)) => swarm.states.clone_from(&c.states),
    }

    // Double-buffer for resampling (avoids clone allocation)
    let mut states_buf: Vec<ParticleState> = (0..n_particles)
        .map(|_| ParticleState::new(n_int, n_tr, n_acc))
        .collect();

    // Per-particle scratch buffers (allocated once, reused across all steps)
    let mut scratches: Vec<P::Scratch> = (0..n_particles)
        .map(|_| process.new_scratch())
        .collect();

    // Stage per-eval bindings and validate/stage any JointGamma noise
    // processes ONCE for this filter (outside DeathMask). Fixed-θ particle
    // filters fail fast on invalid variance allocations before running any
    // particle; PMMH maps `!err.is_structural()` to -inf and rejects θ.
    let staged_eval = match process.try_compiled_model() {
        Some(m) => crate::resolved_expr::stage_eval(m, params, config.t_start, dt)?,
        None => None,
    };
    let staged = staged_eval.as_ref();

    let mut total_loglik = 0.0;
    let mut ess_trace = Vec::with_capacity(n_obs);
    let mut logw_var_trace = Vec::with_capacity(n_obs);
    let mut ll_increments = Vec::with_capacity(n_obs);
    // gh#520: the PredictionDiag block below is a real per-particle cost (a
    // `mean()` call, an RNG-consuming `sample()` draw, two O(N log N) sorts,
    // every observation) that only `camdl pfilter --trace` reads. It used to
    // run whenever the obs model COULD project a state, regardless of
    // whether the caller wanted it — which made it true for essentially
    // every fitted model, including PMMH's/IF2's inner likelihood-only
    // evaluations, which throw the result away. `config.record_predictions`
    // is the caller's explicit ask; the shape check after it is still needed
    // because a caller may ask for predictions from an obs model that can't
    // produce them (no streams, or `mean()`/`sample()` unimplemented) — that
    // is not an error, `predictions` is just `None`, as before. `mean()` is
    // asked of particle 0, whose `acc` is sized `n_acc` so a projection that
    // indexes `acc[k]` is in bounds. With no particles there is none to ask,
    // so the probe is a state off a scratch stream; `rngs` is empty there
    // and indexing it would panic.
    let has_predictions = config.record_predictions && obs_model.n_streams() > 0 && match swarm.states.first() {
        Some(s) => !obs_model.mean(s, 0, params).is_empty(),
        None => {
            let mut probe = process.initial_state_draw(
                params, &mut StatefulRng::new_stream(seed, 0),
            )?;
            probe.acc.resize(n_acc, 0);
            !obs_model.mean(&probe, 0, params).is_empty()
        }
    };
    let mut predictions: Vec<PredictionDiag> = if has_predictions {
        Vec::with_capacity(n_obs)
    } else {
        Vec::new()
    };

    // The observation draws of the two optional diagnostics, each on its own
    // per-particle streams (`PREDICTION_RNG_STREAM`, `PREQUENTIAL_RNG_STREAM`),
    // so neither the process streams, the resampling stream nor the other
    // diagnostic's draws depend on whether a diagnostic is recorded.
    // Constructing a stream draws nothing.
    let mut prediction_rngs = if has_predictions {
        init_particle_rngs(seed, n_particles, PREDICTION_RNG_STREAM, config.binomial)
    } else {
        Vec::new()
    };
    let mut prequential_rngs = match (config.record_prequential, resumed) {
        (false, _) => Vec::new(),
        (true, None) => init_particle_rngs(seed, n_particles, PREQUENTIAL_RNG_STREAM, config.binomial),
        (true, Some((_, c))) => c.streams.prequential.clone(),
    };

    let mut t = resumed.map_or(config.t_start, |(_, c)| c.t);

    // Merged timeline spine for the inference path: the EXACT policy clips each
    // substep to the next OBSERVATION boundary (the bootstrap PF steps exactly to
    // obs times, where it scores). The Schedule owns the obs times; a per-particle
    // `Cursor` (Copy) walks them, so the immutable Schedule is shared across the
    // parallel swarm without breaking CRN. step_dt = substep(cursor, t) reproduces
    // dt.min(obs_time - t) exactly. (Substep TIME stays accumulated here — the s*dt
    // convention for the EXACT steppers is deferred, task #14.)
    let obs_times: Vec<f64> = (0..n_obs).map(|i| obs_model.obs_time(i)).collect();
    // The step IC-free inference leaves out of the log-likelihood: the first
    // index that carries an observation, which is not index 0 when a
    // reset-only boundary or a leading hole comes first (gh#833).
    let first_observation_idx = obs_model.first_observation_idx();

    // The effect plan (proposal 2026-10-04): the process's own clock decides
    // when each effect fires — chain-binomial is discrete-time, so every effect
    // (event or intervention) fires at the end of a step of the run's grid
    // `t_start + k·dt`, the model `simulate` generates — and the schedule lands
    // on each firing instant, so an off-grid observation re-tiling the substeps
    // cannot move it (gh#216). θ is shared across the swarm, so the plan built
    // at `params` is every particle's. `build` runs the inference refusals first
    // (the gh#187 class). The None-model process yields no effects.
    let timeline = crate::intervention::ExactInferenceTimeline::build(
        process.try_compiled_model(),
        params,
        config.t_start,
        dt,
        process.fire_clock(dt),
        crate::boundary_times::ObsTimes::new(obs_times)?,
        &[],
    )?;
    let schedule = timeline.schedule;
    let plan = timeline.plan;

    // gh#147 (M3.1). Cumulative particle-substep count for the
    // deterministic compute-budget guard. Bounds a single PF evaluation;
    // see `ITER_BUDGET`. Checked BEFORE each window's propagation so a
    // pathological dt aborts before the substep loop runs (and hangs).
    let mut iters: u64 = 0;

    // The first observation at which every live particle scored `-inf` and
    // that counts toward the log-likelihood (see `PFilterResult::collapse`).
    let mut collapse: Option<FilterCollapse> = None;

    // gh#110. The (deterministic) degeneracy watchdog reads the K-window ESS
    // history after each observation window via `check_pf_degeneracy` and
    // returns `Err(PFDegenerate)`, which propagates through the existing
    // `Err → NEG_INFINITY` collapse in `run_quick_pfilter_with_dt`; PMMH
    // already rejects -∞ proposals, so no caller-side change is needed for the
    // common path. Init-eval callers detect the bail explicitly. `t0_call` is
    // a display-only diagnostic (how long a doomed call ran) — it never gates
    // the bail; gh#241 removed the machine-dependent wall-clock watchdog in
    // favor of the deterministic substep budget below.
    let t0_call = Instant::now();

    // Resampling RNG — reserved stream index, never collides with particle streams.
    let mut resample_rng = match resumed {
        None => StatefulRng::new_stream(seed, RESAMPLE_RNG_STREAM),
        Some((_, c)) => c.streams.resample.clone(),
    };

    // Ancestry recording (allocated only if requested).
    let mut history_states: Vec<Vec<Vec<f64>>> = if config.record_ancestry {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    let mut history_lw: Vec<Vec<f64>> = if config.record_ancestry {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    let mut history_ancestors: Vec<Vec<usize>> = if config.record_ancestry {
        Vec::with_capacity(n_obs.saturating_sub(1))
    } else { Vec::new() };
    let mut history_times: Vec<f64> = if config.record_ancestry {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    // gh#48: per-step per-particle per-stream projections. Computed via
    // `obs_model.mean(state, obs_idx, params)` at the same point states
    // are recorded — pre-resample, pre-flow-reset, so flow accumulators
    // are still populated for incidence projections. Empty per step
    // when `obs_model.mean()` returns `vec![]` (the trait default for
    // impls that don't override).
    let mut history_projections: Vec<Vec<Vec<f64>>> = if config.record_ancestry {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    // The selected transitions' flows and rate noise over each interval,
    // recorded at the same point as the states (`PathRecording`).
    let recording = &config.path_recording;
    let record_flows = config.record_ancestry && !recording.flows.is_empty();
    let record_noise = config.record_ancestry && !recording.noise.is_empty();
    let mut history_flows: Vec<Vec<Vec<u64>>> = Vec::new();
    let mut history_noise: Vec<Vec<Vec<super::types::NoiseAcc>>> = Vec::new();

    // Stream-mean summaries (allocated only if requested).
    let mut stream_means: Vec<StreamMeanStep> = Vec::new();

    // Prequential recording (allocated only if requested).
    let mut preq_times: Vec<f64> = if config.record_prequential {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    let mut preq_log_liks: Vec<Vec<f64>> = if config.record_prequential {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    // gh#269: per-stream tensors `[obs][stream][particle]`.
    let mut preq_per_stream_log_liks: Vec<Vec<Vec<f64>>> = if config.record_prequential {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    let mut preq_per_stream_samples: Vec<Vec<Vec<f64>>> = if config.record_prequential {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    // D79: the scoring likelihood of held-out values, `[obs][stream][particle]`.
    let mut preq_per_stream_held_out: Vec<Vec<Vec<f64>>> = if config.record_prequential {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };
    let mut preq_dead: Vec<Vec<bool>> = if config.record_prequential {
        Vec::with_capacity(n_obs)
    } else { Vec::new() };

    // gh#audit-C5 / C6. Particles that hit a per-particle-recoverable
    // SimError (NumericalCollapse, NegativeCount{BinomialOvershoot})
    // get marked dead; their log-weight is set to −Inf so resampling
    // kills them. Hard errors (UnknownCompartment, config bugs, etc.)
    // still propagate immediately — they are not particle-specific.
    // gh#367: the policy lives on `DeathMask`, the one definition every
    // filter applies, rather than a second, subtly-different copy here.
    let mut deaths = DeathMask::new(n_particles);

    // The ESS at each assimilation event, and only there: the history the
    // collapse check reads (D72). `ess_trace` keeps one entry per stop for
    // the caller's per-time outputs; a stop with no observation must not
    // enter, or break, a run of collapsed windows.
    let mut assimilation_ess: Vec<f64> = Vec::with_capacity(n_obs);

    // D1: the effects at t_start act on every particle's starting state, before
    // the first substep and before an observation at t_start is scored. A
    // particle the origin batch leaves negative dies like one a step would.
    if resumed.is_none() && !plan.at_origin().is_empty() {
        let outcomes: Vec<Result<bool, SimError>> = swarm.states.iter_mut()
            .map(|state| DeathMask::classify(
                process.apply_origin(state, &plan, params, config.t_start, dt)))
            .collect();
        deaths.absorb(outcomes)?;
    }

    let mut checkpoints: Vec<(usize, SwarmCheckpoint)> = Vec::with_capacity(capture_stops.len());
    let mut next_capture: usize = 0;
    for obs_idx in 0..n_obs {
        let obs_time = obs_model.obs_time(obs_idx);
        // A started swarm is already past its stop: the earlier stops hold
        // no record, and their entries keep every per-stop output aligned
        // with the observation axis.
        if resumed.is_some_and(|(stop, _)| obs_idx <= stop) {
            ll_increments.push(0.0);
            ess_trace.push(f64::NAN);
            logw_var_trace.push(f64::NAN);
            if config.record_prequential {
                preq_times.push(obs_time);
                preq_log_liks.push(Vec::new());
                preq_per_stream_samples.push(Vec::new());
                preq_per_stream_log_liks.push(Vec::new());
                preq_per_stream_held_out.push(Vec::new());
                preq_dead.push(Vec::new());
            }
            continue;
        }

        // gh#147 (M3.1). Deterministic compute-budget guard, PRE-window.
        // The per-window substep cost `n_particles · ceil((obs_time−t)/dt)`
        // is a closed-form scalar (parallel-invariant), so this fires
        // identically regardless of thread count and BEFORE the substep
        // loop below — a sub-nanosecond dt aborts here rather than wedging
        // the propagation. Replaces the machine-speed-dependent wall-clock
        // watchdog's compute-blowup role; the wall-clock check (below,
        // post-window) remains for genuinely-slow-but-bounded filters.
        let cost = window_substep_cost(n_particles, t, obs_time, dt);
        if let Some(kind) = check_iteration_budget(iters, cost, config.max_substeps) {
            return Err(pf_bail_error(kind, obs_idx, t0_call.elapsed().as_secs_f64()));
        }
        iters = iters.saturating_add(cost);

        // Propagate all particles from t to obs_time. The schedule clips each
        // substep to obs_time; the cursor points at this observation. The effect
        // cursor is positioned at the first scheduled-effect boundary not yet
        // fired by `t` so the monotone effect walk carries across windows (gh#216).
        let t_start_interval = t;
        let cur = Cursor {
            obs_idx,
            effect_idx: schedule.effect_idx_at(t_start_interval),
            ..Default::default()
        };
        let outcomes: Vec<Result<bool, SimError>> = swarm.states.par_iter_mut()
            .zip(rngs.par_iter_mut())
            .zip(scratches.par_iter_mut())
            .zip(deaths.as_slice().par_iter())
            .map(|(((state, rng), scratch), &dead)| {
                if dead { return Ok(true); }  // already dead; skip
                // Shared inner-substep walk (Schedule::substeps); this body keeps
                // the per-particle death-on-recoverable-error policy. `fired` is
                // Some(effect_idx) when this substep lands on a scheduled-effect
                // boundary — fire that boundary's batch cursor-keyed.
                for (t_local, step_dt, fired) in schedule.substeps(cur, t_start_interval) {
                    let due_iv: &[usize] = match fired {
                        Some(idx) => plan.batch(idx),
                        None => &[],
                    };
                    // `classify` is the shared policy (gh#367): `?` propagates a
                    // non-recoverable error out of the whole filter; `true` marks
                    // this particle dead — the caller folds it into the mask and
                    // the outer loop sets log_weight = −∞.
                    if DeathMask::classify(
                        process.step(state, params, t_local, step_dt, staged, rng, scratch, due_iv)
                    )? {
                        return Ok(true);
                    }
                }
                Ok(false)
            })
            .collect();
        deaths.absorb(outcomes)?;
        t = schedule.window_end(cur, t);

        // FOLD (multi-cadence Phase 2a, "Option Z"): close this interval's flow
        // into each Interval stream's persistent `acc` bin, ONCE per
        // observation (serial — NOT inside the per-substep par_iter above). The
        // `flow_accumulators` tally is left untouched (blanket-zeroed only at
        // the per-obs reset below, exactly as before). Every reader of `acc`
        // downstream this iteration (predictions via `mean`/`sample`, the gh#48
        // capture, scoring) sees the just-folded bin.
        for state in &mut swarm.states {
            obs_model.fold_into_acc(&state.flow_accumulators, &mut state.acc);
        }

        // Prediction diagnostics
        if has_predictions {
            // Multi-cadence: `mean`/`sample` return `f64::NAN` for a stream NOT
            // scheduled at this union index (proposal 2026-06-10 §3.6). Filter
            // the non-finite entries before summing — a not-scheduled stream
            // contributes nothing to the summed prediction at this union time.
            // Homogeneous (every stream scheduled at every index) never yields a
            // NaN, so this filter is a no-op there.
            let means: Vec<f64> = swarm.states.iter()
                .map(|s| obs_model.mean(s, obs_idx, params)
                    .into_iter().filter(|v| v.is_finite()).sum::<f64>())
                .collect();
            let equal_lw = vec![0.0_f64; n_particles];
            let (state_mean, state_q05, state_q50, state_q95) = weighted_quantiles(&means, &equal_lw);

            let obs_draws: Vec<f64> = swarm.states.iter().enumerate()
                .map(|(i, s)| obs_model.sample(s, obs_idx, params, &mut prediction_rngs[i])
                    .into_iter().filter(|v| v.is_finite()).sum())
                .collect();
            let (_, obs_q05, obs_q50, obs_q95) = weighted_quantiles(&obs_draws, &equal_lw);

            let obs_mean = means.iter().sum::<f64>() / n_particles as f64;
            predictions.push(PredictionDiag {
                obs_mean, obs_q05, obs_q50, obs_q95,
                state_mean, state_q05, state_q50, state_q95,
            });
        }

        // D72: assimilate only where some stream holds an observed value. A
        // stop with none (every row there `NA`, or only a declared period
        // opening) is here so the accumulators fold and reset; it scores
        // nothing, opens no collapse-check window and does not resample, so
        // the resampling stream and the ancestry are where they would be
        // without the stop. The weights it carries are the ones the last
        // resample left (equal), with the particles that died since at −∞;
        // the death mask carries those to the next assimilation event, whose
        // weights then hold the product of both windows' incremental weights.
        let assimilates = obs_model.assimilates_at(obs_idx);

        // Compute log-weights via observation model. Dead particles
        // (gh#audit-C5/C6) get −Inf so resampling discards them.
        for (i, state) in swarm.states.iter().enumerate() {
            swarm.log_weights[i] = if deaths.is_dead(i) {
                f64::NEG_INFINITY
            } else if assimilates {
                obs_model.log_likelihood(state, obs_idx, params)
            } else {
                0.0
            };
        }

        // The conditional mean of each scheduled stream, summarised under the
        // weights before and after this stop is scored. `mean()` reads the
        // state (with the just-folded `acc`) and draws nothing, so the
        // filter's random streams and weights are untouched. A stream NOT
        // scheduled at this stop has a NaN mean on every particle
        // (multi-cadence, proposal 2026-06-10 §3.6) and gets no entry. The
        // predictive weights are equal on the live particles: every stop
        // starts from equal weights (the last stop resampled, or its weights
        // were already equal, or it did not assimilate), and a dead particle's
        // state is not a draw from anything.
        if config.record_stream_means {
            let per_particle: Vec<Vec<f64>> = swarm.states.iter()
                .map(|s| obs_model.mean(s, obs_idx, params))
                .collect();
            let predictive_lw: Vec<f64> = (0..n_particles)
                .map(|i| if deaths.is_dead(i) { f64::NEG_INFINITY } else { 0.0 })
                .collect();
            for stream in 0..obs_model.n_streams() {
                let values: Vec<f64> = per_particle.iter()
                    .map(|m| m.get(stream).copied().unwrap_or(f64::NAN))
                    .collect();
                if values.iter().all(|v| v.is_nan()) {
                    continue;
                }
                stream_means.push(StreamMeanStep {
                    obs_idx,
                    stream,
                    predictive: stream_mean_summary(&values, &predictive_lw),
                    filtered: stream_mean_summary(&values, &swarm.log_weights),
                });
            }
        }

        // Explain a total loss of weight while the states still hold what was
        // scored. Failure path: it runs at most once per filter and only when
        // no weight is finite; it draws nothing and changes no weight. An
        // observation IC-free inference leaves out of the log-likelihood is
        // not the reason a log-likelihood is `-inf`, so it is not recorded.
        let counted = !(config.skip_first_obs_from_loglik && Some(obs_idx) == first_observation_idx);
        if assimilates && collapse.is_none() && counted && n_particles > 0
            && !swarm.log_weights.iter().any(|w| w.is_finite())
        {
            let live: Vec<&ParticleState> = swarm.states.iter().enumerate()
                .filter(|(i, _)| !deaths.is_dead(*i))
                .map(|(_, s)| s)
                .collect();
            collapse = Some(FilterCollapse {
                obs_index: obs_idx,
                attempts: obs_model.collapse_attempts(obs_idx, &live, deaths.count(), params),
            });
        }

        // Record prequential ingredients BEFORE resampling. Particles
        // are currently distributed as the one-step-ahead predictive
        // p(x_t | y_{1:t-1}); pre-obs weights (prior this obs) are
        // uniform, so the caller computes log-score as
        // logsumexp(log_liks) − log N. Samples come from the same
        // particles via obs_model.sample and feed CRPS/PIT.
        if config.record_prequential {
            // D84: the record is kept only at the stops `record_at` lists, but
            // the SAMPLE loop runs at every stop, so the diagnostic streams
            // advance exactly as under a full recording.
            let keep = record_at.keeps(obs_idx);
            let n_streams = obs_model.n_streams();
            // gh#269 per-stream tensors, shape [stream][particle]. The joint
            // log-lik is `swarm.log_weights` (= joint `log_likelihood`).
            // `obs_model.sample(...)` is called EXACTLY ONCE per particle per
            // step — its per-stream Vec is split, not redrawn.
            let mut ps_samples: Vec<Vec<f64>> = if keep {
                vec![Vec::with_capacity(n_particles); n_streams]
            } else {
                Vec::new()
            };
            // SAMPLE loop (consumes RNG, once per particle). A not-scheduled
            // stream's draw is NaN (multi-cadence); `build_trace` scores only
            // the streams present at the step.
            for (i, s) in swarm.states.iter().enumerate() {
                let per_stream = obs_model.sample(s, obs_idx, params, &mut prequential_rngs[i]);
                if keep {
                    for (si, &v) in per_stream.iter().enumerate() {
                        ps_samples[si].push(v);
                    }
                }
            }
            preq_times.push(obs_time);
            if keep {
                // LOG-LIK loop (no RNG): per-stream contributions whose sum is
                // the joint `log_likelihood` (gh#269 invariant, enforced at the
                // `score_streams` seam).
                let mut ps_log_liks: Vec<Vec<f64>> =
                    vec![Vec::with_capacity(n_particles); n_streams];
                for s in swarm.states.iter() {
                    let per_stream = obs_model.log_likelihood_per_stream(s, obs_idx, params);
                    for (si, &v) in per_stream.iter().enumerate() {
                        ps_log_liks[si].push(v);
                    }
                }
                // SCORING loop (D79; no RNG, no state change): a held-out
                // value's log-likelihood under each particle, read by a
                // scorer and by nothing the filter does. Only at a stop that
                // holds one, so a run with none does no extra work.
                let ps_held_out: Vec<Vec<f64>> = if obs_model.holds_held_out_at(obs_idx) {
                    let mut v: Vec<Vec<f64>> = vec![Vec::with_capacity(n_particles); n_streams];
                    for s in swarm.states.iter() {
                        let per_stream = obs_model.held_out_log_likelihood_per_stream(s, obs_idx, params);
                        for (si, &x) in per_stream.iter().enumerate() {
                            v[si].push(x);
                        }
                    }
                    v
                } else {
                    Vec::new()
                };
                preq_log_liks.push(swarm.log_weights.clone());
                preq_per_stream_samples.push(ps_samples);
                preq_per_stream_log_liks.push(ps_log_liks);
                preq_per_stream_held_out.push(ps_held_out);
                preq_dead.push(deaths.as_slice().to_vec());
            } else {
                preq_log_liks.push(Vec::new());
                preq_per_stream_samples.push(Vec::new());
                preq_per_stream_log_liks.push(Vec::new());
                preq_per_stream_held_out.push(Vec::new());
                preq_dead.push(Vec::new());
            }
        }

        // Record pre-resample filtering state (states + weights) so
        // the caller can reconstruct filtering marginals or, paired
        // with the ancestor indices recorded below, sample smoothing
        // paths. Allocates N×K counts + N weights per obs step; only
        // enabled when the caller opts in.
        if config.record_ancestry {
            // Convert i64 compartment counts → f64 at record time;
            // downstream (path sampling, quantile ribbons) wants
            // real-valued arithmetic. Real-compartment backends would
            // already be f64 conceptually and fall into the same
            // representation here.
            let step_states: Vec<Vec<f64>> = swarm.states.iter()
                .map(|s| s.counts.iter().map(|&c| c as f64).collect())
                .collect();
            // gh#48: capture per-particle per-stream projections via
            // the obs model's `mean()`. This is the model's predicted
            // observation — what `incidence(recovery)` evaluates to,
            // scaled by however the user wrote the likelihood (e.g.
            // `rho * projected`). Recording here (pre-resample,
            // pre-flow-reset) is the only point where flow_accumulators
            // carry the just-completed obs interval's flow integrals,
            // which is what incidence projections need. After
            // resampling + reset two lines below, flow_accumulators
            // start the next interval at zero.
            //
            // Multi-cadence: this stores the PER-STREAM vector unchanged. A
            // stream NOT scheduled at this union index yields `f64::NAN` from
            // `mean()` (proposal 2026-06-10 §3.6). That NaN is NOT summed — it
            // is walked along the ancestor chain into its OWN per-stream column
            // in `--save-paths` (`write_sampled_paths`, which already emits NaN
            // for an absent stream cell). So a not-scheduled stream reads NaN in
            // its column at that union row — the honest "no observation here"
            // marker, NOT a fictitious 0. Homogeneous never produces a NaN.
            let step_projections: Vec<Vec<f64>> = swarm.states.iter()
                .map(|s| obs_model.mean(s, obs_idx, params))
                .collect();
            // `flow_accumulators` and `noise` still hold this interval's
            // tallies: they are reset only at the end of the iteration.
            if record_flows {
                history_flows.push(swarm.states.iter()
                    .map(|s| recording.flows.iter().map(|&tr| s.flow_accumulators[tr]).collect())
                    .collect());
            }
            if record_noise {
                history_noise.push(swarm.states.iter()
                    .map(|s| recording.noise.iter().map(|&tr| s.noise[tr]).collect())
                    .collect());
            }
            history_states.push(step_states);
            history_projections.push(step_projections);
            history_lw.push(swarm.log_weights.clone());
            history_times.push(obs_time);
        }

        // Log-marginal increment. Under IC-free inference
        // (`skip_first_obs_from_loglik`), we still compute the
        // reweight-and-resample at the first observation — that's what
        // pins x_0 given y_1 — but we don't accumulate it into the
        // returned log-likelihood. Subsequent observations contribute
        // normally, giving the conditional likelihood
        //   log L_c(θ | y_1) = Σ_{t=2}^{T} log p(y_t | y_{1:t-1}).
        // See docs/dev/proposals/archive/pre-alpha/2026-04-18-ic-free-inference.md.
        // A stop that does not assimilate contributes no term: the weight
        // its window lost to deaths is counted at the next assimilation event.
        let ll_increment = if assimilates {
            log_sum_exp(&swarm.log_weights) - (n_particles as f64).ln()
        } else {
            0.0
        };
        if assimilates && counted {
            total_loglik += ll_increment;
        }
        ll_increments.push(ll_increment);
        ess_trace.push(swarm.ess());
        // Snyder τ²: variance of the incremental obs log-likelihoods (the live
        // particles' log importance weights at this assimilation step).
        logw_var_trace.push(logw_variance(&swarm.log_weights));

        // gh#110. Degeneracy watchdog. Check AFTER pushing the current
        // ESS — `check_pf_degeneracy` reads the K-window history off
        // `ess_trace`. Fires on ESS collapse or every particle dead (both
        // deterministic). `obs_idx` + a display-only elapsed are captured
        // into the error so the diagnostic can surface where the bail
        // happened — elapsed never gates the bail.
        // At a stop that does not assimilate only the every-particle-dead
        // case is checked (an empty ESS history makes the check exactly
        // that): there is nothing left to propagate.
        let window: &[f64] = if assimilates {
            assimilation_ess.push(swarm.ess());
            &assimilation_ess
        } else {
            &[]
        };
        if let Some(kind) = check_pf_degeneracy(window, deaths.count(), n_particles) {
            return Err(super::degeneracy::pf_bail_error(
                kind, obs_idx, t0_call.elapsed().as_secs_f64(),
            ));
        }

        // Resample via double-buffer, at an assimilation event whose weights
        // are not all equal. The call is skipped, not left to uniform weights:
        // it would draw from the resampling stream either way. Equal weights
        // (D77) are an exactly uniform swarm, which already represents the
        // filtering distribution; resampling it would add Monte Carlo variance
        // and lose distinct ancestors for nothing. Skipping is not neutral to
        // the realisation: the resampling stream is not drawn from, so every
        // later resample in the run draws differently.
        let resamples = assimilates && !log_weights_all_equal(&swarm.log_weights);
        let indices: Option<Vec<usize>> = if resamples {
            let indices = systematic_resample(&swarm.log_weights, &mut resample_rng);
            for (i, &src) in indices.iter().enumerate() {
                states_buf[i].copy_from(&swarm.states[src]);
            }
            std::mem::swap(&mut swarm.states, &mut states_buf);

            // gh#audit-C5/C6: clear the death mask after resampling. Any
            // particle that survived the systematic resample had finite
            // weight, so it can't be dead. Clearing is correct because
            // resampling shuffles particles by index, invalidating the
            // pre-resample dead vector anyway.
            deaths.clear();
            Some(indices)
        } else {
            None
        };

        // Record the resampling indices as the ancestor map for the
        // NEXT step — the identity where the stop did not resample. Not
        // needed after the last observation (no step t+1 to map into), so
        // we skip recording on the final pass.
        if config.record_ancestry && obs_idx + 1 < n_obs {
            history_ancestors.push(indices.unwrap_or_else(|| (0..n_particles).collect()));
        }

        // Reset flow accumulators for next observation interval.
        //
        // Im5 in 2026-04-19 inference review: resets ALL flow
        // accumulators indiscriminately, not only those referenced by
        // FlowSum-projected streams. Safe because:
        //   (a) snapshot/prevalence streams don't consume flows;
        //   (b) disjoint FlowSum subsets don't share accumulator
        //       indices;
        //   (c) overlapping subsets both reset to zero anyway.
        // If a future feature ever stores "flow since the most recent
        // per-stream observation" at different cadences per stream,
        // this reset needs to become per-flow and indexed by which
        // stream last observed. Keep this comment as the canary.
        //
        // Phase 2a (the feature the canary predicted): `flow_accumulators` is
        // STILL blanket-reset here (its lifecycle unchanged); the per-stream
        // `acc` bins are reset SEPARATELY and per-stream — only the Interval
        // streams scheduled at THIS union index (`at_union[obs_idx].is_some()`)
        // zero, so a sibling on a different cadence keeps its running bin.
        // Homogeneous (every stream scheduled every interval) ⇒ every `acc`
        // zeroes every interval ⇒ identical to the blanket reset.
        for state in &mut swarm.states {
            state.reset_flows();
            obs_model.reset_due_acc(obs_idx, &mut state.acc);
        }

        // Reset weights
        for lw in &mut swarm.log_weights { *lw = 0.0; }

        if capture_stops.get(next_capture) == Some(&obs_idx) {
            if deaths.count() > 0 {
                return Err(SimError::Validation(format!(
                    "the swarm after stop {obs_idx} holds {} dead particles; a checkpoint holds \
                     a live swarm", deaths.count())));
            }
            checkpoints.push((obs_idx, SwarmCheckpoint {
                t,
                states: swarm.states.clone(),
                streams: FilterStreams {
                    process: rngs.clone(),
                    resample: resample_rng.clone(),
                    prequential: prequential_rngs.clone(),
                },
            }));
            next_capture += 1;
        }
    }

    let ancestry = if config.record_ancestry {
        Some(super::ancestor_trace::AncestorTrace {
            n_compartments: n_int,
            states: history_states,
            log_weights: history_lw,
            ancestors: history_ancestors,
            obs_times: history_times,
            projections: history_projections,
            stream_names: obs_model.stream_names(),
            t_start: config.t_start,
            flows: history_flows,
            noise: history_noise,
            recording: recording.clone(),
        })
    } else {
        None
    };

    let prequential = if config.record_prequential {
        Some(PrequentialRecorded {
            obs_times: preq_times,
            log_liks: preq_log_liks,
            stream_names: obs_model.stream_names(),
            per_stream_log_liks: preq_per_stream_log_liks,
            per_stream_samples: preq_per_stream_samples,
            per_stream_held_out_log_liks: preq_per_stream_held_out,
            dead: preq_dead,
        })
    } else {
        None
    };

    Ok((PFilterResult {
        log_likelihood: total_loglik,
        predictions: if has_predictions { Some(predictions) } else { None },
        ess_trace,
        logw_var_trace,
        ll_increments,
        final_states: Some(swarm.states),
        ancestry,
        prequential,
        stream_means: if config.record_stream_means { Some(stream_means) } else { None },
        collapse,
    }, checkpoints))
}

/// The refusals of [`SwarmStart::At`]: a stop on the axis at the
/// checkpoint's time, records only after it, and a swarm of the filter's
/// size and shape. `sizes` is (stops, compartments, transitions, interval
/// bins).
fn check_checkpoint(
    stop: usize,
    c: &SwarmCheckpoint,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    config: &SMCConfig,
    record_at: &PrequentialStops,
    (n_obs, n_int, n_tr, n_acc): (usize, usize, usize, usize),
) -> Result<(), SimError> {
    let refuse = |why: String| Err(SimError::Validation(format!("a swarm started after stop {stop}: {why}")));
    if stop >= n_obs {
        return refuse(format!("the observation axis has {n_obs} stops"));
    }
    let at = obs_model.obs_time(stop);
    if (at - c.t).abs() > crate::time::TIME_TIE_EPS {
        return refuse(format!("the stop is at t = {at}, the checkpoint at t = {}", c.t));
    }
    if let Some(i) = (0..=stop).find(|&i| record_at.only.is_some() && record_at.keeps(i)) {
        return refuse(format!("a prequential record was asked for at stop {i}, which it does not visit"));
    }
    if config.record_ancestry || config.record_predictions {
        return refuse("ancestry and one-step predictions are recorded only from the start of the run".into());
    }
    let n = config.n_particles;
    if c.states.len() != n || c.streams.process.len() != n
        || (config.record_prequential && c.streams.prequential.len() != n)
    {
        return refuse(format!(
            "the checkpoint holds {} particles and {} process and {} prequential streams; the \
             filter runs {n} particles", c.states.len(), c.streams.process.len(), c.streams.prequential.len()));
    }
    if let Some(s) = c.states.iter().find(|s| s.counts.len() != n_int || s.flow_accumulators.len() != n_tr
        || s.noise.len() != n_tr || s.acc.len() != n_acc || s.determ_carry.len() != n_tr)
    {
        return refuse(format!(
            "a particle holds {} counts, {} flows, {} carries and {} interval bins; the model has {n_int} \
             compartments, {n_tr} transitions and {n_acc} interval bins",
            s.counts.len(), s.flow_accumulators.len(), s.determ_carry.len(), s.acc.len()));
    }
    Ok(())
}

/// Weighted mean and quantiles from log-weighted samples.
/// Returns (mean, q05, q50, q95).
fn weighted_quantiles(values: &[f64], log_weights: &[f64]) -> (f64, f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let (mean, [q05, q50, q95]) =
        weighted_mean_and_quantiles(values, &normalize_log_weights(log_weights), [0.05, 0.50, 0.95]);
    (mean, q05, q50, q95)
}

/// [`StreamMeanSummary`] of `values` under `log_weights`: the same weighted
/// mean and quantile rule as [`weighted_quantiles`] (the `--trace` columns),
/// at the quartiles as well. NaN in every field when no weight is finite (the
/// stop collapsed, or every particle is dead), since normalising would then
/// fall back to uniform weights and summarise states the filter gave no
/// weight; and NaN when a particle with weight has a non-finite mean, which
/// has no place in a sort.
fn stream_mean_summary(values: &[f64], log_weights: &[f64]) -> StreamMeanSummary {
    let nan = StreamMeanSummary {
        mean: f64::NAN, q05: f64::NAN, q25: f64::NAN, q50: f64::NAN, q75: f64::NAN, q95: f64::NAN,
    };
    if !log_weights.iter().any(|w| w.is_finite()) {
        return nan;
    }
    let weights = normalize_log_weights(log_weights);
    if values.iter().zip(&weights).any(|(v, &w)| w > 0.0 && !v.is_finite()) {
        return nan;
    }
    // Weightless particles (dead, or scored -inf) may carry a NaN mean; they
    // take no part in the summary.
    let (values, weights): (Vec<f64>, Vec<f64>) = values.iter().zip(&weights)
        .filter(|(_, &w)| w > 0.0)
        .map(|(&v, &w)| (v, w))
        .unzip();
    let (mean, [q05, q25, q50, q75, q95]) =
        weighted_mean_and_quantiles(&values, &weights, [0.05, 0.25, 0.50, 0.75, 0.95]);
    StreamMeanSummary { mean, q05, q25, q50, q75, q95 }
}

/// The weighted mean of `values` and their weighted quantiles at `probs`,
/// for normalised `weights`: the smallest value whose cumulative weight, in
/// ascending order of value, reaches `p`.
fn weighted_mean_and_quantiles<const K: usize>(
    values: &[f64], weights: &[f64], probs: [f64; K],
) -> (f64, [f64; K]) {
    // Weighted mean
    let mean: f64 = values.iter().zip(weights).map(|(&v, &w)| v * w).sum();

    // Weighted quantiles: sort by value, walk cumulative weight
    let mut sorted: Vec<(f64, f64)> = values.iter().zip(weights).map(|(&v, &w)| (v, w)).collect();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let quantile = |p: f64| -> f64 {
        let mut cumw = 0.0;
        for &(val, w) in &sorted {
            cumw += w;
            if cumw >= p { return val; }
        }
        sorted.last().map_or(0.0, |&(v, _)| v)
    };

    (mean, probs.map(quantile))
}
