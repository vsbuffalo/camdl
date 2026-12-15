//! Iterated Filtering (IF2) — MLE via sequential Monte Carlo.
//!
//! Ionides, Bretó & King (2006), Ionides et al. (2015).
//!
//! IF2 runs a particle filter with perturbed parameters: at each
//! observation time, each particle's parameter vector is jittered by
//! a random walk with shrinking variance. Over M iterations, the
//! perturbation scale σ → 0 and the particle swarm concentrates
//! around the MLE.
//!
//! Ionides et al. (2015) Algorithm 1 is the normative reference for what
//! one iteration does, in what order:
//!
//! ```text
//!   Θ^F_{0,j} ~ h_0(θ | Θ^{m-1}_j; σ_m)                      [t=0 perturbation]
//!   X^F_{0,j} ~ f_{X_0}(x_0; Θ^F_{0,j})
//!   for n in 1..N:
//!     Θ^P_{n,j} ~ h_n(θ | Θ^F_{n-1,j}; σ_m)                  [perturb]
//!     X^P_{n,j} ~ f_{X_n|X_{n-1}}(· | X^F_{n-1,j}; Θ^P_{n,j})[propagate]
//!     w_{n,j}   = f_{Y_n|X_n}(y*_n | X^P_{n,j}; Θ^P_{n,j})   [weight]
//!     resample (Θ, X) jointly
//! ```
//!
//! The resample is skipped where every weight is exactly equal: the swarm is
//! then already uniformly weighted.
//!
//! Three properties of Algorithm 1 are easy to lose in an implementation.
//! Θ^{m-1}_j is the j-th particle of iteration m-1's final swarm, carried
//! forward whole; broadcasting the swarm mean to every particle would discard
//! the swarm's covariance (its memory of a likelihood ridge's direction) and
//! any separation between modes. The perturbation precedes the process step,
//! so one Θ^P_n drives both the simulation and the measurement density. And
//! x₀ is drawn per particle from *that particle's* t=0-perturbed θ; drawn once
//! from the swarm mean, a parameter reaching the model only through
//! `initial_conditions` would get no initial-state spread, so the weights
//! would never select on it.
//!
//! Key property: IF2 finds the MLE without computing the transition
//! density — it only needs the simulator (process model) and the
//! observation log-likelihood (dmeasure). This makes it compatible
//! with any simulation backend.

use std::time::Instant;

use rayon::prelude::*;

use crate::rng::StatefulRng;
use crate::error::{PFDegenerateKind, SimError};
use crate::schedule::Cursor;
use super::degeneracy::{
    ESS_FLOOR, check_iteration_budget, window_substep_cost, pf_bail_error, DeathMask,
};
use super::traits::{ProcessModel, ObservationModel};
use super::types::{ParticleState, normalize_log_weights, ess_from_log_weights, LOG_PROB_FLOOR, init_particle_rngs};
use numerics::log_sum_exp;
use super::resampling::{log_weights_all_equal, systematic_resample};

// Defined in `types.rs`, shared by all inference algorithms, and re-exported
// here; `cli` imports them through `inference::if2`.
pub use super::types::{Transform, EstimatedParam, ZSd, PerturbAt, Perturbation, If2Step};

/// A group of parameters with a joint simplex constraint (sum to 1).
/// Uses barycentric (log-ratio + softmax) transform, matching pomp's
/// `parameter_trans(barycentric = ...)`. All members are perturbed
/// jointly in log-ratio space; softmax inverse guarantees sum = 1.
#[derive(Clone, Debug)]
pub struct SimplexGroup {
    /// Indices into the params array for each member.
    pub indices: Vec<usize>,
    /// Each member's perturbation SD on the log-ratio scale, in the order of
    /// `indices`.
    pub sds: Vec<ZSd>,
}

impl SimplexGroup {
    /// Forward transform: fractions → log-ratios.
    /// z_i = log(x_i / sum(x)), matching pomp's to_log_barycentric.
    pub fn to_log_barycentric(&self, params: &[f64]) -> Vec<f64> {
        let fracs: Vec<f64> = self.indices.iter()
            .map(|&i| params[i].max(LOG_PROB_FLOOR))
            .collect();
        let sum: f64 = fracs.iter().sum();
        fracs.iter().map(|&f| (f / sum).max(LOG_PROB_FLOOR).ln()).collect()
    }

    /// Inverse transform: log-ratios → fractions via softmax.
    /// Numerically stable (max-subtraction trick). Guarantees sum = 1.
    pub fn from_log_barycentric(z: &[f64]) -> Vec<f64> {
        let max_z = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exp_z: Vec<f64> = z.iter().map(|&zi| (zi - max_z).exp()).collect();
        let sum: f64 = exp_z.iter().sum();
        exp_z.iter().map(|&e| e / sum).collect()
    }

    /// Perturb in log-ratio space and apply softmax inverse.
    /// Writes the new fractions directly into particle_params.
    pub fn perturb(
        &self,
        particle_params: &mut [f64],
        rng: &mut crate::rng::StatefulRng,
        cooling_now: f64,
    ) {
        let log_ratios = self.to_log_barycentric(particle_params);
        let perturbed: Vec<f64> = log_ratios.iter()
            .zip(&self.sds)
            .map(|(&z, &sd)| z + rng.normal() * sd.get() * cooling_now)
            .collect();
        let fracs = Self::from_log_barycentric(&perturbed);
        for (j, &idx) in self.indices.iter().enumerate() {
            particle_params[idx] = fracs[j];
        }
    }
}

/// IF2 configuration.
pub struct IF2Config {
    pub n_particles: usize,
    pub n_iterations: usize,
    /// The cooling schedule ([`CoolingSchedule`]): the perturbation SD reaches
    /// `fraction` of its initial value after `target_iters` iterations, then
    /// continues to cool.
    pub cooling: CoolingSchedule,
    pub dt: f64,
    /// Simulation start time (before first observation).
    pub t_start: f64,
    /// Simplex parameter groups (barycentric transform). Members are
    /// perturbed jointly in log-ratio space with softmax inverse.
    pub simplex_groups: Vec<SimplexGroup>,
    /// The step of each entry of `if2_params`, in the same order: an entry a
    /// simplex group contains is [`If2Step::SimplexMember`], every other entry
    /// is [`If2Step::Single`]. [`run_if2`] refuses a config that breaks either
    /// rule, or whose length differs from `if2_params`'s, with
    /// [`SimError::Validation`].
    pub steps: Vec<If2Step>,
    /// IC-free inference: still weight and resample at the first
    /// observation (pinning x₀ given y₁) but don't accumulate that
    /// step's log-sum-exp into the returned log-likelihood. Requires
    /// per-particle spread at t=0, typically from a parameter perturbed at
    /// [`PerturbAt::TimeZeroOnly`]: the t=0 perturbation moves each particle's θ and each
    /// particle then draws its own x₀ from that θ, so the
    /// first reweight has something to discriminate between. Without
    /// such a parameter the first reweight is a no-op and ic-free
    /// degenerates to silently dropping y₁ — the fit-config layer
    /// rejects that case.
    /// See docs/dev/proposals/archive/pre-alpha/2026-04-18-ic-free-inference.md.
    pub skip_first_obs_from_loglik: bool,

    /// Deterministic per-call compute budget (max cumulative
    /// particle-substeps before bailing with `PFIterationBudget`). Default
    /// `degeneracy::ITER_BUDGET`. Counted in substeps rather than time, so it
    /// trips at the same point on every machine. Not part of run identity.
    pub max_substeps: u64,

    /// The binomial sampler every particle's propagation draws use —
    /// BTPE or BTRS. Required, not defaulted: the two are not bit-compatible,
    /// so each construction site names the one its run's identity records
    /// (the method's `binomial` field) rather than inheriting a silent BTPE.
    pub binomial: crate::rng::BinomialAlgorithm,
}

impl super::traits::InferenceConfig for IF2Config {
    fn n_particles(&self) -> usize { self.n_particles }
    fn dt(&self) -> f64 { self.dt }
}

/// The IF2 cooling schedule, shared by `fit run`, `camdl profile` and the
/// preflight preview so the three cannot mean different things by one
/// `cooling` value.
///
/// pomp's geometric `cooling.fraction.50`, with `target_iters` playing pomp's
/// fixed 50: the perturbation SD reaches `fraction` of its initial value at the
/// end of iteration `target_iters`, and keeps cooling past it. Verified against
/// pomp 6.4 source: `pomp:::mif2_cooling` returns
/// `alpha = cooling.fraction.50^(m/50)` at the end of iteration `m`, and
/// `pomp:::mif2_pfilter` perturbs with `pmag = alpha · rw.sd` — so the exponent
/// is **1**. pomp also returns `gamma = alpha²` but does not use it for the
/// perturbation; an exponent of 2, taken from `gamma`, would cool twice as
/// fast as pomp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoolingSchedule {
    /// The fraction of the initial perturbation SD left at `target_iters`.
    pub fraction: f64,
    /// The iteration at which `fraction` is reached.
    pub target_iters: usize,
}

impl CoolingSchedule {
    /// pomp's `cooling.fraction.50`: the fraction is reached at iteration 50,
    /// whatever the run's length.
    pub const POMP_TARGET_ITERS: usize = 50;

    /// Per-filtering-step factor `c`: the SD at global step `s` is
    /// `initial · c^s`. Each iteration consumes `(1 + n_obs)` steps — one t=0
    /// perturbation plus one per observation — so `c` is chosen to reach
    /// `fraction` after `target_iters · (1 + n_obs)` steps. `n_obs` counts
    /// assimilation events (union indices where some stream holds a value),
    /// not the filter's stops.
    pub fn per_step_factor(&self, n_obs: usize) -> f64 {
        let total_target_steps = self.target_iters as f64 * (1 + n_obs) as f64;
        self.fraction.powf(1.0 / total_target_steps)
    }

    /// The multiplier on the perturbation SD at the end of iteration `iter`
    /// (1-based): `fraction^(iter / target_iters)`, matching pomp's `alpha`.
    /// The `(1 + n_obs)` step granularity cancels.
    pub fn multiplier_at_iter(&self, n_obs: usize, iter: usize) -> f64 {
        self.per_step_factor(n_obs).powf((iter * (1 + n_obs)) as f64)
    }
}

/// Result of one IF2 iteration.
#[derive(Clone, Debug)]
pub struct IF2IterResult {
    pub iteration: usize,
    /// True model log-likelihood P(data | θ̂) at the filter mean params,
    /// evaluated by a clean PF with no perturbation.
    /// Populated post-hoc by the caller (e.g., every N iterations). NaN when not evaluated.
    pub loglik: f64,
    /// IF2 perturbed-model log-likelihood (internal diagnostic only).
    /// Computed during IF2 with heterogeneous particle params. Peaks early
    /// due to perturbation smoothing, then declines as cooling progresses.
    /// Not useful for model assessment or convergence — use `loglik` instead.
    pub if2_perturbed_loglik: f64,
    /// Parameter means across live particles at end of this iteration.
    pub param_means: Vec<f64>,
    /// Per-parameter diagnostics, indexed by position in if2_params.
    pub param_diag: Vec<ParamIterDiag>,
    /// Cumulative count of per-particle recoverable death events during this
    /// iteration (particles marked dead by `DeathMask` and dropped at
    /// resampling).
    pub n_dead_particles: usize,
    /// Subset of `n_dead_particles` caused specifically by
    /// `SimError::InvalidNoiseAllocation`.
    pub n_invalid_noise_particles: usize,
    /// Assimilation windows in this iteration with `0 < ESS <= ESS_FLOOR`.
    pub n_low_ess_windows: usize,
    /// Assimilation windows in this iteration where every live particle had
    /// non-finite (`−∞`) observation log-likelihood (`ESS == 0`, filtering
    /// failure). IF2 continues without resampling through these windows and
    /// omits them from `if2_perturbed_loglik`.
    pub n_filtering_failures: usize,
    /// Minimum effective sample size across assimilation windows in this
    /// iteration (`f64::NAN` when there are no assimilation events).
    pub min_ess: f64,
}

/// Per-parameter diagnostics for one IF2 iteration.
#[derive(Clone, Debug)]
pub struct ParamIterDiag {
    pub param_index: usize,
    /// Weighted-variance selection ratio, averaged across observations.
    pub weighted_var_ratio: f64,
    /// Perturbation-to-cloud ratio: effective SD / sd(θ_k before perturbation).
    /// q ≪ 1 = perturbation too timid (late cooling).
    /// q ≫ 1 = perturbation dominates cloud (reinitializing).
    pub q_ratio: f64,
    /// The perturbation SD at the end of this iteration (after cooling), in
    /// z; for a simplex member, its group's SD on the log-ratio scale.
    pub effective_sd: f64,
}

/// Result of the full IF2 run.
pub struct IF2Result {
    pub iterations: Vec<IF2IterResult>,
    /// The estimate: the parameter means of the last iteration's swarm.
    pub mle: Vec<f64>,
    /// As `run_if2` returns it, the last iteration's perturbed
    /// log-likelihood. The caller overwrites it with a log-likelihood from an
    /// unperturbed particle filter after populating `IF2IterResult::loglik`
    /// on the iterations.
    pub final_loglik: f64,
    /// Last iteration's perturbed log-likelihood (IF2 engine diagnostic).
    pub last_loglik: f64,
}

/// Optional callback invoked after each IF2 iteration.
/// Arguments: `(iteration_index, log_likelihood, param_means)`.
///
/// The `log_likelihood` value is the IF2 in-run perturbed loglik
/// (matches `IF2IterResult.if2_perturbed_loglik`); the post-hoc
/// clean-PF re-evaluation that populates `IF2IterResult.loglik`
/// runs after `run_if2_with_progress` returns and is not visible
/// here. `param_means` is the iteration's filter-mean estimate of
/// every estimated parameter, in the same order as `if2_params`.
/// The runner uses this to stream a per-iteration trace row to
/// `chain_N/parameter_traces.tsv` so users can `tail -f` long
/// scout runs and watch parameters move in real time.
pub type ProgressCallback<'a> = Option<&'a dyn Fn(usize, f64, &[f64])>;

/// Run IF2.
///
/// # Arguments
/// * `process` — the process model the particles are propagated under
/// * `obs_model` — the observation model scoring each particle against the data
/// * `base_params` — starting parameter values (full vector)
/// * `if2_params` — parameters to estimate (subset of `base_params`)
/// * `config` — IF2 settings
/// * `seed` — base RNG seed
pub fn run_if2<P: ProcessModel<State = ParticleState>>(
    process: &P,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    base_params: &[f64],
    if2_params: &[EstimatedParam],
    config: &IF2Config,
    seed: u64,
) -> Result<IF2Result, SimError> {
    run_if2_with_progress(process, obs_model, base_params, if2_params, config,
        seed, None)
}

/// Validate `config.steps` against `param_plan` and `config.simplex_groups`,
/// returning one diagnostic SD before cooling per entry of `if2_params` (in
/// canonical `if2_params` order).
///
/// For scalar-only plans (`!param_plan.has_joint_blocks()`), `config.steps`
/// is in `if2_params` order and every validation rule matches the original
/// `step_sds` contract verbatim. For joint-reparameterized plans,
/// `config.steps` is in `param_plan.active()` order (length `n_active ==
/// if2_params.len()`), simplex members must be untouched scalars, and each
/// joint-mapped target's diagnostic SD is the RMS of its block's coordinate SDs.
fn step_sds_for_plan(
    if2_params: &[EstimatedParam],
    param_plan: &super::parameter_plan::ParameterPlan,
    config: &IF2Config,
) -> Result<Vec<f64>, SimError> {
    let n_active = param_plan.n_active();
    if config.steps.len() != n_active {
        return Err(SimError::Validation(format!(
            "IF2 has {} steps for {} estimated parameters",
            config.steps.len(),
            n_active
        )));
    }
    let active_names = param_plan.active_names();
    let scalar_model_idx = param_plan.active_scalar_model_indices();
    let mut active_sds = Vec::with_capacity(n_active);
    for (a, step) in config.steps.iter().enumerate() {
        let group_sd = scalar_model_idx[a].and_then(|midx| {
            config.simplex_groups.iter().find_map(|g| {
                g.indices
                    .iter()
                    .position(|&i| i == midx)
                    .map(|j| g.sds.get(j).copied())
            })
        });
        let sd = match (step, group_sd) {
            (If2Step::Single(p), None) => p.sd.get(),
            (If2Step::SimplexMember, Some(Some(sd))) => sd.get(),
            (If2Step::SimplexMember, Some(None)) => {
                return Err(SimError::Validation(format!(
                    "IF2: the simplex group containing `{}` has no SD for it",
                    active_names[a]
                )));
            }
            (If2Step::SimplexMember, None) => {
                return Err(SimError::Validation(format!(
                    "IF2: `{}` has a simplex member's step, but no simplex group contains it",
                    active_names[a]
                )));
            }
            (If2Step::Single(_), Some(_)) => {
                return Err(SimError::Validation(format!(
                    "IF2: `{}` is in a simplex group, which perturbs it, and also has a step of its own",
                    active_names[a]
                )));
            }
        };
        active_sds.push(sd);
    }

    if !param_plan.has_joint_blocks() {
        return Ok(active_sds);
    }
    let free_to_active = param_plan.free_to_active_slots();
    Ok((0..if2_params.len())
        .map(|fi| {
            let slots = &free_to_active[fi];
            if slots.is_empty() {
                0.0
            } else {
                let mean_sq: f64 =
                    slots.iter().map(|&a| active_sds[a].powi(2)).sum::<f64>() / slots.len() as f64;
                mean_sq.sqrt()
            }
        })
        .collect())
}

pub fn run_if2_with_progress<P: ProcessModel<State = ParticleState>>(
    process: &P,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    base_params: &[f64],
    if2_params: &[EstimatedParam],
    config: &IF2Config,
    seed: u64,
    on_iteration: ProgressCallback,
) -> Result<IF2Result, SimError> {
    let scalar_plan = super::parameter_plan::ParameterPlan::scalar(if2_params);
    run_if2_with_plan(
        process,
        obs_model,
        base_params,
        if2_params,
        &scalar_plan,
        config,
        seed,
        on_iteration,
    )
}

/// Run IF2 under `param_plan`. When `param_plan` has no joint blocks, executes
/// the exact scalar-perturbation path bit-identically; when joint
/// reparameterization blocks are present, particles perturb in the active
/// unconstrained `z` coordinates and decode into canonical `model` parameters
/// with no determinant penalty (IF2 is pure likelihood maximization).
#[allow(clippy::too_many_arguments)]
pub fn run_if2_with_plan<P: ProcessModel<State = ParticleState>>(
    process: &P,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    base_params: &[f64],
    if2_params: &[EstimatedParam],
    param_plan: &super::parameter_plan::ParameterPlan,
    config: &IF2Config,
    seed: u64,
    on_iteration: ProgressCallback,
) -> Result<IF2Result, SimError> {
    if param_plan.has_boxed_joint_target() {
        return Err(SimError::Validation(
            "IF2 does not support reparameterizations whose targets are boxed narrower than their kind's full range".into()
        ));
    }
    let use_joint = param_plan.has_joint_blocks();
    // The SD each entry's diagnostics report, before cooling.
    let diag_sds = step_sds_for_plan(if2_params, param_plan, config)?;
    let n = config.n_particles;
    let n_int = process.n_compartments();
    let n_tr = process.n_transitions();
    let n_obs = obs_model.n_observations();
    // Per-Interval-stream `acc` bins, sized from the obs model (the process
    // does not know `n_interval_streams`).
    let n_acc = obs_model.n_interval_streams();

    // Merged timeline spine: `StepPolicy::Exact` clips each substep to the next
    // observation boundary (same idiom as the bootstrap PF). Constant across IF2
    // iterations, so built once; reproduces dt.min(obs_time - t) exactly. Substep
    // times are `Schedule::substep_time(window_start, s)`, not an accumulated sum.
    let obs_times: Vec<f64> = (0..n_obs).map(|i| obs_model.obs_time(i)).collect();

    // The effect plan: the process's own clock decides when each effect fires
    // — chain-binomial is discrete-time, so every effect fires at the end of a
    // step of the run's grid `t_start + k·dt` — and the schedule lands on each
    // firing instant. Built once here and constant across IF2 iterations, from
    // `base_params`: a plan cannot hold per-particle fire times, so `build`
    // refuses an estimated parameter in any effect's schedule, events included;
    // a plan built from `base_params` would keep that fire time at its starting
    // value while the swarm's value for it drifted. Amounts stay per particle:
    // `step` and `apply_origin` evaluate them with the particle's own θ.
    let per_particle: Vec<usize> = if2_params.iter().map(|p| p.index).collect();
    let timeline = crate::intervention::ExactInferenceTimeline::build(
        process.try_compiled_model(),
        base_params,
        config.t_start,
        config.dt,
        process.fire_clock(config.dt),
        crate::boundary_times::ObsTimes::new(obs_times)?,
        &per_particle,
    )?;
    let schedule = timeline.schedule;
    let plan = timeline.plan;

    // The declared start. Start from `base_params` for non-estimated slots, then overwrite each
    // estimated slot with that `EstimatedParam`'s `.initial`. For
    // single-start fits `.initial == base_params[idx]` so this is a no-op;
    // for scout with per-chain random starts (or any caller that supplies
    // divergent `.initial` values per chain) this is what makes IF2 start
    // from the declared point; without it every chain would start from
    // `base_params` and differ only through its RNG stream.
    let mut start_params = base_params.to_vec();
    for spec in if2_params {
        if spec.index < start_params.len() {
            start_params[spec.index] = spec.initial;
        }
    }

    // The filter assimilates only at a union index where some stream
    // holds an observed value. A stop with none (a row every stream holds as
    // `NA`, a declared period's start) folds and resets the accumulators and
    // does nothing else: no weight, no diagnostic, no collapse-check window, no
    // resampling, and no parameter perturbation.
    //
    // Ionides et al. (2015, PNAS 112(3):719–724) Algorithm 1 perturbs θ once
    // per observation of y*_{1:N}, immediately before the process step that
    // carries the swarm to it, and once at t = 0. So the perturbation for an
    // assimilation event is drawn at the start of the first segment of its
    // interval — the segment that follows the previous assimilation event (or
    // t_start) — and a segment after the last assimilation event, which leads
    // to no observation, gets none. A stop the data do not observe therefore
    // moves neither the perturbation draws (each particle's stream carries the
    // perturbation and the process, in that order, exactly as without the stop)
    // nor the cooling count.
    let assimilation: Vec<bool> = (0..n_obs).map(|i| obs_model.assimilates_at(i)).collect();
    let n_assimilations = assimilation.iter().filter(|&&a| a).count();
    let opens_interval: Vec<bool> = (0..n_obs)
        .map(|k| (k == 0 || assimilation[k - 1]) && assimilation[k..].iter().any(|&a| a))
        .collect();

    // Per-filtering-step cooling factor — the one `CoolingSchedule`, shared with
    // the preflight preview and `camdl profile` so they can't drift. A step is a
    // perturbation: one at t = 0 and one per assimilation event.
    let per_step_cooling = config.cooling.per_step_factor(n_assimilations);

    let mut iterations = Vec::with_capacity(config.n_iterations);
    let mut global_step: u64 = 0; // total filtering steps across all iterations

    // Display-only diagnostic timer for `AllParticlesDead` bail messages;
    // never gates any decision.
    let t0_if2 = Instant::now();

    // Pre-allocate particle state, params, RNGs, and scratch buffers once.
    // States are re-drawn from each particle's θ at the start of every
    // iteration; the parameter swarm is not re-initialized.
    let mut states: Vec<ParticleState> = (0..n)
        .map(|_| ParticleState::new(n_int, n_tr, n_acc))
        .collect();
    // Θ^0_j = the declared start for every particle j. From here on each
    // particle carries its own θ across iterations: iteration m perturbs
    // Θ^{m-1}_j, the j-th particle of iteration m-1's final (resampled) swarm —
    // Ionides et al. (2015) Algorithm 1, and pomp's `mif2`, which carries the
    // full `paramMatrix` between iterations and uses the swarm mean only for
    // `traces`/`coef`. The swarm's spread is its memory of a likelihood ridge's
    // direction and of separate modes; resetting every particle to the swarm
    // mean each iteration would destroy both.
    let mut particle_params: Vec<Vec<f64>> = vec![start_params.clone(); n];
    // For joint reparameterizations, carry each particle's active unconstrained
    // coordinates `z` alongside `particle_params` so perturbations act directly
    // on `z` without redundant `from_model` calls per observation window.
    let simplex_model_indices: Vec<usize> = config
        .simplex_groups
        .iter()
        .flat_map(|g| g.indices.iter().copied())
        .collect();
    let mut particle_z: Vec<Vec<f64>> = if use_joint {
        let z0 = param_plan
            .try_encode(&start_params)
            .map_err(SimError::Validation)?;
        vec![z0; n]
    } else {
        Vec::new()
    };
    let mut z_buf: Vec<Vec<f64>> = if use_joint {
        vec![vec![0.0; param_plan.n_active()]; n]
    } else {
        Vec::new()
    };
    let mut scratches: Vec<P::Scratch> = (0..n)
        .map(|_| process.new_scratch())
        .collect();
    // Double-buffers for resampling (avoids clone allocation)
    let mut states_buf: Vec<ParticleState> = (0..n)
        .map(|_| ParticleState::new(n_int, n_tr, n_acc))
        .collect();
    let mut params_buf: Vec<Vec<f64>> = vec![vec![0.0; base_params.len()]; n];

    for iter in 0..config.n_iterations {

        // Per-particle RNG streams via ChaCha8's stream counter. iter in the top
        // 32 bits, particle i in the bottom 32 — fits 2^32
        // iterations × 2^32 particles with room to spare.
        let stream_base = (iter as u64) << 32;
        let mut rngs = init_particle_rngs(seed, n, stream_base, config.binomial);
        let mut resample_rng = StatefulRng::new_stream(
            seed,
            stream_base | super::types::RESAMPLE_RNG_STREAM,
        );

        // Diagnostic accumulators (averaged across observation times)
        let n_if2_params = if2_params.len();
        let mut wvr_accum = vec![0.0_f64; n_if2_params];
        let mut q_k_accum = vec![0.0_f64; n_if2_params];
        let mut diag_count = vec![0_usize; n_if2_params];

        // Initial parameter perturbation (at t=0)
        {
            let cooling_now = per_step_cooling.powf(global_step as f64);

            // Simplex groups: perturb jointly in log-ratio space
            for group in &config.simplex_groups {
                for i in 0..n {
                    group.perturb(&mut particle_params[i], &mut rngs[i], cooling_now);
                }
            }

            // Simplex members are perturbed by their group, above.
            if use_joint {
                for i in 0..n {
                    for (a, step) in config.steps.iter().enumerate() {
                        let If2Step::Single(perturbation) = step else { continue };
                        let sd = perturbation.sd.get() * cooling_now;
                        particle_z[i][a] += rngs[i].normal() * sd;
                    }
                    // Decode into canonical model parameters (no determinant penalty).
                    // A genuine map fault halts the fit; float64 coordinate saturation
                    // marks only that particle dead for standard init death handling.
                    match param_plan
                        .decode_model_only_skipping(
                            &particle_z[i],
                            &mut particle_params[i],
                            &simplex_model_indices,
                        )
                        .map_err(SimError::Validation)?
                    {
                        super::parameter_plan::DecodeOutcome::Valid(_) => {}
                        super::parameter_plan::DecodeOutcome::CoordinateOverflow => {
                            for spec in if2_params {
                                if !simplex_model_indices.contains(&spec.index) {
                                    particle_params[i][spec.index] = f64::NAN;
                                }
                            }
                        }
                        super::parameter_plan::DecodeOutcome::OutOfBox { .. } => {
                            unreachable!("IF2 refuses boxed joint targets at entry")
                        }
                    }
                }
            } else {
                for i in 0..n {
                    for (spec, step) in if2_params.iter().zip(&config.steps) {
                        let If2Step::Single(perturbation) = step else { continue };
                        let current = particle_params[i][spec.index];
                        let sd = perturbation.sd.get() * cooling_now;
                        let z = spec.to_transformed(current);
                        let new_val = spec.from_transformed(z + rngs[i].normal() * sd);
                        particle_params[i][spec.index] = new_val;
                    }
                }
            }
            global_step += 1;
        }

        // X^F_{0,j} ~ f_{X_0}(·; Θ^F_{0,j}) — Ionides et al. (2015) Algorithm 1.
        // Runs after the t=0 perturbation, once per particle, from that
        // particle's own θ. A parameter reaching the model only through
        // `initial_conditions` (a pure-IC `perturb_only_at_t0` param — `S0`,
        // `E0`, `I0`, or a simplex composition) has no other channel: it is
        // absent from every rate and from the observation model, so unless it
        // moves x₀ the weights are independent of it, the resampling is a blind
        // subsample, and its filter mean drifts without ever being selected.
        // Evaluating the initial state once from the swarm mean and copying it
        // to every particle would do exactly that, and silently, since
        // `ic_free = true` validates that a `perturb_only_at_t0` param exists
        // precisely to guarantee this t=0 spread.
        //
        // IF2 needs a draw of x₀ (`ProcessModel::initial_state_draw`), not a
        // density — the initial-state density `log p(x₀ | θ)` belongs to
        // PGAS's complete-data target and has no place in Algorithm 1. pomp
        // agrees: `mif2_pfilter` calls `rinit(object, params=tparams)` on the
        // per-particle perturbed parameter matrix.
        //
        // Each particle draws from its own stream `rngs[j]`, which is the
        // spread `ic_free` requires. For a deterministic `init {}`
        // `initial_state_draw` consumes nothing, so those streams are unchanged;
        // for a model whose `init {}` declares a law this is where IF2 gets its
        // per-particle initial-state spread.
        // Per-iteration death mask: deaths persist across non-assimilating
        // windows (a dead particle is never resumed without resampling) and
        // clear only after a successful resampling step replaces dead slots.
        let mut deaths = DeathMask::new(n);
        let mut n_dead_particles_iter: usize = 0;
        let mut n_invalid_noise_iter: usize = 0;

        let init_outcomes: Vec<Result<bool, SimError>> = states.iter_mut()
            .zip(particle_params.iter())
            .zip(rngs.iter_mut())
            .map(|((s, pp), rng)| {
                let init_state = match process.initial_state_draw(pp, rng) {
                    Ok(st) => st,
                    Err(e) if e.is_per_particle_recoverable() => return Ok(true),
                    Err(e) => return Err(e),
                };
                s.counts.copy_from_slice(&init_state.counts);
                // The effects at t_start act on this particle's x₀, with its
                // own θ, before the first step. A no-op when there are none.
                if DeathMask::classify(process.apply_origin(s, &plan, pp, config.t_start, config.dt))? {
                    return Ok(true);
                }
                s.reset_flows();
                s.reset_determ_carry();
                // Per-iteration re-seed (not a per-observation reset): zero both the
                // per-transition tally and every per-stream `acc` bin, so no
                // stale incidence or deterministic carry leaks across IF2 iterations.
                for a in &mut s.acc { *a = 0; }
                Ok(false)
            })
            .collect();
        let newly_dead_init = init_outcomes.iter().filter(|r| matches!(r, Ok(true))).count();
        deaths.absorb(init_outcomes)?;
        n_dead_particles_iter += newly_dead_init;
        if deaths.all_dead() {
            return Err(pf_bail_error(
                PFDegenerateKind::AllParticlesDead, 0, t0_if2.elapsed().as_secs_f64(),
            ));
        }

        let mut log_weights = vec![0.0_f64; n];
        let mut total_loglik = 0.0;
        let mut n_low_ess_windows: usize = 0;
        let mut n_filtering_failures: usize = 0;
        let mut min_ess = f64::INFINITY;
        let mut t = config.t_start;

        // Cumulative particle-substep count for the
        // deterministic compute-budget guard, scoped per IF2 iteration
        // (each iteration is one PF evaluation; `ITER_BUDGET` bounds a
        // single eval, independent of how many iterations the fit runs).
        let mut iters: u64 = 0;

        // The step IC-free inference leaves out of the log-likelihood: the
        // first index that carries an observation, not necessarily 0.
        let first_observation_idx = obs_model.first_observation_idx();
        // The SD the current interval's perturbation was drawn at; read by the
        // per-parameter diagnostics at the interval's assimilation event.
        let mut cooling_now = per_step_cooling.powf(global_step as f64);
        for obs_idx in 0..n_obs {
            let assimilates = assimilation[obs_idx];
            // Perturb — Ionides et al. (2015) Algorithm 1, first line of the
            // inner loop. This runs before the process step so the same
            // Θ^P_n drives the simulation of X_n and the measurement density
            // g(y_n | X_n; Θ^P_n) below. Propagating at Θ^F_{n-1}
            // and scoring at Θ^P_n decouples the two: for a parameter living
            // in both the process and the observation model that is a genuine
            // error, not a phase offset that vanishes as σ → 0.
            //
            // pomp does the same — `pomp:::mif2_pfilter` (R/mif2.R, pomp
            // 6.4.0.2): `randwalk_perturbation` → `rprocess` → `dmeasure`,
            // all three on one `tparams`.
            //
            // Only `PerturbAt::EveryObservation` steps perturb here. A
            // `TimeZeroOnly` parameter is perturbed at t=0 only (pomp's `ivp()`
            // in `rw.sd`), and simplex members are perturbed jointly at t=0
            // only (they are always initial-state parameters).
            //
            // `cooling_now` is also read by the per-parameter diagnostics
            // after the weighting; the `global_step` accounting is one t=0
            // step plus one per assimilation event, so the SD applied for the
            // k-th assimilation event is `per_step_cooling^(k+1)`. Only the
            // first segment of an assimilation interval perturbs (see above).
            if opens_interval[obs_idx] {
                cooling_now = per_step_cooling.powf(global_step as f64);
                if use_joint {
                    for i in 0..n {
                        if deaths.is_dead(i) { continue; }
                        for (a, step) in config.steps.iter().enumerate() {
                            let If2Step::Single(Perturbation { sd: step_sd, at: PerturbAt::EveryObservation }) = step
                            else { continue };
                            let sd = step_sd.get() * cooling_now;
                            particle_z[i][a] += rngs[i].normal() * sd;
                        }
                        match param_plan
                            .decode_model_only_skipping(
                                &particle_z[i],
                                &mut particle_params[i],
                                &simplex_model_indices,
                            )
                            .map_err(SimError::Validation)?
                        {
                            super::parameter_plan::DecodeOutcome::Valid(_) => {}
                            super::parameter_plan::DecodeOutcome::CoordinateOverflow => {
                                // Float64 saturation of C(z) marks only this particle dead.
                                for spec in if2_params {
                                    if !simplex_model_indices.contains(&spec.index) {
                                        particle_params[i][spec.index] = f64::NAN;
                                    }
                                }
                            }
                            super::parameter_plan::DecodeOutcome::OutOfBox { .. } => {
                                unreachable!("IF2 refuses boxed joint targets at entry")
                            }
                        }
                    }
                } else {
                    for i in 0..n {
                        // Never perturb a particle that is already dead (for
                        // instance from t=0 init or a prior window where resampling
                        // was skipped): its trajectory cannot resume until
                        // resampling replaces it with a live ancestor.
                        if deaths.is_dead(i) { continue; }
                        for (spec, step) in if2_params.iter().zip(&config.steps) {
                            let If2Step::Single(Perturbation { sd: step_sd, at: PerturbAt::EveryObservation }) = step
                            else { continue };
                            let current = particle_params[i][spec.index];
                            let sd = step_sd.get() * cooling_now;
                            let z = spec.to_transformed(current);
                            let new_val = spec.from_transformed(z + rngs[i].normal() * sd);
                            particle_params[i][spec.index] = new_val;
                        }
                    }
                }
                global_step += 1;
            }

            // Propagate — batched parallel dispatch per observation interval.
            let obs_time = obs_model.obs_time(obs_idx);
            let t_start = t;
            let dt = config.dt;
            let cur = Cursor {
                obs_idx,
                effect_idx: schedule.effect_idx_at(t_start),
                ..Default::default()
            };

            // Deterministic compute-budget guard, checked before the window
            // (same closed-form scalar cost + placement as bootstrap_filter):
            // a pathological dt aborts before the substep loop runs.
            let cost = window_substep_cost(n, t, obs_time, dt);
            if let Some(kind) = check_iteration_budget(iters, cost, config.max_substeps) {
                return Err(pf_bail_error(kind, obs_idx, t0_if2.elapsed().as_secs_f64()));
            }
            iters = iters.saturating_add(cost);

            // Each particle returns `Ok((died_now, was_invalid_noise))`:
            // already-dead particles stay dead without stepping; a live
            // particle hitting a per-particle-recoverable error dies for this
            // window and all subsequent non-assimilating windows until
            // resampling; structural / non-recoverable errors propagate.
            let step_outcomes: Vec<Result<(bool, bool), SimError>> = states.par_iter_mut()
                .zip(particle_params.par_iter())
                .zip(rngs.par_iter_mut())
                .zip(scratches.par_iter_mut())
                .zip(deaths.as_slice().par_iter())
                .map(|((((state, pp), rng), scratch), &already_dead)| {
                    if already_dead {
                        return Ok((false, false));
                    }
                    // Stage per-eval bindings and validate/stage any JointGamma
                    // allocations ONCE for this particle's perturbed θ (`pp`)
                    // across this window. For mock processes without a
                    // CompiledModel, fall back to `process.validate_params`.
                    let staged_eval = match process.try_compiled_model() {
                        Some(m) => match crate::resolved_expr::stage_eval(m, pp, t_start, config.dt) {
                            Ok(s) => s,
                            Err(e) => {
                                let is_noise = matches!(e, SimError::InvalidNoiseAllocation { .. });
                                if DeathMask::classify(Err(e))? {
                                    return Ok((true, is_noise));
                                }
                                None
                            }
                        },
                        None => {
                            if let Err(e) = process.validate_params(pp, t_start, config.dt) {
                                let is_noise = matches!(e, SimError::InvalidNoiseAllocation { .. });
                                if DeathMask::classify(Err(e))? {
                                    return Ok((true, is_noise));
                                }
                            }
                            None
                        }
                    };
                    let staged = staged_eval.as_ref();
                    // Shared inner-substep walk (Schedule::substeps); IF2's body is
                    // just the kernel step with the per-particle perturbed params.
                    // `fired` lands the cursor-keyed scheduled-intervention batch.
                    for (t_local, step_dt, fired) in schedule.substeps(cur, t_start) {
                        let due_iv: &[usize] = match fired {
                            Some(idx) => plan.batch(idx),
                            None => &[],
                        };
                        if let Err(e) = process.step(state, pp, t_local, step_dt, staged, rng, scratch, due_iv) {
                            let is_noise = matches!(e, SimError::InvalidNoiseAllocation { .. });
                            if DeathMask::classify(Err(e))? {
                                return Ok((true, is_noise));
                            }
                        }
                    }
                    Ok((false, false))
                })
                .collect();
            let mut death_flags = Vec::with_capacity(n);
            for r in step_outcomes {
                let (died_now, is_noise) = r?;
                if died_now {
                    n_dead_particles_iter += 1;
                    if is_noise {
                        n_invalid_noise_iter += 1;
                    }
                }
                death_flags.push(Ok(died_now));
            }
            deaths.absorb(death_flags)?;
            t = schedule.window_end(cur, t);

            // Fold: close this interval's flow into
            // each Interval stream's persistent `acc` bin, once per observation,
            // serial, BEFORE scoring. Dead particles are skipped; their state
            // is invalid until resampling replaces them.
            for (i, s) in states.iter_mut().enumerate() {
                if !deaths.is_dead(i) {
                    obs_model.fold_into_acc(&s.flow_accumulators, &mut s.acc);
                }
            }

            // If every particle died during a non-assimilating window, bail
            // immediately instead of carrying a dead swarm forward.
            if !assimilates && deaths.all_dead() {
                return Err(pf_bail_error(
                    PFDegenerateKind::AllParticlesDead, obs_idx, t0_if2.elapsed().as_secs_f64(),
                ));
            }

            // Score, check and resample at an assimilation event only.
            // The weights stay 0 at a stop that does not assimilate; the
            // resampling call is skipped, and `deaths` persists until an actual
            // resampling step replaces dead particles.
            if assimilates {
                // Every particle died from recoverable step errors: no valid
                // state or parameter vector exists to carry forward.
                if deaths.all_dead() {
                    return Err(pf_bail_error(
                        PFDegenerateKind::AllParticlesDead, obs_idx, t0_if2.elapsed().as_secs_f64(),
                    ));
                }

                // Weight by observation likelihood — at the same θ that drove the
                // step above. Dead particles receive −∞ weight directly.
                for i in 0..n {
                    log_weights[i] = if deaths.is_dead(i) {
                        f64::NEG_INFINITY
                    } else {
                        obs_model.log_likelihood(&states[i], obs_idx, &particle_params[i])
                    };
                }

                let ess_now = ess_from_log_weights(&log_weights);
                if ess_now < min_ess {
                    min_ess = ess_now;
                }

                // Log-likelihood increment. Under IC-free inference
                // (`config.skip_first_obs_from_loglik`), the first
                // observation still reweights and resamples (that's the
                // pinning of x₀ given y₁) but is dropped from the
                // accumulated log-likelihood. See
                // docs/dev/proposals/archive/pre-alpha/2026-04-18-ic-free-inference.md.
                let ll_inc = log_sum_exp(&log_weights) - (n as f64).ln();

                if !ll_inc.is_finite() {
                    // Filtering failure (ESS == 0): every live particle scored
                    // −∞ on the observation model. IF2 continues rather than
                    // bailing (matching pomp's `mif2`, `src/pfilter.c:89-95,
                    // 202-213`), because parameter perturbations regenerate
                    // diversity and post-hoc `loglik_eval` scores the final
                    // estimate independently.
                    //
                    // Never call `systematic_resample` here: its uniform
                    // fallback would resample dead slots (`deaths`) with
                    // invalid state and parameters. Leave live particles
                    // untouched; if any particles died from step errors during
                    // this window, replace ONLY those dead slots from
                    // surviving live particles and clear `deaths`.
                    n_filtering_failures += 1;
                    if deaths.count() > 0 {
                        let live_indices: Vec<usize> = (0..n).filter(|&i| !deaths.is_dead(i)).collect();
                        let mut cursor = 0usize;
                        for i in 0..n {
                            let src = if deaths.is_dead(i) {
                                let s = live_indices[cursor % live_indices.len()];
                                cursor += 1;
                                s
                            } else {
                                i
                            };
                            states_buf[i].copy_from(&states[src]);
                            params_buf[i].copy_from_slice(&particle_params[src]);
                            if use_joint {
                                z_buf[i].copy_from_slice(&particle_z[src]);
                            }
                        }
                        std::mem::swap(&mut states, &mut states_buf);
                        std::mem::swap(&mut particle_params, &mut params_buf);
                        if use_joint {
                            std::mem::swap(&mut particle_z, &mut z_buf);
                        }
                        deaths.clear();
                    }
                } else {
                    if ess_now <= ESS_FLOOR {
                        n_low_ess_windows += 1;
                    }

                    // Per-parameter diagnostics (before resampling, using continuous weights):
                    //
                    // weighted_var_ratio: Var_w(θ_k) / Var(θ_k post-perturbation)
                    //   where Var_w uses normalized importance weights.
                    //   Measures selection pressure without resampling noise.
                    //
                    // q_k: effective SD / sd(θ_k before perturbation)
                    //   Perturbation-to-cloud width ratio.
                    //
                    // Dead particles and non-finite parameter entries are excluded
                    // explicitly: `0.0 * NaN == NaN` would otherwise poison the
                    // weighted moments.
                    {
                        let weights = normalize_log_weights(&log_weights);

                        for (pi, spec) in if2_params.iter().enumerate() {
                            let mut n_valid = 0usize;
                            let mut sum_u = 0.0_f64;
                            let mut sum_w = 0.0_f64;
                            let mut w_tot = 0.0_f64;
                            for i in 0..n {
                                if deaths.is_dead(i) { continue; }
                                let v = particle_params[i][spec.index];
                                if !v.is_finite() { continue; }
                                n_valid += 1;
                                sum_u += v;
                                let w = weights[i];
                                if w > 0.0 && w.is_finite() {
                                    sum_w += w * v;
                                    w_tot += w;
                                }
                            }

                            // Unweighted variance (post-perturbation live cloud)
                            let var_u = if n_valid > 0 {
                                let nf = n_valid as f64;
                                let mean_u = sum_u / nf;
                                let mut sq = 0.0_f64;
                                for i in 0..n {
                                    if deaths.is_dead(i) { continue; }
                                    let v = particle_params[i][spec.index];
                                    if !v.is_finite() { continue; }
                                    sq += (v - mean_u).powi(2);
                                }
                                sq / nf
                            } else {
                                0.0
                            };

                            // Weighted variance (what the weights "want" the cloud to look like)
                            let var_w = if w_tot > 0.0 {
                                let mean_w = sum_w / w_tot;
                                let mut sq = 0.0_f64;
                                for i in 0..n {
                                    if deaths.is_dead(i) { continue; }
                                    let v = particle_params[i][spec.index];
                                    if !v.is_finite() { continue; }
                                    let w = weights[i];
                                    if w > 0.0 && w.is_finite() {
                                        sq += (w / w_tot) * (v - mean_w).powi(2);
                                    }
                                }
                                sq
                            } else {
                                0.0
                            };

                            let wvr = if var_u > 1e-30 { var_w / var_u } else { 1.0 };
                            wvr_accum[pi] += wvr;

                            // q_k: effective perturbation / cloud width
                            let sd_u = var_u.sqrt();
                            let eff_sd = diag_sds[pi] * cooling_now;
                            let q = if sd_u > 1e-30 { eff_sd / sd_u } else { 0.0 };
                            q_k_accum[pi] += q;

                            diag_count[pi] += 1;
                        }
                    }

                    if !(config.skip_first_obs_from_loglik && Some(obs_idx) == first_observation_idx) {
                        total_loglik += ll_inc;
                    }

                    // Resample states and parameters jointly via double-buffer (no
                    // allocation), unless every weight is exactly equal: the
                    // swarm is then already uniformly weighted, and a resample
                    // would only add Monte Carlo variance and lose distinct
                    // parameter ancestors. Skipping it does not draw from the
                    // resampling stream, so every later resample in this iteration
                    // draws differently and the surviving parameter ancestry
                    // differs from a run that resampled here.
                    //
                    // Clear `deaths` ONLY after resampling has replaced dead slots
                    // with surviving live ancestors.
                    if !log_weights_all_equal(&log_weights) {
                        let indices = systematic_resample(&log_weights, &mut resample_rng);
                        for (i, &src) in indices.iter().enumerate() {
                            states_buf[i].copy_from(&states[src]);
                            params_buf[i].copy_from_slice(&particle_params[src]);
                            if use_joint {
                                z_buf[i].copy_from_slice(&particle_z[src]);
                            }
                        }
                        std::mem::swap(&mut states, &mut states_buf);
                        std::mem::swap(&mut particle_params, &mut params_buf);
                        if use_joint {
                            std::mem::swap(&mut particle_z, &mut z_buf);
                        }
                        deaths.clear();
                    }
                }
            }

            // Reset. `flow_accumulators` is zeroed in full; of the per-stream
            // `acc` bins, only those of Interval streams scheduled at this
            // union index are zeroed.
            for s in &mut states {
                s.reset_flows();
                obs_model.reset_due_acc(obs_idx, &mut s.acc);
            }
            log_weights.fill(0.0);
        }

        // Swarm mean over live finite particles: this iteration's point
        // estimate (trace + MLE). It is a summary only — the next iteration
        // starts from the swarm itself.
        let mut param_means = start_params.clone();
        for spec in if2_params {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for i in 0..n {
                if deaths.is_dead(i) { continue; }
                let v = particle_params[i][spec.index];
                if !v.is_finite() { continue; }
                sum += v;
                cnt += 1;
            }
            if cnt == 0 {
                return Err(pf_bail_error(
                    PFDegenerateKind::AllParticlesDead,
                    n_obs.saturating_sub(1),
                    t0_if2.elapsed().as_secs_f64(),
                ));
            }
            param_means[spec.index] = sum / cnt as f64;
        }

        // If a trailing non-assimilating window left dead particles without
        // resampling, replace their parameter vectors from surviving live
        // particles before the next iteration starts so invalid parameters
        // never propagate across iterations.
        if deaths.count() > 0 {
            let live_indices: Vec<usize> = (0..n).filter(|&i| !deaths.is_dead(i)).collect();
            if live_indices.is_empty() {
                return Err(pf_bail_error(
                    PFDegenerateKind::AllParticlesDead,
                    n_obs.saturating_sub(1),
                    t0_if2.elapsed().as_secs_f64(),
                ));
            }
            let mut cursor = 0usize;
            for i in 0..n {
                if deaths.is_dead(i) {
                    let src = live_indices[cursor % live_indices.len()];
                    let cloned = particle_params[src].clone();
                    particle_params[i] = cloned;
                    if use_joint {
                        let cloned_z = particle_z[src].clone();
                        particle_z[i] = cloned_z;
                    }
                    cursor += 1;
                }
            }
        }

        // Per-parameter diagnostics for this iteration
        // Diagnostic SD at the end of this iteration. `iter` counts from 0 and
        // `multiplier_at_iter` takes the number of iterations completed.
        let cooling_at_iter = config.cooling.multiplier_at_iter(n_assimilations, iter + 1);
        let param_diag: Vec<ParamIterDiag> = if2_params.iter().enumerate().map(|(pi, spec)| {
            let cnt = diag_count[pi].max(1) as f64;
            ParamIterDiag {
                param_index: spec.index,
                weighted_var_ratio: wvr_accum[pi] / cnt,
                q_ratio: q_k_accum[pi] / cnt,
                effective_sd: diag_sds[pi] * cooling_at_iter,
            }
        }).collect();

        iterations.push(IF2IterResult {
            iteration: iter,
            loglik: f64::NAN, // populated post-hoc by CLI via clean PF
            if2_perturbed_loglik: total_loglik,
            param_means: param_means.clone(),
            param_diag,
            n_dead_particles: n_dead_particles_iter,
            n_invalid_noise_particles: n_invalid_noise_iter,
            n_low_ess_windows,
            n_filtering_failures,
            min_ess: if min_ess.is_finite() { min_ess } else { f64::NAN },
        });

        // Report progress (passes filter-mean params so the runner can
        // stream a trace row per iteration; see ProgressCallback doc).
        if let Some(cb) = &on_iteration {
            cb(iter, total_loglik, &param_means);
        }
        if n_dead_particles_iter > 0 {
            log::debug!(
                "if2 iter {}: {} per-particle recoverable death(s) ({} invalid noise allocation)",
                iter, n_dead_particles_iter, n_invalid_noise_iter);
        }
        if n_filtering_failures > 0 || n_low_ess_windows > 0 {
            log::debug!(
                "if2 iter {}: {} filtering-failure window(s) (ESS=0), {} low-ESS window(s) \
                 (0 < ESS <= {}) out of {} assimilations (min ESS = {:.2})",
                iter, n_filtering_failures, n_low_ess_windows, ESS_FLOOR, n_assimilations, min_ess);
        }

    }

    let last_iter = iterations.last().expect("n_iterations ≥ 1 enforced at FitConfigV2::validate");

    // Validate the final reported swarm-mean MLE explicitly: for nonlinear or
    // non-convex parameter constraints, the arithmetic mean of valid particles
    // is not guaranteed feasible. Never silently project it into the feasible
    // set; surface a clear diagnostic if infeasible.
    for spec in if2_params {
        let v = last_iter.param_means[spec.index];
        if !v.is_finite() {
            return Err(SimError::Validation(format!(
                "IF2 final swarm-mean estimate for parameter '{}' is non-finite ({v})",
                spec.name
            )));
        }
    }
    process.validate_params(&last_iter.param_means, config.t_start, config.dt).map_err(|e| {
        SimError::Validation(format!(
            "IF2 final swarm-mean parameter estimate is outside the feasible parameter space: {e}"
        ))
    })?;

    // IF2 cooling drives the perturbed-particle swarm to a delta at the MLE
    // asymptotically, so the last iteration's filter mean is the MLE by
    // construction. Selecting an earlier iteration whose perturbed-loglik
    // happened to score higher would pick a wider, less-converged swarm —
    // `IF2IterResult::if2_perturbed_loglik` is not useful for model
    // assessment or convergence.
    //
    // The caller (`run_chains_with_per_chain_params` in cli/src/fit/runner.rs)
    // re-scores selected iterations with a clean PF and runs a separate
    // loglik_eval pass; that pass decides cross-chain winner selection
    // (`select_winner_summary`).
    Ok(IF2Result {
        mle: last_iter.param_means.clone(),
        final_loglik: last_iter.if2_perturbed_loglik,
        last_loglik: last_iter.if2_perturbed_loglik,
        iterations,
    })
}

