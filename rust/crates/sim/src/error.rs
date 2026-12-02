#[derive(Debug, thiserror::Error)]
pub enum SimError {
    #[error("config variant does not match simulator: expected {expected}, got {got}")]
    ConfigMismatch { expected: &'static str, got: &'static str },

    #[error("unknown compartment '{0}'")]
    UnknownCompartment(String),

    #[error("unknown parameter '{0}'")]
    UnknownParameter(String),

    #[error("unknown model constant '{0}'")]
    UnknownConstant(String),

    #[error("unknown time function '{0}'")]
    UnknownTimeFunction(String),

    #[error("unknown table '{0}'")]
    UnknownTable(String),

    #[error("table lookup error: {0}")]
    TableLookup(String),

    #[error("negative propensity {value} for transition '{transition}' at t={t}")]
    NegativePropensity { transition: String, value: f64, t: f64 },

    #[error("model validation error: {0}")]
    Validation(String),

    /// A rate expression has no defined value at this state: a division or
    /// modulus by zero, a `log` or `sqrt` outside its domain, or a NaN result
    /// ([`CollapseKind`]). Evaluating it as zero would turn a patch whose
    /// population empties into a silent zero force of infection, so it is an
    /// error unless the run sets `allow_degenerate_rates`
    /// ([`crate::compiled_model::EvalSettings`]), which evaluates the
    /// expression as 0.
    #[error("numerical collapse ({kind:?}) in rate expression at t={t}")]
    NumericalCollapse { kind: CollapseKind, t: f64 },

    /// A compartment count is below zero, for a reason in the model or its
    /// configuration ([`NegativeCountCause`]): an initial state that
    /// evaluates negative at these parameters (`InitialState`) or that a
    /// random initial law drew negative (`InitialStateDrawn`), or an effect
    /// that adds or transfers a negative amount or leaves a compartment
    /// negative. The two initial-state causes are handled differently:
    /// the first rejects θ, and the second stops the run, because discarding
    /// only the negative draws would condition the initial-state
    /// distribution the model declares. A *transition*
    /// never produces one — a negative left by the transition stage is a
    /// simulator bug and is reported as [`SimError::SimulatorInvariant`].
    ///
    /// For the two initial-state causes `attempted_value` is the compartment's
    /// value when the step that detected it began — its starting value — and
    /// `t` is when it was detected.
    #[error("{}", negative_count_message(.compartment, *.attempted_value, *.t, *.cause))]
    NegativeCount {
        compartment: String,
        attempted_value: i64,
        t: f64,
        cause: NegativeCountCause,
    },

    /// A particle-filter run degenerated and returned no likelihood estimate.
    /// This describes one run of a finite swarm at these parameters. It does
    /// not establish that `p(y | θ)` is zero: more particles or another seed
    /// may return a finite estimate at the same θ.
    ///
    /// Detected at an observation-window boundary, in one of two ways
    /// ([`PFDegenerateKind`]):
    ///
    /// - `EssCollapsed`: the effective sample size has stayed at or below
    ///   `inference::degeneracy::ESS_FLOOR` for `ESS_COLLAPSE_WINDOWS`
    ///   consecutive windows. A run of windows is required because a
    ///   single-window dip is ordinary at an epidemic peak.
    /// - `AllParticlesDead`: every particle hit a per-particle-recoverable
    ///   error. This is the limiting case of ESS collapse, reported
    ///   separately because it is cheap to detect and its cause is a failure
    ///   in propagation, where `EssCollapsed` is a failure of the weights.
    ///
    /// Handling: the whole filter call fails, so this is not per-particle
    /// recoverable. It is not `is_structural` either. When a sampler
    /// evaluates a *proposed* θ, the caller scores the failed run as −∞ and
    /// the Metropolis–Hastings step rejects the proposal; that is the policy
    /// for a failed estimate, and it is not a claim about the likelihood at
    /// that θ. At a chain's initial θ the caller reports a `BadInit`
    /// diagnostic and skips the chain.
    #[error("particle filter degeneracy ({kind:?}) at obs_window {obs_window}, elapsed {elapsed_s:.2}s")]
    PFDegenerate {
        kind: PFDegenerateKind,
        obs_window: usize,
        elapsed_s: f64,
    },

    /// Propagating an observation window would push the particle filter's
    /// cumulative particle-substep count past
    /// `inference::degeneracy::ITER_BUDGET`, a fixed limit on the compute one
    /// filter call may spend. The limit is a resource policy and says nothing
    /// about the likelihood at these parameters.
    ///
    /// The count is `n_particles · ceil((obs_time − t)/dt)` summed over
    /// windows, a function of the configuration alone. A limit on elapsed
    /// time would trip on a slow machine and not on a fast one, so the
    /// log-likelihood a fit stores would depend on where it ran; a limit on
    /// this count trips identically at any machine speed or thread count.
    ///
    /// The count depends only on `n_particles`, `dt` and the observation
    /// schedule. A sampler passes the same three to every likelihood
    /// evaluation of every chain, so within a sampling run a limit that
    /// trips once trips at every evaluation. The error is therefore handled
    /// as fatal there: the remedy is a larger `dt`, a shorter horizon or
    /// fewer particles, and moving on to another chain would not help. Other
    /// evaluations in the same fit have a different count and can exceed the
    /// budget when sampling did not: the step-convergence check halves `dt`
    /// at each rung, and the likelihood evaluations a fit reports have their
    /// own particle count.
    #[error("particle filter compute budget exceeded at obs_window {obs_window}: \
             propagating this window needs {attempted_substeps} cumulative particle-substeps, \
             over the engine budget of {budget_substeps} (gh#147 M3.1: a deterministic \
             compute-blowup guard — your dt is too small, the horizon too long, or there are \
             too many particles for the budget; reduce --dt resolution, shorten t_end, or lower \
             --particles)")]
    PFIterationBudget {
        obs_window: usize,
        attempted_substeps: u64,
        budget_substeps: u64,
    },

    /// A PGAS (particle Gibbs with ancestor sampling) chain was refused at
    /// its start: the complete-data log-posterior at the starting pair
    /// `(θ₀, X₀)`, `log p(y, X₀ | θ₀) + log p(θ₀)`, is non-finite, and is
    /// still non-finite after the sampler's first complete Gibbs sweep.
    ///
    /// The value belongs to the pair and does not show that `θ₀` has zero
    /// posterior density. A `−∞` at `(θ₀, X₀)` is usually the observation
    /// term: `X₀` is one stochastic reference draw, and the `X|θ,y` move
    /// routinely replaces it with a trajectory that explains the data at the
    /// same `θ₀`. Refusing on the initial value alone would refuse chains
    /// that recover, so the chain is given one sweep.
    ///
    /// A chain that is still at `−∞` after that sweep makes no progress in θ
    /// while `X` stays where it is. The `θ|X` step scores each proposal
    /// against the current `X`, so with both the current and the proposed
    /// value at `−∞` the Metropolis–Hastings ratio is NaN and rejects. Under
    /// NUTS, `log p = −∞` gives `h0 = +∞`, so
    /// `(h_new − h0).abs() > delta_max` flags every doubling divergent and
    /// the tree stops at depth 0. The `X|θ,y` move is stochastic, so a later
    /// sweep could still find a finite trajectory: each later sweep is an
    /// independent retry of the move that has just failed, at the same `θ₀`.
    /// Refusing after one sweep is therefore a policy and not a proof that
    /// the chain could never recover. The reason is not that the chain
    /// repeats a value: a Metropolis–Hastings chain repeats its state at
    /// every rejection, and those repeats are valid draws. It is that this
    /// chain has not reached a state of finite posterior density, so what it
    /// records is its starting point and not a draw from a chain that
    /// targets the posterior. Pooled with the other chains, those records
    /// would enter the posterior summaries and R̂ as if they were draws.
    ///
    /// Handling: not `is_structural`. Like `PFDegenerate` this concerns one
    /// chain's start and not the model, and the fit's other chains run
    /// normally. The driver (`cli/src/fit/pgas.rs`) turns it into a `BadInit`
    /// diagnostic and skips the chain, and fails the fit only when every
    /// chain is refused.
    #[error("chain start has zero posterior density and did not recover on its \
             first trajectory update: the initial complete-data log-posterior is \
             {log_posterior} (log-likelihood terms: transition {transition}, \
             observation {observation}, ivp {ivp}; log prior {log_prior}); {init}")]
    NonFiniteChainStart {
        /// `transition + observation + ivp + log_prior` — the number the
        /// chain would have been seeded with.
        log_posterior: f64,
        /// Complete-data transition term. Non-finite here means a
        /// `step_one` / `log_transition_density_substep` disagreement — a
        /// bug, not a bad start.
        transition: f64,
        /// Observation term `log p(y | X₀)`. The common cause: the reference
        /// trajectory predicts zero where the data is positive.
        observation: f64,
        /// Initial-state (IVP) Binomial term.
        ivp: f64,
        /// `Σ log p(θ₀)` over the estimated parameters. Non-finite here means
        /// the start is outside its own prior's support.
        log_prior: f64,
        /// How `X₀` was obtained. `ForwardDraw(..)` means the unconditional
        /// SMC pass could not produce a valid path and the chain fell back to
        /// a forward draw, which is an initialization failure.
        /// `UnconditionalFilter` means initialization succeeded and the chain
        /// was still refused, which is a different finding.
        init: InitSource,
    },

    /// A model parameter reached the rate evaluator already non-finite (NaN
    /// or ±Inf). The parameters are checked before any rate is evaluated, so
    /// the error names the parameter: a NaN carried through
    /// `beta * S * I / N` would otherwise be reported as a
    /// [`SimError::NumericalCollapse`] that blames the rate expression. The
    /// fault is upstream, in a NUTS leapfrog step or a PMMH random-walk
    /// proposal that produced the value.
    ///
    /// Per-particle recoverable: an inference method rejects the proposal
    /// and continues. Forward simulation reports it to the user with the
    /// parameter's name.
    #[error("parameter `{name}` is non-finite (value: {value}) at t = {t}.\n\
             This is upstream of rate evaluation — a NUTS leapfrog step or PMMH proposal\n\
             produced a NaN/Inf parameter, which would then propagate into every rate\n\
             expression that references it. The error is in the proposal mechanism, not\n\
             in the rate expression. The chain rejects this proposal and continues; if\n\
             you see thousands of these warnings, NUTS step-size adaptation is unstable\n\
             on this model. Consider:\n  \
               - starting the chains from a stored fit's draws, `starts = {{ from_posterior = \"@handle\" }}`\n  \
               - increasing n_particles if PMMH; pinning some params if PGAS\n  \
               - investigating gradient stability via --check-grads (gh#78, not yet implemented)")]
    NonFiniteParameter {
        name: String,
        value: f64,
        t: f64,
    },

    /// A guarantee the simulator itself makes was broken. The one raised today:
    /// the transition stage left a compartment negative. Chain-binomial bounds
    /// each source's exits by its count (and refuses the transitions it cannot
    /// bound: several sources, or several units of one source), and
    /// Gillespie fires only feasible transitions, so no transition consumes
    /// more than its source holds. Reaching this is a camdl bug, never a
    /// property of the model or of a parameter value, so it is structural (the
    /// run stops) and never a per-particle −∞ weight.
    #[error("simulator invariant violated at t={t}: {what}. This is a bug in camdl, \
             not a problem with the model or its parameters — please report it")]
    SimulatorInvariant { what: String, t: f64 },

    /// A fixed-step RK4 step of the ODE backend drove a compartment
    /// below zero by more than float roundoff. Setting it back to zero would
    /// keep the flow already credited to the downstream compartments and so
    /// add people; on the gradient path it would also leave the forward
    /// sensitivity on its unclamped slope. `value` is the compartment after the
    /// step, `t` the start of the step and `dt` its length.
    ///
    /// Two causes: the step is too long for the fastest rate (a chain of `k`
    /// stages at rate `r` per stage overshoots once `dt * k * r > 1` while an
    /// upstream stage holds much more than a downstream one), or a rate does not
    /// fall to zero as its source compartment empties, so the exact solution
    /// itself goes negative.
    ///
    /// Not `is_structural`: whether a step overshoots depends on θ (a shorter
    /// dwell time is a faster rate), so a fit rejects the θ as −∞ rather than
    /// aborting. Not per-particle recoverable: the ODE path has no particles.
    #[error("ODE step drove compartment '{compartment}' to {value:.6e} on the step of \
             dt = {dt} starting at t = {t}. Setting it to zero would add people, so the \
             step is refused. The step is too coarse for the fastest rate in the model: \
             rerun with a smaller dt, or a smaller `burnin_dt` if the step lies in a \
             fit's coarse warm-up (for a `via erlang(stages = k, rate = r)` chain, \
             keep dt * k * r at or below 1). If a smaller dt does not help, a rate in \
             the model does not fall to zero as its source compartment empties.")]
    OdeStepNegative { compartment: String, value: f64, t: f64, dt: f64 },

    /// A candidate parameter vector produced an invalid environmental noise
    /// intensity or variance-allocation matrix (negative or non-finite
    /// intensity, fraction outside `[0, 1]`, or output row sum outside
    /// `1 ± FRACTION_ROW_SUM_TOL`).
    ///
    /// Deterministic in `θ`: forward simulation and fixed-`θ` particle
    /// filtering fail immediately before propagation; PMMH rejects the
    /// candidate `θ` (`!is_structural()`); IF2 marks only the particle with
    /// the invalid perturbed `θ` dead (`is_per_particle_recoverable()`).
    #[error("invalid environmental noise allocation for process '{process}': {reason}")]
    InvalidNoiseAllocation {
        process: String,
        reason: NoiseAllocationError,
    },

    /// Positive finite gamma-noise parameters `(fraction, intensity, dt)` fall
    /// outside the numerically representable `f64` shape regime (true shape
    /// `fraction * dt / intensity` underflows to `0.0` below the smallest
    /// positive subnormal, where variance diverges to infinity and the
    /// distribution cannot be sampled in `f64`).
    ///
    /// Deterministic in `(θ, dt)` — never silently replaced by `1.0`. Not
    /// structural (rejects candidate `θ` in PMMH) and per-particle recoverable
    /// in IF2 where each particle carries its own perturbed `θ`.
    #[error("unsupported numerical regime for gamma white noise: shape \
             (fraction={fraction} * dt={dt} / intensity={intensity}) underflows \
             to 0 in f64 (infinite-variance limit cannot be sampled)")]
    GammaRegimeUnsupported {
        fraction: f64,
        intensity: f64,
        dt: f64,
    },

    /// A stochastic gamma draw (or accumulation of random component draws)
    /// overflowed `f64` to a non-finite value at finite valid `(shape, scale)`.
    ///
    /// Like `NegativeCount { cause: InitialStateDrawn }`, this is a random
    /// draw failure, NOT a deterministic property of `θ`: killing only the
    /// particle whose draw overflowed would truncate the upper tail of the
    /// gamma distribution and bias the particle likelihood estimator and PMMH.
    /// It is therefore `is_structural() == true` and
    /// `is_per_particle_recoverable() == false` so the run stops explicitly.
    #[error("stochastic gamma noise draw overflowed f64 at shape={shape:.6e}, scale={scale:.6e}")]
    GammaDrawOverflow {
        shape: f64,
        scale: f64,
    },
}

/// Specific constraint violated by a candidate parameter evaluation of an
/// environmental noise process ([`SimError::InvalidNoiseAllocation`]).
#[derive(Debug, Clone, PartialEq)]
pub enum NoiseAllocationError {
    NonFiniteIntensity { value: f64 },
    NegativeIntensity { value: f64 },
    NonFiniteFraction { component: String, value: f64 },
    FractionOutOfRange { component: String, value: f64 },
    RowSumMismatch { output: String, sum: f64 },
}

impl std::fmt::Display for NoiseAllocationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NoiseAllocationError::NonFiniteIntensity { value } => {
                write!(f, "intensity is non-finite ({value})")
            }
            NoiseAllocationError::NegativeIntensity { value } => {
                write!(f, "intensity is negative ({value}); must be >= 0")
            }
            NoiseAllocationError::NonFiniteFraction { component, value } => {
                write!(f, "component '{component}' has non-finite fraction ({value})")
            }
            NoiseAllocationError::FractionOutOfRange { component, value } => {
                write!(f, "component '{component}' fraction {value} is outside [0, 1]")
            }
            NoiseAllocationError::RowSumMismatch { output, sum } => {
                write!(f, "output '{output}' variance fractions sum to {sum} (expected 1.0)")
            }
        }
    }
}

/// Which operation in a rate expression had no defined value
/// ([`SimError::NumericalCollapse`]). A division by zero is often an empty
/// population; a non-finite power is often a negative base raised to a
/// fractional exponent, which is a mistake in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollapseKind {
    DivByZero,
    PowNanInf,
    UnOpNan,
    SqrtNegative,
    /// `log(x)` for `x ≤ 0`, which has no real result. An error like
    /// `SqrtNegative`, so that `log` does not evaluate to `−inf` while
    /// `sqrt` fails.
    LogNonPositive,
    ModByZero,
    /// A rate that is not finite although no operation in it is degenerate:
    /// an overflow (`exp` of a large argument), or arithmetic on infinities
    /// (`inf - inf`). The rate guard reports it; it names no operation.
    NonFiniteRate,
}

/// Why a compartment count is below zero ([`SimError::NegativeCount`]).
/// `InitialState` depends on θ alone, so under inference it rejects that θ.
/// Every other cause is a modelling or configuration error and stops the
/// run whoever the caller is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NegativeCountCause {
    /// A compartment was already negative when a chain-binomial step began, or
    /// in the state Gillespie starts from, and its `init {}` entry is a
    /// function of the parameters alone (`S = N - I0` with `I0 > N`), or it
    /// came from an injected start state. Every stage's output is scanned, so
    /// the source is the starting state. Every particle starts at the same
    /// value, so the inference layer kills them all and the filter reports
    /// the θ as degenerate: a negative start restricts θ's domain, like a bound.
    InitialState,
    /// As [`Self::InitialState`], but the compartment's initial value depends
    /// on a random initial law: it reads a drawn entry (`S = N - I` after
    /// `I ~ poisson(...)` draws above `N`). Some particles start negative and
    /// others do not, and killing only those would condition the posterior on
    /// "the draw was feasible", which the model never declared. Structural:
    /// the run stops. Raised where the initial state is drawn
    /// (`CompiledModel::initial_state_draw`), before any rate reads the
    /// negative count, and labelled the same way by the per-step scan
    /// ([`crate::compiled_model::CompiledModel::negative_initial_state_cause`]).
    InitialStateDrawn,
    /// An `add()` action resolved to a negative amount — caught eagerly
    /// at the action site (you cannot add a negative number of
    /// individuals). Config bug; propagates regardless of caller.
    InterventionAddNegative,
    /// A plain `transfer(count = …)` resolved to a negative count — caught
    /// eagerly at the action site, since a transfer moves a number of
    /// individuals out of its source and a negative one would move people
    /// backwards. Config bug; propagates regardless of caller.
    InterventionTransferNegative,
    /// A compartment was left negative *after* the INTERVENE/BALANCE
    /// stage — e.g. a `set()` to a value below zero, or a transfer that
    /// overdrew — caught by the centralized post-INTERVENE scan. The
    /// balance target is exempt (its negativity is a separate, warned
    /// signal). Config bug; propagates regardless of caller.
    InterventionNegative,
}

/// The `Display` text of [`SimError::NegativeCount`]. The two initial-state
/// causes explain themselves and name the fix; an intervention cause keeps the
/// one-line form.
fn negative_count_message(
    compartment: &str,
    value: i64,
    t: f64,
    cause: NegativeCountCause,
) -> String {
    match cause {
        NegativeCountCause::InitialState => format!(
            "compartment '{compartment}' starts at {value} (cause: InitialState, detected at \
             t={t}): its `init {{}}` entry is a function of the parameters alone and is \
             negative at these parameters. Under inference every particle starts at this \
             value, so these parameters are rejected (log-likelihood -inf) and the fit \
             continues. To keep them out of reach, bound the parameters or set priors so the \
             init stays non-negative (e.g. `I0 <= N`)"
        ),
        NegativeCountCause::InitialStateDrawn => format!(
            "compartment '{compartment}' starts at {value} (cause: InitialStateDrawn, detected \
             at t={t}): its `init {{}}` entry depends on a random initial law (an entry \
             written with `~`), and that law's draw produced a negative count, which the \
             model does not define. Discarding only the particles whose draw went negative \
             would silently condition the fit on the draw being feasible, so the run stops. \
             Fix: constrain the init expression or the law so it cannot go negative, e.g. \
             draw from a `binomial(n = N0, ...)` law, which never exceeds N0, instead of \
             subtracting a `poisson` draw from N0"
        ),
        NegativeCountCause::InterventionTransferNegative => format!(
            "`transfer(count = …)` out of '{compartment}' resolved to a negative count \
             ({value}) at t={t} (cause: InterventionTransferNegative): a transfer moves a \
             number of individuals, which cannot be negative — write the transfer in the \
             other direction"
        ),
        NegativeCountCause::InterventionAddNegative | NegativeCountCause::InterventionNegative => {
            format!("compartment '{compartment}' would go to {value} (cause: {cause:?}) at t={t}")
        }
    }
}

/// Why the particle filter stopped at an observation-window boundary. The
/// window index is carried by the error the kind is reported in
/// (`inference::degeneracy::pf_bail_error`).
#[derive(Debug, Clone, PartialEq)]
pub enum PFDegenerateKind {
    /// ESS has been at or below the floor for K consecutive obs
    /// windows. `last_ess` carries the K-window history (most
    /// recent last) so the diagnostic message can show the trend.
    EssCollapsed { last_ess: Vec<f64> },
    /// Propagating the next observation window would exceed the cumulative
    /// particle-substep budget. Reported as [`SimError::PFIterationBudget`],
    /// a resource limit, and never inside [`SimError::PFDegenerate`].
    IterationBudgetExceeded {
        attempted_substeps: u64,
        budget_substeps: u64,
    },
    /// Every particle hit a per-particle-recoverable error and is marked
    /// dead, so resampling would normalize by a total weight of zero.
    AllParticlesDead,
}

/// Where a PGAS chain's initial reference trajectory `X₀` came from.
///
/// Carried on the chain-start refusal so "we could not build a starting latent
/// path" is never read as "this `θ₀` is impossible". Produced by
/// `inference::pgas_init`.
#[derive(Debug, Clone, PartialEq)]
pub enum InitSource {
    /// An unconditional SMC pass at `θ₀` returned a lineage whose complete-data
    /// density is finite. The intended path: the filter reweights against the
    /// data at every observation, so `X₀` already explains them as well as `N`
    /// draws at `θ₀` can.
    UnconditionalFilter,
    /// The unconditional pass did not yield a usable path, so `X₀` is the
    /// forward `simulate_reference` draw, which does not condition on the
    /// data.
    ForwardDraw(InitFallback),
}

impl InitSource {
    /// The fallback reason, when the unconditional pass did not produce `X₀`.
    pub fn fallback(&self) -> Option<&InitFallback> {
        match self {
            InitSource::UnconditionalFilter => None,
            InitSource::ForwardDraw(r) => Some(r),
        }
    }
}

impl std::fmt::Display for InitSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InitSource::UnconditionalFilter => {
                write!(f, "X0 from the unconditional SMC pass")
            }
            InitSource::ForwardDraw(r) => write!(
                f,
                "X0 from the forward draw — the unconditional pass could not \
                 produce a valid path ({r})"
            ),
        }
    }
}

/// Why the unconditional initialization pass did not produce `X₀`.
///
/// Every variant is a fact about that pass over that swarm. **None of them
/// asserts `p(y | θ) = 0`**: a finite swarm losing support does not prove
/// that the data are impossible at θ.
///
/// The derived `PartialEq` is not reflexive over the `f64::NAN` a projection
/// or a density component can carry (`NonFiniteDensity`'s terms,
/// `StreamAttempt::projected_max`), so two equal-looking fallbacks holding a
/// NaN compare unequal.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub enum InitFallback {
    /// At observation index `obs_index` (substep `substep`) every particle
    /// scored `−∞`, so no lineage carries non-zero weight past that point.
    ///
    /// `attempts` says what the swarm managed there, one record per declared
    /// stream, keyed by stream name and observation time. `obs_index` is a
    /// position on the union of the streams' observation times, which
    /// unbinding a stream renumbers, so a modeller reads `attempts`.
    SwarmCollapsed {
        obs_index: usize,
        substep: usize,
        attempts: Vec<crate::inference::obs_attempt::StreamAttempt>,
    },
    /// Every particle hit a recoverable per-particle error (a chain-binomial
    /// overshoot, a numerical collapse) by substep `substep`.
    AllParticlesDied { substep: usize },
    /// A lineage was traced, but its complete-data log-density is not finite.
    /// The component breakdown says which term.
    NonFiniteDensity {
        transition: f64,
        observation: f64,
        initial_state: f64,
    },
}

impl InitFallback {
    /// What the swarm managed at the observation that lost support, one record
    /// per declared stream. Empty for a fallback that is not a swarm collapse —
    /// no observation was scored, so there is nothing to report.
    pub fn attempts(&self) -> &[crate::inference::obs_attempt::StreamAttempt] {
        match self {
            InitFallback::SwarmCollapsed { attempts, .. } => attempts,
            InitFallback::AllParticlesDied { .. } | InitFallback::NonFiniteDensity { .. } => &[],
        }
    }
}

impl std::fmt::Display for InitFallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // The sentence is rendered from `attempts`, so the line a modeller
            // reads first cannot disagree with the fields a tool parses.
            // `write_attempts` names the streams that scored `-inf` first,
            // because they are what refused, and still lists the others, so
            // that a stream not scheduled at this observation is shown as
            // such and does not have to be inferred from its absence.
            InitFallback::SwarmCollapsed { obs_index, substep, attempts } => {
                write!(
                    f,
                    "every live particle scored -inf at observation {obs_index} \
                     (substep {substep})"
                )?;
                crate::inference::obs_attempt::write_attempts(f, attempts)
            }
            InitFallback::AllParticlesDied { substep } => {
                write!(f, "every particle died by substep {substep}")
            }
            InitFallback::NonFiniteDensity { transition, observation, initial_state } => write!(
                f,
                "the traced path has non-finite complete-data density \
                 (transition {transition}, observation {observation}, \
                 initial_state {initial_state})"
            ),
        }
    }
}

impl SimError {
    /// Whether a particle filter may absorb this error for the one particle
    /// that raised it. If so the filter marks the particle dead, gives it
    /// log-weight −∞ at the next observation so that resampling removes it,
    /// and continues the call (`inference::degeneracy::DeathMask`). Any
    /// other error ends the filter call, and [`Self::is_structural`] says
    /// what the caller of the filter then does.
    ///
    /// Absorbing the failure is a policy, and it is not neutral. Giving a
    /// failed particle weight zero treats a state at which the model's rates
    /// could not be evaluated as a state the data rule out, so the filter
    /// estimates a likelihood in which such states carry no mass. Whether
    /// that equals the likelihood of the model as written depends on why the
    /// evaluation failed, and nothing here establishes that the estimate
    /// remains unbiased. The alternative is to fail the whole call on any one
    /// particle's failure, which has the caller reject the proposal outright
    /// and so penalizes regions near a boundary, where an occasional
    /// particle failure is expected.
    ///
    /// Admitted: a collapsed rate expression (`NumericalCollapse`), a
    /// non-finite parameter (`NonFiniteParameter`), a table lookup out of
    /// range (`TableLookup`), and a start that is negative as a function of
    /// θ alone (`NegativeCount` with cause `InitialState`). These arise when
    /// a particle or a proposal reaches an extreme region of state or
    /// parameter space.
    ///
    /// Excluded on purpose: `NegativeCount` with cause `InitialStateDrawn`,
    /// a negative start drawn from a random initial law. Killing only the
    /// particles whose draw went negative would condition the fit on the
    /// draw being feasible, which replaces the initial-state distribution
    /// the model declares with a truncated one, so the run stops. Also
    /// excluded are the effect causes of `NegativeCount`, which are errors
    /// in the model's configuration.
    ///
    /// A `TableLookup` raised for a running particle has an index that
    /// depends on the state or the parameters, which a proposal can move out
    /// of range for one particle. A constant index out of range and a lookup
    /// with other than one index are refused by `ir::validate` when the
    /// model is loaded.
    pub fn is_per_particle_recoverable(&self) -> bool {
        matches!(
            self,
            SimError::NumericalCollapse { .. }
            | SimError::NegativeCount { cause: NegativeCountCause::InitialState, .. }
            | SimError::NonFiniteParameter { .. }
            | SimError::TableLookup(..)
            | SimError::InvalidNoiseAllocation { .. }
            | SimError::GammaRegimeUnsupported { .. }
        )
    }

    /// What a caller that evaluates a likelihood at one parameter vector θ
    /// must do with this error. `true`: stop and report it. `false`: the
    /// caller may treat the evaluation as failed, score it −∞, and let the
    /// Metropolis–Hastings step reject θ.
    ///
    /// The −∞ is a handling convention. It records that the evaluation
    /// failed at this θ, and does not assert that the likelihood there is
    /// zero: a degenerate particle filter, for one, is a failed estimate.
    ///
    /// An error is classed `true` when continuing would produce a result
    /// from a run that is wrong or cannot mean what it appears to: an error
    /// in the model or its configuration, a broken simulator guarantee, a
    /// negative start drawn from a random initial law, or the compute
    /// budget. The class is defined by that consequence and not by where the
    /// error arises; some of these errors need not arise at every θ. Scored
    /// as −∞ they would be rejected one proposal at a time, and the fit
    /// would return a degenerate posterior with exit status 0.
    ///
    /// [`Self::is_per_particle_recoverable`] asks a different question,
    /// whether one filter call can absorb the error by killing a particle.
    /// `PFDegenerate` is false for both: the filter call fails, and the
    /// caller evaluating a *proposed* θ rejects it. At a chain's initial θ,
    /// `PFDegenerate` and `NonFiniteChainStart` become a `BadInit` skip, in
    /// the CLI's init guard and the PGAS driver respectively.
    ///
    /// The match has no wildcard arm, so a new variant does not compile
    /// until it is classified here. The reason for each group is beside its
    /// arms.
    pub fn is_structural(&self) -> bool {
        use NegativeCountCause::*;
        match self {
            // Model / configuration errors — fire regardless of θ.
            SimError::ConfigMismatch { .. }
            | SimError::UnknownCompartment(_)
            | SimError::UnknownParameter(_)
            | SimError::UnknownConstant(_)
            | SimError::UnknownTimeFunction(_)
            | SimError::UnknownTable(_)
            | SimError::Validation(_)
            // A simulator bug: no parameter value avoids it, and it must
            // never be absorbed as a rejected θ or a dead particle.
            | SimError::SimulatorInvariant { .. }
            // A stochastic gamma draw overflowing f64 is a random draw failure
            // (like InitialStateDrawn): zero-weighting or scoring -inf would
            // truncate the gamma tail and bias PF/PMMH.
            | SimError::GammaDrawOverflow { .. }
            // Deterministic compute-budget bail: trips identically for
            // every chain/iteration; meant to be fatal, not retried.
            | SimError::PFIterationBudget { .. } => true,

            // A config-bug intervention (adds / leaves a compartment
            // negative) is structural, as is a negative start drawn from a
            // random initial law (the model does not define it, and rejecting
            // only those particles would condition on the draw); a θ-only
            // negative initial state (`S = N - I0`) rejects that θ.
            SimError::NegativeCount { cause, .. } => match cause {
                InitialState => false,
                InitialStateDrawn
                | InterventionAddNegative
                | InterventionTransferNegative
                | InterventionNegative => true,
            },

            // Per-θ excursions, θ-dependent runtime conditions, and the
            // whole-call PF degeneracy bail — reject this θ as −∞.
            SimError::TableLookup(_)
            | SimError::NegativePropensity { .. }
            | SimError::NumericalCollapse { .. }
            | SimError::NonFiniteParameter { .. }
            | SimError::InvalidNoiseAllocation { .. }
            | SimError::GammaRegimeUnsupported { .. }
            // A coarse ODE step overshooting below zero depends on θ.
            | SimError::OdeStepNegative { .. }
            | SimError::PFDegenerate { .. }
            // A refused start concerns one chain's starting pair `(θ₀, X₀)`
            // and not the model, so the driver skips that chain.
            | SimError::NonFiniteChainStart { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// gh#110. PFDegenerate is a whole-call bail; it must NOT be
    /// folded into the per-particle dead-mask path. If it were, the
    /// outer loop would silently mark every particle dead on the
    /// first call and resampling would divide by zero on the next
    /// observation window. The discriminator is `is_per_particle_recoverable`.
    #[test]
    fn pf_degenerate_is_not_per_particle_recoverable() {
        let err = SimError::PFDegenerate {
            kind: PFDegenerateKind::AllParticlesDead,
            obs_window: 42,
            elapsed_s: 121.0,
        };
        assert!(
            !err.is_per_particle_recoverable(),
            "PFDegenerate is a whole-call bail; must not be \
             absorbed into the per-particle dead-mask"
        );
    }

    #[test]
    fn pf_degenerate_ess_collapsed_carries_history() {
        let err = SimError::PFDegenerate {
            kind: PFDegenerateKind::EssCollapsed {
                last_ess: vec![1.5, 1.2, 1.0],
            },
            obs_window: 10,
            elapsed_s: 3.2,
        };
        // Round-trip via the Display impl exercises the format!() string
        let s = format!("{}", err);
        assert!(s.contains("EssCollapsed"), "kind name should be in the message: {}", s);
        assert!(s.contains("obs_window 10"), "obs_window should be in the message: {}", s);
    }

    /// Per-particle-recoverable variants stay recoverable — guards
    /// against the inverse mistake (accidentally widening the
    /// discriminator in a way that would silently kill swarms).
    #[test]
    fn per_particle_recoverable_set_is_minimal() {
        // Recoverable
        assert!(SimError::NumericalCollapse {
            kind: CollapseKind::DivByZero,
            t: 1.0,
        }.is_per_particle_recoverable());
        assert!(SimError::NegativeCount {
            compartment: "S".into(),
            attempted_value: -1,
            t: 1.0,
            cause: NegativeCountCause::InitialState,
        }.is_per_particle_recoverable());
        // A negative left by the transition stage is a simulator bug: never
        // a dead particle.
        assert!(!SimError::SimulatorInvariant {
            what: "the transition stage left compartment 'S' at -1".into(),
            t: 1.0,
        }.is_per_particle_recoverable());
        // Not recoverable
        // A negative start drawn from a random initial law is a modelling
        // error: killing only those particles would condition on the draw.
        assert!(!SimError::NegativeCount {
            compartment: "S".into(),
            attempted_value: -1,
            t: 1.0,
            cause: NegativeCountCause::InitialStateDrawn,
        }.is_per_particle_recoverable());
        assert!(!SimError::NegativeCount {
            compartment: "S".into(),
            attempted_value: -1,
            t: 1.0,
            cause: NegativeCountCause::InterventionAddNegative,
        }.is_per_particle_recoverable());
        assert!(!SimError::NegativeCount {
            compartment: "S".into(),
            attempted_value: -1,
            t: 1.0,
            cause: NegativeCountCause::InterventionNegative,
        }.is_per_particle_recoverable());
        // gh#127 (#12): a runtime out-of-range table lookup (non-constant
        // index swept OOB by an inference proposal) is recoverable — kill the
        // offending particle, don't tear down the run.
        assert!(SimError::TableLookup(
            "table 'k': index 5 out of bounds [0, 2)".into()
        ).is_per_particle_recoverable());
        assert!(!SimError::PFDegenerate {
            kind: PFDegenerateKind::AllParticlesDead,
            obs_window: 0,
            elapsed_s: 0.0,
        }.is_per_particle_recoverable());
    }

    /// gh#82. The two discriminators must not drift apart: everything
    /// `is_per_particle_recoverable()` admits must also be NON-structural.
    ///
    /// PGAS's θ-proposal boundary (`pgas.rs::theta_proposal_score`) rejects on
    /// `!is_structural()`, so if a per-particle-recoverable variant were ever
    /// classified structural it would start tearing chains down again — the
    /// exact regression gh#82 fixed. The implication is one-directional: the
    /// converse does not hold (`NegativePropensity` and `PFDegenerate` are
    /// neither recoverable nor structural), which is why the
    /// θ-eval boundary uses the wider `is_structural()` test.
    #[test]
    fn recoverable_errors_are_never_structural() {
        let recoverable: Vec<SimError> = vec![
            SimError::NumericalCollapse { kind: CollapseKind::DivByZero, t: 1.0 },
            SimError::NumericalCollapse { kind: CollapseKind::PowNanInf, t: 1.0 },
            SimError::NumericalCollapse { kind: CollapseKind::UnOpNan, t: 1.0 },
            SimError::NumericalCollapse { kind: CollapseKind::SqrtNegative, t: 1.0 },
            SimError::NumericalCollapse { kind: CollapseKind::LogNonPositive, t: 1.0 },
            SimError::NumericalCollapse { kind: CollapseKind::ModByZero, t: 1.0 },
            SimError::NumericalCollapse { kind: CollapseKind::NonFiniteRate, t: 1.0 },
            SimError::NegativeCount {
                compartment: "S".into(), attempted_value: -1, t: 1.0,
                cause: NegativeCountCause::InitialState,
            },
            SimError::NonFiniteParameter { name: "tau".into(), value: f64::NEG_INFINITY, t: -101.0 },
            SimError::TableLookup("table 'k': index 5 out of bounds [0, 2)".into()),
        ];
        for err in recoverable {
            assert!(
                err.is_per_particle_recoverable(),
                "list must contain only recoverable variants; {err} is not one",
            );
            assert!(
                !err.is_structural(),
                "a per-particle-recoverable error must never be structural, or the \
                 PGAS θ-proposal boundary would tear the chain down on it (gh#82): {err}",
            );
        }
    }

    /// gh#224. The inference-eval discriminator must surface model/config
    /// errors as fatal while rejecting per-θ excursions and PF bails as
    /// −∞. The load-bearing case is `PFDegenerate`: it is NOT structural,
    /// so adaptive PMMH (whose wide warmup proposals routinely hit
    /// degenerate θ regions) rejects them rather than aborting the fit.
    #[test]
    fn structural_set_surfaces_config_errors_not_per_theta_excursions() {
        // Surface (model/config can't run):
        assert!(SimError::Validation("bad model".into()).is_structural());
        assert!(SimError::UnknownCompartment("ghost".into()).is_structural());
        assert!(SimError::UnknownParameter("ghost".into()).is_structural());
        assert!(SimError::ConfigMismatch { expected: "a", got: "b" }.is_structural());
        assert!(SimError::NegativeCount {
            compartment: "S".into(), attempted_value: -1, t: 1.0,
            cause: NegativeCountCause::InterventionAddNegative,
        }.is_structural());
        assert!(SimError::NegativeCount {
            compartment: "S".into(), attempted_value: -1, t: 1.0,
            cause: NegativeCountCause::InitialStateDrawn,
        }.is_structural());
        // A simulator bug stops the run; it is never a rejected θ.
        assert!(SimError::SimulatorInvariant { what: "x".into(), t: 1.0 }.is_structural());
        // Deterministic compute-budget bail is meant to be fatal (gh#147).
        assert!(SimError::PFIterationBudget {
            obs_window: 3, attempted_substeps: 10, budget_substeps: 5,
        }.is_structural());

        // Reject as −∞ (per-θ / PF-uninformative, NOT structural):
        assert!(!SimError::PFDegenerate {
            kind: PFDegenerateKind::EssCollapsed { last_ess: vec![1.0, 1.0, 1.0] },
            obs_window: 6, elapsed_s: 0.01,
        }.is_structural());
        assert!(!SimError::NumericalCollapse { kind: CollapseKind::DivByZero, t: 1.0 }.is_structural());
        assert!(!SimError::NonFiniteParameter { name: "beta".into(), value: f64::NAN, t: 1.0 }.is_structural());
        // gh#1263: a coarse ODE step overshooting below zero rejects the θ.
        let ode_negative = SimError::OdeStepNegative {
            compartment: "E_s4".into(), value: -1.0, t: 0.0, dt: 1.0,
        };
        assert!(!ode_negative.is_structural());
        assert!(!ode_negative.is_per_particle_recoverable());
        assert!(!SimError::NegativeCount {
            compartment: "S".into(), attempted_value: -1, t: 1.0,
            cause: NegativeCountCause::InitialState,
        }.is_structural());
    }

    /// gh#607. A PGAS chain start with zero posterior density must be
    /// classified like `PFDegenerate`: NOT structural (the fit's other chains
    /// are fine, so the driver skips this one and continues) and NOT
    /// per-particle recoverable (there is no particle to kill — the whole
    /// chain is refused, at the end of its first sweep).
    ///
    /// Classifying it structural would abort a multi-chain fit on one bad
    /// start, which is the failure the skip exists to prevent.
    #[test]
    fn non_finite_chain_start_is_a_skip_not_a_fatal() {
        let err = SimError::NonFiniteChainStart {
            log_posterior: f64::NEG_INFINITY,
            transition: -1234.5,
            observation: f64::NEG_INFINITY,
            ivp: 0.0,
            log_prior: -2.5,
            init: InitSource::UnconditionalFilter,
        };
        assert!(!err.is_structural(),
            "a bad chain START must not abort the whole fit: {err}");
        assert!(!err.is_per_particle_recoverable(),
            "the chain is refused whole; there is no particle to absorb it: {err}");
        // The components must survive into the message — the driver quotes
        // them in the BadInit reason, and `observation = -inf` vs
        // `transition = -inf` are different findings (bad start vs gh#80 bug).
        let s = format!("{err}");
        assert!(s.contains("observation -inf"), "message must name the components: {s}");
        assert!(s.contains("log prior -2.5"), "message must name the prior term: {s}");
    }

    /// gh#784. A refusal must say whether the chain's `X₀` came from the
    /// unconditional SMC pass or from the forward-draw fallback, because only
    /// the second is an INITIALIZATION failure. Reading the two as one number is
    /// how "we could not build a starting path" gets reported as "this θ is
    /// impossible" — the conflation gh#784 exists to remove.
    #[test]
    fn chain_start_refusal_names_where_x0_came_from() {
        let recovered = SimError::NonFiniteChainStart {
            log_posterior: f64::NEG_INFINITY,
            transition: -10.0, observation: f64::NEG_INFINITY,
            ivp: 0.0, log_prior: -1.0,
            init: InitSource::UnconditionalFilter,
        };
        let s = format!("{recovered}");
        assert!(s.contains("X0 from the unconditional SMC pass"),
            "a refusal after a SUCCESSFUL initialization must say so: {s}");

        let failed = SimError::NonFiniteChainStart {
            log_posterior: f64::NEG_INFINITY,
            transition: -10.0, observation: f64::NEG_INFINITY,
            ivp: 0.0, log_prior: -1.0,
            init: InitSource::ForwardDraw(InitFallback::SwarmCollapsed {
                obs_index: 38, substep: 275,
                attempts: vec![crate::inference::obs_attempt::StreamAttempt {
                    stream: "confirmed_kivu".into(),
                    time: 96.0,
                    date: Some("2019-04-12".into()),
                    cell: crate::inference::obs_attempt::ObsCellState::Scored { y_obs: 18.0 },
                    projected_max: Some(0.3),
                    projected_median: Some(0.1),
                    n_projected_zero: 4,
                    n_projected_nan: 0,
                    n_neg_inf: 196,
                    neg_inf_causes: vec![(
                        crate::inference::obs_attempt::NegInfCause::ArgumentNaN {
                            arg: "alpha".into(),
                        },
                        196,
                    )],
                    n_live: 196,
                    n_dead: 4,
                    n_particles: 200,
                }],
            }),
        };
        let s = format!("{failed}");
        assert!(s.contains("the unconditional pass could not produce a valid path"),
            "a refusal after a FAILED initialization must say so: {s}");
        assert!(s.contains("observation 38"),
            "the fallback reason must name where the swarm lost support: {s}");
        // The measurement, not only its queue position: the index renumbers
        // when the bound stream set changes, so it cannot be compared across
        // ablations. The prose is rendered from `attempts`, so this also pins
        // that the fields and the sentence cannot drift apart.
        assert!(s.contains("confirmed_kivu"),
            "the refusal must name the STREAM that refused: {s}");
        assert!(s.contains("2019-04-12"),
            "the refusal must name the observation's DATE: {s}");
        assert!(s.contains("alpha"),
            "the refusal must say WHICH -inf guard fired, not only that one did: {s}");
        assert!(s.contains("4 of 200 particles already dead"),
            "dead particles never reached the observation model and must be \
             counted separately: {s}");
        // And it must never be phrased as a claim about theta (gh#784: only
        // STRUCTURALLY_INFEASIBLE may say that, and nothing produces it yet).
        assert!(!s.contains("infeasible"),
            "an initialization failure must not assert infeasibility: {s}");
    }

    /// gh#784. `fallback()` is the discriminator the driver counts on, so the
    /// two variants must not answer it the same way.
    #[test]
    fn init_source_fallback_discriminates() {
        assert!(InitSource::UnconditionalFilter.fallback().is_none());
        let f = InitFallback::AllParticlesDied { substep: 7 };
        assert_eq!(InitSource::ForwardDraw(f.clone()).fallback(), Some(&f));
    }

    /// Proposal 2026-12-02 (Caution 1): distinguish deterministic invalid noise
    /// arguments / unsupported regimes from stochastic draw overflow. Killing
    /// only a particle whose random draw overflowed would truncate the gamma
    /// tail and bias PF/PMMH, so `GammaDrawOverflow` is structural and not
    /// per-particle recoverable.
    #[test]
    fn gamma_error_classifications_separate_deterministic_from_stochastic() {
        let invalid_alloc = SimError::InvalidNoiseAllocation {
            process: "env".into(),
            reason: NoiseAllocationError::RowSumMismatch { output: "env_pre".into(), sum: 1.2 },
        };
        assert!(!invalid_alloc.is_structural());
        assert!(invalid_alloc.is_per_particle_recoverable());

        let unsupported = SimError::GammaRegimeUnsupported {
            fraction: 1e-300,
            intensity: 1e100,
            dt: 1e-100,
        };
        assert!(!unsupported.is_structural());
        assert!(unsupported.is_per_particle_recoverable());

        let overflow = SimError::GammaDrawOverflow { shape: 1e-10, scale: 1e305 };
        assert!(overflow.is_structural());
        assert!(!overflow.is_per_particle_recoverable());
    }
}
