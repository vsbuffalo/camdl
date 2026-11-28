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

    #[error("division by zero in expression at t={0}")]
    DivisionByZero(f64),

    #[error("negative propensity {value} for transition '{transition}' at t={t}")]
    NegativePropensity { transition: String, value: f64, t: f64 },

    #[error("op '{op}' requires {expected} args but got {got}")]
    WrongArgCount { op: String, expected: usize, got: usize },

    #[error("unknown op '{0}'")]
    UnknownOp(String),

    #[error("model validation error: {0}")]
    Validation(String),

    #[error("absorbing state: total propensity is zero at t={0}")]
    AbsorbingState(f64),

    /// gh#audit-C6 / S1. Expression evaluation hit a numerically
    /// degenerate path. Previously `eval_expr` silently returned 0.0
    /// (wrapped in Ok(_)), masking malformed rate expressions: a small
    /// patch that empties at runtime would produce silent zero
    /// force-of-infection rather than an error. The CLI surfaces this
    /// via `--allow-degenerate-rates` if the user has a defensible
    /// reason (e.g. force-of-infection legitimately undefined when
    /// N=0); default is hard error.
    #[error("numerical collapse ({kind:?}) in rate expression at t={t}")]
    NumericalCollapse { kind: CollapseKind, t: f64 },

    /// gh#audit-C5. A compartment count is below zero, for a reason in the
    /// model or its configuration: an initial state that evaluates negative
    /// at these parameters (`InitialState`) or that a random initial law made
    /// negative (`InitialStateDrawn`), or an effect that adds a negative amount or
    /// leaves a compartment negative (`InterventionAddNegative`,
    /// `InterventionNegative`); see [`NegativeCountCause`]. A *transition*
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

    /// gh#110. Particle filter degeneracy: the filter cannot return a
    /// finite log-likelihood in bounded time at the supplied parameters.
    /// Three triggers, all detected at observation-window boundaries:
    ///
    /// - `EssCollapsed`: effective sample size has been at or below
    ///   `ESS_FLOOR` (= 2.0) for `ESS_COLLAPSE_WINDOWS` (= 3)
    ///   consecutive observation windows. Sustained collapse — not a
    ///   single-window dip during epidemic peaks.
    /// - `AllParticlesDead`: every particle hit a per-particle-recoverable
    ///   error (NumericalCollapse / NegativeCount{InitialState}) —
    ///   the limit case of ESS collapse, but cheap to detect and
    ///   diagnostically distinct.
    ///
    /// Not per-particle-recoverable — this is a whole-call bail. It is
    /// also not `is_structural` (gh#224): at a *proposed* θ a degenerate
    /// filter means "this θ is uninformative," so the PMMH / PF eval
    /// closures report −∞ and the MH step rejects the proposal cleanly.
    /// Init-eval callers detect the bail explicitly to surface a
    /// `BadInit` diagnostic and skip the chain.
    #[error("particle filter degeneracy ({kind:?}) at obs_window {obs_window}, elapsed {elapsed_s:.2}s")]
    PFDegenerate {
        kind: PFDegenerateKind,
        obs_window: usize,
        elapsed_s: f64,
    },

    /// gh#147 (M3.1). The particle filter's *deterministic* compute budget
    /// was exceeded: propagating an observation window would push the
    /// cumulative particle-substep count past the fixed engine budget
    /// `ITER_BUDGET`. This is the content-addressing-safe replacement for
    /// the wall-clock watchdog's compute-blowup role — the bound is a
    /// closed-form scalar (`n_particles · ceil((obs_time − t)/dt)` summed
    /// over windows), so it fires identically regardless of machine speed
    /// or thread count and never makes a fit's log-likelihood depend on
    /// wall-clock.
    ///
    /// This is a *configuration*-level limit: the per-window cost depends only on
    /// `n_particles`, `dt`, and the observation schedule — none of which
    /// vary across chains or iterations of a fit — so if it trips, it trips
    /// identically for every chain. It therefore propagates as a fatal
    /// error (no skip-and-continue): the remedy is a larger `dt`, a shorter
    /// horizon, or fewer particles, not retrying another chain.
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

    /// gh#607. A PGAS chain's START has zero posterior density and did not
    /// recover: the complete-data log-posterior at `(θ₀, X₀)` —
    /// `log p(y, X₀ | θ₀) + log p(θ₀)` — is non-finite, and is STILL non-finite
    /// after the sampler's first complete Gibbs sweep.
    ///
    /// The two-part test is load-bearing. A `−∞` at `(θ₀, X₀)` is usually the
    /// observation term, which is a property of the PAIR: `X₀` is one
    /// stochastic reference draw, and the `X|θ,y` move routinely replaces it
    /// with a trajectory that explains the data at the same `θ₀` (measured on
    /// three of this repository's own PGAS fixtures, all of which start a chain
    /// at `−∞` and are finite by the first recorded sweep). Refusing on the
    /// initial value alone would kill those chains.
    ///
    /// Once a full sweep has failed, though, the chain is frozen: the `θ|X`
    /// step scores each proposal against the current `X`, so with both at `−∞`
    /// the MH ratio is NaN and rejects, and NUTS is worse — `log p = −∞` gives
    /// `h0 = +∞`, so `(h_new − h0).abs() > delta_max` flags every doubling
    /// divergent and the tree stops at depth 0. Every later sweep is an
    /// independent retry of the same failed `X`-move at the same `θ₀`. Measured
    /// on the 40 000-sweep, 8-chain production fit that motivated this: 40 000
    /// consecutive failures — acceptance 0.000 and `n_divergent` 1.000 on every
    /// sweep, ONE distinct parameter vector across 7 600 retained draws, an
    /// eighth of a 2 h 29 m run pooled into the posterior and R̂.
    ///
    /// Not `is_structural`: like `PFDegenerate` this is a property of the
    /// chain's START, not of the model — sibling chains of the same fit run
    /// normally. The driver (`cli/src/fit/pgas.rs`) turns it into a `BadInit`
    /// diagnostic and skips the chain, erroring only when EVERY chain is
    /// refused.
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
        /// bug, not a bad start (gh#80).
        transition: f64,
        /// Observation term `log p(y | X₀)`. The common cause: the reference
        /// trajectory predicts zero where the data is positive.
        observation: f64,
        /// Initial-state (IVP) Binomial term.
        ivp: f64,
        /// `Σ log p(θ₀)` over the estimated parameters. Non-finite here means
        /// the start is outside its own prior's support.
        log_prior: f64,
        /// gh#784. How `X₀` was obtained. `ForwardDraw(..)` means the
        /// unconditional SMC pass could not produce a valid path and the chain
        /// fell back to a forward draw — an INITIALIZATION failure, and the
        /// count that decides whether gh#784's step 3b is needed.
        /// `UnconditionalFilter` means initialization succeeded and the chain
        /// was still refused, which is a different finding.
        init: InitSource,
    },

    /// gh#81 Phase 2. A model parameter reached the rate evaluator
    /// already non-finite (NaN / ±Inf). The rate expression itself is
    /// innocent — propagating NaN through `beta * S * I / N` produces
    /// NaN downstream, which the legacy NaN-propagation guard at
    /// `eval_propensities` then surfaced as a generic
    /// `NumericalCollapse { kind: DivByZero }`. That diagnostic blamed
    /// the rate expression and the simulation time, hiding the actual
    /// upstream fault: a NUTS leapfrog step or PMMH random-walk proposal
    /// produced a non-finite parameter (typically from step-size
    /// adaptation going pathological, or a transform-vs-bounds violation
    /// at the edge of f64 range).
    ///
    /// Classified as per-particle recoverable: inference proposal
    /// mechanisms must reject the offending proposal and continue,
    /// not tear down the chain. Forward-sim CLI propagates as a
    /// user-facing error with the parameter name.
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
    /// bound: several sources, gh#121, or several units of one source), and
    /// Gillespie fires only feasible transitions, so no transition consumes
    /// more than its source holds. Reaching this is a camdl bug, never a
    /// property of the model or of a parameter value, so it is structural (the
    /// run stops) and never a per-particle −∞ weight.
    #[error("simulator invariant violated at t={t}: {what}. This is a bug in camdl, \
             not a problem with the model or its parameters — please report it")]
    SimulatorInvariant { what: String, t: f64 },

    /// gh#1263. A fixed-step RK4 step of the ODE backend drove a compartment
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
}

/// gh#audit-C6 / S1. Specific numerical-degeneracy mode that
/// produced a NumericalCollapse. Lets the caller distinguish
/// "div by zero" (often a population-zero edge case) from
/// "Pow NaN" (often a domain bug — negative base to fractional
/// power) for actionable error messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollapseKind {
    DivByZero,
    PowNanInf,
    UnOpNan,
    SqrtNegative,
    /// `log(x)` for `x ≤ 0` — a domain error (no real result), the log
    /// analogue of `SqrtNegative`. Routed through the same typed collapse
    /// so `log` is not silently `−inf` while `sqrt` errors.
    LogNonPositive,
    ModByZero,
    /// A rate that is not finite although no operation in it is degenerate:
    /// an overflow (`exp` of a large argument), or arithmetic on infinities
    /// (`inf - inf`). The rate guard reports it; it names no operation.
    NonFiniteRate,
}

/// gh#audit-C5. Cause discriminator for NegativeCount.
/// `InitialState` depends on θ alone, and the inference layer kills the
/// offending particle — every particle, since they all start the same — which
/// rejects θ. `InitialStateDrawn`, `InterventionAddNegative`,
/// `InterventionTransferNegative` and `InterventionNegative` are modelling or configuration errors and propagate
/// regardless of caller.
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

/// gh#110. Specific degeneracy mode that triggered the bail.
/// Each variant carries the data needed for downstream diagnostics:
/// the K-window ESS history for `EssCollapsed`, nothing extra for
/// the wall-clock and all-dead cases (the elapsed time and obs
/// window live on the outer `SimError::PFDegenerate`).
#[derive(Debug, Clone, PartialEq)]
pub enum PFDegenerateKind {
    /// ESS has been at or below the floor for K consecutive obs
    /// windows. `last_ess` carries the K-window history (most
    /// recent last) so the diagnostic message can show the trend.
    EssCollapsed { last_ess: Vec<f64> },
    /// gh#147 (M3.1). The deterministic cumulative-substep budget would
    /// be exceeded by propagating the next observation window. Carries
    /// the projected cumulative substep count and the budget so the
    /// diagnostic can report both. Maps to `SimError::PFIterationBudget`
    /// (a resource limit), not a statistical pathology.
    IterationBudgetExceeded {
        attempted_substeps: u64,
        budget_substeps: u64,
    },
    /// Every particle hit a per-particle-recoverable error and is
    /// marked dead. Resampling on the next step would have zero
    /// weight everywhere; bail before the divide-by-zero.
    AllParticlesDead,
}

/// gh#784. Where a PGAS chain's initial reference trajectory `X₀` came from.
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
    /// forward `simulate_reference` draw — the pre-gh#784 behaviour, kept as the
    /// fallback so no chain is worse off than before.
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

/// gh#784. Why the unconditional initialization pass did not produce `X₀`.
///
/// Every variant is a fact about that pass over that swarm. **None of them
/// asserts `p(y | θ) = 0`** — gh#784's `STRUCTURALLY_INFEASIBLE` status is
/// reserved for support logic that can prove infeasibility, which this is not.
/// `PartialEq` is derived and is NOT reflexive over the `f64::NAN` a projection
/// or a density component can carry (`NonFiniteDensity`'s terms,
/// `StreamAttempt::projected_max`). Nothing compares a whole `InitFallback` —
/// every use is a `matches!` or a destructure — so the derive is kept for
/// `InitSource`'s sake with the caveat stated here rather than dropped.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub enum InitFallback {
    /// At observation index `obs_index` (substep `substep`) every particle
    /// scored `−∞`, so no lineage carries non-zero weight past that point.
    ///
    /// `attempts` says WHAT the swarm managed there, one record per declared
    /// stream, keyed by stream name and observation time rather than by the
    /// union-axis position `obs_index` names. The index is not a stable
    /// identifier — unbinding a stream renumbers it — so it is kept for the
    /// runtime's own bookkeeping while `attempts` is what a modeller reads.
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
            // The prose is RENDERED FROM `attempts`, not written beside it, so
            // the line a modeller reads first and the fields a tool parses
            // cannot drift. Streams that scored `-inf` are named first because
            // they are what refused; the rest are listed so "this stream was
            // not even scheduled here" is visible rather than inferred.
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
    /// gh#audit-C5 / C6. True when the error represents a
    /// per-particle numerical degeneracy that the inference layer
    /// should catch and convert to a −Inf log-likelihood (killing the
    /// offending particle in resampling) rather than tearing down the
    /// whole filter run.
    ///
    /// Recoverable: NumericalCollapse (DivByZero, PowNanInf, UnOpNan,
    /// SqrtNegative, LogNonPositive, ModByZero, NonFiniteRate), NegativeCount with cause
    /// InitialState (θ-only; not InitialStateDrawn), NonFiniteParameter (gh#81 Phase 2 — a
    /// NUTS/PMMH proposal produced a NaN/Inf parameter), and TableLookup
    /// (gh#127 #12 — a state/parameter-dependent table index that went
    /// out of range at runtime) — these all arise from particles or
    /// proposals exploring extreme parameter regions and should
    /// reject-and-continue rather than die.
    ///
    /// On `TableLookup`: a runtime out-of-range lookup is reached only by a
    /// NON-constant (state/parameter-dependent) index — a constant OOB index is
    /// rejected statically by `validate` (gh#127). An inference proposal can
    /// sweep such an index out of range for one particle; per the issue, that
    /// "one bad particle should not panic the entire process," so it is a
    /// controlled per-particle failure, not a whole-run bail. The structural
    /// `TableLookup` (wrong arity) surfaces at `CompiledModel::new`, before any
    /// particle runs, so it never reaches this discriminator.
    ///
    /// Not recoverable: structural errors (UnknownCompartment,
    /// UnknownParameter, ConfigMismatch, …), AbsorbingState (model-
    /// level absorbing condition, not particle-specific),
    /// NegativeCount{InitialStateDrawn} (a random initial law drew a negative
    /// start — a modelling error, and killing only those particles would
    /// condition the fit on the draw), and
    /// NegativeCount{InterventionAddNegative} (config bug).
    pub fn is_per_particle_recoverable(&self) -> bool {
        matches!(
            self,
            SimError::NumericalCollapse { .. }
            | SimError::NegativeCount { cause: NegativeCountCause::InitialState, .. }
            | SimError::NonFiniteParameter { .. }
            | SimError::TableLookup(..)
        )
    }

    /// gh#224. Inference-eval discriminator: does this error mean the
    /// **model or its configuration cannot run** (→ surface as a hard
    /// failure), as opposed to a per-θ excursion or a degenerate /
    /// over-budget particle filter (→ the likelihood evaluator reports
    /// −∞ and the MH step rejects that θ)?
    ///
    /// The PMMH / PF parameter-eval closures use this to separate a
    /// legitimate "θ ruled out" (−∞, seen routinely and rejected) from a
    /// structural failure that must NOT be mistaken for one — otherwise a
    /// model that cannot run returns a degenerate posterior with a
    /// successful (exit-0) status. This is a *different* question from
    /// `is_per_particle_recoverable` (which asks whether the per-particle
    /// dead-mask can absorb the error inside one filter call): a
    /// `PFDegenerate` bail is `false` for both — not dead-mask-absorbable,
    /// but also not structural — because at a *proposed* θ it means "this
    /// filter run is uninformative," which the MH ratio rejects.
    ///
    /// The match is exhaustive on purpose: a new `SimError` variant must
    /// be classified here (it will not compile otherwise), so the
    /// surface-vs-reject decision can never be silently defaulted.
    ///
    /// `true` (surface): model/config errors that fire regardless of θ —
    /// every proposal would hit them, so the fit is meaningless — plus
    /// `PFIterationBudget`, the *deterministic* compute-budget bail that,
    /// per its own contract (gh#147 M3.1), trips identically for every
    /// chain and is meant to be fatal rather than retried.
    ///
    /// `false` (reject as −∞): per-particle excursions, θ-dependent
    /// runtime conditions (`DivisionByZero`, `NegativePropensity`,
    /// `AbsorbingState`), the whole-call PF bail (`PFDegenerate`), and the
    /// PGAS chain-start refusal (`NonFiniteChainStart`). Init-eval callers
    /// treat the last two specially — a `BadInit` skip — via the CLI init
    /// guard and the PGAS driver respectively.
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
            | SimError::UnknownOp(_)
            | SimError::WrongArgCount { .. }
            | SimError::Validation(_)
            // A simulator bug: no parameter value avoids it, and it must
            // never be absorbed as a rejected θ or a dead particle.
            | SimError::SimulatorInvariant { .. }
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
            | SimError::DivisionByZero(_)
            | SimError::NegativePropensity { .. }
            | SimError::AbsorbingState(_)
            | SimError::NumericalCollapse { .. }
            | SimError::NonFiniteParameter { .. }
            // A coarse ODE step overshooting below zero depends on θ (gh#1263).
            | SimError::OdeStepNegative { .. }
            | SimError::PFDegenerate { .. }
            // A start with zero posterior density is a property of THIS
            // chain's starting point, not of the model — the fit's other
            // chains are unaffected, so the driver skips this one rather
            // than aborting the run.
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
        assert!(!SimError::AbsorbingState(0.0).is_per_particle_recoverable());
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
    /// converse does not hold (`NegativePropensity`, `AbsorbingState` and
    /// `PFDegenerate` are neither recoverable nor structural), which is why the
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
        assert!(!SimError::AbsorbingState(0.0).is_structural());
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
}
