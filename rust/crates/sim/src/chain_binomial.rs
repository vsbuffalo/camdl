use crate::{
    compiled_model::CompiledModel,
    config::{ChainBinomialConfig, SimConfig},
    rng::StatefulRng,
    error::{NegativeCountCause, SimError},
    boundary_times::OutputTimes,
    lineage::{DemeId, TransitionId, TransitionObserver},
    ode_integrator::rk4_step,
    propensity::{eval_propensities, EvalCtx},
    resolved_expr::eval_resolved,
    schedule::{Cursor, Schedule, MIN_STEP_EPS},
    simulate::Simulate,
    state::{Flows, FlowVec, IntState, RealState, Snapshot, Trajectory},
};

pub struct ChainBinomialSim;

/// Injected mid-run state for a run that starts from a saved state. The resume
/// time is `cfg.t_start` (the caller sets it to T*); this carries the compartment
/// state to seed there.
pub struct StartState {
    pub int_s: IntState,
    pub real_s: RealState,
    /// `Some` → restore this RNG: the splice-invariant test feeds the head run's
    /// final RNG here, so the resumed tail is byte-identical to the continuous
    /// tail. `None` → seed fresh from `seed`: a contrast arm re-rolls its own
    /// forward noise from the fork, so its common random numbers with the
    /// continuous run end at the fork by design. The RNG-restore path is
    /// test-only.
    pub rng: Option<StatefulRng>,
    /// `Some` → restore per-transition fractional carries for `@ deterministic(...)`
    /// transitions (for byte-identical splice continuations). `None` → start from
    /// [`CompiledModel::initial_determ_carry`].
    pub determ_carry: Option<Vec<f64>>,
}

/// Resume controls for [`run_chain_binomial_with_observer`]. `Resume::default()`
/// is "no resume": a normal run from the model's initial state.
#[derive(Default)]
pub struct Resume<'a> {
    /// The injected fork state, or `None` for a normal run from `initial_state`.
    pub start: Option<&'a StartState>,
    /// Splice-invariant test capture: if set, the run writes its final RNG here
    /// (so a head run can hand its RNG to the resumed tail).
    pub capture_final_rng: Option<&'a mut StatefulRng>,
    /// Splice-invariant test capture: if set, the run writes its final
    /// per-transition deterministic carry buffer here.
    pub capture_final_determ_carry: Option<&'a mut Vec<f64>>,
}

/// Minimum rate threshold: transitions with rate ≤ this are treated as
/// zero-rate (no draws, zero flow required). `step_one`, the PGAS transition
/// density (`pgas::log_transition_density_substep`) and its gradient
/// (`pgas_grad::log_transition_density_grad`) all gate on this one constant, so
/// the simulator and the density agree on which transitions draw.
pub const RATE_EPSILON: f64 = 1e-15;

/// Initial fractional carry for `@ deterministic(rate)` transitions.
///
/// Starting each carry at `0.5` and advancing by `acc = carry + rate * dt;
/// count = floor(acc); next_carry = acc - count` makes the cumulative integer
/// flow equal `floor(0.5 + ∫ rate dt) = round(∫ rate dt)` when unclamped: zero
/// cumulative bias (error in `[-0.5, 0.5]`), agreement with `round(rate * dt)`
/// on the first step, and immunity to IEEE-754 under-rounding lag at integer
/// totals (e.g. ten steps of `0.1` sum to `0.9999999999999999`, which still
/// emits `1` by step 10).
pub const DETERM_CARRY_INIT: f64 = 0.5;

/// Advance one `@ deterministic(rate)` transition's fractional carry by
/// `rate * dt`, returning `(count, next_carry)`.
///
/// Shared by [`step_one`], PGAS transition density
/// (`pgas::log_transition_density_substep`), and PGAS gradient
/// (`pgas_grad::log_transition_density_grad`) so simulation and density agree
/// bit-exactly on every substep.
///
/// When `max_count` is `Some(n_src)` (a sourced deterministic exit) and the
/// integer floor exceeds `n_src`, the emitted count is clamped to `n_src` and
/// `next_carry` resets to `0.0` so undeliverable demand is not banked against
/// future arrivals. When unclamped (`raw <= n_src`), `next_carry = acc - raw`
/// remains in `[0.0, 1.0)`.
#[inline]
pub fn deterministic_step_count(
    carry: f64,
    rate: f64,
    dt: f64,
    max_count: Option<i64>,
) -> (u64, f64) {
    let acc = carry + rate * dt;
    let raw = acc.floor().max(0.0) as u64;
    match max_count {
        Some(n_src) => {
            let n_max = n_src.max(0) as u64;
            if raw > n_max {
                (n_max, 0.0)
            } else {
                (raw, (acc - raw as f64).max(0.0))
            }
        }
        None => (raw, (acc - raw as f64).max(0.0)),
    }
}

/// The largest `dt × (per-capita exit rate)` a forward chain-binomial run
/// accepts without a [`CoarseStep`] warning.
///
/// In one step a member of a compartment leaves with probability
/// `p = 1 − exp(−h·dt)` for a per-capita exit rate `h`, and anyone who enters
/// during a step cannot leave before the next one, so the stay is a whole
/// number of steps with mean `dt / p` instead of `1/h`: longer by the factor
/// `x / (1 − e^{−x})`, `x = h·dt`, which is about `1 + x/2`. At `x = 0.1` the
/// mean stay is 5% too long. That is a per-stage bias; a forced system can
/// amplify it into a much larger change in the trajectory at `x` below the
/// threshold (the seasonal SEIR in `tests/step_size_deterministic_limit.rs`
/// compares weekly incidence against the ODE across `dt`), so passing this
/// check is not evidence that `dt` is small enough.
pub const COARSE_STEP_THRESHOLD: f64 = 0.1;

/// A forward chain-binomial run whose step was coarse for one or more
/// compartments: `dt × (per-capita exit rate)` exceeded
/// [`COARSE_STEP_THRESHOLD`].
///
/// Each rate is a compartment's total per-capita exit hazard, the sum over its
/// exits of `rate / count`, without the gamma noise, at the state the run
/// actually visited. So it covers mass-action exits (infection, whose
/// per-capita rate is the force of infection) as well as linear ones, but only
/// where the realized trajectory went: a compartment that stays empty is never
/// measured, a rate is read only at the times the run passed through, and an
/// overdispersed exit's noise can push the effective rate well above what is
/// reported. Inflows (births, importation) have no source and are not checked.
#[derive(Clone, Debug, PartialEq)]
pub struct CoarseStep {
    /// The nominal step of the run.
    pub dt: f64,
    /// Every compartment over the threshold, largest `dt × rate` first.
    pub compartments: Vec<CoarseCompartment>,
    /// The model's time unit, for the message.
    pub time_unit: String,
}

/// One compartment over the coarse-step threshold.
#[derive(Clone, Debug, PartialEq)]
pub struct CoarseCompartment {
    pub compartment: String,
    /// Its largest total per-capita exit rate in the run, per unit of model
    /// time.
    pub exit_rate: f64,
    /// `dt × exit_rate` on the step where it was reached.
    pub rate_times_dt: f64,
    /// The start of the first step on which it was reached.
    pub t: f64,
}

impl CoarseCompartment {
    /// How much longer than `1/h` the mean stay is under the step,
    /// `x / (1 − e^{−x}) − 1` with `x = dt × h`.
    pub fn stay_lengthening(&self) -> f64 {
        let x = self.rate_times_dt;
        x / -(-x).exp_m1() - 1.0
    }
}

impl std::fmt::Display for CoarseStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let unit = self.time_unit.strip_suffix('s').unwrap_or(&self.time_unit);
        let n = self.compartments.len();
        write!(
            f,
            "chain_binomial step dt = {} is large against the per-capita exit rate of {} \
             (dt x rate above {}):",
            self.dt,
            if n == 1 { "1 compartment".to_string() } else { format!("{n} compartments") },
            COARSE_STEP_THRESHOLD,
        )?;
        for c in &self.compartments {
            write!(
                f,
                "\n  `{}`: up to {:.3} per {unit}, dt x rate = {:.2}, reached at t = {}; \
                 mean stay about {:.0}% too long",
                c.compartment, c.exit_rate, c.rate_times_dt, c.t, c.stay_lengthening() * 100.0,
            )?;
        }
        write!(
            f,
            "\nWithin a step nobody who enters a compartment can leave it, which lengthens \
             each stay, so the stochastic approximation may not reproduce the intended \
             continuous-time dynamics. Check dt-convergence: rerun at dt = {} and \
             dt = {} and compare. For an if2, mh or nl-* fit, the post-fit Richardson \
             dt-convergence check (`[method.dt_check]`, on unless `--no-dt-check`) does \
             this at the fitted parameters.",
            self.dt / 2.0,
            self.dt / 4.0,
        )
    }
}

/// The largest `dt × (per-capita exit rate)` `step_one` has met for one
/// source compartment with this scratch, and where.
#[derive(Clone, Copy, Debug, Default)]
struct ExitRatePeak {
    rate_times_dt: f64,
    exit_rate: f64,
    t: f64,
}

/// Pre-allocated scratch buffers for `step_one`, eliminating per-call heap
/// allocations. Allocate one per particle (or per thread) and reuse across
/// all time steps.
pub struct StepScratch {
    int_s: IntState,
    real_s: RealState,
    propensities: Vec<f64>,
    draws: Vec<ResolvedDraw>,
    pending_deltas: Vec<(usize, i64)>,
    handled: Vec<bool>,
    probs: Vec<(usize, f64)>,
    /// Gamma multipliers actually used during step_one, in source-group order.
    /// Populated by step_one for each overdispersed source group encountered.
    /// Used by PGAS to record the gamma drawn at each substep for transition
    /// density evaluation. Cleared at the start of every `step_one` call —
    /// callers may read it after the call to retrieve the draws from the
    /// most recent step. Pre-clearing by the caller is redundant but harmless.
    pub gamma_used: Vec<f64>,
    /// Every rate multiplier drawn during the most recent `step_one`, as
    /// `(transition index, multiplier)`: one entry per overdispersed
    /// transition that drew one, whether it has a source compartment (the
    /// multiplier of its per-capita rate) or none (the Gamma of its
    /// Gamma-Poisson count). A transition with an empty source or a rate at
    /// or below `RATE_EPSILON` draws none that step and has no entry. Cleared
    /// at the start of every `step_one`; consumes no randomness.
    pub noise_drawn: Vec<(usize, f64)>,
    /// Reusable buffer for the resolved deltas of one event phase
    /// ([`crate::effects::apply_event_phases`]). Cleared per phase.
    event_deltas: crate::effects::EffectDeltas,
    /// Reusable due-batch for this substep — the interventions/events firing at
    /// `t + dt`. The caller populates it before each `step_one`, from the run's
    /// effect plan (`effect_plan::EffectPlan`): the forward driver and the PGAS
    /// producers by substep index, the inference filters at each landing.
    /// `step_one` consumes `event_idx` at the event phases and
    /// `intervention_idx` at the intervention stage. Reused across substeps (one
    /// batch per particle), so the inference hot path allocates nothing per step.
    pub effect_batch: crate::schedule::EffectBatch,
    /// The largest `dt × (per-capita exit rate)` over the steps taken with
    /// this scratch, per entry of `model.source_groups` ([`CoarseStep`]). Read
    /// by the forward driver at the end of a run; it consumes no randomness
    /// and changes no draw.
    exit_rate_peaks: Vec<ExitRatePeak>,
}

/// How event counts are drawn — resolved from the IR at step start.
enum ResolvedDraw {
    Poisson,
    Deterministic,
    Overdispersed(f64),
    SharedOverdispersed(usize),
}

impl StepScratch {
    /// Create scratch buffers sized for `model`.
    pub fn new(model: &CompiledModel) -> Self {
        let n_int = model.int_local_to_global.len();
        let n_real = model.real_local_to_global.len();
        let n_tr = model.model.transitions.len();
        StepScratch {
            int_s: IntState::new(n_int),
            real_s: RealState::new(n_real),
            propensities: Vec::with_capacity(n_tr),
            draws: Vec::with_capacity(n_tr),
            pending_deltas: Vec::with_capacity(n_tr * 2),
            handled: vec![false; n_tr],
            gamma_used: Vec::with_capacity(model.n_noise_drivers),
            noise_drawn: Vec::new(),
            event_deltas: crate::effects::EffectDeltas::default(),
            effect_batch: crate::schedule::EffectBatch::default(),
            probs: Vec::with_capacity(n_tr),
            exit_rate_peaks: vec![ExitRatePeak::default(); model.source_groups.len()],
        }
    }

    /// The coarse step met so far, if `dt × (per-capita exit rate)` exceeded
    /// [`COARSE_STEP_THRESHOLD`] for any compartment on any step taken with
    /// this scratch; every such compartment is listed.
    pub fn coarse_step(&self, model: &CompiledModel, dt: f64) -> Option<CoarseStep> {
        // A relative margin so a rate sitting exactly on the threshold
        // (`gamma = 0.1` at `dt = 1`) does not flip on the rounding of
        // `(gamma·I)/I`.
        let over = COARSE_STEP_THRESHOLD * (1.0 + 1e-9);
        let mut compartments: Vec<CoarseCompartment> = model
            .source_groups
            .iter()
            .zip(&self.exit_rate_peaks)
            .filter(|(_, p)| p.rate_times_dt > over)
            .map(|(&(src_local, _), p)| CoarseCompartment {
                compartment: model.int_compartment_name(src_local),
                exit_rate: p.exit_rate,
                rate_times_dt: p.rate_times_dt,
                t: p.t,
            })
            .collect();
        compartments.sort_by(|a, b| b.rate_times_dt.total_cmp(&a.rate_times_dt));
        (!compartments.is_empty()).then(|| CoarseStep {
            dt,
            compartments,
            time_unit: model.model.time_unit.clone(),
        })
    }
}

impl Simulate for ChainBinomialSim {
    fn run(
        &self,
        model: &CompiledModel,
        params: &[f64],
        seed: u64,
        config: &SimConfig,
    ) -> Result<Trajectory, SimError> {
        let cfg = match config {
            SimConfig::ChainBinomial(c) => c,
            _ => return Err(SimError::ConfigMismatch {
                expected: "ChainBinomial",
                got: config.variant_name(),
            }),
        };
        run_chain_binomial(model, params, seed, cfg)
    }

    fn capabilities(&self) -> crate::Capabilities {
        crate::Capabilities::OVERDISPERSION
            | crate::Capabilities::REAL_COMPARTMENTS
            | crate::Capabilities::BALANCE
            | crate::Capabilities::LINEAGES
            // RUNTIME_DT: StepClock substeps feed the realized `dt` into
            // `EvalCtx.dt`, so a `dt`-referencing rate is meaningful here
            // (see `gate_dt_rate_exact_clip.rs`).
            | crate::Capabilities::RUNTIME_DT
            // Forward chain-binomial runs the reactive agenda (the
            // realized-observation trigger and due-batch firing). This grant is
            // for forward simulation only: the inference table in
            // `fit/methods.rs::check_model_capabilities` does not grant it, and
            // the Gillespie and ODE backends do not declare it.
            | crate::Capabilities::REACTIVE_INTERVENTIONS
            // Every rate is evaluated at the start of each step.
            | crate::Capabilities::TIME_VARYING_RATES
    }

    fn name(&self) -> &'static str { "chain_binomial" }
}

pub fn run_chain_binomial(
    model: &CompiledModel,
    params: &[f64],
    seed: u64,
    cfg: &ChainBinomialConfig,
) -> Result<Trajectory, SimError> {
    run_chain_binomial_with_observer(model, params, seed, cfg, None, None, Resume::default())
}

/// Chain-binomial run with an optional [`TransitionObserver`] (the
/// individual-sampling layer). The observer cannot change the trajectory, so
/// `observer = None` reproduces [`run_chain_binomial`] byte-for-byte: the
/// observer reads its own RNG stream and is fed each transition's per-step flow
/// count *after* `step_one` has drawn it, against the **start-of-step** state
/// captured before `step_one` mutated the counts. Chain-binomial fires `k` events per transition per step
/// against frozen start-of-step rates, so the observer samples parents from a
/// frozen pool snapshot — the `dt`-bias the diagnostic measures.
pub fn run_chain_binomial_with_observer(
    model: &CompiledModel,
    params: &[f64],
    seed: u64,
    cfg: &ChainBinomialConfig,
    mut observer: Option<&mut dyn TransitionObserver>,
    // Per-timestep progress tick: called once at the top of each step with the
    // current time `t`, before any RNG is drawn. Read-only and RNG-free, so
    // `None` and `Some(..)` produce byte-identical trajectories. See
    // tests/progress_tick_invariance.rs.
    mut tick: Option<&mut dyn FnMut(f64)>,
    // When `resume.start` is `Some`, resume from an injected state at
    // `cfg.t_start` (= T*) instead of building the initial state from the
    // model. `Resume::default()` is a normal run.
    resume: Resume<'_>,
) -> Result<Trajectory, SimError> {
    // Reject a non-finite or non-positive dt, or a non-finite fire time, at the
    // entry point. This check runs in release builds; the per-conversion guards
    // in `time.rs` are `debug_assert` only. A bad dt would otherwise freeze the
    // substep loop at the initial state (the `MIN_STEP_EPS` break fires
    // immediately) or feed NaN/±∞ straight into the kernel.
    model.validate_schedule(cfg.dt, params, cfg.t_start, crate::effect_plan::FireClock::Grid { dt: cfg.dt })?;

    // Reject a source that mixes a deterministic exit with another exit before
    // any stepping: the chain-binomial competing-risk draw would over-draw the
    // source (deterministic and stochastic flows are capped independently).
    // This is the forward chain-binomial check; the inference producer is gated
    // separately (fit::methods::check_model_capabilities and pfilter).
    model.validate_deterministic_source_exits()?;

    // Reject a multi-source stochastic transition (`A + B --> C`) before any
    // stepping: chain-binomial bounds the drawn flow by only the first source,
    // so a secondary source can be driven negative (silently in mild regimes;
    // as a cryptic NegativeCount otherwise). gillespie/ode apply the
    // multi-source firing correctly. The inference producer is gated in
    // check_model_capabilities and pfilter.
    model.validate_single_source_transitions()?;

    // Refuse a transition that removes more than one member of its source per
    // firing (`S + S --> D`), before any stepping: the Euler-multinomial draws
    // how many individuals leave, one at a time, so it has no multi-unit
    // meaning. Gillespie and the ODE run such a transition.
    model.validate_unit_source_consumption()?;

    // chain_binomial is the Snap policy: it steps a full `dt` per substep and
    // records outputs at grid times (`t_start + k*dt`); it never lands on a
    // sub-`dt` output time. An off-grid output time would therefore be stamped
    // with the post-step state under an earlier label (silent-wrong: the
    // snapshot for `t=0.5` at `dt=1` would carry the state at `t=1.0`). Reject a
    // misaligned output time with a located error. ODE/Gillespie use the Exact
    // policy — they clip exactly to each output time and record the true state
    // — so this guard is chain_binomial-only.
    //
    // Only the fresh forward path checks this: a resume from a saved state
    // reuses a model that already passed this guard on its forward run — a model
    // with sub-dt output cannot forward-simulate on chain_binomial, so it cannot
    // be resumed either — and an off-grid resume time `T*` is rejected separately
    // by the output-cursor re-seat check below.
    if resume.start.is_none() {
        for &ot in &crate::output::output_times(
            &model.model.output.times, model.model.simulation.t_end)
        {
            let k = ((ot - cfg.t_start) / cfg.dt).round();
            let grid = cfg.t_start + k * cfg.dt;
            // Scale the tolerance by the time magnitude. `output_times`
            // enumerates by accumulation (`t += step`), so for a `dt` not exactly
            // representable in binary (0.1, 0.2, …) the accumulated `ot` drifts from
            // this freshly-computed `grid` by an amount that grows with `t` — an
            // absolute epsilon false-rejects a perfectly on-grid model at a long
            // horizon (output-every == dt: the drift crosses 1e-12 near t≈93 at
            // dt=0.1). The drift is O(t·ε); a genuine sub-dt misalignment is O(dt) ≫
            // that, so the scaled tolerance stays strict against real misalignment.
            if (grid - ot).abs() > crate::schedule::output_tol(ot) {
                return Err(SimError::Validation(format!(
                    "chain_binomial: output time {ot} is not on the dt grid \
                     (t_start={} + k·dt, dt={}); the nearest grid time is {grid}. \
                     The chain-binomial (Snap) backend records the post-step state \
                     at grid times only, so a sub-dt output time would be stamped \
                     with the wrong state. Make output times whole multiples of dt \
                     above t_start, or use the ode/gillespie backend (which clips \
                     exactly to each output time).",
                    cfg.t_start, cfg.dt)));
            }
        }
    }

    // Restore the injected RNG when one is supplied (splice-invariant test →
    // byte-identical tail); otherwise seed fresh from `seed` (a normal run, or a
    // contrast arm re-rolling its forward noise from the fork).
    // Constructed before the initial state because building the initial state is
    // itself a draw from this stream (`initial_state_draw`); construction
    // consumes no randomness, so the stream the loop below sees is unchanged.
    let mut rng = match resume.start.and_then(|ss| ss.rng.as_ref()) {
        Some(r) => r.clone(),
        None => StatefulRng::new(seed).with_binomial(cfg.binomial),
    };

    // Seed the compartment state from the injected fork state when resuming;
    // otherwise draw it from the model.
    let (mut int_s, mut real_s) = match resume.start {
        Some(ss) => (ss.int_s.clone(), ss.real_s.clone()),
        None => model.initial_state_draw(params, &mut rng)?,
    };
    let n_transitions = model.model.transitions.len();
    let n_real = real_s.values.len();

    // The effect plan: chain-binomial is discrete-time, so every effect fires at
    // the end of a step of the run's own grid `t_start + k·dt` (`fire_step`),
    // built once per run at `params` (parametric `at [...]` schedules resolve
    // here). A resumed run starts from a saved, already post-effect state, so
    // its origin batch is empty.
    let origin = if resume.start.is_some() {
        crate::effect_plan::Origin::Resumed
    } else {
        crate::effect_plan::Origin::Init
    };
    let plan = crate::effect_plan::EffectPlan::build(
        model, params, cfg.t_start, cfg.t_end,
        crate::effect_plan::FireClock::Grid { dt: cfg.dt }, origin,
    )?;

    let mut scratch = StepScratch::new(model);
    let mut flows = vec![0u64; n_transitions];
    let mut determ_carry = match resume.start.and_then(|ss| ss.determ_carry.as_ref()) {
        Some(c) => c.clone(),
        None => model.initial_determ_carry(),
    };

    // Stage per-eval bindings and validate/stage any JointGamma noise
    // processes ONCE before substep 0 for this θ-stable run. Fails fast on
    // invalid parameter-dependent variance allocations. `None` when the model
    // has neither per-eval bindings nor JointGamma processes (zero allocation).
    let staged_eval =
        crate::resolved_expr::stage_eval(model, params, cfg.t_start, cfg.dt)?;
    let staged = staged_eval.as_ref();

    // Merged timeline spine. chain_binomial is the Snap policy: it steps a full
    // dt every substep (never clipped to a boundary) and emits outputs at grid
    // times; effects fire inside step_one from the plan's batch for the substep,
    // so nothing here reads the schedule's effect cursor.
    let schedule = Schedule::snap_forward(
        cfg.dt,
        cfg.t_end,
        OutputTimes::from_model(model)?,
        plan.effect_times(),
    );
    let mut cursor = Cursor::default();

    // On a resume, re-seat the output cursor to the T* boundary and validate
    // that T* lands on the output grid.
    if resume.start.is_some() {
        // Advance the output cursor past every output time strictly before T*
        // with `Schedule::drain_outputs`.
        // `until = T* - 2·output_tol(T*)` drains outputs `<= T* - output_tol(T*)`,
        // leaving the cursor pointing at the T* output boundary, so the initial-row
        // emit below fires for T* with zeroed flows (post-fork incidence starts at
        // 0 — no extra flow-zeroing needed). The effect/obs cursors are not
        // re-seated: the Snap path reads neither (the effect plan is built on
        // this run's own window from T* = cfg.t_start; obs is inference-only).
        schedule.drain_outputs(
            &mut cursor,
            cfg.t_start - 2.0 * crate::schedule::output_tol(cfg.t_start),
            |_| {},
        );
        // T* must coincide with an output-emit time: flow accumulators reset only
        // at output emits, so the spliced tail matches the continuous tail only
        // when T* is itself an emit. Reject an off-grid T* with a located error —
        // never a silent snap to a neighbour.
        if !schedule.output_due_at(&cursor, cfg.t_start) {
            let t_star = cfg.t_start;
            let outs = crate::output::output_times(
                &model.model.output.times, model.model.simulation.t_end);
            let i = outs.partition_point(|&o| o < t_star);
            let near = |o: Option<&f64>| o.map_or_else(|| "none".to_string(), |v| v.to_string());
            return Err(SimError::Validation(format!(
                "start-from-state resume: the resume time T* = {t_star} is not one of \
                 this run's output times (the nearest are {} before and {} after). \
                 Flow accumulators reset only at an output, so a resumed run must \
                 start on one: restart from a state saved at an output time.",
                near(i.checked_sub(1).and_then(|j| outs.get(j))),
                near(outs.get(i)),
            )));
        }
    }

    // Effects at t_start apply to the starting state before the t_start row is
    // recorded (`docs/camdl-language-spec.md` §13.10 without the transition
    // stage: inflow events, drains
    // and `set`, interventions, balance, the non-negativity check). A no-op
    // when the plan has no origin batch, so a `balance {}` model's t_start row
    // is untouched.
    crate::effects::apply_origin_batch_discrete(
        model, &plan, &mut int_s, &mut real_s, params, cfg.t_start, cfg.dt, model.balance.as_ref(),
    )?;

    let mut traj = Trajectory::new();
    traj.flow_origin = Some(cfg.t_start);
    let mut current_flows = FlowVec::new(n_transitions);
    let mut t = cfg.t_start;
    // Substep clock: rates and forcings are evaluated at t_start + s*dt
    // (`Schedule::substep_time`), not at the accumulated `t`, which drifts at a
    // fractional dt. `t` drives the loop and output bookkeeping. Evaluating at
    // t_start + s*dt makes a time-inhomogeneous model at a fractional dt agree
    // with PGAS, which uses the same substep times. See
    // docs/dev/proposals/2026-06-05-substep-time-sdt-convention.md.
    let mut s: u64 = 0;

    // Initial-row convention (see `Trajectory` docs): emit the t_start
    // snapshot with zeroed flows before the loop, so `Σ flow == −Δstate`
    // reconciles over the whole path.
    if schedule.output_due_at(&cursor, t) {
        traj.push(Snapshot {
            t, int_state: int_s.clone(), real_state: real_s.clone(), flows: Flows::Int(current_flows.counts.clone()),
        });
        current_flows.reset();
        cursor.pass_output();
    }

    // Reactive agenda: `None` unless the (post-scenario-filter) model carries an
    // active reactive policy, so a run without one does nothing here.
    // The realized-obs draws run on a dedicated RNG stream (distinct salt off the
    // run seed), so the surveillance trigger never perturbs the dynamics `rng`
    // and paired-seed coupling is preserved.
    const REACTIVE_OBS_SEED_SALT: u64 = 0x52454143_54564f42; // "REACTVOB"
    let mut agenda =
        crate::reactive::ReactiveAgenda::from_model(model).map_err(SimError::Validation)?;
    let mut obs_rng = StatefulRng::new(seed ^ REACTIVE_OBS_SEED_SALT);

    // Reactive interventions (and attached observers) carry mid-run state — the
    // `ReactiveAgenda`'s `obs_history`, `once`/`cooldown` gating, the `pending`
    // effect heap, partial interval flows, and a second `obs_rng` stream — that
    // an injected `(int_s, real_s, rng)` cannot reconstruct. Reject such a
    // resume with a located error rather than forking it silently wrong.
    if resume.start.is_some() && (agenda.is_some() || observer.is_some()) {
        return Err(SimError::Validation(
            "start-from-state resume does not support reactive interventions / \
             attached observers: their mid-run agenda state (observation history, \
             once/cooldown gating, the pending-effect queue, partial interval \
             flows, and the surveillance RNG stream) cannot be reconstructed from \
             an injected (state, rng). Remove the reactive policy / observer, or \
             run a continuous simulation from t_start."
                .to_string(),
        ));
    }

    while t < cfg.t_end {
        // Progress tick: report current time before drawing this step. RNG-free.
        if let Some(cb) = tick.as_deref_mut() { cb(t); }

        // Snap step: dt = cfg.dt.min(t_end - t).
        let dt = schedule.substep(&cursor, t).expect("t < t_end inside loop");
        if dt <= MIN_STEP_EPS { break; }
        // Robust grid time for rate/forcing evaluation (drift-free vs `t`).
        let t_grid = schedule.substep_time(cfg.t_start, s);

        // Capture start-of-step state for the lineage observer (before RK4 and
        // step_one mutate it). Only when an observer is attached — zero cost
        // otherwise. The observer is fed this frozen state plus the per-step
        // transition flows that step_one draws, so it cannot perturb the count
        // trajectory.
        let pre_step: Option<(IntState, RealState)> = observer
            .as_ref()
            .map(|_| (int_s.clone(), real_s.clone()));

        // Euler step for real compartments (before binomial draws)
        if n_real > 0 {
            rk4_step(model, &int_s, &mut real_s, params, t_grid, dt)?;
            real_s.clamp_nonneg();
        }

        // All Euler-multinomial draws, events, interventions, clamping,
        // and balance are done inside step_one. Applying interventions here
        // as well, after t += dt, would fire each one twice per scheduled time.
        flows.fill(0);
        // The plan's batch for this substep: the effects whose grid key is
        // k = s + 1, the step ending at t_grid + dt.
        crate::effects::split_due_batch(model, plan.batch_ending_substep(s), &mut scratch.effect_batch);
        // Reactive hook A: merge reactive effects due at this boundary into the
        // same due-batch as scheduled interventions, so they fire through the
        // same intervention, balance and negative-count stages of `step_one`.
        if let Some(a) = agenda.as_mut() {
            for iv_idx in a.due_iv_idxs(t_grid + dt) {
                scratch.effect_batch.intervention_idx.push(iv_idx);
            }
        }
        step_one(model, &mut int_s.counts, &mut flows, &mut determ_carry, &mut real_s, params, t_grid, dt, staged, &mut rng, &mut scratch)?;

        // Lineage observer: feed each transition's per-step flow count against
        // the frozen start-of-step state. step_one has already drawn from the
        // simulation RNG; the observer uses its own stream.
        if let (Some(obs), Some((pre_int, pre_real))) = (observer.as_deref_mut(), pre_step.as_ref()) {
            obs.begin_batch_step();
            for (tr_idx, &count) in flows.iter().enumerate() {
                if count > 0 {
                    obs.on_fired(TransitionId(tr_idx), DemeId(0), count, t_grid, pre_int, pre_real, params)?;
                }
            }
            obs.end_batch_step();
        }

        // Accumulate flows into output FlowVec
        for (i, &f) in flows.iter().enumerate() {
            current_flows.add(i, f);
        }
        // Reactive hook B: accumulate this substep's flows into each reactive obs
        // stream's interval (for incidence triggers).
        if let Some(a) = agenda.as_mut() {
            a.accumulate(&flows);
        }

        t += dt;
        s += 1;

        // No effect-cursor advance here: chain is Snap and fires effects inside
        // step_one from the plan's per-substep batch above; nothing on the Snap
        // path reads the schedule's effect cursor.

        // Output
        schedule.drain_outputs(&mut cursor, t, |ot| {
            traj.push(Snapshot {
                t: ot,
                int_state: int_s.clone(),
                real_state: real_s.clone(),
                flows: Flows::Int(current_flows.counts.clone()),
            });
            current_flows.reset();
        });

        // Reactive hook C: at an observation emit boundary (post-output, per the
        // lifecycle) draw the realized obs, evaluate the reactive triggers, and
        // enqueue their effects for a later boundary. No-op unless a stream emits
        // at `t`. The enqueued effect (lag ≥ 0) cannot affect this `t` — it is
        // merged in a subsequent iteration's hook A.
        if let Some(a) = agenda.as_mut() {
            a.on_boundary(t, &int_s, &real_s, params, model, &mut obs_rng);
        }
    }

    schedule.drain_outputs(&mut cursor, f64::INFINITY, |ot| {
        traj.push(Snapshot {
            t: ot,
            int_state: int_s.clone(),
            real_state: real_s.clone(),
            flows: Flows::Int(current_flows.counts.clone()),
        });
        current_flows.reset();
    });

    // Carry the reactive firings out for `reactive_log.tsv`. `Some`
    // (possibly empty) exactly when this run had an active reactive agenda, so
    // the log is a declared artifact whenever reactive is active.
    if let Some(a) = agenda {
        traj.reactive_log = Some(a.into_firings());
    }

    // Tell the user once if the step was coarse for some compartment's exits
    // (`COARSE_STEP_THRESHOLD`). Recorded, not printed: the command says it.
    if let Some(coarse) = scratch.coarse_step(model, cfg.dt) {
        crate::run_notes::record(crate::run_notes::RunNote::CoarseStep(coarse));
    }

    // Hand this run's final RNG to the caller. The
    // splice-invariant test feeds the head run's final RNG into the resumed
    // tail, which is what makes the spliced continuation byte-identical.
    if let Some(out) = resume.capture_final_rng {
        *out = rng.clone();
    }
    if let Some(out) = resume.capture_final_determ_carry {
        *out = determ_carry;
    }

    model.populate_derived_for_trajectory(&mut traj, params, cfg.dt);
    Ok(traj)
}

/// The first integer compartment of `counts` below zero, other than the
/// balance target `bal_idx`, with its count.
fn negative_count(counts: &[i64], bal_idx: Option<usize>) -> Option<(usize, i64)> {
    counts
        .iter()
        .enumerate()
        .find(|&(i, &c)| c < 0 && Some(i) != bal_idx)
        .map(|(i, &c)| (i, c))
}

/// [`negative_count`] as a `NegativeCount` with `cause`; `Ok` when none.
fn first_negative(
    model: &CompiledModel,
    counts: &[i64],
    bal_idx: Option<usize>,
    t: f64,
    cause: NegativeCountCause,
) -> Result<(), SimError> {
    match negative_count(counts, bal_idx) {
        None => Ok(()),
        Some((i, c)) => Err(SimError::NegativeCount {
            compartment: model.int_compartment_name(i),
            attempted_value: c,
            t,
            cause,
        }),
    }
}

/// Advance integer compartment state by one chain-binomial step.
///
/// This is the core Euler-multinomial step, extracted for use by the
/// particle filter and other inference algorithms. It operates on raw
/// slices to avoid coupling to IntState/FlowVec/ParticleState.
///
/// `dt` is `dt_actual` — the realized substep length the kernel advances:
/// rate evaluation, the transition probability `1 − exp(−rate·dt)`, the
/// overdispersion `shape = dt/σ²`, and the event-amount evaluation all use it.
///
/// `step_one` applies the effects in the batch the caller has filled in
/// `scratch.effect_batch` (`event_idx` at the event phases, `intervention_idx`
/// at the intervention stage); it does not decide which effects are due. Every
/// caller fills the batch from the run's
/// [`EffectPlan`](crate::effect_plan::EffectPlan), split by kind via
/// [`crate::effects::split_due_batch`] — the forward driver and the PGAS
/// producers by substep index, the inference filters at each landing.
///
/// `determ_carry` holds per-transition fractional remainders for
/// `@ deterministic(...)` transitions (initialized via
/// [`CompiledModel::initial_determ_carry`], updated in place). May be empty
/// when `model.has_deterministic_transitions` is false.
///
/// `scratch` holds pre-allocated buffers to avoid heap allocation per call.
/// Create one `StepScratch` per particle and reuse across all time steps.
#[allow(clippy::too_many_arguments)]
pub fn step_one(
    model: &CompiledModel,
    counts: &mut [i64],
    flows: &mut [u64],
    determ_carry: &mut [f64],
    real: &mut RealState,
    params: &[f64],
    t: f64,
    dt: f64,
    // Staged per-eval bindings and validated JointGamma allocations for this
    // θ-span, staged once by the caller and lent into every substep. `None`
    // evaluates bindings and JointGamma allocations on demand with identical
    // results and validation.
    staged: Option<&crate::resolved_expr::StagedEval>,
    rng: &mut StatefulRng,
    scratch: &mut StepScratch,
) -> Result<(), SimError> {
    if model.has_deterministic_transitions
        && determ_carry.len() != model.model.transitions.len()
    {
        return Err(SimError::Validation(format!(
            "chain_binomial::step_one: determ_carry length {} != {} transitions",
            determ_carry.len(),
            model.model.transitions.len(),
        )));
    }
    // A compartment negative when the step begins can only come from the
    // starting state: every stage's output is scanned below, so no earlier step
    // left it there. Checked here, before the transitions, because the first
    // step's inflows can lift it back to zero (`R = -1` plus one recovery), and
    // a scan of the post-transition state alone would then let the run proceed
    // from a negative start. The balance target is exempt, as below.
    let bal_idx = model.balance.as_ref().map(|b| b.local_int_idx);
    if let Some((i, c)) = negative_count(counts, bal_idx) {
        return Err(SimError::NegativeCount {
            compartment: model.int_compartment_name(i),
            attempted_value: c,
            t,
            cause: model.negative_initial_state_cause(i),
        });
    }

    // Copy current counts into scratch IntState for propensity evaluation.
    // This is a memcpy into pre-allocated memory, not a heap allocation.
    scratch.int_s.counts.copy_from_slice(counts);

    // Copy the caller's real compartment state into scratch RealState so the
    // propensity evaluator (and the pre-evaluated draw-method context below)
    // see the *current* real values, not scratch.real_s's zero init. Without
    // this, any integer transition whose rate couples to a real compartment
    // (e.g. cholera SIWR's water-borne infection term `beta_W*W/(W+kappa)`)
    // evaluates that real value as 0 — silently wrong. The caller advances
    // `real` (RK4) before this call; `step_one` reads it here and writes back
    // any real-compartment intervention mutations (apply_post_advance) below.
    scratch.real_s.values.copy_from_slice(&real.values);

    let per_eval = staged.and_then(|s| s.bindings());

    // Reset per-step output buffer. Without this, overdispersed() models
    // accumulate one f64 per source-group per substep per particle for the
    // entire life of the scratch — an unbounded leak in IF2/PF/PMMH which
    // reuse a single scratch across iterations.
    scratch.gamma_used.clear();
    scratch.gamma_used.resize(model.n_noise_drivers, 0.0);
    scratch.noise_drawn.clear();

    eval_propensities(model, &scratch.int_s, &scratch.real_s, params, t, dt,
                      per_eval, &mut scratch.propensities)?;

    // Pre-evaluate draw methods from start-of-step state, and draw each
    // environmental noise process once per substep (unconditionally, in
    // `model.noise_processes` order) into the fixed prefix
    // `scratch.gamma_used[0..model.n_noise_drivers]`.
    scratch.draws.clear();
    {
        let ctx = EvalCtx { model, int_s: &scratch.int_s, real_s: &scratch.real_s, params, t, dt, projected: None, aux: None, int_float_override: None, per_eval, obs_flows: None, in_observation: false };
        let staged_joint = staged.map(|s| s.joint_noise());
        let mut jg_idx = 0usize;
        for np in &model.noise_processes {
            match np {
                crate::compiled_model::CompiledNoiseProcess::IndependentGamma {
                    driver,
                    name,
                    sigma_sq: nd_sigma_sq,
                    ..
                } => {
                    let mut sigma_sq = eval_resolved(nd_sigma_sq, &ctx);
                    if !sigma_sq.is_finite() {
                        if model.eval.allow_degenerate_rates {
                            sigma_sq = 0.0;
                        } else {
                            return Err(SimError::NumericalCollapse {
                                kind: crate::error::CollapseKind::UnOpNan,
                                t,
                            });
                        }
                    }
                    let g = rng.gamma_multiplier(sigma_sq, dt).map_err(|e| match e {
                        SimError::InvalidNoiseAllocation { reason, .. } => {
                            SimError::InvalidNoiseAllocation {
                                process: name.clone(),
                                reason,
                            }
                        }
                        other => other,
                    })?;
                    scratch.gamma_used[*driver] = g;
                }
                crate::compiled_model::CompiledNoiseProcess::JointGamma(jg) => {
                    let on_demand;
                    let sg = match staged_joint.and_then(|slice| slice.get(jg_idx)) {
                        Some(s) => s,
                        None => {
                            on_demand =
                                crate::resolved_expr::StagedJointGamma::evaluate(jg, &ctx)?;
                            &on_demand
                        }
                    };
                    jg_idx += 1;

                    if !dt.is_finite() || dt <= 0.0 {
                        return Err(SimError::Validation(format!(
                            "gamma noise substep dt must be finite and positive, got {dt}"
                        )));
                    }

                    let q = sg.intensity();
                    if q == 0.0 {
                        for &d in &jg.outputs {
                            scratch.gamma_used[d] = 1.0;
                        }
                    } else {
                        let fracs = sg.fractions();
                        for (c_idx, comp) in jg.components.iter().enumerate() {
                            if !comp.active {
                                continue;
                            }
                            let w_s = fracs[c_idx];
                            if w_s == 0.0 {
                                continue;
                            }
                            let h_s = rng
                                .gamma_component_multiplier(w_s, q, dt)
                                .map_err(|e| match e {
                                    SimError::InvalidNoiseAllocation { reason, .. } => {
                                        SimError::InvalidNoiseAllocation {
                                            process: jg.name.clone(),
                                            reason,
                                        }
                                    }
                                    other => other,
                                })?;
                            for &d in &comp.consumers {
                                scratch.gamma_used[d] += h_s;
                            }
                        }
                        for &d in &jg.active_outputs {
                            if !scratch.gamma_used[d].is_finite() {
                                return Err(SimError::GammaDrawOverflow {
                                    shape: dt / q,
                                    scale: q / dt,
                                });
                            }
                        }
                    }
                }
            }
        }
        for (i, tr) in model.model.transitions.iter().enumerate() {
            scratch.draws.push(match &tr.draw_method {
                ir::transition::DrawMethod::Poisson => ResolvedDraw::Poisson,
                ir::transition::DrawMethod::Deterministic => ResolvedDraw::Deterministic,
                ir::transition::DrawMethod::SharedOverdispersed { .. } => {
                    ResolvedDraw::SharedOverdispersed(model.transition_noise_driver[i].unwrap())
                }
                ir::transition::DrawMethod::Overdispersed { .. } => {
                    let mut sigma_sq =
                        eval_resolved(model.resolved.overdispersion[i].as_ref().unwrap(), &ctx);
                    // The rate is guaranteed finite — `eval_propensities`
                    // above guards every transition's propensity and errors by
                    // default. The overdispersion is not: it is resolved here by
                    // a bare `eval_resolved`, which has no error channel.
                    //
                    // A non-finite sigma^2 does not fail loudly downstream, it
                    // fails silently and in the wrong direction. Both consumers
                    // (`gamma_multiplier`, `neg_binomial`) treat
                    // `sigma_sq <= 0.0` as a legitimate "no overdispersion",
                    // which `neg_binomial` counts — but `NaN <= 0.0` is false,
                    // so a NaN slips past that arm into `Gamma::new`'s
                    // `Err(_) => 1.0` fallback (`rng.rs`), which is uncounted.
                    // The run then continues with the noise model switched off
                    // and reports a posterior for a model the user did not
                    // specify.
                    //
                    // Same policy as the rate, so the two cannot disagree about
                    // the same NaN: coerce under `--allow-degenerate-rates`,
                    // hard-error by default. Coercing to 0.0 lands on the
                    // documented "no overdispersion" path rather than inventing
                    // a value, and `neg_binomial` counts it.
                    if !sigma_sq.is_finite() {
                        if model.eval.allow_degenerate_rates {
                            sigma_sq = 0.0;
                        } else {
                            return Err(SimError::NumericalCollapse {
                                kind: crate::error::CollapseKind::UnOpNan,
                                t,
                            });
                        }
                    }
                    ResolvedDraw::Overdispersed(sigma_sq)
                }
            });
        }
    }

    // Deferred state update: every transition draw below reads the start-of-step
    // counts and records its deltas in `pending_deltas`; they are applied
    // together in the advance hook of the event phases.
    scratch.pending_deltas.clear();
    scratch.handled.fill(false);

    // Euler-multinomial draws for transitions sharing a source compartment.
    //
    //   1. Compute effective per-capita rates (with gamma noise if overdispersed)
    //   2. Draw total exits from Binom(n_src, 1-exp(-sum_rates * dt))
    //   3. Split total exits across transitions proportional to their rates
    //
    // Steps 2 and 3 are the algorithm of pomp's `reulermultinom`
    // (`inst/include/pomp.h` lines 157–189 at commit e7be054): the total exit
    // count, then sequential conditional binomials with probability r_k over
    // the rate not yet assigned, the last exit taking the remainder. The
    // draws have the same distribution; the random streams differ. The gamma
    // noise of step 1 and the omission of exits with propensity at or below
    // `RATE_EPSILON` are camdl's and are not part of `reulermultinom`.
    //
    // This is not equivalent to sequential conditional binomials with
    // individual probabilities p_i = 1-exp(-r_i*dt), because
    // Σ(1-exp(-r_i*dt)) > 1-exp(-Σr_i*dt) (subadditivity of 1-exp).
    // Sequential binomials would systematically over-count total exits,
    // and particle trajectories would drift over long runs.
    for (g_idx, &(src_local, ref group)) in model.source_groups.iter().enumerate() {
        let n_src = counts[src_local].max(0);
        if n_src == 0 {
            for &tr_idx in group { scratch.handled[tr_idx] = true; }
            continue;
        }

        // Step 1: compute effective per-capita rates
        scratch.probs.clear(); // reuse as (tr_idx, effective_rate) pairs
        let mut total_rate = 0.0_f64;
        // The source's total per-capita exit rate before any gamma noise, for
        // the coarse-step check (`CoarseStep`). Arithmetic only: no draw.
        let mut exit_rate = 0.0_f64;
        for &tr_idx in group {
            let rate = scratch.propensities[tr_idx];
            if rate <= RATE_EPSILON { scratch.handled[tr_idx] = true; continue; }
            let per_capita = rate / n_src as f64;
            exit_rate += per_capita;
            if let ResolvedDraw::Deterministic = &scratch.draws[tr_idx] {
                // A sole-exit deterministic source transition accumulates
                // `rate * dt` into its fractional carry and emits the integer
                // part, capped by source availability for conservation (see
                // `deterministic_step_count`). A source that mixes a
                // deterministic exit with another exit is rejected upstream
                // (`validate_deterministic_source_exits`), so a deterministic
                // member here is always the group's only exit; it is therefore
                // not pushed to `probs`/`total_rate` and the group's
                // competing-risk draw (Step 2/3) does not run. This branch
                // consumes no RNG, so it shifts no later draw in the stream and
                // paired-seed coupling is preserved.
                let (count, next_carry) = deterministic_step_count(
                    determ_carry[tr_idx], rate, dt, Some(n_src),
                );
                determ_carry[tr_idx] = next_carry;
                for &(local, delta) in &model.transition_stoich[tr_idx] {
                    scratch.pending_deltas.push((local, delta * count as i64));
                }
                flows[tr_idx] += count;
                scratch.handled[tr_idx] = true;
                continue;
            }
            let effective = match &scratch.draws[tr_idx] {
                ResolvedDraw::Overdispersed(sigma_sq) => {
                    let g = rng.gamma_multiplier(*sigma_sq, dt).map_err(|e| match e {
                        SimError::InvalidNoiseAllocation { reason, .. } => {
                            SimError::InvalidNoiseAllocation {
                                process: model.model.transitions[tr_idx].name.clone(),
                                reason,
                            }
                        }
                        other => other,
                    })?;
                    scratch.gamma_used.push(g);
                    scratch.noise_drawn.push((tr_idx, g));
                    per_capita * g
                }
                ResolvedDraw::SharedOverdispersed(driver_idx) => {
                    let g = scratch.gamma_used[*driver_idx];
                    scratch.noise_drawn.push((tr_idx, g));
                    per_capita * g
                }
                _ => per_capita,
            };
            total_rate += effective;
            scratch.probs.push((tr_idx, effective));
        }
        if let Some(peak) = scratch.exit_rate_peaks.get_mut(g_idx) {
            // A relative margin, so a constant rate whose `(k·n)/n` rounds
            // differently from step to step keeps the time it was first
            // reached instead of a later step's last-bit excess.
            if exit_rate * dt > peak.rate_times_dt * (1.0 + 1e-12) {
                *peak = ExitRatePeak { rate_times_dt: exit_rate * dt, exit_rate, t };
            }
        }

        if total_rate <= 0.0 || scratch.probs.is_empty() {
            // Every competing exit has zero effective hazard this step (each
            // overdispersed exit drew a gamma multiplier of exactly 0), so no
            // member leaves. Mark them handled: left unhandled they would fall
            // through to the source-less draw below, which is not bounded by
            // the source's count.
            for &(tr_idx, _) in &scratch.probs { scratch.handled[tr_idx] = true; }
            continue;
        }

        // Step 2: draw total exits (pomp's first rbinom). `prob_q_from_rate_dt`
        // computes p and q = 1 − p without cancellation; q is not needed here.
        let (p_total, _q) = crate::inference::numerics::prob_q_from_rate_dt(total_rate, dt);
        let p_total = p_total.clamp(0.0, 1.0);
        let mut n_events = rng.binomial(n_src as u64, p_total);

        debug_assert!(n_events <= n_src as u64,
            "n_exit ({}) > n_src ({}) at source compartment {}",
            n_events, n_src, src_local);

        // Step 3: split total exits proportional to rates (pomp's inner loop)
        let n_competing = scratch.probs.len();
        let mut rate_remaining = total_rate;
        for (k, &(tr_idx, eff_rate)) in scratch.probs.iter().enumerate() {
            let count = if k == n_competing - 1 {
                // Last category gets the remainder (avoids rounding drift)
                n_events
            } else if n_events > 0 && rate_remaining > 0.0 {
                // pomp: if (rate[k] > p) p = rate[k]; trans[k] = rbinom(size, rate[k]/p)
                let p_split = (eff_rate / rate_remaining).clamp(0.0, 1.0);
                let c = rng.binomial(n_events, p_split);
                n_events -= c;
                rate_remaining -= eff_rate;
                c
            } else {
                0
            };
            for &(local, delta) in &model.transition_stoich[tr_idx] {
                scratch.pending_deltas.push((local, delta * count as i64));
            }
            flows[tr_idx] += count;
            scratch.handled[tr_idx] = true;
        }
    }

    // Inflows and ungrouped transitions
    for (i, &rate) in scratch.propensities.iter().enumerate() {
        if scratch.handled[i] || rate <= RATE_EPSILON { continue; }
        let mean = rate * dt;
        let count = match &scratch.draws[i] {
            ResolvedDraw::Poisson => rng.poisson(mean),
            ResolvedDraw::Deterministic => {
                let (count, next_carry) =
                    deterministic_step_count(determ_carry[i], rate, dt, None);
                determ_carry[i] = next_carry;
                count
            }
            ResolvedDraw::Overdispersed(sigma_sq) => {
                let (count, g) = rng.neg_binomial(mean, *sigma_sq, dt).map_err(|e| match e {
                    SimError::InvalidNoiseAllocation { reason, .. } => {
                        SimError::InvalidNoiseAllocation {
                            process: model.model.transitions[i].name.clone(),
                            reason,
                        }
                    }
                    other => other,
                })?;
                scratch.noise_drawn.push((i, g));
                count
            }
            ResolvedDraw::SharedOverdispersed(driver_idx) => {
                let g = scratch.gamma_used[*driver_idx];
                scratch.noise_drawn.push((i, g));
                rng.poisson(mean * g)
            }
        };
        for &(local, delta) in &model.transition_stoich[i] {
            scratch.pending_deltas.push((local, delta * count as i64));
        }
        flows[i] += count;
    }

    // The due batch for this substep was pre-populated in `scratch.effect_batch`
    // by the caller from the run's effect plan. Consumed by the event phases
    // (event_idx) here and the intervention stage (intervention_idx) below —
    // `step_one` never re-derives
    // due-ness.

    // Stages 1-3 of `docs/camdl-language-spec.md` §13.10, through
    // `effects::apply_event_phases`: the inflow phase (`add`) resolves against
    // the start-of-step snapshot; the advance hook adds the transition deltas
    // drawn above from that same snapshot; the drain-and-`set` phase resolves
    // against the resulting post-transition state (a draining event on a
    // transition's source moves a share of what survived the interval, and
    // cannot overdraw).
    //
    // The arena is `scratch.int_s` / `scratch.real_s`, which hold the
    // start-of-step snapshot on entry (copied at the top of this function;
    // `counts` is untouched since). The inflow and transition deltas are both
    // computed from the snapshot and summed into the state before the drain
    // phase reads it; integer addition makes the order of that sum irrelevant.
    //
    // A compartment negative after the transition draws is reported here,
    // before the drain phase can touch it; a compartment the effect stages
    // leave negative is reported by the scan below, as `InterventionNegative`.
    //
    // The transition draws cannot make a compartment negative: each source's
    // exits are bounded by its count, each exit removes one member of one
    // source (`validate_single_source_transitions`,
    // `validate_unit_source_consumption`), and every other delta is an inflow.
    // A compartment negative when the step began was refused at the top of
    // this function (`InitialState` / `InitialStateDrawn`), so a negative here
    // is a simulator bug (`SimulatorInvariant`, which stops the run and is
    // never a −∞ weight).
    {
        let pending = &scratch.pending_deltas;
        let at_step_start: &[i64] = counts;
        let mut arena = crate::effects::DiscreteArena {
            int: &mut scratch.int_s,
            real: &mut scratch.real_s,
            deltas: &mut scratch.event_deltas,
        };
        let mut advance = |a: &mut crate::effects::DiscreteArena<'_>| {
            for &(local, delta) in pending {
                a.int.counts[local] += delta;
            }
            match negative_count(&a.int.counts, bal_idx) {
                None => Ok(()),
                Some((i, c)) => Err(SimError::SimulatorInvariant {
                    what: format!(
                        "the transition stage left compartment '{}' at {c} (it held {} \
                         when the step began); no transition may remove more than its \
                         source holds",
                        model.int_compartment_name(i),
                        at_step_start[i],
                    ),
                    t: t + dt,
                }),
            }
        };
        crate::effects::apply_event_phases(
            model, &scratch.effect_batch.event_idx, &mut arena, params, t + dt, dt,
            Some(&mut advance),
        )?;
    }
    counts.copy_from_slice(&scratch.int_s.counts);

    // Per-substep trace (CAMDL_TRACE_STEPS=1)
    crate::trace::step(model, t + dt, counts, flows, &scratch.propensities);

    // A compartment the inflow or drain-and-`set` event phase left negative —
    // a `set` to a negative value, say. Coincident drains that could overdraw
    // are refused before they apply (`effects::refuse_overdrawing_drains`), and
    // the transition draws were scanned in the advance hook above, so what
    // reaches here is a configuration error: `InterventionNegative`, as on the
    // ODE and Gillespie.
    // The balance target is exempt: its negativity is a separate signal
    // (constraint-expression-yielded-negative) handled by the balance stage.
    first_negative(model, counts, bal_idx, t + dt, NegativeCountCause::InterventionNegative)?;

    // Interventions (stage 4 of §13.10) then balance (stage 5) on the current
    // post-advance state, in that fixed order. `scratch.int_s` starts ==
    // `counts`, so the intervention reads the post-advance state and the
    // balance reads the post-intervention state.
    scratch.int_s.counts.copy_from_slice(counts);
    crate::lifecycle::apply_post_advance(
        model, &scratch.effect_batch.intervention_idx, &mut scratch.int_s,
        &mut scratch.real_s, params, t + dt, dt, model.balance.as_ref(),
    )?;
    counts.copy_from_slice(&scratch.int_s.counts);

    // Write back real-compartment mutations from apply_post_advance (e.g.
    // `set()`/`transfer()`/`add()` interventions targeting a real reservoir).
    // Without this copy they would stay in scratch.real_s and the run's `real`
    // would never see them, so real-compartment interventions would be
    // silently ignored on the chain-binomial backend.
    real.values.copy_from_slice(&scratch.real_s.values);

    Ok(())
}
