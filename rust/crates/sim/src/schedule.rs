//! The run's timeline: one `Schedule` that answers "where does the integrator
//! stop next, and what is due there" for every stepping idiom.
//!
//!   - **snap** (chain-binomial forward, PGAS): a full `dt` every substep, never
//!     clipped to an output or effect time; outputs are emitted at grid times.
//!   - **exact** (ODE, the inference filters): the step is clipped so the
//!     integrator lands exactly on each output, effect and observation boundary.
//!   - **clip** (Gillespie): a proposed exponential time is clipped back to the
//!     next boundary.
//!
//! When an effect fires is not decided here: it is the run's
//! [`EffectPlan`](crate::effect_plan::EffectPlan), on the backend's clock. The
//! exact and clip idioms hand the schedule the plan's firing instants as their
//! effect boundaries and apply the plan's batch at each landing
//! ([`Schedule::arrive`], [`Schedule::substeps`]); the snap idiom fires the
//! plan's batch for each substep inside `step_one` and reads no effect cursor.
//!
//! ## The common-random-numbers invariant
//!
//! `Schedule` is immutable and `Sync`; the per-particle [`Cursor`] is `Copy`.
//! [`Schedule::next_boundary`] is a pure function of `(Schedule, cursor, t)` with
//! no interior mutability, so N particles in a parallel swarm walk an identically
//! ordered boundary sequence. Paired-seed (common random numbers, CRN) coupling
//! depends on this, and a shared mutable cursor would break it without failing
//! any golden whose boundaries all lie on the grid. Pinned by
//! [`tests::n_cursors_identical_sequence`].

use crate::boundary_times::{EffectTimes, ObsTimes, OutputTimes};
use crate::error::SimError;
use smallvec::SmallVec;

/// Why the integrator stops at a [`TimelineStop`]. One stop can carry several
/// reasons, for example an output time that is also an observation and a
/// scheduled-effect boundary; [`Schedule::arrive`] handles them in one fixed
/// order for every exact backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// A trajectory snapshot is due here ([`Schedule::output_times`]).
    Output,
    /// A scheduled effect (an intervention or an event) fires here
    /// ([`Schedule::effect_times`]).
    ScheduledEffect,
    /// An inference filter scores the likelihood here ([`Schedule::obs_times`]).
    Observation,
    /// The run window terminates here (`t_end`).
    End,
}

/// The next boundary the integrator must land on, and every reason it stops
/// there. Returned by [`Schedule::next_stop`]: `t = min(t_end, next_output,
/// next_effect, next_obs)`, and `reasons` lists each kind whose own next time
/// equals that `t` within the schedule's tolerances.
#[derive(Clone, Debug, PartialEq)]
pub struct TimelineStop {
    pub t: f64,
    pub reasons: SmallVec<[StopReason; 4]>,
}

impl TimelineStop {
    /// Whether `reason` is one of this stop's reasons. [`Schedule::arrive`] and
    /// the backends read reasons through `has` and `is_end`, never by position,
    /// so the order of `reasons` carries no meaning and the application order
    /// (effects before output) is fixed by `arrive`.
    pub fn has(&self, reason: StopReason) -> bool {
        self.reasons.contains(&reason)
    }

    /// Whether this stop is the run-end boundary (`t == t_end`). The driver
    /// records any coincident output first, then breaks on `End`.
    pub fn is_end(&self) -> bool {
        self.has(StopReason::End)
    }
}

/// The interventions and events due at one substep, split by the lifecycle
/// stage at which each fires. Indices are into `model.model.interventions`, in
/// declaration order. Filled from a plan batch by
/// [`crate::effects::split_due_batch`].
///
/// - `event_idx`: entries of `events {}` (kind `Event`). They fire with the
///   step's transition draw: `effects::apply_event_phases` resolves their
///   inflows against the start-of-step snapshot and their transfers and `set`s
///   against the post-transition state.
/// - `intervention_idx`: entries of `interventions {}`. They fire after the
///   advance and the events, applied one after another on the resulting state
///   (`lifecycle::apply_post_advance`).
///
/// The caller owns the batch and reuses it across substeps (the inference hot
/// path fills one per particle per substep); [`EffectBatch::clear`] resets it
/// without freeing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EffectBatch {
    pub event_idx: SmallVec<[usize; 4]>,
    pub intervention_idx: SmallVec<[usize; 4]>,
}

impl EffectBatch {
    /// Reset both index lists without releasing capacity, for reuse across
    /// substeps.
    pub fn clear(&mut self) {
        self.event_idx.clear();
        self.intervention_idx.clear();
    }

    /// Whether no intervention or event is due (the common off-step case).
    pub fn is_empty(&self) -> bool {
        self.event_idx.is_empty() && self.intervention_idx.is_empty()
    }
}

/// How a fixed-step driver maps off-grid output/effect times onto its `dt` grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepPolicy {
    /// chain_binomial: step a full `dt` every substep, never clipping to land on
    /// an output/effect time. Outputs are emitted at grid points; effects fire
    /// on the step the effect plan keys them to.
    Snap,
    /// ode: clip the step so the integrator lands exactly on the next
    /// output, effect or observation boundary. Also the policy of Gillespie's
    /// schedule and of the inference filters, which run chain-binomial's
    /// `step_one` under it.
    Exact,
}

/// One particle's position in a shared [`Schedule`]: the index of its next
/// unconsumed output, effect and observation time. `Copy`, so each particle
/// holds its own and the schedule is never mutated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    pub output_idx: usize,
    pub effect_idx: usize,
    pub obs_idx: usize,
}

/// The relative coincidence tolerance on the output-time axis; see
/// [`output_tol`], the only place it is read.
///
/// This module defines the time tolerances (`OUTPUT_EPS`, [`EFFECT_EPS`],
/// [`GRID_TOL`], [`MIN_STEP_EPS`]), each named by what its comparison means.
/// `chain_binomial::RATE_EPSILON` has the value of `MIN_STEP_EPS` but is a
/// floor on a rate, not on a time step; the two are not interchangeable.
const OUTPUT_EPS: f64 = 1e-12;

/// How far apart two computations of one output time at magnitude `t` may be
/// and still name the same instant: `OUTPUT_EPS · max(1, |t|)`. Every "has
/// this output time been reached", "is this the output at `T*`" and "is this
/// output or emitted-observation time inside the horizon" comparison adds
/// this, so the code that enumerates the recording axis, the code that
/// enumerates the observation-emit axis (`obs_schedule_times` in the CLI) and
/// the code that emits along them agree at the boundary.
///
/// It is relative because the rounding error of a time is: one ulp of `t` lies
/// between `|t|·2^-53` and `|t|·2^-52`, so an absolute `1e-12` falls below one
/// ulp above `2^13 = 8192`, and there a `T* − 2·eps` re-seat rounds back to
/// `T*`. For `|t| ≥ 1`, `1e-12·|t|` is 4500 to 9000 ulps: far above the error of
/// a time computed by a few roundings, far below any real spacing between
/// outputs. The floor of 1 keeps the tolerance at `1e-12` for
/// `|t| ≤ 1`.
pub fn output_tol(t: f64) -> f64 {
    OUTPUT_EPS * t.abs().max(1.0)
}
/// Absolute tolerance for "an effect or observation time has been reached": it
/// is due at `t` when `next_effect <= t + EFFECT_EPS`. The effect plan also
/// treats fire times within `EFFECT_EPS` of one another as one instant.
pub const EFFECT_EPS: f64 = 1e-10;
/// Relative tolerance on the `dt` grid anchored at `t_start`, in units of `dt`:
/// a time `t` is on the grid when `(t - t_start)/dt` is within `GRID_TOL` of an
/// integer, and the grid key of an effect time adds it before flooring so a
/// float-rounded tie still goes to the later step. `1e-9` matches the relative
/// slack on the `Recurring` loop bound in `intervention_fire_times`
/// (`period * 1e-9`); it is tight enough to catch a genuine off-grid time (one
/// at `t_start + k·dt + dt/2`) and loose enough not to flag a float-rounded
/// on-grid one.
pub const GRID_TOL: f64 = 1e-9;
/// Step floor: a remaining gap this small means the integrator has arrived at
/// the boundary, so the caller dispatches what is due instead of stepping. A
/// different test from the due tolerances `output_tol` and [`EFFECT_EPS`]. Read
/// by the ODE `h_max` arrival test, the chain-binomial loop break, the Gillespie
/// RK4 skip and the end of a [`Substeps`] window.
pub const MIN_STEP_EPS: f64 = 1e-15;

/// One run's boundary times (output, effect, observation) with its `dt`,
/// `t_end` and step policy. Immutable and `Sync`, shared by every particle; each
/// particle's [`Cursor`] walks it. The times arrive already sorted (see
/// [`Schedule::new`]). See the module header for the invariant.
#[derive(Clone, Debug)]
pub struct Schedule {
    dt: f64,
    t_end: f64,
    policy: StepPolicy,
    /// Sorted, ascending. Output snapshot times within `[t_start, t_end]`.
    output_times: Vec<f64>,
    /// Sorted, ascending. Scheduled effect (intervention / always-active event)
    /// boundary times.
    effect_times: Vec<f64>,
    /// Sorted, ascending. Observation times: the boundaries the inference
    /// drivers step exactly to and score the likelihood at. Empty for the
    /// forward backends, where `next_obs` is `∞` and never the minimum.
    /// Populated by [`Schedule::with_obs`].
    obs_times: Vec<f64>,
}

impl Schedule {
    /// The untyped constructor: the integrator `dt`, the run's `t_end`, the
    /// policy, and the output and effect time vectors. The producers sort the
    /// times ascending; only a `debug_assert!` checks it here. Observation
    /// boundaries start empty; [`Schedule::with_obs`] adds them.
    ///
    /// Crate-internal because a caller here picks the `StepPolicy` and the order
    /// of two `Vec<f64>` arguments by hand, and a swap compiles. The typed mode
    /// constructors ([`Schedule::exact_forward`],
    /// [`snap_forward`](Schedule::snap_forward),
    /// [`ssa_forward`](Schedule::ssa_forward),
    /// [`exact_inference`](Schedule::exact_inference)) fix both. PGAS's exact
    /// substep-grid builder calls this directly, with no output or effect times.
    pub(crate) fn new(
        dt: f64,
        t_end: f64,
        policy: StepPolicy,
        output_times: Vec<f64>,
        effect_times: Vec<f64>,
    ) -> Self {
        debug_assert!(output_times.windows(2).all(|w| w[0] <= w[1]), "output_times not sorted");
        debug_assert!(effect_times.windows(2).all(|w| w[0] <= w[1]), "effect_times not sorted");
        Schedule { dt, t_end, policy, output_times, effect_times, obs_times: Vec::new() }
    }

    /// Attaches observation boundaries (sorted ascending; only a `debug_assert!`
    /// checks it). Under `Exact` they enter the boundary minimum, so the
    /// inference drivers step exactly to each and score there. Crate-internal:
    /// inference paths reach it through [`Schedule::exact_inference`] and PGAS's
    /// substep-grid builder.
    pub(crate) fn with_obs(mut self, obs_times: Vec<f64>) -> Self {
        debug_assert!(obs_times.windows(2).all(|w| w[0] <= w[1]), "obs_times not sorted");
        self.obs_times = obs_times;
        self
    }

    /// The forward ODE schedule: the stepper lands on each output and effect
    /// boundary. Named by mode so the caller never selects a `StepPolicy` by
    /// hand, and typed by role so the two boundary lists cannot be swapped. The
    /// role wrappers are unwrapped here, so the hot loop sees only `Vec<f64>`.
    pub fn exact_forward(dt: f64, t_end: f64, output: OutputTimes, effects: EffectTimes) -> Self {
        Self::new(dt, t_end, StepPolicy::Exact, output.into_vec(), effects.into_vec())
    }

    /// The forward chain-binomial schedule: a full `dt` per substep. Effects fire
    /// in the kernel from the effect plan's per-substep batch, not on boundary
    /// landings; under `Snap`, [`Schedule::substep`] never clips to an effect
    /// time.
    pub fn snap_forward(dt: f64, t_end: f64, output: OutputTimes, effects: EffectTimes) -> Self {
        Self::new(dt, t_end, StepPolicy::Snap, output.into_vec(), effects.into_vec())
    }

    /// The forward Gillespie (stochastic simulation algorithm, SSA) schedule.
    /// Gillespie has no step of its own, so `iv_resolution_dt` fills the `dt`
    /// slot; boundaries are clipped exactly, so the policy is `Exact`.
    pub fn ssa_forward(iv_resolution_dt: f64, t_end: f64, output: OutputTimes, effects: EffectTimes) -> Self {
        Self::new(iv_resolution_dt, t_end, StepPolicy::Exact, output.into_vec(), effects.into_vec())
    }

    /// The schedule of the bootstrap particle filter and IF2: no output
    /// snapshots (inference scores observations and records no trajectory),
    /// effect boundaries from `effects`, observation boundaries from `obs`.
    /// Called by [`crate::intervention::ExactInferenceTimeline::build`],
    /// which runs the exact-inference guards first.
    pub fn exact_inference(dt: f64, t_end: f64, effects: EffectTimes, obs: ObsTimes) -> Self {
        Self::new(dt, t_end, StepPolicy::Exact, Vec::new(), effects.into_vec())
            .with_obs(obs.into_vec())
    }

    fn next_output(&self, cursor: &Cursor) -> f64 {
        self.output_times.get(cursor.output_idx).copied().unwrap_or(f64::INFINITY)
    }

    fn next_effect(&self, cursor: &Cursor) -> f64 {
        self.effect_times.get(cursor.effect_idx).copied().unwrap_or(f64::INFINITY)
    }

    fn next_obs(&self, cursor: &Cursor) -> f64 {
        self.obs_times.get(cursor.obs_idx).copied().unwrap_or(f64::INFINITY)
    }

    /// The substep size to advance from `t`: `dt.min(boundary - t)`, never
    /// `(t + dt).min(boundary) - t`. The two are equal in exact arithmetic but
    /// differ in the last bit for large fractional `t` (`(t + dt) - t != dt` once
    /// `t` is large relative to `dt`). The forward integer-count draws are
    /// insensitive to that ulp, but the chain-binomial transition density PGAS
    /// evaluates (`shape = dt/σ²`) is continuous in `dt`, so the inference
    /// log-likelihood would move. Returning the step size directly keeps every
    /// consumer bit-exact for all `t`.
    ///
    /// Pure in `(self, cursor, t)`: the cursor is not advanced here. Returns
    /// `None` once `t >= t_end`.
    ///
    /// - `Exact`: clip to the next boundary,
    ///   `dt.min(min(t_end, next_output, next_effect, next_obs) - t)`. A zero or
    ///   negative result means `t` is already at a boundary, which the caller
    ///   handles without stepping.
    /// - `Snap`: never clip to an output or effect, `dt.min(t_end - t)`.
    pub fn substep(&self, cursor: &Cursor, t: f64) -> Option<f64> {
        // Exactly `dt.min(next_boundary - t)`; see [`Schedule::next_boundary`]
        // for the raw landing target. Pinned by `next_boundary_agrees_with_substep`.
        self.next_boundary(cursor, t).map(|boundary| self.dt.min(boundary - t))
    }

    /// The next boundary time the integrator must stop on under this policy,
    /// before the per-step `dt` clip. `Exact`: the minimum of `t_end`,
    /// `next_output`, `next_effect` and `next_obs`. `Snap`: `t_end` (effects fire
    /// inside the step, from the effect plan). `None` once `t >= t_end`.
    ///
    /// Helper for [`Schedule::substep`]. The ODE and Gillespie backends reach the
    /// same minimum through [`Schedule::next_stop`], which also gives the
    /// reasons; the ODE stepper takes `h_max = stop.t - t`. Pure in
    /// `(self, cursor, t)`.
    fn next_boundary(&self, cursor: &Cursor, t: f64) -> Option<f64> {
        if t >= self.t_end {
            return None;
        }
        Some(match self.policy {
            StepPolicy::Exact => self
                .t_end
                .min(self.next_output(cursor))
                .min(self.next_effect(cursor))
                .min(self.next_obs(cursor)),
            StepPolicy::Snap => self.t_end,
        })
    }

    /// The next boundary the integrator must stop on, and every reason it stops
    /// there. `t = min(t_end, next_output, next_effect, next_obs)` for the
    /// cursor, whatever the policy; `reasons` lists each kind whose next time
    /// equals that `t` within the schedule's tolerances, so one stop can be
    /// `Output`, `ScheduledEffect` and `Observation` at once, and is `End`
    /// whenever the stop is within `output_tol(t_end)` of `t_end`. Returns `None`
    /// once `t` is past `t_end` by more than `output_tol(t_end)`.
    ///
    /// The time `t` is read only for that `None` test. An effect due exactly at
    /// `t` with the cursor still on it is reported, not skipped (no `> t`
    /// filter as in [`Schedule::clip`]), because the consumer,
    /// [`Schedule::arrive`], applies and passes it in one step.
    ///
    /// Pure in `(self, cursor, t)`; the cursor advances in `arrive` (effects and
    /// outputs) and through [`Cursor::pass_obs`] (observations). The reasons
    /// use the same `output_tol` and `EFFECT_EPS` tests as `output_due_at` and
    /// `effect_due_at`, so "is this kind a reason for the stop" agrees with "is
    /// this kind due at the landing".
    pub fn next_stop(&self, cursor: &Cursor, t: f64) -> Option<TimelineStop> {
        if t > self.t_end + output_tol(self.t_end) {
            return None;
        }
        let next_out = self.next_output(cursor);
        let next_eff = self.next_effect(cursor);
        let next_obs = self.next_obs(cursor);
        let stop_t = self.t_end.min(next_out).min(next_eff).min(next_obs);

        let mut reasons: SmallVec<[StopReason; 4]> = SmallVec::new();
        // Canonical reason order: Output, ScheduledEffect, Observation, End.
        if next_out <= stop_t + output_tol(stop_t) {
            reasons.push(StopReason::Output);
        }
        if next_eff <= stop_t + EFFECT_EPS {
            reasons.push(StopReason::ScheduledEffect);
        }
        if next_obs <= stop_t + EFFECT_EPS {
            reasons.push(StopReason::Observation);
        }
        if stop_t >= self.t_end - output_tol(self.t_end) {
            reasons.push(StopReason::End);
        }
        Some(TimelineStop { t: stop_t, reasons })
    }

    /// Gillespie's query: the process proposes `t_proposed` (drawn exponential)
    /// from the current time `t`; the schedule clips it back to the nearest
    /// boundary if one falls before it, else passes it through. The boundary is
    /// `min(t_end, next_output, next_effect-strictly-after-t)`.
    ///
    /// The `> t` filter applies to the effect and not the output: an effect
    /// exactly at `t` has already been applied this iteration and must not fire
    /// again, whereas an output exactly at `t` is still to be recorded. The
    /// asymmetry is observable only when a reaction lands exactly on a boundary
    /// time. Returns the clipped time and whether it hit a boundary (as opposed
    /// to a reaction firing at `t_proposed`).
    pub fn clip(&self, cursor: &Cursor, t: f64, t_proposed: f64) -> ClipResult {
        let eff = self.effect_time(cursor).filter(|&e| e > t).unwrap_or(f64::INFINITY);
        let boundary = self.t_end.min(self.next_output(cursor)).min(eff);
        if boundary < t_proposed {
            ClipResult { t: boundary, hit_boundary: true }
        } else {
            ClipResult { t: t_proposed, hit_boundary: false }
        }
    }

    /// Whether an output is due at `t` for `cursor` (the `<= t + output_tol(t)` test).
    pub fn output_due_at(&self, cursor: &Cursor, t: f64) -> bool {
        self.next_output(cursor) <= t + output_tol(t)
    }

    /// Whether an effect is due at `t` for `cursor` (the `<= t + EFFECT_EPS` test).
    /// Private to the primitives that apply effects (`arrive`, `Substeps`), so a
    /// backend cannot assemble its own effect loop from it.
    fn effect_due_at(&self, cursor: &Cursor, t: f64) -> bool {
        self.next_effect(cursor) <= t + EFFECT_EPS
    }

    /// The current (next un-emitted) output time for `cursor`, or `None` past the
    /// end. Read only by `drain_outputs`.
    fn output_time(&self, cursor: &Cursor) -> Option<f64> {
        self.output_times.get(cursor.output_idx).copied()
    }

    /// The current (next un-applied) effect time for `cursor`, or `None` past the
    /// end. Read by `clip` and by `Substeps` (the re-anchor at the exact effect
    /// time).
    fn effect_time(&self, cursor: &Cursor) -> Option<f64> {
        self.effect_times.get(cursor.effect_idx).copied()
    }

    /// The current (next un-scored) observation time for `cursor`, or `None` past
    /// the end. The inference driver steps exactly to this and scores there.
    pub fn obs_time(&self, cursor: &Cursor) -> Option<f64> {
        self.obs_times.get(cursor.obs_idx).copied()
    }

    pub fn t_end(&self) -> f64 {
        self.t_end
    }

    /// The start time of the `s`-th substep within a window beginning at
    /// `window_start`: `window_start + s*dt`, the time passed to rate and forcing
    /// evaluation. Computed by multiplication (one rounding, O(1) error), not by
    /// accumulation (`t += dt`, error growing with `s`), so the same model samples
    /// time-inhomogeneous forcing at identical times in the forward simulator and
    /// in PGAS, whose grid is `t_start + s*dt`. Snap steppers anchor
    /// `window_start = t_start` (the global grid); exact steppers re-anchor
    /// `window_start` at each boundary they clip to.
    /// See docs/dev/proposals/2026-06-05-substep-time-sdt-convention.md.
    pub fn substep_time(&self, window_start: f64, s: u64) -> f64 {
        window_start + s as f64 * self.dt
    }

    /// The substep walk a fixed-step inference filter performs within one
    /// observation window: starting from `t_start`, yields `(t0, step_dt,
    /// fired_effect)` for each substep up to the observation `cursor` points at.
    /// The step size is [`Schedule::substep`]; `t0` is
    /// `substep_time(window_start, s)`, re-anchored at each effect landing, so
    /// it does not drift.
    ///
    /// The bootstrap particle filter, IF2 and PGAS's exact substep grid all walk
    /// their windows with this iterator. Each keeps its own loop body (killing a
    /// particle on a recoverable error, the IF2 θ-perturbation, materializing the
    /// PGAS grid), because those differ; only the walk is shared. `cursor` is
    /// taken by value (`Copy`): the iterator walks within the window the caller
    /// positioned it at and never mutates the caller's cursor, so N particles see
    /// an identical boundary sequence.
    pub fn substeps(&self, cursor: Cursor, t_start: f64) -> Substeps<'_> {
        Substeps { schedule: self, cursor, window_start: t_start, s: 0 }
    }

    /// The time the observation window ending at `cursor`'s current obs reaches
    /// when walked from `t_start`: where [`Schedule::substeps`] leaves the clock.
    /// The filters advance their single-threaded reference `t` to the window end
    /// after the parallel per-particle walk. Computing it from the same iterator
    /// makes it bit-identical to where each particle's walk ended. Returns
    /// `t_start` for an empty window (no substep due).
    pub fn window_end(&self, cursor: Cursor, t_start: f64) -> f64 {
        self.substeps(cursor, t_start).last().map_or(t_start, |(t0, step_dt, _)| t0 + step_dt)
    }

    /// The effect-cursor position for a window beginning at `t`: the number of
    /// effect boundaries already fired by `t` (those `<= t + EFFECT_EPS`). The
    /// inference filters position each observation window's `Cursor.effect_idx`
    /// here, so the monotone scheduled-effect cursor carries correctly across
    /// windows (effects coincident with a previous window's closing obs counted
    /// as already fired). `effect_times` is sorted, so this is a partition point.
    pub fn effect_idx_at(&self, t: f64) -> usize {
        self.effect_times.partition_point(|&e| e <= t + EFFECT_EPS)
    }

    /// Emit a snapshot at every output time due at or before `until`, advancing
    /// the output cursor. `record(ot)` builds + pushes the per-backend snapshot at
    /// output time `ot`, the part that differs across backends (integer counts
    /// or the ODE's `f64` state). Pass `until = t` for the drain inside the step
    /// loop and `until = f64::INFINITY` for the final flush of every remaining
    /// output time. An output is due when `ot <= until + output_tol(until)`.
    pub fn drain_outputs(&self, cursor: &mut Cursor, until: f64, mut record: impl FnMut(f64)) {
        while let Some(ot) = self.output_time(cursor) {
            if ot > until + output_tol(until) {
                break;
            }
            record(ot);
            cursor.pass_output();
        }
    }

    /// Applies everything due at a [`TimelineStop`] landed at time `t`, and
    /// advances the cursor past every consumed boundary. The ODE and Gillespie
    /// backends dispatch every boundary through it, so they apply effects and
    /// record outputs in the same order. A backend that dispatched by hand could
    /// leave its output cursor behind, and time would run backward in the
    /// recorded trajectory.
    ///
    /// The order is fixed here, not by the caller or the order of `stop.reasons`:
    ///
    /// 1. Effects before output, so a snapshot recorded at this boundary shows
    ///    the post-effect state on every backend.
    /// 2. Every effect boundary due at `t`, each once: the batch of each effect
    ///    boundary within `EFFECT_EPS` of `t` is applied in turn
    ///    (`apply_effects(state, t, effect_idx)`) and passed. The boundaries are
    ///    an [`EffectPlan`](crate::effect_plan::EffectPlan)'s firing instants,
    ///    which are distinct, so this is normally one batch; a landing that also
    ///    reaches the next instant within the tolerance still applies each batch
    ///    once.
    /// 3. All coincident outputs: `drain_outputs` records every output due at
    ///    `t`, including one at `t_end`. The caller checks
    ///    [`TimelineStop::is_end`] after `arrive` returns, so the terminal output
    ///    is recorded before the loop breaks.
    ///
    /// The two per-backend operations are closures over the caller's `state`,
    /// which is passed through rather than captured: both closures mutate it,
    /// and two closures cannot each capture `&mut state`, so `arrive` holds the
    /// one `&mut` and hands it to each in turn.
    /// - `apply_effects(state, t, effect_idx)` fires the batch of effect boundary
    ///   `effect_idx`, an index into the plan the schedule was built from. It may
    ///   fail (for example on a negative count); the error is returned before
    ///   any output is recorded and with the cursor still on that boundary.
    /// - `record(state, ot)` builds and pushes the snapshot at output time `ot`.
    ///
    /// The only mutation of schedule state is the cursor advance, so N
    /// particles passing the same reasons advance identically.
    pub fn arrive<S>(
        &self,
        cursor: &mut Cursor,
        stop: &TimelineStop,
        t: f64,
        state: &mut S,
        mut apply_effects: impl FnMut(&mut S, f64, usize) -> Result<(), SimError>,
        mut record: impl FnMut(&mut S, f64),
    ) -> Result<(), SimError> {
        if stop.has(StopReason::ScheduledEffect) {
            // Apply and pass every boundary within EFFECT_EPS of `t`. This
            // passes the effect that made this a ScheduledEffect stop, so the
            // caller's loop does not stall on it.
            while self.effect_due_at(cursor, t) {
                apply_effects(state, t, cursor.effect_idx)?;
                cursor.pass_effect();
            }
        }
        self.drain_outputs(cursor, t, |ot| record(state, ot));
        Ok(())
    }
}

/// Iterator over one observation window's substeps; see [`Schedule::substeps`].
/// Yields `(t0, step_dt, fired_effect)`, terminating at the cursor's current
/// observation boundary (where the clipped step shrinks to [`MIN_STEP_EPS`]).
/// `fired_effect` is `Some(effect_idx)` when this substep lands on a
/// scheduled-effect boundary; the caller fires the effect plan's
/// `batch(effect_idx)` there.
///
/// `t0 = substep_time(window_start, s)` (one multiply, O(1) rounding), not an
/// accumulation (`t += step_dt`, error growing with `s`). `window_start`
/// re-anchors to the exact time of each effect boundary the walk lands on (and
/// is the window's `t_start` at construction); `s` is the index since the
/// anchor. PGAS materializes its exact substep grid with this iterator
/// ([`crate::inference::pgas`]), so the bootstrap filter and IF2 proposals and
/// the PGAS transition density sample time-inhomogeneous forcing at identical
/// times. See docs/dev/proposals/2026-06-05-substep-time-sdt-convention.md.
pub struct Substeps<'a> {
    schedule: &'a Schedule,
    cursor: Cursor,
    window_start: f64,
    s: u64,
}

impl Iterator for Substeps<'_> {
    type Item = (f64, f64, Option<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        let t0 = self.schedule.substep_time(self.window_start, self.s);
        // The window ends when the clipped step shrinks to MIN_STEP_EPS, that
        // is, when `t0` has reached the observation the cursor points at. The
        // filters and the PGAS grid all end their windows through this test, so
        // they end them identically.
        let step_dt = match self.schedule.substep(&self.cursor, t0) {
            Some(d) if d > MIN_STEP_EPS => d,
            _ => return None,
        };
        let t_next = t0 + step_dt;
        // If this substep landed on a scheduled-effect boundary: report its
        // effect_idx (so the caller fires the due batch), pass the effect
        // cursor so the next substep is clipped to the following boundary, and
        // re-anchor the clock at the schedule's exact effect time (`t_next` may
        // be an ulp off). Without the pass, every later step would be clipped to
        // this same boundary and the walk would stall on zero-length substeps.
        let fired = if self.schedule.effect_due_at(&self.cursor, t_next) {
            let eff_t = self.schedule.effect_time(&self.cursor).expect("effect due ⇒ present");
            let idx = self.cursor.effect_idx;
            self.cursor.pass_effect();
            self.window_start = eff_t;
            self.s = 0;
            Some(idx)
        } else {
            self.s += 1;
            None
        };
        Some((t0, step_dt, fired))
    }
}

impl Cursor {
    /// Advance past the current output (after the backend has recorded it).
    pub fn pass_output(&mut self) {
        self.output_idx += 1;
    }

    /// Advance past the current effect. Private: only `arrive` and the
    /// `Substeps` walk advance the effect cursor, together with applying the
    /// effect, so a backend cannot pass an effect without firing it.
    fn pass_effect(&mut self) {
        self.effect_idx += 1;
    }

    /// Advance past the current observation (after the inference driver scored it).
    pub fn pass_obs(&mut self) {
        self.obs_idx += 1;
    }
}

/// Result of [`Schedule::clip`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipResult {
    pub t: f64,
    pub hit_boundary: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(dt: f64, t_end: f64, out: Vec<f64>, eff: Vec<f64>) -> Schedule {
        Schedule::new(dt, t_end, StepPolicy::Exact, out, eff)
    }
    fn snap(dt: f64, t_end: f64, out: Vec<f64>, eff: Vec<f64>) -> Schedule {
        Schedule::new(dt, t_end, StepPolicy::Snap, out, eff)
    }

    /// gh#964: at every magnitude the tolerance spans many ulps of `t`, so a
    /// time that is one or two roundings away from an output time still matches
    /// it. An absolute 1e-12 is below one ulp above 2^13.
    #[test]
    fn output_tol_exceeds_an_ulp_at_every_magnitude() {
        for t in [0.0, 1.0, 8191.0, 8192.0, 8196.0, 2f64.powi(20), 2f64.powi(30), -8196.0] {
            let ulp = f64::from_bits(t.abs().max(1.0).to_bits() + 1) - t.abs().max(1.0);
            assert!(output_tol(t) >= 1000.0 * ulp, "t={t}: tol {} vs ulp {ulp}", output_tol(t));
        }
        assert_eq!(output_tol(0.5), 1e-12, "floored at 1e-12 for |t| <= 1");
        let t_star = std::hint::black_box(8196.0_f64);
        assert_eq!(t_star - 2.0 * 1e-12 + 1e-12, t_star,
            "precondition: the absolute re-seat rounds back to T* above 2^13");
    }

    /// gh#964: the start-from-state re-seat (drain to `T* − 2·output_tol(T*)`,
    /// then require the output at T* to be due) accepts an on-grid T* at 2^13,
    /// 2^20 and 2^30, and rejects a T* a quarter-step off the grid at each.
    /// This is the composition `chain_binomial` performs on resume.
    #[test]
    fn resume_reseat_accepts_on_grid_and_rejects_off_grid_at_large_t() {
        for base in [2f64.powi(13), 2f64.powi(20), 2f64.powi(30)] {
            // A weekly grid from below `base`, enumerated by accumulation as
            // `output::output_times` does.
            let mut out = Vec::new();
            let mut t = base - 28.0;
            while t <= base + 28.0 {
                out.push(t);
                t += 7.0;
            }
            let s = snap(0.25, base + 28.0, out, vec![]);
            let reseat = |t_star: f64| {
                let mut cur = Cursor::default();
                s.drain_outputs(&mut cur, t_star - 2.0 * output_tol(t_star), |_| {});
                s.output_due_at(&cur, t_star)
            };
            assert!(reseat(base), "T* = {base} is on the grid and must be accepted");
            assert!(reseat(base + 7.0), "T* = {} is on the grid", base + 7.0);
            assert!(!reseat(base + 0.25), "T* = {} is off the grid", base + 0.25);
            assert!(!reseat(base - 0.25), "T* = {} is off the grid", base - 0.25);
        }
    }

    /// gh#606: the recording axis (`output::output_times`) and the observation
    /// axis (`obs_schedule_times` in the CLI) confine to the horizon with the
    /// same `t <= t_end + output_tol(t_end)` test. A step of 0.1 accumulated
    /// 7418 times lands at 741.8 + 1.0e-10: the old recording-axis bound
    /// (`t_end + step·1e-9`) dropped that terminal point while the old
    /// observation-axis bound (`t_end + 1e-9`) kept it, so an observation at
    /// t_end had no recorded row.
    #[test]
    fn output_axis_keeps_an_accumulated_terminal_point() {
        let sched = ir::model::OutputSchedule::Regular(ir::model::RegularOutputSchedule {
            start: 0.0,
            step: 0.1,
        });
        let times = crate::output::output_times(&sched, 741.8);
        assert_eq!(times.len(), 7419, "0, 0.1, ..., 741.8");
        let last = *times.last().unwrap();
        assert!(last - 741.8 > 1e-10, "precondition: drift past 1e-10, got {last}");
    }

    /// Walk the whole schedule into a sequence of substep sizes (bit-exact),
    /// draining cursors exactly as a backend would.
    fn walk(s: &Schedule) -> Vec<u64> {
        let mut cur = Cursor::default();
        let mut t = 0.0_f64;
        let mut seq = Vec::new();
        let mut guard = 0;
        while let Some(step_dt) = s.substep(&cur, t) {
            seq.push(step_dt.to_bits());
            t += step_dt;
            // Drain what is due at the new t, as a backend does.
            while s.output_due_at(&cur, t) {
                cur.pass_output();
            }
            while s.effect_due_at(&cur, t) {
                cur.pass_effect();
            }
            guard += 1;
            assert!(guard < 100_000, "walk did not terminate");
        }
        seq
    }

    #[test]
    fn exact_clips_to_off_grid_effect() {
        // off_grid_intervention: cull at t=2.5, dt=1, t_end=5. Exact lands on 2.5.
        let s = exact(1.0, 5.0, vec![], vec![2.5]);
        let cur = Cursor::default();
        // First step from 0 → full dt (no boundary inside (0,1]).
        assert_eq!(s.substep(&cur, 0.0).unwrap(), 1.0);
        // From t=2, the 2.5 boundary clips the step to 0.5 (lands on 2.5).
        assert_eq!(s.substep(&cur, 2.0).unwrap(), 0.5, "exact must clip to the off-grid effect");
        assert!(s.effect_due_at(&cur, 2.5), "effect is due at the clipped landing");
    }

    #[test]
    fn snap_steps_full_dt_over_off_grid_effect() {
        // Same model under Snap: the step is not clipped to 2.5; effects never
        // surface as schedule boundaries (the backend's step_one fires them).
        let s = snap(1.0, 5.0, vec![], vec![2.5]);
        let cur = Cursor::default();
        assert_eq!(s.substep(&cur, 2.0).unwrap(), 1.0, "snap steps a full dt past the off-grid effect");
    }

    #[test]
    fn exact_and_snap_diverge_on_off_grid() {
        // The corner-case divergence, at the schedule layer: the two policies
        // produce different substep sequences for an off-grid effect.
        let e = walk(&exact(1.0, 5.0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], vec![2.5]));
        let n = walk(&snap(1.0, 5.0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], vec![2.5]));
        assert_ne!(e, n, "off-grid snap vs exact must differ (the pinned divergence)");
    }

    #[test]
    fn coincident_output_and_effect() {
        // coincident_obs_intervention: output and effect both at t=10.
        let s = exact(1.0, 12.0, vec![10.0], vec![10.0]);
        let cur = Cursor::default();
        assert_eq!(s.substep(&cur, 9.0).unwrap(), 1.0, "steps to land on 10");
        assert!(
            s.output_due_at(&cur, 10.0) && s.effect_due_at(&cur, 10.0),
            "coincident kinds both due at the landing"
        );
    }

    #[test]
    fn fractional_end_clips_last_step() {
        // fractional_output_end: t_end = 80.5, dt = 1. The final step clips to 0.5
        // (lands on 80.5); stepping terminates there.
        let s = exact(1.0, 80.5, vec![], vec![]);
        let cur = Cursor::default();
        assert_eq!(s.substep(&cur, 80.0).unwrap(), 0.5);
        assert!(s.substep(&cur, 80.5).is_none(), "terminates at t_end");
    }

    #[test]
    fn substep_is_bit_exact_dt_min_not_t_to_minus_t() {
        // The robustness property: at large fractional t the substep is
        // dt.min(boundary - t) exactly, not the FP-fragile (t+dt).min(boundary) - t.
        // Forward integer draws are insensitive to the ULP, but the PGAS continuous
        // transition density (shape = dt/σ²) is not — so the inference loglik would
        // move. This test pins the fix.
        let dt = 0.1;
        let s = exact(dt, 5000.0, vec![], vec![]);
        let cur = Cursor::default();
        let t = 1095.7275;
        let got = s.substep(&cur, t).unwrap();
        assert_eq!(
            got.to_bits(),
            dt.min(5000.0 - t).to_bits(),
            "substep must be the robust dt.min(boundary - t)"
        );
        let fragile = (t + dt).min(5000.0) - t;
        assert_ne!(got.to_bits(), fragile.to_bits(), "the fragile (t+dt)-t formula differs here");
    }

    #[test]
    fn next_boundary_agrees_with_substep() {
        // `substep` is exactly `dt.min(next_boundary - t)` for both policies,
        // bit-for-bit, at every walk position. The ODE stepper takes the same
        // boundary minimum as its `h_max` (through `next_stop`); if the two
        // drifted, fixed RK4 (which takes `dt.min(h_max)`) would change results
        // without failing a golden.
        for s in [
            exact(1.0, 12.0, vec![0.0, 3.0, 7.0, 12.0], vec![2.5, 9.0]),
            snap(0.7, 13.3, vec![0.0, 2.0, 4.0], vec![3.5]),
            exact(0.1, 5000.0, vec![], vec![]),
        ] {
            let cur = Cursor::default();
            for &t in &[0.0_f64, 0.05, 1.0, 2.4999, 6.999, 1095.7275] {
                match (s.next_boundary(&cur, t), s.substep(&cur, t)) {
                    (Some(b), Some(step)) => assert_eq!(
                        step.to_bits(),
                        s.dt.min(b - t).to_bits(),
                        "substep must equal dt.min(next_boundary - t) at t={t}"
                    ),
                    (None, None) => {} // both past t_end
                    (nb, ss) => panic!("next_boundary/substep disagree on None at t={t}: {nb:?} vs {ss:?}"),
                }
            }
        }
    }

    #[test]
    fn substep_time_is_sdt_drift_free() {
        // window_start + s*dt is bit-exact (one multiply), while accumulating
        // dt over s steps drifts. At dt=0.1, s=10000 the two diverge.
        let dt = 0.1;
        let s = snap(dt, 5000.0, vec![], vec![]);
        let n: u64 = 10_000;
        // s*dt form:
        let sdt = s.substep_time(0.0, n);
        assert_eq!(sdt.to_bits(), (n as f64 * dt).to_bits());
        // accumulation drifts away from it:
        let mut acc = 0.0_f64;
        for _ in 0..n {
            acc += dt;
        }
        assert_ne!(acc.to_bits(), sdt.to_bits(), "accumulation must drift from s*dt by s=10000");
        // and s*dt equals the true grid point exactly (1000.0):
        assert_eq!(sdt, 1000.0);
        // window re-anchoring (exact steppers): offset by the window start.
        assert_eq!(s.substep_time(2.5, 3), 2.5 + 3.0 * dt);
    }

    #[test]
    fn obs_boundary_clips_like_an_effect_and_leaves_forward_untouched() {
        // Inference: obs at 7.3, dt=1. The Exact substep clips to land on it,
        // exactly as the bootstrap PF does (dt.min(obs - t)).
        let s = Schedule::new(1.0, 80.0, StepPolicy::Exact, vec![], vec![]).with_obs(vec![7.3]);
        let cur = Cursor::default();
        assert_eq!(s.substep(&cur, 0.0).unwrap(), 1.0, "full dt before the obs");
        assert_eq!(s.substep(&cur, 7.0).unwrap(), 7.3 - 7.0, "clips exactly to the obs at 7.3");
        // At the obs, the clipped step is zero: the boundary is reached. This is
        // how the Substeps walk ends the window.
        assert_eq!(s.substep(&cur, 7.3).unwrap(), 0.0, "at the obs, the step clips to zero");
        // Forward (no obs): byte-identical — next_obs is ∞, boundary unchanged.
        let f = exact(1.0, 5.0, vec![], vec![2.5]);
        let fo = exact(1.0, 5.0, vec![], vec![2.5]).with_obs(vec![]);
        let cur = Cursor::default();
        assert_eq!(f.substep(&cur, 2.0).unwrap().to_bits(), fo.substep(&cur, 2.0).unwrap().to_bits());
    }

    #[test]
    fn gillespie_clip_passes_through_and_clips() {
        let s = exact(1.0, 100.0, vec![5.0], vec![3.0]);
        let cur = Cursor::default();
        // Proposed reaction before the next boundary (3.0): pass through.
        let r = s.clip(&cur, 0.0, 2.4);
        assert_eq!(r.t, 2.4);
        assert!(!r.hit_boundary);
        // Proposed reaction past the boundary: clip to 3.0.
        let r = s.clip(&cur, 0.0, 3.7);
        assert_eq!(r.t, 3.0);
        assert!(r.hit_boundary);
    }

    #[test]
    fn clip_excludes_effect_exactly_at_t_but_not_output() {
        // The SSA asymmetry: a reaction landing exactly on an effect time (t=3.0,
        // effect at 3.0) must not clip back to it (already applied) — the > t
        // filter excludes it, so the proposed 4.0 passes through (next is out=5.0).
        let s = exact(1.0, 100.0, vec![5.0], vec![3.0]);
        let cur = Cursor::default();
        let r = s.clip(&cur, 3.0, 4.0);
        assert_eq!(r.t, 4.0);
        assert!(!r.hit_boundary);
        // An output exactly at t is not excluded (no > t filter): output at 3.0,
        // t=3.0, proposed 4.0 → clips to 3.0.
        let s2 = exact(1.0, 100.0, vec![3.0], vec![]);
        let r2 = s2.clip(&cur, 3.0, 4.0);
        assert_eq!(r2.t, 3.0);
        assert!(r2.hit_boundary);
    }

    #[test]
    fn next_stop_simultaneous_output_and_observation() {
        // A time that is both an output and an observation boundary: the stop
        // carries both reasons (and ScheduledEffect if an effect also lands).
        let s = Schedule::new(1.0, 12.0, StepPolicy::Exact, vec![5.0], vec![5.0])
            .with_obs(vec![5.0]);
        let cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        assert_eq!(stop.t, 5.0);
        assert!(stop.reasons.contains(&StopReason::Output));
        assert!(stop.reasons.contains(&StopReason::Observation));
        assert!(stop.reasons.contains(&StopReason::ScheduledEffect));
        assert!(!stop.reasons.contains(&StopReason::End), "5.0 is not t_end");
        // Reason order is canonical: Output, ScheduledEffect, Observation.
        assert_eq!(
            stop.reasons.as_slice(),
            &[StopReason::Output, StopReason::ScheduledEffect, StopReason::Observation],
        );
    }

    #[test]
    fn next_stop_effect_only() {
        // An off-grid effect with no coincident output/obs: a lone
        // ScheduledEffect stop, landing exactly on the effect time.
        let s = exact(1.0, 5.0, vec![], vec![2.5]);
        let cur = Cursor::default();
        let stop = s.next_stop(&cur, 2.0).unwrap();
        assert_eq!(stop.t, 2.5);
        assert_eq!(stop.reasons.as_slice(), &[StopReason::ScheduledEffect]);
    }

    #[test]
    fn next_stop_end_only() {
        // No outputs/effects/obs remaining before t_end: the next stop is the
        // End boundary, with only the End reason.
        let s = exact(1.0, 5.0, vec![], vec![]);
        let cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        assert_eq!(stop.t, 5.0);
        assert_eq!(stop.reasons.as_slice(), &[StopReason::End]);
    }

    #[test]
    fn next_stop_end_coincides_with_output() {
        // An output exactly at t_end: the stop carries Output and End.
        let s = exact(1.0, 5.0, vec![5.0], vec![]);
        let cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        assert_eq!(stop.t, 5.0);
        assert_eq!(stop.reasons.as_slice(), &[StopReason::Output, StopReason::End]);
    }

    #[test]
    fn next_stop_none_past_end() {
        // Walked past t_end → no further stop.
        let s = exact(1.0, 5.0, vec![], vec![]);
        let cur = Cursor::default();
        assert!(s.next_stop(&cur, 5.5).is_none(), "no stop once t is past t_end");
        // At exactly t_end the End stop is still reported.
        assert!(s.next_stop(&cur, 5.0).is_some());
    }

    #[test]
    fn next_stop_t_is_the_next_boundary_min() {
        // next_stop.t is exactly min(t_end, next_output, next_effect, next_obs)
        // for the cursor — the same min the Exact substep clips to. A schedule
        // with all four kinds pending: the nearest (the effect at 2.5) wins.
        let s = Schedule::new(1.0, 12.0, StepPolicy::Exact, vec![4.0], vec![2.5])
            .with_obs(vec![7.3]);
        let cur = Cursor::default();
        let stop = s.next_stop(&cur, 1.0).unwrap();
        assert_eq!(stop.t, 2.5, "nearest of {{12, 4, 2.5, 7.3}} is the effect at 2.5");
        assert_eq!(stop.reasons.as_slice(), &[StopReason::ScheduledEffect]);
    }

    // ───────────── gh#233: the raw `next_stop` contract ─────────────
    // `next_stop` is raw (no `> t` filter), reports a coincident reason batch,
    // and the `has`/`is_end` helpers read it. The application order (effects
    // before output) is a property of `arrive`, pinned by the next section;
    // `next_stop` only reports what is due, not how it is applied.

    #[test]
    fn next_stop_is_raw_effect_at_t_is_reported_not_filtered() {
        // An effect due exactly at the query `t`, with the cursor still pointing
        // at it, is reported (raw), not skipped. The arrive-and-consume backends
        // depend on this: when the integrator arrives on an effect boundary the
        // cursor has not yet passed, `next_stop` must surface it so dispatch
        // applies it.
        //
        // A `> t` filter (like `clip`'s) would instead drop the effect at `t` and
        // return the next boundary, stepping past the effect unapplied with no
        // error. `clip` needs that filter only because it peeks without
        // consuming; `next_stop`'s consumer applies and passes together, so raw
        // is correct. This test fails as soon as a `> t` filter is added to the
        // effect candidate.
        let s = exact(1.0, 100.0, vec![5.0], vec![3.0]);
        let cur = Cursor::default(); // effect_idx 0 → effect_times[0] == 3.0, unconsumed
        let stop = s.next_stop(&cur, 3.0).expect("a stop is due at t == effect time");
        assert_eq!(stop.t, 3.0, "raw: the boundary is the effect at t=3.0, not the output at 5.0");
        assert!(
            stop.has(StopReason::ScheduledEffect),
            "the effect due exactly at t must be reported (raw), not `> t`-filtered away"
        );
        assert!(!stop.has(StopReason::Output), "output at 5.0 is not yet due at t=3.0");
    }

    #[test]
    fn next_stop_helpers_read_the_reason_batch() {
        // `has`/`is_end` read a coincident reason batch (output + effect + obs all
        // at t=5), and `is_end` is false away from t_end.
        let s = Schedule::new(1.0, 12.0, StepPolicy::Exact, vec![5.0], vec![5.0])
            .with_obs(vec![5.0]);
        let cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        assert_eq!(stop.t, 5.0);
        assert!(stop.has(StopReason::Output));
        assert!(stop.has(StopReason::ScheduledEffect));
        assert!(stop.has(StopReason::Observation));
        assert!(!stop.is_end(), "t=5 is not t_end=12");
    }

    #[test]
    fn next_stop_is_end_at_t_end_with_coincident_output() {
        // Terminal contract: at t_end the stop carries End; a coincident output
        // is also reported so the driver records the terminal row before breaking.
        let s = exact(1.0, 5.0, vec![5.0], vec![]);
        let cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        assert_eq!(stop.t, 5.0);
        assert!(stop.is_end(), "t_end boundary carries End");
        assert!(stop.has(StopReason::Output), "coincident terminal output is reported");
    }

    // ───────────── gh#233: the `arrive` dispatch seam ─────────────
    // The shared boundary dispatch (where gh#70 lived): effects before output,
    // the full coincident-effect cursor batch, all coincident outputs drained,
    // terminal output recorded before the caller breaks on End, and errors
    // short-circuiting.

    #[test]
    fn arrive_applies_effects_before_output() {
        // The cross-backend lifecycle invariant: a snapshot at a boundary reflects
        // the post-effect state, so `arrive` must fire effects before recording.
        // `state` is the threaded log both closures mutate.
        let s = exact(1.0, 12.0, vec![5.0], vec![5.0]); // output and effect at t=5
        let mut cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        let mut log: Vec<String> = Vec::new();
        s.arrive(
            &mut cur,
            &stop,
            5.0,
            &mut log,
            |log, _t, _| { log.push("effect".into()); Ok(()) },
            |log, ot| log.push(format!("output@{ot}")),
        )
        .unwrap();
        assert_eq!(log, vec!["effect".to_string(), "output@5".to_string()]);
        assert_eq!(cur.effect_idx, 1, "effect cursor advanced");
        assert_eq!(cur.output_idx, 1, "output cursor advanced");
    }

    #[test]
    fn arrive_applies_each_due_effect_boundary_once() {
        // Two effect boundaries due at the same t=5 (a plan's instants are
        // distinct, so this stands for the landing within tolerance of two
        // instants): `arrive` applies each
        // boundary's batch once, in index order, and advances past both.
        let s = exact(1.0, 12.0, vec![], vec![5.0, 5.0]);
        let mut cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        assert!(stop.has(StopReason::ScheduledEffect));
        let mut applied: Vec<usize> = Vec::new();
        s.arrive(&mut cur, &stop, 5.0, &mut applied, |a, _, idx| { a.push(idx); Ok(()) }, |_, _| {})
            .unwrap();
        assert_eq!(applied, vec![0, 1], "each due boundary's batch once, in order");
        assert_eq!(cur.effect_idx, 2, "cursor advances past BOTH coincident effects");
    }

    #[test]
    fn arrive_leaves_a_same_step_effect_for_its_own_instant() {
        // Two distinct effect instants within one dt (2.3, 2.4 at dt=1). The
        // exact backends fire each at its own instant: landing on 2.3 applies
        // 2.3's batch only and leaves 2.4 for its own landing. gh#198: a
        // step-keyed skip passed 2.4 here, firing it early, at 2.3.
        let s = exact(1.0, 12.0, vec![], vec![2.3, 2.4]);
        let mut cur = Cursor::default();
        let stop = s.next_stop(&cur, 2.0).unwrap();
        assert_eq!(stop.t, 2.3, "lands on the first boundary");
        assert!(stop.has(StopReason::ScheduledEffect));
        let mut applied: Vec<usize> = Vec::new();
        s.arrive(&mut cur, &stop, 2.3, &mut applied, |a, _, idx| { a.push(idx); Ok(()) }, |_, _| {})
            .unwrap();
        assert_eq!(applied, vec![0], "only 2.3's batch applies at 2.3");
        assert_eq!(cur.effect_idx, 1, "2.4 stays for its own landing");
        let stop = s.next_stop(&cur, 2.3).unwrap();
        assert_eq!(stop.t, 2.4, "the integrator stops again at 2.4");
    }

    #[test]
    fn arrive_does_not_over_advance_past_a_later_step() {
        // Landing on 2.3 passes 2.3 only; 3.4 stays for its own boundary and its
        // own fire.
        let s = exact(1.0, 12.0, vec![], vec![2.3, 3.4]);
        let mut cur = Cursor::default();
        let stop = s.next_stop(&cur, 2.0).unwrap();
        assert_eq!(stop.t, 2.3);
        s.arrive(&mut cur, &stop, 2.3, &mut (), |_, _, _| Ok(()), |_, _| {}).unwrap();
        assert_eq!(
            cur.effect_idx, 1,
            "only the step-2 boundary (2.3) is passed; 3.4 (step 3) remains for its own fire"
        );
    }

    #[test]
    fn arrive_without_effect_reason_skips_apply_effects() {
        // A pure output boundary: apply_effects must not be called, output drained.
        let s = exact(1.0, 12.0, vec![5.0], vec![]);
        let mut cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        assert!(!stop.has(StopReason::ScheduledEffect));
        let mut log: Vec<&str> = Vec::new();
        s.arrive(&mut cur, &stop, 5.0, &mut log, |log, _, _| { log.push("E"); Ok(()) }, |log, _| log.push("O"))
            .unwrap();
        assert_eq!(log, vec!["O"], "no ScheduledEffect reason → apply_effects skipped, output drained");
    }

    #[test]
    fn arrive_records_terminal_output_at_t_end() {
        // End + coincident Output: arrive records the terminal row; the caller's
        // is_end() break happens after, so the terminal output is never dropped.
        let s = exact(1.0, 5.0, vec![5.0], vec![]);
        let mut cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        let mut recorded: Vec<f64> = Vec::new();
        s.arrive(&mut cur, &stop, 5.0, &mut recorded, |_, _, _| Ok(()), |r, ot| r.push(ot)).unwrap();
        assert_eq!(recorded, vec![5.0], "terminal output recorded before End break");
    }

    #[test]
    fn arrive_propagates_apply_effects_error_before_recording() {
        // If effect application fails (e.g. a negative count), arrive returns the
        // error without recording output or advancing the cursor (the `?` short-
        // circuits) — the failing particle's boundary is not half-applied.
        let s = exact(1.0, 12.0, vec![5.0], vec![5.0]);
        let mut cur = Cursor::default();
        let stop = s.next_stop(&cur, 4.0).unwrap();
        let mut recorded = false;
        let r = s.arrive(
            &mut cur,
            &stop,
            5.0,
            &mut recorded,
            |_, t, _| Err(SimError::NumericalCollapse { kind: crate::error::CollapseKind::DivByZero, t }),
            |rec, _| *rec = true,
        );
        assert!(r.is_err(), "effect-application error propagates");
        assert!(!recorded, "output not drained when effect application fails");
        assert_eq!(cur.effect_idx, 0, "cursor not advanced on failure");
    }

    #[test]
    fn substeps_fire_signal_and_cursor_advance_no_stall() {
        // gh#216: with effect_times populated, the Substeps iterator must surface
        // a fire signal at the effect landing and advance the effect cursor so the
        // walk progresses (no zero-substep stall). dt=1, one obs at
        // 4, one on-grid effect at 2: substeps 0→1→2(fire)→3→4.
        let s = Schedule::new(1.0, 4.0, StepPolicy::Exact, vec![], vec![2.0])
            .with_obs(vec![4.0]);
        let cur = Cursor { obs_idx: 0, effect_idx: s.effect_idx_at(0.0), ..Default::default() };
        // `take` bounds the walk so the mutation check (omitting `pass_effect` in
        // `next`) fails the length assertion cleanly instead of hanging on an
        // unbounded run of zero-length substeps clipped to the un-passed effect.
        let walk: Vec<(f64, f64, Option<usize>)> = s.substeps(cur, 0.0).take(50).collect();
        // Four substeps, terminating at obs 4 (not stalling on the effect at 2).
        assert_eq!(walk.len(), 4, "walk must reach obs 4 in four unit substeps, not stall");
        let fired: Vec<(f64, Option<usize>)> =
            walk.iter().map(|&(t0, dt, f)| (t0 + dt, f)).collect();
        assert_eq!(
            fired,
            vec![(1.0, None), (2.0, Some(0)), (3.0, None), (4.0, None)],
            "the effect fires exactly once, at the substep landing on t=2 (effect_idx 0)"
        );
    }

    #[test]
    fn effect_idx_at_partitions_fired_effects() {
        let s = exact(1.0, 20.0, vec![], vec![3.0, 7.0, 11.0]);
        assert_eq!(s.effect_idx_at(0.0), 0, "no effect fired yet at t=0");
        assert_eq!(s.effect_idx_at(3.0), 1, "effect at 3 counts as fired by t=3 (coincident-obs window)");
        assert_eq!(s.effect_idx_at(6.999), 1);
        assert_eq!(s.effect_idx_at(7.0), 2);
        assert_eq!(s.effect_idx_at(100.0), 3, "all effects fired past the end");
    }

    #[test]
    fn n_cursors_identical_sequence() {
        // The CRN invariant: N independent cursors over one immutable Schedule
        // walk a byte-identical boundary sequence (next_boundary is pure; the
        // cursor is the only per-particle state).
        let s = exact(0.7, 13.3, vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0], vec![3.5, 7.1, 11.0]);
        let reference = walk(&s);
        for _ in 0..64 {
            assert_eq!(walk(&s), reference, "per-cursor walk must be byte-identical");
        }
        assert!(!reference.is_empty());
    }

    #[test]
    fn substeps_iterator_matches_the_drift_free_manual_walk() {
        // The shared inner walk is drift-free (gh#233): t0 =
        // substep_time(window_start, s), step_dt = substep(cur, t0), terminating
        // when the clipped step shrinks to MIN_STEP_EPS. With no effects there is
        // no re-anchor, so the reference is a pure s*dt grid per window. The
        // iterator must yield the byte-identical (t0, step_dt) sequence. Window 2
        // ([7.3, 12.0]) is the one that pins drift-free vs accumulation: its s*dt
        // grid (7.3 + s) differs from `t += step_dt` at the ULP these tests guard.
        let s = Schedule::new(1.0, 12.0, StepPolicy::Exact, vec![], vec![])
            .with_obs(vec![3.0, 7.3, 12.0]);
        let mut window_start = 0.0;
        for obs_idx in 0..3 {
            let cur = Cursor { obs_idx, ..Default::default() };
            let obs_time = s.obs_time(&cur).unwrap();
            // Manual drift-free walk, the reference the iterator must match.
            let mut manual = Vec::new();
            let mut step = 0u64;
            loop {
                let t0 = s.substep_time(window_start, step);
                match s.substep(&cur, t0) {
                    Some(d) if d > MIN_STEP_EPS => {
                        manual.push((t0.to_bits(), d.to_bits()));
                        step += 1;
                    }
                    _ => break,
                }
            }
            // Iterator walk (no effect_times here ⇒ fired is always None).
            let iter: Vec<(u64, u64)> = s
                .substeps(cur, window_start)
                .map(|(t0, dt, fired)| {
                    assert!(fired.is_none(), "no effects registered ⇒ no firing");
                    (t0.to_bits(), dt.to_bits())
                })
                .collect();
            assert_eq!(iter, manual, "iterator must reproduce the drift-free manual walk for window {obs_idx}");
            assert!(!manual.is_empty());
            // window_end is the catch-up advance: byte-identical to the manual
            // walk's last t0 + step_dt.
            let &(lt0, ld) = manual.last().unwrap();
            let manual_end = f64::from_bits(lt0) + f64::from_bits(ld);
            assert_eq!(s.window_end(cur, window_start).to_bits(), manual_end.to_bits(),
                "window_end must equal the manual walk's final t0+step_dt for window {obs_idx}");
            window_start = obs_time;
        }
    }
}
