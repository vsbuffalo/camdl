# Forecasts of a PGAS fit from the states the sampler drew

Status: Accepted (2026-11-29)

Answers: D4 (d_luszeuuvsh), "Should a forecast from a PGAS fit start from the
latent states PGAS sampled, instead of running a fresh particle filter for each
draw?", answered (a). Builds on `2026-11-28-prediction-requests.md` (accepted),
whose deferred item "PGAS stored states (d_luszeuuvsh)" this proposal implements
as a source of the conditioned state, not a kind of conditioning. It reads the
resolved request and adds nothing to `PredictionRequest`.

Claims about current behaviour are marked _verified_ (read, with the file and
line) or _inferred_. Paths are under `rust/crates/` unless given in full. Lines
are those of `main` at 962be48d2.

## Decisions

- **D1, storage.** The PGAS fit stores a complete restart state for every
  retained draw, in `<method>/chain_N/restart_states.tsv`, and keeps its
  existing trajectory output policy. `PgasIdentity` goes from version 1 to 2.
  The storage and the accumulator replay are measured on a large model; if the
  replay is expensive, the accumulators are taken from the existing path
  construction instead.
- **D2, default and refusals.** `--state-source` defaults to `fit` wherever the
  fit source is admissible (the table under "Resolution"), contingent on the
  measurement's criteria; until they pass the default is `filter`. The first
  measurement failed C3 on seed 33 and C4, so the default is `filter`
  (`docs/dev/notes/2026-11-29-pgas-state-source-measurement.md`). There is no
  fallback: a PGAS fit without a complete set of restart states refuses a
  fit-state forecast with an error that says to re-fit or to pass
  `--state-source filter`. Sources are never mixed across draws and the selected
  ensemble is never reduced. Rows supplied after the training rows only as
  targets do not disqualify the fit source; rows conditioned on do.
- **D3, replicates.** `--replicates R` sets the forward replicates per draw
  under the fit source, separately from `--particles`. The defaults of
  `--replicates` and of `--n-draws` under the fit source are set from the
  allocation measurement: 4000 draws and 25 replicates
  (`docs/dev/notes/2026-11-29-pgas-state-source-measurement.md`).
- **Identity.** The resolved state source and the ensemble digest enter the
  prediction's identity; how the source was asked for (flag or default) is
  recorded nowhere, so the identity and the immutable manifest agree.
- **Scope.** `simulate --init-state fit` is unchanged until the forecasting
  implementation is validated.

## Summary

A forecast needs, for each posterior draw θ_m, a latent state at the origin
distributed as p(x_T | y_{1:T}, θ_m), where y_{1:T} are the training rows and T
is their end. Today `camdl predict --horizon` obtains it the same way for every
fit: one bootstrap particle filter per draw through the training rows, whose
particles at T approximate that distribution. A PGAS fit already holds a
conditional draw: at every retained sweep the sampler holds a pair (θ_m, X_m)
with X_m drawn from p(X | θ_m, y_{1:T}), and the last state of X_m is a draw
from p(x_T | y_{1:T}, θ_m). Both condition on the same rows and differ in how
the conditioned state is computed, so this proposal adds a **state source**,
separate from `--condition`: `filter` (today's per-draw filter) or `fit` (the
terminal state the fit stored with each draw).

The PGAS fit stores a **restart state** for every retained draw: the compartment
counts at T, each interval stream's partial count since its last reset, and the
draw's parameter values, which a join checks against `draws.tsv`. The particle
filter gains one seam, a swarm that starts after a given stop instead of at
`t_start`, so the forecast after the origin runs through the same propagation,
effect firing and target reads as today. Resolution chooses the source once,
records it and an ensemble digest in the prediction's identity and manifest, and
never substitutes one source for another.

## Why: the filter fails on the fits PGAS is chosen for

PGAS is chosen over PMMH when a bootstrap filter degenerates, when for some
parameter values almost no particle is compatible with the data. A forecast of a
PGAS fit runs exactly that filter once per draw, and under D53 any draw whose
filter collapses fails the whole forecast
(`cli/src/fit/forecast_driver.rs:
497-521`, verified). The stage 5 reweighting
measurement (`docs/dev/notes/2026-11-28-reweighting-measurement.md`; gh#1428)
measured this from exact posterior draws of a 20-person SIR model at 500
particles: of 500 predictions across 50 data sets, 47 were refused because some
draw's filter gave a training row zero likelihood although the draw has positive
exact likelihood, and 13 because a filter lost its particles to a failure of the
step; one data set (seed 73) was refused in all 10 replicates. Those refusals
happen before the origin, while rebuilding a state the fit already sampled.

## The statistical basis

The forecast predictive of future observations y_f is

```text
p(y_f | y_{1:T}) = ∫∫ p(y_f | x_T, θ) p(θ, x_T | y_{1:T}) dx_T dθ.
```

Any sample of pairs (θ_m, x_T^m) from p(θ, x_T | y_{1:T}), each forward
simulated, is a Monte Carlo estimate of it.

- **`filter`.** θ_m from the fit, x_T from N particles of a fresh bootstrap
  filter at θ_m: a consistent approximation of p(x_T | y_{1:T}, θ_m) as N grows,
  with error at finite N, and it can collapse.
- **`fit`.** θ_m and X_m from one sweep of the PGAS chain. The particle Gibbs
  kernel with ancestor sampling leaves p(θ, x_{1:T} | y_{1:T}) invariant for any
  particle count (Andrieu, Doucet & Holenstein 2010, JRSS-B 72:269–342, §2.4;
  Lindsten, Jordan & Schön 2014, JMLR 15:2145–2184, for ancestor sampling), so
  (θ_m, x_T^m) carries the chain's MCMC error and no per-draw filter error.

Pairing is load-bearing. Within one sweep camdl updates θ given X and then X
given the new θ, and passes both to the save callback together
(`sim/src/inference/pgas.rs:4433-4446` CSMC-AS step, `:4522-4538`
`PGASSweep { params: chain.params.clone(), .. }` and
`cb(sweep, &sweep_result, &chain.trajectory)`; verified). A state paired with
another sweep's θ is a plausible-looking state, and its forecast a
plausible-looking band of the wrong distribution, so the ensemble checks the
pairing by value, not by key alone.

Each draw contributes one state, and the forecast runs R replicates forward from
it: the estimate averages over M draws × R replicates. The replicates reduce
only the forward-simulation error given (θ_m, x_T^m); the error of the joint
posterior sample falls only with M, and with the chain's autocorrelation. The
estimator is nested, so the iid sample of size M·R from p(y_f | y_{1:T}) is not
its Monte Carlo floor, and the allocation of a budget M·R between M and R is
measured (D3). Reusing stored states makes a draw cheap: it no longer filters
through the training rows. LibBi uses this construction for prediction
(`libbi sample --target prediction --init-file posterior.nc`, with
`--init-np -1` initialising each sample from a different posterior sample; LibBi
User Guide 1.4.5, §1.6 and §2.4.3).

## What exists now

The forecast driver binds the conditioning rows plus each target as a row with
no value (`specs_with_targets`, `cli/src/fit/forecast_driver.rs:719-752`), runs
`bootstrap_filter_recording_at` once per draw from `t_start` (`:491`), refuses
any death after the origin (`:548-561`) and reads each target's predictive draws
from the filter's prequential record (`:562-589`). Sample
`s = draw · n_particles + particle` is one particle's trajectory across targets
(`Forecast::draws`, `:83-86`). `StateConditioning` (`:42-49`) records both which
rows conditioned the state and that a filter computed it; the manifest writes
`"conditioning": "filtered"` (`cli/src/fit/forecast_output.rs:1293-1300`) and
the filter's ESS as `filter_diagnostics` (`:1328`). The draws are the strided
subsample `subsample_indices` (`cli/src/fit/predict.rs:5456`),
`DEFAULT_PREDICT_DRAWS = 200` (`:5209`).

PGAS holds its reference path at substep resolution (`SubstepRecord`,
`sim/src/inference/pgas.rs:100-125`, verified). Its grid ends at the last time
on the fit's observation axis (`build_substep_grid`, `:1315-1326`, verified),
and an off-grid boundary is refused under PGAS, so the last substep ends on the
training extent. It writes a path for one retained draw in every `draw_stride`
(`cli/src/fit/pgas.rs:78-84`, `:118-136`, verified), about 200 per chain by
default. `complete_data_loglik` already replays the observation model's interval
bins over a path (`fold_into_acc` at each scored substep, `reset_due_acc` after
it; `sim/src/inference/pgas.rs:1840-1955`, verified).

## What a restart needs

To continue the chain-binomial filter at a stop, the propagation needs what one
particle carries between stops plus what the clock and the schedules derive from
time. Read from the code (verified):

| State                                    | Where                                                                | Needed at a restart at a stop?                                                                        |
| ---------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| integer compartment counts               | `ParticleState::counts`, `sim/src/inference/types.rs:681-683`        | yes                                                                                                   |
| per-transition flows since the last stop | `ParticleState::flow_accumulators`                                   | no: zeroed at every stop (`particle_filter.rs:938-941`)                                               |
| each interval slot's partial count       | `ParticleState::acc`                                                 | yes, for a slot whose bin did not reset at the stop; reset per slot at its own scheduled stops        |
| rate-noise integrals                     | `ParticleState::noise`                                               | no: zeroed at every stop, read by no likelihood                                                       |
| real compartments                        | `chain_binomial_process.rs`                                          | none: chain-binomial inference withholds `REAL_COMPARTMENTS`                                          |
| scheduled interventions and events       | effect cursor, `schedule.effect_idx_at(t)`, `particle_filter.rs:554` | derived from time; an effect at the stop was applied by the step ending there and does not fire again |
| reactive-intervention agenda             | `chain_binomial.rs`; `fit/methods.rs`                                | none: every inference method refuses a reactive model                                                 |
| log-weights                              | `ParticleSwarm::log_weights`                                         | no: every log-weight is set to 0 at the end of every stop (`particle_filter.rs:944`)                  |
| death flags                              | `DeathMask`                                                          | no, by construction (below)                                                                           |
| the clock                                | `particle_filter.rs:390`, advanced per window                        | yes                                                                                                   |
| random-number streams                    | process, resampling, prediction and prequential streams              | not stored: a forecast draws them fresh from the draw's seed (`draw_seed`), as today                  |

A death flag survives a stop only when the stop does not resample. A restart
from a fit state starts from N copies of a state the PGAS reference path reached
with positive density, so no particle is dead. A checkpoint of a running swarm
(used by the continuation test) is refused when a particle is dead, so a
checkpoint never needs to carry the mask, and the restart sets every flag clear
and every log-weight to 0, which is the state a live swarm holds at the start of
every window. The degeneracy watchdog's history of assimilation ESS and the
substep budget start empty at a restart; they decide only whether a filter stops
and change no value it computes.

## Design

### The state source

```rust
// cli/src/fit/prediction_request.rs
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum StateSource {
    /// A bootstrap particle filter per draw through the conditioning rows.
    Filter,
    /// The restart state the fit's sampler drew with each draw.
    Fit,
}
```

`--state-source fit|filter` sets it and `--replicates R` sets the replicates per
draw under `fit`; both are accepted only with `--horizon`. Resolution, in
`forecast_output::run_forecast`, before anything is filtered:

| Fit                          | Forecast                                                                                                     | flag     | Resolves to                                                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------ | -------- | --------------------------------------------------------------------------------------- |
| PGAS                         | from the training end, no conditioning row after it, no arm, no target begun before the origin               | none     | the default (`fit` once the measurement passes, `filter` before)                        |
| PGAS                         | same                                                                                                         | `fit`    | `Fit`; refused when any selected draw lacks a valid restart state (re-fit, or `filter`) |
| PGAS                         | `--origin` after the training end, rows conditioned on after it, an arm, or a target begun before the origin | `fit`    | refused, naming the reason and `--state-source filter`                                  |
| PGAS                         | same                                                                                                         | none     | `Filter`                                                                                |
| any                          | any                                                                                                          | `filter` | `Filter`                                                                                |
| PMMH, MH, IF2, a fixed point | any                                                                                                          | `fit`    | refused: the method stores no latent state                                              |
| PMMH, MH, IF2, a fixed point | any                                                                                                          | none     | `Filter`                                                                                |
| ODE                          | any                                                                                                          | any      | as today (refused, `forecast_backend_refusal`)                                          |

`--replicates` under the filter source is refused (`--particles` sets that
source's count), as is `--particles` under the fit source. Scenario and sweep
arms are excluded from the fit source because under the filter source their
compatibility before the origin is checked twice, statically by `build_arms` and
on the filters' records by `check_shared_past`; under the fit source there is no
pre-origin filter to compare, and a shared starting state does not establish
that an arm agrees with the fitted model before the origin. Supplied rows that
are only targets (`--data-held-out`) are admitted; rows the forecast would
condition on are not, since the stored states are conditioned on the training
rows alone. A target that begins before the origin needs the flow since its
start, which a stored state holds only when the target begins where its slot's
bin opened; such a request resolves to `filter` by default and an explicit `fit`
is refused. The driver checks the same condition per draw (check 6 below).

A stored state is the fit's model's state after the stop; the forecast's model
can reset a slot at that stop (a target period opens there) that the fit's model
kept open, so the driver rebases each state onto the forecast's model
(`RestartState::with_resets_of`) before replicating it.

### The restart state the fit stores

```rust
// sim/src/inference/restart.rs
/// What the chain-binomial filter needs to continue after one stop: the
/// stop's time, the integer counts and each interval slot's open bin.
pub struct RestartState { pub t: f64, pub counts: Vec<i64>, pub bins: Vec<OpenBin> }

/// One interval slot of the observation model (`incidence_streams()` order
/// and names): its count since it last reset and the time it reset.
pub struct OpenBin { pub slot: String, pub opened_at: f64, pub count: u64 }

impl RestartState {
    /// The state at the end of `path`, replaying the observation model's own
    /// bin bookkeeping (`fold_into_acc` at each scored substep,
    /// `reset_due_acc` after it) over the coherent counts and flows.
    pub fn at_end_of(path: &PGASTrajectory, obs_model: &MultiStreamObsModel,
        obs_at_substep: &ObsAtSubstep, t_start: f64) -> Result<RestartState, String>;
}
```

PGAS computes it for every retained draw in the save callback and writes
`<method>/chain_N/restart_states.tsv`, appended by a resumed chain:

```text
# camdl-restart-states v1  model=<model hash>  t_start=0
chain  draw  t   beta                     S   I  R  bin_cases  opened_cases
0      500   42  1.07345827194025130e-1   9   6  5  0          42
```

The parameter columns are the estimated parameters, written by `draws.tsv`'s
formatter (`{:.17e}`), so the join compares them exactly. A draw whose path is
incoherent (`coherent_counts_after` fails) gets no row and the count is written
to `pgas_summary.json`; a forecast then refuses the fit source for that fit.
Without the identity bump a re-run of an existing fit would be served from the
store without the file and refused indefinitely.

### The seam in the particle filter

```rust
// sim/src/inference/particle_filter.rs (high-risk; this seam only)
pub enum SwarmStart<'a> {
    /// Every particle drawn from the initial-state law at `t_start`.
    InitialLaw,
    /// The swarm starts after stop `stop`, from `checkpoint`.
    At { stop: usize, checkpoint: &'a SwarmCheckpoint },
}

/// A live, equally weighted swarm between two stops: its clock, every
/// particle's state and every random stream the filter holds.
pub struct SwarmCheckpoint { t: f64, states: Vec<ParticleState>, streams: FilterStreams }

impl SwarmCheckpoint {
    /// `n` copies of `restart`, with the streams `seed` gives a fresh filter.
    pub fn replicate(restart: &RestartState, n: usize, obs_model: &..., seed: u64,
        binomial: BinomialAlgorithm) -> Result<SwarmCheckpoint, SimError>;
}

/// `bootstrap_filter_recording_at`, started at `start`, and the swarm after
/// stop `capture_after` when asked (the continuation test reads it).
pub fn bootstrap_filter_from<P>(process, obs_model, params, config, seed, record_at,
    start: SwarmStart<'_>, capture_after: Option<usize>)
    -> Result<(PFilterResult, Option<SwarmCheckpoint>), SimError>;
```

`bootstrap_filter_recording_at` calls it with `InitialLaw` and no capture, so
its callers are unchanged. Under `At` the filter refuses a stop whose time
differs from the checkpoint's by more than `TIME_TIE_EPS`, a prequential record
or ancestry asked for at or before the stop, and a checkpoint whose bins do not
name the observation model's slots; it applies no effect at `t_start`, draws no
initial state, enters its stop loop at `stop + 1` and leaves the earlier stops'
entries empty (`ll_increments` 0, `ess_trace` NaN, prequential records empty).
The effect cursor is positioned by `effect_idx_at(t)` as at every window.

### The ensemble at the origin

```rust
// cli/src/fit/origin_ensemble.rs
pub(crate) struct OriginEnsemble { origin: f64, draws: Vec<OriginDraw>, counts: EnsembleCounts, digest: String }
pub(crate) struct OriginDraw { pub cloud_index: usize, pub key: (usize, usize), pub state: RestartState }
pub(crate) struct EnsembleCounts { pub posterior: usize, pub with_state: usize, pub selected: usize }

impl OriginEnsemble {
    pub(crate) fn from_fit(posterior: &PosteriorDraws, selection: &[usize], origin: f64,
        model_hash: &str, slots: &[String], n_compartments: usize) -> Result<OriginEnsemble, String>;
}
```

`from_fit` is the only constructor. It refuses, naming the draw by its
`(chain, draw)` key and `draws.tsv` row:

1. a fit whose cloud has a draw with no restart state
   (`with_state <
   posterior`), naming the count and the chains;
2. a restart row whose parameter values differ from the draw's in `draws.tsv`;
3. a state whose `t` is not the origin within `TIME_TIE_EPS`;
4. a file whose header names another model hash than the forecast's fitted
   model, or another `t_start`;
5. a state whose counts do not have the model's compartment count, or whose bins
   do not name exactly the observation model's slots;
6. a target that begins before the origin on a slot whose bin opened at another
   time (the bin would count flow from outside the target).

The forecast's fitted model is the stored compile with the fit's intervention
selection, the model the fit ran; a covariate `hold` changes a forcing only at
arguments after the origin (`Covariates::apply_holds`,
`cli/src/fit/forecast_covariates.rs:503-519`, verified), so the history the
states were drawn under is the forecast's history before the origin. Selection
is the same `subsample_indices` over the same cloud the filter source uses.

The driver takes the origin input in place of the parameter sets:

```rust
// before
pub(crate) fn fixed_origin_forecast(plan, training, held_out, compiled,
    param_sets: &[Vec<f64>], config) -> Result<Forecast, ForecastFailure>;
// after
pub(crate) enum OriginInputs<'a> {
    Filter { param_sets: &'a [Vec<f64>] },
    Fit { param_sets: &'a [Vec<f64>], ensemble: &'a OriginEnsemble },
}
pub(crate) fn fixed_origin_forecast(plan, training, held_out, compiled,
    origin: OriginInputs<'_>, config) -> Result<Forecast, ForecastFailure>;
```

Under `Fit` draw m's filter starts with
`SwarmStart::At { stop: <the origin's index on the axis>, checkpoint: replicate(state_m, R, …, draw_seed(base_seed, m), …) }`,
so the sample layout `s = draw · R + replicate`, the bands,
`forecast-samples.tsv` and the score read the same arrays. `Forecast` replaces
`last_assimilation` with

```rust
pub(crate) enum StateComputed {
    Filter { n_particles: usize, last_assimilation: Vec<Option<LastAssimilation>> },
    Fit { counts: EnsembleCounts, digest: String, replicates: usize },
}
```

so a filter ESS under the fit source is unrepresentable.

### Manifest and identity

`forecast.json` (`camdl.forecast/v12`) drops `"conditioning": "filtered"` from
`conditioning_rows` and gains

```json
"state_source": { "source": "fit", "draws": { "posterior": 4000, "with_state": 4000, "selected": 1000 },
                  "replicates_per_draw": 100, "ensemble_digest": "…",
                  "restart_states": "pgas/chain_*/restart_states.tsv" }
```

or `{ "source": "filter", "particles": 500 }`, beside an unchanged
`filter_diagnostics`. `PredictOptions` gains `state_source:
Option<StateSource>`
and `origin_ensemble: Option<String>` (the digest), present in a forecast, and
`replicates: Option<usize>`, present under the fit source in place of
`particles`, so all three enter the identity's `settings` and the address key.
How the source was asked for is not recorded: a request whose default resolves
to `fit` and one that passes `--state-source fit` compute the same bytes and
share an address and a manifest. Every stored forecast re-keys once, because
`settings` gains `state_source`.

### Out of scope

- **Later origins and conditioned supplied rows.** A restart from the fit's
  state at the training end followed by a filter through the supplied rows. It
  changes what the replicates represent and needs its own measurement.
- **Targets beginning before the origin at a time other than their slot's bin
  opening.** A terminal state does not hold flows over an arbitrary window.
- **PMMH.** A PMMH chain could keep one particle's terminal state per accepted
  proposal (Andrieu et al. 2010, §2.4); a follow-up.
- **`simulate --init-state fit`.** It keeps reading `trajectories.tsv`'s last
  rows (`cli/src/fit/joint.rs:217`) until the forecast is validated; moving it
  to `restart_states.tsv` is a follow-up.

## Storage

| Stored per retained draw              | Size per draw                                                           | What it enables                                          |
| ------------------------------------- | ----------------------------------------------------------------------- | -------------------------------------------------------- |
| full substep path (about 200 / chain) | (substeps + 1) × (5 id + compartments + transitions + incidence) fields | smoothing summaries, `value_at`, plots                   |
| restart state (this proposal)         | 2 keys + estimated parameters + 1 time + compartments + 2 per slot      | the fit source for every draw at the training-end origin |

By arithmetic from the layouts: on the sir20 oracle model (42 days, dt = 1) a
path is 43 × 11 fields and a restart state 8; on the polio 12-patch model of
`docs/dev/notes/2026-06-14-pgas-trajectory-io-bottleneck.md` a path is about
1456 × 723 fields and a restart state about 180. The measured file sizes and the
replay's cost are in the measurement note.

## Measurement

The feature merges with
`docs/dev/notes/2026-11-29-pgas-state-source-
measurement.md`, whose criteria
are committed before any result. The fixtures are the oracle of
`tests/external/reweighting_oracle/`: the closed chain-binomial SIR of 20
people, weekly binomial reports, one unknown β; training weeks 1–6 end on day 42
and the forecast targets weeks 7–12 from day 42 with nothing assimilated after
it. `O33` is the committed data set, on which the stage 5 filter was available
in 50 of 50 replicates (the healthy fixture), and `O73` is scanned seed 73, on
which it was refused in 10 of 10 (the collapsing fixture). The oracle gains the
terminal posterior p(β, S_42, I_42 | y_{1:6}) and the forecast predictive P*_w
of weeks 7–12, on the 200-point grid and on a finer grid that measures the
discretization against PGAS's continuous prior.

Estimators: G_fit(M, R) (fit source, M draws, R replicates); G_filter (filter
source, 200 draws, 500 particles); G_exact(M, R), M iid pairs (β, x_42) from the
oracle's terminal posterior run through the same restart driver, the reference
for the error a correct joint sample makes. The error of a forecast is the
expected CRPS excess of the stage 5 note: for week w, Σ_{k=0}^{20} (F̂_w(k) −
F*_w(k))², averaged over w = 7…12.

Criteria (the note states each pass rule):

- **C1a, continuation (tests).** A filter checkpointed after a stop and a filter
  started from that checkpoint write bit-identical predictive draws, held-out
  log-likelihoods, death checks and likelihood increments at every later stop,
  on the oracle model and on a two-stream fixture with an open bin, an `NA` row
  and an intervention after the stop.
- **C1b, reconstruction (tests).** The restart state replayed from a path equals
  the state a one-particle filter that produced the same path holds at its last
  stop: the counts, each slot's bin and its opening, on the same fixtures.
- **C2, refusals (tests).** One mutation-checked test per refusal of resolution
  and of `from_fit`.
- **C3, the stored states target the oracle.** Over 20 independent fits on `O33`
  and 10 on `O73`, each of a fixed set of functionals (marginal moments of β,
  S_42 and I_42, their correlations, P(I_42 = 0), and each target week's
  predictive mean and P(y_w = 0)) has an across-fit mean whose difference from
  the oracle is within a Bonferroni-corrected Student-t bound of its standard
  error. Independent fits make the standard error honest under any MCMC
  dependence. The joint total variation is reported, not tested.
- **C4, non-inferiority on the healthy fixture.** On `O33`, over 20 fits, at 200
  × 500, the paired difference error(G_fit) − error(G_filter) has a 95% t
  interval whose upper bound is below 10% of the mean error(G_filter).
- **C5, availability.** On every usable scanned data set, one fit each: the fit
  source forecasts from every completed fit. The filter source's availability is
  reported beside it.
- **C6, the collapsing fixture.** On `O73`, the fit source is available in 10 of
  10 fits; its accuracy is judged by C3.

The allocation measurement (D3) reports error and wall-clock for G_fit and
G_exact at (M, R) = 200 × 500, 1000 × 100, 2000 × 50, 4000 × 25 and at smaller
budgets, and sets the defaults by a rule stated in the note. If C1a, C1b or C2
fails nothing merges; if C3, C4 or C6 fails the default stays `filter`; if C5
fails the cause is found before merging.

## Stages

| Stage                       | Change                                                                                                         | Test                                                    |
| --------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| 1. The filter seam          | `SwarmStart`, `SwarmCheckpoint`, `bootstrap_filter_from`                                                       | C1a; every existing filter test unchanged               |
| 2. The fit's restart states | `RestartState::at_end_of`, `restart_states.tsv`, the summary count, `PgasIdentity` 2                           | C1b; the replayed bins against `inc_<stream>` of a path |
| 3. The ensemble             | `OriginEnsemble::from_fit`                                                                                     | C2                                                      |
| 4. Resolution and driver    | `--state-source`, `--replicates`, `OriginInputs`, `StateComputed`, manifest v12, `PredictOptions` fields       | C2; a filter-source forecast's draws unchanged          |
| 5. The measurement          | oracle outputs, the harness for G_exact, the note                                                              | C3–C6, the allocation                                   |
| 6. The default              | the default becomes `fit`, and the `--replicates` and `--n-draws` defaults are set, only if C3, C4 and C6 pass | the resolution tests' default rows                      |
