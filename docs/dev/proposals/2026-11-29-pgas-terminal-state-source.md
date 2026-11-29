# Forecasts of a PGAS fit from the states the sampler drew

Status: Draft

Answers: D4 (d_luszeuuvsh), "Should a forecast from a PGAS fit start from the
latent states PGAS sampled, instead of running a fresh particle filter for each
draw?", answered (a). Builds on: `2026-11-28-prediction-requests.md` (accepted),
whose deferred item "PGAS stored states (d_luszeuuvsh): a new kind of
`StateConditioning`" this proposal replaces: the stored states are a source of
the conditioned state, not a kind of conditioning. Independent of the
forecasting refactor in progress under that proposal; it reads the resolved
request and adds nothing to `PredictionRequest`.

Claims about current behaviour are marked _verified_ (read, with the file and
line) or _inferred_. Paths are under `rust/crates/` unless given in full.

## Summary

A forecast needs, for each posterior draw θ_m, a latent state at the origin
distributed as p(x_T | y_{1:T}, θ_m), where y_{1:T} are the training rows and T
is their end. Today `camdl predict --horizon` obtains it the same way for every
fit: one bootstrap particle filter per draw through the training rows, whose
particles at T approximate that distribution. A PGAS fit already holds an exact
conditional draw: at every retained sweep the sampler holds a pair (θ_m, X_m)
with X_m drawn from p(X | θ_m, y_{1:T}), and the last state of X_m is a draw
from p(x_T | y_{1:T}, θ_m). Both condition on the same rows. They differ in how
the conditioned state is computed, so this proposal adds a **state source**, a
choice separate from `--condition`: `filter` (today's per-draw filter) or `fit`
(the terminal state the fit stored with each draw).

The design has four parts. The PGAS fit stores a complete **restart state** for
every retained draw: the compartment counts at T, each interval stream's partial
count since its last row ended, and the draw's parameter values, which a join
checks against `draws.tsv`. The particle filter gains one seam, a swarm that
starts at a given observation stop instead of at `t_start`, so the forecast
after the origin runs through the same propagation, effect firing and target
reads as today. Resolution chooses the state source once, records it with the
draw counts and an ensemble digest in the prediction's identity and manifest,
and never substitutes one source for another; a forecast that cannot use the
requested source is refused. The initial scope is a forecast from the end of the
training rows with nothing conditioned after them. The feature lands on a branch
with a measurement against an exact oracle and against the filter, with criteria
fixed below.

## Why: the filter fails on the fits PGAS is chosen for

PGAS is chosen over PMMH when a bootstrap filter degenerates, when for some
parameter values almost no particle is compatible with the data. A forecast of a
PGAS fit runs exactly that filter once per draw, and under D53 any draw whose
filter collapses fails the whole forecast (`fit/forecast_driver.rs:439-451`,
verified: an error or a `collapse` returns `ForecastFailure`). The stage 5
reweighting measurement (`docs/dev/notes/2026-11-28-reweighting-measurement.md`
on branch `pred-stage5-measure`; gh#1428) measured the reconstruction directly,
from exact posterior draws of a 20-person SIR model at 500 particles: of 500
predictions across 50 data sets, 47 were refused because some draw's filter gave
a training row zero likelihood although the draw has positive exact likelihood,
and 13 because a filter lost its particles to a failure of the step; one data
set (seed 73) was refused in all 10 replicates. Those refusals happen before the
origin, while rebuilding a state the fit already sampled. A state taken from the
fit cannot fail that way, because no filter runs before the origin.

## The statistical basis

Let p(θ, x_{1:T} | y_{1:T}) be the joint posterior. The forecast predictive of
future observations y_f is

```text
p(y_f | y_{1:T}) = ∫∫ p(y_f | x_T, θ) p(x_T | y_{1:T}, θ) p(θ | y_{1:T}) dx_T dθ
                 = ∫∫ p(y_f | x_T, θ) p(θ, x_T | y_{1:T}) dx_T dθ.
```

Any sample of pairs (θ_m, x_T^m) from p(θ, x_T | y_{1:T}), each forward
simulated, is a Monte Carlo estimate of it. The two sources supply such pairs
differently:

- **`filter`.** θ_m from the fit, x_T from N particles of a fresh bootstrap
  filter at θ_m. The swarm is a consistent approximation of p(x_T | y_{1:T},
  θ_m) as N grows, with error at finite N, and it can collapse (above).
- **`fit`.** θ_m and X_m from one sweep of the PGAS chain. The particle Gibbs
  kernel with ancestor sampling leaves p(θ, x_{1:T} | y_{1:T}) invariant for any
  particle count (Andrieu, Doucet & Holenstein 2010, JRSS-B 72:269–342, §2.4,
  the particle Gibbs sampler; Lindsten, Jordan & Schön 2014, JMLR 15:2145–2184,
  for ancestor sampling). So (θ_m, x_T^m) has the MCMC error of the chain and no
  per-draw filter error. At the last time the smoothing and filtering
  distributions of x_T coincide, so the smoothed path's last state is the right
  object.

Pairing is load-bearing. Within one sweep camdl updates θ given X and then X
given the new θ, and passes both to the save callback together
(`sim/src/inference/pgas.rs:4172` θ-step, `:4417-4445` CSMC-AS step,
`:4522-4537` `PGASSweep { params: chain.params.clone(), .. }` and
`cb(sweep, &sweep_result, &chain.trajectory)`; verified). The pair saved under
`(chain, sweep)` is therefore θ_m with an X drawn given θ_m. A state paired with
another sweep's θ is still a plausible-looking state, and its forecast is a
plausible-looking band of the wrong distribution, so the design checks the
pairing by value, not by key alone (below).

Each draw contributes one state. The forecast simulates R replicates forward
from it, so the estimate is (1/MR) Σ_m Σ_r over M draws. Within-draw state
uncertainty is represented across draws, through the chain, rather than within
one. This is the construction LibBi uses for prediction:
`libbi sample --target
prediction --init-file results/posterior.nc` starts from
the parameters and final states of a previous posterior run, and `--init-np -1`
initialises each sample from a different posterior sample (LibBi User Guide,
version 1.4.5, §1.6 "Input files" and §2.4.3 "Common options"). pomp stores a
sampled path per filter run rather than a restart state:
`pfilter(filter.traj = TRUE)` keeps the full trajectory of one randomly drawn
particle, `filter_traj()` extracts it, and under `pmcmc` "the tracking of an
individual trajectory is performed automatically" (pomp 6.5.0.0 manual,
`filter_traj` "Details" and `pfilter` "Arguments").

## What exists now

### The forecast driver

```rust
// fit/forecast_driver.rs:42-49 (verified)
pub(crate) struct StateConditioning(Kind);
enum Kind {
    /// A particle filter ran through these rows of each stream, ending at
    /// `through`; the latest of them with a value ends at `valued_through`.
    Filtered { through: f64, valued_through: Option<f64>, rows: Vec<RowPrefix> },
}

// fit/forecast_driver.rs:370-377 (verified)
pub(crate) fn fixed_origin_forecast(
    plan: ForecastPlan,
    training: &[ObsStream],
    held_out: &HeldOutValues,
    compiled: Arc<sim::CompiledModel>,
    param_sets: &[Vec<f64>],
    config: DriverConfig,
) -> Result<Forecast, ForecastFailure>;
```

The driver binds the conditioning rows plus each target as a row with no value
(`specs_with_targets`, `:628-661`), runs `bootstrap_filter_recording_at` once
per draw from `t_start` (`:441`), refuses any death after the origin
(`:458-471`) and reads each target's predictive draws from the filter's
prequential record (`:472-499`). Sample `s = draw · n_particles + particle` is
one particle's trajectory across targets (`Forecast::draws`, `:83-86`).
`Forecast` carries `last_assimilation` per draw (`:106-108`), the filter's ESS
at its last assimilation, which the manifest writes as `filter_diagnostics`
(`fit/forecast_output.rs:1227`). The manifest writes the state as
`"conditioning_rows": { "conditioning": "filtered", .. }`
(`fit/forecast_output.rs:1191-1197`). The draws are a strided subsample of the
cloud, `DEFAULT_PREDICT_DRAWS = 200` (`fit/forecast_output.rs:610-632`,
`fit/predict.rs:5166`).

`StateConditioning` describes two things in one value: which rows conditioned
the state (a statistical fact, the same for both sources), and that a filter
computed it (the one variant, `Filtered`). The second is what this proposal
separates out.

### What PGAS stores

PGAS holds its reference path at substep resolution: initial counts and one
`SubstepRecord` per substep with the counts before and after, the per-transition
flows, the overdispersion multipliers and the realised `t0` and `dt_substep`
(`sim/src/inference/pgas.rs:100-133`, verified). Its grid ends at the last time
on the fit's observation axis (`build_substep_grid`, `:1315-1326`, verified),
and that axis is every stream's row ends and declared period starts, `NA` rows
included (`fit/runner.rs:503-521`, verified), so the grid ends at the training
extent; an off-grid row end is refused under PGAS
(`refuse_periods_off_the_grid`, cited in the prediction-requests proposal), so
under `Snap` the last substep ends on it. That a stored path's end always equals
the recorded training extent is _inferred_ from these reads; the design checks
it per draw at run time.

Paths are written for a subset of the retained draws: one every `draw_stride`
retained draws, `draw_stride = max(1, n_draws / n_trajectories)` with
`n_trajectories = 200` by default (`fit/pgas.rs:78-84`, `:114-136`, verified).
`n_draws` there is per chain, so the default writes about 200 paths per chain
(_inferred_ from `TrajectoryStridePlan::resolve` taking the per-chain sweep
count). A path whose record is incoherent is skipped with a status line
(`fit/pgas.rs:985-1004`, verified). The file is
`<method>/chain_*/trajectories.tsv`, one row per substep per saved draw, with
columns `chain draw time t_start t_stop [date …]`, the integer and real
compartments, `flow_<transition>` and `inc_<stream>` (`io/src/trajectories.rs`,
`write_trajectories_tsv` and `header_lines`, verified). `draws.tsv` keys each
draw by the same `(chain, sweep)` (`fit/pgas.rs:1779-1799`, verified).

### The one reader of a terminal state

`simulate --init-state fit` already forecasts from these paths.
`resolve_forecast_ensemble` joins `draws.tsv` to the last row of each saved path
on `(chain, draw)`, refuses an ODE fit and paths with different end times, and
returns the forkable subset with the total (`fit/joint.rs:163-303`, verified):

```rust
// fit/joint.rs:163-174 (verified)
pub struct ForecastDraw {
    pub params: HashMap<String, f64>,
    pub chain: usize,
    pub draw: usize,
    pub counts: Vec<i64>,
    pub reals: Vec<f64>,
}
```

It uses only the draws with a saved path and says so in a console line
(`main.rs:746-760`, verified), and keys the run by a digest of the selected
states (`sim_store::InitStateEnsemble`, `sim_store.rs:80-100`, verified). It
reads no running total, and `refuse_period_under_way` stops a restart that would
report a period begun before it.

## What a restart needs: the stepper's state, enumerated

To continue a chain-binomial inference run at a stop, the filter's propagation
needs exactly what one particle carries between stops plus what the clock and
the schedules derive from time. Read from the code:

| State                                                          | Where (verified)                                                                                                | Needed at a restart at a stop?                                                                                                                            |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| integer compartment counts                                     | `ParticleState::counts`, `sim/src/inference/types.rs:681-683`                                                   | yes                                                                                                                                                       |
| per-transition flows since the last stop                       | `ParticleState::flow_accumulators`, `:685-690`                                                                  | no: folded into `acc` and zeroed at every stop (`particle_filter.rs:593-595`; `reset_flows`, `types.rs:766-768`)                                          |
| each interval stream's partial count (one, or two for a ratio) | `ParticleState::acc`, `:691-702`                                                                                | yes, for a stream whose current period began before the stop; reset per stream only at that stream's own scheduled stops                                  |
| rate-noise integrals                                           | `ParticleState::noise`, `:703-707`                                                                              | no: diagnostic recording, reset at every stop, read by no likelihood or projection                                                                        |
| real compartments                                              | `chain_binomial_process.rs:86-100`                                                                              | none exist: chain-binomial inference withholds `REAL_COMPARTMENTS` and the filter passes a zeroed `RealState`                                             |
| delay stages (`via erlang`, `via hyper_erlang`)                | `docs/camdl-language-spec.md` §9.4.1                                                                            | in the counts: they expand to ordinary compartments                                                                                                       |
| scheduled interventions and events                             | effect plan; the filter positions its cursor by time, `schedule.effect_idx_at(t)`, `particle_filter.rs:555-560` | derived from time; an effect firing at the stop was applied by the step ending there and must not fire again                                              |
| reactive-intervention agenda (history, gating, pending queue)  | `chain_binomial.rs:533-546`; `fit/methods.rs:799`                                                               | none: every inference method refuses a reactive model                                                                                                     |
| covariate `hold` from the origin                               | `fit/forecast_output.rs:607` (`covariates.apply_holds`)                                                         | applied to the compiled model, the same for both sources                                                                                                  |
| the filter's clock                                             | `particle_filter.rs:390` (`let mut t = config.t_start`), accumulated per window                                 | yes: the time of the stop, as the run that produced the state reached it                                                                                  |
| random-number streams                                          | per-particle process, prediction and prequential streams, `particle_filter.rs:290`, `:378-389`                  | not part of the stored state: a forecast draws them fresh from the draw's seed (`draw_seed`), as today; the restart test below supplies the captured ones |

The complete stored restart state is therefore the time of the stop, the integer
counts, and the open interval bins with the time each opened. Every other
quantity either is zero at a stop, is derived from time, or is refused for
inference. A model feature that adds per-particle memory (a real reservoir under
inference, a reactive agenda, a convolution history) would extend this list, and
the restart test below is the check that catches an omission: it fails on any
state the restart does not carry.

## Design

### The state source is separate from the conditioning

```rust
// fit/prediction_request.rs (new, beside Conditioning; unchanged: Conditioning,
// Origins, TargetSelection, PredictionRequest)

/// How the latent state at a forecast's origin is computed for each draw.
/// Both values condition on the same rows, the conditioning rows of the
/// request; they differ only in the numerical method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum StateSource {
    /// A bootstrap particle filter per draw through the conditioning rows.
    Filter,
    /// The restart state the fit's sampler drew with each draw.
    Fit,
}

/// The state source a forecast resolved to, and how it was asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedStateSource {
    resolved: StateSource,
    requested: Requested, // ByFlag | Default
}

impl ResolvedStateSource {
    /// The source for `request` on `fit`, or the refusal. Admits `Fit` only
    /// for a forecast from the training end with no conditioning row after
    /// the training rows, on a fit whose method stores restart states.
    pub(crate) fn resolve(
        request: &PredictionRequest,
        fit: &FitKind<'_>,
        flag: Option<StateSource>,
        supplied: SuppliedAfterTraining, // none | some rows after the training end
    ) -> Result<Self, StateSourceRefusal>;
}
```

`--state-source fit|filter` sets it; it is accepted only with `--horizon`, and
refused with any other request. `--condition` keeps its two values; there is no
`sampled_paths` or similar value of it. Resolution:

| Fit                          | Forecast request                                                           | `--state-source` | Resolves to                                                                                                     |
| ---------------------------- | -------------------------------------------------------------------------- | ---------------- | --------------------------------------------------------------------------------------------------------------- |
| PGAS, with restart states    | from the training end, no row supplied after it                            | none             | `Fit` (decision brief `pgas-default`)                                                                           |
| PGAS, with restart states    | same                                                                       | `filter`         | `Filter`                                                                                                        |
| PGAS, without restart states | same                                                                       | none or `fit`    | refused: names the fit, says it stores no restart states, and gives `camdl fit run` and `--state-source filter` |
| PGAS                         | `--origin` after the training end, or `--data` rows after the training end | `fit`            | refused: the stored states are conditioned on the training rows only                                            |
| PGAS                         | same                                                                       | none             | `Filter`, recorded as the default for this request                                                              |
| PMMH, MH, IF2, a fixed point | any forecast                                                               | none             | `Filter`                                                                                                        |
| PMMH, MH, IF2, a fixed point | any forecast                                                               | `fit`            | refused: the method stores no latent state                                                                      |
| ODE                          | any forecast                                                               | any              | as today (a forecast of an ODE fit is refused, `forecast_backend_refusal`)                                      |

No row of the table substitutes a source the user did not ask for when the asked
one is unavailable. The default differs by request, and the resolved value and
whether it was the default are written to the manifest, so a reader can tell
which source produced a forecast without knowing the defaults.

### The restart state the fit stores

```rust
// sim/src/inference/restart.rs (new)

/// Everything the chain-binomial filter needs to continue from one stop:
/// the stop's time on the clock that reached it, the integer counts, and
/// each interval stream's open bin. Holds no random-number state.
#[derive(Clone, Debug, PartialEq)]
pub struct RestartState {
    pub t: f64,
    pub counts: Vec<i64>,
    /// One entry per interval stream of the observation model, in its slot
    /// order: the partial count(s) since the stream's bin last reset, and
    /// the time it reset.
    pub bins: Vec<OpenBin>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenBin {
    pub stream: String,
    pub opened_at: f64,
    /// One value for an incidence stream, two for a flow-ratio stream.
    pub acc: Vec<u64>,
}

impl RestartState {
    /// The restart state at the end of `path`, by replaying the observation
    /// model's own accumulator bookkeeping (`fold_into_acc` at each stop,
    /// `reset_due_acc` at each stream's scheduled stops) over the path's
    /// substep flows. No second definition of a stream's bin exists.
    pub fn at_end_of(path: &PGASTrajectory, obs_model: &MultiStreamObsModel, grid: &SubstepGrid)
        -> Result<RestartState, String>;
}
```

PGAS computes it for every retained draw at the save callback and writes
`<method>/chain_N/restart_states.tsv`, one row per retained draw:

```text
# camdl-restart-states v1  model=<hash>  extent=42  partition=<digest of the training partition>
chain  draw  t   beta                  S   I  R  bin_cases  bin_cases_opened
0      500   42  0.10734582719402513   9   6  5  0          42
0      501   42  0.09981120417309874   10  5  5  0          42
```

The row carries the draw's estimated parameter values, written by the same
formatter as `draws.tsv`, so the join can compare them exactly. The header
carries the training extent and the digest of the training partition the fit
recorded. A draw whose reference path is incoherent (`coherent_counts_after`
fails) gets no row and the chain records the count in `pgas_summary.json`,
beside the existing path counts; a resumed chain appends to its parent's file,
as `trajectories.tsv` does (`append_trajectories_tsv`).

The cost per draw is one replay of the path, O(substeps × streams), next to a
CSMC sweep of O(particles × substeps × transitions); the replay draws no random
numbers, so the chain's draws are unchanged. What the fit writes changes, so
`PgasIdentity` (`cli/src/fit_store/method.rs:157-175`) goes from version 1 to 2.
Without the bump a re-run of an existing fit would be served from the store
without the new file, and the forecast would refuse it with "re-fit"
indefinitely. The bump re-keys every stored PGAS fit; it is a deliberate re-key
under `run-identity.md` and needs the maintainer's confirmation at
implementation.

### The seam in the particle filter

```rust
// sim/src/inference/particle_filter.rs (high-risk file)

/// Where the swarm starts.
pub enum SwarmStart<'a> {
    /// Every particle drawn from the initial-state law at `t_start` (today).
    InitialLaw,
    /// The swarm begins after stop `stop` of the observation axis, at time
    /// `checkpoint.t`, with the given particles and random streams. Stops at
    /// or before `stop` are not visited and hold no record.
    At { stop: usize, checkpoint: &'a SwarmCheckpoint },
}

/// A swarm between stops: every particle's state and every per-particle
/// random stream the filter holds, and the clock.
pub struct SwarmCheckpoint {
    pub t: f64,
    pub states: Vec<ParticleState>,
    pub rngs: ParticleStreams, // process, prediction and prequential streams
}

impl SwarmCheckpoint {
    /// `n` copies of `restart`, with fresh streams from `seed`, exactly as
    /// `InitialLaw` would construct them.
    pub fn replicate(restart: &RestartState, n: usize, obs_model: &..., seed: u64, binomial: BinomialAlgorithm)
        -> Result<SwarmCheckpoint, SimError>;
}

pub fn bootstrap_filter_recording_at<P: ProcessModel<State = ParticleState>>(
    process: &P,
    obs_model: &(dyn ObservationModel<ParticleState> + Sync),
    params: &[f64],
    config: &SMCConfig,
    seed: u64,
    record_at: &PrequentialStops,
    start: SwarmStart<'_>,                 // new; every existing caller passes InitialLaw
) -> Result<PFilterResult, SimError>;
```

Under `At`, the filter refuses a `stop` whose time differs from `checkpoint.t`
by more than `TIME_TIE_EPS`, refuses a `record_at` that asks for a stop at or
before `stop`, places each `OpenBin` in its slot by stream name, sets every
log-weight to zero, and enters its stop loop at `stop + 1`. The effect cursor is
positioned by `effect_idx_at(t)` as it is at the start of every window today, so
an effect at the stop's own time, already applied by the step that ended there,
does not fire again. Everything after that is the existing loop.

The forecast driver keeps binding the conditioning rows and the targets into one
observation model, so the stop axis, the target reads, the death check and the
held-out likelihoods are the same object for both sources; only the swarm at the
origin differs. This is the shared substrate the `sim-and-inference` rule asks
for: there is no second propagation loop to drift.

For the test below the filter also returns, when asked, the `SwarmCheckpoint`
after a given stop (after its resampling). That is the substrate the deferred
"filter-and-branch and resumable filters" item of the prediction-requests
proposal needs, and nothing else in this proposal reads it.

### The ensemble at the origin

```rust
// fit/origin_ensemble.rs (new)

/// One posterior draw at the forecast origin: its parameters and the restart
/// state the fit stored with it, in one value so a pairing cannot slip.
pub(crate) struct OriginDraw {
    pub draw: DrawRef,             // its draws.tsv row and (chain, draw) key
    pub params: Vec<f64>,          // the compiled model's parameter vector
    pub state: sim::inference::RestartState,
}

pub(crate) struct OriginEnsemble {
    origin: f64,
    draws: Vec<OriginDraw>,        // the selected draws, in selection order
    counts: EnsembleCounts,
    digest: store::Key,            // over origin, keys, parameters and states
}

/// The draw counts a forecast from the fit's states reports.
pub(crate) struct EnsembleCounts {
    /// Draws in the cloud, after any chain selection.
    pub posterior: usize,
    /// Of those, draws with a stored restart state.
    pub with_state: usize,
    /// Draws the forecast runs.
    pub selected: usize,
}

impl OriginEnsemble {
    pub(crate) fn from_fit(
        posterior: &PosteriorDraws,
        restart_files: &RestartStates,     // every chain's restart_states.tsv
        selection: &[usize],               // subsample_indices over the cloud
        plan: &ForecastPlan,
        partition: &TrainingPartition,
    ) -> Result<OriginEnsemble, OriginRefusal>;
}
```

`from_fit` is the only constructor and checks, refusing on the first failure
with the draw named by its `(chain, draw)` key and its `draws.tsv` row:

1. **Every draw in the cloud has a state.** `with_state == posterior`. A
   shortfall is refused, naming how many and which chains, and the forecast does
   not run on the others. Selection is then the same strided `subsample_indices`
   over the same cloud the filter source uses, so the two sources forecast from
   the same draws.
2. **Exact pairing.** For each selected draw, the stored row's `(chain, draw)`
   equals the draw's key, and each estimated parameter written in the row equals
   the value in `draws.tsv` byte for byte as written.
3. **Terminal time.** Each state's `t` equals `plan.origin()` within
   `TIME_TIE_EPS`, and `plan.origin()` equals `partition.extent()`.
4. **The conditioning rows are the training rows.** The plan's conditioning rows
   equal the training partition by row count and digest per stream
   (`plan.conditioning().prefixes()`), and the file header's partition digest
   equals the partition the fit recorded.
5. **Completeness.** Each state's counts have the model's integer-compartment
   count; its bins name exactly the observation model's interval streams.
6. **Bins against targets.** For every target that begins before the origin, its
   stream's bin opened at the target's start. A stream with such a target whose
   bin opened at another time cannot be forecast from this state: it is refused
   as a stream, under the stream-level policy of the prediction-requests
   proposal (d_kbvqs5eq6o), with a reason that names `--state-source filter`. A
   stream whose first target begins at the origin starts that target with an
   empty bin, as the filter does.

The driver then takes the ensemble in place of the parameter sets:

```rust
// fit/forecast_driver.rs, before
pub(crate) fn fixed_origin_forecast(plan, training, held_out, compiled,
    param_sets: &[Vec<f64>], config) -> Result<Forecast, ForecastFailure>;

// after
pub(crate) enum OriginInputs<'a> {
    /// Each draw's filter runs from `t_start` through the conditioning rows.
    Filter { param_sets: &'a [Vec<f64>] },
    /// Each draw starts at the origin from the state the fit stored with it.
    Fit(&'a OriginEnsemble),
}
pub(crate) fn fixed_origin_forecast(plan, training, held_out, compiled,
    origin: OriginInputs<'_>, config) -> Result<Forecast, ForecastFailure>;
```

Under `Fit`, draw m's filter is called with
`SwarmStart::At { stop: <the origin's index on the axis>, checkpoint:
SwarmCheckpoint::replicate(&state_m, config.n_particles, …, draw_seed(base_seed, m), …) }`.
The sample layout `s = draw · R + replicate` is unchanged, with R the replicate
count (decision brief `pgas-replicates`), so the bands, `forecast-samples.tsv`
and the score's `Mixture::complete(n_draws, R)` read the same arrays.

`StateConditioning` keeps the statistical record and loses the method:

```rust
// before (fit/forecast_driver.rs:42-49)
pub(crate) struct StateConditioning(Kind);
enum Kind { Filtered { through: f64, valued_through: Option<f64>, rows: Vec<RowPrefix> } }

// after
/// The rows the state at the origin is conditioned on.
pub(crate) struct StateConditioning { through: f64, valued_through: Option<f64>, rows: Vec<RowPrefix> }

/// How that state was computed, with what each method reports.
pub(crate) enum StateComputed {
    Filter { n_particles: usize, last_assimilation: Vec<Option<LastAssimilation>> },
    Fit { counts: EnsembleCounts, digest: store::Key, replicates: usize },
}

pub(crate) struct Forecast {
    pub plan: ForecastPlan,
    pub state: StateConditioning,
    pub computed: StateComputed,     // replaces `last_assimilation` on Forecast
    // … the other fields as now
}
```

A filter ESS under the fit source, or ensemble counts under the filter source,
is then unrepresentable. Scenario arms keep their static refusal of an arm that
differs from the fitted model before the origin (`build_arms`); under the fit
source there is no pre-origin filtering to compare, so `check_shared_past` has
nothing to check and is skipped for that source, and every arm starts from the
same states by construction.

### Manifest and identity

`forecast.json`, before (`fit/forecast_output.rs:1191-1197`, `:1227`):

```json
"conditioning_rows": { "conditioning": "filtered", "through": {…}, "streams": […] },
"filter_diagnostics": { "n_particles": 500, "last_assimilation": […] }
```

after:

```json
"conditioning_rows": { "through": {…}, "streams": […] },
"state_source": {
  "resolved": "fit",
  "requested": "default",
  "draws": { "posterior": 4000, "with_state": 4000, "selected": 200 },
  "replicates_per_draw": 500,
  "ensemble_digest": "…",
  "restart_states": "pgas/chain_*/restart_states.tsv"
}
```

Under the filter source `state_source` reads
`{ "resolved": "filter", "requested": …, "particles": 500 }` and
`filter_diagnostics` stays as now. The schema tag moves from
`camdl.forecast/v10` to `v11`.

The prediction's identity holds the resolved source and the ensemble digest:
`PredictOptions` (`fit/predict.rs:5194`) gains

```rust
/// The state source a forecast resolved to; absent outside a forecast.
#[serde(skip_serializing_if = "Option::is_none")]
pub state_source: Option<StateSource>,
/// Under the fit source, the digest of the selected draws' keys,
/// parameters and restart states.
#[serde(skip_serializing_if = "Option::is_none")]
pub origin_ensemble: Option<String>,
```

Both enter the identity's `settings` and the address key. The requested form
(default or flag) is presentation and stays out of both, so `--state-source fit`
on a PGAS fit and no flag address the same output. The digest follows
`simulate --init-state fit`, which keys on the content of the ensemble rather
than on every option that shapes the selection (`main.rs:791-797`); here the
selection is already a function of the run, `--n-draws` and the chain selection,
all in the identity, and the digest makes that a checked fact rather than an
argument. Stored predictions of PGAS fits re-key, because `settings` gains
`state_source`.

### What is out of scope, and how it composes later

- **Later origins and supplied rows.** A forecast from `--origin` after the
  training end, or with `--data` rows after it, needs a state conditioned on
  rows the fit did not see. Composed with this design it is a restart from the
  fit's state at the training end followed by a filter through the supplied
  rows: `SwarmStart::At` at the training-end stop with N replicates of the
  draw's state, the filter assimilating the rows after it, and the draws
  reweighted as `--parameter-update` says. The filter then runs only over the
  post-training rows. That combination changes what the replicates represent (a
  filter swarm seeded from one exact state) and needs its own measurement; it is
  a follow-up proposal, not admitted here.
- **Targets that begin before the origin at a time other than their stream's bin
  opening.** These need flows over an arbitrary window before the origin, which
  a terminal restart state does not hold (below, "Storage").
- **PMMH.** A PMMH chain can keep one particle's terminal state sampled from its
  filter at each accepted proposal; the pair is a draw from the joint posterior
  in the PMMH sampler of Andrieu et al. (2010, §2.4), and pomp's `pmcmc` tracks
  such a trajectory. It would make the fit source available for PMMH fits with
  the same restart state type. Follow-up.
- **`simulate --init-state fit`** reads `trajectories.tsv`'s last rows, uses
  only the subset with a saved path and reports the subset in a console line.
  Once `restart_states.tsv` exists it should read that file through the same
  reader, so one representation of a draw's terminal state remains and every
  draw is forkable. That changes `simulate`'s identity type (`InitStateEnsemble`
  gains the bins) and its behaviour; it is stage 6 below, after the measurement.

## Storage: terminal restart states, not more trajectories

The question is what the fit should store so that forecasts, and later uses, can
start from the sampler's states.

| Stored per retained draw                                 | Size per draw                                                                   | What it enables                                                                                                                                      |
| -------------------------------------------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| nothing (today, for draws outside the path subset)       | 0                                                                               | the filter source only                                                                                                                               |
| full substep path (today, for about 200 draws per chain) | (substeps + 1) × (5 id + compartments + transitions + incidence streams) fields | smoothing summaries, `value_at(…, last_obs)` quantities, plots, a restart at the end of the path and, with a replay, a restart at any stop before it |
| restart state at the training end (proposed)             | compartments + interval bins + estimated parameters + 3 fields                  | the fit source for every draw, at the training-end origin, for targets that begin at the origin or at their stream's bin opening                     |
| last W substeps of the path                              | W × (compartments + transitions + …) fields                                     | as the restart state, plus targets that begin within W before the origin at any boundary                                                             |

Worked sizes, by arithmetic from the column layout (not measured):

```text
sir20 oracle model, 42 training days, dt = 1
  path:     43 rows x 11 columns            =       473 fields per draw
  restart:  1 + 3 + 1 bin + 1 opening + 1 θ =         7 fields per draw

polio 12-patch model of docs/dev/notes/2026-06-14-pgas-trajectory-io-bottleneck.md
  path:     1456 rows x 723 columns         = 1,052,688 fields per draw
  restart:  about 145 counts + bins + θ     =   about 180 fields per draw
  4 chains x 1000 retained draws:
    restart states for all draws            ≈ 0.7 M fields
    paths for 200 draws per chain (default) ≈ 842 M fields
    paths for all draws                     ≈ 4.2 G fields
```

A restart state is about four orders of magnitude smaller than a path on the
larger model. Storing one for every retained draw makes the fit source available
for the whole cloud at a cost below the existing default path output, and it
removes the subset problem: without it, a forecast from stored states would run
on a systematically thinned subset of the cloud or mix sources, both of which
D4's answer forbids. Storing more full paths buys the same availability at about
6000 times the cost and adds only uses the paths already serve for a subset. The
trailing window has a real use (targets of a stream that stopped reporting more
than one period before the origin), but it has no consumer in this proposal and
its size depends on a window nobody has chosen.

Recommendation: store a restart state for every retained draw, keep
`n_trajectories` paths for the uses that read paths, and do not read terminal
states from `trajectories.tsv` for forecasts. Decision brief `pgas-storage`.

## Measurement

A new inference feature lands with its measurement (`CLAUDE.md`). The feature
lives on branch `feat/pgas-state-source` and merges only with
`docs/dev/notes/<date>-pgas-state-source-measurement.md`, cited from the merge
commit. The criteria below are fixed before any result is seen; a revision after
results is recorded as such in the note, as the stage 5 note does.

### Fixtures

- **The exact oracle.** `tests/external/reweighting_oracle/` (branch
  `pred-stage5-measure`, to merge to main first): the closed chain-binomial SIR
  of 20 people, weekly binomial reports with ρ = 0.9, one unknown β on a
  200-point grid, state (S, I) with 231 values. Training weeks 1–6 end on day
  42; the forecast targets weeks 7–12 from origin day 42, a reach of 42 days.
  The weekly bin opens at the origin, so the restart state has an empty bin.
  - `O33`, the committed data set (seed 33), on which the stage 5 filter was
    available in 50 of 50 replicates at 500 particles: the **healthy-filter**
    fixture.
  - `O73`, scanned data set seed 73, on which the filter was refused in 10 of 10
    replicates at 500 particles: the **collapsing-filter** fixture.
  - `O50`, all 50 usable scanned data sets, for availability.
- **A two-stream fixture** for the open-bin path, committed beside the oracle:
  the same model with a second, daily stream of reported recoveries through day
  45 while weekly cases end on day 42, and one scheduled intervention at day 45.
  Its weekly target [42, 49) begins before the origin, at its bin's opening. It
  has no exact answer; it serves C1 and C6.

The oracle gains one output, from the forward algorithm it already runs
(`gen/oracle.py`): `ref/terminal_posterior.tsv`, p(β_j, S_42, I_42 | y_{1:6}),
and `ref/forecast_predictive.tsv`, for each target week w = 7…12 and count y,
P*_w(y) = Σ_j Σ_x p(β_j, x_42 | y_{1:6}) p(y_w = y | x_42, β_j), propagated with
no assimilation after day 42.

### Estimators

Each PGAS fit uses 4 chains and the oracle model's priors; each forecast uses M
= 200 draws.

```text
G_fit      camdl predict --horizon 42 --state-source fit, R = 500 replicates per draw
G_filter   camdl predict --horizon 42 --state-source filter, N = 500 particles, same fit and draws
G_exact    200 pairs (β, x_42) drawn iid from ref/terminal_posterior.tsv, run through the
           same restart driver (a harness), R = 500: the driver's error alone
G_ref      Σ_m P*_w(y | β_m) / M at the fit's draws, from the oracle: the error of the
           fit's parameter draws alone
G_shuffle  G_fit with the states permuted across draws: a sensitivity check of the pairing
```

The error measure is the expected CRPS excess the stage 5 note adopted (D26),
because a sample predictive can give zero probability to counts the oracle
reaches, which makes a divergence infinite: for target week w, excess_w =
Σ_{k=0}^{20} (F̂_w(k) − F*_w(k))², with F̂_w the empirical distribution of the
forecast's M·R draws and F*_w the oracle's. A forecast's error is the mean over
w = 7…12. The note also reports the excess of an iid sample of size M·R from P*,
the Monte Carlo floor.

### Criteria

- **C1, restart exactness (must hold, no tolerance).** On `O33` and on the
  two-stream fixture, at three seeds: a filter run from `t_start` with its
  checkpoint taken after the origin stop, and a second run started from that
  checkpoint with `SwarmStart::At`, write bit-identical predictive draws,
  held-out log-likelihoods and death checks at every stop after the origin. This
  is the executable proof that the restart carries the complete state; it fails
  on an omitted bin, a misplaced effect cursor or a clock off by an ULP.
- **C2, the refusals (must hold).** A test per check of
  `OriginEnsemble::from_fit` and per refused row of the resolution table, each
  mutation-checked: a shuffled parameter column, a state one substep short of
  the origin, a missing row, a bin of another stream, a supplied row after the
  training end, `--state-source fit` on a PMMH fit.
- **C3, the stored states are the right distribution.** On `O33`, in each of 20
  fits with different seeds, the total-variation distance between the empirical
  joint distribution of (β grid cell, S_42, I_42) over the fit's retained draws
  and `ref/terminal_posterior.tsv` is below the 99th percentile of the same
  distance for an iid exact sample whose size is the fit's rank-normalised
  effective sample size of I_42. Passes if it holds in at least 18 of 20 fits.
- **C4, non-inferiority on the healthy fixture.** On `O33`, over 20 fits, the
  paired difference error(G_fit) − error(G_filter) has a 95% Student-t interval
  whose upper bound is below 10% of the mean error(G_filter).
- **C5, availability.** On `O50`, one fit per data set: G_fit produces a
  forecast for every fit that completed. Any refusal fails the criterion. The
  note reports G_filter's availability beside it, with each refusal classified
  as gh#1428 classifies them (a training row given zero likelihood; particles
  lost to a step failure), at 500 and 5000 particles.
- **C6, the collapsing fixture.** On `O73`, over 10 fits: G_fit is available in
  10 of 10, and the paired difference error(G_fit) − error(G_exact) has a 95%
  interval whose upper bound is below 10% of the mean error(G_exact). On the
  two-stream fixture, G_fit and G_filter agree: for each target, the difference
  of their means is within three times its Monte Carlo standard error (batch
  means over draws), in at least 95% of targets.
- **S1, sensitivity (reported, not a criterion).** On `O33`, error(G_shuffle)
  exceeds error(G_fit) with a paired interval excluding zero. If it does not,
  the note says the oracle comparison cannot detect a mispairing on this model,
  and C2's pairing check is the only evidence of pairing.

G_ref and G_exact are reported beside every comparison, so the note can say how
much of G_fit's error comes from the chain's parameter draws, from its states,
and from the replicates.

**Consequences fixed in advance.** If C1 or C2 fails, nothing merges. If C3, C4
or C6 fails, the fit source merges as opt-in only: the default stays `filter`
for every fit, and the note records which criterion failed. If C5 fails, the
cause is investigated before merging, since a fit-source refusal on a completed
fit means a draw without a state.

## Stages

Each stage is one commit or a short series, green before the next.

| Stage                          | Change                                                                                                                                                                   | Test                                                                                                                           |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------ |
| 1. The filter seam             | `SwarmStart`, `SwarmCheckpoint` and the checkpoint record in `sim/src/inference/particle_filter.rs` (high-risk); every existing caller passes `InitialLaw`               | C1; every existing filter test unchanged; a forecast written before and after is byte-identical                                |
| 2. The fit's restart states    | `RestartState::at_end_of`, `restart_states.tsv` written and appended on resume, counts in `pgas_summary.json`; `PgasIdentity` version 2 (maintainer confirms the re-key) | the replayed bins equal the sum of `inc_<stream>` over the same substeps of `trajectories.tsv`, on a fit that saves every path |
| 3. The ensemble                | `OriginEnsemble::from_fit` and its six checks                                                                                                                            | C2's ensemble tests                                                                                                            |
| 4. Resolution and the driver   | `StateSource`, `--state-source`, `ResolvedStateSource::resolve`, `OriginInputs`, `StateComputed`, manifest v11, `PredictOptions` fields                                  | C2's resolution tests; a filter-source forecast is unchanged against a binary built before stage 1                             |
| 5. The measurement             | oracle outputs, the harness for G_exact, the note                                                                                                                        | C3–C6, S1                                                                                                                      |
| 6. `simulate --init-state fit` | reads `restart_states.tsv` through the stage 3 reader; the last-row reader of `trajectories.tsv` is deleted                                                              | the gh#697 tests, now with every draw forkable                                                                                 |

The default named in the resolution table takes effect only at the merge, and
only if C3, C4 and C6 pass; until then the branch resolves the default to
`filter` and the fit source is asked for by flag.
