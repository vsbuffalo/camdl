# Prediction requests: conditioning, origins, targets and parameter weights

Status: Implemented (962be48d2)

Builds on: `2026-11-23-prediction-and-scores.md` (implemented), whose deferred
item "Forecasts from many origins" this document prepares for without
implementing, and `2026-11-27-score-layouts.md` (implemented). Amends: the
decision to reweight posterior draws in held-out one-step scores (d_iuui4asxw2),
which moves from `camdl score` to `camdl predict` and gains a flag to turn it
off; and `docs/engineering/forecasting.md` §1.2–1.5, §3.4–3.5 and §4.4.

Claims about current behaviour are marked _verified_ (read, with the file and
line) or _inferred_. Paths are under `rust/crates/cli/src/` unless given in
full.

## Summary

`camdl predict --mode free-forward|one-step|forecast` names three combinations
of independent choices: whether observations are assimilated into the latent
state, from which origin each prediction is issued, and what is predicted. This
proposal resolves every prediction request once into a typed request with those
three choices as fields, gives every predicted row the same record of what it
was predicted from (its origin, its conditioning rows and its parameter
weights), and moves everything that conditions a prediction, held-out
observations included, to the prediction side of the boundary with
`camdl score`. On the command line `--mode` is replaced by
`--condition none|filter`, `--horizon` and `--origin`.

It adds one capability, a forecast from a single origin after the training rows,
with the rows between supplied as data, because it uses the same input as
held-out one-step predictions. Rolling and multi-horizon origins,
filter-and-branch execution and resumable filters are not built; the types leave
room for them as additions.

The terms used throughout (origin, conditioning rows, target, lead, parameter
source and weights) are defined in the appendix.

## What is wrong now

1. **The mode is interpreted in many places from the raw flags.**
   `PredictModeArg::` is matched at 46 sites outside `args/` (verified, by
   grep). `PredictOptions::of` derives the identity's `mode` string, one of
   `all`, `free_forward`, `one_step` and `forecast`, from the flags a second
   time (`fit/predict.rs:5142-5151`, verified; its comment says "this reads the
   same flags"). Omitting `--mode` is an unnamed fourth mode, "all applicable"
   (`args/types.rs:123`, verified).
2. **A forecast's origin is the training extent.** `ForecastPlan::new` sets
   `let origin = parameters.extent();` (`fit/forecast_plan.rs:354`, verified),
   and the driver refuses conditioning rows that are not exactly the recorded
   training rows (`fit/forecast_driver.rs:577-599`, verified).
3. **`camdl score` makes predictions no stored prediction holds.** A stored fit
   keeps its held-out rows' dates and not their values (`HeldOutDates`,
   `fit_store.rs:66-92`, verified), and a prediction's identity holds no data
   value beyond what the fit recorded (`fit/predict.rs:2495-2502`, verified).
   The one-step predictions of held-out rows, which depend on the held-out rows
   before them, are therefore made inside `camdl score`
   (`fit/predict.rs:2795-2801`, `:5596-5622`, verified), and their bands exist
   only as the quantile columns of `scored_rows.tsv`. The planned draw weights
   would add a second dependence on held-out values inside the score.
4. **The three modes carry their origin in three different ways.** A one-step
   row records `assimilated_through` and no origin or lead; a forecast target
   records `origin`, `periods_ahead` and `lead`; a free-forward row records
   neither (`fit/scoring.rs:73-84`, verified).
5. **Free-forward past the data uses its own rule for future periods.** It
   repeats the most common gap between the stream's past row times, keeps only
   times on the output grid, and stops at the first step that misses the grid; a
   tail that ends before `simulate { to }` is not reported (`forecast_times`,
   `fit/predict.rs:4812-4863`, verified; the note at `:3461-3478` is printed
   only when the extension is empty). A forecast uses the declared rhythm
   (`stream_targets`, `fit/forecast_plan.rs:482`), and refuses a stream without
   one with "The spacing between past rows is not a declaration" (`:236-240`,
   verified). A free-forward row past the data is written with role `future`
   (`role_past_data`, `fit/predict.rs:192-195`) and scored, when an outcome
   matches it, with role `held_out` (`:4622-4628`, verified).

## Design

### The request

A request is resolved once, from the command line or a stored identity, into one
value, and nothing after resolution reads `--mode`-like flags.

```rust
/// One prediction request: what is assimilated, from which origins, of what.
pub(crate) struct PredictionRequest {
    conditioning: Conditioning,
    origins: Origins,
    targets: TargetSelection,
    parameters: ParameterUpdate,
}

/// Whether observations are assimilated into the latent state.
pub(crate) enum Conditioning { None, Filter }

/// The origin of each prediction.
pub(crate) enum Origins {
    /// Every prediction is issued from the start of the run.
    RunStart,
    /// Each data row is predicted from the latest observation boundary
    /// before it (below): one-step prediction.
    PreviousObservation,
    /// Every target is predicted from one origin.
    Single(OriginSpec),
}

pub(crate) enum OriginSpec {
    /// The end of the last training row, `NA` rows included.
    TrainingEnd,
    /// An observation boundary after the training rows, given as `--origin`.
    At(f64),
}

/// What is predicted.
pub(crate) enum TargetSelection {
    /// The data's own rows, in the bound files.
    DataRows,
    /// Each stream's declared periods ending after the origin, within the reach.
    Declared { reach: f64 },
}

/// Whether rows after the training rows change the draws' weights.
pub(crate) enum ParameterUpdate { Fixed, ImportanceReweight }

impl PredictionRequest {
    /// Admits the combinations camdl computes, and refuses every other one
    /// with a message naming it.
    pub(crate) fn new(..) -> Result<Self, Unsupported>;
}

/// Everything one `camdl predict` computes: one or more validated requests,
/// no two alike, which share a parameter source and data.
pub(crate) struct ResolvedPredict {
    requests: Vec<PredictionRequest>, // non-empty, distinct, in a fixed order
}
```

The default command on a stochastic fit resolves to two requests, free-forward
and one-step; there is no "all" variant of any field. Every predictive and
scored row names the request that produced it, by a `condition` column (`none`
or `filter`), which replaces today's `mode` column of the data-row files; the
data-row summary is keyed by it as it is by `mode` now. Requests on declared
targets are written to the target files, so `condition` together with the file
distinguishes every request admitted now. The identity's `settings` records the
resolved list.

The combinations admitted now:

| Conditioning | Origins               | Targets    | Today's name                       |
| ------------ | --------------------- | ---------- | ---------------------------------- |
| `None`       | `RunStart`            | `DataRows` | free-forward                       |
| `Filter`     | `PreviousObservation` | `DataRows` | one-step                           |
| `Filter`     | `Single(TrainingEnd)` | `Declared` | forecast                           |
| `Filter`     | `Single(At(o))`       | `Declared` | forecast from a later origin (new) |

`None` with `Single(_)` and `Declared`, a forecast from an unconditioned state,
is refused for now (below, "What is deferred"). `Filter` with `Single(_)` and
`DataRows`, and every combination with `RunStart` other than the first, are
refused.

The command line infers `origins` from the other choices (data rows imply
`RunStart` for `None` and `PreviousObservation` for `Filter`; `--horizon`
implies `Single`). That inference happens in resolution only; the request holds
the three choices as separate fields, so a later origin schedule is a new
`Origins` variant and a new admitted row, not a change to the others.

`ParameterUpdate` is a field of its own, separate from `Conditioning`: the
policy is applied wherever conditioning rows extend past the training rows. It
is set by `--parameter-update reweight|fixed`, and its default is
`ImportanceReweight` (d_iuui4asxw2). It yields equal weights wherever no
conditioning row is past the training rows: every free-forward prediction, every
one-step prediction of a training row, and a forecast from the training end.
Because the policy is separate, a comparison of two predictions that differ only
in `Conditioning` keeps equal weights in both at the training end, and isolates
state conditioning there.

### What each prediction records

Every predicted row, in a prediction and in a score, carries one record:

```rust
/// What one prediction was made from.
pub(crate) struct PredictedFrom {
    /// The time the prediction is issued from; leads are measured from it.
    origin: f64,
    /// Each stream's rows assimilated into the state, as row counts and
    /// digests; empty for free-forward.
    conditioning: Vec<RowPrefix>,
    /// The end of the latest conditioning row with a value; `None` when no
    /// row with a value was assimilated.
    conditioning_end: Option<f64>,
    /// The draws' weights at this origin.
    weights: WeightsAt,
}
```

It replaces `assimilated_through` in `CellKind::DataRow` and `origin` in
`CellKind::Target` (`fit/scoring.rs:76-84`). Lead is computed from it, not
stored beside it. The origin is a raw `f64` in model time, as every time in
`cli` is: there is no model-time newtype (verified: `Measures` is
`Instant(f64) | Period(Period)`, `fit/observed_rows.rs:26`; `ObsTimes` and
`SortedFiniteTimes` are lists, `sim/src/boundary_times.rs:58,130`). Introducing
one is a cross-cutting change outside this proposal; `PredictedFrom`'s fields
are private and named, so an origin and a conditioning end cannot be swapped at
a call site.

`conditioning` describes the rows actually handed to the filter, checked against
them (as `conditioning` does today, `fit/forecast_driver.rs:577-599`). It is not
the identity of the state: the state also depends on the parameter draw, the
model, the covariates, the seed, the particle count and `dt`, all of which are
in the prediction's identity already.

**The origin of each mode.**

- **Free-forward.** The start of the run.
- **Forecast.** The training end, or `--origin`. The origin of a forecast from
  the training end is the end of the last training row, `NA` rows included
  (d_lyyqvdw5uv), and its conditioning end is the end of the last training row
  with a value.
- **One-step.** The latest _observation boundary_ before the predicted row's
  end, where an observation boundary is a time at which some row of some stream
  ends, a row with value `NA` included; for the first row it is the start of the
  run.

The one-step rule follows the filter. The filter's stops are the union of every
stream's row ends and every declared period start inside the run
(`sim/src/inference/multi_stream_obs.rs:1395-1408`, verified). Before the first
stop it propagates from `t_start` (`sim/src/inference/particle_filter.rs:382`,
`:559-580`, verified). At each stop it records the predictive draws of every row
ending there before it reweights or resamples (`particle_filter.rs:686-700`,
verified), so rows of several streams ending at one time share one origin. At a
stop where every row is `NA`, it propagates and assimilates nothing
(`multi_stream_obs.rs:1500-1509`, verified). A stop that is only a period start,
where a running total resets and no row ends, is not an observation boundary: it
is a computational stop, and making it an origin would make one stream's leads
depend on another stream's period starts.

Examples, weekly rows labelled with the Saturday that ends them, daily rows one
day each, the run starting at the start of Sunday 5 January; each time below is
the end of the named day:

```text
fit                            row          origin            conditioning_end   lead
weekly only                    15 Feb       8 Feb             8 Feb              7 days
daily and weekly               15 Feb       14 Feb            14 Feb             1 day
weekly only, row 8 Feb is NA   15 Feb       8 Feb             1 Feb              7 days
weekly only, first row         11 Jan       start of 5 Jan    —                  7 days
```

A missing value changes the conditioning end and not the origin: the 8 February
row was due and carried no information, as a trailing `NA` training row moves a
forecast's origin and not its conditioning end.

**Leads in the summaries.** A one-step row's lead depends on every stream's row
ends, so the data-row summary stays keyed without lead, as
`2026-11-27-score-layouts.md` decided; `origin` and `lead` become columns of
`scored_rows.tsv` and `predictive/<stream>.tsv`, so that one-step and forecast
leads can be read and compared without special cases (d_zjul7bxst5, answered).

**Off-grid times.** The bootstrap filter steps exactly to every stop, including
a stop between grid times: each substep is `dt.min(next_boundary − t)` from the
current time (`sim/src/schedule.rs:302`, verified), so an off-grid stop shifts
every substep after it. Data rows whose ends are off the grid are refused only
under PGAS (`refuse_periods_off_the_grid`, `fit/runner.rs:1842-1880`, verified);
IF2, PMMH and the predictive filters step exactly to them. Scheduled
interventions and events fire on the grid anchored at `t_start`, moved to the
nearest grid time with a warning (`sim/src/effect_plan.rs:9-14`, `:75-112`), and
an observation stop does not move them (`particle_filter.rs:393-401`, verified).

So that this proposal adds no stepping rule, an origin is never a new filter
stop. A one-step origin is a row end, already a stop. A forecast's origin must
be an observation boundary (`--origin` must equal some row's end, and is refused
otherwise, naming the boundaries on either side), so it too is a stop already. A
covariate `hold` keeps applying from the origin, which is a stop, as now
(`sim/src/compiled_model.rs:407-412`, verified). An origin that is not an
observation boundary, such as a Wednesday after Saturday's rows, is deferred
(d_46yxbczm2p, answered).

**Targets can add stops.** The filter adds a stop at every declared period start
inside the run (`multi_stream_obs.rs:1395-1408`), and a forecast's targets are
declared periods, so a target's start is a stop. A target that ends after the
origin can begin before it, and its start is not always an observation boundary:

- a declared tiling places periods at `a_start + k·span` from the stream's last
  row (`fit/forecast_plan.rs:498-526`, verified), so when that stream stopped
  reporting more than one period before the origin, the first target begins at a
  time that is no row of that stream ends;
- an `emit_schedule` target begins at the schedule time before its end
  (`:536-545`), which need not be a row end;
- a window-column stream without an `emit_schedule` takes its held-out rows'
  periods as targets (`:527-535`), and they can begin at any time.

A stop before the origin at a time where a step would not otherwise end shifts
every later substep (`sim/src/schedule.rs:302`), and so changes the filtering
history through the conditioning rows. This happens in today's forecast. This
proposal refuses it: a target whose start lies before the origin must start at
an observation boundary or at `t_start`, and is refused otherwise, naming the
target and the boundaries on either side. The refusal adds no stepping rule; it
can refuse a stream a forecast that runs today, when the stream stopped
reporting while another continued (one case among the repository's tests).

The rule does not depend on the step grid. A stop between boundaries shifts the
later substeps only when it falls off the grid; at a grid time the likelihood
increments are the same with and without it (measured on a daily-step fixture).
The rule refuses both, so that whether a target is admitted does not depend on
`dt` or on where an earlier off-grid stop moved the grid; a grid-dependent rule
waits for a general treatment of off-grid times. The refusal's message does not
offer `NA` rows as a neutral remedy: giving the stream rows up to the origin
adds observation boundaries, which are filter stops, and can change the stepping
of the run and so its results.

**What a stream-level refusal does** (d_kbvqs5eq6o). This refusal is one of the
refusals of a single stream, with a stream that declares no rhythm and a stream
whose schedule conflicts with its rows, and all of them follow one policy. When
the forecast is of every applicable stream, a refused stream is left out, with a
warning, and the refusal is recorded in `report.json`; its training rows still
condition the filter, and the forecast driver refuses to run unless it is handed
every bound stream. When the stream was asked for, the request is refused and
nothing is written. When no stream can be forecast, the forecast is refused.

A stream is asked for when `--stream` names it or when `--design` gives it a
design (d_bhz5fzwhn6): supplying a file for a stream is as deliberate as naming
it. And a stream named with `--stream` that produces nothing, for a reason known
before anything is computed, refuses the request in every kind of prediction,
free-forward and one-step included (d_4i4h7v43ek): a named stream with no target
within the reach, and a named stream the fit binds no data to. Before, such a
stream was recorded as a failure, the other streams were written, and the exit
status was 1. A failure that happens during the computation, after other streams
are done, keeps that behaviour.

Stops after the origin, at target starts and ends, shift the substeps of the
simulation after the origin, so forecasts of different reach can differ slightly
on targets they share; that is today's behaviour and is unchanged (inferred).

### Parameter treatment

#### What reweighting is

A fit produces draws θ₁, …, θ_S from the training posterior p(θ | y_train). A
prediction made after more rows y_C have been observed, the conditioning rows,
should average over the posterior given those rows too:

p(y | y_train, y_C) = ∫ p(y | y_train, y_C, θ) p(θ | y_train, y_C) dθ.

The first factor is what the filter computes for each draw: it assimilates y_C
into the state, at that draw's parameters. The second factor is the updated
posterior, which the stored draws do not sample. Bayes' rule relates it to the
posterior they do sample:

p(θ | y_train, y_C) ∝ p(y_C | y_train, θ) × p(θ | y_train).

So the stored draws can stand in for draws from the updated posterior if each is
weighted by how probable it made the new rows,

w_m ∝ p(y_C | y_train, θ_m), w̃_m = w_m / Σ_k w_k,

and the prediction becomes the weighted mixture

p̂(y) = Σ_m w̃_m p(y | y_train, y_C, θ_m).

This is importance sampling, with the training posterior as the proposal and the
updated posterior as the target. It approximates what refitting on y_train and
y_C would give, without running the MCMC again. Equal weights, the frozen
alternative, let the new rows update each draw's state but treat them as having
taught nothing about θ.

A small example: three draws of the transmission rate, and the log-likelihood
each gives the conditioning rows.

```text
draw   β      log p(y_C | y_train, β)   relative weight   normalised weight w̃
1      0.30   −12.0                     e^−1.5 = 0.223    0.178
2      0.35   −10.5                     1                 0.798
3      0.40   −14.0                     e^−3.5 = 0.030    0.024
```

The draw that predicted the new rows best carries 80% of the prediction, where
the frozen prediction would give each draw a third.

**In one-step mode the weights change at every row.** The prediction of held-out
row t uses the held-out rows before it as conditioning rows, so its weights are
w_m(t) ∝ p(y_{T+1:t−1} | y_{1:T}, θ_m), and they sharpen as rows accumulate.
With these weights each row's log score is log p(y_t | y_{1:t−1}), and by the
chain rule the scores sum to

Σ_t log p(y_t | y_{1:t−1}) = log p(y_{T+1:K} | y_{1:T}),

the probability of all the held-out rows given the training rows: the
prequential likelihood of Dawid (1984, _J. R. Stat. Soc. A_ 147(2):278–292, §7),
on the log scale, and the quantity leave-future-out cross-validation estimates
when it starts from the first held-out row (Bürkner, Gabry and Vehtari 2020, Eq.
3, whose sum starts after a chosen minimum number of observations). With equal
weights the sum is not this quantity, because each row's prediction ignores what
the earlier held-out rows say about θ.

**When it fails.** If the new rows are very informative, a few draws carry
nearly all the weight: the stored draws do not cover the region the updated
posterior occupies, and the mixture rests on too few of them. The effective
sample size of the weights falls and the Pareto k̂ of their tail rises, which is
what the diagnostics below report; the remedy is to refit with the new rows. In
camdl the likelihoods p(y_C | y_train, θ_m) are not exact either: each is
estimated by the draw's particle filter, which adds noise to the weights, as the
subsections below describe.

#### Which predictions it changes, and turning it off

Reweighting changes only predictions made after conditioning rows past the
training rows; every other prediction has equal weights because there is nothing
to reweight by.

| Prediction                                     | Draw weights by default                                        |
| ---------------------------------------------- | -------------------------------------------------------------- |
| Free-forward, any row                          | equal                                                          |
| One-step prediction of a training row          | equal                                                          |
| One-step prediction of the first held-out row  | equal: no row after the training rows has been assimilated yet |
| One-step prediction of each later held-out row | reweighted by the held-out rows before it                      |
| Forecast from the training end                 | equal                                                          |
| Forecast from a later origin                   | reweighted by the rows between the training end and the origin |

On a reweighted row every output changes: the bands, the mean, the joint
samples, and the log score, CRPS, WIS, PIT and coverage.

`--parameter-update fixed` turns it off: the rows still update each draw's
state, and the draws keep equal weights. It exists to compare against the
reweighted prediction when the diagnostics mark weights unreliable, and it is
the "camdl today" baseline of the measurement. A prediction under `fixed`
records `WeightsAt::Fixed` at every origin after a conditioning row with a value
after the training rows, one-step and later-origin forecast alike, so it is
never mistaken for one where there was nothing to reweight by; `Fixed` is
recorded under `fixed` only, and the same origin under `reweight` is
`Reweighted`; its manifest and its score's manifest say that the parameters were
not updated, and a held-out one-step score under `fixed` is labelled as not the
prequential score, since its per-row log scores do not sum to log p(held-out |
training). The policy is part of the prediction's identity, so the two
predictions are stored apart. `camdl compare` refuses to difference a score
under `fixed` against one under `reweight`, as it refuses scores of different
modes.

#### The types

```rust
/// The parameter vectors the run draws from.
pub(crate) enum ParameterSource { Posterior(DrawSelection), Point(PointSource) }

/// The draws' weights at one origin.
pub(crate) enum WeightsAt {
    /// No conditioning row after the training rows has a value (there is none,
    /// or every one is `NA`), so no parameter update occurred: the posterior's
    /// equal weights.
    Equal,
    /// Conditioning rows with values after the training rows, under
    /// `--parameter-update fixed`: equal weights by request, not because
    /// nothing was learned. Never recorded under `reweight`, where the same
    /// origin is `Reweighted`.
    Fixed,
    /// One parameter point: there is no distribution to reweight; conditioning
    /// rows after the training rows update the state only.
    Point,
    Reweighted(Arc<ImportanceWeights>),
}

pub(crate) struct ImportanceWeights {
    /// Per draw, in the order of the draw selection: the log importance ratio.
    log_ratios: Vec<f64>,
    /// Pareto-smoothed, normalised to sum to 1.
    weights: Vec<f64>,
    diagnostics: WeightDiagnostics,
}

pub(crate) struct WeightDiagnostics {
    khat: Option<f64>,  // None where the tail cannot be fitted
    n_zero_ratio: usize, // draws held at weight 0 outside the smoothing
    threshold: f64,     // min(1 − 1/log10 S₊, 0.7), S₊ the draws with a positive ratio
    kish_ess: f64,      // 1/Σ w²: how concentrated the weights are
    r_eff: Option<f64>, // relative MCMC efficiency of the ratios; None where not estimable
    psis_ess: Option<f64>, // kish_ess × r_eff
    reliability: Reliability,
}

/// `Reliable`: k̂ was estimated and is at or below the threshold. A diagnostic
/// that could not be computed is `Unreliable`, with the reason.
pub(crate) enum Reliability { Reliable, Unreliable(Vec<WhyUnreliable>) }
pub(crate) enum WhyUnreliable {
    KhatAboveThreshold, KhatNotEstimable, FewerThanTenDraws, RelativeEfficiencyNotEstimable,
}
```

The source belongs to the run and the weights to each origin.
`ParameterUpdate::ImportanceReweight` is the default (d_iuui4asxw2).

**Which rows may update the weights.** For draw θ_m, the general importance
ratio from the training posterior to the posterior given the training rows and
the conditioning rows C after them is

w_m ∝ p(y_train, y_C | θ_m) / p(y_train | θ_m).

camdl computes only the case in which every row of C, of every stream, ends
after the training extent T, the latest end among all streams' training rows
(`TrainingPartition::extent`, `fit/training_partition.rs:355`). The filter's
estimate of the numerator then factorises at its stops, and the ratio is the
product of its likelihood increments at the stops s with T < s ≤ o. A
conditioning row that ends at or before T is refused, naming the row and T. For
example, with cases trained through week 6 and hospitalisations only through
week 4, hospitalisation rows for weeks 5 and 6 supplied to `predict` are
refused: their likelihood is not a product of increments after week 6. The same
condition is enforced today as an internal error in the held-out one-step pass
(`fit/predict.rs:5755-5769`, verified), unreachable from a file because a stored
fit and `--holdout-after` cut every stream at one row end, and the fit refuses a
`[data.holdout]` row that ends at or before T (`docs/engineering/forecasting.md`
§4.4). With conditioning data on `predict` it becomes reachable, and becomes a
refusal a user can meet.

**How the ratio is estimated.** The ratio is the product of the draw's own
filter's increments at those stops (`ll_increments`,
`sim/src/inference/particle_filter.rs:92-95`), taken from the same run that
produces the prediction. There is one increment per stop, so rows of several
streams ending at one time contribute one increment; an increment is 0 at a stop
where nothing is observed, and the weight lost there is counted at the next stop
where something is, so the weight lost while the filter passes trailing `NA`
training rows falls in the first conditioning row's term.

Because both parts come from one run, the ratio is not a quotient of two
independent estimates: it is exactly the product of the run's increments after
T. Conditional on the particle system at T, that product is an unbiased estimate
of ∫ p(y_C | x_T, θ) π̂ᴺ_T(dx_T), the likelihood of the conditioning rows under
the filter's particle approximation π̂ᴺ_T of the state at T, because a bootstrap
filter started from any initial measure estimates its likelihood without bias
(Del Moral 2004, _Feynman–Kac Formulae_, Springer, Proposition 7.4.1; Andrieu,
Doucet and Holenstein 2010, _JRSS-B_ 72(3), §5.1, give the same statement). The
step from that proposition to the conditional statement is this document's: the
particles after T are drawn from the particle system at T, so the rest of the
run is a particle filter started from that random initial measure. Its error
relative to p(y_C | y_train, θ) has two parts:

- **The approximation of the state at T.** π̂ᴺ_T differs from the filtering
  distribution, so the conditional expectation is biased, by an amount of order
  1/N in the particle count N.
- **Monte Carlo variance.** Given θ and the particles at T, the estimate varies
  from run to run. Self-normalised importance sampling with weights that are
  unbiased given θ still targets the right distribution as the number of draws
  grows (random-weight importance sampling; Tran, Scharth, Pitt and Kohn,
  "Importance sampling squared for Bayesian inference in latent variable
  models", arXiv:1309.3339, Theorem 1(i), which assumes independent draws of θ;
  camdl's draws are a subsample of MCMC chains, so the theorem covers them only
  with an ergodic-average extension this document does not prove). The variance
  therefore widens the weights, lowering their effective sample size and raising
  k̂, without biasing the target in the limit; at a finite number of draws it
  lets draws with a high estimate by chance carry too much weight.

camdl does not average log weights, so the downward bias of a log estimate,
stated in the previous draft, does not bear on the weights and is removed.
Whether reweighting brings the prediction closer to the updated posterior,
rather than mostly rewarding the filter's noise, is measured before it is on by
default (Tests, "the reweighting measurement").

The filter is the prediction's own, run from `t_start` for each draw with the
prediction's particle count (`--particles`, else the PMMH fit's count, else 500;
`fit/predict.rs:5276`, `:5305-5314`, verified), not the fit's filter state,
which PMMH does not store. The extended-space guarantee of SMC² (Chopin, Jacob
and Papaspiliopoulos 2013, _JRSS-B_ 75(3):397–426) covers a fresh filter run
from the start (its exchange step, §3.6.1), and is exact for any particle count,
when the weight's denominator is the likelihood estimate the draw was accepted
with in the fit. camdl's ratio divides by the same fresh run's own estimate of
the training rows' likelihood, so the guarantee does not cover it: camdl takes
the same-run ratio for its lower variance, at the cost of the 1/N bias above.
The exchange weight exists only for a PMMH fit that keeps each draw's accepted
log-likelihood; the measurement reports it beside camdl's ratio (estimator E4x,
d_xzyub2qnno). PGAS draws are weighted the same way as PMMH draws.

The rows that update the weights are the conditioning rows, the same rows the
filter assimilates. A later parameter-update policy that is not tied to state
assimilation, such as reweighting a free-forward prediction's draws by rows it
does not condition its state on, would need its own information set: the rows
behind the weights, recorded beside `WeightsAt` and in the identity separately
from the conditioning rows. Nothing in this proposal builds it, and `WeightsAt`
can gain that record without changing its variants.

This is importance sampling from p(θ | y_train) toward p(θ | y_train, y_C), with
a diagnostic. It is not the approximate leave-future-out procedure of Bürkner,
Gabry and Vehtari (2020, _J. Stat. Comput. Simul._ 90(14)), which also refits
when k̂ is too large; camdl does not refit.

**Pareto smoothing.** camdl's PSIS is a port of `psis()` from the R package loo,
and of the functions of the R package posterior that it calls, not only of its
tail fit. The reference is pinned to the CRAN releases current when stage 5
starts, recorded with the committed test vectors; the description below was read
from loo's development source (`DESCRIPTION` version 2.10.1.9000, which imports
`posterior (>= 1.7.0)`) and is rechecked against the pinned release. For each
origin's log ratios (`do_psis_i`, `R/psis.R`):

1. Subtract the largest log ratio.
2. Take the tail length M = ⌈min(0.2S, 3√(S/r_eff))⌉ (`n_pareto`); with M < 5
   the tail is not smoothed and k̂ is infinite (`enough_tail_samples`).
3. The tail is the M largest values. If its range is below
   `.Machine$double.eps / 100`, it is not smoothed, k̂ is infinite, and loo warns
   that the tail is constant.
4. Otherwise fit a generalized Pareto distribution to the exceedances over the
   cutoff with `posterior::gpdfit(…, sort_x = FALSE)`: the method of Zhang and
   Stephens (2009, _Technometrics_ 51(3)) with a weakly informative Gaussian
   prior on k centred on 0.5 (`wip = TRUE`) and `min_grid_pts + ⌊√M⌋` grid
   points (`min_grid_pts = 30`). A fit that returns no k gives k̂ = ∞.
5. With a finite k̂, replace the tail by the fitted quantiles at (i − 0.5)/M. The
   fit is on the ratio scale: the exceedances are exp(log ratio) − exp(cutoff),
   and each smoothed log ratio is log(fitted quantile + exp(cutoff)).
6. Truncate every log weight above 0 to 0 (the largest raw ratio, after step 1),
   and add back the largest log ratio.
7. Normalise. loo's `weights()` computes exp(lw − log Σ exp(lw)), which rounds
   at the scale of the log weights; camdl subtracts the largest log weight,
   exponentiates and divides by the sum, so equal log weights give exactly 1/S
   at any magnitude. The two agree with loo's output within 6.4e-14 relative on
   the committed vectors.

The threshold is min(1 − 1/log₁₀ S, 0.7) (Vehtari, Simpson, Gelman, Yao and
Gabry 2024, _JMLR_ 25(72), Algorithm 1): 0.5 at S = 100, about 0.57 at the
default 200 draws, 0.7 from S = 2000. Where loo defines its own threshold
function, the pinned release's function is the reference. An infinite k̂ is
`KhatNotEstimable`. With 25 or fewer draws loo never fits a tail (the tail is
shorter than 5 up to S = 20, and a tail of exactly 5 fails inside `gpdfit`), so
k̂ is never estimable there. The pinned releases are loo 2.10.1 and posterior
1.8.1. The port is tested against `loo::psis()` on committed vectors,
pathological ones included: constant ratios, one dominant ratio, ratios of `−∞`,
very large spreads, and S of 5, 10, 100 and 1000.

**Zero ratios and the smoothing** (d_nzt2wllehy). A draw whose ratio is zero is
held at weight 0 outside the smoothing, and the algorithm above runs on the S₊
draws with a positive ratio: the tail length, the threshold min(1 − 1/log₁₀ S₊,
0.7) and the fewer-than-ten rule all use S₊. The self-normalised estimate with
the zeros held at 0 is the estimate over the positive draws, so they are the
sample whose tail is fitted. loo's `psis()` run on all S draws, zeros included,
gives zero-ratio draws positive weight when the tail of the M largest values
reaches into them and the fit succeeds: with S = 200 and M = 40, between 161 and
169 zeros, where at 169 nine such draws carry 8.2% of the weight (loo 2.10.1:
`zero_ratio_weight` 0.0816 in the `zeros_s200_n0_169_loo_all` case of
`rust/crates/score/tests/fixtures/psis_loo_ref.tsv`). Partitioning the zeros out
is camdl's; each smoothing is loo's `psis()` on the positive ratios, and the
test vectors include that window.

**Dependence between draws.** The draws are a subsample of MCMC chains
(`--n-draws`, default 200), and successive draws are correlated. loo reads the
draws as chains of equal length, so the selection gives every chain the same
number: with K chains, the shortest of n_min draws, each gives q = min(⌊n/K⌋,
n_min), strided within the chain, and the n − q·K left over are not taken
(`--n-draws 200` over three chains replays 198); a stride over the whole cloud
would give 67, 67 and 66, which the smoothing refuses. The relative efficiency
`r_eff` that the tail length and the reported `psis_ess` take is the efficiency
of the ratios: `r_eff` = `ess_mean`(exp(log_ratios − max log_ratios)) / S, over
all S draws arranged by chain, a zero ratio entering as 0, with `ess_mean`
ported from the pinned posterior release and tested against it; camdl's
rank-normalised `ess_bulk` is not used. The values lie in [0, 1], so no draw is
dropped and a zero is unproblematic.

This departs from the wording of loo's `psis()` documentation, which asks for
the efficiency of the reciprocal ratios, and follows its reasoning. That wording
is written for leave-one-out, where the log ratio is minus a point's
log-likelihood, so the reciprocal ratio is the likelihood, and loo's `loo()`
documentation describes `r_eff` as the efficiency "for the likelihood". The PSIS
paper defines it on the ratios r(θ) (Vehtari et al. 2024, Appendix H, "the
effective sample size S_eff,MCMC for r(θ)"). In camdl's forward direction the
ratio is the likelihood of the new rows, so both point to the ratios. The
precedents for the forward direction are split and neither discusses the choice:
loo's leave-future-out vignette passes no `r_eff`, which is 1, and the
simulation code of Bürkner, Gabry and Vehtari (2020) passes the reciprocal. On
correlated chains (AR(1), 4 × 50 draws, 2000 replicates of one toy model) the
ratio form estimated a true relative efficiency of 0.165, 0.269 and 0.620 as
0.185, 0.309 and 0.714, and the reciprocal form as 0.472, 1.087 and 1.091: where
the likelihood of the new rows falls off faster in θ than the training
posterior, the reciprocal is heavy-tailed and its efficiency reads as near
independence.

`r_eff` enters the tail length, M = ⌈min(0.2 S₊, 3√(S₊/r_eff))⌉ as loo's code
has it (the paper has the floor), and the reported `psis_ess`; it does not enter
the threshold. With S₊ of 225 or fewer the tail length is ⌈0.2 S₊⌉ for any
`r_eff` up to 1, so at the default 200 draws it changes only `psis_ess`. Where
`r_eff` cannot be estimated it is reported as not estimable, with the reason,
and is never replaced by 1; the tail then takes ⌈0.2 S₊⌉, and the weights are
marked `Unreliable(RelativeEfficiencyNotEstimable)`. posterior's `.ess` gives no
estimate in five cases (`R/convergence.R` of posterior 1.8.1), and camdl treats
each as not estimable: fewer than three draws in a split chain, so fewer than
six per chain, where it returns `NA`; split chains of three to five draws,
chains of 6 to 11, where its autocorrelation loop never runs and it returns a
placeholder of half the split-chain draws whatever the values; ratios that are
constant or not finite, where it returns `NA`; a first lag pair at or below 0 (a
lag-one autocorrelation of −1 or below), which returns the same placeholder; and
an autocorrelation time below its bound 1/log₁₀ N, which it caps, returning N
log₁₀ N. With the draws a chain gives the selection, `r_eff` is therefore never
estimable below 12 draws per chain. Two effective sample sizes are reported,
with names and documentation that keep them apart from each other and from the
fit's MCMC ESS of a parameter: `kish_ess` = 1/Σ w̃², the concentration of the
normalised smoothed weights (Eq. 8), which does not see the dependence between
draws; and `psis_ess` = `kish_ess` × `r_eff`, as `psis_n_eff` computes it,
absent where `r_eff` is. The two factors have different denominators: `kish_ess`
is computed from the weights of all S draws, and since a zero-ratio draw has
weight 0 it counts only the S₊ draws of positive ratio and is at most S₊, while
`r_eff` is an effective sample size over all S draws, zeros included, divided by
S. Their product is an effective sample size that discounts the S₊ smoothed
draws by an efficiency measured on all S, which is not the same as an efficiency
of the positive ratios alone when many ratios are zero; camdl reports it so and
does not reconcile the two. loo keeps one `r_eff` for each observation and pairs
it with that observation's own summary; camdl uses one per origin for every
summary of that origin, a coarser approximation, and the specification says so.
Each origin reports the number and fraction of zero-ratio draws, S₊, k̂ and its
threshold, the tail length, `r_eff`, `kish_ess` and `psis_ess`.

**Unreliable and degenerate weights** (d_3upkutfrd2, d_bucqarwh7l, answered). A
prediction with finite, normalisable weights is kept, and marked unreliable
where its diagnostics say so; a prediction whose weights cannot be normalised is
refused; nothing falls back to equal weights. `Reliable` means a diagnostic was
computed and passed: a diagnostic that could not be computed marks the weights
unreliable. The rows below apply in order.

| Case                                                                                                                                                                      | What happens                                                                                                                                                                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| No conditioning row after the training rows, or none of them has a value (every one is `NA`, so no row carries likelihood information and camdl knows no update occurred) | `Equal`, recorded as such; `weights_reliable` is empty                                                                                                                                                                                                                |
| A parameter point                                                                                                                                                         | `Point`, recorded as such; the conditioning rows update the state only                                                                                                                                                                                                |
| A draw's filter gives a conditioning row after the training rows zero likelihood (every live particle gives the observed value density zero)                              | under `reweight`, the draw has weight exactly 0 at every later origin and the prediction continues (d_p5kcs5vtuw); the invariants are below. Under `fixed`, the prediction fails, as d_ouxfbolt5b decided: the draw keeps its weight and has no state to predict from |
| A draw's filter collapses on a training row, or loses every particle to a computational error                                                                             | the prediction fails: the first means the filter could not reconstruct the state the training rows condition, the second is not a likelihood estimate                                                                                                                 |
| Every draw's weight is zero                                                                                                                                               | the prediction is refused                                                                                                                                                                                                                                             |
| A non-finite or NaN log ratio by any other route                                                                                                                          | refused as an internal error naming the draw                                                                                                                                                                                                                          |
| Fewer than 10 draws                                                                                                                                                       | `Reweighted`, k̂ not estimated, `Unreliable(FewerThanTenDraws)`, whether or not the realised ratios are equal: with one draw they are equal trivially                                                                                                                  |
| The tail cannot be fitted (too short, too few distinct values, every realised ratio equal)                                                                                | `Reweighted`, unsmoothed, `Unreliable(KhatNotEstimable)`. Equal realised ratios in a finite sample do not show that the ratio is constant in θ                                                                                                                        |
| k̂ above the threshold                                                                                                                                                     | `Reweighted`, `Unreliable(KhatAboveThreshold)`; above 1 the message adds that the mean may not exist                                                                                                                                                                  |

**A zero likelihood estimate** (d_p5kcs5vtuw). A zero is an admissible value of
the particle filter's likelihood estimate, and the importance weight it gives,
zero, is the method's own; it is not a draw dropped by hand. On the
measurement's data set, 12% of draws had a zero estimate at 500 particles, at a
row their particles could not reach, though the exact likelihood is positive for
each. These invariants hold:

- **Only later predictions change.** A collapse while assimilating a row sets
  the draw's weight for the predictions made after that row. The draw's
  predictive samples and density for the row itself were recorded before the row
  was assimilated and stay in that row's mixture.
- **Only a zero likelihood after the training rows.** A zero on a training row,
  and a draw that loses its particles to computational errors, fail the
  prediction.
- **Zero stays zero.** A collapsed draw has weight exactly 0 at every later
  origin. Pareto smoothing is applied to the draws with a positive ratio and
  cannot give a collapsed draw weight.
- **All zero is refused.**
- **Collapsed draws are reported on their own.** Each origin's diagnostics carry
  the number and the fraction of collapsed draws, separately from the surviving
  mass of particles, and they enter the reliability marker.

How the relative efficiency that Pareto smoothing takes is computed when a ratio
is zero is stated under "Dependence between draws".

The weights are normalisable whenever some ratio is positive. Every predictive
and scored row carries `weights_reliable` (`true`, `false`, or empty under
`Equal` and `Point`); `weights.tsv` and the manifest carry each origin's
diagnostics and reasons; each summary row carries `n_unreliable`; and
`camdl compare` reports, for each model and each compared table, how many rows
rest on unreliable weights. `compare` does not refuse them.

**One mixture for every summary** (d_nlsrdwr7no, d_hooi2ncozn, answered). The
predictive distribution of a row is the empirical mixture of the draws and their
particles. Draw m has parameter weight w̃_m, N_m particles, and n_m of them live
when the row's prediction is recorded. A live particle has weight

u_{mi} = w̃_m / N_m,

and a dead one has weight 0. The weights sum to the surviving mass

s = Σ_m w̃_m n_m / N_m,

which is 1 when no particle is dead. Two distributions follow, and camdl reports
both and says which each summary is of:

- **The joint predictive, with survival.** Its density at the observed value is
  Σ_{m,i} u_{mi} p(y | x_{mi}, θ_m). Its log is the log score, the column
  `log_score`: the quantity the filter's likelihood increments estimate, the one
  the draw weights are built from, and the one summaries and `camdl compare`
  use. On a row where particles failed it is the density of the observation and
  of no computational failure together. Surviving the computation is not
  necessarily an event of the scientific model, so the score is labelled, not
  silently reinterpreted.
- **The survivor-conditional predictive.** The whole mixture divided by s:
  sample weights v_{mi} = u_{mi} / s. The bands, quantiles, CRPS, PIT, WIS,
  coverage and mean are of this distribution, since a distribution with missing
  mass has no quantiles, and so is the second score, `log_score_given_survival`
  = `log_score` − log s. They are labelled survivor-conditional.

The mixture is normalised once, over all draws. Normalising each draw over its
own live particles and keeping its weight w̃_m gives a different distribution
whenever draws differ in the fraction of particles that survive, and is not
done. Every scored row and band row reports s itself (`surviving_mass`), beside
the pooled counts `n_particles` and `n_live`; the mass and the counts differ
once draws are reweighted. A prediction or a score with any row of s < 1 prints
a warning naming the number of such rows and the smallest s, each summary row
counts them, and `camdl compare` reports them for each model.

What the particles' weights are was verified in the filter, not inferred:

- **Live particles are equally weighted when the predictive draws are
  recorded.** The filter resamples only at a stop where something is assimilated
  and the weights are not all equal
  (`sim/src/inference/particle_filter.rs:871`), and resets every weight to 0 at
  the end of every stop (`:930-931`). At a stop where every row is `NA`, or that
  is only a declared period start, a live particle's weight is set to 0 and
  nothing is resampled (`:629-636`). The predictive draws are recorded after the
  weights are set and before any resample (`:715-722`), so every live particle
  has the same predictive weight at every stop, after missing values and
  computational stops included.
- **Dead particles have weight 0.** A particle whose step fails (a recoverable
  `SimError` such as `NumericalCollapse` or `NegativeCount`,
  `degeneracy.rs:125-131`) is marked dead and held at log weight −∞ until the
  next resample (`particle_filter.rs:629-636`, `:890`). The filter records which
  particles are dead at each stop.
- **After the forecast origin no particle dies**: a non-finite weight there
  refuses the forecast (`fit/forecast_driver.rs:446-459`), so s = 1 for every
  forecast target.

The survivor-conditional mixture, with weights v, defines every sample-based
summary, weighted or not:

- the quantiles, by the weighted type-7 estimator of Akinshin ("Weighted
  quantile estimators", arXiv:2304.07265, §6), which averages the weighted
  empirical quantile function over a window of width 1/n*, n* = 1/Σv², and
  equals today's type-7 rule at equal weights (d_kmftquwhaf). Its result does
  not depend on the order of tied values; it pulls extreme quantiles toward the
  centre as n* falls, and the measurement note reports band widths under it and
  under a plotting-position rule;
- CRPS (below);
- the randomized PIT, from the weighted distribution function just below and at
  y;
- WIS and coverage, from the weighted quantiles;
- the predictive mean;
- the joint samples: `forecast-samples.tsv` keeps its `chain` and `draw` columns
  and gains `weight`, the sample's draw weight w̃_m divided by the number of
  samples the draw gives, so the weights of an arm's samples sum to one; it is
  not resampled. Each forecast table row carries `weights_reliable`, and
  `forecast.json` the origin's diagnostics under
  `conditioning_rows.draw_weights`, as a one-step prediction's manifest does.

A chain's own band (`--by-chain`, one-step rows only) under reweighting is the
mixture of that chain's draws at their pooled weights w̃_m, restricted to the
chain and renormalised to sum to one over it, so each chain's band is of the
same weights the pooled band uses. A chain all of whose draws have weight zero
at a row writes no band row of its own there. The weights are not smoothed per
chain: the Pareto smoothing and its diagnostics are those of the pooled draws.

The weighted rules equal today's rules at equal weights in exact arithmetic and
differ from them in floating point, by a relative 1e-16 to 4e-12 as measured on
the implementation. So that unweighted outputs do not change, a row on which
every live particle has the same weight v is summarised by today's unweighted
functions applied to the live particles' samples, and only a row with unequal
weights goes through the weighted ones. With equal draw weights and one particle
count for every draw, every row is of the first kind, whether or not particles
died.

**What this changes where a particle dies.** A fixture whose recovery rate
cannot be evaluated at one state reproduces the case: with 200 particles and a
Poisson observation, three of 63 one-step rows had 194, 169 and 180 live
particles, so s is 0.97, 0.845 and 0.90, and the two log scores of those rows
differ by −log s, 0.03 to 0.17 nats.

- **The one-step bands include dead particles.** `pool_one_step_draws` adds
  every finite predictive draw to the band pool without consulting the death
  mask (`fit/predict.rs:5465-5473`), while the score drops dead particles' draws
  (`draw_contribution`, `:6053-6066`). The bands and the scores of one row read
  different sample sets.
- **The one-step log score and the quantiles are of two distributions, and
  nothing said so.** The log score was the log mean over all N particles, with
  dead ones at −∞ (`fit/scoring.rs:256`): the joint density above. The quantiles
  came from the live particles only: the survivor-conditional distribution. Both
  are kept, each labelled, with the surviving mass beside them.

The first is fixed in stage 2. For the second, stage 2 first renormalised each
draw's log score over its own live particles, which the maintainer overruled:
that conditions on survival without saying so, makes the per-row scores exceed
the filter's likelihood, and is not the conditional distribution of the mixture.
The definitions above replace it.

The per-row joint log scores of a stream's held-out rows sum to the filter's
log-likelihood of those rows, which estimates log p(held-out | training), with
two qualifications that hold with or without failures: the parameter update is
approximate (importance weights on a finite set of draws, from estimated
likelihoods), and rows of several streams that end at one stop are each
predicted from the same origin, so their separate scores do not chain; the joint
row's score does.

Both summaries need to know which particles were dead when a row's prediction
was recorded. The filter keeps a death mask and did not record it, and inferring
death afterwards, from a joint log weight of −∞ beside per-stream densities that
are finite, misses a dead particle whose dead state gives the data zero density:
with a plain Poisson observation every dead particle looked alive, and the fixes
changed nothing. So the filter records its mask at each stop, as it stands when
the predictive draws are recorded, and the fixes read it (d_l6dwemizpd). This is
the one change this proposal makes to `sim/src/inference/particle_filter.rs`: it
records, and changes no weight, no resampling decision and no random draw, which
a test of bit-identical filter output holds.

**CRPS: which estimand.** Two quantities are close but distinct. The CRPS of the
stored mixture F̂ = Σ v δ_x is

CRPS(F̂, y) = Σ_i v_i |x_i − y| − ½ Σ_{i,j} v_i v_j |x_i − x_j|.

The fair estimator of Ferro (2014, _Q. J. R. Meteorol. Soc._ 140(683):1917–1923)
instead estimates CRPS(F, y) of the distribution the ensemble is drawn from, and
is unbiased for it when the S members are independent draws from F: the
correction term is unbiased for ½ E|X − X′| only when two distinct members are
independent. (That condition is derived here; Ferro's text was not available to
check whether he states independence or exchangeability.) camdl's unweighted
estimator is that fair estimator (`crps_sample_fair`,
`score/src/trace.rs:846-876`, verified), and its doc says it "is unbiased for
the underlying predictive's CRPS at finite ensemble size". That claim does not
hold for camdl's ensemble: particles within a draw share their parameter vector
and, after resampling, their ancestors, and draws from MCMC are correlated, so
the members are not independent (inferred; not measured). Dependence makes the
average |x_i − x_j| smaller than for independent members, so the fair correction
is too small to remove the bias, though it does not reverse it.

camdl keeps today's unweighted estimator, so existing scores do not change. For
a weighted prediction it uses

Σ_i v_i |x_i − y| − ½ Σ_{i≠j} v_i v_j |x_i − x_j| / (1 − Σ_i v_i²),

which equals the fair estimator at equal weights and converges to CRPS(F, y) as
the largest weight goes to 0. Its stated guarantees are only these two:
reduction to the unweighted estimator, and consistency. It is not unbiased: with
importance weights the members are not draws from F, and the correction 1 − Σ v²
counts members as if they were independent. At camdl's ensemble sizes the
correction is small. In a one-step or forecast score every draw contributes all
its live particles, so S = 200 draws × 500 particles gives Σ v² ≈ 1/(`kish_ess`
× 500), and the two estimands differ in the spread term by a relative amount of
order 10⁻⁴ (inferred from the sample counts, `fit/predict.rs:5947-5953`,
`fit/forecast_output.rs:764-765`). Stage 5 corrects the doc of
`crps_sample_fair` to state its independence assumption, and the specification
names the estimand of each.

The PSIS details above were checked against the paper (arXiv:1507.02646v9, the
version published in _JMLR_) and against the source of the pinned loo and
posterior releases. Tran et al., Chopin et al. (2013), Dawid (1984), Bürkner et
al. (2020) and Andrieu, Doucet and Holenstein (2010) were read; Del Moral's
proposition number is taken from three papers that cite it, not from the book;
Ferro (2014) and Zhang and Stephens (2009) were checked for their bibliographic
details only.

### The boundary between prediction and scoring

**Invariant.** Every predictive distribution `camdl score` evaluates is the
distribution of a stored prediction. The prediction determines the information
set, the parameter source and weights, the state distribution and the targets.
`camdl score` binds outcome values and evaluates them. It may recompute the
prediction to evaluate densities without storing every sample; the recomputation
adds no conditioning row and changes no weight.

**Same inputs, same machinery.** `camdl score` resolves the stored prediction's
`ResolvedPredict` from its identity, not from flags, and runs the same executor
`camdl predict` runs. The values it binds are typed apart from the values a
prediction conditions on:

```rust
/// Rows a prediction assimilates: part of its identity.
pub(crate) struct ConditioningRows { /* per stream, a prefix extending the training prefix */ }

/// Values a score evaluates predictions against; no filter reads them.
pub(crate) struct EvaluationOutcomes { /* per stream, the outcome rows' values */ }
```

The executor takes `ConditioningRows`; the scorer takes the predicted samples
and densities and `EvaluationOutcomes`. Today the binding hands outcome values
to the filter, which assimilates held-out rows (`fit/predict.rs:5751-5769`,
verified). Under this design every row a filter assimilates is already a
conditioning row of the stored prediction, and an outcome of a conditioning row
must equal its conditioning value (checked row by row, as `check_agreement` does
now, `score_command.rs:524-562`). Before it scores, `camdl score` requires the
recomputation's run id to equal the stored one and every stored file to be
reproduced byte for byte, including `weights.tsv` and the `PredictedFrom`
columns. Equal quantile bands alone would not show that two distributions are
equal; equal validated requests and effective inputs, run by one executor, do,
and the file comparison checks that the run was that one.

**How an outcome is evaluated** (d_hus2mjsh33). The filter has two kinds of
observation cell: a value it assimilates, which changes the particles' weights
and the resampling (`ObsCell::Scalar`), and a value it only evaluates, whose
density under each particle it records and which changes nothing after it
(`ObsCell::HeldOut`, `sim/src/inference/multi_stream_obs.rs:358-363`, verified;
forecast scores use it today). The filter keeps no record of its particles at
each stop, so a score evaluates densities inside the recomputation. A
conditioning row enters the recomputation as an assimilated cell, from the
prediction's own stored rows, and its density is recorded before it is
assimilated, as now. An evaluation outcome of a target row enters only as an
evaluated cell. No evaluation outcome is assimilated, and the filter's weights,
resampling and likelihood increments are the same with and without the outcomes.
Scoring without handing the filter any outcome value would need the filter to
record its particles' states at every stop, a change to
`sim/src/inference/particle_filter.rs` that this proposal does not make.

**Conditioning data enters `predict`.** `camdl predict` accepts conditioning
rows with `--data STREAM=FILE`, checked row by row against the stored training
rows. This gives held-out one-step predictions (`--condition filter --data`) and
forecasts from a later origin (`--horizon --origin --data`) the same input. A
held-out one-step score of a prediction that holds no held-out rows is refused,
with the `predict` command to run (d_nd5eho4czv, answered).

A fit can keep its held-out rows in a file of their own (`[data.holdout]`), and
then no one file begins with the training rows. `camdl predict` therefore also
accepts `--data-held-out STREAM=FILE`, a file of a stream's rows after the
training rows alone, with the meaning and the checks it has on `camdl score`:
every row ends after the training rows, and the file has the columns of the
stream's data file. The prediction stores the completed rows, so its identity is
the one the whole file would give; a stream is given by `--data` or by
`--data-held-out`, not both (d_6opyqxgwrg).

Conditioning data is for predictions from a stored fit. A prediction at a fixed
parameter point keeps its own `--data`, the observations the point is predicted
against, of which the rows after `--holdout-after` are parsed to find the cut
and then neither stored nor used (d_cistpnsify). A fixed point's free-forward
and forecast scores of rows after the cut are unchanged, since they evaluate
outcomes and assimilate none. Its held-out one-step score, which exists today
only because `camdl score` assimilates the rows after the cut itself, is
refused, with a message saying that one-step predictions past the training rows
need a stored fit.

A fixed point given `--holdout-after` records the rows after the cut as target
rows: their positions, dates, measurement intervals and the auxiliary columns a
likelihood reads, without their values, in the same form and the same file a
stored fit's prediction uses (d_jhk6p44f7e). Appending a row after the cut
therefore changes the prediction's identity, and changing only its value does
not. Those rows have role `held_out` in the prediction and in its score. Role
and provenance are separate: the prediction records whether its training extent
was read from a stored fit's record or declared by the user and not verified,
and a score of a fixed point says "held out as declared, not verified" from that
record. No role value is added.

The free-forward prediction of a fixed point predicts its target rows as rows of
their streams, each over what it measures and at the design columns its record
holds, as it predicts a stored fit's supplied target rows; a row after the cut
is therefore predicted whether or not the stream's declared periods past its
training rows include it (gh#1429). Two kinds of row have no valid prediction
and are refused, naming the rows: a row that ends after `simulate { to }`, and a
row with no value of a design column the likelihood reads. The refusal is a
stream-level refusal and follows the policy above (left out with a warning and
recorded in `report.json` as `held_out_rows_refused`; refusing the request when
`--stream` names the stream; refusing it when no stream is left). A stream left
out this way is left out of every request of the prediction, its one-step band
included, since the prediction has one stream selection; under a forecast the
refused stream's rows still condition the filter, which a fixed point's one-step
band would need a second selection to match.

**What enters the identity.** The effective conditioning inputs are the union,
over every request in the resolved prediction and every prediction it makes, of
the rows assimilated before that prediction is made:

- **free-forward:** none;
- **one-step:** every row ending at a stop before the last stop at which some
  row is predicted (a row is assimilated after it is predicted, so the rows
  ending at the last such stop condition nothing);
- **a forecast from origin o:** every row ending at or before o, the rows ending
  at o included, since they are assimilated before the targets are predicted.

Per stream, the identity takes those rows with their values and auxiliary
columns, as a cut `DataTable` (the form `cut_lines` makes,
`fit_store.rs:851-930`). Every other row a request predicts, a _target row_,
enters with its position, its dates and its auxiliary columns and without its
value, as `HeldOutDates` records dates now (`fit_store.rs:66-92`); the auxiliary
columns enter because a likelihood that reads one, such as
`binomial(n = tested)`, uses it to draw the prediction
(`fit/predict.rs:1455-1458`, verified). A row whose value is `NA` enters as what
it is: a conditioning row with value `NA` (it makes a stop and is part of the
row digest), or a target row. "Before" and "at" use the tolerance within which
the filter merges two stops into one, 1e-9, which the code names three times
(`TIME_TIE_EPS`, `OBS_SNAP_EPS`, and `BOUNDARY_EPS` in the filter); the
observation boundaries are computed once, by one type, with it.

Three readings of this rule, as implemented. The training rows are always among
a stream's conditioning rows, including those ending at the last stop of a
one-step request with no supplied rows: the fit already holds them, so the
identity is the same either way. Only supplied rows are recorded as target rows,
since a training row's value is in the identity through the fit. And the refusal
of a row that ends after `simulate { to }` applies to every row a request reads,
which for a forecast is the rows through its origin.

**The rows a one-step request predicts.** Every row of every bound stream, the
training rows and the supplied rows after them, up to the end of the run;
trailing `NA` rows are predicted and have no outcome. A supplied row that ends
after `simulate { to }` is refused. A forecast reads a supplied file only
through the origin: rows after it are not conditioning rows and do not enter the
identity, so one file can serve `predict` and then `score`.

For one-step predictions of held-out weeks 7 to 10, weeks 7, 8 and 9 are
conditioning rows and week 10 is a target row. Changing week 10's value changes
no prediction and no identity. Changing week 7's value changes the identity and
the predictions of weeks 8 to 10; the prediction of week 7 is recorded before
week 7 is assimilated, from the same seed, so it is unchanged (inferred; Tests).
No per-origin caching is provided: a changed row recomputes the run.

**What is stored.** A prediction's folder, or its content-addressed inputs,
identifies and reconstructs it: the conditioning rows (a `Dep<DataTable>`) and
the target-row record; the resolved requests and their parameter update policy
(in `settings`); the forecast targets (`targets_digest`,
`fit/predict.rs:5078-5091`); the numerical settings already there (seed,
particles, `dt`, engine key); and a new file, `weights.tsv`, of each origin's
realised weights (origin, chain, draw, log ratio, smoothed weight), with each
origin's diagnostics and reliability in the manifest.

### Targets

Three constructions exist, and each becomes the only definition of what it
produces:

- **Data rows.** The intervals the data's rows measure, read from the bound
  files (`Measures`).
- **Declared periods.** The periods a stream declares, from its `covers` form or
  its `emit_schedule`, after an origin and within a reach (`stream_targets`,
  `fit/forecast_plan.rs:482`). A stream that declares neither has no declared
  periods.
- **The output grid.** The times at which the latent trajectory and
  `quantities {}` are written (`quantities/`, on `output.times`;
  `fit/predict.rs:3605-3610`, verified). The output grid is not a definition of
  any observation.

Free-forward past the data today mixes the second and third: it infers a rhythm
from the rows' spacing and takes times from the output grid. Settled
(d_d3x2eebx7a, option a): past the data, free-forward writes each stream's
declared periods from `stream_targets`, from the end of the stream's last row to
`simulate { to }`, with origin at the start of the run. A stream that declares
no rhythm, an instant stream or a window-column stream without `emit_schedule`,
writes no rows past its data, with a note saying to add an `emit_schedule`. Two
consequences follow from using `stream_targets`. A stream whose `emit_schedule`
does not agree with its rows, such as rows covering days [1, 8) under a schedule
of [0, 7), is refused targets as a forecast refuses it, and writes no rows past
its data, with a note naming the conflict. A declared period that ends after
`simulate { to }` is not written, and the run is not extended to close it.
`forecast_times` and its inferred rhythm are deleted. The latent trajectory and
`quantities {}` still run to `simulate { to }` on the output grid. A row past
the data takes one role in the prediction and in its score, the one
`role_past_data` gives (`held_out` where the fit holds a held-out row at that
time, `future` otherwise; `fit/predict.rs:192-195`), where today the score
writes `held_out` unconditionally (`:4622-4628`). `role_past_data` reads the
held-out rows of the training file and not a `[data.holdout]` file, so a row in
a period only a holdout file covers is `future` in both; stage 4, which gives
the prediction its held-out rows as data, makes such a row a data row with role
`held_out`.

### `ForecastPlan`

```rust
impl ForecastPlan {
    pub(crate) fn new(
        parameters: TrainingPartition,
        conditioning: ConditioningRows, // a prefix per stream, extending the training prefix
        origin: f64,                    // an observation boundary at or after the last conditioning row
        reach: f64,
        streams: &[PlanStream],
    ) -> Result<Self, PlanError>;
}
```

`ConditioningRows::new` refuses a prefix that does not begin with the stream's
training prefix, by row digest. The driver's `conditioning` check compares the
rows it is handed with `plan.conditioning()` instead of the training partition.
The refusal of a target that overlaps a training row
(`no_target_overlaps_training`, `fit/forecast_plan.rs:610`) stays, so an origin
before the training end is refused.

### Execution

Execution is unchanged. A `match` on the validated request selects the
free-forward engine, the one-step filter or the forecast driver. One-step stays
one filter pass per draw: predicting a row from the previous observation
boundary is the filter's own propagation step, and the forecast and the
continuing filter coincide up to the assimilation, so nothing is copied. The
forecast driver runs one filter per draw through the conditioning rows, as now,
through more rows when `--origin` is later.

## Command line

`--mode` is removed. `--condition none|filter` chooses conditioning, `--horizon`
chooses declared targets within a reach, `--origin` moves a forecast's origin,
`--data` supplies conditioning rows, and `--parameter-update reweight|fixed`
chooses whether conditioning rows after the training rows reweight the draws
(default `reweight`).

| Workflow                                                 | Command                                                                                    |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Free-forward and one-step, the default                   | `camdl predict @fit`                                                                       |
| Free-forward only                                        | `camdl predict @fit --condition none`                                                      |
| One-step only                                            | `camdl predict @fit --condition filter`                                                    |
| One-step through the held-out rows                       | `camdl predict @fit --condition filter --data cases=outcomes.tsv`                          |
| The same, for a fit with a `[data.holdout]` file         | `camdl predict @fit --condition filter --data-held-out cases=heldout.tsv`                  |
| Forecast from the training end                           | `camdl predict @fit --horizon "4 weeks"`                                                   |
| Forecast from a later origin                             | `camdl predict @fit --horizon "4 weeks" --origin 1962-01-06 --data cases=surveillance.tsv` |
| One-step through the held-out rows, draws not reweighted | `camdl predict @fit --condition filter --data cases=outcomes.tsv --parameter-update fixed` |
| Score                                                    | `camdl score @pred --data cases=outcomes.tsv`                                              |

Defaults and refusals, distinguishing what the default selects from what the
user asks for:

| Fit                                        | No `--condition`                                                          | `--condition none` | `--condition filter`                                                                                         | `--horizon`                                                                                     |
| ------------------------------------------ | ------------------------------------------------------------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| chain-binomial posterior, or plug-in point | `none` and `filter`                                                       | free-forward       | one-step                                                                                                     | forecast, `filter`                                                                              |
| ODE posterior or point                     | `none` only; `filter` is not applicable and is left out without a message | free-forward       | refused: one-step equals free-forward on a deterministic state (today's message, `fit/predict.rs:6121-6127`) | refused: an ODE forecast is not implemented (today's message, `fit/forecast_output.rs:176-180`) |

`--origin` without `--horizon`, `--condition none` with `--horizon`, and an
`--origin` that is not an observation boundary are refused, each naming the
reason. `--parameter-update` is accepted on every prediction; where no
conditioning row lies after the training rows it changes nothing, and the run's
`settings` record it either way. A parameter point records `WeightsAt::Point`
under either value. `--origin` after the last row of the bound data is refused.
A date is accepted under a model `origin`, as other times are.

`--data` and `--data-held-out` are accepted with every request on a stored fit.
With `--condition none`, and on an ODE fit, every supplied row is a target row
and is predicted free-forward. With `--horizon` and no `--origin`, the origin is
the training end, the file's training rows are checked, and the rows after the
origin are not read. With `--stream`, a one-step request filters only the
selected streams, as now, so its observation boundaries are theirs.

The identity's `settings` records the resolved request, not the flags, so
`--horizon "4 weeks"` and any later spelling of the same request have one run
id. Stored predictions get new run ids, because `settings["mode"]` is replaced.

## What is deferred, and what adding it would take

Each item below is an addition to the types above, not a change to them.

- **Rolling and multi-horizon origins.** A new `Origins::Schedule { .. }`
  variant, the row (`Filter`, `Schedule`, `Declared`) admitted, and an engine
  that calls the forecast driver once per origin. `PredictedFrom` and the target
  layout, which already has `origin`, need nothing new.
- **Filter-and-branch and resumable filters.** A faster engine for the same
  request, measured against one filter per origin, in
  `sim/src/inference/particle_filter.rs` (a high-risk file, with a measurement
  note).
- **Origins that are not observation boundaries.** `OriginSpec::At` admits them
  once `hold` and partly elapsed targets have rules.
- **A forecast from an unconditioned state.** The row (`None`, `Single`,
  `Declared`). It is probably the forecast driver with an empty conditioning
  prefix once `ForecastPlan` takes one (inferred).
- **Origins before the training end**, with reweighting that removes the
  information of later training rows, and a manifest label separating
  retrospective from prospective predictions.
- **Data availability times**, distinct from the times rows measure.
- **PGAS stored states** (d_luszeuuvsh): a source of the conditioned state,
  separate from the conditioning, specified in
  `2026-11-29-pgas-terminal-state-source.md`.

## Tests

- **Resolution.** Every row of the defaults table, for each fit kind, gives its
  request or its refusal message; an explicit `--condition filter` on an ODE fit
  is refused while the default leaves it out.
- **One-step origins.** The four rows of the origin example table, from fixtures
  with one and with two streams, and an `NA` row.
- **Unchanged output.** Every existing prediction, under the new flags, writes
  the same band values, means and scores as before (compared against a binary
  built before stage 1). The files are not byte-identical: the predictive and
  forecast tables gain `weights_reliable`, `forecast-samples.tsv` gains
  `weight`, and the manifests their `draw_weights` records, each under a bumped
  schema tag.
- **Conditioning isolation.** With held-out weeks 7 to 10 bound to a one-step
  prediction: changing week 10 leaves the run id and every band unchanged;
  changing week 7 changes the run id and the bands of weeks 8 to 10 and leaves
  the band of week 7 identical.
- **Later origin.** Changing a row after `--origin` leaves the forecast
  unchanged; changing a row between the training end and the origin changes it;
  a prefix that does not begin with the training rows is refused.
- **Requests.** The default prediction on a stochastic fit writes rows of two
  requests, told apart by `condition`; a score of it keeps them apart in its
  rows and summaries.
- **Interleaved conditioning rows.** A conditioning row of any stream that ends
  at or before the training extent is refused, with the hospitalisation example
  as the fixture.
- **Target stops.** A forecast whose target begins before the origin at a time
  that is not an observation boundary is refused; for every admitted forecast,
  the filter's likelihood increments through the conditioning rows are identical
  with and without its targets.
- **PSIS.** `weights.tsv` against R `loo::psis()` from the pinned loo version,
  with `r_eff` from `loo::relative_eff`, on committed vectors: ordinary ones,
  constant ratios, one dominant ratio, ratios of `−∞`, large spreads, and S of
  5, 10, 100 and 1000.
- **Weighted rules.** Each weighted rule reduces exactly to today's rule at
  equal weights, so the values of unweighted outputs do not change; each is
  checked against a direct computation on a small weighted sample; every summary
  of a reweighted row comes from one mixture.
- **Turning it off.** Under `--parameter-update fixed`, every row of the "which
  predictions it changes" table has equal weights, rows with conditioning rows
  after the training rows record `Fixed`, the run id differs from the `reweight`
  run's, and `compare` refuses to difference the two.
- **Degenerate weights.** Each row of the degenerate-weights table, as its own
  fixture, gives its stated outcome, and nothing reverts to equal weights.
- **The reweighting measurement.** It is described in its own section below.
- **The invariant.** A score never writes a predictive row the prediction does
  not hold; a score whose recomputation differs in run id, or in any stored
  file, `weights.tsv` and the `PredictedFrom` columns included, is refused; no
  evaluation outcome is assimilated, and the filter's weights, resampling and
  likelihood increments are identical with and without the outcomes; the last
  row of a one-step score has the same density by the evaluate-only path as by
  the assimilating path; two predictions that differ only in their conditioning
  rows have different address keys.

## The reweighting measurement

Stage 5 merges with a `docs/dev/notes/` note that measures it against an exact
answer, as the repository requires of an inference feature. The question is
whether reweighting brings the predictive distribution closer to the one the
updated posterior gives, rather than mostly rewarding the filter's Monte Carlo
noise, and which part of the remaining error comes from where.

**The oracle.** A chain-binomial SIR model with a population small enough
(about 20) that its state space is finite, with a binomial observation of weekly
incidence at a known reporting probability, and one unknown parameter, the
transmission rate β, on a grid of about 200 values under a uniform prior. One
data set is simulated and committed, with 6 training weeks and 6 conditioning
weeks after them. An external script, outside camdl, computes by the forward
algorithm over the finite state space, stepping as camdl's chain-binomial step
does: p(y_{1:t} | β) for every t and grid value; the exact posteriors p(β |
y_{1:t}); each value's exact predictive p(y_t | y_{1:t−1}, β); and the exact
updated predictive P*_t(y) = Σ_β p(β | y_{1:t−1}) p(y_t | y_{1:t−1}, β) at each
origin. That the script steps as camdl does is checked first: the distribution
of the state after k steps from camdl simulations at a fixed β agrees with the
forward algorithm's, by a chi-squared test.

**Estimators.** Each replicate draws S = 200 values of β from the exact training
posterior p(β | y_{1:6}), which keeps MCMC error out of the comparison, and uses
fresh filter seeds. Each estimator gives a predictive distribution P̂_t at each
of the 6 origins:

| Estimator | Draw weights                     | Each draw's predictive | What it isolates                                                                                                                  |
| --------- | -------------------------------- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| E0        | equal                            | exact                  | the frozen posterior with S draws: today's behaviour without particle error                                                       |
| E1        | exact ratios, not smoothed       | exact                  | the finite number of draws                                                                                                        |
| E2        | exact ratios, Pareto-smoothed    | exact                  | E2 − E1: the smoothing                                                                                                            |
| E3        | filter ratios, Pareto-smoothed   | exact                  | E3 − E2: the filter's estimation of the ratios                                                                                    |
| E4        | filter ratios, Pareto-smoothed   | the filter's particles | camdl as built                                                                                                                    |
| E4₀       | equal                            | the filter's particles | camdl today                                                                                                                       |
| E4x       | exchange ratios, Pareto-smoothed | the filter's particles | E4x − E4: the 1/N bias against the variance of a quotient of two estimates; PMMH configuration only, reported without a criterion |

E3, E4 and E4₀ are run at particle counts N of 50, 200, 500 (the default), 2000
and 5000. A filter ratio is zero from the row at which a draw's filter collapses
(above, "A zero likelihood estimate"); on the committed data set this happens in
every replicate, in 49.5%, 23.4%, 12.1%, 4.2% and 1.9% of draws at those
particle counts.

**How E4 is produced** (d_4syc4j4j2v). `camdl predict` takes its parameters from
a stored fit or one point, and gains no draws-file input for the measurement.
The harness runs camdl's own filter, smoothing, mixture and scoring components
on the 200 exact draws, through the same code the command calls, with as little
orchestration of its own as it can. An equivalence test then takes one PMMH fit
and checks that `camdl predict` and the harness, given the same draws and the
same numerical inputs, agree on each origin's raw ratios, smoothed weights,
collapsed draws, diagnostics, predictive bands and scores. The measurement thus
validates the algorithm camdl ships while keeping MCMC error out of the
comparison.

**Error.** At each origin, the error of an estimator is the Kullback–Leibler
divergence KL(P*_t ‖ P̂_t), computed over the observation's finite support (the
binomial count has at most 21 values), with the expected log-score loss reported
beside it. A replicate's error is its mean over the origins after the first (at
the first origin no row after the training rows has been assimilated, and every
estimator gives the frozen predictive). The origins of one replicate share their
draws and seeds. There are R = 50 replicates on the committed data set.

**The data sets** (d_zj55nk5fqp). The committed data set (seed 33) was chosen
from a scan of 192 simulated data sets as the first to pass four thresholds on
how much the conditioning weeks move the prediction, and the thresholds were set
after the scan was read: on it the exact update moves the predictive by 0.007 to
0.04 nats at each origin. It is the worked example, and criteria 1 and 2 are
measured on it. A typical data set moves the predictive far less: of the 50
scanned data sets with at least 3 training cases and 5 conditioning cases, a set
defined by case counts alone, 28 have a divergence between the updated and the
frozen predictive of 1e-5 to 2e-3 nats, as a mean over the origins after the
first. There reweighting has little to gain, and the risk of the default is that
the filter's noise in the weights makes the prediction worse. So the estimators
are also run at N = 500 on each of those 50 data sets, with 10 replicates each.
The count was first stated as 51; re-deriving the set from the rule gives 50 of
the 192 scanned seeds, and the rule did not change.

**Baselines and failures** (d_se5jgs3fvx). Two forms of the frozen posterior are
the scientific baseline: F, the exact frozen-posterior predictive over the whole
grid, which no sampling enters, and E0, equal weights on the replicate's 200
draws with each draw's exact predictive. Neither can fail. E3z is E3 under the
rule above, a zero ratio from a draw's collapse on. E4 fails in a replicate when
every weight is zero or a computational error ends the prediction; E4₀, camdl
without reweighting, fails whenever any draw's filter collapses. A replicate in
which a method produces no prediction at some scored origin is a failure of that
method. Every replicate of every data set is counted, no data set is chosen or
dropped to avoid collapses, and a data set with no successful replicate is
listed as such. An accuracy figure for a method is conditional on that method's
success and is labelled so.

**Acceptance.** The purpose is to decide whether camdl enables reweighting by
default at 500 particles, so the criteria bear on E4, the estimator end to end,
at N = 500 unless stated. They were fixed on 2026-11-29, after E0, E1, E2 and
E3z had been measured on the committed data set and E0, E1 and E2 on the 50 data
sets, and before E4 or E4₀ had been run anywhere; they are not adjusted to the
results.

1. **Availability.** E4 succeeds in at least 95% of the 50 replicates on the
   committed data set, and in at least 95% of the 500 replicates across the 50
   data sets. Availability is reported for every data set separately, for E4 and
   for E4₀; E4₀'s has no bar.
2. **Accuracy on the committed data set.** Over the replicates in which E4
   succeeds, the mean error of E4 is below that of E0 on the same draws, and the
   95% interval of the paired difference across replicates excludes 0. F's error
   is reported beside them.
3. **The filter's contribution diminishes with the particle count.** The
   discrepancy is the excess of E3z's error over E2's on the same draws, on the
   committed data set. The endpoint comparison, fixed here: over the replicates
   in which E3z is defined at both N = 50 and N = 5000, the 95% interval of the
   paired difference, the excess at 50 minus the excess at 5000, lies above 0.
   Improvement at every successive particle count is not required. The whole
   curve, at N of 50, 200, 500, 2000 and 5000, is reported with its standard
   errors and the number of replicates defined at each. The E3z figures for this
   criterion were measured before it was worded; the endpoints are the two ends
   of the ladder the proposal already fixed.
4. **Noninferiority across data sets.** For each of the 50 data sets, take the
   mean over its successful replicates of E4's error minus E0's on the same
   draws. The interval is built across data sets, which are the independent
   units, not across replicates: the upper end of the 95% interval of the mean
   of those per-data-set differences is below 10% of the mean over data sets of
   E0's error. A data set with no successful replicate has no difference; it is
   listed, and it counts against criterion 1. E3z − E0, computed the same way,
   is reported beside it, to attribute any degradation to the weights or to the
   particles' predictive.

Reported as secondary, with no criterion: E4 − E4₀ over the replicates in which
both succeed, labelled as conditional on that, since those replicates are a
selected subset.

The note reports, without a criterion: E1 against E0 (whether the exact update
helps at S = 200); E2 against E1 (the smoothing); the distributions of k̂,
`kish_ess` and `psis_ess` under E3 against E2; and a second configuration whose
draws are a thinned PMMH chain rather than exact posterior draws, which
exercises `r_eff`. It reports the 50 data sets' paired differences against each
one's divergence between the updated and the frozen predictive. It uses the
divergence from the exact predictive throughout and not a realised log score: on
the committed data set the exact updated predictive scores the observed report
lower than the frozen one at four of five origins, although it is the
distribution every estimator is measured against. If any criterion fails, the
default of `ParameterUpdate` is put back to the maintainer with the note, before
reweighting is on by default; stages 1–4, 6 and 7 do not depend on the outcome.

**Revised criteria 2 and 4** (D26). KL(P*_t ‖ P̂_t) is infinite whenever P̂_t
gives probability zero to a count to which P*_t gives a positive probability,
and the filter's particle predictive does so wherever no particle holds enough
infections to produce a count P* can reach. Criteria 2 and 4 are therefore also
evaluated, as a post hoc revision made after the results, with the expected CRPS
excess E_{y∼P*_t}[CRPS(P̂_t, y)] − E_{y∼P*_t}[CRPS(P*_t, y)] in place of the
divergence, computed directly as Σ_k (F̂_t(k) − F*_t(k))² over the integer
counts, F̂ and F* the distribution functions, with no fair-ensemble correction
and no further sampling. The margin of 10%, the pairing over replicates on the
committed data set and the interval across data sets are those of criteria 2
and 4. The criteria as fixed keep their verdicts and are reported, and so is
P*'s probability of the counts outside P̂'s support, per estimator, by particle
count on the committed data set and across the data sets at N = 500.

**Criterion 1 across the data sets** (D27). Its 95% bar stands, and a failure of
it is reported as a failure; it is waived as a blocker for the default. The
refusals behind it, a draw's filter giving a training row zero likelihood or
losing its particles, refuse the prediction under both policies, and
`--parameter-update fixed` also refuses wherever a draw's filter gives a row
after the training rows zero likelihood, so reweighting raises availability over
fixed. The two refusals are a question of the filter's numerical reliability,
outside this measurement.

`ParameterUpdate` defaults to `reweight`, contingent on the revised criteria 2
and 4 passing.

## Implementation plan

The stages land in the order below, each as one or more commits with its tests
written first and shown to fail, and each gated by the full test suite before it
is pushed. Stage 5 is a branch, merged with its measurement note. Stages 1–4, 6
and 7 do not depend on stage 5.

| Stage                             | Contents                                                                                                                                                                                                                                                                         | Needs         | Main risk                                                                                        |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | ------------------------------------------------------------------------------------------------ |
| 1. The request                    | `PredictionRequest`, `ResolvedPredict` and their resolution; the 46 match sites and `PredictOptions::of` read the resolved request; `--mode` replaced by `--condition`; the defaults and refusals tables                                                                         | —             | a site that keeps reading the raw flags; checked by deleting `PredictModeArg`                    |
| 2. `PredictedFrom`                | one record on every predicted row; `origin`, `lead` and `condition` columns; one-step bands and log scores from the normalised mixture of live particles; the score's version changes                                                                                            | d_zjul7bxst5  | the one-step origin rule across streams, `NA` rows and period-start stops                        |
| 3. Targets                        | free-forward past the data through `stream_targets` (d_d3x2eebx7a); `forecast_times` deleted                                                                                                                                                                                     | d_d3x2eebx7a  | models that relied on the inferred rhythm; the stage counts the repository's fixtures it changes |
| 4. Conditioning data in `predict` | `--data` on `predict`; `ConditioningRows`, target rows and `EvaluationOutcomes`; the identity rule; held-out one-step predictions in stored predictions; `camdl score` reduced to binding and evaluation; the refusals of interleaved rows and of target stops before the origin | stages 1–2    | the identity rule's boundary cases; every score test changes                                     |
| 6. A later origin                 | `ForecastPlan::new` with `conditioning` and `origin`; `--origin` at observation boundaries                                                                                                                                                                                       | stage 4       | the driver's conditioning check                                                                  |
| 7. Documents                      | the forecasting page, the run specification, the commands guide, the model-comparison page                                                                                                                                                                                       | stages 1–4, 6 | —                                                                                                |
| 5. Draw weights (branch)          | the oracle script and its committed data; `ParameterUpdate`, `WeightsAt`, the PSIS and `ess_mean` ports and their R reference vectors; `weights.tsv`; reliability marking and `compare` reporting; the weighted rules; the measurement note                                      | stage 4       | the measurement; the high-risk filter file is read, not changed                                  |

## Appendix: vocabulary

These terms are used in this sense in the code, the specification, the manifests
and the messages.

- **Prediction.** A probability distribution over a quantity not yet conditioned
  on: a data row's value, or a declared period's value. It does not imply that
  the quantity is in the future, or that the parameters were not fitted to it.
- **Training rows.** The rows the parameters were fitted to, recorded per stream
  by the fit as a `TrainingPartition` (`fit/training_partition.rs`). They are a
  property of the fit.
- **Parameter source.** The parameter vectors a prediction draws from: a fit's
  posterior draws, or one point (an optimizer's winner, or a point given in a
  file). It belongs to the run.
- **Parameter update policy.** Whether rows after the training rows change the
  weights on the draws: `Fixed` or `ImportanceReweight`.
- **Draw weights.** The weights on the draws in force at one origin, with their
  diagnostics. They belong to each origin.
- **Conditioning rows.** The rows assimilated into the latent state before a
  prediction: a prefix of each stream's rows. Rows whose value is `NA` are in
  the prefix but assimilate nothing.
- **Conditioning end.** The end of the latest conditioning row that has a value:
  the `assimilated_through` column.
- **Origin.** The time a prediction is issued from. Leads are measured from it,
  and it decides which covariate values and design values count as known.
- **Target.** What a prediction is of: a data row (a stream and the instant or
  period the row measures), or a declared period of a stream (from its `covers`
  form or `emit_schedule`). A target exists whether or not a value is observed
  for it.
- **Lead.** Target end minus origin.
- **Reach.** How far after the origin targets may end (`--horizon`).

**Retrospective predictions.** A one-step prediction of a training row, and a
free-forward prediction over the training rows, use parameters fitted to rows
after the predicted one. They are diagnostics of the fitted model, and they are
not forecasts that could have been issued at their origins (Hyndman and
Athanasopoulos 2021, §5.3, "fitted values are often not true forecasts"). Their
`role` column, `trained`, records this. This proposal adds no reweighting that
removes the information of later training rows from the posterior.
