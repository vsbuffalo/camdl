# Prediction input provenance: forcing rows and design values after the origin

Status: Accepted

Builds on: `2026-11-23-prediction-and-scores.md` (implemented), whose section "A
forecast that reads a forcing after its origin" introduced
`--covariate FORCING=STATEMENT`, and `2026-11-28-prediction-requests.md`
(accepted), which defines origins, conditioning rows and the prediction's
identity. Implements two maintainer decisions: d_gcl3tlspvy (D5, a forecast
whose filtering before the origin depends on forcing rows dated after it) and
d_aqmzuhta4o (D6, `--realised-design`). Amends: `docs/camdl-run-spec.md` §2.2.2
("Forcings read after the origin") and its `forecast.json` entry,
`docs/engineering/forecasting.md` §1.7 and its leakage table, and
`docs/commands.md` on `--design`.

Decisions:

- **Design provenance.** Every supplied design file states its provenance with
  `--design-provenance SOURCE=prospective|realised`; none is assumed. A
  statement for a source no `--design` supplies, and two statements of one
  source, are refused. The resolved provenance is part of the prediction's
  identity and of `forecast.json` and `score.json`.
- **Hold.** `hold` is offered only when the value it carries, the filter before
  the origin and the fit depend on no row after the origin. No value at or
  before the origin is changed to make `hold` admissible.
- **Phases.** The fit's, the filter's and the simulation's dependence on a row
  after the origin each require a statement and are reported per phase. Each
  phase judges a parameter lag at the lags of the draws the prediction runs. A
  statement cannot remove from the posterior a dependence the fit already
  carries, and the refusal and `forecast.json` say so.
- **Scoring a design.** A forecast of a design-reading stream is scored only
  against outcome rows observed under the design values it read, whatever their
  provenance, compared as the numbers the likelihood reads. `camdl score` checks
  every target before scoring any; one mismatch refuses the score, naming the
  target, both values and the remedy, and writes nothing. The observed design is
  never substituted into the stored prediction.

Claims about current behaviour are marked _verified_ (read, with the file and
line, or run) or _inferred_. Paths are under `rust/crates/cli/src/` unless given
in full.

## Summary

A forecast is a statement made at an origin. The question this proposal settles
is which of the forecast's inputs were known at that origin. A value's date does
not answer it. The coverage of next month's vaccination campaign may be in a
table dated after the origin and have been fixed months in advance; last week's
temperature has a date before an origin a week later, but a table of observed
temperature dated after the origin was not available at the origin, however it
is used. camdl cannot tell these apart from the table, so the user states it,
and camdl records the statement and labels what follows from it.

camdl already does this for one case: a forecast whose simulation after the
origin reads a data-table forcing's rows after the origin is refused until
`--covariate FORCING=prospective|realised|hold` says what those rows are. This
proposal applies the same rule to every way a prediction can depend on such a
row, and to the second kind of input dated after the origin, a design value:

- **Forcing rows.** The filter before the origin can depend on a row after it (a
  linear table interpolates toward its next row; a cubic spline depends on every
  row). Today that is a note; it becomes part of the same refusal, settled by
  the same `--covariate` statement. Two gaps in the check that finds it, and a
  third found while tracing them, are fixed.
- **Fitted parameters.** The posterior draws were computed by a fit that may
  itself have read such a row. A prediction cannot remove that, so camdl records
  which rows the fit depended on, includes them in the refusal, and labels the
  prediction; it does not claim to correct anything.
- **Design values.** `--realised-design` is deleted: it is refused on every path
  today and could not have worked. The distinction it stood for stays, as a
  statement on `camdl predict` beside `--design`:
  `--design-provenance SOURCE=prospective|realised`. A design changes the
  predictive distribution, so it belongs to the prediction and its identity;
  `camdl score` evaluates the stored prediction and never substitutes a design.

## One rule for inputs dated after the origin

### The two kinds of input

A **forcing** is a time-varying model input. A **data-table forcing** reads its
values from a table of rows (time, value), by one of three methods: `linear`
interpolation between rows, `constant` (each row's value held until the next
row), or `spline` (a natural cubic spline through every row). Periodic,
`piecewise` and formula forcings are declared in the model and are defined for
all time, so they raise no question about what was known at the origin.

A **design value** is a column of a stream's data that the likelihood reads as
known rather than predicted, such as the number tested `n` in a test-positivity
stream `positives ~ binomial(n = tested, p = …)`. A forecast target after the
data has no row, so its design value is supplied with `--design SOURCE=FILE`. A
design value changes the predictive distribution itself: the forecast of
positives out of 400 tests is a different distribution from the forecast of
positives out of 250.

### What the user states, and what follows

For each input dated after the origin, the user states one of two things, in the
same words for both kinds of input:

| Statement     | Meaning                                                         | What camdl does                                                                                                                |
| ------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `prospective` | the values were fixed, planned or assumed at the origin         | reads them; the prediction is conditional on them; no label                                                                    |
| `realised`    | the values were observed after the origin                       | reads them; the prediction and every score of it are labelled; `compare` will not difference it against an unlabelled one      |
| `hold`        | (forcings only) carry the forcing's value at the origin forward | does not read the table after the origin; offered only where nothing the prediction computes depends on a row after the origin |

The statement is a declaration. camdl does not and cannot check it:
`prospective` on a table of observed values produces an after-the-fact
evaluation labelled as a forecast that could have been made at the origin. The
statement enters the prediction's identity, so two forecasts that differ only in
it are stored apart, and it is written to `forecast.json` and every `score.json`
of the forecast.

In the forecasting literature this is the distinction between an _ex-ante_
forecast, which uses "only the information that is available in advance", and an
_ex-post_ forecast, which uses "later information on the predictors" (Hyndman
and Athanasopoulos, _Forecasting: Principles and Practice_, 3rd ed., 2021,
§7.6). `docs/engineering/forecasting.md` §1.7 already cites it.

### The three computations that read an input

A forecast from a stored fit depends on a forcing's table through three
computations, which this document calls **phases**:

1. **Fit.** The fit computed the posterior draws from the model run over the
   training rows, from `simulate { from }` (`t_start`) to the training extent
   `E`, the end of the last training row. Its draws depend on every forcing
   value that run read.
2. **Conditioning.** The forecast's particle filter runs each draw from
   `t_start` through the conditioning rows to the origin `o ≥ E`.
3. **Forward.** The simulation from `o` to the end of the reach, `o + h`.

A phase reads the table at the **argument** `t − ℓ` for a forcing with a lag `ℓ`
(language spec §7, "Lagged forcing"; a lag is a constant or an expression in
parameters, and the compiler proves it is never negative, E424/E425). So each
phase evaluates the table over an interval of arguments, and the values over
that interval depend on a set of rows. The rule is:

> A forecast that depends, in any phase, on a row of a forcing's table dated
> after the origin is refused until that forcing has a statement.

The statement covers the forcing's rows after the origin in every phase, because
it is a statement about when those rows became known, not about how they are
used. `forecast.json` records which phases depend on which rows, so the reader
can see whether the parameters themselves carry the dependence.

The fit phase is part of the trigger (Decisions, "Phases").

### Fitting-input provenance and prediction-input provenance

The fit phase is different in kind. The conditioning and forward phases are the
prediction's own computation: a statement of `hold` can change the forward
phase, and a different `--origin` can change the conditioning phase. The fit
phase is finished. If the training extent `E` falls between two rows of a linear
temperature table, the likelihood of the training rows near `E` read
temperatures interpolated toward the row after `E`, and every posterior draw
carries that. If that row is also after the forecast's origin, nothing the
prediction does removes it from the parameters.

So camdl reports the fit's dependence and corrects nothing:

- **Recorded by the fit** (verified, `fit_command.rs:570-588`,
  `run_meta.rs:616-632`, `:766-769`): `fit.meta.json` holds
  `forcing_interpolation`, one record per table forcing whose values before the
  training extent depend on rows after it. Under this proposal it uses the same
  corrected dependence check as the prediction.
- **Reported by the prediction** (new): `forecast.json` records, per stated
  forcing, the rows after the origin that the fit phase depends on, judged
  against the forecast's origin, beside the conditioning and forward phases.
  When a `realised` statement covers a forcing the fit phase depends on, the
  manifest says that the label applies to the parameters as well as to the
  forecast's own computation, and that no statement removes it.
- **Not recorded, and not detectable.** camdl does not know whether the training
  rows' values are the values that were available at the origin. Surveillance
  counts are commonly revised after the fact as late reports arrive
  (backfilling), so a fit to a later version of the data than the forecaster had
  carries later information, in every row and not only near the cut. camdl
  stores the rows' digest, not their vintage. The model and priors chosen after
  looking at the data are the other case `docs/engineering/forecasting.md`'s
  leakage table already lists as not closed. The documentation says both
  plainly.

The fit phase is judged under a different lag bound from the prediction's
phases, for a reason given under "The lag a phase is judged at".

### Design values follow the same rule

A design value supplied for a target is by construction dated after the origin:
`--design` rows are read only for targets ending after it
(`fit/forecast_plan.rs:819-834`, verified). So every `--design` file needs a
statement, `--design-provenance SOURCE=prospective|realised`, and a forecast
given a design file with no statement is refused (Decisions, "Design
provenance").

The design statement belongs on `camdl predict` because the design is an input
of the prediction. A realised design gives a different predictive distribution
from a planned one, so it is a different prediction with a different identity.
`camdl score` binds observed outcomes to a stored prediction and recomputes it
byte for byte; if it substituted the outcome's design, it would score a
distribution it did not store. The scoring side therefore changes only in what
it refuses and labels (below, "Scoring").

### One-step and free-forward predictions are outside this rule

A one-step prediction of a row is made from the end of the previous row and
reads the forcing and the row's own design value over the row's period, which is
after that point. It is conditional on them by definition: the one-step
predictive distribution `p(y_k | y_{1:k-1})` that a one-step score evaluates is
the model's distribution given the inputs over row `k`, as in the prequential
setting of Dawid (1984, _J. R. Stat. Soc. A_ 147:278-292). A free-forward
prediction of the data's own rows is a replay of the inputs the data came with.
Neither has a forecast origin, and neither takes a statement; `--covariate`,
`--design` and `--design-provenance` stay refused outside a forecast
(`fit/predict.rs:1996-2001`, `:2020-2031`, verified). A forecast is the one
prediction made from an origin over periods after it, and the rule is scoped to
it.

## What is wrong now

1. **Dependence before the origin is only a note.** `pre_cut_dependence`
   (`fit/forecast_covariates.rs:254-310`, verified) finds the table forcings
   whose values before the origin depend on rows after it; its doc says "A label
   only: this changes no value and refuses nothing". The forecast prints a note
   and records it under `covariates.interpolation` in `forecast.json`
   (`fit/forecast_output.rs:570-585`, verified). It enters no key, so a forecast
   with this dependence and one without are stored, scored and compared alike.

2. **A table whose first row is after the cut is missed.** Before its first row,
   a table's value is its first row's value (`sim/src/propensity.rs:429` for
   `linear`, `:453` for `constant`, verified). By default a run that evaluates a
   table before its first row is refused (`forcing-outside-range`); under
   `--allow-forcing-extrapolation` it proceeds with that held value. If the
   first row is after the origin, every value before the origin is that row's
   value, so the filter depends on it. The check misses it: for `linear` it
   looks for the last row at or before the cut
   (`fit/forecast_covariates.rs:300`) and finds none, and for `constant` it
   counts rows after the cut at or before the last argument (`:287`), of which
   there are none. Example, verified by a probe test run against the current
   code (`cargo test -p cli --bin camdl`, then removed): a table with rows at
   days 60 and 100, cut at day 50, run from day 0, gives no dependence for
   `linear` or `constant` (the spline case is counted, 2 rows), though every
   value from day 0 to day 50 is the day-60 row's value.

3. **A lag that is a parameter is judged as a lag of 0.** Line `:282`
   (`let shift = if let Lag::Constant(l) = lag { l } else { 0.0 }`) judges a
   parameter lag at 0, its smallest possible value. A prediction knows the draws
   it runs, and so their lags, and judging at 0 overstates the dependence.
   Example, verified by the same probe: the table with rows at 0, 20, 40, 60 and
   100, cut at day 50, a linear forcing with lag `gamma`; the check reports one
   row (the day-60 row), though with every draw's lag at 15 days the run before
   the cut reads arguments up to day 35, between the rows at 20 and 40, which
   are both before the cut (the constant lag of 15 gives no dependence, as the
   existing test at `:999` asserts). Under a refusal, this overstatement would
   refuse forecasts that do not depend on the row. The forward check has the
   same gap in a stronger form: a parameter lag is taken to read every row after
   the origin (`Lag::last_argument`, `:74-80`, verified).

4. **The forward check misses interpolation within the lag.** Found while
   tracing (3). A lagged `linear` table needs no statement while the reach is at
   most the lag (`Unread::WithinLag`, `:204-209`, verified), because the last
   argument `o + h − ℓ` is at or before the origin. But the value at that
   argument interpolates toward the next row, which can be after the origin. The
   existing test
   `a_lagged_table_needs_a_statement_only_once_the_reach_exceeds_its_lag`
   (`:793-808`, verified) pins this case as needing no statement: rows at 0, 20,
   40, 60 and 100, lag 10 days, origin day 24, reach 7 days. The last argument
   is day 21, whose value interpolates between the rows at 20 and 40, and the
   day-40 row is after the origin (_inferred_ from the arithmetic and
   `interpolated_value`; not run). The run specification states the rule the
   test pins ("a positive lag is read after the origin only once the reach
   exceeds the lag", `docs/camdl-run-spec.md:1053-1056`), so the specification
   changes with the code.

5. **`hold` can carry a value that depends on a row after the origin.** `hold`
   carries the table's value at the origin forward (`Covariates::apply_holds`,
   `:505-519`, verified). For a `linear` table whose origin falls between two
   rows, that value is interpolated toward the row after the origin; the run
   specification says so (`docs/camdl-run-spec.md:1087-1091`, verified) and the
   forecast is accepted with no label. Because observation boundaries (weekly
   report dates) and forcing rows (monthly covariates) rarely coincide, this is
   the common case for a linear table.

6. **`--realised-design` is refused on every path, and could not have worked.**
   A forecast from a stored fit refuses it (`fit/forecast_output.rs:189-194`,
   verified), a fixed point refuses it (`predict_command.rs:35`, verified), and
   a prediction that is not a forecast refuses it (`fit/predict.rs:3070-3074`,
   verified). The `ExPost` path reads each target's design from its held-out
   row, and the held-out rows a forecast reads from the stored problem carry no
   design values (`held_out_rows` builds every row with `design: Vec::new()`,
   `fit/forecast_output.rs:376`, verified), so had the refusal been lifted every
   target would have been refused with "the row's cell is NA". The flag is in
   `--help` (`args/mod.rs:1879-1888`) and in the run specification
   (`docs/camdl-run-spec.md:1584-1585`, `:9124`) as working.

7. **`--design` labels every forecast prospective without being told.** The only
   design mode a forecast can reach is `DesignMode::Prospective`, whose label
   says "the design values were supplied at the forecast origin by a design
   file" (`fit/forecast_plan.rs:63-72`, verified). A user who passes the
   realised numbers tested gets that label.

8. **No forecast of a design-reading stream can be scored.** When outcomes are
   bound, the forecast driver refuses to score a design-reading target under a
   prospective design, and its remedy names the unreachable flag ("score this
   stream with --realised-design", `fit/forecast_driver.rs:355-358`, verified).
   Since `ExPost` is unreachable, every such score is refused.

9. **The realised label is written three times.** The string "conditional on
   covariates observed after the origin" is `REALISED_LABEL` in
   `fit/forecast_covariates.rs:43`, a second constant in `compare/stored.rs:60`,
   and a literal in `score_command.rs:1252` (verified). `compare` finds a
   realised score by comparing strings with its own copy
   (`compare/stored.rs:1131`). A second label for design values would make that
   six.

## Current types and call sites

The statement and its parsing (`args/types.rs:115-170`, verified):

```rust
pub enum CovariateStatement { Prospective, Realised, Hold }
pub struct CovariateSpec { pub forcing: String, pub statement: CovariateStatement }
```

The classification (`fit/forecast_covariates.rs`, verified):

```rust
pub(crate) enum Lag { None, Constant(f64), Parameter }            // :59-69
pub(crate) enum TableMethod { Linear, Constant, Spline }           // :48-55
pub(crate) struct TableRead { method, first, end, lag, source, rows_sha256, value_at_origin } // :101-115
pub(crate) enum Unread {                                           // :119-136
    DefinedForAllTime { kind }, Piecewise { in_reach, last }, Window,
    TableEndsByOrigin { end }, WithinLag { lag }, NoStepInReach { next },
}
pub(crate) enum ReadKind { Table(TableRead), NoStatement(Unread) } // :146-150

pub(crate) fn classify(model, compiled, origin, reach_end) -> Vec<Reading>;          // :155, the forward phase
pub(crate) fn pre_cut_dependence(model, compiled, cut, t_start) -> Vec<PreCutDependence>; // :254, a label
pub(crate) struct Covariates { stated: Vec<Stated>, notes: Vec<String>,
                               interpolation: Vec<ForcingInterpolationRecord> }      // :404-411
```

The design (`fit/forecast_plan.rs`, verified):

```rust
pub(crate) enum DesignMode { Prospective, ExPost }                        // :53-61
pub(crate) enum DesignInput<'a> { NotSupplied, Prospective(&'a [ObservedRow]), ExPost } // :77-85
// ForecastPlan holds one `design_mode: Option<DesignMode>` for all streams (:386, :453).
```

The identity (`fit/predict.rs:5278-5291`, `fit_store.rs:367-378`, `:451-478`,
verified):

```rust
pub(crate) struct ForecastKey {          // serialized into PredictOptions.settings
    pub targets: String,
    pub design_mode: Option<DesignMode>,
    pub covariates: BTreeMap<String, CovariateStatement>,
}
#[identity(tag = "prediction", version = 9)]
pub(crate) struct PredictIdentity { /* … */ pub options: PredictOptions }
pub(crate) struct PredictOptions { pub mode, pub settings: String,
    pub design: BTreeMap<String, Dep<DataTable>> }   // the --design files, by source
```

The flow in `run_forecast` (`fit/forecast_output.rs`, verified):

```
--design files ──► prospective_design (:395) ──► DesignInput per stream (:512-516)
                                                    │
ForecastPlan::new (:541) ◄──────────────────────────┘ ──► plan.design_mode()
classify(origin, reach_end) ──► Covariates::resolve (:561) ──► refusal | statements
pre_cut_dependence(origin) ──► note + covariates.interpolation (:580)  (no key)
forecast_options(plan, covariates) (:594) ──► ForecastKey ──► address, identity
covariates.apply_holds (:621)
forecast.json: "design" (:1371-1377), "covariates" (Covariates::manifest, :524-568)
```

## Design

### The rows a forcing's values depend on

One function answers, for a table and an interval of arguments, which rows the
values over that interval depend on. Every judgement in this proposal, and the
existing classification and dependence label, is that function applied to a
different interval, so it replaces the three separate case analyses in
`classify`, `pre_cut_dependence` and `hold_refusal`.

For a table with rows at times `t_0 < … < t_{n-1}` and an interval of arguments
`[lo, hi]`:

- **`spline`**: every row, for any non-empty interval, because a natural cubic
  spline's value at every argument depends on every row.
- **`linear`**: row `i` for each `t_i` in `[lo, hi]`; for an endpoint strictly
  between `t_i` and `t_{i+1}`, both rows; row 0 when `lo < t_0`; row `n − 1`
  when `hi > t_{n-1}`.
- **`constant`**: the row at or before `lo` (row 0 when `lo < t_0`), and every
  row with `t_i` in `(lo, hi]`.

An argument within the time tolerance of a row (`TIME_TIE_EPS`) is at that row.
The rows the forecast depends on after the origin are those with
`t_i > o + TIME_TIE_EPS`. The first-row gap (2) is the case `lo < t_0` with
`t_0 > o`, which this definition counts; the interpolation-within-the-lag gap
(4) is the endpoint `hi` strictly between rows, which it counts.

### The lag a phase is judged at

A phase over model times `[a, b]` reads arguments `[a − ℓ, b − ℓ]`. With a lag
that differs between draws, the phase over all draws reads the union, whose hull
is `[a − ℓ_max, b − ℓ_min]`. For the rows after the origin only the upper end
matters, and the hull is exact there.

- **Every phase of a forecast**: the lag of each draw the forecast runs (after
  subsampling to `--n-draws`), evaluated from its parameter vector. A fixed
  point's copies share one lag. This fixes the gap (3). With one lag range for
  every phase, the fit's window `[t_start, E]` lies within the filter's
  `[t_start, o]`, so the fit's dependence is recorded and never refuses a
  forecast alone.
- **A fit's own record** (`fit.meta.json`), made before the fit has draws: a
  parameter lag at 0, the lower end the compiler establishes for every lag
  (E425).

Evaluating a draw's lag uses the expression the engine evaluates,
`CompiledTimeFunc::lag` (`sim/src/compiled_model.rs:361`), with
`sim::resolved_expr::eval_resolved` over the draw's parameters. A lag reads no
state and no time (E425 restricts it to constants and parameters; _inferred_
from the language specification §7, not checked in the evaluator). The
subsampling in `run_forecast` moves before the covariate resolution, which today
runs first (`fit/forecast_output.rs:561` against `:624-626`).

### The covariate statement covers every phase

`Covariates::resolve` takes the per-phase dependence of each table forcing:

- a forcing on which no phase depends after the origin needs no statement, and a
  statement for it is refused, as today, with the reason (the `Unread` variants
  stay as the reasons, derived from the dependence instead of decided
  separately);
- a forcing on which any phase depends after the origin needs a statement, and
  the refusal says which phases and which rows (messages below);
- `hold` is offered only when the fit and conditioning phases depend on no row
  after the origin and the value at the origin depends on none. Otherwise it is
  refused, because `hold` changes only arguments after the origin and cannot
  remove a dependence before it or in the value it carries. This replaces the
  two special cases in `hold_refusal` (a spline, a negative lag) with the one
  condition, and refuses the case (5) (Decisions, "Hold").

`prospective` and `realised` read the table as it is. The forward phase with
`hold` reads the forcing's value at the origin for every argument after it, as
`apply_holds` does today; under the new condition that value depends on no row
after the origin.

### Design provenance on predict

`--design SOURCE=FILE` keeps its meaning (a file of design rows for the
targets). `--design-provenance SOURCE=prospective|realised` states, per source,
when those values were known. Each `--design` needs one, a statement with no
`--design` is refused, and a source named twice is refused. A stream whose
targets need design values and that has no `--design` is refused a forecast as
today (`StreamRefusal::ReadsDataColumn`), with the `--realised-design` remedy
removed from its message.

`realised` labels the forecast "conditional on design values observed after the
origin". There is no `hold` for design: a design value is per target, and no
value at the origin exists to carry forward.

`DesignMode` becomes the per-source statement; the plan stops combining one mode
for all streams (`fit/forecast_plan.rs:452-457`), because two streams can have
designs of different provenance.

### Scoring evaluates the stored prediction

`camdl score` recomputes the stored prediction with the outcomes bound as
held-out cells and compares the recomputation byte for byte, so the design and
covariates it uses are the stored prediction's. It changes in three ways:

- `score.json` carries the stored prediction's labels, both kinds, from one
  source (below), as it carries the covariate label today
  (`score_command.rs:1250-1253`, verified).
- A forecast of a design-reading stream, its design stated `prospective` or
  `realised`, is scored only when every scored target's outcome row has the
  design values the forecast read, compared as the parsed numbers the likelihood
  reads. One that differs refuses the whole score before anything is computed or
  written, naming each such target, both values and the remedy (a forecast under
  the performed design, stated `realised`). A positivity forecast of `y` out of
  400 planned tests is not a forecast of `y` out of the 250 performed, and its
  log score can be `−∞` when more positives were observed than tests were
  planned. Held-out rows a prediction itself reads never refuse the prediction;
  a mismatched one is not scored, with the reason.

### Labels and `compare`

One module owns the label strings, `crate::fit::input_labels`:

```rust
pub(crate) const REALISED_COVARIATES: &str = "conditional on covariates observed after the origin";
pub(crate) const REALISED_DESIGN: &str = "conditional on design values observed after the origin";
```

`forecast.json` gains a top-level `labels` array (the forecast's own labels,
where `covariates.label` is today) and `score.json` copies it. `compare` reads
the labels with these constants. Its `ScoreFacts::realised: bool`
(`compare.rs:186-188`) becomes:

```rust
pub(super) struct RealisedInputs { covariates: bool, design: bool }
```

and the existing check (`CheckId::Covariates`, `compare.rs:1083-1084`) refuses
to difference two scores whose `RealisedInputs` differ, naming which input. The
check is renamed `CheckId::RealisedInputs`.

## Proposed types

Before and after, trimmed to the changed fields.

```rust
// args/types.rs — before
pub enum CovariateStatement { Prospective, Realised, Hold }

// after: one availability, shared by both inputs; the covariate statement adds hold
pub enum Availability { Prospective, Realised }
pub enum CovariateStatement { Known(Availability), Hold }   // CLI words unchanged
pub struct DesignProvenanceSpec { pub source: String, pub availability: Availability }
```

`CovariateStatement::Known(Availability)` keeps the three CLI words
(`prospective`, `realised`, `hold`) and their serialized form, and gives the
label one test, `availability() == Some(Realised)`, for both kinds of input.

```rust
// fit/forecast_covariates.rs — before
pub(crate) enum Lag { None, Constant(f64), Parameter }
pub(crate) fn classify(model, compiled, origin, reach_end) -> Vec<Reading>;
pub(crate) fn pre_cut_dependence(model, compiled, cut, t_start) -> Vec<PreCutDependence>;

// after
/// The lag a phase is judged at.
pub(crate) enum LagBound {
    None,
    Constant(f64),
    /// A parameter lag over the draws a prediction runs: `min ≤ max`.
    Draws { min: f64, max: f64 },
    /// A parameter lag judged at 0, the fit phase's bound.
    AtLeastZero,
}

/// An interval of a table's arguments, `t − lag`.
pub(crate) struct ArgumentWindow { lo: f64, hi: f64 }

/// The rows a table's values over `window` depend on, by their times.
pub(crate) fn rows_read(method: TableMethod, times: &[f64], window: ArgumentWindow) -> Vec<f64>;

pub(crate) enum Phase { Fit, Conditioning, Forward }

/// The rows after the origin each phase depends on; a phase with none is absent.
pub(crate) struct AfterOrigin(BTreeMap<Phase, Vec<f64>>);

pub(crate) struct TableRead {
    pub method: TableMethod,
    pub first: f64, pub end: f64,
    pub lag: LagBound,                  // was Lag; the conditioning/forward bound
    pub source: Option<String>,
    pub rows_sha256: String,
    pub value_at_origin: f64,
    pub after_origin: AfterOrigin,      // new
    pub value_at_origin_rows: Vec<f64>, // new: the rows `hold` would carry
}

/// What a forecast reads of each forcing: the one entry point, replacing
/// `classify` and `pre_cut_dependence` for a forecast.
pub(crate) fn classify(
    model: &ir::Model,
    compiled: &sim::CompiledModel,
    span: ForecastSpan,                    // t_start, training extent, origin, reach end
    draw_lags: &BTreeMap<String, (f64, f64)>, // per forcing with a parameter lag: (min, max) over the draws
) -> Vec<Reading>;

/// The fit's label (fit.meta.json), the same substrate over [t_start, E]
/// with `LagBound::AtLeastZero` for a parameter lag.
pub(crate) fn fit_dependence(model, compiled, t_start, extent) -> Vec<ForcingInterpolationRecord>;
```

`Covariates::interpolation` is removed; its content is `TableRead::after_origin`
for the conditioning phase.

```rust
// fit/forecast_plan.rs — before
pub(crate) enum DesignMode { Prospective, ExPost }
pub(crate) enum DesignInput<'a> { NotSupplied, Prospective(&'a [ObservedRow]), ExPost }
// ForecastPlan { …, design_mode: Option<DesignMode> }

// after
pub(crate) enum DesignInput<'a> {
    NotSupplied,
    /// The rows of a `--design` file, and when they were known.
    Supplied { rows: &'a [ObservedRow], availability: Availability },
}
// ForecastPlan { …, design: BTreeMap<String, Availability> }  // by source, for the sources a target reads
```

```rust
// fit/predict.rs — before
pub(crate) struct ForecastKey {
    pub targets: String,
    pub design_mode: Option<DesignMode>,
    pub covariates: BTreeMap<String, CovariateStatement>,
}

// after
pub(crate) struct ForecastKey {
    pub targets: String,
    /// By source, what its `--design` values are stated to be; empty, and
    /// absent from the encoding, when no target reads a design value.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub design: BTreeMap<String, Availability>,
    pub covariates: BTreeMap<String, CovariateStatement>,
}
```

```rust
// args/mod.rs — before (PosteriorFlags)
#[arg(long)] #[input(identity)] pub realised_design: bool,

// after: deleted. In PredictFlags, beside `design`:
/// With --design: when each design file's values were known (repeatable, one
/// per --design). `prospective`: fixed or planned at the origin. `realised`:
/// observed after it; the forecast is labelled conditional on design values
/// observed after the origin.
#[arg(long = "design-provenance", value_name = "SOURCE=PROVENANCE")]
#[input(identity, vary = crate::input_fixtures::predict_design_provenance)]
pub design_provenance: Vec<DesignProvenanceSpec>,
```

What enforces what: `Availability` has two values and `CovariateStatement` adds
one, so a design input cannot be held, by construction. `DesignInput::Supplied`
carries its availability, so a design without a statement cannot reach the plan.
The phases' dependence is computed in one function from the table, the window
and the lag bound, so the forward check, the pre-origin check and the hold
condition cannot disagree about a table.

## The command line, before and after

A forecast from a stored fit whose model reads `temp`, a linear table with
monthly rows, and whose weekly origin falls between two of them:

```text
before:
  camdl predict @fit --horizon "4 weeks" --covariate temp=hold
    accepted; temp's value at the origin, carried forward, is interpolated toward a row after the origin
  camdl predict @fit --horizon "4 weeks" --covariate temp=prospective
    accepted, with a note that values before the origin depend on 1 row after it

after:
  camdl predict @fit --horizon "4 weeks" --covariate temp=hold
    refused: hold cannot remove a dependence before the origin (message below)
  camdl predict @fit --horizon "4 weeks" --covariate temp=prospective
    accepted; forecast.json records the rows each phase depends on
  camdl predict @fit --horizon "4 weeks" --covariate temp=realised
    accepted; labelled conditional on covariates observed after the origin
```

A forecast that reads `temp` only through the filter before the origin (its
reach within a lag, or its table ending at the row after the origin), which
today needs no statement:

```text
before:  camdl predict @fit --horizon "4 weeks"                          accepted, a note
after:   camdl predict @fit --horizon "4 weeks"                          refused until --covariate temp=…
```

A forecast of a test-positivity stream `survey`:

```text
before:
  camdl predict @fit --horizon "4 weeks" --design survey=planned_tests.tsv
    labelled "a prospective forecast"
  camdl predict @fit --horizon "4 weeks" --realised-design
    refused, always

after:
  camdl predict @fit --horizon "4 weeks" --design survey=planned_tests.tsv \
      --design-provenance survey=prospective
  camdl predict @fit --horizon "4 weeks" --design survey=tests_performed.tsv \
      --design-provenance survey=realised
    labelled conditional on design values observed after the origin
  camdl predict @fit --horizon "4 weeks" --design survey=planned_tests.tsv
    refused: no provenance for survey's design
  camdl predict @fit --horizon "4 weeks" --realised-design
    error: unexpected argument '--realised-design' found   (clap's own error)

  camdl score @fc --data survey=positivity.tsv
    scores the stored forecast under its stored design; a prospective design
    is scored where the outcome rows' numbers tested match it
```

## Identity and manifest, before and after

The prediction's identity holds the statements in `PredictOptions.settings` (the
canonical JSON of the resolved options) and the design files as
`PredictOptions.design`. The `forecast` member of `settings`:

```json
before: {"targets": "9f…", "design_mode": "prospective", "covariates": {"temp": "realised"}}
after:  {"targets": "9f…", "design": {"survey": "prospective"}, "covariates": {"temp": "realised"}}
```

The `PredictIdentity` version goes from 9 to 10, because the encoding of every
forecast with a design changes. Forecasts with no design and no statement encode
as before. Forecasts that newly need a covariate statement are refused until
given one, and then carry it. Stored forecasts with a design are recomputed on
their next request, at the cost of the forecast; their scores follow, since a
score's identity depends on its prediction. `repose`
(`fit/predict.rs:2424-2441`), which rebuilds a stored prediction's flags for
`camdl score`, reads `forecast.design` into `--design-provenance` and loses its
`realised_design` line.

The fit's `fit.meta.json` `forcing_interpolation` keeps its schema; its values
change only for a table whose first row is after the training extent (gap 2).

`forecast.json`, the `design` and `covariates` blocks:

```json
before:
"design": {"mode": "prospective",
           "label": "a prospective forecast: the design values were supplied at the forecast origin by a design file",
           "streams": ["survey"], "files": [{"stream": "survey", "sha256": "…"}]},
"covariates": {
  "forcings": [{"forcing": "temp", "statement": "prospective", "method": "linear",
                "table": {"source": "temp.tsv", "rows_sha256": "…", "first": {…}, "end": {…}},
                "lag": null}],
  "notes": [],
  "interpolation": [{"forcing": "temp", "method": "linear", "cut": {"t": 84, "date": "1961-01-01"},
                     "rows_after_cut": 1}],
  "label": "conditional on covariates observed after the origin"}

after:
"labels": ["conditional on covariates observed after the origin",
           "conditional on design values observed after the origin"],
"design": {"sources": [{"source": "survey", "provenance": "realised", "sha256": "…",
                        "streams": ["survey"]}]},
"covariates": {
  "forcings": [{"forcing": "temp", "statement": "realised", "method": "linear",
                "table": {"source": "temp.tsv", "rows_sha256": "…", "first": {…}, "end": {…}},
                "lag": {"kind": "parameter", "draws": {"min": 12.0, "max": 17.5}},
                "rows_after_origin": {
                  "fit":          {"rows": [{"t": 91, "date": "1961-01-08"}]},
                  "conditioning": {"rows": [{"t": 91, "date": "1961-01-08"}]},
                  "forward":      {"rows": [{"t": 91, "date": "1961-01-08"}, {"t": 121, "date": "1961-02-07"}]}},
                "parameters": "the fit's parameters depend on rows of this table after the origin; no statement removes that"}],
  "notes": []}
```

`labels` is absent when empty, as `covariates.label` is today. `parameters` is
present only when the fit phase depends on a row after the origin.
`score.json`'s `labels` array is the stored forecast's `labels`, plus the labels
a score adds today ("held out as declared, not verified").

## Refusals and notes

A forcing read before the origin, which today is a note:

```text
error: forcing `temp` is read before the forecast origin in a way that depends on its rows after it, and nothing says how.
  origin 1961-01-01 (t = 84); its table `temp.tsv` is read linearly.
  The filter before the origin reads values interpolated toward its row at 1961-01-08, after the origin.
  The fit's parameters depend on that row as well; no statement removes that.
  State one of:
    --covariate temp=prospective   the rows after the origin were fixed or assumed at the origin
    --covariate temp=realised      they were observed after the origin
  (`hold` is not offered: it changes only values after the origin, and the values before it depend on the row at 1961-01-08.)
```

The line naming the fit appears only when the fit phase depends on a row after
the origin. Under `--allow-forcing-extrapolation` with the first row after the
origin, the second line reads "The filter before the origin reads its first
row's value, at 1961-01-08, held from the start of the run."

A forcing read after the origin keeps today's message
(`fit/forecast_covariates.rs:596-633`), with the rows named in the same form,
and the lag line for a parameter lag reads "Its lag is a parameter, from 12 days
to 17.5 days over the draws, so the forecast reads its table up to 1961-02-07."

`hold` refused:

```text
error: --covariate temp=hold: forcing `temp` cannot be held: its value at the origin, which hold carries forward, is interpolated toward its row at 1961-01-08, after the origin. State --covariate temp=prospective or --covariate temp=realised.
```

A design file with no provenance:

```text
error: --design gave source `survey` design values for targets after the forecast origin, and nothing says when they were known.
  origin 1961-01-01; the file gives 4 targets, to 1961-01-29.
  State one of:
    --design-provenance survey=prospective   the values were fixed or planned at the origin
    --design-provenance survey=realised      they were observed after the origin
```

A statement with no design file, and one named twice:

```text
error: --design-provenance survey=realised states when source `survey`'s design values were known, and no --design supplies them.
error: --design-provenance names source `survey` twice; state it once.
```

A stream that reads a design column with no `--design`
(`fit/forecast_plan.rs:262-270`, the remedy shortened):

```text
stream 'survey' is refused a forecast: its likelihood reads the data column(s) [tested], which have no value for a target past the data unless one is supplied. Pass --design SOURCE=FILE, a file in the stream's own format giving the column(s) for each target, with --design-provenance SOURCE=prospective|realised.
```

A score whose outcome rows were observed under other design values than the
forecast read, of either provenance:

```text
error: the score is refused, and nothing is written: the forecast of 'survey' for [1961-01-15, 1961-01-22) read tested = 400 from its design (stated prospective), and the outcome row was observed with tested = 250. A forecast under other design values is not scored against it. To score a forecast of what was performed, predict with --design survey=FILE giving the values the outcome rows were observed under, stated --design-provenance survey=realised, and score that forecast.
```

## What is deleted

`--realised-design` and everything that serves only it:

- `args/mod.rs:1879-1888`, the flag and its doc; `:1716`, the
  `conflicts_with = "realised_design"` on `--design`; `:2026-2028`, its entry in
  the list of posterior flags a fixed point refuses.
- `predict_command.rs:35`, its clause in the fixed-point refusal; `:99`, `:141`,
  its plumbing through `PosteriorFlags::into_parts`.
- `fit/forecast_output.rs:189-194`, the refusal; `:512-516`, its arm in
  `design_of`.
- `fit/predict.rs:2441`, its reconstruction in `repose`; `:3070-3074`, its
  clause in the not-a-forecast refusal.
- `fit/forecast_plan.rs:53-72`, `DesignMode::ExPost` and its label (the enum
  becomes `Availability`); `:83-84`, `DesignInput::ExPost`; `:268-269` and
  `:277`, its mentions in `StreamRefusal` messages; `:434`, its arm; `:782`, its
  sentence in `target_design`'s doc; `:840-846`, the `ExPost` arm of
  `target_design`.
- `fit/forecast_driver.rs:357-358`, the remedy naming it.
- `compare/stored.rs:707`, its field in a constructed `PosteriorFlags`.
- `args/types.rs:117-120`, its mention in `CovariateStatement`'s doc.
- `fit/observed_rows.rs:75-76`, the sentence on an ex-post forecast in
  `ObservedRow::design`'s doc.
- Tests: `fit/forecast_plan.rs:1348-1361`
  (`an_ex_post_design_reads_the_held_out_rows_and_never_their_outcomes`) and the
  `--realised-design` assertion at `:1296`; `fit/forecast_driver_tests.rs:1000`,
  `:1047`, `:1064` (the `ExPost` driver cases); `fit/predict.rs:7144-7145` (the
  address keyed by `ExPost`, rewritten for the two availabilities);
  `predict_command/tests.rs:327`, `:425`, `:660-661`, `:711-719`
  (`a_realised_design_forecast_is_refused`), `:1559-1564`;
  `tests/fit_predict_forecast.rs:865-872`
  (`a_realised_design_forecast_is_refused`) and the `--realised-design` line at
  `:951`.
- Documentation: `docs/camdl-run-spec.md:987`, `:1029`, `:1085-1086`,
  `:1584-1585`, `:9124`; `docs/commands.md:385`, `:415`, `:579`;
  `docs/engineering/forecasting.md:547-550` and the leakage-table row at `:634`.
  The proposals that mention it (`2026-11-20-run-store-api.md`,
  `2026-11-23-prediction-and-scores.md`) are decision records and are not
  edited.

`Covariates::interpolation` and the `covariates.interpolation` block of
`forecast.json` are replaced by `rows_after_origin`, and the label-only
`pre_cut_dependence` call in `run_forecast` (`fit/forecast_output.rs:570-585`)
goes; the fit keeps its record through `fit_dependence`.

## Implementation plan

Each commit lands on its own with its tests green. A test written to fail first
is run red against the unchanged source, then green with the change, and the
change is mutation-checked by reverting the source with the test kept. Every
commit cites this proposal in a `Proposal:` footer. The full gate runs after
commits 5, 7 and 9.

1. **Delete `--realised-design`.** Everything under "What is deleted" except the
   documentation of the new flag. `fit/forecast_driver.rs:357` loses its remedy
   and says only that a prospective design is not scored (commit 8 gives the new
   rule). Tests: the deleted tests go; one test asserts that
   `camdl predict @fit --horizon "2 weeks" --realised-design` fails with clap's
   unknown-argument error. Prediction encodings are unchanged: `design_mode`
   still serializes `prospective`.

2. **One owner of the labels.** `fit::input_labels` with the two constants; the
   three copies of the covariate label read it. No output changes. Test: a unit
   test that the label `score.json` writes is the constant `compare` reads, by
   constructing one manifest and reading it back.

3. **The first-row gap (2).** In `pre_cut_dependence`, a `linear` or `constant`
   table whose first row is after the cut, read from before it, depends on that
   row. Red test (below, `values_before_a_tables_first_row_depend_on_it`).
   Changes `fit.meta.json` and `forecast.json` only for such a table, under
   `--allow-forcing-extrapolation`.

4. **The lag a phase is judged at (3).** `LagBound`; `pre_cut_dependence` takes
   the bound; the forecast passes the draws' range (the subsampling moves before
   it), the fit passes `AtLeastZero`. Red test (below,
   `a_parameter_lag_is_judged_at_the_draws_lags`). The forward `classify` takes
   the same bound in place of `Lag::Parameter`'s "every row is read". Test:
   `a_parameter_lag_within_the_reach_over_every_draw_needs_no_statement` (lag
   draws all 15 days, origin day 24, reach 14 days, step table with rows at 0,
   20, 40, 63: the last argument is day 23, before the origin; today
   `Lag::Parameter` makes it a `Table` read). The existing parameter-lag tests
   (`:914-942`, `:997-1009`) pass a bound with minimum 0, which reproduces
   today's judgement.

5. **One substrate, `rows_read`, and the forward interpolation gap (4).**
   `rows_read` and `ArgumentWindow`; `classify`, `pre_cut_dependence` and
   `hold_refusal` become windows over it. The existing test
   `a_lagged_table_needs_a_statement_only_once_the_reach_exceeds_its_lag` is
   corrected: its 7-day reach reads the day-21 argument, interpolated toward the
   day-40 row, so it needs a statement; a reach of 6 days, whose last argument
   is day 20, the row itself, keeps the needs-no-statement case. This correction
   changes what the test asserts, so the commit says so in its subject and body
   and the reviewer checks the arithmetic. Every other existing classification
   and dependence test is expected to pass unchanged (_inferred_, by working
   each through the definition of `rows_read`; the commit runs them), and that
   is the evidence that the substrate reproduces the old judgements outside the
   three gaps.

6. **The refusal before the origin (D5).** `AfterOrigin` per forcing across the
   three phases; `Covariates::resolve` refuses a forcing any phase depends on
   with no statement, and offers `hold` under the one condition.
   `covariates.interpolation` becomes `rows_after_origin`; the `parameters`
   line. Red integration test in `tests/fit_predict_forecast.rs`:
   `a_forecast_whose_filter_reads_a_forcing_interpolated_toward_a_row_after_the_origin_is_refused`
   (a fixture with weekly observations and a linear forcing table with rows
   every 30 days, origin between two rows; today the forecast runs with a note).
   The same test then passes `--covariate temp=prospective` and checks
   `rows_after_origin.conditioning`, and passes `--covariate temp=hold` and
   checks the hold refusal. Unit test:
   `hold_is_refused_when_the_value_at_the_origin_depends_on_a_later_row`. The
   `forecast.json` byte pins move, in their own commit before this one if the
   pin change is larger than the fixture.

7. **Design provenance (D6).** `Availability`, `CovariateStatement::Known`,
   `--design-provenance`, `DesignInput::Supplied`, the plan's per-source
   `design`, `ForecastKey.design`, `PredictIdentity` version 10, the
   `forecast.json` `design` block and top-level `labels`, `repose`, the score's
   label, `RealisedInputs` in `compare`. Tests:
   `a_design_file_without_provenance_is_refused`,
   `a_provenance_without_a_design_file_is_refused`,
   `a_realised_design_labels_the_forecast_and_its_score` (forecast, then score,
   reading both manifests' `labels`),
   `prospective_and_realised_designs_key_two_forecasts` (the address test at
   `fit/predict.rs:7144`, rewritten), `repose_round_trips_the_design_provenance`
   (a stored forecast with `realised` design is scored, which recomputes it byte
   for byte), and in `compare`,
   `scores_of_realised_and_prospective_designs_are_not_differenced`.

8. **Scoring a prospective design.** The driver's refusal at
   `fit/forecast_driver.rs:355` becomes the comparison of the outcome row's
   design with the target's. Tests:
   `a_prospective_design_is_scored_where_the_outcome_design_matches` and
   `a_prospective_design_whose_outcome_design_differs_is_refused`, on the
   positivity fixture `forecast_driver_tests.rs` already uses (`survey_plan`),
   the first red today.

9. **Documentation.** Run specification §2.2.2 (the rule by phase, the rows
   counted, the hold condition, the corrected lag sentence) and its
   `forecast.json` and `score.json` entries; `docs/engineering/forecasting.md`
   §1.7 (the paragraph "One dependence is reported and not closed" is replaced
   by the phase rule and the fitting-input paragraph; the design paragraph by
   `--design-provenance`) and the leakage table (the rows "Realised design
   values" and "Rows after the origin moving an interpolated forcing before it"
   become "refused until stated; `realised` is a label", and a row "Training
   rows revised after the origin" with "nothing; not closed");
   `docs/commands.md`; `--help` for `--covariate`, `--design` and
   `--design-provenance`.

## Deviations in the implementation

The implementation on branch `prediction-provenance` follows the plan above,
with these differences.

- **Order and splits.** The branch first renames the prediction outputs still
  named `mode`: the identity's and the store attributes' `mode` become
  `requests` (`RequestKinds`), the constant `mode` column of
  `forecast/<stream>.tsv` and the constant `"mode": "fixed_origin"` of
  `forecast.json` are deleted (the request is in `options.requests`), and
  `score.json`'s `modes` and `scored[].mode`, and compare's `mode` and check
  `Mode`, become `requests`, `request` and `Request`. The version bumps are made
  there once and cover the provenance commits: the prediction's identity 10 → 11
  (from 10 on main), `camdl.forecast/v13` (from v12 on main), `camdl.score/v8`,
  and the score's identity 5 → 6. Commit 5 is two commits: `rows_read` under
  `pre_cut_dependence`, with every existing test unchanged, then the forward
  classification on it, which corrects
  `a_lagged_table_needs_a_statement_only_once_the_reach_exceeds_its_lag` alone.
  Commit 6 is three: the per-phase record, the fit phase in the trigger (brief
  `provenance-fit-phase.md`) and the hold condition (brief
  `provenance-hold.md`). Commit 7 is two: the flag with `prospective` as the
  default, then the statement required (brief `provenance-design-flag.md`). Each
  brief's behaviour is one commit, which reverts alone. The maintainer's
  decisions then add three commits: the design-provenance checks at the command
  level, the refusal of a score whose outcome design differs for either
  provenance, and the fit phase judged at the draws' lags.
- **The filter's dependence is contained in the simulation's.** The simulation
  over `(o, o + h]` reads arguments from `o − ℓ_max`, which is at or before the
  filter's last argument `o − ℓ_min`, so every row after the origin the filter
  depends on, the simulation depends on too. No forecast is refused for its
  conditioning phase alone; it is recorded. The forecasts this proposal newly
  refuses are those the corrected forward judgement (gap 4) and the fit phase
  catch. The integration test of commit 6 as described (weekly rows, a linear
  table, no lag, origin between two rows) is refused on the branch base as well,
  by the forward check, so it cannot be red; the command-level test is a lagged
  table read only before the origin
  (`a_forecast_reading_a_forcing_only_before_its_origin_is_refused_until_stated`),
  which ran with a note on the base.
- **The refusal's headline** is chosen by where the simulation reads the table:
  "read after the forecast origin" when its last argument is after the origin,
  and "read before the forecast origin in a way that depends on its rows after
  it" otherwise, with the last argument and the row.
- **The design refusal** names the origin and not the number of targets: it is
  made before the plan that knows them.
- **The design label** joins `fit::input_labels` with its first reader (commit
  7), not in commit 2, where it would be unused.
- **A draw's lag** is evaluated by `eval_resolved` in a context built from the
  draw's initial state, which the lag does not read (E425).
- **The input-class fixture** for `--covariate` varies the statement to
  `realised`, since `hold` is refused on the forced fixture's origin.

## Tests for the two reported gaps

Both are written in `fit/forecast_covariates.rs`'s test module, using its
fixtures (`forcing`, `table`, `model`, `dependence`). Each fails against the
current source; the values the current source returns were checked by a probe
test run on the branch base and then removed.

```rust
/// A table whose first row, at day 60, is after a cut at day 50. Before its
/// first row a table holds that row's value (under
/// --allow-forcing-extrapolation), so a run from day 0 reads the day-60 row's
/// value at every time before the cut, for a linear and a step table alike.
#[test]
fn values_before_a_tables_first_row_depend_on_it() {
    let late = |m: InterpMethod| TimeFuncKind::Interpolated(Interpolated::knots(
        [60.0, 100.0].map(Expr::const_).to_vec(),
        [4.0, 5.0].map(Expr::const_).to_vec(),
        m,
    ));
    for m in [InterpMethod::Linear, InterpMethod::Constant] {
        assert_eq!(
            dependence(vec![forcing("pop", late(m.clone()), None)], 50.0),
            vec![("pop".to_string(), 1)],
            "{m:?}"
        );
    }
}
// Today: `vec![]` for both methods.

/// A linear table with rows at 0, 20, 40, 60 and 100 and a lag that is a
/// parameter. With every draw's lag 15 days, the run before a cut at day 50
/// reads arguments up to day 35, which interpolate between the rows at 20 and
/// 40, both before the cut: no dependence, as for a constant lag of 15. With
/// one draw at 5 days, the arguments reach day 45 and interpolate toward the
/// day-60 row.
#[test]
fn a_parameter_lag_is_judged_at_the_draws_lags() {
    let parameter = || vec![TimeFunction {
        lag: Some(Expr::param("gamma")),
        ..forcing("pop", table(InterpMethod::Linear), None)
    }];
    assert_eq!(dependence_at(parameter(), 50.0, LagBound::Draws { min: 15.0, max: 15.0 }), vec![]);
    assert_eq!(
        dependence_at(parameter(), 50.0, LagBound::Draws { min: 5.0, max: 15.0 }),
        vec![("pop".to_string(), 1)]
    );
    assert_eq!(
        dependence_at(parameter(), 50.0, LagBound::AtLeastZero),
        vec![("pop".to_string(), 1)],
        "the fit phase is judged at 0"
    );
}
// Today: `pre_cut_dependence` takes no bound and returns `[("pop", 1)]` for
// the parameter lag (the existing assertion at `:1007`).
```

`dependence_at` is `dependence` with the bound passed through; it is added with
the test, and the `LagBound` it names does not exist yet, so the second test
fails to compile until commit 4, which is its red state.
