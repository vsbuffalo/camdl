# Design columns in simulated datasets

Status: Accepted

## Summary

A **design column** is a non-temporal column of an observation data file that a
stream's likelihood reads and for which the model specifies no sampling
distribution: the number tested in a survey, the number of notifications of
stated age, a person-time offset. `camdl predict` already uses the name
(`--design SOURCE=FILE`, `2026-11-29-prediction-input-provenance.md`).

`camdl simulate --design-from fit.toml` writes a simulated dataset on the rows a
fit's data occupies. Today it treats a design column in one of two ways,
selected by the syntactic form of the stream's projection:

- it refuses the stream, or
- for a `binomial` or `beta_binomial` whose `n` is a design column and whose
  projection is a ratio of flows, it replaces the column with a number computed
  from the simulated trajectory.

The second behaviour writes a sample size the data never had, on an assumption
about the observation process that the model does not state. This proposal
deletes it. Under `--design-from`, every design column is copied from the bound
data, and only the scored column is drawn. No type is added: the bound rows
already carry their design values.

## Background

### Design columns in a model

```camdl
age_school {
  columns   { window_start : window_start, window_stop : window_stop,
              n_5_14 : count, n_stated : count }
  projected = incidence(recovery[sch]) / sum(a in age, incidence(recovery[a]))
  n_5_14    ~ beta_binomial(n = n_stated, mean = projected, concentration = phi_age)
}
```

`n_5_14` is the scored column: the likelihood gives it a distribution.
`n_stated` is read by the likelihood and has no distribution anywhere in the
model. In the compiled model it is an `Expr::ObsColumnRef`.

### How bound rows carry design values

The loader builds one `ObservedRow` per data row
(`cli/src/fit/observed_rows.rs`):

```rust
pub(crate) struct ObservedRow {
    pub position: usize,
    pub label: f64,
    pub measures: Measures,
    pub temporal: Vec<TemporalCell>,
    /// The observed value; `None` is an `NA` row (a hole).
    pub cell: Option<ObsCell>,
    /// The values the likelihood reads. Empty for a hole.
    pub aux: Vec<(String, f64)>,
    /// The same columns as read, kept for a hole too. A column whose own cell
    /// is `NA` is absent.
    pub design: Vec<(String, f64)>,
}
```

Two facts about it matter here.

- **Values are keyed by column name.** The likelihood evaluator and the
  observation sampler both receive a row's values as `&[(String, f64)]` and look
  each one up by name. No positional order is shared between them.
- **A row is a hole if its scored cell or any design cell is `NA`.** `aux` is
  then empty and the likelihood contributes nothing. `design` still holds the
  cells that were present.

A bound stream, `fit::runner::ObsStream`, keeps these rows in its `rows` field.
`camdl predict` draws its predictions from `ObservedRow.design`
(`cli/src/fit/predict_streams.rs`).

`simulate --design-from` builds its row plan from the same `ObsStream` but reads
only the times and cells (`obs_emit::plans_for_bound_streams`). It does not read
`rows[i].design`.

### What `simulate --design-from` does with a design column today

`obs_emit::check_data_columns_supplied` takes a flag:

```rust
pub(crate) enum ColumnSupply { Nothing, ModelDenominator }
```

`--design-from` passes `ModelDenominator`. A stream is accepted when
`model_denominator_column` matches it: the projection is
`Projection::FlowRatio`, the likelihood is `binomial` or `beta_binomial`, `n` is
exactly one declared column, and that is the stream's only design column. Every
other stream with a design column is refused.

For an accepted stream, `simulate_dataset` sets `n` for each row to the ratio's
denominator flow over the row's window, rounded to an integer
(`obs_emit.rs:717-732`), writes it under the design column's name, and draws the
scored column given it.

`n` is not drawn from a distribution, because the model gives it none. It is a
deterministic function of the simulated trajectory: the same for every seed
under the ODE backend, and varying only as the trajectory does under
chain-binomial.

### The assumption inside the computed `n`

Setting `n` to the denominator flow asserts that every event in that flow was
observed and classified. The model does not say so and the compiler cannot check
it. It fails whenever the observed total is a thinned version of the modelled
flow. In the measles model above the denominator flow is every recovery in the
window, and `n_stated` is the number of those that were notified with an age
recorded.

Measured on `main` at `6ad05b8c2`, ODE backend, the first start point of the
London measles age model:

| Window    | `n_stated` in the data | `n_stated` written by `--design-from` |
| --------- | ---------------------- | ------------------------------------- |
| 728 – 756 | 161                    | 31                                    |
| 756 – 784 | 334                    | 42                                    |
| 784 – 812 | 813                    | 57                                    |

Simulated counts out of 31 cannot be compared directly with observed counts out
of 161, so the old behaviour prevents a predictive check of the counts under the
observed design. A fit of the simulated file is also not run on the design the
real fit is run on.

The behaviour is also selected by syntax. Adding a second design column to the
stream moves it from "computed `n`" to "refused" with no change in what the
stream measures.

## Design

### Invariants

1. The likelihood evaluator and the observation simulator agree on which columns
   of a stream are supplied and which are generated. The scored column is
   generated; every design column is supplied.
2. Which columns are design columns is a function of the likelihood alone. The
   projection has no part in it.
3. For a fixed parameter point and process seed, changing design values leaves
   the simulated trajectory unchanged.

### The rule

Under `--design-from`, each design cell of each row is copied from the bound
row's `design`. The scored column is drawn from the stream's likelihood given
the row's projected value and its design values. camdl does not generate a
design column.

Where no data are bound, a stream with a design column is refused, as it is
today.

### What is drawn

Let `X` be the latent trajectory, `D` the copied design and `Y` the scored
columns. For a parameter point θ the simulator draws

```text
X ~ p_θ(X)
Y ~ p_θ(Y | X, D)
```

This is the model the fit's likelihood assumes: `D` is supplied, has no
distribution, and does not inform `X`. It differs from conditioning a joint
model of the design on its observed value, which would draw `X` from
`p_θ(X | D)`. The two differ most for a stochastic process model, where a large
observed total is evidence about the trajectory.

Three consequences are stated in the run spec.

- **A design column need not have been fixed in the real process.** The number
  of notifications of stated age depends on incidence. The model treats it as
  supplied. A self-consistency test on these datasets checks that the fit
  recovers parameters under that model. It does not test whether treating `D` as
  fixed is appropriate.
- **Streams are not made consistent with one another.** A dataset can hold a
  simulated total of 100 notified cases in a window beside a copied total of 813
  notifications of stated age, because the model does not relate the two.
- **What is preserved** is the observation design: the rows and their periods,
  the pattern of holes, and the nominal sample sizes. The information a fit
  extracts also depends on the trajectory, the parameters and the dispersion;
  for a `beta_binomial`, the gain in precision from a larger `n` diminishes as
  `n` grows relative to the concentration.

### Code changes

No type is added. Each row of the plan holds a copy of its bound row's design
values, cloned once when the plan is built. The plan is built once per command,
so the copy costs one small allocation per data row and the plan needs no
lifetime tied to the bound stream.

```rust
// Before: plans_for_bound_streams passes times, labels and cells.
plan_bound_rows(obs, &s.times, &labels, &s.cells, format)?

// After: it passes the rows, and each EmitRow keeps its row's design.
pub(crate) struct EmitRow {
    pub label: f64,
    pub coverage: Coverage,
    pub at: f64,
    pub observed: bool,
    /// The bound row's design values, by column name; a column whose cell is
    /// `NA` is absent. Empty for a stream with no design column and for a row
    /// of a declared (unbound) design.
    pub design: Vec<(String, f64)>,
}
```

`simulate_dataset` passes `row.design` to the sampler as the row's `aux`, which
is the name-keyed slice it already takes, and writes each design column from it.

Deleted:

- `ColumnSupply`. Whether data are bound is already stated by
  `ObservationDesign::Bound` against `ObservationDesign::Declared`.
  `check_data_columns_supplied` becomes a refusal that only the unbound writers
  call.
- `model_denominator_column`, the `denominators` computation in
  `simulate_dataset`, and the refusal message's branches for it.

Consolidated, in its own commit before the change: the list of a likelihood's
design columns is computed twice, by `sim`'s private `aux_refs_in_likelihood`
(`multi_stream_obs.rs:66`) and by `cli`'s `pfilter::stream_aux_columns`. The
`sim` function is made public and `cli`'s is deleted, so the evaluator, the
loader, the simulator and the provenance file read one list.

The two functions were compared by reading them at `6ad05b8c2`. They list the
same argument expressions for each of the eight likelihood families, recurse
through the same expression forms (binary and unary operators, conditionals,
table-lookup indices, `unchecked_dim` and reductions), and both return each
column once, in order of first appearance. The consolidation therefore changes
no behaviour, and a test pins that (test 12).

The design is built once, when the fit config's data are loaded, before any
parameter point is simulated. That is the case today (`main.rs:2755`) and does
not change.

`--design-from` continues to refuse a stratified (long-form) stream.

### Rows

For a `binomial` or `beta_binomial` stream with design column `n`:

| Scored cell | `n` cell | Projection | Written                            |
| ----------- | -------- | ---------- | ---------------------------------- |
| present     | `n > 0`  | defined    | `n` copied; the count drawn        |
| present     | `n > 0`  | undefined  | nothing: the command stops (below) |
| present     | `n = 0`  | any        | `n = 0` copied; the count is `0`   |
| present     | `NA`     | any        | a hole: the count `NA`, `n` `NA`   |
| `NA`        | present  | any        | a hole: the count `NA`, `n` copied |
| `NA`        | `NA`     | any        | a hole: both `NA`                  |

The `n = 0` row follows the likelihood, which scores `k = 0` out of `n = 0` as
probability one whatever the projected value is (`obs_loglik.rs:500`, `:594`).
The sampler returns `0` for zero trials without reading the probability.

Rows four to six reproduce the loader's rule that a row is a hole when its
scored cell or any design cell is `NA`: the file written binds back with the
same holes.

For any other likelihood with a design column, a present row with an undefined
likelihood argument is the second case.

### An undefined observation kernel

The second row of the table is a trajectory on which the stream's probability
argument is `NaN` while `n > 0`. The likelihood evaluator handles it as follows
(`sim/src/inference/obs_model.rs:172-200`, `obs_loglik.rs:498-505`).

- The row's log-density on that trajectory is `-inf` for every observed count.
  The evaluation does not abort.
- In a particle filter this is per particle. A particle whose share is undefined
  gets weight zero at that row and the others carry on, so the likelihood
  estimate at the parameter point stays finite unless every live particle is in
  this state.
- If every live particle is, the filter pass ends at `-inf` with the cause
  recorded as a `NaN` argument, and `PFilterResult::replicate_outcome` classes
  the pass as a computational failure, not as a zero of the likelihood.

Two things follow for this proposal.

A simulated trajectory with an undefined kernel does not mean the marginal
likelihood at that parameter point is undefined. It means that this trajectory
has no distribution to draw the count from.

On such a trajectory the evaluator assigns probability zero to every count, so
the observation kernel does not sum to one there. Summed over all datasets, the
model the fit scores has total mass equal to the probability, at that parameter
point, that the kernel is defined on every observed row with `n > 0`. The
simulator can draw only from trajectories where it is defined.

The self-consistency claim is qualified accordingly: a dataset written by
`--design-from` is a draw from the model the fit scores, conditional on the
kernel being defined on the simulated trajectory. Where that probability is one,
as under the ODE backend at a point with positive flow in every window, the two
coincide. Where it is below one, as under a stochastic backend that can go
extinct, a calibration study run on the datasets that were written tests the fit
against the conditional model, and the difference grows with the failure rate.
The command reports each failure, so the rate is visible.

A general treatment of undefined observation kernels is outside this proposal.

### Failure

A present row whose draw is undefined stops the command with a non-zero exit.
Every stream of a dataset is projected and checked before any of its files is
created, so the failed dataset's directory is not written. With `--draws`, the
datasets of earlier draws stay on disk. The message names the draw, the stream,
the row's position and period in the bound file, its design values, and the
projected value with, for a ratio, its denominator flow:

```text
error: draw 37 (ds_37), stream 'age_school', row 12 [1036, 1064): the projected
share is undefined (denominator flow 0) and the row has n_stated = 94.
  The fit's likelihood is undefined at this point too. ds_01 to ds_36 were
  written; ds_37 was not.
```

No row is turned into a hole and no trajectory is drawn again.

### What the output records

Each dataset directory gains `design.json` beside the stream files:

```json
{
  "schema": "camdl.simulated_design/v1",
  "conditioning": "fixed_design",
  "streams": {
    "age_school": {
      "bound_file_sha256": "…",
      "copied": ["window_start", "window_stop", "n_stated"],
      "drawn": ["n_5_14"],
      "rows": { "observed": 23, "holes": 2 }
    }
  }
}
```

No command reads it. A dataset bound back as data is keyed by the hash of its
files, as any data file is.

`simulate` prints one line per stream with a design column:
`age_school: n_stated copied from the bound data (25 rows)`.

A dataset written this way contains values of the original data file. The run
spec says so, and that any restriction on sharing the data applies to the
dataset.

### Writers with no bound design

`simulate --obs`, `--obs-only`, `--obs-dir` without `--design-from`, the store's
per-leaf `obs/` files and `[synthetic]` in a fit config refuse a stream with a
design column:

```text
observation stream 'age_school': its likelihood reads the data column `n_stated`,
which the model has no term to generate.
  Fix: pass `--design-from <fit.toml>` to simulate on the rows of a bound data
  file, which supplies the column.
```

A `[synthetic]` problem whose model has such a stream is refused. Its recovery
study is run by writing the datasets with `simulate --design-from` and fitting
each one.

### The predictive check

```sh
camdl simulate model.camdl --draws points.tsv --fit fit.toml \
    --design-from fit.toml --obs-only-dir check/
```

`--fit` supplies the config's `[fixed]` values and tables; `--design-from`
supplies the rows and the design columns. The result is one `ds_NN/` directory
per row of `points.tsv`, each with every stream on the fit's rows.

## Run identity

`simulate --design-from` stores no result (run spec §4.6), so it declares no
input classes and this proposal adds none. No identity type changes and nothing
in a store is re-keyed.

The output changes for one kind of stream: a ratio-of-flows `binomial` or
`beta_binomial` whose `n` is a design column now carries the data's `n`.

## Out of scope

- **A model that generates the total.** Simulating `n` needs the model to give
  it a distribution and one stream's drawn column to feed another's likelihood
  within a dataset. That is also what would make streams consistent with one
  another. A separate proposal.
- **A table of points for `camdl predict`**, and pooling datasets into bands.
- **Recording a failed draw and continuing the batch.** The command stops at the
  first undefined draw.
- New model syntax, and any change to the IR.

## Tests

Fixtures use the ODE and the chain-binomial backends where the property is about
the trajectory.

1. **Copy.** A `beta_binomial(n = <column>)` stream over a ratio of flows: every
   `n` cell written equals the data's.
2. **The six row cases** of the table above, one fixture row each, including
   `n = 0` with a zero denominator flow and a hole whose `n` is present.
3. **Round trip.** The dataset binds under the same `fit.toml`, and its rows,
   periods and holes equal the original's.
4. **Two design columns with different values**, declared in one order in the
   model and in the reverse order in the file: each is copied to its own column
   and the sampler reads each by name. A non-integer design column (an offset)
   is copied at full precision.
5. **Design columns depend on the likelihood alone.** The same likelihood over a
   ratio-of-flows projection and over an incidence projection reports the same
   design columns and is accepted by `--design-from` in both.
6. **A survey's `tested`** over an incidence projection is accepted and copied.
   It is refused today.
7. **Sampling frequencies against the evaluator.** For small fixed `n` and
   projection, the empirical frequency of each count over many seeds matches the
   probability the likelihood evaluator gives it, within a stated tolerance, at
   a finite `beta_binomial` concentration.

   **Sampling frequencies against a known answer.** With
   `beta_binomial(n = 4, mean = 0.5, concentration = 2)` the shapes are
   `alpha = beta = 1` and the count is uniform on `{0, 1, 2, 3, 4}`: each has
   probability 1/5. The test checks the sampler's frequencies and the
   evaluator's five probabilities against 1/5, so it does not depend on the two
   agreeing with each other, and it pins the mean-and-concentration
   parameterisation.
8. **The trajectory does not depend on the design.** Two bound files that differ
   only in `n` give byte-identical `--projected-out` files at one parameter
   point and seed, although the sampler consumes a different number of variates.
9. **Failure after success.** With three draws of which the second has an
   undefined projection on a row with `n > 0`: exit non-zero, `ds_01` complete,
   `ds_02` and `ds_03` absent, and the message names draw 2, the stream, the row
   and its `n`.
10. **`design.json`** lists the copied and drawn columns, the row counts and the
    bound file's hash.
11. **Unbound writers refuse.** Without `--design-from`, and for `[synthetic]`,
    a stream with a design column is refused with the message above, over a
    ratio projection as over any other.

12. **One list of design columns.** For each likelihood family, a likelihood
    whose arguments reference a column twice, reference two columns in one
    argument, and reference a column inside a conditional, a reduction and a
    table-lookup index returns each column once in order of first appearance.
    Written against the `cli` function before the consolidation commit and
    unchanged after it.

## Documents

- `docs/camdl-run-spec.md` §4.6: design columns under `--design-from`, the
  statistical contract, the row cases, failure, `design.json`, the note on
  original data values.
- The `--design-from` help text in `cli/src/args/mod.rs` and the module comment
  of `cli/src/obs_emit.rs`.
- `2026-09-09-proportion-of-flows-over-a-window.md`, "Emission": amended to say
  the ratio's `n` is copied from the bound data.
