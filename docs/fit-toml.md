# The `fit.toml` reference

A `fit.toml` is the runtime config for `camdl fit run` — it names the model, the
data, what to estimate, what to fix, and the one inference method to fit with.
It is **not** part of the model language: the `.camdl` file declares parameter
names and kinds (and optional domain bounds and priors); `fit.toml` selects
which parameters to estimate, fixes the rest, and supplies or narrows bounds and
priors for the fit. Every field below is verified against the parser
(`config_v2.rs`).

For the workflow these configs drive, see `camdl docs workflow`.

## A complete example

```toml
store = "camdl-store"             # the run store's root (optional; relative
                                  # to this file — see "How paths resolve").

[model]
camdl = "model.camdl"

[data.observations]               # one key per observation stream in the model
cases = "data/cases.tsv"

[estimate]                        # the parameters to infer
beta  = { bounds = [0.001, 0.5], start = 0.04,
          prior = { log_normal = { mu = -2.0, sigma = 1.0 } } }
gamma = { bounds = [0.01,  1.0], start = 0.12,
          prior = { log_normal = { mu = -1.2, sigma = 0.5 } } }
s0    = { bounds = [0.01, 0.30] }  # initial state

[fixed]                           # held at a value, not estimated
rho = 0.6
k   = 10.0

[method]                          # the one way this file fits the problem
algorithm = "pgas"
backend   = "chain_binomial"
chains    = 4
particles = 600
sweeps    = 300
# starts = "from_prior"           # the default here: every parameter has a prior
```

The file has two halves. Everything above `[method]` is the **problem** — the
model, the data, the estimate/fixed partition, the priors — and every reader of
a fit config reads it: `simulate --draws prior --fit`, `pfilter --fit`,
`profile --fit`. A file with no `[method]` at all is a complete problem for
those. `[method]` is the **inference**: how `fit run` fits that problem. A
second way of fitting the same problem is a second file with the same problem
half and a different `[method]` (`camdl fit new --from fit.toml
fit-if2.toml`
copies the file with provenance; edit the table). The run store puts both runs
in one problem folder, `camdl-store/<build>/fit/<model>-<hash>/`, because the
problem's identity leaves the method out.

## Sections

**`[model]`** — `camdl = "path/to/model.camdl"`.

**`[data.observations]`** — one key per observation stream declared in the
model, each mapped to a TSV path.

`[data.holdout]` (same shape) and `holdout_after = <time>` (under `[data]`) are
**applied at fit load** (gh#585). Under `holdout_after` a row trains if the
_end_ of what it measures is at or before the cutoff. The cutoff is a model-time
number, a date under a calendar-anchored model (the instant that day begins), or
an anchored form such as `last_obs - 6 weeks`, where `last_obs` is the latest
end of an observed row over the full files. For a `closing_at` or window-column
stream the end is the row's label, so the row labelled with the cutoff trains.
For a stream labelled by the start of its period (`covers = day(time)`,
`starting_on`, `ending_on`) the end is later than the label: under
`holdout_after = 10` the `day(time)` row labelled 10 covers day 10, ends at 11
and is held out. Every bound stream must keep a training row with a value, and
some row with a value must be held out: an `NA` row keeps its place among the
rows but is no observation to train on or to score. Under `[data.holdout]` every
row of the training files trains, and every row of the holdout files must end
strictly after the training extent, the latest end among the training rows of
every stream (tail-only).

Every fit records which rows it trained on in `fit.meta.json` as
`training_partition`: per stream the number of leading rows that trained and
their row digest, and the training extent. The fit prints the rows trained, the
extent and the first held-out row of each stream. A stored fit keeps the
held-out rows' dates and not their values, so scoring them needs the values
again: `camdl predict @fit --condition filter --data STREAM=FILE` predicts each
held-out row one step ahead from the file (the fit's data file, held-out rows
included; `--data-held-out STREAM=FILE` takes the held-out rows alone), and
`camdl score` scores that prediction against the same file.
`camdl compare @a @b --data STREAM=FILE` does both for each fit and compares the
held-out rows; `--in-sample` compares fits on their training rows instead. The
one-step prediction of a held-out row is filtered through every row before it,
training rows included; scoring the held-out file on its own, from a filter that
starts at the prior with nothing assimilated from the training window, would be
a different (and unfairly harsh) quantity.

A table forcing can carry information from after the training extent into the
fit: a cubic-spline table (`method = spline`) depends on every row, so its
values before the extent depend on its rows after it, and a linear table whose
extent falls strictly between two rows interpolates toward the first row after
it. `fit run` says so once per forcing, as a note ("values before the cut depend
on N rows after it", the cut being the training extent), and records it in
`fit.meta.json` as `forcing_interpolation`. It refuses nothing and changes no
value: to keep the held-out period out of the fit, end the table at the extent,
or use `method = constant`, whose value at a time depends only on rows at or
before it. A forcing with a `lag` is judged at `t − lag`, and a lag that is a
parameter as a lag of 0. A forecast from the fit judges the fit's dependence at
the lags of its draws, and one whose fit depends in this way on a row after the
forecast's origin is refused until that forcing has a `--covariate` statement.
The rules are the run spec's, §2.2.1, "Table forcings across a cut", and §2.2.2,
"Forcings read after the origin".

camdl can judge only the rows it is given. A table processed before camdl reads
it can carry information from after its last row: values smoothed or
interpolated over a longer series (a smoothing spline fitted to 1944–1964 and
then cut at 1960 still holds the 1961–1964 data in every value), imputed or
back-filled values, revised values, or a column shifted in time in the file
rather than through a `lag`. camdl cannot detect any of these. For a held-out
score that means what it says, build each covariate table from data up to the
training extent, and express a delay as a `lag` in the model.

`camdl profile --fit` applies the holdout as `fit run` does, through the same
function, whether its data come from `--data` or from the config: under
`holdout_after` every cell fits only the rows that end at or before the cutoff,
and a `[data.holdout]` config's training files are fitted whole, its holdout
files checked against the bound training data by the same tail-only rule.

`[synthetic]` may stand beside `[data]`: `fit run` then fits the real data, and
the synthetic block records the truth a recovery check reads.

**`[data.tables]`** — one key per external input the model declares, each mapped
to the file that supplies it. A model declares an external input as a table,
`C[src: patch, dst: patch] : real 'ratio = external("contact")`, or as a
forcing's data, `data = external("school")` (language spec §6.5 and §7). Each
needs a file when the model is run, and `[data.tables]` is where a fit config
gives it:

```toml
[data.tables]
school  = "../data/build/calendar/school_c1.tsv"
contact = "../data/build/contact.tsv"
```

Every command that reads a fit config binds these files: `fit run`,
`pfilter --fit`, `profile --fit`, and through a stored fit `camdl predict` and
`simulate --draws posterior --fit`. A `--table NAME=FILE` on the command line
replaces the config's file for that name, as `--data` replaces a
`[data.observations]` entry. A run is refused, naming the input, when the model
declares an external input that nothing binds, when `[data.tables]` or `--table`
names one the model does not declare, or when the file does not hold what the
declaration reads: a forcing's file without its `time_col`, `value_col` or
`key_col`, or with no row for one of its levels; or a table's long-format
TSV/CSV file missing its expected axis or value headers, containing an unknown
level or out-of-range value, or missing a cell without `default` (language spec
§6.2, §6.5).

A bound file enters the fit's identity by its bytes, not its path: the same
bytes under another path are the same fit (and are reused), and one changed byte
is another fit. The fit folder records each file's SHA-256 in `fit.meta.json`
(`table_hashes`) and keeps a copy of its bytes in `inputs/NAME.EXT`. What a fit
replays (`camdl predict`, `simulate --fit`) is the model as it was bound, so
editing the source file after the fit cannot change a past fit's predictions;
`--table` on a replay is how to run it under another file on purpose. A config
with `[synthetic]` and no `[data]` has nowhere to write `[data.tables]`, so its
model cannot declare an external input.

**`[simulate]`** — the simulated window, as this config sets it for the model.
Its one key, `from`, is where the run starts, and overrides the model's
`simulate { from }`:

```toml
[simulate]
from = "first_obs"            # or -2, or "1950-01-01" under a model origin
```

The value is a model-time number, a date under a model `origin`, or an
observation anchor with a bare-word offset (`"first_obs - 1 week"`), the grammar
of `simulate --to`. `first_obs` is the start of the earliest observed period of
the training rows this config binds, so for weekly counts with
`covers = closing_at(time, 7 'days)` whose first row is labelled day 5 it is day
−2, the day that week opened. Every command that reads the config applies it:
`fit run`, `pfilter --fit`, `profile --fit` and `simulate --fit`, where
`simulate --from` takes precedence over it. The start moves with every start the
model derives from its own (the output and emit schedules, a recurring
intervention with no `from`), and a model whose literal `from` is also a
recurring schedule's start is refused rather than guessed (the language spec,
§18).

The start enters the fit's identity through the model, not through this key:
camdl writes the resolved start into the model before keying the fit, so
`from = "first_obs"`, `from = -2` and a model written with `from = -2 'days` are
one fit when they resolve to the same day, and two windows are two fits. The
stored fit records the model with its start, so `camdl predict` and
`simulate --fit <run dir>` replay it.

**`[estimate]`** — the parameters to infer. Each value is an inline table:

| key                             | meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bounds = [lo, hi]`             | search range (hard wall; also truncates priors on Bayesian fits — `fit run` warns when resolved bounds cut off >5% of a fixed prior's mass). _Optional_ — defaults to the model's `parameters { p : rate in [lo,hi] }` domain; a `fit.toml` `bounds` may only **narrow** it, never loosen.                                                                                                                                                                                                         |
| `starts = [lo, hi]`             | per-parameter starting box for spread rules (`lhs`, `uniform`, `uniform_unconstrained`, and `from_prior`'s no-prior fallback), separate from `bounds`. _Optional_ — defaults to `bounds`; must be finite with `lo < hi`, lie inside resolved `bounds`, and be paired with `start_scale = "linear"` or `"log"`. Lets you draw starts in a finite box on an unbounded parameter (e.g. `R0 = { starts = [10, 189], start_scale = "log" }`) without walling the search or triggering `ParamNearBound`. |
| `start_scale = "linear"\|"log"` | draw scale on which box-drawing start rules map a unit draw `u` onto `[lo, hi]` (`linear`: `lo + u*(hi - lo)`, `log`: `lo * (hi/lo)^u`, requiring `lo > 0`). **Required** whenever `starts = [lo, hi]` is written so the draw scale never depends on the model's parameter kind. _Optional_ when drawing from `bounds`, where omitting it keeps the kind-derived scale (`log` for positive kinds with `lo > 0` under `uniform_unconstrained` and `lhs`, `linear` otherwise).                       |
| `start = X`                     | optional written starting value. Read by `starts = "single"` (required for every estimated parameter) and by `from_mle` / `from_params` for parameters the source omits; ignored by spread rules and by complete `from_mle` / `from_params` sources. Also sets θ₀ when converting natural-scale step equivalents. See "Where a chain starts" below.                                                                                                                                                |
| `prior = { … }`                 | prior distribution. **Required** for a `pgas`/`pmmh`/`mh` method. It also picks the default chain starts under every method, `if2` included: `from_prior` when every estimated parameter has one. See "Priors" below.                                                                                                                                                                                                                                                                              |

A parameter's step is not an `[estimate]` key: it is a setting of the method
that takes it, `[method.perturbation]` under `if2` and `[method.proposal]` under
`pmmh` and `mh` (see "Step sizes" below). A `rw_sd` or `perturb_only_at_t0` key
in `[estimate]` is refused, and the message gives the entry to write in the
method's table.

`camdl profile --fit` reads `[estimate]` the same way: without `--rw-sd`, each
cell estimates `[estimate]` less the swept and pinned parameters, and an IF2
cell steps each by the `[method.perturbation]` of an IF2 `--fit`, or the
default. A swept parameter is listed here too (its bounds bound the grid); each
cell pins it.

**`[fixed]`** — `param = value` for every model parameter you are _not_
estimating. camdl requires every declared parameter to be either estimated or
fixed.

**`[[simplex_groups]]`** — optional array of tables declaring groups of
estimated parameters that form a probability simplex (non-negative, summing to
1), such as initial-state compartment fractions. Honored by `if2` (which
perturbs members jointly in additive log-ratio space at t = 0 and maps back via
softmax, matching pomp's `barycentric` transform); other algorithms warn. Every
member must be listed in `[estimate]` with bounds inside `[0, 1]`, and a group
needs at least two members:

```toml
[[simplex_groups]]
params = ["S_0", "E_0", "I_0", "R_0"]

[estimate]
S_0 = { bounds = [0.0, 1.0], start = 0.03 }
E_0 = { bounds = [0.0, 1.0], start = 0.00005 }
I_0 = { bounds = [0.0, 1.0], start = 0.00004 }
R_0 = { bounds = [0.0, 1.0], start = 0.96991 }

[method.perturbation]
# Optional per-member log-ratio SDs (default 1/6; simplex groups are always
# perturbed at t = 0 only, so do not write `initial_state = true` on members)
S_0 = 0.05
E_0 = 0.05
I_0 = 0.05
R_0 = 0.05
```

**`[method]`** — the one inference method. `algorithm` picks the method and
`backend` the simulator it fits against: `chain_binomial` for the
stochastic-process methods (`if2`, `pgas`, `pmmh` — the ones that need
chain-binomial process noise and `balance`), or `ode` for the
deterministic-likelihood methods (`nl-sbplx` / `nl-bobyqa` / `nl-lbfgs` MLE and
the Bayesian `mh`). Each algorithm is valid on exactly one backend —
`camdl fit methods` lists the pairs, and an invalid pair is rejected at load.
`starts` says where the chains begin (below). There is no map of named stages
and no execution order: a file declares one method, and a pipeline is two files
run in turn.

**`[config]`** — fit-wide simulator settings: `dt`, the integrator step for a
model that declares none (default `1.0`). A model that declares
`simulate { dt = … }` is integrated at that step by every method; a
`[config] dt` that differs from it is refused, and an agreeing one is accepted.
`fit run --dt` sets the step from the command line under the same rule: it must
equal the model's step, and the file's `[config] dt` when the file writes one. A
design whose cells differ only in the step can so share one file that writes no
`[config] dt`, each cell passing its own `--dt`. A `dt` written at the top level
of the file is a typo, not a setting. (The forward backend for synthetic-data
generation is `[synthetic].backend`, not a `[config]` setting — gh#241; the
method declares its own `backend`.)

`allow_forcing_extrapolation = true` lets the fit evaluate a forcing outside the
range it is defined on — an `interpolated` forcing before its first or after its
last data point, a `bspline` outside its window — holding its end value there.
Without it such a fit is refused, naming the forcing, its range and the side it
was evaluated on. Under it each such forcing gets one warning naming its range
and the span held, and the fit's `run.json` records the override. The setting is
part of the fit's identity (a fit made under it and one refused without it are
different computations), and `fit run
--allow-forcing-extrapolation` sets it.
`camdl predict` of such a fit runs under it too.

**`[predict]`** — defaults of the predictions made from this fit's runs.
`particles = N` is the particle count of each filter a one-step prediction or a
forecast runs per posterior draw, which `camdl predict`, `camdl score` and
`camdl compare` take when `--particles` is not given:

```toml
[predict]
particles = 2000
```

Without it a prediction's filters run at the count of a filter the fit itself
ran: a `pmmh` fit's `particles`, or an `if2` fit's
`[method.loglik_eval] n_particles`, the count of its final likelihood re-score.
A `pgas` fit has no such count (its conditional SMC particles are not a
filtering count), nor does any other method, and its predictions default to 500.
`--particles` overrides each. `[predict]` changes nothing the fit computes, so
it is in neither the problem's nor the method's identity: a file that differs
from another only in it names the same stored run. The run keeps the fit file
that computed it and its predictions read `[predict]` from there; a later
`fit run` that reuses the run with a different `[predict]` says so and does not
change it (pass `--particles`, or `--force` to compute the run again). Each
prediction records the count it used and where it came from in its manifest
(`particles`, `{"n", "source"}`).

Observation times need not lie on the grid `t_start + k·dt`. `if2` and `pmmh`
step exactly to every observed period's start and end; `pgas` steps only on its
grid and refuses a run in which any period starts or ends off it, naming the row
and the two grid times either side — choose a `dt` that puts every boundary on
the grid, or fit with `if2` or `pmmh`. There is no setting for this.

## Step sizes

IF2 perturbs each estimated parameter by a random walk, and `pmmh` and `mh`
propose each move from a normal distribution around the current value. The SD of
each is a setting of the method, written in that method's table under
`[method]`, in z: the unconstrained coordinate the method moves in, θ = g(z),
where g is the parameter's map onto its bounds (run spec §6.3).

```toml
[method]
algorithm = "if2"
backend = "chain_binomial"
chains = 4
particles = 1000
iterations = 50
cooling = 0.5

[method.perturbation]
beta = 0.1
I0 = { sd = 0.2, initial_state = true } # perturbed at t = 0 only
```

```toml
[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 4
particles = 500
iterations = 20000

[method.proposal]
beta = 0.5
```

A `[method.perturbation]` entry is a bare SD, or a table with `sd` and
`initial_state`; `I0 = { initial_state = true }` takes the default SD. A
`[method.proposal]` entry is a bare SD. Each table may name estimated parameters
or a sub-table named after a model `reparameterizations { }` entry (for example
`[method.proposal.total_and_share]` or `[method.perturbation.total_and_share]`
with keys for that map's coordinates), and only its own method reads it:
`[method.proposal]` under `if2`, or `[method.perturbation]` under any other
method, is refused at load. `pgas` and the `nl-*` optimizers take no
per-parameter step.

A parameter the table leaves out takes a default chosen from its map. Under IF2
the default is 1/20 in z on an `Interval` or `LogInterval` map and 1/5 on a
one-sided map (`LowerBounded`, `UpperBounded`). A member of a
`[[simplex_groups]]` entry is perturbed on its group's log-ratio coordinate
instead, by 1/6 unless its entry gives an `sd`, and only at t = 0. Under `pmmh`
and `mh` the default is 0.25 on every map with a finite end. An unbounded `real`
or `instant`, on the `Identity` map, has no scale to take a default from: its
step must be written, and on that map z is θ itself, so the value is a
natural-scale SD. PGAS's Metropolis-within-Gibbs move (`use_nuts = false`)
starts every parameter at 0.25 in z and has no table. These defaults are
heuristics. Each is a starting point the launch table marks as `default`; check
the traces of a parameter that does not move.

A step written at its default value and a step left out are the same run: the
run's identity holds the resolved step of every parameter, so the two key alike.

A `[method.proposal]` value is the proposal SD itself; no factor is applied.
With `adapt = true` (the default) it is the shape of the proposal until
`adapt_start`, and a global scale adapts from the first step; from `adapt_start`
the proposal's covariance is learned from the chain, and adaptation stops at
`burn_in`. With `adapt = false` the written SDs are the proposal for the whole
run.

**What a step of s in z means.**

| map (from the kind and the box)                     | a step of s in z                                                                                        |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `Identity` (`real`, `instant`, no range)            | θ moves by s                                                                                            |
| `LowerBounded` (a positive kind, no upper bound)    | the distance θ − lo to the bound is multiplied by about e^±s: s = 0.2 is about ±20%                     |
| `Interval` (`probability`; [0, hi]; a signed box)   | at the midpoint θ moves by s·(hi − lo)/4; near an end the odds (θ − lo)/(hi − θ) are multiplied by e^±s |
| `LogInterval` (a positive kind on [lo, hi], 0 < lo) | at the geometric midpoint ln θ moves by s·ln(hi/lo)/4                                                   |

On `Interval` and `LogInterval` the natural-scale step that one z value gives
depends on the box: widening the bounds of a `LogInterval` parameter increases
ln(hi/lo), and with it the natural-scale step of the same z. After changing
bounds, read the natural-scale step the launch table prints beside each
parameter (`step(z)=0.050 ≈ 0.0093 natural at start 0.25`). It is the step
converted at θ₀, the parameter's written `start` when given, else the middle of
its finite box; `run_inputs.json` records the same value under `steps`.

**`initial_state`.** A parameter that enters the model only through its initial
state (`init { I = I0 }`) is selected by the data only through the state it sets
at t = 0. IF2 perturbing it before every observation would move it with nothing
to select it afterwards, so under IF2 such a parameter must carry
`initial_state = true`, and IF2 then perturbs it at t = 0 only. `fit run` reads
where each estimated parameter enters from the compiled model, and refuses an
initial-state-only parameter without the flag, and the flag on a parameter that
enters the dynamics or an observation, naming where it enters. When the compiled
model holds a reference that cannot be resolved, the flag is refused on every
parameter.

**A parameter the method cannot use.** IF2 and the `nl-*` optimizers read only
the likelihood, so they refuse an estimated parameter that the likelihood does
not depend on, including one that appears only in another parameter's prior.
`pmmh`, `mh` and `pgas` accept a hyperparameter of an estimated parameter's
prior, warn on a parameter with no connection to the likelihood and a proper
prior of its own (its marginal posterior is that prior), and refuse one with no
connection to the likelihood and a flat prior, whose posterior is not a
distribution. Each refusal names the parameter; fix it in `[fixed]` or remove it
from `[estimate]`.

**Porting from pomp.** pomp's `mif2` applies `rw.sd` on its transformed
(estimation) scale when the model supplies parameter transformations (pomp
6.5.0.0, `man/mif2.Rd`, argument `rw.sd`). That scale equals camdl's z only
where the maps coincide: pomp `log` on an unboxed rate (camdl `LowerBounded` at
0), pomp `logit` on an unboxed probability (camdl `Interval` on [0, 1]), and no
transformation (`Identity`). There, copy the number. A boxed parameter has a
different z. For pomp `log` on a camdl `LogInterval` [lo, hi], divide by L·u(1 −
u), with L = ln(hi/lo) and u = ln(θ₀/lo)/L at your start θ₀. For example, β in
[0.05, 1] at 0.25 has L = 3.00 and u = 0.537, so L·u(1 − u) = 0.745, and pomp's
`rw.sd = 0.02` becomes `beta = 0.027`. In general, convert through the natural
scale at θ₀: the natural step is s_pomp times |dθ/d(pomp coordinate)| there
(θ₀·s_pomp for `log`), and the step in z is that natural step divided by |dθ/dz|
at θ₀. pomp's `ivp(s)` is `{ sd = s, initial_state = true }`. pomp's `pmcmc`
applies no transformation (`R/pmcmc.R`), so an `mvn_diag_rw` SD is a
natural-scale SD: divide it by |dθ/dz| at θ₀ for `[method.proposal]`.

The slope |dθ/dz| at θ₀ is θ₀ − lo on `[lo, ∞)`; hi − θ₀ on `(−∞, hi]`; (θ₀ −
lo)(hi − θ₀)/(hi − lo) on an `Interval` [lo, hi];
θ₀·ln(θ₀/lo)·ln(hi/θ₀)/ln(hi/lo) on a `LogInterval` [lo, hi]; and 1 on
`Identity`. A config that still writes `rw_sd` is refused with this conversion
done: the message gives, per parameter, the step in z that matches the old
natural-scale step at θ₀, and the natural-scale step the default would give
there. Leaving a line out is not the same as converting it; it switches that
parameter to the default step.

## One model under several covariate files

A model of measles in a school-age population scales transmission by a daily "in
term" indicator, read from whichever school calendar the run is given:

```camdl
forcing {
  term : interpolated 'ratio {
    data      = external("school")
    time_col  = "date"
    value_col = "in_term"
    method    = constant
  }
}
```

Two fit configs differ only in the calendar they bind:

```toml
# fit_c1.toml
[model]
camdl = "measles.camdl"

[data.observations]
cases = "../data/build/cases.tsv"

[data.tables]
school = "../data/build/calendar/school_c1.tsv"

# … [estimate], [fixed] and [method] as for any fit
```

```toml
# fit_c2.toml: the same file, except
[data.tables]
school = "../data/build/calendar/school_c2.tsv"
```

```bash
camdl fit run fit_c1.toml
camdl fit run fit_c2.toml
```

There is one model file, so `camdl compare` and the store see one model fitted
twice: the two fits differ in their `table_hashes`, their run ids and their
likelihoods, and in nothing that came from the model. A third calendar is a
third config or, for a quick likelihood at fixed parameters, a flag:

```bash
camdl pfilter measles.camdl --fit fit_c1.toml --params theta.toml \
  --table school=../data/build/calendar/school_c3.tsv
```

## One model over several data windows

A model whose run starts one week before its data begin can say so once, and
leave the window to the data:

```camdl
simulate { from = first_obs  to = 5479 'days  dt = 1 'days }
```

Each data window is then a config. Two configs that bind the 1950–1963 and the
1950–1960 notifications fit the same model from two starts, each at the opening
of its own first observed week:

```toml
# fit_full.toml
[model]
camdl = "he2010.camdl"

[data.observations]
cases = "../data/build/cases_1950_1963.tsv"
```

```toml
# fit_refit.toml: the same file, except
[data.observations]
cases = "../data/build/cases_1950_1960.tsv"
```

When the data do not fix the start (scoring a held-out window from a model
fitted on another), the config states it:

```toml
[simulate]
from = "1961-01-01"   # a date needs `origin = date(...)` in the model
```

## How paths resolve

**Every path written in the `fit.toml` is relative to the `fit.toml` itself** —
`[model].camdl`, `[data].file`, each `[data.observations]`, `[data.holdout]` and
`[data.tables]` stream, `store`, and a `starts` source that is a file
(`from_params = "theta.toml"`). Absolute paths pass through unchanged (and draw
a portability warning, since they pin the config to one machine's layout).

The rule is the one Cargo and `pyproject.toml` use: a path written **in a file**
anchors at that file, so the config is relocatable as a unit and runs the same
from any working directory. What does _not_ come from the file — the
`camdl-store/` default when no `store` is declared, and `CAMDL_STORE` — anchors
at the working directory instead, since that is the frame you typed it in.

Concretely, for this layout:

```
<repo>/camdl/fit.toml
<repo>/camdl/bvd_province.camdl
<repo>/data/build/camdl/cases.tsv
```

every path takes the same base, whichever directory you run from:

```toml
store = "../camdl-store" # <repo>/camdl-store

[model]
camdl = "bvd_province.camdl" # <repo>/camdl/bvd_province.camdl

[data.observations]
cases = "../data/build/camdl/cases.tsv" # <repo>/data/build/camdl/cases.tsv
```

`fit run` prints the resolved output location as an **absolute** path at start,
so you can confirm where the run tree is going before it is written.

The `store` key is the run store of every command given this file: `fit run`,
and `simulate`, `pfilter` and `profile` with `--fit`. A `--store DIR` on the
command line comes above it, and `CAMDL_STORE` below it (run spec §2.1).

## Where a chain starts

`starts`, under `[method]`, is one key for one concept: where the chains begin.
Its value is a bare rule name, or a one-key table naming a rule and its source.

```toml
[method]
starts = "from_prior" # one independent draw per chain
starts = "uniform_unconstrained"
starts = "lhs"
starts = "uniform"
starts = "single" # every chain at the written `[estimate].start` values
starts = { from_fit = "@scout", top = 8, jitter = 0.05 } # fan out top-k endpoints of an optimizer/IF2 fit
starts = { from_fit = "@scout", top = 8, jitter = 0.05, distinct_origins = true } # best per origin before top-k
starts = { from_posterior = "@base" } # one row of @base's posterior per chain
starts = { from_posterior = "@base", chains = [0, 1, 3] } # rows of those chains only
starts = { from_table = "starts.tsv" } # row i of starts.tsv for chain i (no shuffle, no redraw)
starts = { from_mle = "@mle" } # every chain at @mle's point estimate
starts = { from_params = "theta.toml" } # every chain at the values in the file
# starts_seed = 101 # optional seed for stochastic start generation (defaults to fit `seed`)
```

The rules fall into two kinds, and the kind is what R̂ needs to know.

**Spread** rules give each chain its own start, so the between-chain R̂ can say
whether the chains found the same posterior:

| `starts`                          | where the chains start                                                                                                                                      |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `from_prior`                      | one draw from the declared priors per chain, restricted to `bounds`; `[estimate].start` unused                                                              |
| `uniform_unconstrained`           | Stan-style boundary-avoiding draws on the unconstrained scale over `starts` (else `bounds`); `[estimate].start` unused                                      |
| `lhs`                             | Latin-hypercube stratified over `starts` (else `bounds`); `[estimate].start` unused                                                                         |
| `uniform`                         | per-chain uniform draw within `starts` (else `bounds`) for every chain, chain 0 included; `[estimate].start` unused                                         |
| `{ from_fit = "<handle>" }`       | top-`k` chain endpoints of a stored optimizer/IF2 fit fanned out across chains (`top`, `jitter`, `distinct_origins`); preserves stage-1 `origin` lineage    |
| `{ from_posterior = "<handle>" }` | a distinct row of a stored fit's posterior per chain (or of a draws TSV named directly); a source that lacks a column for an estimated parameter is refused |
| `{ from_table = "<tsv>" }`        | analyst-supplied start-points TSV: chain `i` starts at row `i` (0-based, no shuffle and no redraw); fewer rows than chains or a missing column is refused   |

`from_fit` fans the best finite chain endpoints of an upstream optimizer or IF2
fit (`if2`, `nl-sbplx`, `nl-bobyqa`, `nl-lbfgs`; sampler sources are refused)
out across this fit's chains. Optional keys in the inline table (or CLI flags
`--starts-top`, `--starts-jitter`, `--starts-distinct-origins`) control
selection and jitter:

- `distinct_origins = false` (default): rank all eligible source chains by
  final log-likelihood (breaking ties deterministically by `chain_id`). Set
  `distinct_origins = true` to retain only the best eligible endpoint per
  stage-1 `origin` before applying `top`, preventing one origin from crowding
  out independent lineages across refinement stages.
- `top = K` (optional; default: all eligible endpoints): effective parent count
  is `k = min(requested_top_or_all, eligible_count, n_chains)`. Chains
  `0..k-1` receive exact bit-equal copies of the selected endpoints; chains
  `k..n_chains-1` cycle through parents `i mod k` and add Gaussian jitter
  (`jitter`, default `0.0`, i.e., exact copies when omitted) on each
  parameter's canonical transformed scale (reusing `Transform::forward`/`inverse`),
  clipped strictly inside bounds. When `n_chains <= top`, every chain gets an
  exact copy and no jittered offspring are produced.
- **Bounds check:** an exact copied endpoint outside this fit's resolved bounds
  is refused with an error naming the parameter, source chain, value, and
  bounds — exact copies are never silently clipped.
- **Source convergence:** unlike `from_mle` and `from_posterior`, `from_fit`
  uses structural validation only (since stage-1 scout searches are expected to
  be unconverged) and prints a concise note reporting source convergence status
  and eligible/dropped chains.
- **Ancestry and repeated-discovery agreement:** each chain records its stage-1
  `origin` (a plain 0-based integer string), its immediate `parent_chain`, and
  the root stage-1 `root_fit_id`. Chained `from_fit` stages pass `origin` and
  `root_fit_id` through unchanged while updating `parent_chain`. Point-start
  sources (`single`, `from_mle`, `from_params`) carry `point_shared` ancestry
  through `from_fit` so fanning out a single-point fit cannot manufacture
  independent multi-start evidence. `fit summary` and convergence checks report
  both origin-level (grouped by `origin` using each origin's best finite
  endpoint) and chain-level repeated-discovery agreement; a single-origin or
  point-start fan-out cannot establish independent multi-start agreement.
- **IF2 selection bias:** when the source is an `if2` fit, ranking chains by
  noisy particle-filter log-likelihood estimates introduces positive selection
  bias (winner's curse). `fit_state.toml` retains the selected source
  log-likelihoods and their Monte Carlo SEs alongside the start lineage.

`from_posterior` assigns rows without replacement, in an order set by the seed,
so no two chains start from the same row while the source has at least as many
rows as chains. With fewer rows, every row is used before any is reused, and a
warning names how many chains share a start.

`from_table` takes an analyst-ordered TSV of start points (for example a Latin
hypercube or hand-picked design for IF2). Chain `i` starts at row `i` (0-based)
regardless of `seed`, the table must have at least as many rows as `chains` and
one column per estimated parameter (extra columns are ignored), every assigned
row must lie within resolved `bounds`, and a row the filter cannot score is
reported/dropped rather than silently replaced by another row. Its file is
copied into the run as `inputs/starts.tsv` and keyed by its bytes. Fit handles
(`@label`) are refused — use `from_posterior` for a stored fit's posterior.

**Point** rules put every chain at one point. R̂ is then _not assessed_ — chains
that began together agree by construction, and the summary says so instead of
reporting a pass:

| `starts`                     | where the chains start                                                                                                                                                                                                               |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `single`                     | every chain at the written `[estimate].start` values; refused if any estimated parameter omits `start`                                                                                                                               |
| `{ from_mle = "<handle>" }`  | every chain at a stored optimizer fit's point estimate (`if2`, `nl-*`; a `pgas`/`pmmh`/`mh` source is refused, since a sampler writes no MLE: use `from_posterior`); any parameter absent from the source requires a written `start` |
| `{ from_params = "<toml>" }` | every chain at the values in a flat params TOML; any parameter absent from the file requires a written `start`                                                                                                                       |

A **handle** names one stored fit run: `@label`, a prefix of the run's `run_id`,
or the run's folder. A `fit.toml` never names a run and is refused, with the
runs it made listed. A source whose stored verdict is not converged is refused,
since starting from an unconverged fit launders its multi-modality into this
one; `fit run --allow-nonconverged-source` records the choice to start from it
anyway. A `@label` names the latest invocation of `fit run --label` with that
label whose runs all completed, and `@label~1` the one before it
(`camdl-run-spec.md` §6.8). The run the handle resolved to is recorded by its
`run_id` beside the handle as typed, and that run id is what the new run's
identity keys on, so moving the label later does not change what this run
started from.

**Starting from some of a source's chains.** When a source run is multimodal —
some chains settled in a mode with far lower posterior density than the others —
the next run should start from the chains that agree. `chains = [..]` restricts
`from_posterior` to those chains' rows of the source's `draws.tsv`, and
`--starts-chains 0,1,3` does the same on the command line, on `fit run` and on
`camdl profile` alike. The whole run's verdict is then replaced by the selected
chains' own R̂: the source passes when they agree (R̂ below 1.05 for every
parameter column that varies), and is refused otherwise, or when one chain
leaves R̂ uncomputable; `--allow-nonconverged-source` lifts that refusal. An
empty list, a chain id given twice, an empty entry (`0,,1`) and an entry that is
not a whole number are refused, as they are for `--exclude-chains`. A chain the
source does not hold, or a draws file with no `chain` column, is refused. The
subset is part of the run's identity, so two subsets of one source are two runs.
Compare the modes' log-posterior densities before choosing: dropping chains from
a mode the posterior genuinely weights would remove part of the posterior.

**The default.** When the file does not say, `starts` is `from_prior` if every
estimated parameter has a prior the chains can be drawn from, and
`uniform_unconstrained` otherwise; `fit run` prints which, and why. A
bounds-uniform draw at province scale is routinely a start the filter cannot
score, because a fixed relative error in a rate is a standardised residual that
grows with the square root of the population; a prior carries the scale.

**`[estimate].start` is an explicit starting value**, never invented when
omitted. It is read only by `single` (where every estimated parameter must
declare one) and by `from_mle` / `from_params` for parameters the source does
not name. Every spread rule — `from_prior`, `uniform_unconstrained`, `lhs`,
`uniform`, `from_posterior` and `from_table` — and any complete `from_mle` /
`from_params` source ignore written `start` values at every chain count
(including `chains = 1`), and `fit run` notes when a written `start` was unused.
Under `pmmh` and `mh`, the pre-run likelihood check evaluates at the start chain
0 runs from.

`starts` is part of the method's identity: the same method under a different
rule is a different run, and a sourced rule folds the source file's content into
the run's dependencies, so a regenerated upstream re-keys the fits that started
from it. `fit run --starts <spec>` overrides the file with the same spellings
(`--starts from_prior`, `--starts from_mle=@mle`, `--starts from_fit=@scout`).

**Separating start draws from the inference seed (`starts_seed`).** Optional
`[method] starts_seed = N` (or CLI `--starts-seed N`) sets the RNG seed used
for stochastic start generation (`uniform`, `uniform_unconstrained`, `lhs`,
`from_prior`, `from_fit` jitter, and `from_posterior` row shuffling), defaulting
to the fit's `seed` when omitted. Omitting `starts_seed` or setting it equal to
`seed` preserves existing run identities and behavior bit-for-bit. When a
stochastic fit runs with a fixed `starts_seed` and different inference `seed`s,
its initial candidate starts match across runs; note, however, that if a
stochastic preflight filter refuses a candidate start under one inference seed
and triggers a redraw, the finally accepted start for that chain can still
differ.

Every method (`if2`, `pgas`, `pmmh`, `mh`, `nl-sbplx`, `nl-bobyqa`, `nl-lbfgs`)
writes a `chain_starts.tsv` recording where every chain actually began, before
any perturbation, including its `origin` and `parent_chain` columns and the
rule that supplied those values. That file, not the config, is the authority on
what a run did — a fit started with `from_mle` records `from_mle` on every row
with `origin = 0` and `ancestry = point_shared`, because every chain starts at
the upstream fit's single point.

A spread rule is a lottery over one draw, so a start the filter cannot score is
one unlucky draw rather than a verdict on the chain: it is redrawn under the
same rule, up to ten times per chain, and the chain is refused only when every
attempt fails. Every attempt is in `chain_starts.tsv` — one row per attempt,
with `attempt`, `status` (`accepted`, `rejected`, or `refused`), the filter's
`ess` at refusal and the `reason` — and the header line counts the redraws
(`retried=K`). A point rule has nothing to redraw and gets its one try.

**Reproducible keyed draws (`uniform_unconstrained`, `uniform`, `from_prior`).**
Under these three rules, each parameter of each chain draws from its own SHA-256
→ ChaCha8 stream keyed solely by
`(rule, seed, param_name, chain_id, filter_attempt, check_attempt, off_end_attempt)`.
As a result, for every chain whose first draw passes `check_params`:

- **Parameter-set and order invariance:** adding, removing, or reordering
  estimated parameters leaves every other parameter's starts bit-for-bit
  identical.
- **Bounds invariance:** changing `[estimate.<p>] bounds` changes no start when
  `starts` and `start_scale` are unchanged and the drawn values stay inside
  `bounds` (and any off-end redraw moves only the single parameter that landed
  within rounding of its bound).
- **Range invariance:** changing one parameter's `starts` range changes only
  that parameter, keeping each chain's underlying unit draw `u` unchanged.
- **Chain-count prefix invariance:** chains `0..n-1` are bit-for-bit identical
  in a fit with `m > n` chains, for all `n >= 1`.
- **Kind and domain invariance:** two models that share `[estimate.<p>] starts`
  and `start_scale` receive bit-for-bit identical starts for `<p>` even when the
  models declare `<p>` with different parameter kinds (`probability` vs.
  `positive`) or positions.

**Keyed Latin-hypercube draws (`lhs` and `camdl design lhs`).** `lhs` keys each
parameter's Fisher-Yates permutation and per-stratum jitters on its own
SHA-256 → ChaCha8 stream keyed by `("lhs", seed, param_name, n_chains, 0, 0, 0)`
(shared bit-for-bit with `camdl design lhs`). That gives `lhs` parameter-set,
parameter-order, range, and kind/domain invariance at a fixed chain count `n`:
adding, removing, or reordering estimated parameters leaves every shared
parameter's LHS column bit-for-bit identical. Changing `chains` still changes
the LHS strata (by definition of `n`-stratum stratification), so use
`uniform_unconstrained`, `uniform`, or `from_prior` if you also need
chain-count prefix invariance.

Non-box rules (`single`, `from_mle`, `from_params`, `from_table`,
`from_posterior`, and `from_prior` for parameters with a sampleable prior)
ignore `[estimate.<p>] starts` and `start_scale` and print a startup note when
either key is written. If `check_params` refuses a chain's first draw (for
example a non-positive Fourier forcing period), that chain is redrawn whole and
both `camdl fit starts` and `camdl fit run` print a note naming the row/chain
and reason so you know it no longer aligns with another config.

**Materializing starts and factorial experiments (`camdl fit starts`).** Even
with keyed draws, running a bare spread rule
(`starts = "uniform_unconstrained"`) across factorial cells does not guarantee
cross-cell alignment if one cell's particle filter refuses a start and redraws
that chain while another cell scores it. For guaranteed cross-cell alignment
(and for start predictive checks before any fit runs), materialize each cell's
start table, screen it, and fit from `from_table`:

```bash
camdl fit starts cell_a.toml --seed 7 -o starts_a.tsv
camdl fit starts cell_b.toml --seed 7 -o starts_b.tsv

camdl simulate model_a.camdl --params fixed_a.toml --sweep-file starts_a.tsv
camdl pfilter  model_a.camdl --fit cell_a.toml --sweep-file starts_a.tsv --particles 1000

camdl fit run cell_a.toml --starts from_table=starts_a.tsv --seed 7
camdl fit run cell_b.toml --starts from_table=starts_b.tsv --seed 7
```

Shared columns agree bit-for-bit between `starts_a.tsv` and `starts_b.tsv` on a
given machine and build (each cell gets its own table when estimated parameter
sets differ, since `from_table` refuses a missing column). Note that `f64::powf`
(log scale) and `f64::exp` (`uniform_unconstrained` sigmoid) have
platform-dependent last-bit precision in Rust's standard library; a workflow
that generates starts on one machine and fits on another passes the materialized
table via `from_table`, where the file is the record.

> **Unknown keys are rejected.** A misplaced or misspelled key is a hard error
> naming the offending key — `fit.toml` is parsed strictly. A top-level `dt` (it
> belongs in `[config]`) or `particle` (it is `particles`, under `[method]`)
> fails at load rather than being silently dropped, so a sweep that varies a
> typo'd knob can't quietly produce identical fits.

## Migrating a `[stages]` file

A file that still carries the stage map is refused at load, and the message
spells the rewrite for that file:

```
legacy table `[stages.posterior]`
  replacement: rename to `[method]` and run it with
    camdl fit run fit.toml
  a file carries one `[method]`; put `[stages.scout]` in its own file
  `init_mle = "scout"` has no replacement in the file: it started every chain at
  scout's point estimate, which makes R̂ uninformative. Run scout first and, if a
  warm start is wanted, write one of
    starts = { from_posterior = "@scout" }   # one draw per chain (keeps R̂ meaningful)
    starts = { from_mle = "@scout" }         # every chain at one point (R̂ not assessed)
  `init = "lhs"` becomes `starts = "lhs"`
  See `camdl docs fit-toml`.
```

Nothing is converted silently. `init` is `starts`; `init_mle` is one of the two
sourced rules, chosen by the author, with the upstream run first and named by
handle; `survey_top_k` with `survey_path` / `survey_top_k_n` is refused, and
`from_prior`, or `from_posterior` from a short run, takes its place.

## Where scoring begins

An **incidence** observation (a weekly case count, say) is the flow accumulated
over the period its row covers, and the model states that period on the stream —
`covers = day(time)`, `starting_on(...)`, `ending_on(...)`, `closing_at(...)`,
or `window_start`/`window_stop` columns (`camdl docs data`, "What a row
covers"). That declaration also decides where the likelihood begins. The first
row's period opens where the declaration says, so a model whose dynamics start
well before the data — `simulate.from` in 2011 so births and SIA/MCV covariates
shape the susceptible pool, case data from 2014 — simulates the 2011–2014 span
with the full stochastic dynamics and scores none of it. The first datum is
scored against its own declared period, never against the whole warm-up, and
there is no `fit.toml` setting for that boundary. A first period that opens
before `simulate.from` is an error naming both times: that span is never
simulated.

`camdl pfilter`, `camdl profile` and `camdl predict` bind the same declared
periods, so a fixed-θ log-likelihood or a predictive row covers exactly the
window the fit scored.

## Priors

Externally-tagged inline tables (the wire format matches the IR emission):

```toml
prior = { log_normal = { mu = 0.0, sigma = 1.0 } }
prior = { normal = { mean = 0.0, sd = 1.0 } }
prior = { beta = { alpha = 2.0, beta = 5.0 } }
prior = { log_uniform = { lower = 1e-5, upper = 1e-2 } } # uniform on the log scale
prior = { truncated_normal = { mean = 0.7, sd = 0.2, lower = 0.3, upper = 1.0 } }
prior = { uniform = { lower = 0.0, upper = 1.0 } } # explicit bounds
prior = { uniform = {} } # uniform over the param's `bounds`
prior = { half_normal = { sigma = 1.0 } }
prior = { flat = {} } # explicit "flat on purpose" — only valid in fit.toml
```

The empty `uniform = {}` form is uniform over the parameter's `bounds` (the
`[estimate.<name>].bounds`, falling back to the model's `in [lo, hi]`) — a
convenience so you don't repeat the interval. It requires bounds from one of
those sources. `truncated_normal`'s `lower`/`upper` must equal the parameter's
bounds (the prior's support and the search box are the same interval).

**Precedence:** a `fit.toml` `[estimate].prior` overrides the model's `~`
declaration, with a warning naming both (see
[How `fit.toml` relates to the model](#how-fittoml-relates-to-the-model)). If
neither is present, `fit run` with a Bayesian method **refuses to start**,
naming each parameter with no prior — camdl never falls back to a flat prior
silently, because the prior shows up in the posterior. (`profile`'s per-cell
PMMH is the one exception: it falls back to flat with a warning.) The explicit
`{ flat = {} }` is how you say "flat here, on purpose". A flat prior is not a
distribution the chains can be drawn from, so a parameter left flat also moves
the default `starts` from `from_prior` to `uniform_unconstrained`.

## Method algorithms

| `algorithm`              | backend          | role                                              | key fields                                                                                                     |
| ------------------------ | ---------------- | ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `if2`                    | `chain_binomial` | iterated filtering → MLE                          | `chains`, `particles`, `iterations`, `cooling` (+ `cooling_target_iters`, default 50, `[method.perturbation]`) |
| `pgas`                   | `chain_binomial` | particle Gibbs + NUTS → posterior                 | `chains`, `particles`, `sweeps` (+ `burn_in`, `thin`, `max_tree_depth`)                                        |
| `pmmh`                   | `chain_binomial` | particle marginal MH → posterior                  | `chains`, `particles`, `iterations` (+ `adapt`, `adapt_start`, `[method.proposal]`)                            |
| `nl-sbplx` / `nl-bobyqa` | `ode`            | NLopt deterministic optimizer → MLE               | `chains` (LHS starts) (+ `max_evals`, `tolerance`)                                                             |
| `mh`                     | `ode`            | MH on the deterministic ODE marginal → posterior  | `chains`, `iterations` (+ `burn_in`, `thin`, `adapt`, `adapt_start`, `burnin_dt`, `[method.proposal]`)         |
| `nl-lbfgs`               | `ode`            | NLopt L-BFGS (forward-sensitivity gradient) → MLE | `chains` (LHS starts) (+ `max_evals`, `tolerance`)                                                             |

The `ode`-backend methods fit the **deterministic marginal likelihood**
`p(y | θ, ODE skeleton)` rather than the stochastic `p(y | θ)` — a different
statistical object, appropriate for equilibrium or large-population models. `mh`
is the Bayesian sampler there and is gradient-free. `nl-lbfgs` requires a
differentiable model (the capability check refuses an undifferentiable gradient,
an adaptive `rk45` integrator, a scheduled effect whose jump the sensitivity
cannot cross — a reactive or estimated-time one, a `transfer(count = …)`, a
state-dependent amount — or an initial condition the gradient path cannot seed;
fixed-time fraction transfers, `add` and `set` effects are carried); `nl-sbplx`
and `nl-bobyqa` carry no such requirement. See `camdl docs inference` (the
ODE-backend fitting section) for when to pick which.

`pmmh`, `mh` and `pgas` also take `prior_only = "warn" | "refuse"` (default
`"warn"`): what `fit run` does with an estimated parameter that reaches no
likelihood term, whose posterior is therefore its prior. `"warn"` runs with a
warning naming it; `"refuse"` refuses the run. The key decides only whether a
run starts, so it is not part of the fit's identity, and it is refused under any
other method.

A `[method]` key the method's own settings leave with nothing to do is refused
at load, not ignored: `max_tree_depth` or `dense_mass` under `use_nuts = false`
(the θ-move is then Metropolis-within-Gibbs), and `adapt_start` under
`adapt = false`.

```toml
# A Bayesian fit on the ODE skeleton.
[method]
algorithm = "mh"
backend = "ode"
chains = 4
iterations = 5000
burn_in = 1000
```

Common to every method: `starts` (above), and the `dt_check` sub-table where the
method runs a dt-convergence audit. The per-parameter step tables,
`[method.perturbation]` and `[method.proposal]`, are under "Step sizes".

### Coarse warm-up step (`burnin_dt`, `mh` on `ode`)

A model often starts well before its first observation so that the transient
settles — years of warm-up before a few months of data. Nothing in that span is
scored, yet by default it is integrated at the fine `dt`, and for a long warm-up
it dominates the cost of each likelihood evaluation. `burnin_dt` integrates the
unscored span `[t_start, first observation)` with a larger fixed RK4 step and
switches back to `dt` at the first observation:

```toml
[config]
dt = 1.0

[method]
algorithm = "mh"
backend = "ode"
chains = 4
iterations = 20000
burnin_dt = 7.0 # coarse RK4 step on the unscored warm-up only
```

On the Garki `ctl_bb` mosquito model (`mh`, `dt = 1`) `burnin_dt = 7` cut the
per-evaluation cost 3.5× with a negligible change in log-likelihood. The coarse
step does change the warm-up trajectory, so check that the fitted posterior
agrees with a run at `burnin_dt` unset before relying on it.

It is off by default; `burnin_dt = dt` is also off. A fit is refused, naming
`burnin_dt`, when:

- the fit has an **incidence** stream — the flow accumulated into the first
  scored period is computed from the warm-up, so coarsening could bias a scored
  datum. Only prevalence (state-at-a-time) streams are supported;
- `burnin_dt < dt` — a coarse step must be larger than `dt`;
- the first observation is at or before `t_start` — there is no warm-up to
  coarsen;
- the model has a `balance {}` or `events {}` block — both act every substep, so
  a coarse step would change what they do;
- the integrator is `rk45` — an adaptive step has no fixed size to coarsen; use
  `rk4`;
- a recurring intervention would fire twice within one coarse step.

`burnin_dt` is part of the fit's identity: two runs that differ only in it get
distinct run ids and never share a cached posterior. The other methods do not
take it — the particle methods (`if2`, `pgas`, `pmmh`) simulate the warm-up
stochastically, and the NLopt optimizers integrate at `dt` throughout.

## Fit reparameterizations (`[method] reparameterizations`)

When a model declares a `reparameterizations { }` block (language spec §20.5),
any inference method can activate one or more non-overlapping maps in
`[method]`:

```toml
[method]
algorithm = "pmmh"
backend = "chain_binomial"
chains = 4
particles = 500
iterations = 20000
reparameterizations = ["total_and_share"]

[method.proposal.total_and_share]
total = 0.20
share = 0.25
```

- **Selection and CLI overrides.** `[method] reparameterizations` defaults to
  `[]` (canonical coordinates). `camdl fit run` accepts
  `--reparameterization NAME` (repeatable, replaces the config list) and
  `--no-reparameterizations` (forces canonical coordinates); the two flags are
  mutually exclusive.
- **Problem vs method identity.** Reparameterizations belong to `[method]`, not
  the problem: runs with different selections share the same `FitProblem` folder
  and problem ID, while getting distinct method/run IDs so canonical and
  reparameterized runs never collide in the cache.
- **Step tables and unused scales.** Write coordinate steps under
  `[method.proposal.<map>]` (`pmmh`/`mh`) or `[method.perturbation.<map>]`
  (`if2`). Scales written for replaced parameters or inactive maps are ignored
  for the active run (and reported as unused), so one `fit.toml` can be run with
  `--reparameterization` or `--no-reparameterizations` without editing the file.
- **Target constraints and simplex groups.** Every parameter in an active map's
  `replaces` list must be in `[estimate]` (none in `[fixed]`), and under every
  method an active map's targets may not overlap any `[[simplex_groups]]` entry.
- **Boxed targets.** If any replaced parameter has tighter finite bounds than
  its kind's natural domain (for example `sigma : rate in [14.45, 205]`), `pmmh`
  and `mh` enforce the box by **exact out-of-box rejection** before running the
  prior or filter (printing per-chain out-of-box rejection counts at run end and
  recording them in `pmmh_summary.json` / `mh_summary.json`). `if2`, `nl-*`, and
  `pgas` refuse boxed targets on an active reparameterization because their
  kernels/gradients cannot handle a non-rectangular feasible region without
  boundary bias; relax the box or sample with `pmmh`/`mh`.
- **Target density by method.** Bayesian samplers (`pmmh`, `mh`, `pgas`) include
  `log |det J|` (and its analytical gradient in NUTS) so they target the exact
  same posterior in model parameters. Likelihood methods (`if2`, `nl-sbplx`,
  `nl-bobyqa`, `nl-lbfgs`) optimize the likelihood alone with zero determinant
  penalty, targeting the exact same MLE.
- **Profiles.** `camdl profile --fit` reads only the problem half of a fit file:
  it ignores `[method] reparameterizations` and optimizes in canonical
  parameters, printing a one-line notice when the fit file selects maps.
- **Warm starts and exact resume.** `starts = { from_posterior = ... }` warm
  starts transfer seamlessly across parameterizations (draws are stored in model
  parameters and mapped through `from_model`). Exact `--resume` requires the
  same reparameterization plan and refuses a mismatch.

## How `fit.toml` relates to the model

The model file is the source of truth for what _can_ be estimated; the
`fit.toml` chooses and configures. Specifically:

- **Bounds** default to the model's declared range; `fit.toml` can only narrow.
- **Priors** default to the model's `~` declarations; `fit.toml` overrides. An
  override is never silent: when a parameter has both, `fit run`, `profile` and
  `simulate --draws prior` print one warning before any work, naming the
  parameter, both priors, and that the `fit.toml` one is used. A Bayesian fit
  also records the displaced model prior in `fit.meta.json`
  (`resolved_priors[].overridden_model_prior`). If the override is not
  deliberate, delete the `prior`; if it should hold for every fit, move it into
  the model.
- **Transforms** follow from the parameter's declared type and its bounds
  (`docs/camdl-inference-spec.md` §3.2), and there is no override: the transform
  maps the real line onto the bounds, so the parameter stays inside them and no
  target has a wall at a bound. A prior whose support is narrower than the
  bounds is refused (`log_normal` on bounds below zero, `beta` outside
  `[0, 1]`).
- **Bounds stay inside the kind.** Where the model declares no `in [lo, hi]`,
  `bounds` may narrow the kind's support (`[0, ∞)` for `rate`, `positive`,
  `count`, `duration`; `[0, 1]` for `probability`) but not leave it; a signed
  range is declared in the model (`phi : duration in [-120, 120]`).
- **Unbounded parameters.** With no `bounds` here and no `in [lo, hi]` in the
  model, a `real` or `instant` parameter is searched over `(−∞, ∞)` with the
  identity transform; the positive kinds (`rate`, `positive`, `count`,
  `duration`) over `[0, ∞)` with θ = eᶻ; a `probability` over `[0, 1]`. Omit
  `bounds` to keep the full declared domain — `[estimate.<p>] bounds` takes
  finite endpoints only (`bounds = [0, inf]` is refused with a message pointing
  here). A `real` or `instant` on `(−∞, ∞)` has no default step (there is no
  scale to take one from); under `if2`, `pmmh` and `mh` write its step in the
  method's table ("Step sizes"). At every chain count (`chains >= 1`) the
  `uniform`, `lhs` and `uniform_unconstrained` starts refuse an unbounded
  parameter unless you give it a finite start box
  (`[estimate.<p>] starts = [lo, hi]` with `start_scale = "linear"` or `"log"`,
  which does not wall the search); `from_prior` draws it from its prior,
  `from_table` / `from_posterior` read its start from a table, and `single`
  starts every chain at its declared `start`.
- **Hierarchical parameters** (`a ~ normal(mu, 1)`) may not have bounds that cut
  into their prior's support under `pmmh` or `mh`: the prior is not renormalised
  to the bounds, and for a hierarchical parameter the missing constant depends
  on the hyperparameter, which would bias it. Leave the bounds off (a `rate`
  keeps `[0, ∞)`, the whole support of a `log_normal`), or remove the
  hierarchical prior.

So the minimal `fit.toml` for a model that already declares bounds and priors is
just `[model]`, `[data]`, an `[estimate]` listing names (no per-param fields),
`[fixed]`, and a `[method]`.
