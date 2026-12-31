# camdl User Features

What makes camdl pleasant to write models in.

---

## Write the math, not the code

camdl reads like the math it represents. A transition is "from → to at rate." An
index is a mathematical subscript. A table is a lookup array.

```camdl
infection[a in age] : S[a] --> I[a]
  @ beta * S[a] * sum(b in age, C[a, b] * I[b] / N[b])
```

No hidden multiplication by population counts. No implicit scope rules. The rate
is the total propensity — what you'd write on paper.

---

## Physical units

Unit literals prevent the most common class of modeling errors: rate/duration
confusion. The compiler tracks dimensions and converts at compile time.

```camdl
time_unit = 'days

parameters {
  gamma : rate        # 1/time
  mu    : rate
}

tables {
  age_dur[age] : duration 'years = [5, 60]              # durations in years
  mu_age[age]  : rate 'per_day   = [0.00007, 0.00004]   # rates in per-day
}

simulate {
  from = 0 'days
  to   = 5 'years      # automatically converted: 5 × 365.25 = 1826.25 days
}
```

Supported: `'days`, `'weeks`, `'months`, `'years`, `'per_day`, `'per_week`,
`'per_month`, `'per_year`. Mixed-unit arithmetic works:
`0.1 'per_day * 5 'days = 0.5` (dimensionless). Adding a rate to a duration is a
compile error.

---

## Anchored vs unanchored, and calendar stepping

A model is **anchored** if it declares `origin = date(...)`; otherwise
**unanchored**. The split controls how dates and calendar arithmetic behave —
see [`docs/dates.md`](dates.md) for the full reference.

```camdl
# (a) Anchored: daily axis
time_unit = 'days
origin    = date("2020-02-24")

parameters {
  beta  : rate                     # per day: a parameter is always in time_unit
  gamma : rate
  tau   : instant in [date("2020-01-21"), date("2020-04-30")]
                                   # renders as a date in fit summary
}
```

```camdl
# (b) Unanchored: monthly axis (the dacca SIRS shape)
time_unit = 'months
# no origin — t = 0 has no calendar meaning

parameters {
  beta  : rate                     # per month
  gamma : rate
}

let latent = 1 'months              # affine 30.44 days as a length
```

```camdl
# (c) Calendar stepping (anchored mode only)
let mid_year       = add_calendar_months(origin, 6)
let school_quarter = date_range(origin, date("2025-01-01"), calendar_months = 3)
                                   # 20 quarterly breakpoints, calendar-aligned,
                                   # and a W328: 2025-01-01 is not on the cadence

simulate { from = origin to = add_calendar_years(origin, 5) }
```

`add_calendar_months` / `add_calendar_years` step a date by calendar
months/years; month-end clamping is canonical
(`date("2021-01-31") + 1 month = date("2021-02-28")`). In a date position a
single step can be written with the unit literal instead, by the one-step
calendar rule: `simulate { to = 2 'years }` is `add_calendar_years(origin, 2)`,
and `at [date("2020-03-01") - 1 'months]` is 2020-02-01. Composed steps
(`origin + 6 'months + 6 'months`), a step mixed with days, a fractional month
and `date(...) + N 'months` inside a `let` or another expression are a hard
error (**E321**), whose hint names the explicit form — the language forbids the
silent affine drift they would produce.

In an anchored model, write absolute-time positions as `date(...)` rather than
as bare numbers — not only `simulate { from / to }` but the `at = [...]`
schedule of any `interventions {}` or `events {}` entry. Each `date(...)`
resolves to its internal offset through `origin`, so the model reads in calendar
terms instead of opaque day counts:

```camdl
# `from = 730` says "730 days after origin"; the reader has to do the arithmetic.
simulate { from = date("1952-01-01")  to = date("1963-09-08") }

events {
  importation : add(I, 1) at [date("1952-03-15"), date("1955-09-01")]
}
```

A bare number in one of these positions under `origin = date(...)` is read as
internal-time units from origin and warns — **W324** in `simulate.from/to`,
**W325** in an `at`-schedule — pointing you to the `date(...)` form (or an
explicit `<n> 'days` if the offset really is intentional). This mirrors the data
loader's **W326** nudge on numeric `--data` time columns, so the calendar-vs-raw
choice is surfaced the same way on both the model and the data side.

---

## Calendar-based forcing with range syntax

Specify school terms, work weeks, or campaign windows as day ranges instead of
raw arrays. The compiler generates the values.

```camdl
forcing {
  # UK school calendar (He et al. 2010)
  school : periodic 'ratio {
    period = 365.25 'days
    step   = 1 'days
    on     = [7:100, 115:199, 252:300, 308:356]
  }
}
```

Four ranges, one line. The compiler produces 365 bins with exactly 277 school
days (fraction = 0.7589). Range endpoints are model time (days here), not bin
indices. With `step = 7 'days` each range must start on a bin edge (0, 7, 14, …)
and end on the last day of a bin (6, 13, 20, …); a range that does not is an
error (E406) whose hint names the bins that hold it.

Use `school(t)` in rate expressions — the `(t)` makes the time dependency
explicit. Bare `school` also works.

---

## Stochastic process control

Rate wrappers control how event counts are drawn per transition. The default is
Poisson (demographic stochasticity). Two alternatives for specific modeling
needs:

```camdl
transitions {
  # Standard: count ~ Poisson(rate × dt)
  recovery : I --> R  @ gamma * I

  # Extra-demographic noise: count ~ NegBinomial (He et al. 2010)
  # Gamma noise on the rate — variance scales quadratically with mean
  infection : S --> E  @ overdispersed(beta * S * I / N, sigma_se)

  # Deterministic flow with fractional carry (no stochasticity, dt-invariant)
  # For demographic flows where Poisson noise is unphysical
  birth : --> S  @ deterministic((1.0 - cohort) * daily_births)
}
```

Models with `overdispersed()` transitions produce a hard error on
`--backend gillespie` — the capabilities system catches incompatible backend
choices before simulation starts.

**Shared environmental noise across transitions.** By default,
`overdispersed(rate, sigma_se)` draws an independent Gamma multiplier per
transition. When multiple strata (such as birth cohorts in the same contact
group, or vaccinated and unvaccinated susceptibles) should experience the same
environmental transmission shock, declare a driver in a `noise {}` block and
pass it with `noise =`:

```
noise {
  transmission[g in group] : gamma_white_noise(intensity = sigma_env[g])
}

transitions {
  infection[c in cohort, g in group] : S[c] --> E[c]
    @ overdispersed(lambda[c] * S[c], noise = transmission[g])
    where in_group[c, g] == 1
}
```

Every transition naming the same driver shares its per-step Gamma realization,
preserving aggregate environmental variance and cross-cohort covariance under
population subdivision. See the language spec §9.8.1 for details.

---

## Uncertain initial conditions

An `init { }` entry may be **drawn** rather than computed. `=` says "this
compartment starts at this value"; `~` says "this compartment starts at a draw
from this distribution" — the same reading `~` has for a parameter prior and for
an observation likelihood.

```camdl
init {
  I ~ poisson(rate = I0)   # the number introduced is a draw around I0
  S = N0 - I               # reads the DRAWN I, so S + I = N0 on every run
}
```

Entries are evaluated in dependency order, so `S` reads what `I` was drawn as.
The population budget holds on every draw with no `balance { }` block.

An integer compartment may be drawn from `poisson(rate = ..)`,
`binomial(n = .., p = ..)` or `neg_binomial(mean = .., r = ..)`; a `: real`
compartment from `normal(mean = .., sd = ..)`. Reach for `neg_binomial` when
introductions are clustered rather than independent — the dispersion `r`
controls how much more variable the count is than a Poisson of the same mean.

Under `pgas` a drawn initial condition becomes part of the fit target:
`log p(x0 | theta)` is added to the complete-data likelihood and reported per
sweep in the `initial_state_ll` trace column, so the law's parameters are
estimated from the data. Under `if2` each particle draws its own initial state.
`pfilter` and `pmmh` refuse such a model — their bootstrap filter gives every
particle the same initial state, which would condition the whole swarm on one
realization.

---

## Math functions and time

`t` is the current simulation time, available anywhere in expressions. Standard
math functions work as expected:

```camdl
let day_of_year = mod(t, 365.25)
let pop_decay = N0 * exp(-mu * t)
let threshold = if I > floor(sqrt(N)) then 1.0 else 0.0
```

Available: `exp`, `log`, `sqrt`, `abs`, `floor`, `ceil`, `mod`.

---

## Named indexing

When a compartment has multiple dimensions, use named indices to avoid
positional ambiguity:

```camdl
dimensions {
  age   = [child, adult]
  patch = [north, south, east]
}

# Positional: first index = age, second = patch
S[child, north]

# Named: order doesn't matter, intent is clear
S[patch = north, age = child]

# To marginalize a dimension, sum over it explicitly — there is no
# implicit summation. A partial index (some dimensions given, others
# omitted) is an error (E287); spell the sum out:
sum(p in patch, S[age = child, patch = p])
#   = S[child, north] + S[child, south] + S[child, east]
```

---

## Data-driven dimensions

Dimension levels can come from data files. No manual enumeration of 774 district
names:

```camdl
dimensions {
  patch = read("data/population.tsv", column = "district")
}

tables {
  pop[district: patch]        : count           = read("data/population.tsv")
  adj[src: patch, dst: patch] : positive 'ratio = read("data/adjacency.tsv", default = 0.0)
}
```

The compiler checks every row of a table's file against the dimension's levels,
and an unknown one is an error that names the row and lists the valid levels.

Patches have no order, but age groups do: people leave one and enter the next.
The rows of a file say nothing about order, so `order_by` names a numeric column
that does, here the age at which each group starts:

```camdl-doctest-preamble ordered-ages
compartments { S, I }
stratify(by = age_group)
```

<!-- camdl-doctest-data: data/age_groups.tsv
age_group	youngest	years
adult	18	62
infant	0	1
child	5	13
toddler	1	4
-->

```
age_group  youngest  years
adult      18        62
infant     0         1
child      5         13
toddler    1         4
```

```camdl preamble=ordered-ages
dimensions {
  age_group = read("data/age_groups.tsv", column = "age_group", order_by = "youngest")
}

tables {
  years[age_group] : duration 'years = read("data/age_groups.tsv")
}

transitions {
  # infant to toddler, toddler to child, child to adult
  growing_up[(a, older) in consecutive(age_group)] : S[a] --> S[older]
    @ S[a] / years[a]
}
```

Without `order_by` the `consecutive` line is refused (E399), because the
compiler would otherwise age adults into infants, the next row of the file. The
whole model is
[`sir_ordered_ages.camdl`](https://github.com/vsbuffalo/camdl/blob/main/ocaml/golden/sir_ordered_ages.camdl).

---

## Iteration primitives

Three composable patterns cover all structured transitions:

```camdl
# For each value in a dimension
infection[a in age] : S[a] --> I[a]  @ beta * S[a] * I[a] / N[a]

# For consecutive pairs (aging, Erlang sub-stages)
aging[(a, a_next) in consecutive(age)] : S[a] --> S[a_next]
  @ (1 / age_dur[a]) * S[a]

# For every integer compartment (death, migration)
death[c in compartments, a in age] : c[a] -->  @ mu * c[a]
```

Combine with `where` guards for compile-time filtering:

```camdl
migration[c in compartments, src in patch, dst in patch]
  : c[src] --> c[dst]
  @ theta * pop[dst] / (distance[src, dst] ^ 2) * c[src]
  where src != dst
```

The compiler expands the Cartesian product and filters at compile time. 774² =
599,076 candidate transitions, minus 774 self-loops, in one declaration.

---

## Parameters shared by a group of levels

Many strata often share a few parameters. Suppose vaccination reaches people
through routine clinics or through outreach, and the coverage depends on which,
not on the region and age group themselves. A table of kind `level(tier)` states
the tier of each stratum, and the model has one parameter per tier:

```camdl-doctest-preamble tiers
compartments { S, V }
stratify(by = region)
stratify(by = age)
```

```camdl preamble=tiers
dimensions {
  region = [north, south]
  age    = [child, adult, elder]
  tier   = [routine, outreach, none]
}

parameters {
  coverage[tier] : rate in [0.0, 1.0]
}

tables {
  tier_of[r: region, a: age] : level(tier) = [[routine, outreach, none],
                                              [outreach, none, routine]]
}

transitions {
  vaccination[r in region, a in age] : S[r, a] --> V[r, a]
    @ coverage[tier_of[r, a]] * S[r, a]
    where tier_of[r, a] != none
}
```

The lookup `tier_of[r, a]` is evaluated when the model is compiled, so the rate
for adults in the north reads `coverage_outreach` directly. The whole model is
[`sir_vaccine_tiers.camdl`](https://github.com/vsbuffalo/camdl/blob/main/ocaml/golden/sir_vaccine_tiers.camdl).

A lookup selects whatever has one member per group: a parameter, a table's row,
or a shared noise driver. In a `where` guard it picks the levels of one group,
such as the cohorts that mix in the same setting. The next section uses both.

---

## Cohorts that move up together

School cohorts do not age at a constant rate. Every child moves up on the same
day, which changes the mixture of immune and susceptible children in each class
at once. `advance(cohort)` is that move: every compartment stratified by
`cohort` moves up one level, and the people already in the oldest cohort stay
there.

```camdl-doctest-preamble termly
compartments { S, I, R }
dimensions {
  cohort  = [k00..k03]
  setting = [home, school]
}
stratify(by = cohort)
parameters {
  beta[setting] : rate in [0.0, 2.0]
  gamma         : rate in [0.01, 1.0]
  sigma_env     : positive dim T in [0.0, 1.0]
}
let N = S + I + R
```

```camdl preamble=termly
tables {
  mixing[cohort] : level(setting) = [home, home, school, school]
}

noise {
  env[g in setting] : gamma_white_noise(intensity = sigma_env)
}

transitions {
  infection[a in cohort] : S[a] --> I[a]
    @ overdispersed(
        beta[mixing[a]] * S[a]
          * sum(b in cohort where mixing[b] == mixing[a], I[b]) / N,
        noise = env[mixing[a]])
  recovery[a in cohort] : I[a] --> R[a] @ gamma * I[a]
}

events {
  promote : advance(cohort) { every = 365 'days  from = 250 'days  to = 1400 'days }
}
```

The guard `mixing[b] == mixing[a]` sums over the cohorts that share a setting
with `a`, and `env[mixing[a]]` gives those cohorts one draw of environmental
noise. When the children of `k01` move to `k02`, their transmission rate and
noise become those of the school. A compartment added later, such as a
vaccinated class, moves up too. `camdlc inspect` lists what an `advance` moves:

```
advancement     promote: advance(cohort) -> 9 generated transfers
                enrolled: [S, I, R]
```

The whole model, with an observation of the preschool cohorts, is
[`sir_termly_cohorts.camdl`](https://github.com/vsbuffalo/camdl/blob/main/ocaml/golden/sir_termly_cohorts.camdl).
The rules for other events on the day of promotion are in the language spec,
§13.5.

---

## Scenarios as counterfactual patches

Interventions are off by default. Scenarios select which fire:

```camdl
scenarios {
  baseline {
    label = "no SIA"
  }
  with_sia {
    enable = [sia]
    set = { vacc_eff = 0.95 }
  }
  high_transmission {
    scale = { beta = 1.5 }
  }
  combined {
    compose = [with_sia, high_transmission]
  }
}
```

CRN coupling: same seed with different scenarios produces correlated
trajectories. Pre-intervention trajectories are byte-identical.

---

## Reactive interventions (state-triggered policy)

A fixed `at [...]` schedule says _when_ a campaign happens. A **reactive
intervention** says _what triggers it_ — the campaign fires as a function of
what surveillance has detected, which is how real outbreak response works ("run
an SIA after AFP detections cross a threshold") and the only way native EVSI —
the value of expanded surveillance — is meaningful, since under a fixed schedule
extra surveillance changes nothing.

```camdl
reactive_interventions {
  mop_up : when sum_observed(weekly_afp, window = 28 'days) >= afp_threshold {
    after    = 21 'days       # respond 3 weeks after the trigger
    action   = transfer(fraction = sia_coverage, from = S, to = V)
    once     = false
    cooldown = 180 'days      # don't re-fire for 6 months
  }
}
```

The `when` predicate reads **observed data**, not latent truth:
`observed(stream)` is the latest reported value and
`sum_observed(stream, window = D)` the trailing sum — the distinction matters
because a health ministry acts on reported cases, not on the model's hidden
infection count. The reported value is the _realized_ random draw from the
observation model (e.g. a Poisson report count), the same number a `--obs` file
would contain — not its expectation — so the trigger behaves exactly as
surveillance would. Like `interventions {}`, a reactive policy is
scenario-toggleable, so a `with_response` scenario `enable`s it and a `baseline`
omits it.

Forward simulation on the **chain-binomial** backend executes the agenda: the
policy fires when its trigger crosses, `after` the lag elapses, honouring
`once`/`cooldown`. Every firing is recorded in the run's `reactive_log.tsv`
artifact (`trigger_time`, `policy`, `trigger_value`, `threshold`, `fire_time`,
`action`); `camdl cat <id> reactive_log` reads it, and `--reactive-log PATH`
mirrors it. Inference (IF2/PGAS/PMMH) and the Gillespie/ODE forward backends do
not yet run reactive policies — an active reactive policy there stops with a
clear capability error rather than silently ignoring the policy. See the spec
(`camdl docs language`, §13.9) for the full surface.

---

## Derived compartments

Epidemic models often separate a conceptual compartment from the independent
state variables needed to simulate it. In a measles SEIR model driven by an
external population series `pop(t)`, the recovered class `R` is biologically
meaningful — people recover into `R`, vaccination campaigns move susceptible
children into `R`, and readers expect to see an SEIR diagram and an `R` column
in `traj.tsv` — yet `R` is determined algebraically as `pop(t) - S - E - I`.
Without derived compartments, you had to choose between dropping `R` to a bare
exit (`I -->`, making recovery look like death and turning the rendered diagram
into SEI) or storing `R` as a fourth state variable with a chain-binomial-only
`balance {}` block.

A **derived compartment** declares `R` right inside `compartments {}` with its
defining formula:

```camdl-doctest-preamble derived-features
parameters {
  beta : rate
  D_E  : duration
  D_I  : duration
  mu   : rate
  cov  : probability
}
forcing {
  pop : interpolated 'count {
    times  = [0 'days, 365 'days]
    values = [100000.0, 102000.0]
  }
}
init { S = 98000  E = 1000  I = 1000 }
simulate { from = 0 'days  to = 365 'days  dt = 1 'days }
```

```camdl preamble=derived-features
compartments {
  S, E, I,
  #' Recovered and immune (population residual).
  R : derived = pop(t) - S - E - I
}

transitions {
  infection   : S --> E @ beta * S * I / pop(t)
  progression : E --> I @ E / D_E
  recovery    : I --> R @ I / D_I
  death[c in compartments] : c --> @ mu * c
}

interventions {
  sia : transfer(fraction = cov, from = S, to = R) at [180 'days]
}
```

**Zero extra simulator state, across every backend.** The compiler lowers `R`
out of the integrated state vector: `S`, `E`, and `I` are the only simulated
compartments, so ODE dimensionality and particle-filter memory do not grow, and
the model runs on ODE, chain-binomial, and Gillespie alike. `c in compartments`
and bare `stratify(by = dim)` iterate only over simulated compartments, so
`death[c in compartments]` applies to `S`, `E`, and `I` without touching `R`. An
output-only derived compartment is never evaluated inside the stepping hot loop.

**Stoichiometric verification of destinations.** Because `R` is not stored
separately, camdl refuses to let a transition or transfer claim a flow into `R`
that contradicts its formula. Before stripping `R` from the compiled
stoichiometry, the compiler checks statically that `R`'s defining expression is
affine in the simulated compartments ($R = b(t, \theta) + a^\top x$) and that
the net change to the simulated state moves `R` by the exact declared
multiplicity ($a^\top \nu_j = m_R$):

- `I --> R` decreases `I` by 1, increasing `pop(t) - S - E - I` by `+1` —
  accepted.
- `transfer(fraction = cov, from = S, to = R)` removes individuals from `S`,
  increasing `R` by the same count — accepted.
- `I --> E + R` leaves `S + E + I` unchanged (`ΔR = 0 ≠ 1`) — refused with
  **E427**.
- `--> R` leaves `S + E + I` unchanged (`ΔR = 0 ≠ 1`) — refused with **E427**.

That guarantee applies to `camdl render` too: an invalid derived destination is
refused rather than drawn as a verified arrow.

**First-class in outputs, diagrams, and expressions.** You can read `R` in
transition rates, `let` bindings, `projected = R` observations (with full ODE
and PGAS autodiff for both direct parameter dependence and indirect state
sensitivity), and `quantities {}`. `camdl render --format graph` includes `R`
with `"kind": "derived"` (dashed border) and preserves the `I --> R` edge;
`camdl render --format document` prints the algebraic relation
`R(t) = pop(t) - S(t) - E(t) - I(t)` rather than a differential equation
`dR/dt`; `camdl inspect --compartments` reports simulated and derived
compartments separately. `camdl simulate` emits `R` directly as a column in
`traj.tsv` and accepts it in `--columns R,S,I`, while particle state exports
(`--save-final-state`) and restarts (`--init-state`) carry only the simulated
state.

**Scientific meaning and diagnostics.** An algebraic residual
`R(t) = pop(t) - S(t) - E(t) - I(t)` is not the same quantity as an
independently integrated recovered compartment `dR/dt = I / D_I - mu * R` when
`pop(t)` is supplied externally: exogenous population changes or pulsed births
move `R(t)` implicitly to maintain the sum. Derived compartments evaluate as
real numbers (`f64`) at output times — never rounded to integers and never
clamped at zero. If `R` becomes negative or non-finite (`NaN`/`±inf`) at any
recorded output time (for instance because `S + E + I` outgrew `pop(t)`), the
run finishes and prints a sampled warning naming the compartment, first time,
count of negative or non-finite samples, and minimum finite value.

| Construct                                 | Occupies state?             | Transition endpoint?     | In `traj.tsv` & diagrams?    | Backends            |
| ----------------------------------------- | --------------------------- | ------------------------ | ---------------------------- | ------------------- |
| Ordinary compartment (`S`)                | Yes                         | Source & destination     | Yes                          | All                 |
| Derived compartment (`R : derived = ...`) | No                          | Checked destination only | Yes (dashed in diagrams)     | All                 |
| `let` binding                             | No                          | No                       | No                           | All                 |
| `balance { R = ... }`                     | Yes (overwritten each step) | Source & destination     | Yes                          | Chain-binomial only |
| `quantities { ... }`                      | No                          | No                       | Separate `quantities/` files | All                 |

See the language specification (`camdl docs language`, §3.1) for the full rules,
prohibited sites (**E426**), and stoichiometric check (**E427**).

---

## Reporting derived quantities

A `quantities {}` block reports summaries of a run without pretending they are
data — the non-scored twin of an observation. You no longer have to smuggle a
peak or an attack rate through a fake scored stream.

```
quantities {
  prevalence      = I / N                       # a series (one value per output time)
  attack_rate     = final((N0 - S) / N0)        # a scalar
  peak_prevalence = max(I / N)
  time_to_peak    = time_of_max(I)              # a time — rendered as a date in an anchored model
  takeoff         = first_above(I_total, i_thr) # the first time I_total exceeds i_thr
  fadeout         = last_above(I_total, 0)      # the last time I_total is above 0
  outbreak_dur    = fadeout - takeoff           # arithmetic over reduced scalars
}
```

A state quantity with no reduction is a **series** — one value per output time.
This is how you emit a _derived channel_ the model computes but doesn't carry as
a compartment: force of infection `λ(t)`, effective reproduction number,
cumulative incidence, EIR, prevalence `I / N`. Declaring it here — rather than
reconstructing it in a downstream script from `traj.tsv` — keeps it in step with
the model's own arithmetic and bands it over the posterior in `camdl predict`. A
reduction (`final`, `max`, `mean`, `time_of_max`, `first_above`, `integral`,
`count_above`, …) instead collapses the series to a **scalar**. A reduction can
also fold a **simulated observation** —
`peak_reported = max(observations.cases)` reduces the same `y_sim` the run drew
for the declared `cases` stream (never a fresh draw); an observation source must
be reduced (a bare `observations.cases` series is rejected). They run wherever a
simulation does — over prior-predictive draws (`simulate --draws`), over a
fitted posterior (`camdl predict`), banded into `quantities/<name>.tsv` with a
`quantities.json` manifest. A timing question that never resolves (an outbreak
that never takes off in a given draw) is reported as **right-censored**, not as
a fabricated time. Because they are derived reports, adding or changing a
`quantities {}` block never re-keys a model's `run_id`. The same holds for `#'`
documentation: it lands in the IR envelope's `docs` dictionary, outside the
`model` object identity is computed from, so correcting a citation costs you no
fits. That includes the file-header `#'` block that documents the whole model —
which is why a model's description belongs there rather than in
`description = "…"`, a string inside the model that re-keys every fit when it
changes.

---

## Inspect without simulating

`camdl eval` evaluates a model's time-dependent terms on a grid without running
a simulation. Useful for verifying forcing curves, covariates and derived terms
such as a seasonal transmission factor:

```bash
camdl eval model.camdl --params p.toml --expr "school,seas" --from 0 --to 365 --every 1
```

`eval` resolves forcings, parameters, `let` bindings (such as a seasonal `seas`
term) and series quantities, as long as they read no compartment. Output is TSV:
pipe it to a file, load it in polars or R, plot it. If a name reads compartment
state, the error message directs you to `camdl simulate <model> -o traj.tsv`
(compartment and `flow_*` columns per step) or to `quantities { }`.

---

## Particle filter diagnostics

`camdl pfilter --trace` shows one-step-ahead predictions alongside the data, not
just a log-likelihood number:

```
time  ll_increment  ESS    obs_mean  obs_q05  obs_q50  obs_q95  state_mean  state_q05  state_q50  state_q95  observed
7     -7.84         17.4   42.3      5        31       112      84.1        11         63         220        82
14    -5.37         217.7  51.2      12       45       98       103.4       25         91         197        98
```

See exactly where the model predicts well (data inside the 90% interval) and
where it fails.

---

## Fitting on the ODE backend

The ODE backend is a fitting backend, not only a forward simulator. Integrating
the mean-field skeleton gives one trajectory per parameter point, so the
deterministic likelihood `p(y | θ, ODE skeleton)` evaluates directly — no
particle filter. `camdl fit` samples the posterior on it with **`mh`**,
gradient-free adaptive Metropolis-Hastings, which runs on any ODE model the
backend can integrate, and finds its maximum with the NLopt optimisers:
`nl-sbplx` and `nl-bobyqa` without a gradient, and **`nl-lbfgs`** with one.

```toml
[method]
algorithm = "mh" # or "nl-lbfgs" for the gradient-based MLE
backend = "ode"
chains = 4
iterations = 5000
burn_in = 1000
```

`nl-lbfgs` takes its gradient from **symbolic forward sensitivities**: the
compiler differentiates the rate and observation expressions source-to-source
and carries `∂x/∂θ` through fixed-step `rk4`, so the gradient is exact — no
finite differences. Scheduled `interventions {}` / `events {}` effects are
carried through: the step is split at each effect instant and the sensitivity
jumps with the state, `S⁺ = ∂Φ/∂x·S⁻ + ∂Φ/∂θ`, with the compiler emitting each
amount's `∂amount/∂θ` — so a yearly ageing transfer, a campaign with an
estimated coverage or an importation of an estimated size all fit under
`nl-lbfgs`. It needs a **differentiable model**: the capability check refuses —
naming the reason — an undifferentiable rate/observation gradient, an adaptive
`rk45` integrator, an effect the sensitivity cannot cross (a reactive
intervention, a fire time that reads an estimated parameter, a
`transfer(count = …)`, an amount that reads compartment state), or an initial
condition its ∂init/∂θ seed cannot express; fit those with `nl-sbplx` instead.
The ODE backend targets a different statistical object than the stochastic
backends — `p(y | θ, ODE skeleton)` rather than `p(y | θ)` — so see
`camdl docs inference` (the ODE-backend fitting section) for when to pick which.
`mh` and `nl-lbfgs` are `[beta]`.

---

## Compiler diagnostics

The compiler catches errors at compile time with domain-specific messages:

```
error[E100]: parameter name 't' is reserved for simulation time
  = hint: choose a different name

error[E332]: 'sex' is not a dimension of table 'C_age'
  = hint: its dimensions are: a, b

error[E406]: periodic time function 'school': `on` range 7:100 does not line up with the forcing's bins, so it would switch on part of a bin
  = hint: bins are 7 days wide, so ranges start at 0, 7, 14, … and end at 6, 13, 20, …; the bins that hold this range are 7:104
```

Dimension mismatches, missing indices, wrong function arities, reserved name
collisions, and unit errors are all caught before simulation starts.

---

## Content-addressable output

Every simulation run is stored in a directory determined by its inputs:

```
runs/{sim_hash}/{scenario}-{scen_hash}/seed_{N}/
```

Same inputs → same hash → cached. Different inputs → different directory. Add
more seeds without re-running existing ones. Change one scenario without
invalidating others.

---

## Multiple simulation backends

One model, three backends. Choose the right tradeoff:

| Backend          | When to use                                       |
| ---------------- | ------------------------------------------------- |
| `gillespie`      | Small populations, extinction matters             |
| `chain_binomial` | Euler-multinomial (matches pomp's reulermultinom) |
| `ode`            | Deterministic parameter sweeps                    |

```bash
camdl simulate model.camdl --params p.toml --backend chain-binomial --dt 0.5 --seed 42
```

The chain-binomial uses true multinomial competing-risk draws with deferred
state updates — the exact Euler-multinomial algorithm used in the pomp
ecosystem.

---

## Why camdl: a side-by-side comparison

The He et al. (2010) London measles model — the same model, in pomp and camdl.

### School-term forcing

**pomp** — 20 lines of C inside a string:

```c
// Inside Csnippet("...")
seas = 1.0 - amplitude;
if ((t-floor(t)) >= 7.0/365.0 && (t-floor(t)) <= 100.0/365.0)
  seas = 1.0 + amplitude * 0.2411/0.7589;
else if ((t-floor(t)) >= 115.0/365.0 && (t-floor(t)) <= 199.0/365.0)
  seas = 1.0 + amplitude * 0.2411/0.7589;
else if ((t-floor(t)) >= 252.0/365.0 && (t-floor(t)) <= 300.0/365.0)
  seas = 1.0 + amplitude * 0.2411/0.7589;
else if ((t-floor(t)) >= 308.0/365.0 && (t-floor(t)) <= 356.0/365.0)
  seas = 1.0 + amplitude * 0.2411/0.7589;
```

**camdl** — 4 ranges:

```camdl
forcing {
  school : periodic 'ratio {
    period = 365.25 'days
    step   = 1 'days
    on     = [7:100, 115:199, 252:300, 308:356]
  }
}
let seas = 1.0 - amplitude + amplitude * (1.0 + 0.2411 / 0.7589) * school(t)
```

### Transmission with overdispersion

**pomp** — manual Gamma draw and rate arithmetic:

```c
dw = rgammawn(sigmaSE, dt);
beta = R0 * (gamma+mu) * seas;
foi = beta * pow(I+iota, alpha) / pop * dw/dt;
rate[0] = foi;
rate[1] = mu;
reulermultinom(2, S, &rate[0], dt, &trans[0]);
S += nearbyint(pop*br*dt) - trans[0] - trans[1];
```

**camdl** — the transition reads as math:

```camdl
infection : S --> E  @ overdispersed(beta * seas * S * ((I + iota) ^ alpha) / pop(t), sigma_se)
```

The `overdispersed()` wrapper handles the Gamma-Poisson compound internally. The
compiler expands the stoichiometry. The runtime handles competing risks. No
manual index arithmetic.

### Observation model

**pomp** — 8 lines of C:

```c
double m = rho*C;
double v = m*(1.0-rho+psi*psi*m);
double tol = 1e-18;
if (cases > 0.0)
  lik = pnorm(cases+0.5,m,sqrt(v),1,0) - pnorm(cases-0.5,m,sqrt(v),1,0) + tol;
else
  lik = pnorm(0.5,m,sqrt(v),1,0) + tol;
if (give_log) lik = log(lik);
```

**camdl** — one block:

```camdl
observations {
  weekly_cases {
    columns       { time : time, weekly_cases : count }
    covers        = closing_at(time, 7 'days)
    projected     = incidence(recovery)
    emit_schedule = every 7 'days
    weekly_cases  ~ neg_binomial(mean = rho * projected, r = k)
  }
}
```

A proportion reported over a window — of the week's classified deaths, how many
were in the community — is a ratio of two flows accumulated over the same
window, and is written as one:

```camdl
comm_frac {
  columns     { time : time, comm_deaths : count, n_deaths : count }
  covers      = ending_on(time, 7 'days)
  projected   = incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))
  comm_deaths ~ binomial(n = n_deaths, p = projected)
}
```

The denominator the file supplies (`n_deaths`) is conditioned on; the model's
own denominator enters through `projected`. A ratio of the two transitions'
rates is the hazard share at one instant, not the week's fraction, and the
compiler refuses it (E352) unless it is spelled
`prevalence(of = mu_c * I, among = mu_c * I + mu_f * H)`.

Observation-model parameters (`rho`, `k` here, and parameters inside a derived
projection such as `qgam * prevalence`) are estimated by gradient-based NUTS on
the same footing as transition-rate and overdispersion parameters: the compiler
differentiates the rate, likelihood, and σ² terms analytically, so there is no
finite-difference approximation and no silent zero. The set of differentiable
positions is derived from the types rather than maintained by hand, so a newly
added argument is covered by construction — it cannot be silently missed.

Where a parameter reaches the model through something with a live value but no
emitted gradient — a periodic step-value coefficient, a forcing's time-shift
(`lag`), an inline-table value chosen by a non-constant index, or a coefficient
reached _only_ through an initial condition (camdl computes no gradient for
initial-condition expressions) — NUTS is refused with a message naming the
parameter and the reason, rather than proceeding on a zero, silently biased
gradient; a binomial denominator `n`, which must be θ-independent, is refused
the same way. A genuinely structural coefficient — a spline, interpolation, or
piecewise knot fixed at construction — is a compile-time error instead, since it
cannot be estimated by any method. Gradient-free methods (IF2, particle-filter
PMMH) estimate the live-but-undifferentiated cases unchanged; only NUTS needs
the gradient.

### Parameter transforms

**pomp** — separate declaration, manual enumeration:

```r
partrans = parameter_trans(
  log = c("R0","sigma","gamma","alpha","iota","sigmaSE","psi"),
  logit = c("rho","cohort","amplitude"),
  barycentric = c("S_0","E_0","I_0","R_0")
)
```

**camdl** — derived from parameter types:

```camdl
parameters {
  R0        : positive       # → log transform
  sigma     : rate           # → log transform
  rho       : probability    # → logit transform
  amplitude : probability    # → logit transform
}
```

No separate declaration. The type system implies the transform. If you declare a
parameter as `probability`, the inference engine knows it lives on [0,1] and
uses logit. You can't accidentally forget to list a parameter in the transform
declaration.

### The model as a whole

pomp stitches together C code strings, R function calls, covariate tables,
parameter name vectors, and state variable lists. The model structure
(compartments, transitions, stoichiometry) is implicit in the C snippets — you
have to read the code to know that `trans[0]` is infection and `rate[2]` is
sigma.

camdl is one file where every piece has a name: compartments are declared,
transitions read as "from → to at rate," tables have typed dimensions, and the
compiler validates everything at compile time. A dimension mismatch, a missing
index, or a unit confusion produces a clear error before simulation starts — not
a segfault in dynamically compiled C code at runtime.
