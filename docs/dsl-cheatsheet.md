# camdl DSL cheatsheet

Orientation doc — what the DSL supports, in one place, with pointers to the
normative sources. **Not the spec.** When this disagrees with
[`docs/camdl-language-spec.md`](camdl-language-spec.md), the spec wins.

This file exists because the DSL surface is large enough that an agent or new
contributor working from memory or from a single proposal often misses features
the language already provides, then reinvents them poorly. Read this first when
proposing DSL changes.

> **Status conventions.** This cheatsheet reflects the language as of typed-time
> Phases 1 and 2 (the
> [`2026-05-22-typed-time-and-dsl-ergonomics.md`](dev/proposals/archive/post-alpha/2026-05-22-typed-time-and-dsl-ergonomics.md)
> proposal): the Exact/Calendar split, `add_calendar_months/_years`,
> `date_range`, the constant-day axis rule, and the anchored-mode diagnostics
> (E320–E323, E327–E329, W324–W328) have all shipped.

## Time and units

**Time unit declaration** sets the model's internal axis:

```camdl
time_unit = 'days        # also: 'weeks, 'months, 'years
```

All durations and rates normalise to this unit at compile time. The runtime only
sees `f64` values in this unit — `time_unit` itself isn't read in the dynamics
path (only at I/O boundaries for date conversion).

**Numeric literals carry units** — prefix-apostrophe syntax:

```camdl
5 'days       # duration, dimension [T]
14 'days
2 'weeks
0.5 'years
0.1 'per_day  # rate, dimension [T⁻¹]
0.02 'per_year
1.0 'ratio    # dimensionless multiplier (sinusoidal forcings, etc.)
100 'count    # raw population count
```

Available unit literals (defined in `ocaml/lib/compiler/lexer.mll`):

| Class      | Literals                                           | Dimension |
| ---------- | -------------------------------------------------- | --------- |
| Duration   | `'days`, `'weeks`, `'months`, `'years`             | `[T]`     |
| Rate       | `'per_day`, `'per_week`, `'per_month`, `'per_year` | `[T⁻¹]`   |
| Count      | `'count`                                           | `[P]`     |
| Multiplier | `'ratio`                                           | `[1]`     |

**Conversion table** (`days_per_unit` in `rust/crates/ir/src/caltime.rs` and the
mirror in `expander.ml`, proleptic-Gregorian throughout):

```
1 'day   = 1                 day
1 'week  = 7                 days
1 'month = 365.2425 / 12     days  ≈ 30.4369
1 'year  = 365.2425          days
```

**Mixed-unit arithmetic** works through the dimensional checker:

```camdl
5 'days + 3 'days        # = 8 'days
1 / (14 'days)           # = rate (1/time)
0.1 'per_day * 5 'days   # = 0.5 (dimensionless)
5 'days + 0.1 'per_day   # ERROR E302: cannot add time and rate
```

## Dimensional information — three tiers

For full background see `docs/camdl-language-spec.md` §2.3.

| Tier                  | Syntax                                                                    | Carries                        | Use when                                        |
| --------------------- | ------------------------------------------------------------------------- | ------------------------------ | ----------------------------------------------- |
| 1. Kind keyword       | `rate`, `probability`, `count`, `positive`, `real`, `instant`, `duration` | dimension (inferred from kind) | parameter declarations — the 99% case           |
| 2. Bracket annotation | `[T]`, `[T^-1]`, `[P]`, `[P/T]`, `[1]`                                    | dimension only                 | kind is under-determined (`real`/`positive`)    |
| 3. Unit literal       | `'days`, `'per_day`, `'count`, `'ratio`, …                                | dimension _and_ scale          | concrete numeric values with a real-world scale |

Tiers are complementary, not redundant — tier 3 carries _scale_, the others
don't. A parameter from a prior or a `--fixed-file` / `--params` TOML lives at
tier 1 or 2 (scale is implicit in the model's `time_unit`); a literal like
`5 'years` lives at tier 3.

## Parameter kinds

```camdl
parameters {
  beta     : rate                          # [T⁻¹], log transform for inference
  rho      : probability                   # [1] bounded [0,1], logit transform
  R0       : positive in [1.0, 20.0]       # >0, log transform, with bounds
  N0       : count                         # [P], integer ≥ 0
  alpha    : real                          # unconstrained
  tau      : instant in [date("2020-01-01"), date("2020-04-30")]
                                            # [T] absolute time, renders as date
  delta    : duration in [1 'days, 60 'days]
                                            # [T] span, renders as span
}
```

`instant` and `duration` are the time-typed kinds; see
[`docs/dates.md`](dates.md) for full date semantics.

## Dates and calendar arithmetic

**`date("YYYY-MM-DD")`** in DSL constant positions converts to internal time via
`origin`:

```camdl
origin = date("2020-02-24")

simulate {
  from = date("2020-01-21")    # = t − 34 days from origin (in time_unit)
  to   = date("2020-06-27")
}
```

`date(...)` is accepted in **every absolute-time position**, not just
`simulate.from/to`: the `at = [...]` schedule of an `interventions {}` or
`events {}` entry takes dates too, each resolving to its internal offset via
`origin`. Prefer it to a bare number anywhere the time is a calendar instant — a
bare numeric there under a date `origin` warns **W324** (`simulate`) / **W325**
(`at`-schedules); a `date(...)` is the legible form that silences it.

```camdl
interventions {
  vacc : transfer(from = S, to = V, fraction = 0.1)
         at [date("2020-03-01"), date("2020-06-01")]   # no W325 — dates are explicit
}
```

Without a top-level `origin`, `date(...)` is **E220**.

**Anchored vs unanchored** models — see [`docs/dates.md`](dates.md) for the full
reference:

- **Anchored**: declares `origin`. Internal axis maps to real calendar dates.
  Must use `time_unit = 'days` or `'weeks` (constant-day rule;
  `time_unit = 'months/'years` with `origin` is **E320**).
- **Unanchored**: no `origin`. Internal axis is abstract; bare numbers. Any
  `time_unit` is fine including `'months`/`'years`. SBC, synthetic, textbook SIR
  live here; so do the dacca SIRS models.

**Anchor-only primitives** — these require `origin` to be declared:

| Construct                                     | Anchor-only? | If used unanchored                |
| --------------------------------------------- | ------------ | --------------------------------- |
| `date("YYYY-MM-DD")`                          | yes          | E220                              |
| `origin` (identifier)                         | yes          | E327                              |
| `add_calendar_months(d, n)`                   | yes          | E327                              |
| `add_calendar_years(d, n)`                    | yes          | E327                              |
| `date_range(..., calendar_months/_years = N)` | yes          | E327                              |
| `instant`-kind param (rendering)              | yes          | works as `[T]`; no date rendering |
| `5 'months`, `5 'years` as a length           | **no**       | legal — affine span               |
| `0.087 'per_month`                            | **no**       | legal — affine rate               |
| `time_unit = 'months`/`'years`                | **no**       | legal (E320 only fires anchored)  |

The bottom rows are _calendar-named affine constructs_, not anchor-only — the
dacca SIRS configuration (unanchored, monthly axis, per-month rates, month-span
durations) is all of those, and it remains fully legal.

**Exact vs Calendar duration kinds.** Duration unit literals carry a one-bit
refinement on `[T]`: `'days`/`'weeks` are **Exact**; `'months`/`'years` are
**Calendar**. The refinement propagates by LUB through arithmetic. In anchored
mode, `Instant ± Calendar`-duration is **E321** with a hint at `add_calendar_*`
(calendar-exact) or a `'days` literal (affine offset). An instant moves by a
duration, and `Instant − Instant` is a duration. On a definite instant (built
from `date`, `origin`, `add_calendar_*`, `instant` params and their `let`s),
`Instant + Instant`, a `sum` of instants, `k * Instant`, `Duration − Instant`,
`Instant +` a unitless constant (`5`, `5 * 2`) and a conditional choosing
between an instant and a duration are **E360**. Parameter references with `[T]`
dimension are always Exact — a `'months`-spelled _bound_ on a `duration`-kind
parameter is a length, not a step-from-a-date, and never contaminates uses.

**Date positions follow the one-step calendar rule.** Under an origin, a
position that holds a date (`simulate { from, to }`, a scenario's `to`, `at`
lists, a recurring `from`/`to`, `value_at`'s time, `breakpoints`, a bspline
`window`, interpolated `times`, an `instant` parameter's bounds and the values
given to it in a scenario `set` or a prior's `mu`/`lower`/`upper`, the value
compared with `t` or `t ± d`) reads a bare duration as `origin + D`, and one
whole-number calendar step from a known date there is its calendar date:
`to = 2 'years` is `add_calendar_years(origin, 2)` (2022-01-01 from 2020-01-01).
A fractional month, a step mixed with days, two steps, or a step from `t`, an
`instant` parameter or `last_obs` is **E321**, and the hint names the explicit
form. A calendar cadence (`every = 1 'months`) is **E322**; list the dates with
`date_range(start, end, calendar_months = 1)` in an `at` list. `dt`, `period`,
`lag` and other lengths keep the average month. See "The one-step calendar rule"
in `docs/dates.md`.

**Calendar arithmetic primitives** (anchored mode, DSL constant positions only):

```camdl
add_calendar_months(d, n)    # Instant × Int → Instant
add_calendar_years(d, n)     # Instant × Int → Instant
date_range(start, end, calendar_months = 3)
                              # calendar-aligned breakpoint list
date_range(start, end, every = 7 'days)
                              # affine cadence
```

`d` is any compile-time-constant Instant (`date(...)`, `origin`, or a nested
`add_calendar_*` call). Month-end clamping is canonical and **non-invertible** —
`(d + 1 month) − 1 month ≠ d` in general; a W327 warns on the literal nested
round-trip shape.

## Tables and list schedules

Table declarations mirror indexed parameters:
`NAME[AXIS, ...] : KIND [UNIT]?
([]?) = SOURCE`, or
`NAME : KIND [UNIT]? [] = SOURCE` for an unindexed list:

```camdl
tables {
  pop[patch]                       : count           = read("data/lga_pop.tsv")
  ifr[age]                         : probability     = [0.001, 0.02]
  age_dur[age]                     : duration 'years = [5, 60]
  mobility[src: patch, dst: patch] : rate 'per_day   = external("mobility", default = 0.0)
  summer_start                     : instant[]       = external("calendar", ignore = ["year"])
  campaigns[patch]                 : instant[]       = external("campaigns", default = [])
}
```

- **Axes and labels:** each axis is `dim` or `label: dim` (`from`/`to` allowed).
  Distinct explicit labels are required whenever a dimension repeats (`E381`).
  Lookups accept positional (`mobility[q, p]`) or named
  (`mobility[src = q, dst
  = p]`) indices.
- **Kinds, units, and range checks:** `rate` requires a per-time unit and
  `duration` requires a duration unit (`E380`); `count`, `probability`, and
  `instant` take no unit (`E380`); `positive` and `real` take an optional unit.
  Constant cells and defaults are range-checked (`rate`/`positive`/`count`/
  `duration >= 0`, `probability` in `[0, 1]`, finite; `E382`). ISO dates are
  accepted only on `instant` tables under `origin` (refused on `duration`,
  `E209`). Fixed-size cell brackets (`real[6]`) are reserved (`E129`).
- **One long-format file format:** `read("path")` and `external("NAME")` read
  the same headered TSV/CSV format, matching index columns by axis label and the
  value column by table name (`E383`). Unread columns named after a declared
  dimension not on the table require `ignore = ["col"]` (`E383`). Declare one
  table per line when reading multiple columns from one file (`E128`).
- **List schedules (`at LIST`):** `at` (and `set`'s `at =`) takes an `instant[]`
  list table (`at summer_start`, `at campaigns[p]`), a bare `date_range(...)`,
  or a bracketed list splicing lists (`at [0, summer_start]`). Non-`instant[]`
  lists or using a list as a scalar/dimension are `E385`. Empty schedules are
  legal; two in-window listed occurrences that share a step (discrete) or fall
  within `1e-10` (continuous) are refused at run start and fit pre-flight.

## Dimensions, level tables and cohort advancement

<!-- camdl-doctest-data: data/bands.tsv
band	youngest
b2	5
b1	0
-->

```camdl
compartments { S, I }
dimensions {
  cohort  = [k00..k03, adult]       # k00, k01, k02, k03, adult
  setting = [home, school]
  band    = read("data/bands.tsv", column = "band", order_by = "youngest")
}
stratify(by = cohort)
stratify(by = band, only = [I])

parameters {
  beta[setting] : rate
  aging         : rate
}

tables {
  mixing[cohort] : level(setting) = [home, home, school, school, home]
}

transitions {
  infection[c in cohort] : S[c] --> I[c, b1]
    @ beta[mixing[c]] * S[c]
    where mixing[c] == school and c != k03
  growing[c in cohort, (b, older) in consecutive(band)] : I[c, b] --> I[c, older]
    @ aging * I[c, b]
}

events {
  promote : advance(cohort) at [250 'days, 615 'days]
}
```

- **Ranges:** `[k00..k44]` counts up by one and keeps the zero padding; both
  ends have the same prefix and width (`E428`).
- **Order:** inline lists are ordered as written. `read(...)` gives an ordered
  dimension only with `order_by = "numeric_column"`; `consecutive(D)` and
  `advance(D)` refuse an unordered one (`E399`).
- **Level tables:** `NAME[AXIS, ...] : level(D)` holds level names, inline or
  from `read(...)`, with no unit, `[]`, `default` or `external` (`E430`). Its
  lookups are indices, not numbers (`E431`).
- **Index types:** a variable of one dimension never indexes another, even when
  they share level names (`E398`).
- **Guards:** a level `==`/`!=` a level of the same dimension (`p != q`,
  `mixing[a] == mixing[b]`), or a constant table cell against a number
  (`dist[p, q] < 50`). Join them with `and`/`or`.
- **`advance(D)`:** in `events {}` only. Every integer compartment with `D`
  moves up one level, and the last level keeps its people. No indices, no
  `where`, one dimension, at least two levels (`E429`).

## Periodic forcings — already calendar-friendly

```camdl
forcing {
  school : periodic 'ratio {
    period = 365.25 'days
    step   = 1 'days
    on     = [7:100, 115:199, 252:300, 308:356]
  }

  reporting_dow : periodic 'ratio {
    period = 7 'days
    values = [1.2, 1.1, 1.0, 1.0, 0.9, 0.8, 0.7]
  }
}
```

Every forcing declaration carries a **tier-3 unit literal** between the kind
keyword and the block (`sinusoidal 'ratio`, `interpolated 'count`, etc.). This
is required per GH #8.

## Staged residences — `via erlang` / `via hyper_erlang`

Non-exponential dwell times without hand-writing the stage chain. A **draining**
transition takes `via <law>` in place of `@ rate` (a transition is `@ rate` XOR
`via law`, never both). The law stages the **source** compartment and supplies
the per-stage rate, lowering to ordinary `consecutive` sub-stages — zero new IR.

```camdl
onset     : E --> I  via erlang(stages = 3, rate = sigma)     # E is Erlang-3, mean 1/sigma
recovery  : I --> R  via erlang(stages = 3, mean = 10 'days)

# mixture, branched at entry; shared endpoint on the arrow, last weight implicit
clearance : I --> R  via hyper_erlang(
  branch(label = typical,   weight = p, stages = 2, mean = 4 'weeks),
  branch(label = prolonged,             stages = 1, mean = 2 'years))

# different destinations → each branch carries `to`, transition has no arrow target
outcome   : I via hyper_erlang(
  branch(label = fatal,   weight = cfr, stages = 3, mean =  8 'days, to = D),
  branch(label = recover,               stages = 3, mean = 12 'days, to = R))

# other exits from an erlang-staged compartment: write the compartment, not a stage
latency[a in age] : E[a] --> I[a]  via erlang(stages = 3, rate = sigma)
death_E[a in age] : E[a] -->       @ mu * E[a]         # competing exit, from any stage
aging_E           : E[pre] --> E[sch] @ ar * E[pre]    # same compartment: keeps the stage

# interventions / events on it: write the compartment, not a stage
promote : transfer(fraction = 0.2, from = E[pre], to = E[sch]) at [30 'days]  # keeps the stage
expose  : transfer(fraction = 0.1, from = S[pre], to = E[pre]) at [40 'days]  # enters stage 1
treat   : transfer(fraction = 0.5, from = E, to = T)           at [50 'days]  # every stage, per age
import  : add(E[pre], 5)                                       at [70 'days]  # enters stage 1

# one stage, when the model means one: stage(<reference>, <location>)
late_death : stage(E[pre], 3) --> @ mu * stage(E[pre], 3)                      # out of stage 3 only
isolate    : transfer(fraction = 0.8, from = stage(E[pre], 3), to = T[pre]) at [30 'days]
move[st in stages(E)] : transfer(fraction = 0.2, from = stage(E[pre], st), to = stage(E[sch], st)) at [40 'days]
init { stage(E[pre], 2) = 10 }                                                 # init without a stage lands in stage 1
```

`erlang(stages = k, mean | rate)`: give exactly one of `mean` / `rate`; `stages`
is a positive-integer literal (structure, not fittable — `mean`/`rate`/`weight`
are). Each `branch(label, stages, mean | rate, weight?, to?)`; `label` required,
only the **last** branch omits `weight` (⇒ `1 −` the others). A **bare**
reference to the staged source sums its stages automatically. Block form:
`{ via = erlang(...) }`.

**Competing exits.** An ordinary `@` transition whose single source is the
staged compartment (`E[a]`, no stage) is expanded to one copy per stage. Its
rate is the total for the whole cell; stage `s` gets the share `R * E_s / E`
(zero when the cell is empty), which for a product such as `mu * E[a]` is
exactly `mu * E[a, s]`. A destination in the same compartment keeps the stage; a
different staged compartment is entered at stage 1 (warning `W107`).
`incidence(death_E[a])` sums the stage copies (`death_E_pre_s1`, …). The same
text compiles at `stages = 1`. With a competing exit the law's `mean` is the
dwell absent that exit: at a constant hazard `mu` the fraction completing an
Erlang-`k` dwell of stage rate `k * sigma` is `(k*sigma / (k*sigma + mu))^k`.

**Transfers and `add`.** A `transfer` out of a staged compartment is one action
over all its stages: `fraction` / `count` is evaluated once and applied to the
compartment total `N`. On integer compartments it moves `floor(N * fraction)`
(or `min(round(count), N)`), taken from the stages in proportion to occupancy
(largest remainder, earlier stage on a tie), so the number moved does not depend
on `stages`: 5 people in stages (3, 1, 1) at 0.4 give up 2, as (1, 1, 0). The
floor is taken once for the compartment, never per stage; a transfer that names
one cell (an unstaged compartment, or `from = stage(E[pre], 2)`) is unchanged
and floors that cell. Into a staged compartment, `transfer` and `add` enter
stage 1; within it, the stage is kept. `set` on it is `E366` (set one stage:
`stage(E[pre], 1) = ...`); `from = stage(E[pre], 2), to = E[sch]` is `E367`; an
action on a `hyper_erlang` compartment is `E368`. Two events that each transfer
out of the same staged compartment at the same instant are a runtime error:
merge them or give them different times.

**One stage.** `stage(E[pre], 2)` is stage 2 of `E[pre]`: the compartment with
every population dimension indexed, then a location from 1 to `stages`, or a
variable bound by `in stages(E)`. It is a state expression
(`beta * S * stage(I, 2) / N`) and an endpoint of a transition, `transfer`,
`add`, `set` and `init`. `[st in stages(E)]` binds a variable over the
locations, on a transition, intervention, event or reactive intervention, and in
`sum(st in stages(E), ...)`; nothing else is indexed by it. A `stage(...)`
endpoint is that location only: a transition out of it is an ordinary
transition, not a competing exit, and it silences `W107`. `init` and `add`
without a stage land in stage 1. At `stages = 1` (or with no `via` law)
`stage(E[pre], 1)` is `E[pre]` and `stages(E)` has one element, so a model
written with location 1 and stage variables compiles at every stage count. A
stage is a stochastic progression state, not an elapsed-time interval:
`stage(E, 3)` selects people who have completed two stage transitions, not
people infected between two dates. The generated stage dimension is not
nameable: `[st in __latency_stage]` is `E375` and `E[pre, s2]` is `E376`, each
with the replacement; the cell name `E_pre_s2` still works.

Diagnostics: `E243` unknown law, `E244` stages, `E245` mean-XOR-rate, `E246`
second `via` on one source, `E255` <2 branches, `E256` last-branch weight,
`E258` duplicate labels, `E248` stratified `hyper_erlang` (deferred). Competing
exits: `E361` independent `overdispersed(rate, σ²)` (shared `noise = driver` is
permitted), `E362` takes more than one individual, `E363` two staged sources,
`E364` out of a `hyper_erlang` compartment, `E365` staged plus unstaged source.
Stages: `E369` not a residence reference, `E370` no such location, `E371`
another compartment's stage variable, `E372` a stage variable used elsewhere,
`E373` `hyper_erlang`, `E374` `stages(...)` misused. Full section: language spec
§9.4.1.

## Shared and correlated environmental noise — `noise {}`

Share one Gamma white-noise shock across multiple transitions (e.g., birth
cohorts within a contact group) or correlate shocks across groups via an
explicit variance-allocation table (`fractions = W`) with exact marginal
Gamma-white-noise dynamics:

```
parameters {
  sigma_env[group] : positive dim T
  q : positive dim T
  u : probability
  r : probability
}

tables {
  # Leading axes match output axes of env[...]; trailing axis is latent shock
  W[a: age, s: shock] : probability = [
    [u, (1-u)*r, (1-u)*(1-r),           0,     0],
    [u, (1-u)*r,           0, (1-u)*(1-r),     0],
    [u,       0,           0,           0, 1 - u]
  ]
}

noise {
  # Independent family (binder `in`)
  transmission[g in group] : gamma_white_noise(intensity = sigma_env[g])
  # Correlated joint process (bare output axes + fractions table)
  env[age]                 : gamma_white_noise(intensity = q, fractions = W)
}

transitions {
  infection[c in cohort, g in group] : S[c] --> I[c]
    @ overdispersed(beta * S[c] * I / N, noise = transmission[g])
    where in_group[c, g] == 1
}
```

- `intensity` has dimension `T` (`E308`) and must be state-independent (`E390`);
  for correlated joint processes, `intensity` and `W` may read only constants
  and parameters (`E394`), every non-zero entry in a shock column must match
  (`E395`), and every output row must sum to `1 ± 1e-9` (`E396`, validated at
  run time for parameter-dependent tables — never silently normalized).
- Always pass the explicit `noise =` keyword; positional `overdispersed(r, drv)`
  is `E389`.
- Inspect structure with `camdlc inspect model.camdl --noise [NAME]`; evaluate
  numeric fractions and implied correlation matrices at parameters/external
  tables with `camdl eval model.camdl --noise [NAME] --params p.toml`.
- Unused drivers emit `W204`. Chain-binomial only (`pfilter`, `if2`, `pmmh`;
  PGAS/NUTS supports independent drivers and refuses correlated joint
  processes). Gillespie and ODE refuse `OVERDISPERSION` at dispatch.
- Full section: language spec §9.8.1.

## Derived compartments — `: derived = expr`

Declare a conceptual population compartment whose value is determined
algebraically rather than stored as an independent state variable (spec §3.1):

```camdl-doctest-preamble derived-cheatsheet
parameters {
  gamma : rate
  cov   : probability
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

```camdl preamble=derived-cheatsheet
compartments {
  S, E, I,
  R : derived = pop(t) - S - E - I
}
transitions {
  recovery : I --> R @ gamma * I
}
interventions {
  sia : transfer(fraction = cov, from = S, to = R) at [180 'days]
}
```

- **Zero extra state:** `S`, `E`, `I` are the only simulated compartments; runs
  on ODE, chain-binomial, Gillespie, and all inference methods. Skipped by
  `c in compartments` and bare `stratify(by = dim)` (explicit
  `stratify(..., only = [..., R])` is **E426**).
- **Checked destinations:** transitions (`--> R`) and transfers (`to = R`) are
  verified statically against `R`'s affine expression (`aᵀ ν = m_R`, **E427**)
  before lowering `R` out of the compiled stoichiometry.
- **Readable everywhere:** valid in rates, `let`, `projected = R`,
  `quantities {}`, and `init {}` RHS; emitted directly as a column in `traj.tsv`
  and accepted in `--columns`, rendered with `"kind": "derived"` (dashed) in
  `camdl render`, excluded from `--save-final-state` / `--init-state`.
- **Refused (**E426**):** transition source, `via` source, `transfer` `from`,
  `init`/`ode` LHS, `balance` target, `set`/`add` target.
- **Diagnostics:** evaluated as unrounded, unclamped `f64` at output times;
  negative or non-finite samples print a non-fatal warning.

## Generated quantities — `quantities {}`

Report derived summaries of a run — the non-scored twin of an observation (no
likelihood, never re-keys the fit). Each entry is `name [idx]? = body`:

```
quantities {
  prevalence      = I / N                        # series (one value per output time)
  attack_rate     = final((N0 - S) / N0)         # scalar
  peak_prevalence = max(I / N)                    # value reduction
  time_to_peak    = time_of_max(I)                # → a time (a date in an anchored model)
  takeoff         = first_above(I_total, i_thr)   # threshold crossing
  fadeout         = last_above(I_total, 0)
  outbreak_dur    = fadeout - takeoff             # reduction arithmetic over scalars
  person_days     = integral(I)                   # ∫ over time (dim P·T)
  peak_time[p in patch] = time_of_max(I[p])      # stratified
  peak_reported   = max(observations.cases)       # reduce the simulated y_sim
}
```

Reductions (valid **only** inside `quantities {}`): `final`, `max`, `min`,
`mean`, `count_above|below(x, thr)`, `time_of_max|min`,
`first|last_above|below(x, thr)`, `integral`. A state quantity with no reduction
is a **series**; one with a reduction is a **scalar**. `max(a, b)` / `min(a, b)`
stay the binary operators everywhere — only a **unary** `max(x)` in a quantity
is the peak reduction. Reduction arithmetic (`a - b`) combines earlier
**scalar** quantities.

`observations.<stream>` reduces the simulated observation series (`y_sim`) a run
already drew — the _same_ draws `--obs` / the posterior predictive publish,
never a fresh one — for a declared stream. It must be **reduced** (it lives on
the stream's own observation-time axis): a bare `observations.<stream>` series,
or one mixed with state/arithmetic, is `E289`. (`total`/`sum`, a _stratified_
obs source, and a disk-replay `quantities` command are not in v1.1.)

Output: one `quantities/<name>.tsv` per quantity (banded `q05…q95` over draws) +
a `quantities.json` manifest — from `camdl predict` (in the fit segment) and
`simulate --quantities-out <dir>` (a point `value` for a single run). A `time`
reduction that never crosses is **right-censored** (reported via
`n_value`/`n_censored`, not faked). Quantities are non-identity: adding a
`quantities {}` block never changes a model's `run_id`.

## Common diagnostics

The compiler issues E-codes with source locations and fix-hints.

| Code | Class    | Typical trigger                                                                                                                                                                              |
| ---- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E100 | naming   | parameter name shadows reserved (`t`, etc.)                                                                                                                                                  |
| E128 | table    | removed table declaration syntax (`name : dim = …`, `dim × dim`, `a, b : dim = …`, missing `: KIND`); hint gives the replacement                                                             |
| E129 | table    | reserved fixed-size table cell cardinality (`real[6]`) — use `[]` or index by a declared dimension                                                                                           |
| E380 | table    | table kind/unit mismatch (`rate`/`duration` missing unit, unit on `count`/`probability`/`instant`, or wrong dimension)                                                                       |
| E381 | table    | table axis label error (repeated dim without distinct labels, duplicate label, label equals table name, or explicit label shadows another dimension)                                         |
| E382 | table    | constant table cell or `default` is non-finite (before/after scaling) or outside its declared kind's range                                                                                   |
| E383 | table    | data file header or `ignore = [...]` error (blank/duplicate header, missing axis/value column, unread dimension-named column without `ignore`, or invalid/stale `ignore`)                    |
| E384 | table    | invalid `default = ...` for table cell cardinality (`[]` on scalar/unindexed table, scalar on list table, or non-constant)                                                                   |
| E385 | table    | list table (`kind[]`) used where a scalar/dimension is expected, or a non-`instant[]` list passed to `at`                                                                                    |
| E332 | indexing | a named index labels a dimension the thing indexed does not have                                                                                                                             |
| E263 | indexing | an index that is not a level of its slot's dimension, or an undeclared dimension                                                                                                             |
| E299 | indexing | a compartment, parameter, `let`, forcing or noise driver given the wrong number of indices (a table is E202)                                                                                 |
| E398 | indexing | an index variable, or a `level(D)` lookup, of another dimension than the slot's; the level names play no part                                                                                |
| E399 | dims     | `consecutive(D)` or `advance(D)` over a dimension read from a file without `order_by`                                                                                                        |
| E428 | dims     | bad range, repeated or blank level, no levels, or an `order_by` key that is missing, not a number or tied                                                                                    |
| E429 | event    | `advance(D)` outside `events {}`, with indices or a guard, over one level, or with nothing to move                                                                                           |
| E430 | table    | `level(D)` table with a unit, `[]`, `default` or `external`, or a cell that is no level of `D`                                                                                               |
| E431 | indexing | a level used as a number, a number used as an index, or a `where` comparison levels do not have                                                                                              |
| E284 | guard    | a `where` guard compares a table cell with anything but a number, or reads a cell not known when compiling                                                                                   |
| E347 | obs      | a stream declares its temporal columns twice or by half (`: time` plus window columns, half a pair)                                                                                          |
| E348 | obs      | `covers` or window columns on a state-reading stream                                                                                                                                         |
| E350 | obs      | an `incidence(...)` stream with neither `covers = …` nor `window_start`/`window_stop`                                                                                                        |
| E351 | obs      | a side of a ratio of flows names no flow after its `where` guard pruned every level                                                                                                          |
| E352 | obs      | `projected` divides transition rates — an instant reading; write the flows or `prevalence(of =, among =)`                                                                                    |
| E280 | obs      | a bare name pools a declared stratum where a value meets data — write `sum(I)` / `sum(a in age, I[a])`, or index                                                                             |
| E356 | obs      | `prevalence(X)` / `prevalence(X1, X2)` removed — write `X` for the count, or `prevalence(of = X, among = N)`                                                                                 |
| E357 | obs      | `prevalence(of =, among =)`: the numerator reads a cell the denominator does not                                                                                                             |
| E358 | obs      | `prevalence(of =, among =)`: the two sides collapse different dimensions                                                                                                                     |
| E359 | obs      | `prevalence(of =, among =)` reads a flow (`incidence(...)`) on one side                                                                                                                      |
| E220 | date     | `date(...)` without `origin` declared                                                                                                                                                        |
| E300 | dim      | transition rate not P·T⁻¹                                                                                                                                                                    |
| E301 | dim      | non-dimensionless argument to `exp`/`log`                                                                                                                                                    |
| E302 | dim      | addition/subtraction of mismatched dimensions                                                                                                                                                |
| E304 | dim      | `sqrt` of odd-exponent dimension                                                                                                                                                             |
| E305 | dim      | balance or derived compartment expression must have dimension P                                                                                                                              |
| E306 | dim      | ODE derivative must have dimension P·T⁻¹                                                                                                                                                     |
| E308 | dim      | overdispersion σ² or `gamma_white_noise(intensity = σ²)` must have dimension T (`positive dim T`)                                                                                            |
| E386 | noise    | unknown process constructor in `noise {}` — only `gamma_white_noise(intensity = ...)` is supported                                                                                           |
| E387 | noise    | invalid arguments or binder on a `noise {}` declaration                                                                                                                                      |
| E388 | noise    | `overdispersed(..., noise = ...)` does not name a declared `noise {}` driver                                                                                                                 |
| E389 | noise    | declared `noise {}` driver used outside `overdispersed(..., noise = ...)` (including positionally)                                                                                           |
| E390 | noise    | `noise {}` driver `intensity` depends on compartment state (directly or via a `let`)                                                                                                         |
| E391 | noise    | mismatched indexing and `fractions` on `noise {}` (bare axes without `fractions`, `fractions` on scalar/binder, or mixed)                                                                    |
| E392 | noise    | invalid `fractions = TABLE` target on correlated `noise {}` (missing table, non-`probability`, or list table `probability[]`)                                                                |
| E393 | noise    | nominal axis mismatch between correlated `noise {}` output axes and `fractions` table (wrong rank or differing leading dims)                                                                 |
| E394 | noise    | disallowed dependency (`t`, `dt`, forcing, state) or non-scalar `intensity` on correlated `noise {}`                                                                                         |
| E395 | noise    | non-uniform shock column in correlated `noise {}` allocation table (two differing non-zero entries in one shock column)                                                                      |
| E396 | noise    | constant correlated `noise {}` constraint violation (cell outside `[0, 1]`, row sum `!= 1 ± 1e-9`, or negative constant `q`)                                                                 |
| W204 | noise    | declared `noise {}` driver or joint output never referenced by any transition                                                                                                                |
| E309 | dim      | forcing `lag` must be a duration (dimension T)                                                                                                                                               |
| E314 | dim      | intervention `fraction` not dimensionless, or `count`/assigned value not a count                                                                                                             |
| E315 | dim      | intervention or schedule time not T, or trigger threshold not its stream's dimension                                                                                                         |
| E316 | dim      | a prior argument's or a bound's unit literal disagrees with its dimension                                                                                                                    |
| E317 | dim      | quantity threshold not its series' dimension, or `value_at` time not T                                                                                                                       |
| E320 | time     | `time_unit = 'months/'years` with `origin` declared                                                                                                                                          |
| E321 | time     | under an origin, a date-position calendar duration other than a single step (`0.5 'months`), `Instant ± Calendar`-duration, a calendar `covers` width or trigger `window`/`after`/`cooldown` |
| E322 | time     | calendar cadence under an origin (`every = 1 'months`); hint names `date_range(..., calendar_months = k)`                                                                                    |
| E323 | time     | bare-numeric `on=[...]` in anchored periodic forcing                                                                                                                                         |
| E360 | time     | instant arithmetic with no meaning: `date(a) + date(b)`, `2 * date(a)`, `7 'days - date(a)`, `date(a) + 5`                                                                                   |
| E327 | time     | `add_calendar_*` / `origin` / calendar-cadence `date_range` in unanchored model                                                                                                              |
| E328 | time     | argument-shape error in `add_calendar_*` / `date_range`                                                                                                                                      |
| E329 | time     | zero/negative cadence, `count < 1`, or `end` before `start` in `date_range`                                                                                                                  |
| E426 | derived  | derived compartment used in a prohibited position (transition/`via` source, `transfer` `from`, `init`/`ode` LHS, `balance`/`set`/`add` target, or `stratify(..., only = [...])`)             |
| E427 | derived  | derived transition or `transfer(..., to = R)` destination is non-affine in simulated state or its algebraic change disagrees with the declared multiplicity                                  |
| E424 | forcing  | a negative or non-finite constant `lag` (`lag = -5 'days`); a lag reads the forcing's past, so a lead is written by shifting the table's time column                                         |
| E425 | forcing  | a `lag` not known to be ≥ 0: a `real` parameter without a lower bound, a lower bound below 0, an `instant`, or a difference; declare `tau : duration`                                        |
| W324 | time     | bare-numeric `simulate.from/to/dt` in anchored mode                                                                                                                                          |
| W325 | time     | bare-numeric `at [k, ...]` schedule in anchored mode                                                                                                                                         |
| W326 | time     | numeric `--data` time column under `origin` (use `--time-format internal-days` to silence)                                                                                                   |
| W327 | time     | literal nested `add_calendar_*` round-trip (non-invertible)                                                                                                                                  |
| W328 | time     | `date_range` `end` doesn't land on a cadence boundary                                                                                                                                        |

## Where things live

- **Lexer (tokens, unit literals):** `ocaml/lib/compiler/lexer.mll`
- **Parser (grammar):** `ocaml/lib/compiler/parser.mly`
- **AST:** `ocaml/lib/compiler/ast.ml`
- **Expander (stratification + IR emission):** `ocaml/lib/compiler/expander.ml`
- **Dimensional checker:** `ocaml/lib/ir/dimcheck.ml`
- **IR types (Rust):** `rust/crates/ir/src/`
- **Calendar conversion (Rust):** `rust/crates/ir/src/caltime.rs`
- **IR schema (the OCaml↔Rust contract):** `ir/schema.json`
- **Language spec (authoritative):** `docs/camdl-language-spec.md`
- **User-feature tour:** `docs/user-features.md`
- **Calendar reference:** `docs/dates.md`

## Pitfalls that have actually bitten us

These are real failure modes that have produced incident reports. Read them
before assuming the language doesn't do something — it usually does.

- **Reinventing existing surface.** The DSL already has `5 'days`,
  `0.087 'per_month`, range syntax `[7:100]`, the dimensional checker, and
  `instant`/`duration` parameter kinds. Before adding a new duration / rate /
  cadence / unit construct, grep this cheatsheet and the language spec.
- **Cross-language constants need a single source of truth.** Anything that has
  to agree across OCaml and Rust either lives in one place and is read by both,
  or lives in two places with a test pinning them to match — never two
  hand-maintained copies. The shared proleptic-Gregorian `rata_die` algorithm
  (mirrored in `rust/crates/ir/src/caltime.rs` and
  `ocaml/lib/compiler/expander.ml`, pinned by `days_per_unit` returning
  identical Gregorian-average constants on both sides) is the model to follow.
- **Calendar months aren't durations.** "+1 month" depends on its input _and_ on
  the year: `date("2021-01-31") + 1 month = date("2021-02-28")` but
  `date("2020-01-31") + 1 month = date("2020-02-29")` (leap). It's an instant
  operation, not a translation. The language enforces this through the
  Exact/Calendar refinement on `[T]` (E321), with
  `add_calendar_months`/`add_calendar_years` as the only correct
  calendar-stepping path. See [`docs/dates.md`](dates.md).
- **Hard errors over warnings.** When a construct is silently ambiguous, the
  compiler hard-errors with a fix-hint rather than warning. This is CLAUDE.md
  policy and the typed-time proposal's acceptance criterion (now shipped).

## Recent and incoming changes

- **Stream-local accumulated flow bindings** (IR 0.57) — observation blocks
  accept local `let name = incidence(...)` and
  `let name[a in dim] = incidence(tr[a])` bindings accumulated over the stream's
  `covers` window. Use them in arbitrary differentiable arithmetic inside
  `projected` or directly in likelihood arguments (e.g. regularized
  `beta_binomial` proportions `(adults + tau * p0) / (adults + preschool + tau)`
  or weighted sums `sum(a in age, w[a] * inc[a])`). `projected` is optional when
  flow bindings are declared; `beta_binomial` also now supports exact boundary
  limits at `mean = 0` and `mean = 1`. See spec §12.1 and
  `camdl docs language-changes`.
- **A fraction of the window's events** (proposal 2026-09-09) — `projected`
  accepts one division of one flow sum by another:
  `incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))` is the
  share of the week's deaths that were in the community, accumulated over the
  row's window, declares `covers` like any incidence stream, and pairs with
  `binomial(n = n_deaths, p = projected)`, `beta_binomial`, `beta` or
  `bernoulli`. The ratio of the two transitions' _rates_ is a different quantity
  (the hazard share at one instant) and is now **E352**; write it
  `prevalence(of = mu_c * I, among = mu_c * I + mu_f * H)` if it is what you
  mean. See spec §12.1 and `camdl docs language-changes`.
- **`covers`** (gh#833) — an incidence stream states the period each row covers,
  right after its `columns { }`: `covers = day(time)`,
  `starting_on(time, 7 'days)`, `ending_on(time, 7 'days)` (the label is the
  last _included_ day) or `closing_at(time, 7 'days)` (the label is the closing
  boundary, _excluded_ — what `simulate --obs` writes); or `window_start` /
  `window_stop` column roles in place of `: time`, one pair per row. Required on
  every `incidence(...)` stream (**E350**); forbidden on a state-reading stream
  (**E348**). New reserved word: `covers`. See spec §12.1.1.
- **`beta` likelihood** (gh#440) — scores a directly-observed **continuous
  proportion**: `frac ~ beta(mean = projected, concentration = phi)`, with
  shapes `α = mean·φ`, `β = (1−mean)·φ`. Mean-linked like `neg_binomial`, so the
  model predicts the mean and `φ` is the dispersion knob. Reach for it when the
  observation is a fraction with **no reported denominator** (assay fraction,
  coverage, positivity); `beta_binomial` remains the `k`-of-`n` count family.
  Support is the **open** interval — an observed exact `0` or `1` scores `-inf`,
  so keep the predicted mean off the boundary. Differentiable (usable under
  PGAS's NUTS move and `nl-lbfgs`). No new reserved word: `beta` is a likelihood
  only in `~` position, distinct from the `beta` _prior_.
- **`via` dwell laws** (gh#313) — non-exponential residence times on a draining
  transition: `E --> I via erlang(stages = 3, rate = sigma)` and
  `via hyper_erlang(branch(...), ...)`. Replaces the `@ rate` clause (a
  transition is `@ rate` XOR `via law`); lowers to ordinary `consecutive`
  sub-stages, so no new IR. New reserved word: `via`. See the section above.
- **`quantities {}`** (2026-06-25) — generated quantities: named, non-scored
  reductions of a run (peak, time-to-peak, attack rate, integral, …) reported as
  `quantities/<name>.tsv` from `camdl predict` / `simulate --quantities-out`.
  New reserved word: `quantities`; the reduction names (`final`, `time_of_max`,
  `first_above`, `integral`, …) are valid only inside the block (using one in a
  rate is **E290**). See the section above.
- **`reactive_interventions {}`** (gh#204) — state/observation-triggered
  policies:
  `name : when sum_observed(stream, window = D) >= thr { action = transfer(..);
  after = ..; once = ..; cooldown = .. }`.
  The `when` predicate reads observed data via `observed(stream)` /
  `sum_observed(stream, window = ..)` (never latent state — using `observed()`
  in a rate is **E278**). New reserved words: `reactive_interventions`, `when`,
  `action`. Forward **chain-binomial** runs the agenda (firings recorded in
  `reactive_log.tsv`); inference and Gillespie/ODE stop an active policy with a
  `REACTIVE_INTERVENTIONS` capability error. See spec §13.9.

For things this cheatsheet may lag on, check:

- `docs/dev/proposals/` for in-flight design.
- `docs/dev/incidents/` for known bugs and their resolutions.
- `git log -- ocaml/lib/compiler/lexer.mll ocaml/lib/compiler/parser.mly` for
  actual grammar changes.
