---
date: 2026-11-30
status: Accepted (2026-12-01) — every design decision is made and recorded in section 9; not yet implemented
area: DSL tables, event and intervention schedules, external data binding, IR table schema
related:
  - 2026-06-10-observation-data-entry-dsl.md (implemented; its §6.2 defers binding tables by name to a follow-up, which this is)
  - 2026-10-30-parameter-families-and-spline-coefficients.md (accepted; the `real[6]` size bracket this proposal mirrors)
  - 2026-11-05-size-brackets-and-dim-clause.md (accepted; brackets after a kind mean size)
---

# Tables: lists, one declaration form, one file format

Background the reader is assumed to bring: none beyond what a camdl model looks
like. Every existing rule this proposal relies on is restated where it is used,
with its section of `docs/camdl-language-spec.md`.

## 1. Summary

A table in camdl is data a model reads: a population per patch, a contact
matrix, a start date per patch. This proposal makes three changes to tables and
one to schedules.

1. **A table can hold lists.** `summer_start : instant[]` declares a list of
   instants whose length is the number of rows in its data. A list needs no
   dimension. It is declared, typed, read from a file and bound at run time as
   any other table is.
2. **A schedule takes a list.** `at summer_start` fires an event at every
   instant in the list. `at [180, 545]` is unchanged: the brackets are a list
   written in the model.
3. **A table is declared the way a parameter is.** `pop[patch] : count` replaces
   `pop : patch : count`. The index goes in brackets on the name and the colon
   is followed by what one cell is.
4. **A table file has one format.** A file bound at run time with
   `external("NAME")` is read exactly as a file compiled in with `read("path")`:
   a header, columns matched by name, levels matched by name, ISO dates where
   the cells are instants.

The design goal behind all four: **any data a model takes can be written in the
model file or supplied as a long-format file, with the same meaning either
way.** A long-format file has one row per value, with a header naming its
columns.

A table then has five properties, each stated separately: the dimensions it is
indexed by, a label for each axis, the kind of its values, how many values a
cell holds, and where the data comes from.

The problem that prompted this is a model of measles in London, 1950 to 1964, in
which children enter school on each year's summer term start date. Section 2
shows that model before and after. Section 10 lists what is wrong in the current
design, with the evidence.

## 2. The motivating model, before and after

Today the model needs a `year` dimension that exists only to count the dates, a
table over it, and a family of events with one member per year:

```camdl
dimensions {
  year = read("../../data/build/calendar/summer_term_start.tsv", column = "year")   # y1950 … y1964
}
tables {
  summer_start : year : instant = external("intakes")
}
events {
  start_school_S[y in year] : transfer(fraction = entry_s / 3.0, from = S[pre], to = S[sch]) at [summer_start[y]]
  start_school_E[y in year] : transfer(fraction = 0.2 / 3.0,     from = E[pre], to = E[sch]) at [summer_start[y]]
  # … two more families; 60 events after expansion
}
```

The file bound to `intakes` must be numbers with no header, in model days, in
the order of the dimension's levels:

```
109
459
844
```

Under this proposal:

```camdl
tables {
  summer_start : instant[] = external("calendar")
}
events {
  start_school_S : transfer(fraction = entry_s / 3.0, from = S[pre], to = S[sch]) at summer_start
  start_school_E : transfer(fraction = 0.2 / 3.0,     from = E[pre], to = E[sch]) at summer_start
  # … two more events; 4 events in all
}
```

```
# summer_term_starts_c2.tsv, bound with [data.tables] calendar = "…"
year   summer_start
1950   1950-04-20
1951   1951-04-05
1952   1952-04-28
```

The same model runs under a calendar of any length. Run identity is unchanged:
the declaration is part of the model's hash, and the bound file's bytes are an
input of each run (§19.1 of the spec).

## 3. The declaration

A table declaration is

```
NAME[AXIS, ...] : KIND = SOURCE
```

```camdl
tables {
  pop[patch]                       : count            = read("data/lga_pop.tsv")
  ifr[age]                         : probability      = [0.001, 0.02]
  start[patch]                     : instant          = read("data/start.tsv")
  fertility[age]                   : rate 'per_year   = [0.0, 0.04]
  age_dur[age]                     : duration 'years  = [5, 60]
  C_age[a: age, b: age]            : real 'ratio      = [[12.0, 4.0], [4.0, 8.0]]
  mobility[src: patch, dst: patch] : rate 'per_day    = external("mobility")
  summer_start                     : instant[]        = external("calendar")
  campaigns[patch]                 : instant[]        = external("campaigns", default = [])
}
```

The brackets on the name hold the index, as on a parameter
(`R0[patch] : positive`, spec §4.3). What follows the colon describes one cell.
`SOURCE` is a value written in the model, `read("path")`, or `external("NAME")`.

### Axes

An axis is a declared dimension. `pop[patch]` has one axis, over `patch`. An
axis has a label, which is the dimension's name unless one is written:
`mobility[src: patch, dst: patch]` has two axes over `patch`, labelled `src` and
`dst`. The colon inside the brackets has the meaning it has everywhere in the
language: the name on its left has the type on its right.

A label is required when a table has the same dimension on two axes, because the
dimension's name can no longer tell them apart. Duplicate axis labels on one
table (such as `foo[a: age, a: patch]`), an axis label equal to the table's own
name (such as `age[age] : duration 'years`, where one header column would be
both index and value; write `age[group: age]`), and an explicit axis label whose
name matches a _different_ declared dimension are all refused. The label is used
in two places:

- A file's index column is matched to an axis by its label (section 4).
- A lookup may name its slots, in the form a compartment index already has
  (`S[age = child, sex = female]`, spec §5.1): `mobility[src = q, dst = p]`.
  Written by label, a lookup cannot be transposed. A positional lookup,
  `mobility[q, p]`, stays legal.

A table with no axis and one value per cell (`x : count = 5`) is not a table: a
single number is a parameter (or `let` constant), as now (spec §6).

### Kinds

The kind says what a value is in the model. The kinds are those of a parameter
(spec §4.1): `count`, `rate`, `probability`, `duration`, `instant`, `positive`
and `real`. Every table states one.

### Where a unit goes

A unit says on what scale a table's numbers are written. It follows the kind.
Only a value with a time scale needs one: a fertility of `0.04` is per day or
per year, and the two differ by a factor of 365. camdl tracks two dimensions,
population and time, and converts between scales of time only (spec §2.1).

| Kind               | Unit                                                         | Why                                      |
| ------------------ | ------------------------------------------------------------ | ---------------------------------------- |
| `rate`             | required: `'per_day`, `'per_week`, `'per_month`, `'per_year` | the number alone does not give its scale |
| `duration`         | required: `'days`, `'weeks`, `'months`, `'years`             | the same                                 |
| `positive`, `real` | optional; any unit                                           | the kind fixes no dimension; a unit does |
| `count`            | none                                                         | a count has one scale                    |
| `probability`      | none                                                         | dimensionless, in [0, 1]                 |
| `instant`          | none                                                         | an ISO date, or a number in model time   |

The unit applies to every value of the table, written in the model or read from
a file, and the compiler converts the values to the model's time unit, as it
does now (spec §2.5).

- A `rate` or `duration` table without a unit is refused, with a diagnostic that
  lists the units for its kind. Today the unit is optional and a table without
  one is taken to be in the model's time unit, so a per-year file read into a
  model in days is wrong by a factor of 365 with no message. A forcing already
  requires its unit (spec §7).
- `positive` and `real` fix no dimension. Without a unit the dimension is solved
  from how the table is used, as it is today for a table with no annotation
  (spec §2.5). With a unit the dimension and the scale are both stated:
  `real 'ratio` is a dimensionless number, and `positive 'per_year` is a
  rate-dimensioned value written per year.
- A unit on `count`, `probability` or `instant` is refused, as is a unit whose
  dimension contradicts the kind (`rate 'years`).

A quantity camdl has no dimension for, such as a distance in kilometres, is
`positive` or `real` with no unit.

This is the unit system tables have today, with the unit moved behind the kind
and made required where its absence is ambiguous. No kind or unit is added.

### Values are checked against the kind

A table's constant values are checked against the range of its kind when they
are loaded, whether read from a file or written as constants in the model, with
the ranges a parameter's supplied value is checked against (spec §4.1): `rate`,
`positive`, `count` and `duration` are at least 0, with 0 accepted;
`probability` is in [0, 1]; `real` and `instant` are unconstrained. Non-finite
values (`NaN`, `inf`, `-inf`) are refused for every kind, both as written and
after applying the unit conversion factor. A value outside the range is refused,
naming the table, the row (or cell) and the value as written before unit
scaling. A `default` is checked the same way.

An entry written as a compound parameter expression (spec §6.6, such as
`[2 * p, p]` on a `probability` table or `[a - b]` on a `positive` table) is
**not** range-checked at evaluation time on this branch: only the constituent
parameters are checked against their own kinds and bounds, which does not
guarantee that the compound expression stays inside the table's kind range.
Runtime range-checking of expression-valued table cells is tracked as a
follow-up (section 8).

Today a table's kind fixes its dimension and nothing else, so a `probability`
table holding 1.7 loads.

### How many values a cell holds

After the kind and unit, brackets say how many values one cell holds, in the
notation a parameter family has (`b : real[6]`, `b[province] : real[6]`, spec
§4.1.1):

| Written   | A cell holds                        |
| --------- | ----------------------------------- |
| `real`    | one value                           |
| `real[6]` | six values                          |
| `real[]`  | as many values as its data has rows |

`real[]` is a list. A list per level, `campaigns[patch] : instant[]`, has one
list for each patch, and the lists may differ in length. With a unit the
brackets come last: `delays : duration 'days[]`.

Written in the model, a list table has `axes.len()` outer bracket layers
matching its declared dimension sizes, plus one innermost `[...]` per cell
(which may be empty `[]`):

```camdl
sia_rounds       : instant[] = [date("1955-03-01"), date("1955-09-01")]
campaigns[patch] : instant[] = [[date("2025-03-01"), date("2025-09-01")], []]
```

Every kind can be a list. `count[]`, `probability[]`, `rate 'per_year[]`,
`duration 'days[]`, `positive[]`, `real[]` and `instant[]` are all declared,
read from a file and checked against their kind in the same way. What differs is
what can read one: in this proposal the only reader of a list is a schedule,
which takes `instant[]`, and a schedule given a list of another kind is refused,
naming the kind it needs. A list of another kind loads and is checked, and has
no use in a model until a reader for it exists (section 8).

The fixed size, `real[6]`, is defined here so that the three forms have one
meaning, and is not implemented by this proposal: nothing reads a fixed-size
table until spline coefficients can come from one (section 8). Writing a
fixed-size table cell (`coefs[patch] : real[6] = ...`) is parsed and refused
with a dedicated unsupported-feature diagnostic rather than a bare syntax error.

### What a list can do

A list is handed whole to something that takes a list. In this proposal that is
a schedule (section 5). This proposal does not add an index by position
(`summer_start[3]`), a family bound over a list (`[i in summer_start]`), a
table-backed `interpolated` forcing (`table = summer_start`), or a lookup in a
`where` guard; each is refused with an error naming the table and saying what a
list can be used for. The two are different questions. A position is a sound
name where it carries meaning, as in a spline's coefficients, and can be added
with the consumer that needs it. A family over a list whose length comes from a
run-time file would make the model's structure depend on its data, and stays
refused.

## 4. One file format

`read("path")` and `external("NAME")` read the same file. The source decides
when the file is read (when the model is compiled, or when it is run) and
nothing else. Switching a table between the two changes one word in the model
and nothing in the file.

The format is the unquoted delimited long format `read()` and `read_series` use
today (spec §6.2):

- the separator comes from the extension (`.tsv` → tab, `.csv` → comma);
- a leading UTF-8 BOM (`\u{FEFF}`) on line 1 is stripped;
- line splitting strips only line endings (`\r\n` or `\n`), never trailing tabs,
  and trims ASCII spaces around each cell; quotes are not parsed or escaped
  (embedded commas or quotes fail column-count or value parsing);
- whitespace-only lines and lines whose first non-space character is `#` are
  skipped both before the header and among data rows;
- the first remaining line is the header; every data row must have the same
  number of columns as the header.

A level name is checked against its dimension's levels, and a value against the
table's kind. A cell of an `instant` table may be an ISO date in a model with an
`origin`.

An ISO date in a `duration` cell is refused. Today it is accepted and converted
through the origin (spec §6.1), which reads a point in time as a length of time
measured from an unrelated date.

### Which column is which

Columns are matched by header name:

> An index column's header is its axis's label. The value column's header is the
> table's name.

There is no other mapping and nothing is matched by position.

One value per level:

```
# lga_pop.tsv
patch            pop
kano_dala        485000
borno_maiduguri  345000
```

```camdl
pop[patch] : count = read("data/lga_pop.tsv")
```

A file whose index column has another name is read by labelling the axis:

```
# lga_pop.tsv
lga              pop
kano_dala        485000
```

```camdl
pop[lga: patch] : count = read("data/lga_pop.tsv")
```

A list with no axis reads its one column:

```
# summer_term_starts.tsv
year   summer_start
1950   1950-04-20
1951   1951-04-05
```

```camdl
summer_start : instant[] = external("calendar")
```

A matrix over one dimension twice reads the two columns named by its labels, in
whatever order the file has them:

```
# mobility.tsv
dst        src              mobility
kano_dala  borno_maiduguri  0.012
kano_dala  kano_fagge       0.094
```

```camdl
mobility[src: patch, dst: patch] : rate 'per_day = external("mobility", default = 0.0)
```

Two tables from one file are two declarations:

```
# demographics.tsv
patch            pop      init_sus
kano_dala        485000   0.88
borno_maiduguri  345000   0.91
```

```camdl
pop[patch]      : count       = external("demographics")
init_sus[patch] : probability = external("demographics")
```

A list per level takes each level's rows, in file order:

```
# campaigns.tsv
patch   campaigns
north   2025-03-01
north   2025-09-01
south   2025-04-01
```

```camdl
campaigns[patch] : instant[] = external("campaigns", default = [])
```

A value column whose header is not the table's name has no mapping: the table is
named for the column, or the column is renamed where the file is built.
Observation streams have the same rule (their headers match the declared names
exactly, with no renaming on load).

### Missing and empty

A file can lack a row for a cell, and for a list that has two readings: the
level has no values, or its data is missing. The file cannot say which, so the
declaration does.

| In the file                                   | Result                            |
| --------------------------------------------- | --------------------------------- |
| no row for a cell of a one-value table        | refused, unless `default = VALUE` |
| no rows for a cell of a list table            | refused, unless `default = []`    |
| a row with a blank or unreadable value        | refused                           |
| a header and no rows, for a list with no axis | the empty list                    |
| two rows for one cell of a one-value table    | refused (**E208**, as now)        |

In the example above, `default = []` says that `east`, which has no rows, has no
campaigns. Without it the file is refused, naming `east`.

The `default` argument matches the table's cell count and kind:

- On a one-value table, `default = VALUE` takes a signed constant number (such
  as `0.0` or `-1.0`), or a `date("YYYY-MM-DD")` literal on an `instant` table
  (resolved at compile time through `origin` and `time_unit` into model time,
  with `scale = 1.0` so it is never scaled twice). A numeric default is
  interpreted in the table's declared unit (same as file values) and checked
  against the kind's range. `default = []` is refused.
- On an indexed list table (`campaigns[patch] : instant[]`), only `default = []`
  is accepted; `default = VALUE` is refused.
- On a list with no axis (`summer_start : instant[]`), a header with no rows is
  already the empty list, so `default = ...` is refused as meaningless.

### Columns the table does not read

A file may hold columns no table reads, such as `year` in the calendar above.
Duplicate column headers anywhere in the file are refused. When external files
are bound, `bind` emits an informational notice (`Severity::Info`, once per
bound file) naming the columns read and those left unread.

One case is refused by default: an unread column whose header is the name of a
declared dimension, in a file read by a table that does not have that dimension
as an axis. A calendar file with a `patch` column, read by
`summer_start : instant[]`, would otherwise put every patch's dates into one
list. If the column is genuinely metadata (for instance, a `year` column in a
calendar file in a model that declares a `year` dimension elsewhere), the table
may explicitly acknowledge it with `ignore = ["year"]` on `read(...)` or
`external(...)`:

```camdl
summer_start : instant[] = read("calendar.tsv", ignore = ["year"])
summer_start : instant[] = external("calendar", ignore = ["year"])
```

The diagnostic names the column and the three repairs: add the axis, remove the
column from the file, or acknowledge it with `ignore = ["..."]`. Any `ignore`
entry that is not present in the file, or that names one of the table's axis or
value columns, is refused so stale ignores cannot hide mistakes.

### Rows

Several tables may read one file, and what they read must stay aligned row for
row. The reader guarantees:

- lines strip only line endings (`\r\n` or `\n`), never trailing tabs, so a
  trailing blank TSV cell is read as blank rather than a short row; every data
  row must have the same number of columns as the header;
- rows are kept in file order, never sorted;
- no row is dropped, by any table; a row a table cannot read is an error;
- tables with the same axes group rows the same way;
- a file bound to one external name is read once, and every table declared on
  that name reads those bytes.

So two lists declared on one file, with the same axes, have the same length and
their entries correspond by position.

## 5. Schedules

`at` takes a list of instants — in both `transfer(...) at ...` /
`add(...) at ...` and block-form `set` interventions (`at = ...`). That is a
table of kind `instant[]`, a list written in the model, or a `date_range(...)`
call:

```camdl
events {
  intake   : transfer(fraction = entry_s, from = S[pre], to = S[sch]) at summer_start
  seeding  : add(I, 10) at [30, 60]
  monthly  : add(I, 1)  at date_range(date("1950-01-01"), date("1960-12-01"), calendar_months = 1)
  reset    : { I = 0  at = summer_start }
}
```

The entries of a written list are unchanged: times, `date_range(...)`, a table
cell read by a family's binder (spec §13.2, §13.3). Inside the brackets of a
schedule, an entry that is itself a list contributes all its instants, as
`date_range(...)` does today; `at [0, summer_start]` and `at [0, campaigns[p]]`
contribute the instant 0 and every instant of the referenced list. This
flattening belongs to schedules and is not a rule about lists in general.

Inside a family, a list per level is read by the binder (positionally or by axis
label):

```camdl
interventions {
  vaccinate[p in patch] : transfer(fraction = cov[p], from = S[p], to = V[p]) at campaigns[p]
}
```

This replaces the pattern of spec §13.3, where a `round` dimension counts the
rounds and the schedule names each by position
(`at [sia_day[p, 0], sia_day[p, 1]]`).

### An empty schedule

A schedule with no instants is legal and its event never fires. A patch with no
campaigns, and a baseline scenario bound to an empty calendar, are both models
someone means. A schedule whose instants all lie outside the run's window
already fires nothing (spec §13.2). Events with no instants inside the window
are reported as informational notices (`Severity::Info`), grouped by declared
event name so an indexed family with many empty strata emits one notice rather
than one per stratum.

### Occurrences on one step

Three things are distinct: the event, which is the action; an occurrence, which
is one requested instant of that action; and the time the backend applies it. On
a continuous-time backend an occurrence is applied at its instant (with times
within `EFFECT_EPS` treated as one instant). On the discrete-time backend it is
applied at the end of the nearest step, including the shortened-last-step rule
at `t_end` (`grid_key` in `rust/crates/sim/src/effect_plan.rs`, spec §13.2).

Today, two occurrences of one schedule that land on the same step are applied
once: `at [2.3, 2.4]` with a one-day step fires once, at 2 (spec §13.2). Two
events are separate, so `a : … at [2.3]` and `b : … at [2.4]` both fire. A
family with one member per date is many events, and one event with a list of
dates is one. Replacing the first with the second would therefore change a
model's result wherever two dates share a step, with no message.

The rule: **two in-window occurrences of one schedule that would be applied at
the same time are refused**, naming the event, the two instants and the time
they share. On the discrete-time backend (`FireClock::Grid`) that is two
in-window instants mapped to the same step by `grid_key(t, t_start, dt, t_end)`,
including exact duplicates (`t1 == t2`); on a continuous-time backend
(`FireClock::Exact`), two in-window instants within `EFFECT_EPS` of each other.
Because the check uses the exact same window and snapping rules as
`EffectPlan::build`, validation and execution cannot disagree, and dates outside
`[t_start, t_end]` in a multi-year calendar file do not block a shorter run. The
check runs inside `EffectPlan::build` (covering every forward backend and
inference path with no edits to high-risk backend files) and in fit pre-flight
(`gate_run_method_against_model`). With it, one event with a list of dates and a
family with one member per date either give the same result or the list form is
refused.

The check covers instants known once the run's files are bound: those written as
constants and those read from tables — both list tables (`at summer_start`) and
constant scalar table lookups (`at [start[p]]`, which fold into `AtTimes` at
compile time for inline/`read()` tables and in `bind` for `external()` tables).
In a mixed schedule that contains both constant entries and parameter-dependent
entries (such as `at [2.3, 2.4, campaign_day]`), the constant entries are still
checked against each other and refused if they collide. Collisions involving a
parameter-dependent entry remain legacy deduplication behavior because a fit has
no point at which it checks a schedule against each proposed vector
(`validate_schedule`, `rust/crates/sim/src/compiled_model.rs`); establishing
uniform resolved-schedule validation across all parameter proposals is tracked
as a follow-up (section 8).

### Forecast provenance

On this branch, externally bound schedules are treated as planned/model
schedules (matching existing `events {}` / `interventions {}` and scalar
`external()` tables): `camdl predict` replays the fitted model's stored tables
from `[data.tables]` and does not replace a fitted model's external schedule,
and scenario arms already check snapped fire times against the forecast origin
via `forecast_arms::first_fire` (`earliest_grid_instant`). So that lowering
`AtUnbound` into `AtTimes` does not erase where a schedule came from, each
`Intervention` preserves an optional `schedule_sources: Vec<String>` listing the
external input name(s) that contributed to its schedule (omitted when empty).
Full ex-ante/ex-post forecast provenance gating for externally bound schedules
(analogous to `--covariate` and `--design-provenance`) is tracked as a follow-up
(section 8).

## 6. Types and stages

### The IR

Today the two sources carry different information
(`rust/crates/ir/src/table.rs`): a compiled-in table is a flat vector with no
shape, a run-time table has a shape of level counts with no names, and the cell
kind is an optional string the runtime does not read.

```rust
// before
pub enum TableSource {
    Inline   { values: Vec<Expr> },
    External { external: String, shape: Vec<TableAxis> },
}
pub struct TableAxis { pub dim: String, pub levels: usize }
pub struct Table { pub name: String, pub source: TableSource,
                   pub out_of_bounds: OobPolicy, pub cell_kind: Option<String> }
```

```rust
// after
pub struct Table {
    pub name:   String,
    pub axes:   Vec<TableAxis>,
    /// Shared value-kind enum (`ir::parameter::ParamKind`, also used by
    /// parameters, constants and observation columns; renaming it to
    /// `ValueKind` is a separate cleanup).
    pub kind:   ParamKind,
    pub values: TableValues,
    pub out_of_bounds: OobPolicy,
}
pub struct TableAxis { pub label: String, pub dim: String, pub levels: Vec<String> }

pub enum TableValues {
    /// One value per cell, row-major.
    Scalars(Vec<Expr>),
    /// A list per cell: cell `i` is `values[offsets[i]..offsets[i + 1]]`.
    Lists { offsets: Vec<usize>, values: Vec<Expr> },
    /// Read when the model is run; `bind` replaces this with one of the above.
    External(ExternalTable),
}
pub struct ExternalTable {
    pub external: String,
    pub cell:     CellCount,            // One | Many
    /// Stored in the table's declared unit (same scale as the file's cells;
    /// range-checked at compile time, scaled by `scale` when filling missing
    /// cells in `bind`; an `instant` date default is resolved to model time
    /// with `scale = 1.0`).
    pub default:  Option<TableDefault>, // Value(f64) | EmptyList
    pub scale:    f64,
    /// Unread column headers explicitly acknowledged with `ignore = [...]`
    /// when a column shares a name with a declared dimension not on this table.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignore:   Vec<String>,
    /// All declared dimension names of the model (stratifying and
    /// non-stratifying) for the unread dimension-column check at bind time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared_dimensions: Vec<String>,
}
```

Whether a table holds one value or a list per cell is which variant its values
are, so the declared shape and the stored data cannot disagree. A one-value
table stays one flat vector, as now. `TableAxis` holds `{ label, dim }` without
duplicating level lists: the ordered levels of every declared dimension already
live once in `model.model_structure.dimensions`, which `bind` also reads to
enforce section 4's unread dimension-column refusal. The IR validators
(`rust/crates/ir/src/validate.rs` and `ocaml/lib/ir/validate.ml`) enforce:

- every axis `dim` exists in `model_structure.dimensions` (when present);
- axis labels are unique and no axis label equals `table.name`;
- expected cell count is computed with checked multiplication (`checked_mul`),
  with zero axes yielding 1 cell (so an unindexed list has
  `offsets.len() == 2`);
- `Scalars` has length equal to the expected cell count;
- `Lists` has `offsets.len() == cell_count + 1`, `offsets[0] == 0`, `offsets`
  non-decreasing, and `*offsets.last() == values.len()`;
- `External`: `scale` is finite and strictly positive (`> 0.0`); `default`
  matches cardinality (`Value` only with `One`; `EmptyList` only with `Many` and
  `!axes.is_empty()`) and `kind` range (finite, `>= 0.0` for nonnegative kinds,
  `[0.0, 1.0]` for `Probability`); `ignore` names no axis label and not
  `table.name`;
- no `TableLookup` targets a `Lists` table or an `External` table with
  `CellCount::Many`;
- every `AtUnbound` `ScheduleEntry::List` targets a table with
  `kind == ParamKind::Instant`, list storage (`Lists` or
  `External { cell: Many }`), and `cell < cell_count`.

`out_of_bounds` is unchanged and applies to a lookup by index.

`Intervention` also carries an optional
`#[serde(default, skip_serializing_if = "Vec::is_empty")] pub schedule_sources: Vec<String>`
listing the external input name(s) that contributed to its schedule, populated
at compile time when emitting `AtUnbound` and preserved when `bind` rewrites
`AtUnbound` into `AtTimes` or `AtTimesExpr`.

A schedule gains one variant, for a schedule that depends on an external table
(either a list table via `ScheduleEntry::List`, or a scalar table lookup via
`ScheduleEntry::Time` so constant scalar lookups also fold into `AtTimes` in
`bind`):

```rust
// before
pub enum InterventionSchedule { AtTimes(Vec<f64>), AtTimesExpr(Vec<Expr>), Recurring(RecurringSchedule) }

// after
pub enum InterventionSchedule {
    AtTimes(Vec<f64>),
    AtTimesExpr(Vec<Expr>),
    Recurring(RecurringSchedule),
    /// An `at` list with an entry that reads an external table (list or scalar).
    /// `bind` replaces this with `AtTimes` (if every entry resolves to a
    /// constant) or `AtTimesExpr`; `CompiledModel::new` refuses one that
    /// reaches it.
    AtUnbound(Vec<ScheduleEntry>),
}
pub enum ScheduleEntry {
    Time(Expr),
    /// Every instant of one cell of a list table: `summer_start`, `campaigns[p]`.
    List { table: String, cell: usize },
}
```

This is the pattern the IR already has for an external table and an external
forcing: a variant that names what will be bound, which `bind` replaces and the
simulator never sees. A schedule over a list or constant scalar table the
compiler has read (`read(...)` or written in the model) is expanded/folded by
the compiler into `AtTimes` (or `AtTimesExpr` when another entry reads a
parameter).

`AtTimes` and `AtTimesExpr` are left as they are. Folding the two into one
variant would be tidier and touches about 120 Rust files that construct or match
them, most of them tests, so it is a separate change.

### The stages

Expanding a schedule and evaluating its times are separate steps.

```
model.camdl ──camdlc──▶ IR                  types, dimensions, families, model structure;
                         │                  read("…") tables hold their values here
                         ▼
                 bind(--table NAME=FILE)    reads each External table with the one long-format
                         │                  reader; checks columns, levels, kinds, ranges
                         ▼
                 expand schedules           each AtUnbound schedule becomes AtTimes or
                         │                  AtTimesExpr, one time per instant of its lists
                         ▼
                 CompiledModel::new         no External table and no AtUnbound schedule remains
                         ▼
                 start of run, and a        two constant times of one schedule that would be
                 fit's pre-flight           applied together are refused (section 5)
                         ▼
                 per parameter vector       entries that read a parameter are evaluated, as now
```

A list's length is unknown until `bind`, and nothing structural depends on it:
the compartments, transitions, parameters and the number of events are fixed
when the model is compiled. `bind` is the existing function
(`rust/crates/cli/src/external_inputs.rs`), which already replaces each external
table and forcing before the model is built and already holds the bound bytes
for run identity. Evaluating a parameter-dependent time for each parameter
vector is the existing `resolve_fire_times`.

### Two readers, one behaviour

Two programs read the long format: `camdlc` for `read()`, in OCaml, and `bind`
for `external()`, in Rust. A shared set of fixture files, each with its expected
values or its expected refusal, is run through both, and the two must agree on
every one, supplemented by generated differential test cases spanning valid and
malformed CSV/TSV inputs. The set covers what loads and what is refused: an
unknown level, a repeated header, a leading UTF-8 BOM, CRLF endings, trailing
blank TSV cells, short/long rows, a missing cell with and without a default, a
repeated key, a blank value, a non-finite value (before and after scaling), a
value outside its kind's range, each unit conversion, an ISO date in each kind
of cell (including dates before `origin`, leap years, and all four model time
units), a table with a repeated dimension and its columns in either order,
scalar row-order invariance vs list row-order preservation, a dimension-named
column the table does not read (both refused and acknowledged via
`ignore = [...]`), an empty list, and a list per level with a level absent.

## 7. What is refused, and the migration

Every old form is refused with a diagnostic that names its replacement, and each
change has an entry in `docs/language-changes.md`.

| Written                                          | Diagnostic names                                                  |
| ------------------------------------------------ | ----------------------------------------------------------------- |
| `pop : patch : count = …`                        | `pop[patch] : count = …`                                          |
| `fertility : age 'per_year = …`                  | `fertility[age] : rate 'per_year = …`                             |
| `C : age × age 'ratio = …`                       | `C[a: age, b: age] : real 'ratio = …`, with labels to choose      |
| `w : age = …`                                    | `w[age] : positive = …`, or `real`                                |
| `pop, init_sus : patch = read(…)`                | the two declarations, written out                                 |
| `x : count = 5` (no axes, single cell)           | `parameters { }` or `let` (not a table)                           |
| `age[age] : duration 'years = …`                 | axis label colliding with value column name (`age[group: age]`)   |
| `coefs[patch] : real[6] = …`                     | fixed-size table cells not yet supported (`real[]` or dimension)  |
| a `rate` or `duration` table with no unit        | the units for its kind                                            |
| a file whose headers are not the labels and name | the headers the table expects, and those the file has             |
| an `external` file with no header, or JSON       | the long format, with the header the table expects                |
| an ISO date in a `duration` cell                 | that a duration is a length; `instant` for a date                 |
| mismatched `default` (`[]` on scalar, etc.)      | the default form valid for the table's cell count                 |
| `summer_start[3]`, `[i in summer_start]`         | what a list can be used for                                       |
| two listed times of one schedule on one step     | the event, both instants, and the shared step/instant (was §13.2) |

A table written in the model over a repeated dimension needs no labels to be
read, since it has no file; the labels are required all the same, so that a
lookup can be written by label.

Error codes are assigned from the free list when each stage is implemented.

## 8. Implementation

The work is three stages developed sequentially on one branch and landing on
`main` together, under one `ir/VERSION` bump and one atomic update to `ir`,
`declared` (`TableDecl` and `Schedule`, pre-1.0 atomic rename), `diff`, and
goldens (`.claude/rules/ir-schema.md`). The maintainer confirms the `ir/VERSION`
bump before editing `ir/`, `ocaml/lib/ir/`, or `rust/crates/ir/src/`. `main`
then sees one schema change and existing runs are re-keyed once.

No stage needs an edit to a high-risk inference file (`CLAUDE.md`, "Stakes"). A
schedule's times are resolved in `rust/crates/sim/src/compiled_model.rs` and
checked in `effect_plan.rs` (`EffectPlan::build`) and fit pre-flight
(`rust/crates/cli/src/fit/mod.rs`) before any backend steps. An implementer who
finds a change is needed in one of the listed files stops and asks.

Each stage follows the repository's rules for a language change: every new
diagnostic has an entry in `docs/dev/warning-catalog.md`, every breaking change
an entry in `docs/language-changes.md`, the spec is edited by hand and never
formatted, and a golden diff is the subject of its own commit.

### Stage 1: the declaration form

What changes for a user: section 3 except lists, and the declaration rows of
section 7's table.

- **Parser and AST** (`ocaml/lib/compiler/parser.mly`, `ast.ml`). `table_decl`
  becomes `NAME[AXIS, ...] : KIND [UNIT] = VALUE`, an axis being `DIM` or
  `LABEL: DIM`. The AST's table declaration holds one name, its axes as
  `(label, dim)` pairs, a kind that is no longer optional, and an optional unit
  beside the kind in place of `TDimUnit` on an axis. Each old form (the `×`
  form, the second colon, several names, a unit with the axes, a 0-axis scalar)
  is parsed far enough to be refused with its replacement.
- **Expander** (`ocaml/lib/compiler/expander.ml`). The unit rules of section 3
  (required on `rate` and `duration`, refused on `count`, `probability` and
  `instant`, a contradiction refused). A label is required when a dimension
  repeats; duplicate axis labels and explicit labels shadowing another declared
  dimension are refused. A table lookup accepts a named index by axis label,
  with the existing errors for an unknown label and for mixing styles (**E332**,
  **E326**). Update the old-syntax hints in `table_backed_knots`.
- **The other readers of a table declaration**: `inspect.ml`, `time_census.ml`,
  `declared_emit.ml` (together with `ocaml/lib/ir/declared.ml`,
  `rust/crates/declared/src/lib.rs`, `rust/crates/declared/tests/fixtures/`, and
  `rust/crates/diff/src/entities.rs`), and the tree-sitter grammar
  (`tree-sitter/`, regenerated with its pinned CLI).
- **Models and docs**: 46 `.camdl` files and 16 Markdown files have a
  `tables { }` block, among them the spec's doc-tested examples.

Done when: every old form in a fixture is refused with its replacement named;
every model in the repository compiles; a transposed named lookup is caught by a
test; `make test` passes.

### Stage 2: one file format

What changes for a user: section 4, the value checks of section 3, and the
remaining file rows of section 7.

- **IR** (`ir/VERSION`, `ir/schema.json`, `ocaml/lib/ir/` including `ir.ml`,
  `serde.ml`, `validate.ml`, `constant_fold.ml`, `autodiff.ml`, `licm.ml`;
  `rust/crates/ir/src/table.rs`, `validate.rs`, `model_hash/`;
  `rust/crates/cli/src/fit/param_surfaces.rs`). The `Table`, `TableAxis`
  (`{ label, dim }`), `ParamKind` and `TableValues` types of section 6, without
  the `Lists` variant's consumers.
- **The compile-time reader** (`expander.ml`, the long-format reader near line
  960). Strip only line endings (`\r\n`/`\n`) before splitting; require every
  data row to match the header column count; refuse duplicate headers. Columns
  matched by header: index columns by axis label, the value column by table
  name. Value and finiteness checks by kind (both file-loaded and inline
  constant cells). Signed numeric and `date(...)` defaults, checked against
  kind. The unread dimension-named-column refusal. An ISO date refused in a
  `duration` cell.
- **The run-time reader** (`rust/crates/cli/src/external_inputs.rs`,
  `rust/crates/cli/src/fit/fitted_model.rs`). `bind` reads an external table
  with a long-format reader that has the rules of the compile-time one (reading
  dimension levels and declared dimension names from
  `model.model_structure.dimensions`), and `parse_table_text`
  (`rust/crates/cli/src/util.rs`) is deleted with its JSON path. The reader
  shares its line, header and date handling with `read_series`, which reads
  external forcings today.
- **The conformance fixtures** of section 6, run through both readers.
- **Notices**: `Severity::Info` notice per bound file naming the columns read
  and those left unread.
- **Docs**: spec §6, `docs/fit-toml.md` and the `--table` text in
  `docs/commands.md`.

Done when: one fixture file bound with `external` and compiled in with `read`
gives identical table values; every refusal in the conformance set is refused by
both readers with the same named cause; a file with its rows reordered gives the
same table.

### Stage 3: lists and schedules

What changes for a user: lists (section 3) and schedules (section 5).

- **Compiler**. The `kind[]` cell; a list read from a file, written in the model
  (with exact `axes.len() + 1` nesting for jagged per-level lists), and per
  level; `default = []` (and mismatched-default refusals); `at LIST` (for
  `transfer`, `add`, and `set`'s `at = LIST`), bare `at date_range(...)`, a list
  as an entry of a written `at` list, and `at campaigns[p]` /
  `at campaigns[patch = p]` inside a family; the refusals of an index, a binder,
  a `table =` forcing, or a `where` guard over a list. Constant scalar and list
  table schedules read by the compiler expand/fold to `AtTimes` (or
  `AtTimesExpr` when another entry reads a parameter); schedules reading an
  external table (list or scalar) are emitted as `AtUnbound`. Update `declared`
  (`Schedule` representation in OCaml/Rust) for list schedules.
- **IR**. `TableValues::Lists`, `CellCount`, `TableDefault`, `AtUnbound` and
  `ScheduleEntry`, with their validation (`ocaml/lib/ir/validate.ml`,
  `rust/crates/ir/src/validate.rs`), model hash, and consumers
  (`rust/crates/cli/src/fit/contrasts.rs`'s `intervention_earliest_fire`).
- **Run time**. `bind` fills list tables and expands/folds each `AtUnbound` into
  `AtTimes` or `AtTimesExpr`; `CompiledModel::new` refuses one that remains. The
  in-window collision check for `AtTimes` (using `grid_key` on `Grid` and
  `EFFECT_EPS` on `Exact`, refusing exact duplicates on both clocks) runs in
  `EffectPlan::build` (covering every backend and inference path without editing
  any high-risk file) and in fit pre-flight (`gate_run_method_against_model`).
  Empty-window events emit grouped `Severity::Info` notices by declared event
  name.
- **Tests across the matrix** (`.claude/rules/sim-and-inference.md`). A model
  with one event over a list is compared with the same model written as a family
  with one member per date, on chain-binomial, Gillespie and ODE in simulation,
  and under each inference method that steps a backend. The London model's shape
  (four transfers at fifteen dates a year apart) is one such fixture, with its
  list bound at run time, compiled in, and written in the model. Named indexing
  is tested in both label orders on an asymmetric matrix. Empty schedules are
  tested across simulation, fitted-model serialization, `camdl inspect`,
  contrasts, and `camdl predict`.
- **Docs**: spec §6, §13.2 and §13.3; `docs/language-changes.md` (including the
  §13.2 same-step schedule refusal); the user guide's interventions section.

Done when: the list form and the family form give byte-identical trajectories on
controlled fixtures where firing order and RNG consumption are preserved (such
as the London fixture) and match semantically elsewhere across the matrix; a
fixture with two in-window dates on one step (or within `EFFECT_EPS` on a
continuous backend) — including constant entries inside a mixed schedule — is
refused at the start of a run and at a fit's pre-flight, naming the event and
both dates; an empty list runs and fires nothing across simulate/inspect/
contrast/predict; a level with no rows is refused without `default = []`;
`make test` passes with one atomic `ir/VERSION` + `declared` + golden update.

### What follows in other proposals

Eight things have design of their own:

- **Forcings read tables.** An `interpolated` forcing has four sources today
  (section 10, item 4). With lists, its times and values can be two tables from
  one file, aligned by the row guarantees of section 4, and its private file
  reader, its run-time IR variant and `time_dim` can go.
- **Other places that take a list**: `piecewise` breakpoints and values, spline
  coefficients, an output's `at`. The fixed-size cell (`real[6]`) and an index
  by position arrive with the spline consumer.
- **Uniform resolved-schedule collision validation** across parameter-dependent
  schedules under a fit (section 5).
- **Runtime range checking for parameter-expression table cells** (section 3).
- **Ex-ante/ex-post forecast provenance gating** for externally bound schedules,
  reading `Intervention::schedule_sources` (section 5).
- **Typed bound vs unbound IR phase separation** (`UnboundModel` → `BoundModel`)
  once external tables, forcings, and schedules justify a dedicated refactor.
- **Renaming `ParamKind` to `ValueKind`** across `declared` and `ir` (a separate
  cleanup once this branch lands).
- **Dimension levels at run time** stay out. A dimension fixes the model's
  structure and is read when the model is compiled.

## 9. Decisions and alternatives

The maintainer decided five questions in Rally Review on 2026-11-30, one in
conversation on 2026-11-30, and six implementation/schema questions on
2026-12-01. Each is stated as a rule in the section named; the alternatives are
below.

| Question                                        | Decided                                                                     | Section |
| ----------------------------------------------- | --------------------------------------------------------------------------- | ------- |
| The declaration form                            | index on the name, a list as `kind[]`                                       | 3       |
| How an axis is labelled                         | `label: dimension`                                                          | 3       |
| Where a unit goes                               | after the kind; required on a rate or duration                              | 3       |
| Whether a kind checks values                    | yes, for constant cells and `default` (expression cells deferred)           | 3       |
| How a file's columns are matched                | by header name, with no mapping block                                       | 4       |
| Unread column named after a declared dimension  | hard error by default, with `ignore = ["col"]` opt-out on `read`/`external` | 4       |
| Two times of one schedule on one step           | the run is refused (including constant entries in mixed schedules)          | 5       |
| Staging across `ir` and `declared` schemas      | all three stages on one branch; one `ir/VERSION` + `declared` + golden bump | 8       |
| IR type for `Table.kind`                        | reuse `ParamKind` (defer `ValueKind` rename to a separate cleanup)          | 6       |
| Where axis levels live in IR                    | `TableAxis` holds `{ label, dim }`; levels come from `model_structure`      | 6       |
| Window & tolerance of schedule collision checks | in-window `[t_start, t_end]` via `EffectPlan` (`grid_key` / `EFFECT_EPS`)   | 5       |
| Constant scalar table lookups in `at [...]`     | fold to `AtTimes` (at compile time and in `bind`), matching list schedules  | 5, 6    |

### The declaration form

Three forms were written out for every case a modeller meets. The second is the
one adopted.

**Today's form, extended with a word for lists.**

```camdl
tables {
  ifr          : age : probability      = [0.001, 0.02]                 #  1 value per level, inline
  C_age        : age × age 'ratio       = [[12.0, 4.0], [4.0, 8.0]]     #  2 matrix, inline
  fertility    : age 'per_year          = [0.0, 0.04]                   #  3 with a unit
  w            : age                    = [1.0, 0.5]                    #  4 no kind, no unit
  pop          : patch : count          = read("data/lga_pop.tsv")      #  5 value per level, file
  start        : patch : instant        = read("data/start.tsv")        #  6 date per level, file
  distances    : patch × patch          = read("data/lga_dist.tsv", default = 0.0)   #  7 sparse matrix
  pop, init_sus : patch                 = read("data/demographics.tsv") #  8 two columns, one file
  contact      : patch × patch          = external("contact")           #  9 bound at run time
  sia_rounds   : rows : instant         = [date("1955-03-01"), date("1955-09-01")]   # 10 list, inline
  summer_start : rows : instant         = read("data/summer.tsv")       # 11 list, file
  summer_start : rows : instant         = external("calendar")          # 12 list, run time
  campaigns    : patch × rows : instant = external("campaigns")         # 13 list per patch
}
```

`*` cannot stand for the list axis here, because `age * age` is already the
ASCII spelling of `age × age`. A list per patch (13) reads as a rectangular
table with a second axis, which it is not. The two colons separate three things
with nothing to say which is the index.

**Index on the name, the list as `kind[]` (adopted).**

```camdl
tables {
  ifr[age]                          : probability    = [0.001, 0.02]                 #  1
  C_age[a: age, b: age]             : real 'ratio    = [[12.0, 4.0], [4.0, 8.0]]     #  2
  fertility[age]                    : rate 'per_year = [0.0, 0.04]                   #  3
  w[age]                            : positive       = [1.0, 0.5]                    #  4
  pop[patch]                        : count          = read("data/lga_pop.tsv")      #  5
  start[patch]                      : instant        = read("data/start.tsv")        #  6
  distances[src: patch, dst: patch] : positive       = read("data/lga_dist.tsv", default = 0.0)   #  7
  pop[patch]                        : count          = read("data/demographics.tsv") #  8
  init_sus[patch]                   : probability    = read("data/demographics.tsv") #  8
  contact[src: patch, dst: patch]   : real 'ratio    = external("contact")           #  9
  sia_rounds                        : instant[]      = [date("1955-03-01"), date("1955-09-01")]   # 10
  summer_start                      : instant[]      = read("data/summer.tsv")       # 11
  summer_start                      : instant[]      = external("calendar")          # 12
  campaigns[patch]                  : instant[]      = external("campaigns", default = [])        # 13
}
```

**Index on the name, the list as an unnamed axis.**

```camdl
tables {
  sia_rounds[*]       : instant = [date("1955-03-01"), date("1955-09-01")]   # 10
  summer_start[*]     : instant = read("data/summer.tsv")                    # 11
  summer_start[*]     : instant = external("calendar")                       # 12
  campaigns[patch, *] : instant = external("campaigns")                      # 13
}
```

This differs from the adopted form only in cases 10 to 13. It keeps every cell a
single value. `campaigns[patch, *]` does not say whether every patch has the
same number of campaigns, and it parts from the parameter notation
`b[province] : real[6]`, where the size is on the kind.

### Naming an axis

`mobility[src in patch, dst in patch]` uses the binder's words. Everywhere else
`x in dim` introduces a variable that the body then uses, and a table
declaration has no body. `mobility[src = patch, dst = patch]` borrows the named
index, where the right side is a level, a value; in a declaration the right side
is a dimension, a type, so the symbol would carry two meanings.

### Placing the unit

```camdl
# the cell is a kind or a unit, never both
fertility[age]  : 'per_year  = [0.0, 0.04]
C_age[age, age] : 'ratio     = [[12.0, 4.0], [4.0, 8.0]]
start[patch]    : instant    = read("data/start.tsv")

# the unit belongs to the data, not the declaration
fertility[age]  : rate       = [0.0 'per_year, 0.04 'per_year]
age_dur[age]    : duration   = read("data/age_dur.tsv", unit = 'years)
```

The first makes the position after the colon hold a kind on one table and a unit
on the next. The second separates the two ideas fully and is the longest for a
table written in the model, where every value repeats its unit.

### Matching columns

**By position, as `read()` does today.** The index columns come first, in
declaration order, then the value columns in name order (spec §6.2, §6.4). It
cannot read a list from a file with a label column, since with no index columns
every column is a value, and it lets a file with its value columns in another
order load without complaint.

**A `columns { }` block mapping each header to what it supplies**, as an
observation stream has. With axis labels it has nothing left to do except rename
a value column, and two axes of one dimension listed in a block are told apart
only by the order of its lines.

## 10. Issues in the current design

Each item was checked against the code or the spec in this repository at
`907e8b53c`; none was executed.

1. **A list of times cannot be declared.** A table has at least one dimension
   (`read()` with none is **E222**, spec §6). A model that needs "these dates"
   declares a dimension to count them. The spec's own example does this with
   `round` (`sia_day : patch × round`, §13.3), and an `interpolated` forcing's
   `time_dim` does it with `week` (§7).

2. **A schedule cannot take a table.** An `at` list entry reads one cell, so a
   table of 15 dates needs a family of 15 events per action. The London model
   expands to 60 events for four actions.

3. **`read()` and `external()` read different files.** `read()` takes labelled
   long format with ISO dates, parsed in `camdlc`
   (`ocaml/lib/compiler/expander.ml`, near line 960). `external()` takes bare
   numbers in row-major order or a JSON array, parsed by `parse_table_text`
   (`rust/crates/cli/src/util.rs:2296`), and checks only how many numbers the
   file holds, because the IR carries level counts and not names. A run-time
   file with its rows reordered loads and gives different model inputs.

4. **Each feature that needs a file has its own reader.** A table has `read` and
   `external`. A dimension has `read(path, column = …)`. An `interpolated`
   forcing has `data = "path"` with `time_col`, `value_col` and `key_col`, and
   `data = external("NAME")` with its own IR type (`InterpSource::External`,
   `rust/crates/ir/src/time_func.rs:48`), beside `TableSource::External`.
   Observations have `columns { }`.

5. **The declaration is hard to read.** `start : patch : instant` uses one colon
   to separate the name from its index and another to separate the index from
   the cell kind, and the unit sits with the index (`age 'years`). A parameter
   over the same dimension is `N[patch] : positive`. Nothing in
   `start : patch : instant` says which part is the index and which the type.

6. **Columns are matched by position.** The reader checks the index columns'
   headers against the dimension names (reordered is **E216**, renamed is
   **W201**) and reads the value columns by position. I found no comparison of a
   value column's header with its table's name, so `init_sus, pop : patch`
   against a file whose columns are `pop` then `init_sus` would exchange the two
   tables. This is read from the code and was not run.

7. **Two axes of one dimension cannot be told apart.** `C : patch × patch` is
   indexed by position in its file and in every lookup. A file with its two
   index columns exchanged, or a lookup written `C[q, p]` for `C[p, q]`, gives
   the transposed matrix with no message. The spec states the same hazard for
   compartments and gives the named index as its repair (§1, §5.1).

8. **A table's unit is optional and its kind checks nothing.** A rate table with
   no unit is taken to be in the model's time unit. The runtime does not read a
   table's kind (`rust/crates/ir/src/table.rs`, the `cell_kind` field) and the
   dimension checker uses it for the dimension only (`ocaml/lib/ir/dimcheck.ml`,
   near line 428), so a value outside its kind's range loads.

9. **Two listed times on one step fire once.** `at [2.3, 2.4]` with a one-day
   step applies its action once (spec §13.2), while the same two times on two
   events apply it twice.

10. **A `timepoints {}` block is accepted and has no effect.** Its entries are
    checked and then dropped, and a reference to one is **E100** (spec §14). It
    is outside this proposal, and it is a named place where a model can declare
    something the compiler discards.
