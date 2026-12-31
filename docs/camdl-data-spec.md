# camdl Data Model

How external data enters a `.camdl` model, how TSV/CSV columns map to DSL tables
and forcings, how dimensions are derived from data, and how observation files
are read.

---

## Long-format data

All table data in camdl — whether compiled in with `read("path")` or bound at
run time with `external("NAME")` — uses one **long-format** TSV/CSV format: one
row per value, with a header row naming each column. Columns are either **index
columns** (keys into dimensions, matched by axis label) or **value columns**
(matched by table name), plus any extra metadata columns.

Each row is one fact. Each column has one role. Switching a table between
`read("path")` and `external("NAME")` changes one word in the model and nothing
in the file.

**Example: population by district**

```tsv
patch	pop
kano_dala	485000
borno_maiduguri	345000
borno_gwoza	78000
```

One index column (`patch`), one value column (`pop`). Each row says: "the
population of this patch is this number."

**Example: spatial adjacency**

```tsv
src	dst	adj
kano_dala	borno_maiduguri	0.10
kano_dala	kano_fagge	0.15
borno_maiduguri	kano_dala	0.10
```

Two index columns (`src`, `dst`), one value column (`adj`). Pairs not listed
have weight 0 via `default = 0.0` (sparse — most patches aren't adjacent).

**Example: ragged campaign dates per patch (list table)**

```tsv
patch	campaigns
kano_dala	2025-03-01
kano_dala	2025-09-01
borno_maiduguri	2025-04-15
```

One index column (`patch`), one value column (`campaigns`). A list table
(`campaigns[patch] : instant[]`) collects 0 to N rows per key in file order.
Kano has 2 dates, Borno has 1, and patches with no rows get `[]` when declared
with `default = []`.

**Example: SIA campaign records with per-event coverage**

```tsv
patch	day	sia_cov
kano_dala	180	0.82
kano_dala	365	0.75
kano_dala	540	0.71
borno_maiduguri	182	0.68
borno_maiduguri	370	0.55
borno_gwoza	190	0.45
```

Two index columns (`patch`, `day`), one value column (`sia_cov`). Patches with
no campaign on a given day take `default = 0.0`.

---

## Table declarations and header matching

A table declaration specifies its axes (with optional axis labels), its cell
kind, any required or optional unit, whether each cell holds one value or a list
(`[]`), and where the data comes from:

```camdl
NAME[AXIS, ...] : KIND [UNIT]? ([]?) = read("file.tsv")
NAME[AXIS, ...] : KIND [UNIT]? ([]?) = external("NAME")
NAME            : KIND [UNIT]? []    = external("NAME")   # unindexed list
```

Columns in the file are matched **strictly by header name**, in any column
order:

- Each **index column** is matched to an axis by its **axis label** (the
  dimension name by default, or `label` when declared as `label: dim`).
- The **value column** is matched to the **table's name**.

Nothing is matched by position.

```camdl
tables {
  pop[patch] : count = read("data/pop.tsv")
}
```

```
Column "patch" → patch dimension index
Column "pop"   → table value (count >= 0)

kano_dala   485000    → pop[kano_dala] = 485000
borno_gwoza  78000    → pop[borno_gwoza] = 78000
```

When a file uses a different index column name, label the axis in the
declaration:

```camdl
tables {
  pop[lga: patch] : count = read("data/lga_pop.tsv")
}
```

When a table repeats the same dimension on more than one axis, every repeated
axis **must** have a distinct explicit label (`from` and `to` are allowed as
labels):

```camdl
tables {
  adj[src: patch, dst: patch] : positive 'ratio = read("data/adj.tsv", default = 0.0)
}
```

```
Column "src" → first patch axis
Column "dst" → second patch axis
Column "adj" → table value

kano_dala   borno_maiduguri   0.10  → adj[src = kano_dala, dst = borno_maiduguri] = 0.10
```

Because columns match by header name, `dst  src  adj` and `src  dst  adj` read
the exact same matrix without silent transposition.

### Cell kinds, units, and value validation

Every table declares one of the seven cell kinds: `count`, `rate`,
`probability`, `duration`, `instant`, `positive`, or `real`.

- **Units:** `rate` requires a per-time unit (`'per_day`, `'per_week`,
  `'per_month`, `'per_year`); `duration` requires a duration unit (`'days`,
  `'weeks`, `'months`, `'years`); `positive` and `real` take an optional unit;
  `count`, `probability`, and `instant` take no unit. Values read from files are
  converted from the declared unit to the model's `time_unit`.
- **Range checks:** every numeric cell (and `default`) is checked for finiteness
  (both as written and after unit conversion) and against its kind: `rate`,
  `positive`, `count`, and `duration` must be `>= 0` (0 accepted); `probability`
  must lie in `[0, 1]`; `real` and `instant` accept any finite number.
- **ISO dates:** in a model with `origin = date("YYYY-MM-DD")`, cells of an
  `instant` table (`instant` or `instant[]`) may be ISO dates (`YYYY-MM-DD`),
  converted through `origin` and `time_unit`. An ISO date in a `duration` or any
  other non-`instant` table is refused (a duration is a length of time, not a
  date).

### External tables (`external("NAME")`)

A table declared `external("NAME")` is bound at run time via `--table NAME=FILE`
or `[data.tables] NAME = "FILE"` in `fit.toml`. It uses the **exact same
long-format TSV/CSV reader** as `read("path")`:

- header row matching axis labels and table name (headerless numeric files and
  JSON arrays are refused, naming the expected headers);
- level names checked against the model's declared dimensions;
- values checked against the declared kind and converted from the declared unit;
- `default = ...` and `ignore = [...]` behave identically to `read(...)`;
- multiple tables may share one external name (`external("demographics")`); the
  bound file is read once and each table extracts its own value column by name.

When external files are bound, camdl emits an informational notice once per
bound file naming the columns read and any columns left unread.

---

## `dimensions {}`: where dimension levels come from

A dimension is a named set of **levels** — the valid values for that index.
`age` has levels `{under5, over5}`. `patch` has levels
`{kano_dala, borno_maiduguri, ...}`.

Levels come from the `dimensions {}` block, which is declared at the top level
of the file. Two forms are supported:

**Inline** — small structural dimensions:

```camdl
dimensions {
  age = [under5, over5]
}
```

**Data-derived** — large or data-driven dimensions read from a file column:

```camdl
dimensions {
  patch = read("data/pop.tsv", column = "patch")
}
```

The `read(file, column = "col")` form reads the named column, collects unique
values in first-occurrence order, and those become the levels of the dimension.
All tables referencing `patch` validate against these derived levels.

After declaring dimensions, `stratify(by = X)` applies them to compartments:

```camdl
dimensions {
  age   = [under5, over5]
  patch = read("data/pop.tsv", column = "patch")
}

stratify(by = age)
stratify(by = patch)

tables {
  pop[patch]                  : count           = read("data/pop.tsv")
  adj[src: patch, dst: patch] : positive 'ratio = read("data/adj.tsv", default = 0.0)
}
```

### Rules

**1. Each dimension is defined exactly once.**

```camdl
# OK: patch defined once, referenced by two tables
dimensions { patch = read("data/pop.tsv", column = "patch") }
tables {
  pop[patch]                  : count           = read("data/pop.tsv")
  adj[src: patch, dst: patch] : positive 'ratio = read("data/adj.tsv", default = 0.0)
}

# ERROR: "dimension 'patch' declared twice in dimensions block"
dimensions {
  patch = read("data/pop.tsv", column = "patch")
  patch = read("data/pop2.tsv", column = "patch")
}
```

**2. Validation is exhaustive and strict.**

When a table references a known dimension, camdl checks every index cell against
the dimension's known levels:

- File value not in dimension → **error** (**E207**):
  `"'kano_dala_north' in column 'src' (row 4) of adj.tsv is not a valid 'patch' level"`
- Dimension level not in file → depends on `default`:
  - With `default = 0.0` (one-value table) or `default = []` (indexed list
    table) → missing cells filled with default
  - Without `default` → **error** (**E211**):
    `"adj.tsv has no row for (patch=borno_abadam) of table 'adj'"` (dense —
    every cell must appear)

**3. Dimension levels are valid identifiers.**

If `stratify(by = patch)` appears, the levels from the `dimensions {}` block
become the compartment expansion set. The compiler ensures every level produces
a valid identifier (no spaces, no special characters beyond `_`).

**4. Bare dimension names must already be declared.**

An unknown dimension name in a table axis is **E263** with a suggestion naming
the declared dimensions.

**5. Inline `[...]` and `read(...)` are mutually exclusive for the same dim.**

```camdl
# OK: inline levels
dimensions { age = [under5, over5] }

# OK: data-derived levels
dimensions { patch = read("data/pop.tsv", column = "patch") }

# ERROR (E212): dimension declared twice
```

---

## Two ways to specify dimensions

| Source           | Declaration                                                           | Stratifies compartments? | Levels from |
| ---------------- | --------------------------------------------------------------------- | ------------------------ | ----------- |
| Inline           | `dimensions { age = [under5, over5] }` + `stratify(by = age)`         | yes                      | inline list |
| Data, stratified | `dimensions { patch = read(f, column="c") }` + `stratify(by = patch)` | yes                      | file column |
| Data, index-only | `dimensions { sia_time = read(f, column="c") }` (no `stratify`)       | no                       | file column |

All three produce the same thing internally: a named set of levels. They differ
in: (a) whether the dimension stratifies compartments, and (b) where the levels
come from.

`stratify(by = X)` declares the role: "this dimension applies to compartments."
The `dimensions {}` block provides the membership. Role and membership are
orthogonal — you can declare a dimension from data without stratifying (e.g.,
`sia_time = read(...)` with no `stratify`), or stratify with inline levels.

---

## Multiple tables from one file

When a file holds several value columns, declare one table per column, each with
its own cell kind and unit:

```camdl
tables {
  pop[patch]       : count       = read("data/demographics.tsv")
  sex_ratio[patch] : probability = read("data/demographics.tsv")
}
```

```tsv
patch	pop	sex_ratio
kano_dala	485000	0.51
borno_maiduguri	345000	0.49
```

Each declaration reads its own value column by header name (`pop` and
`sex_ratio`), ignoring the other value column: `pop[kano_dala] = 485000`,
`sex_ratio[kano_dala] = 0.51`. The same pattern works with
`external("demographics")`.

---

## Unread columns and `ignore`

A file may contain extra metadata columns that no table reads, such as a `year`
label column in a calendar file:

```tsv
year	summer_start
1950	1950-04-20
1951	1951-04-05
```

```camdl
tables {
  summer_start : instant[] = external("calendar")
}
```

One case is refused by default (**E383**): an unread column whose header matches
the name of any **declared dimension** not on that table. For example, if the
model declares a `patch` dimension and `calendar.tsv` has a `patch` column,
reading it into an unindexed `summer_start : instant[]` would silently collapse
every patch's dates into one list. To acknowledge that a dimension-named column
is genuinely metadata, pass `ignore = [...]`:

```camdl
tables {
  summer_start : instant[] = external("calendar", ignore = ["year"])
}
```

An `ignore` entry that is not present in the file, or that names one of the
table's axis or value columns, is refused (**E383**) so stale ignores cannot
hide mistakes.

---

## List tables (`kind[]`), sparsity, and defaults

A one-value table (`kind`) holds exactly one value per key; a duplicate key in
the file is refused (**E208**). A list table (`kind[]`) holds 0 to N values per
key, collected in **file order** (never sorted):

- **Unindexed list** (`summer_start : instant[]`): no index columns; reads its
  value column row by row. A header with no data rows yields the empty list
  `[]`, and `default` is refused (**E384**).
- **Indexed list** (`campaigns[patch] : instant[]`): one list per key; lists may
  differ in length across levels. Missing keys are refused (**E211**) unless
  `default = []` is given.

```camdl
tables {
  adj[src: patch, dst: patch]        : positive 'ratio = read("data/adj.tsv", default = 0.0)
  sia_cov[patch, day: sia_time]      : probability     = read("data/sia.tsv", default = 0.0)
  campaigns[patch]                   : instant[]       = external("campaigns", default = [])
  summer_start                       : instant[]       = external("calendar")
}
```

| Table form                       | Duplicate key in file   | Missing key in file                         | Allowed `default`                                                                  |
| -------------------------------- | ----------------------- | ------------------------------------------- | ---------------------------------------------------------------------------------- |
| One-value (`[axes] : kind`)      | refused (**E208**)      | refused (**E211**) unless `default = VALUE` | signed constant number (in the table's unit) or `date("YYYY-MM-DD")` for `instant` |
| Indexed list (`[axes] : kind[]`) | collected in file order | refused (**E211**) unless `default = []`    | `default = []` only                                                                |
| Unindexed list (`: kind[]`)      | collected in file order | header with no rows yields `[]`             | none (**E384**)                                                                    |

Passing `default = []` on a one-value table, a numeric `default` on a list
table, or any `default` on an unindexed list is **E384**.

---

## SIA campaigns: list schedules and per-event coverage

Two patterns handle campaign schedules depending on whether coverage varies per
event:

**1. Ragged campaign dates with shared or per-patch coverage (`instant[]`):**
when every round in patch `p` uses the patch's coverage `cov[p]`, store the
dates directly as an indexed `instant[]` list table — no round dimension needed:

```tsv
patch	campaigns
kano_dala	2025-03-01
kano_dala	2025-09-01
borno_maiduguri	2025-04-15
```

```camdl
tables {
  campaigns[patch] : instant[]   = external("campaigns", default = [])
  cov[patch]       : probability = read("data/cov.tsv")
}

interventions {
  sia[p in patch] : transfer(fraction = vacc_eff * cov[p], from = S[under5, p], to = V[under5, p])
    at campaigns[p]
}
```

Patches with no rows in `campaigns.tsv` receive an empty schedule and never
fire.

**2. Per-event coverage (`patch × sia_time`):** when each `(patch, day)` event
has its own coverage value:

```tsv
patch	day	sia_cov
kano_dala	180	0.82
kano_dala	365	0.75
kano_dala	540	0.71
borno_maiduguri	182	0.68
borno_maiduguri	370	0.55
borno_gwoza	190	0.45
```

```camdl
dimensions {
  sia_time = read("data/sia.tsv", column = "day")
}

tables {
  sia_cov[patch, day: sia_time] : probability = read("data/sia.tsv", default = 0.0)
}

interventions {
  sia[p in patch, t in sia_time] : transfer(
    fraction = vacc_eff * sia_cov[p, t],
    from = S[under5, p], to = V[under5, p]
  ) at [t] where sia_cov[p, t] > 0
}
```

The compiler builds the sparse `sia_cov` table, filters out zero-coverage
combinations at compile time with `where sia_cov[p, t] > 0`, and emits one
intervention per nonzero `(patch, day)` row.

**Two campaign data sources.** Routine and outbreak campaigns stay separate
tables and intervention families:

```camdl
dimensions {
  routine_time  = read("data/routine.tsv",  column = "day")
  outbreak_time = read("data/outbreak.tsv", column = "day")
}

tables {
  routine_cov[patch, day: routine_time]   : probability = read("data/routine.tsv",  default = 0.0)
  outbreak_cov[patch, day: outbreak_time] : probability = read("data/outbreak.tsv", default = 0.0)
}

interventions {
  sia_routine[p in patch, t in routine_time] : transfer(
    fraction = vacc_eff * routine_cov[p, t],
    from = S[under5, p], to = V[under5, p]
  ) at [t] where routine_cov[p, t] > 0

  sia_outbreak[p in patch, t in outbreak_time] : transfer(
    fraction = vacc_eff * outbreak_cov[p, t],
    from = S[under5, p], to = V[under5, p]
  ) at [t] where outbreak_cov[p, t] > 0
}

scenarios {
  routine_only  { enable = [sia_routine] }
  full_response { enable = [sia_routine, sia_outbreak] }
}
```

---

## Time: `time_unit` and the interpolation boundary

**What `time_unit` does:** normalizes unit literals and table units at compile
time (and at bind time for `external()` tables). `5 'years` or a
`duration 'years` table cell `5` with `time_unit = 'days` becomes
`5 × 365.25 = 1826.25`. All rate expressions and schedule times are in the
declared time unit after loading.

**Numeric time values:** numeric cells in an `instant` table or a forcing's
`time_col` are in the model's `time_unit`. Rate and duration tables state their
unit explicitly (`rate 'per_year`, `duration 'weeks`) and are converted to
`time_unit` automatically.

**ISO-date cells:** in a model with `origin = date(...)`, an `instant` table
cell (or a forcing's `time_col` / observation time column) may be an ISO date
(`YYYY-MM-DD`), converted to internal time via `origin` + `time_unit`. ISO dates
are accepted on `instant` tables only and refused on `duration` and all other
table kinds (**E209**). See [`docs/dates.md`](dates.md) for the full date rules.

**Where interpolation IS needed: continuous time-varying covariates.**

Climate data, seasonal contact rates, rainfall — these vary continuously but are
measured at discrete intervals. Time-varying covariates use an interpolated
forcing rather than a direct table lookup.

**Per-stratum data-driven forcing: an indexed interpolated time function.**

A forcing indexed by a dimension reads each stratum's own series from a
**long-format** file — one row per `(stratum, time)` — and interpolates it at
runtime. The file has a stratum-id column (`key_col`), a time column, and a
value column:

```
# data/temperature.tsv
patch     week   temp
kano      0      27.1
kano      28     29.8
katsina   0      26.4
katsina   28     28.9
```

```camdl
forcing {
  temperature[p in patch] : interpolated 'ratio {
    data      = "data/temperature.tsv"
    key_col   = "patch"      # the column identifying the stratum
    time_col  = "week"       # numeric time in the model's time_unit, or an ISO date
    value_col = "temp"
    method    = linear   # bare enum: linear | constant | spline
  }
}

transitions {
  infection[p in patch] : S[p] --> I[p]
    @ beta * (1 + alpha * temperature[p]) * S[p] * I[p] / N[p]
}
```

This expands to one interpolated forcing per patch — `temperature_kano`,
`temperature_katsina`, … — each carrying only that patch's rows. At runtime
`temperature[kano]` interpolates the Kano series at the current time `t`. The
stratum a row belongs to is its `key_col` value, matched to the forcing's index
level; the binder name (`p`) and the column name (`patch`) need not coincide,
and a level with no matching rows is a compile error (**E227**), not a silent
zero-forcing.

The file is read by the [rules for table files](#file-format-rules-tables): a
row whose width differs from the header's is **E206**, and a blank or repeated
header name is **E383**.

**Two data sources.** The form above reads its own long-format file (`data = …`,
or `data = external("NAME")` bound at run time). Alternatively the series can
come from a scalar table already in `tables {}` with `table =` and `time_dim =`
(a list table `kind[]` is refused with **E385**):

```camdl
tables {
  temp_data[patch, climate_week] : real 'ratio = read("data/temperature.tsv")
}

forcing {
  temperature[p in patch] : interpolated 'ratio {
    table    = temp_data     # the source table
    time_dim = climate_week  # which dimension is the time axis (its levels are the knot times)
    method   = linear
  }
}
```

The forcing's own index (`[p in patch]`) binds the stratum; `time_dim` names the
time axis; every table dimension must be **either** indexed by the forcing
**or** the `time_dim`. A dimension left unaccounted for is a compile error
(**E229**) that names it — never a silent guess.

---

## Stress test: every epi data type

| Data type                      | Table / forcing declaration                                                 | Notes                                  |
| ------------------------------ | --------------------------------------------------------------------------- | -------------------------------------- |
| Population                     | `pop[patch] : count = read(...)`                                            | dense, `>= 0`                          |
| Population × age               | `pop[patch, age] : count = read(...)`                                       | 2D scalar table                        |
| Contact matrix                 | `C[a: age, b: age] : real 'ratio = read(...)`                               | explicit labels on repeated dim        |
| Spatial adjacency (sparse)     | `adj[src: patch, dst: patch] : positive 'ratio = read(..., default = 0.0)`  | sparse with default                    |
| Calendar dates (unindexed)     | `summer_start : instant[] = external("calendar")`                           | unindexed list, used in `at`           |
| SIA dates (ragged per patch)   | `campaigns[patch] : instant[] = external("campaigns", default = [])`        | ragged list per level                  |
| SIA per-event coverage         | `sia_cov[patch, day: sia_time] : probability = read(..., default = 0.0)`    | `where > 0` filter                     |
| Demographics (multi-column)    | `pop[patch] : count = read(f)` + `sex_ratio[patch] : probability = read(f)` | one table per column                   |
| Seroprevalence                 | `sero[patch, age] : probability = read(...)`                                | checked in `[0, 1]`                    |
| Routine immunization           | `ri[patch, age, ri_month] : probability = read(...)`                        | 3D table                               |
| Genetic distances              | `dist[a: strain, b: strain] : positive = read(...)`                         | explicit labels on repeated dim        |
| Climate / time-varying spatial | `temp[p in patch] : interpolated 'ratio { data = ... }`                     | indexed forcing (long-format `data =`) |
| Case data (for fitting)        | `observations {}`                                                           | separate pipeline (observations block) |

---

## File format rules (tables)

Both `read("path")` (compile time) and `external("NAME")` (run time) enforce the
exact same unquoted delimited long-format rules:

- **Extension determines separator:** `.tsv` is tab-separated, `.csv` is
  comma-separated; any other extension is refused (**E205**).
- **UTF-8 BOM:** a leading UTF-8 BOM (`\u{FEFF}`) on line 1 is stripped.
- **Line endings and whitespace:** only `\r\n` or `\n` is stripped from each
  line — trailing tabs are never stripped, so a trailing blank TSV cell stays a
  blank cell (**E209**) rather than a short row (**E206**). ASCII spaces are
  trimmed around each cell.
- **Unquoted:** quotes are not parsed or escaped; embedded commas or quotes fail
  column-count or value parsing.
- **Blank lines and `#` comments:** whitespace-only lines and lines whose first
  non-space character is `#` are skipped both before the header and among data
  rows.
- **Header row:** the first remaining line is the header (an empty file is
  **E210**). Blank headers and duplicate headers anywhere in the file are
  refused (**E383**). Every expected axis label and the table name must appear
  in the header (**E383**).
- **Row width and order:** every data row must have the same number of columns
  as the header (**E206**). Rows are kept in file order (never sorted), and no
  row is silently dropped.
- **Unread dimension columns:** any unread column whose header matches a
  declared dimension not on the table is refused (**E383**) unless listed in
  `ignore = [...]`; stale or redundant `ignore` entries are also **E383**.
- **Cell validation:** index cells must match declared levels (**E207**); value
  cells must be non-blank, parseable (ISO dates only on `instant` tables with
  `origin`, **E209**), finite before and after unit conversion, and within the
  declared kind's range (**E382**).
- **No headerless or JSON external tables:** external table files must follow
  this long format; headerless numeric files and JSON arrays are refused.

---

## What a row covers: `covers` and the window columns

A date in an observation file does not say what it means. `2026-07-08` is the
day 8 July in a file labelled by the day the count describes, the week 8–14 July
in a week-starting file, and the week 2–8 July in a week-ending one. The same
cell, three different spans. No rule gets all three right, so **an incidence
stream states its period rather than having one inferred from row spacing.**

A stream that reads an _instant_ — a compartment reading, a proportion
`prevalence(of = …, among = …)`, a serosurvey — needs none of this. It has a
time column and nothing else; there is no window to state, and declaring one is
an error.

### Five ways to say it

Four forms take the stream's own time column and a rule. With `D` the label in a
row's time column, and the last column showing `D = 11 July`, seven days:

| you write                             | the row covers        | resolved                              | for                                  |
| ------------------------------------- | --------------------- | ------------------------------------- | ------------------------------------ |
| `covers = day(time)`                  | `[D, D+1 day)`        | `[11 Jul, 12 Jul)`                    | daily counts, labelled by the day    |
| `covers = starting_on(time, 7 'days)` | `[D, D+7 days)`       | `[11 Jul, 18 Jul)`                    | a week labelled by its first day     |
| `covers = ending_on(time, 7 'days)`   | `[D−6 days, D+1 day)` | `[5 Jul, 12 Jul)` — 11th **included** | "week ending D" — ISO/MMWR           |
| `covers = closing_at(time, 7 'days)`  | `[D−7 days, D)`       | `[4 Jul, 11 Jul)` — 11th **excluded** | a label that is the closing boundary |

Every window camdl writes or reads is **half-open**: `[start, stop)` includes
`start` and excludes `stop`. Two consequences make the notation worth reading
carefully. The width is exactly `stop − start`, with no off-by-one to remember,
and two adjacent rows share a boundary value without overlapping — the day
ending one window is the day opening the next, counted once. (Readers coming
from genomics will recognise the convention: a BED interval spans `[start, end)`
for the same two reasons, and `end − start` is likewise the length.[^bed])

[^bed]: UCSC Genome Browser, "BED format",
    <https://genome.ucsc.edu/FAQ/FAQformat.html#format1>.

`ending_on` and `closing_at` are near-synonyms in English and differ by a whole
day; that is why they are adjacent rows with the interval written out. "Week
ending Saturday 11 July" means 11 July is the **last included day**, so the span
runs `[5 Jul, 12 Jul)` — it starts six days _before_ the label and ends one day
_after_ it. That off-by-one is what `ending_on` exists to hide. `closing_at` is
for a file whose label is the instant the window closes, with that instant
itself in the _next_ row's window: the convention of pomp's accumulator
variables (the value at `t[k+1]` is the flow over `(t[k], t[k+1])`), and of
camdl's own `simulate --obs` output, whose row at `t` carries the flow since the
previous row. If your file was made by either, write `closing_at`; if it was
typed from a surveillance bulletin labelled by the day or week it reports on,
write `day`, `starting_on` or `ending_on`.

The fifth form puts both boundaries in the file, one pair per row:

```camdl data-example=ituri-windows preamble=ituri
cases_ituri {
  columns     { onset_from : window_start, onset_stop : window_stop,
                cases_ituri : count }
  projected   = incidence(confirm[ituri])
  cases_ituri ~ neg_binomial(mean = p_report * projected, r = k)
}
```

```tsv data-example=ituri-windows
onset_from	onset_stop	cases_ituri
2026-07-01	2026-07-08	31
2026-07-08	2026-07-15	44
2026-07-15	2026-07-29	96
```

The third row covers a fortnight because publication was suspended for a week.
That is the case with no expression at all under row-spacing inference — the
only way to widen a window was to delete the intervening row, which this
document separately forbids.

### One set of temporal columns, either kind

`columns {}` requires exactly one set of temporal columns. That is either a
`time` column _or_ a `window_start`/`window_stop` pair — never both, and never
half a pair. A stream declaring window columns does not also write `covers =`;
the columns are the declaration.

The **stop is the stream's fit time source**. Everything downstream that asks
"when is this observation" — output rows, `--score-from`, a forecast grid —
reads the closing boundary, so a windowed stream sits on the axis exactly where
an unwindowed one does.

That is a position on the time axis and nothing more. It does **not** say the
observation was _reported_ on that date. camdl has no report-date concept: a
column carries a time, a dimension, a value, or a window boundary, and nothing
else. Reporting delay is a modelled quantity — a delay or convolution term
written into the model and estimated like any other — never something read out
of a file's temporal columns. A row whose window is `[8 Jul, 9 Jul)` is the
count for 8 July whatever date sits in the stop column.

### A width that varies row to row

Some files carry their own width — a `days_covered` column saying how many days
each row actually represents, because publication slipped. That is what the
window columns are for, and the conversion is one subtraction done once where
the file is built. The stream names the two boundary columns and nothing else:

```camdl data-example=varying-width preamble=daily
cases {
  columns   { window_start : window_start, window_stop : window_stop,
              cases : count }
  projected = incidence(infection)
  cases     ~ poisson(rate = rho * projected)
}
```

```tsv data-example=varying-width
window_start	window_stop	cases
2026-07-07	2026-07-08	12
2026-07-08	2026-07-09	9
2026-07-09	2026-07-14	61
```

The last row is a five-day total. Note there is deliberately **no** form that
takes the width as a duration column (`ending_on(time, days_covered)`). It would
say exactly what the two columns above say, and to do so it would need its own
convention about whether the labelled day is included in the count — which is
the off-by-one this whole section exists to remove. One way to state a window,
stated explicitly.

### A gap between rows

The window columns are also the only form that can leave a span **uncovered**.
If the row `2026-07-14 → 2026-07-15` is simply absent from the file above, the
flow over that day belongs to no row and is discarded — nothing is scored
against it, and the next row's bin opens at its own `window_start`. That is the
same reading an `NA` row gets (see the next section): no likelihood term, and
the window is kept.

Under the four uniform forms a gap is refused. Every row's window follows from
its label, so consecutive rows whose windows do not touch can only mean a row is
**missing** — and a missing row is exactly what used to widen the next bin
silently. The error names both windows and the uncovered span between them. Keep
every scheduled row and write the unobserved one as `NA`; if one row genuinely
covers the whole span, state that with the window columns.

Written out, with 9 July simply absent:

```camdl data-example=uniform-gap preamble=daily
cases {
  columns   { time : time, cases : count }
  covers    = day(time)
  projected = incidence(infection)
  cases     ~ poisson(rate = rho * projected)
}
```

```tsv data-example=uniform-gap refused="covered by neither"
time	cases
2026-07-07	12
2026-07-08	9
2026-07-10	14
```

`day(time)` gives those three rows the windows `[7 Jul, 8 Jul)`,
`[8 Jul, 9 Jul)` and `[10 Jul, 11 Jul)`. Nothing covers 9 July, so the load
stops there instead of quietly scoring the last row against two days of flow.

### What this changes for an existing file

Nothing about the file; everything about how it is read. A stream that declared
nothing was scored over `(previous row, this row]` — a window nobody wrote down.
For a file whose label is the closing boundary — anything `simulate --obs`
wrote, anything derived from pomp — that window was right all along, and
`covers = closing_at(time, <spacing>)` states it; nothing in the fitted numbers
moves. For a daily file labelled by the day the count describes, that window
read the count **one day early**; declaring `covers = day(time)` moves the
scoring to the day the label names, which is a real change in the fitted numbers
and is the correction, not a regression. The declaration is where you say which
kind of file you have; there is no default, because either guess is silently
wrong for the other kind.

The declaration also settles where scoring _begins_. The first period opens
where it says; the warm-up before it is simulated but not scored, and there is
no separate setting for that boundary — the declaration alone places the first
bin. A first period that opens before `simulate.from` is an error, since that
time is never simulated.

### A fraction of the window's events

A column that reports "of this window's events, how many were of one kind" —
community deaths among the week's classified deaths, positives among tests — is
a ratio of two counts accumulated over the same window, and the stream that
scores it accumulates both: `projected` divides one flow sum by another, and the
row's period is declared exactly as for a count. The denominator is a column the
file supplies; the model's own denominator enters through `projected`, not
through `n`.

```camdl data-example=death-fraction preamble=deaths
comm_frac {
  columns     { week_ending : time, comm_deaths : count, n_deaths : count }
  covers      = ending_on(week_ending, 7 'days)
  projected   = incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))
  comm_deaths ~ binomial(n = n_deaths, p = projected)
}
```

```tsv data-example=death-fraction
week_ending	comm_deaths	n_deaths
2026-07-07	3	5
2026-07-14	9	17
2026-07-21	0	0
2026-07-28	14	41
```

The row for the week ending 21 July classified no deaths. `n_deaths = 0` is an
observation, not a missing value, but a binomial with no trials has one possible
outcome, so the row carries no information about any fraction the model
produces: it is fitted exactly as the same row written `NA`, and scores no term.
A row with `n_deaths > 0` in a window where a trajectory produced no deaths at
all is refused for that trajectory — the data recorded classified deaths where
the model made none — and the refusal names the argument. That is the model
disagreeing with the row, not a data error, so it is not softened.

## Observed values must be in the family's support

Every value in an observation file is read in the support of the likelihood that
scores it, and a value outside it is refused when the file is loaded. The
refusal names the file, the line, the column and the value; nothing is scored.

| column                                                                                       | must be                |
| -------------------------------------------------------------------------------------------- | ---------------------- |
| the scored column of `poisson`, `neg_binomial`, `zero_inflated`, `binomial`, `beta_binomial` | a non-negative integer |
| the trial count of `binomial` / `beta_binomial`, when `n` names a column (`n = tested`)      | a non-negative integer |
| the scored column of `bernoulli`                                                             | `0` or `1`             |
| the scored column of `normal` or `beta`, and any other column the likelihood reads           | a finite number        |

A row that breaks the rule is a data error, so it cannot be scored as something
nearby: a `-4` read as a count would have to become some count, and any choice
(`0`, `4`) is an observation nobody made. Correct the row, or write `NA` if the
value was not observed — a hole is never checked, because it has no value. An
integer written with a decimal point (`4.0`) is the integer.

This is about the file, not the fit. A trajectory that cannot produce a row's
count — a nonzero count in a window where the model made no flow — is the model
disagreeing with valid data, and is scored as impossible for that trajectory.

## A binomial count cannot exceed its trial count

For `binomial` and `beta_binomial`, the scored count is the number of successes
out of `n` trials, so each observed row must have `count <= n`, and `n` must be
a non-negative whole number. Whether that is checked when the file is loaded
depends on what `n` reads.

| `n` is                                                                               | checked                                  |
| ------------------------------------------------------------------------------------ | ---------------------------------------- |
| a column (`n = tested`), a literal (`n = 50`), or arithmetic on columns and literals | at load, for every row with both present |
| anything that reads a compartment, a parameter, time, a table or a named constant    | at run time, per trajectory              |

At load, a row with `count > n`, a negative `n`, or an `n` that is not a whole
number (`n = tested / 2` with `tested = 91`) is refused. The refusal gives the
stream, the row, the time and both values; nothing is scored. A row where `n` is
`0` and the count is `0` is valid: with no trials there is one possible outcome,
so the row carries no information, and every fitting method (`fit`, `pfilter`,
`profile`) fits it exactly as it fits the same row written `NA` (a hole, below).
It is missing from the one-step-ahead predictive record too:
`pfilter
--save-prequential` writes no row for it, and the step count `compare`
reads does not include it. A positive count against `n = 0` is refused. A row
with `NA` in the count or in a column `n` reads is a hole and is not checked.
Wrap a fractional expression in `floor()` or `ceil()` to choose the rounding
yourself; the likelihood would otherwise round it, and the trial count scored
would not be the one written.

At run time, `n` takes a different value on each trajectory, so `count > n` is
the model disagreeing with valid data, and that trajectory is scored as
impossible (log-likelihood `-inf`), exactly as for any other family. When every
particle is impossible at an observation, PGAS initialization and `pfilter` both
say so and name the cause: the observation's time, the stream, the observed
value, the range of what the particles projected, and how many particles each
guard rejected, with the count exceeding the trial count as one such guard.
`pfilter` then exits with status 3 (the filter rejected these parameters) and
stores no result, instead of printing `-inf` as the answer; with `--replicates`,
it does so when every replicate lost all its particles, and otherwise reports
the mean as `-inf` with a warning naming the first collapse. A collapse that
persists over several consecutive observations stops the filter earlier, with
its effective-sample-size collapse error (also status 3), which does not name
the guard. An `n` that evaluates to a negative number or to NaN is not read as
zero trials: it is outside the family's domain and also scores `-inf`, reported
as the `n` argument being out of domain. A fractional `n` at run time (an `n`
built from a real-valued compartment) is rounded to the nearest whole number.

## Missing observations: `NA` is a hole, not a zero

In an **observation** file, the token `NA` in a value column marks a **hole**: a
time at which the stream was scheduled but no value was observed.

A hole is not an observed zero, and the difference is load-bearing:

- **A hole contributes no likelihood term.** It is marginalised out — the filter
  neither rewards nor penalises the model for what it did not see. An observed
  `0`, by contrast, is a real datum saying "we looked and counted none," and the
  model is scored against it.
- **A hole still closes an incidence bin.** For a stream whose `projected` is an
  `incidence(...)`, the accumulator resets on the observation SCHEDULE, not on
  value presence (the same convention as pomp's `accumvars`). So a row with `NA`
  ends the interval at its own time, and the NEXT row is scored over the span
  since that hole — not since the last row carrying a number.

That second property is the reason to write `NA` rather than delete a row. If a
row is dropped from the file entirely, the following row's exposure window
silently widens to span the gap, and its count is then compared against more
modelled flow than it represents. Keeping the row as `NA` preserves the window;
deleting it changes the meaning of the row after it.

Both forms are therefore legitimate and mean different things:

| you write              | the model sees                                   |
| ---------------------- | ------------------------------------------------ |
| `2026-07-14  NA`       | scheduled, unobserved — no term, interval closes |
| `2026-07-14  0`        | observed zero — scored as a zero count           |
| (no row at 2026-07-14) | not scheduled — the next row's interval spans it |

A daily file with one unobserved day, and the stream that reads it:

```camdl data-example=hole preamble=daily
cases {
  columns   { time : time, cases : count }
  covers    = day(time)
  projected = incidence(infection)
  cases     ~ poisson(rate = rho * projected)
}
```

```tsv data-example=hole
time	cases
2026-07-07	12
2026-07-08	NA
2026-07-09	14
```

The middle row states the window `[8 Jul, 9 Jul)` and scores nothing in it. The
row after it opens at 9 July, where its own declaration puts it, rather than
reaching back over the day nobody observed.

**Under a declared `covers`, a hole needs no separate rule.** The two properties
above were a consequence of inference: the accumulator reset on row spacing, so
a hole had to close a bin to stop the next row's window swallowing it. With the
period stated, an `NA` row is simply a row whose period scores nothing — it
opens and closes exactly where it says, and the row after it opens where its own
declaration says. The behaviour is unchanged; it stops being a convention.

This also settles a case that had no defined answer before: a row whose window
reaches back across an earlier `NA` row. Under inference that was ambiguous —
the hole had already closed the accumulator, so the later row would be scored
against less flow than its window claimed, silently. Under declaration it is
simply two overlapping periods, which is an error naming both rows. A stream
whose rows genuinely overlap is not expressible, because the flow in the shared
span would be scored twice.

**A warning for downstream consumers.** `NA` is not a null token in every tool.
In polars it does not parse as null by default, so one `NA` turns a numeric
value column into a string column; a plotting library then treats those strings
as categorical and can draw them at the axis baseline — holes rendering as
_observed zeros_ in a figure that looks entirely plausible. Read observation
files with `NA` declared as the null value (in polars, `null_values="NA"`).

### Building the file: emit the schedule, not the usable subset

The rule above is stated from the reader's side. From the _writer's_ side it
inverts into one instruction, and it is the instruction most often got wrong:

> **Emit a row for every scheduled time. Make the unusable ones `NA`. Never
> filter them out.**

A pipeline that drops bad days is doing the natural thing — a filter is how you
remove data you cannot trust. But for an `incidence(...)` stream a filter does
not remove a day; it _merges_ that day into the next observation's window, while
the surviving row's count still covers only the one day it was reported for. The
window widens; the count does not. (For which calendar day a dated row covers,
see `camdl docs dates`, "What a dated row covers".)

**What that costs, from a real case.** A daily lab stream whose unusable days
were filtered rather than nulled left the retained rows up to **13 days apart**.
Each was scored against 13 days of accumulated modelled flow and one day of
specimens — a 13x inflation of `projected/tests`, which **refused 23 of 24
chains at initialisation**. That refusal is correct: a modelled flow above the
specimen count is impossible, not merely a poor fit. But nothing in the
diagnostic mentions the filter, and the pipeline that caused it looks like
ordinary data cleaning.

Re-indexing onto the full span is the fix, and it is three lines:

```python
span = pl.date_range(out["time"].min(), out["time"].max(),
                     interval="1d", eager=True).alias("time")
full = pl.DataFrame({"time": span}).join(out, on="time", how="left")
full.write_csv(path, separator="\t", null_value="NA")
```

Every scored bin is then exactly one cadence wide, and the days you could not
use contribute no observation at all.

**Proportion streams need a denominator on the unscored rows too.** For a stream
scored as `k / n`, fill `n` with `1` — or any positive value — where the
observation is `NA`. The value is never read, because the observation is a hole;
the fill exists so a `0` denominator cannot reach a division. Leaving it null or
zero makes the file's validity depend on how the projection happens to be
written.

**The count you should check.** After building, assert that the number of rows
equals the number of scheduled times, and that the number of _non-null_ rows
equals the number of usable observations. Those two numbers differing by exactly
the number of holes is the property this section exists to protect; if the row
count equals the usable count, the filter is still there.

---

## Complete Nigeria model with data model

```camdl
time_unit = 'days

compartments { S, E, I, R, V }

dimensions {
  age      = [under5, over5]
  patch    = read("data/demographics.tsv", column = "patch")
  sia_time = read("data/sia.tsv", column = "day")
}

stratify(by = age)
stratify(by = patch)

parameters {
  sigma    : rate        in [0.001, 1.0]
  gamma    : rate        in [0.001, 1.0]
  omega    : rate        in [0.0001, 0.1]
  kappa    : rate        in [0.0, 0.5]
  vacc_eff : probability in [0.0, 1.0]
  I0       : count       in [1, 10000]
  R0[patch] : positive   in [0.5, 15.0]
}

let beta[p in patch] = R0[p] * gamma
let N[a in age, p in patch] = S[a, p] + E[a, p] + I[a, p] + R[a, p] + V[a, p]

tables {
  # patch levels derived from demographics.tsv (238 LGAs)
  pop[patch]                    : count           = read("data/demographics.tsv")
  init_sus[patch]               : probability     = read("data/demographics.tsv")

  adj[src: patch, dst: patch]   : positive 'ratio = read("data/adj.tsv", default = 0.0)
  age_frac[age]                 : probability     = [0.18, 0.82]
  sia_cov[patch, day: sia_time] : probability     = read("data/sia.tsv", default = 0.0)
}

transitions {
  infection[a in age, p in patch] : S[a, p] --> E[a, p]
    @ beta[p] * S[a, p] * I[a, p] / N[a, p]

  importation[a in age, p in patch, q in patch] : S[a, p] --> E[a, p]
    @ kappa * adj[src = p, dst = q] * S[a, p] * I[a, q] / N[a, q]
    where p != q

  progression[a in age, p in patch] : E[a, p] --> I[a, p]  @ sigma * E[a, p]
  recovery[a in age, p in patch]    : I[a, p] --> R[a, p]  @ gamma * I[a, p]
  waning[a in age, p in patch]      : V[a, p] --> S[a, p]  @ omega * V[a, p]
}

interventions {
  sia[p in patch, t in sia_time] : transfer(
    fraction = vacc_eff * sia_cov[p, t],
    from = S[under5, p], to = V[under5, p]
  ) at [t] where sia_cov[p, t] > 0
}

init {
  S[a in age, p in patch] = pop[p] * init_sus[p] * age_frac[a]
  I[under5, borno_damboa] = I0
}

simulate {
  from = 0 'days
  to   = 730 'days
}

scenarios {
  baseline {
    label = "no SIA"
  }
  with_sia {
    label = "with SIA"
    enable = [sia]
  }
}
```

---

## Summary

| Concept                     | Mechanism                                            | Example                                                                    |
| --------------------------- | ---------------------------------------------------- | -------------------------------------------------------------------------- |
| Small structural dimension  | `dimensions { X = [...] }`                           | `age = [under5, over5]`                                                    |
| Large data-driven dimension | `dimensions { X = read(f, column = "c") }`           | `patch = read("pop.tsv", column = "patch")`                                |
| Index-only dimension        | `dimensions { X = ... }` (no stratify)               | `sia_time = read("sia.tsv", column = "day")`                               |
| Table loading (unified)     | `NAME[axes] : KIND [UNIT]? = read(f)` / `external()` | header-by-name matching (axis labels + table name)                         |
| Repeated-dimension axes     | `NAME[a: dim, b: dim]`                               | `adj[src: patch, dst: patch] : positive 'ratio`                            |
| Sparse tables               | `default = VALUE` / `default = []`                   | missing keys filled with default                                           |
| Multiple columns, one file  | one declaration per table                            | `pop[patch] : count = read(f)` + `init_sus[patch] : probability = read(f)` |
| List tables                 | `NAME[axes]? : KIND [UNIT]? []`                      | `campaigns[patch] : instant[] = external("campaigns", default = [])`       |
| Unread dimension column     | `ignore = ["col"]`                                   | `summer_start : instant[] = external("cal", ignore = ["year"])`            |
| Compile-time filtering      | `where expr > 0`                                     | skip zero-coverage events                                                  |
| Time-varying spatial        | indexed forcing, long-format `data =`                | `temperature[p in patch]`                                                  |

**One declaration form, one long-format file reader.** Every table — compiled in
with `read()` or bound at run time with `external()`, one value per cell or a
variable-length list — uses header-by-name matching, level checking, and kind
range validation. Every mapping from file to model is explicit and traceable.
