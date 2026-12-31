# CAMDL language changes

Breaking and notable changes to the **CAMDL language** — grammar, dimensions,
and semantics — newest first. This is the history an agent needs when a model
that "should" compile is rejected: find the change, apply the migration.

Scope: the _language surface_ (what you write in a `.camdl` file). CLI and
`fit.toml` changes live in the full changelog (`camdl docs changelog`). For the
_current_ syntax, see `camdl docs language` (the spec).

How to read an entry: **what changed**, the **migration** (old → new), and the
**diagnostic** you'll hit if you use the old form.

---

## Historical results advisory (2026-12-31)

Earlier versions and development builds compiled the constructs below to a model
other than the one written, with no message. A result computed from a model that
uses one of them may be wrong. Each was reproduced with the development build at
`36657bda0`; the tagged `v0.1.0-alpha` was not tested.

| Construct                                                                                                             | What the compiled model did                               | Now                 |
| --------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ------------------- |
| A variable over one dimension indexing another with the same level names: `mu[a]`, `a in age`, `mu` indexed by `risk` | Read `mu` at the `risk` level of the same name            | **E398**            |
| A scalar `let` named like a member of an indexed `let`: `x[young]` and `x_young`                                      | Used one expression for both                              | **E278**            |
| `let older[(a, old) in consecutive(age)] = S[old]`, the second variable spelled like a level                          | Every member read that level                              | Compiles, corrected |
| `incidence(move[patch = north])`, the transition having two `patch` indices                                           | Observed `move[north, north]` alone                       | **E333**            |
| `gamma[child]` on a parameter that takes no index                                                                     | Read the parameter `gamma_child`                          | **E299**            |
| A variable over a dimension used as a name or a number: `k[low]`, `a * S[a]`                                          | Read the compartments or parameters named like the levels | **E431**            |
| A dimension file whose header has an unnamed first column                                                             | Read every column one place to the left                   | **E383**            |
| A numeric table's `read("w.tsv", column = "v")`                                                                       | Read the column named after the table                     | **E433**            |

Recompile every model. One that is refused with a code above used that construct
and is potentially affected. That does not show that its earlier results were
incorrect: the defect was confirmed in test models, not in any particular
historical result, and how far a result moves depends on the model. Apply the
migration in the entry below that names the code, recompute, and compare with
the earlier result. One that compiles is not thereby shown to be unaffected: the
`consecutive` construct now compiles to the corrected model with no message. As
a screening aid, this lists the files in which an indexed `let` binds a
`consecutive` pair in its head; such a `let` is affected if the pair's second
variable is spelled like a level:

```
perl -0777 -ne 'print "$ARGV\n" if /\blet\s+\w+\s*\[[^\]]*\bconsecutive\s*\(/' *.camdl
```

Other constructs in the entries dated 2026-12-30 are refused as a precaution,
with no wrong result demonstrated: a compartment stratified twice (**E432**), a
dimension with no levels (**E428**), a misspelled level in an unused `let`
(**E263**), and a malformed row in a dimension file (**E206**).

---

## 2026-12-30 — A table's `read(...)` refuses arguments it does not use

**What.** The `read(...)` or `external(...)` of a table takes one path or name,
`default = ...` and `ignore = [...]`. Another keyword, a second positional
argument, or a repeated keyword is **E433**. A numeric table ignored them, so
`read("a.tsv", column = "v")` read the column named after the table.

**Migration.** Delete the argument. A table's value column is the one named
after the table; to skip several columns, list them in one `ignore = [...]`.

---

## 2026-12-30 — A compartment may be stratified by a dimension only once

**What.** `stratify(by = age)` followed by `stratify(by = age, only = [S])` is
**E432**. It compiled, and gave `S` a cell for every pair of levels
(`S_young_old`), which `S[young]` did not name.

**Migration.** Remove the repeated declaration, or divide the compartments with
`only = [...]`. For two axes with the same levels, declare a second dimension:

```
# old                                 # new
dimensions { age = [a0, a1] }         dimensions { age = [a0, a1]  donor_age = [a0, a1] }
stratify(by = age)                    stratify(by = age)
stratify(by = age, only = [S])        stratify(by = donor_age, only = [S])
```

---

## 2026-12-30 — A dimension that two axes share cannot be used as an index name

**What.** `incidence(move[patch = north])`, for a transition declared
`move[i in patch, j in patch]`, is **E333**. The name `patch` stands for two
axes, and the one index was used for both, so the flow read was
`move[north, north]`. The same reference to an indexed or shaped `let`, a
forcing, a noise driver or a flow binding was refused for its number of indices
(**E299**, **E273**) and is **E333** too.

**Migration.** Give the indices by position: `move[north, south]`. A table's
repeated axes have labels and are still indexed by them: `C[src = a, dst = b]`.

---

## 2026-12-30 — `consecutive(D)` in the head of an indexed `let`

**What.** `let older[(a, a_next) in consecutive(age)] = S[a_next]` now binds
both variables, so `older[young]` is `S[middle]` with
`age = [young, middle, old]`. Before, the second variable was dropped: the model
was refused with **E100**, or, when the variable had the name of a level, read
that level. `let older[(a, old) in consecutive(age)] = S[old]` gave `S[old]` at
every member.

Reading such a `let` at the last level, which has no next one, is **E263**. A
flow binding in `observations {}` read at a level it has no member for is
**E100**; it could read a parameter whose name was the binding's joined to the
level.

**Migration.** None for a model that was refused. Compare results from a model
whose second variable has the name of a level. In a family that reads the `let`
at every level, leave the last one out: `where a != old`.

---

## 2026-12-30 — A member of an indexed `let` may not share its name with another declaration

**What.** The members of an indexed `let` are named by joining the `let`'s name
and the levels: `x[young]` is `x_young`. A second declaration of that name (a
scalar `let`, a member of another indexed `let`, a parameter, a derived
compartment, a table or a forcing) is **E278**. These models compiled, and where
both were expressions of the state alone, both references read whichever the
model used first:

```
let x[a in age] = S[a]
let x_young = sum(a in age, I[a])   # x[young] and x_young had one value
```

`camdl eval --define 'x_young = ...'` over such a `let` is **E278** too. It
printed the value of `x[young]`.

**Migration.** Rename one of the two, and compare results from a model that
**E278** names, since its rates may have read the wrong expression.

---

## 2026-12-30 — Malformed references and guards are errors, not dropped terms

**What.** Constructs that compiled to a missing transition, a zero term or a
wrong name are refused.

- **An index that is not a level of its axis is E263** wherever it is written,
  also in a `let` that nothing reads, in a member that the `where` guard removes
  and in the body of a `sum` that selects no level. Those three compiled.
  Elsewhere the same mistake was **E100** or **E503**.
- **A `let` that nothing reads is checked for its number of indices** (**E202**,
  **E299**).
- **An index on a name that takes none is E299**, or **E100** when the name is
  not declared. `gamma[child]` is no longer read as a separate parameter named
  `gamma_child`.
- **A variable that ranges over a dimension is not a name or a number**
  (**E431**). With `kind = [S, I]`, `k[low]` read the compartments `S[low]` and
  `I[low]`. With `age = [beta, alpha]`, a rate that wrote the variable itself,
  as in `a * S[a]`, read the parameters `beta` and `alpha`.
- **A variable that ranges over a dimension is not an index of a family that is
  indexed by a compartment** (**E398**).
- **A guard that compares two level names, as in `where low == low`, is E431**,
  since neither name says which dimension is meant.
- **A dimension with no levels is E428**, from `[]` or from a file column with
  no rows. Every declaration indexed by it compiled to nothing. A level listed
  twice is **E428** too.

**Migration.**

```
# old                                              # new
rec[a in age] : I[a] --> @ gamma[child] * I[a]     rec[a in age] : I[a] --> @ gamma_child * I[a]
mv[k in kind] : k[low] --> @ mu * k[low]           mv[c in compartments] : c[low] --> @ mu * c[low]
risk = []                                          # remove it, with what is indexed by it
```

For a number per level, declare a table over the dimension and read it at the
variable: `r[a] * S[a]`. Correct the spelling of a level that **E263** names, or
remove the unused `let` it stands in.

**Changed codes.** These were refused before and are refused with another code:

| Mistake                                                      | Was         | Is                     |
| ------------------------------------------------------------ | ----------- | ---------------------- |
| unknown source of a dimension, `age = load(...)`             | E275        | E428                   |
| unknown level on an indexed parameter, `k[top]`              | E100        | E263                   |
| a side of an arrow that leaves out a dimension, `--> R[a]`   | E503        | E287                   |
| more indices than a compartment has dimensions, `S[a, s, s]` | E100        | E299                   |
| a table cell in a guard with the wrong number of indices     | E284        | E202                   |
| a table cell in a guard compared with a level                | E284        | E431                   |
| a table cell in a guard compared with another cell           | E001        | E284                   |
| a numeric table cell as an index, `mu[w[a]]`                 | E263        | E431                   |
| rows missing from the file of a table                        | E211, a row | E211, once for a table |

To compare two table cells in a guard, give the comparison a 0/1 table of its
own and test that: `where lower[p, q] != 0`.

**Newly accepted.** A `level(D)` lookup may name the cell an initial condition
sets: `init { S[mixing[a0]] = 100 }`. A table cell in a guard may name its axes:
`where dist[src = p, dst = q] < 50`.

---

## 2026-12-30 — Dimension and forcing files are checked like table files

**What.** The files that `read(...)` in `dimensions {}` and `data = "..."` in
`forcing {}` name now pass the header and row checks that table files already
passed. These files compiled before, some of them to another model:

- **A header with a blank column name is E383.** Several programs export a table
  with its row numbers in a first column that has no name. That first cell was
  dropped, so every column was read one place to the left and the levels of
  `age` in the file below were `0` and `1`.
- **A column name that appears twice in the header is E383.**
- **A row with more or fewer cells than the header is E206.** A row too short to
  reach the dimension's column was skipped, and its level was missing.
- **A blank cell in the column a dimension reads its levels from is E428.** In
  the first column it gave a level named after the cell to its right.

**Migration.** Correct the file. Name the unnamed first column or drop it, and
compare results from models that read such a file:

```
	age	n
0	low	1
1	high	2
```

becomes

```
row	age	n
0	low	1
1	high	2
```

From R, write the file with `row.names = FALSE`; from pandas, with
`index = False`.

---

## 2026-12-30 — Compile-time `level(D)` tables, nested typed index lookups, and generalized static `where` guards

**What.**

1. **`level(D)` classification tables.** `tables {}` now supports compile-time
   symbolic level maps (`mixing[cohort] : level(contact) = [...]` or
   `= read("map.csv")`; `level` is contextual and not globally reserved). Maps
   require at least one input axis, accept no units, `[]` lists, `external()`,
   `default =`, or computed cells (**E430**). An inline map assigns its cells by
   position, so each of its input dimensions needs an order: inline levels, or
   `read(..., order_by = "<column>")` (**E430**). A map in a file is keyed by
   level and needs none. A file needs exactly one row per input tuple and is
   checked with the codes of a numeric table's file. They are resolved at
   compile time and never emitted to `Ir.model.tables`.
2. **Nested typed index lookups and generalized `where` guards.** Index slots
   and `where` guards across transitions, events, interventions, reactive
   interventions, restricted sums, and observation flow projections now accept
   recursive `level(D)` lookups and named axes (`mu[death_band[a]]`,
   `province_of[district_of[v]]`, `env[mixing[a]]`, `campaigns[group_of[a]]`,
   `where mixing[a] == g`, `where distance[src = p, dst = q] < 50`).
3. **Consumer boundaries (`E431`).** Symbolic levels are never coerced to
   numbers: using a `level(D)` table or lookup in numeric expressions, `init`
   values, forcing `table =`, noise `fractions =`, or directly as a schedule
   (`at mixing`, `at [mixing[a]]`), or applying `<`/`<=`/`>`/`>=`, comparing a
   level with a number, or writing an ambiguous untyped literal comparison in
   `where` is refused with **E431**.

**Diagnostics.** A fault in the declaration of a `level(D)` table is **E430**. A
fault in its file has the code a numeric table's file has: **E206** for a row of
the wrong width, **E207** for an index that is not a level of its axis, **E208**
for a repeated index, **E211** for a missing row and **E383** for a column that
is missing, unnamed, repeated or read by nothing. A cell that is not a level of
`D` is **E430**.

This adds syntax. The guards and references it refuses that compiled before are
listed in "Malformed references and guards are errors" above.

---

## 2026-12-30 — Scheduled cohort advancement (`advance(D)`) in `events {}`

**What.** Models can now write `promote : advance(D) <schedule>` inside
`events {}` to shift every stored integer compartment family carrying an ordered
population dimension `D` forward by one level simultaneously on each scheduled
date, preserving all other population axes and same-family Erlang stages
(`via erlang(...)`), sharing one schedule in the compiled IR. Derived
compartments and unaffected families are excluded and reported by
`camdlc inspect`. `advance` is contextual (not globally reserved). Invalid
placements (in `interventions {}` or `reactive_interventions {}`, indexed,
guarded, `at_day`, `< 2` levels, unknown dim, real family carrying `D`, no
eligible families) are refused with **E429**; unordered file-read dimensions are
refused with **E399**. A `hyper_erlang` dwell is refused on any stratified
compartment (**E248**), so no such family can carry `D`. No breaking changes to
existing models.

---

## 2026-12-30 — Ordered symbolic dimensions: ranges (`k00..k44`), `read(..., order_by = "...")`, and hard `E399` for unordered `consecutive(D)`

**What.**

1. **Symbolic ranges in `dimensions {}`.** Inline dimensions now accept
   inclusive symbolic ranges such as `cohort = [k00..k44, adult]` or
   `band = [a8..a12]`. Endpoints share a nonempty prefix and maximal trailing
   decimal digits; when either endpoint uses leading zeros, both must have equal
   digit widths (`a01..a9` is **E428**, suggesting `a01..a09`). Duplicate levels
   and oversized/descending ranges are **E428**.
2. **Explicit file ordering via `order_by`.**
   `read(file, column = "col", order_by = "key")` orders a file-read dimension
   by ascending finite numeric key (fractional and negative keys accepted).
   Missing/non-numeric/non-finite keys, disagreeing repeated rows, ties across
   distinct levels, and `order_by` on inline lists are refused with **E428**.
3. **Hard refusal for `consecutive(D)` on unordered file dimensions (`E399`).**
   A file-read dimension without `order_by` remains valid for ordinary binders
   and keyed lookups (preserving first-occurrence order), but `consecutive(D)`
   now requires an explicitly ordered dimension.

**Breaking change.** Any model that applied `consecutive(D)` to a `read(...)`
dimension without `order_by` is now rejected at compile time.

- **Migration:** Add `order_by = "<numeric_column>"` to the `read(...)`
  declaration in `dimensions {}`, or declare the levels inline.
- **Diagnostic:** `E399` naming the construct, source file, column, and
  `order_by` migration.

```
# old
dimensions { age = read("ages.tsv", column = "age") }
# new
dimensions { age = read("ages.tsv", column = "age", order_by = "youngest") }
```

---

## 2026-12-30 — Nominal dimension checking on index binders (`E398`)

**What.** Each declaration in `dimensions {}` now carries a distinct nominal
type `level(D)`. An index binder (`a in D`, `(a, a_next) in consecutive(D)`,
`sum(a in D, ...)`, or an indexed `init` binder) has type `level(D)` and is
checked against every indexed axis it enters — positional or named, across
tables, parameters, compartments, `let` bindings (used or unused), forcings,
noise, transitions, initial conditions, `where` guards, sums, schedules, events,
interventions, observations, quantities, and `--define` — **before** binder
substitution or `where` guard pruning. Previously, passing a binder of dimension
`risk` to a table or compartment indexed by `age` silently succeeded whenever
`age` and `risk` shared level names (such as `[low, high]`). Active binders also
take precedence over literal level names and are never reinterpreted as matching
literals. Contextual literals not bound in scope are unchanged.

**Breaking change.** Models that accidentally or intentionally indexed one
dimension with a binder of a different dimension that happened to share level
labels are now rejected at compile time.

- **Migration:** Use a binder of the target dimension (for example `a in age`
  instead of `r in risk`), write explicit per-level references, or link the two
  dimensions explicitly (for example via a membership table or separate
  declarations per level).
- **Diagnostic:** `E398` naming the reference, expected and actual `level(...)`
  types, axis label, and binding site.

```
# old: accepted when `age` and `risk` share level names
tables { mu[risk] : rate 'per_day = [0.1, 0.2] }
transitions { die[a in age] : I[a] --> @ mu[a] * I[a] }
# new: say which risk level each age has
tables {
  mu[risk]     : rate 'per_day = [0.1, 0.2]
  risk_of[age] : level(risk)   = [low, high]
}
transitions { die[a in age] : I[a] --> @ mu[risk_of[a]] * I[a] }
```

---

## 2026-12-26 — Stream-local accumulated flow bindings, exact `beta_binomial` boundaries, and strict undefined-draw refusal (IR 0.57)

**What.**

1. **Stream-local accumulated flow bindings.** Observation blocks now accept
   stream-local `let` bindings of accumulated transition flows over the row's
   `covers` window — both scalar (`let adults = incidence(infect[adult])`) and
   indexed (`let inc[a in age] = incidence(infect[a])`). Bound names may be
   combined with arbitrary differentiable arithmetic in `projected = …` and/or
   directly inside likelihood arguments (e.g. regularized proportions
   `(adults + tau * p0) / (adults + preschool + tau)` or weighted sums
   `sum(a in age, w[a] * inc[a])`). When a stream declares flow bindings,
   `projected` is optional; omitting it writes one column per declared flow
   binding under `camdl simulate --projected-out` (referencing `projected` when
   omitted is **E538**).
2. **Exact `beta_binomial` boundary limits and E379.** `beta_binomial` now
   supports the exact point-mass limits at `mean = 0` (`alpha = 0, beta > 0`)
   and `mean = 1` (`alpha > 0, beta = 0`) across scoring, gradients, and
   sampling (matching `binomial`). Compile-time constant check **E379** now
   accepts `[0, 1]` for `beta_binomial`'s `mean` while keeping open `(0, 1)` for
   continuous `beta`.
3. **Undefined flow kernels & strict predictive sampling.** An undefined flow
   ratio (`0 / 0` with `n > 0`) receives a dedicated `UndefinedFlowKernel`
   diagnostic and fails the filter rather than being treated as genuine zero
   likelihood (`Collapsed`), identically for bare flow ratios and flow bindings
   even under `--allow-degenerate-rates`. `camdl predict` and sibling
   observation samplers now fail loudly on any undefined live-particle draw
   instead of silently substituting `0.0`.

**Breaking change (IR version).** `ir/VERSION` bumped from `0.56` to `0.57`
(`Projection::FlowBindings`, `Expr::ObsFlowRef`, `projection_flow_grad`,
`flow_grad`). Recompile `.camdl` models with the matching `camdlc`. No new
reserved keywords.

---

## 2026-12-17 — Derived compartments (`: derived = expr`) and new `derived` keyword

**What.** Compartments can now be declared algebraically inside
`compartments { ... }` with `NAME : derived = EXPR` (for example
`R : derived = pop(t) - S - E - I`). Derived compartments occupy no simulator
state, work across ODE, chain-binomial, Gillespie, and all inference methods,
appear in `traj.tsv` / `--columns` / `camdl render` / `camdl inspect`, and can
be used as stoichiometrically verified destinations of transitions (`I --> R`)
and transfers (`transfer(..., to = R)`). Invalid state-mutating positions are
refused with **E426** and stoichiometrically inconsistent or non-affine
destinations with **E427**. See `camdl docs language` §3.1 and
`camdl docs features` ("Derived compartments").

**Breaking change (reserved keyword).** `derived` is now a keyword in the lexer.
A model that previously used `derived` as a parameter, compartment, `let`, or
other identifier stops compiling.

- **Migration:** Rename the identifier (for example `derived` → `derived_val`).
- **Diagnostic:** `E001` (syntax error) at the identifier site.

---

## 2026-12-14 — `reparameterizations { }` block and five new keywords

**What.** Models can now declare alternative sampling parameterizations in a
top-level `reparameterizations { }` block (`replaces`, `coordinates`,
`to_model`, `from_model`) that a fit selects via `[method] reparameterizations`
or `--reparameterization NAME` without altering priors, likelihoods, or the
scientific model identity.

**Breaking change (reserved keywords).** `reparameterizations`, `replaces`,
`coordinates`, `to_model`, and `from_model` are now keywords everywhere in the
lexer. A model that previously used one of those words as a parameter,
compartment, `let`, or other identifier stops compiling.

- **Migration:** Rename the identifier (for example `replaces` →
  `replaces_val`).
- **Diagnostic:** `E130` naming the reserved keyword and pointing here.

---

## 2026-12-01 — list tables (`kind[]`), `at LIST` schedules, and same-step collision refusal

**What.** Tables can now hold a variable-length list per cell by writing `[]`
after the kind and optional unit: unindexed lists (`summer_start : instant[]`)
or ragged per-level lists (`campaigns[patch] : instant[]`). Event and
intervention schedules (`at` on `transfer`/`add` and `at =` on block-form `set`)
now accept any `instant[]` list table directly (`at summer_start`,
`at campaigns[p]`), a bare `date_range(...)`, or a bracketed list that splices
lists (`at [0, summer_start]`). Empty schedules are legal and fire nothing (with
an informational notice grouped by declared event name when no occurrences fall
in the simulation window).

**Breaking change to listed schedules (was spec §13.2).** Two in-window
occurrences of one listed schedule that would be applied at the same time are
now **refused** at run start and at fit pre-flight instead of silently
deduplicating to one fire: on a discrete-time backend (chain-binomial), two
in-window instants that snap to the same step (including the shortened last step
at `t_end`, or exact duplicates such as `at [2.0, 2.0]`); on continuous-time
backends (ODE, Gillespie), two in-window instants within `1e-10` (or exact
duplicates). The check covers constant entries and entries read from tables
(list tables and constant scalar lookups), including constant entries inside a
mixed schedule (`at [2.3, 2.4, campaign_day]`). Collisions involving a
parameter-dependent entry still deduplicate. Out-of-window dates do not trigger
a refusal, and two separate events on the same step still both apply.

**Migration.** For a schedule that intentionally deduplicated two close times on
a discrete grid (such as `at [2.3, 2.4]` at `dt = 1`), either remove the
duplicate time, use a finer `dt` so the two occurrences land on separate steps,
or split them into two separate events if both firings were meant. To pass a
list of dates to a schedule, declare it as `instant[]` (not `real[]` or another
kind) and pass it directly to `at` rather than indexing it (`summer_start[3]`
and `[i in summer_start]` are refused).

**Diagnostic.** For a non-`instant[]` list in a schedule or using a list table
where a scalar or dimension is expected: **E385**. For a same-step or
same-instant schedule collision: runtime / fit pre-flight error naming the
event, both conflicting instants, and the shared step or instant.

---

## 2026-12-01 — one long-format file format for `read()` and `external()`

**What.** `read("path")` and `external("NAME")` now read the exact same unquoted
delimited long-format TSV/CSV file: `.tsv` (tab) or `.csv` (comma), leading
UTF-8 BOM stripped, `\r\n`/`\n` line endings stripped (never trailing tabs),
blank and `#` comment lines skipped anywhere, and every data row matching the
header column count. The old headerless row-major CSV/TSV and JSON array formats
for `external("NAME")` are removed.

Columns are now matched strictly **by header name** (in any order), never by
position: each index column's header must equal its axis label and the value
column's header must equal the table's name. Blank or duplicate column headers
anywhere in the file are refused. An unread column whose header matches any
declared dimension not on the table is refused by default unless acknowledged
with `ignore = ["col"]` on `read(...)` or `external(...)`; stale or redundant
`ignore` entries are refused. Multiple tables sharing one file are declared one
table per line (each reading its own value column by name).

ISO dates (`YYYY-MM-DD`) in file cells are accepted only on `instant` tables (in
a model with `origin`) and are now refused on `duration` tables. `default` must
match the table's cell cardinality: a signed constant number (or
`date("YYYY-MM-DD")` for `instant`) on a one-value table, `default = []` only on
an indexed list table, and no `default` on an unindexed list table.

**Migration.** Convert headerless or JSON `external("NAME")` files to
long-format TSV/CSV with a header row naming each axis label and the table name
(e.g. `src	dst	contact`). Ensure every `read()` file's headers match its axis
labels and table name (or label an axis in the declaration, such as
`pop[lga: patch]`). If a file includes a metadata column that shares a name with
an unrelated declared dimension, pass `ignore = ["col"]`. Change `duration`
tables holding calendar dates to `instant`.

**Diagnostic.** **E383** for blank/duplicate headers, missing expected axis or
value columns, unread dimension-named columns without `ignore`, or invalid
`ignore` entries; **E384** for a `default` argument that does not match the
table's cell cardinality or is non-constant; **E209** for an ISO date in a
`duration` table; and at bind time for `external()`, a runtime error naming the
expected headers when given a headerless or JSON file.

---

## 2026-12-01 — table declarations put axes in brackets and require kind, unit, and range checks

**What.** Table declarations now match indexed parameter syntax:
`NAME[AXIS, ...] : KIND [UNIT]? ([]?) = SOURCE` (or
`NAME : KIND [UNIT]? [] =
SOURCE` for an unindexed list).

- **Axes and labels.** Index dimensions move into `[...]` on the table name
  instead of `NAME : D1 × D2`. An axis is `dim` (label defaults to `dim`) or
  `label: dim` (`from` and `to` are allowed as labels). Whenever a table repeats
  the same dimension on more than one axis, every repeated axis must carry a
  distinct explicit label (`C[a: age, b: age]`,
  `mobility[src: patch, dst:
  patch]`). Lookups accept named indices by axis
  label (`mobility[src = q, dst =
  p]`) as well as positional indices.
  Duplicate axis labels, an axis label equal to the table name, and an explicit
  label matching another declared dimension are refused.
- **One table per declaration.** Multi-name declarations
  (`pop, init_sus : patch
  = read(...)`) are removed; write one declaration per
  table.
- **Mandatory cell kind and units.** Every table states one of `count`, `rate`,
  `probability`, `duration`, `instant`, `positive`, or `real`. `rate` requires a
  per-time unit (`'per_day`, `'per_week`, `'per_month`, `'per_year`); `duration`
  requires a duration unit (`'days`, `'weeks`, `'months`, `'years`); `positive`
  and `real` take an optional unit; `count`, `probability`, and `instant` take
  no unit.
- **Constant range checks.** Constant table cells (inline or file-loaded) and
  `default` values are checked for finiteness (before and after unit scaling)
  and against the kind's range: `rate`, `positive`, `count`, and `duration`
  `>= 0` (0 accepted); `probability` in `[0, 1]`; `real` and `instant` finite.
  (Compound parameter expressions in inline cells are not yet range-checked at
  evaluation time.)
- **Fixed-size cell brackets.** `real[6]` on a table cell is reserved and
  refused rather than giving a bare syntax error.

**Migration.** Rewrite every table declaration to the bracketed form with an
explicit kind and required unit:

```camdl
# old
pop, init_sus : patch = read("data/demographics.tsv")
fertility     : age 'per_year = [0.0, 0.04]
C_age         : age × age 'ratio = [[12.0, 4.0], [4.0, 8.0]]
start         : patch : instant = read("data/start.tsv")

# new
pop[patch]            : count          = read("data/demographics.tsv")
init_sus[patch]       : probability    = read("data/demographics.tsv")
fertility[age]        : rate 'per_year = [0.0, 0.04]
C_age[a: age, b: age] : real 'ratio    = [[12.0, 4.0], [4.0, 8.0]]
start[patch]          : instant        = read("data/start.tsv")
```

**Diagnostic.** **E128** for removed declaration forms (with a hint giving the
exact replacement); **E129** for reserved fixed-size cell brackets (`real[6]`);
**E380** for missing, forbidden, or mismatched table units; **E381** for missing
or colliding axis labels; **E382** for non-finite or out-of-range constant cells
or defaults.

---

## 2026-11-28 — a forcing's fixed value must be defined arithmetic

**What.** Some values of a forcing are computed once, when the model is built: a
`piecewise` breakpoint or value, an `interpolated` knot time or value, the
period of a `periodic_spline`, and a `bspline` window bound, breakpoint or
`per`. One written as arithmetic with no defined result (`1.0 / 0.0`,
`mod(5, 0)`, `(0 - 8) ^ 0.5`, `sqrt(0 - 4)`, `log(0)`) or as `exp(1000)`, which
overflows, used to be replaced by `0` with no message, so a rate multiplied by
the forcing was zero for as long as that value applied. A sum, product or
quotient that overflows (`1e308 * 10`) was kept as an infinity, and the rate was
then refused as a numerical collapse when the model ran, or was `0` under
`--allow-degenerate-rates`. The model is now refused when it is built, in every
one of these cases, with or without `--allow-degenerate-rates`: that option
covers rates evaluated while the model runs. The same check applies to the
period of a `fourier` forcing at the parameters' default values.

**Migration.** Correct the arithmetic, or write the finite value that was meant.
A model that relied on the `0` writes `0`.

**Diagnostic.** No error code: the compiler accepts the model, and the command
that builds it reports "forcing 'lockdown': piecewise value `1 / 0` contains a
division by zero, so it has no value."

---

## 2026-11-23 — a forcing's `lag` must be zero or more

**What.** A forcing with `lag = L` is read at t − L. A negative constant lag
(`lag = -5 'days`) and a lag parameter that can be negative (`lag = tau` with
`tau : real dim T`) used to compile, and made the model read the forcing's value
after t: a fit was trained on forcing values from after each data point, and a
forecast read table rows from after its origin. A lag is now accepted only when
the compiler can establish that it is zero or more: a finite constant at least
0; a parameter whose declared range starts at 0 or above (`duration` or
`positive` with no bounds, or `in [lo, hi]` with `lo ≥ 0`); a sum, product,
quotient or `min` of such terms, a power whose base is one, a conditional both
of whose branches are, or a `max` with at least one such argument
(`max(tau - 5 'days, 0 'days)`); `abs`, `exp` or `tanh` of any term, and `sqrt`,
`floor` or `ceil` of a non-negative one. A difference, a `mod`, a table cell
chosen at run time and an `instant` parameter are refused. A constant lag that
is not a finite number (`1 'days / 0`) is refused too.

**Migration.** For a lead, remove the negative `lag` and shift the forcing's
data: add the lead to its table's time column, or to a `sinusoidal` forcing's
`phase`. For a lag parameter, declare it `tau : duration`, or bound it below by
zero, `tau : real dim T in [0 'days, 60 'days]`. Write a lag such as
`tau - 2 'days` as a single parameter declared `duration`.

**Diagnostic.** E424, "forcing 'wave': `lag = -5 'days` is negative (-5 days); a
lag reads the forcing's past, so it must be a finite duration of zero or more",
and E425, "forcing 'wave': `lag = tau` reads parameter 'tau', declared `real`
with no lower bound, so the lag can be negative".

---

## 2026-11-20 — `diagnostic_test` is refused as an initial-state law

**What.**
`I ~ diagnostic_test(base = binomial(n = .., p = ..), sens = ..,
spec = ..)` in
an `init` block used to compile, as the binomial the call is rewritten to. A
diagnostic test describes a measurement of a compartment, not the compartment,
and the spec never listed it as an initial-state law, so it is refused like
`bernoulli`, `beta`, `beta_binomial` and `zero_inflated`.

**Migration.** Seed the compartment with `poisson(rate = ..)`,
`binomial(n = .., p = ..)` or `neg_binomial(mean = .., r = ..)`, writing the
probability the test would have produced (`sens * p + (1 - spec) * (1 - p)`) as
the binomial's `p` if that is what was meant. Keep `diagnostic_test` in
`observations {}`.

**Diagnostic.** E343, "initial condition 'I ~ diagnostic_test(...)':
`diagnostic_test` is an observation likelihood, not an initial-state law".

---

## 2026-11-20 — the mean of `beta` and `beta_binomial` excludes 0 and 1

**What.** A constant `mean` of `beta` or `beta_binomial` must lie in the open
interval `(0, 1)`, not the closed `[0, 1]` that every other probability argument
keeps. A mean of exactly 0 or 1 makes `alpha = mean * concentration` or
`beta = (1 - mean) * concentration` zero, which is not a distribution. These
used to compile.

**Migration.** Write a mean strictly between 0 and 1, or estimate it as a
parameter of kind `probability`. `binomial` and `bernoulli` `p` and
`zero_inflated` `pi` still accept 0 and 1.

**Diagnostic.** E379, "observation 'y': the beta `mean` is not a proportion:
`mean` is 0, outside (0, 1)".

---

## 2026-11-20 — `-x^2` is `-(x^2)`

**What.** `^` now binds more tightly than unary minus, as in mathematics, so
`-x^2` is `-(x^2)`. It used to parse as `(-x)^2`, which equals `x^2`: the sign
of a negated power was silently lost. `x ^ -0.5` still parses, and unary minus
still binds more tightly than `*` and `/`.

**Migration.** A model that meant `(-x)^2` must now write the parentheses. A
model that wrote `-x^2` meaning `-(x^2)` now computes what it meant. No model or
example in the camdl repository used the form.

**Diagnostic.** None: both readings compile, so a model that relied on the old
one computes a different value without an error. Search a model for a `-`
directly before a name or number that is raised to a power.

---

## 2026-11-20 — a reactive threshold may name an untyped constant `let`

**What.** A reactive trigger threshold that named a `let` without a declared
kind (`let k2 = 2`, then `when observed(weekly) >= k2`) was refused with E378,
"trigger threshold must be a constant or a parameter", although its value is a
constant; the same `let` with a declared kind (`let k2 : count = 2`) compiled.
Any compile-time constant is now accepted as a threshold: a number, arithmetic
on numbers, or a `let` of one, typed or not. A threshold computed from a
parameter is still E378, whose hint now says what is accepted.

**Migration.** None: what compiled still compiles, to the same threshold.

**Diagnostic.** None for the accepted forms.

---

## 2026-11-20 — a constant probability argument outside [0, 1] is refused in every family

**What.** A distribution argument whose value is a probability or a proportion —
`binomial` and `bernoulli` `p`, `zero_inflated` `pi`, the `mean` of `beta` and
of `beta_binomial` — that is a compile-time constant must now be a finite number
in `[0, 1]`, as a `diagnostic_test` `sens` and `spec` already had to be. This
holds in an observation's measurement and in an `init` law
(`I ~ binomial(n = 10, p = 1.5)`), and for a `diagnostic_test`'s base `p` as
written. These used to compile, and the likelihood or the initial draw then used
a value that is not a probability. A parameter is not checked when the model is
compiled.

**Migration.** Write the argument as a value in `[0, 1]` (`p = 0.15` rather than
`p = 15` or `p = 1.5`), or estimate it as a parameter of kind `probability`.

**Diagnostic.** E379, "observation 'pos': the binomial `p` is not a probability:
`p` is 1.5, outside [0, 1]"; in an `init` block, "initial condition 'I ~
binomial(...)': the binomial `p` is not a probability: …".

---

## 2026-11-20 — an unknown argument to `diagnostic_test` is refused

**What.** `diagnostic_test(...)` reads only `base`, `sens` and `spec`. Any other
keyword used to be dropped without a diagnostic, so a call that misspelt `sens`
as `sensitivity` beside the correct one compiled, and the misspelt argument did
nothing. It is now refused, as `zero_inflated` already refused a keyword other
than `base` and `pi`.

**Migration.** Remove the argument, or correct its name to `base`, `sens` or
`spec`.

**Diagnostic.** E251, "diagnostic_test has no argument 'sensitivity'; expected
base = <binomial|bernoulli>(...), sens = <expr>, spec = <expr>".

---

## 2026-11-20 — a constant `diagnostic_test` sensitivity or specificity outside [0, 1] is refused

**What.** `diagnostic_test(base = ..., sens = S, spec = P)` rewrites the base's
`p` into the probability of a positive result, `S · p + (1 − P) · (1 − p)` (spec
§12.2.1). A constant `S` or `P` above 1 or below 0 used to compile, and the
rewritten `p` then left `[0, 1]` for some true prevalences, so the likelihood
scored the data under a value that is not a probability. A constant `sens` or
`spec` (a number, arithmetic on numbers, or an unindexed `let` of one) must now
be a finite number in `[0, 1]`. A parameter is not checked when the model is
compiled; one declared `probability` stays in `[0, 1]`.

**Migration.** Write the test's sensitivity and specificity as probabilities:
`sens = 0.95` rather than `sens = 95` or `sens = 1.5`. To estimate them, declare
parameters of kind `probability` and pass those.

**Diagnostic.** E379, "observation 'slide_positivity': the `diagnostic_test`
sensitivity is not a probability: `sens` is 1.5, outside [0, 1]"; for `0 / 0`,
"… is not a finite number".

---

## 2026-11-20 — two errors leave E272 for codes of their own

**What.** E272 named three unrelated errors. It now names only the removed
observation cadence form (a bare `every = ...` or `at = [...]` field in an
observation block). The other two have their own codes: a stratified compartment
named without indices in a transition's stoichiometry is **E377**, and a
reactive trigger threshold that is neither a constant nor a parameter is
**E378**. The messages are unchanged. The E272 hint for a bare `at` field now
suggests `emit_schedule = at [7 'days, 14 'days]`, with the unit on each entry;
it used to suggest a form with one trailing unit, which does not parse.

**Migration.** None for models: what compiled still compiles and what was
refused is still refused. A script or test that matches on the code E272 for
either of the two errors must match E377 or E378 instead.

**Diagnostic.**
`error[E377]: compartment 'S' is stratified but used without
indices in stoichiometry`;
`error[E378]: reactive intervention 'sia': trigger
threshold must be a constant or a parameter`.

---

## 2026-11-18 — a `transfer(count = ...)` that is negative when it fires is refused

**What.** A plain `transfer(count = EXPR, from = A, to = B)` whose count
evaluated below zero used to move people from `B` back to `A`. It now stops the
run with `NegativeCount` (cause `InterventionTransferNegative`) naming `A`, on
every backend, as a negative `add` already did. A count of zero is still valid
and moves nobody.

**Migration.** To move people the other way, swap the endpoints:
`transfer(count = 5, from = V, to = S)` rather than `count = -5` from `S` to
`V`. A count that is negative only at some parameter values needs bounds or
priors that keep it non-negative.

**Diagnostic.**
`simulation error: NegativeCount { compartment: "S",
attempted_value: -5, t: 5.0, cause: InterventionTransferNegative }`.

---

## 2026-11-18 — a stage of a `via erlang` compartment is written `stage(...)`; the generated stage dimension is not nameable

**What.** `via erlang(stages = k, ...)` on a transition splits its source
compartment into `k` stages, held in a stage dimension the compiler generates
(`__<transition>_stage`, levels `s1`, `s2`, …). A model could name that
dimension and its levels: bind over it, sum over it, index a stage by its level.
Those spellings stopped compiling when `stages` became 1, where no stage
dimension exists. Two forms replace them. `stage(E[pre], 2)` is stage 2 of
`E[pre]`, as a value and as an endpoint of a transition, `transfer`, `add`,
`set` or `init`. `stages(E)` is the domain of a binder over the stages of `E`.
At `stages = 1` (and for a compartment with no `via` law) there is one location:
`stage(E[pre], 1)` is `E[pre]` and `stages(E)` has one element. Naming the
generated dimension is now **E375**, and indexing a stage by its level is
**E376**, at every stage count. An expanded cell name (`E_pre_s2`) is unchanged.

**Migration.** With
`latency[a in age] : E[a] --> I[a] via erlang(stages = 3,
rate = sigma)`:

| Old                                  | New                                              |
| ------------------------------------ | ------------------------------------------------ |
| `E[pre, s2]`                         | `stage(E[pre], 2)`                               |
| `E[s2]` (`E` not stratified)         | `stage(E, 2)`                                    |
| `E[age = pre, __latency_stage = s2]` | `stage(E[age = pre], 2)`                         |
| `[st in __latency_stage]`            | `[st in stages(E)]`                              |
| `E[pre, st]` under that binder       | `stage(E[pre], st)`                              |
| `sum(s in __latency_stage, E[a, s])` | `E[a]`, or `sum(s in stages(E), stage(E[a], s))` |
| `init { E[pre, s2] = 10 }`           | `init { stage(E[pre], 2) = 10 }`                 |

A variable bound over `stages(E)` is a location of `E` and nothing else: it
cannot index a parameter or a table, so a parameter or table declared over the
generated dimension (`w[__latency_stage]`) has no direct replacement. Write the
per-stage terms out with `stage(E[...], 1)`, `stage(E[...], 2)`, ….

**Diagnostic.**
``error[E375]: `st in __latency_stage` names '__latency_stage', the stage
dimension the compiler generates for the Erlang dwell of 'E'``,
and
``error[E376]: `E[pre, s2]` indexes a stage of 'E' by its position in the
generated stage dimension``,
whose hint is `` write `stage(E[pre], 2)` ``.

## 2026-11-17 — an instant written from `origin` or a date must use a time unit

**What.** Under an `origin`, an instant the compiler folds to a number
(`simulate { from, to }`, a scenario's `to`, a recurring schedule's `from` and
`to`, output `at = [...]` and an observation's `emit_schedule = at [...]`) was
unit-checked only when its unit literals stood alone. A sum that named `origin`
or a `date(...)` was not checked, and the literal's value was read as a time
whatever its unit: `to = origin + 10 'per_day` ran to day 10, and
`at = [origin + 3 'per_day]` recorded day 3. These are now **E315**, located at
the position, as `to = 10 'per_day` and an intervention's
`at [origin + 10 'per_day]` already were. A sum whose unit literals disagree
(`origin + 1 'days + 1 'per_day`) is E315 too.

**Migration.** Write the offset with a time unit: `to = origin + 10 'per_day` →
`to = origin + 10 'days`. A model that compiled before read the number in the
model's `time_unit`, so `origin + 10 '<time_unit>` keeps its behaviour.

**Diagnostic.**
``error[E315]: `simulate.to` must be a time, but its unit literal has dimension
per-capita rate``.

## 2026-11-17 — a `simulate { }` block must set `to`

**What.** A model's `simulate { }` block that sets `from` (or `dt`, or nothing)
but not `to` used to run to `t = 100` in model time units (100 days, 100 weeks
or 100 years, by `time_unit`), without a diagnostic. It is now **E106**, as a
scenario's `simulate { }` without `to` already was. A model with no `simulate`
block at all still runs over `(0, 100)`.

**Migration.** `simulate { from = 0 'days }` →
`simulate { from = 0 'days
to = 100 'days }`, writing the end you mean; a model
that compiled before ran to 100 model time units, so `to = 100 '<time_unit>`
keeps its behaviour.

**Diagnostic.**
``error[E106]: a `simulate {}` block must set `to`, the end of
the run``.

## 2026-11-17 — a second `time_unit`, `origin`, `description`, `simulate`, `output` or `balance` is an error

**What.** Each of these declarations may be written once. A second one used to
replace the first without a diagnostic, so a model with two `simulate { }`
blocks ran the later one, and a second `time_unit` rescaled every rate written
before it. It is now **E140**, located at the second, with a note at the first.
Blocks that list entries (`compartments`, `parameters`, `transitions`, ...)
still join their entries.

**Migration.** Delete the declaration that is out of date, or merge the two into
one. A model that compiled before kept the later one, so deleting the earlier
one keeps its behaviour.

**Diagnostic.** ``error[E140]: `simulate { }` is declared twice``.

## 2026-11-17 — an observation's projection is written `projected = …`, once

**What.** In an observation block, a value assigned under any key was taken as
the stream's projection, with the key discarded: `foo = incidence(infection)`
and the misspelling `projeted = …` both compiled as `projected = …`. A key given
twice (two `projected` lines, two `emit_schedule` lines, …) kept the later one
silently. Both are now errors.

**Migration.**

```
foo = incidence(infection)      →  projected = incidence(infection)
cases ~ poisson(rate = foo)     →  cases ~ poisson(rate = projected)
```

and delete the duplicate line of any key given twice.

**Diagnostic.** E121, "`foo = ...` is not an observation key", with a fix-it to
`projected` when the block has no `projected` line; E122, "observation '…' gives
`projected` twice".

## 2026-11-17 — scenario lists need brackets; only `set`/`scale` take a block

**What.** In a scenario, `enable`, `disable` and `compose` must be bracketed
lists of names. Before, any other value read as the empty list: `enable = boost`
enabled nothing, `disable = boost` left the intervention on, and a member that
was not a name (`enable = [boost, 3]`) was dropped, all without a diagnostic. A
`{ ... }` block under a key other than `set` or `scale` (`gamma = { x = 1 }`)
set that name to 0; it is now rejected.

**Migration.**

```
enable  = boost            →  enable  = [boost]
compose = with_sia         →  compose = [with_sia]
gamma   = { x = 1 }        →  set = { gamma = 0.2 }   (or scale = { gamma = 1.5 })
```

**Diagnostic.** E123, "scenario `enable` takes a bracketed list, even for one
name", with a fix-it to the bracketed form; E124, "`gamma = { ... }` is not a
scenario field".

## 2026-11-17 — constant destination weights must be a probability distribution

**What.** A destination split `X --> { A : w_A, B : w_B } @ r` emits one flow
per branch at `w_i × r`, so `X` leaves at `r × Σ w_i`. When every weight is a
compile-time constant (numbers and unit literals, arithmetic, built-in math
functions and `min`/`max`/`mod` on them, `let` bindings of such) and the weights
do not sum to 1 within `1e-9`, the transition is now rejected, as it is when any
constant weight is outside `[0, 1]` or not a finite number (even beside
parameter weights). Before, `I --> { R : 0.5, Q : 0.7 } @ gamma * I` compiled
and drained `I` at `1.2 × gamma × I`, not the `gamma × I` written after `@`.
Weights that depend on a parameter, a table, a forcing or the state are not
checked; their sum scales the outflow (spec §9.1.2).

**Migration.** Make the weights sum to 1, most simply by writing the last one as
one minus the others:

```
recovery : I --> { R : 0.5, Q : 0.7 } @ gamma * I        # old: outflow 1.2 γI
recovery : I --> { R : 0.5, Q : 1 - 0.5 } @ gamma * I    # new: outflow γI
```

To change the total outflow, change the rate after `@` (`@ 1.2 * gamma * I`). A
weight outside `[0, 1]`, such as `{ R : 1.5, Q : -0.5 }` (which sums to 1 but
gave `Q` a negative rate), has no migration that keeps its meaning: write the
branch probabilities the model intends.

**Diagnostic.** E423, "transition 'recovery': the destination weights are not a
probability distribution: they sum to 1.2, not 1, …"; for a weight out of range,
"… the weight of R is 1.5, outside [0, 1]"; for `0 / 0`, "… is not a finite
number".

## 2026-11-17 — the one-step calendar rule: a single month or year step in a date position is its calendar date

**What.** Under `origin = date(...)`, one calendar step of a whole number of
months (or years, as twelve months) from a date the compiler knows (`origin`, a
`date(...)` literal, or a `let` of one) in a date position is now that calendar
date, as `add_calendar_months` computes it: _the one-step calendar rule_. The
spellings refused by the previous entry compile again, to the calendar date. A
model that compiled under the previous entry contains none of them, so no such
model changes value; a model last compiled before it does, by the change shown
(values from a 2020-01-01 origin; the "before" column is the average month,
365.2425/12 = 30.436875 days):

| spelling                                                   | compiled to before the previous entry | compiles to now                                |
| ---------------------------------------------------------- | ------------------------------------- | ---------------------------------------------- |
| `simulate { to = 2 'years }`                               | `t_end = 730.485` (2021-12-31 11:38)  | `t_end = 731` (2022-01-01)                     |
| `simulate { to = 18 'months }`, `to = 1.5 'years`          | `t_end = 547.86375`                   | `t_end = 547` (2021-07-01)                     |
| `simulate { from = 6 'months }`                            | `t_start = 182.62125`                 | `t_start = 182` (2020-07-01)                   |
| scenario `simulate { to = 30 'months }`                    | `t_end = 913.10625`                   | `t_end = 912` (2022-07-01)                     |
| `at [6 'months]` (interventions, events)                   | fires at 182.62125                    | fires at 182                                   |
| `trajectories { at = [6 'months] }`, emit `at`             | output time 182.62125                 | 182                                            |
| `value_at(I, 6 'months)`                                   | reads t = 182.62125                   | reads t = 182                                  |
| `breakpoints = [6 'months]`                                | breakpoint 182.62125                  | 182                                            |
| bspline `window = [0 'days, 6 'months]`                    | upper knot 182.62125                  | 182                                            |
| interpolated `times = [0 'days, 6 'months]`                | sample time 182.62125                 | 182                                            |
| `tau : instant in [0 'days, 6 'months]`                    | upper bound 182.62125                 | 182                                            |
| `if t >= 6 'months then … else …`, `t + 7 'days >= …`      | switches at 182.62125                 | 182                                            |
| scenario `set = { tau = 6 'months }` (`tau` an `instant`)  | `tau = 182.62125`                     | 182                                            |
| `tau : instant ~ normal(mu = 6 'months, sigma = 10 'days)` | prior mean 182.62125                  | 182; a scale such as `sigma` keeps the average |
| `simulate { to = 600 'months }`, origin 1891-01-01         | `t_end = 18262.125`                   | `t_end = 18262` (1941-01-01)                   |
| `at [date("2020-03-01") - 1 'months]`                      | E321                                  | 31 (2020-02-01)                                |
| `simulate { to = origin + 2 'years }`                      | E321                                  | 731                                            |

**Still refused (E321)**, each hint naming the rule and the explicit form: a
fractional month (`0.5 'months`); a calendar step mixed with days
(`date("2020-02-26") + 1 'years + 3 'days`, whose two orders give 2021-03-01 and
2021-02-28; the note shows both); two calendar steps
(`origin + 6 'months + 6 'months`, or
`add_calendar_months(origin, 6) + 1 'months`; the note shows a base where the
readings differ); a step from a date known only at run time (`t - 1 'months`,
`tau + 1 'months` with `tau` an `instant` parameter, `last_obs + 6 'months`, and
the time since or until such a date, `t - tau >= 6 'months` and
`tau - t <= 6 'months`, read as `t >= tau + 6 'months` and
`t >= tau - 6 'months`; `tau - t <= 6 'months` and `-(tau - t) >= 6 'months`
compiled to the average month before); a `let` whose body moves a date by a
calendar duration (`let landmark = origin + 6 'months`), which is an ordinary
expression, not a date position. A calendar cadence (`every = 1 'months`) is
still **E322**. Lengths keep the average month, as before. Without an origin
nothing changes. On the command line, `--to "last_obs + 6 months"` (and
`holdout_after` and `pfilter --score-from`, which share its grammar) on an
anchored model is now refused with the same hint, and so is a forecast's
`--horizon "6 months"`; each folded the average month. The time since a known
date now resolves: `t - date("2020-01-31") >= 1 'months` is `t >= 59`
(2020-02-29), where it was E321 (and `date(...) - t <= …` was E302).

**Migration.** None for a model that compiles under the previous entry. A
refused spelling's hint names its replacement: one step (`origin + 12 'months`),
the nested steps you mean
(`add_calendar_months(add_calendar_months(origin, 6), 6)`), the order you mean
(`add_calendar_years(date("2020-02-26"), 1) + 3 'days`), or a span in days
(`tau + 30 'days`). On the command line, write the day count:
`--to "last_obs + 183 days"`.

**Diagnostic.**
``error[E321]: `origin + 6 'months + 6 'months` in simulate.to takes two calendar
steps, and two steps of 6 months are not one step of 12``,
note
`from 2020-01-01 both give 2021-01-01, but from 2020-08-31 two steps give 2021-08-28 and one step gives 2021-08-31`,
hint
``the one-step calendar rule resolves a single calendar step. Write one step,
`origin + 12 'months`, or nest the steps you mean:
`add_calendar_months(add_calendar_months(origin, 6), 6)`.``
See "The one-step calendar rule" in `camdl docs dates`.

## 2026-11-16 — under an origin, a month or year in a date position is refused

**What.** Under `origin = date(...)`, a position that holds a date reads a bare
duration as `origin + D`, and a `'months` or `'years` literal there (directly or
through a `let`) is now **E321**. Most of these compiled silently with the
average month (365.2425/12 = 30.436875 days) and no diagnostic; values below are
from a 2020-01-01 origin:

| refused spelling                                           | compiled to before                   | write instead                                                                                      |
| ---------------------------------------------------------- | ------------------------------------ | -------------------------------------------------------------------------------------------------- |
| `simulate { to = 2 'years }`                               | `t_end = 730.485` (2021-12-31 11:38) | `to = add_calendar_years(origin, 2)` (731) or `730 'days`                                          |
| `simulate { from = 6 'months }`                            | `t_start = 182.62125`                | `from = add_calendar_months(origin, 6)` (182)                                                      |
| scenario `simulate { to = 30 'months }`                    | `t_end = 913.10625`                  | `to = add_calendar_months(origin, 30)` (912)                                                       |
| `at [6 'months]` (interventions, events)                   | fires at 182.62125                   | `at [add_calendar_months(origin, 6)]`                                                              |
| `trajectories { at = [6 'months] }`, emit `at`             | output time 182.62125                | `at = [add_calendar_months(origin, 6)]`                                                            |
| `value_at(I, 6 'months)`                                   | reads t = 182.62125                  | `value_at(I, add_calendar_months(origin, 6))`                                                      |
| `breakpoints = [6 'months]`                                | breakpoint 182.62125                 | `breakpoints = [add_calendar_months(origin, 6)]`                                                   |
| bspline `window = [0 'days, 6 'months]`                    | upper knot 182.62125                 | `window = [0 'days, add_calendar_months(origin, 6)]`                                               |
| interpolated `times = [0 'days, 6 'months]`                | sample time 182.62125                | `times = [0 'days, add_calendar_months(origin, 6)]`                                                |
| `tau : instant in [0 'days, 6 'months]`                    | upper bound 182.62125                | `tau : instant in [0 'days, 183 'days]`                                                            |
| `if t >= 6 'months then … else …` (any expression)         | switches at 182.62125                | `if t >= add_calendar_months(origin, 6) then …`                                                    |
| `if t + 7 'days >= 6 'months then … else …`                | switches at 182.62125                | `if t + 7 'days >= add_calendar_months(origin, 6) then …`                                          |
| scenario `set = { tau = 6 'months }` (`tau` an `instant`)  | `tau = 182.62125`                    | `set = { tau = add_calendar_months(origin, 6) }` (182)                                             |
| `tau : instant ~ normal(mu = 6 'months, sigma = 10 'days)` | prior mean 182.62125                 | `mu = add_calendar_months(origin, 6)` (182); a scale such as `sigma = 1 'months` keeps the average |
| `timepoints { peak = origin + 6 'months }`                 | accepted; the block is not emitted   | `peak = add_calendar_months(origin, 6)`                                                            |
| `if t - 1 'months > tau …` (an offset from `t`)            | 30.436875 subtracted                 | `t - 30 'days` (no calendar form: `t` is known at run time)                                        |
| recurring `{ every = … from = 6 'months … }`               | E322, with the cadence hint          | `from = add_calendar_months(origin, 6)` (now E321)                                                 |

Spellings already refused keep their code with new text: `date(a) + 6 'months`
in a date position, `last_obs + 6 'months` (now one diagnostic, where it was
followed by E100, E401 and E602), and a calendar cadence (E322, whose hint now
names `date_range(<start>, <end>, calendar_months = k)` in an `at` list). A
length keeps the average month: `dt`, forcing `period`, `step` and `lag`, a
sinusoidal `phase`, `via` means, `duration` parameter bounds and unit literals
in ordinary expressions are unchanged. Without an origin nothing changes.

Two forms are newly accepted. `simulate { from, to }`, a scenario's `to`, and an
output or emit `at` list fold instant arithmetic as an `at [...]` list does
(`to = origin + 90 'days` is 90; it was E401, gh#1129), and output and emit `at`
lists splice `date_range(...)` (it was E270). `value_at`'s time draws W325 for a
bare number, as an `at [...]` entry does (gh#1128).

**Migration.** Write the date: `add_calendar_months(origin, k)` or
`add_calendar_years(origin, k)` for a calendar step from the origin (any
`date(...)` works as the base), `date("YYYY-MM-DD")` for a fixed date, or an
exact span in days (`730 'days`) where the average length was meant. For a
monthly schedule, list the dates with
`date_range(start, end, calendar_months = 1)`.

**Diagnostic.**
`` error[E321]: calendar duration `2 'years` in simulate.to: under `origin` this
position is a date, and a date moves by calendar months or years only through
`add_calendar_months` or `add_calendar_years` ``,
hint
``for the date 2 calendar years after `origin` write
`add_calendar_years(origin, 2)`; for a fixed span write `730 'days` (≈ 2 'years).``
From a base known only at run time:
``error[E321]: calendar duration `1 'months` cannot move `t`, the model time,
whose date is known only when the model runs``.

## 2026-11-16 — periodic `on` ranges are model time when `step` is wider than one unit

**What.** In a range-form `periodic` forcing, the `on` endpoints are model time
in the model's `time_unit`, whether written with a unit (`7 'days`) or bare
(`7`). With `step` wider than one time unit the compiler used them as bin
indices instead: `period = 364 'days, step = 7 'days, on = [7 'days : 13 'days]`
switched on bins 7 to 13 (days 49 to 97) rather than bin 1 (days 7 to 13), with
no diagnostic. The endpoints are now converted to bins by `step`, and a range
that does not start on a bin edge or does not end on the last unit of a bin is
refused; it was warning W301, which is retired. The end of the period is now the
end of the last bin, so with `period = 365.25 'days, step = 1 'days` (365 bins)
a range ending at day 365 is refused instead of being cut to day 364. Apart from
that case, forcings with `step = 1 'days` in a daily model are unaffected.

**Migration.** Write each range from the first day of its first bin to the last
day of its last bin, in model time: with 7-day bins, `7:13` for the second week
and `0:13` for the first two. A range that read as bin indices is multiplied by
the step: the old `on = [1:2]` meaning weeks 1 and 2 is now `7:20`.

**Diagnostic.**
``error[E406]: periodic time function 'school': `on` range 7:100 does not line
up with the forcing's bins``,
with the hint naming the bin edges (ranges start at 0, 7, 14, … and end at 6,
13, 20, …).

---

## 2026-11-15 — a forcing evaluated outside its range is an error

**What.** An `interpolated` forcing (any `method`) is defined from its first
data point to its last, and a `bspline` on its window. A run that evaluated one
outside that range held its end value silently (a `bspline` printed the info
notice `spline-held-past-window`). Such a run is now refused by every command
that runs a model, naming the forcing, its range and the side it was evaluated
on. The check reads the times actually evaluated, with `lag` applied.
`piecewise` and the periodic kinds are unaffected.

A lagged data-table forcing is the case most likely to meet this unexpectedly.
With `lag = ℓ` the forcing is read at t − ℓ, so a forcing whose data start where
the run starts is read ℓ before its first data point from the first step, and
the run is now refused at its start, even though the data cover the run's span.
Before, it held the first data value over the first ℓ of the run.

**Migration.** Extend the forcing's data or window to cover the run, or end the
run within it. Where holding the end value is what the run means (a forecast
past a `bspline` window anchored on `last_obs`, say), pass
`--allow-forcing-extrapolation`, or set
`[config] allow_forcing_extrapolation =
true` in the fit config: the values held
are exactly the values held before, with one warning per forcing, and `run.json`
records the override. For a lagged forcing whose data start at the run start,
extend its data back to `t_start − ℓ` (with `lag = 10 'days` and a run from t =
0, a row at t = −10), or start the run ℓ later; the override holds the first
data value over that first ℓ, as before.

**Diagnostic.**
``error: forcing `beta_t` was evaluated after the end of its
window (it is defined on t = 0 to t = 120, its window).``

---

## 2026-11-09 — an unknown name in a `where` guard is an error

**What.** A `where` guard compares index variables with each other or with a
dimension level. A name that was neither — in practice a misspelled level — was
compared as a string that equals no level, so `where b != adlut` was true for
every instance and `where a == chld` for none. The first emitted the instances
the guard was written to exclude, with no diagnostic; the second emitted
nothing, under warning W200 only. Both are now **E217**, on a declaration's
guard and on a `sum(… where …)` predicate alike.

**Migration.** Correct the spelling of the level: `where b != adlut` →
`where b != adult`. A model whose guards name only index variables and declared
levels is unaffected.

**Diagnostic.**
`error[E217]: infection: where guard references 'adlut', which is neither one of this declaration's index variables nor a level of any dimension`

---

## 2026-11-06 — an observation may not pool a population stratum by a bare name

**What.** Where a value is scored against data, pooling a stratum declared in
`dimensions {}` must be stated. `projected = I` on an age-stratified `I`
compiled and scored every row against `I_child + I_adult` — one reporting rate
across age groups, asserted silently. It is now **E280**, the code
`incidence(infection)` on a stratified family has had since 2026-06-10. The same
holds for a bare name anywhere in the projection (`I / N_tot`,
`prevalence(of = I, among = …)`, `sum(a in age, I[a] + R)`) and for a `let`
whose body pools by a bare name: `let N = S + I + R` read by a projection is
E280 at the use. Model dynamics are unchanged — a bare `I` in a rate, or a `let`
read only by rates, is the total as before. Residence structure created by
`via erlang` may still be omitted (`I` on a staged, otherwise unstratified
compartment pools its stages); hand-rolled staging declared in `dimensions {}`
is a population stratum and may not.

**Migration — IR-identical.** State the pooling; the value is unchanged:

- `projected = I` → `projected = sum(I)`, or `sum(a in age, I[a])`
- `let N = S + I + R` read by a projection → `let N = sum(S + I + R)`, or
  `sum(N)` at the use
- on an indexed stream `prev[a in age]`, if each row is its own stratum,
  `projected = I` was scoring every row against the total — index it,
  `projected = I[a]` (a different, and usually the intended, model)

**Diagnostic.**

```text
error[E280]: observation 'prev': the bare name `I` pools 'I' over age into the scored value without saying so
  = hint: pooling a population stratum where a value meets data is a modelling decision, so state it:
          write `sum(I)` for the total, or `sum(a in age, I[a])` to reduce each axis by name
```

## 2026-11-06 — `prevalence(X)` is removed; `prevalence(of = …, among = …)` is a checked proportion

**What.** `prevalence(X)` returned exactly `X` — the same projection, a count —
under a name that promised a proportion, and `prevalence(X1, X2)` returned
`X1 + X2`. Both forms are removed (**E356**). `prevalence` now takes two keyword
arguments and means the proportion: `prevalence(of = X, among = Y)` is `X / Y`,
the same value and IR, plus three checks plain division does not get — every
cell `of` reads must be one `among` reads (**E357**), both sides must collapse
the same dimensions (**E358**), and neither side may read a flow (**E359**).
Plain division stays legal and unchecked. `prevalence` has no pooling argument:
`sum` pools, on each side.

**Migration — mechanical, IR-identical.** Drop the call; the value and the IR
are unchanged:

- `projected = prevalence(I)` → `projected = I` (on a stratified `I`,
  `projected = sum(I)` — see the entry above)
- `projected = prevalence(I[child])` → `projected = I[child]`
- `projected = prevalence(Y1, Y2)` → `projected = Y1 + Y2`

**Migration — the proportion form changes the projection's dimension, and is a
modelling decision.** Rewriting `prevalence(I)` as
`prevalence(of = I, among = N)` is not the same stream: a count becomes a
dimensionless fraction, so every likelihood argument that reads `projected` must
be rechecked. A proportion into a count family (`poisson(rate = …)`,
`neg_binomial(mean = …)`) is **E304**; it belongs in a probability slot —
`binomial(n = tested, p = projected)`, `beta_binomial`, `beta(mean = …)` or
`bernoulli(p = …)` — and the `n` the data supplies is the number tested, not the
model's population. Which likelihood the stream should have is a judgment about
the surveillance system, so this cannot be applied mechanically: keep the count
form when the data are counts, and move to the proportion only when the column
is a proportion (or a positives-out-of-tested count).

**Diagnostic.**

```text
error[E356]: observation 'prev': `prevalence(I)` was removed — it returned a count, not a proportion
  = hint: for the same value, drop the call:
              projected = I
          for an actual proportion, name the denominator:
              projected = prevalence(of = I, among = <denominator>)
```

## 2026-11-07 — Units in bounds, tables and times are checked

**What.** Three places held a unit literal or a unit annotation that the
dimension check never saw, so a value in the wrong dimension was read as a bare
number. A parameter bound (`g : rate in [0.05 'days, 1]` gave a lower bound of
0.05 per day). A table's unit annotation (`mu : age 'per_day = [cov, cov]` let
its cells take whatever dimension their use implied). And every time the
compiler reads as a number: a schedule's `every`, `from`, `to` and `at_day`, a
trigger `window`, a reactive intervention's `after` and `cooldown`, and the
`simulate` and output times (`after = 21 'per_day` was 21 days). Each is now
checked; a time or a bound in another unit of the right dimension is converted
as before.

**Migration.** Write the value in its own dimension (`after = 3 'weeks`,
`in [0.05 'per_day, 1 'per_week]`), or as a bare number in model units; give a
unit-annotated table cells of the annotation's dimension.

**Diagnostics.** E316 for a bound, E302 at the table value, E315 for a time.

---

## 2026-11-06 — A typed `let` is held to its annotation

**What.** The kind or `dim` clause on a `let` whose body is not a constant
(`let flow : rate = gamma * I`) was accepted and then ignored: the body was
inlined with whatever dimension it had. It is now enforced at every use, so a
body whose dimension differs from the annotation is refused.

**Migration.** Fix whichever is wrong. If the body is right, correct the
annotation (`let flow : positive dim P/T = gamma * I`) or drop it; if the
annotation is right, fix the body.

**Diagnostics.** E318, located at the `let`.

---

## 2026-11-06 — One literal rule; typed constants take a `dim` clause

**What.** A numeric literal is dimensionless, with two exceptions: zero takes
any dimension, and a literal, or arithmetic of literals, that is a whole
additive term of a rate, a derivative, a balance, an initial value, a
count-valued likelihood argument, an intervention count or a quantity threshold
takes that position's dimension (`I = 10`, `S = N0 - 50`, `S = 0.95 * 10000`, a
constant importation `beta * S * I / N + 0.5`). A ratio of literals no longer
takes whatever dimension its context needs: `(1/730) * R` in a rate was a rate,
and is now refused, like `0.0001 * S * I` always was. A literal coefficient that
carries a dimension is a typed constant, which now accepts the parameter's `dim`
clause.

**Migration.**

| Old                        | New                                                                                     |
| -------------------------- | --------------------------------------------------------------------------------------- |
| `@ (1/730) * R`            | `let waning : rate = 1 / (730 'days)`, then `@ waning * R`                              |
| `@ (1/10000) * S * I`      | `let b : positive dim P^-1*T^-1 = 0.0001`, then `@ b * S * I`                           |
| `final((1000 - S) / 1000)` | `let N0 : count = 1000`, then `final((N0 - S) / N0)`; or `final(1 - S / (1000 'count))` |

A number's dimension comes from where it stands, never from what it is combined
with: guessing it from a neighbour would also accept `I + 1e-6` in a rate, a
constant added to a count by mistake. Prefer a typed constant for a named
quantity, written once; a unit literal suits a one-off value.

**Diagnostics.** The rate, derivative or initial value reports its usual code
(E300, E306, E313); a bare number combined with a dimensioned operand is E302,
whose hint names both forms. A typed constant whose unit literals disagree with
its `dim` clause is E282.

---

## 2026-11-06 — Unit literals keep their meaning in constants and products

**What.** Three fixes to how a unit literal is read. `'count` now has dimension
P wherever it appears, so `gamma * 5 'count` is a population rate (it was a
per-capita rate, refused as E300). A typed constant whose unit literals give it
a dimension other than its kind's is refused: `let tau : rate = 30 'days` was
accepted as the number 30.0 of kind rate, with the literal's dimension dropped.
And a parenthesized unit literal after `/` is no longer E107: `I / (5 'days)` is
unambiguous and compiles; `I / 5 'days` is still E107.

**Migration.**

| Old                          | New                                                                 |
| ---------------------------- | ------------------------------------------------------------------- |
| `let tau : rate = 30 'days`  | `let tau : duration = 30 'days`, or `let r : rate = 1 / (30 'days)` |
| `let n : count = 5 'per_day` | the kind the value has                                              |

**Diagnostics.** A typed constant whose unit literals disagree with its kind is
E282.

---

## 2026-11-05 — an indexed transition family whose members are identical is refused

**What.** Every member of an indexed transition family is its own flow. A family
whose binder appears in neither its compartments nor its rate expanded to
identical transitions and ran the flow once per member, with no diagnostic:
`inf[r in round] : S --> I @ beta * S` on unstratified `S`, `I` ran at
`2 beta S`. A transition family that expands to two members with the same
stoichiometry and the same rate is now **E422**, naming the binder that fails to
distinguish them (gh#482). Families that index a compartment or a parameter by
the binder, look up a table by it, or use a guard leaving one member are
unaffected.

**Migration.** Use the binder, or drop it.
`inf[r in round] : S --> I @ beta * S` → `inf : S --> I @ beta * S` if one flow
was meant, or `inf[r in round] : S[r] --> I[r] @ beta * S[r]` with `S`, `I`
stratified by `round` if each level has its own flow.

## 2026-11-05 — an indexed effect family whose members are identical is refused

**What.** Every member of an indexed intervention, event or reactive family
fires. A family whose binder neither its action nor its schedule uses expanded
to identical members and applied the action once per member, with no diagnostic:
`sia[r in round] : transfer(count = n, from = S, to = V) at [10]` moved `2n`. A
family that expands to two members with the same actions and the same schedule
is now **E421**, naming the binder that fails to distinguish them (gh#482).
Models that used the binder in the action, the schedule, or a guard leaving one
member are unaffected.

**Migration.** Use the binder, or drop it.
`sia[r in round] : transfer(count =
n, from = S, to = V) at [10]` →
`sia : transfer(count = n, from = S, to = V) at
[10]` if one transfer was meant,
or `sia[r in round] : transfer(…) at
[t_start[r]]` if each round has its own
date.

## 2026-11-05 — Brackets after a kind mean size; dimensions are a `dim` clause

**What.** A parameter's dimension is written with a `dim` clause after the kind:
`b : real dim T^-1`, `alpha : positive dim 1`, `mu : positive dim P/T`. Brackets
directly after a kind now mean a parameter family's size (`b : real[6]`, which
lands with parameter families), so they no longer give a dimension. A unit
literal is no longer accepted on a parameter declaration: it carries a scale,
and a parameter's value is always in the model's `time_unit`, so the scale was
silently dropped (`gamma : positive 'per_year` compiled to the same IR as
`'per_day`, gh#1006). `dim` is now a keyword.

Dimension inference also became complete for products of unknowns, and forcing
arguments and initial conditions are now dimension-checked (E312, E313), so
fewer parameters need a `dim` clause at all.

**Migration.**

| Old                      | New                    |
| ------------------------ | ---------------------- |
| `x : real [1]`           | `x : real dim 1`       |
| `x : real [1/T]`         | `x : real dim 1/T`     |
| `x : positive [P*T^-1]`  | `x : positive dim P/T` |
| `x : positive 'ratio`    | `x : positive dim 1`   |
| `x : real 'count`        | `x : real dim P`       |
| `x : positive 'per_year` | `x : positive dim 1/T` |
| `x : rate 'per_day`      | `x : rate`             |

The dimension is unchanged by the rewrite, and so is the IR. A `'per_month` or
`'per_year` parameter's value was always read per `time_unit`; if you supplied
values on the unit's own scale, convert them.

**Diagnostics.** A dimension in brackets is E116; a unit literal on a parameter
E117; `kind[1]` E417 ("a parameter family needs at least two cells"; if it was a
dimension, write `dim 1`); `kind[n]` with n ≥ 2 E119 until parameter families
land; a `dim` clause on a kind that fixes its dimension E281. Each refusal
carries a machine-applicable fix-it under `--json-errors`. A model that uses
`dim` as an identifier must rename it.

---

## 2026-10-29 — `bspline` forcing with estimable coefficients

**What.** A new forcing kind, `bspline`: a clamped B-spline over a window, β(t)
= Σₖ cₖ Bₖ(t) (or exp of it with `link = log`), held at its end value past the
window. Knots come from `window = [a, b]` with `n_basis`, or from explicit
`breakpoints`; window ends may be dates or observation anchors. Coefficients may
be parameters and carry emitted gradients, so PGAS with NUTS, IF2 and the
particle filter can estimate them. `periodic_spline` coefficients are now live
parameters too, and `periodic_spline` accepts `link`. A run whose horizon passes
the window end prints the notice `spline-held-past-window` (language spec,
"B-spline forcing").

**Guidance.** Keep `n_basis` small, five or six. Explicit coefficients have
independent priors, so nothing ties neighbouring coefficients together: with
twelve, the posterior median of β(t) wandered up to 0.55 in log β from the truth
on the benchmark outbreak
(`docs/dev/notes/2026-10-29-explicit-bspline-measurement.md`).

**Known limitation: stuck chains under the default starts.** With
`starts = "from_prior"` (the default when every coefficient has a prior), some
chains settled in a region that fits the data far worse and stayed there; β(t)'s
R̂ was 1.18–1.50 on the benchmark recovery datasets, and `fit summary` flags it.
Workaround: start the chains from distinct good points, for example from IF2
fits (`starts = { from_mle = "<IF2 fit>" }`, or one `from_params` fit per
chain), and give IF2 an explicit small `rw_sd` (0.05 on the coefficients; the
automatic step can make every particle infeasible).

**Not yet available.** `coefs = smooth(level, slope, scale, modes, per)`, a
penalized form with a calibrated prior on curvature, compiles but every `camdl`
command refuses it: "forcing `beta_t`: `coefs = smooth(...)` is not yet
available in this release". Use explicit coefficients.

**Also.** An estimated `real` declared without a range and given no `start` no
longer fails `fit run` with "has no value": its placeholder start is a draw from
its prior.

**Diagnostics.** E408 (knot and coefficient shape), E409 (unknown argument),
E411 (unknown `link`), E301 (a dimensioned coefficient under `link = log`), E600
(a parameter in a knot).

---

## 2026-10-27 — a typed constant `let` is a model constant, not a parameter

**What.** A typed `let` with a constant body (`let omega : rate = 0.01`)
compiles to the IR's `constants` section and is read through a constant
reference; it is no longer an IR parameter (IR 0.41). It holds its declared
value in every run. No `[fixed]`, `[estimate]`, `--fixed`, `--fixed-file`,
`--param`, `--params`, `--sweep`, draws column, `camdlc --set` or scenario `set`
can name it, even at its declared value, and `fit run` no longer demands a
`[fixed]` entry for it (gh#965). The dimension checker still reads its declared
kind. `camdl fit summary --parameters` lists the model's constants, with their
values and prose, under their own heading after the parameter legend.

**Migration.** Delete the constant's line from every fit config's `[fixed]`,
params file and scenario. A constant you do want to set from outside becomes a
parameter: `let omega : rate = 0.01` → `omega : rate` in `parameters { }`, with
its value supplied by `[fixed]` or a scenario.

A fit's `mle_params.toml` written before this change lists the constant beside
the parameters. Used as `--fixed-file` or `--params`, its entry is ignored, with
an info notice, when the file's values still match its
`[provenance]
content_hash` and the entry equals the model's declared value. A
differing value, an edited file, or a hand-written file naming a constant is
refused.

**Diagnostic.** The command's ordinary unknown-parameter refusal, with this
hint:

```
hint: `omega` is a constant of the model (`let omega : rate = 0.01`), not a parameter; declare it in `parameters {}` to set it from outside
```

In a model's own `scenarios { }`, E268 carries the same advice.

## 2026-10-25 — every chain index a fit shows counts from 0

**What.** A fit's chains are numbered `0 … N-1` on every surface that names one:
the `chain_N/` directories, the progress and refusal lines, `chain_starts.tsv`'s
`chain_id`, `fit_state.toml`'s `best_chain` and `chain_eval_ids`, `run.json`'s
`inputs.best_chain`, `mle_params.toml`'s `[provenance] chain`, every
`fit summary` table (text, json, md, latex), `--exclude-chains`, the `chain`
column `camdl predict --by-chain` adds, `progress.json`'s per-chain rows and
`cross_chain_compat.json`'s `chains`. They were numbered from 1, while the
`chain` column of `draws.tsv` and `trajectories.tsv` — the join key — was
numbered from 0, and the conversion between the two bases was written by hand at
every site. The same off-by-one was fixed site by site four times (gh#781,
gh#823, gh#910, gh#972) and was still open at three more (gh#978, gh#979,
gh#981, gh#913). With one base there is nothing to convert. `draws.tsv`,
`trajectories.tsv` and `simulate`'s `draw`, `replicate` and `point_id` columns
already counted from 0 and do not change (`docs/camdl-run-spec.md` §2, "One
index base"; gh#990).

Two labelling defects close with it: the scout-convergence refusal, the
per-chain loglik-eval table of `fit summary --format json|md|latex` and the
per-chain `chains` table now label every row by the chain's own number, read
from `chain_eval_ids` or from the `chain_N/` directory, rather than by its
position in a vector that IF2 has already dropped PF-degenerate chains from
(gh#978, gh#981, gh#913).

**Migration.** Every consumer that joins on a chain number shifts by one:
`--exclude-chains 3,5` now names the chains that were `4,6`; a script that
opened `chain_<k>/` for the chain `fit summary` called `k` opens the same
directory, because both moved together; a script that opened `chain_<c+1>/` for
a `draws.tsv` row with `chain = c` now opens `chain_<c>/`. A stored fit written
before this change — `chain_1/ … chain_N/` with no `chain_0/` — is refused with
a message naming this change, rather than read with every chain shifted, by
`fit summary` (every `--format`), `camdl predict`, `fit table --quantity`,
`compare` when it derives the fit's prequential (an explicit `prequential.json`
is read as given), `simulate --draws posterior`, and `fit run --resume`, which
refuses the base leaf before any chain state is copied; re-run the fit. A plain
`fit table` without `--quantity` reads no chain and lists the fit as before.
`progress.json`'s `numbering` and `cross_chain_compat.json`'s `chain_numbering`
now read
`counted from 0, matching the chain_N/ directories
and draws.tsv's chain column`.

**Diagnostic.** `error: --exclude-chains: chain 4 not in this fit (chains 0..3)`
on a four-chain fit under the old habit of naming the last chain `4`; and, on a
leaf written before the change:
`this leaf was written by a camdl that counted chains from 1 (it holds chain_1/
and no chain_0/) … Re-run the fit`.

---

## 2026-09-09 — a projection may divide two flow sums; a projection that divides transition rates is refused

**What.** A stream that measures "of this window's events, what fraction were of
kind A" — community deaths among classified deaths, positives among tests,
deaths among cases — is the ratio of two flows accumulated over the same window.
It now compiles: `projected` accepts exactly one division whose two sides are
each a unit-weighted flow sum (a single `incidence(tr)`, added terms, or
`sum(v in dim, incidence(tr[v]))`), and lowers to the new `flow_ratio` IR
projection. The stream is interval-valued — it declares `covers` like any
incidence stream (E350 without it) — and dimensionless, so it pairs with
`binomial`, `beta_binomial`, `beta` and `bernoulli`; a count family refuses it
(E304). A window in which no denominator event occurred projects `NaN`: a row
with `n = 0` scores exactly `0`, a row with `n > 0` is refused and the refusal
names the argument.

Two things tighten in the same change. A projection that divides transition
_rates_ — `mu_c * I / (mu_c * I + mu_f * H)`, the only spelling that compiled
before — is an instantaneous hazard ratio read at the row's time label, not the
share of the window's events. It fitted without complaint and was 7–27 % below
the window fraction on a simulated epidemic, worst at the peak. It is now
**E352**, which names both spellings. And a `where` guard that prunes every
level of one side of a ratio is **E351** rather than a silent `x / 0`.

**Migration.** Old, an instant reading that fitted silently:

```camdl
comm_frac {
  columns     { time : time, comm_deaths : count, n_deaths : count }
  projected   = mu_c * I / (mu_c * I + mu_f * H)
  comm_deaths ~ binomial(n = n_deaths, p = projected)
}
```

New, the fraction of the window's events — the likelihood line does not move,
and `covers` is the one new line (which day a weekly label names: spec §12.1.1):

```camdl
comm_frac {
  columns     { time : time, comm_deaths : count, n_deaths : count }
  covers      = ending_on(time, 7 'days)
  projected   = incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))
  comm_deaths ~ binomial(n = n_deaths, p = projected)
}
```

If the instantaneous hazard ratio really is the quantity meant, say so —
`projected = prevalence(mu_c * I / (mu_c * I + mu_f * H))` — and declare no
`covers`.

A term in the rate ratio that is not a transition's rate — an import rate `iota`
added to a hazard, say — has no flow to accumulate. Give it a transition of its
own (`import_deaths : --> Dc @ iota` accumulates as `incidence(import_deaths)`
on both sides), or drop it if it was only there to keep the denominator away
from zero: a zero denominator is scored as `NaN` under the rule above, not
divided by zero.

**Diagnostic.** The old spelling is refused, with the two replacements in the
hint:

```
error[E352]: observation 'comm_frac': `projected` divides transition rates — `mu_c * I` is
  the rate of `die_comm`, `mu_f * H` is the rate of `die_fac` — so it is read at the row's
  instant, not accumulated over its window
  = hint: if the column is the fraction of the window's events, write the flows and declare `covers`:
              projected = incidence(die_comm) / (incidence(die_comm) + incidence(die_fac))
          if you mean the instantaneous ratio of hazards, say so:
              projected = prevalence(mu_c * I / (mu_c * I + mu_f * H))
```

Everything else E341 refused stays refused, by name: a weight on either side
(`rho * incidence(a) / …`), a state read on either side (`incidence(a) / N`), a
constant numerator, subtraction inside a side, and a second division.

---

## 2026-09-06 — `condition_from` and W329 are removed

**What.** The `fit.toml` key `condition_from` — a string or a per-stream table,
mirrored by `--condition-from` on `fit run`, `pfilter` and `profile` — opened an
undeclared incidence stream's first bin somewhere other than `simulate.from`, so
that a warm-up before the data was simulated but not scored. W329 was the guard
that refused a fit whose first bin was anomalously wide without it. Every
incidence stream now declares what each row covers (the entry below), and a
declared first period opens where it says, so neither has a job left: the
warm-up before the first row is discarded without a separate setting. Both are
removed.

**Migration.** Delete the key (and the flag). Give the stream its `covers = …`
line or `window_start`/`window_stop` columns; the first period's start is where
scoring begins. A first period opening before `simulate.from` is an error naming
both times — move `simulate.from` back, or drop the rows the run cannot cover.
To score the warm-up deliberately, state it in the file: a first row whose
`window_start` is `simulate.from`.

**Diagnostic.** A leftover key, at the top level or under `[data]`, is a hard
error rather than an unknown-field rejection:

```
condition_from = ... is no longer a fit.toml key: an incidence stream now states
what each row covers (`covers = ...` or window columns in the model), and a
declared first period opens where it says, so the warm-up before the first row
is discarded without a separate setting. Delete the key.
```

A leftover `--condition-from` flag is an unknown-argument error from the CLI. An
incidence stream that declares neither `covers` nor window columns is **E350**
(the entry below).

---

## 2026-09-05 — an observation stream can state what each row covers

**What.** An incidence stream can now declare the period each of its rows
covers, rather than having one inferred from the spacing between rows. Four
forms, and `covers` becomes a reserved word:

```camdl
cases {
  columns   { time : time, cases : count }
  covers    = day(time)                    # row D covers [D, D+1)
  projected = incidence(infection)
  cases     ~ poisson(rate = projected)
}
```

| form                                   | the row covers          | `D = 11 Jul`                 |
| -------------------------------------- | ----------------------- | ---------------------------- |
| `covers = day(time)`                   | `[D, D+1 day)`          | `[11 Jul, 12 Jul)`           |
| `covers = starting_on(time, 7 'days)`  | `[D, D+7 days)`         | `[11 Jul, 18 Jul)`           |
| `covers = ending_on(time, 7 'days)`    | `[D−6 days, D+1 day)`   | `[5 Jul, 12 Jul)` — 11th in  |
| `covers = closing_at(time, 7 'days)`   | `[D−7 days, D)`         | `[4 Jul, 11 Jul)` — 11th out |
| `window_start` + `window_stop` columns | exactly `[start, stop)` | as written                   |

`ending_on` and `closing_at` differ by a whole day. "Week ending 11 July"
includes the 11th; "closing at 11 July" makes the 11th the boundary, excluded
from this row and opening the next. `closing_at` is the reading of a file whose
labels are closing boundaries — pomp's accumulator convention, and what camdl's
own `simulate --obs` has always written.

The width in `starting_on` / `ending_on` is a fixed duration. A width that
varies row to row is stated with the window columns instead — there is
deliberately no form taking the width as a data column, since that would say the
same thing while needing its own convention about whether the labelled day is
counted.

`window_start` / `window_stop` are new `columns { }` roles. They are the
declaration on their own — a stream carrying them does not also write
`covers = ...` — and they are the only form that can state a gap between
consecutive rows, or a width that changes row to row.

**Migration.** Declaring is required: an incidence stream with neither
`covers = …` nor window columns is **E350**, whose hint names every form. There
is no default, because no default is right — the same date column means three
different spans depending on the source. A prevalence or state-reading stream
declares nothing; a `covers` line or window columns there is **E348**.

**Whether declaring changes your numbers depends on what your file meant.** An
undeclared stream was scored over `(previous row, this row]` — a window nobody
wrote down. For a file whose labels are closing boundaries (anything
`simulate --obs` wrote, anything derived from pomp) that window was right, and
`closing_at(time, <spacing>)` states it with no change to the fitted numbers.
For a file labelled by the day the count describes, that window read the count
one day early; `day(time)` moves the scoring onto the day the label names, and
the fitted numbers move by one bucket — the correction, not a regression. Say
which file you have; do not shift a time column to make a form fit.

**A declared first period opens where it says, not at `simulate.from`.** A
stream's first bin opens at its first period's start, and the warm-up before it
is simulated but not scored. The `fit.toml` key `condition_from`, which used to
hand-place that boundary, and the W329 guard that demanded it, are removed (the
2026-09-06 entry above). A first period opening _before_ `simulate.from` is an
error — that time is never simulated.

**`ic_free = true` now omits the first _observed_ row.** IC-free inference
leaves the first observation out of the log-likelihood — the term that pins the
initial state. The omission is keyed on the first row that carries a value, not
on the first boundary of the axis: a declared first period opening after
`simulate.from` puts a boundary there where nothing is scored, and a file that
begins with an `NA` row has a hole there. A fit whose data began with a hole
used to skip that hole's zero and count the real first row; it now skips the
real first row. This is the one number in the migration that moves for a reason
other than a window shift, and only for `ic_free` fits with a leading hole; the
new value is the one the option describes.

**A gap between rows means different things under different forms.** Under `day`
/ `starting_on` / `ending_on` every row's window follows from its label, so two
consecutive rows whose windows do not touch can only mean a row is missing — and
a missing row is exactly what used to widen the next bin silently. It is now
refused, naming both windows and the uncovered span; write the unobserved row as
`NA` (a hole: no likelihood term, but the window is kept). Under
`window_start`/`window_stop` a gap is a statement: the flow over the uncovered
span belongs to no row and is discarded, the same as an `NA` row closing that
bin unscored.

**Diagnostics.** `E347` — more than one set of temporal columns (a `: time`
column and window columns together, half a window pair, `covers` alongside
window columns), or `covers` naming a column that is not the stream's time
column. `E348` — `covers` or window columns on a stream whose `projected` reads
an instant; a state reading has no window. `E349` — a malformed form: unknown
name, `day(...)` given a width, `starting_on`/`ending_on` missing one, or a
width naming a data column rather than a duration (use the window columns for
that).

---

## 2026-09-04 — a timezone offset on a date is _rejected_, not discarded

**What.** A trailing zone designator on an ISO date — `Z`, `z`, `+HH:MM`,
`-HH:MM` — used to be accepted and silently dropped, reducing the string to its
civil date. It is now a hard error, in a `date()` literal, in `origin`, and in a
`--data` time column alike:

```
origin = date("2026-07-01+01:00")   # was: origin = 2026-07-01.  Now: E223
```

```
time              cases
2026-07-02+01:00  22               # was: read as 2026-07-02.  Now: a load error
```

camdl models civil calendar dates and has no timezone semantics. A bare date is
already zone-free and unambiguous, so an offset is information camdl has chosen
not to represent — and accepting the cell while deleting the offset is the one
response that cannot be right, because it changes what the data says without
telling anyone.

**Migration.** Strip the offset and supply the civil date you mean:
`2026-07-02+01:00` → `2026-07-02`. If rows in one file carry different offsets,
decide upstream which civil day each observation belongs to; camdl cannot make
that call for you, which is precisely why it now refuses to guess. Nothing about
multi-country pooling changes — civil dates from any set of zones still align on
one axis, they just have to arrive as civil dates.

**Diagnostic.** `E223` for a model-side `date()` / `origin`; a located loader
error naming the line, the cell and the offset for a `--data` column. Both name
the offset and the civil date to write instead.

**Not `+0.25d`.** The fractional-day suffix in camdl's own `--dates` output is a
different trailer with a different future (gh#839); it is not a zone designator
and does not get this message.

---

## 2026-08-25 — a `#'` block at the top of a file documents the MODEL

**What.** A `#'` doc comment had to attach to a declaration; at file scope it
was a syntax error (`E001`). A `#'` block in the file's leading comment header —
every line above it blank or a comment, so no declaration has started — now
documents the model itself:

```
#' National SEIR with a facility-death delay: cases and deaths come from one
#' confirmation flow, deaths lagged through an isolation compartment.
#' @base bvd_national_twocfr.camdl
#' @adds nothing
#' @changes f_cfr_unret becomes free with a beta(2,2) prior

time_unit = 'days
```

It reaches `camdlc inspect`, both `camdl render` projections (`doc` in the JSON
shape), the `fit.meta.json` sidecar, and `camdl fit summary`.

Inside this block, and only here, the tag vocabulary is **open**: `@symbol` and
`@ref` behave as they do on a declaration, and any other `@tag` line is kept
verbatim as free text. `@base` / `@adds` / `@changes` are a convention for
recording where a variant came from; nothing validates them, and no check is
made that the parent file exists. On a declaration the vocabulary stays closed
(`@default 0.3` is still `E111`).

**Migration.** None required — this only accepts what used to be rejected. A
model header written as ordinary `#` comments keeps working; promoting it to
`#'` is what makes it readable by every tool. Two things to know:

- A `#'` block anywhere else at top level is still `E001`. The rule is
  positional, not "anywhere before the first declaration you like".
- In a file whose first declaration is a top-level `let`, the header block
  documents the model and that `let` is undocumented. Put the `let` after
  another declaration if you want a doc on it.

**Not `description`.** `description = "…"` is a string inside the model, so it
is part of run identity and editing it re-keys every fit. The `#'` block rides
the IR envelope, outside the hashed model, so correcting it costs no fits — it
is where a model's real description belongs.

---

## 2026-08-24 — `init { }` accepts `~`: an initial condition may be DRAWN

**What.** `init { }` used to accept only `compartment = expr`. It now also
accepts `compartment ~ D(kw = ...)`, which says the compartment starts at a draw
from `D` rather than at a computed value:

```
init {
  I ~ poisson(rate = I0)   # the number introduced is a draw around I0
  S = N0 - I               # reads the DRAWN I, so S + I = N0 on every draw
}
```

Nothing about `=` changed, and no existing model needs to move.

The admissible laws are chosen by the compartment's kind: an integer compartment
by `poisson(rate = ..)`, `binomial(n = .., p = ..)` or
`neg_binomial(mean = .., r = ..)`; a `: real` compartment by
`normal(mean = .., sd = ..)`. The entries are evaluated in dependency order, so
a deterministic entry reads what the laws above it drew.

**Migration.** None required. Where a model previously wrote a point estimate of
an introduction size (`init { I = I0 }`) and let the filter absorb the
uncertainty, `I ~ poisson(rate = I0)` states that uncertainty instead — and
under `pgas` the law's parameters are then estimated with `log p(x₀ | θ)` in the
target, reported per sweep in the trace's new `initial_state_ll` column.

**Diagnostics.**

- `E343` — the named distribution is an observation likelihood, not an
  initial-state law (`bernoulli`, `beta`, `beta_binomial`). Those describe a
  measurement of a compartment, not the compartment itself.
- `E344` — the law does not match the compartment's kind (a `normal` on an
  integer compartment, a count law on a `: real` one), or `binomial`'s `p` names
  a parameter whose declared kind is not `probability`.
- `E345` — a law on the `balance { }` target. The balance stage overwrites its
  compartment after every substep, so the draw would be discarded.
- `E346` — a law on a compartment that `via hyper_erlang(...)` splits into
  weighted branches. Seed the branch first-stage cells directly instead.

**Also.** PGAS no longer INFERS an initial-state density. It used to attach a
Binomial term to whichever compartment a finite-difference probe found moving
with an estimated parameter — a decision that depended on the chain's starting
draw, so two chains of one fit could carry different targets (gh#719). That
probe is gone: the term is declared or it does not exist. A fit run before this
change on a model where the probe fired is **not numerically comparable** to one
run after it.

---

## 2026-08-20 — `incidence(...)` takes exactly one transition; add flows with `+`

**What.** A projection head `incidence(...)` names one flow. Giving it several
positional arguments is now `E203`, and giving it none is now `E250`. Both used
to compile. `incidence(a, b)` read only `a` and discarded every later argument
without a diagnostic, so a model observing two death flows fitted a likelihood
against one of them, at plausible-looking counts (gh#669). `incidence()` kept an
internal sentinel name and resurfaced downstream as an `E507` about an unknown
transition named `'?'`, which is nothing you wrote.

The comma form is reachable because the sibling head does sum:
`prevalence(X1, X2)` desugars to `X1 + X2` and still does. `incidence(...)` does
not, because a comma inside one head reads as "project these together" while
saying nothing about whether they are disjoint.

**Migration.** Add the terms explicitly. `incidence(a) + incidence(b)` is a
supported projection — it lowers to the same `cumulative_flow_sum` the family
sum produces, and the two compose.

```camdl
projected = incidence(die_community, die_facility)   # old: observed only die_community

projected = incidence(die_community) + incidence(die_facility)   # new
projected = sum(a in site, incidence(die[a]))                    # new, if one family
```

The union must be **disjoint** — naming one flow twice counts its events twice
and is `E342`. Two terms that look different can be the same transition once the
stream's binder is substituted: inside `cases[a in age]`,
`incidence(die[a]) + incidence(die[child])` collides on the child row.

A per-stratum **weight** inside the projection
(`sum(a in age, rho[a] * incidence(die[a]))`) is a different object and is not
supported yet (`E341`); a single reporting rate belongs in the likelihood.

**Diagnostic.**

````text
error[E203]: observation 'deaths': `incidence(...)` projects exactly one flow,
             but 2 were given (die_community, die_facility) — only
             'die_community' would be observed, and 'die_facility' would go
             unobserved
error[E250]: observation 'cases': `incidence(...)` needs a transition to project

---

## 2026-08-20 — `neg_binomial(mean = …)` must be a count, not a rate

**What.** The `mean` of `neg_binomial(...)` — and of the same family reached
through `zero_inflated(base = neg_binomial(...), pi = ...)` — is now dimension-
checked as a **count** (`[P]`): the expected number of events over the reporting
interval, exactly like `poisson(rate = …)` and `binomial(n = …)`. It was
previously inferred and discarded, while the `r`/`dispersion` argument beside it
was checked, so a `projected` holding a transition **rate** (`P·T⁻¹`) reached
the likelihood with no diagnostic. `projected` accepts an arbitrary expression
whose dimension is inferred, so nothing upstream objected either.

Why it matters: at a one-day reporting step a per-day rate and a one-day
accumulated count coincide numerically, so the wrong likelihood is close enough
to look like a refactor; at a weekly step it is wrong by roughly the window
length.

**Migration.** Accumulate the flow over the reporting interval instead of
evaluating its instantaneous rate.

```camdl
observations {
  weekly_cases {
    columns       { time : time, weekly_cases : count }
    projected  = gamma * I                  # old: a rate, P·T⁻¹ — now E304
    projected  = incidence(recovery)        # new: the count over the interval
    emit_schedule = every 7 'days
    weekly_cases ~ neg_binomial(mean = rho * projected, r = k)
  }
}
````

Scaling the projection by dimensionless factors is unaffected —
`mean = rho * (1.0 + gamma * q / tau) * projected` is still `[P]` and still
compiles. A bare numeric literal (`mean = 100`) is a count by context and is
exempt, as it already was for `poisson`'s `rate` and `binomial`'s `n`.

**Diagnostic.**

```text
error[E304]: observation 'weekly_cases': NegBinomial `mean` must have the
             dimension of a count (expected events over the reporting interval)
  = note: expected dimension P (population count), got P*T^-1 (population-level rate)
```

---

## 2026-08-13 — a scenario's `simulate {}` must set `to`, and only `to`

**What.** Inside `scenarios { … }`, a `simulate {}` block overrides the end time
and nothing else. `from` now joins `dt` and `integrator` as `E106`, and a block
that omits `to` — including an empty `simulate { }` — is `E106` too. Previously
`from` parsed and was silently discarded, and an absent `to` fell back to `0.0`,
so `simulate { from = 10 'days }` compiled to a scenario horizon of **zero**.
That was inert only because the runtime discarded the field; it is being wired
up (gh#561), which would have run those scenarios to `t = 0`.

The rule: a scenario overlays what leaves the **trajectory prefix** intact. `to`
qualifies; `from`/`dt`/`integrator` re-tile the substep grid and would mix
discretization error into every between-arm comparison.

**Migration.**

```camdl
scenarios {
  a { simulate { from = 10 'days  to = 120 'days } }  # old: `from` dropped
  a { simulate { to = 120 'days } }                   # new: set `from` once, top level

  b { simulate { } }                                  # old: compiled to t_end = 0.0
  b { simulate { to = 120 'days } }                   # new: state the horizon
  b { }                                               # new: or drop the block
}
```

**Diagnostic.**

```text
error[E106]: `from` is not a per-scenario override: set it once in the
             top-level `simulate {}` block
error[E106]: a scenario's `simulate {}` block must set `to`: it overrides the
             scenario's end time and nothing else
```

**Also new.** `W106` warns when a scenario's `to` is inert: under an explicit
`at = [...]` output list, when it selects exactly the times the model horizon
already would, so neither the trajectory nor any `quantities {}` reduction
changes.

---

## 2026-08-10 — a reduction must use its binder

**What.** `sum(v in d, …)` where neither the body nor the `where` predicate
mentions `v` is rejected with `E334`, located at the binder.

**Migration.**

```camdl
sum(b in age, I[a])     # old: accepted, and silently doubled on a 2-level age
sum(b in age, I[b])     # new: index the body by the binder
I[a]                    # new: or drop the reduction
```

**Diagnostic.**

```text
error[E334]: transition 'infection': reduction binder 'b' is never used, so
             `sum(b in age, …)` adds 2 identical copies of its body
  8│  … @ beta * S[a] * sum(b in age, I[a]) / N[a]
   │                        ~~~~~~~^
  = hint: index the body by 'b' (e.g. `… I[b] …`), or drop the reduction and
          write the body on its own — as written it multiplies by 2
```

**Why.** The reduction evaluates its body once per level and adds the results.
If the body does not depend on the binder, that is `|d|` copies of one term — on
a two-level dimension, exactly a silent doubling of whatever the term
contributes. Nothing said so, and the factor is invisible in the model text.

**What is still legal.** A binder used only by the `where` predicate:

```camdl
sum(q in patch where dist[p,q] < 50 and q != p, 1.0)   # neighbour count
```

The reduction depends on `q` through the predicate, which is what makes the
result meaningful. Only a binder used by neither the predicate nor the body
fires.

A binder that _shadows_ an enclosing binding keeps its own diagnostic, `E283`;
it is a different mistake and is reported first, so one mistake still gets one
error.

Increment A5 of `docs/dev/proposals/2026-07-31-aggregation-semantics.md`.

## 2026-08-10 — an indexed `let` must be indexed where it is used

**What.** A `let` that declares index binders or a shape may no longer be
referenced bare. `E299`, located at the use.

**Migration.**

```camdl
let N[a in age] = S[a] + I[a] + R[a]

… / N          # old: broken two ways, see below
… / N[a]       # new
```

**Diagnostic.**

```text
error[E299]: let binding 'N' expects 1 index but was given 0
  8│  infection[a in age] : S[a] --> I[a] @ beta * S[a] * I[a] / N
   │                                                             ^
  = hint: it is declared over [age] — index every axis, e.g. `N[child]`
```

**Why.** A bare reference inlined the body with nothing bound for the binder,
and what happened next depended on whether the body used it.

If it did, you got one error per reference in the body, none naming the mistake,
all naming identifiers you never wrote, with the caret on a `let` line that is
correct:

```text
error[E100]: undeclared name 'I_a'
error[E100]: undeclared name 'R_a'
error[E100]: undeclared name 'S_a'
```

`I_a` is the internal mangled name — `a` was unbound, so `I[a]` mangled the
binder into the compartment name.

If it did **not** — a body that is a constant or depends only on outer names —
there was no diagnostic at all:

```camdl
let scale[a in age] = 1000.0
…  @ beta * S[a] * I[a] / (N[a] * scale)     # compiled clean
```

The binder was silently dropped and one shared value used everywhere, where the
author asked for one per age band. That is the quiet case, and it is the reason
this is an error rather than a lint.

**What is unchanged.** An unindexed `let` referenced bare (`let N = S + I + R`,
then `N`) is untouched, as is a correctly indexed reference. This is about a
declaration that promises a family and a use that does not pick a member.

Increment A6 of `docs/dev/proposals/2026-07-31-aggregation-semantics.md`.
Distinct from the 2026-08-05 entry below (`[a in aeg]`, an undeclared dimension
in a binder): same mangled-name symptom, different trigger and different site,
and that fix did not cover this.

## 2026-08-10 — `I[]` on a compartment read is rejected

**What.** An empty index list on a compartment read is now `E204`. It used to
compile, producing IR byte-identical to the bare name.

**Migration.**

```camdl
I[]         # old: accepted, meant the total across all strata
I           # new: the total across all strata
I[child]    # new: one stratum
```

**Diagnostic.**

```text
error[E204]: 'I[]' has an empty index list
  = hint: for the total across all strata write `I`; to read one stratum
          write `I[child]`
```

**Why.** The brackets look like they select a stratum and select nothing, so a
half-finished edit — deleting the index and leaving the brackets — reads as a
stratum reference while silently meaning the total. The sibling constructs
already rejected the same shape (`beta[]` → `E299`, `C_age[]` → `E202`, `S[]` in
stoichiometry → `E272`); the compartment read path was the hole.

A genuine bare name is untouched: `projected = I` and `prevalence(I)` still mean
the total across all strata. Only brackets you actually typed are rejected.

Corpus impact: zero — no committed `.camdl` uses the form.

## 2026-08-09 — `#'` doc comments attach to `let` bindings

**What.** A `#'` doc comment above a top-level `let` is now accepted; it was a
bare `E001` syntax error.

```camdl
#' total population per patch — the FOI denominator
#' @symbol N
let N[p in patch] = S[p] + E[p] + I[p] + C[p]
```

This is a **widening** — nothing that compiled before stops compiling. The
migration only runs the other way: a model using the new form is rejected by an
older binary, with `E001` pointing at the `#'` line.

Both `let` forms take one — the plain binding and the `: rate`-annotated form.
The prose surfaces in `camdlc inspect --let <name>`; `@symbol` overrides the
name `camdlc render` prints, on the definition line and at every use of it in
the derived dynamics. A **typed constant** `let` lowers to an IR parameter, so
its prose also reaches `run.json` and `camdl fit summary`'s legend, exactly as a
`parameters {}` entry's does.

**Why here.** A derived quantity is where a modelling assumption hides.
`let N = S + I + R` shows its arithmetic but not whether it is the total
population or the force-of-infection denominator, and those are different
models. `let` was the last declaration site with nowhere structured to say so.

**Not changed.** `#'` still attaches to a _declaration_, never to a block
keyword — `#'` above `compartments {` remains `E001`, while `#'` above a
compartment member inside the block has always worked. See the spec's "Doc
comments" under §1.1 for the full list of sites.

---

## 2026-08-05 — a declaration's index binder must name a declared dimension

**What.** `infection[a in aeg]` where `aeg` is not in `dimensions { }` is
rejected with `E263`. This covers every construct that carries an index binder —
transitions, `let`s, init entries, observations, interventions, events,
forcings, reactive interventions, quantities.

This is a **narrowing**, and the reason it matters is the quiet case. An
undeclared axis used to DROP OUT of the expansion product, so the declaration
expanded as if it had no index at all. What you saw depended on whether the body
mentioned the binder.

If it did, you got two errors naming identifiers you never wrote:

```camdl
dimensions { age = [child, adult] }
infection[a in aeg] : S[a] --> I[a] @ beta * S[a] * I[a]
```

```
error[E100]: undeclared name 'I_a'
error[E100]: undeclared name 'S_a'
```

`I_a` is the internal mangled name — `a` was never bound, so `I[a]` mangled the
binder itself into the compartment name. Neither error named the typo.

If the body did **not** mention the binder, there was no diagnostic at all:

```camdl
infection[a in aeg] : S --> I @ beta * S      # compiles clean
```

```
$ camdlc a6.camdl | jq '.model.transitions[].name'
"infection"                        # not infection_child, infection_adult
```

One unstratified transition where the author asked for a family — a stratified
model quietly running an unstratified one.

_Migration._ Correct the axis name, or declare it. The diagnostic names the
declared dimensions:

```
error[E263]: 'aeg' is not a declared dimension
  = hint: the index binder `… in aeg` needs a dimension; declare it in
          `dimensions { aeg = [...] }`, or correct the name —
          declared dimensions: age
```

**What is unchanged.** A _declared_ dimension that happens to have no levels is
a different condition and still drops out of the product; the check keys on "not
declared," never on "no levels."

Increment A6 of `docs/dev/proposals/2026-07-31-aggregation-semantics.md`.

## 2026-08-05 — a reduction binder may not reuse a declared name

**What.** `sum(x in dim, …)` where `x` is also a declared parameter,
compartment, `let` binding, forcing, or table is rejected with `E283`, located
at the binder.

This is a **narrowing**, though the old behaviour was already an error — just
the wrong one, pointing somewhere else. `E283` owned binder shadowing but its
scope was the four _binding_ sources (a nested binder, the transition binder, a
stream index, an enclosing shaped-`let` index). A binder colliding with a
declared global fell outside it, and what you got instead was a claim about a
dimension level:

```camdl
parameters { beta : rate  gamma : rate }
@ beta * S[a] * sum(gamma in age, gamma * I[gamma]) / N[a]
```

```
error[E100]: undeclared name 'adult'
```

`adult` is declared — it is a level of `age`, right there in `dimensions {}`.
The binder substitutes each level in for `gamma`, so the body becomes
`adult * I_adult`, and the substituted identifier resolved against nothing. The
hint ("add a declaration in compartments/parameters/…") pointed at a fix that is
not one: declaring a compartment named `adult` does not help.

_Migration._ Rename the binder:

```camdl
@ beta * S[a] * sum(b in age, gamma * I[b]) / N[a]
```

```
error[E283]: reduction binder 'gamma' shadows the declared parameter 'gamma'
  8│ … * sum(gamma in age, gamma * I[gamma]) / N[a]
   │       ~~~~~~~~~~~^
  = hint: rename the binder — it may not reuse the name of a parameter,
          compartment, `let` binding, forcing, or table.
```

**What is unchanged.** A binder named after a dimension **level**
(`sum(child in age, …)`) is still legal — it does not produce this failure, and
`W103` already covers the `let`-versus-level case as a warning.

gh#495.

## 2026-08-05 — a table declared over an undeclared dimension is now an error

**What.** Every axis in a `tables { }` declaration must name a dimension
declared in `dimensions { }`. An undeclared axis is rejected with `E263`,
located on the axis list.

This is a **narrowing**, and a sibling of the `sum(...)` change below: the same
"an unknown axis has no levels" collapse, one declaration site further up. It
used to be caught only at a _use_ — indexing the table with a level in the bad
axis — so a table never indexed on that axis compiled clean:

```camdl
dimensions { age = [child, adult] }
tables { C : age × aeg = [[1.0,2.0],[3.0,4.0]] }   # `aeg` is a typo for `age`
```

Two things rode on the silence. The inline cell-count check (`E202`) skips any
table with a zero-size axis, so `C` above was never checked against its declared
shape either. And a forcing whose `time_dim` is the phantom axis lowered to an
interpolation with **zero knots** — which evaluates to 0 at every time:

```camdl
tables  { temp_data : patch × week = [[1.0,2.0,3.0],[4.0,5.0,6.0]] }
forcing { temperature[p in patch] : interpolated 'ratio {
            table = temp_data  time_dim = week  method = linear } }
```

compiled to `{"times": [], "values": []}`. The Rust loader did reject that, but
late and with no source location.

_Migration._ Correct the axis name, or declare it. The diagnostic names the
declared dimensions:

```
error[E263]: 'aeg' is not a declared dimension
  6│ tables { C : age × aeg = [[1.0,2.0],[3.0,4.0]] }
   │              ~~~~~~~~~^
  = hint: declare it in `dimensions { aeg = [...] }`, or correct the name —
          declared dimensions: age
```

**What is unchanged.** A declared dimension with no levels is not this error,
and an axis that is declared but does not match the table's shape keeps its own
diagnostics (`E202` for the cell count, `E229` for a forcing's `time_dim`). One
undeclared name now produces one `E263` even when several sites can see it; the
declaration is the one you get.

gh#490, gh#491.

## 2026-08-04 — `sum(...)` over an undeclared dimension is now an error

**What.** A reduction whose axis is not declared in `dimensions { }` is rejected
with `E263`. It used to compile silently and evaluate to `0.0`, because an
unknown axis and a `where` guard that selected no levels both resolved to an
empty domain — and an empty reduction is legitimately zero.

This is a **narrowing**: a model with a typoed axis compiled before and does not
now. That is the point. In a force of infection the folded zero removed
transmission entirely and the model still ran, producing a flat epidemic that
looks like a result:

```camdl
dimensions { age = [child, adult] }
@ beta * S[a] * sum(b in aeg, I[b]) / 100.0   # `aeg` is a typo for `age`
```

was `beta * S_child * 0.0 / 100.0`. In an observation projection it was worse —
`projected = sum(b in aeg, incidence(infection[b]))` lowered to a literal
`const 0.0`, so a fit scored every observation against an expected count of
zero.

_Migration._ Correct the axis name, or declare it. The diagnostic names the
declared dimensions:

```
error[E263]: 'aeg' is not a declared dimension
  7│ … @ beta * S[a] * sum(b in aeg, I[b]) / 100.0
   │                       ~~~~~~~^
  = hint: declare it in `dimensions { aeg = [...] }`, or correct the name —
          declared dimensions: age
```

**What is unchanged.** An empty domain that comes from a `where` guard is still
legal and still zero — an isolated patch with no in-radius neighbour contributes
nothing. That case now warns (`W202`) rather than erroring, and only when the
guard is what emptied it. A declared dimension with no levels is likewise not
this error.

gh#488.

## 2026-07-27 — bare stratified `transfer(from = S, to = V)` expands per stratum

**What.** A `transfer` endpoint may now name a bare stratified compartment. The
action expands to one atomic transfer per cell, paired cell-for-cell, in every
block that carries actions — `interventions {}`, `events {}`, and
`reactive_interventions {}`. With `age = [child, adult]`,
`vacc : transfer(fraction = cov, from = S, to = V) at [1]` emits
`FractionTransfer(S_child, V_child, cov)` and
`FractionTransfer(S_adult, V_adult, cov)`.

This is a **widening** — the bare form was previously rejected with `E264`, so
no model that compiled before is rejected now. The explicitly indexed form
(`vacc[a in age] : transfer(from = S[a], to = V[a], …)`) is unchanged, as are
single-cell transfers across strata (`from = S[child], to = S[adult]`) and into
an unstratified compartment (`from = S[child], to = V`).

**Four forms that used to report `E264` now report a specific code.**

- Endpoints with different shapes — one stratified and one not, different
  dimensions, or the same dimensions in a different order — are **E237**. The
  check compares _declared dimension vectors_, so two dimensions sharing level
  names (`age = [low, high]` vs `risk = [low, high]`) do not silently pair.
- `count =` on a bare stratified transfer is **E238**: a count is absolute, so
  fanning it out would move `count` individuals out of _every_ stratum.
  _Migration._ `transfer(count = n, from = S, to = V)` →
  `transfer(fraction = f, from = S, to = V)`, or
  `vacc[a in age] : transfer(count = n, from = S[a], to = V[a])`.
- A bare endpoint inside an **indexed family** is **E239**: it would fan out
  within each instance, transferring every cell once per instance. _Migration._
  `vacc[a in age] : transfer(from = S, to = V)` →
  `vacc[a in age] : transfer(from = S[a], to = V[a])`, or drop the binder.
- A bare **staged** compartment (`via erlang(...)`, spec §9.4) as an endpoint is
  **E237** rather than `E264`. _Migration._ `transfer(to = E)` →
  `transfer(to = E_s1)`.

---

## 2026-07-12 — indexed parameters accept multiple dimensions

**What.** A parameter declaration may now index over more than one dimension,
expanding to one scalar parameter per cell of the cartesian product:

```camdl
parameters {
  mu[village, season]         : rate               # → mu_kwaru_wet, mu_kwaru_dry, …
  m[village, season, species] : positive 'ratio     # → m_kwaru_wet_gam, …
}
let C[v in village, s in season] = mu[v,s] * m[v,s,gam]
```

This is a **widening** — no migration needed. A single-dimension declaration
(`R0[patch]`) is unchanged, and every existing model compiles identically. Cell
names mangle `<base>_<level1>_<level2>_…` in declaration-dim order; a use
(`mu[v,s]`), a scenario key (`mu_kwaru_wet`), and an init/`--param-vec` override
all address a specific cell by that name. Each index axis must name a declared
`stratify` dimension.

**Diagnostics.** A repeated axis (`mu[village, village]`) is **E331**; an
unknown or empty index dimension is **E330**; under-indexing a use (`mu[v]` on a
2-D param) remains **E299**.

## 2026-07-10 — forcing selectors quoted, `method` a bare enum, `until` → `to`

Three surface changes land together (gh#423). All are signposted: the old form
is rejected with a diagnostic that names the new form.

**What (1) — forcing file columns are quoted strings.** In a `forcing { }` block
the file selectors — `data`, `time_col`, `value_col`, `key_col` — must now be
**quoted strings**; a bare identifier is rejected. This carries the reader's
rule in the syntax: **quoted = outside the model (a file or a file column), bare
= inside the model** (a parameter, table, dimension, or a closed enum). The
model-name arguments `table` and `time_dim` stay **bare** (they name a
`tables {}` entry / a dimension), and quoting them is now rejected. The compiled
IR is unchanged — selectors are consumed at expand time and never cross the IR
seam.

_Migration._ `time_col = t` → `time_col = "t"`; `value_col = C` →
`value_col = "C"`; `key_col = village` → `key_col = "village"`; `data = f.tsv` →
`data = "f.tsv"`. Leave `table = mymatrix` and `time_dim = week` bare.

_Diagnostic._ A bare file selector → **E410**
(`value_col must be a quoted
column name — write value_col = "C"`). A quoted
`table`/`time_dim` → **E412**
(`table names a model construct — remove the quotes`).

**What (2) — `method` is a bare, validated enum.** The interpolation method is
now written **bare**: `method = linear` (also `constant`, `spline`), matching
every other closed enum in the language (`integrator = rk45`, `format = tsv`).
The quoted form is rejected, and — new — the value is **validated**: only
`linear | constant | spline` are accepted. Previously an unquoted-vs-quoted
`method` compiled either way and an unknown value (`method = "cubic_spline"`)
was accepted by the compiler but failed to deserialize at the simulation
boundary. The spec's `cubic_spline` / `pchip` never existed in the runtime and
are removed.

_Migration._ `method = "linear"` → `method = linear`. If you used
`"cubic_spline"` or `"pchip"`, switch to `spline`.

_Diagnostic._ A quoted `method` → **E411**
(`method is now a bare enum — write
method = linear`); an unknown value →
**E411**
(`unknown interpolation method
'banana' — expected linear, constant, or spline`).

**What (3) — the recurring window end is `to`, not `until`.** In a
`transfer(...) { … }` / `add(...) { … }` recurring schedule body, the window end
was spelled `until`, while a `set` block and `simulate { from … to … }` spelled
the same slot `to`. `to` is now the only spelling.

_Migration._ `{ every = 30 'days  from = 0 'days  until = 90 'days }` →
`{ every = 30 'days  from = 0 'days  to = 90 'days }`.

_Diagnostic._ `until = …` → **E113** (`` `until` is now `to` ``).

---

## 2026-07-05 — ASCII `*` accepted as an alias for the `×` dimension separator

**What.** The dimension-product separator — in table shapes
(`C_age : age × age`) and typed `let` shapes (`: patch × patch`) — now accepts
the ASCII `*` as an exact alias for the Unicode `×`. `age * age` compiles
identically to `age × age`; the separator is purely syntactic (it names the
axes), so the choice never affects the IR. This mirrors rate expressions, where
`×` and `*` are already interchangeable as multiplication.

**Migration.** None — additive and backward-compatible. Every existing model
compiles unchanged. `×` stays canonical and is recommended in committed models
for readability; `*` is a hand-authoring escape hatch for keyboards without the
glyph.

**Diagnostic.** None — the grammar is strictly more permissive. Previously
`age * age` in dimension position produced **E001** (syntax error); it is now
accepted.

---

## 2026-06-29 — reserved no-overlay scenario sentinel renamed `as_fitted` → `fitted`

**What.** The reserved scenario name for the no-overlay row in
`camdl fit
predict` output — the fitted model with no scenario overlay applied,
the value carried in the leading `scenario` column — is renamed from `as_fitted`
to `fitted`. The name is reserved: a `scenarios { }` preset may not use it,
because it would shadow the no-overlay value and make output rows ambiguous.

**Migration.** If you parse `camdl predict` output, the no-overlay `scenario`
column value is now `fitted` (was `as_fitted`). The reservation moves with the
name: a `scenarios { }` preset may no longer be named `fitted` (rename it); a
preset named `as_fitted` is no longer reserved.

**Diagnostic.** A `scenarios { }` preset named `fitted` → **E291** ("scenario
name 'fitted' is reserved"), with a hint to rename the scenario.

---

## 2026-06-26 — partial dimension omission in a rate read is now an error

**What.** Indexing a compartment with _some but not all_ of its dimensions in a
rate expression is now a hard error. A compartment stratified over 2+ dimensions
— e.g. `E` declared over `[age, latent_stage]` — referenced as `E[a]` (dropping
`latent_stage`) has no defined cell: the compiler cannot tell whether you meant
a specific stage or their sum. Previously this silently fell through to
name-mangling and produced a confusing `E100` against a synthetic compartment
the user never wrote (`undeclared name 'E_adult'`), with no source location.

Unchanged: the **bare name** `E` (no brackets) still sums over _all_ dimensions,
and a **full index** `E[a, e1]` still resolves to one cell. Only the
partial-index middle case is newly rejected.

**Migration.** Index every dimension (`E[a, e1]`), or — to fix one dimension and
sum over another — marginalize **explicitly**:

```
# old (now E287):  gamma * E[a]
# new:             gamma * sum(s in latent_stage, E[a, s])
```

**Diagnostic.** A partial index in a rate read → **E287** ("compartment 'E' has
dimensions [age, latent_stage] but only 1 of 2 were indexed; a partial index has
no defined cell"), located at the index node, with a hint giving both the
full-index and explicit-`sum(...)` forms.

---

## 2026-06-18 — `scope` key removed from `reactive_interventions {}` (gh#204)

**What.** The `scope = exogenous | particle` reactive key is removed. A reactive
trigger always reads **reported surveillance** — the realized observation draw,
shared across particles. The `particle` (latent-state) scope was never wired: it
parsed but the runtime ignored it, silently behaving as `exogenous`, so it is
withdrawn until latent-scope triggers are actually implemented (at which point
the key returns with the inference-safety seam that is its reason to exist). (IR
schema 0.17 → 0.18.)

**Migration.** Delete the `scope = ...` line — `exogenous` is the only behavior
and is now implicit.

**Diagnostic.** `scope = ...` in a reactive policy → **E106** ("the `scope`
reactive key was removed … remove it, exogenous is implicit").

---

## 2026-06-18 — `reactive_interventions {}` block + new reserved words (gh#204)

**What.** A new top-level block, `reactive_interventions {}`, declares
state/observation-triggered policies whose timing the model discovers at run
time (e.g. "run an SIA after AFP detections cross a threshold"):

```
reactive_interventions {
  mop_up : when sum_observed(weekly_afp, window = 28 'days) >= threshold {
    after    = 21 'days
    action   = transfer(fraction = cov, from = S, to = V)
    once     = false
    cooldown = 180 'days
  }
}
```

The `when` predicate is a boolean over the trigger inputs `observed(stream)` and
`sum_observed(stream, window = D)`, combined with `and` / `or` / `not`. Reactive
policies lower to the IR's new `fire = Reactive(..)` source — internally the
intervention `schedule` field became `fire: Scheduled | Reactive`, an orthogonal
axis from `kind` (a reactive policy is `kind = Scenario, fire = Reactive`).
Forward chain-binomial runs the agenda; Gillespie/ODE and inference reject an
active reactive policy with a `REACTIVE_INTERVENTIONS` capability error. (IR
schema 0.16 → 0.17.)

**Migration.** Three new reserved words — `reactive_interventions`, `when`,
`action` — are added. A model that used one as a compartment / parameter /
dimension name must rename it. `observed(...)` / `sum_observed(...)` are
recognized only inside a `when` predicate. No other change to existing models
(the `fire` IR reshape is internal; existing `.camdl` source is unaffected).

**Diagnostic.** `when` / `action` / `reactive_interventions` as an identifier →
**E001**. `observed()` / `sum_observed()` in a rate or other model expression →
**E278** ("only valid inside a reactive trigger predicate"). Reactive
validation: once+cooldown contradiction **E276**; negative `after` / `cooldown`
**E274**; non-comparison `when` **E273**; threshold not a constant/parameter
**E272**; stream-arg / window arity **E270** / **E271**. Running a model with an
_active_ reactive policy → a `REACTIVE_INTERVENTIONS` capability error (parsed
but not yet executable).

## 2026-06-16 — `log_uniform` and `truncated_normal` prior distributions (gh#155)

**What.** Two new priors for the `~ dist(...)` syntax:

- `~ log_uniform(lower, upper)` — uniform on the log scale (every order of
  magnitude equally likely); the honest weakly-informative choice for a scale
  parameter known only to within orders of magnitude, where `log_normal`
  overstates knowledge. Requires the parameter's `Log` transform.
- `~ truncated_normal(mean, sd)` — a normal truncated to the parameter's
  declared `in [lo, hi]` bounds, which are the **single source of truth** for
  the support (exact inverse-CDF sampling, so no draw-time rejection unlike
  `normal(...)` + `in [..]`). The parameter MUST declare `in [lo, hi]`.

Both reject hierarchical/pooled use. Purely additive — no existing model
changes. (IR schema 0.15 → 0.16.)

**Migration.** None required (additive).

**Diagnostic.** `truncated_normal` without a declared `in [lo, hi]` → **E285**;
either new prior used as a hierarchical/pooled prior → **E286**.

## 2026-06-16 — `positive` / `real` accept an optional unit literal (gh#60)

**What.** The dimension-under-determined parameter kinds `positive` and `real`
now accept an optional **tier-3 unit literal** that supplies the parameter's
dimension, in the same grammar slot a `[dim]` bracket annotation would use:

```camdl
parameters {
  tau    : positive 'ratio    in [0.001, 3.0]    # dimensionless (= positive [1])
  iota   : positive 'count                        # a count       (= positive [P])
  importn: positive 'per_year                     # per-time rate (= positive [T^-1])
}
```

Only the unit's **dimension** is read — a parameter's value is always in the
model `time_unit`, so the scale half is inert (`'per_year` and `'per_day` set
the same T⁻¹ dimension). The literal is exact sugar for the matching bracket
annotation. This **resolves the I300** ("dimension of parameter could not be
determined") a bare `positive`/`real` emits in a dimension-determined slot, and
makes a dimensional misuse of the parameter a hard error rather than a swallowed
info. This is **purely additive** — every existing `positive`/`real` declaration
is unchanged. No IR schema change (the literal lowers into the existing
`param_dim` field).

**Migration.** None required. To type a previously-undetermined `positive`:
replace `tau : positive` with `tau : positive 'ratio` (or the appropriate unit).

**Diagnostic.** A unit literal on a kind whose dimension is already fixed
(`rate`, `probability`, `count`, `instant`, `duration`) is **E281** ("a unit
literal is only allowed on the 'positive' and 'real' kinds"). A unit literal
combined with a `[dim]` bracket on the same declaration is **E282**.

## 2026-06-16 — `simulate {}` gains a tagged `integrator` (gh#166)

**What.** The `simulate {}` block gains an optional **tagged integrator**
selecting the ODE method and (for rk45) its adaptive tolerances:

- **`integrator = rk4`** — fixed-step classic RK4 (the default; omit
  `integrator` entirely for it). Unchanged behaviour.
- **`integrator = rk45 { atol = 1e-8  rtol = 1e-6 }`** — adaptive Dormand–Prince
  RK4(5) (opt-in; large steps in smooth stretches, small steps only where the
  trajectory changes fast). `atol`/`rtol` are **dimensionless** (tolerances, not
  times), optional (omitted → the runtime's calibrated default), and are **keys
  of the `rk45` block** — they cannot be written without rk45.

The tolerances live _inside_ the `rk45` tag by design: the IR type is
`Rk4 | Rk45 { atol, rtol }`, so an orphan tolerance (atol without rk45, or rk4
with tolerances) is unrepresentable. This is **purely additive** — every
existing model is unaffected (no `integrator` → `rk4`). The IR schema version
bumped **0.14 → 0.15**; old IR deserializes to `rk4`.

**Migration.** None required. To opt a model into adaptive stepping:

```camdl
simulate {
  from = 0 'years
  to   = 40 'years
  integrator = rk45 { atol = 1e-8  rtol = 1e-6 }   # or just `integrator = rk45`
}
```

**CLI.** `camdl simulate --integrator rk4|rk45` overrides the method for a
forward run (method-only; it mutates the model before the run-id is computed, so
the choice is recorded in the content hash, and it preserves any model-declared
tolerances). There is intentionally **no `fit --integrator`**: the integrator is
part of the model's content identity, so on the inference path it is set in the
model's `simulate {}` block, not on the command line.

**Diagnostics.**

- `integrator = rk99` → **E106**
  `unknown integrator 'rk99': expected rk4 or rk45`.
- `integrator = rk4 { atol = 1e-8 }` → **E106**
  `` `integrator = rk4` takes no
  tolerances `` (atol/rtol are rk45-only).
- `integrator = rk45 { foo = 1 }` → **E106** `unknown integrator option 'foo'`.
- `atol = 1e-8` at the top level (outside the `rk45` block) → **E106**
  `unknown
  simulate key 'atol'`.
- `atol = 1e-8 'days` (any unit) → **E106** `` `atol` must be dimensionless ``.
- A `dt` / `integrator` key inside a **scenario** `simulate {}` block → **E106**
  (whole-model knobs; set them once at the top level).
- `integrator = rk45` on a model that references `dt` in a rate (`Expr::Dt`) →
  rejected at simulation: adaptive stepping has no single fixed `dt`; use `rk4`.

---

## 2026-06-10 — observation block: `~` measurement, `columns {}`, `from`, `emit_schedule` (gh#171)

**What.** The `observations {}` surface was reshaped so it reads like the rest
of the language and binds data **by name, never positionally**:

- The measurement model is written with **`~`** (the operator already used for
  priors): `cases ~ neg_binomial(...)`, replacing
  `likelihood = neg_binomial(...)`. The left side is a declared value column;
  the right side is keyword-only.
- A **`columns { name : role }`** block (always required) declares every file
  column and its role — `time`, `dim`, or a value type (`count`/`real`/
  `probability`/…). The data file binds to these names; the `: time` column is
  the fit time source (no more "column 0 is time").
- The **stream-header colon is dropped**: `cases : { … }` → `cases { … }`, with
  an optional **`from <source>`** clause naming the data source a file binds to
  (`--data <source>=file`; defaults to the stream name), so several streams can
  read one wide file.
- The emission cadence is renamed **`emit_schedule`** and is **simulate-only**
  (it tells `simulate --obs` when to emit synthetic rows). It is **optional** —
  a fit-only model omits it; fitting reads the data file's `time` column.

**Migration** (old → new):

```camdl
# OLD
observations {
  cases : {
    projected  = incidence(infection)
    every      = 7 'days
    likelihood = neg_binomial(mean = rho * projected, r = k)
  }
}

# NEW
observations {
  cases {
    columns       { time : time, cases : count }
    projected     = incidence(infection)
    emit_schedule = every 7 'days   # simulate-only; omit for a fit-only model
    cases         ~ neg_binomial(mean = rho * projected, r = k)
  }
}
```

The `projected = …` field is unchanged. The `~` RHS does **not** take the
prior's `| dim` pooling suffix (stratify the stream header instead).

**Diagnostic.** `error[E273]` `likelihood = D(...)` → `<col> ~ D(...)`;
`error[E270]` stream-header colon removed → `name { … }`; `error[E272]`
`every`/`schedule` → `emit_schedule`; `error[E271]` the `| dim` suffix is a
prior construct, not a likelihood one. New-surface coherence: `E274` unknown
column role, `E275` missing/duplicate `: time`, `E276` undeclared scored column,
`E277` dead value column, `E278` `[p in dim]` ↔ `: dim` mismatch.

## 2026-06-09 — forcing/table coefficients are live parameters (gh#119)

**What.** A parameter used inside a forcing coefficient (`amplitude = alpha`) or
an inline-table value (`tbl = [k, ...]`) is now evaluated **live** during
inference, so it is genuinely estimable — previously it was frozen at its
construction-time value (a silent flat likelihood; see the incident
`2026-06-09-forcing-coefficient-param-frozen-at-construction.md`). Sinusoidal
and Fourier coefficients, and constant-indexed parameter tables, also get an
analytic gradient, so they are estimable under **NUTS** as well as IF2/PF.

Two cases are newly constrained:

- **Structural data cannot be a parameter (compile error).** Interpolation
  knots, piecewise step grids, and the periodic-spline basis are precomputed at
  construction and cannot vary per step, so a parameter driving one of those —
  or a parameter used as a **non-constant table lookup index** — is now a
  **compile error** (it was a silently-broken zero gradient). Use a constant, or
  a forcing whose coefficients are live (`sinusoidal`, `fourier`, `periodic`).
- **NUTS-only limitation (no error; the model compiles and runs).** A parameter
  that is a **periodic step value** or an **inline-table value reached by a
  non-constant index** evaluates live — estimable with IF2 or the bootstrap
  particle filter — but its gradient is not yet emitted, so a **NUTS** fit that
  depends on it is refused at fit time (not compile time) with a clear message.
  Full derivatives are tracked in gh#215.

**Migration.** No change for the common (now-working) cases. For the structural
compile error, make the coefficient constant or switch to a `sinusoidal`/
`fourier`/`periodic` forcing. For the NUTS limitation, estimate with IF2/PF, or
express the seasonality as a `sinusoidal`/`fourier` forcing (analytic gradient).

**Diagnostic.** Compile-time `error[E600]` "parameter '…' drives a … forcing
coefficient, which is structural data … cannot be an estimated parameter",
naming the parameter and forcing. The NUTS limitation surfaces at fit time:
"NUTS cannot estimate parameter(s) […]: each drives a forcing or inline-table
coefficient whose gradient is not yet emitted (gh#215) …".

## 2026-06-04 — phantom `output {}` sub-blocks removed

**What.** The `summary {}`, `flows {}`, `synthetic {}`, and experiment/compare
sub-blocks inside `output {}` never did anything and were removed; using them is
now an error.

**Migration.** Delete them. Trajectory cadence and format are configured on
`output {}` directly (see `camdl docs language`); there is no per-quantity
sub-block surface.

**Diagnostic.** `error[E106]` on the removed sub-block.

## 2026-05-26 — strict dimensions on likelihood arguments (gh#116)

**What.** Observation-likelihood arguments with a fixed dimensional contract —
`Binomial.p`, `Bernoulli.p`, `BetaBinomial.alpha`/`beta`,
`NegBinomial.dispersion` — are now strictly checked. A _count_ where a
probability/dimensionless value is required (the textbook missing-`/N` bug) is
rejected instead of silently accepted.

**Migration.** Make the argument dimensionless: `binomial(n = N, p = projected)`
where `projected` is a _count_ → `p = projected / N` (a proportion). A
projection that is already a proportion (`projected = I / N`) is fine.

**Diagnostic.** `error[E304]` "must be dimensionless (probability); a count here
is almost certainly a missing `/N`."

## 2026-04-22 — every forcing requires a unit-kind tag (GH #8)

**What.** A forcing declaration must carry a unit-kind literal after its type,
so the compiler knows whether the forcing is a count, a rate, a ratio, etc. The
un-annotated form no longer parses.

**Migration.**

```
forcing {
  pop    : interpolated { ... }      →   pop    : interpolated 'count { ... }
  birthrate : interpolated { ... }   →   birthrate : interpolated 'per_year { ... }
  school : periodic { ... }          →   school : periodic 'ratio { ... }
}
```

Same for `sinusoidal`/`piecewise`. Pick the kind from what the forcing _is_ (a
population is `'count`, a multiplier is `'ratio`); see the forcing-kinds
taxonomy in `camdl docs language`.

**Diagnostic.** `error[E001]: syntax error` at the forcing type (no migration
hint yet — see the policy in CLAUDE.md; this log is the bridge until the
diagnostic points here directly).

## 2026-03-28 — `functions {}` renamed to `forcing {}`

**What.** The block declaring time-varying covariates (population, birth rate,
seasonal terms) was renamed from `functions {}` to `forcing {}`.

**Migration.** Rename the block keyword: `functions {` → `forcing {`. The
contents are unchanged (modulo the unit-kind tag added 2026-04-22, above).

**Diagnostic.** `error[E001]: syntax error` on the `functions` keyword.

---

_This log is seeded with the breaking changes surfaced so far; older or smaller
changes may not yet be backfilled. Add an entry (on top) whenever a breaking
language change lands — see CLAUDE.md, "Breaking language changes must signpost
the migration."_
