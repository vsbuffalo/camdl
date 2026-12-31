---
status: Accepted (2026-12-30) — every design decision is made and recorded inline; not yet implemented
date: 2026-12-30
area: DSL — dimensions, index typing, `tables {}`, `where` guards, `events {}`; OCaml compiler domain registry and index resolver
supersedes: 2026-04-21-vital-dynamics.md
related:
  - 2026-12-03-typed-algebra-compiler.md (long-term `Typed_model` architecture; shares this proposal's domain layer)
  - 2026-07-17-ordered-dimensions.md (canonical enumeration of unordered dimensions and its run-identity work)
  - 2026-05-26-typed-indexed-reference-resolver.md (earlier index-resolver audit)
  - 2026-04-21-malaria-model-features.md
---

# Proposal: Typed dimensions, level-valued tables, and cohort advancement

## 1. Summary

A cohort model tracks people at one resolution, models their interactions at
another, and reports outcomes at a third. This proposal adds the language
features that state those three relationships and have the compiler check them.

1. **Nominal indices.** Every bound index keeps the dimension it was bound over
   through type checking. A lookup on the wrong dimension is an error even when
   the two dimensions share level names.
2. **Ordered dimensions.** A dimension may be written as a symbolic range, or
   read from a file with an explicit ordering key. An operation that depends on
   adjacency requires an ordered dimension.
3. **Level-valued tables.** A table may return a level of a declared dimension,
   from inline values or a compile-time file. One index resolver serves nested
   lookups and static guards.
4. **Scheduled advancement.** `advance(D)` in `events {}` expands into
   simultaneous, full-fraction transfers along dimension `D`, preserving every
   other coordinate.

Each part is released independently, in the order of §8.1. Advancement and
level-valued tables do not depend on the `Typed_model` frontend of the December
proposal. Births, mortality, migration and replacement remain explicit modeling
decisions, and the rate-based aging idiom of specification §9.4.2 remains
available.

A bare §N is a section of this proposal. A section of
[the camdl language specification](../../camdl-language-spec.md) is written
"specification §N".

### 1.1 Scope and ownership

| Document                                                          | Responsibility                                                                                                                                                                                                                                                                                |
| ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| This proposal                                                     | The surface syntax and semantics of nominal indices, symbolic ranges, `order_by`, level-valued tables, static lookups and `advance(D)`; the shared domain layer of §8.1; the acceptance tests.                                                                                                |
| [Typed algebra, 3 December](2026-12-03-typed-algebra-compiler.md) | The long-term `Typed_model` architecture, its differential cutover, and the surface it still proposes (static subsets, kind annotations on `let`, scalar inputs). It consumes the domain layer and the surface defined here.                                                                  |
| [Ordered dimensions, 17 July](2026-07-17-ordered-dimensions.md)   | Canonical enumeration of unordered file-read dimensions, the guard on inline numeric tables indexed by them (§4.1 has the rule for inline level tables), and the run-identity consequences. Its requirement of explicit order for `consecutive(D)` is delivered here, by milestone B of §8.1. |
| [Vital dynamics, 21 April](2026-04-21-vital-dynamics.md)          | Superseded by this proposal. Its goals of safe turnover and automatic coverage of new compartments are kept; births, mortality and replacement stay explicit (§7).                                                                                                                            |

Each concept has one surface spelling. A cohort dimension is written
`cohort = [k00..k44, adult]` in `dimensions {}`, and a classification is written
`mixing[cohort] : level(contact)` in `tables {}`. The December proposal's
examples use these spellings.

### 1.2 Behaviour of the current compiler

The following were run on build `0.1.0+36657bda0`, with the explicit transfers
that `advance` expands into written by hand.

| Observation                                                                                                                              | Where it is used |
| ---------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| The two explicit transfers of §6.2 give the table of §6.2 on the chain-binomial, Gillespie and ODE backends.                             | §6.2             |
| The cross-dimension lookup of §3.1 compiles with exit status 0 and no diagnostic.                                                        | §3.1             |
| Adding the `vacc` event of §6.4 stops the run: `transfer` fractions from `S_young` sum to 1.5 at `t = 1`.                                | §6.4             |
| The `entry_vacc` intervention of §6.4 gives S = (0, 50, 130), V = (0, 50, 0) on day 1 when enabled, and the table of §6.2 when disabled. | §6.4             |
| The adult-boundary fixture of §8.4 gives 11 in `S[k44]`, 57 in `SA` and 27 in `RA` on all three backends.                                | §8.4             |

These establish the reference behaviour that the new constructs are tested
against.

## 2. Example: a termly cohort model

The London measles model needs to retain the infection history of each birth
cohort. Two populations can have the same number of susceptible preschool
children but very different numbers of susceptible children about to enter
school. A transfer based on the pooled fraction cannot distinguish them.

The proposed model below uses 45 childhood slots, `k00` through `k44`, and one
open-ended adult slot. Three promotions per year for 15 years give 45 childhood
slots. An annual model would use 15. The slots describe position in a sequence.
A birth cohort moves through them over time.

```camdl
dimensions {
  cohort = [k00..k44, adult]
  contact = [pre, sch, adu]
  mortality = [infant, young, child, mature]
  report = [u5, y5_14, y15p]
}

compartments { M, S, E, I, R }
stratify(by = cohort)

tables {
  mixing[cohort]      : level(contact)   = read("cohorts.tsv")
  death_band[cohort]  : level(mortality) = read("cohorts.tsv")
  reporting[cohort]   : level(report)    = read("cohorts.tsv")
  pop[cohort]         : count            = read("cohorts.tsv")
  mu[mortality]       : rate 'per_year   = read("mortality.tsv")
  term_starts         : instant[]        = read("terms.tsv")
}

let I_group[g in contact] =
  sum(a in cohort where mixing[a] == g, I[a])

transitions {
  birth : --> M[k00] @ births(t)

  death[x in compartments, a in cohort]
    : x[a] --> @ mu[death_band[a]] * x[a]

  infection[a in cohort] : S[a] --> E[a]
    @ overdispersed(lambda[mixing[a]] * S[a], noise = env[mixing[a]])
}

events {
  promote : advance(cohort) at term_starts
}
```

This excerpt assumes a birth forcing, a contact-group force of infection, shared
environmental drivers, disease progression, initialization and an appropriate
time origin elsewhere in the model. Each contact group can share one noise
realization across its cohorts (specification §9.8.1). Splitting a population
into more cohorts need not introduce another transmission parameter or another
independent shock.

An observation stream can use a different classification for the same cohorts
(specification §12.1).

```camdl
projected = sum(a in cohort where reporting[a] == u5, incidence(recovery[a]))
```

**Scientific limit.** Termly advancement approximates age by school term of
birth. A child born the day before a promotion moves on that date along with
children born earlier in the term. Static tables can classify each slot in
several ways, but they cannot distinguish two children sharing a slot. For exact
age at last birthday and historical admission cutoffs, retain enough birth-date
information and model enrollment separately. A policy that changes during the
run requires a separate mechanism.

## 3. Nominal indices and a common expression grammar

### 3.1 Dimension identity

Specification §§5.1–5.2 describe an existing failure mode. After substituting a
binder with a label, a lookup can succeed on an unrelated dimension that happens
to contain that label.

```camdl
dimensions {
  age  = [low, high]
  risk = [low, high]
}

tables {
  mu[age] : rate 'per_year = [0.01, 0.05]
}

let wrong[r in risk] = mu[r]
```

Reject this declaration before expanding the binder. The proposed diagnostic
would read as follows.

```text
mu[r] expects level(age) on axis age, but r has type level(risk).
r was bound by "r in risk". The dimensions share labels.
Use an age binder, or supply an explicit classification for each risk level.
```

A dimension declaration creates a distinct type `level(D)`. A value carries its
dimension identity and its level within that dimension. The order of declaration
defines adjacency. It confers no arithmetic or physical unit.

- A binder `a in D` has type `level(D)`. Both members of a `consecutive(D)` pair
  have that same type.
- Resolve a literal like `low` in the expected dimension. A bound variable takes
  precedence over a literal. Never reinterpret a binder of the wrong type as a
  matching literal.
- Named indices select axis slots. Positional indices follow declared order.
  Both then undergo the same checks. Keep the existing rules for arity, bare
  totals, and mixing named and positional indices.
- Check every reference before substitution or guard pruning can erase evidence
  of a mismatch. Preserve the existing rules for compartment binders and Erlang
  stages, which have distinct roles from population dimensions.

This fixes cross-dimension mistakes. It cannot detect a swap between two axes of
the same dimension, such as origin and destination patches. Use named indices
for those roles. Literal labels shared by several dimensions also remain
contextual.

### 3.2 Index expressions and guards

The alternatives in specification §9.3 currently distinguish an identifier
comparison from a constant numeric table cell compared with a number. Add one
recursive reference form. Use it everywhere that accepts a population index,
including table and parameter lookups, indexed `let` references, transition
endpoints, event targets, noise references and observations.

The following is a grammar delta. Existing tokens, surrounding productions,
precedence and per-site restrictions still apply.

```
index_expr    ::= IDENT | lookup
lookup        ::= IDENT "[" index_args "]"
index_args    ::= index_expr ("," index_expr)*
                | named_arg ("," named_arg)*
named_arg     ::= IDENT "=" index_expr

guard         ::= conjunction ("or" conjunction)*
conjunction   ::= atom ("and" atom)*
atom          ::= "(" guard ")" | index_expr relop operand
operand       ::= index_expr | NUMBER
relop         ::= "==" | "!=" | "<" | "<=" | ">" | ">="
```

The grammar accepts candidates. Type checking admits exactly two comparison
classes.

| Class   | Allowed comparisons                                                                                                               |
| ------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Levels  | `==` and `!=` between expressions of the same dimension, with a binder or typed lookup establishing context                       |
| Numeric | The existing constant numeric table cell on the left and numeric literal on the right, with the existing operators and unit rules |

Reject ambiguous comparisons without a known dimension. Preserve the
restrictions of specification §8.2.1 on runtime data, parameters and state.
Preserve the existing grammar of numeric rate expressions outside guards. A
numeric lookup may consume a level expression, but a numeric result cannot
become an index.

```camdl
# Proposed valid fragments, given matching declarations
where mixing[a] == g
where mixing[a] != mixing[b]
where province_of[district_of[v]] == north
where distance[src = p, dst = q] < 50 and p != q

# Rejected
where mixing[a] < sch
where mixing[a] == 2
```

Apply the same check to restricted sums, including sums of observed flows. An
empty selection keeps the current diagnostic or result for its use site. A map
does not exempt an event family from duplicate-action checks (specification
§13.3, E421).

## 4. Level-valued tables

### 4.1 One additional cell kind

Add a scalar table kind `level(D)` to specification §6. Keep the set of
parameter kinds unchanged. A mapping may have one or more input axes. Each cell
contains exactly one level of the output dimension.

```
level_table ::= IDENT "[" axes "]" ":" "level" "(" DIM ")" "=" level_source
level_source ::= nested_level_list | read_call
```

Here `axes` follows specification §6.1, `read_call` follows specification §6.2
with the restrictions below, and a nested list has one bracket layer per axis
with literal symbolic levels at the leaves. Resolve `level` contextually in
table-kind position to avoid reserving a new global identifier.

```camdl
dimensions {
  place = [v1, v2, v3]
  district = [d1, d2]
  province = [north, south]
}

tables {
  district_of[place]    : level(district) = [d1, d1, d2]
  province_of[district] : level(province) = [north, south]
}
```

For `v2`, the compiler resolves `province_of[district_of[v2]]` to `north`. A
subsequent lookup of `coverage[north]` may read a fitted parameter. Only the
choice of cell must be static.

For a table `f[A, B] : level(G)`, `f[a, b]` has type `level(G)` if the arguments
have types `level(A)` and `level(B)`. Axis labels and row-major nesting follow
specification §6.1. Repeated dimensions still require distinct labels.

An inline level table requires an ordered dimension on every input axis: an
inline list, a symbolic range, or `read(..., order_by = ...)`. Its cells are
assigned by position, and the levels of a dimension read without `order_by` are
in the order of the file's rows, so sorting the file would reassign the
classifications and leave a valid model. Over a table with several axes one
unordered axis is enough to refuse it. A file-backed level table is keyed by
level and is accepted over any dimension. Inline numeric tables over an
unordered dimension, and a canonical order for such dimensions, stay with the
July proposal.

### 4.2 File contract

A small complete alternative to the inline `district_of` declaration uses
`district_of[place] : level(district) = read("places.csv")`.

```
place,district_of
v1,d1
v2,d1
v3,d2
```

The index header is the axis label. The value header is the table name. Reuse
file parsing, path resolution, extra-column checks and `ignore` from
specification §6.2. Multiple maps and numeric columns may share one file as in
specification §6.4.

- Require exactly one row per input tuple. Reject duplicates, missing tuples,
  blank values and unknown output levels. Name the file, row or missing key,
  table, and expected dimension.
- One reader serves numeric tables, level tables and dimension columns. A fault
  in the shape of the file (a missing column, a wrong column count, an unknown
  or duplicate key, an unread dimension column) has the same error code
  whichever kind of table reads it, the code specification §6.2 already assigns.
  A code specific to level tables is kept for faults only a level table can
  have: an unknown output level, a blank level, and the declaration forms the
  next item rejects.
- Many inputs may share one output. An output level may be unused.
  Model-specific checks still apply to empty groups, especially when dividing by
  group size.
- In v1, allow only inline literal lists and `read()`. Reject units, lists of
  levels per cell, defaults, computed cells, `external()` and parameter-valued
  entries. An absent classification should be visible.
- Use a numeric weights table for fractional membership or many-to-many mixing.
  A level table asserts one classification per key.

### 4.3 Permitted consumers

A level value may fill a compatible index slot or participate in a static level
comparison. Never expose its ordinal as a number. Check the consumer before
folding or lowering a reference.

| Expression or use                                                                                                         | Decision                                                                                      |
| ------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `mu[death_band[a]]`, `env[mixing[a]]`                                                                                     | Accept if the target axis matches. The numeric value or driver is selected by a static label. |
| `mixing[a] * S[a]`, `mixing[a] + 1`, numeric `let`, transition rate, quantity, likelihood argument                        | Reject a symbolic operand in a numeric expression.                                            |
| A level table used directly as a forcing's `table =` source or to supply numeric initial conditions (specification §15.3) | Reject. A numeric table indexed via a map remains legal.                                      |
| `at mixing`, `at [mixing[a]]`, a level as a time, duration or count                                                       | Reject. A valid schedule table selected by a compatible map remains legal.                    |
| A level table used as a numeric noise allocation matrix or fitted parameter                                               | Reject. Keep the existing allocation shape and probability checks.                            |

Report the expected kind, the actual `level(D)`, and the source span. Reuse the
approach of the list-consumer checks in specification §6.1 without mislabeling
the offending value as a list.

### 4.4 Selection and grouping

Given `mixing[cohort] : level(contact)`, the same map selects a group value for
each cohort and identifies all cohorts in a group.

| Model expression                                                    | Compiler behavior                                                    |
| ------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `lambda[mixing[a]]`                                                 | Resolve which group supplies the rate                                |
| `env[mixing[a]]`                                                    | Refer to the existing driver for that group, preserving its identity |
| `sum(a in cohort where mixing[a] == g, I[a])`                       | Include exactly those cells assigned to the group                    |
| `sum(a in cohort where reporting[a] == u5, incidence(recovery[a]))` | Accumulate the selected recovery flows over the observation window   |

Together these operations remove the need to encode a single classification as a
matrix of zeros and ones. They also avoid introducing an independent `group_by`
operator or a second mapping grammar.

## 5. Ordered symbolic dimensions

### 5.1 Symbolic ranges

The following are equivalent declarations inside `dimensions {}` if the file
assigns the same levels in the same order.

```camdl
cohort = [k00, k01, k02, k03, adult]
cohort = [k00..k03, adult]
cohort = read("cohorts.tsv", column = "cohort", order_by = "ordinal")
```

```
dimension_rhs ::= "[" item ("," item)* "]" | dimension_read
item          ::= IDENT | IDENT ".." IDENT
```

A range expands in place into a flat ordered list. Split each endpoint at its
maximal trailing run of decimal digits. Require the same nonempty prefix,
ascending inclusive bounds and unit step. Equal endpoints yield one level. Keep
symbols intact through parsing.

- `a8..a12` yields `a8`, `a9`, `a10`, `a11`, `a12`. If either suffix has leading
  zeros, require equal digit widths and preserve that width. Reject `a01..a9`
  and suggest `a01..a09`.
- Check the expansion size before allocation. Reject overflow, invalid labels
  and duplicates anywhere in the combined declaration.
- Numeric suffixes are part of symbolic names. They confer no physical units or
  arithmetic. Retain the existing numeric table machinery for ages and
  durations.

Defer `sequence()` until a use case requires more than literal bounds. There is
one range spelling in v1.

### 5.2 Enumeration and adjacency

A dimension can be enumerated without prescribing who succeeds whom. Record the
source of the ordering alongside the domain identity.

| Declaration                       | Ordinary binders and keyed lookups | `consecutive(D)` and `advance(D)` |
| --------------------------------- | ---------------------------------- | --------------------------------- |
| Inline levels or symbolic range   | Allowed                            | Use declaration order             |
| Dimension read with `order_by`    | Allowed                            | Use ascending key order           |
| Dimension read without `order_by` | Allowed                            | Compile-time error                |

Extend `read(file, column = "…")` for dimensions with `order_by = "…"`. The key
is a finite number. Fractional and negative keys are accepted, so a column the
file already holds, such as the lower bound of an age band, can serve. Levels
are ordered by ascending key, and gaps are legal. Each of the following is an
error that names the file, the column and the levels involved:

- two distinct levels with the same key (a tie is never broken by level name,
  because the order of names is the accident the key exists to rule out);
- a level with a missing key, or a key that is not a number or not finite;
- repeated rows for one level that disagree on its key;
- `order_by` on a dimension declared by an inline list.

The resulting order applies only to the dimension. It never reorders a list
schedule or the rows of another table.

For ordinary enumeration, preserve existing first-occurrence behavior until the
July proposal settles canonical enumeration. In particular, a file sorted as
`a1`, `a10`, `a2` cannot define biological succession by accident.

```text
advance(cohort) requires an ordered dimension.
cohort comes from read("cohorts.tsv", column = "cohort") without an order key.
Add order_by = "<column>" naming a numeric column with a distinct value per level,
or list the levels inline.
```

Use the same rule and migration diagnostic for existing `consecutive` uses.
Inspect the resolved chain and the provenance of its ordering. Audit any other
order-sensitive constructs against the July proposal before broadening this
restriction.

## 6. Scheduled advancement

### 6.1 Surface and scope

```camdl
events {
  promote : advance(cohort) at term_starts
}
```

Add `advance(D)` as a compiler-provided action in `events {}` only. Use the
ordinary schedules of specification §13.2 supported by `transfer`, including
`at` lists, date ranges and list tables. The add-only `at_day` form remains
unavailable. For v1 require an unindexed declaration without a guard. Repeating
a whole-axis action under a binder would be easy to do by accident.

The action takes one declared population dimension. It reads neither a duration
nor a mortality rate. One firing advances one position, regardless of elapsed
time. The model supplies the schedule.

### 6.2 Reference expansion

For each stored integer compartment family carrying `D`, enumerate the Cartesian
product of its other declared population dimensions. For each fixed tuple, emit
one `transfer(fraction = 1, ...)` action per adjacent pair of levels of `D`.
Substitute only the coordinate of `D`. The actions belong to one event, which
keeps the declared name, schedule and source location; the schedule is stored
once. The actions of one event apply simultaneously, as the transfers of
separate events at one instant do (specification §13.10), and a conflict
diagnostic names the declared event. The expansion goes through the binder
expansion that indexed events and `consecutive(D)` already use, so a generated
transfer passes the same checks as a written one.

Consider this proposed acceptance fixture.

```camdl
time_unit = 'days

dimensions { age = [young, middle, old] }
compartments { S }
stratify(by = age)

init {
  S[young]  = 100
  S[middle] = 80
  S[old]    = 50
}

events {
  promote : advance(age) at [1, 2]
}

simulate { from = 0 'days  to = 2 'days }
```

The reference model replaces its events block with two ordinary events.

```camdl
events {
  step_young  : transfer(fraction = 1, from = S[young],  to = S[middle]) at [1, 2]
  step_middle : transfer(fraction = 1, from = S[middle], to = S[old])    at [1, 2]
}
```

| Day | Young | Middle | Old | Total |
| --: | ----: | -----: | --: | ----: |
|   0 |   100 |     80 |  50 |   230 |
|   1 |     0 |    100 | 130 |   230 |
|   2 |     0 |      0 | 230 |   230 |

For an isolated advancement of a vector of length $n$ with $n \ge 2$, the
resulting vector is

$$
(x_0, x_1, \ldots, x_{n-2}, x_{n-1})
\longmapsto
(0, x_0, \ldots, x_{n-3}, x_{n-2}+x_{n-1}).
$$

The middle slice is empty for two levels. The youngest slot clears and the
terminal slot retains its occupants. There is no wraparound, implicit death or
replacement. A separate adult compartment, or any terminal transition that
changes disease state, needs an explicit model rule.

### 6.3 Eligibility and timing

- Include all stored integer families carrying the dimension, even if other
  coordinates differ. A family with `[age, patch, vaccine]` advances within each
  patch and vaccine stratum. A vector family with only `[patch]` stays
  untouched. Derived quantities have no independent stock to move. Exclude them
  and show the exclusion in inspection.
- Reject `advance(D)` if any declared real family carries `D`. A per-cohort
  stock might need to move with people, while a continuous quantity attached to
  the slot might need to stay. Name the family and suggest explicit transfers.
  This rule concerns the declared family kind. The ODE backend still advances
  ordinary population compartments with real-valued trajectories.
- Reject an unknown or unordered dimension, fewer than two levels or no eligible
  families. Reject any eligible family for which a generated transfer is
  unsupported. In particular, preserve ordinary Erlang stages under same-family
  transfers and report the existing hyper-Erlang restriction (specification
  §9.4.1, E368). Never silently skip an unsupported population.
- Use the simultaneous event semantics of specification §13.10. All moves read
  the same state after inflows and, on a discrete step, after transitions.
  Existing checks on overlapping drains, staged transfers and colliding
  assignments still apply. Scheduled interventions follow in declaration order.
  Expanding the same action as sequential interventions would permit cascading.
- A birth added into the youngest slot on a promotion date advances immediately.
  In the example above, adding five to `young` on day 1 yields (0, 105, 130).
  Document the chosen birth interval convention in each demographic example.
  Preserve start-time effects, grid alignment and resume semantics from
  specification §13.2.
- Adding a new integer family carrying the axis automatically enrolls it.
  Inspection should list the families and report the number of generated
  actions. Use explicit transfers when the axis applies to only some families,
  or when progression is partial or conditional.

The expansion is a typed, built-in macro. A generated transfer must pass the
same checks as a hand-written one. No textual substitution, user macro language,
new random draw or integration algorithm is required.

### 6.4 Other effects on a promotion date

`advance(age)` consumes the entire contents of every nonterminal source it
moves. An additional positive drain from one of those sources on the same
effective step conflicts with the advancement. Drains from disjoint cells can
coexist. The terminal level has no outgoing promotion transfer.

For the §6.2 fixture, adding this event to `events {}` conflicts on day 1.

```camdl
vacc : transfer(fraction = 0.5, from = S[young], to = S[old]) at [1]
```

The source fractions sum to 1.5. The run refuses the conflict when it reaches
that instant, with the check that already refuses overdrawing drains between
written transfers; it reports the named events, the source cell, the effective
time and the fractions. The compiler does not check drain conflicts. A
compile-time check would restate the runtime rule with its own schedule
arithmetic, and it cannot know the run window, which the command line can
override; the two would then disagree about which runs are valid. `advance` and
the transfers it stands for therefore meet the same conflict cases with the same
diagnostics: fraction drains, count drains, constant expressions, recurring
schedules and overlapping advances. Retain the rules of specification §13.10 for
count drains, staged sources and concurrent assignments.

The declaration itself is validated at compile time, before any guard is
evaluated: the dimension exists and is ordered, the action is in `events {}`,
and the declaration has no index binders, no guard and no `at_day`.

For an optional school-entry policy, use a scheduled intervention on the
destination after promotion. In a variant of the fixture with `V[age]`
initialized to zero, enable the following intervention.

```camdl
interventions {
  entry_vacc : transfer(fraction = 0.5, from = S[middle], to = V[middle]) at [1]
}
```

On day 1 the expected state is S = (0, 50, 130), V = (0, 50, 0). With the
intervention disabled, the original table holds. This targets entrants because
the original middle cohort has already left. A terminal destination also retains
previous occupants, so vaccinating that whole destination would target more than
the entrants. Mandatory pre-promotion vaccination needs a separate schedule or
an explicit model of the split. Do not silently reorder effects or make a
structural event optional.

## 7. Scope and alternatives

| Modeling need                             | Recommended representation                                                                |
| ----------------------------------------- | ----------------------------------------------------------------------------------------- |
| Historical birth counts or rates          | Existing forcings, source transitions or scheduled additions                              |
| Mortality by age or risk                  | Existing indexed exits with a direct or mapped rate                                       |
| Continuous memoryless aging               | Existing rate transitions over `consecutive(D)`                                           |
| Less dispersed stochastic residence times | An explicit stage dimension with the age coordinate retained across disease transitions   |
| Calendar cohort promotion                 | `advance(D)` or explicit transfer events                                                  |
| Exact replacement at death                | Couple each modeled death to its replacement when that is the intended process            |
| Reported population trajectory            | Use an appropriate existing residual or balance mechanism subject to backend restrictions |

The April proposal correctly identified the need for safe defaults and automatic
coverage of new compartments. Two assumptions in that proposal would cause
problems.

1. An Erlang clock with $k$ equal-rate stages has coefficient of variation
   $1/\sqrt{k}$. At 20 stages the CV is about 22.4%. Reaching 5% takes 400
   stages. Hidden aging stages would also need a distribution at initialization
   and preservation across every disease transition.
2. Equal expected birth and death intensities do not guarantee a constant
   realized population on stochastic paths. Replacement, demographic
   fluctuations and external population constraints have different meanings.

The new design leaves these assumptions in the model. It also leaves some work
explicit. A heterogeneous model may still need mortality declarations per
compartment shape. General compartment selectors, named dimension subsets,
time-varying classifications, runtime structural tables and a dedicated
demographic runtime are outside v1.

## 8. Compiler architecture and delivery

### 8.1 Shared domain layer and delivery order

The present expander and the future `Typed_model` frontend both consume one
narrow OCaml layer that holds what the compiler knows about dimensions. Module
names and locations are chosen during milestone A0, against the source; the
signatures below state the responsibilities.

```ocaml
type index_val = { domain : Domain_id.t; ordinal : int }
type axis      = { label : string; domain : Domain_id.t }

type order_source = Declared | By_key of string   (* the order_by column *)
type ordering     = Ordered of order_source | Unordered

type ordered_domain   (* abstract: a domain known to be Ordered *)

val as_ordered     : registry -> Domain_id.t -> use:location
                     -> (ordered_domain, diagnostic) result
val adjacent_pairs : ordered_domain -> (index_val * index_val) list
```

`index_val` and `axis` are the types of the December proposal's §4.1. One
registry holds each domain's levels, labels, ordering and source locations, and
gives each domain an abstract identity local to one compilation. An index is
resolved to an `index_val`, and its domain checked against the axis it fills,
before it is reduced to a label.

`as_ordered` is the only way to obtain an `ordered_domain`, and it is where the
unordered-dimension diagnostic of §5.2 is issued. `adjacent_pairs` takes an
`ordered_domain`, so a caller cannot enumerate neighbours of an unordered
dimension. `consecutive(D)` and `advance(D)` both go through these two
functions. A level's `ordinal` is the enumerator's position and carries no
permission to use adjacency.

Milestones D and E add typed static index expressions, validated level-table
cells and static predicates to this layer. A table returning `level(contact)` is
the December proposal's `TIndex contact_id` at the declared shape. Physical
units and general dependency analysis stay outside the layer.

The expander supplies declarations to the layer and uses its results to emit
flat references and transfers. Only the adapter from resolved indices back to
the expander's label strings is temporary. Inspection, diagnostics and
declaration metadata read the same resolved order and expansion records. At the
`Typed_model` cutover these modules and their tests are kept, the adapter is
replaced, and lowering is compared against the fixtures of §8.3.

**Where a dimension's identity is known.** An index passes through three
representations, and its dimension is attached to the first two.

1. _Source._ Before anything is expanded, `check_index_dimensions` gives each
   index variable the `Domain_id.t` of the dimension its binder names, and
   judges every index and guard the model writes, including those in a `let`
   that nothing reads and in members a guard removes. It reports every fault it
   finds. `Expr_sites` lists what it visits, and the build fails when the syntax
   tree gains a declaration or field that the list does not account for.
2. _Member environment._ While one member of a family is expanded, each variable
   is bound to an `index_val` with its label, or to the compartment that a
   `c in compartments` binder stands for. `levels_of_items` is the only function
   that turns an index of a reference into a level, and it accepts a variable
   only when its domain is the axis's. Guards compare domains in the same way.
3. _Name._ `cell_name` and `member_name` join the labels into a flat name such
   as `S_child_north`, and `cell_offset` turns the levels into a table position.
   The dimension is erased here. From this point the compiler and the IR hold
   strings and numbers.

A reference that the source check missed therefore still meets a comparison of
domains before its name is formed. It has no value, and the compile ends with an
internal error (E001) if nothing else was reported. The source check remains the
only judge of a member that a guard removes, which is never resolved, and of a
`let` that nothing reads, whose failure to resolve is otherwise recorded in the
IR as text and does not stop the compile. It is also the only one that can say
where a variable was bound.

Two parts of this boundary are conventions of the expander and are not enforced
by its types. A family's own members are named from the labels of its own
binders, by code that joins strings at each kind of declaration. After erasure,
two declarations can expand to one name, which the duplicate-name check refuses
by comparing the expanded strings.

The [typed-algebra proposal](2026-12-03-typed-algebra-compiler.md) removes the
boundary. Elaboration (its §3.1) resolves each reference once, so an indexed
reference in `Typed_model` holds `index_val`s (§4.1) under one binder
representation (§4.2), and no expression that has passed elaboration contains an
unresolved index. The source check and the member environment are then one step,
and names are formed only when `Typed_model` is lowered to the IR.

**Delivery order.** The milestones are implemented in the order A0, A1, B, C, D,
E, F. A1 comes directly after A0 because the lookup of §3.1 compiles today and
reads the wrong cells. The order is a priority, and the dependencies are
narrower: advancement (B, C) needs only the registry of A0, and level tables (D,
E) need A1. Neither needs the `Typed_model` frontend.

| Milestone                 | Depends on | Completion criterion                                                                                                                                                                                        | Engineer-days |
| ------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------: |
| A0 · Domain registry      | —          | The registry is the single source of domain order, identity and family shapes. Every site that resolves an index or a binder is listed, with a note of which can share the new resolver. Outputs unchanged. |           1–2 |
| A1 · Nominal checking     | A0         | Every index consumer is checked, including named indices and members a guard would prune. Affected fixtures and models are audited. The mismatch is a hard error.                                           |          5–10 |
| B · Ordered dimensions    | A0         | Symbolic ranges expand, `order_by` is validated, and adjacency over an unordered dimension is refused with the migration diagnostic.                                                                        |           2–3 |
| C · Scheduled advancement | B          | `advance` lowers to existing events, covers mixed shapes, timing and conflicts, and matches the explicit model of §6.2.                                                                                     |           2–4 |
| D · Level tables          | A1         | Static maps resolve from inline and file sources and through nested lookups. Invalid consumers (§4.3) are refused.                                                                                          |           3–5 |
| E · Guards and consumers  | D          | One predicate checker serves reductions, observations and event families. Noise identity and reporting are verified.                                                                                        |           3–6 |
| F · London comparison     | C and E    | The explicit cohort model is lifted, its terminal handling documented, and its outputs and costs compared (§8.4).                                                                                           |           2–4 |

The ranges are planning estimates for one maintainer familiar with camdl,
including targeted tests, review fixes and documentation. The nominal check (A0
and A1) takes 6–12 engineer-days. The first release with advancement (A0, A1, B,
C) takes 10–19. The whole of A0–F takes 18–34. The A1 range is provisional: the
expander holds 24 references to its index-resolution function and the December
proposal counts five separate walkers of the syntax tree, and how many of those
sites can share one resolver is what the A0 audit establishes. A1 is
re-estimated when A0 is complete, and D and E with it. Refitting models, the
full frontend replacement, canonical enumeration and forecast provenance are
outside these figures.

**Use by the London model before milestone E.** The model keeps its numeric
membership tables, restricted sums and shared noise drivers until E, and uses
`advance` from C with the child-only dimension and explicit adult exits of §8.4.

**Migration.** A nominal mismatch and adjacency over an unordered dimension are
hard errors from the release that introduces each check, after the audit of
fixtures and known models. Each has a located diagnostic that names the
replacement and an entry in `docs/language-changes.md`. Before milestone D
exists, the nominal diagnostic suggests a binder of the right dimension,
explicit per-level references or an existing membership table, so that no
migration requires a feature that has not shipped. `level` and `advance` are
recognised only in table-kind and event-action position and reserve no
identifier.

**Cost.** A family with $n$ levels and $q$ combinations of its other population
axes generates $(n-1)q$ transfers for each `advance`, before stage handling.
Milestone C compares compilation time, IR size, memory and particle-filter
throughput with a matched explicit model, and checks whether one long schedule
is stored once or once per generated event. A shorter source file does not
reduce the state space the runtime simulates.

### 8.2 Inputs, model identity and the IR

The new inputs are all read when the model is compiled. Under the existing
contract (specification §6.5 and §19.1) a compile-time file becomes part of the
compiled model, which names no file, and the model's identity is the hash of
that compiled model.

| Input                                                     | Class    | Where it lands                                                                                       | Pinned by                                                                                                                           |
| --------------------------------------------------------- | -------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `order_by` column of a dimension's `read()` file          | identity | The order of the dimension's levels, and so the compartments, pairs and events of the compiled model | A changed key order changes the model hash. Shuffled rows under one `order_by` give byte-identical IR and the same hash.            |
| File behind a `level(D)` table                            | identity | The cells each lookup and guard resolves to, and so the expanded rates, sums and observation flows   | A changed assignment that a model uses changes the model hash. Shuffled rows give byte-identical IR.                                |
| Inline level table, symbolic range, `advance` declaration | identity | The same places, through the model source                                                            | A range and its written-out list give byte-identical IR. `advance` and its explicit transfers give the same expanded events (§8.3). |

No identity type gains a field and no hash version changes: the inputs reach
identity only through the compiled model, as every `read()` table does. Two
consequences follow from that. A level-table assignment that no expression uses
does not change the compiled model or its hash. Row order is guaranteed not to
matter only where the ordering contract says so, which is a dimension with
`order_by` or an inline list; the first-occurrence order of an unordered
file-read dimension still reaches identity until the July proposal changes it.
The record of which source text and files a model was compiled from is kept as
it is today and gains no field here.

`advance` is expected to lower to the event actions the IR already has, with no
change to `ir/VERSION`. Milestones B and C add golden fixtures and are expected
to move no existing golden: the July proposal's survey found that every golden
using `consecutive` chains an inline or synthesized dimension. The
declared-model section, the record of the model as written that `camdl diff`
reads, gains the new constructs and moves to its schema version 2. The compiler
writes version 2 for every model. Readers accept version 1 and convert it, where
it is read, into the one representation the rest of the code uses, so that
models and bundles written earlier stay readable. A guard has one
representation, a comparison of two index expressions or of a table cell with a
number, and a version-1 guard is converted to it, including its table reference
where the stored form holds enough to recover one. The section is in no model
hash and no run identity, so the change re-keys no stored result; `ir/VERSION`
does not change. The committed goldens change in the section's version field,
and in the guard encoding where a model has a guard, in one commit of their own.

### 8.3 Acceptance tests

| Area               | Required check                                                                                                                                                                                                                                                                                      |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Type identity      | With identical labels on distinct dimensions, reject swapped binders and wrong map results in both positional and named references. Allow an explicit crosswalk. Test an otherwise pruned member.                                                                                                   |
| Guards             | Exercise nested mappings, label equality, same-dimension comparisons and existing numeric predicates. Reject ordering of levels, dynamic lookups and parameter-dependent support.                                                                                                                   |
| Tables             | Compare inline, CSV and TSV forms, repeated axes with labels and multidimensional maps. Reject missing or duplicate keys, invalid labels, units and unintended extra dimensions.                                                                                                                    |
| Ordering           | Compare inline, range and ordered file forms. Shuffle rows. Reject missing ordering for both adjacency operations. Test fractional and negative keys, ties, missing and non-finite keys, disagreeing keys, padding, malformed bounds, duplicate levels and ordinary iteration over unordered files. |
| Model semantics    | Compare grouped hazards, selected noise driver identities, restricted state sums and windowed flow projections with an explicit reference model.                                                                                                                                                    |
| Advancement        | Run the two-step fixture and a two-level case on ODE, Gillespie and chain-binomial backends. Check conservation by family and by every preserved coordinate immediately across each isolated move.                                                                                                  |
| Mixed structure    | Include staged E and I, an extra vaccine axis, an unaffected vector family and a newly added age-stratified family. Refuse a real family on the advancing axis and a hyper-Erlang source. Exercise ordinary families under ODE.                                                                     |
| Consumers          | Test both sides of the numeric/level boundary in §4.3. Exercise numeric initial conditions, forcing tables, allocation matrices and schedules.                                                                                                                                                      |
| Concurrent effects | Reproduce the 1.5 drain conflict, a disjoint drain, a grid collision and the enabled and disabled destination vaccination in §6.4. Check the diagnostic phase when schedule values are unknown.                                                                                                     |
| Event boundaries   | Test same-time births, interventions, conflicts, start-time promotion, off-grid scheduling, resume and duplicate generated actions. Verify results against explicit transfers.                                                                                                                      |
| Reproducibility    | Compare deterministic trajectories within existing tolerances and fixed-seed stochastic paths under identical expansion order. Check source attribution and the identity cases of §8.2.                                                                                                             |

### 8.4 London verification

**Does the compiler preserve an existing cohort model?** Freeze a reference
model with explicit transfers, a matched initial age distribution, identical
dates, shared noise identities, transition order and terminal rules. Compare
every age-by-state total immediately around promotions, then observation flows,
deterministic trajectories within numerical tolerances, and stochastic paths
under matched random draw ordering. When ordering changes, document it and
compare distributions separately. Run these fixtures again during the future
typed-frontend cutover.

The reference is the termly London cohort model of the downstream measles
project (`models/exploratory/m5c_cohort_termly_c2.camdl` in that project,
written by its generator `analysis/cohort/cohort_model.py`). It is an external
model with no committed revision, and camdl's tests do not read it: the boundary
fixture below is self-contained. Its `events {}` block holds 14 declarations on
one `term_starts` schedule, which expand to 229 assignments: 220 that shift five
compartments along the 44 adjacent pairs of 45 cohorts, five that empty `k00`,
and four that add the contents of `k44` to the adult compartments, the last
being `RA = RA + R[k44] + M[k44]`. Its cohort dimension is read from a file and
chained with `consecutive`, so it also exercises the migration of §5.2.

The model keeps separate adult compartments and sends residual `M[k44]` to `RA`,
where the uniform model of §2 would keep maternal protection in `M[adult]`. The
comparison therefore uses a child-only axis `cohort = [k00..k44]`, with `SA`,
`EA`, `IA` and `RA` outside it and only `M`, `S`, `E`, `I`, `R` stratified by
cohort. Six declarations then replace the 14, for the unstaged deterministic
reference.

```camdl
events {
  promote : advance(cohort) at term_starts
  leave_S : transfer(fraction = 1, from = S[k44], to = SA) at term_starts
  leave_E : transfer(fraction = 1, from = E[k44], to = EA) at term_starts
  leave_I : transfer(fraction = 1, from = I[k44], to = IA) at term_starts
  leave_R : transfer(fraction = 1, from = R[k44], to = RA) at term_starts
  leave_M : transfer(fraction = 1, from = M[k44], to = RA) at term_starts
}
```

This works because `advance` has no drain from the final slot. All five explicit
exits read the pre-promotion contents of that slot. Children arriving from `k43`
stay in `k44` until the next promotion. For example, starting with 11 in
`S[k43]`, 7 in `S[k44]` and 50 in `SA` leaves 11 in `S[k44]` and 57 in `SA`. The
boundary fixture holds nonzero `M[k44]` and `R[k44]` together to check that both
additions reach `RA`. An axis containing `adult` would introduce competing
drains at `k44` and invalidate this construction.

For Erlang-staged versions, a transfer into a different compartment family
enters its first stage (specification §9.4.1). If the intended adult boundary
preserves disease stage, use explicit stage-to-stage terminal transfers with
matching stage counts, or a uniform same-family representation with separately
verified maternal handling. Do not claim staged equivalence from the unstaged
test.

**Does retaining cohorts change scientific conclusions?** First run a
demographic-only trajectory with known cohort sizes, initial positions, births
and promotion dates. Audit entrants, leavers, mortality and age totals. Then
compare pooled and cohort models at common parameters and after refitting. Hold
contact settings, reporting windows and the noise model fixed where possible.
Examine susceptible fractions at school entry and exit, age-specific predictions
and sensitivity to resolution. These trajectories may differ by design. This
experiment does not gate the compiler release.

## 9. Companion documents and deferred work

The December and July proposals agree with this one on surface and on ownership
(§1.1). The December proposal's examples use the symbolic range and `level(D)`
table, its Phase 4 consumes the features delivered here, and its decision on
when nominal index typing lands is recorded as milestones A0 and A1. The July
proposal's `order_by` rules are those of §5.2, and its guard on `consecutive` is
delivered by milestone B. The April vital-dynamics proposal is marked
superseded.

The implementation updates specification §§5–6, 8–9, 12–13 and 24–26 with the
rules and examples, and adds the `noise {}` block of specification §9.8.1 to the
declaration list of specification §24.1, which omits it.

A follow-up, outside this proposal: a run preflight that reports a provable
drain conflict before the run starts. It uses the runtime's own conflict check
and fire-time computation after the effective run window and the schedules are
bound, and adds no second implementation of the rule.

Outside this proposal: named subsets, a selector argument to `advance`, general
finite iteration domains, `sequence()`, the expression and units rewrite, scalar
external inputs, classifications that change during a run, and provenance
unification. The forcing-unit defect the December proposal records as its Bug 2
is fixed separately, with its own regression test.

## References

- The camdl Language Specification, especially §§5–6, 8.2.1, 9.3–9.5, 9.8.1,
  12.1, 13 and 24–25.
- Dimensions and stratification, including the current rate-based aging example.
- Schenzle (1984), An age-structured model of pre- and post-vaccination measles
  transmission.
- Conlan et al., Resolving the impact of waiting time distributions on the
  persistence of measles, §§5.2–5.3 on fractional and cohort aging.
