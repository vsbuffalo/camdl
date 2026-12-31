# Release notes draft: typed dimensions, level tables and cohort advancement

Date: 2026-12-31

Status: draft for the next release's notes. The `release-notes` skill folds it
into `RELEASE_NOTES-<version>.md` when the release is cut, then deletes it.

Covers
`docs/dev/proposals/2026-12-30-typed-dimensions-level-tables-cohort-advancement.md`.
The per-change migrations are the 2026-12-30 entries of
`docs/language-changes.md`; this note collects what a release reader needs
first.

## Models that compiled to the wrong model before this release

Earlier releases compiled each construct below without a message and produced a
model other than the one written. A result from a model that uses one of them
may be wrong and should be recomputed.

**How to find affected models.** Recompile every model with this release. All
but one of the constructs are now refused, with the error code in the table, so
a model that still compiles and does not match the one exception was not
affected by any of them. The exception is a `consecutive` pair in the head of an
indexed `let`: it now compiles to the correct model, with no message, so it has
to be found by reading the source.

| Construct                                                                                                                     | What earlier releases did                                                                                      | Now                                        |
| ----------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| A scalar `let` named like a member of an indexed `let`: `let x[a in age] = ...` beside `let x_young = sum(...)`               | One value was used for both `x[young]` and `x_young`: whichever the model used first                           | **E278**                                   |
| `let older[(a, old) in consecutive(age)] = S[old]`, where the second variable has the name of a level                         | The second variable was dropped and every member read that level: `older[young]` was `S[old]`, not `S[middle]` | Compiles; each member reads the next level |
| `incidence(move[patch = north])` for a transition with two `patch` indices                                                    | Read the flow `move[north, north]`                                                                             | **E333**                                   |
| A compartment stratified twice by one dimension                                                                               | The compartment got a cell for every pair of levels, which `S[young]` did not name                             | **E432**                                   |
| `gamma[child]` on a parameter that takes no index                                                                             | Read a separate parameter named `gamma_child` if one existed                                                   | **E299**                                   |
| A variable over a dimension used as a name or number: `k[low]` with `kind = [S, I]`, or `a * S[a]` with `age = [beta, alpha]` | Read the compartments or parameters whose names matched the levels                                             | **E431**                                   |
| An index that is not a level, in the body of a `sum` that selects no level or in a member its `where` guard removes           | Compiled to a zero term or a missing transition                                                                | **E263**                                   |
| A dimension with no levels, or a level listed twice                                                                           | Every declaration indexed by an empty dimension compiled to nothing                                            | **E428**                                   |
| A dimension or forcing file whose header has an unnamed first column (row numbers from R or pandas)                           | Every column was read one place to the left, so the levels were the row numbers                                | **E383**                                   |
| A dimension file with a short row, or a blank cell in the level column                                                        | The row was skipped, or the level took the name of the next cell                                               | **E206**, **E428**                         |
| A table `read("a.tsv", column = "v")` or another argument `read` does not take                                                | The argument was ignored and the column named after the table was read                                         | **E433**                                   |

**The one case no error marks.** Search model sources for an indexed `let` whose
head binds a pair:

```
grep -nE 'let +[A-Za-z_0-9]+\[\(.*\) +in +consecutive\(' *.camdl
```

A match is affected only if the second variable of the pair is spelled like a
level of the dimension. Any other spelling was refused before (**E100**), so no
result exists from it.

**What to do with an affected model.** Apply the migration in the matching entry
of `docs/language-changes.md`, then rerun every simulation and fit made from the
old model.

## New refusals of models that compiled correctly

- A `let` that shares a name with a member of an indexed `let` is **E278** also
  where both were inlined and each read its own expression.
- `consecutive(D)` over a dimension read from a file without `order_by` is
  **E399**. Add `order_by = "column"` to the `read(...)`.
- An inline `level(D)` table over an axis with no declared order is **E430**.
- A repeated `ignore = [...]` or a second path in a table's `read(...)` is
  **E433**, also where the extra argument changed nothing.

## New language features

- Ordered dimensions: symbolic ranges (`k00..k44`) and
  `read(..., order_by = "...")`.
- `advance(D)` in `events {}` moves every cohort one level along an ordered
  dimension.
- Tables whose cells are levels, `level(D)`, and their use as indices.

## Compatibility

`ir/VERSION` is unchanged at 0.57. The declared-model section of a compiled
model is written as schema version 2; version 1 documents are still read.
