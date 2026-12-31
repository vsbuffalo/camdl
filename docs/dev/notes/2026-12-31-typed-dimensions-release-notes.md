# Release notes draft: typed dimensions, level tables and cohort advancement

Date: 2026-12-31

Status: draft for the next release's notes. The `release-notes` skill folds it
into `RELEASE_NOTES-<version>.md` when the release is cut, then deletes it.

Covers
`docs/dev/proposals/2026-12-30-typed-dimensions-level-tables-cohort-advancement.md`.
The per-change migrations are the 2026-12-30 entries of
`docs/language-changes.md`; this note collects what a release reader needs
first.

## Historical results advisory

Earlier versions and development builds compiled the constructs below without a
message. Those in the first table produced a model other than the one written,
so a result computed from such a model may be wrong. Each was reproduced with
the development build at `36657bda0`; the tagged `v0.1.0-alpha` was not tested.

### Constructs confirmed to compile to a wrong model

| Construct                                                                                                                                                              | What the compiled model did                                                                                               | Now                                               |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| A variable over one dimension used as an index on another that shares level names: `mu[a]` with `a in age`, where `mu` is indexed by `risk` and both are `[low, high]` | Read `mu` at the `risk` level with the same name as the `age` level, with no declared relation between the two dimensions | **E398**                                          |
| A scalar `let` named like a member of an indexed `let`: `let x[a in age] = ...` beside `let x_young = sum(...)`                                                        | Used one expression for both `x[young]` and `x_young`: whichever the model read first                                     | **E278**                                          |
| `let older[(a, old) in consecutive(age)] = S[old]`, where the second variable of the pair is spelled like a level                                                      | Dropped the second variable, so every member read that level: `older[young]` was `S[old]`, not `S[middle]`                | Compiles, with each member reading the next level |
| `incidence(move[patch = north])` for a transition with two `patch` indices                                                                                             | Observed the flow `move[north, north]` alone                                                                              | **E333**                                          |
| `gamma[child]` on a parameter that takes no index                                                                                                                      | Read a separate parameter named `gamma_child` when one was declared                                                       | **E299**                                          |
| A variable over a dimension used as a declared name: `k[low]` with `k in kind` and `kind = [S, I]`                                                                     | Read the compartments `S[low]` and `I[low]`                                                                               | **E431**                                          |
| A variable over a dimension used as a number: `a * S[a]` with `age = [beta, alpha]`                                                                                    | Read the parameters `beta` and `alpha`                                                                                    | **E431**                                          |
| A dimension file whose header has an unnamed first column, as R and pandas write row numbers                                                                           | Read every column one place to the left, so the levels were the row numbers                                               | **E383**                                          |
| A numeric table's `read("w.tsv", column = "v")`                                                                                                                        | Ignored `column` and read the column named after the table                                                                | **E433**                                          |

### Accepted before and refused now as a precaution

No wrong result was demonstrated for these. Each was accepted without a message
and either has no defined meaning or can hide a mistake.

| Construct                                                                                                                               | Why it is refused                                                                                   | Now                |
| --------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | ------------------ |
| A compartment stratified twice by one dimension                                                                                         | The compartment got a cell for every pair of levels (`S_young_old`), which `S[young]` does not name | **E432**           |
| A level name that is not in the dimension, inside an unused `let`, a member its `where` guard removes, or a `sum` that selects no level | The misspelling was never reported                                                                  | **E263**           |
| A dimension with no levels, or a level listed twice                                                                                     | Declarations indexed by it have no defined members                                                  | **E428**           |
| A dimension or forcing file with a row shorter or longer than its header, or a blank cell in the level column                           | A row could be skipped or a level misnamed                                                          | **E206**, **E428** |
| A repeated keyword or a second path in a table's `read(...)`                                                                            | The extra argument was ignored                                                                      | **E433**           |

### Finding affected models

Recompile every model with this release. A model that is refused with one of the
codes in the first table used that construct and is potentially affected. That
does not show that its earlier results were incorrect: each defect was confirmed
in a test model, not in any particular historical result, and how far a result
moves depends on the model. Apply the migration in the matching entry of
`docs/language-changes.md`, recompute, and compare with the earlier result. A
code from the second table marks a model to inspect.

A model that compiles is not thereby shown to be unaffected. The `consecutive`
construct in the first table now compiles to the corrected model with no
message, and this list covers only the defects that were found. As a screening
aid for that construct, list the files in which an indexed `let` binds a
`consecutive` pair in its head, however many variables the head binds and
however it is broken across lines:

```
perl -0777 -ne 'print "$ARGV\n" if /\blet\s+\w+\s*\[[^\]]*\bconsecutive\s*\(/' *.camdl
```

In each file listed, a `let` is affected if the second variable of its pair is
spelled like a level of the dimension. With any other spelling the model was
refused (**E100**). The search can miss a `let` whose head contains a `]` before
`consecutive`, so read the indexed `let` declarations of any model whose results
matter.

## Other new refusals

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
