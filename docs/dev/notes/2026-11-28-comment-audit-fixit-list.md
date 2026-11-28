# Code problems found while editing comments

Date: 2026-11-28

The source-comment audit changes comments only. A comment that needs a long
explanation, or that turns out to be false, often marks a problem in the code
beside it. Those problems are listed here, one entry each, and none is fixed by
the audit. Each entry says what was observed, where, and what a fix would be. An
entry is removed when an issue is filed for it or the fix lands.

Kinds: **illegal state** (a value the type permits and the program never
builds), **message** (user-facing text that is wrong or carries an issue
number), **unused** (a field or item nothing reads), **mismatch** (comment, code
and specification disagree and the comment was left alone).

## `rust/crates/sim`

1. **Illegal state: `PFDegenerateKind::IterationBudgetExceeded` inside
   `SimError::PFDegenerate`.** `error.rs`, `inference/degeneracy.rs`
   (`pf_bail_error`). The kind enum has three variants, and `pf_bail_error`
   always converts `IterationBudgetExceeded` to `SimError::PFIterationBudget`,
   so `PFDegenerate { kind: IterationBudgetExceeded, .. }` is never built but
   every match on `PFDegenerate.kind` must handle it. Fix: the detector returns
   a two-variant degeneracy kind or a budget overrun as separate types.

2. **Message: `NonFiniteParameter` recommends a flag that does not exist.**
   `error.rs`. The text ends "investigating gradient stability via --check-grads
   (gh#78, not yet implemented)". No `--check-grads` flag exists in
   `rust/crates`. Fix: remove the line.

3. **Message: issue numbers in error text.** `error.rs`, `PFIterationBudget`:
   "(gh#147 M3.1: a deterministic compute-blowup guard — …)". Fix: reword
   without the tag. A sweep of every `#[error(...)]` and `format!` message for
   `gh#` is needed; this entry is the first instance found, not a count.

4. **Unused, unconfirmed: `SimError::PFDegenerate.elapsed_s`.** `error.rs`,
   `inference/degeneracy.rs`. The field is described there as display-only. It
   makes the error's text depend on wall-clock time. Not yet checked: whether
   any stored output includes the message. Fix, if nothing needs it: drop the
   field.

5. **Mismatch, unconfirmed: a wrong-arity table lookup under the unresolved
   evaluator.** `propensity.rs` raises `SimError::TableLookup` for a lookup with
   other than one index, and `is_per_particle_recoverable` admits every
   `TableLookup`. `ir::validate` refuses such a model first, so this is
   reachable only for a model that skipped validation. Fix: a separate variant
   for the arity error, or an `unreachable` with the validator named.
