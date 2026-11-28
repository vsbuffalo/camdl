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

6. **Unused: `SimError::AbsorbingState` is never raised.** No code outside tests
   constructs it: a search of `rust/crates` finds the definition, the two
   classification predicates, their tests, and one message test in
   `cli/src/util.rs`. Both predicates classify an error the simulator does not
   produce. Fix: delete the variant, or find the Gillespie condition it was
   meant for and raise it.

## Architectural findings in `SimError`

These are larger than a fix-it entry. Each is a place where a comment in
`error.rs` describes a rule the types do not enforce.

### `PFDegenerateKind` carries a variant that is never a degeneracy

`PFDegenerateKind` (entry 1 above) has three variants, and two functions return
it. `check_pf_degeneracy` returns only `AllParticlesDead` or `EssCollapsed`.
`check_iteration_budget` returns only `IterationBudgetExceeded`. `pf_bail_error`
then takes the union and splits it again into two different errors:

```rust
// inference/degeneracy.rs, today
pub fn check_pf_degeneracy(..)    -> Option<PFDegenerateKind>   // 2 of 3 variants
pub fn check_iteration_budget(..) -> Option<PFDegenerateKind>   // the 3rd only
pub fn pf_bail_error(kind: PFDegenerateKind, obs_window: usize, elapsed_s: f64) -> SimError {
    match kind {
        PFDegenerateKind::IterationBudgetExceeded { attempted_substeps, budget_substeps } =>
            SimError::PFIterationBudget { obs_window, attempted_substeps, budget_substeps },
        other => SimError::PFDegenerate { kind: other, obs_window, elapsed_s },
    }
}
```

Consequences in the code today:
`SimError::PFDegenerate { kind: IterationBudgetExceeded, .. }` can be written
and is never built; a test that matches on the kind carries a `panic!` arm for
it (`sim/tests/pf_watchdog.rs:219`); the two substep counts are declared twice,
on the kind and on `SimError::PFIterationBudget`; and the budget path computes
an `elapsed_s` that `pf_bail_error` discards (`particle_filter.rs:532`).

A representation without the illegal state:

```rust
pub enum PFDegenerateKind { EssCollapsed { last_ess: Vec<f64> }, AllParticlesDead }
pub struct BudgetOverrun { pub attempted_substeps: u64, pub budget_substeps: u64 }

pub fn check_pf_degeneracy(..)    -> Option<PFDegenerateKind>
pub fn check_iteration_budget(..) -> Option<BudgetOverrun>
```

Each call site then builds its own error, and `pf_bail_error` is deleted. This
touches `inference/particle_filter.rs`, a high-risk file, at its call sites. It
does not change which error any run returns.

### Two predicates encode a three-way classification

`is_per_particle_recoverable` and `is_structural` together sort every error into
one of three handling classes:

| recoverable | structural | handling                                         |
| ----------- | ---------- | ------------------------------------------------ |
| true        | false      | the filter kills one particle and continues      |
| false       | false      | the filter call fails; the caller rejects θ (−∞) |
| false       | true       | the run stops                                    |
| true        | true       | not allowed                                      |

The fourth row is excluded by a unit test
(`recoverable_errors_are_never_structural`), not by the types. The test checks a
hand-written list of recoverable errors, so a new recoverable variant that is
not added to the list is not checked. The two predicates are also built
differently: `is_structural` is a `match` with no wildcard arm, so a new variant
must be classified, while `is_per_particle_recoverable` is a `matches!`, so a
new variant is "not recoverable" without anyone deciding so.

A representation in which the fourth row cannot be written:

```rust
pub enum Handling {
    /// The filter kills the particle that raised it and continues.
    KillParticle,
    /// The evaluation at this θ failed; a sampler scores −∞ and rejects.
    RejectEvaluation,
    /// The run stops and reports the error.
    Stop,
}
impl SimError {
    pub fn handling(&self) -> Handling { match self { /* no wildcard arm */ } }
}
```

The call sites are `DeathMask::classify`, which asks whether to kill the
particle, and seven that ask whether to stop: three in `cli/src/fit/pmmh.rs`,
one each in `fit/runner.rs` and `fit/dt_check.rs`, and two in
`inference/pgas.rs`, a high-risk file. The drift-guard test is then deleted. No
error changes class.

### Errors from three levels share one type

`SimError` holds errors raised while evaluating a rate or stepping one particle
(`NumericalCollapse`, `NegativeCount`), errors raised by a whole filter call
(`PFDegenerate`, `PFIterationBudget`), and one raised by a sampler about a chain
(`NonFiniteChainStart`). Both predicates accept all of them, so
`is_per_particle_recoverable` answers for a chain-level error that no particle
can raise. The handling of `PFDegenerate` and `NonFiniteChainStart` at a chain's
start, a `BadInit` skip, is a fourth class that neither predicate expresses:
callers match on the two variants by name (`cli/src/fit/pmmh.rs:532` and `:563`,
`fit/runner.rs:969`, `fit/pgas.rs:1058`). This is an observation with no
proposed representation yet. The `Handling` enum above could carry a `SkipChain`
class, or the levels could be separate types.
