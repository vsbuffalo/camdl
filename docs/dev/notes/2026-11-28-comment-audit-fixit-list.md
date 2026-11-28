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

Entries 7 to 22 were found by a subagent reading the named file. "Read" means
the session lead also read the code that shows it; the rest were verified by the
subagent only. None has been run.

`compiled_model.rs`:

7. **Mismatch (read): the construction-time evaluator turns undefined arithmetic
   into 0.** `eval_table_expr` evaluates forcing knots, breakpoints and periods
   when a model is built. Its doc says its operators "MUST match the semantics
   in `eval_expr`". They do not: `eval_expr` returns
   `SimError::NumericalCollapse` for a division or modulus by zero, a non-finite
   power, a `sqrt` of a negative and a `log` of a non-positive value, and
   `eval_table_expr` returns 0 for each. A knot time written as `1/0` is
   therefore 0 with no error. The doc also still describes table values, which
   are resolved elsewhere. The comment was left as it is, because the code may
   be the side that is wrong. Fix: return the same typed errors, then rename the
   function for what it evaluates.

8. **Message (read): "only Const and Param are valid".** The fallback error of
   `eval_table_expr` lists two accepted node kinds; the function accepts seven.

9. **Message: a bad inline table value is reported as a forcing coefficient.**
   `resolve_coeff` resolves forcing coefficients, lags and inline table values,
   and its error says "forcing coefficient" for all three.

10. **Message: issue numbers in error text**, at five sites in this file
    (gh#122, gh#121, gh#272, gh#938, gh#275), and one error that cites language
    spec §13.7 where the rule is §13.2.

11. **Mismatch, undecided: the refusal of a state-dependent overdispersion.**
    The comment and error say a PGAS site would evaluate σ² "against a zero
    scratch". The two PGAS density functions the subagent read evaluate σ² at
    the counts before the step. The refusal may be stricter than needed.
    Deciding needs all three σ² evaluation sites read; the comment was left
    alone.

12. **Duplicated logic: the recurring fire-time loop exists twice**, in
    `compiled_model.rs` and `intervention.rs`, with nothing keeping them equal.

13. **Illegal state: a parametric schedule may reference `t` and `dt`.**
    `intervention_fire_times` evaluates a schedule expression with `t = 0` and
    `dt = 0`. Construction refuses state references in it and admits `Time` and
    `Dt`, which no compiler output contains. Fix: refuse them at construction.

14. **Wildcard arm in a dependency walk.** `collect_int_comp_deps` ends in
    `_ => {}`, so a new expression variant that reads a compartment is left out
    of Gillespie's sparse-update set and the propensity is not recomputed. Its
    sibling walks match every variant. `expr_is_time_dependent_memo` ends in
    `_ => false`. Fix: match every variant in both.

15. **One fact stored twice (suspected):** `int_comp_indices` and
    `int_local_to_global` hold the same values, as do the two real-compartment
    vectors.

`inference/multi_stream_obs.rs`:

16. **Illegal state (read): an unreachable `Interval` arm in `bind`.** The reset
    schedule matches on `periods()`, and in the `None` case matches the stream's
    temporal kind with an `Interval` arm commented "an interval stream with no
    declared periods". `periods()` is `None` only for instant streams. Fix: the
    reset schedule becomes a method on `StreamTimes`.

17. **Message: `gh#681` in three refusal messages**, which tests assert by that
    substring.

18. **Unused outside tests:** `StreamProjection::resets_after_observation`,
    `BoundObs::stream_times`, and the `pub #[doc(hidden)]`
    `log_likelihood_from_flows`.

19. **A field that is a local:** `Stream.reset_at_union` is read only in `new`,
    to clone it into each slot.

20. **Name:** `n_interval_streams()` returns the number of accumulator bins, and
    a flow-ratio stream owns two.

21. **Bare tolerance:** `debug_assert!((rec.t - t).abs() < 1e-9)` in
    `ode_loglik_and_grad`.

22. **Stale scratch entries (suspected):** `with_scratch_int_from_counts` copies
    the first `counts.len()` entries of a thread-local buffer, so entries past
    that keep values from an earlier, longer call.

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
