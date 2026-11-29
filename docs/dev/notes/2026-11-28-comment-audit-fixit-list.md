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

## Second pass: the compiler, the run store, scheduling, the IR and the tests

The second pass covered `ocaml/lib/compiler`, `ocaml/lib/ir`,
`rust/crates/ir/src`, the run store, the scheduling and time files and the
integration tests. Its findings are grouped below by the three categories the
proposals keep apart. Each carries how it was established: **reproduced** (a
model or command was run and the output is in the issue), **read** (the code was
read and no run was made) or **suspected** (a reading the reader was not sure
of). Entries with an issue number are tracked there; the others are not filed.

### Category 1: a correctness defect that exists today

Reproduced, and filed:

- **gh#1391.** A `quantities` or reactive-intervention declaration indexed by
  `p` whose body sums over `p` again compiles, and every cell is the global sum.
  The same shadowing elsewhere is refused with E283.
- **gh#1392.** A `nan` cell in a table read from a file compiles to 0; an `inf`
  cell crashes the compiler.
- **gh#1395.** Two `set`s on one compartment in one event are accepted. Each
  becomes a change relative to the same starting value and the changes add: from
  `I = 10`, the body `I = 50  I = 70` leaves `I = 110`.
- **gh#1393.** `date_range(..., every = 1.5 'days)` compiles to a 2-day step.
- **gh#1387.** A lineage parent written `I^1` or `-(-I)` gets weight 0. With one
  parent, `lineage realize` then refuses; with two, attribution would go wholly
  to the plainly written one (that case was not run).
- **gh#1396.** On the fixed-step ODE integrator a NaN derivative in an explicit
  equation sets the compartment to 0 and the run completes. Run on the gh#1382
  fix branch, which changes neither division nor `ode.rs`.
- **gh#1388.** Appending a comment line to a forcing's data file changes the
  model part of a stored result's key and its run id; the trajectory is
  byte-identical. Decided: the path and byte hash leave the store digest.
- **gh#1394.** Two refusals of well-defined models: a `where` guard compared
  against a constant `let` (E284), and a date plus an exact day offset written
  as a ratio of calendar durations (E321).

Read, not run:

124. **`StatefulRng::poisson` with a NaN rate draws from Poisson(1e15).**
     `sim/src/rng.rs`: `lambda <= 0.0` is false for NaN and `NaN.min(1e15)` is
     `1e15`. Whether a NaN rate reaches the call from a real model is not
     established. Fix: refuse a non-finite rate.
125. **`--verbosity` does not override `RUST_LOG`.** `cli/src/main.rs` passes
     the flag to `default_filter_or`, which applies only when `RUST_LOG` is
     unset. The help text says the flag wins.
126. **A live process can be judged dead and its claim on a run cleared.**
     `store/src/owner.rs`: a process that cannot read its own start time records
     the current time, and `local_liveness` returns `Dead` whenever the reader
     obtains a different start time. Fix: record an unknown start as unknown.
127. **`--disable <event>` drops an event.** `cli/src/util.rs`
     (`apply_scenario_filter`), pinned by `intervention_event_defaults.rs`. The
     language specification §13.5 and the `InterventionKind::Event` doc say
     nothing disables an event. One of the two is wrong.
128. **Neither validator refuses an empty side of a `FlowRatio`,** though the
     `FlowRatio` doc says both do; only the compiler's E351 does
     (`ir/src/validate.rs`, `ocaml/lib/ir/validate.ml`).
129. **The Rust validator does not flag `projected` outside a likelihood.**
     `check_expr` emits nothing and `allow_projected` has no effect; the misuse
     surfaces at evaluation.
130. **A null `t_end` reads as NaN whether or not its anchor is present**
     (`ocaml/lib/ir/serde.ml`), so the reader can build a NaN horizon with no
     anchor.
131. **ODE-path effect errors report `t = 0`.** `effects.rs`
     `action_changes_f64` has no time parameter; its caller has one.
132. **Every E223 for a bad `date()` literal has no source location**
     (`expander.ml`, five sites).
133. **`write_depfile` can rename a truncated file into place.** `compiler.ml`:
     `close_out_noerr` swallows a flush error before the rename.
134. **`inspect`'s summary omits instant and duration parameters** from its
     per-kind counts (`kind_order` lacks them).

Suspected:

135. `check_obs_times_on_snapshot_grid` (`caltime_load.rs`) rounds `t / dt` from
     0, not from `t_start`, so a run starting off the `dt` grid is checked
     against a grid the integrator does not use.
136. `collect_param_refs` (`expander.ml`) ignores indexed parameters, so the
     prior-cycle check E236 may miss a cycle through `mu[a]`.
137. `expand_scenarios`' substitution does not recurse into conditionals,
     indexing or sums.
138. `trigger_windows` (`time_census.ml`) does not descend into conditionals or
     function arguments, so a nested `sum_observed(window = …)` is missed by the
     census and its coverage test.
139. `PopSum ["I"; "I"]` gets lineage weight 1 where autodiff counts each
     repeat; whether such a sum can reach a lineage rate is not known.
140. `scale_table_values` returns early at scale 1, so a symbolic table
     annotated with the model's own time unit skips the check that gives E217
     for any other unit.

### Category 2: a weakness that permits a future defect

Fallbacks the alpha policy forbids (all read):

141. The OCaml IR reader substitutes a default for a malformed member: a
     non-object gradient map reads as empty, `time_unit` defaults to `"days"`, a
     non-list `constants`, `bindings`, `scenarios`, `quantities` or `contrasts`
     reads as `[]`, a missing anchor `offset` as 0 (`ocaml/lib/ir/serde.ml`).
142. Rust: `Model::time_unit` has `#[serde(default)]`, and `presets` defaults to
     none when its key is missing.
143. `params_resolver.rs` `legacy_constant_entries` accepts a parameter file
     from before IR 0.41 that names a constant; a test pins it.
144. `store/src/record.rs` accepts a record marked failed with no failure field.
145. The `FileInputs` derive never emits `deny_unknown_fields`, though
     `inputs.rs` says an unknown key is a parse error. No production struct uses
     the derive yet.

One fact held in several places:

146. Seven evaluators each hold a copy of the expression operators (gh#1372).
     After the gh#1382 fix, three propagate NaN through `min`, `max`,
     comparisons, conditions and table indices; the evaluators for prior
     arguments, quantities, contrasts and the bind-time binomial trial count do
     not (gh#1389).
147. `lineage.ml` decides which constructs are linear in a parent in two
     functions that disagree (the cause of gh#1387). Binding-cycle detection
     exists in three places. `ocaml/lib/ir/validate.ml` and
     `rust/crates/ir/src/validate.rs` are hand-kept copies with no test that
     they agree.
148. `ObsAnchor` spells its names in three places (`serde` attributes, `as_str`,
     `from_str`); the test compares two of them.
149. `envelope_from_str` repeats the version check of
     `IrEnvelope::into_model_checked`. `effect_plan.rs` `build_grid` repeats
     `grid_key` without its cap. Row-major offset arithmetic has three copies in
     the expander.

Invariants held by a comment or a debug assertion:

150. `Schedule::new` and `with_obs` require sorted times and check with
     `debug_assert!`; PGAS calls `new` directly.
151. `EffectPlan.steps` is empty under `Exact` by convention only.
     `Schedule::next_stop` ignores the step policy.
152. Exceptions from validation, dimension checking, lints or autodiff are not
     guarded by `capture_e001`, so the compiler's "no function raises on a bad
     model" is unverified.
153. `camdlc` and `inspect` decide whether diagnostics were printed by matching
     the error string.
154. Wildcard arms: `Store::locate` reports a new `State` as running;
     `Coords::of`; `expr_refs_name`; the expression helpers of `time_census.ml`.
155. `expr_hash` in `inspect.ml` gives `ConstRef` and `ForcingBasis` the same
     tag.

States the types allow and the program never builds:

156. IR fields that never vary: `is_lineage_event`, `output_config.trajectory`
     and `observations`, `version`, `rng_seed`; options never `None`
     (`param_kind`, `model_structure`); strings standing for enumerations
     (`origin_kind`, `interpolated.method_`, `table.cell_kind`,
     `hpool_over = ""`); `ObsReducer::Mean` and `Max`, which no model can write;
     the unary operators `Exp` … `Tanh` in the syntax tree.
157. `NoValue::Undefined` reuses the runtime's `CollapseKind`, including
     `NonFiniteRate`, which the structural evaluator cannot raise. Two fixes
     that each compiled alone did not compile together for this reason.
158. `print_dry_run` takes 19 positional arguments, several of one type.

### Category 3: tests that cannot fail or assert less than they claim

All read. None is a defect today; each is a place where a regression would pass.

159. **Tests that never call camdl.** Four IF2 cooling tests
     (`sim/tests/if2.rs`) check a formula written in the test, and it is the
     exponent-2 schedule gh#363 found wrong. `scenario_application.rs` tests a
     copy of the scenario logic that differs from `apply_scenario_filter`. Five
     `pgas_resume.rs` tests exercise the standard library. `binary_guard.rs`
     tests a copy of the guard. Two `multi_stream_obs.rs` tests assert an
     identity they construct.
160. **Assertions on the wrong path.** `scenario_over_estimate.rs` and
     `generated_draws_varying_only_gh949.rs` assert that `results/` does not
     exist while the store is `camdl-store`, so "a refused run writes nothing"
     is untested there. `simulate_identity_parity.rs` checks stderr for text
     that exists nowhere.
161. **Catch-alls that accept any failure.** Three compiler tests
     (`test_trig_pi_reserved`, `test_trig_cos_rejects_dimensional_arg`,
     `test_l401_no_fire_on_unit_conversion`); `pgas_gate_obs_unsupported.rs`;
     `rk45_robustness.rs`; the gate baselines that `continue` on an error.
162. **Tautologies.** `quantities_surface.rs:280` compares a value with itself;
     `zero_is_universal_additive_identity` checks integer addition;
     `csmc_as_acceptance.rs` asserts a difference against its own definition;
     `polio_afp_es_multicadence.rs:140`.
163. **Tests that pass without running.** About 35 command-line test files
     return early when the compiler binary is missing;
     `golden_no_false_positives` skips on a missing golden;
     `lineage_oracle_tier5.rs` returns on a placeholder fixture; two gradient
     tests return when the golden lacks `rate_grad`.
164. **Names and bodies that disagree.** Tests named for E281 assert E283 and
     tests named for W104 check W105; two `cas_integration.rs` tests assert the
     opposite of their names; `test_gh492_…` has no self-referencing `let`.
165. **Tolerances.** `statistical_distribution.rs` uses ±5 against a standard
     error of about 0.34 and ±500 against about 72, where the testing guide asks
     for three standard errors; three of its tests are ignored and nothing runs
     ignored tests.
166. **Dead test support.** `cli/tests/input_class_runner/mod.rs` is included by
     no test. All five `ALLOWED` entries of `no_fitting_stage_vocabulary.rs`
     name identifiers that no longer exist. `environment_is_read_in_one_module`
     omits the `store` crate, which reads the environment.

### Messages and help text

167. Issue numbers or stage names in user-facing text: the E600 gradient
     messages (gh#314, gh#215), several `failwith` strings (gh#272),
     `compiled_model.rs` (gh#121, gh#122, gh#275), `pgas.rs` ("Gate 3b"),
     `fit/contrasts.rs` and `fit/joint.rs` (gh#325–327), `fit/methods.rs`
     (gh#732, gh#191), `profile_config.rs` (gh#1354), `obs_emit.rs` (gh#829),
     the `--no-licm` help (gh#272), three hints in the expander (gh#423).
     Several are asserted by tests, so message and test change together.
168. Wrong or incomplete help: `camdlc` usage omits `-o`, `--pretty` and
     `--emit-deps`; `store clean` omits that it closes a dead invocation's
     record; `inspect.ml` documents `camdlc check --json-errors`, which `check`
     does not accept; an IR version-mismatch error and an OCaml reader error
     tell an end user to run `make` targets.
169. Diagnostics with no location although one is in scope: E278, E260, E273,
     E202, E218 and the hierarchical-cycle report, whose choice of cycle depends
     on hash-table order.

## Entries independently verified

Seven entries were checked by the session lead on 2026-11-28, three by running a
reproduction and four by reading the code. The reproductions were an uncommitted
test file in `rust/crates/sim/tests/`; each is described closely enough to
rewrite. Each entry is placed in one of three categories, which the later
proposals keep apart.

**Category 1: a correctness defect that exists today.**

- **Entry 7, reproduced.** A forcing value written as a division by zero becomes
  0 with no error. Source `values = [1.0 / 0.0, 0.3]` in a `piecewise` forcing
  compiles (with the installed `camdlc`) to a `bin_op` `div` node in the IR.
  Loading the golden `flu_data_forcing.ir.json` with its first knot value
  replaced by that node, `CompiledModel::new` succeeds and the compiled
  forcing's first value is `0.0`. A transmission rate multiplied by that forcing
  is silently zero. The rate evaluator refuses the same expression with
  `NumericalCollapse`.
- **Entry 24, reproduced.** Under `allow_degenerate_rates`, the default
  evaluator sets a rate that divides by zero to 0 and counts nothing. Running
  the fixture `fold_empty_patch_coupled_unfolded` (chain-binomial, `dt = 1`,
  seed 1) with the flag set: the default path adds 0 to
  `eval_stats::DIV_BY_ZERO`; the same run with `eval_unresolved` adds 90. The
  end-of-command summary that reports coerced operations
  (`EvalStatsReportGuard`) therefore prints nothing on the default path, and a
  user who set the flag is not told that rates were zeroed. `flat_eval`'s own
  doc says it omits the increments.
- **Entry 41, reproduced.** `mcmc_ess` does not compute the estimator its doc
  cites, and differs for a negatively autocorrelated chain. On a first-order
  autoregressive chain of 20,000 draws with coefficient `a`:

  | `a`  | theory `n(1−a)/(1+a)` | Geyer pairs `ρ₂ₘ+ρ₂ₘ₊₁` | `mcmc_ess` |
  | ---- | --------------------- | ----------------------- | ---------- |
  | +0.7 | 3,529                 | 3,798                   | 3,796      |
  | 0.0  | 20,000                | 20,197                  | 20,000     |
  | −0.3 | 37,143                | 38,835                  | 20,000     |
  | −0.7 | 113,333               | 140,720                 | 20,000     |

  The code's first pair is `ρ₁+ρ₂`, which is negative for such a chain, so the
  sum stops at once and the result is `n`. The error is conservative: it
  under-reports, and agrees with the cited estimator for positively
  autocorrelated chains. The value is a per-chain figure in the fit summary; the
  headline effective sample size comes from `score::convergence`.

**Category 2: a weakness that permits a future defect.**

- **Entry 14, read.** No defect today. The eleven expression variants the
  wildcard arm of `collect_int_comp_deps` covers hold no sub-expression and read
  no compartment (`ir/src/expr.rs`). A new variant that did would be left out of
  Gillespie's recomputation set without a compile error.
- **Entry 23, read in part.** The string-keyed evaluator runs only under
  `CAMDL_EVAL_UNRESOLVED`, a debugging switch. Its compartment sum folds integer
  and real compartments in declaration order (`propensity.rs:127`); the resolved
  evaluator holds them as separate index lists. A difference would be in the
  last bits of a sum over both kinds. The entry-24 run is an executed case where
  the two paths differ in a side effect. Not reproduced as a numerical
  difference.
- **Entry 47, read.** `best_start_loglik` runs only after every chain's final
  estimate scored −∞, to word a diagnostic, and its doc says it returns −∞ when
  the filter fails. A model or configuration error there is reported as a start
  the data rule out. No stored result depends on it.

**Not a defect.**

- **Entry 48, read.** The standalone filter stores a failure with a failure
  count and the message (`loglik.n_failed`, `loglik.failure`) and the process
  exits with status 3 (`FILTER_FAILED`). The failure is unmistakable in the
  stored result and in the exit status. What remains is that a
  `SimulatorInvariant` error, which reports a camdl bug, is given the same
  status as an ordinary filter failure.

**Category 3: dead code, each removable on its own.**

- The `SimError` variants `AbsorbingState`, `WrongArgCount` and `UnknownOp` are
  removed, in two commits. `DivisionByZero` remains: its one use is a test list
  in `inference/pgas.rs`, a high-risk file.
- **Entry 40, read.** `DensityProcess` can be deleted alone. Nothing calls
  `log_transition_density` or the trait's `compiled_model` through it, and no
  function is generic over it. The deletion touches `inference/traits.rs`,
  `inference/chain_binomial_process.rs` and `inference/mod.rs`, none of them
  high-risk. `docs/dev/reviews/2026-11-09-whole-repository-audit.md`, item 57,
  lists it as unused.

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

6. **Unused (read): three more `SimError` variants are never raised.**
   `WrongArgCount` and `UnknownOp` appear nowhere in `rust/crates` outside
   `error.rs`. `DivisionByZero` appears only in a test list and a comment in
   `inference/pgas.rs`; a division by zero in a rate is reported as
   `NumericalCollapse { kind: DivByZero }`. `is_structural` classifies all
   three. Fix: delete them. (`AbsorbingState`, found the same way, was removed
   in its own commit.)

Entries 7 onward were found by a subagent reading the named file. "Read" means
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

The rate evaluators (`propensity.rs`, `resolved_expr.rs`, `flat_eval.rs`) and
`rng.rs`:

23. **Mismatch: three evaluators hold the same operator rules, and one pair is
    untested.** `eval_expr` (string-keyed), `eval_resolved` and `flat_eval` each
    implement the binary and unary operators. A byte-identity test compares the
    flat and resolved evaluators. Nothing compares `eval_expr` with
    `eval_resolved`, and the subagent found three differences: a sum over
    compartments starts at `+0.0` in one and `-0.0` in the other; a sum over
    integer and real compartments is folded once in one and in two parts in the
    other; `Projected` and `ObsColumnRef` are an error in one and `0.0` in the
    other. A comment in `propensity.rs` says the unresolved path "returns the
    same value as the default path"; it was left as it is. Fix: a differential
    test, or one shared operator kernel.

24. **Mismatch: the default evaluator does not count degenerate operations.**
    `eval_expr` and `eval_resolved` increment the `eval_stats` counters for a
    division by zero, a non-finite power and a non-finite unary result.
    `flat_eval`, the default path, does not. `refuse_propensity` then reports
    every non-finite rate as `CollapseKind::DivByZero`, with a comment that the
    counter holds the specific kind. On the default path nothing records it.
    Fix: carry the kind out of the evaluator.

25. **Wildcard arm:** `references_state` in `resolved_expr.rs` ends in
    `_ => false`; its sibling `first_real_state_read` matches every variant.

26. **State held in a thread-local:** an out-of-range table lookup is recorded
    in `LAST_TABLE_OOB` because `eval_resolved` returns `f64`. Paths that never
    read the record (observation likelihood, gradients) leave it set. It is
    cleared before each rate evaluation, which is what makes that harmless.

27. **Non-determinism in an error:** `NonFiniteParameter` names the first
    non-finite parameter found by iterating a `HashMap`, so with several the one
    named varies between processes. Fix: iterate in index order.

28. **Undecided: a discontinuity in the overdispersion guard (suspected).**
    `gamma_multiplier` and `neg_binomial` return no noise when
    `shape = dt/σ² < 1e-6`. Just above that threshold the multiplier is near
    zero with rare large values; at the threshold it is exactly 1. The comment
    calls the limit "smooth" and "physically correct" and was left alone.

29. **Undecided: the large-`n` fence of the BTRS binomial sampler covers one of
    three exactness conditions (suspected).** A test comment reports that the
    sampler's probabilities stop being proportional to the binomial's from about
    `n = 4.6e8`, while `BTRS_MAX_N = 1e12` is derived from the domination
    condition alone. Open as gh#802.

30. **Message:** a `debug_assert!` in `eval_deriv_entry` names work phases
    ("coeff_guard/P4 for rate, P5 for obs/σ²").

The ODE and Gillespie backends and the gradient preflight:

31. **Message (verified by subagent): a refusal with runs of embedded spaces.**
    The grouped-count-transfer message in `gradient_capability.rs` is one source
    line broken without `\` continuations, so the printed text contains about 29
    spaces at each of four places.

32. **Message:** about a dozen refusal strings in `gradient_capability.rs` and
    `ode.rs` carry "(gh#275 §1c)", "§1d", "§1g", "§1h" or "ir/VERSION 0.45".

33. **Unreachable branch:** the real-compartment initial-condition branch in
    `gradient_capability.rs` cannot run, because any real compartment is refused
    earlier in the same preflight.

34. **Duplicated refusals:** `integrate_obs_sensitivity` repeats the rk45 and
    runtime-`dt` refusals of `preflight_gradient_ode` with near-identical text,
    and the coarse-burn-in refusal of `events {}` is copied from `run_ode`
    without its `balance {}` half.

35. **Undecided: the ODE backend's `balance {}` refusal (suspected).** Its
    message says balance "is applied every substep", which describes
    chain-binomial; the ODE backend has no balance code and the capability check
    refuses such a model first.

36. **Illegal state: `OptStatus`.** `MaxTimeReached` cannot occur because no
    time limit is ever set, and `Converged(SuccessState)` can hold two success
    states that are mapped away before it is built.

37. **Wildcard arms:** two of the four hand-written expression walks in
    `gradient_capability.rs` end in `_ => false`.

38. **Undecided: two policies for a negative excursion.** The adaptive
    integrator sets a negative compartment to zero after an accepted step; the
    fixed-step integrator refuses the step because setting it to zero adds
    people. The comment names the difference. The argument for refusing applies
    to both.

39. **Duplicated code:** Gillespie's two effect-and-record closures are verbatim
    copies.

The inference support modules:

40. **A trait nothing requires: `DensityProcess`.** One type implements it and
    no function is generic over it; `run_pgas` takes `&CompiledModel`. Three doc
    comments say PGAS requires it at compile time and were left alone. Fix:
    delete the trait or make PGAS generic over it.

41. **Mismatch: `mcmc_ess` pairs autocorrelations differently from its doc.**
    The doc calls it "the canonical variant used by Stan" with pairs
    `ρ_{2j} + ρ_{2j+1}`. The code pairs `(ρ₁+ρ₂), (ρ₃+ρ₄), …`. The value feeds
    the per-chain effective sample size. Fix: decide the pairing and test it
    against the `posterior` R package.

42. **Wildcard arm:** `DiagnosticKind::severity` ends in a wildcard, so a new
    diagnostic is a warning by default; `merge_key` matches every variant.

43. **Message:** the `ConvergenceIncomplete` text hard-codes "Â > 1.1" and the
    variant does not carry the threshold the gate used. The `ChainFrozen` hint
    carries "gh#1032" and run measurements, as does `PathRenewalCoalesced`.

44. **Unused:** `LOG_PROB_FLOOR` has no users; `let _ = delta2_i;` in `pmmh.rs`
    computes a value nothing reads; `ParticleState::clamp_nonneg` is suspected
    unused.

45. **Compatibility shims, which the alpha policy forbids:** `#[serde(default)]`
    on `AdaptiveProposal.log_scale`; optional `band_lo`, `band_hi` and
    `chain_id` on `AcceptanceRateUnhealthy` with a stored-message rendering
    path; the recompute in `restore_z_values` for a state with no names.

46. **Undecided (read; filed as gh#1365): IF2 ends the fit on one particle's
    recoverable error.** The bootstrap filter and the PGAS initialization pass
    kill one particle on a recoverable error. IF2's inner loop propagates it
    (`if2.rs`, `process.step(..)?` and `for r in errors { r?; }`), and the
    driver's catch-all arm abandons the method (`fit/runner.rs`, the match on a
    chain's IF2 result). The comment on that arm says every such error is
    structural, which is false. Which policy IF2 should have is the maintainer's
    decision.

`cli/src/fit` and `cli/src/pfilter.rs`, read while tracing error handling:

47. **(read) An error of any class becomes −∞ at one site.** `runner.rs`, in the
    evaluation of the starting log-likelihood, ends
    `run_quick_pfilter(..).unwrap_or(f64::NEG_INFINITY)`. `run_quick_pfilter`
    returns `Err` only for an error `is_structural` classes as "stop", so this
    is the one caller that discards exactly the errors the classification exists
    to surface.

48. **(read) The standalone filter stores every error but one as a result.**
    `pfilter.rs` has its own classifier, `refuses_the_run`, which is true only
    for `PFIterationBudget`. Any other error, `SimulatorInvariant` included, is
    stored as a failed result or a `−∞` replicate.

49. **(read) `PFDegenerate.elapsed_s` is excluded by hand at four sites.** Entry
    4, confirmed: `fit/pmmh.rs` (twice), `fit/runner.rs` and `pfilter.rs` each
    rebuild the error's text without the field, each with a comment that stored
    bytes must not depend on execution. The `Display` text includes it.

The remaining simulator modules (lineage, samplers, support):

50. **Invariant held by convention: `ExactInferenceTimeline` has public
    fields.** `intervention.rs`. Its `build` function runs the refusals that
    make a timeline valid for inference, and a struct literal bypasses them.
    Fix: private fields and accessors.

51. **Wildcard arm in a reader:** `lineage/tree.rs`, `read_parquet` maps an
    unknown `parent_kind` to `ParentRef::None`; `read_tsv` returns an error for
    the same input.

52. **Duplicated logic:** `reactive.rs` (`schedule_emit_times`) and
    `cli/src/main.rs` each turn an observation schedule into emit times, with
    different rules at the end of the run.

53. **Name:** `LineageRng::from_sim_seed` is called with the replay's identity
    seed, not the simulation seed.

54. **Unused:** `DemeMap::stratum_members` has no caller outside its tests;
    `IntState::clamp_nonneg` and `impl LineListWriter for Box<dyn …>` are
    suspected unused; `let _d = current_z.len();` in `nuts.rs`.

55. **Message:** the PGAS refusal of hierarchical priors carries "(Gate 3b)";
    `NonIntegerNormalObservation` tells the user to "file a request for a
    ContinuousNormal variant".

56. **Undecided (suspected): lineage replay does not record effects.** A comment
    says replay's identity pools always equal the compartment counts. Events and
    interventions that change a tracked compartment are not seen by the
    recorder, so the two could differ. Not traced.

The fit summary, diagnostics and report (`cli/src/fit`):

57. **Unnecessary generality (read): a fit view always holds one run.**
    `FitView.methods` is a `Vec`, and `FitView::read`, its only constructor
    outside a test, builds it with one element. `FitMethodView::completed()`
    returns `true` unconditionally. The code written for several runs or for a
    run that did not complete therefore never executes: the loop in
    `fit_table.rs` over `methods` (which would, with two elements, emit the
    first run's row twice, since `build_row_of` always takes the first), and in
    `fit_summary.rs` the `Running`, `Failed`, `Damaged` and `Interrupted` arms,
    `not_completed_section`, the several-runs arm of `the_one_run`, and
    `leaf_index`. Fix: `FitView` holds one `FitMethodView`, and that machinery
    is deleted.

58. **Undecided: PGAS with NUTS refuses a model whose initial condition depends
    on an estimated coefficient.** `coeff_guard.rs` and its error say camdl
    emits no gradient for initial-condition expressions. The model carries one
    (`ir::Model::ic_grad`), which the ODE gradient uses. Whether the PGAS
    gradient could use it decides whether the guard is too strict or only its
    wording is wrong. Needs `pgas_grad.rs` read.

59. **(read) A non-finite renewal value would turn off the low-renewal warning;
    it arises only for a sweep with no substeps.** `cli/src/fit/pgas.rs`: the
    `LowTrajectoryRenewal` check averages `trajectory_renewal` without the
    finiteness filter `PathRenewalAccum` applies, so one non-finite sweep makes
    the mean NaN and the `< 0.10` comparison false. The value is
    `1 − n_from_ref / n_substeps` (`sim/src/inference/pgas.rs`), which is
    non-finite only when `n_substeps` is 0. A weakness, not a defect in a real
    fit.

60. **Stringly-typed prior source:** `runner.rs` `resolve_prior` returns a label
    as `&'static str`; `PriorSource::from_runner_source` maps it back with a
    wildcard arm, and `fit/pgas.rs` compares the text `"flat (default)"`.

61. **Parse errors read as "not written":** `CrossChainReading::read` and
    `FilterEss::read` discard a parse error with `.ok()`.

62. **`--since` and fractional-second timestamps:** `fit_table.rs` has its own
    timestamp parser that requires exactly 20 bytes and duplicates
    `table_row::parse_iso8601_to_unix`, which accepts fractional seconds. A
    timestamp it cannot parse passes the filter. Whether the store writes
    fractional seconds was not verified.

63. **Compatibility shims, which the alpha policy forbids:** `LEGACY_KEYS` and
    `load_for_inspection` in `state.rs`; `#[serde(default)]` on many fields of
    `FitState` and `method_result.rs`; a missing `n_good_chains` read as "no
    chains lost"; a missing `backend` read as chain-binomial (`fit_view.rs`);
    `scout` and `refine` accepted as method names in `gating.rs`; a fallback to
    `resolved_dt` in `fitted_model.rs`.

64. **Types that permit states never built:** two `Option`s never both set
    (`execution.rs`); a `bool` with `Option`s set only when it is true
    (`ChainLoglikSeries`); "`Some` iff `Mixed`" held by a comment
    (`LatentCell::conv`); `FitState::method` a `String`; one field holding two
    different statistics by method (`tail_chain_agreement`); `TableRow.stale`
    never set.

65. **Messages:** issue numbers or phase names in user-facing text in
    `latent_convergence.rs`, `filter_ess.rs`, `path_renewal.rs`, `contrasts.rs`,
    `coeff_guard.rs`, `joint.rs` and the report renderers; one message broken
    without a line continuation, so it prints a run of spaces
    (`latent_convergence.rs`); the unknown-method message omits `pfilter`.

66. **Stale references in files outside this pass:** `Model::hash_into`, which
    does not exist, is cited in `ir/src/time_func.rs`, `ir/src/contrast.rs` and
    `ir/src/quantity.rs`.

The fit runner, configuration and method drivers (`cli/src/fit`). All
subagent-verified unless marked; none run.

67. **Code and specification disagree in eight places on the fit configuration
    file.** `fit/config_v2.rs` against `docs/camdl-run-spec.md` §6; neither was
    edited. §6.2 says `[data]` and `[synthetic]` are mutually exclusive and the
    code accepts both; §6.2 omits `[simulate]`, the `[config]` key
    `allow_forcing_extrapolation` (while saying any other key is refused) and
    `[data] tables`; §6.1's list of anchored paths omits `[data.tables]`; §6.5
    omits `dt_check` for `mh` and the `nl-*` methods, never lists `prior_only`,
    and lists `binomial` only under `pgas` where the code accepts it for four
    methods. Each is a decision about which side is right.

68. **An optimizer scores a model or configuration error as −∞.**
    `fit/nlopt_method.rs`: the derivative-free objective ends
    `compute_ode_loglik(..).unwrap_or(f64::NEG_INFINITY)`, so an error the
    classification says must stop the run is treated as a bad parameter value.
    The gradient path latches any error and reports the chain failed.

69. **Mislabelled aborts at a chain's start.** `fit/pmmh.rs` and `fit/runner.rs`
    (`preflight_spread_starts`, in gh#1364) abort on any error other than
    `PFDegenerate` and call it "structural" without asking `is_structural`.

70. **A point start rule can give chains different starting values.**
    `fit/chain_starts.rs`, `apply_point_to_all_chains`: for a parameter missing
    from a `from_mle` or `from_params` source, each chain draws its own value
    within bounds, from a seed derived from a constant and not from the fit's
    seed. `ChainStarts::Point` is documented as every chain at one vector, and R̂
    is withheld on that basis. The standalone filter refuses the same case.

71. **Reproducibility across toolchains (suspected).** `fit/init.rs`,
    `draw_start_in_bounds` hashes with
    `std::collections::hash_map::DefaultHasher`, whose algorithm the standard
    library does not fix across releases, so a seed gives the same start only
    within one Rust toolchain.

72. **Order-dependent winner:** `fit/nlopt_method.rs` picks the best chain with
    `partial_cmp(..).unwrap_or(Equal)`, so whether a chain with a NaN
    log-likelihood wins depends on chain order.

73. **A chain silently left out of the draws file:** `fit/pmmh.rs` writes
    `draws.tsv` with `if let Ok(content) = read_to_string(trace)`.

74. **A failed evaluation looks like a run with no observations:**
    `FilterStats::failed()` and `from_pfilter_result(&[], ..)` give the same
    values.

75. **Dead and two-step configuration in the runner:** `random_starts` is
    `false` at every caller of `FitRunConfig::build`, so its branch and the ±10%
    jitter are dead; `loglik_eval` and `gate` are left at their defaults by
    `build` and set afterwards by one caller only.

76. **Two functions named `kind_support` disagree:** `params_resolver.rs` gives
    `[0, 1]` for a probability only; `runner.rs` also gives `[0, ∞)` for rate,
    positive, count and duration.

77. **Stale doc in a high-risk file:** `sim/src/inference/if2.rs` documents
    `IF2Result.mle` as the parameter means of the best-log-likelihood iteration;
    the code stores the final iteration's means.

78. **Names:** `config_v2.rs` and `EstimateSpecV2` have no first version left;
    `write_clean_eval_tsv` writes `chain_evaluations.tsv`;
    `pgas_identity_payload_omits_n_trajectories` asserts the count is included.

79. **Wildcard arms over the fit method:** `gates_on_one_chain`,
    `refuse_inert_cli_overrides`, the step-table arm of `validate_method_keys`
    (`config_v2.rs`); `rejection_reason` (`methods.rs`).

80. **Messages:** issue numbers, phase names or history in user-facing text in
    `config_v2.rs` (`validate_method_keys`, `validate_burnin_dt`), `methods.rs`
    (`validate_ic_free`, `capability_hint`, `rejection_reason`, a
    `status_note`), `dt_check.rs`, `runner.rs` (`check_holdout_files`, the
    all-chains error) and the `chain_starts.tsv` header; tests assert several of
    them. Two messages overclaim: "an MH chain started there cannot move" and
    "so no chain could move".

81. **Compatibility shims:** `set_aside_legacy_step_keys` strips old keys from
    stored configs; `PfNoiseCheck::ll_mean` has a serde default for old state
    files; `starts.rs` corrects removed spellings.

82. **Duplicated logic:** the three `from_scenario` refusals appear twice in
    `config_v2.rs`, as does the duplicate-seed check; resume-state loading and
    the start-retry loop are near-identical in `pmmh.rs` and `pgas.rs`.

The filters (`sim/src/inference/if2.rs`, `particle_filter.rs`, `types.rs`).
`particle_filter.rs` was read and not edited, because the prediction branches
change it.

83. **(mechanism read; consequence not run) A swarm that the first observation
    gives no weight is resampled uniformly and the filter continues.** When no
    particle has a finite weight, `normalize_log_weights` (`types.rs`) returns
    uniform weights, `log_weights_all_equal` returns false, and the resample
    runs. At an observation that counts toward the log-likelihood this is
    harmless: the increment is −∞ and so is the total. Under IC-free inference
    the first observation is not counted (`skip_first_obs_from_loglik`), and the
    collapse record is also skipped for it (`counted` in `particle_filter.rs`).
    The filter then carries on from a swarm the first observation ruled out,
    particles marked dead included (the mask is cleared after the resample), and
    can return a finite log-likelihood for the later observations. The
    degeneracy check does not catch it: an ESS collapse needs three consecutive
    windows. IF2 has the same path and also leaves non-finite increments out of
    its total. Needs a reproduction: an IC-free fit in which no particle is
    compatible with the first observation. Likely category 1.

84. **(suspected) A `+∞` or NaN log-weight gives a uniform resample.**
    `normalize_log_weights` returns uniform weights when the largest log-weight
    is not finite, so a `+∞` log-weight, which would be a density bug, is not
    reported. Fix: treat it as a `SimulatorInvariant` error.

85. **(read) IF2 ends the run on an error from the initial-state draw or the
    effects at the start time, as well as from a step.** `if2.rs`: the
    per-particle `initial_state_draw` and `apply_origin` calls propagate with
    `?`. The bootstrap filter classifies an `apply_origin` error through the
    death mask and propagates an `initial_state_draw` error unclassified. Part
    of gh#1365.

86. **Invariant held in another crate:** `run_if2` ends in
    `.expect("n_iterations ≥ 1 enforced at FitConfigV2::validate")`. It is
    public, `profile` also calls it, and the check lives only in the `cli`
    fit-configuration validation.

87. **Compatibility re-export:** `if2.rs` re-exports `Transform`,
    `EstimatedParam` and others from `types.rs` so `cli` can import them through
    `inference::if2`.

88. **Stale comments in `particle_filter.rs`, to correct when the file is
    free:** the compute-budget comment names a wall-clock check "below" that
    does not exist; the death-mask comment lists a `NegativeCount` cause,
    `BinomialOvershoot`, that does not exist; the substep-time comment says time
    is accumulated, and it is computed from the window start; the post-resample
    comment says a surviving particle had finite weight, which entry 83
    contradicts.

The chain-binomial step, the PGAS gradient and the observation densities
(high-risk files):

89. **(read; filed as gh#1368; not run) The NUTS energy and the value function
    disagree in the rejected region.** `pgas_grad::log_transition_density_grad`
    skips any transition with `rate <= RATE_EPSILON`, whatever its recorded
    flow, where `pgas::compute_source_group_probs` returns −∞ for a zero rate
    with positive flow. The value function also returns −∞ when the state
    consumes a different number of gamma multipliers than the record holds, and
    the gradient function has no such check. NUTS takes its energy from the
    gradient function, so it can accept a θ at which the fixed trajectory has
    zero probability. Reachable only where θ can drive a rate to zero or across
    `RATE_EPSILON`. Likely category 1.

90. **(subagent-verified) A group with total rate at or below `RATE_EPSILON` is
    scored differently from how it is simulated.** `step_one` skips the group on
    `total_rate <= 0.0` and marks its members handled; both PGAS density
    functions skip on `total_rate <= RATE_EPSILON` without marking them, so each
    member is then scored by the source-less Poisson loop.

91. **(subagent-verified) A NaN overdispersion is an error in simulation and a
    dropped term in the density.** `step_one` refuses a non-finite σ²; the
    density sites evaluate σ² with a bare `eval_resolved`, and a NaN fails the
    `> OVERDISP_SIGMA_SQ_FLOOR` test, so the gamma term is silently omitted.

92. **(read) A NaN or infinite Normal `sd` gives a NaN gradient beside a −∞
    value.** `obs_model.rs`, both gradient arms: `let d_sd = d_var * 2.0 * s`.
    For an invalid `sd` the helper returns a zero `d_var`, and `0 · 2 · NaN` and
    `0 · 2 · ∞` are NaN. The `normal_variance` doc says both gradient arms get
    the zero gradient. The existing test checks −3, −0 and 0 only. Fix: return
    the zero contribution when `sd` is not finite and positive.

93. **(subagent-verified) A negative observed count is read as zero.**
    `y.round().max(0.0)` in the count densities and the Binomial and
    BetaBinomial arms scores a negative datum as an observed 0 when the mean is
    positive, and as −∞ when the mean is not. Fix: one rule, or refuse at data
    load.

94. **(subagent-verified) Samplers and the mean do not follow the value
    function's domain rules.** The Binomial and BetaBinomial samplers round a
    negative `n` to 0 and draw 0 uncounted where the value scores −∞;
    `eval_obs_mean_resolved` clamps a zero-inflation probability into `[0, 1]`
    and returns `n·p` unchecked; the Binomial initial-state law reads a NaN or
    negative `n` as zero trials (`compiled_model.rs`).

95. **A test pins a function production does not call:**
    `test_log_gamma_density_matches_scipy` checks `numerics::log_gamma_density`;
    PGAS uses `gamma_multiplier_log_density`, which floors `ln(g)`.

96. **Uncited claims about other software, to verify or remove:**
    `DEFAULT_TOL = 1e-18` "matches pomp's `tol` parameter" (the subagent recalls
    a different pomp default); "He et al. 2010" without a full reference; the
    pscl and statsmodels gradient citations without versions; the chain-binomial
    comparison with pomp's `reulermultinom` ("matches exactly"); the Marsaglia
    and Tsang citation a subagent added in `cli/src/fit/chain_starts.rs`.

97. **(read by subagent) `coeff_guard.rs` gives a false reason for a correct
    refusal** (resolves entry 58). PGAS with NUTS refuses an estimated
    coefficient in a deterministic initial condition, saying there is no
    `ic_grad`. `ir::Model::ic_grad` exists and seeds the ODE's forward
    sensitivity. The PGAS update holds the trajectory, initial counts included,
    fixed, and a deterministic initial value contributes no density term, so
    there is nothing for that gradient to enter. The refusal stands; its message
    and comments need the real reason.

`sim/src/inference/pgas.rs`:

98. **(read; added to gh#1365) One free particle's recoverable error ends a PGAS
    fit.** The conditional filter `csmc_as` propagates any free particle's
    `step_one` error (`for r in prop_results { r?; }`) and has no death mask;
    `fill_ancestor_log_weights`, `splice_log_ratio` and `reference_baseline` do
    the same at candidate or shifted states. The driver's generic arm then fails
    the fit. The unconditional initialization pass uses the death mask. Any
    change must leave the particle Gibbs kernel invariant.

99. **(subagent-verified) A source-less overdispersed transition is drawn
    negative binomial and scored Poisson.** `step_one` draws it with
    `rng.neg_binomial` and records its multiplier only in `noise_drawn`; the
    value and gradient densities score it as Poisson, with a comment calling it
    an approximation. The conditional filter's proposal and the complete-data
    target then use different kernels for that transition. Whether validation
    makes such a model unreachable under PGAS was not checked.

100. **A discarded error held safe by call order:**
     `fold_gamma_multiplier_log_density_substep` does
     `let _ = eval_propensities(..)`, so a failure leaves zeroed rates. Every
     caller has already evaluated the same state. It also re-evaluates every
     propensity once per source group.

101. **Smaller:** `complete_data_loglik` takes an `_observations` parameter it
     never reads; the hierarchical-prior refusal message carries "(Gate 3b)";
     `start_at_zero_density` and `init_source` are two `Option`s that are `None`
     together, with an `unwrap_or` documented as unreachable; `restore_z_values`
     falls back silently on an empty or mismatched name list.

The scoring, io, numerics and tooling crates:

102. **Unused:** `numerics::gammp`, `gammp_inv` and `gamma_pdf_unit` have no
     caller outside their tests (also in the 9 November audit);
     `score::trace::log_score_plug_in` has no production caller;
     `io::Granularity::Observation` is never constructed; `io::read_trajectory`
     has no caller outside tests, which makes two comparison tests compare a
     function with itself; `external-harness` `CamdlSpec.output` is never read.

103. **Uncited or doubtful claims about other software:** `newey_west_lag` calls
     `floor(4·(T/100)^(2/9))` "the default of R's `sandwich`" (the subagent
     recalls that rule as a pre-estimation lag inside a data-dependent default;
     the oracle fixture pins the lag to this rule, so the code agrees with its
     oracle); `logmeanexp_with_se` "matches pomp's `pfilter` output" (the
     subagent recalls pomp using a jackknife); `external-harness/src/compare.rs`
     still credits the quantile function to Beasley, Springer and Moro. The
     `normal_quantile` doc now credits Acklam (2003), from the coefficients and
     the break point 0.02425; that attribution was made from the subagent's and
     the lead's knowledge of the published coefficients and should be checked
     against the source.

104. **Compatibility shims in stored traces and summaries:**
     `score/src/trace.rs` reads schemas 1 to 6 through many `#[serde(default)]`
     fields; `convergence.rs` and `preflight.rs` likewise. One decision is
     needed on whether results stored under older schemas are still read.

105. **Types:** `StreamScore.interval` defaults to an all-zero interval, so a
     trace without intervals reads as a zero-width band; `Stat::Value(f64)` can
     be built with a non-finite value; `preflight` findings and `diff` name
     kinds are strings standing in for enums.

106. **Messages:** `trace.rs` "See LFO (#295)"; `io` `no_saved_path` carries
     "gh#727"; three `external-harness` messages carry "proposal #5" or "v1".

The fit-configuration specification (resolves entry 67):

107. **(verified by a subagent with the built binary) All eight disagreements
     are the specification out of date; the code is intended.** Each was run
     against a small configuration and traced to the commit, test or proposal
     that introduced it. Filed as gh#1369, with the specification corrected in
     pull request 1370 (documentation only). The one with a consequence for a
     user: a file with both `[data]` and `[synthetic]` runs a real-data fit,
     where the old text said the two are mutually exclusive.

108. **(verified by a subagent with the built binary) `[method.dt_check]` keys
     that the ODE methods ignore still change the run id.** Under `mh` and the
     `nl-*` methods the step check is one deterministic evaluation per step size
     and ignores `n_particles`, `n_replicates` and `combine`; a configuration
     that sets one gets a different run id and recomputes. `docs/fit-toml.md`
     says a `[method]` key with nothing to do is refused. Filed as gh#1373.

The rest of `cli/src` (engine, identity, parameter resolution, comparison,
profiles). Subagent-verified unless marked.

109. **(read; filed as gh#1375) The identity of a simulate cell does not
     destructure `ResolvedCell`.** Its doc says both consumers destructure it
     exhaustively, so a new field cannot compile until it is used. Only the run
     side does; `sim_command::plan_cell` reads fields one at a time. A new field
     could change the output without changing the run id. No field is missed
     today.

110. **Identity comments that disagree with the code, left as they are:**
     `sim_config.rs` lists `table_files` as a field of the resolved cell, which
     it is not; `external_inputs.rs` says a bound file's bytes are held "where
     each command holds its inputs", and simulate and pfilter key them through
     the stored compiled model; `emit_every.rs` omits two places where
     `--emit-every` is keyed.

111. **(suspected) Identity hashes without a finiteness gate or key sorting:**
     `cas_sink::obs_subtree_hash` hashes `serde_json::to_string(observations)`
     with neither `canonical_json::ensure_finite` nor `canonical`;
     `chain_starts.rs` `start_values_part` and a site in `camdl_store.rs` call
     `canonical` without the gate. A NaN and an infinite value would both
     serialize as `null` and collide. Settled by a test: two observation models
     that differ only in a NaN against an infinite parameter must give two keys.

112. **Code and run specification §1.3 disagree on parameter resolution.** The
     resolver has a tier for `--starts from_params` and `from_mle` that §1.3
     does not list, and warns when a `from_mle` value is replaced, where §1.3
     says a warning is only for a params file with provenance. §1.3 also calls
     `resolve_parameters` the only writer of a parameter's value outside the IR
     layer; eight other non-test sites write it (found by search, call sites not
     read).

113. **Code and language specification §13.5 disagree on disabling an event.**
     §13.5 says a scenario's `enable` or `disable` naming an event is error
     E267. `util::apply_scenario_filter` accepts `disable = [event]`, and
     `disable = ["*"]` removes events; its doc calls that the only way an event
     can be silenced. Needs a decision on which is intended.

114. **`profile` scores every error as −∞.** `profile.rs`, `eval_job`: the
     re-evaluation of an IF2 cell ends
     `bootstrap_filter(..).unwrap_or(f64::NEG_INFINITY)`, and the IF2 run is
     matched with `Err(_) =>`. A model or configuration error, a
     simulator-invariant violation and the compute budget all become a completed
     point at −∞, with a warning that suggests more particles. The same shape as
     entries 47 and 68.

115. **`compare` documents an iid standard error and computes a
     heteroskedasticity- and autocorrelation-consistent one.** The `se_caveat`
     doc says `se(Δ) = √(T·Var_t(Δ_t))`; `paired_delta` computes a Newey–West
     standard error with the Harvey–Leybourne–Newbold correction
     (`score/src/evidence.rs`). Three test comments repeat the iid arithmetic.
     Also, the Jeffreys-scale note says "these are in-sample likelihood ratios"
     and is printed for held-out and posterior comparisons too.

116. **A fallback that runs a different model silently:** `engine.rs`,
     `src.states.get(row)` turns an out-of-range initial-state row into a cell
     that runs from the model's own `init {}`. A caller guards it today.

117. **Unused:** `RunSink`'s `on_start`, `should_run`, `on_skip` and `on_finish`
     hooks have no implementor that overrides them, so the cache-skip logic in
     `run_job` never runs; the `[diagnostics]` table `profile` writes per start
     is read by nothing; `FitSidecar::source_config`, `source_model` and
     `store_layout` are never set or read in production;
     `util::bench_camdlc_version` asserts nothing; `browse::parse_duration` is
     used only by its tests.

118. **Types that permit states never built:** `ResolvedProfileConfig::fit` is
     an `Option` that is always `Some`, with dead `None` branches in
     `run_profile`; `ParameterInputs::scenario` and the inline-scenario fields
     are "mutually exclusive" by comment; `PinnedOverEstimate::by` is a
     `ValueSource` documented as one of two variants; parameter provenance roles
     and sources, and `compare`'s score mode and role, are strings.

119. **Wildcard arms and string matches:** `env::engine_switches` matches on
     field-name strings and ends in `unreachable!`, so a new engine variable
     compiles and then panics; `roles::fixed_tier` ends in `_ => 0`;
     `params_resolver` `severity` ends in `_ => Info` and one display arm prints
     a variant's debug name to the user.

120. **One fact in several places:** the range a parameter kind supports is
     computed by five functions (two named `kind_support`, with different
     answers for a rate); `util::validate_parameter_values` repeats the
     resolver's finiteness and bounds checks without its kind-range check;
     `profile.rs` binds the observation streams three times where the schedule
     and the model must agree.

121. **Compatibility shims:** `chain_index::refuse_one_based_layout`;
     `roles::legacy_fields` and profile's `legacy_role_inputs`;
     `params_resolver::load_fixed_file` setting aside entries old fits wrote;
     `#[serde(default)]` on nearly every `FitSidecar` field, beside a reader
     that refuses every schema version but one.

122. **Messages:** issue numbers or work-stage names in user-facing text in
     `util.rs`, `params_resolver.rs`, `mre.rs`, `pfilter_config.rs`,
     `fit_command.rs`, `profile_config.rs` and `run_meta.rs`; wrong text in
     `profile.rs` ("resolved from --data", which is refused; "scores through a
     particle filter" for optimizer cells) and a garbled sentence in
     `compare.rs`.

123. **Structure:** `util.rs` does about a dozen unrelated jobs (seed mixing,
     compiler discovery, the IR compile cache, model loading, data binding,
     scenario filtering, simulation execution, trajectory writing); `cas/mod.rs`
     holds only time formatting.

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

The call sites are `DeathMask::classify`, which asks whether to kill the
particle, and seven that ask whether to stop: three in `cli/src/fit/pmmh.rs`,
one each in `fit/runner.rs` and `fit/dt_check.rs`, and two in
`inference/pgas.rs`, a high-risk file.

A single method `handling() -> { KillParticle, RejectEvaluation, Stop }` would
remove the fourth row. It would also be wrong, for the reason in the next
section: what a caller does with a failure depends on the caller.

### The failure, its scope and the caller's policy are three things

The two predicates return a disposition ("kill the particle", "stop the run"). A
disposition is a property of the failure and the caller together. One failure, a
degenerate particle filter (`SimError::PFDegenerate`), is handled five ways
today:

| Where the filter was called                                                    | What the caller does                                |
| ------------------------------------------------------------------------------ | --------------------------------------------------- |
| a proposed θ in PMMH (`fit/pmmh.rs:688`), a noise replicate, a step-check rung | scores −∞; the proposal is rejected                 |
| a chain's starting θ (`fit/pmmh.rs:528`, `fit/runner.rs:964`)                  | draws another start, up to 10; then skips the chain |
| the likelihood reported at the estimate (`fit/mod.rs:905`)                     | abandons the method                                 |
| one posterior draw of a one-step prediction (`fit/predict.rs:5244`)            | skips the draw and counts it                        |
| the standalone `pfilter` command (`pfilter.rs:1047`, `:1083`)                  | stores the failure as the run's result              |

Three callers get this by matching `PFDegenerate` by name, because
`is_structural` cannot express their answer. The standalone command has a third
hand-written classifier, `refuses_the_run`. One caller discards every class with
`unwrap_or` (entry 47). The classification is therefore already spread over the
predicates and seven call sites, and the predicates' names describe the policy
of one caller, the proposal evaluator.

What belongs to the failure alone, whoever called:

- **What kind of thing went wrong.** Reading every variant, there are five
  kinds. A defect: the model, its configuration or the simulator is wrong
  (`Validation`, the `Unknown*` errors, `ConfigMismatch`, `SimulatorInvariant`,
  the drawn-initial-state and effect causes of `NegativeCount`). A resource
  limit (`PFIterationBudget`). The model could not be evaluated at one state
  (`NumericalCollapse`, `NonFiniteParameter`, `TableLookup`, the θ-only cause of
  `NegativeCount`). The model could not be run at one θ (`NegativePropensity`,
  `OdeStepNegative`). A Monte Carlo computation did not produce its result
  (`PFDegenerate`, `NonFiniteChainStart`).
- **The scope it arose in**: one particle's step, one filter call, one chain.
  The variant already determines this, and so does the function that returned
  the error.

The smallest representation that fits these facts keeps one error type and one
classifier, and moves each policy to the caller that owns it:

```rust
/// What went wrong, independent of who called.
pub enum FailureKind {
    Defect,
    ResourceLimit,
    UndefinedAtState,
    UndefinedAtTheta,
    NoEstimate,
}
impl SimError {
    pub fn kind(&self) -> FailureKind { match self { /* no wildcard arm */ } }
}

// each caller states its own policy, with no wildcard arm:
// the particle loop
match e.kind() { UndefinedAtState => kill, _ => propagate }
// a proposal evaluation
match e.kind() { Defect | ResourceLimit => stop, _ => score −∞ }
// a chain start
match e.kind() { Defect | ResourceLimit => stop, NoEstimate => redraw or skip, _ => score −∞ }
// the standalone filter
match e.kind() { ResourceLimit => refuse the run, _ => store the failure }
```

What this removes: the combination "recoverable and structural" cannot be
written, since a failure has one kind; the drift-guard test is deleted; a new
`SimError` variant does not compile until it has a kind, and a new kind does not
compile until every caller has a policy for it; the five matches on
`PFDegenerate` by name and `refuses_the_run` become policies over the kind. It
adds one enum of five unit variants and no new error types. No error changes its
handling anywhere, except where a caller's policy is found to be wrong (entries
47 and 48 are candidates).

Two questions the later proposal must settle. First, `NonFiniteChainStart` is
returned only by `run_pgas`, and only the PGAS driver can receive it, yet every
other caller would still have to classify it. Returning it from `run_pgas` in
that function's own error type would remove it from `SimError`; that is one
targeted split and not a hierarchy of error types. Second, whether
`UndefinedAtState` and `UndefinedAtTheta` are really two kinds: the code kills a
particle for a collapsed rate and fails the whole filter call for a negative
rate, and no comment says why the two are treated differently.
