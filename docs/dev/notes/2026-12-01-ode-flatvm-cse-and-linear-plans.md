# Running ODE integration on FlatVm: cross-rate CSE, linear plans, and streaming likelihoods

Date: 2026-12-01 Commit: `f5cc79c96` (branch `perf/cohort-model-speedup`) Tags:
performance, ODE, FlatVm, CSE, stratification, inference Status: implemented and
verified (`make test`, `make build-benches`)

## Background

Stratified compartmental models — structured by birth cohorts, age classes,
spatial patches, or strains — routinely reach hundreds of compartments and
hundreds to thousands of transitions. A typical example is a ~45-stratum
SEIR-like model with demographic flows (~230 integer compartments, ~870
transitions, ~11 time-varying forcings, and periodic cohort-shift events),
compared against a coarse 3-stratum pooled counterpart (~13 compartments, ~24
transitions).

Before `f5cc79c96`, deterministic ODE evaluation (`nl-sbplx` over an ~11-year
window at `dt = 0.25`) showed a ~29× slowdown between those two scales: ~60.5
ms/eval for the 3-stratum pooled model versus ~1.77 s/eval for the 45-stratum
model. At 20,000 likelihood evaluations per chain, that turns an interactive
~20-minute optimization into a ~10-hour run.

Private model files and domain-specific details are omitted from this note;
benchmarks below are described by structural size (compartments, transitions,
forcings, step count) alongside a synthetic `K = 3..90` cohort-scaling sweep.

## Diagnosis: why ODE scaled poorly

Three questions framed the initial profiling pass: (1) whether cost scaled
linearly or super-linearly with stratum count `K`, (2) how much time went to
scheduled events, forcing tables, or observation scoring versus derivative
evaluation, and (3) why stochastic chain-binomial was far less affected (~6.3×
slower at 45 strata vs ~29× for ODE).

### Scaling and solver behavior

Synthetic cohort models (`K = 3, 6, 12, 24, 45, 90` strata sharing hoisted
population totals and seasonal forcing) scaled strictly linearly $O(K)$ on both
ODE and chain-binomial. The OCaml compiler's existing `PopSum` hoisting already
prevented quadratic summation across strata, and scheduled cohort-shift events
accounted for <0.2% of runtime.

Switching from fixed-step RK4 to adaptive DOPRI5 (`rk45`) was not a general
substitute: models with step-discontinuous periodic forcings (e.g., on/off
seasonal windows) trigger repeated step rejections at forcing discontinuities.
Improving fixed-step RK4 throughput directly was therefore necessary.

### Baseline CPU profile

Sampling a single-threaded `nl-sbplx` ODE fit on the 229-compartment,
871-transition model (macOS `sample`, 7,539 active CPU samples) showed **99.7%**
of time inside `run_ode -> Rk4Fixed::advance -> rk4_step -> ode_derivs`:

| Symbol / subsystem                                   | Share | Cause                                                                    |
| ---------------------------------------------------- | ----: | ------------------------------------------------------------------------ |
| `resolved_expr::eval_resolved`                       | 68.1% | Recursive AST tree walk across 871 transition rates per RK4 stage        |
| `propensity::eval_forcing` + `fmod` + `DefinedRange` | 16.2% | 810 forcing lookups per RK4 stage for only 11 unique time functions      |
| `ode::ode_derivs`                                    |  9.4% | Per-transition `Vec<(usize, i64)>` stoich pointer chasing + guard checks |
| TLS (`LocalKey::with`, `_tlv_get_addr`, `call_once`) |  3.5% | Thread-local `BINDING_CACHE` and 871 `clear_table_oob()` calls per stage |
| `ode::rk4_step` + `malloc` / `memset` / `memmove`    |  2.5% | ~20 heap `Vec` allocations per RK4 step (~440k allocations per eval)     |
| `effects::apply_event_phases` + `EffectPlan::build`  |  0.2% | 45 scheduled shift dates × 229 compartment shifts                        |
| Observation accumulation and scoring                 | <0.1% | Negligible compared to ODE integration                                   |

Inspection of the compiled IR and runtime revealed four concrete bottlenecks:

1. **Two-engine split**: stochastic backends (`chain_binomial`, `gillespie`)
   already evaluated transition rates via the flat bytecode VM (`FlatVm` in
   `rust/crates/sim/src/flat_eval.rs`), whereas `ode_derivs` still walked the
   recursive `ResolvedExpr` AST via `eval_resolved` and the thread-local
   `BINDING_CACHE`.
2. **No cross-rate CSE for parameterized or time-varying subexpressions**:
   OCaml's `let` hoisting intentionally hoists only parameter- and forcing-free
   `let` bindings (so symbolic autodiff sees expanded expressions). Shared
   force-of-infection terms, seasonal multipliers, and `max(0, ±forcing(t))`
   demographic factors were therefore inlined into every stratum's transition
   rate — yielding 5,848 AST nodes and 810 `TimeFunc` evaluations per RK4 stage
   for only 11 distinct forcings (including a 5,570-row piecewise-constant table
   binary-searched 30× per stage).
3. **Per-step and per-eval allocations**: `rk4_step` allocated fresh stage
   buffers (`k1..k4`, `s2..s4`, `new_int`, `new_real`) on every step, and
   `walk_ode_observations` called `run_ode`, materializing 5,481 daily
   `Snapshot` structs (~48 MB/eval) only to sum their flows and discard them. It
   also integrated past the last training observation through held-out years
   (unlike `particle_filter.rs` and `integrate_obs_sensitivity`, which stop at
   `last_obs`).
4. **Unnecessary flow integration and scalar dispatch**: `ode_loglik` integrated
   `dc_i/dt = rate_i` across all 871 transitions even when only 46 recovery
   transitions were referenced by observation streams, and `ode_derivs`
   evaluated each `factor * X_k` mass-action transition individually rather than
   over contiguous compartment slices.

## Design and implementation

All changes live inside `rust/crates/sim/` with zero IR schema, OCaml compiler,
or model changes. Every optimization is general-purpose and preserves
bit-for-bit numerical equivalence with the reference path.

### 1. Shared rate-evaluation layer (`flat_eval.rs`, `propensity.rs`, `compiled_model.rs`)

Because `FlatVm` is shared by all backends, improvements here speed up ODE,
chain-binomial, and Gillespie together without editing `chain_binomial.rs`.

- **Cross-rate structural DAG CSE (`FlatVm::build`)**: During `FlatVm`
  construction (once per `CompiledModel::new`), a bottom-up hash-consing pass
  walks all transition rate `ResolvedExpr`s and counts exact structural
  occurrences of non-trivial subexpressions (excluding cheap leaves like
  `Const`, `Param`, `Pop`, `BindingRef`, `PerEvalRef`, `Time`, `Dt`). Any
  subexpression appearing in two or more rate trees — and not wholly subsumed by
  a single parent that already captures all of its occurrences — is assigned a
  topological CSE slot (`Op::Cse(u32)`), compiled once into `FlatVm::cse_progs`,
  and evaluated once per step/stage by `flat_eval::prepare_cse`.

  Three subtle invariants are preserved:
  - _Uncached / direct evaluation_: callers that invoke `eval_flat` directly
    without activating `FlatCache` (e.g., `flat_eval_byte_identity` or
    `no_binding_cache`) fall back to evaluating `vm.cse_progs[slot]` on demand
    when `!cache.active`.
  - _Binding-cache hit accounting_: `FlatVm` records `cse_hit_credit` so
    `resolved_expr::take_binding_cache_hits` still observes cache reuse on
    hoisted bindings (`gate_binding_cache_ab`).
  - _Degenerate-operation counting (`gh1360_degenerate_counts`)_: under
    `allow_degenerate_rates = true`, `eval_stats` counts every degenerate
    operation (`DIV_BY_ZERO`, `POW_NAN_INF`, `UNOP_NAN`) as if each transition
    rate were evaluated independently, while counting shared `Op::Binding`
    bodies once. `FlatVm::build` therefore tags each CSE slot with
    `cse_can_degenerate: bool` (whether its own bytecode contains `Div`, `Mod`,
    `Pow`, or partial unary ops) and `cse_extra_uses: u32` (extra effective rate
    uses beyond the first). On the normal strict path (`allow = false`) or for
    degeneracy-free slots, `prepare_cse` calls `run::<false>` with zero counting
    overhead; only when `allow && cse_can_degenerate[s]` does it call
    monomorphized `run::<true>` (still invoking `Op::Binding` bodies with
    `run::<false>`) and add `delta * cse_extra_uses[s]` to the atomic counters.

- **Rate kernel classification (`RateKernel` & `ScalarSource`)**: After CSE
  lowering, each transition's compiled `FlatProgram` is matched against three
  general shapes:
  - `RateKernel::LinearInt { factor, factor_slot, comp }`: `factor * int[comp]`
    (or `int[comp] * factor`), where `factor` is a single `ScalarSource` (`Cse`,
    `Param`, `PerEval`, `Const`, `Binding`, or `TimeFunc`). This covers almost
    every mass-action and first-order transition (`λ·S`, `σ·E`, `γ·I`, `μ·X`) in
    arbitrary compartmental models.
  - `RateKernel::Scalar(src)`: a single scalar rate (e.g. `birthrate`, `iota`).
  - `RateKernel::Tape`: arbitrary bytecode program executed by `flat_eval::run`.

  Unique `LinearInt` factors are deduplicated into `FlatVm::linear_factors`,
  allowing `eval_linear_factors` to evaluate each distinct factor once per stage
  and compute `(all_nonneg_finite, max_factor)` in $O(\text{factors})$.

- **Monotonic forcing bracket hints (`FlatCache::tf_hints`)**:
  `CompiledTimeFunc::value_at_hinted` threads a per-forcing `usize` knot index
  stored in `FlatCache` into `interpolated_value_hinted` and
  `constant_value_hinted`. On each lookup, it checks the hinted interval
  `[h, h+1]` and the adjacent next interval `[h+1, h+2]` in $O(1)$ before
  falling back to `binary_search_by`.

  To guarantee bit-for-bit identity with `binary_search_by` at exact interior
  knots (where `binary_search_by` returns `Ok(i)` and `interpolated_value`
  interpolates on `[i-1, i]` with `frac = 1.0`, whereas `constant_value` returns
  `values[i]`):
  - `interpolated_value_hinted` checks the left-open, right-closed bracket
    `times[h] < t && t <= times[h + 1]`.
  - `constant_value_hinted` checks the left-closed, right-open bracket
    `times[h] <= t && t < times[h + 1]`.

- **Additional shared micro-cleanups**:
  - `FlatProgram::has_table_lookup` lets the uncached path skip
    `clear_table_oob()` TLS writes on rates with no table lookups.
  - `eval_propensities` scans `params` as a flat slice before probing
    `model.param_index` only on non-finite values.
  - `Op::IntPopSum` / `Op::MixedPopSum` hoist the `ctx.int_float_override`
    branch outside the summation loop.

### 2. ODE consolidation, zero-alloc workspaces, and `OdePlan` (`ode.rs`, `compiled_model.rs`)

- **Unboxed stoichiometry (`FastStoich`)**: `CompiledModel::new` precomputes
  `fast_stoich: Vec<FastStoich>` with compact variants `Move { src, dst }`,
  `Drain(src)`, `Birth(dst)`, and `General { start, len }` backed by one
  contiguous `flat_stoich_entries` array — avoiding per-transition `Vec`
  indirection.
- **Zero-allocation workspaces**: `OdeEvalWorkspace` owns the dummy `IntState`,
  `RealState` scratch, `FlatCache`, `flat_scratch`, `factor_vals`, and
  `OdePlan`, merging `flat_cache.take_hits()` into the global counter on `Drop`.
  `Rk4Workspace` and `Dopri5Workspace` preallocate all stage arrays once per
  solve, mirroring `chain_binomial::StepScratch` and eliminating all per-step
  heap allocations and TLS accesses in `ode_derivs`.
- **Run-length compressed `OdePlan`**: At solve setup, `OdePlan::build` scans
  transitions in exact declaration order (`0..n_tr`) and coalesces consecutive
  stride-1 `LinearInt` transitions that share the same `factor_slot` and have
  contiguous flow slots (or all untracked):
  - `OdeOp::MoveRun { factor_slot, src0, dst0, len, flow0 }` (disjoint
    `[src0..src0+len]` and `[dst0..dst0+len]`, split with `d_int.split_at_mut`
    so LLVM proves non-aliasing and auto-vectorizes the loop).
  - `OdeOp::DrainRun { factor_slot, src0, len, flow0 }`.
  - `OdeOp::BirthSelfRun { factor_slot, dst0, len, flow0 }`.
  - `OdeOp::LinearSingle` and `OdeOp::GeneralSingle` for everything else.

  Because runs follow exact transition declaration order, `d_int` accumulates
  terms in the exact same floating-point order as the scalar transition loop.
  Per stage, `scan_stage_support` checks whether the stage state is inside model
  support (`all >= 0`) and records `(all_int_safe, max_int)`. When
  `!guarded || (all_int_safe && all_factors_safe && (max_factor * max_int).is_finite())`,
  every `factor * x` multiplication across all linear transitions is provably
  finite and non-negative, so `OdePlan` executes with zero per-transition guard
  branches. Otherwise (negative factor, NaN, or overflow), `ode_derivs` falls
  back to a cold loop over `0..n_tr` calling `guard_propensity` in exact
  declaration order so error reporting is unchanged.

### 3. Streaming likelihood and observed-flow subset (`ode.rs`, `ode_loglik.rs`, `multi_stream_obs.rs`)

- **`run_ode_with_sink`**: `run_ode` and `walk_ode_observations` now share one
  driver that passes `(t, &state.int, &state.real, &state.flow)` by slice to an
  `on_output` callback returning `ControlFlow<()>`. `ode_loglik` folds directly
  into its interval accumulators without allocating per-output `Snapshot`
  structs, and returns `ControlFlow::Break(())` as soon as
  `next_obs_idx == n_obs` (matching `particle_filter.rs` and
  `integrate_obs_sensitivity`, avoiding integration through held-out
  post-training years).
- **Observed-flow subset (`flow_subset`)**:
  `MultiStreamObsModel::observed_flow_indices()` returns the sorted,
  deduplicated transition indices referenced by any observation stream.
  `run_ode_with_sink` accepts `flow_subset: Option<&[usize]>` (supporting both
  RK4, `RUNTIME_DT` Euler flow, and DOPRI5). Only tracked transitions are
  written to `d_flow` and combined across RK4 stages in `rk4_step`.

## Measurements

All timings below are single-threaded (`RAYON_NUM_THREADS=1`), release builds,
`dt = 0.25`, on Apple Silicon, comparing untouched `907e8b53c` against
`f5cc79c96`.

### End-to-end `fit run` and chain-binomial benchmarks (11-year window)

| Workload                                  | Model structure                     | Before (`907e8b53c`) | Round 1 (CSE + FlatVm + streaming) | Round 2 (+ `OdePlan` + `flow_subset`) | Total speedup |
| ----------------------------------------- | ----------------------------------- | -------------------: | ---------------------------------: | ------------------------------------: | ------------: |
| ODE `fit run` (`nl-sbplx`, ms/eval)       | Pooled (13 comp, 24 tr)             |              60.5 ms |                                  — |                           **10.3 ms** |      **5.9×** |
| ODE `fit run` (`nl-sbplx`, ms/eval)       | Stratified base (229 comp, 413 tr)  |            1066.7 ms |                   102.7 ms (10.4×) |                           **41.3 ms** |     **25.8×** |
| ODE `fit run` (`nl-sbplx`, ms/eval)       | Stratified demog (229 comp, 871 tr) |            1767.5 ms |                   177.7 ms (10.0×) |                           **57.2 ms** |     **30.9×** |
| Chain-binomial (pure ms/rep, 5-rep slope) | Pooled (13 comp, 24 tr)             |              80.9 ms |                                  — |                           **80.9 ms** |     **1.00×** |
| Chain-binomial (pure ms/rep, 5-rep slope) | Stratified base (229 comp, 413 tr)  |             380.3 ms |                                  — |                          **293.1 ms** |     **1.30×** |
| Chain-binomial (pure ms/rep, 5-rep slope) | Stratified demog (229 comp, 871 tr) |             540.2 ms |                                  — |                          **347.6 ms** |     **1.55×** |

Round 1 (pure consolidation onto `FlatVm`, cross-rate CSE, hinted forcing
lookups, zero-alloc workspaces, and streaming/early-stop `ode_loglik`) delivered
the first **10×** on the large stratified models. Round 2 (`OdePlan` coalescing,
hoisted `PopSum` override check, and observed-flow subsetting) delivered an
additional **~3×** on top of Round 1, bringing the 45-stratum model below the
pre-optimization cost of the 3-stratum pooled model (57.2 ms vs 60.5 ms).

### Synthetic stratum-count scaling (`K = 3..90`)

Pure integration time at `dt = 0.25` (9-year ODE difference `to=3650 − to=365`
tracking all flows; 3-year chain-binomial per-replicate 5-rep slope):

| Strata `K` | ODE 9 yr before | ODE 9 yr after | Chain-binomial 3 yr/rep before | Chain-binomial 3 yr/rep after | CB speedup |
| ---------: | --------------: | -------------: | -----------------------------: | ----------------------------: | ---------: |
|          6 |          111 ms |         ~3 ms* |                        75.8 ms |                       54.5 ms |      1.39× |
|         12 |          211 ms |       ~108 ms* |                        78.8 ms |                       53.8 ms |      1.47× |
|         24 |          631 ms |        ~25 ms* |                       132.1 ms |                       82.5 ms |      1.60× |
|         45 |         1054 ms |          96 ms |                       185.6 ms |                      133.5 ms |      1.39× |
|         90 |         2026 ms |         204 ms |                       294.5 ms |                      217.2 ms |      1.36× |

_\*Sub-100 ms CLI timing differences include macOS store/process jitter; the
`K = 45` and `K = 90` rows cleanly show linear $O(K)$ scaling (~2.2 ms/stratum
for 9 years of full-flow ODE, down from ~22.5 ms/stratum — ~10× even when all
flows are tracked)._

### Post-optimization CPU profile (57.2 ms/eval, 7,507 active samples)

| Symbol / subsystem                           | Share | Est. ms/eval | Notes                                                     |
| -------------------------------------------- | ----: | -----------: | --------------------------------------------------------- |
| `ode::ode_derivs` (`OdePlan` loops)          | 35.5% |     ~20.3 ms | ~1.25 CPU cycles per transition across 64,272 RK4 stages  |
| `flat_eval::run`                             | 31.5% |     ~18.0 ms | ~10 CSE + binding programs, dominated by `Op::IntPopSum`  |
| `ode::rk4_step`                              | 23.5% |     ~13.4 ms | 4-stage RK4 combinations over 229 compartments + 46 flows |
| `value_at_hinted` + `fmod` + `eval_forcing`  |  3.5% |      ~2.0 ms | Down from 16.2% (~286 ms/eval)                            |
| Events + `EffectPlan` + obs scoring + driver |  6.0% |      ~3.4 ms | No remaining hot spot                                     |

Over **90%** of runtime is now raw floating-point arithmetic.

## Equivalence and verification

- **Forward simulation byte-identity**: all 6 model × backend TSV outputs
  (pooled, stratified base, stratified demog × ODE, chain-binomial) are
  data-byte-identical between `907e8b53c` and `f5cc79c96` (differing only in the
  line-1 git version header).
- **Likelihood equivalence**: Richardson `dt`-check log-likelihoods at the same
  parameter vector match identically across `dt = 0.25`, `0.125`, and `0.0625`.
- **New regression tests**:
  - `propensity::interp_tests::hinted_interpolated_and_constant_match_unhinted_bit_for_bit`:
    verifies `interpolated_value_hinted` and `constant_value_hinted` match
    unhinted binary search bit-for-bit across forward RK4-like progressions,
    exact knots, backward sweeps, clamps, random jumps, and empty/singleton
    tables.
  - `ode::tests::stratified_cohort_ode_plan_and_flow_subset_are_bit_identical`:
    verifies CSE hoisting, `OdePlan` coalescing (`MoveRun`, `DrainRun`,
    `BirthSelfRun`), bit-for-bit equality against `no_binding_cache`,
    `flow_subset` bit-identity on both RK4 and DOPRI5, and exact
    declaration-order `NegativePropensity` reporting on the cold fallback path.
- **Full verification gate**: `make test` (clippy, OCaml tests, all golden
  checks, `test-rust`, `test-inference`, `test-integration`, doc checks,
  `test-install`, `test-slot-queue`, `test-gate-stamp`) and `make build-benches`
  all passed.

## Remaining bottlenecks and open follow-ups

1. **ODE `IntPopSum` latency ceiling**: the ~18 ms/eval in `flat_eval::run`
   comes primarily from summing ~769 compartment values per RK4 stage across
   hoisted `Op::IntPopSum` bindings in strict sequential order (a serial 3-cycle
   `fadd` latency chain). Pairwise/SIMD summation would speed this up further,
   but reassociating floating-point additions alters the last ULP and would
   break `flat_eval_byte_identity`'s strict bit-for-bit contract against
   `eval_resolved`.
2. **Untouched chain-binomial follow-ups** (left out of `f5cc79c96` to avoid
   touching high-risk `chain_binomial.rs`):
   - Embedding `FlatCache` + `flat_scratch` inside `chain_binomial::StepScratch`
     (removing the per-substep TLS `FLAT_STATE` borrow in `eval_propensities`).
   - Using `eval_linear_factors` in `eval_propensities` to batch linear factor
     evaluation and non-negativity checks for stochastic backends.
   - Skipping per-substep `scratch.draws` reconstruction in `step_one` when a
     model has no `overdispersed(...)` transitions, and using
     `model.fast_stoich` instead of `model.transition_stoich`.
   - Because chain-binomial spends a substantial share of each step in `exp_m1`
     and Binomial/Poisson RNG draws, these follow-ups are expected to yield
     ~15–25% on stratified models rather than an order-of-magnitude jump.
3. **ODE forward sensitivities (`det_grad` / `nl-lbfgs`)**: `sensitivity_derivs`
   still walks `eval_deriv_entry` and `eval_emitted_grad` through
   `resolved_expr`. It was outside this pass's scope, though the same `FlatVm` +
   CSE infrastructure can be extended to it if gradient-based ODE fits on large
   stratified models become a priority.
