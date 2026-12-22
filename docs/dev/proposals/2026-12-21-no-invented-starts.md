# Estimated parameter specifications are separate from realised starts

Date: 2026-12-21. Status: Implemented.

Area: fit and profile parameter resolution, chain starts, run records. Amends
`2026-10-26-parameter-roles.md` §5.2, §5.3 and Stage 2, and
`2026-10-29-method-scoped-settings.md` D19. Precedes
`2026-12-21-reproducible-chain-starts.md`, which is reworked on top of it.

## Summary

An estimated parameter has a specification: its bounds, its transform, its prior
and an optional starting value. A fit executes its algorithm several times, and
each execution needs a realised starting value for every estimated parameter.
The starts rule determines those values.

This document calls one execution a _chain_, as the `chains` setting and
`chain_starts.tsv` do, for every algorithm including the optimisers.

Today, when the user supplies no starting value, camdl generates an _implicit
start_ before the starts rule runs. Depending on the rule, that value is used,
overwritten or discarded. It also affects a likelihood diagnostic,
reparameterization validation, profile step sizes and run records.

This proposal removes implicit starts. The runtime model is built with estimated
parameters unbound, and the starts rule becomes the only source of a chain's
initial parameter vector. Structural properties of the model do not depend on
the values those parameters later take.

## An example

```toml
[estimate]
R0    = { bounds = [1, 60], start = 20 }   # a written start
sigma = { bounds = [10, 500] }             # none

[method]
algorithm = "if2"
chains = 4
```

The starts rule, `[method] starts`, decides where the four chains begin.

**Today.** Before the rule runs, `sigma` is given an implicit start, say 163.57.

| `starts =`                    | `R0`                                   | `sigma`                                    |
| ----------------------------- | -------------------------------------- | ------------------------------------------ |
| `"single"`                    | 20 in all four chains                  | 163.57 in all four chains                  |
| `"uniform"`                   | 20 in chain 0; random in chains 1 to 3 | 163.57 in chain 0; random in chains 1 to 3 |
| unset (the rule that draws)   | random in all four                     | random in all four                         |
| `"uniform"` with `chains = 1` | 20                                     | 163.57                                     |

**After.**

| `starts =`                    | `R0`                  | `sigma`                             |
| ----------------------------- | --------------------- | ----------------------------------- |
| `"single"`                    | 20 in all four chains | error: `sigma` has no written start |
| `"uniform"`                   | random in all four    | random in all four                  |
| unset (the rule that draws)   | random in all four    | random in all four                  |
| `"uniform"` with `chains = 1` | random                | random                              |

## The rules

A written start, `[estimate.<p>] start = X`, is a candidate initial value for an
estimated parameter. `single` requires a written start for every estimated
parameter. `from_mle` and `from_params` use written starts for parameters absent
from their source. All other rules determine their starting values independently
of written starts.

| Rule                                      | Where each chain begins                   | Needs a written `start`               |
| ----------------------------------------- | ----------------------------------------- | ------------------------------------- |
| `single`                                  | at the written starts                     | for every estimated parameter         |
| `uniform`, `lhs`, `uniform_unconstrained` | a draw inside the bounds, for every chain | no                                    |
| `from_prior`                              | a draw from the prior, for every chain    | no                                    |
| `from_table`, `from_posterior`            | a row of the source                       | no                                    |
| `from_mle`, `from_params`                 | the point in the source                   | only for a parameter the source omits |

Under `single` the chains begin at the same point and differ only in their
random numbers.

When a needed start is missing, the fit stops before running:

```
error: starts = "single" begins every chain at the written starts, and these
parameters have none: sigma.
  Write `start = X` in [estimate.sigma], or use a rule that draws each start:
  `starts = "uniform_unconstrained"` or `starts = "from_prior"`.
```

A rule that draws still needs something to draw from: finite bounds, or a prior
that can be sampled. Those existing refusals do not change.

A written start that the chosen rule does not read is not an error. `start` has
other readers (a `from_mle` source that omits the parameter, the conversion of a
natural-scale `profile --rw-sd`), and an error would force the user to delete
and restore every `start` when switching between `single` and a drawing rule.
The fit says so at launch and records it, as it does today
(`report::unused_starts_note`, `rust/crates/cli/src/fit/report/facts.rs:471`;
printed at `rust/crates/cli/src/fit_command.rs:1018-1024`):

```
note: `starts = "uniform"` draws every chain's start, so `[estimate].start` does
not set where the chains begin for: R0. Use `starts = "single"` to start every
chain at the written values.
```

The note is now given for `uniform` as for the other drawing rules, at any chain
count. Its second sentence for PMMH and MH, "It still sets the point of the
pre-run likelihood check and the scale of the initial proposal", is removed,
because after this change neither reads a written start.

Five behaviours change:

1. `single` with a parameter that has no written start is refused. Today every
   chain begins at an implicit start (or the model's declared default).
2. `uniform` draws every chain. Today chain 0 begins at the written start (or
   the implicit start) and only the others are drawn.
3. A rule that draws does so with one chain as well. Today `uniform`, `lhs` and
   `uniform_unconstrained` at `chains = 1` begin at the written or implicit
   start.
4. A parameter that a `from_mle` or `from_params` source omits needs a written
   start. This is the case of starting a larger model from a smaller model's
   estimate. Today such a parameter is drawn from a seed that does not depend on
   the fit's seed.
5. A model-declared default (`parameters { beta : rate = 0.3 }` in `.camdl`) no
   longer supplies a start for an estimated parameter under `single`,
   `from_mle`, or `from_params`. A `.camdl` value is a forward-simulation
   default; once `fit.toml` places a parameter in `[estimate]`, it is unbound
   and requires `[estimate.<p>] start = X` wherever a written start is needed.

## How it works today

```
[estimate] sigma = { bounds = [10, 500] }
      │  seed_estimate_starts: a draw keyed by (fit seed, "sigma")
      ▼
sigma = 163.57 is written into the model      recorded as "estimate_start_drawn"
      │
      ▼
the runtime model is built (it requires a number for every parameter)
      │
      ▼
the starts rule runs; some rules overwrite 163.57, some use it
```

The implicit start is produced by `seed_estimate_starts`
(`rust/crates/cli/src/fit/runner.rs:259`), called by `fit run`, `profile --fit`
and `design lhs`. It exists because two gates refuse a parameter with no value:
the parameter resolver (`rust/crates/cli/src/params_resolver.rs:2166`) and the
constructor of the runtime model, `CompiledModel::new`
(`rust/crates/sim/src/compiled_model.rs:2432`).

It was added so that a fit with eight estimated parameters did not need eight
hand-typed starts (gh#34, `44a5600e3`). The rules that draw now meet that need,
and one of them is the default.

After the starts rule has run, the implicit start is still read here (each read
in the code at `cac29c4bc`):

1. **Rules that begin a chain at it**: `single`, chain 0 of `uniform`, and
   `uniform`, `lhs` and `uniform_unconstrained` with one chain
   (`rust/crates/cli/src/fit/chain_starts.rs:736-775`).
2. **The pre-run check of PMMH and MH.** It evaluates the likelihood at the
   implicit point, under every starts rule, and stores the result as the fit's
   "initial loglik" (`rust/crates/cli/src/fit/pmmh.rs:251-255`).
3. **Reparameterization validation**, which includes the implicit point in the
   points it checks (`rust/crates/sim/src/inference/parameter_plan.rs:352`).
4. **`profile --rw-sd`**, which converts a step size given on the natural scale
   at the implicit start (`runner.rs:1734`).
5. **The run record**, which lists the implicit start as the parameter's value.

Two more places generate their own values, different ones, because they need the
runtime model before any start exists: the capability scan uses the middle of
the bounds, else `1.0` (`rust/crates/cli/src/fit/mod.rs:884-894`), and the
gradient pre-flight of `nl-lbfgs` uses the middle of the bounds, else `0.5`
(`rust/crates/cli/src/fit/config_v2.rs:3705-3720`).

## Design

### The principle

Three operations are separate:

| Operation            | What it decides                                        |
| -------------------- | ------------------------------------------------------ |
| Building the model   | what the model means and how to execute it             |
| Parameter resolution | which parameters are fixed, estimated or swept         |
| Instantiation        | one complete numerical parameter vector, for one chain |

Nothing obtains an estimated parameter's value from a default, a resolver
fallback or a placeholder. Building the runtime model, and every question asked
of its structure, gives the same result whatever values the estimated parameters
later take.

### The runtime model is built without estimated values

```
before:  implicit starts ─► build runtime model ─► starts rule ─► chains
after:   build runtime model (fixed parameters only) ─► starts rule ─► chains
```

```rust
// before: every parameter must carry a value
CompiledModel::new(model)

// after, in fit, profile and design
CompiledModel::with_unbound(model, &layout.unbound_indices())
```

`with_unbound` accepts a model whose listed parameters have no value, and the
model records which they are.

Correctness rests on one invariant: no operation reads an unbound slot. The
slots hold NaN in the model's stored vector (`CompiledModel::default_params`) as
a diagnostic marker only. NaN does not reliably expose a stray read:
`NaN <= 0.0` is false and `NaN.max(0.0)` is `0.0`, so a comparison or a clamp
can absorb it. The invariant is enforced three ways:

- a checked accessor,
  `CompiledModel::bound_params() -> Result<&[f64], SimError>`, which fails when
  any slot is unbound. Code on the fit, profile and design paths that needs a
  complete vector takes a `ChainVector` (below) and never the stored one;
- a source-level test that the non-test fitting, profile and design modules
  (`cli/src/fit/{runner,chain_starts,init,starts,pmmh,pgas,nlopt_method,mod,config_v2,steps,run_config}.rs`,
  `cli/src/fit_command.rs`, `cli/src/profile.rs`, `cli/src/design.rs`) do not
  name `default_params`. Post-fit replay modules under `cli/src/fit/`
  (`predict*`, `forecast*`, `contrasts.rs`) load stored models built with
  `CompiledModel::new` and stay outside this test;
- the equivalence test (test 2), which compares structural results across
  different values.

Making the field private for every command is part of removing the stored
vector, which is out of scope.

Building the runtime model reads a parameter value in one place today: a
seasonal (Fourier) forcing's period is refused when it is not positive
(`compiled_model.rs:2687-2691`). Every other build-time evaluation refuses an
expression that mentions a parameter (`eval_structural`, `:1268-1277`). The
period check is the first of a class, conditions on parameter values, and the
class gets one home:

```rust
impl CompiledModel {
    /// The validity conditions that depend on parameter values, for one
    /// complete vector.
    pub fn check_params(&self, params: &[f64]) -> Result<(), SimError>;
}
```

A failure is handled according to which parameters the failing condition reads.
`CompiledModel::first_param_read` (`compiled_model.rs:2232`) already answers
"does this expression read one of these parameters".

| What is invalid                                        | When it is found                                | What happens                                                  |
| ------------------------------------------------------ | ----------------------------------------------- | ------------------------------------------------------------- |
| Model structure                                        | building the model                              | the build fails                                               |
| A condition that reads only fixed parameters           | building the model, in `with_unbound` and `new` | the build fails, once, before any start is drawn              |
| A condition that reads an estimated or swept parameter | `check_params` on each chain's vector           | that start is redrawn where the rule can redraw, else refused |

For example, a Fourier period fixed at 0 stops the fit during preparation, with
no start drawn. An estimated period drawn as 0 in chain 0 and the same draw in
chain 3 are handled identically. `CompiledModel::new`, which has no unbound
slots, checks every condition at build, so `simulate`, `pfilter` and `eval`
behave as they do today.

`check_params` runs inside `draw_chain_starts` when a complete `ChainVector` can
be instantiated (`swept` is empty — all `fit run` methods): for each drawn chain
vector, a `check_params` failure under a redrawable rule (`uniform`, `lhs`,
`uniform_unconstrained`, `from_prior`, `from_posterior`) redraws that chain up
to `MAX_START_ATTEMPTS` times and records each rejected attempt in
`DrawnStarts::rejected` (written to `chain_starts.tsv`); under a non-redrawable
rule (`single`, `from_table`, `from_mle`, `from_params`) it refuses immediately.
Every fitting method — IF2, PGAS, PMMH, MH and the `nl-*` optimisers — therefore
shares one `check_params` path. In `profile` (`swept` non-empty), nuisance
starts are drawn first without a grid point, and `check_params` runs on each
instantiated `(start, grid_point)` vector (see `profile` below).

The capability scan and the gradient pre-flight use `with_unbound`, and their
two sets of filler values are deleted:

- **Capability scan (`fit/mod.rs:874`).** Runs at `fit_command.rs:302` before
  `[fixed]` is resolved into the model, so `Required` fixed parameters also have
  `resolved_value() == None` there. It passes every parameter with
  `resolved_value().is_none()` to `CompiledModel::with_unbound`; capability
  checks and `nuts_active` are structural and read no parameter values. Any
  invalid fixed parameter value (such as a fixed Fourier period of 0) is caught
  during preparation when `resolve_fit_parameters` builds the resolved model,
  before any start is drawn.
- **Gradient pre-flight (`config_v2.rs:3672`, `gradient_capability.rs:564`).**
  Populates only resolved `[fixed]` values and leaves `[estimate]` parameters
  unbound in `CompiledModel::with_unbound`. If any fixed parameter is still
  unresolved there (for example `[fixed] from_scenario = ...`), it keeps its
  existing early `Ok(())` so parameter resolution reports the error in its own
  words and `det_grad` runs the check at evaluation time. Inside
  `preflight_gradient_ode`, the check that refuses any fire time reading an
  estimated parameter moves **before** `EffectPlan::build`, covering every
  enabled intervention (as IF2 already does at `if2.rs:459`). Once estimated
  fire times have been refused, `EffectPlan::build` evaluates only constants and
  bound fixed parameters and never reads an unbound slot.

### Parameter resolution and provenance (`params_resolver` and `fit.meta.json`)

Today `ResolvedParameter.value` is a non-optional `f64`
(`rust/crates/cli/src/params_resolver.rs:299`) and `resolve_parameters` rejects
any parameter with no value (`params_resolver.rs:2166`). Replacing `value` and
`source` with a sum type makes the bound/unbound distinction explicit across
every consumer:

```rust
// rust/crates/cli/src/params_resolver.rs
pub enum ResolvedValue {
    Bound { value: f64, source: ValueSource },
    /// An estimated or swept parameter: unbound during parameter resolution;
    /// realised per chain by the starts rule (or per grid point by `profile`).
    Unbound,
}

pub struct ResolvedParameter {
    pub name:      String,
    pub binding:   ResolvedValue,
    pub role:      ParameterRole,
    pub overrides: Vec<Override>,
}
```

- When a parameter is in `fit_toml_estimate` (and not pinned by
  `--fixed`/`--fixed-file`) or in `swept`, `resolve_parameters` clears any
  `.camdl` default from `model.parameters[i].value` (leaving it unbound), sets
  `binding: ResolvedValue::Unbound` with `overrides: Vec::new()`, and skips the
  `UnsetRequired`, finiteness, and bounds checks on it.
- Fixed parameters still require a finite, in-bounds value
  (`ResolvedValue::Bound`), so `simulate`, `pfilter`, and `eval` (where
  `fit_toml_estimate` and `swept` are empty) keep their exact existing checks.
  `ResolvedParameter::bound_value` returns `Option<f64>` (and `expect_bound` /
  `Result` on complete-vector callers).
- `util::validate_parameter_values` (`util.rs:2404`, called by `design.rs:198`)
  already skips parameters with `resolved_value().is_none()` and needs no
  special case.
- `roles.rs:344-380` already reads `rp.value` only for `Role::Fixed`
  (`ParamRecord::Fixed.value` is already `Option<f64>`) and never reads it for
  `Role::Estimated` or `Role::Design`.
- `params_resolver::emit_notices_of` (`params_resolver.rs:2572-2586`) runs its
  override-chain debug assertion on `ResolvedValue::Bound` entries only.
- In `run_meta.rs`, `ParameterProvenance.value` becomes `Option<f64>` and
  `ParameterProvenance.source` becomes `Option<String>` (both
  `#[serde(default, skip_serializing_if = "Option::is_none")]`), so
  `fit.meta.json`'s `parameters_provenance` records `role: "estimated"` with no
  `value` and no `source` for estimated parameters.

### The types in the fit layer

```rust
// before (rust/crates/cli/src/fit/runner.rs:139)
pub struct FitRunConfig {
    pub base_params: Vec<f64>,                  // every slot a number, some implicit
    pub unseeded_base_params: HashSet<String>,  // which of them are placeholders
    pub estimated_params: Vec<EstimatedParam>,  // .initial = the implicit or written value
    // ...
}

// after
pub struct FitRunConfig {
    pub layout: ParameterLayout,
    // ...
}

/// A model's parameters split into fixed, estimated and swept. Built once;
/// every parameter index is in exactly one of the three sets.
pub struct ParameterLayout {
    fixed: Vec<(usize, f64)>,
    estimated: Vec<EstimatedSpec>,
    swept: Vec<SweptSpec>,          // empty in `fit run`
    n_params: usize,
}

pub struct EstimatedSpec {
    pub name: String,
    pub index: usize,
    pub transform: Transform,
    pub written_start: Option<f64>,
}

pub struct SweptSpec { pub name: String, pub index: usize }

/// One chain's complete parameter vector, every slot finite.
pub struct ChainVector(Vec<f64>);

impl ParameterLayout {
    /// Fails if `start` lacks an estimated name, `point` lacks a swept name,
    /// either names a parameter of another set, or a value is not finite.
    pub fn instantiate(&self, start: &ChainStart, point: &GridPoint)
        -> Result<ChainVector, StartError>;
}
```

`instantiate` is the only way to make a `ChainVector`. A written start that is
absent is `None`; no number stands in for it. The checks that a start lies
inside its bounds stay where they are today.

### `profile`

A profile fixes one or more swept parameters at each point of a grid and
estimates the rest, the nuisance parameters, at every point.

- **The swept parameter needs no start.** It is in the layout's `swept` set,
  unbound when the model is built, and takes its grid value in `instantiate`.
- **Nuisance starts are drawn once.** The starts rule runs once for the nuisance
  parameters, with `--n-starts` in place of `chains`.
- **The same starts are used at every grid point.** Start `k` is the same
  nuisance point across the grid, so differences along the profile come from the
  likelihood surface and not from different initialisations. This is today's
  behaviour (`rust/crates/cli/src/profile.rs:1420-1427`) and is kept.
- **`check_params` runs at each grid point**, on the complete `ChainVector` that
  `instantiate(start, grid_point)` returns. A grid point whose vector fails
  `check_params` (for example a swept Fourier period of 0, test 5) fails with
  the validation message while the remaining grid points run.

The rule table applies unchanged: `single` needs a written start for every
nuisance parameter, and the drawing rules need none.

### The other readers

- **PMMH and MH pre-run check.** The order is:

  1. call `draw_chain_starts` (which instantiates each chain's vector, runs
     `check_params`, redraws failed chains up to `MAX_START_ATTEMPTS` where the
     rule can redraw, and records any `check_params`-rejected attempts in
     `DrawnStarts::rejected`);
  2. under PMMH, run the filter's guard on chain 0's vector
     (`pmmh::guard_start`): one filter evaluation, and while it reports a
     degenerate swarm and the rule can redraw, a redraw and another evaluation;
  3. run the pre-run likelihood / PF-noise check at the vector the guard arrives
     at, and store that vector with the check's result;
  4. hand the same `DrawnStarts` to chain initialization, where chain 0 runs the
     same guard and arrives at the same vector, because the guard depends only
     on the seed, the chain and the attempt number.

  The check is therefore evaluated at the start chain 0 runs from. A check at a
  start the filter refuses reports no noise measurement, and the chain then runs
  from a different point, so the measurement would describe a point no chain
  uses. When the filter refuses every start drawn for chain 0, the check is
  evaluated at the last one and the chain is skipped. `mh` on the ODE backend
  has no filter and no redraw: its check is at chain 0's first start that passes
  `check_params`.

  The check draws its random numbers from its own seed, derived from the fit's
  seed with a tag no chain uses. Today it is given the fit's seed directly while
  each chain derives its own (`pmmh.rs:289-291`, `:478`); whether those can
  coincide has not been checked, so the tag is specified here and tested (test
  15).
- **Reparameterization validation.** It checks each chain's start, after the
  draw. The points the validator generates itself are unchanged.
- **`profile --rw-sd` on the natural scale.** It converts at the written start,
  else the middle of the bounds (`steps::conversion_point`,
  `rust/crates/cli/src/fit/steps.rs:186-205`). `fit run` uses the same function
  for the natural-scale equivalent its launch table prints, and there it keeps
  one more tier between the two: the value the model declares for the parameter,
  labelled "at the model's value". That tier affects only the printed
  equivalent; no chain starts at it and no step is computed from it. The
  profile's launch table and record show the point used. With no written start
  and bounds open at one end there is no such point, and the natural-scale step
  is refused with the remedies: write a start, or give the step on the search
  scale. This replaces item 2 of method-scoped-settings D19.

  A written start therefore still affects this one conversion. For a log-scaled
  parameter a natural step of 1 becomes 0.067 at `start = 15` and 0.020 at
  `start = 50`. `fit run` is unaffected: its steps are given on the search
  scale.
- **The run record.** `fit.meta.json` has no value for an estimated parameter.
  `chain_starts.tsv` records where each chain began.

### Run identity

| What changes                                                      | Changes a fitted result | What re-keys it                                                                          |
| ----------------------------------------------------------------- | ----------------------- | ---------------------------------------------------------------------------------------- |
| Starts under `uniform`, and under any drawing rule with one chain | yes                     | `fit_store::StartSource`, `fit_starts` version 3 to 4                                    |
| Which starts are refused or redrawn                               | yes                     | the same bump                                                                            |
| `profile` step from a natural-scale `--rw-sd`                     | yes                     | a profile hashes each search-scale step (`rust/crates/cli/src/profile_store.rs:446-498`) |
| `profile` starts                                                  | yes                     | a profile keys each start by its values                                                  |
| Pre-run check point and seed; reparameterization points           | no, given test 15       | the `fit_starts` bump                                                                    |

`2026-12-21-reproducible-chain-starts.md` also re-keys `fit_starts`; the two
share one bump if they land together.

## What is removed

- `seed_estimate_starts`, `init::draw_start_in_bounds`, and the seed argument of
  `resolve_fit_parameters`.
- `ValueSource::EstimateStart`, `ValueSource::EstimatePlaceholder`,
  `attribute_seeded_starts`, `unseeded_base_params`, `refuse_unseeded_base`,
  `InitError::NoBaseStart`.
- `build_resolved_view_for_init` and the two copies of its patching
  (`runner.rs:899-906`, `:1024-1031`).
- The one-chain branches of `draw_chain_starts_once` and `can_redraw`, the
  chain-0 case of `uniform` in the draw and the redraw, and
  `ChainStarts::ignores_base_point`.
- `fit::still_reads_declared_starts` and the sentence of the unused-starts note
  it selects.
- The two sets of filler values for structural checks, and the Fourier period
  check inside `CompiledModel::new`.
- The `random_starts` parameter of `build_if2_params` (`runner.rs:869-877`),
  which every caller passes as `false` (gh#528). It goes in its own commit,
  first.

## Out of scope

- **The rest of parameter-roles Stage 2**: the launch block, its decisions D1
  and D2, and separate types for support, search box and prior.
- **Removing the stored vector from `CompiledModel`**, so that every command
  passes its vector on each call. A separate proposal. Until then the fit
  layer's structural parameter list (`layout::structural_param`) is an
  `EstimatedParam` whose `initial` is NaN, and only convention keeps a sampler
  from reading it (IF2 reads `initial` at `sim/src/inference/if2.rs:481`, from
  the per-chain list, which carries the drawn start). The same proposal removes
  that field from the structural list.
- **How a natural-scale step should be calibrated.** A separate proposal.
- **The three redraw loops.** IF2, PGAS and PMMH each implement the redraw of an
  unusable start and record it differently. Filed separately.
- **Keyed draws, `start_scale` and `camdl fit starts`**:
  `2026-12-21-reproducible-chain-starts.md`. With no implicit start, that
  proposal has one generator to key and no special case at one chain.

## Testing

Tests 1 to 5 are written first and shown to fail on the present code.

Independence from estimated values:

1. A start table with one row whose Fourier period is 0, placed first and then
   last. The build succeeds both times and that row is refused both times.
2. For models covering scheduled effects, forcings and each capability flag: the
   model built by `with_unbound` and the models built by `new` at two different
   valid value sets give the same capabilities, gradient pre-flight result and
   parameter-dependency sets.
3. A Fourier period that is a fixed parameter with value 0 fails the fit during
   preparation, with no start drawn and no redraw recorded.
4. `nl-lbfgs` on a model whose intervention fire time reads an estimated
   parameter is refused whatever the parameter's bounds, including bounds whose
   middle lies before the start of the run.
5. `profile` over a swept Fourier period whose grid includes 0: that grid point
   fails with the period message and the others run.
6. The non-test fitting, profile and design modules
   (`cli/src/fit/{runner,chain_starts,init,starts,pmmh,pgas,nlopt_method,mod,config_v2,steps,run_config}.rs`,
   `cli/src/fit_command.rs`, `cli/src/profile.rs`, `cli/src/design.rs`) do not
   name `default_params`, and no function there writes a value into an estimated
   parameter of the model (source-level tests, in the manner of
   `rust/crates/sim/tests/sim_prints_nothing.rs`). `bound_params` fails on a
   model with an unbound slot.

The rules:

7. `sigma = { bounds = [10, 500] }` with `starts = "single"` is refused and the
   error names `sigma`, including when the `.camdl` model declares a default
   value for `sigma`. With `start = 100` in `[estimate.sigma]` it runs and
   `chain_starts.tsv` records 100 for every chain.
8. For each rule that does not read written starts (`uniform`, `lhs`,
   `uniform_unconstrained`, `from_prior`, `from_table`, `from_posterior`, and
   `from_mle` and `from_params` with a complete source): at the same seed and
   bounds, changing a written start and removing it both leave
   `chain_starts.tsv` byte-identical. For each of those rules, a config with a
   written start prints the unused-starts note naming the parameter, under every
   algorithm, and the note has no sentence about a pre-run check. Under `single`
   no note is printed.
9. With one chain, each of `uniform`, `lhs` and `uniform_unconstrained` gives
   the start that a direct call of that rule's draw function gives for one chain
   at that seed.
10. A larger model started with `from_mle` from a smaller model's fit is
    refused, naming each added parameter. With written starts for exactly those
    it runs; shared parameters begin at the estimate and added ones at their
    written starts.
11. For each of IF2, PGAS, PMMH, MH and one optimiser: a config whose every
    `[estimate]` entry has no `start` runs under the default rule, and
    `fit.meta.json` has no value for an estimated parameter.
12. `ParameterLayout::instantiate` returns an error for a start that lacks an
    estimated name, a point that lacks a swept name, a name from another set,
    and a non-finite value. The layout's constructor refuses overlapping and
    non-covering index sets.

The other readers:

13. PMMH and MH: the vector stored with the pre-run check equals the start
    `chain_starts.tsv` records as accepted for chain 0. The test compares
    vectors, not likelihood values, because the particle filter's estimate is
    random.
14. PMMH with chain 0's first start failing `check_params`: the stored vector is
    the redrawn one. PMMH with chain 0's first start refused by the filter (the
    `converged` case of `tests/fixtures/reporting/`): the check reports a noise
    measurement, not "no noise measurement".
15. The pre-run check's seed differs from every chain's seed for chain counts up
    to the maximum, and the chains' samples are byte-identical when the check's
    number of draws is changed.
16. `profile --rw-sd` on a log-scaled parameter with no written start gives the
    same step at two seeds. Changing a written start from 15 to 50 changes the
    step and the profile's run id.
17. `profile --rw-sd` on the natural scale, for a parameter with bounds open at
    one end and no written start, is refused.
18. `profile`: start `k` has the same nuisance values at every grid point, and
    the swept parameter needs no written start.
19. `design lhs` writes byte-identical output before and after.

Tests that pin today's behaviour change with it:
`fit_run_records_estimate_start_as_its_own_source`
(`rust/crates/cli/tests/parameter_role_defects.rs:406`),
`profile_fit_needs_no_start_for_the_swept_or_the_nuisance_parameter`
(`rust/crates/cli/tests/runspec_audit_code.rs`),
`spread_rules_degrade_to_the_base_point_at_one_chain` and
`single_puts_every_chain_at_the_seeded_base` (`chain_starts.rs:2761`, `:2746`),
and the unit tests of `can_redraw`, `ignores_base_point` and
`draw_start_in_bounds`.

## Documentation

- `docs/camdl-run-spec.md` §1.3, §1.4, §6.3 (the `start` row) and §6.6
  (`single`, `uniform`).
- `docs/fit-toml.md`: the `start` row of the `[estimate]` table, the starts
  table and "Where a chain starts".
- `docs/camdl-language-spec.md` §21.5 and `docs/inference.md`: where a
  natural-scale `--rw-sd` is converted.
- `docs/engineering/`: the invariant of "The principle" (building the model and
  its structural questions do not depend on estimated values), as a standing
  rule for the runtime.
- `2026-10-26-parameter-roles.md` §5.3 and
  `2026-10-29-method-scoped-settings.md` D19, each amended to cite this
  proposal.
