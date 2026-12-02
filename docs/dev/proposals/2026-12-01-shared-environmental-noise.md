# Proposal: shared environmental stochasticity (`noise {}`)

**Status:** Implemented **Date:** 2026-12-01 **Motivation:** Subdividing a
population into finer strata (such as 45 birth cohorts within 3 broad contact
groups) must not silently collapse aggregate environmental variance or erase
cross-cohort transmission covariance. Environmental stochasticity needs a
first-class identity independent of individual transitions.

Related: `docs/camdl-language-spec.md` §9.8 (`overdispersed`),
`docs/dev/proposals/2026-11-17-unified-staged-residence.md` (E361 on competing
exits of staged compartments),
`docs/dev/proposals/2026-11-06-dimension-checking-as-one-constraint-system.md`
§5.7 (dimension `T` of overdispersion $\sigma^2$).

---

## 1. Problem and existing semantics

Today, camdl expresses extra-demographic stochasticity exclusively through the
two-argument transition rate wrapper `@ overdispersed(rate, sigma_sq)`
(`docs/camdl-language-spec.md` §9.8). Verified against the compiler and runtime
at `907e8b53c`:

- **Parameterization and dimension.** Over a substep of realized length
  $\Delta t$, the runtime draws a unit-mean Gamma multiplier
  $$G \sim \mathrm{Gamma}\!\left(\text{shape} = \frac{\Delta t}{\sigma^2},\; \text{scale} = \frac{\sigma^2}{\Delta t}\right), \qquad \mathbb{E}[G] = 1,\; \mathrm{Var}(G) = \frac{\sigma^2}{\Delta t}$$
  (`rust/crates/sim/src/rng.rs`, `gamma_multiplier` and `neg_binomial`). Because
  $\Delta t / \sigma^2$ must be dimensionless, $\sigma^2$ has dimension `T`
  (`E308`, `ocaml/lib/ir/dim_sites.ml`). At model load time, $\sigma^2$ is
  rejected if it reads compartment state (`Pop` / `PopSum`); only parameters,
  time, and constants are allowed (`rust/crates/sim/src/compiled_model.rs`).
- **Per-transition independence.** In `chain_binomial::step_one`
  (`rust/crates/sim/src/chain_binomial.rs`), every expanded IR transition draws
  an independent multiplier $G$ from the particle's RNG whenever its source is
  non-empty and its rate exceeds `RATE_EPSILON` (`1e-15`). That includes every
  member of an indexed transition (`infection[c in cohort]`) and every emitted
  branch of a probabilistic branching transition
  (`S --> { I_symp: p, I_asym: 1 - p }`).
- **Competing transitions.** Exits sharing a source compartment $S$ with count
  $n_{\text{src}}$ compute per-capita effective rates
  $r_k^{\text{eff}} = G_k \cdot r_k / n_{\text{src}}$ (or $r_k / n_{\text{src}}$
  for non-overdispersed exits) and draw joint exits via `reulermultinom`:
  $n_{\text{exit}} \sim \mathrm{Binomial}(n_{\text{src}}, 1 - e^{-(\sum_k r_k^{\text{eff}})\Delta t})$,
  split sequentially in proportion to $r_k^{\text{eff}}$. Source-less inflows
  draw $\mathrm{Poisson}(G \cdot \text{rate} \cdot \Delta t)$.
- **Backends and inference.** Only `chain_binomial` (forward simulation,
  `pfilter`, `if2`, `pmmh`, `pgas`) provides `Capabilities::OVERDISPERSION`;
  `gillespie` and `ode` reject overdispersed models at dispatch. In PGAS
  (`pgas.rs`, `pgas_grad.rs`), per-substep multipliers are stored positionally
  in `SubstepRecord.gammas` for source-grouped transitions and scored via
  $\log \mathrm{Gamma}(g; \Delta t/\sigma^2, \sigma^2/\Delta t)$ and its
  analytical derivative $\partial / \partial\theta$. Ungrouped overdispersed
  inflows are currently approximated as plain Poisson in PGAS density evaluation
  (`pgas.rs`).
- **No existing workaround.** `let` bindings are pure deterministic expressions,
  `forcing` is deterministic in $t$, `real` compartments integrate deterministic
  ODEs via RK4, and `overdispersed(...)` is rejected outside the outermost `@`
  wrapper (`E100`).

### Why per-transition independence breaks population subdivision

Suppose a susceptible population $S$ with per-capita infection hazard $\lambda$
and environmental noise intensity $\sigma^2$ is subdivided into $K$ cohorts
$S_1, \dots, S_K$ ($\sum_c S_c = S$) belonging to the same broad contact group.
With independent multipliers $G_1, \dots, G_K$, the perturbed aggregate
infection intensity $\sum_c G_c \lambda S_c$ has variance
$\lambda^2 (\sum_c S_c^2) \sigma^2 / \Delta t$ rather than
$\lambda^2 S^2 \sigma^2 / \Delta t$. For 45 equal birth cohorts, aggregate
environmental variance collapses by a factor of **45** and cross-cohort
covariance $\mathrm{Cov}(\tilde{r}_i, \tilde{r}_j)$ vanishes.

The same structural limitation already forced `E361` on competing exits of
`via erlang` staged compartments
(`docs/dev/proposals/2026-11-17-unified-staged-residence.md`): expanding a
transition across $k$ stages gave $k$ independent draws whose aggregate variance
depended on $k$.

---

## 2. Scientific semantics

Let $d \in \{1, \dots, D\}$ index the model's declared environmental noise
drivers, each with state-independent intensity $\sigma_d^2(\theta, t)$ of
dimension `T`. Over a substep $[t, t + \Delta t)$ of realized length $\Delta t$,
each driver draws one unit-mean Gamma multiplier per particle / simulation
replicate:
$$G_d \sim \mathrm{Gamma}\!\left(\text{shape} = \frac{\Delta t}{\sigma_d^2},\; \text{scale} = \frac{\sigma_d^2}{\Delta t}\right).$$

Every transition $i$ attached to driver $d = g(i)$ has its propensity multiplied
by the same realization $G_{g(i)}$ during that substep:
$$\tilde{r}_i = G_{g(i)} \cdot r_i.$$

Conditional on the start-of-step state, the perturbed propensities have
covariance
$$\mathrm{Cov}(\tilde{r}_i, \tilde{r}_j) = \begin{cases} r_i r_j\,\sigma_{g(i)}^2 / \Delta t & g(i) = g(j), \\ 0 & g(i) \neq g(j). \end{cases}$$

### Exact vs. approximate subdivision equivalence

- **Exact equivalence (including finite $\Delta t$ and competing risks).**
  Suppose a population $S = \sum_{c=1}^K S_c$ is partitioned into $K$ cohorts
  experiencing identical per-capita infection hazard $\lambda$ and identical
  competing exit hazard $\mu$ (e.g., background mortality), and every cohort's
  infection transition shares one driver $G$. Conditional on $G$, cohort $c$
  draws
  $$(\Delta \text{inf}_c, \Delta \text{mort}_c, S_c - \Delta \text{inf}_c - \Delta \text{mort}_c) \sim \mathrm{Multinomial}\!\left(S_c;\; p_{\text{inf}}(G),\, p_{\text{mort}}(G),\, 1 - p_{\text{inf}}(G) - p_{\text{mort}}(G)\right),$$
  where
  $$p_{\text{total}}(G) = 1 - \exp\!\big(-(G\lambda + \mu)\Delta t\big), \qquad p_{\text{inf}}(G) = p_{\text{total}}(G)\frac{G\lambda}{G\lambda + \mu}, \qquad p_{\text{mort}}(G) = p_{\text{total}}(G)\frac{\mu}{G\lambda + \mu}.$$
  Because all $K$ draws are conditionally independent given $G$ and share the
  identical probability vector $(p_{\text{inf}}(G), p_{\text{mort}}(G), \dots)$,
  their sum is **exactly** distributed as
  $$\sum_{c=1}^K (\Delta \text{inf}_c, \Delta \text{mort}_c) \;\Big|\; G \;\stackrel{d}{=}\; \mathrm{Multinomial}\!\left(\sum_{c=1}^K S_c;\; p_{\text{inf}}(G),\, p_{\text{mort}}(G),\, \dots\right),$$
  which is identical to the unsubdivided 1-compartment model — even at finite
  $\Delta t$ and in the presence of competing mortality. The same exactness
  holds for multi-step dynamics whenever $\lambda$ and $\mu$ depend only on
  aggregate compartment sums, and for shared-driver inflows since
  $\sum_c \mathrm{Poisson}(G r_c \Delta t) \stackrel{d}{=} \mathrm{Poisson}(G (\sum_c r_c) \Delta t)$
  given $G$.
- **When equivalence is approximate or no longer applies.** When cohorts have
  heterogeneous per-capita hazards $\lambda_c$ or $\mu_c$, or when multi-step
  feedback depends on cohort-specific states (e.g., an age-structured contact
  matrix), the cohort probability vectors $p_c(G)$ differ, so no exact collapse
  to a single compartment exists. Sharing $G$ still enforces the exact
  within-step rate perturbation $\tilde{r}_c = G \lambda_c S_c$ and positive
  inter-cohort covariance.

### Numerical time-step semantics

1. **Degenerate-shape guard.** When $\sigma_d^2 \le 0$ or
   $\Delta t / \sigma_d^2 < 10^{-6}$, `gamma_multiplier` returns $G_d = 1.0$
   without consuming RNG (`rust/crates/sim/src/rng.rs`). At $\sigma_d^2 = 0$,
   environmental stochasticity is disabled cleanly ($G_d \equiv 1$, recovering
   plain chain-binomial demographic noise). The $10^{-6}$ guard prevents
   catastrophic underflow in extreme parameter regimes ($\sigma^2 \gg \Delta t$,
   where almost all Gamma mass sits at $0$); it is documented explicitly in the
   language and runtime specifications rather than treated as unconditional
   white-noise invariance.
2. **Constant vs. time-varying intensity.** The exact additivity of integrated
   Gamma increments
   $\sum_k G_k \Delta t_k \sim \mathrm{Gamma}(\Delta / \sigma^2, \sigma^2)$
   across any partition of $[t, t + \Delta]$ holds when $\sigma^2$ is constant
   across the interval (common scale $\sigma^2$). When $\sigma^2(t)$ varies with
   time across substeps, substeps have distinct scales $\sigma^2(t_k)$ and their
   sum is a sum of independent Gamma variables with different scales, not a
   single Gamma distribution; the step-size invariance statement in the
   specification is qualified accordingly.

---

## 3. DSL surface

### 3.1 The `noise {}` block

Shared stochastic driving processes are declared in a top-level `noise {}`
block, matching camdl's architectural rule that every declared entity with
runtime identity lives in a `{ ... }` block (`compartments`, `parameters`,
`tables`, `forcing`, `transitions`, `observations`, `balance`), while `let`
remains strictly a pure, referentially transparent expression abbreviation.

```camdl
parameters {
  beta[g in group]      : rate
  sigma_env[g in group] : positive dim T
  gamma                 : rate
}

noise {
  #' Group-level environmental transmission shock
  transmission[g in group] : gamma_white_noise(intensity = sigma_env[g])
}

transitions {
  infection[c in cohort, g in group] : S[c] --> E[c]
    @ overdispersed(lambda[c] * S[c], noise = transmission[g])
    where in_group[c, g] == 1

  recovery[c in cohort] : I[c] --> R[c]
    @ gamma * I[c]
}
```

Unstratified / scalar drivers omit the index list:

```camdl
noise {
  tx_shock : gamma_white_noise(intensity = sigma_env)
}

transitions {
  inf_S : S --> I  @ overdispersed(lambda * S, noise = tx_shock)
  inf_V : V --> I  @ overdispersed((1 - efficacy) * lambda * V, noise = tx_shock)
}
```

**Grammar and rules:**

- Block members are whitespace/newline-separated (not comma-separated, matching
  every block except `compartments {}`; stray commas trigger the standard `E001`
  separator diagnostic).
- Each entry has the form:
  ```
  [doc_comment] IDENT [ '[' index_bindings ']' ] ':' IDENT '(' kwargs ')'
  ```
  - Doc comments (`#'`) attach to each declaration, matching `parameters {}`,
    `transitions {}`, and `observations {}`.
  - Multiple `noise {}` blocks in a file concatenate in declaration order,
    matching `transitions {}` and `forcing {}`.
  - Index bindings accept standard dimension binders `[g in group]` (and
    multi-dimensional `[g in group, p in patch]`). `compartments`,
    `consecutive(...)`, and `stages(...)` binders are not valid on `noise`
    declarations (`E386`/`E387`).
  - The declaration operator is `:` (structural process definition, matching
    `forcing {}` and `transitions {}`).
  - The only supported process constructor in v1 is
    `gamma_white_noise(intensity = EXPR)`.
    - An unknown constructor name is **E386** (hint names
      `gamma_white_noise(intensity = ...)`).
    - Missing `intensity`, positional arguments, or unknown keyword arguments
      are **E387** (no loose semantics; hint shows
      `gamma_white_noise(intensity = sigma_sq)`).
- **Unified namespace.** Noise driver names share the model's unified
  declaration namespace with compartments, parameters, `let`, forcings, and
  tables: declaring a duplicate name is **E278**.
- **Dimensional and state rules.**
  - The expanded `intensity` expression of every noise driver must have
    dimension `T` (**E308**, checked by `dim_sites.ml`, reusing the exact same
    rule as independent `overdispersed`).
  - `intensity` must not reference compartment state (`Pop` / `PopSum`); doing
    so is rejected at compile time with **E390** (and re-verified at Rust load
    time).
- **Identity.** Two separate declarations with the same `intensity` expression
  (`env1 : gamma_white_noise(intensity = s)` and
  `env2 : gamma_white_noise(intensity = s)`) define **two independent**
  processes.

### 3.2 Transition rate syntax: `@ overdispersed(RATE, noise = DRIVER)`

At the transition site, `overdispersed(...)` accepts two forms:

1. **Independent per-transition noise (existing, unchanged):**
   `@ overdispersed(RATE, SIGMA_SQ)` Two positional arguments. Semantics and IR
   output are 100% backward-compatible.
2. **Shared declared driver (new):** `@ overdispersed(RATE, noise = DRIVER)`
   First argument is the positional rate expression; second argument is the
   keyword `noise =` whose value is a reference to a declared noise driver
   (`tx_shock` or `transmission[g]`, supporting both positional and named
   indexing `transmission[group = g]` via the standard index resolution rules).

**Diagnostics at the transition site and in expressions:**

- Passing a non-driver expression to `noise =` (e.g.,
  `overdispersed(r, noise = sigma_env)` or `noise = unknown`) is **E388**,
  naming what was found and hinting to declare a driver in `noise {}` or use
  positional `overdispersed(r, sigma_env)` for independent noise.
- Referencing a declared noise driver anywhere outside
  `overdispersed(..., noise = ...)` — including in arithmetic
  (`env * beta * S`), `let`, `ode {}`, `observations {}`, `init {}`,
  `interventions {}`, or positionally in `overdispersed(rate, env)` — is
  **E389**. When it appears as the second positional argument of
  `overdispersed`, the hint specifically suggests
  `overdispersed(rate, noise = env)`.
- Indexing a noise driver with wrong arity is **E299**; indexing with an unknown
  level or wrong dimension is **E263** / **E332** (reusing standard indexing
  errors).
- Wrong argument shape on `overdispersed(...)` (other than 2 positional args or
  `(rate, noise = driver)`) remains **E260**, updated to mention both accepted
  forms.
- A declared (expanded) noise driver referenced by zero expanded transitions
  after `where`-guard filtering emits warning **W204** during analysis (so
  `camdlc check` reports it too). All declared drivers remain on `Ir.model`
  through `Validate` (`E520`) and `Dimcheck` (`E308`) so invalid unused
  declarations are still caught; unreferenced drivers are then pruned at the
  start of `finish_compile` (before `Autodiff`, `Constant_fold`, and
  serialization) so they neither consume RNG nor introduce dead latent terms
  into PGAS.
- State-reading check (**E390**) walks transitively through hoisted `let`
  bindings (`ctx.bindings`), accepting constant `let` bindings while rejecting
  state-reading `let`s (such as `intensity = N`) at compile time.
- **Namespace registration (`E278`):** Indexed `noise` declarations register
  both their base name and every expanded cell name in
  `check_declaration_names`, preventing collisions with scalar or indexed
  declarations of other kinds.
- **Doc comments (`#'`):** `noise {}` entries carry `#'` doc comments through
  `ModelDocs.noise` (`di_noise` in OCaml IR/serde and `docs.noise` in
  `ir/schema.json` / `rust/crates/ir/src/envelope.rs`), matching `parameters`,
  `transitions`, and `observations`.
- **No `E422` across `noise {}` strata:** Two levels of an indexed noise
  declaration with the same `intensity` expression
  (`env[g in group] : gamma_white_noise(intensity = sigma)`) define distinct
  independent processes and are explicitly permitted.

### 3.3 Compiler-generated subdivisions

- **Probabilistic branching (`S --> { A: p, B: 1 - p }`).** When a branching
  transition uses `@ overdispersed(rate, noise = env)`, every emitted branch
  transition receives `DrawSharedOverdispersed { driver = "env" }` and therefore
  shares the exact same multiplier realization $G_{\text{env}}$ on each step,
  preserving aggregate total-exit variance and keeping the branch split
  uncorrupted. Independent `@ overdispersed(rate, σ²)` on a branching transition
  keeps its existing per-branch semantics for backward compatibility
  (auto-synthesizing a shared driver for independent branching is a separate
  compatibility decision deferred to a follow-up).
- **Competing exits on `via erlang` staged compartments.** Previously, `E361`
  rejected any `overdispersed(...)` competing exit on an Erlang-staged
  compartment because per-stage independent draws made aggregate variance depend
  on stage count. Because `@ overdispersed(rate, noise = env)` shares the single
  driver `env` across all stage copies (and no stage variable is in scope on a
  competing exit), stage-count invariance holds by construction. Accordingly:
  - Competing exits on staged compartments with
    `@ overdispersed(rate, noise = env)` are **accepted**, lowering each stage
    copy `s` to `@ overdispersed(share_s, noise = env)`.
  - Competing exits on staged compartments with independent
    `@ overdispersed(rate, σ²)` remain **E361**, with the hint updated to point
    users at `noise {}` + `overdispersed(rate, noise = ...)`.

### 3.4 Deferred future extensions (out of scope here)

- Block-form transition sugar
  (`infection : S --> E { rate = ...; noise = env[g] }`) is deferred; the
  `@ overdispersed(rate, noise = env[g])` form covers all use cases with one
  canonical surface syntax.
- Correlated multi-driver shocks (e.g., spatial Gaussian/Gamma copulas),
  temporally autocorrelated (OU) drivers, and shared observation noise are out
  of scope.

---

## 4. IR schema and model identity

This change bumps `ir/VERSION` from **`0.50`** to **`0.52`** (atomic update
across `ir/schema.json`, OCaml IR, Rust IR, and committed goldens per
`.claude/rules/ir-schema.md`).

### 4.1 New top-level IR field: `noise_drivers`

Added to `Model` in both OCaml (`ocaml/lib/ir/ir.ml`) and Rust
(`rust/crates/ir/src/model.rs`), omitted from JSON when empty:

```json
"noise_drivers": [
  {
    "name": "transmission_pre",
    "sigma_sq": { "param": "sigma_env_pre" },
    "sigma_sq_grad": { "sigma_env_pre": { "grad": { "const": 1.0 } } }
  }
]
```

- OCaml:
  ```ocaml
  type noise_driver = {
    nd_name          : string;
    nd_sigma_sq      : expr;
    nd_sigma_sq_grad : (string * deriv_entry) list;
  }
  ```
- Rust (`rust/crates/ir/src/transition.rs` or `model.rs`):
  ```rust
  #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
  pub struct NoiseDriver {
      pub name: String,
      pub sigma_sq: Expr,
      #[serde(default, skip_serializing_if = "ParamGradMap::is_empty")]
      pub sigma_sq_grad: ParamGradMap,
  }
  ```
- Expanded naming follows camdl's standard indexing convention (`transmission`
  for scalar; `transmission_pre`, `transmission_school`, `transmission_adult`
  for indexed `transmission[g in group]`).
- `sigma_sq` is constant-folded by `constant_fold.ml` (`fold_model` folds
  `m.noise_drivers` and `fold_draw_method` handles `DrawSharedOverdispersed`),
  validated for finiteness and forcing-basis placement by `validate.ml` /
  `validate.rs`, dimension-checked (`dim T`, `E308` via `SNoiseDriver` in
  `dim_sites.ml`, located via `Expander.noise_loc`), checked by `time_census.ml`
  (`DNoise` emitting `intensity` into `in_exprs`), handled in `lint.ml`, and
  symbolically differentiated with respect to every parameter by `autodiff.ml`
  into `sigma_sq_grad` (identical to per-transition `DrawOverdispersed`).

### 4.2 New `DrawMethod` variant: `SharedOverdispersed`

- OCaml (`ocaml/lib/ir/ir.ml`):
  ```ocaml
  type draw_method =
    | DrawPoisson
    | DrawOverdispersed of { sigma_sq : expr; sigma_sq_grad : (string * deriv_entry) list }
    | DrawSharedOverdispersed of { driver : string }
    | DrawDeterministic
  ```
- Rust (`rust/crates/ir/src/transition.rs`):
  ```rust
  pub enum DrawMethod {
      #[default]
      Poisson,
      Overdispersed { sigma_sq: Expr, sigma_sq_grad: ParamGradMap },
      SharedOverdispersed { driver: String },
      Deterministic,
  }
  ```
- JSON encoding (`ir/schema.json`):
  ```json
  { "shared_overdispersed": "transmission_pre" }
  ```
- **Invariant by construction:** A transition referencing a shared driver stores
  only the driver's name, never its own copy of `sigma_sq` or `sigma_sq_grad`.
  Mismatched intensities across transitions sharing one driver are
  unrepresentable in the IR.
- **IR validation (`ocaml/lib/ir/validate.ml` &
  `rust/crates/ir/src/validate.rs`):**
  1. `noise_drivers` names are unique.
  2. Every `SharedOverdispersed { driver }` references an existing entry in
     `model.noise_drivers`.
  3. Every `NoiseDriver.sigma_sq` and `sigma_sq_grad` references only declared
     parameters/bindings/tables/forcings, has finite constants, passes
     forcing-basis placement checks (`check_misplaced_forcing_basis` /
     `check_gradient_forcing_basis`), and reads no compartment state.
  4. `DrawMethod` deserialization rejects a JSON object containing both
     `"overdispersed"`/`"overdispersed_grad"` and `"shared_overdispersed"`.
- **Store split (`rust/crates/cli/src/camdl_store.rs`):** `CompiledParts::split`
  carries `noise_drivers` into the executable `model_part`.

### 4.3 Model hash and `declared` section

- **`model_ir_hash` (`rust/crates/ir/src/model_hash/impls.rs`):**
  - `Model::hash_fields` hashes `noise_drivers` only when non-empty, appended
    after `identity_tracked_compartments` under a domain-separated type tag
    (`"ir::model::Model::noise_drivers"`). Keeping `SV = 4` leaves the hash of
    every existing model without `noise {}` bit-identical (zero stored fits
    re-key), while unambiguously separating every model with shared drivers.
    `rust/crates/ir/tests/fixtures/golden_model_hashes.tsv` adds only the new
    `sir_shared_noise` row (`make add-golden-model-hashes`).
  - `ContentAddressed for NoiseDriver` hashes `name` and `sigma_sq`, omitting
    `sigma_sq_grad` (compiler-derived, matching `DrawMethod::Overdispersed`).
  - `ContentAddressed for DrawMethod` assigns discriminant `3` to
    `SharedOverdispersed { driver }` and hashes `driver`.
- **`declared` section (`rust/crates/declared/src/lib.rs`,
  `ocaml/lib/ir/declared.ml`, `ocaml/lib/compiler/declared_emit.ml`,
  `rust/crates/diff/`):**
  - Add `NoiseDecl` (`name`, `indices`, `kind`, `intensity`, `expands_to`,
    `source_text`) and
    `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub noise: Vec<NoiseDecl>`
    to `DeclaredModel` (wire-matched in `ocaml/lib/ir/declared.ml`, omitting
    `"noise"` when empty on write and defaulting absent `"noise"` to `[]` on
    read), plus `NameKind::Noise` (`D.KNoise` in `declared_emit.ml` so
    referencing a noise driver never triggers `W203`) and `Category::Noise` in
    `diff`.
  - Update `ocaml/test/declared_fixture.ml` and
    `rust/crates/declared/tests/fixtures/all_variants.json`.

---

## 5. Runtime and inference semantics

### 5.1 Capabilities and compiled model

- `CompiledModel` validates at load time (protecting direct Rust library callers
  that bypass `ir::validate`) that `noise_drivers` names are unique, every
  `SharedOverdispersed { driver }` references a declared driver, and no
  `NoiseDriver.sigma_sq` reads compartment state (`references_state`), and
  resolves:
  - `noise_driver_sigma_sq: Vec<ResolvedExpr>`,
  - `noise_driver_sigma_sq_grad: Vec<ResolvedGradMap>`,
  - `transition_noise_driver: Vec<Option<usize>>` (pre-resolved driver index per
    transition for O(1) hot-path access — no string lookup per step),
  - `has_unshared_overdispersion: bool` (avoids unnecessary per-source-group
    propensity scans in PGAS gamma-density helpers on pure shared-noise models).
- `CompiledModel::required_capabilities()` sets `Capabilities::OVERDISPERSION`
  whenever any transition is `Overdispersed` or `SharedOverdispersed`, or
  `noise_drivers` is non-empty. `gillespie` and `ode` continue to reject such
  models at dispatch with the existing `OVERDISPERSION` error.

### 5.2 Forward step (`chain_binomial::step_one`)

Each simulation replicate / particle owns its own `StatefulRng` and
`StepScratch`, so realizations are never shared across independent particles,
threads, or replicates.

1. At the start of `step_one`, after copying start-of-step state and evaluating
   propensities, clear `scratch.gamma_used` and `scratch.noise_drawn`.
2. **Unconditional per-step driver draws.** For each driver `d` in
   `0..n_drivers` (in `model.noise_drivers` order):
   - Evaluate `sigma_sq` at `(params, t, dt, per_eval)`. Apply the same
     finiteness guard as per-transition `overdispersed` (`NumericalCollapse`
     unless `--allow-degenerate-rates` coerces to `0.0`).
   - Draw `g_d = rng.gamma_multiplier(sigma_sq, dt)`.
   - Push `g_d` into `scratch.gamma_used` (occupying fixed indices
     `0..n_drivers`).
3. **Source-grouped transitions (`reulermultinom`).** Inside the `source_groups`
   loop:
   - `ResolvedDraw::Overdispersed(sigma_sq)`: unchanged (draws a fresh `g`,
     pushes to `scratch.gamma_used` at index `>= n_drivers`, pushes
     `(tr_idx, g)` to `scratch.noise_drawn`).
   - `ResolvedDraw::SharedOverdispersed(d)`: reads `g = scratch.gamma_used[d]`,
     sets `effective = per_capita * g`, pushes `(tr_idx, g)` to
     `scratch.noise_drawn`, and does **not** push again to `scratch.gamma_used`.
   - Zero-rate / empty-source transitions do not fire and do not record into
     `noise_drawn`.
4. **Source-less inflows.** Inside the ungrouped inflows loop:
   - `ResolvedDraw::SharedOverdispersed(d)`: reads `g = scratch.gamma_used[d]`,
     draws `count = rng.poisson(mean * g)`, and pushes `(i, g)` to
     `scratch.noise_drawn`.
   - `ResolvedDraw::Overdispersed(sigma_sq)`: unchanged (`rng.neg_binomial`).

**Why unconditional per-step draws (rather than active-consumer-gated draws):**

- Every shared driver is guaranteed to be referenced by at least one transition
  (unused drivers are pruned at compile time with `W204`).
- Drawing once per substep in fixed `noise_drivers` order eliminates state-gated
  term-set desynchronization in PGAS ancestor sampling (the failure mode
  documented in `pgas.rs` lines 1624–1684): every particle and ancestor
  candidate consumes the exact same driver prefix `gammas[0..n_drivers]`.
- Paired-seed CRN coupling is preserved even when one cohort temporarily empties
  (`S[c] = 0`).
- Mathematically, an auxiliary latent variable
  $G_d \sim \mathrm{Gamma}(dt/\sigma_d^2, \sigma_d^2/dt)$ whose consumers all
  have zero rate at a substep integrates to $1$ in the marginal likelihood, so
  the PGAS target distribution is exact.

### 5.3 PGAS, NUTS gradients, particle filter, and CLI surfaces

Because `scratch.gamma_used` and `SubstepRecord.gammas` hold
`[g_driver_0, ..., g_driver_{D-1}, g_unshared_0, ...]`:

- **`pgas::log_transition_density_substep`:** Requires
  `gammas.len() >= n_drivers` (else returns `-inf`). Initializes
  `gamma_idx = n_drivers`. Source-grouped `SharedOverdispersed(d)` transitions
  read `gammas[d]`; ungrouped inflow `SharedOverdispersed(d)` transitions score
  `poisson_logpmf(flow, mean * gammas[d])`. When a source group's
  `total_rate <= RATE_EPSILON` (e.g., `g_d == 0.0`), verify all
  non-deterministic members have zero flow (else `-inf`) and mark every member
  of the group `handled = true` before continuing so it never falls through into
  the ungrouped Poisson loop. Unshared `Overdispersed` transitions consume
  `gammas[gamma_idx++]` as before, and the exact-consumption check
  `gamma_idx == gammas.len()` still holds.
- **`pgas::fold_gamma_multiplier_log_density_substep`:** Passes `per_eval` into
  `EvalCtx` (matching `pgas_grad.rs`). Early-returns `0` only when
  `gammas.is_empty() && n_drivers == 0`; if `gammas.len() < n_drivers`, returns
  `n_drivers` so the caller's desync check rejects truncated records (including
  at `splice_log_ratio` `t == substep`). First loops over `d in 0..n_drivers`,
  evaluating `sigma_sq_d` and adding
  `gamma_multiplier_log_density(dt / sigma_sq_d, sigma_sq_d / dt, gammas[d])`
  **once per driver** (starting `consumed = n_drivers`), then runs the existing
  per-transition unshared loop only when `model.has_unshared_overdispersion` is
  true (avoiding an $O(G \times T)$ propensity-evaluation cliff on pure
  shared-noise models).
- **`pgas_grad::log_transition_density_grad` and
  `gamma_density_value_and_grad_substep`:** Mirror the exact same layout, desync
  checks (`gammas.len() < n_drivers` on entry, `gamma_idx != gammas.len()` after
  `source_groups`), zero-`total_rate` `handled` marking + nonzero-flow `-inf`
  check, `has_unshared_overdispersion` guard, and left-fold addition order so
  `(energy, grad)` agrees bit-for-bit with `complete_data_loglik`. For
  shared-driver inflows, compute `eff_mean = mean * gammas[d]`; if
  `eff_mean <= 0.0 && flows[tr_idx] > 0`, return `(NEG_INFINITY, zeros)`
  immediately; otherwise accumulate `d(eff_mean)/dθ = d_rate * dt * gammas[d]`.
- **`gradient_capability.rs`, `fit/coeff_guard.rs`, `fit/param_surfaces.rs`,
  `cli/src/pfilter.rs`:**
  - `gradient_capability.rs` and `coeff_guard.rs` inspect `model.noise_drivers`
    (`sigma_sq_grad`, plus `sigma_sq` for `rate_forcings`/`rate_tables`/`body`
    in `coeff_guard.rs`) alongside transition `Overdispersed`.
  - `param_surfaces.rs` registers every `NoiseDriver.sigma_sq` as a dynamics
    parameter surface (`Surface::NoiseDriver { driver }`).
  - `pfilter --save-paths` (`path_column_names` and `PathColumns::select` in
    `cli/src/pfilter.rs`) includes `noise_<transition>` columns for
    `SharedOverdispersed` transitions just like `Overdispersed` transitions
    (recording the realized `g_d` from `noise_drawn`).

---

## 6. Verification plan

The implementation ships with tests covering every required property:

1. **Backward compatibility:** All existing OCaml, IR round-trip, golden,
   simulation, and inference tests pass with identical behavior for unshared
   `overdispersed(rate, σ²)`.
2. **Compiler & diagnostic coverage:** Parsing `noise {}` (scalar, indexed,
   multi-index, doc comments, multiple blocks),
   `overdispersed(rate, noise = ...)`, `E278`, `E308`, `E386`, `E387`, `E388`,
   `E389`, `E390`, `W204`, `E260`, `E263`, `E299`, branching with shared noise,
   and `via erlang` competing exit with shared noise (accepted) vs. independent
   noise (`E361`).
3. **Shared realization within a step:** Transitions referencing the same driver
   receive the exact same `g_d` realization per substep (verified directly via
   `StepScratch.noise_drawn` and via perfect hazard correlation).
4. **Independence across distinct drivers:** Two drivers (even with identical
   `intensity`) draw independent multipliers (near-zero empirical correlation
   across replicates).
5. **Particle & replicate isolation:** Independent simulation seeds and parallel
   particles within a particle filter / PGAS sweep never share driver
   realizations.
6. **Exact aggregate distributional equivalence (analytical + Monte Carlo):**
   - Subdividing $S = \sum_{c=1}^{K} S_c$ with identical per-capita infection
     hazard $\lambda$ and competing mortality hazard $\mu$ at finite $\Delta t$:
     verify statistically (two-sample moment / variance / KS checks over large
     ensembles) that aggregate infections and deaths match the unsubdivided
     1-compartment model, and that the empirical cross-cohort covariance matches
     the analytical formula
     $\mathrm{Cov}(\Delta \text{inf}_i, \Delta \text{inf}_j) = S_i S_j\,\mathrm{Var}(p_{\text{inf}}(G))$
     — contrasting with the $K\times$ variance collapse under independent
     `overdispersed`.
   - Shared-driver inflows: verify exact distributional equivalence
     $\sum_c \mathrm{Poisson}(G r_c \Delta t) \stackrel{d}{=} \mathrm{Poisson}(G (\sum_c r_c) \Delta t)$.
   - Cohort-group partition (e.g., 15 cohorts across 3 groups): verify positive
     within-group covariance and near-zero between-group covariance.
7. **Competing risks, finite-step bounds, and backend rejection:** Verify
   bounded exits ($\sum \text{exits} \le S_c$) under extreme multipliers,
   `gillespie` and `ode` capability refusal (`OVERDISPERSION`), and `via erlang`
   stage-count invariance with shared noise.
8. **Deterministic noise-off behavior (`σ² = 0`):** Verify `G_d == 1.0`, zero
   RNG consumption for the driver, and exact match to a non-overdispersed
   chain-binomial model with the same seed.
9. **Reproducibility & PGAS/NUTS inference invariants:**
   - Bit-exact reproducibility for identical seeds (forward `chain_binomial`,
     `pfilter`, `pgas`) and thread-count invariance.
   - PGAS complete-data log-likelihood and NUTS gradient finite-difference
     agreement (`pgas_grad` vs. central differences and bit-exact energy
     agreement with `complete_data_loglik`) for models with shared drivers
     (including multi-transition sharing and shared-driver inflows).
