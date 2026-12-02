# Proposal: correlated environmental noise via variance-allocation matrices (`noise {}`)

**Status:** Proposed **Date:** 2026-12-02 **Motivation:** Partially shared
environmental stochasticity across stratified populations — such as a
population-wide shock, a childhood-shared shock, and age-specific residual
shocks in a London measles model where 45 childhood cohorts plus adults are
driven by three correlated environmental outputs — cannot be expressed with
independent drivers alone or with a single shared driver. Extending
`gamma_white_noise` with an explicit variance-allocation matrix preserves exact
unit-mean Gamma marginals by construction while laying down clean primitives for
the upcoming typed-algebra redesign.

Related: `docs/dev/proposals/2026-12-01-shared-environmental-noise.md` (landed
`noise {}` foundation, IR `0.52`),
`docs/dev/proposals/2026-11-30-tables-lists-and-one-file-format.md` (typed
tables, named axes, `external(...)`), `docs/camdl-language-spec.md` §6 and
§9.8.1, `docs/dev/capabilities-system.md`.

---

## 1. Problem and design principles

The recently landed `noise {}` feature
(`docs/dev/proposals/2026-12-01-shared-environmental-noise.md`) gives
environmental stochasticity first-class process identity:

```camdl
noise {
  env[a in age] : gamma_white_noise(intensity = q)
}
```

That supports the two endpoints of cross-stratum dependence: **correlation 0**
(distinct drivers `env[pre]`, `env[school]`, `env[adult]`) and **correlation 1**
(multiple transitions referencing one shared driver `env`). It cannot express
**partial correlation** — for example, a London measles model where preschool
and school-age cohorts share both a population-wide environmental shock
(variance fraction $u$) and a childhood-specific shock (variance fraction $v$),
while adults share only the population-wide shock ($u$) and each age band
retains its own independent residual variation.

### Architectural posture

This proposal lands independently of the broader typed-algebra and
schema-directed loading redesign, while aligning with its core principles
without introducing speculative abstractions:

1. **Process identity vs. output identity.** An indexed independent family
   (`env[a in age]`) instantiates one process per level; a joint declaration
   (`env[age]`) declares a single stochastic process whose outputs are indexed
   by `age`. Environmental-noise resolution need not equal compartment
   resolution: 46 demographic groups (45 childhood cohorts plus adults) can
   consume 3 correlated outputs without a 46-row allocation matrix.
2. **Sparse components are authoritative.** Internally, a joint gamma process
   (`JointGamma`) is defined by its independent latent gamma components and
   their consuming output slots. The variance-allocation matrix `W` is one
   constructor of that representation, not an intrinsic property of the process.
   Future sugar (such as automatic independent residuals or hierarchical shock
   layers) will lower to the same IR without changing the numerical runtime.
3. **Nominal domain identity on axes.** Allocation table axes are matched by
   declared dimension identity (in order), not by axis length. Axis labels and
   table provenance are preserved for inspection and declared-model metadata,
   while the numerical runtime stays table-free.
4. **Structural types vs. value refinements.** The table's type establishes its
   axes and dimensionless `probability` cells; a dedicated, isolated checked
   constructor validates the variance-allocation refinement across three stages
   (compile time, run binding, and parameter evaluation).
5. **Validate and specialize before numerical execution.** Parameter-dependent
   allocations are evaluated and validated once per parameter vector through a
   checked constructor at the existing per-evaluation staging boundary
   (`stage_per_eval`), never inside the substep inner loop.
6. **Uniform marginal semantics.** Independent drivers (`env[a in age]`) and an
   identity-allocation joint process (`env[age]` with $W = I$) must share the
   exact same numerical Gamma sampling semantics across all supported regimes.
   Fixing the existing independent sampler's incorrect small-shape fallback is
   therefore a prerequisite PR, not deferred work.

---

## 2. Mathematical semantics

Let $\mathcal{D}$ be the finite set of output drivers of a joint process
(indexed by one or more declared dimensions $D_1 \times \dots \times D_k$, with
$M = |\mathcal{D}|$ outputs in row-major order), and let $\mathcal{S}$ be a
finite set of $K = |\mathcal{S}|$ independent latent shock components.

Let $A \in \{0, 1\}^{M \times K}$ be the binary incidence matrix indicating
whether output $i$ consumes component $s$, and let $w = (w_1, \dots, w_K) \in
[0, 1]^K$ be the variance fraction carried by each component. The
variance-allocation matrix is

$$W = A \operatorname{diag}(w), \qquad W_{is} = \begin{cases} w_s & A_{is} = 1, \\ 0 & A_{is} = 0, \end{cases}$$

subject to the row-sum constraint

$$\sum_{s=1}^{K} W_{is} = 1 \qquad \text{for every output } i \in \{1, \dots, M\}.$$

### Substep distribution

For a common marginal noise intensity $q \ge 0$ (physical dimension `T`) and
realized substep duration $\Delta t > 0$:

- When $q > 0$, each component $s$ with $w_s > 0$ has an independent integrated
  increment (drawn independently per particle and simulation replicate):
  $$U_s \sim \mathrm{Gamma}\!\left(\text{shape} = \frac{w_s \Delta t}{q},\; \text{scale} = q\right).$$
  Components with $w_s = 0$ contribute $U_s \equiv 0$ without consuming RNG.
- The integrated noise received by output $i$ is $Z_i = \sum_{s=1}^{K} A_{is}
  U_s$, and its unit-mean rate multiplier is $G_i = Z_i / \Delta t$.
- Equivalently, in multiplier units,
  $$H_s = \frac{U_s}{\Delta t} \sim \mathrm{Gamma}\!\left(\frac{w_s \Delta t}{q},\; \frac{q}{\Delta t}\right), \qquad G_i = \sum_{s=1}^{K} A_{is} H_s.$$
  The integrated-increment definition is authoritative for step-subdivision
  semantics; sampling directly in multiplier units $H_s$ is mathematically
  identical and avoids requiring intermediate integrated increments $U_s$ to be
  representable separately from $H_s$ (§6.2).
- When $q = 0$, every output multiplier is deterministically $G_i \equiv 1$
  without consuming RNG.
- When $q < 0$ or non-finite, the parameter evaluation is invalid and rejected
  (§5).

### Exact marginal preservation and implied correlation

Because independent Gamma random variables with a common scale parameter are
additive in shape, writing $r_i = \sum_{s=1}^{K} W_{is}$ gives

$$G_i \sim \mathrm{Gamma}\!\left(\frac{r_i \Delta t}{q},\; \frac{q}{\Delta t}\right), \qquad \mathbb{E}[G_i] = r_i, \qquad \mathrm{Var}(G_i) = \frac{q}{\Delta t} r_i.$$

When every row sums exactly to $r_i = 1$, every output retains the exact same
marginal law $\mathrm{Gamma}(\Delta t / q,\; q / \Delta t)$ as an independent
`gamma_white_noise(intensity = q)` driver.

For $q > 0$, the covariance between outputs $i$ and $j$ is

$$\mathrm{Cov}(G_i, G_j) = \frac{q}{\Delta t} \sum_{s=1}^{K} A_{is} A_{js} w_s,$$

so the implied Pearson correlation matrix is

$$R_{ij} = \frac{\sum_{s=1}^{K} A_{is} A_{js} w_s}{\sqrt{r_i r_j}}.$$

At exact row sums $r_i = 1$, this simplifies to

$$R = A \operatorname{diag}(w) A^\top, \qquad R_{ij} = \sum_{s=1}^{K} A_{is} A_{js} w_s = \sum_{s=1}^{K} \min(W_{is}, W_{js}).$$

In floating-point arithmetic, accepted parameter evaluations satisfy $|r_i - 1|
\le \text{FRACTION\_ROW\_SUM\_TOL}$ ($10^{-9}$), so $\mathbb{E}[G_i]$,
$\mathrm{Var}(G_i)$, and $R_{ij}$ match the exact $r_i = 1$ expressions up to
$O(10^{-9})$ without silent row normalization.

Key properties:

- **$R$ is not $W W^\top$.** The entries of $W$ are variance allocations, not
  linear factor loadings.
- **Positive semidefiniteness by construction.** $R = A \operatorname{diag}(w)
  A^\top$ is guaranteed symmetric positive semidefinite with unit diagonal for
  every valid $W$, including singular boundary cases such as complete sharing
  ($R = \mathbf{1}\mathbf{1}^\top$). No Cholesky factorization or PSD repair is
  required.
- **Independent increments and step-subdivision additivity.** For fixed $q > 0$
  and $W$, draws on disjoint substeps are independent ($\mathrm{Cov}(U_s(t_1,
  t_2), U_r(t_2, t_3)) = 0$ for all $s, r$), and summing draws across any
  partition $\Delta t_1 + \dots + \Delta t_L = \Delta$ yields integrated
  increments $\sum_\ell Z_i^{(\ell)} \sim \mathrm{Gamma}(\Delta / q, q)$ with
  the exact same correlation matrix $R$ across outputs. (Time-varying $q(t)$
  breaks common-scale additivity across substeps and is deferred for joint
  processes in v1.)
- **Higher-order joint dependence.** The allocation determines the full joint
  multivariate distribution, not only pairwise correlations: two distinct
  component decompositions with identical $R$ can differ in joint upper-tail
  behavior.
- **Zero-intensity boundary ($q = 0$).** At $q = 0$, every $G_i \equiv 1$ has
  zero variance, so Pearson correlation is undefined; inspection (§7) labels $R$
  as the nominal variance-sharing matrix in this limit.

---

## 3. DSL surface and compiler diagnostics

### 3.1 Motivating example (London measles)

Constructively valid parameterizations — where every value in the parameters'
declared domains produces a valid allocation without floating-point cancellation
— are the recommended modeling practice. For three age bands (`pre`, `school`,
`adult`):

```camdl
time_unit = 'days

dimensions {
  age   = [pre, school, adult]
  shock = [common, children, pre_only, school_only, adult_only]
}

compartments { S, E, I, R }
stratify(by = age)

parameters {
  q : positive dim T
  u : probability
  r : probability
  # ... transmission, incubation, recovery parameters ...
}

# Constructively valid over (u, r) in [0, 1]^2; `(1 - u) * (1 - r)` stays
# non-negative in IEEE-754 arithmetic even near u + v = 1 (unlike `1 - u - v`).
let v             = (1 - u) * r
let private_child = (1 - u) * (1 - r)
let private_adult = 1 - u

tables {
  W[a: age, s: shock] : probability = [
    [u, v, private_child,             0,             0],
    [u, v,             0, private_child,             0],
    [u, 0,             0,             0, private_adult]
  ]
}

noise {
  #' Partially shared environmental transmission noise across age bands
  env[age] : gamma_white_noise(intensity = q, fractions = W)
}

transitions {
  infection[a in age] : S[a] --> E[a]
    @ overdispersed(lambda[a] * S[a], noise = env[a])
}
```

In the full London cohort model (45 childhood cohorts plus an adult group), the
same 3-output `env[age]` process drives all 46 demographic groups via the
existing transition-family guard pattern (`where in_age_band[c, a] == 1`) with
no 46-row allocation matrix needed.

Multi-axis joint declarations generalize directly:

```camdl
tables {
  W[age, patch, shock] : probability = external("noise_alloc")
}

noise {
  env[age, patch] : gamma_white_noise(intensity = q, fractions = W)
}

transitions {
  infection[a in age, p in patch] : S[a, p] --> E[a, p]
    @ overdispersed(lambda[a, p] * S[a, p], noise = env[a, p])
}
```

### 3.2 Grammar and semantic distinction

`noise {}` retains `:` as its declaration operator and `gamma_white_noise` as
its process constructor. Brackets on a `noise {}` declaration take one of two
disjoint forms:

| Syntax                                                              | Semantics                                                        | `fractions =` argument |
| ------------------------------------------------------------------- | ---------------------------------------------------------------- | ---------------------- |
| `env : gamma_white_noise(intensity = q)`                            | One scalar independent process                                   | Forbidden (`E391`)     |
| `env[a in age] : gamma_white_noise(intensity = q)`                  | Family of independent processes (one per level)                  | Forbidden (`E391`)     |
| `env[age] : gamma_white_noise(intensity = q, fractions = W)`        | One joint correlated process with `age`-indexed outputs          | Required (`E391`)      |
| `env[age, patch] : gamma_white_noise(intensity = q, fractions = W)` | One joint correlated process with `(age, patch)`-indexed outputs | Required (`E391`)      |

Transition references remain unchanged: `@ overdispersed(rate, noise = env[a])`
or `@ overdispersed(rate, noise = env[a, p])`, supporting both positional and
named indexing (`env[age = pre]`) through `resolve_noise_driver_ref`.

**Parser rule (`ocaml/lib/compiler/parser.mly`).** In `noise_decl`, the bracket
list parses either:

- standard iteration binders (`[a in age, ...]`) → `NoiseBinders`, or
- bare dimension names (`[age]` or `[age, patch]`) → `NoiseAxes`.

Because `IDENT IN IDENT` and `IDENT (COMMA | RBRACKET)` differ on the token
immediately following the first `IDENT`, the grammar is LR(1)-unambiguous.
Mixing an `in` binder and a bare dimension in one bracket list (such as
`env[p in patch, age]`) is rejected explicitly with `E391` explaining that mixed
independent/joint declarations are not supported yet (deferred to the typed
algebra redesign, §10).

### 3.3 Constructor contract and validation rules

For a joint declaration
`env[d_1, ..., d_k] : gamma_white_noise(intensity = q,
fractions = W)`:

1. **Arguments.** Exactly two named arguments, `intensity = <expr>` and
   `fractions = <table_name>` (in either order). Missing, positional, duplicate,
   or unknown arguments produce `E387` / `E391`.
2. **Output axes.** Every $d_j$ must be a declared dimension (`E214`). Output
   drivers expand in row-major order (last axis varies fastest), matching
   `Ir.table` layout and camdl's standard expanded naming (`env_pre`,
   `env_school`, `env_adult`).
3. **Scalar intensity check.** Explicitly verify that `intensity` resolves to a
   **scalar** expression (rejecting unindexed stratified parameters, tables, or
   indexed `let` bindings rather than relying solely on the absence of a loop
   binder), has physical dimension `T` (`E308`), and depends only on constants
   and parameters (`E390` for compartment state; `E394` for `t`, `dt`, forcings,
   or observations). Independent `noise {}` declarations keep their existing
   support for `t` and forcings.
4. **Allocation table contract (`fractions = W`).** `W` must be a bare
   identifier naming a declared table (`E392`) satisfying:
   - Scalar cells (`CellOne`, not `probability[]` list cells) (`E392`).
   - Declared cell kind `probability` (dimensionless, `[0, 1]`) (`E392`).
   - Rank $k + 1$: its first $k$ axes must have declared dimensions matching
     $[d_1, \dots, d_k]$ **in order by nominal dimension identity** (not merely
     length), followed by exactly one trailing component axis (`E393`). Both
     unlabeled (`W[age, shock]`) and labeled (`W[a: age, s: shock]`) table axes
     are accepted; axis labels are preserved for inspection.
   - Implicit trailing-axis contraction: the final axis of `W` is always the
     independent shock component axis. This is a property of
     `gamma_white_noise`'s constructor signature, not a general tensor
     convention in camdl.
   - Allowed sources: inline constants, inline parameter-dependent expressions
     (including parameter-only `let` bindings), compile-time `read(...)`, and
     run-time `external(...)`.
5. **Cell dependency restrictions (v1).** Every cell of `W` must depend
   transitively only on constants and parameters (no compartment state, `t`,
   `dt`, forcings, or observations) (`E394`).
6. **Static sharing topology (column uniformity).** For inline and `read(...)`
   tables, after expression normalization and constant folding:
   - Each column $s$ of `W` must consist exclusively of structural zeros
     (`Ir.Const 0.0`) and a **single common fraction expression** $w_s$ across
     all non-zero rows (`E395`).
   - If two rows in column $s$ carry distinct non-zero expressions (for example,
     `(1 - u) * r` in row `pre` and `r * (1 - u)` in row `school`), the compiler
     does not attempt symbolic equivalence proving; it reports `E395` naming the
     column and both rows and hints to bind the shared fraction with `let`.
   - A column whose cells are all structural zeros is valid; it produces a
     component with `consumers = []` and `fraction = 0.0` (preserving 1-to-1
     correspondence with the shock dimension's levels for inspection while
     consuming zero RNG at runtime).
7. **Compile-time value checks.** For inline and `read(...)` tables:
   - Every constant cell (including constant-folded compound expressions) must
     be finite and in $[0, 1]$ (`E396`).
   - Every row whose cells are all compile-time constants must sum to $1$ within
     `FRACTION_ROW_SUM_TOL` ($10^{-9}$) (`E396`).
   - A constant `intensity` expression must be finite and $\ge 0$ (`E396`).
8. **Unused-process and unused-output semantics (`W204`).**

   | Process usage                                      | Compile-time checks                                                                            | IR & runtime behavior                                                                                                                                                                                                                               | Inspection (`camdlc inspect --noise`)                           |
   | -------------------------------------------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
   | Entirely unused (0 outputs referenced)             | All structural, axis, dependency, column-uniformity, dimension, and static constant checks run | Emits `W204` on the declaration and prunes the process from the compiled IR (no runtime validation or RNG)                                                                                                                                          | Displays declared structure, clearly marked `inactive (unused)` |
   | Partially used (some outputs referenced, some not) | All compile-time checks run                                                                    | Emits `W204` for each unreferenced output; retains the full process and validates **all** rows at runtime; components with zero active consumers are skipped (`active = false`, 0 RNG). Unsampled output slots are never exposed as realized draws. | Displays full process and flags unused outputs                  |
   | Fully used                                         | All compile-time checks run                                                                    | Full validation and sampling                                                                                                                                                                                                                        | Displays full process                                           |

### 3.4 New and updated diagnostic codes

Every emit site is registered in `docs/dev/warning-catalog.md`:

| Code   | Stage       | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------ | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `E387` | expander    | Existing invalid-arguments error, updated to document both independent `gamma_white_noise(intensity = σ²)` and joint `gamma_white_noise(intensity = q, fractions = W)` forms                                                                                                                                                                                                                                                                                                                                                                                                  |
| `E391` | expander    | Mismatched noise indexing vs. `fractions`: `fractions =` used on a scalar or `[a in dim]` binder declaration, bare `[dim]` used without `fractions =`, or mixed `[p in patch, age]` indexing (with targeted fix-it hint)                                                                                                                                                                                                                                                                                                                                                      |
| `E392` | expander    | Invalid `fractions` target: not a declared table name, list-valued (`[]`) table, or cell kind other than `probability`                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `E393` | expander    | Allocation table axis mismatch: rank is not `k + 1`, or leading axes do not match the declared output dimensions in nominal identity and order                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `E394` | expander    | Disallowed dependency or non-scalar intensity in joint `gamma_white_noise`: `fractions` cell or joint `intensity` reads `t`, `dt`, a forcing, or an observation, or joint `intensity` is non-scalar                                                                                                                                                                                                                                                                                                                                                                           |
| `E395` | expander    | Non-uniform shock column in `fractions` table: two non-zero cells in the same shock column have distinct expressions or constant values (names column, rows, and values; hints `let` binding for shared parameter expressions)                                                                                                                                                                                                                                                                                                                                                |
| `E396` | expander    | Compile-time invalid variance allocation: constant cell outside `[0, 1]`, non-finite constant, constant row sum $\ne 1$ (beyond `1e-9`), or negative constant joint `intensity`                                                                                                                                                                                                                                                                                                                                                                                               |
| `E526` | ir-validate | IR backstop (OCaml `validate.ml` and Rust `validate.rs`): `JointGamma` invariant violation — empty `output_axes`/`outputs`, output cardinality or row-major expansion order mismatch, duplicate component names within a process, out-of-range/duplicate/unsorted `consumers`, `ExternalTable` naming an unknown / non-`probability` / list / non-external / wrong-axis table (checked by nominal dimension identity and order), `source_table` metadata inconsistency, or disallowed transitive dependency (state/`t`/`dt`/forcing) in `JointGamma` `sigma_sq` or `fraction` |

---

## 4. AST, IR schema, model identity, and `declared` section

### 4.1 OCaml AST (`ocaml/lib/compiler/ast.ml`)

```ocaml
type noise_indexing =
  | NoiseBinders of index_binding list
      (** Scalar (`[]`) or independent family (`[a in age, ...]`). *)
  | NoiseAxes    of string list
      (** Joint correlated process (`[age]` or `[age, patch]`). *)

type noise_decl = {
  ndname     : string;
  ndindexing : noise_indexing;
  ndkind     : string;
  ndargs     : (string * expr) list;
  nddoc      : doc option;
  ndloc      : loc;
  ndspan     : loc;
}
```

### 4.2 Atomic IR schema update (`ir/VERSION`: `0.52` → `0.53`)

Following camdl's alpha posture (`CLAUDE.md` — no compatibility shims, one
authoritative representation), `Model.noise_drivers` is replaced atomically by
`Model.noise_processes` across `ir/schema.json`, `ocaml/lib/ir/`,
`rust/crates/ir/`, and all committed goldens. The joint variant is named
`JointGamma` (rather than `SharedGamma`) because an identity allocation $W = I$
is a valid joint process even when it exhibits no sharing.

**OCaml IR (`ocaml/lib/ir/ir.ml`):**

```ocaml
type noise_axis = {
  na_label  : string;       (** Axis label from the table or dimension name. *)
  na_dim    : string;       (** Declared nominal dimension name. *)
  na_levels : string list;  (** Ordered levels of the declared dimension. *)
}

type gamma_component = {
  gc_name      : string;    (** Unique component label within the process. *)
  gc_fraction  : expr;      (** Variance fraction w_s (constants & params only). *)
  gc_consumers : int list;  (** Strictly increasing 0-based indices into jg_outputs. *)
}

type variance_allocation =
  | AllocComponents    of gamma_component list
  | AllocExternalTable of string

type noise_process =
  | IndependentGamma of {
      nd_name          : string;
      nd_sigma_sq      : expr;
      nd_sigma_sq_grad : (string * deriv_entry) list;
    }
  | JointGamma of {
      jg_name           : string;
      jg_output_axes    : noise_axis list;
      jg_outputs        : string list;
      jg_component_axis : noise_axis option;
      jg_source_table   : string option;
      jg_sigma_sq       : expr;
      jg_allocation     : variance_allocation;
    }
```

**Rust IR (`rust/crates/ir/src/transition.rs`):**

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoiseAxis {
    pub label: String,
    pub dim: String,
    pub levels: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GammaComponent {
    pub name: String,
    pub fraction: Expr,
    pub consumers: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum VarianceAllocation {
    Components { components: Vec<GammaComponent> },
    ExternalTable { table: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NoiseProcess {
    IndependentGamma {
        name: String,
        sigma_sq: Expr,
        #[serde(default, skip_serializing_if = "ParamGradMap::is_empty")]
        sigma_sq_grad: ParamGradMap,
    },
    JointGamma {
        name: String,
        output_axes: Vec<NoiseAxis>,
        outputs: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        component_axis: Option<NoiseAxis>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_table: Option<String>,
        sigma_sq: Expr,
        allocation: VarianceAllocation,
    },
}
```

**JSON wire example** (omitted from `Model` when `noise_processes` is empty):

```json
"noise_processes": [
  {
    "kind": "joint_gamma",
    "name": "env",
    "output_axes": [
      { "label": "a", "dim": "age", "levels": ["pre", "school", "adult"] }
    ],
    "outputs": ["env_pre", "env_school", "env_adult"],
    "component_axis": {
      "label": "s",
      "dim": "shock",
      "levels": ["common", "children", "pre_only", "school_only", "adult_only"]
    },
    "source_table": "W",
    "sigma_sq": { "param": "q" },
    "allocation": {
      "source": "components",
      "components": [
        { "name": "common",      "fraction": { "param": "u" }, "consumers": [0, 1, 2] },
        { "name": "children",    "fraction": "...", "consumers": [0, 1] },
        { "name": "pre_only",    "fraction": "...", "consumers": [0] },
        { "name": "school_only", "fraction": "...", "consumers": [1] },
        { "name": "adult_only",  "fraction": "...", "consumers": [2] }
      ]
    }
  }
]
```

**Complete IR invariants (`E524`, `E525`, `E526` in both OCaml `validate.ml` and
Rust `validate.rs`):**

1. **Global output identity (`E524`):** Every output driver name across all
   `IndependentGamma::name` and all `JointGamma::outputs` is globally unique.
2. **Transition references (`E525`):**
   `DrawMethod::SharedOverdispersed { driver
   }` is unchanged and must name an
   existing output driver.
3. **Output cardinality and ordering (`E526`):** `output_axes` is non-empty,
   every axis has non-empty unique `levels`, `outputs.len()` equals the product
   of axis level counts, and `outputs` matches the exact row-major expansion
   `name_level1_..._levelk` of `output_axes`.
4. **Component identity and consumers (`E526`):** For `AllocComponents`,
   component names are unique within the process, and every `consumers` vector
   contains strictly increasing indices in `0..outputs.len()`. When
   `component_axis` is `Some(ax)`, `components` matches `ax.levels` in order.
5. **External-table axis identity (`E526`):** For
   `AllocExternalTable { table }`, `table` names a declared `probability` scalar
   (`CellOne`) table in `Model.tables` whose `axes` have length
   `output_axes.len() + 1`, whose leading axes match `output_axes` in **nominal
   dimension identity, order, and level lists**, and whose trailing axis matches
   `component_axis` (when present). Before run binding it is
   `TableValues::External`; after run binding it is `TableValues::Scalars`.
6. **Table provenance consistency (`E526`):** When `source_table` is `Some(t)`,
   `t` names a declared table whose axes are consistent with `output_axes` and
   `component_axis`.
7. **Transitive dependencies and dimensions (`E526`, `E308`):** On `JointGamma`,
   both `sigma_sq` and every `gc_fraction` depend transitively (through hoisted
   `bindings` and `per_eval_bindings`) only on constants and parameters — never
   on compartment state, `t`, `dt`, forcings, or observations. `dim_sites.ml`
   checks `sigma_sq : dim T` (`E308`) and every `gc_fraction : dimensionless`.
8. **Future-proof provenance & no dead gradients:** `component_axis` and
   `source_table` are optional metadata for inspection and validation; the
   numerical runtime never requires a component dimension or reads
   `source_table` once compiled. `JointGamma` carries no `sigma_sq_grad` field
   because PGAS refuses `JointGamma` in v1 (§5.4); `autodiff.ml` differentiates
   only `IndependentGamma` entries.
9. **Compiler passes & store split:** `constant_fold.ml` folds `sigma_sq` on
   both variants and every `gc_fraction` on `JointGamma`. `CompiledParts::split`
   (`camdl_store.rs`) carries `noise_processes` in `model_part`.

### 4.3 Model identity, bound-input identity, execution identity, and `declared`

Three separate identities govern caching and reproducibility:

| Identity                             | What affects it                                                                                                                                                                                                                                                                                                                                                                                       | Mechanism                                                                                                                                                                                                                      |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Model identity** (`model_ir_hash`) | Mathematical process structure: `name`, `outputs`, `sigma_sq`, and `allocation` (fractions, consumer indices, external table name). Descriptive metadata (`output_axes` labels, `component_axis`, `source_table`, `gc_name`) does not alter the mathematical process and need not re-key runs if only labels change; component order and consumer order **are** hashed because they affect RNG order. | `Model::hash_fields` skips `noise_processes` when empty (zero existing non-noise fits re-key). `ContentAddressed for NoiseProcess` domain-separates `IndependentGamma` (discriminant `0`) and `JointGamma` (discriminant `1`). |
| **Bound-input identity**             | Actual bytes of any external allocation TSV supplied via `--table`.                                                                                                                                                                                                                                                                                                                                   | Existing `ExternalBindings` / `BoundFile` digest in run identity.                                                                                                                                                              |
| **Execution identity**               | Numerical sampler semantics (including PR 1's fix to `gamma_multiplier` / `neg_binomial`).                                                                                                                                                                                                                                                                                                            | Existing `ENGINE_ID` (`rust/crates/cli/src/engine_fingerprint.rs`), which hashes the commit and source inputs so cached fits/simulations built under the old sampler cannot be reused under the fixed sampler.                 |

**`declared` section (`ocaml/lib/ir/declared.ml`,
`rust/crates/declared/src/lib.rs`, `ocaml/lib/compiler/declared_emit.ml`,
`rust/crates/diff/`):**

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "form", rename_all = "snake_case")]
pub enum NoiseForm {
    Independent { indices: Vec<IndexBinding> },
    Correlated  { axes: Vec<String>, fractions: String },
}
```

`declared_emit.ml` records the allocation table name in `NoiseForm::Correlated`
so `camdl diff` reports changes to allocation tables and never emits `W203`.

---

## 5. Three-stage validation, runtime staging, and error handling

### 5.1 Three validation stages and exact vs. tolerant rules

Because camdl's table system does not range-check compound parameter-dependent
cells at evaluation time (`docs/camdl-language-spec.md` §6.6), correlated noise
enforces its own variance-allocation refinement in three explicit stages:

| Stage                   | Where                                                                   | Checks enforced                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ----------------------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Compilation          | `ocaml/lib/compiler/expander.ml`, `validate.ml`, `dim_sites.ml`         | Rank, nominal axis identities and order, `probability` scalar cell kind, scalar `intensity`, transitive dependency restrictions, static column uniformity (`E395`), constant cell bounds $[0, 1]$, constant row sums $= 1$, constant $q \ge 0$ (`E396`), `dim T` (`E308`).                                                                                                                                                              |
| 2. Run binding / load   | `rust/crates/sim/src/compiled_model.rs` (after `external_inputs::bind`) | For `VarianceAllocation::ExternalTable`: confirms table is bound to `TableValues::Scalars` with all constant finite floats in $[0, 1]$, **exact floating-point equality** of all non-zero entries within each shock column, and every row sum within `FRACTION_ROW_SUM_TOL`; lowers into `CompiledJointGamma`. Any failure here is a **fatal** `SimError::Validation` (invalid run configuration, never a rejected parameter proposal). |
| 3. Parameter evaluation | `rust/crates/sim/src/resolved_expr.rs` (`StagedJointGamma::evaluate`)   | Evaluates `sigma_sq` and each `gc_fraction` once per parameter vector $\theta$; checks finiteness, $q \ge 0$, every $w_s \in [0, 1]$, and every output row sum $                                                                                                                                                                                                                                                                        |

**Exact vs. tolerant boundary rules (no silent repair):**

| Constraint                               | Validation rule                                                                                                                                                                               |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Structural zero                          | Exact `0.0`                                                                                                                                                                                   |
| Equal non-zero external column fractions | **Exact `f64` equality** (`0.3`, `0.30`, `0.300` already parse to the same `f64`; differing values like `0.300000000000` vs `0.300000000001` are refused with a diagnostic naming both cells) |
| Fraction bounds                          | Strict `0.0 <= w_s && w_s <= 1.0` and `w_s.is_finite()`                                                                                                                                       |
| Row sums                                 | Floating-point tolerance `FRACTION_ROW_SUM_TOL: f64 = 1e-9`                                                                                                                                   |
| Automatic row normalization / clamping   | **Never**                                                                                                                                                                                     |

### 5.2 Runtime types (`rust/crates/sim/src/compiled_model.rs`)

At `CompiledModel::new`, all noise processes are indexed into a single dense
driver slot table `0..n_drivers` (matching
`StepScratch::gamma_used[0..n_drivers]`) in deterministic declaration order:

```rust
pub type DriverId = usize;

pub struct CompiledGammaComponent {
    pub name: String,
    pub fraction: ResolvedExpr,
    pub consumers: Vec<DriverId>,
    /// False if `consumers` is empty or no consumer is referenced by any
    /// transition. Inactive components still participate in row-sum validation
    /// but consume no RNG.
    pub active: bool,
}

pub struct CompiledJointGamma {
    pub name: String,
    pub outputs: Vec<DriverId>,
    pub output_names: Vec<String>,
    pub sigma_sq: ResolvedExpr,
    pub components: Vec<CompiledGammaComponent>,
}

pub enum CompiledNoiseProcess {
    IndependentGamma {
        driver: DriverId,
        sigma_sq: ResolvedExpr,
        sigma_sq_grad: ResolvedGradMap,
    },
    JointGamma(CompiledJointGamma),
}
```

`CompiledModel` stores:

- `noise_processes: Vec<CompiledNoiseProcess>` (in deterministic IR order),
- `n_noise_drivers: usize` (total output driver slots across all processes),
- `has_joint_gamma: bool` (O(1) capability check for PGAS refusal and staging
  fast-path),
- `transition_noise_driver: Vec<Option<DriverId>>` (unchanged O(1) hot-path
  lookup).

Neither `Table` nor `component_axis` appears in the simulation loop.

### 5.3 Checked staging and strict error taxonomy

Validated parameter-dependent allocations are unconstructible outside their
checked constructor:

```rust
/// Validated intensity and component fractions for one `JointGamma` process
/// at a fixed parameter vector `θ`. Private fields guarantee that downstream
/// stepping code can only ever receive a validated allocation.
#[derive(Debug, Clone)]
pub struct StagedJointGamma {
    intensity: f64,
    fractions: Vec<f64>,
}

impl StagedJointGamma {
    pub fn evaluate(
        process: &CompiledJointGamma,
        eval_ctx: &EvalCtx<'_>,
    ) -> Result<Self, SimError> {
        // Evaluates intensity and every component fraction once; enforces
        // finiteness, intensity >= 0, fractions in [0, 1], and every output
        // row sum within FRACTION_ROW_SUM_TOL.
    }

    pub fn intensity(&self) -> f64 { self.intensity }
    pub fn fractions(&self) -> &[f64] { &self.fractions }
}

pub struct StagedEval {
    pub bindings: Vec<f64>,
    pub joint_noise: Vec<StagedJointGamma>, // parallel to JointGamma processes
}
```

**Error taxonomy (`rust/crates/sim/src/error.rs`):**

| Failure                                                                                                  | `SimError` variant                           | `is_structural()` | `is_per_particle_recoverable()` | Treatment                                                                                                                   |
| -------------------------------------------------------------------------------------------------------- | -------------------------------------------- | ----------------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Malformed external allocation TSV                                                                        | `Validation`                                 | `true`            | `false`                         | Fatal configuration error at bind/load                                                                                      |
| Invalid serialized IR process                                                                            | `Validation`                                 | `true`            | `false`                         | Fatal model-load error                                                                                                      |
| Invalid substep duration (`dt <= 0` or non-finite)                                                       | `Validation`                                 | `true`            | `false`                         | Fatal execution error                                                                                                       |
| Candidate $\theta$ yields negative/non-finite $q$, $w_s \notin [0, 1]$, or row sum $\ne 1$               | `InvalidNoiseAllocation { process, reason }` | `false`           | `true`                          | Rejects candidate $\theta$ (forward/fixed-$\theta$ PF fail fast; PMMH scores $-\infty$; IF2 kills particle via `DeathMask`) |
| Non-representable gamma draw ($\alpha$ underflow to `0.0`, non-finite scale/draw, accumulation overflow) | `NumericalCollapse`                          | `false`           | `true`                          | Explicit numerical failure, never silently `1.0`                                                                            |

```rust
#[derive(Debug, Clone, PartialEq)]
pub enum NoiseAllocationError {
    NonFiniteIntensity { value: f64 },
    NegativeIntensity { value: f64 },
    NonFiniteFraction { component: String, value: f64 },
    FractionOutOfRange { component: String, value: f64 },
    RowSumMismatch { output: String, sum: f64 },
}
```

**Exhaustive call-site audit (`stage_per_eval` and `step_one`):**

Changing the staging interface touches every call site that stages per-eval
bindings or calls `step_one`. All call sites in the workspace are audited and
updated cleanly (no per-substep allocations or repeated validation):

- `rust/crates/sim/src/chain_binomial.rs` (forward simulation, prediction,
  forecast continuation, and `step_one` on-demand fallback when `staged = None`)
- `rust/crates/sim/src/inference/particle_filter.rs` (`bootstrap_filter`,
  including filter restart paths)
- `rust/crates/sim/src/inference/if2.rs` (per-particle staging per window +
  final swarm-mean validation)
- `rust/crates/sim/src/inference/pmmh.rs` (via `bootstrap_filter` +
  `!err.is_structural()`)
- `rust/crates/sim/src/inference/pgas.rs`, `pgas_init.rs`, `pgas_grad.rs`
  (explicit refusal on `has_joint_gamma`; unchanged for `IndependentGamma`)
- `rust/crates/sim/src/ode.rs`, `gillespie.rs` (refused by
  `Capabilities::OVERDISPERSION`; `stage_per_eval` callers remain clean for
  no-noise models with zero overhead)
- `rust/crates/sim/benches/` and `rust/crates/sim/tests/`

**Execution-context behavior:**

| Context                                               | Where `StagedEval` is built                            | Behavior on `InvalidNoiseAllocation`                                                                         |
| ----------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Forward `chain_binomial` (simulate / predict)         | Once before substep 0                                  | Fails immediately with `SimError::InvalidNoiseAllocation` naming process and offending component/row.        |
| Fixed-$\theta$ `bootstrap_filter` (including restart) | Once before particle propagation (outside `DeathMask`) | Fails immediately before running any particle.                                                               |
| `pmmh`                                                | Inside `bootstrap_filter`                              | `!err.is_structural()` → `eval_loglik` maps to `Ok(f64::NEG_INFINITY)` and rejects the proposal.             |
| `if2`                                                 | Once per live particle per observation window          | Handled via `DeathMask` (details in §5.4 below).                                                             |
| Direct `step_one(..., staged = None)`                 | On-demand fallback in `step_one`                       | Evaluates and validates via `StagedJointGamma::evaluate`, returning `Err(SimError::InvalidNoiseAllocation)`. |

### 5.4 IF2 `DeathMask` integration (Prerequisite PR 2)

Today `rust/crates/sim/src/inference/if2.rs` aborts the entire fit on any
particle error (`for r in errors { r?; }`) and passes a hardcoded
`dead_count =
0` to `check_pf_degeneracy`. Integrating
`inference::degeneracy::DeathMask` into IF2 is a standalone prerequisite PR
(PR 2) with general regression tests unrelated to noise.

Required invariants for IF2 `DeathMask`:

1. **Persistence across non-assimilating windows.** IF2 distinguishes
   propagation windows from assimilation events (`assimilates == false` skips
   scoring and resampling). A particle that dies during a non-assimilating
   window MUST stay marked dead and MUST be skipped in all subsequent
   propagation windows until an actual resampling step replaces its state from a
   live ancestor. A dead trajectory must never receive another perturbation and
   resume from an unpropagated state.
2. **Clear only after successful resampling.** `deaths.clear()` runs only after
   resampling has replaced dead particles with surviving ancestors (reusing
   `DeathMask`'s existing contract). Note: when all weights are equal (so
   resampling is skipped), no particle is dead (dead particles have weight
   $-\infty \ne$ finite live weights); if every particle is dead, the degeneracy
   guard below fires before resampling.
3. **Degeneracy check before weight normalization.** At each assimilation event,
   check `deaths.all_dead()` /
   `check_pf_degeneracy(&ess_history,
   deaths.count(), n)` before normalizing
   weights so an all-dead swarm reports `PFDegenerate(AllParticlesDead)` cleanly
   instead of producing `NaN` weights.
4. **NaN-safe diagnostics.** When computing `mean_u`, `var_u`, `mean_w`, and
   `var_w` (lines 671–696 of `if2.rs`), explicitly exclude dead particles and
   non-finite parameter values rather than multiplying by `w = 0.0`
   (`0.0 * NaN
   == NaN`). Track and report the count of dead /
   invalid-allocation particles in IF2 diagnostics (`n_invalid_noise_particles`
   and `RUST_LOG=sim=debug`).
5. **Final swarm-mean validation.** IF2 reports the arithmetic mean of its final
   parameter swarm as its MLE estimate. For nonlinear or non-convex allocation
   constraints, the mean of valid particles is not guaranteed valid. Before
   returning `IF2Result`, validate the reported mean parameter vector via
   `StagedEval::evaluate`; if invalid, fail with a clear diagnostic naming the
   violated constraint (never silently project the estimate back into the
   feasible set).

### 5.5 Capability gates (Axis 1 and Axis 3)

Per `docs/dev/capabilities-system.md`:

- **Axis 1 (model-feature × backend):** `CompiledModel::required_capabilities()`
  sets `Capabilities::OVERDISPERSION` whenever `noise_processes` is non-empty.
  `gillespie` and `ode` (both simulate and inference) refuse the model at
  dispatch.
- **Axis 3 (model-feature × algorithm — PGAS/NUTS refusal):** `JointGamma` is
  refused by PGAS and NUTS because multiplying independent marginal densities
  for correlated outputs targets the wrong posterior. Enforced in **both**
  places so neither CLI nor direct Rust library callers can bypass it:
  1. **CLI preflight** (`rust/crates/cli/src/fit/methods.rs` / `runner.rs`):
     before any chain setup, refuses `pgas` when `compiled.has_joint_gamma`,
     naming the joint noise process(es) and hinting to use `pmmh` or `if2`.
  2. **Algorithm entry points** (`rust/crates/sim/src/inference/pgas.rs` in
     `run_pgas`, `log_transition_density_substep`, and
     `fold_gamma_multiplier_log_density_substep`, plus
     `rust/crates/sim/src/inference/pgas_grad.rs`): return
     `SimError::Validation` if `model.has_joint_gamma`.
- **Parameter surfaces (`cli/src/fit/param_surfaces.rs`),
  `gradient_capability.rs`, and `coeff_guard.rs`:** Register every parameter
  referenced by `JointGamma` `sigma_sq` or `gc_fraction` as a dynamics parameter
  surface (`Surface::NoiseProcess { process }`).
- **`pfilter --save-paths` (`cli/src/pfilter.rs`):** Continues recording
  `noise_<transition>` from `StepScratch::noise_drawn` for active consuming
  transitions only (unsampled outputs of partially used processes are never
  exposed).

---

## 6. Numerical sampling (`rng.rs`) and chain-binomial execution

### 6.1 Prerequisite PR 1: unified Gamma multiplier sampling

Today `StatefulRng::gamma_multiplier` and `StatefulRng::neg_binomial`
(`rust/crates/sim/src/rng.rs`) both contain two silent bugs:

1. Returning deterministic `1.0` whenever $\Delta t / \sigma^2 < 10^{-6}$,
   mislabeling the $\alpha \to 0^+$ limit as "no overdispersion" when in fact
   $\mathrm{Var}(G) = \sigma^2 / \Delta t \to \infty$ as $\alpha \to 0^+$.
2. Silently returning `1.0` when `rand_distr::Gamma::new(shape, scale)` returns
   `Err(_)`.

Leaving these intact on `IndependentGamma` while fixing `JointGamma` would make
mathematically identical models (`env[a in age]` vs. `env[age]` with $W = I$)
disagree. PR 1 therefore replaces the core sampling logic in `rng.rs` first so
**both** independent and joint processes route through one authoritative
multiplier-unit sampler:

```rust
/// Sample one unit-scaled Gamma component multiplier
///   H ~ Gamma(shape = fraction * dt / intensity, scale = intensity / dt)
/// with E[H] = fraction and Var(H) = fraction * intensity / dt.
///
/// For an independent driver, call with `fraction = 1.0`.
/// For a JointGamma component s, call with `fraction = w_s` and sum
/// `G_i = sum_s A_{is} H_s`.
pub fn gamma_component_multiplier(
    &mut self,
    fraction: f64,
    intensity: f64,
    dt: f64,
) -> Result<f64, SimError>
```

### 6.2 Exact boundary contract and algorithm

Every input and floating-point boundary is handled explicitly without silent
fallback to `1.0`:

| Condition                                                                                                                                                                              | Behavior                                                                                                                                                   | RNG consumed                                                |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `!dt.is_finite() \|\| dt <= 0.0`                                                                                                                                                       | `Err(SimError::Validation(...))`                                                                                                                           | 0                                                           |
| `!fraction.is_finite() \|\| fraction < 0.0 \|\| fraction > 1.0`                                                                                                                        | `Err(SimError::InvalidNoiseAllocation { ... })`                                                                                                            | 0                                                           |
| `!intensity.is_finite() \|\| intensity < 0.0`                                                                                                                                          | `Err(SimError::InvalidNoiseAllocation { ... })`                                                                                                            | 0                                                           |
| `fraction == 0.0`                                                                                                                                                                      | `Ok(0.0)`                                                                                                                                                  | 0                                                           |
| `intensity == 0.0`                                                                                                                                                                     | `Ok(fraction)` (exact deterministic limit; `1.0` for independent driver)                                                                                   | 0                                                           |
| `alpha = (fraction * dt) / intensity` overflows to `+inf` (or `scale = intensity / dt` underflows to `0.0` with finite `alpha` large enough that `Var(H) = fraction * scale` is `0.0`) | `Ok(fraction)` — exact large-shape deterministic limit ($\mathrm{Var}(H) \to 0$)                                                                           | 0                                                           |
| `alpha == 0.0` (underflow for positive `fraction`, `dt`, `intensity`) or `!scale.is_finite()`                                                                                          | `Err(SimError::NumericalCollapse { ... })` — unsupported numerical regime (infinite-variance limit cannot be sampled in `f64`), never `1.0`                | 0                                                           |
| `alpha >= 1.0` (finite, positive `scale`)                                                                                                                                              | `rand_distr::Gamma::new(alpha, scale)` (Marsaglia–Tsang); if `Gamma::new` errors or drawn value is non-finite → `Err(SimError::NumericalCollapse { ... })` | Identical to existing `gamma_multiplier` for `alpha >= 1.0` |
| `0.0 < alpha < 1.0` (finite, positive `scale`)                                                                                                                                         | Log-space shape augmentation (below); if drawn value is non-finite (`+inf` or `NaN`) → `Err(SimError::NumericalCollapse { ... })`                          | 1 `Gamma(α + 1, 1)` + 1 `Exp1`                              |

**Log-space shape augmentation for $0 < \alpha < 1$:**

Using the exact Stuart / Ahrens–Dieter identity with `rand_distr`'s standard
`Gamma(alpha + 1.0, 1.0)` and `Exp1` samplers:

$$Y \sim \mathrm{Gamma}(\alpha + 1, 1), \qquad E \sim \mathrm{Exp}(1), \qquad \ln H = \ln Y - \frac{E}{\alpha} + \ln\!\left(\frac{q}{\Delta t}\right), \qquad H = \exp(\ln H).$$

- `Gamma(alpha + 1.0, 1.0)` always has shape in $(1, 2)$, where Marsaglia–Tsang
  is fast and numerically stable.
- `Exp1` (Ziggurat exponential) is a standard, well-tested primitive with no
  custom uniform-transformation quirks.
- Very negative $\ln H$ underflows cleanly to `0.0` in `exp` (genuine
  floating-point underflow of tiny draws, not a fallback to the mean).
- Overflow of `exp(log_h)` to `+inf` (possible only for extreme scale $q /
  \Delta t$) is caught by `!h.is_finite()` and returns
  `Err(SimError::NumericalCollapse)`.
- When accumulating $G_i = \sum_s A_{is} H_s$ across components, if any
  accumulated $G_i$ becomes non-finite (overflow), `step_one` returns
  `Err(SimError::NumericalCollapse)`.

**Ordinary-regime preservation and cache invalidation:** For `alpha >= 1.0`
(where `dt >= sigma_sq`, the common regime for daily/sub-daily steps with small
environmental noise), `gamma_component_multiplier(1.0, sigma_sq, dt)` invokes
the exact same `rand_distr::Gamma::new(shape, scale)` call as before, preserving
seeded trajectories there. In the `alpha < 1.0` regime (and especially
`alpha <
1e-6`), behavior changes intentionally to the mathematically correct
sampler; camdl's existing `ENGINE_ID` source-fingerprint mechanism automatically
prevents stale cached runs from being reused. `rng.rs::neg_binomial` is audited
and updated in PR 1 to route through the same
`gamma_component_multiplier(1.0,
sigma_sq, dt)` helper so ungrouped
overdispersed inflows match grouped exits.

### 6.3 Step execution order in `chain_binomial::step_one`

1. Clear `scratch.gamma_used` and `scratch.noise_drawn`; resize
   `scratch.gamma_used` to `model.n_noise_drivers` filled with `0.0` (no heap
   allocation after warmup because `StepScratch` is reused across steps).
2. Borrow `staged.joint_noise` from the caller's `&StagedEval` (or evaluate on
   demand via `StagedJointGamma::evaluate` only when `staged` is `None`).
3. Iterate `model.noise_processes` in deterministic declaration order:
   - `IndependentGamma { driver, sigma_sq, .. }`: evaluate `sigma_sq`, guard
     finiteness, and write
     `scratch.gamma_used[driver] =
     rng.gamma_component_multiplier(1.0, sigma_sq, dt)?`.
   - `JointGamma(proc)`:
     - Look up `sg = &joint_noise[jg_idx]`.
     - If `sg.intensity() == 0.0`, set `scratch.gamma_used[d] = 1.0` for every
       `d` in `&proc.outputs` (0 RNG draws, exact `1.0`).
     - Otherwise, for each `(comp, &w_s)` in
       `proc.components.iter().zip(sg.fractions())`:
       - If `!comp.active || w_s == 0.0`, continue (0 RNG draws).
       - Draw `h_s = rng.gamma_component_multiplier(w_s, sg.intensity(), dt)?`.
       - For each `&d` in `&comp.consumers`, add `scratch.gamma_used[d] += h_s`.
     - Verify every active output `scratch.gamma_used[d].is_finite()` (else
       return `Err(SimError::NumericalCollapse)`).
4. Proceed unchanged into `source_groups` (conditional Euler-multinomial exits)
   and ungrouped inflows (Poisson draws), reading `scratch.gamma_used[d]` and
   recording `(tr_idx, g)` into `scratch.noise_drawn`.

---

## 7. Inspection of implied correlations

Implied correlations are derived directly from the checked `JointGamma`
representation — never supplied separately.

### 7.1 Structural and symbolic inspection (`camdlc inspect`)

`camdl inspect` remains a pure passthrough to `camdlc inspect` (no Rust
interception path). Add `--noise [PATTERN]` to `camdlc inspect FILE.camdl` (and
a noise summary line to `--summary`) in `ocaml/bin/camdlc.ml` and
`ocaml/lib/compiler/inspect.ml`.

For a `JointGamma` process `env`, `camdlc inspect model.camdl --noise` prints:

- Process metadata: name, kind (`gamma_white_noise (joint)`), active/inactive
  status, source table (if any), output axis names & labels, output count,
  component axis name & label, component count, marginal intensity expression.
- Component table: each shock level name, its fraction expression, and its
  consuming output levels.
- Implied correlation matrix $R_{ij} = \sum_{s : i, j \in \text{consumers}(s)}
  w_s$ (with diagonal `1` and symbolic sums, or decimal values when all
  fractions are compile-time constants; for `external(...)` tables, notes that
  values are supplied at run time via `--table`).

Example symbolic output for the London measles model:

```text
Noise process: env
Kind:          gamma_white_noise (joint)
Status:        active (3/3 outputs used)
Source table:  W
Output axes:   a: age (3 outputs)
Component axis: s: shock (5 components)
Marginal intensity: q

Components:
  common       fraction = u                    consumers = pre, school, adult
  children     fraction = (1 - u) * r          consumers = pre, school
  pre_only     fraction = (1 - u) * (1 - r)    consumers = pre
  school_only  fraction = (1 - u) * (1 - r)    consumers = school
  adult_only   fraction = 1 - u                consumers = adult

Implied correlation matrix (symbolic; defined for q > 0):
             pre                 school              adult
  pre        1                   u + (1 - u) * r     u
  school     u + (1 - u) * r     1                   u
  adult      u                   u                   1
```

### 7.2 Numerical inspection at supplied parameters (`camdl eval`)

Numerical evaluation of parameter-dependent and external-table correlation
matrices lives under `camdl eval` (`rust/crates/cli/src/eval.rs` and
`rust/crates/cli/src/args/mod.rs`), reusing `eval`'s existing `ModelOverrides`
(`--params`, `--fixed`, `--table`, `--set`) and external-table binding pipeline:

```bash
camdl eval model.camdl --noise env --params params.toml
camdl eval model.camdl --noise --params params.toml --table noise_alloc=W.tsv
```

- `--noise [NAME]` is a non-time-grid evaluation mode of `camdl eval`
  (satisfying the required-target group alongside `--expr` and `--define`, and
  conflicting with time-grid flags `--from`, `--to`, `--every`, `--at`).
- It binds external tables, builds `CompiledModel`, runs
  `StagedJointGamma::evaluate`, and prints the evaluated component fractions,
  row sums (noting any floating-point residual within `1e-9`), and implied
  correlation matrix $R_{ij} = (\sum_s A_{is} A_{js} w_s) / \sqrt{r_i r_j}$:

```text
Noise process: env (evaluated)
Marginal intensity: q = 0.4000

             pre       school    adult
  pre        1.0000    0.5000    0.3000
  school     0.5000    1.0000    0.3000
  adult      0.3000    0.3000    1.0000
```

- Invalid parameter evaluations exit non-zero with the exact
  `SimError::InvalidNoiseAllocation` diagnostic.
- When evaluated intensity $q = 0$, the matrix is explicitly labeled:
  `Nominal variance-sharing matrix (q = 0: all multipliers are identically 1 and
  Pearson correlation is undefined)`.

---

## 8. Implementation sequence and migration

The work lands in three clean, reviewable PRs followed by the scientific
acceptance milestone:

1. **PR 1 — Correct independent Gamma sampling semantics (`rng.rs`):**
   - Introduce `StatefulRng::gamma_component_multiplier` with exact boundary
     handling and log-space shape augmentation (`Gamma(α + 1, 1)` + `Exp1`) for
     $0 < \alpha < 1$.
   - Route both `gamma_multiplier` and `neg_binomial` through it; remove the
     erroneous `shape < 1e-6 => 1.0` and `Gamma::new` failure fallbacks.
   - Add regime-appropriate sampler tests (ordinary moments/KS, moderate-shape
     tails, scripted extreme-shape tests, numerical boundary tests).
   - Verify `ENGINE_ID` cache invalidation and full `make test`.
2. **PR 2 — General IF2 `DeathMask` integration (`if2.rs`):**
   - Wire `inference::degeneracy::DeathMask` into IF2 with persistence across
     non-assimilating windows, clearing only after resampling, `all_dead` check
     before weight normalization, NaN-safe diagnostics, and final swarm-mean
     validation.
   - Add general (non-noise) IF2 regression tests covering non-assimilating
     windows, dead-particle persistence, `0 * NaN` prevention, and
     `AllParticlesDead` reporting.
3. **PR 3 — `JointGamma` process, compiler/IR (`0.52` → `0.53`), staging,
   inspection, and verification:**
   - Atomic IR schema update (`0.52` → `0.53`) replacing `noise_drivers` with
     `noise_processes` (`IndependentGamma` | `JointGamma`), updating OCaml IR,
     Rust IR, `declared`, `diff`, `model_hash`, and all goldens.
   - Parser (`NoiseBinders` | `NoiseAxes`), expander checks (`E387`,
     `E391`–`E396`, `W204`), `E526` IR backstops, and `camdlc inspect --noise`.
   - `CompiledJointGamma`, private-field `StagedJointGamma::evaluate`, full
     `stage_per_eval`/`step_one` call-site audit, `chain_binomial::step_one`,
     dual-layer PGAS refusal, `camdl eval --noise`, and all unit, statistical,
     integration, and performance tests.
   - Update `docs/camdl-language-spec.md`, `docs/dsl-cheatsheet.md`,
     `docs/agents.md`, `docs/dev/warning-catalog.md`, and
     `docs/dev/capabilities-system.md`.
4. **Scientific acceptance milestone — Lift and fit the London cohort model:**
   - Lift the actual London measles model (45 childhood cohorts + adult group)
     to consume three correlated environmental outputs `env[age]` driven by `W`
     (no 46-row matrix), verify `camdlc inspect --noise` and
     `camdl eval
     --noise`, and exercise `pfilter`, `if2`, and `pmmh`
     end-to-end.

**DSL compatibility:** Strictly additive. Every existing `.camdl` model
continues to compile cleanly. Non-noise models keep bit-identical
`model_ir_hash`.

---

## 9. Verification plan

### 9.1 Compiler, IR, and inspection tests

1. **Parsing & diagnostics:** Valid single-axis `env[age]` and multi-axis
   `env[age, patch]` declarations (with and without explicit axis labels);
   targeted rejection tests for `E387`, `E391` (mixed `[p in patch, age]`,
   scalar with `fractions`, `[age]` without `fractions`, `[a in age]` with
   `fractions`), `E392`, `E393` (wrong rank, swapped axes, same-length
   different-dimension axes), `E394` (`t` / `dt` / forcing in `W` or joint `q`,
   and non-scalar joint `intensity`), `E395` (non-uniform shock column), `E396`
   (constant cell outside $[0, 1]$, constant row sum $\ne 1$, negative constant
   $q$), `E308`, `E390`, `W204` (entirely unused and partially unused joint
   processes), and all `E526` IR backstops in both OCaml and Rust.
2. **IR round-trip & model identity:** Golden fixture
   `ocaml/golden/sir_correlated_noise.camdl` + `.ir.json` round-trips cleanly
   between OCaml and Rust; changing any fraction, consumer, component order,
   output order, or intensity changes `model_ir_hash`; existing non-noise model
   hashes remain unchanged.
3. **Inspection tests:** Snapshot tests for `camdlc inspect --noise` (symbolic,
   constant numeric, inactive/unused marking, external-table notice) and
   `camdl
   eval --noise` (evaluated numeric matrix, $q = 0$ nominal sharing
   label, invalid-parameter refusal, and external-table binding).

### 9.2 Numerical sampler and stochastic-process tests

4. **Regime-appropriate `gamma_component_multiplier` tests (`rng.rs`):**

   | Regime                                                     | Test strategy                                                                                                                                                                                                                                                                                                                          |
   | ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
   | Zero fraction / zero intensity                             | Exact `0.0` / `fraction` with zero RNG advancement                                                                                                                                                                                                                                                                                     |
   | Ordinary shapes ($\alpha \in \{5, 1, 0.25\}$)              | Empirical mean, variance, quantiles, and KS test against exact Gamma CDF                                                                                                                                                                                                                                                               |
   | Moderately small shapes ($\alpha \in \{0.05, 0.01\}$)      | Empirical tail probabilities $P(H > c)$ and KS/quantile comparisons against exact Gamma CDF                                                                                                                                                                                                                                            |
   | Extremely small shapes ($\alpha \in \{10^{-6}, 10^{-8}\}$) | Scripted/deterministic RNG tests exercising the log-space augmentation path directly, verifying exact formula agreement against reference arithmetic and verifying rare-event upper-tail draws occur (never constant `0.0` or constant `1.0`)                                                                                          |
   | Numerical boundaries                                       | Explicit tests for `alpha` overflow to `+inf` (returns deterministic `fraction`), `alpha` underflow to `0.0` for positive inputs (returns `Err(NumericalCollapse)`), non-finite scale/draw (returns `Err(NumericalCollapse)`), invalid `dt <= 0` (`Err(Validation)`), and negative/out-of-range inputs (`Err(InvalidNoiseAllocation)`) |

5. **Multivariate process moments, independence, and edge cases:**
   - **Identity-allocation equivalence:** `JointGamma` with $W = I$ produces the
     exact same marginal law (and identical per-component draws under identical
     seeds) as `IndependentGamma`, with off-diagonal empirical correlations
     $\approx 0$.
   - **Single common component:** bit-identical multipliers across all
     consumers.
   - **Partial sharing (London 3-age allocation, $q = 0.4$, $\Delta t = 0.2$,
     $u = 0.3$, $r = 2/7 \implies v = 0.2$):** empirical full covariance and
     correlation matrix matches analytical $R$ (`pre–school = 0.50`,
     `pre–adult = 0.30`, `school–adult = 0.30`), and all three marginals pass KS
     against $\mathrm{Gamma}(\Delta t / q, q / \Delta t)$.
   - **Independent increments:** Explicitly test $\mathrm{Cov}(U_s(t_1, t_2),
     U_r(t_2, t_3)) \approx 0$ across non-overlapping time intervals for all
     $(s, r)$ including $s = r$ (detects accidental scratch or staged-draw reuse
     across substeps).
   - **Unequal substeps:** Sum of independent increments of lengths $\Delta t_1
     = 0.07$ and $\Delta t_2 = 0.13$ matches a single $\Delta t = 0.20$ draw in
     mean, variance, correlation, and marginal KS distribution.
   - **Zero fraction & all-zero column:** Zero contribution and zero RNG
     advancement.
   - **Zero intensity ($q = 0$):** Exact `1.0` multipliers and zero RNG
     advancement.
   - **Particle & replicate isolation + determinism:** No sharing across
     particles or parallel threads; thread-count invariance; deterministic
     component-order RNG consumption.
   - **Competing exits:** Bounded exits ($\sum \text{exits} \le S_a$) and exact
     conditional Euler-multinomial behavior.
   - **Pooled-vs-subdivided epidemiological regression test:** Split one
     population into identical cohorts sharing one environmental component and
     verify **distributional equivalence** (moments and two-sample KS, not
     seeded trajectory equality, since distinct binomial decompositions consume
     RNG differently) against the pooled single-compartment model.

### 9.3 Parameter-dependent, external-table, inference, and performance tests

6. **Parameter-dependent and external `W`:**
   - Varying $(u, r, q)$ updates simulated correlation structure accurately.
   - `external("W")` bound via `--table` enforces exact non-zero column equality
     (`0.3` == `0.30` accepted; `0.300000000000` vs `0.300000000001` rejected as
     fatal `SimError::Validation`), strict $[0, 1]$ bounds, and row sums within
     `1e-9`.
   - Invalid candidate parameter values (e.g. direct $(u, v)$ with $u + v > 1$,
     negative $q$, or row sum $\ne 1$): refused before step 0 in forward
     simulation and fixed-$\theta$ `bootstrap_filter`; rejected as $-\infty$
     proposal in `pmmh`; assigned zero weight via `DeathMask` in `if2` (with
     persistence across non-assimilating windows, `AllParticlesDead` only when
     every particle dies, and final swarm-mean validation).
7. **Capability refusals:** `gillespie`, `ode`, and `pgas` (both CLI preflight
   and direct Rust `run_pgas` / `log_transition_density_substep` / `pgas_grad`)
   refuse models with `JointGamma`.
8. **Performance regressions:** Benchmark before and after on:
   - a model with no environmental noise (confirm zero staging overhead),
   - an existing independent-noise model (confirm no regression),
   - a three-driver partially correlated model,
   - a larger multi-axis `JointGamma` process (confirm sparse scaling and zero
     per-substep allocation),
   - a parameter-dependent IF2 fit (measure per-window validation/staging cost).
9. **Integration & scientific acceptance tests:**
   - **In-repo CI fixture:** Synthetic 3-age-group measles model exercising
     forward simulation, `camdlc inspect --noise`, `camdl eval --noise`,
     `pfilter --save-paths`, `if2`, `pmmh`, and `pgas` refusal.
   - **Scientific acceptance (London cohort model):** Lift the actual London
     measles cohort model (45 childhood cohorts + adult group consuming 3
     correlated environmental outputs `env[age]`), verifying decoupling of
     population structure from stochastic process structure and exercising the
     full simulation/filtering/fitting stack (evaluating implementation
     correctness separately from single-epidemic correlation identifiability).

---

## 10. Explicit non-goals and deferred follow-ups

The following are deliberately out of scope for this proposal and tracked as
separate follow-ups (none require changing the `JointGamma` sparse component IR
introduced here):

1. **Mixed independent/joint indexing (`env[p in patch, age]`).** Deferred to
   the typed-algebra redesign so binder-vs-axis composition is designed once as
   a general language primitive rather than a noise-only syntax rule.
2. **Automatic independent residuals (`residual = independent`) and crossed
   hierarchical shock syntax (`national + patch + age`).** Deferred as future
   DSL sugar; both will lower directly into `VarianceAllocation::Components`.
3. **Multiple component axes on one allocation table.** Deferred; v1 requires a
   single trailing component axis.
4. **Time-varying intensity $q(t)$ on `JointGamma`.** Deferred; v1 restricts
   joint `intensity` to constants and parameters so intensity and fractions
   validate together once per parameter evaluation.
5. **Dynamic sharing topology.** Parameter-dependent changes in which rows
   consume a component (beyond a shared component's fraction evaluating to exact
   `0.0`) are deferred.
6. **PGAS / NUTS support for `JointGamma`.** Requires augmenting the latent path
   with independent component increments and differentiating their joint density
   with respect to $(q, w_s)$; deferred to a dedicated proposal.
7. **General value-refinement type system.** `VarianceAllocation` validation
   lives in an isolated checked constructor rather than building general
   refinement machinery ahead of the typed-algebra rewrite.
