# Derived compartments

**Design proposal · 17 December 2026 · Status: Implemented (rev 4, IR 0.56)**

## 1. Why a modeler needs this

Compartmental models frequently distinguish between the compartments that belong
to the scientific picture of the disease and the independent state variables the
simulator needs to integrate.

The common case is a single-population model whose total population $N(t)$ is
supplied externally from demographic data — for example, He et al. (2010)
measles (`tests/external/cases/he2010_forward/model.camdl`) or seasonal SEIR
models with externally interpolated population counts. With $S$, $E$ and $I$
tracked explicitly, the recovered and immune class is determined algebraically
as $R(t) = N(t) - S(t) - E(t) - I(t)$.

Today a modeler writing that model in camdl has three unsatisfactory options:

1. **Drop `R` and write an open exit.** Recovery becomes
   `recovery : I --> @ rate`, syntactically identical to mortality
   (`death_I : I --> @ mu * I`). Every diagram and summary produced by
   `camdl render` and `camdl inspect` depicts an SEI model with two exits rather
   than an SEIR model. Adding `let R = pop(t) - S - E - I` documents the
   residual in prose and allows expressions to read it, but leaves transitions,
   diagrams and trajectory outputs showing SEI.
2. **Store `R` and overwrite it with `balance {}` (§13.8).** `balance` keeps a
   stored integer compartment equal to `pop(t) - S - E - I` after each step,
   which requires an extra state slot in every particle and is supported only on
   the chain-binomial backend — ODE and Gillespie refuse the model with a
   capability error (`rust/crates/sim/src/compiled_model.rs:3594`).
3. **Integrate `R` independently.** Adding `I --> R` and `R --> @ mu * R`
   changes the mathematical model whenever $N(t)$ comes from an external
   population series and births are pulsed (for example, September school entry
   raises $S$ while holding $N(t)$ fixed, reducing the implied $R(t)$). It also
   adds a state dimension to every particle filter and ODE solve for a variable
   the dynamics do not independently evolve.

A model file in camdl should serve as a faithful scientific description of the
system without forcing redundant simulator state or backend restrictions. Erlang
staging (`via`) expands one conceptual compartment into multiple computational
state variables; derived compartments are its mirror image — a conceptual
compartment that requires no independent computational state.

**Scope of v1.** Version 1 supports **scalar** derived compartments (matching
`balance {}`, which is also scalar-only). This covers single-population models
(such as London measles) and stratified models with an aggregate residual
compartment (for example, age-stratified $S, E, I$ with one aggregate $R$).
Indexed derived compartments (`R[p in patch] : derived = pop[p](t) - ...`) for
multi-patch models are deferred to a follow-up stage (§8).

## 2. Proposed syntax

Extend `compartments { ... }` with a `: derived = expr` declaration form,
alongside the existing `: integer` (default) and `: real` forms
(`ocaml/lib/compiler/parser.mly:774-783`):

```camdl
compartments {
  S, E, I,
  #' Recovered and immune: population outside S, E and I.
  #' @symbol R
  R : derived = pop(t) - S - E - I
}

transitions {
  infection   : S --> E @ beta * S * (I + iota) / pop(t)
  progression : E --> I @ E / D_E
  recovery    : I --> R @ I / D_I
  death[c in compartments] : c --> @ mu * c
}
```

Vaccination campaigns that transfer individuals into `R` work naturally with the
same syntax as ordinary compartments:

```camdl
interventions {
  sia : transfer(fraction = coverage, from = S, to = R) at [180 'days]
}
```

This matches camdl's existing punctuation conventions:

- `:` declares the compartment's kind (`W : real`, `R : derived`).
- `=` defines its algebraic value, as in `let` and `balance`.
- `-->` expresses population movement (`I --> R` reads as recovery, distinct
  from `I -->` for mortality).
- `@` gives the total propensity.

### Grammar and lexer details

- `compartments` is the sole comma-separated block in camdl
  (`ocaml/lib/compiler/parser.mly:758-783`). Top-level commas separate
  compartment declarations; commas inside function calls in `expr` (such as
  `cond(...)` or `max(...)`) are parenthesised, so `expr` terminates cleanly at
  a top-level `,` or `}`.
- `derived` is not used as an identifier in any `.camdl` file in the repository
  (verified across `ocaml/`, `tests/` and `examples/`). Adding a `DERIVED` token
  in `ocaml/lib/compiler/lexer.mll` matches `REAL` and `INTEGER`
  (`lexer.mll:97-98`).
- The parser splits compartment declarations at the parser boundary into
  ordinary simulated compartments (`comp_decls`) and derived compartments
  (`derived_decls`), rather than adding a variant to `Ast.compartment_kind`
  (§7.1). Menhir must confirm zero shift/reduce conflicts between `expr` in a
  derived compartment and the missing-comma recovery rule in `compartment_tail`
  (`parser.mly:770`).

## 3. Semantics and lowering

Following camdl's pattern of lowering high-level constructs into minimal runtime
primitives while retaining the declared structure for inspection and rendering,
the compiler lowers:

```camdl
compartments {
  S, E, I,
  R : derived = pop(t) - S - E - I
}
transitions {
  recovery : I --> R @ I / D_I
}
```

into the computational equivalent of:

```camdl
compartments { S, E, I }
let R : count = pop(t) - S - E - I
transitions {
  recovery : I --> @ I / D_I
}
```

while preserving `R : derived = ...` and the conceptual destination `I --> R` in
the declared model representation (`ocaml/lib/ir/declared.ml`), `camdl
render`
and `camdl inspect`.

### Property summary

| Property                                                      | Ordinary compartment (`S`, `W : real`)  | Derived compartment (`R : derived = expr`) |
| ------------------------------------------------------------- | --------------------------------------- | ------------------------------------------ |
| Population-valued (dim `P`)                                   | Yes (`real` uses inferred/declared dim) | Yes (dim `P`, evaluated as real `f64`)     |
| Occupies simulator / particle state                           | Yes                                     | No                                         |
| Independent integer-state semantics                           | Yes (for `: integer`)                   | No (never rounded or clamped)              |
| Assignable in `init {}` (LHS)                                 | Yes (or defaults to 0)                  | No (refused)                               |
| Readable in `init {}` (RHS), rates, obs, `quantities`         | Yes                                     | Yes (follows §25.1 lowering)               |
| Valid transition / `transfer` destination (`--> R`, `to = R`) | Yes                                     | Yes, when stoichiometrically consistent    |
| Valid transition / `transfer` source (`R -->`, `from = R`)    | Yes                                     | No in v1 (refused)                         |
| Included in `c in compartments` and bare `stratify(by = D)`   | Simulated compartments only             | No (excluded by construction)              |
| Visible in `render` and `inspect`                             | Yes (solid node / ODE term)             | Yes (dashed node / algebraic eq.)          |
| Works on ODE, chain-binomial, Gillespie                       | Yes                                     | Yes                                        |
| Reported in outputs                                           | Yes (`traj.tsv`)                        | Yes (see §4)                               |

### Checked destination annotations and stoichiometric consistency

Stripping derived destinations unconditionally would let a model declare flows
that contradict the algebraic formula (for example, `I --> E + R` with
`R = N - S - E - I` leaves `R` unchanged while claiming one individual enters
`R`), making generated diagrams actively misleading.

Let $x$ be the vector of independently simulated compartments, $\nu_j$ the
compiled stoichiometry of expanded transition $j$ (or the unit change of a
`transfer` action), and $R = f(x, t)$ a derived compartment. When transition $j$
declares $m_R$ individuals entering $R$ (typically $m_R = 1$), the algebraic
change induced by firing transition $j$ must equal the declared inflow:

$$f(x + \nu_j, t) - f(x, t) = m_R.$$

In v1, any derived compartment named as a transition or `transfer` destination
must be **affine in the simulated state**:

$$R = b(t, \theta) + a^\top x$$

where $b(t, \theta)$ does not depend on any simulated compartment and $a$ is a
vector of constant coefficients. The compiler runs a conservative, sound
recursive static analysis over the expanded IR expression — following
`BindingRef` and supporting `+`, `-`, unary `-`, and multiplication or division
by compile-time constants (running after Erlang `via` staging, where a staged
compartment `E` has already expanded to `E_s1 + E_s2 + E_s3`) — so equivalent
forms such as `N - S - E - I`, `N - (S + E + I)` and `N - total_infected - S`
all pass. It does not use numerical sampling and does not attempt general
symbolic algebra; if it cannot prove affinity and $a^\top \nu_j = m_R$ for every
expanded transition $j$ (each branch and stratum) and every
`transfer(..., to = R)` (each source cell of a `GroupedTransfer`), it refuses
the destination annotation with a diagnostic naming the mismatch or non-affine
subexpression.

For `R : derived = pop(t) - S - E - I`, $a_S = a_E = a_I = -1$:

| Declared transition / action               | Compiled $\nu_j$           | Algebraic change $a^\top \nu_j$ | Valid destination?                      |
| ------------------------------------------ | -------------------------- | ------------------------------: | --------------------------------------- |
| `I --> R`                                  | $\nu_I = -1$               |                            $+1$ | Yes                                     |
| `transfer(fraction = f, from = S, to = R)` | $\nu_S = -1$               |                            $+1$ | Yes                                     |
| `I --> E + R`                              | $\nu_I = -1,\; \nu_E = +1$ |                             $0$ | Refused (declared $+1$, algebraic $0$)  |
| `--> R`                                    | $\nu = 0$                  |                             $0$ | Refused (declared $+1$, algebraic $0$)  |
| `S + I --> R`                              | $\nu_S = -1,\; \nu_I = -1$ |                            $+2$ | Refused (declared $+1$, algebraic $+2$) |

A derived compartment whose formula is non-linear in $x$ is still allowed as a
read-only derived compartment, but cannot be used as a transition or `transfer`
destination in v1 (refused with a diagnostic naming the non-affine dependency).

**What this check does and does not certify.** `--> R` is a **stoichiometrically
checked destination annotation**: it rules out declared flows that contradict
the algebra, but it does **not** make the flow diagram an exhaustive accounting
of everything that changes $R$. Under `R = pop(t) - S - E - I`, any unlabelled
exit (`death_I : I -->`) also has $a^\top \nu = +1$ in the compiled model, with
population loss carried only by `pop(t)`, and pulsed school entry into $S$
decreases $R$ without an explicit edge out of $R$. This is inherent to an
exogenous-population residual (identical to `balance {}` today). `camdl render`
makes that explicit by noting beside the algebraic equation that $R$ is
determined by its formula and absorbs unlabelled exits and demographic changes
(§5).

### Detailed rules (v1)

1. **Simulated state exclusion by construction.** Derived compartments are
   stored in a separate compiler list (`derived_decls`), not in `ctx.comp_decls`
   (§7.1). They never enter `Ir.model.compartments`, `CompiledModel` state
   vectors (`int_s`, `real_s`), particle filter memory, ODE state dimension, or
   exported/restarted model state. No DAE solver is needed.
2. **Expression lowering and autodiff (following spec §25.1).** In camdl,
   `Autodiff` differentiates an `Ir.BindingRef` to **zero** with respect to
   parameters, and `validate.ml` enforces `ParamInBinding`
   (`ocaml/lib/compiler/expander.ml:98-101, 4634-4646`). Lowering a
   parameter-reading derived formula into `Ir.model.bindings` would either trip
   `ParamInBinding` or produce silent zero parameter gradients in `nl-lbfgs` and
   PGAS NUTS. Derived compartments therefore follow the exact §25.1 rule used
   for `let`:
   - If the expanded formula is **parameter-free** (e.g. `pop(t) - S - E - I`
     where `pop(t)` reads only data), lower it once into `Ir.model.bindings` and
     resolve references to `R` in rates, observations (`projected = R`), `init`
     RHS expressions and `quantities` as `BindingRef "R"`.
   - If the expanded formula **reads any parameter** (directly, e.g.
     `N0 - S - I`, or transitively through a parametric forcing or table),
     **inline** the expanded expression at each use so `Autodiff` differentiates
     through the parameter references exactly and `ParamInBinding` is preserved.
     Name collisions with simulated compartments, parameters, constants or `let`
     bindings are refused as duplicate declarations.
3. **Transition and `transfer` destinations.** Once stoichiometric consistency
   passes for every expanded transition $j$ targeting `R`, `R` is omitted from
   the compiled transition's `stoichiometry` (`[("I", -1)]`), while
   `incidence(recovery)` continues to count every firing identically. Likewise,
   for `transfer(fraction = f, from = S, to = R)` (or `count = n`, including
   `GroupedTransfer` from a staged source), once the affine check passes
   ($a_{\text{src}} = -1$), the compiled IR action strips the destination
   (`dst = None` on `FractionTransfer`, `AbsoluteTransfer` and `GroupedTransfer`
   pairs), so `rust/crates/sim/src/effects.rs` drains `src` without writing to a
   destination slot. The declared model keeps `to = R` for rendering and
   inspection.
4. **Transition and `transfer` sources refused in v1.** A transition with a
   derived compartment as a source (`R --> E @ rate`) or a transfer with
   `from = R` is refused at compile time. On stochastic backends a true outflow
   from `R` must respect the available count in `R` when drawing transitions or
   clamping transfers. Supporting derived sources requires explicit stochastic
   sampling semantics and is deferred.
5. **Consistent meaning of "every compartment" (`c in compartments` and
   `stratify`).** Both `c in compartments` (`IComp`) and unrestricted
   `stratify(by = dim)` mean **every simulated compartment** (and
   `c in
   compartments` continues to iterate over simulated `Integer`
   compartments only, excluding `Real` and derived compartments). This follows
   by construction from keeping `derived_decls` out of `ctx.comp_decls`: adding
   a derived `R` does not force rewriting every `stratify(by = dim)` line in a
   model. Naming a derived compartment explicitly in
   `stratify(by = dim, only = [..., R])` is refused in v1 with a message noting
   that indexed derived compartments are deferred. With age-stratified simulated
   compartments, bare `S` already denotes the total across `age` (spec §8.1), so
   an aggregate derived compartment reads cleanly as:

   ```camdl
   compartments {
     S, E, I,
     R : derived = pop(t) - S - E - I
   }
   dimensions { age = [child, adult] }
   stratify(by = age)
   ```

6. **Dimension checking and acyclicity.** `ocaml/lib/ir/dimcheck.ml` checks that
   every derived compartment's defining expression has population dimension `P`
   (same check as `balance`, `E305` or a dedicated diagnostic) and assigns
   dimension `P` to every read of the compartment. Circular definitions
   (directly `R : derived = N - R`, or mutually through another derived
   compartment or `let`) are refused at compile time.
7. **`init {}` semantics.** Assigning or drawing an initial condition for a
   derived compartment (`init { R = ... }` or `init { R ~ ... }`) is refused at
   compile time. Reading a derived compartment on the RHS of another
   compartment's `init {}` entry is allowed (spec §15.1 evaluates init
   expressions at `t_start`, and `init_order::topo` already detects and refuses
   any cycle such as `S` reading `R` when `R` reads `S`).
8. **Other prohibited sites (compile-time errors).** A derived compartment
   cannot:
   - appear as the LHS of an `ode {}` equation;
   - be the target of a `balance {}` block;
   - be mutated by `set(R, ...)` or `add(R, ...)`;
   - carry a `via` staged-residence law.

### Scientific clarity on exogenous population models

In a model such as London measles where $N(t) = \text{pop}(t)$ is externally
supplied and school entry is pulsed into $S$, the algebraic residual

$$R(t) = N(t) - S(t) - E(t) - I(t)$$

is not identical to integrating an independent ODE $\dot R = I / D_I - \mu R$: a
September intake raises $S$ at fixed $N(t)$, so the implied $R(t)$ drops without
any biological transition out of $R$.

This proposal treats that distinction as a feature to surface, not hide:

- The model source writes the algebraic equation directly beside `R`.
- `camdl render` displays $R(t) = \text{pop}(t) - S - E - I$ as an algebraic
  definition rather than synthesizing a false $\dot R = I / D_I$ equation, and
  notes that unlabelled exits and exogenous population changes affect `R`
  through the formula.
- The flow graph draws `R` with a dashed border so readers see both the checked
  epidemiological flow (`I --> R`) and its algebraic status.

## 4. Runtime output and negativity diagnostics

Because a derived compartment is absent from `Ir.model.compartments`, the
simulator's hot loop (substeps, Gillespie propensities, particle filter
propagation) carries zero extra state.

1. **IR representation (`ir/VERSION` 0.55 → 0.56).** Per repository policy, the
   schema bump and golden regeneration land together in one commit with no
   legacy fallback:
   - **`declared` section (`ocaml/lib/ir/declared.ml`)**: records derived
     compartments with their source expression and retains conceptual `to = R` /
     `--> R` destinations on transitions and transfers for stored-model
     documentation and inspection.
   - **Compiled `Ir.model.derived_compartments`**: each entry carries
     `{ dc_name : string; dc_expr : Ir.expr }`. When the formula is
     parameter-free and hoisted into `Ir.model.bindings` (§3 rule 2), `dc_expr`
     is simply `BindingRef "R"` (single authoritative expression, zero
     duplication); when the formula reads a parameter and cannot live in
     `Ir.model.bindings`, `dc_expr` holds the lowered expression directly.
   - **Action destinations (`ir.ml`, `rust/crates/ir`)**: `dst` on
     `FractionTransfer`, `AbsoluteTransfer` and `GroupedTransfer` pairs becomes
     `Option<String>` so a verified transfer into a derived compartment drains
     its source cleanly without a dummy compartment.
2. **Real-valued evaluation and trajectory columns.** A derived compartment has
   dimension `P` but evaluates as a real number (`f64`), even on stochastic
   backends (for instance, interpolated demographic data can give
   `pop(t) = 3,241,501.7` while `S`, `E`, `I` are integers). Derived values are
   never rounded or clamped and carry no independent integer-state semantics. At
   each recorded output time (not internal substeps or particle-filter steps),
   `simulate` evaluates each derived compartment's compiled expression against
   the recorded state, parameters and forcings at time $t$ and emits a column
   named after the compartment alongside the simulated compartments across ODE,
   chain-binomial and Gillespie. `--columns`
   (`rust/crates/cli/src/util.rs:4192`) accepts derived compartment names on
   equal footing with simulated columns. State export and restart ignore derived
   compartments because they are never part of the independent state vector.
   (Output contract settled: derived compartments are included in diagrams,
   equations, `traj.tsv` and `--columns`, and excluded from particle state
   export, ODE integration state and restart state.)
3. **Sampled negativity and non-finite diagnostics.** If a derived compartment
   evaluates to `< 0` or a non-finite value (`NaN`, `±inf`) at any recorded
   output time (including `t_start`), `simulate` records a non-fatal diagnostic
   naming the compartment, the first offending output time and the minimum (or
   non-finite) observed value, without clamping. Two limitations are explicit in
   the specification:
   - Negativity checks are sampled at recorded output times only and do not
     prove that the derived compartment remained non-negative at intermediate
     substeps.
   - During inference (PF, IF2, PMMH, PGAS, NLopt), output-only derived
     compartments are not evaluated per step; if a derived compartment is read
     by a rate expression and goes negative while still producing a valid
     positive propensity, ordinary rate checks will not catch that
     inconsistency.

## 5. Rendering and inspection

### `camdl render`

- **`--format graph` (`ocaml/lib/compiler/latex.ml:785-822, 1029-1055`).**
  Extend `g_node` with a `kind` field (`"integer" | "real" | "derived"`) in the
  emitted JSON (`{"id": "R", "label": "R", "kind": "derived"}`). Diagram
  renderers draw `"derived"` nodes with dashed borders. Transition edges
  (`mg_edges`) keep `ge_to = Some "R"` because `render` reads the pre-expansion
  AST.
- **`--format document` and `--format json` (`latex.ml:575-765`).**
  `rendered_model` lists `R` in the states/compartments section marked as
  derived, keeps `I \to R` in the transition table, and emits the algebraic
  equation $R(t) = \text{pop}(t) - S - E - I$ in the dynamics section instead of
  an ODE $\dot R = \dots$ (skipping derived compartments when deriving $\dot X$
  from transition stoichiometry), with a short note that `R` is determined by
  its algebraic expression and also absorbs unlabelled exits and exogenous
  population changes.

### `camdl inspect`

- **`--compartments` (`ocaml/lib/compiler/inspect.ml`).** Show simulated
  compartments and derived compartments clearly, printing each derived
  compartment's formula and `#'` doc comment and summarizing counts separately
  (for example, `3 simulated compartments, 1 derived`).
- **`--summary`.** Report derived compartments alongside simulated ones without
  inflating the simulated state count.
- **`--transitions`.** Show the declared destination (`I --> R`) with a note
  that `R` is derived (no stoichiometry entry).

## 6. Relationship to `let`, `balance` and `quantities`

| Construct               | Scope / role                                                        | Backends            | Transition / `transfer` endpoint?    | Output column?       | State slot? |
| ----------------------- | ------------------------------------------------------------------- | ------------------- | ------------------------------------ | -------------------- | ----------- |
| Ordinary compartment    | Simulated population or real state                                  | All                 | Source & destination                 | Yes (`traj.tsv`)     | Yes         |
| **Derived compartment** | Conceptual compartment defined algebraically (`dim P`, real-valued) | All                 | Destination (affine, consistent, v1) | Yes (at output rows) | No          |
| `let`                   | Named intermediate expression (any dim)                             | All                 | No                                   | No                   | No          |
| `balance {}`            | Post-step overwrite of a stored integer compartment                 | Chain-binomial only | Source & destination                 | Yes (`traj.tsv`)     | Yes         |
| `quantities {}`         | Derived scalar/series summaries computed post-trajectory            | All                 | No                                   | Separate table       | No          |

`balance {}` is left untouched for existing chain-binomial models that require a
stored balanced compartment (including as a transition source).

**Migrating `he2010_forward` from `balance {}` to `: derived = ...`.** The
existing He et al. fixture (`tests/external/cases/he2010_forward/model.camdl`)
declares `death_R : R --> @ mu * R` (line 98) and `init { R = N0 - ... }`, even
though `balance` overwrites `R` at every step and no other rate reads `R`.
Migrating such a model to `R : derived = pop(t) - S - E - I` requires deleting
both `death_R` and `init { R = ... }`: the `flow_death_R` column disappears and
`R(t_start)` becomes `pop(t_start) - S - E - I` instead of the `N0`-based
initial value. Mathematically, the marginal stochastic process over `S`, `E`,
`I` and all likelihoods is unchanged, though same-seed stochastic trajectories
and particle-filter likelihood estimates can differ numerically because the
simulator no longer consumes RNG draws for `death_R` (so the manually reduced
SEI model is the bit-identical oracle and the older `balance` model is a
distributional oracle). Removing `balance` lifts the balance-only backend
restriction, though `he2010_forward` itself still uses `overdispersed(...)`,
which remains chain-binomial only.

## 7. Implementation plan and verification

Implementation proceeds in two clean stages (both part of this feature,
separated to keep review and bisection simple):

- **Stage 1 (core derived compartments, IR 0.56):** parser/AST split, lowering
  (§25.1), affine stoichiometric consistency for transitions, `declared`, IR
  `derived_compartments` + golden regeneration, `render`/`inspect`, `traj.tsv`
  output + `--columns` + sampled negativity/non-finite diagnostics.
- **Stage 2 (derived transfer destinations):** `transfer(..., to = R)` (and
  `GroupedTransfer` from staged or stratified sources into an aggregate derived
  compartment) using the same affine checker and `dst: Option<String>` in IR and
  `rust/crates/sim/src/effects.rs`.

1. **Compiler front end & IR (OCaml, IR 0.56).**
   - `ast.ml`, `parser.mly`, `lexer.mll`: add a `DERIVED` token and parse
     `name : derived = expr` into a separate `derived_decls` list
     (`{ dname; dexpr; ddoc; dloc; dspan }`), leaving `compartment_kind`
     (`Integer | Real`) and `comp_decls` untouched so simulated-compartment
     consumers (`expand_compartments`, `IComp`, bare `stratify`, `via`) exclude
     derived compartments by construction. Verify zero Menhir shift/reduce
     conflicts with `compartment_tail`.
   - `expander.ml`: lower derived formulas following §25.1 (hoist to
     `Ir.model.bindings` and emit `dc_expr = BindingRef name` when
     parameter-free; inline at uses and store the lowered expression in
     `dc_expr` when parameter-reading); strip verified derived destinations from
     transition stoichiometry and from `transfer(..., to = R)` actions
     (`dst = None`); refuse derived sources (`R -->`, `from = R`), `init` LHS,
     `ode` LHS, `balance`, `set`/`add`, `via`, `stratify(..., only = [..., R])`,
     duplicate names and cycles.
   - `expander.ml` / `validate.ml`: implement recursive affine extraction
     (`affine_in_state`, following `BindingRef`, run after Erlang `via` staging)
     and enforce $a^\top \nu_j = m_R$ on every expanded transition $j$ and every
     `transfer(..., to = R)` action (each cell of a `GroupedTransfer`).
   - `dimcheck.ml`: enforce dimension `P` on derived formulas and propagate `P`
     to reads.
   - `declared.ml` & `declared_emit.ml`: preserve derived compartments, source
     expressions and conceptual transition / transfer destinations in the
     declared section.
   - `ir.ml`, `serde.ml`, `ir/VERSION` (`0.56`), Rust `crates/ir`: add
     `derived_compartments` (`dc_name`, `dc_expr`), make transfer `dst`
     `Option<String>`, and regenerate goldens in one commit.
2. **Rendering and inspection (OCaml).**
   - `latex.ml`: add `kind` to `g_node`, emit algebraic equation plus
     exogenous-residual note instead of $\dot R$ in `rm_dynamics`, preserve
     `I --> R` in `rm_transitions`.
   - `inspect.ml`: display derived compartments in `--summary`, `--compartments`
     and `--transitions`.
3. **Runtime transfers, output, `--columns` and negativity reporting (Rust).**
   - `rust/crates/sim/src/effects.rs`: handle `dst: None` on `FractionTransfer`,
     `AbsoluteTransfer` and `GroupedTransfer` across ODE (including sensitivity
     gradients), chain-binomial and Gillespie.
   - Resolve `derived_compartments` in `CompiledModel` (zero hot-loop cost when
     unread by rates, never part of `int_s`/`real_s` or state export/restart);
     evaluate as `f64` (no rounding or clamping) at output rows across ODE,
     chain-binomial and Gillespie; wire `--columns` validation and non-fatal
     sampled negativity diagnostics.
4. **Verification suite.**
   - **Equivalence oracle**: compile a model with
     `R : derived = pop(t) - S - E - I` and `I --> R` alongside the manually
     reduced SEI model (`I -->`, `let R = pop(t) - S - E - I`) and assert
     bit-identical **shared trajectory columns**, transition flows,
     log-likelihoods (same seeds on chain-binomial and Gillespie; ODE) and
     parameter gradients (`nl-lbfgs` and PGAS/NUTS), plus an IR-level assertion
     that `model.compartments.len()` is unchanged.
   - **Direct and indirect parameter-sensitivity autodiff gate**: test both (i)
     direct parameter dependence (`R : derived = N0 - S - I` with `N0`
     estimated, inlined per §25.1) and (ii) indirect state dependence
     (`R : derived = N - S - I` with `N` fixed, hoisted to `BindingRef`, where
     $dR/d\theta = -dS/d\theta - dI/d\theta$ through the ODE state), each used
     both in a transition rate and in an observation projection, asserting
     `validate.ml` (`ParamInBinding`) passes and `nl-lbfgs` / PGAS NUTS
     parameter gradients match central finite differences.
   - **Stoichiometric consistency & transfers**: refuse `I --> E + R`, `--> R`,
     `S + I --> R` and non-affine derived destinations; validate branching and
     multi-product transitions per expanded transition; verify incoming
     transitions from Erlang-staged (`via`) compartments pass after staging;
     verify `transfer(fraction = f, from = S, to = R)` (including
     `GroupedTransfer` from a staged source) passes and matches draining `S`
     across ODE, chain-binomial and Gillespie.
   - **Compiler diagnostics**: unit tests for every prohibited site (source
     transition, `from = R`, `init` LHS, `ode`, `balance`, `set`/`add`, `via`,
     `stratify(..., only = [R])`, dimension mismatch, circular definition,
     circular `init` RHS).
   - **Observations, `init` RHS, CLI output & state**: verify `projected = R`
     works in stock observations, valid non-circular `init` RHS reads `R` at
     `t_start`, `--columns R,S,I` selects derived columns cleanly, state export
     and restart never treat `R` as independent state, fractional, negative and
     non-finite (`NaN`/`±inf`) derived values are neither rounded nor clamped
     and trigger the sampled diagnostic, and cycles hidden behind both derived
     compartments and ordinary `let` bindings in `init` are refused.
   - **Render & inspect**: verify `--format graph` marks `R` as `"derived"` with
     edge `I -> R`, `--format document`/`json` emits the algebraic equation
     without $\dot R$, and `inspect --compartments` reports simulated and
     derived counts separately.
   - **Documentation**: update `docs/camdl-language-spec.md` (§3, §13.1, §13.8,
     grammar), `docs/dsl-cheatsheet.md`, and `docs/agents.md`.

## 8. Deferred work

- **Derived compartments as transition or `transfer` sources (`R --> E @ rate`,
  `from = R`).** Requires specifying stochastic count-capping and competing-exit
  semantics on chain-binomial and Gillespie backends when the source is an
  algebraic residual rather than a stored integer.
- **Indexed / stratified derived compartments (`R[a in age] : derived = ...`).**
  Requires stratum-indexed formula syntax and per-stratum expansion, cleanly
  additive on top of the scalar design.
- **Replacing `balance {}`.** `balance {}` remains supported for chain-binomial
  models that need an overwritten stored state variable.
