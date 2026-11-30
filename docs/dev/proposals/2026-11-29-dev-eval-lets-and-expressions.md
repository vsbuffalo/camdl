# `eval`: lets, inline expressions and state-free quantities on a time grid

Status: Accepted

Supersedes: gh#1292 (lets in the declared section). Amends: `docs/debugging.md`
("What's Evaluable", "What's NOT Evaluable"), `docs/commands.md` (the `dev eval`
row) and `ir/schema.json`.

## Problem

`camdl dev eval MODEL --params P --expr NAME --from A --to B --every H` writes a
TSV with a `t` column and one column per name, holding a forcing's or a
parameter's value at each time of the grid. It runs no simulation: it builds the
compiled model, sets every compartment to zero and calls the propensity
evaluator (`sim::propensity::eval_expr`) at each `t`.

A model's derived terms are mostly written as `let` bindings, and `dev eval`
refuses every one of them. The compiler substitutes a let's body into each
expression that uses it, either textually (inlined) or as a shared binding the
IR lists under a generated name (hoisted, for a let that reads no parameter), so
the compiled model has no expression filed under the let's name. Two lets from
the London measles models show the cost:

```camdl
let seas = if in_term > 0.5 then 1.0 + amplitude * 0.2411 / 0.7589 else 1.0 - amplitude
let summer_factor = 1.0 - summer_red * summer_hol(t)
```

Both read only `t`, parameters and forcings, so each has a value at every time
that does not depend on a simulation. A downstream figure that plots them today
copies the formula into Python by hand, so when the model changes the figure
keeps the old formula and nothing reports the difference.

`dev eval` also accepts no inline expression
(`--expr '1 - summer_red*summer_hol'` is "unknown expression"), and it does not
evaluate a `quantities {}` entry, although a series quantity that reads no
compartment is a curve over time of exactly this kind.

The command writes every value with `{:.6}` (`rust/crates/cli/src/eval.rs`), six
fixed decimal places. A rate of `3e-8` per day is written `0.000000`. Downstream
analysis that reads the TSV loses the value without any error.

## Design

### Where each piece lives

The compiler owns parsing, name scope, dimension checking and lowering. The
runtime has no parser for model source and must not acquire one. So every
expression `eval` evaluates is lowered by `camdlc`, and the CLI only evaluates
lowered `ir::Expr` values.

```
.camdl ──camdlc──▶ IR JSON ──▶ ir::Model { lets, quantities, … } ──eval──▶ TSV
          ▲                                  │
          └── --define 'NAME = EXPR' ...     └── ReadsRunState ⇒ refusal
```

gh#1292 proposed storing each lowered let in the envelope's `declared` section.
That section's types live in the `declared` crate, which depends on no other
workspace crate so that a reader of a published declared-model document never
needs `ir`; `ir` depends on `declared`. An `ir::Expr` there would make the
dependency cyclic, and storing it as untyped JSON would bypass both the schema
and the type. The lowered lets are therefore a field of `ir::Model`, following
`Model.quantities`: carried in the IR, outside the model hash and outside every
stored part a result depends on.

### Types

`rust/crates/ir/src/model.rs` (and the mirror in `ocaml/lib/ir/ir.ml`,
`serde.ml`, `ir/schema.json`):

```rust
pub struct Model {
    // … existing fields …
    /// Every `let` of the model, and every `--define` of the compile, lowered
    /// on its own. Reporting only: neither the model hash nor any stored part
    /// covers it, so adding, editing or removing a let's entry changes no
    /// model identity. Omitted when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lets: Vec<LetEntry>,
}

/// One `let`, or one cell of an indexed `let`, by the name `eval` accepts.
pub struct LetEntry {
    /// The let's name, or for an indexed let the cell's name formed as the
    /// compiler forms a hoisted binding's (`N_young`).
    pub name: String,
    pub lowering: LetLowering,
}

/// What the compiler could make of a let on its own. Externally tagged.
pub enum LetLowering {
    /// The let's body with every nested let inlined: no `BindingRef` and no
    /// `PerEvalRef`, before constant folding and loop-invariant hoisting.
    Lowered { expr: Expr },
    /// A shaped let (a literal with declared dimensions) is a table of
    /// values, not a curve; `dims` are its declared dimensions.
    Shaped { dims: Vec<String> },
    /// An indexed let whose body reads an index variable bound neither by
    /// its own binders nor by an enclosing `sum`, such as `b` in
    /// `let w[a in age] = beta * C_age[a, b]`. Its value is defined only
    /// inside a transition that binds `index`.
    DependsOnUseSite { index: String },
    /// The body does not resolve on its own; `message` is the diagnostic the
    /// resolution recorded. A let the model never uses is never resolved by
    /// the compile, so its errors surface only here.
    Unlowerable { message: String },
}
```

The compiler records only what it alone can decide (scope, index binding,
shape). Whether a `Lowered` expression reads anything a simulation has to supply
is decided on the Rust side, by one function used for lets and quantities alike
(below), so there is one authority for that classification.

Every let of the model has exactly one entry per name (one per cell for an
indexed let). The enum replaces the two partial checks `eval.rs` makes today:
`declared_lets`, which reads the raw IR JSON for a let's name and source line,
and `references_compartments`, which treats every `BindingRef` as reading state.
The second is wrong for a hoisted let that reads only `t`, such as
`let doy = mod(t, 365.0 'days) / (1.0 'days)`; it does not misfire today only
because `eval` never resolves a name to a let. Both are deleted.

A model's lets carry no dimension. The dimension checker
(`Dimcheck.check_model`, `ocaml/lib/ir/dimcheck.ml`) is one constraint solve
over the whole model, and a let enters it only through its use sites. Adding
every let to the solve would refuse models that compile today: an unused
`let bad = beta + 1.0 'days` is accepted now, and would become a dimension
error. A used let's dimension is already checked where it is used. `--define`
expressions are dimension-checked; see below.

### The compiler: standalone lowering

In `Expander.expand_detail`, as its last step (after `flush_site_tallies`, so no
per-site check count can be disturbed), each let in `ctx.let_bindings` is
lowered on its own:

1. Classify a shaped let as `Shaped`. For an indexed let, find an index variable
   in its body bound neither by its own binders nor by an enclosing `sum`; if
   there is one, the let is `DependsOnUseSite`. This is the free-variable half
   of `free_index_var_clean`, factored out so the two agree;
   `free_index_var_clean`'s conservative rejection of literal levels in index
   position is not part of it.
2. Otherwise save the state `resolve_expr` writes. The list fields
   `hoisted_rev`, `typed_let_uses`, `prior_sources` and `reads` are saved by
   value. The hash tables `hoisted_tbl`, `typed_let_seen`,
   `reported_undeclared_dims` and `lowered` are copied with `Hashtbl.copy` and
   restored in place, since other code holds the table itself. The diagnostics
   are saved as the `diags` field of `ctx.diags`, not the handle.
3. With `suppress_hoist = true`, resolve the body (for an indexed let, once per
   cell of `cartesian_product lb.lindices`, with the binders bound). Both sites
   that register a hoisted binding are guarded by `suppress_hoist`, so every
   nested let is inlined and the result reads no binding.
4. If the resolution recorded an error diagnostic, or raised an exception, the
   entry is `Unlowerable` with the diagnostic's message; otherwise `Lowered`.
5. Restore the saved fields.

The model's `bindings`, `transitions` and every other field are identical with
and without this step. Its executable form is test 6 below.

`Lowered` is the unfolded expression. Constant folding and loop-invariant
hoisting do not visit `Model.lets` (they skip quantities in the same way,
`compiler.ml`), and `eval_expr` evaluates unfolded nodes. The simulator
evaluates the folded copy, so the two can differ by floating-point
reassociation, never by value; the tests below name that tolerance.

### `--define`: inline expressions

`camdlc FILE.camdl --define 'NAME = EXPR'`, repeatable, adds a definition to the
compile. The parser has one start symbol, `file`, so `camdlc` prepends `let` to
the argument, parses it with `file`, and requires the result to be exactly one
let declaration. Anything else (`--define 'x = 1 compartments { … }'` parses as
two declarations) is refused. An indexed or shaped `--define` is refused: a
define names one curve.

The definition's body is resolved in the model's scope (parameters, forcings,
tables, constants, the model's lets, `t`, unit literals) with hoisting
suppressed and the resolver's state restored afterwards, as in the standalone
pass above, and appears only in `Model.lets`: never in the declared section, the
transitions or the source. The body is resolved directly rather than through a
reference to the define's name, because a typed define with a constant body
(`'k : rate = 0.3'`) would otherwise resolve to a reference to a model constant
that the model does not have. A define therefore reads the model's names and not
other defines.

Unlike a model's let, a `--define` is dimension-checked, because its author
wrote it in order to read its value. Each define is passed to
`Dimcheck.check_model` as one more site, as the typed lets are (`~typed_lets`),
with strength `Binding`: with no annotation the site's obligation is only that
the expression is dimensionally consistent; with `--define 'f : rate = …'` it
must also have the declared kind (E318). A define can therefore fix a
parameter's inferred dimension within that one compile. That compile is read
only by `eval` and never stored, so no stored dimension changes.

Refused with a diagnostic:

- a `NAME` that is already a name in the model, by the existing collision
  diagnostic E278;
- an argument that is not exactly one scalar let, by a new code catalogued in
  `docs/dev/warning-catalog.md`;
- an expression that does not resolve, or fails the dimension check, with the
  compiler's own diagnostic.

A parse or resolution diagnostic in a define is rendered against the define's
own text, `let NAME = EXPR`, with the caret under the offending span, not
against the model file: the define's source locations are offsets into that
text. A dimension diagnostic names the define (`--define 'z'`) and carries no
caret, since the dimension checker reports by subject, not by position.

The CLI flag is `camdl dev eval … --define 'NAME = EXPR'`, repeatable. It is a
flag separate from `--expr`, which keeps its meaning (a comma-separated list of
names), because a comma inside an expression (`f(rate = x, scale = y)`) would
otherwise split it. The CLI passes each `--define` to `run_camdlc_compile` as an
explicit argument, not through `CompileSettings`, which carries settings that
enter identity. `eval` compiles through `run_camdlc_compile` directly, not
through the IR cache, so a define cannot reach a cached IR. A `--define` with an
`.ir.json` model is refused: there is no source to parse it against.

Output columns are the `--expr` names in order, then the `--define` names in
order.

### Rust: one classifier for what a simulation supplies

`ir::expr` gains

```rust
/// The first leaf of `expr` whose value only a running simulation supplies,
/// following `BindingRef` and `PerEvalRef` into the bodies in `bindings` and
/// `per_eval`. `None` when `expr` is a function of `t`, parameters, forcings,
/// tables and constants alone.
pub fn run_state_read(expr: &Expr, bindings: &[Binding], per_eval: &[Binding])
    -> Option<RunStateRead>;

pub enum RunStateRead {
    Compartment(String),
    StepSize,         // `dt`
    Projected,        // `projected`
    ObservedColumn(String),
    ObservationAnchor,
}
```

The match is exhaustive over `Expr`, with no wildcard arm, so a new expression
node must be classified to compile. `eval` uses it for a let's `Lowered`
expression and for a quantity's state expression. It is written over `ir::Expr`
because that is what `eval` holds.

The classification is made here, where the expression is evaluated, and not by
the compiler, for three reasons. Quantities are already compiled into the IR,
and `eval` needs the same answer for a quantity's expression as for a let's, so
a compiler-side classification of lets would still need a Rust one for
quantities: two implementations of one rule. A marker such as `ReadsRunState`
stored in the IR would be a second copy of a fact the expression determines,
free to disagree with it in an IR file from elsewhere, which `eval` also
accepts. And the walk sees the expression `eval_expr` computes, shared bindings
followed into their bodies.

Two existing classifiers answer other questions and are not reused.
`sim::resolved_expr::references_state` asks whether an expression reads
compartment state, over resolved expressions; `dt` and `projected` fall to its
`_ => false` arm, which is right for its callers and wrong here, since `eval`
sets `dt` to 0 and would write a `dt`-reading expression's value as if the step
were zero. The compiler's `Expr_analysis.dep_of_expr`
(`ocaml/lib/ir/expr_analysis.ml`) ranks how far an expression varies (constant,
data, parameter, time, state, projected) for the cost report of
`camdlc inspect`; it ranks `dt` with `t`, and observation columns and anchors
with table cells, so it would pass a `dt`-reading expression as evaluable.
Merging the three would need a parameter saying which question is asked.

### `eval`: resolving a name

`resolve_named_expr` resolves, in this order:

| The name is                                                | Result                                                                              |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| a forcing                                                  | its value, as today                                                                 |
| a parameter                                                | its value, as today                                                                 |
| a `LetEntry`, `Lowered`, `run_state_read` is `None`        | the expression evaluated at each `t`                                                |
| a `LetEntry`, `Lowered`, reads run state                   | refused: names what it reads, points to `camdl simulate -o` and to `quantities {}`  |
| a `LetEntry`, `Shaped`                                     | refused: a shaped let is a table of values; names its dimensions                    |
| a `LetEntry`, `DependsOnUseSite`                           | refused: names the index and says the let has a value only inside a transition      |
| a `LetEntry`, `Unlowerable`                                | refused with `message`                                                              |
| a series quantity, every leaf's `run_state_read` is `None` | one column per leaf                                                                 |
| a series quantity that reads run state                     | refused, as a let that reads run state is                                           |
| a reduced, derived or observation quantity                 | refused: a reduction depends on the output schedule, an observation on a simulation |
| a compartment, a table, unknown                            | refused, as today                                                                   |

A series quantity is `QuantityBody::Reduced { source: State(e), reduce: None }`.
An unstratified quantity is one column named by the quantity. A stratified one
is one column per leaf, named `name[level, …]` with the levels in the order of
the leaf's `stratum`, as an indexed reference is written in the DSL.

### Output format

Values are written with Rust's `{}` for `f64`, the shortest decimal that reads
back as the same number (`0.00000003`, `1`, `0.1`). Nothing else in the format
changes.

### Leaving `dev`

`dev eval` becomes `camdl eval`, in its own commit after the commits above have
landed with their tests. Downstream analysis depends on it once it covers lets,
and a `dev` subcommand promises nothing about its output. No alias is kept
(alpha posture, `VERSIONING.md`); `camdl dev eval` is refused with a message
naming `camdl eval`.

## Identity and the schema

- `ir/VERSION` bumps (a new `Model` field). `ir/schema.json`, the OCaml types
  and serde, the Rust types and every regenerable golden change in one commit.
  The frozen `ir/golden/` set is handled as the `golden-update` skill prescribes
  for a version bump.
- `model_hash/impls.rs` destructures `Model` exhaustively; `lets: _` joins
  `quantities: _` there.
- `camdl_store::CompiledParts::split` destructures `Model` exhaustively. `lets`
  is bound and dropped: it is stored in no part. It is a deterministic function
  of the model source and the compile's defines, and its only reader, `eval`,
  compiles fresh or reads an IR file, never the store. `"lets"` joins
  `NOT_THE_MODEL_PART`. No compiled model, quantities part or model source
  re-keys. The provenance value `whole_sha256`, a digest of the whole emitted
  envelope, does change for a model with lets; it is recorded provenance, not a
  key.
- A `--define` compile is never stored; `eval` stores nothing.

## Tests

1. **A let evaluates by name**, in
   `rust/crates/cli/tests/dev_eval_let_binding.rs`, replacing the refusal test.
   The fixture gains a let that reads a parameter and a forcing
   (`let seas = 1.0 + amp * seasonal(t)`) and uses `doy` in a transition, so
   that `doy` is hoisted.
2. **A let equals its contribution to the simulator's rates.** The test compiles
   through `camdlc` a model whose transitions use, as `k × L × S`: a scalar let
   reading a parameter and a forcing (inlined at its use); a hoisted let reading
   only `t` (`doy`, a `BindingRef` at its use); a parameter-reading let that
   reads a hoistable one; and one cell of an indexed let. It loads the IR
   in-process (`ir::from_str`, `CompiledModel::new`), evaluates each
   transition's resolved rate with `eval_resolved`, the simulator's evaluator,
   at `S = 1` and other compartments 0, at `t ∈ {0, 10, 100, 200}`, and checks
   it against `k ×` the let's `Lowered` expression evaluated with `eval_expr`.
   The tolerance is a relative `1e-12`, named in the test as floating-point
   reassociation between the folded and unfolded forms.
3. **Run-state refusals**: a let reading `S`, a let reading `S` through another
   let, a let reading `dt`, a `DependsOnUseSite` let, and
   `--define 'q = I / N'`, each refused with its message.
4. **`--define`**: `--define 'sf = 1 - summer_red * summer_hol(t)'` equals the
   model's `summer_factor` at every grid time; a colliding name (E278), two
   declarations in one argument, an indexed define, an unknown name, a dimension
   error, a kind mismatch (E318) and a define with an `.ir.json` model are each
   refused with their messages.
5. **Quantities**: an unstratified and a stratified state-free series quantity
   evaluate; a scalar reduction and a state-reading series quantity are refused.
6. **Model unchanged**: for every regenerated golden, the JSON with `lets` and
   `ir_version` removed equals the golden before the change.
7. **Precision**: a parameter of `3e-8` reads back as `3e-8`.

Each test is mutation-checked: reverting the source change it covers turns it
red.

## Commits

1. `fix(eval)`: shortest round-trip number formatting.
2. `feat(ir)`: `Model.lets` with standalone lowering; `ir/VERSION`, schema, both
   languages, goldens; `ir::expr::run_state_read`; `eval` resolves lets; deletes
   `declared_lets` and `references_compartments`. The golden diff is the
   commit's subject. The dimension-site coverage test
   (`ocaml/test/test_dim_sites.ml`) exempts `lets`, since a let's expression is
   checked at its use sites.
3. `feat(eval)`: state-free series quantities.
4. `refactor(cli)`: `dev eval` → `camdl eval`.
5. `docs`: `docs/debugging.md`, `docs/commands.md` and the specs.
6. `feat(eval)`: `--define`, in camdlc and the CLI, with its docs.

`--define` lands last, so that lets and quantities by name do not wait on it.

## Follow-up, not built here

Series quantities are evaluated by `simulate --quantities-out` and by `predict`
but not along the paths `pfilter --save-paths` writes. Evaluating each
state-reading series quantity per saved-path row would let a project read a
model-defined force of infection along smoothed paths at a fixed parameter
point. Filed as its own issue.
