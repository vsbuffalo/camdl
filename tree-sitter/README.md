# tree-sitter-camdl

Tree-sitter grammar for the [camdl](../) compartmental modelling DSL.

## Coverage

Last refreshed against the language spec on **2026-12-30**. `check_corpus.sh`
parses every committed `.camdl` file and lists the ones the grammar rejects.

The files it lists hold a syntax error on purpose: fixtures of the compiler's
own refusals, such as `advance(cohort, setting)` or `order_by` on an inline
dimension list.

Surface covered:

- All 25 top-level block kinds — `time_unit`, `description`, `origin`,
  `dimensions`, `compartments`, `parameters`, `tables`, `functions`, `forcing`,
  `transitions`, `observations`, `quantities`, `contrasts`, `interventions`,
  `reactive_interventions`, `events`, `ode`, `output`, `simulate`, `init`,
  `timepoints`, `stratify`, `let`, `scenarios`, `balance`.
- `#[lineage]` transition attribute (and the lexer rule that requires `#[` to be
  one token with no intervening space).
- Calendar-time surface: `origin = date("YYYY-MM-DD")`, `date()` /
  `add_calendar_*` / `date_range` builtins, `instant` / `duration` parameter
  kinds.
- Multi-source stoichiometry (`A + B --> C`) and branching destinations
  (`--> { D1 : w1, D2 : w2 } @ rate`).
- Staged-residence `via` dwell laws — inline (`E --> I via erlang(...)`),
  no-arrow (`I via hyper_erlang(branch(..., to = D))`), and block
  (`{ via = ... }`).
- Generated quantities (`quantities { peak = max(I_total) }`, the
  `observations.<stream>` source) and counterfactual contrasts
  (`averted = a.quantities.total - b.quantities.total`).
- Reactive interventions (gh#204) — a `when` predicate over `observed()` /
  `sum_observed()` gates an `action` (with `after` / `once` / `cooldown`).
- The gh#171 observation surface — colon-free stream header, optional
  `from <source>`, a `columns { ... }` schema, `emit_schedule = every N 'unit`,
  and the `<col> ~ Dist(...)` measurement model.
- Tagged simulate integrator (`integrator = rk45 { atol = 1e-8, rtol = 1e-6 }`)
  and the `dt` step.
- Explicit stages of a `via erlang` compartment: `stage(E[a], 2)` as a
  transition, `transfer`, `add`, `set` and `init` endpoint (in an expression it
  is an ordinary call), and `st in stages(E)` as a binder and `sum` domain.
- Typed dimensions: level ranges (`cohort = [k00..k44, adult]`), an ordering
  column on a dimension read (`read("f.tsv", column = "c", order_by = "ord")`),
  and tables whose cells are levels (`band_of[cohort] : level(band) = [...]`).
- The scheduled event action `advance(cohort)`.
- Noise drivers (`noise { env[g in setting] : gamma_white_noise(...) }`), with
  binders or, for a correlated process, bare axes.
- `let` with binders (`let foi[a in age] = ...`), with a shape
  (`let w : age * sex = [...]`), and inside an observation stream.
- Derived compartments (`R : derived = N0 - S - I`) and
  `reparameterizations { ... }`.
- Sums over any number of binders and sums of a bare compartment (`sum(I)`).
- Filtered sums (`sum(q in patch where dist[p, q] < 50 and q != p, I[q])`) and
  table guards in `where` clauses, including nested and named lookups
  (`band_of[c] == preschool`, `dist[src = i, dst = a] < 50`).
- Tier-3 dimension annotations on parameter declarations — both unit literals
  (`tau : positive dim 1`) and bracket forms (`mu : positive dim P/T`).
- Range literals inside list expressions (`on = [7 'days : 100 'days]`).
- Multi-name shared table declarations (`pop, init_sus : patch = read(...)`).
- Indexed scenario overrides (`R0[north] = 2.5` in a `set = { ... }` block).
- Prior assignment (`beta : rate in [0, 1] ~ log_normal(mu = 0, sigma = 1)`)
  with optional hierarchical pooling (`| age`), including the `log_uniform` /
  `truncated_normal` priors.

If you hit a model the grammar doesn't parse, file an issue with the offending
fragment.

## Building

```bash
cd tree-sitter
npm install
npx -y tree-sitter-cli@0.22.6 generate   # produces src/parser.c
```

To test against a model file:

```bash
npx tree-sitter parse ../ocaml/golden/sir_basic.camdl
```

## Editor integration

### Neovim (nvim-treesitter)

Add to your Neovim config:

```lua
local parser_config = require("nvim-treesitter.parsers").get_parser_configs()
parser_config.camdl = {
  install_info = {
    url = "https://github.com/your-org/camdl",   -- or local path
    files = { "tree-sitter/src/parser.c" },
    branch = "main",
    generate_requires_npm = false,
    requires_generate_from_grammar = false,
  },
  filetype = "camdl",
}

-- Associate .camdl files
vim.filetype.add({ extension = { camdl = "camdl" } })
```

Then copy the queries into the Neovim runtime:

```bash
mkdir -p ~/.config/nvim/queries/camdl
cp tree-sitter/queries/highlights.scm ~/.config/nvim/queries/camdl/
cp tree-sitter/queries/locals.scm     ~/.config/nvim/queries/camdl/
```

Run `:TSInstall camdl` (or `:TSInstallFromGrammar camdl` for a local path).

### Helix

Add to `~/.config/helix/languages.toml`:

```toml
[[language]]
name = "camdl"
scope = "source.camdl"
file-types = ["camdl"]
comment-token = "#"
indent = { tab-width = 2, unit = "  " }

[language.grammar]
name = "camdl"
source = { path = "/path/to/camdl/tree-sitter" }
```

Copy queries:

```bash
mkdir -p ~/.config/helix/runtime/queries/camdl
cp tree-sitter/queries/highlights.scm ~/.config/helix/runtime/queries/camdl/
cp tree-sitter/queries/locals.scm     ~/.config/helix/runtime/queries/camdl/
```

### Zed

Add to `~/.config/zed/settings.json` once the grammar is published to the
tree-sitter registry, or use the
[local grammar extension API](https://zed.dev/docs/extensions/languages).

### VS Code

VS Code consumes tree-sitter grammars via an extension. The simplest local path
is to wrap this grammar in a minimal extension using
[tree-sitter-vscode](https://github.com/tree-sitter/tree-sitter-vscode) or a
custom extension that registers `.camdl` as a language and points at
`tree-sitter/src/parser.c`. A maintained extension may be published to the
marketplace later; until then, the local-extension path is the supported route.

## Refreshing after a DSL change

When the DSL grammar changes (a new keyword, a new block, a new operator):

1. Edit `grammar.js` to add the production.
2. Update `queries/highlights.scm` for any new keyword or syntactic class.
3. Update `queries/locals.scm` if the change introduces a new scope or binding
   form.
4. Regenerate `src/` with the pinned CLI, 0.22.6. A newer CLI writes a parser
   ABI that 0.22.6 cannot load:
   ```bash
   npx tree-sitter-cli@0.22.6 generate
   ```
5. Add a case to `test/corpus/` for the new form, then run the corpus tests and
   parse every committed model:
   ```bash
   npx tree-sitter-cli@0.22.6 test
   sh check_corpus.sh   # uses the `tree-sitter` on PATH
   ```
6. Update the "Last refreshed" date at the top of this README.

The OCaml `parser.mly` is the source of truth for syntax decisions; if in doubt,
mirror its productions.
