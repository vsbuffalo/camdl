/// <reference types="tree-sitter-cli/dsl" />
// @ts-check

// tree-sitter grammar for the camdl DSL.
//
// Refresh history:
//   2026-12-30 — typed dimensions: level ranges (`k00..k44`), `order_by` on a
//                dimension read, `level(DIM)` tables, guard comparisons over
//                nested and named lookups, and `advance(DIM)`. Also `noise`
//                and `reparameterizations` blocks, shaped `let`s, flow `let`s
//                in a stream, derived compartments and multi-binder sums.
//   2026-12-01 — table declarations (`name[axis, ...] : kind 'unit? ([]|[N])? = expr`)
//                and schedule list expressions (`at summer_start`, `at campaigns[p]`,
//                `at date_range(...)`, `at = <schedule>`).
//   2026-07-02 — via dwell-laws, quantities/contrasts, reactive_interventions,
//                the gh#171 observation surface, tagged integrator, filtered
//                sum + table guards (see README).
//   2026-05-26 — bring grammar up to current DSL surface (see README).
//   2026-03-16 — initial commit.

module.exports = grammar({
  name: "camdl",

  extras: ($) => [/\s/, $.comment],

  word: ($) => $.identifier,

  conflicts: ($) => [],

  rules: {
    // ── Top level ────────────────────────────────────────────────────────

    source_file: ($) => repeat($.declaration),

    declaration: ($) =>
      choice(
        $.time_unit_decl,
        $.description_decl,
        $.origin_decl,
        $.dimensions_block,
        $.compartments_block,
        $.parameters_block,
        $.tables_block,
        $.functions_block,
        $.forcing_block,
        $.noise_block,
        $.transitions_block,
        $.observations_block,
        $.quantities_block,
        $.contrasts_block,
        $.interventions_block,
        $.reactive_interventions_block,
        $.events_block,
        $.ode_block,
        $.output_block,
        $.simulate_block,
        $.init_block,
        $.timepoints_block,
        $.stratify_decl,
        $.let_decl,
        $.scenarios_block,
        $.balance_block,
        $.reparameterizations_block,
      ),

    // ── Top-level declarations ───────────────────────────────────────────

    time_unit_decl: ($) => seq("time_unit", "=", $.unit_literal),

    description_decl: ($) => seq("description", "=", $.string),

    // origin = date("YYYY-MM-DD") — anchored-mode declaration.
    origin_decl: ($) =>
      seq(
        "origin",
        "=",
        "date",
        "(",
        field("iso_date", $.string),
        ")",
      ),

    // ── Dimensions ───────────────────────────────────────────────────────

    dimensions_block: ($) => seq("dimensions", "{", repeat($.dim_entry), "}"),

    dim_entry: ($) =>
      seq(
        field("name", $.identifier),
        "=",
        field("source", choice($.dim_inline, $.dim_read)),
      ),

    dim_inline: ($) =>
      seq("[", commaSep(choice(field("level", $.identifier), $.level_range)), "]"),

    // An inclusive run of levels with numeric suffixes, e.g. `k00..k44`.
    level_range: ($) =>
      seq(field("start", $.identifier), "..", field("end", $.identifier)),

    // e.g. read("cohorts.tsv", column = "cohort", order_by = "ordinal")
    dim_read: ($) =>
      seq(
        field("fn", $.identifier),
        "(",
        field("path", $.string),
        ",",
        commaSep1($.dim_read_kwarg),
        ")",
      ),

    dim_read_kwarg: ($) =>
      seq(field("key", $.identifier), "=", field("value", $.string)),

    // ── Compartments ─────────────────────────────────────────────────────

    compartments_block: ($) => seq("compartments", "{", commaSep($.compartment_decl), "}"),

    compartment_decl: ($) =>
      seq(
        field("name", $.identifier),
        optional(
          seq(
            ":",
            choice(
              field("kind", choice("real", "integer")),
              // `R : derived = N0 - S - I`: a named combination of the others.
              seq(field("kind", "derived"), "=", field("value", $.expr)),
            ),
          ),
        ),
      ),

    // ── Parameters ───────────────────────────────────────────────────────

    parameters_block: ($) => seq("parameters", "{", repeat($.parameter_decl), "}"),

    parameter_decl: ($) =>
      seq(
        field("name", $.identifier),
        optional($.param_index),
        ":",
        field("kind", $.param_kind),
        optional(field("size", $.size_bracket)),
        optional(field("dimension", $.dim_clause)),
        optional($.param_bounds),
        optional($.param_prior),
      ),

    // A parameter family's size after the kind, e.g. `real[6]`.
    size_bracket: ($) => seq("[", commaSep1($.number), "]"),

    // A parameter's dimension, e.g. `dim 1`, `dim T^-1`, `dim P/T`. The OCaml
    // parser validates it; tree-sitter accepts the shape for highlighting.
    dim_clause: ($) =>
      seq("dim", $.dim_factor, repeat(seq(choice("*", "/"), $.dim_factor))),

    dim_factor: ($) =>
      choice(
        $.number,
        seq($.identifier, optional(seq("^", optional("-"), $.number))),
      ),

    param_index: ($) => seq("[", commaSep1(field("dim", $.identifier)), "]"),

    param_bounds: ($) =>
      seq(
        "in",
        "[",
        field("lo", $.expr),
        ",",
        field("hi", $.expr),
        "]",
      ),

    // ~ Distribution(args) [| pool_over_dim]
    param_prior: ($) =>
      seq(
        "~",
        field("dist", $.identifier),
        "(",
        commaSep($.kw_arg),
        ")",
        optional(seq("|", field("pool_over", $.identifier))),
      ),

    param_kind: (_) =>
      choice(
        "rate",
        "probability",
        "positive",
        "count",
        "real",
        "instant",
        "duration",
      ),

    // ── Tables ───────────────────────────────────────────────────────────

    tables_block: ($) => seq("tables", "{", repeat($.table_decl), "}"),

    // NAME [AXIS, ...]? : (KIND | level(DIM)) [UNIT]? ([] | [INT])? = EXPR
    table_decl: ($) =>
      seq(
        field("name", $.identifier),
        optional(field("axes", $.table_axes)),
        ":",
        field("kind", choice($.param_kind, $.level_kind)),
        optional(field("unit", $.unit_literal)),
        optional(field("cell", $.table_cell_bracket)),
        "=",
        field("value", $.expr),
      ),

    // `level(DIM)`: the cells are levels of a declared dimension. `level` stays
    // usable as a name, because it is a keyword only in this position.
    level_kind: ($) => seq("level", "(", field("dim", $.identifier), ")"),

    table_axes: ($) => seq("[", commaSep1($.table_axis), "]"),

    table_axis: ($) =>
      choice(
        seq(field("label", $._axis_label), ":", field("dim", $.identifier)),
        field("dim", $.identifier),
      ),

    // A table axis may be labelled `from` or `to`, which are reserved elsewhere.
    _axis_label: ($) => choice($.identifier, "from", "to"),

    // Cell cardinality after the kind/unit: `[]` (variable-length list) or
    // `[N]` (fixed-size cell, e.g. `real[6]`).
    table_cell_bracket: ($) => seq("[", optional(field("size", $.number)), "]"),

    // ── Functions and forcing (time-varying) ─────────────────────────────

    functions_block: ($) => seq("functions", "{", repeat($.function_decl), "}"),

    forcing_block: ($) => seq("forcing", "{", repeat($.function_decl), "}"),

    function_decl: ($) =>
      seq(
        field("name", $.identifier),
        optional(field("indices", $.index_bindings)),
        ":",
        field("kind", $.identifier),
        optional(field("unit", $.unit_literal)),
        "{",
        repeat($.func_arg),
        "}",
      ),

    func_arg: ($) => seq(field("key", $.identifier), "=", field("value", $.expr)),

    // ── Noise ────────────────────────────────────────────────────────────

    noise_block: ($) => seq("noise", "{", repeat($.noise_decl), "}"),

    // A driver (`env : ...`), a family of independent drivers
    // (`env[g in group] : ...`) or a correlated process over its axes
    // (`env[age] : gamma_white_noise(intensity = q, fractions = W)`).
    noise_decl: ($) =>
      seq(
        field("name", $.identifier),
        optional(field("indices", $.noise_indices)),
        ":",
        field("process", $.identifier),
        "(",
        commaSep($.kw_arg),
        ")",
      ),

    noise_indices: ($) =>
      seq(
        "[",
        commaSep1(choice($.index_binding, field("axis", $.identifier))),
        "]",
      ),

    // ── Transitions ──────────────────────────────────────────────────────

    transitions_block: ($) => seq("transitions", "{", repeat($.transition_decl), "}"),

    transition_decl: ($) =>
      seq(
        optional($.attribute),
        field("name", $.identifier),
        optional(field("indices", $.index_bindings)),
        ":",
        field("src", optional($.stoich_ref_list)),
        choice(
          // no-arrow staged residence: srcs via LAW(args) [where] — each branch
          // of a `hyper_erlang` dwell law carries its own `to =` destination, so
          // no arrow target is written (staged-residence proposal §4).
          seq("via", field("law", $.via_call), optional($.where_clause)),
          seq(
            choice("-->", "→"),
            choice(
              // standard form: dsts @ rate | via LAW | { rate = ... | via = ... }
              seq(
                field("dst", optional($.stoich_ref_list)),
                choice(
                  seq(
                    "@",
                    field("rate", $.expr),
                    optional($.where_clause),
                    optional($.tag_clause),
                  ),
                  // inline staged residence: `--> dst via LAW(args)` — the dwell
                  // law replaces the `@ rate` clause (staged-residence §3).
                  seq("via", field("law", $.via_call), optional($.where_clause)),
                  seq("{", repeat($.transition_body_entry), "}"),
                ),
              ),
              // branching form: { D1 : w1, ... } @ rate [where guard]
              seq(
                "{",
                field("branches", commaSep1($.branch_entry)),
                "}",
                "@",
                field("rate", $.expr),
                optional($.where_clause),
              ),
            ),
          ),
        ),
      ),

    // A dwell-law call: `LAW(k1 = e1, k2 = e2, …)` — e.g.
    // `erlang(stages = 3, rate = sigma)` or a `hyper_erlang` whose args are
    // `branch(...)` calls. Reuses the same keyword-argument machinery as any
    // other function call.
    via_call: ($) =>
      seq(
        field("law", $.identifier),
        "(",
        commaSep($.kw_arg),
        ")",
      ),

    branch_entry: ($) => seq(field("name", $.identifier), ":", field("weight", $.expr)),

    // #[lineage] or any future #[…] attribute. Lexer rule: the `#[`
    // opener is one token with no intervening space.
    attribute: ($) => seq($.hash_lbracket, field("name", $.identifier), "]"),

    hash_lbracket: (_) => token("#["),

    // A + B + C — multi-source stoichiometry on the LHS, multi-destination
    // (sum) on the RHS of -->.
    stoich_ref_list: ($) => sep1($.stoich_ref, "+"),

    stoich_ref: ($) =>
      choice(seq(field("name", $.identifier), optional($.index_items)), $.stage_ref),

    // One stage of a compartment with an Erlang dwell, as an endpoint:
    // `stage(E[a], 2)`. `stage` is an ordinary identifier read by position,
    // so a model may still name a compartment `stage`; the same text in an
    // expression is a call_expr.
    stage_ref: ($) =>
      seq(
        field("func", $.identifier),
        "(",
        field("name", $.identifier),
        optional($.index_items),
        ",",
        field("location", $.expr),
        ")",
      ),

    where_clause: ($) => seq("where", $.guard_expr),

    tag_clause: ($) => seq("tag", "=", $.string),

    transition_body_entry: ($) =>
      choice(
        seq("rate", "=", $.expr),
        // block-form staged residence: `via = LAW(args)` (a transition is
        // `rate =` XOR `via =`, never both — resolved by the compiler).
        seq("via", "=", $.via_call),
        seq("where", $.guard_expr),
        seq("tag", "=", $.string),
      ),

    // ── Guard expressions ────────────────────────────────────────────────

    guard_expr: ($) =>
      choice(
        $.guard_atom,
        prec.left(1, seq($.guard_expr, "or", $.guard_expr)),
        prec.left(2, seq($.guard_expr, "and", $.guard_expr)),
      ),

    // A comparison (`q != p`, `band_of[c] == preschool`, `dist[src = p, dst = q]
    // < 50`). Which operand and operator combinations are meaningful is a
    // semantic check in the compiler.
    guard_atom: ($) =>
      choice(
        seq(
          field("left", $._guard_index_expr),
          field("op", $.relop),
          field("right", $.guard_operand),
        ),
        seq("(", $.guard_expr, ")"),
      ),

    relop: (_) => choice("<", "<=", ">", ">=", "==", "!="),

    guard_operand: ($) =>
      choice(seq(optional("-"), $.number), $._guard_index_expr),

    _guard_index_expr: ($) => choice($.identifier, $.guard_lookup),

    // A table lookup in a guard. Its indices are names or further lookups, never
    // arithmetic, so it is narrower than index_expr.
    guard_lookup: ($) =>
      seq(field("name", $.identifier), "[", commaSep1($.guard_index_item), "]"),

    guard_index_item: ($) =>
      choice(
        seq(field("key", $._axis_label), "=", field("value", $._guard_index_expr)),
        field("expr", $._guard_index_expr),
      ),

    // ── Index bindings  [a in age, (a, a_next) in consecutive(age)] ──────

    index_bindings: ($) => seq("[", commaSep($.index_binding), "]"),

    index_binding: ($) =>
      choice(
        seq(field("var", $.identifier), "in", field("dim", $.identifier)),
        seq(field("var", $.identifier), "in", "compartments"),
        seq(field("var", $.identifier), "in", $.stages_domain),
        seq(
          "(",
          field("var", $.identifier),
          ",",
          field("next", $.identifier),
          ")",
          "in",
          "consecutive",
          "(",
          field("dim", $.identifier),
          ")",
        ),
      ),

    // The stages of a compartment as a binder domain: `st in stages(E)`.
    // `stages` is an ordinary identifier read by position.
    stages_domain: ($) =>
      seq(field("func", $.identifier), "(", field("comp", $.identifier), ")"),

    // ── Index items  [a, b]  or  [row = a, col = b] ──────────────────────

    index_items: ($) => seq("[", commaSep($.index_item), "]"),

    index_item: ($) =>
      choice(
        seq(field("key", $._axis_label), "=", field("value", $.expr)),
        field("expr", $.expr),
      ),

    // ── Observations ─────────────────────────────────────────────────────

    observations_block: ($) => seq("observations", "{", repeat($.obs_decl), "}"),

    // Stream header (gh#171): `name [p in dim] (from <source>)? { ... }` — NO
    // colon after the header (the old `name : { ... }` form is a migration
    // error in the compiler).
    obs_decl: ($) =>
      seq(
        field("name", $.identifier),
        optional(field("indices", $.index_bindings)),
        optional(seq("from", field("source", $.identifier))),
        "{",
        repeat($.obs_kv),
        "}",
      ),

    obs_kv: ($) =>
      choice(
        // `columns { name : role }` — the explicit file schema.
        seq("columns", "{", repeat($.obs_column), "}"),
        // `emit_schedule = every N 'unit | at [...] 'unit` — simulate-only
        // cadence (note the literal `every N` / `at [...]`, no inner `=`).
        seq("emit_schedule", "=", $.emit_schedule_spec),
        // accumulated flow: `let inc[a in age] = incidence(infection[a])`.
        $.flow_let,
        // measurement model: `<scored_col> ~ Dist(kw = ..., ...)`.
        seq(field("scored", $.identifier), "~", field("likelihood", $.call_expr)),
        // projection (and any other `key = expr` field, e.g.
        // `projected = incidence(infection)`).
        seq(field("key", $.identifier), "=", field("value", $.expr)),
      ),

    flow_let: ($) =>
      seq(
        "let",
        field("name", $.identifier),
        optional(field("indices", $.index_bindings)),
        "=",
        field("body", $.expr),
      ),

    // One declared file column: `name : role`. role ∈ { time, dim, <value-kind> }.
    // Entries may be comma- or newline-separated (trailing comma optional).
    obs_column: ($) =>
      seq(
        field("name", $.identifier),
        ":",
        field("role", choice($.param_kind, $.identifier)),
        optional(","),
      ),

    emit_schedule_spec: ($) =>
      choice(
        seq("every", field("period", $.expr)),
        seq("at", "[", commaSep($.expr), "]"),
      ),

    // ── Generated quantities and counterfactual contrasts ────────────────

    // `quantities { name [p in dim] = <expr> }` — each entry is a reduction /
    // series over the run (proposal 2026-06-25). Reduction function names
    // (`final`, `max`, `time_of_max`, …) are ordinary calls, not keywords.
    quantities_block: ($) => seq("quantities", "{", repeat($.quantity_decl), "}"),

    quantity_decl: ($) =>
      seq(
        field("name", $.identifier),
        optional(field("indices", $.index_bindings)),
        "=",
        field("body", $.expr),
      ),

    // `contrasts { name = <run-rooted expr> }` — counterfactual differences
    // across runs (proposal 2026-06-25). The body is arithmetic over
    // `<run>.quantities.<member>` / `<run>.observations.<member>` operands.
    contrasts_block: ($) => seq("contrasts", "{", repeat($.contrast_decl), "}"),

    contrast_decl: ($) =>
      seq(field("name", $.identifier), "=", field("body", $.expr)),

    // ── Reactive interventions (gh#204) ──────────────────────────────────

    // `name [idx]? : when <predicate> { action = .., after = .., ... }`.
    reactive_interventions_block: ($) =>
      seq("reactive_interventions", "{", repeat($.reactive_decl), "}"),

    reactive_decl: ($) =>
      seq(
        field("name", $.identifier),
        optional(field("indices", $.index_bindings)),
        ":",
        "when",
        field("predicate", $.trigger_pred),
        "{",
        repeat($.reactive_kv),
        "}",
        optional($.where_clause),
      ),

    // Boolean predicate: and / or / not over comparison atoms. Each atom is a
    // plain expr (e.g. `sum_observed(stream, window = D) >= threshold`);
    // `observed()` / `sum_observed()` are ordinary calls recognised only here.
    trigger_pred: ($) =>
      choice(
        prec.left(1, seq($.trigger_pred, "or", $.trigger_pred)),
        prec.left(2, seq($.trigger_pred, "and", $.trigger_pred)),
        prec(3, seq("not", $.trigger_pred)),
        $.expr,
      ),

    reactive_kv: ($) =>
      choice(
        seq("action", "=", $.reactive_action),
        // `after` / `once` / `cooldown` = expr
        seq(field("key", $.identifier), "=", field("value", $.expr)),
      ),

    reactive_action: ($) =>
      choice(
        seq("transfer", "(", commaSep($.transfer_kwarg), ")"),
        seq(
          "add",
          "(",
          field("comp", $.stoich_ref),
          ",",
          field("count", $.expr),
          ")",
        ),
        // Parsed here so that the compiler can refuse it by name.
        $.advance_action,
      ),

    // `advance(DIM)`: move every occupant one level along an ordered dimension.
    // `advance` stays usable as a name, because it is a keyword only in this
    // position.
    advance_action: ($) => seq("advance", "(", field("dim", $.identifier), ")"),

    // ── Interventions / events (same shape) ──────────────────────────────

    interventions_block: ($) => seq("interventions", "{", repeat($.intervention_decl), "}"),

    events_block: ($) => seq("events", "{", repeat($.intervention_decl), "}"),

    intervention_decl: ($) =>
      choice(
        // block form: name : { at = [...] | every = ... ; action = ... }
        seq(
          field("name", $.identifier),
          optional(field("indices", $.index_bindings)),
          ":",
          "{",
          repeat($.iv_kv),
          "}",
          optional($.where_clause),
        ),
        // transfer(...) at <schedule> — one-shot
        seq(
          field("name", $.identifier),
          optional(field("indices", $.index_bindings)),
          ":",
          "transfer",
          "(",
          commaSep($.transfer_kwarg),
          ")",
          "at",
          field("schedule", $.at_schedule),
          optional($.where_clause),
        ),
        // transfer(...) { every = ..., from = ..., to = ... } — recurring
        seq(
          field("name", $.identifier),
          optional(field("indices", $.index_bindings)),
          ":",
          "transfer",
          "(",
          commaSep($.transfer_kwarg),
          ")",
          "{",
          repeat($.recurring_kv),
          "}",
          optional($.where_clause),
        ),
        // add(COMP, EXPR) at <schedule> — one-shot
        seq(
          field("name", $.identifier),
          optional(field("indices", $.index_bindings)),
          ":",
          "add",
          "(",
          field("comp", $.stoich_ref),
          ",",
          field("count", $.expr),
          ")",
          "at",
          field("schedule", $.at_schedule),
          optional($.where_clause),
        ),
        // add(COMP, EXPR) { every = ..., from = ..., to = ... } — recurring
        seq(
          field("name", $.identifier),
          optional(field("indices", $.index_bindings)),
          ":",
          "add",
          "(",
          field("comp", $.stoich_ref),
          ",",
          field("count", $.expr),
          ")",
          "{",
          repeat($.recurring_kv),
          "}",
          optional($.where_clause),
        ),
        // add(COMP, EXPR) every PERIOD at_day DAY
        seq(
          field("name", $.identifier),
          optional(field("indices", $.index_bindings)),
          ":",
          "add",
          "(",
          field("comp", $.stoich_ref),
          ",",
          field("count", $.expr),
          ")",
          "every",
          field("period", $.expr),
          "at_day",
          field("day", $.expr),
          optional($.where_clause),
        ),
        // advance(DIM), with any of the three schedule forms above
        seq(
          field("name", $.identifier),
          optional(field("indices", $.index_bindings)),
          ":",
          $.advance_action,
          choice(
            seq("at", field("schedule", $.at_schedule)),
            seq("{", repeat($.recurring_kv), "}"),
            seq("every", field("period", $.expr), "at_day", field("day", $.expr)),
          ),
          optional($.where_clause),
        ),
      ),

    transfer_kwarg: ($) =>
      choice(
        seq(field("key", $.identifier), "=", field("value", $.expr)),
        seq("from", "=", field("value", $.expr)),
        seq("to", "=", field("value", $.expr)),
        seq("count", "=", field("value", $.expr)),
      ),

    // Schedule list after `at` or `at =`: inline `[t1, ...]`, a list table
    // (`summer_start`), an indexed list table (`campaigns[p]`,
    // `campaigns[patch = p]`), or a schedule-returning call (`date_range(...)`).
    at_schedule: ($) =>
      choice(
        seq("[", commaSep($.expr), "]"),
        $.call_expr,
        $.index_expr,
        $.identifier,
      ),

    iv_kv: ($) =>
      choice(
        seq("at", "=", field("schedule", $.at_schedule)),
        seq("every", "=", $.expr, "from", "=", $.expr, "to", "=", $.expr),
        seq($.stoich_ref, "=", $.expr),
      ),

    recurring_kv: ($) =>
      choice(
        seq("every", "=", $.expr),
        seq("from", "=", $.expr),
        seq("to", "=", $.expr),
      ),

    // ── ODE block ────────────────────────────────────────────────────────

    ode_block: ($) => seq("ode", "{", repeat($.ode_decl), "}"),

    ode_decl: ($) => seq(field("comp", $.identifier), "=", field("deriv", $.expr)),

    // ── Output block ─────────────────────────────────────────────────────

    output_block: ($) => seq("output", "{", repeat($.output_section), "}"),

    output_section: ($) => seq($.identifier, "{", repeat($.func_arg), "}"),

    // ── Simulate block ───────────────────────────────────────────────────

    simulate_block: ($) => seq("simulate", "{", repeat($.simulate_kv), "}"),

    // `from`/`to` are keyword tokens; `dt` and `integrator` lex as identifiers.
    // The tagged integrator (gh#166) is `integrator = rk45 { atol = .., rtol =
    // .. }` (or the bare `integrator = rk4`).
    simulate_kv: ($) =>
      choice(
        seq("from", "=", $.expr),
        seq("to", "=", $.expr),
        seq(
          field("key", $.identifier),
          "=",
          field("method", $.identifier),
          "{",
          repeat($.func_arg),
          "}",
        ),
        seq(field("key", $.identifier), "=", field("value", $.expr)),
      ),

    // ── Init block ───────────────────────────────────────────────────────

    init_block: ($) => seq("init", "{", repeat($.init_entry), "}"),

    init_entry: ($) =>
      seq(
        choice(
          seq(
            field("comp", $.identifier),
            // brackets may carry either concrete index items (S[young] = ...)
            // or loop bindings (S[p in patch] = ...). One unified rule with a
            // choice inside avoids the ambiguity tree-sitter would otherwise
            // see when only the bracket content distinguishes the two forms.
            optional($.init_brackets),
          ),
          $.stage_ref,
        ),
        choice(
          // computed value: `S = N0 - I`
          seq("=", field("value", $.expr)),
          // drawn value: `I ~ poisson(rate = I0)`
          seq("~", field("law", $.call_expr)),
        ),
      ),

    init_brackets: ($) => seq("[", commaSep(choice($.index_binding, $.index_item)), "]"),

    // ── Timepoints block ─────────────────────────────────────────────────

    timepoints_block: ($) => seq("timepoints", "{", repeat($.timepoint_decl), "}"),

    timepoint_decl: ($) => seq(field("name", $.identifier), "=", field("time", $.expr)),

    // ── Stratify ─────────────────────────────────────────────────────────

    stratify_decl: ($) => seq("stratify", "(", commaSep($.stratify_kv), ")"),

    stratify_kv: ($) =>
      choice(
        seq("by", "=", field("dim", $.identifier)),
        seq("values", "=", "[", commaSep($.identifier), "]"),
        seq("only", "=", "[", commaSep($.identifier), "]"),
      ),

    // ── Let binding (optional kind annotation) ───────────────────────────

    let_decl: ($) =>
      seq(
        "let",
        field("name", $.identifier),
        optional(field("indices", $.index_bindings)),
        optional(
          seq(
            ":",
            choice(
              seq(
                field("kind", $.param_kind),
                optional(field("dimension", $.dim_clause)),
              ),
              field("shape", $.let_shape),
            ),
          ),
        ),
        "=",
        field("body", $.expr),
      ),

    // The dimensions of a list-valued `let`: `let w : age * sex = [[...], ...]`.
    let_shape: ($) => sep1(field("dim", $.identifier), choice("*", "×")),

    // ── Scenarios ────────────────────────────────────────────────────────

    scenarios_block: ($) => seq("scenarios", "{", repeat($.scenario_block), "}"),

    scenario_block: ($) =>
      seq(
        field("name", $.identifier),
        "{",
        repeat($.scenario_field),
        "}",
      ),

    scenario_field: ($) =>
      choice(
        // simulate { to = ... } — nested simulate overrides
        seq("simulate", "{", repeat($.simulate_kv), "}"),
        // set | scale = { name = value, ... } — param overrides
        seq(
          field("kind", choice("set", "scale")),
          "=",
          "{",
          repeat($.scenario_kv_item),
          "}",
        ),
        // enable | disable | compose = [ident, ident, ...] — toggles
        seq(
          field("kind", choice("enable", "disable", "compose")),
          "=",
          "[",
          // A quoted name parses (and is then rejected semantically when it
          // names no intervention), so it is accepted here too.
          commaSep(field("ref", choice($.identifier, $.string))),
          "]",
        ),
        // label = "..."
        seq("label", "=", $.string),
        // extends = other_scenario
        seq("extends", "=", $.expr),
      ),

    scenario_kv_item: ($) =>
      seq(
        field("name", $.identifier),
        optional(seq("[", commaSep(field("idx", $.identifier)), "]")),
        "=",
        field("value", $.expr),
      ),

    // ── Balance ──────────────────────────────────────────────────────────

    // balance { S = N - I - R } — population-conservation constraint applied
    // last every substep.
    balance_block: ($) =>
      seq(
        "balance",
        "{",
        field("comp", $.identifier),
        "=",
        field("expr", $.expr),
        "}",
      ),

    // ── Reparameterizations ──────────────────────────────────────────────

    // A change of coordinates for fitting: the parameters it replaces, the
    // coordinates that stand for them, and the map in each direction.
    reparameterizations_block: ($) =>
      seq("reparameterizations", "{", repeat($.reparam_decl), "}"),

    reparam_decl: ($) =>
      seq(field("name", $.identifier), "{", repeat($.reparam_section), "}"),

    reparam_section: ($) =>
      choice(
        seq("replaces", "=", "[", commaSep(field("param", $.identifier)), "]"),
        seq("coordinates", "{", repeat($.reparam_coord), "}"),
        seq(
          field("direction", choice("to_model", "from_model")),
          "{",
          repeat($.reparam_assign),
          "}",
        ),
      ),

    reparam_coord: ($) =>
      seq(
        field("name", $.identifier),
        ":",
        field("kind", $.param_kind),
        optional(field("dimension", $.dim_clause)),
      ),

    reparam_assign: ($) =>
      seq(field("name", $.identifier), "=", field("value", $.expr)),

    // ── Expressions ──────────────────────────────────────────────────────

    expr: ($) =>
      choice(
        $.cond_expr,
        $.binary_expr,
        $.unary_expr,
        $.sum_expr,
        $.call_expr,
        $.index_expr,
        $.member_access,
        $.list_expr,
        $.paren_expr,
        $.unit_number,
        $.number,
        $.string,
        $.identifier,
        "origin",
        "null",
      ),

    // Dotted member access:
    //   `observations.<stream>`           — a v1.1 generated-quantity source
    //   `<run>.quantities.<member>`        — a run-rooted contrast operand
    //   `<run>.observations.<member>`      — a run-rooted contrast operand
    member_access: ($) =>
      choice(
        seq("observations", ".", field("stream", $.identifier)),
        seq(
          field("run", $.identifier),
          ".",
          "quantities",
          ".",
          field("member", $.identifier),
        ),
        seq(
          field("run", $.identifier),
          ".",
          "observations",
          ".",
          field("member", $.identifier),
        ),
      ),

    cond_expr: ($) => prec.right(0, seq("if", $.expr, "then", $.expr, "else", $.expr)),

    binary_expr: ($) =>
      choice(
        prec.left(1, seq($.expr, choice("==", "!=", "<", ">", "<=", ">="), $.expr)),
        prec.left(2, seq($.expr, "+", $.expr)),
        prec.left(2, seq($.expr, "-", $.expr)),
        prec.left(3, seq($.expr, "*", $.expr)),
        prec.left(3, seq($.expr, "/", $.expr)),
        prec.left(3, seq($.expr, "×", $.expr)),
        prec.right(4, seq($.expr, "^", $.expr)),
      ),

    unary_expr: ($) => prec(5, seq("-", $.expr)),

    // `sum(v in dim, body)`, with any number of binders, each of which may carry
    // a `where` guard on its support; or `sum(body)`, which pools a compartment.
    sum_expr: ($) =>
      seq(
        "sum",
        "(",
        repeat(seq($._sum_binder, ",")),
        field("body", $.expr),
        ")",
      ),

    _sum_binder: ($) =>
      seq(
        field("var", $.identifier),
        "in",
        choice(
          seq(field("dim", $.identifier), optional($.where_clause)),
          $.stages_domain,
        ),
      ),

    call_expr: ($) =>
      seq(
        field("func", $.identifier),
        "(",
        commaSep($.kw_arg),
        ")",
      ),

    kw_arg: ($) =>
      choice(
        seq(field("key", $.arg_key), "=", field("value", $.expr)),
        field("value", $.expr),
      ),

    // Keyword-argument keys: plain identifiers plus the reserved words that are
    // also valid arg names (`poisson(rate = ..)`, `branch(..., to = D)`,
    // `date_range(.., every = 7 'days)`), mirroring the compiler's
    // `kw_arg_name`.
    arg_key: ($) =>
      choice(
        $.identifier,
        "rate",
        "count",
        "probability",
        "positive",
        "real",
        "integer",
        "every",
        "to",
        "dim",
        "noise",
      ),

    index_expr: ($) =>
      seq(
        field("name", $.identifier),
        "[",
        commaSep($.index_item),
        "]",
      ),

    list_expr: ($) => seq("[", commaSep(choice($.range_expr, $.expr)), "]"),

    // `start : end` range expressions appear inside list literals, e.g.
    // `on = [7 'days : 100 'days, 115 'days : 199 'days]`.
    range_expr: ($) => seq(field("start", $.expr), ":", field("end", $.expr)),

    paren_expr: ($) => seq("(", $.expr, ")"),

    unit_number: ($) => seq(field("value", $.number), field("unit", $.unit_literal)),

    // ── Terminals ────────────────────────────────────────────────────────

    // 'days, 'weeks, 'months, 'years, 'per_day, 'per_week, 'per_month,
    // 'per_year, 'count, 'ratio — matches the lexer's UNIT_IDENT set.
    unit_literal: (_) =>
      token(
        seq(
          "'",
          choice(
            "days",
            "weeks",
            "months",
            "years",
            "per_day",
            "per_week",
            "per_month",
            "per_year",
            "count",
            "ratio",
          ),
        ),
      ),

    number: (_) =>
      token(
        choice(
          // integer with optional underscore grouping (1_000_000)
          /[0-9]+(_[0-9]+)*/,
          // float
          /[0-9]+(_[0-9]+)*\.[0-9]*/,
          /\.[0-9]+/,
          /[0-9]+(_[0-9]+)*(\.[0-9]*)?[eE][+-]?[0-9]+/,
        ),
      ),

    string: (_) => token(seq("\"", /[^"]*/, "\"")),

    identifier: (_) => /[a-zA-Z_][a-zA-Z0-9_]*/,

    comment: (_) => token(seq("#", /[^\[].*/)),
  },
});

// ── Helpers ──────────────────────────────────────────────────────────────────

/** Zero or more, comma-separated. */
function commaSep(rule) {
  return optional(commaSep1(rule));
}

/** One or more, comma-separated. */
function commaSep1(rule) {
  return seq(rule, repeat(seq(",", rule)));
}

/** One or more, separated by `sep`. */
function sep1(rule, sep) {
  return seq(rule, repeat(seq(sep, rule)));
}
