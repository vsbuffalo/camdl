(** The lowering of a parsed model to the intermediate representation: it
    checks the declarations, expands every family over its dimensions,
    resolves every name, converts every unit, and returns an {!Ir.model}.

    {!expand_detail} takes the declaration list the parser produced and
    returns the expanded model, the {!context} it built while expanding, and
    a {!model_summary}. The driver, {!Compiler}, keeps the context: the
    passes after expansion report against the IR, which has no source
    positions, and the context maps an expanded name back to its
    declaration ([compartment_loc], [transition_loc], [param_loc],
    [obs_loc], [interv_loc], [let_loc], [quantity_loc], [contrast_loc]). It
    also carries what the dimension checker needs and the IR does not keep
    ([prior_sources], [constant_dims], [table_unit_dims], [typed_let_uses]),
    and the data files the compile read ([reads], [file_sha256]).

    {2 The phases of expansion}

    [expand_detail] runs a fixed sequence of steps over one {!context}. The
    first group works on the syntax tree and changes nothing but the
    context.

    + [collect_declarations] sorts the declarations into the context by
      kind, in source order, and refuses reserved names and a [time_unit]
      that is not a duration.
    + [check_observation_surface] checks each observation's [projected] as
      written, before the compiler adds any structure of its own: the
      removed [prevalence] forms, a flow read inside [prevalence], the two
      sides of a proportion collapsing different dimensions, and a bare
      name that pools a population stratum (E280). [apply_via_rewrite]
      then drops the [sum(X)] markers those checks read.
    + [lower_via_transitions] rewrites each [via] transition into explicit
      stage compartments, a stage dimension and the chain of transitions
      between stages, so no later step sees [via]. It expands every other
      transition out of a staged compartment over the stages, and records
      each staged compartment as a {!residence}.
    + [check_origin] validates the origin date; [resolve_dimensions] builds
      the dimension registry from the [dimensions] block;
      [check_table_dimensions] reports a table over an undeclared
      dimension; [check_declaration_names] refuses duplicate names within
      a kind and the same name in two kinds, comparing expanded cell names
      as well as declared ones.
    + [build_lookup_tables] builds the name tables that resolution reads.
    + Checks that need those tables and must run before any expression is
      resolved: [check_let_cycles] (a [let] defined in terms of itself,
      E201, which would otherwise make resolution recurse without end),
      [check_shadowing] and [check_no_shadowing] (a [let] or a binder that
      hides a level or an enclosing index), [check_quadratic_coupling] (the
      one-transition-per-pair coupling pattern), [check_hierarchical_cycles]
      (priors that depend on themselves), [check_guards] (a guard that reads
      anything but levels and indices), [check_surface_time_typing] and
      [check_expression_positions]. The last two apply the time rules that
      need to tell an instant such as [date(...)] from a duration,
      a difference resolution erases by turning both into numbers.
      [check_surface_time_typing] refuses a calendar [time_unit] under an
      origin (E320), walks every ordinary expression (rates, derivatives,
      value bounds, priors, [let] bodies, initial values, actions, forcing
      values, [balance], quantities) for arithmetic on instants (E321,
      E360), and judges the [timepoints]. [check_expression_positions]
      judges the time positions inside those expressions that
      {!Time_census} lists: a value compared with [t], an offset from [t],
      and a value given to an [instant] parameter.

    The second group builds the IR, each family once per cell of the product
    of its dimensions and every expression through [resolve_expr]:
    [expand_tables] (whose values [build_table_index] makes readable to
    conditions in later expressions), [expand_compartments],
    [expand_transitions_counted] (including the {!Lineage} analysis of each
    [#[lineage]] transition, in [resolve_lineage]), the model structure,
    and [expand_time_functions]. The remaining blocks are expanded as the
    fields of the model record: [expand_ode_equations],
    [expand_interventions] (scheduled, events and reactive),
    [expand_observations],
    [expand_parameters] (with their priors), [expand_constants],
    [expand_init], [expand_output], [expand_simulate], [expand_scenarios],
    the [balance] expression, [expand_quantities] and [expand_contrasts].
    OCaml does not specify the order in which a record's fields are
    evaluated, so the order these run in, and with it the order in which
    they register shared bindings, is not the order written. Last, the
    shared bindings collected during resolution become the model's
    [bindings], lint L403 and the reactive-stream check run over the built
    model, and [flush_site_tallies] reports the checks tallied per source
    site ({!site_check}).

    {2 Resolving an expression}

    [resolve_expr ctx env e] turns an {!Ast.expr} into an {!Ir.expr}. [env]
    binds each index variable in scope to a level, as [[("p", "urban")]]
    while the [urban] cell of [infection[p in patch]] is expanded;
    [cartesian_product] enumerates these environments for a declaration's
    binders and [eval_guard] filters them. A name is classified by
    [classify_name] ({!name_class}) and an indexed reference by
    [classify_indexed_name] ({!indexed_name_class}), in one precedence
    order. An indexed compartment or parameter becomes the cell name formed
    by joining the base name and the levels with [_], [S[urban]] to
    [S_urban]. A unit literal becomes its value in the model's time unit,
    keeping its dimension. A [let] ends in one of three forms: a typed
    [let] with a constant body is a model constant, read through
    {!Ir.ConstRef}; a [let] that reads no parameter is a shared binding,
    registered once per cell and read through {!Ir.BindingRef}; any other
    [let] is inlined at each use. The binding rule exists because
    {!Autodiff} differentiates a binding reference to zero.

    {2 Lowering a time}

    A declaration field that holds a time is an {!Ast.Time_pos.t}, tagged
    with the kind of time its position holds, and the module [Lower] has
    the lowering functions for each kind: [instant_const],
    [instant_horizon], [instant_expr], [instant_list_expr] and
    [instant_list_const] for instants, [cadence] for a cadence, [runtime_offset] for a run-time
    offset, [trigger_window] and [covers_width] for spans, [at_day],
    [phase_expr] and [on_endpoint] for phases, [length] and [length_expr]
    for lengths, and [bounds] for a parameter's bounds. Each judges its
    position the first time it is lowered, with its kind's rule, and
    records the judgment in the context's [lowered] table, so a position
    read by several lowerings is reported once. It returns a value even
    when it refuses, so a model with several mistakes reports them all.

    In a model with an origin, an instant written as one whole calendar
    step from a date the compiler knows, [to = 6 'months] or an [at] entry
    [d - 1 'months] for a [let d = date(...)], is that calendar date, as
    [add_calendar_months] would compute it. {!Calendar_reading} reads the
    expression before any unit is folded, while it still shows the month,
    and decides; the function that judges the position and the function
    that lowers it both ask it, so they cannot disagree about which
    expressions resolve. Any other calendar duration in an instant is
    refused (E321), with the explicit form to write instead. A test
    compiles models and checks that every position {!Time_census.census}
    lists is in [lowered], so no time is folded outside [Lower].

    {2 How errors are reported}

    A problem is reported where it is found, with
    [Diagnostics.error ctx.diags] (or [warning], [info]), a code and the
    location of the declaration or expression concerned. The function then
    returns a placeholder (the constant [0], an empty list, [None]) and
    expansion continues, so one compile reports every independent problem.
    A model returned with errors in [ctx.diags] is not meaningful, and the
    driver discards it. Where a later check would only restate an earlier
    error, the code compares error counts before and after ([count_errors])
    and stops. An exception that escapes expansion, such as a [Failure]
    raised for a broken internal invariant or a stack overflow, is caught
    by the driver and reported as E001 with no location. *)

open Ast

(* ── Context ─────────────────────────────────────────────────────────────── *)

(** A check whose result belongs to a place in the source, though it is
    evaluated once for each instantiation of that place. A reduction is
    resolved once per binding of its enclosing indices and an observation's
    projection once per stream row, so a check made at resolution time meets
    the same source site many times; it is tallied in a {!site_tally} and
    reported once per site by [flush_site_tallies] at the end of expansion. *)
type site_check =
  | Empty_reduction of { var : string; dim : string }  (* the binder `q`, axis `patch` *)
      (** A restricted reduction, [sum(q in patch where ..., ...)], whose
          condition selected no level for some instantiation: warning W202.
          [var] is the binder and [dim] the dimension it ranges over. A
          single empty instantiation can be legitimate, as for an isolated
          patch that couples to no other, so this is a warning. *)
  | Proportion_outside of { stream : string }
      (** A [prevalence(of = ..., among = ...)] in observation [stream] whose
          numerator counts a compartment cell its denominator does not
          contain: error E357. *)

(** The running count for one source site of a {!site_check}. *)
type site_tally = {
  st_check         : site_check;
      (** The check being tallied. *)
  mutable st_total : int;                             (* instantiations resolved *)
      (** How many instantiations of the site have been resolved. *)
  mutable st_hits  : int;                             (* …of which the check fired *)
      (** How many of them the check fired on. *)
  mutable st_first : ((string * string) list * string list) option;
      (** The first instantiation the check fired on, as its index bindings
          (innermost first), and what it found there: the cells outside the
          denominator for [Proportion_outside], nothing for
          [Empty_reduction]. [None] while the check has not fired, and then
          nothing is reported for the site. *)
}

let site_check_code = function
  | Empty_reduction _ -> "W202"
  | Proportion_outside _ -> "E357"

(** A compartment that a [via erlang(...)] transition with more than one
    stage gave an Erlang dwell time. The lowering splits it into one
    sub-compartment per stage by stratifying it over a generated stage
    dimension, appended after the dimensions the modeller declared. In

    {@camdl[
      latency[a in age] : E[a] --> I[a] via erlang(stages = 3, rate = sigma)
      death_E[a in age] : E[a] --> @ mu * E[a]
    ]}

    [E] is the compartment, with one population index ([age]), stage
    dimension [__latency_stage] and levels [s1], [s2], [s3]; [latency] is the
    [via] transition and [death_E] an exit expanded per stage. A compartment
    with [stages = 1] is not staged and has no record, and neither has one
    staged by [hyper_erlang], which makes separate compartments per branch
    rather than a stage dimension. *)
type residence = {
  res_compartment  : string;
      (** The staged compartment, as declared. *)
  res_n_pop        : int;
      (** How many indices a reference to the compartment carried before it
          was staged: its population dimensions. A reference with exactly
          this many indices and no stage is a residence reference. *)
  res_stage_dim    : string;
      (** The generated stage dimension, [__<via transition>_stage]. *)
  res_stage_levels : string list;
      (** The levels of the stage dimension in dwell order, [s1] first. *)
  res_law          : via_spec;
      (** The law the [via] transition declared. *)
  res_via          : string;
      (** The [via] transition that staged the compartment. *)
  res_exits        : string list;
      (** The other transitions out of the compartment that the lowering
          expanded to one copy per stage, by declared name. Each gained a
          binder over [res_stage_dim] after the binders it declared, so its
          expanded names end in the stage level. *)
}

(** Everything the expander knows about the model it is expanding, threaded
    through every function of the module and returned to the driver.

    It holds four kinds of state. The declarations, grouped by kind in
    source order, are filled by [collect_declarations]; the [via] lowering
    then rewrites [transitions], [comp_decls], [stratifies] and [dim_decls]
    in place. The lookup tables ([domains], [let_tbl], [comp_tbl] and
    the other [*_tbl] fields) are built once the dimensions are resolved and
    read by name resolution. The accumulators ([diags], [reads],
    [hoisted_rev], [prior_sources], [typed_let_uses], [site_tallies] and the
    expansion records) grow as declarations are expanded. And a few fields
    are scoped switches that a function sets while it resolves one
    construct and restores afterwards ([suppress_hoist], [obs_aux_cols]).

    After expansion the driver keeps the context: {!Compiler} maps an
    expanded name back to its declaration's location through it ([*_loc]
    functions), {!Dimcheck} reads the dimension facts recorded in it, and
    {!Declared_emit} reads the declarations and the expansion records. *)
type context = {
  mutable time_unit       : unit_lit;
      (** The model's time unit, from [time_unit = ...]; ['days] when the
          model declares none, or when it declares a unit that is not a
          duration (which is E228). Every unit literal is converted to it. *)
  mutable description     : string option;
      (** The [description = "..."] string, which is part of the compiled
          model. *)
  mutable model_doc       : Ast.model_doc option;
      (** The [#'] documentation block at the top of the file. Unlike
          [description] it is written to the envelope's [docs] section, not
          into the model, so editing it does not change the identity of any
          fit of the model. *)
  mutable comp_decls      : compartment_decl list;
      (** The simulated [compartments] declarations. *)
  mutable derived_decls   : derived_compartment_decl list;
      (** The derived [compartments] declarations ([R : derived = expr]). Kept
          out of [comp_decls] so every simulated-compartment consumer excludes
          them by construction. *)
  mutable param_decls     : param_decl list;
      (** The [parameters] declarations. *)
  mutable let_bindings    : let_binding list;
      (** The top-level [let]s. *)
  mutable stratifies      : stratify_decl list;
      (** The [stratify(...)] declarations. *)
  mutable transitions     : transition_decl list;
      (** The transition declarations, with every [via] transition replaced
          by the stage compartments' chain once [lower_via_transitions] has
          run, and every other transition out of a staged compartment given
          a binder over the stage. Each is still one declaration per family,
          not per cell. *)
  mutable orig_transitions: transition_decl list;
      (** The transition declarations that diagnostics and the
          declared-model records refer to. It holds the declarations as
          written until the time-typing checks have run, and from then on
          the same list as [transitions], after the [via] lowering. *)
  mutable init_entries    : init_entry list;
      (** The [init] entries. *)
  mutable simulate        : simulate_decl option;
      (** The [simulate] block, if any. *)
  mutable ode_decls       : ode_decl list;
      (** The [ode] equations. *)
  mutable func_decls      : func_decl list;
      (** The [forcing] declarations. *)
  mutable noise_decls     : noise_decl list;
      (** The [noise] declarations (shared environmental drivers). *)
  mutable obs_decls       : obs_decl list;
      (** The [observations] streams. *)
  mutable interv_decls    : intervention_decl list;
      (** The [interventions] declarations. *)
  mutable output_decl     : output_decl option;
      (** The [output] block, if any. *)
  mutable table_decls     : table_decl list;
      (** The [tables] declarations. *)
  mutable scenario_decls  : scenario_decl list;
      (** The [scenarios] declarations. *)
  mutable balance_decl    : balance_decl option;
      (** The [balance] declaration, if any. *)
  mutable event_decls     : intervention_decl list;
      (** The [events] declarations, which share the intervention type. *)
  mutable reactive_decls  : reactive_decl list;
      (** The [reactive] interventions. *)
  mutable quantity_decls  : quantity_decl list;
      (** The [quantities] declarations. *)
  mutable contrast_decls  : contrast_decl list;   (* counterfactual contrasts *)
      (** The [contrasts] declarations. *)
  mutable reparam_decls   : reparam_decl list;    (* fit parameterizations *)
      (** The [reparameterizations] declarations. *)
  mutable reparam_dim_sites : Dim_sites.site list;
      (** Pre-lowered [to_model]/[from_model] expression sites keeping
          [UnitLiteral] nodes intact for {!Dimcheck}. *)
  mutable timepoint_decls : timepoint_decl list;  (* parsed, lowered for checking, not emitted *)
      (** The [timepoints] entries. Each time is judged as an instant
          position, so a mistake in one is reported, but the block is not
          part of the compiled model. *)
  lowered                 : (string * Ast.loc * Ast.expr, bool) Hashtbl.t;
      (** Every time position a [Lower] function has judged, keyed by its
          kind, location and expression, with whether it was refused. A
          position read by several lowerings, such as the model's
          [simulate { from }], which also gives the output schedule and every
          recurring schedule their default start, is judged once and
          reported at most once. A test of the compiler compares this table
          with {!Time_census.census} to check that every time position went
          through [Lower]. *)
  mutable diags           : Diagnostics.t;  (* collected errors/warnings *)
      (** Every diagnostic of the compile. The driver adds the lexer's
          warnings, the parser actions' errors and the later passes'
          diagnostics to the same collection. *)
  mutable reads           : (string * string) list;
      (** Each data file opened during expansion, as (path as written, path
          resolved), newest first and with repeats. All file reads go
          through [read_csv_rows], which records them; [reads] returns the
          distinct files in first-read order. *)
  file_sha256             : (string, string) Hashtbl.t;
      (** The SHA-256 of each data file by resolved path, filled by
          [file_sha256] so each file is hashed once, although an indexed
          file-backed forcing reads its file once per level. *)
  mutable source_dir      : string;         (* directory of the source file *)
      (** The directory of the model file, against which relative data
          paths are resolved; empty for source with no file. *)
  mutable filename        : string;         (* source filename for diagnostic locs *)
      (** The model file's name, written into every diagnostic location
          whose [file] the parser left empty. *)
  mutable dim_decls       : dimensions_entry list;
      (** The [dimensions] entries as written. *)
  mutable domains         : Domain_registry.t;
      (** Registered dimensions with nominal identities, levels, and ordering
          provenance, filled by [resolve_dimensions]. Read through [dim_values]
          or {!Domain_registry}. *)
  mutable reported_undeclared_dims : (string, unit) Hashtbl.t;
      (** The undeclared dimension names already reported as E263, so that
          one misspelt dimension gives one diagnostic, at the first place
          that meets it, however many places use it. *)
  mutable origin          : string option;
      (** The date of [origin = date("...")], as written ([YYYY-MM-DD]);
          [None] for a model with no origin, which has no calendar. *)
  mutable let_tbl         : (string, let_binding) Hashtbl.t;
      (** The [let]s by name. *)
  mutable cyclic_lets     : (string, unit) Hashtbl.t;
      (** The [let]s that lie on a definition cycle, found by
          [check_let_cycles] (E201) before any expression is resolved. Name
          resolution substitutes a placeholder for a reference to one rather
          than inlining its body, which would not terminate. *)
  mutable comp_tbl        : (string, compartment_decl) Hashtbl.t;
      (** The simulated compartment declarations by base name. *)
  mutable derived_tbl     : (string, derived_compartment_decl) Hashtbl.t;
      (** The derived compartment declarations by name. *)
  mutable derived_hoist_memo : (string, bool) Hashtbl.t;
      (** Memoized parameter-freeness for derived compartments (spec §25.1). *)
  mutable derived_expanded : (string, Ir.expr) Hashtbl.t;
      (** Expanded IR expression of each derived compartment, for static affine
          consistency checks on transition and transfer destinations. *)
  mutable scalar_param_tbl: (string, unit) Hashtbl.t;
      (** The names of the scalar parameters. *)
  mutable expanded_param_tbl : (string, unit) Hashtbl.t;
      (** The cell names of every indexed parameter, such as [R0_urban]. *)
  mutable func_tbl        : (string, func_decl) Hashtbl.t;
      (** The forcing declarations by name. *)
  mutable noise_tbl       : (string, noise_decl) Hashtbl.t;
      (** The [noise] declarations by base name. *)
  mutable expanded_noise_tbl : (string, unit) Hashtbl.t;
      (** The expanded names of every declared noise driver. *)
  mutable used_noise_drivers : (string, unit) Hashtbl.t;
      (** The expanded names of noise drivers referenced by at least one
          emitted transition (after [where]-guard filtering). *)
  mutable emitted_noise   : (string * string list) list;
      (** Each [noise] declaration base name with the expanded driver names it
          produced, for {!Declared_emit}. *)
  mutable expanded_comp_tbl  : (string, unit) Hashtbl.t;
      (** The cell names of every compartment, such as [S_urban]. *)
  mutable hoist_memo      : (string, bool) Hashtbl.t;   (* let name -> hoistable? (memoized) *)
      (** Whether each [let] may become a shared binding, memoised by
          [let_is_hoistable]. A [let] qualifies when it has no shape, is not
          a model constant, reads no parameter directly or through another
          [let], table or forcing, and has every index in its body bound by
          its own binders or an enclosing [sum]. Its derivative with respect
          to every parameter is then zero, which is what {!Autodiff} assumes
          of a binding reference. *)
  mutable hoisted_tbl     : (string, unit) Hashtbl.t;   (* concrete binding name -> already registered *)
      (** The cell names of the bindings registered so far. *)
  mutable hoisted_rev     : (string * Ir.expr) list;    (* registered bindings, reverse-topological (deps last) *)
      (** The registered bindings, newest first. A binding's dependencies
          are registered before it, so the reversed list, which becomes the
          model's [bindings], lists every binding after those it reads. *)
  mutable suppress_hoist  : bool;
      (** Set while the rate of a [#[lineage]] transition is resolved, so
          that every [let] in it is inlined and {!Lineage} sees every
          compartment the rate reads. The same [let] is still a shared
          binding elsewhere. *)
  mutable prior_sources   : Dimcheck.prior_source list;
      (** The arguments of every constant prior as resolved expressions,
          before the prior is folded to numbers, newest first. The IR keeps
          only the numbers, and the dimension checker needs the unit
          literals, as in [mu = -2 'per_day]. *)
  mutable define_dims     : (string * (int * int) option * Ir.expr) list;
      (** Each [--define] lowered so far, newest first: its name, the
          dimension its kind or [dim] clause declares, and its expression,
          for the dimension checker. *)
  mutable typed_let_uses  : (string * (int * int) * Ir.expr) list;
      (** Each distinct resolved body of a [let] with a declared kind and a
          non-constant body, with the dimension its kind declares, newest
          first. Such a [let] is inlined or hoisted, so the IR keeps no node
          for the annotation, and the dimension checker enforces it from
          these (E318). *)
  mutable table_unit_dims : (string * (int * int)) list;
      (** Each table declared with a unit, and the dimension of that unit,
          newest first, for the dimension checker. *)
  typed_let_seen          : (string * Ir.expr, unit) Hashtbl.t;
      (** The ([let] name, resolved body) pairs already in
          [typed_let_uses]. *)
  mutable obs_aux_cols    : string list;
      (** While a likelihood is resolved, the value columns its observation
          stream declares. A name among them resolves to a per-row data
          reference ({!Ir.ObsColumnRef}), as [tested] in
          [binomial(n = tested, ...)]; elsewhere the list is empty. *)
  mutable obs_flow_bindings : string list;
      (** While an observation stream's [projected] or likelihood is resolved,
          the concrete names of its stream-local accumulated flow bindings.
          Elsewhere the list is empty. *)
  mutable obs_indexed_flow_bindings : (string * string list) list;
      (** While an observation stream's [projected] or likelihood is resolved,
          the base names of its indexed stream-local flow bindings paired with
          their declared dimension names in declared order. *)
  mutable table_index    : (string, Ir.expr array * string list) Hashtbl.t;
      (** Each compile-time scalar table, as its cells (row-major) and its
          dimensions, filled by [build_table_index] before transitions are
          expanded so that a `where` predicate or schedule lookup can read
          cells during resolution. List tables and external tables are not
          here. *)
  mutable list_table_index : (string, int array * Ir.expr array * table_decl) Hashtbl.t;
      (** Each compile-time list table, as CSR [(offsets, values, decl)],
          filled by [build_table_index] so schedules can splice its instants. *)
  mutable external_table_map : (string, Ir.external_table * table_decl) Hashtbl.t;
      (** Each runtime external table, filled by [build_table_index] so
          schedules referencing it emit [Ir.AtUnbound] and record its
          [ext_name] in [schedule_sources]. *)
  mutable site_tallies : ((loc * string) * site_tally) list;
      (** The {!site_tally} of each source site, keyed by its location and
          code, newest site first. *)
  mutable via_transitions      : (string * string) list;
      (** Each transition the [via] lowering made, with the declared [via]
          transition it stands for. This and the next three fields record
          what each declaration expanded to, at the place the expanded
          names are made, for the declared-model section; each is newest
          first. *)
  mutable via_cells            : (string * string) list;
      (** Each stage compartment the [via] lowering made, with the declared
          compartment it stands in for. *)
  mutable residences           : residence list;
      (** Each compartment the [via erlang] lowering staged, newest first. *)
  mutable stage_families       : (string * string) list;
      (** Each transition declared with a binder over [stages(C)] of a
          compartment the [via] lowering stages, with [C]. A flow reference
          to such a transition reads its stage members, as it does for a
          transition the lowering expanded per stage ([res_exits]). *)
  mutable stage_dests_written  : (string * string) list;
      (** Each (transition, staged compartment) whose destination in that
          compartment the modeller wrote with its stage, [stage(I[a], 2)].
          Recorded before the [via] lowering gives every other destination
          its stage 1, after which the two are the same reference. *)
  mutable hyper_staged         : (string * string) list;
      (** Each compartment a [via hyper_erlang] law replaced by per-branch
          compartments, with the [via] transition that did. *)
  mutable emitted_transitions  : (string * string list) list;
      (** Each transition declaration after the lowering, with the expanded
          transitions it produced. *)
  mutable emitted_observations : (string * string) list;
      (** Each observation stream, with one expanded observation model it
          produced. *)
  mutable written_rates        : (string * expr) list;
      (** Each [@] transition's rate as the modeller wrote it, by declared
          name, recorded when the declarations are collected and before any
          lowering rewrites them. *)
  mutable via_calls            : (string * (index_binding list * string * via_call)) list;
      (** Each [via] transition the lowering replaced, by declared name, with
          its binders, its source compartment and its law as written. *)
  mutable hyper_entries        : (string * (string * string)) list;
      (** Each transition into a compartment a [via hyper_erlang] law
          stages, which the lowering split into one transition per branch,
          with the compartment and the [via] transition. *)
  mutable lowered_sources      : (string * Dimcheck.transition_source) list;
      (** Each expanded transition the [via] lowering made (a stage copy of a
          competing exit, a step of a dwell chain, a chain's exit, a branch
          of an inflow into a [hyper_erlang] compartment), by expanded name,
          with the member as written that it stands for, for the dimension
          checker's diagnostics. Newest first. *)
}

(* Stratification-name predicates. Expanded names are [base] itself or a leaf
   [base_<dim values>], so recovering the base of an expanded name is a prefix
   test. [is_expansion_of] recognises the base and its leaves (used to map an
   expanded name back to its pre-expansion declaration); [is_indexed_leaf] is
   the strict variant — a genuine leaf only, excluding the base and the bare
   [base_] — used to match an indexed parameter declaration's expansions. *)
let is_expansion_of ~base name =
  let bl = String.length base in
  name = base ||
  (String.length name > bl && String.sub name 0 bl = base && name.[bl] = '_')

let is_indexed_leaf ~base name =
  let bl = String.length base in
  String.length name > bl + 1 && String.sub name 0 bl = base && name.[bl] = '_'

let empty_context ?(source_dir = "") ?(filename = "<input>") () = {
  time_unit        = Days;
  description      = None;
  model_doc        = None;
  comp_decls       = [];
  derived_decls    = [];
  param_decls      = [];
  let_bindings     = [];
  stratifies       = [];
  transitions      = [];
  orig_transitions = [];
  init_entries     = [];
  simulate         = None;
  ode_decls        = [];
  func_decls       = [];
  noise_decls      = [];
  obs_decls        = [];
  interv_decls     = [];
  output_decl      = None;
  table_decls          = [];
  scenario_decls       = [];
  balance_decl         = None;
  event_decls          = [];
  reactive_decls       = [];
  quantity_decls       = [];
  contrast_decls       = [];
  reparam_decls        = [];
  reparam_dim_sites    = [];
  timepoint_decls      = [];
  lowered              = Hashtbl.create 64;
  diags                = Diagnostics.create ();
  reads                = [];
  file_sha256          = Hashtbl.create 8;
  source_dir;
  filename;
  dim_decls            = [];
  domains              = Domain_registry.empty;
  reported_undeclared_dims = Hashtbl.create 8;
  origin               = None;
  let_tbl              = Hashtbl.create 16;
  cyclic_lets          = Hashtbl.create 4;
  comp_tbl             = Hashtbl.create 16;
  derived_tbl          = Hashtbl.create 8;
  derived_hoist_memo   = Hashtbl.create 8;
  derived_expanded     = Hashtbl.create 8;
  scalar_param_tbl     = Hashtbl.create 16;
  expanded_param_tbl   = Hashtbl.create 16;
  func_tbl             = Hashtbl.create 16;
  noise_tbl            = Hashtbl.create 16;
  expanded_noise_tbl   = Hashtbl.create 16;
  used_noise_drivers   = Hashtbl.create 16;
  emitted_noise        = [];
  expanded_comp_tbl    = Hashtbl.create 16;
  hoist_memo           = Hashtbl.create 16;
  hoisted_tbl          = Hashtbl.create 64;
  hoisted_rev          = [];
  suppress_hoist       = false;
  prior_sources        = [];
  define_dims          = [];
  typed_let_uses       = [];
  table_unit_dims      = [];
  typed_let_seen       = Hashtbl.create 16;
  obs_aux_cols         = [];
  obs_flow_bindings    = [];
  obs_indexed_flow_bindings = [];
  table_index          = Hashtbl.create 16;
  list_table_index     = Hashtbl.create 16;
  external_table_map   = Hashtbl.create 16;
  site_tallies         = [];
  via_transitions      = [];
  residences           = [];
  stage_families       = [];
  stage_dests_written  = [];
  hyper_staged         = [];
  via_cells            = [];
  emitted_transitions  = [];
  emitted_observations = [];
  written_rates        = [];
  via_calls            = [];
  hyper_entries        = [];
  lowered_sources      = [];
}

(* ── Dimension registry accessor ─────────────────────────────────────────── *)

(** The nominal dimension registry populated by [resolve_dimensions]. *)
let domain_registry ctx : Domain_registry.t = ctx.domains

(** Ordered levels of a declared dimension, or [None] when [dim] is not
    registered. Distinguishes an undeclared dimension ([None]) from a declared
    dimension with no levels ([Some []]). *)
let dim_values ctx dim : string list option =
  Domain_registry.level_names_opt ctx.domains dim

(** [dim_values] with the disposition every enumerating caller wants: an
    undeclared dimension contributes no levels. Callers that must report the
    undeclared case match on [dim_values] instead. *)
let dim_levels_or_empty ctx dim : string list =
  Option.value ~default:[] (dim_values ctx dim)

(** Reports E263 ("'X' is not a declared dimension") once per distinct name.
    One undeclared dimension is one mistake, met at several places (the table
    that declares it, every index into that table, a forcing's [time_dim]),
    and reporting each would give one misspelling a diagnostic per use. The
    first place to meet it is reported: [check_table_dimensions] runs before
    expression resolution, so a table declaration's location is the one the
    user sees.

    Returns whether it emitted, so a caller that wants to change its own
    recovery based on "already reported" can ask without a second lookup. *)
let report_undeclared_dim ctx ~loc dim : bool =
  if Hashtbl.mem ctx.reported_undeclared_dims dim then false
  else begin
    Hashtbl.replace ctx.reported_undeclared_dims dim ();
    Diagnostics.error ctx.diags
      ~code:"E263" ~loc
      ~message:(Printf.sprintf "'%s' is not a declared dimension" dim)
      ~hint:(Printf.sprintf
        "declare it in `dimensions { %s = [...] }`, or correct the name — \
         declared dimensions: %s"
        dim
        (match Domain_registry.names ctx.domains with
         | [] -> "(none)"
         | ds -> String.concat ", " ds))
      ();
    true
  end

(* ── Model summary ────────────────────────────────────────────────────────── *)

(** How many constructs the model declared and how many it expanded to, for
    the summary [camdlc inspect] prints. A [base_] count is of declarations,
    an [expanded_] count of the cells they became. *)
type model_summary = {
  base_compartment_count    : int;
      (** Compartment declarations, after the [via] lowering. *)
  expanded_compartment_count: int;
      (** Compartment cells. *)
  base_transition_count     : int;
      (** Transition declarations after the [via] lowering, in which each
          [via] transition has become the chain it stands for. *)
  expanded_transition_count : int;
      (** Transition cells. *)
  filtered_transition_count : int;
      (** Transition cells left out because their guard was false. *)
  let_binding_count         : int;
      (** Top-level [let]s. *)
  table_count               : int;
      (** Table declarations. *)
  param_count               : int;
      (** Parameter declarations. *)
  obs_count                 : int;
      (** Observation streams as declared. *)
  interv_count              : int;
      (** Intervention declarations, not counting events or reactive interventions. *)
}

(* ── Date arithmetic ─────────────────────────────────────────────────────── *)

(** Proleptic Gregorian day number (relative to an internal epoch).
    Formula from Hatcher / Richards — works for dates CE 1583+. *)
let days_of_date y m d =
  let y' = if m <= 2 then y - 1 else y in
  let m' = if m <= 2 then m + 12 else m in
  365 * y' + y'/4 - y'/100 + y'/400 + (153*(m'+1))/5 + d - 694025

(** Inverse of [days_of_date]: the `(year, month, day)` of a day number.
    Howard Hinnant's `civil_from_days`, shifted to [days_of_date]'s
    epoch; mirrors `date_from_rata_die` in
    `rust/crates/ir/src/caltime.rs`. *)
let ymd_of_days dn =
  let z = dn - days_of_date 1970 1 1 + 719_468 in
  let era = (if z >= 0 then z else z - 146_096) / 146_097 in
  let doe = z - era * 146_097 in
  let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365 in
  let y = yoe + era * 400 in
  let doy = doe - (365 * yoe + yoe / 4 - yoe / 100) in
  let mp = (5 * doy + 2) / 153 in
  let d = doy - (153 * mp + 2) / 5 + 1 in
  let m = if mp < 10 then mp + 3 else mp - 9 in
  ((if m <= 2 then y + 1 else y), m, d)

(* `is_leap_year` / `days_in_month` are defined here (ahead of
   `parse_iso_date`) so the date-literal parser can range-check the day
   leap-aware. They mirror `rust/crates/ir/src/caltime.rs`:
   `is_leap` / `days_in_month` use identical formulas. *)
let is_leap_year y =
  (y mod 4 = 0 && y mod 100 <> 0) || y mod 400 = 0

let days_in_month y m =
  match m with
  | 1 | 3 | 5 | 7 | 8 | 10 | 12 -> 31
  | 4 | 6 | 9 | 11              -> 30
  | 2                            -> if is_leap_year y then 29 else 28
  | _ -> invalid_arg (Printf.sprintf "days_in_month: month %d out of range" m)

(** Parse an ISO calendar date `YYYY-MM-DD` into `(year, month, day)`.

    It mirrors [parse_iso_date] in [rust/crates/ir/src/caltime.rs]: the two
    parsers must accept the same set of strings, or a [date()] literal
    compiled here denotes a different internal time from the one the Rust
    runtime computes for the same string. Leading and trailing whitespace is
    trimmed. A trailing zone designator ([Z], [+HH:MM], [-HH:MM]) is refused:
    a bare date denotes a civil-calendar day, camdl has no timezone
    semantics, and dropping the offset would change what the date says. The
    month must be in 1..12 and the day in 1..[days_in_month y m] (leap-aware),
    so [date("2020-02-30")] and [date("2020-13-01")] are refused rather than
    shifted to another day.

    Returns [Error msg], a reason for a person to read, so that callers
    report a located diagnostic (E223). *)
let parse_iso_date (raw : string) : (int * int * int, string) result =
  let s = String.trim raw in
  (* The date portion is the first 10 chars: YYYY-MM-DD. *)
  if String.length s < 10 then
    Error (Printf.sprintf "date '%s' is not in YYYY-MM-DD form" raw)
  else
    let date_part = String.sub s 0 10 in
    let rest = String.sub s 10 (String.length s - 10) in
    (* The remainder is empty for a bare civil date; a zone designator is
       refused with a message naming the offset; anything else (a time of day
       after [T] or a space, or other text) is refused as a trailer. The zone
       shape is narrow so that camdl's fractional-day suffix ([+0.25d]) does
       not match it and keeps its own message. *)
    let is_zone =
      rest = "Z" || rest = "z" ||
      ((String.length rest = 6)
       && (rest.[0] = '+' || rest.[0] = '-')
       && rest.[3] = ':'
       && (let ok = ref true in
           String.iteri (fun i c ->
             if (i >= 1 && i <= 2) || (i >= 4 && i <= 5) then
               (if not (c >= '0' && c <= '9') then ok := false)) rest;
           !ok))
    in
    if is_zone then
      Error (Printf.sprintf
        "date '%s%s' carries a timezone offset '%s', but camdl models civil \
         calendar dates and has no timezone semantics. The offset cannot be \
         honoured, and dropping it silently would change what the date says, \
         so it is refused: if '%s' is the civil day you mean, write it \
         without the offset."
        date_part rest rest date_part)
    else if rest <> "" then
      Error (Printf.sprintf
        "date '%s' carries an unsupported trailer (time-of-day is not \
         supported; use a bare YYYY-MM-DD)" raw)
    else begin
      let digits a b =
        let ok = ref true in
        for i = a to b do
          let c = date_part.[i] in
          if not (c >= '0' && c <= '9') then ok := false
        done; !ok
      in
      let shape_ok =
        date_part.[4] = '-' && date_part.[7] = '-'
        && digits 0 3 && digits 5 6 && digits 8 9
      in
      if not shape_ok then
        Error (Printf.sprintf "date '%s' is not in YYYY-MM-DD form" raw)
      else
        let y = int_of_string (String.sub date_part 0 4) in
        let m = int_of_string (String.sub date_part 5 2) in
        let d = int_of_string (String.sub date_part 8 2) in
        if m < 1 || m > 12 then
          Error (Printf.sprintf
            "date '%s' has month %d out of range (must be 01..12)" raw m)
        else if d < 1 || d > days_in_month y m then
          Error (Printf.sprintf
            "date '%s' has day %d out of range for %04d-%02d (must be \
             01..%02d)" raw d y m (days_in_month y m))
        else Ok (y, m, d)
    end

let parse_date_to_float origin_str date_str time_unit =
  let (oy, om, od) =
    match parse_iso_date origin_str with Ok v -> v | Error m -> failwith m in
  let (ty, tm, td) =
    match parse_iso_date date_str with Ok v -> v | Error m -> failwith m in
  let delta = days_of_date ty tm td - days_of_date oy om od in
  (* The same table as [days_per], defined further down, with the Gregorian
     average year; the two must agree, or a date literal and a unit literal
     of the same span convert to different model times. *)
  let days = function
    | Days | PerDay -> 1.0
    | Weeks | PerWeek -> 7.0
    | Months | PerMonth -> 365.2425 /. 12.0
    | Years | PerYear -> 365.2425
    | Count | Ratio ->
      (* [checked_time_unit] refuses a non-duration [time_unit] with E228 and
         recovers to ['days], so [ctx.time_unit] is a duration whenever a
         model's date is converted. A non-time unit here means a caller
         passed something other than the model's time unit. *)
      invalid_arg "parse_date_to_float: time_unit must be a time unit"
  in
  float_of_int delta /. days time_unit

(* ── Proleptic-Gregorian calendar arithmetic ─────────────────────────────────

   Used by the [add_calendar_months] and [add_calendar_years] functions of
   the language and by [date_range] for calendar cadences. They do
   (year, month, day) arithmetic and never use the average month of
   365.2425 / 12 days. [is_leap_year] and [days_in_month] are defined above,
   ahead of [parse_iso_date], which range-checks against them. *)

(** Steps a date by [n] calendar months in the proleptic Gregorian
    calendar, clamping the day to the end of the target month:

      m' = ((m - 1 + n) mod 12) + 1
      y' = y + (m - 1 + n) div 12
      d' = min(d, days_in_month(y', m'))

    with [mod] and [div] Euclidean. OCaml's [mod] and [/] truncate toward
    zero, which would give a wrong month for a negative [m - 1 + n]: for
    m = 1 and n = -1, [m - 1 + n] = -1, whose Euclidean remainder by 12 is 11,
    so m' = 12 and the year decreases by one. *)
let add_calendar_months_ymd (y, m, d) n =
  let total = m - 1 + n in
  let euclid_div a b =
    let q = a / b and r = a mod b in
    if (r < 0 && b > 0) || (r > 0 && b < 0) then q - 1 else q
  in
  let euclid_mod a b =
    let r = a mod b in
    if (r < 0 && b > 0) || (r > 0 && b < 0) then r + b else r
  in
  let m' = (euclid_mod total 12) + 1 in
  let y' = y + (euclid_div total 12) in
  let d' = min d (days_in_month y' m') in
  (y', m', d')

let add_calendar_years_ymd (y, m, d) n =
  (* The same month and day [n] years on; 29 February becomes 28 February
     in a year that is not a leap year. *)
  let y' = y + n in
  let d' = min d (days_in_month y' m) in
  (y', m, d')

(** Formats a (year, month, day) triple as [YYYY-MM-DD], zero-padded. Only a
    year in 0..9999 gives that form; nothing here checks the range. *)
let format_iso_date (y, m, d) =
  Printf.sprintf "%04d-%02d-%02d" y m d

(* ── Data loading helpers ─────────────────────────────────────────────────── *)

(** Resolve a path relative to source_dir.  Absolute paths pass through. *)
let resolve_data_path ctx path =
  if Filename.is_relative path && ctx.source_dir <> "" then
    Filename.concat ctx.source_dir path
  else path

(** Split a line by a separator character, returning a list of fields. *)
let split_by sep line =
  let parts = ref [] in
  let buf   = Buffer.create 16 in
  String.iter (fun c ->
    if c = sep then (parts := Buffer.contents buf :: !parts; Buffer.clear buf)
    else Buffer.add_char buf c
  ) line;
  parts := Buffer.contents buf :: !parts;
  List.rev !parts

(** Read a CSV/TSV file, calling [on_header] with the header fields and
    [on_row] with each data row's fields (trimmed, non-empty, non-comment lines).
    Handles path resolution, extension-based separator detection, and error
    reporting. Returns [None] if the file is missing; [Some result] from
    [on_done] otherwise. [on_done] is called after all rows, before close. *)
let read_csv_rows ctx path ~ref_desc ~ref_hint_example ~on_header ~on_row ~on_done =
  (* W104: an absolute file path ties the model to one machine's file
     system, so it breaks sharing the model, reusing it from another
     repository, and bundling it with [camdl mre]. Every compile-time file
     read ([read(...)] tables and dimensions, and a forcing's [data =] time
     series) goes through this function, so this one check covers them;
     [ref_desc] and [ref_hint_example] let each caller name the construct
     the author wrote. It is a warning because an absolute path still works
     on the machine that wrote it. The check is on the path as written,
     before the existence check below, so it fires whether or not the file
     exists here. A relative path that climbs out with [../] is a legitimate
     layout for a repository of several models and is not flagged. *)
  if not (Filename.is_relative path) then
    Diagnostics.warning ctx.diags
      ~code:"W104"
      ~loc:Diagnostics.no_loc
      ~message:(Printf.sprintf
        "%s uses an absolute path %S — non-portable model" ref_desc path)
      ~hint:(Printf.sprintf
        "use a path relative to the .camdl source file (e.g. %s) so the \
         model runs on any machine" ref_hint_example)
      ();
  let abs_path = resolve_data_path ctx path in
  if not (Sys.file_exists abs_path) then begin
    Diagnostics.error ctx.diags
      ~code:"E200"
      ~loc:Diagnostics.no_loc
      ~message:(Printf.sprintf "data file not found: %s" path)
      ~hint:"check the path is relative to the .camdl source file"
      ();
    None
  end else begin
    (* Record the (as-written, resolved) pair for the dependency file
       [camdlc --emit-deps] writes. Only files that exist and are opened are
       recorded; a missing file was reported as E200 above. *)
    ctx.reads <- (path, abs_path) :: ctx.reads;
    let ext = String.lowercase_ascii (Filename.extension path) in
    let sep = match ext with
      | ".csv" -> ','
      | ".tsv" -> '\t'
      | _ ->
        Diagnostics.error ctx.diags
          ~code:"E205"
          ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf "unrecognized extension '%s' in %s; use .csv or .tsv" ext path)
          ();
        '\t'
    in
    let ic = open_in abs_path in
    (* [Fun.protect] closes the channel on every exit, including an
       exception other than [End_of_file] raised by an I/O error or by a
       callback, which would otherwise leak the file descriptor. *)
    let result = Fun.protect ~finally:(fun () -> close_in_noerr ic) (fun () ->
      (* The header is the first line that is neither blank nor a [#]
         comment, so a leading block of provenance comments (source URL,
         fetch date) is allowed; comment and blank lines among the data rows
         are skipped the same way below. [row_num] counts physical lines, so
         a row's diagnostic names its line in the file even when comments
         precede the header. *)
      let row_num = ref 0 in
      let is_comment_or_blank line =
        line = "" || (String.length line > 0 && line.[0] = '#')
      in
      let rec read_header () =
        let raw_line = input_line ic in   (* raises End_of_file at EOF *)
        incr row_num;
        let line = String.trim raw_line in
        if is_comment_or_blank line then read_header ()
        else List.map String.trim (split_by sep line)
      in
      try
        let header_cols = read_header () in
        on_header header_cols;
        (try while true do
          let raw_line = input_line ic in
          incr row_num;
          let line = String.trim raw_line in
          if not (is_comment_or_blank line) then begin
            let cols = split_by sep line in
            on_row !row_num cols
          end
        done with End_of_file -> ());
        on_done ()
      with End_of_file ->
        Diagnostics.error ctx.diags
          ~code:"E210"
          ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf "%s: file is empty (no header row)" path)
          ();
        on_done ()
    ) in
    Some result
  end

(** Strip a leading UTF-8 BOM (0xEF 0xBB 0xBF) if present. *)
let strip_utf8_bom s =
  if String.length s >= 3
     && Char.code s.[0] = 0xEF
     && Char.code s.[1] = 0xBB
     && Char.code s.[2] = 0xBF
  then String.sub s 3 (String.length s - 3)
  else s

(** Strip only trailing CR/LF line endings, never trailing tabs or spaces, so a
    trailing blank TSV cell stays a blank field rather than a short row. *)
let strip_line_ending s =
  let n = ref (String.length s) in
  while !n > 0 && (s.[!n - 1] = '\r' || s.[!n - 1] = '\n') do
    decr n
  done;
  String.sub s 0 !n

(** Trim ASCII spaces (0x20) around a cell or header field. *)
let trim_spaces s =
  let len = String.length s in
  let i = ref 0 in
  while !i < len && s.[!i] = ' ' do incr i done;
  let j = ref len in
  while !j > !i && s.[!j - 1] = ' ' do decr j done;
  String.sub s !i (!j - !i)

let is_blank_or_comment_line raw =
  let s = String.trim raw in
  s = "" || s.[0] = '#'

(** Whether a string has the shape of an ISO calendar date (`YYYY-MM-DD`). *)
let looks_like_iso_date s =
  String.length s = 10
  && s.[4] = '-' && s.[7] = '-'
  && let is_digit c = c >= '0' && c <= '9' in
     is_digit s.[0] && is_digit s.[1] && is_digit s.[2] && is_digit s.[3]
     && is_digit s.[5] && is_digit s.[6] && is_digit s.[8] && is_digit s.[9]

let table_kind_accepts (k : param_type) (v : float) : bool =
  if not (Float.is_finite v) then false
  else match k with
    | PRate | PPositive | PCount | PDuration -> v >= 0.0
    | PProbability -> v >= 0.0 && v <= 1.0
    | PReal | PInstant -> true

let table_kind_range_desc = function
  | PRate | PPositive | PCount | PDuration -> "[0, inf)"
  | PProbability -> "[0, 1]"
  | PReal | PInstant -> "a finite number"

let table_kind_label = function
  | PRate -> "rate" | PProbability -> "probability" | PPositive -> "positive"
  | PCount -> "count" | PReal -> "real" | PInstant -> "instant" | PDuration -> "duration"

(** Load a `read(path, ...)` long-format table file using header-based column
    matching (proposal 2026-11-30 §4). Matches each axis by its label and the
    value column by [td.tname], checks levels, kind range, finiteness before
    and after scaling, duplicate headers, row widths, and unread
    dimension-named columns (unless listed in [ignore_cols]). *)
let load_table_file ctx path ~(td : table_decl) ~(loc : Diagnostics.loc)
    ~(scale : float) ~(default_val : float option) ~(default_empty_list : bool)
    ~(ignore_cols : string list) : Ir.table_values =
  let axis_info = List.map (fun (a : table_axis_decl) ->
    (a.ta_label, a.ta_dim, dim_levels_or_empty ctx a.ta_dim)
  ) td.taxes in
  let n_axes = List.length axis_info in
  let dim_sizes = List.map (fun (_, _, lvs) -> List.length lvs) axis_info in
  let total = if n_axes = 0 then 1 else List.fold_left ( * ) 1 dim_sizes in
  let strides = Array.make n_axes 1 in
  for i = n_axes - 2 downto 0 do
    strides.(i) <- strides.(i + 1) * (List.nth dim_sizes (i + 1))
  done;

  (* Open file using the same path resolution, W104, E200, E205 and depfile
     recording as [read_csv_rows]. *)
  if not (Filename.is_relative path) then
    Diagnostics.warning ctx.diags
      ~code:"W104" ~loc
      ~message:(Printf.sprintf "read() uses an absolute path %S — non-portable model" path)
      ~hint:"use a path relative to the .camdl source file (e.g. read(\"data/contact.tsv\")) \
             so the model runs on any machine"
      ();
  let abs_path = resolve_data_path ctx path in
  if not (Sys.file_exists abs_path) then begin
    Diagnostics.error ctx.diags
      ~code:"E200" ~loc
      ~message:(Printf.sprintf "data file not found: %s" path)
      ~hint:"check the path is relative to the .camdl source file"
      ();
    match td.tcell with
    | TCellOne -> Ir.Scalars (List.init total (fun _ -> Ir.Const 0.0))
    | TCellList -> Ir.Lists { offsets = List.init (total + 1) (fun _ -> 0); values = [] }
  end else begin
    ctx.reads <- (path, abs_path) :: ctx.reads;
    let ext = String.lowercase_ascii (Filename.extension path) in
    let sep_opt = match ext with
      | ".csv" -> Some ','
      | ".tsv" -> Some '\t'
      | _ ->
        Diagnostics.error ctx.diags
          ~code:"E205" ~loc
          ~message:(Printf.sprintf "unrecognized extension '%s' in %s; use .csv or .tsv" ext path)
          ();
        None
    in
    match sep_opt with
    | None ->
      (match td.tcell with
       | TCellOne -> Ir.Scalars (List.init total (fun _ -> Ir.Const 0.0))
       | TCellList -> Ir.Lists { offsets = List.init (total + 1) (fun _ -> 0); values = [] })
    | Some sep ->
      let ic = open_in abs_path in
      Fun.protect ~finally:(fun () -> close_in_noerr ic) (fun () ->
        let row_num = ref 0 in
        let rec read_header () =
          let raw = input_line ic in
          incr row_num;
          let raw = if !row_num = 1 then strip_utf8_bom raw else raw in
          let line = strip_line_ending raw in
          if is_blank_or_comment_line line then read_header ()
          else List.map trim_spaces (split_by sep line)
        in
        match (try Some (read_header ()) with End_of_file -> None) with
        | None ->
          Diagnostics.error ctx.diags
            ~code:"E210" ~loc
            ~message:(Printf.sprintf "%s: file is empty (no header row)" path)
            ();
          (match td.tcell with
           | TCellOne -> Ir.Scalars (List.init total (fun _ -> Ir.Const 0.0))
           | TCellList -> Ir.Lists { offsets = List.init (total + 1) (fun _ -> 0); values = [] })
        | Some header_cols ->
          let n_header = List.length header_cols in
          let header_ok = ref true in
          (* Duplicate headers anywhere in the file are refused. *)
          let seen_hdr = Hashtbl.create n_header in
          List.iter (fun h ->
            if h = "" then begin
              header_ok := false;
              Diagnostics.error ctx.diags ~code:"E383" ~loc
                ~message:(Printf.sprintf "%s: header contains a blank column name" path) ()
            end else if Hashtbl.mem seen_hdr h then begin
              header_ok := false;
              Diagnostics.error ctx.diags ~code:"E383" ~loc
                ~message:(Printf.sprintf "%s: duplicate column header '%s'" path h)
                ~hint:"every column in the header must have a unique name" ()
            end else Hashtbl.replace seen_hdr h ()
          ) header_cols;
          let col_index name = List.find_index (fun h -> h = name) header_cols in
          let expected_headers = List.map (fun (lbl, _, _) -> lbl) axis_info @ [td.tname] in
          let axis_col_idxs = List.map (fun (lbl, _, _) ->
            match col_index lbl with
            | Some i -> Some i
            | None ->
              header_ok := false;
              Diagnostics.error ctx.diags ~code:"E383" ~loc
                ~message:(Printf.sprintf
                  "%s: table '%s' expects axis column '%s', but the file's headers are: %s"
                  path td.tname lbl (String.concat ", " header_cols))
                ~hint:(Printf.sprintf "expected headers: %s (rename the file column or label the axis)"
                         (String.concat ", " expected_headers))
                ();
              None
          ) axis_info in
          let val_col_idx = match col_index td.tname with
            | Some i -> Some i
            | None ->
              header_ok := false;
              Diagnostics.error ctx.diags ~code:"E383" ~loc
                ~message:(Printf.sprintf
                  "%s: table '%s' expects value column '%s', but the file's headers are: %s"
                  path td.tname td.tname (String.concat ", " header_cols))
                ~hint:(Printf.sprintf "expected headers: %s (name the table for the column, or rename the column in the file)"
                         (String.concat ", " expected_headers))
                ();
              None
          in
          (* Check ignore = [...] entries against file headers. *)
          List.iter (fun ig ->
            if not (List.mem ig header_cols) then begin
              header_ok := false;
              Diagnostics.error ctx.diags ~code:"E383" ~loc
                ~message:(Printf.sprintf
                  "%s: table '%s' lists '%s' in `ignore = [...]`, but the file has no column '%s' (headers: %s)"
                  path td.tname ig ig (String.concat ", " header_cols))
                ~hint:"remove the stale entry from `ignore = [...]` or fix the column name" ()
            end
          ) ignore_cols;
          (* Refuse unread columns named after any declared dimension not on this table,
             unless acknowledged via `ignore = [...]`. *)
          let declared_dims = Domain_registry.names ctx.domains in
          let table_dims_set = List.map (fun (_, d, _) -> d) axis_info in
          List.iter (fun h ->
            if not (List.mem h expected_headers)
               && List.mem h declared_dims
               && not (List.mem h table_dims_set)
               && not (List.mem h ignore_cols) then begin
              header_ok := false;
              Diagnostics.error ctx.diags ~code:"E383" ~loc
                ~message:(Printf.sprintf
                  "%s: unread column '%s' matches declared dimension '%s', which is not an axis of table '%s'"
                  path h h td.tname)
                ~hint:(Printf.sprintf
                  "add `[%s]` as an axis of '%s', remove column '%s' from the file, \
                   or acknowledge it as metadata with `ignore = [\"%s\"]`"
                  h td.tname h h)
                ()
            end
          ) header_cols;

          if not !header_ok then begin
            match td.tcell with
            | TCellOne -> Ir.Scalars (List.init total (fun _ -> Ir.Const 0.0))
            | TCellList -> Ir.Lists { offsets = List.init (total + 1) (fun _ -> 0); values = [] }
          end else begin
            let axis_cols = Array.of_list (List.map Option.get axis_col_idxs) in
            let axis_arr = Array.of_list axis_info in
            let val_col = Option.get val_col_idx in

            let scalar_arr =
              match td.tcell with
              | TCellOne ->
                let init = match default_val with Some f -> f *. scale | None -> Float.nan in
                Array.make total init
              | TCellList -> [||]
            in
            let set_flags = Array.make total false in
            let list_buckets =
              match td.tcell with
              | TCellList -> Array.init total (fun _ -> ref [])
              | TCellOne -> [||]
            in

            let parse_value_cell rnum cell_raw =
              let cell = trim_spaces cell_raw in
              if cell = "" then begin
                Diagnostics.error ctx.diags ~code:"E209" ~loc
                  ~message:(Printf.sprintf "%s row %d column '%s': blank value" path rnum td.tname) ();
                None
              end else
                let raw_opt = match float_of_string_opt cell with
                  | Some f ->
                    if not (Float.is_finite f) then begin
                      Diagnostics.error ctx.diags ~code:"E382" ~loc
                        ~message:(Printf.sprintf
                          "%s row %d column '%s': value '%s' for table '%s' is not finite"
                          path rnum td.tname cell td.tname) ();
                      None
                    end else Some f
                  | None ->
                    (match td.tkind, ctx.origin with
                     | PInstant, Some origin_str ->
                       (try Some (parse_date_to_float origin_str cell ctx.time_unit)
                        with Failure msg | Invalid_argument msg ->
                          Diagnostics.error ctx.diags ~code:"E209" ~loc
                            ~message:(Printf.sprintf
                              "%s row %d column '%s': expected a number or ISO date (YYYY-MM-DD), got '%s' (%s)"
                              path rnum td.tname cell msg) ();
                          None)
                     | PInstant, None when looks_like_iso_date cell ->
                       Diagnostics.error ctx.diags ~code:"E209" ~loc
                         ~message:(Printf.sprintf
                           "%s row %d column '%s': date cell '%s' needs a top-level `origin = date(...)` to resolve"
                           path rnum td.tname cell)
                         ~hint:"add `origin = date(\"YYYY-MM-DD\")` to the model, or supply numbers in model time" ();
                       None
                     | PDuration, _ when looks_like_iso_date cell ->
                       Diagnostics.error ctx.diags ~code:"E209" ~loc
                         ~message:(Printf.sprintf
                           "%s row %d column '%s': ISO date '%s' is not valid in a `duration` table"
                           path rnum td.tname cell)
                         ~hint:"a `duration` is a length of time, not a calendar date; use `instant` for dates" ();
                       None
                     | PInstant, None ->
                       Diagnostics.error ctx.diags ~code:"E209" ~loc
                         ~message:(Printf.sprintf
                           "%s row %d column '%s': expected a number or ISO date (YYYY-MM-DD), got '%s'"
                           path rnum td.tname cell) ();
                       None
                     | _, _ ->
                       Diagnostics.error ctx.diags ~code:"E209" ~loc
                         ~message:(Printf.sprintf
                           "%s row %d column '%s': expected a number, got '%s'"
                           path rnum td.tname cell) ();
                       None)
                in
                match raw_opt with
                | None -> None
                | Some raw_v ->
                  if not (table_kind_accepts td.tkind raw_v) then begin
                    Diagnostics.error ctx.diags ~code:"E382" ~loc
                      ~message:(Printf.sprintf
                        "%s row %d: value %g for table '%s' (kind '%s') is outside %s"
                        path rnum raw_v td.tname (table_kind_label td.tkind)
                        (table_kind_range_desc td.tkind)) ();
                    None
                  end else begin
                    let scaled = raw_v *. scale in
                    if not (Float.is_finite scaled) then begin
                      Diagnostics.error ctx.diags ~code:"E382" ~loc
                        ~message:(Printf.sprintf
                          "%s row %d: value %g for table '%s' overflows after unit conversion (scale %g)"
                          path rnum raw_v td.tname scale) ();
                      None
                    end else Some scaled
                  end
            in

            let rec read_rows () =
              match (try Some (input_line ic) with End_of_file -> None) with
              | None -> ()
              | Some raw ->
                incr row_num;
                let line = strip_line_ending raw in
                if not (is_blank_or_comment_line line) then begin
                  let cols = Array.of_list (split_by sep line) in
                  let ncols = Array.length cols in
                  if ncols <> n_header then begin
                    Diagnostics.error ctx.diags ~code:"E206" ~loc
                      ~message:(Printf.sprintf "%s row %d: expected %d column(s) to match header, got %d"
                        path !row_num n_header ncols) ()
                  end else begin
                    let flat_idx = ref 0 in
                    let ok = ref true in
                    for i = 0 to n_axes - 1 do
                      let (lbl, dname, levels) = axis_arr.(i) in
                      let cell = trim_spaces cols.(axis_cols.(i)) in
                      match List.find_index (fun v -> v = cell) levels with
                      | Some idx -> flat_idx := !flat_idx + idx * strides.(i)
                      | None ->
                        Diagnostics.error ctx.diags ~code:"E207" ~loc
                          ~message:(Printf.sprintf
                            "'%s' in column '%s' (row %d) of %s is not a valid '%s' level"
                            cell lbl !row_num path dname) ();
                        ok := false
                    done;
                    if !ok then begin
                      let idx = !flat_idx in
                      match td.tcell with
                      | TCellOne ->
                        if set_flags.(idx) then
                          Diagnostics.error ctx.diags ~code:"E208" ~loc
                            ~message:(Printf.sprintf "%s row %d: duplicate key for table '%s'" path !row_num td.tname) ()
                        else begin
                          set_flags.(idx) <- true;
                          match parse_value_cell !row_num cols.(val_col) with
                          | Some v -> scalar_arr.(idx) <- v
                          | None -> ()
                        end
                      | TCellList ->
                        set_flags.(idx) <- true;
                        match parse_value_cell !row_num cols.(val_col) with
                        | Some v -> list_buckets.(idx) := Ir.Const v :: !(list_buckets.(idx))
                        | None -> ()
                    end
                  end
                end;
                read_rows ()
            in
            read_rows ();

            let coord_string idx =
              let coords = ref [] in
              let rem = ref idx in
              for i = 0 to n_axes - 1 do
                let q = !rem / strides.(i) in
                rem := !rem mod strides.(i);
                let (lbl, _, levels) = axis_arr.(i) in
                let level = if q < List.length levels then List.nth levels q else "?" in
                coords := (lbl ^ "=" ^ level) :: !coords
              done;
              String.concat ", " (List.rev !coords)
            in

            match td.tcell with
            | TCellOne ->
              if default_val = None then begin
                for idx = 0 to total - 1 do
                  if not set_flags.(idx) then
                    Diagnostics.error ctx.diags ~code:"E211" ~loc
                      ~message:(Printf.sprintf "missing entry for (%s) in %s for table '%s'"
                        (coord_string idx) path td.tname)
                      ~hint:"add the missing row or pass `default = VALUE` to `read(...)`" ()
                done
              end;
              for i = 0 to total - 1 do
                if Float.is_nan scalar_arr.(i) then scalar_arr.(i) <- 0.0
              done;
              Ir.Scalars (Array.to_list (Array.map (fun f -> Ir.Const f) scalar_arr))
            | TCellList ->
              if n_axes > 0 && not default_empty_list then begin
                for idx = 0 to total - 1 do
                  if not set_flags.(idx) then
                    Diagnostics.error ctx.diags ~code:"E211" ~loc
                      ~message:(Printf.sprintf "no rows for (%s) in %s for list table '%s'"
                        (coord_string idx) path td.tname)
                      ~hint:"add rows for that level, or pass `default = []` if an empty list is intended" ()
                done
              end;
              let offsets_rev = ref [0] in
              let values_rev = ref [] in
              let cur = ref 0 in
              for idx = 0 to total - 1 do
                let cell_vals = List.rev !(list_buckets.(idx)) in
                List.iter (fun e -> values_rev := e :: !values_rev; incr cur) cell_vals;
                offsets_rev := !cur :: !offsets_rev
              done;
              Ir.Lists { offsets = List.rev !offsets_rev; values = List.rev !values_rev }
          end
      )
  end

(* Convert an Ast.loc into a Diagnostics.loc. If the AST loc's file
   field is empty (parser didn't know the filename), substitute the
   ctx's filename so diagnostics show the correct `file:line:col`
   header. *)
let diag_loc_of_ast_ctx ctx (l : Ast.loc) : Diagnostics.loc =
  let file = if l.file = "" then ctx.filename else l.file in
  { Diagnostics.file; line = l.line; col = l.col;
    end_line = l.end_line; end_col = l.end_col }

(** Map a (possibly expansion-mangled) symbol back to the source loc of its
    base declaration, by the same prefix convention expansion uses (`base`,
    or `base_<stratum>…`). [Diagnostics.no_loc] if no base decl matches (e.g.
    the symbol is an unknown reference, not a declared name). *)
let find_decl_loc ctx ~(decls : 'a list) ~(name_of : 'a -> string)
    ~(loc_of : 'a -> Ast.loc) (name : string) : Diagnostics.loc =
  match
    List.find_opt (fun d -> is_expansion_of ~base:(name_of d) name) decls
  with
  | Some d -> diag_loc_of_ast_ctx ctx (loc_of d)
  | None -> Diagnostics.no_loc

(* Per-kind loc lookups over the retained base declarations. The decls keep
   their source locs and are never overwritten to the expanded set, so these
   resolve an IR symbol (possibly stratified) back to its declaration line. *)
let compartment_loc ctx name =
  find_decl_loc ctx ~decls:ctx.comp_decls
    ~name_of:(fun (c : compartment_decl) -> c.cname)
    ~loc_of:(fun c -> c.cloc) name

let derived_loc ctx name =
  match List.find_opt (fun (dc : derived_compartment_decl) -> dc.dcname = name) ctx.derived_decls with
  | Some dc -> diag_loc_of_ast_ctx ctx dc.dcloc
  | None -> Diagnostics.no_loc

let transition_loc ctx name =
  find_decl_loc ctx ~decls:ctx.orig_transitions
    ~name_of:(fun (t : transition_decl) -> t.trname)
    ~loc_of:(fun t -> t.trloc) name

let prior_sources ctx = List.rev ctx.prior_sources

let typed_let_uses ctx = List.rev ctx.typed_let_uses

let define_dims ctx = List.rev ctx.define_dims

let lowered_sources ctx = List.rev ctx.lowered_sources

(* The cell dimension each unit-annotated table declares, for the dimension
   checker (the IR keeps only the scaled values). *)
let table_unit_dims ctx = List.rev ctx.table_unit_dims

let let_loc ctx name =
  match List.find_opt (fun (lb : let_binding) -> lb.lname = name) ctx.let_bindings with
  | Some lb -> diag_loc_of_ast_ctx ctx lb.lloc
  | None -> Diagnostics.no_loc

let param_loc ctx name =
  find_decl_loc ctx ~decls:ctx.param_decls
    ~name_of:(function PScalar s -> s.pname | PIndexed s -> s.pname)
    ~loc_of:(function PScalar s -> s.ploc | PIndexed s -> s.ploc) name

let obs_loc ctx name =
  find_decl_loc ctx ~decls:ctx.obs_decls
    ~name_of:(fun (o : obs_decl) -> o.oname)
    ~loc_of:(fun o -> o.oloc) name

(* A forcing by IR name (an indexed forcing expands to one per stratum), and a
   table by any of the names its declaration gives it. *)
let forcing_loc ctx name =
  find_decl_loc ctx ~decls:ctx.func_decls
    ~name_of:(fun (f : func_decl) -> f.fname)
    ~loc_of:(fun f -> f.fspan) name

let noise_loc ctx name =
  find_decl_loc ctx ~decls:ctx.noise_decls
    ~name_of:(fun (n : noise_decl) -> n.ndname)
    ~loc_of:(fun n -> n.ndloc) name

let balance_loc ctx =
  match ctx.balance_decl with
  | Some bd -> diag_loc_of_ast_ctx ctx bd.bspan
  | None -> Diagnostics.no_loc

let table_loc ctx name =
  match List.find_opt (fun (td : table_decl) -> td.tname = name)
          ctx.table_decls with
  | Some td -> diag_loc_of_ast_ctx ctx td.tloc
  | None -> Diagnostics.no_loc

(* Scheduled interventions and events share [intervention_decl] and both lower
   into [model.interventions], so one lookup spans both blocks. *)
let interv_loc ctx name =
  match
    find_decl_loc ctx ~decls:(ctx.interv_decls @ ctx.event_decls)
      ~name_of:(fun (iv : intervention_decl) -> iv.ivname)
      ~loc_of:(fun iv -> iv.ivloc) name
  with
  | l when l.Diagnostics.line > 0 -> l
  | _ ->
    (* A reactive trigger lowers into the same list of interventions. *)
    find_decl_loc ctx ~decls:ctx.reactive_decls
      ~name_of:(fun (rx : reactive_decl) -> rx.rxname)
      ~loc_of:(fun rx -> rx.rxloc) name

let quantity_loc ctx name =
  find_decl_loc ctx ~decls:ctx.quantity_decls
    ~name_of:(fun (q : Ast.quantity_decl) -> q.qd_name)
    ~loc_of:(fun q -> q.qd_loc) name

(* A contrast's declaration by its name, for diagnostics on the IR, which has
   no source locations. The match is exact because a contrast is not
   expanded over dimensions. *)
let contrast_loc ctx name =
  match List.find_opt (fun (c : contrast_decl) -> c.cd_name = name) ctx.contrast_decls with
  | Some c -> diag_loc_of_ast_ctx ctx c.cd_loc
  | None -> Diagnostics.no_loc

let reparam_loc ctx name =
  match List.find_opt (fun (r : reparam_decl) -> r.rp_name = name) ctx.reparam_decls with
  | Some r -> diag_loc_of_ast_ctx ctx r.rp_loc
  | None -> Diagnostics.no_loc

let reparam_to_model_loc ctx map_name target_name =
  match List.find_opt (fun (r : reparam_decl) -> r.rp_name = map_name) ctx.reparam_decls with
  | None -> Diagnostics.no_loc
  | Some r ->
    (match List.find_opt (fun (a : map_assign) -> a.ma_lhs = target_name) r.rp_to_model with
     | Some a -> diag_loc_of_ast_ctx ctx a.ma_loc
     | None -> diag_loc_of_ast_ctx ctx r.rp_loc)

(* Distinct external data files opened during expansion, as (as-written,
   resolved) pairs in first-seen order. Deduped by resolved path: the same
   file may be read once per stratum level (file-backed indexed forcings,
   DRead dimensions), and the dependency file [camdlc --emit-deps] writes
   lists each file once. *)
let reads ctx =
  let seen = Hashtbl.create 16 in
  List.filter (fun (_, resolved) ->
    if Hashtbl.mem seen resolved then false
    else (Hashtbl.add seen resolved (); true))
    (List.rev ctx.reads)

(* SHA-256 of an already-read data file's bytes, memoised on the resolved path
   ([ctx.file_sha256]). Returns [None] when the file cannot be opened again
   after it was read. That is a change to the file system during the
   compile, not a modelling error, so the caller records no hash and the
   compile goes on. *)
let file_sha256 ctx ~resolved =
  match Hashtbl.find_opt ctx.file_sha256 resolved with
  | Some h -> Some h
  | None ->
    (match Sha256.hex_of_file resolved with
     | h -> Hashtbl.add ctx.file_sha256 resolved h; Some h
     | exception Sys_error _ -> None)

let reserved_time_names = ["t"; "t_start"; "t_end"; "dt"]
let reserved_math_names = ["pi"; "e"]

let check_reserved ?(loc = Diagnostics.no_loc) ctx name kind =
  if List.mem name reserved_time_names then
    Diagnostics.error ctx.diags ~code:"E100" ~loc
      ~message:(Printf.sprintf "%s name '%s' is reserved for simulation time" kind name)
      ~hint:"choose a different name" ()
  else if List.mem name reserved_math_names then
    Diagnostics.error ctx.diags ~code:"E100" ~loc
      ~message:(Printf.sprintf "%s name '%s' is reserved (math constant)" kind name)
      ~hint:"choose a different name" ()

let unit_lit_to_string = function
  | Days -> "days" | Weeks -> "weeks" | Months -> "months" | Years -> "years"
  | PerDay -> "per_day" | PerWeek -> "per_week" | PerMonth -> "per_month" | PerYear -> "per_year"
  | Count -> "count" | Ratio -> "ratio"

(* The top-level [time_unit] is the unit of model time, so it must be a
   duration. The grammar accepts any unit literal, and a rate, count or ratio
   unit has no number of days ([days_per] raises [Invalid_argument] on one).
   Refused here, at the declaration, a mistake is reported with its location;
   left alone it would compile, with a meaningless time unit in the IR, unless
   some later conversion raised, which the driver reports as an unlocated
   E001.

   ['months] and ['years] pass this check; the restriction on calendar units
   in a model with an origin (E320) applies separately.

   Returns the unit expansion continues with. A unit that is not a duration
   is reported as E228 and replaced by ['days], so that no later conversion
   raises and the reported cause stays E228. The compile still fails. *)
let checked_time_unit ctx ~loc u =
  match u with
  | Days | Weeks | Months | Years -> u
  | PerDay | PerWeek | PerMonth | PerYear | Count | Ratio ->
    Diagnostics.error ctx.diags ~code:"E228" ~loc
      ~message:(Printf.sprintf
        "`time_unit = '%s` is not a duration unit — the model clock must be \
         a length of time" (unit_lit_to_string u))
      ~hint:"use 'days, 'weeks, 'months or 'years; rate units like 'per_day \
             belong on parameters, not on time_unit"
      ();
    Days

(* A declaration the model may contain once, as the English name the E140
   message uses, with its span; [None] for a repeatable block, whose entries
   are joined. The model-level `#'` doc is single by the grammar: only the
   head of the file can produce one. *)
let singleton_declaration : declaration -> (string * loc) option = function
  | DTimeUnit (_, l)   -> Some ("`time_unit`", l)
  | DDescription (_, l) -> Some ("`description`", l)
  | DOrigin (_, l)     -> Some ("`origin`", l)
  | DSimulate sd       -> Some ("`simulate { }`", sd.sim_span)
  | DOutput od         -> Some ("`output { }`", od.out_span)
  | DBalance bd        -> Some ("`balance { }`", bd.bspan)
  | _ -> None

let collect_declarations ctx decls =
  (* Each singleton declaration fills one field of the context, so a second
     one would replace the first without a word. It is refused at the second,
     pointing at the first, and the first is kept. *)
  let seen : (string, loc) Hashtbl.t = Hashtbl.create 8 in
  let repeated d =
    match singleton_declaration d with
    | None -> false
    | Some (what, l) ->
      (match Hashtbl.find_opt seen what with
       | None -> Hashtbl.replace seen what l; false
       | Some first ->
         Diagnostics.error ctx.diags ~code:"E140" ~loc:(diag_loc_of_ast_ctx ctx l)
           ~message:(Printf.sprintf "%s is declared twice" what)
           ~related:[(diag_loc_of_ast_ctx ctx first, "first declared here")]
           ~hint:(Printf.sprintf
             "a model has one %s; delete the one that is out of date, or \
              merge the two into one" what)
           ();
         true)
  in
  (* Use List.rev_append (prepend reversed chunk) during iteration, then
     reverse each list once at the end.  This avoids O(n) per append. *)
  List.iter (fun d -> if not (repeated d) then match d with
    | DTimeUnit (u, l)   ->
      ctx.time_unit <- checked_time_unit ctx ~loc:(diag_loc_of_ast_ctx ctx l) u
    | DDescription (s, _) -> ctx.description <- Some s
    | DModelDoc d        -> ctx.model_doc <- Some d
    | DOrigin (s, _)     -> ctx.origin <- Some s
    | DDimensions es     -> ctx.dim_decls <- List.rev_append es ctx.dim_decls
    | DCompartments items ->
      List.iter (function
        | CompSimulated (c : compartment_decl) ->
          check_reserved ctx ~loc:(diag_loc_of_ast_ctx ctx c.cloc) c.cname "compartment";
          ctx.comp_decls <- c :: ctx.comp_decls
        | CompDerived (dc : derived_compartment_decl) ->
          check_reserved ctx ~loc:(diag_loc_of_ast_ctx ctx dc.dcloc) dc.dcname "derived compartment";
          ctx.derived_decls <- dc :: ctx.derived_decls) items
    | DParameters ps     ->
      List.iter (fun p -> match p with
        | PScalar s  -> check_reserved ctx ~loc:(diag_loc_of_ast_ctx ctx s.ploc) s.pname "parameter"
        | PIndexed s -> check_reserved ctx ~loc:(diag_loc_of_ast_ctx ctx s.ploc) s.pname "parameter") ps;
      ctx.param_decls <- List.rev_append ps ctx.param_decls
    | DLet lb            ->
      check_reserved ctx lb.lname "let binding";
      ctx.let_bindings <- lb :: ctx.let_bindings
    | DStratify sd       ->
      ctx.stratifies <- sd :: ctx.stratifies
    | DTransitions trs   -> ctx.transitions <- List.rev_append trs ctx.transitions
    | DInit ies          -> ctx.init_entries <- List.rev_append ies ctx.init_entries
    | DSimulate sd       -> ctx.simulate <- Some sd
    | DODE odes          -> ctx.ode_decls <- List.rev_append odes ctx.ode_decls
    | DForcing fs        -> ctx.func_decls <- List.rev_append fs ctx.func_decls
    | DNoise ns          ->
      List.iter (fun (n : noise_decl) ->
        check_reserved ctx ~loc:(diag_loc_of_ast_ctx ctx n.ndloc) n.ndname "noise driver") ns;
      ctx.noise_decls <- List.rev_append ns ctx.noise_decls
    | DObservations obs  -> ctx.obs_decls <- List.rev_append obs ctx.obs_decls
    | DInterventions ivs -> ctx.interv_decls <- List.rev_append ivs ctx.interv_decls
    | DOutput od         -> ctx.output_decl <- Some od
    | DTables tds        -> ctx.table_decls <- List.rev_append tds ctx.table_decls
    | DTimepoints tps    -> ctx.timepoint_decls <- List.rev_append tps ctx.timepoint_decls
    | DScenarios ss      -> ctx.scenario_decls <- List.rev_append ss ctx.scenario_decls
    | DBalance bd        -> ctx.balance_decl <- Some bd
    | DEvents evs        -> ctx.event_decls <- List.rev_append evs ctx.event_decls
    | DReactiveInterventions rxs -> ctx.reactive_decls <- List.rev_append rxs ctx.reactive_decls
    | DQuantities qs     -> ctx.quantity_decls <- List.rev_append qs ctx.quantity_decls
    | DContrasts cs      -> ctx.contrast_decls <- List.rev_append cs ctx.contrast_decls
    | DReparameterizations rps -> ctx.reparam_decls <- List.rev_append rps ctx.reparam_decls
  ) decls;
  (* Reverse all accumulated lists to restore declaration order *)
  ctx.dim_decls      <- List.rev ctx.dim_decls;
  ctx.comp_decls     <- List.rev ctx.comp_decls;
  ctx.derived_decls  <- List.rev ctx.derived_decls;
  ctx.param_decls    <- List.rev ctx.param_decls;
  ctx.let_bindings   <- List.rev ctx.let_bindings;
  ctx.stratifies     <- List.rev ctx.stratifies;
  ctx.transitions    <- List.rev ctx.transitions;
  ctx.init_entries   <- List.rev ctx.init_entries;
  ctx.ode_decls      <- List.rev ctx.ode_decls;
  ctx.func_decls     <- List.rev ctx.func_decls;
  ctx.noise_decls    <- List.rev ctx.noise_decls;
  ctx.obs_decls      <- List.rev ctx.obs_decls;
  ctx.interv_decls   <- List.rev ctx.interv_decls;
  ctx.table_decls    <- List.rev ctx.table_decls;
  ctx.scenario_decls <- List.rev ctx.scenario_decls;
  ctx.event_decls    <- List.rev ctx.event_decls;
  ctx.quantity_decls <- List.rev ctx.quantity_decls;
  ctx.contrast_decls <- List.rev ctx.contrast_decls;
  ctx.reparam_decls  <- List.rev ctx.reparam_decls;
  ctx.timepoint_decls <- List.rev ctx.timepoint_decls;
  ctx.orig_transitions <- ctx.transitions;
  ctx.written_rates <- List.filter_map (fun (t : transition_decl) ->
    match t.trdyn with Rate e -> Some (t.trname, e) | Via _ -> None) ctx.transitions

(* ── Staged-residence (`via`) lowering pre-pass ──────────────────────────────

   A [via law(...)] transition is rewritten to the stratified [consecutive]
   staging a modeller could write by hand; the golden
   [ocaml/golden/seir_erlang.camdl] is that form. The pass runs on the syntax
   tree in [ctx] after [collect_declarations] and before
   [resolve_dimensions] and [check_declaration_names], so every later step
   (stratification, [consecutive] expansion, the rule that a bare name sums
   over strata, the rule that stoichiometry carries every index, autodiff)
   sees ordinary compartments and transitions. [via] adds no IR construct.

   [erlang] and [hyper_erlang] are lowered; any other law ([coxian],
   [fixed], ...) is E243, and [hyper_erlang] on a stratified source is E248.
   An [erlang] source may itself be stratified (age by stage). A bare
   reference to the staged source sums over the stages as any bare name
   does; a reference with only the population indices ([I[a]] in an
   age-structured force of infection) is rewritten by [sum_staged_refs] into
   the explicit sum [sum(__s in __stage, I[a, __s])]. *)

(** The stage dimension the lowering of the [via erlang] transition [trname]
    generates. The `__` prefix keeps it apart from the dimensions a model
    declares. *)
let via_stage_dim (trname : string) : string = Printf.sprintf "__%s_stage" trname

(** The levels of a stage dimension of [k] stages, in dwell order. *)
let via_stage_levels (k : int) : string list =
  List.init k (fun i -> Printf.sprintf "s%d" (i + 1))

(* A `to = <compartment>` branch destination is written as a bare compartment
   identifier — `to = D` or `to = D[a]`. Lift it to a [stoich_ref]. Anything
   else (a number, an arithmetic expr) is rejected: a destination is a
   compartment, not a value. *)
let stoich_ref_of_to_expr (e : expr) : (stoich_ref, string) result =
  match e with
  | EIdent (n, _)   -> Ok (n, [])
  | EIndex (n, idx, _) -> Ok (n, idx)
  | _ -> Error "must be a compartment name (e.g. `to = D` or `to = D[a]`)"

(* ── Unit conversion ─────────────────────────────────────────────────────── *)

(* The number of days in each time unit, with the Gregorian average year of
   365.2425 days and a month of a twelfth of that. Every conversion between
   units goes through days. [parse_date_to_float] above repeats the table and
   must agree with it. *)
let days_per = function
  | Days     -> 1.0              | PerDay   -> 1.0
  | Weeks    -> 7.0              | PerWeek  -> 7.0
  | Months   -> 365.2425 /. 12.0 | PerMonth -> 365.2425 /. 12.0
  | Years    -> 365.2425          | PerYear  -> 365.2425
  | Count | Ratio ->
    (* A unit that is not a time has no number of days; callers dispatch
       on the unit's kind and do not pass ['count] or ['ratio]. *)
    invalid_arg "days_per: non-time unit has no time scale"

(* Convert a unit literal expression to a float in the model's declared
   time_unit.  The computation goes through days as the universal intermediate:
     duration:  f 'u  = (f × days_per(u)) / days_per(time_unit)
     rate:      f 'pu = (f / days_per(u)) × days_per(time_unit)

   With time_unit = 'weeks, 80 'days → 80/7 ≈ 11.4 and
   0.3 'per_day → 0.3 × 7 = 2.1. *)
let unit_to_model_time ctx f u =
  let tu = days_per ctx.time_unit in
  match u with
  | Days | Weeks | Months | Years ->
    f *. days_per u /. tu
  | PerDay | PerWeek | PerMonth | PerYear ->
    f /. days_per u *. tu
  | Count | Ratio ->
    (* ['count] and ['ratio] have no time scale, so the value is unchanged.
       Their dimension is given by [unit_lit_to_dim] and, for a forcing,
       stored in [Ir.time_function.dim] for the dimension checker. *)
    f

(* Pure math functions that are safe to evaluate at compile time. *)
let is_const_func = function
  | "exp" | "log" | "sqrt" | "abs" | "floor" | "ceil" -> true
  | "sin" | "cos" | "tanh" -> true
  | _ -> false

let rec is_const_expr = function
  | EConst _ | EUnit _ -> true
  | EUnOp (_, e) -> is_const_expr e
  | EBinOp (_, l, r) -> is_const_expr l && is_const_expr r
  | EFuncCall (fname, args) when is_const_func fname ->
    (* A math function of constants is a constant. The parser writes
       [log], [exp], [sqrt] and the rest as [EFuncCall]; nothing in the
       compiler builds [EUnOp (Log, _)] or the other math operators
       ({!Ast.un_op}). *)
    List.for_all (fun (_, e) -> is_const_expr e) args
  | _ -> false

let rec eval_const_expr ctx = function
  | EConst f -> f
  | EUnit (f, u) -> unit_to_model_time ctx f u
  | EUnOp (Neg, e) -> -. (eval_const_expr ctx e)
  | EUnOp (Total, e) -> eval_const_expr ctx e
  | EUnOp (Exp, e) -> exp (eval_const_expr ctx e)
  | EUnOp (Log, e) -> log (eval_const_expr ctx e)
  | EUnOp (Sqrt, e) -> sqrt (eval_const_expr ctx e)
  | EUnOp (Abs, e) -> abs_float (eval_const_expr ctx e)
  | EUnOp (Floor, e) -> floor (eval_const_expr ctx e)
  | EUnOp (Ceil, e) -> ceil (eval_const_expr ctx e)
  | EUnOp (Sin, e)  -> sin (eval_const_expr ctx e)
  | EUnOp (Cos, e)  -> cos (eval_const_expr ctx e)
  | EUnOp (Tanh, e) -> tanh (eval_const_expr ctx e)
  | EBinOp (Add, l, r) -> eval_const_expr ctx l +. eval_const_expr ctx r
  | EBinOp (Sub, l, r) -> eval_const_expr ctx l -. eval_const_expr ctx r
  | EBinOp (Mul, l, r) -> eval_const_expr ctx l *. eval_const_expr ctx r
  | EBinOp (Div, l, r) -> eval_const_expr ctx l /. eval_const_expr ctx r
  | EBinOp (Pow, l, r) -> eval_const_expr ctx l ** eval_const_expr ctx r
  | EFuncCall (fname, [(_, e)]) when is_const_func fname ->
    let v = eval_const_expr ctx e in
    (match fname with
     | "exp"   -> exp v
     | "log"   -> log v
     | "sqrt"  -> sqrt v
     | "abs"   -> abs_float v
     | "floor" -> floor v
     | "ceil"  -> ceil v
     | "sin"   -> sin v
     | "cos"   -> cos v
     | "tanh"  -> tanh v
     | _       -> 0.0 (* unreachable — is_const_func filters these *))
  | _ -> 0.0  (* unreachable — guarded by is_const_expr *)

(* ── Compile-time constants ──────────────────────────────────────────────── *)

(* The value of an expression known at compile time, for the checks that
   need one before any IR exists: the destination-split weights (E423) and
   the hyper_erlang branch weights (E225). An expression is a compile-time
   constant when [is_const_expr] accepts it once every unindexed `let` it
   names is replaced by that let's body, recursively; `min`, `max` and `mod`
   of constants are folded too. [eval_const_expr] gives the value. [None]
   for anything else: a parameter, a table, a forcing, the state, `t`.

   Lets are looked up in [ctx.let_bindings], the declaration list, because
   the hyper_erlang check runs in the `via` lowering, before the lookup
   tables and the let-cycle check (E201) exist; [visiting] stops a cyclic
   let from recursing (E201 reports it later). Reads no IR, emits nothing. *)
let const_value ctx (e : expr) : float option =
  let rec inline visiting e =
    let both a b k = match inline visiting a, inline visiting b with
      | Some a, Some b -> Some (k a b)
      | _ -> None in
    match e with
    | EConst _ | EUnit _ -> Some e
    | EUnOp (op, a) -> Option.map (fun a -> EUnOp (op, a)) (inline visiting a)
    | EBinOp (op, a, b) -> both a b (fun a b -> EBinOp (op, a, b))
    | EFuncCall (f, [(_, a)]) when is_const_func f ->
      Option.map (fun a -> EFuncCall (f, [("", a)])) (inline visiting a)
    | EFuncCall (("min" | "max" | "mod") as f, [("", a); ("", b)]) ->
      both a b (fun a b ->
        let x = eval_const_expr ctx a and y = eval_const_expr ctx b in
        EConst (match f with
          | "min" -> Float.min x y
          | "max" -> Float.max x y
          | _     -> Float.rem x y))
    | EIdent (n, _) when not (List.mem n visiting) ->
      (match List.find_opt (fun (lb : let_binding) -> lb.lname = n) ctx.let_bindings with
       | Some lb when lb.lindices = [] && lb.lshape = None ->
         inline (n :: visiting) lb.lbody
       | _ -> None)
    | _ -> None
  in
  match inline [] e with
  | Some e' when is_const_expr e' -> Some (eval_const_expr ctx e')
  | _ -> None

(* Build one validated [hyper_branch] from a `branch(...)` call's keyword args.
   Mirrors the erlang validation (stages = pos-int; exactly one of mean/rate)
   plus the branch-only keywords (`label` required; `weight`/`to` optional). An
   unrecognized keyword is rejected (no loose semantics). Returns [None] (after
   firing a located diagnostic naming the transition) on any failure; the
   cross-branch weight/label/count rules are applied by the caller. *)
let hyper_branch_of_call ctx (tr : transition_decl) (bargs : (string * expr) list)
    : hyper_branch option =
  let err ~code ~message ?hint () =
    Diagnostics.error ctx.diags ~code
      ~loc:(diag_loc_of_ast_ctx ctx tr.trloc) ~message ?hint ();
    None
  in
  (* A branch label, for diagnostics, before we know it is valid. *)
  let label_str =
    match List.assoc_opt "label" bargs with
    | Some (EIdent (s, _)) -> s
    | _ -> "<unlabeled>"
  in
  let known = [ "label"; "weight"; "stages"; "mean"; "rate"; "to" ] in
  let unknown = List.filter (fun (k, _) -> not (List.mem k known)) bargs in
  match unknown with
  | (k, _) :: _ ->
    let what = if k = "" then "a positional argument" else Printf.sprintf "keyword '%s'" k in
    err ~code:"E259"
      ~message:(Printf.sprintf
        "transition '%s': hyper_erlang branch '%s' has %s" tr.trname label_str what)
      ~hint:"a branch takes `label`, `stages`, exactly one of `mean` / `rate`, \
             and optionally `weight` and `to`" ()
  | [] ->
    (* label: a required bare identifier. *)
    let label_res = match List.assoc_opt "label" bargs with
      | Some (EIdent (s, _)) -> Some s
      | Some _ ->
        err ~code:"E259"
          ~message:(Printf.sprintf
            "transition '%s': hyper_erlang branch `label` must be a bare name"
            tr.trname)
          ~hint:"e.g. branch(label = fatal, ...)" ()
      | None ->
        err ~code:"E259"
          ~message:(Printf.sprintf
            "transition '%s': a hyper_erlang branch is missing `label`" tr.trname)
          ~hint:"every branch needs a distinct `label` (it names the per-branch \
                 stage compartments)" ()
    in
    (* stages: a positive-integer literal (same rule as erlang, E244). *)
    let stages_res = match List.assoc_opt "stages" bargs with
      | None ->
        err ~code:"E244"
          ~message:(Printf.sprintf
            "transition '%s': hyper_erlang branch '%s' requires \
             `stages = <positive integer>`" tr.trname label_str)
          ~hint:"e.g. branch(label = fatal, stages = 3, mean = 8 'days)" ()
      | Some (EConst f) ->
        (match Pos_int.of_float f with
         | Ok pi -> Some pi
         | Error why ->
           err ~code:"E244"
             ~message:(Printf.sprintf
               "transition '%s': hyper_erlang branch '%s' `stages` %s"
               tr.trname label_str why)
             ~hint:"`stages` is the number of sub-stages (model structure), a \
                    fixed positive integer — not a fittable parameter" ())
      | Some _ ->
        err ~code:"E244"
          ~message:(Printf.sprintf
            "transition '%s': hyper_erlang branch '%s' `stages` must be a \
             positive-integer literal" tr.trname label_str)
          ~hint:"`stages` sets how many compartments exist; it cannot be a \
                 parameter or an expression" ()
    in
    (* mean XOR rate (same rule as erlang, E245). *)
    let mean_res =
      match List.assoc_opt "mean" bargs, List.assoc_opt "rate" bargs with
      | Some m, None -> Some (Mean m)
      | None, Some r -> Some (Rate r)
      | Some _, Some _ ->
        err ~code:"E245"
          ~message:(Printf.sprintf
            "transition '%s': hyper_erlang branch '%s' sets both `mean` and \
             `rate`; give exactly one" tr.trname label_str)
          ~hint:"`rate` is 1/`mean` — pick the one you have" ()
      | None, None ->
        err ~code:"E245"
          ~message:(Printf.sprintf
            "transition '%s': hyper_erlang branch '%s' sets neither `mean` nor \
             `rate`; give exactly one" tr.trname label_str)
          ~hint:"e.g. branch(label = fatal, stages = 3, mean = 8 'days)" ()
    in
    (* weight: optional (None on the last branch ⇒ implicit). The cross-branch
       last-only rule is checked by the caller. *)
    let weight = List.assoc_opt "weight" bargs in
    (* to: optional per-branch destination, a bare compartment ref. *)
    let to_res = match List.assoc_opt "to" bargs with
      | None -> Some None
      | Some e ->
        (match stoich_ref_of_to_expr e with
         | Ok r -> Some (Some r)
         | Error why ->
           err ~code:"E257"
             ~message:(Printf.sprintf
               "transition '%s': hyper_erlang branch '%s' `to` %s"
               tr.trname label_str why) ())
    in
    (match label_res, stages_res, mean_res, to_res with
     | Some hb_label, Some hb_stages, Some hb_mean, Some hb_to ->
       Some { hb_weight = weight; hb_stages; hb_mean; hb_to; hb_label }
     | _ -> None)

(* Build the typed, validated [via_spec] from the raw [via_call]. Each failure
   is a located diagnostic naming the transition, and returns [None], so the
   caller skips the rewrite; the reported error fails the compile. *)
let via_spec_of_call ctx (tr : transition_decl) ((law, args) : via_call)
    : via_spec option =
  let err ~code ~message ?hint () =
    Diagnostics.error ctx.diags ~code
      ~loc:(diag_loc_of_ast_ctx ctx tr.trloc) ~message ?hint ();
    None
  in
  match law with
  | "erlang" ->
    (* Refuse any keyword but [stages], [mean] and [rate], so that a [weight]
       or a misspelling is not dropped without a word. *)
    let unknown =
      List.filter (fun (k, _) ->
        not (List.mem k [ "stages"; "mean"; "rate" ])) args
    in
    (match unknown with
     | (k, _) :: _ ->
       err ~code:"E247"
         ~message:(Printf.sprintf
           "transition '%s': erlang(...) has no keyword '%s'" tr.trname k)
         ~hint:"erlang takes `stages` and exactly one of `mean` / `rate`" ()
     | [] ->
       (* stages: a positive-integer literal (a pos_int, checked at construction). *)
       let stages_res =
         match List.assoc_opt "stages" args with
         | None ->
           err ~code:"E244"
             ~message:(Printf.sprintf
               "transition '%s': erlang(...) requires `stages = <positive integer>`"
               tr.trname)
             ~hint:"e.g. erlang(stages = 3, mean = 7 'days)" ()
         | Some (EConst f) ->
           (match Pos_int.of_float f with
            | Ok pi -> Some pi
            | Error why ->
              err ~code:"E244"
                ~message:(Printf.sprintf
                  "transition '%s': erlang `stages` %s" tr.trname why)
                ~hint:"`stages` is the number of sub-stages (model structure), \
                       a fixed positive integer — not a fittable parameter" ())
         | Some _ ->
           err ~code:"E244"
             ~message:(Printf.sprintf
               "transition '%s': erlang `stages` must be a positive-integer \
                literal" tr.trname)
             ~hint:"`stages` sets how many compartments exist; it cannot be a \
                    parameter or an expression" ()
       in
       (* mean XOR rate: exactly one present. *)
       let mean_res =
         match List.assoc_opt "mean" args, List.assoc_opt "rate" args with
         | Some m, None -> Some (Mean m)
         | None, Some r -> Some (Rate r)
         | Some _, Some _ ->
           err ~code:"E245"
             ~message:(Printf.sprintf
               "transition '%s': erlang(...) sets both `mean` and `rate`; \
                give exactly one" tr.trname)
             ~hint:"`rate` is 1/`mean` — pick the one you have" ()
         | None, None ->
           err ~code:"E245"
             ~message:(Printf.sprintf
               "transition '%s': erlang(...) sets neither `mean` nor `rate`; \
                give exactly one" tr.trname)
             ~hint:"e.g. erlang(stages = 3, mean = 7 'days) or \
                    erlang(stages = 3, rate = sigma)" ()
       in
       (match stages_res, mean_res with
        | Some stages, Some mean -> Some (Erlang { stages; mean })
        | _ -> None))
  | "hyper_erlang" ->
    (* A finite mixture of Erlang chains, chosen at entry. Every argument must
       be a [branch(...)] call; the law takes no keywords of its own, so
       [hyper_erlang(stages = 3, ...)] is refused, since the stages belong on
       a branch. *)
    let non_branch =
      List.filter (fun (k, e) -> match k, e with
        | "", EFuncCall ("branch", _) -> false
        | _ -> true) args
    in
    (match non_branch with
     | (k, _) :: _ ->
       let what = if k = "" then "a non-`branch(...)` argument"
                  else Printf.sprintf "keyword '%s'" k in
       err ~code:"E259"
         ~message:(Printf.sprintf
           "transition '%s': hyper_erlang(...) takes only `branch(...)` arguments \
            but has %s" tr.trname what)
         ~hint:"write hyper_erlang(branch(label = ..., stages = ..., mean = ...), \
                branch(...)); `stages`/`mean`/`weight`/`to` go on each branch, not \
                on hyper_erlang itself" ()
     | [] ->
       (* Each branch is checked on its own, reporting its own diagnostics, and
          then the rules across branches apply (at least two branches, distinct
          labels, only the last branch may omit [weight]). If any branch failed,
          the result is [None], so no [HyperErlang] is built from the branches
          that were well formed. *)
       let branch_calls = List.map snd args in
       let parsed = List.map (fun e -> match e with
         | EFuncCall ("branch", bargs) -> hyper_branch_of_call ctx tr bargs
         | _ -> None  (* unreachable: filtered above *)) branch_calls
       in
       if List.exists Option.is_none parsed then None
       else begin
         let branches = List.filter_map (fun x -> x) parsed in
         (* ≥ 2 branches (a 1-branch mixture is an erlang; a 0-branch is empty). *)
         let enough =
           if List.length branches >= 2 then true
           else (ignore (err ~code:"E255"
             ~message:(Printf.sprintf
               "transition '%s': hyper_erlang(...) needs at least 2 branches \
                (a single branch is an ordinary erlang)" tr.trname)
             ~hint:"use `via erlang(stages = ..., mean = ...)` for a single chain"
             ()); false)
         in
         (* Distinct labels (the per-branch stage compartment names derive from
            them: `<src>__<label>__i`). *)
         let labels = List.map (fun b -> b.hb_label) branches in
         let distinct =
           if List.length (List.sort_uniq compare labels) = List.length labels
           then true
           else (ignore (err ~code:"E258"
             ~message:(Printf.sprintf
               "transition '%s': hyper_erlang(...) branches have duplicate labels; \
                each `branch(label = ...)` must be distinct" tr.trname)
             ~hint:"the labels name the per-branch stage compartments, so they \
                    must be unique" ()); false)
         in
         (* Only the last branch may omit [weight], and must: its weight is
            1 − Σ of the others. *)
         let n = List.length branches in
         let weight_ok =
           List.mapi (fun i b ->
             let is_last = i = n - 1 in
             match b.hb_weight, is_last with
             | Some _, false -> true
             | None,   true  -> true
             | None,   false ->
               ignore (err ~code:"E256"
                 ~message:(Printf.sprintf
                   "transition '%s': hyper_erlang branch '%s' has no `weight`; \
                    only the LAST branch may omit it (⇒ 1 − Σ of the others)"
                   tr.trname b.hb_label)
                 ~hint:"give every branch but the last an explicit `weight = ...`"
                 ()); false
             | Some _, true ->
               ignore (err ~code:"E256"
                 ~message:(Printf.sprintf
                   "transition '%s': the LAST hyper_erlang branch '%s' must NOT \
                    set `weight` — it is 1 − Σ of the others, so the mixture is \
                    normalized by construction" tr.trname b.hb_label)
                 ~hint:"drop `weight` from the last branch" ()); false
           ) branches |> List.for_all (fun x -> x)
         in
         (* A weight that is a compile-time constant must be in [0, 1], and when
            every explicit weight is constant their sum must be at most 1, so the
            implicit last weight 1 − Σ is not negative. An out-of-range weight
            gives a negative entry rate or initial population. A weight that is
            not constant, such as a [: probability] parameter, is not checked
            here; its bounds come from the parameter's declaration. *)
         let explicit  = List.filter_map (fun b -> b.hb_weight) branches in
         let folded    = List.map (const_value ctx) explicit in
         let any_out   = List.exists (function Some w -> w < 0.0 || w > 1.0 | None -> false) folded in
         let all_const = explicit <> [] && List.for_all Option.is_some folded in
         let sum_const = List.fold_left (fun acc -> function Some w -> acc +. w | None -> acc) 0.0 folded in
         let sum_over  = all_const && sum_const > 1.0 +. 1e-9 in
         let weights_in_range =
           if any_out || sum_over then
             (ignore (err ~code:"E225"
               ~message:(Printf.sprintf
                 "transition '%s': hyper_erlang(...) branch weights must be \
                  probabilities in [0, 1] summing to <= 1 (the implicit last weight \
                  is 1 - sum of the others)" tr.trname)
               ~hint:"a weight outside [0,1] or weights summing past 1 give a \
                      negative entry rate / negative initial population" ()); false)
           else true
         in
         if enough && distinct && weight_ok && weights_in_range
         then Some (HyperErlang { branches })
         else None
       end)
  | _ ->
    (* Any other law ([coxian], [approx_gamma], [fixed], ...) is not lowered. *)
    err ~code:"E243"
      ~message:(Printf.sprintf
        "transition '%s': staged-residence `via %s(...)` is not yet supported"
        tr.trname law)
      ~hint:"the laws shipped so far are `erlang(stages, mean | rate)` and \
             `hyper_erlang(branch(...), ...)`; other laws are not implemented \
             yet — express the residence with manual sub-stage compartments for \
             now" ()

(* Whether [comp] is among the sources of [tr], whatever its indices. *)
let has_source (tr : transition_decl) (comp : string) : bool =
  List.exists (fun (c, _) -> c = comp) tr.trsrc

(** How a staged destination of a W107 is entered, which sets the wording:
    an Erlang chain is entered at its stage 1; a [hyper_erlang] mixture is
    entered at each branch's first stage, split by the branch weights, and has
    no stage dimension for [stage(...)] to address. [Hyper_erlang_dest cell] carries
    one branch stage compartment's name, for the hint's example. *)
type restart_dest =
  | Erlang_dest
  | Hyper_erlang_dest of string

(** W107: a movement out of the staged compartment [src] into a different
    staged compartment [dst] restarts [dst]'s dwell. [what] names the
    construct that moves the individuals ("transition 'early'"). *)
let warn_dwell_restart ctx ~loc ~(what : string) ~(src : string) ~(dst : string)
    ~(dst_kind : restart_dest) =
  let message = match dst_kind with
    | Erlang_dest ->
      Printf.sprintf
        "%s moves individuals from the staged compartment '%s' into the staged \
         compartment '%s': this movement restarts '%s' at stage 1"
        what src dst dst
    | Hyper_erlang_dest _ ->
      Printf.sprintf
        "%s moves individuals from the staged compartment '%s' into the \
         `hyper_erlang` compartment '%s': this movement restarts '%s', \
         splitting the arrivals across its branches' first stages by branch \
         weight"
        what src dst dst in
  let hint = match dst_kind with
    | Erlang_dest ->
      Printf.sprintf
        "if the progression is meant to continue, move each stage on its \
         own with `stage(...)` endpoints: `stage(%s, 1)` to `stage(%s, 1)`, \
         and so on, each with its population indices. An endpoint written \
         with `stage(...)` states its location and is not warned about"
        src dst
    | Hyper_erlang_dest cell ->
      Printf.sprintf
        "'%s' has no stage dimension, so `stage(...)` cannot place individuals \
         in it, and its entry is fixed by the branch weights. To continue the \
         progression into one branch, name that branch's stage compartment as \
         the destination (for example `%s`), which bypasses the branch weights \
         and is not warned about; otherwise accept the restart"
        dst cell in
  (* Once per declaration: a family reaches here once per member. *)
  let reported =
    List.exists (fun (d : Diagnostics.diagnostic) ->
      d.Diagnostics.code = "W107" && d.Diagnostics.message = message)
      ctx.diags.Diagnostics.diags in
  if not reported then
    Diagnostics.warning ctx.diags ~code:"W107" ~loc ~message ~hint ()

(* Append a stage index to every destination reference to the staged
   compartment [comp] that supplies its [n_pre] pre-staging indices and no
   stage: `S[a] --> I[a]` becomes `I[a, <stage>]`. Once the compartment is
   staged, the require-full-index rule rejects a destination that stops one
   dimension short of the stage axis, so the lowering states the stage: the
   first level for an inflow from another compartment, the source's own stage
   for a move within the compartment. A reference with fewer than [n_pre]
   indices is left alone; the require-full-index diagnostic rejects it. *)
let stage_dest (dst : destination_form) (comp : string) (n_pre : int)
    (stage : index_item) : destination_form =
  let redirect ((c, items) : stoich_ref) : stoich_ref =
    if c = comp && List.length items = n_pre then (c, items @ [ stage ])
    else (c, items)
  in
  match dst with
  | DstSum refs        -> DstSum (List.map redirect refs)
  | DstBranch branches -> DstBranch (List.map (fun (r, w) -> (redirect r, w)) branches)

(* How many indices a reference to [comp] carries before any `via` stages it:
   one per stratification that applies to it. *)
let population_index_count ctx (comp : string) : int =
  List.length (List.filter (fun (sd : stratify_decl) ->
    match sd.sonly with None -> true | Some only -> List.mem comp only)
    ctx.stratifies)

(* Whether [e] mentions compartment [comp] anywhere, indexed or bare. *)
let rec mentions_compartment (comp : string) (e : expr) : bool =
  let go = mentions_compartment comp in
  let go_item = function IPosn e | INamed (_, e) | IStage e -> go e in
  match e with
  | EIdent (n, _) -> n = comp
  | EIndex (n, items, _) -> n = comp || List.exists go_item items
  | EBinOp (_, l, r) | ERange (l, r) -> go l || go r
  | EUnOp (_, a) | (ESum (_, _, _, a, _) | ESumStages (_, _, a, _)) -> go a
  | ECond (p, a, b) -> go p || go a || go b
  | EFuncCall (_, args) -> List.exists (fun (_, a) -> go a) args
  | EList es -> List.exists go es
  | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> false

(* Whether two index lists are the same variables or levels, item for item.
   Anything but a bare name in an index compares unequal. *)
let same_index_items (a : index_item list) (b : index_item list) : bool =
  List.length a = List.length b
  && List.for_all2 (fun x y ->
       match x, y with
       | IPosn (EIdent (v, _)), IPosn (EIdent (w, _)) -> v = w
       | INamed (d, EIdent (v, _)), INamed (d', EIdent (w, _)) -> d = d' && v = w
       | _ -> false) a b

(* The rate of one stage copy of a competing exit.

   [rate] is the rate as written: the total propensity out of the source cell
   `src[items]`, which is the sum of its stages. Stage `s` gets the share
   `rate * E_s / E`, where `E_s` is `src[items, stage]` and `E` the whole
   cell, so every stage faces the same hazard per person and the shares sum
   to [rate].

   - When [rate] is a product with the reference `src[items]` as exactly one
     factor and no other mention of [src], the share is that product with the
     factor replaced by `E_s`: `mu * E[a]` gives `mu * E[a, s]`, the
     expression a hand-written per-stage model holds. A quotient whose
     divisor does not mention [src] counts as a product: `mu * E[a] / N_ref`
     gives `mu * E[a, s] / N_ref`.
   - A sum or difference of such products is linear term by term:
     `cmax * E[a] + mu * E[a]` gives `cmax * E[a, s] + mu * E[a, s]`. Every
     term must be one; `cmax * E[a] + mu * K` is not.
   - Otherwise the share is the quotient, guarded so an empty cell gives zero
     rather than 0/0: `if E > 0 then rate * E_s / E else 0`.

   References to the whole cell left in the result are summed over the stages
   by [sum_staged_refs] afterwards (bare `src`, when it has no population
   index, by the bare-name rule). *)
let competing_stage_rate ~(src : string) ~(items : index_item list)
    ~(stage : index_item) (rate : expr) : expr =
  let whole_cell = function
    | EIdent (n, _)        -> n = src && items = []
    | EIndex (n, its, _)   -> n = src && same_index_items its items
    | _ -> false
  in
  (* A divisor that does not read [src] scales the product like any other
     factor: `mu * E[a] / N_ref` is the product of `mu`, `E[a]` and `1 / N_ref`. *)
  let source_free_divisor r = not (mentions_compartment src r) in
  let rec factors = function
    | EBinOp (Mul, l, r) -> factors l @ factors r
    | EBinOp (Div, l, r) when source_free_divisor r -> factors l @ [ r ]
    | e -> [ e ]
  in
  let linear_term t =
    let fs = factors t in
    List.length (List.filter whole_cell fs) = 1
    && List.for_all (fun f -> whole_cell f || not (mentions_compartment src f)) fs
  in
  let rec terms = function
    | EBinOp ((Add | Sub), l, r) -> terms l @ terms r
    | e -> [ e ]
  in
  if List.for_all linear_term (terms rate) then begin
    let rec subst = function
      | EBinOp ((Add | Sub) as op, l, r) -> EBinOp (op, subst l, subst r)
      | EBinOp (Mul, l, r) -> EBinOp (Mul, subst l, subst r)
      | EBinOp (Div, l, r) when source_free_divisor r -> EBinOp (Div, subst l, r)
      | (EIdent (_, l) | EIndex (_, _, l)) as e when whole_cell e ->
        EIndex (src, items @ [ stage ], l)
      | e -> e
    in
    subst rate
  end else begin
    let whole = match items with
      | [] -> EIdent (src, dummy_loc)
      | _  -> EIndex (src, items, dummy_loc)
    in
    let in_stage = EIndex (src, items @ [ stage ], dummy_loc) in
    ECond (EBinOp (Gt, whole, EConst 0.0),
           EBinOp (Div, EBinOp (Mul, rate, in_stage), whole),
           EConst 0.0)
  end

(* Rewrite every reference in a rate position to the staged compartment [src]
   so that it sums over the stage dimension. Staging gives [src] a trailing
   stage index ([I] becomes [I[..., stage]]); a reference with all [n_pre] of
   its population indices and no stage would name a cell that does not exist
   ([I_b] when the cells are [I_b_s1], ...). The lowering made the stages, so it
   makes this rewrite: [I[b]] becomes [sum(__s in __stage, I[b, __s])]. A bare
   [src] ([EIdent], no indices) is left alone, because the bare-name rule turns
   it into a [PopSum] over all cells, stages included. A reference with fewer
   than [n_pre] indices is also left alone: partial indexing in general is not
   part of the language, and that reference keeps its diagnostic.

   [sum_var] is a bound variable derived from the reserved [dim_name], so the
   generated [sum] cannot capture a modeller's index or be captured by one. The
   walk recurses through every expression node, including nested [sum] bodies
   (the age-structured force of infection [sum(b in age, ... I[b] ...)]) and
   [let] bodies. *)
let rec sum_staged_refs ~src ~n_pre ~dim_name ~sum_var (e : expr) : expr =
  let recur = sum_staged_refs ~src ~n_pre ~dim_name ~sum_var in
  let recur_item = function
    | IPosn e        -> IPosn (recur e)
    | INamed (n, e)  -> INamed (n, recur e)
    | IStage e -> IStage (recur e)
  in
  match e with
  | EConst _ | EUnit _ | EIdent _ | EObsAccess _ | ERunMember _ -> e
  | EIndex (n, items, l) when n = src && List.length items = n_pre ->
    (* The partial reference to the staged compartment: append the stage index
       and wrap in a sum over the stage dimension. Recurse into the existing
       index exprs first (they may themselves reference the staged compartment,
       though in practice they are bare loop vars). *)
    let items' = List.map recur_item items in
    let staged =
      EIndex (n, items' @ [ IPosn (EIdent (sum_var, dummy_loc)) ], l)
    in
    ESum (sum_var, dim_name, None, staged, l)
  | EIndex (n, items, l) -> EIndex (n, List.map recur_item items, l)
  | EBinOp (op, l, r) -> EBinOp (op, recur l, recur r)
  | EUnOp (op, e)     -> EUnOp (op, recur e)
  | ESum (v, d, g, b, l) -> ESum (v, d, g, recur b, l)
  | ESumStages (v, d, b, l) -> ESumStages (v, d, recur b, l)
  | ECond (p, t, f)   -> ECond (recur p, recur t, recur f)
  | EFuncCall (f, args) -> EFuncCall (f, List.map (fun (k, e) -> (k, recur e)) args)
  | EList es          -> EList (List.map recur es)
  | ERange (lo, hi)   -> ERange (recur lo, recur hi)

(* Rewrite every reference in a rate position to a [src] staged by
   [hyper_erlang] into an explicit sum, [cell_1 + cell_2 + ...], of all its
   per-branch stage compartments. An [erlang] staging makes one stage
   dimension, which the bare-name rule sums; [hyper_erlang] makes separate
   compartments ([I__fatal__1], [I__recover__1], ...) that are not one
   dimension, so once [src] is replaced a bare [I] names no compartment and is
   summed by name here. [cells] lists every per-branch stage compartment made
   for [src], and the sum is folded from the left in that order. Only a bare
   [EIdent src] is rewritten: the chain transitions name the branch
   compartments directly, and an indexed [src] does not reach here because
   [hyper_erlang] on a stratified compartment is refused (E248). *)
let rec sum_hyper_refs ~src ~(cells : string list) (e : expr) : expr =
  let recur = sum_hyper_refs ~src ~cells in
  let recur_item = function
    | IPosn e       -> IPosn (recur e)
    | INamed (n, e) -> INamed (n, recur e)
    | IStage e -> IStage (recur e)
  in
  match e with
  | EIdent (n, _) when n = src ->
    (* The Add-chain `cell_1 + cell_2 + … + cell_m`, left-folded. [cells] is
       non-empty (every branch has ≥ 1 stage), so [List.tl]/[List.hd] are safe. *)
    let refs = List.map (fun c -> EIdent (c, dummy_loc)) cells in
    List.fold_left (fun acc r -> EBinOp (Add, acc, r)) (List.hd refs) (List.tl refs)
  | EConst _ | EUnit _ | EIdent _ | EObsAccess _ | ERunMember _ -> e
  | EIndex (n, items, l) -> EIndex (n, List.map recur_item items, l)
  | EBinOp (op, l, r) -> EBinOp (op, recur l, recur r)
  | EUnOp (op, e)     -> EUnOp (op, recur e)
  | ESum (v, d, g, b, l) -> ESum (v, d, g, recur b, l)
  | ESumStages (v, d, b, l) -> ESumStages (v, d, recur b, l)
  | ECond (p, t, f)   -> ECond (recur p, recur t, recur f)
  | EFuncCall (f, args) -> EFuncCall (f, List.map (fun (k, e) -> (k, recur e)) args)
  | EList es          -> EList (List.map recur es)
  | ERange (lo, hi)   -> ERange (recur lo, recur hi)

(** Applies a [via]-lowering rewrite to every declaration that holds
    expressions.

    The two lowerings differ only in [rw], [sum_staged_refs] for [erlang] and
    [sum_hyper_refs] for [hyper_erlang], so they share this walk. Two walks
    could cover different blocks, and the same reference would then compile in
    one block and fail with E287 in another; with one walk, a block added later
    has one place to be added.

    Two parts of a declaration are not rewritten. An action's endpoints
    ([from =], [to =], the target of [set] or [add]) name cells, not a sum, so
    only its value operands ([fraction], [count], the amount of [set] or [add])
    are rewritten; a residence reference in an endpoint is resolved to its
    stage cells where the action is lowered ([resolve_action_endpoint],
    [resolve_action_target]). A reactive trigger's predicate ([rxwhen]) is not
    rewritten: its comparisons read [observed(...)] against a constant or a
    parameter, and any other form is refused when the trigger is lowered
    (E273, E378). *)
let apply_via_rewrite ctx (rw : expr -> expr) : unit =
  let rw_items items =
    List.map (function IPosn e -> IPosn (rw e)
                     | INamed (n, e) -> INamed (n, rw e)
                     | IStage e -> IStage (rw e)) items in
  let rw_dst = function
    | DstSum refs -> DstSum (List.map (fun (c, items) -> (c, rw_items items)) refs)
    | DstBranch brs ->
      DstBranch (List.map (fun ((c, items), w) -> ((c, rw_items items), rw w)) brs)
  in
  let rw_dyn = function
    | Rate e -> Rate (rw e)
    | Via _ as v -> v   (* unlowered via transitions keep their raw call *)
  in
  let rw_action = function
    | ATransfer kwargs ->
      ATransfer (List.map (fun (k, e) ->
        if k = "fraction" || k = "count" then (k, rw e) else (k, e)) kwargs)
    | ASet (c, idxs, e) -> ASet (c, idxs, rw e)
    | AAdd (c, idxs, e) -> AAdd (c, idxs, rw e)
  in
  let rw_iv (iv : intervention_decl) =
    { iv with ivaction = List.map rw_action iv.ivaction } in
  ctx.transitions <- List.map (fun (t : transition_decl) ->
    { t with
      trsrc = List.map (fun (c, items) -> (c, rw_items items)) t.trsrc;
      trdst = rw_dst t.trdst;
      trdyn = rw_dyn t.trdyn }
  ) ctx.transitions;
  ctx.let_bindings <- List.map (fun (lb : let_binding) ->
    { lb with lbody = rw lb.lbody }) ctx.let_bindings;
  ctx.init_entries <- List.map (fun (ie : init_entry) ->
    { ie with ivalue = map_init_value rw ie.ivalue }) ctx.init_entries;
  ctx.balance_decl <- Option.map (fun (bd : balance_decl) ->
    { bd with bexpr = rw bd.bexpr }) ctx.balance_decl;
  ctx.obs_decls <- List.map (fun (od : obs_decl) ->
    let oflow_lets = List.map (fun (fl : obs_flow_let) ->
      { fl with ofl_body = rw fl.ofl_body }) od.oflow_lets in
    let oprojection = match od.oprojection with
      | Some (ProjDerived e) -> Some (ProjDerived (rw e))
      | other -> other
    in
    let omeasurement = Option.map (fun (om : obs_measurement) ->
      { om with om_lik = map_likelihood_kwargs rw om.om_lik }) od.omeasurement
    in
    { od with oflow_lets; oprojection; omeasurement }
  ) ctx.obs_decls;
  ctx.quantity_decls <- List.map (fun (qd : quantity_decl) ->
    { qd with qd_body = rw qd.qd_body }) ctx.quantity_decls;
  ctx.interv_decls   <- List.map rw_iv ctx.interv_decls;
  ctx.event_decls    <- List.map rw_iv ctx.event_decls;
  ctx.reactive_decls <- List.map (fun (rx : reactive_decl) ->
    { rx with rxaction = rw_action rx.rxaction }) ctx.reactive_decls

(* Lower every [via] transition in [ctx] into the staged form a modeller could
   write by hand. For [via erlang(...)] it changes [ctx.dim_decls],
   [ctx.stratifies], [ctx.transitions] and [ctx.init_entries], and, when the
   staged source is itself stratified, every other declaration that holds
   expressions through [apply_via_rewrite], so that references with only the
   population indices become sums over the stages ([sum_staged_refs]); for
   [via hyper_erlang(...)] it replaces the source compartment by per-branch
   compartments and rewrites references to it with [sum_hyper_refs]. Each
   [via] transition is replaced by its chain of stages and its exit, and one
   that failed its checks is removed, so no [via] transition reaches
   [expand_transitions_counted], which reports one as an internal error
   (E001). Every other transition whose single source is an Erlang-staged
   compartment becomes a family over the stage ([competing_stage_rate]), and
   each compartment staged by [erlang] is recorded in [ctx.residences]. *)
let lower_via_transitions ctx =
  (* Collect the [via] transitions and their checked laws; a model with none
     is left untouched. A law that fails its checks carries [None]: the
     transition is still removed, but no chain is made, and the diagnostic
     already reported fails the compile. *)
  let via_trs =
    List.filter_map (fun tr ->
      match tr.trdyn with
      | Rate _   -> None
      | Via call ->
        let derived_src =
          List.find_opt (fun (src, _) ->
            List.exists (fun (dc : derived_compartment_decl) -> dc.dcname = src) ctx.derived_decls)
            tr.trsrc
        in
        match derived_src with
        | Some (dname, _) ->
          Diagnostics.error ctx.diags ~code:"E426"
            ~loc:(diag_loc_of_ast_ctx ctx tr.trloc)
            ~message:(Printf.sprintf
              "transition '%s': derived compartment '%s' cannot carry a `via` staged-residence law"
              tr.trname dname)
            ~hint:"derived compartments hold no independent state and cannot be staged or used as transition sources"
            ();
          Some (tr, None)
        | None -> Some (tr, via_spec_of_call ctx tr call)
    ) ctx.transitions
  in
  if via_trs = [] then ()
  else begin
    (* The compartments a valid `via` law stages: by `erlang` with more than
       one stage (a stage dimension), or by `hyper_erlang` (per-branch
       compartments). `erlang(stages = 1)` stages nothing. *)
    let staged_by law_staged =
      List.filter_map (fun ((tr : transition_decl), spec) ->
        match tr.trsrc, spec with
        | [ (src, _) ], Some sp when law_staged sp -> Some src
        | _ -> None) via_trs
    in
    let erlang_staged =
      staged_by (function
        | Erlang { stages; _ } -> Pos_int.to_int stages > 1
        | HyperErlang _ -> false) in
    let hyper_staged =
      staged_by (function HyperErlang _ -> true | Erlang _ -> false) in
    let quoted names =
      String.concat " and " (List.map (Printf.sprintf "'%s'") names) in
    ctx.stage_dests_written <-
      List.concat_map (fun (t : transition_decl) ->
        let dests = match t.trdst with
          | DstSum refs        -> refs
          | DstBranch branches -> List.map fst branches in
        List.filter_map (fun (c, items) ->
          if List.mem c erlang_staged
             && List.length items = population_index_count ctx c + 1
          then Some (t.trname, c) else None) dests) ctx.transitions;
    (* The ordinary `@` transitions out of the staged compartment [src] of the
       `via` transition [tr] that the lowering cannot expand per stage, each
       reported at the transition. A competing exit is expanded when the
       residence reference [src[<population indices>]] is its single source. A
       transition that names a stage of [src] itself, with the stage index
       written, is not a residence reference and is left as written. Returns
       whether every exit can be expanded. *)
    let erlang_exits_ok (tr : transition_decl) (src : string) : bool =
      let n_pre = population_index_count ctx src in
      let ok = ref true in
      let refuse (t : transition_decl) ~code ~message ~hint =
        ok := false;
        Diagnostics.error ctx.diags ~code
          ~loc:(diag_loc_of_ast_ctx ctx t.trloc) ~message ~hint ()
      in
      List.iter (fun (t : transition_decl) ->
        let from_src = List.filter (fun (c, _) -> c = src) t.trsrc in
        let residence_ref =
          List.exists (fun (_, items) -> List.length items = n_pre) from_src in
        match t.trdyn with
        | Rate rate when t.trname <> tr.trname && residence_ref ->
          let others =
            List.sort_uniq compare
              (List.filter_map (fun (c, _) -> if c = src then None else Some c)
                 t.trsrc) in
          let staged_others =
            List.filter (fun c -> List.mem c erlang_staged || List.mem c hyper_staged)
              others in
          if List.length from_src > 1 then
            refuse t ~code:"E362"
              ~message:(Printf.sprintf
                "transition '%s' consumes %d individuals of the staged \
                 compartment '%s' per event"
                t.trname (List.length from_src) src)
              ~hint:(Printf.sprintf
                "'%s' has an Erlang dwell (`via` on '%s'), so each individual \
                 is in one of its stages, and an event that takes several \
                 would have to say which stages they come from. A transition \
                 out of a staged compartment takes one individual: write '%s' \
                 once as the source"
                src tr.trname src)
          else if staged_others <> [] then
            refuse t ~code:"E363"
              ~message:(Printf.sprintf
                "transition '%s' has more than one staged source: %s"
                t.trname (quoted (List.sort compare (src :: staged_others))))
              ~hint:"each of these compartments has a dwell time set by a `via` \
                     transition, and an event that consumes one individual of \
                     each would have to pair their stages. A transition may \
                     have at most one staged source: split it into one \
                     transition per staged compartment"
          else if others <> [] then
            refuse t ~code:"E365"
              ~message:(Printf.sprintf
                "transition '%s' takes the staged compartment '%s' together \
                 with %s as sources"
                t.trname src (quoted others))
              ~hint:(Printf.sprintf
                "'%s' has an Erlang dwell (`via` on '%s'). A second exit from \
                 it is expanded over its stages only when '%s' is the \
                 transition's single source: write the other compartment's \
                 effect in the rate (`%s --> ... @ k * %s * %s`) and move it \
                 in a transition of its own"
                src tr.trname src src src (List.hd others));
          (match rate with
           | EFuncCall ("overdispersed", [ ("", _); ("noise", _) ]) -> ()
           | EFuncCall ("overdispersed", _) ->
             refuse t ~code:"E361"
               ~message:(Printf.sprintf
                 "transition '%s' leaves the staged compartment '%s' with \
                  independent `overdispersed(...)` noise"
                 t.trname src)
               ~hint:(Printf.sprintf
                 "'%s' has an Erlang dwell (`via` on '%s'), so this exit is \
                  expanded to one transition per stage, and independent noise \
                  is drawn once per transition: the variance of the total \
                  would depend on the number of stages. Declare a shared \
                  driver in `noise {}` and write `overdispersed(rate, noise = \
                  <driver>)`, or write the rate without `overdispersed(...)`"
                 src tr.trname)
           | _ -> ())
        | _ -> ()
      ) ctx.transitions;
      !ok
    in
    (* `hyper_erlang` makes separate compartments per branch, not a stage
       dimension, so no other transition can leave its compartment. *)
    let hyper_exits_ok (tr : transition_decl) (src : string) : bool =
      let ok = ref true in
      List.iter (fun (t : transition_decl) ->
        match t.trdyn with
        | Rate _ when t.trname <> tr.trname && has_source t src ->
          ok := false;
          Diagnostics.error ctx.diags ~code:"E364"
            ~loc:(diag_loc_of_ast_ctx ctx t.trloc)
            ~message:(Printf.sprintf
              "transition '%s' leaves compartment '%s', whose dwell time is \
               set by `via hyper_erlang(...)` on '%s'"
              t.trname src tr.trname)
            ~hint:(Printf.sprintf
              "a second exit from a `hyper_erlang` compartment is not \
               supported: its branches are separate chains of different \
               lengths. Use `via erlang(...)` on '%s', which accepts other \
               exits, or write the branches as compartments of your own"
              src)
            ()
        | _ -> ()
      ) ctx.transitions;
      !ok
    in
    (* Validate each `via` transition's structure: a single source (stratified
       or not), no second `via` on that source, and no other transition out of
       it that the lowering cannot expand. Returns whether the transition is
       well-formed; every problem is reported, including on a transition that
       is then skipped. The chain is synthesized only for a transition that
       passes both the law's validation and this, so a rejected `via` produces
       its own diagnostic and not a cascade of E100/E377/E277 from a
       half-applied stratification. *)
    let structurally_ok (tr : transition_decl) (spec : via_spec option) : bool =
      let loc = diag_loc_of_ast_ctx ctx tr.trloc in
      match tr.trsrc with
      | [ (src, _) ] ->
        let other_via =
          List.find_opt (fun (other : transition_decl) ->
            other.trname <> tr.trname && has_source other src
            && (match other.trdyn with Via _ -> true | Rate _ -> false))
            ctx.transitions
        in
        let one_via = match other_via with
          | Some other ->
            Diagnostics.error ctx.diags ~code:"E246" ~loc
              ~message:(Printf.sprintf
                "compartment '%s' is the source of two `via` transitions, \
                 '%s' and '%s'" src tr.trname other.trname)
              ~hint:(Printf.sprintf
                "a `via` law sets the dwell time of its source compartment, \
                 and a compartment has one dwell time: keep one `via` on \
                 '%s'. A second exit that competes with the dwell is an \
                 ordinary transition: `%s --> ... @ rate * %s`"
                src src src)
              ();
            false
          | None -> true
        in
        let exits_ok = match spec with
          | Some (Erlang { stages; _ }) when Pos_int.to_int stages > 1 ->
            erlang_exits_ok tr src
          | Some (HyperErlang _) -> hyper_exits_ok tr src
          | Some (Erlang _) | None -> true
        in
        one_via && exits_ok
      | _ ->
        Diagnostics.error ctx.diags ~code:"E249" ~loc
          ~message:(Printf.sprintf
            "transition '%s': `via` requires a single source compartment to \
             stage" tr.trname)
          ~hint:"a staged residence stages one compartment; write one source"
          ();
        false
    in
    (* The transitions we actually lower: both spec-valid and structure-valid.
       Compute the structural check for every via transition (so all errors
       surface) but keep only the fully-valid ones for synthesis. *)
    let to_lower =
      List.filter_map (fun (tr, spec) ->
        let struct_ok = structurally_ok tr spec in
        match spec with
        | Some s when struct_ok -> Some (tr, s)
        | _ -> None
      ) via_trs
    in

    (* W107: a competing exit of an Erlang-staged compartment that ends in a
       different staged compartment restarts that compartment's dwell. The
       warning is raised here, before any lowering, because the lowering of a
       `hyper_erlang` destination rewrites the exit's destination into its
       branch stage compartments, after which the destination is no longer
       recognisable. The `via` transition's own exit is not an `@` exit and is
       not considered. *)
    List.iter (fun ((tr : transition_decl), spec) ->
      match tr.trsrc, spec with
      | [ (src, _) ], Erlang { stages; _ } when Pos_int.to_int stages > 1 ->
        let n_pre = population_index_count ctx src in
        let dst_kind dst =
          if List.mem dst erlang_staged then Some Erlang_dest
          else
            List.find_map (fun ((t : transition_decl), sp) ->
              match t.trsrc, sp with
              | [ (c, _) ], Some (HyperErlang { branches = b :: _ }) when c = dst ->
                Some (Hyper_erlang_dest (Printf.sprintf "%s__%s__%d" dst
                  b.hb_label (Pos_int.to_int b.hb_stages)))
              | _ -> None) via_trs
        in
        List.iter (fun (t : transition_decl) ->
          match t.trsrc, t.trdyn with
          | [ (c, items) ], Rate _ when c = src && List.length items = n_pre ->
            let dests = match t.trdst with
              | DstSum refs        -> List.map fst refs
              | DstBranch branches -> List.map (fun ((c, _), _) -> c) branches
            in
            List.iter (fun dst ->
              if dst <> src && not (List.mem (t.trname, dst) ctx.stage_dests_written)
              then
                match dst_kind dst with
                | Some dst_kind ->
                  warn_dwell_restart ctx ~loc:(diag_loc_of_ast_ctx ctx t.trloc)
                    ~what:(Printf.sprintf "transition '%s'" t.trname)
                    ~src ~dst ~dst_kind
                | None -> ())
              (List.sort_uniq compare dests)
          | _ -> ()) ctx.transitions
      | _ -> ()) to_lower;

    (* For each well-formed `via erlang`, synthesize the stage dimension, the
       stratify entry, the consecutive chain and its exit, and redirect inflows
       and initial values. This is the syntax tree a modeller would write by
       hand, so every later step treats it as it would that. Only the
       transitions that passed every check ([to_lower]) are lowered; a refused
       [via] is removed below without a chain. *)
    List.iter (fun (tr, spec) ->
      (match tr.trsrc, tr.trdyn with
       | [ (src, _) ], Via call ->
         ctx.via_calls <- (tr.trname, (tr.trindices, src, call)) :: ctx.via_calls
       | _ -> ());
      match tr.trsrc, spec with
      | [ (src, src_pre_items) ], Erlang { stages; mean } ->
        let k = Pos_int.to_int stages in
        if k = 1 then begin
          (* An Erlang law with one stage is the exponential dwell. The [via]
             transition is replaced in place by the exponential exit
             [src --> dst @ coeff * src], with coeff the [rate] or [1 / mean].
             The source is not staged (no stage dimension, no redirected inflows
             or initial values), so the one-stage member of a sweep over
             [stages] is the model with that exit written directly. *)
          let coeff = match mean with
            | Rate r -> r
            | Mean t -> EBinOp (Div, EConst 1.0, t)
          in
          let src_ref = match src_pre_items with
            | []    -> EIdent (src, dummy_loc)
            | items -> EIndex (src, items, dummy_loc)
          in
          let exit_tr = { tr with trdyn = Rate (EBinOp (Mul, coeff, src_ref)) } in
          ctx.transitions <- List.map (fun (t : transition_decl) ->
            if t.trname = tr.trname then exit_tr else t) ctx.transitions
        end else begin
        (* The source's indices before staging: 0 for an unstratified
           compartment, 1 for an age-stratified one, and so on. It is counted
           before the stage dimension is appended to [ctx.stratifies], so it
           counts only the population strata (with the [sonly] filter
           [comp_dims] applies). The stage dimension is appended last, so every
           staged reference to [src] carries [n_pre] population indices and then
           the stage. *)
        let n_pre = population_index_count ctx src in
        (* [src_pre_items] (bound by the match) is the via transition's own
           source indices ([[a]] from [recovery[a in age] : I[a] --> R[a]]).
           The generated chain and exit carry them, so each stratum's residence
           stays within its stratum; the stage index is appended last. *)
        (* The stage levels form a reserved dimension [__<trname>_stage] with
           levels [s1] to [sk]; the [__] prefix keeps it apart from the
           modeller's names. *)
        let dim_name = via_stage_dim tr.trname in
        let stage_levels = via_stage_levels k in
        let stage1 = List.hd stage_levels in
        let stage_last = List.nth stage_levels (k - 1) in
        (* Bound-variable names for the stage, derived from the reserved
           [dim_name] so they cannot capture or be captured by a modeller's
           index variable, even one the [via] transition carries ([a]): the
           chain's [(s, s_next) in consecutive(...)] pair, the [sum] variable of
           the reference rewrite, and the binder of the stage copies of a
           competing exit. *)
        let chain_var      = dim_name ^ "_i" in
        let chain_var_next = dim_name ^ "_n" in
        let sum_var        = dim_name ^ "_s" in
        let exit_var       = dim_name ^ "_x" in
        (* The per-stage rate coefficient: k·ρ for [rate = ρ], k/τ for
           [mean = τ], so the whole dwell has mean τ = 1/ρ. *)
        let k_const = EConst (float_of_int k) in
        let coeff = match mean with
          | Rate r -> EBinOp (Mul, k_const, r)
          | Mean t -> EBinOp (Div, k_const, t)
        in
        (* Per-stage propensity `coeff * src[<inherited indices>, stage]`, where
           the stage index is a bound var (the chain) or a concrete level (the
           exit). For an unstratified source this is the hand-written
           [3 * sigma * E[s]]; for an age-stratified one, [3 * gamma * I[a, s]]. *)
        let stage_pop stage_item = EIndex (src, src_pre_items @ [ stage_item ], dummy_loc) in
        let stage_rate stage_item = EBinOp (Mul, coeff, stage_pop stage_item) in

        (* 1. Register the stage dimension (picked up by resolve_dimensions). *)
        ctx.dim_decls <- ctx.dim_decls @ [
          { dename = dim_name; desrc = DInline stage_levels; dedoc = None;
            despan = dummy_loc } ];
        (* 2. Stratify the source compartment by the stage dimension. This
              composes with any existing stratification of [src] (age by stage),
              since [comp_dims] reads every applicable stratify decl in order. *)
        ctx.stratifies <- ctx.stratifies @ [ { sdim = dim_name; sonly = Some [ src ]; sspan = dummy_loc } ];

        (* 3. The consecutive chain and the exit. Both keep the [via]
              transition's binders and source indices and append the stage; the
              chain advances the stage within the stratum
              ([I[a, s] --> I[a, s_next]]), and the exit drains the last stage to
              the declared destination ([I[a, s_last] --> R[a]]). For an
              unstratified source the chain is [E[s] --> E[s_next]]. *)
        let chain_tr = {
          trname    = Printf.sprintf "%s_stage" tr.trname;
          trindices = tr.trindices @ [ IConsec (chain_var, chain_var_next, dim_name) ];
          trsrc     = [ (src, src_pre_items @ [ IPosn (EIdent (chain_var, dummy_loc)) ]) ];
          trdst     = DstSum [ (src, src_pre_items @ [ IPosn (EIdent (chain_var_next, dummy_loc)) ]) ];
          trdyn     = Rate (stage_rate (IPosn (EIdent (chain_var, dummy_loc))));
          trguard   = tr.trguard;
          trlineage = false;
          trdoc     = None;
          trloc     = tr.trloc;
          trspan    = dummy_loc;
        } in
        let last_item = IPosn (EIdent (stage_last, dummy_loc)) in
        let exit_tr = {
          tr with
          trsrc = [ (src, src_pre_items @ [ last_item ]) ];
          trdyn = Rate (stage_rate last_item);
          (* trdst, trindices unchanged: the exit keeps the original destination
             (`R[a]`) and index bindings (`[a in age]`). *)
        } in
        (* 4. Replace the [via] transition with [chain; exit], and rewrite
              every other transition by these rules.

              A transition whose single source is the residence reference
              `src[<population indices>]` is a competing exit, or a move
              within the compartment. It becomes a family over the stage: the
              source is the stage cell, a destination in the same compartment
              keeps the stage (`E[pre] --> E[sch]` ⇒ `E[pre, s] --> E[sch, s]`),
              and the rate is that stage's share of the written rate
              ([competing_stage_rate]). The stage binder is appended after the
              binders the modeller wrote, so the expanded names end in the
              stage level (`death_E_pre_s1`).

              Any other transition's destination in the staged compartment
              lands in stage 1 (`S[a] --> I[a]` ⇒ `I[a, s1]`). That includes a
              competing exit of another staged compartment, whose own lowering
              reports that the dwell here restarts. *)
        let exit_item = IPosn (EIdent (exit_var, dummy_loc)) in
        let stage1_item = IPosn (EIdent (stage1, dummy_loc)) in
        let residence_exit (t : transition_decl) =
          match t.trsrc, t.trdyn with
          | [ (c, items) ], Rate rate when c = src && List.length items = n_pre ->
            Some (items, rate)
          | _ -> None
        in
        let stage_copies (t : transition_decl) items rate : transition_decl =
          let share = competing_stage_rate ~src ~items ~stage:exit_item in
          let rate = match rate with
            | EFuncCall ("deterministic", [ ("", inner) ]) ->
              EFuncCall ("deterministic", [ ("", share inner) ])
            | EFuncCall ("overdispersed", [ ("", inner); ("noise", drv) ]) ->
              EFuncCall ("overdispersed", [ ("", share inner); ("noise", drv) ])
            | r -> share r
          in
          { t with
            trindices = t.trindices @ [ IBind (exit_var, dim_name) ];
            trsrc     = [ (src, items @ [ exit_item ]) ];
            trdst     = stage_dest t.trdst src n_pre exit_item;
            trdyn     = Rate rate }
        in
        ctx.via_transitions <- (chain_tr.trname, tr.trname) :: ctx.via_transitions;
        let exits = ref [] in
        ctx.transitions <- List.concat_map (fun (t : transition_decl) ->
          if t.trname = tr.trname then [ chain_tr; exit_tr ]
          else match residence_exit t with
            | Some (items, rate) ->
              exits := t.trname :: !exits;
              [ stage_copies t items rate ]
            | None -> [ { t with trdst = stage_dest t.trdst src n_pre stage1_item } ]
        ) ctx.transitions;
        ctx.residences <-
          { res_compartment  = src;
            res_n_pop        = n_pre;
            res_stage_dim    = dim_name;
            res_stage_levels = stage_levels;
            res_law          = spec;
            res_via          = tr.trname;
            res_exits        =
              List.rev !exits
              @ List.filter_map (fun (t, c) -> if c = src then Some t else None)
                  ctx.stage_families }
          :: ctx.residences;
        (* 5. Redirect `init { E = … }` / `init { I[a] = … }` (the full pre-staging
              index, no stage) to land in stage 1. *)
        ctx.init_entries <- List.map (fun (ie : init_entry) ->
          if ie.icomp = src && ie.ibindings = []
             && List.length ie.iindices = n_pre then
            { ie with iindices = ie.iindices @ [ IPosn (EIdent (stage1, dummy_loc)) ] }
          else ie
        ) ctx.init_entries;
        (* 6. Every reference in a rate position to [src] with its [n_pre]
              population indices and no stage ([I[b]] in an age-structured force
              of infection, in [let N_local], in observations, in [balance]) is
              rewritten to sum over the stages:
              [I[b]] becomes [sum(__s in __stage, I[b, __s])]. A bare [src] is
              left alone, since the bare-name rule sums all its cells
              ([PopSum]). The chain and exit above carry [n_pre + 1] indices,
              and the rewrite applies only at exactly [n_pre], so they are left
              as they are. *)
        apply_via_rewrite ctx (sum_staged_refs ~src ~n_pre ~dim_name ~sum_var)
        end

      | [ (src, src_pre_items) ], HyperErlang { branches } ->
        (* A [hyper_erlang] law is a finite mixture of Erlang chains, one chosen
           at entry. The branches may have different lengths, so they are not
           one stage dimension: the lowering makes separate compartments
           [<src>__<label>__i] and a chain per branch, splits each inflow into
           the branches' first stages by weight, and sums every bare [src]
           reference over all branch stages by name. A stratified [src] is
           refused (E248). *)
        let loc = diag_loc_of_ast_ctx ctx tr.trloc in
        (* [src] is stratified when some stratify declaration applies to it, or
           when its [via] transition carries [src_pre_items] (a per-stratum
           index). *)
        let src_is_stratified =
          src_pre_items <> []
          || List.exists (fun (sd : stratify_decl) ->
               match sd.sonly with None -> true | Some only -> List.mem src only)
               ctx.stratifies
        in
        if src_is_stratified then
          Diagnostics.error ctx.diags ~code:"E248" ~loc
            ~message:(Printf.sprintf
              "transition '%s': `via hyper_erlang(...)` on the stratified \
               compartment '%s' is not yet supported" tr.trname src)
            ~hint:"hyper_erlang on a stratified compartment is a later sub-phase; \
                   for now use it on an unstratified compartment, or express the \
                   mixture with manual per-stage compartments"
            ()
        else begin
          (* The per-branch weight expressions. Every branch but the last carries
             an explicit [weight] (checked in [via_spec_of_call]); the last is
             1 − Σ of the others, so the weights sum to one by construction. *)
          let explicit_weights =
            List.filter_map (fun b -> b.hb_weight) branches in
          let weight_of_branch (b : hyper_branch) : expr =
            match b.hb_weight with
            | Some w -> w
            | None ->
              (* last branch: 1 − (w_1 + … + w_{n-1}). *)
              let sum_others = match explicit_weights with
                | []      -> EConst 0.0   (* unreachable: ≥ 2 branches, ≥ 1 explicit *)
                | w :: ws -> List.fold_left (fun a x -> EBinOp (Add, a, x)) w ws
              in
              EBinOp (Sub, EConst 1.0, sum_others)
          in
          (* The transition's arrow target, if any (the same-endpoint default).
             None for the form with no arrow ([I via hyper_erlang(...)]), in
             which every branch must carry its own [to]. *)
          let arrow_target : stoich_ref option =
            match tr.trdst with
            | DstSum [ r ] -> Some r
            | DstSum []    -> None
            | DstSum _ | DstBranch _ -> None
          in
          (* A branch's destination: its own [to], else the arrow target. With
             neither, E257 is reported and [src] stands in, so the lowering goes
             on and the modeller sees every error at once. *)
          let dest_of_branch (b : hyper_branch) : stoich_ref =
            match b.hb_to, arrow_target with
            | Some r, _      -> r
            | None,   Some r -> r
            | None,   None   ->
              Diagnostics.error ctx.diags ~code:"E257" ~loc
                ~message:(Printf.sprintf
                  "transition '%s': hyper_erlang branch '%s' has no destination — \
                   it sets no `to` and the transition has no `--> TO` arrow target"
                  tr.trname b.hb_label)
                ~hint:"give the branch a `to = <compartment>`, or put a shared \
                       `--> TO` on the transition arrow"
                ();
              (src, [])  (* placeholder; the error fails the compile *)
          in
          (* The per-branch stage compartment names, [<src>__<label>__i]. The
             double underscore keeps them apart from stratification cells, which
             join with one; they are compartment declarations, so
             [check_declaration_names] refuses a clash with a modeller's name. *)
          let branch_cells (b : hyper_branch) : string list =
            let k = Pos_int.to_int b.hb_stages in
            List.init k (fun i -> Printf.sprintf "%s__%s__%d" src b.hb_label (i + 1))
          in
          (* All per-branch stage cells, in branch order then stage order; a bare
             [src] becomes their sum. *)
          let all_cells = List.concat_map branch_cells branches in

          (* 1. Declare the per-branch stage compartments ([src]'s own
                declaration is removed in step 7). They take the source
                compartment's kind (integer or real). *)
          let src_kind =
            match List.find_opt (fun (cd : compartment_decl) -> cd.cname = src)
                    ctx.comp_decls with
            | Some cd -> cd.ckind | None -> Integer
          in
          let cell_decls =
            List.map (fun name ->
              { cname = name; ckind = src_kind; cdoc = None; cloc = tr.trloc;
                cspan = dummy_loc })
              all_cells
          in
          ctx.comp_decls <- ctx.comp_decls @ cell_decls;
          ctx.via_cells <-
            List.rev_map (fun cell -> (cell, src)) all_cells @ ctx.via_cells;

          (* 2. Per branch, the chain transitions and the exit. The per-stage
                rate coefficient is k·ρ for [rate = ρ] and k/τ for [mean = τ], as
                for [erlang]. The chain advances stage i to i+1; the exit drains
                the last stage to the branch's destination. *)
          let branch_transitions (b : hyper_branch) : transition_decl list =
            let k = Pos_int.to_int b.hb_stages in
            let k_const = EConst (float_of_int k) in
            let coeff = match b.hb_mean with
              | Rate r -> EBinOp (Mul, k_const, r)
              | Mean t -> EBinOp (Div, k_const, t) in
            let cells = branch_cells b in
            let cell i = List.nth cells i in
            let stage_rate name = EBinOp (Mul, coeff, EIdent (name, dummy_loc)) in
            (* The intra-chain steps `cell_i --> cell_{i+1}`. *)
            let chain =
              List.init (k - 1) (fun i ->
                { trname    = Printf.sprintf "%s_%s_stage%d" tr.trname b.hb_label (i + 1);
                  trindices = tr.trindices;
                  trsrc     = [ (cell i, []) ];
                  trdst     = DstSum [ (cell (i + 1), []) ];
                  trdyn     = Rate (stage_rate (cell i));
                  trguard   = tr.trguard;
                  trlineage = false;
                  trdoc     = None;
                  trloc     = tr.trloc;
                  trspan    = dummy_loc })
            in
            (* The exit `cell_{k-1} --> dest`. *)
            let dest = dest_of_branch b in
            let exit_tr =
              { trname    = Printf.sprintf "%s_%s_exit" tr.trname b.hb_label;
                trindices = tr.trindices;
                trsrc     = [ (cell (k - 1), []) ];
                trdst     = DstSum [ dest ];
                trdyn     = Rate (stage_rate (cell (k - 1)));
                trguard   = tr.trguard;
                trlineage = false;
                trdoc     = None;
                trloc     = tr.trloc;
                trspan    = dummy_loc }
            in
            chain @ [ exit_tr ]
          in
          let synthesized = List.concat_map branch_transitions branches in

          (* 3. The weighted entry. Every other transition whose destination is
                [src] is rewritten to branch into the per-branch first stages:
                [onset : E --> I @ r] becomes
                [onset : E --> { I__b1__1 : w_1, I__b2__1 : w_2, ... } @ r]. The
                lowering of [DstBranch] in transition expansion scales each
                branch's rate by its weight. *)
          let entry_branch : (stoich_ref * expr) list =
            List.map (fun b ->
              let first_cell = List.hd (branch_cells b) in
              ((first_cell, []), weight_of_branch b)) branches
          in
          let redirect_entry (t : transition_decl) : destination_form =
            (* Replace a [DstSum] mention of [src] (the inflow target) with the
               weighted branch. A transition that does not target [src] is left
               alone. A [DstBranch] inflow into [src] is refused with E224, as a
               multi-destination one is, rather than reaching E503 for an unknown
               compartment later. *)
            match t.trdst with
            | DstSum refs when List.exists (fun (c, _) -> c = src) refs ->
              let others = List.filter (fun (c, _) -> c <> src) refs in
              if others = [] then DstBranch entry_branch
              else begin
                (* A multi-destination inflow [--> src + X] cannot be split across
                   the mixture's entry branches: weighting src's stages and also
                   keeping X would double the drain from the source (X as a
                   weight-1 sibling) and decouple X from the branch event. Only
                   single-destination inflows are accepted. Erlang staging keeps
                   [--> src + X] as one transition, so this applies to
                   [hyper_erlang] only. *)
                Diagnostics.error ctx.diags ~code:"E224"
                  ~loc:(diag_loc_of_ast_ctx ctx t.trloc)
                  ~message:(Printf.sprintf
                    "transition '%s': an inflow into the hyper-staged compartment \
                     '%s' also produces other compartments; a multi-destination \
                     inflow cannot be split across the mixture's entry branches"
                    t.trname src)
                  ~hint:"enter a hyper_erlang-staged source with single-destination \
                         inflows (`--> src`); move the co-products to a separate \
                         transition, or use manual per-stage compartments"
                  ();
                (* The other destinations are dropped so the refused lowering
                   stays well formed; E224 fails the compile, so it is not used. *)
                DstBranch entry_branch
              end
            | DstBranch brs when List.exists (fun ((c, _), _) -> c = src) brs ->
              (* A branching inflow [--> { src : w, ... }] into the hyper-staged
                 source cannot be composed with the mixture's own entry
                 branching, and is refused with the same E224. Its [src] branch
                 is pointed at the first stage cell so the refused lowering does
                 not also report E503 for the removed compartment; E224 fails the
                 compile, so the rewrite is not used. *)
              Diagnostics.error ctx.diags ~code:"E224"
                ~loc:(diag_loc_of_ast_ctx ctx t.trloc)
                ~message:(Printf.sprintf
                  "transition '%s': a branching inflow (`--> { … }`) into the \
                   hyper-staged compartment '%s' is not supported; a staged source \
                   must be entered by single-destination inflows (`--> %s`)"
                  t.trname src src)
                ~hint:"move the branch into a separate transition, or use manual \
                       per-stage compartments"
                ();
              let s1 = List.hd (branch_cells (List.hd branches)) in
              DstBranch (List.map (fun ((c, items), w) ->
                if c = src then ((s1, items), w) else ((c, items), w)) brs)
            | _ -> t.trdst
          in

          (* 4. Replace the [via] transition with the generated chains, and
                redirect every other transition's inflow into the staged source
                to the weighted branch. *)
          ctx.via_transitions <-
            List.rev_map (fun (s : transition_decl) -> (s.trname, tr.trname))
              synthesized
            @ ctx.via_transitions;
          ctx.transitions <- List.concat_map (fun (t : transition_decl) ->
            if t.trname = tr.trname then synthesized
            else begin
              let trdst = redirect_entry t in
              if trdst <> t.trdst then
                ctx.hyper_entries <- (t.trname, (src, tr.trname)) :: ctx.hyper_entries;
              [ { t with trdst } ]
            end
          ) ctx.transitions;

          (* 5. Split `init { src = n }` across the branch first-stages by weight:
                `init { src = n }` ⇒ `init { I__b1__1 = n*w_1, I__b2__1 = n*w_2, … }`.
                [src] is unstratified (E248 refuses the other case), so an
                unindexed entry with no binders is the form to split. *)
          ctx.init_entries <- List.concat_map (fun (ie : init_entry) ->
            if ie.icomp = src && ie.ibindings = [] && ie.iindices = [] then
              match ie.ivalue with
              | IVExpr v ->
                (* In the modeller's [I = 10], 10 is a count because it is a
                   whole term of the initial value. Inside the split's product it
                   would be a pure number, so the split makes each whole-term
                   literal a ['count] literal of the same value. *)
                let rec counted = function
                  | EConst c -> EUnit (c, Count)
                  | EBinOp ((Add | Sub) as op, a, b) -> EBinOp (op, counted a, counted b)
                  | EUnOp (Neg, a) -> EUnOp (Neg, counted a)
                  | e -> e
                in
                List.map (fun b ->
                  { ie with
                    icomp   = List.hd (branch_cells b);
                    ivalue  = IVExpr (EBinOp (Mul, counted v, weight_of_branch b)) })
                  branches
              | IVLaw (l, _, lloc) ->
                (* A drawn initial value is not split by branch weight. Scaling
                   a Poisson rate would be correct (thinning a Poisson gives
                   independent Poissons), but the same rewrite of a binomial or
                   negative binomial changes the distribution instead of
                   partitioning it. The entry is refused, naming the compartment
                   and the law. *)
                Diagnostics.error ctx.diags ~code:"E346"
                  ~loc:(diag_loc_of_ast_ctx ctx lloc)
                  ~message:(Printf.sprintf
                    "init '%s' is drawn from `%s`, but '%s' is hyper-staged into \
                     weighted branches; a drawn seed cannot be split across them"
                    src (lik_family_name l) src)
                  ~hint:(Printf.sprintf
                    "seed the branch first-stage cells directly (one `~` entry \
                     per branch), or write '%s' as a computed initial value" src)
                  ();
                [ ie ]
            else [ ie ]
          ) ctx.init_entries;

          (* 6. Rewrite every bare [src] in a rate position into the sum over
                all branch stage cells (in the force of infection, [let]s,
                [balance], observations and the split initial values). The
                generated chains name the branch cells, so they are unchanged. *)
          apply_via_rewrite ctx (sum_hyper_refs ~src ~cells:all_cells);

          (* 7. Remove the compartment [src]: its per-branch cells hold its whole
                population, and a remaining [src] would be read by a bare name
                in place of their sum, while no transition fills it. *)
          ctx.comp_decls <- List.filter (fun (cd : compartment_decl) ->
            cd.cname <> src) ctx.comp_decls;
          ctx.hyper_staged <- (src, tr.trname) :: ctx.hyper_staged
        end

      | _ -> ()  (* unreachable: to_lower only holds single-source via specs *)
    ) to_lower;
    (* Drop every [via] transition left (a law that failed its checks, or a
       refused structure), so none reaches [expand_transitions_counted], which
       reports a [via] it meets as an internal error. Its own diagnostic has
       been reported and fails the compile. *)
    ctx.transitions <- List.filter (fun (t : transition_decl) ->
      match t.trdyn with Via _ -> false | Rate _ -> true) ctx.transitions
  end

(* ── Dimensions pass ─────────────────────────────────────────────────────── *)

(** Read unique values from a named column in a file, preserving first-occurrence order.
    Returns (levels, n_rows, n_duplicates). *)
let read_dim_column_from_file ctx path col_name =
  let col_pos = ref (-1) in
  let seen = Hashtbl.create 16 in
  let order = ref [] in
  let n_rows = ref 0 in
  let n_dups = ref 0 in
  let on_header headers =
    (match List.find_index (fun h -> h = col_name) headers with
     | Some i -> col_pos := i
     | None ->
       Diagnostics.error ctx.diags
         ~code:"E218"
         ~loc:Diagnostics.no_loc
         ~message:(Printf.sprintf "column '%s' not found in %s (headers: %s)"
           col_name path (String.concat ", " headers))
         ())
  in
  let on_row _row_num cols =
    incr n_rows;
    if !col_pos >= 0 then
      match List.nth_opt cols !col_pos with
      | None -> ()
      | Some cell ->
        let v = String.trim cell in
        if v <> "" then begin
          if Hashtbl.mem seen v then incr n_dups
          else begin
            Hashtbl.add seen v ();
            order := v :: !order
          end
        end
  in
  let on_done () = (List.rev !order, !n_rows, !n_dups) in
  match read_csv_rows ctx path
          ~ref_desc:"read()" ~ref_hint_example:"read(\"data/levels.tsv\")"
          ~on_header ~on_row ~on_done with
  | Some result -> result
  | None -> ([], 0, 0)

(** Pass 1: process DDimensions declarations, populate [ctx.domains].
    Emits warnings for duplicate file rows collapsed into unique levels. *)
let resolve_dimensions ctx =
  let is_synthesized_stage name =
    List.exists (fun r -> r.res_stage_dim = name) ctx.residences
  in
  List.iter (fun de ->
    if Domain_registry.mem_name ctx.domains de.dename then
      Diagnostics.error ctx.diags
        ~code:"E212"
        ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "dimension '%s' is declared more than once in dimensions {}" de.dename)
        ()
    else begin
      let levels, ordering, source = match de.desrc with
        | DInline vs ->
          let source =
            if is_synthesized_stage de.dename then Domain_registry.Src_synthesized_stage
            else Domain_registry.Src_inline
          in
          (vs, Domain_registry.Ordered Domain_registry.Declared, source)
        | DRead { fn_name; path; col_kw; col } ->
          (* The parser accepts any [IDENT(STRING, IDENT = STRING)] here, so
             [load("pop.tsv", column = "patch")] and
             [read(..., banana = "patch")] parse; the function name and the
             keyword are checked here. *)
          if fn_name <> "read" then
            Diagnostics.error ctx.diags
              ~code:"E275"
              ~loc:Diagnostics.no_loc
              ~message:(Printf.sprintf
                "unknown dimension source function '%s' — use `read(...)`"
                fn_name)
              ~hint:"example: patch = read(\"pop.tsv\", column = \"patch\")"
              ();
          if col_kw <> "column" then
            Diagnostics.error ctx.diags
              ~code:"E276"
              ~loc:Diagnostics.no_loc
              ~message:(Printf.sprintf
                "unknown keyword '%s' for read(...) — use `column = \"...\"`"
                col_kw)
              ~hint:"valid keywords: column"
              ();
          let (vs, n_rows, n_dups) = read_dim_column_from_file ctx path col in
          (* A dimension read from a file is not reported when it is read;
             [camdlc inspect] lists each dimension's levels. Duplicate rows,
             which the read collapses, are worth a warning (W311). *)
          if n_dups > 0 then
            Diagnostics.warning ctx.diags
              ~code:"W311"
              ~loc:Diagnostics.no_loc
              ~message:(Printf.sprintf
                "dimension '%s' from %s column \"%s\": %d duplicate rows \
                 collapsed to %d unique levels (of %d total)"
                de.dename path col n_dups (List.length vs) n_rows)
              ();
          (vs,
           Domain_registry.Unordered,
           Domain_registry.Src_file { path; column = col; order_by = None })
      in
      let loc = diag_loc_of_ast_ctx ctx de.despan in
      (match Domain_registry.register ctx.domains
               ~name:de.dename ~levels ~ordering ~source ~loc with
       | Ok (_, reg') -> ctx.domains <- reg'
       | Error (`Duplicate _) -> ())
    end
  ) ctx.dim_decls;
  (* Validate: every stratify dimension must be registered *)
  List.iter (fun sd ->
    if not (Domain_registry.mem_name ctx.domains sd.sdim) then
      Diagnostics.error ctx.diags
        ~code:"E214"
        ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "stratify(by = '%s') has no levels: declare it in dimensions { %s = [...] }"
          sd.sdim sd.sdim)
        ();
    (match sd.sonly with
     | Some only ->
       List.iter (fun cname ->
         if List.exists (fun (dc : derived_compartment_decl) -> dc.dcname = cname) ctx.derived_decls then
           Diagnostics.error ctx.diags ~code:"E426"
             ~loc:(diag_loc_of_ast_ctx ctx sd.sspan)
             ~message:(Printf.sprintf
               "stratify(by = %s, only = [...]): derived compartment '%s' cannot be stratified"
               sd.sdim cname)
             ~hint:"indexed derived compartments are not supported yet; omit derived compartments from `only = [...]` (bare `stratify(by = ...)` skips them automatically)"
             ()) only
     | None -> ())
  ) ctx.stratifies

(** The dimension of a unit literal as exponents of population and time,
    (P_exp, T_exp), for a unit that annotates a table or a forcing, which
    the dimension checker then reads. *)
let unit_lit_to_dim = function
  | Days | Weeks | Months | Years      -> (0, 1)   (* time *)
  | PerDay | PerWeek | PerMonth | PerYear -> (0, -1) (* rate *)
  | Count                              -> (1, 0)   (* population *)
  | Ratio                              -> (0, 0)   (* dimensionless multiplier *)

(* ── Stratification helpers ──────────────────────────────────────────────── *)

let strat_applies_to _ctx cname sd =
  match sd.sonly with
  | None      -> true
  | Some only -> List.mem cname only

let comp_dims ctx cname =
  if Hashtbl.mem ctx.derived_tbl cname then []
  else
    List.filter_map (fun sd ->
      if strat_applies_to ctx cname sd then Some sd.sdim else None
    ) ctx.stratifies

let expand_compartment_name ctx cname =
  let dims = comp_dims ctx cname in
  if dims = [] then [cname]
  else begin
    (* [dims] are stratify dimensions; an undeclared one is E214 in
       [resolve_dimensions], so giving it no levels here only shrinks the cell
       list of a model that already fails. *)
    let all_vals = List.map (fun d -> (d, dim_levels_or_empty ctx d)) dims in
    let rec cart = function
      | [] -> [[]]
      | (_, vs) :: rest ->
        let tails = cart rest in
        List.concat_map (fun v -> List.map (fun t -> v :: t) tails) vs
    in
    List.map (fun combo -> String.concat "_" (cname :: combo)) (cart all_vals)
  end

let all_expanded_compartments ctx =
  List.concat_map (fun cd -> expand_compartment_name ctx cd.cname) ctx.comp_decls

(** Expand an indexed-declaration's `<base>_<level>...` names over the
    cartesian product of its declared dims' levels, in row-major order —
    the same name-mangling `resolve_ident_name` / `build_lookup_tables`
    produce for indexed parameters and forcings. A dim with no registered
    levels contributes nothing: for an indexed parameter that case is E330
    ([expand_parameters]), and for a forcing it surfaces as the E100 on the
    unexpanded name. Neither is silent, so this expander stays a pure
    name-producer and does not diagnose. *)
let expand_indexed_decl_names ctx base dims =
  if dims = [] then [base]
  else
    let level_lists = List.map (dim_levels_or_empty ctx) dims in
    if List.exists (fun l -> l = []) level_lists then []
    else
      let rec cart = function
        | [] -> [[]]
        | vs :: rest ->
          let tails = cart rest in
          List.concat_map (fun v -> List.map (fun t -> v :: t) tails) vs
      in
      List.map (fun combo -> String.concat "_" (base :: combo)) (cart level_lists)

(** Refuses a name declared twice, in one namespace or in two (E278,
    spec §26.10).

    [build_lookup_tables] fills every namespace table with [Hashtbl.replace],
    so the last declaration of a name wins. A duplicate within a namespace
    ([let beta = ...] twice) or the same name in two namespaces (a parameter
    [N] and a [let N]) would otherwise resolve to whichever the lookup order
    favours, and change the model's equations without a word.

    The check enumerates every declared identifier, both the base name and
    its expanded cell names, across the namespaces [resolve_ident_name]
    consults (compartments, parameters, lets, forcings, tables). Comparing
    base names only would miss a compartment [R0] stratified to [R0_a] and an
    indexed parameter [R0[g]] that also expands to [R0_a]. Each name claimed
    by two declarations is reported once, naming every declaration. The
    compartments and parameters are given their source locations; lets,
    forcings and tables are named without one. *)
let check_declaration_names ctx =
  (* Each entry: (identifier, namespace-label, source-loc).  We record one
     entry per *occurrence*; a name with >1 entry is the collision. *)
  let entries : (string * string * Diagnostics.loc) list ref = ref [] in
  let add name ns loc = entries := (name, ns, loc) :: !entries in
  (* Compartments — the stratified cells, plus (for a stratified compartment)
     the bare base name: a stratified `R` answers to `R` (a PopSum aggregate) as
     well as `R_north`/`R_south`, so a `let` or parameter named like the base
     collides with it; registering only the cells would let that name shadow
     the aggregate. *)
  List.iter (fun (cd : compartment_decl) ->
    let loc = diag_loc_of_ast_ctx ctx cd.cloc in
    let cells = expand_compartment_name ctx cd.cname in
    let names =
      if comp_dims ctx cd.cname = [] then cells else cd.cname :: cells in
    List.iter (fun n -> add n "compartment" loc) names
  ) ctx.comp_decls;
  (* Derived compartments — scalar in v1, registered in the same single namespace. *)
  List.iter (fun (dc : derived_compartment_decl) ->
    add dc.dcname "derived compartment" (diag_loc_of_ast_ctx ctx dc.dcloc)
  ) ctx.derived_decls;
  (* Parameters — scalar by name; indexed by expanded `<base>_<level>`. *)
  List.iter (fun pd ->
    match pd with
    | PScalar p -> add p.pname "parameter" (diag_loc_of_ast_ctx ctx p.ploc)
    | PIndexed p ->
      let loc = diag_loc_of_ast_ctx ctx p.ploc in
      List.iter (fun n -> add n "parameter" loc)
        (expand_indexed_decl_names ctx p.pname p.pdims)
  ) ctx.param_decls;
  (* Let bindings, by name, without a location. *)
  List.iter (fun lb -> add lb.lname "let" Diagnostics.no_loc) ctx.let_bindings;
  (* Forcings / time functions — base + expanded over declared indices. *)
  List.iter (fun (fd : func_decl) ->
    let dims = List.filter_map (function
      | IBind (_, d) | IConsec (_, _, d) -> Some d | IComp _ | IStages _ -> None) fd.findices in
    List.iter (fun n -> add n "forcing" Diagnostics.no_loc)
      (expand_indexed_decl_names ctx fd.fname dims)
  ) ctx.func_decls;
  (* Noise drivers — base name + expanded cells over declared indices/axes. *)
  List.iter (fun (nd : noise_decl) ->
    let loc = diag_loc_of_ast_ctx ctx nd.ndloc in
    let dims = match nd.ndindexing with
      | NoiseBinders ibs ->
        List.filter_map (function
          | IBind (_, d) | IConsec (_, _, d) -> Some d | IComp _ | IStages _ -> None) ibs
      | NoiseAxes ds -> ds
      | NoiseMixed -> []
    in
    let expanded = expand_indexed_decl_names ctx nd.ndname dims in
    let names =
      if dims = [] then expanded else nd.ndname :: expanded in
    List.iter (fun n -> add n "noise driver" loc) names
  ) ctx.noise_decls;
  (* Tables — one declaration per table name. *)
  List.iter (fun (td : table_decl) ->
    add td.tname "table" (diag_loc_of_ast_ctx ctx td.tloc)
  ) ctx.table_decls;
  (* Group occurrences by identifier, preserving first-seen order for
     deterministic diagnostics. *)
  let order = ref [] in
  let groups : (string, (string * Diagnostics.loc) list ref) Hashtbl.t =
    Hashtbl.create 64 in
  List.iter (fun (name, ns, loc) ->
    match Hashtbl.find_opt groups name with
    | Some r -> r := (ns, loc) :: !r
    | None -> Hashtbl.add groups name (ref [(ns, loc)]); order := name :: !order
  ) (List.rev !entries);
  List.iter (fun name ->
    let occs = List.rev !(Hashtbl.find groups name) in
    if List.length occs > 1 then begin
      let nss = List.sort_uniq compare (List.map fst occs) in
      let message =
        if List.length nss = 1 then
          Printf.sprintf
            "duplicate %s declaration '%s': declared %d times"
            (List.hd nss) name (List.length occs)
        else
          Printf.sprintf
            "name '%s' is declared in multiple namespaces (%s); a \
             reference to it would be ambiguous"
            name (String.concat ", " nss)
      in
      let related = List.map (fun (ns, (loc : Diagnostics.loc)) ->
        if loc.Diagnostics.line > 0
        then (loc, Printf.sprintf "declared here as %s" ns)
        else (Diagnostics.no_loc,
              Printf.sprintf "also declared as %s '%s'" ns name)
      ) occs in
      (* Point the primary span at the first occurrence that has a real loc. *)
      let primary = match List.find_opt (fun (_, (l : Diagnostics.loc)) ->
          l.Diagnostics.line > 0) occs with
        | Some (_, l) -> l | None -> Diagnostics.no_loc in
      Diagnostics.error ctx.diags ~code:"E278" ~loc:primary ~message
        ~hint:"declaration names must be unique across compartments, \
               parameters, lets, forcings, noise drivers, and tables (including after \
               stratification expansion) — rename or remove one"
        ~related ()
    end
  ) (List.rev !order)

(** Build O(1) lookup tables from the declaration lists and [ctx.domains].
    Call after resolve_dimensions so expanded indexed param names are known. *)
let build_lookup_tables ctx =
  (* let bindings: name -> binding *)
  let lt = Hashtbl.create (List.length ctx.let_bindings) in
  List.iter (fun lb -> Hashtbl.replace lt lb.lname lb) ctx.let_bindings;
  ctx.let_tbl <- lt;
  (* compartment decls: name -> decl *)
  let ct = Hashtbl.create (List.length ctx.comp_decls) in
  List.iter (fun cd -> Hashtbl.replace ct cd.cname cd) ctx.comp_decls;
  ctx.comp_tbl <- ct;
  (* derived compartment decls: name -> decl *)
  let dt = Hashtbl.create (List.length ctx.derived_decls) in
  List.iter (fun (dc : derived_compartment_decl) -> Hashtbl.replace dt dc.dcname dc) ctx.derived_decls;
  ctx.derived_tbl <- dt;
  (* scalar params: name -> unit *)
  let spt = Hashtbl.create (List.length ctx.param_decls) in
  List.iter (fun pd -> match pd with
    | PScalar p -> Hashtbl.replace spt p.pname ()
    | _ -> ()
  ) ctx.param_decls;
  ctx.scalar_param_tbl <- spt;
  (* expanded indexed param names: "R0_urban" etc. -> unit *)
  let ept = Hashtbl.create 16 in
  List.iter (fun pd -> match pd with
    | PIndexed { pname; pdims; _ } ->
      List.iter (fun nm -> Hashtbl.replace ept nm ())
        (expand_indexed_decl_names ctx pname pdims)
    | _ -> ()
  ) ctx.param_decls;
  ctx.expanded_param_tbl <- ept;
  (* func decls: name -> decl *)
  let ft = Hashtbl.create (List.length ctx.func_decls) in
  List.iter (fun (fd : func_decl) -> Hashtbl.replace ft fd.fname fd) ctx.func_decls;
  ctx.func_tbl <- ft;
  (* noise decls: base name -> decl; expanded names -> unit *)
  let nt = Hashtbl.create (List.length ctx.noise_decls) in
  let ent = Hashtbl.create 16 in
  List.iter (fun (nd : noise_decl) ->
    Hashtbl.replace nt nd.ndname nd;
    let dims = match nd.ndindexing with
      | NoiseBinders ibs ->
        List.filter_map (function IBind (_, d) -> Some d | _ -> None) ibs
      | NoiseAxes ds -> ds
      | NoiseMixed -> []
    in
    List.iter (fun nm -> Hashtbl.replace ent nm ())
      (expand_indexed_decl_names ctx nd.ndname dims)
  ) ctx.noise_decls;
  ctx.noise_tbl <- nt;
  ctx.expanded_noise_tbl <- ent;
  (* expanded compartment names: prime the hash table *)
  let ec = Hashtbl.create 64 in
  List.iter (fun n -> Hashtbl.replace ec n ()) (all_expanded_compartments ctx);
  ctx.expanded_comp_tbl <- ec

(* ── Table helpers ───────────────────────────────────────────────────────── *)

let find_table_decl ctx (tname : string) : table_decl option =
  List.find_opt (fun (td : table_decl) -> td.tname = tname) ctx.table_decls

let is_list_table ctx (tname : string) : bool =
  match find_table_decl ctx tname with
  | Some td -> td.tcell = TCellList
  | None    -> false

let check_table_dimensions ctx =
  List.iter (fun (td : table_decl) ->
    let loc = diag_loc_of_ast_ctx ctx td.tloc in
    List.iter (fun (a : table_axis_decl) ->
      if dim_values ctx a.ta_dim = None then
        ignore (report_undeclared_dim ctx ~loc a.ta_dim : bool)
    ) td.taxes
  ) ctx.table_decls

(** Validate a table's kind/unit pairing (E380) and axis labels (E381). *)
let validate_table_header ctx (td : table_decl) =
  let loc = diag_loc_of_ast_ctx ctx td.tloc in
  let kind_name = table_kind_label td.tkind in
  (* Unit rules (proposal §3):
     - rate: required, must be per_*
     - duration: required, must be days/weeks/months/years
     - positive, real: optional, any unit
     - count, probability, instant: forbidden *)
  (match td.tkind, td.tunit with
   | PRate, None ->
     Diagnostics.error ctx.diags ~code:"E380" ~loc
       ~message:(Printf.sprintf "rate table '%s' requires a rate unit" td.tname)
       ~hint:(Printf.sprintf
         "write `%s[...] : rate 'per_day` (valid rate units: 'per_day, 'per_week, 'per_month, 'per_year)"
         td.tname) ()
   | PRate, Some (PerDay | PerWeek | PerMonth | PerYear) -> ()
   | PRate, Some u ->
     Diagnostics.error ctx.diags ~code:"E380" ~loc
       ~message:(Printf.sprintf "rate table '%s' cannot take unit '%s'" td.tname (unit_lit_to_string u))
       ~hint:"valid rate units are 'per_day, 'per_week, 'per_month, 'per_year" ()
   | PDuration, None ->
     Diagnostics.error ctx.diags ~code:"E380" ~loc
       ~message:(Printf.sprintf "duration table '%s' requires a duration unit" td.tname)
       ~hint:(Printf.sprintf
         "write `%s[...] : duration 'days` (valid duration units: 'days, 'weeks, 'months, 'years)"
         td.tname) ()
   | PDuration, Some (Days | Weeks | Months | Years) -> ()
   | PDuration, Some u ->
     Diagnostics.error ctx.diags ~code:"E380" ~loc
       ~message:(Printf.sprintf "duration table '%s' cannot take unit '%s'" td.tname (unit_lit_to_string u))
       ~hint:"valid duration units are 'days, 'weeks, 'months, 'years" ()
   | (PCount | PProbability | PInstant), Some u ->
     Diagnostics.error ctx.diags ~code:"E380" ~loc
       ~message:(Printf.sprintf "table '%s' of kind '%s' cannot carry unit '%s'"
                   td.tname kind_name (unit_lit_to_string u))
       ~hint:(Printf.sprintf "drop '%s' — `%s` values have a fixed scale" (unit_lit_to_string u) kind_name) ()
   | (PCount | PProbability | PInstant), None -> ()
   | (PPositive | PReal), _ -> ());

  (* Axis label rules (proposal §3):
     - repeated dimension must have distinct explicit labels
     - duplicate axis labels refused
     - axis label equal to table name refused
     - explicit axis label matching a DIFFERENT declared dimension refused *)
  let dim_counts = Hashtbl.create 4 in
  List.iter (fun (a : table_axis_decl) ->
    Hashtbl.replace dim_counts a.ta_dim
      (1 + Option.value ~default:0 (Hashtbl.find_opt dim_counts a.ta_dim))
  ) td.taxes;
  let seen_labels = Hashtbl.create 4 in
  List.iter (fun (a : table_axis_decl) ->
    if a.ta_label = td.tname then
      Diagnostics.error ctx.diags ~code:"E381" ~loc
        ~message:(Printf.sprintf
          "table '%s': axis label '%s' collides with the table's own name (both would claim file column '%s')"
          td.tname a.ta_label td.tname)
        ~hint:(Printf.sprintf "give the axis a distinct label, e.g. `%s[group: %s]`" td.tname a.ta_dim) ();
    if Option.value ~default:0 (Hashtbl.find_opt dim_counts a.ta_dim) > 1
       && not a.ta_explicit_label then
      Diagnostics.error ctx.diags ~code:"E381" ~loc
        ~message:(Printf.sprintf
          "table '%s' repeats dimension '%s' without distinct axis labels"
          td.tname a.ta_dim)
        ~hint:(Printf.sprintf
          "label each '%s' axis, e.g. `%s[src: %s, dst: %s]`"
          a.ta_dim td.tname a.ta_dim a.ta_dim) ();
    if Hashtbl.mem seen_labels a.ta_label then
      Diagnostics.error ctx.diags ~code:"E381" ~loc
        ~message:(Printf.sprintf "table '%s' repeats axis label '%s'" td.tname a.ta_label)
        ~hint:"each axis of a table must have a unique label" ()
    else Hashtbl.replace seen_labels a.ta_label ();
    if a.ta_explicit_label && a.ta_label <> a.ta_dim
       && dim_values ctx a.ta_label <> None then
      Diagnostics.error ctx.diags ~code:"E381" ~loc
        ~message:(Printf.sprintf
          "table '%s': axis label '%s' on dimension '%s' shadows another declared dimension '%s'"
          td.tname a.ta_label a.ta_dim a.ta_label)
        ~hint:"choose an axis label that is not the name of another declared dimension" ()
  ) td.taxes

(** Scale a list of Ir.Const values from `unit` to the model's time unit,
    refusing non-finite results after scaling (E382) and non-constant entries (E217). *)
let scale_table_values ctx ~loc ~table_name ~unit values =
  let scale = unit_to_model_time ctx 1.0 unit in
  if scale = 1.0 then values
  else List.map (fun v ->
    match v with
    | Ir.Const f ->
      let scaled = f *. scale in
      if not (Float.is_finite scaled) then begin
        Diagnostics.error ctx.diags ~code:"E382" ~loc
          ~message:(Printf.sprintf
            "table '%s': value %g overflows after unit conversion ('%s, scale %g)"
            table_name f (unit_lit_to_string unit) scale) ();
        Ir.Const 0.0
      end else Ir.Const scaled
    | other ->
      Diagnostics.error ctx.diags
        ~code:"E217" ~loc
        ~message:(Printf.sprintf
          "table '%s' has a '%s annotation but non-constant entries; \
           unit conversion of symbolic (parameter/expression) table \
           values isn't yet supported — declare values as plain \
           numbers or drop the unit annotation"
          table_name (unit_lit_to_string unit))
        ();
      other
  ) values

(** Declared dimension names of table [tname], or [None] when no table declares
    that name. *)
let table_dims ctx tname : string list option =
  match find_table_decl ctx tname with
  | Some td -> Some (List.map (fun a -> a.ta_dim) td.taxes)
  | None    -> None

(** Return the 0-based index of `value_name` within dimension
    `dim_name`'s ordered level list, as a float. Emits E263 and returns
    0 when the lookup fails.

    A miss is an error because the alternative, returning 0 silently, makes
    `C_age[typo]` resolve to `C_age[0]`: a stratified contact matrix with a
    mistyped key would use the wrong entry. The 0 returned after the
    diagnostic lets traversal continue and report further errors in the same
    pass; the diagnostic stops compilation at exit.

    The two failures get two messages. An undeclared axis
    (`tables { C : age × aeg = … }`, then `C[a, child]`) is reported as an
    undeclared dimension rather than as `'child' is not a level of dimension
    'aeg'`, which would point at the index the user wrote correctly instead of
    at the axis that does not exist. [dim_values] returning [None] for an
    undeclared dimension, distinct from a declared one with no levels, is what
    makes this possible.

    The undeclared case goes through [report_undeclared_dim], so an axis
    already reported at its table declaration is not reported again here: the
    declaration is the better span, and one typo earns one diagnostic. The
    call still reports on its own for an undeclared dimension that no table
    declares, since a shaped `let`'s index dimensions reach this function too.

    There is no "did you mean" hint; the hint lists every valid level. *)
let dim_value_index ctx ~loc dim_name value_name =
  match Domain_registry.find_by_name ctx.domains dim_name with
  | None ->
    ignore (report_undeclared_dim ctx ~loc dim_name : bool);
    0.0
  | Some info ->
    (match Domain_registry.lookup_level ctx.domains info.id value_name with
     | Some v -> float_of_int v.ordinal
     | None ->
       let values = Array.to_list info.levels in
       Diagnostics.error ctx.diags
         ~code:"E263" ~loc
         ~message:(Printf.sprintf
           "'%s' is not a level of dimension '%s'" value_name dim_name)
         ~hint:(Printf.sprintf "valid levels: %s"
           (if values = [] then "(none)" else String.concat ", " values))
         ();
       0.0)

(* ── Normalize expr ──────────────────────────────────────────────────────── *)

let rec normalize_expr (e : Ir.expr) : Ir.expr =
  match e with
  | Ir.BinOp { op = Ir.Add; left; right } -> (
    let l = normalize_expr left in
    let r = normalize_expr right in
    let rec collect_pops acc = function
      | Ir.Pop name  -> Some (name :: acc)
      | Ir.PopSum ps -> Some (List.rev_append ps acc)
      | Ir.BinOp { op = Ir.Add; left; right } -> (
          match collect_pops acc left with
          | Some acc' -> collect_pops acc' right
          | None -> None)
      | _ -> None
    in
    match collect_pops [] (Ir.BinOp { op = Ir.Add; left = l; right = r }) with
    | Some pops when List.length pops >= 2 -> Ir.PopSum (List.rev pops)
    | _ -> Ir.BinOp { op = Ir.Add; left = l; right = r }
  )
  | Ir.BinOp b ->
    let l = normalize_expr b.left in
    let r = normalize_expr b.right in
    Ir.BinOp { b with left = l; right = r }
  | Ir.UnOp u ->
    Ir.UnOp { u with arg = normalize_expr u.arg }
  | Ir.Cond c ->
    Ir.Cond { pred  = normalize_expr c.pred;
               then_ = normalize_expr c.then_;
               else_ = normalize_expr c.else_ }
  | other -> other

let ir_bin_op = function
  | Ast.Add -> Ir.Add | Ast.Sub -> Ir.Sub | Ast.Mul -> Ir.Mul
  | Ast.Div -> Ir.Div | Ast.Pow -> Ir.Pow
  | Ast.Eq  -> Ir.Eq  | Ast.Neq -> Ir.Neq
  | Ast.Lt  -> Ir.Lt  | Ast.Gt  -> Ir.Gt
  | Ast.Le  -> Ir.Le  | Ast.Ge  -> Ir.Ge

let ir_un_op = function
  | Ast.Neg   -> Ir.Neg  | Ast.Exp   -> Ir.Exp  | Ast.Log  -> Ir.Log
  | Ast.Sqrt  -> Ir.Sqrt | Ast.Abs   -> Ir.Abs  | Ast.Floor -> Ir.Floor
  | Ast.Ceil  -> Ir.Ceil
  | Ast.Sin   -> Ir.Sin  | Ast.Cos   -> Ir.Cos  | Ast.Tanh -> Ir.Tanh
  (* `sum(e)` is the value of [e]; both callers ([resolve_expr] and the quantity
     classifier's [build_scalar_expr]) resolve it to its body before reaching
     here, so there is no IR operator for it to become. *)
  | Ast.Total -> invalid_arg "ir_un_op: Total is resolved to its body by its callers"

(* ── Indexed parameter helpers ────────────────────────────────────────────── *)

(** True if [name] is the base name of an indexed parameter declaration. *)
let is_indexed_param ctx name =
  List.exists (fun pd ->
    match pd with
    | PIndexed p -> p.pname = name
    | _ -> false
  ) ctx.param_decls

(** True if [name] matches any fully-expanded indexed param (e.g. "R0_urban"). *)
let is_expanded_indexed_param_name ctx name =
  Hashtbl.mem ctx.expanded_param_tbl name

(** The kind of declaration [name] refers to, as a noun for a diagnostic, or
    [None] when nothing declares it. Consults the base-name namespaces only —
    an expanded cell name (`S_child`) is not what a user writes as a binder.

    Used by E283 (a binder may not reuse a declared name) and by the
    E287 hint, which must not suggest a binder that would trip that rule.
    Order follows E278's namespace list; a name can only be in one of them,
    since E278 rejects cross-namespace duplicates outright. *)
let declared_global_kind ctx name : string option =
  if Hashtbl.mem ctx.comp_tbl name then Some "compartment"
  else if Hashtbl.mem ctx.scalar_param_tbl name || is_indexed_param ctx name
  then Some "parameter"
  else if Hashtbl.mem ctx.let_tbl name then Some "let binding"
  else if Hashtbl.mem ctx.func_tbl name then Some "forcing"
  else if table_dims ctx name <> None then Some "table"
  else None

(** Resolve an index token in index position (inside [...]):
    1. Check substitution env  → stratum value via env binding
    2. Check if it is directly a member of any dimension → use as-is
    3. Otherwise → emit E100 and return the token unchanged *)
let resolve_index ctx (env : (string * string) list) idx =
  match List.assoc_opt idx env with
  | Some concrete -> concrete
  | None ->
    let all_vals = Domain_registry.all_level_names ctx.domains in
    if List.mem idx all_vals then idx
    else begin
      Diagnostics.error ctx.diags
        ~code:"E100"
        ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "unknown index value '%s'" idx)
        ~hint:"use a bound variable from [...] or a literal dimension member"
        ();
      idx  (* continue with placeholder *)
    end

(* ── Expression resolver ─────────────────────────────────────────────────── *)

let index_item_to_str env item =
  match item with
  | IPosn (EIdent (s, _))     -> (match List.assoc_opt s env with Some v -> v | None -> s)
  | IPosn _                   -> "?"
  | INamed (_, EIdent (s, _)) -> (match List.assoc_opt s env with Some v -> v | None -> s)
  | INamed (_, _)             -> "?"
  | IStage _                  -> "?"   (* replaced by [lower_stage_forms] *)

(** The declared dimension names behind an [index_binding list] — the shape
    [let], forcings, transitions and observation streams store their indices in,
    as opposed to the plain [string list] that [comp_dims] / [table_dims] /
    [indexed_param_dims] return. [IComp] binds over compartments rather than a
    dimension and contributes nothing to name-mangling order. *)
let dims_of_index_bindings (bs : index_binding list) : string list =
  List.filter_map (function
    | IBind (_, d)      -> Some d
    | IConsec (_, _, d) -> Some d
    | IComp _ | IStages _           -> None) bs

(** The residence whose stages the [via] lowering expanded transition
    [tname] over, when it is a competing exit or a move within a staged
    compartment. *)
let stage_expansion ctx (tname : string) : residence option =
  List.find_opt (fun (r : residence) -> List.mem tname r.res_exits) ctx.residences

(** The residence of compartment [comp], when a [via erlang] law with more
    than one stage staged it. *)
let residence_of ctx (comp : string) : residence option =
  List.find_opt (fun (r : residence) -> r.res_compartment = comp) ctx.residences

(** Whether [items], the indices written on a reference to the staged
    compartment of [r], make it a residence reference: every population
    dimension indexed and no stage. *)
let is_residence_ref (r : residence) (items : index_item list) : bool =
  List.length items = r.res_n_pop
  && not (List.exists (function
       | INamed (d, _) -> d = r.res_stage_dim
       | IPosn _ | IStage _ -> false) items)

(** E368: an action names a compartment whose dwell a [via hyper_erlang] law
    sets. Returns whether it reported, so the caller resolves nothing more. *)
let refuse_hyper_action_target ctx ~loc ~name ~(what : string) (comp : string) : bool =
  match List.assoc_opt comp ctx.hyper_staged with
  | None -> false
  | Some via ->
    Diagnostics.error ctx.diags ~code:"E368" ~loc
      ~message:(Printf.sprintf
        "intervention '%s' %s '%s', whose dwell time is set by `via \
         hyper_erlang(...)` on '%s'"
        name what comp via)
      ~hint:(Printf.sprintf
        "a `hyper_erlang` compartment is held in separate chains of stages, \
         one per branch, and moving individuals into or out of it as a whole \
         is not supported. Use `via erlang(...)` on '%s', whose stages a \
         `transfer` or `add` handles, or name one branch stage by its \
         compartment name"
        comp)
      ();
    true

(** [stage(name[items], location)] as a model writes it, for a hint. *)
let stage_reference_text (name : string) (items : string list) (location : int)
    : string =
  match items with
  | [] -> Printf.sprintf "stage(%s, %d)" name location
  | _  -> Printf.sprintf "stage(%s[%s], %d)" name (String.concat ", " items) location

(** The stage index to append to a residence reference written with [items],
    named when the reference names its dimensions. *)
let stage_index_item (r : residence) (items : index_item list) (level : string)
    : index_item =
  let e = EIdent (level, dummy_loc) in
  if List.exists (function INamed _ -> true | IPosn _ | IStage _ -> false) items
  then INamed (r.res_stage_dim, e) else IPosn e

(** The binders a transition was declared with: its binders without the stage
    binder the [via] lowering appended to a transition it expanded per
    stage. *)
let declared_binders ctx (t : transition_decl) : index_binding list =
  match stage_expansion ctx t.trname with
  | None -> t.trindices
  | Some r ->
    List.filter (function
      | IBind (_, d) -> d <> r.res_stage_dim
      | IConsec _ | IComp _ | IStages _ -> true) t.trindices

(** Declared dimensions of a transition, by name: the dimensions a reference
    to it is indexed by, which leaves out a stage dimension the [via]
    lowering appended. Returns [] for an unknown name; the reference is
    diagnosed elsewhere. *)
let transition_dims ctx tname : string list =
  match List.find_opt (fun (t : transition_decl) -> t.trname = tname)
          ctx.orig_transitions with
  | Some t -> dims_of_index_bindings (declared_binders ctx t)
  | None   -> []

(** The expanded transitions a flow reference reads. [concrete] is the member
    of the family [tname] that the reference names by its declared indices
    ([death_E_pre] for [death_E[pre]]). A transition the [via] lowering
    expanded per stage has one copy of that member per stage, and the
    reference reads them all: the stage is where an individual is in its
    dwell, not a population stratum, so summing it pools nothing the modeller
    declared. *)
let flow_members ctx ~(tname : string) (concrete : string) : string list =
  match stage_expansion ctx tname with
  | Some r -> List.map (fun level -> concrete ^ "_" ^ level) r.res_stage_levels
  | None ->
    (* A family over the compartment set has stage copies for its staged
       members only ([binder_stage_copies]), so whether [concrete] is one is
       read from the names the family expanded to. *)
    let emitted =
      Option.value ~default:[] (List.assoc_opt tname ctx.emitted_transitions) in
    if List.mem concrete emitted then [ concrete ]
    else
      let copies_over (r : residence) =
        let names = List.map (fun level -> concrete ^ "_" ^ level) r.res_stage_levels in
        if List.for_all (fun n -> List.mem n emitted) names then Some names else None
      in
      match List.find_map copies_over ctx.residences with
      | Some names -> names
      | None -> [ concrete ]

(** Declared dimensions of an observation stream, by name. Returns [] for an
    unknown name. *)
let obs_dims ctx oname : string list =
  match List.find_opt (fun (o : obs_decl) -> o.oname = oname) ctx.obs_decls with
  | Some o -> dims_of_index_bindings o.oindices
  | None   -> []

(** The dimension label a named index carries, if it is one. *)
let index_item_dim = function
  | INamed (d, _) -> Some d
  | IPosn _ | IStage _ -> None

(** Order a reference's index items by the declared dimension vector of the
    thing being indexed, rather than by source order. The rules are those of
    named indexing in `docs/camdl-language-spec.md` §5.

    [index_item_to_str] above discards the label on [INamed], so without this
    reordering [S\[patch = north, age = child\]] would lower to the same
    string list as [S\[north, child\]], the wrong cell on a compartment
    declared over [\[age; patch\]]. That is usually caught downstream (the
    mangled name is not a declared compartment and E100 fires), but not when
    two dimensions share a level name, which is ordinary epidemiological
    vocabulary ([low, high], [pos, neg], [urban, rural]): then the reversed
    selector names a real cell that is not the one written, and the model
    compiles while reading the wrong compartment.

    [dims] is the declared dimension vector. Returns the items reordered to
    match it, so callers can apply [List.map (index_item_to_str env)] to the
    result.

    Diagnostics:
    - E332 — a named index whose label is not a dimension of this object
      ([S\[nosuchdim = m, age = child\]]).
    - E333 — the same dimension named twice.
    - E326 — positional and named indices mixed in one reference.

    The mix is refused because no reading of it is evident: in
    [S\[female, age = child\]] on [\[age; sex\]], [female] could mean
    position 0 (age, an error) or the first dimension left unnamed (sex,
    valid), and either rule would be one more convention a modeller has to
    hold in mind.

    A reference with no named items is returned untouched, so positional
    references are unaffected by this function. *)
let resolve_index_order ctx ~loc ~what ~dims (items : index_item list) =
  if List.for_all (fun it -> index_item_dim it = None) items then items
  else begin
    let named, positional = List.partition (fun it -> index_item_dim it <> None) items in
    (* E326: one style per reference. Checked first — with a mix present, any
       placement this function chose would be a guess at what was meant. *)
    let bad = ref false in
    if positional <> [] then begin
      bad := true;
      Diagnostics.error ctx.diags ~code:"E326" ~loc
        ~message:(Printf.sprintf
          "%s mixes positional and named indices in one reference" what)
        ~hint:(Printf.sprintf
          "use one style: either all positional, in declared order (%s), or \
           name every dimension (%s)"
          (String.concat ", " dims)
          (String.concat ", " (List.map (fun d -> d ^ " = …") dims)))
        ()
    end;
    (* E332 / E333: validate the labels before using them to place anything. *)
    let seen = Hashtbl.create 8 in
    List.iter (fun it ->
      match index_item_dim it with
      | None -> ()
      | Some d ->
        if not (List.mem d dims) then begin
          bad := true;
          Diagnostics.error ctx.diags ~code:"E332" ~loc
            ~message:(Printf.sprintf
              "'%s' is not a dimension of %s" d what)
            ~hint:(if dims = [] then Printf.sprintf "%s is not stratified" what
                   else Printf.sprintf "its dimensions are: %s"
                          (String.concat ", " dims))
            ()
        end
        else if Hashtbl.mem seen d then begin
          bad := true;
          Diagnostics.error ctx.diags ~code:"E333" ~loc
            ~message:(Printf.sprintf
              "dimension '%s' is indexed twice in the same reference" d)
            ~hint:"each dimension takes exactly one index"
            ()
        end
        else Hashtbl.replace seen d ()) named;
    (* On any diagnostic above, hand back the items unchanged. The reference is
       already rejected and the compile will abort at the end of this phase; the
       only thing reordering could add is a second, misleading error. Deduping
       `S[sex = a, sex = b]` down to one item, for instance, would produce a
       one-index name (`S_a`) and an E100 about a compartment the user never
       wrote, the confusing synthetic name the partial-index guard exists to
       prevent. *)
    if !bad then items
    else
      List.filter_map (fun d ->
        List.find_opt (fun it -> index_item_dim it = Some d) named) dims
  end

(** Flatten a nested EList into a depth-first left-to-right list of leaf exprs. *)
let rec flatten_ast_list = function
  | EList es -> List.concat_map flatten_ast_list es
  | other    -> [other]

(** Compute the row-major flat index for a shaped let lookup.
    shape is the list of dimension names; items are the index arguments;
    env maps loop variable names to concrete level strings. *)
let shape_index ctx ~loc shape items env =
  let n = List.length shape in
  (* The arity check comes before the [List.nth items i] below: an
     under-applied shaped let would otherwise raise [Failure "nth"], which
     reaches the user as a bare exception message instead of a diagnostic. *)
  if List.length items <> n then begin
    Diagnostics.error ctx.diags
      ~code:"E273"
      ~loc:Diagnostics.no_loc
      ~message:(Printf.sprintf
        "shaped let index has %d argument%s but the binding expects %d"
        (List.length items)
        (if List.length items = 1 then "" else "s")
        n)
      ~hint:(Printf.sprintf "shape dims: [%s]" (String.concat ", " shape))
      ();
    (* Fall through with 0s so downstream diagnostic-collection
       continues; the compile aborts at the end of this phase. *)
    0
  end else
  let items = resolve_index_order ctx ~loc ~what:"shaped let" ~dims:shape items in
  let pairs = List.mapi (fun i dim ->
    let item     = List.nth items i in
    let val_name = index_item_to_str env item in
    let idx      = int_of_float (dim_value_index ctx ~loc dim val_name) in
    (* Stride only. An undeclared or level-less [dim] gives 0, which makes the
       offset meaningless, but [dim_value_index] on the same expression has
       already emitted E263 naming it, and the compile aborts at phase end. *)
    let size     = List.length (dim_levels_or_empty ctx dim) in
    (idx, size)
  ) shape in
  (* Row-major: stride for dim i = product of sizes of dims i+1 ... n-1 *)
  let strides = Array.make n 1 in
  for i = n - 2 downto 0 do
    strides.(i) <- strides.(i + 1) * snd (List.nth pairs (i + 1))
  done;
  List.fold_left (fun acc (i, (idx, _)) -> acc + idx * strides.(i))
    0 (List.mapi (fun i p -> (i, p)) pairs)

(* ── Compile-time integer evaluator (for add_calendar_* and date_range) ───── *)

(** Try to const-evaluate an expression as an integer. Accepts plain
    `EConst` (if integer-valued and below 1e15 in magnitude),
    `EUnOp(Neg, ...)`, and [+], [-], [*] of integers. Returns [None] if
    non-constant or non-integer. Used where the language requires a
    compile-time integer: `n` in `add_calendar_months(d, n)` and
    `count`/`calendar_months`/`calendar_years` in `date_range`. *)
let rec try_eval_const_int (e : expr) : int option =
  match e with
  | EConst f when Float.is_integer f && Float.abs f < 1e15 ->
    Some (int_of_float f)
  | EUnOp (Total, a) -> try_eval_const_int a
  | EUnOp (Neg, a) ->
    (match try_eval_const_int a with
     | Some i -> Some (-i)
     | None -> None)
  | EBinOp (op, l, r) ->
    (match try_eval_const_int l, try_eval_const_int r with
     | Some a, Some b ->
       (match op with
        | Add -> Some (a + b)
        | Sub -> Some (a - b)
        | Mul -> Some (a * b)
        | _ -> None)
     | _ -> None)
  | _ -> None

(** Try to const-evaluate an expression as an Instant — a compile-time
    (y, m, d) calendar triple. Admissible forms:

    - `date("YYYY-MM-DD")` literal,
    - `origin` identifier (resolves via [ctx.origin]; only in
      anchored mode),
    - `add_calendar_months(d, n)` or `add_calendar_years(d, n)`
      nested call (recurses on `d`).

    Returns [Ok (y,m,d)] on success, [Error msg] on a shape error,
    or [Error "_unanchored"] as a sentinel when an `origin`
    reference is hit in unanchored mode (caller turns this into the
    proper E327). *)
let rec try_eval_const_instant_ymd ctx (e : expr) : (int * int * int, string) result =
  match e with
  | EFuncCall ("date", [("", EIdent (s, _))]) ->
    parse_iso_date s
  | EIdent ("origin", _) ->
    (match ctx.origin with
     | Some s -> parse_iso_date s
     | None -> Error "_unanchored")
  | EFuncCall ("add_calendar_months", args) ->
    (match args with
     | [("", d); ("", n)] ->
       (match try_eval_const_instant_ymd ctx d, try_eval_const_int n with
        | Ok ymd, Some k -> Ok (add_calendar_months_ymd ymd k)
        | Error e, _ -> Error e
        | Ok _, None ->
          Error "add_calendar_months: second argument must be a compile-time integer")
     | _ -> Error "add_calendar_months: expected (Instant, Int) positional arguments")
  | EFuncCall ("add_calendar_years", args) ->
    (match args with
     | [("", d); ("", n)] ->
       (match try_eval_const_instant_ymd ctx d, try_eval_const_int n with
        | Ok ymd, Some k -> Ok (add_calendar_years_ymd ymd k)
        | Error e, _ -> Error e
        | Ok _, None ->
          Error "add_calendar_years: second argument must be a compile-time integer")
     | _ -> Error "add_calendar_years: expected (Instant, Int) positional arguments")
  | _ ->
    Error "expected a compile-time-constant date: a `date(\"...\")` literal, \
           `origin`, or a nested `add_calendar_months` / `add_calendar_years` call"

(** Detect the literal nested round-trip pattern
    `add_calendar_months(add_calendar_months(d, n), -n)` (and same
    for `add_calendar_years`). A single-shape syntactic match: a round trip
    through a `let` does not trigger it.

    Returns [true] iff [inner] is a call to [primitive_name] whose
    compile-time integer step is the nonzero negation of [outer_n]. *)
let detect_round_trip ~primitive_name ~outer_n ~inner =
  match inner with
  | EFuncCall (fn, [("", _); ("", inner_n_expr)]) when fn = primitive_name ->
    (match try_eval_const_int inner_n_expr with
     | Some inner_n -> inner_n = - outer_n && inner_n <> 0
     | None -> false)
  | _ -> false

(** Expand a `date_range(...)` AST call to a list of `EConst` exprs
    in the model's time units (time from origin).

    Forms accepted (exactly one cadence kwarg):
    - `date_range(start, end, every = D)` — affine
    - `date_range(start, count = N, every = D)` — affine count
    - `date_range(start, end, calendar_months = N)` — calendar
    - `date_range(start, count = N, calendar_months = N)` — calendar count
    - same with `calendar_years` instead of `calendar_months`.

    `inclusive_end : Bool = true` applies to the start–end forms. With
    `true`, an `end` on the cadence is the last entry and an `end` off
    it raises W328; with `false`, the range stops at the last boundary
    strictly before `end` (so `end = start` gives no entries).

    Errors and warnings are emitted on [ctx.diags] and the partial
    list is returned (compilation continues to collect more diags).
    Returns a list of `EConst` AST exprs that the caller can splice
    in-place where a list of constant time expressions is expected. *)
let expand_date_range_to_consts ctx (args : (string * expr) list) : expr list =
  let origin_set = ctx.origin <> None in
  let get_kw k = List.assoc_opt k args in
  let positional = List.filter_map
    (fun (k, e) -> if k = "" then Some e else None) args in
  let err code msg ?hint () =
    Diagnostics.error ctx.diags ~code ~loc:Diagnostics.no_loc
      ~message:msg ?hint ()
  in
  let warn code msg ?hint () =
    Diagnostics.warning ctx.diags ~code ~loc:Diagnostics.no_loc
      ~message:msg ?hint ()
  in
  (* Resolve `start` from the first positional arg. *)
  let start_expr = match positional with
    | s :: _ -> Some s
    | [] ->
      err "E328"
        "date_range: missing `start` (first positional argument)"
        ~hint:"example: date_range(date(\"2020-01-01\"), \
               date(\"2020-12-31\"), every = 7 'days)" ();
      None
  in
  (* `end` is the optional second positional. If absent, `count =`
     must be supplied. *)
  let end_expr = match positional with
    | _ :: e :: _ -> Some e
    | _ -> None
  in
  let count_kw = get_kw "count" in
  (* Cadence: exactly one of `every`, `calendar_months`,
     `calendar_years` must be present. *)
  let every_kw   = get_kw "every"           in
  let cmonths_kw = get_kw "calendar_months" in
  let cyears_kw  = get_kw "calendar_years"  in
  let cadence_present =
    List.filter Option.is_some [every_kw; cmonths_kw; cyears_kw]
    |> List.length
  in
  if cadence_present = 0 then begin
    err "E328"
      "date_range: missing cadence kwarg — supply exactly one of \
       `every = D`, `calendar_months = N`, or `calendar_years = N`"
      ~hint:"example: date_range(date(\"2020-01-01\"), \
             date(\"2020-12-31\"), every = 7 'days)" ();
    []
  end
  else if cadence_present > 1 then begin
    err "E328"
      "date_range: only one cadence kwarg allowed — `every`, \
       `calendar_months`, and `calendar_years` are mutually exclusive"
      () ;
    []
  end
  else
  (* end/count: exactly one. *)
  let _ =
    match end_expr, count_kw with
    | Some _, Some _ ->
      err "E328"
        "date_range: `end` (second positional) and `count = ...` are \
         mutually exclusive" ();
    | None, None ->
      err "E328"
        "date_range: needs either an `end` positional argument or a \
         `count = N` kwarg"
        ~hint:"example: date_range(date(\"2020-01-01\"), \
               count = 24, every = 7 'days)" ();
    | _ -> ()
  in
  let inclusive_end =
    match get_kw "inclusive_end" with
    | None -> true
    | Some (EIdent ("true", _))  | Some (EFuncCall ("true", []))  -> true
    | Some (EIdent ("false", _)) | Some (EFuncCall ("false", [])) -> false
    | Some _ ->
      err "E328"
        "date_range: `inclusive_end = ...` must be `true` or `false`" ();
      true
  in
  let validate_kwargs () =
    let known = ["count"; "every"; "calendar_months"; "calendar_years";
                 "inclusive_end"] in
    List.iter (fun (k, _) ->
      if k <> "" && not (List.mem k known) then
        err "E328"
          (Printf.sprintf "date_range: unknown keyword argument `%s`" k)
          ~hint:(Printf.sprintf "valid kwargs: %s" (String.concat ", " known))
          ()
    ) args
  in
  validate_kwargs ();
  (* Resolve start to (y, m, d). *)
  let start_ymd = match start_expr with
    | None -> None
    | Some e ->
      (match try_eval_const_instant_ymd ctx e with
       | Ok _ when not origin_set && Option.is_some every_kw ->
         (* A `date(...)` or `add_calendar_*` start resolves to
            a calendar triple without consulting `origin`, and the
            `every` cadence has no anchoring check of its own (the
            calendar cadences raise E327 below), so an unanchored model
            must be rejected here; otherwise every entry converts to
            0.0. Codes match the same start written bare: E327 for
            `add_calendar_*`, E220 for `date`. *)
         (match e with
          | EFuncCall (("add_calendar_months" | "add_calendar_years")
                       as fname, _) ->
            err "E327"
              (Printf.sprintf
                "`date_range` with `start = %s(...)` requires an \
                 anchored model (calendar stepping is only meaningful \
                 with a calendar origin)" fname)
              ~hint:"add `origin = date(\"YYYY-MM-DD\")` at the top of \
                     the file" ()
          | _ ->
            err "E220"
              "date_range: a `date(...)` start requires a top-level \
               origin declaration, e.g. origin = date(\"2020-01-01\")"
              ~hint:"add `origin = date(\"YYYY-MM-DD\")` at the top of \
                     the file, or list bare numeric times instead" ());
         None
       | Ok ymd -> Some ymd
       | Error "_unanchored" ->
         err "E327"
           "`date_range` with `start = origin` requires an anchored \
            model"
           ~hint:"add `origin = date(\"YYYY-MM-DD\")` at the top of \
                  the file" ();
         None
       | Error msg ->
         err "E328" (Printf.sprintf "date_range: %s" msg)
           ~hint:"`start` must be a `date(\"...\")` literal, `origin`, \
                  or an `add_calendar_*` call" ();
         None)
  in
  (* Resolve optional end to (y, m, d). *)
  let end_ymd = match end_expr with
    | None -> None
    | Some e ->
      (match try_eval_const_instant_ymd ctx e with
       | Ok ymd -> Some ymd
       | Error "_unanchored" -> None
       | Error msg ->
         err "E328" (Printf.sprintf "date_range: %s" msg) ();
         None)
  in
  (* Resolve count if present, must be positive. *)
  let count_int = match count_kw with
    | None -> None
    | Some e ->
      (match try_eval_const_int e with
       | Some n when n >= 1 -> Some n
       | Some n ->
         err "E329"
           (Printf.sprintf
             "date_range: `count = %d` must be ≥ 1" n) ();
         None
       | None ->
         err "E328"
           "date_range: `count` must be a compile-time integer" ();
         None)
  in
  (* Convert a (y,m,d) to its time from origin, in model time units. *)
  let ymd_to_float ymd =
    match ctx.origin with
    | Some origin_str ->
      let iso = format_iso_date ymd in
      (try parse_date_to_float origin_str iso ctx.time_unit
       with Failure msg ->
         (* A failure here means the `origin` string is malformed (the
            generated `iso` always parses). It is reported as E223 rather
            than absorbed into a silent 0.0 offset. *)
         Diagnostics.error ctx.diags ~code:"E223" ~loc:Diagnostics.no_loc
           ~message:msg ();
         0.0)
    | None ->
      (* Unanchored: dates are not meaningful relative to origin.
         We already errored upstream; return 0 defensively. *)
      0.0
  in
  let cmp_ymd (y1, m1, d1) (y2, m2, d2) =
    compare (y1, m1, d1) (y2, m2, d2)
  in
  let leq_ymd a b = cmp_ymd a b <= 0 in
  let _ = leq_ymd in
  (* An `end` before `start` is refused here, once, for every
     cadence, so the start–end generator below only sees `start ≤ end`
     and its entry 0, `start`, is always kept. `end = start` is not
     reversed. *)
  let reversed = match start_ymd, end_ymd with
    | Some s, Some e -> cmp_ymd e s < 0
    | _ -> false
  in
  match start_ymd with
  | None -> []
  | Some s_ymd when reversed ->
    err "E329"
      (Printf.sprintf
         "date_range: `end = %s` is before `start = %s`"
         (format_iso_date (Option.get end_ymd)) (format_iso_date s_ymd))
      ~hint:"swap the two dates, or use `count = N` to step forward \
             from `start`" ();
    []
  | Some s_ymd ->
    (* Each cadence is one `offset i`: entry i computed from the start,
       never from the previous entry, whose day may have been clamped
       to a shorter month's end (Jan 31 → Feb 29 → Mar 31, not
       Mar 29). `None` after an error. The count form, the start–end
       form and W328 are generated once, below, on top of it. *)
    let offset =
      if Option.is_some every_kw then begin
        (* Affine cadence. `every` is a duration expr in 'days or
           'weeks. Its value is needed in days, because calendar
           arithmetic works in day numbers, not in model time units. *)
        let every_e = Option.get every_kw in
        let days_per_unit = function
          | Days | PerDay -> Some 1.0
          | Weeks | PerWeek -> Some 7.0
          | _ -> None
        in
        let every_days = match every_e with
          | EUnit (f, u) -> (match days_per_unit u with
              | Some k -> Some (f *. k)
              | None ->
                err "E328"
                  (Printf.sprintf
                    "date_range: `every` must be in `'days` or `'weeks` \
                     (got `'%s`)" (unit_lit_to_string u))
                  ~hint:"calendar cadences use `calendar_months = N` or \
                         `calendar_years = N` instead"
                  ();
                None)
          | _ ->
            err "E328"
              "date_range: `every` must be a duration literal with \
               `'days` or `'weeks` (e.g. `every = 7 'days`)" ();
            None
        in
        match every_days with
        | None -> None
        | Some d when d <= 0.0 ->
          err "E329"
            (Printf.sprintf
              "date_range: `every` must be positive (got %g)" d) ();
          None
        | Some step_days_f ->
          (* Step in proleptic-Gregorian day numbers: entry i is
             `start + i·D` days. step_days_f is rounded to a whole
             number of days, with no diagnostic for a fractional step. *)
          let step_days = int_of_float (Float.round step_days_f) in
          if step_days <= 0 then begin
            err "E329"
              "date_range: `every` rounds to zero days — must be ≥ 1 day" ();
            None
          end else
            let (sy, sm, sd) = s_ymd in
            let start_dn = days_of_date sy sm sd in
            Some (fun i -> ymd_of_days (start_dn + i * step_days))
      end
      else begin
        (* Calendar cadence: months or years. *)
        if not origin_set then begin
          let kw = if Option.is_some cmonths_kw
            then "calendar_months" else "calendar_years" in
          err "E327"
            (Printf.sprintf
              "date_range with `%s` cadence requires an anchored model" kw)
            ~hint:"add `origin = date(\"YYYY-MM-DD\")` at the top of \
                   the file, or use `every = N 'days` for an affine \
                   cadence"
            ();
          None
        end else
          let n_step, step_fn =
            if Option.is_some cmonths_kw then
              (Option.get cmonths_kw, add_calendar_months_ymd)
            else
              (Option.get cyears_kw, add_calendar_years_ymd)
          in
          let k_step = match try_eval_const_int n_step with
            | Some n -> n
            | None ->
              err "E328"
                "date_range: calendar cadence must be a \
                 compile-time integer" ();
              0
          in
          if k_step <= 0 then begin
            err "E329"
              (Printf.sprintf
                "date_range: calendar cadence must be positive (got %d)"
                k_step) ();
            None
          end else
            Some (fun i -> step_fn s_ymd (i * k_step))
      end
    in
    let entries_ymd =
      match offset with
      | None -> []
      | Some offset ->
        (match end_ymd, count_int with
         | _, Some n ->
           (* Count form: produces count + 1 entries. *)
           List.init (n + 1) offset
         | Some e_ymd, None ->
           (* Start–end form. `offset 0` is `start`, which is ≤ end (a
              reversed pair is refused above), and entries strictly
              increase in i (a step is ≥ 1 day or ≥ 1 calendar month,
              and a clamp never moves a date past its month), so the
              first entry past end ends the range. *)
           let rec upto i acc =
             let x = offset i in
             if cmp_ymd x e_ymd <= 0 then upto (i + 1) (x :: acc) else acc
           in
           (match upto 0 [] with
            | [] -> []  (* start > end: refused as E329 above *)
            | last :: _ as rev_entries ->
               let aligned = cmp_ymd last e_ymd = 0 in
               (* Every entry is ≤ end. With `inclusive_end = true` an end
                  on a boundary is kept and an end off one raises W328; with
                  `false` the range stops strictly before end, so an
                  on-boundary end — the head of the reversed list — is
                  dropped. *)
               if (not aligned) && inclusive_end then
                 warn "W328"
                   (Printf.sprintf
                     "date_range: `end = %s` does not land on a cadence \
                      boundary from `start = %s`; last produced entry \
                      is %s"
                     (format_iso_date e_ymd)
                     (format_iso_date s_ymd)
                     (format_iso_date last))
                   ~hint:"list `end` explicitly or set \
                          `inclusive_end = false` to make the \
                          truncation explicit"
                   ();
               if aligned && not inclusive_end then
                 List.rev (List.tl rev_entries)
               else
                 List.rev rev_entries)
         | None, None -> [s_ymd])
    in
    List.map (fun ymd -> EConst (ymd_to_float ymd)) entries_ymd

(** Splice any `date_range(...)` calls in a list of AST exprs
    in-place, producing a flat list with all date_ranges materialized
    to their `EConst` entries. Used at list-consuming sites
    (`at = [...]`, `on = [...]`, table inline values). *)
let splice_date_ranges ctx (es : expr list) : expr list =
  List.concat_map (fun e ->
    match e with
    | EFuncCall ("date_range", args) -> expand_date_range_to_consts ctx args
    | _ -> [e]
  ) es

(* ── Shared-binding extraction ───────────────────────────────────────────── *)

(* A typed `let` with a constant body is a model constant: it compiles to an
   entry of the IR's `constants` section and every use reads it through
   [Ir.ConstRef]. It is not a parameter. This is the only predicate for that
   lowering: [resolve_expr], hoist eligibility, [expand_constants] and the doc
   index all ask it, so they agree on which lets are constants (a constant the
   doc index missed would lose its prose). Returns the declared kind. *)
let let_constant_kind (lb : let_binding) : param_type option =
  match lb.lkind with
  | Some pk when is_const_expr lb.lbody -> Some pk
  | _ -> None

let let_is_typed_const (lb : let_binding) : bool = let_constant_kind lb <> None

(* Record an expanded body of a typed, non-constant `let` for the dimension
   checker; returns the body unchanged. A kind that fixes no dimension
   (`positive`, `real`) without a `dim` clause asserts nothing. *)
let note_typed_let ctx (lb : let_binding) (e : Ir.expr) : Ir.expr =
  (match lb.lkind with
   | Some pk when not (let_is_typed_const lb) ->
     let declared = match lb.ldim with Some d -> Some d | None -> Param_annot.kind_dim pk in
     (match declared with
      | Some d when not (Hashtbl.mem ctx.typed_let_seen (lb.lname, e)) ->
        Hashtbl.replace ctx.typed_let_seen (lb.lname, e) ();
        ctx.typed_let_uses <- (lb.lname, d, e) :: ctx.typed_let_uses
      | Some _ | None -> ())
   | Some _ | None -> ());
  e

(* The `dim` clause of each typed constant that has one. The IR's constant
   carries only its kind, so the clause reaches the dimension checker here. *)
let constant_dims ctx : (string * (int * int)) list =
  List.filter_map (fun (lb : let_binding) ->
    match let_constant_kind lb, lb.ldim with
    | Some _, Some d -> Some (lb.lname, d)
    | _ -> None) ctx.let_bindings

(* Does a `let` body transitively reach a parameter? A parameter disqualifies it
   from hoisting: the body would have d/dp ≠ 0, but the runtime differentiates a
   `BindingRef` to 0, so hoisting it would give a silent zero gradient.
   Compartments, time and constants are param-free, so d/dp ≡ 0. A table or a
   forcing is param-free only when its own definition is: an inline table cell
   is an arbitrary expression (`rel_inf : age = [1.0, sigma]`) and a forcing
   coefficient may be a parameter (an estimated seasonal amplitude), so a name
   of either kind is followed into its definition the way a `let` is.

   A reference to another `let` is disqualifying only if that let transitively
   reaches a parameter, so the check recurses into its body rather than
   rejecting on sight. Param-freeness is exactly the contract (`validate.ml`'s
   ParamInBinding), and it is closed under let-reference; a blanket "references
   a let ⇒ reject" is strictly coarser than the property it guards. Such a rule
   would reject the textbook mean-field denominator, `let N[h in hh] = S[h] +
   ...` with `let N_glob = sum(h in hh, N[h])`, because N_glob names N; N_glob
   would then inline its O(H) sum into all H force-of-infection rates (and
   their gradients), an IR of size O(H²) in the number of coupled strata.

   A typed `let` with a constant body (`let omega : rate = 0.01`) is a model
   constant ([let_constant_kind]): it lowers to [Ir.ConstRef "omega"], which is
   not a parameter, so a let naming it stays param-free: `let w = 2 * omega`
   has d/dp ≡ 0 and may be hoisted.

   [visited] guards the recursion against a self-referential let. A revisit is
   either in progress (a cycle: the least fixpoint is "no param found here";
   such a let cannot survive inlining anyway) or already proven param-free,
   since a param-bearing body short-circuits to true on first visit. *)
let body_refs_param_or_let ctx (e : expr) : bool =
  let visited = Hashtbl.create 8 in
  let rec go (e : expr) : bool =
    let bad n =
      is_indexed_param ctx n
      || Hashtbl.mem ctx.scalar_param_tbl n
      || (match Hashtbl.find_opt ctx.let_tbl n with
          | None    -> false
          | Some lb when let_is_typed_const lb -> false  (* a constant, not a parameter *)
          | Some lb ->
            if Hashtbl.mem visited n then false
            else begin Hashtbl.replace visited n (); go lb.lbody end)
      || (match Hashtbl.find_opt ctx.derived_tbl n with
          | None -> false
          | Some dc ->
            if Hashtbl.mem visited n then false
            else begin Hashtbl.replace visited n (); go dc.dcexpr end)
      || (match find_table_decl ctx n with
          | None -> false
          | Some td ->
            let key = "table:" ^ n in
            if Hashtbl.mem visited key then false
            else begin Hashtbl.replace visited key (); go td.tvalue end)
      || (match List.find_opt (fun (fd : func_decl) -> fd.fname = n) ctx.func_decls with
          | None -> false
          | Some fd ->
            let key = "forcing:" ^ n in
            if Hashtbl.mem visited key then false
            else begin
              Hashtbl.replace visited key ();
              List.exists (fun (_, a) ->
                match farg_expr_opt a with Some e -> go e | None -> false) fd.fargs
            end)
    in
    match e with
    | EConst _ | EUnit _ -> false
    | EIdent (n, _)      -> bad n
    | EIndex (n, items, _)  ->
      bad n
      || List.exists (function IPosn e | INamed (_, e) | IStage e -> go e) items
    | EBinOp (_, l, r) -> go l || go r
    | EUnOp (_, e)     -> go e
    | (ESum (_, _, _, b, _) | ESumStages (_, _, b, _)) -> go b
    | ECond (p, t, f)  -> go p || go t || go f
    | EFuncCall (f, args) -> bad f || List.exists (fun (_, e) -> go e) args
    | EList es            -> List.exists go es
    | ERange (lo, hi)     -> go lo || go hi
    | EObsAccess _        -> false
    | ERunMember _        -> false
  in
  go e

(* The names in index position in a let's body that are bound neither by the
   let's own declared indices nor by an enclosing `sum`, in order, with
   repeats. A literal dimension level in index position is such a name too:
   the walk does not tell a level from a variable.

   [free_index_var_clean]: every index-position name is bound, so the resolved
   body does not depend on the enclosing transition's indices (the
   `inner_env @ env` join) and is a context-independent shared value. Literal
   levels are conservatively rejected; none of the extractable per-coordinate
   aggregates use them. *)
let unbound_index_idents (lb : let_binding) : string list =
  let declared = List.concat_map (function
    | IBind (v, _)       -> [v]
    | IConsec (v, vn, _) -> [v; vn]
    | IComp v | IStages (v, _)            -> [v]) lb.lindices in
  let rec go bound (e : expr) = match e with
    | EConst _ | EUnit _ | EIdent _ -> []
    | EIndex (_, items, _) ->
      List.concat_map (function
        | IPosn (EIdent (v, _)) | INamed (_, EIdent (v, _)) ->
          if List.mem v bound then [] else [v]
        | IPosn e | INamed (_, e) | IStage e -> go bound e) items
    | EBinOp (_, l, r) -> go bound l @ go bound r
    | EUnOp (_, e)     -> go bound e
    | (ESum (v, _, _, b, _) | ESumStages (v, _, b, _)) -> go (v :: bound) b
    | ECond (p, t, f)  -> go bound p @ go bound t @ go bound f
    | EFuncCall (_, args) -> List.concat_map (fun (_, e) -> go bound e) args
    | EList es            -> List.concat_map (go bound) es
    | ERange (lo, hi)     -> go bound lo @ go bound hi
    | EObsAccess _        -> []
    | ERunMember _        -> []
  in
  go declared lb.lbody

let free_index_var_clean (lb : let_binding) : bool =
  unbound_index_idents lb = []

(* Memoized hoist-eligibility for a `let` (by name). Eligible ⇒ extract once
   into `model.bindings`; ineligible ⇒ inline at every use. *)
let let_is_hoistable ctx (lb : let_binding) : bool =
  match Hashtbl.find_opt ctx.hoist_memo lb.lname with
  | Some b -> b
  | None ->
    let eligible =
      lb.lshape = None
      && not (let_is_typed_const lb)   (* typed const → ConstRef *)
      && not (body_refs_param_or_let ctx lb.lbody)
      && free_index_var_clean lb
    in
    Hashtbl.replace ctx.hoist_memo lb.lname eligible;
    eligible

(* Memoized hoist-eligibility for a derived compartment (spec §25.1).
   Parameter-free formulas are hoisted once into `model.bindings` (so `dc_expr`
   is `BindingRef name` and Autodiff differentiates through state via WrtPop);
   parameter-reading formulas are inlined at every use so Autodiff differentiates
   through parameters directly and `validate.ml` preserves `ParamInBinding`. *)
let derived_is_hoistable ctx (dc : derived_compartment_decl) : bool =
  match Hashtbl.find_opt ctx.derived_hoist_memo dc.dcname with
  | Some b -> b
  | None ->
    let eligible = not (body_refs_param_or_let ctx dc.dcexpr) in
    Hashtbl.replace ctx.derived_hoist_memo dc.dcname eligible;
    eligible

(* Register a hoisted binding under its concrete (index-mangled) name, once,
   and return the `BindingRef` to substitute at the use site. The body thunk
   is resolved on first registration only; because it resolves nested
   let-uses first (registering their bindings before this one is prepended),
   `hoisted_rev` is reverse-topological and `collect_hoisted_bindings`
   reverses it so each binding's dependencies precede it. *)
let register_hoisted_binding ctx (concrete : string) (resolve_body : unit -> Ir.expr) : Ir.expr =
  if not (Hashtbl.mem ctx.hoisted_tbl concrete) then begin
    Hashtbl.replace ctx.hoisted_tbl concrete ();
    let body = resolve_body () in
    ctx.hoisted_rev <- (concrete, body) :: ctx.hoisted_rev
  end;
  Ir.BindingRef concrete

let collect_hoisted_bindings ctx : Ir.binding list =
  List.rev_map (fun (name, body) -> { Ir.bname = name; Ir.bexpr = body }) ctx.hoisted_rev

(* ── Guard evaluation ─────────────────────────────────────────────────────── *)
(* Defined before [resolve_expr] because the restricted-sum `where` filter calls
   [eval_guard] during expression resolution. *)

let apply_relop op (a : float) (b : float) : bool =
  match op with
  | RLt -> a < b  | RLe -> a <= b
  | RGt -> a > b  | RGe -> a >= b
  | REq -> a = b  | RNe -> a <> b

(* Row-major flat offset of a table cell: per-dimension positions (0-based) and
   the dimension sizes, folded Horner-style (dimension 0 varies slowest). Shared
   by the where-predicate cell reader and the table-backed forcing slice so the
   stride math lives in one place. *)
let row_major_offset positions sizes =
  List.fold_left2 (fun acc pos sz -> (acc * sz) + pos) 0 positions sizes

(* Resolve the constant value of a table cell referenced by a `where`
   predicate: table name + index variables (resolved to dimension levels via
   [env], row-major flattened offset). Reads the pre-built [ctx.table_index].
   Emits E284 (predicate not compile-time decidable) and returns None on any
   failure — unknown/non-constant table, bad arity, unknown level, out of bounds, or a
   non-constant (parameterized) cell. *)
let eval_tab_cell ctx env tname idxs : float option =
  let err msg =
    Diagnostics.error ctx.diags ~code:"E284" ~loc:Diagnostics.no_loc ~message:msg ();
    None
  in
  match Hashtbl.find_opt ctx.table_index tname with
  | None ->
    if is_list_table ctx tname then begin
      Diagnostics.error ctx.diags ~code:"E385" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "table '%s' is a list (`%s[]`) and cannot be indexed inside a `where` guard"
          tname (match find_table_decl ctx tname with Some td -> table_kind_label td.tkind | None -> "value"))
        ~hint:"hand a list whole to a schedule (`at ...`); a `where` guard reads compile-time scalar tables only" ();
      None
    end else
    err (Printf.sprintf
      "the where-predicate references '%s', which is not a compile-time-constant \
       table; a `where` predicate must be decidable before simulation (it may \
       reference index variables and constant tables only)." tname)
  | Some (cells, dims) ->
    if List.length idxs <> List.length dims then
      err (Printf.sprintf
        "the where-predicate indexes table '%s' with %d indices, but it has %d \
         dimensions." tname (List.length idxs) (List.length dims))
    else begin
      (* An undeclared axis has no levels, so `List.find_index` below returns
         None for every index and the predicate is rejected as undecidable with
         E284 naming the table — the diagnostic the user needs here. *)
      let levels_of = dim_levels_or_empty ctx in
      let positions = List.map2 (fun var dim ->
        let lvl = match List.assoc_opt var env with Some l -> l | None -> var in
        List.find_index (fun v -> v = lvl) (levels_of dim)
      ) idxs dims in
      let sizes = List.map (fun dim -> List.length (levels_of dim)) dims in
      if List.exists Option.is_none positions then
        err (Printf.sprintf
          "the where-predicate indexes table '%s' with a value that is not a \
           known level of its dimension." tname)
      else
        let positions = List.map Option.get positions in
        let offset = row_major_offset positions sizes in
        if offset < 0 || offset >= Array.length cells then
          err (Printf.sprintf "the where-predicate index into table '%s' is out of bounds." tname)
        else match cells.(offset) with
          | Ir.Const f -> Some f
          | _ ->
            err (Printf.sprintf
              "the where-predicate references a non-constant (parameterized) cell of \
               table '%s'; the support must be a compile-time constant. Use a \
               constant mask/distance table in the predicate and keep fitted \
               weights in the rate body." tname)
    end

let rec eval_guard ctx env = function
  | GEq (a, b) ->
    let va = Option.value ~default:a (List.assoc_opt a env) in
    let vb = Option.value ~default:b (List.assoc_opt b env) in
    va = vb
  | GNeq (a, b) ->
    let va = Option.value ~default:a (List.assoc_opt a env) in
    let vb = Option.value ~default:b (List.assoc_opt b env) in
    va <> vb
  | GTab (tname, idxs, op, operand) ->
    (match operand with
     | GoName n ->
       (* A name as the threshold. camdl has no compile-time-constant scalars,
          so it is a parameter (or unknown): a fitted radius would change which
          patches couple at runtime — an unbounded reduction. Targeted error. *)
       Diagnostics.error ctx.diags ~code:"E284" ~loc:Diagnostics.no_loc
         ~message:(Printf.sprintf
           "the where-predicate compares table '%s' against '%s', but a coupling \
            support must be fixed at compile time. If '%s' is a parameter, a \
            fitted threshold would change which patches couple at runtime (an \
            unbounded reduction the engine cannot evaluate). Use a literal \
            threshold (e.g. `< 50`) for the support and fit the kernel's \
            shape/strength in the rate body instead." tname n n) ();
       false
     | GoNum rhs ->
       (match eval_tab_cell ctx env tname idxs with
        | Some cell -> apply_relop op cell rhs
        | None      -> false))   (* error already emitted; drop the term *)
  | GAnd (g1, g2) -> eval_guard ctx env g1 && eval_guard ctx env g2
  | GOr  (g1, g2) -> eval_guard ctx env g1 || eval_guard ctx env g2

let note_site_check ctx ~loc check ~hit ?(found = []) env =
  let key = (loc, site_check_code check) in
  let st =
    match List.assoc_opt key ctx.site_tallies with
    | Some st -> st
    | None ->
      let st = { st_check = check; st_total = 0; st_hits = 0; st_first = None } in
      ctx.site_tallies <- (key, st) :: ctx.site_tallies;
      st
  in
  st.st_total <- st.st_total + 1;
  if hit then begin
    st.st_hits <- st.st_hits + 1;
    if st.st_first = None then st.st_first <- Some (env, found)
  end

(* Record one instantiation of a restricted reduction. [empty] says whether
   the guard kept no level at this instantiation; [env] is the enclosing index
   binding, carried so the warning can name the first affected one. Called only
   where the pre-guard domain was non-empty: an unregistered or level-less
   dimension is a different mistake with its own diagnostic, and counting both
   in one tally would make "unknown collection" and "known collection, zero
   survivors" indistinguishable. *)
let note_restricted_reduction ctx ~loc ~var ~dim ~empty env =
  note_site_check ctx ~loc (Empty_reduction { var; dim }) ~hit:empty env

(* Generated-quantity temporal-reduction names. These are not lexer keywords:
   they lex as IDENT and dispatch by name in the quantity classifier.
   `max`/`min` are absent on purpose: they stay binary pointwise operators
   everywhere (resolve_expr lowers a 2-arg `max`/`min` to Ir.BinOp Max/Min); a
   unary `max`/`min` is intercepted as a reduction inside the classifier
   only. The classifier dispatches on this set; resolve_expr uses
   it to reject a reduction name that leaked into a rate / binding (E290). *)
let is_temporal_reduction_name n = Time_census.reduction_of_name n <> None

(* Declared index dims of an indexed parameter (`R0[patch]` → ["patch"]), or
   None for a scalar / unknown name. *)
let indexed_param_dims ctx name =
  List.find_map (function
    | PIndexed p when p.pname = name -> Some p.pdims
    | _ -> None) ctx.param_decls

(* Shared arity check for an indexed reference `Name[i, j, ...]`. The table
   (E202), shaped-let (E273), and compartment (E287) lookups keep their own
   guards; this is the one check for the let / forcing / parameter branches.
   Without it a mismatched index count would be dropped (let) or name-mangled
   into a wrong cell name (forcing, parameter). Returns true iff the arity matches; on mismatch it emits a
   located E299 and the caller substitutes a placeholder so the pass keeps
   collecting diagnostics. *)
let check_index_arity ctx ~loc ?axes ~kind ~name ~declared ~provided () : bool =
  if declared = provided then true
  else begin
    let plural n = if n = 1 then "index" else "indices" in
    (* [axes] is the declared axis list, when the caller has it. A reference
       that supplied no indices at all (a bare reference to an indexed
       declaration) is the case where "index it with exactly 1 index" does not
       tell the reader what to type, so show the shape. *)
    let hint =
      match axes with
      | Some (_ :: _ as ds) when provided = 0 ->
        (* The example must name levels, not dimensions: `N[age]` does not
           compile, `N[child]` does. E287's hint follows the same rule. Fall
           back to naming the axes only when a level list is unavailable (a
           dimension error is already reported elsewhere). *)
        let levels = List.map (fun d ->
          match dim_values ctx d with
          | Some (lvl :: _) -> Some lvl
          | _               -> None) ds in
        let axis_list = String.concat ", " ds in
        if List.for_all Option.is_some levels then
          Printf.sprintf
            "it is declared over [%s] — index every axis, e.g. `%s[%s]`"
            axis_list name
            (String.concat ", " (List.filter_map Fun.id levels))
        else
          Printf.sprintf
            "it is declared over [%s] — index every axis" axis_list
      | _ ->
        Printf.sprintf "index it with exactly %d %s" declared (plural declared)
    in
    Diagnostics.error ctx.diags
      ~code:"E299" ~loc
      ~message:(Printf.sprintf "%s '%s' expects %d %s but was given %d"
                  kind name declared (plural declared) provided)
      ~hint
      ();
    false
  end

(** The index token the user wrote, before env substitution. [None] for an
    index item that is not a plain identifier.

    The renderers merge only identical diagnostics, so a hint built from the
    per-instantiation substitution would differ across the instantiations of
    `infection[a in age, p in patch, r in risk]` and the one mistake would be
    reported once per instantiation. What the user wrote is
    instantiation-invariant, so the copies are identical and shown once. *)
let index_item_source_str item : string option =
  match item with
  | IPosn (EIdent (s, _)) | INamed (_, EIdent (s, _)) -> Some s
  | IPosn _ | INamed (_, _) | IStage _ -> None

(** The binder in [env] that ranges over dimension [d], if it can be named
    unambiguously. [env] maps binder → the level it is bound to at this
    instantiation, so the dimension is recovered by asking which axis owns that
    level — sound only when the level belongs to exactly one declared
    dimension, and when exactly one binder is bound into [d]. Both guards
    matter: `age = [low, high]` and `risk = [low, high]` would otherwise let a
    binder be attributed to the wrong axis, and a hint that names the wrong
    binder suggests indexing the wrong axis. *)
let binder_over_dim ctx env d : string option =
  let levels = dim_levels_or_empty ctx d in
  let owns_uniquely lvl =
    1 = List.length (Domain_registry.domains_containing_level ctx.domains lvl)
  in
  match List.filter (fun (_, v) -> List.mem v levels && owns_uniquely v) env with
  | [(binder, _)] -> Some binder
  | _             -> None

(** E287's hint. Both suggested forms must compile: a hint whose
    suggestion re-triggers the error it is fixing is worse than no hint.

    For `I[a]` where `I : [age, patch, risk]`, that excludes three plausible
    hints: `I[age, patch, risk]` (dimension names where levels or bound index
    variables belong, which is `E263: 'age' is not a level of dimension
    'age'`), a `sum` over `age` (the one axis the user did index, not one of
    the dropped ones), and `I[age, s]` (two indices for a three-axis
    compartment, which is E287 again).

    Two forms are offered:

    - **index all** — the user's own tokens for the axes they indexed, and for
      each dropped axis the binder already in scope for it, falling back to
      `<dim>` when there is none. Inside
      `infection[a in age, p in patch, r in risk]` this is `I[a, p, r]`, which
      is almost always the intended fix.
    - **marginalize** — one flat `sum` binding every dropped axis (the flat
      multi-binder form is sugar for the nested one), because binding only
      the first would leave the rest unindexed and re-trigger E287.

    Marginalize binders avoid every name in scope and every declared global, so
    the suggestion cannot itself trip E283. *)
let partial_index_hint ctx env ~base ~items ~dropped : string =
  let written = List.map (fun it ->
    match index_item_source_str it with
    | Some s -> s
    | None   -> "…") items in
  let fill d = match binder_over_dim ctx env d with
    | Some b -> b
    | None   -> "<" ^ d ^ ">" in
  let all_form =
    Printf.sprintf "%s[%s]" base
      (String.concat ", " (written @ List.map fill dropped)) in
  (* Fresh binder per dropped axis: the dim's initial, then initial+digit. *)
  let taken = ref (written @ List.map fst env) in
  let fresh d =
    let stem = String.make 1 (Char.lowercase_ascii d.[0]) in
    let rec pick cand n =
      if List.mem cand !taken || declared_global_kind ctx cand <> None
      then pick (Printf.sprintf "%s%d" stem n) (n + 1)
      else (taken := cand :: !taken; cand)
    in pick stem 1 in
  let binders = List.map (fun d -> (fresh d, d)) dropped in
  let sum_form =
    Printf.sprintf "sum(%s, %s[%s])"
      (String.concat ", "
         (List.map (fun (v, d) -> Printf.sprintf "%s in %s" v d) binders))
      base
      (String.concat ", " (written @ List.map fst binders)) in
  Printf.sprintf
    "index every dimension — `%s` — or marginalize the dropped one%s \
     explicitly with `%s`"
    all_form (if List.length dropped = 1 then "" else "s") sum_form

(** E204: `I[]`, brackets the user wrote with nothing in them.

    Accepted, it would lower to the same IR as bare `I`: the brackets look as
    if they select a stratum and select nothing, so a half-finished edit would
    read as a stratum reference and mean the total across all strata.

    Unlike [partial_index_error] below, this check is not shared with the
    observation projection head. There, an empty [items] is how a bare
    name arrives (`projected = I`) — the brackets are absent
    rather than empty, and the two are indistinguishable once the head has
    normalized to (base, items). Only the syntactic `EIndex (_, [], _)` on the
    read path proves the user typed `[]`, so the check lives there.

    Scoped to compartments: the siblings already reject an empty list with
    their own codes (`beta[]` → E299, `C_age[]` → E202, `S[]` in stoichiometry
    → E377). *)
let empty_index_error ctx ~loc ~base ~items : bool =
  if items <> [] || not (Hashtbl.mem ctx.comp_tbl base) then false
  else begin
    let stratum_hint =
      (* Name a real level, so the suggested form compiles, as E287's hint
         does. *)
      match comp_dims ctx base with
      | []     -> ""
      | d :: _ ->
        (match dim_values ctx d with
         | Some (lvl :: _) ->
           Printf.sprintf "; to read one stratum write `%s[%s]`" base lvl
         | _ ->
           (* levels unresolvable — a dimension error is reported elsewhere *)
           Printf.sprintf "; to read one stratum index `%s`" d)
    in
    Diagnostics.error ctx.diags
      ~code:"E204" ~loc
      ~message:(Printf.sprintf "'%s[]' has an empty index list" base)
      ~hint:(Printf.sprintf
        "for the total across all strata write `%s`%s" base stratum_hint)
      ();
    true
  end

(** E287: a compartment stratified over 2+ dimensions referenced with some but
    not all of them indexed has no defined cell. Returns [true] when it
    emitted, so the caller can substitute a placeholder and keep collecting
    diagnostics this pass.

    Omitting all dimensions (the bare name `E`) is a different thing (it sums
    over them) and never reaches here.

    Shared by the two paths that read a compartment cell: rate expressions
    and the observation-projection head. Without it on the projection path,
    the mangled partial name (`I_child`) would fall through to the
    post-expansion unknown-compartment lookup and be reported as
    `error[E503]: unknown compartment referenced: 'I_child'`, naming an
    identifier the user never wrote, with the caret on the `observations {`
    header (Validate keys reference errors to their enclosing construct,
    since the name it reports has no source location). *)
let partial_index_error ctx env ~loc ~base ~items : bool =
  let comp_dim_list = comp_dims ctx base in
  let n_dims  = List.length comp_dim_list in
  let n_items = List.length items in
  if Hashtbl.mem ctx.comp_tbl base && n_items > 0 && n_items < n_dims then begin
    (* the dropped dimensions are the suffix beyond what the user indexed *)
    let dropped = List.filteri (fun i _ -> i >= n_items) comp_dim_list in
    Diagnostics.error ctx.diags
      ~code:"E287" ~loc
      ~message:(Printf.sprintf
        "compartment '%s' has dimensions [%s] but only %d of %d were indexed; \
         a partial index has no defined cell"
        base (String.concat ", " comp_dim_list) n_items n_dims)
      ~hint:(partial_index_hint ctx env ~base ~items ~dropped)
      ();
    true
  end else false

(* ── What a name resolves to ─────────────────────────────────────────────────

   The one precedence chain for names in expressions. [resolve_expr] and
   [resolve_ident_name] match on these results and build the IR; a caller that
   only needs to know what kind of thing a name is calls the classifier alone. *)

(** What a bare name resolves to. The constructors are in precedence order:
    [classify_name] returns the first that applies. *)
type name_class =
  | Name_obs_column
      (** A value column of the observation stream whose likelihood is being
          resolved, read per row: [tested] in [binomial(n = tested, ...)]. *)
  | Name_obs_flow
      (** A concrete stream-local accumulated flow binding of the observation
          stream being resolved: [adults] in [let adults = incidence(...)]. *)
  | Name_obs_flow_indexed_bare of string list
      (** An indexed stream-local flow binding referenced without its indices. *)
  | Name_compartment_cell
      (** A fully-expanded compartment written literally, e.g. [S_child]. *)
  | Name_compartment
      (** A base compartment: one cell, or the sum over its strata. *)
  | Name_param
      (** A scalar parameter. *)
  | Name_param_cell
      (** A fully-expanded indexed-parameter cell written literally. *)
  | Name_let_cyclic
      (** A [let] on a definition cycle (E201 already emitted). *)
  | Name_let_indexed_bare of let_binding
      (** An indexed or shaped [let] referenced without its indices. *)
  | Name_let_const of let_binding
      (** A typed [let]: a model constant. *)
  | Name_let_hoisted of let_binding
      (** A state-only scalar [let], extracted once into a shared binding. *)
  | Name_let_inlined of let_binding
      (** Any other [let]: its body is inlined at the use. *)
  | Name_derived_cyclic
      (** A derived compartment on a definition cycle (E201 already emitted). *)
  | Name_derived_hoisted of derived_compartment_decl
      (** A parameter-free derived compartment, hoisted into a shared binding. *)
  | Name_derived_inlined of derived_compartment_decl
      (** A parameter-reading derived compartment, inlined at every use. *)
  | Name_forcing
      (** A forcing / time function. *)
  | Name_noise
      (** A declared shared environmental noise driver (base or expanded name). *)
  | Name_time        (** [t] *)
  | Name_dt          (** [dt], the integrator step. *)
  | Name_projected   (** [projected], the observation projection's output. *)
  | Name_pi          (** [pi]. *)
  | Name_e           (** [e] *)
  | Name_origin      (** [origin], the t = 0 point of an anchored model. *)
  | Name_unresolved
      (** Nothing declares the name (E100 at the use). *)

(** Classify a bare name.

    The chain tries compartments → parameters → lets → forcings. Under
    `docs/camdl-language-spec.md` §26.10 a name lives in exactly one
    namespace, and [check_declaration_names] reports a cross-namespace
    collision as E278 before this runs, so the order does not change the
    result on a valid model. A fixed order means a gap in the collision check
    would resolve a name to a parameter ahead of a `let`, the same way at
    every call site.

    The two pieces of use-site context the chain depends on are arguments, not
    read from [ctx], so a caller outside expression resolution states them:
    [obs_aux_cols] is the auxiliary data columns of the likelihood the name is
    in ([[]] outside a likelihood), and [suppress_hoist] is whether the
    enclosing transition forbids hoisting (a [#[lineage]] transition).

    Emits no diagnostic and builds no IR. Its one effect is the memo inside
    [let_is_hoistable]. *)
let classify_name ctx ~(obs_aux_cols : string list)
    ?(obs_flow_bindings : string list = [])
    ?(obs_indexed_flow_bindings : (string * string list) list = [])
    ~(suppress_hoist : bool)
    (name : string) : name_class =
  if List.mem name obs_aux_cols then Name_obs_column
  else if List.mem name obs_flow_bindings then Name_obs_flow
  else match List.assoc_opt name obs_indexed_flow_bindings with
  | Some dims -> Name_obs_flow_indexed_bare dims
  | None ->
  (* 1. Compartment: an expanded cell, a base name, or a derived compartment. *)
  if Hashtbl.mem ctx.expanded_comp_tbl name then Name_compartment_cell
  else if Hashtbl.mem ctx.comp_tbl name then Name_compartment
  else if Hashtbl.mem ctx.derived_tbl name then
    if Hashtbl.mem ctx.cyclic_lets name then Name_derived_cyclic
    else
      let dc = Hashtbl.find ctx.derived_tbl name in
      if derived_is_hoistable ctx dc && not suppress_hoist then Name_derived_hoisted dc
      else Name_derived_inlined dc
  (* 2. Parameter (scalar or fully-expanded indexed). *)
  else if Hashtbl.mem ctx.scalar_param_tbl name then Name_param
  else if is_expanded_indexed_param_name ctx name then Name_param_cell
  (* 3. Let binding. *)
  else if Hashtbl.mem ctx.cyclic_lets name then Name_let_cyclic
  else match Hashtbl.find_opt ctx.let_tbl name with
  | Some lb when lb.lindices <> [] || lb.lshape <> None -> Name_let_indexed_bare lb
  | Some lb ->
    if let_is_typed_const lb then Name_let_const lb
    else if let_is_hoistable ctx lb && not suppress_hoist then Name_let_hoisted lb
    else Name_let_inlined lb
  | None ->
  (* 4. Forcing / time function, noise driver, then the built-in names. *)
  if Hashtbl.mem ctx.func_tbl name then Name_forcing
  else if Hashtbl.mem ctx.noise_tbl name || Hashtbl.mem ctx.expanded_noise_tbl name then Name_noise
  else match name with
  | "t"         -> Name_time
  | "dt"        -> Name_dt
  | "projected" -> Name_projected
  | "pi"        -> Name_pi
  | "e"         -> Name_e
  | "origin"    -> Name_origin
  | _           -> Name_unresolved

(** What the head of an indexed reference [name[...]] resolves to, in
    precedence order. *)
type indexed_name_class =
  | Indexed_obs_flow of string list
      (** An indexed stream-local flow binding with its declared dimensions. *)
  | Indexed_table of table_decl
      (** A table declaration (scalar with axes, or a list table — the latter
          is refused in ordinary expressions with E385). *)
  | Indexed_let_cyclic
      (** A [let] on a definition cycle (E201 already emitted). *)
  | Indexed_let of let_binding
      (** A [let] declared with index binders. *)
  | Indexed_shaped_let of let_binding
      (** A shaped [let] (a literal with declared dimensions). *)
  | Indexed_forcing of func_decl
      (** A forcing declared with index binders. *)
  | Indexed_noise of noise_decl
      (** A shared noise driver declared with index binders. *)
  | Indexed_param
      (** An indexed parameter. *)
  | Indexed_cell
      (** Anything else: the name and its index values are joined into one
          concrete name, which is then classified as a bare name. This is how
          an indexed compartment resolves; an unknown head ends as E100 on
          the joined name. *)

(** Classify the head of an indexed reference. [base_name] is the head after
    any binder substitution. Emits no diagnostic and builds no IR. *)
let classify_indexed_name ctx
    ?(obs_indexed_flow_bindings : (string * string list) list = ctx.obs_indexed_flow_bindings)
    (base_name : string) : indexed_name_class =
  match List.assoc_opt base_name obs_indexed_flow_bindings with
  | Some dims -> Indexed_obs_flow dims
  | None ->
  match find_table_decl ctx base_name with
  | Some td when td.taxes <> [] || td.tcell = TCellList -> Indexed_table td
  | _ ->
  if Hashtbl.mem ctx.cyclic_lets base_name then Indexed_let_cyclic
  else match Hashtbl.find_opt ctx.let_tbl base_name with
  | Some lb when lb.lindices <> [] -> Indexed_let lb
  | Some lb when lb.lshape <> None -> Indexed_shaped_let lb
  | _ ->
    match Hashtbl.find_opt ctx.func_tbl base_name with
    | Some fd when fd.findices <> [] -> Indexed_forcing fd
    | _ ->
      match Hashtbl.find_opt ctx.noise_tbl base_name with
      | Some nd when (match nd.ndindexing with
          | NoiseBinders [] | NoiseMixed -> false
          | NoiseBinders (_ :: _) | NoiseAxes (_ :: _) -> true
          | NoiseAxes [] -> false) -> Indexed_noise nd
      | _ ->
        if is_indexed_param ctx base_name then Indexed_param else Indexed_cell

(* ── The one-step calendar rule ─────────────────────────────────────────── *)

(** The one-step calendar rule: which calendar durations written in a date
    position resolve to a calendar date, and why the others are refused. *)
module Calendar_reading : sig
  type ymd = int * int * int

  type base =
    | Origin
    | Date of ymd
    | Stepped of { root : base; steps : int list }
    | Runtime of { name : string; desc : string }

  type duration = { days : float; months : float; src : expr }

  type reading =
    | Moved of { base : base; moves : duration list }
    | Duration of duration
    | Bare of float
    | Not_constant

  (* The reading of an expression, as it is written. *)
  val read : context -> expr -> reading

  type anchor = private { origin : ymd; origin_rd : int; unit : unit_lit }

  (* The model's anchor, or [None] without a valid origin. *)
  val anchor_of_ctx : context -> anchor option

  type refusal =
    | Fractional_months of { months : float; shown : expr }
    | Mixed of { base : base; months : int; days : float }
    | Two_calendar_steps of { base : base; steps : int list }
    | Calendar_from_runtime of { shown : expr; name : string; desc : string }
    | Not_one_step

  (* The rule, in days from the origin. *)
  val resolve_days : anchor -> reading -> (float, refusal) result

  (* [Some days] when [e] holds a calendar step and the rule resolves it: the
     value every lowering of a date position uses in place of the fold. *)
  val calendar_step_days : context -> expr -> float option

  (* Calendar arithmetic and spellings, for the refusal messages. *)
  val add_months : ymd -> int -> ymd
  val add_days : ymd -> int -> ymd
  val ymd_of_base : anchor -> base -> ymd option
  val base_code : base -> string
  val show_ymd : ymd -> string
end = struct
  (** The one-step calendar rule: which calendar durations written in a date
      position resolve to a calendar date, and why the others are refused.

      A calendar month has no fixed length, so a calendar duration means
      something definite only when it moves a known date. In a model with an
      [origin], one calendar step of a whole number of months, or of years
      as twelve months, from a date the compiler knows resolves to that
      calendar date, as [add_calendar_months] computes it. In the example
      below, [to] is [add_calendar_years(origin, 2)], and the intervention
      fires on the same day of the month before the date it names. Any other
      calendar duration in a date position is refused (E321), with a message
      that names the explicit form to write.

      The rule is a pure function of a {!reading} of the expression, taken
      from its leaves before any unit is folded, because a folded
      [6 'months] is 182.62125 days and has lost the month. [read] takes the
      reading and [resolve_days] applies the rule. The function that judges
      a date position, and reports a refusal, and the functions that lower
      it, and use the value, all call these on the expression the modeller
      wrote, so they cannot disagree about which expressions resolve.

      {@camdl[
        simulate { from = 0 'days  to = 2 'years }
        pulse : add(I, 5) at [date("2020-03-01") - 1 'months]
      ]} *)

  (** A calendar date as year, month and day of the month, as in
      [(2020, 3, 1)]. *)
  type ymd = int * int * int

  (** The date a reading starts from. *)
  type base =
    | Origin
        (** The model's origin: the name [origin], and the implicit start of
            a duration written alone, so [to = 2 'years] moves the origin. *)
    | Date of ymd
        (** A [date("...")] literal, or a [let] whose body is one. *)
    | Stepped of { root : base; steps : int list }
        (** The result of [add_calendar_months] or [add_calendar_years]
            calls: [root] is [Origin] or [Date], and [steps] the months each
            call adds, innermost call first, a year counting twelve. *)
    | Runtime of { name : string; desc : string }
        (** An instant known only when the model runs: [t], an [instant]
            parameter, or an observation anchor such as [last_obs]. [name]
            is how the model writes it and [desc] what it is, for the
            refusal message. *)

  (** One duration added to or subtracted from a base, as an exact part,
      [days], from ['days] and ['weeks], and a calendar part, [months], from
      ['months] and ['years] at twelve months each. [src] is the expression
      it was read from, which a refusal quotes. *)
  type duration = { days : float; months : float; src : expr }

  (** What an expression in a date position is, read from its leaves. *)
  type reading =
    | Moved of { base : base; moves : duration list }
        (** A base with the durations added to or subtracted from it, in
            source order, a subtracted one negated. *)
    | Duration of duration
        (** A duration alone, which moves the origin. *)
    | Bare of float
        (** A number with no unit, a count of the model's time unit. *)
    | Not_constant
        (** Anything else: a conditional, a product with a parameter, a
            call other than [date] and the calendar functions, or an
            expression nested more than 64 deep. *)

  (** Evidence that the model has a calendar: built by [anchor_of_ctx] only
      from an [origin] that parses as a date and a [time_unit] that is a
      duration. [origin] is the origin date, [origin_rd] its day number
      as [days_of_date] counts it, from which every resolved date's offset
      is taken, and [unit] the model's time unit. *)
  type anchor = { origin : ymd; origin_rd : int; unit : unit_lit }

  (** Why the rule does not resolve a reading. *)
  type refusal =
    | Fractional_months of { months : float; shown : expr }
        (** A calendar duration that is not a whole number of months, as
            [1.5 'months]; [shown] is the duration as written. *)
    | Mixed of { base : base; months : int; days : float }
        (** One calendar step and a number of days from the same base, as
            [origin + 1 'months + 3 'days]; [base] is [Origin] or [Date]. *)
    | Two_calendar_steps of { base : base; steps : int list }
        (** More than one calendar step: [base] is [Origin] or [Date], and
            [steps] every calendar step taken from it in order, including
            those of an [add_calendar_months] base. *)
    | Calendar_from_runtime of { shown : expr; name : string; desc : string }
        (** A calendar duration [shown] that moves an instant known only
            when the model runs, named [name] and described by [desc]. *)
    | Not_one_step
        (** A reading the rule does not cover, such as a calendar step
            inside a conditional or another call. *)

  let rd (y, m, d) = days_of_date y m d
  let add_months = add_calendar_months_ymd
  let add_days ymd n = ymd_of_days (rd ymd + n)
  let show_ymd = format_iso_date

  let anchor_of_ctx (ctx : context) =
    match ctx.origin with
    | None -> None
    | Some s ->
      (match parse_iso_date s, ctx.time_unit with
       | Ok ymd, (Days | Weeks | Months | Years) ->
         Some { origin = ymd; origin_rd = rd ymd; unit = ctx.time_unit }
       | Ok _, (PerDay | PerWeek | PerMonth | PerYear | Count | Ratio) | Error _, _ -> None)

  let runtime_base (ctx : context) (n : string) : base option =
    if n = "t" then Some (Runtime { name = "t"; desc = "the model time" })
    else if n = "last_obs" || n = "first_obs" then
      Some (Runtime { name = n; desc = "an observation anchor" })
    else
      let env = Time_typing.env_of_ctx ~let_tbl:ctx.let_tbl
          ~param_decls:ctx.param_decls in
      match Time_typing.param_kind_of_name env n with
      | Some `Instant -> Some (Runtime { name = n; desc = "an instant parameter" })
      | Some `Duration | None -> None

  let scale k (d : duration) src = { days = k *. d.days; months = k *. d.months; src }

  let rec read_at (ctx : context) depth (e : expr) : reading =
    let read = read_at ctx (depth + 1) in
    if depth > 64 then Not_constant
    else
      match e with
      | EConst f -> Bare f
      | EUnit (k, Days) -> Duration { days = k; months = 0.0; src = e }
      | EUnit (k, Weeks) -> Duration { days = 7.0 *. k; months = 0.0; src = e }
      | EUnit (k, Months) -> Duration { days = 0.0; months = k; src = e }
      | EUnit (k, Years) -> Duration { days = 0.0; months = 12.0 *. k; src = e }
      | EUnit (_, (PerDay | PerWeek | PerMonth | PerYear | Count | Ratio)) -> Not_constant
      | EIdent ("origin", _) -> Moved { base = Origin; moves = [] }
      | EIdent (n, _) ->
        (match runtime_base ctx n with
         | Some b -> Moved { base = b; moves = [] }
         | None ->
           (match Hashtbl.find_opt ctx.let_tbl n with
            (* A scalar `let` is read through; a duration it holds is shown
               as its body is written. *)
            | Some lb when lb.lindices = [] && lb.lshape = None
                           && not (Hashtbl.mem ctx.cyclic_lets n) -> read lb.lbody
            | Some _ | None -> Not_constant))
      | EIndex (n, _, _) ->
        (match runtime_base ctx n with
         | Some b -> Moved { base = b; moves = [] }
         | None -> Not_constant)
      | EFuncCall ("date", [("", EIdent (s, _))]) ->
        (match parse_iso_date s with
         | Ok ymd -> Moved { base = Date ymd; moves = [] }
         | Error _ -> Not_constant)
      | EFuncCall (("add_calendar_months" | "add_calendar_years") as fn, [("", d); ("", n)]) ->
        (match read d, try_eval_const_int n with
         | Moved { base; moves = [] }, Some k ->
           let k = if fn = "add_calendar_years" then 12 * k else k in
           (match base with
            | Origin | Date _ -> Moved { base = Stepped { root = base; steps = [k] }; moves = [] }
            | Stepped s -> Moved { base = Stepped { s with steps = s.steps @ [k] }; moves = [] }
            | Runtime _ -> Not_constant)
         | _ -> Not_constant)
      | EUnOp (Neg, x) ->
        (match read x with
         | Duration d -> Duration (scale (-1.0) d e)
         | Bare f -> Bare (-. f)
         | Moved _ | Not_constant -> Not_constant)
      | EUnOp (Total, x) -> read x
      | EBinOp (Add, a, b) ->
        (match read a, read b with
         | Moved m, Duration d -> Moved { m with moves = m.moves @ [d] }
         | Duration d, Moved m -> Moved { m with moves = d :: m.moves }
         | Duration x, Duration y ->
           Duration { days = x.days +. y.days; months = x.months +. y.months; src = e }
         | Bare x, Bare y -> Bare (x +. y)
         | _ -> Not_constant)
      | EBinOp (Sub, a, b) ->
        (match read a, read b with
         | Moved m, Duration d -> Moved { m with moves = m.moves @ [scale (-1.0) d d.src] }
         | Duration x, Duration y ->
           Duration { days = x.days -. y.days; months = x.months -. y.months; src = e }
         | Bare x, Bare y -> Bare (x -. y)
         | _ -> Not_constant)
      | EBinOp (Mul, a, b) ->
        (match read a, read b with
         | Bare k, Duration d | Duration d, Bare k -> Duration (scale k d e)
         | Bare x, Bare y -> Bare (x *. y)
         | _ -> Not_constant)
      | EBinOp (Div, a, b) ->
        (match read a, read b with
         | Duration d, Bare k when k <> 0.0 -> Duration (scale (1.0 /. k) d e)
         | Bare x, Bare y when y <> 0.0 -> Bare (x /. y)
         | _ -> Not_constant)
      | EBinOp ((Pow | Lt | Le | Gt | Ge | Eq | Neq), _, _)
      | EUnOp (_, _) | EFuncCall _ | ECond _ | ESum _ | ESumStages _ | EList _ | ERange _
      | EObsAccess _ | ERunMember _ -> Not_constant

  let read (ctx : context) e = read_at ctx 0 e

  let is_whole f = Float.is_integer f && Float.abs f < 1e9

  let rec ymd_of_base (a : anchor) (b : base) : ymd option =
    match b with
    | Origin -> Some a.origin
    | Date ymd -> Some ymd
    | Stepped { root; steps } ->
      Option.map (fun ymd -> List.fold_left add_months ymd steps) (ymd_of_base a root)
    | Runtime _ -> None

  let rec base_code (b : base) : string =
    match b with
    | Origin -> "origin"
    | Date ymd -> Printf.sprintf "date(%S)" (show_ymd ymd)
    | Stepped { root; steps } ->
      List.fold_left (fun acc k -> Printf.sprintf "add_calendar_months(%s, %d)" acc k)
        (base_code root) steps
    | Runtime { name; _ } -> name

  let resolve_days (a : anchor) (r : reading) : (float, refusal) result =
    let months_of (d : duration) = int_of_float d.months in
    let moved base moves =
      let calendar = List.filter (fun (d : duration) -> d.months <> 0.0) moves in
      let days = List.fold_left (fun s (d : duration) -> s +. d.days) 0.0 moves in
      match base, calendar with
      | Runtime { name; desc }, c :: _ ->
        Error (Calendar_from_runtime { shown = c.src; name; desc })
      | Runtime _, [] -> Error Not_one_step
      | _, _ when List.exists (fun (d : duration) -> not (is_whole d.months)) calendar ->
        let d = List.find (fun (d : duration) -> not (is_whole d.months)) calendar in
        Error (Fractional_months { months = d.months; shown = d.src })
      | Stepped { root; steps }, _ :: _ ->
        Error (Two_calendar_steps { base = root; steps = steps @ List.map months_of calendar })
      | (Origin | Date _), _ :: _ :: _ ->
        Error (Two_calendar_steps { base; steps = List.map months_of calendar })
      | (Origin | Date _), [c] when days <> 0.0 ->
        Error (Mixed { base; months = months_of c; days })
      | (Origin | Date _ | Stepped _), _ ->
        (match ymd_of_base a base with
         | None -> Error Not_one_step
         | Some b ->
           let b = List.fold_left (fun ymd (d : duration) ->
               if d.months = 0.0 then ymd else add_months ymd (months_of d)) b moves in
           Ok (float_of_int (rd b - a.origin_rd) +. days))
    in
    match r with
    | Duration d -> moved Origin [d]
    | Moved { base; moves } -> moved base moves
    | Bare f -> Ok (f *. days_per a.unit)
    | Not_constant -> Error Not_one_step

  let has_calendar_move = function
    | Duration d -> d.months <> 0.0
    | Moved { moves; _ } -> List.exists (fun (d : duration) -> d.months <> 0.0) moves
    | Bare _ | Not_constant -> false

  let calendar_step_days (ctx : context) e =
    match anchor_of_ctx ctx with
    | None -> None
    | Some a ->
      let r = read ctx e in
      if not (has_calendar_move r) then None
      else match resolve_days a r with
        | Ok d -> Some d
        | Error _ -> None
end

(* A date position's expression as it is lowered: a calendar step the one-step
   calendar rule resolves becomes the day count it denotes, as a `'days`
   literal, so every fold of the position (a number, an IR expression, a
   dimension-checked comparison with `t`) reads the calendar date; anything
   else is returned as written. *)
let calendar_instant_expr ctx (e : expr) : expr =
  match Calendar_reading.calendar_step_days ctx e with
  | Some days -> EUnit (days, Days)
  | None -> e

(* Which names hold an instant, read from the context: the same answer
   `Time_census.instant_env_of` reads from the declarations, so the expander
   and the census find the same comparisons with model time. *)
let census_env ctx : Time_census.instant_env =
  let env = Time_typing.env_of_ctx ~let_tbl:ctx.let_tbl ~param_decls:ctx.param_decls in
  { Time_census.instant_name =
      (fun n -> Time_typing.param_kind_of_name env n = Some `Instant);
    let_body = (fun n ->
      if Hashtbl.mem ctx.cyclic_lets n then None
      else Option.map (fun (lb : let_binding) -> lb.lbody) (Hashtbl.find_opt ctx.let_tbl n)) }

let rec resolve_expr ctx (env : (string * string) list) (e : expr) : Ir.expr =
  match e with
  | EConst f     -> Ir.Const f
  | EUnit (f, u) ->
    (* Preserve the unit's dimension on the IR so Dimcheck can see it.
       Duration units (`'days` etc.) become a UnitLiteral with dim = T;
       rate units a UnitLiteral with dim = T⁻¹; `'count` dim = P. The
       scalar is pre-scaled into the model's time unit. `'ratio` is a bare
       Const: it is dimensionless and has no scale.
       Lowering any other unit to a bare Const would lose its dimension:
       `(gamma + mu) * 1 'days` would check as T⁻¹ and `exp()` of it would
       raise a spurious E301, and `gamma * 5 'count` would check as a
       per-capita rate. *)
    let scaled = unit_to_model_time ctx f u in
    (match u with
     | Ratio -> Ir.Const scaled
     | _ ->
       let (dim_p, dim_t) = unit_lit_to_dim u in
       Ir.UnitLiteral { value = scaled; dim_p; dim_t; unit = unit_lit_to_string u })
  | EIdent (name, l) -> (
    let loc = diag_loc_of_ast_ctx ctx l in
    match List.assoc_opt name env with
    | Some concrete -> resolve_ident_name ctx concrete ~loc
    | None          -> resolve_ident_name ctx name ~loc
  )
  | EIndex (name, items, l) -> (
    let idx_loc = diag_loc_of_ast_ctx ctx l in
    let base_name =
      match List.assoc_opt name env with Some n -> n | None -> name
    in
    match classify_indexed_name ctx base_name with
    (* 0. Stream-local indexed flow binding → Ir.ObsFlowRef "<base>_<vals>". *)
    | Indexed_obs_flow dims ->
      if not (check_index_arity ctx ~loc:idx_loc ~axes:dims ~kind:"flow binding"
                ~name:base_name ~declared:(List.length dims)
                ~provided:(List.length items) ())
      then Ir.Const 0.0
      else
        let items = resolve_index_order ctx ~loc:idx_loc
                      ~what:(Printf.sprintf "flow binding '%s'" base_name)
                      ~dims items in
        let idx_vals = List.map (index_item_to_str env) items in
        let concrete = String.concat "_" (base_name :: idx_vals) in
        if List.mem concrete ctx.obs_flow_bindings then
          Ir.ObsFlowRef concrete
        else
          resolve_ident_name ctx concrete ~loc:idx_loc
    (* 1. Table → TableLookup with a single flattened linear index.
       For a table of dims [d1; d2; ...] with sizes [n1; n2; ...], the
       linear index is: i1*n2*n3*... + i2*n3*... + ... + iN.
       The IR and Rust runtime always expect exactly one index. *)
    | Indexed_table td ->
    if td.tcell = TCellList then begin
      Diagnostics.error ctx.diags ~code:"E385" ~loc:idx_loc
        ~message:(Printf.sprintf
          "table '%s' is a list (`%s[]`) and cannot be indexed as a scalar expression"
          base_name (table_kind_label td.tkind))
        ~hint:(if td.taxes = [] then
                 Printf.sprintf "a list is handed whole to a schedule (`at %s`), not indexed by position" base_name
               else
                 Printf.sprintf "a per-level list is handed to a schedule (`at %s[p]`), not read as a scalar expression" base_name)
        ();
      Ir.Const 0.0
    end else
    let tdims = List.map (fun a -> a.ta_dim) td.taxes in
    let axis_labels = List.map (fun a -> a.ta_label) td.taxes in
    if List.length items <> List.length tdims then begin
      (* Table-lookup arity guard. The stride math below maps over the
         user's `items`, not the declared `tdims`, so without this an
         under-indexed lookup (`C_age[a]` against `[a: age, b: age]`) would produce
         a partial-prefix linear index (a wrong cell), and an over-indexed
         one would read `tdims` out of range. Mirrors shape_index's E273
         guard for shaped lets. *)
      Diagnostics.error ctx.diags
        ~code:"E202" ~loc:idx_loc
        ~message:(Printf.sprintf
          "table '%s' expects %d %s but was given %d"
          base_name (List.length tdims)
          (if List.length tdims = 1 then "index" else "indices")
          (List.length items))
        ~hint:(Printf.sprintf "table axes: [%s]"
          (String.concat ", " axis_labels))
        ();
      (* Continue with a placeholder so a single pass collects further
         diagnostics; the compile aborts at phase end. *)
      Ir.TableLookup (base_name, [Ir.Const 0.0])
    end
    else
      let items = resolve_index_order ctx ~loc:idx_loc
                    ~what:(Printf.sprintf "table '%s'" base_name)
                    ~dims:axis_labels items in
      let per_dim = List.mapi (fun i item ->
        let dim      = List.nth tdims i in
        let val_name = index_item_to_str env item in
        (int_of_float (dim_value_index ctx ~loc:idx_loc dim val_name),
         List.length (dim_levels_or_empty ctx dim))
      ) items in
      (* stride for dimension i = product of sizes of all later dimensions *)
      let n = List.length per_dim in
      let linear = List.fold_left (fun (acc, pos) (idx, _) ->
        let stride = List.fold_left (fun s j ->
          s * snd (List.nth per_dim j)
        ) 1 (List.init (n - pos - 1) (fun k -> pos + 1 + k)) in
        (acc + idx * stride, pos + 1)
      ) (0, 0) per_dim |> fst in
      Ir.TableLookup (base_name, [Ir.Const (float_of_int linear)])
    (* 2. Indexed let binding → inline body with index vars substituted.
       A `let` on a definition cycle is not inlined: descending would recurse
       without bound. [check_let_cycles] has already emitted E201
       naming the cycle, so the placeholder is never silent. *)
    | Indexed_let_cyclic -> Ir.Const 0.0
    | Indexed_let lb ->
      if not (check_index_arity ctx ~loc:idx_loc ~kind:"let binding" ~name:base_name
                ~axes:(dims_of_index_bindings lb.lindices)
                ~declared:(List.length lb.lindices) ~provided:(List.length items) ())
      then Ir.Const 0.0
      else
      let items = resolve_index_order ctx ~loc:idx_loc
                    ~what:(Printf.sprintf "let binding '%s'" base_name)
                    ~dims:(dims_of_index_bindings lb.lindices) items in
      let inner_env = List.mapi (fun i ib ->
        let var_name = match ib with
          | IBind (v, _)      -> v
          | IConsec (v, _, _) -> v
          | IComp v | IStages (v, _)           -> v
        in
        let val_name = match List.nth_opt items i with
          | Some item -> index_item_to_str env item
          | None      -> "?"
        in
        (var_name, val_name)
      ) lb.lindices in
      (* A state-only, context-independent per-coordinate let (e.g. N[l],
         I_lga[l]) is extracted once into a shared binding instead of being
         inlined at every use. Eligible bodies resolve against inner_env
         alone (no enclosing-transition dependence); ineligible ones are
         inlined against [inner_env @ env]. *)
      if let_is_hoistable ctx lb && not ctx.suppress_hoist then
        let concrete = String.concat "_" (base_name :: List.map snd inner_env) in
        register_hoisted_binding ctx concrete
          (fun () -> note_typed_let ctx lb (normalize_expr (resolve_expr ctx inner_env lb.lbody)))
      else
        note_typed_let ctx lb (normalize_expr (resolve_expr ctx (inner_env @ env) lb.lbody))
    (* 2b. Shaped let → flatten body, compute row-major index, resolve cell *)
    | Indexed_shaped_let lb ->
      let shape = Option.get lb.lshape in
      let flat  = flatten_ast_list lb.lbody in
      let idx   = shape_index ctx ~loc:idx_loc shape items env in
      if idx >= 0 && idx < List.length flat then
        normalize_expr (resolve_expr ctx env (List.nth flat idx))
      else begin
        Diagnostics.error ctx.diags
          ~code:"E218" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf
            "shaped let '%s': index %d out of bounds (size %d)"
            base_name idx (List.length flat)) ();
        Ir.Const 0.0
      end
    (* 2c. Indexed time function: beta[p] → Ir.TimeFunc "beta_urban" *)
    | Indexed_forcing fd ->
      (if not (check_index_arity ctx ~loc:idx_loc ~kind:"forcing" ~name:base_name
                 ~axes:(dims_of_index_bindings fd.findices)
                 ~declared:(List.length fd.findices) ~provided:(List.length items) ())
       then Ir.Const 0.0
       else
         let items = resolve_index_order ctx ~loc:idx_loc
                       ~what:(Printf.sprintf "forcing '%s'" base_name)
                       ~dims:(dims_of_index_bindings fd.findices) items in
         let idx_vals = List.map (index_item_to_str env) items in
         Ir.TimeFunc (String.concat "_" (base_name :: idx_vals)))
    (* 2d. Indexed noise driver used in an ordinary expression — refused (E389) *)
    | Indexed_noise _ ->
      Diagnostics.error ctx.diags ~code:"E389" ~loc:idx_loc
        ~message:(Printf.sprintf
          "noise driver '%s' cannot be used as an ordinary expression value"
          base_name)
        ~hint:(Printf.sprintf
          "a declared noise driver can only be passed to `overdispersed(rate, noise = %s[...])`"
          base_name)
        ();
      Ir.Const 0.0
    (* 3. Indexed parameter → resolve index and return Ir.Param of mangled name *)
    | Indexed_param ->
      (let declared =
         match indexed_param_dims ctx base_name with Some d -> List.length d | None -> 1 in
       if not (check_index_arity ctx ~loc:idx_loc ~kind:"parameter" ~name:base_name
                 ?axes:(indexed_param_dims ctx base_name)
                 ~declared ~provided:(List.length items) ())
       then Ir.Const 0.0
       else
       let items = resolve_index_order ctx ~loc:idx_loc
                     ~what:(Printf.sprintf "parameter '%s'" base_name)
                     ~dims:(Option.value ~default:[] (indexed_param_dims ctx base_name))
                     items in
       match items with
       | [IPosn (EIdent (idx, _))] | [INamed (_, EIdent (idx, _))] ->
         let concrete = resolve_index ctx env idx in
         Ir.Param (base_name ^ "_" ^ concrete)
       | _ ->
         (* multi-item or non-ident index: fall through to name mangling *)
         let idx_vals = List.map (index_item_to_str env) items in
         let concrete = String.concat "_" (base_name :: idx_vals) in
         resolve_ident_name ctx concrete ~loc:Diagnostics.no_loc)
    | Indexed_cell ->
    (* 4. Compartment with indices → concatenate to concrete name, unless the
       index is partial: `E[a]` when `E` has `[age, latent_stage]` names no
       cell. Without the guard it would fall through to name-mangling
       (`E_adult`) and be reported as E100 against a synthetic compartment
       the user never wrote. [partial_index_error] is shared with the
       projection head. *)
    (match residence_of ctx base_name with
     | Some r when r.res_n_pop > 0 && is_residence_ref r items ->
       (* A residence reference read as a value is the sum over its stages.
          The `via` lowering rewrites the ones written with the compartment's
          own name; this is the same sum for one reached through a
          `c in compartments` binder. *)
       let v = r.res_stage_dim ^ "_s" in
       let staged =
         EIndex (name, items @ [ stage_index_item r items v ], l) in
       resolve_expr ctx env (ESum (v, r.res_stage_dim, None, staged, l))
     | _ ->
    if empty_index_error ctx ~loc:idx_loc ~base:base_name ~items
       || partial_index_error ctx env ~loc:idx_loc ~base:base_name ~items then
      Ir.Const 0.0  (* placeholder — keep collecting diagnostics this pass *)
    else
    let items = resolve_index_order ctx ~loc:idx_loc
                  ~what:(Printf.sprintf "compartment '%s'" base_name)
                  ~dims:(comp_dims ctx base_name) items in
    let idx_vals = List.map (index_item_to_str env) items in
    let concrete = String.concat "_" (base_name :: idx_vals) in
    resolve_ident_name ctx concrete ~loc:idx_loc)
  )
  | EBinOp (op, l, r) ->
    (* A comparison with model time compares `t` with a date
       (`Time_census.time_comparison`: the other operand of `t ± d`, or
       `X ± D` for the time since or until an instant `X`), so a calendar
       step there is its calendar date (the one-step calendar rule). A
       refusal is reported where the census's position is judged, not here. *)
    let resolved =
      if ctx.origin = None then None
      else match Time_census.time_comparison (census_env ctx) e with
        | Some c ->
          Option.map (fun days -> c.Time_census.with_date (EUnit (days, Days)))
            (Calendar_reading.calendar_step_days ctx c.Time_census.date)
        | None -> None
    in
    (match resolved with
     | Some e' -> resolve_expr ctx env e'
     | None ->
       let ir_l = resolve_expr ctx env l in
       let ir_r = resolve_expr ctx env r in
       normalize_expr (Ir.BinOp { op = ir_bin_op op; left = ir_l; right = ir_r }))
  | EUnOp (Total, e) -> resolve_expr ctx env e
  | EUnOp (op, e) ->
    Ir.UnOp { op = ir_un_op op; arg = resolve_expr ctx env e }
  | ECond (p, a, b) ->
    Ir.Cond { pred  = resolve_expr ctx env p;
               then_ = resolve_expr ctx env a;
               else_ = resolve_expr ctx env b }
  | ESum (v, d, guard_opt, body, sum_loc) ->
    (* Resolve the axis before enumerating, so "no such dimension" and "this
       dimension exists, the guard selected nothing" do not share a
       representation. An empty reduction is legitimately `Const 0.0`, so if
       both answered `[]` a mistyped axis would delete the whole term: in a
       force of infection that removes transmission while the model still
       runs and produces a plausible flat epidemic. Whether anything caught
       it would depend on the expression's shape (`… * sum(b in aeg, I[b]) /
       100.0` would compile, while dividing by a population would make the
       folded zero trip E300 by accident), and neither would name the
       undeclared dimension.

       The code is E263, the same as for an undeclared dimension in index
       position, because the root cause is the same (an axis name that is not
       declared) and the span and wording say which position it was written
       in. A second code for one mistake is what "prefer the error closest to
       the actual mistake" argues against.

       Returning here without resolving [body] replaces the downstream E263
       rather than adding a second diagnostic: a stride site inside the body
       (`C[a,b]`) would otherwise raise its own E263 at a different token for
       the same typo. *)
    (match dim_values ctx d with
     | None ->
       Diagnostics.error ctx.diags
         ~code:"E263" ~loc:(diag_loc_of_ast_ctx ctx sum_loc)
         ~message:(Printf.sprintf "'%s' is not a declared dimension" d)
         ~hint:(Printf.sprintf
           "declare it in `dimensions { %s = [...] }`, or correct the name — \
            declared dimensions: %s"
           d
           (match Domain_registry.names ctx.domains with
            | [] -> "(none)"
            | ds -> String.concat ", " ds))
         ();
       Ir.Const 0.0
     | Some _ when declared_global_kind ctx v <> None ->
       (* The binder reuses a declared name. [check_no_shadowing] reports E283
          for the four binding sources (nested binder, transition binder,
          stream index, enclosing shaped-`let` index); a parameter,
          compartment, `let`, forcing or table of the same name is reported
          here. Without this check the failure would not be a quiet rebind
          but a claim about a level:

            parameters { gamma : rate }
            … sum(gamma in age, gamma * I[gamma]) …

          binds each level in for `gamma`, so the body becomes `adult * I_adult`,
          and `adult`, a level of `age` declared in `dimensions {}`, would
          surface as `E100: undeclared name 'adult'` with a hint suggesting the
          user declare a compartment called `adult`.

          Reported here rather than in [check_no_shadowing] for the same reason
          the undeclared axis above is: returning without resolving the body
          replaces the downstream E100s instead of adding a further diagnostic
          for one mistake. The pre-expansion pass would leave the body to
          resolve anyway. *)
       let kind = Option.get (declared_global_kind ctx v) in
       Diagnostics.error ctx.diags
         ~code:"E283" ~loc:(diag_loc_of_ast_ctx ctx sum_loc)
         ~message:(Printf.sprintf
           "reduction binder '%s' shadows the declared %s '%s'" v kind v)
         ~hint:(Printf.sprintf
           "rename the binder — it may not reuse the name of a parameter, \
            compartment, `let` binding, forcing, or table. Inside the body '%s' \
            is the loop variable, so each level of '%s' is substituted in the \
            %s's place."
           v d kind)
         ();
       Ir.Const 0.0
     | Some vals ->
    (* Restricted sum: a `where` predicate prunes the domain to the levels that
       satisfy it, evaluated at compile time (the sum var bound to each
       candidate). Only survivors become terms, so a sum over P patches whose
       guard keeps k of them is O(P·k) by construction. *)
    let vals = match guard_opt with
      | None   -> vals
      | Some g ->
        let kept = List.filter (fun vv -> eval_guard ctx ((v, vv) :: env) g) vals in
        (* A predicate that keeps nothing leaves `Const 0.0`, which the
           enclosing arithmetic then folds away with no trace in the IR. Tally
           the instantiation; [flush_site_tallies] emits one aggregated
           W202 per source site at the end of expansion. A declared dimension
           with no levels reaches here as `Some []` and is not tallied: the
           guard never ran, so it is not guard-induced emptiness. *)
        if vals <> [] then
          note_restricted_reduction ctx ~loc:sum_loc ~var:v ~dim:d
            ~empty:(kept = []) env;
        kept
    in
    if vals = [] then Ir.Const 0.0
    else
      let terms = List.map (fun vv ->
        resolve_expr ctx ((v, vv) :: env) body
      ) vals in
      (* If the terms are all Pop/PopSum-additive (e.g. a per-patch total
         `N = sum(a, S+E+I+R)`), build the Add-chain and let normalize_expr
         collapse it to a flat PopSum, which keeps the runtime's
         IntPopSum/MixedPopSum fold order: floating-point addition is not
         associative, and a source-order Reduce of a long mixed sum can round
         differently and change a random draw. Otherwise the terms are
         Mul-trees (the spatial coupling sum); emit a flat n-ary Reduce instead
         of a deep left-nested Add chain, whose depth grows with the number of
         patches and can exceed serde's recursion limit when the IR is read.
         Both forms evaluate as the same left fold. *)
      let add_chain =
        List.fold_left (fun acc t ->
          Ir.BinOp { op = Ir.Add; left = acc; right = t }
        ) (List.hd terms) (List.tl terms)
      in
      (match normalize_expr add_chain with
       | Ir.PopSum _ as collapsed -> collapsed
       | _ -> Ir.Reduce terms))
  | EFuncCall ("date", args) ->
    let date_str = match args with
      | [("", EIdent (s, _))] -> s
      | _ ->
        Diagnostics.error ctx.diags ~code:"E220" ~loc:Diagnostics.no_loc
          ~message:"date() expects a single quoted string argument, e.g. date(\"2020-01-01\")"
          ();
        ""
    in
    (match ctx.origin with
     | Some origin_str ->
       (* Validate the date string explicitly so an out-of-range or
          malformed date gets the named E223, not the generic E220 and not
          a silent `0.0` shift. The origin was validated up front, so the
          only remaining failure source here is `date_str`. *)
       (match parse_iso_date date_str with
        | Error msg ->
          Diagnostics.error ctx.diags ~code:"E223" ~loc:Diagnostics.no_loc
            ~message:msg
            ~hint:"date() takes a calendar date YYYY-MM-DD with month \
                   01..12 and a day valid for that month (leap-aware)"
            ();
          Ir.Const 0.0
        | Ok _ ->
          (try Ir.Const (parse_date_to_float origin_str date_str ctx.time_unit)
           with
           | Failure msg ->
             Diagnostics.error ctx.diags ~code:"E223" ~loc:Diagnostics.no_loc
               ~message:msg ();
             Ir.Const 0.0
           | Invalid_argument _ ->
             (* `parse_date_to_float` raises `Invalid_argument` when
                `time_unit` is not a time unit (`'count` / `'ratio`). From
                the DSL that does not happen: [checked_time_unit] reports such
                a `time_unit` as E228 and recovers to ['Days]. The arm turns
                an escaped exception into a diagnostic should a caller pass
                another unit. *)
             Diagnostics.error ctx.diags ~code:"E223" ~loc:Diagnostics.no_loc
               ~message:(Printf.sprintf
                 "date(\"%s\") cannot be converted: `time_unit = '%s` is a \
                  dimensionless unit, so a calendar date has no day offset \
                  from `origin`"
                 date_str (unit_lit_to_string ctx.time_unit))
               ~hint:"declare a calendar `time_unit` ('days, 'weeks) to use \
                      date() literals, or write a bare numeric time instead"
               ();
             Ir.Const 0.0))
     | None ->
       Diagnostics.error ctx.diags ~code:"E220" ~loc:Diagnostics.no_loc
         ~message:"date() requires a top-level origin declaration, e.g. origin = date(\"2020-01-01\")"
         ();
       Ir.Const 0.0)
  | EFuncCall (("add_calendar_months" | "add_calendar_years") as fname, args) ->
    (* Expander-only calendar arithmetic primitives. Materializes at
       compile time to `Ir.Const` (time from origin, in `time_unit` units);
       has no runtime IR node. *)
    (match args with
     | [("", d_expr); ("", n_expr)] ->
       (* Anchored-mode gate: calendar stepping requires `origin`. *)
       (match ctx.origin with
        | None ->
          Diagnostics.error ctx.diags
            ~code:"E327" ~loc:Diagnostics.no_loc
            ~message:(Printf.sprintf
              "`%s` requires an anchored model (calendar stepping is \
               only meaningful with a calendar origin)" fname)
            ~hint:"add `origin = date(\"YYYY-MM-DD\")` at the top of \
                   the file, or use an exact-day duration like `30 'days`"
            ();
          Ir.Const 0.0
        | Some origin_str ->
          (* n must be a compile-time integer. *)
          (match try_eval_const_int n_expr with
           | None ->
             Diagnostics.error ctx.diags
               ~code:"E328" ~loc:Diagnostics.no_loc
               ~message:(Printf.sprintf
                 "%s: second argument must be a compile-time integer \
                  (number of calendar %s to add)" fname
                 (if fname = "add_calendar_months" then "months" else "years"))
               ~hint:"example: add_calendar_months(date(\"2020-01-01\"), 6)"
               ();
             Ir.Const 0.0
           | Some n ->
             (* W327 — literal round-trip composition. Fires before
                the inner is itself evaluated, so the warning lands
                even if the inner shape is legal. *)
             if detect_round_trip ~primitive_name:fname ~outer_n:n ~inner:d_expr
             then
               Diagnostics.warning ctx.diags
                 ~code:"W327" ~loc:Diagnostics.no_loc
                 ~message:(Printf.sprintf
                   "%s round-trip composition: %s(%s(d, %d), %d) is \
                    not in general equal to d — month-end clamping is \
                    non-invertible"
                   fname fname fname (-n) n)
                 ~hint:"month-end clamping is non-invertible: \
                        add_calendar_months(date(\"2020-01-31\"), 1) \
                        = date(\"2020-02-29\"), then (..., -1) = \
                        date(\"2020-01-29\"), not date(\"2020-01-31\")"
                 ();
             (* Const-evaluate the date argument. *)
             (match try_eval_const_instant_ymd ctx d_expr with
              | Ok ymd ->
                let ymd' =
                  if fname = "add_calendar_months"
                  then add_calendar_months_ymd ymd n
                  else add_calendar_years_ymd ymd n
                in
                let iso = format_iso_date ymd' in
                (try Ir.Const (parse_date_to_float origin_str iso ctx.time_unit)
                 with Failure msg ->
                   Diagnostics.error ctx.diags
                     ~code:"E328" ~loc:Diagnostics.no_loc
                     ~message:msg ();
                   Ir.Const 0.0)
              | Error "_unanchored" ->
                (* Inner `origin` reference in unanchored mode. The outer
                   `ctx.origin` match above has already taken the anchored
                   branch, so this arm is not reached. *)
                Ir.Const 0.0
              | Error msg ->
                Diagnostics.error ctx.diags
                  ~code:"E328" ~loc:Diagnostics.no_loc
                  ~message:(Printf.sprintf "%s: %s" fname msg)
                  ~hint:"the first argument must be `date(\"...\")`, \
                         `origin`, or a nested \
                         `add_calendar_months`/`add_calendar_years` call"
                  ();
                Ir.Const 0.0)))
     | _ ->
       Diagnostics.error ctx.diags
         ~code:"E328" ~loc:Diagnostics.no_loc
         ~message:(Printf.sprintf
           "%s expects two positional arguments: a date and an integer" fname)
         ~hint:(Printf.sprintf "example: %s(date(\"2020-01-01\"), 6)" fname)
         ();
       Ir.Const 0.0)
  | EFuncCall ("date_range", _) ->
    (* `date_range` produces an `Instant[]`. It is only legal in
       list-consuming positions (table values, intervention/event
       `at = [...]`, periodic-forcing `on = [...]`); those sites
       splice the expansion via [expand_date_range_to_consts]. A
       call that reaches the scalar `resolve_expr` path is in the
       wrong context. *)
    Diagnostics.error ctx.diags
      ~code:"E270" ~loc:Diagnostics.no_loc
      ~message:"`date_range(...)` produces a list and is only valid in \
                a list-consuming position"
      ~hint:"use date_range inside `at = [...]`, `on = [...]`, or a \
             table value — not in a scalar expression"
      ();
    Ir.Const 0.0
  | EFuncCall ("unchecked_dim", args) ->
    (* Per-expression dimensional escape. Grammar:
         unchecked_dim(<expr>, dim = <name>, reason = "why")
       where <name> is one of: dimensionless, population, time, rate,
       population_rate, per_population. Compiles to `Ir.UncheckedDim`
       with the inner expression resolved recursively and the asserted
       (P, T) dimension packed from the name. The dim-checker uses
       the declared dim and does not unify the inner expression's dim,
       which is what makes it an escape. *)
    let dim_of_name n = match n with
      | "dimensionless"    -> Some (0, 0)
      | "population"       -> Some (1, 0)
      | "time"             -> Some (0, 1)
      | "rate"             -> Some (0, -1)
      | "population_rate"  -> Some (1, -1)
      | "per_population"   -> Some (-1, 0)
      | _ -> None
    in
    let get_kw k = List.assoc_opt k args in
    let positional = List.filter_map (fun (k, e) -> if k = "" then Some e else None) args in
    let inner_expr = match positional with
      | [e] -> e
      | _ ->
        Diagnostics.error ctx.diags ~code:"E240"
          ~loc:Diagnostics.no_loc
          ~message:"unchecked_dim takes exactly one positional argument"
          ~hint:"usage: unchecked_dim(expr, dim = <name>, reason = \"...\")" ();
        EConst 0.0
    in
    let dim_name = match get_kw "dim" with
      | Some (EIdent (n, _)) -> n
      | Some _ | None ->
        Diagnostics.error ctx.diags ~code:"E240"
          ~loc:Diagnostics.no_loc
          ~message:"unchecked_dim requires `dim = <name>` keyword argument"
          ~detail:"Domain names: dimensionless, population, time, rate, population_rate, per_population."
          ~hint:"example: unchecked_dim((I + iota)^alpha, dim = population, reason = \"He et al. 2010 α-mixing\")"
          ();
        "dimensionless"
    in
    let (dim_p, dim_t) = match dim_of_name dim_name with
      | Some pair -> pair
      | None ->
        Diagnostics.error ctx.diags ~code:"E240"
          ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf "unchecked_dim: unknown dim name '%s'" dim_name)
          ~detail:"Valid: dimensionless, population, time, rate, population_rate, per_population."
          ();
        (0, 0)
    in
    let reason = match get_kw "reason" with
      | Some (EIdent (s, _)) -> s
      | Some _ | None ->
        Diagnostics.error ctx.diags ~code:"E240"
          ~loc:Diagnostics.no_loc
          ~message:"unchecked_dim requires `reason = \"...\"` string kwarg"
          ~detail:"A string documenting why the dimensional assertion is legitimate. \
                   Escape hatches must be justified at the call site; see \
                   docs/dev/proposals/notes/unchecked-dim-escape.md."
          ~hint:"reason = \"He et al. 2010 α-mixing exponent\""
          ();
        "<no reason given>"
    in
    Ir.UncheckedDim {
      Ir.inner  = resolve_expr ctx env inner_expr;
      Ir.dim_p; Ir.dim_t; Ir.reason;
    }
  | EFuncCall (("observed" | "sum_observed") as fname, _) ->
    (* observed()/sum_observed() read policy-visible surveillance history and
       are valid only inside a reactive trigger predicate (lowered by
       `lower_obs_quantity`, never through `resolve_expr`). Reaching here
       means one appeared in a rate, binding or other model expression, which
       gets a targeted message rather than the generic unknown-function
       error. *)
    Diagnostics.error ctx.diags ~code:"E278" ~loc:Diagnostics.no_loc
      ~message:(Printf.sprintf
        "'%s(...)' is only valid inside a reactive trigger predicate \
         (reactive_interventions { ... when %s(...) ... })" fname fname)
      ~hint:"trigger inputs read observed data, not latent model state — they \
             cannot appear in a transition rate or other model expression"
      ();
    Ir.Const 0.0
  | EFuncCall (name, _) when is_temporal_reduction_name name ->
    (* Temporal reductions fold a whole trajectory and are valid only inside a
       `quantities { }` block (lowered by the quantity classifier, never
       through resolve_expr). Reaching here means one appeared in a rate,
       binding or other per-instant expression. (max/min are exempt: they are
       binary operators everywhere.) *)
    Diagnostics.error ctx.diags ~code:"E290" ~loc:Diagnostics.no_loc
      ~message:(Printf.sprintf
        "'%s(...)' is a temporal reduction, valid only inside a `quantities { }` block"
        name)
      ~hint:"a temporal reduction (final, max, time_of_max, integral, …) folds a \
             whole trajectory; it has no meaning in a rate or other per-instant \
             expression"
      ();
    Ir.Const 0.0
  | EFuncCall (fname, args) ->
    (* Built-in math functions → Ir.UnOp *)
    let builtin_un_op = match fname with
      | "exp" -> Some Ir.Exp | "log" -> Some Ir.Log | "sqrt" -> Some Ir.Sqrt
      | "abs" -> Some Ir.Abs | "floor" -> Some Ir.Floor | "ceil" -> Some Ir.Ceil
      | "sin" -> Some Ir.Sin | "cos" -> Some Ir.Cos | "tanh" -> Some Ir.Tanh
      | _ -> None in
    if Option.is_some builtin_un_op then begin
      let op = Option.get builtin_un_op in
      match args with
      | [("", arg)] -> Ir.UnOp { op; arg = resolve_expr ctx env arg }
      | _ ->
        Diagnostics.error ctx.diags ~code:"E120" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf "built-in function '%s' takes exactly one argument" fname)
          ~hint:(Printf.sprintf "usage: %s(expr)" fname) ();
        Ir.Const 0.0
    end
    else if fname = "mod" then begin
      match args with
      | [("", a); ("", b)] ->
        Ir.BinOp { op = Ir.Mod; left = resolve_expr ctx env a; right = resolve_expr ctx env b }
      | _ ->
        Diagnostics.error ctx.diags ~code:"E120" ~loc:Diagnostics.no_loc
          ~message:"built-in function 'mod' takes exactly two arguments"
          ~hint:"usage: mod(a, b)" ();
        Ir.Const 0.0
    end
    else if fname = "min" || fname = "max" then begin
      (* Binary min/max -> Ir.BinOp Min/Max. Dimcheck gives them the
         same-dimension rule of Add and Sub, and autodiff differentiates the
         active branch (a subgradient). *)
      let op = if fname = "min" then Ir.Min else Ir.Max in
      match args with
      | [("", a); ("", b)] ->
        Ir.BinOp { op; left = resolve_expr ctx env a; right = resolve_expr ctx env b }
      | _ ->
        Diagnostics.error ctx.diags ~code:"E120" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf "built-in function '%s' takes exactly two arguments" fname)
          ~hint:(Printf.sprintf "usage: %s(a, b)" fname) ();
        Ir.Const 0.0
    end
    else if Hashtbl.mem ctx.func_tbl fname
    then begin
      let ok = match args with
        | [] -> true                                       (* bare: seasonal *)
        | [("", EIdent ("t", _))] -> true                  (* explicit: seasonal(t) *)
        | _ -> false
      in
      if not ok then
        Diagnostics.error ctx.diags ~code:"E120" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf "forcing function '%s' takes no arguments, or (t) for the current simulation time" fname)
          ~hint:(Printf.sprintf "write '%s' or '%s(t)'" fname fname) ();
      Ir.TimeFunc fname
    end
    else if fname = "prevalence" then begin
      (* The one call a projection accepts whole, reaching an expression
         position: a likelihood argument, a `let`, a rate. A projection that
         merely contains it is reported, located and with its rewrite, by
         [check_observation_surface] and never resolved. *)
      Diagnostics.error ctx.diags ~code:"E100" ~loc:Diagnostics.no_loc
        ~message:"`prevalence(...)` is accepted only as a whole projection, \
                  `projected = prevalence(of = ..., among = ...)`, not inside \
                  an expression"
        ~hint:"write the proportion as a division — `rho * I / N` for \
               `rho * prevalence(of = I, among = N)` — or keep `projected = \
               prevalence(of = I, among = N)` and use `projected` here" ();
      Ir.Const 0.0
    end
    else begin
      Diagnostics.error ctx.diags ~code:"E100" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "undeclared function '%s'" fname)
        ~hint:"check spelling, or add a declaration in forcing { }" ();
      Ir.Const 0.0
    end
  | EList _     ->
    (* List literals are only valid as table values, scheduled `at = [...]`
       times, or periodic `on = [...]` specs; they have no meaning in a
       scalar rate expression. Returning Const 0.0 without the diagnostic
       would give a list in the wrong context `rate = 0` silently. *)
    Diagnostics.error ctx.diags ~code:"E270" ~loc:Diagnostics.no_loc
      ~message:"list literal not allowed in a scalar expression"
      ~hint:"lists are valid as: table values, `at = [...]` times, \
             or `on = [...]` periodic specs"
      ();
    Ir.Const 0.0
  | ERange _    ->
    Diagnostics.error ctx.diags ~code:"E271" ~loc:Diagnostics.no_loc
      ~message:"range expression not allowed in a scalar expression"
      ~hint:"ranges are only valid inside `periodic on = [...]`"
      ();
    Ir.Const 0.0
  | EObsAccess (stream, l) ->
    (* `observations.<stream>` reads the simulated observation series and is
       valid only inside a `quantities { }` block (the quantity classifier
       lowers it to Ir.QSObservation, never through resolve_expr). Reaching
       here means one appeared in a rate, binding or other per-instant
       expression. *)
    Diagnostics.error ctx.diags ~code:"E290" ~loc:(diag_loc_of_ast_ctx ctx l)
      ~message:(Printf.sprintf
        "observations.%s is only valid in a quantities block" stream)
      ~hint:"the simulated observation series has no value in a rate or other \
             per-instant expression; reduce it inside `quantities { }`"
      ();
    Ir.Const 0.0
  | ERunMember r ->
    (* A run-rooted `<run>.<ns>.<member>` reference is a contrast operand, valid
       only inside a `contrasts { }` body (where a dedicated resolver lowers it
       to Ir.CRunMember). Reaching resolve_expr means it appeared in a rate /
       binding / init / other per-instant expression. (`E293` covers the
       distinct case of one written inside a `quantities { }` recipe.) *)
    let ns = (match r.ns with NsQuantities -> "quantities" | NsObservations -> "observations") in
    Diagnostics.error ctx.diags ~code:"E292" ~loc:(diag_loc_of_ast_ctx ctx r.loc)
      ~message:(Printf.sprintf
        "`%s.%s.%s` is a contrast operand, only valid inside a `contrasts { }` block"
        r.run ns r.member)
      ~hint:"a run-rooted reference has no value in a rate or other per-instant \
             expression; use it as an operand in a `contrasts { }` entry"
      ();
    Ir.Const 0.0
  | ESumStages (_, comp, _, l) ->
    Diagnostics.error ctx.diags ~code:"E001" ~loc:(diag_loc_of_ast_ctx ctx l)
      ~message:(Printf.sprintf
        "internal error: a sum over `stages(%s)` reached name resolution" comp)
      ~hint:"this is a compiler bug — the stage lowering should have replaced \
             it; please report it"
      ();
    Ir.Const 0.0

and resolve_ident_name ctx name ~loc =
  match classify_name ctx ~obs_aux_cols:ctx.obs_aux_cols
          ~obs_flow_bindings:ctx.obs_flow_bindings
          ~obs_indexed_flow_bindings:ctx.obs_indexed_flow_bindings
          ~suppress_hoist:ctx.suppress_hoist name with
  (* Per-observation aux data column (§3): inside a likelihood, a declared
     value-column name (other than the scored outcome) is a reference to that
     observation's auxiliary data — e.g. the binomial denominator `n = tested`.
     It is resolved by name by the Rust binder, not by model name resolution.
     A column name that also collides with a compartment/parameter/let/forcing
     is a hard error naming both (§3.1) rather than a silent re-bind. *)
  | Name_obs_column ->
    if Hashtbl.mem ctx.expanded_comp_tbl name
       || Hashtbl.mem ctx.comp_tbl name
       || Hashtbl.mem ctx.scalar_param_tbl name
       || is_expanded_indexed_param_name ctx name
       || Hashtbl.mem ctx.let_tbl name
       || Hashtbl.mem ctx.func_tbl name
       || Hashtbl.mem ctx.noise_tbl name
       || Hashtbl.mem ctx.expanded_noise_tbl name
    then
      Diagnostics.error ctx.diags
        ~code:"E279"
        ~loc
        ~message:(Printf.sprintf
          "observation column '%s' collides with a model name (compartment / \
           parameter / let / forcing of the same name)" name)
        ~hint:"rename the data column (upstream) or the model declaration so \
               the likelihood reference is unambiguous"
        ();
    Ir.ObsColumnRef name
  | Name_obs_flow -> Ir.ObsFlowRef name
  | Name_obs_flow_indexed_bare axes ->
    ignore (check_index_arity ctx ~loc ~axes ~kind:"flow binding" ~name
              ~declared:(List.length axes) ~provided:0 ());
    Ir.Const 0.0
  | Name_compartment_cell -> Ir.Pop name
  | Name_compartment ->
    let expansions = expand_compartment_name ctx name in
    if List.length expansions = 1 then Ir.Pop (List.hd expansions)
    else Ir.PopSum expansions
  | Name_param | Name_param_cell -> Ir.Param name
  (* A `let` on a definition cycle is not inlined: inlining would recurse
     without bound (E201 already emitted by [check_let_cycles]). *)
  | Name_let_cyclic -> Ir.Const 0.0
  | Name_let_indexed_bare lb ->
    (* An indexed or shaped `let` referenced bare. Inlining its body here
       would leave every binder unbound, so the body's own indexed references
       would mangle the binder into the name: `let N[a in age] = S[a] + I[a] +
       R[a]` used as bare `N` would produce

         error[E100]: undeclared name 'I_a'   (and 'R_a', and 'S_a')

       three errors, none naming the mistake, all naming identifiers the user
       never wrote, with the caret on a `let` line that is correct. The arity
       is reported at the use instead, which is where the mistake is.

       An index binder over an undeclared dimension (`[a in aeg]`) has the
       same mangled-name symptom from a different trigger, and is reported at
       its own site. *)
    let axes = match lb.lshape with
      | Some shape -> shape
      | None       -> dims_of_index_bindings lb.lindices
    in
    ignore (check_index_arity ctx ~loc ~axes ~kind:"let binding" ~name
              ~declared:(List.length axes) ~provided:0 ());
    Ir.Const 0.0  (* placeholder — keep collecting diagnostics this pass *)
  | Name_let_const _ ->
    (* A model constant: a reference into `constants`, so dimcheck sees the
       declared kind and no gradient takes it for a parameter. *)
    Ir.ConstRef name
  | Name_let_hoisted lb ->
    (* A state-only scalar let (e.g. a mixed-compartment total) is extracted
       into a shared binding once instead of inlined per use. *)
    register_hoisted_binding ctx name
      (fun () -> note_typed_let ctx lb (normalize_expr (resolve_expr ctx [] lb.lbody)))
  | Name_let_inlined lb ->
    note_typed_let ctx lb (normalize_expr (resolve_expr ctx [] lb.lbody))
  | Name_derived_cyclic -> Ir.Const 0.0
  | Name_derived_hoisted dc ->
    register_hoisted_binding ctx dc.dcname
      (fun () -> normalize_expr (resolve_expr ctx [] dc.dcexpr))
  | Name_derived_inlined dc ->
    normalize_expr (resolve_expr ctx [] dc.dcexpr)
  | Name_forcing -> Ir.TimeFunc name
  | Name_noise ->
    Diagnostics.error ctx.diags ~code:"E389" ~loc
      ~message:(Printf.sprintf
        "noise driver '%s' cannot be used as an ordinary expression value" name)
      ~hint:(Printf.sprintf
        "a declared noise driver can only be passed to `overdispersed(rate, noise = %s)`"
        name)
      ();
    Ir.Const 0.0
  | Name_time -> Ir.Time
  | Name_dt ->
    (* Runtime integrator step. Has dimension T (same as `t`); the runtime
       reads the step the simulator is taking. *)
    Ir.Dt
  | Name_projected ->
    (* Special keyword in likelihood expressions: refers to the observation projection output. *)
    Ir.Projected
  | Name_pi ->
    (* Mathematical constant, resolved to Ir.Const at expand time. *)
    Ir.Const Float.pi
  | Name_e -> Ir.Const (Float.exp 1.0)
  | Name_origin ->
    (* `origin` as a referenceable identifier. Resolves to the t=0 point in
       anchored mode (origin is the zero); in unanchored mode, E327 points the
       user at adding an `origin = date(...)` declaration. *)
    (match ctx.origin with
     | Some _ -> Ir.Const 0.0
     | None ->
       Diagnostics.error ctx.diags
         ~code:"E327"
         ~loc
         ~message:"`origin` is not defined — model is unanchored"
         ~hint:"add `origin = date(\"YYYY-MM-DD\")` at the top of the file, \
                or use an explicit numeric/duration value here"
         ();
       Ir.Const 0.0)
  | Name_unresolved ->
    (match find_table_decl ctx name with
     | Some td when td.tcell = TCellList ->
       Diagnostics.error ctx.diags ~code:"E385" ~loc
         ~message:(Printf.sprintf
           "table '%s' is a list (`%s[]`) and cannot be used as a scalar value in an expression"
           name (table_kind_label td.tkind))
         ~hint:(Printf.sprintf "hand a list whole to a schedule (`at %s`)" name) ();
       Ir.Const 0.0
     | Some td ->
       Diagnostics.error ctx.diags ~code:"E202" ~loc
         ~message:(Printf.sprintf
           "table '%s' expects %d %s but was used without indices"
           name (List.length td.taxes)
           (if List.length td.taxes = 1 then "index" else "indices"))
         ~hint:(Printf.sprintf "index it by its axes: [%s]"
                  (String.concat ", " (List.map (fun a -> a.ta_label) td.taxes))) ();
       Ir.Const 0.0
     | None ->
       Diagnostics.error ctx.diags
         ~code:"E100"
         ~loc
         ~message:(Printf.sprintf "undeclared name '%s'" name)
         ~hint:"check spelling, or add a declaration in compartments/parameters/let/tables"
         ();
       Ir.Const 0.0)  (* placeholder — compilation continues to collect more errors *)

(* ── Stoichiometry ────────────────────────────────────────────────────────── *)

(** Resolves one endpoint of the transition [tr], under the binder values
    [env], to its expanded compartment name. A stratified compartment named
    without indices is not one expanded compartment: that is E377, located at
    the transition and naming it, with the expansions in the hint, and the bare
    name is returned so the caller can report further mistakes before the
    compile fails. *)
let resolve_stoich_ref ctx (tr : transition_decl) env (cname, items) =
  let loc = diag_loc_of_ast_ctx ctx tr.trloc in
  let base = match List.assoc_opt cname env with Some n -> n | None -> cname in
  let items = resolve_index_order ctx ~loc
                ~what:(Printf.sprintf "compartment '%s'" base)
                ~dims:(comp_dims ctx base) items in
  let idx_vals = List.map (index_item_to_str env) items in
  if idx_vals = [] then begin
    let expansions = expand_compartment_name ctx base in
    match expansions with
    | [single] -> single
    | [] -> base  (* unknown compartment — caught downstream by Validate *)
    | many ->
      Diagnostics.error ctx.diags
        ~code:"E377"
        ~loc
        ~message:(Printf.sprintf
          "transition '%s': compartment '%s' is stratified but used without \
           indices in stoichiometry" tr.trname base)
        ~hint:(Printf.sprintf
          "pick an expansion or index the transition: %s"
          (String.concat ", " many))
        ();
      base
  end else
    String.concat "_" (base :: idx_vals)

(* ── Origin kind inference ───────────────────────────────────────────────── *)

let contains_pop_other_than expr src_name =
  let found = ref false in
  let rec walk = function
    | Ir.Pop n          -> if n <> src_name then found := true
    | Ir.PopSum ns      -> if List.exists (fun n -> n <> src_name) ns then found := true
    | Ir.BinOp b        -> walk b.left; walk b.right
    | Ir.UnOp u         -> walk u.arg
    | Ir.Cond c         -> walk c.pred; walk c.then_; walk c.else_
    | Ir.TableLookup (_, idxs) -> List.iter walk idxs
    | _                 -> ()
  in
  walk expr; !found

let infer_origin_kind src_opt dst_opt rate =
  match src_opt, dst_opt with
  | None,      _       -> "inflow"
  | _,         None    -> "outflow"
  | Some src,  Some _  ->
    if contains_pop_other_than rate src then "transmission"
    else "intrinsic"

(* ── Cartesian product of index bindings ─────────────────────────────────── *)

(** The dimensions named by a declaration's index binders that are not
    declared dimensions. If [cartesian_product] dropped such an axis, the
    declaration would expand as if it were unindexed, the binder would never
    be bound, and the body's `S[a]` would mangle to the literal `S_a`:

      infection[a in aeg] : S[a] --> I[a] @ beta * S[a] * I[a]
      → error[E100]: undeclared name 'I_a'
        error[E100]: undeclared name 'S_a'

    two diagnostics, neither naming the typo, both naming identifiers the user
    never wrote and cannot act on.

    Checked in [cartesian_product] because the constructs that carry index
    binders and expand into instances (transitions, init entries,
    observations, interventions, events, forcings, reactive interventions,
    quantities) enumerate their bindings through it.
    Returning no instantiations replaces the E100s rather than joining them:
    the body is never resolved, so nothing mangles. The `sum` binder in
    [resolve_expr] does the same.

    Keys on "not declared" ([dim_values … = None]), never on "no levels": a
    declared axis that has no levels drops out of the product. *)
let undeclared_binder_dims ctx ibs =
  List.filter_map (fun ib ->
    match ib with
    | IBind (_, d) | IConsec (_, _, d) ->
      if dim_values ctx d = None then Some d else None
    | IComp _ | IStages _ -> None) ibs

let cartesian_product ?(loc = Diagnostics.no_loc) ibs ctx =
  match undeclared_binder_dims ctx ibs with
  | (_ :: _) as bad ->
    List.iter (fun d ->
      if is_list_table ctx d then
        Diagnostics.error ctx.diags
          ~code:"E385" ~loc
          ~message:(Printf.sprintf
            "table '%s' is a list, not a dimension; a family cannot bind `[… in %s]` over a list"
            d d)
          ~hint:(Printf.sprintf
            "a list's length may come from run-time data and cannot determine model structure; \
             pass the list whole to a schedule (`at %s`) instead" d)
          ()
      else
      Diagnostics.error ctx.diags
        ~code:"E263" ~loc
        ~message:(Printf.sprintf "'%s' is not a declared dimension" d)
        ~hint:(Printf.sprintf
          "the index binder `… in %s` needs a dimension; declare it in \
           `dimensions { %s = [...] }`, or correct the name — declared \
           dimensions: %s"
          d d
          (match Domain_registry.names ctx.domains with
           | [] -> "(none)"
           | ds -> String.concat ", " ds))
        ()) bad;
    []   (* no instantiations: the body is never resolved, so nothing mangles *)
  | [] ->
  let axes = List.filter_map (fun ib ->
    match ib with
    | IBind (v, d) ->
      let vals = dim_levels_or_empty ctx d in
      if vals = [] then None
      else Some (List.map (fun vv -> [(v, vv)]) vals)
    | IConsec (v, vn, d) ->
      (match Domain_registry.find_by_name ctx.domains d with
       | None -> None
       | Some info ->
         match Domain_registry.as_ordered ~allow_unordered:true ctx.domains info.id
                 ~use:loc ~use_construct:(Printf.sprintf "consecutive(%s)" d) with
         | Error diag ->
           Diagnostics.emit ctx.diags diag;
           None
         | Ok od ->
           let pairs =
             Domain_registry.adjacent_pairs od
             |> List.map (fun (a, b) ->
                  [ (v, Domain_registry.level_label ctx.domains a);
                    (vn, Domain_registry.level_label ctx.domains b) ])
           in
           if pairs = [] then None else Some pairs)
    | IStages _ -> None   (* replaced by [lower_stage_forms] *)
    | IComp v ->
      (* Iterate over all base compartment names (Integer kind only) *)
      let names = List.filter_map (fun cd ->
        match cd.ckind with
        | Integer -> Some cd.cname
        | Real    -> None
      ) ctx.comp_decls in
      if names = [] then None
      else Some (List.map (fun n -> [(v, n)]) names)
  ) ibs in
  if axes = [] then [[]]
  else begin
    let rec cart = function
      | [] -> [[]]
      | ax :: rest ->
        let tails = cart rest in
        List.concat_map (fun binds ->
          List.map (fun tail -> binds @ tail) tails
        ) ax
    in
    cart axes
  end

(* ── Transition name helpers ─────────────────────────────────────────────── *)

(** Extract the name-suffix parts from index bindings in order.
    For IBind/IComp use the bound variable's value; for IConsec use only
    the first variable's value (not a_next). *)
let name_parts_from_bindings ibs env =
  List.filter_map (fun ib ->
    match ib with
    | IBind (v, _)      -> List.assoc_opt v env
    | IConsec (v, _, _) -> List.assoc_opt v env
    | IComp v | IStages (v, _)           -> List.assoc_opt v env
  ) ibs

(** Structured (dimension, level) selector for one expanded leaf — the by-name
    routing key shared by stratified observations (§4.2) and generated
    quantities. Parallels [name_parts_from_bindings] but keeps the dimension
    name alongside the level. Only [IBind]/[IConsec] carry a dimension; [IComp]
    (iterate over compartments) contributes no stratum pair. An unstratified
    binding list yields []. *)
let stratum_of_bindings ibs env : (string * string) list =
  List.filter_map (fun ib ->
    match ib with
    | IBind (v, d) | IConsec (v, _, d) ->
      (match List.assoc_opt v env with
       | Some level -> Some (d, level)
       | None -> None)
    | IComp _ | IStages _ -> None
  ) ibs

(** Transition-name expander — the incidence analogue of
    [expand_compartment_name]. Given a base transition name, return all
    fully-expanded IR transition names that base produces, in emission
    order, or [None] if no declared transition has that base name.

    The naming logic mirrors [emit_one] in [expand_transitions_counted]
    exactly: one name per index combo that survives the `where` guard,
    suffixed by [name_parts_from_bindings], with a per-branch suffix for
    [DstBranch] destinations. Keeping these two in lockstep is what makes
    `incidence(<stratified family>)` expand to an Add-fold over names that
    actually exist post-expansion (spec §25.4). *)
let expand_transition_name ctx tname : string list option =
  match List.find_opt (fun tr -> tr.trname = tname) ctx.transitions with
  | None -> None
  | Some tr ->
    let combos =
      cartesian_product ~loc:(diag_loc_of_ast_ctx ctx tr.trloc) tr.trindices ctx in
    let names =
      List.concat_map (fun env ->
        let pass_guard = match tr.trguard with
          | None   -> true
          | Some g -> eval_guard ctx env g
        in
        if not pass_guard then []
        else begin
          let parts = name_parts_from_bindings tr.trindices env in
          let base_name =
            if parts = [] then tr.trname
            else tr.trname ^ "_" ^ String.concat "_" parts
          in
          match tr.trdst with
          | DstSum _ -> [base_name]
          | DstBranch branches ->
            List.map (fun ((dst_ref, _weight) : (Ast.stoich_ref * Ast.expr)) ->
              let (dst_base, _idx) = dst_ref in
              base_name ^ "_" ^ dst_base
            ) branches
        end
      ) combos
    in
    Some names

(** Validate that every identifier in a guard is a loop variable or a
    dimension level. A parameter or compartment cannot be compared at compile
    time, and any other name is a misspelling: left alone it is compared as a
    string that equals no level, so `where b != adlut` is always true and
    `where a == chld` never is. Emits E217 for each bad identifier found. *)
let check_guard_compile_time ?(loc = Diagnostics.no_loc)
    ?(advice = "use it in the rate expression instead") ctx decl_name loop_vars guard =
  let all_dim_levels = Domain_registry.all_level_names ctx.domains in
  let param_names = List.filter_map (function
    | PScalar  p -> Some p.pname
    | PIndexed p -> Some p.pname
  ) ctx.param_decls in
  let comp_names = List.map (fun c -> c.cname) ctx.comp_decls in
  let check_ident ident =
    if List.mem ident loop_vars || List.mem ident all_dim_levels then ()
    else if List.mem ident param_names then
      Diagnostics.error ctx.diags
        ~code:"E217" ~loc
        ~message:(Printf.sprintf
          "%s: where guard references '%s', which is a parameter; %s"
          decl_name ident advice) ()
    else if List.mem ident comp_names then
      Diagnostics.error ctx.diags
        ~code:"E217" ~loc
        ~message:(Printf.sprintf
          "%s: where guard references '%s', which is a compartment; %s"
          decl_name ident advice) ()
    else
      Diagnostics.error ctx.diags
        ~code:"E217" ~loc
        ~message:(Printf.sprintf
          "%s: where guard references '%s', which is neither one of this \
           declaration's index variables nor a level of any dimension"
          decl_name ident)
        ~hint:"a guard compares index variables with each other or with a \
               dimension level; check the spelling of the level name" ()
  in
  let rec walk = function
    | GEq (a, b) | GNeq (a, b) -> check_ident a; check_ident b
    | GTab (_, idxs, _, _) -> List.iter check_ident idxs
    | GAnd (g1, g2) | GOr (g1, g2) -> walk g1; walk g2
  in
  walk guard

let loop_vars_of_indices indices =
  List.concat_map (function
    | IBind (v, _)       -> [v]
    | IConsec (v, vn, _) -> [v; vn]
    | IComp v | IStages (v, _)            -> [v]
  ) indices

let count_errors ctx =
  List.length (List.filter (fun (d : Diagnostics.diagnostic) ->
    d.Diagnostics.severity = Diagnostics.Error) ctx.diags.Diagnostics.diags)

let render_index_binding = function
  | IBind (v, d)       -> Printf.sprintf "%s in %s" v d
  | IComp v            -> Printf.sprintf "%s in compartments" v
  | IStages (v, c)     -> Printf.sprintf "%s in stages(%s)" v c
  | IConsec (v, vn, d) -> Printf.sprintf "(%s, %s) in consecutive(%s)" v vn d

let family_head family indices =
  Printf.sprintf "%s[%s]" family
    (String.concat ", " (List.map render_index_binding indices))

(** The shared detection behind every "a family's members must differ"
    check (E421 for effect families, E422 for transition families). [members] pairs each expanded member with
    the binding environment that produced it; [key] projects the part of a
    member that determines what it does, leaving out its name. Returns the first
    group of two or more members with equal keys, and the binders whose levels
    differ between two of them (the binders that fail to distinguish the
    members), or [None].

    Equality is [compare] on the resolved IR, so a NaN compares equal to
    itself. Skipped for an unindexed declaration, and when the family's
    expansion already reported an error ([errors_before] is the error count
    before it began): a part that failed to resolve lowers to nothing, which
    would make every member look identical and add a second diagnostic for one
    mistake. Each caller keeps its own message, because what "the same" means
    to the modeller differs by construct. *)
let find_identical_members ctx ~indices ~errors_before ~key
    (members : ((string * string) list * 'a) list) : ('a list * string list) option =
  if indices = [] || count_errors ctx <> errors_before then None
  else begin
    (* Sort on the key and scan neighbours: n log n comparisons rather than
       the n² of comparing every pair, which matters for a transition family
       over a large product of dimensions. [List.stable_sort] keeps
       declaration order within a group of equal keys, so the group and the
       two members whose bindings name the idle binders are reported in the
       order they were declared. *)
    let keyed = List.map (fun (env, m) -> (key m, env, m)) members in
    let sorted =
      List.stable_sort (fun (ka, _, _) (kb, _, _) -> compare ka kb) keyed in
    let rec first_dup = function
      | (ka, env_a, _) :: (((kb, env_b, _) :: _) as rest) ->
        if compare ka kb = 0 then Some (ka, env_a, env_b) else first_dup rest
      | _ -> None
    in
    match first_dup sorted with
    | None -> None
    | Some (k, env_a, env_b) ->
      let group =
        List.filter_map (fun (k', _, m) ->
            if compare k' k = 0 then Some m else None) keyed in
      let idle = List.filter (fun v ->
          List.assoc_opt v env_a <> List.assoc_opt v env_b)
          (loop_vars_of_indices indices) in
      Some (group, idle)
  end

(** E422: a transition family must expand to members that differ from one
    another. Members with the same stoichiometry, rate and draw method are the
    same flow emitted twice, so the total rate is N times what the declaration
    reads as: `inf[r in round] : S --> I @ beta * S` on unstratified S, I runs at
    2 beta S. A branching member is compared as its whole list of transitions.

    The rate is compared as [expand_transitions_counted] resolves it, before
    constant folding. A table entry is still a `table_lookup` with a per-member
    index here, so `beta * w[r] * S` gives distinct members even when two entries
    of `w` are equal — which keeps the check independent of the data. Moving it
    after table folding would refuse such a model on some data files and not on
    others; a regression test pins this. *)
let check_transition_family_distinct ctx (tr : transition_decl) ~errors_before
    (members : ((string * string) list * Ir.transition list) list) =
  let key ((_, ts) : (string * string) list * Ir.transition list) =
    List.map (fun (t : Ir.transition) ->
      (t.Ir.stoichiometry, t.Ir.rate, t.Ir.draw_method)) ts in
  let members =
    List.filter_map (fun (env, ts) ->
      if ts = [] then None else Some (env, (env, ts))) members in
  match find_identical_members ctx ~indices:tr.trindices ~errors_before ~key
          members with
  | None -> ()
  | Some (group, idle) ->
    (* One name per member, before any branch suffix. *)
    let names = List.map (fun (env, _) ->
        String.concat "_" (tr.trname :: name_parts_from_bindings tr.trindices env))
        group in
    let n = List.length group in
    let quoted = String.concat ", " (List.map (Printf.sprintf "'%s'") idle) in
    let plural = List.length idle > 1 in
    let v = match idle with v :: _ -> v | [] -> "_" in
    Diagnostics.error ctx.diags ~code:"E422"
      ~loc:(diag_loc_of_ast_ctx ctx tr.trloc)
      ~message:(Printf.sprintf
        "transition family '%s' expands to %d members (%s) with the same \
         stoichiometry and the same rate, so the flow is emitted %d times and \
         its total rate is %d× what the declaration reads as"
        (family_head tr.trname tr.trindices) n (String.concat ", " names) n n)
      ~hint:(Printf.sprintf
        "%s not distinguish the members: index a compartment by %s (e.g. \
         `S[%s] --> I[%s]`) or a parameter (e.g. `beta[%s]`), or drop %s from \
         the family's index list to emit the flow once"
        (if plural then "binders " ^ quoted ^ " do" else "binder " ^ quoted ^ " does")
        (if plural then "them" else "it") v v v
        (if plural then "them" else "it"))
      ()

(** Check every compile-time guard for E217 (non-evaluable idents).

    All four guard-carrying surfaces must be walked: [eval_guard] substitutes
    loop variables and then treats any remaining identifier as a literal string,
    so this pass is the only thing standing between a parameter/compartment name
    in a guard and a silently wrong support set. Missing a surface here means a
    model compiles while expanding the wrong instances. *)
let check_guards ctx =
  let check ~loc name indices guard =
    match guard with
    | None -> ()
    | Some g ->
      check_guard_compile_time ctx ~loc:(diag_loc_of_ast_ctx ctx loc)
        name (loop_vars_of_indices indices) g
  in
  List.iter (fun tr ->
    check ~loc:tr.trloc tr.trname tr.trindices tr.trguard
  ) ctx.transitions;
  List.iter (fun iv ->
    check ~loc:iv.ivloc iv.ivname iv.ivindices iv.ivguard
  ) ctx.interv_decls;
  List.iter (fun ev ->
    check ~loc:ev.ivloc ev.ivname ev.ivindices ev.ivguard
  ) ctx.event_decls;
  List.iter (fun rx ->
    check ~loc:rx.rxloc rx.rxname rx.rxindices rx.rxguard
  ) ctx.reactive_decls

(* ── Transition expansion ────────────────────────────────────────────────── *)

let guard_to_string g =
  let relop_str = function
    | RLt -> "<" | RLe -> "<=" | RGt -> ">" | RGe -> ">=" | REq -> "==" | RNe -> "!=" in
  let operand_str = function GoNum f -> Printf.sprintf "%g" f | GoName n -> n in
  let rec pp = function
    | GEq  (a, b) -> Printf.sprintf "%s == %s" a b
    | GNeq (a, b) -> Printf.sprintf "%s != %s" a b
    | GTab (t, idxs, op, v) ->
      Printf.sprintf "%s[%s] %s %s" t (String.concat "," idxs) (relop_str op) (operand_str v)
    | GAnd (g1, g2) -> Printf.sprintf "%s and %s" (pp g1) (pp g2)
    | GOr  (g1, g2) -> Printf.sprintf "%s or %s"  (pp g1) (pp g2)
  in
  pp g

(** An expression as camdl source, for a diagnostic that shows what the
    modeller wrote: each name bound in [subst] is replaced by its value, so
    `cmax * E[a] / (K + E[a])` under [a = pre] prints as
    `cmax * E[pre] / (K + E[pre])`. Parentheses appear only where precedence
    requires them, so a written redundant pair is not kept. *)
let written_expr_to_string ~(subst : (string * string) list) (e : expr) : string =
  let name n = Option.value ~default:n (List.assoc_opt n subst) in
  let num f = Printf.sprintf "%g" f in
  let op_prec = function
    | Pow -> 8 | Mul | Div -> 7 | Add | Sub -> 6
    | Eq | Neq | Lt | Gt | Le | Ge -> 4 in
  let op_str = function
    | Add -> "+" | Sub -> "-" | Mul -> "*" | Div -> "/" | Pow -> "^"
    | Eq -> "==" | Neq -> "!=" | Lt -> "<" | Gt -> ">" | Le -> "<=" | Ge -> ">=" in
  let fn_name = function
    | Neg -> "-" | Exp -> "exp" | Log -> "log" | Sqrt -> "sqrt" | Abs -> "abs"
    | Floor -> "floor" | Ceil -> "ceil" | Sin -> "sin" | Cos -> "cos"
    | Tanh -> "tanh" | Total -> "sum" in
  let rec at min_prec e =
    let p, s = go e in
    if p < min_prec then "(" ^ s ^ ")" else s
  and item = function
    | IPosn e | IStage e -> at 0 e
    | INamed (d, e) -> Printf.sprintf "%s = %s" d (at 0 e)
  and go = function
    | EConst f -> (10, num f)
    | EUnit (f, u) -> (10, Printf.sprintf "%s '%s" (num f) (unit_lit_to_string u))
    | EIdent (n, _) -> (10, name n)
    | EIndex (n, items, _) ->
      (10, Printf.sprintf "%s[%s]" (name n) (String.concat ", " (List.map item items)))
    | EBinOp (op, l, r) ->
      let p = op_prec op in
      (* [^] groups to the right, the others to the left *)
      let lp, rp = if op = Pow then (p + 1, p) else (p, p + 1) in
      (p, Printf.sprintf "%s %s %s" (at lp l) (op_str op) (at rp r))
    | EUnOp (Neg, a) -> (9, "-" ^ at 9 a)
    | EUnOp (op, a) -> (10, Printf.sprintf "%s(%s)" (fn_name op) (at 0 a))
    | ESum (v, d, g, body, _) ->
      (10, Printf.sprintf "sum(%s in %s%s, %s)" v d
             (match g with Some g -> " where " ^ guard_to_string g | None -> "")
             (at 0 body))
    | ESumStages (v, c, body, _) ->
      (10, Printf.sprintf "sum(%s in stages(%s), %s)" v (name c) (at 0 body))
    | ECond (c, a, b) ->
      (0, Printf.sprintf "if %s then %s else %s" (at 0 c) (at 0 a) (at 0 b))
    | EFuncCall (f, args) ->
      (10, Printf.sprintf "%s(%s)" f (String.concat ", " (List.map (fun (k, v) ->
         if k = "" then at 0 v else Printf.sprintf "%s = %s" k (at 0 v)) args)))
    | EList es -> (10, "[" ^ String.concat ", " (List.map (at 0) es) ^ "]")
    | ERange (a, b) -> (10, Printf.sprintf "%s:%s" (at 10 a) (at 10 b))
    | EObsAccess (n, _) -> (10, "observations." ^ n)
    | ERunMember { run; ns; member; loc = _ } ->
      (10, Printf.sprintf "%s.%s.%s" run
             (match ns with NsQuantities -> "quantities" | NsObservations -> "observations")
             member)
  in
  at 0 e

(* Combine signed stoichiometry entries: sum each compartment's deltas, drop any
   that net to zero (a catalyst appearing on both sides), and preserve
   first-appearance order. *)
let collapse_stoichiometry (entries : (string * int) list) : (string * int) list =
  let order = ref [] in
  let tbl = Hashtbl.create 8 in
  List.iter (fun (n, d) ->
    if not (Hashtbl.mem tbl n) then order := n :: !order;
    let prev = try Hashtbl.find tbl n with Not_found -> 0 in
    Hashtbl.replace tbl n (prev + d)
  ) entries;
  List.filter_map (fun n ->
    let d = Hashtbl.find tbl n in
    if d = 0 then None else Some (n, d)
  ) (List.rev !order)

(* The single compartment carrying the requested sign in a collapsed
   stoichiometry (negative = source, positive = destination), or [None] when
   there are zero or several — the source/dest metadata is filled only for the
   unambiguous single-source / single-dest case. *)
let sole_with_sign (stoich : (string * int) list) (sign : int) : string option =
  let matches =
    List.filter (fun (_, d) -> if sign < 0 then d < 0 else d > 0) stoich in
  match matches with
  | [(n, _)] -> Some n
  | _        -> None

(* Lineage analysis for a `#[lineage]` transition. Runs on the
   resolved/normalized IR rate so Pop names are fully qualified after
   stratification, and the source set is the expanded source compartments. A
   nonlinear use of a parent count is rejected with E601 pointing at the
   transition; a structurally-valid (empty-weights) lineage record is still
   emitted so compilation continues collecting diagnostics, while the E601
   blocks a successful compile.

   [written] is the member as written when the [via] lowering made the
   transition ({!written_source}): the refusal then names that member and
   shows its rate as written, and the copies of one member report it once. *)
let resolve_lineage (ctx : context) (tr : Ast.transition_decl)
    ?(written : Dimcheck.transition_source option)
    ~(sources : string list) ~(tr_name : string) (rate : Ir.expr) : Ir.transition_lineage option =
  if not tr.trlineage then None
  else begin
    let cls = Lineage.classify_parents ~sources rate in
    match cls.Lineage.nonlinear with
    | Some nl ->
      let name, where = match written with
        | Some src ->
          (src.member, Printf.sprintf "in its rate as written, `%s`" src.rate)
        | None ->
          (tr_name, Printf.sprintf "in the rate expression (inside %s)"
                      (Pp_expr.to_string nl.Lineage.context)) in
      let message = Printf.sprintf
          "lineage tracking on transition '%s' requires linear \
           dependence on parent compartments. Found nonlinear use \
           of '%s' %s."
          name nl.Lineage.comp where in
      if not (List.exists (fun (d : Diagnostics.diagnostic) ->
                d.code = "E601" && d.message = message) ctx.diags.diags) then
        Diagnostics.error ctx.diags
          ~code:"E601"
          ~loc:(diag_loc_of_ast_ctx ctx tr.trloc)
          ~message
          ~hint:"options: (1) rewrite the rate so the parent appears \
                 as a top-level linear factor, absorbing the \
                 nonlinearity into other parameters; (2) remove the \
                 #[lineage] annotation — v1 lineage tracking does not \
                 support nonlinear parent dependence; (3) wait for \
                 Phase 4 lineage support (nonlinear rates with \
                 explicit attribution semantics)."
          ();
      Some { Ir.is_lineage_event = true; Ir.parent_pool_weights = [] }
    | None ->
      let weights = Lineage.parent_pool_weights ~sources rate in
      Some { Ir.is_lineage_event = true; Ir.parent_pool_weights = weights }
  end

(* How far the sum of a destination split's constant weights may sit from 1
   before E423 rejects it (spec §9.1.2). Absolute, and the same value as the
   hyper_erlang weight check (E225) uses: wide enough for the rounding in
   `0.7 + 0.2 + 0.1` (0.9999999999999999) or `1/3` three times, far below any
   weight a model would write on purpose. *)
(* Format a float for diagnostics with platform-independent NaN/Inf spelling.
   On x86_64 Linux, SSE2 operations such as `0.0 *. (1.0 /. 0.0)` produce a
   negative-signed quiet NaN that glibc `printf("%g")` renders as `"-nan"`,
   whereas macOS arm64 renders `"nan"`. *)
let format_diag_float v =
  if Float.is_nan v then "nan"
  else if v = Float.infinity then "inf"
  else if v = Float.neg_infinity then "-inf"
  else Printf.sprintf "%g" v

let branch_weight_tolerance = 1e-9

(* A destination split `X --> { A : w_A, B : w_B } @ r` emits one
   flow per branch at rate w_i · r, so X leaves at (Σ w_i) · r. Constant
   weights must form a probability distribution, and E423 reports the first
   way they fail to, in this order:
   - a constant weight that is not a finite number (`0 / 0`, `1 / 0`), which
     would compare false against any bound;
   - a constant weight outside [0, 1], which gives its branch a negative rate
     or more than the whole outflow, even when the sum is 1;
   - when every weight is constant, a sum more than [branch_weight_tolerance]
     from 1, which makes the outflow differ from the rate after `@`.
   The first two apply to each constant weight, also beside parameter weights.
   Weights known only at run time are not checked; the spec states that
   their sum scales the outflow. *)
let check_branch_weights ctx (tr : transition_decl) =
  match tr.trdst with
  | DstSum _ -> ()
  | DstBranch branches ->
    let consts =
      List.map (fun (((dst, _) : stoich_ref), w) -> (dst, const_value ctx w)) branches in
    let err message =
      Diagnostics.error ctx.diags ~code:"E423"
        ~loc:(diag_loc_of_ast_ctx ctx tr.trloc)
        ~message:(Printf.sprintf
          "transition '%s': the destination weights are not a probability \
           distribution: %s" tr.trname message)
        ~detail:(Printf.sprintf
          "each branch fires at its weight times the rate, so the total \
           outflow is the rate times the sum of the weights; constant weights \
           must each lie in [0, 1] and together sum to 1 (within %g)"
          branch_weight_tolerance)
        ~hint:"write each weight as a probability and the last one as one \
               minus the others (`{ R : 0.5, Q : 1 - 0.5 }`); to change the \
               total outflow, change the rate after `@`. See `camdl docs \
               language-changes`"
        ()
    in
    let non_finite = List.find_opt (function
        | (_, Some w) -> not (Float.is_finite w) | _ -> false) consts in
    let out_of_range = List.find_opt (function
        | (_, Some w) -> w < 0.0 || w > 1.0 | _ -> false) consts in
    match non_finite, out_of_range with
    | Some (dst, w), _ ->
      err (Printf.sprintf "the weight of `%s` is not a finite number (%s)"
             dst (format_diag_float (Option.get w)))
    | None, Some (dst, w) ->
      err (Printf.sprintf "the weight of `%s` is %.12g, outside [0, 1]"
             dst (Option.get w))
    | None, None ->
      if List.for_all (fun (_, w) -> Option.is_some w) consts then begin
        let sum = List.fold_left (fun acc (_, w) -> acc +. Option.get w) 0.0 consts in
        if Float.abs (sum -. 1.0) > branch_weight_tolerance then
          err (Printf.sprintf
            "they sum to %.12g, not 1, so the transition moves %.12g times \
             the rate after `@`" sum sum)
      end

(** The stage copies of one member of a transition family bound over the
    compartment set, when that member's source is a staged compartment.

    In `bg[a in age, c in compartments] : c[a] --> @ mu * c[a]` the member
    with `c = E`, where `E` has an Erlang dwell, is a competing exit from `E`:
    it becomes one transition per stage, exactly as the `via` lowering expands
    an exit written with the compartment's own name ([competing_stage_rate],
    [stage_dest]). The lowering cannot do it, because which compartment `c`
    stands for is known only per member. Every other member is an ordinary
    transition and gives [None].

    Each copy is returned with the environment to expand it under: the
    member's, extended with the stage. The stage binder comes after the
    family's own, so the expanded name ends in the stage level
    (`bg_pre_E_s1`). A member the rules refuse reports the diagnostic of the
    corresponding written exit and gives no copies. The copies come with the
    residence of the staged compartment. *)
let binder_stage_copies ctx (tr : transition_decl) env
    : (residence * (transition_decl * (string * string) list) list) option =
  let through_binder (c, items) =
    if not (List.exists (function IComp v -> v = c | _ -> false) tr.trindices)
    then None
    else match List.assoc_opt c env with
      | None -> None
      | Some base ->
        (match residence_of ctx base with
         | Some r when is_residence_ref r items -> Some (c, items, r)
         | _ -> None)
  in
  match List.filter_map through_binder tr.trsrc, tr.trdyn with
  | [], _ | _, Via _ -> None
  | (binder, items, r) :: _, Rate rate ->
    let src = r.res_compartment in
    let loc = diag_loc_of_ast_ctx ctx tr.trloc in
    let refuse ~code ~message ~hint =
      Diagnostics.error ctx.diags ~code ~loc ~message ~hint (); Some (r, []) in
    let member = Printf.sprintf "transition '%s', for `%s = %s`," tr.trname binder src in
    if List.length tr.trsrc > 1 then begin
      if List.for_all (fun (c, _) -> c = binder) tr.trsrc then
        refuse ~code:"E362"
          ~message:(Printf.sprintf
            "%s consumes %d individuals of the staged compartment '%s' per event"
            member (List.length tr.trsrc) src)
          ~hint:(Printf.sprintf
            "'%s' has an Erlang dwell (`via` on '%s'), so each individual is in \
             one of its stages, and an event that takes several would have to \
             say which stages they come from. Write the source once, or leave \
             '%s' out of the family with `where %s != %s`"
            src r.res_via src binder src)
      else
        refuse ~code:"E365"
          ~message:(Printf.sprintf
            "%s takes the staged compartment '%s' together with another source"
            member src)
          ~hint:(Printf.sprintf
            "'%s' has an Erlang dwell (`via` on '%s'). A second exit from it is \
             expanded over its stages only when it is the transition's single \
             source: leave '%s' out of the family with `where %s != %s` and \
             write its exit as a transition of its own"
            src r.res_via src binder src)
    end else begin
      match rate with
      | EFuncCall ("overdispersed", args)
        when (match args with [ ("", _); ("noise", _) ] -> false | _ -> true) ->
        refuse ~code:"E361"
          ~message:(Printf.sprintf
            "%s leaves the staged compartment '%s' with independent `overdispersed(...)` noise"
            member src)
          ~hint:(Printf.sprintf
            "'%s' has an Erlang dwell (`via` on '%s'), so this exit is expanded \
             to one transition per stage, and independent noise is drawn \
             once per transition: the variance of the total would depend on \
             the number of stages. Declare a shared driver in `noise {}` and \
             write `overdispersed(rate, noise = <driver>)`, or leave '%s' out \
             of the family with `where %s != %s`"
            src r.res_via src binder src)
      | _ ->
        let stage_var = r.res_stage_dim ^ "_x" in
        let stage = stage_index_item r items stage_var in
        let share = competing_stage_rate ~src:binder ~items ~stage in
        let rate = match rate with
          | EFuncCall ("deterministic", [ ("", inner) ]) ->
            EFuncCall ("deterministic", [ ("", share inner) ])
          | EFuncCall ("overdispersed", [ ("", inner); ("noise", drv) ]) ->
            EFuncCall ("overdispersed", [ ("", share inner); ("noise", drv) ])
          | e -> share e
        in
        let dest_bases = match tr.trdst with
          | DstSum refs        -> List.map fst refs
          | DstBranch branches -> List.map (fun ((c, _), _) -> c) branches
        in
        List.iter (fun c ->
          let dst = Option.value ~default:c (List.assoc_opt c env) in
          if dst <> src && residence_of ctx dst <> None
             && not (List.mem (tr.trname, dst) ctx.stage_dests_written) then
            warn_dwell_restart ctx ~loc
              ~what:(Printf.sprintf "transition '%s'" tr.trname) ~src ~dst
              ~dst_kind:Erlang_dest)
          (List.sort_uniq compare dest_bases);
        let copy =
          { tr with
            trindices = tr.trindices @ [ IBind (stage_var, r.res_stage_dim) ];
            trsrc     = [ (binder, items @ [ stage ]) ];
            trdst     = stage_dest tr.trdst binder r.res_n_pop stage;
            trdyn     = Rate rate }
        in
        Some (r, List.map (fun level -> (copy, env @ [ (stage_var, level) ]))
                   r.res_stage_levels)
    end

(** When an expanded transition is a stage copy of a competing exit, the
    residence whose stages the copies cover and the binders the modeller
    wrote on the exit. [family] is the declaration being expanded and
    [binder_copy] the residence when the member is a stage copy of a family
    over compartments ({!binder_stage_copies}). A family the modeller bound
    over the stages names its stage itself and is not a copy. *)
let competing_copy ctx ~(family : transition_decl) ~(binder_copy : residence option)
    : (residence * index_binding list) option =
  match binder_copy with
  | Some r -> Some (r, family.trindices)
  | None ->
    (match stage_expansion ctx family.trname with
     | Some r when not (List.mem (family.trname, r.res_compartment) ctx.stage_families) ->
       (* the stage binder is last, after the binders the modeller wrote *)
       let n = List.length family.trindices in
       Some (r, List.filteri (fun i _ -> i < n - 1) family.trindices)
     | Some _ | None -> None)

(** The member as written that an expanded transition the [via] lowering
    made stands for, as the dimension checker names it
    ({!Dimcheck.transition_source}); [None] for a transition the modeller
    wrote as it compiles. [family] and [binder_copy] are as for
    {!competing_copy}, [env] is the expanded transition's environment and
    [suffix] its branch suffix.

    - A stage copy of a competing exit stands for the exit's member, with
      its rate as written.
    - A step of a dwell chain, or the chain's exit, stands for the member of
      the [via] transition, with its law as written.
    - A branch of an inflow into a [hyper_erlang] compartment stands for the
      inflow's member, with its rate as written. *)
let written_source ctx ~(family : transition_decl) ~(binder_copy : residence option)
    env (suffix : string option) : Dimcheck.transition_source option =
  let member_of ~suffix tname binders =
    let parts = name_parts_from_bindings binders env in
    let base = if parts = [] then tname else tname ^ "_" ^ String.concat "_" parts in
    match suffix with None -> base | Some s -> base ^ "_" ^ s in
  let member = member_of ~suffix in
  let via_name =
    if List.mem_assoc family.trname ctx.via_calls then Some family.trname
    else List.assoc_opt family.trname ctx.via_transitions in
  match competing_copy ctx ~family ~binder_copy, Option.bind via_name (fun v ->
      Option.map (fun c -> (v, c)) (List.assoc_opt v ctx.via_calls)) with
  | Some (r, binders), _ ->
    Option.map (fun written ->
      let rate = match written with
        | EFuncCall (("deterministic" | "overdispersed"), ("", inner) :: _) -> inner
        | e -> e in
      { Dimcheck.member = member family.trname binders;
        rate = written_expr_to_string ~subst:env rate;
        lowered = Printf.sprintf
            "the compiler shares this rate across the %d stages of '%s' \
             (the Erlang dwell of `%s`), one transition per stage in \
             proportion to occupancy; each share has the dimension of the \
             rate as written"
            (List.length r.res_stage_levels) r.res_compartment r.res_via })
      (List.assoc_opt family.trname ctx.written_rates)
  | None, Some (via, (binders, src, (law, args))) ->
    Some { Dimcheck.member = member via binders;
           rate = "via " ^ written_expr_to_string ~subst:env (EFuncCall (law, args));
           lowered = Printf.sprintf
               "the compiler lowers the dwell to one transition per stage of \
                '%s', each at k * rate (or k / mean) times the stage's \
                occupancy, k the number of stages: the law's `rate` must be a \
                per-capita rate and its `mean` a duration" src }
  | None, None when List.mem_assoc family.trname ctx.hyper_entries ->
    let comp, via = List.assoc family.trname ctx.hyper_entries in
    Option.map (fun written ->
      { Dimcheck.member = member_of ~suffix:None family.trname family.trindices;
        rate = written_expr_to_string ~subst:env written;
        lowered = Printf.sprintf
            "'%s' has a hyper_erlang dwell (`via` on '%s'), so the compiler \
             splits this inflow into one transition per branch, at the \
             branch's weight times this rate"
            comp via })
      (List.assoc_opt family.trname ctx.written_rates)
  | None, None -> None

(* ── Shared environmental noise drivers (`noise {}`) ───────────────────────── *)

(* First compartment name read by [e], walking transitively through hoisted
   `let` bindings ([ctx.hoisted_rev]). Used for E390 so `intensity = N` (a
   hoisted state-only `let`) is rejected at compile time rather than only at
   Rust model load. *)
let first_state_in_ir ctx (e : Ir.expr) : string option =
  let rec go visiting = function
    | Ir.Pop c -> Some c
    | Ir.PopSum (c :: _) -> Some c
    | Ir.PopSum [] -> None
    | Ir.BindingRef b when not (List.mem b visiting) ->
      (match List.assoc_opt b ctx.hoisted_rev with
       | Some body -> go (b :: visiting) body
       | None -> None)
    | Ir.BinOp { left; right; _ } ->
      (match go visiting left with Some _ as s -> s | None -> go visiting right)
    | Ir.UnOp { arg; _ } -> go visiting arg
    | Ir.Cond { pred; then_; else_ } ->
      (match go visiting pred with
       | Some _ as s -> s
       | None ->
         (match go visiting then_ with Some _ as s -> s | None -> go visiting else_))
    | Ir.Reduce es | Ir.TableLookup (_, es) ->
      List.find_map (go visiting) es
    | Ir.UncheckedDim { inner; _ } -> go visiting inner
    | Ir.Const _ | Ir.Param _ | Ir.ConstRef _ | Ir.Time | Ir.Dt | Ir.TimeFunc _
    | Ir.BindingRef _ | Ir.PerEvalRef _ | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _
    | Ir.ObsAnchor _ | Ir.ForcingBasis _ | Ir.UnitLiteral _ -> None
  in
  go [] e

(* Floating-point row-sum tolerance for compile-time variance-allocation checks
   (mirrors Rust's `FRACTION_ROW_SUM_TOL = 1e-9`). *)
let fraction_row_sum_tol = 1e-9

(* Walk a resolved IR expression for dependencies disallowed in a JointGamma
   process (t, dt, forcings, observations, or compartment state — transitively
   through hoisted `let` bindings). Only constants and parameters are allowed
   in v1. *)
let first_disallowed_joint_dep ctx (e : Ir.expr) : string option =
  let rec go visiting = function
    | Ir.Const _ | Ir.UnitLiteral _ | Ir.Param _ | Ir.ConstRef _ -> None
    | Ir.Pop c -> Some (Printf.sprintf "compartment '%s'" c)
    | Ir.PopSum (c :: _) -> Some (Printf.sprintf "compartment '%s'" c)
    | Ir.PopSum [] -> None
    | Ir.Time -> Some "simulation time `t`"
    | Ir.Dt -> Some "substep `dt`"
    | Ir.TimeFunc tf -> Some (Printf.sprintf "forcing '%s'" tf)
    | Ir.ForcingBasis { forcing; _ } -> Some (Printf.sprintf "forcing '%s'" forcing)
    | Ir.ObsColumnRef col -> Some (Printf.sprintf "observation column '%s'" col)
    | Ir.ObsFlowRef f -> Some (Printf.sprintf "observation flow binding '%s'" f)
    | Ir.ObsAnchor _ -> Some "observation anchor"
    | Ir.Projected -> Some "`projected`"
    | Ir.BindingRef b when not (List.mem b visiting) ->
      (match List.assoc_opt b ctx.hoisted_rev with
       | Some body -> go (b :: visiting) body
       | None -> None)
    | Ir.BindingRef _ | Ir.PerEvalRef _ -> None
    | Ir.BinOp { left; right; _ } ->
      (match go visiting left with Some _ as s -> s | None -> go visiting right)
    | Ir.UnOp { arg; _ } -> go visiting arg
    | Ir.UncheckedDim { inner; _ } -> go visiting inner
    | Ir.Cond { pred; then_; else_ } ->
      (match go visiting pred with
       | Some _ as s -> s
       | None ->
         (match go visiting then_ with Some _ as s -> s | None -> go visiting else_))
    | Ir.Reduce es | Ir.TableLookup (_, es) ->
      List.find_map (go visiting) es
  in
  go [] e

(* Explicitly check whether an AST expression for a joint process's `intensity`
   directly names a non-scalar (indexed) declaration (indexed parameter, table,
   indexed/shaped `let`, or indexed forcing), rather than relying solely on the
   absence of a loop binder. *)
let first_non_scalar_in_ast ctx (e : expr) : string option =
  let rec go = function
    | EIdent (name, _) ->
      if is_indexed_param ctx name then
        Some (Printf.sprintf "indexed parameter '%s'" name)
      else (match find_table_decl ctx name with
        | Some td when td.taxes <> [] || td.tcell = TCellList ->
          Some (Printf.sprintf "table '%s'" name)
        | _ ->
          match Hashtbl.find_opt ctx.let_tbl name with
          | Some lb when lb.lindices <> [] || lb.lshape <> None ->
            Some (Printf.sprintf "indexed let '%s'" name)
          | _ ->
            match Hashtbl.find_opt ctx.func_tbl name with
            | Some fd when fd.findices <> [] ->
              Some (Printf.sprintf "indexed forcing '%s'" name)
            | _ -> None)
    | EBinOp (_, l, r) -> (match go l with Some _ as s -> s | None -> go r)
    | EUnOp (_, a) -> go a
    | ECond (c, t, f) ->
      (match go c with
       | Some _ as s -> s
       | None -> (match go t with Some _ as s -> s | None -> go f))
    | EFuncCall (_, args) -> List.find_map (fun (_, a) -> go a) args
    | EList _ -> Some "list literal"
    | EConst _ | EUnit _ | EIndex _ | ESum _ | ESumStages _ | ERange _
    | EObsAccess _ | ERunMember _ -> None
  in
  go e

let ir_const_float_opt = function
  | Ir.Const f -> Some f
  | Ir.UnitLiteral { value; _ } -> Some value
  | _ -> None

let is_structural_zero (e : Ir.expr) : bool =
  match ir_const_float_opt e with
  | Some f -> f = 0.0
  | None -> false

let rec cartesian_axis_levels (axes : Ir.noise_axis list) : string list list =
  match axes with
  | [] -> [[]]
  | ax :: rest ->
    let tails = cartesian_axis_levels rest in
    List.concat_map (fun lv -> List.map (fun tl -> lv :: tl) tails) ax.na_levels

(* Expand all `noise {}` declarations into IR noise processes (both
   `IndependentGamma` and `JointGamma`), checking E386-E387, E390, and
   E391-E396. *)
let expand_noise_processes ctx (resolved_tables : Ir.table list) : Ir.noise_process list =
  let fold_tbls = Constant_fold.inline_table_values resolved_tables in
  let table_by_name = Hashtbl.create (List.length resolved_tables) in
  List.iter (fun (t : Ir.table) -> Hashtbl.replace table_by_name t.name t) resolved_tables;
  List.concat_map (fun (nd : noise_decl) ->
    let loc = diag_loc_of_ast_ctx ctx nd.ndloc in
    (* Check constructor name *)
    if nd.ndkind <> "gamma_white_noise" then begin
      Diagnostics.error ctx.diags ~code:"E386" ~loc
        ~message:(Printf.sprintf
          "unknown noise process '%s' for driver '%s'" nd.ndkind nd.ndname)
        ~hint:"the supported noise process is `gamma_white_noise(intensity = <expr>)` \
               or `gamma_white_noise(intensity = <expr>, fractions = <table_name>)`"
        ();
      []
    end else
    match nd.ndindexing with
    | NoiseMixed ->
      Diagnostics.error ctx.diags ~code:"E391" ~loc
        ~message:(Printf.sprintf
          "noise declaration '%s' mixes iteration binders (`x in dim`) with bare \
           output axes (`dim`), which is not supported" nd.ndname)
        ~hint:(Printf.sprintf
          "use `[a in dim, ...]` for independent processes (`%s[a in dim] : \
           gamma_white_noise(intensity = ...)`), or bare dimensions `[dim, ...]` \
           with `fractions = W` for a joint correlated process" nd.ndname)
        ();
      []

    | NoiseBinders ibs ->
      let has_fractions = List.exists (fun (k, _) -> k = "fractions") nd.ndargs in
      if has_fractions then begin
        let suggest_axes =
          let ds = List.filter_map (function IBind (_, d) -> Some d | _ -> None) ibs in
          if ds = [] then "[dim]" else "[" ^ String.concat ", " ds ^ "]"
        in
        Diagnostics.error ctx.diags ~code:"E391" ~loc
          ~message:(Printf.sprintf
            "noise declaration '%s': `fractions =` is only valid on a joint process \
             declared with bare output axes (`%s%s`), not on a scalar or `in`-binder \
             declaration" nd.ndname nd.ndname suggest_axes)
          ~hint:(Printf.sprintf
            "write `%s%s : gamma_white_noise(intensity = q, fractions = W)` for a \
             joint correlated process, or omit `fractions =` for independent drivers"
            nd.ndname suggest_axes)
          ();
        []
      end else
      let intensity_opt = match nd.ndargs with
        | [ ("intensity", expr) ] -> Some expr
        | args ->
          let has_pos = List.exists (fun (k, _) -> k = "") args in
          Diagnostics.error ctx.diags ~code:"E387" ~loc
            ~message:(Printf.sprintf
              "noise driver '%s': independent `gamma_white_noise` takes a single \
               named argument `intensity = <expr>`" nd.ndname)
            ~hint:(if has_pos then
                     Printf.sprintf
                       "write `%s : gamma_white_noise(intensity = sigma_sq)` \
                        (named `intensity =` is required)" nd.ndname
                   else
                     Printf.sprintf
                       "write `%s : gamma_white_noise(intensity = sigma_sq)`"
                       nd.ndname)
            ();
          None
      in
      (match intensity_opt with
       | None -> []
       | Some intensity_expr ->
         let bad_binder = List.exists (function IBind _ -> false | _ -> true) ibs in
         if bad_binder then begin
           Diagnostics.error ctx.diags ~code:"E387" ~loc
             ~message:(Printf.sprintf
               "noise driver '%s' may only be indexed over declared dimensions (`[g in dim]`)"
               nd.ndname)
             ~hint:"`compartments`, `consecutive(...)`, and `stages(...)` binders \
                    are not supported on `noise {}` declarations"
             ();
           []
         end else begin
           let combos = cartesian_product ~loc ibs ctx in
           let emitted = ref [] in
           let procs = List.map (fun env ->
             let parts = name_parts_from_bindings ibs env in
             let expanded_name =
               if parts = [] then nd.ndname
               else nd.ndname ^ "_" ^ String.concat "_" parts
             in
             let sigma_sq = normalize_expr (resolve_expr ctx env intensity_expr) in
             (match first_state_in_ir ctx sigma_sq with
              | Some comp ->
                Diagnostics.error ctx.diags ~code:"E390" ~loc
                  ~message:(Printf.sprintf
                    "noise driver '%s': intensity expression references \
                     compartment '%s', which is not supported"
                    expanded_name comp)
                  ~hint:"a noise driver's intensity must depend only on \
                         parameters, time, and constants"
                  ()
              | None -> ());
             emitted := expanded_name :: !emitted;
             Ir.IndependentGamma {
               nd_name = expanded_name;
               nd_sigma_sq = sigma_sq;
               nd_sigma_sq_grad = [];
             }
           ) combos in
           ctx.emitted_noise <- (nd.ndname, List.rev !emitted) :: ctx.emitted_noise;
           procs
         end)

    | NoiseAxes dims ->
      (* Validate keyword arguments: require `intensity = ...` and `fractions = ...`. *)
      let has_pos = List.exists (fun (k, _) -> k = "") nd.ndargs in
      let seen_keys = Hashtbl.create 4 in
      let dup_key = ref None in
      let unknown_key = ref None in
      let intensity_ref = ref None in
      let fractions_ref = ref None in
      List.iter (fun (k, e) ->
        if k <> "" then begin
          if Hashtbl.mem seen_keys k then dup_key := Some k
          else Hashtbl.replace seen_keys k ();
          match k with
          | "intensity" -> intensity_ref := Some e
          | "fractions" -> fractions_ref := Some e
          | other -> unknown_key := Some other
        end
      ) nd.ndargs;
      if has_pos || !dup_key <> None || !unknown_key <> None then begin
        let detail = match !dup_key, !unknown_key with
          | Some k, _ -> Printf.sprintf "duplicate argument `%s =`" k
          | None, Some k -> Printf.sprintf "unknown argument `%s =`" k
          | None, None -> "positional arguments are not allowed"
        in
        Diagnostics.error ctx.diags ~code:"E387" ~loc
          ~message:(Printf.sprintf
            "noise process '%s': invalid arguments to `gamma_white_noise` (%s)"
            nd.ndname detail)
          ~hint:(Printf.sprintf
            "write `%s[%s] : gamma_white_noise(intensity = q, fractions = W)`"
            nd.ndname (String.concat ", " dims))
          ();
        []
      end else
      match !intensity_ref, !fractions_ref with
      | Some _, None ->
        let binder_hint =
          String.concat ", " (List.mapi (fun i d ->
            Printf.sprintf "i%d in %s" (i + 1) d) dims)
        in
        Diagnostics.error ctx.diags ~code:"E391" ~loc
          ~message:(Printf.sprintf
            "noise declaration `%s[%s]` uses bare output axes without `fractions = W`"
            nd.ndname (String.concat ", " dims))
          ~hint:(Printf.sprintf
            "supply `fractions = W` for a joint correlated process, or write \
             `%s[%s] : gamma_white_noise(intensity = ...)` for independent drivers"
            nd.ndname binder_hint)
          ();
        []
      | None, _ ->
        Diagnostics.error ctx.diags ~code:"E387" ~loc
          ~message:(Printf.sprintf
            "noise process '%s': `gamma_white_noise` requires named arguments \
             `intensity = <expr>` and `fractions = <table_name>`" nd.ndname)
          ~hint:(Printf.sprintf
            "write `%s[%s] : gamma_white_noise(intensity = q, fractions = W)`"
            nd.ndname (String.concat ", " dims))
          ();
        []
      | Some intensity_expr, Some fractions_expr ->
        (* Check every declared output dimension exists (E214). *)
        let dims_ok = ref true in
        List.iter (fun d ->
          if dim_values ctx d = None then begin
            dims_ok := false;
            Diagnostics.error ctx.diags ~code:"E214" ~loc
              ~message:(Printf.sprintf
                "noise process '%s': unknown dimension '%s'" nd.ndname d)
              ~hint:"declare the dimension in `dimensions { ... }`"
              ()
          end
        ) dims;
        (* Explicit scalar check on intensity (E394). *)
        (match first_non_scalar_in_ast ctx intensity_expr with
         | Some what ->
           Diagnostics.error ctx.diags ~code:"E394" ~loc
             ~message:(Printf.sprintf
               "noise process '%s': joint `intensity` must be a scalar expression, \
                but references non-scalar %s" nd.ndname what)
             ~hint:"all outputs of a joint gamma process share a single scalar \
                    marginal intensity `q` (dimension T)"
             ()
         | None -> ());
        let sigma_sq =
          Constant_fold.fold fold_tbls
            (normalize_expr (resolve_expr ctx [] intensity_expr)) in
        (match first_state_in_ir ctx sigma_sq with
         | Some comp ->
           Diagnostics.error ctx.diags ~code:"E390" ~loc
             ~message:(Printf.sprintf
               "noise process '%s': intensity expression references compartment '%s', \
                which is not supported" nd.ndname comp)
             ~hint:"a joint noise process's intensity must depend only on parameters \
                    and constants"
             ()
         | None ->
           (match first_disallowed_joint_dep ctx sigma_sq with
            | Some what ->
              Diagnostics.error ctx.diags ~code:"E394" ~loc
                ~message:(Printf.sprintf
                  "noise process '%s': joint `intensity` references %s, which is not \
                   supported in v1" nd.ndname what)
                ~hint:"joint `gamma_white_noise` intensity must depend only on \
                       constants and parameters (time-varying joint intensity is deferred)"
                ()
            | None -> ()));
        (match ir_const_float_opt sigma_sq with
         | Some v when not (Float.is_finite v) || v < 0.0 ->
           Diagnostics.error ctx.diags ~code:"E396" ~loc
             ~message:(Printf.sprintf
               "noise process '%s': constant `intensity` evaluates to %s (must be finite and >= 0)"
               nd.ndname (format_diag_float v))
             ~hint:"use a non-negative finite intensity (dim T)"
             ()
         | _ -> ());
        (* Validate `fractions = W` target table (E392 / E393). *)
        let table_opt = match fractions_expr with
          | EIdent (tname, _) ->
            (match Hashtbl.find_opt table_by_name tname with
             | Some t -> Some (tname, t)
             | None ->
               Diagnostics.error ctx.diags ~code:"E392" ~loc
                 ~message:(Printf.sprintf
                   "noise process '%s': `fractions = %s` does not name a declared table"
                   nd.ndname tname)
                 ~hint:(Printf.sprintf
                   "declare `%s[%s, shock] : probability = [...]` in `tables {}`"
                   tname (String.concat ", " dims))
                 ();
               None)
          | _ ->
            Diagnostics.error ctx.diags ~code:"E392" ~loc
              ~message:(Printf.sprintf
                "noise process '%s': `fractions =` must name a declared `probability` table"
                nd.ndname)
              ~hint:(Printf.sprintf
                "declare `W[%s, shock] : probability = [...]` in `tables {}` and pass \
                 `fractions = W`" (String.concat ", " dims))
              ();
            None
        in
        if not !dims_ok then []
        else match table_opt with
        | None -> []
        | Some (tname, (t : Ir.table)) ->
          let kind_ok =
            if t.kind <> Ir.Probability then begin
              let kind_str = match t.kind with
                | Ir.Rate -> "rate" | Ir.Probability -> "probability"
                | Ir.Positive -> "positive" | Ir.Count -> "count"
                | Ir.Duration -> "duration" | Ir.Real -> "real" | Ir.Instant -> "instant"
              in
              Diagnostics.error ctx.diags ~code:"E392" ~loc
                ~message:(Printf.sprintf
                  "noise process '%s': allocation table '%s' must have cell kind \
                   `probability`, got `%s`"
                  nd.ndname tname kind_str)
                ~hint:(Printf.sprintf
                  "declare `%s[%s, shock] : probability = ...`"
                  tname (String.concat ", " dims))
                ();
              false
            end else true
          in
          let scalar_ok = match t.values with
            | Ir.Scalars _ | Ir.External { ext_cell = Ir.CellOne; _ } -> true
            | Ir.Lists _ | Ir.External { ext_cell = Ir.CellMany; _ } ->
              Diagnostics.error ctx.diags ~code:"E392" ~loc
                ~message:(Printf.sprintf
                  "noise process '%s': allocation table '%s' holds list cells (`[]`), \
                   but variance-allocation fractions must be scalar `probability` cells"
                  nd.ndname tname)
                ~hint:"remove `[]` from the table declaration"
                ();
              false
          in
          let k = List.length dims in
          let axes_ok =
            if List.length t.axes <> k + 1 then begin
              let got = String.concat ", " (List.map (fun (a : Ir.table_axis) -> a.axis_dim) t.axes) in
              Diagnostics.error ctx.diags ~code:"E393" ~loc
                ~message:(Printf.sprintf
                  "noise process '%s': allocation table '%s' has %d axis/axes ([%s]), \
                   expected %d ([%s, <shock>])"
                  nd.ndname tname (List.length t.axes) got (k + 1) (String.concat ", " dims))
                ~hint:"the allocation table must have the process's declared output axes \
                       in order, followed by one independent shock component axis"
                ();
              false
            end else begin
              let leading_dims =
                List.map (fun (a : Ir.table_axis) -> a.axis_dim)
                  (List.filteri (fun i _ -> i < k) t.axes) in
              if leading_dims <> dims then begin
                Diagnostics.error ctx.diags ~code:"E393" ~loc
                  ~message:(Printf.sprintf
                    "noise process '%s': allocation table '%s' leading axes are [%s], \
                     expected [%s] (matched by nominal dimension identity and order)"
                    nd.ndname tname
                    (String.concat ", " leading_dims)
                    (String.concat ", " dims))
                  ~hint:"reorder or rename the table's leading axes to match the \
                         output dimensions declared on the noise process"
                  ();
                false
              end else true
            end
          in
          if not (kind_ok && scalar_ok && axes_ok) then []
          else begin
            let to_noise_axis (a : Ir.table_axis) : Ir.noise_axis =
              { Ir.na_label = a.axis_label; na_dim = a.axis_dim; na_levels = a.axis_levels }
            in
            let output_axes =
              List.map to_noise_axis (List.filteri (fun i _ -> i < k) t.axes) in
            let comp_axis = to_noise_axis (List.nth t.axes k) in
            let outputs =
              List.map (fun combo -> nd.ndname ^ "_" ^ String.concat "_" combo)
                (cartesian_axis_levels output_axes) in
            let output_arr = Array.of_list outputs in
            let n_out = Array.length output_arr in
            let comp_levels = Array.of_list comp_axis.na_levels in
            let n_comp = Array.length comp_levels in
            let allocation_opt = match t.values with
              | Ir.External _ -> Some (Ir.AllocExternalTable tname)
              | Ir.Lists _ -> None
              | Ir.Scalars raw_cells ->
                let cells =
                  Array.of_list (List.map (fun c ->
                    Constant_fold.fold fold_tbls (normalize_expr c)) raw_cells) in
                if Array.length cells <> n_out * n_comp then None
                else begin
                  (* Dependency check (E394) and constant cell bounds (E396). *)
                  for i = 0 to n_out - 1 do
                    for s = 0 to n_comp - 1 do
                      let c = cells.(i * n_comp + s) in
                      (match first_disallowed_joint_dep ctx c with
                       | Some what ->
                         Diagnostics.error ctx.diags ~code:"E394" ~loc
                           ~message:(Printf.sprintf
                             "noise process '%s': allocation table '%s' cell [%s, %s] \
                              references %s (only constants and parameters are allowed)"
                             nd.ndname tname output_arr.(i) comp_levels.(s) what)
                           ~hint:"variance-allocation fractions may depend only on \
                                  constants and parameters"
                           ()
                       | None -> ());
                      (match ir_const_float_opt c with
                       | Some v when not (Float.is_finite v) || v < 0.0 || v > 1.0 ->
                         Diagnostics.error ctx.diags ~code:"E396" ~loc
                           ~message:(Printf.sprintf
                             "noise process '%s': allocation table '%s' cell [%s, %s] \
                              evaluates to %s (must be finite and in [0, 1])"
                             nd.ndname tname output_arr.(i) comp_levels.(s) (format_diag_float v))
                           ~hint:"every variance-allocation fraction must lie in [0, 1]"
                           ()
                       | _ -> ())
                    done
                  done;
                  (* Column uniformity check (E395) + sparse component construction. *)
                  let components = List.init n_comp (fun s ->
                    let common = ref None in
                    let consumers = ref [] in
                    let reported_col = ref false in
                    for i = 0 to n_out - 1 do
                      let c = cells.(i * n_comp + s) in
                      if not (is_structural_zero c) then begin
                        consumers := i :: !consumers;
                        match !common with
                        | None -> common := Some (i, c)
                        | Some (first_i, first_c) ->
                          let equal = match ir_const_float_opt first_c, ir_const_float_opt c with
                            | Some a, Some b -> Float.equal a b
                            | _ -> first_c = c
                          in
                          if not equal && not !reported_col then begin
                            reported_col := true;
                            Diagnostics.error ctx.diags ~code:"E395" ~loc
                              ~message:(Printf.sprintf
                                "noise process '%s': shock column '%s' in table '%s' \
                                 has distinct non-zero fractions in rows '%s' (`%s`) \
                                 and '%s' (`%s`)"
                                nd.ndname comp_levels.(s) tname
                                output_arr.(first_i) (Pp_expr.to_string first_c)
                                output_arr.(i) (Pp_expr.to_string c))
                              ~hint:"every consuming row of a shock column must share \
                                     one common fraction expression (and structural 0 \
                                     for non-consumers); bind shared expressions with `let`"
                              ()
                          end
                      end
                    done;
                    let gc_fraction = match !common with
                      | None -> Ir.Const 0.0
                      | Some (_, c) -> c
                    in
                    { Ir.gc_name = comp_levels.(s);
                      gc_fraction;
                      gc_consumers = List.rev !consumers }
                  ) in
                  (* Constant row-sum check (E396). *)
                  for i = 0 to n_out - 1 do
                    let all_const = ref true in
                    let sum = ref 0.0 in
                    for s = 0 to n_comp - 1 do
                      match ir_const_float_opt cells.(i * n_comp + s) with
                      | Some v -> sum := !sum +. v
                      | None -> all_const := false
                    done;
                    if !all_const && abs_float (!sum -. 1.0) > fraction_row_sum_tol then
                      Diagnostics.error ctx.diags ~code:"E396" ~loc
                        ~message:(Printf.sprintf
                          "noise process '%s': allocation row for output '%s' in table '%s' \
                           sums to %.12g (expected 1.0 within %.0e)"
                          nd.ndname output_arr.(i) tname !sum fraction_row_sum_tol)
                        ~hint:"each output row of a variance-allocation matrix must sum \
                               to 1 so marginal Gamma(dt/q, q/dt) laws are preserved"
                        ()
                  done;
                  Some (Ir.AllocComponents components)
                end
            in
            match allocation_opt with
            | None -> []
            | Some jg_allocation ->
              ctx.emitted_noise <- (nd.ndname, outputs) :: ctx.emitted_noise;
              [ Ir.JointGamma {
                  jg_name = nd.ndname;
                  jg_output_axes = output_axes;
                  jg_outputs = outputs;
                  jg_component_axis = Some comp_axis;
                  jg_source_table = Some tname;
                  jg_sigma_sq = sigma_sq;
                  jg_allocation;
                } ]
          end
  ) ctx.noise_decls

(* Helper: declared axis dimension names of a noise declaration, for index
   resolution in `overdispersed(..., noise = env[...])`. *)
let noise_decl_axes (nd : noise_decl) : string list =
  match nd.ndindexing with
  | NoiseBinders ibs -> dims_of_index_bindings ibs
  | NoiseAxes dims -> dims
  | NoiseMixed -> []

(* Resolve the `noise = <expr>` argument of `overdispersed(rate, noise = <expr>)`
   to an expanded noise driver name in `ctx.expanded_noise_tbl`. Emits E388 /
   E299 / E263 / E332 on invalid references. *)
let resolve_noise_driver_ref ctx env ~tr_loc (e : expr) : string option =
  match e with
  | EIdent (raw_name, l) ->
    let loc = if l.line > 0 then diag_loc_of_ast_ctx ctx l else tr_loc in
    let name = Option.value ~default:raw_name (List.assoc_opt raw_name env) in
    (match Hashtbl.find_opt ctx.noise_tbl name with
     | Some nd when noise_decl_axes nd <> [] ->
       let axes = noise_decl_axes nd in
       ignore (check_index_arity ctx ~loc ~axes ~kind:"noise driver" ~name
                 ~declared:(List.length axes) ~provided:0 ());
       None
     | Some _ ->
       Hashtbl.replace ctx.used_noise_drivers name ();
       Some name
     | None ->
       if Hashtbl.mem ctx.expanded_noise_tbl name then begin
         Hashtbl.replace ctx.used_noise_drivers name ();
         Some name
       end else begin
         Diagnostics.error ctx.diags ~code:"E388" ~loc
           ~message:(Printf.sprintf
             "`overdispersed(..., noise = %s)` does not name a declared noise driver"
             name)
           ~hint:(Printf.sprintf
             "declare `%s` in a `noise {}` block, or write `overdispersed(rate, %s)` \
              without `noise =` for independent per-transition noise" name name)
           ();
         None
       end)
  | EIndex (raw_name, items, l) ->
    let loc = if l.line > 0 then diag_loc_of_ast_ctx ctx l else tr_loc in
    let base_name = Option.value ~default:raw_name (List.assoc_opt raw_name env) in
    (match Hashtbl.find_opt ctx.noise_tbl base_name with
     | Some nd ->
       let axes = noise_decl_axes nd in
       if not (check_index_arity ctx ~loc ~kind:"noise driver" ~name:base_name
                 ~axes ~declared:(List.length axes) ~provided:(List.length items) ())
       then None
       else begin
         let ordered = resolve_index_order ctx ~loc
                         ~what:(Printf.sprintf "noise driver '%s'" base_name)
                         ~dims:axes items in
         let idx_vals = List.map (index_item_to_str env) ordered in
         let concrete = String.concat "_" (base_name :: idx_vals) in
         if Hashtbl.mem ctx.expanded_noise_tbl concrete then begin
           Hashtbl.replace ctx.used_noise_drivers concrete ();
           Some concrete
         end else begin
           (* Report unknown level cleanly against the declared axes *)
           Diagnostics.error ctx.diags ~code:"E263" ~loc
             ~message:(Printf.sprintf
               "noise driver '%s': index [%s] does not match any level of [%s]"
               base_name (String.concat ", " idx_vals) (String.concat ", " axes))
             ();
           None
         end
       end
     | None ->
       Diagnostics.error ctx.diags ~code:"E388" ~loc
         ~message:(Printf.sprintf
           "`overdispersed(..., noise = %s[...])`: '%s' is not a declared noise driver"
           base_name base_name)
         ~hint:(Printf.sprintf
           "declare `%s[...]` in a `noise {}` block, or pass an intensity expression \
            positionally (`overdispersed(rate, %s[...])`) for independent noise"
           base_name base_name)
         ();
       None)
  | _ ->
    Diagnostics.error ctx.diags ~code:"E388" ~loc:tr_loc
      ~message:"`overdispersed(..., noise = ...)` expects a declared noise driver name"
      ~hint:"declare a driver in `noise { env : gamma_white_noise(intensity = sigma) }` \
             and write `overdispersed(rate, noise = env)`"
      ();
    None

(* Check whether an AST expression directly references a declared noise driver
   (for producing a targeted E389 fix-it when a user passes a driver positionally
   as `overdispersed(rate, env)` instead of `overdispersed(rate, noise = env)`). *)
let direct_noise_driver_name ctx env = function
  | EIdent (raw_name, _) ->
    let name = Option.value ~default:raw_name (List.assoc_opt raw_name env) in
    if Hashtbl.mem ctx.noise_tbl name || Hashtbl.mem ctx.expanded_noise_tbl name
    then Some name else None
  | EIndex (raw_name, _, _) ->
    let base = Option.value ~default:raw_name (List.assoc_opt raw_name env) in
    if Hashtbl.mem ctx.noise_tbl base then Some (base ^ "[...]") else None
  | _ -> None

let is_noise_driver_used ctx name =
  Hashtbl.mem ctx.used_noise_drivers name

let unused_noise_warnings ctx (processes : Ir.noise_process list) : Diagnostics.diagnostic list =
  List.concat_map (function
    | Ir.IndependentGamma { nd_name; _ } ->
      if Hashtbl.mem ctx.used_noise_drivers nd_name then []
      else
        [ Diagnostics.mk_warning
            ~code:"W204"
            ~loc:(noise_loc ctx nd_name)
            ~message:(Printf.sprintf
              "noise driver '%s' is declared but never referenced by any transition"
              nd_name)
            ~hint:"remove the unused declaration or pass `noise = ...` to an \
                   `overdispersed(...)` transition (unused drivers are omitted \
                   from the compiled IR)"
            () ]
    | Ir.JointGamma { jg_name; jg_outputs; _ } ->
      let used = List.filter (Hashtbl.mem ctx.used_noise_drivers) jg_outputs in
      if used = [] then
        [ Diagnostics.mk_warning
            ~code:"W204"
            ~loc:(noise_loc ctx jg_name)
            ~message:(Printf.sprintf
              "joint noise process '%s' is declared but none of its outputs are \
               referenced by any transition" jg_name)
            ~hint:"remove the unused declaration or pass `noise = ...` to an \
                   `overdispersed(...)` transition (completely unused processes are \
                   omitted from the compiled IR)"
            () ]
      else
        List.filter_map (fun out ->
          if Hashtbl.mem ctx.used_noise_drivers out then None
          else
            Some (Diagnostics.mk_warning
              ~code:"W204"
              ~loc:(noise_loc ctx jg_name)
              ~message:(Printf.sprintf
                "output '%s' of joint noise process '%s' is never referenced by any \
                 transition" out jg_name)
              ~hint:"its allocation row is still validated at runtime; components \
                     serving only unused outputs draw no RNG"
              ())
        ) jg_outputs
  ) processes

(* ── Derived compartments & static affine stoichiometry check ─────────────── *)

(* Expand every declared derived compartment following spec §25.1:
   - parameter-free formulas are hoisted once into `ctx.hoisted_rev` and emit
     `Ir.BindingRef dc_name` (single authoritative expression, zero duplication);
   - parameter-reading formulas are lowered directly into `dc_expr` without
     entering `model.bindings` (preserving `ParamInBinding` and exact autodiff).
   Also records each derived compartment's expanded IR expression in
   `ctx.derived_expanded` so transition and transfer destination checks can
   verify stoichiometric consistency against the exact expanded state vector
   (after Erlang `via` staging and stratification). *)
let expand_derived_compartments ctx : Ir.derived_compartment list =
  List.filter_map (fun (dc : derived_compartment_decl) ->
    if Hashtbl.mem ctx.cyclic_lets dc.dcname then None
    else
      let dc_expr =
        if derived_is_hoistable ctx dc then
          register_hoisted_binding ctx dc.dcname
            (fun () -> normalize_expr (resolve_expr ctx [] dc.dcexpr))
        else
          normalize_expr (resolve_expr ctx [] dc.dcexpr)
      in
      Hashtbl.replace ctx.derived_expanded dc.dcname dc_expr;
      Some { Ir.dc_name = dc.dcname; Ir.dc_expr }
  ) ctx.derived_decls

(* Sparse affine form over simulated compartments: `b(t, theta) + a^T x`.
   [const_val = Some k] iff the expression is purely a compile-time constant
   number (independent of state, time, parameters, forcings, and tables). *)
type affine_form = {
  af_coeffs : (string * float) list;
  af_const  : float option;
}

let affine_merge_add (xs : (string * float) list) (ys : (string * float) list)
    : (string * float) list =
  let tbl = Hashtbl.create (List.length xs + List.length ys) in
  let add (k, v) =
    let cur = Option.value ~default:0.0 (Hashtbl.find_opt tbl k) in
    Hashtbl.replace tbl k (cur +. v)
  in
  List.iter add xs;
  List.iter add ys;
  Hashtbl.fold (fun k v acc -> if v = 0.0 then acc else (k, v) :: acc) tbl []

let affine_scale (k : float) (xs : (string * float) list) : (string * float) list =
  if k = 0.0 then []
  else List.filter_map (fun (c, v) ->
    let v' = k *. v in
    if v' = 0.0 then None else Some (c, v')) xs

(* Conservative recursive static analysis of an expanded IR expression for
   affinity in the simulated compartment vector `x`. Follows `BindingRef` into
   `ctx.hoisted_rev` and scalar typed constants into `ctx.let_bindings`. Does
   not use numerical sampling and refuses any expression whose affinity cannot
   be proven structurally. *)
let analyze_affine_in_state ctx (e : Ir.expr) : (affine_form, string) result =
  let binding_tbl = Hashtbl.create (List.length ctx.hoisted_rev + 4) in
  List.iter (fun (n, body) -> Hashtbl.replace binding_tbl n body) ctx.hoisted_rev;
  let const_tbl = Hashtbl.create 16 in
  List.iter (fun (lb : let_binding) ->
    match let_constant_kind lb with
    | Some _ ->
      (match (try Some (eval_const_expr ctx lb.lbody) with _ -> None) with
       | Some v -> Hashtbl.replace const_tbl lb.lname v
       | None -> ())
    | None -> ()
  ) ctx.let_bindings;
  let visiting = Hashtbl.create 8 in
  let rec go (e : Ir.expr) : (affine_form, string) result =
    match e with
    | Ir.Const v -> Ok { af_coeffs = []; af_const = Some v }
    | Ir.UnitLiteral { value; _ } -> Ok { af_coeffs = []; af_const = Some value }
    | Ir.ConstRef c -> Ok { af_coeffs = []; af_const = Hashtbl.find_opt const_tbl c }
    | Ir.Param _ | Ir.Time | Ir.Dt | Ir.TimeFunc _ | Ir.ObsAnchor _
    | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _ ->
      Ok { af_coeffs = []; af_const = None }
    | Ir.ForcingBasis _ ->
      Ok { af_coeffs = []; af_const = None }
    | Ir.TableLookup (tname, idxs) ->
      let rec check_idxs = function
        | [] -> Ok { af_coeffs = []; af_const = None }
        | ix :: rest ->
          (match go ix with
           | Error _ as err -> err
           | Ok { af_coeffs = []; _ } -> check_idxs rest
           | Ok _ -> Error (Printf.sprintf "table lookup '%s' depends on compartment state" tname))
      in
      check_idxs idxs
    | Ir.Pop c -> Ok { af_coeffs = [(c, 1.0)]; af_const = None }
    | Ir.PopSum cs ->
      let coeffs =
        List.fold_left (fun acc c -> affine_merge_add acc [(c, 1.0)]) [] cs
      in
      Ok { af_coeffs = coeffs; af_const = None }
    | Ir.BindingRef name ->
      if Hashtbl.mem visiting name then
        Error (Printf.sprintf "cyclic reference through binding '%s'" name)
      else begin
        match Hashtbl.find_opt binding_tbl name with
        | None -> Error (Printf.sprintf "unresolved binding '%s'" name)
        | Some body ->
          Hashtbl.add visiting name ();
          let res = go body in
          Hashtbl.remove visiting name;
          res
      end
    | Ir.PerEvalRef name ->
      Error (Printf.sprintf "per-eval binding '%s' cannot be analyzed statically" name)
    | Ir.UncheckedDim { inner; _ } -> go inner
    | Ir.UnOp { op = Ir.Neg; arg } ->
      (match go arg with
       | Error _ as err -> err
       | Ok { af_coeffs; af_const } ->
         Ok { af_coeffs = affine_scale (-1.0) af_coeffs;
              af_const = Option.map Float.neg af_const })
    | Ir.UnOp { op; arg } ->
      (match go arg with
       | Error _ as err -> err
       | Ok { af_coeffs = []; af_const } ->
         let c = match af_const with
           | None -> None
           | Some v ->
             (match op with
              | Ir.Exp -> Some (Float.exp v)
              | Ir.Log when v > 0.0 -> Some (Float.log v)
              | Ir.Sqrt when v >= 0.0 -> Some (Float.sqrt v)
              | Ir.Abs -> Some (Float.abs v)
              | Ir.Floor -> Some (Float.floor v)
              | Ir.Ceil -> Some (Float.ceil v)
              | Ir.Sin -> Some (Float.sin v)
              | Ir.Cos -> Some (Float.cos v)
              | Ir.Tanh -> Some (Float.tanh v)
              | _ -> None)
         in
         Ok { af_coeffs = []; af_const = c }
       | Ok _ -> Error "nonlinear unary operation applied to compartment state")
    | Ir.BinOp { op = Ir.Add; left; right } ->
      (match go left, go right with
       | Ok l, Ok r ->
         let af_const = match l.af_const, r.af_const with
           | Some a, Some b -> Some (a +. b) | _ -> None in
         Ok { af_coeffs = affine_merge_add l.af_coeffs r.af_coeffs; af_const }
       | Error e, _ | _, Error e -> Error e)
    | Ir.BinOp { op = Ir.Sub; left; right } ->
      (match go left, go right with
       | Ok l, Ok r ->
         let af_const = match l.af_const, r.af_const with
           | Some a, Some b -> Some (a -. b) | _ -> None in
         Ok { af_coeffs = affine_merge_add l.af_coeffs (affine_scale (-1.0) r.af_coeffs); af_const }
       | Error e, _ | _, Error e -> Error e)
    | Ir.BinOp { op = Ir.Mul; left; right } ->
      (match go left, go right with
       | Ok l, Ok r ->
         if l.af_coeffs = [] && r.af_coeffs = [] then
           let af_const = match l.af_const, r.af_const with
             | Some a, Some b -> Some (a *. b) | _ -> None in
           Ok { af_coeffs = []; af_const }
         else if l.af_coeffs = [] then
           (match l.af_const with
            | Some k -> Ok { af_coeffs = affine_scale k r.af_coeffs; af_const = None }
            | None -> Error "compartment state multiplied by non-constant expression")
         else if r.af_coeffs = [] then
           (match r.af_const with
            | Some k -> Ok { af_coeffs = affine_scale k l.af_coeffs; af_const = None }
            | None -> Error "compartment state multiplied by non-constant expression")
         else
           Error "product of two compartment-dependent expressions"
       | Error e, _ | _, Error e -> Error e)
    | Ir.BinOp { op = Ir.Div; left; right } ->
      (match go left, go right with
       | Ok l, Ok r ->
         if l.af_coeffs = [] && r.af_coeffs = [] then
           let af_const = match l.af_const, r.af_const with
             | Some a, Some b when b <> 0.0 -> Some (a /. b) | _ -> None in
           Ok { af_coeffs = []; af_const }
         else if r.af_coeffs = [] then
           (match r.af_const with
            | Some k when k <> 0.0 ->
              Ok { af_coeffs = affine_scale (1.0 /. k) l.af_coeffs; af_const = None }
            | _ -> Error "compartment state divided by non-constant or zero expression")
         else
           Error "division by compartment-dependent expression"
       | Error e, _ | _, Error e -> Error e)
    | Ir.BinOp { op = _; left; right } ->
      (match go left, go right with
       | Ok { af_coeffs = []; _ }, Ok { af_coeffs = []; _ } ->
         Ok { af_coeffs = []; af_const = None }
       | Error e, _ | _, Error e -> Error e
       | _ -> Error "nonlinear binary operation applied to compartment state")
    | Ir.Cond { pred; then_; else_ } ->
      (match go pred, go then_, go else_ with
       | Ok { af_coeffs = []; _ }, Ok { af_coeffs = []; _ }, Ok { af_coeffs = []; _ } ->
         Ok { af_coeffs = []; af_const = None }
       | Error e, _, _ | _, Error e, _ | _, _, Error e -> Error e
       | _ -> Error "conditional expression depends on compartment state")
    | Ir.Reduce args ->
      let rec check_args = function
        | [] -> Ok { af_coeffs = []; af_const = None }
        | a :: rest ->
          (match go a with
           | Error _ as err -> err
           | Ok { af_coeffs = []; _ } -> check_args rest
           | Ok _ -> Error "min/max depends on compartment state")
      in
      check_args args
  in
  go e

(* Verify that firing an action/transition with compiled stoichiometry `nu`
   changes derived compartment `derived_name` algebraically by `expected_delta`. *)
let check_derived_stoich_consistency ctx ~loc ~site_label ~derived_name
    ~(expected_delta : int) ~(compiled_stoich : (string * int) list) : unit =
  match Hashtbl.find_opt ctx.derived_expanded derived_name with
  | None -> () (* cyclic derived compartment; E201 already emitted *)
  | Some expr ->
    (match analyze_affine_in_state ctx expr with
     | Error reason ->
       Diagnostics.error ctx.diags ~code:"E427" ~loc
         ~message:(Printf.sprintf
           "%s targets derived compartment '%s', whose formula is not proven affine in simulated state (%s)"
           site_label derived_name reason)
         ~hint:(Printf.sprintf
           "a derived compartment used as a transition or transfer destination must be affine in the simulated compartments (e.g. `R : derived = pop(t) - S - E - I`); remove '%s' as a destination or simplify its formula"
           derived_name)
         ()
     | Ok form ->
       let coeff_of c = Option.value ~default:0.0 (List.assoc_opt c form.af_coeffs) in
       let actual =
         List.fold_left (fun acc (c, nu) -> acc +. (coeff_of c *. float_of_int nu))
           0.0 compiled_stoich
       in
       let expected = float_of_int expected_delta in
       if Float.abs (actual -. expected) > 1e-12 then
         Diagnostics.error ctx.diags ~code:"E427" ~loc
           ~message:(Printf.sprintf
             "%s declares %+d into derived compartment '%s', but its formula changes by %+g under the compiled stoichiometry"
             site_label expected_delta derived_name actual)
           ~hint:(Printf.sprintf
             "a destination annotation into derived compartment '%s' must match the algebraic change induced by the transition or transfer (a^T * nu = %d)"
             derived_name expected_delta)
           ())

let expand_transitions_counted ctx =
  let filtered = ref 0 in
  let expanded = List.concat_map (fun tr ->
    check_branch_weights ctx tr;
    let errors_before = count_errors ctx in
    let combos =
      cartesian_product ~loc:(diag_loc_of_ast_ctx ctx tr.trloc) tr.trindices ctx in
    let tr_filtered = ref 0 in
    let family = tr in
    (* One member of the family: the transition(s) [tr] gives under [env].
       [tr] is the family as declared, or one stage copy of a member whose
       source is a staged compartment reached through a compartment binder. *)
    let expand_member ~binder_copy (tr : transition_decl) env =
        let src_names = List.map (resolve_stoich_ref ctx tr env) tr.trsrc in
        (* By here a `via` transition has been desugared by [lower_via_transitions]
           (run before this pass), so the dynamics is always an ordinary `@ rate`.
           A surviving `Via` is a compiler invariant violation, not user error —
           the lowering should have rewritten or removed it. A located E243 (a
           hard error) still blocks the compile rather than emitting a silent
           rate-0 transition; reaching it means the pre-pass missed a case. *)
        let rate_expr =
          match tr.trdyn with
          | Rate e -> e
          | Via (law_name, _) ->
            Diagnostics.error ctx.diags
              ~code:"E001"
              ~loc:(diag_loc_of_ast_ctx ctx tr.trloc)
              ~message:(Printf.sprintf
                "internal error: transition '%s' still carries `via %s(...)` \
                 after staged-residence lowering" tr.trname law_name)
              ~hint:"this is a compiler bug — the `via` lowering pre-pass should \
                     have rewritten this transition; please report it"
              ();
            EConst 0.0
        in
        (* Extract rate wrappers: overdispersed(rate, σ²) or
           deterministic(rate). Any other argument shape is an error (E260):
           letting `overdispersed(rate=foo, sigma=bar)` or `overdispersed(foo)`
           fall through to the final `DrawPoisson` arm would give a pure
           Poisson draw with no diagnostic, and inference under the wrong
           noise model gives biased posteriors. *)
        let tr_loc = diag_loc_of_ast_ctx ctx tr.trloc in
        let validate_draw_shape name args n_expected shape_hint =
          Diagnostics.error ctx.diags
            ~code:"E260"
            ~loc:tr_loc
            ~message:(Printf.sprintf
              "%s() takes %d positional argument%s: %s"
              name n_expected
              (if n_expected = 1 then "" else "s") shape_hint)
            ~hint:(Printf.sprintf
              "saw %d argument%s%s"
              (List.length args)
              (if List.length args = 1 then "" else "s")
              (if List.exists (fun (k, _) -> k <> "") args
               then " (only `noise = <driver>` is accepted as a keyword argument on `overdispersed`)"
               else ""))
            ()
        in
        let raw_rate, draw_method = match rate_expr with
          | EFuncCall ("overdispersed", [("", inner); ("noise", drv_expr)]) ->
            (match resolve_noise_driver_ref ctx env ~tr_loc drv_expr with
             | Some driver -> (inner, Ir.DrawSharedOverdispersed { driver })
             | None        -> (inner, Ir.DrawPoisson))
          | EFuncCall ("overdispersed", [("", inner); ("", var)]) ->
            (match direct_noise_driver_name ctx env var with
             | Some dname ->
               Diagnostics.error ctx.diags ~code:"E389" ~loc:tr_loc
                 ~message:(Printf.sprintf
                   "noise driver '%s' passed positionally to `overdispersed(...)`"
                   dname)
                 ~hint:(Printf.sprintf
                   "use the explicit keyword argument: `overdispersed(rate, noise = %s)`"
                   dname)
                 ();
               (inner, Ir.DrawPoisson)
             | None ->
               let resolved_var = normalize_expr (resolve_expr ctx env var) in
               (inner, Ir.DrawOverdispersed { sigma_sq = resolved_var; sigma_sq_grad = [] }))
          | EFuncCall ("overdispersed", args) ->
            validate_draw_shape "overdispersed" args 2
              "overdispersed(rate, sigma_squared) or overdispersed(rate, noise = driver)";
            (rate_expr, Ir.DrawPoisson)
          | EFuncCall ("deterministic", [("", inner)]) ->
            (inner, Ir.DrawDeterministic)
          | EFuncCall ("deterministic", args) ->
            validate_draw_shape "deterministic" args 1
              "deterministic(rate)";
            (rate_expr, Ir.DrawPoisson)
          | _ -> (rate_expr, Ir.DrawPoisson)
        in
        (* Build one IR transition given resolved destinations and a
           (possibly weight-scaled) raw rate. `name_suffix` gets
           appended to the transition name — used for branches to
           disambiguate `infect` → `infect_symp` / `infect_asym`. *)
        let emit_one dst_refs raw_rate_for_branch name_suffix =
          let dst_names = List.map (resolve_stoich_ref ctx tr env) dst_refs in
          let parts = name_parts_from_bindings tr.trindices env in
          let base_name =
            if parts = [] then tr.trname
            else tr.trname ^ "_" ^ String.concat "_" parts
          in
          let tr_name = match name_suffix with
            | None -> base_name
            | Some s -> base_name ^ "_" ^ s
          in
          (* Derived compartments cannot be transition sources in v1 (E426). *)
          let sim_src_names =
            List.filter (fun n ->
              if Hashtbl.mem ctx.derived_tbl n then begin
                Diagnostics.error ctx.diags ~code:"E426" ~loc:tr_loc
                  ~message:(Printf.sprintf
                    "transition '%s' uses derived compartment '%s' as a source; \
                     derived compartments cannot be transition sources"
                    tr_name n)
                  ~hint:"derived compartments hold no independent state in v1; \
                         model outflows from a simulated compartment instead"
                  ();
                false
              end else true) src_names
          in
          (* Partition destinations into simulated compartments and derived
             compartments (preserving multiplicity of repeated destinations). *)
          let sim_dst_names_rev = ref [] in
          let derived_dst_counts : (string * int) list ref = ref [] in
          let add_derived_dst n =
            let cur = Option.value ~default:0 (List.assoc_opt n !derived_dst_counts) in
            derived_dst_counts :=
              (n, cur + 1) :: List.remove_assoc n !derived_dst_counts
          in
          List.iter (fun n ->
            if Hashtbl.mem ctx.derived_tbl n then add_derived_dst n
            else sim_dst_names_rev := n :: !sim_dst_names_rev
          ) dst_names;
          let sim_dst_names = List.rev !sim_dst_names_rev in
          let derived_dsts = List.rev !derived_dst_counts in
          (* A #[lineage] rate stays fully inlined so the parent
             decomposition can read its Pop structure, which it cannot see
             through a BindingRef. Other transitions hoist the same let. *)
          let rate =
            let prev = ctx.suppress_hoist in
            ctx.suppress_hoist <- tr.trlineage;
            let r = normalize_expr (resolve_expr ctx env raw_rate_for_branch) in
            ctx.suppress_hoist <- prev;
            r
          in
          let raw_entries =
            List.map (fun n -> (n, -1)) sim_src_names
            @ List.map (fun n -> (n,  1)) sim_dst_names
          in
          let stoich = collapse_stoichiometry raw_entries in
          (* Verify stoichiometric consistency for every declared derived
             destination against the compiled simulated stoichiometry. *)
          List.iter (fun (dname, m_r) ->
            check_derived_stoich_consistency ctx ~loc:tr_loc
              ~site_label:(Printf.sprintf "transition '%s'" tr_name)
              ~derived_name:dname ~expected_delta:m_r ~compiled_stoich:stoich
          ) derived_dsts;
          let src_meta = sole_with_sign stoich (-1) in
          let dst_meta = sole_with_sign stoich   1  in
          if stoich = [] && derived_dsts = [] && (sim_src_names <> [] || sim_dst_names <> []) then begin
            Diagnostics.error ctx.diags
              ~code:"E310"
              ~loc:(diag_loc_of_ast_ctx ctx tr.trloc)
              ~message:(Printf.sprintf
                "transition '%s' has no net effect: sources and destinations cancel"
                tr.trname)
              ~hint:"remove catalyst compartments that appear on both sides, \
                     or declare the transition with a non-trivial net stoichiometry"
              ()
          end;
          let origin_kind = infer_origin_kind src_meta dst_meta rate in
          let written = written_source ctx ~family ~binder_copy env name_suffix in
          Option.iter (fun src ->
            ctx.lowered_sources <- (tr_name, src) :: ctx.lowered_sources) written;
          (* A stage copy of a competing exit takes its share of the whole
             compartment cell, so lineage takes every stage of the cell as
             the source, as it takes the cell when it is unstaged. *)
          let lineage_sources =
            if not tr.trlineage then src_names
            else match competing_copy ctx ~family ~binder_copy, tr.trsrc,
                       List.rev tr.trindices with
              | Some (r, _), [ src_ref ], IBind (v, d) :: _ when d = r.res_stage_dim ->
                List.map (fun level ->
                  resolve_stoich_ref ctx tr ((v, level) :: List.remove_assoc v env) src_ref)
                  r.res_stage_levels
              | _ -> src_names
          in
          let lineage =
            resolve_lineage ctx tr ?written ~sources:lineage_sources ~tr_name rate in
          {
            Ir.name            = tr_name;
            Ir.stoichiometry   = stoich;
            Ir.rate            = rate;
            Ir.metadata        = Some {
              Ir.origin_kind        = Some origin_kind;
              Ir.source_compartment = src_meta;
              Ir.dest_compartment   = dst_meta;
            };
            Ir.draw_method     = draw_method;
            Ir.rate_grad       = [];  (* populated later by autodiff pass *)
            Ir.rate_state_grad = [];  (* populated later by the WrtPop pass *)
            Ir.lineage         = lineage;
          }
        in
        (* DstSum gives one transition per combination; DstBranch gives one
           per branch, at rate weight_i * raw_rate. A branch's name suffix is
           its destination compartment's base name, before stratification,
           so the transition names do not depend on index expansion. *)
        match tr.trdst with
        | DstSum dsts -> [emit_one dsts raw_rate None]
        | DstBranch branches ->
          List.map (fun ((dst_ref, weight) : (Ast.stoich_ref * Ast.expr)) ->
            let (dst_base, _idx) = dst_ref in
            let scaled_rate = Ast.EBinOp (Ast.Mul, weight, raw_rate) in
            emit_one [dst_ref] scaled_rate (Some dst_base)
          ) branches
    in
    let results = List.map (fun env ->
      let pass_guard = match family.trguard with
        | None   -> true
        | Some g -> eval_guard ctx env g
      in
      if not pass_guard then (incr filtered; incr tr_filtered; [])
      else match binder_stage_copies ctx family env with
        | None -> expand_member ~binder_copy:None family env
        | Some (r, copies) ->
          List.concat_map (fun (copy, env) ->
            expand_member ~binder_copy:(Some r) copy env) copies
    ) combos in
    check_transition_family_distinct ctx tr ~errors_before
      (List.combine combos results);
    let results = List.concat results in
    ctx.emitted_transitions <-
      (tr.trname, List.map (fun (r : Ir.transition) -> r.name) results)
      :: ctx.emitted_transitions;
    (* Warn if a where guard filtered all combinations to zero transitions *)
    (match tr.trguard with
     | Some g when results = [] && combos <> [] ->
       Diagnostics.warning ctx.diags
         ~code:"W200" ~loc:Diagnostics.no_loc
         ~message:(Printf.sprintf
           "'where' guard in transition '%s' produced 0 transitions"
           tr.trname)
         ~detail:(Printf.sprintf
           "The guard `where %s` filtered all %d combinations."
           (guard_to_string g) (List.length combos))
         ~hint:"Check that the guard variable names match the loop variables."
         ()
     | _ -> ());
    results
  ) ctx.transitions in
  (expanded, !filtered)

(* ── Parameter expansion ─────────────────────────────────────────────────── *)

(* resolve_float_expr_simple / resolve_bounds are defined below, after
   eval_const_expr, so bounds can const-evaluate negative/arithmetic literals
   (e.g. `in [-40, 120]` for an `instant` parameter). *)

let param_kind_to_string = function
  | PRate        -> "rate"
  | PProbability -> "probability"
  | PPositive    -> "positive"
  | PCount       -> "count"
  | PReal        -> "real"
  | PInstant     -> "instant"
  | PDuration    -> "duration"

(* AST parameter kind → typed IR [Ir.param_kind]. [param_kind_to_string]
   serves the IR table's [cell_kind], which is a string. *)
let ir_param_kind_of_ast : Ast.param_type -> Ir.param_kind = function
  | PRate        -> Ir.Rate
  | PProbability -> Ir.Probability
  | PPositive    -> Ir.Positive
  | PCount       -> Ir.Count
  | PReal        -> Ir.Real
  | PInstant     -> Ir.Instant
  | PDuration    -> Ir.Duration

(* The dimension a constant body's unit literals give it: [`Units d] when
   they alone determine it; [`Bare] for bare numbers only; [`Conflict (a, b)]
   when two explicit units disagree in a sum, which no reading of the body
   can rescue; [`Other] when something else decides (a function). *)
let rec literal_units (e : expr) =
  let combine f a b = match a, b with
    | (`Conflict _ as c), _ | _, (`Conflict _ as c) -> c
    | `Units x, `Units y -> `Units (f x y)
    | `Bare, (`Units _ as u) | (`Units _ as u), `Bare -> u
    | `Bare, `Bare -> `Bare
    | _ -> `Other
  in
  match e with
  | EUnit (_, u) -> `Units (unit_lit_to_dim u)
  | EConst _ -> `Bare
  | EUnOp (Neg, a) -> literal_units a
  | EBinOp ((Add | Sub), a, b) ->
    (match literal_units a, literal_units b with
     | `Units x, `Units y when x <> y -> `Conflict (x, y)
     | x, y -> combine (fun x _ -> x) x y)
  | EBinOp (Mul, a, b) ->
    combine (fun (p1, t1) (p2, t2) -> (p1 + p2, t1 + t2)) (literal_units a) (literal_units b)
  | EBinOp (Div, a, b) ->
    (match literal_units a, literal_units b with
     | `Bare, `Units (p, t) -> `Units (-p, -t)
     | x, y -> combine (fun (p1, t1) (p2, t2) -> (p1 - p2, t1 - t2)) x y)
  | EBinOp (Pow, a, EConst n) when Float.is_integer n ->
    (match literal_units a with
     | `Units (p, t) -> let k = int_of_float n in `Units (k * p, k * t)
     | x -> x)
  | _ -> `Other

(* A position that holds a time (a schedule, a window, a delay, a horizon) is
   evaluated to a number in the model's time unit here, before the dimension
   checker runs, so its unit literals are checked here: `after = 21 'per_day`
   would otherwise be read as 21 days. A bare number is a time in model units;
   anything else that is not a unit literal is left to the checks of its
   position. *)
let report_time_units ctx ~loc ~what units =
  let show (p, t) = Dimcheck.display_dim (Dimcheck.make p t) in
  match units with
  | `Units (0, 1) | `Bare | `Other -> ()
  | `Units d ->
    Diagnostics.error ctx.diags ~code:"E315" ~loc
      ~message:(Printf.sprintf "%s must be a time, but its unit literal has dimension %s"
                  what (show d))
      ~hint:"write it with a time unit ('days, 'weeks, ...) or as a bare number in the model's time unit"
      ()
  | `Conflict (a, b) ->
    Diagnostics.error ctx.diags ~code:"E315" ~loc
      ~message:(Printf.sprintf "%s: its unit literals disagree, %s combined with %s"
                  what (show a) (show b))
      ()

let check_time_units ctx ~loc ~what (e : expr) =
  report_time_units ctx ~loc ~what (literal_units e)

(* Full resolve_float_expr: tries AST const-eval first, then IR reduction.
   Errors if neither produces a constant. *)
let resolve_float_expr ctx e =
  if is_const_expr e then eval_const_expr ctx e
  else
    let ir = normalize_expr (resolve_expr ctx [] e) in
    match ir with
    | Ir.Const f -> f
    | _ ->
      Diagnostics.error ctx.diags
        ~code:"E401" ~loc:Diagnostics.no_loc
        ~message:"expected a constant expression"
        ~detail:"This position requires a compile-time constant (number or \
                 arithmetic of constants). Parameters and compartments are \
                 not allowed here."
        ~hint:"Use a numeric literal or arithmetic of literals."
        ();
      0.0

(* ── Constant-expression dimension ───────────────────────────────────────── *)

(* The net (population, time) dimension of a constant expression, so a bare
   `1e-8 'days`, a composed `(1e-8) 'days` and `0.5 * 1 'day` all have
   dimension T. `None` means unknown (a sub-term is not a unit-bearing
   constant, e.g. a named binding), which is not the same as dimensionless.

   Used where the dimension checker does not reach, at positions folded at
   compile time: the `simulate` block's rk45 tolerances, observation-anchor
   offsets, and the unitless test of [check_instant_misuse]. *)
let rec const_expr_dim (e : expr) : (int * int) option =
  match e with
  | EConst _       -> Some (0, 0)
  | EUnit (_, u)   -> Some (unit_lit_to_dim u)
  | EUnOp ((Neg | Total), a) -> const_expr_dim a
  | EBinOp ((Add | Sub), a, b) ->
    (match const_expr_dim a, const_expr_dim b with
     | Some da, Some db when da = db -> Some da
     | _ -> None)
  | EBinOp (Mul, a, b) ->
    (match const_expr_dim a, const_expr_dim b with
     | Some (pa, ta), Some (pb, tb) -> Some (pa + pb, ta + tb)
     | _ -> None)
  | EBinOp (Div, a, b) ->
    (match const_expr_dim a, const_expr_dim b with
     | Some (pa, ta), Some (pb, tb) -> Some (pa - pb, ta - tb)
     | _ -> None)
  | _ -> None

(* ── Observation anchors ─────────────────────────────────────────────────── *)

(* `last_obs` / `first_obs` are ordinary identifiers everywhere in the DSL (an
   undeclared one is E100) except at the positions listed on [anchor_class].
   [classify_anchor] is the only function that reads them as anchors, so those
   positions accept one grammar. *)

(** What [classify_anchor] found in an expression at one of the positions
    that accept the observation anchors [first_obs] and [last_obs]:
    [simulate { from }]; [simulate { to }], the model's or a scenario's; an
    entry of a forcing's
    [breakpoints]; an end of a forcing's [window]; and the time argument of
    [value_at].

    {@camdl[
      simulate { from = 0 'days  to = last_obs + 4 'weeks }
    ]} *)
type anchor_class =
  | AnchorNone
      (** The expression mentions no anchor; the caller treats it as an
          ordinary time. *)
  | AnchorAt of Ir.anchored_time
      (** A well-formed anchor, with its offset folded to model time
          units. *)
  | AnchorBad
      (** The expression mentions an anchor but is not a legal anchor
          expression, such as [2 * last_obs]. The diagnostic has been
          emitted, so the caller adds none. *)

let anchor_of_ident = function
  | "first_obs" -> Some Ir.AnchorFirst
  | "last_obs"  -> Some Ir.AnchorLast
  | _           -> None

(* Does this expression mention an observation anchor anywhere? Used to tell
   "not an anchor at all" (leave alone) from "an anchor in a shape we refuse"
   (diagnose), so a typo like `2 * last_obs` cannot fall through to E100 and
   read as an undeclared-name problem. *)
let rec mentions_obs_anchor = function
  | EIdent (s, _) -> anchor_of_ident s <> None
  | EBinOp (_, a, b) -> mentions_obs_anchor a || mentions_obs_anchor b
  | EUnOp (_, e) -> mentions_obs_anchor e
  | ECond (p, a, b) ->
    mentions_obs_anchor p || mentions_obs_anchor a || mentions_obs_anchor b
  | EFuncCall (_, args) -> List.exists (fun (_, e) -> mentions_obs_anchor e) args
  | EList es -> List.exists mentions_obs_anchor es
  | _ -> false

(* Does the offset expression carry a calendar unit ('months / 'years)? Those
   are not a constant number of days, and an anchor is an instant whose date
   is known only at run time, so `last_obs + 6 'months` is refused (E321) as a
   calendar step from any run-time base is. Refused only under an origin,
   matching E321's scope. *)
let rec mentions_calendar_unit = function
  | EUnit (_, (Months | Years)) -> true
  | EUnOp (_, e) -> mentions_calendar_unit e
  | EBinOp (_, a, b) -> mentions_calendar_unit a || mentions_calendar_unit b
  | _ -> false

let time_env ctx =
  Time_typing.env_of_ctx ~let_tbl:ctx.let_tbl ~param_decls:ctx.param_decls

(* The affine day-equivalent of a calendar duration, for the hints that offer a
   fixed span. Folded from the literal, so `5 'years` suggests 1826 days and
   `5 'months` suggests 152; a fixed suggestion would silently understate
   a year-valued offset 12-fold, and the model it produces compiles and runs.

   Folds without emitting: `resolve_float_expr` reports E401 on a non-constant,
   and a hint must not manufacture a second diagnostic. `let` bindings are
   followed so the laundered form (`let d = 6 'months`) is suggested as
   precisely as the literal.

   Returns the duration that was folded alongside its day count, so a laundered
   offset reports `(≈ 6 'months)` rather than `(≈ d)`; the parenthetical exists
   so a reader can check the conversion, which the binding's name does not let
   them do. *)
let rec calendar_span_days ctx e =
  match e with
  | EIdent (name, _) ->
    (match Hashtbl.find_opt ctx.let_tbl name with
     | Some lb when not (Hashtbl.mem ctx.cyclic_lets name) -> calendar_span_days ctx lb.lbody
     | Some _ | None -> None)
  | _ when is_const_expr e ->
    (* `eval_const_expr` yields model-time units; the hint is in days. *)
    let days = eval_const_expr ctx e *. days_per ctx.time_unit in
    (* Only a span the modeller can actually paste. A sub-day or negative fold
       has no honest `<n> 'days` spelling. *)
    if Float.is_finite days && days >= 1.0
    then Some (int_of_float (Float.round days), Time_typing.show_short e)
    else None
  | _ -> None

(* ── Calendar durations in instant positions ─────────────────────────────────
   Under an origin a date position (an instant) holds a date. One whole-number
   calendar step from a date the compiler knows is resolved to that calendar
   date by the one-step calendar rule ([Calendar_reading]); every other
   calendar duration in an instant position is refused (E321), and the hint
   names the explicit form. A refusal from a base known only at run time (model
   time `t`, an `instant` parameter, an observation anchor) says why no
   calendar form exists there. *)

(* A `let` with a scalar body, followed to that body (once, through any chain);
   anything else is returned as written. *)
let rec inline_scalar_let ctx (e : expr) : expr =
  match e with
  | EIdent (n, _) when not (Hashtbl.mem ctx.cyclic_lets n) ->
    (match Hashtbl.find_opt ctx.let_tbl n with
     | Some lb when lb.lindices = [] && lb.lshape = None -> inline_scalar_let ctx lb.lbody
     | Some _ | None -> e)
  | _ -> e

(* Does [e] hold a `'months` or `'years` literal, directly or through a `let`?
   The count of `add_calendar_*` and the cadence keywords of `date_range` are
   not durations and are not searched; their date arguments are. *)
let rec mentions_calendar_duration ctx (e : expr) : bool =
  let go = mentions_calendar_duration ctx in
  let positional args = List.filter_map (fun (k, a) -> if k = "" then Some a else None) args in
  match e with
  | EUnit (_, (Months | Years)) -> true
  | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> false
  | EIdent (n, _) | EIndex (n, _, _) ->
    (* A `let` whose body is itself an instant moved by a calendar duration is
       refused at the `let` (the ordinary-expression walk); only a `let` of a
       duration carries its calendar literal into the position that uses it. *)
    (not (Hashtbl.mem ctx.cyclic_lets n))
    && (match Hashtbl.find_opt ctx.let_tbl n with
        | Some lb ->
          Time_typing.classify (time_env ctx) lb.lbody <> Time_typing.TInstant
          && go lb.lbody
        | None -> false)
  | EFuncCall ("date", _) -> false
  | EFuncCall (("add_calendar_months" | "add_calendar_years"), args) ->
    (match positional args with d :: _ -> go d | [] -> false)
  | EFuncCall ("date_range", args) -> List.exists go (positional args)
  | EFuncCall (_, args) -> List.exists (fun (_, a) -> go a) args
  | EBinOp (_, a, b) | ERange (a, b) -> go a || go b
  | EUnOp (_, a) -> go a
  | ECond (_, a, b) -> go a || go b
  | (ESum (_, _, _, b, _) | ESumStages (_, _, b, _)) -> go b
  | EList es -> List.exists go es

(* The first `'months` / `'years` literal in [e], through `let`s, searched as
   [mentions_calendar_duration] searches: what a compound refusal names. *)
let rec first_calendar_literal ctx (e : expr) : expr option =
  let go = first_calendar_literal ctx in
  let first = List.find_map go in
  let positional args = List.filter_map (fun (k, a) -> if k = "" then Some a else None) args in
  match e with
  | EUnit (_, (Months | Years)) -> Some e
  | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> None
  | EIdent (n, _) | EIndex (n, _, _) ->
    if Hashtbl.mem ctx.cyclic_lets n then None
    else (match Hashtbl.find_opt ctx.let_tbl n with
        | Some lb when Time_typing.classify (time_env ctx) lb.lbody <> Time_typing.TInstant ->
          go lb.lbody
        | Some _ | None -> None)
  | EFuncCall ("date", _) -> None
  | EFuncCall (("add_calendar_months" | "add_calendar_years"), args) ->
    (match positional args with d :: _ -> go d | [] -> None)
  | EFuncCall ("date_range", args) -> first (positional args)
  | EFuncCall (_, args) -> first (List.map snd args)
  | EBinOp (_, a, b) | ERange (a, b) -> first [a; b]
  | EUnOp (_, a) -> go a
  | ECond (_, a, b) -> first [a; b]
  | (ESum (_, _, _, b, _) | ESumStages (_, _, b, _)) -> go b
  | EList es -> first es

(** An instant known only when the model runs, such as [t], as a refusal
    of a calendar duration that moves it names it: [rb_name] as the model
    writes it, and [rb_desc] what it is, as ["the model time"]. *)
type runtime_base = { rb_name : string; rb_desc : string }

(* E321 from a run-time base. [what] is the position, omitted where the base
   already names it (an offset from `t`). *)
let refuse_runtime_calendar ctx ~loc ?what ~(base : runtime_base) (shown : expr) =
  Diagnostics.error ctx.diags ~code:"E321" ~loc
    ~message:(Printf.sprintf
      "calendar duration `%s`%s cannot move `%s`, %s, whose date is known only \
       when the model runs"
      (Time_typing.show_short shown)
      (match what with Some w -> " in " ^ w | None -> "")
      base.rb_name base.rb_desc)
    ~hint:(Printf.sprintf
      "a calendar month from a date depends on which date it is, and the one-step \
       calendar rule resolves a step only from a date known when the model \
       compiles. State the offset in %s."
      (match calendar_span_days ctx shown with
       | Some (days, rendered) -> Printf.sprintf "days: `%d 'days` (≈ %s)" days rendered
       | None -> "'days or 'weeks, which are fixed spans"))
    ()

(* `k 'months` or `k 'years` (possibly negated, possibly through a `let`):
   the signed count and its unit. *)
let rec calendar_literal ctx (e : expr) : (float * unit_lit) option =
  match inline_scalar_let ctx e with
  | EUnit (k, ((Months | Years) as u)) -> Some (k, u)
  | EUnOp (Neg, x) -> Option.map (fun (k, u) -> (-. k, u)) (calendar_literal ctx x)
  | _ -> None

(* ── The refusals of the one-step calendar rule ── *)

(* A count of calendar months, and of days, in words: "a year", "18 months",
   "3 days back". *)
let months_words n =
  let a = abs n in
  let w =
    if a mod 12 = 0 then (if a = 12 then "a year" else Printf.sprintf "%d years" (a / 12))
    else if a = 1 then "a month" else Printf.sprintf "%d months" a
  in
  if n < 0 then w ^ " back" else w

let days_words n =
  let a = abs n in
  let w = if a = 1 then "a day" else Printf.sprintf "%d days" a in
  if n < 0 then w ^ " back" else w

(* The explicit call for one step of [n] months from the base spelled [code]. *)
let calendar_call code n =
  if n mod 12 = 0 then Printf.sprintf "add_calendar_years(%s, %d)" code (n / 12)
  else Printf.sprintf "add_calendar_months(%s, %d)" code n

(* The first date, from 1 January of [from]'s year and over five years, at
   which [f] and [g] differ: the base a note shows when the modeller's own base
   happens to make two readings agree. *)
let calendar_witness ~(from : Calendar_reading.ymd) ~f ~g =
  let (y, _, _) = from in
  let start = days_of_date y 1 1 in
  let rec go i =
    if i > 5 * 366 then None
    else
      let d = ymd_of_days (start + i) in
      if f d <> g d then Some d else go (i + 1)
  in
  go 0

(* E321 for one refusal of the rule. [e] is the position's expression, [what]
   the position. *)
let report_calendar_refusal ctx ~loc ~what (anchor : Calendar_reading.anchor) (e : expr)
    (r : Calendar_reading.refusal) =
  let module C = Calendar_reading in
  let show = C.show_ymd in
  let error ?detail ~message ~hint () =
    Diagnostics.error ctx.diags ~code:"E321" ~loc ~message ?detail ~hint ()
  in
  let base_ymd b = Option.value (C.ymd_of_base anchor b) ~default:anchor.C.origin in
  let whole_days d = Float.is_integer d && Float.abs d < 1e6 in
  match r with
  | C.Calendar_from_runtime { shown; name; desc } ->
    refuse_runtime_calendar ctx ~loc ~what ~base:{ rb_name = name; rb_desc = desc } shown
  | C.Fractional_months { shown; _ } ->
    error
      ~message:(Printf.sprintf "`%s` in %s is not a whole number of calendar months"
                  (Time_typing.show_source shown) what)
      ~hint:(Printf.sprintf
        "under the one-step calendar rule a month counted from a date is a calendar \
         step, and a calendar step is a whole number of months. Write a whole number \
         of months, or state the offset in %s."
        (match calendar_span_days ctx shown with
         | Some (days, _) -> Printf.sprintf "days: `%d 'days`" days
         | None -> "'days or 'weeks"))
      ()
  | C.Mixed { base; months; days } ->
    let b = base_ymd base in
    let unit_word =
      if months mod 12 = 0 then (if abs months = 12 then "year" else "years")
      else if abs months = 1 then "month" else "months"
    in
    let days_lit =
      Printf.sprintf "%s %s 'days" (if days < 0.0 then "-" else "+")
        (Time_typing.show_short (EConst (Float.abs days)))
    in
    let calendar_first = Printf.sprintf "%s %s" (calendar_call (C.base_code base) months) days_lit in
    let detail, days_first =
      if not (whole_days days) then (None, None)
      else
        let n = int_of_float days in
        let cal_first ymd = C.add_days (C.add_months ymd months) n in
        let day_first ymd = C.add_months (C.add_days ymd n) months in
        let orders ymd =
          Printf.sprintf "%s and then %s is %s; %s and then %s is %s"
            (months_words months) (days_words n) (show (cal_first ymd))
            (days_words n) (months_words months) (show (day_first ymd))
        in
        let note =
          if cal_first b <> day_first b then Printf.sprintf "from %s, %s" (show b) (orders b)
          else match calendar_witness ~from:b ~f:cal_first ~g:day_first with
            | Some w ->
              Printf.sprintf "from %s both orders give %s, but from %s %s"
                (show b) (show (cal_first b)) (show w) (orders w)
            | None -> Printf.sprintf "from %s both orders give %s" (show b) (show (cal_first b))
        in
        (Some note,
         Some (calendar_call (Printf.sprintf "date(%S)" (show (C.add_days b n))) months))
    in
    error ?detail
      ~message:(Printf.sprintf
        "`%s` in %s mixes a calendar step with a number of days, and which comes \
         first changes the date" (Time_typing.show_source e) what)
      ~hint:(Printf.sprintf
        "the one-step calendar rule resolves a single calendar step, not one combined \
         with days. Write the order you mean: `%s` takes the %s first; %s"
        calendar_first unit_word
        (match days_first with
         | Some d -> Printf.sprintf "for the days first, write the shifted date: `%s`." d
         | None -> "for the days first, write the date the days lead to."))
      ()
  | C.Two_calendar_steps { base; steps } ->
    let b = base_ymd base in
    let total = List.fold_left ( + ) 0 steps in
    let stepwise ymd = List.fold_left C.add_months ymd steps in
    let at_once ymd = C.add_months ymd total in
    let count = match List.length steps with
      | 2 -> "two" | 3 -> "three" | 4 -> "four" | n -> string_of_int n in
    let steps_phrase = match steps with
      | k :: rest when List.for_all (( = ) k) rest ->
        Printf.sprintf "%s steps of %d months" count k
      | _ ->
        let rec join = function
          | [] -> "" | [k] -> string_of_int k
          | [k; l] -> Printf.sprintf "%d and %d" k l
          | k :: rest -> Printf.sprintf "%d, %s" k (join rest)
        in
        Printf.sprintf "steps of %s months" (join steps)
    in
    let both ymd =
      Printf.sprintf "%s steps give %s and one step gives %s"
        count (show (stepwise ymd)) (show (at_once ymd))
    in
    (* Where the modeller's base makes the two agree, the note shows a base
       where they do not: the last day of the month that the first step lands
       in February from, else the first such date. *)
    let witness () =
      let (y, _, _) = b in
      let first = match steps with k :: _ -> k | [] -> 0 in
      let m = ((((1 - first) mod 12) + 12) mod 12) + 1 in
      let w = (y, m, days_in_month y m) in
      if stepwise w <> at_once w then Some w
      else calendar_witness ~from:b ~f:stepwise ~g:at_once
    in
    let note =
      if stepwise b <> at_once b then Printf.sprintf "from %s %s" (show b) (both b)
      else match witness () with
        | Some w ->
          Printf.sprintf "from %s both give %s, but from %s %s"
            (show b) (show (stepwise b)) (show w) (both w)
        | None -> Printf.sprintf "from %s both give %s" (show b) (show (stepwise b))
    in
    let code = C.base_code base in
    let one =
      if total = 0 then code
      else Printf.sprintf "%s %s %d 'months" code (if total < 0 then "-" else "+") (abs total)
    in
    let nested =
      List.fold_left (fun acc k -> Printf.sprintf "add_calendar_months(%s, %d)" acc k) code steps
    in
    error ~detail:note
      ~message:(Printf.sprintf
        "`%s` in %s takes %s calendar steps, and %s are not one step of %d"
        (Time_typing.show_source e) what count steps_phrase total)
      ~hint:(Printf.sprintf
        "the one-step calendar rule resolves a single calendar step. Write one step, \
         `%s`, or nest the steps you mean: `%s`." one nested)
      ()
  | C.Not_one_step ->
    let shown = Option.value (first_calendar_literal ctx e) ~default:e in
    let is_duration = match Time_typing.classify (time_env ctx) e with
      | Time_typing.TInstant -> false
      | Time_typing.TExact | Time_typing.TCalendar | Time_typing.TOther -> true
    in
    error
      ~message:(Printf.sprintf
        "calendar duration `%s` in %s is not one calendar step from a date the \
         compiler knows" (Time_typing.show_short shown) what)
      ~hint:(Printf.sprintf
        "the one-step calendar rule resolves `d + k 'months` with `d` a date known \
         when the model compiles and `k` a whole number. Write each calendar step \
         with `add_calendar_months(d, n)` or `add_calendar_years(d, n)`, or state the \
         offset as a fixed span%s"
        (match (if is_duration then calendar_span_days ctx e else None) with
         | Some (days, rendered) -> Printf.sprintf ": `%d 'days` (≈ %s)." days rendered
         | None -> " in 'days or 'weeks."))
      ()

(* E321 for a calendar duration in an instant position that the one-step
   calendar rule does not resolve; [true] if it fired. *)
let refuse_calendar_instant ctx ~loc ~what (e : expr) : bool =
  if ctx.origin = None || not (mentions_calendar_duration ctx e) then false
  else
    match Calendar_reading.anchor_of_ctx ctx with
    (* An invalid origin is reported where it is declared. *)
    | None -> false
    | Some anchor ->
      (match Calendar_reading.resolve_days anchor (Calendar_reading.read ctx e) with
       | Ok _ -> false
       | Error r -> report_calendar_refusal ctx ~loc ~what anchor e r; true)

(* E360 alone, at one instant position: the arithmetic an instant does not
   have, such as the sum of two instants. E321 there is
   [refuse_calendar_instant]'s. *)
let check_instant_misuse ?(children = Time_typing.subexprs) ctx ~loc ~context (e : expr) =
  if ctx.origin <> None then
    Time_typing.walk_instant_misuse ~children (time_env ctx) e
      ~unitless:(fun off -> const_expr_dim off = Some (0, 0))
      ~on_hit:(fun misuse node ->
        Diagnostics.error ctx.diags ~code:"E360" ~loc
          ~message:(Printf.sprintf
            "`%s` %s in %s; that has no meaning as a time"
            (Time_typing.show_short node)
            (Time_typing.describe_instant_misuse misuse) context)
          ~hint:(Time_typing.hint_instant_misuse misuse)
          ())

(* `~what` names the position in every message ("`simulate { to }`", "a
   `breakpoints` entry", "`value_at`'s time argument"); `~example` is a correct
   spelling for that position. *)
let classify_anchor ctx ~what ~example ~loc (e : expr) : anchor_class =
  let bad ?(code = "E335") ~message ~hint () =
    Diagnostics.error ctx.diags ~code ~loc ~message ~hint ();
    AnchorBad
  in
  (* The offset: a constant duration, folded to model time units here so the
     compiled model carries no unit interpretation. *)
  let offset ~anchor ~sign off =
    if ctx.origin <> None && mentions_calendar_unit off then begin
      let name = match anchor with Ir.AnchorFirst -> "first_obs" | Ir.AnchorLast -> "last_obs" in
      refuse_runtime_calendar ctx ~loc ~what
        ~base:{ rb_name = name; rb_desc = "an observation anchor" } off;
      AnchorBad
    end else
      match const_expr_dim off with
      | Some (0, 1) ->
        AnchorAt { Ir.anchor; offset = sign *. resolve_float_expr ctx off }
      | Some (0, 0) ->
        bad
          ~message:(Printf.sprintf
            "the offset on an observation anchor in %s must carry a duration \
             unit; a bare number has no unit to interpret" what)
          ~hint:(Printf.sprintf "write %s" example) ()
      | Some _ ->
        bad
          ~message:(Printf.sprintf
            "the offset on an observation anchor in %s must be a duration \
             (dimension T); this one is not" what)
          ~hint:(Printf.sprintf "write %s" example) ()
      | None ->
        bad
          ~message:(Printf.sprintf
            "the offset on an observation anchor in %s must be a CONSTANT \
             duration — it is folded at compile time, so it cannot depend on a \
             parameter or a binding" what)
          ~hint:(Printf.sprintf "write %s" example) ()
  in
  match e with
  | EIdent (s, _) when anchor_of_ident s <> None ->
    AnchorAt { Ir.anchor = Option.get (anchor_of_ident s); offset = 0.0 }
  | EBinOp (Add, EIdent (s, _), off) when anchor_of_ident s <> None ->
    offset ~anchor:(Option.get (anchor_of_ident s)) ~sign:1.0 off
  | EBinOp (Sub, EIdent (s, _), off) when anchor_of_ident s <> None ->
    offset ~anchor:(Option.get (anchor_of_ident s)) ~sign:(-1.0) off
  | _ when mentions_obs_anchor e ->
    bad
      ~message:(Printf.sprintf
        "an observation anchor in %s must be the whole term, optionally plus \
         or minus a constant duration — it cannot be combined into a larger \
         expression" what)
      ~hint:(Printf.sprintf "write %s" example) ()
  | _ -> AnchorNone

(* Resolve a bound expression to a float. Bounds are compile-time constants:
   a numeric literal or arithmetic of literals, possibly negative (e.g. a
   seed time `tau : instant in [-40, 120]` that may fall before the origin).
   Const-evaluates via `eval_const_expr` so negated and arithmetic literals
   resolve; a bound that does not fold to a constant gives 0.0, with no
   diagnostic from this function. *)
let resolve_float_expr_simple ctx e =
  if is_const_expr e then eval_const_expr ctx e
  else
    match normalize_expr (resolve_expr ctx [] e) with
    | Ir.Const f -> f
    | _ -> 0.0

(* ── Time positions: the checks every kind shares ────────────────────────────
   Under an origin, an instant moved by a calendar duration (E321) and the
   arithmetic an instant does not have (E360) are refused wherever they are
   written. [check_instant_arithmetic] judges one expression;
   the [Lower] functions below run it on their own position, and
   [check_surface_time_typing] runs it on every ordinary expression. *)

(* E321 (an instant plus or minus a calendar duration) and E360 at every
   node of [e] the walk reaches. [children]
   chooses which sub-expressions it descends into: an ordinary expression's
   walk skips the time positions inside it, which their own [Lower] function
   judges. *)
let check_instant_arithmetic ?(children = Time_typing.subexprs) ctx ~loc ~context e =
  if ctx.origin <> None then begin
    let env = time_env ctx in
    Time_typing.walk_rule1 ~children env e ~on_hit:(fun ~lhs ~rhs ->
      let bad = match Time_typing.classify env lhs, Time_typing.classify env rhs with
        | Time_typing.TCalendar, _ -> lhs
        | _, Time_typing.TCalendar -> rhs
        | _ -> rhs
      in
      Diagnostics.error ctx.diags ~code:"E321" ~loc
        ~message:(Printf.sprintf
          "calendar duration `%s` cannot translate an instant in %s"
          (Time_typing.show_short bad) context)
        ~hint:(Time_typing.hint_calendar_plus_instant
                ~exact_fn:(Time_typing.calendar_exact_fn bad)
                (calendar_span_days ctx bad))
        ());
    check_instant_misuse ~children ctx ~loc ~context e
  end

(** The warning a time position gives when it is written as a bare number
    in a model with an origin, where the number is read in the model's time
    unit from the origin: [bw_code] is W324 for [simulate { from }] and
    [{ to }] and W325 for an intervention's or event's schedule entry or
    [value_at]'s time,
    [bw_subject] the position as the message quotes it, such as
    [`to = 365`], and [bw_hint] the hint.

    {@camdl[
      simulate { from = 0  to = 365 }
    ]} *)
type bare_warning = { bw_code : string; bw_subject : string; bw_hint : string }

let warn_bare_numeric ctx ~loc (w : bare_warning) e =
  if ctx.origin <> None && Time_typing.is_bare_number e then
    Diagnostics.warning ctx.diags ~code:w.bw_code ~loc
      ~message:(Printf.sprintf
        "%s is a bare number in a time position with \
         `origin = date(...)` declared — interpreted as \
         internal-time units from origin" w.bw_subject)
      ~hint:w.bw_hint
      ()

(* The `field = value` subject that W324 and W325 quote. *)
let bare_field ~code ~field ~hint e =
  { bw_code = code; bw_hint = hint;
    bw_subject = Printf.sprintf "`%s = %s`" field (Time_typing.show_short e) }

(* E322: a calendar duration where one fixed step is folded. *)
let check_calendar_cadence ctx ~loc ~field ~hint e =
  if ctx.origin <> None then
    match Time_typing.classify (time_env ctx) e with
    | Time_typing.TCalendar ->
      Diagnostics.error ctx.diags ~code:"E322" ~loc
        ~message:(Printf.sprintf
          "calendar duration `%s` in recurring schedule `%s = ...`"
          (Time_typing.show_short e) field)
        ~hint ()
    | _ -> ()

(* The dimension of closed IR arithmetic, read from its unit literals: none
   ([No_units], only bare numbers), one ([Units (p, t)], exponents of population
   and time), or two that disagree in a sum ([Mixed_units], which no reading
   rescues). *)
type closed_dim = No_units | Units of (int * int) | Mixed_units

(* The value and dimension of [ir] when it is closed arithmetic over constants
   and unit literals (`origin + 2 'weeks` resolves to one); [None] otherwise.
   The one compile-time folder: [fold_closed_ir] is its value, and
   [closed_time_value] its value when the dimension is a time. *)
let rec fold_closed_ir_dim (ir : Ir.expr) : (float * closed_dim) option =
  match ir with
  | Ir.Const f -> Some (f, No_units)
  | Ir.UnitLiteral { value; dim_p; dim_t; _ } -> Some (value, Units (dim_p, dim_t))
  | Ir.UnOp { op = Ir.Neg; arg } ->
    Option.map (fun (v, d) -> (Float.neg v, d)) (fold_closed_ir_dim arg)
  | Ir.BinOp { op; left; right } ->
    (match fold_closed_ir_dim left, fold_closed_ir_dim right with
     | Some (a, da), Some (b, db) ->
       let sum = match da, db with
         | Mixed_units, _ | _, Mixed_units -> Mixed_units
         | Units x, Units y when x <> y -> Mixed_units
         | (Units _ as d), _ | No_units, d -> d
       in
       let prod f = match da, db with
         | Mixed_units, _ | _, Mixed_units -> Mixed_units
         | No_units, No_units -> No_units
         | _ ->
           let z = function Units d -> d | No_units | Mixed_units -> (0, 0) in
           Units (f (z da) (z db))
       in
       (match op with
        | Ir.Add -> Some (a +. b, sum)
        | Ir.Sub -> Some (a -. b, sum)
        | Ir.Mul -> Some (a *. b, prod (fun (p1, t1) (p2, t2) -> (p1 + p2, t1 + t2)))
        | Ir.Div -> Some (a /. b, prod (fun (p1, t1) (p2, t2) -> (p1 - p2, t1 - t2)))
        | _ -> None)
     | _ -> None)
  | _ -> None

(* A compile-time time value folded to model units: a constant expression, or
   one whose resolved IR is closed arithmetic over constants and unit literals.
   Whatever its dimension; a caller that needs a time checks it. *)
let fold_closed_ir (ir : Ir.expr) : float option =
  Option.map fst (fold_closed_ir_dim ir)

(* The value of a compile-time time, [ir] closed over constants and unit
   literals, when its unit literals give it the dimension of a time (or it
   has none, a bare number in model time units); [None] otherwise. An
   intervention's `at [...]` entry is emitted as a number only when this
   holds, so an entry with the wrong unit (`at [10 'per_day]`) stays an
   expression and the dimension checker reports it (E315) at its source,
   as it does for a parameter-dependent entry. *)
let closed_time_value (ir : Ir.expr) : float option =
  match fold_closed_ir_dim ir with
  | Some (v, (No_units | Units (0, 1))) -> Some v
  | Some (_, (Units _ | Mixed_units)) | None -> None

(* ── Lower: the lowering functions of each time-position kind ───────────── *)

(** The functions that turn a time position into a number or an IR
    expression, each applying the rule of its position's kind. *)
module Lower = struct
  (** The functions that turn a time position, an {!Ast.Time_pos.t}, into a
      number or an IR expression, each applying the rule of its position's
      kind.

      The type of each function names the kind it accepts: [instant_const]
      takes an [instant Time_pos.t], [cadence] a [cadence Time_pos.t], and so
      on, so a position cannot be lowered by another kind's rule. Each
      function judges its position the first time it is lowered, through
      [judge], which runs the kind's checks and records in the context's
      [lowered] table whether they refused it; a later lowering of the same
      position reads the record and does not run the checks again. A
      function returns a value even when its position is refused, a placeholder
      where no value exists, so that a model with several mistakes reports
      them all.

      The rules, under an origin: an instant may be one calendar step from
      a known date, resolved by {!Calendar_reading}, and is otherwise
      refused a calendar duration (E321), and refused arithmetic an instant
      does not have (E360); a cadence and an [at_day] phase are refused a
      calendar duration (E322); a run-time offset and a span are refused one
      (E321); a length and a sinusoidal phase read one as its average.
      Without an origin there is no calendar and none of these refusals
      applies. *)

  let key (p : _ Time_pos.t) =
    (Time_pos.kind_name p.Time_pos.kind, Time_pos.loc p, Time_pos.expr p)

  (* Run [checks] the first time [p] is lowered; record whether it refused. *)
  let judge ctx p (checks : unit -> bool) : bool =
    let k = key p in
    match Hashtbl.find_opt ctx.lowered k with
    | Some refused -> refused
    | None ->
      let refused = checks () in
      Hashtbl.replace ctx.lowered k refused;
      refused

  let loc ctx p = diag_loc_of_ast_ctx ctx (Time_pos.loc p)

  (* The value of a constant time position, in model time units. *)
  let fold ctx e = resolve_float_expr ctx e

  (* The value of a compile-time instant. Beyond [fold], instant arithmetic
     whose resolved IR is closed over constants and unit literals folds too
     (`origin + 90 'days`, `date("2020-03-01") + 7 'days`), as an
     intervention's `at [...]` entry does. *)
  let fold_instant ctx e =
    if is_const_expr e then eval_const_expr ctx e
    else
      match fold_closed_ir (normalize_expr (resolve_expr ctx [] e)) with
      | Some f -> f
      | None -> resolve_float_expr ctx e

  (* ── Instants ── *)

  (** An instant position after lowering, by the form the position allows:
      [instant_horizon] returns [At], [At_anchor] or [At_bad], and
      [instant_expr] returns [At_expr], [At_anchor] or [At_bad]. *)
  type instant_value =
    | At        of float
        (** A time known at compile time, in model time units. *)
    | At_expr   of Ir.expr
        (** A resolved IR expression, as for a [breakpoints] entry. *)
    | At_anchor of Ir.anchored_time
        (** An observation anchor with a fixed offset,
            [last_obs + 4 'weeks], resolved when the data are known. *)
    | At_bad
        (** An anchor in a form that is refused, such as [2 * last_obs]. The
            diagnostic has been reported, and the caller lowers a
            placeholder. *)

  (* The expression an instant position is lowered from: the calendar date the
     one-step calendar rule resolves, or the expression as written. The date
     is the model-time constant `add_calendar_months` lowers to (the day count
     over the days per `time_unit`, the same division), so `at [6 'months]`
     and `at [add_calendar_months(origin, 6)]` compile to the same IR and the
     same run identity. *)
  let lowered ctx (p : Time_pos.instant Time_pos.t) =
    match Calendar_reading.calendar_step_days ctx (Time_pos.expr p) with
    | Some days -> EConst (days /. days_per ctx.time_unit)
    | None -> Time_pos.expr p

  (* The unit check of an instant folded to a number. When its unit literals
     alone decide its dimension, the AST check ([check_time_units]) decides.
     When something else is in the expression (`origin + 10 'per_day`,
     `date("2020-03-01") + 1 'per_day`), the dimension of its resolved IR
     decides, read from the unit literals of that closed arithmetic
     ([fold_closed_ir_dim]), the rule an intervention's `at [...]` entry is
     decided by ([closed_time_value]). Without it, the literal's value would be
     folded as a time whatever its unit. An expression that does not
     fold (a `date_range(...)`, spliced to dates; an observation anchor) is
     left to the checks of its position. *)
  let check_instant_units ctx ~loc ~what (p : Time_pos.instant Time_pos.t) =
    let e = Time_pos.expr p in
    match literal_units e with
    | `Other when not (mentions_obs_anchor e) ->
      (match lowered ctx p with
       | EFuncCall ("date_range", _) -> ()
       | le ->
         match fold_closed_ir_dim (normalize_expr (resolve_expr ctx [] le)) with
         | Some (_, (No_units | Units (0, 1))) | None -> ()
         | Some (_, Units d) -> report_time_units ctx ~loc ~what (`Units d)
         | Some (_, Mixed_units) ->
           Diagnostics.error ctx.diags ~code:"E315" ~loc
             ~message:(Printf.sprintf
               "%s must be a time, but its unit literals disagree in dimension"
               what)
             ~hint:"write every duration in it with a time unit ('days, 'weeks, ...)"
             ())
    | _ -> check_time_units ctx ~loc ~what e

  (* The checks of an instant position. Under an origin, E360 on the
     arithmetic an instant does not have, and E321 on a calendar duration the
     one-step calendar rule does not resolve ([refuse_calendar_instant]);
     [context] names the position. An expression that mentions an observation
     anchor is left to
     [classify_anchor] where anchors are accepted, and to name resolution
     elsewhere. [bare] is the bare-number warning the position carries. *)
  let instant_checks ctx ~context ?bare ?units (p : Time_pos.instant Time_pos.t) =
    let e = Time_pos.expr p in
    let loc = loc ctx p in
    Option.iter (fun what -> check_instant_units ctx ~loc ~what p) units;
    let refused =
      if mentions_obs_anchor e then false
      else begin
        check_instant_misuse ctx ~loc ~context e;
        refuse_calendar_instant ctx ~loc ~what:context e
      end
    in
    if not refused then Option.iter (fun w -> warn_bare_numeric ctx ~loc (w e) e) bare;
    refused

  (* A compile-time instant: `simulate { from, to }`, a recurring `from` and
     `to`, output and emit `at` entries, a scenario's `to`. *)
  let instant_const ctx ~what ~context ?bare p : float =
    ignore (judge ctx p (fun () -> instant_checks ctx ~context ?bare ~units:what p));
    fold_instant ctx (lowered ctx p)

  (* An instant that may be an observation anchor: a `simulate { to }`. *)
  let instant_horizon ctx ~what ~context ?bare ~anchor_what ~example p : instant_value =
    let e = Time_pos.expr p in
    match classify_anchor ctx ~what:anchor_what ~example ~loc:Diagnostics.no_loc e with
    | AnchorAt a ->
      ignore (judge ctx p (fun () -> instant_checks ctx ~context ?bare p));
      At_anchor a
    (* Already reported; no fold, so no E100 / E401 / E602 follows (one mistake,
       one diagnostic). *)
    | AnchorBad -> ignore (judge ctx p (fun () -> true)); At_bad
    | AnchorNone -> At (instant_const ctx ~what ~context ?bare p)

  (* An instant resolved to an IR expression (a `breakpoints` entry, a bspline
     `window` end, an interpolated `times` entry, `value_at`'s time). With
     [anchor], an observation anchor is accepted there. *)
  let instant_expr ctx env ~context ?bare ?anchor p : instant_value =
    ignore (judge ctx p (fun () -> instant_checks ctx ~context ?bare p));
    let e = Time_pos.expr p in
    match anchor with
    | None -> At_expr (resolve_expr ctx env (lowered ctx p))
    | Some (what, example) ->
      (match classify_anchor ctx ~what ~example ~loc:Diagnostics.no_loc e with
       | AnchorAt a -> At_anchor a
       | AnchorBad -> At_bad
       | AnchorNone -> At_expr (resolve_expr ctx env (lowered ctx p)))

  (* The entries of an `at [...]` list, `date_range(...)` spliced, resolved to
     normalized IR. *)
  let instant_list_expr ctx env ~context ?bare ps : Ir.expr list =
    List.iter (fun p ->
      ignore (judge ctx p (fun () -> instant_checks ctx ~context ?bare p))) ps;
    let es = splice_date_ranges ctx (List.map (lowered ctx) ps) in
    List.map (fun e -> normalize_expr (resolve_expr ctx env e)) es

  (* The entries of an output or emit `at = [...]` list, `date_range(...)`
     spliced as in an intervention's list, folded to numbers. *)
  let instant_list_const ctx ~what ~context ps : float list =
    List.iter (fun p ->
      ignore (judge ctx p (fun () -> instant_checks ctx ~context ~units:what p))) ps;
    List.map (fold_instant ctx) (splice_date_ranges ctx (List.map (lowered ctx) ps))

  (* A `timepoints` entry: judged, and dropped (the block is not emitted). *)
  let timepoint ctx ~name p =
    ignore (judge ctx p (fun () ->
      instant_checks ctx ~context:(Printf.sprintf "timepoint '%s'" name) p))

  (* The operand compared with model time `t` in an ordinary expression. Its
     value is the enclosing expression's, lowered by [resolve_expr]; this
     judges the position. *)
  let instant_in_expr ctx p =
    ignore (judge ctx p (fun () -> instant_checks ctx ~context:"a comparison with `t`" p))

  (* A value given to an `instant` parameter, judged; resolved where it is
     used, as an ordinary expression. *)
  let instant_value ctx ~context p =
    ignore (judge ctx p (fun () -> instant_checks ctx ~context p))

  (* ── Cadences ── *)

  let cadence ctx ~what ~context ~field (p : Time_pos.cadence Time_pos.t) : float =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      let loc = loc ctx p in
      check_time_units ctx ~loc ~what e;
      check_instant_arithmetic ctx ~loc ~context e;
      (* The hint's `calendar_months` is the literal's own count of months. *)
      let months = match calendar_literal ctx e with
        | Some (k, u) ->
          let m = match u with Years -> 12.0 *. k | _ -> k in
          if Float.is_integer m && m > 0.0 && m < 1e9 then Some (int_of_float m) else None
        | None -> None
      in
      check_calendar_cadence ctx ~loc ~field
        ~hint:(Time_typing.hint_calendar_cadence ~months (calendar_span_days ctx e)) e;
      false));
    fold ctx e

  (* ── Runtime offsets ── *)

  (* A reactive `after` or `cooldown`. *)
  let runtime_offset ctx ~rx_name ~field (p : Time_pos.runtime_offset Time_pos.t) : float =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      check_time_units ctx ~loc:(loc ctx p)
        ~what:(Printf.sprintf "`%s` of '%s'" field rx_name) e;
      (if ctx.origin <> None then
         match Time_typing.classify (time_env ctx) e with
         | Time_typing.TCalendar ->
           Diagnostics.error ctx.diags ~code:"E321" ~loc:(loc ctx p)
             ~message:(Printf.sprintf
               "reactive intervention '%s': calendar duration `%s` as `%s`"
               rx_name (Time_typing.show_short e) field)
             ~hint:(Time_typing.hint_calendar_span_in_trigger (calendar_span_days ctx e))
             ()
         | _ -> ());
      false));
    fold ctx e

  (* An offset added to or subtracted from model time `t` in an ordinary
     expression; judged, its value is the enclosing expression's. A calendar
     duration there would move a date known only when the model runs. *)
  let runtime_offset_in_expr ctx (p : Time_pos.runtime_offset Time_pos.t) =
    ignore (judge ctx p (fun () ->
      let e = Time_pos.expr p in
      let loc = loc ctx p in
      check_instant_misuse ctx ~loc ~context:"an offset from `t`" e;
      if ctx.origin <> None && mentions_calendar_duration ctx e then begin
        refuse_runtime_calendar ctx ~loc ~base:{ rb_name = "t"; rb_desc = "the model time" } e;
        true
      end else false))

  (* ── Spans ── *)

  (* A `sum_observed(..., window = w)` trigger window. *)
  let trigger_window ctx ~rx_name (p : Time_pos.span Time_pos.t) : float =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      check_time_units ctx ~loc:(loc ctx p) ~what:"a trigger's `window`" e;
      (if ctx.origin <> None then
         match Time_typing.classify (time_env ctx) e with
         | Time_typing.TCalendar ->
           Diagnostics.error ctx.diags ~code:"E321" ~loc:(loc ctx p)
             ~message:(Printf.sprintf
               "reactive intervention '%s': calendar duration `%s` as `window`"
               rx_name (Time_typing.show_short e))
             ~hint:(Time_typing.hint_calendar_span_in_trigger (calendar_span_days ctx e))
             ()
         | _ -> ());
      false));
    fold ctx e

  (* A `covers` width, in model units; [None] after a reported error. *)
  let covers_width ctx ~obs_name ~form ~cv_loc (p : Time_pos.span Time_pos.t) : float option =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      (if ctx.origin <> None then
         match Time_typing.classify (time_env ctx) e with
         | Time_typing.TCalendar ->
           (* A `covers` width is folded to one constant span, so a
              calendar width would give every row the average month or year
              rather than its own. *)
           Diagnostics.error ctx.diags ~code:"E321" ~loc:cv_loc
             ~message:(Printf.sprintf
               "observation '%s': calendar duration `%s` as the width of \
                `covers = %s(...)`"
               obs_name (Time_typing.show_short e) form)
             ~hint:Time_typing.hint_calendar_width_in_covers
             ()
         | _ -> ());
      false));
    match e with
    | EIdent (name, _) ->
      Diagnostics.error ctx.diags ~code:"E349" ~loc:cv_loc
        ~message:(Printf.sprintf
          "observation '%s': `covers` names '%s' as its width, but a width \
           must be a fixed duration like `7 'days`" obs_name name)
        ~hint:"for a width that varies row to row, give the file \
               `window_start` and `window_stop` columns — they state both \
               boundaries per row, with no convention to get wrong" ();
      None
    | _ -> Some (eval_const_expr ctx e)

  (* ── Phases ── *)

  (* `every … at_day d`: one fixed offset from the start of each period. *)
  let at_day ctx ~context (p : Time_pos.phase Time_pos.t) : float =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      let loc = loc ctx p in
      check_time_units ctx ~loc ~what:"a schedule's `at_day`" e;
      check_instant_arithmetic ctx ~loc ~context e;
      (* `at_day` is folded to one offset from the start of each
         period, so a calendar duration would become the average month or
         year. *)
      check_calendar_cadence ctx ~loc ~field:"at_day"
        ~hint:Time_typing.hint_calendar_offset_in_at_day e;
      false));
    fold ctx e

  (* A sinusoidal `phase`: a calendar duration is the average month or year,
     as the phase of a cycle of fixed period has to be. *)
  let phase_expr ctx env ~context (p : Time_pos.phase Time_pos.t) : Ir.expr =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      check_instant_arithmetic ctx ~loc:(loc ctx p) ~context e;
      false));
    resolve_expr ctx env e

  (* A periodic `on` endpoint, in whole model-time units. [bound] names it
     in E407. *)
  let on_endpoint ctx ~context ~fname ~bound (p : Time_pos.phase Time_pos.t) : int =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      check_instant_arithmetic ctx ~loc:(loc ctx p) ~context e;
      false));
    match e with
    | EConst f -> int_of_float f
    | EUnit (f, u) -> int_of_float (unit_to_model_time ctx f u)
    | _ ->
      Diagnostics.error ctx.diags ~code:"E407" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "periodic time function '%s': range %s bound must be a constant" fname bound)
        ~hint:"Use a numeric literal, e.g. 7:100"
        ();
      0

  (* ── Lengths ── *)

  (* `simulate { dt }`: a length, in which a calendar duration is the
     average month or year. *)
  let length ctx ~context (p : Time_pos.length Time_pos.t) : float =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      check_time_units ctx ~loc:(loc ctx p) ~what:"`simulate.dt`" e;
      check_instant_arithmetic ctx ~loc:(loc ctx p) ~context e;
      false));
    fold ctx e

  (* A forcing `period`, `step` or `lag`, resolved to IR. *)
  let length_expr ctx env ~context (p : Time_pos.length Time_pos.t) : Ir.expr =
    let e = Time_pos.expr p in
    ignore (judge ctx p (fun () ->
      check_instant_arithmetic ctx ~loc:(loc ctx p) ~context e;
      false));
    resolve_expr ctx env e

  (* ── Bounds ── *)

  (* Judge a parameter's bounds: an `instant` parameter's are instants, a
     `duration` one's lengths; value bounds are ordinary expressions, which
     [check_surface_time_typing] walks. *)
  let judge_bounds ctx ~pname (b : bounds) =
    match b with
    | Instant_bounds (lo, hi) ->
      List.iter (fun p ->
        ignore (judge ctx p (fun () ->
          instant_checks ctx ~context:(Printf.sprintf "the bounds of '%s'" pname) p))) [lo; hi]
    | Length_bounds (lo, hi) ->
      List.iter (fun p ->
        ignore (judge ctx p (fun () ->
          check_instant_arithmetic ctx ~loc:(loc ctx p) ~context:"parameter bound"
            (Time_pos.expr p);
          false))) [lo; hi]
    | Value_bounds _ -> ()

  (* A parameter's bound expressions as lowered: an `instant` parameter's are
     instants, resolved by the one-step calendar rule. *)
  let lowered_bounds ctx (b : bounds) : expr * expr =
    match b with
    | Instant_bounds (lo, hi) -> (lowered ctx lo, lowered ctx hi)
    | Length_bounds _ | Value_bounds _ -> bounds_exprs b

  (* A parameter's bounds, folded to numbers (the `in [lo, hi]` range). *)
  let bounds ctx ~pname (b : bounds) : float * float =
    judge_bounds ctx ~pname b;
    let (lo, hi) = lowered_bounds ctx b in
    (resolve_float_expr_simple ctx lo, resolve_float_expr_simple ctx hi)

  (* The same bounds as IR, for the dimension check of θ's units. *)
  let bounds_ir ctx ~pname (b : bounds) : Ir.expr * Ir.expr =
    judge_bounds ctx ~pname b;
    let ir e = normalize_expr (resolve_expr ctx [] e) in
    let (lo, hi) = lowered_bounds ctx b in
    (ir lo, ir hi)
end

(* Is the model's `simulate { to }` anchored?
   Every site that bakes the horizon into something else classifies the raw AST
   for itself, rather than reading state that `expand_simulate` set: OCaml does
   not specify the evaluation order of sibling record fields, so a
   `expand_simulate`-populated flag would be read before or after it is written
   depending on the compiler's whim. A pure function of `ctx.simulate` has no
   such hazard.

   `mentions`, not "classifies well-formed": a malformed anchor (`2 * last_obs`)
   still cannot be baked, and its diagnostic is `expand_simulate`'s to emit; a
   guard site that re-classified would report the same error once per site. *)
let sim_to_is_anchored ctx =
  match ctx.simulate with
  | None -> false
  | Some sd -> mentions_obs_anchor (Time_pos.expr sd.sim_to)

(* The bare-number warning of `simulate { from }` and `{ to }` (W324). *)
let sim_bare field = Some (bare_field ~code:"W324" ~field ~hint:Time_typing.hint_bare_numeric_simulate)

(* The model's `simulate { from }` as a number: [t_start], for the sites that
   bake it into something else (the output schedule's start, an emit
   schedule's start, a recurring schedule's default `from`). NaN when the start
   is an observation anchor (`from = first_obs`): the runtime resolver writes
   the resolved start into every NaN start it finds, so a resolved model is the
   model that would have compiled with that start as a literal. As with
   [sim_t_end_baked], classifying the raw AST here (not folding it) keeps an
   anchor from being reported as an undeclared name once per site. *)
let sim_t_start ctx =
  match ctx.simulate with
  | None -> 0.0
  | Some sd ->
    if mentions_obs_anchor (Time_pos.expr sd.sim_from) then Float.nan
    else
      Lower.instant_const ctx ~what:"`simulate.from`" ~context:"simulate.from"
        ?bare:(sim_bare "from") sd.sim_from

(* The model horizon as a compile-time number, for the sites that bake it into
   something else (a recurring schedule's default end, an emit schedule's end, a
   scenario's W106 comparison). NaN when the horizon is anchored — nothing may
   bake an anchored horizon, and NaN makes every downstream equality guard fail
   closed rather than pass on a coincidence.

   Also the reason this is a function and not a fold of `sim_to` at each site:
   resolving an anchored `to` would report the anchor as an undeclared name
   (E100) once per site, burying the real diagnostic. *)
let sim_t_end_baked ctx =
  match ctx.simulate with
  | None -> 100.0
  | Some sd ->
    if mentions_obs_anchor (Time_pos.expr sd.sim_to) then Float.nan
    else
      Lower.instant_const ctx ~what:"`simulate.to`" ~context:"simulate.to"
        ?bare:(sim_bare "to") sd.sim_to

let resolve_bounds ctx ~pname pbounds = Option.map (Lower.bounds ctx ~pname) pbounds

(* A parameter's bounds are values of θ, so their unit literals are checked
   against θ's dimension after the solve, by the same pass as prior arguments
   (family "bounds", both arguments in θ's units): `g : rate in [0.05 'days, 1]`
   would otherwise be the number 0.05. *)
let note_bounds ctx ~pname pbounds =
  match pbounds with
  | None -> ()
  | Some b ->
    let (lo, hi) = Lower.bounds_ir ctx ~pname b in
    ctx.prior_sources <-
      { Dimcheck.param = pname; family = "bounds";
        args = [ ("lower", lo); ("upper", hi) ] } :: ctx.prior_sources

(* ── Prior distribution resolution ─────────────────────────────────────── *)

(** The keyword arguments a prior distribution takes, all of them required;
    [None] for a name that is not a prior distribution. The constraints on
    their values are {!validate_prior_values}. *)
let prior_arg_signature = function
  | "uniform"     -> Some ["lower"; "upper"]
  | "normal"      -> Some ["mu"; "sigma"]
  | "log_normal"  -> Some ["mu"; "sigma"]
  | "half_normal" -> Some ["sigma"]
  | "beta"        -> Some ["alpha"; "beta"]
  | "gamma"       -> Some ["shape"; "rate"]
  | "exponential" -> Some ["rate"]
  | "log_uniform" -> Some ["lower"; "upper"]
  (* truncated_normal takes only mean/sd; its truncation bounds are read
     from the parameter's `in [lo, hi]` declaration, so the two cannot
     disagree. *)
  | "truncated_normal" -> Some ["mean"; "sd"]
  | _             -> None

(** Per-distribution value validation. Returns [Some msg] if the
    argument bundle violates a distributional constraint. *)
let validate_prior_values dist_name vals =
  let find k = List.assoc_opt k vals in
  let pos_check key =
    match find key with
    | Some v when v <= 0.0 ->
      Some (Printf.sprintf "argument '%s' must be positive (got %g)" key v)
    | _ -> None
  in
  match dist_name with
  | "uniform" ->
    (match find "lower", find "upper" with
     | Some lo, Some hi when lo >= hi ->
       Some (Printf.sprintf "uniform requires lower < upper (got lower=%g, upper=%g)" lo hi)
     | _ -> None)
  | "normal" | "log_normal" -> pos_check "sigma"
  | "half_normal" -> pos_check "sigma"
  | "beta" ->
    (match pos_check "alpha" with Some _ as e -> e | None -> pos_check "beta")
  | "gamma" ->
    (match pos_check "shape" with Some _ as e -> e | None -> pos_check "rate")
  | "exponential" -> pos_check "rate"
  | "log_uniform" ->
    (match find "lower", find "upper" with
     | Some lo, _ when lo <= 0.0 ->
       Some (Printf.sprintf "log_uniform requires lower > 0 (got lower=%g); \
                             it is uniform on the log scale" lo)
     | _, Some hi when hi <= 0.0 ->
       Some (Printf.sprintf "log_uniform requires upper > 0 (got upper=%g); \
                             it is uniform on the log scale" hi)
     | Some lo, Some hi when lo >= hi ->
       Some (Printf.sprintf "log_uniform requires lower < upper (got lower=%g, upper=%g)" lo hi)
     | _ -> None)
  | "truncated_normal" -> pos_check "sd"
  | _ -> None

(** A parameter's prior after its arguments are resolved: [`Plain] when every
    argument is a constant and there is no pooling clause, folded to numbers;
    [`Hierarchical] when an argument is not a constant, as in
    [normal(mu = mu_r, sigma = 0.5)], or the prior pools over a dimension
    with [| age]. On an error the result is a placeholder [`Plain] uniform
    prior on [[0, 1]]. *)
type prior_classification =
  [ `Plain        of Ir.prior_dist
  | `Hierarchical of Ir.hierarchical_prior ]

(* Argument-name checks shared by constant and hierarchical priors: duplicate
   (E234), unknown (E233, with the `mean`/`mu` hint) and missing (E231)
   keyword arguments against the family's signature. *)
let check_prior_arg_names ctx ~loc ~qualify (ps : prior_spec) expected_args =
  let seen = Hashtbl.create 4 in
  List.iter (fun (k, _) ->
    if Hashtbl.mem seen k then
      Diagnostics.error ctx.diags
        ~code:"E234" ~loc
        ~message:(qualify (Printf.sprintf "duplicate argument '%s' in prior '%s'" k ps.ps_name))
        ~hint:"Keyword arguments may appear at most once."
        ()
    else
      Hashtbl.add seen k ()
  ) ps.ps_args;
  (* Observation likelihoods use `normal(mean=..., sd=...)`; priors use
     `normal(mu=..., sigma=...)`, and the two are easily confused. For those
     names the hint gives the prior's spelling. *)
  let mean_mu_hint k =
    match k, ps.ps_name with
    | ("mean", ("normal" | "log_normal")) ->
      Some "prior `normal` / `log_normal` uses `mu` (not `mean`); \
            `mean`/`sd` are used in observation likelihoods"
    | ("sd", ("normal" | "log_normal" | "half_normal")) ->
      Some "prior `normal` / `log_normal` / `half_normal` uses \
            `sigma` (not `sd`); `mean`/`sd` are used in observation \
            likelihoods"
    | _ -> None
  in
  List.iter (fun (k, _) ->
    if not (List.mem k expected_args) then
      let hint = match mean_mu_hint k with
        | Some h -> h
        | None   -> "Remove the unknown argument or check the spelling."
      in
      Diagnostics.error ctx.diags
        ~code:"E233" ~loc
        ~message:(qualify (Printf.sprintf "unknown argument '%s' for prior '%s'" k ps.ps_name))
        ~detail:(Printf.sprintf "Distribution '%s' accepts: %s." ps.ps_name (String.concat ", " expected_args))
        ~hint
        ()
  ) ps.ps_args;
  List.iter (fun key ->
    if not (List.mem_assoc key ps.ps_args) then
      Diagnostics.error ctx.diags
        ~code:"E231" ~loc
        ~message:(qualify (Printf.sprintf "prior '%s' missing required argument '%s'" ps.ps_name key))
        ~detail:(Printf.sprintf "The distribution %s requires a '%s' argument." ps.ps_name key)
        ~hint:(Printf.sprintf "Add '%s = <value>' to the prior arguments." key)
        ()
  ) expected_args

(* Domain checks shared by constant and hierarchical priors, over the
   arguments whose value is known at compile time: every such value finite,
   and the family's constraints (E235). A hierarchical prior passes only its
   constant arguments; the rest depend on parameter values and the runtime
   maps an out-of-domain value to a log-density of -inf. *)
let check_prior_arg_values ctx ~loc ~qualify (ps : prior_spec) vals =
  let non_finite =
    List.find_opt (fun (_, v) -> not (Float.is_finite v)) vals in
  let problem = match non_finite with
    | Some (k, v) ->
      Some (Printf.sprintf "argument '%s' is not a finite number (got %s)" k (format_diag_float v))
    | None -> validate_prior_values ps.ps_name vals
  in
  match problem with
  | None -> ()
  | Some msg ->
    Diagnostics.error ctx.diags
      ~code:"E235" ~loc
      ~message:(qualify (Printf.sprintf "invalid prior '%s': %s" ps.ps_name msg))
      ~hint:"Check the distribution's domain: shapes/rates/sigmas must be positive, uniform lower < upper."
      ()

let resolve_prior_spec ?(loc = Diagnostics.no_loc) ?(bounds = None) ctx ~pname (ps : prior_spec) : Ir.prior_dist =
  (* Prefix every diagnostic message with the parameter name so users
     can locate bad priors in models with many parameters. *)
  let qualify msg = Printf.sprintf "parameter '%s': %s" pname msg in
  let err_invalid_placeholder = Ir.Uniform { Ir.lower = 0.0; Ir.upper = 1.0 } in

  (* Signature check: distribution name must be known. *)
  let expected_args = match prior_arg_signature ps.ps_name with
    | Some args -> args
    | None ->
      Diagnostics.error ctx.diags
        ~code:"E232" ~loc
        ~message:(qualify (Printf.sprintf "unknown prior distribution '%s'" ps.ps_name))
        ~detail:"Valid distributions: uniform, normal, log_normal, half_normal, beta, gamma, exponential, log_uniform, truncated_normal."
        ~hint:"Check the spelling and available distributions."
        ();
      []
  in
  if expected_args = [] && prior_arg_signature ps.ps_name = None then
    err_invalid_placeholder
  else begin
    check_prior_arg_names ctx ~loc ~qualify ps expected_args;

    (* Resolve each expected arg to a constant float. *)
    let get_float key =
      match List.assoc_opt key ps.ps_args with
      | Some e ->
        if is_const_expr e then eval_const_expr ctx e
        else begin
          Diagnostics.error ctx.diags
            ~code:"E230" ~loc
            ~message:(qualify (Printf.sprintf "prior argument '%s' must be a compile-time constant" key))
            ~detail:(Printf.sprintf "In ~ %s(...), the argument '%s' is not a constant expression. \
                                     Prior arguments must be numeric literals, arithmetic of literals, \
                                     or pure math functions (log, exp, sqrt, ...)." ps.ps_name key)
            ~hint:"Use a numeric literal or literal arithmetic, e.g. mu = log(0.3)"
            ();
          0.0
        end
      | None -> 0.0  (* E231, reported by [check_prior_arg_names] *)
    in
    let present = List.filter (fun k -> List.mem_assoc k ps.ps_args) expected_args in
    let vals = List.map (fun k -> (k, get_float k)) expected_args in
    check_prior_arg_values ctx ~loc ~qualify ps
      (List.filter (fun (k, _) -> List.mem k present) vals);

    let v k = List.assoc k vals in
    match ps.ps_name with
    | "uniform"     -> Ir.Uniform { Ir.lower = v "lower"; Ir.upper = v "upper" }
    | "normal"      -> Ir.Normal_p { Ir.mean = v "mu"; Ir.sd = v "sigma" }
    | "log_normal"  -> Ir.LogNormal { Ir.mu = v "mu"; Ir.sigma = v "sigma" }
    | "half_normal" -> Ir.HalfNormal { Ir.sigma = v "sigma" }
    | "beta"        -> Ir.Beta { Ir.alpha = v "alpha"; Ir.beta = v "beta" }
    | "gamma"       -> Ir.Gamma { Ir.shape = v "shape"; Ir.rate = v "rate" }
    | "exponential" -> Ir.Exponential { Ir.rate = v "rate" }
    | "log_uniform" -> Ir.LogUniform { Ir.lu_lower = v "lower"; Ir.lu_upper = v "upper" }
    | "truncated_normal" ->
      (* Truncation bounds come from the parameter's `in [lo, hi]`. *)
      (match bounds with
       | Some (lo, hi) ->
         Ir.TruncatedNormal { Ir.tn_mean = v "mean"; Ir.tn_sd = v "sd";
                              Ir.tn_lower = lo; Ir.tn_upper = hi }
       | None ->
         Diagnostics.error ctx.diags
           ~code:"E285" ~loc
           ~message:(qualify "truncated_normal requires explicit bounds")
           ~detail:"A truncated_normal prior is truncated to the parameter's \
                    declared range, but this parameter has no `in [lo, hi]` bounds."
           ~hint:"Add bounds, e.g. `take : probability in [0.3, 1.0] ~ truncated_normal(mean = 0.7, sd = 0.2)`."
           ();
         err_invalid_placeholder)
    | _ -> err_invalid_placeholder (* unreachable — name was validated above *)
  end

(** Classify a prior as plain (float-valued args) or hierarchical
    (expression-valued args, e.g. parameter references), and resolve it. A
    prior is hierarchical iff the declaration has a `| dim` pool clause
    ([ps_pool_over] is [Some]) or any argument is not a constant expression.
    The second case lets a scalar parameter take a prior whose arguments
    name hyperparameters without declaring a pooling dimension. *)
let classify_and_resolve_prior_spec ?(loc = Diagnostics.no_loc) ?(bounds = None) ctx ~pname
      (ps : prior_spec) : prior_classification =
  (* An `instant` parameter's location arguments are dates: a calendar step
     there is its calendar date (the one-step calendar rule). *)
  let ps =
    match Time_typing.param_kind_of_name (time_env ctx) pname with
    | Some `Instant ->
      { ps with ps_args = List.map (fun (k, e) ->
            if List.mem k Time_census.prior_location_args
            then (k, calendar_instant_expr ctx e) else (k, e)) ps.ps_args }
    | Some `Duration | None -> ps
  in
  let has_non_const_arg =
    List.exists (fun (_, e) -> not (is_const_expr e)) ps.ps_args
  in
  let is_hierarchical = ps.ps_pool_over <> None || has_non_const_arg in
  if not is_hierarchical then begin
    let plain = resolve_prior_spec ~loc ~bounds ctx ~pname ps in
    ctx.prior_sources <-
      { Dimcheck.param = pname; family = ps.ps_name;
        args = List.map (fun (k, e) -> (k, normalize_expr (resolve_expr ctx [] e))) ps.ps_args }
      :: ctx.prior_sources;
    `Plain plain
  end
  (* log_uniform and truncated_normal are constant-only distributions: they
     cannot reference hyperparameters or carry a `| dim` pooling clause.
     Without this guard they would reach [hierarchical_kind_of_name], which
     [failwith]s: an internal compiler error instead of a diagnostic. *)
  else if ps.ps_name = "log_uniform" || ps.ps_name = "truncated_normal" then begin
    Diagnostics.error ctx.diags
      ~code:"E286" ~loc
      ~message:(Printf.sprintf
        "parameter '%s': prior '%s' cannot be hierarchical or pooled" pname ps.ps_name)
      ~detail:(Printf.sprintf
        "'%s' takes only constant arguments — it cannot reference \
         hyperparameters or use a `| dim` pooling clause." ps.ps_name)
      ~hint:"Use constant arguments, or choose a poolable distribution \
             (normal, log_normal, half_normal, beta, gamma, exponential)."
      ();
    `Plain (Ir.Uniform { Ir.lower = 0.0; Ir.upper = 1.0 })
  end
  else begin
    (* Validate distribution name but allow parameter references in args. *)
    let qualify msg = Printf.sprintf "parameter '%s': %s" pname msg in
    (match prior_arg_signature ps.ps_name with
     | Some expected_args ->
       check_prior_arg_names ctx ~loc ~qualify ps expected_args;
       check_prior_arg_values ctx ~loc ~qualify ps
         (List.filter_map (fun (k, e) ->
            if List.mem k expected_args && is_const_expr e
            then Some (k, eval_const_expr ctx e) else None) ps.ps_args)
     | None ->
       Diagnostics.error ctx.diags
         ~code:"E232" ~loc
         ~message:(qualify (Printf.sprintf "unknown prior distribution '%s'" ps.ps_name))
         ~detail:"Valid distributions: uniform, normal, log_normal, half_normal, beta, gamma, exponential, log_uniform, truncated_normal."
         ~hint:"Check the spelling and available distributions."
         ());
    let resolved_args = List.map (fun (k, e) ->
      (k, normalize_expr (resolve_expr ctx [] e))
    ) ps.ps_args in
    (* Validate every parameter reference in the resolved args points
       at a declared parameter. Unknown names are typos or misuse. *)
    let param_names = List.filter_map (function
      | PScalar  { pname; _ } -> Some pname
      | PIndexed { pname; _ } -> Some pname
    ) ctx.param_decls in
    let refuse_runtime what =
      Diagnostics.error ctx.diags
        ~code:"E230" ~loc
        ~message:(qualify (Printf.sprintf
          "prior argument depends on %s" what))
        ~detail:"A prior is evaluated once per parameter draw, before any \
                 simulation: its arguments may use parameters, literals and \
                 functions of them, but not time, compartments, bindings, \
                 forcings, tables or observations."
        ~hint:"Write the argument in terms of hyperparameters and literals."
        ()
    in
    let rec check_refs e =
      match e with
      | Ir.Param n when not (List.mem n param_names) ->
        Diagnostics.error ctx.diags
          ~code:"E230" ~loc
          ~message:(qualify (Printf.sprintf
            "prior argument references unknown parameter '%s'" n))
          ~detail:"Hierarchical priors may reference hyperparameters \
                   declared in the same `parameters { }` block. \
                   `%s` is not a declared parameter."
          ~hint:"Check spelling, or declare the hyperparameter first."
          ()
      | Ir.ConstRef n ->
        Diagnostics.error ctx.diags
          ~code:"E230" ~loc
          ~message:(qualify (Printf.sprintf
            "prior argument references the model constant '%s'" n))
          ~detail:"Hierarchical priors may reference hyperparameters \
                   declared in the same `parameters { }` block; a \
                   typed `let` is a model constant, not a parameter."
          ~hint:"Write the value inline, or declare it in `parameters { }`."
          ()
      | Ir.Param _ | Ir.Const _ | Ir.UnitLiteral _ -> ()
      | Ir.BinOp b -> check_refs b.left; check_refs b.right
      | Ir.UnOp  u -> check_refs u.arg
      | Ir.Cond  c -> check_refs c.pred; check_refs c.then_; check_refs c.else_
      | Ir.UncheckedDim u -> check_refs u.inner
      | Ir.Reduce terms -> List.iter check_refs terms
      (* A prior is evaluated once per parameter draw, with no time, state,
         forcing, table or observation in scope; the runtime would read each
         of these as NaN (hierarchical.rs, eval_prior_arg) and the prior would
         be -inf everywhere. *)
      | Ir.Time | Ir.Dt -> refuse_runtime "the simulation time"
      | Ir.Pop _ | Ir.PopSum _ | Ir.BindingRef _ -> refuse_runtime "the model state"
      | Ir.TimeFunc _ | Ir.ForcingBasis _ -> refuse_runtime "a forcing"
      | Ir.TableLookup _ -> refuse_runtime "a table"
      | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _ | Ir.ObsAnchor _ ->
        refuse_runtime "an observation"
      | Ir.PerEvalRef _ -> failwith "PerEvalRef before LICM (gh#272 compiler invariant)"
    in
    List.iter (fun (_, e) -> check_refs e) resolved_args;
    ctx.prior_sources <-
      { Dimcheck.param = pname; family = ps.ps_name; args = resolved_args } :: ctx.prior_sources;
    `Hierarchical {
      Ir.hkind      = Ir.hierarchical_kind_of_name ps.ps_name;
      Ir.hargs      = resolved_args;
      Ir.hpool_over = Option.value ~default:"" ps.ps_pool_over;
    }
  end

(* Map a `parameters {}` declaration (which never carries a `= value`, so
   the IR value is never [Fixed] here) to the typed [Ir.param_value]:
   bounds or a prior give [Estimated] carrying them, and a bare
   `name : kind` with neither gives [Required] (supplied at run time). The
   compiler emits no init; the fit layer chooses starting points. *)
let mk_estimated_or_required ~bounds ~prior ~hierarchical : Ir.param_value =
  match bounds, prior, hierarchical with
  | None, None, None -> Ir.Required
  | _ ->
    let est_prior = match prior, hierarchical with
      | Some p, _      -> Ir.Dist p
      | _, Some h      -> Ir.Hierarchical h
      | None, None     -> Ir.Flat
    in
    Ir.Estimated { est_init = None; est_bounds = bounds; est_prior }

(* Convert an AST `#'` doc block into its IR mirror (presentation metadata). *)
let ir_doc_of_ast (d : Ast.doc option) : Ir.doc option =
  Option.map (fun (a : Ast.doc) ->
    { Ir.text = a.Ast.d_text; symbol = a.d_symbol; reference = a.d_ref }) d

let ir_tag_value_of_ast = function
  | Ast.TagOne s   -> Ir.TagOne s
  | Ast.TagMany ss -> Ir.TagMany ss

let ir_model_doc_of_ast (d : Ast.model_doc option) : Ir.model_doc option =
  Option.map (fun (a : Ast.model_doc) ->
    { Ir.md_text = a.Ast.md_text;
      md_tags = List.map (fun (k, v) -> (k, ir_tag_value_of_ast v)) a.Ast.md_tags }) d

(* Fold the file-header `#'` block and every source declaration's `#'` doc into
   the model's doc dictionary, keyed by base declaration name (matching what an
   author wrote and the logical names ObsSchema groups by). Only documented
   declarations appear; `di_model` is None for a file with no header block. *)
let build_doc_index ctx : Ir.doc_index =
  let collect get_name get_doc decls =
    List.filter_map (fun d ->
      match ir_doc_of_ast (get_doc d) with
      | Some doc -> Some (get_name d, doc)
      | None     -> None) decls
  in
  { Ir.di_model = ir_model_doc_of_ast ctx.model_doc;
    Ir.di_parameters =
      collect (function Ast.PScalar s -> s.pname | Ast.PIndexed i -> i.pname)
              (function Ast.PScalar s -> s.pdoc  | Ast.PIndexed i -> i.pdoc)
              ctx.param_decls;
    (* A model constant is an IR entity of its own, so its prose has its own
       category, which `fit summary --parameters` lists after the parameter
       legend. An untyped or non-constant `let` has no IR entity; `camdlc
       inspect --let` is where its doc surfaces. *)
    Ir.di_constants =
      collect (fun (lb : Ast.let_binding) -> lb.lname)
              (fun (lb : Ast.let_binding) -> lb.ldoc)
              (List.filter let_is_typed_const ctx.let_bindings);
    Ir.di_compartments =
      collect (fun (c : Ast.compartment_decl) -> c.cname) (fun c -> c.cdoc) ctx.comp_decls
      @ collect (fun (dc : Ast.derived_compartment_decl) -> dc.dcname) (fun dc -> dc.dcdoc) ctx.derived_decls;
    Ir.di_transitions =
      collect (fun (t : Ast.transition_decl) -> t.trname) (fun t -> t.trdoc) ctx.orig_transitions;
    Ir.di_observations =
      collect (fun (o : Ast.obs_decl) -> o.oname) (fun o -> o.odoc) ctx.obs_decls;
    Ir.di_dimensions =
      collect (fun (d : Ast.dimensions_entry) -> d.dename) (fun d -> d.dedoc) ctx.dim_decls;
    Ir.di_quantities =
      collect (fun (q : Ast.quantity_decl) -> q.qd_name) (fun q -> q.qd_doc) ctx.quantity_decls;
    Ir.di_noise =
      collect (fun (n : Ast.noise_decl) -> n.ndname) (fun n -> n.nddoc) ctx.noise_decls;
    Ir.di_reparameterizations =
      List.concat_map (fun (rp : Ast.reparam_decl) ->
        let entry_doc = match ir_doc_of_ast rp.rp_doc with
          | Some d -> [(rp.rp_name, d)]
          | None -> []
        in
        let coord_docs = List.filter_map (fun (c : Ast.map_coord_decl) ->
          match ir_doc_of_ast c.mc_doc with
          | Some d -> Some (rp.rp_name ^ "." ^ c.mc_name, d)
          | None -> None) rp.rp_coords
        in
        entry_doc @ coord_docs) ctx.reparam_decls;
  }

let expand_parameters ctx =
  let from_params = List.concat_map (fun pd ->
    match pd with
    | PScalar { pname; pbounds; pkind; pdim; pprior; ploc; _ } ->
      let bounds = resolve_bounds ctx ~pname pbounds in
      note_bounds ctx ~pname pbounds;
      let pk = Some (ir_param_kind_of_ast pkind) in
      let loc = diag_loc_of_ast_ctx ctx ploc in
      let dim = pdim in
      let (prior, hierarchical) = match pprior with
        | None -> (None, None)
        | Some ps -> (match classify_and_resolve_prior_spec ctx ~loc ~bounds ~pname ps with
                      | `Plain p        -> (Some p, None)
                      | `Hierarchical h -> (None, Some h))
      in
      [{ Ir.name       = pname;
         Ir.value      = mk_estimated_or_required ~bounds ~prior ~hierarchical;
         Ir.param_kind = pk;
         Ir.param_dim  = dim;
       }]
    | PIndexed { pname; pdims; pbounds; pkind; pdim = pdim_ann; pprior; ploc; _ } ->
      (* N-dim indexed parameter: one scalar param per cell of the cartesian
         product of the index dimensions' levels. Names mangle
         `<base>_<l1>_<l2>_…` via `expand_indexed_decl_names` (the same producer
         the lookup table and collision guard use). Two guards run first because
         the cartesian product is silent on both: it does no dedup (a repeated
         axis would emit nonsense diagonal cells) and returns [] on an
         unknown/empty dim (zero cells, no error). *)
      let loc = diag_loc_of_ast_ctx ctx ploc in
      let has_dup =
        List.length pdims <> List.length (List.sort_uniq compare pdims) in
      if has_dup then
        Diagnostics.error ctx.diags
          ~code:"E331" ~loc
          ~message:(Printf.sprintf
            "indexed parameter '%s' repeats a dimension in [%s]"
            pname (String.concat ", " pdims))
          ~hint:"each index axis must be a distinct dimension"
          ();
      let bad_dim = ref false in
      (* An unknown dimension and one with no levels are each diagnosed
         (E330). The lookup goes through [dim_values], as every lookup of a
         dimension's levels does. *)
      List.iter (fun d ->
        match dim_values ctx d with
        | None ->
          bad_dim := true;
          Diagnostics.error ctx.diags
            ~code:"E330" ~loc
            ~message:(Printf.sprintf
              "indexed parameter '%s': unknown dimension '%s'" pname d)
            ~hint:"the index must name a declared `stratify` dimension"
            ()
        | Some [] ->
          bad_dim := true;
          Diagnostics.error ctx.diags
            ~code:"E330" ~loc
            ~message:(Printf.sprintf
              "indexed parameter '%s': dimension '%s' has no levels" pname d)
            ()
        | Some _ -> ()) pdims;
      if has_dup || !bad_dim then []
      else begin
        let bounds = resolve_bounds ctx ~pname pbounds in
        note_bounds ctx ~pname pbounds;
        let pk = Some (ir_param_kind_of_ast pkind) in
        let resolved_dim = pdim_ann in
        let (prior, hierarchical) = match pprior with
          | None -> (None, None)
          | Some ps -> (match classify_and_resolve_prior_spec ctx ~loc ~bounds ~pname ps with
                        | `Plain p        -> (Some p, None)
                        | `Hierarchical h -> (None, Some h))
        in
        List.map (fun nm ->
          { Ir.name       = nm;
            Ir.value      = mk_estimated_or_required ~bounds ~prior ~hierarchical;
            Ir.param_kind = pk;
            Ir.param_dim  = resolved_dim;
          }
        ) (expand_indexed_decl_names ctx pname pdims)
      end
  ) ctx.param_decls in
  from_params

(* E282 for a typed constant whose unit literals give it a dimension other
   than its kind's: `let tau : rate = 30 'days` would otherwise be the number
   30.0 of kind rate, the literal's dimension silently dropped. *)
let check_constant_units ctx (lb : let_binding) (pk : param_type) =
  let declared = match lb.ldim with Some d -> Some d | None -> Param_annot.kind_dim pk in
  let loc = diag_loc_of_ast_ctx ctx lb.lloc in
  let show (p, t) = Dimcheck.display_dim (Dimcheck.make p t) in
  match declared, literal_units lb.lbody with
  | _, `Conflict (a, b) ->
    Diagnostics.error ctx.diags
      ~code:"E282" ~loc
      ~message:(Printf.sprintf
        "constant '%s': its unit literals disagree, %s combined with %s"
        lb.lname (show a) (show b))
      ~hint:"A sum of unit literals must be in one dimension; write each term \
             in the constant's own units."
      ()
  | Some k, `Units d when d <> k ->
    Diagnostics.error ctx.diags
      ~code:"E282" ~loc
      ~message:(Printf.sprintf
        "constant '%s' is declared `%s`, but its unit literals give it \
         dimension %s, not %s"
        lb.lname (Param_annot.kind_name pk) (show d) (show k))
      ~hint:(Printf.sprintf
        "Declare the kind the value has (a duration is `duration`), or write \
         the value in units of a %s (for a rate, `1 / (30 'days)`)."
        (Param_annot.kind_name pk))
      ()
  | _ -> ()

(* Typed constant `let`s → the IR's `constants` section, evaluated once here.
   [let_constant_kind] decides which; the same predicate decides which carry
   their `#'` prose into the doc index ([build_doc_index]). *)
let expand_constants ctx : Ir.constant list =
  List.filter_map (fun (lb : let_binding) ->
    match let_constant_kind lb with
    | Some pk ->
      check_constant_units ctx lb pk;
      let v = eval_const_expr ctx lb.lbody in
      (* A constant whose value is NaN or infinite is the E520
         mistake [Validate] reports for an expression; a model constant is
         evaluated here, so it is reported here, at the [let]. *)
      if not (Float.is_finite v) then
        Diagnostics.error ctx.diags
          ~code:"E520" ~loc:(diag_loc_of_ast_ctx ctx lb.lloc)
          ~message:(Printf.sprintf
            "in constant '%s', the constant expression `%s` evaluates to %s, \
             which is not a number a model can use"
            lb.lname (Time_typing.show_source lb.lbody)
            (if Float.is_nan v then "NaN" else if v > 0.0 then "infinity"
             else "-infinity"))
          ~hint:"this expression is made only of numbers, so its value is fixed \
                 when the model compiles. A negative number to a fractional power, \
                 the log of zero, a division by zero and a result too large for a \
                 float each produce one. Correct the arithmetic, or write the \
                 finite value you mean"
          ();
      Some { Ir.c_name  = lb.lname;
             Ir.c_value = v;
             Ir.c_kind  = ir_param_kind_of_ast pk; }
    | None -> None
  ) ctx.let_bindings

(* ── Compartment expansion ───────────────────────────────────────────────── *)

let expand_compartments ctx =
  List.concat_map (fun cd ->
    let names = expand_compartment_name ctx cd.cname in
    List.map (fun name ->
      let ir_kind : Ir.compartment_kind = match cd.ckind with
        | Integer -> Ir.Integer
        | Real    -> Ir.Real
      in
      ({ Ir.name; Ir.kind = ir_kind } : Ir.compartment)
    ) names
  ) ctx.comp_decls

(* ── What a declaration expanded to ──────────────────────────────────────── *)

(** The expanded compartments a declared compartment produced, in the order
    the compiled model holds them. A compartment the staged-residence lowering
    replaced with per-branch stage compartments produced those. [ctx] is the
    context after expansion. *)
let expanded_compartments ctx ~(declared : string) : string list =
  let stands_for (cd : compartment_decl) =
    cd.cname = declared || List.mem (cd.cname, declared) ctx.via_cells in
  List.concat_map (fun (cd : compartment_decl) ->
    if stands_for cd then expand_compartment_name ctx cd.cname else [])
    ctx.comp_decls

(** The expanded transitions a declared transition produced, in the order the
    compiled model holds them: its own, and those of every transition the
    staged-residence lowering synthesised for it. *)
let expanded_transitions ctx ~(declared : string) : string list =
  List.concat_map (fun (lowered, names) ->
    if lowered = declared || List.mem (lowered, declared) ctx.via_transitions
    then names else [])
    (List.rev ctx.emitted_transitions)

(** The expanded observation models a declared stream produced, in the order
    the compiled model holds them. *)
let expanded_observations ctx ~(declared : string) : string list =
  List.filter_map (fun (stream, name) ->
    if stream = declared then Some name else None)
    (List.rev ctx.emitted_observations)

(* ── Table expansion ─────────────────────────────────────────────────────── *)

(** The file path of a [read(...)] or [external(...)] call: the first
    positional argument that is a string, or [None] after reporting E200.
    Keyword arguments are skipped, so in
    [read("file.tsv", default = "fallback.tsv")] the path is ["file.tsv"],
    as the documented [read(PATH, column = ...)] syntax reads. *)
let extract_path_arg ctx func_name args =
  let path_opt = List.find_map (fun (kw, e) ->
    if kw = "" then
      match e with EIdent (s, _) -> Some s | _ -> None
    else None
  ) args in
  (match path_opt with
   | None ->
     Diagnostics.error ctx.diags
       ~code:"E200"
       ~loc:Diagnostics.no_loc
       ~message:(Printf.sprintf
         "%s: expected a positional string path as the first argument"
         func_name)
       ~hint:"example: read(\"pop.tsv\", column = \"patch\")"
       ();
   | Some _ -> ());
  path_opt

let resolve_inline_leaf ctx (e : expr) : Ir.expr =
  match e with
  | EConst f                  -> Ir.Const f
  | EUnOp (Neg, EConst f)     -> Ir.Const (-. f)
  | EUnit (f, u)              -> Ir.Const (unit_to_model_time ctx f u)
  | EUnOp (Neg, EUnit (f, u)) -> Ir.Const (-. unit_to_model_time ctx f u)
  | other                     -> normalize_expr (resolve_expr ctx [] other)

let rec flatten_expr_list ctx = function
  | EList es     ->
    let es = splice_date_ranges ctx es in
    List.concat_map (flatten_expr_list ctx) es
  | EFuncCall ("date_range", args) ->
    List.concat_map (flatten_expr_list ctx)
      (expand_date_range_to_consts ctx args)
  | other        -> [resolve_inline_leaf ctx other]

let rec eval_const_ir_opt (e : Ir.expr) : float option =
  match e with
  | Ir.Const f -> Some f
  | Ir.UnitLiteral { value; _ } -> Some value
  | Ir.UnOp { op = Ir.Neg; arg } -> Option.map (fun f -> -. f) (eval_const_ir_opt arg)
  | Ir.BinOp { op; left; right } ->
    (match eval_const_ir_opt left, eval_const_ir_opt right with
     | Some a, Some b ->
       (match op with
        | Ir.Add -> Some (a +. b)
        | Ir.Sub -> Some (a -. b)
        | Ir.Mul -> Some (a *. b)
        | Ir.Div -> Some (a /. b)
        | Ir.Pow -> Some (a ** b)
        | _ -> None)
     | _ -> None)
  | _ -> None

let check_inline_const_values ctx ~loc (td : table_decl) (vals : Ir.expr list) =
  List.iteri (fun i e ->
    match eval_const_ir_opt e with
    | Some f ->
      if not (table_kind_accepts td.tkind f) then
        Diagnostics.error ctx.diags ~code:"E382" ~loc
          ~message:(Printf.sprintf
            "table '%s' cell %d: value %g (kind '%s') is outside %s"
            td.tname (i + 1) f (table_kind_label td.tkind)
            (table_kind_range_desc td.tkind)) ()
    | None -> ()
  ) vals

(** Parse `default = ...` kwarg on `read(...)` or `external(...)`.
    Returns `(scalar_default_opt, default_empty_list)`. *)
let parse_table_default_arg ctx ~loc (td : table_decl) ~(scale : float) (args : (string * expr) list)
    : float option * bool =
  match List.find_map (fun (k, e) -> if k = "default" then Some e else None) args with
  | None -> (None, false)
  | Some (EList []) ->
    (match td.tcell, td.taxes with
     | TCellList, _ :: _ -> (None, true)
     | TCellList, [] ->
       Diagnostics.error ctx.diags ~code:"E384" ~loc
         ~message:(Printf.sprintf
           "table '%s': `default = []` is meaningless on a list with no axes (a header with no rows is already the empty list)"
           td.tname)
         ~hint:"remove `default = []`" ();
       (None, false)
     | TCellOne, _ ->
       Diagnostics.error ctx.diags ~code:"E384" ~loc
         ~message:(Printf.sprintf
           "table '%s': `default = []` is valid only on an indexed list table (`kind[]`)"
           td.tname)
         ~hint:"pass a scalar default value (`default = 0.0`) for a one-value table" ();
       (None, false))
  | Some expr ->
    (match td.tcell with
     | TCellList ->
       Diagnostics.error ctx.diags ~code:"E384" ~loc
         ~message:(Printf.sprintf
           "table '%s': a list table (`kind[]`) cannot take a scalar `default`" td.tname)
         ~hint:(if td.taxes = [] then "remove `default = ...`"
                else "use `default = []` for missing levels of an indexed list table") ();
       (None, false)
     | TCellOne ->
       let val_opt = match expr with
         | EConst f -> Some f
         | EUnOp (Neg, EConst f) -> Some (-. f)
         | EFuncCall ("date", [("", EIdent (s, _))]) ->
           if td.tkind <> PInstant then begin
             Diagnostics.error ctx.diags ~code:"E384" ~loc
               ~message:(Printf.sprintf
                 "table '%s': `default = date(...)` is valid only on an `instant` table" td.tname)
               ~hint:"use a numeric default, or declare the table as `instant`" ();
             None
           end else (match ctx.origin with
             | Some origin_str ->
               (try Some (parse_date_to_float origin_str s ctx.time_unit)
                with Failure msg | Invalid_argument msg ->
                  Diagnostics.error ctx.diags ~code:"E209" ~loc
                    ~message:(Printf.sprintf "table '%s': invalid date in default: %s" td.tname msg) ();
                  None)
             | None ->
               Diagnostics.error ctx.diags ~code:"E209" ~loc
                 ~message:(Printf.sprintf
                   "table '%s': `default = date(...)` requires a top-level `origin = date(...)`"
                   td.tname) ();
               None)
         | _ ->
           Diagnostics.error ctx.diags ~code:"E384" ~loc
             ~message:(Printf.sprintf
               "table '%s': `default` must be a constant number (or `date(\"YYYY-MM-DD\")` on an `instant` table)"
               td.tname) ();
           None
       in
       (match val_opt with
        | None -> (None, false)
        | Some v ->
          if not (table_kind_accepts td.tkind v) then begin
            Diagnostics.error ctx.diags ~code:"E382" ~loc
              ~message:(Printf.sprintf
                "table '%s': `default = %g` (kind '%s') is outside %s"
                td.tname v (table_kind_label td.tkind) (table_kind_range_desc td.tkind)) ();
            (None, false)
          end else if not (Float.is_finite (v *. scale)) then begin
            Diagnostics.error ctx.diags ~code:"E382" ~loc
              ~message:(Printf.sprintf
                "table '%s': `default = %g` overflows after unit conversion (scale %g)"
                td.tname v scale) ();
            (None, false)
          end else (Some v, false)))

(** Parse `ignore = ["col", ...]` kwarg on `read(...)` or `external(...)`. *)
let parse_table_ignore_arg ctx ~loc (td : table_decl) (args : (string * expr) list) : string list =
  let axis_labels = List.map (fun a -> a.ta_label) td.taxes in
  match List.find_map (fun (k, e) -> if k = "ignore" then Some e else None) args with
  | None -> []
  | Some (EList es) ->
    let seen = Hashtbl.create 4 in
    List.filter_map (fun e ->
      match e with
      | EIdent (s, l) when l = dummy_loc ->
        if s = td.tname || List.mem s axis_labels then begin
          Diagnostics.error ctx.diags ~code:"E383" ~loc
            ~message:(Printf.sprintf
              "table '%s': `ignore = [...]` cannot list '%s', which is read by this table"
              td.tname s)
            ~hint:"list only unread metadata columns in `ignore = [...]`" ();
          None
        end else if Hashtbl.mem seen s then begin
          Diagnostics.error ctx.diags ~code:"E383" ~loc
            ~message:(Printf.sprintf
              "table '%s': `ignore = [...]` lists '%s' more than once" td.tname s) ();
          None
        end else begin
          Hashtbl.replace seen s ();
          Some s
        end
      | _ ->
        Diagnostics.error ctx.diags ~code:"E383" ~loc
          ~message:(Printf.sprintf
            "table '%s': every entry of `ignore = [...]` must be a quoted column name string"
            td.tname)
          ~hint:"example: `ignore = [\"year\"]`" ();
        None
    ) es
  | Some _ ->
    Diagnostics.error ctx.diags ~code:"E383" ~loc
      ~message:(Printf.sprintf
        "table '%s': `ignore` must be a list of quoted column names, e.g. `ignore = [\"year\"]`"
        td.tname) ();
    []

(** Parse an inline jagged list table literal with exact nesting depth
    [List.length td.taxes + 1] (proposal §3). *)
let parse_inline_list_table ctx ~loc (td : table_decl) (e : expr) : Ir.table_values =
  let dim_sizes = List.map (fun a -> List.length (dim_levels_or_empty ctx a.ta_dim)) td.taxes in
  let parse_leaf_cell (cell_expr : expr) : Ir.expr list =
    let items = match cell_expr with
      | EList es ->
        let es = splice_date_ranges ctx es in
        List.map (resolve_inline_leaf ctx) es
      | EFuncCall ("date_range", args) ->
        List.map (resolve_inline_leaf ctx) (expand_date_range_to_consts ctx args)
      | _ ->
        Diagnostics.error ctx.diags ~code:"E202" ~loc
          ~message:(Printf.sprintf
            "list table '%s': each cell must be a bracketed list `[...]` (or `date_range(...)`)"
            td.tname)
          ~hint:(Printf.sprintf
            "a list table with %d axis/axes needs %d bracket level(s) around each cell's `[...]` list"
            (List.length td.taxes) (List.length td.taxes)) ();
        []
    in
    check_inline_const_values ctx ~loc td items;
    match td.tunit with
    | Some u -> scale_table_values ctx ~loc ~table_name:td.tname ~unit:u items
    | None   -> items
  in
  let rec collect_cells sizes expr : Ir.expr list list =
    match sizes with
    | [] -> [parse_leaf_cell expr]
    | sz :: rest ->
      match expr with
      | EList es ->
        if sz > 0 && List.length es <> sz then begin
          Diagnostics.error ctx.diags ~code:"E202" ~loc
            ~message:(Printf.sprintf
              "list table '%s': expected %d entries along axis (%d levels), got %d"
              td.tname sz sz (List.length es))
            ~hint:"write one `[...]` list per level of each axis, using `[]` for empty cells" ();
          []
        end else
          List.concat_map (collect_cells rest) es
      | _ ->
        Diagnostics.error ctx.diags ~code:"E202" ~loc
          ~message:(Printf.sprintf
            "list table '%s': expected a nested list of length %d for its declared axes"
            td.tname sz)
          ~hint:"write one outer `[...]` per declared axis, with each cell as `[...]`" ();
        []
  in
  let cells =
    if List.exists (fun s -> s = 0) dim_sizes then []
    else collect_cells dim_sizes e
  in
  let offsets_rev = ref [0] in
  let values_rev = ref [] in
  let cur = ref 0 in
  List.iter (fun cell ->
    List.iter (fun v -> values_rev := v :: !values_rev; incr cur) cell;
    offsets_rev := !cur :: !offsets_rev
  ) cells;
  Ir.Lists { offsets = List.rev !offsets_rev; values = List.rev !values_rev }

let expand_tables ctx =
  List.filter_map (fun (td : table_decl) ->
    let loc = diag_loc_of_ast_ctx ctx td.tloc in
    validate_table_header ctx td;
    Option.iter (fun u ->
      ctx.table_unit_dims <- (td.tname, unit_lit_to_dim u) :: ctx.table_unit_dims)
      td.tunit;
    let scale = match td.tunit with
      | Some u -> unit_to_model_time ctx 1.0 u
      | None   -> 1.0
    in
    let ir_kind = ir_param_kind_of_ast td.tkind in
    let ir_axes = List.map (fun (a : table_axis_decl) ->
      { Ir.axis_label = a.ta_label;
        Ir.axis_dim = a.ta_dim;
        Ir.axis_levels = dim_levels_or_empty ctx a.ta_dim }) td.taxes in
    (* A table with no axes and one value per cell is not a table (E222). *)
    if td.taxes = [] && td.tcell = TCellOne then begin
      Diagnostics.error ctx.diags
        ~code:"E222" ~loc
        ~message:(Printf.sprintf
          "table '%s' has no axes and one value per cell; a single scalar is a parameter or `let` constant, not a table"
          td.tname)
        ~hint:(Printf.sprintf
          "declare '%s' in `parameters { }` (or `let %s = …`), or add `[]` for a list (`%s : %s[] = …`)"
          td.tname td.tname td.tname (table_kind_label td.tkind))
        ();
      None
    end else
    let values_opt = match td.tvalue with
      | EFuncCall ("read", args) ->
        (match extract_path_arg ctx "read" args with
         | None -> None
         | Some path ->
           let default_val, default_empty_list = parse_table_default_arg ctx ~loc td ~scale args in
           let ignore_cols = parse_table_ignore_arg ctx ~loc td args in
           Some (load_table_file ctx path ~td ~loc ~scale ~default_val ~default_empty_list ~ignore_cols))
      | EFuncCall ("external", args) ->
        (match extract_path_arg ctx "external" args with
         | None -> None
         | Some ext_name ->
           let default_val, default_empty_list = parse_table_default_arg ctx ~loc td ~scale args in
           let ignore_cols = parse_table_ignore_arg ctx ~loc td args in
           let ext_cell = match td.tcell with TCellOne -> Ir.CellOne | TCellList -> Ir.CellMany in
           let ext_default = match default_val, default_empty_list with
             | Some v, _ -> Some (Ir.DefaultValue v)
             | None, true -> Some Ir.DefaultEmptyList
             | None, false -> None
           in
           let ext_declared_dims =
             Domain_registry.names ctx.domains |> List.sort compare
           in
           Some (Ir.External { Ir.ext_name; ext_cell; ext_default; ext_scale = scale; ext_ignore = ignore_cols; ext_declared_dims }))
      | inline_expr ->
        (match td.tcell with
         | TCellList -> Some (parse_inline_list_table ctx ~loc td inline_expr)
         | TCellOne ->
           let vals = flatten_expr_list ctx inline_expr in
           let dim_sizes = List.map (fun a -> List.length (dim_levels_or_empty ctx a.ta_dim)) td.taxes in
           let expected = List.fold_left ( * ) 1 dim_sizes in
           (if td.taxes <> [] && not (List.exists (fun s -> s = 0) dim_sizes)
               && List.length vals <> expected then
              Diagnostics.error ctx.diags
                ~code:"E202" ~loc
                ~message:(Printf.sprintf
                  "table '%s' declares axes [%s] (%d cells) but its inline value has %d cell%s"
                  td.tname
                  (String.concat ", " (List.map (fun a -> a.ta_dim) td.taxes))
                  expected (List.length vals)
                  (if List.length vals = 1 then "" else "s"))
                ~hint:"an inline table must list exactly one value per cell, in \
                       row-major order (last axis varies fastest)"
                ());
           check_inline_const_values ctx ~loc td vals;
           let vals = match td.tunit with
             | Some u -> scale_table_values ctx ~loc ~table_name:td.tname ~unit:u vals
             | None   -> vals
           in
           if vals = [] then None else Some (Ir.Scalars vals))
    in
    Option.map (fun values ->
      { Ir.name = td.tname; Ir.axes = ir_axes; Ir.kind = ir_kind;
        Ir.values; Ir.out_of_bounds = Ir.Error }) values_opt
  ) ctx.table_decls

(* Index compile-time scalar tables, compile-time list tables, and external
   tables right after [expand_tables] so `where` guards, `table_backed_knots`,
   and schedules can look them up cleanly. *)
let build_table_index ctx (tables : Ir.table list) : unit =
  Hashtbl.reset ctx.table_index;
  Hashtbl.reset ctx.list_table_index;
  Hashtbl.reset ctx.external_table_map;
  List.iter (fun (t : Ir.table) ->
    match find_table_decl ctx t.Ir.name with
    | None -> ()
    | Some td ->
      let dims = List.map (fun a -> a.ta_dim) td.taxes in
      match t.Ir.values with
      | Ir.Scalars cells ->
        Hashtbl.replace ctx.table_index t.Ir.name (Array.of_list cells, dims)
      | Ir.Lists { offsets; values } ->
        Hashtbl.replace ctx.list_table_index t.Ir.name (Array.of_list offsets, Array.of_list values, td)
      | Ir.External ext ->
        Hashtbl.replace ctx.external_table_map t.Ir.name (ext, td)
  ) tables

(* ── Probability-valued arguments ─────────────────────────────────────── *)

(* An argument of a distribution whose value must lie in [0, 1], as the model
   writes it: [pa_family] and [pa_arg] name it as the model spells them,
   [pa_meaning] completes "the probability that ...", and [pa_noun] says
   whether the value is "a probability" or "a proportion". *)
type probability_arg = {
  pa_family  : string;
  pa_arg     : string;
  pa_meaning : string;
  pa_noun    : string;
  pa_open    : bool;  (* the endpoints 0 and 1 are excluded *)
  pa_expr    : expr;
}

(* The arguments of a distribution, as written, whose value is a probability
   or proportion: `binomial` and `bernoulli` `p` and `zero_inflated` `pi`, in
   [0, 1], and the `mean` of `beta` and of `beta_binomial`, in the open
   interval (0, 1) because an endpoint makes a shape parameter zero (spec
   §12.2, "Proportion arguments"). A
   `diagnostic_test` contributes its base's arguments as written and its
   `sens` and `spec`, rather than the rewritten `p`, whose value cannot say
   which of the three is wrong. A reported distribution has none. *)
let rec probability_args (l : likelihood_kind) (acc : test_accuracy option)
  : probability_arg list =
  match acc with
  | Some ta ->
    let accuracy arg meaning e =
      { pa_family = "diagnostic_test"; pa_arg = arg; pa_meaning = meaning;
        pa_noun = "a probability"; pa_open = false; pa_expr = e } in
    probability_args ta.ta_base None
    @ [ accuracy "sens" "an infected individual tests positive" ta.ta_sens;
        accuracy "spec" "an uninfected individual tests negative" ta.ta_spec ]
  | None ->
    let table = match l with
      | LikBinomial _ ->
        [ ("binomial", "p", "each of the `n` trials is a success", "a probability", false) ]
      | LikBernoulli _ ->
        [ ("bernoulli", "p", "the outcome is 1", "a probability", false) ]
      | LikZeroInflatedNegBinomial _ ->
        [ ("zero_inflated", "pi", "a count is a structural zero", "a probability", false) ]
      | LikBeta _ ->
        [ ("beta", "mean", "", "a proportion", true) ]
      | LikBetaBinomial _ ->
        [ ("beta_binomial", "mean", "each of the `n` trials is a success", "a probability", false) ]
      | LikNegBinomial _ | LikPoisson _ | LikNormal _ | LikReported _ -> []
    in
    List.concat_map (fun (family, arg, meaning, noun, open_) ->
      List.filter_map (fun (k, e) ->
        if k = arg then
          Some { pa_family = family; pa_arg = arg; pa_meaning = meaning;
                 pa_noun = noun; pa_open = open_; pa_expr = e }
        else None) (likelihood_kwargs l)) table

(* E379: a probability-valued argument ([probability_args]) that is a
   compile-time constant ([const_value], the evaluator E423 uses) and either is
   not a finite number or lies outside its interval, [0, 1] or, for the `mean`
   of `beta` and `beta_binomial`, (0, 1). A parameter is not a constant
   and is not checked here; one declared `probability` is bounded by its kind
   (spec §4.4). [subject] names the declaration the distribution belongs to,
   and opens the message; [loc] is the span of the distribution call. Shared
   by observation measurements and drawn initial values, so both read one
   table. *)
let check_probability_args ctx ~(subject : string) ~(loc : Diagnostics.loc)
    (l : likelihood_kind) (acc : test_accuracy option) =
  List.iter (fun pa ->
    let what =
      match pa.pa_family, pa.pa_arg with
      | "diagnostic_test", "sens" -> "the `diagnostic_test` sensitivity"
      | "diagnostic_test", "spec" -> "the `diagnostic_test` specificity"
      | family, arg -> Printf.sprintf "the %s `%s`" family arg
    in
    let detail =
      match pa.pa_family, pa.pa_arg with
      | "diagnostic_test", _ ->
        Printf.sprintf
          "`%s` is the probability that %s, and the test's probability of a \
           positive result, `sens * p + (1 - spec) * (1 - p)`, is a \
           probability only when `sens` and `spec` lie in [0, 1]"
          pa.pa_arg pa.pa_meaning
      | "beta", _ ->
        "`mean` is the expected value of the observed proportion, so it lies \
         in (0, 1); `alpha = mean * concentration` and `beta = (1 - mean) * \
         concentration` are positive only strictly inside it"
      | "beta_binomial", _ ->
        "`mean` is the expected probability of success of each of the `n` \
         trials, so it lies in [0, 1] (`mean = 0` and `mean = 1` are the \
         exact point-mass limits at `k = 0` and `k = n`)"
      | _ ->
        Printf.sprintf "`%s` is the probability that %s, so it lies in [0, 1]"
          pa.pa_arg pa.pa_meaning
    in
    let interval = if pa.pa_open then "(0, 1)" else "[0, 1]" in
    let err message =
      Diagnostics.error ctx.diags ~code:"E379" ~loc
        ~message:(Printf.sprintf "%s: %s is not %s: %s"
          subject what pa.pa_noun message)
        ~detail
        ~hint:(Printf.sprintf
          "write `%s` as a value in %s, such as `%s = %s`, or estimate it as \
           a parameter declared `probability`"
          pa.pa_arg interval pa.pa_arg (if pa.pa_open then "0.5" else "0.95"))
        ()
    in
    match const_value ctx pa.pa_expr with
    | Some v when not (Float.is_finite v) ->
      err (Printf.sprintf "`%s` is not a finite number (%s)" pa.pa_arg (format_diag_float v))
    | Some v when (if pa.pa_open then v <= 0.0 || v >= 1.0
                   else v < 0.0 || v > 1.0) ->
      err (Printf.sprintf "`%s` is %.12g, outside %s" pa.pa_arg v interval)
    | Some _ | None -> ())
    (probability_args l acc)

(* ── Initial conditions ──────────────────────────────────────────────────── *)

(* E343: an observation likelihood written as an initial-state law. The
   observation vocabulary is wider than the initial-state one on purpose:
   these families describe a measurement of a compartment, not the compartment
   itself. Enumerating what is admissible is the useful half of the message. *)
let refuse_observation_law ctx ~(comp : string) ~(family : string)
    ~(loc : Diagnostics.loc) =
  Diagnostics.error ctx.diags ~code:"E343" ~loc
    ~message:(Printf.sprintf
      "initial condition '%s ~ %s(...)': `%s` is an observation likelihood, \
       not an initial-state law" comp family family)
    ~hint:"an integer compartment is seeded by `poisson(rate = ..)`, \
           `binomial(n = .., p = ..)` or `neg_binomial(mean = .., r = ..)`; a real \
           compartment by `normal(mean = .., sd = ..)`"
    ()

(* Lower one `comp ~ D(kw = ...)` init entry to its IR spec.

   [comp] is the expanded cell name, [is_real] its declared kind. Returns
   [None] when a diagnostic has already fired, in which case the entry is
   dropped and the compile is aborted by the error. *)
let init_law_spec ctx ~(comp : string) ~(is_real : bool) ~(loc : Diagnostics.loc)
    ~(env : (string * string) list) (l : likelihood_kind) : Ir.init_spec option =
  let family = lik_family_name l in
  let kwargs = likelihood_kwargs l in
  (* Reject an argument the family does not have, rather than dropping it — a
     typo'd `lambda =` on a poisson would otherwise seed the compartment from a
     missing `rate` with no sign that the author wrote anything. *)
  let check_no_extra required =
    List.iter (fun (k, _) ->
      if k <> "" && not (List.mem k required) then
        Diagnostics.error ctx.diags ~code:"E251" ~loc
          ~message:(Printf.sprintf
            "initial condition '%s ~ %s(...)': `%s` is not an argument of `%s`"
            comp family k family)
          ~hint:(Printf.sprintf "expected %s"
                   (String.concat ", " (List.map (fun r -> r ^ " = <expr>") required)))
          ()) kwargs
  in
  let kw required name =
    check_no_extra required;
    match List.assoc_opt name kwargs with
    | Some e -> Some (normalize_expr (resolve_expr ctx env e))
    | None ->
      Diagnostics.error ctx.diags ~code:"E250" ~loc
        ~message:(Printf.sprintf
          "initial condition '%s ~ %s(...)': missing required argument '%s'"
          comp family name)
        ~hint:(Printf.sprintf "write `%s ~ %s(%s)`" comp family
                 (String.concat ", " (List.map (fun r -> r ^ " = <expr>") required)))
        ();
      None
  in
  let diff e : Ir.diffable = { Ir.expr = e; Ir.grad = []; Ir.proj_grad = None; Ir.flow_grad = [] } in
  (* `CompartmentKind` selects the admissible set. A continuous law seeds no
     count and a count law seeds no reservoir, so the pair is refused here
     rather than made representable in the IR. *)
  let kind_mismatch expected =
    Diagnostics.error ctx.diags ~code:"E344" ~loc
      ~message:(Printf.sprintf
        "initial condition '%s ~ %s(...)': `%s` seeds %s, but '%s' is declared %s"
        comp family family expected comp
        (if is_real then "real" else "an integer compartment (a count)"))
      ~hint:(if is_real
             then "a real compartment is seeded by a continuous law — `normal(mean = .., sd = ..)`"
             else "an integer compartment is seeded by a count law — `poisson(rate = ..)`, \
                   `binomial(n = .., p = ..)` or `neg_binomial(mean = .., r = ..)`")
      ();
    None
  in
  (* The Binomial `p` reads its argument as a probability. A count or a
     rate passed there is charged `log(1e-10)` per individual outside the
     compartment — a large finite offset that no non-finite guard catches. The
     declared kind is the check; naming the parameter and its kind is what makes
     the message actionable. *)
  let check_probability_arg (e : Ir.expr) =
    match e with
    | Ir.Param pname ->
      let declared =
        List.find_map (fun (pd : param_decl) ->
          match pd with
          | PScalar { pname = n; pkind; _ } when n = pname -> Some pkind
          | PIndexed { pname = n; pkind; _ }
            when n = pname
                 || (String.length pname > String.length n
                     && String.sub pname 0 (String.length n + 1) = n ^ "_") -> Some pkind
          | _ -> None) ctx.param_decls
      in
      (match declared with
       | Some PProbability | None -> ()
       | Some k ->
         Diagnostics.error ctx.diags ~code:"E344" ~loc
           ~message:(Printf.sprintf
             "initial condition '%s ~ binomial(...)': `p` is the parameter '%s', \
              declared `%s`; binomial's `p` is a probability"
             comp pname (param_kind_to_string k))
           ~hint:(Printf.sprintf
             "declare '%s : probability in [0, 1]`, or seed '%s' with a count law \
              — `poisson(rate = ..)` or `neg_binomial(mean = .., r = ..)`" pname comp)
           ())
    | _ -> ()
  in
  match l with
  | LikPoisson _ when is_real -> kind_mismatch "an integer compartment (a count)"
  | LikBinomial _ when is_real -> kind_mismatch "an integer compartment (a count)"
  | LikNegBinomial _ when is_real -> kind_mismatch "an integer compartment (a count)"
  | LikNormal _ when not is_real -> kind_mismatch "a real compartment"
  | LikPoisson _ ->
    Option.map (fun rate -> Ir.InitCount (Ir.InitPoisson { Ir.rate = diff rate }))
      (kw ["rate"] "rate")
  | LikBinomial _ ->
    (match kw ["n"; "p"] "n", kw ["n"; "p"] "p" with
     | Some n, Some pe -> check_probability_arg pe;
       Some (Ir.InitCount (Ir.InitBinomial { Ir.n; Ir.p = diff pe }))
     | _ -> None)
  | LikNegBinomial _ ->
    (match kw ["mean"; "r"] "mean", kw ["mean"; "r"] "r" with
     | Some mean, Some r ->
       Some (Ir.InitCount (Ir.InitNegBinomial { Ir.mean = diff mean;
                                                Ir.dispersion = diff r }))
     | _ -> None)
  | LikNormal _ ->
    (match kw ["mean"; "sd"] "mean", kw ["mean"; "sd"] "sd" with
     | Some mean, Some sd ->
       Some (Ir.InitReal (Ir.InitNormal { Ir.mean = diff mean; Ir.sd = diff sd }))
     | _ -> None)
  | LikReported _ -> None
  | LikBetaBinomial _ | LikBeta _ | LikBernoulli _ | LikZeroInflatedNegBinomial _ ->
    refuse_observation_law ctx ~comp ~family ~loc;
    None

let expand_init ctx ~(comps : Ir.compartment list) =
  (* Hashtbl + queue to implement override-by-source-order: later entries win,
     but insertion order is preserved for deterministic output. *)
  let tbl   : (string, Ir.init_spec) Hashtbl.t = Hashtbl.create 64 in
  let order : string Queue.t = Queue.create () in
  let add_entry name value =
    if not (Hashtbl.mem tbl name) then Queue.add name order;
    Hashtbl.replace tbl name value
  in
  let real_comps : (string, unit) Hashtbl.t = Hashtbl.create 8 in
  List.iter (fun (c : Ir.compartment) ->
    match c.Ir.kind with Ir.Real -> Hashtbl.replace real_comps c.Ir.name () | Ir.Integer -> ())
    comps;
  let balance_target = Option.map (fun (bd : balance_decl) -> bd.bcomp) ctx.balance_decl in
  (* Resolve one entry's value against [env], emitting the diagnostics a law
     placement or kind error deserves. *)
  let spec_of ie env concrete_name : Ir.init_spec option =
    match ie.ivalue with
    | IVExpr e -> Some (Ir.Deterministic (normalize_expr (resolve_expr ctx env e)))
    | IVLaw (_, Some _, lloc) ->
      (* A `diagnostic_test` is rewritten to a binomial in the parser, so it
         reaches here looking like one; the accuracy is what marks it. *)
      refuse_observation_law ctx ~comp:concrete_name ~family:"diagnostic_test"
        ~loc:(diag_loc_of_ast_ctx ctx lloc);
      None
    | IVLaw (l, None, lloc) ->
      let loc = diag_loc_of_ast_ctx ctx lloc in
      (* The balance stage recomputes its target from the declared expression
         after every substep (`lifecycle.rs`), so a draw placed there never
         survives to the first scored state: the model would read as stochastic
         and behave deterministically. *)
      if balance_target = Some ie.icomp then begin
        Diagnostics.error ctx.diags ~code:"E345" ~loc
          ~message:(Printf.sprintf
            "initial condition '%s ~ %s(...)': '%s' is the `balance { }` target, so \
             the balance expression overwrites it after every substep and the draw \
             is discarded"
            ie.icomp (lik_family_name l) ie.icomp)
          ~hint:"draw one of the other compartments and let `balance` absorb it, or \
                 drop the `balance { }` block and write the budget as an init \
                 expression (`S = N0 - I`, which reads the drawn `I`)"
          ();
        None
      end else
        init_law_spec ctx ~comp:concrete_name
          ~is_real:(Hashtbl.mem real_comps concrete_name) ~loc ~env l
  in
  (* Every emitted init key must name an expanded compartment cell. Without
     the check, `init { S = N0 }` against a stratified `S` would emit an entry
     named `S`, which is not a cell (the cells are `S_child`, `S_adult`), and
     those cells would start at 0 with no diagnostic. One located E277 per
     offending entry, worded by which of the cases below it is. *)
  let check_membership ie concrete_name =
    if not (Hashtbl.mem ctx.expanded_comp_tbl concrete_name) then begin
      let loc = diag_loc_of_ast_ctx ctx ie.iloc in
      if Hashtbl.mem ctx.comp_tbl ie.icomp then begin
        (* The base compartment exists, but this key is not a real cell:
           a bare stratified reference, or a wrong/partial index set. *)
        match expand_compartment_name ctx ie.icomp with
        | [] ->
          (* No cells: a dimension the compartment is stratified by has no
             levels, typically because its data file could not be read, which
             is reported where the dimension is read. *)
          Diagnostics.error ctx.diags ~code:"E277" ~loc
            ~message:(Printf.sprintf
              "initial condition '%s' names a cell of compartment '%s', which \
               has no cells: a dimension it is stratified by has no levels"
              concrete_name ie.icomp)
            ~hint:"fix the dimension's levels first (a `read(...)` whose file \
                   is missing is reported on its own)"
            ()
        | first :: _ as cells ->
          Diagnostics.error ctx.diags ~code:"E277" ~loc
            ~message:(Printf.sprintf
              "initial condition '%s' does not name an expanded compartment \
               cell — compartment '%s' is stratified and requires explicit \
               strata in `init`"
              concrete_name ie.icomp)
            ~hint:(Printf.sprintf
              "specify each cell, e.g. %s = ...   (cells: %s)"
              first (String.concat ", " cells))
            ()
      end else
        Diagnostics.error ctx.diags ~code:"E277" ~loc
          ~message:(Printf.sprintf
            "initial condition '%s' names an unknown compartment" concrete_name)
          ~hint:"check the `compartments` block; init keys must be real \
                 (expanded) compartment cells"
          ()
    end
  in
  List.iter (fun ie ->
    (* Once per entry, before it expands to cells: a constant is the same in
       every cell. *)
    (match ie.ivalue with
     | IVLaw (l, None, lloc) ->
       check_probability_args ctx
         ~subject:(Printf.sprintf "initial condition '%s ~ %s(...)'" ie.icomp
                     (lik_family_name l))
         ~loc:(diag_loc_of_ast_ctx ctx lloc) l None
     | IVLaw (_, Some _, _) -> () (* refused whole, E343, by [spec_of] *)
     | IVExpr _ -> ());
    if Hashtbl.mem ctx.derived_tbl ie.icomp then begin
      Diagnostics.error ctx.diags ~code:"E426"
        ~loc:(diag_loc_of_ast_ctx ctx ie.iloc)
        ~message:(Printf.sprintf
          "initial condition cannot assign to derived compartment '%s'" ie.icomp)
        ~hint:(Printf.sprintf
          "'%s' is determined algebraically by its `: derived = ...` formula; remove its `init` entry"
          ie.icomp)
        ()
    end else if ie.ibindings = [] then begin
      (* Positional or bare form *)
      let concrete_name =
        if ie.iindices = [] then ie.icomp
        else
          (* `init { S[age = b, sex = a] = 100 }` has to name the cell every
             other reference to it names, so named indices are put in the
             compartment's dimension order first. The match below duplicates
             `index_item_to_str`; if the two disagreed, `init` would seed a
             different cell from the one rates and projections read. *)
          let items = resolve_index_order ctx ~loc:Diagnostics.no_loc
                        ~what:(Printf.sprintf "compartment '%s'" ie.icomp)
                        ~dims:(comp_dims ctx ie.icomp) ie.iindices in
          let idx_vals = List.map (function
            | IPosn (EIdent (s, _))     -> s
            | IPosn (EConst f)          -> string_of_float f
            | INamed (_, EIdent (s, _)) -> s
            | _                         -> "?"
          ) items in
          String.concat "_" (ie.icomp :: idx_vals)
      in
      check_membership ie concrete_name;
      (match spec_of ie [] concrete_name with
       | Some spec -> add_entry concrete_name spec
       | None -> ())
    end else begin
      (* Loop binding form *)
      let combos =
        cartesian_product ~loc:(diag_loc_of_ast_ctx ctx ie.iloc) ie.ibindings ctx in
      List.iter (fun env ->
        let parts = name_parts_from_bindings ie.ibindings env in
        let concrete_name =
          if parts = [] then ie.icomp
          else ie.icomp ^ "_" ^ String.concat "_" parts
        in
        check_membership ie concrete_name;
        (match spec_of ie env concrete_name with
         | Some spec -> add_entry concrete_name spec
         | None -> ())
      ) combos
    end
  ) ctx.init_entries;
  (* Every entry is emitted as its own expression or law; whether an entry is
     constant is not a shape the IR distinguishes, so a block that mixes a
     literal with a parameterized entry is represented entry by entry. *)
  Queue.fold (fun acc name ->
    acc @ [(name, Hashtbl.find tbl name)]
  ) [] order

(* ── Simulate / output ───────────────────────────────────────────────────── *)

let expand_simulate ctx =
  match ctx.simulate with
  | None ->
    { Ir.t_start = 0.0; Ir.t_end = 100.0;
      Ir.dt = None; Ir.rng_seed = None;
      Ir.integrator = Ir.Rk4; Ir.t_end_anchor = None; Ir.t_start_anchor = None }
  | Some sd ->
    (* `from = first_obs`: the start is resolved per run from the bound data,
       exactly as an anchored `to` is. `t_start` is baked NaN, and so is every
       start derived from it ([sim_t_start]). *)
    let (t_start, t_start_anchor) =
      match Lower.instant_horizon ctx ~what:"`simulate.from`" ~context:"simulate.from"
              ?bare:(sim_bare "from")
              ~anchor_what:"`simulate { from }`"
              ~example:"`from = first_obs - 7 'days`" sd.sim_from with
      | Lower.At_anchor a -> (Float.nan, Some a)
      | Lower.At f -> (f, None)
      | Lower.At_expr _ | Lower.At_bad -> (Float.nan, None)
    in
    let start_refused =
      t_start_anchor = None && mentions_obs_anchor (Time_pos.expr sd.sim_from) in
    (* `to = last_obs + 4 'weeks`. The anchor field carries the horizon
       and `t_end` is baked NaN, not a placeholder number. Two placeholders
       would compare equal, which silently defeats every equality-based horizon
       guard (`refuse_scenario_horizon`, the `--to` conflict rule,
       `check_baked_recurring_ends`, the `--obs` preflight); NaN makes each of
       them fail closed. `CompiledModel::new` refuses the model outright until
       the runtime resolver substitutes and clears the anchor. *)
    let (t_end, t_end_anchor) =
      match Lower.instant_horizon ctx ~what:"`simulate.to`" ~context:"simulate.to"
              ?bare:(sim_bare "to")
              ~anchor_what:"`simulate { to }`"
              ~example:"`to = last_obs + 4 'weeks`" sd.sim_to with
      | Lower.At_anchor a -> (Float.nan, Some a)
      | Lower.At f -> (f, None)
      | Lower.At_expr _ | Lower.At_bad -> (Float.nan, None)
    in
    (* An anchor in a refused shape was reported by `classify_anchor`; the
       horizon check below would only repeat the mistake as E602. *)
    let horizon_refused =
      t_end_anchor = None && mentions_obs_anchor (Time_pos.expr sd.sim_to) in
    (* The horizon must be a forward interval. An empty or reversed
       one gives an empty output grid, so every backend's loop never runs and
       the run exits 0 with a header-only table. The Rust IR loader refuses it
       (`InvalidHorizon`), but only after `camdlc` has reported success, so
       refuse it here, naming both resolved values. An anchored `to` bakes NaN
       on purpose and is resolved later, so it is skipped as the loader skips
       it. Located at the `to = ...` entry. *)
    if t_end_anchor = None && t_start_anchor = None
       && not horizon_refused && not start_refused
       && not (Float.is_finite t_start && Float.is_finite t_end
               && t_end > t_start) then begin
      let unit = match ctx.time_unit with
        | Days -> " 'days" | Weeks -> " 'weeks" | Months -> " 'months"
        | Years -> " 'years" | _ -> "" in
      let loc = match sd.sim_to_loc with
        | Some l -> diag_loc_of_ast_ctx ctx l
        | None -> Diagnostics.no_loc in
      Diagnostics.error ctx.diags ~code:"E602" ~loc
        ~message:(Printf.sprintf
          "`simulate` horizon is not a forward interval: from = %g%s, \
           to = %g%s (model time); `to` must be later than `from`"
          t_start unit t_end unit)
        ~hint:(if t_end = t_start then
                 "an empty horizon simulates nothing — set `to` later than `from`"
               else
                 "`from` and `to` look swapped — if they are dates, check their \
                  order; `to` is the end of the simulated period")
        ()
    end;
    (* `dt` is unit-aware like from/to: `dt = 0.05 'months` is folded to
       model time units ([Lower.length]). None when omitted, so the CLI
       default or `--dt` applies. *)
    let dt = Option.map (Lower.length ctx ~context:"simulate.dt") sd.sim_dt in
    (* Build the tagged integrator. atol/rtol are dimensionless adaptive
       tolerances (ratios, not times). The dimension checker does not visit
       the simulate block, so the net (population, time) dimension is checked
       here ([const_expr_dim]): `1e-8 'days`, `(1e-8) 'days` and
       `0.5 * 1 'day` are all rejected, while a dimensionless `'ratio` unit is
       accepted. rk4 takes no tolerances; the grammar permits `rk4 { ... }`,
       so it is refused here (E106). *)
    let resolve_tol name = function
      | None -> None
      | Some (e, eloc) ->
        (match const_expr_dim e with
         | Some d when d <> (0, 0) ->
           Diagnostics.error ctx.diags ~code:"E106"
             ~loc:(diag_loc_of_ast_ctx ctx eloc)
             ~message:(Printf.sprintf
               "`%s` must be dimensionless: drop the unit (it is a tolerance, not a time)" name)
             ~hint:(Printf.sprintf "write `%s = 1e-8`" name) ();
           None
         | _ -> Some (resolve_float_expr ctx e))
    in
    let integrator =
      match sd.sim_integrator with
      | None -> Ir.Rk4   (* no integrator key: tolerances cannot be parsed without one *)
      | Some ("rk4", mloc) ->
        if sd.sim_atol <> None || sd.sim_rtol <> None then
          Diagnostics.error ctx.diags ~code:"E106"
            ~loc:(diag_loc_of_ast_ctx ctx mloc)
            ~message:"`integrator = rk4` takes no tolerances (atol/rtol are rk45-only)"
            ~hint:"write `integrator = rk45 { atol = .., rtol = .. }`" ();
        Ir.Rk4
      | Some ("rk45", _) ->
        Ir.Rk45 { atol = resolve_tol "atol" sd.sim_atol;
                  rtol = resolve_tol "rtol" sd.sim_rtol }
      | Some (other, mloc) ->
        Diagnostics.error ctx.diags ~code:"E106"
          ~loc:(diag_loc_of_ast_ctx ctx mloc)
          ~message:(Printf.sprintf "unknown integrator '%s': expected `rk4` or `rk45`" other)
          ~hint:"`integrator = rk4` or `integrator = rk45 { atol = .., rtol = .. }`" ();
        Ir.Rk4
    in
    { Ir.t_start; Ir.t_end;
      Ir.dt; Ir.rng_seed = None;
      Ir.integrator; Ir.t_end_anchor; Ir.t_start_anchor }

let expand_output ctx =
  (* The output schedule stores no upper bound: the runtime derives output
     times from `[start, simulation.t_end]` at emission, so `t_end` is the
     only horizon. Only `start` is set here. *)
  let t_start = sim_t_start ctx in
  (* Default the output schedule's start to the requested window origin,
     t_start, so the trajectory covers exactly [t_start, t_end] = [from, to].
     Two directions matter:
       - t_start < 0 (anchored `from = date(...)` before `origin`): starting
         at 0 would leave no snapshots in [t_start, 0), so `--obs-only` / any
         state-at-obs-time path (snap_at) can't find a snapshot for the
         pre-origin observations and hard-exits. start = t_start covers them.
       - t_start > 0 (anchored `from` after `origin`, or unanchored from > 0):
         starting at 0 would emit — and record — over [0, t_end] instead of
         [from, to], yielding rows at times the dynamics never visited (and
         non-monotonic time next to the t_start prologue snapshot).
     start = t_start is correct in both directions (and trivially at t_start = 0).
     (start applies only to the regular schedule; `at = [...]` lists explicit
     times.) *)
  let start = t_start in
  let times = match ctx.output_decl with
    | Some { out_trajectories = Some ot; _ } ->
      (match ot.otschedule with
       | SchedEvery p ->
         Ir.OutRegular { Ir.start;
                         Ir.step = Lower.cadence ctx ~what:"an output schedule's `every`"
                             ~context:"output trajectories.every" ~field:"every" p }
       | SchedAt ps ->
         Ir.OutAtTimes (Lower.instant_list_const ctx ~what:"an output time"
                          ~context:"output trajectories.at" ps))
    | _ -> Ir.OutRegular { Ir.start; Ir.step = 1.0 }
  in
  { Ir.times;
    Ir.trajectory   = true;
    Ir.observations = true;
  }

(* ── Intervention expansion ──────────────────────────────────────────────── *)

(** Resolve an AST expression to a bare compartment name, for the
    `from =` / `to =` arguments of transfer actions.

    An expression that resolves to anything other than [Ir.Pop] is reported
    as E264, naming the kind of expression it is, and gives the placeholder
    ["?"] so that other errors in the same intervention are still reported.
    The error fails the compile, so ["?"] never reaches the IR as a
    compartment name. *)
let resolve_comp_name ctx env e =
  match resolve_expr ctx env e with
  | Ir.Pop name -> name
  | other ->
    let kind = match other with
      | Ir.Param p    -> Printf.sprintf "parameter reference ('%s')" p
      | Ir.ConstRef c -> Printf.sprintf "model constant reference ('%s')" c
      | Ir.PopSum _   -> "a sum of populations (PopSum)"
      | Ir.BinOp _    -> "an arithmetic expression"
      | Ir.UnOp _     -> "a unary expression"
      | Ir.Const _    -> "a constant"
      | Ir.UnitLiteral _ -> "a unit literal"
      | Ir.Cond _     -> "a conditional"
      | Ir.TimeFunc _ -> "a time-function reference"
      | Ir.ForcingBasis _ -> "a forcing basis function"
      | Ir.TableLookup _ -> "a table lookup"
      | Ir.Time       -> "the time symbol"
      | Ir.Dt         -> "the integrator step `dt`"
      | Ir.Projected  -> "a projected value"
      | Ir.ObsColumnRef c -> Printf.sprintf "an observation data column ('%s')" c
      | Ir.ObsFlowRef f -> Printf.sprintf "an observation flow binding ('%s')" f
      | Ir.Pop _      -> "a compartment" (* unreachable by pattern *)
      | Ir.UncheckedDim _ -> "a dimensional-escape expression"
      | Ir.Reduce _   -> "a sum (reduce)"
      | Ir.BindingRef _ -> "a binding reference"
      | Ir.PerEvalRef _ -> "a per-eval binding reference"
      | Ir.ObsAnchor _ -> "an observation anchor"
    in
    Diagnostics.error ctx.diags
      ~code:"E264"
      ~loc:Diagnostics.no_loc
      ~message:(Printf.sprintf
        "expected a bare compartment name, got %s" kind)
      ~hint:"`from =` / `to =` in a transfer action must name a \
             compartment directly (e.g. `from = S`, not `from = S + R`)"
      ();
    "?"

(* ── Time function expansion ──────────────────────────────────────────────── *)

(** Load times and values for one level of an indexed interpolated function.
    Reads the file, finds columns by name from header, filters rows where the
    key column equals key_val. Returns (times, values) as float lists. *)
let load_interpolated_for_level ctx path ~key_col ~key_val ~time_col ~value_col =
  let key_ci   = ref (-1) in
  let time_ci  = ref 0 in
  let value_ci = ref 0 in
  let times  = ref [] in
  let values = ref [] in
  let on_header headers =
    let find_col name =
      match List.find_index (fun h -> h = name) headers with
      | Some i -> i
      | None ->
        Diagnostics.error ctx.diags ~code:"E219" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf "%s: column '%s' not found in header" path name) ();
        0
    in
    key_ci   := if key_col = "" then -1 else find_col key_col;
    time_ci  := find_col time_col;
    value_ci := find_col value_col
  in
  (* A forcing's time_col is internal time. A bare number is taken directly; an
     ISO date (YYYY-MM-DD) resolves via the model's origin + time_unit — the
     same rule observation-data time columns and instant/duration tables follow
     (docs/dates.md, "The one rule"). A failure is reported as E209 rather
     than dropped: dropping the time while keeping the value would misalign
     the two arrays, and the runtime would then interpolate to 0
     everywhere. *)
  let parse_time_cell row_num cell =
    match float_of_string_opt cell with
    | Some t -> Some t
    | None ->
      (match parse_iso_date cell, ctx.origin with
       | Ok _, Some origin_str ->
         (try Some (parse_date_to_float origin_str cell ctx.time_unit)
          with Failure msg | Invalid_argument msg ->
            Diagnostics.error ctx.diags ~code:"E209" ~loc:Diagnostics.no_loc
              ~message:(Printf.sprintf
                "%s row %d: time_col cell '%s' is not a number or resolvable ISO date (%s)"
                path row_num cell msg)
              ();
            None)
       | Ok _, None ->
         Diagnostics.error ctx.diags ~code:"E209" ~loc:Diagnostics.no_loc
           ~message:(Printf.sprintf
             "%s row %d: time_col has date cell '%s' but the model declares no origin"
             path row_num cell)
           ~hint:"add a top-level `origin = date(\"YYYY-MM-DD\")`, or use numeric \
                  day-offsets in the time column"
           ();
         None
       | Error why, _ ->
         Diagnostics.error ctx.diags ~code:"E209" ~loc:Diagnostics.no_loc
           ~message:(Printf.sprintf
             "%s row %d: time_col cell '%s' is neither a number nor an ISO date (%s)"
             path row_num cell why)
           ();
         None)
  in
  let parse_value_cell row_num cell =
    match float_of_string_opt cell with
    | Some v -> Some v
    | None ->
      Diagnostics.error ctx.diags ~code:"E209" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "%s row %d: value_col cell '%s' is not a number" path row_num cell)
        ();
      None
  in
  let on_row row_num cols =
    let get i = String.trim (try List.nth cols i with _ -> "") in
    if !key_ci < 0 || get !key_ci = key_val then
      (* Push time and value together so a parse failure cannot desync the two
         arrays — a diagnostic has already been emitted, which fails the compile. *)
      match parse_time_cell row_num (get !time_ci),
            parse_value_cell row_num (get !value_ci) with
      | Some t, Some v ->
        times  := t :: !times;
        values := v :: !values
      | _ -> ()
  in
  let on_done () = (List.rev !times, List.rev !values) in
  match read_csv_rows ctx path
          ~ref_desc:"the forcing data reference"
          ~ref_hint_example:"data = \"data/forcing.tsv\""
          ~on_header ~on_row ~on_done with
  | Some result -> result
  | None -> ([], [])

let expand_time_function_one ctx fname (env : (string * string) list)
    (findices : index_binding list) ~(fspan : Ast.loc) (fkind_v : forcing_kind) (funit : unit_lit) fargs =
  let fkind = forcing_kind_name fkind_v in
  (* Every time-role keyword is lowered through its kind's [Lower] function,
     at a position built by the forcing schema (time_census.ml) with the same
     location the census gives it. *)
  let forcing_context = Printf.sprintf "forcing '%s'" fname in
  (* Forcing args carry a typed [farg_value] (FStr | FExpr). Each consumer
     below requires the arm matching its kwarg's role, so a wrong-form value
     (a bare word where a file column is meant, a quoted string where a model
     name is meant, a quoted `method`) is a diagnostic naming the fix. The
     reader's rule: quoted is outside the model (a file or column), bare is
     inside the model or a closed enum. *)

  (* Unwrap a model-expression arg (amplitude, period, values, on, lag, …). A
     quoted string in one of these positions is a value-shape error (E412). *)
  let expr_of_farg key = function
    | FExpr e -> Some e
    | FStr _  ->
      Diagnostics.error ctx.diags ~code:"E412" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': `%s` takes a model expression, not a quoted string" fname key)
        ~hint:(Printf.sprintf "remove the quotes: `%s = <expression>`" key)
        ();
      None
  in
  let get_kw key =
    match List.assoc_opt key fargs with
    | None   ->
      Diagnostics.error ctx.diags ~code:"E403" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "time function '%s' missing required argument '%s'" fname key)
        ~hint:(Printf.sprintf "Add '%s = <value>' to the forcing function body." key)
        ();
      Ir.Const 0.0
    | Some fv -> (match expr_of_farg key fv with
                  | Some e ->
                    (match Time_census.Forcing_schema.role fkind_v key with
                     | Some Time_census.Forcing_schema.Length_value ->
                       Lower.length_expr ctx env ~context:forcing_context
                         (Time_census.Forcing_schema.length ~loc:fspan e)
                     | Some Time_census.Forcing_schema.Phase_value ->
                       Lower.phase_expr ctx env ~context:forcing_context
                         (Time_census.Forcing_schema.phase ~loc:fspan e)
                     | _ -> resolve_expr ctx env e)
                  | None   -> Ir.Const 0.0)
  in
  let get_kw_list key =
    match List.assoc_opt key fargs with
    | None   ->
      Diagnostics.error ctx.diags ~code:"E403" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "time function '%s' missing required argument '%s'" fname key)
        ~hint:(Printf.sprintf "Add '%s = <value>' to the forcing function body." key)
        ();
      []
    | Some fv -> match expr_of_farg key fv with
      | Some e when Time_census.Forcing_schema.role fkind_v key
                    = Some Time_census.Forcing_schema.Instants ->
        (* interpolated `times`: each entry an instant. *)
        List.map (fun p ->
          match Lower.instant_expr ctx env
                  ~context:(Printf.sprintf "`%s` of forcing '%s'" key fname) p with
          | Lower.At_expr ir -> ir
          | Lower.At f -> Ir.Const f
          | Lower.At_anchor a -> Ir.ObsAnchor a
          | Lower.At_bad -> Ir.Const 0.0)
          (Time_census.Forcing_schema.instant_entries ~loc:fspan e)
      | Some (EList es) -> List.map (resolve_expr ctx env) es
      | Some e          -> [resolve_expr ctx env e]
      | None            -> []
  in
  (* `breakpoints = [last_obs, last_obs + 1 'weeks]`. A separate reader from
     `get_kw_list`, which `values`, `times` and `coefs` share: an anchor is a
     time, so it belongs in a knot list and nowhere else. Routing it through
     the shared closure would silently make `values = [last_obs]` legal. *)
  let get_anchor_list key ~what ~example =
    match List.assoc_opt key fargs with
    | None ->
      Diagnostics.error ctx.diags ~code:"E403" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "time function '%s' missing required argument '%s'" fname key)
        ~hint:(Printf.sprintf "Add '%s = [<time>, ...]' to the forcing function body." key)
        ();
      []
    | Some fv ->
      let one (p : Time_pos.instant Time_pos.t) : Ir.expr =
        match Lower.instant_expr ctx env
                ~context:(Printf.sprintf "`%s` of forcing '%s'" key fname)
                ~anchor:(what, example) p with
        | Lower.At_anchor a -> Ir.ObsAnchor a
        (* The classifier already reported; keep expanding so the author sees
           every error in one pass. *)
        | Lower.At_bad -> Ir.Const 0.0
        | Lower.At_expr ir -> ir
        | Lower.At f -> Ir.Const f
      in
      (match expr_of_farg key fv with
       | Some e -> List.map one (Time_census.Forcing_schema.instant_entries ~loc:fspan e)
       | None   -> [])
  in
  let get_breakpoints_list () =
    get_anchor_list "breakpoints" ~what:"a `breakpoints` entry"
      ~example:"`breakpoints = [last_obs, last_obs + 1 'weeks]`"
  in
  (* The spline kinds' shared readers (periodic_spline, bspline). *)
  let spline_int_const kind expr label default =
    let ir = resolve_expr ctx env expr in
    let unwrap = function
      | Ir.Const f | Ir.UnitLiteral { value = f; _ } -> Some f
      | Ir.UncheckedDim { inner = Ir.Const f; _ } -> Some f
      | _ -> None
    in
    match unwrap ir with
    | Some f when Float.is_integer f && f >= 0.0 -> int_of_float f
    | _ ->
      Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "%s '%s': '%s' must be a non-negative integer constant" kind fname label)
        ~hint:(Printf.sprintf "Use a numeric integer literal, e.g. %s = 6" label)
        ();
      default
  in
  (* The runtime evaluator's fixed workspaces hold degree <= 5
     (`sim::bspline::MAX_DEGREE`). *)
  let spline_max_degree = 5 in
  let spline_degree () =
    let d = match List.assoc_opt "degree" fargs with
      | None -> 3
      | Some fv -> (match expr_of_farg "degree" fv with
          | Some e -> spline_int_const fkind e "degree" 3 | None -> 3)
    in
    if d > spline_max_degree then begin
      Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "%s '%s': degree (%d) must be at most %d"
                    fkind fname d spline_max_degree)
        ~hint:"Use degree = 3 (cubic) unless you need otherwise."
        ();
      3
    end else d
  in
  (* `coefs = smooth(level = a, slope = b, scale = tau, modes = z,
     per = 1 'weeks)`, the whitened penalized curve. `modes` names an indexed
     parameter family with exactly n_basis - 2 cells, each declared `real`
     with prior exactly normal(mu = 0, sigma = 1) (E414 otherwise); `level`,
     `slope` and `scale` are scalar expressions; `per` is the reference
     duration. *)
  let spline_smooth ~knots_ok ~n_basis ~degree kws =
    let err code msg hint =
      Diagnostics.error ctx.diags ~code ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "bspline '%s': %s" fname msg) ~hint ()
    in
    let keys = [ "level"; "slope"; "scale"; "modes"; "per" ] in
    List.iter (fun (k, _) ->
      if not (List.mem k keys) then
        err "E413" (Printf.sprintf "`smooth` has no argument '%s'" k)
          "smooth takes level, slope, scale, modes and per.") kws;
    let arg k = match List.assoc_opt k kws with
      | Some e -> Some e
      | None ->
        err "E413" (Printf.sprintf "`smooth` is missing '%s'" k)
          "smooth(level = a, slope = b, scale = tau, modes = z, per = 1 'weeks)";
        None
    in
    let expr k = match arg k with Some e -> resolve_expr ctx env e | None -> Ir.Const 0.0 in
    if degree < 2 then
      err "E413" (Printf.sprintf "`smooth` needs degree at least 2, so the curve has curvature; it is %d" degree)
        "Use degree = 3 (the default).";
    let level = expr "level" and slope = expr "slope" and scale = expr "scale" and per = expr "per" in
    let n_modes = n_basis - 2 in
    let modes = match arg "modes" with
      | None -> []
      | Some (EIdent (fam, _)) ->
        (match List.find_opt (function PIndexed p -> p.pname = fam | PScalar _ -> false) ctx.param_decls with
         | Some (PIndexed p) ->
           let cells = expand_indexed_decl_names ctx p.pname p.pdims in
           if knots_ok && List.length cells <> n_modes then
             err "E413" (Printf.sprintf
                 "`modes = %s` has %d cells but %d basis functions need n_basis - 2 = %d"
                 fam (List.length cells) n_basis n_modes)
               "Index the family by a dimension with n_basis - 2 levels.";
           let const_of e = match resolve_expr ctx env e with
             | Ir.Const v | Ir.UnitLiteral { value = v; _ }
             | Ir.UncheckedDim { inner = Ir.Const v; _ } -> Some v
             | Ir.UnOp { op = Ir.Neg; arg = Ir.Const v } -> Some (-. v)
             | _ -> None
           in
           let standard_normal = match p.pprior with
             | Some { ps_name = "normal"; ps_args; ps_pool_over = None } ->
               List.length ps_args = 2
               && (match List.assoc_opt "mu" ps_args with Some e -> const_of e = Some 0.0 | None -> false)
               && (match List.assoc_opt "sigma" ps_args with Some e -> const_of e = Some 1.0 | None -> false)
             | _ -> false
           in
           if p.pkind <> PReal || not standard_normal then
             err "E414" (Printf.sprintf
                 "the modes `%s` must be declared `real` with prior exactly normal(mu = 0.0, sigma = 1.0)" fam)
               (Printf.sprintf "Declare `%s[...] : real 'ratio ~ normal(mu = 0.0, sigma = 1.0)`, with no range, so the samplers move it on the identity scale." fam);
           List.map (fun c -> Ir.Param c) cells
         | _ ->
           err "E413" (Printf.sprintf "`modes = %s` must name an indexed parameter family" fam)
             "Declare `z[mode] : real ... ~ normal(mu = 0.0, sigma = 1.0)` and write `modes = z`.";
           [])
      | Some _ ->
        err "E413" "`modes` must be the bare name of an indexed parameter family"
          "Write `modes = z` for a family `z[mode]`.";
        []
    in
    Ir.Coefs_smooth { level; slope; scale; modes; per }
  in
  (* `link = identity | log`, a bare closed enum (as `method`). *)
  let spline_link () =
    match List.assoc_opt "link" fargs with
    | None | Some (FExpr (EIdent ("identity", _))) -> Ir.Link_identity
    | Some (FExpr (EIdent ("log", _))) -> Ir.Link_log
    | Some (FExpr (EIdent (v, _))) ->
      Diagnostics.error ctx.diags ~code:"E411" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': unknown link '%s' — expected identity or log" fname v)
        ~hint:"link is a bare enum: `link = log`"
        ();
      Ir.Link_identity
    | Some _ ->
      Diagnostics.error ctx.diags ~code:"E411" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': link must be a bare enum — write link = log or link = identity" fname)
        ~hint:"one of: identity, log"
        ();
      Ir.Link_identity
  in
  (* A file selector (a `data =` path or a `*_col =` file column): requires a
     quoted string (E410 if bare). A bare identifier here would be
     indistinguishable from a model name. *)
  let get_file_col key default =
    match List.assoc_opt key fargs with
    | None                          -> default
    | Some (FStr s)                 -> s
    | Some (FExpr (EIdent (name, _))) ->
      Diagnostics.error ctx.diags ~code:"E410" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': %s must be a quoted column name — write %s = \"%s\""
          fname key key name)
        ~hint:"a quoted string names a data-file column (outside the model); a \
               bare word names a model construct (gh#423)"
        ();
      (* Resolve to the bare name the author meant (not the generic default) so
         the E410 is the single clear error, without a misleading "column
         'value' not found" cascade from the file load. *)
      name
    | Some (FExpr _) ->
      Diagnostics.error ctx.diags ~code:"E410" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': %s must be a quoted column name — write %s = \"...\""
          fname key key)
        ~hint:"a quoted string names a data-file column (outside the model)"
        ();
      default
  in
  (* A model-name arg (`table`, `time_dim`): requires a bare identifier naming a
     model construct (E412 if quoted). *)
  let get_model_name key default =
    match List.assoc_opt key fargs with
    | None                            -> default
    | Some (FExpr (EIdent (s, _)))    -> s
    | Some (FStr s)                   ->
      Diagnostics.error ctx.diags ~code:"E412" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': `%s` names a model construct — remove the quotes: `%s = %s`"
          fname key key s)
        ~hint:"a bare word names something inside the model (a table / dimension); \
               quotes are for external files (gh#423)"
        ();
      default
    | Some (FExpr _) ->
      Diagnostics.error ctx.diags ~code:"E412" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': `%s` must be a bare model name — write `%s = <name>`"
          fname key key)
        ~hint:"it names a `tables {}` entry or a dimension"
        ();
      default
  in
  (* `method` is a bare closed enum: linear | constant | spline. A quoted
     string and any value outside the set are refused (E411): the sim's
     `InterpMethod` accepts only these three, so an unvalidated value would
     be wrong at the sim boundary. *)
  let get_method () =
    match List.assoc_opt "method" fargs with
    | None -> "linear"
    | Some (FExpr (EIdent (("linear" | "constant" | "spline") as v, _))) -> v
    | Some (FExpr (EIdent (v, _))) ->
      Diagnostics.error ctx.diags ~code:"E411" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': unknown interpolation method '%s' — expected linear, constant, or spline"
          fname v)
        ~hint:"method is a bare enum: `method = linear`"
        ();
      "linear"
    | Some (FStr _) ->
      Diagnostics.error ctx.diags ~code:"E411" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': method is now a bare enum — write method = linear" fname)
        ~hint:"remove the quotes; one of: linear, constant, spline"
        ();
      "linear"
    | Some (FExpr _) ->
      Diagnostics.error ctx.diags ~code:"E411" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "forcing '%s': method must be a bare enum — write method = linear" fname)
        ~hint:"one of: linear, constant, spline"
        ();
      "linear"
  in
  (* A table-backed interpolated forcing draws its per-stratum series
     from a `tables {}` matrix. `table = temp_data` names the source; `time_dim =
     week` names which dimension is the time axis; the forcing's own index binds
     the stratum. Every table dimension must be either indexed by the forcing or
     the `time_dim`, else a named error. Returns (time, value-cell) knots sorted
     by time — a dimension's level order is arbitrary, and the Rust knot-builder
     requires a strictly-increasing axis (and rejects duplicate times). *)
  let table_backed_knots tbl =
    let err ?hint msg =
      Diagnostics.error ctx.diags ~code:"E229" ~loc:Diagnostics.no_loc ~message:msg ?hint () in
    let time_dim = get_model_name "time_dim" "" in
    let tdims_opt = table_dims ctx tbl in
    let tdims    = Option.value ~default:[] tdims_opt in
    let stratum  = List.filter_map (function IBind (v, d) -> Some (v, d) | _ -> None) findices in
    (* No such table and a table with no axes to slice are reported
       separately: the second is a valid declaration elsewhere
       (`tables { pop = read("pop.tsv") }`) and gets its own message. *)
    if tdims_opt = None then
      (err ~hint:(Printf.sprintf "declare it as `tables { %s[dim, time] : positive = read(...) }`" tbl)
         (Printf.sprintf "forcing '%s': `table = %s` is not a table" fname tbl); [])
    else if is_list_table ctx tbl then
      (Diagnostics.error ctx.diags ~code:"E385" ~loc:Diagnostics.no_loc
         ~message:(Printf.sprintf
           "forcing '%s': `table = %s` is a list table (`[]`), which cannot back an `interpolated` forcing"
           fname tbl)
         ~hint:"list tables are handed to schedules (`at ...`); use a scalar table indexed by `time_dim`, or `data = ...`" ();
       [])
    else if tdims = [] then
      (err ~hint:(Printf.sprintf
         "give it a time axis, e.g. `tables { %s[week] : positive = read(...) }`" tbl)
         (Printf.sprintf
            "forcing '%s': table '%s' has no dimensions, so there is nothing \
             to slice by `time_dim`" fname tbl); [])
    else if time_dim = "" then
      (err ~hint:"name the table dimension that is the time axis, e.g. `time_dim = week`"
         (Printf.sprintf "forcing '%s': a table-backed forcing needs `time_dim = <dimension>`" fname);
       [])
    else if List.length stratum <> List.length findices then
      (err (Printf.sprintf
         "forcing '%s': a table-backed forcing must be indexed by plain dimensions \
          (`[p in patch]`), not consecutive pairs or compartments" fname); [])
    else begin
      let stratum_dims = List.map snd stratum in
      (* Dimension accounting: { stratum dims } ∪ { time_dim } == { table dims }. *)
      if not (List.mem time_dim tdims) then
        err (Printf.sprintf
          "forcing '%s': time_dim = '%s' is not a dimension of table '%s' [%s]"
          fname time_dim tbl (String.concat " \xc3\x97 " tdims));
      List.iter (fun d ->
        if d <> time_dim && not (List.mem d stratum_dims) then
          err ~hint:(Printf.sprintf
            "index it (e.g. add `%s in %s` to the forcing) or aggregate '%s' out of the table"
            (String.lowercase_ascii d) d d)
            (Printf.sprintf
              "forcing '%s': table '%s' has dimension '%s' that is neither indexed by \
               the forcing nor the time axis" fname tbl d)) tdims;
      List.iter (fun d ->
        if not (List.mem d tdims) then
          err (Printf.sprintf
            "forcing '%s': indexed by dimension '%s', but table '%s' has no such dimension"
            fname d tbl)) stratum_dims;
      (* A dimension may index the table more than once (a contact matrix
         `age × age × week`). Each such axis needs its own binder: one binder
         over `age` cannot stand for two `age` axes. *)
      let count x l = List.length (List.filter (( = ) x) l) in
      let axis_dims = List.filter (fun d -> d <> time_dim) tdims in
      List.iter (fun d ->
        let n_axes = count d axis_dims and n_binders = count d stratum_dims in
        if n_axes > 0 && n_axes <> n_binders then
          err ~hint:(Printf.sprintf
            "bind each '%s' axis separately, in the table's axis order, e.g. `[a in %s, b in %s]`"
            d d d)
            (Printf.sprintf
              "forcing '%s': table '%s' has %d '%s' axes but the forcing binds '%s' %d time(s)"
              fname tbl n_axes d d n_binders)) (List.sort_uniq compare stratum_dims);
      let cells = match Hashtbl.find_opt ctx.table_index tbl with
        | Some (arr, _) -> arr | None -> [||] in
      if Array.length cells = 0 then
        (err (Printf.sprintf
           "forcing '%s': table '%s' has no compile-time values to slice \
            (an external `--table` cannot be sliced)" fname tbl); [])
      else begin
        let sizes = List.map (fun d -> List.length (dim_levels_or_empty ctx d)) tdims in
        (* Table axes are matched to the forcing's binders by position: the
           k-th non-time axis over dimension d takes the k-th binder over d.
           Keying by dimension name alone would give every axis over d the
           first binder's level, reading only the diagonal of an `age × age`
           table. [fixed] is aligned to [tdims]; [None] marks the time axis. *)
        let level_of (v, d) =
          let lvl = match List.assoc_opt v env with Some l -> l | None -> v in
          int_of_float (dim_value_index ctx ~loc:Diagnostics.no_loc d lvl)
        in
        let rec take_first d = function
          | [] -> None
          | (v, dd) :: rest when dd = d -> Some (level_of (v, dd), rest)
          | b :: rest ->
            Option.map (fun (i, rest') -> (i, b :: rest')) (take_first d rest)
        in
        let rec assign tds binders = match tds with
          | [] -> []
          | d :: rest when d = time_dim -> None :: assign rest binders
          | d :: rest ->
            (match take_first d binders with
             | Some (i, binders') -> Some i :: assign rest binders'
             | None -> Some 0 :: assign rest binders)   (* already reported as E229 *)
        in
        let fixed = assign tdims stratum in
        (* One knot per level of [time_dim]. An undeclared time_dim yields no
           levels, so the forcing gets zero knots and is refused only by the
           Rust knot-builder at load (`compiled_model.rs`), not by the
           compiler here. *)
        let pairs = List.mapi (fun j lvl ->
          let positions = List.map (function None -> j | Some i -> i) fixed in
          let off = row_major_offset positions sizes in
          let cell = if off >= 0 && off < Array.length cells then cells.(off) else Ir.Const 0.0 in
          let t = match float_of_string_opt lvl with
            | Some f -> f
            | None ->
              err ~hint:"the time axis must be a dimension whose levels are numbers"
                (Printf.sprintf
                  "forcing '%s': time_dim '%s' level '%s' is not numeric, so it cannot \
                   be a knot time" fname time_dim lvl);
              0.0
          in
          (t, cell)
        ) (dim_levels_or_empty ctx time_dim) in
        List.stable_sort (fun (a, _) (b, _) -> Float.compare a b) pairs
      end
    end
  in
  (* Unknown forcing kwargs are refused (E409): otherwise a typo such as
     `value_column = C` would be dropped and the selector would fall back to
     its default. Each kind's accepted keys are
     [Time_census.Forcing_schema.keys]; `lag` applies to every kind. An
     unknown kind is left to the E408 default arm. *)
  (match Option.map (List.map fst) (Time_census.Forcing_schema.keys fkind_v) with
   | None -> ()
   | Some keys ->
     let known = "lag" :: keys in
     List.iter (fun (k, _) ->
       if not (List.mem k known) then
         Diagnostics.error ctx.diags ~code:"E409" ~loc:Diagnostics.no_loc
           ~message:(Printf.sprintf
             "forcing '%s': `%s` forcing has no argument '%s'" fname fkind k)
           ~hint:(Printf.sprintf "accepted arguments: %s, lag"
                    (String.concat ", " keys))
           ()) fargs);
  (* Compile-time provenance for the file-backed `interpolated` form. Set by
     the one branch below that opens a file; stays [None] for every other
     forcing kind. It is threaded out through a ref rather than a second
     return value because the branch that knows the path is four levels inside
     a match whose only job is to produce a [time_func_kind]. *)
  let data_source = ref None in
  let kind = match fkind_v with
    | FSinusoidal ->
      Ir.Sinusoidal {
        amplitude = get_kw "amplitude";
        period    = get_kw "period";
        phase     = get_kw "phase";
        baseline  = get_kw "baseline";
      }
    | FPiecewise ->
      Ir.Piecewise {
        breakpoints = get_breakpoints_list ();
        values      = get_kw_list "values";
      }
    | FInterpolated ->
      let method_ = get_method () in
      (* File-backed form: data = "path" key_col = "X" time_col = "Y" value_col = "Z".
         All four are file selectors and require a quoted string. *)
      (match List.assoc_opt "data" fargs with
       | Some (FStr path) ->
         let time_col  = get_file_col "time_col"  "time"  in
         let value_col = get_file_col "value_col" "value" in
         (* The stratum filter. For an indexed forcing the level comes from its
            single index binding (env = [(binder_var, level)]); it is
            independent of both the binder name (`p`) and the data column name
            (`key_col`). A non-indexed forcing (env = []) reads every row. A
            forcing indexed by more than one dimension cannot be filtered by a
            single key column. *)
         let (key_col, key_val) = match env with
           | []                -> ("", "")
           | [ (_var, level) ] -> (get_file_col "key_col" "key", level)
           | _ ->
             Diagnostics.error ctx.diags ~code:"E226" ~loc:Diagnostics.no_loc
               ~message:(Printf.sprintf
                 "file-backed forcing '%s' is indexed by %d dimensions, but a \
                  data file can only be filtered by a single key column"
                 fname (List.length env))
               ~hint:"index the forcing by one dimension, or pre-join the data \
                      to a single key column"
               ();
             (get_file_col "key_col" "key", "")
         in
         let (times, values) =
           load_interpolated_for_level ctx path ~key_col ~key_val ~time_col ~value_col
         in
         (* Record which file these knots came from and what was in it. The
            values are inlined below, so the runtime never opens the file
            again; without this record the compiled model, and every fit
            built on it, would not identify the data it was built from. [path] is the
            as-written string (portable, comparable), the hash is over the
            file's raw bytes. Recorded only when the file was actually
            opened: a missing file already fired E200 and is not provenance. *)
         let resolved = resolve_data_path ctx path in
         (if Sys.file_exists resolved then
            match file_sha256 ctx ~resolved with
            | Some sha256 -> data_source := Some { Ir.path; Ir.sha256 }
            | None        -> ());
         (* An interpolated forcing with no knots silently interpolates to 0
            everywhere. For an indexed forcing that almost always means
            the key filter matched nothing — fail here, naming the stratum, so
            the user is not left with the runtime's opaque "no knots" error. *)
         (if times = [] then
            if env = [] then
              Diagnostics.error ctx.diags ~code:"E227" ~loc:Diagnostics.no_loc
                ~message:(Printf.sprintf
                  "file-backed forcing '%s': '%s' contains no data rows" fname path)
                ~hint:"the file must have at least one (time, value) row"
                ()
            else
              Diagnostics.error ctx.diags ~code:"E227" ~loc:Diagnostics.no_loc
                ~message:(Printf.sprintf
                  "file-backed forcing '%s': no rows in '%s' where column '%s' = '%s'"
                  fname path key_col key_val)
                ~hint:"check that key_col names the column holding the stratum \
                       id and that the file has rows for every level"
                ());
         Ir.Interpolated {
           source = Ir.Knots {
             times  = List.map (fun f -> Ir.Const f) times;
             values = List.map (fun f -> Ir.Const f) values;
           };
           method_;
         }
       | Some (FExpr (EFuncCall ("external", args))) ->
         (* `data = external("NAME")`: the knots are read when the model is
            run, from the file bound to NAME (`--table NAME=FILE` or the fit
            config's `[data.tables]`), exactly as `data = "path"` reads them
            here. The same `external("NAME")` form declares a runtime table,
            so one binding mechanism serves both. The columns are recorded
            here; whether the file has them is checked when it is bound. *)
         let time_col  = get_file_col "time_col"  "time"  in
         let value_col = get_file_col "value_col" "value" in
         let key = match env with
           | []                -> None
           | [ (_var, level) ] -> Some { Ir.column = get_file_col "key_col" "key"; Ir.level }
           | _ ->
             Diagnostics.error ctx.diags ~code:"E226" ~loc:Diagnostics.no_loc
               ~message:(Printf.sprintf
                 "external forcing '%s' is indexed by %d dimensions, but a \
                  data file can only be filtered by a single key column"
                 fname (List.length env))
               ~hint:"index the forcing by one dimension, or pre-join the data \
                      to a single key column"
               ();
             None
         in
         (match extract_path_arg ctx "external" args with
          | None ->
            Ir.Interpolated { source = Ir.Knots { times = []; values = [] }; method_ }
          | Some name ->
            (* [value_scale] is set with the other kinds' unit scaling below. *)
            Ir.Interpolated {
              source = Ir.External_series
                  { name; time_col; value_col; key; value_scale = 1.0 };
              method_;
            })
       | Some (FExpr (EIdent (name, _))) ->
         (* `data` names an external file; a bare word needs quotes. *)
         Diagnostics.error ctx.diags ~code:"E410" ~loc:Diagnostics.no_loc
           ~message:(Printf.sprintf
             "forcing '%s': data must be a quoted file path — write data = \"%s\"" fname name)
           ~hint:"a quoted string names the data file (outside the model)"
           ();
         Ir.Interpolated { source = Ir.Knots { times = []; values = [] }; method_ }
       | Some (FExpr _) ->
         Diagnostics.error ctx.diags ~code:"E410" ~loc:Diagnostics.no_loc
           ~message:(Printf.sprintf
             "forcing '%s': data must be a quoted file path or external(\"NAME\") — \
              write data = \"...\" or data = external(\"NAME\")" fname)
           ~hint:"a quoted string names the data file (outside the model); \
                  external(\"NAME\") names a file supplied when the model is run"
           ();
         Ir.Interpolated { source = Ir.Knots { times = []; values = [] }; method_ }
       | None ->
         match List.assoc_opt "table" fargs with
         | Some (FExpr (EIdent (tbl, _))) ->
           let knots = table_backed_knots tbl in
           Ir.Interpolated {
             source = Ir.Knots {
               times  = List.map (fun (t, _) -> Ir.Const t) knots;
               values = List.map (fun (_, c) -> c) knots;
             };
             method_;
           }
         | Some (FStr _) ->
           (* `table` names a `tables {}` entry; quotes are for files. *)
           Diagnostics.error ctx.diags ~code:"E412" ~loc:Diagnostics.no_loc
             ~message:(Printf.sprintf
               "forcing '%s': `table` names a model construct — remove the quotes: `table = <name>`" fname)
             ~hint:"a bare word names a `tables {}` entry; quotes are for external files (gh#423)"
             ();
           Ir.Interpolated { source = Ir.Knots { times = []; values = [] }; method_ }
         | _ ->
           Ir.Interpolated {
             source = Ir.Knots {
               times  = get_kw_list "times";
               values = get_kw_list "values";
             };
             method_;
           })
    | FPeriodic ->
      let period_expr = get_kw "period" in
      let values =
        match Option.bind (List.assoc_opt "on" fargs) (expr_of_farg "on") with
        | Some on_expr ->
          (* Range-based periodic: on = [7:100, 115:199, ...]
             step = bin width (required with on).
             Generates a binary values array: 1.0 for bins in ranges, 0.0 otherwise. *)
          let step_expr = match Option.bind (List.assoc_opt "step" fargs) (expr_of_farg "step") with
            | Some e ->
              Lower.length_expr ctx env ~context:forcing_context
                (Time_census.Forcing_schema.length ~loc:fspan e)
            | None ->
              Diagnostics.error ctx.diags ~code:"E404" ~loc:Diagnostics.no_loc
                ~message:(Printf.sprintf "periodic time function '%s' with 'on' requires 'step' (bin width)" fname)
                ~hint:"Add 'step = <number>' to specify the bin width for range-based periodic forcing."
                ();
              Ir.Const 1.0
          in
          let unwrap_const = function
            | Ir.Const f | Ir.UnitLiteral { value = f; _ } -> Some f
            | Ir.UncheckedDim { inner = Ir.Const f; _ } -> Some f
            | _ -> None
          in
          let period_f = match unwrap_const period_expr with Some f -> f | None ->
            Diagnostics.error ctx.diags ~code:"E405" ~loc:Diagnostics.no_loc
              ~message:(Printf.sprintf "periodic time function '%s': 'period' must be a constant when using 'on'" fname)
              ~hint:"Use a numeric literal for 'period', e.g. period = 365"
              ();
            1.0 in
          let step_f = match unwrap_const step_expr with Some f -> f | None ->
            Diagnostics.error ctx.diags ~code:"E405" ~loc:Diagnostics.no_loc
              ~message:(Printf.sprintf "periodic time function '%s': 'step' must be a constant when using 'on'" fname)
              ~hint:"Use a numeric literal for 'step', e.g. step = 1"
              ();
            1.0 in
          let n_bins = (period_f /. step_f +. 0.5) |> int_of_float in
          let arr = Array.make n_bins 0.0 in
          (* The runtime divides the period into n_bins equal bins
             (period / n_bins wide), not bins of width step. When period /
             step is not a whole number the two differ, and the bin edges
             fall off the step grid: 365.25 days in 1-day steps is 365 bins
             of 1.000685 days, so bin 182 starts 0.125 days after day 182.
             Not an error; said so the drift is visible. *)
          if n_bins > 0
             && Float.abs (period_f /. step_f -. float_of_int n_bins) > 1e-9 then begin
            let tu = unit_lit_to_string ctx.time_unit in
            let width = period_f /. float_of_int n_bins in
            let mid = n_bins / 2 in
            Diagnostics.info ctx.diags ~code:"I401" ~loc:Diagnostics.no_loc
              ~message:(Printf.sprintf
                "periodic time function '%s': period %g %s is not a whole \
                 number of steps of %g %s, so its %d bins are each %.7g %s \
                 wide, not %g"
                fname period_f tu step_f tu n_bins width tu step_f)
              ~detail:(Printf.sprintf
                "bin i covers i x %.7g to (i + 1) x %.7g %s, so bin edges \
                 fall partway through a step and drift from the step grid: \
                 bin %d starts at %.6g, not %g. Each period restarts at a \
                 multiple of %g %s, so the drift also shifts the bins \
                 against the step grid from one period to the next."
                width width tu mid (float_of_int mid *. width)
                (float_of_int mid *. step_f) period_f tu)
              ~hint:"to keep bin edges on whole steps, make the period a \
                     whole number of steps (e.g. period = 365 'days with \
                     step = 1 'days)"
              ()
          end;
          (* Extract ranges from the on = [...] expression *)
          let ranges = match on_expr with
            | EList items -> items
            | _ ->
              Diagnostics.error ctx.diags ~code:"E406" ~loc:Diagnostics.no_loc
                ~message:(Printf.sprintf "periodic time function '%s': 'on' must be a list of ranges" fname)
                ~hint:"Use on = [lo:hi, lo:hi, ...] to specify active ranges."
                ();
              []
          in
          (* Under an origin, a bare-number entry in `on=[...]` is an error
             (E323): calendar-aligned ranges are meant to be written with
             date(...) entries or unit-annotated offsets, and a bare number
             under origin = date(...) is almost never what the modeller
             means. *)
          let anchored = ctx.origin <> None in
          let bare_numeric_on_endpoint (e : expr) : bool =
            match e with
            | EConst _ -> true
            | EUnOp (Neg, EConst _) -> true
            | _ -> false
          in
          List.iter (fun range ->
            match range with
            | ERange (lo_e, hi_e) ->
              if anchored && (bare_numeric_on_endpoint lo_e || bare_numeric_on_endpoint hi_e) then
                Diagnostics.error ctx.diags ~code:"E323" ~loc:Diagnostics.no_loc
                  ~message:(Printf.sprintf
                    "periodic forcing '%s': bare-numeric entries in `on=[...]` \
                     are not allowed under `origin = date(...)`"
                    fname)
                  ~hint:Time_typing.hint_bare_numeric_on_periodic
                  ();
              let lo = Lower.on_endpoint ctx ~context:forcing_context ~fname ~bound:"lower"
                  (Time_census.Forcing_schema.phase ~loc:fspan lo_e) in
              let hi = Lower.on_endpoint ctx ~context:forcing_context ~fname ~bound:"upper"
                  (Time_census.Forcing_schema.phase ~loc:fspan hi_e) in
              (* `lo` and `hi` are model time, in whole
                 units and inclusive, so `lo:hi` covers [lo, hi + 1). Bin i
                 covers [i * step, (i + 1) * step), so the range is bins
                 lo / step to (hi + 1) / step - 1, and it must start and end
                 on bin edges. With 1-unit steps an endpoint is its bin. *)
              let on_bin_edge t =
                let b = t /. step_f in
                Float.abs (b -. Float.round b) < 1e-9 in
              let bin_at t = int_of_float (Float.round (t /. step_f)) in
              (* The last whole time unit covered by the bins, in model time:
                 the end of the last bin (364 for a 365-day period with 1-day
                 steps, 363 for a 364-day period with 7-day steps). *)
              let last =
                int_of_float (Float.round (float_of_int n_bins *. step_f)) - 1 in
              (* A reversed range would run the fill loop below zero
                 times and leave the forcing 0 in every bin. *)
              if lo > hi then
                Diagnostics.error ctx.diags ~code:"E406" ~loc:Diagnostics.no_loc
                  ~message:(Printf.sprintf
                    "periodic time function '%s': `on` range %d:%d is reversed \
                     (its lower bound is above its upper bound), so it would \
                     switch on no bins"
                    fname lo hi)
                  ~hint:(Printf.sprintf
                    "write the range low to high, e.g. %d:%d; a window that \
                     spans the end of the period is two ranges, %d:%d and 0:%d"
                    hi lo lo last hi)
                  ()
              (* A range past the end of the period is refused, not read
                 modulo the period. The fill loop below clamps at the last
                 bin, so a range wholly past it would switch on no bins and
                 one partly past it would be silently cut at the period
                 end. *)
              else if hi > last then begin
                let effect =
                  if lo > last then "so it would switch on no bins"
                  else Printf.sprintf "so it would be cut to %d:%d" lo last in
                let wrapped = hi - (last + 1) in
                let hint =
                  if lo <= last && wrapped < lo then
                    Printf.sprintf
                      "the period runs 0:%d; a window that spans the end of \
                       the period is two ranges, %d:%d and 0:%d"
                      last lo last wrapped
                  else begin
                    (* The example is one bin at each end when bins are wider
                       than a unit, so it is itself aligned. *)
                    let (a, b) =
                      if step_f > 1.0 then
                        (last + 1 - int_of_float step_f, int_of_float step_f - 1)
                      else (max 0 (last - 7), 7) in
                    Printf.sprintf
                      "the period runs 0:%d; check the period and the unit of \
                       the range. A window that spans the end of the period is \
                       two ranges, e.g. %d:%d, 0:%d"
                      last a last b
                  end in
                Diagnostics.error ctx.diags ~code:"E406" ~loc:Diagnostics.no_loc
                  ~message:(Printf.sprintf
                    "periodic time function '%s': `on` range %d:%d runs past \
                     the end of the period, which covers 0:%d, %s"
                    fname lo hi last effect)
                  ~hint ()
              end
              (* A range that does not start on a bin edge
                 or does not end on the last unit of a bin would switch on
                 part of a bin, which a binned forcing cannot represent. *)
              else if not (on_bin_edge (float_of_int lo)
                           && on_bin_edge (float_of_int (hi + 1))) then begin
                let tu = unit_lit_to_string ctx.time_unit in
                let g = Printf.sprintf "%g" in
                let edges f = String.concat ", " (List.map (fun k -> g (f k)) [0.; 1.; 2.]) in
                let covering_lo = Float.floor (float_of_int lo /. step_f) *. step_f in
                let covering_hi =
                  Float.ceil (float_of_int (hi + 1) /. step_f) *. step_f -. 1.0 in
                Diagnostics.error ctx.diags ~code:"E406" ~loc:Diagnostics.no_loc
                  ~message:(Printf.sprintf
                    "periodic time function '%s': `on` range %d:%d does not \
                     line up with the forcing's bins, so it would switch on \
                     part of a bin"
                    fname lo hi)
                  ~hint:(Printf.sprintf
                    "bins are %s %s wide, so ranges start at %s, … and end at \
                     %s, …; the bins that hold this range are %s:%s"
                    (g step_f) tu
                    (edges (fun k -> k *. step_f))
                    (edges (fun k -> (k +. 1.0) *. step_f -. 1.0))
                    (g covering_lo) (g covering_hi))
                  ()
              end
              else
                for i = max 0 (bin_at (float_of_int lo))
                    to min (n_bins - 1) (bin_at (float_of_int (hi + 1)) - 1) do
                  arr.(i) <- 1.0
                done
            | _ ->
              Diagnostics.error ctx.diags ~code:"E406" ~loc:Diagnostics.no_loc
                ~message:(Printf.sprintf "periodic time function '%s': 'on' elements must be ranges (lo:hi)" fname)
                ~hint:"Each element of the 'on' list must be a range, e.g. on = [7:100, 115:199]"
                ()
          ) ranges;
          Array.to_list arr |> List.map (fun f -> Ir.Const f)
        | None ->
          (* Traditional form: explicit values array *)
          get_kw_list "values"
      in
      Ir.Periodic { period = period_expr; values }
    | FFourier ->
      (* harmonics = [(a_1, b_1), (a_2, b_2), ...]: a list of pairs, each of
         which reaches here as a two-element EList. *)
      let period_expr = get_kw "period" in
      let harm_arg = match List.assoc_opt "harmonics" fargs with
        | Some fv -> (match expr_of_farg "harmonics" fv with Some e -> e | None -> EList [])
        | None ->
          Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
            ~message:(Printf.sprintf "fourier forcing '%s' requires 'harmonics'" fname)
            ~hint:"Add 'harmonics = [(a1, b1), (a2, b2), ...]'"
            ();
          EList []
      in
      let pair_of = function
        | EList [a; b] -> (resolve_expr ctx env a, resolve_expr ctx env b)
        | _ ->
          Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
            ~message:(Printf.sprintf "fourier '%s': each harmonic must be a 2-element list [a, b]" fname)
            ~hint:"Use harmonics = [(a1, b1), (a2, b2), ...]"
            ();
          (Ir.Const 0.0, Ir.Const 0.0)
      in
      let harmonics = match harm_arg with
        | EList items -> List.map pair_of items
        | _ ->
          Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
            ~message:(Printf.sprintf "fourier '%s': 'harmonics' must be a list of pairs" fname)
            ~hint:"Use harmonics = [(a1, b1), (a2, b2), ...]"
            ();
          []
      in
      Ir.Fourier { period = period_expr; harmonics }
    | FPeriodicSpline ->
      (* Uniform knots: the model gives the n_basis count and an optional
         degree (default 3); the evaluator derives knot positions from
         period / n_basis. *)
      let period_expr = get_kw "period" in
      let n_basis = match List.assoc_opt "n_basis" fargs with
        | None ->
          Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
            ~message:(Printf.sprintf "periodic_spline '%s' missing 'n_basis'" fname)
            ~hint:"Add 'n_basis = <int>' (number of basis functions, e.g. 6)"
            ();
          1
        | Some fv -> (match expr_of_farg "n_basis" fv with
            | Some e -> spline_int_const fkind e "n_basis" 1 | None -> 1)
      in
      let degree = spline_degree () in
      (match List.assoc_opt "coefs" fargs with
       | Some (FExpr (EFuncCall ("smooth", _))) ->
         Diagnostics.error ctx.diags ~code:"E413" ~loc:Diagnostics.no_loc
           ~message:(Printf.sprintf
             "periodic_spline '%s': `smooth(...)` is accepted only as the coefs of a bspline" fname)
           ~hint:"A periodic spline's wrap-around penalty is a different matrix; give explicit coefs."
           ()
       | _ -> ());
      let coefs = match List.assoc_opt "coefs" fargs with
        | Some (FExpr (EFuncCall ("smooth", _))) -> List.init n_basis (fun _ -> Ir.Const 0.0)
        | _ -> get_kw_list "coefs"
      in
      if n_basis <= degree then
        Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf
            "periodic_spline '%s': n_basis (%d) must be greater than degree (%d)"
            fname n_basis degree)
          ~hint:"Increase n_basis or lower degree."
          ();
      if List.length coefs <> n_basis then
        Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf
            "periodic_spline '%s': coefs has length %d but n_basis = %d"
            fname (List.length coefs) n_basis)
          ~hint:"Provide exactly n_basis coefficient values."
          ();
      Ir.PeriodicSpline { period = period_expr; n_basis; degree; coefs;
                          link = spline_link () }
    | FBspline ->
      (* A clamped B-spline over a window, held at its end values outside
         it. Two knot forms, exactly one
         of which is given: `window = [a, b]` with `n_basis` (n_basis − degree
         equal intervals), or explicit `breakpoints` (n_basis implied). Window
         ends and breakpoints read observation anchors like `piecewise`
         breakpoints. *)
      let degree = spline_degree () in
      let shape_error msg hint =
        Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf "bspline '%s': %s" fname msg) ~hint ()
      in
      let knots = match List.mem_assoc "window" fargs, List.mem_assoc "breakpoints" fargs with
        | true, true ->
          shape_error "give either `window` (with `n_basis`) or `breakpoints`, not both"
            "Keep `window = [a, b]` and `n_basis` for equal intervals, or `breakpoints = [...]` for your own.";
          Ir.Knots_explicit []
        | false, false ->
          shape_error "missing its knots"
            "Add `window = [a, b]` and `n_basis = <int>`, or `breakpoints = [a, ..., b]`.";
          Ir.Knots_explicit []
        | true, false ->
          let ends = get_anchor_list "window" ~what:"a `window` end"
              ~example:"`window = [0 'days, last_obs - 2 'weeks]`" in
          let n_basis = match List.assoc_opt "n_basis" fargs with
            | None ->
              shape_error "`window` needs `n_basis`"
                "Add `n_basis = <int>`, the number of basis functions (coefficients).";
              degree + 1
            | Some fv -> (match expr_of_farg "n_basis" fv with
                | Some e -> spline_int_const fkind e "n_basis" (degree + 1) | None -> degree + 1)
          in
          if n_basis <= degree then
            shape_error (Printf.sprintf "n_basis (%d) must be greater than degree (%d)" n_basis degree)
              "Increase n_basis or lower degree.";
          (match ends with
           | [ lower; upper ] ->
             Ir.Knots_uniform { lower; upper; n_intervals = max 1 (n_basis - degree) }
           | _ ->
             shape_error (Printf.sprintf "`window` has %d entries; it is [start, end]" (List.length ends))
               "Write `window = [a, b]`.";
             Ir.Knots_explicit [])
        | false, true ->
          if List.mem_assoc "n_basis" fargs then
            shape_error "`n_basis` is implied by `breakpoints` (their count − 1 + degree); remove it"
              "Remove `n_basis`, or use `window = [a, b]` with `n_basis` for equal intervals.";
          let bps = get_breakpoints_list () in
          if List.length bps < 2 then
            shape_error (Printf.sprintf "`breakpoints` has %d entries; it needs at least 2 (the window ends)"
                           (List.length bps))
              "List the window start, any interior knots, and the window end.";
          Ir.Knots_explicit bps
      in
      let n_basis = match knots with
        | Ir.Knots_uniform { n_intervals; _ } -> n_intervals + degree
        | Ir.Knots_explicit bps -> max 0 (List.length bps - 1) + degree
      in
      (* A knot-form error above already reported; a count against no knots
         would only repeat it. *)
      let knots_ok = match knots with Ir.Knots_explicit [] -> false | _ -> true in
      let coefs = match List.assoc_opt "coefs" fargs with
        | Some (FExpr (EFuncCall ("smooth", kws))) ->
          spline_smooth ~knots_ok ~n_basis ~degree kws
        | _ ->
          let coefs = get_kw_list "coefs" in
          if knots_ok && List.length coefs <> n_basis then
            shape_error (Printf.sprintf
                "coefs has length %d but the knots give %d basis functions (intervals + degree)"
                (List.length coefs) n_basis)
              "Provide one coefficient per basis function.";
          Ir.Coefs_explicit coefs
      in
      Ir.BSpline { knots; degree; coefs; link = spline_link () }
    | FUnknown k ->
      Diagnostics.error ctx.diags ~code:"E408" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf "unknown time function kind '%s' in '%s'" k fname)
        ~detail:"Supported kinds: sinusoidal, piecewise, interpolated, periodic, fourier, periodic_spline, bspline."
        ~hint:(Printf.sprintf "Change the kind to one of: sinusoidal, piecewise, interpolated, periodic, fourier, periodic_spline, bspline.")
        ();
      Ir.Piecewise { breakpoints = []; values = [] }
  in
  (* The forcing's unit literal sets both the scale applied to its stored
     values and its declared dimension. The scale is 1.0 for `'count` /
     `'ratio` (counts and dimensionless multipliers pass through) and not 1
     for rate units (e.g. `'per_year` with `time_unit = 'days` gives
     1/365.2425). The dimension checker takes the forcing's dimension from
     `time_function.dim`, not from its values. *)
  let scale = unit_to_model_time ctx 1.0 funit in
  let scale_expr e =
    if scale = 1.0 then e
    else Ir.BinOp { op = Mul; left = e; right = Ir.Const scale }
  in
  (* A spline's unit scale s goes through its coefficients. Identity link:
     each coefficient times s (as every value-carrying kind). Log link:
     each coefficient plus ln s, so by the partition of unity
     the value is s·exp(g) exactly. The shift ln s is a plain number: a
     literal that is a whole term of the sum, so the coefficient beside it is
     what the position constrains, and it must be dimensionless (E301). *)
  let spline_scale link e = match link with
    | Ir.Link_identity -> scale_expr e
    | Ir.Link_log ->
      Ir.BinOp { op = Add; left = e; right = Ir.Const (Float.log scale) }
  in
  let kind = if scale = 1.0 then kind else
    match kind with
    | Ir.Sinusoidal s ->
      Ir.Sinusoidal { s with
        Ir.amplitude = scale_expr s.amplitude;
        Ir.baseline  = scale_expr s.baseline }
    | Ir.Piecewise p ->
      Ir.Piecewise { p with Ir.values = List.map scale_expr p.values }
    | Ir.Interpolated ({ source = Ir.Knots k; _ } as i) ->
      Ir.Interpolated { i with source = Ir.Knots { k with values = List.map scale_expr k.values } }
    | Ir.Interpolated ({ source = Ir.External_series e; _ } as i) ->
      Ir.Interpolated { i with source = Ir.External_series { e with value_scale = scale } }
    | Ir.Periodic p ->
      Ir.Periodic { p with Ir.values = List.map scale_expr p.values }
    | Ir.Fourier _ ->
      (* Fourier harmonics are dimensionless modulators; the scale is not
         applied to them. *)
      kind
    | Ir.PeriodicSpline ps ->
      (* The scale applies to the coefficient values (n_basis/
         degree are integers, period is dimensional and unchanged). *)
      Ir.PeriodicSpline { ps with Ir.coefs = List.map (spline_scale ps.link) ps.coefs }
    | Ir.BSpline ({ coefs = Ir.Coefs_explicit cs; _ } as b) ->
      Ir.BSpline { b with Ir.coefs = Ir.Coefs_explicit (List.map (spline_scale b.link) cs) }
    (* smooth: w = level 1 + slope (xi - t_m) + (scale/kappa) M z, and the
       basis sums to one, so under the log link + ln s goes to the level alone,
       and under identity s multiplies level, slope and scale (z is a pure
       number). *)
    | Ir.BSpline ({ coefs = Ir.Coefs_smooth sm; _ } as b) ->
      let coefs = match b.link with
        | Ir.Link_log -> Ir.Coefs_smooth { sm with level = spline_scale Ir.Link_log sm.level }
        | Ir.Link_identity ->
          Ir.Coefs_smooth { sm with level = scale_expr sm.level; slope = scale_expr sm.slope;
                                    scale = scale_expr sm.scale }
      in
      Ir.BSpline { b with Ir.coefs }
  in
  let dim = unit_lit_to_dim funit in
  (* Optional `lag = <duration>`: a shift of evaluation time applied to
     every forcing kind (the runtime evaluates the forcing at `t − lag`).
     It is lowered as a length ([Lower.length_expr]), so a unit-annotated
     literal (`10 'days`) is rescaled into the model's `time_unit` and a bare
     parameter reference (`lag = tau`) stays a `Param`. Absent means no
     shift. The dimension checker checks that `lag` is a time. *)
  let lag = match Option.bind (List.assoc_opt "lag" fargs) (expr_of_farg "lag") with
    | None   -> None
    | Some e ->
      Some (Lower.length_expr ctx env ~context:forcing_context
              (Time_census.Forcing_schema.length ~loc:fspan e))
  in
  (* Return the load-time rescale factor [scale] alongside the expanded
     forcing: lint L403 needs it to tell a rescaled forcing from a same-unit
     one, and cannot recover it from [Ir.time_function], which keeps only
     [dim]. *)
  ({ Ir.name = fname; Ir.kind; Ir.dim; Ir.lag;
     Ir.data_source = !data_source }, scale)

(** The IR ODE equations of the model's `ode { X = expr }` blocks.

    An `ode` entry names a bare compartment, without indices, so each
    `ode_decl` becomes one `Ir.ode_equation`. A `real` compartment left
    without an equation is refused after expansion by `Validate.validate`
    (E509). *)
let expand_ode_equations ctx : Ir.ode_equation list =
  List.filter_map (fun (od : ode_decl) ->
    if Hashtbl.mem ctx.derived_tbl od.ocomp then begin
      Diagnostics.error ctx.diags ~code:"E426"
        ~loc:(diag_loc_of_ast_ctx ctx od.odspan)
        ~message:(Printf.sprintf
          "`ode {}` cannot declare an equation for derived compartment '%s'" od.ocomp)
        ~hint:(Printf.sprintf
          "'%s' is defined algebraically by `: derived = ...` and is not integrated as an ODE state"
          od.ocomp)
        ();
      None
    end else
      let deriv = normalize_expr (resolve_expr ctx [] od.oderiv) in
      Some { Ir.compartment = od.ocomp; Ir.derivative = deriv }
  ) ctx.ode_decls

(* Returns the expanded forcings and, alongside, an assoc list mapping each
   expanded forcing name to its load-time rescale factor (from
   [expand_time_function_one]). The scale map is consumed by [lint_l403]. *)
let expand_time_functions ctx : Ir.time_function list * (string * float) list =
  let pairs =
    List.concat_map (fun (fd : func_decl) ->
      if fd.findices = [] then
        [expand_time_function_one ctx fd.fname [] fd.findices ~fspan:fd.fspan fd.fkind fd.funit fd.fargs]
      else begin
        (* `func_decl` carries no loc, so an undeclared forcing-index axis
           reports unlocated. The message still names the axis. *)
        let combos = cartesian_product fd.findices ctx in
        List.map (fun env ->
          let parts = name_parts_from_bindings fd.findices env in
          let fname = fd.fname ^ "_" ^ String.concat "_" parts in
          expand_time_function_one ctx fname env fd.findices ~fspan:fd.fspan fd.fkind fd.funit fd.fargs
        ) combos
      end
    ) ctx.func_decls
  in
  (List.map fst pairs,
   List.map (fun ((tf : Ir.time_function), s) -> (tf.Ir.name, s)) pairs)

(* ── Forcing lags: never negative ────────────────────────────────────────── *)

(* Why the compiler cannot establish that a lag is zero or more. *)
type lag_doubt =
  | Doubt_param of string
      (* A parameter, by IR name, whose declared range admits a negative
         value: a `real` without a lower bound, or a lower bound below 0. *)
  | Doubt_instant of string
      (* A parameter declared `instant`: a point in time, not a length. *)
  | Doubt_negative_operand of float
      (* A negative constant combined with a term that reads a parameter. *)
  | Doubt_form of string
      (* Any other expression; the string says what it does. *)

(* The sign of a forcing's resolved `lag`, as far as the compiler can
   establish it. *)
type lag_sign =
  | Lag_value of float
      (* Closed arithmetic over constants, with its value in model time
         units. *)
  | Lag_nonneg
      (* It reads a parameter, and is zero or more for every value in the
         declared ranges of the parameters it reads. *)
  | Lag_unsigned of lag_doubt

(* The lowest value a parameter's declared range admits: the lower bound of
   its `in [lo, hi]`, else the lower end its kind carries (spec §4.4). [None]
   when the range has no lower end (`real`, `instant`). *)
let param_range_lower (p : Ir.parameter) : float option =
  match Ir.param_bounds p, p.Ir.param_kind with
  | Some (lo, _), _ -> Some lo
  | None, Some (Ir.Rate | Ir.Probability | Ir.Count | Ir.Positive | Ir.Duration) ->
    Some 0.0
  | None, (Some (Ir.Real | Ir.Instant) | None) -> None

(* The sign of [e], a lag. A lag is known to be non-negative when it is a
   finite constant at least 0, a parameter whose declared range starts at 0
   or above, or one of these forms over terms known to be non-negative: a
   sum, product, quotient or `min` of them, a power whose base is one of them,
   a conditional both of whose branches are, a `max` with at least one such
   argument, `sqrt`, `floor`, `ceil` or `tanh` of one; or `abs` or `exp` of
   any term. A `mod` and a table cell chosen when the model runs are not
   analysed. [constants] are the model's typed constants; a shared binding
   is read through [ctx.hoisted_rev]. *)
let lag_sign ctx ~(parameters : Ir.parameter list)
    ~(constants : Ir.constant list) (e : Ir.expr) : lag_sign =
  let nonneg = function
    | Lag_nonneg -> true
    | Lag_value v -> Float.is_finite v && v >= 0.0
    | Lag_unsigned _ -> false
  in
  (* The reason a combination of [args] is not known to be non-negative. *)
  let doubt_of args =
    match List.find_opt (function Lag_unsigned _ -> true | _ -> false) args with
    | Some (Lag_unsigned d) -> d
    | _ ->
      (match List.find_opt (function Lag_value v -> v < 0.0 | _ -> false) args with
       | Some (Lag_value v) -> Doubt_negative_operand v
       | _ ->
         if List.exists (function Lag_value v -> not (Float.is_finite v) | _ -> false) args
         then Doubt_form "has a term that is not a finite number"
         else Doubt_form "combines its terms in a way whose sign is not analysed")
  in
  let rec go (e : Ir.expr) : lag_sign =
    match e with
    | Ir.Const v | Ir.UnitLiteral { value = v; _ } -> Lag_value v
    | Ir.ConstRef c ->
      (match List.find_opt (fun (k : Ir.constant) -> k.Ir.c_name = c) constants with
       | Some k -> Lag_value k.Ir.c_value
       | None -> Lag_unsigned (Doubt_form (Printf.sprintf "reads '%s'" c)))
    | Ir.BindingRef b ->
      (match List.assoc_opt b ctx.hoisted_rev with
       | Some body -> go body
       | None -> Lag_unsigned (Doubt_form (Printf.sprintf "reads '%s'" b)))
    | Ir.Param name ->
      (match List.find_opt (fun (p : Ir.parameter) -> p.Ir.name = name) parameters with
       | Some { Ir.param_kind = Some Ir.Instant; _ } -> Lag_unsigned (Doubt_instant name)
       | Some p ->
         (match param_range_lower p with
          | Some lo when lo >= 0.0 -> Lag_nonneg
          | Some _ | None -> Lag_unsigned (Doubt_param name))
       | None -> Lag_unsigned (Doubt_param name))
    | Ir.UnOp { op; arg } ->
      let a = go arg in
      (match op, a with
       | _, Lag_value v ->
         Lag_value (match op with
           | Ir.Neg -> Float.neg v | Ir.Exp -> exp v | Ir.Log -> log v
           | Ir.Sqrt -> sqrt v | Ir.Abs -> Float.abs v
           | Ir.Floor -> floor v | Ir.Ceil -> ceil v
           | Ir.Sin -> sin v | Ir.Cos -> cos v | Ir.Tanh -> tanh v)
       | (Ir.Abs | Ir.Exp), _ -> Lag_nonneg
       | (Ir.Sqrt | Ir.Floor | Ir.Ceil | Ir.Tanh), Lag_nonneg -> Lag_nonneg
       | Ir.Neg, Lag_nonneg -> Lag_unsigned (Doubt_form "negates a term")
       | Ir.Log, Lag_nonneg -> Lag_unsigned (Doubt_form "takes a logarithm")
       | (Ir.Sin | Ir.Cos), Lag_nonneg ->
         Lag_unsigned (Doubt_form "takes a sine or cosine")
       | _, Lag_unsigned d -> Lag_unsigned d)
    | Ir.BinOp { op; left; right } ->
      let l = go left and r = go right in
      (match op, l, r with
       | (Ir.Add | Ir.Sub | Ir.Mul | Ir.Div | Ir.Pow | Ir.Min | Ir.Max),
         Lag_value a, Lag_value b ->
         Lag_value (match op with
           | Ir.Add -> a +. b | Ir.Sub -> a -. b | Ir.Mul -> a *. b
           | Ir.Div -> a /. b | Ir.Pow -> Float.pow a b
           | Ir.Min -> Float.min a b | _ -> Float.max a b)
       | (Ir.Add | Ir.Mul | Ir.Div | Ir.Min), _, _ when nonneg l && nonneg r -> Lag_nonneg
       | Ir.Pow, _, _ when nonneg l -> Lag_nonneg
       | Ir.Max, _, _ when nonneg l || nonneg r -> Lag_nonneg
       | Ir.Sub, _, _ when nonneg l && nonneg r ->
         Lag_unsigned (Doubt_form "subtracts one term from another")
       | Ir.Mod, _, _ -> Lag_unsigned (Doubt_form "takes a `mod`")
       | _ -> Lag_unsigned (doubt_of [l; r]))
    | Ir.Reduce terms ->
      let signs = List.map go terms in
      if List.for_all (function Lag_value _ -> true | _ -> false) signs then
        Lag_value (List.fold_left (fun acc s ->
          match s with Lag_value v -> acc +. v | _ -> acc) 0.0 signs)
      else if List.for_all nonneg signs then Lag_nonneg
      else Lag_unsigned (doubt_of signs)
    | Ir.Time -> Lag_unsigned (Doubt_form "reads the model time `t`")
    | Ir.Dt -> Lag_unsigned (Doubt_form "reads the step length `dt`")
    | Ir.Pop _ | Ir.PopSum _ ->
      Lag_unsigned (Doubt_form "reads the state of a compartment")
    | Ir.TimeFunc _ -> Lag_unsigned (Doubt_form "reads a forcing")
    | Ir.TableLookup _ ->
      Lag_unsigned (Doubt_form "reads a table cell chosen when the model runs")
    | Ir.Cond { then_; else_; _ } ->
      let a = go then_ and b = go else_ in
      if nonneg a && nonneg b then Lag_nonneg
      else Lag_unsigned (doubt_of [a; b])
    | Ir.UncheckedDim { inner; _ } -> go inner
    | Ir.PerEvalRef _ | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _ | Ir.ObsAnchor _
    | Ir.ForcingBasis _ ->
      Lag_unsigned (Doubt_form "has a form whose sign is not analysed")
  in
  go e

(* The forcing declaration an expanded forcing comes from: the one of that
   name, or the indexed family whose members are named `<family>_<levels>`. *)
let forcing_decl_of_ir_name ctx (name : string) : func_decl option =
  match List.find_opt (fun (fd : func_decl) -> fd.fname = name) ctx.func_decls with
  | Some fd -> Some fd
  | None ->
    List.find_opt (fun (fd : func_decl) ->
      fd.findices <> [] && String.starts_with ~prefix:(fd.fname ^ "_") name)
      ctx.func_decls

(* The parameter declaration an IR parameter name comes from, with the name
   the model writes: the scalar of that name, or the indexed family one of
   whose cells it is. *)
let param_decl_of_ir_name ctx (name : string) : (string * param_type * bounds option) option =
  List.find_map (function
    | PScalar { pname; pkind; pbounds; _ } when pname = name -> Some (pname, pkind, pbounds)
    | PIndexed { pname; pdims; pkind; pbounds; _ }
      when List.mem name (expand_indexed_decl_names ctx pname pdims) ->
      Some (pname, pkind, pbounds)
    | _ -> None) ctx.param_decls

(* How a lag parameter's kind is written in a corrected declaration: a
   `duration` as itself, a kind whose dimension is inferred with `dim T`. *)
let lag_kind_text (k : param_type) : string =
  match k with
  | PPositive | PReal -> Param_annot.kind_name k ^ " dim T"
  | _ -> Param_annot.kind_name k

(* A forcing's `lag` sets the time the forcing is read at, t − lag, so a
   negative lag reads the forcing's value after t. In a fit that trains each
   data point on forcing values from after it, and in a forecast it reads
   table rows after the forecast origin while filtering before it. A lag
   whose sign depends on a parameter is accepted only when the parameter's
   declared range makes it non-negative ([lag_sign]): a constant lag below
   0, or not a finite number, is E424, and any other lag not known to be at
   least 0 is E425. A value supplied at run time is checked against the
   declared bounds by the runtime, not here. Each diagnostic is reported once
   per declaration, so
   an indexed forcing family does not repeat it for every member. *)
let check_forcing_lags ctx ~(time_functions : Ir.time_function list)
    ~(parameters : Ir.parameter list) ~(constants : Ir.constant list) =
  let reported = Hashtbl.create 4 in
  List.iter (fun (tf : Ir.time_function) ->
    match tf.Ir.lag with
    | None -> ()
    | Some lag ->
      let decl = forcing_decl_of_ir_name ctx tf.Ir.name in
      let fname = match decl with Some fd -> fd.fname | None -> tf.Ir.name in
      let loc = forcing_loc ctx fname in
      let written = match decl with
        | Some fd ->
          (match List.assoc_opt "lag" fd.fargs with
           | Some (FExpr e) -> written_expr_to_string ~subst:[] e
           | _ -> "...")
        | None -> "..." in
      let once code message ~detail ~hint =
        if not (Hashtbl.mem reported (fname, code)) then begin
          Hashtbl.replace reported (fname, code) ();
          Diagnostics.error ctx.diags ~code ~loc ~message ~detail ~hint ()
        end
      in
      let reads_past =
        "a forcing with `lag = L` is read at t − L, its value L earlier; a \
         lag below 0 reads the forcing's value after t, so a fit is trained \
         on forcing values from after each data point and a forecast reads \
         them from after its origin"
      in
      match lag_sign ctx ~parameters ~constants lag with
      | Lag_value v when v < 0.0 || not (Float.is_finite v) ->
        let what =
          if Float.is_finite v then
            Printf.sprintf "is negative (%g %s)" v (Param_annot.unit_name ctx.time_unit)
          else Printf.sprintf "is not a finite number (%s)" (format_diag_float v)
        in
        once "E424"
          (Printf.sprintf
             "forcing '%s': `lag = %s` %s; a lag reads the forcing's past, so \
              it must be a finite duration of zero or more"
             fname written what)
          ~detail:reads_past
          ~hint:"to make the forcing lead the dynamics, shift its data \
                 instead: add the lead to the time column of its table (or, \
                 for a `sinusoidal` forcing, to its `phase`), and remove \
                 the `lag`"
      | Lag_value _ | Lag_nonneg -> ()
      | Lag_unsigned doubt ->
        let param_name ir_name = match param_decl_of_ir_name ctx ir_name with
          | Some (pname, kind, bounds) -> (pname, Some kind, bounds)
          | None -> (ir_name, None, None)
        in
        let message, hint = match doubt with
          | Doubt_param ir_name ->
            let (pname, kind, bounds) = param_name ir_name in
            let declared = match kind, bounds with
              | Some k, Some b ->
                let (lo, _) = bounds_exprs b in
                Printf.sprintf "declared `%s` with the lower bound %s, below 0"
                  (Param_annot.kind_name k) (written_expr_to_string ~subst:[] lo)
              | Some k, None ->
                Printf.sprintf "declared `%s` with no lower bound"
                  (Param_annot.kind_name k)
              | None, _ -> "whose declared range is not known to be non-negative"
            in
            let hint = match kind, bounds with
              | Some k, Some b ->
                let (_, hi) = bounds_exprs b in
                Printf.sprintf
                  "raise the lower bound of '%s' to 0 or more: `%s : %s in \
                   [0 'days, %s]`"
                  pname pname (lag_kind_text k) (written_expr_to_string ~subst:[] hi)
              | Some k, None ->
                Printf.sprintf
                  "declare '%s' `duration`, whose range is [0, ∞), or give it a \
                   lower bound of 0 or more: `%s : %s in [0 'days, 30 'days]`"
                  pname pname (lag_kind_text k)
              | None, _ ->
                Printf.sprintf "declare '%s' `duration`, whose range is [0, ∞)" pname
            in
            (Printf.sprintf
               "forcing '%s': `lag = %s` reads parameter '%s', %s, so the lag \
                can be negative"
               fname written pname declared,
             hint)
          | Doubt_instant ir_name ->
            let (pname, _, _) = param_name ir_name in
            (Printf.sprintf
               "forcing '%s': `lag = %s` reads parameter '%s', declared \
                `instant`; an instant is a point in time, and a lag is a \
                length of time"
               fname written pname,
             Printf.sprintf "declare '%s' as a length of time: `%s : duration`"
               pname pname)
          | Doubt_negative_operand v ->
            (Printf.sprintf
               "forcing '%s': the compiler cannot establish that `lag = %s` is \
                zero or more: it combines a parameter with the negative \
                constant %g"
               fname written v,
             "write the lag as a parameter declared `duration`, or bounded \
              below by 0, and derive any other quantity from it")
          | Doubt_form what ->
            (Printf.sprintf
               "forcing '%s': the compiler cannot establish that `lag = %s` is \
                zero or more: the expression %s"
               fname written what,
             "write the lag as a constant duration, or as a parameter \
              declared `duration` or bounded below by 0; a sum, product, \
              quotient, power, `min`, `max` or conditional of these is also \
              accepted")
        in
        once "E425" message ~detail:reads_past ~hint
  ) time_functions

(* The expanded cell a `set`/`add` target denotes. Both verbs resolve it the
   same way, and the result then goes through [check_action_target].

   The target is a compartment name, optionally indexed. Inside an effect family
   the name may be a `c in compartments` binder, which stands for the compartment
   bound in this instance's environment; any other name is the compartment
   itself. Index items resolve through the environment (a binder gives its
   level; a literal level stands for itself), and named items are placed in the
   compartment's declared dimension order by [resolve_index_order].

   An indexed target must index every dimension of its compartment (E265; spec
   §13.1, "Targets of `set` and `add`"). A `set` does not fan out over an
   omitted dimension the way a transition does: its right-hand side would then
   be ambiguous, since `c[a]` there could mean the cell being set or the
   stratum total. Returns the base
   compartment and the concrete cell name, or [None] after reporting that error,
   so the caller emits no action for the instance. *)
let resolve_action_target ctx ~name ~loc ~verb env comp idxs =
  let base = match List.assoc_opt comp env with
    | Some bound when Hashtbl.mem ctx.comp_tbl bound -> bound
    | _ -> comp
  in
  if Hashtbl.mem ctx.derived_tbl base then begin
    Diagnostics.error ctx.diags ~code:"E426" ~loc
      ~message:(Printf.sprintf
        "intervention '%s' cannot %s derived compartment '%s'" name verb base)
      ~hint:(Printf.sprintf
        "'%s' is defined algebraically and holds no independent state; mutate a simulated compartment instead"
        base)
      ();
    None
  end else
  if refuse_hyper_action_target ctx ~loc ~name ~what:verb base then None else
  match residence_of ctx base with
  | Some r when is_residence_ref r idxs ->
    (* A residence reference: the compartment with its population dimensions
       indexed and no stage. `add` enters stage 1, as every inflow does; `set`
       is refused (E366), because a total has no single meaning across the
       stages. *)
    let pop_dims = List.filter (fun d -> d <> r.res_stage_dim) (comp_dims ctx base) in
    let items = resolve_index_order ctx ~loc
        ~what:(Printf.sprintf "%s target '%s'" verb base) ~dims:pop_dims idxs in
    let cell = String.concat "_" (base :: List.map (index_item_to_str env) items) in
    let stage1 = List.hd r.res_stage_levels in
    if verb = "sets" then begin
      Diagnostics.error ctx.diags ~code:"E366" ~loc
        ~message:(Printf.sprintf
          "intervention '%s' sets '%s', which has an Erlang dwell (`via` on \
           '%s') and is held in %d stages: a total has no single meaning \
           across them"
          name cell r.res_via (List.length r.res_stage_levels))
        ~hint:(Printf.sprintf
          "set one stage (`%s = ...`), or move individuals with `add(...)`, \
           which enters stage 1, or `transfer(...)`, which draws from every \
           stage in proportion to its occupancy"
          (stage_reference_text base (List.map (index_item_to_str env) items) 1))
        ();
      None
    end else Some (base, cell ^ "_" ^ stage1)
  | _ ->
  match idxs with
  | [] -> Some (base, base)
  | _ ->
    let dims = comp_dims ctx base in
    let items = resolve_index_order ctx ~loc
        ~what:(Printf.sprintf "%s target '%s'" verb base) ~dims idxs in
    let n_items = List.length items and n_dims = List.length dims in
    if Hashtbl.mem ctx.comp_tbl base && n_items < n_dims then begin
      let indexed = List.filter_map index_item_dim items in
      let missing =
        if List.length indexed = n_items then
          List.filter (fun d -> not (List.mem d indexed)) dims
        else List.filteri (fun i _ -> i >= n_items) dims
      in
      Diagnostics.error ctx.diags ~code:"E265" ~loc
        ~message:(Printf.sprintf
          "intervention '%s' %s '%s' with %d of its %d dimensions indexed, \
           which leaves %s unindexed; a %s names one cell"
          name verb base n_items n_dims
          (String.concat ", " (List.map (fun d -> "'" ^ d ^ "'") missing))
          (if verb = "sets" then "set" else "add"))
        ~hint:(Printf.sprintf
          "index every dimension of '%s', in declared order (%s), binding each \
           missing one in the family as `x in <dimension>`"
          base (String.concat ", " dims))
        ();
      None
    end else
      Some (base, String.concat "_" (base :: List.map (index_item_to_str env) items))

(* Refuses (E265) a `set`/`add` target that is not exactly one expanded
   compartment cell (spec §13.1, "Targets of `set` and `add`"). Without the
   check the IR would carry an action whose target names no cell, or a family
   of them.

   A stratified family and an undeclared name get different messages, as in
   the `init` membership check (E277), so a family and a typo do not collapse
   into one vague message. *)
let check_action_target ctx ~name ~loc ~verb ~base ~concrete =
  if not (Hashtbl.mem ctx.expanded_comp_tbl concrete) then begin
    if Hashtbl.mem ctx.comp_tbl base then begin
      match expand_compartment_name ctx base with
      | [] ->
        (* No cells: a dimension the compartment is stratified by has no
           levels, typically because its data file could not be read, which
           is reported where the dimension is read. *)
        Diagnostics.error ctx.diags ~code:"E265" ~loc
          ~message:(Printf.sprintf
            "intervention '%s' %s '%s', a cell of compartment '%s', which has \
             no cells: a dimension it is stratified by has no levels"
            name verb concrete base)
          ~hint:"fix the dimension's levels first (a `read(...)` whose file \
                 is missing is reported on its own)"
          ()
      | first :: _ as cells ->
        Diagnostics.error ctx.diags ~code:"E265" ~loc
          ~message:(Printf.sprintf
            "intervention '%s' %s '%s', which is not a single expanded \
             compartment — '%s' is stratified"
            name verb concrete base)
          ~hint:(Printf.sprintf
            "name one expanded cell, e.g. %s   (cells: %s)"
            first (String.concat ", " cells))
          ()
    end else
      Diagnostics.error ctx.diags ~code:"E265" ~loc
        ~message:(Printf.sprintf
          "intervention '%s' %s '%s', which is not a declared compartment"
          name verb concrete)
        ~hint:"check the `compartments` block; action targets must be real \
               (expanded) compartment cells"
        ()
  end

(** One end, [from] or [to], of a [transfer(...)] action: the compartment
    it names, the dimensions that compartment is declared with, and the
    cells it denotes. [transfer(from = S, to = V)] with both stratified by
    [age] moves each age cell of [S] into the same age cell of [V].

    Two endpoints are paired cell by cell only when [ep_dims] are equal,
    and [ep_dims] comes from the declaration, never from the cell names:
    two dimensions with the same level names ([age = [low, high]] and
    [risk = [low, high]]) would otherwise pair [S_low] with [V_low] across
    unrelated strata. A reference with only some of its population indices
    never becomes an endpoint; it is refused (E287) when it is resolved.

    An endpoint that names one expanded cell, or indexes every dimension,
    denotes exactly one cell and carries no dimensions, so it pairs one to
    one with any other single cell: [from = I_pre_s3, to = Q[pre]]. The
    dimensions of a bare family are still the declared ones, even when the
    family happens to have one cell.

    A staged compartment is paired over its population dimensions only. Its
    stages are where an individual is in the dwell, not a stratum, so a
    residence reference ([E[pre]], or bare [E]) denotes one population cell
    held in several stage cells. *)
type endpoint = {
  ep_base  : string;
      (** The compartment as written, without indices. *)
  ep_dims  : string list;
      (** Its declared population dimensions when written bare; [[]] when
          written with indices or as the name of one expanded cell
          ([S_pre], [I_pre_s3]). *)
  ep_cells : string list list;
      (** One entry per population cell the reference denotes. An entry is
          the stage cells of a residence reference, in dwell order, and a
          single cell for anything else: an unstaged compartment, or a
          reference that names its stage. *)
}

(* The endpoint [e] denotes. [None] when [e] is not a compartment reference,
   or when resolving it failed; for the first, such as `from = S + R`, the
   caller reports E264. *)
let resolve_action_endpoint ctx env ~name:iv_name ~loc (e : expr) : endpoint option =
  let written = match e with
    | EIdent  (s, _)        -> Some (s, [], true)      (* `S`    — the whole family *)
    | EIndex  (s, items, _) -> Some (s, items, false)  (* `S[c]` — one named cell *)
    | _                     -> None
  in
  match written with
  | None -> None
  | Some (name, items, bare) ->
    let base = match List.assoc_opt name env with
      | Some bound when Hashtbl.mem ctx.comp_tbl bound -> bound
      | _ -> name
    in
    if refuse_hyper_action_target ctx ~loc ~name:iv_name
         ~what:"transfers from or into" base then None else
    (match residence_of ctx base with
     | Some r when bare ->
       (* Every population cell, each with its stages. The stage dimension is
          the last one, so the cells come stage-major within a population
          cell. *)
       let k = List.length r.res_stage_levels in
       let rec groups = function
         | [] -> []
         | cells ->
           let group = List.filteri (fun i _ -> i < k) cells in
           group :: groups (List.filteri (fun i _ -> i >= k) cells)
       in
       Some { ep_base = base;
              ep_dims = List.filter (fun d -> d <> r.res_stage_dim) (comp_dims ctx base);
              ep_cells = groups (expand_compartment_name ctx base) }
     | Some r when is_residence_ref r items ->
       let stage_cell level =
         match resolve_expr ctx env
                 (EIndex (name, items @ [ stage_index_item r items level ], dummy_loc)) with
         | Ir.Pop n -> Some n
         | _ -> None
       in
       let cells = List.map stage_cell r.res_stage_levels in
       if List.for_all Option.is_some cells then
         Some { ep_base = base; ep_dims = [];
                ep_cells = [ List.filter_map Fun.id cells ] }
       else None
     | _ ->
       (* The dimensions come from the declaration, and whether they apply
          depends on how the endpoint was written, not on how many cells it
          happens to have. `resolve_expr` returns [Ir.Pop] rather than
          [Ir.PopSum] for a family with exactly one cell, so keying on the
          constructor would give a one-level dimension `ep_dims = []` and let
          it pair with anything. *)
       let is_cell_name =
         Hashtbl.mem ctx.expanded_comp_tbl base
         && not (Hashtbl.mem ctx.comp_tbl base) in
       let dims_of b = if bare && not is_cell_name then comp_dims ctx b else [] in
       match resolve_expr ctx env e with
       | Ir.Pop n     -> Some { ep_base = base; ep_dims = dims_of base; ep_cells = [ [ n ] ] }
       | Ir.PopSum ns ->
         Some { ep_base = base; ep_dims = comp_dims ctx base;
                ep_cells = List.map (fun n -> [ n ]) ns }
       | _ -> None)

(** How much a [transfer(...)] action moves. A transfer with neither
    argument has no amount ([None]).

    [TFraction e] is [fraction = e], a share of each source cell, applied
    to every cell of a stratified transfer. [TCount e] is [count = e], an
    absolute number of individuals, which a transfer between two whole
    stratified compartments refuses (E238), since it could mean that count
    from every cell or that count split across them. *)
type transfer_amount = TFraction of expr | TCount of expr

(* The IR actions of one action of an expanded intervention instance. Both
   scheduled interventions and reactive policies lower their actions here, so
   the transfer-argument checks (E261/E262) and the target checks (E265) are
   the same for both. [name] is the expanded instance name (for diagnostics);
   [loc] its source location. *)
let resolve_intervention_action ctx env ~name ~family ~loc ~binders (action : action_decl) : Ir.action list =
  match action with
  | ATransfer kwargs ->
    let has_from     = List.mem_assoc "from"     kwargs in
    let has_to       = List.mem_assoc "to"       kwargs in
    let has_fraction = List.mem_assoc "fraction" kwargs in
    let has_count    = List.mem_assoc "count"    kwargs in
    let known = ["from"; "to"; "fraction"; "count"] in
    let unknown = List.filter_map (fun (k, _) ->
      if k = "" || List.mem k known then None else Some k) kwargs in
    let err code msg hint =
      Diagnostics.error ctx.diags ~code ~loc:Diagnostics.no_loc ~message:msg ~hint ()
    in
    if not has_from then
      err "E261" (Printf.sprintf
        "intervention '%s': transfer action missing `from =`" name)
        "example: transfer(from = S, to = V, fraction = 0.8)";
    if not has_to then
      err "E261" (Printf.sprintf
        "intervention '%s': transfer action missing `to =`" name)
        "example: transfer(from = S, to = V, fraction = 0.8)";
    if not (has_fraction || has_count) then
      err "E261" (Printf.sprintf
        "intervention '%s': transfer action needs either `fraction =` or \
         `count =`" name)
        "fraction = 0.0..1.0 (relative) OR count = N (absolute)";
    if has_fraction && has_count then
      err "E261" (Printf.sprintf
        "intervention '%s': transfer action has both `fraction` and `count` \
         — these are mutually exclusive" name)
        "pick one: fraction for a proportion, count for an absolute number";
    List.iter (fun k ->
      err "E262" (Printf.sprintf
        "intervention '%s': unknown transfer kwarg '%s'" name k)
        "valid kwargs: from, to, fraction, count"
    ) unknown;
    (* Parse the endpoints once. An absent kwarg is [None] — E261 above already
       named it, and lowering nothing is better than inventing a placeholder
       cell that the shape check would then misreport. [resolve_comp_name] is
       the fallback for a non-compartment expression, purely so `from = S + R`
       keeps its E264. *)
    let endpoint_of key =
      match List.assoc_opt key kwargs with
      | None   -> None
      | Some e ->
        let errors_before = count_errors ctx in
        (match resolve_action_endpoint ctx env ~name ~loc e with
         | Some ep -> Some ep
         | None ->
           (* An endpoint that failed to resolve has said why (E287 for a
              partial index); only one that resolved to something other than
              a compartment still needs E264. *)
           if count_errors ctx = errors_before then
             ignore (resolve_comp_name ctx env e);
           None)
    in
    let amount =
      match List.assoc_opt "fraction" kwargs, List.assoc_opt "count" kwargs with
      | Some fe, None -> Some (TFraction fe)
      | None, Some ce -> Some (TCount ce)
      | _             -> None   (* absent or both: E261 above *)
    in
    let derived_endpoint_name key =
      match List.assoc_opt key kwargs with
      | Some (EIdent (n, _)) when Hashtbl.mem ctx.derived_tbl n -> Some n
      | _ -> None
    in
    let derived_from = derived_endpoint_name "from" in
    let derived_to = derived_endpoint_name "to" in
    (match derived_from with
     | Some dname ->
       Diagnostics.error ctx.diags ~code:"E426" ~loc
         ~message:(Printf.sprintf
           "intervention '%s': transfer cannot use derived compartment '%s' as `from =`"
           name dname)
         ~hint:"derived compartments cannot be transfer sources in v1; transfer out of a simulated compartment instead"
         ();
       []
     | None ->
       (match derived_to with
        | Some dname ->
          (* Transfer into a scalar derived compartment: drain each source cell
             (or stage group) with `dst = None` after verifying affine
             stoichiometric consistency (`a_s = -1` for every source cell `s`). *)
          (match endpoint_of "from", amount with
           | Some s_ep, Some amt ->
             if binders <> [] && List.length s_ep.ep_cells > 1 then begin
               Diagnostics.error ctx.diags ~code:"E239" ~loc
                 ~message:(Printf.sprintf
                   "intervention family '%s[%s]' expands to one instance per stratum, \
                    but its transfer endpoint '%s' is bare and fans out over all %d \
                    cells — every instance would move the same individuals again"
                   family (String.concat ", " binders) s_ep.ep_base
                   (List.length s_ep.ep_cells))
                 ~hint:(Printf.sprintf
                   "index the source with the family's binder (e.g. `from = %s[%s], to = %s`), \
                    or drop the `[%s]` binder to fan out once"
                   s_ep.ep_base (List.hd binders) dname (String.concat ", " binders))
                 ();
               []
             end else
             (match amt with
              | TCount _ when List.length s_ep.ep_cells > 1 ->
                Diagnostics.error ctx.diags ~code:"E238" ~loc
                  ~message:(Printf.sprintf
                    "intervention '%s': `count` on a bare stratified transfer is \
                     ambiguous — '%s' is stratified by [%s], so this would move \
                     %d × count individuals in total, one count out of each cell"
                    name s_ep.ep_base (String.concat ", " s_ep.ep_dims)
                    (List.length s_ep.ep_cells))
                  ~hint:"use `fraction =` (scale-free, expands per stratum), or \
                         index the transfer so each instance names one cell"
                  ();
                []
              | TFraction _ | TCount _ ->
                let amount_ir = match amt with
                  | TFraction fe -> `Fraction (resolve_expr ctx env fe)
                  | TCount ce    -> `Count (resolve_expr ctx env ce)
                in
                List.filter_map (fun src_cells ->
                  List.iter (fun s ->
                    check_derived_stoich_consistency ctx ~loc
                      ~site_label:(Printf.sprintf "intervention '%s'" name)
                      ~derived_name:dname ~expected_delta:1 ~compiled_stoich:[(s, -1)]
                  ) src_cells;
                  match src_cells, amount_ir with
                  | [], _ -> None
                  | [ src ], `Fraction fraction ->
                    Some (Ir.FractionTransfer { Ir.src; Ir.dst = None; Ir.fraction; Ir.fraction_grad = [] })
                  | [ src ], `Count count ->
                    Some (Ir.AbsoluteTransfer { Ir.src; Ir.dst = None; Ir.count })
                  | stages, `Fraction fraction ->
                    Some (Ir.GroupedTransfer
                      { Ir.pairs = List.map (fun s -> (s, None)) stages;
                        Ir.amount = Ir.GroupedFraction { fraction; fraction_grad = [] } })
                  | stages, `Count count ->
                    Some (Ir.GroupedTransfer
                      { Ir.pairs = List.map (fun s -> (s, None)) stages;
                        Ir.amount = Ir.GroupedCount { count } })
                ) s_ep.ep_cells)
           | _ -> [])
        | None ->
    (match endpoint_of "from", endpoint_of "to", amount with
     | Some s_ep, Some d_ep, Some amt ->
       (* Pair only when both endpoints carry the same declared dimensions.
          Comparing expanded cell names instead would accept two different
          dimensions that share level names and transfer across them
          silently. *)
       if s_ep.ep_dims <> d_ep.ep_dims then begin
         let shape ep =
           match ep.ep_dims with
           | []   -> Printf.sprintf "'%s' (unstratified, or a single cell)" ep.ep_base
           | dims -> Printf.sprintf "'%s' stratified by [%s]"
                       ep.ep_base (String.concat ", " dims) in
         (* A staged compartment, written bare or as one of its stage cells,
            is a population held in several cells; naming one stage is the
            way to make it a single cell. *)
         let stage_hint =
           let residence_of_ep ep =
             match residence_of ctx ep.ep_base with
             | Some r -> Some r
             | None ->
               List.find_opt (fun (r : residence) ->
                 List.mem ep.ep_base (expand_compartment_name ctx r.res_compartment))
                 ctx.residences
           in
           match List.find_map residence_of_ep [ s_ep; d_ep ] with
           | None -> ""
           | Some r ->
             let items =
               List.filter_map (fun d ->
                 if d = r.res_stage_dim then None
                 else match dim_levels_or_empty ctx d with
                   | l :: _ -> Some l
                   | [] -> None)
                 (comp_dims ctx r.res_compartment) in
             Printf.sprintf "; to move one stage of '%s', name it as `%s`"
               r.res_compartment
               (stage_reference_text r.res_compartment items 1)
         in
         let hint =
           "give both endpoints the same dimensions, or index the transfer \
            explicitly (e.g. `vacc[a in age] : transfer(from = S[a], to = \
            V[a], …)`)" ^ stage_hint in
         Diagnostics.error ctx.diags ~code:"E237" ~loc
           ~message:(Printf.sprintf
             "intervention '%s': transfer endpoints have different stratum \
              shapes — `from` is %s but `to` is %s, so there is no \
              cell-to-cell pairing"
             name (shape s_ep) (shape d_ep))
           ~hint
           ();
         []
       end else if binders <> [] && List.length s_ep.ep_cells > 1 then begin
         (* A bare endpoint inside an indexed family fans out in every
            instance, so every cell would receive the transfer once per
            instance, N times the intended movement. Inside `vacc[a in age]`
            the modeller presumably means `S[a]` by a bare `S`; requiring it to
            be written keeps the meaning on the page. *)
         Diagnostics.error ctx.diags ~code:"E239" ~loc
           ~message:(Printf.sprintf
             "intervention family '%s[%s]' expands to one instance per stratum, \
              but its transfer endpoint '%s' is bare and fans out over all %d \
              cells — every instance would move the same individuals again"
             family (String.concat ", " binders) s_ep.ep_base
             (List.length s_ep.ep_cells))
           ~hint:(Printf.sprintf
             "index the endpoints with the family's binder (e.g. `from = %s[%s], \
              to = %s[%s]`), or drop the `[%s]` binder to fan out once"
             s_ep.ep_base (List.hd binders) d_ep.ep_base (List.hd binders)
             (String.concat ", " binders))
           ();
         []
       end else begin
         (* Equal declared dimensions ⇒ [expand_compartment_name] enumerated
            both in the same order, so zipping is a keyed join over the
            population cells. Each pair is then lowered by the residence
            mapping rules:

              one cell          → one cell            plain transfer
              one cell          → staged              plain transfer into stage 1
              staged            → one cell            grouped, every stage to it
              staged            → same compartment    grouped, stage to stage
              staged            → other staged        grouped, every stage to
                                                      its stage 1 (W107)

            A staged source is one population held in several cells, so its
            stages move under one grouped transfer: the amount is evaluated
            once and applied to their total. *)
         let pairs = List.combine s_ep.ep_cells d_ep.ep_cells in
         let same_compartment = s_ep.ep_base = d_ep.ep_base in
         let restarts =
           (not same_compartment)
           && List.exists (fun (src, dst) ->
                List.length src > 1 && List.length dst > 1) pairs in
         let stage_into_residence =
           same_compartment
           && List.exists (fun (src, dst) ->
                List.length src = 1 && List.length dst > 1) pairs in
         (* How one population pair moves: plain (source, destination), or the
            (source, destination) cell of every stage. *)
         let lower_pair (src, dst) =
           match src, dst with
           | [ s ], d :: _ -> `Plain (s, d)
           | stages, [ d ] -> `Grouped (List.map (fun s -> (s, d)) stages)
           | stages, dstages when same_compartment -> `Grouped (List.combine stages dstages)
           | stages, d :: _ -> `Grouped (List.map (fun s -> (s, d)) stages)
           | _, [] -> `Grouped []   (* no cells: an empty dimension, reported where it is read *)
         in
         if stage_into_residence then begin
           let src_cell = List.hd (fst (List.hd pairs)) in
           (* The destination as written, at its first stage. *)
           let dst_staged =
             let items = match List.assoc_opt "to" kwargs with
               | Some (EIndex (_, items, _)) -> items
               | _ -> [] in
             stage_reference_text d_ep.ep_base
               (List.map (index_item_to_str env) items) 1 in
           Diagnostics.error ctx.diags ~code:"E367" ~loc
             ~message:(Printf.sprintf
               "intervention '%s': `from` names one stage of the staged \
                compartment '%s' (%s) but `to` does not say which stage of \
                '%s' receives it"
               name s_ep.ep_base src_cell d_ep.ep_base)
             ~hint:(Printf.sprintf
               "name the destination stage as well (e.g. `to = %s`), or \
                write `from` without a stage to move every stage to the same \
                stage of the destination"
               dst_staged)
             ();
           []
         end else
         match amt with
         | TCount _ when List.length pairs > 1 ->
           (* A count is absolute. Fanning it out would move `count` people out
              of every stratum, multiplying the intended total by the number of
              cells; "split proportionally" is an equally plausible reading.
              The spec defines only the `fraction` expansion (§25.10), so the
              modeller is made to say which was meant. *)
           Diagnostics.error ctx.diags ~code:"E238" ~loc
             ~message:(Printf.sprintf
               "intervention '%s': `count` on a bare stratified transfer is \
                ambiguous — '%s' is stratified by [%s], so this would move \
                %d × count individuals in total, one count out of each cell"
               name s_ep.ep_base (String.concat ", " s_ep.ep_dims)
               (List.length pairs))
             ~hint:"use `fraction =` (scale-free, expands per stratum), or \
                    index the transfer so each instance names one cell \
                    (e.g. `vacc[a in age] : transfer(count = n, from = \
                    S[a], to = V[a], …)`)"
             ();
           []
         | TFraction _ | TCount _ ->
           if restarts then
             warn_dwell_restart ctx ~loc
               ~what:(Printf.sprintf "the transfer of '%s'" family)
               ~src:s_ep.ep_base ~dst:d_ep.ep_base ~dst_kind:Erlang_dest;
           (* A fraction is scale-free, so the same value applies to every
              population cell (spec §25.10). *)
           let amount = match amt with
             | TFraction fe -> `Fraction (resolve_expr ctx env fe)
             | TCount ce    -> `Count (resolve_expr ctx env ce)
           in
           List.map (fun pair ->
             match lower_pair pair, amount with
             | `Plain (src, dst), `Fraction fraction ->
               Ir.FractionTransfer { Ir.src; Ir.dst = Some dst; Ir.fraction; Ir.fraction_grad = [] }
             | `Plain (src, dst), `Count count ->
               Ir.AbsoluteTransfer { Ir.src; Ir.dst = Some dst; Ir.count }
             | `Grouped pairs, `Fraction fraction ->
               Ir.GroupedTransfer
                 { Ir.pairs = List.map (fun (s, d) -> (s, Some d)) pairs;
                   Ir.amount = Ir.GroupedFraction { fraction; fraction_grad = [] } }
             | `Grouped pairs, `Count count ->
               Ir.GroupedTransfer
                 { Ir.pairs = List.map (fun (s, d) -> (s, Some d)) pairs;
                   Ir.amount = Ir.GroupedCount { count } })
             pairs
       end
     | _ -> [])))
  | ASet (comp, idxs, expr) ->
    (match resolve_action_target ctx ~name ~loc ~verb:"sets" env comp idxs with
     | None -> []
     | Some (base, concrete) ->
       check_action_target ctx ~name ~loc ~verb:"sets" ~base ~concrete;
       [Ir.Set { Ir.compartment = concrete; Ir.value = resolve_expr ctx env expr;
               Ir.value_grad = [] }])
  | AAdd (comp, idxs, expr) ->
    (match resolve_action_target ctx ~name ~loc ~verb:"adds to" env comp idxs with
     | None -> []
     | Some (base, concrete) ->
       check_action_target ctx ~name ~loc ~verb:"adds to" ~base ~concrete;
       [Ir.AddAction { Ir.add_compartment = concrete; Ir.add_count = resolve_expr ctx env expr;
                     Ir.add_count_grad = [] }])

(** Refuses (E421) an indexed effect family (scheduled intervention, event, or
    reactive policy) whose instances do not differ from one another. Two instances
    with the same actions and the same fire source both fire, so the action is
    applied once per instance — `sia[r in round] : transfer(count = n, …)` whose
    body never mentions `r` moves 2n from a model that reads as n.

    Compared after expansion rather than by asking whether the binder appears in
    the body: a binder used only in the schedule (`at [t_round[r]]`) gives
    distinct fire times, and a `where` guard can leave a single instance, and
    both are legal; conversely a binder mentioned only in the guard
    (`where r != r1` over three rounds) still leaves duplicates. Equality is
    [compare] on the resolved IR, so a NaN-baked end compares equal to itself.

    Skipped when the family's expansion already reported an error: an action
    that failed to resolve lowers to no actions, which would make every instance
    look identical and add a second diagnostic for one mistake (E239's case). *)
let check_family_instances_distinct ctx ~noun ~family ~loc ~indices
    ~errors_before (instances : ((string * string) list * Ir.intervention) list) =
  match find_identical_members ctx ~indices ~errors_before
          ~key:(fun (iv : Ir.intervention) -> (iv.Ir.fire, iv.Ir.actions))
          instances with
  | None -> ()
  | Some (group, idle) ->
    begin
      let names = List.map (fun (iv : Ir.intervention) -> iv.Ir.name) group in
      let quoted = String.concat ", " (List.map (Printf.sprintf "'%s'") idle) in
      let head = family_head family indices in
      let v = match idle with v :: _ -> v | [] -> "_" in
      Diagnostics.error ctx.diags ~code:"E421" ~loc
        ~message:(Printf.sprintf
          "%s family '%s' expands to %d instances (%s) with the same actions \
           and the same schedule, so its action is applied %d times where it \
           reads as once"
          noun head (List.length group) (String.concat ", " names)
          (List.length group))
        ~hint:(Printf.sprintf
          "%s not distinguish the instances: use %s in the action (index a \
           compartment or parameter by it, e.g. `S[%s]`) or in the schedule \
           (e.g. `at [t_start[%s]]` with a per-level parameter), or drop %s \
           from the family's index list to apply the action once"
          (if List.length idle > 1 then "binders " ^ quoted ^ " do"
           else "binder " ^ quoted ^ " does")
          (if List.length idle > 1 then "them" else "it") v v
          (if List.length idle > 1 then "them" else "it"))
        ()
    end

let expand_scheduled_actions ctx decls ~(kind : Ir.intervention_kind) =
  let t_start = sim_t_start ctx in
  (* The name diagnostics give a schedule position: "intervention" or "event". *)
  let label = match kind with Ir.Scenario -> "intervention" | Ir.Event -> "event" in
  let at_bare =
    Some (bare_field ~code:"W325" ~field:(label ^ " at[..]")
            ~hint:Time_typing.hint_bare_numeric_at_schedule) in
  let recur_bare field =
    Some (bare_field ~code:"W325" ~field:(label ^ "." ^ field)
            ~hint:Time_typing.hint_bare_numeric_at_schedule) in
  let t_end = sim_t_end_baked ctx in
  List.concat_map (fun iv ->
    let iv_loc = diag_loc_of_ast_ctx ctx iv.ivloc in
    if iv.ivaction = [] then begin
      (* A scheduled intervention or event must carry at least one action. *)
      let noun = match kind with Ir.Scenario -> "intervention" | Ir.Event -> "event" in
      Diagnostics.error ctx.diags ~code:"E296" ~loc:iv_loc
        ~message:(Printf.sprintf "%s '%s' has no action" noun iv.ivname)
        ~hint:"add at least one action — a set (`S = S - 100`), an `add`, or a `transfer(...)`"
        ();
      []
    end else begin
    let base_name = if iv.ivindices = [] then None else Some iv.ivname in
    let errors_before = count_errors ctx in
    let combos =
      cartesian_product ~loc:(diag_loc_of_ast_ctx ctx iv.ivloc) iv.ivindices ctx in
    let instances = List.filter_map (fun env ->
      let pass_guard = match iv.ivguard with
        | None   -> true
        | Some g -> eval_guard ctx env g
      in
      if not pass_guard then None
      else
      let parts = name_parts_from_bindings iv.ivindices env in
      let iv_name =
        if parts = [] then iv.ivname
        else iv.ivname ^ "_" ^ String.concat "_" parts
      in
      let rec fold_const_table_lookups (e : Ir.expr) : Ir.expr * string list =
        match e with
        | Ir.TableLookup (tname, [Ir.Const fi]) ->
          (match Hashtbl.find_opt ctx.table_index tname with
           | Some (cells, _) ->
             let idx = int_of_float (Float.floor fi) in
             if idx >= 0 && idx < Array.length cells then (cells.(idx), [])
             else (e, [])
           | None ->
             (match Hashtbl.find_opt ctx.external_table_map tname with
              | Some (ext, _) -> (e, [ext.Ir.ext_name])
              | None -> (e, [])))
        | Ir.BinOp b ->
          let l, sl = fold_const_table_lookups b.left in
          let r, sr = fold_const_table_lookups b.right in
          (normalize_expr (Ir.BinOp { b with left = l; right = r }), sl @ sr)
        | Ir.UnOp u ->
          let a, sa = fold_const_table_lookups u.arg in
          (normalize_expr (Ir.UnOp { u with arg = a }), sa)
        | Ir.Cond c ->
          let p, sp = fold_const_table_lookups c.pred in
          let t, st = fold_const_table_lookups c.then_ in
          let f, sf = fold_const_table_lookups c.else_ in
          (Ir.Cond { pred = p; then_ = t; else_ = f }, sp @ st @ sf)
        | Ir.UncheckedDim u ->
          let i, si = fold_const_table_lookups u.inner in
          (Ir.UncheckedDim { u with inner = i }, si)
        | Ir.Reduce ts ->
          let pairs = List.map fold_const_table_lookups ts in
          (Ir.Reduce (List.map fst pairs), List.concat_map snd pairs)
        | other -> (other, [])
      in
      let dedup_preserve xs =
        let seen = Hashtbl.create 4 in
        List.filter (fun x ->
          if Hashtbl.mem seen x then false
          else (Hashtbl.replace seen x (); true)
        ) xs
      in
      (* Resolve a schedule list-table reference (`summer_start` or `campaigns[p]`)
         returning either `Some (entries, ext_sources)` if the expression targets
         a declared list table, or `None` if it is not a list-table reference. *)
      let try_resolve_list_table_ref ~loc (e : expr) : (Ir.schedule_entry list * string list) option =
        let resolve_for_table (td : table_decl) (items : index_item list) =
          if td.tkind <> PInstant then begin
            Diagnostics.error ctx.diags ~code:"E385" ~loc
              ~message:(Printf.sprintf
                "schedule of '%s' reads list table '%s' of kind '%s[]', but a schedule requires `instant[]`"
                iv.ivname td.tname (table_kind_label td.tkind))
              ~hint:(Printf.sprintf "declare '%s' as `instant[]`" td.tname) ();
            Some ([], [])
          end else if List.length items <> List.length td.taxes then begin
            Diagnostics.error ctx.diags ~code:"E202" ~loc
              ~message:(Printf.sprintf
                "list table '%s' expects %d %s but was given %d"
                td.tname (List.length td.taxes)
                (if List.length td.taxes = 1 then "index" else "indices")
                (List.length items))
              ~hint:(if td.taxes = [] then Printf.sprintf "write `at %s` without indices" td.tname
                     else Printf.sprintf "table axes: [%s]"
                            (String.concat ", " (List.map (fun a -> a.ta_label) td.taxes))) ();
            Some ([], [])
          end else begin
            let cell =
              if td.taxes = [] then 0
              else begin
                let axis_labels = List.map (fun a -> a.ta_label) td.taxes in
                let tdims = List.map (fun a -> a.ta_dim) td.taxes in
                let items = resolve_index_order ctx ~loc
                              ~what:(Printf.sprintf "table '%s'" td.tname)
                              ~dims:axis_labels items in
                let per_dim = List.mapi (fun i item ->
                  let dim = List.nth tdims i in
                  let val_name = index_item_to_str env item in
                  (int_of_float (dim_value_index ctx ~loc dim val_name),
                   List.length (dim_levels_or_empty ctx dim))
                ) items in
                let n = List.length per_dim in
                List.fold_left (fun (acc, pos) (idx, _) ->
                  let stride = List.fold_left (fun s j ->
                    s * snd (List.nth per_dim j)
                  ) 1 (List.init (n - pos - 1) (fun k -> pos + 1 + k)) in
                  (acc + idx * stride, pos + 1)
                ) (0, 0) per_dim |> fst
              end
            in
            match Hashtbl.find_opt ctx.external_table_map td.tname with
            | Some (ext, _) ->
              Some ([Ir.SchedList { table = td.tname; cell }], [ext.Ir.ext_name])
            | None ->
              (match Hashtbl.find_opt ctx.list_table_index td.tname with
               | Some (offs, vals, _) ->
                 if cell >= 0 && cell + 1 < Array.length offs then
                   let lo = offs.(cell) and hi = offs.(cell + 1) in
                   let entries = List.init (hi - lo) (fun k -> Ir.SchedTime vals.(lo + k)) in
                   Some (entries, [])
                 else Some ([], [])
               | None -> Some ([], []))
          end
        in
        match e with
        | EIdent (name, _) ->
          let base = match List.assoc_opt name env with Some n -> n | None -> name in
          (match find_table_decl ctx base with
           | Some td when td.tcell = TCellList -> resolve_for_table td []
           | _ -> None)
        | EIndex (name, items, _) ->
          let base = match List.assoc_opt name env with Some n -> n | None -> name in
          (match find_table_decl ctx base with
           | Some td when td.tcell = TCellList -> resolve_for_table td items
           | _ -> None)
        | _ -> None
      in
      let finalize_schedule_entries (entries : Ir.schedule_entry list) (ext_sources : string list) =
        let sources = dedup_preserve ext_sources in
        let has_unbound =
          sources <> []
          || List.exists (function Ir.SchedList _ -> true | Ir.SchedTime _ -> false) entries
        in
        if has_unbound then
          (Ir.AtUnbound entries, sources)
        else
          let exprs = List.filter_map (function Ir.SchedTime e -> Some e | Ir.SchedList _ -> None) entries in
          let folded = List.map closed_time_value exprs in
          if List.for_all Option.is_some folded then
            (Ir.AtTimes (List.filter_map Fun.id folded), [])
          else
            (Ir.AtTimesExpr exprs, [])
      in
      let schedule, schedule_sources = match iv.ivschedule with
        | SAtList p ->
          let e = Time_pos.expr p in
          let p_loc = diag_loc_of_ast_ctx ctx (Time_pos.loc p) in
          (match try_resolve_list_table_ref ~loc:p_loc e with
           | Some (entries, srcs) -> finalize_schedule_entries entries srcs
           | None ->
             (match e with
              | EFuncCall ("date_range", _) ->
                let resolved =
                  Lower.instant_list_expr ctx env ~context:(label ^ " at-time") ?bare:at_bare [p] in
                let entries = List.map (fun ex -> Ir.SchedTime ex) resolved in
                finalize_schedule_entries entries []
              | _ ->
                Diagnostics.error ctx.diags ~code:"E385" ~loc:p_loc
                  ~message:(Printf.sprintf
                    "schedule of '%s': `at` without brackets requires an `instant[]` list table or `date_range(...)`"
                    iv.ivname)
                  ~hint:"write `at [t1, t2]` for individual times, `at summer_start` for a list table, \
                         or `at date_range(...)`" ();
                (Ir.AtTimes [], [])))
        | SAtTimes ps ->
          let entries_rev = ref [] in
          let sources_rev = ref [] in
          List.iter (fun p ->
            let e = Time_pos.expr p in
            let p_loc = diag_loc_of_ast_ctx ctx (Time_pos.loc p) in
            match try_resolve_list_table_ref ~loc:p_loc e with
            | Some (es, srcs) ->
              entries_rev := List.rev_append es !entries_rev;
              sources_rev := List.rev_append srcs !sources_rev
            | None ->
              let resolved =
                Lower.instant_list_expr ctx env ~context:(label ^ " at-time") ?bare:at_bare [p] in
              List.iter (fun r ->
                let r', srcs = fold_const_table_lookups r in
                entries_rev := Ir.SchedTime r' :: !entries_rev;
                sources_rev := List.rev_append srcs !sources_rev
              ) resolved
          ) ps;
          finalize_schedule_entries (List.rev !entries_rev) (List.rev !sources_rev)
        | SRecurring { every; from = from_opt; until = until_opt } ->
          let period =
            Lower.cadence ctx ~what:"a schedule's `every`" ~context:(label ^ ".every")
              ~field:"every" every in
          (* A recurring `from` and `to` are instants. *)
          let recur_instant ~what ~field p =
            Lower.instant_const ctx ~what ~context:(label ^ "." ^ field)
              ?bare:(recur_bare field) p
          in
          let start  = match from_opt with
            | Some p -> recur_instant ~what:"a schedule's `from`" ~field:"from" p
            | None   -> t_start
          in
          (* A recurring schedule with no explicit `to` takes the model horizon
             as its end, which an anchored horizon cannot supply at compile
             time. Refused here (E336), and the E241 (`from <= to`) check below
             is skipped in that case: with the baked end at NaN, `start >
             end_` is false and E241 would not fire at all; were it a number,
             E241 would fire and blame the intervention's `from`, sending the
             author to fix a field that is not the problem. *)
          let anchored_default_end = until_opt = None && sim_to_is_anchored ctx in
          if anchored_default_end then
            Diagnostics.error ctx.diags
              ~code:"E336" ~loc:iv_loc
              ~message:(Printf.sprintf
                "intervention '%s' recurs with no `to`, so its window ends at the \
                 model horizon — but the horizon is anchored to observed data \
                 (`simulate { to = last_obs … }`) and is not known at compile time"
                iv.ivname)
              ~hint:"Give the schedule its own end, e.g. `every = 30 'days  to = \
                     180 'days`, or state the model horizon as a literal."
              ();
          let end_   = match until_opt with
            | Some p -> recur_instant ~what:"a schedule's `to`" ~field:"until" p
            | None   -> t_end
          in
          if period <= 0.0 then
            Diagnostics.error ctx.diags
              ~code:"E240" ~loc:iv_loc
              ~message:(Printf.sprintf "intervention '%s': 'every' must be positive (got %g)" iv.ivname period)
              ~hint:"Use a positive interval, e.g. every = 30 'days"
              ();
          if start > end_ && not anchored_default_end then
            Diagnostics.error ctx.diags
              ~code:"E241" ~loc:iv_loc
              ~message:(Printf.sprintf "intervention '%s': 'from' (%g) must be <= 'to' (%g)" iv.ivname start end_)
              ~hint:"Either reorder the values or check unit conversions (e.g. years → days)."
              ();
          (* Cap expanded schedule length to catch accidental year-at-minute schedules. *)
          let max_fires = 1_000_000 in
          if period > 0.0 && start <= end_ then begin
            let n_fires = int_of_float (((end_ -. start) /. period) +. 1.0) in
            if n_fires > max_fires then
              Diagnostics.error ctx.diags
                ~code:"E242" ~loc:iv_loc
                ~message:(Printf.sprintf "intervention '%s' schedule expands to %d firings (cap %d)"
                            iv.ivname n_fires max_fires)
                ~hint:"Check units: e.g. every = 1 'days with until = 100 'years is 36_525 entries."
                ()
          end;
          (Ir.Recurring { Ir.start; Ir.period; Ir.end_; Ir.at_day = None }, [])
        | SEveryAtDay { every; at_day = day } ->
          (* This schedule form has no `to` key in its grammar and its end is
             always the model horizon, so E336's advice ("give the schedule its
             own end") cannot be followed; it gets its own message (E337). *)
          if sim_to_is_anchored ctx then
            Diagnostics.error ctx.diags
              ~code:"E337" ~loc:iv_loc
              ~message:(Printf.sprintf
                "intervention '%s' uses the `every … at day …` schedule, whose \
                 window always ends at the model horizon — and the horizon is \
                 anchored to observed data, so it is not known at compile time. \
                 This schedule form has no `to` key to override it with"
                iv.ivname)
              ~hint:"State the model horizon as a literal `simulate { to = … }`, \
                     or write the schedule as `every = … from = … to = …`."
              ();
          let period =
            Lower.cadence ctx ~what:"a schedule's `every`" ~context:(label ^ ".every")
              ~field:"every" every in
          let at_day = Lower.at_day ctx ~context:(label ^ ".at_day") day in
          (Ir.Recurring { Ir.start = t_start; Ir.period; Ir.end_ = t_end; Ir.at_day = Some at_day }, [])
      in
      let actions =
        List.concat_map
          (resolve_intervention_action ctx env ~name:iv_name ~family:iv.ivname
             ~loc:iv_loc ~binders:(loop_vars_of_indices iv.ivindices))
          iv.ivaction
      in
      Some (env, { Ir.name = iv_name; Ir.base_name;
                   Ir.fire = Ir.Scheduled schedule; Ir.actions; Ir.kind;
                   Ir.schedule_sources })
    ) combos in
    let noun = match kind with Ir.Scenario -> "intervention" | Ir.Event -> "event" in
    check_family_instances_distinct ctx ~noun ~family:iv.ivname ~loc:iv_loc
      ~indices:iv.ivindices ~errors_before instances;
    List.map snd instances
    end
  ) decls

(* ── Reactive interventions ──────────────────────────────────────────────────
   Lower a reactive policy to an `Ir.intervention` with `fire = Reactive`. The
   trigger predicate is a dedicated ADT (not the shared expr): observed() /
   sum_observed() are lowered only here; in a rate or any other model
   expression `resolve_expr` refuses them (E278). *)

let cmp_of_binop = function
  | Lt -> Ir.CmpLt | Le -> Ir.CmpLe | Gt -> Ir.CmpGt
  | Ge -> Ir.CmpGe | Eq -> Ir.CmpEq | Neq -> Ir.CmpNeq
  | _  -> Ir.CmpEq   (* unreachable: caller checks the op is a comparison *)

(* When the observed quantity is on the right (`2 <= observed(x)`), flip the
   operator so the lowered form is always `quantity <op> threshold`. *)
let flip_cmp = function
  | Ir.CmpLt -> Ir.CmpGt | Ir.CmpGt -> Ir.CmpLt
  | Ir.CmpLe -> Ir.CmpGe | Ir.CmpGe -> Ir.CmpLe
  | Ir.CmpEq -> Ir.CmpEq | Ir.CmpNeq -> Ir.CmpNeq

let is_comparison_binop = function
  | Lt | Le | Gt | Ge | Eq | Neq -> true | _ -> false

let is_observed_call = function
  | EFuncCall (("observed" | "sum_observed"), _) -> true
  | _ -> false

let lower_obs_quantity ctx env ~name ~loc ~ast_loc (e : expr) : Ir.trigger_quantity =
  match e with
  | EFuncCall (fn, args) ->
    let stream_args = List.filter (fun (k, _) -> k = "") args in
    let window_arg  = List.assoc_opt "window" args in
    let stream = match stream_args with
      | [ (_, se) ] ->
        (match se with
         | EIdent (s, _) | EFuncCall (s, []) -> s
         | EIndex (base, items, _) ->
           let items = resolve_index_order ctx ~loc
                         ~what:(Printf.sprintf "observation stream '%s'" base)
                         ~dims:(obs_dims ctx base) items in
           let parts = List.map (index_item_to_str env) items in
           if parts = [] then base else String.concat "_" (base :: parts)
         | _ ->
           Diagnostics.error ctx.diags ~code:"E270" ~loc
             ~message:(Printf.sprintf
               "reactive intervention '%s': %s(...) argument must be an \
                observation stream name" name fn)
             ~hint:"e.g. observed(weekly_cases) or sum_observed(weekly_afp[p], window = 28 'days)"
             ();
           "?")
      | _ ->
        Diagnostics.error ctx.diags ~code:"E270" ~loc
          ~message:(Printf.sprintf
            "reactive intervention '%s': %s(...) needs exactly one stream \
             argument" name fn)
          ~hint:"observed(stream) or sum_observed(stream, window = ...)"
          ();
        "?"
    in
    (match fn with
     | "observed" ->
       (match window_arg with
        | Some _ ->
          Diagnostics.error ctx.diags ~code:"E271" ~loc
            ~message:(Printf.sprintf
              "reactive intervention '%s': observed(...) takes no `window`" name)
            ~hint:"use sum_observed(stream, window = ...) for a windowed sum"
            ()
        | None -> ());
       Ir.TQObserved { stream; window = None; reducer = Ir.RedLatest }
     | "sum_observed" ->
       let window = match window_arg with
         | Some w ->
           let wv = Lower.trigger_window ctx ~rx_name:name (Time_pos.make Time_pos.Span w ast_loc) in
           if wv < 0.0 || not (Float.is_finite wv) then
             Diagnostics.error ctx.diags ~code:"E274" ~loc
               ~message:(Printf.sprintf
                 "reactive intervention '%s': `window` must be a non-negative \
                  finite duration (got %g)" name wv)
               ~hint:"e.g. window = 28 'days"
               ();
           Some wv
         | None ->
           Diagnostics.error ctx.diags ~code:"E271" ~loc
             ~message:(Printf.sprintf
               "reactive intervention '%s': sum_observed(...) requires a \
                `window = ...`" name)
             ~hint:"e.g. sum_observed(weekly_afp, window = 28 'days)"
             ();
           None
       in
       Ir.TQObserved { stream; window; reducer = Ir.RedSum }
     | _ -> assert false (* guarded by is_observed_call *))
  | _ -> assert false (* guarded by is_observed_call *)

(* A reactive trigger's threshold: a number, or one parameter (spec §13.9).
   A compile-time constant is that number, however it is written: a literal,
   arithmetic on literals, or a `let` of one with or without a declared kind
   ([const_value], the evaluator E423 uses). Anything else is E378. *)
let lower_threshold ctx env ~name ~loc (e : expr) : Ir.trigger_threshold =
  match resolve_expr ctx env e with
  | Ir.Const f -> Ir.TTConst f
  | Ir.Param p -> Ir.TTParam p
  | Ir.ConstRef c ->
    (match Hashtbl.find_opt ctx.let_tbl c with
     | Some lb -> Ir.TTConst (eval_const_expr ctx lb.lbody)
     | None -> Ir.TTConst 0.0  (* unreachable: ConstRef is emitted only for a let *))
  | _ ->
    match const_value ctx e with
    | Some v -> Ir.TTConst v
    | None ->
      Diagnostics.error ctx.diags ~code:"E378" ~loc
        ~message:(Printf.sprintf
          "reactive intervention '%s': trigger threshold must be a constant or \
           a parameter" name)
        ~hint:"write a number (`>= 2`), a `let` of one (`let k = 2`, then \
               `>= k`), or one parameter (`>= afp_trigger_threshold`); a \
               threshold computed from a parameter, such as `2 * thr`, is \
               declared as a parameter of its own"
        ();
      Ir.TTConst 0.0

let lower_trigger_atom ctx env ~name ~loc ~ast_loc (e : expr) : Ir.trigger_expr =
  match e with
  | EBinOp (op, lhs, rhs) when is_comparison_binop op ->
    let lobs = is_observed_call lhs and robs = is_observed_call rhs in
    if lobs && not robs then
      Ir.TECmp (lower_obs_quantity ctx env ~name ~loc ~ast_loc lhs,
                cmp_of_binop op,
                lower_threshold ctx env ~name ~loc rhs)
    else if robs && not lobs then
      Ir.TECmp (lower_obs_quantity ctx env ~name ~loc ~ast_loc rhs,
                flip_cmp (cmp_of_binop op),
                lower_threshold ctx env ~name ~loc lhs)
    else begin
      Diagnostics.error ctx.diags ~code:"E273" ~loc
        ~message:(Printf.sprintf
          "reactive intervention '%s': each trigger comparison must have \
           exactly one observed()/sum_observed() side" name)
        ~hint:"e.g. observed(weekly_cases) >= 10"
        ();
      Ir.TECmp (Ir.TQObserved { stream = "?"; window = None; reducer = Ir.RedLatest },
                Ir.CmpGe, Ir.TTConst 0.0)
    end
  | _ ->
    Diagnostics.error ctx.diags ~code:"E273" ~loc
      ~message:(Printf.sprintf
        "reactive intervention '%s': trigger predicate must be a comparison \
         (optionally combined with and/or/not)" name)
      ~hint:"e.g. when observed(weekly_cases) >= 10"
      ();
    Ir.TECmp (Ir.TQObserved { stream = "?"; window = None; reducer = Ir.RedLatest },
              Ir.CmpGe, Ir.TTConst 0.0)

let rec lower_trigger ctx env ~name ~loc ~ast_loc (p : trig_pred) : Ir.trigger_expr =
  match p with
  | TgAnd (a, b) ->
    Ir.TEAnd (lower_trigger ctx env ~name ~loc ~ast_loc a, lower_trigger ctx env ~name ~loc ~ast_loc b)
  | TgOr (a, b) ->
    Ir.TEOr (lower_trigger ctx env ~name ~loc ~ast_loc a, lower_trigger ctx env ~name ~loc ~ast_loc b)
  | TgNot a -> Ir.TENot (lower_trigger ctx env ~name ~loc ~ast_loc a)
  | TgAtom e -> lower_trigger_atom ctx env ~name ~loc ~ast_loc e

let expand_reactive ctx decls =
  List.concat_map (fun (rx : reactive_decl) ->
    let rx_loc = diag_loc_of_ast_ctx ctx rx.rxloc in
    (* A reactive policy's monitoring walk is bounded by the end of the emit
       schedules of the streams it reads, which the compiler bakes from the
       model horizon, not by the run horizon (`schedule_emit_times` in
       rust/crates/sim/src/reactive.rs). Under an anchored horizon that end is
       not known at compile time and is baked as NaN, so the dynamics would run
       to the resolved end while the policy stopped reacting: no error, no
       warning, and a plausible trajectory with the intervention missing from
       its tail. Refused at compile time (E338). *)
    if sim_to_is_anchored ctx then
      Diagnostics.error ctx.diags
        ~code:"E338" ~loc:rx_loc
        ~message:(Printf.sprintf
          "reactive policy '%s' cannot be used with an observation-anchored \
           model horizon: its monitoring window is fixed at compile time from \
           the horizon, so under an anchored `simulate { to }` the policy would \
           stop reacting before the run ends, with no error"
          rx.rxname)
        ~hint:"State the model horizon as a literal `simulate { to = … }` and \
               override it per run with `camdl simulate --to \"last_obs + 8 weeks\"`."
        ();
    let base_name = if rx.rxindices = [] then None else Some rx.rxname in
    let errors_before = count_errors ctx in
    let combos = cartesian_product ~loc:rx_loc rx.rxindices ctx in
    let instances = List.filter_map (fun env ->
      let pass_guard = match rx.rxguard with
        | None   -> true
        | Some g -> eval_guard ctx env g
      in
      if not pass_guard then None
      else
      let parts = name_parts_from_bindings rx.rxindices env in
      let rx_name =
        if parts = [] then rx.rxname
        else rx.rxname ^ "_" ^ String.concat "_" parts
      in
      let when_ = lower_trigger ctx env ~name:rx_name ~loc:rx_loc ~ast_loc:rx.rxloc rx.rxwhen in
      (* `after`, `cooldown`, and the `window` (below) are forward durations:
         a NaN/inf or negative value is a broken model, not a degenerate-but-
         valid one. Reject all three the same way (E274). *)
      let check_duration field v =
        if v < 0.0 || not (Float.is_finite v) then
          Diagnostics.error ctx.diags ~code:"E274" ~loc:rx_loc
            ~message:(Printf.sprintf
              "reactive intervention '%s': `%s` must be a non-negative finite \
               duration (got %g)" rx_name field v)
            ~hint:"durations are forward spans, e.g. after = 21 'days"
            ()
      in
      let after = match rx.rxafter with
        | None -> 0.0
        | Some p -> let a = Lower.runtime_offset ctx ~rx_name ~field:"after" p in check_duration "after" a; a
      in
      let cooldown = match rx.rxcooldown with
        | None -> None
        | Some p -> let c = Lower.runtime_offset ctx ~rx_name ~field:"cooldown" p in check_duration "cooldown" c; Some c
      in
      let once = match rx.rxonce with
        | None -> true
        | Some (EIdent ("true", _))  | Some (EFuncCall ("true", []))  -> true
        | Some (EIdent ("false", _)) | Some (EFuncCall ("false", [])) -> false
        | Some _ ->
          Diagnostics.error ctx.diags ~code:"E275" ~loc:rx_loc
            ~message:(Printf.sprintf
              "reactive intervention '%s': `once` must be true or false" rx_name)
            ~hint:"once = true fires at most once; once = false allows repeats"
            ();
          true
      in
      (* once = true disables forever; cooldown rate-limits a repeating policy.
         The two are contradictory — reject rather than silently ignore one. *)
      if once && cooldown <> None then
        Diagnostics.error ctx.diags ~code:"E276" ~loc:rx_loc
          ~message:(Printf.sprintf
            "reactive intervention '%s': `once = true` and `cooldown` are \
             mutually exclusive" rx_name)
          ~hint:"once = true fires once and never again (drop cooldown); for a \
                 repeating rate-limited policy set once = false"
          ();
      let actions =
        resolve_intervention_action ctx env ~name:rx_name ~family:rx.rxname
          ~loc:rx_loc ~binders:(loop_vars_of_indices rx.rxindices) rx.rxaction
      in
      let trigger : Ir.reactive_trigger =
        { Ir.when_; Ir.after; Ir.once; Ir.cooldown }
      in
      Some (env, { Ir.name = rx_name; Ir.base_name;
                   Ir.fire = Ir.Reactive trigger; Ir.actions;
                   Ir.kind = Ir.Scenario; Ir.schedule_sources = [] })
    ) combos in
    check_family_instances_distinct ctx ~noun:"reactive policy"
      ~family:rx.rxname ~loc:rx_loc ~indices:rx.rxindices ~errors_before
      instances;
    List.map snd instances
  ) decls

let expand_interventions ctx =
  expand_scheduled_actions ctx ctx.interv_decls ~kind:Ir.Scenario
  @ expand_scheduled_actions ctx ctx.event_decls ~kind:Ir.Event
  @ expand_reactive ctx ctx.reactive_decls

(* Every observation stream a reactive trigger reads must be a declared
   observation (E279). Run as a post-pass once both interventions and
   observations are expanded, and compared against the expanded stream names
   (including stratified ones such as `weekly_cases_north`), so an indexed
   trigger that resolves to a name no observation produces is caught. *)
let rec trigger_stream_refs (t : Ir.trigger_expr) : string list =
  match t with
  | Ir.TECmp (Ir.TQObserved { stream; _ }, _, _) -> [stream]
  | Ir.TEAnd (a, b) | Ir.TEOr (a, b) -> trigger_stream_refs a @ trigger_stream_refs b
  | Ir.TENot a -> trigger_stream_refs a

let validate_reactive_streams ctx (model : Ir.model) =
  let obs_names = List.map (fun (o : Ir.observation_model) -> o.Ir.name) model.Ir.observations in
  List.iter (fun (iv : Ir.intervention) ->
    match iv.Ir.fire with
    | Ir.Reactive t ->
      List.iter (fun stream ->
        if not (List.mem stream obs_names) then
          Diagnostics.error ctx.diags ~code:"E279" ~loc:Diagnostics.no_loc
            ~message:(Printf.sprintf
              "reactive intervention '%s': trigger references observation \
               stream '%s', which is not a declared observation" iv.Ir.name stream)
            ~hint:"declare it in observations { ... }, or fix the stream name"
            ()
      ) (trigger_stream_refs t.Ir.when_)
    | Ir.Scheduled _ -> ()
  ) model.Ir.interventions

(* ── Observation surface checks ──────────────────────────────────────────── *)

(* Render an expression as the modeller would write it, for hints that must
   quote their own operand back (a migration a reader can paste). Precedence
   follows the grammar: comparison < additive < multiplicative < power <
   unary. Only used on the surface AST, before `via` lowering adds stage sums
   the modeller never wrote. *)
let surface_src (e : expr) : string =
  let num f =
    if Float.is_integer f && Float.abs f < 1e15 then Printf.sprintf "%.0f" f
    else Printf.sprintf "%g" f in
  let prec_of = function
    | Eq | Neq | Lt | Gt | Le | Ge -> 0
    | Add | Sub -> 1
    | Mul | Div -> 2
    | Pow -> 3 in
  let op_str = function
    | Add -> "+" | Sub -> "-" | Mul -> "*" | Div -> "/" | Pow -> "^"
    | Eq -> "==" | Neq -> "!=" | Lt -> "<" | Gt -> ">" | Le -> "<=" | Ge -> ">=" in
  let un_str = function
    | Neg -> "-" | Exp -> "exp" | Log -> "log" | Sqrt -> "sqrt" | Abs -> "abs"
    | Floor -> "floor" | Ceil -> "ceil" | Sin -> "sin" | Cos -> "cos"
    | Tanh -> "tanh" | Total -> "sum" in
  let rec go ctx_prec e =
    let wrap p s = if p < ctx_prec then "(" ^ s ^ ")" else s in
    match e with
    | EConst f -> num f
    | EUnit (f, u) -> Printf.sprintf "%s '%s" (num f) (unit_lit_to_string u)
    | EIdent (n, _) -> n
    | EIndex (n, items, _) ->
      (* `stage(E[a], 2)` is held as `E` indexed by `a` and the location. *)
      let location = List.find_map (function IStage e -> Some e | _ -> None) items in
      let items = List.filter (function IStage _ -> false | _ -> true) items in
      let reference =
        if items = [] then n
        else Printf.sprintf "%s[%s]" n (String.concat ", " (List.map item items)) in
      (match location with
       | Some e -> Printf.sprintf "stage(%s, %s)" reference (go 0 e)
       | None -> reference)
    | ESumStages (v, c, body, _) ->
      Printf.sprintf "sum(%s in stages(%s), %s)" v c (go 0 body)
    | EBinOp (op, l, r) ->
      let p = prec_of op in
      (* Left-associative: the right operand of a same-precedence operator
         needs parentheses (`a - (b - c)`), the left does not. *)
      wrap p (Printf.sprintf "%s %s %s" (go p l) (op_str op) (go (p + 1) r))
    | EUnOp (Neg, a) -> wrap 4 ("-" ^ go 4 a)
    | EUnOp (op, a) -> Printf.sprintf "%s(%s)" (un_str op) (go 0 a)
    | ESum (v, d, g, body, _) ->
      Printf.sprintf "sum(%s in %s%s, %s)" v d
        (match g with None -> "" | Some g -> " where " ^ guard_to_string g)
        (go 0 body)
    | ECond (p, a, b) ->
      wrap 0 (Printf.sprintf "if %s then %s else %s" (go 0 p) (go 0 a) (go 0 b))
    | EFuncCall (f, args) ->
      Printf.sprintf "%s(%s)" f
        (String.concat ", "
           (List.map (fun (k, a) ->
              if k = "" then go 0 a else Printf.sprintf "%s = %s" k (go 0 a))
              args))
    | EList es -> "[" ^ String.concat ", " (List.map (go 0) es) ^ "]"
    | ERange (a, b) -> go 4 a ^ ":" ^ go 4 b
    | EObsAccess (s, _) -> "observations." ^ s
    | ERunMember { run; ns; member; _ } ->
      Printf.sprintf "%s.%s.%s" run
        (match ns with NsQuantities -> "quantities" | NsObservations -> "observations")
        member
  and item = function
    | IPosn e | IStage e -> go 0 e
    | INamed (n, e) -> Printf.sprintf "%s = %s" n (go 0 e)
  in
  go 0 e

(** The shapes [projected = prevalence(...)] can take. One classifier,
    [classify_prevalence_call], is read both by the surface check that
    reports and by the projection lowering, so the two cannot disagree about
    which calls were refused. *)
type prevalence_call =
  | Prev_proportion of { of_ : expr; among : expr }
      (** The accepted form, [prevalence(of = I[a], among = N_local[a])]: a
          numerator and the population it is a proportion of. *)
  | Prev_removed of expr list
      (** A form with positional arguments, [prevalence(X)] or
          [prevalence(X1, X2)], which the language does not accept
          (E356). *)
  | Prev_malformed of { code : string; message : string; hint : string }
      (** Any other malformed call, with the diagnostic to report: an
          unknown or repeated argument (E251) or a missing one (E250). *)

let classify_prevalence_call (args : (string * expr) list) : prevalence_call =
  let positional = List.filter_map (fun (k, e) -> if k = "" then Some e else None) args in
  let named k = List.filter_map (fun (k', e) -> if k' = k then Some e else None) args in
  let unknown =
    List.filter (fun (k, _) -> k <> "" && k <> "of" && k <> "among") args in
  let form = "`prevalence(of = <numerator>, among = <denominator>)`" in
  match positional, unknown with
  | _ :: _, _ -> Prev_removed positional
  | [], (k, _) :: _ ->
    Prev_malformed {
      code = "E251";
      message = Printf.sprintf "`prevalence(...)` has no argument '%s'" k;
      hint = Printf.sprintf
          "the form is %s — the count being reported and the population it \
           is a proportion of" form }
  | [], [] ->
    (match named "of", named "among" with
     | [of_], [among] -> Prev_proportion { of_; among }
     | ofs, amongs when List.length ofs > 1 || List.length amongs > 1 ->
       Prev_malformed {
         code = "E251";
         message = Printf.sprintf "`prevalence(...)` names '%s' twice"
             (if List.length ofs > 1 then "of" else "among");
         hint = Printf.sprintf "the form is %s, each argument once" form }
     | ofs, _ ->
       Prev_malformed {
         code = "E250";
         message = Printf.sprintf "`prevalence(...)` needs %s"
             (match ofs with
              | [] -> "a numerator (`of = ...`) and a denominator (`among = ...`)"
              | _  -> "a denominator (`among = ...`)");
         hint = Printf.sprintf
             "the form is %s, e.g. `prevalence(of = I[a], among = N_local[a])`"
             form })

(* The first `prevalence(...)` call in [e], anywhere in it. *)
let rec first_prevalence_call (e : expr) : expr option =
  let first es = List.find_map first_prevalence_call es in
  match e with
  | EFuncCall ("prevalence", _) -> Some e
  | EFuncCall (_, args) -> first (List.map snd args)
  | EBinOp (_, l, r) | ERange (l, r) -> first [l; r]
  | EUnOp (_, a) | ESum (_, _, _, a, _) | ESumStages (_, _, a, _) -> first [a]
  | ECond (p, a, b) -> first [p; a; b]
  | EList es -> first es
  | EConst _ | EUnit _ | EIdent _ | EIndex _ | EObsAccess _ | ERunMember _ -> None

(* [e] with each well-formed `prevalence(of = X, among = Y)` replaced by the
   division it stands for, `X / Y`: the expression the author can write in its
   place. A malformed call is left as written; its own form is the mistake to
   fix first. *)
let rec prevalence_as_division (e : expr) : expr =
  let go = prevalence_as_division in
  match e with
  | EFuncCall ("prevalence", args) ->
    (match classify_prevalence_call args with
     | Prev_proportion { of_; among } -> EBinOp (Div, of_, among)
     | Prev_removed _ | Prev_malformed _ -> e)
  | EFuncCall (f, args) -> EFuncCall (f, List.map (fun (k, a) -> (k, go a)) args)
  | EBinOp (op, l, r) -> EBinOp (op, go l, go r)
  | ERange (l, r) -> ERange (go l, go r)
  | EUnOp (op, a) -> EUnOp (op, go a)
  | ESum (v, d, g, a, loc) -> ESum (v, d, g, go a, loc)
  | ESumStages (v, c, a, loc) -> ESumStages (v, c, go a, loc)
  | ECond (p, a, b) -> ECond (go p, go a, go b)
  | EList es -> EList (List.map go es)
  | EConst _ | EUnit _ | EIdent _ | EIndex _ | EObsAccess _ | ERunMember _ -> e

(* A `let` by name, read from the declaration list rather than [ctx.let_tbl]
   so it serves both the surface pass (which runs before the lookup tables
   exist) and the projection dispatch. *)
let find_let ctx name =
  List.find_opt (fun (lb : let_binding) -> lb.lname = name) ctx.let_bindings

(* Does [e] read a flow — `incidence(...)` written directly, or inside a `let`
   it references? The let walk carries a visiting set: a self-referential `let`
   is E201, but that check runs later than the surface pass, which must
   terminate on it anyway. *)
let reads_flow ctx (e : expr) : bool =
  let rec go visiting = function
    | EFuncCall ("incidence", _) -> true
    | EIdent (n, _) | EIndex (n, _, _) when not (List.mem n visiting) ->
      (match find_let ctx n with
       | Some lb -> go (n :: visiting) lb.lbody
       | None -> false)
    | EFuncCall (_, args) -> List.exists (fun (_, a) -> go visiting a) args
    | EBinOp (_, l, r) | ERange (l, r) -> go visiting l || go visiting r
    | EUnOp (_, a) | (ESum (_, _, _, a, _) | ESumStages (_, _, a, _)) -> go visiting a
    | ECond (p, a, b) -> go visiting p || go visiting a || go visiting b
    | EList es -> List.exists (go visiting) es
    | EConst _ | EUnit _ | EIdent _ | EIndex _ | EObsAccess _ | ERunMember _ ->
      false
  in
  go [] e

(* The dimensions an expression collapses (E358): the axis of every `sum(v in d,
   ...)` it contains, plus every declared stratum a bare compartment name pools,
   reached through `let` bodies (visiting set as above). A set, not a multiset:
   two parallel sums over one axis (`sum(a in age, I[a]) + sum(a in age, R[a])`)
   pool the same thing once, and counting them twice would refuse a correct
   proportion. Index items are index tokens, not reads, and are not descended. *)
let collapsed_dims ctx (e : expr) : string list =
  let rec go visiting acc = function
    | ESum (_, d, _, body, _) -> go visiting (d :: acc) body
    | ESumStages (_, _, body, _) -> go visiting acc body
    | EIdent (n, _) when List.exists (fun c -> c.cname = n) ctx.comp_decls ->
      comp_dims ctx n @ acc
    | EIdent (n, _) | EIndex (n, _, _) when not (List.mem n visiting) ->
      (match find_let ctx n with
       | Some lb -> go (n :: visiting) acc lb.lbody
       | None -> acc)
    | EFuncCall (_, args) -> List.fold_left (fun a (_, x) -> go visiting a x) acc args
    | EBinOp (_, l, r) | ERange (l, r) -> go visiting (go visiting acc l) r
    | EUnOp (_, a) -> go visiting acc a
    | ECond (p, a, b) -> go visiting (go visiting (go visiting acc p) a) b
    | EList es -> List.fold_left (go visiting) acc es
    | EConst _ | EUnit _ | EIdent _ | EIndex _ | EObsAccess _ | ERunMember _ -> acc
  in
  List.sort_uniq compare (go [] [] e)

(** A name in an observation's [projected] that sums over a population
    stratum without saying so, which is E280. In a model stratified by
    [age], [projected = I] counts every age group; writing [sum(I)] or
    [sum(a in age, I[a])] states it. Residence structure created by [via]
    does not count, because it does not exist yet when this is checked. *)
type bare_pool =
  | Bare_compartment of { name : string; dims : string list; loc : loc }
      (** A stratified compartment written bare: [name], the dimensions
          [dims] it is declared over, and where it is written. *)
  | Bare_let of { name : string; via : string; dims : string list; loc : loc }
      (** A [let] [name] whose body pools compartment [via] by a bare
          name, over [dims]. *)

(* The bare pools in [e], on the surface AST, so the only axes a compartment has
   are the strata declared in `dimensions {}`: residence structure created by
   `via` does not exist yet and so is never reported. Residence structure may be
   omitted from an index; a population stratum may not. Hand-rolled staging
   declared in `dimensions {}` is a population stratum.

   - `sum(e)` with no binder ([Total]) states the pooling: nothing under it is
     reported.
   - A binder `sum(a in age, …)` does not make a bare name inside it explicit:
     `sum(a in age, I[a] + R)` still pools `R` silently, and counts it once per
     level besides.
   - `incidence(...)` is E280's own transition-side check, not this one.
   - A `let` reference reports the binding's tag ([let_pools]). *)
let rec bare_pools ctx memo visiting (e : expr) : bare_pool list =
  let go = bare_pools ctx memo visiting in
  match e with
  | EUnOp (Total, _) -> []
  | EFuncCall ("incidence", _) -> []
  | EIdent (n, l) when List.exists (fun c -> c.cname = n) ctx.comp_decls ->
    (match comp_dims ctx n with
     | [] -> []
     | dims -> [Bare_compartment { name = n; dims; loc = l }])
  | (EIdent (n, l) | EIndex (n, _, l)) when find_let ctx n <> None ->
    (match let_pools ctx memo visiting n with
     | Some (via, dims) -> [Bare_let { name = n; via; dims; loc = l }]
     | None -> [])
  | EIdent _ | EIndex _ | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> []
  | EUnOp (_, a) | (ESum (_, _, _, a, _) | ESumStages (_, _, a, _)) -> go a
  | EBinOp (_, l, r) | ERange (l, r) -> go l @ go r
  | ECond (p, a, b) -> go p @ go a @ go b
  | EFuncCall (_, args) -> List.concat_map (fun (_, a) -> go a) args
  | EList es -> List.concat_map go es

(* The tag on a `let` binding: the first compartment its body pools by a bare
   name, directly or through a nested binding. Memoized per binding name in
   [memo], so it is a property of the binding — computed from its body alone,
   once — and never of whichever use site reached it first. The visiting set
   stops a self-referential `let`, which E201 reports later. *)
and let_pools ctx memo visiting name : (string * string list) option =
  match Hashtbl.find_opt memo name with
  | Some r -> r
  | None ->
    let r =
      if List.mem name visiting then None
      else match find_let ctx name with
        | None -> None
        | Some lb ->
          (match bare_pools ctx memo (name :: visiting) lb.lbody with
           | Bare_compartment { name = c; dims; _ } :: _ -> Some (c, dims)
           | Bare_let { via; dims; _ } :: _ -> Some (via, dims)
           | [] -> None)
    in
    Hashtbl.replace memo name r;
    r

(* Drop every [Total] marker. Run on every expression container right after
   the surface checks, the only readers of the marker, so nothing downstream
   sees it and `sum(I)` lowers exactly as `I` does. *)
let rec strip_totals (e : expr) : expr =
  let item = function
    | IPosn x -> IPosn (strip_totals x)
    | INamed (k, x) -> INamed (k, strip_totals x)
    | IStage x -> IStage (strip_totals x) in
  match e with
  | EUnOp (Total, a) -> strip_totals a
  | EConst _ | EUnit _ | EIdent _ | EObsAccess _ | ERunMember _ -> e
  | EIndex (n, items, l) -> EIndex (n, List.map item items, l)
  | EBinOp (op, l, r) -> EBinOp (op, strip_totals l, strip_totals r)
  | EUnOp (op, a) -> EUnOp (op, strip_totals a)
  | ESum (v, d, g, b, l) -> ESum (v, d, g, strip_totals b, l)
  | ESumStages (v, d, b, l) -> ESumStages (v, d, strip_totals b, l)
  | ECond (p, a, b) -> ECond (strip_totals p, strip_totals a, strip_totals b)
  | EFuncCall (f, args) -> EFuncCall (f, List.map (fun (k, a) -> (k, strip_totals a)) args)
  | EList es -> EList (List.map strip_totals es)
  | ERange (a, b) -> ERange (strip_totals a, strip_totals b)

(* The source span of the first name an expression mentions — the nearest
   thing to the expression's own location, since `EFuncCall`, `EBinOp` and
   constants carry none. *)
let rec first_name_loc (e : expr) : loc option =
  let first = List.find_map first_name_loc in
  match e with
  | EIdent (_, l) | EIndex (_, _, l) when l.line > 0 -> Some l
  | ESum (_, _, _, b, l) | ESumStages (_, _, b, l) ->
    if l.line > 0 then Some l else first_name_loc b
  | EBinOp (_, l, r) | ERange (l, r) -> first [l; r]
  | EUnOp (_, a) -> first_name_loc a
  | ECond (p, a, b) -> first [p; a; b]
  | EFuncCall (_, args) -> first (List.map snd args)
  | EList es -> first es
  | EIdent _ | EIndex _ | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> None

(* The compartment cells a resolved expression reads, for the `prevalence`
   subset check (E357): every `Pop` and
   `PopSum` name, reached through hoisted `let` bindings ([BindingRef]) with a
   visiting set, deduplicated in first-read order. *)
let ir_cells ctx (e : Ir.expr) : string list =
  let rec go visiting acc (e : Ir.expr) =
    match e with
    | Ir.Pop c -> c :: acc
    | Ir.PopSum cs -> List.rev_append cs acc
    | Ir.BindingRef b when not (List.mem b visiting) ->
      (match List.assoc_opt b ctx.hoisted_rev with
       | Some body -> go (b :: visiting) acc body
       | None -> acc)
    | Ir.BinOp { left; right; _ } -> go visiting (go visiting acc left) right
    | Ir.UnOp { arg; _ } -> go visiting acc arg
    | Ir.Cond { pred; then_; else_ } ->
      go visiting (go visiting (go visiting acc pred) then_) else_
    | Ir.Reduce es | Ir.TableLookup (_, es) -> List.fold_left (go visiting) acc es
    | Ir.UncheckedDim { inner; _ } -> go visiting acc inner
    | Ir.UnitLiteral _ -> acc
    | Ir.Const _ | Ir.Param _ | Ir.ConstRef _ | Ir.Time | Ir.Dt | Ir.TimeFunc _
    | Ir.BindingRef _ | Ir.PerEvalRef _ | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _
    | Ir.ObsAnchor _ | Ir.ForcingBasis _ -> acc
  in
  let seen = Hashtbl.create 8 in
  List.filter (fun c ->
    if Hashtbl.mem seen c then false else (Hashtbl.add seen c (); true))
    (List.rev (go [] [] e))

(* The date `docs/language-changes.md` keys the `prevalence` removal under, so a
   reader of the diagnostic can find the entry. *)
let prevalence_change_date = "2026-11-06"

(* E280 on the state side: where a value is scored against data, pooling a
   declared population stratum by a bare name must be stated. The transition
   side (`incidence(tr)` on a stratified family) is the same rule, so it has
   the same code. Model dynamics are untouched: in a force of infection a bare
   `I` is the definition, while in an observation
   `rho * (I_child + I_adult)` asserts one reporting rate across strata, and the
   alternative is a different model. *)
let check_bare_pooling ctx (od : obs_decl) (found : bare_pool list) =
  let stream = List.filter_map (function
      | IBind (v, d) | IConsec (v, _, d) -> Some (v, d)
      | IComp _ | IStages _ -> None) od.oindices in
  let taken = ref (List.map fst stream) in
  (* A fresh binder per axis, from the axis's initial, avoiding the stream's
     binders (E283) and each other. *)
  let fresh d =
    let base = String.make 1 d.[0] in
    let rec pick v = if List.mem v !taken then pick (v ^ "2") else v in
    let v = pick base in
    taken := v :: !taken; v in
  List.iter (fun bp ->
    taken := List.map fst stream;
    match bp with
    | Bare_compartment { name; dims; loc } ->
      let by_name =
        let vs = List.map (fun d -> (fresh d, d)) dims in
        Printf.sprintf "sum(%s, %s[%s])"
          (String.concat ", " (List.map (fun (v, d) -> v ^ " in " ^ d) vs))
          name (String.concat ", " (List.map fst vs)) in
      let shared = List.filter (fun d -> List.mem_assoc d (List.map (fun (v, d) -> (d, v)) stream)) dims in
      let per_row =
        if shared = [] then None
        else begin
          taken := List.map fst stream;
          let axes = List.map (fun d ->
              match List.find_opt (fun (_, sd) -> sd = d) stream with
              | Some (v, _) -> (v, d, false)
              | None -> (fresh d, d, true)) dims in
          let cell = Printf.sprintf "%s[%s]" name
              (String.concat ", " (List.map (fun (v, _, _) -> v) axes)) in
          let summed = List.filter (fun (_, _, s) -> s) axes in
          Some (if summed = [] then cell
                else Printf.sprintf "sum(%s, %s)"
                    (String.concat ", "
                       (List.map (fun (v, d, _) -> v ^ " in " ^ d) summed)) cell)
        end in
      let axes = String.concat ", " dims in
      Diagnostics.error ctx.diags ~code:"E280" ~loc:(diag_loc_of_ast_ctx ctx loc)
        ~message:(match per_row with
          | Some _ ->
            Printf.sprintf
              "observation '%s' is indexed by %s, but `%s` names no stratum of \
               '%s' — every row would be scored against its total over %s"
              od.oname (String.concat ", " (List.map snd stream)) name name axes
          | None ->
            Printf.sprintf
              "observation '%s': the bare name `%s` pools '%s' over %s into \
               the scored value without saying so"
              od.oname name name axes)
        ~hint:(Printf.sprintf
          "pooling a population stratum where a value meets data is a \
           modelling decision, so state it: write `sum(%s)` for the total, or \
           `%s` to reduce each axis by name%s. A bare name in the model's \
           dynamics (a rate, or a `let` used only there) is unaffected"
          name by_name
          (match per_row with
           | Some f ->
             Printf.sprintf
               "; for one row per stratum, index it by the stream's binder: `%s`" f
           | None -> ""))
        ()
    | Bare_let { name; via; dims; loc } ->
      Diagnostics.error ctx.diags ~code:"E280" ~loc:(diag_loc_of_ast_ctx ctx loc)
        ~message:(Printf.sprintf
          "observation '%s': `%s` is a `let` whose body pools '%s' over %s by \
           a bare name, so the scored value pools strata without saying so"
          od.oname name via (String.concat ", " dims))
        ~hint:(Printf.sprintf
          "state the total where the binding is defined — wrap the bare name \
           in its body, as in `let N = sum(S + I + R)` — or at this use, \
           `sum(%s)`. Model dynamics that read `%s` are unaffected either way"
          name name)
        ()
  ) found

(* Checks over what the modeller wrote in an observation's `projected`, run on
   the surface AST: before `via` lowering, so the only structure that exists is
   declared structure and a stage sum the compiler would add cannot be mistaken
   for one the modeller wrote. Each is syntactic, so it runs once per stream:
   one diagnostic per mistake, not one per stream row. The one value-level
   check, the `prevalence` subset check (E357), needs resolved cells and runs in the
   projection dispatch, tallied per site.

   - E356: the removed one- and multi-argument forms, with the migration inline.
   - E359: a flow read in `of` or `among`.
   - E358: the two sides collapse different dimensions.
   - E100: `prevalence(...)` inside a larger expression.
   - E280: a bare name pooling a declared population stratum. *)
let check_observation_surface ctx =
  let memo = Hashtbl.create 16 in
  let pools e = bare_pools ctx memo [] e in
  List.iter (fun (od : obs_decl) ->
    let od_loc = diag_loc_of_ast_ctx ctx od.oloc in
    let at e = match first_name_loc e with
      | Some l -> diag_loc_of_ast_ctx ctx l
      | None -> od_loc in
    match od.oprojection with
    | Some (ProjDerived (EFuncCall ("prevalence", args) as call)) ->
      (match classify_prevalence_call args with
       | Prev_removed operands ->
         let summed =
           List.fold_left (fun acc e -> EBinOp (Add, acc, e))
             (List.hd operands) (List.tl operands) in
         (* The migration must compile: where the operand pools a population
            stratum by a bare name, `projected = X` is E280, so the hint
            states the pooling (`sum(X)`) rather than handing the reader the
            next error. *)
         let operand =
           if pools summed = [] then surface_src summed
           else surface_src (EUnOp (Total, summed)) in
         Diagnostics.error ctx.diags ~code:"E356" ~loc:(at call)
           ~message:(Printf.sprintf
             "observation '%s': `%s` was removed — it returned a count, not a \
              proportion"
             od.oname (surface_src call))
           ~detail:(Printf.sprintf
             "`prevalence(X)` produced exactly the same projection as `X`; the \
              name promised a proportion and returned a stock%s"
             (if List.length operands > 1 then
                ", and several arguments were added together" else ""))
           ~hint:(Printf.sprintf
             "for the same value, drop the call:\n\
             \      projected = %s\n\
             \  for an actual proportion, name the denominator:\n\
             \      projected = prevalence(of = %s, among = <denominator>)\n\
             \  a proportion is not a count: a `poisson` or `neg_binomial` \
                likelihood keeps the first form, and the proportion belongs in \
                a probability slot such as `binomial(n = tested, p = \
                projected)`\n\
             \  see `camdl docs language-changes` (%s)"
             operand operand prevalence_change_date)
           ()
       | Prev_malformed { code; message; hint } ->
         Diagnostics.error ctx.diags ~code ~loc:(at call)
           ~message:(Printf.sprintf "observation '%s': %s" od.oname message)
           ~hint ()
       | Prev_proportion { of_; among } ->
         let flow_side =
           if reads_flow ctx of_ then Some ("of", of_)
           else if reads_flow ctx among then Some ("among", among)
           else None in
         (match flow_side with
          | Some (side, e) ->
            Diagnostics.error ctx.diags ~code:"E359" ~loc:(at e)
              ~message:(Printf.sprintf
                "observation '%s': `prevalence(...)` reads a flow in `%s = %s` \
                 — a proportion of a stock is read at the row's instant, and a \
                 flow has no value at an instant"
                od.oname side (surface_src e))
              ~hint:"`incidence(...)` accumulates over the window since the \
                     stream's last row, so it cannot sit inside a stock's \
                     proportion. Report the pooled count and put the \
                     denominator in the likelihood — `projected = \
                     sum(a in age, incidence(infection[a]))` with \
                     `cases ~ poisson(rate = rho * projected)` — or, for the \
                     fraction of the window's events, divide two flow sums \
                     directly: `projected = incidence(a) / (incidence(a) + \
                     incidence(b))`"
              ()
          | None ->
            let c_of = collapsed_dims ctx of_
            and c_among = collapsed_dims ctx among in
            if c_of <> c_among then
              let show = function
                | [] -> "nothing"
                | ds -> "[" ^ String.concat ", " ds ^ "]" in
              Diagnostics.error ctx.diags ~code:"E358" ~loc:(at call)
                ~message:(Printf.sprintf
                  "observation '%s': the numerator of `prevalence(...)` \
                   collapses %s; the denominator collapses %s"
                  od.oname (show c_of) (show c_among))
                ~detail:(Printf.sprintf "of = %s\namong = %s"
                  (surface_src of_) (surface_src among))
                ~hint:"both sides of a proportion must pool the same \
                       dimensions — a numerator pooled over age divided by a \
                       denominator pooled over age and patch is wrong by \
                       roughly the number of patches. Reduce the same axes on \
                       each side: `prevalence(of = sum(a in age, I[a, p]), \
                       among = sum(a in age, N[a, p]))`"
                ()));
      (match classify_prevalence_call args with
       | Prev_removed _ -> ()   (* E356's hint already states the pooling *)
       | _ -> check_bare_pooling ctx od (pools call))
    | Some (ProjDerived e) ->
      (* `prevalence(...)` is a projection form, not a function: it is
         accepted as the whole of `projected` and nowhere inside it. Reported
         here, located, with the expression rewritten without it; the
         projection lowering leaves the stream unresolved. *)
      (match first_prevalence_call e with
       | Some call ->
         Diagnostics.error ctx.diags ~code:"E100" ~loc:(at call)
           ~message:(Printf.sprintf
             "observation '%s': `prevalence(...)` is accepted only as the \
              whole projection, `projected = prevalence(of = ..., among = \
              ...)`, not inside an expression"
             od.oname)
           ~hint:(Printf.sprintf
             "write the proportion as a division:\n\
             \      projected = %s\n\
             \  or keep the proportion whole and move the rest into the \
                likelihood, e.g. `binomial(n = tested, p = rho * projected)`"
             (surface_src (prevalence_as_division e)))
           ()
       | None -> ());
      check_bare_pooling ctx od (pools e)
    | _ -> ()
  ) ctx.obs_decls

(* ── Observation model expansion ─────────────────────────────────────────── *)

(* Does this projection accumulate a flow over an interval, or read state at an
   instant? Only the former has a window to state. The Rust IR crate draws the
   same distinction in `Projection::temporal_kind`; the two must agree, and a
   stream's `covers` must agree with them. *)
let projection_accumulates (p : Ir.projection) =
  match p with
  | Ir.CumulativeFlow _ | Ir.CumulativeFlowSum _ | Ir.FlowRatio _ | Ir.FlowBindings _ -> true
  | Ir.CurrentPop _ | Ir.CurrentPopSum _ | Ir.DerivedExpr _ -> false

(* Lower `covers = <form>(<time column>[, <span>])`, or a `window_start` /
   `window_stop` pair, to [Ir.covers].

   All calendar arithmetic happens here: the four uniform forms collapse to an
   offset and a span, both already in the model's axis units, so the runtime
   never needs to know how long a day is on this axis. `one_day` below is one
   civil day expressed in axis units — 1.0 on a `'days` axis, 1/7 on `'weeks`.

   `projection_refused` says E341 already rejected this stream's `projected`,
   so `projection` is the `DerivedExpr (Const 0.0)` placeholder rather than
   anything the modeler wrote. *)
let lower_covers ctx (od : obs_decl) (columns : obs_column list)
      ~(projection_refused : bool) (projection : Ir.projection)
    : Ir.covers option =
  let od_loc = diag_loc_of_ast_ctx ctx od.oloc in
  let accumulates = projection_accumulates projection in
  (* Is the stream's projection *known* to read state at an instant? A refused
     projection only looks like one, because the placeholder E341 leaves behind
     is a constant — so E348 would tell the reader to drop a `covers` line that
     is not the problem, on top of the error that is. This is E273's
     convention: an error's own placeholder does not feed the checks downstream
     of it. The covers form's own checks (E347/E349) never read the projection,
     so they still run. *)
  let reads_an_instant = (not accumulates) && not projection_refused in
  let has_role r = List.exists (fun c -> c.oc_role = r) columns in
  let windowed = has_role ColWindowStart && has_role ColWindowStop in
  (* A window pair on a stream that reads an instant: the columns are the
     declaration, so this is the same error as a `covers =` line there. *)
  if windowed && reads_an_instant then begin
    Diagnostics.error ctx.diags ~code:"E348" ~loc:od_loc
      ~message:(Printf.sprintf
        "observation '%s': `window_start`/`window_stop` columns declare the \
         period each row covers, but this stream's `projected` reads state at \
         an instant rather than accumulating a flow over an interval"
        od.oname)
      ~hint:"a state reading has no window — drop the window columns and \
             declare a single `: time` column" ();
    None
  end else
  match od.ocovers with
  | None when windowed -> Some Ir.CoversWindowColumns
  | None when accumulates ->
    (* An interval stream must state its period. There is no default, because
       no default is right: the same label is `[D, D+1)` in a daily file
       labelled by the day it describes, `[D−7, D)` in one labelled by the
       boundary its bin closes at (pomp's accumulators, camdl's own
       `simulate --obs`), and a week either way for weekly data. A rule that
       guesses is silently wrong for someone. *)
    Diagnostics.error ctx.diags ~code:"E350" ~loc:od_loc
      ~message:(Printf.sprintf
        "observation '%s' accumulates a flow over an interval but does not say \
         what period each row covers" od.oname)
      ~hint:"add `covers = closing_at(time, <spacing>)` if each row is \
             labelled by the boundary its window closes at (a file written by \
             `simulate --obs`, or derived from pomp); `covers = day(time)` if \
             it is labelled by the day the count describes; `starting_on(time, \
             7 'days)` / `ending_on(time, 7 'days)` for a week labelled by its \
             first / last included day; or `window_start`/`window_stop` \
             columns to state each row's boundaries in the file — see `camdl \
             docs language-changes`" ();
    None
  | None -> None
  | Some cv ->
    let cv_loc = diag_loc_of_ast_ctx ctx cv.ocv_loc in
    if reads_an_instant then begin
      Diagnostics.error ctx.diags ~code:"E348" ~loc:cv_loc
        ~message:(Printf.sprintf
          "observation '%s': `covers` states the period each row covers, but \
           this stream's `projected` reads state at an instant rather than \
           accumulating a flow over an interval" od.oname)
        ~hint:"a state reading has no window — remove the `covers` line" ();
      None
    end else if windowed then begin
      Diagnostics.error ctx.diags ~code:"E347" ~loc:cv_loc
        ~message:(Printf.sprintf
          "observation '%s' declares `covers` and a \
           `window_start`/`window_stop` pair; it may have only one of them"
          od.oname)
        ~hint:"the window columns are already the declaration — keep one or \
               the other, not both" ();
      None
    end else begin
      (* The named column must be the stream's own time column. Catches
         `covers = day(onset)` on a stream whose time column is `report`,
         which would otherwise read as a second, silent time axis. *)
      let time_cols =
        List.filter_map (fun c ->
          if c.oc_role = ColTime then Some c.oc_name else None) columns in
      (match time_cols with
       | [t] when t <> cv.ocv_col && cv.ocv_col <> "" ->
         Diagnostics.error ctx.diags ~code:"E347" ~loc:cv_loc
           ~message:(Printf.sprintf
             "observation '%s': `covers = %s(%s)` names '%s', but this \
              stream's time column is '%s'"
             od.oname cv.ocv_form cv.ocv_col cv.ocv_col t)
           ~hint:(Printf.sprintf
             "`covers` describes the stream's own time column — write \
              `%s(%s)`" cv.ocv_form t) ()
       | _ -> ());
      (* One civil day in axis units. *)
      let one_day = 1.0 /. days_per ctx.time_unit in
      (* The span is a compile-time constant duration. A width that varies row
         to row is not spelled here: `window_start`/`window_stop` already
         states both boundaries outright, and a duration column would be a
         second way to say the same thing, one that needs its own convention
         about whether the labelled day is included and so reopens the
         off-by-one question the explicit forms settle. *)
      let span_of p =
        Lower.covers_width ctx ~obs_name:od.oname ~form:cv.ocv_form ~cv_loc p
      in
      match cv.ocv_form, cv.ocv_span with
      | "day", None -> Some (Ir.CoversFrom (0.0, one_day))
      | "day", Some _ ->
        Diagnostics.error ctx.diags ~code:"E349" ~loc:cv_loc
          ~message:(Printf.sprintf
            "observation '%s': `covers = day(...)` takes only the time column \
             — a day is already one day wide" od.oname)
          ~hint:"for another width write `starting_on(time, <duration>)`, \
                 `ending_on(time, <duration>)` or `closing_at(time, <duration>)`" ();
        None
      | "starting_on", Some e ->
        Option.map (fun s -> Ir.CoversFrom (0.0, s)) (span_of e)
      | "ending_on", Some e ->
        (* `ending_on` includes the labelled day; `closing_at` excludes it.
           "week ending D" means D is the last included day, so the period
           closes one day after the label and opens `span` before that:
           ending_on(11 Jul, 7 'days) = [5 Jul, 12 Jul). *)
        Option.map (fun s -> Ir.CoversUntil (one_day, s)) (span_of e)
      | "closing_at", Some e ->
        (* `closing_at` excludes the labelled instant; `ending_on` includes
           the labelled day. The label is the boundary at which the window
           closes: closing_at(11 Jul, 7 'days) = [4 Jul, 11 Jul). This is the
           reading of a file whose rows are labelled by their closing
           boundary — pomp's accumulator convention, and what camdl's own
           `simulate --obs` writes. *)
        Option.map (fun s -> Ir.CoversUntil (0.0, s)) (span_of e)
      | ("starting_on" | "ending_on" | "closing_at"), None ->
        Diagnostics.error ctx.diags ~code:"E349" ~loc:cv_loc
          ~message:(Printf.sprintf
            "observation '%s': `covers = %s(...)` needs a width as its second \
             argument" od.oname cv.ocv_form)
          ~hint:(Printf.sprintf
            "write `%s(%s, 7 'days)`; for a width that varies row to row give \
             the file `window_start`/`window_stop` columns"
            cv.ocv_form (if cv.ocv_col = "" then "time" else cv.ocv_col)) ();
        None
      | "", _ -> None  (* the parser already reported a malformed shape *)
      | other, _ ->
        Diagnostics.error ctx.diags ~code:"E349" ~loc:cv_loc
          ~message:(Printf.sprintf
            "observation '%s': unknown `covers` form '%s'" od.oname other)
          ~hint:"the forms are `day(t)`, `starting_on(t, d)`, `ending_on(t, d)` \
                 (the labelled day is the last one included) and \
                 `closing_at(t, d)` (the label is the boundary the window \
                 closes at, itself excluded)" ();
        None
    end

(* [transitions] is the lowered transition list, already expanded, so the
   rate-ratio check (E352) can compare a projection's terms against every
   transition's lowered rate. *)
let expand_observations ctx ~(transitions : Ir.transition list) =
  List.concat_map (fun od ->
    let od_loc = diag_loc_of_ast_ctx ctx od.oloc in
    (* `projected`, the `~` measurement and `columns { }` are required, with
       no defaults: a default projection or likelihood would compile an empty
       block to a likelihood that means nothing. *)
    let missing_field name =
      Diagnostics.error ctx.diags
        ~code:"E266"
        ~loc:od_loc
        ~message:(Printf.sprintf
          "observation '%s': missing required field '%s'" od.oname name)
        ~hint:(match name with
          | "columns" -> "add `columns { time : time, <value_col> : count }` — the explicit file schema"
          | "projection" -> "add `projected = incidence(<transition>)` for a flow, `projected = <compartment>` for a count, or `projected = prevalence(of = <compartment>, among = <population>)` for a proportion"
          | "measurement" -> "add `<value_col> ~ poisson(rate = ...)`, `neg_binomial(mean = ..., r = ...)`, etc."
          | _ -> "required field")
        ()
    in
    (* `emit_schedule` is optional (§2.5): simulate-only, ignored in fit. *)
    let sched_v = od.oschedule in
    let has_flow_lets = od.oflow_lets <> [] in
    let proj_opt = match od.oprojection with
      | Some p -> Some p
      | None when has_flow_lets -> None
      | None -> missing_field "projection"; Some (ProjIncidence (od.oname, []))
    in
    let meas_v = match od.omeasurement with
      | Some m -> m
      | None ->
        missing_field "measurement";
        { om_scored = od.oname; om_lik = LikReported ("", []); om_accuracy = None;
          om_loc = od.oloc }
    in
    let lik_v = meas_v.om_lik in
    (* `columns { }` coherence checks (OCaml-side, internal — §2.2/§4.1).
       The file header is not seen here; only the declared schema. *)
    let columns_v = match od.ocolumns with
      | Some c -> c
      | None -> missing_field "columns"; []
    in
    (* A "real" measurement is one parsed from a `~` line (non-empty scored).
       The migration error path (`likelihood = ...`) yields an empty scored —
       its E273 already fired, so we don't pile on the scored/dead-column
       coherence checks (E276/E277), which would be spurious noise. *)
    let has_real_measurement = od.omeasurement <> None && meas_v.om_scored <> "" in
    check_probability_args ctx ~subject:(Printf.sprintf "observation '%s'" od.oname)
      ~loc:(diag_loc_of_ast_ctx ctx meas_v.om_loc) meas_v.om_lik meas_v.om_accuracy;
    let () =
      (* Exactly one set of temporal columns — either a `: time` column or a
         complete `window_start`/`window_stop` pair, never both and never half
         a pair. A stream names exactly one time axis; a windowed stream names
         it as two boundaries. *)
      let time_cols = List.filter (fun c -> c.oc_role = ColTime) columns_v in
      let starts = List.filter (fun c -> c.oc_role = ColWindowStart) columns_v in
      let stops  = List.filter (fun c -> c.oc_role = ColWindowStop) columns_v in
      let n_time = List.length time_cols in
      let n_start = List.length starts and n_stop = List.length stops in
      (match n_time, n_start, n_stop with
       | 1, 0, 0 -> ()                 (* a time column *)
       | 0, 1, 1 -> ()                 (* a window pair *)
       | 0, 0, 0 when od.ocolumns <> None ->
         Diagnostics.error ctx.diags ~code:"E275" ~loc:od_loc
           ~message:(Printf.sprintf
             "observation '%s': `columns { }` declares no `: time` column" od.oname)
           ~hint:"every stream needs exactly one time axis, e.g. `time : time` \
                  — or, to give each row its own period, a \
                  `window_start`/`window_stop` pair" ()
       | _, 0, 0 when n_time > 1 ->
         Diagnostics.error ctx.diags ~code:"E275" ~loc:od_loc
           ~message:(Printf.sprintf
             "observation '%s': `columns { }` declares %d `: time` columns; exactly one is allowed"
             od.oname n_time)
           ~hint:"a stream has a single time axis" ()
       | 0, _, _ when (n_start = 1) <> (n_stop = 1) ->
         Diagnostics.error ctx.diags ~code:"E347" ~loc:od_loc
           ~message:(Printf.sprintf
             "observation '%s': `columns { }` declares %d `window_start` and \
              %d `window_stop` column(s) — a per-row period needs exactly one \
              of each" od.oname n_start n_stop)
           ~hint:"a period is two boundaries; declare both, or use a single \
                  `: time` column with a `covers = ...` line" ()
       | _ ->
         Diagnostics.error ctx.diags ~code:"E347" ~loc:od_loc
           ~message:(Printf.sprintf
             "observation '%s': `columns { }` declares more than one set of \
              temporal columns (%d `: time`, %d `window_start`, %d \
              `window_stop`)"
             od.oname n_time n_start n_stop)
           ~hint:"a stream places its rows in time exactly once: either a \
                  `: time` column, or a `window_start`/`window_stop` pair" ());
      (* the `~` LHS (scored) must be a declared value column *)
      let value_cols = List.filter_map (fun c ->
        match c.oc_role with ColValue _ -> Some c.oc_name | _ -> None) columns_v in
      if has_real_measurement && od.ocolumns <> None
         && not (List.mem meas_v.om_scored value_cols) then
        Diagnostics.error ctx.diags ~code:"E276" ~loc:od_loc
          ~message:(Printf.sprintf
            "observation '%s': the scored column '%s' (`%s ~ ...`) is not a declared value column"
            od.oname meas_v.om_scored meas_v.om_scored)
          ~hint:(Printf.sprintf
            "declare it in `columns { }`, e.g. `%s : count`" meas_v.om_scored) ();
      (* no dead value columns: every value column is the scored LHS or
         referenced by name on the `~` RHS *)
      let rhs_names =
        let rec names_of = function
          | EIdent (n, _) -> [n]
          | EIndex (n, items, _) -> n :: List.concat_map (function
              | IPosn e | INamed (_, e) | IStage e -> names_of e) items
          | EBinOp (_, a, b) -> names_of a @ names_of b
          | EUnOp (_, e) -> names_of e
          | ECond (p, a, b) -> names_of p @ names_of a @ names_of b
          | EFuncCall (_, args) -> List.concat_map (fun (_, e) -> names_of e) args
          | (ESum (_, _, _, e, _) | ESumStages (_, _, e, _)) -> names_of e
          | EList es -> List.concat_map names_of es
          | ERange (a, b) -> names_of a @ names_of b
          | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> []
        in
        List.concat_map (fun (_, e) -> names_of e) (likelihood_kwargs meas_v.om_lik)
      in
      if has_real_measurement && od.ocolumns <> None then
        List.iter (fun vc ->
          if vc <> meas_v.om_scored && not (List.mem vc rhs_names) then
            Diagnostics.error ctx.diags ~code:"E277" ~loc:od_loc
              ~message:(Printf.sprintf
                "observation '%s': value column '%s' is declared but never used \
                 (neither the scored outcome nor referenced in the likelihood)"
                od.oname vc)
              ~hint:"remove the dead column, or reference it in the `~` RHS" ()
        ) value_cols;
      (* `[p in dim]` ↔ `: dim` cross-check (§4.1). Every header index needs a
         `: dim` column; every `: dim` column needs a header index. *)
      let dim_cols = List.filter_map (fun c ->
        match c.oc_role with ColDim d -> Some d | _ -> None) columns_v in
      let header_dims = List.filter_map (function
        | IBind (_, d) -> Some d | _ -> None) od.oindices in
      if od.ocolumns <> None then begin
        List.iter (fun d ->
          if not (List.mem d dim_cols) then
            Diagnostics.error ctx.diags ~code:"E278" ~loc:od_loc
              ~message:(Printf.sprintf
                "observation '%s': header index `[_ in %s]` has no `%s : dim` column"
                od.oname d d)
              ~hint:(Printf.sprintf "declare `%s : dim` in `columns { }`" d) ()
        ) header_dims;
        List.iter (fun d ->
          if not (List.mem d header_dims) then
            Diagnostics.error ctx.diags ~code:"E278" ~loc:od_loc
              ~message:(Printf.sprintf
                "observation '%s': column `%s : dim` has no matching header index `[_ in %s]`"
                od.oname d d)
              ~hint:(Printf.sprintf
                "index the stream header, e.g. `%s[p in %s] { ... }`, or remove the column"
                od.oname d) ()
        ) dim_cols
      end;
      (* Stream-local flow bindings (`let x = incidence(...)`) must not shadow
         reserved names, stream columns, stream index binders, or global model
         declarations. Checked once per stream declaration. *)
      let header_vars = List.filter_map (function
        | IBind (v, _) | IConsec (v, _, _) -> Some v
        | IComp _ | IStages _ -> None) od.oindices in
      List.iter (fun (fl : obs_flow_let) ->
        let fl_loc = diag_loc_of_ast_ctx ctx fl.ofl_loc in
        let n = fl.ofl_name in
        if n = "projected" || n = "t" || n = "dt" || n = "pi" || n = "e" || n = "origin" then
          Diagnostics.error ctx.diags ~code:"E283" ~loc:fl_loc
            ~message:(Printf.sprintf
              "observation '%s': flow binding '%s' shadows reserved name '%s'"
              od.oname n n)
            ~hint:"choose a different name for the stream-local flow binding" ()
        else if List.exists (fun c -> c.oc_name = n) columns_v then
          Diagnostics.error ctx.diags ~code:"E279" ~loc:fl_loc
            ~message:(Printf.sprintf
              "observation '%s': flow binding '%s' collides with declared \
               observation column '%s'" od.oname n n)
            ~hint:"rename the flow binding so it does not collide with a column \
                   in `columns { }`" ()
        else if List.mem n header_vars then
          Diagnostics.error ctx.diags ~code:"E283" ~loc:fl_loc
            ~message:(Printf.sprintf
              "observation '%s': flow binding '%s' shadows stream index binder '%s'"
              od.oname n n)
            ~hint:"rename the flow binding or the stream index binder" ()
        else match declared_global_kind ctx n with
        | Some kind ->
          Diagnostics.error ctx.diags ~code:"E283" ~loc:fl_loc
            ~message:(Printf.sprintf
              "observation '%s': flow binding '%s' shadows the declared %s '%s'"
              od.oname n kind n)
            ~hint:"rename the stream-local flow binding so it does not shadow \
                   a model declaration" ()
        | None ->
          if List.exists (fun tr -> tr.trname = n) ctx.transitions then
            Diagnostics.error ctx.diags ~code:"E283" ~loc:fl_loc
              ~message:(Printf.sprintf
                "observation '%s': flow binding '%s' shadows the declared \
                 transition '%s'" od.oname n n)
              ~hint:"rename the stream-local flow binding so it does not shadow \
                     a transition name" ()
          else if Hashtbl.mem ctx.noise_tbl n then
            Diagnostics.error ctx.diags ~code:"E283" ~loc:fl_loc
              ~message:(Printf.sprintf
                "observation '%s': flow binding '%s' shadows the declared \
                 noise driver '%s'" od.oname n n)
              ~hint:"rename the stream-local flow binding so it does not shadow \
                     a noise driver" ()
          else if Hashtbl.mem ctx.expanded_comp_tbl n then
            Diagnostics.error ctx.diags ~code:"E283" ~loc:fl_loc
              ~message:(Printf.sprintf
                "observation '%s': flow binding '%s' shadows expanded \
                 compartment cell '%s'" od.oname n n)
              ~hint:"rename the stream-local flow binding so it does not shadow \
                     a compartment cell" ()
          else if is_expanded_indexed_param_name ctx n then
            Diagnostics.error ctx.diags ~code:"E283" ~loc:fl_loc
              ~message:(Printf.sprintf
                "observation '%s': flow binding '%s' shadows expanded \
                 parameter '%s'" od.oname n n)
              ~hint:"rename the stream-local flow binding so it does not shadow \
                     an expanded parameter" ()
      ) od.oflow_lets
    in
    let combos = cartesian_product ~loc:od_loc od.oindices ctx in
    (* If no indices, combos = [[]] — one iteration with empty env *)
    List.filter_map (fun env ->
    let t_start = sim_t_start ctx in
    let t_end = sim_t_end_baked ctx in
    let emit_schedule = match sched_v with
      | None -> None
      | Some (SchedEvery every) ->
        let step =
          Lower.cadence ctx ~what:"an emit schedule's `every`"
            ~context:("observation '" ^ od.oname ^ "'.every") ~field:"every" every in
        Some (Ir.ObsRegular { Ir.start = t_start; Ir.step; Ir.end_ = t_end })
      | Some (SchedAt ts) ->
        Some (Ir.ObsAtTimes
                (Lower.instant_list_const ctx ~what:"an emit time"
                   ~context:("observation '" ^ od.oname ^ "'.at") ts))
    in
    (* `projected = X` reads a compartment snapshot at observation time.
       If X is Erlang- or otherwise-stratified, the bare name has no concrete
       expansion — the user means "sum over all strata," matching how the
       same bare name in a rate expression expands to PopSum (see
       `resolve_ident_name`, §5.1 of the language spec). Emit CurrentPopSum
       when the base name is a declared compartment with >1 expansions. *)
    let prevalence_projection ?(items = []) ?(loc = od_loc) base idx_vals =
      (* A partial index names no cell. Without this check the mangled name
         (`I_child`) would reach the post-expansion unknown-compartment lookup
         and surface as `E503: unknown compartment referenced: 'I_child'`, an
         identifier the user never wrote, with the caret on the `observations {`
         header. [partial_index_error] reports E287 at the index, as the rate
         path does for the same mistake. `items` is empty on the bare-name
         arms, where a partial index is not representable. *)
      if partial_index_error ctx env ~loc ~base ~items then
        Ir.DerivedExpr (Ir.Const 0.0)
      else
      let concrete = if idx_vals = [] then base
        else String.concat "_" (base :: idx_vals) in
      if Hashtbl.mem ctx.expanded_comp_tbl concrete then
        Ir.CurrentPop concrete
      else if idx_vals = [] && Hashtbl.mem ctx.comp_tbl base then
        (* Bare stratified compartment — sum over all strata. *)
        let expansions = expand_compartment_name ctx base in
        (match expansions with
         | [single] -> Ir.CurrentPop single
         | many     -> Ir.CurrentPopSum many)
      else
        Ir.CurrentPop concrete  (* Unknown: post-expansion `Validate` reports it (E503). *)
    in
    (* Whether the only expansion of transition [base] is the stage copies the
       `via` lowering made: it was declared with no index and one destination.
       A bare reference to it names one declared flow, so reading every stage
       copy pools no population stratum and E280 does not apply. *)
    let stages_only base =
      match List.find_opt (fun tr -> tr.trname = base) ctx.transitions with
      | Some tr ->
        stage_expansion ctx base <> None && declared_binders ctx tr = []
        && (match tr.trdst with DstSum _ -> true | DstBranch _ -> false)
      | None -> false
    in
    let flow_projection = function
      | [ single ] -> Ir.CumulativeFlow single
      | many       -> Ir.CumulativeFlowSum many
    in
    (* `incidence(X)` with a bare (un-indexed) transition name. If X is a
       stratified transition family, the user means "sum over all strata,"
       symmetric to a bare stratified compartment name (§25.4).
       Emit CumulativeFlowSum over the expanded transition names when the
       family has >1 member; CumulativeFlow for the single/unstratified case.
       An unknown name falls through to CumulativeFlow so post-expansion
       Validate emits the clean E507 (unknown transition). *)
    let incidence_projection ?(loc = od_loc) base =
      match expand_transition_name ctx base with
      | None         -> Ir.CumulativeFlow base
      | Some []      -> Ir.CumulativeFlow base
      | Some [single] -> Ir.CumulativeFlow single
      | Some many when stages_only base -> Ir.CumulativeFlowSum many
      | Some many    ->
        (* The strata of the family as declared: the stage copies of a
           transition expanded per stage are one stratum. *)
        let n_strata = match stage_expansion ctx base with
          | Some r -> List.length many / List.length r.res_stage_levels
          | None -> List.length many in
        (* Cross-strata aggregation rule (E280, spec §12.1). A bare incidence
           projection over a stratified transition family sums all its strata,
           and that decision must be explicit, whether or not the stream is
           indexed. An indexed stream does not route a bare family through the
           `EIndex` branch: only `incidence(tr[p])` does. So on
           `cases[p in patch] { projected = incidence(infection) }` every row
           reaches this arm and would be scored against the pooled total. The
           explicit `sum(p in dim, ...)` forms parse as ESum and resolve
           through `ProjDerived`, never here. *)
        if od.oindices <> [] then begin
          (* The family's own binders, in declared order. *)
          let fam = match List.find_opt (fun tr -> tr.trname = base)
                            ctx.transitions with
            | Some tr -> List.filter_map
                           (function IBind (v, d) -> Some (v, d) | _ -> None)
                           (declared_binders ctx tr)
            | None -> [] in
          let stream = List.filter_map (function
              | IBind (v, d) | IConsec (v, _, d) -> Some (v, d)
              | IComp _ | IStages _ -> None) od.oindices in
          let stream_vars = List.map fst stream in
          (* A sum variable may not reuse a stream binder's name (E283). *)
          let rec fresh v = if List.mem v stream_vars then fresh (v ^ "2") else v in
          (* Each family axis is either indexed by the stream's binder over the
             same dimension, or summed under a fresh variable. *)
          let render axes =
            let idx = String.concat ", " (List.map (fun (v, _, _) -> v) axes) in
            List.fold_right
              (fun (v, d, summed) inner ->
                 if summed then Printf.sprintf "sum(%s in %s, %s)" v d inner
                 else inner)
              axes (Printf.sprintf "incidence(%s[%s])" base idx) in
          let per_row = render (List.map (fun (fv, d) ->
              match List.find_opt (fun (_, sd) -> sd = d) stream with
              | Some (sv, _) -> (sv, d, false)
              | None -> (fresh fv, d, true)) fam) in
          let pooled = render (List.map (fun (fv, d) -> (fresh fv, d, true)) fam) in
          let shared = List.exists (fun (_, d) ->
              List.exists (fun (_, sd) -> sd = d) stream) fam in
          Diagnostics.error ctx.diags
            ~code:"E280"
            ~loc
            ~message:(Printf.sprintf
              "observation '%s' is indexed by %s, but `incidence(%s)` names no \
               stratum of '%s' — every row would be scored against the sum of \
               all %d strata"
              od.oname
              (String.concat ", " (List.map snd stream))
              base base n_strata)
            ~hint:(if shared then Printf.sprintf
              "index the family by the stream's binder, so each row reads its \
               own stratum:\n\
              \      projected = %s\n\
              \  if every row really is compared to the pooled total, write \
                 the sum out:\n\
              \      projected = %s"
              per_row pooled
            else Printf.sprintf
              "the stream is indexed by no dimension of '%s', so no binder can \
               pick a stratum; if every row really is compared to the pooled \
               total, write the sum out:\n\
              \      projected = %s"
              base pooled)
            ()
        end else begin
          (* Build the suggested forms from the transition's own binders, so the
             hint names the real dimensions rather than a `<dim>` placeholder.
             `incidence(...)` is head-position sugar, not an expression function
             (`rho * sum(a in age, incidence(tr[a]))` is E100 "undeclared
             function"), so the reporting rate goes in the likelihood, not in
             the projection: the hint must show forms that compile. *)
          let binders = match List.find_opt (fun tr -> tr.trname = base)
                                ctx.transitions with
            | Some tr -> List.filter_map
                           (function IBind (v, d) -> Some (v, d) | _ -> None)
                           (declared_binders ctx tr)
            | None -> [] in
          let binders = if binders = [] then [("p", "<dim>")] else binders in
          let idx = String.concat ", " (List.map fst binders) in
          (* Nested sums, outermost first: sum(a in age, sum(p in patch, …)). *)
          let summed =
            List.fold_right
              (fun (v, d) inner -> Printf.sprintf "sum(%s in %s, %s)" v d inner)
              binders
              (Printf.sprintf "incidence(%s[%s])" base idx) in
          let stream_hdr = String.concat ", "
              (List.map (fun (v, d) -> Printf.sprintf "%s in %s" v d) binders) in
          let dim_cols = String.concat ""
              (List.map (fun (_, d) -> Printf.sprintf "%s : dim, " d) binders) in
          let rate_idx = String.concat ", " (List.map fst binders) in
          Diagnostics.error ctx.diags
            ~code:"E280"
            ~loc:od_loc
            ~message:(Printf.sprintf
              "observation '%s' is un-indexed, but `incidence(%s)` would silently \
               sum all %d strata of '%s' and apply reporting uniformly"
              od.oname base n_strata base)
            ~hint:(Printf.sprintf
              "pooling across %s is a modelling decision, so state it. Either:\n\
              \  • one pooled column, one reporting rate — sum the per-stratum \
                 flows, then apply `rho` in the likelihood:\n\
              \      projected = %s\n\
              \      %s ~ ...(mean = rho * projected)\n\
              \  • one row per stratum, its own reporting rate — index the stream:\n\
              \      %s[%s] {\n\
              \        columns   { time : time, %s%s : count }\n\
              \        projected = incidence(%s[%s])\n\
              \        %s ~ ...(mean = rho[%s] * projected)\n\
              \      }"
              (String.concat ", " (List.map snd binders))
              summed od.oname
              od.oname stream_hdr
              dim_cols od.oname
              base idx
              od.oname rate_idx)
            ()
        end;
        Ir.CumulativeFlowSum many
    in
    (* Explicit cross-strata incidence aggregation (spec §12.1):
       `sum(a in dim, incidence(tr[a]))` is the pooled-column form the
       aggregation check (E280) directs the modeller to. It lowers to a
       CumulativeFlowSum over the per-level transitions, the value a bare
       `incidence(tr)` would denote, stated explicitly.

       Every `sum(...)` wrapper is peeled, recursively: a family stratified
       over k dimensions needs k nested sums. Peeling one level would leave the
       inner `sum` where an `EFuncCall` is expected, so the projection would
       fall through to the generic expression resolver, where `incidence` is
       head-position sugar rather than a declared function, giving E100; on a
       multi-dimensional family E280's own suggested form would not compile.

       `where` guards prune the domain exactly as `resolve_expr`'s ESum arm does
       (dim_values filtered through eval_guard). Enumerating every level and
       ignoring the guard would silently pool the strata the modeller had
       excluded.

       Returns None for anything that is not an incidence aggregation, which
       falls through to the generic DerivedExpr resolver unchanged. *)
    let rec flow_terms e local_env =
        match e with
        | ESum (v, d, guard_opt, body, sum_loc) ->
          (* An undeclared sum axis (E263). This walk resolves `sum(...)` itself
             and never calls [resolve_expr], so the check in [resolve_expr]'s
             ESum arm does not cover it, and an undeclared axis here is the most
             damaging place for it to go unreported. It yields `Some []`, which
             the caller lowers to
             `DerivedExpr (Const 0.0)`: a projection that is a literal zero,
             indistinguishable in the IR from a legitimate empty restricted
             sum, so a fit scores every observation against an expected count
             of zero.

                 sum(b in age, incidence(infection[b]))
                   → cumulative_flow_sum ["infection_child"; "infection_adult"]
                 sum(b in aeg, incidence(infection[b]))
                   → derived_expr {const 0.0}

             Same code, message, hint and span as the [resolve_expr] arm, so if
             both ever fire for one typo they collapse under `Diagnostics`'
             sort_uniq. Resolution continues (returning the empty domain) so a
             single pass still surfaces any other errors; the diagnostic blocks
             compilation at exit. *)
          let vals = match dim_values ctx d with
            | Some vs -> vs
            | None ->
              Diagnostics.error ctx.diags
                ~code:"E263" ~loc:(diag_loc_of_ast_ctx ctx sum_loc)
                ~message:(Printf.sprintf "'%s' is not a declared dimension" d)
                ~hint:(Printf.sprintf
                  "declare it in `dimensions { %s = [...] }`, or correct the \
                   name — declared dimensions: %s"
                  d
                  (match Domain_registry.names ctx.domains with
                   | [] -> "(none)"
                   | ds -> String.concat ", " ds))
                ();
              []
          in
          let vals = match guard_opt with
            | None   -> vals
            | Some g -> List.filter
                          (fun vv -> eval_guard ctx ((v, vv) :: local_env) g) vals in
          List.fold_right (fun vv acc ->
            match acc, flow_terms body ((v, vv) :: local_env) with
            | Some rest, Some fs -> Some (fs @ rest)
            | _ -> None) vals (Some [])
        (* `incidence(a) + incidence(b)`: two flows reported as one column. The
           concatenated flow list lowers to `CumulativeFlowSum`. A weighted
           term (`rho * incidence(a)`) has no IR form and is refused by
           [incidence_misuse] below. *)
        | EBinOp (Add, l, r) ->
          (match flow_terms l local_env, flow_terms r local_env with
           | Some ls, Some rs -> Some (ls @ rs)
           | _ -> None)
        | EFuncCall ("incidence", iargs) ->
          (match List.filter_map
                   (fun (k, e) -> if k = "" then Some e else None) iargs with
           | [ EIndex (tr, idxs, _) ] ->
             let idxs = resolve_index_order ctx ~loc:Diagnostics.no_loc
                          ~what:(Printf.sprintf "transition '%s'" tr)
                          ~dims:(transition_dims ctx tr) idxs in
             Some (flow_members ctx ~tname:tr
                     (String.concat "_"
                        (tr :: List.map (index_item_to_str local_env) idxs)))
           (* A bare transition name is admissible only when it names one flow.
              A stratified family reached bare would silently pool its strata —
              the very thing E280 exists to refuse — so it is left to
              [incidence_misuse], which names both explicit spellings. *)
           | [ EIdent (tr, _) ] ->
             (match expand_transition_name ctx tr with
              | None | Some []  -> Some [ tr ]
              | Some [ single ] -> Some [ single ]
              | Some many when stages_only tr -> Some many
              | Some _          -> None)
           | _ -> None)
        | _ -> None
    in
    let explicit_incidence_sum top =
      match top with
      | ESum _ | ESumStages _ | EBinOp (Add, _, _) -> flow_terms top env
      | _ -> None
    in
    (* One side of a ratio of flows: anything the walker
       above accepts, including a bare `incidence(tr)`, which
       [explicit_incidence_sum]'s top dispatch leaves to the `EFuncCall` arm
       because on its own it lowers to `CumulativeFlow` rather than a sum. *)
    let flow_side_in local_env e =
      match e with
      | ESum _ | ESumStages _ | EBinOp (Add, _, _) | EFuncCall ("incidence", _) ->
        flow_terms e local_env
      | _ -> None
    in
    let flow_side e = flow_side_in env e in
    (* Does this expression mention `incidence` anywhere? Used to tell a
       near-miss apart from an ordinary state expression: `incidence` is not a
       declared function, so anything mentioning it that [explicit_incidence_sum]
       could not resolve would otherwise reach `resolve_expr` and surface as
       `E100: undeclared function 'incidence'` — whose hint tells the reader to
       declare it in `forcing { }`, which is not a thing that works. *)
    let rec mentions_incidence = function
      | EFuncCall ("incidence", _) -> true
      | EFuncCall (_, args)   -> List.exists (fun (_, e) -> mentions_incidence e) args
      | EBinOp (_, l, r)      -> mentions_incidence l || mentions_incidence r
      | EUnOp (_, e)          -> mentions_incidence e
      | ECond (p, t, f)       -> mentions_incidence p || mentions_incidence t
                                 || mentions_incidence f
      | (ESum (_, _, _, b, _) | ESumStages (_, _, b, _))  -> mentions_incidence b
      | EList es              -> List.exists mentions_incidence es
      | ERange (a, b)         -> mentions_incidence a || mentions_incidence b
      | _                     -> false
    in
    (* Set at [incidence_misuse]'s one emit site, read by [lower_covers]: the
       projection it returns is a placeholder, not the modeler's expression, so
       nothing downstream may classify the stream from it. A `ref`
       rather than a re-test of the same condition, so the flag cannot drift
       from the diagnostic it stands for. *)
    let projection_refused = ref false in
    (* An expression that mentions `incidence` but is not a unit-weighted sum of
       flows. Names what is supported and both workarounds, rather than letting
       it fall through to E100. *)
    let incidence_misuse e =
      Diagnostics.error ctx.diags ~code:"E341" ~loc:od_loc
        ~message:(Printf.sprintf
          "observation '%s': `incidence(...)` here is not a sum of flows, nor \
           a ratio of two such sums. A projection may add incidence terms \
           (`incidence(a) + incidence(b)`), sum a family \
           (`sum(p in patch, incidence(tr[p]))`), or divide one such sum by \
           another (`incidence(a) / (incidence(a) + incidence(b))`, the \
           fraction of the window's events that were of kind `a`); it may not \
           weight a term, subtract one, mix a flow with a state read, divide \
           by a constant or a state, or divide twice"
          od.oname)
        ~hint:"bind each accumulated flow with a stream-local `let` and combine \
               them in `projected` or the likelihood — e.g.:\n\
              \      let a = incidence(tr_a)\n\
              \      let b = incidence(tr_b)\n\
              \      projected = (a + tau * p0) / (a + b + tau)\n\
              \  or, for a single reporting rate on one flow sum, put the \
                 coefficient in the likelihood (`cases ~ poisson(rate = rho * \
                 projected)`); index a stratified family (`incidence(tr[p])`) \
                 or sum it explicitly"
        ();
      ignore e;
      projection_refused := true;
      Ir.DerivedExpr (Ir.Const 0.0)
    in
    (* A union of flows must be disjoint (E342): each event is counted once.
       The check runs on concrete transition names, after `resolve_index_order`
       has normalized named indices to declared order and `index_item_to_str`
       has substituted the stream's binder, because that is where two
       different-looking terms become one transition:

         · `die[patch = north, age = child]` and `die[child, north]` normalize
           to the same `die_child_north`;
         · inside `cases[a in age]`, `incidence(die[a]) + incidence(die[child])`
           collides on the child row only; the adult row is correct, so half
           the series looks fine.

       A syntactic check on what the modeller wrote cannot see either.

       A state expression keeps multiplicity: `I[child] + I[child]` is identical
       source text, visibly deliberate, and doubling a stock is expressible
       arithmetic. A flow is not
       a value in the expression language — it is accumulated over the reporting
       window — so a repeated flow in a unit-weighted union has no reading other
       than a mistake. The boundary is: state expressions keep multiplicity,
       flow unions must be disjoint. *)
    let check_flows_disjoint (flows : string list) =
      let seen = Hashtbl.create 8 in
      let dup = List.fold_left (fun acc f ->
        match acc with
        | Some _ -> acc
        | None -> if Hashtbl.mem seen f then Some f
                  else (Hashtbl.add seen f (); None)) None flows in
      match dup with
      | None -> ()
      | Some f ->
        Diagnostics.error ctx.diags ~code:"E342" ~loc:od_loc
          ~message:(Printf.sprintf
            "observation '%s': the projected flow union names '%s' twice, so \
             every event on that transition would be counted twice"
            od.oname f)
          ~hint:"a union of flows must be disjoint — each event is counted \
                 once. Two terms that look different can be the same \
                 transition after the stream's binder is substituted and named \
                 indices are normalized (inside `cases[a in age]`, `die[a]` and \
                 `die[child]` are one flow on the child row). Drop one term, or \
                 index the second by the stream's binder"
          ()
    in
    (* A projection that divides transition rates, `mu_c * I / (mu_c * I + mu_f
       * H)`, compiles as a state expression read at the row's instant, and it
       is the spelling a modeller reaches for once E341 refuses the flows. It
       is a different quantity from the window fraction the data measures, and
       nothing at fit time would say so; this check reports it (E352). The
       comparison is structural equality of the lowered expressions: each
       additive term on either side of the division against every lowered
       transition's rate, both produced by [resolve_expr] before constant
       folding and LICM run. A match means the term is a transition's rate, so
       there is no false positive; a rate written differently in the two places
       is not matched, which is the documented residue. `prevalence(of =
       <expr>, among = <expr>)` is the
       explicit instant spelling and takes its own arm below, so it never
       reaches this check. *)
    let rec additive_terms (e : Ir.expr) : Ir.expr list =
      match e with
      | Ir.BinOp { op = Ir.Add; left; right } ->
        additive_terms left @ additive_terms right
      | Ir.Reduce terms -> List.concat_map additive_terms terms
      | e -> [e]
    in
    let rate_of_term (t : Ir.expr) : string option =
      Option.map (fun (tr : Ir.transition) -> tr.Ir.name)
        (List.find_opt (fun (tr : Ir.transition) -> tr.Ir.rate = t) transitions)
    in
    let check_rate_ratio (resolved : Ir.expr) : unit =
      match resolved with
      | Ir.BinOp { op = Ir.Div; left; right } ->
        let classify side =
          List.map (fun t -> (t, rate_of_term t)) (additive_terms side) in
        let num = classify left and den = classify right in
        let matched =
          List.sort_uniq compare
            (List.filter_map (fun (t, r) ->
               Option.map (fun r -> (Pp_expr.to_string t, r)) r) (num @ den)) in
        if matched <> [] then begin
          let flows side =
            let terms =
              List.map (fun (t, r) -> match r with
                | Some name -> Printf.sprintf "incidence(%s)" name
                | None -> Printf.sprintf "<%s>" (Pp_expr.to_string t)) side in
            match terms with
            | [one] -> one
            | many -> "(" ^ String.concat " + " many ^ ")" in
          let unmatched =
            List.sort_uniq compare
              (List.filter_map (fun (t, r) ->
                 if r = None then Some (Pp_expr.to_string t) else None)
                 (num @ den)) in
          let rates =
            String.concat ", "
              (List.map (fun (t, name) ->
                 Printf.sprintf "`%s` is the rate of `%s`" t name) matched) in
          let unmatched_note = match unmatched with
            | [] -> ""
            | us ->
              Printf.sprintf
                "\n  the term(s) %s match no transition's rate, so there is no \
                 flow to accumulate for them: give each a transition of its \
                 own (an import `bg_deaths : --> Dc @ iota` accumulates as \
                 `incidence(bg_deaths)`), or drop it if it only guarded \
                 against a zero denominator — a window with no denominator \
                 events is scored as `NaN` (an `n = 0` row scores 0, an \
                 `n > 0` row is refused), not divided by zero"
                (String.concat ", " (List.map (Printf.sprintf "`%s`") us)) in
          Diagnostics.error ctx.diags ~code:"E352" ~loc:od_loc
            ~message:(Printf.sprintf
              "observation '%s': `projected` divides transition rates — %s — \
               so it is read at the row's instant, not accumulated over its \
               window"
              od.oname rates)
            ~hint:(Printf.sprintf
              "if the column is the fraction of the window's events, write \
               the flows and declare `covers`:\n\
              \      projected = %s / %s\n\
              \  if you mean the instantaneous ratio of hazards, say so:\n\
              \      projected = prevalence(of = %s, among = %s)%s"
              (flows num) (flows den) (Pp_expr.to_string left)
              (Pp_expr.to_string right) unmatched_note)
            ()
        end
      | _ -> ()
    in
    (* A derived (state) projection: resolve it, then refuse the rate-ratio
       shape. Used at every site that lowers to [DerivedExpr] from the
       modeller's own expression, so a let-bound spelling is checked too. *)
    let derived e =
      let resolved = resolve_expr ctx env e in
      check_rate_ratio resolved;
      Ir.DerivedExpr resolved
    in
    let projection =
      if has_flow_lets then begin
        (* Stream-local accumulated flow bindings (`let x = incidence(...)`).
           Each binding's RHS must be a unit-weighted sum of `incidence(...)`
           terms (or a single `incidence(...)`), optionally indexed (`let
           inc[a in age] = incidence(infection[a])`). *)
        let seen_bnames = Hashtbl.create 8 in
        let col_names = List.map (fun c -> c.oc_name) columns_v in
        let expanded_bindings =
          List.concat_map (fun (fl : obs_flow_let) ->
            let fl_loc = diag_loc_of_ast_ctx ctx fl.ofl_loc in
            let fl_combos = cartesian_product ~loc:fl_loc fl.ofl_indices ctx in
            List.filter_map (fun fl_sub_env ->
              let fl_env = fl_sub_env @ env in
              let parts = name_parts_from_bindings fl.ofl_indices fl_sub_env in
              let bname =
                if parts = [] then fl.ofl_name
                else fl.ofl_name ^ "_" ^ String.concat "_" parts
              in
              if Hashtbl.mem seen_bnames bname then begin
                Diagnostics.error ctx.diags ~code:"E279" ~loc:fl_loc
                  ~message:(Printf.sprintf
                    "observation '%s': duplicate expanded flow binding name '%s'"
                    od.oname bname)
                  ~hint:"rename one of the flow bindings so their expanded \
                         names do not collide" ();
                projection_refused := true;
                None
              end else begin
                Hashtbl.add seen_bnames bname ();
                if fl.ofl_indices <> [] && (
                  List.mem bname col_names
                  || Hashtbl.mem ctx.expanded_comp_tbl bname
                  || is_expanded_indexed_param_name ctx bname
                  || declared_global_kind ctx bname <> None
                  || List.exists (fun tr -> tr.trname = bname) ctx.transitions
                  || Hashtbl.mem ctx.noise_tbl bname)
                then
                  Diagnostics.error ctx.diags ~code:"E279" ~loc:fl_loc
                    ~message:(Printf.sprintf
                      "observation '%s': expanded flow binding '%s' collides \
                       with a model or column name" od.oname bname)
                    ~hint:"rename the indexed flow binding so its expanded \
                           names do not collide" ();
                match flow_side_in fl_env fl.ofl_body with
                | Some (_ :: _ as flows) ->
                  check_flows_disjoint flows;
                  Some { Ir.ofb_name = bname; Ir.ofb_flows = flows }
                | Some [] ->
                  Diagnostics.error ctx.diags ~code:"E351" ~loc:fl_loc
                    ~message:(Printf.sprintf
                      "observation '%s': flow binding '%s' names no flow after \
                       its `where` guard pruned every level"
                      od.oname bname)
                    ~hint:"each flow binding must accumulate at least one flow \
                           — widen or drop the guard, or index the family to a \
                           cell that exists" ();
                  projection_refused := true;
                  None
                | None ->
                  (* Bare stratified `incidence(tr)` inside a flow-let: emit
                     the specific E280 hint rather than generic E341. *)
                  (match fl.ofl_body with
                   | EFuncCall ("incidence", [ ("", EIdent (tr, tr_l)) ])
                     when (match expand_transition_name ctx tr with
                           | Some (_ :: _ :: _) when not (stages_only tr) -> true
                           | _ -> false) ->
                     ignore (incidence_projection ~loc:(diag_loc_of_ast_ctx ctx tr_l) tr)
                   | _ ->
                     Diagnostics.error ctx.diags ~code:"E341" ~loc:fl_loc
                       ~message:(Printf.sprintf
                         "observation '%s': flow binding '%s' must be an \
                          `incidence(...)` term or a unit-weighted sum of them"
                         od.oname bname)
                       ~hint:"bind each accumulated flow with `let x = \
                              incidence(tr)` or `let x = incidence(a) + \
                              incidence(b)` (or `sum(k in dim, \
                              incidence(tr[k]))`), then combine the bound \
                              names in `projected` or the likelihood" ());
                  projection_refused := true;
                  None
              end
            ) fl_combos
          ) od.oflow_lets
        in
        let indexed_bnames =
          List.filter_map (fun (fl : obs_flow_let) ->
            if fl.ofl_indices <> [] then
              Some (fl.ofl_name, dims_of_index_bindings fl.ofl_indices)
            else None) od.oflow_lets
        in
        ctx.obs_flow_bindings <- List.map (fun (b : Ir.obs_flow_binding) -> b.ofb_name) expanded_bindings;
        ctx.obs_indexed_flow_bindings <- indexed_bnames;
        let proj_expr_opt = match proj_opt with
          | None -> None
          | Some (ProjDerived e) when mentions_incidence e ->
            Diagnostics.error ctx.diags ~code:"E341" ~loc:od_loc
              ~message:(Printf.sprintf
                "observation '%s': `projected` cannot call `incidence(...)` \
                 directly when stream-local `let` flow bindings are declared"
                od.oname)
              ~hint:"bind every accumulated flow with `let <name> = \
                     incidence(...)` and combine the bound names in `projected`" ();
            projection_refused := true;
            None
          | Some (ProjDerived e) when Option.is_some (first_prevalence_call e) ->
            projection_refused := true;
            None
          | Some (ProjDerived e) ->
            let resolved = resolve_expr ctx env e in
            check_rate_ratio resolved;
            Some resolved
          | Some (ProjIncidence _) ->
            Diagnostics.error ctx.diags ~code:"E341" ~loc:od_loc
              ~message:(Printf.sprintf
                "observation '%s': `projected` cannot use bare `incidence(...)` \
                 when stream-local `let` flow bindings are declared"
                od.oname)
              ~hint:"bind every accumulated flow with `let <name> = \
                     incidence(...)` and combine the bound names in `projected`" ();
            projection_refused := true;
            None
        in
        if expanded_bindings = [] then begin
          projection_refused := true;
          Ir.DerivedExpr (Ir.Const 0.0)
        end else
          Ir.FlowBindings { bindings = expanded_bindings; projected = proj_expr_opt }
      end else
      let proj_v = match proj_opt with
        | Some p -> p
        | None -> ProjIncidence (od.oname, [])
      in
      match proj_v with
      | ProjIncidence (name, idxs) ->
        let idx_vals = List.map (index_item_to_str env) idxs in
        let concrete = if idx_vals = [] then name
          else String.concat "_" (name :: idx_vals) in
        flow_projection (flow_members ctx ~tname:name concrete)
      | ProjDerived (EFuncCall ("incidence", args)) ->
        (* `incidence(...)` names exactly one flow. Every positional argument
           is collected and exactly one accepted: reading only the first would
           compile `incidence(die_community, die_facility)` with no diagnostic
           to `CumulativeFlow "die_community"`, and a fit would score a
           likelihood against half its death stream. The multi-argument form is
           refused (E203), not reinterpreted as a sum; a union of flows is
           written with `+`. *)
        let positional =
          List.filter_map (fun (k, e) -> if k = "" then Some e else None) args in
        (* Render an argument the way the modeller wrote it, so the diagnostics
           below name the flows rather than describing them. *)
        let arg_src = function
          | EIdent (n, _) -> n
          | EIndex (n, idxs, _) ->
            Printf.sprintf "%s[%s]" n
              (String.concat ", " (List.map (index_item_to_str env) idxs))
          | _ -> "<expression>" in
        (* A named argument carries its own span; anything else falls back to
           the observation declaration's. *)
        let arg_loc = function
          | EIdent (_, l) | EIndex (_, _, l) -> diag_loc_of_ast_ctx ctx l
          | _ -> od_loc in
        (* `incidence` accepts no keyword arguments, and the arity check below
           counts only positionals, so without this check
           `incidence(recovery, foo = 1)` would pass with the keyword
           unexamined: a construct that looks like it configures something and
           configures nothing. Refused (E251) before the arity match, so the
           diagnostic names the keyword rather than blaming the flow count, and
           points at the keyword's own argument rather than the
           `observations {` header. *)
        List.iter (fun (k, e) ->
          if k <> "" then
            Diagnostics.error ctx.diags ~code:"E251" ~loc:(arg_loc e)
              ~message:(Printf.sprintf
                "observation '%s': `incidence(...)` has no argument '%s'"
                od.oname k)
              ~hint:"`incidence(...)` takes one transition and nothing else — \
                     a cell is written `incidence(recovery[child])`, and a \
                     reporting fraction belongs in the likelihood \
                     (`mean = rho * projected`)"
              ()) args;
        (match positional with
         | [ EIdent (n, l) ]    ->
           incidence_projection ~loc:(diag_loc_of_ast_ctx ctx l) n
         | [ EIndex (n, idxs, _) ] ->
           let idxs = resolve_index_order ctx ~loc:od_loc
                        ~what:(Printf.sprintf "transition '%s'" n)
                        ~dims:(transition_dims ctx n) idxs in
           flow_projection
             (flow_members ctx ~tname:n
                (String.concat "_" (n :: List.map (index_item_to_str env) idxs)))
         | [] ->
           (* Without this E250 the projection would keep the sentinel name
              `"?"` and surface downstream as `E507: unknown transition
              referenced in observation: '?'`, keyed to the `observations {`
              header: a diagnostic naming nothing the modeller wrote. *)
           Diagnostics.error ctx.diags ~code:"E250" ~loc:od_loc
             ~message:(Printf.sprintf
               "observation '%s': `incidence(...)` needs a transition to project"
               od.oname)
             ~hint:"give it a transition (`incidence(recovery)`), a cell \
                    (`incidence(recovery[child])`), or an explicit \
                    cross-stratum sum (`sum(a in age, incidence(recovery[a]))`)"
             ();
           Ir.DerivedExpr (Ir.Const 0.0)
         | (first :: rest) when rest <> [] ->
           let named = List.map arg_src (first :: rest) in
           Diagnostics.error ctx.diags ~code:"E203" ~loc:(arg_loc first)
             ~message:(Printf.sprintf
               "observation '%s': `incidence(...)` projects exactly one flow, \
                but %d were given (%s) — only '%s' would be observed, and %s \
                would go unobserved"
               od.oname (List.length named) (String.concat ", " named)
               (arg_src first)
               (String.concat ", " (List.map (fun e -> "'" ^ arg_src e ^ "'") rest)))
             ~hint:(Printf.sprintf
               "`incidence(...)` takes ONE flow, but adding incidence terms \
                IS supported — write the union with `+`:\n\
               \      projected = incidence(%s) + incidence(%s)\n\
               \  • if these are strata of ONE transition family, the family \
                  sum says so more directly:\n\
               \      projected = sum(a in <dim>, incidence(<family>[a]))\n\
               \  • the union must be DISJOINT — naming one flow twice counts \
                  its events twice, and is E342.\n\
               \  • a per-stratum WEIGHT inside the projection \
                  (`rho[a] * incidence(tr[a])`) is not supported yet (E341); \
                  put a single reporting rate in the likelihood instead \
                  (`cases ~ poisson(rate = rho * projected)`).\n\
               \  • do NOT write the rates out longhand \
                  (`projected = <rate expr>`). It compiles, and it is a \
                  DIFFERENT quantity — evaluated at an instant rather than \
                  accumulated over the window — so the likelihood is silently \
                  wrong by roughly the window length."
               (arg_src first) (arg_src (List.hd rest)))
             ();
           Ir.DerivedExpr (Ir.Const 0.0)
         | _ -> Ir.CumulativeFlow "?")
      | ProjDerived (EFuncCall ("prevalence", args)) ->
        (* `prevalence(of = X, among = Y)` is `X / Y`, with the same resolution
           and so the same IR, plus the checks plain division does not get
           (spec §12.1). Every refused
           shape was reported by [check_observation_surface], which runs the
           same classifier on the surface AST; here it only leaves the
           placeholder, flagged so nothing downstream classifies the stream
           from it. *)
        let refused () = projection_refused := true; Ir.DerivedExpr (Ir.Const 0.0) in
        (match classify_prevalence_call args with
         | Prev_removed _ | Prev_malformed _ -> refused ()
         | Prev_proportion { of_; among }
           when reads_flow ctx of_ || reads_flow ctx among -> refused ()
         | Prev_proportion { of_; among } ->
           let resolved = resolve_expr ctx env (EBinOp (Div, of_, among)) in
           (* The subset check (E357): every cell the numerator reads must be
              one the denominator reads. Vacuous when the denominator reads no
              cell — a parameter, a constant or a table is a legitimate
              denominator. Set-based, so it does not bound the ratio by one
              (`of = I[child] + I[child]` passes), and an explicit cell
              enumeration in `among` defeats it (spec §12.1). Evaluated per
              stream row, reported once per site. *)
           (match resolved with
            | Ir.BinOp { op = Ir.Div; left; right } ->
              let num = ir_cells ctx left and den = ir_cells ctx right in
              if den <> [] then begin
                let outside = List.filter (fun c -> not (List.mem c den)) num in
                let site = match first_name_loc of_ with
                  | Some l -> l | None -> od.oloc in
                note_site_check ctx ~loc:site
                  (Proportion_outside { stream = od.oname })
                  ~hit:(outside <> []) ~found:outside env
              end
            | _ -> ());
           Ir.DerivedExpr resolved)
      | ProjDerived (EIdent (name, _) as e) ->
        (* Disambiguate: let-binding, compartment (prevalence), or
           transition (flow)? A let-bound bare identifier (e.g.
           `projected = I_total` with `let I_total = I_child + I_adult`)
           must inline the let body via the canonical resolver, not fall
           through to `CumulativeFlow "I_total"` — that name is neither a
           transition nor a compartment, so it would E507. *)
        if Hashtbl.mem ctx.let_tbl name || Hashtbl.mem ctx.derived_tbl name then
          derived e
        else if Hashtbl.mem ctx.expanded_comp_tbl name then
          Ir.CurrentPop name
        else if Hashtbl.mem ctx.comp_tbl name then
          prevalence_projection name []
        else if stages_only name then
          flow_projection (flow_members ctx ~tname:name name)
        else
          Ir.CumulativeFlow name
      | ProjDerived (EIndex (name, idxs, idx_l) as e) ->
        (* This arm is polymorphic — `name` may be a let family, an
           expanded compartment, a compartment, or a transition, and the
           dispatch happens below. The dimension lookup has to follow the same
           order, or a named index would be ordered against the wrong object's
           dimensions. *)
        let idxs =
          let dims =
            match Hashtbl.find_opt ctx.let_tbl name with
            | Some lb when lb.lindices <> [] -> dims_of_index_bindings lb.lindices
            | _ ->
              if Hashtbl.mem ctx.comp_tbl name then comp_dims ctx name
              else transition_dims ctx name
          in
          resolve_index_order ctx ~loc:(diag_loc_of_ast_ctx ctx idx_l)
            ~what:(Printf.sprintf "'%s'" name) ~dims idxs
        in
        let idx_vals = List.map (index_item_to_str env) idxs in
        let concrete = String.concat "_" (name :: idx_vals) in
        (* An indexed let-family reference (e.g. `projected = m[v]` with
           `let m[v in village] = …`) must inline the let body via the
           canonical resolver — symmetric to the bare-`EIdent` arm above.
           let_tbl is keyed by base name; without this check an indexed let
           ref falls through to `CumulativeFlow` and E507s as if it named a
           transition. *)
        if Hashtbl.mem ctx.let_tbl name || Hashtbl.mem ctx.derived_tbl name then
          derived e
        else if Hashtbl.mem ctx.expanded_comp_tbl concrete then
          Ir.CurrentPop concrete
        else if Hashtbl.mem ctx.comp_tbl name then
          prevalence_projection ~items:idxs
            ~loc:(diag_loc_of_ast_ctx ctx idx_l) name idx_vals
        else
          flow_projection (flow_members ctx ~tname:name concrete)
      | ProjDerived (EBinOp (Div, l, r) as e) when mentions_incidence e ->
        (* `num / den` where both sides are unit-weighted flow sums: the
           fraction of the window's events that were of the numerator's kind.
           Each side goes through the same walker a
           projection's `+`/`sum` already does, so indexing, `where` pruning,
           the stream binder and E280 behave identically inside a ratio. A flow
           named twice within a side is E342 as in a plain union; the same flow
           on both sides is the expected shape (`a / (a + b)`). There is no
           subset rule: case fatality within a window divides different
           transitions and may exceed 1 for a particle whose deaths outrun its
           cases, which a binomial then scores as impossible. *)
        (match flow_side l, flow_side r with
         | Some (_ :: _ as num), Some (_ :: _ as den) ->
           check_flows_disjoint num;
           check_flows_disjoint den;
           Ir.FlowRatio { numerator = num; denominator = den }
         | Some [], Some _ | Some _, Some [] ->
           (* A `where` that prunes every level of one side leaves `x / 0` or
              `0 / x` — a projection that is NaN or identically zero on every
              row. An empty plain sum lowers to a literal zero; an empty side
              of a ratio is refused by name instead. *)
           let side =
             match flow_side l with Some [] -> "numerator" | _ -> "denominator" in
           Diagnostics.error ctx.diags ~code:"E351" ~loc:od_loc
             ~message:(Printf.sprintf
               "observation '%s': the %s of the ratio names no flow after its \
                `where` guard pruned every level"
               od.oname side)
             ~hint:"a side of a ratio must accumulate at least one flow — widen \
                    or drop the guard, or index the family to a cell that exists"
             ();
           projection_refused := true;
           Ir.DerivedExpr (Ir.Const 0.0)
         | _ -> incidence_misuse e)
      | ProjDerived e ->
        (match explicit_incidence_sum e with
         (* A `where` that excludes every level sums nothing, matching what
            `resolve_expr` gives for an empty restricted sum. *)
         | Some []       -> Ir.DerivedExpr (Ir.Const 0.0)
         | Some [single] -> Ir.CumulativeFlow single
         | Some many     -> check_flows_disjoint many; Ir.CumulativeFlowSum many
         | None when mentions_incidence e -> incidence_misuse e
         (* Reported by [check_observation_surface]; resolving it would add
            the generic E100 for the same call. *)
         | None when Option.is_some (first_prevalence_call e) ->
           projection_refused := true;
           Ir.DerivedExpr (Ir.Const 0.0)
         | None          -> derived e)
    in
    (* Likelihood argument resolution. A missing required argument, or a
       positional one, is E250; an unknown argument name (a typo, or an
       argument of another distribution) is E251. Mirrors E231/E233 on
       priors. *)
    let lik_name = lik_family_name lik_v in
    let required_kwargs = match lik_v with
      | LikNegBinomial _  -> ["mean"; "r"]
      | LikPoisson _      -> ["rate"]
      | LikNormal _       -> ["mean"; "sd"]
      | LikBinomial _     -> ["n"; "p"]
      (* Two accepted parameterizations: raw (alpha, beta) or the
         (mean, concentration) sugar that lowers to them. The construction site
         below enforces exclusivity (E252) and the per-form required args (E250). *)
      | LikBetaBinomial _ -> ["n"; "alpha"; "beta"; "mean"; "concentration"]
      | LikBeta _         -> ["mean"; "concentration"]
      | LikBernoulli _    -> ["p"]
      | LikZeroInflatedNegBinomial _ -> ["mean"; "r"; "pi"]
      | LikReported _ -> []
    in
    (* Report unknown kwargs and positional args up front. A reported
       distribution's arguments belong to no family, so none is checked. *)
    let checked_kwargs = match lik_v with
      | LikReported _ -> []
      | _ -> likelihood_kwargs lik_v
    in
    List.iter (fun (k, _) ->
      if k = "" then
        Diagnostics.error ctx.diags
          ~code:"E250" ~loc:od_loc
          ~message:(Printf.sprintf
            "observation '%s': likelihood '%s' requires named arguments \
             (got a positional argument)" od.oname lik_name)
          ~hint:(Printf.sprintf "Use '%s' — e.g. %s(%s = ...)"
            (String.concat " = ..., " required_kwargs)
            lik_name
            (List.hd required_kwargs))
          ()
      else if not (List.mem k required_kwargs) then
        Diagnostics.error ctx.diags
          ~code:"E251" ~loc:od_loc
          ~message:(Printf.sprintf
            "observation '%s': likelihood '%s' has no argument '%s'"
            od.oname lik_name k)
          ~hint:(Printf.sprintf "Expected: %s"
            (String.concat ", " required_kwargs))
          ()
    ) checked_kwargs;
    (* Declared value columns other than the scored outcome are the
       per-observation aux data the likelihood may reference by name (§3): the
       binomial denominator `n = tested`, a person-time offset, a reporting
       fraction. Register them so `resolve_expr` maps those identifiers to
       `Ir.ObsColumnRef` rather than E100. Scoped to this stream's likelihood
       resolution; cleared after. *)
    let aux_cols =
      List.filter_map (fun c ->
        match c.oc_role with
        | ColValue _ when c.oc_name <> meas_v.om_scored -> Some c.oc_name
        | _ -> None) columns_v
    in
    ctx.obs_aux_cols <- aux_cols;
    let resolve_kw kwargs name =
      match List.assoc_opt name kwargs with
      | Some e -> resolve_expr ctx env e
      | None   ->
        Diagnostics.error ctx.diags
          ~code:"E250" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf
            "observation '%s': likelihood '%s' missing required argument '%s'"
            od.oname lik_name name)
          ~hint:(Printf.sprintf "Add '%s = <expr>' to the likelihood — e.g. %s(%s = projected)"
            name lik_name name)
          ();
        Ir.Const 0.0
    in
    (* Each differentiable argument is a [diffable] with an empty grad here; the
       obs/σ² autodiff driver (a later pass) populates the grads. `n` is a bare
       expr — θ-independent, no grad. *)
    let diff e : Ir.diffable = { Ir.expr = e; Ir.grad = []; Ir.proj_grad = None; Ir.flow_grad = [] } in
    let likelihood = match lik_v with
      | LikNegBinomial kwargs ->
        Ir.NegBinomial {
          Ir.mean       = diff (resolve_kw kwargs "mean");
          Ir.dispersion = diff (resolve_kw kwargs "r");
        }
      | LikPoisson kwargs ->
        Ir.Poisson { Ir.rate = diff (resolve_kw kwargs "rate") }
      | LikNormal kwargs ->
        Ir.Normal {
          Ir.mean = diff (resolve_kw kwargs "mean");
          Ir.sd   = diff (resolve_kw kwargs "sd");
        }
      | LikBinomial kwargs ->
        Ir.Binomial {
          Ir.n = resolve_kw kwargs "n";
          Ir.p = diff (resolve_kw kwargs "p");
        }
      | LikBetaBinomial kwargs ->
        (* Two parameterizations, same {n, alpha, beta} IR:
             raw:   beta_binomial(n, alpha, beta)
             sugar: beta_binomial(n, mean, concentration)
                    -> alpha = mean * concentration
                       beta  = (1 - mean) * concentration
           The sugar lowers here, so the obs-autodiff threads d/dtheta through
           alpha/beta (the concentration included: d alpha/d conc = mean). No
           dispersion-scale transform or prior is introduced: that is the
           modeler's parameterization choice. *)
        let n = resolve_kw kwargs "n" in
        let has k = List.mem_assoc k kwargs in
        let raw   = has "alpha" || has "beta" in
        let sugar = has "mean"  || has "concentration" in
        if raw && sugar then begin
          Diagnostics.error ctx.diags ~code:"E252" ~loc:Diagnostics.no_loc
            ~message:(Printf.sprintf
              "observation '%s': beta_binomial mixes parameterizations — give either \
               (alpha, beta) or (mean, concentration), not both" od.oname)
            ~hint:"e.g. beta_binomial(n = n_examined, mean = p, concentration = phi)" ();
          Ir.BetaBinomial { Ir.n; Ir.alpha = diff (Ir.Const 0.0); Ir.beta = diff (Ir.Const 0.0) }
        end
        else if sugar then begin
          let mean = resolve_kw kwargs "mean" in
          let conc = resolve_kw kwargs "concentration" in
          let mul l r = Ir.BinOp { op = Ir.Mul; left = l; right = r } in
          let sub l r = Ir.BinOp { op = Ir.Sub; left = l; right = r } in
          Ir.BetaBinomial {
            Ir.n;
            Ir.alpha = diff (mul mean conc);
            Ir.beta  = diff (mul (sub (Ir.Const 1.0) mean) conc);
          }
        end
        else
          Ir.BetaBinomial {
            Ir.n;
            Ir.alpha = diff (resolve_kw kwargs "alpha");
            Ir.beta  = diff (resolve_kw kwargs "beta");
          }
      | LikBeta kwargs ->
        (* Continuous proportion x ∈ (0,1), mean-linked: alpha = mean·conc,
           beta = (1 − mean)·conc formed in the Rust scorer/sampler. The obs
           autodiff threads d/dθ through both diffable args. *)
        Ir.Beta {
          Ir.mean          = diff (resolve_kw kwargs "mean");
          Ir.concentration = diff (resolve_kw kwargs "concentration");
        }
      | LikBernoulli kwargs ->
        Ir.Bernoulli { Ir.p = diff (resolve_kw kwargs "p") }
      | LikZeroInflatedNegBinomial kwargs ->
        (* `r` -> dispersion, matching the NegBinomial base; `pi` is the
           structural-zero probability. All three are differentiable. *)
        Ir.ZeroInflatedNegBinomial {
          Ir.mean       = diff (resolve_kw kwargs "mean");
          Ir.dispersion = diff (resolve_kw kwargs "r");
          Ir.pi         = diff (resolve_kw kwargs "pi");
        }
      | LikReported _ ->
        (* The stream keeps its compiled entry so that references to it by
           name (a reactive trigger's `observed(...)`) still resolve; this
           likelihood is never read, because the reported error has failed
           the compile. *)
        Ir.Poisson { Ir.rate = diff (Ir.Const 0.0) }
    in
    ctx.obs_aux_cols <- [];
    ctx.obs_flow_bindings <- [];
    ctx.obs_indexed_flow_bindings <- [];
    (* Compile-time checks on stream-local flow bindings inside the likelihood:
       1. `Binomial.n` and `BetaBinomial.n` cannot reference an `ObsFlowRef`
          (the trial count must be known data / parameter / constant, not a
          stochastic particle flow).
       2. Referencing `projected` when `projected = ...` was omitted is a
          compile error naming the available flow bindings. *)
    let rec first_obs_flow_ref = function
      | Ir.ObsFlowRef f -> Some f
      | Ir.BinOp { left; right; _ } ->
        (match first_obs_flow_ref left with Some _ as r -> r | None -> first_obs_flow_ref right)
      | Ir.UnOp { arg; _ } -> first_obs_flow_ref arg
      | Ir.Cond { pred; then_; else_ } ->
        (match first_obs_flow_ref pred with
         | Some _ as r -> r
         | None ->
           (match first_obs_flow_ref then_ with Some _ as r -> r | None -> first_obs_flow_ref else_))
      | Ir.TableLookup (_, args) | Ir.Reduce args -> List.find_map first_obs_flow_ref args
      | Ir.UncheckedDim { inner; _ } -> first_obs_flow_ref inner
      | _ -> None
    in
    let rec expr_has_projected = function
      | Ir.Projected -> true
      | Ir.BinOp { left; right; _ } -> expr_has_projected left || expr_has_projected right
      | Ir.UnOp { arg; _ } -> expr_has_projected arg
      | Ir.Cond { pred; then_; else_ } ->
        expr_has_projected pred || expr_has_projected then_ || expr_has_projected else_
      | Ir.TableLookup (_, args) | Ir.Reduce args -> List.exists expr_has_projected args
      | Ir.UncheckedDim { inner; _ } -> expr_has_projected inner
      | _ -> false
    in
    (match likelihood with
     | Ir.Binomial { n; _ } | Ir.BetaBinomial { n; _ } ->
       (match first_obs_flow_ref n with
        | Some f ->
          Diagnostics.error ctx.diags ~code:"E341" ~loc:od_loc
            ~message:(Printf.sprintf
              "observation '%s': likelihood argument `n` cannot reference \
               accumulated flow binding '%s'" od.oname f)
            ~hint:"the trial count `n` must be a known data column, parameter, \
                   or constant — not a stochastic particle flow" ()
        | None -> ())
     | _ -> ());
    (match projection with
     | Ir.FlowBindings { bindings; projected = None } when not !projection_refused ->
       let lik_exprs = match likelihood with
         | Ir.NegBinomial { mean; dispersion } -> [mean.expr; dispersion.expr]
         | Ir.Poisson { rate } -> [rate.expr]
         | Ir.Normal { mean; sd } -> [mean.expr; sd.expr]
         | Ir.Binomial { n; p } -> [n; p.expr]
         | Ir.BetaBinomial { n; alpha; beta } -> [n; alpha.expr; beta.expr]
         | Ir.Beta { mean; concentration } -> [mean.expr; concentration.expr]
         | Ir.Bernoulli { p } -> [p.expr]
         | Ir.ZeroInflatedNegBinomial { mean; dispersion; pi } ->
           [mean.expr; dispersion.expr; pi.expr]
       in
       if List.exists expr_has_projected lik_exprs then
         let bnames = String.concat ", " (List.map (fun (b : Ir.obs_flow_binding) -> b.ofb_name) bindings) in
         Diagnostics.error ctx.diags ~code:"E266" ~loc:od_loc
           ~message:(Printf.sprintf
             "observation '%s': likelihood references `projected`, but no \
              `projected = ...` expression was declared" od.oname)
           ~hint:(Printf.sprintf
             "either add `projected = <expr>` using the stream's flow bindings \
              (%s), or reference those bindings directly in the likelihood"
             bnames) ()
     | _ -> ());
    let parts = name_parts_from_bindings od.oindices env in
    let obs_name =
      if parts = [] then od.oname
      else od.oname ^ "_" ^ String.concat "_" parts
    in
    (* Structured (dimension, level) selector for this expanded leaf — the
       by-name routing key the Rust long-form loader uses (§4.2). Shared
       top-level [stratum_of_bindings] (also used by generated quantities). An
       unstratified stream ([od.oindices = []]) yields []. *)
    let stratum = stratum_of_bindings od.oindices env in
    (* `from <label>` data-source key; defaults to the (unexpanded) stream
       name — every expanded leaf of a stratified stream shares the source. *)
    let source = match od.osource with Some s -> s | None -> od.oname in
    let ir_columns = List.map (fun c ->
      { Ir.col_name = c.oc_name;
        Ir.col_role = (match c.oc_role with
          | ColTime        -> Ir.RoleTime
          | ColWindowStart -> Ir.RoleWindowStart
          | ColWindowStop  -> Ir.RoleWindowStop
          | ColDim d       -> Ir.RoleDim d
          | ColValue k     -> Ir.RoleValue (ir_param_kind_of_ast k)); }
    ) columns_v in
    ctx.emitted_observations <- (od.oname, obs_name) :: ctx.emitted_observations;
    Some { Ir.name        = obs_name;
      Ir.obs_source     = source;
      Ir.columns       = ir_columns;
      Ir.scored        = meas_v.om_scored;
      Ir.emit_schedule = emit_schedule;
      Ir.stratum;
      Ir.covers        = lower_covers ctx od columns_v
                           ~projection_refused:!projection_refused projection;
      Ir.projection;
      Ir.projection_state_grad = [];
      Ir.projection_flow_grad = [];
      Ir.likelihood;
    }
    ) combos
  ) ctx.obs_decls

(* ── Generated quantities ──────────────────────────────────────────────────────
   The quantity classifier: per cell, decide whether a body is a temporal
   reduction, a bare series, or reduction arithmetic over earlier scalar
   quantities, and lower it to an [Ir.quantity_body]. Strata expand outer (like
   observations); the body is classified and resolved inner, with the per-cell
   env.

   A quantity name never enters ordinary name resolution, so a reference to a
   prior quantity in a body would otherwise hit E100. The classifier detects
   quantity references up front (via [all_q_names]) and routes them through
   [ScalarExpr]/[QRef] instead. *)

(** Whether a cell of a generated quantity is one number per simulation
    ([QShScalar]: a reduction over time such as [final(R)], or arithmetic
    over earlier scalar quantities) or a value at every output time
    ([QShSeries]: a bare expression of the state). Arithmetic that combines
    earlier quantities may combine only scalar ones. *)
type quantity_shape = QShScalar | QShSeries

(* Classify one cell of a quantity declaration. [cell_stratum] is this cell's
   (dim, level) tag; [all_q_names] is every quantity name in the file (for
   forward-reference detection); [declared] is the list of already-expanded
   prior quantity leaves as (name, stratum, shape). Returns the lowered body and
   its shape, or [None] after emitting a diagnostic. *)
let classify_quantity_body ctx env
    (cell_stratum : (string * string) list)
    (all_q_names : string list)
    (declared : (string * (string * string) list * quantity_shape) list)
    (body : expr) (qd_loc : Diagnostics.loc) ~(qd_ast_loc : Ast.loc) ~(qd_name : string)
    : (Ir.quantity_body * quantity_shape) option =
  let err ?hint msg =
    Diagnostics.error ctx.diags ~code:"E289" ~loc:qd_loc ~message:msg ?hint ();
    None
  in
  (* Located E288 for a `dt` written directly anywhere in a State body: `dt` is
     the integrator step, which has no value when a quantity is read at output
     cadence. A `dt` reached through a `let` is left to the IR validator
     (`rust/crates/ir/src/validate.rs`), which refuses a `dt` leaf in a
     quantity. *)
  let rec find_dt = function
    | EIdent ("dt", l) -> Some l
    | EBinOp (_, a, b) -> (match find_dt a with Some l -> Some l | None -> find_dt b)
    | EUnOp (_, x) -> find_dt x
    | ECond (p, a, b) ->
      (match find_dt p with Some l -> Some l
       | None -> (match find_dt a with Some l -> Some l | None -> find_dt b))
    | EFuncCall (_, args) -> List.find_map (fun (_, e) -> find_dt e) args
    | EIndex (_, items, _) ->
      List.find_map (function IPosn e | INamed (_, e) | IStage e -> find_dt e) items
    | (ESum (_, _, _, e, _) | ESumStages (_, _, e, _)) -> find_dt e
    | EList es -> List.find_map find_dt es
    | ERange (a, b) -> (match find_dt a with Some l -> Some l | None -> find_dt b)
    | EConst _ | EUnit _ | EIdent _ | EObsAccess _ | ERunMember _ -> None
  in
  let check_dt e =
    match find_dt e with
    | Some l ->
      Diagnostics.error ctx.diags ~code:"E288" ~loc:(diag_loc_of_ast_ctx ctx l)
        ~message:"`dt` is only valid in a rate, not a quantity"
        ~hint:"a quantity is read at output cadence, where the integrator step \
               `dt` has no value"
        ();
      false
    | None -> true
  in
  (* Does an expression reference any quantity name, prior or forward? Drives
     the State-vs-Derived split and rejects a reduction applied to a scalar. *)
  let rec refs_quantity = function
    | EIdent (n, _) -> List.mem n all_q_names
    | EIndex (n, items, _) ->
      List.mem n all_q_names
      || List.exists (function IPosn e | INamed (_, e) | IStage e -> refs_quantity e) items
    | EBinOp (_, a, b) -> refs_quantity a || refs_quantity b
    | EUnOp (_, x) -> refs_quantity x
    | ECond (p, a, b) -> refs_quantity p || refs_quantity a || refs_quantity b
    | EFuncCall (_, args) -> List.exists (fun (_, e) -> refs_quantity e) args
    | (ESum (_, _, _, e, _) | ESumStages (_, _, e, _)) -> refs_quantity e
    | EList es -> List.exists refs_quantity es
    | ERange (a, b) -> refs_quantity a || refs_quantity b
    | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> false
  in
  (* Does an expression contain an `observations.<stream>` access anywhere? An
     EObsAccess is meaningful only as the whole quantity body or as the sole
     argument of a temporal reduction; nested in arithmetic, mixed with state,
     or used as a Derived/QRef operand it is malformed (E289). *)
  let rec contains_obs_access = function
    | EObsAccess _ -> true
    | EIndex (_, items, _) ->
      List.exists (function IPosn e | INamed (_, e) | IStage e -> contains_obs_access e) items
    | EBinOp (_, a, b) -> contains_obs_access a || contains_obs_access b
    | EUnOp (_, x) -> contains_obs_access x
    | ECond (p, a, b) ->
      contains_obs_access p || contains_obs_access a || contains_obs_access b
    | EFuncCall (_, args) -> List.exists (fun (_, e) -> contains_obs_access e) args
    | (ESum (_, _, _, e, _) | ESumStages (_, _, e, _)) -> contains_obs_access e
    | EList es -> List.exists contains_obs_access es
    | ERange (a, b) -> contains_obs_access a || contains_obs_access b
    | EConst _ | EUnit _ | EIdent _ | ERunMember _ -> false
  in
  (* Validate an `observations.<stream>` source at compile time: the stream must
     name a declared observation, and it must be unstratified. Emits a
     located E289 and returns false on failure. *)
  let check_obs_stream stream sloc : bool =
    let loc = diag_loc_of_ast_ctx ctx sloc in
    match List.find_opt (fun (o : obs_decl) -> o.oname = stream) ctx.obs_decls with
    | None ->
      Diagnostics.error ctx.diags ~code:"E289" ~loc
        ~message:(Printf.sprintf
          "observations.%s: no observation stream '%s' is declared" stream stream)
        ~hint:"reference a stream named in the `observations { }` block"
        ();
      false
    | Some o when o.oindices <> [] ->
      Diagnostics.error ctx.diags ~code:"E289" ~loc
        ~message:(Printf.sprintf
          "observations.%s: a stratified observation source is not supported in \
           v1.1; reference an unstratified stream" stream)
        ~hint:"reduce an unstratified observation stream (no `[idx in dim]` \
               bindings on its declaration)"
        ();
      false
    | Some _ -> true
  in
  (* A temporal reduction folds a per-instant State series `inner`. The inner is
     resolved as an ordinary State expr; it must not itself reference a reduced
     scalar quantity (a reduction-on-a-reduction is malformed → E289). *)
  let reduced_state reduce inner =
    match inner with
    | EObsAccess (stream, sloc) ->
      (* Reduce the simulated observation series y_sim of `stream`. The
         reduction wraps a QSObservation source exactly as it wraps a State one. *)
      if check_obs_stream stream sloc then
        Some (Ir.QBReduced { source = Ir.QSObservation stream;
                             reduce = Some reduce },
              QShScalar)
      else None
    | _ when contains_obs_access inner ->
      err ~hint:"reduce a bare `observations.<stream>`; an observation source \
                 cannot be combined with arithmetic or latent state"
        "an observation source must be reduced on its own, not mixed into an \
         expression"
    | _ ->
      if refs_quantity inner then
        err ~hint:"a temporal reduction folds a per-instant series; a reduced \
                   scalar is already collapsed — combine scalars with arithmetic \
                   (e.g. `a - b`) instead"
          "cannot apply a temporal reduction to a reduced scalar quantity"
      else if not (check_dt inner) then None
      else
        Some (Ir.QBReduced { source = Ir.QSState (resolve_expr ctx env inner);
                             reduce = Some reduce },
              QShScalar)
  in
  (* Shared hint for the "series value mixed into reduction arithmetic" errors
     (compartment or `let`). It corrects the misconception that lets are out of
     scope in quantities: they are in scope in series quantities, and the clash
     here is a shape mismatch (whole-trajectory scalar against per-instant
     series). *)
  let series_mix_hint =
    "`let` bindings and compartments ARE in scope in series quantities (a \
     quantity with no top-level reduction); they only clash here, mixed with a \
     reduced scalar, because the shapes differ. If the scalar factor is a model \
     constant (e.g. `let R0 = beta / gamma`), keep it a `let` so the whole \
     expression stays a series."
  in
  (* Build a reduction-arithmetic ScalarExpr: leaves are prior scalar QRefs,
     params, or consts. A series QRef, forward QRef, cross-stratum QRef, or a
     mixed-in compartment or `let` is E289. *)
  let scalar_leaf name =
    let matches = List.filter (fun (n, _, _) -> n = name) declared in
    if matches <> [] then
      (match List.find_opt (fun (_, s, _) -> s = cell_stratum) matches with
       | Some (_, _, QShScalar) ->
         Some (Ir.SQRef { Ir.qref_name = name; Ir.qref_stratum = cell_stratum })
       | Some (_, _, QShSeries) ->
         err (Printf.sprintf
           "quantity '%s' is a series (one value per snapshot); only reduced \
            scalars combine in reduction arithmetic" name)
       | None ->
         if List.exists (fun (_, _, sh) -> sh = QShSeries) matches then
           err (Printf.sprintf
             "quantity '%s' is a series; only reduced scalars combine in \
              reduction arithmetic" name)
         else
           err (Printf.sprintf
             "quantity '%s' is declared at a different stratum; reduction \
              arithmetic may only reference scalars of the same stratum" name))
    else if List.mem name all_q_names then
      err (Printf.sprintf
        "quantity '%s' is used before it is declared; reduction arithmetic may \
         only reference quantities declared earlier" name)
    else if Hashtbl.mem ctx.scalar_param_tbl name
            || is_expanded_indexed_param_name ctx name then
      Some (Ir.SParam name)
    else if Hashtbl.mem ctx.comp_tbl name || Hashtbl.mem ctx.expanded_comp_tbl name then
      err ~hint:series_mix_hint
        (Printf.sprintf
        "cannot combine compartment '%s' with reduced scalar quantities; a \
         per-instant state value and a whole-trajectory scalar have different \
         shapes" name)
    else if Hashtbl.mem ctx.derived_tbl name then
      err ~hint:series_mix_hint
        (Printf.sprintf
        "cannot combine derived compartment '%s' with reduced scalar quantities; a \
         per-instant state value and a whole-trajectory scalar have different \
         shapes" name)
    else if Hashtbl.mem ctx.let_tbl name then
      err ~hint:series_mix_hint
        (Printf.sprintf
        "cannot combine `let` binding '%s' with reduced scalar quantities; a \
         `let` is a per-instant series value and a reduced quantity is a \
         whole-trajectory scalar, so the shapes differ" name)
    else
      err (Printf.sprintf "unknown name '%s' in reduction arithmetic" name)
  in
  let rec build_scalar_expr e : Ir.scalar_expr option =
    match e with
    | EConst f -> Some (Ir.SConst f)
    | EUnit (f, u) -> Some (Ir.SConst (unit_to_model_time ctx f u))
    | EIdent (name, _) -> scalar_leaf name
    | EIndex (name, items, _) ->
      if List.mem name all_q_names then begin
        (* Indexed prior-scalar QRef. The explicit index levels must all
           belong to this cell's stratum (cross-stratum is rejected); the QRef
           then carries the cell stratum. The membership test is
           order-insensitive, so [resolve_index_order] is called for its
           validation of the dimension labels (E326, E332, E333): without it,
           `q[nosuchdim = x]` would pass unchecked. *)
        let items = resolve_index_order ctx ~loc:Diagnostics.no_loc
                      ~what:(Printf.sprintf "quantity '%s'" name)
                      ~dims:(List.map fst cell_stratum) items in
        let levels = List.map (index_item_to_str env) items in
        let cell_levels = List.map snd cell_stratum in
        if List.for_all (fun lv -> List.mem lv cell_levels) levels then
          scalar_leaf name
        else
          err (Printf.sprintf
            "quantity '%s' is referenced at a different stratum; reduction \
             arithmetic may only reference scalars of the same stratum" name)
      end else
        err (Printf.sprintf "cannot index '%s' in reduction arithmetic" name)
    | EBinOp (op, a, b) ->
      (match build_scalar_expr a, build_scalar_expr b with
       | Some sa, Some sb ->
         Some (Ir.SBinOp { op = ir_bin_op op; left = sa; right = sb })
       | _ -> None)
    | EUnOp (Total, x) -> build_scalar_expr x
    | EUnOp (op, x) ->
      (match build_scalar_expr x with
       | Some sx -> Some (Ir.SUnOp { op = ir_un_op op; arg = sx })
       | None -> None)
    | ECond (p, a, b) ->
      (match build_scalar_expr p, build_scalar_expr a, build_scalar_expr b with
       | Some sp, Some sa, Some sb ->
         Some (Ir.SCond { pred = sp; then_ = sa; else_ = sb })
       | _ -> None)
    | EFuncCall (fn, _) ->
      err (Printf.sprintf
        "function '%s' is not allowed in reduction arithmetic; combine reduced \
         scalar quantities with +, -, *, / and comparisons only" fn)
    | EObsAccess (stream, _) ->
      err ~hint:"reduce a bare `observations.<stream>` (e.g. `max(observations.\
                 stream)`); an observation source is not a scalar operand"
        (Printf.sprintf
          "observations.%s cannot appear in reduction arithmetic" stream)
    | ERunMember { run; member; _ } ->
      (* Unreachable: the body-level [find_run_member] check rejects any
         run-rooted reference (E293) before classification reaches here. The
         arm keeps the match exhaustive. *)
      err (Printf.sprintf
        "`%s....%s` is a contrast operand, not valid in a quantities recipe" run member)
    | ESum _ | ESumStages _ | EList _ | ERange _ ->
      err "this form is not allowed in reduction arithmetic"
  in
  let classify_non_reduction body =
    match body with
    | EObsAccess (stream, sloc) ->
      (* An observation source must be reduced. A bare observation series has
         its own observation-time axis (the stream's `emit_schedule` or fit
         leaves), distinct from the trajectory snapshot grid, so it cannot be
         rendered against the same time column as a state series.
         [check_obs_stream] runs first, so a misspelt or stratified stream gets
         the more specific diagnostic. *)
      if check_obs_stream stream sloc then
        err ~hint:(Printf.sprintf
          "wrap it in a temporal reduction, e.g. `max(observations.%s)`, \
           `integral(observations.%s)`, or `first_above(observations.%s, threshold)`"
          stream stream stream)
          (Printf.sprintf
            "observations.%s: a bare observation series is not supported in v1.1; an \
             observation source must be reduced (it has its own observation-time axis)"
            stream)
      else None
    | _ when contains_obs_access body ->
      err ~hint:"reference a bare `observations.<stream>`, optionally wrapped in \
                 a single temporal reduction; it cannot be combined with latent \
                 state, arithmetic, or another quantity"
        "an observation source cannot be combined with state, arithmetic, or a \
         quantity reference"
    | _ ->
      if refs_quantity body then
        (* Reduction arithmetic → Derived (a ScalarExpr over prior scalars). *)
        (match build_scalar_expr body with
         | Some se -> Some (Ir.QBDerived se, QShScalar)
         | None -> None)
      else
        (* A bare State series (e.g. `prevalence = I / N`). *)
        if not (check_dt body) then None
        else
          Some (Ir.QBReduced { source = Ir.QSState (resolve_expr ctx env body);
                               reduce = None },
                QShSeries)
  in
  let wrong_arity fn expected =
    err (Printf.sprintf "reduction '%s' takes %s" fn expected)
  in
  (* A run-rooted `<run>.<ns>.<member>` reference is a *contrast* operand; in a
     `quantities { }` recipe the run is implicit, so the prefix must be
     dropped. Detect one anywhere in the body and emit the located fix before
     the ordinary classification runs. *)
  let rec find_run_member = function
    | ERunMember { run; ns; member; loc } -> Some (run, ns, member, loc)
    | EIndex (_, items, _) ->
      List.find_map (function IPosn e | INamed (_, e) | IStage e -> find_run_member e) items
    | EBinOp (_, a, b) ->
      (match find_run_member a with Some r -> Some r | None -> find_run_member b)
    | EUnOp (_, x) -> find_run_member x
    | ECond (p, a, b) ->
      (match find_run_member p with Some r -> Some r
       | None -> (match find_run_member a with Some r -> Some r | None -> find_run_member b))
    | EFuncCall (_, args) -> List.find_map (fun (_, e) -> find_run_member e) args
    | (ESum (_, _, _, e, _) | ESumStages (_, _, e, _)) -> find_run_member e
    | EList es -> List.find_map find_run_member es
    | ERange (a, b) ->
      (match find_run_member a with Some r -> Some r | None -> find_run_member b)
    | EConst _ | EUnit _ | EIdent _ | EObsAccess _ -> None
  in
  (match find_run_member body with
   | Some (run, ns_v, member, rloc) ->
     let ns = (match ns_v with NsQuantities -> "quantities" | NsObservations -> "observations") in
     (* The corrected in-recipe form differs by namespace: a quantity is
        referenced bare (`quantities.foo` does not parse), whereas an observation
        series keeps its `observations.` prefix (`observations.afp` parses). *)
     let dropped, suggested = match ns_v with
       | NsQuantities   -> Printf.sprintf "%s.quantities." run, member
       | NsObservations -> Printf.sprintf "%s." run, Printf.sprintf "observations.%s" member
     in
     Diagnostics.error ctx.diags ~code:"E293"
       ~loc:(diag_loc_of_ast_ctx ctx rloc)
       ~message:(Printf.sprintf
         "`%s.%s.%s` is a contrast operand (a run-prefixed reference), not valid \
          in a `quantities { }` recipe" run ns member)
       ~hint:(Printf.sprintf
         "in a quantities recipe the run is implicit — drop the `%s` prefix and \
          write `%s`; run-prefixed references belong in a `contrasts { }` block"
         dropped suggested)
       ();
     None
   | None ->
  match body with
  | EFuncCall (("total" | "sum") as fn, _) ->
    err ~hint:"summing a stock over snapshots is cadence-dependent; cumulative \
               sums arrive with the flow source in a later increment"
      (Printf.sprintf "`%s(...)` is not available in v1 quantities" fn)
  | EFuncCall (fn, args)
    when is_temporal_reduction_name fn || fn = "max" || fn = "min" ->
    let one = (match args with [("", x)] -> Some x | _ -> None) in
    let two = (match args with [("", a); ("", b)] -> Some (a, b) | _ -> None) in
    (match fn with
     | "final" ->
       (match one with Some x -> reduced_state (Ir.RValue Ir.VFinal) x
        | None -> wrong_arity fn "one argument, e.g. final(D)")
     | "mean" ->
       (match one with Some x -> reduced_state (Ir.RValue Ir.VMean) x
        | None -> wrong_arity fn "one argument, e.g. mean(I)")
     | "integral" ->
       (match one with Some x -> reduced_state Ir.RIntegral x
        | None -> wrong_arity fn "one argument, e.g. integral(I)")
     | "time_of_max" ->
       (match one with Some x -> reduced_state (Ir.RTime Ir.TimeOfMax) x
        | None -> wrong_arity fn "one argument, e.g. time_of_max(I)")
     | "time_of_min" ->
       (match one with Some x -> reduced_state (Ir.RTime Ir.TimeOfMin) x
        | None -> wrong_arity fn "one argument, e.g. time_of_min(I)")
     | "max" ->
       (* unary max → temporal VMax; binary max(a,b) is pointwise → State. *)
       (match one with Some x -> reduced_state (Ir.RValue Ir.VMax) x
        | None -> classify_non_reduction body)
     | "min" ->
       (match one with Some x -> reduced_state (Ir.RValue Ir.VMin) x
        | None -> classify_non_reduction body)
     | "count_above" ->
       (match two with
        | Some (x, th) ->
          reduced_state (Ir.RValue (Ir.VCountAbove (resolve_expr ctx env th))) x
        | None -> wrong_arity fn "two arguments, e.g. count_above(I, thresh)")
     | "count_below" ->
       (match two with
        | Some (x, th) ->
          reduced_state (Ir.RValue (Ir.VCountBelow (resolve_expr ctx env th))) x
        | None -> wrong_arity fn "two arguments, e.g. count_below(I, thresh)")
     | "value_at" ->
       (* value_at(series, time): the series value at the last output time
          <= time, censored outside the trajectory window. The time is a
          constant time expression, or an observation anchor such as
          `last_obs - 1 'weeks`, which stays symbolic in the IR and is resolved
          at evaluation time, so the compiled model stays data-independent.
          Outside the positions [classify_anchor] accepts, `last_obs` is an
          ordinary identifier, so it cannot reach the model dynamics. *)
       (match two, Time_census.reduction_time_args ~loc:qd_ast_loc fn args with
        | Some (x, _), [time] ->
          (match Lower.instant_expr ctx env
                   ~context:(Printf.sprintf "`value_at`'s time in quantity '%s'" qd_name)
                   (* A bare number is read in the model's time unit
                      from the origin, as an `at [...]` entry is. *)
                   ~bare:(fun e ->
                     { bw_code = "W325";
                       bw_subject = Printf.sprintf "`value_at(…, %s)` in quantity '%s'"
                           (Time_typing.show_short e) qd_name;
                       bw_hint = Time_typing.hint_bare_numeric_value_at })
                   ~anchor:("`value_at`'s time argument",
                            "`value_at(N0 - S, last_obs - 1 'weeks)`") time with
           | Lower.At_anchor a -> reduced_state (Ir.RValue (Ir.VValueAt (Ir.AObs a))) x
           (* The classifier already emitted the diagnostic; lower to a
              placeholder so the rest of the model still compiles and the user
              sees every error at once, not one per rebuild. *)
           | Lower.At_bad ->
             reduced_state
               (Ir.RValue (Ir.VValueAt (Ir.ATime (Ir.Const 0.0)))) x
           | Lower.At_expr ir ->
             reduced_state (Ir.RValue (Ir.VValueAt (Ir.ATime ir))) x
           | Lower.At f ->
             reduced_state (Ir.RValue (Ir.VValueAt (Ir.ATime (Ir.Const f)))) x)
        | Some _, _ | None, _ ->
          wrong_arity fn
            "two arguments, e.g. value_at(N0 - S, date(\"2026-08-10\")) or \
             value_at(N0 - S, last_obs - 1 'weeks)")
     | "first_above" ->
       (match two with
        | Some (x, th) ->
          reduced_state (Ir.RTime (Ir.FirstAbove (resolve_expr ctx env th))) x
        | None -> wrong_arity fn "two arguments, e.g. first_above(I, thresh)")
     | "first_below" ->
       (match two with
        | Some (x, th) ->
          reduced_state (Ir.RTime (Ir.FirstBelow (resolve_expr ctx env th))) x
        | None -> wrong_arity fn "two arguments, e.g. first_below(I, thresh)")
     | "last_above" ->
       (match two with
        | Some (x, th) ->
          reduced_state (Ir.RTime (Ir.LastAbove (resolve_expr ctx env th))) x
        | None -> wrong_arity fn "two arguments, e.g. last_above(I, thresh)")
     | "last_below" ->
       (match two with
        | Some (x, th) ->
          reduced_state (Ir.RTime (Ir.LastBelow (resolve_expr ctx env th))) x
        | None -> wrong_arity fn "two arguments, e.g. last_below(I, thresh)")
     | _ -> classify_non_reduction body)
  | _ -> classify_non_reduction body)

(* Expand the `quantities { }` blocks into fully-expanded [Ir.quantity] leaves.
   Strata expand outer (cartesian_product over the decl's index bindings);
   the body is classified inner, per cell. A declaration's own cells are
   registered as prior only after the whole declaration is expanded, so a
   stratified decl's sibling cells are not visible to one another's QRefs. *)
let expand_quantities ctx =
  let all_q_names =
    List.map (fun (qd : quantity_decl) -> qd.qd_name) ctx.quantity_decls in
  let seen = Hashtbl.create 16 in   (* base names declared so far (collision) *)
  let declared
    : (string * (string * string) list * quantity_shape) list ref = ref [] in
  List.concat_map (fun (qd : quantity_decl) ->
    let qd_loc = diag_loc_of_ast_ctx ctx qd.qd_loc in
    let name = qd.qd_name in
    let collision =
      if Hashtbl.mem ctx.comp_tbl name || Hashtbl.mem ctx.expanded_comp_tbl name
      then Some "compartment"
      else if Hashtbl.mem ctx.derived_tbl name
      then Some "derived compartment"
      else if Hashtbl.mem ctx.scalar_param_tbl name
              || is_expanded_indexed_param_name ctx name
              || is_indexed_param ctx name
      then Some "parameter"
      else if Hashtbl.mem ctx.let_tbl name then Some "let binding"
      else if Hashtbl.mem ctx.func_tbl name then Some "forcing function"
      else if List.exists (fun (o : obs_decl) -> o.oname = name) ctx.obs_decls
      then Some "observation stream"
      else if Hashtbl.mem seen name then Some "earlier quantity"
      else None
    in
    match collision with
    | Some kind ->
      Diagnostics.error ctx.diags ~code:"E289" ~loc:qd_loc
        ~message:(Printf.sprintf
          "quantity '%s' collides with a %s of the same name" name kind)
        ~hint:"give the quantity a distinct name; to report the colliding \
               value, reference it in the body under the new name \
               (e.g. `R0_hat = R0` reports the `let R0` as `R0_hat`)"
        ();
      []
    | None ->
      Hashtbl.add seen name ();
      let combos = cartesian_product ~loc:qd_loc qd.qd_indices ctx in
      let cells = List.filter_map (fun env ->
        let cell_stratum = stratum_of_bindings qd.qd_indices env in
        match
          classify_quantity_body ctx env cell_stratum all_q_names !declared
            qd.qd_body qd_loc ~qd_ast_loc:qd.qd_loc ~qd_name:qd.qd_name
        with
        | Some (q_body, shape) ->
          Some ({ Ir.q_name = name; Ir.q_stratum = cell_stratum; Ir.q_body;
                  (* The resolved dimension is filled by the dimcheck write-back
                     in [Compiler.finish_compile]; the expander has no dimension
                     inference, so it leaves it unset here. *)
                  Ir.q_dimension = None },
                shape)
        | None -> None
      ) combos in
      List.iter (fun ((leaf : Ir.quantity), shape) ->
        declared := (leaf.Ir.q_name, leaf.Ir.q_stratum, shape) :: !declared
      ) cells;
      List.map fst cells
  ) ctx.quantity_decls

(* ── Counterfactual contrasts ──────────────────────────────────────────────────
   Resolve each `contrasts { }` entry: two-sided name resolution of every
   run-rooted operand (run ∈ declared scenarios ∪ {fitted}; member ∈ the named
   sub-namespace) and lowering of the arithmetic body to [Ir.contrast_expr].
   There is no window: the counterfactual fork is *derived* in the reducer (the
   last saved snapshot before the toggled intervention's fire time) and the
   result is shaped over `[fork, run-end]`. Dimensional agreement of the operands
   is checked separately by `dimcheck` (the verify path). *)
let expand_contrasts ctx : Ir.contrast list =
  let scenario_names = List.map (fun (sd : scenario_decl) -> sd.scname) ctx.scenario_decls in
  let quantity_names = List.map (fun (qd : quantity_decl) -> qd.qd_name) ctx.quantity_decls in
  let obs_names      = List.map (fun (o : obs_decl) -> o.oname) ctx.obs_decls in
  let ns_str = function NsQuantities -> "quantities" | NsObservations -> "observations" in
  (* Resolve one run-rooted operand to Ir.CRunMember, emitting located,
     two-sided diagnostics for an undeclared run or member. *)
  let resolve_run_member run ns member rloc : Ir.contrast_expr option =
    let loc = diag_loc_of_ast_ctx ctx rloc in
    let run_ok = run = "fitted" || List.mem run scenario_names in
    let member_ok = match ns with
      | NsQuantities   -> List.mem member quantity_names
      | NsObservations -> List.mem member obs_names in
    if not run_ok then begin
      Diagnostics.error ctx.diags ~code:"E294" ~loc
        ~message:(Printf.sprintf
          "contrast operand `%s.%s.%s`: no run named '%s'"
          run (ns_str ns) member run)
        ~hint:"a contrast run is a declared `scenarios { }` preset, or the \
               reserved `fitted` (the no-overlay fitted model)"
        ();
      None
    end else if not member_ok then begin
      let kind, where = match ns with
        | NsQuantities   -> "quantity", "a `quantities { }` entry"
        | NsObservations -> "observation stream", "an `observations { }` stream" in
      Diagnostics.error ctx.diags ~code:"E294" ~loc
        ~message:(Printf.sprintf
          "contrast operand `%s.%s.%s`: no %s named '%s'"
          run (ns_str ns) member kind member)
        ~hint:(Printf.sprintf "`%s.%s` must name %s" (ns_str ns) member where)
        ();
      None
    end else
      let ir_ns = match ns with
        | NsQuantities -> Ir.NsQuantities
        | NsObservations -> Ir.NsObservations in
      Some (Ir.CRunMember { run; ns = ir_ns; member })
  in
  (* Lower the contrast arithmetic body: run-rooted operands combined by
     `+ - * /`. A bare const, comparison, unary op, or any other form is a
     located error (a contrast operand must be a run-rooted reference). *)
  let rec lower_body cd_loc (e : expr) : Ir.contrast_expr option =
    match e with
    | ERunMember { run; ns; member; loc } -> resolve_run_member run ns member loc
    | EBinOp ((Add | Sub | Mul | Div) as op, a, b) ->
      (match lower_body cd_loc a, lower_body cd_loc b with
       | Some l, Some r -> Some (Ir.CBinOp { op = ir_bin_op op; left = l; right = r })
       | _ -> None)
    | _ ->
      Diagnostics.error ctx.diags ~code:"E295" ~loc:(diag_loc_of_ast_ctx ctx cd_loc)
        ~message:"a contrast body must combine run-rooted operands with + - * /"
        ~hint:"each operand is `<run>.quantities.<q>` or `<run>.observations.<stream>`; \
               reduce a series to a scalar in `quantities { }`, then contrast the \
               named quantity (v1 takes no inline reducer, const, or comparison here)"
        ();
      None
  in
  (* Contrast names must be unique: each lowers to one `contrasts/<name>.tsv`, so
     a duplicate would silently overwrite its sibling. The collision is a
     located error, as the quantity name collision is (E289). *)
  let seen : (string, unit) Hashtbl.t = Hashtbl.create 16 in
  List.filter_map (fun (cd : contrast_decl) ->
    if Hashtbl.mem seen cd.cd_name then begin
      Diagnostics.error ctx.diags ~code:"E298"
        ~loc:(diag_loc_of_ast_ctx ctx cd.cd_loc)
        ~message:(Printf.sprintf
          "duplicate contrast '%s' — two `contrasts { }` entries share this name"
          cd.cd_name)
        ~hint:"each contrast is written to `contrasts/<name>.tsv`, so names must \
               be unique; rename one of the entries"
        ();
      None
    end else begin
      Hashtbl.add seen cd.cd_name ();
      match lower_body cd.cd_loc cd.cd_body with
      | Some c_body -> Some { Ir.c_name = cd.cd_name; Ir.c_body }
      | None -> None
    end
  ) ctx.contrast_decls

(* ── Hierarchical-prior cycle / self-reference check ─────────────────────── *)

(** The parameter names (members of [known_params]) referenced by bare name
    anywhere inside an AST expression, prepended to [acc] with repeats. The
    base name of an indexed reference is not collected. Used by
    [check_hierarchical_cycles]. *)
let rec collect_param_refs known_params acc = function
  | EConst _ | EUnit _ -> acc
  | EIdent (name, _) when List.mem name known_params -> name :: acc
  | EIdent (_, _) -> acc
  | EIndex (_, items, _) ->
    List.fold_left (fun a item ->
      match item with
      | IPosn e | INamed (_, e) | IStage e -> collect_param_refs known_params a e
    ) acc items
  | EBinOp (_, l, r) ->
    let a = collect_param_refs known_params acc l in
    collect_param_refs known_params a r
  | EUnOp (_, e) -> collect_param_refs known_params acc e
  | (ESum (_, _, _, body, _) | ESumStages (_, _, body, _)) -> collect_param_refs known_params acc body
  | ECond (p, t, e) ->
    let a = collect_param_refs known_params acc p in
    let a = collect_param_refs known_params a t in
    collect_param_refs known_params a e
  | EFuncCall (_, args) ->
    List.fold_left (fun a (_, e) -> collect_param_refs known_params a e) acc args
  | EList es ->
    List.fold_left (fun a e -> collect_param_refs known_params a e) acc es
  | ERange (lo, hi) ->
    let a = collect_param_refs known_params acc lo in
    collect_param_refs known_params a hi
  | EObsAccess _ -> acc
  | ERunMember _ -> acc

(** Reports E201 for a `let` defined in terms of itself, directly or through
    another binding.

    A `let` is inlined at its use site by looking the name up and resolving
    its body, and resolution carries no visiting set, so a cyclic `let`
    (`let a = a + 1.0`) would recurse without bound: the compiler would not
    terminate and would print nothing.

    The check is a pre-pass over the reference graph rather than a visiting
    set threaded through resolution, for two reasons. The full cycle can be
    named only from the graph: a visiting set records that it re-entered `a`,
    but not that it went `a → b → a`, and for a mutual cycle the other half is
    what the reader needs. And every `let` is on the graph, so no resolution
    path can reach an unchecked cycle.

    Nodes on a cycle are recorded in [ctx.cyclic_lets]. The name classifiers
    ([classify_name], [classify_indexed_name]) give those a cyclic class, for
    which resolution substitutes the placeholder [Ir.Const 0.0] instead of
    descending. A `let` that only references a cyclic one is not itself
    cyclic: it inlines the placeholder and terminates.

    Only the body's own name references are edges. Index items (`C[a, child]`)
    are index tokens resolved by [index_item_to_str], never inlined, so a name
    appearing there is not a definition-cycle edge.

    Roots are walked in declaration order, not `Hashtbl.iter` order, so the
    reported cycle starts at the binding the user wrote first and the message
    is deterministic. *)
let check_let_cycles ctx =
  let is_def n = Hashtbl.mem ctx.let_tbl n || Hashtbl.mem ctx.derived_tbl n in
  let rec refs acc (e : expr) = match e with
    | EConst _ | EUnit _   -> acc
    | EIdent (n, _)        -> if is_def n then n :: acc else acc
    | EIndex (n, _, _)     -> if is_def n then n :: acc else acc
    | EBinOp (_, l, r)     -> refs (refs acc l) r
    | EUnOp (_, e)         -> refs acc e
    | (ESum (_, _, _, b, _) | ESumStages (_, _, b, _)) -> refs acc b
    | ECond (p, t, f)      -> refs (refs (refs acc p) t) f
    | EFuncCall (_, args)  -> List.fold_left (fun a (_, e) -> refs a e) acc args
    | EList es             -> List.fold_left refs acc es
    | ERange (lo, hi)      -> refs (refs acc lo) hi
    | EObsAccess _ | ERunMember _ -> acc
  in
  let adj = Hashtbl.create 16 in
  List.iter (fun (lb : let_binding) ->
    Hashtbl.replace adj lb.lname (List.sort_uniq compare (refs [] lb.lbody))
  ) ctx.let_bindings;
  List.iter (fun (dc : derived_compartment_decl) ->
    Hashtbl.replace adj dc.dcname (List.sort_uniq compare (refs [] dc.dcexpr))
  ) ctx.derived_decls;
  let visited  = Hashtbl.create 16 in
  let on_stack = Hashtbl.create 16 in
  let def_loc n =
    if Hashtbl.mem ctx.derived_tbl n then derived_loc ctx n else let_loc ctx n
  in
  let def_kind n =
    if Hashtbl.mem ctx.derived_tbl n then "derived compartment" else "let binding"
  in
  let rec dfs node path =
    if Hashtbl.mem on_stack node then begin
      (* [path] is innermost-first; the cycle is its prefix back to [node],
         reversed into source order, closed by [node] again. *)
      let rec prefix acc = function
        | []                   -> List.rev acc
        | n :: _ when n = node -> List.rev (n :: acc)
        | n :: rest            -> prefix (n :: acc) rest
      in
      let cycle = List.rev (prefix [] path) in
      List.iter (fun n -> Hashtbl.replace ctx.cyclic_lets n ()) cycle;
      let rendered = String.concat " -> " (cycle @ [node]) in
      let message =
        if List.length cycle <= 1 then
          Printf.sprintf "%s '%s' is defined in terms of itself" (def_kind node) node
        else if List.exists (Hashtbl.mem ctx.derived_tbl) cycle then
          Printf.sprintf "derived compartment definition cycle: %s" rendered
        else
          Printf.sprintf
            "let bindings form a definition cycle: %s" rendered
      in
      (* Located at [node], the binding at which the walk closed the cycle,
         the first name of the rendered cycle. *)
      Diagnostics.error ctx.diags
        ~code:"E201" ~loc:(def_loc node)
        ~message
        ~detail:(Printf.sprintf "cycle: %s" rendered)
        ~hint:"a `let` or derived compartment is evaluated algebraically, so it may not reference \
               itself — directly or through another binding. Break the cycle, \
               or make the recurrence explicit as a simulated compartment with an ODE."
        ()
    end
    else if not (Hashtbl.mem visited node) then begin
      Hashtbl.add on_stack node ();
      List.iter (fun n -> dfs n (node :: path))
        (Option.value ~default:[] (Hashtbl.find_opt adj node));
      Hashtbl.remove on_stack node;
      Hashtbl.add visited node ()
    end
  in
  List.iter (fun (lb : let_binding) -> dfs lb.lname []) ctx.let_bindings;
  List.iter (fun (dc : derived_compartment_decl) -> dfs dc.dcname []) ctx.derived_decls

(** Reports E236 for a parameter whose prior refers to itself, directly or
    through the priors of other parameters. An edge is a parameter named in a
    prior's arguments ([collect_param_refs]); a chain of hyperpriors of any
    depth without a cycle is accepted. *)
let check_hierarchical_cycles ctx =
  let known_params = List.filter_map (function
    | PScalar  { pname; _ } -> Some pname
    | PIndexed { pname; _ } -> Some pname
  ) ctx.param_decls in
  (* Build adjacency: param → list of params its prior references. *)
  let adj = Hashtbl.create 16 in
  List.iter (fun pd ->
    let (pname, pprior) = match pd with
      | PScalar  { pname; pprior; _ } -> (pname, pprior)
      | PIndexed { pname; pprior; _ } -> (pname, pprior)
    in
    match pprior with
    | None -> Hashtbl.replace adj pname []
    | Some ps ->
      let refs = List.fold_left (fun acc (_, e) ->
        collect_param_refs known_params acc e
      ) [] ps.ps_args in
      Hashtbl.replace adj pname (List.sort_uniq compare refs)
  ) ctx.param_decls;

  let visited  = Hashtbl.create 16 in
  let on_stack = Hashtbl.create 16 in
  let rec dfs node path =
    if Hashtbl.mem on_stack node then begin
      (* [path] is innermost-first and contains the cycle back to [node]. *)
      let cycle_nodes =
        let rec take_from acc = function
          | [] -> List.rev acc
          | n :: _ when n = node -> List.rev (n :: acc)
          | n :: rest -> take_from (n :: acc) rest
        in take_from [] path
      in
      let desc =
        if List.length cycle_nodes <= 1 then
          Printf.sprintf "parameter '%s' references itself in its prior" node
        else
          Printf.sprintf "cycle in hierarchical prior references: %s -> %s"
            (String.concat " -> " cycle_nodes) node
      in
      Diagnostics.error ctx.diags
        ~code:"E236"
        ~loc:Diagnostics.no_loc
        ~message:desc
        ~hint:"hierarchical priors must form a DAG: hyperparents declared \
               independently, leaves reference them"
        ()
    end
    else if not (Hashtbl.mem visited node) then begin
      Hashtbl.add on_stack node ();
      let neighbours = try Hashtbl.find adj node with Not_found -> [] in
      List.iter (fun n -> dfs n (node :: path)) neighbours;
      Hashtbl.remove on_stack node;
      Hashtbl.add visited node ()
    end
  in
  Hashtbl.iter (fun node _ -> dfs node []) adj

(* ── Origin / shadowing checks ────────────────────────────────────────────── *)

(** Validates the top-level `origin = date("...")` string, reporting E223 for
    one that is malformed or names a date that does not exist. It runs before
    `origin_rata_die` or any `date()` conversion derives a value from the
    origin, which would otherwise be computed from the bad date without a
    diagnostic. *)
let check_origin ctx =
  match ctx.origin with
  | None -> ()
  | Some s ->
    (match parse_iso_date s with
     | Ok _ -> ()
     | Error msg ->
       Diagnostics.error ctx.diags ~code:"E223" ~loc:Diagnostics.no_loc
         ~message:(Printf.sprintf "origin: %s" msg)
         ~hint:"origin must be a calendar date YYYY-MM-DD with month \
                01..12 and a day valid for that month (leap-aware)"
         ())

(** Drain the per-site tallies: one diagnostic per source site whose check fired
    at some instantiation. Runs after every resolution in the expander, so the
    counts are final: a site that fires for 37 of 400 instantiations reports
    both numbers, and a site that never fires reports nothing. *)
let flush_site_tallies ctx =
  List.iter (fun ((l, _), st) ->
    match st.st_first with
    | None -> ()
    | Some (env, found) ->
      let first_binding = match env with
        | _ :: _ ->
          (* [env] is innermost-first; render outermost-first, as written. *)
          Some (String.concat ", "
                  (List.rev_map (fun (k, lvl) -> Printf.sprintf "%s = %s" k lvl) env))
        | [] -> None      (* an unindexed site: one instantiation, nothing to name *)
      in
      let loc = diag_loc_of_ast_ctx ctx l in
      (match st.st_check with
       | Empty_reduction { var; dim } ->
         Diagnostics.warning ctx.diags
           ~code:"W202" ~loc
           ~message:(Printf.sprintf
             "reduction guard selected no levels of '%s' for %d of %d instantiation%s"
             dim st.st_hits st.st_total
             (if st.st_total = 1 then "" else "s"))
           ?detail:(Option.map (fun b -> "first affected binding: " ^ b) first_binding)
           ~hint:(Printf.sprintf
             "`sum(%s in %s where …, …)` contributes 0 there, so the enclosing term \
              drops out of the rate entirely; check the predicate, or restrict the \
              outer index to the strata it applies to"
             var dim)
           ()
       | Proportion_outside { stream } ->
         let shown =
           let n = List.length found in
           let first3 = List.filteri (fun i _ -> i < 3) found in
           String.concat ", " (List.map (Printf.sprintf "'%s'") first3)
           ^ (if n > 3 then Printf.sprintf " and %d more" (n - 3) else "") in
         let rows =
           if st.st_total = 1 then None
           else Some (Printf.sprintf "on %d of %d stream rows%s" st.st_hits
                        st.st_total
                        (match first_binding with
                         | Some b -> "; first affected binding: " ^ b
                         | None -> "")) in
         Diagnostics.error ctx.diags
           ~code:"E357" ~loc
           ~message:(Printf.sprintf
             "observation '%s': the numerator of `prevalence(...)` counts %s, \
              which the denominator does not contain — the result is not a \
              proportion of `among`"
             stream shown)
           ?detail:rows
           ~hint:"every cell counted in `of` must also be counted in `among`. \
                  Index both sides by the same strata (`prevalence(of = \
                  I[a], among = N_local[a])`), or, for a ratio of two \
                  unrelated quantities, write the division directly \
                  (`projected = X / Y`), which is not checked"
           ())
  ) (List.rev ctx.site_tallies)

(** Emit W103 for any let binding whose name also appears as a stratum value. *)
let check_shadowing ctx =
  let all_strat_vals = List.concat_map (fun sd ->
    (* An undeclared stratify dimension is E214 from [resolve_dimensions]; it
       simply contributes no stratum values to shadow. *)
    let vs = dim_levels_or_empty ctx sd.sdim in
    List.map (fun v -> (v, sd.sdim)) vs
  ) ctx.stratifies in
  List.iter (fun lb ->
    match List.assoc_opt lb.lname all_strat_vals with
    | None -> ()
    | Some dim ->
      Diagnostics.warning ctx.diags
        ~code:"W103"
        ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "let binding '%s' shadows stratum value '%s' in dimension '%s'. \
           This is allowed but consider renaming."
          lb.lname lb.lname dim)
        ()
  ) ctx.let_bindings

(** Does binder [v] occur in a `where` predicate? A predicate names index
    variables directly (never expressions), so this is a name comparison. *)
let rec guard_mentions v = function
  | GEq (a, b) | GNeq (a, b) -> a = v || b = v
  | GTab (_, idxs, _, operand) ->
    List.mem v idxs || (match operand with GoName n -> n = v | GoNum _ -> false)
  | GAnd (g1, g2) | GOr (g1, g2) -> guard_mentions v g1 || guard_mentions v g2

(** Does binder [v] occur free in [e]? Descent stops at an inner `sum` that
    rebinds [v]: that occurrence belongs to the inner binder. E283 forbids
    the shadowing, so the arm matters only for a program that is already in
    error; it keeps the predicate a free-variable test rather than a text
    search.

    An index variable reaches an expression two ways: as `EIdent v` and as the
    base of an indexed reference, since `resolve_expr`'s EIndex arm resolves
    the base through [env] (`sum(c in compartments, c[a])`). Both count. *)
let rec expr_mentions v (e : expr) : bool =
  match e with
  | EIdent (n, _) -> n = v
  | EIndex (n, items, _) ->
    n = v
    || List.exists (function IPosn e | INamed (_, e) | IStage e -> expr_mentions v e) items
  | EBinOp (_, l, r)  -> expr_mentions v l || expr_mentions v r
  | EUnOp (_, e)      -> expr_mentions v e
  | ESum (bv, _, g, b, _) ->
    (* the inner binder's own guard is still in the outer scope *)
    (match g with Some g -> guard_mentions v g | None -> false)
    || (bv <> v && expr_mentions v b)
  | ESumStages (bv, _, b, _) -> bv <> v && expr_mentions v b
  | ECond (p, t, f)   ->
    expr_mentions v p || expr_mentions v t || expr_mentions v f
  | EFuncCall (_, args) -> List.exists (fun (_, e) -> expr_mentions v e) args
  | EList es          -> List.exists (expr_mentions v) es
  | ERange (lo, hi)   -> expr_mentions v lo || expr_mentions v hi
  | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> false

(** E283: reject a `sum` bound variable that shadows an enclosing index or
    bound variable.

    The same walk reports E334, a binder that the reduction never uses.
    `sum(a in age, I)` evaluates a body that does not depend on `a` once per
    level and adds the results: |age| copies of one term, which on a
    two-level dimension is a silent doubling. The walk already visits every
    binder with its own loc, so this needs no second pass.

    "Uses" means the guard or the body. A binder used only by the predicate is
    a real idiom (`sum(q in patch where dist[p,q] < 50 and q != p, 1.0)`
    counts in-radius neighbours) and stays legal.

    A shadowing binder never reaches the E334 arm: E283 fires first and the
    walk moves on, so one mistake gets one diagnostic. That ordering is pinned
    by a regression test. Resolution is first-match-wins (`resolve_expr`'s ESum arm
    prepends `(v, _) :: env`), so a shadowing `sum` silently rebinds: e.g.
    `sum(p in patch, …)` inside `infection[p in patch]` becomes a global sum
    over all patches instead of the per-stratum term, with no diagnostic. This
    is a silent-wrong result, so it is a hard error. Checked across every
    index-binding construct that carries a user expression: transitions, lets,
    init, observations, interventions, events, and forcing args. (ODE equations
    and the balance expr have no index binder, so they are exempt.)

    A binder that reuses a declared global name is reported by
    `resolve_expr`'s ESum arm instead: that diagnostic replaces the body's
    downstream E100s rather than adding another diagnostic for one mistake,
    and only the resolution site can decline to resolve the body.

    The loc is the `sum` binder's own. *)
let check_no_shadowing ctx =
  let report ~loc decl v =
    Diagnostics.error ctx.diags
      ~code:"E283"
      ~loc:(diag_loc_of_ast_ctx ctx loc)
      ~message:(Printf.sprintf
        "%s: sum variable '%s' shadows an enclosing binding of '%s'. \
         First-match-wins resolution would silently rebind it (turning a \
         per-stratum term into a global sum). Rename the sum variable."
        decl v v)
      ()
  in
  let report_unused ~loc decl v d =
    let n = List.length (dim_levels_or_empty ctx d) in
    Diagnostics.error ctx.diags
      ~code:"E334"
      ~loc:(diag_loc_of_ast_ctx ctx loc)
      ~message:(Printf.sprintf
        "%s: reduction binder '%s' is never used, so `sum(%s in %s, …)` adds \
         %d identical copies of its body"
        decl v v d n)
      ~hint:(Printf.sprintf
        "index the body by '%s' (e.g. `… I[%s] …`), or drop the reduction and \
         write the body on its own%s"
        v v
        (if n > 1 then Printf.sprintf " — as written it multiplies by %d" n
         else ""))
      ()
  in
  let rec walk decl bound (e : expr) =
    match e with
    | EConst _ | EUnit _ | EIdent _ -> ()
    | EIndex (_, items, _) ->
      List.iter (function IPosn e | INamed (_, e) | IStage e -> walk decl bound e) items
    | EBinOp (_, l, r) -> walk decl bound l; walk decl bound r
    | EUnOp (_, e) -> walk decl bound e
    | ESum (v, d, g, b, sum_loc) ->
      if List.mem v bound then report ~loc:sum_loc decl v
      else if not (expr_mentions v b
                   || (match g with Some g -> guard_mentions v g | None -> false))
      then report_unused ~loc:sum_loc decl v d;
      (* E217 over the sum's `where` predicate. [check_guards] walks
         only declaration guards; without this, a parameter or compartment
         name here is read by [eval_guard] as a literal level name, matches
         nothing, and silently drops the terms it was meant to select. *)
      Option.iter
        (check_guard_compile_time ctx ~loc:(diag_loc_of_ast_ctx ctx sum_loc)
           ~advice:"a sum predicate selects levels at compile time, so it \
                    can compare the sum variable only to other binders and \
                    dimension levels; move the value into the sum body"
           (Printf.sprintf "%s, sum(%s in %s where …)" decl v d)
           (v :: bound))
        g;
      walk decl (v :: bound) b
    | ESumStages (v, _, b, _) -> walk decl (v :: bound) b
    | ECond (p, t, f) -> walk decl bound p; walk decl bound t; walk decl bound f
    | EFuncCall (_, args) -> List.iter (fun (_, e) -> walk decl bound e) args
    | EList es            -> List.iter (walk decl bound) es
    | ERange (lo, hi)     -> walk decl bound lo; walk decl bound hi
    | EObsAccess _        -> ()
    | ERunMember _        -> ()
  in
  List.iter (fun (tr : transition_decl) ->
    let decl = Printf.sprintf "transition '%s'" tr.trname in
    let seed = loop_vars_of_indices tr.trindices in
    List.iter (walk decl seed) (trans_dynamics_exprs tr.trdyn);
    match tr.trdst with
    | DstBranch branches -> List.iter (fun (_, w) -> walk decl seed w) branches
    | DstSum _ -> ()
  ) ctx.transitions;
  List.iter (fun (lb : let_binding) ->
    walk (Printf.sprintf "let '%s'" lb.lname)
      (loop_vars_of_indices lb.lindices) lb.lbody
  ) ctx.let_bindings;
  List.iter (fun (ie : init_entry) ->
    List.iter
      (walk (Printf.sprintf "init '%s'" ie.icomp)
         (loop_vars_of_indices ie.ibindings))
      (init_value_exprs ie.ivalue)
  ) ctx.init_entries;
  List.iter (fun (od : obs_decl) ->
    let decl = Printf.sprintf "observation '%s'" od.oname in
    let seed = loop_vars_of_indices od.oindices in
    List.iter (fun (fl : obs_flow_let) ->
      let fl_vars = loop_vars_of_indices fl.ofl_indices in
      List.iter (fun v ->
        if List.mem v seed then
          let fl_decl = Printf.sprintf "flow binding '%s' in %s" fl.ofl_name decl in
          Diagnostics.error ctx.diags ~code:"E283"
            ~loc:(diag_loc_of_ast_ctx ctx fl.ofl_loc)
            ~message:(Printf.sprintf
              "%s: index binder '%s' shadows the stream binder '%s'"
              fl_decl v v)
            ~hint:"rename the flow binding's index variable so it does not \
                   shadow the stream header binder"
            ()
      ) fl_vars;
      walk decl (fl_vars @ seed) fl.ofl_body
    ) od.oflow_lets;
    (match od.oprojection with
     | Some (ProjDerived e) -> walk decl seed e
     | Some (ProjIncidence _) | None -> ());
    (match od.omeasurement with
     | Some om ->
       List.iter (fun (_, e) -> walk decl seed e) (likelihood_kwargs om.om_lik)
     | None -> ())
  ) ctx.obs_decls;
  let walk_action decl seed = function
    | ATransfer kwargs -> List.iter (fun (_, e) -> walk decl seed e) kwargs
    | ASet (_, _, e) | AAdd (_, _, e) -> walk decl seed e
  in
  (* interventions and events share intervention_decl (the same [p in dim]
     index binder + expr actions). *)
  List.iter (fun (iv : intervention_decl) ->
    List.iter
      (walk_action (Printf.sprintf "intervention '%s'" iv.ivname)
         (loop_vars_of_indices iv.ivindices)) iv.ivaction
  ) ctx.interv_decls;
  List.iter (fun (ev : intervention_decl) ->
    List.iter
      (walk_action (Printf.sprintf "event '%s'" ev.ivname)
         (loop_vars_of_indices ev.ivindices)) ev.ivaction
  ) ctx.event_decls;
  List.iter (fun (fd : func_decl) ->
    let decl = Printf.sprintf "forcing '%s'" fd.fname in
    let seed = loop_vars_of_indices fd.findices in
    List.iter (fun (_, fv) -> match farg_expr_opt fv with Some e -> walk decl seed e | None -> ()) fd.fargs
  ) ctx.func_decls

(** Warns W105 for the per-(p,q) coupling pattern: a transition indexed by
    two variables over the same dimension, one of which appears in the rate
    but in neither the source nor the destination stoichiometry. Such a
    transition expands to one transition per pair (P²−P with a `p != q`
    guard), each with its own flow accumulator. The form usually intended is
    one transition per stratum with a summed rate, `sum(q in dim where …,
    …)`. It is a warning because a model may want per-pair flows. *)
let check_quadratic_coupling ctx =
  let rec mentions v = function
    | EConst _ | EUnit _ -> false
    | EIdent (n, _) -> n = v
    | EIndex (n, items, _) ->
      n = v || List.exists (function IPosn e | INamed (_, e) | IStage e -> mentions v e) items
    | EBinOp (_, l, r) -> mentions v l || mentions v r
    | EUnOp (_, e) -> mentions v e
    | ESum (sv, _, g, b, _) ->
      if sv = v then false   (* inner sum rebinds v (E283); stop *)
      else (match g with Some g -> guard_mentions v g | None -> false) || mentions v b
    | ESumStages (sv, _, b, _) -> sv <> v && mentions v b
    | ECond (p, t, f) -> mentions v p || mentions v t || mentions v f
    | EFuncCall (_, args) -> List.exists (fun (_, e) -> mentions v e) args
    | EList es -> List.exists (mentions v) es
    | ERange (lo, hi) -> mentions v lo || mentions v hi
    | EObsAccess _ -> false
    | ERunMember _ -> false
  and guard_mentions v = function
    | GEq (a, b) | GNeq (a, b) -> a = v || b = v
    | GTab (_, idxs, _, operand) ->
      List.mem v idxs || (match operand with GoName n -> n = v | GoNum _ -> false)
    | GAnd (g1, g2) | GOr (g1, g2) -> guard_mentions v g1 || guard_mentions v g2
  in
  let stoich_ref_vars ((_, items) : stoich_ref) =
    List.filter_map (function
      | IPosn (EIdent (v, _)) | INamed (_, EIdent (v, _)) -> Some v
      | _ -> None) items
  in
  List.iter (fun (tr : transition_decl) ->
    let dims = List.filter_map (function
      | IBind (v, d) | IConsec (v, _, d) -> Some (v, d)
      | IComp _ | IStages _ -> None) tr.trindices in
    let count_dim d = List.length (List.filter (fun (_, d') -> d' = d) dims) in
    let stoich_vars =
      List.concat_map stoich_ref_vars tr.trsrc
      @ (match tr.trdst with
         | DstSum refs   -> List.concat_map stoich_ref_vars refs
         | DstBranch brs -> List.concat_map (fun (r, _) -> stoich_ref_vars r) brs)
    in
    let offending = List.exists (fun (v, d) ->
      count_dim d >= 2 && not (List.mem v stoich_vars)
      && List.exists (mentions v) (trans_dynamics_exprs tr.trdyn)
    ) dims in
    if offending then
      Diagnostics.warning ctx.diags ~code:"W105" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "transition '%s' is indexed by two levels of the same dimension where an \
           index appears only in the rate, not the stoichiometry. This generates one \
           transition per pair (O(P^2) transitions and flow columns). For coupling, \
           write one transition per stratum with a summed rate, e.g. \
           `sum(q in dim where dist[p,q] < r, ...)`." tr.trname) ()
  ) ctx.transitions

(* ── Surface time-typing over ordinary expressions ───────────────────────── *)

(** The time-typing checks that are not about one time position. A time
    position (a declaration field typed ['k Time_pos.t], a forcing keyword
    whose role is a time, a reduction's time argument) is judged by its
    kind's [Lower] function when it is lowered, and the walk here does not
    descend into one.

    It reports E320 for [time_unit = 'months] or ['years] with an
    [origin], a property of the axis rather than of a position, and E321
    (an instant plus or minus a calendar duration) and E360 (arithmetic an
    instant does not have) inside every ordinary expression: transition
    rates, ODE derivatives, value bounds and priors, [let] bodies, [init]
    values, intervention and event actions, forcing values, [balance] and
    quantity bodies. Last, it judges each [timepoints] entry as an instant.

    E320, E321 and E360 are rules about the calendar, and none of them fires
    in a model with no [origin]. *)
let check_surface_time_typing ctx =
  let anchored = ctx.origin <> None in

  (* ── E320: time_unit = 'months/'years with origin declared ──────── *)
  (if anchored then
    match ctx.time_unit with
    | Months | Years ->
      Diagnostics.error ctx.diags
        ~code:"E320"
        ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "`time_unit = '%s` cannot be combined with `origin = date(\"...\")` \
           — the date/number conversion would drift because a calendar \
           %s is not a constant number of days"
          (unit_lit_to_string ctx.time_unit)
          (match ctx.time_unit with Months -> "month" | Years -> "year" | _ -> ""))
        ~hint:Time_typing.hint_time_unit_months_with_origin
        ()
    | _ -> ());

  (* A time position inside an ordinary expression (a comparison with `t`, an
     offset from `t`, `value_at`'s time) is judged by its [Lower] function, so
     the walk does not descend into it. *)
  let walk ~loc ~context e =
    check_instant_arithmetic ~children:(Time_census.ordinary_children (census_env ctx)) ctx ~loc ~context e in

  (* ── transition rates ───────────────────────────────────────────────── *)
  List.iter (fun (tr : transition_decl) ->
    List.iter
      (walk ~loc:(diag_loc_of_ast_ctx ctx tr.trloc)
         ~context:(Printf.sprintf "transition '%s'" tr.trname))
      (trans_dynamics_exprs tr.trdyn)
  ) ctx.transitions;

  (* ── ODE derivatives ────────────────────────────────────────────────── *)
  List.iter (fun (od : ode_decl) ->
    walk ~loc:(diag_loc_of_ast_ctx ctx od.odspan)
      ~context:(Printf.sprintf "ODE d(%s)/dt" od.ocomp) od.oderiv
  ) ctx.ode_decls;

  (* ── parameter bounds & priors ──────────────────────────────────────── *)
  (* A bound's classifier does not leak to uses of the parameter, but a
     bound that itself contains `date(...) + <calendar>` is malformed. *)
  List.iter (fun pd ->
    let ploc = match pd with PScalar s -> s.ploc | PIndexed s -> s.ploc in
    let loc = diag_loc_of_ast_ctx ctx ploc in
    let pbounds = match pd with PScalar s -> s.pbounds | PIndexed s -> s.pbounds in
    (match pbounds with
     | Some (Value_bounds (lo, hi)) ->
       walk ~loc ~context:"parameter bound" lo;
       walk ~loc ~context:"parameter bound" hi
     (* Instant and length bounds are time positions, judged by [Lower]. *)
     | Some (Instant_bounds _ | Length_bounds _) | None -> ());
    let pname = match pd with PScalar s -> s.pname | PIndexed s -> s.pname in
    let pprior = match pd with PScalar s -> s.pprior | PIndexed s -> s.pprior in
    let pkind = match pd with PScalar s -> s.pkind | PIndexed s -> s.pkind in
    (match pprior with
     | Some ps ->
       List.iter (fun (k, e) ->
         (* An instant parameter's location arguments are date positions,
            judged by [Lower] ([check_expression_positions]). *)
         if not (pkind = PInstant && List.mem k Time_census.prior_location_args) then
           walk ~loc ~context:(Printf.sprintf "prior on '%s'" pname) e
       ) ps.ps_args
     | None -> ())
  ) ctx.param_decls;

  (* ── let bindings: walk their body so a let used in a non-Add context
       still surfaces an in-body calendar+instant. The case
       `let d = 6 'months; date(...) + d` is caught at the use site, where
       [Time_typing.classify] follows the name into [let_tbl]; this walk
       catches `let bad = date("2020-02-24") + 6 'months` itself. ── *)
  List.iter (fun (lb : let_binding) ->
    walk ~loc:(diag_loc_of_ast_ctx ctx lb.lloc)
      ~context:(Printf.sprintf "let binding '%s'" lb.lname) lb.lbody
  ) ctx.let_bindings;

  (* ── init values ────────────────────────────────────────────────────── *)
  List.iter (fun (ie : init_entry) ->
    List.iter
      (walk ~loc:(diag_loc_of_ast_ctx ctx ie.iloc)
         ~context:(Printf.sprintf "init '%s'" ie.icomp))
      (init_value_exprs ie.ivalue)
  ) ctx.init_entries;

  (* ── intervention and event actions ─────────────────────────────────── *)
  let check_actions (ivs : intervention_decl list) ~label =
    List.iter (fun (iv : intervention_decl) ->
      let loc = diag_loc_of_ast_ctx ctx iv.ivloc in
      List.iter (fun a -> match a with
       | ATransfer kws -> List.iter (fun (_, e) -> walk ~loc ~context:label e) kws
       | ASet (_, _, e) -> walk ~loc ~context:label e
       | AAdd (_, _, e) -> walk ~loc ~context:label e) iv.ivaction
    ) ivs
  in
  check_actions ctx.interv_decls ~label:"intervention";
  check_actions ctx.event_decls  ~label:"event";

  (* ── forcing keyword arguments ──────────────────────────────────────── *)
  (* The keywords whose role is a time are positions, judged by [Lower]. *)
  List.iter (fun (fd : func_decl) ->
    List.iter
      (walk ~loc:(diag_loc_of_ast_ctx ctx fd.fspan)
         ~context:(Printf.sprintf "forcing '%s'" fd.fname))
      (Time_census.Forcing_schema.value_exprs fd)
  ) ctx.func_decls;

  (* ── noise driver arguments ─────────────────────────────────────────── *)
  List.iter (fun (nd : noise_decl) ->
    List.iter
      (fun (_, e) ->
        walk ~loc:(diag_loc_of_ast_ctx ctx nd.ndloc)
          ~context:(Printf.sprintf "noise driver '%s'" nd.ndname) e)
      nd.ndargs
  ) ctx.noise_decls;

  (* ── derived compartments ───────────────────────────────────────────── *)
  List.iter (fun (dc : derived_compartment_decl) ->
    walk ~loc:(diag_loc_of_ast_ctx ctx dc.dcloc)
      ~context:(Printf.sprintf "derived compartment '%s'" dc.dcname) dc.dcexpr
  ) ctx.derived_decls;

  (* ── balance ────────────────────────────────────────────────────────── *)
  (match ctx.balance_decl with
   | Some bd ->
     walk ~loc:(diag_loc_of_ast_ctx ctx bd.bspan)
       ~context:(Printf.sprintf "balance '%s'" bd.bcomp) bd.bexpr
   | None -> ());

  (* ── quantities ─────────────────────────────────────────────────────── *)
  List.iter (fun (qd : quantity_decl) ->
    walk ~loc:(diag_loc_of_ast_ctx ctx qd.qd_loc)
      ~context:(Printf.sprintf "quantity '%s'" qd.qd_name) qd.qd_body
  ) ctx.quantity_decls;

  (* ── timepoints: judged as instants, then dropped (the block is not
       emitted) ── *)
  List.iter (fun (tp : timepoint_decl) -> Lower.timepoint ctx ~name:tp.tpname tp.tptime)
    ctx.timepoint_decls

(* The census's positions inside ordinary expressions — the operand compared
   with model time `t`, and an offset from `t` — judged by their kinds' [Lower]
   functions. Their values are the enclosing expressions', lowered whole by
   [resolve_expr]. *)
let check_expression_positions ctx (decls : declaration list) =
  let go (Time_pos.Any p) =
    let judge : type k. k Time_pos.t -> unit = fun p ->
      match p.Time_pos.kind with
      | Time_pos.Instant -> Lower.instant_in_expr ctx p
      | Time_pos.Runtime_offset -> Lower.runtime_offset_in_expr ctx p
      | Time_pos.Cadence | Time_pos.Span | Time_pos.Phase | Time_pos.Length -> ()
    in
    judge p
  in
  List.iter go (Time_census.in_expression_positions decls);
  (* A value given to an `instant` parameter: a scenario's `set`, a prior's
     location argument. *)
  List.iter (fun (context, p) -> Lower.instant_value ctx ~context p)
    (Time_census.value_positions decls)

(* ── Scenarios expansion ─────────────────────────────────────────────────── *)

(** One scenario of a [scenarios] block, its fields gathered and, once
    [resolve_parents] has run, merged with those of the scenario it
    [extends]. The expressions are not yet resolved, and the end time not
    yet lowered, so that a child's value can refer to its parent's. *)
type resolved_scen = {
  rs_name    : string;
      (** The scenario's name. *)
  rs_label   : string option;
      (** The display label; [None] uses the name. A child without one
          takes its parent's. *)
  rs_enable  : string list;
      (** Interventions to switch on, by family or instance name. A child's
          list is merged with its parent's, and a merge that changes the
          child's list is warning W310. *)
  rs_disable : string list;
      (** Interventions to switch off; merged like [rs_enable]. *)
  rs_set     : (string * expr) list;
      (** Parameter values to set, as unresolved expressions; the parent's
          entries come first, so a later entry for the same parameter wins. *)
  rs_scale   : (string * expr) list;
      (** Parameter multipliers, ordered like [rs_set]. *)
  rs_compose : string list;
      (** Other scenarios applied with this one; merged like [rs_enable]. *)
  rs_t_end   : Time_pos.instant Time_pos.t option;
      (** The scenario's [simulate { to }]: an instant position, lowered by
          [Lower.instant_horizon] after the merge, so it may be an
          observation anchor. A child without one takes its parent's. *)
  rs_parent  : string option;
      (** The scenario named by [extends], before merging; [None] after. *)
}

(** Closest-by-edit-distance scenario name suggestion for an unknown
    parent. Returns [None] if nothing is within 3 edits. *)
let suggest_scenario_name (candidates : string list) (target : string) : string option =
  let edit_distance a b =
    let la = String.length a and lb = String.length b in
    let m = Array.make_matrix (la + 1) (lb + 1) 0 in
    for i = 0 to la do m.(i).(0) <- i done;
    for j = 0 to lb do m.(0).(j) <- j done;
    for i = 1 to la do
      for j = 1 to lb do
        let cost = if a.[i-1] = b.[j-1] then 0 else 1 in
        m.(i).(j) <- min (min (m.(i-1).(j) + 1) (m.(i).(j-1) + 1)) (m.(i-1).(j-1) + cost)
      done
    done;
    m.(la).(lb)
  in
  candidates
  |> List.map (fun c -> (c, edit_distance target c))
  |> List.sort (fun (_, a) (_, b) -> compare a b)
  |> List.filter (fun (_, d) -> d <= 3)
  |> (function (name, _) :: _ -> Some name | [] -> None)

(* The source span of the scenario declared as [name]: where every diagnostic
   about that scenario points. [Diagnostics.no_loc] only for a name no
   scenario declares. *)
let scenario_loc ctx name =
  match List.find_opt (fun (sd : scenario_decl) -> sd.scname = name)
          ctx.scenario_decls with
  | Some sd -> diag_loc_of_ast_ctx ctx sd.scspan
  | None -> Diagnostics.no_loc

(** Merges a parent scenario's fields under the child's:
    - label and end time: the child's, if it gives one, else the parent's;
    - set and scale: the parent's entries followed by the child's, so on a
      repeated key the child's entry wins when the list is resolved;
    - enable, disable and compose: the parent's list followed by the child's,
      with repeats removed, keeping the first occurrence. Warning W310 is
      emitted when this differs from the child's own list.
    Expressions are not resolved here; [expand_scenarios] resolves them after
    the merge. *)
let merge_fields ctx ~child ~parent ~parent_name =
  (* Append-and-dedup: parent first, then child; keep first occurrence. *)
  let dedup_concat parent_list child_list =
    let seen = Hashtbl.create 4 in
    let combined = parent_list @ child_list in
    List.filter (fun x ->
      if Hashtbl.mem seen x then false
      else (Hashtbl.add seen x (); true)
    ) combined
  in
  let merged_enable  = dedup_concat parent.rs_enable  child.rs_enable  in
  let merged_disable = dedup_concat parent.rs_disable child.rs_disable in
  let merged_compose = dedup_concat parent.rs_compose child.rs_compose in
  (* A warning (Diagnostics has no info level) when the parent contributed
     entries beyond the child's own list: a child that declares
     `enable = [X]` meaning "only X" also enables its parent's entries. *)
  let changed name cl ml =
    if ml <> cl then
      Diagnostics.warning ctx.diags ~code:"W310"
        ~loc:(scenario_loc ctx child.rs_name)
        ~message:(Printf.sprintf
          "scenario '%s' inherits %s from '%s': resolved %s = [%s] \
           (child declared [%s])"
          child.rs_name name parent_name name
          (String.concat "; " ml) (String.concat "; " cl))
        ~hint:"`extends` appends parent's enable/disable/compose to the child's. \
               To remove a parent's intervention, put it in `disable`."
        ()
  in
  changed "enable"  child.rs_enable  merged_enable;
  changed "disable" child.rs_disable merged_disable;
  changed "compose" child.rs_compose merged_compose;
  {
    rs_name    = child.rs_name;
    rs_label   = (match child.rs_label with Some _ as l -> l | None -> parent.rs_label);
    rs_enable  = merged_enable;
    rs_disable = merged_disable;
    (* Keep both parent's and child's set entries in order so that the
       child's expression can reference the parent's resolved value.
       A repeated key is resolved by [Hashtbl.replace] in [expand_scenarios]'
       [resolve_fold] (the later entry wins). *)
    rs_set     = parent.rs_set   @ child.rs_set;
    rs_scale   = parent.rs_scale @ child.rs_scale;
    rs_compose = merged_compose;
    rs_t_end   = (match child.rs_t_end with Some _ as t -> t | None -> parent.rs_t_end);
    rs_parent  = None;  (* post-resolve *)
  }

(** A scenario's own fields as a {!resolved_scen}, before its parent is
    merged and with its expressions unresolved. A field given more than once
    is concatenated in source order, except label, end time and parent,
    where the last one given is kept. *)
let collect_own_fields (sd : scenario_decl) : resolved_scen =
  let label    = ref None in
  let enable   = ref [] in
  let disable  = ref [] in
  let set_ps   = ref [] in
  let scale_ps = ref [] in
  let compose  = ref [] in
  let t_end    = ref None in
  let parent   = ref None in
  List.iter (function
    | ScLabel s    -> label := Some s
    | ScEnable es  -> enable := !enable @ es
    | ScDisable ds -> disable := !disable @ ds
    | ScSet ps     -> set_ps := !set_ps @ ps
    | ScScale ps   -> scale_ps := !scale_ps @ ps
    | ScCompose cs -> compose := !compose @ cs
    | ScTEnd e     -> t_end := Some e
    | ScExtends p  -> parent := Some p
  ) sd.scfields;
  { rs_name = sd.scname;
    rs_label = !label;
    rs_enable = !enable;
    rs_disable = !disable;
    rs_set = !set_ps;
    rs_scale = !scale_ps;
    rs_compose = !compose;
    rs_t_end = !t_end;
    rs_parent = !parent;
  }

(** Follows one scenario's [extends] chain and merges each ancestor under it
    ({!merge_fields}). Reports E353 for a cycle, E354 for an unknown parent
    and E355 for a chain deeper than [max_depth]; each stops the descent at
    that scenario. Returns the merged scenario, its expressions still
    unresolved. *)
let resolve_parents ctx (decl_map : (string * scenario_decl) list) (own : resolved_scen)
    : resolved_scen =
  let max_depth = 5 in
  let rec go visiting depth scen =
    match scen.rs_parent with
    | None -> scen
    | Some parent_name ->
      if List.mem parent_name visiting then begin
        let chain = (scen.rs_name :: visiting |> List.rev) @ [parent_name] in
        Diagnostics.error ctx.diags ~code:"E353"
          ~loc:(scenario_loc ctx scen.rs_name)
          ~message:(Printf.sprintf "scenario extends cycle: %s"
                      (String.concat " → " chain))
          ~hint:"remove one of the `extends` in the cycle."
          ();
        { scen with rs_parent = None }   (* stop descent after error *)
      end
      else if depth >= max_depth then begin
        Diagnostics.error ctx.diags ~code:"E355"
          ~loc:(scenario_loc ctx scen.rs_name)
          ~message:(Printf.sprintf
            "scenario '%s' extends chain exceeds %d — refactor, or submit a \
             feature request for multi-parent composition"
            scen.rs_name max_depth)
          ~hint:"Chains longer than 5 are a code smell; factor common \
                 ancestors into shared base scenarios, or combine into one \
                 scenario if they're really the same configuration."
          ();
        { scen with rs_parent = None }
      end
      else begin
        match List.assoc_opt parent_name decl_map with
        | None ->
          let all_names = List.map fst decl_map in
          let hint = match suggest_scenario_name all_names parent_name with
            | Some s -> Printf.sprintf "Did you mean '%s'?" s
            | None -> "No scenario by that name is defined in this model."
          in
          Diagnostics.error ctx.diags ~code:"E354"
            ~loc:(scenario_loc ctx scen.rs_name)
            ~message:(Printf.sprintf "scenario '%s' extends unknown scenario '%s'"
                        scen.rs_name parent_name)
            ~hint:hint
            ();
          { scen with rs_parent = None }
        | Some parent_decl ->
          let parent_own = collect_own_fields parent_decl in
          let parent_resolved = go (scen.rs_name :: visiting) (depth + 1) parent_own in
          merge_fields ctx ~child:scen ~parent:parent_resolved ~parent_name
      end
  in
  go [] 0 own

let expand_scenarios ctx : Ir.preset list =
  (* Pass 1: build name → declaration lookup. *)
  let decl_map : (string * scenario_decl) list =
    List.map (fun sd -> (sd.scname, sd)) ctx.scenario_decls
  in

  (* Every name a scenario's enable, disable, compose, set or scale field
     gives is checked against the declared interventions, scenarios and
     parameters. A misspelt name would otherwise disable nothing and run the
     baseline, a wrong counterfactual when the scenario is selected at run
     time. The name sets are built once, before the IR build below. *)
  let intervention_names : (string, unit) Hashtbl.t =
    (* Accept both the family name ("sia") and every fully-expanded
       per-instance name ("sia_kano", "sia_lagos"). The runtime filter
       `resolve_enable_list` (rust/crates/cli/src/util.rs) accepts both an
       exact instance name and a family base_name, so a scenario that
       enables or disables a single expanded instance is legal. The instance
       names must match those [expand_scheduled_actions] builds: the same
       cartesian product, the same guard, the same `ivname ^ "_" ^ parts`. *)
    let t = Hashtbl.create (List.length ctx.interv_decls) in
    List.iter (fun (iv : intervention_decl) ->
      Hashtbl.replace t iv.ivname ();
      let combos =
      cartesian_product ~loc:(diag_loc_of_ast_ctx ctx iv.ivloc) iv.ivindices ctx in
      List.iter (fun env ->
        let pass_guard = match iv.ivguard with
          | None   -> true
          | Some g -> eval_guard ctx env g
        in
        if pass_guard then begin
          let parts = name_parts_from_bindings iv.ivindices env in
          let iv_name =
            if parts = [] then iv.ivname
            else iv.ivname ^ "_" ^ String.concat "_" parts
          in
          Hashtbl.replace t iv_name ()
        end
      ) combos
    ) ctx.interv_decls;
    t
  in
  let scenario_names : (string, unit) Hashtbl.t =
    let t = Hashtbl.create (List.length ctx.scenario_decls) in
    List.iter (fun (sd : scenario_decl) ->
      Hashtbl.replace t sd.scname ()
    ) ctx.scenario_decls;
    t
  in
  let parameter_names : (string, unit) Hashtbl.t =
    (* Accept both the family name ("N") and the fully-expanded
       per-stratum name ("N_rural", "N_urban"). The expansion table
       is populated by `build_lookup_tables` upstream of this call
       site (`ctx.expanded_param_tbl <- ept`). It covers indexed params
       of any arity — a multi-dim `mu[village, season]` contributes its
       cartesian-product cell names ("mu_kwaru_wet", …), so a scenario
       key naming a specific cell validates like any single-dim stratum. *)
    let t = Hashtbl.create (List.length ctx.param_decls) in
    List.iter (fun (pd : param_decl) ->
      let n = match pd with
        | PScalar  { pname; _ } -> pname
        | PIndexed { pname; _ } -> pname
      in
      Hashtbl.replace t n ()
    ) ctx.param_decls;
    Hashtbl.iter (fun k () -> Hashtbl.replace t k ()) ctx.expanded_param_tbl;
    t
  in
  let table_names tbl =
    Hashtbl.fold (fun k () acc -> k :: acc) tbl [] |> List.sort compare
  in
  let report_unknown ~code ~field ~scope ~scenario_name name names_tbl =
    Diagnostics.error ctx.diags
      ~code
      ~loc:(scenario_loc ctx scenario_name)
      ~message:(Printf.sprintf
        "scenario '%s': %s names unknown %s '%s'"
        scenario_name field scope name)
      ~hint:(match Hashtbl.find_opt ctx.let_tbl name with
        (* A model constant is not a parameter, so a scenario cannot set it. *)
        | Some lb when scope = "parameter" && let_is_typed_const lb ->
          Printf.sprintf
            "'%s' is a constant of the model (a typed `let`), not a parameter; \
             declare it in `parameters {}` to set it from outside" name
        | _ ->
          Printf.sprintf
            "declare %s '%s' first, or fix the typo. Available %ss: %s"
            scope name scope
            (let ns = table_names names_tbl in
             if ns = [] then "(none declared)" else String.concat ", " ns))
      ()
  in

  (* Pass 2: validate every scenario's field references.
     Performed on raw `own` (not after parent merge) so each error
     names the scenario that authored the bad reference, not its
     descendant — clearer for diagnostic-driven fixes. *)
  List.iter (fun sd ->
    let own = collect_own_fields sd in
    let name = sd.scname in
    (* `fitted` is reserved: it labels the no-overlay row (the fitted model,
       no scenario applied) in the `scenario` column emitted by `camdl
       predict`. A preset by that name would shadow the reserved value and make
       rows ambiguous. Reject it with a migration-style diagnostic that names the
       reservation and the fix (rename the scenario). *)
    if name = "fitted" then
      Diagnostics.error ctx.diags
        ~code:"E291"
        ~loc:(diag_loc_of_ast_ctx ctx sd.scspan)
        ~message:(Printf.sprintf
          "scenario name '%s' is reserved" name)
        ~hint:"`fitted` labels the no-overlay row (the fitted model, no \
               scenario applied) in the `scenario` column of `camdl \
               predict` output. Rename the scenario so it does not collide \
               with the reserved value."
        ();
    List.iter (fun n ->
      if not (Hashtbl.mem intervention_names n) then
        report_unknown ~code:"E267" ~field:"enable"
          ~scope:"intervention" ~scenario_name:name n intervention_names
    ) own.rs_enable;
    List.iter (fun n ->
      if not (Hashtbl.mem intervention_names n) then
        report_unknown ~code:"E267" ~field:"disable"
          ~scope:"intervention" ~scenario_name:name n intervention_names
    ) own.rs_disable;
    List.iter (fun n ->
      if not (Hashtbl.mem scenario_names n) then
        report_unknown ~code:"E269" ~field:"compose"
          ~scope:"scenario" ~scenario_name:name n scenario_names
    ) own.rs_compose;
    List.iter (fun (k, _) ->
      if not (Hashtbl.mem parameter_names k) then
        report_unknown ~code:"E268" ~field:"set"
          ~scope:"parameter" ~scenario_name:name k parameter_names
    ) own.rs_set;
    List.iter (fun (k, _) ->
      if not (Hashtbl.mem parameter_names k) then
        report_unknown ~code:"E268" ~field:"scale"
          ~scope:"parameter" ~scenario_name:name k parameter_names
    ) own.rs_scale
  ) ctx.scenario_decls;

  (* The explicit `at = [...]` trajectory-output times, if the model uses that
     schedule, plus the model horizon they are compared against. Resolved once,
     outside the per-scenario map: both are whole-model properties, and doing it
     per scenario would be O(N·|at|) for the same answer. `None` under a regular
     (`every =`) schedule, which enumerates all the way to whatever `t_end` the
     cell has and so is never made inert by a horizon override. *)
  let at_list =
    match ctx.output_decl with
    | Some { out_trajectories = Some ot; _ } ->
      (match ot.otschedule with
       | SchedAt (_ :: _ as ts) ->
         Some (Lower.instant_list_const ctx ~what:"an output time"
                 ~context:"output trajectories.at" ts)
       | _ -> None)
    | _ -> None
  in
  let t_end = sim_t_end_baked ctx in

  (* Pass 3: for each scenario, resolve parents then emit IR preset. *)
  List.map (fun sd ->
    let own = collect_own_fields sd in
    let resolved = resolve_parents ctx decl_map own in
    (* Expression resolution with parent-first semantics:
       parent's `set` values become bindings for the child's set
       expressions. Fold left-to-right, substituting any EIdent that
       matches a prior name with its resolved numeric value. This
       bypasses ctx.let_bindings (which is finalized at compile start)
       and keeps the substitution scoped to this scenario. *)
    let rec subst bindings expr =
      match expr with
      | EConst _ | EUnit _ -> expr
      | EIdent (n, _) when List.mem_assoc n bindings ->
        EConst (List.assoc n bindings)
      | EIdent _ -> expr
      | EUnOp (op, e) -> EUnOp (op, subst bindings e)
      | EBinOp (op, l, r) -> EBinOp (op, subst bindings l, subst bindings r)
      | EFuncCall (name, args) ->
        EFuncCall (name, List.map (fun (k, e) -> (k, subst bindings e)) args)
      | other -> other
    in
    (* Left-to-right fold with overwrite-on-duplicate. Each expression
       is substituted using every prior binding (so a child's
       `beta = beta * 1.5` reads the parent's resolved beta), then
       resolved to a float. When the same key appears twice, as it does
       whenever a child overrides a parent's set, the later value wins in
       the final output. First-seen order is preserved. *)
    let resolve_fold vs =
      (* [bindings] is kept most-recent-first, so the [List.assoc] in [subst]
         reads the latest value of each key without rebuilding the list on
         every step. *)
      let map = Hashtbl.create (List.length vs) in
      let order = ref [] in
      let bindings = ref [] in
      List.iter (fun (k, e) ->
        (* A value given to an `instant` parameter is a date: a calendar step
           there is its calendar date (the one-step calendar rule). *)
        let e = match Time_typing.param_kind_of_name (time_env ctx) k with
          | Some `Instant -> calendar_instant_expr ctx e
          | Some `Duration | None -> e
        in
        let e' = subst !bindings e in
        let v = resolve_float_expr ctx e' in
        if not (Hashtbl.mem map k) then order := k :: !order;
        Hashtbl.replace map k v;
        bindings := (k, v) :: !bindings
      ) vs;
      List.rev !order |> List.map (fun k -> (k, Hashtbl.find map k))
    in
    let set_vals   = resolve_fold resolved.rs_set in
    let scale_vals = resolve_fold resolved.rs_scale in
    (* A scenario may anchor its own horizon
       (`scenarios { s { simulate { to = last_obs + 8 'weeks } } }`), under
       the same contract as the model's: the anchor field carries it,
       `preset_t_end` is baked NaN so equality guards fail closed, and the
       resolver substitutes. *)
    let lowered_t_end =
      Option.map (fun p ->
        Lower.instant_horizon ctx ~what:"a scenario's `to`"
          ~context:(Printf.sprintf "scenario '%s' simulate.to" resolved.rs_name)
          ~anchor_what:(Printf.sprintf "scenario '%s'`s `simulate { to }`" resolved.rs_name)
          ~example:"`to = last_obs + 8 'weeks`" p) resolved.rs_t_end
    in
    let t_end_anchor_val = match lowered_t_end with
      | Some (Lower.At_anchor a) -> Some a
      | Some (Lower.At _ | Lower.At_expr _ | Lower.At_bad) | None -> None
    in
    let t_end_val = match lowered_t_end with
      | None -> None
      | Some (Lower.At_anchor _ | Lower.At_expr _ | Lower.At_bad) -> Some Float.nan
      | Some (Lower.At f) -> Some f
    in
    (* W106: under an explicit `at = [...]` output list, `output_times` emits
       exactly the listed times `<= t_end`. So a scenario's `to` has no effect
       precisely when it selects the same entries the model horizon would,
       i.e. when no listed time falls between the two horizons. Then the
       trajectory and every `quantities {}` reduction (which reduce over
       snapshots) are identical with and without the override.

       The comparison is against the model horizon, not against `max(at)`.
       "Past the last listed time" is a different and wrong test: with
       `simulate { to = 80 }`, `at = [0,30,60,90]` and a scenario `to = 200`,
       the override selects the entry at 90 that 80 excludes, so it changes
       both the trajectory and `final(...)`; warning there, and advising the
       author to drop it, would silently change their answer. The test also
       covers a `to` that truncates without dropping any listed time.

       Suppressed entirely when any observation stream carries an
       `emit_schedule`: observation emission follows the run horizon, so even
       a snapshot-inert `to` still moves the emitted series and any
       `observations.<stream>` quantity over it. "Changes nothing" would be
       false, and the advice to drop the `to` would silently change those
       numbers. *)
    let obs_axis_moves =
      List.exists (fun (o : obs_decl) -> o.oschedule <> None) ctx.obs_decls
    in
    (* Skipped when either horizon is anchored. W106 asks "does this
       scenario's `to` select the same `at` entries the model horizon would?",
       and once an anchor is involved that is not known at compile time: a
       comparison with the baked NaN would not answer it, and a warning could
       advise deleting an override that changes the result. *)
    let horizon_anchored = sim_to_is_anchored ctx || t_end_anchor_val <> None in
    (match t_end_val, at_list with
     | Some te, Some ats when te <> t_end && not obs_axis_moves
                              && not horizon_anchored ->
       let lo = Float.min te t_end and hi = Float.max te t_end in
       (* Selected sets differ iff some listed time lies in (lo, hi]. *)
       let changes = List.exists (fun a -> a > lo && a <= hi) ats in
       if not changes then
         Diagnostics.warning ctx.diags ~code:"W106"
           ~loc:(diag_loc_of_ast_ctx ctx sd.scspan)
           ~message:(Printf.sprintf
             "scenario '%s' sets `to = %g`, but the model emits only the times \
              listed in `at = [...]` and none of them lies between the model \
              horizon (%g) and %g. The scenario therefore records exactly the \
              same snapshots either way, so neither the trajectory nor any \
              `quantities {}` reduction changes. Add the times you want to the \
              `at` list, or drop the per-scenario `to`."
             resolved.rs_name te t_end te) ()
     | _ -> ());
    { Ir.preset_name    = resolved.rs_name;
      Ir.preset_label   = Option.value resolved.rs_label ~default:resolved.rs_name;
      Ir.preset_params  = set_vals;
      Ir.preset_enable  = resolved.rs_enable;
      Ir.preset_disable = resolved.rs_disable;
      Ir.preset_scale   = scale_vals;
      Ir.preset_compose = resolved.rs_compose;
      Ir.preset_t_end   = t_end_val;
      Ir.preset_t_end_anchor = t_end_anchor_val;
    }
  ) ctx.scenario_decls

(* ── Model structure ─────────────────────────────────────────────────────── *)

(** The declared transition an expanded transition name came from, found by
    prefix match against the declared names. Relies on the compiler
    invariant that expanded names are {base}_{stratum_parts} with '_'.

    The longest matching base wins. A model that declares both `foo` and
    `foo_bar` has expanded names such as `foo_bar_child` that match both;
    taking the first match in declaration order would attribute them to
    `foo`, and [model_structure]'s [transmission_transitions] and
    [infectious_compartments] would carry the wrong bases. *)
let find_base_trname ctx ename =
  List.sort (fun a b ->
    compare (String.length b.trname) (String.length a.trname)) ctx.transitions
  |> List.find_opt (fun td -> is_expansion_of ~base:td.trname ename)
  |> Option.map (fun td -> td.trname)

(** The declared compartment an expanded compartment name came from, by the
    same longest-prefix match as {!find_base_trname}: expanded compartment
    names are {base}_{dim_values}. *)
let find_base_compname ctx expanded_name =
  List.sort (fun a b ->
    compare (String.length b.cname) (String.length a.cname)) ctx.comp_decls
  |> List.find_opt (fun cd -> is_expansion_of ~base:cd.cname expanded_name)
  |> Option.map (fun cd -> cd.cname)

let build_model_structure ctx expanded_trs =
  (* A stratify dimension with no levels is an error here, not a `[]` default
     or a silent drop. `model_structure` is what
     `rust/crates/sim/src/lineage/deme.rs` reconstructs expanded cell names
     from: a missing dimension hits its defensive `None => break` and leaves
     every cell of the affected family at deme 0, silently mis-attributed in
     the `#[lineage]` line list. Both fields are also hashed into run
     identity, so dropping one re-keys the model's cached fits.

     The message is byte-identical to [resolve_dimensions]' E214, which fires
     from the declaration for the same defect: the two collapse to one
     diagnostic under the [List.sort_uniq] in [Diagnostics], so the user sees
     one error for one mistake, and this site still errors on its own if that
     check stops covering it. *)
  let dimensions = List.filter_map (fun sd ->
    match dim_values ctx sd.sdim with
    | Some vs -> Some { Ir.dim_name = sd.sdim; Ir.dim_values = vs }
    | None    ->
      Diagnostics.error ctx.diags
        ~code:"E214" ~loc:Diagnostics.no_loc
        ~message:(Printf.sprintf
          "stratify(by = '%s') has no levels: declare it in dimensions { %s = [...] }"
          sd.sdim sd.sdim)
        ();
      None
  ) ctx.stratifies in
  let base_compartments = List.map (fun cd -> cd.cname) ctx.comp_decls in
  let compartment_dims = List.map (fun cd ->
    (cd.cname, comp_dims ctx cd.cname)
  ) ctx.comp_decls in
  (* Collect Pop/PopSum names from the numerator of a rate expression.
     Descends through every subexpression that isn't strictly a
     denominator, so compartments that appear only in N = S+I+R
     (denominator) are excluded but compartments inside Sub/Min/Max/
     Pow/UnOp are included. For `beta * S * max(I - Q, 0) / N` this
     yields {S, I, Q}, not {S}. *)
  let rec collect_numerator_pops acc = function
    | Ir.Pop n -> n :: acc
    | Ir.PopSum ns -> ns @ acc
    | Ir.BinOp { op = Ir.Div; left; _ } ->
      (* The right operand is the denominator; its pops are not numerator
         contributions. *)
      collect_numerator_pops acc left
    | Ir.BinOp b ->
      collect_numerator_pops (collect_numerator_pops acc b.left) b.right
    | Ir.UnOp u -> collect_numerator_pops acc u.arg
    | Ir.Cond c ->
      collect_numerator_pops
        (collect_numerator_pops (collect_numerator_pops acc c.pred) c.then_)
        c.else_
    | Ir.TableLookup (_, args) ->
      List.fold_left collect_numerator_pops acc args
    | Ir.Const _ | Ir.UnitLiteral _ | Ir.Param _ | Ir.ConstRef _ | Ir.Time | Ir.Dt | Ir.Projected
    | Ir.ObsColumnRef _ | Ir.ObsFlowRef _ | Ir.ObsAnchor _ | Ir.TimeFunc _ | Ir.ForcingBasis _ -> acc
    | Ir.UncheckedDim u -> collect_numerator_pops acc u.inner
    (* Every term of a sum is a numerator contribution (like Add). *)
    | Ir.Reduce terms -> List.fold_left collect_numerator_pops acc terms
    | Ir.BindingRef _ -> acc
    | Ir.PerEvalRef _ -> failwith "PerEvalRef before LICM (gh#272 compiler invariant)"
  in
  let seen_tr  = Hashtbl.create 4 in
  let seen_inf = Hashtbl.create 4 in
  let transmission_transitions = ref [] in
  let infectious_compartments  = ref [] in
  List.iter (fun (t : Ir.transition) ->
    match t.metadata with
    | Some { Ir.origin_kind = Some "transmission"; Ir.source_compartment; _ } ->
      (match find_base_trname ctx t.name with
       | Some b when not (Hashtbl.mem seen_tr b) ->
         Hashtbl.add seen_tr b ();
         transmission_transitions := b :: !transmission_transitions
       | _ -> ());
      (* Infectious compartments = pops referenced in rate that are not the source. *)
      let src_base = Option.bind source_compartment (find_base_compname ctx) in
      let rate_pops = collect_numerator_pops [] t.rate in
      List.iter (fun pop_name ->
        match find_base_compname ctx pop_name with
        | Some b when Some b <> src_base && not (Hashtbl.mem seen_inf b) ->
          Hashtbl.add seen_inf b ();
          infectious_compartments := b :: !infectious_compartments
        | _ -> ()
      ) rate_pops
    | _ -> ()
  ) expanded_trs;
  { Ir.dimensions;
    Ir.compartment_dims;
    Ir.base_compartments;
    Ir.transmission_transitions = List.rev !transmission_transitions;
    Ir.infectious_compartments  = List.rev !infectious_compartments;
  }

(* ── L401 lint: discretization-correction with fixed time literal ──
   Catches the AST shape `(1 - exp(-RATE * Const c))` (or with `c * RATE`).
   The user almost always meant `dt` instead of the literal — pinning to
   a specific time literal makes the rate correct only when the runtime
   `--dt` matches that literal. See docs/dev/warning-catalog.md §L401. *)

let rec expr_contains_param_or_pop = function
  (* A model constant counts: `1 - exp(-omega * 1 'days)` is the same pinned
     discretization as with a parameter rate. *)
  | Ir.Param _ | Ir.ConstRef _ | Ir.Pop _ | Ir.PopSum _ -> true
  | Ir.BinOp { left; right; _ } ->
    expr_contains_param_or_pop left || expr_contains_param_or_pop right
  | Ir.UnOp { arg; _ } -> expr_contains_param_or_pop arg
  | Ir.Cond { pred; then_; else_ } ->
    expr_contains_param_or_pop pred
    || expr_contains_param_or_pop then_
    || expr_contains_param_or_pop else_
  | Ir.UncheckedDim u -> expr_contains_param_or_pop u.inner
  | Ir.TableLookup (_, args) -> List.exists expr_contains_param_or_pop args
  | Ir.Reduce terms -> List.exists expr_contains_param_or_pop terms
  | Ir.BindingRef _ -> false
  | Ir.PerEvalRef _ -> failwith "PerEvalRef before LICM (gh#272 compiler invariant)"
  | Ir.Const _ | Ir.UnitLiteral _ | Ir.Time | Ir.Dt | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _
  | Ir.ObsAnchor _ | Ir.TimeFunc _ | Ir.ForcingBasis _ -> false

(* A unit literal (`1 'days`) and an `unchecked_dim` around a literal are
   constants for L401 matching. *)
let as_const = function
  | Ir.Const c | Ir.UnitLiteral { value = c; _ } -> Some c
  | Ir.UncheckedDim { inner = Ir.Const c; _ } -> Some c
  | _ -> None

(* Strip an outer UnOp Neg if present, returning the inner expr. *)
let strip_neg = function
  | Ir.UnOp { op = Ir.Neg; arg } -> arg
  | e -> e

(* Detect `exp(arg)` where arg = -(RATE * Const) in either of two forms:
     - UnOp Neg around a Mul of RATE and Const;
     - Mul where one operand is negated and the other is a Const (or a unit
       literal).
   RATE must contain a parameter, model constant or population
   ([expr_contains_param_or_pop]), i.e. not be a pure literal. *)
let exp_arg_matches_neg_rate_times_const arg =
  let try_mul l r =
    (* Try: l is rate-bearing (possibly negated) and r is constant. *)
    let l_inner = strip_neg l in
    let r_inner = strip_neg r in
    match as_const l_inner, expr_contains_param_or_pop r_inner,
          as_const r_inner, expr_contains_param_or_pop l_inner with
    | Some c, true, _, _ -> Some c
    | _, _, Some c, true -> Some c
    | _ -> None
  in
  match arg with
  | Ir.UnOp { op = Ir.Neg; arg = Ir.BinOp { op = Ir.Mul; left; right } } ->
    try_mul left right
  | Ir.BinOp { op = Ir.Mul; left; right } ->
    (* Match `(-RATE) * Const` or `Const * (-RATE)` (Neg absorbed). *)
    let neg_left =
      match left with Ir.UnOp { op = Ir.Neg; _ } -> true | _ -> false in
    let neg_right =
      match right with Ir.UnOp { op = Ir.Neg; _ } -> true | _ -> false in
    if neg_left || neg_right then try_mul left right else None
  | _ -> None

(* Detect the canonical `1 - exp(-RATE * Const)` shape at this node. *)
let detect_l401_at_node = function
  | Ir.BinOp { op = Ir.Sub;
               left = Ir.Const c;
               right = Ir.UnOp { op = Ir.Exp; arg } }
    when c = 1.0 -> exp_arg_matches_neg_rate_times_const arg
  | _ -> None

let rec walk_expr_for_l401 ~on_match e =
  (match detect_l401_at_node e with
   | Some lit -> on_match lit
   | None -> ());
  match e with
  | Ir.BinOp { left; right; _ } ->
    walk_expr_for_l401 ~on_match left;
    walk_expr_for_l401 ~on_match right
  | Ir.UnOp { arg; _ } -> walk_expr_for_l401 ~on_match arg
  | Ir.Cond { pred; then_; else_ } ->
    walk_expr_for_l401 ~on_match pred;
    walk_expr_for_l401 ~on_match then_;
    walk_expr_for_l401 ~on_match else_
  | Ir.UncheckedDim u -> walk_expr_for_l401 ~on_match u.inner
  | Ir.TableLookup (_, args) ->
    List.iter (walk_expr_for_l401 ~on_match) args
  | Ir.Reduce terms -> List.iter (walk_expr_for_l401 ~on_match) terms
  | Ir.BindingRef _ -> ()
  | Ir.PerEvalRef _ -> failwith "PerEvalRef before LICM (gh#272 compiler invariant)"
  | Ir.Const _ | Ir.UnitLiteral _ | Ir.Param _ | Ir.ConstRef _ | Ir.Pop _ | Ir.PopSum _
  | Ir.Time | Ir.Dt | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _ | Ir.ObsAnchor _
  | Ir.TimeFunc _ | Ir.ForcingBasis _ -> ()

let lint_l401 ctx (expanded_trs : Ir.transition list) =
  (* Avoid duplicate emits when the same expanded transition rate fires
     the pattern more than once (e.g. β-correction used twice in a sum). *)
  let seen = Hashtbl.create 4 in
  List.iter (fun (t : Ir.transition) ->
    walk_expr_for_l401 t.rate ~on_match:(fun _lit ->
      if not (Hashtbl.mem seen t.name) then begin
        Hashtbl.add seen t.name ();
        Diagnostics.warning ctx.diags ~code:"L401" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf
            "transition '%s' rate uses a fixed time literal inside an Euler-correction \
             pattern `(1 - exp(-RATE * <literal>))` — likely meant `dt`"
            t.name)
          ~hint:("the canonical discretization-correct form is "
                 ^ "`(1 - exp(-RATE * dt)) / dt`; pinning to a literal "
                 ^ "makes the rate correct only when the runtime --dt "
                 ^ "matches that literal. See docs/dev/warning-catalog.md §L401.")
          ()
      end)
  ) expanded_trs

(* ── L403 lint: manual re-conversion of an already-rescaled rate forcing ──

   A forcing declared with a per-time tier-3 unit literal (`'per_day`,
   `'per_week`, `'per_month`, `'per_year`) has its stored values rescaled to
   the model `time_unit` at expand time ([unit_to_model_time]; spec §7
   "Required unit literal"). So `birthrate(t)` already returns a value in the
   model time unit: a `'per_year` forcing under `time_unit = 'days` is a
   per-day value at every reference site.

   A user who reads the `'per_year` annotation as a passive type tag and
   converts manually, `birthrate(t) * pop(t) / 365.25`, divides a second
   time, producing a rate about 365× too small. The dim-checker cannot catch
   it: dividing a rate (T⁻¹) by a bare dimensionless constant preserves the
   dimension, and the dim system tracks (P_exp, T_exp) but not the time
   scale, so per-year and per-day are the same dimension. Nothing at the use
   site shows the rescale; this lint reports it. A scale-aware dim system
   would catch the mistake by construction and is not attempted here.

   The lint fires only for a forcing that was rescaled at load: its declared
   dim is a rate (T⁻¹) and its unit differs from the model `time_unit`, so its
   rescale factor `s = unit_to_model_time ctx 1.0 funit ≠ 1.0`. A same-unit
   rate forcing (a `'per_day` forcing under `time_unit = 'days`, where `s = 1`
   and no conversion happened at load) is left alone: dividing it by a
   constant is not the double conversion. The matched divisor is checked
   against this forcing's own double-conversion magnitude `m = 1/s`, not a
   generic set of calendar constants, so a structural divisor that happens to
   equal a calendar constant (`import_rate('per_year)(t) / 12`, where `/12`
   is 12 provinces, not months) does not fire.

   Shape matched (post-expansion, per transition rate / hoisted binding body):
     - `Div` whose denominator is a bare `Const` c (not a unit literal:
       `1 'years` / `365 'days` is a UnitLiteral, and writing the divisor
       as a unit literal is the recommended fix, so it must not fire)
       with c ≈ m for the rate forcing referenced in the numerator subtree;
     - `Mul` by the reciprocal of m (a bare `Const c` with c ≈ 1/m = s, or an
       unfolded `Const 1 / Const m`) where the other operand references that
       rate forcing. (The lint runs inside `expand_detail`, before constant
       folding, so `1/365.25` is still `Div{Const 1, Const 365.25}`, not a single
       folded `Const`.)

   The magnitude `m` is the forcing's own `1/s` (a `'per_year` forcing under
   `time_unit = 'days` has `s = 1/365.2425`, so `m ≈ 365.2425`), matched within
   the relative band [l403_tol]. A `'per_week` forcing divided by 7, or a
   `'per_month` forcing divided by 30.44, for a reason other than a time
   conversion is indistinguishable from a double conversion and also fires.

   A warning rather than an error, because the magnitude match is a
   heuristic and camdl has no per-site way to suppress a diagnostic. See
   docs/dev/warning-catalog.md §L403. *)

(* Bare numeric constant only. A unit-annotated divisor (`1 'years`,
   `365 'days`) is a `UnitLiteral` and is the recommended fix, so it must
   not match. (`'ratio` literals lower to a bare `Const` and are correctly
   indistinguishable from a bare number here.) Distinct from L401's
   `as_const`, which deliberately also reads unit literals. *)
let as_bare_const = function
  | Ir.Const c -> Some c
  | _ -> None

(* Relative band within which a constant matches a forcing's magnitude: 0.5%,
   narrow enough that only a deliberate conversion constant matches. *)
let l403_tol = 0.005

(* c ≈ [expected] within the relative band (the `Div`-denominator case).
   [expected] is the referenced forcing's own double-conversion magnitude
   m = 1/s, not a member of a generic conversion-constant set. *)
let l403_div_magnitude_match c expected =
  c > 0.0 && expected > 0.0 && Float.abs (c -. expected) <= l403_tol *. expected

(* A multiplicative factor equal to the reciprocal of the forcing's magnitude
   [expected] (m = 1/s), i.e. the forcing's own rescale factor s. Two forms:
     - bare `Const c` with c ≈ 1/expected       (folded / hand-written reciprocal);
     - `Const a / Const m`, a ≈ 1, m ≈ expected  (unfolded `1/365.25`, since the
       lint runs pre-constant-fold). *)
let l403_reciprocal_match factor expected =
  match factor with
  | Ir.Const c when c > 0.0 && expected > 0.0 ->
    Float.abs (c -. (1.0 /. expected)) <= l403_tol *. (1.0 /. expected)
  | Ir.BinOp { op = Ir.Div; left = Ir.Const a; right = Ir.Const m } ->
    Float.abs (a -. 1.0) <= l403_tol && l403_div_magnitude_match m expected
  | _ -> false

(* First rate-dimensioned forcing name referenced anywhere in [e], if any.
   [is_rate_forcing] tests membership in the set of forcings whose declared
   dim is a rate (0, -1). A `BindingRef` numerator (a separately-hoisted `let`
   holding the forcing ref) is a known heuristic gap — not resolved here. *)
let rec l403_rate_forcing_in is_rate_forcing = function
  | Ir.TimeFunc name when is_rate_forcing name -> Some name
  | Ir.BinOp { left; right; _ } ->
    (match l403_rate_forcing_in is_rate_forcing left with
     | Some _ as r -> r
     | None -> l403_rate_forcing_in is_rate_forcing right)
  | Ir.UnOp { arg; _ } -> l403_rate_forcing_in is_rate_forcing arg
  | Ir.Cond { pred; then_; else_ } ->
    (match l403_rate_forcing_in is_rate_forcing pred with
     | Some _ as r -> r
     | None ->
       (match l403_rate_forcing_in is_rate_forcing then_ with
        | Some _ as r -> r
        | None -> l403_rate_forcing_in is_rate_forcing else_))
  | Ir.UncheckedDim u -> l403_rate_forcing_in is_rate_forcing u.inner
  | Ir.TableLookup (_, args) ->
    List.find_map (l403_rate_forcing_in is_rate_forcing) args
  | Ir.Reduce terms -> List.find_map (l403_rate_forcing_in is_rate_forcing) terms
  | Ir.TimeFunc _ | Ir.ForcingBasis _ | Ir.Const _ | Ir.UnitLiteral _ | Ir.Param _ | Ir.ConstRef _ | Ir.Pop _ | Ir.PopSum _
  | Ir.Time | Ir.Dt | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _ | Ir.ObsAnchor _
  | Ir.BindingRef _ -> None
  | Ir.PerEvalRef _ -> failwith "PerEvalRef before LICM (gh#272 compiler invariant)"

(* Detect the L403 shape rooted at [e]. [mags] maps each already-rescaled rate
   forcing (dim (0,-1), rescale factor s ≠ 1) to its own double-conversion magnitude
   m = 1/s; a forcing absent from [mags] is not a candidate (a non-rate forcing,
   or a same-unit rate forcing that was never rescaled). Returns
   [Some (forcing_name, magnitude)] for the diagnostic. *)
let detect_l403_at_node mags e =
  let is_rate_forcing name = Hashtbl.mem mags name in
  match e with
  | Ir.BinOp { op = Ir.Div; left = num; right = denom } ->
    (match as_bare_const denom with
     | Some c ->
       (match l403_rate_forcing_in is_rate_forcing num with
        | Some fname ->
          let expected = Hashtbl.find mags fname in
          if l403_div_magnitude_match c expected then Some (fname, c) else None
        | None -> None)
     | None -> None)
  | Ir.BinOp { op = Ir.Mul; left; right } ->
    let check factor other =
      match l403_rate_forcing_in is_rate_forcing other with
      | Some fname ->
        let expected = Hashtbl.find mags fname in
        if l403_reciprocal_match factor expected then Some (fname, expected)
        else None
      | None -> None
    in
    (match check left right with Some _ as r -> r | None -> check right left)
  | _ -> None

let rec walk_expr_for_l403 mags ~on_match e =
  (match detect_l403_at_node mags e with
   | Some (fname, mag) -> on_match fname mag
   | None -> ());
  match e with
  | Ir.BinOp { left; right; _ } ->
    walk_expr_for_l403 mags ~on_match left;
    walk_expr_for_l403 mags ~on_match right
  | Ir.UnOp { arg; _ } -> walk_expr_for_l403 mags ~on_match arg
  | Ir.Cond { pred; then_; else_ } ->
    walk_expr_for_l403 mags ~on_match pred;
    walk_expr_for_l403 mags ~on_match then_;
    walk_expr_for_l403 mags ~on_match else_
  | Ir.UncheckedDim u -> walk_expr_for_l403 mags ~on_match u.inner
  | Ir.TableLookup (_, args) ->
    List.iter (walk_expr_for_l403 mags ~on_match) args
  | Ir.Reduce terms ->
    List.iter (walk_expr_for_l403 mags ~on_match) terms
  | Ir.Const _ | Ir.UnitLiteral _ | Ir.Param _ | Ir.ConstRef _ | Ir.Pop _ | Ir.PopSum _
  | Ir.Time | Ir.Dt | Ir.Projected | Ir.ObsColumnRef _ | Ir.ObsFlowRef _ | Ir.ObsAnchor _
  | Ir.TimeFunc _ | Ir.ForcingBasis _ | Ir.BindingRef _ -> ()
  | Ir.PerEvalRef _ -> failwith "PerEvalRef before LICM (gh#272 compiler invariant)"

let lint_l403 ctx (transitions : Ir.transition list)
    (bindings : Ir.binding list) (time_functions : Ir.time_function list)
    (forcing_scales : (string * float) list) =
  (* Candidate forcings, mapped to their own double-conversion magnitude
     m = 1/s. A forcing qualifies only when both hold:
       1. its declared dimension is a rate (T⁻¹): a `'ratio` / `'count` /
          duration forcing is not a rate, so dividing it is not this mistake;
       2. its load-time rescale factor s ≠ 1.0, i.e. its unit differs from the
          model `time_unit`, so a conversion happened when its stored values
          were baked. A same-unit rate forcing (`'per_day` under
          `time_unit = 'days`) has s = 1.0 exactly, since
          `1.0 /. d *. d = 1.0` for each day count `d` in [days_per], and is
          excluded: there was no first conversion to double. *)
  let mags = Hashtbl.create 8 in
  List.iter (fun (tf : Ir.time_function) ->
    match tf.Ir.dim with
    | (0, -1) ->
      (match List.assoc_opt tf.Ir.name forcing_scales with
       | Some scale when scale <> 1.0 && scale > 0.0 ->
         Hashtbl.replace mags tf.Ir.name (1.0 /. scale)
       | _ -> ())
    | _ -> ()
  ) time_functions;
  if Hashtbl.length mags = 0 then ()   (* nothing to flag — skip the walk *)
  else begin
    (* Fire at most once per (site, forcing): a forcing divided twice in one
       expression must not double-emit, while two distinct bad forcings in the
       same site each surface. *)
    let seen = Hashtbl.create 8 in
    let emit ~site fname mag =
      let key = site ^ "|" ^ fname in
      if not (Hashtbl.mem seen key) then begin
        Hashtbl.replace seen key ();
        Diagnostics.warning ctx.diags ~code:"L403" ~loc:Diagnostics.no_loc
          ~message:(Printf.sprintf
            "%s divides the rate forcing '%s'(t) by the time-conversion constant \
             %g — but '%s' is declared as a per-time (rate) forcing and is \
             ALREADY rescaled to the model time_unit at load, so '%s'(t) returns \
             the model-time value; dividing by %g here applies the conversion a \
             SECOND time (rate ~%g× too small)"
            site fname mag fname fname mag mag)
          ~hint:(Printf.sprintf
            "drop the manual conversion — '%s'(t) is already in the model \
             time_unit, so use it directly. If you genuinely need a further \
             scale, write the factor as a dimensioned unit literal (not a bare \
             number) so the dim-checker can validate it. See \
             docs/dev/warning-catalog.md §L403 and spec §7 'Required unit literal'."
            fname)
          ()
      end
    in
    List.iter (fun (t : Ir.transition) ->
      walk_expr_for_l403 mags t.Ir.rate
        ~on_match:(emit ~site:(Printf.sprintf "transition '%s' rate" t.Ir.name))
    ) transitions;
    List.iter (fun (b : Ir.binding) ->
      walk_expr_for_l403 mags b.Ir.bexpr
        ~on_match:(emit ~site:(Printf.sprintf "binding '%s'" b.Ir.bname))
    ) bindings
  end

(** The compartments whose individuals carry identities for `#[lineage]`.

    The seed is the destination and the parent-pool compartments of every
    `#[lineage]` transition. The set is then closed under the transition
    graph: for every transition c1 → c2, if c1 is tracked, c2 is too. Cycles
    are handled (SIRS waning R→S: once R is tracked, R→S adds S), and the
    fixpoint iteration terminates because the tracked set is bounded by the
    compartment set. Returns the tracked compartments in compartment
    declaration order; the list is empty when no transition is `#[lineage]`,
    and the lineage subsystem then does nothing. *)
let compute_identity_tracked
    (compartments : Ir.compartment list)
    (transitions  : Ir.transition list) : string list =
  let module SS = Set.Make (String) in
  (* Seed from lineage events: destinations + parent pools. *)
  let seed =
    List.fold_left (fun acc (t : Ir.transition) ->
      match t.Ir.lineage with
      | None -> acc
      | Some l ->
        let acc =
          match t.Ir.metadata with
          | Some { Ir.dest_compartment = Some d; _ } -> SS.add d acc
          | _ -> acc
        in
        List.fold_left (fun acc (comp, _) -> SS.add comp acc)
          acc l.Ir.parent_pool_weights
    ) SS.empty transitions
  in
  (* Forward closure: c1 → c2 edges from transition metadata. Iterate to
     a fixpoint (handles cycles without infinite recursion). *)
  let edges =
    List.filter_map (fun (t : Ir.transition) ->
      match t.Ir.metadata with
      | Some { Ir.source_compartment = Some s; Ir.dest_compartment = Some d; _ } ->
        Some (s, d)
      | _ -> None
    ) transitions
  in
  let rec close tracked =
    let tracked' =
      List.fold_left (fun acc (s, d) ->
        if SS.mem s acc then SS.add d acc else acc
      ) tracked edges
    in
    if SS.equal tracked tracked' then tracked else close tracked'
  in
  let tracked = close seed in
  (* Stable order: follow compartment declaration order. *)
  List.filter_map (fun (c : Ir.compartment) ->
    if SS.mem c.Ir.name tracked then Some c.Ir.name else None
  ) compartments

(* ── `stage(...)` and `stages(...)` ──────────────────────────────────────── *)

(** How many residence locations a compartment has, read from the model as
    written. *)
type stage_site =
  | Staged of { dim : string; levels : string list; via : string }
      (** A [via erlang] law with more than one stage: the stage dimension
          the lowering will generate, its levels, and the [via] transition. *)
  | Single of string option
      (** One location: [via erlang(stages = 1, ...)] on the transition
          named, or no [via] law at all. *)
  | Hyper of string
      (** A [via hyper_erlang] law on the transition named. *)
  | Unreadable
      (** A [via] law whose arguments are reported as malformed where the law
          is lowered; nothing more is said about its stages. *)

(** The declared compartments with a [via] law, each with its {!stage_site}.
    Reads the [via] calls as written and reports nothing: the laws are
    validated where they are lowered ([via_spec_of_call]). *)
let via_stage_sites ctx : (string * stage_site) list =
  List.filter_map (fun (tr : transition_decl) ->
    match tr.trsrc, tr.trdyn with
    | [ (src, _) ], Via ("erlang", args) ->
      let site = match List.assoc_opt "stages" args with
        | Some (EConst f) ->
          (match Pos_int.of_float f with
           | Ok k when Pos_int.to_int k > 1 ->
             Staged { dim = via_stage_dim tr.trname;
                      levels = via_stage_levels (Pos_int.to_int k);
                      via = tr.trname }
           | Ok _ -> Single (Some tr.trname)
           | Error _ -> Unreadable)
        | _ -> Unreadable in
      Some (src, site)
    | [ (src, _) ], Via ("hyper_erlang", _) -> Some (src, Hyper tr.trname)
    | _ -> None) ctx.transitions

(** Replace every [stage(...)] reference and [stages(...)] binder by the form
    the rest of the compiler reads, and refuse a modeller-written index into,
    or binder over, a generated stage dimension.

    For a compartment whose [via erlang] law has more than one stage,
    [stage(E[a], 2)] becomes the reference [E[a, s2]] into the stage
    dimension the [via] lowering generates, and [st in stages(E)] a binder
    over that dimension. For a compartment with one location (no [via] law,
    or [stages = 1]), [stage(E[a], 1)] becomes [E[a]] and the binder is
    dropped, so its declaration has the single member it would have had.

    This runs on the declarations as the parser returned them, before the
    [via] lowering adds anything of its own. An index into a generated stage
    dimension that this pass finds was therefore written by the modeller,
    and is refused (E375, E376); the references the compiler writes later
    are never seen here. *)
let lower_stage_forms ctx : unit =
  let sites = via_stage_sites ctx in
  let is_compartment c = List.exists (fun cd -> cd.cname = c) ctx.comp_decls in
  let site_of comp : stage_site option =
    if not (is_compartment comp) then None
    else Some (Option.value ~default:(Single None) (List.assoc_opt comp sites)) in
  (* Every stage dimension a `via erlang` transition of this model generates
     or would generate at a larger stage count, with its compartment. *)
  let generated : (string * string) list =
    List.filter_map (fun (tr : transition_decl) ->
      match tr.trsrc, tr.trdyn with
      | [ (src, _) ], Via ("erlang", _) -> Some (via_stage_dim tr.trname, src)
      | _ -> None) ctx.transitions in
  let pop_dims comp =
    List.filter_map (fun (sd : stratify_decl) ->
      match sd.sonly with
      | None -> Some sd.sdim
      | Some only -> if List.mem comp only then Some sd.sdim else None)
      ctx.stratifies in
  (* The positions at which a `let` family is indexed by the stages of a
     compartment, from its binders as written. *)
  let let_stage_binders : (string * (int * string) list) list =
    List.filter_map (fun (lb : let_binding) ->
      let at = List.concat (List.mapi (fun i -> function
          | IStages (_, c) -> [ (i, c) ]
          | IBind _ | IConsec _ | IComp _ -> []) lb.lindices) in
      if at = [] then None else Some (lb.lname, at)) ctx.let_bindings in
  let error ~code ~(loc : loc) ~message ~hint =
    Diagnostics.error ctx.diags ~code ~loc:(diag_loc_of_ast_ctx ctx loc)
      ~message ~hint () in
  let stage_count_text comp = function
    | Staged { levels; via; _ } ->
      Printf.sprintf "'%s' has %d stages (`via erlang(stages = %d, ...)` on '%s')"
        comp (List.length levels) (List.length levels) via
    | Single (Some via) ->
      Printf.sprintf "'%s' has 1 stage (`via erlang(stages = 1, ...)` on '%s')"
        comp via
    | Single None ->
      Printf.sprintf "'%s' has no `via` dwell, and so 1 stage" comp
    | Hyper via ->
      Printf.sprintf "'%s' has a `via hyper_erlang(...)` dwell (on '%s')" comp via
    | Unreadable -> Printf.sprintf "the `via` law of '%s' is malformed" comp in
  let refuse_hyper ~loc ~written comp via =
    error ~code:"E373" ~loc
      ~message:(Printf.sprintf
        "`%s`: '%s' has a `via hyper_erlang(...)` dwell (on '%s'), for which \
         `stage(...)` and `stages(...)` are reserved"
        written comp via)
      ~hint:(Printf.sprintf
        "a location in a `hyper_erlang` dwell is a branch and a phase, which \
         these forms do not express yet. Name one branch stage by its \
         compartment name, or give '%s' a `via erlang(...)` dwell" comp) in
  let migration = "see `camdl docs language-changes`" in
  let refuse_generated_dim ~loc ~written ~replacement dim =
    let comp = List.assoc dim generated in
    error ~code:"E375" ~loc
      ~message:(Printf.sprintf
        "`%s` names '%s', the stage dimension the compiler generates for the \
         Erlang dwell of '%s'"
        written dim comp)
      ~hint:(Printf.sprintf
        "a generated stage dimension is no longer named in a model: %s — %s"
        (replacement comp) migration) in
  (* [vars]: each variable bound by `in stages(C)` in scope, with `C`.
     [comp_vars]: the variables bound by `in compartments`. [at]: the
     declaration, where a reference carries no span of its own. *)
  let rec expr vars comp_vars (at : loc) (e : expr) : expr =
    let go = expr vars comp_vars at in
    match e with
    | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> e
    | EIdent (v, l) when List.mem_assoc v vars ->
      stage_var_misused ~loc:(if l.line > 0 then l else at) v
        (List.assoc v vars) (Printf.sprintf "is read as a value (`%s`)" v);
      e
    | EIdent _ -> e
    | EIndex (n, items, l) ->
      let at' = if l.line > 0 then l else at in
      (match reference vars comp_vars at' n items with
       | [] when items <> [] -> EIdent (n, l)
       | items' -> EIndex (n, items', l))
    | EBinOp (op, a, b) -> EBinOp (op, go a, go b)
    | EUnOp (op, a) -> EUnOp (op, go a)
    | ESum (v, d, g, body, l) ->
      let at' = if l.line > 0 then l else at in
      if List.mem_assoc d generated then
        refuse_generated_dim ~loc:at' ~written:(Printf.sprintf "%s in %s" v d)
          ~replacement:(fun comp ->
            Printf.sprintf
              "write `sum(%s in stages(%s), ...)` with `stage(%s[...], %s)` in \
               the body, or the reference without a stage, which is the sum \
               over the stages" v comp comp v)
          d;
      Option.iter (guard vars at') g;
      ESum (v, d, g, expr (List.remove_assoc v vars) comp_vars at body, l)
    | ESumStages (v, comp, body, l) ->
      let at' = if l.line > 0 then l else at in
      let written = Printf.sprintf "%s in stages(%s)" v comp in
      let inner = expr ((v, comp) :: List.remove_assoc v vars) comp_vars at body in
      (match site_of comp with
       | None -> not_a_compartment ~loc:at' ~written comp; inner
       | Some (Hyper via) -> refuse_hyper ~loc:at' ~written comp via; inner
       | Some (Staged { dim; _ }) -> ESum (v, dim, None, inner, l)
       | Some (Single _ | Unreadable) -> inner)
    | ECond (p, a, b) -> ECond (go p, go a, go b)
    | EFuncCall ("stage", args) ->
      error ~code:"E369" ~loc:at
        ~message:(Printf.sprintf
          "`%s` is not a stage reference: `stage` takes a compartment \
           reference and a location" (surface_src e))
        ~hint:"write `stage(E[a], 2)`: one population cell of a compartment, \
               then the location, a whole number from 1 or a variable bound \
               by `in stages(E)`";
      ignore args;
      EConst 0.0
    | EFuncCall ("stages", args) ->
      error ~code:"E374" ~loc:at
        ~message:(Printf.sprintf
          "`%s` is read as a value: `stages(...)` is only the domain of a \
           binder" (surface_src e))
        ~hint:"write it after `in`, as in `move[st in stages(E)] : ...` or \
               `sum(st in stages(E), ...)`. There is no stage count to read: \
               an amount written for the whole compartment is divided over \
               its stages by the compiler";
      ignore args;
      EConst 0.0
    | EFuncCall (f, args) -> EFuncCall (f, List.map (fun (k, a) -> (k, go a)) args)
    | EList es -> EList (List.map go es)
    | ERange (a, b) -> ERange (go a, go b)

  and stage_var_misused ~loc v comp (how : string) =
    error ~code:"E372" ~loc
      ~message:(Printf.sprintf
        "'%s' is bound by `%s in stages(%s)` and %s" v v comp how)
      ~hint:(Printf.sprintf
        "a stage variable names a location in the dwell of '%s', not a level \
         of a dimension or a number: its one use is as the location in \
         `stage(%s[...], %s)`" comp comp v)

  and not_a_compartment ~loc ~written name =
    error ~code:"E374" ~loc
      ~message:(Printf.sprintf "`%s`: '%s' is not a compartment" written name)
      ~hint:"`stages(...)` takes the name of a declared compartment, as in \
             `st in stages(E)`"

  and guard vars (at : loc) (g : Ast.guard) : unit =
    let name n =
      if List.mem_assoc n vars then
        stage_var_misused ~loc:at n (List.assoc n vars)
          "is compared in a `where` predicate" in
    match g with
    | GEq (a, b) | GNeq (a, b) -> name a; name b
    | GTab (_, idx, _, _) -> List.iter name idx
    | GAnd (a, b) | GOr (a, b) -> guard vars at a; guard vars at b

  (* One index that is not a stage location. *)
  and item vars comp_vars (at : loc) ~(of_ : string) (it : index_item) : index_item =
    let misuse v =
      stage_var_misused ~loc:at v (List.assoc v vars)
        (Printf.sprintf "is used as an index of '%s'" of_) in
    match it with
    | IPosn (EIdent (v, _)) when List.mem_assoc v vars -> misuse v; it
    | INamed (d, EIdent (v, _)) when List.mem_assoc v vars && not (List.mem_assoc d generated) ->
      misuse v; it
    | INamed (d, e) when List.mem_assoc d generated ->
      refuse_generated_dim ~loc:at ~written:(Printf.sprintf "%s = %s" d (surface_src e))
        ~replacement:(fun comp ->
          Printf.sprintf "write the stage as `stage(%s[...], <location>)`" comp)
        d;
      it
    | IPosn e -> IPosn (expr vars comp_vars at e)
    | INamed (d, e) -> INamed (d, expr vars comp_vars at e)
    | IStage e -> IStage e   (* taken out by [reference] before this is reached *)

  (* The indices of one reference to [name], as the rest of the compiler
     reads them. *)
  and reference vars comp_vars (at : loc) (name : string) (items : index_item list)
      : index_item list =
    let location = List.find_map (function IStage e -> Some e | _ -> None) items in
    let plain = List.filter (function IStage _ -> false | _ -> true) items in
    let written () = surface_src (EIndex (name, items, dummy_loc)) in
    match location with
    | Some location ->
      let plain = List.map (item vars comp_vars at ~of_:name) plain in
      let dims = pop_dims name in
      (match site_of name with
       | None ->
         error ~code:"E369" ~loc:at
           ~message:(Printf.sprintf "`%s`: '%s' is not a compartment" (written ()) name)
           ~hint:"`stage(...)` takes one population cell of a declared \
                  compartment, written with the compartment's own name, and a \
                  location: `stage(E[a], 2)`";
         plain
       | Some _ when List.length plain <> List.length dims ->
         error ~code:"E369" ~loc:at
           ~message:(Printf.sprintf
             "`%s`: '%s' is stratified by [%s], and the reference indexes %d \
              of its %d population dimension%s"
             (written ()) name (String.concat ", " dims) (List.length plain)
             (List.length dims) (if List.length dims = 1 then "" else "s"))
           ~hint:(Printf.sprintf
             "a stage is a location within one population cell, so index \
              every population dimension: `stage(%s[%s], ...)`"
             name (String.concat ", " (List.map (fun d -> "<" ^ d ^ ">") dims)));
         plain
       | Some (Hyper via) -> refuse_hyper ~loc:at ~written:(written ()) name via; plain
       | Some Unreadable -> plain
       | Some ((Staged _ | Single _) as site) ->
         let named = List.exists (function INamed _ -> true | _ -> false) plain in
         let stage_item dim level =
           let e = EIdent (level, dummy_loc) in
           if named then INamed (dim, e) else IPosn e in
         let out_of_range () =
           error ~code:"E370" ~loc:at
             ~message:(Printf.sprintf "`%s`: %s" (written ())
               (stage_count_text name site))
             ~hint:(match site with
               | Staged { levels; _ } ->
                 Printf.sprintf
                   "a location in '%s' is a whole number from 1 to %d, or a \
                    variable bound by `in stages(%s)`"
                   name (List.length levels) name
               | _ ->
                 Printf.sprintf
                   "the only location in '%s' is 1, and `stage(%s, 1)` is the \
                    reference itself. A variable bound by `in stages(%s)` \
                    names it for any stage count"
                   name
                   (surface_src (if plain = [] then EIdent (name, dummy_loc)
                                 else EIndex (name, plain, dummy_loc)))
                   name);
           plain in
         (match location with
          | EConst f when Float.is_integer f ->
            let n = int_of_float f in
            (match site with
             | Staged { dim; levels; _ } when n >= 1 && n <= List.length levels ->
               plain @ [ stage_item dim (List.nth levels (n - 1)) ]
             | Single _ when n = 1 -> plain
             | _ -> out_of_range ())
          | EIdent (v, _) when List.mem_assoc v vars ->
            let bound = List.assoc v vars in
            if bound <> name then begin
              error ~code:"E371" ~loc:at
                ~message:(Printf.sprintf
                  "`%s`: '%s' ranges over the stages of '%s' (`%s in \
                   stages(%s)`), not of '%s'"
                  (written ()) v bound v bound name)
                ~hint:(Printf.sprintf
                  "%s. Bind a variable of its own over `stages(%s)`, or name \
                   the location by number"
                  (stage_count_text name site) name);
              plain
            end else
              (match site with
               | Staged { dim; _ } -> plain @ [ stage_item dim v ]
               | _ -> plain)
          | _ -> out_of_range ()))
    | None ->
      let lowered it = item vars comp_vars at ~of_:name it in
      let n = List.length plain in
      let last_name = match List.rev plain with
        | (IPosn (EIdent (v, _)) | INamed (_, EIdent (v, _))) :: _ -> Some v
        | _ -> None in
      (* The reference a stage level index stands for, as `stage(...)`. *)
      let refuse_level_index comp (levels : string list) =
        let pop = List.filteri (fun i _ -> i < n - 1) plain in
        let location = match last_name with
          | Some v ->
            (match List.find_index (fun l -> l = v) levels with
             | Some i -> EConst (float_of_int (i + 1))
             | None -> EIdent (v, dummy_loc))
          | None -> EIdent ("<location>", dummy_loc) in
        error ~code:"E376" ~loc:at
          ~message:(Printf.sprintf
            "`%s` indexes a stage of '%s' by its position in the generated \
             stage dimension"
            (written ()) comp)
          ~hint:(Printf.sprintf
            "write `%s` — %s"
            (surface_src (EIndex (comp, pop @ [ IStage location ], dummy_loc)))
            migration) in
      (match site_of name with
       | Some (Staged { levels; _ })
         when n = List.length (pop_dims name) + 1
              && List.for_all (function IPosn _ -> true | _ -> false) plain ->
         refuse_level_index name levels;
         List.map lowered plain
       | None when List.mem name comp_vars ->
         (* `c[a, s2]` under `c in compartments`: a stage level of some
            staged member. *)
         let staged_member =
           List.find_map (fun (comp, site) ->
             match site, last_name with
             | Staged { levels; _ }, Some v
               when n = List.length (pop_dims comp) + 1 && List.mem v levels ->
               Some (comp, levels)
             | _ -> None) sites in
         Option.iter (fun (comp, levels) -> refuse_level_index comp levels) staged_member;
         List.map lowered plain
       | _ ->
         (* A `let` family declared over the stages of a compartment is
            indexed by a stage variable of that compartment. *)
         (match List.assoc_opt name let_stage_binders with
          | None -> List.map lowered plain
          | Some at_positions ->
            List.concat (List.mapi (fun i (it : index_item) ->
              match List.assoc_opt i at_positions, it with
              | Some comp, IPosn (EIdent (v, _))
                when List.assoc_opt v vars = Some comp ->
                (match site_of comp with
                 | Some (Staged _) -> [ it ]
                 | _ -> [])
              | Some comp, _ ->
                error ~code:"E372" ~loc:at
                  ~message:(Printf.sprintf
                    "`%s`: '%s' is declared over `stages(%s)` at this index, \
                     which takes a variable bound by `in stages(%s)`"
                    (written ()) name comp comp)
                  ~hint:(Printf.sprintf
                    "bind the index where '%s' is used, as in \
                     `sum(st in stages(%s), %s[..., st])`" name comp name);
                [ it ]
              | None, _ -> [ lowered it ]) plain)))
  in
  (* The binders of one declaration: the binders the rest of the compiler
     reads, and the stage variables they bind. *)
  let binders ?(stages_refused : (string -> string * string) option) (at : loc)
      (ibs : index_binding list)
      : index_binding list * (string * string) list * string list =
    let vars = ref [] and comp_vars = ref [] in
    let generated_dim v d =
      if List.mem_assoc d generated then
        refuse_generated_dim ~loc:at ~written:(Printf.sprintf "%s in %s" v d)
          ~replacement:(fun comp ->
            Printf.sprintf "write `%s in stages(%s)`, and the stage as \
                            `stage(%s[...], %s)`" v comp comp v)
          d in
    let ibs = List.concat_map (fun ib ->
      match ib with
      | IBind (v, d) -> generated_dim v d; [ ib ]
      | IConsec (v, _, d) -> generated_dim v d; [ ib ]
      | IComp v -> comp_vars := v :: !comp_vars; [ ib ]
      | IStages (v, comp) ->
        let written = Printf.sprintf "%s in stages(%s)" v comp in
        vars := (v, comp) :: !vars;
        (match stages_refused with
         | Some why ->
           let where, hint = why comp in
           error ~code:"E374" ~loc:at
             ~message:(Printf.sprintf "`%s` binds %s" written where)
             ~hint;
           []
         | None ->
           match site_of comp with
           | None -> not_a_compartment ~loc:at ~written comp; []
           | Some (Hyper via) -> refuse_hyper ~loc:at ~written comp via; []
           | Some (Staged { dim; _ }) -> [ IBind (v, dim) ]
           | Some (Single _ | Unreadable) -> [])) ibs in
    (ibs, !vars, !comp_vars) in
  let stoich vars comp_vars at ((c, items) : stoich_ref) : stoich_ref =
    (c, reference vars comp_vars at c items) in
  let action vars comp_vars at = function
    | ATransfer kwargs ->
      ATransfer (List.map (fun (k, e) -> (k, expr vars comp_vars at e)) kwargs)
    | ASet (c, items, e) ->
      ASet (c, reference vars comp_vars at c items, expr vars comp_vars at e)
    | AAdd (c, items, e) ->
      AAdd (c, reference vars comp_vars at c items, expr vars comp_vars at e) in
  let transition (t : transition_decl) : transition_decl =
    let trindices, vars, comp_vars = binders t.trloc t.trindices in
    (* The stage binder goes last, where the lowering puts the one it adds,
       so the members are named with the stage level last (`shift_pre_s2`)
       and a flow reference to the transition finds them. *)
    let over_stages = function
      | IBind (_, d) -> List.exists (fun (_, site) ->
          match site with Staged { dim; _ } -> dim = d | _ -> false) sites
      | IConsec _ | IComp _ | IStages _ -> false in
    let trindices =
      List.filter (fun ib -> not (over_stages ib)) trindices
      @ List.filter over_stages trindices in
    List.iter (fun (_, comp) ->
      match site_of comp with
      | Some (Staged _) ->
        ctx.stage_families <- (t.trname, comp) :: ctx.stage_families
      | _ -> ()) vars;
    let e = expr vars comp_vars t.trloc in
    Option.iter (guard vars t.trloc) t.trguard;
    { t with
      trindices;
      trsrc = List.map (stoich vars comp_vars t.trloc) t.trsrc;
      trdst = (match t.trdst with
        | DstSum refs -> DstSum (List.map (stoich vars comp_vars t.trloc) refs)
        | DstBranch brs ->
          DstBranch (List.map (fun (r, w) ->
            (stoich vars comp_vars t.trloc r, e w)) brs));
      trdyn = (match t.trdyn with
        | Rate r -> Rate (e r)
        | Via (law, args) -> Via (law, List.map (fun (k, a) -> (k, e a)) args)) } in
  let intervention (iv : intervention_decl) : intervention_decl =
    let ivindices, vars, comp_vars = binders iv.ivloc iv.ivindices in
    Option.iter (guard vars iv.ivloc) iv.ivguard;
    { iv with ivindices;
              ivaction = List.map (action vars comp_vars iv.ivloc) iv.ivaction } in
  ctx.transitions <- List.map transition ctx.transitions;
  ctx.let_bindings <- List.map (fun (lb : let_binding) ->
    let lindices, vars, comp_vars = binders lb.lloc lb.lindices in
    { lb with lindices; lbody = expr vars comp_vars lb.lloc lb.lbody })
    ctx.let_bindings;
  ctx.init_entries <- List.map (fun (ie : init_entry) ->
    let ibindings, vars, comp_vars =
      binders ie.iloc ie.ibindings ~stages_refused:(fun comp ->
        ( "an index of an `init` entry, where a stage is not an index",
          Printf.sprintf
            "an initial value lands in stage 1; place one elsewhere with an \
             entry per location, `stage(%s, 2) = ...`" comp )) in
    { ie with ibindings;
              iindices = reference vars comp_vars ie.iloc ie.icomp ie.iindices;
              ivalue = map_init_value (expr vars comp_vars ie.iloc) ie.ivalue })
    ctx.init_entries;
  ctx.balance_decl <- Option.map (fun (bd : balance_decl) ->
    { bd with bexpr = expr [] [] bd.bspan bd.bexpr }) ctx.balance_decl;
  ctx.ode_decls <- List.map (fun (od : ode_decl) ->
    { od with oderiv = expr [] [] od.odspan od.oderiv }) ctx.ode_decls;
  ctx.obs_decls <- List.map (fun (od : obs_decl) ->
    let oindices, vars, comp_vars =
      binders od.oloc od.oindices ~stages_refused:(fun comp ->
        ( "an index of an observation stream, and data has no column for a \
           stage",
          Printf.sprintf
            "no measurement tells one stage of '%s' from another, so a \
             stream is not indexed by them. Declare one stream per location \
             it reads, with `projected = stage(%s, 1)`, or read the whole \
             compartment" comp comp )) in
    let e = expr vars comp_vars od.oloc in
    let oflow_lets = List.map (fun (fl : obs_flow_let) ->
      let fl_indices, fl_vars, fl_comp_vars =
        binders fl.ofl_loc fl.ofl_indices ~stages_refused:(fun comp ->
          ( "an index of a flow binding, and stages are summed inside `incidence(...)`",
            Printf.sprintf
              "a flow binding cannot be indexed by the generated stages of '%s'" comp )) in
      { fl with
        ofl_indices = fl_indices;
        ofl_body = expr (fl_vars @ vars) (fl_comp_vars @ comp_vars) fl.ofl_loc fl.ofl_body }
    ) od.oflow_lets in
    { od with
      oindices;
      oflow_lets;
      oprojection = (match od.oprojection with
        | Some (ProjDerived p) -> Some (ProjDerived (e p))
        | Some (ProjIncidence (tr, items)) ->
          Some (ProjIncidence
                  (tr, List.map (item vars comp_vars od.oloc ~of_:tr) items))
        | None -> None);
      omeasurement = Option.map (fun (om : obs_measurement) ->
        { om with om_lik = map_likelihood_kwargs e om.om_lik }) od.omeasurement })
    ctx.obs_decls;
  ctx.quantity_decls <- List.map (fun (qd : quantity_decl) ->
    let qd_indices, vars, comp_vars = binders qd.qd_loc qd.qd_indices in
    { qd with qd_indices; qd_body = expr vars comp_vars qd.qd_loc qd.qd_body })
    ctx.quantity_decls;
  ctx.func_decls <- List.map (fun (fd : func_decl) ->
    let findices, _, _ = binders fd.fspan fd.findices in
    { fd with findices }) ctx.func_decls;
  ctx.interv_decls <- List.map intervention ctx.interv_decls;
  ctx.event_decls  <- List.map intervention ctx.event_decls;
  ctx.reactive_decls <- List.map (fun (rx : reactive_decl) ->
    let rxindices, vars, comp_vars = binders rx.rxloc rx.rxindices in
    Option.iter (guard vars rx.rxloc) rx.rxguard;
    { rx with rxindices; rxaction = action vars comp_vars rx.rxloc rx.rxaction })
    ctx.reactive_decls;
  (* A generated stage dimension named where a declaration takes a dimension:
     a parameter or table axis, or a `stratify`. *)
  let refuse_axis ~loc ~written d =
    if List.mem_assoc d generated then
      refuse_generated_dim ~loc ~written
        ~replacement:(fun comp ->
          Printf.sprintf
            "nothing is declared over the stages of '%s'; a value that \
             differs by stage is written per location, with `stage(%s[...], 1)`, \
             `stage(%s[...], 2)`, ..." comp comp comp)
        d in
  List.iter (function
    | PIndexed { pname; pdims; ploc; _ } ->
      List.iter (fun d ->
        refuse_axis ~loc:ploc ~written:(Printf.sprintf "%s[%s]" pname d) d) pdims
    | PScalar _ -> ()) ctx.param_decls;
  List.iter (fun (lb : let_binding) ->
    List.iter (fun d ->
      refuse_axis ~loc:lb.lloc ~written:(Printf.sprintf "let %s : %s" lb.lname d) d)
      (Option.value ~default:[] lb.lshape)) ctx.let_bindings;
  List.iter (fun (td : table_decl) ->
    List.iter (fun (a : table_axis_decl) ->
      refuse_axis ~loc:td.tloc
        ~written:(Printf.sprintf "%s[%s]" td.tname a.ta_dim) a.ta_dim)
      td.taxes) ctx.table_decls;
  List.iter (fun (sd : stratify_decl) ->
    refuse_axis ~loc:sd.sspan ~written:(Printf.sprintf "stratify(by = %s)" sd.sdim)
      sd.sdim) ctx.stratifies

(* ── Top-level expand ─────────────────────────────────────────────────────── *)

(* ── Lets lowered on their own ─────────────────────────────────────────── *)

(** The state [resolve_expr] writes as it goes, saved so that lowering a [let]
    on its own leaves the model, its diagnostics and every later check exactly
    as they were. The hash tables are copies, restored in place, since other
    code holds the table itself. *)
type resolve_state = {
  rs_hoisted_rev   : (string * Ir.expr) list;
  rs_hoisted_tbl   : (string, unit) Hashtbl.t;
  rs_typed_uses    : (string * (int * int) * Ir.expr) list;
  rs_typed_seen    : (string * Ir.expr, unit) Hashtbl.t;
  rs_prior_sources : Dimcheck.prior_source list;
  rs_undeclared    : (string, unit) Hashtbl.t;
  rs_reads         : (string * string) list;
  rs_lowered       : (string * Ast.loc * Ast.expr, bool) Hashtbl.t;
  rs_diags         : Diagnostics.diagnostic list;
  rs_suppress      : bool;
}

let save_resolve_state ctx = {
  rs_hoisted_rev   = ctx.hoisted_rev;
  rs_hoisted_tbl   = Hashtbl.copy ctx.hoisted_tbl;
  rs_typed_uses    = ctx.typed_let_uses;
  rs_typed_seen    = Hashtbl.copy ctx.typed_let_seen;
  rs_prior_sources = ctx.prior_sources;
  rs_undeclared    = Hashtbl.copy ctx.reported_undeclared_dims;
  rs_reads         = ctx.reads;
  rs_lowered       = Hashtbl.copy ctx.lowered;
  rs_diags         = ctx.diags.Diagnostics.diags;
  rs_suppress      = ctx.suppress_hoist;
}

let restore_resolve_state ctx (rs : resolve_state) =
  let refill dst src = Hashtbl.reset dst; Hashtbl.iter (Hashtbl.replace dst) src in
  ctx.hoisted_rev <- rs.rs_hoisted_rev;
  ctx.hoisted_tbl <- rs.rs_hoisted_tbl;
  ctx.typed_let_uses <- rs.rs_typed_uses;
  refill ctx.typed_let_seen rs.rs_typed_seen;
  ctx.prior_sources <- rs.rs_prior_sources;
  ctx.reported_undeclared_dims <- rs.rs_undeclared;
  ctx.reads <- rs.rs_reads;
  refill ctx.lowered rs.rs_lowered;
  ctx.diags.Diagnostics.diags <- rs.rs_diags;
  ctx.suppress_hoist <- rs.rs_suppress

(** [use] resolved as a use site that binds no index, with hoisting
    suppressed so every [let] it reaches is inlined, and with every effect of
    the resolution undone. [Error] carries the message of the first error the
    resolution recorded. *)
let resolve_on_own ctx (use : expr) : (Ir.expr, string) result =
  let saved = save_resolve_state ctx in
  let n_before = List.length saved.rs_diags in
  ctx.suppress_hoist <- true;
  let result =
    match resolve_expr ctx [] use with
    | e ->
      let all = ctx.diags.Diagnostics.diags in
      (* Newest first: the first [length all - n_before] are this resolution's. *)
      let fresh = List.filteri (fun i _ -> i < List.length all - n_before) all in
      (match List.rev (List.filter (fun (d : Diagnostics.diagnostic) ->
                 d.severity = Diagnostics.Error) fresh) with
       | d :: _ -> Error d.Diagnostics.message
       | [] -> Ok (normalize_expr e))
    | exception (Failure m | Invalid_argument m) -> Error m
    | exception Not_found -> Error "a name the expression reads was not found"
  in
  restore_resolve_state ctx saved;
  result

(** Every [let] in [lbs], lowered on its own: one entry per name, and one per
    cell of an indexed [let]. Each is lowered by resolving a reference to it
    ([x], or [N[young]] for a cell), the path a use in a rate takes, so a
    [let] is lowered by one function here and at its uses. *)
let lower_lets_on_own ctx (lbs : let_binding list) : Ir.let_entry list =
  let entry name lowering = { Ir.le_name = name; Ir.le_lowering = lowering } in
  let of_result name = function
    | Ok e    -> entry name (Ir.LetLowered e)
    | Error m -> entry name (Ir.LetUnlowerable m)
  in
  let is_level v = Domain_registry.domains_containing_level ctx.domains v <> [] in
  List.concat_map (fun (lb : let_binding) ->
    let loc = lb.lloc in
    if Hashtbl.mem ctx.cyclic_lets lb.lname then
      [entry lb.lname (Ir.LetUnlowerable
         (Printf.sprintf "'%s' is on a definition cycle (E201)" lb.lname))]
    else match lb.lshape with
    | Some dims -> [entry lb.lname (Ir.LetShaped dims)]
    | None when lb.lindices = [] ->
      [of_result lb.lname (resolve_on_own ctx (EIdent (lb.lname, loc)))]
    | None ->
      match List.find_opt (fun v -> not (is_level v)) (unbound_index_idents lb) with
      | Some v -> [entry lb.lname (Ir.LetDependsOnUseSite v)]
      | None ->
        let var_of = function
          | IBind (v, _) | IConsec (v, _, _) | IComp v | IStages (v, _) -> v in
        List.map (fun env ->
          let levels = List.map (fun ib ->
              Option.value ~default:"?" (List.assoc_opt (var_of ib) env)) lb.lindices in
          let cell = String.concat "_" (lb.lname :: levels) in
          let use = EIndex (lb.lname,
                            List.map (fun l -> IPosn (EIdent (l, loc))) levels, loc) in
          of_result cell (resolve_on_own ctx use))
          (cartesian_product lb.lindices ctx))
    lbs


(** A [--define] lowered in the model's scope: its entry, or the error
    diagnostics its resolution recorded. [lb] is a scalar [let] parsed from
    the define's text. A define reads the model's names and not other
    defines. Its body is resolved directly, with hoisting suppressed and every
    effect of the resolution undone, so it adds nothing to the model but its
    entry; its declared kind, and its expression, are recorded for the
    dimension checker. *)
let lower_define ctx (lb : let_binding) : (Ir.let_entry, Diagnostics.diagnostic list) result =
  let loc = diag_loc_of_ast_ctx ctx lb.lloc in
  let taken =
    match classify_name ctx ~obs_aux_cols:[] ~suppress_hoist:true lb.lname with
    | Name_unresolved ->
      List.exists (fun (q : quantity_decl) -> q.qd_name = lb.lname) ctx.quantity_decls
    | _ -> true
  in
  if taken then
    Error [ Diagnostics.mk_error ~code:"E278" ~loc
              ~message:(Printf.sprintf "'%s' is already a name in the model" lb.lname)
              ~hint:"a `--define` adds a name for `camdl eval` to evaluate; \
                     choose a name the model does not declare, or evaluate the \
                     model's own name with `--expr`" () ]
  else begin
    let saved = save_resolve_state ctx in
    ctx.suppress_hoist <- true;
    ctx.diags.Diagnostics.diags <- [];
    let outcome =
      match resolve_expr ctx [] lb.lbody with
      | e -> Ok (normalize_expr e)
      | exception (Failure m | Invalid_argument m) ->
        Error [ Diagnostics.mk_error ~code:"E001" ~loc ~message:m () ]
    in
    let errors = List.filter (fun (d : Diagnostics.diagnostic) ->
        d.severity = Diagnostics.Error) (List.rev ctx.diags.Diagnostics.diags) in
    restore_resolve_state ctx saved;
    match outcome, errors with
    | Error ds, _ -> Error ds
    | Ok _, (_ :: _ as ds) -> Error ds
    | Ok e, [] ->
      let declared = match lb.lkind with
        | Some pk -> (match lb.ldim with Some d -> Some d | None -> Param_annot.kind_dim pk)
        | None -> None in
      ctx.define_dims <- (lb.lname, declared, e) :: ctx.define_dims;
      Ok { Ir.le_name = lb.lname; Ir.le_lowering = Ir.LetLowered e }
  end

let expand_reparameterizations ctx ~(constants : Ir.constant list) : Ir.reparameterization list =
  let scalar_params : (string, Ast.param_type) Hashtbl.t = Hashtbl.create 32 in
  let indexed_params = Hashtbl.create 16 in
  let all_param_names = Hashtbl.create 32 in
  List.iter (function
    | Ast.PScalar s ->
      Hashtbl.replace scalar_params s.pname s.pkind;
      Hashtbl.replace all_param_names s.pname ()
    | Ast.PIndexed p ->
      Hashtbl.replace indexed_params p.pname ();
      Hashtbl.replace all_param_names p.pname ()
  ) ctx.param_decls;
  let is_disallowed_reparam_kind = function
    | Ast.PCount -> Some "count"
    | Ast.PInstant -> Some "instant"
    | _ -> None
  in
  Hashtbl.iter (fun n _ -> Hashtbl.replace all_param_names n ()) ctx.expanded_param_tbl;
  let const_set = Hashtbl.create 16 in
  List.iter (fun (c : Ir.constant) -> Hashtbl.replace const_set c.c_name ()) constants;
  let comp_set = Hashtbl.create 16 in
  List.iter (fun (c : Ast.compartment_decl) -> Hashtbl.replace comp_set c.cname ()) ctx.comp_decls;
  let let_set = Hashtbl.create 16 in
  List.iter (fun (lb : Ast.let_binding) -> Hashtbl.replace let_set lb.lname ()) ctx.let_bindings;
  let func_set = Hashtbl.create 16 in
  List.iter (fun (f : Ast.func_decl) -> Hashtbl.replace func_set f.fname ()) ctx.func_decls;
  let table_set = Hashtbl.create 16 in
  List.iter (fun (t : Ast.table_decl) -> Hashtbl.replace table_set t.tname ()) ctx.table_decls;
  let noise_set = Hashtbl.create 16 in
  List.iter (fun (n : Ast.noise_decl) -> Hashtbl.replace noise_set n.ndname ()) ctx.noise_decls;

  let seen_maps = Hashtbl.create (List.length ctx.reparam_decls) in
  let dim_sites_rev = ref [] in

  let results = List.filter_map (fun (rp : Ast.reparam_decl) ->
    let ok = ref true in
    let map_loc = diag_loc_of_ast_ctx ctx rp.rp_loc in
    if Hashtbl.mem seen_maps rp.rp_name then begin
      ok := false;
      Diagnostics.error ctx.diags ~code:"E531" ~loc:map_loc
        ~message:(Printf.sprintf "reparameterization `%s` is declared more than once" rp.rp_name)
        ~hint:"give each reparameterization entry a unique name" ()
    end else
      Hashtbl.replace seen_maps rp.rp_name ();

    if Hashtbl.mem all_param_names rp.rp_name then begin
      ok := false;
      Diagnostics.error ctx.diags ~code:"E531" ~loc:map_loc
        ~message:(Printf.sprintf "reparameterization `%s` has the same name as a model parameter" rp.rp_name)
        ~hint:"rename the reparameterization; map names and parameter names share `[method.proposal]` keys in fit.toml" ()
    end;

    let seen_targets = Hashtbl.create (List.length rp.rp_replaces) in
    let target_names = List.map (fun (tname, tloc) ->
      let loc = diag_loc_of_ast_ctx ctx tloc in
      if Hashtbl.mem seen_targets tname then begin
        ok := false;
        Diagnostics.error ctx.diags ~code:"E531" ~loc
          ~message:(Printf.sprintf "reparameterization `%s` lists target parameter `%s` more than once in `replaces`" rp.rp_name tname)
          ~hint:"list each replaced parameter once" ()
      end else
        Hashtbl.replace seen_targets tname ();
      if Hashtbl.mem indexed_params tname then begin
        ok := false;
        Diagnostics.error ctx.diags ~code:"E530" ~loc
          ~message:(Printf.sprintf "reparameterization `%s` targets indexed parameter family `%s`, which is not supported" rp.rp_name tname)
          ~hint:"reparameterizations currently apply only to scalar model parameters" ()
      end else (match Hashtbl.find_opt scalar_params tname with
      | None ->
        ok := false;
        let hint =
          if Hashtbl.mem const_set tname then
            Printf.sprintf "`%s` is a model constant (`let`), not a parameter" tname
          else
            "list only scalar parameters declared in `parameters { ... }`"
        in
        Diagnostics.error ctx.diags ~code:"E530" ~loc
          ~message:(Printf.sprintf "reparameterization `%s` targets unknown scalar parameter `%s`" rp.rp_name tname)
          ~hint ()
      | Some tkind ->
        (match is_disallowed_reparam_kind tkind with
         | Some ks ->
           ok := false;
           Diagnostics.error ctx.diags ~code:"E530" ~loc
             ~message:(Printf.sprintf "reparameterization `%s` targets `%s` of kind `%s`, which is not supported" rp.rp_name tname ks)
             ~hint:"reparameterizations apply only to continuous kinds (`real`, `positive`, `rate`, `duration`, `probability`)" ()
         | None -> ()));
      tname
    ) rp.rp_replaces in

    let seen_coords = Hashtbl.create (List.length rp.rp_coords) in
    let ir_coords = List.mapi (fun idx (c : Ast.map_coord_decl) ->
      let loc = diag_loc_of_ast_ctx ctx c.mc_loc in
      if Hashtbl.mem seen_coords c.mc_name then begin
        ok := false;
        Diagnostics.error ctx.diags ~code:"E531" ~loc
          ~message:(Printf.sprintf "reparameterization `%s` declares coordinate `%s` more than once" rp.rp_name c.mc_name)
          ~hint:"give each coordinate in the map a unique name" ()
      end else
        Hashtbl.replace seen_coords c.mc_name ();
      (match is_disallowed_reparam_kind c.mc_kind with
       | Some ks ->
         ok := false;
         Diagnostics.error ctx.diags ~code:"E531" ~loc
           ~message:(Printf.sprintf "coordinate `%s` in reparameterization `%s` has kind `%s`, which is not supported"
                       c.mc_name rp.rp_name ks)
           ~hint:"coordinates must use a continuous kind (`real`, `positive`, `rate`, `duration`, `probability`)" ()
       | None -> ());
      (* One-namespace rule (E278): a coordinate cannot share a name with a
         reserved time variable (`t`/`dt`), parameter, compartment, let,
         forcing, table, or noise driver. *)
      let collision =
        if c.mc_name = "t" || c.mc_name = "dt" then Some "reserved time variable"
        else if Hashtbl.mem all_param_names c.mc_name then Some "parameter"
        else if Hashtbl.mem comp_set c.mc_name then Some "compartment"
        else if Hashtbl.mem let_set c.mc_name then Some "let binding"
        else if Hashtbl.mem func_set c.mc_name then Some "forcing"
        else if Hashtbl.mem table_set c.mc_name then Some "table"
        else if Hashtbl.mem noise_set c.mc_name then Some "noise driver"
        else None
      in
      (match collision with
       | Some what ->
         ok := false;
         Diagnostics.error ctx.diags ~code:"E278" ~loc
           ~message:(Printf.sprintf "coordinate `%s` in reparameterization `%s` collides with existing %s `%s`"
                       c.mc_name rp.rp_name what c.mc_name)
           ~hint:"choose a coordinate name that does not shadow a model parameter, compartment, let, forcing, table, or noise driver" ()
       | None -> ());
      { Ir.mc_local_id = idx;
        mc_name        = c.mc_name;
        mc_kind        = ir_param_kind_of_ast c.mc_kind;
        mc_dimension   = c.mc_dim; }
    ) rp.rp_coords in

    let k_targets = List.length target_names in
    let k_coords = List.length ir_coords in
    if k_targets <> k_coords then begin
      ok := false;
      Diagnostics.error ctx.diags ~code:"E532" ~loc:map_loc
        ~message:(Printf.sprintf "reparameterization `%s` replaces %d parameter(s) but declares %d coordinate(s)"
                    rp.rp_name k_targets k_coords)
        ~hint:"a reparameterization must be square: declare one coordinate per replaced parameter" ()
    end;

    (* Resolve one assignment block (`to_model` or `from_model`), returning
       raw pre-lowered IR expressions (for linear-size dimcheck preserving
       [UnitLiteral] nodes) alongside lowered [map_expr] outputs and any
       shared DAG bindings for dependent outputs. *)
    let resolve_block ~block_name ~(inputs : string list) ~(outputs : string list)
        (assigns : Ast.map_assign list) : (Ir.expr list * Ir.map_expr list * Ir.map_expr list) option =
      let input_set = Hashtbl.create (List.length inputs) in
      List.iter (fun n -> Hashtbl.replace input_set n ()) inputs;
      let output_set = Hashtbl.create (List.length outputs) in
      List.iter (fun n -> Hashtbl.replace output_set n ()) outputs;
      let by_lhs : (string, Ast.map_assign) Hashtbl.t = Hashtbl.create (List.length outputs) in
      let block_ok = ref true in
      List.iter (fun (a : Ast.map_assign) ->
        let loc = diag_loc_of_ast_ctx ctx a.ma_loc in
        if not (Hashtbl.mem output_set a.ma_lhs) then begin
          block_ok := false;
          Diagnostics.error ctx.diags ~code:"E533" ~loc
            ~message:(Printf.sprintf "`%s` in `%s` of reparameterization `%s` is not an output of this block (expected one of: %s)"
                        a.ma_lhs block_name rp.rp_name (String.concat ", " outputs))
            ~hint:(Printf.sprintf "assign each of [%s] exactly once in `%s`" (String.concat ", " outputs) block_name) ()
        end else if Hashtbl.mem by_lhs a.ma_lhs then begin
          block_ok := false;
          Diagnostics.error ctx.diags ~code:"E533" ~loc
            ~message:(Printf.sprintf "`%s` is assigned more than once in `%s` of reparameterization `%s`"
                        a.ma_lhs block_name rp.rp_name)
            ~hint:"keep a single assignment for each output" ()
        end else
          Hashtbl.replace by_lhs a.ma_lhs a
      ) assigns;
      List.iter (fun out_name ->
        if not (Hashtbl.mem by_lhs out_name) then begin
          block_ok := false;
          Diagnostics.error ctx.diags ~code:"E533" ~loc:map_loc
            ~message:(Printf.sprintf "`%s` of reparameterization `%s` does not assign `%s`"
                        block_name rp.rp_name out_name)
            ~hint:(Printf.sprintf "add `%s = ...` inside `%s`" out_name block_name) ()
        end
      ) outputs;
      if not !block_ok then (ok := false; None)
      else begin
        let resolved_raw : (string, Ir.expr * string list) Hashtbl.t = Hashtbl.create (List.length outputs) in
        List.iter (fun out_name ->
          let a = Hashtbl.find by_lhs out_name in
          let aloc = diag_loc_of_ast_ctx ctx a.ma_loc in
          let deps = ref [] in
          let rec lower (e : Ast.expr) : Ir.expr =
            match e with
            | EConst f -> Ir.Const f
            | EUnit (f, u) ->
              let scaled = unit_to_model_time ctx f u in
              let (dim_p, dim_t) = unit_lit_to_dim u in
              Ir.UnitLiteral { value = scaled; dim_p; dim_t; unit = unit_lit_to_string u }
            | EIdent (n, iloc) ->
              let loc = if iloc = dummy_loc then aloc else diag_loc_of_ast_ctx ctx iloc in
              if Hashtbl.mem input_set n then
                Ir.Param n
              else if Hashtbl.mem output_set n then begin
                if not (List.mem n !deps) then deps := n :: !deps;
                Ir.Param n
              end else if Hashtbl.mem const_set n then
                Ir.ConstRef n
              else begin
                block_ok := false;
                let why =
                  if n = "t" || n = "dt" then "time (`t`/`dt`) is not allowed in a reparameterization"
                  else if Hashtbl.mem comp_set n then Printf.sprintf "compartment `%s` is not allowed in a reparameterization" n
                  else if Hashtbl.mem all_param_names n then
                    Printf.sprintf "parameter `%s` is not listed in `replaces` for `%s`" n rp.rp_name
                  else if Hashtbl.mem func_set n then Printf.sprintf "forcing `%s` is not allowed in a reparameterization" n
                  else if Hashtbl.mem table_set n then Printf.sprintf "table `%s` is not allowed in a reparameterization" n
                  else if Hashtbl.mem noise_set n then Printf.sprintf "noise driver `%s` is not allowed in a reparameterization" n
                  else if Hashtbl.mem let_set n then
                    Printf.sprintf "`%s` is not a typed model constant (`let %s : <kind> = <constant>`)" n n
                  else Printf.sprintf "undeclared name `%s` in `%s`" n block_name
                in
                Diagnostics.error ctx.diags ~code:"E535" ~loc
                  ~message:(Printf.sprintf "invalid reference in `%s` of reparameterization `%s`: %s"
                              block_name rp.rp_name why)
                  ~hint:(Printf.sprintf "`%s` may read only its inputs [%s], its own outputs [%s], and typed model constants"
                           block_name (String.concat ", " inputs) (String.concat ", " outputs)) ();
                Ir.Const 0.0
              end
            | EUnOp (Neg, arg) -> Ir.UnOp { op = Ir.Neg; arg = lower arg }
            | EUnOp (op, arg) ->
              let mapped = match op with
                | Exp -> Some Ir.Exp | Log -> Some Ir.Log | Sqrt -> Some Ir.Sqrt
                | Sin -> Some Ir.Sin | Cos -> Some Ir.Cos | Tanh -> Some Ir.Tanh
                | Neg -> Some Ir.Neg
                | Abs | Floor | Ceil | Total -> None
              in
              (match mapped with
               | Some iop -> Ir.UnOp { op = iop; arg = lower arg }
               | None ->
                 block_ok := false;
                 Diagnostics.error ctx.diags ~code:"E535" ~loc:aloc
                   ~message:(Printf.sprintf "unsupported non-smooth operator in `%s` of reparameterization `%s`"
                               block_name rp.rp_name)
                   ~hint:"reparameterizations admit only smooth arithmetic (+, -, *, /, ^) and exp, log, sqrt, sin, cos, tanh" ();
                 Ir.Const 0.0)
            | EBinOp (op, l, r) ->
              (match op with
               | Add -> Ir.BinOp { op = Ir.Add; left = lower l; right = lower r }
               | Sub -> Ir.BinOp { op = Ir.Sub; left = lower l; right = lower r }
               | Mul -> Ir.BinOp { op = Ir.Mul; left = lower l; right = lower r }
               | Div -> Ir.BinOp { op = Ir.Div; left = lower l; right = lower r }
               | Pow -> Ir.BinOp { op = Ir.Pow; left = lower l; right = lower r }
               | Eq | Neq | Lt | Gt | Le | Ge ->
                 block_ok := false;
                 Diagnostics.error ctx.diags ~code:"E535" ~loc:aloc
                   ~message:(Printf.sprintf "comparison operator is not allowed in `%s` of reparameterization `%s`"
                               block_name rp.rp_name)
                   ~hint:"reparameterizations must be smooth expressions without comparisons or conditionals" ();
                 Ir.Const 0.0)
            | EFuncCall (fn, args) ->
              let smooth_unop = match fn with
                | "exp" -> Some Ir.Exp | "log" -> Some Ir.Log | "sqrt" -> Some Ir.Sqrt
                | "sin" -> Some Ir.Sin | "cos" -> Some Ir.Cos | "tanh" -> Some Ir.Tanh
                | _ -> None
              in
              (match smooth_unop with
               | Some uo ->
                 (match args with
                  | [("", a)] -> Ir.UnOp { op = uo; arg = lower a }
                  | _ ->
                    block_ok := false;
                    Diagnostics.error ctx.diags ~code:"E120" ~loc:aloc
                      ~message:(Printf.sprintf "`%s` takes exactly 1 positional argument" fn) ();
                    Ir.Const 0.0)
               | None ->
                 block_ok := false;
                 Diagnostics.error ctx.diags ~code:"E535" ~loc:aloc
                   ~message:(Printf.sprintf "function `%s` is not supported in `%s` of reparameterization `%s`"
                               fn block_name rp.rp_name)
                   ~hint:"reparameterizations admit only smooth arithmetic (+, -, *, /, ^) and exp, log, sqrt, sin, cos, tanh" ();
                 Ir.Const 0.0)
            | ECond _ | EIndex _ | ESum _ | ESumStages _ | EObsAccess _
            | ERunMember _ | ERange _ | EList _ ->
              block_ok := false;
              Diagnostics.error ctx.diags ~code:"E535" ~loc:aloc
                ~message:(Printf.sprintf "unsupported expression construct in `%s` of reparameterization `%s`"
                            block_name rp.rp_name)
                ~hint:"reparameterizations admit only smooth scalar arithmetic (+, -, *, /, ^) and exp, log, sqrt, sin, cos, tanh over local inputs and model constants" ();
              Ir.Const 0.0
          in
          let ir_e = lower a.ma_rhs in
          Hashtbl.replace resolved_raw out_name (ir_e, List.rev !deps)
        ) outputs;
        if not !block_ok then (ok := false; None)
        else begin
          (* Topological sort of outputs; report cycle naming every node in it (E534). *)
          let state : (string, int) Hashtbl.t = Hashtbl.create (List.length outputs) in
          (* 0 = unvisited, 1 = visiting, 2 = done *)
          let topo_rev = ref [] in
          let cycle_reported = ref false in
          let rec dfs path node =
            match Hashtbl.find_opt state node with
            | Some 2 -> ()
            | Some 1 ->
              if not !cycle_reported then begin
                cycle_reported := true;
                block_ok := false;
                let rec take_until acc = function
                  | [] -> acc
                  | x :: xs -> if x = node then x :: acc else take_until (x :: acc) xs
                in
                let cyc = take_until [] path @ [node] in
                Diagnostics.error ctx.diags ~code:"E534" ~loc:map_loc
                  ~message:(Printf.sprintf "dependency cycle in `%s` of reparameterization `%s`: %s"
                              block_name rp.rp_name (String.concat " -> " cyc))
                  ~hint:"break the cycle so each output depends only on inputs and earlier outputs" ()
              end
            | _ ->
              Hashtbl.replace state node 1;
              let (_, deps) = Hashtbl.find resolved_raw node in
              List.iter (fun dep -> dfs (node :: path) dep) deps;
              Hashtbl.replace state node 2;
              topo_rev := node :: !topo_rev
          in
          List.iter (fun out_name -> dfs [] out_name) outputs;
          if not !block_ok then (ok := false; None)
          else begin
            (* Count how many later outputs reference each output so dependent
               outputs are shared via MShared slots instead of exponentially
               duplicated by tree substitution. *)
            let ref_count : (string, int) Hashtbl.t = Hashtbl.create (List.length outputs) in
            let rec count_refs = function
              | Ir.Param n when Hashtbl.mem output_set n ->
                Hashtbl.replace ref_count n (1 + Option.value ~default:0 (Hashtbl.find_opt ref_count n))
              | Ir.BinOp b -> count_refs b.left; count_refs b.right
              | Ir.UnOp u -> count_refs u.arg
              | Ir.Cond c -> count_refs c.pred; count_refs c.then_; count_refs c.else_
              | _ -> ()
            in
            List.iter (fun out_name ->
              let (raw_e, _) = Hashtbl.find resolved_raw out_name in
              count_refs raw_e
            ) outputs;

            let in_idx : (string, int) Hashtbl.t = Hashtbl.create (List.length inputs) in
            List.iteri (fun i n -> Hashtbl.replace in_idx n i) inputs;
            let shared_rev : Ir.map_expr list ref = ref [] in
            let shared_len = ref 0 in
            let lowered_out : (string, Ir.map_expr) Hashtbl.t = Hashtbl.create (List.length outputs) in
            let rec to_dag (e : Ir.expr) : Ir.map_expr =
              match e with
              | Ir.Const v -> Ir.MConst v
              | Ir.UnitLiteral { value; _ } -> Ir.MConst value
              | Ir.ConstRef c -> Ir.MConstRef c
              | Ir.Param n ->
                (match Hashtbl.find_opt lowered_out n with
                 | Some me -> me
                 | None -> Ir.MVar (Hashtbl.find in_idx n))
              | Ir.BinOp { op; left; right } ->
                Ir.MBinOp { op; left = to_dag left; right = to_dag right }
              | Ir.UnOp { op; arg } -> Ir.MUnOp { op; arg = to_dag arg }
              | Ir.Cond { pred; then_; else_ } ->
                Ir.MCond { pred = to_dag pred; then_ = to_dag then_; else_ = to_dag else_ }
              | _ -> failwith "unexpected non-map IR expression in reparameterization"
            in
            let is_leaf = function
              | Ir.MConst _ | Ir.MVar _ | Ir.MShared _ | Ir.MConstRef _ -> true
              | _ -> false
            in
            List.iter (fun node ->
              let (raw_e, _) = Hashtbl.find resolved_raw node in
              let dag_e = to_dag raw_e in
              let uses = Option.value ~default:0 (Hashtbl.find_opt ref_count node) in
              if uses > 0 && not (is_leaf dag_e) then begin
                let sid = !shared_len in
                incr shared_len;
                shared_rev := dag_e :: !shared_rev;
                Hashtbl.replace lowered_out node (Ir.MShared sid)
              end else
                Hashtbl.replace lowered_out node dag_e
            ) (List.rev !topo_rev);
            let raw_exprs = List.map (fun out_name -> fst (Hashtbl.find resolved_raw out_name)) outputs in
            let dag_exprs = List.map (fun out_name -> Hashtbl.find lowered_out out_name) outputs in
            Some (raw_exprs, List.rev !shared_rev, dag_exprs)
          end
        end
      end
    in

    if not !ok || k_targets = 0 then None
    else begin
      let coord_names = List.map (fun (c : Ir.map_coordinate) -> c.mc_name) ir_coords in
      let to_model_opt =
        resolve_block ~block_name:"to_model" ~inputs:coord_names ~outputs:target_names rp.rp_to_model in
      let from_model_opt =
        resolve_block ~block_name:"from_model" ~inputs:target_names ~outputs:coord_names rp.rp_from_model in
      match to_model_opt, from_model_opt with
      | Some (to_raw_ir, to_shared, to_dag), Some (from_raw_ir, from_shared, from_dag) ->
        (* Record pre-lowered dimcheck sites keeping UnitLiteral nodes intact
           and binding both inputs and outputs so dependent lines stay O(n). *)
        let coord_vars = List.map (fun (c : Ir.map_coordinate) ->
          (c.mc_name, Dim_sites.K_map_coord (rp.rp_name, c.mc_name))) ir_coords in
        let target_vars = List.map (fun t -> (t, Dim_sites.K_param t)) target_names in
        let all_vars = coord_vars @ target_vars in
        List.iter2 (fun target e ->
          dim_sites_rev :=
            { Dim_sites.subject = Some (Dim_sites.SReparam rp.rp_name);
              role = Printf.sprintf "reparameterization '%s' to_model '%s'" rp.rp_name target;
              expr = Dim_sites.MapSource { expr = e; vars = all_vars };
              obligation = Dim_sites.Equals (Dim_sites.K_param target);
              literals = Dim_sites.Literals_dimensionless;
              code = "E397";
              strength = Dim_sites.Binding;
              stream = None;
              note = Some "the right-hand side of a `to_model` assignment must match the target parameter's dimension" }
            :: !dim_sites_rev
        ) target_names to_raw_ir;
        List.iter2 (fun (c : Ir.map_coordinate) e ->
          dim_sites_rev :=
            { Dim_sites.subject = Some (Dim_sites.SReparam rp.rp_name);
              role = Printf.sprintf "reparameterization '%s' from_model '%s'" rp.rp_name c.mc_name;
              expr = Dim_sites.MapSource { expr = e; vars = all_vars };
              obligation = Dim_sites.Equals (Dim_sites.K_map_coord (rp.rp_name, c.mc_name));
              literals = Dim_sites.Literals_dimensionless;
              code = "E397";
              strength = Dim_sites.Binding;
              stream = None;
              note = Some "the right-hand side of a `from_model` assignment must match the coordinate's dimension" }
            :: !dim_sites_rev
        ) ir_coords from_raw_ir;

        Some {
          Ir.rp_name               = rp.rp_name;
          rp_targets               = target_names;
          rp_coordinates           = ir_coords;
          rp_to_model_shared       = to_shared;
          rp_to_model              = to_dag;
          rp_from_model_shared     = from_shared;
          rp_from_model            = from_dag;
          rp_jacobian              = [];
          rp_second_derivatives    = [];
        }
      | _ -> None
    end
  ) ctx.reparam_decls in
  ctx.reparam_dim_sites <- List.rev !dim_sites_rev;
  results

let expand_detail ?(source_dir = "") ?(filename = "<input>") (name : string) (decls : declaration list)
    : Ir.model * context * model_summary =
  let ctx = empty_context ~source_dir ~filename () in
  collect_declarations ctx decls;
  (* Checks over the observation projections as written. They run before the
     `via` lowering below, so the only structure they can see is declared
     structure, never a stage sum the compiler is about to add. *)
  check_observation_surface ctx;
  apply_via_rewrite ctx strip_totals;
  (* `stage(...)` and `stages(...)`, and the refusal of a generated stage
     dimension named by the modeller. Runs on the declarations as written,
     before the `via` lowering writes any stage index of its own. *)
  lower_stage_forms ctx;
  (* Staged-residence (`via`) lowering: an AST-to-AST pass that rewrites every
     `via erlang(...)` transition into the manual stratified-`consecutive` form
     (stage the source, emit the chain and exit, redirect inflow and init,
     scale the rate). It runs before resolve_dimensions and
     check_declaration_names, so the synthesized stage dimension, stratify
     entry and chain transitions go through the ordinary stratification and
     consecutive machinery unchanged. After this pass no `via` transition
     survives (the E243 placeholder in [expand_transitions_counted] is
     unreachable). *)
  lower_via_transitions ctx;
  (* The origin is validated before origin_rata_die or any date() conversion
     derives a value from it. *)
  check_origin ctx;
  resolve_dimensions ctx;
  (* E263 for a table axis that is not a declared dimension. It runs right
     after the dimension registry exists, ahead of every use site, so the
     diagnostic lands on the declaration and [report_undeclared_dim] can stand
     the downstream index-site report down. *)
  check_table_dimensions ctx;
  (* Duplicate declaration names, within one namespace and across namespaces,
     base and fully expanded, each reported naming both declarations. Runs
     after resolve_dimensions (so expanded names are known) and before
     build_lookup_tables, whose [Hashtbl.replace] would otherwise keep the
     last declaration and hide the collision. *)
  check_declaration_names ctx;
  build_lookup_tables ctx;
  (* E201 for a `let` defined in terms of itself. It must run before any
     expression is resolved, since a cyclic `let` inlined at a use site
     recurses without bound. It needs `let_tbl`, so it sits directly after
     [build_lookup_tables]. *)
  check_let_cycles ctx;
  (* W103: let bindings named like stratum values *)
  check_shadowing ctx;
  (* E283: a sum/binder var must not shadow an enclosing index/bound var *)
  check_no_shadowing ctx;
  (* W105: the per-(p,q) coupling pattern *)
  check_quadratic_coupling ctx;
  (* E236: hierarchical-prior cycle / self-reference detection *)
  check_hierarchical_cycles ctx;
  (* E217: guard expressions reference only dim levels and loop vars *)
  check_guards ctx;
  (* Surface time-typing (E320, E321, E360) and the time positions inside
     ordinary expressions. Runs before resolve_expr drops unit-literal
     provenance from the AST. *)
  check_surface_time_typing ctx;
  check_expression_positions ctx decls;
  (* Save original transitions before desugaring *)
  ctx.orig_transitions <- ctx.transitions;
  (* Resolve tables before transition expansion: tables are compile-time
     constants (they depend only on dimensions, not transitions), and a
     restricted-sum `where` predicate needs their values during resolve_expr.
     Indexed into ctx.table_index for the predicate; reused for Ir.tables. *)
  let resolved_tables = expand_tables ctx in
  build_table_index ctx resolved_tables;
  let expanded_comps = expand_compartments ctx in
  let derived_compartments = expand_derived_compartments ctx in
  let expanded_noise_processes = expand_noise_processes ctx resolved_tables in
  let (expanded_trs, filtered_n) = expand_transitions_counted ctx in
  lint_l401 ctx expanded_trs;
  let ms = build_model_structure ctx expanded_trs in
  (* Expand forcings once, capturing the per-forcing load-time rescale factors
     [forcing_scales] so [lint_l403] can distinguish an actually-rescaled forcing
     (scale ≠ 1) from a same-unit one (scale = 1, no conversion happened). *)
  let (expanded_time_functions, forcing_scales) = expand_time_functions ctx in
  (* The remaining sections, each bound in a fixed order before the record is
     built. Most of these calls append to [ctx.hoisted_rev] (the hoisted
     bindings, in the order the IR lists them) and to [ctx.diags], so the
     order they run in is part of the output: reordering them reorders the
     IR's bindings and the diagnostics. They are bound here, not evaluated as
     record fields, because OCaml does not specify the order in which a
     record's fields are evaluated. *)
  let contrasts = expand_contrasts ctx in
  let quantities = expand_quantities ctx in
  let doc_index = build_doc_index ctx in
  let identity_tracked_compartments =
    compute_identity_tracked expanded_comps expanded_trs in
  let balance =
    match ctx.balance_decl with
    | None -> None
    | Some bd ->
      if Hashtbl.mem ctx.derived_tbl bd.bcomp then begin
        Diagnostics.error ctx.diags ~code:"E426"
          ~loc:(diag_loc_of_ast_ctx ctx bd.bspan)
          ~message:(Printf.sprintf
            "`balance {}` cannot target derived compartment '%s'" bd.bcomp)
          ~hint:(Printf.sprintf
            "'%s' is already defined algebraically by `: derived = ...` and holds no stored state; remove the `balance {}` block"
            bd.bcomp)
          ();
        None
      end else
        Some {
          Ir.balance_target = bd.bcomp;
          Ir.balance_expr   = resolve_expr ctx [] bd.bexpr;
        }
  in
  let presets = expand_scenarios ctx in
  let simulation = expand_simulate ctx in
  let output = expand_output ctx in
  let initial_conditions = expand_init ctx ~comps:expanded_comps in
  let constants = expand_constants ctx in
  let parameters = expand_parameters ctx in
  let reparameterizations = expand_reparameterizations ctx ~constants in
  check_forcing_lags ctx ~time_functions:expanded_time_functions ~parameters ~constants;
  let observations = expand_observations ctx ~transitions:expanded_trs in
  let interventions = expand_interventions ctx in
  let ode_equations = expand_ode_equations ctx in
  (* Pre-resolve the origin to its proleptic-Gregorian day number so the
     runtime never re-parses the origin string. It is computed with the same
     [days_of_date] that the date() literal path uses, so the two agree. *)
  let origin_rata_die =
    match ctx.origin with
    | None -> None
    | Some s ->
      (* [check_origin] has validated the origin, so on a model without
         errors this parses. If it does not, E223 has already been reported,
         and the field is left [None] rather than computed from a bad date. *)
      (match parse_iso_date s with
       | Ok (y, m, d) -> Some (days_of_date y m d)
       | Error _ -> None)
  in
  let model = {
    Ir.name               = name;
    Ir.version            = "0.3";
    Ir.time_unit          = unit_lit_to_string ctx.time_unit;
    Ir.description        = ctx.description;
    Ir.origin             = ctx.origin;
    Ir.origin_rata_die;
    Ir.compartments       = expanded_comps;
    Ir.derived_compartments;
    Ir.transitions        = expanded_trs;
    Ir.noise_processes    = expanded_noise_processes;
    Ir.ode_equations;
    Ir.time_functions     = expanded_time_functions;
    Ir.tables             = resolved_tables;
    Ir.interventions;
    Ir.observations;
    Ir.parameters;
    Ir.constants;
    Ir.reparameterizations;
    Ir.bindings           = [];   (* filled below from ctx.hoisted_rev once all resolution is done *)
    Ir.per_eval_bindings  = [];   (* filled by the LICM pass, which runs after autodiff *)
    Ir.initial_conditions;
    Ir.ic_grad            = [];
    Ir.output;
    Ir.simulation;
    Ir.presets;
    Ir.model_structure    = Some ms;
    Ir.balance;
    Ir.identity_tracked_compartments;
    Ir.doc_index;
    Ir.quantities;
    Ir.contrasts;
    Ir.lets               = [];   (* filled last, by [lower_lets_on_own] *)
  } in
  (* Every section is bound above, so every resolve_expr call (transitions,
     ode, observations, balance) has run and ctx.hoisted_rev holds all
     extracted bindings in reverse-topological order. *)
  let model = { model with Ir.bindings = collect_hoisted_bindings ctx } in
  (* L403: a manual re-conversion of an already-rescaled per-time forcing
     (`birthrate(t) / 365.25`). Runs after bindings are collected so it
     can also walk hoisted-`let` bodies, where the `forcing * pop / const` idiom
     often lands. *)
  lint_l403 ctx model.Ir.transitions model.Ir.bindings
    model.Ir.time_functions forcing_scales;
  (* Reactive triggers that read an undeclared observation stream. Runs here,
     where both interventions and observations are expanded. *)
  validate_reactive_streams ctx model;
  (* Every resolution in the expander has run, so the per-site check counts
     are final. Drain them into one diagnostic per site. *)
  flush_site_tallies ctx;
  (* Last, so that no check above can see the lowering's effects; it undoes
     them in any case. *)
  let model = { model with Ir.lets = lower_lets_on_own ctx ctx.let_bindings } in
  let summary = {
    base_compartment_count     = List.length ctx.comp_decls;
    expanded_compartment_count = List.length expanded_comps;
    base_transition_count      = List.length ctx.orig_transitions;
    expanded_transition_count  = List.length expanded_trs;
    filtered_transition_count  = filtered_n;
    let_binding_count          = List.length ctx.let_bindings;
    table_count                = List.length ctx.table_decls;
    param_count                = List.length ctx.param_decls;
    obs_count                  = List.length ctx.obs_decls;
    interv_count               = List.length ctx.interv_decls;
  } in
  (model, ctx, summary)

let expand ?(source_dir = "") ?(filename = "<input>") (name : string) (decls : declaration list) : Ir.model =
  let (model, _, _) = expand_detail ~source_dir ~filename name decls in
  model
