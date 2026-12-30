(** Nominal index checking, recursive [index_expr] typing, and static [where]
    guard checking over {!Domain_registry.t}.

    Tracks every active binder with the nominal {!Domain_registry.Domain_id.t}
    it ranges over (or compartment-iteration role), resolves nested [level(D)]
    table lookups in index slots, validates both classes of static [where]
    comparisons (level equality and constant numeric table cells), and checks
    forbidden consumers of symbolic levels ([E431]) before substitution or
    guard pruning can hide mismatches.

    Bound variables take precedence over literal level names: a binder of the
    wrong dimension is always rejected with [E398], even when both dimensions
    share level spellings. *)

(** What a binder variable ranges over. *)
type binder_kind =
  | BK_domain of Domain_registry.Domain_id.t
  | BK_comp

(** One active binder in lexical scope, with its declaration text and location
    for diagnostics. *)
type binder_entry = {
  var : string;
  kind : binder_kind;
  source_text : string;
  loc : Diagnostics.loc;
}

(** Active binder environment, innermost binding first. *)
type binder_env = binder_entry list

(** Signature of a compile-time [level(D)] table: its input axes and output
    nominal dimension. *)
type level_table_sig = {
  lt_axes : Domain_registry.axis list;
  lt_out_dim : Domain_registry.Domain_id.t;
}

(** Builds a {!binder_env} from a declaration's index binders. Binders naming
    undeclared dimensions are omitted (reported separately as [E263]). *)
val env_of_bindings :
  Domain_registry.t -> loc:Diagnostics.loc -> Ast.index_binding list -> binder_env

(** Extends [env] with a reduction binder [var in dim]. Leaves [env] unchanged
    when [dim] is undeclared. *)
val push_sum_binder :
  Domain_registry.t ->
  loc:Diagnostics.loc ->
  var:string ->
  dim:string ->
  binder_env ->
  binder_env

(** Looks up the innermost active binder named [var]. *)
val lookup_binder : binder_env -> string -> binder_entry option

(** Formats an indexed reference [base[...]] as written, for diagnostics. *)
val format_ref : string -> Ast.index_item list -> string

(** Formats an index expression ([a] or [f[a]] or [f[src = g[a]]]) as written. *)
val format_index_expr : Ast.expr -> string

(** Constructs a located [E431] diagnostic for an invalid consumer of a
    [level(D)] table or symbolic level expression. *)
val level_consumer_error :
  loc:Diagnostics.loc ->
  message:string ->
  ?detail:string ->
  ?hint:string ->
  unit ->
  Diagnostics.diagnostic

(** Aligns positional or named index arguments [items] against declared [axes]
    in declared axis order. Returns [None] when positional and named items are
    mixed, or (when [~require_complete:true]) when arity mismatches, an axis is
    missing or duplicated, or an unknown axis label is supplied. Both
    {!check_reference} and compile-time [level(D)] evaluation share this helper
    so axis-order semantics cannot diverge. *)
val align_items_to_axes :
  ?require_complete:bool ->
  Domain_registry.axis list ->
  Ast.index_item list ->
  (Domain_registry.axis * Ast.expr) list option

(** Checks an indexed reference [base[items]] against its expected nominal
    [axes] under [env], recursively checking any nested [level(D)] lookups in
    index slots. Returns every [E398] / [E431] diagnostic found. *)
val check_reference :
  ?level_table:(string -> level_table_sig option) ->
  Domain_registry.t ->
  binder_env ->
  loc:Diagnostics.loc ->
  base:string ->
  axes:Domain_registry.axis list ->
  items:Ast.index_item list ->
  Diagnostics.diagnostic list

(** Checks the loop binders of an indexed `init` entry ([S[r in risk] = ...])
    against the target compartment's declared axes. *)
val check_init_bindings :
  Domain_registry.t ->
  loc:Diagnostics.loc ->
  comp:string ->
  axes:Domain_registry.axis list ->
  bindings:Ast.index_binding list ->
  Diagnostics.diagnostic list

(** Checks nominal dimension consistency and comparison validity inside a
    static `where` guard before pruning runs. *)
val check_guard :
  ?level_table:(string -> level_table_sig option) ->
  Domain_registry.t ->
  binder_env ->
  loc:Diagnostics.loc ->
  table_axes:(string -> Domain_registry.axis list option) ->
  Ast.guard ->
  Diagnostics.diagnostic list
