(** Nominal index checking over {!Domain_registry.t}.

    Tracks every active binder with the nominal {!Domain_registry.Domain_id.t}
    it ranges over (or compartment-iteration role) and checks indexed
    references, `init` binders, and compile-time `where` guards before
    substitution or guard pruning can hide cross-dimension mistakes.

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

(** Checks an indexed reference [base[items]] against its expected nominal
    [axes] under [env]. Returns every [E398] mismatch found. Named indices are
    matched by [axis.label]; positional indices follow [axes] order. Style and
    label errors ([E326], [E332], [E333]) are left to the order validator. *)
val check_reference :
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

(** Checks nominal dimension consistency inside a `where` guard before pruning
    runs: mismatched binder-to-binder comparisons, binder-to-foreign-level
    comparisons, and table-cell index lookups. *)
val check_guard :
  Domain_registry.t ->
  binder_env ->
  loc:Diagnostics.loc ->
  table_axes:(string -> Domain_registry.axis list option) ->
  Ast.guard ->
  Diagnostics.diagnostic list
