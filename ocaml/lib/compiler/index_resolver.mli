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
  | BK_unknown
      (** A dimension that is not declared ([E263], reported at the binder), so
          nothing can be said about where the variable is used. *)

(** What a binder is bound to in one member of a family: a level of its own
    dimension, or the compartment a [c in compartments] binder stands for. *)
type value = private
  | At of { level : Domain_registry.index_val; label : string }
      (** [label] is the level's name. *)
  | In_compartment of string

val at_level : Domain_registry.t -> Domain_registry.index_val -> value

val in_compartment : string -> value

(** The value as it appears in an expanded name and in a message. *)
val value_text : value -> string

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

(** What a name written before [\[...\]] is, as far as an index slot or a
    [where] guard is concerned. *)
type table_class =
  | Not_a_table  (** No table has the name. *)
  | Numeric_table of Domain_registry.axis list
      (** A table with one number per cell. *)
  | List_table of { kind : string; axes : Domain_registry.axis list }
      (** A list table, [kind\[\]], with the name of its cell kind. *)
  | Level_table of level_table_sig
  | Refused_table
      (** A table whose declaration was reported because its axes or output
          dimension do not resolve, so nothing further can be said about a
          reference to it. *)

(** What an indexed reference names, for its diagnostics. Too many or too few
    indices are [E202] on a [Table] and are reported here; every other object
    has its own code, reported where the reference is resolved. *)
type subject =
  | Table of string
  | Named of { kind : string; name : string }
      (** Any other declaration: [{ kind = "compartment"; name = "S" }]. *)

(** Builds a {!binder_env} from a declaration's index binders. *)
val env_of_bindings :
  Domain_registry.t -> loc:Diagnostics.loc -> Ast.index_binding list -> binder_env

(** Extends [env] with a reduction binder [var in dim]. *)
val push_sum_binder :
  Domain_registry.t ->
  loc:Diagnostics.loc ->
  var:string ->
  dim:string ->
  binder_env ->
  binder_env

(** One index binding as written: [a in age]. *)
val render_binding : Ast.index_binding -> string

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

(** The [E398] diagnostic for a level binder used where a family is indexed by a
    compartment; [None] when the binder ranges over compartments. [ref_text] is
    the reference as written. *)
val compartment_mismatch :
  Domain_registry.t ->
  loc:Diagnostics.loc ->
  ref_text:string ->
  binder_entry ->
  Diagnostics.diagnostic option

(** Why the items of a reference do not line up with the declared axes. *)
type misalignment =
  | Wrong_arity of { given : int; aligned : (Domain_registry.axis * Ast.expr) list }
      (** Too many or too few indices, counting a named axis that is left out.
          [aligned] holds the items that do have an axis. *)
  | Misnamed of Diagnostics.diagnostic list
      (** Mixed positional and named indices ([E326]), an unknown axis label
          ([E332]), or one given twice or shared by several axes ([E333]).
          Never empty. *)
  | Stage_left_over
      (** A [stage(...)] location the stage-form lowering refused, with its own
          diagnostic, and so did not replace. *)

(** Pairs the index items of a reference with the declared axes, in declared
    order: positional items by position, named items by label. Each item goes to
    one axis, so a label that several axes share, as in a [let] over
    [\[i in patch, j in patch\]], cannot be named. This is the only definition of
    that rule. {!check_reference} applies it before expansion and
    the expander applies it when it resolves a reference to a cell. *)
val align_items :
  loc:Diagnostics.loc ->
  subject:subject ->
  Domain_registry.axis list ->
  Ast.index_item list ->
  ((Domain_registry.axis * Ast.expr) list, misalignment) result

(** The [E202] diagnostic for a table given the wrong number of indices. *)
val table_arity_error :
  loc:Diagnostics.loc ->
  name:string ->
  axes:Domain_registry.axis list ->
  given:int ->
  Diagnostics.diagnostic

(** What to report about a name in an index slot that no binder in scope
    declares, given the slot's axis. *)
type unbound = Domain_registry.axis -> string -> Diagnostics.diagnostic list

(** The [E263] diagnostic for a name that is no level of the axis's dimension. *)
val not_a_level_error :
  Domain_registry.t ->
  loc:Diagnostics.loc ->
  axis:Domain_registry.axis ->
  string ->
  Diagnostics.diagnostic

(** The rule where every binder is in scope: the name is a literal level of the
    axis's dimension, and [E263] otherwise. *)
val must_be_a_level : Domain_registry.t -> loc:Diagnostics.loc -> unbound

(** Checks the expression in one index slot: a binder must range over the
    axis's dimension, an indexed name must be a [level(D)] table that returns
    it, and any other name is judged by [unbound]. [ref_text] is the enclosing
    reference as written. *)
val check_slot :
  table:(string -> table_class) ->
  unbound:unbound ->
  Domain_registry.t ->
  binder_env ->
  loc:Diagnostics.loc ->
  ref_text:string ->
  axis:Domain_registry.axis ->
  Ast.expr ->
  Diagnostics.diagnostic list

(** Checks an indexed reference [base[items]] against its declared [axes] under
    [env], recursively checking nested [level(D)] lookups in index slots.
    [arity] gives the diagnostic for the wrong number of indices on a [Named]
    subject; without it only the indices that have an axis are checked. Returns
    every diagnostic found. *)
val check_reference :
  table:(string -> table_class) ->
  unbound:unbound ->
  ?arity:(given:int -> Diagnostics.diagnostic) ->
  Domain_registry.t ->
  binder_env ->
  loc:Diagnostics.loc ->
  subject:subject ->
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

(** A guard as camdl source. [neq] is how `!=` is printed. *)
val format_guard : ?neq:string -> Ast.guard -> string

(** One comparison as a diagnostic quotes it: [where rk[a] == r]. *)
val comparison_text : Ast.guard_index -> Ast.relop -> Ast.guard_operand -> string

(** An [E284] diagnostic: a predicate that cannot be decided when the model is
    compiled. Its hint states the comparisons a guard accepts. *)
val undecidable_error :
  loc:Diagnostics.loc ->
  message:string ->
  ?detail:string ->
  unit ->
  Diagnostics.diagnostic

(** Checks every comparison of a static [where] guard, both sides of each [and]
    and [or] included, before pruning runs. [unknown_name] reports a name that
    is no level of any dimension ([E217]); [unbound] judges any other name in
    an index slot. Returns every diagnostic found. *)
val check_guard :
  table:(string -> table_class) ->
  unbound:unbound ->
  unknown_name:(string -> Diagnostics.diagnostic list) ->
  Domain_registry.t ->
  binder_env ->
  loc:Diagnostics.loc ->
  Ast.guard ->
  Diagnostics.diagnostic list
