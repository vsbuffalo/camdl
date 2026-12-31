(** Nominal dimension registry for one compilation.

    Holds every declared population dimension (and any compiler-synthesized
    Erlang stage dimension) with a compilation-local abstract identity
    ({!Domain_id.t}), its level labels, its declaration source, and whether its
    levels have an explicit order.

    Adjacency operations ([consecutive(D)], [advance(D)]) must obtain an
    {!ordered_domain} witness from {!as_ordered} before calling
    {!adjacent_pairs}. A level's [ordinal] in {!index_val} is its position in
    the enumerator and confers no permission to use adjacency. *)

module Domain_id : sig
  (** Abstract identity of a declared dimension within one compilation. *)
  type t

  val equal : t -> t -> bool
end

(** A level of a specific dimension: its nominal identity and 0-based position
    in that dimension's level sequence. Declared [private] so valid ordinals
    can only be constructed through checked {!Domain_registry} operations
    ({!lookup_level}, {!cell_at}, {!adjacent_pairs}). *)
type index_val = private {
  domain : Domain_id.t;
  ordinal : int;
}

(** One axis of an indexed declaration (table, parameter, compartment, or
    binder shape): the axis label used for named indexing and file headers,
    paired with the nominal dimension it ranges over. *)
type axis = {
  label : string;
  domain : Domain_id.t;
}

(** Why a dimension's levels have a meaningful adjacency order. *)
type order_source =
  | Declared
      (** Levels written inline, expanded from a symbolic range, or synthesized
          as Erlang residence stages. *)
  | By_key of string
      (** Levels loaded from a file and ordered ascending by the named numeric
          [order_by] column. *)

(** Whether a dimension permits adjacency operations. *)
type ordering =
  | Ordered of order_source
  | Unordered

(** Where a dimension's levels came from, for diagnostics and inspection. *)
type level_source =
  | Src_inline
  | Src_range
  | Src_file of { path : string; column : string; order_by : string option }
  | Src_synthesized_stage

(** Immutable metadata recorded for one registered dimension. Its level labels
    are read with {!level_names}. *)
type domain_info = {
  id : Domain_id.t;
  name : string;
  ordering : ordering;
  source : level_source;
  loc : Diagnostics.loc;
}

(** Abstract witness that a dimension's levels have an explicit order. The only
    constructor is {!as_ordered}. *)
type ordered_domain

(** Immutable collection of all registered dimensions for one compilation. *)
type t

(** Empty registry with no dimensions. *)
val empty : t

(** Registers a dimension under [name], preserving declaration order. Returns
    [Error (`Duplicate existing)] when [name] is already registered. *)
val register :
  t ->
  name:string ->
  levels:string list ->
  ordering:ordering ->
  source:level_source ->
  loc:Diagnostics.loc ->
  (Domain_id.t * t, [ `Duplicate of domain_info ]) result

(** Looks up a dimension by its declared name. *)
val find_by_name : t -> string -> domain_info option

(** Looks up a dimension by its {!Domain_id.t}. Raises [Invalid_argument] if
    [id] did not come from this registry. *)
val find_by_id : t -> Domain_id.t -> domain_info

(** True when a dimension with [name] is registered. *)
val mem_name : t -> string -> bool

(** All registered dimensions in declaration order. *)
val all : t -> domain_info list

(** Declared dimension names in declaration order. *)
val names : t -> string list

(** Level labels of a dimension, in order, or [None] when [name] is undeclared. *)
val level_names_opt : t -> string -> string list option

(** Level labels of [id] in order; an {!index_val}'s [ordinal] is its 0-based
    index here. *)
val level_names : t -> Domain_id.t -> string list

(** Number of levels of [id]. *)
val level_count : t -> Domain_id.t -> int

(** Level label at 0-based ordinal [idx] of [id], or [None] if out of range. *)
val level_at : t -> Domain_id.t -> int -> string option

(** Label of [v] within its dimension. *)
val level_label : t -> index_val -> string

(** Number of cells of a table over [axes]. *)
val cell_count : t -> axis list -> int

(** Row-major position ({!Row_major}) of the cell at one level per axis. *)
val cell_offset : t -> index_val list -> int

(** The level along each of [axes] of the cell at a row-major position, the
    inverse of {!cell_offset}. Raises [Invalid_argument] unless the position is
    in [0 .. cell_count - 1]. *)
val cell_at : t -> axis list -> int -> index_val list

(** Resolves a literal label inside [id] alone, without scanning other
    dimensions. *)
val lookup_level : t -> Domain_id.t -> string -> index_val option

(** Concatenation of every level label across all registered dimensions, in
    declaration order. *)
val all_level_names : t -> string list

(** Every registered dimension that contains [label], in declaration order. *)
val domains_containing_level : t -> string -> domain_info list

(** True when [a] and [b] share at least one level spelling. *)
val shares_labels : t -> Domain_id.t -> Domain_id.t -> bool

(** Builds nominal axes from [(label, dim_name)] pairs, failing with the first
    undeclared dimension name. *)
val resolve_axes : t -> (string * string) list -> (axis list, string) result

(** Builds nominal axes whose labels equal their dimension names. *)
val resolve_dim_axes : t -> string list -> (axis list, string) result

(** Checks that [id] is ordered and returns an {!ordered_domain} witness, or an
    [E399] diagnostic located at [use] naming [use_construct] and the ordering
    migration. *)
val as_ordered :
  t ->
  Domain_id.t ->
  use:Diagnostics.loc ->
  use_construct:string ->
  (ordered_domain, Diagnostics.diagnostic) result

(** Adjacent [(level_i, level_{i+1})] pairs of an ordered dimension, in order.
    Returns [[]] when the dimension has fewer than two levels. *)
val adjacent_pairs : ordered_domain -> (index_val * index_val) list

(** The [E399] diagnostic for an adjacency construct over an ordered dimension
    that has no adjacent pair, because it has fewer than two levels. *)
val no_adjacent_levels_error :
  t -> Domain_id.t -> use:Diagnostics.loc -> use_construct:string -> Diagnostics.diagnostic

(** Provenance of the witnessed ordering. *)
val ordered_source : ordered_domain -> order_source

(** Maximum number of levels a single symbolic range [lo..hi] may expand to,
    checked before allocation. *)
val max_symbolic_range_levels : int

(** Expands a symbolic range [lo..hi] into an ascending inclusive list of level
    labels. Splits each endpoint at its maximal trailing decimal digit run,
    requires the same nonempty prefix, ascending bounds, equal digit widths
    whenever either suffix has leading zeros, and size at most
    {!max_symbolic_range_levels}. Returns [Error (message, hint)] on violation. *)
val expand_symbolic_range :
  lo:string -> hi:string -> (string list, string * string option) result

(** Best-effort expansion of AST dimension items for syntax-only consumers such
    as LaTeX rendering; malformed ranges fall back to their endpoint spellings. *)
val expand_dim_items_best_effort : Ast.dim_item list -> string list
