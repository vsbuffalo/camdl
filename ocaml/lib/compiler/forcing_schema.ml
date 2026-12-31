(* The keyword arguments a forcing accepts, with what each holds.

   A forcing's arguments are parsed as expressions whatever they mean, so
   this table is what tells a time from a value from a name. The expander's
   forcing sites and [Expr_sites] both read it. *)

open Ast

type kwarg_role =
  | Instants       (* a list of instants, one position per entry: `breakpoints`, `times` *)
  | Instant_pair   (* an interval of instants: bspline `window = [a, b]` *)
  | Phase_ranges   (* a list of phase ranges: periodic `on = [lo : hi, ...]` *)
  | Phase_value    (* one phase: sinusoidal `phase` *)
  | Length_value   (* one length: `period`, `step`, `lag` *)
  | Value          (* a model value: `amplitude`, `values`, `coefs`, ... *)
  | Count          (* a compile-time count: `n_basis`, `degree`, `harmonics` *)
  | Enum           (* a closed enum: `method`, `link` *)
  | File           (* a data-file path or column: `data`, `time_col`, ... *)
  | Name           (* a model name: `table`, `time_dim` *)

(* The keywords each kind accepts, with their roles. `lag` applies to every
   known kind and is not listed here. *)
let keys : forcing_kind -> (string * kwarg_role) list option = function
  | FSinusoidal ->
    Some [ "amplitude", Value; "period", Length_value; "phase", Phase_value;
           "baseline", Value ]
  | FPiecewise -> Some [ "breakpoints", Instants; "values", Value ]
  | FInterpolated ->
    Some [ "method", Enum; "data", File; "time_col", File; "value_col", File;
           "key_col", File; "table", Name; "time_dim", Name;
           "times", Instants; "values", Value ]
  | FPeriodic ->
    Some [ "period", Length_value; "on", Phase_ranges; "step", Length_value;
           "values", Value ]
  | FFourier -> Some [ "period", Length_value; "harmonics", Count ]
  | FPeriodicSpline ->
    Some [ "period", Length_value; "n_basis", Count; "degree", Count;
           "coefs", Value; "link", Enum ]
  | FBspline ->
    Some [ "window", Instant_pair; "breakpoints", Instants; "n_basis", Count;
           "degree", Count; "link", Enum; "coefs", Value ]
  | FUnknown _ -> None

let role (k : forcing_kind) (key : string) : kwarg_role option =
  match keys k with
  | None -> None
  | Some ks -> if key = "lag" then Some Length_value else List.assoc_opt key ks

(* The entries of a list-valued keyword: `[a, b]` is two, a bare `a` is one. *)
let entries (e : expr) : expr list =
  match e with EList es -> es | _ -> [e]

let instant_entries ~loc (e : expr) : Time_pos.instant Time_pos.t list =
  List.map (fun x -> Time_pos.make Time_pos.Instant x loc) (entries e)

(* One-position constructors for the expander's forcing sites, so that a
   site builds exactly the position (kind, location, expression) the census
   lists. *)
let phase ~loc e = Time_pos.make Time_pos.Phase e loc
let length ~loc e = Time_pos.make Time_pos.Length e loc

(* The endpoints of the `on` ranges: `lo : hi` gives two, a lone entry one. *)
let phase_endpoints ~loc (e : expr) : Time_pos.phase Time_pos.t list =
  List.concat_map (fun x ->
    match x with
    | ERange (lo, hi) -> [Time_pos.make Time_pos.Phase lo loc; Time_pos.make Time_pos.Phase hi loc]
    | EConst _ | EUnit _ | EIdent _ | EIndex _ | EBinOp _ | EUnOp _ | ESum _ | ESumStages _
    | ECond _ | EFuncCall _ | EList _ | EObsAccess _ | ERunMember _ ->
      [Time_pos.make Time_pos.Phase x loc]) (entries e)
