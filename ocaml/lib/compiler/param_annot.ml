(** Checks what may follow a parameter's kind in its declaration, a size
    bracket and a [dim] clause, and returns the dimension the declaration
    states.

    {@camdl[
      parameters {
        beta  : positive dim T^-1     # a positive quantity per unit time
        kappa : real dim P/T          # a signed population flux
        gamma : rate                  # the kind fixes the dimension
      }
    ]}

    A dimension is written with [dim], as a product and quotient of [P]
    (population) and [T] (time) with integer powers, or [1] for none. Only the
    kinds [positive] and [real] take a [dim] clause, because every other kind
    fixes its own dimension: [rate] is [1/T], [probability] is [1], [count] is
    [P], and [instant] and [duration] are [T]. A bracket after the kind,
    [real[6]], means a family's size and nothing else.

    The parser calls {!resolve} from the semantic action of a parameter
    declaration, with the parsed annotations and their source positions. It
    returns [Some (p, t)], the exponents of [P] and [T], for a [positive] or
    [real] parameter with a well-formed [dim] clause, and [None] otherwise.
    Everything it refuses is recorded in {!Parser_errors} with a position,
    and the parse continues:

    - a unit literal on a parameter ([positive 'per_day]), E117: a parameter's
      value is always in the model's time unit, so the scale the literal
      carries would be dropped;
    - a dimension in brackets ([real [1/T]]), E116;
    - a sized family: fewer than two cells or two sized axes is E417, and any
      other size, [real[6]], is E119, because sized families are not
      implemented, so a size never reaches the syntax tree;
    - a malformed [dim] clause, E103;
    - a [dim] clause on a kind that fixes its dimension, E281, whether it
      agrees with the kind or contradicts it.

    A refused unit literal or dimension bracket gets a machine-applicable fix
    that rewrites it as a [dim] clause, or removes it on a kind that needs
    none; so do a one-cell size bracket ([real[1]], removed, leaving the
    scalar whose dimension is inferred from its use) and
    a [dim] clause that repeats its kind's dimension (removed). At most one
    fix is attached per declaration, covering every refused annotation on it,
    so two fixes never overlap.

    {!kind_dim} is the dimension each kind fixes, and must agree with
    [Dimcheck.kind_dim], which states the same table over the IR's kinds. *)

open Ast

(** One factor of a dimension expression as written, before it is checked:
    in [P^2/T], the factors are [P^2] and [T]. *)
type factor =
  | FInt  of int
      (** An integer literal. Only [1], the dimensionless unit, is valid; a
          bracket holding only integers is a size. *)
  | FBase of int * int
      (** A power of [P] or [T], as its exponents of [P] and [T]: [T^-1] is
          [FBase (0, -1)]. *)
  | FBad  of string
      (** Any other name, which {!eval} refuses. *)

(** A dimension expression as written: each factor with the sign of its
    position, [1] in the numerator and [-1] in the denominator, in source
    order. [P/T] is [[(1, FBase (1, 0)); (-1, FBase (0, 1))]]. *)
type dim_expr = (int * factor) list

let base_factor name exp =
  match name with
  | "P" -> FBase (exp, 0)
  | "T" -> FBase (0, exp)
  | other -> FBad other

(* The source spelling of a dimension used in fix-its and messages. *)
let render ((p, t) : int * int) : string =
  match p, t with
  | 0, 0 -> "1"
  | 1, 0 -> "P"
  | 0, 1 -> "T"
  | 0, -1 -> "1/T"
  | 1, -1 -> "P/T"
  | -1, 0 -> "1/P"
  | _ ->
    let part b e = if e = 0 then [] else if e = 1 then [b] else [Printf.sprintf "%s^%d" b e] in
    String.concat "*" (part "P" p @ part "T" t)

let accepted = "1, P, T, 1/T, T^-1, P/T, P*T^-1, or integer powers of P and T \
                combined with * and /"

(* The (P, T) exponents of a dimension expression, or the reason it is not
   one. The literal 1 is the dimensionless unit; any other integer is not a
   dimension. *)
let eval (e : dim_expr) : (int * int, string) result =
  List.fold_left (fun acc (sign, f) ->
    match acc, f with
    | Error _, _ -> acc
    | Ok d, FInt 1 -> Ok d
    | Ok _, FInt n -> Error (Printf.sprintf "`%d` is not a dimension" n)
    | Ok (p, t), FBase (a, b) -> Ok (p + sign * a, t + sign * b)
    | Ok _, FBad name -> Error (Printf.sprintf "`%s` is not a base dimension (use P or T)" name))
    (Ok (0, 0)) e

(* The dimension a kind keyword fixes; [None] for [positive] and [real],
   whose dimension is given by [dim] or inferred. Must agree with
   [Dimcheck.kind_dim]. *)
let kind_dim : param_type -> (int * int) option = function
  | PRate -> Some (0, -1)
  | PProbability -> Some (0, 0)
  | PCount -> Some (1, 0)
  | PInstant | PDuration -> Some (0, 1)
  | PPositive | PReal -> None

let kind_name : param_type -> string = function
  | PRate -> "rate" | PProbability -> "probability" | PCount -> "count"
  | PInstant -> "instant" | PDuration -> "duration"
  | PPositive -> "positive" | PReal -> "real"

let unit_dim : unit_lit -> int * int = function
  | Days | Weeks | Months | Years -> (0, 1)
  | PerDay | PerWeek | PerMonth | PerYear -> (0, -1)
  | Count -> (1, 0)
  | Ratio -> (0, 0)

let unit_name : unit_lit -> string = function
  | Days -> "days" | Weeks -> "weeks" | Months -> "months" | Years -> "years"
  | PerDay -> "per_day" | PerWeek -> "per_week" | PerMonth -> "per_month"
  | PerYear -> "per_year" | Count -> "count" | Ratio -> "ratio"

let see_changes = "See `camdl docs language-changes`."

(** A source position as Menhir gives it. *)
type pos = Lexing.position

(* A bracket item is a size when it is a bare integer. *)
let size_of_item (e : dim_expr) : int option =
  match e with [ (1, FInt n) ] -> Some n | _ -> None

(* Resolves the annotations after a kind to the parameter's explicit
   dimension, recording a refusal for each unit literal, dimension bracket,
   size bracket, and malformed or disallowed [dim] clause. [kind_end] is the
   end of the kind keyword: a fix-it for a unit literal or bracket replaces
   the text from there to the end of those annotations, so applying it leaves
   exactly one space before [dim]. [fix_used] keeps that to one fix-it per
   declaration. *)
let resolve ~(kind : param_type) ~(kind_end : pos)
    ~(unit_ : (unit_lit * pos * pos) option)
    ~(bracket : (dim_expr list * pos * pos) option)
    ~(clause : (dim_expr * pos * pos) option) : (int * int) option =
  let kname = kind_name kind in
  let inferred_kind = kind_dim kind = None in
  (* The end of the unit literal or bracket, whichever is last. *)
  let old_end = match bracket, unit_ with
    | Some (_, _, ep), _ -> Some ep
    | None, Some (_, _, ep) -> Some ep
    | None, None -> None in
  let fix_used = ref false in
  (* The replacement for the unit literal and bracket: ` dim D` on a kind that
     takes one (unless a `dim` clause is already written), otherwise nothing.
     The first refusal to ask gets it; later ones get [None]. *)
  let fix_for (d : (int * int) option) =
    if !fix_used then None
    else match old_end with
      | None -> None
      | Some ep ->
        fix_used := true;
        let text = match d, clause with
          | Some d, None when inferred_kind -> " dim " ^ render d
          | _ -> "" in
        Some (kind_end, ep, text)
  in
  let push ~sp ~ep ~code ~msg ~hint ?fix () =
    Parser_errors.push_error_fix ~sp ~ep ~code ~msg ~hint ~fix
  in
  (* A unit literal on a parameter. *)
  (match unit_ with
   | None -> ()
   | Some (u, sp, ep) ->
     let d = unit_dim u in
     let hint =
       if inferred_kind then
         Printf.sprintf "write `%s dim %s`. A unit literal carries a scale as \
                         well as a dimension, and a parameter's value is always \
                         in the model's time unit, so the scale would be \
                         silently dropped. %s" kname (render d) see_changes
       else
         Printf.sprintf "drop the unit literal: the `%s` kind already fixes the \
                         dimension. %s" kname see_changes
     in
     (* With a bracket also present, the bracket's refusal carries the fix. *)
     let fix = if bracket = None then fix_for (Some d) else None in
     push ~sp ~ep ~code:"E117"
       ~msg:(Printf.sprintf "a parameter has no scale of its own; a unit literal \
                             ('%s) is not allowed on a parameter declaration" (unit_name u))
       ~hint ?fix ());
  (* A bracket after the kind. *)
  (match bracket with
   | None -> ()
   | Some (items, sp, ep) ->
     let sizes = List.map size_of_item items in
     if List.for_all Option.is_some sizes then begin
       match List.filter_map Fun.id sizes with
       | [ n ] when n < 2 ->
         (* The fix writes the scalar, whose dimension a kind that takes a
            [dim] clause infers from the parameter's use. Read as a
            dimension, an old [1] says dimensionless, which is wrong for a
            parameter whose use fixes another dimension (an overdispersion
            variance has dimension T), so [dim 1] is offered in the hint and
            not applied. *)
         let fix = if n = 1 then fix_for None else None in
         push ~sp ~ep ~code:"E417"
           ~msg:(Printf.sprintf "a parameter family needs at least two cells; `%s[%d]` \
                                 has %d" kname n n)
           ~hint:(Printf.sprintf "a single cell is a scalar, written `%s`.%s %s" kname
                    (if inferred_kind && n = 1 then
                       Printf.sprintf " Its dimension is then inferred from its use; if \
                                       `[1]` was a dimension annotation, `%s dim 1` \
                                       states it, and compiles only where the parameter \
                                       is used as a pure number." kname
                     else "")
                    see_changes) ?fix ()
       | [ _ ] ->
         push ~sp ~ep ~code:"E119"
           ~msg:(Printf.sprintf "sized parameter families (`%s[n]`) are not \
                                 implemented yet" kname)
           ~hint:"declare the cells as separate parameters, or index the \
                  family over a named dimension (`b[province] : real`)" ()
       | _ ->
         push ~sp ~ep ~code:"E417"
           ~msg:"a parameter family has at most one sized axis"
           ~hint:"index the other axes over named dimensions \
                  (`b[province] : real[6]`)" ()
     end else begin
       (* A bracket holding anything but integers is a dimension written in
          the size bracket's place; a dimension is written with [dim]. *)
       let d = match items with
         | [ e ] -> (match eval e with Ok d -> Some d | Error _ -> None)
         | _ -> None in
       let fix = fix_for d in
       let written = match d with Some d -> render d | None -> "..." in
       push ~sp ~ep ~code:"E116"
         ~msg:"dimension brackets were replaced by the `dim` clause; brackets \
               after a kind now give a parameter family's size"
         ~hint:(if inferred_kind then
                  Printf.sprintf "write `%s dim %s`. %s" kname written see_changes
                else
                  Printf.sprintf "drop the bracket: the `%s` kind already fixes the \
                                  dimension. %s" kname see_changes) ?fix ()
     end);
  (* The `dim` clause itself. *)
  match clause with
  | None -> None
  | Some (e, sp, ep) ->
    match eval e with
    | Error why ->
      push ~sp ~ep ~code:"E103"
        ~msg:(Printf.sprintf "unknown dimension in `dim` clause: %s" why)
        ~hint:(Printf.sprintf "a dimension is %s" accepted) ();
      None
    | Ok d ->
      match kind_dim kind with
      | None -> Some d
      | Some kd when kd = d ->
        let fix = if old_end = None then Some (kind_end, ep, "") else None in
        push ~sp ~ep ~code:"E281"
          ~msg:(Printf.sprintf "the `%s` kind already has dimension %s; the `dim` \
                                clause is redundant" kname (render kd))
          ~hint:"drop the `dim` clause; only `positive` and `real` take one" ?fix ();
        None
      | Some kd ->
        push ~sp ~ep ~code:"E281"
          ~msg:(Printf.sprintf "`dim %s` contradicts the `%s` kind, whose dimension is %s"
                  (render d) kname (render kd))
          ~hint:(Printf.sprintf "keep `%s` and drop the clause, or declare the \
                                 parameter `positive dim %s` or `real dim %s`"
                   kname (render d) (render d)) ();
        None
