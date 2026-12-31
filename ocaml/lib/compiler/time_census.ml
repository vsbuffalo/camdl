(* The census of time positions.

   [census decls] lists every time position in a model: every declaration field
   typed ['k Ast.Time_pos.t], every forcing keyword whose role is a time, the
   time argument of a temporal reduction (`value_at`), the `window` of a
   `sum_observed` trigger, and the two syntactic positions inside ordinary
   expressions (the operand compared with model time `t`, and an offset added
   to or subtracted from `t`).

   The census folds over [Expr_sites.sites], which lists every expression a
   model declares and fails the build when a declaration gains a field it does
   not account for.

   The tests `test_time_census_coverage_*` in ocaml/test/test_compiler.ml
   compile models and check that every position listed here was lowered by
   the expander's [Lower] function for its kind. *)

open Ast

(* ── Temporal reductions ───────────────────────────────────────────────────── *)

type reduction =
  | Final | Mean | Integral
  | Count_above | Count_below
  | Value_at
  | Time_of_max | Time_of_min
  | First_above | First_below | Last_above | Last_below

(* The role of each positional argument of a reduction. A [Time] argument is a
   time position of the given kind; the quantity classifier obtains it as a
   typed position from [reduction_time_args], never as a bare [expr]. *)
type arg_role =
  | Series
  | Threshold
  | Time of Time_pos.instant Time_pos.kind

let all_reductions =
  [ Final; Mean; Integral; Count_above; Count_below; Value_at;
    Time_of_max; Time_of_min; First_above; First_below; Last_above; Last_below ]

let reduction_name = function
  | Final       -> "final"
  | Mean        -> "mean"
  | Integral    -> "integral"
  | Count_above -> "count_above"
  | Count_below -> "count_below"
  | Value_at    -> "value_at"
  | Time_of_max -> "time_of_max"
  | Time_of_min -> "time_of_min"
  | First_above -> "first_above"
  | First_below -> "first_below"
  | Last_above  -> "last_above"
  | Last_below  -> "last_below"

let reduction_of_name n =
  List.find_opt (fun r -> reduction_name r = n) all_reductions

let reduction_args = function
  | Final | Mean | Integral | Time_of_max | Time_of_min -> [Series]
  | Count_above | Count_below | First_above | First_below
  | Last_above | Last_below -> [Series; Threshold]
  | Value_at -> [Series; Time Time_pos.Instant]

(* The time-role arguments of a reduction call, as typed positions. The
   location is the declaration's: an argument carries no span of its own. *)
let reduction_time_args ~loc (fn : string) (args : (string * expr) list)
  : Time_pos.instant Time_pos.t list =
  match reduction_of_name fn with
  | None -> []
  | Some r ->
    let positional = List.filter_map (fun (k, e) -> if k = "" then Some e else None) args in
    let rec zip roles es =
      match roles, es with
      | Time k :: roles, e :: es -> Time_pos.make k e loc :: zip roles es
      | (Series | Threshold) :: roles, _ :: es -> zip roles es
      | [], _ | _, [] -> []
    in
    zip (reduction_args r) positional

(* ── Positions inside ordinary expressions ─────────────────────────────────── *)

let is_comparison = function
  | Lt | Le | Gt | Ge | Eq | Neq -> true
  | Add | Sub | Mul | Div | Pow -> false

(* [a ⋈ b] is [b ⋈' a]. *)
let flip_comparison = function
  | Lt -> Gt | Gt -> Lt | Le -> Ge | Ge -> Le
  | (Eq | Neq | Add | Sub | Mul | Div | Pow) as op -> op

(* Which names hold an instant. The census reads it from the declarations and
   the expander from its context, so the two make the same positions. *)
type instant_env = {
  instant_name : string -> bool;     (* an `instant`-kind parameter *)
  let_body     : string -> expr option;
}

(* Does [e] denote an instant (a point on the axis, not a duration)? `origin`,
   `date(...)`, `add_calendar_*`, model time `t`, an observation anchor, an
   `instant` parameter, a `let` of one, and an instant moved by a duration. *)
let is_instant_operand (env : instant_env) (e : expr) : bool =
  let rec go depth e =
    depth < 32 &&
    match e with
    | EIdent (("origin" | "t" | "first_obs" | "last_obs"), _) -> true
    | EIdent (n, _) | EIndex (n, _, _) ->
      env.instant_name n
      || (match env.let_body n with Some b -> go (depth + 1) b | None -> false)
    | EFuncCall (("date" | "add_calendar_months" | "add_calendar_years"), _) -> true
    | EBinOp (Add, a, b) -> go (depth + 1) a || go (depth + 1) b
    | EBinOp (Sub, a, b) -> go (depth + 1) a && not (go (depth + 1) b)
    | EUnOp (Total, a) -> go (depth + 1) a
    | ECond (_, a, b) -> go (depth + 1) a && go (depth + 1) b
    | EConst _ | EUnit _ | EBinOp _ | EUnOp _ | ESum _ | ESumStages _ | EFuncCall _ | EList _
    | ERange _ | EObsAccess _ | ERunMember _ -> false
  in
  go 0 e

(* How one operand of a comparison holds model time `t`, and so what the other
   operand is.
   - [Shifted]: `t`, or `t` moved by a duration (`t ± d`, `d + t`). The other
     operand is a date.
   - [Elapsed]: the time since an instant `X`, `t - X` (or `-(X - t)`). The
     other operand is a duration `D`, and `t - X ⋈ D` is `t ⋈ X + D`.
   - [Remaining]: the time until an instant `X`, `X - t` (or `-(t - X)`).
     `X - t ⋈ D` is `t ⋈' X - D`, with the comparison flipped. *)
type time_side =
  | Shifted of loc
  | Elapsed of { since : expr; tloc : loc }
  | Remaining of { until : expr; tloc : loc }

let time_side env (e : expr) : time_side option =
  let inst = is_instant_operand env in
  match e with
  | EIdent ("t", l) -> Some (Shifted l)
  | EBinOp (Sub, EIdent ("t", l), x)
  | EUnOp (Neg, EBinOp (Sub, x, EIdent ("t", l))) when inst x ->
    Some (Elapsed { since = x; tloc = l })
  | EBinOp (Sub, x, EIdent ("t", l))
  | EUnOp (Neg, EBinOp (Sub, EIdent ("t", l), x)) when inst x ->
    Some (Remaining { until = x; tloc = l })
  | EBinOp ((Add | Sub), EIdent ("t", l), _) | EBinOp (Add, _, EIdent ("t", l)) -> Some (Shifted l)
  | EConst _ | EUnit _ | EIdent _ | EIndex _ | EBinOp _ | EUnOp _ | ESum _ | ESumStages _
  | ECond _ | EFuncCall _ | EList _ | ERange _ | EObsAccess _ | ERunMember _ -> None

(* A comparison with model time, read as a comparison of `t` with a date: the
   date (an instant position), the location of `t`, and the comparison with
   the date replaced by a lowered expression for it. For a [Shifted] side the
   date is the other operand as written, and the comparison keeps its shape;
   for an elapsed or remaining time it is `X + D` or `X - D`, and the
   comparison becomes `t ⋈ date`. *)
type time_comparison = { date : expr; tloc : loc; with_date : expr -> expr }

let time_comparison env (e : expr) : time_comparison option =
  match e with
  | EBinOp (op, l, r) when is_comparison op ->
    (* [side] holds `t`, [other] is what it is compared with, and [op'] is the
       comparison read with [side] on the left. *)
    let read side other op' rebuild_shifted =
      match time_side env side with
      | Some (Shifted tloc) -> Some { date = other; tloc; with_date = rebuild_shifted }
      | Some (Elapsed { since; tloc }) ->
        Some { date = EBinOp (Add, since, other); tloc;
               with_date = (fun d -> EBinOp (op', EIdent ("t", tloc), d)) }
      | Some (Remaining { until; tloc }) ->
        Some { date = EBinOp (Sub, until, other); tloc;
               with_date = (fun d -> EBinOp (flip_comparison op', EIdent ("t", tloc), d)) }
      | None -> None
    in
    (match read l r op (fun d -> EBinOp (op, l, d)) with
     | Some c -> Some c
     | None -> read r l (flip_comparison op) (fun d -> EBinOp (op, d, r)))
  | EConst _ | EUnit _ | EIdent _ | EIndex _ | EBinOp _ | EUnOp _ | ESum _ | ESumStages _
  | ECond _ | EFuncCall _ | EList _ | ERange _ | EObsAccess _ | ERunMember _ -> None

(* The positions a node itself makes, with their sub-expression: a comparison
   with model time makes its date an instant position ([time_comparison]);
   `t ± d` / `d + t` makes [d] a runtime offset. Syntactic: `t` is the
   reserved model-time name (`reserved_time_names` in the expander), so no
   binding can shadow it. *)
let node_positions env (e : expr) : Time_pos.any list =
  match time_comparison env e with
  | Some { date; tloc; _ } -> [Time_pos.Any (Time_pos.make Time_pos.Instant date tloc)]
  | None ->
    (match e with
     | EBinOp ((Add | Sub), EIdent ("t", l), d) | EBinOp (Add, d, EIdent ("t", l)) ->
       [Time_pos.Any (Time_pos.make Time_pos.Runtime_offset d l)]
     | EConst _ | EUnit _ | EIdent _ | EIndex _ | EBinOp _ | EUnOp _ | ESum _ | ESumStages _
     | ECond _ | EFuncCall _ | EList _ | ERange _ | EObsAccess _ | ERunMember _ -> [])

(* The direct sub-expressions of a node that are not time positions: the
   children the walks over ordinary expressions (E321, E360) descend
   into. A position's own expression is judged by its [Lower] function, so the
   walk must not judge it a second time. *)
let ordinary_children env (e : expr) : expr list =
  match e with
  | EBinOp (op, l, _) when is_comparison op && time_side env l <> None -> [l]
  | EBinOp (op, _, r) when is_comparison op && time_side env r <> None -> [r]
  | EBinOp ((Add | Sub), (EIdent ("t", _) as t), _) | EBinOp (Add, _, (EIdent ("t", _) as t)) -> [t]
  | EFuncCall (fn, args) ->
    (match reduction_of_name fn with
     | None -> Time_typing.subexprs e
     | Some r ->
       let rec keep roles args =
         match roles, args with
         | Time _ :: roles, ("", _) :: args -> keep roles args
         | (Series | Threshold) :: roles, ("", a) :: args -> a :: keep roles args
         | roles, (k, a) :: args when k <> "" -> a :: keep roles args
         | _, (_, a) :: args -> a :: keep [] args
         | _, [] -> []
       in
       keep (reduction_args r) args)
  | _ -> Time_typing.subexprs e

(* Every `t`-comparison and `t`-offset position in an expression, at any depth
   (a position's own expression is searched too). *)
let rec expression_positions env (e : expr) : Time_pos.any list =
  node_positions env e @ List.concat_map (expression_positions env) (Time_typing.subexprs e)

(* The time arguments of every reduction in an expression, at any depth. *)
let rec reduction_positions ~loc (e : expr) : Time_pos.any list =
  let here = match e with
    | EFuncCall (fn, args) ->
      List.map (fun p -> Time_pos.Any p) (reduction_time_args ~loc fn args)
    | EConst _ | EUnit _ | EIdent _ | EIndex _ | EBinOp _ | EUnOp _ | ESum _ | ESumStages _
    | ECond _ | EList _ | ERange _ | EObsAccess _ | ERunMember _ -> []
  in
  here @ List.concat_map (reduction_positions ~loc) (Time_typing.subexprs e)

(* `window = w` of every `sum_observed(...)` in a trigger predicate: a span. *)
let trigger_windows ~loc (p : trig_pred) : Time_pos.span Time_pos.t list =
  let rec in_expr (e : expr) =
    match e with
    | EFuncCall ("sum_observed", args) ->
      List.filter_map (fun (k, a) ->
        if k = "window" then Some (Time_pos.make Time_pos.Span a loc) else None) args
    | EBinOp (_, a, b) -> in_expr a @ in_expr b
    | EUnOp (_, a) -> in_expr a
    | EConst _ | EUnit _ | EIdent _ | EIndex _ | ESum _ | ESumStages _ | ECond _ | EFuncCall _
    | EList _ | ERange _ | EObsAccess _ | ERunMember _ -> []
  in
  let rec go = function
    | TgAtom e -> in_expr e
    | TgAnd (a, b) | TgOr (a, b) -> go a @ go b
    | TgNot a -> go a
  in
  go p

(* Which names hold an instant, from the declarations. *)
let instant_env_of (decls : declaration list) : instant_env =
  let instant_params = Expr_sites.instant_param_names decls in
  let lets = List.filter_map (fun d ->
      match d with DLet lb -> Some (lb.lname, lb.lbody) | _ -> None) decls in
  { instant_name = (fun n -> List.mem n instant_params);
    let_body = (fun n -> List.assoc_opt n lets) }

(* ── The census ────────────────────────────────────────────────────────────── *)

(* What the model holds: [lowered], the positions an expansion site lowers
   through its kind's [Lower] function (declaration fields, forcing keywords,
   reduction arguments, trigger windows); and [in_expr], the ordinary
   expressions whose `t`-comparisons and `t`-offsets are positions. No site
   folds those on its own (the enclosing expression is lowered whole), so the
   expander judges them from the census; which they are depends on which names
   hold an instant ([instant_env]). [values] are the values given to `instant`
   parameters, with the names diagnostics give them: resolved as ordinary
   expressions where they are used, so, like [in_expr], judged from here. *)
type found = {
  lowered : Time_pos.any list;
  in_expr : expr list;
  values  : (string * Time_pos.instant Time_pos.t) list;
}

let found_at (s : Expr_sites.site) : found =
  let none = { lowered = []; in_expr = []; values = [] } in
  match s.content with
  | Time p -> { none with lowered = [p] }
  | Instant_value (name, p) -> { none with values = [(name, p)] }
  | Trigger p ->
    { none with lowered = List.map (fun p -> Time_pos.Any p) (trigger_windows ~loc:s.loc p) }
  | Value e ->
    { none with in_expr = [e];
                lowered = (if s.kind = Quantity then reduction_positions ~loc:s.loc e else []) }
  | Word e | Level_cells e -> { none with in_expr = [e] }
  | Cell (_, items) | Flow (_, items) ->
    { none with in_expr = List.map (function IPosn e | INamed (_, e) | IStage e -> e) items }
  | Where _ | Cell_family _ -> none

let found_of (decls : declaration list) : found =
  let all = List.map found_at (Expr_sites.sites decls) in
  { lowered = List.concat_map (fun f -> f.lowered) all;
    in_expr = List.concat_map (fun f -> f.in_expr) all;
    values = List.concat_map (fun f -> f.values) all }

let in_expr_positions decls (f : found) =
  List.concat_map (expression_positions (instant_env_of decls)) f.in_expr

(* Every time position in the model. *)
let census (decls : declaration list) : Time_pos.any list =
  let f = found_of decls in
  f.lowered @ in_expr_positions decls f @ List.map (fun (_, p) -> Time_pos.Any p) f.values

(* The `t`-comparison and `t`-offset positions alone. *)
let in_expression_positions (decls : declaration list) : Time_pos.any list =
  in_expr_positions decls (found_of decls)

(* The values given to `instant` parameters, with their names. *)
let value_positions (decls : declaration list) : (string * Time_pos.instant Time_pos.t) list =
  (found_of decls).values
