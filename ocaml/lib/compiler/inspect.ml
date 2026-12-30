(** [camdlc inspect] and [camdlc check]: a model's structure printed for a
    person, and the compiler's verdict on it.

    {!run_inspect} compiles a file through the front end only
    ([Compiler.compile_detail_result]: parsing and expansion), so what it
    shows is the expanded model before validation, dimension checking,
    differentiation, constant folding and loop-invariant code motion; the
    gradient fields are empty, and a model that a full compile would reject
    can still be inspected. It prints the expansion's warnings to standard
    error, then one report, chosen by an {!inspect_cmd}, to standard output.
    It reads two things the IR has lost from the expander's context: the
    declarations as written (a parameter's [#'] block, a [let] body, a
    table's source file), and the dimensions of each compartment, through
    which {!Pp_expr} prints [S_child] as [S[child]]. Each report is one
    [run_*] function. The [--cost-report] is a measure of where evaluation
    work lies: expression sizes, how many sum terms {!Constant_fold} would
    remove, how often each binding is reused, with its {!Expr_analysis}
    class, and two patterns worth rewriting ([1 - exp(x)], and repeated
    subexpressions, counted by a hash that can collide).

    {!run_check} runs the whole analysis a compile runs
    ([Compiler.collect_detail]: through validation, dimension checking,
    lints and differentiation), so it cannot disagree with a compile about
    whether a model is valid. It prints the diagnostics and either exits 1
    on an error or prints a one-line verdict with the number of warnings.

    The command line is parsed in [camdlc.ml], which builds the
    {!inspect_opts}. When several report flags are given, one wins by a
    fixed precedence and the others are ignored without a message. *)

open Ast

(* ── Helpers ─────────────────────────────────────────────────────────────── *)

(** The {!Pp_expr.split_fn} that prints an expanded compartment name such
    as [S_child] as [S[child]], built from the model's stratify
    declarations and dimension levels. *)
let make_split ctx =
  let base_dims = List.map (fun cd ->
    let dims = List.filter_map (fun sd ->
      let applies = match sd.sonly with
        | None -> true
        | Some only -> List.mem cd.cname only
      in
      if applies then Some sd.sdim else None
    ) ctx.Expander.stratifies in
    (cd.cname, dims)
  ) ctx.Expander.comp_decls in
  (* A report runs only after expansion emitted no error, so an undeclared
     stratify dimension (E214, from the expander) cannot reach here. The
     lookups of a dimension's levels in this file therefore render nothing
     for [None] rather than diagnose; they go through [Expander.dim_values],
     the accessor of a dimension's levels. *)
  let dim_vals = List.filter_map (fun sd ->
    Option.map (fun vs -> (sd.sdim, vs)) (Expander.dim_values ctx sd.sdim)
  ) ctx.Expander.stratifies in
  Pp_expr.make_split_map base_dims dim_vals

let pp_rate ?(ascii=false) ~split ppf expr =
  Pp_expr.pp ~mode:Pp_expr.Dsl ~split ~ascii ppf expr

(** Format a number with thousands separators: 5983740 → "5,983,740" *)
let fmt_number n =
  let s = string_of_int n in
  let len = String.length s in
  let buf = Buffer.create (len + len / 3) in
  String.iteri (fun i c ->
    if i > 0 && (len - i) mod 3 = 0 then Buffer.add_char buf ',';
    Buffer.add_char buf c
  ) s;
  Buffer.contents buf

(** Render a guard in human-readable form. *)
let pp_guard ~ascii ppf g =
  let neq = if ascii then "!=" else "\xe2\x89\xa0" in  (* ≠ *)
  let relop_str = function
    | RLt -> "<" | RLe -> "<=" | RGt -> ">" | RGe -> ">=" | REq -> "==" | RNe -> neq in
  let rec fmt_gexpr = function
    | EIdent (s, _) -> s
    | EIndex (b, items, _) ->
      let fi = function
        | IPosn e | IStage e -> fmt_gexpr e
        | INamed (l, e) -> Printf.sprintf "%s = %s" l (fmt_gexpr e)
      in
      Printf.sprintf "%s[%s]" b (String.concat ", " (List.map fi items))
    | _ -> "?"
  in
  let operand_str = function
    | GoNum f -> Printf.sprintf "%g" f
    | GoName n -> n
    | GoExpr e -> fmt_gexpr e
  in
  let rec pp ppf = function
    | GEq  (a, b) -> Fmt.pf ppf "%s == %s" a b
    | GNeq (a, b) -> Fmt.pf ppf "%s %s %s" a neq b
    | GTab (t, idxs, op, v) ->
      Fmt.pf ppf "%s[%s] %s %s" t (String.concat "," idxs) (relop_str op) (operand_str v)
    | GCmp (lhs, op, v) ->
      Fmt.pf ppf "%s %s %s" (fmt_gexpr lhs) (relop_str op) (operand_str v)
    | GAnd (g1, g2) -> Fmt.pf ppf "%a and %a" pp g1 pp g2
    | GOr  (g1, g2) -> Fmt.pf ppf "%a or %a"  pp g1 pp g2
  in
  pp ppf g

(** Render index bindings in [v in dim, ...] form. *)
let pp_indices ppf ibs =
  let pp_one ppf ib = match ib with
    | IBind (v, d) ->
      Fmt.pf ppf "%s in " v;
      Term_style.dimension Fmt.string ppf d
    | IConsec (v, vn, d) ->
      Fmt.pf ppf "(%s, %s) in consecutive(" v vn;
      Term_style.dimension Fmt.string ppf d;
      Fmt.pf ppf ")"
    | IComp v ->
      Fmt.pf ppf "%s in " v;
      Term_style.dim_style Fmt.string ppf "compartments"
    | IStages (v, c) -> Fmt.pf ppf "%s in stages(%s)" v c
  in
  Fmt.pf ppf "[";
  List.iteri (fun i ib ->
    if i > 0 then Fmt.pf ppf ", ";
    pp_one ppf ib
  ) ibs;
  Fmt.pf ppf "]"

(** Find all IR transitions whose name starts with [base_name] or equals it. *)
let transitions_for_base (trs : Ir.transition list) base_name =
  List.filter (fun (t : Ir.transition) ->
    Expander.is_expansion_of ~base:base_name t.name) trs

(** Pattern match: glob where * matches any substring. *)
let glob_match pattern s =
  if not (String.contains pattern '*') then pattern = s
  else begin
    let parts = String.split_on_char '*' pattern in
    let rec check s = function
      | [] -> s = ""
      | [last] ->
        let n = String.length last in
        String.length s >= n &&
        String.sub s (String.length s - n) n = last
      | part :: rest ->
        let n = String.length part in
        if String.length s < n then false
        else if String.sub s 0 n = part then
          (* consume part then search for rest *)
          let s' = String.sub s n (String.length s - n) in
          let rec try_pos i =
            if i > String.length s' then false
            else check (String.sub s' i (String.length s' - i)) rest
            || try_pos (i + 1)
          in
          try_pos 0
        else false
    in
    match parts with
    | [] -> true
    | [""] -> true  (* pattern is just "*" or "" *)
    | first :: rest ->
      let n = String.length first in
      if n > 0 then
        String.length s >= n && String.sub s 0 n = first
        && check (String.sub s n (String.length s - n)) rest
      else
        check s rest
  end

(* Render a parsed `#'` doc block inline after a declaration: the prose as
   `# …`, then the @symbol (in parameter colour) and @ref (bracketed), each
   shown only if present. Shared by the parameter / compartment / transition
   listings. *)
let render_doc ppf (d : Ast.doc) =
  (match d.d_text with
   | Some t ->
     Term_style.dim_style Fmt.string ppf "   # ";
     Term_style.dim_style Fmt.string ppf t
   | None -> ());
  (match d.d_symbol with
   | Some s -> Fmt.pf ppf "  "; Term_style.param Fmt.string ppf s
   | None -> ());
  (match d.d_ref with
   | Some r -> Term_style.dim_style Fmt.string ppf (Printf.sprintf "  [%s]" r)
   | None -> ())

(* Human-readable name for a parameter kind. The default summary and
   --parameters group parameters by these labels; --dims prints each
   parameter's label. *)
let pkind_str (k : Ast.param_type) : string = match k with
  | Ast.PRate -> "rate" | Ast.PProbability -> "probability"
  | Ast.PPositive -> "positive" | Ast.PCount -> "count" | Ast.PReal -> "real"
  | Ast.PInstant -> "instant" | Ast.PDuration -> "duration"

(* Presentation order for the parameter-kind groupings. [instant] and
   [duration] are not in it: the summary's per-kind counts leave them out,
   and --parameters lists them under "other". *)
let kind_order = ["rate"; "probability"; "positive"; "count"; "real"]

(* Find the source AST declaration for an IR parameter: a scalar matches by
   name; an indexed declaration matches its expanded leaves by the `<base>_`
   prefix, and also the bare base name, which no expanded leaf has. *)
let decl_of_param (ctx : Expander.context) (p : Ir.parameter) : Ast.param_decl option =
  List.find_opt (fun pd ->
    match pd with
    | Ast.PScalar s -> s.pname = p.name
    | Ast.PIndexed ix ->
      p.name = ix.pname || Expander.is_indexed_leaf ~base:ix.pname p.name
  ) ctx.Expander.param_decls

(* ── --summary ───────────────────────────────────────────────────────────── *)

let run_summary ppf (model : Ir.model) ctx (sum : Expander.model_summary) =
  Term_style.bold (Term_style.transition Fmt.string) ppf model.name;
  Fmt.pf ppf "@\n";
  (* The model's own `#'` block — the answer to "what is this model?"
     without opening the file. Prose paragraphs first, then each structured
     tag in file order (`@ref` bracketed). *)
  (match model.doc_index.di_model with
   | Some d ->
     Fmt.pf ppf "@\n";
     (match d.Ir.md_text with
      | Some t ->
        List.iter
          (fun line ->
             if line = "" then Fmt.pf ppf "@\n"
             else begin
               Term_style.dim_style Fmt.string ppf "  ";
               Term_style.dim_style Fmt.string ppf line;
               Fmt.pf ppf "@\n"
             end)
          (String.split_on_char '\n' t)
      | None -> ());
     List.iter
       (fun (k, v) ->
          let vals = match v with Ir.TagOne s -> [ s ] | Ir.TagMany ss -> ss in
          List.iter (fun s ->
            let line =
              if k = "ref" then Printf.sprintf "  [%s]" s
              else if s = "" then Printf.sprintf "  @%s" k
              else Printf.sprintf "  @%s %s" k s
            in
            Term_style.dim_style Fmt.string ppf line;
            Fmt.pf ppf "@\n") vals)
       d.Ir.md_tags
   | None -> ());
  Fmt.pf ppf "@\n";
  let lbl s = Term_style.dim_style Fmt.string ppf s in
  let num n = Term_style.bold Fmt.string ppf (fmt_number n) in
  (* Compartments *)
  lbl "  compartments   ";
  (if sum.base_compartment_count = sum.expanded_compartment_count then
     num sum.expanded_compartment_count
   else begin
     num sum.base_compartment_count;
     let dims = List.filter_map (fun sd ->
       Option.map (fun vs -> Printf.sprintf "%d %s" (List.length vs) sd.sdim)
         (Expander.dim_values ctx sd.sdim)
     ) ctx.Expander.stratifies in
     if dims <> [] then (
       Fmt.pf ppf " base";
       List.iter (fun d ->
         Term_style.dim_style Fmt.string ppf " \xc3\x97 ";  (* × *)
         Fmt.pf ppf "%s" d
       ) dims;
       Fmt.pf ppf " = ";
       num sum.expanded_compartment_count;
       Fmt.pf ppf " expanded"
     ) else (
       Fmt.pf ppf " expanded"
     )
   end);
  let n_derived = List.length model.derived_compartments in
  if n_derived > 0 then begin
    Fmt.pf ppf " (+ ";
    num n_derived;
    Fmt.pf ppf " derived)"
  end;
  Fmt.pf ppf "@\n";
  (* Transitions *)
  lbl "  transitions     ";
  num sum.base_transition_count;
  Fmt.pf ppf " base ";
  Term_style.dim_style Fmt.string ppf "\xe2\x86\x92 ";  (* → *)
  num sum.expanded_transition_count;
  Fmt.pf ppf " expanded";
  if sum.filtered_transition_count > 0 then (
    Fmt.pf ppf " (+ ";
    num sum.filtered_transition_count;
    Fmt.pf ppf " filtered by where)"
  ) else
    Fmt.pf ppf " (+ 0 filtered by where)";
  Fmt.pf ppf "@\n";
  (* Parameters — summary groups parameters by declared kind. Full
     per-parameter listing is available via `camdlc inspect --parameters`,
     because a model with many parameters would not fit on one line here.
     Reports both declarations (source-level) and expanded count (IR
     params after `p[dim]` stratification), matching the
     compartments line's "N base × dim = M expanded" shape. *)
  lbl "  parameters      ";
  let n_decl = sum.param_count in
  let n_exp  = List.length model.parameters in
  if n_decl = n_exp then (
    num n_exp;
    Fmt.pf ppf " declared"
  ) else (
    num n_decl;
    Fmt.pf ppf " declared";
    Fmt.pf ppf " \xe2\x86\x92 ";  (* → *)
    num n_exp;
    Fmt.pf ppf " expanded"
  );
  if model.parameters <> [] then (
    let kind_of (p : Ir.parameter) =
      match decl_of_param ctx p with
      | Some (Ast.PScalar pd)  -> pkind_str pd.pkind
      | Some (Ast.PIndexed pd) -> pkind_str pd.pkind
      | None -> "?"
    in
    (* Count by kind, in [kind_order]. *)
    let counts_by_kind = List.map (fun k ->
      (k, List.length (List.filter (fun p -> kind_of p = k) model.parameters))
    ) kind_order in
    let nonzero = List.filter (fun (_, n) -> n > 0) counts_by_kind in
    if nonzero <> [] then (
      Fmt.pf ppf " (";
      List.iteri (fun i (k, n) ->
        if i > 0 then Fmt.pf ppf ", ";
        Fmt.pf ppf "%d " n;
        Term_style.param Fmt.string ppf k
      ) nonzero;
      Fmt.pf ppf ")"
    )
  );
  Fmt.pf ppf "@\n";
  (* Tables *)
  lbl "  tables          ";
  num sum.table_count;
  if ctx.table_decls <> [] then (
    Fmt.pf ppf " (";
    List.iteri (fun i td ->
      if i > 0 then Fmt.pf ppf ", ";
      Term_style.table Fmt.string ppf td.tname;
      if td.taxes <> [] then (
        let axis_strs = List.map (fun (a : table_axis_decl) ->
          if a.ta_label = a.ta_dim then a.ta_dim
          else a.ta_label ^ ": " ^ a.ta_dim) td.taxes in
        Term_style.dim_style Fmt.string ppf ("[" ^ String.concat ", " axis_strs ^ "]")
      );
      if td.tcell = TCellList then
        Term_style.dim_style Fmt.string ppf "[]"
    ) ctx.table_decls;
    Fmt.pf ppf ")"
  );
  Fmt.pf ppf "@\n";
  (* Let bindings *)
  lbl "  let bindings    ";
  num sum.let_binding_count;
  if ctx.let_bindings <> [] then (
    Fmt.pf ppf " (";
    List.iteri (fun i lb ->
      if i > 0 then Fmt.pf ppf ", ";
      Term_style.table Fmt.string ppf lb.lname;
      if lb.lindices <> [] then pp_indices ppf lb.lindices
    ) ctx.let_bindings;
    Fmt.pf ppf ")"
  );
  Fmt.pf ppf "@\n";
  (* Dimensions *)
  lbl "  dimensions      ";
  let strats = ctx.Expander.stratifies in
  if strats = [] then
    Term_style.dim_style Fmt.string ppf "none"
  else
    List.iteri (fun i sd ->
      if i > 0 then Fmt.pf ppf ", ";
      Term_style.dimension Fmt.string ppf sd.sdim;
      Fmt.pf ppf " = [";
      let vs = Option.value ~default:[] (Expander.dim_values ctx sd.sdim) in
      List.iteri (fun j v ->
        if j > 0 then Fmt.pf ppf ", ";
        Fmt.pf ppf "%s" v
      ) vs;
      Fmt.pf ppf "]";
      (match Domain_registry.find_by_name ctx.Expander.domains sd.sdim with
       | Some info ->
         let ord_tag =
           match info.ordering, info.source with
           | Ordered Declared, Src_range -> " (ordered: range)"
           | Ordered Declared, _ -> " (ordered: declared)"
           | Ordered (By_key col), Src_file { path; _ } ->
             Printf.sprintf " (ordered: order_by %S from %S)" col path
           | Ordered (By_key col), _ ->
             Printf.sprintf " (ordered: order_by %S)" col
           | Unordered, Src_file { path; _ } ->
             Printf.sprintf " (unordered: %S)" path
           | Unordered, _ -> " (unordered)"
         in
         Term_style.dim_style Fmt.string ppf ord_tag
       | None -> ());
      (* Append the dimension's `#'` doc text, if any (dims are not in the IR,
         so the summary is their surfacing point). *)
      (match List.find_opt (fun (de : dimensions_entry) -> de.dename = sd.sdim)
               ctx.Expander.dim_decls with
       | Some { dedoc = Some { d_text = Some t; _ }; _ } ->
         Term_style.dim_style Fmt.string ppf (Printf.sprintf "  # %s" t)
       | _ -> ())
    ) strats;
  Fmt.pf ppf "@\n";
  (* Observations *)
  lbl "  observations    ";
  num sum.obs_count;
  Fmt.pf ppf " streams@\n";
  (* Interventions *)
  lbl "  interventions   ";
  num sum.interv_count;
  Fmt.pf ppf " (0 active by default)@\n";
  (* Scheduled advancement reports, when any advance(D) events are declared *)
  List.iter
    (fun (ev_name, dim_name, enrolled, excluded_derived, unaffected, n_actions) ->
       lbl "  advancement     ";
       Fmt.pf ppf "%s: advance(%s) -> %d generated transfers@\n"
         ev_name dim_name n_actions;
       Fmt.pf ppf "                  enrolled: [%s]" (String.concat ", " enrolled);
       if excluded_derived <> [] then
         Fmt.pf ppf "; excluded derived: [%s]" (String.concat ", " excluded_derived);
       if unaffected <> [] then
         Fmt.pf ppf "; unaffected: [%s]" (String.concat ", " unaffected);
       Fmt.pf ppf "@\n")
    ctx.Expander.advance_reports

(* ── --cost-report ───────────────────────────────────────────────────────────
   A read-only cost analysis of the compiled IR: where the per-step
   evaluation work concentrates, what the sparse-coupling fold collapses, how
   much shared bindings are reused, and which rewrite-eligible idioms appear.
   Nothing here mutates the model: the constant-fold comparison runs on the
   copy [Constant_fold.fold_model] returns. Gradient-node costs are not
   reported: inspect compiles the front end only (no autodiff), so
   `rate_grad` is empty here. *)

(* Total node count of an expression tree (every constructor counts as 1). *)
let rec expr_node_count (e : Ir.expr) : int =
  let open Ir in
  match e with
  | Const _ | UnitLiteral _ | Param _ | ConstRef _ | Pop _ | PopSum _ | Time | Dt | TimeFunc _ | ForcingBasis _
  | BindingRef _ | PerEvalRef _ | Projected | ObsColumnRef _ | ObsFlowRef _ | ObsAnchor _ -> 1
  | BinOp b -> 1 + expr_node_count b.left + expr_node_count b.right
  | UnOp u  -> 1 + expr_node_count u.arg
  | Cond c  -> 1 + expr_node_count c.pred + expr_node_count c.then_ + expr_node_count c.else_
  | TableLookup (_, idxs) -> 1 + List.fold_left (fun a i -> a + expr_node_count i) 0 idxs
  | Reduce terms -> 1 + List.fold_left (fun a t -> a + expr_node_count t) 0 terms
  | UncheckedDim u -> 1 + expr_node_count u.inner

(* Total Reduce-term count across an expr tree (sum of arities of all Reduce
   nodes). Walks into every child so nested Reduces all count. *)
let rec reduce_term_count (e : Ir.expr) : int =
  let open Ir in
  match e with
  | Reduce terms ->
    List.length terms
    + List.fold_left (fun a t -> a + reduce_term_count t) 0 terms
  | BinOp b -> reduce_term_count b.left + reduce_term_count b.right
  | UnOp u  -> reduce_term_count u.arg
  | Cond c  -> reduce_term_count c.pred + reduce_term_count c.then_ + reduce_term_count c.else_
  | TableLookup (_, idxs) -> List.fold_left (fun a i -> a + reduce_term_count i) 0 idxs
  | UncheckedDim u -> reduce_term_count u.inner
  | Const _ | UnitLiteral _ | Param _ | ConstRef _ | Pop _ | PopSum _ | Time | Dt | TimeFunc _ | ForcingBasis _
  | BindingRef _ | PerEvalRef _ | Projected | ObsColumnRef _ | ObsFlowRef _ | ObsAnchor _ -> 0

(* Count BindingRefs to [name] within an expr tree. *)
let rec count_bindingref name (e : Ir.expr) : int =
  let open Ir in
  match e with
  | BindingRef n -> if n = name then 1 else 0
  | PerEvalRef _ -> 0   (* a per-eval ref is not a BindingRef *)
  | BinOp b -> count_bindingref name b.left + count_bindingref name b.right
  | UnOp u  -> count_bindingref name u.arg
  | Cond c  -> count_bindingref name c.pred + count_bindingref name c.then_ + count_bindingref name c.else_
  | TableLookup (_, idxs) -> List.fold_left (fun a i -> a + count_bindingref name i) 0 idxs
  | Reduce terms -> List.fold_left (fun a t -> a + count_bindingref name t) 0 terms
  | UncheckedDim u -> count_bindingref name u.inner
  | Const _ | UnitLiteral _ | Param _ | ConstRef _ | Pop _ | PopSum _ | Time | Dt | TimeFunc _ | ForcingBasis _ | Projected
  | ObsColumnRef _ | ObsFlowRef _ | ObsAnchor _ -> 0

(* All rate exprs of a model. Gradients are absent in front-end-only
   compilation, and bindings are counted separately, so their bodies are not
   included here. *)
let rate_exprs (m : Ir.model) : Ir.expr list =
  List.map (fun (t : Ir.transition) -> t.rate) m.transitions

(* `1 - exp(x)` shaped subexprs: the numerically-unstable hazard-probability
   form. As x → 0, exp(x) → 1 and the subtraction loses precision to
   catastrophic cancellation, which `expm1` and `prob_q_from_rate_dt`
   (rust/crates/sim/src/inference/numerics.rs) avoid. Matches
   BinOp(Sub, Const 1.0, UnOp(Exp, _))
   for any exponent (the cancellation is in the `1 - ·`, independent of the
   argument's shape). Counts every occurrence anywhere in the tree. *)
let rec count_hazard_idioms (e : Ir.expr) : int =
  let open Ir in
  let here = match e with
    | BinOp { op = Sub; left = Const 1.0;
              right = UnOp { op = Exp; _ } } -> 1
    | _ -> 0
  in
  here + (match e with
    | BinOp b -> count_hazard_idioms b.left + count_hazard_idioms b.right
    | UnOp u  -> count_hazard_idioms u.arg
    | Cond c  -> count_hazard_idioms c.pred + count_hazard_idioms c.then_ + count_hazard_idioms c.else_
    | TableLookup (_, idxs) -> List.fold_left (fun a i -> a + count_hazard_idioms i) 0 idxs
    | Reduce terms -> List.fold_left (fun a t -> a + count_hazard_idioms t) 0 terms
    | UncheckedDim u -> count_hazard_idioms u.inner
    | Const _ | UnitLiteral _ | Param _ | ConstRef _ | Pop _ | PopSum _ | Time | Dt | TimeFunc _ | ForcingBasis _
    | BindingRef _ | PerEvalRef _ | Projected | ObsColumnRef _ | ObsFlowRef _ | ObsAnchor _ -> 0)

(* Structural hash of an expr, for detecting duplicated subexpressions: a
   recursive polynomial hash over the constructor shape and leaf payloads. A
   collision merges the counts of two different subexpressions; the hash
   drives only the advisory duplicate count. *)
let rec expr_hash (e : Ir.expr) : int =
  let open Ir in
  let mix tag parts = List.fold_left (fun h p -> (h * 31 + p) land max_int) (tag * 2654435761 land max_int) parts in
  match e with
  | Const f -> mix 1 [ Hashtbl.hash f ]
  | Param p -> mix 2 [ Hashtbl.hash p ]
  | ConstRef c -> mix 19 [ Hashtbl.hash c ]
  | Pop c -> mix 3 [ Hashtbl.hash c ]
  | PopSum cs -> mix 4 [ Hashtbl.hash cs ]
  | Time -> mix 5 []
  | Dt -> mix 6 []
  | TimeFunc n -> mix 7 [ Hashtbl.hash n ]
  | BindingRef n -> mix 8 [ Hashtbl.hash n ]
  | PerEvalRef n -> mix 17 [ Hashtbl.hash n ]
  | Projected -> mix 9 []
  | BinOp b -> mix 10 [ Hashtbl.hash b.op; expr_hash b.left; expr_hash b.right ]
  | UnOp u -> mix 11 [ Hashtbl.hash u.op; expr_hash u.arg ]
  | Cond c -> mix 12 [ expr_hash c.pred; expr_hash c.then_; expr_hash c.else_ ]
  | TableLookup (n, idxs) -> mix 13 (Hashtbl.hash n :: List.map expr_hash idxs)
  | Reduce terms -> mix 14 (List.map expr_hash terms)
  | UncheckedDim u -> mix 15 [ expr_hash u.inner ]
  | UnitLiteral u -> mix 20 [ Hashtbl.hash u.value; u.dim_p; u.dim_t ]
  | ObsColumnRef c -> mix 16 [ Hashtbl.hash c ]
  | ObsFlowRef f -> mix 21 [ Hashtbl.hash f ]
  | ObsAnchor a -> mix 18 [ Hashtbl.hash a.anchor; Hashtbl.hash a.offset ]
  | ForcingBasis { forcing; index; space } -> mix 19 [ Hashtbl.hash forcing; index; Hashtbl.hash space ]

(* Number of distinct non-trivial subexpressions that recur ≥ [threshold]
   times across all given roots. "Non-trivial" excludes single-node leaves
   (a repeated `Const 0.0` is not interesting). Uses [expr_hash] as the
   structural key. *)
let count_duplicated_subexprs ?(threshold = 3) (roots : Ir.expr list) : int =
  let counts : (int, int) Hashtbl.t = Hashtbl.create 256 in
  let rec walk (e : Ir.expr) =
    let open Ir in
    (if expr_node_count e > 1 then
       let h = expr_hash e in
       Hashtbl.replace counts h (1 + (Option.value ~default:0 (Hashtbl.find_opt counts h))));
    match e with
    | BinOp b -> walk b.left; walk b.right
    | UnOp u  -> walk u.arg
    | Cond c  -> walk c.pred; walk c.then_; walk c.else_
    | TableLookup (_, idxs) -> List.iter walk idxs
    | Reduce terms -> List.iter walk terms
    | UncheckedDim u -> walk u.inner
    | Const _ | UnitLiteral _ | Param _ | ConstRef _ | Pop _ | PopSum _ | Time | Dt | TimeFunc _ | ForcingBasis _
    | BindingRef _ | PerEvalRef _ | Projected | ObsColumnRef _ | ObsFlowRef _ | ObsAnchor _ -> ()
  in
  List.iter walk roots;
  Hashtbl.fold (fun _ n acc -> if n >= threshold then acc + 1 else acc) counts 0

let run_cost_report ppf (model : Ir.model) _ctx =
  let lbl s = Term_style.dim_style Fmt.string ppf s in
  let num n = Term_style.bold Fmt.string ppf (fmt_number n) in
  Term_style.bold (Term_style.transition Fmt.string) ppf model.name;
  Fmt.pf ppf " cost report@\n@\n";

  (* ── Counts ─────────────────────────────────────────────────────── *)
  let n_tr = List.length model.transitions in
  let n_bind = List.length model.bindings in
  let rates = rate_exprs model in
  let total_nodes = List.fold_left (fun a e -> a + expr_node_count e) 0 rates in
  (* Max rate-expr node count, with the holding transition's name. *)
  let (max_nodes, max_name) =
    List.fold_left (fun (mx, nm) (t : Ir.transition) ->
      let c = expr_node_count t.rate in
      if c > mx then (c, t.name) else (mx, nm)) (0, "") model.transitions
  in
  lbl "  transitions       "; num n_tr; Fmt.pf ppf "@\n";
  lbl "  bindings          "; num n_bind; Fmt.pf ppf "@\n";
  lbl "  rate nodes        "; num total_nodes; Fmt.pf ppf " total, ";
  num max_nodes; Fmt.pf ppf " max";
  if max_name <> "" then (
    Fmt.pf ppf " (";
    Term_style.transition Fmt.string ppf max_name;
    Fmt.pf ppf ")");
  Fmt.pf ppf "@\n";

  (* ── Constant-fold collapse (Reduce terms before/after) ─────────── *)
  let folded = Constant_fold.fold_model model in
  let folded_rates = rate_exprs folded in
  let reduce_before = List.fold_left (fun a e -> a + reduce_term_count e) 0 rates in
  let reduce_after  = List.fold_left (fun a e -> a + reduce_term_count e) 0 folded_rates in
  lbl "  Reduce terms      "; num reduce_before; Fmt.pf ppf " before fold ";
  Term_style.dim_style Fmt.string ppf "\xe2\x86\x92 ";  (* → *)
  num reduce_after; Fmt.pf ppf " after";
  (if reduce_before > 0 then
     let pct = 100.0 *. float_of_int (reduce_before - reduce_after) /. float_of_int reduce_before in
     Fmt.pf ppf " (%.0f%% collapsed)" pct);
  Fmt.pf ppf "@\n";

  (* ── Top bindings by reuse ──────────────────────────────────────── *)
  let bind_dep = Expr_analysis.model_binding_deps model in
  let binding_rows =
    List.map (fun (b : Ir.binding) ->
      let refs = List.fold_left (fun a e -> a + count_bindingref b.bname e) 0 rates in
      let size = expr_node_count b.bexpr in
      let saved = if refs > 1 then (refs - 1) * size else 0 in
      (b.bname, Expr_analysis.dep_name (bind_dep b.bname), size, refs, saved))
      model.bindings
  in
  (* Sort by node-visits saved (descending), then by refs. *)
  let binding_rows =
    List.sort (fun (_, _, _, r1, s1) (_, _, _, r2, s2) ->
      if s2 <> s1 then compare s2 s1 else compare r2 r1) binding_rows
  in
  Fmt.pf ppf "@\n";
  lbl "  top bindings by reuse";
  Fmt.pf ppf "@\n";
  if binding_rows = [] then (
    Fmt.pf ppf "    "; Term_style.dim_style Fmt.string ppf "none"; Fmt.pf ppf "@\n")
  else (
    let top = List.filteri (fun i _ -> i < 8) binding_rows in
    List.iter (fun (name, dep, size, refs, saved) ->
      Fmt.pf ppf "    ";
      Term_style.table Fmt.string ppf name;
      Fmt.pf ppf "  ";
      Term_style.dim_style Fmt.string ppf dep;
      Fmt.pf ppf "  size="; num size;
      Fmt.pf ppf "  refs="; num refs;
      Fmt.pf ppf "  ~saved="; num saved;
      Fmt.pf ppf "@\n") top);

  (* ── Rewrite-eligible idioms ────────────────────────────────────── *)
  (* Idiom search spans rate bodies AND binding bodies (a hazard idiom or a
     shared subexpr may have been hoisted). *)
  let all_exprs = rates @ List.map (fun (b : Ir.binding) -> b.bexpr) model.bindings in
  let hazard = List.fold_left (fun a e -> a + count_hazard_idioms e) 0 all_exprs in
  let dups = count_duplicated_subexprs all_exprs in
  Fmt.pf ppf "@\n";
  lbl "  rewrite-eligible idioms";
  Fmt.pf ppf "@\n";
  Fmt.pf ppf "    1 - exp(x) hazard forms    "; num hazard; Fmt.pf ppf "@\n";
  Fmt.pf ppf "    duplicated subexprs (\xe2\x89\xa53)   "; num dups; Fmt.pf ppf "@\n"

(* ── --compartments ──────────────────────────────────────────────────────── *)

let run_compartments ppf (model : Ir.model) ctx =
  let split = make_split ctx in
  List.iter (fun cd ->
    let base = cd.cname in
    let kind_str = match cd.ckind with
      | Integer -> "integer" | Real -> "real"
    in
    let dims = List.filter_map (fun sd ->
      let applies = match sd.sonly with
        | None -> true
        | Some only -> List.mem base only
      in
      if applies then Some sd.sdim else None
    ) ctx.Expander.stratifies in
    let expanded = List.filter (fun (c : Ir.compartment) ->
      match split c.name with
      | Some (b, _) -> b = base
      | None -> c.name = base
    ) model.compartments in
    Term_style.compartment (Term_style.bold Fmt.string) ppf base;
    Fmt.pf ppf "   ";
    Term_style.dim_style Fmt.string ppf kind_str;
    Fmt.pf ppf "   ";
    if dims = [] then
      Term_style.dim_style Fmt.string ppf "[]"
    else (
      Term_style.dim_style (fun ppf () ->
        Fmt.pf ppf "[";
        List.iteri (fun i d ->
          if i > 0 then Fmt.pf ppf ", ";
          Term_style.dimension Fmt.string ppf d
        ) dims;
        Fmt.pf ppf "]"
      ) ppf ()
    );
    Fmt.pf ppf "   ";
    Term_style.dim_style Fmt.string ppf "\xe2\x86\x92 ";  (* → *)
    Term_style.dim_style (fun ppf () ->
      List.iteri (fun i (c : Ir.compartment) ->
        if i > 0 then Fmt.pf ppf ", ";
        Pp_expr.pp_pop ~mode:Pp_expr.Dsl ~split ppf c.name
      ) expanded
    ) ppf ();
    (match cd.cdoc with Some d -> render_doc ppf d | None -> ());
    Fmt.pf ppf "@\n"
  ) ctx.comp_decls;
  List.iter (fun (dc : Ast.derived_compartment_decl) ->
    Term_style.compartment (Term_style.bold Fmt.string) ppf dc.dcname;
    Fmt.pf ppf "   ";
    Term_style.dim_style Fmt.string ppf "derived";
    Fmt.pf ppf "   ";
    (match List.find_opt (fun (d : Ir.derived_compartment) -> d.dc_name = dc.dcname)
             model.derived_compartments with
     | Some ir_dc ->
       let display_expr =
         match ir_dc.dc_expr with
         | Ir.BindingRef bname ->
           (match List.find_opt (fun (b : Ir.binding) -> b.bname = bname) model.bindings with
            | Some b -> b.bexpr
            | None -> ir_dc.dc_expr)
         | e -> e
       in
       Fmt.pf ppf "= ";
       Pp_expr.pp ~mode:Pp_expr.Dsl ~split ~ascii:false ppf display_expr
     | None -> ());
    (match dc.dcdoc with Some d -> render_doc ppf d | None -> ());
    Fmt.pf ppf "@\n"
  ) ctx.Expander.derived_decls;
  Fmt.pf ppf "@\n";
  let n_exp = List.length model.compartments in
  let n_base = List.length ctx.comp_decls in
  let n_derived = List.length model.derived_compartments in
  Term_style.bold Fmt.string ppf (fmt_number n_exp);
  if n_derived > 0 then begin
    Fmt.pf ppf " simulated compartments (%d base" n_base;
    List.iter (fun sd ->
      let n = List.length
        (Option.value ~default:[] (Expander.dim_values ctx sd.sdim)) in
      Fmt.pf ppf " \xc3\x97 %d " n;
      Term_style.dimension Fmt.string ppf sd.sdim
    ) ctx.Expander.stratifies;
    Fmt.pf ppf "), ";
    Term_style.bold Fmt.string ppf (fmt_number n_derived);
    Fmt.pf ppf " derived@\n"
  end else begin
    Fmt.pf ppf " expanded compartments (%d base" n_base;
    List.iter (fun sd ->
      let n = List.length
        (Option.value ~default:[] (Expander.dim_values ctx sd.sdim)) in
      Fmt.pf ppf " \xc3\x97 %d " n;
      Term_style.dimension Fmt.string ppf sd.sdim
    ) ctx.Expander.stratifies;
    Fmt.pf ppf ")@\n"
  end

(* ── --parameters ────────────────────────────────────────────────────────── *)

(** The [--parameters] report: every parameter, grouped by kind, with its
    bounds if declared and any prior or hierarchical structure. *)
let run_parameters ppf (model : Ir.model) (ctx : Expander.context) =
  let kind_of (p : Ir.parameter) =
    match decl_of_param ctx p with
    | Some (Ast.PScalar pd)  -> pkind_str pd.pkind
    | Some (Ast.PIndexed pd) -> pkind_str pd.pkind
    | None -> "?"
  in
  (* A parameter's `#'` doc, from its source declaration ([decl_of_param]).
     An indexed parameter's leaves all share the one declaration's doc. *)
  let doc_of (p : Ir.parameter) =
    match decl_of_param ctx p with
    | Some (Ast.PScalar pd)  -> pd.pdoc
    | Some (Ast.PIndexed pd) -> pd.pdoc
    | None -> None
  in
  List.iter (fun kind ->
    let ps = List.filter (fun p -> kind_of p = kind) model.parameters in
    if ps <> [] then begin
      Term_style.dim_style Fmt.string ppf kind;
      Fmt.pf ppf "@\n";
      List.iter (fun (p : Ir.parameter) ->
        Fmt.pf ppf "  ";
        Term_style.param Fmt.string ppf p.name;
        (match Ir.param_bounds p with
         | Some (lo, hi) -> Fmt.pf ppf "   in [%g, %g]" lo hi
         | None -> ());
        (match Ir.param_concrete_value p with
         | Some v when Ir.param_bounds p = None ->
           Term_style.dim_style Fmt.string ppf "  = ";
           Fmt.pf ppf "%g" v
         | _ -> ());
        (match Ir.param_prior_dist p with
         | Some _ ->
           Term_style.dim_style Fmt.string ppf "  ~ prior"
         | None -> ());
        (match Ir.param_hierarchical p with
         | Some h ->
           Term_style.dim_style Fmt.string ppf (Printf.sprintf "  ~ %s | " (Ir.hierarchical_kind_name h.hkind));
           (* The arguments that are parameters; other argument
              expressions are not shown. *)
           let parents = List.filter_map (fun (_, e) ->
             match e with Ir.Param n -> Some n | _ -> None) h.hargs in
           Fmt.pf ppf "%s" (String.concat ", " parents);
           if h.hpool_over <> "" then
             Fmt.pf ppf " [pool=%s]" h.hpool_over
         | None -> ());
        (match doc_of p with Some d -> render_doc ppf d | None -> ());
        Fmt.pf ppf "@\n"
      ) ps;
      Fmt.pf ppf "@\n"
    end
  ) kind_order;
  (* Parameters whose kind is not in [kind_order] ([instant], [duration])
     or that have no source declaration. *)
  let leftover = List.filter (fun p ->
    not (List.mem (kind_of p) kind_order)
  ) model.parameters in
  if leftover <> [] then begin
    Term_style.dim_style Fmt.string ppf "other";
    Fmt.pf ppf "@\n";
    List.iter (fun (p : Ir.parameter) ->
      Fmt.pf ppf "  ";
      Term_style.param Fmt.string ppf p.name;
      Fmt.pf ppf "@\n"
    ) leftover
  end;
  let n = List.length model.parameters in
  Term_style.bold Fmt.string ppf (fmt_number n);
  Fmt.pf ppf " declared parameters@\n"

(* ── --parameters --format json ──────────────────────────────────────────── *)

(* Kind support and transform rules mirror the Rust runtime
   (`runner::kind_support`, `runner::derive_transform_with_bounds`, and
   `sim::inference::types::Transform::for_domain`) exhaustively over
   [Ir.param_kind]. *)
let kind_domain (k : Ir.param_kind) : float * float =
  match k with
  | Ir.Probability -> (0.0, 1.0)
  | Ir.Rate | Ir.Positive | Ir.Count | Ir.Duration -> (0.0, Float.infinity)
  | Ir.Real | Ir.Instant -> (Float.neg_infinity, Float.infinity)

let is_positive_kind (k : Ir.param_kind) : bool =
  match k with
  | Ir.Rate | Ir.Positive | Ir.Count | Ir.Duration -> true
  | Ir.Probability | Ir.Real | Ir.Instant -> false

let scale_and_transform (k : Ir.param_kind) (lo, hi) : string * string =
  match (Float.is_finite lo, Float.is_finite hi) with
  | (false, false) -> ("identity", "identity")
  | (true,  false) -> ("log", "lower_bounded")
  | (false, true)  -> ("log", "upper_bounded")
  | (true,  true)  ->
    if is_positive_kind k && lo > 0.0 then ("log_logit", "log_interval")
    else ("logit", "interval")

(** Machine-readable parameter listing: one JSON object per expanded parameter
    in declaration order with [name], [kind], [declared_bounds], [domain],
    [search_scale], [transform], [symbol], and [description]. *)
let parameters_to_json (model : Ir.model) (ctx : Expander.context) : Yojson.Safe.t =
  let json_bound x : Yojson.Safe.t =
    if Float.is_finite x then `Float x else `Null
  in
  let doc_of (p : Ir.parameter) =
    match decl_of_param ctx p with
    | Some (Ast.PScalar pd)  -> pd.pdoc
    | Some (Ast.PIndexed pd) -> pd.pdoc
    | None -> None
  in
  `List (List.map (fun (p : Ir.parameter) ->
    let kind = Option.value ~default:Ir.Real p.param_kind in
    let declared = Ir.param_bounds p in
    let domain = match declared with
      | Some b -> b
      | None   -> kind_domain kind
    in
    let (search_scale, transform) = scale_and_transform kind domain in
    let doc = doc_of p in
    let symbol = match doc with Some { d_symbol = Some s; _ } -> `String s | _ -> `Null in
    let desc   = match doc with Some { d_text   = Some t; _ } -> `String t | _ -> `Null in
    let declared_json = match declared with
      | None -> `Null
      | Some (lo, hi) -> `List [ json_bound lo; json_bound hi ]
    in
    let (dlo, dhi) = domain in
    `Assoc [
      ("name",            `String p.name);
      ("kind",            `String (Ir.param_kind_name kind));
      ("declared_bounds", declared_json);
      ("domain",          `List [ json_bound dlo; json_bound dhi ]);
      ("search_scale",    `String search_scale);
      ("transform",       `String transform);
      ("symbol",          symbol);
      ("description",     desc);
    ]
  ) model.parameters)

let run_parameters_json ppf (model : Ir.model) (ctx : Expander.context) =
  Fmt.pf ppf "%s@\n" (Yojson.Safe.pretty_to_string (parameters_to_json model ctx))

(* ── --transitions [PATTERN] ────────────────────────────────────────────── *)

let run_transitions ppf (model : Ir.model) ctx (pattern : string option) ~ascii =
  let split = make_split ctx in
  let arrow = if ascii then "->" else "\xe2\x86\x92" in  (* → *)
  let bar   = "\xe2\x94\x82" in                          (* │ *)
  (* For each base/original transition, group the expanded ones *)
  List.iter (fun (orig_tr : transition_decl) ->
    let base = orig_tr.trname in
    let all_expanded = transitions_for_base model.transitions base in
    let matching = match pattern with
      | None -> all_expanded
      | Some pat -> List.filter (fun (t : Ir.transition) -> glob_match pat t.name) all_expanded
    in
    if matching = [] && pattern <> None then ()  (* skip if pattern filters out all *)
    else begin
      (* Group header: infection[a in age] → 2 transitions *)
      Term_style.bold (Term_style.transition Fmt.string) ppf base;
      if orig_tr.trindices <> [] then (
        Term_style.dim_style (fun ppf () ->
          pp_indices ppf orig_tr.trindices
        ) ppf ()
      );
      (match orig_tr.trguard with
       | None -> ()
       | Some g ->
         Term_style.dim_style Fmt.string ppf " where ";
         pp_guard ~ascii ppf g);
      Fmt.pf ppf " %s " arrow;
      Term_style.bold Fmt.string ppf (fmt_number (List.length all_expanded));
      Fmt.pf ppf " transition%s"
        (if List.length all_expanded = 1 then "" else "s");
      (match pattern with
       | Some _ when List.length matching <> List.length all_expanded ->
         Fmt.pf ppf " (%d matching)" (List.length matching)
       | _ -> ());
      (match orig_tr.trdoc with Some d -> render_doc ppf d | None -> ());
      Fmt.pf ppf "@\n";
      (* Render with truncation *)
      let render_tr (t : Ir.transition) =
        (* The first source (-1) and first destination (+1) compartment in
           the stoichiometry; any further destinations are not shown. *)
        let src_name = Option.map fst
          (List.find_opt (fun (_, d) -> d = -1) t.stoichiometry) in
        let dst_name = Option.map fst
          (List.find_opt (fun (_, d) -> d = 1) t.stoichiometry) in
        Fmt.pf ppf "  ";
        Term_style.dim_style Fmt.string ppf bar;
        Fmt.pf ppf " ";
        Term_style.transition Fmt.string ppf t.name;
        Fmt.pf ppf " : ";
        (match src_name with
         | None -> ()
         | Some s ->
           Pp_expr.pp_pop ~mode:Pp_expr.Dsl ~split ppf s;
           Fmt.pf ppf " ";
           Term_style.dim_style Fmt.string ppf arrow;
           Fmt.pf ppf " ");
        (match dst_name with
         | None ->
           let declared_derived_dsts =
             let refs = match orig_tr.trdst with
               | Ast.DstSum rs -> rs
               | Ast.DstBranch bs -> List.map fst bs
             in
             List.filter_map (fun (c, _) ->
               if Hashtbl.mem ctx.Expander.derived_tbl c then Some c else None) refs
           in
           (match declared_derived_dsts with
            | [ d ] ->
              Term_style.compartment Fmt.string ppf d;
              Term_style.dim_style Fmt.string ppf " (derived)"
            | ds when ds <> [] ->
              Term_style.compartment Fmt.string ppf (String.concat " + " ds);
              Term_style.dim_style Fmt.string ppf " (derived)"
            | _ -> ())
         | Some d ->
           Pp_expr.pp_pop ~mode:Pp_expr.Dsl ~split ppf d);
        (* Rate: on the same line when it prints in at most 50 characters,
           otherwise on the next line. *)
        let rate_str = Format.asprintf "%a" (pp_rate ~ascii ~split) t.rate in
        if String.length rate_str <= 50 then (
          Fmt.pf ppf "   @@ %a@\n" (pp_rate ~ascii ~split) t.rate
        ) else (
          Fmt.pf ppf "@\n  ";
          Term_style.dim_style Fmt.string ppf bar;
          Fmt.pf ppf "   @@ %a@\n" (pp_rate ~ascii ~split) t.rate
        )
      in
      let n_matching = List.length matching in
      if n_matching <= 6 then
        List.iter render_tr matching
      else begin
        let first3 = List.filteri (fun i _ -> i < 3) matching in
        let last1  = List.nth matching (n_matching - 1) in
        List.iter render_tr first3;
        Fmt.pf ppf "  ";
        Term_style.dim_style Fmt.string ppf bar;
        Fmt.pf ppf " ... (%s more)@\n" (fmt_number (n_matching - 4));
        render_tr last1
      end;
      Fmt.pf ppf "@\n"
    end
  ) ctx.Expander.orig_transitions

(** Find let bindings referenced in an AST rate expression. *)
let collect_let_refs_ast ctx ast_rate =
  let found = ref [] in
  let add lb = if not (List.mem lb !found) then found := lb :: !found in
  let rec walk = function
    | EIdent (name, _) ->
      (match List.find_opt (fun lb -> lb.lname = name) ctx.Expander.let_bindings with
       | Some lb -> add lb | None -> ())
    | EIndex (name, _, _) ->
      (match List.find_opt (fun lb -> lb.lname = name) ctx.Expander.let_bindings with
       | Some lb -> add lb | None -> ())
    | EBinOp (_, l, r) -> walk l; walk r
    | EUnOp (_, e) -> walk e
    | (ESum (_, _, _, body, _) | ESumStages (_, _, body, _)) -> walk body
    | ECond (p, t, el) -> walk p; walk t; walk el
    | EFuncCall (_, args) -> List.iter (fun (_, e) -> walk e) args
    | EList es -> List.iter walk es
    | ERange (a, b) -> walk a; walk b
    | EConst _ | EUnit _ | EObsAccess _ | ERunMember _ -> ()
  in
  walk ast_rate;
  List.rev !found

(* ── --transition NAME --rate ────────────────────────────────────────────── *)

let run_transition_rate ppf (model : Ir.model) ctx name =
  let split = make_split ctx in
  let ascii = false in
  let arrow = "\xe2\x86\x92" in
  match List.find_opt (fun (t : Ir.transition) -> t.name = name) model.transitions with
  | None ->
    (* Exit 1, so a script that asks for a name that does not exist
       sees the failure. *)
    Fmt.epr "error: no transition named '%s'@\n" name;
    exit 1
  | Some t ->
    (* Title *)
    Term_style.bold (Term_style.transition Fmt.string) ppf name;
    Fmt.pf ppf "@\n";
    (* Stoichiometry *)
    Fmt.pf ppf "  ";
    Term_style.dim_style Fmt.string ppf "stoichiometry:  ";
    List.iteri (fun i (comp, delta) ->
      if i > 0 then (
        Fmt.pf ppf "  ";
        Term_style.dim_style Fmt.string ppf arrow;
        Fmt.pf ppf "  "
      );
      Pp_expr.pp_pop ~mode:Pp_expr.Dsl ~split ppf comp;
      let sign = if delta > 0 then "+" else "\xe2\x88\x92" in  (* − *)
      Fmt.pf ppf " (%s%d)" sign (abs delta)
    ) t.stoichiometry;
    Fmt.pf ppf "@\n@\n";
    (* Rate *)
    Fmt.pf ppf "  ";
    Term_style.dim_style Fmt.string ppf "rate (total propensity):";
    Fmt.pf ppf "@\n";
    Fmt.pf ppf "    %a@\n@\n" (pp_rate ~ascii ~split) t.rate;
    (* Where: find let bindings referenced in the original AST rate *)
    let ast_rate = match List.find_opt (fun (orig : transition_decl) ->
      Expander.is_expansion_of ~base:orig.trname t.name
    ) ctx.Expander.orig_transitions with
    | Some orig ->
      (* For a `via law(...)` transition there is no single rate expr; reuse the
         func-call walk by reconstructing the law as an EFuncCall over its args
         so any let-bindings referenced in `stages`/`mean`/`rate` still surface. *)
      (match orig.trdyn with
       | Rate e             -> e
       | Via (name, args)   -> EFuncCall (name, args))
    | None -> EConst 0.0
    in
    let refs = collect_let_refs_ast ctx ast_rate in
    if refs <> [] then (
      Fmt.pf ppf "  ";
      Term_style.dim_style Fmt.string ppf "where:";
      Fmt.pf ppf "@\n";
      List.iter (fun (lb : let_binding) ->
        (* Expand the let binding at each index value *)
        let combos = Expander.cartesian_product lb.lindices ctx in
        List.iter (fun env ->
          let idx_vals = List.filter_map (fun ib ->
            match ib with
            | IBind (v, _) -> List.assoc_opt v env
            | IConsec (v, _, _) -> List.assoc_opt v env
            | IComp v | IStages (v, _) -> List.assoc_opt v env
          ) lb.lindices in
          let bound_name =
            if idx_vals = [] then lb.lname
            else lb.lname ^ "[" ^ String.concat ", " idx_vals ^ "]"
          in
          Fmt.pf ppf "    ";
          Term_style.table Fmt.string ppf bound_name;
          Fmt.pf ppf " = ";
          let expanded_body = Expander.normalize_expr
            (Expander.resolve_expr ctx env lb.lbody) in
          Fmt.pf ppf "%a@\n" (pp_rate ~ascii ~split) expanded_body
        ) combos
      ) refs
    );
    (* Origin *)
    (match t.metadata with
     | None -> ()
     | Some m ->
       Fmt.pf ppf "@\n  ";
       Term_style.dim_style Fmt.string ppf "origin:     ";
       (match m.origin_kind with Some s -> Fmt.pf ppf "%s" s | None -> ());
       Fmt.pf ppf "@\n")

(* ── --transition PATTERN --count ───────────────────────────────────────── *)

let run_transition_count ppf (model : Ir.model) ctx (pattern : string option) ~ascii =
  List.iter (fun (orig_tr : transition_decl) ->
    let base = orig_tr.trname in
    let all_expanded = transitions_for_base model.transitions base in
    let matching_n = match pattern with
      | None -> List.length all_expanded
      | Some pat ->
        List.length (List.filter (fun (t : Ir.transition) -> glob_match pat t.name) all_expanded)
    in
    (* A pattern selects the declarations it matches, as in [--transitions]. *)
    if pattern <> None && matching_n = 0 then () else begin
    (* Header *)
    Term_style.bold (Term_style.transition Fmt.string) ppf base;
    if orig_tr.trindices <> [] then pp_indices ppf orig_tr.trindices;
    (match orig_tr.trguard with
     | None -> ()
     | Some g ->
       Fmt.pf ppf "@\n  where ";
       pp_guard ~ascii ppf g);
    Fmt.pf ppf "@\n@\n";
    (* Dimension breakdown *)
    List.iter (fun ib ->
      let (var, dim, count) = match ib with
        | IBind (v, d) ->
          let vals = Option.value ~default:[] (Expander.dim_values ctx d) in
          (v, d, List.length vals)
        | IConsec (v, _, d) ->
          let vals = Option.value ~default:[] (Expander.dim_values ctx d) in
          (v, d, max 0 (List.length vals - 1))
        | IComp v ->
          let comps = List.filter (fun cd -> cd.ckind = Integer) ctx.Expander.comp_decls in
          (v, "compartments", List.length comps)
        | IStages (v, c) -> (v, Printf.sprintf "stages(%s)" c, 1)
      in
      ignore var;
      Fmt.pf ppf "  ";
      Term_style.dimension Fmt.string ppf dim;
      Fmt.pf ppf "           %d values@\n" count
    ) orig_tr.trindices;
    (* Combinatorial counts. Combinations a `where` guard removes are
       reported as filtered, not as self-loops: a guard can test any
       equality (age == under5, src != dst), and only src == dst is a
       self-loop. *)
    let combos = Expander.cartesian_product orig_tr.trindices ctx in
    let all_n = List.length combos in
    let kept_n = List.length all_expanded in
    Fmt.pf ppf "  all combos     ";
    Term_style.bold Fmt.string ppf (fmt_number all_n);
    Fmt.pf ppf "@\n";
    let filtered_n = all_n - kept_n in
    Fmt.pf ppf "  after where    ";
    Term_style.bold Fmt.string ppf (fmt_number kept_n);
    if filtered_n > 0 then (
      Fmt.pf ppf "  (";
      Term_style.dim_style Fmt.string ppf
        (Printf.sprintf "\xe2\x88\x92%d filtered by where" filtered_n);
      Fmt.pf ppf ")"
    );
    Fmt.pf ppf "@\n";
    (match pattern with
     | Some pat ->
       Fmt.pf ppf "@\nMatching %S: %s transitions@\n"
         pat (fmt_number matching_n)
     | None -> ());
    Fmt.pf ppf "@\n"
    end
  ) ctx.Expander.orig_transitions

(* ── --let NAME ──────────────────────────────────────────────────────────── *)

let run_let ppf ctx name =
  let split = make_split ctx in
  let ascii = false in
  let bar = "\xe2\x94\x82" in
  match List.find_opt (fun lb -> lb.lname = name) ctx.Expander.let_bindings with
  | None ->
    Fmt.epr "error: no let binding named '%s'@\n" name
  | Some lb ->
    (* Header *)
    Term_style.bold (Term_style.table Fmt.string) ppf lb.lname;
    if lb.lindices <> [] then pp_indices ppf lb.lindices;
    Fmt.pf ppf "   ";
    Term_style.dim_style Fmt.string ppf "type: ";
    let dim_names = List.filter_map (function
      | IBind (_, d) -> Some d
      | IConsec (_, _, d) -> Some d
      | IComp _ -> Some "compartments"
      | IStages (_, c) -> Some (Printf.sprintf "stages(%s)" c)
    ) lb.lindices in
    if dim_names = [] then
      Term_style.dim_style Fmt.string ppf "scalar"
    else (
      List.iteri (fun i d ->
        if i > 0 then Term_style.dim_style Fmt.string ppf " \xc3\x97 ";
        Term_style.dimension Fmt.string ppf d
      ) dim_names;
      Term_style.dim_style Fmt.string ppf " \xe2\x86\x92 scalar"
    );
    (* The `#'` prose, rendered like the compartment / parameter /
       transition listings. This is where a derived quantity says what it
       means — the expression can show `S + E + I` but not whether that is
       the total population or the force-of-infection denominator. *)
    (match lb.ldoc with Some d -> render_doc ppf d | None -> ());
    Fmt.pf ppf "@\n@\n";
    (* Expansions *)
    let combos = Expander.cartesian_product lb.lindices ctx in
    let n = List.length combos in
    let show_limit = 6 in
    let to_show =
      if n <= show_limit then combos
      else List.filteri (fun i _ -> i < 3) combos
    in
    let render_combo env =
      let idx_vals = List.filter_map (fun ib ->
        match ib with
        | IBind (v, _)      -> List.assoc_opt v env
        | IConsec (v, _, _) -> List.assoc_opt v env
        | IComp v | IStages (v, _)           -> List.assoc_opt v env
      ) lb.lindices in
      let bound_name =
        if idx_vals = [] then lb.lname
        else
          lb.lname ^ "[" ^ String.concat ", " idx_vals ^ "]"
      in
      Fmt.pf ppf "  ";
      Term_style.dim_style Fmt.string ppf bar;
      Fmt.pf ppf " ";
      Term_style.table Fmt.string ppf bound_name;
      Fmt.pf ppf " = ";
      let body = Expander.normalize_expr (Expander.resolve_expr ctx env lb.lbody) in
      Fmt.pf ppf "%a@\n" (pp_rate ~ascii ~split) body
    in
    List.iter render_combo to_show;
    if n > show_limit then (
      Fmt.pf ppf "  ";
      Term_style.dim_style Fmt.string ppf bar;
      Fmt.pf ppf " ... (%s more)@\n" (fmt_number (n - 4));
      let last = List.nth combos (n - 1) in
      render_combo last
    );
    Fmt.pf ppf "@\n";
    if n > 1 then (
      Term_style.bold Fmt.string ppf (fmt_number n);
      Fmt.pf ppf " entries@\n"
    );
    (* Referenced by. The walk enters EFuncCall / EList / ERange
       subtrees, so a let used only inside `incidence(N)` or
       `prevalence(of = N, …)` counts as a reference. *)
    let refs = List.filter_map (fun (orig_tr : transition_decl) ->
      let rec expr_refs_name e =
        match e with
        | EIdent (n, _) when n = lb.lname -> true
        | EIndex (n, _, _) when n = lb.lname -> true
        | EBinOp (_, l, r) -> expr_refs_name l || expr_refs_name r
        | EUnOp (_, e) -> expr_refs_name e
        | (ESum (_, _, _, body, _) | ESumStages (_, _, body, _)) -> expr_refs_name body
        | ECond (p, t, el) ->
          expr_refs_name p || expr_refs_name t || expr_refs_name el
        | EFuncCall (_, args) ->
          List.exists (fun (_, a) -> expr_refs_name a) args
        | EList es -> List.exists expr_refs_name es
        | ERange (a, b) -> expr_refs_name a || expr_refs_name b
        | _ -> false
      in
      if List.exists expr_refs_name (trans_dynamics_exprs orig_tr.trdyn)
      then Some orig_tr.trname else None
    ) ctx.Expander.orig_transitions in
    if refs <> [] then (
      Fmt.pf ppf "  ";
      Term_style.dim_style Fmt.string ppf "referenced by: ";
      List.iteri (fun i n ->
        if i > 0 then Fmt.pf ppf ", ";
        Term_style.transition Fmt.string ppf n
      ) refs;
      Fmt.pf ppf "@\n"
    )

(* ── --dims ─────────────────────────────────────────────────────────────── *)

let run_dims ppf (model : Ir.model) ctx =
  (* The same inputs the compiler gives the checker, so `inspect --dims` and
     a compile agree on every dimension. *)
  let reparam_sites =
    if ctx.Expander.reparam_dim_sites = [] then None
    else Some ctx.Expander.reparam_dim_sites
  in
  let dc_result =
    Dimcheck.check_model ~prior_args:(Expander.prior_sources ctx)
      ~constant_dims:(Expander.constant_dims ctx)
      ~table_dims:(Expander.table_unit_dims ctx)
      ~typed_lets:(Expander.typed_let_uses ctx)
      ?reparam_sites
      ~transition_sources:(Expander.lowered_sources ctx) model in
  (* Build a lookup: param name → (kind, has_explicit_dim) from AST *)
  let param_info = List.filter_map (fun (p : Ir.parameter) ->
    let ast_decl = decl_of_param ctx p in
    let kind_str = match ast_decl with
      | Some (Ast.PScalar pd)  -> pkind_str pd.pkind
      | Some (Ast.PIndexed pd) -> pkind_str pd.pkind
      | None -> "?"
    in
    (* A dimension is "declared" if the param_kind gives it a known dimension
       (rate, probability, count, instant, duration) or there's an explicit
       [dim] annotation. "positive" and "real" don't declare a dimension; it
       is inferred. *)
    let declared = match ast_decl with
      | Some (Ast.PScalar pd) ->
        pd.pdim <> None || Ast.(match pd.pkind with
          | PRate | PProbability | PCount | PInstant | PDuration -> true
          | PPositive | PReal -> false)
      | Some (Ast.PIndexed pd) ->
        pd.pdim <> None || Ast.(match pd.pkind with
          | PRate | PProbability | PCount | PInstant | PDuration -> true
          | PPositive | PReal -> false)
      | None -> false
    in
    Some (p.name, kind_str, declared)
  ) model.parameters in
  (* Header *)
  Term_style.bold Fmt.string ppf "parameters (inferred dimensions):";
  Fmt.pf ppf "@\n";
  (* Find the maximum param name length for alignment *)
  let max_name = List.fold_left (fun acc (p : Ir.parameter) ->
    max acc (String.length p.name)
  ) 0 model.parameters in
  let max_kind = List.fold_left (fun acc (_, kind, _) ->
    max acc (String.length kind)
  ) 0 param_info in
  (* Display each parameter *)
  List.iter (fun (p : Ir.parameter) ->
    let name_pad = String.make (max max_name (String.length p.name) - String.length p.name) ' ' in
    let (_, kind_str, declared) = match List.find_opt (fun (n, _, _) -> n = p.name) param_info with
      | Some x -> x | None -> (p.name, "?", false) in
    let kind_pad = String.make (max max_kind (String.length kind_str) - String.length kind_str) ' ' in
    Fmt.pf ppf "  ";
    Term_style.param Fmt.string ppf p.name;
    Fmt.pf ppf "%s" name_pad;
    Term_style.dim_style Fmt.string ppf " : ";
    Fmt.pf ppf "%s%s" kind_str kind_pad;
    (* Look up resolved dimension *)
    (match List.assoc_opt p.name dc_result.param_dims with
     | Some dv ->
       Term_style.dim_style Fmt.string ppf (Printf.sprintf " \xe2\x86\x92 %s" (Dimcheck.formal_dim dv));
       Fmt.pf ppf " (%s)" (Dimcheck.display_dim dv);
       if not declared then
         Term_style.dim_style Fmt.string ppf "  [inferred from context]"
     | None ->
       Term_style.dim_style Fmt.string ppf " \xe2\x86\x92 ?";
       Fmt.pf ppf " (undetermined)");
    Fmt.pf ppf "@\n"
  ) model.parameters

(* ── Tables ──────────────────────────────────────────────────────────────── *)

(** Recover source annotation from the AST table declaration. *)
let table_source_label (td : table_decl) =
  let find_path args =
    List.find_map (fun (kw, e) ->
      if kw = "" then match e with EIdent (s, _) -> Some s | _ -> None
      else None
    ) args
  in
  match td.tvalue with
  | EFuncCall ("read", args)     ->
    (match find_path args with Some p -> `FromFile p | None -> `Inline)
  | EFuncCall ("external", args) ->
    (match find_path args with Some n -> `External n | None -> `External "?")
  | _ -> `Inline

(** Format a compiled table value (always Const f after expansion). *)
let pp_val ppf = function
  | Ir.Const f ->
    let s = Printf.sprintf "%g" f in
    Fmt.string ppf s
  | other ->
    Pp_expr.pp ~mode:Pp_expr.Dsl ~split:Pp_expr.no_split ~ascii:true ppf other

(** The comma-separated level names of the cell at position [flat_i] of a
    table flattened in row-major order (last dimension fastest). *)
let multi_index_label level_lists flat_i =
  let n = List.length level_lists in
  let sizes = List.map List.length level_lists in
  let indices = Array.make n 0 in
  let rem = ref flat_i in
  let strides = Array.make n 1 in
  for k = n - 2 downto 0 do
    strides.(k) <- strides.(k + 1) * List.nth sizes (k + 1)
  done;
  for k = 0 to n - 1 do
    indices.(k) <- !rem / strides.(k);
    rem := !rem mod strides.(k)
  done;
  List.mapi (fun k levels -> List.nth levels indices.(k)) level_lists
  |> String.concat ","

let run_tables ppf (model : Ir.model) ctx (pattern : string option) =
  let faint s  = Term_style.dim_style Fmt.string ppf s in
  let bar ()   = faint "\xe2\x94\x82" in  (* │ *)
  let tables = match pattern with
    | None     -> model.tables
    | Some pat -> List.filter (fun (t : Ir.table) -> glob_match pat t.name) model.tables
  in
  if tables = [] then (
    (match pattern with
     | None     -> Fmt.pf ppf "  (no tables defined)@\n"
     | Some p   -> Fmt.pf ppf "  no tables matching '%s'@\n" p);
    ()
  ) else
  List.iter (fun (t : Ir.table) ->
    let decl_opt = List.find_opt (fun (td : table_decl) -> td.tname = t.name)
                     ctx.Expander.table_decls in
    let tdim_names = List.map (fun (a : Ir.table_axis) -> a.axis_dim) t.axes in
    let dim_levels = List.map (fun d ->
      Option.value ~default:[] (Expander.dim_values ctx d)) tdim_names in
    (* ── Header ── *)
    Term_style.bold (Term_style.table Fmt.string) ppf t.name;
    (if t.axes <> [] then (
      Fmt.pf ppf "[";
      List.iteri (fun i (a : Ir.table_axis) ->
        if i > 0 then faint ", ";
        if a.axis_label <> a.axis_dim then (
          faint (a.axis_label ^ ": ")
        );
        Term_style.dimension Fmt.string ppf a.axis_dim
      ) t.axes;
      Fmt.pf ppf "]"
    ));
    let kind_suffix = match t.values with
      | Ir.Lists _ | Ir.External { ext_cell = Ir.CellMany; _ } -> "[]"
      | Ir.Scalars _ | Ir.External { ext_cell = Ir.CellOne; _ } -> ""
    in
    faint (Printf.sprintf " : %s%s" (Ir.param_kind_name t.kind) kind_suffix);
    (match decl_opt with
     | None    -> ()
     | Some td ->
       match table_source_label td with
       | `Inline     -> faint "  inline"
       | `FromFile p -> faint (Printf.sprintf "  loaded: %s" p)
       | `External _ -> Term_style.warning_style Fmt.string ppf "  runtime: external()");
    Fmt.pf ppf "@\n";
    (* ── Values ── *)
    (match t.values with
     | Ir.External e ->
       Fmt.pf ppf "  (values for '%s' supplied when the model is run: --table %s=FILE, \
                   or [data.tables] in a fit config)@\n" e.ext_name e.ext_name
     | Ir.Lists { offsets; values = vals } ->
       let offs = Array.of_list offsets in
       let vals_arr = Array.of_list vals in
       let pp_cell_list lo hi =
         Fmt.pf ppf "[";
         for k = lo to hi - 1 do
           if k > lo then Fmt.pf ppf ", ";
           pp_val ppf vals_arr.(k)
         done;
         Fmt.pf ppf "]"
       in
       let n_cells = max 0 (Array.length offs - 1) in
       if dim_levels = [] then (
         if n_cells = 1 then (
           Fmt.pf ppf "  "; pp_cell_list offs.(0) offs.(1); Fmt.pf ppf "@\n"
         )
       ) else (
         for ci = 0 to n_cells - 1 do
           let lbl = multi_index_label dim_levels ci in
           Fmt.pf ppf "  "; bar (); Fmt.pf ppf " [%s]  " lbl;
           pp_cell_list offs.(ci) offs.(ci + 1);
           Fmt.pf ppf "@\n"
         done
       )
     | Ir.Scalars vals ->
       match dim_levels with
       | [] ->
         (match vals with
          | [v] -> Fmt.pf ppf "  "; pp_val ppf v; Fmt.pf ppf "@\n"
          | _   ->
            List.iteri (fun i v ->
              Fmt.pf ppf "  "; bar (); Fmt.pf ppf " [%d]  " i; pp_val ppf v; Fmt.pf ppf "@\n"
            ) vals)
       | [levels] ->
         let w = List.fold_left (fun a s -> max a (String.length s)) 0 levels in
         List.iter2 (fun lv v ->
           let pad = String.make (w - String.length lv) ' ' in
           Fmt.pf ppf "  "; bar (); Fmt.pf ppf " ";
           Term_style.dim_style Fmt.string ppf lv; Fmt.pf ppf "%s  " pad;
           pp_val ppf v; Fmt.pf ppf "@\n"
         ) levels vals
       | [row_lvs; col_lvs] ->
         let nc = List.length col_lvs in
         let nr = List.length row_lvs in
         let val_strs = Array.init (nr * nc) (fun i ->
           Format.asprintf "%a" pp_val (List.nth vals i)) in
         let rw = List.fold_left (fun a s -> max a (String.length s)) 0 row_lvs in
         let cw = List.fold_left (fun a s -> max a (String.length s)) 0 col_lvs in
         let cw = Array.fold_left (fun a s -> max a (String.length s)) cw val_strs in
         (* column header row *)
         Fmt.pf ppf "  "; bar (); Fmt.pf ppf "  %s" (String.make rw ' ');
         List.iter (fun c ->
           let pad = String.make (cw - String.length c) ' ' in
           Fmt.pf ppf "  %s" pad;
           Term_style.dim_style Fmt.string ppf c
         ) col_lvs;
         Fmt.pf ppf "@\n";
         List.iteri (fun ri row ->
           let rpad = String.make (rw - String.length row) ' ' in
           Fmt.pf ppf "  "; bar (); Fmt.pf ppf "  ";
           Term_style.dim_style Fmt.string ppf row; Fmt.pf ppf "%s" rpad;
           List.iteri (fun ci _ ->
             let vs = val_strs.(ri * nc + ci) in
             let pad = String.make (cw - String.length vs) ' ' in
             Fmt.pf ppf "  %s%s" pad vs
           ) col_lvs;
           Fmt.pf ppf "@\n"
         ) row_lvs
       | level_lists ->
         List.iteri (fun i v ->
           let lbl = multi_index_label level_lists i in
           Fmt.pf ppf "  "; bar (); Fmt.pf ppf " [%s]  " lbl;
           pp_val ppf v; Fmt.pf ppf "@\n"
         ) vals);
    Fmt.pf ppf "@\n"
  ) tables

(* ── Forcings ────────────────────────────────────────────────────────────── *)

(* One line per forcing: its name, its kind, and — for a forcing declared
   `data = "path"` — the file its knots were read from plus the first 8 hex
   digits of that file's SHA-256.

   This is the read side of `Ir.time_function.data_source`. The knots are
   inlined at compile time and the runtime never opens the file again, so
   without a way to ask, a model's most volatile input is invisible: you
   cannot tell from a compiled model, or from a fit built on one, which file
   it compiled against or what was in it.

   The 8-digit prefix is enough to spot "this is not the file I thought";
   the IR carries the full 64, and `shasum -a 256 <path>` reproduces it. The
   machine-readable dependency set across all compile-time reads (forcing
   `data =`, `read()` tables, `read()` dimensions) is the depfile
   `camdlc --emit-deps FILE.json` writes. *)
let link_note = function Ir.Link_identity -> "" | Ir.Link_log -> ", log link"

let run_forcings ppf (model : Ir.model) (pattern : string option) =
  let faint s = Term_style.dim_style Fmt.string ppf s in
  let kind_label (tf : Ir.time_function) = match tf.kind with
    | Ir.Sinusoidal _ -> "sinusoidal"
    | Ir.Piecewise p  -> Printf.sprintf "piecewise (%d steps)" (List.length p.values)
    | Ir.Interpolated { source = Ir.Knots k; _ } ->
      Printf.sprintf "interpolated (%d knots)" (List.length k.times)
    | Ir.Interpolated { source = Ir.External_series e; _ } ->
      Printf.sprintf "interpolated (external(\"%s\"), read when run)" e.name
    | Ir.Periodic p   -> Printf.sprintf "periodic (%d bins)" (List.length p.values)
    | Ir.Fourier f    -> Printf.sprintf "fourier (%d harmonics)" (List.length f.harmonics)
    | Ir.PeriodicSpline s -> Printf.sprintf "periodic_spline (n_basis %d, degree %d%s)"
                               s.n_basis s.degree (link_note s.link)
    | Ir.BSpline b ->
      let n_intervals, form = match b.knots with
        | Ir.Knots_uniform { n_intervals; _ } -> n_intervals, "uniform"
        | Ir.Knots_explicit bps -> List.length bps - 1, "explicit"
      in
      Printf.sprintf "bspline (n_basis %d, degree %d, %s knots%s)"
        (n_intervals + b.degree) b.degree form (link_note b.link)
  in
  let forcings = match pattern with
    | None     -> model.time_functions
    | Some pat -> List.filter (fun (tf : Ir.time_function) -> glob_match pat tf.name)
                    model.time_functions
  in
  if forcings = [] then
    (match pattern with
     | None   -> Fmt.pf ppf "  (no forcings defined)@\n"
     | Some p -> Fmt.pf ppf "  no forcings matching '%s'@\n" p)
  else begin
    let w = List.fold_left (fun a (tf : Ir.time_function) ->
      max a (String.length tf.name)) 0 forcings in
    List.iter (fun (tf : Ir.time_function) ->
      Fmt.pf ppf "  ";
      Term_style.bold (Term_style.table Fmt.string) ppf tf.name;
      Fmt.pf ppf "%s  " (String.make (w - String.length tf.name) ' ');
      faint (kind_label tf);
      (match tf.lag with
       | None   -> ()
       | Some _ -> faint "  lag");
      (match tf.data_source with
       | None -> ()
       | Some ds ->
         Term_style.dim_style Fmt.string ppf "  \xe2\x86\x90 ";   (* ← *)
         Fmt.pf ppf "%s" ds.path;
         (* Truncating to 8 is safe on any well-formed digest and total on a
            malformed one; the full value is in the IR either way. *)
         let n = min 8 (String.length ds.sha256) in
         faint (Printf.sprintf "  (sha256 %s)" (String.sub ds.sha256 0 n)));
      Fmt.pf ppf "@\n"
    ) forcings
  end

(* ── Main entry point ────────────────────────────────────────────────────── *)

(** The report [camdlc inspect] prints, one per run. A pattern is a name,
    or a glob in which [*] matches any text; [None] means every entry. *)
type inspect_cmd =
  | Summary                             (** No report flag, or [--summary]: counts of compartments, transitions, parameters, tables, bindings, observation streams and interventions, and the dimensions, after the model's [#'] block. *)
  | Compartments                        (** [--compartments]: each compartment with its kind, its dimensions and its expanded names. *)
  | Parameters                          (** [--parameters]: the parameters grouped by kind, with bounds and priors where declared. *)
  | Transitions of string option        (** [--transitions [PATTERN]]: each transition as written, with the expanded transitions and their rates. *)
  | TransitionRate of string            (** [--transition NAME]: one expanded transition, by its expanded name such as [infection_a], with its stoichiometry, its rate and the [let] definitions the rate uses. *)
  | TransitionCount of string option    (** [--count]: how many expanded transitions each declaration yields, before and after its [where] filter. With a pattern ([--count] with [--transitions PATTERN] or [--transition NAME]), only the declarations with a matching expanded transition, and how many match. *)
  | LetBinding of string                (** [--let NAME]: one [let] definition, its expanded entries and the transitions that use it. *)
  | Dims                                (** [--dims]: the physical dimension inferred for each parameter, such as [T^-1] for a rate; not the model's [dimensions]. *)
  | Tables of string option             (** [--tables [PATTERN]]: each table's source and values, labelled by level. *)
  | Forcings of string option           (** [--forcings [PATTERN]]: each forcing and its definition. *)
  | Noise of string option              (** [--noise [PATTERN]]: each noise process, its components, and implied correlation matrix. *)
  | Reparameterization of string option (** [--reparameterization [NAME]]: one declared reparameterization, or all when omitted. *)
  | CostReport                          (** [--cost-report]: where the work of evaluating the rates lies. *)

(** Output format for [camdlc inspect]. *)
type inspect_format = Text | Json

(** The options of one [camdlc inspect] run. *)
type inspect_opts = {
  cmd      : inspect_cmd;    (** The report to print. *)
  format   : inspect_format; (** [--format text|json]: JSON is supported for [--parameters]. *)
  ascii    : bool;           (** [--ascii]: write operators in ASCII, [*] rather than [×]. Only the [--transitions] and [--count] reports read it. *)
  no_color : bool;           (** [--no-color]: turn colour off, overriding the environment. *)
}

(* ── Noise process inspection (`--noise [PATTERN]`) ──────────────────────── *)

let format_axis (ax : Ir.noise_axis) : string =
  if ax.na_label = ax.na_dim then ax.na_dim
  else Printf.sprintf "%s: %s" ax.na_label ax.na_dim

let expr_const_opt = function
  | Ir.Const f -> Some f
  | Ir.UnitLiteral { value; _ } -> Some value
  | _ -> None

let pp_noise_expr ~ascii ppf e =
  let split = Pp_expr.make_split_map [] [] in
  Pp_expr.pp ~mode:Pp_expr.Dsl ~split ~ascii ppf e

let render_noise_expr ~ascii e =
  Fmt.str "%a" (pp_noise_expr ~ascii) e

let run_noise ppf (model : Ir.model) ctx (pat : string option) ~ascii =
  let matches name = match pat with
    | None -> true
    | Some p -> glob_match p name
  in
  let procs = List.filter (fun np -> matches (Ir.noise_process_name np)) model.noise_processes in
  if procs = [] then begin
    (match pat with
     | None -> Fmt.pf ppf "No noise processes declared.@\n"
     | Some p -> Fmt.pf ppf "No noise processes matching '%s'.@\n" p);
    ()
  end else
  List.iteri (fun idx np ->
    if idx > 0 then Fmt.pf ppf "@\n";
    match np with
    | Ir.IndependentGamma { nd_name; nd_sigma_sq; _ } ->
      let used = Expander.is_noise_driver_used ctx nd_name in
      Fmt.pf ppf "Noise process: %s@\n" nd_name;
      Fmt.pf ppf "Kind:          gamma_white_noise (independent)@\n";
      Fmt.pf ppf "Status:        %s@\n" (if used then "active" else "inactive (unused)");
      Fmt.pf ppf "Intensity:     %s@\n" (render_noise_expr ~ascii nd_sigma_sq)
    | Ir.JointGamma { jg_name; jg_output_axes; jg_outputs; jg_component_axis;
                      jg_source_table; jg_sigma_sq; jg_allocation } ->
      let n_out = List.length jg_outputs in
      let used_outputs = List.filter (Expander.is_noise_driver_used ctx) jg_outputs in
      let n_used = List.length used_outputs in
      let status =
        if n_used = 0 then "inactive (unused)"
        else if n_used = n_out then Printf.sprintf "active (%d/%d outputs used)" n_used n_out
        else Printf.sprintf "partially active (%d/%d outputs used)" n_used n_out
      in
      let short_labels =
        let prefix = jg_name ^ "_" in
        let plen = String.length prefix in
        List.map (fun o ->
          if String.length o > plen && String.sub o 0 plen = prefix then
            String.sub o plen (String.length o - plen)
          else o) jg_outputs
      in
      let short_arr = Array.of_list short_labels in
      Fmt.pf ppf "Noise process: %s@\n" jg_name;
      Fmt.pf ppf "Kind:          gamma_white_noise (joint)@\n";
      Fmt.pf ppf "Status:        %s@\n" status;
      Option.iter (fun t -> Fmt.pf ppf "Source table:  %s@\n" t) jg_source_table;
      Fmt.pf ppf "Output axes:   %s (%d outputs)@\n"
        (String.concat ", " (List.map format_axis jg_output_axes)) n_out;
      Option.iter (fun cax ->
        Fmt.pf ppf "Component axis: %s (%d components)@\n"
          (format_axis cax) (List.length cax.na_levels)
      ) jg_component_axis;
      Fmt.pf ppf "Marginal intensity: %s@\n" (render_noise_expr ~ascii jg_sigma_sq);
      if n_used > 0 && n_used < n_out then begin
        let unused_labels = List.filter_map (fun (o, lbl) ->
          if Expander.is_noise_driver_used ctx o then None else Some lbl)
          (List.combine jg_outputs short_labels) in
        Fmt.pf ppf "Unused outputs: %s@\n" (String.concat ", " unused_labels)
      end;
      (match jg_allocation with
       | Ir.AllocExternalTable tname ->
         Fmt.pf ppf "@\nAllocation: external table '%s' (values supplied at run time; \
                     run `camdl eval --noise %s --params ... --table %s=...` for \
                     evaluated correlations)@\n" tname jg_name tname
       | Ir.AllocComponents comps ->
         Fmt.pf ppf "@\nComponents:@\n";
         let name_w = List.fold_left (fun acc (c : Ir.gamma_component) -> max acc (String.length c.gc_name)) 4 comps in
         let frac_strs = List.map (fun (c : Ir.gamma_component) -> render_noise_expr ~ascii c.gc_fraction) comps in
         let frac_w = List.fold_left (fun acc s -> max acc (String.length s)) 4 frac_strs in
         List.iter2 (fun (c : Ir.gamma_component) fs ->
           let cons = match c.gc_consumers with
             | [] -> "none"
             | cs -> String.concat ", " (List.map (fun i -> short_arr.(i)) cs)
           in
           Fmt.pf ppf "  %-*s  fraction = %-*s  consumers = %s@\n"
             name_w c.gc_name frac_w fs cons
         ) comps frac_strs;
         (* Build implied correlation matrix R_{ij} = sum_{s: i,j in consumers(s)} w_s *)
         let all_const = List.for_all (fun (c : Ir.gamma_component) ->
           expr_const_opt c.gc_fraction <> None) comps in
         let cells = Array.init n_out (fun i ->
           Array.init n_out (fun j ->
             if i = j then
               if all_const then "1.0000" else "1"
             else
               let shared = List.filter (fun (c : Ir.gamma_component) ->
                 List.mem i c.gc_consumers && List.mem j c.gc_consumers) comps in
               if all_const then
                 let sum = List.fold_left (fun acc (c : Ir.gamma_component) ->
                   match expr_const_opt c.gc_fraction with Some v -> acc +. v | None -> acc) 0.0 shared in
                 Printf.sprintf "%.4f" sum
               else
                 match shared with
                 | [] -> "0"
                 | cs ->
                   String.concat " + " (List.map (fun (c : Ir.gamma_component) ->
                     render_noise_expr ~ascii c.gc_fraction) cs)
           )
         ) in
         let mode_label =
           if all_const then "numeric; defined for q > 0"
           else "symbolic; defined for q > 0"
         in
         Fmt.pf ppf "@\nImplied correlation matrix (%s):@\n" mode_label;
         let row_w = List.fold_left (fun acc s -> max acc (String.length s)) 4 short_labels in
         let col_w = Array.init n_out (fun j ->
           let w = ref (String.length short_arr.(j)) in
           for i = 0 to n_out - 1 do w := max !w (String.length cells.(i).(j)) done;
           !w) in
         Fmt.pf ppf "  %*s" row_w "";
         for j = 0 to n_out - 1 do
           Fmt.pf ppf "  %-*s" col_w.(j) short_arr.(j)
         done;
         Fmt.pf ppf "@\n";
         for i = 0 to n_out - 1 do
           Fmt.pf ppf "  %-*s" row_w short_arr.(i);
           for j = 0 to n_out - 1 do
             Fmt.pf ppf "  %-*s" col_w.(j) cells.(i).(j)
           done;
           Fmt.pf ppf "@\n"
         done)
  ) procs

(* ── Reparameterization inspection (`--reparameterization [NAME]`) ──────── *)

let rec map_expr_to_ir_named (names : string array) (e : Ir.map_expr) : Ir.expr =
  match e with
  | Ir.MConst v -> Ir.Const v
  | Ir.MVar i -> Ir.Param (if i >= 0 && i < Array.length names then names.(i) else Printf.sprintf "?%d" i)
  | Ir.MShared i -> Ir.Param (Printf.sprintf "s%d" i)
  | Ir.MConstRef c -> Ir.ConstRef c
  | Ir.MBinOp { op; left; right } ->
    Ir.BinOp { op; left = map_expr_to_ir_named names left; right = map_expr_to_ir_named names right }
  | Ir.MUnOp { op; arg } -> Ir.UnOp { op; arg = map_expr_to_ir_named names arg }
  | Ir.MCond { pred; then_; else_ } ->
    Ir.Cond { pred = map_expr_to_ir_named names pred;
              then_ = map_expr_to_ir_named names then_;
              else_ = map_expr_to_ir_named names else_ }

let format_dim_opt = function
  | None -> ""
  | Some (p, t) -> Printf.sprintf " dim P^%d*T^%d" p t

let run_reparameterization ppf (model : Ir.model) ctx (target_name : string option) ~ascii =
  let maps = match target_name with
    | None -> model.Ir.reparameterizations
    | Some n -> List.filter (fun (rp : Ir.reparameterization) -> rp.rp_name = n) model.Ir.reparameterizations
  in
  if maps = [] then begin
    (match target_name with
     | None -> Fmt.pf ppf "No reparameterizations declared.@\n"
     | Some n ->
       let avail = List.map (fun (rp : Ir.reparameterization) -> rp.rp_name) model.Ir.reparameterizations in
       Fmt.epr "error: no reparameterization named '%s'%s@\n" n
         (if avail = [] then " (model declares none)"
          else Printf.sprintf " (declared: %s)" (String.concat ", " avail));
       exit 1)
  end else
  List.iteri (fun idx (rp : Ir.reparameterization) ->
    if idx > 0 then Fmt.pf ppf "@\n";
    let rp = match Autodiff.differentiate_reparameterization rp with
      | Ok rp' -> rp'
      | Error (_, _, msg) ->
        Fmt.epr "error: reparameterization '%s' failed differentiation: %s@\n" rp.rp_name msg;
        exit 1
    in
    let rp_decl = List.find_opt (fun (d : Ast.reparam_decl) -> d.rp_name = rp.rp_name) ctx.Expander.reparam_decls in
    let coord_arr = Array.of_list (List.map (fun (c : Ir.map_coordinate) -> c.mc_name) rp.rp_coordinates) in
    let target_arr = Array.of_list rp.rp_targets in
    let render_me names me = render_noise_expr ~ascii (map_expr_to_ir_named names me) in
    Fmt.pf ppf "Reparameterization: %s@\n" rp.rp_name;
    (match rp_decl with
     | Some { rp_doc = Some d; _ } ->
       Option.iter (fun t -> Fmt.pf ppf "Doc:                %s@\n" t) d.d_text
     | _ -> ());
    Fmt.pf ppf "Arity:              %d@\n" (List.length rp.rp_targets);
    Fmt.pf ppf "@\nReplaces (model parameters):@\n";
    let any_boxed = ref false in
    List.iter (fun tname ->
      match List.find_opt (fun (p : Ir.parameter) -> p.name = tname) model.Ir.parameters with
      | Some p ->
        let kind_s = match p.param_kind with Some k -> Ir.param_kind_name k | None -> "real" in
        let dim_s = format_dim_opt p.param_dim in
        let box_s = match Ir.param_bounds p with
          | Some (lo, hi) -> any_boxed := true; Printf.sprintf "  in [%g, %g]" lo hi
          | None -> ""
        in
        Fmt.pf ppf "  %s : %s%s%s@\n" tname kind_s dim_s box_s
      | None -> Fmt.pf ppf "  %s@\n" tname
    ) rp.rp_targets;
    Fmt.pf ppf "@\nCoordinates:@\n";
    List.iter (fun (c : Ir.map_coordinate) ->
      let dim_s = format_dim_opt c.mc_dimension in
      let cdoc = match rp_decl with
        | Some d ->
          (match List.find_opt (fun (mc : Ast.map_coord_decl) -> mc.mc_name = c.mc_name) d.rp_coords with
           | Some { mc_doc = Some doc; _ } -> doc.d_text
           | _ -> None)
        | None -> None
      in
      let doc_s = match cdoc with Some t -> "   # " ^ t | None -> "" in
      Fmt.pf ppf "  %s.%s : %s%s%s@\n"
        rp.rp_name c.mc_name (Ir.param_kind_name c.mc_kind) dim_s doc_s
    ) rp.rp_coordinates;
    Fmt.pf ppf "@\nto_model:@\n";
    List.iter2 (fun tname me ->
      Fmt.pf ppf "  %s = %s@\n" tname (render_me coord_arr me)
    ) rp.rp_targets rp.rp_to_model;
    Fmt.pf ppf "@\nfrom_model:@\n";
    List.iter2 (fun (c : Ir.map_coordinate) me ->
      Fmt.pf ppf "  %s = %s@\n" c.mc_name (render_me target_arr me)
    ) rp.rp_coordinates rp.rp_from_model;
    Fmt.pf ppf "@\nJacobian (d to_model / d coordinates):@\n";
    List.iteri (fun r row ->
      List.iteri (fun c d ->
        let expr_s = match d with
          | Ir.MZero -> "0"
          | Ir.MExpr e -> render_me coord_arr e
        in
        Fmt.pf ppf "  d(%s)/d(%s) = %s@\n" target_arr.(r) coord_arr.(c) expr_s
      ) row
    ) rp.rp_jacobian;
    let has_unsupported_sd = List.exists (fun (sd : Ir.map_second_deriv) ->
      match sd.msd_deriv with Ir.MSDUnsupported _ -> true | Ir.MSDExpr _ -> false
    ) rp.rp_second_derivatives in
    Fmt.pf ppf "@\nSupported methods:@\n";
    if !any_boxed then begin
      Fmt.pf ppf "  pmmh, mh          supported (exact out-of-box rejection for boxed targets)@\n";
      Fmt.pf ppf "  nl-sbplx, nl-bobyqa, nl-lbfgs, if2, pgas  refused while any target has a narrower box@\n"
    end else begin
      Fmt.pf ppf "  pmmh, mh, nl-sbplx, nl-bobyqa, if2, nl-lbfgs  supported@\n";
      if has_unsupported_sd then
        Fmt.pf ppf "  pgas              refused (incomplete second derivatives for determinant gradient)@\n"
      else
        Fmt.pf ppf "  pgas              supported@\n"
    end
  ) maps

let run_inspect path opts =
  let name = Filename.basename path |> Filename.remove_extension in
  let src  = Compiler.read_file path in
  if opts.no_color then Term_style.no_color_flag := true;
  Term_style.apply_policy ();
  match Compiler.compile_detail_result ~name ~filename:path src with
  | Error e when e = "compilation failed"
              || (String.length e > 0 && e.[0] = '[') -> exit 1
  | Error e ->
    Fmt.epr "Error: %s@\n" e;
    exit 1
  | Ok { model; ctx; summary; source; decls = _; declared = _ } ->
    (* compile_detail_result returns Ok only when there are no errors, so any
       remaining diagnostics are warnings/infos — render them and continue. *)
    if ctx.diags.diags <> [] then
      Diagnostics.render_all ctx.diags source Fmt.stderr;
    let ppf = Fmt.stdout in
    (match opts.cmd, opts.format with
     | Parameters, Json ->
       run_parameters_json ppf model ctx
     | _, Json ->
       Fmt.epr "error: --format json is supported only with --parameters@\n";
       exit 1
     | Summary, Text ->
       run_summary ppf model ctx summary
     | Compartments, Text ->
       run_compartments ppf model ctx
     | Parameters, Text ->
       run_parameters ppf model ctx
     | Transitions pat, Text ->
       run_transitions ppf model ctx pat ~ascii:opts.ascii
     | TransitionRate name, Text ->
       run_transition_rate ppf model ctx name
     | TransitionCount pat, Text ->
       run_transition_count ppf model ctx pat ~ascii:opts.ascii
     | LetBinding name, Text ->
       run_let ppf ctx name
     | Dims, Text ->
       run_dims ppf model ctx
     | Tables pat, Text ->
       run_tables ppf model ctx pat
     | Forcings pat, Text ->
       run_forcings ppf model pat
     | Noise pat, Text ->
       run_noise ppf model ctx pat ~ascii:opts.ascii
     | Reparameterization name, Text ->
       run_reparameterization ppf model ctx name ~ascii:opts.ascii
     | CostReport, Text ->
       run_cost_report ppf model ctx)

(** [camdlc check]: report the diagnostics of a full compile — errors, on
    which it exits 1, warnings and lints — and a verdict. It prints no
    structure; that is [camdlc inspect].

    It goes through [Compiler.collect_detail], which collects every
    diagnostic without stopping at the first error and is also the core of
    [Compiler.collect_diagnostics]. After expansion it runs
    [Compiler.run_analysis], the stage sequence [Compiler.compile] runs
    (validation, dimension checking, lints, differentiation), so it cannot
    disagree with a compile about a model's validity. *)
let run_check path =
  let name = Filename.basename path |> Filename.remove_extension in
  let src  = Compiler.read_file path in
  Term_style.apply_policy ();
  let (detail, diags, source) =
    Compiler.collect_detail ~name ~filename:path src in
  match detail with
  | None ->
    (* lex/parse/expand structurally failed; [diags] holds the E001.
       Route through [Diagnostics.render] so `check --json-errors` emits
       the JSON array. *)
    ignore (Diagnostics.render diags source);
    exit 1
  | Some d ->
    let ctx = d.Compiler.ctx in
    if Diagnostics.has_errors ctx.diags then (
      Diagnostics.render_all ctx.diags source Fmt.stderr;
      exit 1
    );
    (* `check` is the linter: report the actionable diagnostics — warnings and
       lints (L4xx) — and the verdict, nothing else. The structural summary
       (compartments / transitions / …) is `camdl inspect --summary`'s job. *)
    if ctx.diags.diags <> [] then
      Diagnostics.render_all ctx.diags source Fmt.stdout;
    let n_warn = List.length (List.filter
      (fun d -> d.Diagnostics.severity = Diagnostics.Warning) ctx.diags.diags) in
    Fmt.pf Fmt.stdout "@\n  ";
    Term_style.bold Fmt.string Fmt.stdout "\xe2\x9c\x93";  (* ✓ *)
    if n_warn = 0 then
      Fmt.pf Fmt.stdout " no errors, 0 warnings@\n"
    else
      Fmt.pf Fmt.stdout " no errors, %d warning%s@\n"
        n_warn (if n_warn = 1 then "" else "s")
