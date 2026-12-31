type binder_kind =
  | BK_domain of Domain_registry.Domain_id.t
  | BK_comp
  | BK_unknown

type value =
  | At of { level : Domain_registry.index_val; label : string }
  | In_compartment of string

let at_level reg level = At { level; label = Domain_registry.level_label reg level }
let in_compartment c = In_compartment c
let value_text = function At { label; _ } -> label | In_compartment c -> c

type binder_entry = {
  var : string;
  kind : binder_kind;
  source_text : string;
  loc : Diagnostics.loc;
}

type binder_env = binder_entry list

type level_table_sig = {
  lt_axes : Domain_registry.axis list;
  lt_out_dim : Domain_registry.Domain_id.t;
}

type table_class =
  | Not_a_table
  | Numeric_table of Domain_registry.axis list
  | List_table of { kind : string; axes : Domain_registry.axis list }
  | Level_table of level_table_sig
  | Refused_table

type subject =
  | Table of string
  | Named of { kind : string; name : string }

let subject_text = function
  | Table name -> Printf.sprintf "table '%s'" name
  | Named { kind; name } -> Printf.sprintf "%s '%s'" kind name

let render_binding = function
  | Ast.IBind (v, d) -> Printf.sprintf "%s in %s" v d
  | Ast.IConsec (v, vn, d) -> Printf.sprintf "(%s, %s) in consecutive(%s)" v vn d
  | Ast.IComp v -> Printf.sprintf "%s in compartments" v
  | Ast.IStages (v, c) -> Printf.sprintf "%s in stages(%s)" v c

let kind_over reg dim =
  match Domain_registry.find_by_name reg dim with
  | Some info -> BK_domain info.id
  | None -> BK_unknown

let env_of_bindings reg ~loc ibs =
  List.fold_left
    (fun env ib ->
      let entry var kind = { var; kind; source_text = render_binding ib; loc } in
      match ib with
      | Ast.IBind (v, d) -> entry v (kind_over reg d) :: env
      | Ast.IConsec (v, vn, d) ->
        entry vn (kind_over reg d) :: entry v (kind_over reg d) :: env
      | Ast.IComp v -> entry v BK_comp :: env
      | Ast.IStages (v, _) -> entry v BK_unknown :: env)
    [] ibs

let push_sum_binder reg ~loc ~var ~dim env =
  { var; kind = kind_over reg dim; source_text = Printf.sprintf "%s in %s" var dim; loc }
  :: env

let lookup_binder env var =
  List.find_opt (fun e -> String.equal e.var var) env

let rec format_index_expr = function
  | Ast.EIdent (s, _) -> s
  | Ast.EConst f -> Printf.sprintf "%g" f
  | Ast.EIndex (n, items, _) -> format_ref n items
  | _ -> "…"

and format_index_item = function
  | Ast.IPosn e | Ast.IStage e -> format_index_expr e
  | Ast.INamed (lbl, e) -> Printf.sprintf "%s = %s" lbl (format_index_expr e)

(* The stage index the `via` lowering appends has no location. It is left out,
   so that a diagnostic quotes the reference as the model writes it. *)
and format_ref base items =
  let written = List.filter (function
    | Ast.IPosn (EIdent (_, l)) | INamed (_, EIdent (_, l)) -> l <> Ast.dummy_loc
    | IPosn _ | INamed _ | IStage _ -> true) items in
  if written = [] && items <> [] then base
  else Printf.sprintf "%s[%s]" base
         (String.concat ", " (List.map format_index_item written))

let level_consumer_error ~loc ~message ?detail ?hint () =
  Diagnostics.mk_error ~code:"E431" ~loc ~message ?detail ?hint ()

let migration_hint ~exp_name ~act_name =
  Printf.sprintf
    "use a binder of dimension '%s', explicit per-level references, or a \
     `level(%s)` table mapping '%s' to '%s' — see `camdl docs language-changes`"
    exp_name exp_name act_name exp_name

let is_synthesized_stage reg id =
  match (Domain_registry.find_by_id reg id).source with
  | Domain_registry.Src_synthesized_stage -> true
  | Domain_registry.Src_inline | Domain_registry.Src_range
  | Domain_registry.Src_file _ -> false

let mismatch_diag reg ~loc ~ref_text ~(axis : Domain_registry.axis)
    (entry : binder_entry) : Diagnostics.diagnostic option =
  let exp_info = Domain_registry.find_by_id reg axis.domain in
  match entry.kind with
  | BK_unknown -> None
  | BK_domain act_id ->
    if Domain_registry.Domain_id.equal act_id axis.domain then None
    else if is_synthesized_stage reg act_id then
      (* Stage variable misuse in a non-stage index is already diagnosed as
         E372 by stage-form lowering. *)
      None
    else
      let act_info = Domain_registry.find_by_id reg act_id in
      let shared_note =
        if Domain_registry.shares_labels reg axis.domain act_id then
          " The dimensions share labels."
        else ""
      in
      let related =
        if entry.loc <> Diagnostics.no_loc && entry.loc <> loc then
          [ (entry.loc, Printf.sprintf "'%s' bound here by \"%s\"" entry.var entry.source_text) ]
        else []
      in
      Some
        (Diagnostics.mk_error
           ~code:"E398"
           ~loc
           ~message:
             (Printf.sprintf
                "%s expects level(%s) on axis %s, but '%s' has type level(%s)"
                ref_text exp_info.name axis.label entry.var act_info.name)
           ~detail:
             (Printf.sprintf "'%s' was bound by \"%s\".%s"
                entry.var entry.source_text shared_note)
           ~hint:(migration_hint ~exp_name:exp_info.name ~act_name:act_info.name)
           ~related
           ())
  | BK_comp ->
    Some
      (Diagnostics.mk_error
         ~code:"E398"
         ~loc
         ~message:
           (Printf.sprintf
              "%s expects level(%s) on axis %s, but '%s' is a compartment binder"
              ref_text exp_info.name axis.label entry.var)
         ~detail:
           (Printf.sprintf "'%s' was bound by \"%s\"." entry.var entry.source_text)
         ~hint:
           (Printf.sprintf
              "use a binder of dimension '%s' or a literal level of '%s'"
              exp_info.name exp_info.name)
         ())

let compartment_mismatch reg ~loc ~ref_text (entry : binder_entry) =
  match entry.kind with
  | BK_comp | BK_unknown -> None
  | BK_domain id ->
    Some
      (Diagnostics.mk_error ~code:"E398" ~loc
         ~message:
           (Printf.sprintf "%s expects a compartment, but '%s' has type level(%s)"
              ref_text entry.var (Domain_registry.find_by_id reg id).name)
         ~detail:(Printf.sprintf "'%s' was bound by \"%s\"." entry.var entry.source_text)
         ~hint:"use a `c in compartments` binder or a compartment's name" ())

type misalignment =
  | Wrong_arity of { given : int; aligned : (Domain_registry.axis * Ast.expr) list }
  | Misnamed of Diagnostics.diagnostic list
  | Stage_left_over

let align_items ~loc ~subject (axes : Domain_registry.axis list)
    (items : Ast.index_item list)
    : ((Domain_registry.axis * Ast.expr) list, misalignment) result =
  let labels = List.map (fun (a : Domain_registry.axis) -> a.label) axes in
  let what = subject_text subject in
  let named, positional, staged =
    List.fold_right (fun item (n, p, s) ->
      match item with
      | Ast.INamed (label, e) -> ((label, e) :: n, p, s)
      | Ast.IPosn e -> (n, e :: p, s)
      | Ast.IStage _ -> (n, p, true)) items ([], [], false)
  in
  let given = List.length items in
  if staged then Error Stage_left_over
  else if named <> [] && positional <> [] then
    Error (Misnamed [
      Diagnostics.mk_error ~code:"E326" ~loc
        ~message:(Printf.sprintf
          "%s mixes positional and named indices in one reference" what)
        ~hint:(Printf.sprintf
          "use one style: either all positional, in declared order (%s), or \
           name every dimension (%s)"
          (String.concat ", " labels)
          (String.concat ", " (List.map (fun d -> d ^ " = …") labels)))
        () ])
  else if named <> [] then begin
    let shared label = List.length (List.filter (String.equal label) labels) > 1 in
    let shared_label_error label =
      let positions = List.concat (List.mapi (fun i l ->
        if l = label then [ string_of_int (i + 1) ] else []) labels) in
      Diagnostics.mk_error ~code:"E333" ~loc
        ~message:(Printf.sprintf
          "'%s' names %d axes of %s, so an index cannot be given by that name"
          label (List.length positions) what)
        ~detail:(Printf.sprintf "its axes, in declared order, are [%s]: '%s' is number %s."
          (String.concat ", " labels) label (String.concat " and " positions))
        ~hint:("give every index by position, in declared order"
               ^ match subject with
               | Table name ->
                 Printf.sprintf
                   ", or label the axes in the declaration, `%s[a: %s, b: %s]`, and \
                    name the labels" name label label
               | Named _ -> "")
        ()
    in
    let rec label_errors seen = function
      | [] -> []
      | (label, _) :: rest when shared label ->
        if List.mem label seen then label_errors seen rest
        else shared_label_error label :: label_errors (label :: seen) rest
      | (label, _) :: rest when not (List.mem label labels) ->
        Diagnostics.mk_error ~code:"E332" ~loc
          ~message:(Printf.sprintf "'%s' is not a dimension of %s" label what)
          ~hint:(if labels = [] then Printf.sprintf "%s is not stratified" what
                 else Printf.sprintf "its dimensions are: %s"
                        (String.concat ", " labels))
          ()
        :: label_errors seen rest
      | (label, _) :: rest when List.mem label seen ->
        Diagnostics.mk_error ~code:"E333" ~loc
          ~message:(Printf.sprintf
            "dimension '%s' is indexed twice in the same reference" label)
          ~hint:"each dimension takes exactly one index"
          ()
        :: label_errors seen rest
      | (label, _) :: rest -> label_errors (label :: seen) rest
    in
    match label_errors [] named with
    | _ :: _ as ds -> Error (Misnamed ds)
    | [] ->
      (* Each item names one axis and no two name the same, so an item is taken
         once; an axis no item names is left out. *)
      let aligned =
        List.filter_map (fun (a : Domain_registry.axis) ->
          Option.map (fun e -> (a, e)) (List.assoc_opt a.label named)) axes
      in
      if List.length aligned = List.length axes then Ok aligned
      else Error (Wrong_arity { given; aligned })
  end else
    let rec pair axes items = match axes, items with
      | a :: axes, e :: items -> (a, e) :: pair axes items
      | [], _ | _, [] -> []
    in
    let aligned = pair axes positional in
    if given = List.length axes then Ok aligned
    else Error (Wrong_arity { given; aligned })

let table_arity_error ~loc ~name ~(axes : Domain_registry.axis list) ~given =
  let n = List.length axes in
  Diagnostics.mk_error ~code:"E202" ~loc
    ~message:(Printf.sprintf "table '%s' expects %d %s but was given %d"
      name n (if n = 1 then "index" else "indices") given)
    ~hint:(if axes = [] then Printf.sprintf "write `%s` without indices" name
           else Printf.sprintf "table axes: [%s]"
             (String.concat ", "
                (List.map (fun (a : Domain_registry.axis) -> a.label) axes)))
    ()

type unbound = Domain_registry.axis -> string -> Diagnostics.diagnostic list

let not_a_level_error reg ~loc ~(axis : Domain_registry.axis) name =
  Diagnostics.mk_error ~code:"E263" ~loc
    ~message:(Printf.sprintf "'%s' is not a level of dimension '%s'" name
                (Domain_registry.find_by_id reg axis.domain).name)
    ~hint:(Printf.sprintf "valid levels: %s"
      (match Domain_registry.level_names reg axis.domain with
       | [] -> "(none)"
       | ls -> String.concat ", " ls))
    ()

let must_be_a_level reg ~loc (axis : Domain_registry.axis) name =
  match Domain_registry.lookup_level reg axis.domain name with
  | Some _ -> []
  | None -> [ not_a_level_error reg ~loc ~axis name ]

let rec check_slot ~table ~(unbound : unbound) reg env ~loc ~ref_text
    ~(axis : Domain_registry.axis) (e : Ast.expr) : Diagnostics.diagnostic list =
  let exp_info = Domain_registry.find_by_id reg axis.domain in
  match e with
  | Ast.EIdent (ident, _) ->
    (match lookup_binder env ident with
     | Some entry -> Option.to_list (mismatch_diag reg ~loc ~ref_text ~axis entry)
     | None ->
       match table ident with
       | Level_table lt ->
         let out_info = Domain_registry.find_by_id reg lt.lt_out_dim in
         [ level_consumer_error ~loc
             ~message:
               (Printf.sprintf
                  "%s: '%s' is a level(%s) table and must be indexed before filling axis %s"
                  ref_text ident out_info.name axis.label)
             ~hint:
               (Printf.sprintf "index '%s' by its input axes [%s]"
                  ident
                  (String.concat ", "
                     (List.map (fun (a : Domain_registry.axis) -> a.label) lt.lt_axes)))
             () ]
       | Not_a_table | Numeric_table _ | List_table _ | Refused_table ->
         unbound axis ident)
  | Ast.EIndex (sub_base, sub_items, _) ->
    (match table sub_base with
     | Refused_table -> []
     | Level_table lt ->
       let sub_diags =
         check_reference ~table ~unbound reg env ~loc ~subject:(Table sub_base)
           ~base:sub_base ~axes:lt.lt_axes ~items:sub_items
       in
       if Domain_registry.Domain_id.equal lt.lt_out_dim axis.domain then sub_diags
       else
         let act_info = Domain_registry.find_by_id reg lt.lt_out_dim in
         let shared_note =
           if Domain_registry.shares_labels reg axis.domain lt.lt_out_dim then
             " The dimensions share labels."
           else ""
         in
         let sub_text = format_ref sub_base sub_items in
         sub_diags
         @ [ Diagnostics.mk_error
               ~code:"E398"
               ~loc
               ~message:
                 (Printf.sprintf
                    "%s expects level(%s) on axis %s, but %s has type level(%s)"
                    ref_text exp_info.name axis.label sub_text act_info.name)
               ~detail:
                 (Printf.sprintf "table '%s' produces level(%s).%s"
                    sub_base act_info.name shared_note)
               ~hint:(migration_hint ~exp_name:exp_info.name ~act_name:act_info.name)
               () ]
     | Not_a_table | Numeric_table _ | List_table _ ->
       let sub_text = format_ref sub_base sub_items in
       [ level_consumer_error ~loc
           ~message:
             (Printf.sprintf
                "%s expects level(%s) on axis %s, but %s is not a `level(...)` table"
                ref_text exp_info.name axis.label sub_text)
           ~detail:"only a binder, a literal level, or a `level(D)` table lookup may appear in an index slot; numeric values cannot become indices."
           ~hint:(Printf.sprintf "declare '%s' as `: level(%s)` in `tables {}`, or pass a '%s' binder"
                    sub_base exp_info.name exp_info.name)
           () ])
  | _ ->
    [ level_consumer_error ~loc
        ~message:
          (Printf.sprintf
             "%s expects level(%s) on axis %s, not a numeric expression"
             ref_text exp_info.name axis.label)
        ~detail:"index slots accept only dimension binders, literal levels, and `level(D)` table lookups."
        () ]

and check_reference ~table ~unbound ?arity reg env ~loc ~subject ~base
    ~(axes : Domain_registry.axis list) ~(items : Ast.index_item list)
    : Diagnostics.diagnostic list =
  let ref_text = format_ref base items in
  let check_slots =
    List.concat_map (fun (axis, e) -> check_slot ~table ~unbound reg env ~loc ~ref_text ~axis e)
  in
  match align_items ~loc ~subject axes items with
  | Ok aligned -> check_slots aligned
  | Error (Misnamed ds) -> ds
  | Error Stage_left_over -> []
  | Error (Wrong_arity { given; aligned }) ->
    (match subject with
     | Table name -> [ table_arity_error ~loc ~name ~axes ~given ]
     | Named _ ->
       Option.to_list (Option.map (fun f -> f ~given) arity) @ check_slots aligned)

let check_init_bindings reg ~loc ~comp ~(axes : Domain_registry.axis list)
    ~(bindings : Ast.index_binding list) : Diagnostics.diagnostic list =
  let dim_binders =
    List.filter_map
      (fun ib ->
        let source_text = render_binding ib in
        match ib with
        | Ast.IBind (v, d) | Ast.IConsec (v, _, d) ->
          Option.map
            (fun (info : Domain_registry.domain_info) ->
              { var = v; kind = BK_domain info.id; source_text; loc })
            (Domain_registry.find_by_name reg d)
        | Ast.IComp _ | Ast.IStages _ -> None)
      bindings
  in
  let ref_text =
    Printf.sprintf "%s[%s]" comp
      (String.concat ", " (List.map render_binding bindings))
  in
  let rec pair acc ax_list b_list =
    match ax_list, b_list with
    | axis :: ax_rest, entry :: b_rest ->
      let acc =
        match mismatch_diag reg ~loc ~ref_text ~axis entry with
        | Some d -> d :: acc
        | None -> acc
      in
      pair acc ax_rest b_rest
    | [], _ | _, [] -> List.rev acc
  in
  pair [] axes dim_binders

let relop_str = function
  | Ast.RLt -> "<" | Ast.RLe -> "<=" | Ast.RGt -> ">"
  | Ast.RGe -> ">=" | Ast.REq -> "==" | Ast.RNe -> "!="

(* ── Guards ──────────────────────────────────────────────────────────────── *)

let format_guard_index i = format_index_expr (Ast.expr_of_guard_index i)

let format_operand = function
  | Ast.GoNum f -> Printf.sprintf "%g" f
  | Ast.GoIndex i -> format_guard_index i

let comparison_text lhs op rhs =
  Printf.sprintf "where %s %s %s" (format_guard_index lhs) (relop_str op)
    (format_operand rhs)

let rec format_guard ?(neq = "!=") = function
  | Ast.GCmp (lhs, op, rhs) ->
    Printf.sprintf "%s %s %s" (format_guard_index lhs)
      (if op = Ast.RNe then neq else relop_str op) (format_operand rhs)
  | Ast.GAnd (a, b) -> Printf.sprintf "%s and %s" (format_guard ~neq a) (format_guard ~neq b)
  | Ast.GOr (a, b) -> Printf.sprintf "%s or %s" (format_guard ~neq a) (format_guard ~neq b)

let undecidable_error ~loc ~message ?detail () =
  Diagnostics.mk_error ~code:"E284" ~loc ~message ?detail
    ~hint:"a `where` guard compares two levels of one dimension with `==` or \
           `!=`, or one cell of a constant numeric table with a number \
           (`dist[p, q] < 50`)" ()

(* What one side of a comparison is, with the diagnostics its own indices
   draw. *)
type operand =
  | Number of float
  | Level of { dim : Domain_registry.Domain_id.t; origin : string }
      (* a binder or a [level(D)] lookup, whose dimension is known *)
  | Bare of string            (* a name no binder in scope declares *)
  | Compartment_binder of string
  | Numeric_cell
  | List_cell of { name : string; kind : string }
  | Not_indexable of string   (* an indexed parameter, compartment or unknown name *)
  | Refused_operand           (* reported where it is declared *)

let classify_operand ~table ~unbound reg env ~loc (i : Ast.guard_index)
    : operand * Diagnostics.diagnostic list =
  let checked name axes items =
    check_reference ~table ~unbound reg env ~loc ~subject:(Table name) ~base:name ~axes ~items in
  match i with
  | Ast.GiName (name, _) ->
    (match lookup_binder env name with
     | Some { kind = BK_domain dim; source_text; _ } ->
       (Level { dim; origin = source_text }, [])
     | Some { kind = BK_comp; _ } -> (Compartment_binder name, [])
     | Some { kind = BK_unknown; _ } -> (Refused_operand, [])
     | None -> (Bare name, []))
  | Ast.GiLookup (name, items, _) ->
    (match table name with
     | Level_table lt ->
       let out = Domain_registry.find_by_id reg lt.lt_out_dim in
       (Level { dim = lt.lt_out_dim;
                origin = Printf.sprintf "table '%s' : level(%s)" name out.name },
        checked name lt.lt_axes items)
     | Numeric_table axes -> (Numeric_cell, checked name axes items)
     | List_table { kind; _ } -> (List_cell { name; kind }, [])
     | Not_a_table -> (Not_indexable name, [])
     | Refused_table -> (Refused_operand, []))

let check_comparison ~table ~(unbound : unbound) ~unknown_name reg env ~loc ~lhs ~(op : Ast.relop) ~rhs
    : Diagnostics.diagnostic list =
  let text = comparison_text lhs op rhs in
  let dim_name d = (Domain_registry.find_by_id reg d).Domain_registry.name in
  let known_level name = Domain_registry.domains_containing_level reg name <> [] in
  let lhs_s = format_guard_index lhs and rhs_s = format_operand rhs in
  let unbound axis name =
    if known_level name then unbound axis name else unknown_name name in
  let l, l_ds = classify_operand ~table ~unbound reg env ~loc lhs in
  let r, r_ds = match rhs with
    | Ast.GoNum f -> (Number f, [])
    | Ast.GoIndex i -> classify_operand ~table ~unbound reg env ~loc i
  in
  (* A name compared with a numeric cell is a threshold, refused as one. *)
  let name_ds operand other = match operand, other with
    | Bare _, Numeric_cell -> []
    | Bare n, _ when not (known_level n) -> unknown_name n
    | _ -> []
  in
  let level_error message detail = [ level_consumer_error ~loc ~message ?detail () ] in
  let ordering_error d =
    match op with
    | Ast.REq | Ast.RNe -> []
    | Ast.RLt | Ast.RLe | Ast.RGt | Ast.RGe ->
      level_error
        (Printf.sprintf "%s applies ordering operator '%s' to symbolic level(%s)"
           text (relop_str op) (dim_name d))
        (Some "symbolic levels support only equality (`==`) and inequality (`!=`) in `where` guards.")
  in
  let list_error name kind =
    [ Diagnostics.mk_error ~code:"E385" ~loc
        ~message:(Printf.sprintf
          "table '%s' is a list (`%s[]`) and cannot be indexed inside a `where` guard"
          name kind)
        ~hint:"hand a list whole to a schedule (`at ...`); a `where` guard \
               reads compile-time scalar tables only" () ]
  in
  let not_indexable name =
    level_error
      (Printf.sprintf
         "where guard cannot index '%s': only declared tables (constant numeric \
          or `level(D)`) may be indexed in a static `where` predicate" name)
      (Some "parameters, compartments, and dynamic expressions cannot appear in a compile-time `where` guard.")
  in
  let own =
    match l, r with
    | Refused_operand, _ | _, Refused_operand -> []
    | List_cell { name; kind }, _ | _, List_cell { name; kind } -> list_error name kind
    | Numeric_cell, Number _ -> []
    | (Numeric_cell, Numeric_cell) | (Numeric_cell, Not_indexable _)
    | (Not_indexable _, Numeric_cell) ->
      [ undecidable_error ~loc
          ~message:(Printf.sprintf
            "`%s` compares a numeric table cell with '%s', but a cell may be \
             compared only with a number" text
            (if l = Numeric_cell then rhs_s else lhs_s))
          ~detail:"the predicate is decided when the model is compiled, so its \
                   threshold is a literal number; a fitted value belongs in the \
                   rate or the body of the sum."
          () ]
    | Numeric_cell, Bare n when not (known_level n) ->
      [ undecidable_error ~loc
          ~message:(Printf.sprintf
            "the where-predicate compares table cell %s against '%s', but a \
             support must be fixed at compile time. If '%s' is a parameter, a \
             fitted threshold would change which terms or instances exist while \
             the model runs" lhs_s n n)
          ~detail:"use a literal threshold (e.g. `< 50`) for the support and fit \
                   the kernel's shape or strength in the rate body."
          () ]
    | Numeric_cell, (Level _ | Bare _ | Compartment_binder _)
    | (Level _ | Bare _ | Compartment_binder _), Numeric_cell ->
      let level_s = if l = Numeric_cell then rhs_s else lhs_s in
      let cell_s = if l = Numeric_cell then lhs_s else rhs_s in
      level_error
        (Printf.sprintf "%s compares '%s', which is not a number, with the \
                         numeric table cell %s" text level_s cell_s)
        (Some "symbolic levels have no numeric value: a numeric table cell is compared with a number, and a level with a level of the same dimension.")
    | Not_indexable name, _ | _, Not_indexable name -> not_indexable name
    | Level { dim; _ }, Number f | Number f, Level { dim; _ } ->
      level_error
        (Printf.sprintf "%s compares symbolic %s (level(%s)) with numeric literal %g"
           text (if l = Number f then rhs_s else lhs_s) (dim_name dim) f)
        (Some "symbolic levels are nominal labels with no numeric value; compare levels only with `==` or `!=` against another level of the same dimension.")
    | Number f, _ | _, Number f ->
      level_error
        (Printf.sprintf
           "%s compares '%s' with numeric literal %g; only constant numeric \
            table cells may be compared to numbers" text
           (if l = Number f then rhs_s else lhs_s) f)
        None
    | Level { dim = dl; origin = ol }, Level { dim = dr; origin = or_ } ->
      let mismatch =
        if Domain_registry.Domain_id.equal dl dr then []
        else
          let shared_note =
            if Domain_registry.shares_labels reg dl dr then " The dimensions share labels." else ""
          in
          [ Diagnostics.mk_error ~code:"E398" ~loc
              ~message:(Printf.sprintf "%s compares %s (level(%s)) with %s (level(%s))"
                text lhs_s (dim_name dl) rhs_s (dim_name dr))
              ~detail:(Printf.sprintf "%s; %s.%s" ol or_ shared_note)
              ~hint:(migration_hint ~exp_name:(dim_name dl) ~act_name:(dim_name dr))
              () ]
      in
      ordering_error dl @ mismatch
    | Level { dim; origin }, Bare n | Bare n, Level { dim; origin } ->
      let foreign =
        match Domain_registry.lookup_level reg dim n,
              Domain_registry.domains_containing_level reg n with
        | Some _, _ | None, [] -> []   (* a name that is no level at all is E217 *)
        | None, other :: _ ->
          [ Diagnostics.mk_error ~code:"E398" ~loc
              ~message:(Printf.sprintf
                "%s compares level(%s) with '%s', which is a level of '%s', not '%s'"
                text (dim_name dim) n other.name (dim_name dim))
              ~detail:origin
              ~hint:(Printf.sprintf "valid levels of '%s': %s" (dim_name dim)
                (String.concat ", " (Domain_registry.level_names reg dim)))
              () ]
      in
      ordering_error dim @ foreign
    | Level { dim; origin }, Compartment_binder c
    | Compartment_binder c, Level { dim; origin } ->
      [ Diagnostics.mk_error ~code:"E398" ~loc
          ~message:(Printf.sprintf
            "%s compares level(%s) with '%s', which is a compartment binder"
            text (dim_name dim) c)
          ~detail:origin () ]
    | Bare a, Bare b when known_level a && known_level b ->
      level_error
        (Printf.sprintf
           "%s is ambiguous: neither '%s' nor '%s' establishes a dimension" text a b)
        (Some "a level comparison requires at least one binder or `level(D)` lookup to establish which dimension is being compared.")
    | (Bare _ | Compartment_binder _), (Bare _ | Compartment_binder _) ->
      (match op with
       | Ast.REq | Ast.RNe -> []   (* a name that is no level at all is E217 *)
       | Ast.RLt | Ast.RLe | Ast.RGt | Ast.RGe ->
         level_error
           (Printf.sprintf "%s applies ordering operator '%s' to names" text (relop_str op))
           (Some "names support only equality (`==`) and inequality (`!=`) in `where` guards."))
  in
  l_ds @ r_ds @ name_ds l r @ name_ds r l @ own

let rec check_guard ~table ~unbound ~unknown_name reg env ~loc
    : Ast.guard -> Diagnostics.diagnostic list = function
  | GAnd (a, b) | GOr (a, b) ->
    check_guard ~table ~unbound ~unknown_name reg env ~loc a
    @ check_guard ~table ~unbound ~unknown_name reg env ~loc b
  | GCmp (lhs, op, rhs) -> check_comparison ~table ~unbound ~unknown_name reg env ~loc ~lhs ~op ~rhs
