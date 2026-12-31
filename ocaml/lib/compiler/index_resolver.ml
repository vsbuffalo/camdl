type binder_kind =
  | BK_domain of Domain_registry.Domain_id.t
  | BK_comp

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

let render_binding = function
  | Ast.IBind (v, d) -> Printf.sprintf "%s in %s" v d
  | Ast.IConsec (v, vn, d) -> Printf.sprintf "(%s, %s) in consecutive(%s)" v vn d
  | Ast.IComp v -> Printf.sprintf "%s in compartments" v
  | Ast.IStages (v, c) -> Printf.sprintf "%s in stages(%s)" v c

let env_of_bindings reg ~loc ibs =
  List.fold_left
    (fun env ib ->
      let source_text = render_binding ib in
      match ib with
      | Ast.IBind (v, d) ->
        (match Domain_registry.find_by_name reg d with
         | Some info ->
           { var = v; kind = BK_domain info.id; source_text; loc } :: env
         | None -> env)
      | Ast.IConsec (v, vn, d) ->
        (match Domain_registry.find_by_name reg d with
         | Some info ->
           { var = vn; kind = BK_domain info.id; source_text; loc }
           :: { var = v; kind = BK_domain info.id; source_text; loc }
           :: env
         | None -> env)
      | Ast.IComp v ->
        { var = v; kind = BK_comp; source_text; loc } :: env
      | Ast.IStages _ -> env)
    [] ibs

let push_sum_binder reg ~loc ~var ~dim env =
  match Domain_registry.find_by_name reg dim with
  | Some info ->
    let source_text = Printf.sprintf "%s in %s" var dim in
    { var; kind = BK_domain info.id; source_text; loc } :: env
  | None -> env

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

and format_ref base items =
  Printf.sprintf "%s[%s]" base
    (String.concat ", " (List.map format_index_item items))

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

let align_items_to_axes ?(require_complete = false)
    (axes : Domain_registry.axis list) (items : Ast.index_item list)
    : (Domain_registry.axis * Ast.expr) list option =
  let has_named =
    List.exists (function Ast.INamed _ -> true | Ast.IPosn _ | Ast.IStage _ -> false) items
  in
  let has_posn =
    List.exists (function Ast.IPosn _ -> true | Ast.INamed _ | Ast.IStage _ -> false) items
  in
  if has_named && has_posn then None
  else if has_named then
    if require_complete then
      let seen = Hashtbl.create (List.length axes) in
      let ok = ref true in
      List.iter
        (function
          | Ast.INamed (lbl, _) ->
            if not (List.exists (fun (a : Domain_registry.axis) -> String.equal a.label lbl) axes)
               || Hashtbl.mem seen lbl
            then ok := false
            else Hashtbl.add seen lbl ()
          | Ast.IPosn _ | Ast.IStage _ -> ok := false)
        items;
      if not !ok || List.length items <> List.length axes then None
      else
        let rec gather acc = function
          | [] -> Some (List.rev acc)
          | (a : Domain_registry.axis) :: rest ->
            (match
               List.find_map
                 (function
                   | Ast.INamed (lbl, e) when String.equal lbl a.label -> Some e
                   | _ -> None)
                 items
             with
             | Some e -> gather ((a, e) :: acc) rest
             | None -> None)
        in
        gather [] axes
    else
      let pairs =
        List.filter_map
          (function
            | Ast.INamed (lbl, e) ->
              Option.map
                (fun axis -> (axis, e))
                (List.find_opt (fun (a : Domain_registry.axis) -> String.equal a.label lbl) axes)
            | Ast.IPosn _ | Ast.IStage _ -> None)
          items
      in
      Some pairs
  else if require_complete && List.length items <> List.length axes then
    None
  else
    let rec pair_pos acc ax_list it_list =
      match ax_list, it_list with
      | axis :: ax_rest, Ast.IPosn e :: it_rest ->
        pair_pos ((axis, e) :: acc) ax_rest it_rest
      | _ :: _, _ :: _ when require_complete -> None
      | _ :: ax_rest, _ :: it_rest -> pair_pos acc ax_rest it_rest
      | [], [] -> Some (List.rev acc)
      | _, _ when require_complete -> None
      | [], _ | _, [] -> Some (List.rev acc)
    in
    pair_pos [] axes items

let rec check_slot ~level_table reg env ~loc ~ref_text ~(axis : Domain_registry.axis)
    (e : Ast.expr) : Diagnostics.diagnostic list =
  let exp_info = Domain_registry.find_by_id reg axis.domain in
  match e with
  | Ast.EIdent (ident, _) ->
    (match lookup_binder env ident with
     | Some entry -> Option.to_list (mismatch_diag reg ~loc ~ref_text ~axis entry)
     | None ->
       match level_table ident with
       | Some lt ->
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
       | None -> [])
  | Ast.EIndex (sub_base, sub_items, _) ->
    (match level_table sub_base with
     | Some lt ->
       let sub_diags =
         check_reference ~level_table reg env ~loc ~base:sub_base
           ~axes:lt.lt_axes ~items:sub_items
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
     | None ->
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

and check_reference ?(level_table = fun _ -> None) reg env ~loc ~base
    ~(axes : Domain_registry.axis list) ~(items : Ast.index_item list)
    : Diagnostics.diagnostic list =
  if axes = [] || items = [] then []
  else
    let ref_text = format_ref base items in
    match align_items_to_axes ~require_complete:false axes items with
    | None ->
      (* Mixed positional and named indices are refused with E326. *)
      []
    | Some aligned ->
      List.concat_map
        (fun (axis, e) -> check_slot ~level_table reg env ~loc ~ref_text ~axis e)
        aligned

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

(* Infer the known nominal domain of an index expression (binder or level(D)
   table lookup), returning [None] for bare literals or non-level lookups, plus
   any nested argument diagnostics. *)
let infer_level_expr ~level_table reg env ~loc (e : Ast.expr)
    : (Domain_registry.Domain_id.t * string) option * Diagnostics.diagnostic list =
  match e with
  | Ast.EIdent (ident, _) ->
    (match lookup_binder env ident with
     | Some { kind = BK_domain d; source_text; _ } -> (Some (d, source_text), [])
     | Some { kind = BK_comp; _ } | None -> (None, []))
  | Ast.EIndex (base, items, _) ->
    (match level_table base with
     | Some lt ->
       let ds = check_reference ~level_table reg env ~loc ~base ~axes:lt.lt_axes ~items in
       let info = Domain_registry.find_by_id reg lt.lt_out_dim in
       (Some (lt.lt_out_dim, Printf.sprintf "table '%s' : level(%s)" base info.name), ds)
     | None -> (None, []))
  | _ -> (None, [])

let check_literal_against_domain reg ~loc ~guard_text ~expected_dim ~ctx_desc lit =
  let info = Domain_registry.find_by_id reg expected_dim in
  if Domain_registry.lookup_level reg expected_dim lit <> None then []
  else
    match Domain_registry.domains_containing_level reg lit with
    | [] -> [] (* unknown identifier is reported by check_guard_compile_time as E217 *)
    | other :: _ ->
      [ Diagnostics.mk_error
          ~code:"E398"
          ~loc
          ~message:
            (Printf.sprintf
               "%s compares level(%s) with '%s', which is a level of '%s', not '%s'"
               guard_text info.name lit other.name info.name)
          ~detail:ctx_desc
          ~hint:
            (Printf.sprintf "valid levels of '%s': %s" info.name
               (String.concat ", " (Domain_registry.level_names reg info.id)))
          () ]

let check_level_cmp ~level_table reg env ~loc ~(op : Ast.relop) (lhs : Ast.expr)
    (rhs : Ast.guard_operand) : Diagnostics.diagnostic list =
  let lhs_s = format_index_expr lhs in
  let rhs_s = match rhs with
    | Ast.GoNum f -> Printf.sprintf "%g" f
    | Ast.GoName n -> n
    | Ast.GoExpr e -> format_index_expr e
  in
  let guard_text = Printf.sprintf "where %s %s %s" lhs_s (relop_str op) rhs_s in
  let lhs_ty, lhs_ds = infer_level_expr ~level_table reg env ~loc lhs in
  match rhs with
  | Ast.GoNum f ->
    (match lhs_ty with
     | Some (d, _) ->
       let info = Domain_registry.find_by_id reg d in
       lhs_ds
       @ [ level_consumer_error ~loc
             ~message:
               (Printf.sprintf
                  "%s compares symbolic %s (level(%s)) with numeric literal %g"
                  guard_text lhs_s info.name f)
             ~detail:"symbolic levels are nominal labels with no numeric value; compare levels only with `==` or `!=` against another level of the same dimension."
             () ]
     | None ->
       lhs_ds
       @ [ level_consumer_error ~loc
             ~message:
               (Printf.sprintf
                  "%s compares '%s' with numeric literal %g; only constant numeric table cells may be compared to numbers"
                  guard_text lhs_s f)
             () ])
  | Ast.GoName n ->
    (* Handled as GoExpr (EIdent n) *)
    let rhs_e = Ast.EIdent (n, Ast.dummy_loc) in
    (match lhs_ty with
     | Some (d, ctx_desc) ->
       let op_ds =
         match op with
         | Ast.REq | Ast.RNe -> []
         | _ ->
           let info = Domain_registry.find_by_id reg d in
           [ level_consumer_error ~loc
               ~message:
                 (Printf.sprintf
                    "%s applies ordering operator '%s' to symbolic level(%s)"
                    guard_text (relop_str op) info.name)
               ~detail:"symbolic levels support only equality (`==`) and inequality (`!=`) in `where` guards."
               () ]
       in
       let rhs_ds =
         match infer_level_expr ~level_table reg env ~loc rhs_e with
         | Some (dr, rdesc), ds ->
           if Domain_registry.Domain_id.equal d dr then ds
           else
             let ia = Domain_registry.find_by_id reg d in
             let ib = Domain_registry.find_by_id reg dr in
             let shared_note =
               if Domain_registry.shares_labels reg d dr then " The dimensions share labels." else ""
             in
             ds
             @ [ Diagnostics.mk_error ~code:"E398" ~loc
                   ~message:
                     (Printf.sprintf "%s compares %s (level(%s)) with %s (level(%s))"
                        guard_text lhs_s ia.name n ib.name)
                   ~detail:(Printf.sprintf "%s; %s.%s" ctx_desc rdesc shared_note)
                   ~hint:(migration_hint ~exp_name:ia.name ~act_name:ib.name)
                   () ]
         | None, ds ->
           ds @ check_literal_against_domain reg ~loc ~guard_text ~expected_dim:d ~ctx_desc n
       in
       lhs_ds @ op_ds @ rhs_ds
     | None -> lhs_ds)
  | Ast.GoExpr rhs_e ->
    let rhs_ty, rhs_ds = infer_level_expr ~level_table reg env ~loc rhs_e in
    let base_ds = lhs_ds @ rhs_ds in
    match lhs_ty, rhs_ty with
    | Some (dl, ldesc), Some (dr, rdesc) ->
      let op_ds =
        match op with
        | Ast.REq | Ast.RNe -> []
        | _ ->
          let info = Domain_registry.find_by_id reg dl in
          [ level_consumer_error ~loc
              ~message:
                (Printf.sprintf
                   "%s applies ordering operator '%s' to symbolic level(%s)"
                   guard_text (relop_str op) info.name)
              ~detail:"symbolic levels support only equality (`==`) and inequality (`!=`) in `where` guards."
              () ]
      in
      let dim_ds =
        if Domain_registry.Domain_id.equal dl dr then []
        else
          let ia = Domain_registry.find_by_id reg dl in
          let ib = Domain_registry.find_by_id reg dr in
          let shared_note =
            if Domain_registry.shares_labels reg dl dr then " The dimensions share labels." else ""
          in
          [ Diagnostics.mk_error ~code:"E398" ~loc
              ~message:
                (Printf.sprintf "%s compares %s (level(%s)) with %s (level(%s))"
                   guard_text lhs_s ia.name rhs_s ib.name)
              ~detail:(Printf.sprintf "%s; %s.%s" ldesc rdesc shared_note)
              ~hint:(migration_hint ~exp_name:ia.name ~act_name:ib.name)
              () ]
      in
      base_ds @ op_ds @ dim_ds
    | Some (dl, ldesc), None ->
      let op_ds =
        match op with
        | Ast.REq | Ast.RNe -> []
        | _ ->
          let info = Domain_registry.find_by_id reg dl in
          [ level_consumer_error ~loc
              ~message:
                (Printf.sprintf
                   "%s applies ordering operator '%s' to symbolic level(%s)"
                   guard_text (relop_str op) info.name)
              ~detail:"symbolic levels support only equality (`==`) and inequality (`!=`) in `where` guards."
              () ]
      in
      let lit_ds =
        match rhs_e with
        | Ast.EIdent (lit, _) ->
          check_literal_against_domain reg ~loc ~guard_text ~expected_dim:dl ~ctx_desc:ldesc lit
        | Ast.EIndex (tb, _, _) ->
          [ level_consumer_error ~loc
              ~message:
                (Printf.sprintf
                   "%s compares level(%s) with '%s[...]', which is not a `level(...)` table"
                   guard_text (Domain_registry.find_by_id reg dl).name tb)
              () ]
        | _ -> []
      in
      base_ds @ op_ds @ lit_ds
    | None, Some (dr, rdesc) ->
      let op_ds =
        match op with
        | Ast.REq | Ast.RNe -> []
        | _ ->
          let info = Domain_registry.find_by_id reg dr in
          [ level_consumer_error ~loc
              ~message:
                (Printf.sprintf
                   "%s applies ordering operator '%s' to symbolic level(%s)"
                   guard_text (relop_str op) info.name)
              ~detail:"symbolic levels support only equality (`==`) and inequality (`!=`) in `where` guards."
              () ]
      in
      let lit_ds =
        match lhs with
        | Ast.EIdent (lit, _) ->
          check_literal_against_domain reg ~loc ~guard_text ~expected_dim:dr ~ctx_desc:rdesc lit
        | Ast.EIndex (tb, _, _) ->
          [ level_consumer_error ~loc
              ~message:
                (Printf.sprintf
                   "%s compares '%s[...]' (not a `level(...)` table) with level(%s)"
                   guard_text tb (Domain_registry.find_by_id reg dr).name)
              () ]
        | _ -> []
      in
      base_ds @ op_ds @ lit_ds
    | None, None ->
      (* Neither side is a binder or level(D) lookup. If both are bare
         identifiers that exist in dimensions (not unknown idents caught by
         E217), reject as an ambiguous untyped level comparison. *)
      (match lhs, rhs_e with
       | Ast.EIdent (a, _), Ast.EIdent (b, _) ->
         let a_is_comp = match lookup_binder env a with Some { kind = BK_comp; _ } -> true | _ -> false in
         let b_is_comp = match lookup_binder env b with Some { kind = BK_comp; _ } -> true | _ -> false in
         if a_is_comp || b_is_comp then []
         else if Domain_registry.domains_containing_level reg a <> []
                 && Domain_registry.domains_containing_level reg b <> [] then
           [ level_consumer_error ~loc
               ~message:
                 (Printf.sprintf
                    "%s is ambiguous: neither '%s' nor '%s' establishes a dimension"
                    guard_text a b)
               ~detail:"a level comparison requires at least one binder or `level(D)` lookup to establish which dimension is being compared."
               () ]
         else []
       | _ -> base_ds)

let rec check_guard ?(level_table = fun _ -> None) reg env ~loc ~table_axes = function
  | Ast.GEq (a, b) ->
    check_level_cmp ~level_table reg env ~loc ~op:Ast.REq
      (Ast.EIdent (a, Ast.dummy_loc)) (Ast.GoExpr (Ast.EIdent (b, Ast.dummy_loc)))
  | Ast.GNeq (a, b) ->
    check_level_cmp ~level_table reg env ~loc ~op:Ast.RNe
      (Ast.EIdent (a, Ast.dummy_loc)) (Ast.GoExpr (Ast.EIdent (b, Ast.dummy_loc)))
  | Ast.GTab (tname, idxs, op, operand) ->
    let items = List.map (fun s -> Ast.IPosn (Ast.EIdent (s, Ast.dummy_loc))) idxs in
    if level_table tname <> None then
      check_level_cmp ~level_table reg env ~loc ~op
        (Ast.EIndex (tname, items, Ast.dummy_loc)) operand
    else
      (match table_axes tname with
       | None -> []
       | Some axes ->
         check_reference ~level_table reg env ~loc ~base:tname ~axes ~items)
  | Ast.GCmp (lhs, op, rhs) ->
    (match lhs with
     | Ast.EIndex (tname, items, _) when level_table tname = None ->
       (* Numeric table comparison (e.g. distance[src = p, dst = q] < 50) or
          invalid non-table lookup in guard. *)
       (match table_axes tname with
        | Some axes ->
          let ref_ds = check_reference ~level_table reg env ~loc ~base:tname ~axes ~items in
          (match rhs with
           | Ast.GoNum _ -> ref_ds
           | Ast.GoName _ | Ast.GoExpr _ ->
             (* Dynamic/symbolic RHS on a numeric table cell: check if RHS is a
                level expr or leave to eval_guard E284. *)
             ref_ds)
        | None ->
          (* Neither a level table nor a numeric table (e.g., compartment or
             parameter in a where guard): refuse statically with E431. *)
          [ level_consumer_error ~loc
              ~message:
                (Printf.sprintf
                   "where guard cannot index '%s': only declared tables (constant numeric or `level(D)`) may be indexed in a static `where` predicate"
                   tname)
              ~detail:"parameters, compartments, and dynamic expressions cannot appear in a compile-time `where` guard."
              () ])
     | _ ->
       check_level_cmp ~level_table reg env ~loc ~op lhs rhs)
  | Ast.GAnd (g1, g2) | Ast.GOr (g1, g2) ->
    check_guard ~level_table reg env ~loc ~table_axes g1
    @ check_guard ~level_table reg env ~loc ~table_axes g2
