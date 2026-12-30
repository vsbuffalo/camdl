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

let migration_hint ~exp_name ~act_name =
  Printf.sprintf
    "use a binder of dimension '%s', explicit per-level references, or a \
     membership table linking '%s' to '%s' — see `camdl docs language-changes`"
    exp_name act_name exp_name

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

let check_slot reg env ~loc ~ref_text ~(axis : Domain_registry.axis) (e : Ast.expr) =
  match e with
  | Ast.EIdent (ident, _) ->
    (match lookup_binder env ident with
     | Some entry -> mismatch_diag reg ~loc ~ref_text ~axis entry
     | None -> None)
  | _ -> None

let check_reference reg env ~loc ~base ~(axes : Domain_registry.axis list)
    ~(items : Ast.index_item list) : Diagnostics.diagnostic list =
  if axes = [] || items = [] then []
  else
    let ref_text = format_ref base items in
    let has_named =
      List.exists (function Ast.INamed _ -> true | Ast.IPosn _ | Ast.IStage _ -> false) items
    in
    let has_posn =
      List.exists (function Ast.IPosn _ -> true | Ast.INamed _ | Ast.IStage _ -> false) items
    in
    if has_named && has_posn then
      (* Mixed positional and named indices are refused with E326. *)
      []
    else if has_named then
      List.filter_map
        (function
          | Ast.INamed (lbl, e) ->
            (match List.find_opt (fun (a : Domain_registry.axis) -> String.equal a.label lbl) axes with
             | Some axis -> check_slot reg env ~loc ~ref_text ~axis e
             | None -> None)
          | Ast.IPosn _ | Ast.IStage _ -> None)
        items
    else
      let rec pair_pos acc ax_list it_list =
        match ax_list, it_list with
        | axis :: ax_rest, Ast.IPosn e :: it_rest ->
          let acc =
            match check_slot reg env ~loc ~ref_text ~axis e with
            | Some d -> d :: acc
            | None -> acc
          in
          pair_pos acc ax_rest it_rest
        | _ :: ax_rest, _ :: it_rest -> pair_pos acc ax_rest it_rest
        | [], _ | _, [] -> List.rev acc
      in
      pair_pos [] axes items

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

let check_guard_eq reg env ~loc ~op a b : Diagnostics.diagnostic list =
  let guard_text = Printf.sprintf "where %s %s %s" a op b in
  match lookup_binder env a, lookup_binder env b with
  | Some ea, Some eb ->
    (match ea.kind, eb.kind with
     | BK_domain da, BK_domain db when not (Domain_registry.Domain_id.equal da db) ->
       let ia = Domain_registry.find_by_id reg da in
       let ib = Domain_registry.find_by_id reg db in
       let shared_note =
         if Domain_registry.shares_labels reg da db then
           " The dimensions share labels."
         else ""
       in
       [ Diagnostics.mk_error
           ~code:"E398"
           ~loc
           ~message:
             (Printf.sprintf
                "%s compares '%s' (level(%s)) with '%s' (level(%s))"
                guard_text a ia.name b ib.name)
           ~detail:
             (Printf.sprintf "'%s' was bound by \"%s\" and '%s' by \"%s\".%s"
                a ea.source_text b eb.source_text shared_note)
           ~hint:(migration_hint ~exp_name:ia.name ~act_name:ib.name)
           () ]
     | _ -> [])
  | Some e, None ->
    (match e.kind with
     | BK_domain d ->
       let info = Domain_registry.find_by_id reg d in
       if Domain_registry.lookup_level reg d b <> None then []
       else
         (match Domain_registry.domains_containing_level reg b with
          | [] -> [] (* unknown identifier is reported by check_guard_compile_time as E217 *)
          | other :: _ ->
            [ Diagnostics.mk_error
                ~code:"E398"
                ~loc
                ~message:
                  (Printf.sprintf
                     "%s compares '%s' (level(%s)) with '%s', which is a level of '%s', not '%s'"
                     guard_text a info.name b other.name info.name)
                ~detail:
                  (Printf.sprintf "'%s' was bound by \"%s\"." a e.source_text)
                ~hint:
                  (Printf.sprintf "valid levels of '%s': %s" info.name
                     (String.concat ", " (Array.to_list info.levels)))
                () ])
     | BK_comp -> [])
  | None, Some e ->
    (match e.kind with
     | BK_domain d ->
       let info = Domain_registry.find_by_id reg d in
       if Domain_registry.lookup_level reg d a <> None then []
       else
         (match Domain_registry.domains_containing_level reg a with
          | [] -> []
          | other :: _ ->
            [ Diagnostics.mk_error
                ~code:"E398"
                ~loc
                ~message:
                  (Printf.sprintf
                     "%s compares '%s' (a level of '%s') with '%s' (level(%s))"
                     guard_text a other.name b info.name)
                ~detail:
                  (Printf.sprintf "'%s' was bound by \"%s\"." b e.source_text)
                ~hint:
                  (Printf.sprintf "valid levels of '%s': %s" info.name
                     (String.concat ", " (Array.to_list info.levels)))
                () ])
     | BK_comp -> [])
  | None, None -> []

let rec check_guard reg env ~loc ~table_axes = function
  | Ast.GEq (a, b) -> check_guard_eq reg env ~loc ~op:"==" a b
  | Ast.GNeq (a, b) -> check_guard_eq reg env ~loc ~op:"!=" a b
  | Ast.GTab (tname, idxs, _, _) ->
    (match table_axes tname with
     | None -> []
     | Some axes ->
       let items = List.map (fun s -> Ast.IPosn (Ast.EIdent (s, Ast.dummy_loc))) idxs in
       check_reference reg env ~loc ~base:tname ~axes ~items)
  | Ast.GAnd (g1, g2) | Ast.GOr (g1, g2) ->
    check_guard reg env ~loc ~table_axes g1
    @ check_guard reg env ~loc ~table_axes g2
