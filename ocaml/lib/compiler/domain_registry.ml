module Domain_id = struct
  type t = int

  let equal = Int.equal
end

type index_val = {
  domain : Domain_id.t;
  ordinal : int;
}

type axis = {
  label : string;
  domain : Domain_id.t;
}

type order_source =
  | Declared
  | By_key of string

type ordering =
  | Ordered of order_source
  | Unordered

type level_source =
  | Src_inline
  | Src_range
  | Src_file of { path : string; column : string; order_by : string option }
  | Src_synthesized_stage

type domain_info = {
  id : Domain_id.t;
  name : string;
  ordering : ordering;
  source : level_source;
  loc : Diagnostics.loc;
}

type entry = {
  info : domain_info;
  levels : string array;
}

type ordered_domain = {
  od_entry : entry;
  od_source : order_source;
}

module StringMap = Map.Make (String)
module IntMap = Map.Make (Int)

type t = {
  by_name : entry StringMap.t;
  by_id : entry IntMap.t;
  order_rev : Domain_id.t list;
  next_id : int;
}

let empty = {
  by_name = StringMap.empty;
  by_id = IntMap.empty;
  order_rev = [];
  next_id = 0;
}

let register reg ~name ~levels ~ordering ~source ~loc =
  match StringMap.find_opt name reg.by_name with
  | Some existing -> Error (`Duplicate existing.info)
  | None ->
    let id = reg.next_id in
    let info = {
      id;
      name;
      ordering;
      source;
      loc;
    } in
    let ent = { info; levels = Array.of_list levels } in
    let reg' = {
      by_name = StringMap.add name ent reg.by_name;
      by_id = IntMap.add id ent reg.by_id;
      order_rev = id :: reg.order_rev;
      next_id = id + 1;
    } in
    Ok (id, reg')

let find_entry_by_id reg id =
  match IntMap.find_opt id reg.by_id with
  | Some ent -> ent
  | None -> invalid_arg (Printf.sprintf "Domain_registry.find_by_id: unknown id %d" id)

let find_by_name reg name =
  Option.map (fun e -> e.info) (StringMap.find_opt name reg.by_name)

let find_by_id reg id = (find_entry_by_id reg id).info

let mem_name reg name = StringMap.mem name reg.by_name

let all reg =
  List.rev_map (fun id -> (IntMap.find id reg.by_id).info) reg.order_rev

let names reg =
  List.rev_map (fun id -> (IntMap.find id reg.by_id).info.name) reg.order_rev

let level_names reg id =
  Array.to_list (find_entry_by_id reg id).levels

let level_names_opt reg name =
  Option.map (fun e -> Array.to_list e.levels) (StringMap.find_opt name reg.by_name)

let level_count reg id =
  Array.length (find_entry_by_id reg id).levels

let level_at reg id idx =
  let arr = (find_entry_by_id reg id).levels in
  if idx >= 0 && idx < Array.length arr then Some arr.(idx) else None

let level_label reg (v : index_val) =
  let ent = find_entry_by_id reg v.domain in
  if v.ordinal < 0 || v.ordinal >= Array.length ent.levels then
    invalid_arg
      (Printf.sprintf "Domain_registry.level_label: ordinal %d out of range for '%s'"
         v.ordinal ent.info.name);
  ent.levels.(v.ordinal)

let axis_sizes reg axes = List.map (fun (a : axis) -> level_count reg a.domain) axes

let cell_count reg axes = Row_major.cell_count (axis_sizes reg axes)

let cell_offset reg vs =
  Row_major.offset
    (List.map (fun (v : index_val) -> (level_count reg v.domain, v.ordinal)) vs)

let cell_at reg axes offset =
  if offset < 0 || offset >= cell_count reg axes then
    invalid_arg (Printf.sprintf "Domain_registry.cell_at: no cell at %d" offset);
  List.map2 (fun (a : axis) ordinal -> { domain = a.domain; ordinal })
    axes (Row_major.indices (axis_sizes reg axes) offset)

let lookup_level reg id label =
  let arr = (find_entry_by_id reg id).levels in
  let n = Array.length arr in
  let rec scan i =
    if i >= n then None
    else if String.equal arr.(i) label then
      Some { domain = id; ordinal = i }
    else scan (i + 1)
  in
  scan 0

let all_level_names reg =
  List.concat_map (fun info -> level_names reg info.id) (all reg)

let domains_containing_level reg label =
  List.filter (fun info -> lookup_level reg info.id label <> None) (all reg)

let shares_labels reg a b =
  let ea = find_entry_by_id reg a in
  let eb = find_entry_by_id reg b in
  Array.exists (fun l -> Array.exists (String.equal l) eb.levels) ea.levels

let resolve_axes reg pairs =
  let rec go acc = function
    | [] -> Ok (List.rev acc)
    | (label, dim_name) :: rest ->
      (match find_by_name reg dim_name with
       | Some info -> go ({ label; domain = info.id } :: acc) rest
       | None -> Error dim_name)
  in
  go [] pairs

let resolve_dim_axes reg dims =
  resolve_axes reg (List.map (fun d -> (d, d)) dims)

let as_ordered reg id ~use ~use_construct =
  let ent = find_entry_by_id reg id in
  let info = ent.info in
  match info.ordering with
  | Ordered src -> Ok { od_entry = ent; od_source = src }
  | Unordered ->
    let detail =
      match info.source with
      | Src_file { path; column; _ } ->
        Printf.sprintf "%s comes from read(%S, column = %S) without an order key."
          info.name path column
      | Src_inline | Src_range | Src_synthesized_stage ->
        Printf.sprintf "%s has no declared level order." info.name
    in
    Error
      (Diagnostics.mk_error
         ~code:"E399"
         ~loc:use
         ~message:(Printf.sprintf "%s requires an ordered dimension" use_construct)
         ~detail
         ~hint:"Add order_by = \"<column>\" naming a numeric column with a \
                distinct value per level, or list the levels inline."
         ())

let adjacent_pairs od =
  let id = od.od_entry.info.id in
  let n = Array.length od.od_entry.levels in
  if n < 2 then []
  else
    List.init (n - 1) (fun i ->
      ({ domain = id; ordinal = i }, { domain = id; ordinal = i + 1 }))

let ordered_source od = od.od_source

let no_adjacent_levels_error reg id ~use ~use_construct =
  Diagnostics.mk_error
    ~code:"E399"
    ~loc:use
    ~message:(Printf.sprintf
      "%s needs at least two levels, but '%s' has %d"
      use_construct (find_by_id reg id).name (level_count reg id))
    ~hint:"add a level to the dimension, or drop the pair binder"
    ()

let max_symbolic_range_levels = 10_000

let is_ascii_digit c = c >= '0' && c <= '9'

let split_trailing_digits s =
  let n = String.length s in
  let rec scan i =
    if i > 0 && is_ascii_digit s.[i - 1] then scan (i - 1) else i
  in
  let cut = scan n in
  (String.sub s 0 cut, String.sub s cut (n - cut))

let has_leading_zero digits =
  String.length digits > 1 && digits.[0] = '0'

let expand_symbolic_range ~lo ~hi =
  let p_lo, d_lo = split_trailing_digits lo in
  let p_hi, d_hi = split_trailing_digits hi in
  if d_lo = "" || d_hi = "" then
    Error
      ( Printf.sprintf
          "symbolic range '%s..%s' requires endpoints ending in decimal digits"
          lo hi,
        Some "example: [k00..k44, adult] or [a8..a12]" )
  else if p_lo = "" || p_hi = "" then
    Error
      ( Printf.sprintf
          "symbolic range '%s..%s' requires a nonempty symbolic prefix"
          lo hi,
        Some "write a letter prefix before the digits, e.g. [k00..k44]" )
  else if not (String.equal p_lo p_hi) then
    Error
      ( Printf.sprintf
          "symbolic range '%s..%s' has mismatched prefixes ('%s' vs '%s')"
          lo hi p_lo p_hi,
        Some "both endpoints of a symbolic range must share the same prefix" )
  else
    let w_lo = String.length d_lo in
    let w_hi = String.length d_hi in
    let padded = has_leading_zero d_lo || has_leading_zero d_hi in
    if padded && w_lo <> w_hi then begin
      let target_w = max w_lo w_hi in
      let hint =
        match Int64.of_string_opt d_lo, Int64.of_string_opt d_hi with
        | Some n_lo, Some n_hi ->
          Some
            (Printf.sprintf "use equal zero-padded widths: %s%0*Ld..%s%0*Ld"
               p_lo target_w n_lo p_hi target_w n_hi)
        | _ ->
          Some "when either endpoint has leading zeros, both endpoints must have equal digit widths"
      in
      Error
        ( Printf.sprintf
            "symbolic range '%s..%s' mixes zero-padded and unpadded widths (%d vs %d digits)"
            lo hi w_lo w_hi,
          hint )
    end else if w_lo > 12 || w_hi > 12 then
      Error
        ( Printf.sprintf
            "symbolic range '%s..%s' numeric suffix is too large (overflow guard)"
            lo hi,
          Some (Printf.sprintf "ranges are limited to at most %d levels" max_symbolic_range_levels) )
    else
      match Int64.of_string_opt d_lo, Int64.of_string_opt d_hi with
      | None, _ | _, None ->
        Error
          ( Printf.sprintf "symbolic range '%s..%s' has invalid numeric bounds" lo hi,
            None )
      | Some n_lo, Some n_hi ->
        if n_hi < n_lo then
          Error
            ( Printf.sprintf
                "symbolic range '%s..%s' has descending bounds (%Ld > %Ld)"
                lo hi n_lo n_hi,
              Some (Printf.sprintf "write ascending bounds, e.g. %s..%s" hi lo) )
        else
          let count = Int64.add (Int64.sub n_hi n_lo) 1L in
          if count > Int64.of_int max_symbolic_range_levels then
            Error
              ( Printf.sprintf
                  "symbolic range '%s..%s' would expand to %Ld levels, exceeding the limit of %d"
                  lo hi count max_symbolic_range_levels,
                Some "use a smaller range or load levels from a file with read(..., order_by = \"...\")" )
          else
            let n = Int64.to_int count in
            let lo_i = Int64.to_int n_lo in
            let levels =
              List.init n (fun i ->
                let k = lo_i + i in
                if padded then Printf.sprintf "%s%0*d" p_lo w_lo k
                else Printf.sprintf "%s%d" p_lo k)
            in
            Ok levels

let expand_dim_items_best_effort items =
  List.concat_map (function
    | Ast.DItemLevel (s, _) -> [ s ]
    | Ast.DItemRange (lo, hi, _) ->
      (match expand_symbolic_range ~lo ~hi with
       | Ok ls -> ls
       | Error _ -> [ lo; hi ])
  ) items
