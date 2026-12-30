module Domain_id = struct
  type t = int

  let equal = Int.equal
  let compare = Int.compare
  let to_int id = id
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
  levels : string array;
  ordering : ordering;
  source : level_source;
  loc : Diagnostics.loc;
}

type ordered_domain = {
  od_info : domain_info;
  od_source : order_source option;
}

module StringMap = Map.Make (String)
module IntMap = Map.Make (Int)

type t = {
  by_name : domain_info StringMap.t;
  by_id : domain_info IntMap.t;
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
  | Some existing -> Error (`Duplicate existing)
  | None ->
    let id = reg.next_id in
    let info = {
      id;
      name;
      levels = Array.of_list levels;
      ordering;
      source;
      loc;
    } in
    let reg' = {
      by_name = StringMap.add name info reg.by_name;
      by_id = IntMap.add id info reg.by_id;
      order_rev = id :: reg.order_rev;
      next_id = id + 1;
    } in
    Ok (id, reg')

let find_by_name reg name = StringMap.find_opt name reg.by_name

let find_by_id reg id =
  match IntMap.find_opt id reg.by_id with
  | Some info -> info
  | None -> invalid_arg (Printf.sprintf "Domain_registry.find_by_id: unknown id %d" id)

let mem_name reg name = StringMap.mem name reg.by_name

let all reg =
  List.rev_map (fun id -> IntMap.find id reg.by_id) reg.order_rev

let names reg =
  List.rev_map (fun id -> (IntMap.find id reg.by_id).name) reg.order_rev

let level_names_opt reg name =
  Option.map (fun info -> Array.to_list info.levels) (find_by_name reg name)

let level_names reg id =
  Array.to_list (find_by_id reg id).levels

let level_count reg id =
  Array.length (find_by_id reg id).levels

let level_label reg (v : index_val) =
  let info = find_by_id reg v.domain in
  if v.ordinal < 0 || v.ordinal >= Array.length info.levels then
    invalid_arg
      (Printf.sprintf "Domain_registry.level_label: ordinal %d out of range for '%s'"
         v.ordinal info.name);
  info.levels.(v.ordinal)

let lookup_level reg id label =
  let info = find_by_id reg id in
  let n = Array.length info.levels in
  let rec scan i =
    if i >= n then None
    else if String.equal info.levels.(i) label then
      Some { domain = id; ordinal = i }
    else scan (i + 1)
  in
  scan 0

let all_level_names reg =
  List.concat_map (fun info -> Array.to_list info.levels) (all reg)

let domains_containing_level reg label =
  List.filter (fun info -> Array.exists (String.equal label) info.levels) (all reg)

let shares_labels reg a b =
  let ia = find_by_id reg a in
  let ib = find_by_id reg b in
  Array.exists (fun l -> Array.exists (String.equal l) ib.levels) ia.levels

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

let as_ordered ?(allow_unordered = false) reg id ~use ~use_construct =
  let info = find_by_id reg id in
  match info.ordering with
  | Ordered src -> Ok { od_info = info; od_source = Some src }
  | Unordered when allow_unordered -> Ok { od_info = info; od_source = None }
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
  let id = od.od_info.id in
  let n = Array.length od.od_info.levels in
  if n < 2 then []
  else
    List.init (n - 1) (fun i ->
      ({ domain = id; ordinal = i }, { domain = id; ordinal = i + 1 }))

let ordered_id od = od.od_info.id
let ordered_source od = od.od_source
