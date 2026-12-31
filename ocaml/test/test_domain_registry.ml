(* Unit tests for [Domain_registry]: nominal domain identity, level lookup,
   axis resolution, and the checked [as_ordered] / [adjacent_pairs] boundary. *)

let empty_loc = Diagnostics.no_loc

let register_ok reg ~name ~levels ~ordering ~source =
  match Domain_registry.register reg ~name ~levels ~ordering ~source ~loc:empty_loc with
  | Ok pair -> pair
  | Error (`Duplicate _) ->
    Alcotest.failf "unexpected duplicate registration of '%s'" name

let test_nominal_identity_and_lookup () =
  let reg = Domain_registry.empty in
  let age_id, reg =
    register_ok reg ~name:"age" ~levels:["low"; "high"]
      ~ordering:(Domain_registry.Ordered Domain_registry.Declared)
      ~source:Domain_registry.Src_inline
  in
  let risk_id, reg =
    register_ok reg ~name:"risk" ~levels:["low"; "high"]
      ~ordering:(Domain_registry.Ordered Domain_registry.Declared)
      ~source:Domain_registry.Src_inline
  in
  Alcotest.(check bool) "distinct dimensions get distinct Domain_id" false
    (Domain_registry.Domain_id.equal age_id risk_id);
  Alcotest.(check bool) "same dimension equals itself" true
    (Domain_registry.Domain_id.equal age_id age_id);
  Alcotest.(check bool) "shared labels detected" true
    (Domain_registry.shares_labels reg age_id risk_id);
  Alcotest.(check (list string)) "declaration order preserved" ["age"; "risk"]
    (Domain_registry.names reg);
  (match Domain_registry.register reg ~name:"age" ~levels:["x"]
           ~ordering:(Domain_registry.Ordered Domain_registry.Declared)
           ~source:Domain_registry.Src_inline ~loc:empty_loc with
   | Error (`Duplicate info) ->
     Alcotest.(check string) "duplicate reports existing domain" "age" info.name
   | Ok _ -> Alcotest.fail "duplicate dimension registration should fail");
  (match Domain_registry.lookup_level reg age_id "high" with
   | Some v ->
     Alcotest.(check bool) "lookup carries age_id" true
       (Domain_registry.Domain_id.equal v.domain age_id);
     Alcotest.(check int) "ordinal matches position" 1 v.ordinal;
     Alcotest.(check string) "roundtrip label" "high"
       (Domain_registry.level_label reg v)
   | None -> Alcotest.fail "expected level 'high' in age");
  Alcotest.(check bool) "unknown level returns None" true
    (Domain_registry.lookup_level reg age_id "missing" = None);
  Alcotest.(check (option (list string))) "undeclared dim is None" None
    (Domain_registry.level_names_opt reg "nosuch")

let test_ordered_domain_and_adjacent_pairs () =
  let reg = Domain_registry.empty in
  let cohort_id, reg =
    register_ok reg ~name:"cohort" ~levels:["k00"; "k01"; "k02"]
      ~ordering:(Domain_registry.Ordered Domain_registry.Declared)
      ~source:Domain_registry.Src_inline
  in
  let single_id, reg =
    register_ok reg ~name:"one" ~levels:["only"]
      ~ordering:(Domain_registry.Ordered Domain_registry.Declared)
      ~source:Domain_registry.Src_inline
  in
  let keyed_id, reg =
    register_ok reg ~name:"band" ~levels:["infant"; "child"; "adult"]
      ~ordering:(Domain_registry.Ordered (Domain_registry.By_key "ordinal"))
      ~source:(Domain_registry.Src_file
                 { path = "cohorts.tsv"; column = "band"; order_by = Some "ordinal" })
  in
  let unordered_id, reg =
    register_ok reg ~name:"patch" ~levels:["north"; "south"]
      ~ordering:Domain_registry.Unordered
      ~source:(Domain_registry.Src_file
                 { path = "patches.tsv"; column = "patch"; order_by = None })
  in
  (* Declared ordered domain *)
  (match Domain_registry.as_ordered reg cohort_id ~use:empty_loc
           ~use_construct:"consecutive(cohort)" with
   | Ok od ->
     let pairs =
       Domain_registry.adjacent_pairs od
       |> List.map (fun (a, b) ->
            (Domain_registry.level_label reg a, Domain_registry.level_label reg b))
     in
     Alcotest.(check (list (pair string string))) "adjacent pairs in order"
       [("k00", "k01"); ("k01", "k02")] pairs;
     Alcotest.(check bool) "ordered source is Declared" true
       (Domain_registry.ordered_source od = Domain_registry.Declared)
   | Error d -> Alcotest.failf "expected ordered domain, got %s" d.message);
  (* Single-level ordered domain yields no pairs *)
  (match Domain_registry.as_ordered reg single_id ~use:empty_loc
           ~use_construct:"consecutive(one)" with
   | Ok od ->
     Alcotest.(check int) "single level has 0 adjacent pairs" 0
       (List.length (Domain_registry.adjacent_pairs od))
   | Error d -> Alcotest.failf "unexpected error: %s" d.message);
  (* By_key ordered domain *)
  (match Domain_registry.as_ordered reg keyed_id ~use:empty_loc
           ~use_construct:"advance(band)" with
   | Ok od ->
     Alcotest.(check bool) "ordered source is By_key" true
       (Domain_registry.ordered_source od = Domain_registry.By_key "ordinal")
   | Error d -> Alcotest.failf "expected keyed ordered domain, got %s" d.message);
  (* Unordered domain is refused with E399 *)
  (match Domain_registry.as_ordered reg unordered_id ~use:empty_loc
           ~use_construct:"advance(patch)" with
   | Ok _ -> Alcotest.fail "unordered domain must fail as_ordered"
   | Error d ->
     Alcotest.(check string) "code is E399" "E399" d.code;
     Alcotest.(check bool) "message names construct" true
       (String.length d.message > 0 && String.starts_with ~prefix:"advance(patch)" d.message);
     let detail = Option.value ~default:"" d.detail in
     Alcotest.(check bool) "detail names file" true
       (String.length detail > 0 && String.starts_with ~prefix:"patch comes from read(\"patches.tsv\"" detail))

let test_symbolic_range_expansion () =
  (match Domain_registry.expand_symbolic_range ~lo:"k00" ~hi:"k03" with
   | Ok ls ->
     Alcotest.(check (list string)) "zero-padded k00..k03"
       [ "k00"; "k01"; "k02"; "k03" ] ls
   | Error (m, _) -> Alcotest.fail m);
  (match Domain_registry.expand_symbolic_range ~lo:"a8" ~hi:"a12" with
   | Ok ls ->
     Alcotest.(check (list string)) "unpadded a8..a12"
       [ "a8"; "a9"; "a10"; "a11"; "a12" ] ls
   | Error (m, _) -> Alcotest.fail m);
  (match Domain_registry.expand_symbolic_range ~lo:"k05" ~hi:"k05" with
   | Ok ls ->
     Alcotest.(check (list string)) "equal endpoints k05..k05" [ "k05" ] ls
   | Error (m, _) -> Alcotest.fail m);
  (match Domain_registry.expand_symbolic_range ~lo:"a01" ~hi:"a9" with
   | Ok _ -> Alcotest.fail "a01..a9 must fail width check"
   | Error (_, Some h) ->
     Alcotest.(check bool) "hint suggests a01..a09" true
       (String.length h > 0)
   | Error (_, None) -> Alcotest.fail "expected hint for a01..a09");
  (match Domain_registry.expand_symbolic_range ~lo:"k10" ~hi:"k01" with
   | Ok _ -> Alcotest.fail "descending must fail"
   | Error _ -> ());
  (match Domain_registry.expand_symbolic_range ~lo:"k00" ~hi:"k9999999999999" with
   | Ok _ -> Alcotest.fail "overflow must fail before allocation"
   | Error _ -> ())

let test_resolve_axes () =
  let reg = Domain_registry.empty in
  let age_id, reg =
    register_ok reg ~name:"age" ~levels:["child"; "adult"]
      ~ordering:(Domain_registry.Ordered Domain_registry.Declared)
      ~source:Domain_registry.Src_inline
  in
  (match Domain_registry.resolve_axes reg [("src", "age"); ("dst", "age")] with
   | Ok [a; b] ->
     Alcotest.(check string) "first label" "src" a.label;
     Alcotest.(check string) "second label" "dst" b.label;
     Alcotest.(check bool) "both share age_id" true
       (Domain_registry.Domain_id.equal a.domain age_id
        && Domain_registry.Domain_id.equal b.domain age_id)
   | _ -> Alcotest.fail "expected two resolved axes");
  (match Domain_registry.resolve_axes reg [("x", "unknown")] with
   | Error d -> Alcotest.(check string) "undeclared dim reported" "unknown" d
   | Ok _ -> Alcotest.fail "expected undeclared dimension error")

(* A table over 2 x 3 x 2 levels: the last axis varies fastest, and
   [cell_offset] and [cell_at] are inverse on every cell. *)
let test_row_major_cells () =
  let add reg (name, levels) =
    snd (register_ok reg ~name ~levels
           ~ordering:(Domain_registry.Ordered Domain_registry.Declared)
           ~source:Domain_registry.Src_inline) in
  let reg = List.fold_left add Domain_registry.empty
      [ ("a", ["a0"; "a1"]); ("b", ["b0"; "b1"; "b2"]); ("c", ["c0"; "c1"]) ] in
  let axes = match Domain_registry.resolve_dim_axes reg ["a"; "b"; "c"] with
    | Ok axes -> axes | Error d -> Alcotest.failf "undeclared '%s'" d in
  Alcotest.(check int) "cells" 12 (Domain_registry.cell_count reg axes);
  let labels k =
    List.map (Domain_registry.level_label reg) (Domain_registry.cell_at reg axes k) in
  Alcotest.(check (list (list string))) "the last axis varies fastest"
    [ ["a0"; "b0"; "c0"]; ["a0"; "b0"; "c1"]; ["a0"; "b1"; "c0"]; ["a1"; "b0"; "c0"] ]
    (List.map labels [0; 1; 2; 6]);
  for k = 0 to 11 do
    Alcotest.(check int) "offset of the cell at k" k
      (Domain_registry.cell_offset reg (Domain_registry.cell_at reg axes k))
  done;
  match Domain_registry.cell_at reg axes 12 with
  | _ -> Alcotest.fail "a position past the last cell has a level"
  | exception Invalid_argument _ -> ()

let () =
  Alcotest.run "domain_registry" [
    "nominal", [
      Alcotest.test_case "distinct ids, duplicates, lookup" `Quick test_nominal_identity_and_lookup;
      Alcotest.test_case "resolve_axes" `Quick test_resolve_axes;
      Alcotest.test_case "row-major cells" `Quick test_row_major_cells;
    ];
    "ordering", [
      Alcotest.test_case "as_ordered and adjacent_pairs" `Quick test_ordered_domain_and_adjacent_pairs;
      Alcotest.test_case "symbolic range expansion" `Quick test_symbolic_range_expansion;
    ];
  ]
