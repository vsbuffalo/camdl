(* Milestone B: Ordered symbolic dimensions — symbolic ranges ([k00..k44, adult]),
   read(..., column = "...", order_by = "...") ordering & validation, and hard
   E399 refusal for consecutive(D) over unordered file-read dimensions while
   preserving first-occurrence order for ordinary unordered iteration. *)

let with_temp_dir f =
  let base = Filename.get_temp_dir_name () in
  let dir = Filename.concat base (Printf.sprintf "camdl_b_test_%d_%d" (Unix.getpid ()) (Random.int 1_000_000)) in
  Unix.mkdir dir 0o700;
  Fun.protect
    ~finally:(fun () ->
      let entries = Sys.readdir dir in
      Array.iter (fun e -> try Sys.remove (Filename.concat dir e) with _ -> ()) entries;
      try Unix.rmdir dir with _ -> ())
    (fun () -> f dir)

let write_file path content =
  let oc = open_out path in
  Fun.protect ~finally:(fun () -> close_out oc) (fun () -> output_string oc content)

let compile_in_dir ~dir src =
  let model_path = Filename.concat dir "model.camdl" in
  write_file model_path src;
  let out = Compiler.compile_outcome ~filename:model_path src in
  let errs =
    List.filter (fun (d : Diagnostics.diagnostic) -> d.severity = Diagnostics.Error) out.diagnostics
  in
  let warns =
    List.filter (fun (d : Diagnostics.diagnostic) -> d.severity = Diagnostics.Warning) out.diagnostics
  in
  match out.value with
  | Some d when errs = [] -> Ok (d, warns)
  | _ -> Error errs

let compile_mem src =
  let out = Compiler.compile_outcome ~filename:"test_ordered_dims.camdl" src in
  let errs =
    List.filter (fun (d : Diagnostics.diagnostic) -> d.severity = Diagnostics.Error) out.diagnostics
  in
  match out.value with
  | Some d when errs = [] -> Ok d
  | _ -> Error errs

let expect_error_code ~code ~label = function
  | Ok _ -> Alcotest.failf "%s: expected error %s, but compiled cleanly" label code
  | Error diags ->
    let codes = List.map (fun (d : Diagnostics.diagnostic) -> d.code) diags in
    if not (List.mem code codes) then
      Alcotest.failf "%s: expected %s, got [%s]\n%s" label code
        (String.concat ", " codes)
        (String.concat "\n"
           (List.map (fun (d : Diagnostics.diagnostic) ->
              Printf.sprintf "%s: %s (detail=%s hint=%s)" d.code d.message
                (Option.value ~default:"" d.detail)
                (Option.value ~default:"" d.hint)) diags))

let expect_error_with_parts ~code ~label ~parts = function
  | Ok _ -> Alcotest.failf "%s: expected error %s, but compiled cleanly" label code
  | Error diags ->
    let matching = List.filter (fun (d : Diagnostics.diagnostic) -> d.code = code) diags in
    if matching = [] then
      Alcotest.failf "%s: expected %s, got [%s]" label code
        (String.concat ", " (List.map (fun (d : Diagnostics.diagnostic) -> d.code) diags));
    let combined =
      String.concat "\n"
        (List.map (fun (d : Diagnostics.diagnostic) ->
           String.concat " "
             [ d.message; Option.value ~default:"" d.detail; Option.value ~default:"" d.hint ])
           matching)
    in
    let has_sub hay needle =
      let hl = String.length hay and nl = String.length needle in
      let rec loop i =
        if i + nl > hl then false
        else if String.sub hay i nl = needle then true
        else loop (i + 1)
      in
      loop 0
    in
    List.iter (fun p ->
      if not (has_sub combined p) then
        Alcotest.failf "%s: %s missing %S in:\n%s" label code p combined
    ) parts

let model_json (d : Compiler.compile_detail) =
  Yojson.Safe.to_string (Serde.model_to_json d.model)

let test_symbolic_ranges_valid () =
  (* [k00..k03, adult] produces the exact same compiled IR as [k00, k01, k02, k03, adult] *)
  let mk dim_rhs = Printf.sprintf {|
time_unit = 'days
dimensions { cohort = %s }
compartments { S, I }
stratify(by = cohort)
parameters {
  beta  : rate in [0.01, 1.0]
  alpha : rate in [0.01, 1.0]
}
transitions {
  inf[c in cohort] : S[c] --> I[c] @ beta * S[c]
  age[(a, a_next) in consecutive(cohort)] : S[a] --> S[a_next] @ alpha * S[a]
}
init { S[c in cohort] = 100  I[c in cohort] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} dim_rhs in
  let d_explicit =
    match compile_mem (mk "[k00, k01, k02, k03, adult]") with
    | Ok d -> d
    | Error _ -> Alcotest.fail "explicit cohort model failed"
  in
  let d_range =
    match compile_mem (mk "[k00..k03, adult]") with
    | Ok d -> d
    | Error _ -> Alcotest.fail "range cohort model failed"
  in
  Alcotest.(check string) "range IR identical to explicit list"
    (model_json d_explicit) (model_json d_range);

  (* [k00..k44, adult] expands to 46 levels *)
  (match compile_mem (mk "[k00..k44, adult]") with
   | Error _ -> Alcotest.fail "[k00..k44, adult] failed"
   | Ok d ->
     let lvls = Option.value ~default:[] (Expander.dim_values d.ctx "cohort") in
     Alcotest.(check int) "46 levels" 46 (List.length lvls);
     Alcotest.(check string) "first is k00" "k00" (List.hd lvls);
     Alcotest.(check string) "last is adult" "adult" (List.nth lvls 45));

  (* Unpadded a8..a12 -> a8, a9, a10, a11, a12 *)
  (match compile_mem (mk "[a8..a12]") with
   | Error _ -> Alcotest.fail "[a8..a12] failed"
   | Ok d ->
     let lvls = Option.value ~default:[] (Expander.dim_values d.ctx "cohort") in
     Alcotest.(check (list string)) "a8..a12" [ "a8"; "a9"; "a10"; "a11"; "a12" ] lvls);

  (* Equal endpoints k05..k05 -> 1 level (no consecutive transition) *)
  let src_eq = {|
time_unit = 'days
dimensions { cohort = [k05..k05] }
compartments { S, I }
stratify(by = cohort)
parameters { beta : rate in [0.01, 1.0] }
transitions { inf[c in cohort] : S[c] --> I[c] @ beta * S[c] }
init { S[c in cohort] = 100  I[c in cohort] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  (match compile_mem src_eq with
   | Error _ -> Alcotest.fail "[k05..k05] failed"
   | Ok d ->
     let lvls = Option.value ~default:[] (Expander.dim_values d.ctx "cohort") in
     Alcotest.(check (list string)) "equal endpoints" [ "k05" ] lvls)

let test_symbolic_ranges_invalid () =
  let mk rhs = Printf.sprintf {|
time_unit = 'days
dimensions { cohort = %s }
compartments { S, I }
stratify(by = cohort)
parameters { beta : rate in [0.01, 1.0] }
transitions { inf[c in cohort] : S[c] --> I[c] @ beta * S[c] }
init { S[c in cohort] = 100  I[c in cohort] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} rhs in
  expect_error_with_parts ~code:"E428" ~label:"a list inside an unknown function"
    ~parts:[ "unknown dimension source function 'load'"; "read(...)" ]
    (compile_mem (mk {|load([a, b], order_by = "ord")|}));
  expect_error_with_parts ~code:"E428" ~label:"padding mismatch a01..a9"
    ~parts:[ "a01..a09" ] (compile_mem (mk "[a01..a9]"));
  expect_error_with_parts ~code:"E428" ~label:"padding mismatch a1..a09"
    ~parts:[ "a01..a09" ] (compile_mem (mk "[a1..a09]"));
  expect_error_code ~code:"E428" ~label:"descending k10..k01" (compile_mem (mk "[k10..k01]"));
  expect_error_code ~code:"E428" ~label:"mismatched prefix k00..m05" (compile_mem (mk "[k00..m05]"));
  expect_error_code ~code:"E428" ~label:"non-numeric child..adult" (compile_mem (mk "[child..adult]"));
  expect_error_code ~code:"E428" ~label:"overflow guard" (compile_mem (mk "[k00..k9999999999999]"));
  expect_error_code ~code:"E428" ~label:"size cap" (compile_mem (mk "[k0..k20000]"));
  expect_error_code ~code:"E428" ~label:"duplicate in range + literal" (compile_mem (mk "[k00..k03, k02]"));
  expect_error_code ~code:"E428" ~label:"duplicate inline" (compile_mem (mk "[a, b, a]"));
  expect_error_code ~code:"E428" ~label:"order_by inside inline" (compile_mem (mk "[a, b, order_by = \"ord\"]"));
  expect_error_code ~code:"E428" ~label:"order_by on inline call" (compile_mem (mk "[a, b](order_by = \"ord\")"))

let test_file_order_by_valid_and_unordered_preserved () =
  with_temp_dir (fun dir ->
    (* Shuffled file with negative & fractional keys and consistent duplicate row *)
    write_file (Filename.concat dir "cohorts.tsv")
      "cohort\tord\n\
       a10\t2.5\n\
       a2\t-0.5\n\
       a1\t-3.25\n\
       a2\t-0.5\n";
    let src_ordered = {|
time_unit = 'days
dimensions {
  cohort = read("cohorts.tsv", column = "cohort", order_by = "ord")
}
compartments { S, I }
stratify(by = cohort)
parameters {
  beta  : rate in [0.01, 1.0]
  alpha : rate in [0.01, 1.0]
}
transitions {
  inf[c in cohort] : S[c] --> I[c] @ beta * S[c]
  age[(a, a_next) in consecutive(cohort)] : S[a] --> S[a_next] @ alpha * S[a]
}
init { S[c in cohort] = 100  I[c in cohort] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
    (match compile_in_dir ~dir src_ordered with
     | Error diags ->
       Alcotest.failf "ordered file dim failed: %s"
         (String.concat "; " (List.map (fun (d : Diagnostics.diagnostic) -> d.message) diags))
     | Ok (d, warns) ->
       let lvls = Option.value ~default:[] (Expander.dim_values d.ctx "cohort") in
       Alcotest.(check (list string)) "sorted ascending by negative/fractional key"
         [ "a1"; "a2"; "a10" ] lvls;
       let tr_names = List.map (fun (t : Ir.transition) -> t.name) d.model.transitions in
       Alcotest.(check bool) "a1 -> a2 consecutive transition exists" true
         (List.mem "age_a1" tr_names);
       Alcotest.(check bool) "a2 -> a10 consecutive transition exists" true
         (List.mem "age_a2" tr_names);
       Alcotest.(check bool) "consistent duplicate row emits W311" true
         (List.exists (fun (w : Diagnostics.diagnostic) -> w.code = "W311") warns));

    (* Same file WITHOUT order_by: ordinary unordered iteration preserves
       first-occurrence order (a10, a2, a1) and compiles cleanly! *)
    let src_unordered_ok = {|
time_unit = 'days
dimensions {
  cohort = read("cohorts.tsv", column = "cohort")
}
compartments { S, I }
stratify(by = cohort)
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[c in cohort] : S[c] --> I[c] @ beta * S[c]
}
init { S[c in cohort] = 100  I[c in cohort] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
    (match compile_in_dir ~dir src_unordered_ok with
     | Error _ -> Alcotest.fail "ordinary unordered read() dim must still compile"
     | Ok (d, _) ->
       let lvls = Option.value ~default:[] (Expander.dim_values d.ctx "cohort") in
       Alcotest.(check (list string)) "first-occurrence order preserved for unordered read()"
         [ "a10"; "a2"; "a1" ] lvls);

    (* Same file WITHOUT order_by used in consecutive(cohort): HARD E399 error! *)
    let src_unordered_consec = {|
time_unit = 'days
dimensions {
  cohort = read("cohorts.tsv", column = "cohort")
}
compartments { S, I }
stratify(by = cohort)
parameters {
  beta  : rate in [0.01, 1.0]
  alpha : rate in [0.01, 1.0]
}
transitions {
  inf[c in cohort] : S[c] --> I[c] @ beta * S[c]
  age[(a, a_next) in consecutive(cohort)] : S[a] --> S[a_next] @ alpha * S[a]
}
init { S[c in cohort] = 100  I[c in cohort] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
    expect_error_with_parts ~code:"E399" ~label:"consecutive on unordered read()"
      ~parts:[ "consecutive(cohort)"; "ordered dimension"; "cohorts.tsv"; "order_by" ]
      (compile_in_dir ~dir src_unordered_consec))

let test_file_order_by_errors () =
  with_temp_dir (fun dir ->
    let mk file = Printf.sprintf {|
time_unit = 'days
dimensions {
  cohort = read("%s", column = "cohort", order_by = "ord")
}
compartments { S, I }
stratify(by = cohort)
parameters { beta : rate in [0.01, 1.0] }
transitions { inf[c in cohort] : S[c] --> I[c] @ beta * S[c] }
init { S[c in cohort] = 100  I[c in cohort] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} file in

    (* 1. Ties across distinct levels — never broken by name *)
    write_file (Filename.concat dir "tied.tsv")
      "cohort\tord\na\t1\nb\t1\nc\t2\n";
    expect_error_with_parts ~code:"E428" ~label:"tied keys across distinct levels"
      ~parts:[ "tied.tsv"; "ord"; "a"; "b" ] (compile_in_dir ~dir (mk "tied.tsv"));

    (* 2. Repeated rows for one level disagreeing on key *)
    write_file (Filename.concat dir "inconsistent.tsv")
      "cohort\tord\na\t1\nb\t2\na\t3\n";
    expect_error_with_parts ~code:"E428" ~label:"inconsistent repeated level key"
      ~parts:[ "inconsistent.tsv"; "ord"; "a" ] (compile_in_dir ~dir (mk "inconsistent.tsv"));

    (* 3. Missing / blank key *)
    write_file (Filename.concat dir "missing.tsv")
      "cohort\tord\na\t1\nb\t\n";
    expect_error_with_parts ~code:"E428" ~label:"missing blank key"
      ~parts:[ "missing.tsv"; "ord"; "b" ] (compile_in_dir ~dir (mk "missing.tsv"));

    (* 4. Non-numeric key *)
    write_file (Filename.concat dir "nonnum.tsv")
      "cohort\tord\na\t1\nb\tabc\n";
    expect_error_with_parts ~code:"E428" ~label:"non-numeric key"
      ~parts:[ "nonnum.tsv"; "ord"; "b"; "abc" ] (compile_in_dir ~dir (mk "nonnum.tsv"));

    (* 5. Non-finite keys (nan, inf, -inf) *)
    write_file (Filename.concat dir "nan.tsv")
      "cohort\tord\na\t1\nb\tnan\n";
    expect_error_code ~code:"E428" ~label:"NaN key" (compile_in_dir ~dir (mk "nan.tsv"));

    write_file (Filename.concat dir "inf.tsv")
      "cohort\tord\na\t1\nb\tinf\n";
    expect_error_code ~code:"E428" ~label:"Inf key" (compile_in_dir ~dir (mk "inf.tsv"));

    (* 6. Missing order_by column *)
    write_file (Filename.concat dir "nocol.tsv")
      "cohort\tother\na\t1\nb\t2\n";
    expect_error_with_parts ~code:"E428" ~label:"missing order_by column"
      ~parts:[ "nocol.tsv"; "ord" ] (compile_in_dir ~dir (mk "nocol.tsv")))

(* The levels of `cohort`, read from a file with these [bytes]. *)
let levels_of_file ~order_by bytes =
  with_temp_dir (fun dir ->
    write_file (Filename.concat dir "cohorts.tsv") bytes;
    let src = Printf.sprintf {|
time_unit = 'days
dimensions { cohort = read("cohorts.tsv", column = "cohort"%s) }
compartments { S, I }
stratify(by = cohort)
parameters { beta : rate in [0.01, 1.0] }
transitions { inf[c in cohort] : S[c] --> I[c] @ beta * S[c] }
init { S[c in cohort] = 100  I[c in cohort] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} (if order_by then {|, order_by = "ord"|} else "") in
    match compile_in_dir ~dir src with
    | Ok (d, _) -> Option.value ~default:[] (Expander.dim_values d.ctx "cohort")
    | Error diags ->
      Alcotest.failf "%s" (String.concat "; "
        (List.map (fun (d : Diagnostics.diagnostic) -> d.code ^ " " ^ d.message) diags)))

(* A blank first field is a field, so the others keep their columns; a byte-order
   mark is not part of the first header. *)
let test_dimension_file_columns () =
  let check label ~order_by bytes expected =
    Alcotest.(check (list string)) label expected (levels_of_file ~order_by bytes) in
  let blank_first = "note\tcohort\tord\n\tk02\t2\n\tk01\t1\nx\tk00\t0\n" in
  check "blank first field, by key" ~order_by:true blank_first [ "k00"; "k01"; "k02" ];
  check "blank first field, unordered" ~order_by:false blank_first [ "k02"; "k01"; "k00" ];
  check "byte-order mark" ~order_by:true "\xEF\xBB\xBFcohort\tord\r\nk1\t2\r\nk0\t1\r\n" [ "k0"; "k1" ];
  check "blank first field that looks like a comment" ~order_by:false
    "note\tcohort\n\t#1\na\t#2\n" [ "#1"; "#2" ]

(* One source for any number of age classes: `consecutive(age)` binds one pair
   fewer than there are levels, so a single class ages into nothing. *)
let test_consecutive_over_any_number_of_levels () =
  let transitions levels =
    let src = Printf.sprintf {|
time_unit = 'days
dimensions { age = [%s] }
compartments { S, R }
stratify(by = age)
parameters {
  birth : rate in [0.0, 1.0]
  nu    : rate in [0.0, 1.0]
  delta : rate in [0.0, 1.0]
  omega : rate in [0.0, 1.0]
}
let N = sum(a in age, S[a] + R[a])
transitions {
  born                                   : --> S[a1]           @ birth * N
  vax[a in age]                          : S[a] --> R[a]       @ nu * S[a]
  age_s[(a, a_next) in consecutive(age)] : S[a] --> S[a_next]  @ omega * S[a]
  age_r[(a, a_next) in consecutive(age)] : R[a] --> R[a_next]  @ omega * R[a]
  die_s[a in age]                        : S[a] -->            @ delta * S[a]
  die_r[a in age]                        : R[a] -->            @ delta * R[a]
}
init { S[a in age] = 100 }
simulate { from = 0 'days  to = 10 'days }
|} levels in
    let out = Compiler.compile_outcome ~filename:"generic_age.camdl" src in
    match out.value, out.diagnostics with
    | Some d, [] -> List.map (fun (t : Ir.transition) -> t.name) d.model.transitions
    | _, ds ->
      Alcotest.failf "age = [%s]: expected a model and no diagnostic, got:\n  %s" levels
        (String.concat "\n  "
           (List.map (fun (d : Diagnostics.diagnostic) -> d.code ^ " " ^ d.message) ds))
  in
  let check = Alcotest.(check (list string)) in
  check "three classes"
    [ "born"; "vax_a1"; "vax_a2"; "vax_a3"; "age_s_a1"; "age_s_a2"; "age_r_a1"; "age_r_a2";
      "die_s_a1"; "die_s_a2"; "die_s_a3"; "die_r_a1"; "die_r_a2"; "die_r_a3" ]
    (transitions "a1, a2, a3");
  let one_class = [ "born"; "vax_a1"; "die_s_a1"; "die_r_a1" ] in
  check "one class" one_class (transitions "a1");
  check "a range of one class" one_class (transitions "a1..a1")

let () =
  Alcotest.run "Ordered_dimensions"
    [ ( "Milestone B ordered dimensions",
        [ Alcotest.test_case "symbolic ranges valid" `Quick test_symbolic_ranges_valid;
          Alcotest.test_case "symbolic ranges invalid" `Quick test_symbolic_ranges_invalid;
          Alcotest.test_case "file order_by valid + unordered preserved + E399" `Quick
            test_file_order_by_valid_and_unordered_preserved;
          Alcotest.test_case "consecutive over any number of levels" `Quick
            test_consecutive_over_any_number_of_levels;
          Alcotest.test_case "columns of a dimension file" `Quick test_dimension_file_columns;
          Alcotest.test_case "file order_by errors" `Quick test_file_order_by_errors ] ) ]
