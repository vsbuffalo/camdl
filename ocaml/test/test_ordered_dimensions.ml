(* The levels of a dimension and their order: symbolic ranges, `order_by` on a
   dimension read from a file, and the pairs of `consecutive(D)`. The refusals
   are fixtures under golden/diagnostics/semantic/dimensions/. *)

open Compile_support

let aging_model dimension = Printf.sprintf {|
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
|} dimension

let check_levels = Alcotest.(check (list string))

let test_a_range_is_its_written_out_list () =
  let compile rhs = compile_ok ~label:rhs (aging_model rhs) in
  Alcotest.(check string) "one model"
    (model_json (compile "[k00, k01, k02, k03, adult]"))
    (model_json (compile "[k00..k03, adult]"));
  let expand rhs = levels (compile rhs) "cohort" in
  check_levels "k00..k44, then adult"
    (List.init 45 (Printf.sprintf "k%02d") @ [ "adult" ]) (expand "[k00..k44, adult]");
  check_levels "no leading zero" [ "a8"; "a9"; "a10"; "a11"; "a12" ] (expand "[a8..a12]");
  check_levels "equal endpoints" [ "k05" ] (expand "[k05..k05]")

(* Rows out of order, fractional and negative keys, and one row repeated with
   the same key. *)
let test_order_by_sorts_by_key () =
  with_temp_dir (fun dir ->
    write_file (Filename.concat dir "cohorts.tsv")
      "cohort\tord\na10\t2.5\na2\t-0.5\na1\t-3.25\na2\t-0.5\n";
    let src = aging_model {|read("cohorts.tsv", column = "cohort", order_by = "ord")|} in
    let d = compile_ok ~dir ~label:"ordered file" src in
    check_levels "ascending keys" [ "a1"; "a2"; "a10" ] (levels d "cohort");
    check_levels "each level but the last ages"
      [ "inf_a1"; "inf_a2"; "inf_a10"; "age_a1"; "age_a2" ] (transition_names d);
    check_levels "the repeated row draws a warning" [ "W311" ]
      (List.map (fun (d : Diagnostics.diagnostic) -> d.code) (compile ~dir src).diagnostics))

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
    levels (compile_ok ~dir ~label:"cohorts.tsv" src) "cohort")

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
    let out = compile src in
    match out.value, out.diagnostics with
    | Some d, [] -> transition_names d
    | _, ds ->
      Alcotest.failf "age = [%s]: expected a model and no diagnostic, got:\n  %s" levels
        (render_all ds)
  in
  let check = Alcotest.(check (list string)) in
  check "three classes"
    [ "born"; "vax_a1"; "vax_a2"; "vax_a3"; "age_s_a1"; "age_s_a2"; "age_r_a1"; "age_r_a2";
      "die_s_a1"; "die_s_a2"; "die_s_a3"; "die_r_a1"; "die_r_a2"; "die_r_a3" ]
    (transitions "a1, a2, a3");
  let one_class = [ "born"; "vax_a1"; "die_s_a1"; "die_r_a1" ] in
  check "one class" one_class (transitions "a1");
  check "a range of one class" one_class (transitions "a1..a1")

(* The next level of the pair a `let` over `consecutive(D)` is read at, whatever
   its variable is called: a level of [D] by the same name does not take its
   place. [body] is inlined at the use when it reads a parameter and is a shared
   binding when it does not. *)
let test_let_over_consecutive_reads_the_next_level () =
  let model ~older ~use = Printf.sprintf {|
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S, I }
stratify(by = age)
parameters { beta : rate in [0.01, 1.0] }
%s
transitions {
  inf[a in age] : S[a] --> I[a] @ beta * S[a]
  up_young : S[young]  --> S[middle] @ %s
  up_mid   : S[middle] --> S[old]    @ %s
}
init { S[a in age] = 100 }
simulate { from = 0 'days  to = 10 'days }
|} older (use "young" "middle") (use "middle" "old") in
  let compile older use = compile_ok ~label:older (model ~older ~use) in
  let over_pairs next body =
    compile (Printf.sprintf "let older[(a, %s) in consecutive(age)] = %s" next body) in
  List.iter (fun next ->
    let rates (d : Compiler.compile_detail) =
      List.map (fun (t : Ir.transition) -> t.rate) d.model.transitions in
    Alcotest.(check bool) (Printf.sprintf "inlined, next level called %s" next) true
      (rates (compile "" (fun a b -> Printf.sprintf "beta * (S[%s] + S[%s])" b a))
       = rates (over_pairs next (Printf.sprintf "beta * (S[%s] + S[a])" next)
                     (fun a _ -> Printf.sprintf "older[%s]" a)));
    let shared = over_pairs next (Printf.sprintf "S[%s]" next)
        (fun a _ -> Printf.sprintf "beta * older[%s]" a) in
    Alcotest.(check bool) (Printf.sprintf "shared, next level called %s" next) true
      (shared.model.bindings
       = [ { Ir.bname = "older_young"; bexpr = Ir.Pop "S_middle" };
           { Ir.bname = "older_middle"; bexpr = Ir.Pop "S_old" } ]))
    [ "a_next"; "old"; "middle" ]

let () =
  let case name f = Alcotest.test_case name `Quick f in
  Alcotest.run "Ordered_dimensions"
    [ "ordered dimensions",
      [ case "a range is its written-out list" test_a_range_is_its_written_out_list;
        case "order_by sorts by key" test_order_by_sorts_by_key;
        case "consecutive over any number of levels"
          test_consecutive_over_any_number_of_levels;
        case "a let over consecutive reads the next level"
          test_let_over_consecutive_reads_the_next_level;
        case "columns of a dimension file" test_dimension_file_columns ] ]
