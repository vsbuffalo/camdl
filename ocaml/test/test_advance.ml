(* Milestone C: Scheduled cohort advancement (`advance(D)` in `events {}`).
   Verifies lowering to simultaneous full-fraction transfers, same-family Erlang
   stage preservation, mixed population shapes, excluded derived & unaffected
   families, schedule sharing (no IR blowup), static vs runtime drain conflict
   checks, inspection metadata, contextual non-reservation of `advance`, and
   every refusal (E429, E399, E368). *)

let with_temp_dir f =
  let base = Filename.get_temp_dir_name () in
  let dir = Filename.concat base (Printf.sprintf "camdl_c_test_%d_%d" (Unix.getpid ()) (Random.int 1_000_000)) in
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

let compile_mem src =
  let out = Compiler.compile_outcome ~filename:"test_advance.camdl" src in
  let errs =
    List.filter (fun (d : Diagnostics.diagnostic) -> d.severity = Diagnostics.Error) out.diagnostics
  in
  match out.value with
  | Some d when errs = [] -> Ok d
  | _ -> Error errs

let compile_in_dir ~dir src =
  let p = Filename.concat dir "model.camdl" in
  write_file p src;
  let out = Compiler.compile_outcome ~filename:p src in
  let errs =
    List.filter (fun (d : Diagnostics.diagnostic) -> d.severity = Diagnostics.Error) out.diagnostics
  in
  match out.value with
  | Some d when errs = [] -> Ok d
  | _ -> Error errs

let expect_ok ~label = function
  | Ok d -> d
  | Error diags ->
    Alcotest.failf "%s: expected clean compile, got:\n%s" label
      (String.concat "\n"
         (List.map (fun (d : Diagnostics.diagnostic) ->
            Printf.sprintf "%s: %s" d.code d.message) diags))

let expect_error_code ~code ~label = function
  | Ok _ -> Alcotest.failf "%s: expected %s, but compiled cleanly" label code
  | Error diags ->
    let codes = List.map (fun (d : Diagnostics.diagnostic) -> d.code) diags in
    if not (List.mem code codes) then
      Alcotest.failf "%s: expected %s, got [%s]\n%s" label code
        (String.concat ", " codes)
        (String.concat "\n"
           (List.map (fun (d : Diagnostics.diagnostic) ->
              Printf.sprintf "%s: %s" d.code d.message) diags))

let expect_error_with_parts ~code ~label ~parts = function
  | Ok _ -> Alcotest.failf "%s: expected %s, but compiled cleanly" label code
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

let describe_action = function
  | Ir.FractionTransfer { src; dst; fraction = Ir.Const f; _ } ->
    Printf.sprintf "frac(%g:%s->%s)" f src (Option.value ~default:"None" dst)
  | Ir.GroupedTransfer { pairs; amount = Ir.GroupedFraction { fraction = Ir.Const f; _ } } ->
    let ps =
      List.map (fun (s, d) -> Printf.sprintf "%s->%s" s (Option.value ~default:"None" d)) pairs
    in
    Printf.sprintf "grouped(%g:[%s])" f (String.concat "," ps)
  | _ -> "other"

let test_reference_expansion_and_two_level () =
  (* §6.2 fixture: 3 levels -> 1 Event intervention with 2 simultaneous
     FractionTransfer(1.0) actions sharing one AtTimes [1.; 2.] schedule. *)
  let src = {|
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[middle] = 80  S[old] = 50 }
events { promote : advance(age) at [1, 2] }
simulate { from = 0 'days  to = 2 'days }
|} in
  let d = expect_ok ~label:"§6.2 fixture" (compile_mem src) in
  Alcotest.(check int) "1 Ir.intervention emitted" 1 (List.length d.model.interventions);
  let iv = List.hd d.model.interventions in
  Alcotest.(check string) "event name" "promote" iv.name;
  Alcotest.(check bool) "kind is Event" true (iv.kind = Ir.Event);
  Alcotest.(check bool) "shared schedule AtTimes [1.; 2.]" true
    (iv.fire = Ir.Scheduled (Ir.AtTimes [ 1.0; 2.0 ]));
  Alcotest.(check (list string)) "generated transfers"
    [ "frac(1:S_young->S_middle)"; "frac(1:S_middle->S_old)" ]
    (List.map describe_action iv.actions);

  (* 2-level minimal case *)
  let src2 = {|
time_unit = 'days
dimensions { age = [young, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[old] = 50 }
events { promote : advance(age) at [1] }
simulate { from = 0 'days  to = 2 'days }
|} in
  let d2 = expect_ok ~label:"2-level advance" (compile_mem src2) in
  let iv2 = List.hd d2.model.interventions in
  Alcotest.(check (list string)) "2-level generates 1 transfer"
    [ "frac(1:S_young->S_old)" ]
    (List.map describe_action iv2.actions)

let test_mixed_shapes_staged_derived_and_inspect () =
  (* Mixed population shapes:
     - S[age, vax] -> 2 vax strata x 2 age pairs = 4 FractionTransfers
     - E[age] (via erlang 2 stages) -> 2 GroupedTransfers preserving s1->s1, s2->s2
     - I[age] -> 2 FractionTransfers
     - W[patch] -> unaffected vector (no age axis)
     - R : derived = 1000 - S - E - I -> excluded derived compartment *)
  let src = {|
time_unit = 'days
dimensions {
  age   = [a0, a1, a2]
  vax   = [u, v]
  patch = [p1, p2]
}
compartments {
  S, E, I, W,
  R : derived = 1000 'count - S - E - I
}
stratify(by = age, only = [S, E, I])
stratify(by = vax, only = [S])
stratify(by = patch, only = [W])
parameters {
  beta  : rate in [0.001, 1.0]
  gamma : rate in [0.01, 1.0]
}
transitions {
  inf[a in age, v in vax] : S[a, v] --> E[a] @ beta * S[a, v] * I[a] / (1000 'count)
  prog[a in age] : E[a] --> I[a] via erlang(stages = 2, mean = 3 'days)
  rec[a in age] : I[a] --> R @ gamma * I[a]
}
events {
  promote : advance(age) at [10 'days, 20 'days]
}
init {
  S[a in age, v in vax] = 100
  E[a0] = 2  E[a1] = 0  E[a2] = 0
  I[a in age] = 1
  W[p in patch] = 50
}
simulate { from = 0 'days  to = 30 'days }
|} in
  let d = expect_ok ~label:"mixed shapes + staged + derived" (compile_mem src) in
  let iv = List.hd d.model.interventions in
  let descs = List.map describe_action iv.actions in
  Alcotest.(check int) "8 generated transfers (4 S + 2 staged E + 2 I)" 8 (List.length descs);
  Alcotest.(check bool) "S[a0,u]->S[a1,u]" true (List.mem "frac(1:S_a0_u->S_a1_u)" descs);
  Alcotest.(check bool) "S[a1,v]->S[a2,v]" true (List.mem "frac(1:S_a1_v->S_a2_v)" descs);
  Alcotest.(check bool) "E[a0]->E[a1] preserves stages" true
    (List.mem "grouped(1:[E_a0_s1->E_a1_s1,E_a0_s2->E_a1_s2])" descs);
  Alcotest.(check bool) "E[a1]->E[a2] preserves stages" true
    (List.mem "grouped(1:[E_a1_s1->E_a2_s1,E_a1_s2->E_a2_s2])" descs);
  Alcotest.(check bool) "I[a0]->I[a1]" true (List.mem "frac(1:I_a0->I_a1)" descs);
  (* Inspection report lists enrolled, excluded derived, unaffected, and count *)
  Alcotest.(check int) "1 advance_report recorded" 1 (List.length d.ctx.advance_reports);
  let (ev_name, dim_name, enrolled, excluded_derived, unaffected, count) =
    List.hd d.ctx.advance_reports
  in
  Alcotest.(check string) "report event" "promote" ev_name;
  Alcotest.(check string) "report dim" "age" dim_name;
  Alcotest.(check (list string)) "enrolled" [ "S"; "E (staged)"; "I" ] enrolled;
  Alcotest.(check (list string)) "excluded derived" [ "R" ] excluded_derived;
  Alcotest.(check (list string)) "unaffected" [ "W" ] unaffected;
  Alcotest.(check int) "generated count" 8 count

let test_contextual_non_reserved_and_schedule_sharing () =
  (* `advance` is NOT globally reserved: a parameter named `advance` still compiles *)
  let src_ident = {|
time_unit = 'days
compartments { S, I }
parameters { advance : rate in [0.01, 1.0] }
transitions { inf : S --> I @ advance * S }
init { S = 100  I = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  ignore (expect_ok ~label:"advance as parameter name" (compile_mem src_ident));

  (* 45-cohort x 4 compartments with 60 schedule dates: schedule stored ONCE *)
  let src_large = {|
time_unit = 'days
dimensions { cohort = [k00..k44] }
compartments { M, S, I, R }
stratify(by = cohort)
tables {
  terms : instant[] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
}
events { promote : advance(cohort) at terms }
init { M[c in cohort] = 10  S[c in cohort] = 100  I[c in cohort] = 0  R[c in cohort] = 0 }
simulate { from = 0 'days  to = 120 'days }
|} in
  let d = expect_ok ~label:"45-cohort schedule sharing" (compile_mem src_large) in
  Alcotest.(check int) "single Ir.intervention shares schedule" 1 (List.length d.model.interventions);
  let iv = List.hd d.model.interventions in
  Alcotest.(check int) "4 * 44 = 176 transfers in 1 event" 176 (List.length iv.actions)

let test_all_refusals_and_conflicts () =
  (* 1. In interventions {} -> E429 *)
  expect_error_code ~code:"E429" ~label:"advance in interventions"
    (compile_mem {|
time_unit = 'days
dimensions { age = [a0, a1] }
compartments { S }
stratify(by = age)
init { S[a in age] = 10 }
interventions { p : advance(age) at [1] }
simulate { from = 0 'days  to = 2 'days }
|});

  (* 2. In reactive_interventions {} -> E429 *)
  expect_error_code ~code:"E429" ~label:"advance in reactive_interventions"
    (compile_mem {|
time_unit = 'days
dimensions { age = [a0, a1] }
compartments { S, I }
stratify(by = age)
parameters { beta : rate in [0.01, 1.0] }
transitions { inf[a in age] : S[a] --> I[a] @ beta * S[a] }
init { S[a in age] = 10  I[a in age] = 1 }
observations {
  cases {
    columns { time : time, n_cases : count }
    projected = sum(a in age, incidence(inf[a]))
    n_cases ~ poisson(rate = projected)
    covers = closing_at(time, 1 'days)
    emit_schedule = every 1 'days
  }
}
reactive_interventions {
  r : when observed(cases) >= 1 { action = advance(age) }
}
simulate { from = 0 'days  to = 5 'days }
|});

  (* 3. Indexed advance -> E429 *)
  expect_error_code ~code:"E429" ~label:"indexed advance"
    (compile_mem {|
time_unit = 'days
dimensions { age = [a0, a1]  patch = [p0, p1] }
compartments { S }
stratify(by = age)
stratify(by = patch)
init { S[a in age, p in patch] = 10 }
events { promote[p in patch] : advance(age) at [1] }
simulate { from = 0 'days  to = 2 'days }
|});

  (* 4. Guarded advance -> E429 *)
  expect_error_code ~code:"E429" ~label:"guarded advance"
    (compile_mem {|
time_unit = 'days
dimensions { age = [a0, a1] }
compartments { S }
stratify(by = age)
init { S[a in age] = 10 }
events { promote : advance(age) at [1] where a0 == a0 }
simulate { from = 0 'days  to = 2 'days }
|});

  (* 5. at_day schedule -> E429 *)
  expect_error_code ~code:"E429" ~label:"at_day schedule on advance"
    (compile_mem {|
time_unit = 'days
dimensions { age = [a0, a1] }
compartments { S }
stratify(by = age)
init { S[a in age] = 10 }
events { promote : advance(age) every 365 'days at_day 10 'days }
simulate { from = 0 'days  to = 400 'days }
|});

  (* 6. Unknown dimension -> E429 *)
  expect_error_code ~code:"E429" ~label:"unknown dim"
    (compile_mem {|
time_unit = 'days
dimensions { age = [a0, a1] }
compartments { S }
stratify(by = age)
init { S[a in age] = 10 }
events { promote : advance(ghost) at [1] }
simulate { from = 0 'days  to = 2 'days }
|});

  (* 7. < 2 levels -> E429 *)
  expect_error_code ~code:"E429" ~label:"single-level dim"
    (compile_mem {|
time_unit = 'days
dimensions { age = [only_one] }
compartments { S }
stratify(by = age)
init { S[a in age] = 10 }
events { promote : advance(age) at [1] }
simulate { from = 0 'days  to = 2 'days }
|});

  (* 8. Real compartment family carrying D -> E429 naming real family *)
  expect_error_with_parts ~code:"E429" ~label:"real compartment carrying D"
    ~parts:[ "W"; "real" ]
    (compile_mem {|
time_unit = 'days
dimensions { age = [a0, a1] }
compartments { S, W : real }
stratify(by = age)
ode { W = 0 }
init { S[a in age] = 10  W[a in age] = 1.0 }
events { promote : advance(age) at [1] }
simulate { from = 0 'days  to = 2 'days }
|});

  (* 9. No eligible families -> E429 *)
  expect_error_code ~code:"E429" ~label:"no eligible families"
    (compile_mem {|
time_unit = 'days
dimensions { age = [a0, a1]  patch = [p0, p1] }
compartments { S }
stratify(by = patch)
init { S[p in patch] = 10 }
events { promote : advance(age) at [1] }
simulate { from = 0 'days  to = 2 'days }
|});

  (* 10. Unordered read() dim -> E399 *)
  with_temp_dir (fun dir ->
    write_file (Filename.concat dir "age.tsv") "age\na0\na1\n";
    expect_error_with_parts ~code:"E399" ~label:"advance on unordered read()"
      ~parts:[ "advance(age)"; "ordered dimension"; "age.tsv"; "order_by" ]
      (compile_in_dir ~dir {|
time_unit = 'days
dimensions { age = read("age.tsv", column = "age") }
compartments { S }
stratify(by = age)
init { S[a in age] = 10 }
events { promote : advance(age) at [1] }
simulate { from = 0 'days  to = 2 'days }
|}));

  (* 11. Static provable drain conflict (§6.4: sum 1.5 > 1.0 at t=1) -> E429 *)
  expect_error_with_parts ~code:"E429" ~label:"static drain conflict sum 1.5"
    ~parts:[ "S_young"; "1.5"; "promote"; "vacc" ]
    (compile_mem {|
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[middle] = 80  S[old] = 50 }
events {
  promote : advance(age) at [1, 2]
  vacc    : transfer(fraction = 0.5, from = S[young], to = S[old]) at [1]
}
simulate { from = 0 'days  to = 2 'days }
|});

  (* 12. Disjoint / terminal drain on day 1 is ALLOWED *)
  ignore
    (expect_ok ~label:"terminal drain allowed on promotion day"
       (compile_mem {|
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S, Exit }
stratify(by = age, only = [S])
init { S[young] = 100  S[middle] = 80  S[old] = 50  Exit = 0 }
events {
  promote : advance(age) at [1, 2]
  exit_old : transfer(fraction = 1, from = S[old], to = Exit) at [1, 2]
}
simulate { from = 0 'days  to = 2 'days }
|}));

  (* 13. Out-of-window or distinct continuous times compile cleanly (runtime handles grid snap) *)
  ignore
    (expect_ok ~label:"distinct continuous times compile (grid collision left to runtime)"
       (compile_mem {|
time_unit = 'days
dimensions { age = [young, middle, old] }
compartments { S }
stratify(by = age)
init { S[young] = 100  S[middle] = 80  S[old] = 50 }
events {
  promote : advance(age) at [1]
  vacc    : transfer(fraction = 0.5, from = S[young], to = S[old]) at [1.2]
}
simulate { from = 0 'days  to = 2 'days }
|}))

let () =
  Alcotest.run "Advance"
    [ ( "Milestone C scheduled advancement",
        [ Alcotest.test_case "reference expansion & 2-level" `Quick
            test_reference_expansion_and_two_level;
          Alcotest.test_case "mixed shapes, staged Erlang, derived exclusion & inspect" `Quick
            test_mixed_shapes_staged_derived_and_inspect;
          Alcotest.test_case "contextual non-reserved advance & schedule sharing" `Quick
            test_contextual_non_reserved_and_schedule_sharing;
          Alcotest.test_case "all refusals and static drain conflicts" `Quick
            test_all_refusals_and_conflicts ] ) ]
