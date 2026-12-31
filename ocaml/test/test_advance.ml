(* What `advance(D)` in `events {}` lowers to: one event of simultaneous
   full-fraction transfers, over which compartments, with one schedule. The
   refusals of the declaration are fixtures under
   golden/diagnostics/semantic/advance/; runs are in
   rust/crates/cli/tests/advance_cohort.rs. *)

open Compile_support

let describe_action = function
  | Ir.FractionTransfer { src; dst; fraction = Ir.Const f; _ } ->
    Printf.sprintf "frac(%g:%s->%s)" f src (Option.value ~default:"None" dst)
  | Ir.GroupedTransfer { pairs; amount = Ir.GroupedFraction { fraction = Ir.Const f; _ } } ->
    let ps =
      List.map (fun (s, d) -> Printf.sprintf "%s->%s" s (Option.value ~default:"None" d)) pairs
    in
    Printf.sprintf "grouped(%g:[%s])" f (String.concat "," ps)
  | _ -> "other"

let only_event (d : Compiler.compile_detail) =
  match d.model.interventions with
  | [ iv ] -> iv
  | ivs -> Alcotest.failf "expected one event, got %d" (List.length ivs)

let transfers d = List.map describe_action (only_event d).actions

let check_transfers = Alcotest.(check (list string))

let one_family levels =
  compile_ok ~label:levels (Printf.sprintf {|
time_unit = 'days
dimensions { age = [%s] }
compartments { S }
stratify(by = age)
init { S[a in age] = 10 }
events { promote : advance(age) at [1, 2] }
simulate { from = 0 'days  to = 2 'days }
|} levels)

let test_one_event_of_adjacent_transfers () =
  let d = one_family "young, middle, old" in
  let iv = only_event d in
  Alcotest.(check string) "name" "promote" iv.name;
  Alcotest.(check bool) "an event" true (iv.kind = Ir.Event);
  Alcotest.(check bool) "at days 1 and 2" true
    (iv.fire = Ir.Scheduled (Ir.AtTimes [ 1.0; 2.0 ]));
  check_transfers "three levels"
    [ "frac(1:S_young->S_middle)"; "frac(1:S_middle->S_old)" ] (transfers d);
  check_transfers "two levels" [ "frac(1:S_young->S_old)" ]
    (transfers (one_family "young, old"))

let test_families () =
  let d = compile_ok ~label:"mixed families" {|
time_unit = 'days
dimensions {
  age   = [a0, a1, a2]
  vax   = [u, v]
  patch = [p1, p2]
}
compartments {
  S, E, I, W,
  R : derived = 1000 'count - S - E - I,
  Infected : derived = ever_infectious,
  Mosquitoes : derived = W
}
let ever_infectious = E + I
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
  (* Each stratum of `vax` moves within itself, and each stage of `E` to the
     same stage. *)
  check_transfers "transfers"
    [ "frac(1:S_a0_u->S_a1_u)"; "frac(1:S_a1_u->S_a2_u)";
      "frac(1:S_a0_v->S_a1_v)"; "frac(1:S_a1_v->S_a2_v)";
      "grouped(1:[E_a0_s1->E_a1_s1,E_a0_s2->E_a1_s2])";
      "grouped(1:[E_a1_s1->E_a2_s1,E_a1_s2->E_a2_s2])";
      "frac(1:I_a0->I_a1)"; "frac(1:I_a1->I_a2)" ]
    (transfers d);
  let families = Expander.advance_families d.ctx "age" in
  let names = Alcotest.(list string) in
  Alcotest.check names "enrolled" [ "S"; "E"; "I" ] families.af_enrolled;
  Alcotest.check names "real" [] families.af_real;
  (* `Mosquitoes` is computed from `W`, which has no age. *)
  Alcotest.check names "derived from an enrolled compartment" [ "R"; "Infected" ]
    families.af_derived;
  Alcotest.check names "unaffected" [ "W" ] families.af_unaffected;
  let summary =
    Format.asprintf "%a" (fun ppf () -> Inspect.run_summary ppf d.model d.ctx d.summary) () in
  List.iter (fun line ->
    if not (List.mem line (List.map String.trim (String.split_on_char '\n' summary))) then
      Alcotest.failf "inspect summary: no line %S in:\n%s" line summary)
    [ "advancement     promote: advance(age) -> 8 generated transfers";
      "enrolled: [S, E (staged), I]; excluded derived: [R, Infected]; unaffected: [W]" ]

(* The event text is the same in both models; only the compartments differ. *)
let test_a_new_compartment_is_enrolled () =
  let model compartments =
    transfers (compile_ok ~label:compartments (Printf.sprintf {|
time_unit = 'days
dimensions { age = [a0, a1] }
compartments { %s }
stratify(by = age)
init { S[a in age] = 10 }
events { promote : advance(age) at [1] }
simulate { from = 0 'days  to = 2 'days }
|} compartments)) in
  check_transfers "S" [ "frac(1:S_a0->S_a1)" ] (model "S");
  check_transfers "S and Q" [ "frac(1:S_a0->S_a1)"; "frac(1:Q_a0->Q_a1)" ] (model "S, Q")

let test_advance_is_not_reserved () =
  ignore (compile_ok ~label:"a parameter named advance" {|
time_unit = 'days
compartments { S, I }
parameters { advance : rate in [0.01, 1.0] }
transitions { inf : S --> I @ advance * S }
init { S = 100  I = 1 }
simulate { from = 0 'days  to = 10 'days }
|})

let test_the_schedule_is_stored_once () =
  let d = compile_ok ~label:"45 levels" {|
time_unit = 'days
dimensions { cohort = [k00..k44] }
compartments { M, S, I, R }
stratify(by = cohort)
tables {
  terms : instant[] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
}
events { promote : advance(cohort) at terms }
init { M[c in cohort] = 10  S[c in cohort] = 100 }
simulate { from = 0 'days  to = 120 'days }
|} in
  Alcotest.(check int) "four families over 44 pairs, in one event" 176
    (List.length (only_event d).actions)

let () =
  let case name f = Alcotest.test_case name `Quick f in
  Alcotest.run "Advance"
    [ "lowering",
      [ case "one event of adjacent transfers" test_one_event_of_adjacent_transfers;
        case "which families move, and what inspect says" test_families;
        case "a new compartment is enrolled" test_a_new_compartment_is_enrolled;
        case "the schedule is stored once" test_the_schedule_is_stored_once;
        case "advance is not a reserved word" test_advance_is_not_reserved ] ]
