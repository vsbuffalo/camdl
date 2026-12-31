(* A1: Nominal dimension identity on indexed references, init binders, and
   compile-time where guards. Exercises every resolution site identified in R0
   before substitution or guard pruning can erase cross-dimension mistakes. *)

let compile_result (src : string) =
  let out = Compiler.compile_outcome ~filename:"test_nominal_indices.camdl" src in
  let errs =
    List.filter
      (fun (d : Diagnostics.diagnostic) -> d.severity = Diagnostics.Error)
      out.diagnostics
  in
  match out.value with
  | Some d when errs = [] -> Ok d
  | _ -> Error errs

let expect_error_code ~code ~label (src : string) =
  match compile_result src with
  | Ok _ ->
    Alcotest.failf "%s: expected compile error %s, but compilation succeeded"
      label code
  | Error diags ->
    let codes = List.map (fun (d : Diagnostics.diagnostic) -> d.code) diags in
    if not (List.mem code codes) then
      Alcotest.failf "%s: expected error %s, got [%s]\n%s"
        label code (String.concat ", " codes)
        (String.concat "\n"
           (List.map (fun (d : Diagnostics.diagnostic) ->
              Printf.sprintf "%s: %s (detail=%s hint=%s)"
                d.code d.message
                (Option.value ~default:"" d.detail)
                (Option.value ~default:"" d.hint))
              diags))

let expect_e398_with_parts ~label ~parts (src : string) =
  match compile_result src with
  | Ok _ ->
    Alcotest.failf "%s: expected E398, but compilation succeeded" label
  | Error diags ->
    let e398s =
      List.filter (fun (d : Diagnostics.diagnostic) -> d.code = "E398") diags
    in
    if e398s = [] then
      Alcotest.failf "%s: expected E398, got [%s]"
        label
        (String.concat ", "
           (List.map (fun (d : Diagnostics.diagnostic) -> d.code) diags));
    let combined =
      String.concat "\n"
        (List.map (fun (d : Diagnostics.diagnostic) ->
           String.concat " "
             [ d.message;
               Option.value ~default:"" d.detail;
               Option.value ~default:"" d.hint ])
           e398s)
    in
    let contains_sub hay needle =
      let hlen = String.length hay and nlen = String.length needle in
      let rec loop i =
        if i + nlen > hlen then false
        else if String.sub hay i nlen = needle then true
        else loop (i + 1)
      in
      loop 0
    in
    List.iter (fun p ->
      if not (contains_sub combined p) then
        Alcotest.failf "%s: E398 diagnostic missing %S in:\n%s" label p combined
    ) parts

let expect_ok ~label (src : string) =
  match compile_result src with
  | Ok _ -> ()
  | Error diags ->
    Alcotest.failf "%s: expected clean compile, got errors:\n%s"
      label
      (String.concat "\n"
         (List.map (fun (d : Diagnostics.diagnostic) ->
            Printf.sprintf "%s: %s" d.code d.message) diags))

let base_header = {|
time_unit = 'days
dimensions {
  age  = [low, high]
  risk = [low, high]
}
compartments { S, I, R }
stratify(by = risk)
|}

let test_shared_label_table_positional_and_named () =
  (* Red->green anchor: mu[age] indexed by r in risk with shared [low, high]
     labels, both positional (mu[r]) and named (mu[age = r]), in both an unused
     indexed let and a transition rate. *)
  let src_pos = base_header ^ {|
tables { mu[age] : rate 'per_year = [0.01, 0.05] }
let wrong[r in risk] = mu[r]
transitions {
  inf[r in risk] : S[r] --> I[r] @ mu[r] * S[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_e398_with_parts ~label:"shared-label positional mu[r]"
    ~parts:[ "mu[r]"; "level(age)"; "axis age"; "level(risk)"; "r in risk";
             "share labels"; "language-changes" ]
    src_pos;

  let src_named = base_header ^ {|
tables { mu[age] : rate 'per_year = [0.01, 0.05] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ mu[age = r] * S[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_e398_with_parts ~label:"shared-label named mu[age = r]"
    ~parts:[ "mu[age = r]"; "level(age)"; "level(risk)" ]
    src_named

let test_unused_let_and_pruned_member () =
  (* Unused indexed let is rejected even though nothing references it. *)
  let src_unused = base_header ^ {|
tables { mu[age] : rate 'per_year = [0.01, 0.05] }
let unused_wrong[r in risk] = mu[r]
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"unused indexed let" src_unused;

  (* Member pruned out by an unsatisfiable where guard is still rejected before
     guard pruning can hide the cross-dimension lookup. *)
  let src_pruned = base_header ^ {|
tables { mu[age] : rate 'per_year = [0.01, 0.05] }
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ mu[r] * S[r] where r != low and r != high
  rec[r in risk] : I[r] --> R[r] @ beta * I[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"pruned transition member" src_pruned

let test_binder_precedence_over_literal () =
  (* A binder literally named 'low' ranging over risk must NOT be reinterpreted
     as the 'low' literal of age. *)
  let src = base_header ^ {|
tables { mu[age] : rate 'per_year = [0.01, 0.05] }
transitions {
  inf[low in risk] : S[low] --> I[low] @ mu[low] * S[low]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_e398_with_parts ~label:"binder named low shadows literal"
    ~parts:[ "mu[low]"; "level(age)"; "level(risk)"; "low in risk" ]
    src

let test_all_r0_resolution_sites () =
  (* 1. Indexed parameter (1D & 2D swapped) *)
  let src_param1 = base_header ^ {|
parameters { beta[age] : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta[r] * S[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"indexed param 1D" src_param1;

  let src_param2 = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = age)
stratify(by = risk)
parameters { beta[age, risk] : rate in [0.01, 1.0] }
transitions {
  inf[a in age, r in risk] : S[a, r] --> I[a, r] @ beta[r, a] * S[a, r]
}
init { S[a in age, r in risk] = 100  I[a in age, r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"indexed param 2D swapped" src_param2;

  (* 2. Shaped let *)
  let src_shaped = base_header ^ {|
let w : age = [0.1, 0.2]
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * w[r] * S[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"shaped let" src_shaped;

  (* 3. Indexed let called with wrong binder *)
  let src_ilet = base_header ^ {|
tables { mu[age] : rate 'per_year = [0.01, 0.05] }
let f[a in age] = mu[a]
transitions {
  inf[r in risk] : S[r] --> I[r] @ f[r] * S[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"indexed let call" src_ilet;

  (* 4. Compartment in expression & stoichiometry *)
  let src_comp = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = age)
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
}
init { S[a in age] = 100  I[a in age] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"compartment stoich + expr" src_comp;

  (* 5. Init ibindings bypass *)
  let src_init_bind = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = age)
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[a in age] : S[a] --> I[a] @ beta * S[a]
}
init {
  S[r in risk] = 100
  I[a in age] = 1
}
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"init ibindings bypass" src_init_bind;

  (* 6. Init RHS expression *)
  let src_init_rhs = base_header ^ {|
tables { n0[age] : count = [100, 200] }
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
}
init {
  S[r in risk] = n0[r]
  I[r in risk] = 1
}
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"init RHS table lookup" src_init_rhs;

  (* 7. Guard binder-to-binder mismatch & guard table lookup *)
  let src_guard_eq = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = age)
stratify(by = risk)
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[a in age, r in risk] : S[a, r] --> I[a, r] @ beta * S[a, r] where a == r
}
init { S[a in age, r in risk] = 100  I[a in age, r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"guard binder-to-binder mismatch" src_guard_eq;

  let src_guard_tab = base_header ^ {|
tables { flag[age] : real = [1, 0] }
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r] where flag[r] > 0
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"guard table lookup mismatch" src_guard_tab;

  (* 8. ESum body and guard *)
  let src_sum = base_header ^ {|
tables { w[age] : real = [1.0, 2.0] }
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r] * sum(q in risk, w[q])
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"ESum body mismatch" src_sum;

  (* 9. Noise declaration & overdispersed(..., noise = ...) *)
  let src_noise = base_header ^ {|
parameters {
  beta  : rate in [0.01, 1.0]
  sigma : positive dim T in [0.01, 1.0]
}
noise {
  env[a in age] : gamma_white_noise(intensity = sigma)
}
transitions {
  inf[r in risk] : S[r] --> I[r] @ overdispersed(beta * S[r], noise = env[r])
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"overdispersed noise ref" src_noise;

  (* 10. Event transfer target & list-table schedule *)
  let src_event_target = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I, R }
stratify(by = age)
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[a in age] : S[a] --> I[a] @ beta * S[a]
}
events {
  vax[r in risk] : transfer(fraction = 0.5, from = S[r], to = R[r]) at [5 'days]
}
init { S[a in age] = 100  I[a in age] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"event transfer target" src_event_target;

  let src_event_sched = base_header ^ {|
tables { campaigns[age] : instant[] = [[3 'days], [7 'days]] }
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
}
events {
  vax[r in risk] : transfer(fraction = 0.5, from = S[r], to = R[r]) at campaigns[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"event schedule list table" src_event_sched;

  (* 11. Observations (incidence, oflow_lets, measurement) *)
  let src_obs = base_header ^ {|
tables { rho[age] : probability = [0.5, 0.8] }
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
observations {
  cases[r in risk] {
    columns { time : time, risk : dim, n_cases : count }
    projected = rho[r] * incidence(inf[r])
    n_cases ~ poisson(rate = projected)
    covers = closing_at(time, 1 'days)
  }
}
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"observation projected lookup" src_obs;

  (* 12. Quantities *)
  let src_qty = base_header ^ {|
tables { wt[age] : real = [1.0, 2.0] }
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
}
init { S[r in risk] = 100  I[r in risk] = 1 }
quantities {
  weighted_r[r in risk] = wt[r] * final(R[r])
}
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"quantities lookup" src_qty;

  (* 13. Reactive intervention observed(...) *)
  let src_reactive = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I, R }
stratify(by = age)
stratify(by = risk)
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[a in age, r in risk] : S[a, r] --> I[a, r] @ beta * S[a, r]
}
init { S[a in age, r in risk] = 100  I[a in age, r in risk] = 1 }
observations {
  cases[a in age] {
    columns { time : time, age : dim, n_cases : count }
    projected = sum(r in risk, incidence(inf[a, r]))
    n_cases ~ poisson(rate = projected)
    covers = closing_at(time, 1 'days)
    emit_schedule = every 1 'days
  }
}
reactive_interventions {
  react[r in risk] : when observed(cases[r]) >= 5 {
    action = transfer(fraction = 0.5, from = S[low, r], to = R[low, r])
  }
}
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"reactive observed(cases[r])" src_reactive

let test_nested_and_shadowed_binders () =
  (* Outer a in age, inner r in risk in sum: referencing mu[r] fails,
     while referencing mu[a] succeeds. *)
  let src_bad = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = age)
tables { mu[age] : rate 'per_year = [0.01, 0.05] }
transitions {
  inf[a in age] : S[a] --> I[a] @ sum(r in risk, mu[r]) * S[a]
}
init { S[a in age] = 100  I[a in age] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_error_code ~code:"E398" ~label:"nested sum wrong inner binder" src_bad;

  (* Indexed let whose own binder shadows an outer binder of another dim:
     let f[x in age] = mu[x] called as f[a] inside a in age, while outer sum
     binds x in risk — f's body binds x in age, so it must succeed. *)
  let src_ok = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = age)
tables {
  mu[age] : rate 'per_year = [0.01, 0.05]
  w[risk] : real = [0.5, 0.5]
}
let f[x in age] = mu[x]
transitions {
  inf[a in age] : S[a] --> I[a] @ sum(x in risk, w[x] * f[a]) * S[a]
}
init { S[a in age] = 100  I[a in age] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_ok ~label:"indexed let binder shadows outer binder of another dim" src_ok

let test_positive_controls () =
  (* 1. Contextual literals work when the label is not an active binder.
     2. Correctly typed binders work both positionally and by name.
     3. Repeated axes (C[src = a, dst = b]) work cleanly.
     4. Erlang residence references (E[a] and stage(E[a], 1)) work cleanly. *)
  let src = {|
time_unit = 'days
dimensions {
  age  = [low, high]
  risk = [low, high]
}
compartments { S, E, I, R }
stratify(by = age)
stratify(by = risk, only = [S, I, R])
tables {
  mu[age] : rate 'per_year = [0.01, 0.05]
  C[src: age, dst: age] : real = [[2.0, 1.0], [1.0, 2.0]]
}
parameters {
  beta  : rate in [0.01, 1.0]
  gamma : rate in [0.01, 1.0]
}
let ok_lit[r in risk] = mu[low]
let ok_named[a in age] = mu[age = a]
transitions {
  inf[a in age, r in risk] : S[a, r] --> E[a] @
    (beta * sum(b in age, C[src = a, dst = b] * sum(q in risk, I[b, q]))
     + mu[low] + ok_named[a]) * S[a, r]
  prog[a in age] : E[a] --> I[a, low] via erlang(stages = 2, mean = 3 'days)
  rec[a in age, r in risk] : I[a, r] --> R[a, r] @ gamma * I[a, r]
}
init {
  S[a in age, r in risk] = 100
  E[low] = 2
  E[high] = 2
  I[a in age, r in risk] = 1
}
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_ok ~label:"positive controls (literals, typed binders, repeated axes, erlang)" src

let test_define_nominal_check () =
  let src = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = age)
tables { mu[age] : rate 'per_year = [0.01, 0.05] }
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[a in age] : S[a] --> I[a] @ beta * S[a]
}
init { S[a in age] = 100  I[a in age] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  let saved = !Compiler.defines in
  Compiler.defines := [ "bad = sum(r in risk, mu[r])" ];
  let res =
    Fun.protect
      ~finally:(fun () -> Compiler.defines := saved)
      (fun () ->
         Diagnostics.json_errors_mode := true;
         Fun.protect
           ~finally:(fun () -> Diagnostics.json_errors_mode := false)
           (fun () -> Compiler.compile_detail_result ~filename:"test_define.camdl" src))
  in
  match res with
  | Ok _ -> Alcotest.fail "expected E398 in --define expression"
  | Error msg ->
    let contains_e398 =
      let needle = "E398" in
      let nlen = String.length needle and mlen = String.length msg in
      let rec loop i =
        if i + nlen > mlen then false
        else if String.sub msg i nlen = needle then true
        else loop (i + 1)
      in
      loop 0
    in
    Alcotest.(check bool) "define produces E398" true contains_e398

(* The `via` lowering appends a stage index to every reference to the staged
   compartment. The diagnostic quotes the reference without it. *)
let test_via_reference_quoted_as_written () =
  let src = base_header ^ {|
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
  rec[a in age] : I[a] --> R[a] via erlang(stages = 3, rate = beta)
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  match compile_result src with
  | Ok _ -> Alcotest.fail "a wrong-dimension source on a `via` transition compiled"
  | Error diags ->
    let quoted = List.filter_map (fun (d : Diagnostics.diagnostic) ->
      if d.code = "E398" then Some (List.hd (String.split_on_char ' ' d.message))
      else None) diags in
    Alcotest.(check (list string)) "references quoted by E398" ["I[a]"; "R[a]"]
      (List.sort_uniq compare quoted)

(* Under `c in compartments` one reference stands for every compartment, and
   only those declared over the axis draw the diagnostic. *)
let test_compartment_binder_names_the_compartments () =
  let src = {|
time_unit = 'days
dimensions {
  age  = [low, high]
  risk = [low, high]
}
compartments { S, I, W }
stratify(by = age, only = [W])
stratify(by = risk, only = [S, I])
parameters { mu : rate in [0.01, 1.0] }
transitions {
  out[c in compartments, r in risk] : c[r] --> @ mu * c[r]
}
init { S[r in risk] = 100  I[r in risk] = 1  W[a in age] = 3 }
simulate { from = 0 'days  to = 10 'days }
|} in
  expect_e398_with_parts ~label:"c[r] under c in compartments"
    ~parts:[ "c[r] expects level(age)"; "this holds for W." ] src

(* The check before expansion reports a binder of the wrong dimension. Resolution
   compares dimensions too, so a reference that the check did not see has no
   value, even when the binder's level is spelled like one of the axis's. *)
let test_resolution_refuses_a_level_of_another_dimension () =
  let src = {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I }
stratify(by = risk)
parameters { beta : rate in [0.01, 1.0]  k[risk] : positive in [0.1, 10.0] }
tables { ws[risk] : real = [1, 2]  rk[risk] : level(risk) = [high, low] }
transitions { inf[r in risk] : S[r] --> I[r] @ beta * S[r] }
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  let decls = Parser.file Lexer.token (Lexing.from_string src) in
  let _, ctx, _ = Expander.expand_detail "nominal" decls in
  Alcotest.(check int) "the model compiles" 0 (Expander.count_errors ctx);
  let bound dim = [ ("x", List.hd (Expander.dim_members_or_empty ctx dim)) ] in
  let loc = Ast.dummy_loc in
  let x = Ast.IPosn (Ast.EIdent ("x", loc)) in
  let index name items = Ast.EIndex (name, items, loc) in
  List.iter (fun (what, e) ->
    let failures env =
      let before = Expander.count_errors ctx in
      ignore (Expander.resolve_expr ctx env e : Ir.expr);
      Expander.count_errors ctx - before in
    Alcotest.(check int) (what ^ " at a level of its axis") 0 (failures (bound "risk"));
    Alcotest.(check bool) (what ^ " at a level of another dimension") true
      (failures (bound "age") > 0))
    [ "a parameter", index "k" [ x ];
      "a compartment", index "S" [ x ];
      "a table", index "ws" [ x ];
      "a level lookup", index "ws" [ Ast.IPosn (index "rk" [ x ]) ] ];
  let guard = Ast.(GCmp (GiName ("x", loc), REq, GoIndex (GiName ("y", loc)))) in
  let judge a b =
    let env = bound a @ List.map (fun (_, v) -> ("y", v)) (bound b) in
    Expander.eval_guard ctx env ~loc:Diagnostics.no_loc guard in
  Alcotest.(check bool) "one level" true (judge "age" "age" = Expander.Holds);
  Alcotest.(check bool) "one spelling, two dimensions" true
    (judge "age" "risk" = Expander.Refused)

let () =
  Alcotest.run "Nominal_indices"
    [ ( "A1 nominal checking",
        [ Alcotest.test_case "shared-label table positional and named" `Quick
            test_shared_label_table_positional_and_named;
          Alcotest.test_case "unused let and where-pruned member" `Quick
            test_unused_let_and_pruned_member;
          Alcotest.test_case "binder precedence over matching literal" `Quick
            test_binder_precedence_over_literal;
          Alcotest.test_case "all R0 resolution sites" `Quick
            test_all_r0_resolution_sites;
          Alcotest.test_case "nested and shadowed binders" `Quick
            test_nested_and_shadowed_binders;
          Alcotest.test_case "positive controls" `Quick
            test_positive_controls;
          Alcotest.test_case "via reference quoted as written" `Quick
            test_via_reference_quoted_as_written;
          Alcotest.test_case "compartment binder names the compartments" `Quick
            test_compartment_binder_names_the_compartments;
          Alcotest.test_case "--define nominal check" `Quick
            test_define_nominal_check;
          Alcotest.test_case "resolution refuses a level of another dimension" `Quick
            test_resolution_refuses_a_level_of_another_dimension ] ) ]
