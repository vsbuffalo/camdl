(* The dimension of an index variable, checked where the reference is resolved
   and quoted as the modeller wrote it. The refusals of each kind of reference
   are fixtures under golden/diagnostics/semantic/{references,guards}/. *)

open Compile_support

(* The `via` lowering appends a stage index to every reference to the staged
   compartment. The diagnostic quotes the reference without it. *)
let test_via_reference_quoted_as_written () =
  let out = compile {|
time_unit = 'days
dimensions { age = [low, high]  risk = [low, high] }
compartments { S, I, R }
stratify(by = risk)
parameters { beta : rate in [0.01, 1.0] }
transitions {
  inf[r in risk] : S[r] --> I[r] @ beta * S[r]
  rec[a in age] : I[a] --> R[a] via erlang(stages = 3, rate = beta)
}
init { S[r in risk] = 100  I[r in risk] = 1 }
simulate { from = 0 'days  to = 10 'days }
|} in
  Alcotest.(check bool) "no model" true (out.value = None);
  let quoted = List.filter_map (fun (d : Diagnostics.diagnostic) ->
    if d.code = "E398" then Some (List.hd (String.split_on_char ' ' d.message))
    else None) out.diagnostics in
  Alcotest.(check (list string)) "references quoted by E398" ["I[a]"; "R[a]"]
    (List.sort_uniq compare quoted)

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
    [ "index dimensions",
      [ Alcotest.test_case "a `via` reference is quoted as written" `Quick
          test_via_reference_quoted_as_written;
        Alcotest.test_case "resolution refuses a level of another dimension" `Quick
          test_resolution_refuses_a_level_of_another_dimension ] ]
